import asyncio
import unittest
from collections import Counter
from threading import Event
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from app.crop_queue import CropQueue, EarlyAttemptBudget
from app.detector import FaceBox
from app.rabbitmq import CropPublishError
from app.tracker import IoUTracker


class ManualExpiryTest(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.now = 100.0
        self.starts = []
        self.pixels = np.zeros((8, 8, 3), dtype=np.uint8)
        self.enterContext(patch("app.crop_queue.event"))
        self.enterContext(patch("app.crop_queue.time", SimpleNamespace(monotonic=self.clock)))

    def clock(self):
        return self.now

    def make_queue(self, count=1, profile_d=True, **options):
        self.tracker = IoUTracker(profile_d=profile_d)
        self.tracker.update([FaceBox(i * 40, 0, 30, 30) for i in range(count)], ts=self.now)
        self.queue = CropQueue(
            lecture_id="9", run_id="run", tracker=self.tracker,
            publisher=SimpleNamespace(lecture_binding=lambda _: SimpleNamespace(run_id="run"),
                                      publish_face_jpeg=self.publish),
            encode=lambda pixels: b"jpeg", budget=EarlyAttemptBudget(clock=self.clock),
            clock=self.clock, profile_d=profile_d, **options,
        )
        self.addAsyncCleanup(self.queue.close)

    async def publish(self, lecture_id, jpeg, *, metadata, run_id):
        self.starts.append((metadata["frame_sequence"], self.now - metadata["received"]))

    def submit(self, tid=1, seq=1, *, manual=True, received=100.0):
        return self.queue.submit(self.pixels, dict(frame_sequence=seq, received=received),
                                 track_id=tid, sequence=seq, manual=manual, frame_received_at=received)

    async def test_manual_age_at_admission_and_before_hand_off(self):
        self.make_queue(3)
        self.assertEqual(await self.submit(1, received=99.001), "confirmed")
        self.assertEqual(await self.submit(2, received=99.0), "expired")
        self.assertEqual(await self.submit(3, received=98.999), "expired")
        self.assertEqual(len(self.starts), 1)
        self.assertEqual(self.queue.stats["expired"], 2)

    async def test_promotion_does_not_restart_age_or_protect_an_expired_crop(self):
        self.make_queue(2, max_pending=2, max_bytes=2 * self.pixels.nbytes)
        first = self.submit(1, manual=False, received=99.25)
        second = self.submit(2, manual=False, received=99.25)
        self.now = 100.125
        self.assertIs(self.submit(1, received=self.now), first)
        self.assertTrue(self.queue.pending[1].manual)
        self.now = 100.25
        self.assertIs(self.submit(2, received=self.now), second)
        self.assertEqual([first.result(), second.result()], ["expired", "expired"])
        self.assertEqual(self.queue.telemetry()["bytes_total"], 0)
        self.assertEqual(self.queue.stats["expired"], 2)
        self.assertEqual(await self.submit(2, 2, received=self.now), "confirmed")
        self.assertEqual(self.starts, [(2, 0)])

    async def test_active_auto_promoted_during_slow_encoding_expires_before_send(self):
        self.make_queue()
        entered, release = Event(), Event()

        def encode(_):
            entered.set()
            release.wait(2)
            return b"jpeg"

        self.queue.encode = encode
        first = self.submit(manual=False)
        try:
            self.assertTrue(await asyncio.to_thread(entered.wait, 1))
            self.now += .75
            self.assertIs(self.submit(received=self.now), first)
            self.now += .25
        finally:
            release.set()
        self.assertEqual(await asyncio.wait_for(first, 1), "expired")
        self.assertEqual(self.starts, [])
        self.assertEqual(self.queue.active_bytes, 0)
        self.assertFalse(self.queue.budget.attempts)
        self.assertEqual(await self.submit(seq=2, received=self.now), "confirmed")

    async def test_manual_deadline_during_blocked_encoder_also_expires_waiters_behind_it(self):
        self.make_queue(2, max_age=.1)
        entered, release = Event(), Event()

        def encode(_):
            entered.set()
            release.wait(2)
            return b"jpeg"

        self.queue.encode = encode
        one, two = self.submit(), self.submit(2)
        try:
            self.assertTrue(await asyncio.to_thread(entered.wait, 1))
            self.now += .2
            statuses = await asyncio.wait_for(asyncio.gather(one, two), 1)
            self.assertEqual(statuses, ["expired", "expired"])
            self.assertEqual(self.queue.bytes_pending, 0)
        finally:
            release.set()
        self.assertEqual(await self.submit(seq=2, received=self.now), "confirmed")
        self.assertEqual(self.starts, [(2, 0)])
        self.assertEqual(self.queue.stats["expired"], 2)

    async def test_expired_first_crop_cannot_block_another_socket_retry_while_encoding(self):
        self.make_queue(max_age=.1)
        tracker = IoUTracker(profile_d=True)
        tracker.update([FaceBox(0, 0, 30, 30)], ts=self.now)
        tracker.mark_published([1], ts=self.now, frame_sequence=1)
        other = CropQueue(
            lecture_id="9", run_id="run", tracker=tracker, publisher=self.queue.publisher,
            encode=lambda pixels: b"jpeg", budget=self.queue.budget, clock=self.clock, profile_d=True,
        )
        self.addAsyncCleanup(other.close)
        entered, release = Event(), Event()

        def slow_encode(_):
            entered.set()
            release.wait(5)
            return b"jpeg"

        self.queue.encode = slow_encode
        first = self.submit()
        try:
            self.assertTrue(await asyncio.to_thread(entered.wait, 1))
            self.assertGreater(other.budget.delay(wave=1), 0)
            self.now += .6
            self.assertEqual(await asyncio.wait_for(first, 1), "expired")
            self.assertTrue(self.queue.active.resolved)
            self.assertEqual(other.budget.delay(wave=1), 0)
            retry = other.submit(self.pixels, dict(frame_sequence=2, received=self.now),
                                 track_id=1, sequence=2, frame_received_at=self.now)
            self.assertEqual(await asyncio.wait_for(retry, 1), "confirmed")
            self.assertEqual(self.starts, [(2, 0)])
        finally:
            release.set()

    async def test_deadline_at_final_handoff_returns_reserved_slot(self):
        self.make_queue()

        def log(name, *args, **kwargs):
            if name == "crop_publish_started":
                self.now += 1

        with patch("app.crop_queue.event", side_effect=log):
            self.assertEqual(await self.submit(), "expired")
        self.assertFalse(self.queue.budget.attempts)
        self.assertEqual(self.starts, [])
        self.assertEqual(await self.submit(seq=2, received=self.now), "confirmed")

    async def test_sixty_manual_crops_finish_all_waiters_and_release_capacity(self):
        self.make_queue(60)
        batch = [self.submit(tid) for tid in range(1, 61)]
        duplicates = [self.submit(tid) for tid in range(1, 61)]
        self.assertEqual(batch, duplicates)
        await asyncio.wait_for(asyncio.gather(*batch[:15]), 1)
        self.now += 1
        self.queue.ready.set()
        statuses = await asyncio.wait_for(asyncio.gather(*batch), 1)
        self.assertEqual(Counter(statuses), {"confirmed": 15, "expired": 45})
        self.assertEqual(len(self.starts), 15)
        self.assertTrue(all(age < 1 for _, age in self.starts))
        self.assertTrue(all(f.done() for f in duplicates))
        self.assertEqual(self.queue.telemetry()["bytes_total"], 0)
        self.assertEqual(self.queue.stats["expired"], 45)
        self.assertEqual(await self.submit(16, 2, received=self.now), "confirmed")
        self.assertEqual(self.starts[-1], (2, 0))

    async def test_late_ack_or_unknown_outcome_cannot_resubmit_the_same_frame(self):
        self.make_queue(3)
        for tid, error, expected in [(1, None, "confirmed"), (2, TimeoutError(), "publish_timeout"),
                                     (3, CropPublishError("connection_lost"), "publish_unknown")]:
            started, release = asyncio.Event(), asyncio.Event()

            async def publish(*args, **kwargs):
                self.starts.append(tid)
                started.set()
                await release.wait()
                if error:
                    raise error

            self.queue.publisher.publish_face_jpeg = publish
            first = self.submit(tid, received=self.now)
            await asyncio.wait_for(started.wait(), 1)
            self.now += 1
            self.assertIs(self.submit(tid, received=self.now), first)
            self.assertFalse(first.done())
            release.set()
            self.assertEqual(await first, expected)
            self.assertIs(self.submit(tid, received=self.now), first)
        self.assertEqual(self.starts, [1, 2, 3])

    async def test_c_preserves_its_manual_exception(self):
        self.make_queue(profile_d=False)
        first = self.submit(received=98)
        self.now += 2
        self.assertEqual(await first, "confirmed")
        self.assertEqual(self.starts, [(1, 4)])
