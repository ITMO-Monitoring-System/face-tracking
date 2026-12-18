import asyncio
import unittest
from collections import Counter
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from app.crop_queue import CropQueue, EarlyAttemptBudget
from app.detector import FaceBox
from app.tracker import IoUTracker


FACE = FaceBox(12, 30, 30, 30)


class ProfileDTrackerTest(unittest.TestCase):
    def test_shift_is_only_for_matching_the_previous_frame(self):
        for enabled in (False, True):
            with self.subTest(enabled=enabled):
                tracker = IoUTracker(profile_d=enabled)
                tracker.update([FACE], ts=1)
                moved = FACE.translated(35, 2)
                result, = tracker.update([moved], ts=1.1, shift_px=(35, 2))
                self.assertEqual(result.track_id, 1 if enabled else 2)
                self.assertEqual(result.face, moved)
                self.assertEqual(tracker.update([], ts=1.2, shift_px=(35, 2)), [])
                self.assertEqual(tracker.recent_tracks(1.2)[-1].bbox, moved)
                found, = tracker.update([moved.translated(35, 2)], ts=1.3, shift_px=(35, 2))
                self.assertNotEqual(found.track_id, result.track_id)

    def test_invalid_stale_and_ambiguous_shifts_cannot_create_a_match(self):
        for shift, ts in [((float("nan"), 0), 1.1), ((35, 0), 1.8), ((500, 0), 1.1)]:
            with self.subTest(shift=shift, ts=ts):
                tracker = IoUTracker(profile_d=True)
                tracker.update([FACE], ts=1)
                moved = FACE.translated(500 if shift[0] == 500 else 35, 0)
                found, = tracker.update([moved], ts=ts, shift_px=shift)
                self.assertNotEqual(found.track_id, 1)
        tracker = IoUTracker(profile_d=True)
        tracker.update([FACE], ts=1)
        pair = [FACE.translated(35, 5), FACE.translated(35, -5)]
        results = tracker.update(pair, ts=1.1, shift_px=(35, 0))
        self.assertNotIn(1, [result.track_id for result in results])

    def test_profile_c_keeps_two_second_window_and_d_keeps_one_feedback_retry(self):
        for enabled in (False, True):
            with self.subTest(enabled=enabled):
                tracker = IoUTracker(profile_d=enabled)
                tracker.update([FACE], ts=100)
                tracker.mark_published([1], 100, 1)
                self.assertEqual(tracker.can_publish(1, 104, 2), enabled)
                if not enabled:
                    continue
                for sequence, ts in [(2, 104), (3, 108)]:
                    self.assertTrue(tracker.mark_published([1], ts, sequence))
                for sequence in (1, 2, 3):
                    tracker.record_outcome(1, sequence, "no_match")
                self.assertFalse(tracker.can_publish(1, 111.9, 4))
                self.assertTrue(tracker.can_publish(1, 112, 4))
                tracker.use_feedback_retry(1, 112)
                self.assertFalse(tracker.can_publish(1, 113, 5))
                self.assertFalse(tracker.can_publish(1, 150, 2))
                self.assertTrue(tracker.can_publish(1, 150, 5))


class ProfileDQueueTest(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.now = 100.0
        self.sent = []
        self.pixels = np.zeros((8, 8, 3), dtype=np.uint8)
        self.enterContext(patch("app.crop_queue.time", SimpleNamespace(monotonic=self.clock)))
        self.enterContext(patch("app.crop_queue.event"))

    def clock(self):
        return self.now

    def make_queue(self, count, **options):
        self.tracker = IoUTracker(profile_d=True)
        self.tracker.update([FACE.translated(50 * i, 0) for i in range(count)], ts=self.now)
        publisher = SimpleNamespace(
            lecture_binding=lambda _: SimpleNamespace(run_id="run"),
            publish_face_jpeg=self.publish,
        )
        self.queue = CropQueue(lecture_id="1", run_id="run", publisher=publisher, tracker=self.tracker,
                               encode=lambda pixels: b"jpeg", budget=EarlyAttemptBudget(clock=self.clock),
                               clock=self.clock, profile_d=True, **options)
        self.addAsyncCleanup(self.queue.close)

    async def publish(self, lecture_id, jpeg, *, metadata, run_id):
        self.sent.append(metadata)

    def submit(self, track_id, sequence, **options):
        meta = dict(stream_id="socket", run_id="run", track_id=track_id, frame_sequence=sequence)
        return self.queue.submit(self.pixels, meta, track_id=track_id, sequence=sequence, **options)

    async def test_ninety_visible_tracks_get_two_waves_even_with_64_queue_slots(self):
        # A fast broker and synthetic clock exercise admission and scheduling
        # independently of wall-clock jitter or a camera.
        async def encode_inline(fn, pixels):
            return fn(pixels)

        self.enterContext(patch("app.crop_queue.asyncio.to_thread", encode_inline))
        self.make_queue(90)
        for step in range(24):
            self.now = 100 + step / 2
            for tid in range(1, 91):
                if self.tracker.can_publish(tid, self.now, step + 1):
                    self.submit(tid, step + 1)
            self.queue.ready.set()
            # Allow the awakened worker to consume all available slots.
            for _ in range(6):
                await asyncio.sleep(0)
            self.assertLessEqual(len(self.queue.pending), 64)
            self.assertLessEqual(len(self.sent), 15 * (step // 2 + 1))
        ids = [item["track_id"] for item in self.sent]
        self.assertEqual(set(ids[:90]), set(range(1, 91)))
        self.assertEqual(Counter(ids), Counter({tid: 2 for tid in range(1, 91)}))
        self.assertEqual(self.queue.bytes_pending, sum(work.pixels.nbytes for work in self.queue.pending.values()))

    async def test_waiting_crop_prefers_quality_then_freshness_and_protects_manual(self):
        self.make_queue(1)
        good = self.submit(1, 1, quality=.9)
        self.now += .4
        self.assertEqual(self.submit(1, 2, quality=.1).result(), "better_pending")
        self.assertFalse(good.done())
        self.now += .2
        newer = self.submit(1, 3, quality=.1)
        self.assertEqual(good.result(), "replaced")
        self.assertIs(self.submit(1, 3, manual=True), newer)
        self.assertEqual(self.submit(1, 4, quality=1.).result(), "protected")
        self.assertEqual(await newer, "confirmed")
        self.assertEqual([item["frame_sequence"] for item in self.sent], [3])

    async def test_time_before_queue_counts_toward_automatic_expiry(self):
        self.make_queue(1)
        self.assertEqual(self.submit(1, 1, frame_received_at=98.5).result(), "expired")
        pending = self.submit(1, 2, frame_received_at=99.2)
        self.now += .3
        self.assertEqual(self.queue.telemetry()["pending"], 0)
        self.assertEqual(pending.result(), "expired")
        self.assertEqual(self.sent, [])

    async def test_only_correlated_match_stops_early_retries_and_regular_checks_continue(self):
        self.make_queue(1)
        self.assertEqual(await self.submit(1, 1), "confirmed")
        self.now += .6
        pending = self.submit(1, 2)
        match = {**self.sent[0], "outcome": "match"}
        self.queue.accept_feedback([{**match, "run_id": "stale"}], "socket")
        self.assertFalse(pending.done())
        self.queue.accept_feedback([match], "socket")
        self.assertEqual(pending.result(), "skipped_by_tracker")
        self.assertFalse(self.tracker.can_publish(1, 101, 3))
        self.assertTrue(self.tracker.can_publish(1, 130, 4))
        self.assertEqual(self.queue.bytes_pending, 0)

    async def test_byte_limit_admits_new_track_before_retry_without_evicting_manual(self):
        self.make_queue(3, max_bytes=2 * self.pixels.nbytes)
        self.tracker.mark_published([1, 2], self.now, 1)
        self.now += .5
        manual = self.submit(1, 2, manual=True)
        retry = self.submit(2, 2)
        first = self.submit(3, 2)
        self.assertEqual(retry.result(), "replaced")
        self.assertEqual(self.queue.bytes_pending, 2 * self.pixels.nbytes)
        self.assertEqual(await first, "confirmed")
        self.assertEqual(await manual, "confirmed")
        self.assertEqual([item["track_id"] for item in self.sent], [3, 1])
