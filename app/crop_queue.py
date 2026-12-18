"""Bounded per-socket crop work; encoding and broker waits never own the detector."""
from __future__ import annotations

import asyncio
import time
import uuid
from collections import OrderedDict, deque
from weakref import WeakSet
from dataclasses import dataclass
from typing import Callable

import numpy as np

from .logging_utils import event
from .rabbitmq import CropPublishError
from .tracker import EARLY_ATTEMPTS_PER_SECOND


def publication_unknown(error: Exception) -> bool:
    return isinstance(error, TimeoutError) or (
        isinstance(error, CropPublishError) and error.outcome not in {
            "nack", "unroutable", "delivery_failed", "limit_before_send", "serialization_failed",
        }
    )


class EarlyAttemptBudget:
    """One event-loop-owned sliding window shared by every socket in a run."""
    def __init__(self, limit=EARLY_ATTEMPTS_PER_SECOND, clock=time.monotonic):
        self.limit, self.clock = limit, clock
        self.attempts = deque()
        self.queues = WeakSet()

    def delay(self, first=False, wave=None):
        if not first:
            for queue in self.queues:
                if queue.closed:
                    continue
                queue._expire_pending()
                active = queue.active
                waiting = list(queue.pending)
                if active and not active.resolved and not active.attempt_started:
                    waiting.append(active.track_id)
                if wave is not None and queue.profile_d:
                    if any(queue.tracker.publication_priority(tid)[0] < wave for tid in waiting):
                        return 0.01
                elif any(queue.tracker.is_first_attempt(tid) for tid in waiting):
                    return 0.01
        now = self.clock()
        while self.attempts and now - self.attempts[0] >= 1.0:
            self.attempts.popleft()
        return max(0, 1.0 - (now - self.attempts[0])) if len(self.attempts) >= self.limit else 0

    def take(self, first=False, wave=None):
        if self.delay(first=first, wave=wave) > 0:
            return False
        self.attempts.append(self.clock())
        return True


@dataclass
class CropWork:
    pixels: np.ndarray
    metadata: dict
    track_id: int
    sequence: int
    created: float
    manual: bool
    done: asyncio.Future
    frame_received_at: float | None
    quality: float
    attempt_started: bool = False
    resolved: bool = False
    expiry_timer: asyncio.TimerHandle | None = None

    @property
    def received(self) -> float:
        return self.created if self.frame_received_at is None else self.frame_received_at


class CropQueue:
    def __init__(self, *, lecture_id, run_id, publisher, tracker, encode: Callable,
                 max_pending=64, max_bytes=16 * 1024 * 1024, max_age=1.0,
                 publish_timeout=1.0, budget=None, clock=time.time, profile_d: bool = False):
        self.lecture_id, self.run_id = lecture_id, run_id
        self.publisher, self.tracker, self.encode = publisher, tracker, encode
        self.budget = budget if budget is not None else EarlyAttemptBudget()
        self.clock = clock
        self.profile_d = profile_d
        self.max_pending, self.max_bytes, self.max_age = max_pending, max_bytes, max_age
        self.publish_timeout = publish_timeout
        self.pending: OrderedDict[int, CropWork] = OrderedDict()
        self.history: OrderedDict[tuple[int, int], CropWork] = OrderedDict()
        self.feedback_pending: OrderedDict[str, tuple[float, str, int, int]] = OrderedDict()
        self.active: CropWork | None = None
        self.active_bytes = 0
        self.bytes_pending = 0
        self.closed = False
        self.ready = asyncio.Event()
        self.stats = dict(replaced=0, expired=0, rejected_limit=0, confirmed=0, failed=0,
                          publish_timeouts=0, publish_unknown=0, cancelled_before_send=0)
        self.budget.queues.add(self)
        self.worker = asyncio.create_task(self._run())

    def current(self):
        binding = self.publisher.lecture_binding(self.lecture_id)
        return binding is not None and binding.run_id == self.run_id and getattr(binding, "admitted", True)

    def _finished(self, status):
        future = asyncio.get_running_loop().create_future()
        future.set_result(status)
        return future

    def _make_room(self, track_id, total, replacing):
        # A retry near the front of the frame must not occupy the last slot
        # while a new person at the back of a large group never gets admitted.
        excess_slots = len(self.pending) + int(not replacing) - self.max_pending
        excess_bytes = total + self.active_bytes - self.max_bytes
        if excess_slots <= 0 and excess_bytes <= 0:
            return True
        if not self.profile_d:
            return False
        priority = self.tracker.publication_priority(track_id)
        candidates = [(self.tracker.publication_priority(tid), tid)
                      for tid, work in self.pending.items() if tid != track_id and not work.manual]
        victims = []
        for rank, tid in sorted(candidates, reverse=True):
            if rank <= priority:
                break
            victims.append(tid)
            excess_bytes -= self.pending[tid].pixels.nbytes
            if len(victims) >= excess_slots and excess_bytes <= 0:
                for victim in victims:
                    work = self.pending.pop(victim)
                    self.bytes_pending -= work.pixels.nbytes
                    self.stats["replaced"] += 1
                    self._resolve(work, "replaced", discard_reason="earlier_wave")
                return True
        return False

    def submit(self, pixels, metadata, *, track_id, sequence, manual=False,
               quality: float = 0.0, frame_received_at: float | None = None):
        if self.closed or not self.current():
            return self._finished("closed" if self.closed else "run_changed")
        # Reclaim stale crops before deduplication, manual promotion,
        # or capacity checks; they must never reject a fresh attempt.
        self._expire_pending()
        key = (track_id, sequence)
        existing = self.history.get(key)
        if existing:
            if manual and not existing.manual:
                existing.manual = True
                if self.profile_d:
                    self._watch_manual_deadline(existing)
            return existing.done
        now = time.monotonic()
        if self.profile_d and frame_received_at is not None and now - frame_received_at >= self.max_age:
            self.stats["expired"] += 1
            return self._finished("expired")
        old = self.pending.get(track_id)
        if old is not None and (old.manual or sequence <= old.sequence):
            return self._finished("protected")
        if self.profile_d and not manual and old and now - old.received < 0.5 and old.quality > quality:
            return self._finished("better_pending")
        size = pixels.nbytes
        total = self.bytes_pending - (old.pixels.nbytes if old else 0) + size
        if not self._make_room(track_id, total, old is not None):
            self.stats["rejected_limit"] += 1
            return self._finished("limit")
        if old:
            self.bytes_pending -= old.pixels.nbytes
            self.stats["replaced"] += 1
            self._resolve(old, "replaced")
        # Only crop pixels are owned by this queue, never a view of a Full HD frame.
        work = CropWork(pixels.copy(), {**metadata, "request_id": str(uuid.uuid4())}, track_id, sequence,
                        now, manual, asyncio.get_running_loop().create_future(),
                        frame_received_at if self.profile_d else None, quality)
        self.pending[track_id] = work  # OrderedDict replacement retains FIFO position.
        self.bytes_pending += size
        self.history[key] = work
        self._trim()
        if manual and self.profile_d:
            self._watch_manual_deadline(work)
        self.ready.set()
        return work.done

    def _watch_manual_deadline(self, work):
        # A busy encoder or another crop waiting for an ACK must not keep
        # manual waiters alive past this frame's deadline. Never cancel a send.
        if work.resolved or work.attempt_started:
            return
        now = time.monotonic()
        if not self._expire_if_due(work, now):
            delay = work.received + self.max_age - now
            work.expiry_timer = asyncio.get_running_loop().call_later(
                max(.001, delay), self._watch_manual_deadline, work,
            )

    def _expire_if_due(self, work, now):
        if work.resolved:
            return True
        if work.attempt_started or (work.manual and not self.profile_d):
            return False
        age = now - work.received
        if age < self.max_age or (not self.profile_d and work is self.active and age == self.max_age):
            return False
        if self.pending.get(work.track_id) is work:
            del self.pending[work.track_id]
            self.bytes_pending -= work.pixels.nbytes
        self.stats["expired"] += 1
        self._resolve(work, "expired")
        return True

    def _expire_pending(self):
        now = time.monotonic()
        for work in list(self.pending.values()):
            self._expire_if_due(work, now)

    def _trim(self):
        # Completed entries retain only a small result future for same-frame deduplication.
        for key, work in list(self.history.items()):
            if len(self.history) <= 256:
                break
            if work.done.done():
                del self.history[key]

    def _resolve(self, work, status, *, discard_reason=None):
        if work.resolved:
            return
        work.resolved = True
        if work.expiry_timer is not None:
            work.expiry_timer.cancel()
            work.expiry_timer = None
        if not work.done.done():
            work.done.set_result(status)
        work.pixels = np.empty((0,), dtype=np.uint8)
        # A missing confirm does not tell us whether RabbitMQ queued the crop.
        # Keep the timed-out result so a manual request cannot resend that frame under a new ID.
        # After hand-off only the publisher can say whether the message was sent.
        # A local timeout/cancellation can still be followed by a broker ACK.
        if not work.attempt_started:
            reason = "cancelled_before_send" if status == "closed" else status
            event("crop_discarded", self.lecture_id, run_id=self.run_id,
                  stream_id=work.metadata.get("stream_id"), request_id=work.metadata["request_id"],
                  frame_sequence=work.sequence, track_id=work.track_id, outcome=discard_reason or reason)
        # A duplicate recognize_now must not give an expired D frame a new age.
        if self.profile_d and status == "expired":
            return
        if status not in {"confirmed", "publish_timeout", "publish_unknown"}:
            self.history.pop((work.track_id, work.sequence), None)

    def feedback_request_ids(self) -> list[str]:
        now = time.monotonic()
        while self.feedback_pending and next(iter(self.feedback_pending.values()))[0] <= now:
            self.feedback_pending.popitem(last=False)
        return list(self.feedback_pending)[:128]

    def accept_feedback(self, outcomes: list, stream_id: str) -> None:
        for item in outcomes:
            if not isinstance(item, dict):
                continue
            request_id = item.get("request_id")
            outcome = item.get("outcome")
            if not isinstance(request_id, str) or not isinstance(outcome, str):
                continue
            expected = self.feedback_pending.get(request_id)
            if (expected is None or expected[0] <= time.monotonic() or item.get("run_id") != self.run_id
                    or item.get("stream_id") != stream_id
                    or (stream_id, item.get("track_id"), item.get("frame_sequence")) != expected[1:]):
                continue
            self.feedback_pending.pop(request_id)
            self.tracker.record_outcome(expected[2], expected[3], outcome)
            if self.profile_d and outcome == "match":
                work = self.pending.get(expected[2])
                if work and not work.manual and not self.tracker.can_publish(
                        work.track_id, self.clock(), work.sequence):
                    del self.pending[work.track_id]
                    self.bytes_pending -= work.pixels.nbytes
                    self._resolve(work, "skipped_by_tracker", discard_reason="already_matched")
                    self.ready.set()

    def _next_track(self):
        if self.profile_d:
            return min(self.pending, key=self.tracker.publication_priority)
        return next((tid for tid in self.pending if self.tracker.is_first_attempt(tid)),
                    next(iter(self.pending)))

    async def _run(self):
        try:
            while not self.closed:
                self._expire_pending()
                if not self.pending:
                    self.ready.clear()
                    await self.ready.wait()
                    continue
                # New people get the first available group slots before retries.
                track_id = self._next_track()
                wave = self.tracker.publication_priority(track_id)[0] if self.profile_d else None
                delay = 0
                if self.tracker.is_early(track_id, self.clock()):
                    first = self.tracker.is_first_attempt(track_id)
                    delay = self.budget.delay(first=first, wave=wave) if self.profile_d else self.budget.delay(first=first)
                if delay > 0:
                    self.ready.clear()
                    try:
                        await asyncio.wait_for(self.ready.wait(), timeout=delay)
                    except TimeoutError:
                        pass
                    continue
                work = self.pending.pop(track_id, None)
                if work is None:  # Shared budget inspection may expire this candidate.
                    continue
                self.bytes_pending -= work.pixels.nbytes
                self.active = work
                self.active_bytes = work.pixels.nbytes
                try:
                    if self._expire_if_due(work, time.monotonic()):
                        continue
                    if not self.current():
                        self._resolve(work, "run_changed")
                        continue
                    encoding_started = time.monotonic()
                    try:
                        jpeg = await asyncio.to_thread(self.encode, work.pixels)
                    except Exception:
                        if self.profile_d and self._expire_if_due(work, time.monotonic()):
                            continue
                        self.stats["failed"] += 1
                        self._resolve(work, "publish_failed", discard_reason="encode_failed")
                        continue
                    encoding_ms = (time.monotonic() - encoding_started) * 1000
                    if work.resolved:  # A manual deadline elapsed during encoding.
                        continue
                    work.pixels = np.empty((0,), dtype=np.uint8)
                    self.active_bytes = len(jpeg)
                    if self.closed:
                        self.stats["cancelled_before_send"] += 1
                        self._resolve(work, "closed")
                        continue
                    if self.bytes_pending + self.active_bytes > self.max_bytes:
                        self.stats["rejected_limit"] += 1
                        self._resolve(work, "limit", discard_reason="encoded_bytes_limit")
                        continue
                    if not self.current():
                        self._resolve(work, "run_changed")
                        continue
                    if self._expire_if_due(work, time.monotonic()):
                        continue
                    attempt_ts = self.clock()
                    if not self.tracker.begin_attempt(work.track_id, work.sequence, attempt_ts):
                        self._resolve(work, "skipped_by_tracker")
                        continue
                    early = self.tracker.is_early(work.track_id, attempt_ts)
                    if early and not self.budget.take(
                            first=self.tracker.is_first_attempt(work.track_id), wave=wave):
                        self._resolve(work, "rate_limited")
                        continue
                    fields = dict(request_id=work.metadata["request_id"], run_id=self.run_id,
                                  stream_id=work.metadata.get("stream_id"), track_id=work.track_id,
                                  frame_sequence=work.sequence,
                                  queue_wait_ms=round((encoding_started - work.created) * 1000, 3),
                                  encoding_ms=round(encoding_ms, 3))
                    event("crop_publish_started", self.lecture_id, **fields)
                    publish_started = time.monotonic()
                    outcome = "confirmed"
                    try:
                        # Budget inspection and synchronous logging can cross the deadline.
                        # No yield since take(), so the last reservation is ours.
                        if self.profile_d and self._expire_if_due(work, publish_started):
                            if early:
                                self.budget.attempts.pop()
                            outcome = "expired"
                            continue
                        self.tracker.use_feedback_retry(work.track_id, attempt_ts)
                        work.attempt_started = True
                        async with asyncio.timeout(self.publish_timeout):
                            await self.publisher.publish_face_jpeg(
                                self.lecture_id, jpeg, metadata=work.metadata, run_id=self.run_id,
                            )
                    except TimeoutError:
                        outcome = "confirm_timeout_unknown"
                        self.stats["publish_timeouts"] += 1
                        self._resolve(work, "publish_timeout")
                        continue
                    except asyncio.CancelledError:
                        outcome = "cancelled"
                        raise
                    except Exception as exc:
                        outcome = exc.outcome if isinstance(exc, CropPublishError) else "publish_failed"
                        if self.profile_d and outcome in {"unroutable", "delivery_failed"}:
                            self.stats["failed"] += 1
                            self._resolve(work, "publish_failed")
                            self.stop_accepting()
                            continue
                        if publication_unknown(exc):
                            self.stats["publish_unknown"] += 1
                            self._resolve(work, "publish_unknown")
                            continue
                        raise
                    finally:
                        event("crop_publish_finished", self.lecture_id, outcome=outcome,
                              publish_ms=round((time.monotonic() - publish_started) * 1000, 3), **fields)
                    wants_feedback = self.tracker.mark_published(
                        [work.track_id], ts=self.clock(), frame_sequence=work.sequence, attempted_at=attempt_ts,
                    )
                    stream_id = work.metadata.get("stream_id")
                    if wants_feedback and stream_id:
                        self.feedback_pending[work.metadata["request_id"]] = (
                            time.monotonic() + 15.0, stream_id, work.track_id, work.sequence,
                        )
                    self.stats["confirmed"] += 1
                    self._resolve(work, "confirmed")
                except asyncio.CancelledError:
                    if not work.attempt_started:
                        self.stats["cancelled_before_send"] += 1
                    self._resolve(work, "cancelled" if work.attempt_started else "closed")
                    raise
                except Exception:
                    self.stats["failed"] += 1
                    self._resolve(work, "publish_failed", discard_reason="preparation_failed")
                finally:
                    self.tracker.release_attempt(work.track_id)
                    self.active = None
                    self.active_bytes = 0
        finally:
            self.stop_accepting()

    def telemetry(self, *, expire=True):
        if expire:
            self._expire_pending()
        return {**self.stats, "pending": len(self.pending), "bytes_pending": self.bytes_pending,
                "publishing": int(self.active is not None), "active_bytes": self.active_bytes,
                "bytes_total": self.bytes_pending + self.active_bytes,
                "oldest_age_ms": max((time.monotonic() - work.created for work in self.pending.values()),
                                     default=0) * 1000}

    def stop_accepting(self):
        self.closed = True
        self._expire_pending()
        for work in self.pending.values():
            self.stats["cancelled_before_send"] += 1
            self._resolve(work, "closed")
        self.pending.clear()
        self.bytes_pending = 0
        self.ready.set()

    async def close(self, grace=0.5):
        self.stop_accepting()
        if self.worker.done():
            await asyncio.gather(self.worker, return_exceptions=True)
            return
        try:
            await asyncio.wait_for(asyncio.shield(self.worker), timeout=grace)
        except TimeoutError:
            self.worker.cancel()
            await asyncio.gather(self.worker, return_exceptions=True)
