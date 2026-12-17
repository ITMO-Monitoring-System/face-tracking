"""IoU-tracker для bbox-лиц.

Цель — сократить публикацию повторяющихся кропов одного и того же лица в RabbitMQ.
На лекции 30 минут со 30 студентами без трекера = десятки тысяч повторных распознаваний
одних и тех же людей. Трекер сопоставляет bbox-ы между кадрами по IoU и публикует
только новые/просроченные треки.
"""

from __future__ import annotations

import math
import time
from collections import Counter
from dataclasses import dataclass, field, replace
from threading import Lock
from typing import List

import numpy as np
from scipy.optimize import linear_sum_assignment

from .detector import FaceBox


EARLY_ATTEMPTS_PER_SECOND = 15


def _iou(a: FaceBox, b: FaceBox) -> float:
    ax1, ay1, ax2, ay2 = a.x, a.y, a.x + a.w, a.y + a.h
    bx1, by1, bx2, by2 = b.x, b.y, b.x + b.w, b.y + b.h
    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)
    iw = max(0, ix2 - ix1)
    ih = max(0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    area_a = max(0, a.w) * max(0, a.h)
    area_b = max(0, b.w) * max(0, b.h)
    union = area_a + area_b - inter
    if union <= 0:
        return 0.0
    return float(inter) / float(union)


def _nearby_at_similar_scale(a: FaceBox, b: FaceBox) -> bool:
    w, h = min(a.w, b.w), min(a.h, b.h)
    if w <= 0 or h <= 0 or max(a.w, b.w) > 1.5 * w or max(a.h, b.h) > 1.5 * h:
        return False
    dx = (a.x - b.x) + (a.w - b.w) / 2
    dy = (a.y - b.y) + (a.h - b.h) / 2
    return math.hypot(dx / w, dy / h) <= 0.65


@dataclass
class Track:
    id: int
    bbox: FaceBox
    first_seen_ts: float
    last_seen_ts: float
    last_published_ts: float = 0.0
    miss_count: int = 0
    first_published_ts: float | None = None
    successful_publications: int = 0
    last_published_sequence: int | None = None
    publishing: bool = False
    early_outcomes: dict[int, str] = field(default_factory=dict)
    feedback_retry_used: bool = False
    early_window: float = 2.0


@dataclass
class TrackedFace:
    """Результат update(): face + назначенный track_id + флаг должен ли публиковаться."""
    face: FaceBox
    track_id: int
    should_publish: bool


class IoUTracker:
    """IoU-tracker с взаимно однозначным сопоставлением лиц и треков.

    Параметры:
    - iou_threshold: минимальная IoU для матчинга bbox с существующим треком (0..1).
    - republish_interval: сек между повторными публикациями одного трека (после успеха).
    - max_age: сек без видимости до удаления трека из памяти.
    - fallback_max_age: сек для восстановления недавно виденного трека при небольшом смещении.
    """

    def __init__(
        self,
        iou_threshold: float = 0.3,
        republish_interval: float = 30.0,
        max_age: float = 5.0,
        fallback_max_age: float | None = None,
        profile_d: bool = False,
    ) -> None:
        self._iou = float(iou_threshold)
        self._republish = float(republish_interval)
        self._max_age = float(max_age)
        self._fallback_max_age = fallback_max_age
        self._profile_d = profile_d
        self._previous_frame_ts: float | None = None
        self._tracks: dict[int, Track] = {}
        self._next_id: int = 1
        self._lock = Lock()

    def update(self, faces: List[FaceBox], ts: float | None = None,
               shift_px: tuple[float, float] | None = None) -> List[TrackedFace]:
        """Сопоставить текущие faces с треками. Вернуть TrackedFace со флагом публикации."""
        now = float(ts) if ts is not None else time.time()
        results: List[TrackedFace] = []

        with self._lock:
            expired = [tid for tid, tr in self._tracks.items() if now - tr.last_seen_ts > self._max_age]
            for tid in expired:
                del self._tracks[tid]

            assigned = self._assign(faces, now, shift_px)
            self._previous_frame_ts = now
            for index, face in enumerate(faces):
                tid = assigned.get(index)
                if tid is None:
                    # Новый трек.
                    tid = self._next_id
                    self._next_id += 1
                    tr = Track(
                        id=tid,
                        bbox=face,
                        first_seen_ts=now,
                        last_seen_ts=now,
                    )
                    self._tracks[tid] = tr
                    results.append(TrackedFace(face=face, track_id=tid, should_publish=True))
                else:
                    tr = self._tracks[tid]
                    tr.bbox = face
                    tr.last_seen_ts = now
                    tr.miss_count = 0
                    results.append(TrackedFace(face=face, track_id=tid, should_publish=self._can_publish(tr, now)))

        return results

    def _matching_boxes(self, tracks, faces, now, shift_px) -> list[FaceBox]:
        boxes = [track.bbox for track in tracks]
        if (not self._profile_d or shift_px is None or self._previous_frame_ts is None
                or not 0 <= now - self._previous_frame_ts <= 0.6
                or not all(math.isfinite(value) for value in shift_px)):
            return boxes

        # The camera estimate spans exactly two frames. Never extrapolate missed
        # tracks, move stored observations or apply an ambiguous projected match.
        dx, dy = shift_px
        projected = {}
        candidates = {}
        owners = Counter()
        for col, track in enumerate(tracks):
            if (track.last_seen_ts != self._previous_frame_ts or
                    math.hypot(dx, dy) > 4 * max(track.bbox.w, track.bbox.h)):
                continue
            predicted = track.bbox.translated(round(dx), round(dy))
            projected[col] = predicted
            hits = [i for i, face in enumerate(faces) if _iou(face, predicted) >= self._iou]
            candidates[col] = hits
            owners.update(hits)
        for col, hits in candidates.items():
            if len(hits) == 1 and owners[hits[0]] == 1:
                face = faces[hits[0]]
                if _nearby_at_similar_scale(face, projected[col]):
                    boxes[col] = projected[col]
        return boxes

    def _assign(self, faces: List[FaceBox], now: float, shift_px=None) -> dict[int, int]:
        if not faces or not self._tracks:
            return {}
        tracks = list(self._tracks.values())
        boxes = self._matching_boxes(tracks, faces, now, shift_px)
        # A stable row order makes equal-cost assignments independent of detection order.
        ordered = sorted(enumerate(faces), key=lambda item: (
            item[1].x, item[1].y, item[1].w, item[1].h, item[1].landmarks,
        ))
        overlaps = np.array([[_iou(face, box) for box in boxes] for _, face in ordered])
        eligible = overlaps >= self._iou
        # One more eligible pair outweighs any possible change in the sum of IoUs.
        pair_weight = min(len(faces), len(tracks)) + 1
        scores = np.where(eligible, pair_weight + overlaps, 0)
        rows, cols = linear_sum_assignment(scores, maximize=True)
        assigned = {ordered[row][0]: tracks[col].id for row, col in zip(rows, cols) if eligible[row, col]}
        if self._fallback_max_age is not None:
            used_ids = set(assigned.values())
            recent = [(col, track) for col, track in enumerate(tracks)
                      if track.last_seen_ts <= now <= track.last_seen_ts + self._fallback_max_age]
            by_detection: Counter[int] = Counter()
            by_track: Counter[int] = Counter()
            fallback_pairs = []
            for row, (index, face) in enumerate(ordered):
                for col, track in recent:
                    fallback_eligible = overlaps[row, col] >= 0.10 and _nearby_at_similar_scale(face, boxes[col])
                    if eligible[row, col] or fallback_eligible:
                        by_detection[index] += 1
                        by_track[track.id] += 1
                    if fallback_eligible and index not in assigned and track.id not in used_ids:
                        fallback_pairs.append((index, track.id))
            assigned.update((index, track_id) for index, track_id in fallback_pairs
                            if by_detection[index] == 1 and by_track[track_id] == 1)
        return assigned

    def _early_retry(self, track: Track, now: float) -> bool:
        return (track.first_published_ts is not None and track.successful_publications < 3
                and now - track.first_published_ts < track.early_window
                and (not self._profile_d or "match" not in track.early_outcomes.values()))

    def _can_publish(self, track: Track, now: float, frame_sequence: int | None = None) -> bool:
        if track.publishing or (frame_sequence is not None and frame_sequence == track.last_published_sequence):
            return False
        if (self._profile_d and frame_sequence is not None and track.last_published_sequence is not None
                and frame_sequence < track.last_published_sequence):
            return False
        if track.first_published_ts is None:
            return True
        if track.last_published_sequence is not None and self._early_retry(track, now):
            return now - track.last_published_ts >= 0.5
        if (self._feedback_retry_due(track, now) and frame_sequence is not None
                and frame_sequence > track.last_published_sequence):
            return True
        return now - track.last_published_ts >= self._republish

    @staticmethod
    def _feedback_retry_due(track: Track, now: float) -> bool:
        return (track.successful_publications == 3 and not track.feedback_retry_used
                and len(track.early_outcomes) == 3
                and all(outcome == "no_match" for outcome in track.early_outcomes.values())
                and now - track.last_published_ts >= 4.0)

    def record_outcome(self, track_id: int, frame_sequence: int, outcome: str) -> None:
        with self._lock:
            track = self._tracks.get(track_id)
            if track is not None and frame_sequence in track.early_outcomes:
                track.early_outcomes[frame_sequence] = outcome

    def use_feedback_retry(self, track_id: int, ts: float) -> None:
        with self._lock:
            track = self._tracks.get(track_id)
            if track is not None and self._feedback_retry_due(track, ts):
                track.feedback_retry_used = True

    def is_first_attempt(self, track_id: int) -> bool:
        with self._lock:
            track = self._tracks.get(track_id)
            return track is not None and track.first_published_ts is None

    def publication_priority(self, track_id: int) -> tuple[int, float]:
        """First sightings, then second/third waves, oldest publication first."""
        with self._lock:
            track = self._tracks.get(track_id)
            if track is None:
                return 4, math.inf
            if track.first_published_ts is None:
                return 0, track.first_seen_ts
            return min(track.successful_publications, 3), track.last_published_ts

    def is_early(self, track_id: int, ts: float) -> bool:
        with self._lock:
            track = self._tracks.get(track_id)
            return track is not None and (track.first_published_ts is None or
                self._early_retry(track, ts)
                or self._feedback_retry_due(track, ts))

    def begin_attempt(self, track_id: int, frame_sequence: int, ts: float) -> bool:
        with self._lock:
            track = self._tracks.get(track_id)
            if track is None or not self._can_publish(track, ts, frame_sequence):
                return False
            track.publishing = True
            return True

    def release_attempt(self, track_id: int) -> None:
        with self._lock:
            track = self._tracks.get(track_id)
            if track is not None:
                track.publishing = False

    def recent_tracks(self, ts: float | None = None, max_age: float = 0.5) -> List[Track]:
        """Snapshot recent positions without refreshing observation/publication times."""
        now = float(ts) if ts is not None else time.time()
        with self._lock:
            return [replace(track, early_outcomes=track.early_outcomes.copy()) for track in self._tracks.values()
                    if 0 <= now - track.last_seen_ts <= min(max_age, self._max_age)]

    def can_publish(self, track_id: int, ts: float | None = None, frame_sequence: int | None = None) -> bool:
        """Проверить интервал с учётом публикаций после последнего update()."""
        now = float(ts) if ts is not None else time.time()
        with self._lock:
            track = self._tracks.get(track_id)
            return track is not None and self._can_publish(track, now, frame_sequence)

    def mark_published(self, track_ids: List[int], ts: float | None = None,
                       frame_sequence: int | None = None, attempted_at: float | None = None) -> bool:
        """Отметить треки как успешно опубликованные — чтобы не публиковать их повторно до republish_interval."""
        if not track_ids:
            return False
        awaiting_feedback = False
        now = float(ts) if ts is not None else time.time()
        attempt_ts = now if attempted_at is None else attempted_at
        with self._lock:
            for tid in track_ids:
                tr = self._tracks.get(tid)
                if tr is not None:
                    if frame_sequence is not None and tr.last_published_sequence == frame_sequence:
                        continue
                    if tr.first_published_ts is None:
                        tr.first_published_ts = now
                        if self._profile_d:
                            # Two more waves, with margin for frame cadence and broker ACKs.
                            wave_seconds = math.ceil(len(self._tracks) / EARLY_ATTEMPTS_PER_SECOND)
                            tr.early_window = min(18.0, max(12.0, 2 * wave_seconds + 2.0))
                    if frame_sequence is not None and self._early_retry(tr, attempt_ts):
                        tr.early_outcomes[frame_sequence] = "pending"
                        awaiting_feedback = True
                    tr.last_published_ts = now
                    tr.last_published_sequence = frame_sequence
                    tr.successful_publications += 1
                    tr.publishing = False
        return awaiting_feedback

    def reset(self) -> None:
        with self._lock:
            self._tracks.clear()
            self._previous_frame_ts = None
            self._next_id = 1

    def active_tracks(self) -> int:
        with self._lock:
            return len(self._tracks)
