from __future__ import annotations

import time
from collections import Counter
from dataclasses import dataclass, field
from math import dist, isfinite
from statistics import median
from typing import List

import cv2
import mediapipe as mp
import numpy as np


@dataclass(frozen=True)
class FaceBox:
    x: int
    y: int
    w: int
    h: int
    landmarks: tuple[tuple[float, float], ...] = ()
    confidence: float = field(default=0.5, compare=False)

    def translated(self, x: int, y: int) -> FaceBox:
        return FaceBox(self.x + x, self.y + y, self.w, self.h,
                       tuple((px + x, py + y) for px, py in self.landmarks), self.confidence)


def _frontal_score(face: FaceBox) -> float:
    """Estimate pose from eye tilt and the nose's offset along the eye line."""
    if len(face.landmarks) != 3 or not all(isfinite(v) for p in face.landmarks for v in p):
        return 0.5
    left, right, nose = face.landmarks
    span = dist(left, right)
    if span < 2:
        return 0.5
    dx, dy = right[0] - left[0], right[1] - left[1]
    nose_position = ((nose[0] - left[0]) * dx + (nose[1] - left[1]) * dy) / (span * span)
    return max(0.0, 1.0 - 2 * abs(nose_position - 0.5) - abs(dy) / span)


def face_quality(frame: np.ndarray, face: FaceBox) -> float:
    """Heuristic [0, 1] for ranking fresh views of the same track in profile D."""
    height, width = frame.shape[:2]
    x1, y1 = max(0, face.x), max(0, face.y)
    x2, y2 = min(width, face.x + face.w), min(height, face.y + face.h)
    short_side = min(x2 - x1, y2 - y1)
    if short_side < 3:
        return 0.0

    # Measure only the face. Background texture in the padded crop can mask blur.
    region = frame[y1:y2, x1:x2]
    if max(region.shape[:2]) > 64:
        region = cv2.resize(region, (64, 64), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(region, cv2.COLOR_BGR2GRAY)
    variance = float(cv2.Laplacian(gray, cv2.CV_32F).var())
    sharpness = variance / (variance + 100.0)
    exposure = 1.0 - abs(cv2.mean(gray)[0] - 127.5) / 127.5
    size = min(1.0, short_side / 112.0)
    confidence = min(1.0, max(0.0, face.confidence)) if isfinite(face.confidence) else 0.5
    score = (0.30 * sharpness + 0.25 * _frontal_score(face) + 0.20 * size
             + 0.15 * confidence + 0.10 * exposure)
    if x1 == 0 or y1 == 0 or x2 == width or y2 == height:
        score *= 0.8
    return score


@dataclass(frozen=True)
class FaceCrop:
    # face: bbox лица в координатах исходного кадра
    face: FaceBox
    # crop_box: bbox вырезки (голова/контекст) в координатах исходного кадра
    crop_box: FaceBox
    # face_in_crop: bbox лица в координатах уже отправляемого crop-изображения
    face_in_crop: FaceBox
    # image: сам crop (BGR)
    image: np.ndarray


class FaceDetector:
    """
    Детектор лиц на основе MediaPipe Face Detection.

    model_selection=1 — full-range модель (до 5 м), оптимальна для аудитории.
    model_selection=0 — short-range (до 2 м), чуть быстрее, для съёмки вблизи.

    Поддерживает тайлинг: кадр разбивается на перекрывающиеся фрагменты,
    каждый обрабатывается отдельно, результаты мержатся через NMS.
    Это позволяет находить мелкие лица в больших кадрах (1080p+).
    """

    def __init__(
        self,
        min_confidence: float = 0.5,
        model_selection: int = 1,
        tile_enabled: bool = False,
        tile_cols: int = 2,
        tile_rows: int = 2,
        tile_overlap: float = 0.3,
        tile_nms_iou: float = 0.4,
        tile_min_face_px: int = 20,
        tile_every_n_frames: int = 1,
        far_regions: list[tuple[float, float, float, float]] | None = None,
        browser_region: tuple[float, float, float, float] | None = None,
        browser_center_region: tuple[float, float, float, float] | None = None,
    ):
        self._min_confidence = float(min_confidence)
        self._model_selection = int(model_selection)
        self._tile_enabled = tile_enabled
        self._tile_cols = max(1, tile_cols)
        self._tile_rows = max(1, tile_rows)
        self._tile_overlap = max(0.0, min(0.5, tile_overlap))
        self._tile_nms_iou = tile_nms_iou
        self._tile_min_face_px = tile_min_face_px
        self._tile_every_n_frames = max(1, tile_every_n_frames)
        self._far_regions = tuple(far_regions or ())
        self._browser_region = browser_region
        self._browser_center_region = browser_center_region
        self._frame_counter = 0
        self._last_detection_used_tiles = False
        self.last_detection_stats: dict[str, int | float] = {}

        _mp_face = mp.solutions.face_detection
        self._detector = _mp_face.FaceDetection(
            model_selection=self._model_selection,
            min_detection_confidence=self._min_confidence,
        )
        self._browser_region_detector = (
            _mp_face.FaceDetection(model_selection=0, min_detection_confidence=0.50)
            if browser_region is not None else None
        )

    def _detect_single(self, bgr: np.ndarray, *, model=None) -> List[FaceBox]:
        """Run MediaPipe on a single image region."""
        h_img, w_img = bgr.shape[:2]
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        engine = self._detector if model is None else model
        results = engine.process(rgb)

        faces: List[FaceBox] = []
        if not results.detections:
            return faces

        for det in results.detections:
            bb = det.location_data.relative_bounding_box
            x = int(max(0.0, bb.xmin) * w_img)
            y = int(max(0.0, bb.ymin) * h_img)
            fw = int(min(bb.width, 1.0 - max(0.0, bb.xmin)) * w_img)
            fh = int(min(bb.height, 1.0 - max(0.0, bb.ymin)) * h_img)
            if fw > 0 and fh > 0:
                # MediaPipe orders the points as right eye, left eye, nose, then others.
                points = det.location_data.relative_keypoints[:3]
                landmarks = tuple((point.x * w_img, point.y * h_img) for point in points)
                scores = getattr(det, "score", ())
                faces.append(FaceBox(x, y, fw, fh, landmarks, scores[0] if scores else 0.5))

        return faces

    def detect_browser_region(
        self, bgr: np.ndarray, faces: List[FaceBox], *, region: tuple[float, float, float, float] | None = None,
    ) -> List[FaceBox]:
        """Merge one short-range pass on the configured browser crop into the current detections."""
        if self._browser_region_detector is None:
            return faces

        h, w = bgr.shape[:2]
        rx, ry, rw, rh = region if region is not None else self._browser_region
        width, height = round(rw * w), round(rh * h)
        if min(width, height) < 1:
            return faces
        x1, y1 = min(round(rx * w), w - width), min(round(ry * h), h - height)

        started = time.perf_counter()
        candidates = self._detect_single(bgr[y1:y1 + height, x1:x1 + width], model=self._browser_region_detector)
        stats = self.last_detection_stats
        stats["model_passes"] += 1
        stats.update(browser_region_passes=1, browser_region_candidates=len(candidates),
                     browser_region_faces=0, browser_region_ms_total=(time.perf_counter() - started) * 1000)
        translated = [face.translated(x1, y1) for face in candidates]
        eligible = [face for face in translated if min(face.w, face.h) >= 20]
        stats["browser_region_rejected_small"] = len(translated) - len(eligible)
        # Repeated detections of one face must not create spurious ambiguity.
        region_faces = self.merge_faces(eligible, require_matching_landmarks=True)
        stats["browser_region_internal_duplicates"] = len(eligible) - len(region_faces)

        # Consider only cross-model pairs. Ambiguous matches can be neighbors, so
        # remove a candidate only if it and its primary match have no other match.
        matches = [[index for index, primary in enumerate(faces) if self._same_browser_region_face(primary, face)]
                   for face in region_faces]
        primary_counts = Counter(index for indices in matches for index in indices)
        new_faces = [face for face, indices in zip(region_faces, matches)
                     if len(indices) != 1 or primary_counts[indices[0]] != 1]
        stats["browser_region_duplicates"] = len(region_faces) - len(new_faces)
        stats["duplicates_merged"] += len(eligible) - len(new_faces)

        if self._browser_center_region is not None:
            rx, ry, rw, rh = self._browser_center_region
            accepted = [face for face in new_faces
                        if rx * w <= face.x + face.w / 2 <= (rx + rw) * w
                        and ry * h <= face.y + face.h / 2 <= (ry + rh) * h]
            stats["browser_region_center_rejected"] = len(new_faces) - len(accepted)
            new_faces = accepted
        stats["browser_region_faces"] = len(new_faces)
        return faces + new_faces

    @classmethod
    def _same_browser_region_face(cls, a: FaceBox, b: FaceBox) -> bool:
        if cls._nested_duplicate(a, b) or cls._nested_duplicate(b, a):
            return True
        if (min(a.w, a.h, b.w, b.h) <= 0
                or max(a.w, b.w) > 1.8 * min(a.w, b.w)
                or max(a.h, b.h) > 1.8 * min(a.h, b.h)):
            return False
        smaller = min((a, b), key=lambda face: (face.w * face.h, min(face.w, face.h)))
        short_side = min(smaller.w, smaller.h)
        if cls._intersection(a, b) < 0.85 * smaller.w * smaller.h:
            return False
        if dist((a.x + a.w / 2, a.y + a.h / 2), (b.x + b.w / 2, b.y + b.h / 2)) > 0.30 * short_side:
            return False
        if any(len(face.landmarks) != 3 or not all(isfinite(value) for point in face.landmarks for value in point)
               for face in (a, b)):
            return False
        return median(dist(p, q) for p, q in zip(a.landmarks, b.landmarks)) <= 0.35 * short_side

    @staticmethod
    def _intersection(a: FaceBox, b: FaceBox) -> int:
        x1 = max(a.x, b.x)
        y1 = max(a.y, b.y)
        x2 = min(a.x + a.w, b.x + b.w)
        y2 = min(a.y + a.h, b.y + b.h)
        return max(0, x2 - x1) * max(0, y2 - y1)

    @staticmethod
    def _iou(a: FaceBox, b: FaceBox) -> float:
        """Intersection over Union for two bounding boxes."""
        inter = FaceDetector._intersection(a, b)
        if inter == 0:
            return 0.0
        area_a = a.w * a.h
        area_b = b.w * b.h
        return inter / (area_a + area_b - inter)

    @staticmethod
    def _same_landmarks(a: FaceBox, b: FaceBox) -> bool | None:
        for face in (a, b):
            if len(face.landmarks) != 3 or not all(
                isfinite(value) for point in face.landmarks for value in point
            ):
                return None
        scale = min(dist(*a.landmarks[:2]), dist(*b.landmarks[:2]))
        if scale < 2:
            return None
        offsets = [dist(p, q) / scale for p, q in zip(a.landmarks, b.landmarks)]
        if max(offsets) <= 0.35:
            return True
        if sum(offset >= 0.75 for offset in offsets) >= 2:
            return False
        return None

    @classmethod
    def _nested_duplicate(cls, small: FaceBox, large: FaceBox) -> bool:
        small_area = small.w * small.h
        if (small_area <= 0 or large.w * large.h < 1.6 * small_area
                or cls._intersection(small, large) < 0.85 * small_area):
            return False
        centers = ((small.x + small.w / 2, small.y + small.h / 2),
                   (large.x + large.w / 2, large.y + large.h / 2))
        return dist(*centers) <= 0.35 * min(small.w, small.h) and cls._same_landmarks(small, large) is True

    def merge_faces(self, faces: List[FaceBox], *, require_matching_landmarks: bool = False) -> List[FaceBox]:
        """Prefer the tighter box for a confirmed nested duplicate."""
        if len(faces) <= 1:
            return faces
        sorted_faces = sorted(faces, key=lambda f: f.w * f.h, reverse=True)
        keep: List[FaceBox] = []
        matching_landmarks = (True,) if require_matching_landmarks else (True, None)
        for index, face in enumerate(sorted_faces):
            if any(self._nested_duplicate(small, face) for small in sorted_faces[index + 1:]):
                continue
            if not any(self._iou(face, kept) >= self._tile_nms_iou
                       and self._same_landmarks(face, kept) in matching_landmarks for kept in keep):
                keep.append(face)
        return keep

    def _merge_detections(self, faces: List[FaceBox]) -> List[FaceBox]:
        merged = self.merge_faces(faces)
        self.last_detection_stats["duplicates_merged"] = len(faces) - len(merged)
        return merged

    def _generate_tiles(self, h: int, w: int) -> List[tuple]:
        """Generate (x_offset, y_offset, tile_w, tile_h) for overlapping tiles."""
        cols = self._tile_cols
        rows = self._tile_rows
        overlap = self._tile_overlap

        tile_w = int(w / (cols - overlap * (cols - 1))) if cols > 1 else w
        tile_h = int(h / (rows - overlap * (rows - 1))) if rows > 1 else h
        # Ensure tiles aren't larger than the frame
        tile_w = min(tile_w, w)
        tile_h = min(tile_h, h)

        step_x = int(tile_w * (1.0 - overlap)) if cols > 1 else 0
        step_y = int(tile_h * (1.0 - overlap)) if rows > 1 else 0

        tiles = []
        for r in range(rows):
            for c in range(cols):
                x_off = min(c * step_x, w - tile_w) if step_x > 0 else 0
                y_off = min(r * step_y, h - tile_h) if step_y > 0 else 0
                tiles.append((x_off, y_off, tile_w, tile_h))
        return tiles

    def detect(self, bgr: np.ndarray, *, frame_number: int | None = None) -> List[FaceBox]:
        self._last_detection_used_tiles = False
        self.last_detection_stats = {
            "full_frame_frames": 1, "full_frame_faces": 0, "full_frame_empty_frames": 0,
            "tile_frames": 0, "tile_only_frames": 0, "tile_empty_frames": 0,
            "tile_candidates": 0, "tile_rejected_small": 0, "model_passes": 1,
            "far_region_frames": 0, "far_region_passes": 0, "far_region_candidates": 0,
            "far_region_faces": 0, "far_region_0_faces": 0, "far_region_1_faces": 0,
            "far_region_ms_total": 0.0,
            "browser_region_passes": 0, "browser_region_candidates": 0,
            "browser_region_rejected_small": 0, "browser_region_internal_duplicates": 0,
            "browser_region_faces": 0, "browser_region_duplicates": 0,
            "browser_region_center_rejected": 0, "browser_region_ms_total": 0.0,
        }
        # Always run full-frame detection
        full_faces = self._detect_single(bgr)
        self.last_detection_stats["full_frame_faces"] = len(full_faces)
        self.last_detection_stats["full_frame_empty_frames"] = int(not full_faces)

        if not self._tile_enabled:
            return self._detect_far(bgr, full_faces)

        # Tiled detection only every N frames to reduce CPU load
        if frame_number is None:
            self._frame_counter += 1
            frame_number = self._frame_counter
        if frame_number % self._tile_every_n_frames != 0:
            return self._detect_far(bgr, full_faces)

        # Tiled detection for small faces
        self._last_detection_used_tiles = True
        self.last_detection_stats["tile_frames"] = 1
        h_img, w_img = bgr.shape[:2]
        tiles = self._generate_tiles(h_img, w_img)
        tile_faces: List[FaceBox] = []

        for x_off, y_off, tw, th in tiles:
            tile = bgr[y_off:y_off + th, x_off:x_off + tw]
            detected = self._detect_single(tile)
            self.last_detection_stats["model_passes"] += 1
            for f in detected:
                self.last_detection_stats["tile_candidates"] += 1
                # Translate to full-frame coordinates
                global_face = f.translated(x_off, y_off)
                # Skip very small detections (likely noise)
                if global_face.w >= self._tile_min_face_px and global_face.h >= self._tile_min_face_px:
                    tile_faces.append(global_face)
                else:
                    self.last_detection_stats["tile_rejected_small"] += 1

        # Merge full-frame and tiled detections via NMS
        all_faces = full_faces + tile_faces
        # A frame rescued by tiles had no full-frame detections at all.
        self.last_detection_stats["tile_only_frames"] = int(not full_faces and bool(tile_faces))
        self.last_detection_stats["tile_empty_frames"] = int(not all_faces)
        return self._merge_detections(all_faces)

    def _detect_far(self, bgr: np.ndarray, full_faces: List[FaceBox]) -> List[FaceBox]:
        if not self._far_regions:
            return self._merge_detections(full_faces)
        started = time.perf_counter()
        h_img, w_img = bgr.shape[:2]
        found = []
        self.last_detection_stats["far_region_frames"] = 1
        for index, (rx, ry, rw, rh) in enumerate(self._far_regions):
            x, y = int(rx * w_img), int(ry * h_img)
            x2, y2 = min(w_img, int((rx + rw) * w_img)), min(h_img, int((ry + rh) * h_img))
            if x2 <= x or y2 <= y:
                continue
            candidates = self._detect_single(bgr[y:y2, x:x2])
            self.last_detection_stats["model_passes"] += 1
            self.last_detection_stats["far_region_passes"] += 1
            self.last_detection_stats["far_region_candidates"] += len(candidates)
            accepted = [face.translated(x, y) for face in candidates
                        if face.w >= self._tile_min_face_px and face.h >= self._tile_min_face_px]
            self.last_detection_stats[f"far_region_{index}_faces"] = len(accepted)
            found.extend(accepted)
        self.last_detection_stats["far_region_faces"] = len(found)
        self.last_detection_stats["far_region_ms_total"] = (time.perf_counter() - started) * 1000
        return self._merge_detections(full_faces + found)

    @property
    def last_detection_used_tiles(self) -> bool:
        return self._last_detection_used_tiles

    def detect_near(self, bgr: np.ndarray, previous: FaceBox) -> List[FaceBox]:
        """One MediaPipe pass on a 4x square in the current, original-size frame."""
        h, w = bgr.shape[:2]
        side = min(4 * max(previous.w, previous.h), w, h)
        if side <= 0:
            return []
        x = max(0, min(previous.x + previous.w // 2 - side // 2, w - side))
        y = max(0, min(previous.y + previous.h // 2 - side // 2, h - side))
        return [face.translated(x, y)
                for face in self._detect_single(bgr[y:y + side, x:x + side])]

    @staticmethod
    def annotate(bgr: np.ndarray, faces: List[FaceBox]) -> np.ndarray:
        out = bgr.copy()
        for f in faces:
            cv2.rectangle(out, (f.x, f.y), (f.x + f.w, f.y + f.h), (0, 220, 0), 2)
        return out

    @staticmethod
    def crop_faces(
            bgr: np.ndarray,
            faces: List[FaceBox],
            *,
            pad_x_ratio: float = 0.35,
            pad_y_ratio: float = 0.35,
            top_extra_ratio: float = 0.60,
            bottom_extra_ratio: float = 0.25,
            make_square: bool = True,
    ) -> List[FaceCrop]:
        crops: List[FaceCrop] = []
        h_img, w_img = bgr.shape[:2]

        for f in faces:
            pad_x = int(max(0.0, float(pad_x_ratio)) * f.w)
            pad_y = int(max(0.0, float(pad_y_ratio)) * f.h)
            top_extra = int(max(0.0, float(top_extra_ratio)) * f.h)
            bottom_extra = int(max(0.0, float(bottom_extra_ratio)) * f.h)

            x1 = max(0, f.x - pad_x)
            x2 = min(w_img, f.x + f.w + pad_x)
            y1 = max(0, f.y - pad_y - top_extra)
            y2 = min(h_img, f.y + f.h + pad_y + bottom_extra)

            if make_square:
                cw = x2 - x1
                ch = y2 - y1
                if cw > 0 and ch > 0:
                    if cw > ch:
                        need = cw - ch
                        up = need // 2
                        down = need - up
                        y1 = max(0, y1 - up)
                        y2 = min(h_img, y2 + down)
                    elif ch > cw:
                        need = ch - cw
                        left = need // 2
                        right = need - left
                        x1 = max(0, x1 - left)
                        x2 = min(w_img, x2 + right)

            if x2 <= x1 or y2 <= y1:
                continue

            crop_img = bgr[y1:y2, x1:x2]
            crop_box = FaceBox(x=x1, y=y1, w=(x2 - x1), h=(y2 - y1))
            face_in_crop = f.translated(-x1, -y1)

            crops.append(FaceCrop(face=f, crop_box=crop_box, face_in_crop=face_in_crop, image=crop_img))

        return crops
