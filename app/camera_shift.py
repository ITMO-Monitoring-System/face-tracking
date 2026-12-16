"""Estimate a translation shared across a browser camera frame."""

from collections import deque
from dataclasses import dataclass
from math import ceil, floor, hypot
from typing import Literal, TypedDict

import cv2
import numpy as np


class CameraShift(TypedDict):
    from_input_sequence: int
    dx: float
    dy: float


MotionStatus = Literal["reset", "lost", "stationary", "motion"]
Region = tuple[float, float, float, float]
_MIN_BROWSER_SHIFT = 0.004
_MIN_REGION_TRAVEL = 0.004
_REGION_JITTER = 0.00125  # About one pixel on each axis at Full HD.
_MAX_TRANSLATION = 0.12


class BrowserRegion:
    """Integrate measured motion independently of crop stabilization and clipping."""

    def __init__(self, initial: Region) -> None:
        self._initial = self._rest = self._target = self._window = initial
        self._velocity: tuple[float, float] | None = None
        self._lost = 0
        self._anchored = True

    @property
    def visible(self) -> bool:
        # Rounding removes arithmetic noise at the half-open right/bottom edges.
        x, y, w, h = self._initial if self._lost >= 3 else self._target
        return (self._anchored and 0 <= round(x + w / 2, 12) < 1
                and 0 <= round(y + h / 2, 12) < 1)

    @property
    def searchable(self) -> bool:
        # A geometric fallback on weak texture is not a measured position.
        return not self._lost and self.visible

    def _move(self, dx: float, dy: float) -> None:
        x, y, w, h = self._target
        x0, y0 = self._window[:2]
        x1, y1 = x + dx, y + dy
        if not (-1 <= x1 + w / 2 <= 2 and -1 <= y1 + h / 2 <= 2):
            self._anchored = False
            return
        self._target = x1, y1, w, h
        # A closed path ends at the measured resting position even when the
        # last step alone would have been held by the jitter filter.
        for origin in (self._rest, self._initial):
            if hypot(x1 - origin[0], y1 - origin[1]) < 1e-12:
                self._window = origin
                self._velocity = None
                return

        # A single small excursion can be jitter. Follow sustained travel,
        # including a turn, once two samples are clear of the resting window.
        # Always copy the absolute target; never apply a pending delta twice.
        previous_gap = hypot(x - x0, y - y0)
        gap = hypot(x1 - x0, y1 - y0)
        steady = (self._velocity is not None and
                  hypot(dx - self._velocity[0], dy - self._velocity[1]) <= .5 * hypot(dx, dy))
        if gap >= _MIN_REGION_TRAVEL or steady or min(previous_gap, gap) > _REGION_JITTER:
            self._window = self._target
            self._velocity = dx, dy
        else:
            self._velocity = None

    def update(self, status: MotionStatus, shift: CameraShift | None) -> Region:
        self._lost = self._lost + 1 if status == "lost" else 0
        if status == "reset":
            self._rest = self._target = self._window = self._initial
            self._anchored = True
        if self._anchored and status == "motion" and shift is not None:
            self._move(shift["dx"], shift["dy"])
        else:
            self._velocity = None
            if status == "stationary":
                # A stop confirms a fractional remainder. Even a held remainder
                # stays in the integral and contributes to the next movement.
                x, y = self._target[:2]
                if self._window != self._rest or hypot(x - self._window[0], y - self._window[1]) > _REGION_JITTER:
                    self._window = self._target
                self._rest = self._window
        # Preserve the old fallback geometry after three lost pairs, but never
        # search it or use it as an origin for the return path.
        x, y, w, h = self._initial if self._lost >= 3 else self._window
        return max(0., min(1. - w, x)), max(0., min(1. - h, y)), w, h


@dataclass(frozen=True)
class _Sample:
    input_sequence: int
    timestamp: float
    frame_wh: tuple[int, int]
    gray: np.ndarray


_GRID_ROWS = 3
_GRID_COLS = 4
_MAX_FRAME_GAP_SECONDS = 0.6


def _corners_by_cell(gray: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    height, width = gray.shape
    corners = []
    cells = []
    for row in range(_GRID_ROWS):
        y1 = row * height // _GRID_ROWS
        y2 = (row + 1) * height // _GRID_ROWS
        for col in range(_GRID_COLS):
            x1 = col * width // _GRID_COLS
            x2 = (col + 1) * width // _GRID_COLS
            found = cv2.goodFeaturesToTrack(
                gray[y1:y2, x1:x2], maxCorners=10, qualityLevel=0.03, minDistance=6,
            )
            if found is not None:
                corners.extend(found[:, 0, :] + np.array([x1, y1], dtype=np.float32))
                cells.extend([row * _GRID_COLS + col] * len(found))
    return np.asarray(corners, dtype=np.float32).reshape(-1, 1, 2), np.asarray(cells)


def _spans_frame(cells: np.ndarray) -> bool:
    return (len(cells) >= 6 and len(np.unique(cells // _GRID_COLS)) >= 2
            and len(np.unique(cells % _GRID_COLS)) >= 3)


def _usable_reference(gray: np.ndarray) -> bool:
    # A clock on a black preview has contrast but cannot anchor the camera.
    points, cells = _corners_by_cell(gray)
    return len(points) >= 20 and _spans_frame(np.flatnonzero(np.bincount(cells) >= 2))


def _common_translation(previous: np.ndarray, current: np.ndarray) -> tuple[float, float] | None:
    points, cells = _corners_by_cell(previous)
    if len(points) < 20:
        return None

    moved, status, _ = cv2.calcOpticalFlowPyrLK(previous, current, points, None)
    if moved is None or status is None:
        return None
    forward_ok = status.ravel().astype(bool) & np.isfinite(moved).all(axis=(1, 2))
    points, moved, cells = points[forward_ok], moved[forward_ok], cells[forward_ok]
    if len(points) < 20:
        return None

    returned, status, _ = cv2.calcOpticalFlowPyrLK(current, previous, moved, None)
    if returned is None or status is None:
        return None
    stable = status.ravel().astype(bool) & (np.linalg.norm((returned - points)[:, 0, :], axis=1) <= 1.0)
    shifts = (moved - points)[stable, 0, :]
    if len(shifts) < 20:
        return None

    # A majority must agree on both components, including points spread over the view.
    center = np.median(shifts, axis=0)
    tolerance = min(1.5, max(0.35, 0.5 * float(np.linalg.norm(center))))
    agrees = np.linalg.norm(shifts - center, axis=1) <= tolerance
    if agrees.sum() < max(16, 0.65 * len(shifts)):
        return None

    stable_cells = cells[stable]
    cell_count = _GRID_ROWS * _GRID_COLS
    tracked_counts = np.bincount(stable_cells, minlength=cell_count)
    agreeing_counts = np.bincount(stable_cells[agrees], minlength=cell_count)
    agreeing_cells = np.flatnonzero((agreeing_counts >= 2) & (2 * agreeing_counts >= tracked_counts))
    if not _spans_frame(agreeing_cells):
        return None

    height, width = previous.shape
    dx, dy = np.median(shifts[agrees], axis=0)
    dx, dy = float(dx) / width, float(dy) / height
    if not hypot(dx, dy) <= _MAX_TRANSLATION:
        return None
    return dx, dy


def _peak_offset(left: float, peak: float, right: float) -> float:
    # Vertex of a parabola fitted to the three samples nearest the maximum.
    curvature = 2 * peak - left - right
    return .5 * (right - left) / curvature if curvature > 0 else 0.


def _unique_peak(scores: np.ndarray, px: int, py: int, peak: float) -> bool:
    scores[max(0, py-2):py+3, max(0, px-2):px+3] = -1
    return peak - scores.max() >= .1


def _register_region(reference: np.ndarray, current: np.ndarray) -> tuple[tuple[float, float] | None, bool]:
    """Recover a translation for the crop only, or flag a strong scene change."""
    h, w = reference.shape
    x, y = w // 4, h // 4
    # A translation can lie halfway between two samples after downscaling.
    # Limit aliasing before fitting the peak and verify the actual overlap.
    reference = cv2.GaussianBlur(reference, (5, 5), 1)
    current = cv2.GaussianBlur(current, (5, 5), 1)
    template = reference[y:-y, x:-x]
    if template.std() < 2 or current.std() < 2:
        return None, False
    # Search wider than the accepted range. A strong but out-of-range shift
    # is loss of support, not evidence that the scene itself was replaced.
    scores = cv2.matchTemplate(current, template, cv2.TM_CCOEFF_NORMED)
    _, peak, _, (px, py) = cv2.minMaxLoc(scores)
    if peak < .4:
        # A long pan can move the centre out of the search range altogether.
        # Remaining shared texture is enough to rule out a cut, but cannot
        # on its own establish a new position for the detector.
        for top in (0, h - y):
            for left in (0, w - x):
                tile = reference[top:top+y, left:left+x]
                if tile.std() >= 2 and cv2.matchTemplate(current, tile, cv2.TM_CCOEFF_NORMED).max() >= .6:
                    return None, False
        return None, True
    if peak < .85 or not (0 < px < scores.shape[1]-1 and 0 < py < scores.shape[0]-1):
        return None, False
    dx = px - x + _peak_offset(float(scores[py, px-1]), peak, float(scores[py, px+1]))
    dy = py - y + _peak_offset(float(scores[py-1, px]), peak, float(scores[py+1, px]))
    if hypot(dx / w, dy / h) > _MAX_TRANSLATION:
        return None, False
    if not _unique_peak(scores, px, py, peak):
        # Entering/leaving a flat border can make just one template ambiguous.
        # Require a unique reverse match at the inverse displacement.
        reverse = cv2.matchTemplate(reference, current[y:-y, x:-x], cv2.TM_CCOEFF_NORMED)
        _, best, _, (rx, ry) = cv2.minMaxLoc(reverse)
        if (best < .85 or hypot(rx - x + dx, ry - y + dy) > 1
                or not _unique_peak(reverse, rx, ry, best)):
            return None, False

    # A single moving object must not establish the camera transform. Verify
    # aligned texture in widely separated parts of the whole overlap.
    aligned = cv2.warpAffine(reference, np.float32([[1, 0, dx], [0, 1, dy]]), (w, h))
    rows = slice(max(0, ceil(dy)), min(h, h + floor(dy)))
    cols = slice(max(0, ceil(dx)), min(w, w + floor(dx)))
    a, b = aligned[rows, cols], current[rows, cols]
    cells = []
    for row in range(_GRID_ROWS):
        rows = slice(row * a.shape[0] // _GRID_ROWS, (row + 1) * a.shape[0] // _GRID_ROWS)
        for col in range(_GRID_COLS):
            cols = slice(col * a.shape[1] // _GRID_COLS, (col + 1) * a.shape[1] // _GRID_COLS)
            left, right = a[rows, cols], b[rows, cols]
            if left.std() >= 2 and cv2.matchTemplate(left, right, cv2.TM_CCOEFF_NORMED)[0, 0] >= .8:
                cells.append(row * _GRID_COLS + col)
    if not _spans_frame(np.asarray(cells)):
        return None, False
    return (dx / w, dy / h), False


class BrowserCameraShift:
    """Estimate inter-frame hints and a separate, verified displacement for a crop."""

    def __init__(self, *, follow_region: bool = True) -> None:
        self._follow_region = follow_region
        self._reference: _Sample | None = None
        self._previous: _Sample | None = None
        self._position = (0., 0.)
        # At most eight 320x180 grayscale images per following socket.
        self._anchors: deque[tuple[np.ndarray, float, float]] = deque(maxlen=8)
        self.hint: CameraShift | None = None
        self.status: MotionStatus = "reset"
        self.projection: CameraShift | None = None

    def _region_step(self, previous: np.ndarray, current: np.ndarray,
                     shift: tuple[float, float]) -> tuple[float, float]:
        # Repeated subpixel flow has a small systematic bias. Correct the
        # integral only when an older view agrees over the full overlap at
        # the predicted grid offset. Also close small jitter loops this way.
        h, w = current.shape
        if not self._anchors:
            self._position = (0., 0.)
            self._anchors.append((previous, 0., 0.))
        x, y = self._position
        nx, ny = x + shift[0], y + shift[1]
        if hypot(shift[0] * w, shift[1] * h) <= 1.5:
            for image, ax, ay in self._anchors:
                u, v = (nx - ax) * w, (ny - ay) * h
                dx, dy = round(u), round(v)
                if hypot(dx / w, dy / h) > _MAX_TRANSLATION or hypot(u - dx, v - dy) > .25:
                    continue
                a = image[max(0, -dy):min(h, h-dy), max(0, -dx):min(w, w-dx)]
                b = current[max(0, dy):min(h, h+dy), max(0, dx):min(w, w+dx)]
                threshold = .997 if dx or dy else .9999
                if a.std() >= 2 and cv2.matchTemplate(b, a, cv2.TM_CCOEFF_NORMED)[0, 0] >= threshold:
                    nx, ny = ax + dx / w, ay + dy / h
                    shift = nx - x, ny - y
                    break
        self._position = nx, ny
        self._anchors.append((current, nx, ny))
        return shift

    def estimate(self, image: np.ndarray, input_sequence: int, timestamp: float) -> CameraShift | None:
        """Return the crop displacement and prepare optional browser hints."""
        self.status = "reset"
        previous_shift = self.hint
        self.hint = self.projection = None
        height, width = image.shape[:2]
        frame_wh = (width, height)
        previous, self._previous = self._previous, None
        reference, self._reference = self._reference, None
        recovered = False
        scale = min(320 / width, 180 / height, 1.0)
        reduced_wh = (round(width * scale), round(height * scale))
        if min(reduced_wh) < 32:
            if self._follow_region:
                self.status = "lost"
            self._previous = None
            self._anchors.clear()
            return None

        try:
            reduced = cv2.resize(image, reduced_wh, interpolation=cv2.INTER_AREA)
            gray = cv2.cvtColor(reduced, cv2.COLOR_BGR2GRAY)
            self._previous = _Sample(input_sequence, timestamp, frame_wh, gray)
            if (previous is None or input_sequence != previous.input_sequence + 1 or
                    frame_wh != previous.frame_wh or not 0 <= timestamp - previous.timestamp <= _MAX_FRAME_GAP_SECONDS):
                self._anchors.clear()
                return None
            if reference is not None:
                previous = reference
                recovered = True
            shift = _common_translation(previous.gray, gray)
            if self._follow_region and shift is None:
                # Bridge gaps directly from the last measured frame. A good
                # relative step between two unanchored frames is insufficient.
                shift, cut = _register_region(previous.gray, gray)
                if shift is None:
                    if not self._anchors:
                        # No pair has established a position yet. Keep a good
                        # first view through a blackout, but never pin a rejected
                        # preview over newer, usable samples just because it had
                        # enough corners. Require a verified pair to resume.
                        self.status = "lost"
                        if not _usable_reference(gray) and _usable_reference(previous.gray):
                            self._reference = previous
                    elif cut and reference is None and _usable_reference(gray):
                        self._anchors.clear()
                    else:
                        self.status = "lost"
                        self._reference = previous
                    return None
                recovered = True
            if shift is None:
                if (previous.gray.std() < 2 or gray.std() < 2 or
                        cv2.matchTemplate(previous.gray, gray, cv2.TM_CCOEFF_NORMED)[0, 0] >= .8):
                    self.status = "lost"
                return None
            distance = hypot(*shift)
            crop_step = (self._region_step(previous.gray, gray, shift)
                         if self._follow_region and distance >= .0001 else shift)
        except cv2.error:
            if self._follow_region:
                self.status = "lost"
                if self._previous is not None:
                    if self._anchors:
                        self._reference = previous
                    return None
            self._previous = None
            self._anchors.clear()
            return None
        if distance < 0.0001:  # Subpixel noise below 0.2 px at 1920x1080.
            self.status = "stationary"
            if self._follow_region and not self._anchors:
                # A verified stationary pair is an anchor too, even before a pan.
                self._position = (0., 0.)
                self._anchors.append((gray, 0., 0.))
            return None
        self.status = "motion"
        delta: CameraShift = {"from_input_sequence": previous.input_sequence, "dx": crop_step[0], "dy": crop_step[1]}
        if recovered or distance < _MIN_BROWSER_SHIFT:
            return delta
        self.hint = {**delta, "dx": shift[0], "dy": shift[1]}
        # A reversal still moves the crop, but extrapolation is unsafe on that pair.
        if previous_shift is None or shift[0] * previous_shift["dx"] + shift[1] * previous_shift["dy"] > 0:
            self.projection = self.hint
        return delta
