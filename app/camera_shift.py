"""Estimate a translation shared across a browser camera frame."""

from dataclasses import dataclass
from typing import TypedDict

import cv2
import numpy as np


class CameraShift(TypedDict):
    from_input_sequence: int
    dx: float
    dy: float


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
    if (len(agreeing_cells) < 6 or
            len(np.unique(agreeing_cells // _GRID_COLS)) < 2 or
            len(np.unique(agreeing_cells % _GRID_COLS)) < 3):
        return None

    height, width = previous.shape
    dx, dy = np.median(shifts[agrees], axis=0)
    dx, dy = float(dx) / width, float(dy) / height
    if not 0.004 <= float(np.hypot(dx, dy)) <= 0.12:
        return None
    return dx, dy


class BrowserCameraShift:
    """Keep only the previous reduced frame for one browser WebSocket."""

    def __init__(self) -> None:
        self._previous: _Sample | None = None

    def estimate(self, image: np.ndarray, input_sequence: int, timestamp: float) -> CameraShift | None:
        height, width = image.shape[:2]
        frame_wh = (width, height)
        previous = self._previous
        scale = min(320 / width, 180 / height, 1.0)
        reduced_wh = (round(width * scale), round(height * scale))
        if min(reduced_wh) < 32:
            self._previous = None
            return None

        try:
            reduced = cv2.resize(image, reduced_wh, interpolation=cv2.INTER_AREA)
            gray = cv2.cvtColor(reduced, cv2.COLOR_BGR2GRAY)
            self._previous = _Sample(input_sequence, timestamp, frame_wh, gray)
            if (previous is None or input_sequence != previous.input_sequence + 1 or
                    frame_wh != previous.frame_wh or not 0 <= timestamp - previous.timestamp <= _MAX_FRAME_GAP_SECONDS):
                return None
            shift = _common_translation(previous.gray, gray)
        except cv2.error:
            self._previous = None
            return None
        if shift is None:
            return None
        return {"from_input_sequence": previous.input_sequence, "dx": shift[0], "dy": shift[1]}
