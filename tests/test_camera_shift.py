import unittest

import cv2
import numpy as np

from app.camera_shift import BrowserCameraShift


def textured_frame() -> np.ndarray:
    rng = np.random.default_rng(42)
    frame = np.full((360, 640, 3), 30, dtype=np.uint8)
    for row in range(3):
        for col in range(4):
            for _ in range(14):
                x = int(rng.integers(col * 160 + 15, (col + 1) * 160 - 15))
                y = int(rng.integers(row * 120 + 15, (row + 1) * 120 - 15))
                cv2.rectangle(frame, (x, y), (x + 7, y + 7), (220, 220, 220), -1)
    return frame


def shift(frame: np.ndarray, dx: int, dy: int) -> np.ndarray:
    height, width = frame.shape[:2]
    return cv2.warpAffine(frame, np.float32([[1, 0, dx], [0, 1, dy]]), (width, height),
                          borderMode=cv2.BORDER_REPLICATE)


class CameraShiftTest(unittest.TestCase):
    def test_shared_move_uses_full_frame_units_and_sign(self):
        estimator = BrowserCameraShift()
        frame = textured_frame()
        self.assertIsNone(estimator.estimate(frame, 7, 10.0))
        result = estimator.estimate(shift(frame, -18, 12), 8, 10.2)
        self.assertIsNotNone(result)
        self.assertEqual(result["from_input_sequence"], 7)
        self.assertAlmostEqual(result["dx"], -18 / 640, delta=0.001)
        self.assertAlmostEqual(result["dy"], 12 / 360, delta=0.001)

    def test_stationary_and_local_motion_do_not_generate_shift(self):
        estimator = BrowserCameraShift()
        frame = textured_frame()
        self.assertIsNone(estimator.estimate(frame, 1, 10.0))
        self.assertIsNone(estimator.estimate(frame, 2, 10.2))
        local_motion = frame.copy()
        local_motion[:120, :160] = shift(frame[:120, :160], 20, -8)
        self.assertIsNone(estimator.estimate(local_motion, 3, 10.4))

        one_tile = np.full_like(frame, 30)
        one_tile[:120, :160] = frame[:120, :160]
        self.assertIsNone(estimator.estimate(one_tile, 4, 10.6))
        self.assertIsNone(estimator.estimate(shift(one_tile, 12, 4), 5, 10.8))

    def test_incompatible_motion_does_not_generate_shift(self):
        estimator = BrowserCameraShift()
        frame = textured_frame()
        self.assertIsNone(estimator.estimate(frame, 1, 10.0))
        conflicting = frame.copy()
        conflicting[:, :320] = shift(frame[:, :320], 16, -12)
        conflicting[:, 320:] = shift(frame[:, 320:], -12, 8)
        self.assertIsNone(estimator.estimate(conflicting, 2, 10.2))

    def test_sequence_time_size_and_socket_boundaries_start_new_sample(self):
        estimator = BrowserCameraShift()
        frame = textured_frame()
        moved = shift(frame, 12, 4)
        self.assertIsNone(estimator.estimate(frame, 1, 10.0))
        self.assertIsNone(estimator.estimate(moved, 3, 10.2))
        self.assertEqual(estimator.estimate(frame, 4, 10.4)["from_input_sequence"], 3)

        self.assertIsNone(estimator.estimate(moved, 5, 11.5))
        self.assertEqual(estimator.estimate(frame, 6, 11.7)["from_input_sequence"], 5)

        larger = cv2.resize(frame, (1280, 720))
        self.assertIsNone(estimator.estimate(larger, 7, 11.9))
        moved_larger = shift(larger, 24, 8)
        self.assertEqual(estimator.estimate(moved_larger, 8, 12.1)["from_input_sequence"], 7)
        self.assertIsNone(BrowserCameraShift().estimate(moved_larger, 8, 12.1))
