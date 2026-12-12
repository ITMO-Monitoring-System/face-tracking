import unittest

import cv2
import numpy as np

from app.camera_shift import BrowserCameraShift, BrowserRegion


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
    def test_follow_round_trips_stops_and_reversals(self):
        frame = textured_frame()
        estimator = BrowserCameraShift()
        window = BrowserRegion((.25, .25, .25, .25))
        # Two steps forward, reverse, stop for more than three frames and repeat.
        positions = [0] + [1, 2, 1, 0, 0, 0, 0, 0] * 4
        for i, step in enumerate(positions):
            image = shift(frame, 14 * step, -8 * step)
            delta = estimator.estimate(image, i, 0.2 * i)
            x, y, w, h = window.update(estimator.status, delta)
            self.assertAlmostEqual(x, .25 + 14 * step / 640, delta=.001)
            self.assertAlmostEqual(y, .25 - 8 * step / 360, delta=.001)
            self.assertEqual((w, h), (.25, .25))
            if i == 0:
                self.assertEqual(estimator.status, "reset")
            elif step == positions[i - 1]:
                self.assertEqual(estimator.status, "stationary")
                self.assertIsNone(estimator.projection)
            elif positions[i - 1] == 2:
                self.assertEqual(estimator.status, "motion")
                self.assertIsNone(estimator.projection)
            else:
                self.assertIsNotNone(delta)
                self.assertEqual(estimator.projection, delta)

    def test_stop_holds_position_but_three_lost_pairs_reset_it(self):
        initial = (.25, .25, .25, .25)
        estimator = BrowserCameraShift()
        window = BrowserRegion(initial)
        frame = textured_frame()
        moved = shift(frame, 20, -8)
        blank = np.full_like(frame, 100)

        def update(i, image):
            delta = estimator.estimate(image, i, 0.2 * i)
            return window.update(estimator.status, delta)

        self.assertEqual(update(1, frame), initial)
        position = update(2, moved)
        self.assertNotEqual(position, initial)
        for i in range(3, 10):
            self.assertEqual(update(i, moved), position)
            self.assertEqual(estimator.status, "stationary")
        for i in range(10, 13):
            self.assertEqual(update(i, blank), position if i < 12 else initial)
            self.assertEqual(estimator.status, "lost")
            self.assertIsNone(estimator.projection)

    def test_zoom_both_directions_resets_window_and_projection(self):
        frame = textured_frame()
        moved = shift(frame, 16, 6)
        zoomed = cv2.warpAffine(moved, cv2.getRotationMatrix2D((320, 180), 0, 1.5), (640, 360))
        initial = (.25, .25, .25, .25)
        window = BrowserRegion(initial)
        estimator = BrowserCameraShift()
        for i, image in enumerate([frame, moved, zoomed, shift(zoomed, -12, 4), moved]):
            delta = estimator.estimate(image, i, .2 * i)
            region = window.update(estimator.status, delta)
            if i in (0, 2, 4):
                self.assertEqual(estimator.status, "reset")
                self.assertIsNone(estimator.projection)
                self.assertIsNone(delta)
                self.assertEqual(region, initial)
            else:
                self.assertIsNotNone(estimator.projection)
                self.assertNotEqual(region, initial)

    def test_window_keeps_fractional_position_and_size_at_edges(self):
        window = BrowserRegion((.5, .25, .25, .25))
        delta = {"from_input_sequence": 1, "dx": .10004, "dy": -.10004}
        for _ in range(2):
            x, y, w, h = window.update("motion", delta)
        self.assertAlmostEqual(x, .70008)
        self.assertAlmostEqual(y, .04992)
        self.assertEqual(window.update("motion", delta), (.75, 0., .25, .25))
        for _ in range(8):
            region = window.update("motion", {**delta, "dx": -.1, "dy": .1})
        self.assertEqual(region, (0., .75, .25, .25))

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
        self.assertIsNone(estimator.projection)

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
        self.assertEqual(estimator.status, "reset")
        self.assertEqual(estimator.estimate(frame, 4, 10.4)["from_input_sequence"], 3)

        self.assertIsNone(estimator.estimate(moved, 5, 11.5))
        self.assertEqual(estimator.estimate(frame, 6, 11.7)["from_input_sequence"], 5)

        larger = cv2.resize(frame, (1280, 720))
        self.assertIsNone(estimator.estimate(larger, 7, 11.9))
        self.assertEqual(estimator.status, "reset")
        self.assertIsNone(estimator.projection)
        moved_larger = shift(larger, 24, 8)
        self.assertEqual(estimator.estimate(moved_larger, 8, 12.1)["from_input_sequence"], 7)
        self.assertIsNone(BrowserCameraShift().estimate(moved_larger, 8, 12.1))
