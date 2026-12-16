import unittest
from unittest.mock import patch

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
    def test_pauses_and_reversals_keep_signed_distance_at_every_cycle(self):
        initial = (.375, .375, .25, .25)
        for sx, sy in ((6., 0.), (0., 3.), (6., -3.)):
            for sign in (-1, 1):
                for cycle in ((1, 0), (1, 0, 0, 1, 0, 0, 0), (2, -1, 0, -1, 0),
                              (1, 1, -.5, -1, .5, -1), (2.125, -1, -.625, -.5)):
                    with self.subTest(step=(sx, sy), sign=sign, cycle=cycle):
                        window = BrowserRegion(initial)
                        total = 0.
                        for i, step in enumerate(cycle * 20):
                            total += sign * step
                            delta = {"from_input_sequence": i, "dx": sign * step * sx / 1920,
                                     "dy": sign * step * sy / 1080}
                            rect = window.update("motion", delta) if step else window.update("stationary", None)
                            self.assertEqual(rect[2:], initial[2:])
                            if (i + 1) % len(cycle) == 0:
                                for j, (pixels, unit) in enumerate(((1920, sx), (1080, sy))):
                                    self.assertEqual(round((rect[j] - initial[j]) * pixels), round(total * unit))

    def test_fractional_stop_and_jitter_on_both_sides_of_a_pan(self):
        initial = (.375, .375, .25, .25)
        for sign in (-1., 1.):
            window = BrowserRegion(initial)
            for i, dx in enumerate([10.25, 4.75, -2.25, 3.875]):
                window.update("motion", {"from_input_sequence": i, "dx": sign * dx / 1920, "dy": 0.})
            end = window.update("stationary", None)
            self.assertAlmostEqual((end[0] - initial[0]) * 1920, sign * 16.625)
            for i, dt in enumerate([1., -2., 1.] * 60, 5):
                self.assertEqual(window.update("motion", {"from_input_sequence": i, "dx": dt / 1920,
                                                           "dy": -dt / 1080}), end)

    def test_opencv_closed_cycles_with_pauses_and_diagonals(self):
        image = textured_frame()
        initial = (.375, .375, .25, .25)
        for dx, dy in ((2, 0), (0, 1), (-2, 1), (2, -1)):
            with self.subTest(step=(dx, dy)):
                est = BrowserCameraShift()
                window = BrowserRegion(initial)
                i = offset = 0
                for n in range(10):
                    for step in (0, 2, -1, 0, 0, -1, 0, 0, 0):
                        offset += step
                        result = est.estimate(shift(image, dx * offset, dy * offset), i, i * .2)
                        pos = window.update(est.status, result)
                        self.assertEqual(pos[2:], initial[2:])
                        self.assertTrue(window.visible)
                        if i and abs(step) < 2 and (dx / 640) ** 2 + (dy / 360) ** 2 < .004 ** 2:
                            self.assertIsNone(est.hint)
                            self.assertIsNone(est.projection)
                        i += 1
                    self.assertAlmostEqual((pos[0] - initial[0]) * 1920, 0, delta=3)
                    self.assertAlmostEqual((pos[1] - initial[1]) * 1080, 0, delta=3)

    def test_weak_first_reference_requires_a_verified_pair(self):
        image = cv2.resize(textured_frame(), (1920, 1080), interpolation=cv2.INTER_NEAREST)
        timer = np.zeros_like(image)
        cv2.putText(timer, "00:00:01", (10, 61), cv2.FONT_HERSHEY_SIMPLEX, 1.8, (255,) * 3, 4)
        band = np.zeros_like(image)
        band[45:105] = image[45:105]
        centre = np.zeros_like(image)
        centre[350:730, 590:1330] = image[350:730, 590:1330]
        for name, first in (("timer", timer), ("band", band), ("centre", centre), ("black", np.zeros_like(image))):
            with self.subTest(first=name):
                est = BrowserCameraShift()
                region = BrowserRegion((.375, .375, .25, .25))
                for i, frame in enumerate([first] + [image] * 27):
                    step = est.estimate(frame, i, .2 * i)
                    crop = region.update(est.status, step)
                    self.assertIsNone(est.hint)
                    self.assertIsNone(est.projection)
                    self.assertIsNone(step)
                    self.assertEqual(region.searchable, i != 1)
                    self.assertEqual(crop, (.375, .375, .25, .25))
                delta = est.estimate(shift(image, 24, 0), 28, .2 * 28)
                self.assertEqual(delta["from_input_sequence"], 27)
                self.assertAlmostEqual(delta["dx"] * 1920, 24., delta=.5)

    def test_centre_texture_crossing_cell_boundaries_and_initial_flow_error_recover(self):
        image = cv2.resize(textured_frame(), (1920, 1080), interpolation=cv2.INTER_NEAREST)
        centre = np.zeros_like(image)
        centre[180:900, 320:1600] = image[180:900, 320:1600]
        inset = np.zeros_like(image)
        inset[108:972, 192:1728] = image[108:972, 192:1728]
        for name, first, error in (("centre", centre, False), ("inset", inset, False),
                                   ("black", np.zeros_like(image), True)):
            with self.subTest(first=name, flow_error=error):
                est = BrowserCameraShift()
                est.estimate(first, 1, 0.)
                if error:
                    with patch("app.camera_shift._common_translation", side_effect=cv2.error):
                        step = est.estimate(image, 2, .2)
                else:
                    step = est.estimate(image, 2, .2)
                self.assertIsNone(step)
                self.assertEqual(est.status, "lost")
                self.assertIsNone(est.hint)
                self.assertIsNone(est.projection)
                self.assertIsNone(est.estimate(image, 3, .4))
                self.assertEqual(est.status, "stationary")
                step = est.estimate(shift(image, 24, 0), 4, .6)
                self.assertEqual(step["from_input_sequence"], 3)
                self.assertAlmostEqual(step["dx"] * 1920, 24., delta=.5)

    def test_useful_first_frame_survives_a_gap_without_any_initial_pan(self):
        frame = textured_frame()
        for stationary in (False, True):
            with self.subTest(stationary=stationary):
                est = BrowserCameraShift()
                est.estimate(frame, 0, 0.)
                i = int(stationary)
                if stationary:
                    est.estimate(frame, i, .2)
                for j in (1, 2, 3):
                    self.assertIsNone(est.estimate(np.zeros_like(frame), i + j, .2 * (i + j)))
                    self.assertEqual(est.status, "lost")
                step = est.estimate(shift(frame, 24, 0), i + 4, .2 * (i + 4))
                self.assertEqual(step["from_input_sequence"], i)
                self.assertAlmostEqual(step["dx"] * 640, 24., delta=.5)
                self.assertIsNone(est.hint)
                self.assertIsNone(est.projection)

    def test_stationary_pair_preserves_anchor_across_a_large_pan(self):
        image = textured_frame()
        est = BrowserCameraShift()
        est.estimate(image, 0, 0.)
        est.estimate(image, 1, .2)
        self.assertEqual(est.status, "stationary")
        for i in range(2, 6):
            self.assertIsNone(est.estimate(shift(image, 112, 0), i, i * .2))
            self.assertEqual(est.status, "lost")
        step = est.estimate(shift(image, 24, 0), 6, 1.2)
        self.assertEqual(step["from_input_sequence"], 1)
        self.assertAlmostEqual(step["dx"] * 640, 24., delta=.5)
        self.assertIsNone(est.hint)

    def test_unmeasurable_pair_never_searches_the_initial_window_on_error(self):
        image = textured_frame()
        for case in ("small", "opencv"):
            with self.subTest(case=case):
                est = BrowserCameraShift()
                region = BrowserRegion((.375, .375, .25, .25))
                for i, frame in enumerate([image, shift(image, 20, -8)]):
                    step = est.estimate(frame, i, i * .2)
                    region.update(est.status, step)
                with patch("app.camera_shift._common_translation", side_effect=cv2.error):
                    step = est.estimate(image[:16] if case == "small" else image, 2, .4)
                region.update(est.status, step)
                self.assertEqual(est.status, "lost")
                self.assertFalse(region.searchable)
                self.assertIsNone(est.hint)
                self.assertIsNone(est.projection)
                if case == "opencv":
                    step = est.estimate(shift(image, 32, -8), 3, .6)
                    self.assertEqual(step["from_input_sequence"], 1)
                    self.assertIsNone(est.hint)
                    x, _, _, _ = region.update(est.status, step)
                    self.assertAlmostEqual((x - .375) * 640, 32., delta=.5)

    def test_crop_only_correction_cannot_leak_into_a_browser_hint(self):
        frame = textured_frame()
        est = BrowserCameraShift()
        est.estimate(frame, 0, 0.)
        with patch("app.camera_shift._common_translation", return_value=(0., .0054)):
            delta = est.estimate(shift(frame, 0, 2), 1, .2)
        self.assertAlmostEqual(delta["dy"], 2 / 360)
        self.assertEqual(est.hint, {"from_input_sequence": 0, "dx": 0., "dy": .0054})
        self.assertEqual(est.projection, est.hint)

    def test_sustained_nonintegral_flow_does_not_accumulate_bias(self):
        image = cv2.resize(textured_frame(), (1920, 1080), interpolation=cv2.INTER_NEAREST)
        est = BrowserCameraShift()
        region = BrowserRegion((.375, .375, .25, .25))
        for i in range(91):
            delta = est.estimate(shift(image, i * 5, 0), i, i * .2)
            x, y, _, _ = region.update(est.status, delta)
            self.assertTrue(region.searchable)
            self.assertIsNone(est.hint)
            self.assertIsNone(est.projection)
            # The jitter filter intentionally holds back the first small step.
            self.assertAlmostEqual((x - .375) * 1920, i * 5, delta=5 if i == 1 else 2)
            self.assertAlmostEqual((y - .375) * 1080, 0., delta=1)

    def test_fast_compressed_pan_is_checked_along_the_whole_path(self):
        noise = np.random.default_rng(56).integers(0, 255, (360, 640, 3), dtype=np.uint8)
        image = cv2.resize(noise, (1920, 1080), interpolation=cv2.INTER_NEAREST)
        for sign, start in ((1, .5), (-1, .25)):
            with self.subTest(sign=sign):
                est = BrowserCameraShift()
                region = BrowserRegion((start, .375, .25, .25))
                for i, n in enumerate((0, 1, 2, 3, 4, 5, 4, 3, 2, 1, 0)):
                    dx = sign * 201 * n
                    _, jpeg = cv2.imencode(".jpg", shift(image, dx, 0), [cv2.IMWRITE_JPEG_QUALITY, 85])
                    step = est.estimate(cv2.imdecode(jpeg, cv2.IMREAD_COLOR), i, i * .2)
                    x, y, _, _ = region.update(est.status, step)
                    self.assertEqual(est.status, "motion" if i else "reset")
                    self.assertEqual(region.searchable, n < 4)
                    self.assertAlmostEqual(x * 1920, max(0, min(1440, start * 1920 + dx)), delta=2)
                    self.assertAlmostEqual(y * 1080, 405, delta=2)

    def test_large_translations_keep_the_target_or_hide_it_on_every_edge(self):
        frame = textured_frame()
        for axis, step in ((0, 64), (1, 36)):
            for sign in (-1, 1):
                origin = [.375, .375, .25, .25]
                origin[axis] = .5 if sign > 0 else .25
                with self.subTest(axis=axis, sign=sign):
                    window = BrowserRegion(tuple(origin))
                    est = BrowserCameraShift()
                    for i, amount in enumerate((0, 1, 2, 3, 4, 3, 2, 1, 0)):
                        delta = [0, 0]
                        delta[axis] = step * amount * sign
                        motion = est.estimate(shift(frame, *delta), i, .2 * i)
                        rect = window.update(est.status, motion)
                        self.assertEqual(est.status, "motion" if i else "reset")
                        self.assertEqual(window.visible, amount != 4)
                        expected = max(0., min(.75, origin[axis] + amount * sign / 10))
                        self.assertAlmostEqual(rect[axis], expected, delta=.0015)
                        self.assertEqual(rect[2:], (.25, .25))

    def test_fractional_braking_step_is_kept_on_a_still_frame(self):
        for axis, scale in enumerate((1920, 1080)):
            for sign in (-1, 1):
                with self.subTest(axis=axis, sign=sign):
                    window = BrowserRegion((.375, .375, .25, .25))
                    for i, step in enumerate([12.25, -1.125]):
                        delta = dict(from_input_sequence=i, dx=0., dy=0.)
                        delta["dx" if axis == 0 else "dy"] = sign * step / scale
                        window.update("motion", delta)
                    for _ in range(5):
                        pos = window.update("stationary", None)
                        self.assertAlmostEqual((pos[axis] - .375) * scale, sign * 11.125)

    def test_recover_from_last_verified_position_or_do_not_search(self):
        scene = textured_frame()
        initial = (.375, .375, .25, .25)
        for failures in ([None] * 4, [112, 176, 240, 160], [240, 240]):
            for sign in (-1, 1):
                with self.subTest(sign=sign, failures=failures):
                    est = BrowserCameraShift()
                    window = BrowserRegion(initial)
                    for i, dx in enumerate([0, 12] + failures + [24, 36, 0]):
                        frame = np.zeros_like(scene) if dx is None else shift(scene, dx * sign, 0)
                        delta = est.estimate(frame, i, .2 * i)
                        rect = window.update(est.status, delta)
                        self.assertEqual(rect[2:], initial[2:])
                        if 2 <= i < len(failures) + 2:
                            self.assertEqual(est.status, "lost")
                            self.assertFalse(window.searchable)
                            self.assertIsNone(est.hint)
                            self.assertIsNone(est.projection)
                            continue
                        self.assertTrue(window.searchable)
                        self.assertAlmostEqual((rect[0] - initial[0]) * 640, dx * sign, delta=.5)
                        if dx == 24:
                            self.assertEqual(delta["from_input_sequence"], 1)
                            self.assertIsNone(est.hint)
                            self.assertIsNone(est.projection)
                        if dx == 36:
                            self.assertEqual(est.hint["from_input_sequence"], i - 1)
                            self.assertEqual(est.projection, est.hint)
                        if i and dx == 0:
                            self.assertIsNone(est.projection)

    def test_scene_change_and_sequence_gap_forget_region_references(self):
        frame = textured_frame()
        other = np.random.default_rng(1284).integers(0, 255, frame.shape, dtype=np.uint8)
        initial = (.25, .25, .25, .25)
        est = BrowserCameraShift()
        window = BrowserRegion(initial)
        for i, image, status in (
            (1, frame, "reset"), (2, shift(frame, 12, 0), "motion"), (3, other, "reset"),
            (4, shift(other, -12, 0), "motion"), (5, np.zeros_like(frame), "lost"),
            (7, frame, "reset"), (8, shift(frame, 12, 0), "motion"),
            (9, cv2.resize(frame, (320, 180)), "reset"),
        ):
            delta = est.estimate(image, i, .2 * i)
            pos = window.update(est.status, delta)
            self.assertEqual(est.status, status)
            if status == "reset":
                self.assertEqual(pos, initial)
                self.assertTrue(window.searchable)
                self.assertIsNone(est.hint)
                self.assertIsNone(est.projection)
            elif status == "lost":
                self.assertFalse(window.searchable)
            else:
                self.assertNotEqual(pos, initial)

    def test_browser_threshold_and_reversal_are_independent_of_region_following(self):
        image = textured_frame()
        for follow in (False, True):
            with self.subTest(follow=follow), patch("app.camera_shift._common_translation",
                                                    side_effect=[(.003999, 0.), (.004, 0.), (-.004, 0.), None]), \
                    patch("app.camera_shift._register_region", return_value=((.05, 0.), False)) as register:
                est = BrowserCameraShift(follow_region=follow)
                for i in range(5):
                    delta = est.estimate(image, i, i * .2)
                    if i in (2, 3):
                        self.assertEqual(est.hint, {"from_input_sequence": i - 1,
                                                   "dx": .004 if i == 2 else -.004, "dy": 0.})
                    else:
                        self.assertIsNone(est.hint)
                    self.assertEqual(est.projection, est.hint if i == 2 else None)
                    if i == 4:
                        self.assertEqual(delta is not None, follow)
                self.assertEqual(register.call_count, int(follow))

    def test_slow_consistent_motion_accumulates_without_a_browser_projection(self):
        frame = cv2.resize(textured_frame(), (1920, 1080), interpolation=cv2.INTER_NEAREST)
        for dx, dy in ((6, 0), (-6, 0), (0, 3), (0, -3)):
            with self.subTest(step=(dx, dy)):
                estimator = BrowserCameraShift()
                window = BrowserRegion((.375, .375, .25, .25))
                for i in range(31):
                    delta = estimator.estimate(shift(frame, i * dx, i * dy), i, i * .2)
                    x, y, w, h = window.update(estimator.status, delta)
                    self.assertIsNone(estimator.projection)
                self.assertEqual((w, h), (.25, .25))
                self.assertAlmostEqual((x - .375) * 1920, 30 * dx, delta=3)
                self.assertAlmostEqual((y - .375) * 1080, 30 * dy, delta=3)

    def test_virtual_position_survives_all_edges_and_returns_without_clipping_error(self):
        for axis in (0, 1):
            for sign in (-1, 1):
                with self.subTest(axis=axis, sign=sign):
                    origin = [.375, .375, .25, .25]
                    origin[axis] = .5 if sign == 1 else .25
                    window = BrowserRegion(tuple(origin))
                    for i, step in enumerate([.1] * 4 + [-.1] * 4):
                        dx, dy = (step * sign, 0.) if axis == 0 else (0., step * sign)
                        pos = window.update("motion", {"from_input_sequence": i, "dx": dx, "dy": dy})
                        self.assertEqual(pos[2:], (.25, .25))
                    for value, expected, size in zip(pos[:2], origin[:2], (1920, 1080)):
                        self.assertEqual(round(value * size), round(expected * size))

    def test_jitter_does_not_accumulate_and_a_reset_discards_pending_steps(self):
        initial = (.25, .25, .25, .25)
        window = BrowserRegion(initial)
        for i in range(200):
            k = 1 if i % 2 == 0 else -1
            step = {"from_input_sequence": i, "dx": k * .001, "dy": -k * .001}
            self.assertEqual(window.update("motion", step), initial)
        small = {"from_input_sequence": 201, "dx": .003, "dy": 0.}
        self.assertEqual(window.update("motion", small), initial)
        self.assertEqual(window.update("reset", None), initial)
        self.assertEqual(window.update("motion", {**small, "from_input_sequence": 1}), initial)
        self.assertAlmostEqual(window.update("motion", {**small, "from_input_sequence": 2})[0], .256)

    def test_loss_resets_hidden_targets_and_long_pans_require_a_new_anchor(self):
        for axis in (0, 1):
            for sign in (-1, 1):
                initial = (.375, .375, .25, .25)
                region = BrowserRegion(initial)
                dx, dy = (.1 * sign, 0.) if not axis else (0., .1 * sign)
                for i in range(6):
                    region.update("motion", {"from_input_sequence": i, "dx": dx, "dy": dy})
                self.assertFalse(region.visible)
                for _ in range(2):
                    region.update("lost", None)
                    self.assertFalse(region.visible)
                self.assertEqual(region.update("lost", None), initial)
                self.assertTrue(region.visible)
                for i in range(80):
                    direction = 1 if i < 40 else -1
                    region.update("motion", {"from_input_sequence": i,
                                             "dx": direction * dx, "dy": direction * dy})
                    if i >= 6:
                        self.assertFalse(region.visible)
                self.assertEqual(region.update("reset", None), initial)
                self.assertTrue(region.visible)

    def test_jitter_after_a_pan_without_an_intermediate_still_frame(self):
        region = BrowserRegion((.375, .375, .25, .25))
        end = region.update("motion", {"from_input_sequence": 0, "dx": .02, "dy": 0.})
        for i in range(1, 101):
            delta = {"from_input_sequence": i, "dx": .001 * (-1) ** i, "dy": 0.}
            self.assertEqual(region.update("motion", delta), end)
        backwards = {"from_input_sequence": 101, "dx": -.0025, "dy": 0.}
        self.assertEqual(region.update("motion", backwards), end)
        x = region.update("motion", {**backwards, "from_input_sequence": 102})[0]
        self.assertAlmostEqual(x, end[0] - .005)

    def test_static_texture_and_small_back_and_forth_jitter_do_not_cause_drift(self):
        image = cv2.resize(textured_frame(), (1920, 1080), interpolation=cv2.INTER_NEAREST)
        initial = (.375, .375, .25, .25)
        estimator = BrowserCameraShift()
        region = BrowserRegion(initial)
        jitter = [shift(image, x, y) for x, y in ((1, -1), (-1, 1), (0, 0))]
        for seq, frame in enumerate([image] * 25 + jitter * 12):
            delta = estimator.estimate(frame, seq, .2 * seq)
            self.assertEqual(region.update(estimator.status, delta), initial)
            self.assertIsNone(estimator.hint)
            self.assertIsNone(estimator.projection)

    def test_slow_steps_keep_fractional_progress_on_both_axes_until_a_stop(self):
        initial = (.375, .375, .25, .25)
        direction = (.75 / 1920, -1.25 / 1080)
        region = BrowserRegion(initial)
        for i in range(31):
            pos = region.update("motion", {"from_input_sequence": i, "dx": direction[0], "dy": direction[1]})
        for axis in (0, 1):
            self.assertAlmostEqual(pos[axis], initial[axis] + 31 * direction[axis])
        self.assertEqual(region.update("stationary", None), pos)
        for i in range(31, 62):
            pos = region.update("motion", {"from_input_sequence": i, "dx": -direction[0], "dy": -direction[1]})
        for axis in (0, 1):
            self.assertAlmostEqual(pos[axis], initial[axis])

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
        # The clipped step at the corner must not discard fractional travel.
        self.assertAlmostEqual(region[0], .00012)
        self.assertAlmostEqual(region[1], .74988)
        self.assertEqual(region[2:], (.25, .25))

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
