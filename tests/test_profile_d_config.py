import os
import runpy
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from app import config
from app.detector import FaceDetector


def load_settings(**env):
    with patch.dict(os.environ, env, clear=True):
        return runpy.run_path(config.__file__)["settings"]


class TrackingProfileTest(unittest.TestCase):
    def test_both_profiles_keep_the_original_grid_with_missing_or_empty_overrides(self):
        empty = dict.fromkeys(("TILE_DETECT_ENABLED", "TILE_DETECT_COLS", "TILE_DETECT_ROWS",
                               "TILE_DETECT_EVERY_N_FRAMES", "FAR_DETECT_REGIONS"), "")
        for profile in (None, "", "C", "D"):
            for overrides in ({}, empty):
                env = {} if profile is None else {"TRACKING_PROFILE": profile}
                with self.subTest(profile=profile, overrides=overrides):
                    settings = load_settings(**env, **overrides)
                    self.assertEqual(settings.tracking_profile, profile or "C")
                    self.assertEqual(settings.profile_d, profile == "D")
                    self.assertTrue(settings.tile_detect_enabled)
                    self.assertEqual((settings.tile_detect_cols, settings.tile_detect_rows), (4, 2))
                    self.assertEqual(settings.tile_detect_every_n_frames, 1)
                    self.assertEqual(settings.far_detect_regions, [])
                    self.assertIsNone(settings.browser_detect_region)
                    self.assertFalse(settings.browser_fresh_projection_enabled)
                    self.assertFalse(settings.browser_camera_shift_enabled)
                    self.check_passes(settings, (9, 9, 9, 9))

    def test_profile_and_region_overrides(self):
        for profile in ("C", "D"):
            with self.subTest(profile=profile):
                settings = load_settings(TRACKING_PROFILE=profile, TILE_DETECT_EVERY_N_FRAMES="3",
                                         FAR_DETECT_REGIONS="[[0.1,0.2,0.6,0.3]]")
                self.assertEqual(settings.tile_detect_every_n_frames, 3)
                self.assertEqual(settings.far_detect_regions, [(0.1, 0.2, 0.6, 0.3)])
        disabled = load_settings(TRACKING_PROFILE="D", FAR_DETECT_REGIONS="[]")
        self.assertEqual(disabled.far_detect_regions, [])
        self.assertEqual(disabled.tile_detect_every_n_frames, 1)
        with self.assertRaisesRegex(ValueError, "TRACKING_PROFILE"):
            load_settings(TRACKING_PROFILE="unknown")

    def test_explicit_d_override_alternates_upper_regions_and_eight_tiles_for_browser_and_camera(self):
        settings = load_settings(TRACKING_PROFILE=" d ", TILE_DETECT_EVERY_N_FRAMES="2",
                                 FAR_DETECT_REGIONS="[[0,0.08,0.55,0.4],[0.45,0.08,0.55,0.4]]")
        self.assertTrue(settings.profile_d)
        self.assertEqual(settings.tracking_profile, "D")
        self.assertEqual(settings.far_detect_regions, [(0, 0.08, 0.55, 0.4), (0.45, 0.08, 0.55, 0.4)])
        self.check_passes(settings, (3, 9, 3, 9))

    def check_passes(self, settings, expected):
        with patch("app.detector.mp.solutions.face_detection.FaceDetection") as factory:
            model = factory.return_value
            model.process.return_value = SimpleNamespace(detections=[])
            detector = FaceDetector(
                tile_enabled=settings.tile_detect_enabled,
                tile_cols=settings.tile_detect_cols,
                tile_rows=settings.tile_detect_rows,
                tile_overlap=settings.tile_detect_overlap,
                tile_every_n_frames=settings.tile_detect_every_n_frames,
                far_regions=settings.far_detect_regions,
            )

        frame = np.zeros((200, 400, 3), dtype=np.uint8)
        for number, passes in enumerate(expected, start=1):
            # Explicit browser frame numbers must not advance the camera's own counter.
            for frame_number in (number, None):
                with self.subTest(number=number, frame_number=frame_number):
                    model.process.reset_mock()
                    detector.detect(frame, frame_number=frame_number)
                    stats = detector.last_detection_stats
                    self.assertEqual(model.process.call_count, passes)
                    self.assertEqual(stats["model_passes"], passes)
                    self.assertEqual(stats["tile_frames"], int(passes == 9))
                    self.assertEqual(stats["far_region_passes"], 2 if passes == 3 else 0)
                    shapes = [call.args[0].shape[:2] for call in model.process.call_args_list]
                    self.assertEqual(shapes[0], (200, 400))
                    if passes == 3:
                        self.assertEqual(shapes[1:], [(80, 220), (80, 220)])
