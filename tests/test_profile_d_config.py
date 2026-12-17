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
    def test_default_and_explicit_c_keep_the_original_grid_on_every_frame(self):
        for env in ({}, {"TRACKING_PROFILE": "C", "TILE_DETECT_EVERY_N_FRAMES": "", "FAR_DETECT_REGIONS": ""}):
            with self.subTest(env=env):
                settings = load_settings(**env)
                self.assertEqual(settings.tracking_profile, "C")
                self.assertFalse(settings.profile_d)
                self.assertEqual(settings.tile_detect_every_n_frames, 1)
                self.assertEqual(settings.far_detect_regions, [])

    def test_profile_and_region_overrides(self):
        for profile in ("C", "D"):
            with self.subTest(profile=profile):
                settings = load_settings(TRACKING_PROFILE=profile, TILE_DETECT_EVERY_N_FRAMES="3",
                                         FAR_DETECT_REGIONS="[[0.1,0.2,0.6,0.3]]")
                self.assertEqual(settings.tile_detect_every_n_frames, 3)
                self.assertEqual(settings.far_detect_regions, [(0.1, 0.2, 0.6, 0.3)])
        disabled = load_settings(TRACKING_PROFILE="D", FAR_DETECT_REGIONS="[]")
        self.assertEqual(disabled.far_detect_regions, [])
        self.assertEqual(disabled.tile_detect_every_n_frames, 2)
        with self.assertRaisesRegex(ValueError, "TRACKING_PROFILE"):
            load_settings(TRACKING_PROFILE="unknown")

    def test_d_alternates_upper_regions_and_eight_tiles_for_browser_and_camera(self):
        settings = load_settings(TRACKING_PROFILE=" d ", TILE_DETECT_EVERY_N_FRAMES="", FAR_DETECT_REGIONS="")
        self.assertTrue(settings.profile_d)
        self.assertEqual(settings.tracking_profile, "D")
        self.assertEqual(settings.far_detect_regions, [(0, 0.08, 0.55, 0.4), (0.45, 0.08, 0.55, 0.4)])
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
        for number, passes in enumerate((3, 9, 3, 9), start=1):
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
