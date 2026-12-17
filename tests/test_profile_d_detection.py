import unittest
from dataclasses import replace
from types import SimpleNamespace

import cv2
import numpy as np

from app.detector import FaceBox, FaceDetector, face_quality


class ProfileDDetectionTest(unittest.TestCase):
    def setUp(self):
        self.frame = np.full((160, 160, 3), 128, dtype=np.uint8)
        self.face = FaceBox(48, 48, 64, 64, ((66, 70), (94, 70), (80, 87)), 0.9)

    def test_detection_preserves_confidence_and_landmarks_across_coordinate_systems(self):
        detection = SimpleNamespace(
            score=[0.86],
            location_data=SimpleNamespace(
                relative_bounding_box=SimpleNamespace(xmin=0.25, ymin=0.25, width=0.5, height=0.5),
                relative_keypoints=[SimpleNamespace(x=x, y=y) for x, y in
                                    ((0.4, 0.4), (0.6, 0.4), (0.5, 0.5))],
            ),
        )
        detector = FaceDetector.__new__(FaceDetector)
        detector._detector = SimpleNamespace(process=lambda _: SimpleNamespace(detections=[detection]))
        local, = detector._detect_single(self.frame[:80, :80])
        translated = local.translated(32, 48)
        crop, = detector.crop_faces(self.frame, [translated])
        self.assertEqual(crop.face.confidence, 0.86)
        self.assertEqual(crop.face_in_crop.confidence, 0.86)
        self.assertEqual(crop.face_in_crop.translated(crop.crop_box.x, crop.crop_box.y), translated)

    def test_sharp_face_wins_even_with_detailed_background_around_blurred_face(self):
        image = self.frame.copy()
        image[48:112:4, 48:112] = 220
        image[50:112:4, 48:112] = 36
        blurred = cv2.GaussianBlur(image, (9, 9), 2)
        score = face_quality(blurred, self.face)
        blurred[:48:2] = 0
        self.assertEqual(face_quality(blurred, self.face), score)
        self.assertGreater(face_quality(image, self.face), score)

    def test_centered_well_lit_frontal_view_outranks_weaker_candidates(self):
        score = face_quality(self.frame, self.face)
        for candidate in [
            replace(self.face, confidence=0.54),
            replace(self.face, w=32, h=32),
            replace(self.face, landmarks=((66, 70), (94, 70), (93, 87))),
            self.face.translated(-48, 0),
        ]:
            with self.subTest(candidate=candidate):
                self.assertGreater(score, face_quality(self.frame, candidate))
        for level in (8, 247):
            self.assertGreater(score, face_quality(np.full_like(self.frame, level), self.face))

    def test_incomplete_or_invalid_input_has_bounded_score(self):
        for face in [
            FaceBox(1, 1, 10, 10),
            replace(self.face, confidence=float("nan")),
            replace(self.face, landmarks=((0, 0), (0, 0), (0, 0))),
            replace(self.face, landmarks=((0, 0), (1, 1), (float("nan"), 0))),
            FaceBox(-120, 0, 40, 40),
            FaceBox(110, 100, 110, 110),
        ]:
            with self.subTest(face=face):
                self.assertTrue(0 <= face_quality(self.frame, face) <= 1)
