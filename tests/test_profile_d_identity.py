import unittest
from itertools import permutations

from app.detector import FaceBox
from app.tracker import IoUTracker


LEFT = FaceBox(500, 300, 30, 30)
RIGHT = LEFT.translated(36, 0)


class ProfileDIdentityTest(unittest.TestCase):
    def start(self, order, confirmed, *, delayed=False, profile_d=True):
        tracker = IoUTracker(profile_d=profile_d, fallback_max_age=0.6)
        ids = {item.face: item.track_id for item in tracker.update(list(order), ts=100)}
        tracker.mark_published([ids[confirmed]], ts=100, frame_sequence=1)
        if not delayed:
            tracker.record_outcome(ids[confirmed], 1, "match")
        return tracker, ids

    def assert_unsent(self, tracker, result):
        self.assertTrue(result.should_publish)
        self.assertTrue(tracker.is_first_attempt(result.track_id))
        self.assertTrue(tracker.can_publish(result.track_id, ts=101, frame_sequence=3))

    def test_disappearing_neighbor_cannot_steal_shifted_face_or_its_first_attempt(self):
        for source, neighbor in permutations([LEFT, RIGHT]):
            for order in permutations([source, neighbor]):
                actual = neighbor.x - source.x
                for error in (-1, 0, 1):
                    with self.subTest(order=order, actual=actual, error=error):
                        tracker, ids = self.start(order, neighbor)
                        current = source.translated(actual, 0)
                        result, = tracker.update([current], ts=100.2, shift_px=(actual + error, 0))
                        self.assertEqual(result.track_id, ids[source])
                        self.assertIs(result.face, current)
                        self.assert_unsent(tracker, result)
                        self.assertFalse(tracker.can_publish(ids[neighbor], ts=101, frame_sequence=3))
                        tracks = {t.id: t for t in tracker.recent_tracks(ts=100.2)}
                        self.assertEqual(tracks[ids[source]].early_outcomes, {})
                        self.assertEqual(tracks[ids[neighbor]].early_outcomes, {1: "match"})
                        self.assertIs(tracks[ids[source]].bbox, current)
                        self.assertIs(tracks[ids[neighbor]].bbox, neighbor)

    def test_both_visible_in_either_order_and_neighbor_return_after_camera_stops(self):
        for order in permutations([LEFT, RIGHT]):
            for incoming in permutations([LEFT, RIGHT]):
                for missed in (False, True):
                    with self.subTest(order=order, incoming=incoming, missed=missed):
                        tracker, ids = self.start(order, RIGHT)
                        if missed:
                            first, = tracker.update([RIGHT], ts=100.2, shift_px=(37, 0))
                            self.assertEqual(first.track_id, ids[LEFT])
                        current = [face.translated(36, 0) for face in incoming]
                        found = tracker.update(current, ts=100.4 if missed else 100.2,
                                               shift_px=None if missed else (37, 0))
                        self.assertEqual([f.track_id for f in found], [ids[f] for f in incoming])
                        self.assertEqual([f.should_publish for f in found], [f == LEFT for f in incoming])

    def test_late_match_after_dropout_does_not_block_the_current_track(self):
        tracker, ids = self.start([RIGHT, LEFT], RIGHT, delayed=True)
        first, = tracker.update([RIGHT], ts=100.2, shift_px=(36, 0))
        self.assertEqual(first.track_id, ids[LEFT])
        tracker.mark_published([first.track_id], ts=100.2, frame_sequence=2)
        tracker.record_outcome(ids[RIGHT], 1, "match")
        tracker.update([RIGHT], ts=100.6)
        again, = tracker.update([RIGHT], ts=101)
        self.assertEqual(again.track_id, ids[LEFT])
        self.assertTrue(tracker.can_publish(again.track_id, ts=101, frame_sequence=3))
        self.assertFalse(tracker.can_publish(ids[RIGHT], ts=101, frame_sequence=3))

    def test_unique_projected_fallback_wins_over_exact_old_position(self):
        # At a residual of 18 px, IoU = 0.25. Only the fallback can link the pair.
        for order in permutations([LEFT, RIGHT]):
            tracker, ids = self.start(order, RIGHT)
            result, = tracker.update([RIGHT], ts=100.2, shift_px=(54, 0))
            self.assertEqual(result.track_id, ids[LEFT])
            self.assert_unsent(tracker, result)

    def test_two_possible_owners_or_two_possible_detections_require_fresh_ids(self):
        close = LEFT.translated(20, 0)
        for before, after, shift in [
            ([LEFT, close], [close], 10),  # Both projected IoUs exceed the main threshold.
            ([LEFT, RIGHT], [RIGHT], 18),  # Two possible fallback owners.
            ([LEFT, LEFT.translated(34, 0)], [RIGHT], 20),  # One strong and one fallback owner.
            ([LEFT, RIGHT], [RIGHT, RIGHT.translated(0, 4)], 36),
            ([LEFT, close], [LEFT.translated(10, 0)], 0),
        ]:
            for order in permutations(before):
                with self.subTest(order=order, after=after, shift=shift):
                    tracker, ids = self.start(order, before[-1])
                    found = tracker.update(after, ts=100.2, shift_px=(shift, 0))
                    self.assertEqual(len({f.track_id for f in found}), len(after))
                    for result in found:
                        self.assertNotIn(result.track_id, ids.values())
                        self.assert_unsent(tracker, result)

    def test_missed_frames_invalid_shifts_and_large_jumps_never_project_old_history(self):
        for shift, gap, missed in [
            ((36, 0), 0.4, True),
            ((36, 0), 0.7, False),
            ((float("nan"), 0), 0.2, False),
            ((36, float("inf")), 0.2, False),
            ((121, 0), 0.2, False),
        ]:
            with self.subTest(shift=shift, gap=gap, missed=missed):
                tracker, ids = self.start([LEFT], LEFT)
                if missed:
                    tracker.update([], ts=100.2)
                current = LEFT.translated(121 if shift[0] == 121 else 36, 0)
                result, = tracker.update([current], ts=100 + gap, shift_px=shift)
                self.assertNotEqual(result.track_id, ids[LEFT])
                self.assert_unsent(tracker, result)

    def test_unseen_neighbor_is_never_shifted_twice_or_revived_from_a_stale_prediction(self):
        for ts, shift, position in [(100.4, (36, 0), 72), (101, None, 36)]:
            with self.subTest(ts=ts, shift=shift):
                tracker, ids = self.start([LEFT, RIGHT], RIGHT)
                tracker.update([RIGHT], ts=100.2, shift_px=(36, 0))
                result, = tracker.update([RIGHT.translated(position, 0)], ts=ts, shift_px=shift)
                self.assertNotIn(result.track_id, ids.values())
                self.assert_unsent(tracker, result)

    def test_missing_a_frame_with_the_same_timestamp_does_not_make_a_track_current(self):
        tracker, ids = self.start([LEFT], LEFT)
        tracker.update([], ts=100)
        result, = tracker.update([RIGHT], ts=100.2, shift_px=(36, 0))
        self.assertNotEqual(result.track_id, ids[LEFT])
        self.assert_unsent(tracker, result)

    def test_slow_pan_below_motion_threshold_cannot_reuse_a_stale_strong_iou(self):
        # Observed at 7.5 and 10.1 seconds, with twelve missed samples at 5 FPS.
        # The camera drifted by a full seat without an individual shift hint.
        old = FaceBox(187, 540, 34, 34)
        neighbor = FaceBox(171, 543, 40, 40)
        for profile_d in (True, False):
            tracker, ids = self.start([old], old, profile_d=profile_d)
            for frame in range(1, 13):
                tracker.update([], ts=100 + frame / 5)
            result, = tracker.update([neighbor], ts=102.6)
            if profile_d:
                self.assertNotEqual(result.track_id, ids[old])
                self.assertTrue(result.should_publish)
                self.assertTrue(tracker.can_publish(result.track_id, ts=102.6, frame_sequence=14))
            else:
                self.assertEqual(result.track_id, ids[old])

    def test_pause_without_intermediate_detection_expires_even_exact_overlap(self):
        for shift in (None, (0, 0)):
            with self.subTest(shift=shift):
                tracker, ids = self.start([LEFT], LEFT)
                current, = tracker.update([LEFT], ts=102.6, shift_px=shift)
                self.assertGreater(current.track_id, ids[LEFT])
                self.assertTrue(current.should_publish)
                self.assertTrue(tracker.can_publish(current.track_id, ts=102.6, frame_sequence=2))

    def test_gap_on_empty_frame_cannot_revive_old_id_or_late_match(self):
        tracker = IoUTracker(profile_d=True)
        first, = tracker.update([LEFT], ts=100, input_sequence=1)
        tracker.mark_published([first.track_id], ts=100, frame_sequence=1)
        tracker.update([], ts=100.3, input_sequence=3)
        current, = tracker.update([LEFT], ts=100.4, input_sequence=4)
        self.assertEqual(current.track_id, 2)
        tracker.record_outcome(first.track_id, 1, "match")
        again, = tracker.update([LEFT], ts=100.5, input_sequence=5)
        self.assertEqual(again.track_id, current.track_id)
        self.assert_unsent(tracker, again)

    def test_monotonic_gap_boundary_with_stationary_camera(self):
        for gap, expected in ((.6, 1), (.601, 2)):
            with self.subTest(gap=gap):
                tracker = IoUTracker(profile_d=True)
                tracker.update([LEFT], ts=100, input_sequence=1, received_at=10.)
                result, = tracker.update([LEFT], ts=100.2, input_sequence=2, received_at=10. + gap)
                self.assertEqual(result.track_id, expected)

    def test_stationary_camera_and_c_keep_observed_coordinates(self):
        for profile_d, shift in [(True, None), (True, (0, 0)), (False, (36, 0))]:
            tracker, ids = self.start([LEFT, RIGHT], RIGHT, profile_d=profile_d)
            result, = tracker.update([RIGHT], ts=100.2, shift_px=shift)
            self.assertEqual(result.track_id, ids[RIGHT])
            self.assertFalse(result.should_publish)
