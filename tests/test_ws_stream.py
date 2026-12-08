import asyncio
import json
import time
import unittest
from contextlib import asynccontextmanager
from threading import Event
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import cv2
import numpy as np

from app import main
from app.detector import FaceBox, FaceDetector
from app.tracker import IoUTracker, Track


class BrowserSocket:
    def __init__(self):
        self.incoming = asyncio.Queue()
        self.outgoing = asyncio.Queue()
        self.scope = {
            "type": "websocket",
            "path": "/ws/stream",
            "query_string": b"lecture_id=9&run_id=test-run",
            "headers": [],
        }

    async def receive(self):
        message = await self.incoming.get()
        self.incoming.task_done()
        return message

    async def send(self, message):
        self.outgoing.put_nowait(message)

    async def frame(self, shade=0):
        image = np.full((64, 64, 3), shade, dtype=np.uint8)
        _, jpeg = cv2.imencode(".jpg", image)
        await self.deliver({"type": "websocket.receive", "bytes": jpeg.tobytes()})

    async def recognize(self):
        await self.deliver({"type": "websocket.receive", "text": '{"type":"recognize_now"}'})

    async def deliver(self, message):
        self.incoming.put_nowait(message)
        await asyncio.wait_for(self.incoming.join(), timeout=3)

    async def next_message(self):
        return await asyncio.wait_for(self.outgoing.get(), timeout=3)


class BrowserStreamTest(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.face = FaceBox(6, 8, 24, 24)
        self.frame_ts = 100.0
        self.enterContext(patch.object(main, "time", SimpleNamespace(
            time=lambda: self.frame_ts, perf_counter=time.perf_counter,
        )))
        self.enterContext(patch.multiple(
            main.settings,
            auto_publish_interval=0.0,
            publish_mode="faces",
            tracker_enabled=True,
            tracker_iou_threshold=0.3,
            tracker_republish_interval=30.0,
            tracker_max_age=5.0,
        ))
        self.detect = self.enterContext(patch.object(main.detector, "detect", return_value=[self.face]))
        self.near = self.enterContext(patch.object(main.detector, "detect_near", return_value=[]))
        self.enterContext(patch.object(main.detector, "_last_detection_used_tiles", False))
        self.enterContext(patch.object(main.detector, "last_detection_stats", {}))
        self.publish = self.enterContext(patch.object(main.publisher, "publish_face_jpeg", new_callable=AsyncMock))
        self.enterContext(patch.object(
            main.publisher, "lecture_binding", return_value=SimpleNamespace(run_id="test-run"),
        ))
        self.log = self.enterContext(patch.object(main, "event"))

    @asynccontextmanager
    async def connect(self):
        socket = BrowserSocket()
        socket.incoming.put_nowait({"type": "websocket.connect"})
        task = asyncio.create_task(main.app(socket.scope, socket.receive, socket.send))
        try:
            self.assertEqual((await socket.next_message())["type"], "websocket.accept")
            yield socket
        finally:
            socket.incoming.put_nowait({"type": "websocket.disconnect", "code": 1000})
            await asyncio.wait_for(task, timeout=3)

    async def receive(self, socket, expected_type):
        message = await socket.next_message()
        self.assertEqual(message["type"], "websocket.send")
        payload = json.loads(message["text"])
        self.assertEqual(payload["type"], expected_type)
        return payload

    async def recognize(self, socket):
        await socket.recognize()
        return (await self.receive(socket, "recognize_result"))["data"]

    def published_metadata(self):
        return [call.kwargs["metadata"] for call in self.publish.await_args_list]

    async def test_idle_socket_detects_once_and_manual_reuses_result(self):
        async with self.connect() as socket:
            await socket.recognize()
            self.assertEqual((await self.receive(socket, "error"))["error"], "no_frame_yet")
            await socket.frame()
            detected = await self.receive(socket, "faces")
            await asyncio.sleep(0.12)
            self.detect.assert_called_once()

            self.assertEqual((await self.recognize(socket))["published"], 1)
            skipped = await self.recognize(socket)
            self.assertEqual(skipped["published"], 0)
            self.assertTrue(skipped["skipped_by_tracker"])

        self.detect.assert_called_once()
        self.publish.assert_awaited_once()
        self.assertEqual(self.publish.await_args.kwargs["run_id"], "test-run")
        metadata, = self.published_metadata()
        self.assertEqual((metadata["frame_sequence"], metadata["ts"]), (1, detected["ts"]))

    async def test_newest_frame_replaces_pending_frames_and_serves_waiting_command(self):
        first_started, release_first = Event(), Event()

        def detect(frame):
            shade = int(frame[0, 0, 0])
            if shade == 10:
                first_started.set()
                if not release_first.wait(3):
                    raise TimeoutError("first detection was not released")
            return [FaceBox(shade, 8, 16, 16)]

        self.detect.side_effect = detect
        async with self.connect() as socket:
            await socket.frame(10)
            try:
                self.assertTrue(await asyncio.to_thread(first_started.wait, 2))
                await socket.frame(20)
                await socket.recognize()
                await socket.frame(30)
                self.frame_ts = 104.0
                await socket.frame(40)
            finally:
                release_first.set()
            self.assertEqual((await self.receive(socket, "faces"))["ts"], 100.0)
            self.assertEqual((await self.receive(socket, "faces"))["ts"], 104.0)
            self.assertEqual((await self.receive(socket, "recognize_result"))["data"]["published"], 1)

        self.assertEqual([int(call.args[0][0, 0, 0]) for call in self.detect.call_args_list], [10, 40])
        metadata, = self.published_metadata()
        self.assertEqual((metadata["frame_sequence"], metadata["ts"]), (4, 104.0))
        self.assertEqual(metadata["original_bbox"], [40, 8, 16, 16])
        x, y, w, h = metadata["face_bbox"]
        crop_x, crop_y, _, _ = metadata["crop_bbox"]
        self.assertEqual([x + crop_x, y + crop_y, w, h], metadata["original_bbox"])
        jpeg = np.frombuffer(self.publish.await_args.args[1], dtype=np.uint8)
        self.assertAlmostEqual(int(cv2.imdecode(jpeg, cv2.IMREAD_COLOR)[0, 0, 0]), 40, delta=2)
        counts, = [call.kwargs for call in self.log.call_args_list if call.args[0] == "camera_frame_counts"]
        self.assertEqual(counts["frames_received"], 4)
        self.assertEqual(counts["frames_dropped"], 2)
        self.assertEqual(counts["detect_passes"], counts["frames_processed"])
        self.assertEqual(counts["frames_processed"], 2)
        self.assertEqual(metadata["stream_id"], counts["stream_id"])

    async def test_track_follows_motion_and_short_misses_then_expires(self):
        self.enterContext(patch.object(main.settings, "tracker_republish_interval", 0.0))
        update = self.enterContext(patch.object(
            main.IoUTracker, "update", autospec=True, side_effect=main.IoUTracker.update,
        ))
        self.detect.side_effect = [
            [FaceBox(2, 8, 24, 24)], [FaceBox(12, 8, 24, 24)], [FaceBox(22, 8, 24, 24)],
            [], [FaceBox(22, 8, 24, 24)], [FaceBox(22, 8, 24, 24)],
        ]
        async with self.connect() as socket:
            for step, timestamp in enumerate((100.0, 101.0, 102.0, 103.0, 104.0, 110.0)):
                self.frame_ts = timestamp
                await socket.frame()
                await self.receive(socket, "faces")
                if step != 1:  # Intermediate motion is observed without a publish.
                    result = await self.recognize(socket)
                    self.assertEqual(result["published"], int(step != 3))

        self.assertEqual([m["track_id"] for m in self.published_metadata()], [1, 1, 1, 2])
        self.assertEqual([m["frame_sequence"] for m in self.published_metadata()], [1, 3, 5, 6])
        self.assertEqual([len(call.args[1]) for call in update.call_args_list], [1, 1, 1, 0, 1, 1])

    async def test_independent_sockets_publish_identical_faces(self):
        async with self.connect() as first, self.connect() as second:
            for socket in (first, second):
                await socket.frame()
                await self.receive(socket, "faces")
                self.assertEqual((await self.recognize(socket))["published"], 1)

        first, second = self.published_metadata()
        self.assertEqual((first["track_id"], second["track_id"]), (1, 1))
        self.assertNotEqual(first["stream_id"], second["stream_id"])

    async def test_manual_and_auto_share_one_publication_during_inference_and_publish(self):
        self.enterContext(patch.multiple(main.settings, auto_publish_interval=0.01, tracker_enabled=False))
        detection_started, release_detection = Event(), Event()
        publish_started, release_publish = asyncio.Event(), asyncio.Event()

        def detect(frame):
            detection_started.set()
            if not release_detection.wait(3):
                raise TimeoutError("detection was not released")
            return [self.face]

        async def publish(*args, **kwargs):
            publish_started.set()
            await asyncio.wait_for(release_publish.wait(), timeout=3)

        self.detect.side_effect = detect
        self.publish.side_effect = publish
        async with self.connect() as socket:
            await socket.frame()
            try:
                self.assertTrue(await asyncio.to_thread(detection_started.wait, 2))
                await socket.recognize()
            finally:
                release_detection.set()
            await self.receive(socket, "faces")
            try:
                await asyncio.wait_for(publish_started.wait(), timeout=3)
                await socket.recognize()
            finally:
                release_publish.set()
            auto = (await self.receive(socket, "auto_publish"))["data"]
            manual = [(await self.receive(socket, "recognize_result"))["data"] for _ in range(2)]
            self.assertEqual(auto["published"], 1)
            self.assertEqual(manual, [auto, auto])
            await asyncio.sleep(0.1)

        self.detect.assert_called_once()
        self.publish.assert_awaited_once()

    async def test_skipped_crop_does_not_shift_track_id_or_mark_missing_crop(self):
        self.detect.return_value = [FaceBox(1000, 8, 24, 24), self.face]
        async with self.connect() as socket:
            await socket.frame()
            await self.receive(socket, "faces")
            self.assertEqual((await self.recognize(socket))["published"], 1)
            remaining = await self.recognize(socket)
            self.assertEqual((remaining["published"], remaining["faces"]), (0, 1))
            self.assertNotIn("skipped_by_tracker", remaining)

        metadata, = self.published_metadata()
        self.assertEqual(metadata["track_id"], 2)
        self.assertEqual(metadata["original_bbox"], [6, 8, 24, 24])

    async def test_retry_after_broker_error_only_publishes_unconfirmed_crop(self):
        self.detect.return_value = [self.face, FaceBox(36, 8, 24, 24)]
        self.publish.side_effect = [None, RuntimeError("broker unavailable"), None]
        async with self.connect() as socket:
            await socket.frame()
            await self.receive(socket, "faces")
            await socket.recognize()
            self.assertEqual((await self.receive(socket, "error"))["error"], "publish_failed")
            self.assertEqual((await self.recognize(socket))["published"], 1)
            self.assertTrue((await self.recognize(socket))["skipped_by_tracker"])

        self.assertEqual([m["track_id"] for m in self.published_metadata()], [1, 2, 2])
        self.detect.assert_called_once()

    async def test_full_frame_mode_keeps_all_boxes_in_one_message(self):
        self.enterContext(patch.object(main.settings, "publish_mode", "frame"))
        self.detect.return_value = [self.face, FaceBox(36, 8, 24, 24)]
        async with self.connect() as socket:
            await socket.frame()
            detected = await self.receive(socket, "faces")
            self.assertEqual(len(detected["tracks"]), 2)
            result = await self.recognize(socket)

        self.assertEqual((result["published"], result["faces"], result["mode"]), (1, 2, "frame"))
        metadata, = self.published_metadata()
        self.assertEqual(metadata["type"], "full_frame")
        self.assertEqual(metadata["bbox"], [0, 0, 64, 64])
        self.assertEqual(metadata["faces_bboxes"], [[6, 8, 24, 24], [36, 8, 24, 24]])
        self.assertNotIn("track_id", metadata)

    async def test_disabled_tracker_does_not_filter_repeat_requests(self):
        self.enterContext(patch.object(main.settings, "tracker_enabled", False))
        async with self.connect() as socket:
            await socket.frame()
            detected = await self.receive(socket, "faces")
            self.assertEqual(detected["tracks"], [{"id": 1, "bbox": detected["faces"][0]}])
            for _ in range(2):
                self.assertEqual((await self.recognize(socket))["published"], 1)

        self.assertEqual(len(self.published_metadata()), 2)
        for metadata in self.published_metadata():
            self.assertNotIn("track_id", metadata)
        self.detect.assert_called_once()

    async def test_disconnect_keeps_detector_serialized_until_worker_returns(self):
        first_started, release_first, second_entered = Event(), Event(), Event()
        second_worker_started = Event()
        detect_faces = main._detect_browser_faces

        def observed_worker(frame, *args):
            if frame[0, 0, 0] == 20:
                second_worker_started.set()
            return detect_faces(frame, *args)

        def detect(frame):
            if frame[0, 0, 0] == 10:
                first_started.set()
                if not release_first.wait(3):
                    raise TimeoutError("first detection was not released")
            else:
                second_entered.set()
            return [self.face]

        self.detect.side_effect = detect
        self.enterContext(patch.object(main, "_detect_browser_faces", side_effect=observed_worker))
        try:
            async with self.connect() as first:
                await first.frame(10)
                self.assertTrue(await asyncio.to_thread(first_started.wait, 2))
            async with self.connect() as second:
                await second.frame(20)
                self.assertTrue(await asyncio.to_thread(second_worker_started.wait, 2))
                self.assertFalse(await asyncio.to_thread(second_entered.wait, 0.1))
                release_first.set()
                await self.receive(second, "faces")
        finally:
            release_first.set()

    async def test_tracks_only_describe_current_detections_and_empty_frame_cannot_publish(self):
        self.detect.side_effect = [[self.face], [], [FaceBox(8, 8, 24, 24)]]
        async with self.connect() as socket:
            await socket.frame()
            first = await self.receive(socket, "faces")
            self.assertEqual(first["tracks"], [{"id": 1, "bbox": first["faces"][0]}])
            self.frame_ts = 100.1
            await socket.frame()
            missed = await self.receive(socket, "faces")
            self.assertEqual((missed["faces"], missed["tracks"]), ([], []))
            self.assertEqual((await self.recognize(socket))["published"], 0)
            self.frame_ts = 100.2
            await socket.frame()
            moved = await self.receive(socket, "faces")
            self.assertEqual(moved["tracks"], [{"id": 1, "bbox": moved["faces"][0]}])
            self.assertNotEqual(first["faces"], moved["faces"])
        self.publish.assert_not_awaited()

    async def test_local_recovery_keeps_id_and_publishes_crop_from_fresh_frame(self):
        moved = FaceBox(9, 8, 24, 24)
        self.detect.side_effect = [[self.face], []]
        self.near.return_value = [moved]
        async with self.connect() as socket:
            await socket.frame(10)
            await self.receive(socket, "faces")
            self.frame_ts = 100.2
            await socket.frame(180)
            recovered = await self.receive(socket, "faces")
            self.assertEqual(recovered["tracks"], [{"id": 1, "bbox": [0.1406, 0.125, 0.375, 0.375]}])
            self.assertEqual((await self.recognize(socket))["published"], 1)
            await self.recognize(socket)  # Cached result: no additional MediaPipe work.
        self.near.assert_called_once()
        metadata, = self.published_metadata()
        self.assertEqual((metadata["frame_sequence"], metadata["original_bbox"]), (2, [9, 8, 24, 24]))
        jpeg = np.frombuffer(self.publish.await_args.args[1], dtype=np.uint8)
        self.assertAlmostEqual(int(cv2.imdecode(jpeg, cv2.IMREAD_COLOR)[0, 0, 0]), 180, delta=2)

    async def test_local_rechecks_are_limited_and_rotate_across_missed_tracks(self):
        boxes = [FaceBox(x, 8, 8, 8) for x in (4, 24, 44)]
        self.detect.side_effect = [boxes, [], [], []]
        async with self.connect() as socket:
            for timestamp in (100, 100.1, 100.2, 100.3):
                self.frame_ts = timestamp
                await socket.frame()
                await self.receive(socket, "faces")
        self.assertEqual([call.args[1] for call in self.near.call_args_list],
                         [boxes[0], boxes[1], boxes[2], boxes[0], boxes[1], boxes[2]])

    async def test_local_search_skips_tile_frames_and_positions_older_than_500ms(self):
        def detect(frame):
            main.detector._last_detection_used_tiles = frame[0, 0, 0] == 20
            return [self.face] if frame[0, 0, 0] == 10 else []
        self.detect.side_effect = detect
        async with self.connect() as socket:
            for timestamp, shade in [(100, 10), (100.05, 10), (100.1, 20), (100.551, 30)]:
                self.frame_ts = timestamp
                await socket.frame(shade)
                await self.receive(socket, "faces")
        self.near.assert_not_called()

    async def test_local_search_rejects_multiple_candidates_or_multiple_possible_owners(self):
        self.detect.side_effect = [[self.face], []]
        self.near.return_value = [self.face, FaceBox(8, 8, 24, 24)]
        async with self.connect() as socket:
            for timestamp in (100, 100.1):
                self.frame_ts = timestamp
                await socket.frame()
                result = await self.receive(socket, "faces")
            self.assertEqual(result["tracks"], [])
        self.detect.side_effect = None
        self.detect.return_value = []
        self.near.return_value = [self.face]
        recent = [Track(i, box, 100, 100) for i, box in enumerate([self.face, FaceBox(8, 8, 24, 24)], 1)]
        faces, _ = main._detect_browser_faces(np.zeros((64, 64, 3), dtype=np.uint8), recent, 0)
        self.assertEqual(faces, [])

    async def test_sender_stats_log_uses_the_bound_lecture_run_and_stream(self):
        payload = {
            "type": "camera_sender_stats", "schema_version": 1, "report_seq": 1,
            "uptime_ms": 10_000, "selected_fps": 15,
            "lecture_id": 777, "run_id": "client-run", "stream_id": "client-stream",
            "scheduler": {"ticks": 150, "skipped_capture_busy": 3},
            "capture": {"frames_sent": 147, "bytes_sent": 123456, "video_fps": 29.8},
        }
        async with self.connect() as first, self.connect() as second:
            await first.frame()
            await self.receive(first, "faces")
            for socket in (first, second):
                await socket.deliver({"type": "websocket.receive", "text": json.dumps(payload)})
        reports = [call for call in self.log.call_args_list if call.args[0] == "camera_sender_stats"]
        streams = [call.kwargs["stream_id"] for call in self.log.call_args_list if call.args[0] == "camera_stream_opened"]
        self.assertEqual(len(reports), 2)
        self.assertNotEqual(streams[0], streams[1])
        for report, stream_id in zip(reports, streams):
            self.assertEqual(report.args[1], "9")
            self.assertEqual(report.kwargs["run_id"], "test-run")
            self.assertEqual(report.kwargs["stream_id"], stream_id)
            self.assertEqual(report.kwargs["browser"]["capture"]["frames_sent"], 147)
            self.assertEqual(report.kwargs["browser"]["scheduler"]["ticks"], 150)
        self.assertEqual(reports[0].kwargs["server"]["binary_messages_received"], 1)
        self.assertEqual(reports[0].kwargs["server"]["frames_decoded"], 1)
        self.assertEqual(reports[1].kwargs["server"]["binary_messages_received"], 0)

    async def test_broken_and_empty_jpeg_are_counted_before_decode_and_do_not_close_socket(self):
        async with self.connect() as socket:
            for raw in (b"not-a-jpeg", b""):
                await socket.deliver({"type": "websocket.receive", "bytes": raw})
            await socket.frame()
            await self.receive(socket, "faces")
            await socket.deliver({"type": "websocket.receive", "text": json.dumps({
                "type": "camera_sender_stats", "report_seq": 1,
            })})
        report, = [call.kwargs for call in self.log.call_args_list if call.args[0] == "camera_sender_stats"]
        self.assertEqual(report["server"]["binary_messages_received"], 3)
        self.assertEqual(report["server"]["decode_errors"], 2)
        self.assertEqual(report["server"]["frames_decoded"], 1)
        self.assertEqual(report["server"]["frames_received"], 1)  # Existing counter keeps its meaning.
        self.assertGreaterEqual(report["server"]["decode_ms_total"], 0)
        final, = [call.kwargs for call in self.log.call_args_list if call.args[0] == "camera_frame_counts"]
        self.assertTrue(final["final_window"])
        self.assertGreaterEqual(final["window_seconds"], 0)
        self.assertEqual(final["binary_messages_received"], 3)
        self.assertEqual(final["decode_errors"], 2)
        self.assertEqual(final["run_id"], "test-run")


class LocalDetectorTest(unittest.TestCase):
    def test_tile_stats_separate_rescued_empty_frames_and_small_candidates(self):
        image = np.zeros((64, 64, 3), dtype=np.uint8)
        with patch.multiple(main.detector, _tile_enabled=True, _tile_cols=1, _tile_rows=1,
                            _tile_every_n_frames=1, _frame_counter=0, _tile_min_face_px=20), \
                patch.object(main.detector, "_detect_single", side_effect=[
                    [], [FaceBox(0, 0, 10, 10), FaceBox(20, 20, 24, 24)], [], [],
                ]):
            rescued, empty = {}, {}
            main._detect_browser_faces(image, [], 0, rescued)
            main._detect_browser_faces(image, [], 0, empty)
        self.assertEqual(rescued["full_frame_empty_frames"], 1)
        self.assertEqual(rescued["tile_frames"], 1)
        self.assertEqual(rescued["tile_only_frames"], 1)
        self.assertEqual(rescued["tile_empty_frames"], 0)
        self.assertEqual(rescued["tile_rejected_small"], 1)
        self.assertEqual(empty["tile_only_frames"], 0)
        self.assertEqual(empty["tile_empty_frames"], 1)
        self.assertEqual(empty["tile_rejected_small"], 0)

    def test_roi_stats_distinguish_tiles_no_recent_track_and_rejected_region(self):
        image = np.zeros((64, 64, 3), dtype=np.uint8)
        track = Track(1, FaceBox(8, 8, 24, 24), 100, 100)
        with patch.object(main.detector, "detect", return_value=[]), \
                patch.object(main.detector, "_last_detection_used_tiles", False), \
                patch.object(main.detector, "last_detection_stats", {}), \
                patch.object(main.detector, "detect_near", return_value=[]):
            no_track, rejected, tiled = {}, {}, {}
            main._detect_browser_faces(image, [], 0, no_track)
            main._detect_browser_faces(image, [track], 0, rejected)
            main.detector._last_detection_used_tiles = True
            main._detect_browser_faces(image, [track], 0, tiled)
        self.assertEqual(no_track["roi_skipped_no_recent_track"], 1)
        self.assertEqual(no_track["roi_attempts"], 0)
        self.assertEqual(rejected["roi_attempts"], 1)
        self.assertEqual(rejected["roi_rejected"], 1)
        self.assertEqual(rejected["roi_accepted"], 0)
        self.assertEqual(tiled["roi_skipped_tiles"], 1)
        self.assertEqual(tiled["roi_attempts"], 0)

    def test_recent_positions_are_snapshots_and_expire_at_500ms(self):
        tracker = IoUTracker()
        tracker.update([FaceBox(10, 20, 40, 30)], ts=100)
        snapshot, = tracker.recent_tracks(ts=100.5)
        snapshot.last_seen_ts = 200
        self.assertEqual(tracker.recent_tracks(ts=100.501), [])
        self.assertEqual(tracker.recent_tracks(ts=99.9), [])

    def test_roi_uses_4x_square_and_returns_full_frame_coordinates(self):
        detector = FaceDetector.__new__(FaceDetector)
        image = np.zeros((1080, 1920, 3), dtype=np.uint8)
        with patch.object(detector, "_detect_single", return_value=[FaceBox(70, 65, 40, 30)]) as detect:
            faces = detector.detect_near(image, FaceBox(100, 100, 40, 30))
            self.assertEqual(detect.call_args.args[0].shape, (160, 160, 3))
            self.assertEqual(faces, [FaceBox(110, 100, 40, 30)])
            detector.detect_near(image, FaceBox(1890, 1060, 30, 20))
            self.assertEqual(detect.call_args.args[0].shape, (120, 120, 3))

    def test_4x2_every_second_frame_needs_at_most_six_mediapipe_calls_on_average(self):
        image = np.zeros((1080, 1920, 3), dtype=np.uint8)
        recent = [Track(i, FaceBox(i * 100, 100, 40, 30), 100, 100) for i in (1, 2)]
        with patch.multiple(main.detector, _tile_enabled=True, _tile_cols=4, _tile_rows=2,
                            _tile_every_n_frames=2, _frame_counter=0), \
                patch.object(main.detector, "_detect_single", return_value=[]) as detect:
            cursor = 0
            calls_per_frame = []
            for _ in range(4):
                before = detect.call_count
                _, cursor = main._detect_browser_faces(image, recent, cursor)
                calls_per_frame.append(detect.call_count - before)
        self.assertEqual(calls_per_frame, [3, 9, 3, 9])
        self.assertEqual(sum(calls_per_frame) / len(calls_per_frame), 6)
