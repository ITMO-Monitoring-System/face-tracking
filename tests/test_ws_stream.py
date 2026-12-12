import asyncio
import json
import time
import unittest
from contextlib import asynccontextmanager
from threading import Event
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

import cv2
import numpy as np

from app import main
from app.crop_queue import CropQueue, EarlyAttemptBudget
from app.detector import FaceBox, FaceDetector
from app.tracker import IoUTracker, Track


PRIMARY = FaceBox(107, 107, 36, 36, ((117, 120), (131, 120), (124, 128)))
NESTED_DUPLICATE = FaceBox(80, 80, 90, 90, PRIMARY.landmarks)
NEIGHBOR = PRIMARY.translated(28, 3)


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

    async def frame(self, shade=0, size=64):
        image = np.full((size, size, 3), shade, dtype=np.uint8)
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
        main._early_budgets.clear()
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
        self.enterContext(patch.object(main.publisher, "_ending", set()))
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

    async def test_nested_duplicate_is_removed_before_tracking_and_cropping(self):
        for expected in ([PRIMARY], [PRIMARY, NEIGHBOR]):
            with self.subTest(faces=len(expected)):
                self.publish.reset_mock()
                with patch.multiple(main.detector, _tile_enabled=False, _far_regions=()), \
                        patch.object(main.detector, "detect", wraps=FaceDetector.detect.__get__(main.detector)), \
                        patch.object(main.detector, "_detect_single", return_value=[NESTED_DUPLICATE, *expected]):
                    async with self.connect() as socket:
                        await socket.frame(size=200)
                        response = await self.receive(socket, "faces")
                        self.assertEqual(len(response["faces"]), len(expected))
                        ids = [track["id"] for track in response["tracks"]]
                        self.assertEqual(len(set(ids)), len(expected))
                        self.assertEqual((await self.recognize(socket))["published"], len(expected))
                    metadata = self.published_metadata()
                    self.assertEqual([item["track_id"] for item in metadata], ids)
                    self.assertEqual([item["original_bbox"] for item in metadata],
                                     [[f.x, f.y, f.w, f.h] for f in expected])
                    summary = next(call for call in reversed(self.log.call_args_list)
                                   if call.args[0] == "camera_frame_counts")
                    self.assertEqual(summary.kwargs["duplicates_merged"], 1)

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
            self.assertEqual(skipped["published"], 1)  # Same confirmed work, no second send.

        self.detect.assert_called_once()
        self.publish.assert_awaited_once()
        self.assertEqual(self.publish.await_args.kwargs["run_id"], "test-run")
        metadata, = self.published_metadata()
        self.assertEqual((metadata["frame_sequence"], metadata["ts"]), (1, detected["ts"]))

    async def test_missed_face_recovers_id_and_only_crops_the_current_frame(self):
        first_box = FaceBox(12, 12, 20, 20)
        moved_box = first_box.translated(12, 0)
        self.detect.side_effect = [[first_box], [], [moved_box]]
        async with self.connect() as socket:
            await socket.frame(shade=20)
            first = await self.receive(socket, "faces")
            self.assertEqual((await self.recognize(socket))["published"], 1)

            self.frame_ts = 100.2
            await socket.frame(shade=40)
            empty = await self.receive(socket, "faces")
            self.assertEqual(empty["tracks"], [])
            self.assertEqual((await self.recognize(socket))["published"], 0)
            self.publish.assert_awaited_once()

            self.frame_ts = 100.55
            await socket.frame(shade=60)
            moved = await self.receive(socket, "faces")
            self.assertEqual(moved["tracks"], [{"id": first["tracks"][0]["id"], "bbox": moved["faces"][0]}])
            self.assertEqual((await self.recognize(socket))["published"], 1)
            self.assertEqual((await self.recognize(socket))["published"], 1)

        metadata = self.published_metadata()
        self.assertEqual([m["frame_sequence"] for m in metadata], [1, 3])
        self.assertEqual([m["track_id"] for m in metadata], [first["tracks"][0]["id"]] * 2)
        self.assertEqual(metadata[1]["original_bbox"], [24, 12, 20, 20])
        jpeg = self.publish.await_args.args[1]
        decoded = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
        self.assertAlmostEqual(float(decoded.mean()), 60, delta=2)

    async def test_newest_frame_replaces_pending_frames_and_serves_waiting_command(self):
        first_started, release_first = Event(), Event()

        def detect(frame, *, frame_number):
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
        self.assertEqual([call.kwargs["frame_number"] for call in self.detect.call_args_list], [1, 2])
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

    async def test_interleaved_sockets_tile_their_own_second_and_fourth_frames(self):
        passes = []

        def detect_single(image):
            passes.append(int(image[0, 0, 0]))
            return []

        with patch.multiple(main.detector, _tile_enabled=True, _tile_rows=2, _tile_cols=4,
                            _tile_every_n_frames=2, _frame_counter=0, _far_regions=()), \
                patch.object(main.detector, "detect", wraps=FaceDetector.detect.__get__(main.detector)), \
                patch.object(main.detector, "_detect_single", side_effect=detect_single):
            async with self.connect() as a, self.connect() as b:
                for frame in range(1, 5):
                    for socket, shade in ((a, 10 + frame), (b, 20 + frame)):
                        if frame == 2:
                            await socket.deliver({"type": "websocket.receive", "bytes": b"broken"})
                        await socket.frame(shade)
                        await self.receive(socket, "faces")
                        self.assertEqual((await self.recognize(socket))["published"], 0)
                        self.assertEqual(passes.count(shade), 9 if frame % 2 == 0 else 1)
            self.assertEqual(main.detector._frame_counter, 0)

    async def test_tiles_on_every_frame_skip_rois_and_far_regions(self):
        with patch.multiple(main.detector, _tile_enabled=True, _tile_rows=2, _tile_cols=4,
                            _tile_every_n_frames=1, _frame_counter=0, _far_regions=((0., 0., .5, .5),)), \
                patch.object(main.detector, "detect", wraps=FaceDetector.detect.__get__(main.detector)), \
                patch.object(main.detector, "_detect_single", side_effect=[[self.face]] + [[]] * 26) as passes:
            async with self.connect() as socket:
                for ts in (100, 100.2, 100.4):
                    self.frame_ts = ts
                    await socket.frame()
                    await self.receive(socket, "faces")
        summary, = [call.kwargs for call in self.log.call_args_list if call.args[0] == "camera_frame_counts"]
        self.assertEqual(summary["frames_processed"], 3)
        self.assertEqual(summary["tile_frames"], summary["frames_processed"])
        self.assertEqual(summary["roi_attempts"], 0)
        self.assertEqual(summary["far_region_passes"], 0)
        self.assertEqual(summary["browser_region_passes"], 0)
        self.assertEqual(passes.call_count, 27)

    async def test_fixed_browser_region_counts_one_extra_pass_per_processed_frame(self):
        region_model = object()

        def detect_single(image, *, model=None):
            return [self.face] if model is region_model else []

        with patch.multiple(main.detector, _tile_enabled=True, _tile_rows=2, _tile_cols=4,
                            _tile_every_n_frames=1, _browser_region=(0., 0., .5, .5),
                            _browser_region_detector=region_model), \
                patch.object(main.detector, "detect", wraps=FaceDetector.detect.__get__(main.detector)), \
                patch.object(main.detector, "_detect_single", side_effect=detect_single) as passes:
            async with self.connect() as socket:
                for ts in (100, 100.2, 100.4):
                    self.frame_ts = ts
                    await socket.frame()
                    response = await self.receive(socket, "faces")
                    self.assertEqual(len(response["tracks"]), 1)
        summary, = [call.kwargs for call in self.log.call_args_list if call.args[0] == "camera_frame_counts"]
        self.assertTrue(summary["final_window"])
        self.assertEqual(summary["frames_processed"], 3)
        self.assertEqual(summary["model_passes"], 30)
        self.assertEqual(summary["browser_region_passes"], 3)
        self.assertEqual(summary["browser_region_candidates"], 3)
        self.assertEqual(summary["browser_region_faces"], 3)
        self.assertGreater(summary["browser_region_ms_total"], 0)
        self.assertEqual(passes.call_count, 30)

    async def test_manual_and_auto_share_one_publication_during_inference_and_publish(self):
        self.enterContext(patch.multiple(main.settings, auto_publish_interval=0.01, tracker_enabled=False))
        detection_started, release_detection = Event(), Event()
        publish_started, release_publish = asyncio.Event(), asyncio.Event()

        def detect(frame, *, frame_number):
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
            self.assertEqual((remaining["published"], remaining["faces"]), (1, 1))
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
            self.assertEqual((await self.recognize(socket))["published"], 2)
            self.assertEqual((await self.recognize(socket))["published"], 2)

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

        def observed_worker(frame, *args, **kwargs):
            if frame[0, 0, 0] == 20:
                second_worker_started.set()
            return detect_faces(frame, *args, **kwargs)

        def detect(frame, *, frame_number):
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

    async def test_local_recovery_merges_nested_full_frame_box_before_tracking(self):
        separate_face = FaceBox(183, 107, 30, 30)
        self.detect.side_effect = [[PRIMARY], [NESTED_DUPLICATE, separate_face]]
        self.near.return_value = [PRIMARY]
        async with self.connect() as socket:
            await socket.frame(size=240)
            first = await self.receive(socket, "faces")
            self.frame_ts = 100.2
            await socket.frame(size=240)
            recovered = await self.receive(socket, "faces")
            self.assertEqual(len(recovered["faces"]), 2)
            self.assertIn(first["tracks"][0], recovered["tracks"])
            self.assertEqual((await self.recognize(socket))["published"], 2)
        boxes = {tuple(item["original_bbox"]) for item in self.published_metadata()}
        self.assertEqual(boxes, {(107, 107, 36, 36), (183, 107, 30, 30)})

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
        def detect(frame, *, frame_number):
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

    async def test_input_sequence_counts_broken_jpeg_between_valid_frames_and_resets(self):
        async with self.connect() as socket:
            await socket.frame()
            self.assertEqual((await self.receive(socket, "faces"))["input_sequence"], 1)
            await socket.deliver({"type": "websocket.receive", "bytes": b"broken"})
            await socket.frame()
            self.assertEqual((await self.receive(socket, "faces"))["input_sequence"], 3)
            self.assertEqual((await self.recognize(socket))["published"], 1)
        self.assertEqual(self.published_metadata()[0]["frame_sequence"], 2)
        async with self.connect() as socket:
            await socket.frame()
            self.assertEqual((await self.receive(socket, "faces"))["input_sequence"], 1)

    async def test_next_faces_arrives_while_broker_is_blocked(self):
        started, release = asyncio.Event(), asyncio.Event()
        async def blocked(*args, **kwargs):
            started.set()
            await release.wait()
        self.publish.side_effect = blocked
        async with self.connect() as socket:
            await socket.frame()
            await self.receive(socket, "faces")
            await socket.recognize()
            await asyncio.wait_for(started.wait(), 1)
            await socket.frame(20)
            self.assertEqual((await self.receive(socket, "faces"))["input_sequence"], 2)
            self.assertFalse(release.is_set())
            release.set()
            self.assertEqual((await self.receive(socket, "recognize_result"))["data"]["published"], 1)

    async def test_socket_close_cancels_stalled_work_within_grace(self):
        started = asyncio.Event()
        async def blocked(*args, **kwargs):
            started.set()
            await asyncio.Event().wait()
        self.publish.side_effect = blocked
        async with self.connect() as socket:
            await socket.frame()
            await self.receive(socket, "faces")
            await socket.recognize()
            await asyncio.wait_for(started.wait(), 1)
            queue, = main._crop_queues[("9", "test-run")]
        self.assertTrue(queue.closed)
        self.assertTrue(queue.worker.done())
        self.assertFalse(main._crop_queues)

    async def test_three_early_frames_then_thirty_seconds_and_same_frame_manual_dedup(self):
        async with self.connect() as socket:
            for timestamp in (100.0, 100.5, 101.0):
                self.frame_ts = timestamp
                await socket.frame()
                await self.receive(socket, "faces")
                self.assertEqual((await self.recognize(socket))["published"], 1)
                self.assertEqual((await self.recognize(socket))["published"], 1)
            self.frame_ts = 101.5
            await socket.frame()
            await self.receive(socket, "faces")
            self.assertEqual((await self.recognize(socket))["published"], 0)
            self.frame_ts = 131.0
            await socket.frame()
            await self.receive(socket, "faces")
            self.assertEqual((await self.recognize(socket))["published"], 1)
        metadata = self.published_metadata()
        self.assertEqual([m["frame_sequence"] for m in metadata], [1, 2, 3, 5])
        self.assertEqual(len({m["request_id"] for m in metadata}), 4)

    async def test_feedback_poll_adds_exactly_one_fresh_retry_for_three_no_matches(self):
        reached = asyncio.Event()
        release = asyncio.Event()
        responded = asyncio.Event()

        async def feedback(url, *, json, timeout):
            reached.set()
            await release.wait()
            metadata = self.published_metadata()
            fields = ("run_id", "stream_id", "track_id", "frame_sequence", "request_id")
            outcomes = [{**{key: item[key] for key in fields}, "outcome": "no_match"}
                        for item in metadata if item["request_id"] in json["request_ids"]]
            malicious = [
                {**item, "run_id": "old-run", "outcome": "match"} for item in outcomes
            ] + [
                {**item, "stream_id": "other-stream", "outcome": "match"} for item in outcomes
            ]
            responded.set()
            return SimpleNamespace(raise_for_status=lambda: None,
                                   json=lambda: {"outcomes": [*malicious, *outcomes, *outcomes]})

        client = SimpleNamespace(post=AsyncMock(side_effect=feedback))
        with patch.object(main.app, "state", SimpleNamespace(http_client=client)):
            async with self.connect() as socket:
                try:
                    for timestamp in (100.0, 100.5, 101.0):
                        self.frame_ts = timestamp
                        await socket.frame()
                        await self.receive(socket, "faces")
                        self.assertEqual((await self.recognize(socket))["published"], 1)
                    await asyncio.wait_for(reached.wait(), 2)
                    self.frame_ts = 104.9
                    await socket.frame()
                    self.assertEqual((await self.receive(socket, "faces"))["input_sequence"], 4)
                    self.assertEqual((await self.recognize(socket))["published"], 0)
                finally:
                    release.set()
                await asyncio.wait_for(responded.wait(), 2)
                self.frame_ts = 105.0
                await socket.frame()
                self.assertEqual((await self.receive(socket, "faces"))["input_sequence"], 5)
                self.assertEqual((await self.recognize(socket))["published"], 1)
                self.frame_ts = 109.0
                await socket.frame()
                await self.receive(socket, "faces")
                self.assertEqual((await self.recognize(socket))["published"], 0)
        self.assertEqual([item["frame_sequence"] for item in self.published_metadata()], [1, 2, 3, 5])

    def test_confirmed_match_preserves_normal_retry_schedule(self):
        tracker = IoUTracker()
        tracker.update([self.face], ts=100.0)
        for sequence, timestamp in enumerate((100.0, 100.5, 101.0), start=1):
            tracker.mark_published([1], ts=timestamp, frame_sequence=sequence)
            tracker.record_outcome(1, sequence, "match" if sequence == 2 else "no_match")
        self.assertFalse(tracker.can_publish(1, ts=105.0, frame_sequence=4))
        self.assertTrue(tracker.can_publish(1, ts=131.0, frame_sequence=4))

    async def test_failed_first_attempt_does_not_consume_success_or_hold_track(self):
        self.publish.side_effect = [RuntimeError("outage"), None, None, None]
        async with self.connect() as socket:
            await socket.frame()
            await self.receive(socket, "faces")
            await socket.recognize()
            self.assertEqual((await self.receive(socket, "error"))["error"], "publish_failed")
            self.assertEqual((await self.recognize(socket))["published"], 1)
            for timestamp in (100.49, 100.5, 101.0, 101.5):
                self.frame_ts = timestamp
                await socket.frame()
                await self.receive(socket, "faces")
                published = (await self.recognize(socket))["published"]
                self.assertEqual(published, int(timestamp in (100.5, 101.0)))
        self.assertEqual(self.publish.await_count, 4)
        budget = main._early_budgets[("9", "test-run")]
        self.assertEqual(len(budget.attempts), 4)  # Failure also spent a group slot.

    async def test_auto_early_attempts_do_not_wait_for_normal_auto_interval(self):
        self.enterContext(patch.object(main.settings, "auto_publish_interval", 10.0))
        async with self.connect() as socket:
            for timestamp in (100, 100.5, 101):
                self.frame_ts = timestamp
                await socket.frame()
                await self.receive(socket, "faces")
                result = await self.receive(socket, "auto_publish")
                self.assertEqual(result["data"]["published"], 1)
        self.assertEqual(self.publish.await_count, 3)

    async def test_end_waits_for_started_publish_and_refuses_new_streams(self):
        started, release = asyncio.Event(), asyncio.Event()
        async def blocked(*args, **kwargs):
            started.set()
            await release.wait()
        self.publish.side_effect = blocked
        async def delete(*args, **kwargs):
            self.assertTrue(release.is_set())
            self.assertTrue(queue.worker.done())
            return True
        self.enterContext(patch.object(main.publisher, "end_lecture", side_effect=delete))
        self.enterContext(patch.object(main, "control_lecture_archive", new_callable=AsyncMock, return_value=None))
        async with self.connect() as socket:
            await socket.frame()
            await self.receive(socket, "faces")
            await socket.recognize()
            await started.wait()
            queue, = main._crop_queues[("9", "test-run")]
            ending = asyncio.create_task(main._end_lecture("9", main.LectureEndRequest(run_id="test-run")))
            await asyncio.sleep(.01)
            async with self.connect() as refused:
                self.assertEqual((await self.receive(refused, "error"))["error"], "lecture_not_started")
            release.set()
            self.assertTrue((await ending)["deleted"])
            self.assertEqual((await self.receive(socket, "recognize_result"))["data"]["published"], 1)

    async def test_delete_failure_keeps_run_closed_to_frames_and_archive_error_is_separate(self):
        bound = SimpleNamespace(run_id="test-run")
        main.publisher.lecture_binding.side_effect = lambda _: bound

        async def delete(*args, **kwargs):
            nonlocal bound
            if delete_mock.await_count == 1:
                return False
            if bound is None:
                return False
            bound = None
            return True

        delete_mock = self.enterContext(patch.object(main.publisher, "end_lecture", side_effect=delete))
        archive = self.enterContext(patch.object(main, "control_lecture_archive", new_callable=AsyncMock))
        archive.side_effect = [OSError("archive unavailable"), None]
        request = main.LectureEndRequest(run_id="test-run")
        async with self.connect() as socket:
            await socket.frame()
            await self.receive(socket, "faces")
            with self.assertRaises(main.HTTPException) as pending:
                await main._end_lecture("9", request)
            self.assertEqual(pending.exception.status_code, 503)
            archive.assert_not_awaited()
            await socket.frame()
            self.assertEqual((await socket.next_message())["type"], "websocket.close")
            self.detect.assert_called_once()
        with self.assertRaises(main.HTTPException) as stale:
            await main._end_lecture("9", main.LectureEndRequest(run_id="old-run"))
        self.assertEqual(stale.exception.status_code, 409)
        stopped = await main._end_lecture("9", request)
        self.assertTrue(stopped["deleted"])
        self.assertEqual(stopped["archive_error"], "lecture_archive_stop_failed")
        repeated = await main._end_lecture("9", request)
        self.assertTrue(repeated["ok"])
        self.assertFalse(repeated["deleted"])


class CropQueueTest(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.release, self.started = asyncio.Event(), asyncio.Event()
        self.binding = SimpleNamespace(run_id="r1")
        self.tracker = IoUTracker()
        self.tracker.update([FaceBox(x * 3, 0, 2, 2) for x in range(70)])
        async def publish(*args, **kwargs):
            self.started.set()
            await self.release.wait()
        self.publisher = SimpleNamespace(lecture_binding=lambda _: self.binding,
                                         publish_face_jpeg=AsyncMock(side_effect=publish))
        self.queue = CropQueue(lecture_id="9", run_id="r1", publisher=self.publisher,
                               tracker=self.tracker, encode=lambda pixels: pixels.tobytes())
        self.addAsyncCleanup(self.queue.close)
        self.pixels = np.zeros((2, 2, 3), dtype=np.uint8)

    def submit(self, track, sequence, **kwargs):
        return self.queue.submit(self.pixels, {"frame_sequence": sequence},
                                 track_id=track, sequence=sequence, **kwargs)

    async def test_pending_replacement_keeps_order_and_copies_pixels(self):
        active = self.submit(1, 1)
        await self.started.wait()
        old = self.submit(2, 1)
        self.submit(3, 1)
        latest = self.submit(2, 2)
        self.assertEqual(await old, "replaced")
        self.assertEqual(list(self.queue.pending), [2, 3])
        self.assertFalse(np.shares_memory(self.queue.pending[2].pixels, self.pixels))
        self.assertEqual(self.queue.stats["replaced"], 1)
        self.release.set()
        self.assertEqual(await active, "confirmed")
        self.assertEqual(await latest, "confirmed")

    async def test_limits_expiry_and_manual_protection(self):
        self.submit(1, 1)
        await self.started.wait()
        self.queue.max_pending = 1
        protected = self.submit(2, 1, manual=True)
        self.assertEqual(await self.submit(2, 2), "protected")
        self.assertEqual(await self.submit(3, 1), "limit")
        self.queue.max_bytes = self.pixels.nbytes - 1
        self.assertEqual(await self.submit(2, 2, manual=True), "protected")
        self.queue.max_pending = 64
        self.assertEqual(await self.submit(3, 1), "limit")
        self.queue.max_bytes = 16 * 1024 * 1024
        expired = self.submit(3, 1)
        self.queue.pending[3].created -= 2
        self.release.set()
        self.assertEqual(await protected, "confirmed")
        self.assertEqual(await expired, "expired")
        self.assertEqual(self.queue.stats["expired"], 1)

    async def test_manual_joins_active_same_frame_and_run_change_discards_pending(self):
        first = self.submit(1, 1)
        await self.started.wait()
        self.assertIs(self.submit(1, 1, manual=True), first)
        pending = self.submit(2, 1)
        self.binding = SimpleNamespace(run_id="r2")
        self.release.set()
        self.assertEqual(await first, "confirmed")
        self.assertEqual(await pending, "run_changed")
        self.publisher.publish_face_jpeg.assert_awaited_once()

    async def test_close_resolves_all_waiters_and_refuses_new_work(self):
        active = self.submit(1, 1)
        await self.started.wait()
        pending = self.submit(2, 1, manual=True)
        await self.queue.close(grace=0.01)
        self.assertEqual(await active, "cancelled")
        self.assertEqual(await pending, "closed")
        self.assertEqual(await self.submit(3, 1), "closed")

    async def test_run_budget_prioritizes_first_crops_and_is_shared_between_sockets(self):
        now = [0.0]
        budget = EarlyAttemptBudget(clock=lambda: now[0])
        for _ in range(15):
            self.assertTrue(budget.take())
        self.assertFalse(budget.take())
        self.queue.budget = budget
        self.queue.clock = lambda: 100.5
        self.tracker.mark_published([1], ts=100, frame_sequence=1)
        retry = self.submit(1, 2)
        first = self.submit(2, 1, manual=True)
        await asyncio.sleep(0.01)
        self.publisher.publish_face_jpeg.assert_not_awaited()
        now[0] = 1.0
        self.queue.ready.set()
        await self.started.wait()
        self.release.set()
        self.assertEqual(await first, "confirmed")
        self.assertEqual(await retry, "confirmed")
        self.assertEqual([call.kwargs["metadata"]["frame_sequence"]
                          for call in self.publisher.publish_face_jpeg.await_args_list], [1, 2])
        other = CropQueue(lecture_id="9", run_id="r1", publisher=self.publisher,
                          tracker=self.tracker, encode=lambda pixels: b"jpeg", budget=budget)
        self.addAsyncCleanup(other.close)
        self.assertIs(other.budget, self.queue.budget)
        self.assertEqual(len(budget.attempts), 2)

    async def test_active_attempt_is_reserved_until_confirm_or_error(self):
        done = self.submit(1, 1)
        await self.started.wait()
        self.assertFalse(self.tracker.can_publish(1))
        self.assertEqual(self.tracker.recent_tracks()[0].successful_publications, 0)
        self.release.set()
        self.assertEqual(await done, "confirmed")
        self.assertEqual(self.tracker.recent_tracks()[0].successful_publications, 1)

    async def test_first_crop_has_priority_over_retry_on_another_socket(self):
        budget = self.queue.budget
        self.queue.clock = lambda: 100.5
        self.tracker.mark_published([1], ts=100, frame_sequence=1)
        retry = self.submit(1, 2)
        other_tracker = IoUTracker()
        other_tracker.update([FaceBox(0, 0, 2, 2)])
        other = CropQueue(lecture_id="9", run_id="r1", publisher=self.publisher,
                          tracker=other_tracker, encode=lambda pixels: b"jpeg", budget=budget,
                          clock=lambda: 100.5)
        self.addAsyncCleanup(other.close)
        first = other.submit(self.pixels, {"frame_sequence": 1}, track_id=1, sequence=1)
        await self.started.wait()
        self.release.set()
        self.assertEqual(await first, "confirmed")
        self.assertEqual(await retry, "confirmed")
        self.assertEqual([call.kwargs["metadata"]["frame_sequence"]
                          for call in self.publisher.publish_face_jpeg.await_args_list], [1, 2])

    async def test_automatic_work_expiring_during_encoding_is_not_published(self):
        def encode(pixels):
            self.queue.active.created -= 2
            return b"jpeg"
        self.queue.encode = encode
        done = self.submit(1, 1)
        self.assertEqual(await done, "expired")
        self.publisher.publish_face_jpeg.assert_not_awaited()

    async def test_close_during_encoding_does_not_start_a_publication(self):
        entered, release = Event(), Event()
        def encode(pixels):
            entered.set()
            release.wait(2)
            return b"jpeg"
        self.queue.encode = encode
        done = self.submit(1, 1)
        self.assertTrue(await asyncio.to_thread(entered.wait, 1))
        closing = asyncio.create_task(self.queue.close())
        await asyncio.sleep(.01)
        release.set()
        await closing
        self.assertEqual(await done, "closed")
        self.publisher.publish_face_jpeg.assert_not_awaited()

    async def test_expired_pending_crop_releases_count_and_bytes_before_admission(self):
        active = self.submit(1, 1)
        await self.started.wait()
        self.queue.max_pending = 1
        self.queue.max_bytes = self.queue.active_bytes + self.pixels.nbytes
        stale = self.submit(2, 1)
        self.queue.pending[2].created -= 2
        fresh = self.submit(3, 1)
        self.assertEqual(await asyncio.wait_for(asyncio.shield(stale), .1), "expired")
        self.assertFalse(fresh.done())
        self.assertEqual(list(self.queue.pending), [3])
        self.assertEqual(self.queue.bytes_pending, self.pixels.nbytes)
        self.assertEqual(self.queue.stats["rejected_limit"], 0)
        self.assertEqual(self.queue.stats["expired"], 1)
        self.release.set()
        self.assertEqual(await active, "confirmed")
        self.assertEqual(await fresh, "confirmed")

    async def test_expired_auto_crop_is_not_promoted_to_a_protected_manual_job(self):
        self.submit(1, 1)
        await self.started.wait()
        stale = self.submit(2, 1)
        self.queue.pending[2].created -= 2
        fresh = self.submit(2, 1, manual=True)
        self.assertIsNot(fresh, stale)
        self.assertEqual(await stale, "expired")
        self.assertTrue(self.queue.pending[2].manual)
        self.queue.pending[2].created -= 2
        self.queue.max_pending = 1
        self.assertEqual(await self.submit(3, 1), "limit")
        self.assertFalse(fresh.done())  # A manual waiter is exempt from automatic expiry.
        self.release.set()
        self.assertEqual(await fresh, "confirmed")

    async def test_expiry_runs_before_the_exhausted_run_budget_wait(self):
        self.queue.budget = EarlyAttemptBudget(clock=lambda: 0)
        for _ in range(15):
            self.queue.budget.take()
        stale = self.submit(2, 1)
        self.queue.pending[2].created -= 2
        self.assertEqual(await asyncio.wait_for(asyncio.shield(stale), .1), "expired")
        self.assertEqual(self.queue.bytes_pending, 0)
        self.publisher.publish_face_jpeg.assert_not_awaited()

    async def test_expired_first_crop_on_another_socket_does_not_delay_a_retry(self):
        other = CropQueue(lecture_id="9", run_id="r1", publisher=self.publisher,
                          tracker=self.tracker, encode=lambda pixels: b"jpeg", budget=self.queue.budget)
        self.addAsyncCleanup(other.close)
        stale = other.submit(self.pixels, {}, track_id=2, sequence=1)
        other.pending[2].created -= 2
        self.assertEqual(self.queue.budget.delay(first=False), 0)
        self.assertEqual(await stale, "expired")

    async def test_candidate_expiring_during_budget_inspection_does_not_stop_worker(self):
        self.tracker.mark_published([1], ts=100, frame_sequence=1)
        self.queue.clock = lambda: 100.5
        stale = self.submit(1, 2)
        def delay(first=False):
            self.queue.pending[1].created -= 2
            self.queue._expire_pending()
            return 0
        with patch.object(self.queue.budget, "delay", side_effect=delay):
            self.assertEqual(await asyncio.wait_for(asyncio.shield(stale), .1), "expired")
            await asyncio.sleep(0)
        self.assertFalse(self.queue.worker.done())
        self.publisher.publish_face_jpeg.assert_not_awaited()

    async def test_publish_timeout_releases_worker_and_track_for_next_frame(self):
        self.queue.publish_timeout = .05
        log = self.enterContext(patch("app.crop_queue.event"))
        cancelled = asyncio.Event()

        async def publish(*args, metadata, **kwargs):
            if metadata["frame_sequence"] == 1:
                self.started.set()
                try:
                    await asyncio.Event().wait()
                finally:
                    cancelled.set()

        self.publisher.publish_face_jpeg.side_effect = publish
        first = self.submit(1, 1, manual=True)
        await self.started.wait()
        latest = self.submit(1, 2)
        self.assertEqual(await asyncio.wait_for(asyncio.shield(first), .5), "publish_timeout")
        self.assertTrue(cancelled.is_set())
        self.assertEqual(await asyncio.wait_for(asyncio.shield(latest), .5), "confirmed")
        self.assertIs(self.submit(1, 1, manual=True), first)
        self.assertEqual(self.tracker.recent_tracks()[0].successful_publications, 1)
        self.assertEqual(self.queue.stats["publish_timeouts"], 1)
        self.assertEqual(self.queue.active_bytes, 0)
        self.assertEqual(self.publisher.publish_face_jpeg.await_count, 2)
        first_id = self.publisher.publish_face_jpeg.await_args_list[0].kwargs["metadata"]["request_id"]
        started, timed_out, next_started, confirmed = log.call_args_list
        self.assertEqual(started.args, ("crop_publish_started", "9"))
        self.assertEqual(timed_out.args, ("crop_publish_finished", "9"))
        self.assertEqual(timed_out.kwargs["outcome"], "confirm_timeout_unknown")
        for field in ("request_id", "run_id", "stream_id", "track_id", "frame_sequence",
                      "queue_wait_ms", "encoding_ms"):
            self.assertEqual(started.kwargs[field], timed_out.kwargs[field])
        self.assertEqual(timed_out.kwargs["request_id"], first_id)
        self.assertEqual(timed_out.kwargs["frame_sequence"], 1)
        self.assertGreaterEqual(timed_out.kwargs["publish_ms"], 45)
        self.assertEqual(next_started.kwargs["frame_sequence"], 2)
        self.assertEqual(confirmed.kwargs["outcome"], "confirmed")


class LocalDetectorTest(unittest.TestCase):
    def test_tracker_maximizes_pair_count_then_iou_independently_of_box_order(self):
        def face(x):
            return FaceBox(x, 0, 30, 30)

        for candidates in ([face(8), face(0)], [face(6), face(13)]):
            for order in (candidates, candidates[::-1]):
                tracker = IoUTracker(iou_threshold=.3)
                self.assertEqual([item.track_id for item in tracker.update([face(0), face(18)])], [1, 2])
                ids = {item.face.x: item.track_id for item in tracker.update(order)}
                expected = {8: 2, 0: 1} if candidates[0].x == 8 else {6: 1, 13: 2}
                self.assertEqual(ids, expected)

    def test_tracker_recovers_two_recent_neighbors_independently_of_order(self):
        boxes = [FaceBox(20, y, 20, 20) for y in (20, 42)]
        moved = [box.translated(12, 0) for box in boxes]
        for order in (moved, moved[::-1]):
            tracker = IoUTracker(fallback_max_age=0.6)
            tracker.update(boxes, ts=100)
            tracker.mark_published([1, 2], ts=100, frame_sequence=1)
            self.assertEqual(tracker.update([], ts=100.2), [])

            recovered = tracker.update(order, ts=100.4)
            self.assertEqual({item.face.y: item.track_id for item in recovered}, {20: 1, 42: 2})
            self.assertTrue(all(not item.should_publish for item in recovered))
            tracks = tracker.recent_tracks(ts=100.4)
            self.assertEqual([track.bbox for track in tracks], moved)
            self.assertEqual([track.last_published_sequence for track in tracks], [1, 1])

    def test_tracker_fallback_rejects_ambiguity_in_either_direction(self):
        box = FaceBox(20, 20, 20, 20)
        neighbors = [box.translated(-12, 0), box.translated(12, 0)]
        for previous, incoming in ((neighbors, [box]), ([box], neighbors)):
            for order in (incoming, incoming[::-1]):
                tracker = IoUTracker(fallback_max_age=0.6)
                tracker.update(previous, ts=100)
                self.assertEqual([item.track_id for item in tracker.update(order, ts=100.4)],
                                 list(range(len(previous) + 1, len(previous) + len(incoming) + 1)))

    def test_tracker_fallback_counts_candidates_already_matched_by_iou(self):
        first = FaceBox(20, 20, 20, 20)
        second = first.translated(24, 0)
        for previous, incoming in (
            # The unmatched detection can belong to either recent track.
            ([first, second], [first, first.translated(12, 0)]),
            # The unmatched track can belong to either incoming detection.
            ([first, first.translated(12, 0)], [first, second]),
        ):
            for order in (incoming, incoming[::-1]):
                tracker = IoUTracker(fallback_max_age=0.6)
                tracker.update(previous, ts=100)
                matched = tracker.update(order, ts=100.4)
                self.assertEqual({item.face.x: item.track_id for item in matched},
                                 {first.x: 1, incoming[1].x: 3})

    def test_tracker_fallback_counts_strong_candidates_even_when_scale_differs(self):
        a = FaceBox(40, 40, 20, 20)
        b = FaceBox(48, 48, 24, 24)
        c = FaceBox(32, 40, 20, 20)
        d = FaceBox(34, 34, 32, 32)
        for previous, incoming in (([a, b], [c, d]), ([c, d], [a, b])):
            for order in (incoming, incoming[::-1]):
                with self.subTest(previous=previous, order=order):
                    tracker = IoUTracker(fallback_max_age=0.6)
                    tracker.update(previous, ts=100)
                    tracker.mark_published([2], ts=100, frame_sequence=1)
                    self.assertFalse(tracker.can_publish(2, ts=100.4, frame_sequence=2))

                    matched = {item.face.x: item for item in tracker.update(order, ts=100.4)}
                    self.assertEqual(matched[incoming[0].x].track_id, 1)
                    fresh = matched[incoming[1].x]
                    self.assertEqual(fresh.track_id, 3)
                    self.assertTrue(fresh.should_publish)
                    self.assertTrue(tracker.can_publish(fresh.track_id, ts=100.4, frame_sequence=2))

    def test_tracker_fallback_rejects_stale_tracks_jumps_and_scale_changes(self):
        box = FaceBox(20, 20, 20, 20)
        for incoming, age in (
            (box.translated(12, 0), .601),
            (box.translated(10, 10), .4),
            (FaceBox(11, 11, 38, 38), .4),
        ):
            with self.subTest(incoming=incoming, age=age):
                tracker = IoUTracker(fallback_max_age=0.6)
                tracker.update([box], ts=100)
                self.assertEqual(tracker.update([incoming], ts=100 + age)[0].track_id, 2)

        default_tracker = IoUTracker()
        default_tracker.update([box], ts=100)
        self.assertEqual(default_tracker.update([box.translated(12, 0)], ts=100.4)[0].track_id, 2)

    def test_overlapping_faces_with_distinct_landmarks_survive_both_orders(self):
        neighbor = PRIMARY.translated(12, 0)
        self.assertGreater(main.detector._iou(PRIMARY, neighbor), main.detector._tile_nms_iou)
        for pair in ([PRIMARY, neighbor], [neighbor, PRIMARY]):
            self.assertCountEqual(main.detector.merge_faces(pair), pair)

    def test_missing_or_ambiguous_landmarks_do_not_trigger_nested_merge(self):
        shifted = tuple((x + 7, y) for x, y in PRIMARY.landmarks)
        for landmarks in ((), shifted):
            large = FaceBox(80, 80, 90, 90, landmarks)
            self.assertCountEqual(main.detector.merge_faces([large, PRIMARY]), [large, PRIMARY])

    def test_roi_merges_duplicate_but_rejects_two_distinct_candidates(self):
        image = np.zeros((200, 200, 3), dtype=np.uint8)
        track = Track(1, PRIMARY, 100, 100)
        neighbor = PRIMARY.translated(12, 0)
        with patch.object(main.detector, "detect", side_effect=[[], []]), \
                patch.object(main.detector, "_last_detection_used_tiles", False), \
                patch.object(main.detector, "last_detection_stats", {}), \
                patch.object(main.settings, "tracker_iou_threshold", .3), \
                patch.object(main.detector, "detect_near", side_effect=[
                    [NESTED_DUPLICATE, PRIMARY], [NESTED_DUPLICATE, PRIMARY, neighbor],
                ]):
            measured = {}
            self.assertEqual(main._detect_browser_faces(image, [track], 0, measured)[0], [PRIMARY])
            self.assertEqual(measured["duplicates_merged"], 1)
            self.assertEqual(main._detect_browser_faces(image, [track], 0)[0], [])

    def test_mediapipe_landmarks_use_image_and_tile_coordinates(self):
        detector = FaceDetector.__new__(FaceDetector)
        detector._detector = SimpleNamespace(process=lambda _: SimpleNamespace(detections=[
            SimpleNamespace(location_data=SimpleNamespace(
                relative_bounding_box=SimpleNamespace(xmin=.1, ymin=.1, width=.5, height=.5),
                relative_keypoints=[SimpleNamespace(x=x, y=y) for x, y in
                                    ((.2, .2), (.4, .2), (.3, .4), (.3, .5))],
            )),
        ]))
        face, = detector._detect_single(np.zeros((40, 100, 3), dtype=np.uint8))
        self.assertEqual(face.landmarks, ((20, 8), (40, 8), (30, 16)))
        self.assertEqual(face.translated(10, 30).landmarks, ((30, 38), (50, 38), (40, 46)))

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


class FarRegionsTest(unittest.TestCase):
    def test_regions_validate_count_finite_values_size_and_boundaries(self):
        from app.config import parse_far_detect_regions
        self.assertEqual(parse_far_detect_regions("[]"), [])
        self.assertEqual(parse_far_detect_regions("[[0,0,1,1]]"), [(0., 0., 1., 1.)])
        for raw in ('{}', 'null', '[[0,0,1,1]]'[:-1], '[[0,0,0,1]]',
                    '[[0,0,2,1]]', '[[-0.1,0,0.2,1]]', '[[0,0,NaN,1]]',
                    '[[true,0,1,1]]', '[[0,0,1,1],[0,0,1,1],[0,0,1,1]]'):
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                parse_far_detect_regions(raw)

    def test_regions_translate_deduplicate_and_skip_full_grid_frames(self):
        image = np.zeros((100, 200, 3), dtype=np.uint8)
        with patch.multiple(main.detector, _tile_enabled=True, _tile_cols=1, _tile_rows=1,
                            _tile_every_n_frames=2, _frame_counter=0,
                            _far_regions=((.25, .2, .5, .5),)), \
                patch.object(main.detector, "_detect_single", side_effect=[
                    [FaceBox(60, 30, 20, 20)], [FaceBox(10, 10, 20, 20)],
                    [], [FaceBox(30, 30, 20, 20)],
                ]) as detect:
            faces, _ = main._detect_browser_faces(image, [], 0)
            self.assertEqual(faces, [FaceBox(60, 30, 20, 20)])
            self.assertEqual(detect.call_args.args[0].shape, (50, 100, 3))
            self.assertEqual(main.detector.last_detection_stats["far_region_0_faces"], 1)
            faces, _ = main._detect_browser_faces(image, [], 0)
            self.assertEqual(faces, [FaceBox(30, 30, 20, 20)])
            self.assertEqual(main.detector.last_detection_stats["far_region_passes"], 0)
            self.assertEqual(detect.call_count, 4)

    def test_empty_regions_preserve_call_schedule_and_six_frame_experiment(self):
        image = np.zeros((1080, 1920, 3), dtype=np.uint8)
        for cadence, regions, expected in (
                (2, (), 60), (1, (), 108),
                (2, ((.1, .1, .4, .3), (.5, .1, .4, .3)), 72),
                (6, ((.1, .1, .4, .3), (.5, .1, .4, .3)), 48)):
            with patch.multiple(main.detector, _tile_enabled=True, _tile_cols=4, _tile_rows=2,
                                _tile_every_n_frames=cadence, _frame_counter=0, _far_regions=regions), \
                    patch.object(main.detector, "_detect_single", return_value=[]) as detect:
                for _ in range(12):
                    main._detect_browser_faces(image, [], 0)
                self.assertEqual(detect.call_count, expected)


class BrowserDetectRegionTest(unittest.TestCase):
    def test_validate_one_optional_normalized_region(self):
        from app.config import parse_browser_detect_region

        self.assertIsNone(parse_browser_detect_region("[]"))
        self.assertEqual(parse_browser_detect_region("[0.25, 0.125, 0.5, 0.75]"), (.25, .125, .5, .75))
        for raw in ("invalid", "null", "{}", "[[0,0,1,1]]", "[0,0,0,1]", "[0.5,0,1,1]",
                    "[0,-0.5,1,1]", "[true,0,1,1]", "[0,0,NaN,1]"):
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                parse_browser_detect_region(raw)

    def test_full_frame_and_tiles_use_one_model_without_opt_in(self):
        full = SimpleNamespace(process=Mock(return_value=SimpleNamespace(detections=[])))
        with patch("app.detector.mp.solutions.face_detection.FaceDetection", return_value=full) as factory:
            detector = FaceDetector(tile_enabled=True, tile_cols=4, tile_rows=2)
            measured = {}
            with patch.object(main, "detector", detector):
                main._detect_browser_faces(np.zeros((100, 200, 3), dtype=np.uint8), [], 0, measured)
        factory.assert_called_once_with(model_selection=1, min_detection_confidence=.50)
        self.assertEqual(full.process.call_count, 9)
        self.assertEqual(measured["model_passes"], 9)
        self.assertEqual(measured["browser_region_passes"], 0)

    def test_browser_crop_uses_reused_short_model_and_translates_box_and_landmarks(self):
        def result_box(width):
            return SimpleNamespace(location_data=SimpleNamespace(
                relative_bounding_box=SimpleNamespace(xmin=.25, ymin=.25, width=width, height=.25),
                relative_keypoints=[SimpleNamespace(x=x, y=y)
                                    for x, y in ((.3125, .3125), (.4375, .3125), (.375, .375))],
            ))

        full = SimpleNamespace(process=Mock(return_value=SimpleNamespace(detections=[])))
        short = SimpleNamespace(process=Mock(return_value=SimpleNamespace(detections=[
            result_box(.25), result_box(19 / 360),
        ])))
        region = (524 / 1920, 509 / 1080, 360 / 1920, 360 / 1080)
        image = np.zeros((1080, 1920, 3), dtype=np.uint8)
        image[509:869, 524:884] = (32, 63, 95)
        measured = {}
        with patch("app.detector.mp.solutions.face_detection.FaceDetection", side_effect=[full, short]) as factory:
            detector = FaceDetector(min_confidence=.75, tile_enabled=True, tile_cols=4, tile_rows=2,
                                    browser_region=region)
            detector.detect(image)  # Server-camera route remains on the original model.
            with patch.object(main, "detector", detector):
                faces, _ = main._detect_browser_faces(image, [], 0, measured)
                main._detect_browser_faces(image, [], 0)
        self.assertEqual([call.kwargs for call in factory.call_args_list], [
            {"model_selection": 1, "min_detection_confidence": .75},
            {"model_selection": 0, "min_detection_confidence": .50},
        ])
        self.assertEqual(full.process.call_count, 27)
        self.assertEqual(short.process.call_count, 2)
        crop = short.process.call_args.args[0]
        self.assertEqual(crop.shape, (360, 360, 3))
        self.assertTrue(np.all(crop == (95, 63, 32)))
        self.assertEqual(faces, [FaceBox(614, 599, 90, 90, ((636.5, 621.5), (681.5, 621.5), (659, 644)))])
        self.assertEqual(measured["model_passes"], 10)
        self.assertEqual(measured["browser_region_candidates"], 2)
        self.assertEqual(measured["browser_region_faces"], 1)

    def test_merge_confirmed_region_duplicates_but_preserve_adjacent_faces(self):
        detector = main.detector
        neighbor = PRIMARY.translated(12, 0)
        self.assertGreater(detector._iou(neighbor, PRIMARY), detector._tile_nms_iou)
        region_model = object()

        def detect_single(image, *, model=None):
            if model is region_model:
                return [face.translated(-50, -40) for face in (PRIMARY, PRIMARY, neighbor)]
            return [NESTED_DUPLICATE, neighbor] if image.shape[:2] == (200, 200) else []

        with patch.multiple(detector, _tile_enabled=True, _tile_rows=2, _tile_cols=4, _tile_every_n_frames=1,
                            _browser_region=(.25, .2, .5, .5), _browser_region_detector=region_model), \
                patch.object(detector, "_detect_single", side_effect=detect_single):
            measured = {}
            faces, _ = main._detect_browser_faces(np.zeros((200, 200, 3), dtype=np.uint8), [], 0, measured)
        self.assertCountEqual(faces, [PRIMARY, neighbor])
        self.assertEqual(measured["duplicates_merged"], 3)
        self.assertEqual(measured["browser_region_candidates"], 3)
        self.assertEqual(measured["browser_region_faces"], 1)
