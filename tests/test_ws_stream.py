import asyncio
import json
import os
import runpy
import time
import unittest
from contextlib import asynccontextmanager, nullcontext
from threading import Event
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

import cv2
import numpy as np

from app import config, main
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
        await self.image(np.full((size, size, 3), shade, dtype=np.uint8))

    async def image(self, image):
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
            main.publisher, "lecture_binding", return_value=SimpleNamespace(run_id="test-run", admitted=True, admission_closed=asyncio.Event()),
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

    async def test_profile_d_uses_shift_for_ids_without_enabling_browser_hints(self):
        self.enterContext(patch.multiple(main.settings, profile_d=True, auto_publish_interval=10,
                                         browser_camera_shift_enabled=False, browser_fresh_projection_enabled=False))
        self.detect.side_effect = [[self.face], [self.face.translated(30, 0)]]
        score = self.enterContext(patch.object(main, "face_quality", wraps=main.face_quality))
        motion = self.enterContext(patch.object(main, "BrowserCameraShift")).return_value
        motion.hint = None
        async with self.connect() as socket:
            await socket.frame(size=300)
            first = await self.receive(socket, "faces")
            self.assertEqual((await self.receive(socket, "auto_publish"))["data"]["published"], 1)
            self.assertEqual(score.call_args.args[1], self.face)
            self.frame_ts += 0.2
            motion.hint = {"from_input_sequence": 1, "dx": .10, "dy": 0.}
            await socket.frame(size=300)
            second = await self.receive(socket, "faces")
            self.assertEqual(second["tracks"][0]["id"], first["tracks"][0]["id"])
            self.assertNotIn("camera_shift", second)
            self.assertEqual(second["tracks"][0]["bbox"][0], .12)
        self.publish.assert_awaited_once()

    async def test_dropped_jpeg_breaks_identity_only_in_d(self):
        started, release = Event(), Event()

        def detect(image, *, frame_number):
            if frame_number == 1:
                started.set()
                if not release.wait(3):
                    raise TimeoutError("first frame was not released")
            return [self.face]

        self.detect.side_effect = detect
        async with self.connect() as socket:
            try:
                await socket.frame(10)
                self.assertTrue(await asyncio.to_thread(started.wait, 2))
                self.frame_ts += .2
                await socket.frame(20)
                self.frame_ts += .2
                await socket.frame(30)
                # The receiver reads the next message only after JPEG 3 was decoded.
                await socket.deliver({"type": "websocket.receive", "text": "{}"})
            finally:
                release.set()
            first = await self.receive(socket, "faces")
            third = await self.receive(socket, "faces")
            self.assertEqual([first["input_sequence"], third["input_sequence"]], [1, 3])
            self.assertEqual(first["tracks"][0]["id"], 1)
            self.assertEqual(third["tracks"][0]["id"], 2 if main.settings.profile_d else 1)
            self.frame_ts += .2
            await socket.frame(40)
            fourth = await self.receive(socket, "faces")
            self.assertEqual(fourth["tracks"], third["tracks"])
        counts, = [c.kwargs for c in self.log.call_args_list if c.args[0] == "camera_frame_counts"]
        self.assertEqual(counts["frames_dropped"], 1)

    async def test_profile_d_pause_after_match_allows_new_crop_at_same_position(self):
        self.enterContext(patch.object(main.settings, "profile_d", True))
        clock = self.enterContext(patch.object(main, "monotonic", return_value=100.))
        self.enterContext(patch("app.crop_queue.time", SimpleNamespace(monotonic=clock)))
        async with self.connect() as socket:
            await socket.frame()
            first = await self.receive(socket, "faces")
            self.assertEqual((await self.recognize(socket))["published"], 1)
            queue, = main._crop_queues[("9", "test-run")]
            meta, = self.published_metadata()
            queue.accept_feedback([{**meta, "outcome": "match"}], meta["stream_id"])
            self.assertFalse(queue.tracker.can_publish(1, ts=102.6, frame_sequence=2))
            clock.return_value += 2.6
            self.frame_ts += 2.6
            await socket.frame()
            second = await self.receive(socket, "faces")
            self.assertEqual([first["input_sequence"], second["input_sequence"]], [1, 2])
            self.assertEqual([first["tracks"][0]["id"], second["tracks"][0]["id"]], [1, 2])
            self.assertEqual((await self.recognize(socket))["published"], 1)
            self.assertEqual([item["track_id"] for item in self.published_metadata()], [1, 2])

    async def test_profile_d_aged_out_detection_cannot_bridge_two_tracked_inputs(self):
        self.enterContext(patch.object(main.settings, "profile_d", True))
        clock = self.enterContext(patch.object(main, "monotonic", return_value=100.))

        def slow_second(image, *, frame_number):
            if frame_number == 2:
                clock.return_value += 1.1
            return [self.face]

        self.detect.side_effect = slow_second
        async with self.connect() as socket:
            await socket.frame()
            self.assertEqual((await self.receive(socket, "faces"))["tracks"][0]["id"], 1)
            await socket.frame()
            await socket.recognize()
            self.assertEqual((await self.receive(socket, "error"))["error"], "stale_frame")
            await socket.frame()
            third = await self.receive(socket, "faces")
            self.assertEqual((third["input_sequence"], third["tracks"][0]["id"]), (3, 2))

    async def test_manual_expiry_reports_partial_delivery_then_allows_fresh_frame(self):
        self.enterContext(patch.object(main.settings, "profile_d", True))
        clock = self.enterContext(patch.object(main, "monotonic", return_value=100.))
        self.enterContext(patch("app.crop_queue.time", SimpleNamespace(monotonic=clock)))
        self.detect.return_value = [self.face, FaceBox(36, 8, 24, 24)]

        async def confirm(*args, **kwargs):
            clock.return_value += 1

        self.publish.side_effect = confirm
        async with self.connect() as socket:
            await socket.frame()
            await self.receive(socket, "faces")
            result = await self.recognize(socket)
            self.assertEqual(result["published"], 1)
            self.assertEqual(result["status"], "expired")
            self.assertEqual(result["statuses"], ["confirmed", "expired"])
            self.publish.side_effect = None
            self.frame_ts += 1
            await socket.frame()
            await self.receive(socket, "faces")
            self.assertEqual((await self.recognize(socket))["published"], 2)
        self.assertEqual([item["frame_sequence"] for item in self.published_metadata()], [1, 2, 2])

    async def test_manual_expiry_without_crop_queue_after_encoding(self):
        self.enterContext(patch.multiple(main.settings, profile_d=True, tracker_enabled=False))
        clock = self.enterContext(patch.object(main, "monotonic", return_value=100.))

        def encode(*args):
            clock.return_value += 1
            return b"jpeg"

        self.enterContext(patch.object(main.camera, "encode_jpeg", side_effect=encode))
        for mode in ("faces", "frame"):
            with self.subTest(mode=mode), patch.object(main.settings, "publish_mode", mode):
                async with self.connect() as socket:
                    await socket.frame()
                    await self.receive(socket, "faces")
                    result = await self.recognize(socket)
                    self.assertEqual((result["published"], result["status"]), (0, "expired"))
        self.publish.assert_not_awaited()

    async def test_manual_reuse_without_crop_queue_does_not_retry_an_unknown_send(self):
        self.enterContext(patch.multiple(main.settings, profile_d=True, tracker_enabled=False))
        self.detect.return_value = [self.face, FaceBox(36, 8, 24, 24)]
        self.publish.side_effect = [None, TimeoutError(), None, None]
        async with self.connect() as socket:
            await socket.frame()
            await self.receive(socket, "faces")
            result = await self.recognize(socket)
            self.assertEqual((result["published"], result["status"]), (1, "publish_unknown"))
            self.assertEqual(await self.recognize(socket), result)
            self.assertEqual(self.publish.await_count, 2)
            await socket.frame()
            await self.receive(socket, "faces")
            self.assertEqual((await self.recognize(socket))["published"], 2)

    async def test_profile_d_health_follows_socket_and_rejects_stale_manual_requests(self):
        self.enterContext(patch.multiple(main.settings, tracking_profile="D", profile_d=True))
        clock = self.enterContext(patch.object(main, "monotonic", return_value=100.))
        async with self.connect() as socket:
            await socket.frame()
            await self.receive(socket, "faces")
            clock.return_value += 3.5
            await socket.recognize()
            self.assertEqual((await self.receive(socket, "error"))["error"], "stale_frame")
            report = await main.lecture_stream_health(9)
            self.assertEqual(report["profile"], "D")
            stream, = report["streams"]
            self.assertTrue(stream["stalled"])
            self.assertEqual(stream["last_frame_age_ms"], 3500)
            self.assertEqual(stream["stale_frames"], 1)
            self.assertEqual(stream["crop_queue"]["pending"], 0)
            self.assertEqual((await main.lecture_stream_health(8))["streams"], [])
            await socket.frame()
            await self.receive(socket, "faces")
            self.assertFalse((await main.lecture_stream_health(9))["streams"][0]["stalled"])
        self.assertEqual((await main.lecture_stream_health(9))["streams"], [])
        self.publish.assert_not_awaited()
        summary = next(c.kwargs for c in self.log.call_args_list if c.args[0] == "camera_frame_counts")
        self.assertEqual(summary["stale_frames"], 1)
        self.assertGreaterEqual(summary["detector_wait_ms_p95"], 0)
        self.assertIsNotNone(summary["receive_to_result_ms_p95"])

    async def test_profile_d_drops_result_that_aged_out_during_detection(self):
        self.enterContext(patch.multiple(main.settings, profile_d=True, auto_publish_interval=10))
        clock = self.enterContext(patch.object(main, "monotonic", return_value=100.))

        def slow_detection(*args, **kwargs):
            clock.return_value += 1.1
            return [self.face]

        self.detect.side_effect = slow_detection
        async with self.connect() as socket:
            await socket.frame()
            await socket.recognize()
            self.assertEqual((await self.receive(socket, "error"))["error"], "stale_frame")
            self.assertEqual((await main.lecture_stream_health(9))["streams"][0]["stale_frames"], 1)
            main.settings.auto_publish_interval = 0
            self.detect.side_effect = None
            self.detect.return_value = [self.face.translated(40, 0)]
            await socket.frame(size=128)
            result = await self.receive(socket, "faces")
            self.assertEqual(result["tracks"][0]["id"], 1)
            self.assertEqual(result["input_sequence"], 2)
        self.publish.assert_not_awaited()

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

    async def test_two_region_copies_produce_one_track_and_one_publication(self):
        region_model = object()

        def detect_single(image, *, model=None):
            if model is region_model:
                return [PRIMARY.translated(-50, -40)] * 2
            return [PRIMARY]

        with patch.multiple(main.detector, _tile_enabled=False, _far_regions=(),
                            _browser_region=(.25, .2, .5, .5), _browser_region_detector=region_model), \
                patch.object(main.detector, "detect", wraps=FaceDetector.detect.__get__(main.detector)), \
                patch.object(main.detector, "_detect_single", side_effect=detect_single):
            async with self.connect() as socket:
                await socket.frame(size=200)
                response = await self.receive(socket, "faces")
                self.assertEqual(len(response["tracks"]), 1)
                self.assertEqual((await self.recognize(socket))["published"], 1)
        self.publish.assert_awaited_once()
        self.assertEqual(self.published_metadata()[0]["original_bbox"], [107, 107, 36, 36])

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
        # A 500 ms gap still permits association and meets the early retry interval.
        await self.check_motion_and_miss((100.0, 100.25, 100.5, 100.75, 101.0, 110.0), [1, 1, 1, 2])

    async def test_two_second_absence_cannot_restore_a_neighbors_id_in_d(self):
        # Each one-second input gap breaks continuity in D. The second
        # detection consumes ID 2 even though its crop is not requested.
        expected = [1, 3, 4, 5] if main.settings.profile_d else [1, 1, 1, 2]
        await self.check_motion_and_miss((100.0, 101.0, 102.0, 103.0, 104.0, 110.0), expected)

    async def check_motion_and_miss(self, timestamps, expected_ids):
        self.enterContext(patch.object(main.settings, "tracker_republish_interval", 0.0))
        update = self.enterContext(patch.object(
            main.IoUTracker, "update", autospec=True, side_effect=main.IoUTracker.update,
        ))
        self.detect.side_effect = [
            [FaceBox(2, 8, 24, 24)], [FaceBox(12, 8, 24, 24)], [FaceBox(22, 8, 24, 24)],
            [], [FaceBox(22, 8, 24, 24)], [FaceBox(22, 8, 24, 24)],
        ]
        async with self.connect() as socket:
            for step, timestamp in enumerate(timestamps):
                self.frame_ts = timestamp
                await socket.frame()
                await self.receive(socket, "faces")
                if step != 1:  # Intermediate motion is observed without a publish.
                    result = await self.recognize(socket)
                    self.assertEqual(result["published"], int(step != 3))

        self.assertEqual([m["track_id"] for m in self.published_metadata()], expected_ids)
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

    async def test_follow_camera_is_per_socket_and_runs_once_before_detection(self):
        image = np.random.default_rng(42).integers(0, 256, (180, 320, 3), dtype=np.uint8)
        initial = (.25, .25, .5, .5)
        region_model = object()
        has_face = True

        def detect_single(crop, *, model=None):
            self.assertTrue(main._detector_lock.locked())
            if model is not region_model:
                return []
            return [self.face] if has_face else []

        async def sample(socket, offset, expected_x, expected_y, *, resized=False):
            frame = np.roll(image, (4 * offset, 10 * offset), axis=(0, 1))
            if resized:
                frame = cv2.resize(frame, (640, 360))
            await socket.image(frame)
            response = await self.receive(socket, "faces")
            self.assertNotIn("camera_shift", response)
            self.assertNotIn("camera_projection", response)
            if not has_face:
                self.assertEqual(response["tracks"], [])
                return
            track, = response["tracks"]
            x, y, _, _ = track["bbox"]
            self.assertEqual(round(x * frame.shape[1]), expected_x + self.face.x)
            self.assertEqual(round(y * frame.shape[0]), expected_y + self.face.y)

        with patch.multiple(main.settings, browser_detect_region=initial, browser_detect_follow_camera=True), \
                patch.multiple(main.detector, _tile_enabled=True, _tile_rows=2, _tile_cols=4,
                               _tile_every_n_frames=1, _browser_region=initial,
                               _browser_region_detector=region_model), \
                patch.object(main.detector, "detect", wraps=FaceDetector.detect.__get__(main.detector)), \
                patch.object(main.detector, "_detect_single", side_effect=detect_single) as passes:
            async with self.connect() as a, self.connect() as b:
                await sample(a, 0, 80, 45)
                await sample(b, 0, 80, 45)
                self.frame_ts += .2
                await sample(a, 1, 90, 49)
                self.assertEqual((await self.recognize(a))["published"], 1)
                self.assertEqual(self.published_metadata()[0]["original_bbox"], [96, 57, 24, 24])
                await sample(b, -1, 70, 41)
                self.frame_ts += .2
                has_face = False
                await sample(a, 2, 100, 53)
                self.assertEqual((await self.recognize(a))["published"], 0)
                self.publish.assert_awaited_once()
                has_face = True
                await sample(b, -2, 160, 90, resized=True)
                self.frame_ts += .2
                await sample(a, 2, 100, 53)
                await a.deliver({"type": "websocket.receive", "bytes": b"broken"})
                await sample(a, 3, 80, 45)
            async with self.connect() as reconnected:
                await sample(reconnected, 1, 80, 45)
            self.assertEqual(main.detector._browser_region, initial)
        summaries = [call.kwargs for call in self.log.call_args_list if call.args[0] == "camera_frame_counts"]
        self.assertEqual(passes.call_count, 90)
        self.assertEqual(sum(s["camera_motion_samples"] for s in summaries), 9)
        self.assertEqual(sum(s["model_passes"] for s in summaries), 90)
        for summary in summaries:
            self.assertGreater(summary["camera_motion_ms_max"], 0)
            self.assertGreaterEqual(summary["camera_motion_ms_total"], summary["camera_motion_ms_max"])

    def watch_region_detection(self, initial):
        self.enterContext(patch.multiple(
            main.settings, browser_detect_region=initial, browser_detect_follow_camera=True,
            browser_camera_shift_enabled=True, browser_fresh_projection_enabled=True,
        ))
        self.enterContext(patch.multiple(
            main.detector, _tile_enabled=True, _tile_rows=2, _tile_cols=4, _tile_every_n_frames=1,
            _browser_region=initial, _browser_region_detector=object(),
        ))
        self.enterContext(patch.object(main.detector, "detect", wraps=FaceDetector.detect.__get__(main.detector)))
        passes = self.enterContext(patch.object(
            main.detector, "_detect_single", side_effect=lambda crop, *, model=None: [self.face] if model else [],
        ))
        estimate = self.enterContext(patch.object(
            main.BrowserCameraShift, "estimate", autospec=True, side_effect=main.BrowserCameraShift.estimate,
        ))
        return passes, estimate

    async def test_paused_motion_on_two_sockets_uses_one_estimate_per_jpeg_not_per_request(self):
        image = np.zeros((180, 320, 3), dtype=np.uint8)
        passes, estimate = self.watch_region_detection((.25, .25, .5, .5))
        steps = [(dx / 320, 0.) for dx in (1, -1, 0, 0, 1, -1, 0, 0)]
        with patch("app.camera_shift._common_translation", side_effect=steps) as motion:
            async with self.connect() as a, self.connect() as b:
                for i, distance in enumerate([0, 0, 1, 1, 2]):
                    self.frame_ts += .2
                    for socket, sign in ((a, 1), (b, -1)):
                        await socket.image(image)
                        result = await self.receive(socket, "faces")
                        self.assertNotIn("camera_shift", result)
                        self.assertNotIn("camera_projection", result)
                        track, = result["tracks"]
                        self.assertEqual(round(track["bbox"][0] * 320), 80 + sign * distance + self.face.x)
                    for _ in range(2):
                        await self.recognize(a)
                    self.assertEqual(estimate.call_count, 2 * (i + 1))
                    self.assertEqual(motion.call_count, 2 * i)
                    self.assertEqual(passes.call_count, 20 * (i + 1))

    async def test_weak_first_frame_reacquires_the_region_without_skipping_base_detection(self):
        passes, estimate = self.watch_region_detection((.25, .25, .5, .5))
        scene = np.random.default_rng(291).integers(0, 255, (360, 640, 3), dtype=np.uint8)
        scene = cv2.resize(scene, (1920, 1080), interpolation=cv2.INTER_NEAREST)
        first = np.zeros_like(scene)
        cv2.putText(first, "00:00:01", (10, 61), cv2.FONT_HERSHEY_SIMPLEX, 1.8, (255,) * 3, 4)
        inset = np.zeros_like(scene)
        inset[108:972, 192:1728] = scene[108:972, 192:1728]

        async def verify(preview, *, flow_error=False):
            async with self.connect() as socket:
                for i, frame in enumerate([preview] + [scene] * 27):
                    self.frame_ts += .2
                    _, jpeg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
                    fault = patch("app.camera_shift._common_translation", side_effect=cv2.error)
                    with fault if flow_error and i == 1 else nullcontext():
                        await socket.deliver({"type": "websocket.receive", "bytes": jpeg.tobytes()})
                        result = await self.receive(socket, "faces")
                    self.assertEqual(result["input_sequence"], i + 1)
                    self.assertNotIn("camera_shift", result)
                    self.assertNotIn("camera_projection", result)
                    self.assertEqual(estimate.call_count, 1)
                    self.assertEqual(passes.call_args_list[0].args[0].shape, (1080, 1920, 3))
                    self.assertEqual(sum(call.kwargs.get("model") is None for call in passes.call_args_list), 9)
                    self.assertEqual(passes.call_count, 9 + int(i != 1))
                    self.assertEqual(len(result["tracks"]), int(i != 1))
                    estimate.reset_mock()
                    passes.reset_mock()
                    main.detector.detect.reset_mock()
                    self.near.reset_mock()

        await verify(first)
        await verify(inset)
        await verify(first, flow_error=True)
        self.publish.assert_not_awaited()

    async def test_lost_target_has_no_extra_pass_track_or_publication_until_reattached(self):
        image = np.random.default_rng(82).integers(0, 256, (180, 320, 3), dtype=np.uint8)
        passes, estimate = self.watch_region_detection((.25, .25, .5, .5))
        async with self.connect() as socket:
            for i, offset in enumerate([0, 8, None, None, None, None, 16, 24]):
                self.frame_ts += .2
                await socket.image(np.zeros_like(image) if offset is None else np.roll(image, offset, axis=1))
                result = await self.receive(socket, "faces")
                if offset is None:
                    self.assertEqual(result["tracks"], [])
                    self.assertEqual(result["faces"], [])
                    self.assertEqual((await self.recognize(socket))["published"], 0)
                else:
                    track, = result["tracks"]
                    self.assertEqual(round(track["bbox"][0] * 320), 80 + offset + self.face.x)
                if i in (1, 7):
                    self.assertEqual(result["camera_shift"]["from_input_sequence"], i)
                    self.assertEqual(result["camera_projection"], result["camera_shift"])
                else:
                    self.assertNotIn("camera_shift", result)
                    self.assertNotIn("camera_projection", result)
                self.assertEqual(estimate.call_count, i + 1)
        self.assertEqual(passes.call_count, 8 * 9 + 4)
        self.publish.assert_not_awaited()

    async def test_verified_fallback_at_edge_never_becomes_a_browser_hint(self):
        image = np.random.default_rng(1284).integers(0, 256, (180, 320, 3), dtype=np.uint8)
        passes, estimate = self.watch_region_detection((.5, .25, .25, .5))
        with patch("app.camera_shift._common_translation", return_value=None):
            async with self.connect() as socket:
                for i, amount in enumerate((0, 1, 2, 3, 4, 3, 2, 1, 0)):
                    self.frame_ts += .2
                    moved = cv2.warpAffine(image, np.float32([[1, 0, 32 * amount], [0, 1, 0]]),
                                           (320, 180), borderMode=cv2.BORDER_REPLICATE)
                    await socket.image(moved)
                    result = await self.receive(socket, "faces")
                    self.assertNotIn("camera_shift", result)
                    self.assertNotIn("camera_projection", result)
                    if amount == 4:
                        self.assertEqual(result["tracks"], [])
                        self.assertEqual(result["faces"], [])
                        self.assertEqual((await self.recognize(socket))["published"], 0)
                    else:
                        track, = result["tracks"]
                        self.assertEqual(round(track["bbox"][0] * 320), min(240, 160 + 32 * amount) + self.face.x)
                    self.assertEqual(estimate.call_count, i + 1)
        self.assertEqual(passes.call_count, 9 * 9 + 8)
        self.publish.assert_not_awaited()

    async def test_slow_region_motion_is_private_to_the_socket_and_never_sent_as_a_hint(self):
        image = np.zeros((180, 320, 3), dtype=np.uint8)
        initial = (.25, .25, .5, .5)
        model = object()

        def detect_single(crop, *, model=None):
            return [self.face] if model is not None else []

        async def sample(socket, expected_x):
            await socket.image(image)
            result = await self.receive(socket, "faces")
            self.assertNotIn("camera_shift", result)
            self.assertNotIn("camera_projection", result)
            track, = result["tracks"]
            self.assertEqual(round(track["bbox"][0] * 320), expected_x + self.face.x)

        with patch.multiple(main.settings, browser_detect_region=initial, browser_detect_follow_camera=True,
                            browser_camera_shift_enabled=True, browser_fresh_projection_enabled=True), \
                patch.multiple(main.detector, _tile_enabled=True, _tile_rows=2, _tile_cols=4,
                               _tile_every_n_frames=1, _browser_region=initial, _browser_region_detector=model), \
                patch.object(main.detector, "detect", wraps=FaceDetector.detect.__get__(main.detector)), \
                patch.object(main.detector, "_detect_single", side_effect=detect_single) as passes, \
                patch("app.camera_shift._common_translation", return_value=(1 / 320, 0.)) as motion:
            async with self.connect() as a, self.connect() as b:
                await sample(a, 80)
                await sample(b, 80)
                self.frame_ts += .2
                await sample(a, 80)
                await self.recognize(a)
                await self.recognize(a)
                self.assertEqual(motion.call_count, 1)
                self.frame_ts += .2
                await sample(a, 82)
                await sample(b, 80)
                await b.deliver({"type": "websocket.receive", "bytes": b"broken"})
                self.frame_ts += .2
                await sample(b, 80)
                self.assertEqual(motion.call_count, 3)
                self.assertEqual(passes.call_count, 60)

    async def test_invisible_target_skips_the_extra_pass_and_cannot_publish_from_the_edge(self):
        image = np.zeros((180, 320, 3), dtype=np.uint8)
        initial = (.5, .25, .25, .5)
        model = object()
        crops = []

        def detect_single(crop, *, model=None):
            if model is None:
                return []
            crops.append(crop.shape[:2])
            return [self.face]

        with patch.multiple(main.settings, browser_detect_region=initial, browser_detect_follow_camera=True), \
                patch.multiple(main.detector, _tile_enabled=True, _tile_rows=2, _tile_cols=4,
                               _tile_every_n_frames=1, _browser_region=initial, _browser_region_detector=model), \
                patch.object(main.detector, "detect", wraps=FaceDetector.detect.__get__(main.detector)), \
                patch.object(main.detector, "_detect_single", side_effect=detect_single) as passes, \
                patch("app.camera_shift._common_translation", side_effect=[(.1, 0.)] * 5 + [(-.1, 0.)] * 5) as motion:
            async with self.connect() as socket:
                for i, expected in enumerate([160, 192, 224, 240, None, None, None, 240, 224, 192, 160]):
                    self.frame_ts += .2
                    await socket.image(image)
                    result = await self.receive(socket, "faces")
                    if expected is None:
                        self.assertEqual(result["tracks"], [])
                        self.assertEqual(result["faces"], [])
                        self.assertEqual((await self.recognize(socket))["published"], 0)
                    else:
                        track, = result["tracks"]
                        self.assertEqual(round(track["bbox"][0] * 320), expected + self.face.x)
                    self.assertEqual(motion.call_count, i)
        self.publish.assert_not_awaited()
        self.assertEqual(crops, [(90, 80)] * 8)
        self.assertEqual(passes.call_count, 11 * 9 + 8)

    async def test_projection_and_shift_share_one_estimate_and_need_no_region(self):
        image = np.random.default_rng(42).integers(0, 256, (180, 320, 3), dtype=np.uint8)
        for shift, project in ((False, False), (True, False), (False, True), (True, True)):
            with self.subTest(shift=shift, project=project), \
                    patch.multiple(main.settings, browser_camera_shift_enabled=shift,
                                   browser_fresh_projection_enabled=project,
                                   browser_detect_region=None, browser_detect_follow_camera=True):
                async with self.connect() as socket:
                    await socket.image(image)
                    first = await self.receive(socket, "faces")
                    self.assertNotIn("camera_shift", first)
                    self.assertNotIn("camera_projection", first)
                    self.frame_ts += .2
                    await socket.image(np.roll(image, (4, 10), axis=(0, 1)))
                    result = await self.receive(socket, "faces")
                    self.assertEqual(result["tracks"], first["tracks"])
                    for field, enabled in (("camera_shift", shift), ("camera_projection", project)):
                        self.assertEqual(field in result, enabled)
                        if enabled:
                            self.assertEqual(result[field]["from_input_sequence"], 1)
                            self.assertAlmostEqual(result[field]["dx"], 10 / 320, delta=.001)
                            self.assertAlmostEqual(result[field]["dy"], 4 / 180, delta=.001)
                    if project and shift:
                        self.assertEqual(result["camera_projection"], result["camera_shift"])
                summary = next(call.kwargs for call in reversed(self.log.call_args_list)
                               if call.args[0] == "camera_frame_counts")
                estimate = main.settings.profile_d or shift or project
                self.assertEqual(summary["camera_motion_samples"], 2 if estimate else 0)
                self.assertEqual(summary["browser_region_passes"], 0)

    async def test_run_change_during_motion_prevents_stale_detection(self):
        def finish_run(*args):
            self.assertFalse(main._detector_lock.locked())
            with self.assertRaises(RuntimeError):
                asyncio.get_running_loop()
            main.publisher.lecture_binding.return_value = SimpleNamespace(run_id="replacement")

        with patch.object(main.settings, "browser_fresh_projection_enabled", True), \
                patch.object(main.BrowserCameraShift, "estimate", side_effect=finish_run) as estimate:
            async with self.connect() as socket:
                await socket.frame()
                self.assertEqual((await socket.next_message())["type"], "websocket.close")
        estimate.assert_called_once()
        self.detect.assert_not_called()
        self.publish.assert_not_awaited()

    async def test_follow_and_both_hints_share_estimate_and_recover_on_optical_flow_error(self):
        initial = (.25, .25, .5, .5)
        region_model = object()

        def detect_single(image, *, model=None):
            if model is region_model:
                return [self.face]
            return [self.face] if image.shape[:2] == (200, 200) else []

        with patch.multiple(main.settings, browser_detect_region=initial, browser_detect_follow_camera=True,
                            browser_camera_shift_enabled=True, browser_fresh_projection_enabled=True), \
                patch.multiple(main.detector, _tile_enabled=True, _tile_rows=2, _tile_cols=4,
                               _tile_every_n_frames=1, _browser_region=initial,
                               _browser_region_detector=region_model), \
                patch.object(main.detector, "detect", wraps=FaceDetector.detect.__get__(main.detector)), \
                patch.object(main.detector, "_detect_single", side_effect=detect_single) as passes, \
                patch("app.camera_shift._common_translation",
                      side_effect=[(.05, -.02), cv2.error(), (.05, .02), (.03, 0.)]) as flow:
            async with self.connect() as socket:
                # The failed pair hides only the extra pass. Reattach to the last
                # good sample, then issue hints again on the next adjacent pair.
                for i, position in enumerate(((.28, .29), (.33, .27), None, (.38, .29), (.41, .29))):
                    self.frame_ts += .2
                    await socket.frame(size=200)
                    result = await self.receive(socket, "faces")
                    primary, *extra = result["faces"]
                    self.assertEqual(primary, [.03, .04, .12, .12])
                    self.assertEqual(extra, [[*position, .12, .12]] if position else [])
                    if i in (1, 4):
                        dx, dy = (.05, -.02) if i == 1 else (.03, 0.)
                        self.assertEqual(result["camera_projection"], result["camera_shift"])
                        self.assertEqual(result["camera_shift"], {"from_input_sequence": i, "dx": dx, "dy": dy})
                    else:
                        self.assertNotIn("camera_shift", result)
                        self.assertNotIn("camera_projection", result)
        self.assertEqual(flow.call_count, 4)
        self.assertEqual(passes.call_count, 5 * 9 + 4)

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

    async def test_sender_windows_and_final_are_bounded_and_do_not_advance_input(self):
        async with self.connect() as socket:
            for version in (2, 3):
                await socket.frame()
                await self.receive(socket, "faces")
                await socket.deliver({"type": "websocket.receive", "text": json.dumps({
                    "type": "camera_sender_stats", "schema_version": version, "final_window": version == 3,
                    "lecture_id": 100, "run_id": 200, "stream_id": 300,
                    "capture": {"frames_sent": version - 1, "video_last_frame_age_ms": None},
                    "latency": {"result": {"samples": 1, "p95_ms": 120, "unexpected": 3},
                                "overlay": {"p50_ms": None}, "transport": {"p99_ms": 60},
                                "late_responses": 0, "fresh_renders": 0},
                    "source": {**{str(i): i for i in range(60)}, "worker": True, "received": 300,
                               "media_ms": float("inf"), "early": -1, "busy": {}, "lecture_id": 5},
                    "window": {"duration_ms": 10000, "sent": 1, "late": 0, "screens": ["private"]},
                    "stages": {"jpeg_ms": 12.5, "slot_ms": float("nan")},
                    "lifecycle": {"focused": False, "hidden_ms": 750, "name": "private"},
                })})
        reports = [call.kwargs for call in self.log.call_args_list if call.args[0] == "camera_sender_stats"]
        self.assertEqual([r["server"]["binary_messages_received"] for r in reports], [1, 2])
        self.assertEqual([r["browser"]["final_window"] for r in reports], [False, True])
        for r in reports:
            self.assertEqual(r["run_id"], "test-run")
            browser = r["browser"]
            self.assertNotIn("lecture_id", browser)
            self.assertEqual(browser["source"], {"received": 300, "worker": True})
            self.assertEqual(browser["window"], {"duration_ms": 10000, "sent": 1, "late": 0})
            self.assertEqual(browser["stages"], {"jpeg_ms": 12.5})
            self.assertEqual(browser["lifecycle"], {"focused": False, "hidden_ms": 750})
            self.assertEqual(browser["latency"]["result"], {"samples": 1, "p95_ms": 120})
            self.assertEqual(browser["latency"]["overlay"], {"p50_ms": None})
            self.assertEqual(browser["latency"]["transport"], {"p99_ms": 60})
            json.dumps(browser, allow_nan=False)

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

    async def test_crop_decisions_map_decoded_frames_to_inputs_and_count_manual_reuse(self):
        with patch.object(main.settings, "browser_crop_diagnostics", True, create=True):
            async with self.connect() as socket:
                self.detect.return_value = []
                await socket.frame()
                await self.receive(socket, "faces")
                await socket.deliver({"type": "websocket.receive", "bytes": b"broken"})
                self.detect.return_value = [self.face]
                await socket.frame()
                await self.receive(socket, "faces")
                self.assertEqual((await self.recognize(socket))["published"], 1)
                self.assertEqual((await self.recognize(socket))["published"], 1)
                with patch.object(IoUTracker, "can_publish", return_value=False):
                    await socket.frame()
                    await self.receive(socket, "faces")
                    await self.recognize(socket)
                with patch.object(IoUTracker, "can_publish", return_value=True):
                    with patch.object(main.detector, "crop_faces", return_value=[]):
                        await self.recognize(socket)
                    queue, = main._crop_queues[("9", "test-run")]
                    queue.max_bytes = 1
                    await self.recognize(socket)
        rows = [c.kwargs for c in self.log.call_args_list if c.args == ("crop_frame", "9")]
        self.assertEqual([(r["frame_sequence"], r["input_sequence"]) for r in rows if r["fresh_frame"]],
                         [(1, 1), (2, 3), (3, 4)])
        self.assertEqual([r["reason"] for r in rows], [
            "no_tracks", "auto_disabled", "submitted", "already_counted", "auto_disabled",
            "tracker_blocked", "empty_crop", "queue_limit",
        ])
        self.assertEqual(sum(r["crop_submitted"] for r in rows), 1)
        self.assertEqual(sum(r.get("crop_already_counted", 0) for r in rows), 1)
        self.assertTrue(all(r["run_id"] == "test-run" and r["stream_id"] for r in rows))
        self.assertFalse(any("request_id" in r or "image" in r or "bbox" in r for r in rows))
        self.assertEqual(self.publish.await_count, 1)
        meta, = self.published_metadata()
        self.assertEqual((meta["stream_id"], meta["frame_sequence"]), (rows[2]["stream_id"], 2))

    async def test_crop_counters_survive_the_final_window_without_detailed_logging(self):
        with patch.object(main.settings, "browser_crop_diagnostics", False, create=True):
            async with self.connect() as socket:
                self.detect.return_value = []
                await socket.frame()
                await self.receive(socket, "faces")
        self.assertFalse(any(c.args[0] == "crop_frame" for c in self.log.call_args_list))
        window, = [c.kwargs for c in self.log.call_args_list if c.args[0] == "camera_frame_counts"]
        self.assertTrue(window["final_window"])
        self.assertEqual(window["crop_no_tracks"], 1)

    async def test_input_sequence_counts_broken_jpeg_between_valid_frames_and_resets(self):
        async with self.connect() as socket:
            await socket.frame()
            self.assertEqual((await self.receive(socket, "faces"))["input_sequence"], 1)
            await socket.deliver({"type": "websocket.receive", "bytes": b"broken"})
            await socket.frame()
            third = await self.receive(socket, "faces")
            self.assertEqual(third["input_sequence"], 3)
            self.assertEqual(third["tracks"][0]["id"], 2 if main.settings.profile_d else 1)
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
                async def keep_tracking_until(timestamp):
                    # Exercise feedback on a continuous track throughout the retry delay.
                    while self.frame_ts + .5 < timestamp:
                        self.frame_ts += .5
                        await socket.frame()
                        faces = await self.receive(socket, "faces")
                        self.assertEqual(faces["tracks"][0]["id"], 1)

                try:
                    for timestamp in (100.0, 100.5, 101.0):
                        self.frame_ts = timestamp
                        await socket.frame()
                        await self.receive(socket, "faces")
                        self.assertEqual((await self.recognize(socket))["published"], 1)
                    await asyncio.wait_for(reached.wait(), 2)
                    await keep_tracking_until(104.9)
                    self.frame_ts = 104.9
                    await socket.frame()
                    self.assertEqual((await self.receive(socket, "faces"))["input_sequence"], 11)
                    self.assertEqual((await self.recognize(socket))["published"], 0)
                finally:
                    release.set()
                await asyncio.wait_for(responded.wait(), 2)
                self.frame_ts = 105.0
                await socket.frame()
                self.assertEqual((await self.receive(socket, "faces"))["input_sequence"], 12)
                self.assertEqual((await self.recognize(socket))["published"], 1)
                await keep_tracking_until(109.0)
                self.frame_ts = 109.0
                await socket.frame()
                await self.receive(socket, "faces")
                self.assertEqual((await self.recognize(socket))["published"], 0)
        self.assertEqual([item["frame_sequence"] for item in self.published_metadata()], [1, 2, 3, 12])
        self.assertEqual([item["track_id"] for item in self.published_metadata()], [1, 1, 1, 1])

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
        bound = SimpleNamespace(run_id="test-run", admitted=True, admission_closed=asyncio.Event())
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
        with self.assertRaises(main.HTTPException) as unknown:
            await main._end_lecture("9", request)
        self.assertEqual(unknown.exception.status_code, 409)


    async def test_v1_drain_closes_both_idle_sockets_and_records_final_windows(self):
        binding = main.LectureBinding("9", "test-run", "crops", "route", SimpleNamespace(), drain_version=1)
        main.publisher.lecture_binding.return_value = binding
        seal = self.enterContext(patch.object(main.publisher, "seal_run", new_callable=AsyncMock))
        self.enterContext(patch.object(main, "_request_drain", new_callable=AsyncMock))
        self.enterContext(patch.object(main, "_wait_for_recognizer_drain", new_callable=AsyncMock))
        self.enterContext(patch.object(main, "_confirm_archive_closed", new_callable=AsyncMock))
        self.enterContext(patch.object(main.publisher, "end_lecture", new_callable=AsyncMock, return_value=True))
        self.enterContext(patch.object(main, "control_lecture_archive", new_callable=AsyncMock, return_value=None))

        async def await_sockets(run):
            self.assertEqual(len(run.stream_closures), 2)
            await asyncio.gather(*(closed.wait() for closed in run.stream_closures))
            windows = [call for call in self.log.call_args_list if call.args[0] == "camera_frame_counts"
                       and call.kwargs.get("final_window")]
            self.assertEqual(len(windows), 2)
            self.assertEqual(len({call.kwargs["stream_id"] for call in windows}), 2)

        seal.side_effect = await_sockets
        async with self.connect() as first, self.connect() as second:
            await asyncio.wait_for(main._end_lecture("9", main.LectureEndRequest(run_id="test-run")), 2)
            self.assertEqual((await first.next_message())["type"], "websocket.close")
            self.assertEqual((await second.next_message())["type"], "websocket.close")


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

    async def test_discard_identifies_displaced_work_expiry_and_shutdown_once(self):
        log = self.enterContext(patch("app.crop_queue.event"))
        active = self.submit(1, 1)
        await self.started.wait()
        metadata = {"stream_id": "stream-1", "image_b64": "must-not-appear", "token": "private"}
        first = self.queue.submit(self.pixels, metadata, track_id=2, sequence=12)
        old_id = self.queue.pending[2].metadata["request_id"]
        replaced = self.queue.submit(self.pixels, metadata, track_id=2, sequence=17)
        next_id = self.queue.pending[2].metadata["request_id"]
        self.assertEqual(await first, "replaced")
        self.queue.pending[2].created -= 2
        closed = self.queue.submit(self.pixels, metadata, track_id=3, sequence=18)
        last_id = self.queue.pending[3].metadata["request_id"]
        self.assertEqual(await replaced, "expired")
        self.queue.stop_accepting()
        self.queue.stop_accepting()
        self.assertEqual(await closed, "closed")
        self.release.set()
        self.assertEqual(await active, "confirmed")
        await self.queue.close()
        discards = [c for c in log.call_args_list if c.args[0] == "crop_discarded"]
        self.assertEqual(len(discards), 3)
        for call, (seq, track, rid, outcome) in zip(discards, (
            (12, 2, old_id, "replaced"), (17, 2, next_id, "expired"), (18, 3, last_id, "cancelled_before_send"),
        )):
            self.assertEqual(call.args, ("crop_discarded", "9"))
            self.assertEqual(call.kwargs, dict(run_id="r1", request_id=rid, stream_id="stream-1",
                                               frame_sequence=seq, track_id=track, outcome=outcome))
        self.assertNotIn("must-not-appear", str(log.call_args_list))
        self.assertEqual(self.publisher.publish_face_jpeg.await_count, 1)

    async def test_pre_send_failures_have_a_terminal_reason_without_a_publish_attempt(self):
        log = self.enterContext(patch("app.crop_queue.event"))
        for seq, outcome in enumerate(("encode_failed", "encoded_bytes_limit", "skipped_by_tracker"), start=1):
            def encode(pixels):
                if outcome == "encode_failed":
                    raise ValueError("private data")
                if outcome == "encoded_bytes_limit":
                    self.queue.max_bytes = 12
                    return b"x" * 13
                return b"jpeg"
            self.queue.encode = encode
            with patch.object(self.tracker, "begin_attempt", return_value=False):
                result = await self.submit(1, seq)
            self.assertEqual(result, ("publish_failed", "limit", "skipped_by_tracker")[seq - 1])
            self.assertEqual(log.call_count, seq)
            self.assertEqual(log.call_args.args, ("crop_discarded", "9"))
            self.assertEqual(log.call_args.kwargs["frame_sequence"], seq)
            self.assertEqual(log.call_args.kwargs["outcome"], outcome)
        self.publisher.publish_face_jpeg.assert_not_awaited()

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

    async def test_local_timeout_then_real_publisher_ack_has_no_discard_and_no_second_send(self):
        from app.rabbitmq import FacePublisher, LectureBinding
        from pamqp.commands import Basic

        async def late_ack(*args, **kwargs):
            self.started.set()
            await self.release.wait()
            return Basic.Ack()

        publisher = FacePublisher("amqp://unused", "faces")
        binding = LectureBinding("9", "r1", "test", "routing", Mock())
        publisher._bindings["9"] = binding
        publisher._exchange = Mock(publish=AsyncMock(side_effect=late_ack))
        self.queue.publisher = publisher
        self.queue.publish_timeout = .1
        with patch("app.crop_queue.event") as log, patch("app.rabbitmq.event", log):
            first = self.submit(1, 10)
            await asyncio.wait_for(self.started.wait(), 1)
            self.assertEqual(await first, "publish_timeout")
            self.assertIs(self.submit(1, 10, manual=True), first)
            self.release.set()
            await asyncio.gather(*binding.inflight)
        self.assertEqual([c.args[0] for c in log.call_args_list],
                         ["crop_publish_started", "crop_publish_finished", "crop_published"])
        self.assertEqual(log.call_args_list[1].kwargs["outcome"], "confirm_timeout_unknown")
        self.assertEqual(len({c.kwargs["request_id"] for c in log.call_args_list}), 1)
        publisher._exchange.publish.assert_awaited_once()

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

    def test_profile_c_default_and_explicit_tile_cadence_on_odd_and_even_frames(self):
        image = np.zeros((1080, 1920, 3), dtype=np.uint8)
        for override, expected in ((None, [9, 9, 9, 9]), ("1", [9, 9, 9, 9]), ("2", [1, 9, 1, 9])):
            env = {} if override is None else {"TILE_DETECT_EVERY_N_FRAMES": override}
            with self.subTest(override=override), patch.dict(os.environ, env, clear=True):
                settings = runpy.run_path(config.__file__)["settings"]
                self.assertTrue(settings.tile_detect_enabled)
                self.assertEqual((settings.tile_detect_cols, settings.tile_detect_rows), (4, 2))
                self.assertFalse(settings.far_detect_regions or settings.browser_detect_region
                                 or settings.browser_detect_center_region or settings.browser_detect_follow_camera
                                 or settings.browser_fresh_projection_enabled or settings.browser_camera_shift_enabled)
                with patch.multiple(main.detector, _tile_enabled=True, _tile_cols=4, _tile_rows=2,
                                    _tile_every_n_frames=settings.tile_detect_every_n_frames, _frame_counter=0,
                                    _far_regions=(), _browser_region=None), \
                        patch.object(main.detector, "_detect_single", return_value=[]) as detect:
                    for number, passes in enumerate(expected, start=1):
                        detect.reset_mock()
                        metrics = {}
                        main._detect_browser_faces(image, [], 0, metrics, frame_number=number)
                        self.assertEqual((detect.call_count, metrics["model_passes"]), (passes, passes))
                        self.assertEqual(metrics["tile_frames"], int(passes == 9))
                        # The non-browser source advances its own counter in the same detector.
                        detect.reset_mock()
                        main._detect_faces(image)
                        self.assertEqual(detect.call_count, passes)

    def test_4x2_every_second_frame_needs_at_most_six_mediapipe_calls_on_average(self):
        image = np.zeros((1080, 1920, 3), dtype=np.uint8)
        recent = [Track(i, FaceBox(i * 100, 100, 40, 30), 100, 100) for i in (1, 2)]
        with patch.multiple(main.detector, _tile_enabled=True, _tile_cols=4, _tile_rows=2,
                            _tile_every_n_frames=2, _frame_counter=0, _far_regions=()), \
                patch.object(main.detector, "_detect_single", return_value=[]) as detect:
            cursor = 0
            calls_per_frame = []
            for _ in range(4):
                before = detect.call_count
                _, cursor = main._detect_browser_faces(image, recent, cursor)
                calls_per_frame.append(detect.call_count - before)
        self.assertEqual(calls_per_frame, [3, 9, 3, 9])
        self.assertEqual(sum(calls_per_frame) / len(calls_per_frame), 6)

    def test_alternating_grid_with_two_far_regions_and_up_to_two_local_checks(self):
        image = np.zeros((1080, 1920, 3), dtype=np.uint8)
        recent = [Track(i, FaceBox(i * 100, 100, 40, 30), 100, 100) for i in (1, 2, 3)]
        regions = ((0, .08, .55, .4), (.45, .08, .55, .4))
        with patch.multiple(main.detector, _tile_enabled=True, _tile_cols=4, _tile_rows=2,
                            _tile_every_n_frames=2, _frame_counter=0, _far_regions=regions), \
                patch.object(main.detector, "_detect_single", return_value=[]) as detect:
            for count in range(4):
                for number in (1, 2):
                    with self.subTest(count=count, number=number):
                        stats = {}
                        detect.reset_mock()
                        main._detect_browser_faces(image, recent[:count], 0, stats, frame_number=number)
                        extra = min(2, count) if number == 1 else 0
                        expected = 3 + extra if number == 1 else 9
                        self.assertEqual(stats["roi_attempts"], extra)
                        self.assertEqual(stats["far_region_passes"], 2 if number == 1 else 0)
                        self.assertEqual((stats["model_passes"], detect.call_count), (expected, expected))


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
    def detect_region_faces(self, primary, candidates, *, center_region=None):
        region = (524 / 1920, 509 / 1080, 360 / 1920, 360 / 1080)
        image = np.zeros((1080, 1920, 3), dtype=np.uint8)
        detector = main.detector
        region_model = object()
        stats = {"model_passes": 9, "duplicates_merged": 0, "browser_region_center_rejected": 0}
        with patch.multiple(detector, _browser_region=region, _browser_center_region=center_region,
                            _browser_region_detector=region_model, last_detection_stats=stats), \
                patch.object(detector, "_detect_single",
                             return_value=[face.translated(-524, -509) for face in candidates]) as detect:
            faces = detector.detect_browser_region(image, primary)
        self.assertEqual(detect.call_args.args[0].shape, (360, 360, 3))
        self.assertIs(detect.call_args.kwargs["model"], region_model)
        self.assertEqual(stats["model_passes"], 10)
        return faces, stats

    def test_validate_one_optional_normalized_region(self):
        from app.config import parse_browser_detect_region

        self.assertIsNone(parse_browser_detect_region("[]"))
        self.assertEqual(parse_browser_detect_region("[0.25, 0.125, 0.5, 0.75]"), (.25, .125, .5, .75))
        for raw in ("invalid", "null", "{}", "[[0,0,1,1]]", "[0,0,0,1]", "[0.5,0,1,1]",
                    "[0,-0.5,1,1]", "[true,0,1,1]", "[0,0,NaN,1]"):
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                parse_browser_detect_region(raw)
        env_name = "BROWSER_DETECT_CENTER_REGION"
        self.assertIsNone(parse_browser_detect_region("[]", env_name=env_name))
        self.assertEqual(parse_browser_detect_region("[0,0,1,0.7]", env_name=env_name), (0., 0., 1., .7))
        with self.assertRaisesRegex(ValueError, env_name):
            parse_browser_detect_region("[0,0,1,2]", env_name=env_name)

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
        self.assertEqual(measured["browser_region_rejected_small"], 1)
        self.assertEqual(measured["browser_region_faces"], 1)

    def test_identical_region_boxes_merge_before_cross_model_matching(self):
        primary = PRIMARY.translated(450, 450)
        faces, measured = self.detect_region_faces([primary], [primary, primary])
        self.assertEqual(faces, [primary])
        self.assertIs(faces[0], primary)
        self.assertEqual(measured["browser_region_internal_duplicates"], 1)
        self.assertEqual(measured["browser_region_duplicates"], 1)
        self.assertEqual(measured["duplicates_merged"], 2)

    def test_region_accounting_partitions_all_candidates_once(self):
        primary = PRIMARY.translated(450, 450)
        too_small = FaceBox(600, 650, 19, 30)
        below = FaceBox(670, 780, 40, 40)
        accepted = FaceBox(760, 600, 40, 40)
        candidates = [primary, too_small, below, primary, accepted]
        faces, measured = self.detect_region_faces([primary], candidates, center_region=(0., 0., 1., 750 / 1080))
        self.assertEqual(faces, [primary, accepted])
        self.assertEqual(measured["browser_region_candidates"], 5)
        for reason in ("rejected_small", "internal_duplicates", "duplicates", "center_rejected", "faces"):
            self.assertEqual(measured["browser_region_" + reason], 1, reason)
        self.assertEqual(measured["duplicates_merged"], 2)

    def test_merge_confirmed_region_duplicates_but_preserve_adjacent_faces(self):
        detector = main.detector
        neighbor = PRIMARY.translated(12, 0)
        self.assertGreater(detector._iou(neighbor, PRIMARY), detector._tile_nms_iou)
        region_model = object()
        image = np.zeros((200, 200, 3), dtype=np.uint8)
        for primary, candidate in ((NESTED_DUPLICATE, PRIMARY), (PRIMARY, NESTED_DUPLICATE)):
            for copies in (1, 2):
                with self.subTest(primary_size=primary.w, copies=copies):
                    def detect_single(image, *, model=None):
                        if model is region_model:
                            return [f.translated(-50, -40) for f in [candidate] * copies + [neighbor]]
                        return [primary, neighbor] if image.shape[:2] == (200, 200) else []

                    with patch.multiple(detector, _tile_enabled=True, _tile_rows=2, _tile_cols=4,
                                        _tile_every_n_frames=1, _browser_region=(.25, .2, .5, .5),
                                        _browser_region_detector=region_model), \
                            patch.object(detector, "_detect_single", side_effect=detect_single):
                        measured = {}
                        faces, _ = main._detect_browser_faces(image, [], 0, measured)
                    self.assertEqual(faces, [primary, neighbor])
                    self.assertIs(faces[0], primary)
                    self.assertEqual(len({t.track_id for t in IoUTracker().update(faces)}), 2)
                    self.assertEqual(measured["duplicates_merged"], copies + 1)
                    self.assertEqual(measured["browser_region_internal_duplicates"], copies - 1)
                    self.assertEqual(measured["browser_region_duplicates"], 2)
                    self.assertEqual(measured["browser_region_faces"], 0)

    def test_nested_box_with_different_landmarks_survives(self):
        large = FaceBox(80, 80, 90, 90, NEIGHBOR.landmarks).translated(450, 450)
        small = PRIMARY.translated(450, 450)
        for primary, candidate in ((large, small), (small, large)):
            with self.subTest(primary_size=primary.w):
                faces, measured = self.detect_region_faces([primary], [candidate])
                self.assertEqual(faces, [primary, candidate])
                self.assertEqual(measured["duplicates_merged"], 0)

    def test_actual_frame_30_duplicate_keeps_primary_despite_landmark_disagreement(self):
        # Full-frame boxes and landmarks from the labeled input_sequence=30.
        primary = FaceBox(566, 609, 36, 36, (
            (580.203695833683, 619.6214909255505),
            (592.0423934459686, 621.6089771091938),
            (579.080603659153, 629.4520364105701),
        ))
        region = FaceBox(560, 603, 49, 49, (
            (573.5014494657516, 617.3036839962006),
            (592.6475133895874, 617.0896329879761),
            (581.1483790874481, 628.4972717761993),
        ))
        self.assertIsNot(main.detector._same_landmarks(primary, region), True)
        faces, measured = self.detect_region_faces([primary], [region])
        self.assertEqual(faces, [primary])
        self.assertIs(faces[0], primary)
        self.assertEqual(measured["browser_region_duplicates"], 1)
        self.assertEqual(measured["duplicates_merged"], 1)
        self.assertEqual(measured["browser_region_faces"], 0)

    def test_mutual_region_match_keeps_a_distinct_overlapping_neighbor(self):
        primary = PRIMARY.translated(450, 450)
        neighbor = primary.translated(12, 0)
        self.assertGreater(main.detector._iou(neighbor, primary), main.detector._tile_nms_iou)
        faces, measured = self.detect_region_faces([primary], [primary.translated(1, 0), neighbor])
        self.assertEqual(faces, [primary, neighbor])
        self.assertEqual(measured["browser_region_duplicates"], 1)
        self.assertEqual(measured["browser_region_faces"], 1)

    def test_ambiguous_region_matches_keep_candidates_in_both_directions(self):
        center = FaceBox(600, 600, 40, 40, ((611, 611), (621, 611), (616, 617)))
        left, right = center.translated(-5, 0), center.translated(5, 0)
        for primary, region in (([left, right], [center]), ([center], [left, right])):
            with self.subTest(primary_count=len(primary)):
                faces, measured = self.detect_region_faces(primary, region)
                self.assertEqual(faces, primary + region)
                self.assertEqual(measured["browser_region_duplicates"], 0)

    def test_same_source_rules_preserve_primary_and_deduplicate_region_boxes(self):
        primary = PRIMARY.translated(450, 450)
        region = primary.translated(100, 100)
        faces, measured = self.detect_region_faces([primary, primary], [region, region])
        self.assertEqual(faces, [primary, primary, region])
        self.assertEqual(measured["browser_region_duplicates"], 0)
        self.assertEqual(measured["duplicates_merged"], 1)

    def test_center_filter_leaves_crop_and_primary_boxes_intact(self):
        primary = FaceBox(800, 780, 40, 40)
        at_boundary = FaceBox(650, 725, 50, 50)
        below = FaceBox(730, 726, 50, 50)
        faces, measured = self.detect_region_faces([primary], [at_boundary, below],
                                                   center_region=(0., 0., 1., 750 / 1080))
        self.assertEqual(faces, [primary, at_boundary])
        self.assertEqual(measured["browser_region_candidates"], 2)
        self.assertEqual(measured["browser_region_center_rejected"], 1)
        self.assertEqual(measured["browser_region_faces"], 1)
        faces, measured = self.detect_region_faces([primary], [at_boundary, below])
        self.assertEqual(faces, [primary, at_boundary, below])
        self.assertEqual(measured["browser_region_center_rejected"], 0)
