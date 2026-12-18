import asyncio
import json
import unittest
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
from aiormq.exceptions import ChannelNotFoundEntity, PublishError
from pamqp.commands import Basic

from app.rabbitmq import CropPublishError, FacePublisher
from app.recovery import RecoveryError, inspect_running


class RestartRecoveryTests(unittest.IsolatedAsyncioTestCase):
    run_id = "a670a888-2667-41fe-81eb-4f0fcbd63b1d"
    other = "7c8b7173-447c-4102-889b-96940574f684"

    def setUp(self):
        self.state = {"lecture_id": 12, "run_id": self.run_id, "state": "running",
                      "drain_version": 1, "cleanup_pending": False}
        self.backend = AsyncMock(return_value=self.state)
        self.publisher = FacePublisher("amqp://unused", "faces", lecture_queue_template="in.{lecture_id}",
                                       lecture_routing_key_template="send.{lecture_id}")
        self.queue_name = f"in.12.{self.run_id}"
        self.probe = MagicMock(declare_queue=AsyncMock())
        self.probe.declare_queue.return_value.declaration_result.consumer_count = 1
        self.publisher._conn = MagicMock()
        self.publisher._conn.channel.return_value.__aenter__.return_value = self.probe
        self.publisher._channel = MagicMock(get_queue=AsyncMock())
        self.publisher._exchange = MagicMock(publish=AsyncMock(return_value=Basic.Ack()))
        self.recognizer = {"lecture_id": 12, "running": True, "in_queue": self.queue_name,
                           "out_queue": "out.12", "last_error": None}
        self.status = {"ok": True, "lectures": [self.recognizer]}
        self.archive = {"lecture_id": "12", "run_id": self.run_id, "session_id": "archive", "state": "active"}

    async def inspect(self, *, run=None, socket=None):
        def status(request):
            self.assertEqual((request.method, request.url.path), ("GET", "/api/lecture/status"))
            return httpx.Response(200, json=self.status)

        async with httpx.AsyncClient(transport=httpx.MockTransport(status)) as client:
            return await inspect_running(
                self.publisher, "12", run or self.run_id, client=client,
                status_url="http://recognizer/api/lecture/status", archive_socket=socket,
                backend_state=self.backend,
            )

    def assert_no_activation(self):
        self.assertEqual(self.publisher.active_lectures(), [])
        self.publisher._exchange.publish.assert_not_awaited()
        self.publisher._channel.declare_queue.assert_not_called()
        self.publisher._channel.queue_delete.assert_not_called()
        for call in self.probe.declare_queue.await_args_list:
            self.assertEqual(call.kwargs, {"passive": True, "robust": False})

    async def test_inspect_is_read_only_until_explicit_admission(self):
        with patch("app.recovery.control", AsyncMock(return_value=self.archive)) as archive:
            candidate, session = await self.inspect(socket="collector.sock")
        self.assert_no_activation()
        archive.assert_awaited_once_with("collector.sock", "resume", "12", run_id=self.run_id)
        self.assertEqual(session, self.archive)
        self.assertFalse(candidate.admitted)
        self.assertEqual(candidate.drain_version, 1)
        self.probe.declare_queue.assert_awaited_once_with(self.queue_name, passive=True, robust=False)
        self.publisher._channel.get_queue.assert_awaited_once_with(self.queue_name, ensure=False)
        self.publisher.admit_recovered(candidate)
        self.assertIs(self.publisher.lecture_binding("12"), candidate)
        await self.publisher.publish_face_jpeg("12", b"jpeg", {}, run_id=self.run_id)
        publish = self.publisher._exchange.publish
        self.assertEqual(publish.await_args.kwargs["routing_key"], f"send.12.{self.run_id}")
        await self.publisher.seal_run(candidate)
        self.publisher._channel.get_queue.return_value.unbind.assert_awaited_once_with(
            self.publisher._exchange, routing_key=f"send.12.{self.run_id}",
        )

    async def test_missing_queue_and_absent_consumer_cannot_be_restored(self):
        self.probe.declare_queue.side_effect = ChannelNotFoundEntity("missing")
        with self.assertRaisesRegex(RecoveryError, "queue_missing"):
            await self.inspect()
        self.probe.declare_queue.side_effect = None
        self.probe.declare_queue.return_value.declaration_result.consumer_count = 0
        with self.assertRaisesRegex(RecoveryError, "consumer_missing"):
            await self.inspect()
        self.publisher._channel.get_queue.assert_not_awaited()
        self.assert_no_activation()

    async def test_wrong_or_ambiguous_consumer_is_rejected(self):
        for status in (
            {"ok": False, "lectures": [self.recognizer]},
            {"ok": True, "lectures": []},
            {"ok": True, "lectures": [self.recognizer, self.recognizer]},
            {"ok": True, "lectures": [{**self.recognizer, "running": False}]},
            {"ok": True, "lectures": [{**self.recognizer, "out_queue": ""}]},
            {"ok": True, "lectures": [{**self.recognizer, "in_queue": f"in.12.{self.other}"}]},
            {"ok": True, "lectures": [{**self.recognizer, "run_id": self.other}]},
        ):
            with self.subTest(status=status):
                self.status = status
                with self.assertRaisesRegex(RecoveryError, "recognizer_unavailable"):
                    await self.inspect()
                self.assert_no_activation()

    async def test_archive_failure_and_cancellation_leave_no_registered_binding(self):
        with patch("app.recovery.control", AsyncMock(side_effect=OSError)):
            with self.assertRaisesRegex(RecoveryError, "archive_unavailable"):
                await self.inspect(socket="collector.sock")
        with patch("app.recovery.control", AsyncMock(side_effect=asyncio.CancelledError)):
            with self.assertRaises(asyncio.CancelledError):
                await self.inspect(socket="collector.sock")
        self.assert_no_activation()

    async def test_conflicting_or_stopping_run_cannot_reopen_after_inspection(self):
        for changed in ({"state": "stopping"}, {"run_id": self.other}, {"cleanup_pending": True}):
            with self.subTest(changed=changed):
                self.backend.side_effect = [self.state, {**self.state, **changed}]
                with self.assertRaisesRegex(RecoveryError, "run_changed"):
                    await self.inspect()
                self.assert_no_activation()

    async def test_stale_tab_cannot_probe_another_run(self):
        for run in ("bad-id", self.other):
            with self.subTest(run=run):
                with self.assertRaisesRegex(RecoveryError, "run_changed"):
                    await self.inspect(run=run)
        self.probe.declare_queue.assert_not_awaited()
        self.assert_no_activation()

    async def test_late_candidate_never_replaces_a_new_local_binding(self):
        candidate, _ = await self.inspect()
        other = await self.publisher.recover_ending("12", self.other)
        with self.assertRaisesRegex(ValueError, "lecture_run_changed"):
            self.publisher.admit_recovered(candidate)
        self.assertFalse(candidate.admitted)
        self.assertIs(self.publisher.lecture_binding("12"), other)
        self.assertTrue(self.publisher.is_lecture_ending("12"))

    async def lecture_client(self, *, profile_d=True):
        from app import main

        def upstream(request):
            self.assertEqual(request.method, "GET")
            responses = {
                "/api/auth/me": {"role": "teacher", "isu": "owner"},
                "/api/lectures/12": {"teacher_id": "owner"},
                "/api/service/lecture/12/run-state": self.state,
                "/api/service/lecture/12/drain/active": {"drain_version": 1, "run_id": self.run_id},
                "/api/lecture/status": self.status,
            }
            return httpx.Response(200, json=responses[request.url.path])

        services = await self.enterAsyncContext(httpx.AsyncClient(transport=httpx.MockTransport(upstream)))
        self.enterContext(patch.object(main.app.state, "http_client", services, create=True))
        self.enterContext(patch.object(main, "publisher", self.publisher))
        self.enterContext(patch.multiple(main.settings, profile_d=profile_d, lecture_logging_socket="log.sock",
                                         lecture_backend_url="http://backend",
                                         connect_service_url="http://recognizer/api/lecture/start"))
        self.collector = self.enterContext(patch("app.lecture_logging._exchange",
                                                 AsyncMock(return_value={"ok": True, **self.archive})))
        return await self.enterAsyncContext(httpx.AsyncClient(
            transport=httpx.ASGITransport(app=main.app), base_url="http://tracking/api/lectures/12/",
            headers={"Authorization": "Bearer owner"},
        ))

    async def test_browser_only_start_skips_disabled_server_camera(self):
        from app import main

        self.enterContext(patch.object(main, "publisher", self.publisher))
        self.enterContext(patch.object(main.settings, "profile_d", True))
        self.enterContext(patch.object(main.camera, "enabled", return_value=False))
        self.enterContext(patch.object(main, "_backend_drain_state", AsyncMock(return_value={"run_id": None})))
        self.enterContext(patch.object(main, "_start_recognizer", AsyncMock()))
        self.enterContext(patch.object(main, "control_lecture_archive", AsyncMock(return_value=None)))
        self.publisher._channel.declare_queue = AsyncMock(return_value=MagicMock(bind=AsyncMock()))
        with patch.object(main, "_wait_for_camera_frame", AsyncMock()) as probe:
            result = await main._start_lecture("12", 12, main.LectureStartRequest())
        probe.assert_not_awaited()
        self.assertTrue(result["ok"])
        self.assertFalse(result["probe_sent"])
        self.assertIsNone(result["warning"])

    async def test_get_advertises_and_only_explicit_post_resumes_the_same_run(self):
        client = await self.lecture_client()
        status = await client.get("run-state")
        self.assertEqual(status.status_code, 200)
        self.assertTrue(status.json()["can_resume"])
        self.assertEqual(status.json()["run_id"], self.run_id)
        self.assert_no_activation()

        for request in ({}, {"expected_run_id": None}, {"expected_run_id": self.other}):
            with self.subTest(request=request):
                self.assertEqual((await client.post("start", json=request)).status_code, 409)
                self.assert_no_activation()

        response = await client.post("start", json={"expected_run_id": self.run_id})
        self.assertEqual(response.status_code, 200)
        result = response.json()
        self.assertTrue(result["resumed"])
        self.assertEqual(result["run_id"], self.run_id)
        self.assertEqual(result["queue"], self.queue_name)
        self.assertEqual(result["archive_session_id"], self.archive["session_id"])
        self.assertFalse(result["probe_sent"])
        binding = self.publisher.lecture_binding("12")
        self.assertTrue(binding.admitted)
        self.assertEqual(binding.run_id, self.run_id)
        self.publisher._channel.declare_queue.assert_not_called()
        self.publisher._exchange.publish.assert_not_awaited()
        self.assertEqual([call.args[1]["action"] for call in self.collector.await_args_list],
                         ["inspect", "inspect"])

    async def test_post_rechecks_state_after_get_and_cannot_resume_stopping_lecture(self):
        client = await self.lecture_client()
        self.assertTrue((await client.get("run-state")).json()["can_resume"])
        self.state["state"] = "stopping"
        response = await client.post("start", json={"expected_run_id": self.run_id})
        self.assertEqual(response.status_code, 409)
        self.assert_no_activation()

    async def test_return_after_socket_cancellation_blocks_senders_and_preserves_drain(self):
        client = await self.lecture_client()
        resume = {"expected_run_id": self.run_id}
        self.assertTrue((await client.post("start", json=resume)).json()["resumed"])
        binding = self.publisher.lecture_binding("12")
        self.assertTrue((await client.post("start", json=resume)).json()["resumed"])
        self.assertIs(self.publisher.lecture_binding("12"), binding)
        self.publisher._channel.declare_queue.assert_not_called()
        started, returned = asyncio.Event(), asyncio.Event()

        async def no_route(*args, **kwargs):
            self.assertTrue(kwargs["mandatory"])
            started.set()
            await returned.wait()
            message = MagicMock(delivery=Basic.Return(reply_text="NO_ROUTE", routing_key=binding.routing_key))
            raise PublishError(message, Basic.Return())

        publish = self.publisher._exchange.publish
        publish.side_effect = no_route
        sender = asyncio.create_task(self.publisher.publish_face_jpeg("12", b"crop", {}, run_id=self.run_id))
        await asyncio.wait_for(started.wait(), 2)
        sender.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await sender
        self.assertTrue(binding.admitted)
        returned.set()
        await asyncio.wait_for(binding.admission_closed.wait(), 2)
        self.assertFalse(binding.admitted)
        self.assertFalse(self.publisher.is_lecture_ending("12"))
        self.assertEqual(binding.publish_counts["unroutable"], 1)
        self.assertEqual(binding.publish_counts["confirmed"], 0)
        with self.assertRaises(CropPublishError) as refused:
            await self.publisher.publish_face_jpeg("12", b"late", {}, run_id=self.run_id)
        self.assertEqual(refused.exception.outcome, "delivery_failed")
        publish.assert_awaited_once()
        state = (await client.get("run-state")).json()
        self.assertFalse(state["can_resume"])
        self.assertEqual(state["resume_block_reason"], "delivery_failed")
        health = (await client.get("stream-health")).json()
        self.assertEqual(health["delivery_error"], "unroutable")
        self.assertEqual(health["run_id"], self.run_id)
        self.assertEqual(health["streams"], [])
        self.assertEqual((await client.post("start", json=resume)).status_code, 503)
        self.assertEqual((await client.post("start", json={"expected_run_id": self.other})).status_code, 409)
        self.publisher.begin_end_lecture("12", self.run_id)
        await self.publisher.seal_run(binding)
        binding.queue.unbind.assert_awaited_once()

    async def test_nack_is_not_evidence_of_a_missing_route(self):
        candidate, _ = await self.inspect()
        self.publisher.admit_recovered(candidate)
        self.publisher._exchange.publish.return_value = Basic.Nack()
        with self.assertRaises(CropPublishError) as failed:
            await self.publisher.publish_face_jpeg("12", b"jpeg", {}, run_id=self.run_id)
        self.assertEqual(failed.exception.outcome, "nack")
        self.assertIsNone(candidate.delivery_error)
        self.assertTrue(candidate.admitted)
        self.assertFalse(candidate.admission_closed.is_set())

    async def test_unroutable_notifies_idle_and_new_sockets_without_reopening_run(self):
        from app import main

        client = await self.lecture_client()
        await client.post("start", json={"expected_run_id": self.run_id})
        binding = self.publisher.lecture_binding("12")

        async def connect():
            scope = {"type": "websocket", "path": "/ws/stream", "headers": [],
                     "query_string": f"lecture_id=12&run_id={self.run_id}".encode()}
            receive, send = asyncio.Queue(), asyncio.Queue()
            await receive.put({"type": "websocket.connect"})
            task = asyncio.create_task(main.app(scope, receive.get, send.put))
            self.addCleanup(task.cancel)
            self.assertEqual((await asyncio.wait_for(send.get(), 2))["type"], "websocket.accept")
            return task, send

        first, second = await connect(), await connect()
        message = MagicMock(delivery=Basic.Return(reply_text="NO_ROUTE", routing_key=binding.routing_key))
        self.publisher._exchange.publish.side_effect = PublishError(message, Basic.Return())
        with self.assertRaises(CropPublishError):
            await self.publisher.publish_face_jpeg("12", b"crop", {}, run_id=self.run_id)
        for task, send in (first, second, await connect()):
            await asyncio.wait_for(task, 2)
            error = json.loads(send.get_nowait()["text"])
            self.assertEqual(error["error"], "delivery_failed")
            self.assertEqual(error["delivery_error"], "unroutable")
            self.assertEqual(error["run_id"], self.run_id)
            close = send.get_nowait()
            self.assertEqual((close["type"], close["code"]), ("websocket.close", 1008))
            self.assertTrue(close["reason"])
        self.assertFalse(binding.stream_closures)
        self.assertNotIn(("12", self.run_id), main._crop_queues)

    async def test_archive_unavailable_blocks_get_and_post_without_side_effects(self):
        client = await self.lecture_client()
        self.collector.side_effect = OSError("offline")
        status = await client.get("run-state")
        self.assertEqual(status.status_code, 200)
        self.assertFalse(status.json()["can_resume"])
        self.assertEqual(status.json()["resume_block_reason"], "archive_unavailable")
        response = await client.post("start", json={"expected_run_id": self.run_id})
        self.assertEqual(response.status_code, 503)
        self.assert_no_activation()

    async def test_profile_c_keeps_restart_recovery_disabled(self):
        client = await self.lecture_client(profile_d=False)
        self.assertFalse((await client.get("run-state")).json()["can_resume"])
        response = await client.post("start", json={"expected_run_id": self.run_id})
        self.assertEqual(response.status_code, 409)
        self.probe.declare_queue.assert_not_awaited()
        self.collector.assert_not_awaited()
        self.assert_no_activation()
