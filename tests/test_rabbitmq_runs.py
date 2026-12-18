import asyncio
import json
import unittest
from unittest.mock import AsyncMock, MagicMock, patch

import httpx

from app import main
from app.rabbitmq import FacePublisher, LectureBinding
from aiormq.exceptions import AMQPConnectionError, ChannelNotFoundEntity, DeliveryError, PublishError
from pamqp.commands import Basic


class LectureRunTests(unittest.IsolatedAsyncioTestCase):
    async def test_start_retries_failed_rollback_but_never_cleans_up_a_normal_stop(self):
        publisher = FacePublisher("amqp://unused", "faces")
        delete = AsyncMock(side_effect=[AMQPConnectionError("offline"), AMQPConnectionError("offline"), None])
        publisher._exchange = MagicMock()
        publisher._channel = MagicMock(
            declare_queue=AsyncMock(return_value=MagicMock(bind=AsyncMock())), queue_delete=delete,
        )
        starts = []

        def recognizer(request):
            if request.url.path.endswith("/drain/active"):
                return httpx.Response(200, json={"drain_version": 1, "run_id": None})
            if request.url.path.endswith("/drain/abort"):
                return httpx.Response(200, json={"drain_version": 1, "state": "interrupted"})
            payload = json.loads(request.content)
            if request.url.path.endswith("/lecture/cleanup"):
                self.assertEqual(payload["run_id"], starts[0]["run_id"])
                return httpx.Response(200, json=payload)
            starts.append(payload)
            if len(starts) in (1, 3):
                return httpx.Response(503)
            return httpx.Response(200, json={"run_id": payload["run_id"], "drain_version": 1})

        archive = AsyncMock(return_value={"session_id": "archive"})
        async with httpx.AsyncClient(transport=httpx.MockTransport(recognizer)) as client:
            with patch.object(main, "publisher", publisher), \
                    patch.object(main, "_failed_start_rollbacks", {}), \
                    patch.object(main.app.state, "http_client", client, create=True), \
                    patch.object(main.settings, "connect_service_in_amqp_url", "amqp://broker.test"), \
                    patch.object(main.settings, "connect_service_url", "http://recognizer.test/api/lecture/start"), \
                    patch.object(main, "control_lecture_archive", archive), \
                    patch.object(main, "_wait_for_camera_frame", AsyncMock(side_effect=RuntimeError)):
                async def start():
                    async with main._lecture_operation("9"):
                        return await main._start_lecture("9", 9, main.LectureStartRequest())

                with self.assertRaises(main.HTTPException) as unavailable:
                    await start()
                self.assertEqual(unavailable.exception.status_code, 502)
                previous = publisher.lecture_binding("9")
                self.assertTrue(publisher.is_lecture_ending("9"))
                with self.assertRaises(main.HTTPException) as waiting:
                    await start()
                self.assertEqual(waiting.exception.status_code, 503)
                self.assertEqual(len(starts), 1)
                self.assertEqual(archive.await_count, 1)

                next_run = await start()
                self.assertNotEqual(next_run["run_id"], previous.run_id)
                self.assertEqual([call.args[0] for call in delete.await_args_list], [previous.queue_name] * 3)
                self.assertEqual([call.args[1] for call in archive.await_args_list], ["start", "stop", "start"])

                current = publisher.lecture_binding("9")
                with self.assertRaises(main.HTTPException):
                    await start()  # A transient recognizer error during reattachment leaves the live binding alone.
                self.assertIs(publisher.lecture_binding("9"), current)
                self.assertFalse(publisher.is_lecture_ending("9"))
                publisher.begin_end_lecture("9", current.run_id)
                with self.assertRaises(main.HTTPException) as stopping:
                    await start()
                self.assertEqual(stopping.exception.status_code, 409)
                self.assertEqual(delete.await_count, 3)

    async def test_retries_reuse_binding_and_restart_isolates_old_stream(self):
        publisher = FacePublisher("amqp://unused", "faces")
        publisher._exchange = MagicMock(publish=AsyncMock(return_value=Basic.Ack()))
        publisher._channel = MagicMock(declare_queue=AsyncMock(return_value=MagicMock(
            bind=AsyncMock(),
        )), queue_delete=AsyncMock())
        first = await publisher.start_lecture("9")
        self.assertIs(await publisher.start_lecture("9"), first)
        self.assertTrue(await publisher.end_lecture("9", run_id=first.run_id))
        second = await publisher.start_lecture("9")

        self.assertNotEqual(first.run_id, second.run_id)
        self.assertNotEqual(first.queue_name, second.queue_name)
        self.assertNotEqual(first.routing_key, second.routing_key)
        with self.assertRaisesRegex(ValueError, "lecture_run_changed"):
            await publisher.end_lecture("9", run_id=first.run_id)
        with self.assertRaisesRegex(RuntimeError, "lecture_run_changed"):
            await publisher.publish_face_jpeg("9", b"test", {}, run_id=first.run_id)
        publisher._exchange.publish.assert_not_awaited()

        with patch("app.rabbitmq._BINARY_AMQP", True):
            await publisher.publish_face_jpeg("9", b"test", {"ts": 1794567467.52}, run_id=second.run_id)
        message = publisher._exchange.publish.await_args.args[0]
        self.assertEqual(message.headers["ts"], "1794567467.52")
        self.assertTrue(message.headers["request_id"])

    async def test_failed_delete_retains_binding_and_retry_targets_the_same_queue(self):
        publisher = FacePublisher("amqp://unused", "faces")
        publisher._exchange = MagicMock(publish=AsyncMock())
        delete = AsyncMock(side_effect=[AMQPConnectionError("temporary"), None])
        publisher._channel = MagicMock(
            declare_queue=AsyncMock(return_value=MagicMock(bind=AsyncMock())), queue_delete=delete,
        )
        run = await publisher.start_lecture("9")
        self.assertFalse(await publisher.end_lecture("9", run_id=run.run_id))
        self.assertIs(publisher.lecture_binding("9"), run)
        self.assertTrue(publisher.is_lecture_ending("9"))
        with self.assertRaisesRegex(RuntimeError, "lecture_ending"):
            await publisher.start_lecture("9")
        with self.assertRaisesRegex(RuntimeError, "lecture_ending"):
            await publisher.publish_face_jpeg("9", b"jpeg", {}, run_id=run.run_id)
        self.assertTrue(await publisher.end_lecture("9", run_id=run.run_id))
        self.assertFalse(await publisher.end_lecture("9", run_id=run.run_id))
        self.assertFalse(publisher.is_lecture_ending("9"))
        self.assertEqual([call.args for call in delete.await_args_list], [(run.queue_name,), (run.queue_name,)])

    async def test_channel_enables_confirms_and_return_errors(self):
        publisher = FacePublisher("amqp://unused", "faces")
        channel = MagicMock(set_qos=AsyncMock(), declare_exchange=AsyncMock())
        conn = MagicMock(channel=AsyncMock(return_value=channel))
        with patch("app.rabbitmq.aio_pika.connect_robust", AsyncMock(return_value=conn)):
            await publisher.connect()
        conn.channel.assert_awaited_once_with(publisher_confirms=True, on_return_raises=True)

    async def test_nack_and_unroutable_return_are_failures(self):
        returned = MagicMock(delivery=Basic.Return(reply_text="NO_ROUTE", routing_key="route"))
        outcomes = (
            (False, "unconfirmed"), (None, "unconfirmed"), (Basic.Nack(), "nack"),
            (Basic.Reject(), "nack"), (DeliveryError(None, Basic.Nack()), "nack"),
            (PublishError(returned, Basic.Return()), "unroutable"),
            (AMQPConnectionError("closed"), "connection_lost"),
        )
        for binary in (True, False):
            for result, outcome in outcomes:
                publisher = FacePublisher("amqp://unused", "faces")
                publish = AsyncMock(side_effect=result if isinstance(result, Exception) else None,
                                    return_value=result)
                publisher._exchange = MagicMock(publish=publish)
                publisher._bindings["9"] = LectureBinding("9", "r1", "queue", "route", MagicMock())
                with patch("app.rabbitmq._BINARY_AMQP", binary), patch("app.rabbitmq.event") as log:
                    with self.assertRaisesRegex(RuntimeError, "crop_publish_failed"):
                        await publisher.publish_face_jpeg("9", b"jpeg", {
                            "request_id": "crop-1", "stream_id": "s1", "track_id": 1, "frame_sequence": 2,
                        }, run_id="r1")
                self.assertEqual(log.call_args.args, ("crop_publish_failed", "9"))
                self.assertEqual(log.call_args.kwargs["outcome"], outcome)
                self.assertEqual(log.call_args.kwargs["request_id"], "crop-1")
                self.assertEqual(log.call_args.kwargs["run_id"], "r1")
                self.assertTrue(publish.await_args.kwargs["mandatory"])


class ProtectedRunTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.publisher = FacePublisher("amqp://unused", "faces")
        self.queue = MagicMock(bind=AsyncMock(), unbind=AsyncMock())
        self.publish = AsyncMock(return_value=Basic.Ack())
        self.delete = AsyncMock()
        self.publisher._exchange = MagicMock(publish=self.publish)
        self.publisher._channel = MagicMock(
            declare_queue=AsyncMock(return_value=self.queue), queue_delete=self.delete,
            get_queue=AsyncMock(return_value=self.queue),
        )
        self.run = await self.publisher.start_lecture("9")
        self.run.drain_version = 1
        self.request = main.LectureEndRequest(run_id=self.run.run_id, if_unused=False, if_empty=False)
        self.archive = AsyncMock(return_value=None)
        self.enterContext(patch.multiple(main, publisher=self.publisher, _stop_attempts={},
                                        _archive_stops_pending={}, control_lecture_archive=self.archive,
                                        _confirm_archive_closed=AsyncMock()))
        self.recognizer = AsyncMock()
        self.mark = self.enterContext(patch.object(main, "_request_drain", new_callable=AsyncMock))
        self.enterContext(patch.object(main, "_wait_for_recognizer_drain", self.recognizer))

    async def test_publisher_pre_send_limit_has_one_safe_terminal_event_and_the_original_ids(self):
        fields = dict(stream_id="s1", request_id="q1", frame_sequence=42, track_id=9)
        self.run.publishing_bytes = 16 * 1024 * 1024
        with patch("app.rabbitmq.event") as log:
            with self.assertRaises(RuntimeError):
                await self.publisher.publish_face_jpeg(
                    "9", b"secret jpeg", {**fields, "token": "secret", "embedding": [1.0]}, run_id=self.run.run_id,
                )
            log.assert_called_once_with("crop_discarded", "9", **fields, run_id=self.run.run_id,
                                        outcome="limit_before_send")
        self.publish.assert_not_awaited()

    async def test_invalid_metadata_before_send_never_logs_the_payload(self):
        fields = dict(stream_id="s1", request_id="q1", frame_sequence=42, track_id=9)
        for binary in (True, False):
            with patch("app.rabbitmq.event") as log, patch("app.rabbitmq._BINARY_AMQP", binary):
                with self.assertRaises(RuntimeError):
                    await self.publisher.publish_face_jpeg("9", b"private", {**fields, "invalid": [object()]})
                log.assert_called_once_with("crop_discarded", "9", **fields, run_id=self.run.run_id,
                                            outcome="serialization_failed")
        self.publish.assert_not_awaited()

    async def test_rejected_stale_work_is_not_attributed_to_the_current_run(self):
        fields = dict(stream_id="s1", request_id="q1", frame_sequence=42, track_id=9)
        with patch("app.rabbitmq.event") as log:
            with self.assertRaisesRegex(RuntimeError, "lecture_run_changed"):
                await self.publisher.publish_face_jpeg("9", b"jpeg", fields, run_id="previous")
            log.assert_called_once_with("crop_discarded", "9", **fields, run_id="previous",
                                        outcome="lecture_run_changed")
        self.publish.assert_not_awaited()

    async def test_cancelled_socket_publication_and_http_stop_preserve_confirm(self):
        sending, broker_confirm, sealed, drain_ready = (asyncio.Event() for _ in range(4))

        async def confirm(*_args, **_kwargs):
            sending.set()
            await broker_confirm.wait()
            return Basic.Ack()

        async def drain(binding):
            self.assertIs(binding, self.run)
            self.assertEqual(binding.publish_counts["confirmed"], 1)
            self.queue.unbind.assert_awaited_once()
            sealed.set()
            await drain_ready.wait()

        self.publish.side_effect = confirm
        self.recognizer.side_effect = drain
        socket = asyncio.create_task(self.publisher.publish_face_jpeg("9", b"crop", {}, run_id=self.run.run_id))
        await sending.wait()
        socket.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await socket

        stop = asyncio.create_task(main.end_lecture(9, self.request))
        await self.run.admission_closed.wait()
        with self.assertRaisesRegex(RuntimeError, "lecture_ending"):
            await self.publisher.publish_face_jpeg("9", b"late", {}, run_id=self.run.run_id)
        self.queue.unbind.assert_not_awaited()
        self.delete.assert_not_awaited()
        stop.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await stop
        stale = main.LectureEndRequest(run_id="outdated")
        with self.assertRaises(main.HTTPException) as error:
            await main.end_lecture(9, stale)
        self.assertEqual(error.exception.status_code, 409)

        retry = asyncio.create_task(main.end_lecture(9, self.request))
        broker_confirm.set()
        await sealed.wait()
        self.delete.assert_not_awaited()
        self.archive.assert_not_awaited()
        duplicate = asyncio.create_task(main.end_lecture(9, self.request))
        await asyncio.sleep(0)
        drain_ready.set()
        self.assertTrue((await retry)["deleted"])
        self.assertTrue((await duplicate)["ok"])
        self.delete.assert_awaited_once_with(self.run.queue_name, if_unused=True, if_empty=True)
        self.assertEqual(self.publish.await_count, 1)

    async def test_timed_out_drain_and_failed_delete_are_retried_without_reopening(self):
        async def unavailable(_binding):
            await asyncio.Event().wait()

        self.recognizer.side_effect = unavailable
        with patch.object(main.settings, "lecture_drain_timeout_seconds", .03):
            with self.assertRaises(main.HTTPException) as error:
                await main.end_lecture(9, self.request)
        self.assertEqual(error.exception.status_code, 503)
        self.assertIs(self.publisher.lecture_binding("9"), self.run)
        self.assertTrue(self.publisher.is_lecture_ending("9"))
        self.delete.assert_not_awaited()
        self.archive.assert_not_awaited()

        self.recognizer.side_effect = None
        self.delete.side_effect = [AMQPConnectionError("offline"), None]
        with self.assertRaises(main.HTTPException) as error:
            await main.end_lecture(9, self.request)
        self.assertEqual(error.exception.status_code, 503)
        self.assertTrue(self.run.processing_completed)
        self.assertTrue((await main.end_lecture(9, self.request))["ok"])
        self.queue.unbind.assert_awaited_once()
        self.assertEqual(self.recognizer.await_count, 2)
        self.archive.assert_awaited_once()

    async def test_missing_input_queue_cannot_be_taken_as_empty(self):
        self.queue.unbind.side_effect = ChannelNotFoundEntity("input queue missing")
        with self.assertRaises(main.HTTPException) as error:
            await main.end_lecture(9, self.request)
        self.assertEqual(error.exception.status_code, 503)
        self.assertIn("Входная очередь отсутствует", error.exception.detail)
        self.recognizer.assert_not_awaited()
        self.delete.assert_not_awaited()
        self.archive.assert_not_awaited()

    async def test_archive_failure_preserves_fence_and_retry_only_closes_archive(self):
        self.archive.side_effect = [OSError("test socket unavailable"), None]
        with self.assertRaises(main.HTTPException) as error:
            await main.end_lecture(9, self.request)
        self.assertEqual(error.exception.status_code, 503)
        self.assertIsNone(self.publisher.lecture_binding("9"))
        with self.assertRaises(main.HTTPException) as start:
            await main._start_lecture("9", 9, main.LectureStartRequest())
        self.assertEqual(start.exception.status_code, 409)
        self.assertTrue((await main.end_lecture(9, self.request))["ok"])
        self.recognizer.assert_awaited_once()
        self.delete.assert_awaited_once()
        main._confirm_archive_closed.assert_awaited_once_with("9", self.run.run_id)

    async def test_lost_cleanup_response_does_not_fence_an_already_confirmed_run(self):
        main._confirm_archive_closed.side_effect = main.httpx.ReadTimeout("reply lost after commit")
        with self.assertRaises(main.HTTPException) as failed:
            await main.end_lecture(9, self.request)
        self.assertEqual(failed.exception.status_code, 503)
        self.assertIsNone(self.publisher.lecture_binding("9"))
        self.archive.assert_awaited_once()
        finished = {"lecture_id": 9, "run_id": self.run.run_id, "state": "completed", "cleanup_pending": False}

        async def state(lecture_id, suffix):
            self.assertEqual(lecture_id, "9")
            if suffix == "run-state":
                return finished
            if suffix == "drain/active":
                return {"run_id": None}
            self.assertEqual(suffix, f"runs/{self.run.run_id}/drain")
            return {"completed": True, "cleanup_pending": False}

        with patch.multiple(main, _backend_drain_state=state, _start_recognizer=AsyncMock(),
                            _wait_for_camera_frame=AsyncMock(side_effect=RuntimeError)):
            self.assertEqual((await main.lecture_run_state(9))["state"], "completed")
            self.archive.assert_awaited_once()
            main._confirm_archive_closed.assert_awaited_once()
            new = await main._start_lecture("9", 9, main.LectureStartRequest(expected_run_id=None))
        self.assertNotEqual(new["run_id"], self.run.run_id)
        self.assertNotIn("9", main._archive_stops_pending)
        self.assertEqual([x.args[1] for x in self.archive.await_args_list], ["stop", "start"])
        self.recognizer.assert_awaited_once()
        self.delete.assert_awaited_once()
        with self.assertRaises(main.HTTPException) as stale:
            await main.end_lecture(9, self.request)
        self.assertEqual(stale.exception.status_code, 409)

    async def test_when_cleanup_was_not_committed_retry_only_acknowledges_the_closed_archive(self):
        main._confirm_archive_closed.side_effect = [main.httpx.ConnectError("unavailable"), None]
        with self.assertRaises(main.HTTPException) as failed:
            await main.end_lecture(9, self.request)
        self.assertEqual(failed.exception.status_code, 503)
        pending = {"run_id": self.run.run_id, "completed": True, "cleanup_pending": True}
        with patch.object(main, "_backend_drain_state", AsyncMock(return_value=pending)):
            with self.assertRaises(main.HTTPException) as blocked:
                await main._start_lecture("9", 9, main.LectureStartRequest())
            self.assertEqual(blocked.exception.status_code, 409)
            self.assertTrue((await main.end_lecture(9, self.request))["ok"])
        self.recognizer.assert_awaited_once()
        self.delete.assert_awaited_once()
        self.archive.assert_awaited_once()
        self.assertEqual(main._confirm_archive_closed.await_count, 2)
        self.assertNotIn("9", main._archive_stops_pending)

    async def test_repeated_stop_after_tracking_restart_reads_durable_cleanup(self):
        self.publisher._bindings.clear()
        status = AsyncMock(return_value={"drain_version": 1, "completed": True, "cleanup_pending": False})
        with patch.object(main, "_backend_drain_state", status):
            response = await main.end_lecture(9, self.request)
        self.assertTrue(response["ok"])
        self.assertFalse(response["deleted"])
        self.delete.assert_not_awaited()
        self.archive.assert_not_awaited()

    async def test_pre_negotiation_binding_cannot_publish(self):
        negotiating = asyncio.Event()
        negotiate = asyncio.Event()

        async def recognizer(binding):
            negotiating.set()
            await negotiate.wait()
            binding.drain_version = 1

        with patch.multiple(main, _backend_drain_state=AsyncMock(return_value={"run_id": None}),
                            _start_recognizer=recognizer,
                            _wait_for_camera_frame=AsyncMock(side_effect=RuntimeError)):
            start = asyncio.create_task(main._start_lecture("10", 10, main.LectureStartRequest()))
            await negotiating.wait()
            binding = self.publisher.lecture_binding("10")
            try:
                self.assertFalse(binding.admitted)
                with self.assertRaisesRegex(RuntimeError, "lecture_starting"):
                    await self.publisher.publish_face_jpeg("10", b"before start", {}, run_id=binding.run_id)
                self.publish.assert_not_awaited()
            finally:
                negotiate.set()
            self.assertEqual((await start)["run_id"], binding.run_id)
            self.assertTrue(binding.admitted)
            await self.publisher.publish_face_jpeg("10", b"admitted", {}, run_id=binding.run_id)
            self.publish.assert_awaited_once()

    async def test_unconfirmed_stop_intent_does_not_seal_or_call_recognizer(self):
        self.mark.side_effect = main.HTTPException(status_code=503)
        with self.assertRaises(main.HTTPException):
            await main.end_lecture(9, self.request)
        self.recognizer.assert_not_awaited()
        self.queue.unbind.assert_not_awaited()
        self.delete.assert_not_awaited()
        self.mark.side_effect = None
        self.assertTrue((await main.end_lecture(9, self.request))["ok"])
        self.assertEqual(self.mark.await_count, 2)
        self.recognizer.assert_awaited_once()

    async def test_conflicting_tab_cannot_join_or_recreate_a_changed_run(self):
        for expected in [None, "stale"]:
            with self.assertRaises(main.HTTPException) as conflict:
                await main._start_lecture("9", 9, main.LectureStartRequest(expected_run_id=expected))
            self.assertEqual(conflict.exception.status_code, 409)
        self.assertIs(self.publisher.lecture_binding("9"), self.run)
        self.assertFalse(self.run.admission_closed.is_set())
        self.publisher._bindings.clear()
        checks = []

        def changed_run(request):
            checks.append((request.method, request.url.path))
            return httpx.Response(200, json={
                "lecture_id": 9, "drain_version": 1, "run_id": "7c8b7173-447c-4102-889b-96940574f684",
                "state": "running", "cleanup_pending": False,
            })

        client = await self.enterAsyncContext(httpx.AsyncClient(transport=httpx.MockTransport(changed_run)))
        self.enterContext(patch.object(main.app.state, "http_client", client, create=True))
        with self.assertRaises(main.HTTPException) as conflict:
            await main._start_lecture("9", 9, main.LectureStartRequest(expected_run_id=self.run.run_id))
        self.assertEqual(conflict.exception.status_code, 409)
        self.assertEqual(checks, [("GET", "/api/service/lecture/9/run-state")] if main.settings.profile_d else [])
        self.archive.assert_not_awaited()
