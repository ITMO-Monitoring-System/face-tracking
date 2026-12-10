import json
import unittest
from unittest.mock import AsyncMock, MagicMock, patch

import httpx

from app import main
from app.rabbitmq import FacePublisher
from aiormq.exceptions import AMQPConnectionError, DeliveryError, PublishError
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
            payload = json.loads(request.content)
            starts.append(payload)
            if len(starts) in (1, 3):
                return httpx.Response(503)
            return httpx.Response(200, json={"run_id": payload["run_id"]})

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
                publisher._bindings["9"] = MagicMock(run_id="r1", routing_key="route")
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
