import unittest
from unittest.mock import AsyncMock, MagicMock, patch

from app.rabbitmq import FacePublisher


class LectureRunTests(unittest.IsolatedAsyncioTestCase):
    async def test_retries_reuse_binding_and_restart_isolates_old_stream(self):
        publisher = FacePublisher("amqp://unused", "faces")
        publisher._exchange = MagicMock(publish=AsyncMock())
        publisher._channel = MagicMock(declare_queue=AsyncMock(return_value=MagicMock(
            bind=AsyncMock(), unbind=AsyncMock(), delete=AsyncMock(),
        )))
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
