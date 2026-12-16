import asyncio
import json
from datetime import datetime, timedelta, timezone
import tempfile
import unittest
import uuid
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import httpx

from app.lecture_logging import ArchiveError, control


class LectureLoggingTest(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = str(Path(directory.name) / "collector.sock")
        self.run_id = str(uuid.uuid4())
        self.session = "aaaabbbbcccc"
        self.calls = []
        self.state = None
        self.reply_override = {}
        self.no_reply = None
        self.drop_before = set()
        self.drop_after = set()
        self.legacy = False
        self.server = await asyncio.start_unix_server(self.handle, self.path)
        self.addAsyncCleanup(self.server.wait_closed)
        self.addCleanup(self.server.close)

    async def handle(self, reader, writer):
        try:
            request = json.loads(await reader.readline())
            self.calls.append(request)
            if self.no_reply == "stall":
                await reader.read()
                return
            if self.no_reply == "disconnect":
                return
            action = request["action"]
            if action in self.drop_before:
                self.drop_before.remove(action)
                return
            if self.legacy:
                result = {"ok": False, "error": "invalid control action"}
            else:
                if action == "reserve" and not self.state:
                    self.state = "reserved"
                if action == "activate":
                    self.state = "active"
                if action == "finish":
                    self.state = "finalizing"
                result = ({"ok": True, "session_id": self.session, "run_id": self.run_id,
                           "lecture_id": "12", "state": self.state,
                           "reserved_until": (datetime.now(timezone.utc) + timedelta(seconds=60)).isoformat(),
                           "ended_at": datetime.now(timezone.utc).isoformat() if self.state == "finalizing" else None}
                          if self.state else {"ok": False, "error": "archive_run_not_found"})
            if action in self.drop_after:
                self.drop_after.remove(action)
                return
            result.update(self.reply_override)
            writer.write((json.dumps(result) + "\n").encode())
            await writer.drain()
        finally:
            writer.close()
            await writer.wait_closed()

    async def call(self, action):
        return await control(self.path, action, "12", run_id=self.run_id,
                             session_id=self.session if action == "activate" else None)

    async def test_reply_lost_after_every_commit_is_reconciled_without_restarting(self):
        self.drop_after = {"reserve", "activate", "finish"}
        self.assertEqual((await self.call("start"))["state"], "reserved")
        self.assertEqual((await self.call("activate"))["state"], "active")
        self.assertEqual((await self.call("resume"))["state"], "active")
        self.assertEqual((await self.call("stop"))["state"], "finalizing")
        self.assertEqual([x["action"] for x in self.calls],
                         ["reserve", "inspect", "activate", "inspect", "inspect", "finish", "inspect"])
        self.assertEqual({x["run_id"] for x in self.calls}, {self.run_id})
        self.assertEqual(self.calls[2]["session_id"], self.session)

    async def test_request_lost_before_commit_reuses_deadline_and_key(self):
        self.drop_before = {"reserve", "activate", "finish"}
        await self.call("start")
        await self.call("activate")
        await self.call("stop")
        for idx in (0, 3, 6):
            self.assertEqual(self.calls[idx], self.calls[idx+2])
            self.assertEqual(self.calls[idx+1]["action"], "inspect")

    async def test_stale_response_cannot_confirm_other_run(self):
        with self.assertRaisesRegex(ArchiveError, "identity_mismatch"):
            await control(self.path, "start", "12", run_id=str(uuid.uuid4()))

    async def test_old_collector_cannot_start_unsafe_archive(self):
        self.legacy = True
        with self.assertRaisesRegex(ArchiveError, "invalid control action"):
            await self.call("start")
        self.assertEqual([x["action"] for x in self.calls], ["reserve"])

    async def test_unavailable_collector_fails_start(self):
        with self.assertRaises(OSError):
            await control(self.path + ".missing", "start", "12", run_id=self.run_id)
        self.assertIsNone(await control(None, "start", "12", run_id=self.run_id))

    async def test_archive_resume_run_state_requires_the_same_confirmation_as_start(self):
        from app import main
        snapshot = {"lecture_id": 12, "state": "running", "run_id": self.run_id, "cleanup_pending": False}
        binding = MagicMock(run_id=self.run_id, admitted=True)
        temporary = {**snapshot, "can_resume": False, "resume_block_reason": "archive_unavailable"}
        with patch.object(main, "_backend_drain_state", AsyncMock(return_value=snapshot)), \
                patch.object(main.publisher, "lecture_binding", return_value=binding), \
                patch.object(main.publisher, "is_lecture_ending", return_value=False), \
                patch.object(main.settings, "lecture_logging_socket", self.path):
            states = ("active", "interrupted", "active", "finalizing", "reserved", "partial", "completed", None)
            for state in states:
                with self.subTest(state=state):
                    self.state = state
                    result = await main.lecture_run_state(12)
                    expected = temporary if state == "interrupted" else {**snapshot, "can_resume": state == "active"}
                    self.assertEqual(result, expected)
            self.assertEqual([x["action"] for x in self.calls], ["inspect"] * len(states))
            self.assertEqual({x["run_id"] for x in self.calls}, {self.run_id})
            with patch.object(main.settings, "lecture_logging_socket", self.path + ".missing"):
                self.assertEqual(await main.lecture_run_state(12), temporary)
            for self.no_reply in ("disconnect", "stall"):
                async with asyncio.timeout(5):
                    self.assertEqual(await main.lecture_run_state(12), temporary)
            with patch.object(main.settings, "lecture_logging_socket", None):
                self.assertEqual(await main.lecture_run_state(12), {**snapshot, "can_resume": True})

    async def test_only_confirmed_open_interruption_can_preserve_existing_capture(self):
        from app import main
        snapshot = {"lecture_id": 12, "state": "running", "run_id": self.run_id, "cleanup_pending": False}
        binding = MagicMock(run_id=self.run_id, admitted=True)
        self.state = "interrupted"
        with patch.object(main, "_backend_drain_state", AsyncMock(return_value=snapshot)), \
                patch.object(main.publisher, "lecture_binding", return_value=binding), \
                patch.object(main.publisher, "is_lecture_ending", return_value=False), \
                patch.object(main.settings, "lecture_logging_socket", self.path):
            with self.assertRaisesRegex(ArchiveError, "archive_state_not_confirmed"):
                await self.call("resume")
            with self.assertRaisesRegex(ArchiveError, "archive_identity_mismatch"):
                await control(self.path, "resume", "12", run_id=self.run_id, session_id="other")
            with self.assertRaises(main.HTTPException) as denied:
                await main._start_lecture("12", 12, main.LectureStartRequest(expected_run_id=self.run_id))
            self.assertEqual((denied.exception.status_code, denied.exception.detail),
                             (503, "lecture_archive_start_failed"))
            closed = datetime.now(timezone.utc).isoformat()
            for override in ({"ended_at": closed}, {"capture_to": closed}, {"lecture_id": "13"},
                             {"run_id": str(uuid.uuid4())}, {"session_id": None}, {"ok": "invalid"}):
                with self.subTest(reply=override):
                    self.reply_override = override
                    self.assertEqual(await main.lecture_run_state(12), {**snapshot, "can_resume": False})
            self.reply_override = {}
            binding.admitted = False
            self.assertEqual(await main.lecture_run_state(12), {**snapshot, "can_resume": False})


class TrackingArchiveTest(unittest.IsolatedAsyncioTestCase):
    async def test_archive_resume_inspection_does_not_block_stop(self):
        from app import main
        run = str(uuid.uuid4())
        snapshot = {"lecture_id": 12, "state": "running", "run_id": run, "cleanup_pending": False}
        binding = MagicMock(run_id=run, admitted=True)
        inspecting, stopped = asyncio.Event(), asyncio.Event()

        async def inspect(*args, **kwargs):
            inspecting.set()
            await stopped.wait()

        with patch.object(main, "_backend_drain_state", AsyncMock(return_value=snapshot)), \
                patch.object(main, "control_lecture_archive", inspect), \
                patch.object(main.settings, "lecture_logging_socket", "test.sock"), \
                patch.object(main.publisher, "lecture_binding", return_value=binding), \
                patch.object(main.publisher, "is_lecture_ending", side_effect=lambda _: stopped.is_set()):
            check = asyncio.create_task(main.lecture_run_state(12))
            async with asyncio.timeout(2):
                await inspecting.wait()
                async with main._lecture_operation("12"):
                    stopped.set()
                self.assertEqual(await check, {**snapshot, "can_resume": False})

    async def test_socket_failure_after_stop_or_replacement_cannot_preserve_capture(self):
        from app import main
        run = str(uuid.uuid4())
        snapshot = {"lecture_id": 12, "state": "running", "run_id": run, "cleanup_pending": False}
        for change in ("stop", "replace", "revoke", "change_run"):
            with self.subTest(change=change):
                binding = MagicMock(run_id=run, admitted=True)
                publisher = MagicMock()
                publisher.lecture_binding.return_value = binding
                publisher.is_lecture_ending.return_value = False

                async def inspect(*args, **kwargs):
                    if change == "stop":
                        publisher.is_lecture_ending.return_value = True
                    elif change == "replace":
                        publisher.lecture_binding.return_value = MagicMock(run_id=run, admitted=True)
                    elif change == "revoke":
                        binding.admitted = False
                    else:
                        binding.run_id = str(uuid.uuid4())
                    raise TimeoutError

                with patch.multiple(main, publisher=publisher, control_lecture_archive=inspect,
                                    _backend_drain_state=AsyncMock(return_value=snapshot)), \
                        patch.object(main.settings, "lecture_logging_socket", "test.sock"):
                    self.assertEqual(await main.lecture_run_state(12), {**snapshot, "can_resume": False})

    async def test_restart_reconciles_only_a_proven_interruption(self):
        from app import main
        runs = [(str(i), str(uuid.uuid4())) for i in range(1, 6)]
        responses = [(200, "running"), (409, "interrupted"), (503, "interrupted"),
                     (409, "not_confirmed"), (404, "missing")]
        client = MagicMock(get=AsyncMock(side_effect=[
            httpx.Response(code, json={"drain_version": 1, "state": state}) for code, state in responses
        ]))
        with patch.object(main.app.state, "http_client", client, create=True), \
                patch.object(main, "active_archives", AsyncMock(return_value=runs)), \
                patch.object(main, "control_lecture_archive", new_callable=AsyncMock) as archive:
            await main._check_aborted_archives()
        archive.assert_awaited_once_with(main.settings.lecture_logging_socket, "stop", "2", run_id=runs[1][1])
        for (lecture, run), call in zip(runs, client.get.await_args_list, strict=True):
            self.assertTrue(call.args[0].endswith(f"/{lecture}/runs/{run}/drain"))

    async def test_reservation_precedes_queue_and_admission_requires_activation(self):
        from app import main
        from app.rabbitmq import FacePublisher
        publisher = FacePublisher("amqp://unused", "faces")
        publisher._exchange = MagicMock()
        publisher._channel = MagicMock(declare_queue=AsyncMock(return_value=MagicMock(bind=AsyncMock())),
                                       queue_delete=AsyncMock())
        calls = []

        async def socket(path, action, lecture, *, run_id, session_id=None):
            calls.append((action, run_id))
            if action == "start":
                self.assertIsNone(publisher.lecture_binding(lecture))
                return {"session_id": "reservation", "state": "reserved"}
            if action == "activate":
                self.assertEqual(session_id, "reservation")
                self.assertEqual(publisher.lecture_binding(lecture).run_id, run_id)
                self.assertFalse(publisher.lecture_binding(lecture).admitted)
                raise TimeoutError("activation reply lost and lookup unavailable")

        with patch.multiple(main, publisher=publisher, control_lecture_archive=socket,
                            _backend_drain_state=AsyncMock(return_value={"run_id": None}),
                            _start_recognizer=AsyncMock(), _abort_failed_start=AsyncMock(return_value=True),
                            _notify_gallery_cleanup=AsyncMock(), _failed_start_rollbacks={}):
            with self.assertRaises(main.HTTPException) as unavailable:
                await main._start_lecture("12", 12, main.LectureStartRequest())
            self.assertEqual(unavailable.exception.status_code, 503)
            self.assertIsNone(publisher.lecture_binding("12"))
        self.assertEqual([action for action, _ in calls], ["start", "activate", "stop"])
        self.assertEqual(len({run for _, run in calls}), 1)


if __name__ == "__main__":
    unittest.main()
