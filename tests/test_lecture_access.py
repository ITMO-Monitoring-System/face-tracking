import asyncio
import unittest
from unittest.mock import AsyncMock, patch

import httpx
from fastapi.testclient import TestClient

from app.main import LectureEndRequest, LectureStartRequest, app, settings


class LectureAccessTest(unittest.TestCase):
    def setUp(self):
        self.backend_requests = []
        self.backend_available = True
        self.backend = httpx.AsyncClient(transport=httpx.MockTransport(self.backend_response))
        self.addCleanup(lambda: asyncio.run(self.backend.aclose()))
        self.enterContext(patch.object(app.state, "http_client", self.backend, create=True))
        self.enterContext(patch.object(settings, "lecture_backend_url", "http://backend.test"))
        self.start = self.enterContext(patch("app.main._start_lecture", AsyncMock(return_value={"run_id": "test-run"})))
        self.stop = self.enterContext(patch("app.main._end_lecture", AsyncMock(return_value={"ok": True})))
        self.client = TestClient(app)
        self.addCleanup(self.client.close)

    def backend_response(self, request: httpx.Request) -> httpx.Response:
        self.backend_requests.append(request.url.path)
        if not self.backend_available:
            raise httpx.ConnectError("test backend unavailable", request=request)
        if request.url.path == "/api/auth/me":
            actor = {
                "Bearer owner": {"isu": "owner", "role": "teacher"},
                "Bearer other": {"isu": "other", "role": "teacher"},
                "Bearer student": {"isu": "owner", "role": "student"},
                "Bearer admin": {"isu": "owner", "role": "admin"},
            }.get(request.headers.get("Authorization"))
            return httpx.Response(200, json=actor) if actor else httpx.Response(401)
        if request.url.path == "/api/lectures/9":
            return httpx.Response(200, json={"teacher_id": "owner"})
        return httpx.Response(404)

    def control(self, action, lecture="9", token=None, body=None):
        headers = {"Authorization": f"Bearer {token}"} if token else {}
        return self.client.post(f"/api/lectures/{lecture}/{action}", headers=headers, json=body)

    def test_denies_requests_without_a_valid_session(self):
        for action in ("start", "end"):
            with self.subTest(action=action):
                self.assertEqual(self.control(action).status_code, 401)
                self.assertEqual(self.control(action, token="invalid").status_code, 401)
        self.assertEqual(self.backend_requests, ["/api/auth/me", "/api/auth/me"])
        self.start.assert_not_awaited()
        self.stop.assert_not_awaited()

    def test_denies_non_owners_and_other_roles(self):
        for action in ("start", "end"):
            for token in ("other", "student", "admin"):
                with self.subTest(action=action, token=token):
                    self.assertEqual(self.control(action, token=token).status_code, 403)
        self.start.assert_not_awaited()
        self.stop.assert_not_awaited()

    def test_owner_can_start_and_end_a_lecture_with_existing_payloads(self):
        start = self.control("start", lecture="009", token="owner", body={"durable": False})
        self.assertEqual(start.status_code, 200)
        self.assertEqual(start.json(), {"run_id": "test-run"})
        self.start.assert_awaited_once_with("9", 9, LectureStartRequest(durable=False))

        end = self.control("end", token="owner", body={"run_id": "test-run"})
        self.assertEqual(end.status_code, 200)
        self.assertEqual(end.json(), {"ok": True})
        self.stop.assert_awaited_once_with("9", LectureEndRequest(run_id="test-run"))

    def test_rejects_missing_lectures_and_unavailable_authorization(self):
        for action in ("start", "end"):
            with self.subTest(action=action):
                self.assertEqual(self.control(action, lecture="0", token="owner").status_code, 400)
                self.assertEqual(self.control(action, lecture="8", token="owner").status_code, 404)
        self.backend_available = False
        for action in ("start", "end"):
            self.assertEqual(self.control(action, token="owner").status_code, 503)
        self.start.assert_not_awaited()
        self.stop.assert_not_awaited()
