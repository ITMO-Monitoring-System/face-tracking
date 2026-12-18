"""Read-only checks before reattaching to a running lecture after a process restart."""

import asyncio
import uuid
from collections.abc import Awaitable, Callable

import httpx
from aiormq.exceptions import ChannelNotFoundEntity
from fastapi import HTTPException

from .lecture_logging import control
from .rabbitmq import ConsumerUnavailable, FacePublisher, LectureBinding


class RecoveryError(RuntimeError):
    def __init__(self, reason: str):
        super().__init__(reason)
        self.reason = reason


async def _check_backend(backend_state, lecture_id: str, run_id: str) -> None:
    try:
        state = await backend_state(lecture_id, "run-state")
    except HTTPException as exc:
        raise RecoveryError("run_changed" if exc.status_code == 409 else "backend_unavailable") from exc
    if (not isinstance(state, dict) or state.get("drain_version") != 1
            or type(state.get("lecture_id")) is not int or state["lecture_id"] != int(lecture_id)):
        raise RecoveryError("backend_unavailable")
    if (state.get("state") != "running" or state.get("cleanup_pending") is not False
            or state.get("run_id") != run_id):
        raise RecoveryError("run_changed")


async def _check_recognizer(client: httpx.AsyncClient, status_url: str, binding: LectureBinding) -> None:
    try:
        response = await client.get(status_url, timeout=2)
        response.raise_for_status()
        status = response.json()
    except (httpx.HTTPError, ValueError) as exc:
        raise RecoveryError("recognizer_unavailable") from exc
    if not isinstance(status, dict) or status.get("ok") is not True or not isinstance(status.get("lectures"), list):
        raise RecoveryError("recognizer_unavailable")
    # /api/lecture/status currently identifies a run by the UUID suffix of
    # in_queue. Accept only the exact queue, including the configured prefix.
    matches = [item for item in status["lectures"]
               if isinstance(item, dict) and item.get("lecture_id") == int(binding.lecture_id)]
    if len(matches) != 1:
        raise RecoveryError("recognizer_unavailable")
    session = matches[0]
    if (type(session["lecture_id"]) is not int or session.get("running") is not True
            or session.get("in_queue") != binding.queue_name
            or not isinstance(session.get("out_queue"), str) or not session["out_queue"]
            or session.get("run_id", binding.run_id) != binding.run_id):
        raise RecoveryError("recognizer_unavailable")


async def inspect_running(
    publisher: FacePublisher, lecture_id: str, run_id: str, *,
    client: httpx.AsyncClient, status_url: str, archive_socket: str | None,
    backend_state: Callable[[str, str], Awaitable[dict | None]],
    existing: LectureBinding | None = None,
) -> tuple[LectureBinding, dict | None]:
    """Inspect a new candidate or recheck the original binding after a lost POST reply."""
    try:
        if not isinstance(run_id, str) or str(uuid.UUID(run_id)) != run_id:
            raise ValueError
    except ValueError:
        raise RecoveryError("run_changed") from None

    await _check_backend(backend_state, lecture_id, run_id)
    try:
        async with asyncio.timeout(2):
            candidate = await publisher.inspect_running_queue(lecture_id, run_id)
    except ChannelNotFoundEntity as exc:
        raise RecoveryError("queue_missing") from exc
    except ConsumerUnavailable as exc:
        raise RecoveryError("consumer_missing") from exc
    except Exception as exc:
        raise RecoveryError("broker_unavailable") from exc
    await _check_recognizer(client, status_url, candidate)
    archive = None
    if archive_socket:
        try:
            async with asyncio.timeout(3):
                archive = await control(archive_socket, "resume", lecture_id, run_id=run_id)
        except (OSError, RuntimeError, ValueError) as exc:
            raise RecoveryError("archive_unavailable") from exc

    # Stop may have won while the broker, recognizer or collector was slow.
    await _check_backend(backend_state, lecture_id, run_id)
    if publisher.lecture_binding(lecture_id) is not existing or publisher.is_lecture_ending(lecture_id):
        raise RecoveryError("run_changed")
    if existing is not None:
        if existing.run_id != run_id:
            raise RecoveryError("run_changed")
        if not existing.admitted:
            raise RecoveryError("delivery_failed")
        return existing, archive
    return candidate, archive
