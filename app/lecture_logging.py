"""Client for the host collector's private, run-scoped Unix socket protocol."""

import asyncio
import json
import uuid
from datetime import datetime, timedelta, timezone

CONTROL_TIMEOUT = 15
WIRE_ACTION = {"start": "reserve", "activate": "activate", "resume": "inspect", "stop": "finish"}


class ArchiveError(RuntimeError):
    """The collector returned a definitive refusal."""


class ArchiveInterrupted(ArchiveError):
    """Collection failed for this open run. A new attachment is still forbidden."""


async def _exchange(socket_path: str, request: dict) -> dict:
    reader, writer = await asyncio.open_unix_connection(socket_path)
    try:
        writer.write((json.dumps(request) + "\n").encode())
        await writer.drain()
        line = await reader.readline()
        if not line:
            raise ConnectionError("archive socket closed without reply")
        result = json.loads(line)
        if not isinstance(result, dict) or type(result.get("ok")) is not bool:
            raise ValueError("invalid archive reply")
        if not result["ok"]:
            raise ArchiveError(result.get("error", "archive control failed"))
        return result
    finally:
        writer.close()
        await writer.wait_closed()


def _confirmed(reply, action):
    if action == "stop":
        return bool(reply.get("ended_at")) and reply.get("state") in (
            "finalizing", "completed", "partial", "interrupted")
    if reply.get("ended_at") is not None:
        return False
    if reply.get("state") == "active":
        return True
    if action == "start" and reply.get("state") == "reserved":
        return datetime.fromisoformat(reply["reserved_until"]) > datetime.now(timezone.utc)
    return False


async def control(socket_path: str | None, action: str, lecture_id: str, *,
                  run_id: str, session_id: str | None = None) -> dict | None:
    if not socket_path:
        return None
    if action not in WIRE_ACTION or not run_id or str(uuid.UUID(run_id)) != run_id:
        raise ValueError("invalid archive control operation")
    key = {"version": 2, "lecture_id": lecture_id, "run_id": run_id}
    if session_id is not None:
        key["session_id"] = session_id
    request = {**key, "action": WIRE_ACTION[action]}
    if action in ("start", "activate"):
        request["expires_at"] = (datetime.now(timezone.utc) + timedelta(seconds=CONTROL_TIMEOUT)).isoformat()

    # An EOF or timeout says nothing about commit. Inspect the durable key,
    # retry the SAME operation, then inspect once more, all within one budget.
    inspect = {**key, "action": "inspect"}
    async with asyncio.timeout(CONTROL_TIMEOUT):
        for index, operation in enumerate((request, inspect, request, inspect)):
            try:
                async with asyncio.timeout(CONTROL_TIMEOUT / 3):
                    result = await _exchange(socket_path, operation)
                if (result.get("run_id") != run_id or result.get("lecture_id") != lecture_id
                        or not result.get("session_id") or
                        (session_id is not None and result.get("session_id") != session_id)):
                    raise ArchiveError("archive_identity_mismatch")
                if _confirmed(result, action):
                    return result
                if (action == "resume" and result.get("state") == "interrupted"
                        and result.get("ended_at") is None and result.get("capture_to") is None):
                    raise ArchiveInterrupted("archive_state_not_confirmed")
                if operation is request:
                    raise ArchiveError("archive_state_not_confirmed")
            except ArchiveError as error:
                if operation is request or str(error) != "archive_run_not_found":
                    raise
            except (OSError, ValueError):
                if index == 3:
                    raise
    raise RuntimeError("archive_state_not_confirmed")


async def active_runs(socket_path: str) -> list[tuple[str, str]]:
    """Only for reconciling committed starts that subsequently rolled back."""
    async with asyncio.timeout(CONTROL_TIMEOUT):
        result = await _exchange(socket_path, {"version": 2, "action": "active_runs"})
    runs = []
    for item in result["runs"]:
        lecture, run = item["lecture_id"], item["run_id"]
        if not lecture.isascii() or not lecture.isdecimal() or str(uuid.UUID(run)) != run:
            raise ArchiveError("archive_identity_mismatch")
        runs.append((lecture, run))
    return runs
