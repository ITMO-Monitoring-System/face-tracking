from __future__ import annotations

import asyncio
import json
import math
import time
import uuid
from collections import Counter, deque
from contextlib import asynccontextmanager, suppress
from dataclasses import dataclass, field
from threading import Lock
from time import monotonic
from typing import Annotated, Any
from urllib.parse import urlparse

try:
    import uvloop
    asyncio.set_event_loop_policy(uvloop.EventLoopPolicy())
except ImportError:
    pass

import cv2
import numpy as np
from aiormq.exceptions import ChannelNotFoundEntity
from fastapi import Depends, FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
import httpx
from fastapi.responses import FileResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel
from starlette.websockets import WebSocketState

from .crop_queue import CropQueue, EarlyAttemptBudget, publication_unknown
from .camera import CameraWorker
from .camera_telemetry import sender_stats
from .camera_shift import BrowserCameraShift, BrowserRegion, Region
from .config import settings
from .detector import FaceBox, FaceDetector, face_quality
from .rabbitmq import FacePublisher, LectureBinding
from .recovery import RecoveryError, inspect_running
from .tracker import IoUTracker, Track, TrackedFace
from .logging_utils import setup as setup_logging, event
from .lecture_logging import ArchiveInterrupted, active_runs as active_archives, control as control_lecture_archive

setup_logging()

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "https://projctviscon.vps.webdock.cloud",
        "http://projctviscon.vps.webdock.cloud",
        "http://localhost",
        "http://localhost:80",
    ],
    allow_credentials=True,
    allow_methods=["GET", "POST", "PUT", "DELETE", "OPTIONS"],
    allow_headers=["*"],
    expose_headers=["*"],
    max_age=600,
)

detector = FaceDetector(
    min_confidence=settings.face_min_confidence,
    model_selection=settings.face_model_selection,
    tile_enabled=settings.tile_detect_enabled,
    tile_cols=settings.tile_detect_cols,
    tile_rows=settings.tile_detect_rows,
    tile_overlap=settings.tile_detect_overlap,
    tile_nms_iou=settings.tile_detect_nms_iou,
    tile_min_face_px=settings.tile_detect_min_face_px,
    tile_every_n_frames=settings.tile_detect_every_n_frames,
    far_regions=settings.far_detect_regions,
    browser_region=settings.browser_detect_region,
    browser_center_region=settings.browser_detect_center_region,
)

camera = CameraWorker(
    settings.camera_source,
    detector,
    reconnect_interval=settings.camera_reconnect_interval,
    target_fps=settings.camera_target_fps,
)

publisher = FacePublisher(
    settings.rabbitmq_url,
    settings.exchange_name,
    lecture_queue_template=settings.lecture_queue_template,
    lecture_routing_key_template=settings.lecture_routing_key_template,
    fail_on_unroutable=settings.profile_d,
)

# Трекер для кадров с серверной камеры.
# При смене лекции вызывается tracker.reset() (см. lecture_start/end).
tracker = IoUTracker(
    iou_threshold=settings.tracker_iou_threshold,
    republish_interval=settings.tracker_republish_interval,
    max_age=settings.tracker_max_age,
)

_detector_lock = Lock()
_crop_queues: dict[tuple[str, str], set[CropQueue]] = {}
_early_budgets: dict[tuple[str, str], EarlyAttemptBudget] = {}


def _detect_faces(frame: np.ndarray) -> list[FaceBox]:
    # Отмена задачи WebSocket не прерывает уже запущенный вызов MediaPipe.
    with _detector_lock:
        return detector.detect(frame)


def _detect_browser_faces(
    frame: np.ndarray, recent_tracks: list[Track] | None, roi_after_id: int,
    metrics: dict[str, int | float] | None = None, *, frame_number: int | None = None,
    region: Region | None = None, skip_region: bool = False,
) -> tuple[list[FaceBox], int]:
    # Keep full-frame, tile and local passes under the same lock, even on cancellation.
    measured = metrics if metrics is not None else {}
    waiting = time.perf_counter()
    with _detector_lock:
        started = time.perf_counter()
        measured["detector_wait_ms_total"] = (started - waiting) * 1000
        try:
            faces = detector.detect(frame, frame_number=frame_number)
            # None selects the configured region, so skip an invisible target explicitly.
            if not skip_region:
                faces = detector.detect_browser_region(frame, faces, region=region)
            measured.update(detector.last_detection_stats)
            measured.update(roi_attempts=0, roi_accepted=0, roi_rejected=0,
                            roi_skipped_tiles=0, roi_skipped_no_recent_track=0,
                            roi_skipped_no_missing_track=0, roi_skipped_disabled=0)
            if detector.last_detection_used_tiles:
                measured["roi_skipped_tiles"] = 1
                return faces, roi_after_id
            if not recent_tracks:
                measured["roi_skipped_disabled" if recent_tracks is None else "roi_skipped_no_recent_track"] = 1
                return faces, roi_after_id
            threshold = settings.tracker_iou_threshold
            missing = [track for track in recent_tracks
                       if not any(detector._iou(track.bbox, face) >= threshold for face in faces)]
            missing.sort(key=lambda track: (track.id <= roi_after_id, track.id))
            if not missing:
                measured["roi_skipped_no_missing_track"] = 1
            for track in missing[:2]:
                roi_after_id = track.id
                measured["roi_attempts"] += 1
                measured["model_passes"] = measured.get("model_passes", 0) + 1
                measured["roi_rejected"] += 1
                found = detector.detect_near(frame, track.bbox)
                merged = detector.merge_faces(found, require_matching_landmarks=True)
                measured["duplicates_merged"] = measured.get("duplicates_merged", 0) + len(found) - len(merged)
                candidates = [face for face in merged
                              if detector._iou(track.bbox, face) >= threshold]
                if len(candidates) != 1:
                    continue
                face = candidates[0]
                owners = [old.id for old in recent_tracks if detector._iou(old.bbox, face) >= threshold]
                if owners != [track.id] or any(detector._iou(other, face) >= threshold for other in faces):
                    continue
                faces.append(face)
                measured["roi_accepted"] += 1
                measured["roi_rejected"] -= 1
            if measured["roi_accepted"]:
                merged = detector.merge_faces(faces, require_matching_landmarks=True)
                measured["duplicates_merged"] += len(faces) - len(merged)
                faces = merged
            return faces, roi_after_id
        finally:
            measured["detection_ms_total"] = (time.perf_counter() - started) * 1000


# ──────────────────────────────────────────────
# Pydantic-модели запросов
# ──────────────────────────────────────────────

class LectureStartRequest(BaseModel):
    # Omitted by legacy clients. Explicit null requires a new run, an ID joins only that run.
    expected_run_id: str | None = None
    durable: bool = True
    auto_delete: bool = False
    expires_ms: int | None = None
    message_ttl_ms: int | None = None


class LectureEndRequest(BaseModel):
    run_id: str | None = None
    if_unused: bool = False
    if_empty: bool = False


class CameraSourceRequest(BaseModel):
    source: str  # "rtsp://...", "0", "1", "none"


def _normalize_source_value(source: Any) -> str:
    if source is None:
        return ""
    return str(source).strip()


# ──────────────────────────────────────────────
# Lifecycle
# ──────────────────────────────────────────────

@app.on_event("startup")
async def startup() -> None:
    camera.start()
    await publisher.connect()
    # Один общий httpx-клиент с keep-alive — переиспользует TCP/TLS-соединение
    # при последующих POST /api/lecture/start в face-recognizing.
    app.state.http_client = httpx.AsyncClient(
        timeout=settings.connect_service_timeout_seconds,
    )
    if settings.lecture_logging_socket:
        app.state.archive_cleanup = asyncio.create_task(_reconcile_aborted_archives())


@app.on_event("shutdown")
async def shutdown() -> None:
    cleanup = getattr(app.state, "archive_cleanup", None)
    if cleanup is not None:
        cleanup.cancel()
        await asyncio.gather(cleanup, return_exceptions=True)
    camera.stop()
    await publisher.close()
    client: httpx.AsyncClient | None = getattr(app.state, "http_client", None)
    if client is not None:
        await client.aclose()


# ──────────────────────────────────────────────
# Базовые эндпоинты
# ──────────────────────────────────────────────

@app.get("/")
async def root():
    return FileResponse("index.html")


@app.get("/health")
async def health() -> dict:
    frame, _, ts = camera.snapshot()
    return {
        "ok": True,
        "camera_source": camera.source,
        "camera_enabled": camera.enabled(),
        "camera_has_frame": frame is not None,
        "camera_frame_ts": ts if frame is not None else None,
    }


# ──────────────────────────────────────────────
# Camera API
# ──────────────────────────────────────────────

@app.get("/api/cameras")
async def list_cameras() -> dict:
    """
    Возвращает текущий источник и список доступных камер.
    Список берётся из CAMERA_SOURCES (JSON-массив строк в env).
    """
    frame, _, _ = camera.snapshot()
    current = _normalize_source_value(camera.source)
    sources = [
        _normalize_source_value(source)
        for source in settings.camera_sources
        if _normalize_source_value(source)
    ]
    if current and current not in sources:
        sources.insert(0, current)
    return {
        "current": current,
        "enabled": camera.enabled(),
        "has_frame": frame is not None,
        "sources": sources,
    }


@app.get("/api/camera/current")
async def get_current_camera() -> dict:
    """Текущий источник камеры и её статус."""
    frame, _, ts = camera.snapshot()
    return {
        "source": _normalize_source_value(camera.source),
        "enabled": camera.enabled(),
        "has_frame": frame is not None,
        "frame_ts": ts if frame is not None else None,
    }


@app.put("/api/camera/source")
async def set_camera_source(req: CameraSourceRequest) -> dict:
    """
    Переключает камеру на новый источник в рантайме.
    Принимает: { "source": "rtsp://...", или "0", "1", "none" }
    """
    requested_source = _normalize_source_value(req.source)
    old_source = _normalize_source_value(camera.source)

    # Запускаем switch_source в thread-pool, т.к. join() блокирует event loop
    loop = asyncio.get_event_loop()
    try:
        await loop.run_in_executor(None, camera.switch_source, requested_source)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to switch camera: {type(e).__name__}")

    return {
        "ok": True,
        "old_source": old_source,
        "new_source": _normalize_source_value(camera.source),
        "enabled": camera.enabled(),
    }


# ──────────────────────────────────────────────
# Lectures API
# ──────────────────────────────────────────────

@app.get("/api/lectures")
async def list_lectures() -> dict:
    return {"active": publisher.active_lectures()}


async def _wait_for_camera_frame(*, timeout_seconds: float) -> tuple[Any, float]:
    deadline = asyncio.get_event_loop().time() + max(0.0, float(timeout_seconds))
    while True:
        frame, _, ts = camera.snapshot()
        if frame is not None:
            return frame, ts

        if asyncio.get_event_loop().time() >= deadline:
            raise RuntimeError("camera_not_ready")

        await asyncio.sleep(0.05)


async def _stop_archive_after_failed_start(lecture_id: str, run_id: str) -> bool:
    try:
        await control_lecture_archive(settings.lecture_logging_socket, "stop", lecture_id, run_id=run_id)
        return True
    except Exception as error:
        event("lecture_archive_rollback_failed", lecture_id, error_type=type(error).__name__)
        return False


async def _reconcile_aborted_archives() -> None:
    # A crash can split a committed backend abort from its archive compensation.
    # Only the durable, exact-run interruption permits automatic cleanup.
    while True:
        try:
            await _check_aborted_archives()
        except Exception as error:
            event("archive_reconciliation_unavailable", error_type=type(error).__name__)
        await asyncio.sleep(30)


async def _check_aborted_archives() -> None:
    base = settings.lecture_backend_url.rstrip("/")
    for lecture_id, run_id in await active_archives(settings.lecture_logging_socket):
        if publisher.lecture_binding(lecture_id) is not None:
            continue
        try:
            response = await app.state.http_client.get(
                f"{base}/api/service/lecture/{lecture_id}/runs/{run_id}/drain", timeout=3,
            )
            if response.status_code == 409:
                data = response.json()
                if data.get("drain_version") == 1 and data.get("state") == "interrupted":
                    await _stop_archive_after_failed_start(lecture_id, run_id)
        except (httpx.HTTPError, ValueError, AttributeError) as error:
            event("archive_reconciliation_unavailable", lecture_id, error_type=type(error).__name__)


@dataclass
class _ArchiveStop:
    run_id: str
    closed: bool = False
    session_id: str | None = None


_lecture_operations: dict[str, tuple[asyncio.Lock, int]] = {}
_failed_start_rollbacks: dict[str, str] = {}
_stop_attempts: dict[str, tuple[str | None, asyncio.Task]] = {}
_archive_stops_pending: dict[str, _ArchiveStop] = {}


async def _finish_failed_start_rollback(lecture_id: str, run_id: str) -> bool:
    binding = publisher.lecture_binding(lecture_id)
    if binding is not None:
        if binding.run_id != run_id:
            _failed_start_rollbacks.pop(lecture_id, None)
            return True
        if not await _abort_failed_start(lecture_id, run_id):
            return False
        await _notify_gallery_cleanup(lecture_id, run_id)
        if not await publisher.end_lecture(lecture_id, run_id=run_id):
            return False
    if not await _stop_archive_after_failed_start(lecture_id, run_id):
        return False
    _failed_start_rollbacks.pop(lecture_id, None)
    return True


@asynccontextmanager
async def _lecture_operation(lecture_id: str):
    # Serialize start/stop for one lecture while allowing other lectures to run.
    lock, users = _lecture_operations.get(lecture_id, (asyncio.Lock(), 0))
    _lecture_operations[lecture_id] = (lock, users + 1)
    try:
        async with lock:
            yield
    finally:
        _, users = _lecture_operations[lecture_id]
        if users == 1:
            del _lecture_operations[lecture_id]
        else:
            _lecture_operations[lecture_id] = (lock, users - 1)


_lecture_bearer = HTTPBearer(auto_error=False)
_DELIVERY_FAILED_MESSAGE = "Кадры не доставляются. Завершите запуск лекции."


def _delivery_failed(binding: LectureBinding | None) -> bool:
    return getattr(binding, "delivery_error", None) == "unroutable"


async def _owned_lecture_id(
    lecture_id: str,
    credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(_lecture_bearer)],
) -> int:
    if credentials is None:
        raise HTTPException(
            status_code=401, detail="Требуется войти в систему", headers={"WWW-Authenticate": "Bearer"},
        )
    try:
        numeric_id = int(lecture_id)
    except ValueError as error:
        raise HTTPException(status_code=400, detail="Некорректный ID лекции") from error
    if not lecture_id.isascii() or not lecture_id.isdecimal() or not 0 < numeric_id <= 2**63 - 1:
        raise HTTPException(status_code=400, detail="Некорректный ID лекции")

    backend_url = settings.lecture_backend_url.rstrip("/")
    client: httpx.AsyncClient = app.state.http_client
    try:
        session = await client.get(
            f"{backend_url}/api/auth/me",
            headers={"Authorization": f"Bearer {credentials.credentials}"},
            timeout=5,
        )
        if session.status_code == 401:
            raise HTTPException(
                status_code=401, detail="Требуется войти в систему", headers={"WWW-Authenticate": "Bearer"},
            )
        session.raise_for_status()
        actor = session.json()
        if actor.get("role") != "teacher" or not actor.get("isu"):
            raise HTTPException(status_code=403, detail="Управлять лекцией может её преподаватель")

        lecture = await client.get(f"{backend_url}/api/lectures/{numeric_id}", timeout=5)
        if lecture.status_code == 404:
            raise HTTPException(status_code=404, detail="Лекция с таким ID не найдена")
        lecture.raise_for_status()
        if lecture.json().get("teacher_id") != actor["isu"]:
            raise HTTPException(status_code=403, detail="Управлять лекцией может её преподаватель")
    except (httpx.HTTPError, httpx.InvalidURL, ValueError, AttributeError) as error:
        raise HTTPException(status_code=503, detail="Не удалось проверить доступ к лекции") from error
    return numeric_id


@app.post("/api/lectures/{lecture_id}/start")
async def start_lecture(
    numeric_id: Annotated[int, Depends(_owned_lecture_id)],
    req: LectureStartRequest | None = None,
) -> dict:
    lecture_id = str(numeric_id)
    async with _lecture_operation(lecture_id):
        return await _start_lecture(lecture_id, numeric_id, req or LectureStartRequest())


def _recognizer_url(action: str) -> str:
    return settings.connect_service_url.rstrip("/").rsplit("/", 1)[0] + "/" + action


async def _start_recognizer(binding: LectureBinding) -> None:
    in_amqp_url = settings.connect_service_in_amqp_url
    if urlparse(in_amqp_url).hostname in {"rabbitmq_face_tracking", "localhost", "127.0.0.1"}:
        raise HTTPException(status_code=500, detail="connect_service_in_amqp_url_not_reachable")
    response = await app.state.http_client.post(settings.connect_service_url, json={
        "lecture_id": int(binding.lecture_id), "run_id": binding.run_id,
        "in_amqp_url": in_amqp_url, "in_queue": binding.queue_name,
        "threshold": settings.connect_service_threshold, "drain_version": 1,
    })
    if response.is_error:
        raise HTTPException(status_code=502, detail=f"connect_service_error: HTTP {response.status_code}")
    data = response.json()
    if data.get("run_id") != binding.run_id or data.get("drain_version") != 1:
        raise HTTPException(status_code=502, detail="Распознаватель не подтвердил протокол завершения запуска")
    binding.drain_version = 1


async def _notify_gallery_cleanup(lecture_id: str, run_id: str) -> None:
    # The recognizer independently verifies the durable abort, including after
    # a restart. Its periodic reconciliation retries a lost notification.
    try:
        response = await app.state.http_client.post(_recognizer_url("cleanup"), timeout=3, json={
            "lecture_id": int(lecture_id), "run_id": run_id,
        })
        if response.status_code == 200 and response.json().get("run_id") == run_id:
            return
    except (httpx.HTTPError, ValueError, AttributeError):
        pass
    event("lecture_gallery_cleanup_pending", lecture_id, run_id=run_id)


async def _abort_failed_start(lecture_id: str, run_id: str) -> bool:
    url = settings.lecture_backend_url.rstrip("/")
    try:
        response = await app.state.http_client.post(f"{url}/api/service/lecture/drain/abort", timeout=3, json={
            "lecture_id": int(lecture_id), "run_id": run_id,
        })
        data = response.json()
        if response.status_code == 200 and data.get("drain_version") == 1 and data.get("state") == "interrupted":
            return True
        event("lecture_start_rollback_pending", lecture_id, run_id=run_id, status=response.status_code)
    except (httpx.HTTPError, ValueError, AttributeError) as error:
        event("lecture_start_rollback_unavailable", lecture_id, run_id=run_id, error_type=type(error).__name__)
    return False


async def _backend_drain_state(lecture_id: str, suffix: str) -> dict | None:
    try:
        url = settings.lecture_backend_url.rstrip("/")
        response = await app.state.http_client.get(
            f"{url}/api/service/lecture/{lecture_id}/{suffix}", timeout=3,
        )
        if response.status_code == 404:
            return None
        if response.status_code == 409:
            raise HTTPException(status_code=409, detail="Проверьте предыдущий запуск лекции.")
        response.raise_for_status()
        data = response.json()
        if data.get("drain_version") == 1:
            return data
    except (httpx.HTTPError, ValueError, AttributeError) as error:
        raise HTTPException(status_code=503, detail="Не удалось проверить состояние запуска. Повторите попытку.") from error
    raise HTTPException(status_code=503, detail="Backend не подтвердил протокол завершения запуска")


async def _inspect_running(
    lecture_id: str, run_id: str, *, existing: LectureBinding | None = None,
) -> tuple[LectureBinding, dict | None]:
    return await inspect_running(
        publisher, lecture_id, run_id, client=app.state.http_client,
        status_url=_recognizer_url("status"), archive_socket=settings.lecture_logging_socket,
        backend_state=_backend_drain_state, existing=existing,
    )


@app.get("/api/lectures/{lecture_id}/run-state")
async def lecture_run_state(numeric_id: Annotated[int, Depends(_owned_lecture_id)]) -> dict:
    lecture_id = str(numeric_id)
    # Do not start a consumer, recover a queue, or finish any work from this GET.
    async with _lecture_operation(lecture_id):
        snapshot = await _backend_drain_state(lecture_id, "run-state")
        unavailable = HTTPException(status_code=503, detail="Состояние запуска неизвестно. Повторите проверку.")
        if not snapshot or snapshot.get("lecture_id") != numeric_id:
            raise unavailable
        state, run_id = snapshot.get("state"), snapshot.get("run_id")
        if (state not in ("none", "running", "stopping", "cleanup_pending", "completed")
                or snapshot.get("cleanup_pending") is not (state == "cleanup_pending")
                or "run_id" not in snapshot or (state == "none") != (run_id is None)):
            raise unavailable
        if run_id is not None:
            try:
                if not isinstance(run_id, str) or str(uuid.UUID(run_id)) != run_id:
                    raise unavailable
            except ValueError:
                raise unavailable from None
        binding = publisher.lecture_binding(lecture_id)
        if binding and binding.run_id != run_id and lecture_id not in _failed_start_rollbacks:
            raise unavailable
        if state == "running" and binding and publisher.is_lecture_ending(lecture_id):
            state = "stopping"
        can_resume = bool(state == "running" and binding and binding.run_id == run_id and binding.admitted
                          and lecture_id not in _failed_start_rollbacks and lecture_id not in _stop_attempts)
        inspect_restart = (settings.profile_d and state == "running" and binding is None
                           and lecture_id not in _failed_start_rollbacks and lecture_id not in _stop_attempts
                           and lecture_id not in _archive_stops_pending)

    # Resume is a read-only inspect. Do not hold up stop if the socket is down.
    archive_unavailable = False
    if inspect_restart:
        # A GET may advertise recovery, but only an explicit same-run POST can admit frames.
        try:
            async with asyncio.timeout(3):
                await _inspect_running(lecture_id, run_id)
            can_resume = lecture_id not in _stop_attempts and lecture_id not in _archive_stops_pending
        except RecoveryError as error:
            archive_unavailable = error.reason == "archive_unavailable"
        except TimeoutError:
            can_resume = False
    elif can_resume and settings.lecture_logging_socket:
        try:
            # Only this GET needs to fit the browser's shorter status check.
            async with asyncio.timeout(3):
                await control_lecture_archive(settings.lecture_logging_socket, "resume", lecture_id, run_id=run_id)
        except (OSError, ArchiveInterrupted):
            can_resume = False
            archive_unavailable = True
        except (ValueError, RuntimeError):
            can_resume = False
        # A concurrent stop or replacement invalidates even a temporary failure hint.
        if (publisher.lecture_binding(lecture_id) is not binding or binding.run_id != run_id
                or not binding.admitted or publisher.is_lecture_ending(lecture_id)
                or lecture_id in _stop_attempts or lecture_id in _failed_start_rollbacks):
            can_resume = False
            archive_unavailable = False
    result = {"lecture_id": numeric_id, "run_id": run_id, "state": state,
              "cleanup_pending": state == "cleanup_pending", "can_resume": can_resume}
    if _delivery_failed(binding):
        result.update(can_resume=False, resume_block_reason="delivery_failed", delivery_error=binding.delivery_error)
    elif archive_unavailable:
        result["resume_block_reason"] = "archive_unavailable"
    return result


async def _request_drain(binding: LectureBinding) -> None:
    url = settings.lecture_backend_url.rstrip("/")
    response = await app.state.http_client.post(
        f"{url}/api/service/lecture/{binding.lecture_id}/runs/{binding.run_id}/drain/request", timeout=3,
    )
    if response.status_code != 204:
        raise HTTPException(status_code=503, detail="Не удалось подтвердить начало остановки. Повторите остановку.")


async def _start_lecture(lecture_id: str, numeric_id: int, req: LectureStartRequest) -> dict:
    failed_run = _failed_start_rollbacks.get(lecture_id)
    if failed_run is not None and not await _finish_failed_start_rollback(lecture_id, failed_run):
        raise HTTPException(status_code=503, detail="Очередь предыдущей попытки ещё не удалена. Повторите запуск.")
    if publisher.is_lecture_ending(lecture_id):
        raise HTTPException(status_code=409, detail="Сначала завершите предыдущий запуск лекции")
    archive_stop = _archive_stops_pending.get(lecture_id)
    if lecture_id in _stop_attempts or (archive_stop is not None and not archive_stop.closed):
        raise HTTPException(status_code=409, detail="Сначала завершите архив предыдущего запуска")
    if not req.durable or req.auto_delete or req.expires_ms is not None or req.message_ttl_ms is not None:
        raise HTTPException(status_code=422, detail="Для надёжного завершения требуется постоянная очередь без TTL")
    current = publisher.lecture_binding(lecture_id)
    if current is not None and "expected_run_id" in req.model_fields_set and req.expected_run_id != current.run_id:
        raise HTTPException(status_code=409, detail="Запуск лекции уже изменился")
    if _delivery_failed(current):
        raise HTTPException(status_code=503, detail=_DELIVERY_FAILED_MESSAGE)
    recover = req.expected_run_id is not None if current is None else current.recovered is True
    if settings.profile_d and recover:
        if archive_stop is not None:
            raise HTTPException(status_code=409, detail="Запуск лекции уже завершён")
        try:
            # A second tab or a lost POST response must not start another
            # recognizer or replace a run with outstanding confirms.
            run_id = current.run_id if current else req.expected_run_id
            recovered, archive = await _inspect_running(lecture_id, run_id, existing=current)
            if current is None:
                publisher.admit_recovered(recovered)
        except RecoveryError as error:
            event("lecture_recovery_blocked", lecture_id, reason=error.reason)
            if error.reason == "run_changed":
                raise HTTPException(status_code=409, detail="Запуск лекции уже изменился") from error
            raise HTTPException(status_code=503, detail="Не удалось подтвердить активный запуск лекции.") from error
        except ValueError as error:
            raise HTTPException(status_code=409, detail="Запуск лекции уже изменился") from error
        return _start_response(recovered, archive, probe_sent=False, camera_warning=None, resumed=True)
    if current is None and req.expected_run_id is not None:
        raise HTTPException(status_code=409, detail="Запуск лекции уже изменился")
    starting_new_run = current is None
    if starting_new_run:
        pending = await _backend_drain_state(lecture_id, "drain/active")
        if pending is None or "run_id" not in pending:
            raise HTTPException(status_code=503, detail="Backend не подтвердил протокол завершения запуска")
        if pending["run_id"] is not None:
            raise HTTPException(status_code=409, detail="Сначала завершите предыдущий запуск лекции")
        if archive_stop is not None:
            # The backend may have committed the cleanup and lost the reply.
            # Only a positive statement about this exact run releases the fence.
            state = await _backend_drain_state(lecture_id, f"runs/{archive_stop.run_id}/drain")
            if not state or state.get("completed") is not True or state.get("cleanup_pending") is not False:
                raise HTTPException(status_code=503, detail="Закрытие архива пока не подтверждено.")
            _archive_stops_pending.pop(lecture_id, None)
    # The archive, publisher and recognizer share a key before any side effects.
    # Reattachment is read-only and can never compensate an existing run.
    run_id = str(uuid.uuid4()) if starting_new_run else current.run_id
    try:
        archive = await control_lecture_archive(
            settings.lecture_logging_socket, "start" if starting_new_run else "resume", lecture_id, run_id=run_id,
        )
    except Exception as e:
        if str(e) == "deployment_in_progress":
            raise HTTPException(status_code=503, detail="Сервисы обновляются. Повторите запуск позже.") from e
        event("lecture_archive_start_failed", lecture_id, error_type=type(e).__name__)
        raise HTTPException(status_code=503, detail="lecture_archive_start_failed") from e
    if starting_new_run:
        tracker.reset()
    try:
        binding = await publisher.start_lecture(
            lecture_id,
            run_id=run_id,
            durable=req.durable,
            auto_delete=req.auto_delete,
            expires_ms=req.expires_ms,
            message_ttl_ms=req.message_ttl_ms,
            admitted=False,
        )
    except (Exception, asyncio.CancelledError):
        if starting_new_run:
            await _stop_archive_after_failed_start(lecture_id, run_id)
        raise

    try:
        await _start_recognizer(binding)
        if starting_new_run and archive and archive.get("state") == "reserved":
            try:
                await control_lecture_archive(settings.lecture_logging_socket, "activate", lecture_id,
                                              run_id=run_id, session_id=archive["session_id"])
            except Exception as error:
                event("lecture_archive_activation_failed", lecture_id, run_id=run_id, error_type=type(error).__name__)
                raise HTTPException(status_code=503, detail="lecture_archive_start_failed") from error
    except (Exception, asyncio.CancelledError) as e:
        if starting_new_run:
            _failed_start_rollbacks[lecture_id] = binding.run_id
            publisher.begin_end_lecture(lecture_id, binding.run_id)
            await _finish_failed_start_rollback(lecture_id, binding.run_id)
        if isinstance(e, (HTTPException, asyncio.CancelledError)):
            raise
        raise HTTPException(status_code=502, detail=f"connect_service_error: {type(e).__name__}") from e
    if _delivery_failed(binding):
        raise HTTPException(status_code=503, detail=_DELIVERY_FAILED_MESSAGE)
    binding.admitted = True

    probe_sent = False
    camera_warning = None
    if not settings.profile_d or camera.enabled():
        try:
            frame, ts = await _wait_for_camera_frame(timeout_seconds=settings.lecture_start_ready_timeout_seconds)
            jpeg = camera.encode_jpeg(frame, settings.jpeg_quality_crops)
            await publisher.publish_face_jpeg(lecture_id, jpeg, metadata={
                "type": "probe", "ts": ts, "camera_source": "server", "lecture_id": lecture_id,
            }, run_id=binding.run_id)
            probe_sent = True
        except Exception as error:
            if _delivery_failed(binding):
                raise HTTPException(status_code=503, detail=_DELIVERY_FAILED_MESSAGE) from error
            camera_warning = f"camera_not_ready: {type(error).__name__}"

    event("lecture_started", lecture_id, probe_sent=probe_sent, run_id=binding.run_id,
          archive_session_id=archive["session_id"] if archive else None)
    return _start_response(binding, archive, probe_sent=probe_sent, camera_warning=camera_warning)


def _start_response(binding: LectureBinding, archive: dict | None, *, probe_sent: bool,
                    camera_warning: str | None, resumed: bool = False) -> dict:
    return {
        "ok": True,
        "lecture_id": binding.lecture_id,
        **({"resumed": True} if resumed else {}),
        "run_id": binding.run_id,
        "queue": binding.queue_name,
        "routing_key": binding.routing_key,
        "notified_external_service": not resumed,
        "probe_sent": probe_sent,
        "camera_ready": probe_sent,
        "camera_source": _normalize_source_value(camera.source),
        "warning": camera_warning,
        "archive_session_id": archive["session_id"] if archive else None,
    }


@app.post("/api/lectures/{lecture_id}/end")
async def end_lecture(
    numeric_id: Annotated[int, Depends(_owned_lecture_id)],
    req: LectureEndRequest | None = None,
) -> dict:
    lecture_id = str(numeric_id)
    req = req or LectureEndRequest()
    async with _lecture_operation(lecture_id):
        binding = publisher.lecture_binding(lecture_id)
        if binding is not None and (req.run_id not in {None, binding.run_id} or
                                    (getattr(binding, "drain_version", 0) == 1 and req.run_id is None)):
            raise HTTPException(status_code=409, detail="Запуск лекции уже изменился")
        pending = _stop_attempts.get(lecture_id)
        if pending is None:
            if binding is not None and getattr(binding, "drain_version", 0) == 1:
                publisher.begin_end_lecture(lecture_id, binding.run_id)
            attempt = asyncio.create_task(_stop_with_deadline(lecture_id, req))
            pending = (req.run_id, attempt)
            _stop_attempts[lecture_id] = pending

            def finished(task: asyncio.Task) -> None:
                if _stop_attempts.get(lecture_id) is pending:
                    del _stop_attempts[lecture_id]
                if not task.cancelled():
                    task.exception()

            attempt.add_done_callback(finished)
        elif pending[0] != req.run_id:
            raise HTTPException(status_code=409, detail="Запуск лекции уже изменился")
    return await asyncio.shield(pending[1])


async def _stop_with_deadline(lecture_id: str, req: LectureEndRequest) -> dict:
    started = asyncio.get_running_loop().time()
    try:
        async with asyncio.timeout(settings.lecture_drain_timeout_seconds):
            return await _end_lecture(lecture_id, req)
    except TimeoutError as error:
        binding = publisher.lecture_binding(lecture_id)
        event("lecture_drain_timed_out", lecture_id, run_id=req.run_id,
              elapsed_seconds=round(asyncio.get_running_loop().time() - started, 3),
              publisher_inflight=len(binding.inflight) if binding else 0,
              input_sealed=binding.sealed if binding else None,
              recognizer=binding.drain_progress if binding else None)
        raise HTTPException(status_code=503, detail="Завершение ещё не подтверждено. Повторите остановку.") from error


async def _wait_for_recognizer_drain(binding: LectureBinding) -> None:
    restarted = False
    while True:
        response = await app.state.http_client.post(_recognizer_url("drain"), json={
            "lecture_id": int(binding.lecture_id), "run_id": binding.run_id,
        }, timeout=3)
        if response.status_code == 404 and not restarted:
            await _start_recognizer(binding)
            restarted = True
            continue
        data = response.json()
        if response.status_code == 200 and (
            data.get("run_id") == binding.run_id and data.get("drain_version") == 1 and data.get("completed") is True
        ):
            return
        if response.status_code != 202:
            event("lecture_drain_failed", binding.lecture_id, run_id=binding.run_id,
                  recognizer_status=response.status_code,
                  input_queue_missing=data.get("detail") == "input_queue_missing")
            raise HTTPException(status_code=503, detail="Распознаватель не подтвердил завершение. Повторите остановку.")
        # Only the explicit, run-scoped acknowledgement can end the wait.
        progress = {key: data.get(key) for key in
                    ("stage", "ready_deliveries", "pending_deliveries", "pending_observations", "last_error")}
        if progress != binding.drain_progress:
            binding.drain_progress = progress
            event("lecture_drain_waiting", binding.lecture_id, run_id=binding.run_id, **progress)
        await asyncio.sleep(.2)


async def _end_lecture(lecture_id: str, req: LectureEndRequest) -> dict:
    failed_run = _failed_start_rollbacks.get(lecture_id)
    if failed_run is not None:
        if req.run_id != failed_run:
            raise HTTPException(status_code=409, detail="Запуск лекции уже изменился")
        if not await _finish_failed_start_rollback(lecture_id, failed_run):
            raise HTTPException(status_code=503, detail="Откат предыдущей попытки ещё не завершён.")
        return {"ok": True, "lecture_id": lecture_id, "run_id": failed_run, "deleted": True}
    binding = publisher.lecture_binding(lecture_id)
    if binding is not None and getattr(binding, "drain_version", 0) == 1:
        return await _drain_lecture(binding, req)
    pending = _archive_stops_pending.get(lecture_id)
    if pending is not None and pending.run_id == req.run_id:
        return await _finish_drained_archive(lecture_id, pending)
    if binding is None:
        try:
            run_id = str(uuid.UUID(req.run_id or ""))
        except ValueError:
            raise HTTPException(status_code=409, detail="Не удалось определить запуск лекции") from None
        state = await _backend_drain_state(lecture_id, f"runs/{run_id}/drain")
        if state is None:
            raise HTTPException(status_code=409, detail="Запуск лекции уже изменился")
        if state.get("completed") is True and state.get("cleanup_pending") is False:
            return {"ok": True, "lecture_id": lecture_id, "run_id": run_id, "deleted": False,
                    "archive_session_id": None, "archive_error": None}
        active = await _backend_drain_state(lecture_id, "drain/active")
        if active is None or active.get("run_id") not in {None, run_id}:
            raise HTTPException(status_code=409, detail="Запуск лекции уже изменился")
        binding = await publisher.recover_ending(lecture_id, run_id)
        return await _drain_lecture(binding, req, already_completed=state.get("completed") is True)
    return await _end_legacy_lecture(lecture_id, req)


async def _drain_lecture(
    binding: LectureBinding, req: LectureEndRequest, *, already_completed: bool = False,
) -> dict:
    lecture_id = binding.lecture_id
    if req.run_id != binding.run_id:
        raise HTTPException(status_code=409, detail="Запуск лекции уже изменился")
    publisher.begin_end_lecture(lecture_id, binding.run_id)
    event("lecture_drain_requested", lecture_id, run_id=binding.run_id,
          publications=dict(binding.publish_counts), publisher_inflight=len(binding.inflight))
    for queue in tuple(_crop_queues.get((lecture_id, binding.run_id), ())):
        queue.stop_accepting()
    try:
        if not (already_completed or binding.processing_completed):
            await _request_drain(binding)
            await publisher.seal_run(binding)
            await _wait_for_recognizer_drain(binding)
        binding.processing_completed = True
        if not await publisher.end_lecture(lecture_id, if_unused=True, if_empty=True, run_id=binding.run_id):
            raise HTTPException(status_code=503, detail="RabbitMQ пока не подтвердил удаление очереди. Повторите остановку.")
    except HTTPException:
        raise
    except ChannelNotFoundEntity as error:
        event("tracking_input_queue_missing", lecture_id, run_id=binding.run_id)
        raise HTTPException(status_code=503, detail="Входная очередь отсутствует. Завершение не подтверждено.") from error
    except Exception as error:
        event("lecture_stop_failed", lecture_id, run_id=binding.run_id, error_type=type(error).__name__)
        raise HTTPException(status_code=503, detail="Не удалось подтвердить остановку. Повторите попытку.") from error

    pending = _archive_stops_pending[lecture_id] = _ArchiveStop(binding.run_id)
    _early_budgets.pop((lecture_id, binding.run_id), None)
    event("lecture_stopped", lecture_id, run_id=binding.run_id, deleted=True)
    return await _finish_drained_archive(lecture_id, pending)


async def _finish_drained_archive(lecture_id: str, pending: _ArchiveStop) -> dict:
    run_id = pending.run_id
    if not pending.closed:
        try:
            archive = await control_lecture_archive(settings.lecture_logging_socket, "stop", lecture_id, run_id=run_id)
        except Exception as error:
            event("lecture_archive_stop_failed", lecture_id, run_id=run_id, error_type=type(error).__name__)
            raise HTTPException(status_code=503, detail="Распознавание завершено. Повторите остановку для закрытия архива.") from error
        pending.session_id = archive["session_id"] if archive else None
        pending.closed = True
    try:
        await _confirm_archive_closed(lecture_id, run_id)
    except (httpx.HTTPError, ValueError, AttributeError) as error:
        event("lecture_cleanup_unconfirmed", lecture_id, run_id=run_id, error_type=type(error).__name__)
        raise HTTPException(status_code=503, detail="Закрытие архива пока не подтверждено. Повторите остановку.") from error
    _archive_stops_pending.pop(lecture_id, None)
    return {"ok": True, "lecture_id": lecture_id, "run_id": run_id, "deleted": True,
            "archive_session_id": pending.session_id, "archive_error": None}


async def _confirm_archive_closed(lecture_id: str, run_id: str) -> None:
    url = settings.lecture_backend_url.rstrip("/")
    response = await app.state.http_client.post(f"{url}/api/service/lecture/drain/cleanup", timeout=3, json={
        "lecture_id": int(lecture_id), "run_id": run_id,
    })
    response.raise_for_status()
    data = response.json()
    if data.get("drain_version") != 1 or data.get("cleanup_pending") is not False:
        raise ValueError("archive cleanup not confirmed")


async def _end_legacy_lecture(lecture_id: str, req: LectureEndRequest) -> dict:
    try:
        binding = publisher.begin_end_lecture(lecture_id, req.run_id)
        if binding is not None:
            queues = list(_crop_queues.get((lecture_id, binding.run_id), ()))
            await asyncio.gather(*(queue.close() for queue in queues))
        deleted = await publisher.end_lecture(
            lecture_id, if_unused=req.if_unused, if_empty=req.if_empty, run_id=req.run_id,
        )
    except ValueError as e:
        raise HTTPException(status_code=409, detail="Запуск лекции уже изменился") from e
    except Exception as e:
        event("lecture_stop_failed", lecture_id, error_type=type(e).__name__)
        raise HTTPException(status_code=503, detail="Повторите остановку лекции") from e
    if binding is not None and not deleted:
        raise HTTPException(status_code=503, detail="RabbitMQ пока не подтвердил удаление очереди. Повторите остановку лекции")
    if binding is not None:
        _early_budgets.pop((lecture_id, binding.run_id), None)
    event("lecture_stopped", lecture_id, deleted=deleted)
    archive_error = None
    try:
        archive = await control_lecture_archive(settings.lecture_logging_socket, "stop", lecture_id,
                                                run_id=binding.run_id if binding else req.run_id)
    except Exception as e:
        event("lecture_archive_stop_failed", lecture_id, error_type=type(e).__name__)
        archive = None
        archive_error = "lecture_archive_stop_failed"
    _failed_start_rollbacks.pop(lecture_id, None)
    return {"ok": True, "lecture_id": lecture_id, "deleted": deleted,
            "archive_session_id": archive["session_id"] if archive else None, "archive_error": archive_error}


# ──────────────────────────────────────────────
# Face publishing logic
# ──────────────────────────────────────────────

async def publish_current_faces(lecture_id: str) -> dict:
    binding = publisher.lecture_binding(lecture_id)
    if binding is None or not binding.admitted or publisher.is_lecture_ending(lecture_id):
        return {"published": 0, "error": "lecture_not_started", "lecture_id": lecture_id}
    frame, _, ts = camera.snapshot()
    if frame is None:
        return {"published": 0, "error": "no_frame_yet", "lecture_id": lecture_id}

    faces = await asyncio.to_thread(_detect_faces, frame)
    if publisher.lecture_binding(lecture_id) is not binding or publisher.is_lecture_ending(lecture_id):
        return {"published": 0, "error": "lecture_run_changed", "lecture_id": lecture_id}

    if len(faces) == 0:
        return {"published": 0, "faces": 0, "ts": ts, "lecture_id": lecture_id}

    # Трекинг: фильтруем лица, которые недавно публиковались.
    if settings.tracker_enabled and getattr(settings, "publish_mode", "faces") != "frame":
        tracked = tracker.update(faces, ts=ts)
        face_indices_to_publish = [i for i, tf in enumerate(tracked) if tf.should_publish]
        track_ids_published = [tracked[i].track_id for i in face_indices_to_publish]
        if not face_indices_to_publish:
            return {
                "published": 0,
                "faces": len(faces),
                "tracked": len(tracked),
                "ts": ts,
                "lecture_id": lecture_id,
                "skipped_by_tracker": True,
            }
        faces = [faces[i] for i in face_indices_to_publish]
    else:
        track_ids_published = []

    # TEST MODE: публикуем полный кадр
    if getattr(settings, "publish_mode", "faces") == "frame":
        h, w = frame.shape[:2]
        jpeg = camera.encode_jpeg(frame, settings.jpeg_quality_crops)

        metadata = {
            "type": "full_frame",
            "ts": ts,
            "camera_source": "server",
            "lecture_id": lecture_id,
            "idx": 0,
            "bbox": [0, 0, w, h],
            "faces_bboxes": [[f.x, f.y, f.w, f.h] for f in faces],
            "faces": len(faces),
            "frame_wh": [w, h],
        }

        await publisher.publish_face_jpeg(lecture_id, jpeg, metadata=metadata, run_id=binding.run_id)
        return {"published": 1, "faces": len(faces), "ts": ts, "lecture_id": lecture_id, "mode": "frame"}

    # DEFAULT MODE: кропы лиц
    crops = detector.crop_faces(
        frame,
        faces,
        pad_x_ratio=settings.face_pad_x_ratio,
        pad_y_ratio=settings.face_pad_y_ratio,
        top_extra_ratio=settings.face_top_extra_ratio,
        bottom_extra_ratio=settings.face_bottom_extra_ratio,
        make_square=settings.face_crop_make_square,
    )

    h_frame, w_frame = frame.shape[:2]
    published = 0

    for idx, fc in enumerate(crops):
        crop = fc.image
        h_crop, w_crop = crop.shape[:2]

        jpeg = camera.encode_jpeg(crop, settings.jpeg_quality_crops)

        metadata = {
            "type": "face_head_crop",
            "ts": ts,
            "camera_source": "server",
            "idx": idx,
            "lecture_id": lecture_id,
            "bbox": [0, 0, w_crop, h_crop],
            "face_bbox": [fc.face_in_crop.x, fc.face_in_crop.y, fc.face_in_crop.w, fc.face_in_crop.h],
            "original_bbox": [fc.face.x, fc.face.y, fc.face.w, fc.face.h],
            "crop_bbox": [fc.crop_box.x, fc.crop_box.y, fc.crop_box.w, fc.crop_box.h],
            "frame_wh": [w_frame, h_frame],
            "crop_wh": [w_crop, h_crop],
        }
        if track_ids_published:
            metadata["track_id"] = track_ids_published[idx]

        await publisher.publish_face_jpeg(lecture_id, jpeg, metadata=metadata, run_id=binding.run_id)
        published += 1

    if track_ids_published:
        tracker.mark_published(track_ids_published, ts=ts)
    return {"published": published, "faces": len(faces), "ts": ts, "lecture_id": lecture_id, "mode": "faces"}


# ──────────────────────────────────────────────
# WebSocket stream
# ──────────────────────────────────────────────

_MAX_FRAME_AGE = 1.0


def _p95(values: deque[float]) -> float | None:
    return sorted(values)[math.ceil(len(values) * .95) - 1] if values else None


@dataclass
class _StreamHealth:
    queue: CropQueue | None
    started: float = field(default_factory=lambda: monotonic())
    last_frame: float | None = None
    last_result: float | None = None
    stale_frames: int = 0
    decode_errors: int = 0

    def stalled(self) -> bool:
        return monotonic() - (self.last_frame if self.last_frame is not None else self.started) >= 3

    def snapshot(self) -> dict:
        now = monotonic()
        return {
            "last_frame_age_ms": round((now - self.last_frame) * 1000) if self.last_frame is not None else None,
            "last_result_age_ms": round((now - self.last_result) * 1000) if self.last_result is not None else None,
            "stalled": self.stalled(),
            "stale_frames": self.stale_frames, "decode_errors": self.decode_errors,
            "crop_queue": self.queue.telemetry(expire=False) if self.queue else None,
        }


_stream_health: dict[tuple[str, str, str], _StreamHealth] = {}


@app.get("/api/lectures/{lecture_id}/stream-health")
async def lecture_stream_health(numeric_id: Annotated[int, Depends(_owned_lecture_id)]) -> dict:
    lecture_id = str(numeric_id)
    binding = publisher.lecture_binding(lecture_id)
    if _delivery_failed(binding):
        return {"lecture_id": numeric_id, "run_id": binding.run_id, "profile": settings.tracking_profile,
                "streams": [], "delivery_error": binding.delivery_error}
    run_id = binding.run_id if binding and binding.admitted else None
    streams = [{"stream_id": sid, **health.snapshot()}
               for (lid, rid, sid), health in _stream_health.items() if lid == lecture_id and rid == run_id]
    return {"lecture_id": numeric_id, "run_id": run_id, "profile": settings.tracking_profile, "streams": streams}


@dataclass(frozen=True)
class _BrowserFrame:
    image: np.ndarray
    ts: float
    sequence: int
    input_sequence: int
    received_at: float


@dataclass(frozen=True)
class _BrowserDetection:
    frame: _BrowserFrame
    faces: list[FaceBox]
    tracked_faces: list[TrackedFace]


@app.websocket("/ws/stream")
async def ws_stream(ws: WebSocket) -> None:
    lecture_id = ws.query_params.get("lecture_id")
    await ws.accept()

    if not lecture_id:
        await ws.send_text(json.dumps({"type": "error", "error": "lecture_id_required"}))
        await ws.close(code=1008)
        return

    binding = publisher.lecture_binding(lecture_id)
    requested_run = ws.query_params.get("run_id")

    async def close_delivery_failure() -> None:
        await ws.send_json({"type": "error", "error": "delivery_failed", "delivery_error": binding.delivery_error,
                            "lecture_id": lecture_id, "run_id": binding.run_id})
        await ws.close(code=1008, reason=_DELIVERY_FAILED_MESSAGE)

    if _delivery_failed(binding) and requested_run in (None, binding.run_id):
        await close_delivery_failure()
        return
    if (binding is None or not binding.admitted or publisher.is_lecture_ending(lecture_id)
            or (requested_run is not None and binding.run_id != requested_run)):
        await ws.send_text(json.dumps({"type": "error", "error": "lecture_not_started", "lecture_id": lecture_id}))
        await ws.close(code=1008)
        return

    def run_accepts_frames() -> bool:
        current = publisher.lecture_binding(lecture_id)
        return current is binding and binding.admitted and not publisher.is_lecture_ending(lecture_id)

    stream_id = uuid.uuid4().hex[:12]
    profile_d = settings.profile_d
    event("camera_stream_opened", lecture_id, run_id=binding.run_id, stream_id=stream_id,
          profile=settings.tracking_profile)
    publish_full_frame = settings.publish_mode == "frame"
    frame_tracker = IoUTracker(
        iou_threshold=settings.tracker_iou_threshold,
        republish_interval=settings.tracker_republish_interval,
        max_age=settings.tracker_max_age,
        fallback_max_age=0.6,
        profile_d=profile_d,
    )
    # Display IDs remain available when publication filtering is disabled.
    stream_tracker = frame_tracker if settings.tracker_enabled and not publish_full_frame else None

    crop_queue = CropQueue(
        lecture_id=lecture_id, run_id=binding.run_id, publisher=publisher, tracker=frame_tracker,
        encode=lambda pixels: camera.encode_jpeg(pixels, settings.jpeg_quality_crops),
        budget=_early_budgets.setdefault((lecture_id, binding.run_id), EarlyAttemptBudget()),
        clock=lambda: time.time(), profile_d=profile_d, max_age=_MAX_FRAME_AGE,
    ) if stream_tracker is not None else None
    queue_key = (lecture_id, binding.run_id)
    if crop_queue is not None:
        _crop_queues.setdefault(queue_key, set()).add(crop_queue)
    replies: set[asyncio.Task] = set()
    send_lock = asyncio.Lock()

    def reply_finished(task):
        replies.discard(task)
        if not task.cancelled():
            task.exception()  # A socket may disconnect while a publication completes.

    async def send(payload: dict) -> None:
        try:
            async with send_lock:
                await ws.send_text(json.dumps(payload))
        except RuntimeError as error:
            # Older ASGI servers report a send racing with close as RuntimeError.
            if str(error).startswith("Unexpected ASGI message 'websocket.send', after sending 'websocket.close'"):
                raise WebSocketDisconnect(code=1006) from error
            raise

    stats = {"frames_received": 0, "bytes_received": 0, "frames_processed": 0, "stale_frames": 0,
             "frames_dropped": 0, "detect_passes": 0, "faces_detected": 0,
             "frames_without_face": 0, "binary_messages_received": 0, "binary_bytes_received": 0,
             "frames_decoded": 0, "decode_errors": 0, "decode_ms_total": 0.0, "decode_ms_max": 0.0,
             "detection_ms_total": 0.0, "detection_ms_max": 0.0, "detection_cancelled": 0, "detection_errors": 0,
             "camera_motion_samples": 0, "camera_motion_ms_total": 0.0, "camera_motion_ms_max": 0.0,
             "full_frame_frames": 0, "full_frame_faces": 0, "full_frame_empty_frames": 0,
             "tile_frames": 0, "tile_only_frames": 0, "tile_empty_frames": 0,
             "tile_candidates": 0, "tile_rejected_small": 0, "duplicates_merged": 0,
             "roi_attempts": 0, "roi_accepted": 0, "roi_rejected": 0,
             "roi_skipped_tiles": 0, "roi_skipped_no_recent_track": 0,
             "roi_skipped_no_missing_track": 0, "roi_skipped_disabled": 0,
             "model_passes": 0, "far_region_frames": 0, "far_region_passes": 0,
             "far_region_candidates": 0, "far_region_faces": 0, "far_region_0_faces": 0,
             "far_region_1_faces": 0, "far_region_ms_total": 0.0,
             "browser_region_passes": 0, "browser_region_candidates": 0,
             "browser_region_rejected_small": 0, "browser_region_internal_duplicates": 0,
             "browser_region_faces": 0, "browser_region_duplicates": 0,
             "browser_region_center_rejected": 0, "browser_region_ms_total": 0.0}
    totals = dict(stats)
    stream_started = asyncio.get_running_loop().time()
    window_started = stream_started
    detection_durations: deque[float] = deque(maxlen=1024)
    detector_waits: deque[float] = deque(maxlen=1024)
    result_durations: deque[float] = deque(maxlen=1024)
    health = _StreamHealth(crop_queue)

    def count(**values: int | float) -> None:
        for key, value in values.items():
            for counters in (stats, totals):
                counters[key] = max(counters.get(key, 0), value) if key.endswith("_max") else counters.get(key, 0) + value

    def log_frame_counts(*, final: bool = False) -> None:
        nonlocal window_started
        now = asyncio.get_running_loop().time()
        event("camera_frame_counts", lecture_id, run_id=binding.run_id, stream_id=stream_id,
              window_seconds=round(now - window_started, 3), final_window=final,
              stream_uptime_seconds=round(now - stream_started, 3),
              frame_wh=[browser_frame.image.shape[1], browser_frame.image.shape[0]] if browser_frame is not None else None,
              detection_ms_p95=_p95(detection_durations), detector_wait_ms_p95=_p95(detector_waits),
              receive_to_result_ms_p95=_p95(result_durations), stalled=health.stalled(),
              crop_queue=crop_queue.telemetry() if crop_queue else None, **stats)
        if not final:
            detection_durations.clear()
            detector_waits.clear()
            result_durations.clear()
            stats.update({key: 0 for key in stats})
            window_started = now

    browser_frame: _BrowserFrame | None = None  # Latest decoded JPEG, replaced by receiver.
    last_started_sequence = 0
    manual_requests: deque[int] = deque()
    work_ready = asyncio.Event()

    # Full-frame and untracked publishing bypass CropQueue. Remember an
    # uncertain hand-off until the next frame so recognize_now cannot replay it.
    direct_unknown: tuple[int, dict] | None = None

    async def _publish_detected_frame(detection: _BrowserDetection) -> dict:
        frame = detection.frame
        if direct_unknown is not None and direct_unknown[0] == frame.sequence:
            return direct_unknown[1]
        faces = detection.faces
        result = {"published": 0, "faces": len(faces), "ts": frame.ts, "lecture_id": lecture_id}
        if not faces:
            return result

        async def publish_direct(jpeg, metadata, mode, confirmed):
            nonlocal direct_unknown
            if profile_d and monotonic() - frame.received_at >= _MAX_FRAME_AGE:
                return {**result, "published": confirmed, "status": "expired", "mode": mode}
            try:
                await publisher.publish_face_jpeg(lecture_id, jpeg, metadata=metadata, run_id=binding.run_id)
            except Exception as exc:
                if not profile_d or not publication_unknown(exc):
                    raise
                partial = {**result, "published": confirmed, "status": "publish_unknown", "mode": mode}
                direct_unknown = (frame.sequence, partial)
                return partial

        h_frame, w_frame = frame.image.shape[:2]
        frame_metadata = {
            "ts": frame.ts,
            "camera_source": "browser",
            "stream_id": stream_id,
            "frame_sequence": frame.sequence,
            "lecture_id": lecture_id,
            "frame_wh": [w_frame, h_frame],
        }
        if publish_full_frame:
            jpeg = camera.encode_jpeg(frame.image, settings.jpeg_quality_crops)
            metadata = {
                **frame_metadata,
                "type": "full_frame",
                "idx": 0,
                "bbox": [0, 0, w_frame, h_frame],
                "faces_bboxes": [[f.x, f.y, f.w, f.h] for f in faces],
                "faces": len(faces),
            }
            partial = await publish_direct(jpeg, metadata, "frame", 0)
            return partial or {**result, "published": 1, "mode": "frame"}

        candidates: list[tuple[FaceBox, int | None]]
        if stream_tracker is not None:
            candidates = [
                (tracked.face, tracked.track_id)
                for tracked in detection.tracked_faces
                if stream_tracker.can_publish(tracked.track_id)
            ]
            if not candidates:
                return {**result, "tracked": len(detection.tracked_faces), "skipped_by_tracker": True}
        else:
            candidates = [(face, None) for face in faces]

        published = 0
        for face, track_id in candidates:
            crops = detector.crop_faces(
                frame.image, [face],
                pad_x_ratio=settings.face_pad_x_ratio,
                pad_y_ratio=settings.face_pad_y_ratio,
                top_extra_ratio=settings.face_top_extra_ratio,
                bottom_extra_ratio=settings.face_bottom_extra_ratio,
                make_square=settings.face_crop_make_square,
            )
            if not crops:
                continue
            fc = crops[0]
            crop = fc.image
            h_crop, w_crop = crop.shape[:2]
            jpeg = camera.encode_jpeg(crop, settings.jpeg_quality_crops)
            metadata = {
                **frame_metadata,
                "type": "face_head_crop",
                "idx": published,
                "bbox": [0, 0, w_crop, h_crop],
                "face_bbox": [fc.face_in_crop.x, fc.face_in_crop.y, fc.face_in_crop.w, fc.face_in_crop.h],
                "original_bbox": [fc.face.x, fc.face.y, fc.face.w, fc.face.h],
                "crop_bbox": [fc.crop_box.x, fc.crop_box.y, fc.crop_box.w, fc.crop_box.h],
                "crop_wh": [w_crop, h_crop],
            }
            if track_id is not None:
                metadata["track_id"] = track_id
            partial = await publish_direct(jpeg, metadata, "faces", published)
            if partial:
                return partial
            if stream_tracker is not None and track_id is not None:
                stream_tracker.mark_published([track_id])
            published += 1
        return {**result, "published": published, "faces": len(candidates), "mode": "faces"}

    def crop_decision(detection: _BrowserDetection, fresh: bool, reasons: Counter, *, manual=False):
        # Aggregate in normal operation. A diagnostic run also maps decoded frames
        # to binary input numbers (invalid JPEGs only advance the latter).
        if not reasons:
            reasons["no_tracks"] = 1
        values = {f"crop_{key}": value for key, value in reasons.items()}
        count(**values)
        if settings.browser_crop_diagnostics:
            frame = detection.frame
            reason = next(iter(reasons)) if len(reasons) == 1 else "mixed"
            values.setdefault("crop_submitted", 0)
            event("crop_frame", lecture_id, run_id=binding.run_id, stream_id=stream_id,
                  frame_sequence=frame.sequence, input_sequence=frame.input_sequence,
                  fresh_frame=fresh, manual=manual, tracks=len(detection.tracked_faces), faces=len(detection.faces),
                  reason=reason, **values)

    def queue_crops(detection: _BrowserDetection, manual: bool, fresh: bool):
        frame = detection.frame
        h_frame, w_frame = frame.image.shape[:2]
        futures = []
        decisions = Counter()
        for tracked in detection.tracked_faces:
            key = (tracked.track_id, frame.sequence)
            previous = crop_queue.history.get(key)
            if previous is None and not stream_tracker.can_publish(
                    tracked.track_id, ts=time.time(), frame_sequence=frame.sequence):
                decisions["tracker_blocked"] += 1
                continue
            crops = detector.crop_faces(
                frame.image, [tracked.face], pad_x_ratio=settings.face_pad_x_ratio,
                pad_y_ratio=settings.face_pad_y_ratio, top_extra_ratio=settings.face_top_extra_ratio,
                bottom_extra_ratio=settings.face_bottom_extra_ratio, make_square=settings.face_crop_make_square,
            )
            if not crops:
                decisions["empty_crop"] += 1
                continue
            fc = crops[0]
            h_crop, w_crop = fc.image.shape[:2]
            metadata = {
                "ts": frame.ts, "camera_source": "browser", "stream_id": stream_id,
                "frame_sequence": frame.sequence, "lecture_id": lecture_id, "run_id": binding.run_id,
                "frame_wh": [w_frame, h_frame], "track_id": tracked.track_id,
                "type": "face_head_crop", "idx": len(futures), "bbox": [0, 0, w_crop, h_crop],
                "face_bbox": [fc.face_in_crop.x, fc.face_in_crop.y, fc.face_in_crop.w, fc.face_in_crop.h],
                "original_bbox": [fc.face.x, fc.face.y, fc.face.w, fc.face.h],
                "crop_bbox": [fc.crop_box.x, fc.crop_box.y, fc.crop_box.w, fc.crop_box.h],
                "crop_wh": [w_crop, h_crop],
            }
            quality = face_quality(frame.image, tracked.face) if profile_d and not manual and previous is None else 0.0
            future = crop_queue.submit(fc.image, metadata, track_id=tracked.track_id,
                                       sequence=frame.sequence, manual=manual, quality=quality,
                                       frame_received_at=frame.received_at)
            futures.append(future)
            # submit may expire "previous" before deduplicating. Compare the returned
            # future to distinguish a promoted/reused work item from a new request.
            if previous is not None and previous.done is future:
                decisions["already_counted"] += 1
            elif future.done():
                decisions["queue_" + future.result()] += 1
            else:
                decisions["submitted"] += 1
        crop_decision(detection, fresh, decisions, manual=manual)
        result = {"published": 0, "faces": len(futures), "ts": frame.ts,
                  "lecture_id": lecture_id, "mode": "faces"}
        if not futures and detection.faces:
            result["skipped_by_tracker"] = True
        return result, futures

    async def reply_to_crops(result, futures, auto_due, manual_replies):
        try:
            statuses = await asyncio.wait_for(
                asyncio.gather(*(asyncio.shield(future) for future in futures)), timeout=2.0,
            )
            result = {**result, "published": statuses.count("confirmed")}
            if any(status != "confirmed" for status in statuses):
                result["statuses"] = statuses
            if profile_d and "expired" in statuses:
                result["status"] = "expired"
            error = "publish_failed" if "publish_failed" in statuses else None
        except TimeoutError:
            result = {**result, "published": sum(f.done() and f.result() == "confirmed" for f in futures),
                      "status": "timeout", "pending": sum(not f.done() for f in futures)}
            error = None
        if auto_due:
            await send({"type": "auto_publish", "data": result})
        for _ in range(manual_replies):
            await send({"type": "error", "error": error, "data": result} if error else
                       {"type": "recognize_result", "data": result})

    async def processor() -> None:
        """Process the latest JPEG and publish from its cached detections."""
        nonlocal last_started_sequence
        loop = asyncio.get_running_loop()
        last_auto_publish = float("-inf")
        last_face_count = 0
        detection: _BrowserDetection | None = None
        roi_after_id = 0
        processed_frame_number = 0
        region = settings.browser_detect_region
        window = BrowserRegion(region) if region is not None and settings.browser_detect_follow_camera else None
        send_shift = settings.browser_camera_shift_enabled
        send_projection = settings.browser_fresh_projection_enabled
        camera_shift = (BrowserCameraShift(follow_region=window is not None)
                        if profile_d or window is not None or send_shift or send_projection else None)
        last_stale_sequence = 0

        async def discard_stale(frame: _BrowserFrame) -> None:
            nonlocal last_started_sequence, last_stale_sequence, detection
            if frame.sequence != last_stale_sequence:
                last_stale_sequence = frame.sequence
                count(stale_frames=1)
                health.stale_frames += 1
            last_started_sequence = frame.sequence
            detection = None
            while manual_requests and manual_requests[0] <= frame.sequence:
                manual_requests.popleft()
                await send({"type": "error", "error": "stale_frame", "lecture_id": lecture_id})

        while run_accepts_frames():
            frame = browser_frame
            now = loop.time()
            if now - window_started >= 30:
                log_frame_counts()

            if frame is None or (frame.sequence == last_started_sequence and not manual_requests):
                work_ready.clear()
                try:
                    await asyncio.wait_for(work_ready.wait(), timeout=max(0.001, 30 - (now - window_started)))
                except TimeoutError:
                    pass
                continue

            frame_started = loop.time()
            fresh_frame = frame.sequence > last_started_sequence
            if profile_d and monotonic() - frame.received_at >= _MAX_FRAME_AGE:
                await discard_stale(frame)
                continue
            if detection is None or fresh_frame:
                last_started_sequence = frame.sequence
                processed_frame_number += 1
                recent = frame_tracker.recent_tracks(ts=frame.ts) if stream_tracker is not None else None
                measured: dict[str, int | float] = {}
                shift_px = None
                try:
                    if camera_shift is not None:
                        motion_started = time.perf_counter()
                        shift = await asyncio.to_thread(camera_shift.estimate, frame.image, frame.input_sequence, frame.ts)
                        if not run_accepts_frames():
                            return
                        motion_ms = (time.perf_counter() - motion_started) * 1000
                        measured.update(camera_motion_samples=1, camera_motion_ms_total=motion_ms,
                                        camera_motion_ms_max=motion_ms)
                        if window is not None:
                            region = window.update(camera_shift.status, shift)
                        # Only a measured step from the last tracked input can move IDs.
                        # Region re-anchoring and browser extrapolation are independent.
                        hint = camera_shift.hint
                        if (profile_d and hint and detection is not None and
                                hint["from_input_sequence"] == detection.frame.input_sequence):
                            height, width = frame.image.shape[:2]
                            shift_px = (hint["dx"] * width, hint["dy"] * height)
                    faces, roi_after_id = await asyncio.to_thread(
                        _detect_browser_faces, frame.image, recent, roi_after_id, measured,
                        frame_number=processed_frame_number, region=region,
                        skip_region=window is not None and not window.searchable,
                    )
                except asyncio.CancelledError:
                    count(detection_cancelled=1)
                    raise
                except Exception:
                    count(**measured, detection_ms_max=measured.get("detection_ms_total", 0.0), detection_errors=1)
                    raise
                elapsed = measured.get("detection_ms_total", 0.0)
                if not run_accepts_frames():
                    return
                detection_durations.append(elapsed)
                detector_waits.append(measured.get("detector_wait_ms_total", 0.0))
                count(**measured, detection_ms_max=elapsed)
                if profile_d and monotonic() - frame.received_at >= _MAX_FRAME_AGE:
                    await discard_stale(frame)
                    continue
                tracked_faces = frame_tracker.update(
                    faces, ts=frame.ts, shift_px=shift_px,
                    input_sequence=frame.input_sequence, received_at=frame.received_at,
                )
                detection = _BrowserDetection(frame, faces, tracked_faces)
                health.last_result = monotonic()
                result_durations.append((health.last_result - frame.received_at) * 1000)
                count(detect_passes=1, frames_processed=1, faces_detected=len(faces), frames_without_face=int(not faces))

                # Браузер рисует нормализованные рамки поверх собственного видео.
                h_frame, w_frame = frame.image.shape[:2]
                payload = {
                    "type": "faces",
                    "input_sequence": frame.input_sequence,
                    "ts": frame.ts,
                    "faces": [
                        [round(f.x / w_frame, 4), round(f.y / h_frame, 4),
                         round(f.w / w_frame, 4), round(f.h / h_frame, 4)]
                        for f in faces
                    ],
                    "tracks": [
                        {"id": tracked.track_id,
                         "bbox": [round(tracked.face.x / w_frame, 4), round(tracked.face.y / h_frame, 4),
                                  round(tracked.face.w / w_frame, 4), round(tracked.face.h / h_frame, 4)]}
                        for tracked in tracked_faces
                    ],
                    "frame_wh": [w_frame, h_frame],
                }
                if send_shift and camera_shift is not None and camera_shift.hint is not None:
                    payload["camera_shift"] = camera_shift.hint
                if send_projection and camera_shift is not None and camera_shift.projection is not None:
                    payload["camera_projection"] = camera_shift.projection
                try:
                    await send(payload)
                except (Exception, asyncio.CancelledError):
                    if crop_queue is not None:
                        crop_decision(detection, fresh_frame, Counter(stream_closed_before_queue=1))
                    raise

            if profile_d and monotonic() - frame.received_at >= _MAX_FRAME_AGE:
                await discard_stale(frame)
                continue
            face_count = len(detection.faces)
            current_time = loop.time()
            interval = settings.auto_publish_interval
            time_since_last = current_time - last_auto_publish
            early_due = (fresh_frame and interval > 0 and crop_queue is not None and
                         any(stream_tracker.is_early(item.track_id, time.time()) and
                             stream_tracker.can_publish(item.track_id, ts=time.time(), frame_sequence=frame.sequence)
                             for item in detection.tracked_faces))
            auto_due = early_due or (
                fresh_frame and interval > 0 and face_count > 0 and time_since_last >= interval
                and (face_count != last_face_count or time_since_last >= interval * 1.5)
            )
            manual_due = bool(manual_requests) and manual_requests[0] <= frame.sequence
            if crop_queue is not None and fresh_frame and not (auto_due or manual_due):
                if not detection.tracked_faces:
                    reason = "no_tracks"
                elif interval <= 0:
                    reason = "auto_disabled"
                elif time_since_last < interval:
                    reason = "publish_interval"
                else:
                    reason = "unchanged_face_count"
                crop_decision(detection, True, Counter({reason: 1}))
            if (auto_due or manual_due) and crop_queue is not None:
                manual_replies = 0
                while manual_requests and manual_requests[0] <= frame.sequence:
                    manual_requests.popleft()
                    manual_replies += 1
                result, futures = queue_crops(detection, manual_replies > 0, fresh_frame)
                task = asyncio.create_task(reply_to_crops(result, futures, auto_due, manual_replies))
                replies.add(task)
                task.add_done_callback(reply_finished)
                if auto_due:
                    last_auto_publish = current_time
                    last_face_count = face_count
            elif auto_due or manual_due:
                publish_error = None
                try:
                    result = await _publish_detected_frame(detection)
                except Exception as error:
                    publish_error = type(error).__name__
                    if auto_due:
                        event("auto_publish_failed", lecture_id, error_type=publish_error)
                    manual_response = {"type": "error", "error": "publish_failed", "lecture_id": lecture_id}
                else:
                    if auto_due:
                        await send({"type": "auto_publish", "data": result})
                        last_auto_publish = current_time
                        last_face_count = face_count
                    manual_response = {"type": "recognize_result", "data": result}

                # Команды для этого кадра могли прийти во время публикации.
                manual_replies = 0
                while manual_requests and manual_requests[0] <= frame.sequence:
                    manual_requests.popleft()
                    manual_replies += 1
                if manual_replies and publish_error is not None:
                    event("manual_publish_failed", lecture_id, error_type=publish_error)
                for _ in range(manual_replies):
                    await send(manual_response)

            if fresh_frame:
                await asyncio.sleep(max(0, 1 / 30 - (loop.time() - frame_started)))

    async def receiver() -> None:
        """Receive binary JPEG frames and text JSON commands from browser."""
        nonlocal browser_frame
        while True:
            msg = await ws.receive()
            if not run_accepts_frames():
                return
            ws_type = msg.get("type", "")

            # Binary message = JPEG frame from browser camera
            if ws_type == "websocket.receive" and msg.get("bytes") is not None:
                received_at = monotonic()
                received_ts = time.time() if profile_d else None
                raw = msg["bytes"]
                count(binary_messages_received=1, binary_bytes_received=len(raw))
                decode_started = time.perf_counter()
                try:
                    arr = np.frombuffer(raw, dtype=np.uint8)
                    if profile_d:
                        decoded = await asyncio.to_thread(cv2.imdecode, arr, cv2.IMREAD_COLOR)
                        if not run_accepts_frames():
                            return
                    else:
                        decoded = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                except cv2.error:
                    decoded = None
                elapsed = (time.perf_counter() - decode_started) * 1000
                count(decode_ms_total=elapsed, decode_ms_max=elapsed)
                if decoded is not None:
                    count(frames_decoded=1)
                    previous_sequence = browser_frame.sequence if browser_frame is not None else 0
                    if previous_sequence > last_started_sequence:
                        count(frames_dropped=1)
                    health.last_frame = received_at
                    browser_frame = _BrowserFrame(
                        decoded, received_ts if profile_d else time.time(), previous_sequence + 1,
                        int(totals["binary_messages_received"]), received_at,
                    )
                    count(frames_received=1, bytes_received=len(raw))
                    work_ready.set()
                else:
                    count(decode_errors=1)
                    health.decode_errors += 1
                continue

            # Text message = JSON command
            if ws_type == "websocket.receive" and "text" in msg and msg["text"]:
                try:
                    payload = json.loads(msg["text"])
                except json.JSONDecodeError:
                    continue

                if isinstance(payload, dict) and payload.get("type") == "camera_sender_stats":
                    # Client telemetry stays nested; socket binding owns all identity fields.
                    event("camera_sender_stats", lecture_id, run_id=binding.run_id, stream_id=stream_id,
                          browser=sender_stats(payload),
                          server={"uptime_seconds": round(asyncio.get_running_loop().time() - stream_started, 3),
                                  **totals, "crop_queue": crop_queue.telemetry() if crop_queue else None})
                    continue

                if isinstance(payload, dict) and payload.get("type") == "recognize_now":
                    if browser_frame is None:
                        await send({"type": "error", "error": "no_frame_yet", "lecture_id": lecture_id})
                    else:
                        if len(manual_requests) >= 64 or len(replies) >= 64:
                            await send({"type": "error", "error": "recognize_busy", "lecture_id": lecture_id})
                            continue
                        manual_requests.append(browser_frame.sequence)
                        work_ready.set()
                continue

            # WebSocket disconnect
            if ws_type == "websocket.disconnect":
                break

    async def poll_feedback(client: httpx.AsyncClient, queue: CropQueue) -> None:
        url = settings.connect_service_url.rstrip("/").rsplit("/", 1)[0] + "/feedback"
        while not queue.closed:
            request_ids = queue.feedback_request_ids()
            if request_ids:
                try:
                    response = await client.post(url, json={
                        "lecture_id": int(lecture_id), "run_id": binding.run_id, "request_ids": request_ids,
                    }, timeout=0.5)
                    response.raise_for_status()
                    data = response.json()
                    if isinstance(data, dict) and isinstance(data.get("outcomes"), list):
                        queue.accept_feedback(data["outcomes"], stream_id)
                except (httpx.HTTPError, ValueError):
                    pass
            await asyncio.sleep(0.5)

    tasks = [asyncio.create_task(processor()), asyncio.create_task(receiver())]
    stream_closed = None
    if getattr(binding, "drain_version", 0) == 1:
        stream_closed = asyncio.Event()
        binding.stream_closures.add(stream_closed)
        tasks.append(asyncio.create_task(binding.admission_closed.wait()))
    client = getattr(app.state, "http_client", None)
    feedback_task = asyncio.create_task(poll_feedback(client, crop_queue)) if client is not None and crop_queue else None
    health_key = (lecture_id, binding.run_id, stream_id)
    _stream_health[health_key] = health
    try:
        done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
        for task in done:
            try:
                task.result()
            except WebSocketDisconnect:
                pass
    finally:
        try:
            if feedback_task is not None:
                feedback_task.cancel()
                await asyncio.gather(feedback_task, return_exceptions=True)
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            if crop_queue is not None:
                await crop_queue.close()
                _crop_queues[queue_key].discard(crop_queue)
                if not _crop_queues[queue_key]:
                    del _crop_queues[queue_key]
                event("crop_queue_closed", lecture_id, run_id=binding.run_id, stream_id=stream_id, **crop_queue.stats)
            if replies:
                await asyncio.gather(*replies, return_exceptions=True)
            if not run_accepts_frames() and ws.client_state == WebSocketState.CONNECTED:
                with suppress(RuntimeError, WebSocketDisconnect):
                    if _delivery_failed(binding):
                        await close_delivery_failure()
                    else:
                        await ws.close(code=1008)
        finally:
            _stream_health.pop(health_key, None)
            log_frame_counts(final=True)
            event("camera_stream_closed", lecture_id, run_id=binding.run_id, stream_id=stream_id)
            if stream_closed is not None:
                stream_closed.set()
                binding.stream_closures.discard(stream_closed)


def run() -> None:
    import uvicorn
    uvicorn.run("app.main:app", host="0.0.0.0", port=8000, reload=False)
