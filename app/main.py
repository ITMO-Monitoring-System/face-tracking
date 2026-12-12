from __future__ import annotations

import asyncio
import json
import math
import time
import uuid
from collections import deque
from contextlib import asynccontextmanager, suppress
from dataclasses import dataclass
from threading import Lock
from typing import Annotated, Any
from urllib.parse import urlparse

try:
    import uvloop
    asyncio.set_event_loop_policy(uvloop.EventLoopPolicy())
except ImportError:
    pass

import cv2
import numpy as np
from fastapi import Depends, FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
import httpx
from fastapi.responses import FileResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel
from starlette.websockets import WebSocketState

from .crop_queue import CropQueue, EarlyAttemptBudget
from .camera import CameraWorker
from .camera_shift import BrowserCameraShift, BrowserRegion, Region
from .config import settings
from .detector import FaceBox, FaceDetector
from .rabbitmq import FacePublisher
from .tracker import IoUTracker, Track, TrackedFace
from .logging_utils import setup as setup_logging, event
from .lecture_logging import control as control_lecture_archive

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
    region: Region | None = None,
) -> tuple[list[FaceBox], int]:
    # Keep full-frame, tile and local passes under the same lock, even on cancellation.
    measured = metrics if metrics is not None else {}
    with _detector_lock:
        started = time.perf_counter()
        try:
            faces = detector.detect(frame, frame_number=frame_number)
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


@app.on_event("shutdown")
async def shutdown() -> None:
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


async def _stop_archive_after_failed_start(lecture_id: str) -> None:
    try:
        await control_lecture_archive(settings.lecture_logging_socket, "stop", lecture_id)
    except Exception as error:
        event("lecture_archive_rollback_failed", lecture_id, error_type=type(error).__name__)


_lecture_operations: dict[str, tuple[asyncio.Lock, int]] = {}
_failed_start_rollbacks: dict[str, str] = {}


async def _finish_failed_start_rollback(lecture_id: str, run_id: str) -> bool:
    binding = publisher.lecture_binding(lecture_id)
    if binding is not None:
        if binding.run_id != run_id:
            _failed_start_rollbacks.pop(lecture_id, None)
            return True
        if not await publisher.end_lecture(lecture_id, run_id=run_id):
            return False
    await _stop_archive_after_failed_start(lecture_id)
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


async def _start_lecture(lecture_id: str, numeric_id: int, req: LectureStartRequest) -> dict:
    failed_run = _failed_start_rollbacks.get(lecture_id)
    if failed_run is not None and not await _finish_failed_start_rollback(lecture_id, failed_run):
        raise HTTPException(status_code=503, detail="Очередь предыдущей попытки ещё не удалена. Повторите запуск.")
    if publisher.is_lecture_ending(lecture_id):
        raise HTTPException(status_code=409, detail="Сначала завершите предыдущий запуск лекции")
    client: httpx.AsyncClient = app.state.http_client
    try:
        archive = await control_lecture_archive(settings.lecture_logging_socket, "start", lecture_id)
    except Exception as e:
        if str(e) == "deployment_in_progress":
            raise HTTPException(status_code=503, detail="Сервисы обновляются. Повторите запуск позже.") from e
        event("lecture_archive_start_failed", lecture_id, error_type=type(e).__name__)
        raise HTTPException(status_code=503, detail="lecture_archive_start_failed") from e
    starting_new_run = publisher.lecture_binding(lecture_id) is None
    if starting_new_run:
        tracker.reset()
    try:
        binding = await publisher.start_lecture(
            lecture_id,
            durable=req.durable,
            auto_delete=req.auto_delete,
            expires_ms=req.expires_ms,
            message_ttl_ms=req.message_ttl_ms,
        )
    except Exception:
        await _stop_archive_after_failed_start(lecture_id)
        raise

    probe_sent = False
    camera_warning: str | None = None
    try:
        frame, ts = await _wait_for_camera_frame(timeout_seconds=settings.lecture_start_ready_timeout_seconds)
        jpeg = camera.encode_jpeg(frame, settings.jpeg_quality_crops)
        await publisher.publish_face_jpeg(
            lecture_id,
            jpeg,
            metadata={
                "type": "probe",
                "ts": ts,
                "camera_source": "server",
                "lecture_id": lecture_id,
            },
            run_id=binding.run_id,
        )
        probe_sent = True
    except Exception as e:
        camera_warning = f"camera_not_ready: {type(e).__name__}"

    try:
        in_amqp_url = settings.connect_service_in_amqp_url
        parsed = urlparse(in_amqp_url)
        in_host = parsed.hostname

        if in_host in {"rabbitmq_face_tracking", "localhost", "127.0.0.1"}:
            raise HTTPException(
                status_code=500,
                detail=(
                    "connect_service_in_amqp_url_not_reachable: "
                    "Check CONNECT_SERVICE_IN_AMQP_URL host and port."
                ),
            )

        payload = {
            "lecture_id": numeric_id,
            "run_id": binding.run_id,
            "in_amqp_url": in_amqp_url,
            "in_queue": binding.queue_name,
            "threshold": settings.connect_service_threshold,
        }

        resp = await client.post(settings.connect_service_url, json=payload)

        if resp.is_error:
            raise HTTPException(
                status_code=502,
                detail=(
                    f"connect_service_error: HTTP {resp.status_code}"
                ),
            )
        if resp.json().get("run_id") != binding.run_id:
            raise HTTPException(status_code=502, detail="Распознаватель не подтвердил идентификатор запуска")
    except (Exception, asyncio.CancelledError) as e:
        if starting_new_run:
            _failed_start_rollbacks[lecture_id] = binding.run_id
            await _finish_failed_start_rollback(lecture_id, binding.run_id)
        if isinstance(e, (HTTPException, asyncio.CancelledError)):
            raise
        raise HTTPException(
            status_code=502,
            detail=(
                f"connect_service_error: {type(e).__name__}"
            ),
        )

    event("lecture_started", lecture_id, probe_sent=probe_sent, run_id=binding.run_id,
          archive_session_id=archive["session_id"] if archive else None)
    return {
        "ok": True,
        "lecture_id": lecture_id,
        "run_id": binding.run_id,
        "queue": binding.queue_name,
        "routing_key": binding.routing_key,
        "notified_external_service": True,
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
    async with _lecture_operation(lecture_id):
        return await _end_lecture(lecture_id, req or LectureEndRequest())


async def _end_lecture(lecture_id: str, req: LectureEndRequest) -> dict:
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
        archive = await control_lecture_archive(settings.lecture_logging_socket, "stop", lecture_id)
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
    frame, _, ts = camera.snapshot()
    if frame is None:
        return {"published": 0, "error": "no_frame_yet", "lecture_id": lecture_id}

    faces = await asyncio.to_thread(_detect_faces, frame)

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

        await publisher.publish_face_jpeg(lecture_id, jpeg, metadata=metadata)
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

        await publisher.publish_face_jpeg(lecture_id, jpeg, metadata=metadata)
        published += 1

    if track_ids_published:
        tracker.mark_published(track_ids_published, ts=ts)
    return {"published": published, "faces": len(faces), "ts": ts, "lecture_id": lecture_id, "mode": "faces"}


# ──────────────────────────────────────────────
# WebSocket stream
# ──────────────────────────────────────────────

@dataclass(frozen=True)
class _BrowserFrame:
    image: np.ndarray
    ts: float
    sequence: int
    input_sequence: int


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
    if binding is None or publisher.is_lecture_ending(lecture_id) or (requested_run is not None and binding.run_id != requested_run):
        await ws.send_text(json.dumps({"type": "error", "error": "lecture_not_started", "lecture_id": lecture_id}))
        await ws.close(code=1008)
        return

    def run_accepts_frames() -> bool:
        current = publisher.lecture_binding(lecture_id)
        return current is not None and current.run_id == binding.run_id and not publisher.is_lecture_ending(lecture_id)

    stream_id = uuid.uuid4().hex[:12]
    event("camera_stream_opened", lecture_id, stream_id=stream_id)
    publish_full_frame = settings.publish_mode == "frame"
    frame_tracker = IoUTracker(
        iou_threshold=settings.tracker_iou_threshold,
        republish_interval=settings.tracker_republish_interval,
        max_age=settings.tracker_max_age,
        fallback_max_age=0.6,
    )
    # Display IDs remain available when publication filtering is disabled.
    stream_tracker = frame_tracker if settings.tracker_enabled and not publish_full_frame else None

    crop_queue = CropQueue(
        lecture_id=lecture_id, run_id=binding.run_id, publisher=publisher, tracker=frame_tracker,
        encode=lambda pixels: camera.encode_jpeg(pixels, settings.jpeg_quality_crops),
        budget=_early_budgets.setdefault((lecture_id, binding.run_id), EarlyAttemptBudget()),
        clock=lambda: time.time(),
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

    stats = {"frames_received": 0, "bytes_received": 0, "frames_processed": 0,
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
              detection_ms_p95=sorted(detection_durations)[math.ceil(len(detection_durations) * .95) - 1]
                  if detection_durations else None,
              crop_queue=crop_queue.telemetry() if crop_queue else None, **stats)
        if not final:
            detection_durations.clear()
            stats.update({key: 0 for key in stats})
            window_started = now

    browser_frame: _BrowserFrame | None = None  # Latest decoded JPEG, replaced by receiver.
    last_started_sequence = 0
    manual_requests: deque[int] = deque()
    work_ready = asyncio.Event()

    async def _publish_detected_frame(detection: _BrowserDetection) -> dict:
        frame = detection.frame
        faces = detection.faces
        result = {"published": 0, "faces": len(faces), "ts": frame.ts, "lecture_id": lecture_id}
        if not faces:
            return result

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
            await publisher.publish_face_jpeg(lecture_id, jpeg, metadata=metadata, run_id=binding.run_id)
            return {**result, "published": 1, "mode": "frame"}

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
            await publisher.publish_face_jpeg(lecture_id, jpeg, metadata=metadata, run_id=binding.run_id)
            if stream_tracker is not None and track_id is not None:
                stream_tracker.mark_published([track_id])
            published += 1
        return {**result, "published": published, "faces": len(candidates), "mode": "faces"}

    def queue_crops(detection: _BrowserDetection, manual: bool):
        frame = detection.frame
        h_frame, w_frame = frame.image.shape[:2]
        futures = []
        for tracked in detection.tracked_faces:
            key = (tracked.track_id, frame.sequence)
            if key not in crop_queue.history and not stream_tracker.can_publish(tracked.track_id, ts=time.time(), frame_sequence=frame.sequence):
                continue
            crops = detector.crop_faces(
                frame.image, [tracked.face], pad_x_ratio=settings.face_pad_x_ratio,
                pad_y_ratio=settings.face_pad_y_ratio, top_extra_ratio=settings.face_top_extra_ratio,
                bottom_extra_ratio=settings.face_bottom_extra_ratio, make_square=settings.face_crop_make_square,
            )
            if not crops:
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
            futures.append(crop_queue.submit(fc.image, metadata, track_id=tracked.track_id,
                                             sequence=frame.sequence, manual=manual))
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
        camera_shift = BrowserCameraShift() if window is not None or send_shift or send_projection else None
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
            if detection is None or fresh_frame:
                last_started_sequence = frame.sequence
                processed_frame_number += 1
                recent = frame_tracker.recent_tracks(ts=frame.ts) if stream_tracker is not None else None
                measured: dict[str, int | float] = {}
                shift = None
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
                    faces, roi_after_id = await asyncio.to_thread(
                        _detect_browser_faces, frame.image, recent, roi_after_id, measured,
                        frame_number=processed_frame_number, region=region,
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
                count(**measured, detection_ms_max=elapsed)
                tracked_faces = frame_tracker.update(faces, ts=frame.ts)
                detection = _BrowserDetection(frame, faces, tracked_faces)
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
                if send_shift and shift is not None:
                    payload["camera_shift"] = shift
                if send_projection and camera_shift is not None and camera_shift.projection is not None:
                    payload["camera_projection"] = camera_shift.projection
                await send(payload)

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
            if (auto_due or manual_due) and crop_queue is not None:
                manual_replies = 0
                while manual_requests and manual_requests[0] <= frame.sequence:
                    manual_requests.popleft()
                    manual_replies += 1
                result, futures = queue_crops(detection, manual_replies > 0)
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
                raw = msg["bytes"]
                count(binary_messages_received=1, binary_bytes_received=len(raw))
                decode_started = time.perf_counter()
                try:
                    arr = np.frombuffer(raw, dtype=np.uint8)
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
                    browser_frame = _BrowserFrame(decoded, time.time(), previous_sequence + 1, int(totals["binary_messages_received"]))
                    count(frames_received=1, bytes_received=len(raw))
                    work_ready.set()
                else:
                    count(decode_errors=1)
                continue

            # Text message = JSON command
            if ws_type == "websocket.receive" and "text" in msg and msg["text"]:
                try:
                    payload = json.loads(msg["text"])
                except json.JSONDecodeError:
                    continue

                if isinstance(payload, dict) and payload.get("type") == "camera_sender_stats":
                    # Client telemetry stays nested; socket binding owns all identity fields.
                    def numeric_fields(value):
                        if not isinstance(value, dict):
                            return {}
                        return {key: number for key, number in list(value.items())[:48]
                                if isinstance(key, str) and len(key) <= 64
                                and (number is None or isinstance(number, bool)
                                     or (type(number) in (int, float) and 0 <= number <= 1e16 and math.isfinite(number)))}
                    browser = numeric_fields({key: payload.get(key) for key in
                                              ("schema_version", "report_seq", "uptime_ms", "selected_fps")})
                    browser["scheduler"] = numeric_fields(payload.get("scheduler"))
                    browser["capture"] = numeric_fields(payload.get("capture"))
                    latency = payload.get("latency", {})
                    if isinstance(latency, dict):
                        browser["latency"] = numeric_fields(latency)
                        for key in ("result", "overlay"):
                            browser["latency"][key] = numeric_fields(latency.get(key))
                    event("camera_sender_stats", lecture_id, run_id=binding.run_id, stream_id=stream_id,
                          browser=browser,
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
    client = getattr(app.state, "http_client", None)
    feedback_task = asyncio.create_task(poll_feedback(client, crop_queue)) if client is not None and crop_queue else None
    try:
        done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
        for task in done:
            try:
                task.result()
            except WebSocketDisconnect:
                pass
    finally:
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
                await ws.close(code=1008)
        log_frame_counts(final=True)
        event("camera_stream_closed", lecture_id, run_id=binding.run_id, stream_id=stream_id)


def run() -> None:
    import uvicorn
    uvicorn.run("app.main:app", host="0.0.0.0", port=8000, reload=False)
