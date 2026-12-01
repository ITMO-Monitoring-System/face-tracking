from __future__ import annotations

import asyncio
import json
import time
import uuid
from contextlib import asynccontextmanager
from typing import Annotated, Any
from urllib.parse import urlparse

try:
    import uvloop
    asyncio.set_event_loop_policy(uvloop.EventLoopPolicy())
except ImportError:
    pass

from fastapi import Depends, FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
import httpx
from fastapi.responses import FileResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel

from .camera import CameraWorker
from .config import settings
from .detector import FaceDetector
from .rabbitmq import FacePublisher
from .tracker import IoUTracker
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

# Один tracker на процесс — состояние треков переживает между кадрами.
# При смене лекции вызывается tracker.reset() (см. lecture_start/end).
tracker = IoUTracker(
    iou_threshold=settings.tracker_iou_threshold,
    republish_interval=settings.tracker_republish_interval,
    max_age=settings.tracker_max_age,
)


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
    client: httpx.AsyncClient = app.state.http_client
    try:
        archive = await control_lecture_archive(settings.lecture_logging_socket, "start", lecture_id)
    except Exception as e:
        if str(e) == "deployment_in_progress":
            raise HTTPException(status_code=503, detail="Сервисы обновляются. Повторите запуск позже.") from e
        event("lecture_archive_start_failed", lecture_id, error_type=type(e).__name__)
        raise HTTPException(status_code=503, detail="lecture_archive_start_failed") from e
    if publisher.lecture_binding(lecture_id) is None:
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
    except HTTPException:
        await publisher.end_lecture(lecture_id, run_id=binding.run_id)
        await _stop_archive_after_failed_start(lecture_id)
        raise
    except Exception as e:
        await publisher.end_lecture(lecture_id, run_id=binding.run_id)
        await _stop_archive_after_failed_start(lecture_id)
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
        deleted = await publisher.end_lecture(
            lecture_id, if_unused=req.if_unused, if_empty=req.if_empty, run_id=req.run_id,
        )
    except ValueError as e:
        raise HTTPException(status_code=409, detail="Запуск лекции уже изменился") from e
    except Exception as e:
        event("lecture_stop_failed", lecture_id, error_type=type(e).__name__)
        try:
            await control_lecture_archive(settings.lecture_logging_socket, "stop", lecture_id)
        except Exception as archive_error:
            event("lecture_archive_stop_failed", lecture_id, error_type=type(archive_error).__name__)
        raise HTTPException(status_code=502, detail="lecture_stop_failed") from e
    event("lecture_stopped", lecture_id, deleted=deleted)
    try:
        archive = await control_lecture_archive(settings.lecture_logging_socket, "stop", lecture_id)
    except Exception as e:
        event("lecture_archive_stop_failed", lecture_id, error_type=type(e).__name__)
        raise HTTPException(status_code=503, detail="lecture_archive_stop_failed") from e
    return {"ok": True, "lecture_id": lecture_id, "deleted": deleted,
            "archive_session_id": archive["session_id"] if archive else None}


# ──────────────────────────────────────────────
# Face publishing logic
# ──────────────────────────────────────────────

async def publish_current_faces(lecture_id: str) -> dict:
    frame, _, ts = camera.snapshot()
    if frame is None:
        return {"published": 0, "error": "no_frame_yet", "lecture_id": lecture_id}

    faces = detector.detect(frame)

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

@app.websocket("/ws/stream")
async def ws_stream(ws: WebSocket) -> None:
    import cv2
    import numpy as np

    lecture_id = ws.query_params.get("lecture_id")
    await ws.accept()

    if not lecture_id:
        await ws.send_text(json.dumps({"type": "error", "error": "lecture_id_required"}))
        await ws.close(code=1008)
        return

    binding = publisher.lecture_binding(lecture_id)
    requested_run = ws.query_params.get("run_id")
    if binding is None or (requested_run is not None and binding.run_id != requested_run):
        await ws.send_text(json.dumps({"type": "error", "error": "lecture_not_started", "lecture_id": lecture_id}))
        await ws.close(code=1008)
        return

    stream_id = uuid.uuid4().hex[:12]
    event("camera_stream_opened", lecture_id, stream_id=stream_id)

    async def send(payload: dict) -> None:
        try:
            await ws.send_text(json.dumps(payload))
        except RuntimeError as error:
            # Older ASGI servers report a send racing with close as RuntimeError.
            if str(error).startswith("Unexpected ASGI message 'websocket.send', after sending 'websocket.close'"):
                raise WebSocketDisconnect(code=1006) from error
            raise

    stats = {"frames_received": 0, "bytes_received": 0, "frames_processed": 0,
             "frames_dropped": 0, "detect_passes": 0, "faces_detected": 0,
             "frames_without_face": 0}

    # Shared state for browser-camera mode
    browser_frame = None  # latest decoded frame from browser
    browser_frame_ts: float = 0.0
    frame_sequence = 0
    frame_lock = asyncio.Lock()

    last_auto_publish = 0.0
    last_face_count = 0

    async def _publish_faces_from_frame(frame, ts: float, faces=None, sequence: int | None = None) -> dict:
        """Detect faces in frame and publish crops to RabbitMQ.

        Если faces передан — пропускаем повторный detect (faces уже найдены вызывающим).
        """
        if faces is None:
            faces = detector.detect(frame)
        if len(faces) == 0:
            return {"published": 0, "faces": 0, "ts": ts, "lecture_id": lecture_id}

        # Трекинг: фильтруем лица, которые недавно публиковались (повторное распознавание
        # того же человека не нужно). На полном кадре (publish_mode=frame) фильтрация не
        # применяется — там публикуется один JPEG с метаданными всех лиц.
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

        if getattr(settings, "publish_mode", "faces") == "frame":
            h, w = frame.shape[:2]
            jpeg = camera.encode_jpeg(frame, settings.jpeg_quality_crops)
            metadata = {
                "type": "full_frame",
                "ts": ts,
                "camera_source": "browser",
                "stream_id": stream_id,
                "frame_sequence": sequence,
                "lecture_id": lecture_id,
                "idx": 0,
                "bbox": [0, 0, w, h],
                "faces_bboxes": [[f.x, f.y, f.w, f.h] for f in faces],
                "faces": len(faces),
                "frame_wh": [w, h],
            }
            await publisher.publish_face_jpeg(lecture_id, jpeg, metadata=metadata, run_id=binding.run_id)
            return {"published": 1, "faces": len(faces), "ts": ts, "lecture_id": lecture_id, "mode": "frame"}

        crops = detector.crop_faces(
            frame, faces,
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
                "camera_source": "browser",
                "stream_id": stream_id,
                "frame_sequence": sequence,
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

    async def processor() -> None:
        """Process browser frames: detect → annotate → send back + auto-publish."""
        nonlocal last_auto_publish, last_face_count
        loop = asyncio.get_event_loop()
        last_stats = loop.time()
        last_processed_sequence = 0
        while True:
            async with frame_lock:
                frame = browser_frame
                ts = browser_frame_ts
                sequence = frame_sequence

            if loop.time() - last_stats >= 30:
                frame_wh = [frame.shape[1], frame.shape[0]] if frame is not None else None
                event("camera_frame_counts", lecture_id,
                      stream_id=stream_id,
                      window_seconds=round(loop.time() - last_stats, 2),
                      frame_wh=frame_wh, **stats)
                stats.update({key: 0 for key in stats})
                last_stats = loop.time()

            if frame is None:
                await asyncio.sleep(0.05)
                continue

            # Run blocking MediaPipe inference in thread pool to avoid freezing event loop
            faces = await loop.run_in_executor(None, detector.detect, frame)
            stats["detect_passes"] += 1
            current_time = loop.time()
            if sequence > last_processed_sequence:
                stats["frames_dropped"] += sequence - last_processed_sequence - 1
                stats["frames_processed"] += 1
                stats["faces_detected"] += len(faces)
                stats["frames_without_face"] += int(not faces)
                last_processed_sequence = sequence

            # Отправляем не annotated JPEG, а нормализованные bbox-ы — браузер рисует
            # их поверх собственного <video>. Экономит ~100KB/кадр на сети и encode_jpeg на CPU.
            h_frame, w_frame = frame.shape[:2]
            faces_payload = [
                [
                    round(f.x / w_frame, 4) if w_frame else 0.0,
                    round(f.y / h_frame, 4) if h_frame else 0.0,
                    round(f.w / w_frame, 4) if w_frame else 0.0,
                    round(f.h / h_frame, 4) if h_frame else 0.0,
                ]
                for f in faces
            ]
            await send({
                "type": "faces",
                "ts": ts,
                "faces": faces_payload,
                "frame_wh": [w_frame, h_frame],
            })

            # Auto-publish face crops to RabbitMQ
            if settings.auto_publish_interval > 0:
                time_since_last = current_time - last_auto_publish
                should_publish = (
                    time_since_last >= settings.auto_publish_interval
                    and len(faces) > 0
                    and (
                        len(faces) != last_face_count
                        or time_since_last >= settings.auto_publish_interval * 1.5
                    )
                )
                if should_publish:
                    try:
                        result = await _publish_faces_from_frame(frame, ts, faces=faces, sequence=sequence)
                    except Exception as e:
                        event("auto_publish_failed", lecture_id, error_type=type(e).__name__)
                    else:
                        await send({"type": "auto_publish", "data": result})
                        last_auto_publish = current_time
                        last_face_count = len(faces)

            await asyncio.sleep(0.03)  # ~30fps cap for processing

    async def receiver() -> None:
        """Receive binary JPEG frames and text JSON commands from browser."""
        nonlocal browser_frame, browser_frame_ts, frame_sequence
        while True:
            msg = await ws.receive()
            ws_type = msg.get("type", "")

            # Binary message = JPEG frame from browser camera
            if ws_type == "websocket.receive" and "bytes" in msg and msg["bytes"]:
                raw = msg["bytes"]
                arr = np.frombuffer(raw, dtype=np.uint8)
                decoded = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                if decoded is not None:
                    async with frame_lock:
                        browser_frame = decoded
                        browser_frame_ts = time.time()
                        frame_sequence += 1
                        stats["frames_received"] += 1
                        stats["bytes_received"] += len(raw)
                continue

            # Text message = JSON command
            if ws_type == "websocket.receive" and "text" in msg and msg["text"]:
                try:
                    payload: dict[str, Any] = json.loads(msg["text"])
                except Exception:
                    continue

                if payload.get("type") == "recognize_now":
                    async with frame_lock:
                        frame = browser_frame
                        ts = browser_frame_ts
                        sequence = frame_sequence
                    if frame is None:
                        await send({"type": "error", "error": "no_frame_yet", "lecture_id": lecture_id})
                        continue
                    try:
                        result = await _publish_faces_from_frame(frame, ts, sequence=sequence)
                    except Exception as e:
                        event("manual_publish_failed", lecture_id, error_type=type(e).__name__)
                        await send({"type": "error", "error": "publish_failed", "lecture_id": lecture_id})
                    else:
                        await send({"type": "recognize_result", "data": result})
                continue

            # WebSocket disconnect
            if ws_type == "websocket.disconnect":
                break

    tasks = (asyncio.create_task(processor()), asyncio.create_task(receiver()))
    try:
        done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
        for task in done:
            try:
                task.result()
            except WebSocketDisconnect:
                pass
    finally:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        event("camera_frame_counts", lecture_id, stream_id=stream_id,
              frame_wh=[browser_frame.shape[1], browser_frame.shape[0]] if browser_frame is not None else None,
              **stats)
        event("camera_stream_closed", lecture_id, stream_id=stream_id)


def run() -> None:
    import uvicorn
    uvicorn.run("app.main:app", host="0.0.0.0", port=8000, reload=False)
