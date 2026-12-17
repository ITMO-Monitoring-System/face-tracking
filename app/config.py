import json
import math
import os


# Парсим список доступных камер из env один раз при импорте
_camera_sources_raw = os.getenv("CAMERA_SOURCES", "[]")
try:
    _camera_sources_parsed: list = json.loads(_camera_sources_raw)
    if not isinstance(_camera_sources_parsed, list):
        _camera_sources_parsed = []
except Exception:
    _camera_sources_parsed = []


def _parse_detect_region(region, env_name: str) -> tuple[float, float, float, float]:
    if (not isinstance(region, list) or len(region) != 4 or
            any(type(value) not in (int, float) or not math.isfinite(value) for value in region)):
        raise ValueError(f"{env_name} needs finite [x,y,w,h] values")
    x, y, w, h = region
    if x < 0 or y < 0 or w <= 0 or h <= 0 or x + w > 1 or y + h > 1:
        raise ValueError(f"{env_name} must fit inside the normalized frame")
    return float(x), float(y), float(w), float(h)


def parse_far_detect_regions(raw: str) -> list[tuple[float, float, float, float]]:
    try:
        regions = json.loads(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError("FAR_DETECT_REGIONS must be a JSON list") from exc
    if not isinstance(regions, list) or len(regions) > 2:
        raise ValueError("FAR_DETECT_REGIONS accepts at most two regions")
    return [_parse_detect_region(region, "FAR_DETECT_REGIONS") for region in regions]


def parse_browser_detect_region(
    raw: str, *, env_name: str = "BROWSER_DETECT_REGION",
) -> tuple[float, float, float, float] | None:
    try:
        region = json.loads(raw.strip() or "[]")
    except ValueError as exc:
        raise ValueError(f"{env_name} must be [] or a JSON [x,y,w,h] array") from exc
    return None if region == [] else _parse_detect_region(region, env_name)


class Settings:
    tracking_profile = os.getenv("TRACKING_PROFILE", "C").strip().upper()
    if tracking_profile not in {"C", "D"}:
        raise ValueError("TRACKING_PROFILE must be C or D")
    profile_d = tracking_profile == "D"

    # Camera:
    # - "0" / "1" (как строка) -> локальная вебка
    # - "rtsp://..."          -> RTSP
    # - "none"                -> камера отключена
    camera_source: str = os.getenv("CAMERA_SOURCE") or os.getenv("CAMERA_ID", "0")
    camera_reconnect_interval: float = float(os.getenv("CAMERA_RECONNECT_INTERVAL", "1.0"))

    # Список доступных камер для выбора с UI.
    # Задаётся через CAMERA_SOURCES как JSON-массив строк.
    # Пример: '["rtsp://cam1:8554/live", "rtsp://cam2:8554/live", "0"]'
    camera_sources: list = _camera_sources_parsed

    fps: int = int(os.getenv("FPS", "30"))
    jpeg_quality: int = int(os.getenv("JPEG_QUALITY", "80"))
    # Раздельные quality:
    # - crops — JPEG лиц/кадров в RabbitMQ для face-recognizing (можно ниже,
    #   ArcFace ресайзит до 112×112). Дефолт = JPEG_QUALITY (back-compat).
    # - stream — аннотированный кадр в WebSocket браузера (видит человек).
    jpeg_quality_crops: int = int(os.getenv("JPEG_QUALITY_CROPS", os.getenv("JPEG_QUALITY", "70")))
    jpeg_quality_stream: int = int(os.getenv("JPEG_QUALITY_STREAM", os.getenv("JPEG_QUALITY", "80")))

    # Publish mode:
    # - "faces" -> send cropped faces (default)
    # - "frame" -> send full frame (for testing)
    publish_mode: str = os.getenv("PUBLISH_MODE", "faces").strip().lower()

    # Face crop padding (to include head/around-face context).
    # Values are relative to detected FACE box size.
    face_pad_x_ratio: float = float(os.getenv("FACE_PAD_X_RATIO", "0.35"))
    face_pad_y_ratio: float = float(os.getenv("FACE_PAD_Y_RATIO", "0.35"))
    face_top_extra_ratio: float = float(os.getenv("FACE_TOP_EXTRA_RATIO", "0.60"))
    face_bottom_extra_ratio: float = float(os.getenv("FACE_BOTTOM_EXTRA_RATIO", "0.25"))

    face_crop_make_square: bool = os.getenv("FACE_CROP_MAKE_SQUARE", "true").strip().lower() in {
        "1", "true", "yes", "y", "on",
    }

    # MediaPipe Face Detection
    # Порог уверенности (0.0–1.0): чем выше — тем меньше ложных срабатываний.
    # 0.5 — баланс между чувствительностью и точностью.
    face_min_confidence: float = float(os.getenv("FACE_MIN_CONFIDENCE", "0.5"))

    # model_selection: 0 = short-range (до 2м), 1 = full-range (до 5м, для аудитории)
    face_model_selection: int = int(os.getenv("FACE_MODEL_SELECTION", "1"))

    # Tiled detection: разбивает кадр на перекрывающиеся тайлы для нахождения мелких лиц.
    # Полезно при HD/FullHD разрешении в большой аудитории.
    tile_detect_enabled: bool = os.getenv("TILE_DETECT_ENABLED", "true").strip().lower() in {
        "1", "true", "yes", "y", "on",
    }
    tile_detect_cols: int = int(os.getenv("TILE_DETECT_COLS", "4"))
    tile_detect_rows: int = int(os.getenv("TILE_DETECT_ROWS", "2"))
    tile_detect_overlap: float = float(os.getenv("TILE_DETECT_OVERLAP", "0.3"))
    tile_detect_nms_iou: float = float(os.getenv("TILE_DETECT_NMS_IOU", "0.4"))
    tile_detect_min_face_px: int = int(os.getenv("TILE_DETECT_MIN_FACE_PX", "20"))
    # Empty Compose overrides mean "use the selected profile's cadence".
    tile_detect_every_n_frames = int(os.getenv("TILE_DETECT_EVERY_N_FRAMES") or (2 if profile_d else 1))
    # Detailed frame-level publication decisions are for an isolated diagnostic run only.
    browser_crop_diagnostics: bool = os.getenv("BROWSER_CROP_DIAGNOSTICS", "false").strip().lower() in {
        "1", "true", "yes", "y", "on",
    }
    # On alternate frames focus on the upper rows. [] disables the extra passes.
    far_detect_regions = parse_far_detect_regions(
        os.getenv("FAR_DETECT_REGIONS") or (
            "[[0,0.08,0.55,0.4],[0.45,0.08,0.55,0.4]]" if profile_d else "[]"
        )
    )
    # Optional normalized browser-only crop for a single short-range pass.
    browser_detect_region = parse_browser_detect_region(os.getenv("BROWSER_DETECT_REGION", "[]"))
    # Optional normalized bounds for the centers of new detections from that pass.
    browser_detect_center_region = parse_browser_detect_region(
        os.getenv("BROWSER_DETECT_CENTER_REGION", "[]"), env_name="BROWSER_DETECT_CENTER_REGION",
    )
    browser_detect_follow_camera: bool = os.getenv("BROWSER_DETECT_FOLLOW_CAMERA", "false").strip().lower() in {
        "1", "true", "yes", "y", "on",
    }
    # Ограничение FPS захвата камеры (0 = без ограничений)
    camera_target_fps: int = int(os.getenv("CAMERA_TARGET_FPS", "0"))
    # Experimental browser overlay hint, independent of tracking and recognition.
    browser_camera_shift_enabled: bool = os.getenv("BROWSER_CAMERA_SHIFT_ENABLED", "false").strip().lower() in {
        "1", "true", "yes", "y", "on",
    }
    browser_fresh_projection_enabled: bool = os.getenv("BROWSER_FRESH_PROJECTION_ENABLED", "false").strip().lower() in {
        "1", "true", "yes", "y", "on",
    }

    # IoU-tracker между кадрами: один человек публикуется в RabbitMQ не чаще, чем
    # tracker_republish_interval секунд. Отключение — фильтрация снимается, все
    # видимые лица публикуются на каждом auto_publish_interval как раньше.
    tracker_enabled: bool = os.getenv("TRACKER_ENABLED", "true").strip().lower() in {
        "1", "true", "yes", "y", "on",
    }
    tracker_iou_threshold: float = float(os.getenv("TRACKER_IOU_THRESHOLD", "0.3"))
    tracker_republish_interval: float = float(os.getenv("TRACKER_REPUBLISH_INTERVAL", "30.0"))
    tracker_max_age: float = float(os.getenv("TRACKER_MAX_AGE", "5.0"))

    # RabbitMQ
    rabbitmq_url: str = os.getenv("RABBITMQ_URL", "amqp://guest:guest@localhost:5673/")
    exchange_name: str = os.getenv("RABBITMQ_EXCHANGE", "faces")
    auto_publish_interval: float = float(os.getenv("AUTO_PUBLISH_INTERVAL", "10.0"))

    # Per-lecture routing (очередь на лекцию)
    lecture_queue_template: str = os.getenv(
        "RABBITMQ_LECTURE_QUEUE_TEMPLATE",
        "faces.queue.lecture.{lecture_id}",
    )
    lecture_routing_key_template: str = os.getenv(
        "RABBITMQ_LECTURE_ROUTING_KEY_TEMPLATE",
        "lecture.{lecture_id}.face",
    )

    # External connect service (notify on lecture start)
    connect_service_url: str = os.getenv(
        "CONNECT_SERVICE_URL",
        "https://projctviscon.vps.webdock.cloud/recognizing/api/lecture/start",
    )
    connect_service_timeout_seconds: float = float(os.getenv("CONNECT_SERVICE_TIMEOUT_SECONDS", "5.0"))

    connect_service_in_amqp_url: str = os.getenv("CONNECT_SERVICE_IN_AMQP_URL") or rabbitmq_url

    connect_service_threshold: float = float(os.getenv("CONNECT_SERVICE_THRESHOLD", "0.2"))

    connect_service_out_amqp_url: str | None = os.getenv("CONNECT_SERVICE_OUT_AMQP_URL")
    connect_service_out_queue: str | None = os.getenv("CONNECT_SERVICE_OUT_QUEUE")

    lecture_drain_timeout_seconds: float = float(os.getenv("LECTURE_DRAIN_TIMEOUT_SECONDS", "15"))
    lecture_start_ready_timeout_seconds: float = float(os.getenv("LECTURE_START_READY_TIMEOUT_SECONDS", "15.0"))
    lecture_logging_socket: str | None = os.getenv("LECTURE_LOGGING_SOCKET")
    lecture_backend_url: str = os.getenv("LECTURE_BACKEND_URL", "http://127.0.0.1:8080")


settings = Settings()
