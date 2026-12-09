from __future__ import annotations

import asyncio
import base64
import json
import os
import uuid
from .logging_utils import event
from dataclasses import dataclass
from typing import Any

import aio_pika
from pamqp.commands import Basic

# По умолчанию используем бинарный формат (raw JPEG в body, метаданные в headers).
# Старый JSON+base64 формат можно вернуть через BINARY_AMQP=0 — он остаётся как fallback.
_BINARY_AMQP = os.getenv("BINARY_AMQP", "1") == "1"


@dataclass(frozen=True)
class LectureBinding:
    lecture_id: str
    run_id: str
    queue_name: str
    routing_key: str
    queue: aio_pika.Queue


class FacePublisher:
    def __init__(
        self,
        url: str,
        exchange_name: str,
        *,
        exchange_type: aio_pika.ExchangeType = aio_pika.ExchangeType.DIRECT,
        lecture_queue_template: str = "faces.queue.lecture.{lecture_id}",
        lecture_routing_key_template: str = "lecture.{lecture_id}.face",
    ):
        self._url = url
        self._exchange_name = exchange_name
        self._exchange_type = exchange_type
        self._lecture_queue_template = lecture_queue_template
        self._lecture_routing_key_template = lecture_routing_key_template

        self._conn: aio_pika.RobustConnection | None = None
        self._channel: aio_pika.abc.AbstractRobustChannel | None = None
        self._exchange: aio_pika.Exchange | None = None

        self._bindings: dict[str, LectureBinding] = {}
        self._lock = asyncio.Lock()

    async def connect(self) -> None:
        try:
            self._conn = await aio_pika.connect_robust(self._url)
        except Exception as exc:
            event("rabbit_connection_failed", error_type=type(exc).__name__)
            raise RuntimeError("rabbit_connection_failed") from None
        self._channel = await self._conn.channel(publisher_confirms=True, on_return_raises=True)
        await self._channel.set_qos(prefetch_count=50)

        self._exchange = await self._channel.declare_exchange(
            self._exchange_name,
            self._exchange_type,
            durable=True,
        )

    async def close(self) -> None:
        if self._conn:
            await self._conn.close()

    def active_lectures(self) -> list[str]:
        return sorted(self._bindings.keys())

    def is_lecture_active(self, lecture_id: str) -> bool:
        return lecture_id in self._bindings

    def lecture_binding(self, lecture_id: str) -> LectureBinding | None:
        return self._bindings.get(lecture_id)

    def _queue_name(self, lecture_id: str) -> str:
        return self._lecture_queue_template.format(lecture_id=lecture_id)

    def _routing_key(self, lecture_id: str) -> str:
        return self._lecture_routing_key_template.format(lecture_id=lecture_id)

    async def start_lecture(
        self,
        lecture_id: str,
        *,
        durable: bool = True,
        auto_delete: bool = False,
        expires_ms: int | None = None,
        message_ttl_ms: int | None = None,
    ) -> LectureBinding:
        if not self._exchange or not self._channel:
            raise RuntimeError("publisher not connected")

        async with self._lock:
            existing = self._bindings.get(lecture_id)
            if existing:
                return existing

            run_id = str(uuid.uuid4())
            queue_name = f"{self._queue_name(lecture_id)}.{run_id}"
            routing_key = f"{self._routing_key(lecture_id)}.{run_id}"

            # Retire orphaned queues after a process restart. Active consumers prevent expiration.
            arguments: dict[str, Any] = {"x-expires": 24 * 60 * 60 * 1000}
            if expires_ms is not None:
                arguments["x-expires"] = int(expires_ms)
            if message_ttl_ms is not None:
                arguments["x-message-ttl"] = int(message_ttl_ms)

            queue = await self._channel.declare_queue(
                queue_name,
                durable=durable,
                auto_delete=auto_delete,
                arguments=arguments or None,
            )
            await queue.bind(self._exchange, routing_key=routing_key)

            binding = LectureBinding(
                lecture_id=lecture_id,
                run_id=run_id,
                queue_name=queue_name,
                routing_key=routing_key,
                queue=queue,
            )
            self._bindings[lecture_id] = binding
            event("tracking_queue_started", lecture_id)
            return binding

    async def end_lecture(self, lecture_id: str, *, if_unused: bool = False, if_empty: bool = False, run_id: str | None = None) -> bool:
        async with self._lock:
            binding = self._bindings.get(lecture_id)
            if binding is None:
                return False
            if run_id is not None and binding.run_id != run_id:
                raise ValueError("lecture_run_changed")
            del self._bindings[lecture_id]

        deleted_ok = True

        if self._exchange:
            try:
                await binding.queue.unbind(self._exchange, routing_key=binding.routing_key)
            except Exception:
                pass

        try:
            await binding.queue.delete(if_unused=if_unused, if_empty=if_empty)
        except Exception:
            deleted_ok = False

        event("tracking_queue_stopped", lecture_id, deleted=deleted_ok)
        return deleted_ok

    async def publish_face_jpeg(self, lecture_id: str, jpeg_bytes: bytes, metadata: dict | None, *, run_id: str | None = None) -> None:
        if not self._exchange:
            raise RuntimeError("publisher not connected")

        binding = self._bindings.get(lecture_id)
        if not binding:
            raise RuntimeError(f"lecture not started: {lecture_id}")
        if run_id is not None and binding.run_id != run_id:
            raise RuntimeError("lecture_run_changed")

        request_id = (metadata or {}).get("request_id") or str(uuid.uuid4())
        log_fields = {key: metadata[key] for key in
                      ("type", "camera_source", "frame_wh", "crop_wh", "idx", "track_id",
                       "stream_id", "frame_sequence")
                      if metadata and key in metadata}

        if _BINARY_AMQP:
            # Бинарный формат: raw JPEG в body, метаданные в headers.
            # Списки и dict-ы сериализуем в JSON-строки, чтобы влезли в AMQP headers.
            headers: dict[str, Any] = {
                "request_id": request_id,
                "lecture_id": lecture_id,
            }
            if metadata:
                for k, v in metadata.items():
                    if k in {"request_id", "lecture_id", "image_b64"}:
                        continue
                    if k == "ts":
                        # AMQP field tables may encode a Python float as single precision.
                        headers[k] = str(v)
                    elif isinstance(v, (list, tuple, dict)):
                        headers[k] = json.dumps(v)
                    else:
                        headers[k] = v
            msg = aio_pika.Message(
                body=jpeg_bytes,
                content_type="image/jpeg",
                headers=headers,
                delivery_mode=aio_pika.DeliveryMode.PERSISTENT,
            )
            try:
                confirmation = await self._exchange.publish(msg, routing_key=binding.routing_key, mandatory=True)
                if not isinstance(confirmation, Basic.Ack):
                    raise RuntimeError("crop_unconfirmed")
                event("crop_published", lecture_id, request_id=request_id, bytes=len(jpeg_bytes),
                      outcome="queued", run_id=binding.run_id, **log_fields)
            except Exception as exc:
                event("crop_publish_failed", lecture_id, request_id=request_id,
                      error_type=type(exc).__name__, **log_fields)
                raise RuntimeError("crop_publish_failed") from None
            return

        # Legacy: JSON+base64 (back-compat для старых консьюмеров).
        image_b64 = base64.b64encode(jpeg_bytes).decode("ascii")
        message_data: dict[str, Any] = {
            "request_id": request_id,
            "image_b64": image_b64,
            "lecture_id": lecture_id,
        }
        if metadata:
            message_data.update({k: v for k, v in metadata.items() if k not in {"request_id", "lecture_id", "image_b64"}})
        json_body = json.dumps(message_data).encode("utf-8")
        msg = aio_pika.Message(
            body=json_body,
            content_type="application/json",
            headers={"lecture_id": lecture_id},
            delivery_mode=aio_pika.DeliveryMode.PERSISTENT,
        )
        try:
            confirmation = await self._exchange.publish(msg, routing_key=binding.routing_key, mandatory=True)
            if not isinstance(confirmation, Basic.Ack):
                raise RuntimeError("crop_unconfirmed")
            event("crop_published", lecture_id, request_id=request_id, bytes=len(jpeg_bytes),
                  outcome="queued", **log_fields)
        except Exception as exc:
            event("crop_publish_failed", lecture_id, request_id=request_id,
                  error_type=type(exc).__name__, **log_fields)
            raise RuntimeError("crop_publish_failed") from None
