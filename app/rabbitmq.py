from __future__ import annotations

import asyncio
import base64
import json
import os
import uuid
from .logging_utils import event
from collections import Counter
from dataclasses import dataclass, field
from typing import Any

import aio_pika
from aiormq.exceptions import AMQPConnectionError, ChannelInvalidStateError, DeliveryError, PublishError
from pamqp.commands import Basic

# По умолчанию используем бинарный формат (raw JPEG в body, метаданные в headers).
# Старый JSON+base64 формат можно вернуть через BINARY_AMQP=0 — он остаётся как fallback.
_BINARY_AMQP = os.getenv("BINARY_AMQP", "1") == "1"


@dataclass
class LectureBinding:
    lecture_id: str
    run_id: str
    queue_name: str
    routing_key: str
    queue: aio_pika.Queue
    drain_version: int = 0
    admitted: bool = True
    sealed: bool = False
    processing_completed: bool = False
    drain_progress: dict = field(default_factory=dict)
    inflight: set[asyncio.Task] = field(default_factory=set)
    publishing_bytes: int = 0
    publish_counts: Counter = field(default_factory=Counter)
    stream_closures: set[asyncio.Event] = field(default_factory=set)
    admission_closed: asyncio.Event = field(default_factory=asyncio.Event)
    recovered: bool = False
    delivery_error: str | None = None


class ConsumerUnavailable(RuntimeError):
    """The input queue exists but has no unique consumer."""


class CropPublishError(RuntimeError):
    def __init__(self, outcome: str):
        super().__init__("crop_publish_failed")
        self.outcome = outcome


class FacePublisher:
    def __init__(
        self,
        url: str,
        exchange_name: str,
        *,
        exchange_type: aio_pika.ExchangeType = aio_pika.ExchangeType.DIRECT,
        lecture_queue_template: str = "faces.queue.lecture.{lecture_id}",
        lecture_routing_key_template: str = "lecture.{lecture_id}.face",
        fail_on_unroutable: bool = False,
    ):
        self._url = url
        self._exchange_name = exchange_name
        self._exchange_type = exchange_type
        self._lecture_queue_template = lecture_queue_template
        self._lecture_routing_key_template = lecture_routing_key_template
        self._fail_on_unroutable = fail_on_unroutable

        self._conn: aio_pika.RobustConnection | None = None
        self._channel: aio_pika.abc.AbstractRobustChannel | None = None
        self._exchange: aio_pika.Exchange | None = None

        self._bindings: dict[str, LectureBinding] = {}
        self._ending: set[str] = set()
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

    def is_lecture_ending(self, lecture_id: str) -> bool:
        return lecture_id in self._ending

    def begin_end_lecture(self, lecture_id: str, run_id: str | None) -> LectureBinding | None:
        binding = self.lecture_binding(lecture_id)
        if binding is not None:
            if run_id is not None and binding.run_id != run_id:
                raise ValueError("lecture_run_changed")
            self._ending.add(lecture_id)
            binding.admission_closed.set()
        return binding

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
        admitted: bool = True,
        run_id: str | None = None,
    ) -> LectureBinding:
        if not self._exchange or not self._channel:
            raise RuntimeError("publisher not connected")

        async with self._lock:
            if self.is_lecture_ending(lecture_id):
                raise RuntimeError("lecture_ending")
            existing = self._bindings.get(lecture_id)
            if existing:
                if run_id is not None and run_id != existing.run_id:
                    raise ValueError("lecture_run_changed")
                return existing

            run_id = run_id or str(uuid.uuid4())
            queue_name = f"{self._queue_name(lecture_id)}.{run_id}"
            routing_key = f"{self._routing_key(lecture_id)}.{run_id}"

            arguments: dict[str, Any] = {}
            if expires_ms is not None:
                arguments["x-expires"] = int(expires_ms)
            if message_ttl_ms is not None:
                arguments["x-message-ttl"] = int(message_ttl_ms)

            queue = await self._channel.declare_queue(
                queue_name,
                durable=durable,
                auto_delete=auto_delete,
                arguments=arguments or None,
                # Restoring a deleted queue would disguise loss of confirmed crops.
                robust=False,
            )
            await queue.bind(self._exchange, routing_key=routing_key, robust=False)

            binding = LectureBinding(
                lecture_id=lecture_id,
                run_id=run_id,
                queue_name=queue_name,
                routing_key=routing_key,
                queue=queue,
                admitted=admitted,
            )
            self._bindings[lecture_id] = binding
            event("tracking_queue_started", lecture_id)
            return binding

    async def inspect_running_queue(self, lecture_id: str, run_id: str) -> LectureBinding:
        """Passive AMQP declare checks the queue, not its bindings.

        Never bind or send a probe. A mandatory return on real work fences
        the whole recovered run, including sockets other than the sender.
        """
        if not self._conn or not self._channel or not self._exchange:
            raise RuntimeError("publisher not connected")
        queue_name = f"{self._queue_name(lecture_id)}.{run_id}"
        # A failed passive lookup closes its AMQP channel. Isolate it from the
        # shared publisher and never register the queue for automatic restore.
        async with self._conn.channel(publisher_confirms=False) as probe:
            existing = await probe.declare_queue(queue_name, passive=True, robust=False)
            # The v1 recognizer consumes exclusively. A queue with no consumer
            # can outlive the worker that reported a running session.
            if existing.declaration_result.consumer_count != 1:
                raise ConsumerUnavailable("recognizer consumer unavailable")
        queue = await self._channel.get_queue(queue_name, ensure=False)
        return LectureBinding(
            lecture_id, run_id, queue_name, f"{self._routing_key(lecture_id)}.{run_id}",
            queue, drain_version=1, admitted=False, recovered=True,
        )

    def admit_recovered(self, binding: LectureBinding) -> None:
        """Commit a checked recovery under the caller's per-lecture operation lock."""
        if (binding.lecture_id in self._bindings or self.is_lecture_ending(binding.lecture_id)
                or binding.admission_closed.is_set() or binding.admitted):
            raise ValueError("lecture_run_changed")
        binding.admitted = True
        self._bindings[binding.lecture_id] = binding
        event("tracking_queue_recovered", binding.lecture_id, run_id=binding.run_id)

    async def recover_ending(self, lecture_id: str, run_id: str) -> LectureBinding:
        queue_name = f"{self._queue_name(lecture_id)}.{run_id}"
        # Never declare or restore the queue during recovery. Missing queues must
        # stay distinguishable from empty queues.
        queue = await self._channel.get_queue(queue_name, ensure=False)
        binding = LectureBinding(
            lecture_id, run_id, queue_name, f"{self._routing_key(lecture_id)}.{run_id}", queue, drain_version=1,
        )
        self._bindings[lecture_id] = binding
        self.begin_end_lecture(lecture_id, run_id)
        return binding

    async def seal_run(self, binding: LectureBinding) -> None:
        if binding.sealed:
            return

        # No await separates the admission check and registration in publish_face_jpeg.
        # Socket cancellation cannot cancel the registered publisher confirms.
        if binding.inflight:
            await asyncio.wait(binding.inflight)
        if binding.stream_closures:
            await asyncio.gather(*(closed.wait() for closed in binding.stream_closures))

        await binding.queue.unbind(self._exchange, routing_key=binding.routing_key)
        binding.sealed = True
        event("tracking_input_sealed", binding.lecture_id, run_id=binding.run_id,
              publications=dict(binding.publish_counts))

    async def end_lecture(self, lecture_id: str, *, if_unused: bool = False, if_empty: bool = False, run_id: str | None = None) -> bool:
        async with self._lock:
            binding = self.begin_end_lecture(lecture_id, run_id)
        if binding is None:
            return False
        try:
            async with asyncio.timeout(5):
                # DeleteOk also covers an absent queue. Use the robust channel
                # so a confirmed deletion removes the queue from its restore registry.
                await self._channel.queue_delete(binding.queue_name, if_unused=if_unused, if_empty=if_empty)
        except Exception as exc:
            event("tracking_queue_stop_pending", lecture_id, run_id=binding.run_id,
                  error_type=type(exc).__name__)
            return False
        async with self._lock:
            if self._bindings.get(lecture_id) is binding:
                del self._bindings[lecture_id]
                self._ending.discard(lecture_id)
        event("tracking_queue_stopped", lecture_id, run_id=binding.run_id, deleted=True)
        return True

    async def publish_face_jpeg(self, lecture_id: str, jpeg_bytes: bytes, metadata: dict | None, *, run_id: str | None = None) -> None:
        binding = self._bindings.get(lecture_id)

        def discarded(outcome: str) -> None:
            # Whitelist identifiers. In particular do not log the supplied headers or the crop.
            fields = {k: metadata[k] for k in ("request_id", "stream_id", "frame_sequence", "track_id")
                      if metadata and k in metadata}
            event("crop_discarded", lecture_id, outcome=outcome,
                  run_id=run_id if run_id is not None else (binding.run_id if binding else None), **fields)

        if not self._exchange:
            discarded("publisher_not_connected")
            raise RuntimeError("publisher not connected")
        if not binding:
            discarded("lecture_not_started")
            raise RuntimeError(f"lecture not started: {lecture_id}")
        if run_id is not None and binding.run_id != run_id:
            discarded("lecture_run_changed")
            raise RuntimeError("lecture_run_changed")
        if self.is_lecture_ending(lecture_id):
            discarded("lecture_ending")
            raise RuntimeError("lecture_ending")
        if not binding.admitted:
            if binding.delivery_error:
                discarded("delivery_failed")
                raise CropPublishError("delivery_failed")
            discarded("lecture_starting")
            raise RuntimeError("lecture_starting")

        # The task stays owned by the run when an HTTP/WS caller goes away.
        size = len(jpeg_bytes)
        if len(binding.inflight) >= 64 or binding.publishing_bytes + size > 16 * 1024 * 1024:
            binding.publish_counts["limit_before_send"] += 1
            discarded("limit_before_send")
            raise CropPublishError("limit_before_send")
        task = asyncio.create_task(self._publish(binding, jpeg_bytes, metadata))
        binding.inflight.add(task)
        binding.publishing_bytes += size

        def finished(publication: asyncio.Task) -> None:
            binding.inflight.discard(publication)
            binding.publishing_bytes -= size
            if not publication.cancelled():
                publication.exception()

        task.add_done_callback(finished)
        await asyncio.shield(task)

    @staticmethod
    def _message(lecture_id: str, request_id: str, jpeg_bytes: bytes, metadata: dict | None) -> aio_pika.Message:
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
        else:
            message_data = {
                "request_id": request_id,
                "image_b64": base64.b64encode(jpeg_bytes).decode("ascii"),
                "lecture_id": lecture_id,
            }
            if metadata:
                message_data.update({k: v for k, v in metadata.items() if k not in message_data})
            msg = aio_pika.Message(
                body=json.dumps(message_data).encode("utf-8"),
                content_type="application/json",
                headers={"lecture_id": lecture_id},
                delivery_mode=aio_pika.DeliveryMode.PERSISTENT,
            )
        return msg

    async def _publish(self, binding: LectureBinding, jpeg_bytes: bytes, metadata: dict | None) -> None:
        lecture_id = binding.lecture_id
        request_id = (metadata or {}).get("request_id") or str(uuid.uuid4())
        log_fields = {key: metadata[key] for key in
                      ("type", "camera_source", "frame_wh", "crop_wh", "idx", "track_id",
                       "stream_id", "frame_sequence")
                      if metadata and key in metadata}

        # A different publisher task may have received a return after this
        # task was registered but before it got its first event loop turn.
        if binding.delivery_error:
            event("crop_discarded", lecture_id, run_id=binding.run_id, request_id=request_id,
                  outcome="delivery_failed", **log_fields)
            raise CropPublishError("delivery_failed")
        try:
            msg = self._message(lecture_id, request_id, jpeg_bytes, metadata)
        except Exception:
            binding.publish_counts["serialization_failed"] += 1
            event("crop_discarded", lecture_id, run_id=binding.run_id, request_id=request_id,
                  outcome="serialization_failed", **{k: log_fields[k] for k in
                  ("stream_id", "track_id", "frame_sequence") if k in log_fields})
            raise CropPublishError("serialization_failed") from None
        log_fields.update(request_id=request_id, run_id=binding.run_id)
        binding.publish_counts["started"] += 1
        try:
            confirmation = await self._exchange.publish(
                msg, routing_key=binding.routing_key, mandatory=True, timeout=5,
            )
            if isinstance(confirmation, Basic.Ack):
                binding.publish_counts["confirmed"] += 1
                event("crop_published", lecture_id, bytes=len(jpeg_bytes), outcome="queued", **log_fields)
                return
            outcome = "nack" if isinstance(confirmation, (Basic.Nack, Basic.Reject)) else "unconfirmed"
            raise CropPublishError(outcome)
        except Exception as exc:
            if isinstance(exc, PublishError):
                outcome = "unroutable"
                # This task owns the confirm even if its caller timed out or
                # disconnected. Leave the binding registered for normal drain.
                if (binding.recovered or self._fail_on_unroutable) and not binding.delivery_error:
                    binding.delivery_error = outcome
                    binding.admitted = False
                    binding.admission_closed.set()
                    event("tracking_delivery_failed", lecture_id, reason=outcome, **log_fields)
            elif isinstance(exc, DeliveryError) and isinstance(exc.frame, (Basic.Nack, Basic.Reject)):
                outcome = "nack"
            elif isinstance(exc, TimeoutError):
                outcome = "confirm_timeout_unknown"
            elif isinstance(exc, (AMQPConnectionError, ConnectionError, OSError, ChannelInvalidStateError)):
                outcome = "connection_lost"
            elif isinstance(exc, CropPublishError):
                outcome = exc.outcome
            else:
                outcome = "publish_failed"
            binding.publish_counts[outcome] += 1
            event("crop_publish_failed", lecture_id, error_type=type(exc).__name__, outcome=outcome, **log_fields)
            if isinstance(exc, TimeoutError):
                raise
            raise CropPublishError(outcome) from None
