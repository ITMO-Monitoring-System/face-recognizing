import asyncio
import base64
import concurrent.futures
import json
import logging
import os
import queue
import re
import threading
import time
import traceback
from datetime import datetime, timezone
from contextlib import asynccontextmanager, contextmanager, suppress
from threading import RLock
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import quote
from uuid import UUID

from face_service.core.runtime import INFERENCE_WORKERS, inference_metrics, reset_inference_metrics
from face_service.core.message_context import observation_time, request_id_from_message

try:
    import uvloop
    asyncio.set_event_loop_policy(uvloop.EventLoopPolicy())
except ImportError:
    pass

import cv2
import numpy as np
import pika
import requests
from fastapi import FastAPI, HTTPException, Request, Response
from pydantic import BaseModel, Field
from redis.exceptions import RedisError

from face_service.core import recognize
from face_service.core.feedback import CropIdentity, FeedbackBuffer
from face_service.core.recognize import (
    DEFAULT_RECOGNITION_THRESHOLD,
    best_embedding_bytes,
    build_persons_index,
    recognize_b64,
    recognize_bytes,
)
from logic.dataset_store import (
    activate_dataset, clear_pending_match, delete_dataset, load_dataset, load_pending_match,
    make_redis, save_dataset, save_pending_match,
)
from face_service.core.retina_embending import get_app

class SafeJsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        message = record.getMessage()
        message = re.sub(r"(?i)\b(amqps?|postgres(?:ql)?|redis|https?)://[^\s/@:]+:[^\s/@]+@", r"\1://[REDACTED]@", message)
        try:
            event = json.loads(message)
            if not isinstance(event, dict) or "event" not in event:
                raise ValueError
        except ValueError:
            event = {"event": "legacy_log", "message": message}
        event.setdefault("timestamp", datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"))
        event.setdefault("level", record.levelname.lower())
        event.setdefault("service", "face_recognizing")
        if record.exc_info:
            event["exception_type"] = record.exc_info[0].__name__
            event["stack"] = [f"{frame.name}:{frame.lineno}" for frame in traceback.extract_tb(record.exc_info[2])]
        return json.dumps(event, ensure_ascii=False)


logging.basicConfig(level=logging.INFO, handlers=[logging.StreamHandler()])
for handler in logging.getLogger().handlers:
    handler.setFormatter(SafeJsonFormatter())
log = logging.getLogger("face-service")


def event(name: str, lecture_id: int, **fields: Any) -> None:
    log.info(json.dumps({"event": name, "lecture_id": lecture_id, **fields}, ensure_ascii=False))

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Fail before accepting traffic if weights cannot be loaded; get_app also
    # protects callers outside ASGI against concurrent initialization.
    await asyncio.to_thread(get_app)
    cleanup = asyncio.create_task(reconcile_galleries())
    try:
        yield
    finally:
        cleanup.cancel()
        with suppress(asyncio.CancelledError):
            await cleanup


app = FastAPI(lifespan=lifespan)
rdb = make_redis()

log = logging.getLogger(__name__)


def _strip_data_url(b64: str) -> str:
    if "," in b64 and b64.strip().lower().startswith("data:"):
        return b64.split(",", 1)[1]
    return b64

# -----------------------------
# Dataset API
# -----------------------------
class PersonIn(BaseModel):
    person_id: str = Field(..., min_length=1)
    embedding: List[float]


class DatasetIn(BaseModel):
    lecture_id: int
    persons: List[PersonIn]


class EmbeddingOut(BaseModel):
    ok: bool
    embedding: List[float]
    bbox: Optional[List[float]] = None


def backend_dataset_url() -> Optional[str]:
    base = os.getenv("BACKEND_URL")
    path = os.getenv("BACKEND_DATASET_PATH", "/api/service/dataset")
    if not base:
        return None
    return f"{base}{path}"


@app.post("/dataset")
def set_dataset(payload: DatasetIn):
    persons: Dict[str, List[np.ndarray]] = {}
    for p in payload.persons:
        emb = np.array(p.embedding, dtype=np.float32)
        persons.setdefault(p.person_id, []).append(emb)

    save_dataset(rdb, payload.lecture_id, persons)
    return {"ok": True, "lecture_id": payload.lecture_id, "persons_count": len(persons)}


@app.delete("/dataset/{lecture_id}")
def drop_dataset(lecture_id: int):
    deleted = delete_dataset(rdb, lecture_id)
    return {"ok": True, "lecture_id": lecture_id, "deleted": deleted}

@app.post("/api/embedding", response_model=EmbeddingOut)
async def embedding_from_bytes(request: Request):
    img_bytes = await request.body()

    if not img_bytes:
        raise HTTPException(status_code=400, detail="empty body")

    face = await asyncio.to_thread(best_embedding_bytes, img_bytes)
    if face is None:
        raise HTTPException(status_code=404, detail="no face detected")

    emb = face["embedding"].astype(np.float32).tolist()
    bbox = [float(x) for x in face["bbox"]]

    return {
        "ok": True,
        "embedding": emb,
        "bbox": bbox,
    }


def _abort_broker_transport(connection: pika.BlockingConnection) -> None:
    # Pika 1.3.2 close() waits for AMQP replies. The underlying adapter can
    # drop TCP on the I/O owner, returning unacknowledged deliveries to RabbitMQ.
    connection._impl._terminate_stream(pika.exceptions.StreamLostError("lecture connection interrupted"))


def _disconnect_broker(connection: pika.BlockingConnection | None) -> None:
    if connection is None or connection.is_closed:
        return
    try:
        _abort_broker_transport(connection)
        # Process the local abort and let BlockingConnection clean up its I/O loop.
        connection._flush_output(lambda: connection.is_closed)
    except pika.exceptions.AMQPError:
        pass


def _watch_broker_interrupt(connection: pika.BlockingConnection, interrupted) -> None:
    # Public Pika callbacks are deferred during synchronous AMQP RPCs. The
    # adapter timer also runs while waiting for queue declarations or confirms.
    adapter = connection._impl

    def check():
        if connection.is_closed:
            return
        if interrupted():
            _abort_broker_transport(connection)
        else:
            adapter._adapter_call_later(.1, check)

    adapter._adapter_call_later(.1, check)


class OutCtx:
    def __init__(self) -> None:
        self.conn: Optional[pika.BlockingConnection] = None
        self.ch: Optional[pika.channel.Channel] = None

    def close(self) -> None:
        try:
            _disconnect_broker(self.conn)
        except Exception:
            pass
        self.conn = None
        self.ch = None

# -----------------------------
# Lecture control API (multi-queue)
# -----------------------------
class LectureStartIn(BaseModel):
    lecture_id: int
    in_amqp_url: str = Field(..., min_length=1)
    in_queue: str = Field(..., min_length=1)
    threshold: float = DEFAULT_RECOGNITION_THRESHOLD
    run_id: UUID | None = None
    drain_version: int = Field(default=0, ge=0, le=1)


class LectureStopIn(BaseModel):
    lecture_id: int
    run_id: UUID | None = None
    abort: bool = False


class LectureDrainIn(BaseModel):
    lecture_id: int
    run_id: UUID


class LectureFeedbackIn(BaseModel):
    lecture_id: int
    run_id: str
    request_ids: list[str] = Field(max_length=128)


# -----------------------------
# Runtime state
# -----------------------------
_lectures_lock = threading.Lock()


class LectureRuntime:
    def __init__(
        self,
        lecture_id: int,
        in_amqp_url: str,
        in_queue: str,
        out_amqp_url: str,
        out_queue: str,
        threshold: float,
        run_id: str | None = None,
        drain_version: int = 0,
    ):
        self.run_id = run_id
        self.lecture_id = lecture_id
        self.in_amqp_url = in_amqp_url
        self.in_queue = in_queue
        self.out_amqp_url = out_amqp_url
        self.out_queue = out_queue
        self.threshold = threshold
        self.drain_version = drain_version
        self.outcome_version = 0
        self.feedback = FeedbackBuffer()

        self.thread: Optional[threading.Thread] = None
        self.in_conn: Optional[pika.BlockingConnection] = None
        self.in_ch: Optional[pika.channel.Channel] = None

        self.stop_event = threading.Event()
        self.registration_done = threading.Event()
        self.drain_requested = threading.Event()
        self.drain_completed = threading.Event()
        self.drain_error: str | None = None
        self.drain_stage = "starting"
        self.pending_deliveries = 0
        self.pending_observations = 0
        self.ready_deliveries: int | None = None
        self.running: bool = False
        self.last_error: Optional[str] = None

    def request_stop(self) -> None:
        self.stop_event.set()
        self.feedback.close()


_lectures: Dict[int, LectureRuntime] = {}

_last_results_lock = threading.Lock()
_last_results: Dict[int, Dict[str, Any]] = {}  # lecture_id -> last result


# -----------------------------
# RabbitMQ helpers
# -----------------------------
def _make_blocking_conn(amqp_url: str, output: bool = False) -> pika.BlockingConnection:
    params = pika.URLParameters(amqp_url)
    params.heartbeat = 30
    params.blocked_connection_timeout = 30
    # Retry orchestration belongs to the stop-aware lecture/output loops.
    # A single blocking TCP/AMQP handshake must also have a finite deadline.
    params.socket_timeout = 2
    params.stack_timeout = 5
    params.connection_attempts = 1
    params.retry_delay = 0
    if output:
        params.blocked_connection_timeout = 2
    return pika.BlockingConnection(params)


def _test_rabbit_connect(amqp_url: str) -> None:
    params = pika.URLParameters(amqp_url)
    params.socket_timeout = 5
    params.connection_attempts = 1
    params.retry_delay = 0
    conn = pika.BlockingConnection(params)
    conn.close()


# -----------------------------
# OUT / Backend (Artem) helpers
# -----------------------------
def resolve_out_amqp_url_from_env() -> str:
    out_amqp_url = os.getenv("OUT_AMQP_URL")
    if not out_amqp_url:
        raise ValueError("OUT_AMQP_URL is not configured")
    return out_amqp_url


def resolve_out_queue_for_lecture(lecture_id: int) -> str:
    prefix = os.getenv("OUT_QUEUE_PREFIX")
    if not prefix:
        raise ValueError("OUT_QUEUE_PREFIX is not configured")
    return f"{prefix}.{lecture_id}"


def backend_cfg() -> Tuple[Optional[str], str, str]:
    base = os.getenv("BACKEND_URL")
    start_path = os.getenv("BACKEND_START_PATH", "/api/service/lecture/start")
    stop_path = os.getenv("BACKEND_STOP_PATH", "/api/service/lecture/stop")
    return base, start_path, stop_path


def _lecture_id_payload_value(lecture_id: int) -> int:
    return lecture_id


def _pick_best_match(faces: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    matched_faces = [face for face in faces if face.get("matched")]
    if not matched_faces:
        return None
    return max(matched_faces, key=lambda face: float(face.get("confidence") or face.get("score") or -1.0))


def notify_backend_start(lecture_id: int, out_queue: str, run_id: str | None) -> None:
    base, start_path, _ = backend_cfg()
    if not base:
        return
    try:
        response = requests.post(
            f"{base}{start_path}",
            json={"lecture_id": _lecture_id_payload_value(lecture_id), "queue": out_queue, **({"run_id": run_id} if run_id else {})},
            timeout=5,
        )
        response.raise_for_status()
        event("backend_start_notified", lecture_id, status=response.status_code)
    except Exception as e:
        log.warning("[lecture=%s] backend start notify failed: %s", lecture_id, type(e).__name__)


def notify_backend_stop(lecture_id: int, out_queue: str, run_id: str | None) -> None:
    base, _, stop_path = backend_cfg()
    if not base:
        return
    try:
        response = requests.post(
            f"{base}{stop_path}",
            json={"lecture_id": _lecture_id_payload_value(lecture_id), "queue": out_queue, **({"run_id": run_id} if run_id else {})},
            timeout=5,
        )
        response.raise_for_status()
        event("backend_stop_notified", lecture_id, status=response.status_code)
    except Exception as e:
        log.warning("[lecture=%s] backend stop notify failed: %s", lecture_id, type(e).__name__)


def backend_run_payload(rt: LectureRuntime) -> dict:
    return {"lecture_id": rt.lecture_id, "run_id": rt.run_id, "queue": rt.out_queue}


_gallery_locks: dict[int, tuple[Any, int]] = {}


@contextmanager
def gallery_operation(lecture_id: int):
    # Serialize preparation, promotion and retirement for one lecture only.
    # No broker, Redis or HTTP operation holds the global runtime lock.
    with _lectures_lock:
        lock, users = _gallery_locks.get(lecture_id, (RLock(), 0))
        _gallery_locks[lecture_id] = (lock, users + 1)
    try:
        with lock:
            yield
    finally:
        with _lectures_lock:
            _, users = _gallery_locks[lecture_id]
            if users == 1:
                del _gallery_locks[lecture_id]
            else:
                _gallery_locks[lecture_id] = (lock, users - 1)


def cleanup_run_gallery(lecture_id: int, run_id: str) -> bool:
    # Called only after a terminal decision. Redis itself supplies the durable
    # retry list: a failed DEL leaves the exact key visible to the next SCAN.
    with gallery_operation(lecture_id):
        try:
            if delete_dataset(rdb, lecture_id, run_id):
                event("recognition_gallery_removed", lecture_id, run_id=run_id)
            return True
        except RedisError as exc:
            event("recognition_gallery_cleanup_failed", lecture_id, run_id=run_id, error_type=type(exc).__name__)
            return False


def gallery_state(lecture_id: int, run_id: str) -> str:
    base, _, _ = backend_cfg()
    response = requests.get(f"{base}/api/service/lecture/{lecture_id}/runs/{run_id}/drain", timeout=2)
    if response.status_code == 404:
        return "unregistered"
    data = response.json()
    if not isinstance(data, dict) or data.get("drain_version") != 1:
        raise ValueError("invalid drain state")
    if response.status_code == 409 and data.get("state") == "interrupted":
        return "interrupted"
    response.raise_for_status()
    if response.status_code == 200:
        if data.get("completed") is True and data.get("state") == "completed":
            return "completed"
        if data.get("completed") is False and data.get("state") == "running":
            return "running"
    raise ValueError("unconfirmed drain state")


def reconcile_gallery(lecture_id: int, run_id: str) -> bool:
    with gallery_operation(lecture_id):
        state = gallery_state(lecture_id, run_id)
        if state == "running":
            # Registration may have committed even if the HTTP response was lost.
            activate_dataset(rdb, lecture_id, run_id)
            return False
        if state == "unregistered":
            return False
        if state == "interrupted":
            with _lectures_lock:
                rt = _lectures.get(lecture_id)
                if rt and rt.run_id == run_id:
                    rt.request_stop()
                    rt.running = False
        return cleanup_run_gallery(lecture_id, run_id)


def sweep_galleries() -> None:
    for raw in rdb.scan_iter(match="persons:*:*", count=64):
        key = raw.decode("ascii", errors="replace") if isinstance(raw, bytes) else raw
        match = re.fullmatch(r"persons:([0-9]+):([0-9a-f-]{36})", key)
        if not match:
            continue
        lecture_id, run_id = int(match[1]), match[2]
        try:
            if str(UUID(run_id)) == run_id:
                reconcile_gallery(lecture_id, run_id)
        except (requests.RequestException, ValueError, RedisError) as exc:
            event("recognition_gallery_check_failed", lecture_id, run_id=run_id, error_type=type(exc).__name__)


async def reconcile_galleries() -> None:
    while True:
        try:
            await asyncio.to_thread(sweep_galleries)
        except RedisError as exc:
            log.warning("Gallery sweep unavailable: %s", type(exc).__name__)
        await asyncio.sleep(30)


def register_drain_run(rt: LectureRuntime) -> bool:
    base, start_path, _ = backend_cfg()
    response = requests.post(
        f"{base}{start_path}", json={**backend_run_payload(rt), "drain_version": 1}, timeout=2,
    )
    if response.status_code == 409:
        state = response.json()
        if isinstance(state, dict) and state.get("drain_version") == 1 and state.get("state") == "interrupted":
            cleanup_run_gallery(rt.lecture_id, rt.run_id)
            raise HTTPException(status_code=409, detail="lecture_run_aborted")
    response.raise_for_status()
    state = response.json()
    if not isinstance(state, dict) or state.get("drain_version") != 1:
        # Older backends accepted the registration as a legacy run.
        notify_backend_stop(rt.lecture_id, rt.out_queue, rt.run_id)
        raise HTTPException(status_code=503, detail="backend_drain_version_unsupported")
    rt.outcome_version = state.get("outcome_version", 0)
    return state.get("completed") is True


def backend_drain_state(lecture_id: int, run_id: str) -> bool:
    base, _, _ = backend_cfg()
    if not base:
        return False
    response = requests.get(f"{base}/api/service/lecture/{lecture_id}/runs/{run_id}/drain", timeout=1)
    if response.status_code == 404:
        return False
    if response.status_code == 409:
        raise HTTPException(status_code=409, detail="lecture_run_aborted")
    response.raise_for_status()
    state = response.json()
    return isinstance(state, dict) and state.get("drain_version") == 1 and state.get("completed") is True


def backend_observation_committed(rt: LectureRuntime, request_id: str) -> bool:
    base, _, _ = backend_cfg()
    response = requests.get(
        f"{base}/api/service/lecture/{rt.lecture_id}/runs/{rt.run_id}/observations/{quote(request_id, safe='')}",
        timeout=1,
    )
    if response.status_code == 404:
        return False
    response.raise_for_status()
    return response.status_code == 200


def backend_observation_outcome(rt: LectureRuntime, request_id: str) -> tuple[str, str | None]:
    # Old backends only confirm a successful commit. Never interpret a plain 200
    # or a transport error as a refusal.
    if rt.outcome_version == 0:
        return ("committed" if backend_observation_committed(rt, request_id) else "pending"), None
    base, _, _ = backend_cfg()
    response = requests.get(
        f"{base}/api/service/lecture/{rt.lecture_id}/runs/{rt.run_id}/outcomes/{quote(request_id, safe='')}",
        timeout=1,
    )
    if response.status_code == 404:
        return "pending", None
    response.raise_for_status()
    data = response.json()
    if (response.status_code != 200 or not isinstance(data, dict) or data.get("outcome_version") != 1
            or data.get("lecture_id") != rt.lecture_id or data.get("run_id") != rt.run_id
            or data.get("request_id") != request_id):
        raise ValueError("invalid observation response")
    outcome, reason = data.get("outcome"), data.get("reason")
    if outcome in ("committed", "pending") and reason is None:
        return outcome, None
    if outcome == "rejected" and reason in ("student_missing", "invalid_result"):
        return outcome, reason
    raise ValueError("unknown observation outcome")


def complete_backend_drain(rt: LectureRuntime) -> bool:
    base, _, _ = backend_cfg()
    response = requests.post(
        f"{base}/api/service/lecture/drain/complete", json=backend_run_payload(rt), timeout=1,
    )
    response.raise_for_status()
    state = response.json()
    return isinstance(state, dict) and state.get("drain_version") == 1 and state.get("completed") is True


# -----------------------------
# Consumer loop per lecture
# -----------------------------
class ResultPublisher:
    """One output-channel owner; input heartbeats continue throughout retries.

    At most prefetch results (including the active one) can be retained. The
    serialized bytes and message ID are immutable across every retry. Stopping
    releases waiters without ACK; the input broker owns redelivery.
    """
    def __init__(self, rt: LectureRuntime, capacity: int):
        self.rt = rt
        self.jobs = queue.Queue(maxsize=capacity)
        self.slots = threading.BoundedSemaphore(capacity)
        self.stopped = threading.Event()
        self.lock = threading.Lock()
        self.ready = concurrent.futures.Future()
        self.thread = threading.Thread(target=self._run, name=f"out-{rt.lecture_id}", daemon=True)
        self.thread.start()

    def submit(self, payload):
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        with self.lock:
            if self.stopped.is_set() or self.rt.stop_event.is_set():
                raise RuntimeError("lecture_stopping")
            if not self.slots.acquire(blocking=False):
                raise RuntimeError("pending_results_limit")
            done = concurrent.futures.Future()
            self.jobs.put_nowait((body, payload.get("request_id"), payload.get("person_id"), done, time.monotonic()))
            return done

    def _wait_for_stop(self, delay):
        deadline = time.monotonic() + delay
        while not self.stopped.is_set() and not self.rt.stop_event.is_set():
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return False
            self.stopped.wait(min(.1, remaining))
        return True

    def _run(self):
        ctx = OutCtx()

        def ensure_ready():
            if ctx.conn and ctx.ch and not ctx.conn.is_closed and not ctx.ch.is_closed:
                return
            ctx.close()
            ctx.conn = _make_blocking_conn(self.rt.out_amqp_url, True)
            _watch_broker_interrupt(ctx.conn, lambda: self.stopped.is_set() or self.rt.stop_event.is_set())
            ctx.ch = ctx.conn.channel()
            ctx.ch.queue_declare(queue=self.rt.out_queue, durable=True)
            ctx.ch.confirm_delivery()

        try:
            startup_attempt = 0
            while not self.stopped.is_set() and not self.rt.stop_event.is_set():
                try:
                    ensure_ready()
                    self.ready.set_result(True)
                    break
                except Exception as exc:
                    startup_attempt += 1
                    self.rt.last_error = f"OUT connect failed: {type(exc).__name__}"
                    event("recognition_output_connecting", self.rt.lecture_id, run_id=self.rt.run_id,
                          error_type=type(exc).__name__, attempt=startup_attempt)
                    ctx.close()
                    delay = (0.25, 0.5, 1.0)[startup_attempt - 1] if startup_attempt <= 3 else 2.0
                    if self._wait_for_stop(delay):
                        return
            if not self.ready.done():
                return
            while not self.stopped.is_set() and not self.rt.stop_event.is_set():
                try:
                    body, request_id, person_id, done, submitted = self.jobs.get(timeout=0.1)
                except queue.Empty:
                    # Service the output connection's own heartbeat while idle.
                    if ctx.conn and not ctx.conn.is_closed:
                        try:
                            ctx.conn.process_data_events(time_limit=0)
                        except Exception:
                            ctx.close()
                    continue
                confirmed = False
                attempt = 0
                try:
                    while not self.stopped.is_set() and not self.rt.stop_event.is_set():
                        attempt += 1
                        started = time.monotonic()
                        try:
                            ensure_ready()
                            if self.stopped.is_set() or self.rt.stop_event.is_set():
                                break
                            confirmation = ctx.ch.basic_publish(
                                exchange="", routing_key=self.rt.out_queue, body=body,
                                mandatory=True,
                                properties=pika.BasicProperties(
                                    delivery_mode=2, message_id=request_id, content_type="application/json",
                                ),
                            )
                            # BlockingChannel waits for confirmation inside basic_publish.
                            # Nacks and Basic.Return normally raise; False is also a failure.
                            if confirmation is False:
                                raise RuntimeError("result_nacked")
                            confirmed = True
                            event("recognition_published", self.rt.lecture_id, run_id=self.rt.run_id,
                                  request_id=request_id, person_id=person_id, outcome="confirmed", attempt=attempt,
                                  publish_confirm_ms=round((time.monotonic() - started) * 1000, 2),
                                  result_wait_ms=round((time.monotonic() - submitted) * 1000, 2))
                            break
                        except Exception as exc:
                            self.rt.last_error = f"OUT publish failed: {type(exc).__name__}"
                            event("recognition_publish_failed", self.rt.lecture_id, run_id=self.rt.run_id,
                                  request_id=request_id, person_id=person_id,
                                  error_type=type(exc).__name__, attempt=attempt)
                            ctx.close()
                            delay = (0.25, 0.5, 1.0)[attempt - 1] if attempt <= 3 else 2.0
                            if self._wait_for_stop(delay):
                                break
                finally:
                    self.slots.release()
                    done.set_result(confirmed)
                    self.jobs.task_done()
        finally:
            if not self.ready.done():
                self.ready.set_result(False)
            ctx.close()  # All output Pika calls, including close, stay on this thread.
            with self.lock:
                self.stopped.set()
            while True:
                try:
                    _, _, _, done, _ = self.jobs.get_nowait()
                except queue.Empty:
                    break
                done.set_result(False)
                self.slots.release()
                self.jobs.task_done()

    def close(self):
        with self.lock:
            self.stopped.set()
        self.thread.join(timeout=6)
        if self.thread.is_alive():
            event("recognition_output_stopping", self.rt.lecture_id, run_id=self.rt.run_id)


def run_lecture_consumer(rt: LectureRuntime) -> None:
    rt.running = True

    # Load dataset once into memory — avoids Redis round-trip on every frame
    try:
        if rt.drain_version:
            persons_cache = load_dataset(rdb, rt.lecture_id, rt.run_id)
            if persons_cache is None:
                raise RuntimeError("run_gallery_missing")
        else:
            persons_cache = load_dataset(rdb, rt.lecture_id)
    except Exception as exc:
        rt.last_error = type(exc).__name__
        rt.running = False
        event("recognition_gallery_unavailable", rt.lecture_id, run_id=rt.run_id, error_type=rt.last_error)
        return
    log.info("[lecture=%s] persons_cache loaded: %s persons", rt.lecture_id, len(persons_cache) if persons_cache else 0)

    # Build normalized embedding index once for the whole lecture — reused across all frames
    persons_index = build_persons_index(persons_cache) if persons_cache else (None, None, None)
    # Recognition uses the prebuilt matrix. Release the duplicate source arrays.
    persons_cache = {}
    if persons_index[0] is not None:
        log.info(
            "[lecture=%s] persons_index built: %s unique ids, %s total embeddings",
            rt.lecture_id,
            len(persons_index[2]),
            persons_index[0].shape[0],
        )

    # Keep per-lecture IO/ack lifecycle; a shared budget in recognize_bytes
    # limits actual CPU work across ALL lectures and HTTP embedding requests.
    num_workers = INFERENCE_WORKERS
    executor = concurrent.futures.ThreadPoolExecutor(
        max_workers=num_workers,
        thread_name_prefix=f"rec-{rt.lecture_id}",
    )
    persistence = concurrent.futures.ThreadPoolExecutor(
        max_workers=num_workers, thread_name_prefix=f"visit-{rt.lecture_id}",
    ) if rt.drain_version else None

    output: ResultPublisher | None = None
    backend_started = bool(rt.drain_version)
    deliveries_lock = threading.Lock()
    deliveries_idle = threading.Event()
    deliveries_idle.set()
    pending_deliveries = set()
    deferred_acks = set()
    reconnect_requested = threading.Event()

    def update_pending():
        rt.pending_deliveries = len(pending_deliveries)
        if not pending_deliveries:
            deliveries_idle.set()

    def do_recognize(body: bytes, content_type: Optional[str], headers: Optional[dict], ctx: str,
                     submitted: float, crop_identity: CropIdentity | None) -> Dict[str, Any]:
        """CPU-bound work: runs in executor thread. No pika access here.

        Поддерживает два формата сообщения:
        - content_type=image/jpeg → raw JPEG в body, метаданные в headers (новый).
        - JSON-объект в body с ключом image_b64 (legacy).
        """
        started = time.monotonic()
        reset_inference_metrics()
        worker_queue_wait_ms = (started - submitted) * 1000
        request_id = request_id_from_message(body, content_type, headers)
        outcome = "no_face"
        person_id = None
        threshold_used = None
        faces = []
        face_count = 0
        best_score = None
        runner_up_score = None
        score_margin = None
        detection_score = None
        captured_at = None
        try:
            is_binary = content_type == "image/jpeg"
            metadata = (headers or {}) if is_binary else json.loads(body.decode("utf-8"))
            captured_at = metadata.get("ts")
            try:
                thr = float(metadata.get("threshold", rt.threshold))
            except (TypeError, ValueError):
                if not is_binary:
                    raise
                thr = rt.threshold
            threshold_used = thr

            image_b64 = None if is_binary else metadata.get("image_b64")
            if not is_binary and not image_b64:
                outcome = "invalid_payload"
                log.warning("[lecture=%s ctx=%s] no image_b64 keys=%s",
                            rt.lecture_id, ctx, list(metadata.keys()))
                return {"lecture_id": rt.lecture_id, "person_id": None, "request_id": request_id}

            if metadata.get("type") == "face_head_crop" and not recognize.DIRECT_RECOGNITION:
                face_bbox = metadata.get("face_bbox")
                if is_binary:
                    try:
                        face_bbox = json.loads(face_bbox)
                    except (TypeError, ValueError):
                        face_bbox = None
                jpeg = body if is_binary else base64.b64decode(_strip_data_url(image_b64))
                faces, face_count, reason = recognize.recognize_target_crop(jpeg, face_bbox, thr, persons_index)
                if reason is not None:
                    outcome = reason
            elif persons_index[0] is None:
                outcome = "no_dataset"
                return {"lecture_id": rt.lecture_id, "person_id": None, "request_id": request_id}
            elif is_binary:
                faces = recognize_bytes(body, persons_cache, threshold=thr, prebuilt_index=persons_index)
                face_count = len(faces)
            else:
                faces = recognize_b64(image_b64, persons_cache, threshold=thr, prebuilt_index=persons_index)
                face_count = len(faces)

            if faces:
                best_match = _pick_best_match(faces)
                if best_match:
                    person_id = best_match.get("person_id")
                    detection_score = best_match.get("det_score")
                ambiguous = [face for face in faces if face.get("outcome") == "ambiguous_match"]
                outcome = "match" if person_id else "ambiguous_match" if ambiguous else "no_match"
                candidates = [face for face in faces if isinstance(face.get("score"), (int, float))]
                reported = best_match or max(ambiguous or candidates, key=lambda face: face["score"], default=None)
                if reported is not None:
                    best_score = reported.get("score", reported.get("confidence"))
                    runner_up_score = reported.get("runner_up_score")
                    score_margin = reported.get("score_margin")

                # INFO-лог при no-match: видно best_score чтобы понять near-miss или совсем нет.
                if person_id is None:
                    scores = [round(float(f.get("score", 0.0)), 3) for f in faces[:3]]
                    log.info(
                        "[lecture=%s] no match: faces=%d best_scores=%s thr=%s",
                        rt.lecture_id, len(faces), scores, thr,
                    )

            result = {
                "lecture_id": rt.lecture_id, "person_id": person_id, "request_id": request_id,
                "observed_at": observation_time(captured_at),
            }
            if rt.run_id is not None:
                result["run_id"] = rt.run_id
            return result
        except Exception:
            log.exception("[lecture=%s ctx=%s] worker error", rt.lecture_id, ctx)
            outcome = "error"
            return {"lecture_id": rt.lecture_id, "person_id": None, "request_id": request_id}
        finally:
            fields = {"request_id": request_id, "outcome": outcome, "run_id": rt.run_id,
                      "duration_ms": round((time.monotonic() - started) * 1000, 2),
                      "face_count": face_count, "worker_queue_wait_ms": round(worker_queue_wait_ms, 2),
                      **{key: round(value, 2) for key, value in inference_metrics().items()}}
            if threshold_used is not None:
                fields["threshold"] = threshold_used
            if best_score is not None:
                fields["best_score"] = best_score
            if score_margin is not None:
                fields["runner_up_score"] = round(runner_up_score, 6)
                fields["score_margin"] = round(score_margin, 6)
            if detection_score is not None:
                fields["detection_score"] = detection_score
            if outcome == "match" and person_id:
                fields["person_id"] = person_id
            else:
                rt.feedback.remember(crop_identity, outcome)
            event("recognition_result", rt.lecture_id, **fields)

    def declare_input_queue(*, passive=True):
        try:
            if passive:
                return rt.in_ch.queue_declare(queue=rt.in_queue, passive=True)
            return rt.in_ch.queue_declare(queue=rt.in_queue, durable=True)
        except pika.exceptions.ChannelClosedByBroker as exc:
            if exc.reply_code != 404:
                raise
            if rt.drain_version:
                rt.drain_error = "input_queue_missing"
            event("recognition_input_queue_missing", rt.lecture_id, run_id=rt.run_id)
            return False

    def wait_for_output(publisher: ResultPublisher) -> bool:
        queue_check_interval = 1.0
        next_queue_check = time.monotonic() + queue_check_interval
        waited = False
        while not rt.stop_event.is_set() and (not publisher.ready.done() or not deliveries_idle.is_set()):
            rt.in_conn.process_data_events(time_limit=.1)
            if rt.stop_event.is_set():
                return False
            waited = True
            now = time.monotonic()
            if now >= next_queue_check:
                # There is no registered consumer yet to receive Basic.Cancel.
                if declare_input_queue() is False:
                    return False
                next_queue_check = now + queue_check_interval
        if rt.stop_event.is_set() or not publisher.ready.result():
            return False
        # Catch a deletion between the last check and output becoming ready.
        return not waited or declare_input_queue() is not False

    def confirm_backend_after_input_drained():
        rt.drain_stage = "waiting_for_backend_completion"
        started = time.monotonic()
        while not rt.stop_event.is_set():
            try:
                if complete_backend_drain(rt):
                    event("recognition_drain_completed", rt.lecture_id, run_id=rt.run_id,
                          finalize_wait_ms=round((time.monotonic() - started) * 1000, 2))
                    rt.drain_completed.set()
                    rt.running = False
                    cleanup_run_gallery(rt.lecture_id, rt.run_id)
                    return
            except (requests.RequestException, ValueError) as exc:
                rt.last_error = type(exc).__name__
            rt.stop_event.wait(.25)

    try:
        def on_message(ch, method, props, body: bytes):
            delivery_tag = method.delivery_tag
            ctx = str(delivery_tag)
            content_type = getattr(props, "content_type", None) if props else None
            headers = getattr(props, "headers", None) if props else None
            request_id = request_id_from_message(body, content_type, headers)
            crop_identity = CropIdentity.from_message(rt.run_id, request_id, body, content_type, headers)
            redelivered = getattr(method, "redelivered", False)
            event("crop_received", rt.lecture_id, run_id=rt.run_id, request_id=request_id, bytes=len(body),
                  redelivered=redelivered)

            completion = object()
            with deliveries_lock:
                pending_deliveries.add(completion)
                rt.pending_deliveries = len(pending_deliveries)
                deliveries_idle.clear()

            def finish_delivery():
                with deliveries_lock:
                    pending_deliveries.discard(completion)
                    deferred_acks.discard(completion)
                    update_pending()

            # Capture this exact input connection/channel; a late completion must
            # never ACK a delivery tag on a replacement connection.
            connection = rt.in_conn
            retry_signal = reconnect_requested
            if rt.stop_event.is_set() or retry_signal.is_set():
                finish_delivery()
                return
            submitted = time.monotonic()

            def recognize_delivery():
                # Preserve unresolved matches across redelivery even if model replay fails.
                if rt.drain_version and redelivered:
                    prior = load_pending_match(rdb, rt.run_id, request_id)
                    if prior is not None:
                        event("recognition_match_replayed", rt.lecture_id, run_id=rt.run_id, request_id=request_id)
                        return prior
                result = do_recognize(body, content_type, headers, ctx, submitted, crop_identity)
                if rt.drain_version and result.get("person_id"):
                    save_pending_match(rdb, rt.run_id, request_id, result)
                return result

            future = executor.submit(recognize_delivery)

            def ack_if_active():
                try:
                    if rt.stop_event.is_set() or retry_signal.is_set() or connection.is_closed or ch.is_closed:
                        return
                    ch.basic_ack(delivery_tag=delivery_tag)
                    event("recognition_input_acked", rt.lecture_id, run_id=rt.run_id, request_id=request_id)
                finally:
                    finish_delivery()

            def schedule_ack():
                with deliveries_lock:
                    alive = not (rt.stop_event.is_set() or retry_signal.is_set() or connection.is_closed)
                    if alive:
                        deferred_acks.add(completion)
                if not alive:
                    finish_delivery()
                    return
                try:
                    connection.add_callback_threadsafe(ack_if_active)
                except Exception:
                    event("recognition_ack_deferred", rt.lecture_id, request_id=request_id, run_id=rt.run_id)
                    retry_signal.set()
                    finish_delivery()

            def wait_for_observation():
                started = time.monotonic()
                event("recognition_waiting_for_observation", rt.lecture_id, run_id=rt.run_id, request_id=request_id)
                with deliveries_lock:
                    rt.pending_observations += 1
                try:
                    while not rt.stop_event.is_set() and not retry_signal.is_set() and not connection.is_closed:
                        try:
                            outcome, reason = backend_observation_outcome(rt, request_id)
                            if outcome != "pending":
                                clear_pending_match(rdb, rt.run_id, request_id)
                                rt.last_error = None
                                if outcome == "committed":
                                    rt.feedback.remember(crop_identity, "match")
                                name = "recognition_observation_confirmed" if outcome == "committed" else "recognition_observation_rejected"
                                event(name, rt.lecture_id, run_id=rt.run_id, request_id=request_id, reason=reason,
                                      wait_ms=round((time.monotonic() - started) * 1000, 2))
                                schedule_ack()
                                return
                        except (requests.RequestException, RedisError, ValueError) as exc:
                            rt.last_error = type(exc).__name__
                        rt.stop_event.wait(.2)
                finally:
                    with deliveries_lock:
                        rt.pending_observations -= 1
                finish_delivery()

            def published(done):
                if not done.result():
                    event("recognition_unacked_on_stop", rt.lecture_id, request_id=request_id, run_id=rt.run_id)
                    finish_delivery()
                    return
                if persistence is None:
                    rt.feedback.remember(crop_identity, "match")
                    schedule_ack()
                    return
                try:
                    persistence.submit(wait_for_observation)
                except RuntimeError:
                    retry_signal.set()
                    finish_delivery()

            def on_done(fut: concurrent.futures.Future):
                try:
                    result = fut.result()
                except concurrent.futures.CancelledError:
                    finish_delivery()
                    return
                except (RedisError, ValueError) as exc:
                    event("recognition_pending_match_unavailable", rt.lecture_id, run_id=rt.run_id,
                          request_id=request_id, error_type=type(exc).__name__)
                    retry_signal.set()
                    finish_delivery()
                    return
                except Exception:
                    log.exception("[lecture=%s] future error", rt.lecture_id)
                    result = {"lecture_id": rt.lecture_id, "person_id": None, "request_id": request_id}
                with _last_results_lock:
                    _last_results[rt.lecture_id] = result
                if not result.get("person_id"):
                    schedule_ack()
                    return
                if rt.stop_event.is_set() or connection.is_closed:
                    finish_delivery()
                    return  # Broker will redeliver the unacknowledged input crop.
                try:
                    output.submit(result).add_done_callback(published)
                except Exception as exc:
                    event("recognition_output_rejected", rt.lecture_id, request_id=request_id,
                          run_id=rt.run_id, error_type=type(exc).__name__)
                    # The input owner drops this connection and retries the same
                    # lecture run. Keep every rejected delivery unacknowledged.
                    retry_signal.set()
                    finish_delivery()

            future.add_done_callback(on_done)

        reconnect_attempt = 0
        input_drained = False
        while not rt.stop_event.is_set():
            try:
                if rt.in_conn is None:
                    reconnect_requested = threading.Event()
                    rt.in_conn = _make_blocking_conn(rt.in_amqp_url)
                    _watch_broker_interrupt(rt.in_conn, lambda retry=reconnect_requested:
                                            rt.stop_event.is_set() or retry.is_set())
                    if rt.stop_event.is_set():
                        break
                    rt.in_ch = rt.in_conn.channel()
                    if declare_input_queue(passive=rt.run_id is not None or backend_started) is False:
                        break
                    rt.in_ch.basic_qos(prefetch_count=num_workers)
                if rt.stop_event.is_set():
                    break
                if output is None:
                    output = ResultPublisher(rt, num_workers)
                # Keep the prefetch bound across connection generations and
                # service input heartbeats while the output owner catches up.
                if not wait_for_output(output) or rt.stop_event.is_set():
                    break
                if not backend_started:
                    notify_backend_start(rt.lecture_id, rt.out_queue, rt.run_id)
                    backend_started = True
                    log.info("[lecture=%s] consumer ready in_queue=%s out_queue=%s workers=%s",
                             rt.lecture_id, rt.in_queue, rt.out_queue, num_workers)
                if rt.stop_event.is_set():
                    break
                if rt.drain_version:
                    rt.in_ch.add_on_cancel_callback(lambda _frame, retry=reconnect_requested: retry.set())
                    rt.drain_stage = "draining" if rt.drain_requested.is_set() else "running"
                    consumer_tag = rt.in_ch.basic_consume(
                        queue=rt.in_queue, on_message_callback=on_message, exclusive=True,
                    )
                    next_queue_check = 0.0
                    while not rt.stop_event.is_set() and not reconnect_requested.is_set():
                        rt.in_conn.process_data_events(time_limit=.1)
                        if not rt.drain_requested.is_set() or reconnect_requested.is_set():
                            continue
                        now = time.monotonic()
                        if not deliveries_idle.is_set() and now < next_queue_check:
                            continue
                        status = declare_input_queue()
                        if status is False:
                            break
                        next_queue_check = now + .5
                        rt.ready_deliveries = status.method.message_count
                        if rt.ready_deliveries or not deliveries_idle.is_set():
                            continue
                        # The exclusive consumer owns every delivery. Cancel requeues
                        # deliveries buffered by Pika whose callbacks did not run.
                        # This same-channel RPC also follows all Basic.Acks on the wire.
                        rt.in_ch.basic_cancel(consumer_tag)
                        status = declare_input_queue()
                        if status is False:
                            break
                        rt.ready_deliveries = status.method.message_count
                        if rt.ready_deliveries or status.method.consumer_count:
                            consumer_tag = rt.in_ch.basic_consume(
                                queue=rt.in_queue, on_message_callback=on_message, exclusive=True,
                            )
                            continue
                        input_drained = True
                        event("recognition_input_drained", rt.lecture_id, run_id=rt.run_id,
                              ready=0, consumers=0, pending_deliveries=0)
                        break
                    if input_drained or rt.drain_error:
                        break
                else:
                    rt.in_ch.basic_consume(queue=rt.in_queue, on_message_callback=on_message)
                    if rt.stop_event.is_set():
                        break
                    rt.in_ch.start_consuming()
                if rt.stop_event.is_set():
                    break
                raise pika.exceptions.StreamLostError("input consumer exited")
            except Exception as exc:
                if rt.stop_event.is_set():
                    break
                reconnect_requested.set()
                with deliveries_lock:
                    # These callbacks belonged to the old Pika input owner.
                    # Its unacknowledged deliveries return to RabbitMQ.
                    pending_deliveries.difference_update(deferred_acks)
                    deferred_acks.clear()
                    update_pending()
                rt.last_error = type(exc).__name__
                event("recognition_input_reconnecting", rt.lecture_id, run_id=rt.run_id,
                      error_type=type(exc).__name__)
                _disconnect_broker(rt.in_conn)
                rt.in_conn = None
                rt.in_ch = None
                reconnect_attempt += 1
                if rt.stop_event.wait(min(2.0, .25 * reconnect_attempt)):
                    break

        if input_drained and not rt.stop_event.is_set():
            # There are no deliveries left to service on the input channel.
            _disconnect_broker(rt.in_conn)
            rt.in_conn = None
            rt.in_ch = None
            confirm_backend_after_input_drained()

    except Exception as e:
        rt.last_error = type(e).__name__
        log.exception("[lecture=%s] consumer stopped with error", rt.lecture_id)

    finally:
        rt.request_stop()
        # Stop ACKs first and close on the input owner to release unacked crops.
        _disconnect_broker(rt.in_conn)
        if output is not None:
            output.close()
        try:
            executor.shutdown(wait=True, cancel_futures=True)
        except Exception:
            pass
        if persistence is not None:
            persistence.shutdown(wait=True, cancel_futures=True)
        if backend_started and not rt.drain_version:
            notify_backend_stop(rt.lecture_id, rt.out_queue, rt.run_id)

        rt.in_conn = None
        rt.in_ch = None
        rt.running = False
        log.info("[lecture=%s] consumer stopped", rt.lecture_id)


# -----------------------------
# HTTP endpoints (start/stop/status)
# -----------------------------
def existing_lecture_start(payload: LectureStartIn, run_id: str | None):
    existing = _lectures.get(payload.lecture_id)
    if not existing or not existing.running:
        return None
    version = getattr(existing, "drain_version", 0)
    if (run_id is None and not version) or existing.run_id == run_id:
        if version != payload.drain_version:
            raise HTTPException(status_code=409, detail="lecture_run_drain_version_changed")
        if version and not existing.registration_done.is_set():
            raise HTTPException(status_code=503, detail="lecture_run_start_pending")
        return {
            "ok": True, "status": "already_running", "lecture_id": payload.lecture_id,
            **({"run_id": run_id} if run_id else {}),
            **({"drain_version": version} if version else {}),
            "in_queue": existing.in_queue, "out_queue": existing.out_queue,
        }
    if version or payload.drain_version:
        raise HTTPException(status_code=409, detail="different_lecture_run_active")
    return None


@app.post("/api/lecture/start")
def lecture_start(payload: LectureStartIn):
    run_id = str(payload.run_id) if payload.run_id is not None else None
    if not payload.drain_version:
        return start_consumer(payload, run_id)
    if run_id is None:
        raise HTTPException(status_code=400, detail="run_id_required_for_drain")
    with gallery_operation(payload.lecture_id):
        try:
            return start_consumer(payload, run_id)
        except (requests.RequestException, ValueError, RedisError) as exc:
            raise HTTPException(status_code=503, detail="lecture_gallery_unavailable") from exc


def start_consumer(payload: LectureStartIn, run_id: str | None):
    # Repeated start requests must not fetch/compress the full gallery again.
    # Recheck below after IO as another start may race with this request.
    with _lectures_lock:
        existing_response = existing_lecture_start(payload, run_id)
        if existing_response is not None:
            return existing_response
    # 1. Проверка OUT (куда публикуем результат)
    try:
        out_amqp_url = resolve_out_amqp_url_from_env()
        out_queue = resolve_out_queue_for_lecture(payload.lecture_id)
        _test_rabbit_connect(out_amqp_url)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"cannot connect to OUT: {type(e).__name__}")

    # 2. Проверка IN (откуда читаем фотки)
    try:
        _test_rabbit_connect(payload.in_amqp_url)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"cannot connect to in_amqp_url: {type(e).__name__}")

    base, _, _ = backend_cfg()
    if not base:
        raise HTTPException(status_code=500, detail="BACKEND_URL is not configured")

    snapshot_id = run_id if payload.drain_version else None
    persons = load_dataset(rdb, payload.lecture_id, snapshot_id) if snapshot_id else None
    if snapshot_id:
        state = gallery_state(payload.lecture_id, snapshot_id)
        if state in ("interrupted", "completed"):
            cleanup_run_gallery(payload.lecture_id, snapshot_id)
            if state == "interrupted":
                raise HTTPException(status_code=409, detail="lecture_run_aborted")
            return {"ok": True, "status": "already_completed", "lecture_id": payload.lecture_id,
                    "run_id": run_id, "drain_version": 1, "completed": True, "out_queue": out_queue}
        if persons is None and state == "running":
            # A resumed run cannot silently switch to a different source gallery.
            raise HTTPException(status_code=503, detail="run_gallery_missing")
    if persons is None:
        persons = fetch_backend_persons(base)
        if snapshot_id:
            save_dataset(rdb, payload.lecture_id, persons, snapshot_id, preparing=True)
            event("recognition_gallery_prepared", payload.lecture_id, run_id=snapshot_id)
        else:
            save_dataset(rdb, payload.lecture_id, persons)

    log.info(
        "[lecture=%s] dataset loaded: %d persons",
        payload.lecture_id,
        len(persons),
    )

    # 5. Стартуем consumer
    with _lectures_lock:
        existing_response = existing_lecture_start(payload, run_id)
        if existing_response is not None:
            return existing_response
        existing = _lectures.get(payload.lecture_id)
        if existing and existing.running:
            # A new run retires old retries even if the old input connection is reconnecting.
            existing.request_stop()

        rt = LectureRuntime(
            lecture_id=payload.lecture_id,
            in_amqp_url=payload.in_amqp_url,
            in_queue=payload.in_queue,
            out_amqp_url=out_amqp_url,
            out_queue=out_queue,
            threshold=payload.threshold,
            run_id=run_id,
            drain_version=payload.drain_version,
        )

        t = threading.Thread(
            target=run_lecture_consumer,
            args=(rt,),
            daemon=True,
        )
        rt.thread = t
        _lectures[payload.lecture_id] = rt
        rt.running = True

    try:
        if rt.drain_version and register_drain_run(rt):
            rt.running = False
            rt.drain_completed.set()
            cleanup_run_gallery(rt.lecture_id, rt.run_id)
            return {"ok": True, "status": "already_completed", "lecture_id": payload.lecture_id,
                    "run_id": run_id, "drain_version": 1, "completed": True, "out_queue": out_queue}
        if snapshot_id:
            # An abort can overtake a delayed successful registration response.
            if gallery_state(payload.lecture_id, snapshot_id) != "running":
                raise HTTPException(status_code=409, detail="lecture_run_not_active")
            activate_dataset(rdb, payload.lecture_id, snapshot_id)
        t.start()
    except Exception as exc:
        rt.running = False
        if snapshot_id:
            with suppress(requests.RequestException, RedisError, ValueError):
                reconcile_gallery(payload.lecture_id, snapshot_id)
        if isinstance(exc, HTTPException):
            raise
        raise HTTPException(status_code=503, detail=f"lecture_consumer_start_failed: {type(exc).__name__}") from exc
    finally:
        rt.registration_done.set()

    return {
        "ok": True,
        "status": "started",
        "lecture_id": payload.lecture_id,
        "out_queue": out_queue,
        **({"run_id": run_id} if run_id else {}),
        **({"drain_version": rt.drain_version} if rt.drain_version else {}),
        "persons_loaded": len(persons),
    }


def fetch_backend_persons(base: str) -> Dict[str, List[np.ndarray]]:
    try:
        response = requests.get(f"{base}/api/service/dataset", timeout=10)
        response.raise_for_status()
        dataset = response.json()
    except Exception as exc:
        raise HTTPException(
            status_code=500, detail=f"cannot fetch dataset from backend: {type(exc).__name__}",
        ) from exc
    if not isinstance(dataset, dict):
        raise HTTPException(status_code=500, detail="invalid dataset payload")
    users = dataset.get("users_data")
    if users is None and isinstance(dataset.get("data"), dict):
        users = dataset["data"].get("users_data")
    if users is None:
        users = []
    if not isinstance(users, list):
        raise HTTPException(status_code=500, detail="invalid dataset format: users_data must be list")

    persons = {}
    for user in users:
        if not isinstance(user, dict):
            continue
        user_id = str(user.get("user_id", "")).strip()
        if user_id:
            persons[user_id] = [np.array(user[key], dtype=np.float32) for key in
                                ("left_face_embedding", "right_face_embedding", "center_face_embedding")
                                if user.get(key)]
    return persons


@app.post("/api/lecture/feedback")
def lecture_feedback(payload: LectureFeedbackIn):
    with _lectures_lock:
        rt = _lectures.get(payload.lecture_id)
        if rt is None or rt.run_id != payload.run_id or rt.stop_event.is_set():
            return {"outcomes": []}
    return {"outcomes": rt.feedback.find(payload.request_ids)}


@app.post("/api/lecture/cleanup")
def lecture_cleanup(payload: LectureDrainIn):
    # Tracking has already committed the exact rollback. A request to this
    # endpoint never changes the backend decision or cancels an active run.
    run_id = str(payload.run_id)
    try:
        if reconcile_gallery(payload.lecture_id, run_id):
            return {"ok": True, "lecture_id": payload.lecture_id, "run_id": run_id}
    except (requests.RequestException, ValueError, RedisError):
        pass
    raise HTTPException(status_code=503, detail="lecture_gallery_cleanup_unconfirmed")


@app.post("/api/lecture/stop")
def lecture_stop(payload: LectureStopIn):
    run_id = str(payload.run_id) if payload.run_id is not None else None
    with _lectures_lock:
        rt = _lectures.get(payload.lecture_id)
        if rt is not None and run_id is not None and rt.run_id != run_id:
            raise HTTPException(status_code=409, detail="different_lecture_run_active")
        if rt is not None and not rt.drain_version:
            rt.request_stop()
            return {"ok": True, "status": "stopping" if rt.running else "not_running",
                    "lecture_id": payload.lecture_id, "out_queue": rt.out_queue}
    if not payload.abort:
        if rt is None:
            return {"ok": True, "status": "not_found", "lecture_id": payload.lecture_id}
        raise HTTPException(status_code=409, detail="lecture_drain_required")
    if run_id is None or (rt is not None and rt.drain_requested.is_set()):
        raise HTTPException(status_code=409, detail="lecture_run_cannot_abort")
    if rt is not None and not rt.registration_done.wait(timeout=2.5):
        raise HTTPException(status_code=503, detail="lecture_run_start_pending")

    base, _, _ = backend_cfg()
    out_queue = rt.out_queue if rt is not None else resolve_out_queue_for_lecture(payload.lecture_id)
    try:
        response = requests.post(
            f"{base}/api/service/lecture/drain/abort",
            json={"lecture_id": payload.lecture_id, "run_id": run_id, "queue": out_queue}, timeout=1,
        )
        response.raise_for_status()
        state = response.json()
        if (response.status_code != 200 or not isinstance(state, dict)
                or state.get("drain_version") != 1 or state.get("state") != "interrupted"):
            raise ValueError("unconfirmed abort")
    except (requests.RequestException, ValueError) as exc:
        raise HTTPException(status_code=503, detail="lecture_run_abort_unconfirmed") from exc
    if rt is not None:
        rt.request_stop()
    cleanup_run_gallery(payload.lecture_id, run_id)
    return {"ok": True, "status": "aborted", "lecture_id": payload.lecture_id, "run_id": run_id}


@app.post("/api/lecture/drain")
def lecture_drain(payload: LectureDrainIn, response: Response):
    run_id = str(payload.run_id)
    completed = {"run_id": run_id, "drain_version": 1, "completed": True}
    with _lectures_lock:
        rt = _lectures.get(payload.lecture_id)
        if rt is not None:
            if rt.run_id != run_id:
                raise HTTPException(status_code=409, detail="different_lecture_run_active")
            if not rt.drain_version:
                raise HTTPException(status_code=409, detail="lecture_drain_version_unsupported")
            if rt.drain_completed.is_set():
                return completed
            if rt.drain_error:
                raise HTTPException(status_code=409, detail=rt.drain_error)
            if rt.running and not rt.stop_event.is_set():
                if not rt.drain_requested.is_set():
                    rt.drain_stage = "draining"
                    rt.drain_requested.set()
                    event("recognition_drain_requested", rt.lecture_id, run_id=run_id,
                          pending_deliveries=rt.pending_deliveries)
                response.status_code = 202
                return {**completed, "completed": False, "stage": rt.drain_stage,
                        "pending_deliveries": rt.pending_deliveries, "ready_deliveries": rt.ready_deliveries,
                        "pending_observations": rt.pending_observations, "last_error": rt.last_error}
    try:
        if backend_drain_state(payload.lecture_id, run_id):
            return completed
    except (requests.RequestException, ValueError) as exc:
        raise HTTPException(status_code=503, detail="backend_drain_state_unavailable") from exc
    raise HTTPException(status_code=404, detail="lecture_run_runtime_missing")


@app.get("/api/lecture/status")
def lecture_status():
    with _lectures_lock:
        return {
            "ok": True,
            "lectures": [
                {
                    "lecture_id": k,
                    # The backend reconciler registers a running consumer as a
                    # legacy run if it has no row yet. Never expose a provisional
                    # v1 consumer before the registration and thread start finish.
                    "running": v.running and (not v.drain_version or v.registration_done.is_set()),
                    "in_queue": v.in_queue,
                    "out_queue": v.out_queue,
                    "last_error": v.last_error,
                }
                for k, v in _lectures.items()
            ],
        }


@app.get("/api/lecture/last_result/{lecture_id}")
def lecture_last_result(lecture_id: int):
    with _last_results_lock:
        return {"ok": True, "lecture_id": lecture_id, "result": _last_results.get(lecture_id)}


@app.get("/health")
def health():
    return {"ok": True}
