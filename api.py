import asyncio
import base64
import concurrent.futures
import json
import logging
import os
import re
import threading
import time
import traceback
from datetime import datetime, timezone
from contextlib import asynccontextmanager
from typing import Any, Dict, List, Optional, Tuple
from uuid import UUID

from face_service.core.runtime import INFERENCE_WORKERS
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
from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, Field

from face_service.core import recognize
from face_service.core.recognize import (
    DEFAULT_RECOGNITION_THRESHOLD,
    best_embedding_bytes,
    build_persons_index,
    recognize_b64,
    recognize_bytes,
)
from logic.dataset_store import delete_dataset, load_dataset, make_redis, save_dataset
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
    yield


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


class OutCtx:
    def __init__(self) -> None:
        self.conn: Optional[pika.BlockingConnection] = None
        self.ch: Optional[pika.channel.Channel] = None

    def close(self) -> None:
        try:
            if self.conn and not self.conn.is_closed:
                self.conn.close()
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


class LectureStopIn(BaseModel):
    lecture_id: int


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
    ):
        self.run_id = run_id
        self.lecture_id = lecture_id
        self.in_amqp_url = in_amqp_url
        self.in_queue = in_queue
        self.out_amqp_url = out_amqp_url
        self.out_queue = out_queue
        self.threshold = threshold

        self.thread: Optional[threading.Thread] = None
        self.in_conn: Optional[pika.BlockingConnection] = None
        self.in_ch: Optional[pika.channel.Channel] = None

        self.running: bool = False
        self.last_error: Optional[str] = None


_lectures: Dict[int, LectureRuntime] = {}

_last_results_lock = threading.Lock()
_last_results: Dict[int, Dict[str, Any]] = {}  # lecture_id -> last result


# -----------------------------
# RabbitMQ helpers
# -----------------------------
def _make_blocking_conn(amqp_url: str) -> pika.BlockingConnection:
    params = pika.URLParameters(amqp_url)
    params.heartbeat = 30
    params.blocked_connection_timeout = 30
    params.connection_attempts = 3
    params.retry_delay = 1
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


# -----------------------------
# Consumer loop per lecture
# -----------------------------
def run_lecture_consumer(rt: LectureRuntime) -> None:
    rt.running = True

    # Load dataset once into memory — avoids Redis round-trip on every frame
    persons_cache = load_dataset(rdb, rt.lecture_id)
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

    out_ctx = OutCtx()  # used only from pika IO thread via add_callback_threadsafe

    def ensure_out_ready() -> None:
        if out_ctx.conn and out_ctx.ch and not out_ctx.conn.is_closed:
            return
        log.info("[lecture=%s] OUT creating connection", rt.lecture_id)
        out_ctx.conn = _make_blocking_conn(rt.out_amqp_url)
        out_ctx.ch = out_ctx.conn.channel()
        out_ctx.ch.queue_declare(queue=rt.out_queue, durable=True)
        log.info("[lecture=%s] OUT declared queue=%s", rt.lecture_id, rt.out_queue)

    def publish_out(payload: Dict[str, Any]) -> bool:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        try:
            ensure_out_ready()
            assert out_ctx.ch is not None
            out_ctx.ch.basic_publish(
                exchange="",
                routing_key=rt.out_queue,
                body=body,
            )
            event("recognition_published", rt.lecture_id, request_id=payload.get("request_id"),
                  person_id=payload.get("person_id"), outcome="queued")
            return True
        except Exception as e:
            rt.last_error = f"OUT publish failed: {type(e).__name__}"
            event("recognition_publish_failed", rt.lecture_id, request_id=payload.get("request_id"),
                  person_id=payload.get("person_id"), error_type=type(e).__name__)
            log.error(
                "[lecture=%s] OUT publish FAILED queue=%s err=%r",
                rt.lecture_id,
                rt.out_queue,
                type(e).__name__,
            )
            out_ctx.close()
            return False

    def do_recognize(body: bytes, content_type: Optional[str], headers: Optional[dict], ctx: str) -> Dict[str, Any]:
        """CPU-bound work: runs in executor thread. No pika access here.

        Поддерживает два формата сообщения:
        - content_type=image/jpeg → raw JPEG в body, метаданные в headers (новый).
        - JSON-объект в body с ключом image_b64 (legacy).
        """
        started = time.monotonic()
        request_id = request_id_from_message(body, content_type, headers)
        outcome = "no_face"
        person_id = None
        threshold_used = None
        faces = []
        face_count = 0
        best_score = None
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
                outcome = "match" if person_id else "no_match"
                valid_scores = []
                for face in faces:
                    try:
                        score = face.get("confidence")
                        valid_scores.append(float(score if score is not None else face.get("score")))
                    except (TypeError, ValueError):
                        pass
                if valid_scores:
                    best_score = round(max(valid_scores), 4)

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
            fields = {"request_id": request_id, "outcome": outcome,
                      "duration_ms": round((time.monotonic() - started) * 1000, 2),
                      "face_count": face_count}
            if threshold_used is not None:
                fields["threshold"] = threshold_used
            if best_score is not None:
                fields["best_score"] = best_score
            if detection_score is not None:
                fields["detection_score"] = detection_score
            if outcome == "match" and person_id:
                fields["person_id"] = person_id
            event("recognition_result", rt.lecture_id, **fields)

    try:
        rt.in_conn = _make_blocking_conn(rt.in_amqp_url)
        rt.in_ch = rt.in_conn.channel()
        if rt.run_id is None:
            rt.in_ch.queue_declare(queue=rt.in_queue, durable=True)
        else:
            # Tracking owns the run-specific queue and its arguments.
            rt.in_ch.queue_declare(queue=rt.in_queue, passive=True)
        rt.in_ch.basic_qos(prefetch_count=num_workers)

        # The backend consumes this queue as soon as it receives the start
        # notification. Declare it first, even if no face has matched yet.
        ensure_out_ready()
        log.info(
            "[lecture=%s] consumer started in_queue=%s out_queue=%s workers=%s",
            rt.lecture_id,
            rt.in_queue,
            rt.out_queue,
            num_workers,
        )
        notify_backend_start(rt.lecture_id, rt.out_queue, rt.run_id)

        def on_message(ch, method, props, body: bytes):
            delivery_tag = method.delivery_tag
            ctx = str(delivery_tag)
            content_type = getattr(props, "content_type", None) if props else None
            headers = getattr(props, "headers", None) if props else None
            request_id = request_id_from_message(body, content_type, headers)
            event("crop_received", rt.lecture_id, request_id=request_id, bytes=len(body))

            future = executor.submit(do_recognize, body, content_type, headers, ctx)

            def finalize(result: Dict[str, Any]):
                """Runs on pika IO thread — safe to touch channel/connection."""
                with _last_results_lock:
                    _last_results[rt.lecture_id] = result
                # Не публикуем "пустое" распознавание — backend всё равно отбросит из-за
                # FK-ограничения на user_id, и мы только спамим логами. ack даём всегда,
                # иначе сообщение зависнет в очереди.
                if result.get("person_id"):
                    if not publish_out(result):
                        rt.last_error = "OUT publish failed (will retry on next message)"
                try:
                    ch.basic_ack(delivery_tag=delivery_tag)
                except Exception:
                    log.exception("[lecture=%s] ack failed tag=%s", rt.lecture_id, delivery_tag)

            def on_done(fut: concurrent.futures.Future):
                try:
                    result = fut.result()
                except Exception:
                    log.exception("[lecture=%s] future error", rt.lecture_id)
                    result = {"lecture_id": rt.lecture_id, "person_id": None, "request_id": request_id}
                try:
                    rt.in_conn.add_callback_threadsafe(lambda: finalize(result))
                except Exception:
                    log.exception("[lecture=%s] add_callback_threadsafe failed", rt.lecture_id)

            future.add_done_callback(on_done)

        rt.in_ch.basic_consume(queue=rt.in_queue, on_message_callback=on_message)
        rt.in_ch.start_consuming()

    except Exception as e:
        rt.last_error = type(e).__name__
        log.exception("[lecture=%s] consumer stopped with error", rt.lecture_id)

    finally:
        notify_backend_stop(rt.lecture_id, rt.out_queue, rt.run_id)

        try:
            executor.shutdown(wait=True, cancel_futures=True)
        except Exception:
            pass

        try:
            out_ctx.close()
        except Exception:
            pass

        try:
            if rt.in_conn and not rt.in_conn.is_closed:
                rt.in_conn.close()
        except Exception:
            pass

        rt.in_conn = None
        rt.in_ch = None
        rt.running = False
        log.info("[lecture=%s] consumer stopped", rt.lecture_id)


# -----------------------------
# HTTP endpoints (start/stop/status)
# -----------------------------
@app.post("/api/lecture/start")
def lecture_start(payload: LectureStartIn):
    run_id = str(payload.run_id) if payload.run_id is not None else None
    # Repeated start requests must not fetch/compress the full gallery again.
    # Recheck below after IO as another start may race with this request.
    with _lectures_lock:
        existing = _lectures.get(payload.lecture_id)
        if existing and existing.running and (run_id is None or existing.run_id == run_id):
            return {
                "ok": True,
                "status": "already_running",
                "lecture_id": payload.lecture_id,
                **({"run_id": run_id} if run_id else {}),
                "in_queue": existing.in_queue,
                "out_queue": existing.out_queue,
            }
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

    try:
        resp = requests.get(
            f"{base}/api/service/dataset",
            timeout=10,
        )
        resp.raise_for_status()
        dataset = resp.json()
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"cannot fetch dataset from backend: {type(e).__name__}")

    # 4. Кладём датасет в Redis
    persons: Dict[str, List[np.ndarray]] = {}
    if not isinstance(dataset, dict):
        raise HTTPException(status_code=500, detail="invalid dataset payload")

    users_data = dataset.get("users_data")
    if users_data is None and isinstance(dataset.get("data"), dict):
        users_data = dataset["data"].get("users_data")
    if users_data is None:
        users_data = []
    if not isinstance(users_data, list):
        raise HTTPException(status_code=500, detail="invalid dataset format: users_data must be list")

    for u in users_data:
        if not isinstance(u, dict):
            continue
        uid = str(u.get("user_id", "")).strip()
        if not uid:
            continue
        persons[uid] = []

        if u.get("left_face_embedding"):
            persons[uid].append(np.array(u["left_face_embedding"], dtype=np.float32))
        if u.get("right_face_embedding"):
            persons[uid].append(np.array(u["right_face_embedding"], dtype=np.float32))
        if u.get("center_face_embedding"):
            persons[uid].append(np.array(u["center_face_embedding"], dtype=np.float32))

    save_dataset(rdb, payload.lecture_id, persons)

    log.info(
        "[lecture=%s] dataset loaded: %d persons",
        payload.lecture_id,
        len(persons),
    )

    # 5. Стартуем consumer
    with _lectures_lock:
        existing = _lectures.get(payload.lecture_id)
        if existing and existing.running and (run_id is None or existing.run_id == run_id):
            return {
                "ok": True,
                "status": "already_running",
                "lecture_id": payload.lecture_id,
                **({"run_id": run_id} if run_id else {}),
                "in_queue": existing.in_queue,
                "out_queue": existing.out_queue,
            }

        rt = LectureRuntime(
            lecture_id=payload.lecture_id,
            in_amqp_url=payload.in_amqp_url,
            in_queue=payload.in_queue,
            out_amqp_url=out_amqp_url,
            out_queue=out_queue,
            threshold=payload.threshold,
            run_id=run_id,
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
            t.start()
        except Exception:
            rt.running = False
            raise

    return {
        "ok": True,
        "status": "started",
        "lecture_id": payload.lecture_id,
        "out_queue": out_queue,
        **({"run_id": run_id} if run_id else {}),
        "persons_loaded": len(persons),
    }


@app.post("/api/lecture/stop")
def lecture_stop(payload: LectureStopIn):
    with _lectures_lock:
        rt = _lectures.get(payload.lecture_id)
        if not rt:
            return {"ok": True, "status": "not_found", "lecture_id": payload.lecture_id}

        conn = rt.in_conn
        ch = rt.in_ch
        out_queue = rt.out_queue

    if conn and ch and (not conn.is_closed) and (not ch.is_closed):
        try:
            conn.add_callback_threadsafe(ch.stop_consuming)
            return {
                "ok": True,
                "status": "stopping",
                "lecture_id": payload.lecture_id,
                "out_queue": out_queue,
            }
        except Exception as e:
            rt.last_error = type(e).__name__
            return {"ok": False, "error": type(e).__name__, "lecture_id": payload.lecture_id}

    return {"ok": True, "status": "not_running", "lecture_id": payload.lecture_id, "out_queue": out_queue}


@app.get("/api/lecture/status")
def lecture_status():
    with _lectures_lock:
        return {
            "ok": True,
            "lectures": [
                {
                    "lecture_id": k,
                    "running": v.running,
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
