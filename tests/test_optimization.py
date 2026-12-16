import base64
import concurrent.futures
import json
import queue
import time
import threading
from collections import deque
from types import SimpleNamespace
from unittest.mock import Mock

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

import api
from face_service.core import recognize, retina_embending as models, runtime
from logic import dataset_store


class BrokerTransportStub:
    """Pika adapter hooks for testing TCP aborts independently of AMQP close."""

    @property
    def _impl(self):
        return self

    def _adapter_call_later(self, delay, callback):
        self.interrupt_check = callback

    def poll_interrupt(self):
        callback = getattr(self, "interrupt_check", None)
        if callback is not None:
            callback()

    def _terminate_stream(self, error):
        assert isinstance(error, api.pika.exceptions.StreamLostError)
        assert threading.get_ident() == self.owner
        self.is_closed = True

    def _flush_output(self, finished):
        assert finished()


class MemoryRedis:
    def __init__(self):
        self.data = {}
        self.expiry = {}

    def scan_iter(self, **kwargs):
        return iter(list(self.data))

    def exists(self, key):
        return key in self.data

    def persist(self, key):
        return self.expiry.pop(key, None) is not None

    def set(self, key, value, nx=False, ex=None):
        if nx and key in self.data:
            return None
        self.data[key] = value
        if ex:
            self.expiry[key] = ex
        return True

    def get(self, key):
        return self.data.get(key)

    def delete(self, key):
        self.expiry.pop(key, None)
        return int(self.data.pop(key, None) is not None)

    def hget(self, key, field):
        return self.data.get(key, {}).get(field)

    def hset(self, key, field, value):
        self.data.setdefault(key, {})[field] = value

    def hdel(self, key, field):
        self.data.get(key, {}).pop(field, None)


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(api, "get_app", lambda: object())
    monkeypatch.setattr(api, "rdb", MemoryRedis())
    monkeypatch.setattr(api, "_lectures", {})
    with TestClient(api.app) as value:
        yield value


def test_http_and_redis_contracts(client, monkeypatch):
    assert client.get("/health").json() == {"ok": True}
    payload = {"lecture_id": 12, "persons": [{"person_id": "123", "embedding": [1., 0.]}]}
    assert client.post("/dataset", json=payload).json() == {
        "ok": True, "lecture_id": 12, "persons_count": 1}
    assert api.rdb.get("persons:12").startswith(b"NPZ1:")
    np.testing.assert_array_equal(dataset_store.load_dataset(api.rdb, 12)["123"][0], [1., 0.])
    # Legacy Redis JSON is still readable.
    api.rdb.set("persons:13", b'{"123": [[0.0, 1.0]]}')
    np.testing.assert_array_equal(dataset_store.load_dataset(api.rdb, 13)["123"][0], [0., 1.])
    monkeypatch.setattr(api, "best_embedding_bytes", lambda body: {
        "embedding": np.array([1., 0.], dtype=np.float32), "bbox": [1, 2, 3, 4]})
    assert client.post("/api/embedding", content=b"photo").json() == {
        "ok": True, "embedding": [1., 0.], "bbox": [1., 2., 3., 4.]}
    assert client.post("/api/embedding", content=b"").status_code == 400
    monkeypatch.setattr(api, "best_embedding_bytes", lambda body: None)
    assert client.post("/api/embedding", content=b"photo").status_code == 404
    assert client.delete("/dataset/12").json() == {"ok": True, "lecture_id": 12, "deleted": True}


def test_repeated_start_skips_external_work(client, monkeypatch):
    api._lectures[12] = SimpleNamespace(running=True, in_queue="old.in", out_queue="old.out")
    def fail(*args, **kwargs):
        pytest.fail("Repeated start must not access broker/backend/Redis")
    monkeypatch.setattr(api, "_test_rabbit_connect", fail)
    monkeypatch.setattr(api.requests, "get", fail)
    monkeypatch.setattr(api, "save_dataset", fail)
    assert client.post("/api/lecture/start", json={
        "lecture_id": 12, "in_amqp_url": "amqp://unused", "in_queue": "in"}).json() == {
        "ok": True, "status": "already_running", "lecture_id": 12,
        "in_queue": "old.in", "out_queue": "old.out"}


def test_drain_status_resumes_a_lost_success_and_rejects_stale_requests(client, monkeypatch):
    run_id = "bf2bbb99-22b0-49e4-9bda-16b1d4252dc1"
    payload = {"lecture_id": 12, "run_id": run_id}
    rt = api.LectureRuntime(12, "in", "i", "out", "o", .5, run_id, drain_version=1)
    rt.running = True
    api._lectures[12] = rt

    pending = client.post("/api/lecture/drain", json=payload)
    assert pending.status_code == 202
    assert pending.json()["completed"] is False
    assert rt.drain_requested.is_set() and not rt.stop_event.is_set()
    assert client.post("/api/lecture/stop", json={"lecture_id": 12}).status_code == 409
    assert client.post("/api/lecture/drain", json={
        **payload, "run_id": "bf2bbb99-22b0-49e4-9bda-16b1d4252dc2",
    }).status_code == 409

    rt.drain_error = "input_queue_missing"
    missing_queue = client.post("/api/lecture/drain", json=payload)
    assert missing_queue.status_code == 409
    assert missing_queue.json()["detail"] == "input_queue_missing"

    del api._lectures[12]
    monkeypatch.setattr(api, "backend_drain_state", lambda *args: False)
    assert client.post("/api/lecture/drain", json=payload).status_code == 404
    monkeypatch.setattr(api, "backend_drain_state", lambda *args: True)
    completed = client.post("/api/lecture/drain", json=payload)
    assert completed.status_code == 200
    assert completed.json() == {"run_id": run_id, "drain_version": 1, "completed": True}


@pytest.mark.parametrize("backend_state", ["started", "legacy", "interrupted"])
def test_drain_start_negotiates_before_running_the_consumer(client, monkeypatch, backend_state):
    run_id = "bf2bbb99-22b0-49e4-9bda-16b1d4252dc1"
    monkeypatch.setattr(api, "resolve_out_amqp_url_from_env", lambda: "amqp://out")
    monkeypatch.setattr(api, "resolve_out_queue_for_lecture", lambda _: "results.12")
    monkeypatch.setattr(api, "_test_rabbit_connect", lambda *_: None)
    monkeypatch.setattr(api, "backend_cfg", lambda: ("http://backend", "/start", "/stop"))
    monkeypatch.setattr(api.requests, "get", lambda *a, **k: SimpleNamespace(
        raise_for_status=lambda: None, json=lambda: {"users_data": []},
    ))
    acknowledged = ("Consumer started" if backend_state == "legacy" else
                    {"drain_version": 1, "completed": False, "state": backend_state})
    backend_post = Mock(return_value=SimpleNamespace(
        raise_for_status=lambda: None, json=lambda: acknowledged,
        status_code=409 if backend_state == "interrupted" else 200,
    ))
    monkeypatch.setattr(api.requests, "post", backend_post)
    started = []
    monkeypatch.setattr(api, "gallery_state", lambda *_: "running" if backend_post.called else "unregistered")

    class Thread:
        def __init__(self, *, target, args, daemon):
            self.rt, = args

        def start(self):
            assert backend_post.call_count == 1
            started.append(self.rt.run_id)

    monkeypatch.setattr(api, "threading", SimpleNamespace(Thread=Thread, Event=threading.Event))
    payload = {"lecture_id": 12, "in_amqp_url": "amqp://in", "in_queue": "crops.12",
               "run_id": run_id, "drain_version": 1}
    response = client.post("/api/lecture/start", json=payload)
    assert backend_post.call_args_list[0].args == ("http://backend/start",)
    assert backend_post.call_args_list[0].kwargs["json"] == {
        "lecture_id": 12, "run_id": run_id, "queue": "results.12", "drain_version": 1,
    }
    if backend_state == "started":
        assert response.status_code == 200 and response.json()["drain_version"] == 1
        assert started == [run_id]
        assert client.post("/api/lecture/start", json=payload).json()["status"] == "already_running"
        assert backend_post.call_count == 1
    elif backend_state == "legacy":
        assert response.status_code == 503 and not started
        assert response.json()["detail"] == "backend_drain_version_unsupported"
        assert backend_post.call_args.args == ("http://backend/stop",)
        assert backend_post.call_args.kwargs["json"]["run_id"] == run_id
    else:
        assert response.status_code == 409 and not started
        assert response.json()["detail"] == "lecture_run_aborted"
        assert api.rdb.get(f"persons:12:{run_id}") is None


def test_embedding_does_not_block_event_loop(client, monkeypatch):
    entered, release = threading.Event(), threading.Event()
    def slow(body):
        entered.set()
        assert release.wait(5)
        return None
    monkeypatch.setattr(api, "best_embedding_bytes", slow)
    with concurrent.futures.ThreadPoolExecutor() as pool:
        pending = pool.submit(client.post, "/api/embedding", content=b"photo")
        try:
            assert entered.wait(5)
            health = pool.submit(client.get, "/health")
            assert health.result(timeout=2).json() == {"ok": True}
        finally:
            release.set()
        assert pending.result().status_code == 404


def test_global_budget_shared_by_recognition_and_enrollment(monkeypatch):
    monkeypatch.setattr(runtime, "_inference_slots", threading.BoundedSemaphore(1))
    first_entered, release, second_entered = threading.Event(), threading.Event(), threading.Event()
    def recognition(*args):
        first_entered.set()
        assert release.wait(5)
        return []
    def enrollment(*args, **kwargs):
        second_entered.set()
        return []
    monkeypatch.setattr(recognize, "_recognize_bytes", recognition)
    monkeypatch.setattr(recognize, "_embeddings_bytes", enrollment)
    with concurrent.futures.ThreadPoolExecutor() as pool:
        first = pool.submit(recognize.recognize_bytes, b"photo", {})
        assert first_entered.wait(5)
        second = pool.submit(recognize.embeddings_bytes, b"photo")
        try:
            assert not second_entered.wait(0.1)
        finally:
            release.set()
        assert first.result() == second.result() == []
        assert second_entered.is_set()


def test_budget_released_after_exception(monkeypatch):
    monkeypatch.setattr(runtime, "_inference_slots", threading.BoundedSemaphore(1))
    with pytest.raises(ValueError), runtime.inference_slot():
        raise ValueError("decode failed")
    assert runtime._inference_slots.acquire(blocking=False)
    runtime._inference_slots.release()


def test_model_initialization_is_atomic_and_once(monkeypatch):
    entered, release = threading.Event(), threading.Event()
    calls = []
    class FakeApp:
        def __init__(self):
            calls.append(1)
            self.det_model = SimpleNamespace(detect=lambda img: None)
            self.models = {"recognition": SimpleNamespace(
                input_size=(112, 112), get_feat=lambda img: None,
                session=SimpleNamespace(get_session_options=lambda: SimpleNamespace(intra_op_num_threads=1)))}
        def prepare(self, **kwargs):
            entered.set()
            assert release.wait(5)
    monkeypatch.setattr(models, "_app", None)
    monkeypatch.setattr(models, "_rec", None)
    monkeypatch.setattr(models, "ConfiguredFaceAnalysis", FakeApp)
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        jobs = [pool.submit(models.get_app) for _ in range(8)]
        try:
            assert entered.wait(5)
            assert models._app is None and models._rec is None
        finally:
            release.set()
        results = [job.result() for job in jobs]
    assert len(calls) == 1
    assert all(app is results[0] for app in results)


def test_failed_initialization_can_retry(monkeypatch):
    attempts = []
    def fail():
        attempts.append(1)
        raise RuntimeError("missing weights")
    monkeypatch.setattr(models, "_app", None)
    monkeypatch.setattr(models, "ConfiguredFaceAnalysis", fail)
    for _ in range(2):
        with pytest.raises(RuntimeError, match="missing weights"):
            models.get_app()
        assert models._app is None
    assert len(attempts) == 2


def test_largest_face_selected_before_embedding(monkeypatch):
    calls = []
    boxes = np.array([[0., 0., 10., 10., .9], [1., 1., 21., 21., .8], [2., 2., 22., 22., .7]])
    kps = np.zeros((3, 5, 2), dtype=np.float32)
    def embed(img, face):
        calls.append(face.bbox.copy())
        face.embedding = np.array([1., 0.], dtype=np.float32)
    app = SimpleNamespace(det_model=SimpleNamespace(detect=lambda *a, **kw: (boxes, kps)),
                          models={"recognition": SimpleNamespace(get=embed)})
    monkeypatch.setattr(models, "get_app", lambda: app)
    result = models.get_face_embeddings(np.zeros((30, 30, 3), np.uint8), largest_only=True)
    assert len(calls) == 1
    assert result[0]["bbox"] == [1, 1, 21, 21]  # First maximum, same as old max().
    np.testing.assert_array_equal(result[0]["embedding"], [1., 0.])


@pytest.mark.parametrize("size,expected_sides", [(150, [1200]), (250, [1000]), (400, [800, 1600]), (700, [700])])
def test_existing_upscale_and_fallback_preserved(monkeypatch, size, expected_sides):
    monkeypatch.setattr(recognize, "DIRECT_RECOGNITION", False)
    seen = []
    def detect(img, *args, **kwargs):
        seen.append(img.shape[0])
        return []
    monkeypatch.setattr(recognize, "recognize_bgr", detect)
    ok, jpg = cv2.imencode(".jpg", np.zeros((size, size, 3), np.uint8))
    assert ok
    assert recognize.recognize_bytes(jpg.tobytes(), {}) == []
    assert seen == expected_sides


def test_prebuilt_index_works_without_source_gallery(monkeypatch):
    persons = {"alice": [np.array([1., 0.])], "bob": [np.array([0., 1.])]}
    index = recognize.build_persons_index(persons)
    monkeypatch.setattr(recognize, "DIRECT_RECOGNITION", False)
    monkeypatch.setattr(recognize, "get_face_embeddings", lambda img: [
        {"embedding": np.array([1., 0.]), "bbox": [0, 0, 10, 10], "det_score": .9}])
    img = np.zeros((10, 10, 3), np.uint8)
    assert recognize.recognize_bgr(img, {}, prebuilt_index=index) == recognize.recognize_bgr(img, persons)


def test_score_margin_uses_distinct_people_and_single_person_has_no_margin(monkeypatch):
    face = {"embedding": np.array([1., 0.]), "bbox": [0, 0, 10, 10]}
    monkeypatch.setattr(recognize, "MIN_SCORE_MARGIN", .08)
    alice = [np.array([1., 0.]), np.array([.99, .14])]
    for gallery, expected in (
        ({"alice": alice, "bob": [np.array([.8, .6])]}, "match"),
        ({"alice": alice, "bob": [np.array([.96, .28])]}, "ambiguous_match"),
        ({"alice": alice}, "match"),
        ({"bob": [np.array([0., 1.])]}, "no_match"),
    ):
        result, = recognize._match_faces([face], recognize.build_persons_index(gallery), .45)
        assert result["outcome"] == expected
        if "alice" in gallery and len(gallery) > 1:
            assert result["runner_up_score"] == pytest.approx(gallery["bob"][0][0])
        else:
            assert result["runner_up_score"] is None


def _consume_message(monkeypatch, body, content_type, headers, persons, feedback=None):
    events = []
    results = []
    run_id = "bf2bbb99-22b0-49e4-9bda-16b1d4252dc1"
    rt = api.LectureRuntime(12, "amqp://in", "faces.in", "amqp://out", "faces.out", .45, run_id)
    monkeypatch.setattr(api, "_last_results", {})
    monkeypatch.setattr(api, "load_dataset", lambda *a: persons)
    monkeypatch.setattr(api, "notify_backend_start", lambda *a: events.append(("notify_start", *a)))
    monkeypatch.setattr(api, "notify_backend_stop", lambda *a: None)

    def record_result(name, lecture_id, **fields):
        if name == "recognition_result":
            results.append(fields)

    monkeypatch.setattr(api, "event", record_result)

    acked = threading.Event()
    class Channel:
        is_closed = False
        def __init__(self, connection):
            self.connection = connection
        def check_owner(self):
            assert threading.get_ident() == self.connection.owner
        def queue_declare(self, **kwargs):
            self.check_owner()
            events.append(("declare", kwargs["queue"], kwargs.get("passive", False)))
        def confirm_delivery(self):
            self.check_owner()
            events.append(("confirm_mode",))
        def basic_qos(self, **kwargs):
            self.check_owner()
            assert kwargs["prefetch_count"] == api.INFERENCE_WORKERS
        def basic_consume(self, **kwargs):
            self.callback = kwargs["on_message_callback"]
        def start_consuming(self):
            self.check_owner()
            props = SimpleNamespace(content_type=content_type, headers=headers)
            self.callback(self, SimpleNamespace(delivery_tag=7), props, body)
            deadline = time.monotonic() + 5
            while not acked.is_set():
                assert time.monotonic() < deadline, "input ACK did not arrive"
                self.connection.process_data_events(time_limit=.01)
            rt.stop_event.set()
        def basic_publish(self, **kwargs):
            self.check_owner()
            assert kwargs["mandatory"]
            assert kwargs["properties"].delivery_mode == 2
            assert kwargs["properties"].message_id == json.loads(kwargs["body"])["request_id"]
            events.append(("publish", kwargs["routing_key"], json.loads(kwargs["body"])))
            if feedback is not None:
                assert rt.feedback.find(["crop-7"]) == []
            events.append(("confirm",))
        def basic_ack(self, **kwargs):
            self.check_owner()
            events.append(("ack", kwargs["delivery_tag"]))
            if feedback is not None:
                feedback.extend(rt.feedback.find(["crop-7"]))
            acked.set()
    class Connection(BrokerTransportStub):
        is_closed = False
        def __init__(self):
            self.owner = threading.get_ident()
            self.callbacks = queue.Queue()
        def channel(self):
            return Channel(self)
        def add_callback_threadsafe(self, callback):
            self.callbacks.put(callback)
        def process_data_events(self, time_limit=0):
            assert threading.get_ident() == self.owner
            self.poll_interrupt()
            try:
                self.callbacks.get(timeout=time_limit)()
            except queue.Empty:
                pass
        def close(self):
            assert threading.get_ident() == self.owner
            self.is_closed = True
    monkeypatch.setattr(api, "_make_blocking_conn", lambda *a: Connection())
    api.run_lecture_consumer(rt)
    assert not rt.running
    if feedback is not None:
        assert rt.feedback.find(["crop-7"]) == []
        rt.feedback.remember(api.CropIdentity(run_id, "stream", 4, 9, "crop-7"), "match")
        assert rt.feedback.find(["crop-7"]) == []
    result, = results
    return events, result


@pytest.mark.parametrize("decision", ["committed", "rejected"])
@pytest.mark.parametrize("count,stop_with_inference,buffered,fails_publish,reconnect", [
    (4, False, False, False, False),
    (32, False, False, True, False),
    (1, True, False, False, False),
    (1, False, True, False, False),
    (1, True, False, False, True),
])
def test_drain_proves_input_ack_and_backend_commit(
    monkeypatch, client, count, stop_with_inference, buffered, fails_publish, reconnect, decision,
):
    run_id = "bf2bbb99-22b0-49e4-9bda-16b1d4252dc1"
    rt = api.LectureRuntime(12, "in", "i", "out", "o", .5, run_id, drain_version=1)
    rt.registration_done.set()
    api._lectures[12] = rt
    ready = deque(range(1, count + 1)) if not buffered else deque()
    broker_buffered = deque([count]) if buffered else deque()
    unacked = {}
    received = []
    acked = []
    publications = []
    outcomes = {}
    events = []
    last_inference = threading.Event()
    model_released = threading.Event()
    delivery_allowed = threading.Event()
    commit_poll = threading.Event()
    committed = threading.Event()
    finalizing = threading.Event()
    finalize_allowed = threading.Event()
    consume_ready = threading.Event()
    reconnected = threading.Event()
    interrupt = threading.Event()
    generation = 0
    broker_delete = Mock(side_effect=AssertionError("queue deletion during recognizing drain"))
    observed_at = 1794567467.52

    def recognize_once(body, *args, **kwargs):
        number = int(body)
        if number == count:
            assert not last_inference.is_set(), "the unresolved match must be replayed"
            last_inference.set()
            assert model_released.wait(5)
            return [{"person_id": "123", "matched": True, "score": .9}]
        if number == 1:
            return []
        if number == 2:
            return [{"matched": False, "score": .25}]
        if number == 3:
            return [{"matched": False, "outcome": "ambiguous_match", "score": .62}]
        if number == 4:
            raise RuntimeError("model error")
        return []

    def observation(_, request_id):
        assert request_id == f"crop-{count}"
        commit_poll.set()
        if not committed.is_set():
            return "pending", None
        return decision, "student_missing" if decision == "rejected" else None

    def complete(runtime):
        assert runtime is rt
        assert sorted(acked) == list(range(1, count + 1))
        assert not unacked and not broker_buffered and not ready
        finalizing.set()
        return finalize_allowed.is_set()

    def record_event(name, _id, **fields):
        events.append(name)
        if name == "recognition_result":
            assert fields["run_id"] == run_id
            outcomes[fields["request_id"]] = fields["outcome"]

    monkeypatch.setattr(api, "load_dataset", lambda *args: {"123": [np.array([1., 0.])]})
    monkeypatch.setattr(api, "delete_dataset", lambda *args: True)
    monkeypatch.setattr(api, "recognize_bytes", recognize_once)
    monkeypatch.setattr(api, "backend_observation_outcome", observation)
    monkeypatch.setattr(api, "complete_backend_drain", complete)
    monkeypatch.setattr(api, "event", record_event)
    monkeypatch.setattr(api, "notify_backend_stop", Mock(side_effect=AssertionError("legacy stop")))

    class Connection(BrokerTransportStub):
        def __init__(self, _address, output=False):
            nonlocal generation
            self.output = output
            self.owner = threading.get_ident()
            self.callbacks = queue.Queue()
            self.is_closed = False
            self.consumer = None
            if not output:
                generation += 1
            self.generation = generation

        def channel(self):
            return self

        def add_on_cancel_callback(self, callback):
            pass

        def basic_qos(self, prefetch_count):
            assert prefetch_count == api.INFERENCE_WORKERS

        def confirm_delivery(self):
            pass

        def basic_consume(self, queue, on_message_callback, exclusive):
            assert exclusive and queue == "i" and self.consumer is None
            self.consumer = on_message_callback
            consume_ready.set()
            if self.generation > 1:
                reconnected.set()
            return "owner"

        def basic_cancel(self, tag):
            assert self.owner == threading.get_ident() and tag == "owner"
            assert not unacked
            ready.extend(broker_buffered)
            broker_buffered.clear()
            self.consumer = None

        def queue_declare(self, queue, passive=False, **kwargs):
            assert self.owner == threading.get_ident()
            if not self.output:
                assert passive and queue == "i"
                return SimpleNamespace(method=SimpleNamespace(
                    message_count=len(ready), consumer_count=int(self.consumer is not None)))

        queue_delete = broker_delete

        def process_data_events(self, time_limit=0):
            assert self.owner == threading.get_ident()
            if reconnect and not self.output and self.generation == 1 and interrupt.is_set():
                ready.extend(unacked)
                unacked.clear()
                raise api.pika.exceptions.StreamLostError("input connection lost")
            if (self.consumer and delivery_allowed.is_set() and ready
                    and len(unacked) < api.INFERENCE_WORKERS):
                number = ready.popleft()
                unacked[number] = True
                received.append(number)
                self.consumer(self, SimpleNamespace(delivery_tag=number, redelivered=self.generation > 1), SimpleNamespace(
                    content_type="image/jpeg", headers={"request_id": f"crop-{number}", "ts": observed_at},
                ), str(number).encode())
            try:
                self.callbacks.get(timeout=min(.005, time_limit))()
            except queue.Empty:
                pass

        def add_callback_threadsafe(self, callback):
            self.callbacks.put(callback)

        def basic_ack(self, delivery_tag):
            assert self.owner == threading.get_ident()
            if delivery_tag == count:
                assert committed.is_set()
            del unacked[delivery_tag]
            acked.append(delivery_tag)

        def basic_publish(self, **kwargs):
            assert self.owner == threading.get_ident() and self.output
            assert kwargs["properties"].message_id == f"crop-{count}"
            publications.append(json.loads(kwargs["body"]))
            if fails_publish and len(publications) == 1:
                raise api.pika.exceptions.StreamLostError("result confirm connection lost")

    monkeypatch.setattr(api, "_make_blocking_conn", Connection)
    def request_drain():
        return client.post("/api/lecture/drain", json={"lecture_id": 12, "run_id": run_id})

    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        running = pool.submit(api.run_lecture_consumer, rt)
        try:
            assert consume_ready.wait(5)
            if stop_with_inference:
                delivery_allowed.set()
                assert last_inference.wait(5)
                assert not ready and unacked
            elif not buffered:
                assert len(ready) == count and not received
            assert request_drain().status_code == 202
            delivery_allowed.set()
            assert last_inference.wait(5)
            assert not finalizing.is_set() and count not in acked
            model_released.set()
            assert commit_poll.wait(5)
            assert request_drain().status_code == 202
            assert not finalizing.is_set() and count not in acked
            if reconnect:
                interrupt.set()
                assert reconnected.wait(5)
            committed.set()
            assert finalizing.wait(5)
            assert request_drain().status_code == 202
        finally:
            model_released.set()
            delivery_allowed.set()
            committed.set()
            finalize_allowed.set()
            if not finalizing.wait(5):
                rt.request_stop()
        running.result(timeout=5)

    assert request_drain().status_code == 200
    assert sorted(received) == list(range(1, count + 1)) + ([count] if reconnect else [])
    assert sorted(acked) == list(range(1, count + 1))
    assert len(outcomes) == count and outcomes[f"crop-{count}"] == "match"
    if count > 4:
        assert [outcomes[f"crop-{number}"] for number in range(1, 5)] == [
            "no_face", "no_match", "ambiguous_match", "error",
        ]
    assert len(publications) == 1 + fails_publish + reconnect
    assert all(result == {
        "lecture_id": 12, "person_id": "123", "request_id": f"crop-{count}",
        "run_id": run_id, "observed_at": api.observation_time(observed_at),
    } for result in publications)
    terminal = "recognition_observation_confirmed" if decision == "committed" else "recognition_observation_rejected"
    if decision == "rejected":
        assert "recognition_observation_confirmed" not in events
    assert events.index(terminal) < max(
        index for index, event in enumerate(events) if event == "recognition_input_acked")
    assert events.index("recognition_input_drained") < events.index("recognition_drain_completed")
    assert api.load_pending_match(api.rdb, run_id, f"crop-{count}") is None
    if reconnect:
        assert events.count("recognition_match_replayed") == 1
    broker_delete.assert_not_called()


@pytest.mark.parametrize("matched", [False, True])
def test_crop_feedback_waits_for_confirmed_match(monkeypatch, matched):
    run_id = "bf2bbb99-22b0-49e4-9bda-16b1d4252dc1"
    metadata = dict(request_id="crop-7", run_id=run_id, stream_id="stream", track_id=4, frame_sequence=9)
    monkeypatch.setattr(api, "recognize_bytes", lambda *a, **k: [
        {"person_id": "123" if matched else None, "matched": matched, "score": .9 if matched else .2},
    ])
    feedback = []
    _consume_message(monkeypatch, b"jpeg", "image/jpeg", metadata, {"123": [np.array([1., 0.])]}, feedback)
    assert feedback == [{**metadata, "outcome": "match" if matched else "no_match"}]


def test_feedback_http_returns_only_requested_ids_from_current_run(monkeypatch, client):
    runtime = api.LectureRuntime(12, "in", "i", "out", "o", .45, "r1")
    runtime.feedback = api.FeedbackBuffer(limit=2)
    for sequence in (1, 2, 3):
        runtime.feedback.remember(api.CropIdentity("r1", "stream", 1, sequence, str(sequence)), "no_match")
    monkeypatch.setattr(api, "_lectures", {12: runtime})
    for run_id, expected in (("old", []), ("r1", ["3"])):
        response = client.post("/api/lecture/feedback", json={
            "lecture_id": 12, "run_id": run_id, "request_ids": ["1", "3", "3", "unknown"],
        })
        assert response.status_code == 200
        assert [item["request_id"] for item in response.json()["outcomes"]] == expected


def test_exact_tie_at_threshold_is_ambiguous_and_does_not_publish(monkeypatch):
    monkeypatch.setattr(recognize, "MIN_SCORE_MARGIN", 0)
    face = {"embedding": np.array([1., 0.]), "bbox": [0, 0, 10, 10]}
    monkeypatch.setattr(api, "recognize_bytes", lambda *a, **k: recognize._match_faces(
        [face], k["prebuilt_index"], k["threshold"],
    ))
    events, result = _consume_message(monkeypatch, b"jpeg", "image/jpeg", {"request_id": "tie"}, {
        "alice": [np.array([1., 0.])], "bob": [np.array([1., 0.])],
    })
    assert result["outcome"] == "ambiguous_match"
    assert result["score_margin"] == 0
    assert result["runner_up_score"] == pytest.approx(result["best_score"])
    assert not any(event[0] == "publish" for event in events)
    assert ("ack", 7) in events


@pytest.mark.parametrize("binary", [False, True])
@pytest.mark.parametrize(("rival", "margin", "expected"), [
    ([.8, .6], .08, "match"),
    ([1., 0.], 0, "ambiguous_match"),
    ([.96, .28], .08, "ambiguous_match"),
])
def test_direct_recognition_keeps_result_contract_and_rejects_ambiguous_matches(
        monkeypatch, binary, rival, margin, expected):
    monkeypatch.setattr(recognize, "DIRECT_RECOGNITION", True)
    monkeypatch.setattr(recognize, "MIN_SCORE_MARGIN", margin)
    embed = Mock(return_value=[{
        "embedding": np.array([1., 0.], dtype=np.float32), "bbox": [0, 0, 16, 12], "det_score": 1.0,
    }])
    monkeypatch.setattr(recognize, "embed_crop_direct", embed)
    monkeypatch.setattr(recognize, "recognize_target_crop", Mock(side_effect=AssertionError))
    ok, jpeg = cv2.imencode(".jpg", np.zeros((12, 16, 3), dtype=np.uint8))
    assert ok
    metadata = {"type": "face_head_crop", "request_id": "direct-crop"}
    body = jpeg.tobytes() if binary else json.dumps({
        **metadata, "image_b64": base64.b64encode(jpeg.tobytes()).decode("ascii"),
    }).encode()
    events, result = _consume_message(
        monkeypatch, body, "image/jpeg" if binary else "application/json", metadata if binary else {}, {
            "alice": [np.array([1., 0.]), np.array([.99, .14])],
            "bob": [np.array(rival)],
        },
    )
    embed.assert_called_once()
    assert embed.call_args.args[0].shape == (12, 16, 3)
    assert result["outcome"] == expected
    assert result["runner_up_score"] == pytest.approx(rival[0])
    published = [event[2] for event in events if event[0] == "publish"]
    if expected == "match":
        payload, = published
        assert payload["person_id"] == "alice"
        assert payload["request_id"] == "direct-crop"
        assert set(payload) == {"lecture_id", "person_id", "request_id", "observed_at", "run_id"}
    else:
        assert published == []
    assert ("ack", 7) in events


@pytest.mark.parametrize("binary", [False, True])
@pytest.mark.parametrize("matched", [False, True])
@pytest.mark.parametrize(("message_type", "direct"), [
    (None, False), ("probe", False), ("full_frame", False), ("face_head_crop", True),
])
def test_amqp_input_output_and_ack_contract(monkeypatch, binary, matched, message_type, direct):
    def recognize_input(data, persons, threshold, prebuilt_index):
        assert data == (b"jpeg" if binary else "anBlZw==")
        assert persons == {}
        assert threshold == .6
        np.testing.assert_array_equal(prebuilt_index[0], [[1., 0.]])
        return [{"person_id": "123", "matched": True, "score": .9}] if matched else []

    monkeypatch.setattr(recognize, "DIRECT_RECOGNITION", direct)
    monkeypatch.setattr(api, "recognize_bytes" if binary else "recognize_b64", recognize_input)
    metadata = {"threshold": .6, "request_id": "crop-7", "ts": 1794567467.52}
    if message_type is not None:
        metadata["type"] = message_type
    body = b"jpeg" if binary else json.dumps({"image_b64": "anBlZw==", **metadata}).encode()
    events, result = _consume_message(
        monkeypatch, body, "image/jpeg" if binary else "application/json",
        metadata if binary else {}, {"123": [np.array([1., 0.])]},
    )
    run_id = "bf2bbb99-22b0-49e4-9bda-16b1d4252dc1"
    input_declare = ("declare", "faces.in", True)
    assert events[0] == input_declare
    # The input queue is also probed if the consumer had to wait for output.
    events = [entry for entry in events if entry != input_declare]
    expected = [("declare", "faces.out", False), ("confirm_mode",),
                ("notify_start", 12, "faces.out", run_id)]
    if matched:
        expected.append(("publish", "faces.out", {
            "lecture_id": 12, "person_id": "123", "request_id": "crop-7",
            "run_id": run_id, "observed_at": "2026-11-13T10:57:47.520000+00:00",
        }))
        expected.append(("confirm",))
    expected.append(("ack", 7))
    assert events == expected
    assert result["outcome"] == ("match" if matched else "no_face")


@pytest.fixture
def crop_jpeg():
    ok, jpg = cv2.imencode(".jpg", np.zeros((400, 420, 3), dtype=np.uint8))
    assert ok
    return jpg.tobytes()


@pytest.fixture
def face_model_calls(monkeypatch):
    detect, embed = Mock(), Mock()
    app = SimpleNamespace(
        det_model=SimpleNamespace(detect=detect),
        models={"recognition": SimpleNamespace(get=embed)},
    )
    monkeypatch.setattr(models, "get_app", lambda: app)
    return detect, embed


def _consume_crop(monkeypatch, jpeg, binary, **metadata):
    monkeypatch.setattr(recognize, "DIRECT_RECOGNITION", False)
    metadata = {"type": "face_head_crop", "request_id": "crop-7", **metadata}
    persons = {
        "target": [np.array([1., 0., 0.])],
        "neighbor": [np.array([0., 1., 0.])],
    }
    if binary:
        if isinstance(metadata.get("face_bbox"), list):
            metadata["face_bbox"] = json.dumps(metadata["face_bbox"])
        return _consume_message(monkeypatch, jpeg, "image/jpeg", metadata, persons)

    image_b64 = base64.b64encode(jpeg).decode("ascii")
    body = json.dumps({"image_b64": f"data:image/jpeg;base64,{image_b64}", **metadata}).encode()
    return _consume_message(monkeypatch, body, "application/json", {}, persons)


def _landmarks(boxes):
    offsets = np.array([[.3, .35], [.7, .35], [.5, .55], [.35, .72], [.65, .72]])
    starts = boxes[:, None, :2]
    return starts + (boxes[:, None, 2:4] - starts) * offsets


@pytest.mark.parametrize("binary", [False, True])
@pytest.mark.parametrize(("threshold", "outcome"), [(.6, "match"), (.85, "no_match")])
def test_recognizes_target_crop_in_both_formats(monkeypatch, crop_jpeg, face_model_calls, binary, threshold, outcome):
    detect, embed = face_model_calls
    # Neighbor has higher detector and gallery scores. Target reaches IoU exactly 0.30.
    boxes = np.array([[80., 100., 520., 300., .98], [80., 100., 140., 300., .81]], dtype=np.float32)
    keypoints = _landmarks(boxes)
    detect.return_value = boxes, keypoints

    def embed_face(img, face):
        is_neighbor = face.bbox[2] == boxes[0, 2]
        face.embedding = np.array([0., 1., 0.] if is_neighbor else [.8, 0., .6], dtype=np.float32)

    embed.side_effect = embed_face
    events, result = _consume_crop(
        monkeypatch, crop_jpeg, binary, face_bbox=[40, 50, 100, 100], threshold=threshold,
    )

    detect.assert_called_once()
    embed.assert_called_once()
    selected = embed.call_args.args[1]
    np.testing.assert_array_equal(selected.bbox, boxes[1, :4])
    np.testing.assert_array_equal(selected.kps, keypoints[1])
    assert result["outcome"] == outcome
    assert result["face_count"] == 2
    assert result["best_score"] == .8
    published = [event[2]["person_id"] for event in events if event[0] == "publish"]
    assert published == (["target"] if outcome == "match" else [])
    assert events[-1] == ("ack", 7)


@pytest.mark.parametrize(("boxes", "keypoints_problem"), [
    ([[80., 100., 520., 300., .95]], None),  # IoU passes, center is outside the target.
    ([[100., 120., 180., 200., .95]], None),  # Center passes, IoU is too small.
    ([[80., 100., 280., 300., .95], [90., 110., 290., 310., .8]], None),
    ([[80., 100., 280., 300., .95]], "missing"),
    ([[80., 100., 280., 300., .95]], "wrong_shape"),
    ([[80., 100., 280., 300., .95]], "nonfinite"),
    ([[80., 100., 280., 300., .95]], "coincident"),
])
def test_unresolved_crop_is_acked_without_retry(monkeypatch, crop_jpeg, face_model_calls, boxes, keypoints_problem):
    detect, embed = face_model_calls
    boxes = np.array(boxes, dtype=np.float32)
    keypoints = _landmarks(boxes)
    if keypoints_problem == "missing":
        keypoints = None
    elif keypoints_problem == "wrong_shape":
        keypoints = keypoints[:, :4]
    elif keypoints_problem == "nonfinite":
        keypoints[0, 0, 0] = np.nan
    elif keypoints_problem == "coincident":
        keypoints[:] = keypoints[0, 0]
    detect.return_value = boxes, keypoints

    events, result = _consume_crop(monkeypatch, crop_jpeg, True, face_bbox=[40, 50, 100, 100])
    detect.assert_called_once()
    embed.assert_not_called()
    assert result["outcome"] == "target_unresolved"
    assert result["face_count"] == len(boxes)
    assert not any(event[0] == "publish" for event in events)
    assert events[-1] == ("ack", 7)


@pytest.mark.parametrize("binary", [False, True])
@pytest.mark.parametrize("metadata", [
    {}, {"face_bbox": "[40,50,"}, {"face_bbox": [40, 50, 100]},
    {"face_bbox": [40, 50, 100.0, 100]}, {"face_bbox": [True, 50, 100, 100]},
    {"face_bbox": [-1, 50, 100, 100]}, {"face_bbox": [40, 50, 0, 100]},
    {"face_bbox": [400, 50, 21, 100]}, {"face_bbox": [40, 390, 100, 11]},
])
def test_invalid_target_bbox_is_acked(monkeypatch, crop_jpeg, face_model_calls, binary, metadata):
    detect, embed = face_model_calls
    events, result = _consume_crop(monkeypatch, crop_jpeg, binary, **metadata)
    detect.assert_not_called()
    embed.assert_not_called()
    assert result["outcome"] == "invalid_face_bbox"
    assert result["face_count"] == 0
    assert not any(event[0] == "publish" for event in events)
    assert events[-1] == ("ack", 7)


@pytest.mark.parametrize("found_on_retry", [False, True])
def test_target_crop_rescales_original_bbox_on_detector_retry(monkeypatch, crop_jpeg, face_model_calls, found_on_retry):
    detect, embed = face_model_calls
    h, w = 400, 420
    first_shape, retry_shape = (803, 833), (1605, 1667)
    resize = Mock(side_effect=[np.zeros((*shape, 3), dtype=np.uint8) for shape in (first_shape, retry_shape)])
    monkeypatch.setattr(recognize.cv2, "resize", resize)
    get_embedding = Mock(wraps=recognize.get_target_face_embedding)
    monkeypatch.setattr(recognize, "get_target_face_embedding", get_embedding)
    bbox = np.array([40, 50, 140, 150])
    retry_h, retry_w = retry_shape
    retry_bbox = bbox * [retry_w / w, retry_h / h, retry_w / w, retry_h / h]
    boxes = np.array([[*retry_bbox, .9]], dtype=np.float32)
    empty_detection = (np.empty((0, 5)), None)
    detect.side_effect = [empty_detection, (boxes, _landmarks(boxes)) if found_on_retry else empty_detection]
    embed.side_effect = lambda img, face: setattr(face, "embedding", np.array([1., 0., 0.]))

    events, result = _consume_crop(monkeypatch, crop_jpeg, True, face_bbox=[40, 50, 100, 100])

    assert detect.call_count == 2
    for call, (resized_h, resized_w) in zip(get_embedding.call_args_list, (first_shape, retry_shape), strict=True):
        image, target_bbox = call.args
        sx, sy = resized_w / w, resized_h / h
        assert image.shape[:2] == (resized_h, resized_w)
        np.testing.assert_allclose(target_bbox, bbox * [sx, sy, sx, sy])
    assert embed.call_count == int(found_on_retry)
    assert result["outcome"] == ("match" if found_on_retry else "no_face")
    assert result["face_count"] == int(found_on_retry)
    published = [event[2]["person_id"] for event in events if event[0] == "publish"]
    assert published == (["target"] if found_on_retry else [])
    assert events[-1] == ("ack", 7)


def _reliable_delivery(monkeypatch, failures=(), stop=False, disconnect=False, reconnect=False,
                       startup_in_failures=0, startup_out_failures=0, recycle=False, delete_queue=False,
                       delete_queue_during_wait=False):
    events, heartbeats, bodies = [], [], []
    failed, input_lost = threading.Event(), threading.Event()
    rt = api.LectureRuntime(12, "in", "faces.in", "out", "faces.out", .45, "run-1")
    monkeypatch.setattr(api, "load_dataset", lambda *a: {"123": [np.array([1., 0.])]})
    monkeypatch.setattr(api, "recognize_bytes", lambda *a, **k: [
        {"person_id": "123", "matched": True, "score": .9}])
    monkeypatch.setattr(api, "notify_backend_start", lambda *a: None)
    monkeypatch.setattr(api, "notify_backend_stop", lambda *a: events.append(("backend_stopped", {})))
    monkeypatch.setattr(api, "event", lambda name, *a, **k: events.append((name, {**k, "at": time.monotonic()})))
    remaining = list(failures)
    acked = threading.Event()
    input_generation = [0]
    queue_deleted = threading.Event()

    class Connection(BrokerTransportStub):
        def __init__(self, output):
            self.output = output
            if not output:
                input_generation[0] += 1
            self.generation = input_generation[0]
            self.owner = threading.get_ident()
            self.is_closed = False
            self.callbacks = queue.Queue()
        def channel(self):
            return Channel(self)
        def add_callback_threadsafe(self, callback):
            self.callbacks.put(callback)
        def process_data_events(self, time_limit=0):
            assert threading.get_ident() == self.owner
            self.poll_interrupt()
            if delete_queue_during_wait and not self.output and self.generation == 2:
                # Delete only after the replacement channel passed its first passive declare.
                queue_deleted.set()
            try:
                self.callbacks.get(timeout=time_limit)()
            except queue.Empty:
                pass
        def close(self):
            assert threading.get_ident() == self.owner
            self.is_closed = True

    class Channel:
        is_closed = False
        def __init__(self, connection):
            self.connection = connection
        def check(self):
            assert threading.get_ident() == self.connection.owner
        def queue_declare(self, **kwargs):
            self.check()
            if (delete_queue and not self.connection.output and self.connection.generation > 1
                    and (not delete_queue_during_wait or queue_deleted.is_set())):
                assert kwargs.get("passive")
                raise api.pika.exceptions.ChannelClosedByBroker(404, "queue deleted")
        def confirm_delivery(self):
            self.check()
            events.append(("confirm_mode", {}))
        def basic_qos(self, **kwargs):
            assert kwargs["prefetch_count"] == api.INFERENCE_WORKERS
        def basic_consume(self, **kwargs):
            self.callback = kwargs["on_message_callback"]
        def start_consuming(self):
            self.check()
            if delete_queue and not remaining:
                return  # RabbitMQ canceled the consumer after queue deletion.
            self.callback(self, SimpleNamespace(delivery_tag=1),
                          SimpleNamespace(content_type="image/jpeg", headers={"request_id": "stable-id", "ts": 1794567467.52}), b"jpeg")
            deadline = time.monotonic() + 10
            while not acked.is_set() and not self.connection.is_closed:
                assert time.monotonic() < deadline
                heartbeats.append(time.monotonic())
                if delete_queue and failed.is_set():
                    return
                if reconnect and self.connection.generation == 1 and failed.is_set():
                    raise api.pika.exceptions.StreamLostError("input lost")
                if (stop or disconnect) and failed.is_set():
                    if disconnect:
                        self.connection.is_closed = True
                        input_lost.set()
                    rt.stop_event.set()
                    return
                self.connection.process_data_events(time_limit=.01)
            if acked.is_set():
                rt.stop_event.set()
        def basic_publish(self, **kwargs):
            self.check()
            assert kwargs["mandatory"]
            assert kwargs["properties"].delivery_mode == 2
            assert kwargs["properties"].message_id == "stable-id"
            bodies.append(kwargs["body"])
            events.append(("publish", {}))
            if remaining:
                failure = remaining.pop(0)
                failed.set()
                if isinstance(failure, Exception):
                    raise failure
                return failure
            if disconnect:
                failed.set()
                assert input_lost.wait(2)
            events.append(("confirmed", {}))
        def basic_ack(self, **kwargs):
            self.check()
            events.append(("ack", {}))
            acked.set()
    startup_failures = {False: startup_in_failures, True: startup_out_failures}
    def connect(url, output=False):
        if startup_failures[output]:
            startup_failures[output] -= 1
            raise api.pika.exceptions.AMQPConnectionError("startup outage")
        return Connection(output)
    monkeypatch.setattr(api, "_make_blocking_conn", connect)
    if recycle:
        submit = api.ResultPublisher.submit
        rejected = False

        def reject_once(publisher, payload):
            nonlocal rejected
            if not rejected:
                rejected = True
                raise RuntimeError("pending_results_limit")
            return submit(publisher, payload)

        monkeypatch.setattr(api.ResultPublisher, "submit", reject_once)
    api.run_lecture_consumer(rt)
    return events, heartbeats, bodies


@pytest.mark.parametrize("failure", [
    api.pika.exceptions.UnroutableError([]), api.pika.exceptions.NackError([]),
    api.pika.exceptions.StreamLostError("connection lost"), False,
])
def test_failed_result_retries_same_bytes_before_input_ack(monkeypatch, failure):
    events, heartbeats, bodies = _reliable_delivery(monkeypatch, [failure])
    names = [name for name, _ in events]
    assert names.index("recognition_publish_failed") < names.index("confirmed") < names.index("ack")
    assert names.count("confirm_mode") == 2  # A replacement channel enables confirms again.
    assert names.count("ack") == 1
    assert len(bodies) == 2 and bodies[0] == bodies[1]
    assert len(heartbeats) >= 10  # Input owner kept pumping events during the 250ms retry.
    published = next(fields for name, fields in events if name == "recognition_published")
    assert published["attempt"] == 2 and published["publish_confirm_ms"] >= 0


@pytest.mark.parametrize("stop,disconnect", [(True, False), (False, True)])
def test_unfinished_result_on_stop_or_input_disconnect_is_not_acked(monkeypatch, stop, disconnect):
    events, _, _ = _reliable_delivery(monkeypatch,
        [api.pika.exceptions.StreamLostError("outage")] if stop else [], stop, disconnect)
    assert not any(name == "ack" for name, _ in events)


def test_result_backlog_is_bounded_by_prefetch_and_stop_resolves_waiters(monkeypatch):
    entered, release = threading.Event(), threading.Event()
    class Channel:
        is_closed = False
        def queue_declare(self, **kwargs): pass
        def confirm_delivery(self): pass
        def basic_publish(self, **kwargs):
            entered.set()
            assert release.wait(5)
            raise api.pika.exceptions.StreamLostError("outage")
    class Connection(BrokerTransportStub):
        is_closed = False
        def __init__(self): self.owner = threading.get_ident()
        def channel(self): return Channel()
        def close(self): self.is_closed = True
    monkeypatch.setattr(api, "_make_blocking_conn", lambda *a: Connection())
    publisher = api.ResultPublisher(api.LectureRuntime(12, "in", "i", "out", "o", .5, "r1"), 4)
    try:
        publisher.ready.result(timeout=2)
        pending = [publisher.submit({"request_id": str(i), "person_id": "123"}) for i in range(4)]
        assert entered.wait(2)
        with pytest.raises(RuntimeError, match="pending_results_limit"):
            publisher.submit({"request_id": "overflow"})
        publisher.stopped.set()
        release.set()
        publisher.close()
        assert all(f.result(timeout=1) is False for f in pending)
    finally:
        release.set()
        publisher.close()


def test_slot_wait_and_inference_time_are_measured_separately(monkeypatch):
    runtime.reset_inference_metrics()
    with runtime.inference_slot():
        time.sleep(.005)
    metrics = runtime.inference_metrics()
    assert metrics["slot_wait_ms"] >= 0
    assert metrics["inference_ms"] >= 4


def test_input_reconnect_redelivers_the_same_request_in_the_active_run(monkeypatch):
    events, heartbeats, bodies = _reliable_delivery(
        monkeypatch, [api.pika.exceptions.StreamLostError("output lost")], reconnect=True)
    names = [name for name, _ in events]
    assert names.count("recognition_input_reconnecting") == 1
    assert names.count("ack") == 1  # ACK only belongs to the replacement input channel.
    assert len(bodies) == 3 and bodies[0] == bodies[1] == bodies[2]
    assert json.loads(bodies[-1])["run_id"] == "run-1"


def test_result_retry_backoff_is_250_500_1000_then_2000ms(monkeypatch):
    events, _, bodies = _reliable_delivery(monkeypatch, [False] * 4)
    failures = [fields["at"] for name, fields in events if name == "recognition_publish_failed"]
    published = next(fields["at"] for name, fields in events if name == "recognition_published")
    for elapsed, minimum in zip(np.diff(failures + [published]), (.25, .5, 1., 2.)):
        assert elapsed >= minimum - .005
    assert len(bodies) == 5 and len(set(bodies)) == 1


def test_stop_while_input_is_reconnecting_sets_the_stop_signal(client):
    rt = api.LectureRuntime(12, "in", "i", "out", "o", .5, "r1")
    rt.running = True
    api._lectures[12] = rt
    crop = api.CropIdentity("r1", "stream", 1, 1, "crop")
    rt.feedback.remember(crop, "no_match")
    result = client.post("/api/lecture/stop", json={"lecture_id": 12})
    assert result.json()["status"] == "stopping"
    assert rt.stop_event.is_set()
    rt.feedback.remember(crop, "match")  # An in-flight result may outlive the stop request.
    assert rt.feedback.find(["crop"]) == []


def test_new_run_stops_retries_from_the_superseded_runtime(client, monkeypatch):
    old = api.LectureRuntime(12, "in", "old.in", "out", "old.out", .5,
                             "bf2bbb99-22b0-49e4-9bda-16b1d4252dc1")
    old.running = True
    api._lectures[12] = old
    old.feedback.remember(api.CropIdentity(old.run_id, "stream", 1, 1, "old-crop"), "no_match")
    monkeypatch.setattr(api, "resolve_out_amqp_url_from_env", lambda: "amqp://out")
    monkeypatch.setattr(api, "resolve_out_queue_for_lecture", lambda _: "new.out")
    monkeypatch.setattr(api, "_test_rabbit_connect", lambda *a: None)
    monkeypatch.setattr(api, "backend_cfg", lambda: ("http://backend", "/start", "/stop"))
    monkeypatch.setattr(api.requests, "get", lambda *a, **k: SimpleNamespace(
        raise_for_status=lambda: None, json=lambda: {"users_data": []}))
    class Thread:
        def __init__(self, **kwargs): pass
        def start(self): pass
    monkeypatch.setattr(api, "threading", SimpleNamespace(Thread=Thread, Event=threading.Event))
    result = client.post("/api/lecture/start", json={"lecture_id": 12, "in_amqp_url": "amqp://in",
        "in_queue": "new.in", "run_id": "bf2bbb99-22b0-49e4-9bda-16b1d4252dc2"})
    assert result.status_code == 200 and result.json()["status"] == "started"
    assert old.stop_event.is_set()
    assert old.feedback.find(["old-crop"]) == []
    current = api._lectures[12]
    assert current.run_id.endswith("2dc2")
    current.feedback.remember(api.CropIdentity(current.run_id, "stream", 1, 1, "new-crop"), "match")
    assert len(current.feedback.find(["new-crop"])) == 1


@pytest.mark.parametrize("input_failures,output_failures", [(1, 0), (0, 1), (1, 1)])
def test_transient_broker_failure_at_start_keeps_the_same_run_alive(monkeypatch, input_failures, output_failures):
    events, _, bodies = _reliable_delivery(monkeypatch,
        startup_in_failures=input_failures, startup_out_failures=output_failures)
    assert sum(name == "ack" for name, _ in events) == 1
    assert len(bodies) == 1 and json.loads(bodies[0])["run_id"] == "run-1"


@pytest.mark.parametrize("stage", ["connect", "qos", "register", "start"])
def test_stop_during_input_reconnect_cannot_enter_consuming_after_stop(monkeypatch, stage):
    rt = api.LectureRuntime(12, "in", "i", "out", "o", .5, "r1")
    monkeypatch.setattr(api, "_lectures", {12: rt})
    monkeypatch.setattr(api, "load_dataset", lambda *a: {})
    monkeypatch.setattr(api, "notify_backend_start", lambda *a: None)
    monkeypatch.setattr(api, "notify_backend_stop", lambda *a: None)
    connections, consuming, closed_at_stop_callback = [], [], []
    generation = [0]
    class Connection(BrokerTransportStub):
        def __init__(self, output):
            self.output = output
            self.owner = threading.get_ident()
            self.is_closed = False
            self.callbacks = queue.Queue()
            if not output:
                generation[0] += 1
            self.generation = generation[0]
            connections.append(self)
        def channel(self): return Channel(self)
        def add_callback_threadsafe(self, callback): self.callbacks.put(callback)
        def process_data_events(self, time_limit=0):
            assert threading.get_ident() == self.owner
            self.poll_interrupt()
            try: self.callbacks.get(timeout=time_limit)()
            except queue.Empty: pass
        def close(self):
            raise AssertionError("AMQP close would wait for the broker")
    class Channel:
        is_closed = False
        def __init__(self, connection): self.conn = connection
        def queue_declare(self, **kwargs): pass
        def basic_qos(self, **kwargs):
            if not self.conn.output and self.conn.generation == 2 and stage == "qos":
                assert api.lecture_stop(api.LectureStopIn(lecture_id=12))["status"] == "stopping"
                # Simulate the low-level I/O loop waiting for Basic.QosOk.
                self.conn.poll_interrupt()
                assert self.conn.is_closed
                raise api.pika.exceptions.StreamLostError("interrupted during QoS setup")
        def confirm_delivery(self): pass
        def basic_consume(self, **kwargs):
            if self.conn.generation == 2 and stage == "register":
                assert api.lecture_stop(api.LectureStopIn(lecture_id=12))["status"] == "stopping"
                # Interrupt before registration/start_consuming.
                self.conn.process_data_events()
        def stop_consuming(self): pass  # Pika has no active consumer yet at this point.
        def start_consuming(self):
            consuming.append(self.conn.generation)
            if self.conn.generation == 1:
                raise api.pika.exceptions.StreamLostError("reconnect")
            if stage == "start":
                # Simulate the remaining race immediately after the final stop check.
                api.lecture_stop(api.LectureStopIn(lecture_id=12))
                self.conn.process_data_events()
                closed_at_stop_callback.append(self.conn.is_closed)
                return
            # Bound a regression failure instead of hanging the test forever.
            raise AssertionError("start_consuming was entered after stop")
    def connect(url, output=False):
        conn = Connection(output)
        if not output and conn.generation == 2 and stage == "connect":
            api.lecture_stop(api.LectureStopIn(lecture_id=12))
        return conn
    monkeypatch.setattr(api, "_make_blocking_conn", connect)
    api.run_lecture_consumer(rt)
    assert consuming == ([1, 2] if stage == "start" else [1])
    if stage == "start":
        assert closed_at_stop_callback == [True]
    assert all(conn.is_closed for conn in connections)
    assert not rt.running


def test_broker_connect_attempts_have_a_bounded_network_timeout(monkeypatch):
    parameters = []
    monkeypatch.setattr(api.pika, "BlockingConnection", lambda value: parameters.append(value))
    for output in (False, True):
        api._make_blocking_conn("amqp://guest:guest@localhost/", output)
    for value in parameters:
        assert value.connection_attempts == 1
        assert value.retry_delay == 0
        assert value.socket_timeout == 2
        assert value.stack_timeout == 5



@pytest.mark.parametrize("delete_queue", [False, True])
def test_stop_while_output_startup_is_unavailable_cancels_readiness(monkeypatch, delete_queue):
    rt = api.LectureRuntime(12, "in", "i", "out", "o", .5, "r1")
    monkeypatch.setattr(api, "_lectures", {12: rt})
    monkeypatch.setattr(api, "load_dataset", lambda *a: {})
    notifications, publishers = [], []
    unavailable = threading.Event()
    queue_deleted = threading.Event()
    declarations = []
    monkeypatch.setattr(api, "notify_backend_start", lambda *a: notifications.append("start"))
    monkeypatch.setattr(api, "notify_backend_stop", lambda *a: notifications.append("stop"))
    publisher_type = api.ResultPublisher
    def publisher(*args):
        value = publisher_type(*args)
        publishers.append(value)
        return value
    monkeypatch.setattr(api, "ResultPublisher", publisher)
    class Channel:
        is_closed = False
        def queue_declare(self, **kwargs):
            declarations.append(kwargs)
            if queue_deleted.is_set():
                assert kwargs.get("passive") is True
                raise api.pika.exceptions.ChannelClosedByBroker(404, "queue deleted")
        def basic_qos(self, **kwargs): pass
    class Connection(BrokerTransportStub):
        def __init__(self):
            self.is_closed = False
            self.owner = threading.get_ident()
            self.callbacks = queue.Queue()
        def channel(self): return Channel()
        def add_callback_threadsafe(self, callback): self.callbacks.put(callback)
        def process_data_events(self, time_limit=0):
            assert threading.get_ident() == self.owner
            self.poll_interrupt()
            try: self.callbacks.get(timeout=time_limit)()
            except queue.Empty: pass
        def close(self):
            assert threading.get_ident() == self.owner
            self.is_closed = True
    def connect(url, output=False):
        if output:
            unavailable.set()
            raise api.pika.exceptions.AMQPConnectionError("offline")
        return Connection()
    monkeypatch.setattr(api, "_make_blocking_conn", connect)
    with concurrent.futures.ThreadPoolExecutor() as pool:
        running = pool.submit(api.run_lecture_consumer, rt)
        try:
            assert unavailable.wait(3)
            if delete_queue:
                queue_deleted.set()  # No consumer is registered to receive Basic.Cancel.
            else:
                assert api.lecture_stop(api.LectureStopIn(lecture_id=12))["status"] == "stopping"
            running.result(timeout=2)
        finally:
            rt.stop_event.set()
    if delete_queue:
        assert len(declarations) >= 2
        assert all(item.get("passive") is True for item in declarations)
    assert not rt.running and notifications == []
    assert len(publishers) == 1
    assert publishers[0].ready.result(timeout=1) is False
    assert not publishers[0].thread.is_alive()


def test_local_input_recycle_redelivers_without_stopping_the_lecture(monkeypatch):
    events, _, bodies = _reliable_delivery(monkeypatch, recycle=True)
    names = [name for name, _ in events]
    assert names.count("recognition_output_rejected") == 1
    assert names.count("recognition_input_reconnecting") == 1
    assert names.count("ack") == 1
    assert names.index("ack") < names.index("backend_stopped")
    assert len(bodies) == 1 and json.loads(bodies[0])["run_id"] == "run-1"


def test_cancelled_consumer_ends_run_when_broker_confirms_queue_deletion(monkeypatch):
    events, _, bodies = _reliable_delivery(monkeypatch, delete_queue=True)
    names = [name for name, _ in events]
    assert names.count("recognition_input_reconnecting") == 1
    assert names.count("recognition_input_queue_missing") == 1
    assert names.count("backend_stopped") == 1
    assert names.index("recognition_input_queue_missing") < names.index("backend_stopped")
    assert not bodies


def test_deleted_queue_stops_while_a_previous_result_is_waiting_for_output(monkeypatch):
    events, _, bodies = _reliable_delivery(monkeypatch, failures=[False, False], delete_queue=True)
    names = [name for name, _ in events]
    assert bodies
    assert "recognition_input_queue_missing" in names
    assert "recognition_unacked_on_stop" in names
    assert "confirmed" not in names and "ack" not in names
    assert names.count("backend_stopped") == 1


def test_queue_deleted_after_reconnect_is_seen_while_old_output_is_pending(monkeypatch):
    events, _, bodies = _reliable_delivery(monkeypatch, failures=[False] * 4,
        delete_queue=True, delete_queue_during_wait=True)
    names = [name for name, _ in events]
    assert bodies
    assert names.count("recognition_input_reconnecting") == 1
    assert names.count("recognition_input_queue_missing") == 1
    assert names.count("backend_stopped") == 1
    assert "confirmed" not in names and "ack" not in names


def test_observation_response_requires_the_exact_key_and_negotiated_outcome(monkeypatch):
    rt = SimpleNamespace(lecture_id=42, run_id="run", outcome_version=1)
    monkeypatch.setattr(api, "backend_cfg", lambda: ("http://backend", "/start", "/stop"))
    reply = Mock(status_code=200)
    get = Mock(return_value=reply)
    monkeypatch.setattr(api.requests, "get", get)
    key = dict(outcome_version=1, lecture_id=42, run_id="run", request_id="request")
    reply.json.return_value = dict(**key, outcome="rejected", reason="student_missing")
    assert api.backend_observation_outcome(rt, "request") == ("rejected", "student_missing")
    assert get.call_args.args[0].endswith("/runs/run/outcomes/request")
    for patch in ({"lecture_id": 41}, {"run_id": "other"}, {"request_id": "other"},
                  {"outcome_version": 2}, {"reason": "timeout"}, {"reason": None}, {"outcome": "unknown"}):
        reply.json.return_value = {**key, "outcome": "rejected", "reason": "student_missing", **patch}
        with pytest.raises(ValueError):
            api.backend_observation_outcome(rt, "request")
    reply.status_code = 404
    assert api.backend_observation_outcome(rt, "request") == ("pending", None)
    reply.status_code = 503
    reply.raise_for_status.side_effect = api.requests.HTTPError("unavailable")
    with pytest.raises(api.requests.HTTPError):
        api.backend_observation_outcome(rt, "request")
    reply.raise_for_status.side_effect = None
    reply.status_code = 200
    rt.outcome_version = 0
    assert api.backend_observation_outcome(rt, "request") == ("committed", None)
    assert get.call_args.args[0].endswith("/runs/run/observations/request")


def gallery_case(monkeypatch, run_id="bf2bbb99-22b0-49e4-9bda-16b1d4252dc1"):
    state = {"value": "unregistered"}
    monkeypatch.setattr(api, "resolve_out_amqp_url_from_env", lambda: "amqp://out")
    monkeypatch.setattr(api, "resolve_out_queue_for_lecture", lambda _: "results.12")
    monkeypatch.setattr(api, "_test_rabbit_connect", lambda *_: None)
    monkeypatch.setattr(api, "backend_cfg", lambda: ("http://backend", "/start", "/stop"))
    monkeypatch.setattr(api, "gallery_state", lambda *_: state["value"])
    monkeypatch.setattr(api, "fetch_backend_persons", Mock(return_value={"one": [np.array([.5, 0.])]}))
    payload = api.LectureStartIn(lecture_id=12, in_amqp_url="amqp://in", in_queue="crops",
                                run_id=run_id, drain_version=1)
    return state, payload, dataset_store.key_persons(12, run_id), run_id


@pytest.mark.parametrize("failure", ["registration", "lost_response", "thread", "late_success"])
def test_failed_start_cleanup_and_retired_gallery_cannot_be_recreated(client, monkeypatch, failure):
    state, payload, key, rid = gallery_case(monkeypatch)
    started = []

    def register(rt):
        assert api.rdb.get(key) and api.rdb.expiry[key] > 0
        if failure == "registration":
            raise api.requests.HTTPError("registration refused")
        state["value"] = "running"
        if failure == "lost_response":
            raise api.requests.Timeout()
        if failure == "late_success":
            state["value"] = "interrupted"
        return False

    def start(thread):
        started.append(thread)
        raise RuntimeError("thread unavailable")

    monkeypatch.setattr(api, "register_drain_run", register)
    with monkeypatch.context() as changes:
        changes.setattr(api.threading.Thread, "start", start)
        with pytest.raises(api.HTTPException):
            api.lecture_start(payload)
    assert bool(started) == (failure == "thread")
    assert not api._lectures[12].running
    if failure in ("lost_response", "thread"):
        assert api.rdb.exists(key) and key not in api.rdb.expiry
        assert api.reconcile_gallery(12, rid) is False
        assert api.rdb.exists(key)
    elif failure == "registration":
        assert key in api.rdb.expiry
    else:
        assert not api.rdb.exists(key)
    state["value"] = "interrupted"
    api._lectures.clear()
    api.sweep_galleries()
    assert not api.rdb.exists(key)
    assert api.reconcile_gallery(12, rid)
    with pytest.raises(api.HTTPException) as stale:
        api.lecture_start(payload)
    assert stale.value.status_code == 409
    assert not api.rdb.exists(key)
    assert api.fetch_backend_persons.call_count == 1


def test_sweep_retries_exact_gallery_without_deleting_live_snapshot_or_pending_match(client, monkeypatch):
    state, _, key, rid = gallery_case(monkeypatch)
    live = "bf2bbb99-22b0-49e4-9bda-16b1d4252dc2"
    for run in (rid, live):
        dataset_store.save_dataset(api.rdb, 12, {}, run, preparing=True)
    api.save_pending_match(api.rdb, live, "req", {"ok": True})
    monkeypatch.setattr(api, "gallery_state", lambda _, run: "running" if run == live else state["value"])
    state["value"] = "interrupted"
    with monkeypatch.context() as changes:
        changes.setattr(api.rdb, "delete", Mock(side_effect=api.RedisError("offline")))
        api.sweep_galleries()
        assert api.rdb.exists(key)
    api.sweep_galleries()
    assert not api.rdb.exists(key)
    assert api.load_dataset(api.rdb, 12, live) == {} and not api.rdb.expiry
    assert api.load_pending_match(api.rdb, live, "req") == {"ok": True}
    assert client.post("/api/lecture/cleanup", json={"lecture_id": 12, "run_id": live}).status_code == 503
    assert api.load_dataset(api.rdb, 12, live) == {}


def test_parallel_start_uses_one_snapshot_and_missing_active_gallery_is_not_rebuilt(client, monkeypatch):
    state, payload, key, rid = gallery_case(monkeypatch)
    entered, release = threading.Event(), threading.Event()

    def register(rt):
        entered.set()
        assert release.wait(5)
        state["value"] = "running"
        return False

    calls = []
    monkeypatch.setattr(api, "register_drain_run", register)
    monkeypatch.setattr(api, "run_lecture_consumer", lambda rt: calls.append(rt.run_id))
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(api.lecture_start, payload)
        assert entered.wait(5)
        second = pool.submit(api.lecture_start, payload)
        try:
            # Recovery otherwise inserts a legacy drain_version=0 row for
            # an unconfirmed run and the actual rollback gets HTTP 404.
            assert not any(row["running"] for row in api.lecture_status()["lectures"])
        finally:
            release.set()
        assert first.result(timeout=5)["status"] == "started"
        assert second.result(timeout=5)["status"] == "already_running"
    api._lectures[12].thread.join(timeout=3)
    assert api.lecture_status()["lectures"][0]["running"]
    assert calls == [rid] and api.fetch_backend_persons.call_count == 1
    api._lectures.clear()
    api.rdb.delete(key)
    with pytest.raises(api.HTTPException) as error:
        api.lecture_start(payload)
    assert error.value.detail == "run_gallery_missing"
    assert api.fetch_backend_persons.call_count == 1
