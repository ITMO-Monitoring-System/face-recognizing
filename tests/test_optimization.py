import base64
import concurrent.futures
import json
import threading
from types import SimpleNamespace
from unittest.mock import Mock

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

import api
from face_service.core import recognize, retina_embending as models, runtime
from logic import dataset_store


class MemoryRedis:
    def __init__(self):
        self.data = {}

    def set(self, key, value):
        self.data[key] = value

    def get(self, key):
        return self.data.get(key)

    def delete(self, key):
        return int(self.data.pop(key, None) is not None)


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


def _consume_message(monkeypatch, body, content_type, headers, persons):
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

    class Channel:
        def queue_declare(self, **kwargs):
            events.append(("declare", kwargs["queue"], kwargs.get("passive", False)))
        def basic_qos(self, **kwargs):
            pass
        def basic_consume(self, **kwargs):
            self.callback = kwargs["on_message_callback"]
        def start_consuming(self):
            props = SimpleNamespace(content_type=content_type, headers=headers)
            self.callback(self, SimpleNamespace(delivery_tag=7), props, body)
        def basic_publish(self, **kwargs):
            events.append(("publish", kwargs["routing_key"], json.loads(kwargs["body"])))
        def basic_ack(self, **kwargs):
            events.append(("ack", kwargs["delivery_tag"]))
    class Connection:
        is_closed = False
        def channel(self):
            return Channel()
        def add_callback_threadsafe(self, callback):
            callback()
        def close(self):
            self.is_closed = True
    monkeypatch.setattr(api, "_make_blocking_conn", lambda *a: Connection())
    api.run_lecture_consumer(rt)
    assert not rt.running
    result, = results
    return events, result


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
    expected = [("declare", "faces.in", True), ("declare", "faces.out", False),
                ("notify_start", 12, "faces.out", run_id)]
    if matched:
        expected.append(("publish", "faces.out", {
            "lecture_id": 12, "person_id": "123", "request_id": "crop-7",
            "run_id": run_id, "observed_at": "2026-11-13T10:57:47.520000+00:00",
        }))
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
    assert result["outcome"] == ("match" if found_on_retry else "target_unresolved")
    assert result["face_count"] == int(found_on_retry)
    published = [event[2]["person_id"] for event in events if event[0] == "publish"]
    assert published == (["target"] if found_on_retry else [])
    assert events[-1] == ("ack", 7)
