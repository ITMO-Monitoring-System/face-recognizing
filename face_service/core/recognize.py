from __future__ import annotations

import base64
import logging
import os
from pathlib import Path
from typing import Any

from .runtime import inference_slot

import cv2
import numpy as np

from .retina_embending import embed_crop_direct, get_face_embeddings, get_target_face_embedding

log = logging.getLogger(__name__)
DEFAULT_RECOGNITION_THRESHOLD = float(os.getenv("FACE_RECOGNITION_THRESHOLD", "0.55"))
MIN_SCORE_MARGIN = float(os.getenv("FACE_RECOGNITION_MIN_MARGIN", "0"))
if not 0 <= MIN_SCORE_MARGIN <= 2:
    raise ValueError("FACE_RECOGNITION_MIN_MARGIN must be between 0 and 2")
DIRECT_RECOGNITION = os.getenv("FACE_DIRECT_RECOGNITION", "0") == "1"


def build_persons_index(
    persons: dict[str, list[np.ndarray]],
) -> tuple[np.ndarray, np.ndarray, list[str]] | tuple[None, None, None]:
    """Pre-stack normalized embeddings + pid group offsets for fast matmul + reduceat.

    Returns (emb_matrix, group_starts, unique_pids) where rows in emb_matrix are grouped
    by pid and group_starts[i] is the first row of unique_pids[i]. This lets us replace
    the per-frame Python aggregation loop with a single np.maximum.reduceat call.
    """
    if not persons:
        return None, None, None

    all_embs: list[np.ndarray] = []
    group_starts: list[int] = []
    unique_pids: list[str] = []
    for pid, embs in persons.items():
        if not embs:
            continue
        group_starts.append(len(all_embs))
        unique_pids.append(pid)
        for e in embs:
            norm = np.linalg.norm(e)
            all_embs.append(e / (norm + 1e-9))

    if not all_embs:
        return None, None, None

    return (
        np.stack(all_embs).astype(np.float32),
        np.asarray(group_starts, dtype=np.int64),
        unique_pids,
    )


# Back-compat shim for any external callers
def _build_persons_index(
    persons: dict[str, list[np.ndarray]],
) -> tuple[np.ndarray, list[str]] | tuple[None, None]:
    emb_matrix, _, unique_pids = build_persons_index(persons)
    if emb_matrix is None:
        return None, None
    # Flat pid list matching emb_matrix rows (for legacy callers)
    flat: list[str] = []
    for pid, embs in persons.items():
        for _ in embs:
            flat.append(pid)
    return emb_matrix, flat


def _match_face(
    emb: np.ndarray,
    emb_matrix: np.ndarray,
    group_starts: np.ndarray,
    unique_pids: list[str],
    already_normalized: bool = False,
) -> tuple[str, float, float | None]:
    emb_norm = emb if already_normalized else emb / (np.linalg.norm(emb) + 1e-9)
    sims = emb_matrix @ emb_norm  # (N,)
    # Per-pid best score via segmented max
    per_pid = np.maximum.reduceat(sims, group_starts)
    best_idx = int(np.argmax(per_pid))
    runner_up = float(np.partition(per_pid, -2)[-2]) if len(per_pid) > 1 else None
    return unique_pids[best_idx], float(per_pid[best_idx]), runner_up


def recognize_bgr(
    img_bgr: np.ndarray,
    persons: dict[str, list[np.ndarray]],
    threshold: float = DEFAULT_RECOGNITION_THRESHOLD,
    prebuilt_index: tuple[np.ndarray, np.ndarray, list[str]] | None = None,
) -> list[dict[str, Any]]:
    if DIRECT_RECOGNITION:
        faces = embed_crop_direct(img_bgr)
    else:
        faces = get_face_embeddings(img_bgr)
    if not faces:
        return []

    index = prebuilt_index if prebuilt_index is not None else build_persons_index(persons)
    return _match_faces(faces, index, threshold, already_normalized=DIRECT_RECOGNITION)


def _match_faces(
    faces: list[dict[str, Any]],
    persons_index: tuple[np.ndarray, np.ndarray, list[str]] | tuple[None, None, None],
    threshold: float,
    *,
    already_normalized: bool = False,
) -> list[dict[str, Any]]:
    emb_matrix, group_starts, unique_pids = persons_index
    results: list[dict[str, Any]] = []
    for face in faces:
        emb = face["embedding"]

        if emb_matrix is None:
            best_id, best_score, runner_up = None, -1.0, None
        else:
            best_id, best_score, runner_up = _match_face(
                emb, emb_matrix, group_starts, unique_pids,
                already_normalized=already_normalized,
            )

        margin = best_score - runner_up if runner_up is not None else None
        ambiguous = best_score >= threshold and margin is not None and (margin == 0 or margin < MIN_SCORE_MARGIN)
        match = best_id is not None and best_score >= threshold and not ambiguous
        results.append(
            {
                "bbox": face["bbox"],
                "person_id": best_id if match else None,
                "confidence": round(best_score, 4),
                "score": round(best_score, 4),
                "matched": match,
                "outcome": "match" if match else "ambiguous_match" if ambiguous else "no_match",
                "runner_up_score": runner_up,
                "score_margin": margin,
                "det_score": round(float(face.get("det_score", 0.0)), 4),
            }
        )

    return results


def recognize_image(
    image_path: str | Path,
    persons: dict[str, list[np.ndarray]],
    threshold: float = DEFAULT_RECOGNITION_THRESHOLD,
) -> list[dict[str, Any]]:
    img = cv2.imread(str(image_path))
    if img is None:
        return []
    return recognize_bgr(img, persons, threshold=threshold)


def recognize_bytes(
    img_bytes: bytes,
    persons: dict[str, list[np.ndarray]],
    threshold: float = DEFAULT_RECOGNITION_THRESHOLD,
    prebuilt_index: tuple[np.ndarray, np.ndarray, list[str]] | None = None,
) -> list[dict[str, Any]]:
    with inference_slot():
        return _recognize_bytes(img_bytes, persons, threshold, prebuilt_index)


def _initial_scale(min_side: int) -> float:
    if min_side < 160:
        return 8.0
    if min_side < 300:
        return 4.0
    if min_side < 600:
        return 2.0
    return 1.0


def recognize_target_crop(
    img_bytes: bytes,
    face_bbox: object,
    threshold: float,
    persons_index: tuple[np.ndarray, np.ndarray, list[str]] | tuple[None, None, None],
) -> tuple[list[dict[str, Any]], int, str | None]:
    """Return face scores, detector count and an optional rejection reason."""
    with inference_slot():
        if not isinstance(face_bbox, list) or len(face_bbox) != 4 or any(
            type(coordinate) is not int for coordinate in face_bbox
        ):
            return [], 0, "invalid_face_bbox"

        if not img_bytes:
            return [], 0, "no_face"
        img = cv2.imdecode(np.frombuffer(img_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            return [], 0, "no_face"

        h, w = img.shape[:2]
        x, y, width, height = face_bbox
        x2, y2 = x + width, y + height
        if x < 0 or y < 0 or width <= 0 or height <= 0 or x2 > w or y2 > h:
            return [], 0, "invalid_face_bbox"
        if persons_index[0] is None:
            return [], 0, "no_dataset"

        original_bbox = np.array([x, y, x2, y2], dtype=float)
        min_side = min(w, h)
        scale = _initial_scale(min_side)
        resize_factors = (scale, 2.0) if min_side < 600 and scale < 4.0 else (scale,)
        for factor in resize_factors:
            if factor != 1.0:
                img = cv2.resize(img, None, fx=factor, fy=factor, interpolation=cv2.INTER_CUBIC)
            detection_h, detection_w = img.shape[:2]
            sx, sy = detection_w / w, detection_h / h
            face, face_count = get_target_face_embedding(img, original_bbox * [sx, sy, sx, sy])
            if not face_count:
                continue
            if face is None:
                return [], face_count, "target_unresolved"
            faces = _match_faces([face], persons_index, threshold)
            return faces, face_count, None if faces[0]["matched"] else faces[0]["outcome"]

        return [], 0, "no_face"


def _recognize_bytes(
    img_bytes: bytes,
    persons: dict[str, list[np.ndarray]],
    threshold: float,
    prebuilt_index: tuple[np.ndarray, np.ndarray, list[str]] | None,
) -> list[dict[str, Any]]:
    arr = np.frombuffer(img_bytes, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        return []

    h, w = img.shape[:2]


    # 1) базовый upscale для маленьких кадров (поднимает шанс детекта).
    # При DIRECT_RECOGNITION детектора нет — апскейл бессмыслен (всё равно ресайзим к 112x112).
    min_side = min(w, h)
    scale = 1.0 if DIRECT_RECOGNITION else _initial_scale(min_side)
    if scale != 1.0:
        img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)

    res = recognize_bgr(img, persons, threshold=threshold, prebuilt_index=prebuilt_index)

    # 2) fallback retry: если не нашли лицо и исходник был маленький — пробуем ещё сильнее
    # (иногда 4x даёт детект там, где 2x не даёт). Не нужен при DIRECT_RECOGNITION.
    if not DIRECT_RECOGNITION and not res and min_side < 600 and scale < 4.0:
        img2 = cv2.resize(img, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)  # итого 4x от исходника
        res = recognize_bgr(img2, persons, threshold=threshold, prebuilt_index=prebuilt_index)

    if log.isEnabledFor(logging.DEBUG):
        log.debug("recognize_bytes: orig=%sx%s scale=%.1f res=%s", w, h, scale, len(res))

    return res



def recognize_b64(
    image_b64: str,
    persons: dict[str, list[np.ndarray]],
    threshold: float = DEFAULT_RECOGNITION_THRESHOLD,
    prebuilt_index: tuple[np.ndarray, np.ndarray, list[str]] | None = None,
) -> list[dict[str, Any]]:
    if image_b64 and image_b64.strip().lower().startswith("data:"):
        image_b64 = image_b64.split(",", 1)[1]  # убрать "data:image/...;base64,"
    img_bytes = base64.b64decode(image_b64, validate=False)
    return recognize_bytes(img_bytes, persons, threshold=threshold, prebuilt_index=prebuilt_index)

def embeddings_bytes(img_bytes: bytes, *, largest_only: bool = False) -> list[dict[str, Any]]:
    with inference_slot():
        return _embeddings_bytes(img_bytes, largest_only=largest_only)


def _embeddings_bytes(img_bytes: bytes, *, largest_only: bool) -> list[dict[str, Any]]:
    arr = np.frombuffer(img_bytes, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        return []

    h, w = img.shape[:2]
    if min(w, h) < 600:
        img = cv2.resize(img, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)

    faces = get_face_embeddings(img, largest_only=largest_only)
    if not faces and min(w, h) < 600:
        img2 = cv2.resize(img, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
        faces = get_face_embeddings(img2, largest_only=largest_only)

    return faces


def best_embedding_bytes(img_bytes: bytes) -> dict[str, Any] | None:
    faces = embeddings_bytes(img_bytes, largest_only=True)
    if not faces:
        return None

    def area(face: dict[str, Any]) -> float:
        x1, y1, x2, y2 = face["bbox"]
        return float(max(0, x2 - x1) * max(0, y2 - y1))

    return max(faces, key=area)
