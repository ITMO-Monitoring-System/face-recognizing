from __future__ import annotations

import json
from collections import OrderedDict
from dataclasses import asdict, dataclass
from threading import Lock


@dataclass(frozen=True)
class CropIdentity:
    run_id: str
    stream_id: str
    track_id: int
    frame_sequence: int
    request_id: str

    @classmethod
    def from_message(cls, run_id, request_id, body, content_type, headers):
        if not run_id or not request_id:
            return None
        try:
            metadata = (headers or {}) if content_type == "image/jpeg" else json.loads(body)
            stream_id = metadata["stream_id"]
            track_id = metadata["track_id"]
            frame_sequence = metadata["frame_sequence"]
            if (metadata.get("run_id") != run_id or not isinstance(stream_id, str)
                    or not stream_id or type(track_id) is not int or type(frame_sequence) is not int):
                return None
            return cls(run_id, stream_id, track_id, frame_sequence, request_id)
        except (KeyError, TypeError, ValueError):
            return None


class FeedbackBuffer:
    def __init__(self, limit: int = 2048):
        self._limit = limit
        self._results: OrderedDict[str, dict] = OrderedDict()
        self._lock = Lock()
        self._closed = False

    def remember(self, crop: CropIdentity | None, outcome: str) -> None:
        if crop is None:
            return
        with self._lock:
            if self._closed:
                return
            previous = self._results.get(crop.request_id)
            if previous is not None and (previous["outcome"] == "match" or outcome != "match"):
                return
            self._results[crop.request_id] = {**asdict(crop), "outcome": outcome}
            self._results.move_to_end(crop.request_id)
            if len(self._results) > self._limit:
                self._results.popitem(last=False)

    def find(self, request_ids: list[str]) -> list[dict]:
        with self._lock:
            return [self._results[request_id] for request_id in dict.fromkeys(request_ids)
                    if request_id in self._results]

    def close(self) -> None:
        with self._lock:
            self._closed = True
            self._results.clear()
