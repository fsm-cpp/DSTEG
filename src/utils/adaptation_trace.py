"""Method-agnostic, label-free target adaptation traces.

The trace is written during/after target adaptation and is intentionally
smaller and more general than the optional DynamicNoteEvidenceMemory graph.
It is the only runtime artifact used by the offline target-feedback audit.
Ground-truth labels must never be written here.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Iterable, Mapping


TRACE_FIELDS = (
    "sample_id",
    "step",
    "method",
    "source_state",
    "q_base_top",
    "prediction_top",
    "pre_update_top",
    "post_update_top",
    "eta",
    "reliability",
    "sufficiency",
    "updated",
)
FORBIDDEN_LABEL_KEYS = {
    "true_label",
    "source_true_label",
    "health_state",
    "manifestation_state",
    "episode_id",
    "balanced_test_flag",
}


def _finite_or_none(value):
    if value is None:
        return None
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    return parsed if math.isfinite(parsed) else None


def _int_or_none(value):
    if value is None or value == "":
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _contains_forbidden_key(value):
    if isinstance(value, Mapping):
        if FORBIDDEN_LABEL_KEYS.intersection(str(key) for key in value):
            return True
        return any(_contains_forbidden_key(item) for item in value.values())
    if isinstance(value, (list, tuple)):
        return any(_contains_forbidden_key(item) for item in value)
    return False


OPTIONAL_TRACE_FLOAT_FIELDS = (
    "instant_support",
    "anchor",
    "source_prob_top",
    "effective_lr",
    "param_delta_norm",
    "raw_eta",
    "effective_anchor",
)
OPTIONAL_TRACE_INT_FIELDS = (
    "best_expert",
)


def normalize_trace_record(record: Mapping) -> dict:
    """Return the canonical record and reject accidental label leakage."""
    if _contains_forbidden_key(record):
        raise ValueError("adaptation trace cannot contain ground-truth label fields")
    normalized = {
        "sample_id": str(record.get("sample_id", "")),
        "step": int(record.get("step", 0)),
        "method": str(record.get("method", "")),
        "source_state": _int_or_none(record.get("source_state")),
        "q_base_top": _int_or_none(record.get("q_base_top")),
        "prediction_top": _int_or_none(record.get("prediction_top")),
        "pre_update_top": _int_or_none(record.get("pre_update_top")),
        "post_update_top": _int_or_none(record.get("post_update_top")),
        "eta": _finite_or_none(record.get("eta")),
        "reliability": _finite_or_none(record.get("reliability")),
        "sufficiency": _finite_or_none(record.get("sufficiency")),
        "updated": bool(record.get("updated", False)),
    }
    for key in OPTIONAL_TRACE_FLOAT_FIELDS:
        if key in record and record.get(key) is not None:
            normalized[key] = _finite_or_none(record.get(key))
    for key in OPTIONAL_TRACE_INT_FIELDS:
        if key in record and record.get(key) is not None:
            normalized[key] = _int_or_none(record.get(key))
    if "positive_admission" in record:
        normalized["positive_admission"] = bool(record["positive_admission"])
    if "positive_ratio" in record:
        normalized["positive_ratio"] = [_finite_or_none(value) for value in record["positive_ratio"]]
    return normalized


class AdaptationTraceWriter:
    """Streaming JSONL writer for target adaptation events."""

    def __init__(self, path, method):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.method = str(method)
        self._step = 0
        self._file = self.path.open("w", encoding="utf-8", newline="\n")

    @property
    def count(self):
        return self._step

    def record(self, **values):
        self._step += 1
        payload = {"method": self.method, "step": self._step, **values}
        payload = normalize_trace_record(payload)
        self._file.write(json.dumps(payload, ensure_ascii=False, separators=(",", ":")))
        self._file.write("\n")
        self._file.flush()

    def close(self):
        if self._file is not None:
            self._file.close()
            self._file = None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()
        return False


def read_trace(path) -> list[dict]:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)
    rows = []
    with path.open("r", encoding="utf-8") as file_obj:
        for line_number, line in enumerate(file_obj, 1):
            if not line.strip():
                continue
            try:
                payload = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid adaptation trace JSON at line {line_number}") from exc
            rows.append(normalize_trace_record(payload))
    return rows


def write_trace(path, rows: Iterable[Mapping]):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as file_obj:
        for row in rows:
            payload = normalize_trace_record(row)
            file_obj.write(json.dumps(payload, ensure_ascii=False, separators=(",", ":")))
            file_obj.write("\n")

