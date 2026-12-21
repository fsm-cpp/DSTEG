import csv
import hashlib
import json
import os
import pickle
import random
import tempfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch


CACHE_SCHEMA = "dsteg_source_only_v1"


def _json_value(value):
    if isinstance(value, Path):
        return str(value.resolve())
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if isinstance(value, (list, tuple)):
        return [_json_value(item) for item in value]
    if isinstance(value, dict):
        return {
            str(key): _json_value(item)
            for key, item in sorted(value.items(), key=lambda pair: str(pair[0]))
        }
    return str(value)


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as file_obj:
        for chunk in iter(lambda: file_obj.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _code_fingerprint(repo_root, paths):
    repo_root = Path(repo_root).resolve()
    result = {}
    for item in sorted(set(str(path) for path in paths)):
        path = Path(item)
        if not path.is_absolute():
            path = repo_root / path
        path = path.resolve()
        relative = str(path.relative_to(repo_root)).replace("\\", "/")
        result[relative] = _sha256(path)
    return result


def _data_fingerprint(root_value, data_value):
    roots = [item.strip() for item in str(root_value).split(",") if item.strip()]
    names = [item.strip() for item in str(data_value).split(",") if item.strip()]
    if len(roots) == 1 and len(names) > 1:
        roots *= len(names)
    if len(roots) != len(names):
        raise ValueError(
            "Source cache cannot pair source_root_path and source_data_path: "
            f"roots={len(roots)} files={len(names)}"
        )
    result = []
    for root, name in zip(roots, names):
        path = (Path(root) / name).resolve()
        stat = path.stat()
        result.append(
            {
                "path": str(path),
                "bytes": int(stat.st_size),
                "mtime_ns": int(stat.st_mtime_ns),
                "sha256": _sha256(path) if path.is_file() else None,
            }
        )
    return result


def _relative_path(path, root):
    path = Path(path).resolve()
    root = Path(root).resolve()
    try:
        return str(path.relative_to(root)).replace("\\", "/")
    except ValueError:
        return str(path).replace("\\", "/")


def _flywheel_data_fingerprint(root_value, data_value):
    """Content fingerprint for FLYWHEEL source files without machine paths."""

    root = Path(root_value).resolve()
    names = [item.strip() for item in str(data_value).split(",") if item.strip()]
    result = []
    for name in names:
        path = Path(name)
        if not path.is_absolute():
            path = root / path
        path = path.resolve()
        stat = path.stat()
        result.append(
            {
                "path": _relative_path(path, root),
                "bytes": int(stat.st_size),
                "sha256": _sha256(path) if path.is_file() else None,
            }
        )
    return result


def _auxiliary_fingerprint(root_value, paths):
    root = Path(root_value).resolve()
    result = []
    for value in paths:
        if not str(value).strip():
            continue
        path = Path(value)
        if not path.is_absolute():
            path = root / path
        path = path.resolve()
        if not path.exists() or not path.is_file():
            raise FileNotFoundError(path)
        stat = path.stat()
        result.append(
            {
                "path": str(path),
                "bytes": int(stat.st_size),
                "mtime_ns": int(stat.st_mtime_ns),
                "sha256": _sha256(path),
            }
        )
    return result


def _flywheel_auxiliary_fingerprint(root_value, paths):
    """Portable auxiliary-file fingerprint used only by FLYWHEEL caches."""

    root = Path(root_value).resolve()
    result = []
    for value in paths:
        if not str(value).strip():
            continue
        path = Path(value)
        if not path.is_absolute():
            path = root / path
        path = path.resolve()
        if not path.exists() or not path.is_file():
            raise FileNotFoundError(path)
        stat = path.stat()
        result.append(
            {
                "path": _relative_path(path, root),
                "bytes": int(stat.st_size),
                "sha256": _sha256(path),
            }
        )
    return result


def _resolve_portable_model_path(value, repo_root):
    """Resolve a model reference without making the cache identity path-bound."""

    path = Path(str(value).strip())
    if not path.is_absolute():
        path = Path(repo_root) / path
    return path.resolve()


def _portable_model_reference(value, repo_root):
    """Return a repository-relative model reference when possible."""

    if value is None or not str(value).strip():
        return value
    path = _resolve_portable_model_path(value, repo_root)
    repo_root = Path(repo_root).resolve()
    try:
        return str(path.relative_to(repo_root)).replace("\\", "/")
    except ValueError:
        # A custom model outside the repository is identified by its content
        # below.  Keep only a descriptive, non-machine-specific label here.
        return f"external/{path.name}"


def _moment_model_artifacts(value, repo_root):
    """Fingerprint the model files that affect MOMENT source training."""

    path = _resolve_portable_model_path(value, repo_root)
    files = {}
    for name in ("config.json", "model.safetensors"):
        artifact = path / name
        if artifact.is_file():
            files[name] = {
                "bytes": int(artifact.stat().st_size),
                "sha256": _sha256(artifact),
            }
        else:
            files[name] = {
                "bytes": None,
                "sha256": None,
            }
    return {
        "reference": _portable_model_reference(value, repo_root),
        "files": files,
    }


def _flywheel_pretrained_model_fingerprint(values, repo_root):
    """Return portable MOMENT artifact identities for the source fields."""

    result = {}
    for name in ("moment_model_name", "moment_gate_model_name"):
        if name in values and str(values[name]).strip():
            result[name] = _moment_model_artifacts(values[name], repo_root)
    return result


def _portable_source_config_value(name, value, root, repo_root):
    if name == "source_root_path":
        return "."
    if name in {
        "source_data_path",
        "flywheel_label_path",
        "flywheel_release_manifest",
    }:
        parts = [item.strip() for item in str(value).split(",") if item.strip()]
        return ",".join(_relative_path(Path(root) / item, root) for item in parts)
    if name in {"moment_model_name", "moment_gate_model_name"}:
        return _portable_model_reference(value, repo_root)
    return _json_value(value)


def _normalized_sample_id(value):
    """Return the release's integer window id in a canonical text form."""
    text = str(value).strip()
    try:
        return str(int(text))
    except (TypeError, ValueError):
        return text


def _flywheel_source_label_summary(values):
    """Digest only labels used by the current source train/validation sets.

    ``window_labels.csv`` also contains target and target-test truth.  Hashing
    the whole file made a source-only cache depend on labels that the source
    component never consumes.  The canonical rows below are deliberately
    limited to the source domain and the two supervised source splits.
    """
    root = Path(values["source_root_path"]).resolve()
    raw_path = str(values.get("flywheel_label_path", "")).strip()
    if not raw_path:
        return None
    label_path = Path(raw_path)
    if not label_path.is_absolute():
        label_path = root / label_path
    label_path = label_path.resolve()
    if not label_path.is_file():
        raise FileNotFoundError(label_path)

    source_domain = str(values.get("flywheel_source_domain", "")).strip()
    period = str(values.get("flywheel_period", "")).strip()
    selected = []
    seen = set()
    with label_path.open("r", encoding="utf-8-sig", newline="") as file_obj:
        reader = csv.DictReader(file_obj)
        required = {"sample_id", "domain", "period", "split", "health_state"}
        missing = required.difference(reader.fieldnames or ())
        if missing:
            raise ValueError(
                f"Missing source label columns {sorted(missing)} in {label_path}"
            )
        for row in reader:
            if (
                str(row.get("domain", "")).strip() != source_domain
                or str(row.get("period", "")).strip() != period
                or str(row.get("split", "")).strip() not in {"train", "validation"}
            ):
                continue
            split = str(row.get("split", "")).strip()
            sample_id = _normalized_sample_id(row.get("sample_id", ""))
            key = (split, sample_id)
            if key in seen:
                raise ValueError(
                    f"Duplicate source label key {key!r} in {label_path}"
                )
            seen.add(key)
            selected.append(
                {
                    "sample_id": sample_id,
                    "split": split,
                    "health_state": str(row.get("health_state", "")).strip(),
                }
            )

    selected.sort(key=lambda row: (row["split"], row["sample_id"]))
    encoded_rows = json.dumps(
        selected,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    counts = Counter(row["health_state"] for row in selected)
    return {
        "domain": source_domain,
        "period": period,
        "splits": ["train", "validation"],
        "row_count": len(selected),
        "class_counts": dict(sorted(counts.items())),
        "sha256": hashlib.sha256(encoded_rows).hexdigest(),
    }


def _portable_bearing_data_fingerprint(root_value, data_value):
    """Portable content fingerprint for bearing source files (no host path/mtime)."""
    roots = [item.strip() for item in str(root_value).split(",") if item.strip()]
    names = [item.strip() for item in str(data_value).split(",") if item.strip()]
    if len(roots) == 1 and len(names) > 1:
        roots *= len(names)
    if len(roots) != len(names):
        raise ValueError(
            "Source cache cannot pair source_root_path and source_data_path: "
            f"roots={len(roots)} files={len(names)}"
        )
    result = []
    for root, name in zip(roots, names):
        path = (Path(root) / name).resolve()
        stat = path.stat()
        result.append(
            {
                "name": Path(name).name,
                "bytes": int(stat.st_size),
                "sha256": _sha256(path) if path.is_file() else None,
            }
        )
    return result


def source_identity(
    *,
    family,
    args,
    source_fields,
    repo_root,
    code_paths,
):
    values = vars(args) if hasattr(args, "__dict__") else dict(args)
    missing = [name for name in source_fields if name not in values]
    if missing:
        raise ValueError(f"Missing source cache fields: {missing}")
    is_flywheel = str(values.get("model_comment", "")).upper() == "FLYWHEEL"
    is_portable = bool(
        int(values.get("portable_source_cache", 0) or 0)
        or os.getenv("DSTEG_PORTABLE_SOURCE_CACHE", "0").strip() == "1"
    )
    source_root = values.get("source_root_path")
    source_config = {
        name: (
            _portable_source_config_value(
                name,
                values[name],
                source_root,
                repo_root,
            )
            if (is_flywheel or is_portable)
            else _json_value(values[name])
        )
        for name in sorted(source_fields)
    }
    if is_flywheel:
        source_files = _flywheel_data_fingerprint(
            values["source_root_path"],
            values["source_data_path"],
        )
    elif is_portable:
        source_files = _portable_bearing_data_fingerprint(
            values["source_root_path"],
            values["source_data_path"],
        )
    else:
        source_files = _data_fingerprint(
            values["source_root_path"],
            values["source_data_path"],
        )
    identity = {
        "schema": CACHE_SCHEMA,
        "family": str(family),
        "portable": bool(is_flywheel or is_portable),
        "source_config": source_config,
        "source_files": source_files,
        "code": _code_fingerprint(repo_root, code_paths),
    }
    if is_flywheel:
        identity["source_auxiliary_files"] = _flywheel_auxiliary_fingerprint(
            values["source_root_path"],
            [
                values.get("flywheel_release_manifest", ""),
            ],
        )
        identity["source_label_summary"] = _flywheel_source_label_summary(values)
    if is_flywheel or is_portable:
        identity["pretrained_model_files"] = _flywheel_pretrained_model_fingerprint(
            values,
            repo_root,
        )
    encoded = json.dumps(
        identity,
        sort_keys=True,
        ensure_ascii=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return identity, hashlib.sha256(encoded).hexdigest()


def cpu_state_dict(module):
    return {
        key: value.detach().cpu().clone()
        for key, value in module.state_dict().items()
    }


def capture_rng_state():
    state = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
        "torch_cuda": None,
    }
    if torch.cuda.is_available():
        state["torch_cuda"] = [item.cpu() for item in torch.cuda.get_rng_state_all()]
    return state


def restore_rng_state(state):
    if not state:
        return
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch_cpu"])
    if torch.cuda.is_available() and state.get("torch_cuda") is not None:
        torch.cuda.set_rng_state_all(state["torch_cuda"])


def serialize_provider(provider):
    return pickle.dumps(provider, protocol=pickle.HIGHEST_PROTOCOL)


def deserialize_provider(payload):
    return pickle.loads(payload)


class SourceComponentCache:
    def __init__(self, cache_dir, family, identity, digest):
        self.cache_dir = Path(cache_dir).resolve()
        self.family = str(family)
        self.identity = identity
        self.digest = str(digest)
        self.path = self.cache_dir / self.family / self.digest / "source_cache.pt"

    @classmethod
    def from_args(
        cls,
        *,
        cache_dir,
        family,
        args,
        source_fields,
        repo_root,
        code_paths,
    ):
        if not str(cache_dir).strip():
            return None
        identity, digest = source_identity(
            family=family,
            args=args,
            source_fields=source_fields,
            repo_root=repo_root,
            code_paths=code_paths,
        )
        return cls(cache_dir, family, identity, digest)

    def load(self):
        if not self.path.is_file():
            return None
        try:
            payload = torch.load(
                self.path,
                map_location="cpu",
                weights_only=False,
            )
        except TypeError:
            payload = torch.load(self.path, map_location="cpu")
        if not isinstance(payload, dict):
            raise RuntimeError(f"Invalid source cache payload: {self.path}")
        if payload.get("schema") != CACHE_SCHEMA:
            raise RuntimeError(f"Unsupported source cache schema: {self.path}")
        if payload.get("digest") != self.digest:
            raise RuntimeError(f"Source cache digest mismatch: {self.path}")
        if payload.get("identity") != self.identity:
            raise RuntimeError(f"Source cache identity mismatch: {self.path}")
        return payload

    def save(self, content):
        payload = {
            "schema": CACHE_SCHEMA,
            "digest": self.digest,
            "identity": self.identity,
            "created_utc": datetime.now(timezone.utc).isoformat(),
            **dict(content),
        }
        self.path.parent.mkdir(parents=True, exist_ok=True)
        handle, temporary_name = tempfile.mkstemp(
            prefix="source_cache_",
            suffix=".tmp",
            dir=self.path.parent,
        )
        os.close(handle)
        temporary = Path(temporary_name)
        try:
            torch.save(payload, temporary)
            os.replace(temporary, self.path)
        finally:
            temporary.unlink(missing_ok=True)
        return payload

    def update(self, payload, updates):
        reserved = {"schema", "digest", "identity", "created_utc"}
        content = {
            key: value
            for key, value in dict(payload).items()
            if key not in reserved
        }
        content.update(dict(updates))
        return self.save(content)

    def describe(self, hit):
        return {
            "enabled": True,
            "status": "hit" if hit else "miss",
            "family": self.family,
            "digest": self.digest,
            "path": str(self.path),
        }


def disabled_cache_description():
    return {
        "enabled": False,
        "status": "disabled",
        "family": None,
        "digest": None,
        "path": None,
    }
