"""Portable cache for FLYWHEEL frozen, non-feedback inference tensors.

The cache intentionally stores only static evidence inputs.  It never stores
dynamic gate probabilities, graph notes, reliability, q_base, optimizer state,
or complete waveforms.  A manifest is kept beside the tensor payload so a
copied cache can be rejected before it is used with a different protocol.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
import time
from pathlib import Path

import torch


CACHE_FORMAT_VERSION = "flywheel-frozen-static-v1"
DEFAULT_STALE_LOCK_SECONDS = 3600.0
CACHE_COMPLETE_STATUSES = frozenset(
    {"created", "hit", "hit_after_race", "created_or_hit"}
)


def canonical_json(values):
    return json.dumps(values, ensure_ascii=True, sort_keys=True, separators=(",", ":"))


def sha256_text(value):
    return hashlib.sha256(str(value).encode("utf-8")).hexdigest()


def ordered_ids_sha256(values):
    payload = "\n".join(str(int(value)) for value in values) + "\n"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _json_safe(value):
    if isinstance(value, Path):
        return str(value).replace("\\", "/")
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in sorted(value.items())}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def build_cache_key(metadata):
    """Return a stable cache key from a fully specified identity document."""

    return sha256_text(canonical_json(_json_safe(metadata)))


def _tensor_manifest(payload):
    result = {}
    for name, value in sorted(payload.items()):
        if not torch.is_tensor(value):
            raise TypeError(f"Frozen inference payload {name!r} must be a tensor")
        cpu_value = value.detach().cpu().contiguous()
        result[name] = {
            "shape": [int(item) for item in cpu_value.shape],
            "dtype": str(cpu_value.dtype),
            "bytes": int(cpu_value.numel() * cpu_value.element_size()),
        }
    return result


def _sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as file_obj:
        for chunk in iter(lambda: file_obj.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _directory_bytes(root):
    root = Path(root)
    if not root.is_dir():
        return 0
    total = 0
    for path in root.rglob("*"):
        if path.is_file() and not path.name.endswith(".lock"):
            try:
                total += int(path.stat().st_size)
            except OSError:
                pass
    return total


def validate_cache_directory(directory):
    """Validate a copied cache entry without requiring its original root."""

    directory = Path(directory).resolve()
    manifest_path = directory / "manifest.json"
    payload_path = directory / "payload.pt"
    if not manifest_path.is_file() or not payload_path.is_file():
        raise RuntimeError(f"Frozen inference cache entry is incomplete: {directory}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("format") != CACHE_FORMAT_VERSION:
        raise RuntimeError(f"Unsupported frozen inference cache: {directory}")
    if manifest.get("key") != directory.name:
        raise RuntimeError(f"Frozen inference cache key mismatch: {directory}")
    expected = str(manifest.get("payload_sha256") or "").lower()
    actual = _sha256_file(payload_path)
    if not expected or expected != actual:
        raise RuntimeError(f"Frozen inference cache payload content hash mismatch: {directory}")
    try:
        payload = torch.load(payload_path, map_location="cpu", weights_only=False)
    except TypeError:
        payload = torch.load(payload_path, map_location="cpu")
    if not isinstance(payload, dict) or _tensor_manifest(payload) != manifest.get("tensors"):
        raise RuntimeError(f"Frozen inference cache tensor manifest mismatch: {directory}")
    if "sample_ids" not in payload:
        raise RuntimeError(f"Frozen inference cache payload has no sample IDs: {directory}")
    ids = [int(value) for value in payload["sample_ids"].reshape(-1).tolist()]
    if ids != [int(value) for value in manifest.get("sample_ids", [])]:
        raise RuntimeError(f"Frozen inference cache ordered IDs mismatch: {directory}")
    return {
        "valid": True,
        "format": manifest.get("format"),
        "path": str(directory),
        "sample_count": len(ids),
        "manifest_payload_sha256": expected,
        "payload_sha256": actual,
        "payload_bytes": int(payload_path.stat().st_size),
    }


def _cache_entries(info):
    """Return cache entries from both the current and legacy JSON shapes."""

    raw = dict(info or {})
    entries = raw.get("entries")
    if isinstance(entries, dict):
        return {
            str(role): dict(entry)
            for role, entry in entries.items()
            if isinstance(entry, dict)
        }
    # Baseline results written before the shared contract used source/target
    # directly below ``frozen_inference``.  Accept that shape only as a
    # compatibility reader; all new writers use ``entries``.
    legacy_entries = {
        role: dict(raw[role])
        for role in ("source", "target")
        if isinstance(raw.get(role), dict)
    }
    if legacy_entries:
        return legacy_entries
    if isinstance(raw.get("path"), str) and raw.get("path"):
        return {"default": raw}
    return {}


def attach_runtime_cache_mode(frozen_info, runtime):
    """Fill a missing cache mode from persisted runtime metadata.

    Older result files did not persist ``frozen_inference.mode``.  The
    execution profile is the only compatible source for that field; status,
    path, namespace, and directory names are deliberately not interpreted as
    a mode because they cannot distinguish ``shared`` from a local cache.
    """

    result = dict(frozen_info or {})
    execution = (runtime or {}).get("execution") or {}
    runtime_mode = execution.get("frozen_inference_cache")
    current_mode = result.get("mode")
    if runtime_mode and not str(current_mode or "").strip():
        result["mode"] = str(runtime_mode).lower()
    return result


def _entry_looks_active(entry):
    entry = dict(entry or {})
    return bool(
        str(entry.get("path", "") or "").strip()
        or str(entry.get("status", "") or "") in CACHE_COMPLETE_STATUSES
        or bool(entry.get("enabled"))
    )


def normalize_frozen_inference_info(info, runtime=None):
    """Normalize the persisted frozen-cache metadata contract.

    A DSTEG run has one ``default`` entry, while adaptation baselines have
    separate ``source`` and ``target`` entries.  Keeping the normalization in
    one place prevents the audit and packaging paths from interpreting those
    two valid layouts differently.
    """

    raw = attach_runtime_cache_mode(info, runtime)
    raw_mode = raw.get("mode")
    mode = str(raw_mode).lower() if str(raw_mode or "").strip() else None
    entries = _cache_entries(raw)
    has_active_entries = any(_entry_looks_active(entry) for entry in entries.values())
    if mode is None:
        # A completely disabled legacy result can safely be treated as off.
        # An active cache without a mode is intentionally incomplete: callers
        # must not infer the execution mode from a path or a hit status.
        enabled = bool(raw.get("enabled")) or has_active_entries
        mode = None if enabled else "off"
    else:
        enabled = bool(raw.get("enabled", mode != "off"))
    # Older baseline metrics wrote ``enabled=false``/``status=disabled`` at
    # the top level even though their nested source/target entries were
    # created.  Once the runtime says the mode is enabled and entries exist,
    # the entries are the authoritative contract.
    if mode not in {None, "off"} and entries:
        enabled = True
    status = str(raw.get("status", "") or "")
    if mode is None:
        status = "incomplete"
    elif mode == "off" and not has_active_entries:
        status = "disabled"
    elif mode == "off" and has_active_entries:
        status = "incomplete"
    elif entries:
        entry_statuses = [
            str(entry.get("status", "") or "")
            for entry in entries.values()
        ]
        if entry_statuses and all(
            item in CACHE_COMPLETE_STATUSES for item in entry_statuses
        ):
            status = (
                entry_statuses[0]
                if len(entry_statuses) == 1
                else "created_or_hit"
            )
        elif mode != "off":
            status = "incomplete"
        else:
            status = "incomplete" if has_active_entries else "disabled"
    result = dict(raw)
    result.update(
        {
            "enabled": enabled,
            "mode": mode,
            "status": status,
            "entries": entries,
        }
    )
    return result


def validate_frozen_inference_info(info, expected_roles=None, runtime=None):
    """Validate all persisted cache entries required by a run.

    ``expected_roles`` should be ``("source", "target")`` for an adaptation
    baseline and ``("default",)`` for DSTEG.  With no explicit roles the
    entries present in the result are validated, which is useful for audit
    tools reading older result files.
    """

    normalized = normalize_frozen_inference_info(info, runtime=runtime)
    mode = normalized["mode"]
    entries = normalized["entries"]
    roles = tuple(expected_roles) if expected_roles is not None else tuple(entries)
    if mode is None:
        normalized["complete"] = False
        normalized["error"] = "active cache mode is missing"
        return normalized
    if mode == "off":
        active_entries = any(_entry_looks_active(entry) for entry in entries.values())
        normalized["complete"] = not active_entries
        if active_entries:
            normalized["error"] = "active cache is present while runtime mode is off"
        return normalized

    details = {}
    complete = bool(normalized.get("enabled", False)) and bool(roles)
    for role in roles:
        entry = entries.get(str(role))
        detail = dict(entry or {})
        entry_complete = str(detail.get("status", "")) in CACHE_COMPLETE_STATUSES
        cache_path = str(detail.get("path", "") or "")
        if entry_complete and cache_path:
            try:
                detail["validation"] = validate_cache_directory(cache_path)
            except (OSError, RuntimeError, ValueError, TypeError) as exc:
                entry_complete = False
                detail["error"] = str(exc)
        elif not cache_path:
            entry_complete = False
            detail["error"] = "enabled cache entry has no path"
        detail["complete"] = bool(entry_complete)
        details[str(role)] = detail
        complete &= entry_complete
    normalized["entries"] = details
    normalized["complete"] = bool(complete)
    return normalized


class FrozenInferenceCache:
    """Atomic manifest + tensor payload cache with a soft size budget."""

    def __init__(
        self,
        root,
        namespace,
        key,
        *,
        budget_gib=4.0,
        stale_lock_seconds=DEFAULT_STALE_LOCK_SECONDS,
    ):
        self.root = Path(root).resolve()
        self.namespace = str(namespace)
        self.key = str(key)
        self.directory = self.root / self.namespace / self.key
        self.manifest_path = self.directory / "manifest.json"
        self.payload_path = self.directory / "payload.pt"
        self.lock_path = self.root / self.namespace / f"{self.key}.lock"
        self.budget_lock_path = self.root / ".flywheel_budget.lock"
        self.budget_bytes = max(1, int(float(budget_gib) * (1024**3)))
        self.stale_lock_seconds = max(1.0, float(stale_lock_seconds))

    def describe(self, status, *, seconds=0.0, bytes_written=None):
        return {
            "enabled": True,
            "format": CACHE_FORMAT_VERSION,
            "namespace": self.namespace,
            "key": self.key,
            "path": str(self.directory),
            "status": str(status),
            "seconds": float(seconds),
            "bytes": None if bytes_written is None else int(bytes_written),
            "budget_bytes": int(self.budget_bytes),
            "root_bytes": int(_directory_bytes(self.root)),
        }

    def _validate_manifest(self, manifest, expected_metadata=None):
        if not isinstance(manifest, dict):
            raise RuntimeError(f"Invalid frozen inference manifest: {self.manifest_path}")
        if manifest.get("format") != CACHE_FORMAT_VERSION:
            raise RuntimeError(f"Unsupported frozen inference cache: {self.manifest_path}")
        if manifest.get("key") != self.key:
            raise RuntimeError(f"Frozen inference cache key mismatch: {self.directory}")
        if expected_metadata is not None and manifest.get("metadata") != _json_safe(expected_metadata):
            raise RuntimeError(f"Frozen inference cache metadata mismatch: {self.directory}")
        ids = manifest.get("sample_ids")
        if not isinstance(ids, list) or len(ids) != len(set(ids)):
            raise RuntimeError(f"Frozen inference cache sample IDs are invalid: {self.directory}")
        if manifest.get("sample_ids_ordered_sha256") != ordered_ids_sha256(ids):
            raise RuntimeError(f"Frozen inference cache sample ID hash mismatch: {self.directory}")

    def load(self, expected_metadata=None):
        if not self.manifest_path.is_file() or not self.payload_path.is_file():
            return None
        manifest = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        self._validate_manifest(manifest, expected_metadata=expected_metadata)
        expected_payload_sha = str(manifest.get("payload_sha256") or "").strip().lower()
        if not expected_payload_sha:
            raise RuntimeError(
                f"Frozen inference cache payload hash is missing: {self.directory}"
            )
        actual_payload_sha = _sha256_file(self.payload_path)
        if actual_payload_sha != expected_payload_sha:
            raise RuntimeError(
                f"Frozen inference cache payload content hash mismatch: {self.directory}"
            )
        try:
            payload = torch.load(self.payload_path, map_location="cpu", weights_only=False)
        except TypeError:
            payload = torch.load(self.payload_path, map_location="cpu")
        if not isinstance(payload, dict):
            raise RuntimeError(f"Invalid frozen inference payload: {self.payload_path}")
        actual = _tensor_manifest(payload)
        if actual != manifest.get("tensors"):
            raise RuntimeError(f"Frozen inference tensor manifest mismatch: {self.directory}")
        ids = payload.get("sample_ids")
        if ids is None:
            raise RuntimeError("Frozen inference payload must contain sample_ids")
        actual_ids = [int(value) for value in ids.reshape(-1).tolist()]
        if actual_ids != [int(value) for value in manifest["sample_ids"]]:
            raise RuntimeError(f"Frozen inference ordered IDs mismatch: {self.directory}")
        return payload, manifest

    def _acquire_lock_file(self, lock_path, timeout_seconds=30.0):
        lock_path = Path(lock_path)
        lock_path.parent.mkdir(parents=True, exist_ok=True)
        deadline = time.monotonic() + float(timeout_seconds)
        while True:
            try:
                handle = lock_path.open("x", encoding="utf-8")
                handle.write(str(os.getpid()))
                handle.close()
                return
            except FileExistsError:
                try:
                    lock_age = time.time() - lock_path.stat().st_mtime
                except OSError:
                    lock_age = 0.0
                if lock_age > self.stale_lock_seconds:
                    # ``lock_path`` is always an exact path owned by this
                    # cache object; never resolve a glob or a parent folder.
                    lock_path.unlink(missing_ok=True)
                    continue
                if time.monotonic() >= deadline:
                    raise TimeoutError(f"Timed out waiting for frozen cache lock: {lock_path}")
                time.sleep(0.1)

    def _acquire_lock(self, timeout_seconds=30.0):
        self._acquire_lock_file(self.lock_path, timeout_seconds=timeout_seconds)

    def _acquire_budget_lock(self, timeout_seconds=30.0):
        self._acquire_lock_file(self.budget_lock_path, timeout_seconds=timeout_seconds)

    def _release_lock_file(self, lock_path):
        Path(lock_path).unlink(missing_ok=True)

    def _release_lock(self):
        self._release_lock_file(self.lock_path)

    def _release_budget_lock(self):
        self._release_lock_file(self.budget_lock_path)

    def save(self, payload, metadata, sample_ids):
        started = time.perf_counter()
        payload = {
            str(name): value.detach().cpu().contiguous()
            for name, value in dict(payload).items()
        }
        if "sample_ids" not in payload:
            payload["sample_ids"] = torch.as_tensor(sample_ids, dtype=torch.int64)
        ids = [int(value) for value in payload["sample_ids"].reshape(-1).tolist()]
        if ids != [int(value) for value in sample_ids]:
            raise ValueError("Frozen cache sample_ids payload/order does not match manifest input")
        tensors = _tensor_manifest(payload)
        total_bytes = sum(int(item["bytes"]) for item in tensors.values())
        if total_bytes > self.budget_bytes:
            return None, self.describe(
                "bypassed_budget",
                seconds=time.perf_counter() - started,
                bytes_written=total_bytes,
            )
        manifest = {
            "format": CACHE_FORMAT_VERSION,
            "key": self.key,
            "metadata": _json_safe(metadata),
            "sample_ids": ids,
            "sample_ids_ordered_sha256": ordered_ids_sha256(ids),
            "tensors": tensors,
        }
        self._acquire_lock()
        temporary = None
        try:
            try:
                existing = self.load(expected_metadata=metadata)
            except (OSError, RuntimeError, ValueError, TypeError):
                # A corrupt or legacy entry is replaced atomically under the
                # same key-scoped lock. Direct ``load`` callers still get a
                # hard failure, while a normal run can recover safely.
                if self.directory.is_dir():
                    shutil.rmtree(self.directory)
                existing = None
            if existing is not None:
                return existing[0], self.describe(
                    "hit_after_race",
                    seconds=time.perf_counter() - started,
                    bytes_written=total_bytes,
                )
            self.root.mkdir(parents=True, exist_ok=True)
            self.directory.parent.mkdir(parents=True, exist_ok=True)
            temporary = Path(tempfile.mkdtemp(prefix=f".{self.key}.", dir=self.directory.parent))
            torch.save(payload, temporary / "payload.pt")
            manifest["payload_sha256"] = _sha256_file(temporary / "payload.pt")
            manifest["payload_bytes"] = int((temporary / "payload.pt").stat().st_size)
            manifest_path = temporary / "manifest.json"
            manifest_path.write_text(
                canonical_json(manifest) + "\n", encoding="utf-8"
            )
            # The budget is shared by all namespaces.  Hold a root-scoped
            # lock while checking and committing so concurrent source/target
            # writers cannot each observe the same free space and exceed the
            # declared total budget together.
            self._acquire_budget_lock()
            try:
                root_bytes = _directory_bytes(self.root)
                temporary_bytes = _directory_bytes(temporary)
                existing_bytes = (
                    _directory_bytes(self.directory)
                    if self.directory.is_dir()
                    else 0
                )
                candidate_bytes = int(
                    (temporary / "payload.pt").stat().st_size
                    + manifest_path.stat().st_size
                )
                if (
                    root_bytes
                    - temporary_bytes
                    - existing_bytes
                    + candidate_bytes
                    > self.budget_bytes
                ):
                    return None, self.describe(
                        "bypassed_directory_budget",
                        seconds=time.perf_counter() - started,
                        bytes_written=total_bytes,
                    )
                os.replace(temporary, self.directory)
                temporary = None
            finally:
                self._release_budget_lock()
        finally:
            if temporary is not None and temporary.exists():
                shutil.rmtree(temporary)
            self._release_lock()
        return payload, self.describe(
            "created",
            seconds=time.perf_counter() - started,
            bytes_written=total_bytes,
        )
