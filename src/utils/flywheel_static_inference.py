"""Build and replay FLYWHEEL's frozen static target evidence.

This module is deliberately independent of the dynamic evidence graph.  It
stores the frozen Gate feature-norm output, source probabilities, per-expert
raw reconstruction errors, and the raw condition/residual feature vectors.
The caller still recomputes the Gate head, reliability, q_base, predictions,
and optimizer updates in the original sample order.
"""

from __future__ import annotations

import hashlib
import pickle
import platform
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from utils.dsteg_event import relative_gap
from utils.evidence_feature_encoder import encode_condition, encode_residual
from utils.frozen_inference_cache import (
    CACHE_FORMAT_VERSION,
    FrozenInferenceCache,
    build_cache_key,
    ordered_ids_sha256,
)
from utils.reconstruction_objective import (
    best_expert_residual,
    per_expert_reconstruction_error,
)
from utils.source_component_cache import capture_rng_state, restore_rng_state


STATIC_INFERENCE_VERSION = "flywheel-static-inference-v1"


def _attach_cache_mode(info, mode):
    """Attach the caller's execution mode to a cache result.

    ``FrozenInferenceCache.describe`` intentionally does not know whether a
    caller selected ``shared`` or a run-local cache.  That is runtime
    metadata, so the two public producers add it at the boundary where the
    mode is available.
    """

    result = dict(info or {})
    result["mode"] = str(mode).lower()
    return result


def _sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as file_obj:
        for chunk in iter(lambda: file_obj.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _tensor_digest(state):
    digest = hashlib.sha256()
    for key, value in sorted(state.items(), key=lambda item: str(item[0])):
        if torch.is_tensor(value):
            item = value.detach().cpu().contiguous()
            digest.update(str(key).encode("utf-8"))
            digest.update(str(item.dtype).encode("ascii"))
            digest.update(repr(tuple(item.shape)).encode("ascii"))
            digest.update(item.numpy().tobytes())
        else:
            digest.update(repr((key, value)).encode("utf-8"))
    return digest.hexdigest()


def _provider_digest(provider):
    state = provider.state_dict()
    return hashlib.sha256(pickle.dumps(state, protocol=pickle.HIGHEST_PROTOCOL)).hexdigest()


def _target_npz_path(args):
    return (
        Path(args.root_path).resolve()
        / "processed"
        / str(args.flywheel_period)
        / str(args.flywheel_target_domain)
        / "train.npz"
    )


def build_static_cache_metadata(generator, provider, dataset, args, device):
    """Build the complete identity used by the static cache."""

    sample_ids = [int(value) for value in np.asarray(dataset.sample_ids).tolist()]
    npz_path = _target_npz_path(args)
    if not npz_path.is_file():
        raise FileNotFoundError(npz_path)
    device = torch.device(device)
    device_name = (
        torch.cuda.get_device_name(device)
        if device.type == "cuda" and torch.cuda.is_available()
        else platform.processor() or "cpu"
    )
    return {
        "format": CACHE_FORMAT_VERSION,
        "static_inference_version": STATIC_INFERENCE_VERSION,
        "dataset": "FLYWHEEL",
        "source_domain": str(getattr(args, "flywheel_source_domain", "")),
        "target_domain": str(getattr(args, "flywheel_target_domain", "")),
        "period": str(getattr(args, "flywheel_period", "P1")),
        "split": "target_train",
        "sample_count": len(sample_ids),
        "sample_ids_ordered_sha256": ordered_ids_sha256(sample_ids),
        "window_shape": [576, 12],
        "input_dtype": "float32",
        "expert_channel_mode": str(getattr(args, "flywheel_expert_channels", "physical4")),
        "reconstruction_objective_version": str(
            getattr(args, "reconstruction_objective_version", "")
        ),
        "source_provider": str(getattr(provider, "provider_name", type(provider).__name__)),
        "source_descriptor_profile": str(
            getattr(provider, "descriptor_profile", "unknown")
        ),
        "generator_state_sha256": _tensor_digest(generator.state_dict()),
        "provider_state_sha256": _provider_digest(provider),
        "input_npz": {
            "path": str(
                npz_path.relative_to(Path(args.root_path).resolve())
            ).replace("\\", "/"),
            "bytes": int(npz_path.stat().st_size),
            "sha256": _sha256_file(npz_path),
        },
        "execution": {
            "dtype": "float32",
            "batch_size": int(getattr(args, "flywheel_frozen_inference_batch_size", 12) or 12),
            "device_type": device.type,
            "device_name": device_name,
            "torch_version": torch.__version__,
        },
    }


class FrozenStaticEvidence:
    """CPU-resident ordered static evidence with batch replay helpers."""

    REQUIRED = (
        "sample_ids",
        "gate_features",
        "source_probs",
        "scores",
        "condition_features",
        "residual_features",
    )

    def __init__(self, payload, manifest=None, cache_info=None):
        missing = [name for name in self.REQUIRED if name not in payload]
        if missing:
            raise ValueError(f"Frozen static evidence is missing {missing}")
        self.payload = {
            name: value.detach().cpu().contiguous()
            for name, value in payload.items()
        }
        self.sample_ids = [int(value) for value in self.payload["sample_ids"].tolist()]
        if len(self.sample_ids) != len(set(self.sample_ids)):
            raise ValueError("Frozen static evidence sample IDs must be unique")
        for name in self.REQUIRED:
            if int(self.payload[name].shape[0]) != len(self.sample_ids):
                raise ValueError(
                    f"Frozen static evidence field {name!r} row count does not match sample IDs"
                )
        self.manifest = manifest
        self.cache_info = cache_info
        self._id_to_index = {sample_id: index for index, sample_id in enumerate(self.sample_ids)}

    def __len__(self):
        return len(self.sample_ids)

    def _batch(self, start, end, device):
        result = {}
        for name, value in self.payload.items():
            item = value[start:end]
            result[name] = item.to(device) if device is not None else item
        return result

    def iter_batches(self, batch_size=1, device=None):
        batch_size = max(1, int(batch_size))
        for start in range(0, len(self), batch_size):
            yield self._batch(start, min(start + batch_size, len(self)), device)

    def describe(self):
        result = dict(self.cache_info or {})
        result.update(
            {
                "sample_count": len(self),
                "sample_ids_ordered_sha256": ordered_ids_sha256(self.sample_ids),
                "stored_fields": list(self.payload),
            }
        )
        return result


class FrozenEncodedFeatures:
    """Ordered lookup table for a frozen MOMENT encoder output."""

    def __init__(self, payload, cache_info=None):
        if "sample_ids" not in payload or "encoded_features" not in payload:
            raise ValueError("Encoded feature cache must contain sample_ids and encoded_features")
        self.sample_ids = [int(value) for value in payload["sample_ids"].tolist()]
        if len(self.sample_ids) != len(set(self.sample_ids)):
            raise ValueError("Encoded feature cache sample IDs must be unique")
        if len(self.sample_ids) != int(payload["encoded_features"].shape[0]):
            raise ValueError("Encoded feature cache row count does not match sample IDs")
        self.encoded_features = payload["encoded_features"].detach().cpu().contiguous()
        self._id_to_index = {sample_id: index for index, sample_id in enumerate(self.sample_ids)}
        self.cache_info = cache_info or {}

    def lookup(self, sample_ids, device):
        if sample_ids is None:
            raise ValueError("Frozen encoded feature lookup requires sample IDs")
        if torch.is_tensor(sample_ids):
            values = [int(value) for value in sample_ids.detach().cpu().tolist()]
        else:
            values = [int(value) for value in sample_ids]
        missing = [value for value in values if value not in self._id_to_index]
        if missing:
            raise KeyError(f"Encoded feature cache is missing sample IDs: {missing[:5]}")
        indices = [self._id_to_index[value] for value in values]
        return self.encoded_features[indices].to(device)

    def describe(self):
        result = dict(self.cache_info)
        result.update(
            {
                "sample_count": len(self.sample_ids),
                "sample_ids_ordered_sha256": ordered_ids_sha256(self.sample_ids),
                "stored_fields": ["sample_ids", "encoded_features"],
            }
        )
        return result


def get_frozen_encoded_features(model, dataset, accelerator, args, *, role):
    """Load/build a cache for a frozen MOMENT gate encoder output.

    This is used only by the independent adaptation baselines.  The adapter,
    classifier, pseudo labels, and domain-head calculations remain live.
    """

    mode = str(getattr(args, "flywheel_frozen_inference_cache", "off") or "off").lower()
    if mode == "off":
        return None, {"enabled": False, "status": "disabled", "mode": "off"}
    if str(args.model_comment).upper() != "FLYWHEEL":
        raise ValueError("Frozen encoded feature cache is only supported for FLYWHEEL")
    sample_ids = [int(value) for value in np.asarray(dataset.sample_ids).tolist()]
    data_root = (
        Path(args.root_path).resolve()
        if str(role) == "target"
        else Path(args.source_root_path).resolve()
    )
    npz_path = _target_npz_path(args) if str(role) == "target" else (
        data_root
        / "processed"
        / str(args.flywheel_period)
        / str(args.flywheel_source_domain)
        / "train.npz"
    )
    metadata = {
        "format": CACHE_FORMAT_VERSION,
        "static_inference_version": STATIC_INFERENCE_VERSION,
        "namespace": "baseline_encoded",
        "role": str(role),
        "dataset": "FLYWHEEL",
        "domain": str(
            getattr(args, "flywheel_target_domain" if role == "target" else "flywheel_source_domain")
        ),
        "period": str(getattr(args, "flywheel_period", "P1")),
        "sample_count": len(sample_ids),
        "sample_ids_ordered_sha256": ordered_ids_sha256(sample_ids),
        "window_shape": [576, 12],
        "dtype": "float32",
        "gate_state_sha256": _tensor_digest(model.gate.state_dict()),
        "input_npz": {
            "path": str(npz_path.relative_to(data_root)).replace("\\", "/"),
            "bytes": int(npz_path.stat().st_size),
            "sha256": _sha256_file(npz_path),
        },
        "execution": {
            "dtype": "float32",
            "batch_size": int(getattr(args, "flywheel_frozen_inference_batch_size", 12) or 12),
            "device_type": torch.device(accelerator.device).type,
            "device_name": (
                torch.cuda.get_device_name(accelerator.device)
                if torch.device(accelerator.device).type == "cuda" and torch.cuda.is_available()
                else platform.processor() or "cpu"
            ),
            "torch_version": torch.__version__,
        },
    }
    key = build_cache_key(metadata)
    configured_root = str(getattr(args, "flywheel_inference_cache_dir", "") or "").strip()
    cache_root = Path(configured_root) if mode == "shared" and configured_root else Path(args.output_dir) / "inference_cache"
    cache = FrozenInferenceCache(
        cache_root,
        "baseline_encoded",
        key,
        budget_gib=float(getattr(args, "flywheel_inference_cache_budget_gib", 4) or 4),
    )
    started = time.perf_counter()
    cache_load_error = None
    try:
        loaded = cache.load(expected_metadata=metadata)
    except (OSError, RuntimeError, ValueError, TypeError) as exc:
        loaded = None
        cache_load_error = str(exc)
    if loaded is not None:
        payload, _ = loaded
        info = _attach_cache_mode(
            cache.describe("hit", seconds=time.perf_counter() - started),
            mode,
        )
        return FrozenEncodedFeatures(payload, cache_info=info), info

    loader = DataLoader(
        dataset,
        batch_size=int(getattr(args, "flywheel_frozen_inference_batch_size", 12) or 12),
        shuffle=False,
        num_workers=0,
        pin_memory=True,
        drop_last=False,
    )
    values = []
    rng_state = capture_rng_state()
    try:
        model.eval()
        with torch.no_grad():
            for batch in loader:
                batch_x = batch[0].to(torch.float32).to(accelerator.device)
                values.append(model.gate.encode_features(batch_x).to(torch.float32).cpu())
    finally:
        restore_rng_state(rng_state)
    payload = {
        "sample_ids": torch.as_tensor(sample_ids, dtype=torch.int64),
        "encoded_features": torch.cat(values, dim=0),
    }
    saved, info = cache.save(payload, metadata, sample_ids)
    if saved is not None:
        payload = saved
    else:
        info = dict(info)
        info["status"] = "cold_uncached"
    if cache_load_error:
        info["replaced_invalid_cache"] = True
        info["previous_cache_error"] = cache_load_error
    info["build_seconds"] = float(time.perf_counter() - started)
    # ``cold_uncached`` describes the save outcome, not the execution mode.
    # Preserve ``shared``/``run_local`` so reports can distinguish a cache
    # bypass from an actually disabled cache.
    info = _attach_cache_mode(info, mode)
    return FrozenEncodedFeatures(payload, cache_info=info), info

def _build_payload(generator, provider, dataset, accelerator, args, batch_size):
    loader = DataLoader(
        dataset,
        batch_size=int(batch_size),
        shuffle=False,
        sampler=None,
        num_workers=0,
        pin_memory=True,
        drop_last=False,
    )
    gate_features = []
    source_probs = []
    scores = []
    condition_features = []
    residual_features = []
    sample_ids = []
    device = accelerator.device
    generator.eval()
    with torch.no_grad():
        for batch in loader:
            batch_x = batch[0].to(torch.float32).to(device)
            batch_y = batch[1].to(torch.float32).to(device)
            ids = batch[5]
            reconstructions = generator.reconstruct_all_experts(batch_x).to(torch.float32)
            target = batch_y[:, -reconstructions.shape[2] :, :]
            batch_scores = per_expert_reconstruction_error(
                reconstructions,
                target,
                args.model_comment,
            ).to(torch.float32)
            _, best_indices, _, _, _ = relative_gap(batch_scores)
            residual = best_expert_residual(
                reconstructions,
                target,
                best_indices,
                "FLYWHEEL",
            )
            gate_features.append(generator.gate.encode_features(batch_x).to(torch.float32).cpu())
            source_probs.append(provider.predict_proba(generator, batch_x).to(torch.float32).cpu())
            scores.append(batch_scores.cpu())
            condition_features.append(
                encode_condition(
                    batch_x,
                    generator=generator,
                    l2_normalize=False,
                    profile="flywheel",
                ).to(torch.float32).cpu()
            )
            residual_features.append(
                encode_residual(
                    residual,
                    generator=generator,
                    l2_normalize=False,
                    target_mask=target[..., 4:8],
                    profile="flywheel",
                ).to(torch.float32).cpu()
            )
            sample_ids.extend(int(value) for value in ids.detach().cpu().tolist())
    payload = {
        "sample_ids": torch.as_tensor(sample_ids, dtype=torch.int64),
        "gate_features": torch.cat(gate_features, dim=0),
        "source_probs": torch.cat(source_probs, dim=0),
        "scores": torch.cat(scores, dim=0),
        "condition_features": torch.cat(condition_features, dim=0),
        "residual_features": torch.cat(residual_features, dim=0),
    }
    return payload


def get_frozen_static_evidence(
    generator,
    provider,
    dataset,
    accelerator,
    args,
):
    """Load or build static target evidence according to the profile mode."""

    mode = str(getattr(args, "flywheel_frozen_inference_cache", "off") or "off").lower()
    if mode == "off":
        return None, {
            "enabled": False,
            "status": "disabled",
            "mode": "off",
            "sample_count": len(dataset),
        }
    if str(args.model_comment).upper() != "FLYWHEEL":
        raise ValueError("Frozen inference cache is only supported for FLYWHEEL")
    metadata = build_static_cache_metadata(generator, provider, dataset, args, accelerator.device)
    key = build_cache_key(metadata)
    configured_root = str(getattr(args, "flywheel_inference_cache_dir", "") or "").strip()
    if mode == "shared" and configured_root:
        cache_root = Path(configured_root)
    else:
        cache_root = Path(args.output_dir) / "inference_cache"
    cache = FrozenInferenceCache(
        cache_root,
        "dsteg_static",
        key,
        budget_gib=float(getattr(args, "flywheel_inference_cache_budget_gib", 4)),
    )
    started = time.perf_counter()
    cache_load_error = None
    try:
        loaded = cache.load(expected_metadata=metadata)
    except (OSError, RuntimeError, ValueError, TypeError) as exc:
        loaded = None
        cache_load_error = str(exc)
    if loaded is not None:
        payload, manifest = loaded
        info = _attach_cache_mode(
            cache.describe("hit", seconds=time.perf_counter() - started),
            mode,
        )
        return FrozenStaticEvidence(payload, manifest=manifest, cache_info=info), info
    rng_state = capture_rng_state()
    try:
        payload = _build_payload(
            generator,
            provider,
            dataset,
            accelerator,
            args,
            int(getattr(args, "flywheel_frozen_inference_batch_size", 12)),
        )
    finally:
        restore_rng_state(rng_state)
    saved, info = cache.save(payload, metadata, payload["sample_ids"].tolist())
    if saved is not None:
        payload = saved
        manifest = cache.load(expected_metadata=metadata)[1]
    else:
        manifest = {"metadata": metadata}
        info = dict(info)
        info["status"] = "cold_uncached"
    if cache_load_error:
        info["replaced_invalid_cache"] = True
        info["previous_cache_error"] = cache_load_error
    info["build_seconds"] = float(time.perf_counter() - started)
    # ``cold_uncached`` is a status only; the caller still ran in the
    # configured ``shared`` or ``run_local`` mode.
    info = _attach_cache_mode(info, mode)
    return FrozenStaticEvidence(payload, manifest=manifest, cache_info=info), info
