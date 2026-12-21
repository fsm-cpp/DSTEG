"""Read-only v5 source checkpoint loaders for zero-retraining addon runs."""

from __future__ import annotations

import gc
import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import run_dsteg
from colab.protocol_config import SDALR_BATCH_SIZE, SDALR_SOURCE_EPOCHS, dataset_protocol, domain_paths_and_labels
from colab.run_jobs import build_dsteg_command
from colab.run_sdalr import IMPLEMENTATION_VERSION, SDALRNet, sha256 as file_sha256, source_identity
from utils.dsteg_event import DSTEGDiagnosticEvent
from utils.source_component_cache import deserialize_provider, restore_rng_state

# 1-entry in-memory caches avoid re-reading ~327 MB dsteg / ~15 MB sdalr checkpoints across Drive FUSE
_LAST_DSTEG_CACHE: tuple[str, dict] | None = None
_LAST_SDALR_CACHE: tuple[tuple[str, str, int, str, bool], dict, str] | None = None


def resolve_moment_dir(data_root: Path) -> Path:
    candidates = [
        data_root / "pretrained" / "MOMENT-1-small",
        REPO_ROOT / "external" / "MOMENT-1-small",
    ]
    for cand in candidates:
        if cand.is_dir():
            return cand
    raise FileNotFoundError(f"MOMENT-1-small directory not found under {data_root} or {REPO_ROOT}")


def parse_v5_dsteg_args(
    *,
    dataset: str,
    source: str,
    target: str,
    seed: int,
    data_root: Path,
    source_cache_dir: Path,
    out_dir: Path,
    method: str = "dsteg",
    target_eval_split: str = "test",
):
    moment_path = resolve_moment_dir(data_root)
    job = {
        "dataset": dataset,
        "source": source,
        "target": target,
        "seed": int(seed),
        "method": method,
        "variant": "full_r0",
        "extra_args_json": json.dumps(
            {
                "classifier_backbone": "shared_resnet",
                "memory_policy": "m1_v5",
                "source_only_calibration": 1,
                "target_eval_split": target_eval_split,
            }
        ),
    }
    cmd = build_dsteg_command(
        job,
        data_root=data_root,
        out_dir=out_dir,
        source_cache_dir=source_cache_dir,
        moment_model_path=moment_path,
    )
    # cmd[0:2] is [sys.executable, ".../run_dsteg.py"]
    saved_argv = sys.argv
    try:
        sys.argv = ["run_dsteg.py", *cmd[2:]]
        args = run_dsteg.parse_args()
    finally:
        sys.argv = saved_argv
    return args


def load_v5_dsteg_source_cache(
    *,
    dataset: str,
    source: str,
    target: str,
    seed: int,
    data_root: Path,
    source_cache_dir: Path,
    out_dir: Path,
    require_cache_hit: bool = True,
) -> tuple[object, dict, str, object]:
    """Load exact v5 dsteg source_cache.pt (RF provider + generator + cached source_events)."""
    args = parse_v5_dsteg_args(
        dataset=dataset,
        source=source,
        target=target,
        seed=seed,
        data_root=data_root,
        source_cache_dir=source_cache_dir,
        out_dir=out_dir,
    )
    global _LAST_DSTEG_CACHE
    cache = run_dsteg.build_source_component_cache(args)
    if cache is None:
        raise RuntimeError("SourceComponentCache must not be disabled")
    cache_key = str(Path(cache.path).resolve())
    if _LAST_DSTEG_CACHE is not None and _LAST_DSTEG_CACHE[0] == cache_key:
        payload = _LAST_DSTEG_CACHE[1]
    else:
        _LAST_DSTEG_CACHE = None
        gc.collect()
        payload = cache.load()
        if payload is not None:
            _LAST_DSTEG_CACHE = (cache_key, payload)
    if payload is None and require_cache_hit:
        raise FileNotFoundError(
            f"Missing exact v5 dsteg source_cache.pt for {dataset}/{source}/s{seed} "
            f"(expected digest={cache.digest[:16]} at {cache.path})"
        )
    if payload is None:
        raise RuntimeError(f"v5 dsteg cache miss disallowed in addon release: {cache.path}")
    provider = deserialize_provider(payload["provider"])
    return args, payload, cache.digest, provider


def _cross_torch_sdalr_lookup(args: SimpleNamespace, cache_dir: Path) -> tuple[dict, str] | None:
    expected = source_identity(args)
    sdalr_root = cache_dir / "sdalr"
    if not sdalr_root.is_dir():
        return None
    for pt_path in sorted(sdalr_root.glob("*/source_cache.pt")):
        payload = torch.load(pt_path, weights_only=True, map_location="cpu")
        ident = payload.get("identity") or {}
        if all(
            ident.get(k) == expected.get(k)
            for k in ("implementation", "dataset", "domain", "seed", "epochs", "batch_size", "data", "code")
        ):
            digest = hashlib.sha256(json.dumps(ident, sort_keys=True).encode()).hexdigest()
            return payload, digest
    return None


def load_v5_sdalr_checkpoint(
    *,
    dataset: str,
    source: str,
    target: str,
    seed: int,
    data_root: Path,
    source_cache_dir: Path,
    device: torch.device,
    require_cache_hit: bool = True,
    allow_cross_torch_sdalr_cache: bool = False,
) -> tuple[SDALRNet, dict, str, bool]:
    """Load exact v5 SDALRNet source checkpoint with zero retraining on Colab."""
    global _LAST_SDALR_CACHE
    spec = dataset_protocol(dataset)
    classes = int(spec["num_experts"])
    args = SimpleNamespace(
        dataset=dataset,
        source=source,
        target=target,
        data_root=Path(data_root),
        source_cache_dir=Path(source_cache_dir),
        seed=int(seed),
        batch_size=SDALR_BATCH_SIZE,
        source_epochs=SDALR_SOURCE_EPOCHS,
    )
    mem_key = (
        str(dataset),
        str(source),
        int(seed),
        str(Path(source_cache_dir).resolve()),
        bool(allow_cross_torch_sdalr_cache),
    )
    if _LAST_SDALR_CACHE is not None and _LAST_SDALR_CACHE[0] == mem_key:
        payload, digest = _LAST_SDALR_CACHE[1], _LAST_SDALR_CACHE[2]
        hit = True
    else:
        _LAST_SDALR_CACHE = None
        identity = source_identity(args)
        key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
        exact_path = args.source_cache_dir / "sdalr" / key / "source_cache.pt"

        if exact_path.is_file():
            payload = torch.load(exact_path, weights_only=True, map_location="cpu")
            if payload.get("identity") != identity:
                raise RuntimeError(f"Invalid SDALR cache identity: {exact_path}")
            hit = True
            digest = key
        elif allow_cross_torch_sdalr_cache:
            found = _cross_torch_sdalr_lookup(args, args.source_cache_dir)
            if found is None:
                raise FileNotFoundError(
                    f"No v5 SDALR source cache found for {dataset}/{source}/s{seed} under {args.source_cache_dir / 'sdalr'}"
                )
            payload, digest = found
            hit = True
        elif require_cache_hit:
            raise FileNotFoundError(
                f"Missing exact v5 SDALR source cache for {dataset}/{source}/s{seed}: {exact_path}"
            )
        else:
            raise RuntimeError(f"Retraining disabled for addon: missing {exact_path}")
        _LAST_SDALR_CACHE = (mem_key, payload, digest)

    model = SDALRNet(spec["enc_in"], classes).to(device)
    model.load_state_dict(payload["model"], strict=True)
    return model, payload, digest, hit


def extract_effective_classifier_state(model: SDALRNet) -> dict[str, torch.Tensor]:
    """Match utils/shared_resnet_head.py: accessing classify.weight computes effective weight_norm matrix."""
    model.eval()
    return {
        name: getattr(model.classify, name).detach().cpu().float().clone()
        for name in ("weight", "bias")
    }


def clone_event_for_cpu(ev: DSTEGDiagnosticEvent) -> DSTEGDiagnosticEvent:
    """Return an independent CPU copy of a DSTEGEvent for deterministic multi-config memory replay."""
    if hasattr(ev, "clone_for_cpu"):
        cloned = ev.clone_for_cpu()
    else:
        cloned = ev
    return cloned
