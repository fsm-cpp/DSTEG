"""Configuration, deterministic job builders, and atomic Drive sync helpers."""

from __future__ import annotations

import hashlib
import json
import os
import random
import shutil
import tempfile
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import confusion_matrix, f1_score

from colab.protocol_config import DATA_VERSION, SEEDS, all_t30_tasks, make_source_artifact_id, stable_sha256_json

ADDON_RELEASE_ID = "r20261214_v5_addon"
PARENT_V5_RELEASE_ID = "r20261212_v5"
ADDON_DATA_VERSION = DATA_VERSION
ADDON_SEEDS = SEEDS

REPRESENTATIVE_3X3_TASKS: tuple[tuple[str, str, str], ...] = (
    ("cwru", "1797", "1750"),
    ("pu", "N15_M01_F10", "N09_M07_F10"),
    ("kaist", "2Nm", "0Nm"),
)

BASELINE_VARIANTS: tuple[str, ...] = (
    "conf_only",
    "acp_style",
    "tent_style",
    "shot_style",
    "dann_style",
    "cdan_style",
)

BENCHMARK_VARIANTS: tuple[str, ...] = (
    "pf",
    "flat_event_memory",
    "full_dsteg",
    "sdalr_stream",
)

ABLATION_SPECS: tuple[dict, ...] = (
    {"name": "full_dsteg", "kind": "head", "graph": True, "marginal": True},
    {"name": "wo_graph_pf_plus", "kind": "head", "graph": False, "marginal": True},
    {"name": "wo_marginal_graph_only", "kind": "head", "graph": True, "marginal": False},
    {"name": "pf_instantaneous", "kind": "head", "graph": False, "marginal": False},
    {"name": "wo_target_interpolation", "kind": "head", "graph": True, "marginal": True, "target_interp": False},
    {"name": "wo_balance_ratio", "kind": "head", "graph": True, "marginal": True, "balance_ratio": False},
    {"name": "wo_relative_trust_weight", "kind": "head", "graph": True, "marginal": True, "trust_weight": False},
    {"name": "pf_lr_025", "kind": "head", "graph": False, "marginal": False, "lr": 2.5e-5},
    {"name": "pf_lr_050", "kind": "head", "graph": False, "marginal": False, "lr": 5.0e-5},
    {"name": "pf_lr_075", "kind": "head", "graph": False, "marginal": False, "lr": 7.5e-5},
    {"name": "flat_event_memory", "kind": "memory", "method": "flat_event_memory"},
    {"name": "entropy_cache_only", "kind": "memory", "method": "entropy_cache_only"},
    {"name": "entropy_align_caches", "kind": "memory", "method": "entropy_align_caches"},
    {"name": "three_caches_no_reflection", "kind": "memory", "method": "three_caches_no_reflection"},
    {"name": "no_contradiction", "kind": "memory", "method": "no_contradiction"},
    {"name": "no_confusion", "kind": "memory", "method": "no_confusion"},
    {"name": "no_contradiction_and_confusion", "kind": "memory", "method": "no_contradiction_and_confusion"},
    {"name": "rule_only_links", "kind": "memory", "method": "rule_only_links"},
    {"name": "similarity_only_links", "kind": "memory", "method": "similarity_only_links"},
    {"name": "learned_links_no_evolution", "kind": "memory", "method": "learned_links_no_evolution"},
    {"name": "link_aware_direct_output", "kind": "direct", "method": "link_aware_direct_output"},
    {"name": "mcp_direct", "kind": "direct", "method": "mcp_direct"},
)

SENSITIVITY_SPECS: tuple[dict, ...] = (
    {"name": "k5_m10_q30_70", "top_k": 5, "cache_capacity": 10, "low_q": 0.30, "high_q": 0.70},
    {"name": "k20_m10_q30_70", "top_k": 20, "cache_capacity": 10, "low_q": 0.30, "high_q": 0.70},
    {"name": "k10_m5_q30_70", "top_k": 10, "cache_capacity": 5, "low_q": 0.30, "high_q": 0.70},
    {"name": "k10_m20_q30_70", "top_k": 10, "cache_capacity": 20, "low_q": 0.30, "high_q": 0.70},
    {"name": "k10_m10_q20_80", "top_k": 10, "cache_capacity": 10, "low_q": 0.20, "high_q": 0.80},
    {"name": "k10_m10_q40_60", "top_k": 10, "cache_capacity": 10, "low_q": 0.40, "high_q": 0.60},
)

ADDON_JOB_FIELDS = [
    "release_id",
    "parent_release_id",
    "stage",
    "priority",
    "dataset",
    "source",
    "target",
    "variant",
    "seed",
    "split_sha",
    "order_sha",
    "source_artifact_id",
    "extra_args_json",
    "run_id",
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def fsync_file(path: Path) -> None:
    try:
        fd = os.open(path, os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(fd)
    except OSError:
        pass
    finally:
        os.close(fd)


def atomic_write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    tmp = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(content)
            handle.flush()
            try:
                os.fsync(handle.fileno())
            except OSError:
                pass
        os.replace(tmp, path)
        fsync_file(path)
    finally:
        tmp.unlink(missing_ok=True)


def atomic_write_json(path: Path, payload: dict | list) -> None:
    atomic_write_text(path, json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def atomic_sync_run_dir(local_dir: Path, remote_dir: Path) -> None:
    """Copy a completed local run bundle to Drive atomically with fsync."""
    remote_dir.parent.mkdir(parents=True, exist_ok=True)
    stage_dir = remote_dir.with_name(f".{remote_dir.name}.tmp")
    if stage_dir.exists():
        shutil.rmtree(stage_dir, ignore_errors=True)
    shutil.copytree(local_dir, stage_dir)
    for item in sorted(stage_dir.rglob("*")):
        if item.is_file():
            fsync_file(item)
    if remote_dir.exists():
        shutil.rmtree(remote_dir)
    os.replace(stage_dir, remote_dir)


def seed_everything_deterministic(seed: int) -> None:
    random.seed(int(seed))
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def classification_summary(labels: list[int], predictions: list[int], num_classes: int) -> dict:
    classes = int(num_classes)
    matrix = confusion_matrix(labels, predictions, labels=list(range(classes)))
    support = matrix.sum(axis=1)
    recalls = np.divide(
        matrix.diagonal(),
        support,
        out=np.zeros(classes, dtype=np.float64),
        where=support > 0,
    )
    return {
        "accuracy": float(matrix.trace() / max(len(labels), 1)),
        "macro_f1": float(
            f1_score(labels, predictions, labels=list(range(classes)), average="macro", zero_division=0)
        ),
        "count": int(len(labels)),
        "labels": [int(x) for x in labels],
        "predictions": [int(x) for x in predictions],
        "confusion": matrix.tolist(),
        "per_class_support": support.tolist(),
        "per_class_recall": [float(x) for x in recalls.tolist()],
    }


def compute_wfr_and_efa(rows: list[dict]) -> dict:
    """Compute weighted wrong-feedback rate (WFR_w) and effective feedback accuracy (EFA_w)."""
    weighted = [row for row in rows if float(row.get("eta", 0.0)) > 0.0]
    total_mass = float(sum(float(row["eta"]) for row in rows))
    accepted_events = len(weighted)
    if accepted_events == 0 or total_mass <= 1e-12:
        return {
            "accepted_events": 0,
            "feedback_mass": float(total_mass),
            "wfr_weighted": None,
            "efa": None,
        }
    wrong_mass = float(sum(float(row["eta"]) for row in weighted if int(row["q_base_top"]) != int(row["true_label"])))
    eff_mass = float(sum(float(row["eta"]) for row in weighted if int(row["post_update_top"]) == int(row["true_label"])))
    return {
        "accepted_events": int(accepted_events),
        "feedback_mass": float(total_mass),
        "wfr_weighted": float(wrong_mass / total_mass),
        "efa": float(eff_mass / total_mass),
    }


def build_addon_jobs(split_sha: str, target_orders: dict) -> list[dict]:
    """Build deterministic 642-job manifest for r20261214_v5_addon."""
    rows: list[dict] = []
    t30 = all_t30_tasks()

    def _add(stage: str, dataset: str, source: str, target: str, variant: str, seed: int, family: str, extra: dict):
        order_key = f"{dataset}|{target}|{int(seed)}"
        order_sha = str(target_orders[order_key]["order_sha256"])[:16]
        src_art_id = make_source_artifact_id(dataset, source, seed, family=family)
        payload = {
            "release_id": ADDON_RELEASE_ID,
            "parent_release_id": PARENT_V5_RELEASE_ID,
            "stage": stage,
            "dataset": dataset,
            "source": source,
            "target": target,
            "variant": variant,
            "seed": int(seed),
            "split_sha": split_sha[:16],
            "order_sha": order_sha,
            "extra_args": extra,
        }
        run_hash = stable_sha256_json(payload)[:10]
        safe_src = source.replace("/", "_")
        safe_tgt = target.replace("/", "_")
        run_id = f"{stage}_{dataset}_{safe_src}_to_{safe_tgt}_{variant}_s{seed}_{run_hash}"
        rows.append(
            {
                "release_id": ADDON_RELEASE_ID,
                "parent_release_id": PARENT_V5_RELEASE_ID,
                "stage": stage,
                "priority": "P0",
                "dataset": dataset,
                "source": source,
                "target": target,
                "variant": variant,
                "seed": str(int(seed)),
                "split_sha": split_sha[:16],
                "order_sha": order_sha,
                "source_artifact_id": src_art_id,
                "extra_args_json": json.dumps(extra, sort_keys=True, separators=(",", ":")),
                "run_id": run_id,
            }
        )

    # Stage 1: Source-RF (90)
    for ds, src, tgt in t30:
        for seed in ADDON_SEEDS:
            _add("source_rf", ds, src, tgt, "source_rf", seed, "dsteg", {"target_eval_split": "test"})

    # Stage 2: 6 Unified 1D-ResNet-18 external baselines (540)
    for variant in BASELINE_VARIANTS:
        for ds, src, tgt in t30:
            for seed in ADDON_SEEDS:
                _add("baselines", ds, src, tgt, variant, seed, "sdalr", {"target_eval_split": "test"})

    # Stage 3: 3x3 fine-grained ablations + 6 sensitivity settings (9 bundles)
    for ds, src, tgt in REPRESENTATIVE_3X3_TASKS:
        for seed in ADDON_SEEDS:
            _add(
                "ablation_3x3",
                ds,
                src,
                tgt,
                "bundle_3x3",
                seed,
                "dsteg",
                {"target_eval_split": "test", "ablation_count": len(ABLATION_SPECS), "sensitivity_count": len(SENSITIVITY_SPECS)},
            )

    # Stage 4: Steady-state latency & memory benchmark (3 representative tasks at seed 2021)
    for ds, src, tgt in REPRESENTATIVE_3X3_TASKS:
        _add(
            "benchmark",
            ds,
            src,
            tgt,
            "steady_state_bench",
            2021,
            "dsteg",
            {"warmup_windows": 100, "variants": list(BENCHMARK_VARIANTS)},
        )

    return rows
