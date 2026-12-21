"""Frozen protocol configuration for Neurocomputing DSTEG Colab release.

Single source of truth for the three formal bearing datasets (CWRU, PU, KAIST),
30 directed tasks (T30), 6 mechanism-inspection tasks (T6), 3 seeds, and all
experiment blocks (A-G + OPT) defined in Neurocomputing_Colab完整实验调试方案_20261209.txt.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

RELEASE_ID = "r20261212_v5"
PARENT_RELEASE_ID = "r20261209_v4"
SDALR_SOURCE_EPOCHS = 10
SDALR_BATCH_SIZE = 64
DATA_VERSION = "v20261209_bearing3"
SEEDS = (2021, 2022, 2023)
FORMAL_COMPARISON_VARIANTS = ("full_r0", "pf", "sdalr_stream", "sdalr_native")

CWRU_DOMAINS = ("1730", "1750", "1772", "1797")
CWRU_STATES = ("Normal", "IR_21_DE48", "B_21_DE48", "OR@6_21_DE48")

PU_DOMAINS = ("N09_M07_F10", "N15_M07_F10", "N15_M01_F10", "N15_M07_F04")
PU_ALIAS = {
    "N09_M07_F10": "P0",
    "N15_M07_F10": "P1",
    "N15_M01_F10": "P2",
    "N15_M07_F04": "P3",
}
PU_INSTANCES = (
    ("K001", 0),
    ("K002", 0),
    ("K003", 0),
    ("KA01", 1),
    ("KA03", 1),
    ("KA05", 1),
    ("KI01", 2),
    ("KI03", 2),
    ("KI05", 2),
)

KAIST_DOMAINS = ("0Nm", "2Nm", "4Nm")
KAIST_STATES = ("Normal", "BPFI_10", "BPFO_10")

# T6 mechanism set (fixed before running; exploratory, not independent generalization)
T6_TASKS = (
    ("cwru", "1730", "1772"),
    ("cwru", "1772", "1730"),
    ("pu", "N15_M07_F04", "N15_M07_F10"),  # P3 -> P1
    ("pu", "N15_M01_F10", "N15_M07_F10"),  # P2 -> P1
    ("kaist", "2Nm", "0Nm"),
    ("kaist", "4Nm", "0Nm"),
)


def directed_pairs(domains: tuple[str, ...]) -> list[tuple[str, str]]:
    return [(s, t) for s in domains for t in domains if s != t]


def all_t30_tasks() -> list[tuple[str, str, str]]:
    tasks: list[tuple[str, str, str]] = []
    for s, t in directed_pairs(CWRU_DOMAINS):
        tasks.append(("cwru", s, t))
    for s, t in directed_pairs(PU_DOMAINS):
        tasks.append(("pu", s, t))
    for s, t in directed_pairs(KAIST_DOMAINS):
        tasks.append(("kaist", s, t))
    return tasks


RF_ARGS = [
    "--source_rf_n_estimators", "300",
    "--source_rf_max_depth", "12",
    "--source_rf_min_samples_leaf", "2",
    "--source_rf_max_features", "0.75",
    "--source_rf_criterion", "entropy",
    "--source_rf_n_jobs", "1",
]


def dataset_protocol(dataset: str) -> dict:
    ds = dataset.lower()
    if ds == "cwru":
        return {
            "dataset": "cwru",
            "model_comment": "CWRU",
            "num_experts": 4,
            "seq_len": 2048,
            "pred_len": 2048,
            "stride_data": 1024,
            "batch_size": 12,
            "features": "MC",
            "target": "DE",
            "enc_in": 2,
            "source_hypothesis_provider": "random_forest_physical",
            "gmm_covariance_type": "diag",
            "gmm_n_init": 5,
            "rf_args": RF_ARGS.copy(),
            "pu_args": [],
        }
    if ds == "pu":
        return {
            "dataset": "pu",
            "model_comment": "PU",
            "num_experts": 3,
            "seq_len": 8192,
            "pred_len": 8192,
            "stride_data": 1024,
            "batch_size": 12,
            "features": "S",
            "target": "Vibration_1",
            "enc_in": 1,
            "source_hypothesis_provider": "random_forest_physical",
            "gmm_covariance_type": "full",
            "gmm_n_init": 10,
            "rf_args": RF_ARGS.copy(),
            "pu_args": ["--pu_windows_per_acquisition", "8"],
        }
    if ds == "kaist":
        return {
            "dataset": "kaist",
            "model_comment": "CWRU",
            "num_experts": 3,
            "seq_len": 2048,
            "pred_len": 2048,
            "stride_data": 3072,
            "batch_size": 12,
            "features": "MC",
            "target": "DE",
            "enc_in": 2,
            "source_hypothesis_provider": "random_forest_physical",
            "gmm_covariance_type": "full",
            "gmm_n_init": 10,
            "rf_args": RF_ARGS.copy(),
            "pu_args": [],
        }
    raise ValueError(f"Unsupported dataset: {dataset}")


def domain_paths_and_labels(dataset: str, domain: str, data_root: Path) -> tuple[Path, str, str]:
    ds = dataset.lower()
    if ds == "cwru":
        root = data_root / "dataset" / "ETT-small" / domain
        files = ",".join(f"{domain}_{state}.npz" for state in CWRU_STATES)
        return root, files, ""
    if ds == "pu":
        root = data_root / "dataset" / "PU"
        files = ",".join(f"{domain}_{inst}.npz" for inst, _ in PU_INSTANCES)
        labels = ",".join(str(lbl) for _, lbl in PU_INSTANCES)
        return root, files, labels
    if ds == "kaist":
        root = data_root / "dataset" / "KAIST_pilot" / domain
        files = ",".join(f"{domain}_{state}.npz" for state in KAIST_STATES)
        return root, files, ""
    raise ValueError(f"Unsupported dataset: {dataset}")


SHARED_DSTEG_ARGS = [
    "--source_epochs", "4",
    "--source_gate_lr", "0.001",
    "--source_expert_lr", "0.001",
    "--specialization_margin", "0.10",
    "--specialization_weight", "0.05",
    "--target_calibration_size", "500",
    "--retrieval_top_k", "10",
    "--link_top_l", "3",
    "--cache_capacity", "10",
    "--entropy_low_quantile", "0.30",
    "--entropy_high_quantile", "0.70",
    "--relation_pairs", "20000",
    "--relation_epochs", "4",
    "--relation_lr", "0.001",
    "--target_optimizer", "adam",
    "--target_gate_lr", "0.0001",
    "--portable_source_cache", "1",
    "--compress_graph_json", "1",
    "--skip_source_components_save", "1",
]


def stable_sha256_json(payload: dict) -> str:
    encoded = json.dumps(payload, sort_keys=True, ensure_ascii=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def make_source_artifact_id(dataset: str, source: str, seed: int, family: str = "dsteg") -> str:
    return f"{family}_{dataset}_{source}_s{seed}"
