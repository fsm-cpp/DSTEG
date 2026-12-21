"""Generate frozen jobs.csv, jobs.sha256, and jobs_expected_summary.json.

Four-method formal comparison release (360 cells = T30 x 3 seeds x 4 methods):
  - Block A (180): full_r0 (90) + pf (90)
  - Block F (180): sdalr_stream (90) + sdalr_native (90)

All deferred ablations, extra baselines, and Section 7 optimization candidates
are documented in docs/Neurocomputing_DSTEG_四方法对比与后续实验方案_20261210.md
and excluded from the active execution manifest.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from colab.protocol_config import (
    FORMAL_COMPARISON_VARIANTS,
    RELEASE_ID,
    SDALR_BATCH_SIZE,
    SDALR_SOURCE_EPOCHS,
    SEEDS,
    T6_TASKS,
    all_t30_tasks,
    make_source_artifact_id,
    stable_sha256_json,
)
from colab.target_orders import build_target_orders


JOB_FIELDS = [
    "release_id",
    "priority",
    "block",
    "dataset",
    "source",
    "target",
    "method",
    "variant",
    "runner",
    "seed",
    "perm_seed",
    "split_sha",
    "order_sha",
    "semantic_config_sha",
    "source_artifact_id",
    "dependency_ids",
    "extra_args_json",
    "run_id",
]


def _order_sha(target_orders: dict, dataset: str, target: str, seed: int) -> str:
    key = f"{dataset}|{target}|{int(seed)}"
    entry = target_orders[key]
    return str(entry["order_sha256"])[:16]


def _make_row(
    *,
    release_id: str,
    priority: str,
    block: str,
    dataset: str,
    source: str,
    target: str,
    method: str,
    variant: str,
    runner: str,
    seed: int,
    perm_seed: str,
    split_sha: str,
    target_orders: dict,
    extra_args: dict,
    dependency_ids: str = "",
) -> dict:
    family = "sdalr" if runner == "sdalr" or extra_args.get("classifier_backbone") == "shared_resnet" else "dsteg"
    src_art_id = make_source_artifact_id(dataset, source, seed, family=family)
    sem_payload = {
        "dataset": dataset,
        "source": source,
        "target": target,
        "method": method,
        "variant": variant,
        "runner": runner,
        "seed": seed,
        "perm_seed": perm_seed,
        "extra_args": extra_args,
    }
    sem_sha = stable_sha256_json(sem_payload)[:16]
    order_sha = _order_sha(target_orders, dataset, target, seed)
    run_payload = {
        "release_id": release_id,
        "priority": priority,
        "block": block,
        **sem_payload,
        "split_sha": split_sha[:16],
        "order_sha": order_sha,
    }
    run_hash = stable_sha256_json(run_payload)[:10]
    safe_src = source.replace("/", "_")
    safe_tgt = target.replace("/", "_")
    run_id = f"{block}_{dataset}_{safe_src}_to_{safe_tgt}_{variant}_s{seed}_{run_hash}"
    return {
        "release_id": release_id,
        "priority": priority,
        "block": block,
        "dataset": dataset,
        "source": source,
        "target": target,
        "method": method,
        "variant": variant,
        "runner": runner,
        "seed": seed,
        "perm_seed": perm_seed,
        "split_sha": split_sha[:16],
        "order_sha": order_sha,
        "semantic_config_sha": sem_sha,
        "source_artifact_id": src_art_id,
        "dependency_ids": dependency_ids,
        "extra_args_json": json.dumps(extra_args, sort_keys=True, separators=(",", ":")),
        "run_id": run_id,
    }


def build_main_jobs(release_id: str, split_sha: str, target_orders: dict) -> list[dict]:
    """Generate the 360-cell four-method formal comparison manifest."""
    t30 = all_t30_tasks()
    rows: list[dict] = []

    # 1) Block A: DSTEG (full_r0) and Protected Feedback (pf) on T30 x 3 seeds (180)
    dsteg_specs = [
        ("A", "dsteg", "full_r0", {"classifier_backbone": "shared_resnet", "memory_policy": "m1_v5", "source_only_calibration": 1}),
        ("A", "protected_feedback", "pf", {"classifier_backbone": "shared_resnet"}),
    ]
    for ds, src, tgt in t30:
        for seed in SEEDS:
            for block, method, variant, extra in dsteg_specs:
                rows.append(
                    _make_row(
                        release_id=release_id,
                        priority="P0",
                        block=block,
                        dataset=ds,
                        source=src,
                        target=tgt,
                        method=method,
                        variant=variant,
                        runner="dsteg",
                        seed=seed,
                        perm_seed="",
                        split_sha=split_sha,
                        target_orders=target_orders,
                        extra_args=extra,
                    )
                )

    # 2) Block F: Both SDALR protocols on T30 x 3 seeds (180)
    for ds, src, tgt in t30:
        for seed in SEEDS:
            for mode, target_epochs in (("stream", 1), ("native", 20)):
                variant = f"sdalr_{mode}"
                rows.append(
                    _make_row(
                        release_id=release_id,
                        priority="P0",
                        block="F",
                        dataset=ds,
                        source=src,
                        target=tgt,
                        method=variant,
                        variant=variant,
                        runner="sdalr",
                        seed=seed,
                        perm_seed="",
                        split_sha=split_sha,
                        target_orders=target_orders,
                        extra_args={
                            "protocol_mode": mode,
                            "source_epochs": SDALR_SOURCE_EPOCHS,
                            "target_epochs": target_epochs,
                            "batch_size": SDALR_BATCH_SIZE,
                        },
                    )
                )

    return rows


def _write_manifest(rows: list[dict], csv_path: Path, sha_path: Path, summary_path: Path, target_orders_sha: str = ""):
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", encoding="utf-8", newline="\n") as f:
        writer = csv.DictWriter(f, fieldnames=JOB_FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    digest = hashlib.sha256(csv_path.read_bytes()).hexdigest()
    sha_path.write_text(f"{digest}  {csv_path.name}\n", encoding="utf-8")

    by_priority = Counter(r["priority"] for r in rows)
    by_block = Counter(r["block"] for r in rows)
    by_dataset = Counter(r["dataset"] for r in rows)
    by_runner = Counter(r["runner"] for r in rows)
    by_variant = Counter(r["variant"] for r in rows)
    t6_set = set(T6_TASKS)
    by_scope = Counter("T6" if (r["dataset"], r["source"], r["target"]) in t6_set else "T24" for r in rows)
    unique_sources = sorted({(r["dataset"], r["source"], r["seed"]) for r in rows if r["runner"] == "dsteg"})

    summary = {
        "manifest_file": csv_path.name,
        "manifest_sha256": digest,
        "target_orders_sha256": target_orders_sha,
        "total_cells": len(rows),
        "unique_dsteg_source_identities": len(unique_sources),
        "by_priority": dict(sorted(by_priority.items())),
        "by_block": dict(sorted(by_block.items())),
        "by_scope": dict(sorted(by_scope.items())),
        "by_dataset": dict(sorted(by_dataset.items())),
        "by_runner": dict(sorted(by_runner.items())),
        "by_variant": dict(sorted(by_variant.items())),
    }
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


def main():
    parser = argparse.ArgumentParser(description="Prepare frozen 4-method jobs.csv manifest.")
    parser.add_argument("--splits_summary", required=True, help="Path to splits_summary.json")
    parser.add_argument("--splits_csv", default="", help="Optional path to splits.csv (defaults to sibling of splits_summary)")
    parser.add_argument("--out_dir", required=True, help="Release output directory")
    parser.add_argument("--release_id", default=RELEASE_ID)
    args = parser.parse_args()

    splits_sum_path = Path(args.splits_summary)
    splits_info = json.loads(splits_sum_path.read_text(encoding="utf-8"))
    split_sha = splits_info["splits_sha256"]
    splits_csv = Path(args.splits_csv) if args.splits_csv else (splits_sum_path.parent / splits_info.get("splits_csv", "splits.csv"))
    out_dir = Path(args.out_dir)

    orders_path = out_dir / "target_orders.json"
    sidecar = out_dir / "target_orders.sha256"
    if orders_path.is_file() and sidecar.is_file():
        orders_sha = hashlib.sha256(orders_path.read_bytes()).hexdigest()
        if sidecar.read_text(encoding="utf-8").split() != [orders_sha, orders_path.name]:
            raise ValueError("Existing frozen target orders failed SHA256 verification")
        orders_payload = json.loads(orders_path.read_text(encoding="utf-8"))
    else:
        orders_payload = build_target_orders(splits_csv, orders_path)
        orders_sha = hashlib.sha256(orders_path.read_bytes()).hexdigest()
        sidecar.write_text(f"{orders_sha}  target_orders.json\n", encoding="utf-8")
    target_orders = orders_payload["orders"]

    main_rows = build_main_jobs(args.release_id, split_sha, target_orders)
    main_summary = _write_manifest(
        main_rows,
        out_dir / "jobs.csv",
        out_dir / "jobs.sha256",
        out_dir / "jobs_expected_summary.json",
        target_orders_sha=orders_sha,
    )
    assert main_summary["total_cells"] == 360, f"Expected 360 cells, got {main_summary['total_cells']}"
    assert main_summary["by_priority"] == {"P0": 360}, main_summary["by_priority"]
    assert main_summary["by_block"] == {"A": 180, "F": 180}, main_summary["by_block"]
    expected_formal = {
        (variant, ds, src, tgt, seed)
        for variant in FORMAL_COMPARISON_VARIANTS
        for ds, src, tgt in all_t30_tasks()
        for seed in SEEDS
    }
    actual_formal = Counter(
        (row["variant"], row["dataset"], row["source"], row["target"], row["seed"])
        for row in main_rows if row["variant"] in FORMAL_COMPARISON_VARIANTS and row["priority"] == "P0"
    )
    assert actual_formal == Counter(expected_formal), "Formal comparison grid is not exactly T30 x 3 per method"
    assert main_summary["unique_dsteg_source_identities"] == 33, main_summary["unique_dsteg_source_identities"]

    print(f"Target orders frozen: {orders_payload['order_count']} orders (sha256={orders_sha[:16]}...)")
    print(f"Main manifest frozen: {main_summary['total_cells']} cells -> {main_summary['by_variant']} | scope={main_summary['by_scope']}")


if __name__ == "__main__":
    main()
