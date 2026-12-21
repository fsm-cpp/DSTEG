"""Deterministic target stream order generator & verifier.

Computes the exact per-(dataset, target, seed) window order produced by
data_provider(target_args, "train") with FixedOrderSampler, directly from the
frozen splits.csv, and stores mount-path-independent index sequences & hashes.

Because data_factory.py computes:
    sample_id = (crc32(scope_key) & 0x7FFFFFFF) * 10_000_000 + dataset_index
and total train windows <= 1200 << 10_000_000, `int(sample_id) % 10_000_000`
recovers the exact mount-path-independent `dataset_index` in `0 .. N-1` at runtime.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[2] / "src"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from colab.protocol_config import (
    CWRU_DOMAINS,
    KAIST_DOMAINS,
    PU_DOMAINS,
    SEEDS,
)


def sha256_lines(values) -> str:
    payload = ("\n".join(str(v) for v in values) + "\n").encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def load_train_windows_from_splits(splits_csv: Path) -> dict[tuple[str, str], list[str]]:
    grouped: dict[tuple[str, str], list[str]] = defaultdict(list)
    with splits_csv.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["split"] == "train":
                grouped[(row["dataset"], row["domain"])].append(row["window_id"])
    return dict(grouped)


def compute_fixed_order_indices(num_windows: int, seed: int) -> list[int]:
    generator = torch.Generator()
    generator.manual_seed(int(seed))
    return torch.randperm(int(num_windows), generator=generator).tolist()


def build_target_orders(splits_csv: Path, out_json: Path | None = None) -> dict:
    grouped = load_train_windows_from_splits(splits_csv)
    expected_domains = (
        [("cwru", d) for d in CWRU_DOMAINS]
        + [("pu", d) for d in PU_DOMAINS]
        + [("kaist", d) for d in KAIST_DOMAINS]
    )

    orders: dict[str, dict] = {}
    for ds, dom in expected_domains:
        window_ids = grouped.get((ds, dom))
        if not window_ids:
            raise ValueError(f"Missing train windows in splits.csv for {(ds, dom)}")
        n = len(window_ids)
        for seed in SEEDS:
            indices = compute_fixed_order_indices(n, seed)
            ordered_wids = [window_ids[i] for i in indices]
            first_n = min(500, n)
            key = f"{ds}|{dom}|{seed}"
            orders[key] = {
                "dataset": ds,
                "target": dom,
                "seed": int(seed),
                "num_train_windows": n,
                "first_k": first_n,
                "order_sha256": sha256_lines(ordered_wids),
                "index_order_sha256": sha256_lines(indices),
                "first500_window_ids_sha256": sha256_lines(ordered_wids[:first_n]),
                "first500_index_sha256": sha256_lines(indices[:first_n]),
                "indices": indices,
                "ordered_window_ids": ordered_wids,
            }

    payload = {
        "schema": "dsteg_target_orders_v1",
        "splits_csv": splits_csv.name,
        "order_count": len(orders),
        "orders": orders,
    }
    if out_json is not None:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return payload


def extract_dataset_indices_from_sample_ids(sample_ids) -> list[int]:
    return [int(sid) % 10_000_000 for sid in sample_ids]


def verify_run_stream_order(
    *,
    expected_entry: dict,
    guard_path: Path | None = None,
    trace_path: Path | None = None,
    metrics_path: Path | None = None,
) -> tuple[bool, str]:
    """Verify actual runtime sample order matches the frozen target_orders entry."""
    expected_indices = expected_entry["indices"]
    expected_first500 = expected_indices[: expected_entry["first_k"]]
    expected_idx_sha = expected_entry["index_order_sha256"]
    expected_first500_sha = expected_entry["first500_index_sha256"]

    guard_fired = False
    if guard_path is not None and guard_path.is_file():
        guard = json.loads(guard_path.read_text(encoding="utf-8"))
        guard_fired = bool(guard.get("fired", False))
        first_sids = guard.get("first_sample_ids")
        if not first_sids:
            return False, "guard.json missing first_sample_ids"
        actual_first500 = extract_dataset_indices_from_sample_ids(first_sids)
        if actual_first500 != expected_first500:
            return False, (
                f"guard first500 order mismatch: "
                f"{sha256_lines(actual_first500)[:16]} != {expected_first500_sha[:16]}"
            )

    if metrics_path is not None and metrics_path.is_file():
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        adapt = metrics.get("adaptation") or {}
        if adapt.get("corroboration_guard"):
            guard_fired = bool(adapt["corroboration_guard"].get("fired", guard_fired))
        recorded_idx_sha = adapt.get("stream_index_order_sha256")
        if not guard_fired and recorded_idx_sha is not None and recorded_idx_sha != expected_idx_sha:
            return False, f"metrics stream_index_order_sha256 mismatch: {recorded_idx_sha[:16]} != {expected_idx_sha[:16]}"

    if not guard_fired and trace_path is not None and trace_path.is_file():
        trace_sids = []
        with trace_path.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    trace_sids.append(json.loads(line)["sample_id"])
        if not trace_sids:
            return False, "adaptation_trace.jsonl is empty on non-guarded run"
        actual_indices = extract_dataset_indices_from_sample_ids(trace_sids)
        if actual_indices != expected_indices:
            return False, (
                f"trace stream order mismatch: len={len(actual_indices)}/{len(expected_indices)} "
                f"{sha256_lines(actual_indices)[:16]} != {expected_idx_sha[:16]}"
            )

    return True, "ok"


def main():
    parser = argparse.ArgumentParser(description="Generate frozen target_orders.json from splits.csv.")
    parser.add_argument("--splits_csv", required=True)
    parser.add_argument("--out_json", required=True)
    args = parser.parse_args()
    payload = build_target_orders(Path(args.splits_csv), Path(args.out_json))
    print(f"Generated target_orders.json: {payload['order_count']} orders")


if __name__ == "__main__":
    main()
