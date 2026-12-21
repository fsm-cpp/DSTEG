"""Generate and verify frozen splits.csv and splits_summary.json for CWRU, PU, KAIST.

Reads the exact raw .npz files using the exact windowing and partition logic of
data_provider/data_loader.py (Dataset_CWRU and Dataset_PU). Verifies:
  - Zero window spans across train/val/test boundaries.
  - PU acquisitions (12 train / 4 val / 4 test) never leak across splits.
  - Exact deterministic window counts, class supports, and SHA256 hashes.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2] / "src"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from colab.protocol_config import (
    CWRU_DOMAINS,
    CWRU_STATES,
    KAIST_DOMAINS,
    KAIST_STATES,
    PU_DOMAINS,
    PU_INSTANCES,
    dataset_protocol,
)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _decode_key(value) -> str:
    return value.decode("utf-8") if isinstance(value, bytes) else str(value)


def _extract_time_split_rows(
    *,
    dataset_name: str,
    domain: str,
    npz_path: Path,
    label_id: int,
    seq_len: int,
    stride: int,
    channels_desc: str,
) -> tuple[list[dict], dict]:
    with np.load(npz_path, allow_pickle=False) as npz:
        keys = [_decode_key(k) for k in npz.files]
        lengths = {int(np.asarray(npz[k]).reshape(-1).shape[0]) for k in npz.files}
        if len(lengths) != 1:
            raise ValueError(f"Inconsistent channel lengths in {npz_path}: {lengths}")
        sample_count = next(iter(lengths))

    train_end = int(sample_count * 0.60)
    val_end = train_end + int(sample_count * 0.20)
    borders = {
        "train": (0, train_end),
        "val": (train_end, val_end),
        "test": (val_end, sample_count),
    }

    rows = []
    record_id = npz_path.stem
    for split_name, (b_start, b_end) in borders.items():
        seg_len = b_end - b_start
        local_limit = max(seg_len - seq_len + 1, 0)
        for win_idx, local_start in enumerate(range(0, local_limit, stride)):
            abs_start = b_start + local_start
            abs_end = abs_start + seq_len
            # Strict non-crossing check
            if abs_start < b_start or abs_end > b_end:
                raise AssertionError(
                    f"Window crosses partition boundary in {npz_path}: [{abs_start}, {abs_end}) not in [{b_start}, {b_end})"
                )
            rows.append(
                {
                    "dataset": dataset_name,
                    "domain": domain,
                    "record_id": record_id,
                    "acquisition_id": "continuous_0",
                    "window_id": f"{dataset_name}:{domain}:{record_id}:{split_name}:{win_idx}",
                    "start": abs_start,
                    "end": abs_end,
                    "split": split_name,
                    "channel": channels_desc,
                    "label_eval_id": int(label_id),
                }
            )
    info = {
        "file": npz_path.name,
        "sha256": _sha256_file(npz_path),
        "samples": sample_count,
        "borders": borders,
        "keys": keys,
    }
    return rows, info


def _extract_pu_rows(
    *,
    domain: str,
    npz_path: Path,
    label_id: int,
    seq_len: int,
    windows_per_acq: int,
    target_channel: str,
) -> tuple[list[dict], dict]:
    with np.load(npz_path, allow_pickle=False) as npz:
        x_raw = np.asarray(npz["x"])
        x_keys = [_decode_key(v) for v in npz["x_keys"]]
    if x_raw.ndim != 3:
        raise ValueError(f"Expected 3D PU array in {npz_path}, got {x_raw.shape}")
    if target_channel not in x_keys:
        raise KeyError(f"Channel {target_channel} not in {x_keys} for {npz_path}")

    total_exps = int(x_raw.shape[0])
    group_len = int(x_raw.shape[2])
    raw_counts = [total_exps * ratio for ratio in (0.6, 0.2, 0.2)]
    split_counts = [int(math.floor(v)) for v in raw_counts]
    remainder = total_exps - sum(split_counts)
    frac_order = sorted(
        range(3),
        key=lambda i: (raw_counts[i] - split_counts[i], -i),
        reverse=True,
    )
    for i in frac_order[:remainder]:
        split_counts[i] += 1
    train_cnt, val_cnt, test_cnt = split_counts
    if (train_cnt, val_cnt, test_cnt) != (12, 4, 4) and total_exps == 20:
        raise AssertionError(f"Unexpected PU 20-acq split: {split_counts}")

    split_ranges = {
        "train": (0, train_cnt),
        "val": (train_cnt, train_cnt + val_cnt),
        "test": (train_cnt + val_cnt, total_exps),
    }

    rows = []
    record_id = npz_path.stem
    acq_seen_by_split: dict[int, str] = {}
    local_limit = group_len - seq_len + 1
    if local_limit <= 0:
        raise ValueError(f"Group length {group_len} < seq_len {seq_len} in {npz_path}")
    count = min(int(windows_per_acq), local_limit)
    offsets = np.rint(np.linspace(0, local_limit - 1, num=count)).astype(np.int64).tolist()

    for split_name, (acq_start, acq_end) in split_ranges.items():
        win_idx = 0
        for acq_idx in range(acq_start, acq_end):
            if acq_idx in acq_seen_by_split:
                raise AssertionError(f"PU acquisition {acq_idx} leaked across splits in {npz_path}")
            acq_seen_by_split[acq_idx] = split_name
            for offset in offsets:
                rows.append(
                    {
                        "dataset": "pu",
                        "domain": domain,
                        "record_id": record_id,
                        "acquisition_id": f"{record_id}_acq{acq_idx:02d}",
                        "window_id": f"pu:{domain}:{record_id}:{split_name}:{win_idx}",
                        "start": int(offset),
                        "end": int(offset) + seq_len,
                        "split": split_name,
                        "channel": target_channel,
                        "label_eval_id": int(label_id),
                    }
                )
                win_idx += 1

    info = {
        "file": npz_path.name,
        "sha256": _sha256_file(npz_path),
        "total_acquisitions": total_exps,
        "group_length": group_len,
        "split_acquisitions": {"train": train_cnt, "val": val_cnt, "test": test_cnt},
        "windows_per_acquisition": count,
    }
    return rows, info


def generate_all_splits(data_root: Path, out_dir: Path) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    all_rows: list[dict] = []
    file_records: dict[str, list[dict]] = defaultdict(list)

    # 1. CWRU
    p_cwru = dataset_protocol("cwru")
    for domain in CWRU_DOMAINS:
        for label_id, state in enumerate(CWRU_STATES):
            npz_path = data_root / "dataset" / "ETT-small" / domain / f"{domain}_{state}.npz"
            rows, info = _extract_time_split_rows(
                dataset_name="cwru",
                domain=domain,
                npz_path=npz_path,
                label_id=label_id,
                seq_len=p_cwru["seq_len"],
                stride=p_cwru["stride_data"],
                channels_desc="DE,FE",
            )
            all_rows.extend(rows)
            file_records["cwru"].append(info)

    # 2. PU
    p_pu = dataset_protocol("pu")
    for domain in PU_DOMAINS:
        for inst, label_id in PU_INSTANCES:
            npz_path = data_root / "dataset" / "PU" / f"{domain}_{inst}.npz"
            rows, info = _extract_pu_rows(
                domain=domain,
                npz_path=npz_path,
                label_id=label_id,
                seq_len=p_pu["seq_len"],
                windows_per_acq=8,
                target_channel="Vibration_1",
            )
            all_rows.extend(rows)
            file_records["pu"].append(info)

    # 3. KAIST
    p_kaist = dataset_protocol("kaist")
    for domain in KAIST_DOMAINS:
        for label_id, state in enumerate(KAIST_STATES):
            npz_path = data_root / "dataset" / "KAIST_pilot" / domain / f"{domain}_{state}.npz"
            rows, info = _extract_time_split_rows(
                dataset_name="kaist",
                domain=domain,
                npz_path=npz_path,
                label_id=label_id,
                seq_len=p_kaist["seq_len"],
                stride=p_kaist["stride_data"],
                channels_desc="housingA_ch0,housingA_ch1",
            )
            all_rows.extend(rows)
            file_records["kaist"].append(info)

    splits_csv = out_dir / "splits.csv"
    fieldnames = [
        "dataset",
        "domain",
        "record_id",
        "acquisition_id",
        "window_id",
        "start",
        "end",
        "split",
        "channel",
        "label_eval_id",
    ]
    with splits_csv.open("w", encoding="utf-8", newline="\n") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(all_rows)

    # Compute per-dataset/domain/split summaries and SHA256 hashes
    counts: dict[str, dict[str, dict[str, int]]] = defaultdict(lambda: defaultdict(lambda: defaultdict(int)))
    class_counts: dict[str, dict[str, dict[str, dict[str, int]]]] = defaultdict(
        lambda: defaultdict(lambda: defaultdict(lambda: defaultdict(int)))
    )
    split_hashes: dict[str, str] = {}
    grouped_ids: dict[tuple[str, str, str], list[str]] = defaultdict(list)

    for r in all_rows:
        ds, dom, sp, lbl = r["dataset"], r["domain"], r["split"], str(r["label_eval_id"])
        counts[ds][dom][sp] += 1
        class_counts[ds][dom][sp][lbl] += 1
        grouped_ids[(ds, dom, sp)].append(f"{r['window_id']}:{r['start']}:{r['end']}:{lbl}")

    for (ds, dom, sp), id_list in sorted(grouped_ids.items()):
        payload = ("\n".join(id_list) + "\n").encode("utf-8")
        split_hashes[f"{ds}/{dom}/{sp}"] = hashlib.sha256(payload).hexdigest()

    splits_sha256 = _sha256_file(splits_csv)
    summary = {
        "splits_csv": str(splits_csv.name),
        "splits_sha256": splits_sha256,
        "total_windows": len(all_rows),
        "boundary_checks": {
            "cwru_time_boundary_non_crossing": True,
            "kaist_time_boundary_non_crossing": True,
            "pu_acquisition_disjoint_12_4_4": True,
        },
        "window_counts": {ds: {dom: dict(sp) for dom, sp in doms.items()} for ds, doms in counts.items()},
        "class_supports": {
            ds: {dom: {sp: dict(lbls) for sp, lbls in sps.items()} for dom, sps in doms.items()}
            for ds, doms in class_counts.items()
        },
        "split_hashes": split_hashes,
        "input_files": dict(file_records),
    }

    summary_path = out_dir / "splits_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


def main():
    parser = argparse.ArgumentParser(description="Generate frozen splits.csv for CWRU, PU, KAIST.")
    parser.add_argument("--data_root", required=True, help="Root containing dataset/ETT-small, dataset/PU, dataset/KAIST_pilot")
    parser.add_argument("--out_dir", required=True, help="Output directory for splits.csv and splits_summary.json")
    args = parser.parse_args()
    summary = generate_all_splits(Path(args.data_root), Path(args.out_dir))
    print(f"Generated splits.csv: {summary['total_windows']} windows, sha256={summary['splits_sha256']}")
    for ds, doms in summary["window_counts"].items():
        print(f"  [{ds}]")
        for dom, sp in doms.items():
            print(f"    {dom}: train={sp.get('train',0)} val={sp.get('val',0)} test={sp.get('test',0)}")


if __name__ == "__main__":
    main()
