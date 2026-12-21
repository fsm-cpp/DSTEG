"""Evaluate frozen Source-RF (random_forest_physical) hypothesis model across T30 x 3 seeds."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import run_dsteg
from colab.addon.addon_config import classification_summary, seed_everything_deterministic
from colab.addon.source_loader import load_v5_dsteg_source_cache
from data_provider.data_factory import data_provider


def run_single_source_rf(
    *,
    dataset: str,
    source: str,
    target: str,
    seed: int,
    data_root: Path,
    source_cache_dir: Path,
    out_dir: Path,
    require_cache_hit: bool = True,
) -> dict:
    started = time.monotonic()
    out_dir.mkdir(parents=True, exist_ok=True)
    seed_everything_deterministic(seed)

    args, _, digest, provider = load_v5_dsteg_source_cache(
        dataset=dataset,
        source=source,
        target=target,
        seed=seed,
        data_root=data_root,
        source_cache_dir=source_cache_dir,
        out_dir=out_dir,
        require_cache_hit=require_cache_hit,
    )
    device = torch.device("cpu")
    target_args = run_dsteg.make_target_args(args)
    target_args.batch_size = int(args.batch_size)
    _, test_loader = data_provider(target_args, "test")

    predictions, labels, sample_ids = [], [], []
    with torch.no_grad():
        for batch in test_loader:
            batch_x, _, batch_labels, batch_ids = run_dsteg.unpack_batch(batch)
            batch_x = batch_x.to(torch.float32).to(device)
            probs = provider.predict_proba(None, batch_x, sample_ids=batch_ids)
            predictions.extend(int(v) for v in probs.argmax(dim=1).cpu().tolist())
            labels.extend(int(v) for v in batch_labels.detach().cpu().tolist())
            sample_ids.extend(run_dsteg.sample_id_list(batch_ids, len(batch_labels)))

    summary = classification_summary(labels, predictions, int(args.num_experts))
    metrics = {
        "method": "source_rf",
        "protocol": "addon_v5_source_rf",
        "dataset": dataset,
        "source": source,
        "target_domain": target,
        "target_evaluation_split": "test",
        "seed": int(seed),
        "source_cache": {"digest": digest, "hit": True},
        "target": summary,
        "target_test_sample_ids": sample_ids,
        "elapsed_sec": round(time.monotonic() - started, 3),
    }
    return metrics


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", choices=("cwru", "pu", "kaist"), required=True)
    p.add_argument("--source", required=True)
    p.add_argument("--target", required=True)
    p.add_argument("--seed", type=int, default=2021)
    p.add_argument("--data_root", type=Path, required=True)
    p.add_argument("--source_cache_dir", type=Path, required=True)
    p.add_argument("--output_dir", type=Path, required=True)
    p.add_argument("--allow_cache_miss", action="store_true")
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    metrics = run_single_source_rf(
        dataset=args.dataset,
        source=args.source,
        target=args.target,
        seed=args.seed,
        data_root=args.data_root,
        source_cache_dir=args.source_cache_dir,
        out_dir=args.output_dir,
        require_cache_hit=not args.allow_cache_miss,
    )
    from colab.addon.addon_config import atomic_write_json

    atomic_write_json(args.output_dir / "metrics.json", metrics)
    print(f"[Source-RF] {args.dataset} {args.source}->{args.target} s{args.seed} acc={metrics['target']['accuracy']:.4f}")


if __name__ == "__main__":
    main()
