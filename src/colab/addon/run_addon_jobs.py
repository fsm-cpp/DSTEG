"""Resumable per-job scheduler for r20261214_v5_addon with live logging & real-time Drive sync."""

from __future__ import annotations

import argparse
import csv
import json
import platform
import shutil
import sys
import time
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from colab.addon.addon_config import (
    ADDON_RELEASE_ID,
    atomic_sync_run_dir,
    atomic_write_json,
    sha256_file,
)
from colab.addon.run_ablation_and_sensitivity_3x3 import run_ablation_sensitivity_bundle, run_steady_state_benchmark
from colab.addon.run_resnet_baselines import run_single_baseline
from colab.addon.run_source_rf import run_single_source_rf
from colab.run_jobs import collect_versions_info, validate_target_metrics

CST = timezone(timedelta(hours=8))


def _ts_pair() -> tuple[str, str]:
    now = datetime.now(timezone.utc)
    return now.isoformat(), now.astimezone(CST).strftime("%Y-%m-%d %H:%M:%S")


def read_frozen_addon_manifest(manifest_path: Path) -> list[dict]:
    sha_path = manifest_path.with_suffix(".sha256")
    if sha_path.is_file():
        expected = sha_path.read_text(encoding="utf-8").strip().split()[0]
        actual = sha256_file(manifest_path)
        if actual != expected:
            raise ValueError(f"addon_jobs.csv SHA256 mismatch: {actual} != {expected}")
    with manifest_path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def expected_stage_files(stage: str) -> tuple[str, ...]:
    if stage == "source_rf":
        return ("config.json", "versions.json", "metrics.json")
    if stage == "baselines":
        return ("config.json", "versions.json", "target_input_order.json", "metrics.json")
    if stage == "ablation_3x3":
        return (
            "config.json",
            "versions.json",
            "ablation_3x3_metrics.json",
            "sensitivity_3x3_metrics.json",
            "equivalence_check.json",
        )
    if stage == "benchmark":
        return ("config.json", "versions.json", "benchmark_metrics.json")
    raise ValueError(f"Unknown addon stage: {stage}")


def is_addon_job_complete(
    run_dir: Path,
    *,
    job: dict,
    expected_test_count: int | None = None,
    require_equiv: bool = True,
) -> tuple[bool, str]:
    marker_path = run_dir / "run_complete.json"
    if not marker_path.is_file():
        return False, "run_complete.json missing"
    try:
        marker = json.loads(marker_path.read_text(encoding="utf-8"))
        if marker.get("status") != "done":
            return False, f"status={marker.get('status')}"
        if marker.get("run_id") != job["run_id"] or marker.get("release_id") != ADDON_RELEASE_ID:
            return False, "run_id/release_id mismatch"
        hashes = marker.get("artifact_sha256") or {}
        req_files = expected_stage_files(job["stage"])
        for fname in req_files:
            fpath = run_dir / fname
            if not fpath.is_file() or hashes.get(fname) != sha256_file(fpath):
                return False, f"hash mismatch or missing {fname}"
        cfg = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
        if cfg != job:
            return False, "config.json mismatch"

        stage = job["stage"]
        if stage in ("source_rf", "baselines"):
            metrics = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
            ok, err = validate_target_metrics(
                metrics, expected_test_count, require_before=(stage == "baselines"),
            )
            if not ok:
                return False, err
        elif stage == "ablation_3x3":
            abl = json.loads((run_dir / "ablation_3x3_metrics.json").read_text(encoding="utf-8"))
            sens = json.loads((run_dir / "sensitivity_3x3_metrics.json").read_text(encoding="utf-8"))
            equiv = json.loads((run_dir / "equivalence_check.json").read_text(encoding="utf-8"))
            if not abl.get("results") or not sens.get("results"):
                return False, "empty ablation/sensitivity results"
            if require_equiv and not equiv.get("verified"):
                return False, "equivalence_check not verified"
            if expected_test_count is not None:
                full_cnt = abl["results"]["full_dsteg"]["count"]
                if int(full_cnt) != int(expected_test_count):
                    return False, f"test count mismatch: {full_cnt} != {expected_test_count}"
        elif stage == "benchmark":
            bench = json.loads((run_dir / "benchmark_metrics.json").read_text(encoding="utf-8"))
            if len(bench.get("results") or {}) != 4:
                return False, "incomplete benchmark variants"
    except Exception as exc:
        return False, str(exc)
    return True, "ok"


def _scan_verified_done_ids(
    all_jobs: list[dict],
    completed_dir: Path,
    test_counts: dict,
    *,
    require_equiv: bool,
) -> set[str]:
    done_ids: set[str] = set()
    for job in all_jobs:
        run_id = job["run_id"]
        rdir = completed_dir / run_id
        if not (rdir / "run_complete.json").is_file():
            continue
        exp_n = int(test_counts[job["dataset"]][job["target"]]["test"])
        ok, _ = is_addon_job_complete(
            rdir, job=job, expected_test_count=exp_n, require_equiv=require_equiv,
        )
        if ok:
            done_ids.add(run_id)
    return done_ids


def _write_live_progress(
    *,
    analysis_dir: Path,
    all_jobs: list[dict],
    verified_done_ids: set[str],
    latest_run_id: str,
    latest_summary: str,
    gpu_name: str,
) -> dict:
    by_stage = defaultdict(lambda: {"done": 0, "total": 0})
    done_total = 0
    for job in all_jobs:
        st = job["stage"]
        by_stage[st]["total"] += 1
        if job["run_id"] in verified_done_ids:
            by_stage[st]["done"] += 1
            done_total += 1
    utc_ts, cst_ts = _ts_pair()
    payload = {
        "release_id": ADDON_RELEASE_ID,
        "done": int(done_total),
        "total": int(len(all_jobs)),
        "pct": round(100.0 * done_total / max(len(all_jobs), 1), 2),
        "by_stage": {k: dict(v) for k, v in by_stage.items()},
        "latest_run_id": latest_run_id,
        "latest_summary": latest_summary,
        "gpu_name": gpu_name,
        "timestamp_utc": utc_ts,
        "timestamp_cst": cst_ts,
    }
    atomic_write_json(analysis_dir / "live_progress.json", payload)
    return payload


def execute_addon_jobs(
    *,
    manifest_path: Path,
    splits_summary_path: Path,
    data_root: Path,
    work_root: Path,
    drive_artifacts_v5: Path,
    drive_completed_v5: Path | None,
    drive_completed_addon: Path,
    drive_analysis_addon: Path,
    stage: str = "all",
    shard: str = "",
    dry_run: bool = False,
    device_str: str = "auto",
    require_cache_hit: bool = True,
    allow_cross_torch_sdalr_cache: bool = False,
) -> None:
    all_jobs = read_frozen_addon_manifest(manifest_path)
    splits_sum = json.loads(splits_summary_path.read_text(encoding="utf-8"))
    test_counts = splits_sum["window_counts"]

    selected = [j for j in all_jobs if stage == "all" or j["stage"] == stage]
    if shard:
        idx_str, tot_str = shard.split("/")
        idx, tot = int(idx_str), int(tot_str)
        if not (0 <= idx < tot):
            raise ValueError(f"Invalid shard {shard}")
        groups = sorted({(j["stage"], j["dataset"], j["source"], int(j["seed"])) for j in selected})
        owned = {g for pos, g in enumerate(groups) if pos % tot == idx}
        selected = [j for j in selected if (j["stage"], j["dataset"], j["source"], int(j["seed"])) in owned]

    drive_completed_addon.mkdir(parents=True, exist_ok=True)
    drive_analysis_addon.mkdir(parents=True, exist_ok=True)
    work_root.mkdir(parents=True, exist_ok=True)

    # Sort cleanly so same source group runs consecutively
    stage_rank = {"source_rf": 0, "baselines": 1, "ablation_3x3": 2, "benchmark": 3}
    selected.sort(key=lambda j: (stage_rank.get(j["stage"], 9), j["dataset"], j["source"], int(j["seed"]), j["variant"], j["target"]))

    done_count = 0
    verified_done_ids = _scan_verified_done_ids(
        all_jobs,
        drive_completed_addon,
        test_counts,
        require_equiv=(drive_completed_v5 is not None),
    )
    skip_count = sum(1 for j in selected if j["run_id"] in verified_done_ids)

    print(
        f"[Addon Plan] release={ADDON_RELEASE_ID} stage={stage} selected={len(selected)}/{len(all_jobs)} "
        f"already_done={skip_count} remaining={len(selected) - skip_count}",
        flush=True,
    )
    if dry_run:
        return

    import torch
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else f"CPU ({platform.node()})"

    for pos, job in enumerate(selected, 1):
        run_id = job["run_id"]
        remote_dir = drive_completed_addon / run_id
        exp_n = int(test_counts[job["dataset"]][job["target"]]["test"])
        if run_id in verified_done_ids:
            done_count += 1
            if pos == len(selected) or pos % 30 == 0:
                print(
                    f"[{done_count}/{len(selected)} | {100*done_count/len(selected):5.1f}%] [SKIP-DONE] "
                    f"{job['stage']} {job['variant']} {job['dataset']} {job['source']}->{job['target']} s{job['seed']}",
                    flush=True,
                )
            continue
        ok, reason = is_addon_job_complete(
            remote_dir, job=job, expected_test_count=exp_n,
            require_equiv=(drive_completed_v5 is not None),
        )
        if ok:
            verified_done_ids.add(run_id)
            done_count += 1
            continue

        if remote_dir.exists():
            print(f"[Resume Clean] removing incomplete/invalid {run_id}: {reason}", flush=True)
            shutil.rmtree(remote_dir, ignore_errors=True)

        local_dir = work_root / "runs" / run_id
        if local_dir.exists():
            shutil.rmtree(local_dir, ignore_errors=True)
        local_dir.mkdir(parents=True, exist_ok=True)

        t0 = time.monotonic()
        summary_msg = ""
        st_name = job["stage"]
        if st_name == "source_rf":
            met = run_single_source_rf(
                dataset=job["dataset"],
                source=job["source"],
                target=job["target"],
                seed=int(job["seed"]),
                data_root=data_root,
                source_cache_dir=drive_artifacts_v5,
                out_dir=local_dir,
                require_cache_hit=require_cache_hit,
            )
            atomic_write_json(local_dir / "metrics.json", met)
            summary_msg = f"acc={met['target']['accuracy']*100:.2f}%"
        elif st_name == "baselines":
            met, order = run_single_baseline(
                variant=job["variant"],
                dataset=job["dataset"],
                source=job["source"],
                target=job["target"],
                seed=int(job["seed"]),
                data_root=data_root,
                source_cache_dir=drive_artifacts_v5,
                device_str=device_str,
                require_cache_hit=require_cache_hit,
                allow_cross_torch_sdalr_cache=allow_cross_torch_sdalr_cache,
            )
            atomic_write_json(local_dir / "target_input_order.json", order)
            atomic_write_json(local_dir / "metrics.json", met)
            b_pct = met["target_before_adaptation"]["accuracy"] * 100
            a_pct = met["target"]["accuracy"] * 100
            summary_msg = f"before={b_pct:.2f}% after={a_pct:.2f}%"
        elif st_name == "ablation_3x3":
            abl, sens, equiv = run_ablation_sensitivity_bundle(
                dataset=job["dataset"],
                source=job["source"],
                target=job["target"],
                seed=int(job["seed"]),
                data_root=data_root,
                source_cache_dir=drive_artifacts_v5,
                work_dir=local_dir,
                v5_completed_dir=drive_completed_v5,
                device_str=device_str,
                allow_cross_torch_sdalr_cache=allow_cross_torch_sdalr_cache,
            )
            atomic_write_json(local_dir / "ablation_3x3_metrics.json", abl)
            atomic_write_json(local_dir / "sensitivity_3x3_metrics.json", sens)
            atomic_write_json(local_dir / "equivalence_check.json", equiv)
            summary_msg = f"full={abl['results']['full_dsteg']['accuracy']*100:.2f}% equiv={equiv.get('verified')}"
        elif st_name == "benchmark":
            bench = run_steady_state_benchmark(
                dataset=job["dataset"],
                source=job["source"],
                target=job["target"],
                seed=int(job["seed"]),
                data_root=data_root,
                source_cache_dir=drive_artifacts_v5,
                work_dir=local_dir,
                device_str=device_str,
                allow_cross_torch_sdalr_cache=allow_cross_torch_sdalr_cache,
            )
            atomic_write_json(local_dir / "benchmark_metrics.json", bench)
            dsteg_ms = bench["results"]["full_dsteg"]["p50_ms_per_window"]
            summary_msg = f"dsteg_p50={dsteg_ms:.2f}ms/win"
        else:
            raise ValueError(st_name)

        atomic_write_json(local_dir / "config.json", job)
        atomic_write_json(local_dir / "versions.json", collect_versions_info())
        elapsed = round(time.monotonic() - t0, 3)

        hashes = {fname: sha256_file(local_dir / fname) for fname in expected_stage_files(st_name)}
        utc_ts, cst_ts = _ts_pair()
        marker = {
            "run_id": run_id,
            "release_id": ADDON_RELEASE_ID,
            "stage": st_name,
            "status": "done",
            "elapsed_sec": elapsed,
            "gpu_name": gpu_name,
            "artifact_sha256": hashes,
            "timestamp_utc": utc_ts,
            "timestamp_cst": cst_ts,
        }
        atomic_write_json(local_dir / "run_complete.json", marker)
        ok_local, err_local = is_addon_job_complete(
            local_dir, job=job, expected_test_count=exp_n,
            require_equiv=(drive_completed_v5 is not None),
        )
        if not ok_local:
            raise RuntimeError(f"Local run verification failed for {run_id}: {err_local}")

        atomic_sync_run_dir(local_dir, remote_dir)
        shutil.rmtree(local_dir, ignore_errors=True)
        verified_done_ids.add(run_id)
        done_count += 1
        prog = _write_live_progress(
            analysis_dir=drive_analysis_addon,
            all_jobs=all_jobs,
            verified_done_ids=verified_done_ids,
            latest_run_id=run_id,
            latest_summary=summary_msg,
            gpu_name=gpu_name,
        )
        print(
            f"[{done_count}/{len(selected)} | {100*done_count/len(selected):5.1f}% | total={prog['done']}/{prog['total']}] "
            f"[DONE] {st_name} {job['variant']} {job['dataset']} {job['source']}->{job['target']} s{job['seed']} "
            f"| {summary_msg} | {elapsed:.1f}s | synced -> Drive",
            flush=True,
        )


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--splits_summary", type=Path, required=True)
    p.add_argument("--data_root", type=Path, required=True)
    p.add_argument("--work_root", type=Path, required=True)
    p.add_argument("--drive_artifacts_v5", type=Path, required=True)
    p.add_argument("--drive_completed_v5", type=Path)
    p.add_argument("--drive_completed_addon", type=Path, required=True)
    p.add_argument("--drive_analysis_addon", type=Path, required=True)
    p.add_argument("--stage", choices=("all", "source_rf", "baselines", "ablation_3x3", "benchmark"), default="all")
    p.add_argument("--shard", default="")
    p.add_argument("--dry_run", action="store_true")
    p.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    p.add_argument("--allow_cache_miss", action="store_true")
    p.add_argument("--allow_cross_torch_sdalr_cache", action="store_true")
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    execute_addon_jobs(
        manifest_path=args.manifest,
        splits_summary_path=args.splits_summary,
        data_root=args.data_root,
        work_root=args.work_root,
        drive_artifacts_v5=args.drive_artifacts_v5,
        drive_completed_v5=args.drive_completed_v5,
        drive_completed_addon=args.drive_completed_addon,
        drive_analysis_addon=args.drive_analysis_addon,
        stage=args.stage,
        shard=args.shard,
        dry_run=args.dry_run,
        device_str=args.device,
        require_cache_hit=not args.allow_cache_miss,
        allow_cross_torch_sdalr_cache=args.allow_cross_torch_sdalr_cache,
    )


if __name__ == "__main__":
    main()
