"""Portable Linux/Colab job scheduler and runner for Neurocomputing DSTEG release.

Design principles (Section 2 & Section 5):
  - Zero Windows dependencies (no .bat, no msvcrt, no Win32 APIs).
  - Executes on fast local disk (--work_root, e.g. /content/work) and syncs
    verified completed task bundles + shared source cache atomically to Drive.
  - Groups execution by (dataset, source, seed) to maximize source-cache reuse
    and keep PF/DSTEG pairs on the same GPU.
  - Writes config.json, versions.json, guard.json (when applicable), metrics.json,
    audit outputs, and run_complete.json ONLY after validating non-NaN metrics,
    expected test counts, and artifact SHA256 hashes.
  - Supports resume, sharding (--shard i/N), priority/block/dataset/method filters,
    and standalone source-cache warmup (--warmup_sources_only).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import platform
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from colab.protocol_config import (
    FORMAL_COMPARISON_VARIANTS,
    SHARED_DSTEG_ARGS,
    T6_TASKS,
    dataset_protocol,
    domain_paths_and_labels,
)
from colab.target_orders import verify_run_stream_order


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def collect_versions_info() -> dict:
    info = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "python": sys.version,
        "platform": platform.platform(),
        "hostname": platform.node(),
    }
    try:
        import torch

        info["torch"] = torch.__version__
        info["cuda_version"] = torch.version.cuda
        info["cuda_available"] = bool(torch.cuda.is_available())
        if torch.cuda.is_available():
            info["gpu_name"] = torch.cuda.get_device_name(0)
            props = torch.cuda.get_device_properties(0)
            info["gpu_total_memory_gib"] = round(props.total_memory / (1024**3), 2)
        info["cudnn_deterministic"] = bool(torch.backends.cudnn.deterministic)
        info["cudnn_benchmark"] = bool(torch.backends.cudnn.benchmark)
        info["matmul_tf32"] = bool(torch.backends.cuda.matmul.allow_tf32)
    except Exception as exc:
        info["torch_error"] = str(exc)

    for pkg in ("numpy", "pandas", "scipy", "sklearn", "transformers", "peft", "accelerate", "momentfm"):
        try:
            mod = __import__(pkg)
            info[pkg] = getattr(mod, "__version__", "unknown")
        except Exception:
            info[pkg] = None
    return info


def build_dsteg_command(
    job: dict,
    *,
    data_root: Path,
    out_dir: Path,
    source_cache_dir: Path,
    moment_model_path: Path,
) -> list[str]:
    ds = job["dataset"]
    proto = dataset_protocol(ds)
    tgt_root, tgt_files, tgt_labels = domain_paths_and_labels(ds, job["target"], data_root)
    src_root, src_files, src_labels = domain_paths_and_labels(ds, job["source"], data_root)
    extra = json.loads(job["extra_args_json"] or "{}")

    cmd = [
        sys.executable,
        str(REPO_ROOT / "run_dsteg.py"),
        "--method", job["method"],
        "--seed", str(job["seed"]),
        "--output_dir", str(out_dir),
        "--source_cache_dir", str(source_cache_dir),
        "--moment_model_name", str(moment_model_path),
        "--moment_gate_model_name", str(moment_model_path),
        "--model_comment", proto["model_comment"],
        "--root_path", str(tgt_root),
        "--data_path", tgt_files,
        "--source_root_path", str(src_root),
        "--source_data_path", src_files,
        "--features", proto["features"],
        "--target", proto["target"],
        "--enc_in", str(proto["enc_in"]),
        "--num_experts", str(proto["num_experts"]),
        "--seq_len", str(proto["seq_len"]),
        "--pred_len", str(proto["pred_len"]),
        "--stride_data", str(proto["stride_data"]),
        "--batch_size", str(proto["batch_size"]),
        "--source_domain_id", job["source"],
        "--target_domain_id", job["target"],
        "--gmm_covariance_type", proto["gmm_covariance_type"],
        "--gmm_n_init", str(proto["gmm_n_init"]),
        *SHARED_DSTEG_ARGS,
        *proto["pu_args"],
    ]
    if tgt_labels:
        cmd.extend(["--data_label_map", tgt_labels])
    if src_labels:
        cmd.extend(["--source_label_map", src_labels])

    provider = extra.get("source_hypothesis_provider", proto["source_hypothesis_provider"])
    cmd.extend(["--source_hypothesis_provider", str(provider)])
    if provider == "random_forest_physical":
        cmd.extend(proto["rf_args"])

    if extra.get("classifier_backbone") == "shared_resnet":
        cmd.extend([
            "--sdalr_source_cache_dir", str(source_cache_dir),
            "--sdalr_dataset", ds,
            "--sdalr_source_domain", job["source"],
            "--sdalr_target_domain", job["target"],
            "--sdalr_data_root", str(data_root),
        ])

    # Override/append job-specific extra args
    def _set_opt(flag: str, val):
        key = f"--{flag}"
        if key in cmd:
            cmd[cmd.index(key) + 1] = str(val)
        else:
            cmd.extend([key, str(val)])

    for k, v in sorted(extra.items()):
        if k == "source_hypothesis_provider":
            continue
        _set_opt(k, v)

    return cmd


GRAPH_METHOD_NAMES = {"dsteg"}


def job_requires_feedback_audit(job: dict) -> bool:
    return job.get("runner", "") == "dsteg"


def validate_target_metrics(
    metrics: dict, expected_test_count: int | None = None, *, require_before: bool = False,
) -> tuple[bool, str]:
    sections = ("target", "target_before_adaptation") if require_before else ("target",)
    for section in sections:
        summary = metrics.get(section)
        if not isinstance(summary, dict):
            return False, f"metrics.{section} missing"
        for field in ("accuracy", "macro_f1"):
            value = summary.get(field)
            if not isinstance(value, (int, float)) or isinstance(value, bool) or not 0.0 <= value <= 1.0:
                return False, f"metrics.{section}.{field} must be a finite score in [0, 1]"
        preds = summary.get("predictions")
        labels = summary.get("labels")
        if not isinstance(preds, list) or not isinstance(labels, list) or not preds or len(preds) != len(labels):
            return False, f"metrics.{section}: missing or mismatched predictions and labels"
        if expected_test_count is not None and len(preds) != expected_test_count:
            return False, f"metrics.{section}: test count mismatch: actual={len(preds)} expected={expected_test_count}"
    if require_before and metrics["target_before_adaptation"]["labels"] != metrics["target"]["labels"]:
        return False, "before/after test labels differ"
    return True, "ok"


def validate_run_artifacts(
    run_dir: Path,
    *,
    job: dict,
    expected_test_count: int | None,
    expected_order: dict | None,
    requires_feedback_audit: bool,
) -> tuple[bool, str]:
    metrics_path = run_dir / "metrics.json"
    if not metrics_path.is_file():
        return False, "metrics.json missing"
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    ok, reason = validate_target_metrics(
        metrics, expected_test_count, require_before=job.get("variant") in FORMAL_COMPARISON_VARIANTS,
    )
    if not ok:
        return False, reason

    extra = json.loads(job.get("extra_args_json") or "{}")
    shared_head = extra.get("classifier_backbone") == "shared_resnet"
    if shared_head or job.get("runner") == "sdalr":
        if metrics.get("target_evaluation_split") != "test":
            return False, "formal run must use the target test split"
        cache = metrics.get("shared_resnet_source_cache" if shared_head else "source_cache") or {}
        if not cache.get("digest"):
            return False, "shared SDALR source checkpoint digest missing"
    if shared_head and job["variant"] == "full_r0":
        memory = metrics.get("memory_summary") or {}
        if (memory.get("memory_policy"), memory.get("source_only_calibration"), memory.get("calibration_count")) != (
            "m1_v5", True, 0
        ):
            return False, "full_r0 requires source-only M1 memory"
    if shared_head and job["variant"] == "pf":
        matched = metrics.get("matched_pf_plus") or {}
        ok, reason = validate_target_metrics({"target": matched}, expected_test_count)
        if not ok or matched.get("labels") != metrics["target"]["labels"]:
            return False, f"invalid matched_pf_plus ({reason})"

    adapt = metrics.get("adaptation") or {}
    guard_fired = bool((adapt.get("corroboration_guard") or {}).get("fired"))

    if expected_order is not None and job.get("runner") != "derived_from_full_r0":
        manifest_order_sha = str(job.get("order_sha", "")).strip()
        expected_prefix = str(expected_order["order_sha256"])[:16]
        if manifest_order_sha and manifest_order_sha != expected_prefix:
            return False, f"manifest order_sha mismatch: {manifest_order_sha} != {expected_prefix}"
        ord_ok, ord_reason = verify_run_stream_order(
            expected_entry=expected_order,
            guard_path=run_dir / "guard.json",
            trace_path=run_dir / "adaptation_trace.jsonl",
            metrics_path=run_dir / "metrics.json",
        )
        if not ord_ok:
            return False, ord_reason

    if requires_feedback_audit:
        audit_path = run_dir / "target_feedback_audit.json"
        if not audit_path.is_file():
            return False, "target_feedback_audit.json missing"
        audit = json.loads(audit_path.read_text(encoding="utf-8"))
        audit_status = audit.get("status")
        if audit_status not in {"pass", "N/A"}:
            return False, f"audit status={audit_status} reason={audit.get('status_reason')}"
        trace_info = audit.get("trace") or {}
        if not (trace_info.get("trace_join") or {}).get("complete", False):
            return False, "audit trace_join incomplete"

        feedback_mass = float(adapt.get("feedback_mass", 0.0) or 0.0)
        wfr = audit.get("wfr_weighted")
        if guard_fired or feedback_mass <= 1e-12:
            if wfr is not None:
                return False, f"wfr_weighted must be null/N/A when zero feedback/guarded, got {wfr}"
        else:
            if wfr is None or not math.isfinite(float(wfr)):
                return False, f"wfr_weighted invalid when feedback_mass={feedback_mass}: {wfr}"
            events_csv = run_dir / "target_feedback_events.csv"
            if not events_csv.is_file() or events_csv.stat().st_size == 0:
                return False, "target_feedback_events.csv missing or empty"

        if (
            not guard_fired
            and job.get("runner") == "dsteg"
            and job.get("method") in GRAPH_METHOD_NAMES
        ):
            if not ((run_dir / "graph.json").is_file() or (run_dir / "graph.json.gz").is_file()):
                return False, "graph.json(.gz) missing"
            graph_join = (audit.get("graph") or {}).get("target_truth_join") or {}
            if not graph_join.get("complete", False):
                return False, "audit graph target_truth_join incomplete"

    return True, "ok"


def is_job_complete(
    drive_run_dir: Path, requires_feedback_audit: bool = False, *,
    job: dict | None = None, expected_test_count: int | None = None,
    expected_order: dict | None = None,
) -> bool:
    marker = drive_run_dir / "run_complete.json"
    if not marker.is_file():
        return False
    try:
        info = json.loads(marker.read_text(encoding="utf-8"))
        if info.get("status") != "done":
            return False
        hashes = info.get("artifact_sha256", {})
        if job is not None:
            if any(info.get(key) != job[key] for key in ("release_id", "run_id")):
                return False
            if not {"config.json", "metrics.json"}.issubset(hashes):
                return False
        for rel, expected_sha in hashes.items():
            f = drive_run_dir / rel
            if not f.is_file():
                return False
            if sha256_file(f) != expected_sha:
                return False
        if job is not None:
            if json.loads((drive_run_dir / "config.json").read_text(encoding="utf-8")) != job:
                return False
            if job["variant"] in FORMAL_COMPARISON_VARIANTS:
                metrics = json.loads((drive_run_dir / "metrics.json").read_text(encoding="utf-8"))
                ok, _ = validate_target_metrics(metrics, expected_test_count, require_before=True)
                if not ok:
                    return False
        if requires_feedback_audit:
            if info.get("feedback_audit_exit_code") != 0 or not {
                "audit.log", "target_feedback_audit.json", "adaptation_trace.jsonl",
            }.issubset(hashes):
                return False
            audit_path = drive_run_dir / "target_feedback_audit.json"
            if not audit_path.is_file():
                return False
            audit = json.loads(audit_path.read_text(encoding="utf-8"))
            if audit.get("status") not in {"pass", "N/A"}:
                return False
        if job is not None:
            ok, _ = validate_run_artifacts(
                drive_run_dir, job=job, expected_test_count=expected_test_count,
                expected_order=expected_order, requires_feedback_audit=requires_feedback_audit,
            )
            return ok
        return True
    except Exception:
        return False


def sync_dir_atomic(src_dir: Path, dst_dir: Path) -> dict[str, str]:
    tmp_dst = dst_dir.parent / f".{dst_dir.name}.tmp_{os.getpid()}"
    if tmp_dst.exists():
        shutil.rmtree(tmp_dst)
    shutil.copytree(src_dir, tmp_dst)
    if dst_dir.exists():
        shutil.rmtree(dst_dir)
    os.replace(tmp_dst, dst_dir)
    hashes = {}
    for f in sorted(dst_dir.rglob("*")):
        if f.is_file() and f.name != "run_complete.json":
            rel = str(f.relative_to(dst_dir)).replace("\\", "/")
            hashes[rel] = sha256_file(f)
    return hashes


def sync_source_cache_entry(local_cache_dir: Path, drive_cache_dir: Path):
    """Copy any newly created source_cache.pt files from local SSD to Drive (skip existing)."""
    if not local_cache_dir.exists():
        return
    for pt in local_cache_dir.rglob("source_cache.pt"):
        rel = pt.relative_to(local_cache_dir)
        dst = drive_cache_dir / rel
        if dst.is_file() and dst.stat().st_size == pt.stat().st_size:
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.parent / f".source_cache.tmp_{os.getpid()}"
        shutil.copy2(pt, tmp)
        os.replace(tmp, dst)


def pull_source_cache_from_drive(drive_cache_dir: Path, local_cache_dir: Path):
    if not drive_cache_dir.exists():
        return
    for pt in drive_cache_dir.rglob("source_cache.pt"):
        rel = pt.relative_to(drive_cache_dir)
        dst = local_cache_dir / rel
        if dst.is_file() and dst.stat().st_size == pt.stat().st_size:
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(pt, dst)


def run_training_logged(cmd: list[str], log_path: Path, *, interval: float = 60) -> int:
    started = time.monotonic()
    print(f"[Runner] Starting {log_path.parent.name}; details: {log_path}", flush=True)
    with log_path.open("w", encoding="utf-8") as log:
        with subprocess.Popen(
            cmd, cwd=REPO_ROOT, env={**os.environ, "PYTHONUNBUFFERED": "1"},
            stdout=log, stderr=subprocess.STDOUT,
        ) as child:
            while True:
                try:
                    return child.wait(timeout=interval)
                except subprocess.TimeoutExpired:
                    age = int(time.monotonic() - started)
                    print(f"[Runner] {log_path.parent.name} still running ({age}s); "
                          f"stdout.log: {log_path.stat().st_size} bytes", flush=True)


def run_single_job(
    job: dict,
    *,
    data_root: Path,
    work_root: Path,
    drive_completed_root: Path,
    local_source_cache: Path,
    drive_source_cache: Path,
    moment_model_path: Path,
    splits_summary: dict,
    target_orders: dict | None,
    versions_info: dict,
) -> str:
    run_id = job["run_id"]
    drive_run_dir = drive_completed_root / run_id
    requires_audit = job_requires_feedback_audit(job)
    expected_test = (
        splits_summary.get("window_counts", {})
        .get(job["dataset"], {})
        .get(job["target"], {})
        .get("test")
    )
    expected_order = None
    if target_orders is not None:
        order_key = f"{job['dataset']}|{job['target']}|{int(job['seed'])}"
        expected_order = target_orders[order_key]
    if is_job_complete(
        drive_run_dir, requires_feedback_audit=requires_audit, job=job,
        expected_test_count=expected_test, expected_order=expected_order,
    ):
        return "skipped_done"

    local_run_dir = work_root / "runs" / run_id
    if local_run_dir.exists():
        shutil.rmtree(local_run_dir)
    local_run_dir.mkdir(parents=True, exist_ok=True)

    runner = job["runner"]

    # Record config & versions upfront
    (local_run_dir / "config.json").write_text(json.dumps(job, indent=2, ensure_ascii=False), encoding="utf-8")
    (local_run_dir / "versions.json").write_text(json.dumps(versions_info, indent=2, ensure_ascii=False), encoding="utf-8")

    started = time.monotonic()

    if runner == "sdalr":
        extra = json.loads(job["extra_args_json"] or "{}")
        cmd = [
            sys.executable,
            str(REPO_ROOT / "colab" / "run_sdalr.py"),
            "--protocol_mode", extra.get("protocol_mode", "stream"),
            "--dataset", job["dataset"],
            "--source", job["source"],
            "--target", job["target"],
            "--seed", str(job["seed"]),
            "--output_dir", str(local_run_dir),
            "--data_root", str(data_root),
            "--source_cache_dir", str(local_source_cache),
        ]
        for option in ("source_epochs", "target_epochs", "batch_size"):
            if option in extra:
                cmd.extend([f"--{option}", str(extra[option])])
    else:
        cmd = build_dsteg_command(
            job,
            data_root=data_root,
            out_dir=local_run_dir,
            source_cache_dir=local_source_cache,
            moment_model_path=moment_model_path,
        )

    (local_run_dir / "command.txt").write_text(" ".join(cmd), encoding="utf-8")
    exit_code = run_training_logged(cmd, local_run_dir / "stdout.log")
    elapsed = round(time.monotonic() - started, 2)
    # Atomic checkpoint files can be kept even when target adaptation fails.
    sync_source_cache_entry(local_source_cache, drive_source_cache)
    if exit_code != 0:
        # Preserve failure logs on Drive under failed/
        failed_dir = drive_completed_root.parent / "failed" / run_id
        sync_dir_atomic(local_run_dir, failed_dir)
        return f"failed_exit_{exit_code}"

    audit_exit_code = None
    # Run strict offline target-feedback audit for feedback methods.
    if requires_audit:
        audit_cmd = [
            sys.executable,
            str(REPO_ROOT / "scripts" / "paper_experiments" / "audit_target_feedback.py"),
            "--run_dir", str(local_run_dir),
            "--strict",
        ]
        audit_proc = subprocess.run(
            audit_cmd,
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        (local_run_dir / "audit.log").write_text(
            (audit_proc.stdout or "") + "\n" + (audit_proc.stderr or ""),
            encoding="utf-8",
        )
        audit_exit_code = audit_proc.returncode
        if audit_exit_code != 0:
            failed_dir = drive_completed_root.parent / "failed" / run_id
            sync_dir_atomic(local_run_dir, failed_dir)
            return f"failed_audit_exit_{audit_proc.returncode}"

    ok, reason = validate_run_artifacts(
        local_run_dir,
        job=job,
        expected_test_count=expected_test,
        expected_order=expected_order,
        requires_feedback_audit=requires_audit,
    )
    if not ok:
        failed_dir = drive_completed_root.parent / "failed" / run_id
        sync_dir_atomic(local_run_dir, failed_dir)
        return f"failed_validation:{reason}"

    # Sync the run bundle atomically and write its completion marker last.
    hashes = sync_dir_atomic(local_run_dir, drive_run_dir)
    marker = {
        "run_id": run_id,
        "release_id": job["release_id"],
        "status": "done",
        "elapsed_sec": elapsed,
        "gpu_name": versions_info.get("gpu_name"),
        "artifact_sha256": hashes,
        "feedback_audit_exit_code": audit_exit_code,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }
    pending_marker = drive_run_dir / ".run_complete.json.tmp"
    pending_marker.write_text(json.dumps(marker, indent=2), encoding="utf-8")
    os.replace(pending_marker, drive_run_dir / "run_complete.json")
    return f"done ({elapsed}s)"


def filter_jobs(rows: list[dict], args) -> list[dict]:
    t6_set = set(T6_TASKS) if getattr(args, "t6_only", False) else None
    selected = []
    for r in rows:
        if t6_set is not None and (r["dataset"], r["source"], r["target"]) not in t6_set:
            continue
        if args.priority and r["priority"] not in set(args.priority.split(",")):
            continue
        if args.block and r["block"] not in set(args.block.split(",")):
            continue
        if args.dataset and r["dataset"] not in set(args.dataset.split(",")):
            continue
        if args.source and r["source"] not in set(args.source.split(",")):
            continue
        if args.target and r["target"] not in set(args.target.split(",")):
            continue
        if args.method and r["method"] not in set(args.method.split(",")):
            continue
        if args.variant and r["variant"] not in set(args.variant.split(",")):
            continue
        if args.seed and str(r["seed"]) not in set(args.seed.split(",")):
            continue
        selected.append(r)

    # Sort by (dataset, source, seed, runner_order, target, variant) so same source cache
    # is trained once and paired PF / DSTEG run back-to-back on the same GPU.
    runner_rank = {"dsteg": 0, "sdalr": 1}
    selected.sort(
        key=lambda r: (
            r["dataset"],
            r["source"],
            int(r["seed"]),
            runner_rank.get(r["runner"], 9),
            r["target"],
            r["variant"],
        )
    )

    if args.shard:
        idx_str, total_str = args.shard.split("/")
        shard_idx, shard_total = int(idx_str), int(total_str)
        # Shard by (dataset, source, seed) group so source caches aren't duplicated across shards
        groups = sorted({(r["dataset"], r["source"], int(r["seed"])) for r in selected})
        kept_groups = {g for i, g in enumerate(groups) if (i % shard_total) == shard_idx}
        selected = [r for r in selected if (r["dataset"], r["source"], int(r["seed"])) in kept_groups]

    if args.limit and args.limit > 0:
        selected = selected[: args.limit]
    return selected


def main():
    parser = argparse.ArgumentParser(description="Colab/Linux job runner for Neurocomputing DSTEG.")
    parser.add_argument("--manifest", required=True, help="Path to jobs.csv or jobs_opt.csv")
    parser.add_argument("--splits_summary", required=True, help="Path to splits_summary.json")
    parser.add_argument("--target_orders", default="", help="Optional path to target_orders.json (defaults to sibling of manifest)")
    parser.add_argument("--data_root", required=True, help="Local extracted inputs root (contains dataset/ and pretrained/)")
    parser.add_argument("--work_root", required=True, help="Fast local working root (e.g. /content/work)")
    parser.add_argument("--drive_artifacts", required=True, help="Drive artifacts/<release_id> directory")
    parser.add_argument("--drive_completed", required=True, help="Drive completed/<release_id> directory")
    parser.add_argument("--priority", default="", help="Comma-separated priorities, e.g. P0 or OPT_T6")
    parser.add_argument("--block", default="", help="Comma-separated blocks, e.g. A,B")
    parser.add_argument("--dataset", default="", help="Comma-separated datasets: cwru,pu,kaist")
    parser.add_argument("--source", default="")
    parser.add_argument("--target", default="")
    parser.add_argument("--method", default="")
    parser.add_argument("--variant", default="")
    parser.add_argument("--seed", default="")
    parser.add_argument("--t6_only", action="store_true", help="Filter to the 6 representative T6 tasks for small-scope tests")
    parser.add_argument("--shard", default="", help="Group shard i/N (0-indexed), e.g. 0/4")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--dry_run", action="store_true")
    parser.add_argument("--max_consecutive_failures", type=int, default=3)
    args = parser.parse_args()

    with Path(args.manifest).open("r", encoding="utf-8") as f:
        all_rows = list(csv.DictReader(f))

    selected = filter_jobs(all_rows, args)
    print(f"[Runner] Matched {len(selected)} jobs from {args.manifest}")
    if args.dry_run:
        for i, r in enumerate(selected[:30], 1):
            print(f"  {i:3d}. [{r['priority']}/{r['block']}] {r['dataset']} {r['source']}->{r['target']} {r['variant']} s{r['seed']} ({r['runner']})")
        if len(selected) > 30:
            print(f"  ... ({len(selected) - 30} more)")
        return

    splits_summary = json.loads(Path(args.splits_summary).read_text(encoding="utf-8"))
    orders_path = Path(args.target_orders) if args.target_orders else (Path(args.manifest).parent / "target_orders.json")
    if not orders_path.is_file():
        raise FileNotFoundError(f"Frozen target_orders.json not found at {orders_path}")
    target_orders = json.loads(orders_path.read_text(encoding="utf-8"))["orders"]
    versions_info = collect_versions_info()
    print(f"[Runner] Environment: gpu={versions_info.get('gpu_name')} torch={versions_info.get('torch')}")

    work_root = Path(args.work_root)
    local_source_cache = work_root / "source_cache"
    drive_source_cache = Path(args.drive_artifacts)
    drive_completed = Path(args.drive_completed)
    drive_completed.mkdir(parents=True, exist_ok=True)
    drive_source_cache.mkdir(parents=True, exist_ok=True)
    local_source_cache.mkdir(parents=True, exist_ok=True)

    print("[Runner] Pulling existing source_cache entries from Drive to local SSD...")
    pull_source_cache_from_drive(drive_source_cache, local_source_cache)

    moment_model_path = Path(args.data_root) / "pretrained" / "MOMENT-1-small"
    if not (moment_model_path / "model.safetensors").is_file():
        raise FileNotFoundError(f"MOMENT-1-small weights missing at {moment_model_path}")

    consecutive_failures = 0
    for idx, job in enumerate(selected, 1):
        status = run_single_job(
            job,
            data_root=Path(args.data_root),
            work_root=work_root,
            drive_completed_root=drive_completed,
            local_source_cache=local_source_cache,
            drive_source_cache=drive_source_cache,
            moment_model_path=moment_model_path,
            splits_summary=splits_summary,
            target_orders=target_orders,
            versions_info=versions_info,
        )
        print(f"[{idx}/{len(selected)}] {job['run_id']}: {status}", flush=True)
        if status.startswith("failed"):
            consecutive_failures += 1
            if consecutive_failures >= args.max_consecutive_failures:
                print(f"[Runner] Stopping after {consecutive_failures} consecutive failures.")
                sys.exit(1)
        else:
            consecutive_failures = 0


if __name__ == "__main__":
    main()
