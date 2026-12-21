"""Export 4-method formal comparison tables and progress status.

Publishes the grouped DSTEG / PF / SDALR comparison only after all 360 planned
runs pass (T30 x 3 seeds x 4 methods, each with its own before/after scores).
Before that gate opens, writes progress_status.json and verified all_runs_flat.csv only.
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from colab.protocol_config import FORMAL_COMPARISON_VARIANTS, RELEASE_ID, SEEDS, all_t30_tasks
from colab.run_jobs import is_job_complete, job_requires_feedback_audit, sha256_file, validate_target_metrics


T30_TASKS = tuple(all_t30_tasks())
DATASETS = tuple(dict.fromkeys(ds for ds, _, _ in T30_TASKS))
T30_CELLS = tuple((*task, seed) for task in T30_TASKS for seed in SEEDS)
T30_CELL_SET = set(T30_CELLS)
FORMAL_PROTOCOLS = {
    "full_r0": ("DSTEG (Full-R0)", "single_pass", 1, "sequential_after_startup"),
    "pf": ("Protected Feedback (PF)", "single_pass", 1, "sequential_after_startup"),
    "sdalr_stream": ("SDALR (single-pass reimplementation)", "single_pass", 1, "current_minibatch"),
    "sdalr_native": ("SDALR (native-budget reimplementation)", "offline_multi_pass", 20, "full_unlabeled_adaptation_split"),
}
TABLE_OUTPUTS = (
    "main_summary.csv",
    "formal_task_comparison.csv",
    "kaist_2to0_sensitivity.csv",
    "negative_transfer_summary.csv",
)


def _mean(vals: list[float]) -> float | None:
    return float(statistics.fmean(vals)) if vals else None


def _cell_key(row: dict) -> tuple[str, str, str, int]:
    return row["dataset"], row["source"], row["target"], int(row["seed"])


def _read_frozen_jobs(path: Path) -> list[dict]:
    expected_sha = path.with_suffix(".sha256").read_text(encoding="utf-8").split()[0]
    if sha256_file(path) != expected_sha:
        raise ValueError(f"Frozen manifest checksum mismatch: {path}")
    with path.open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if any(row["release_id"] != RELEASE_ID for row in rows):
        raise ValueError(f"{path} does not belong to release {RELEASE_ID}")
    return rows


def _read_verified_json(run_dir: Path, marker: dict, filename: str) -> dict:
    path = run_dir / filename
    sha = (marker.get("artifact_sha256") or {}).get(filename)
    if not sha or sha256_file(path) != sha:
        raise ValueError(f"{filename} missing from completion hashes or checksum mismatch")
    return json.loads(path.read_text(encoding="utf-8"))


def _optional_pct(value) -> float | None:
    if isinstance(value, (int, float)) and not isinstance(value, bool) and 0 <= value <= 1:
        return float(value) * 100.0
    return None


def _load_completed_runs(
    jobs: list[dict], completed_dir: Path, test_counts: dict,
) -> tuple[list[dict], dict, dict]:
    flat_rows: list[dict] = []
    status_counts = defaultdict(lambda: defaultdict(int))
    incomplete_list: list[dict] = []
    status_by_run = {}

    for job in jobs:
        run_id = job["run_id"]
        run_dir = completed_dir / run_id
        marker_path = run_dir / "run_complete.json"
        reason = ""
        try:
            if marker_path.is_file():
                marker = json.loads(marker_path.read_text(encoding="utf-8"))
                st = marker.get("status", "unknown")
                if st == "done":
                    if marker.get("run_id") != run_id or marker.get("release_id") != RELEASE_ID:
                        raise ValueError("completion marker does not match release/run ID")
                    if _read_verified_json(run_dir, marker, "config.json") != job:
                        raise ValueError("recorded config does not match the frozen job")
                    metrics = _read_verified_json(run_dir, marker, "metrics.json")
                    require_before = job["variant"] in FORMAL_COMPARISON_VARIANTS
                    expected_count = test_counts[job["dataset"]][job["target"]]["test"]
                    ok, error = validate_target_metrics(metrics, int(expected_count), require_before=require_before)
                    if not ok:
                        raise ValueError(error)
                    if job_requires_feedback_audit(job) and not is_job_complete(
                        run_dir, requires_feedback_audit=True, job=job, expected_test_count=int(expected_count),
                    ):
                        raise ValueError("feedback audit or artifacts failed completion verification")
                    audit_path = run_dir / "target_feedback_audit.json"
                    audit = (
                        _read_verified_json(run_dir, marker, audit_path.name)
                        if audit_path.name in marker["artifact_sha256"] else {}
                    )
            else:
                st = "failed" if (completed_dir.parent / "failed" / run_id).is_dir() else "pending"
        except (OSError, ValueError, AttributeError, KeyError, TypeError) as exc:
            st, reason = "invalid", str(exc)
        status_counts[job["priority"]][st] += 1
        status_by_run[run_id] = {"status": st, **({"reason": reason} if reason else {})}
        if st != "done":
            incomplete_list.append({"run_id": run_id, "priority": job["priority"], "block": job["block"], **status_by_run[run_id]})
            continue

        tgt = metrics["target"]
        before = metrics.get("target_before_adaptation") or {}
        adapt = metrics.get("adaptation") or {}

        acc = float(tgt["accuracy"]) * 100.0
        f1 = float(tgt["macro_f1"]) * 100.0
        before_acc = _optional_pct(before.get("accuracy"))
        before_f1 = _optional_pct(before.get("macro_f1"))
        recalls = tgt.get("per_class_recall") or []
        normal_recall = float(recalls[0]) * 100.0 if recalls else None

        flat_rows.append(
            {
                "release_id": job["release_id"],
                "priority": job["priority"],
                "block": job["block"],
                "dataset": job["dataset"],
                "source": job["source"],
                "target": job["target"],
                "task": f"{job['dataset']}:{job['source']}->{job['target']}",
                "method": job["method"],
                "variant": job["variant"],
                "seed": int(job["seed"]),
                "run_id": job["run_id"],
                "accuracy_pct": acc,
                "macro_f1_pct": f1,
                "before_accuracy_pct": before_acc,
                "before_macro_f1_pct": before_f1,
                "delta_acc_pp": (acc - before_acc) if before_acc is not None else None,
                "delta_macro_f1_pp": (f1 - before_f1) if before_f1 is not None else None,
                "normal_recall_pct": normal_recall,
                "per_class_recall_json": json.dumps([round(r * 100.0, 4) for r in recalls]),
                "wfr_weighted_pct": (
                    float(audit["wfr_weighted"]) * 100.0
                    if audit.get("wfr_weighted") is not None
                    else None
                ),
                "step_weighted_wfr_pct": (
                    float(audit["step_weighted_wfr"]) * 100.0
                    if audit.get("step_weighted_wfr") is not None
                    else None
                ),
                "feedback_mass": adapt.get("feedback_mass"),
                "accepted_events": adapt.get("accepted_events"),
                "update_steps": adapt.get("update_steps"),
                "param_delta_norm_mean": adapt.get("param_delta_norm_mean"),
                "param_delta_norm_sum": adapt.get("param_delta_norm_sum"),
                "net_param_displacement": adapt.get("net_param_displacement"),
                "guard_fired": (adapt.get("corroboration_guard") or {}).get("fired"),
                "gpu_name": marker.get("gpu_name"),
                "elapsed_sec": marker.get("elapsed_sec"),
            }
        )

    progress = {
        "counts_by_priority": {k: dict(v) for k, v in sorted(status_counts.items())},
        "completed_rows": len(flat_rows),
        "incomplete_count": len(incomplete_list),
        "incomplete_sample": incomplete_list[:50],
    }
    return flat_rows, progress, status_by_run


def _formal_comparison_status(main_jobs: list[dict], status_by_run: dict) -> dict:
    manifest_cells = defaultdict(list)
    for job in main_jobs:
        if job["variant"] in FORMAL_COMPARISON_VARIANTS:
            manifest_cells[job["variant"], _cell_key(job)].append(job)

    by_variant = {}
    for variant in FORMAL_COMPARISON_VARIANTS:
        missing = []
        complete = 0
        for cell in T30_CELLS:
            jobs = manifest_cells.get((variant, cell), [])
            if len(jobs) == 0:
                status = {"status": "not_scheduled"}
            elif len(jobs) > 1:
                status = {"status": "duplicate_manifest_cell"}
            elif jobs[0]["priority"] != "P0":
                status = {"status": "wrong_priority"}
            else:
                run_id = jobs[0]["run_id"]
                status = {"run_id": run_id, **status_by_run[run_id]}
            if status["status"] == "done":
                complete += 1
            else:
                ds, source, target, seed = cell
                missing.append({"dataset": ds, "source": source, "target": target, "seed": seed, **status})
        unexpected = [
            list(cell) for method, cell in manifest_cells if method == variant and cell not in T30_CELL_SET
        ]
        by_variant[variant] = {
            "completed": complete, "required": len(T30_CELLS), "missing_or_invalid": missing,
            "unexpected_cells": unexpected,
        }
    return {
        "grid_complete": all(not v["missing_or_invalid"] and not v["unexpected_cells"] for v in by_variant.values()),
        "tasks": len(T30_TASKS), "seeds": list(SEEDS),
        "required_total": len(T30_CELLS) * len(FORMAL_COMPARISON_VARIANTS), "by_variant": by_variant,
    }


def _formal_comparison_rows(complete_t30: dict[str, list[dict]]) -> tuple[list[dict], list[dict], list[dict]]:
    paired = {
        variant: {_cell_key(row): row for row in complete_t30[variant]}
        for variant in FORMAL_COMPARISON_VARIANTS
    }
    ds_cells = {ds: [cell for cell in T30_CELLS if cell[0] == ds] for ds in DATASETS}

    def compare(header: dict, strata: list) -> list[dict]:
        def aggregate(variant: str, metric: str, seed: int | None = None) -> float:
            return statistics.fmean(
                statistics.fmean(paired[variant][cell][metric] for cell in stratum if seed is None or cell[-1] == seed)
                for stratum in strata
            )

        runs = sum(len(stratum) for stratum in strata)
        dsteg_acc = aggregate("full_r0", "accuracy_pct")
        dsteg_f1 = aggregate("full_r0", "macro_f1_pct")
        dsteg_seed_acc = [aggregate("full_r0", "accuracy_pct", seed) for seed in SEEDS]
        result = []
        for variant in FORMAL_COMPARISON_VARIANTS:
            label, protocol, budget, access = FORMAL_PROTOCOLS[variant]
            before_acc = aggregate(variant, "before_accuracy_pct")
            after_acc = aggregate(variant, "accuracy_pct")
            before_f1 = aggregate(variant, "before_macro_f1_pct")
            after_f1 = aggregate(variant, "macro_f1_pct")
            seed_acc = [aggregate(variant, "accuracy_pct", seed) for seed in SEEDS]
            result.append({
                "release_id": RELEASE_ID, **header,
                "variant": variant, "method": label, "protocol_group": protocol,
                "target_update_pass_budget": budget, "target_access": access,
                "tasks": runs // len(SEEDS), "seeds_per_task": len(SEEDS), "runs": runs,
                "before_accuracy_pct": before_acc, "after_accuracy_pct": after_acc,
                "adaptation_accuracy_delta_pp": after_acc - before_acc,
                "after_accuracy_seed_sd_pp": statistics.stdev(seed_acc),
                "before_macro_f1_pct": before_f1, "after_macro_f1_pct": after_f1,
                "adaptation_macro_f1_delta_pp": after_f1 - before_f1,
                "dsteg_minus_method_accuracy_pp": dsteg_acc - after_acc,
                "dsteg_minus_method_accuracy_seed_sd_pp": statistics.stdev(a - b for a, b in zip(dsteg_seed_acc, seed_acc)),
                "dsteg_minus_method_macro_f1_pp": dsteg_f1 - after_f1,
            })
        return result

    summary = [row for ds in DATASETS for row in compare({"scope": ds}, [ds_cells[ds]])]
    summary.extend(compare({"scope": "three_datasets_equal"}, list(ds_cells.values())))
    summary.extend(compare({"scope": "all_30_tasks_equal"}, [T30_CELLS]))
    task_rows = [
        row for ds, source, target in T30_TASKS
        for row in compare({"dataset": ds, "source": source, "target": target}, [
            [(ds, source, target, seed) for seed in SEEDS]
        ])
    ]
    no_k20 = [cell for cell in ds_cells["kaist"] if cell[:3] != ("kaist", "2Nm", "0Nm")]
    sensitivity = compare({"scope": "kaist_without_2_to_0"}, [no_k20])
    sensitivity.extend(compare({"scope": "three_datasets_equal_without_kaist_2_to_0"}, [
        ds_cells["cwru"], ds_cells["pu"], no_k20,
    ]))
    return summary, task_rows, sensitivity


def _write_csv(path: Path, rows: list[dict]):
    if not rows:
        return
    fieldnames = list(rows[0].keys())
    with path.open("w", encoding="utf-8", newline="\n") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Export 4-method comparison tables from completed Colab runs.")
    parser.add_argument("--release_dir", required=True)
    parser.add_argument("--completed_dir", required=True)
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--progress_only", action="store_true", help="Withhold formal tables when release validation fails.")
    args = parser.parse_args(argv)

    release_dir = Path(args.release_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    for name in TABLE_OUTPUTS:
        (out_dir / name).unlink(missing_ok=True)
    main_jobs = _read_frozen_jobs(release_dir / "jobs.csv")
    if len({job["run_id"] for job in main_jobs}) != len(main_jobs):
        raise ValueError("Duplicate run IDs in frozen manifest")
    splits = json.loads((release_dir / "splits_summary.json").read_text(encoding="utf-8"))
    flat_rows, progress, status_by_run = _load_completed_runs(
        main_jobs, Path(args.completed_dir), splits["window_counts"],
    )
    formal = _formal_comparison_status(main_jobs, status_by_run)
    formal["tables_ready"] = formal["grid_complete"] and not args.progress_only
    if args.progress_only:
        formal["withheld_by"] = "release_validation"
    progress["release_id"] = RELEASE_ID
    progress["formal_comparison"] = formal
    (out_dir / "progress_status.json").write_text(json.dumps(progress, indent=2, ensure_ascii=False), encoding="utf-8")
    raw_path = out_dir / "all_runs_flat.csv"
    if flat_rows:
        _write_csv(raw_path, flat_rows)
    else:
        raw_path.unlink(missing_ok=True)
    for variant, state in formal["by_variant"].items():
        print(f"[Formal] {variant}: {state['completed']}/{state['required']} verified runs")
    if not formal["tables_ready"]:
        print(f"[Export] Formal comparisons withheld. Check {out_dir / 'progress_status.json'}")
        return

    by_variant: dict[str, list[dict]] = defaultdict(list)
    for r in flat_rows:
        by_variant[r["variant"]].append(r)
    complete_t30 = {
        variant: rows for variant, rows in by_variant.items()
        if len(rows) == len(T30_CELLS) and {_cell_key(row) for row in rows} == T30_CELL_SET
    }

    main_rows, task_rows, sensitivity = _formal_comparison_rows(complete_t30)
    _write_csv(out_dir / "main_summary.csv", main_rows)
    _write_csv(out_dir / "formal_task_comparison.csv", task_rows)
    _write_csv(out_dir / "kaist_2to0_sensitivity.csv", sensitivity)

    nt_rows = []
    for variant in FORMAL_COMPARISON_VARIANTS:
        vrows = complete_t30[variant]
        if any(r["delta_acc_pp"] is None for r in vrows):
            continue
        for ds in (*DATASETS, "ALL"):
            sub = [r for r in vrows if ds == "ALL" or r["dataset"] == ds]
            deltas = [r["delta_acc_pp"] for r in sub]
            nt_rows.append(
                {
                    "variant": variant,
                    "dataset": ds,
                    "runs": len(sub),
                    "drop_lt_0pp": sum(1 for d in deltas if d < 0.0),
                    "drop_lt_1pp": sum(1 for d in deltas if d < -1.0),
                    "drop_lt_3pp": sum(1 for d in deltas if d < -3.0),
                    "drop_lt_5pp": sum(1 for d in deltas if d < -5.0),
                    "worst_delta_pp": min(deltas),
                    "mean_delta_pp": _mean(deltas),
                }
            )
    _write_csv(out_dir / "negative_transfer_summary.csv", nt_rows)

    print(f"[Export] Wrote 4-method comparison tables to {out_dir}")
    print(f"  Completed runs: {progress['completed_rows']}, Incomplete: {progress['incomplete_count']}")


if __name__ == "__main__":
    main()
