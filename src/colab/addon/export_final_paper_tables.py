"""Merge read-only r20261212_v5 (360) and r20261214_v5_addon (642) into all final paper CSVs."""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import sys
from collections import defaultdict
from pathlib import Path

from scipy.stats import wilcoxon

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from colab.addon.addon_config import (
    ABLATION_SPECS,
    ADDON_RELEASE_ID,
    ADDON_SEEDS,
    BASELINE_VARIANTS,
    REPRESENTATIVE_3X3_TASKS,
    SENSITIVITY_SPECS,
    atomic_write_json,
)
from colab.addon.run_addon_jobs import is_addon_job_complete, read_frozen_addon_manifest
from colab.protocol_config import FORMAL_COMPARISON_VARIANTS, all_t30_tasks

T30_TASKS = tuple(all_t30_tasks())
DATASETS = ("cwru", "pu", "kaist")
T30_CELLS = tuple((*task, int(seed)) for task in T30_TASKS for seed in ADDON_SEEDS)

FINAL_TABLE_NAMES = (
    "table3_overall_comparison.csv",
    "table4_ablation_3x3.csv",
    "table5_feedback_and_memory_audit.csv",
    "table6_sensitivity_3x3.csv",
    "table7_latency_and_resources.csv",
    "table_negative_transfer_all_methods.csv",
    "table_evidence_chain_examples.csv",
)

METHOD_PROTOCOLS = {
    "source_rf": ("Source-RF (H_s)", "source_only", 0, "none", False),
    "source_only": ("Source-only (ResNet)", "source_only", 0, "none", False),
    "conf_only": ("Conf-only", "single_pass", 1, "event_by_event", False),
    "dann_style": ("DANN-style", "single_pass", 1, "minibatch_with_source", True),
    "cdan_style": ("CDAN-style", "single_pass", 1, "minibatch_with_source", True),
    "shot_style": ("SHOT-style", "single_pass", 1, "minibatch_with_source_proto", False),
    "tent_style": ("Tent-style", "single_pass", 1, "minibatch", False),
    "acp_style": ("ACP-style", "single_pass", 1, "event_by_event", False),
    "pf": ("PF", "single_pass", 1, "event_by_event", False),
    "sdalr_stream": ("SDALR (single-pass)", "single_pass", 1, "minibatch", False),
    "sdalr_native": ("SDALR (20-epoch)", "offline_multi_pass", 20, "full_unlabeled_split", False),
    "full_r0": ("DSTEG (Proposed)", "single_pass", 1, "event_by_event", False),
}


def _mean(vals: list[float]) -> float | None:
    return float(statistics.fmean(vals)) if vals else None


def _stdev(vals: list[float]) -> float:
    return float(statistics.stdev(vals)) if len(vals) >= 2 else 0.0


def _write_csv(path: Path, rows: list[dict], *, fieldnames: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        if fieldnames:
            with path.open("w", encoding="utf-8", newline="\n") as f:
                csv.DictWriter(f, fieldnames=fieldnames).writeheader()
        return
    cols = fieldnames or list(rows[0].keys())
    with path.open("w", encoding="utf-8", newline="\n") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)


def _load_v5_runs(v5_completed_dir: Path) -> dict[tuple[str, str, str, str, int], dict]:
    records = {}
    for rd in sorted(v5_completed_dir.iterdir()):
        if not rd.is_dir():
            continue
        rc_p = rd / "run_complete.json"
        cfg_p = rd / "config.json"
        met_p = rd / "metrics.json"
        if not (rc_p.is_file() and cfg_p.is_file() and met_p.is_file()):
            continue
        rc = json.loads(rc_p.read_text(encoding="utf-8"))
        if rc.get("status") != "done":
            continue
        cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
        met = json.loads(met_p.read_text(encoding="utf-8"))
        aud_p = rd / "target_feedback_audit.json"
        aud = json.loads(aud_p.read_text(encoding="utf-8")) if aud_p.is_file() else {}
        key = (cfg["variant"], cfg["dataset"], cfg["source"], cfg["target"], int(cfg["seed"]))
        records[key] = {"dir": rd, "config": cfg, "metrics": met, "audit": aud}
    return records


def _wilcoxon_p(a_vals: list[float], b_vals: list[float]) -> float | None:
    diffs = [a - b for a, b in zip(a_vals, b_vals, strict=True) if abs(a - b) > 1e-12]
    if not diffs:
        return 1.0
    _, p = wilcoxon(diffs)
    return float(p)


def export_tables(
    *,
    release_dir: Path,
    v5_completed_dir: Path,
    addon_completed_dir: Path,
    out_dir: Path,
    progress_only: bool = False,
) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    jobs = read_frozen_addon_manifest(release_dir / "addon_jobs.csv")
    splits_sum = json.loads((release_dir / "splits_summary.json").read_text(encoding="utf-8"))
    test_counts = splits_sum["window_counts"]

    # Clear previous final CSVs when withholding tables
    for fname in FINAL_TABLE_NAMES:
        (out_dir / fname).unlink(missing_ok=True)

    # Load addon runs by stage
    addon_by_stage: dict[str, dict] = defaultdict(dict)
    stage_status = defaultdict(lambda: {"done": 0, "required": 0})
    incomplete = []
    for job in jobs:
        st = job["stage"]
        stage_status[st]["required"] += 1
        rdir = addon_completed_dir / job["run_id"]
        exp_n = int(test_counts[job["dataset"]][job["target"]]["test"])
        ok, reason = is_addon_job_complete(rdir, job=job, expected_test_count=exp_n, require_equiv=True)
        if not ok:
            incomplete.append({"run_id": job["run_id"], "stage": st, "reason": reason})
            continue
        stage_status[st]["done"] += 1
        key = (job["variant"], job["dataset"], job["source"], job["target"], int(job["seed"]))
        if st in ("source_rf", "baselines"):
            addon_by_stage[st][key] = json.loads((rdir / "metrics.json").read_text(encoding="utf-8"))
        elif st == "ablation_3x3":
            addon_by_stage[st][key] = {
                "ablation": json.loads((rdir / "ablation_3x3_metrics.json").read_text(encoding="utf-8")),
                "sensitivity": json.loads((rdir / "sensitivity_3x3_metrics.json").read_text(encoding="utf-8")),
                "equiv": json.loads((rdir / "equivalence_check.json").read_text(encoding="utf-8")),
            }
        elif st == "benchmark":
            addon_by_stage[st][key] = json.loads((rdir / "benchmark_metrics.json").read_text(encoding="utf-8"))

    v5_runs = _load_v5_runs(v5_completed_dir)
    v5_count = sum(1 for var in FORMAL_COMPARISON_VARIANTS for ds, s, t, seed in T30_CELLS if (var, ds, s, t, seed) in v5_runs)
    all_ready = (not progress_only) and (len(incomplete) == 0) and (v5_count == 360)

    status = {
        "release_id": ADDON_RELEASE_ID,
        "v5_completed_verified": v5_count,
        "v5_required": 360,
        "addon_done": sum(v["done"] for v in stage_status.values()),
        "addon_required": len(jobs),
        "by_stage": {k: dict(v) for k, v in stage_status.items()},
        "tables_ready": bool(all_ready),
        "incomplete_sample": incomplete[:30],
    }
    atomic_write_json(out_dir / "addon_progress_status.json", status)
    if not all_ready:
        print(f"[Export] Formal tables withheld ({status['addon_done']}/{status['addon_required']} addon, {v5_count}/360 v5)", flush=True)
        return status

    # Build unified per-method (dataset, src, tgt, seed) table for all 12 methods in Table 3
    per_method: dict[str, dict[tuple[str, str, str, int], dict]] = defaultdict(dict)
    for ds, src, tgt, seed in T30_CELLS:
        # From v5
        for var in FORMAL_COMPARISON_VARIANTS:
            rec = v5_runs[(var, ds, src, tgt, seed)]
            met = rec["metrics"]
            aud = rec["audit"]
            tgt_m = met["target"]
            pre_m = met["target_before_adaptation"]
            per_method[var][(ds, src, tgt, seed)] = {
                "before_acc": float(pre_m["accuracy"]) * 100.0,
                "after_acc": float(tgt_m["accuracy"]) * 100.0,
                "before_f1": float(pre_m["macro_f1"]) * 100.0,
                "after_f1": float(tgt_m["macro_f1"]) * 100.0,
                "wfr_w": float(aud["wfr_weighted"]) * 100.0 if aud.get("wfr_weighted") is not None else None,
                "efa_w": float(aud["efa"]) * 100.0 if aud.get("efa") is not None else None,
                "feedback_mass": met.get("adaptation", {}).get("feedback_mass"),
                "accepted_events": met.get("adaptation", {}).get("accepted_events"),
                "events": met.get("adaptation", {}).get("events"),
            }
            if var == "full_r0":
                per_method["source_only"][(ds, src, tgt, seed)] = {
                    "before_acc": float(pre_m["accuracy"]) * 100.0,
                    "after_acc": float(pre_m["accuracy"]) * 100.0,
                    "before_f1": float(pre_m["macro_f1"]) * 100.0,
                    "after_f1": float(pre_m["macro_f1"]) * 100.0,
                    "wfr_w": None, "efa_w": None, "feedback_mass": 0.0, "accepted_events": 0, "events": 0,
                }
        # From source_rf
        rf_met = addon_by_stage["source_rf"][("source_rf", ds, src, tgt, seed)]["target"]
        per_method["source_rf"][(ds, src, tgt, seed)] = {
            "before_acc": float(rf_met["accuracy"]) * 100.0,
            "after_acc": float(rf_met["accuracy"]) * 100.0,
            "before_f1": float(rf_met["macro_f1"]) * 100.0,
            "after_f1": float(rf_met["macro_f1"]) * 100.0,
            "wfr_w": None, "efa_w": None, "feedback_mass": 0.0, "accepted_events": 0, "events": 0,
        }
        # From 6 ResNet baselines
        for bvar in BASELINE_VARIANTS:
            bm = addon_by_stage["baselines"][(bvar, ds, src, tgt, seed)]
            b_pre = bm["target_before_adaptation"]
            b_tgt = bm["target"]
            b_ad = bm.get("adaptation") or {}
            per_method[bvar][(ds, src, tgt, seed)] = {
                "before_acc": float(b_pre["accuracy"]) * 100.0,
                "after_acc": float(b_tgt["accuracy"]) * 100.0,
                "before_f1": float(b_pre["macro_f1"]) * 100.0,
                "after_f1": float(b_tgt["macro_f1"]) * 100.0,
                "wfr_w": float(b_ad["wfr_weighted"]) * 100.0 if b_ad.get("wfr_weighted") is not None else None,
                "efa_w": float(b_ad["efa"]) * 100.0 if b_ad.get("efa") is not None else None,
                "feedback_mass": b_ad.get("feedback_mass"),
                "accepted_events": b_ad.get("accepted_events"),
                "events": b_ad.get("events"),
            }

    # --- 1. table3_overall_comparison.csv ---
    ds_cells = {ds: [c for c in T30_CELLS if c[0] == ds] for ds in DATASETS}
    t3_rows = []
    scopes = [
        ("cwru", [ds_cells["cwru"]]),
        ("pu", [ds_cells["pu"]]),
        ("kaist", [ds_cells["kaist"]]),
        ("three_datasets_equal", [ds_cells[d] for d in DATASETS]),
        ("all_30_tasks_equal", [list(T30_CELLS)]),
    ]
    for scope_name, strata in scopes:
        def _agg(mkey: str, field: str, seed: int | None = None) -> float:
            return statistics.fmean(
                statistics.fmean(per_method[mkey][c][field] for c in st if seed is None or c[-1] == seed)
                for st in strata
            )
        dsteg_acc = _agg("full_r0", "after_acc")
        dsteg_f1 = _agg("full_r0", "after_f1")
        dsteg_seeds = [_agg("full_r0", "after_acc", s) for s in ADDON_SEEDS]
        all_tasks_in_scope = [(ds, src, tgt) for st in strata for (ds, src, tgt) in sorted({c[:3] for c in st})]
        dsteg_task_accs = [
            statistics.fmean(per_method["full_r0"][(ds, s, t, sd)]["after_acc"] for sd in ADDON_SEEDS)
            for ds, s, t in all_tasks_in_scope
        ]
        dsteg_task_f1s = [
            statistics.fmean(per_method["full_r0"][(ds, s, t, sd)]["after_f1"] for sd in ADDON_SEEDS)
            for ds, s, t in all_tasks_in_scope
        ]
        for mkey, (label, proto, budget, access, uses_src) in METHOD_PROTOCOLS.items():
            b_acc = _agg(mkey, "before_acc")
            a_acc = _agg(mkey, "after_acc")
            b_f1 = _agg(mkey, "before_f1")
            a_f1 = _agg(mkey, "after_f1")
            s_acc = [_agg(mkey, "after_acc", s) for s in ADDON_SEEDS]
            s_f1 = [_agg(mkey, "after_f1", s) for s in ADDON_SEEDS]
            m_task_accs = [
                statistics.fmean(per_method[mkey][(ds, s, t, sd)]["after_acc"] for sd in ADDON_SEEDS)
                for ds, s, t in all_tasks_in_scope
            ]
            m_task_f1s = [
                statistics.fmean(per_method[mkey][(ds, s, t, sd)]["after_f1"] for sd in ADDON_SEEDS)
                for ds, s, t in all_tasks_in_scope
            ]
            t3_rows.append({
                "scope": scope_name,
                "variant": mkey,
                "method": label,
                "protocol_group": proto,
                "target_update_passes": budget,
                "target_access": access,
                "uses_source_samples": uses_src,
                "tasks": len(all_tasks_in_scope),
                "runs": len(all_tasks_in_scope) * len(ADDON_SEEDS),
                "before_accuracy_pct": b_acc,
                "after_accuracy_pct": a_acc,
                "after_accuracy_seed_sd_pp": _stdev(s_acc),
                "delta_accuracy_pp": a_acc - b_acc,
                "before_macro_f1_pct": b_f1,
                "after_macro_f1_pct": a_f1,
                "after_macro_f1_seed_sd_pp": _stdev(s_f1),
                "delta_macro_f1_pp": a_f1 - b_f1,
                "dsteg_minus_method_acc_pp": dsteg_acc - a_acc,
                "dsteg_minus_method_acc_seed_sd_pp": _stdev([x - y for x, y in zip(dsteg_seeds, s_acc)]),
                "dsteg_minus_method_f1_pp": dsteg_f1 - a_f1,
                "wilcoxon_p_acc_vs_dsteg": None if mkey == "full_r0" else _wilcoxon_p(dsteg_task_accs, m_task_accs),
                "wilcoxon_p_f1_vs_dsteg": None if mkey == "full_r0" else _wilcoxon_p(dsteg_task_f1s, m_task_f1s),
            })
    _write_csv(out_dir / "table3_overall_comparison.csv", t3_rows)

    # --- 2. table4_ablation_3x3.csv ---
    t4_rows = []
    for spec in ABLATION_SPECS:
        name = spec["name"]
        row = {"setting": name, "kind": spec["kind"]}
        task_means_acc, task_means_f1, task_deltas = [], [], []
        for ds, src, tgt in REPRESENTATIVE_3X3_TASKS:
            accs = [addon_by_stage["ablation_3x3"][("bundle_3x3", ds, src, tgt, sd)]["ablation"]["results"][name]["accuracy"] * 100.0 for sd in ADDON_SEEDS]
            f1s = [addon_by_stage["ablation_3x3"][("bundle_3x3", ds, src, tgt, sd)]["ablation"]["results"][name]["macro_f1"] * 100.0 for sd in ADDON_SEEDS]
            fulls = [addon_by_stage["ablation_3x3"][("bundle_3x3", ds, src, tgt, sd)]["ablation"]["results"]["full_dsteg"]["accuracy"] * 100.0 for sd in ADDON_SEEDS]
            wfrs = [
                addon_by_stage["ablation_3x3"][("bundle_3x3", ds, src, tgt, sd)]["ablation"]["results"][name].get("wfr_weighted")
                for sd in ADDON_SEEDS
            ]
            wfr_vals = [float(w) * 100.0 for w in wfrs if w is not None]
            m_acc, sd_acc = _mean(accs), _stdev(accs)
            m_delta = _mean([a - f for a, f in zip(accs, fulls)])
            task_means_acc.append(m_acc)
            task_means_f1.append(_mean(f1s))
            task_deltas.append(m_delta)
            prefix = f"{ds}_{src}_to_{tgt}".replace("/", "_")
            row[f"{prefix}_acc_pct"] = m_acc
            row[f"{prefix}_sd_pp"] = sd_acc
            row[f"{prefix}_delta_vs_full_pp"] = m_delta
            row[f"{prefix}_macro_f1_pct"] = _mean(f1s)
            row[f"{prefix}_wfr_w_pct"] = _mean(wfr_vals)
        row["three_task_mean_acc_pct"] = _mean(task_means_acc)
        row["three_task_mean_delta_vs_full_pp"] = _mean(task_deltas)
        row["three_task_mean_macro_f1_pct"] = _mean(task_means_f1)
        t4_rows.append(row)
    _write_csv(out_dir / "table4_ablation_3x3.csv", t4_rows)

    # --- 3. table5_feedback_and_memory_audit.csv ---
    t5_rows = []
    for ds in DATASETS:
        ds_cell_list = ds_cells[ds]
        for mkey in ("conf_only", "acp_style", "pf", "full_r0"):
            wfrs = [per_method[mkey][c]["wfr_w"] for c in ds_cell_list if per_method[mkey][c]["wfr_w"] is not None]
            efas = [per_method[mkey][c]["efa_w"] for c in ds_cell_list if per_method[mkey][c]["efa_w"] is not None]
            masses = [float(per_method[mkey][c]["feedback_mass"]) for c in ds_cell_list if per_method[mkey][c]["feedback_mass"] is not None]
            acc_ev = [float(per_method[mkey][c]["accepted_events"]) for c in ds_cell_list if per_method[mkey][c]["accepted_events"] is not None]
            tot_ev = [float(per_method[mkey][c]["events"]) for c in ds_cell_list if per_method[mkey][c]["events"]]
            # Also extract v5 graph/relation audit stats on full_r0 (3x3 representative tasks & dataset mean)
            rel_f1s, sup_vals, eces, active_ns, caps = [], [], [], [], []
            if mkey == "full_r0":
                for c in ds_cell_list:
                    rec = v5_runs[("full_r0", *c)]
                    g = rec["audit"].get("graph") or {}
                    ms = rec["metrics"].get("memory_summary") or {}
                    if g.get("target_relation_rule_f1") is not None:
                        rel_f1s.append(float(g["target_relation_rule_f1"]) * 100.0)
                    if g.get("target_support_edge_validity") is not None:
                        sup_vals.append(float(g["target_support_edge_validity"]) * 100.0)
                    if rec["audit"].get("reliability_ece") is not None:
                        eces.append(float(rec["audit"]["reliability_ece"]))
                    if ms.get("active_notes") is not None:
                        active_ns.append(float(ms["active_notes"]))
                        caps.append(float(ms["active_index_cap"]))
            t5_rows.append({
                "dataset": ds,
                "method": METHOD_PROTOCOLS[mkey][0],
                "variant": mkey,
                "defined_wfr_runs": len(wfrs),
                "wfr_weighted_pct": _mean(wfrs),
                "efa_weighted_pct": _mean(efas),
                "mean_feedback_mass": _mean(masses),
                "mean_accept_rate_pct": (sum(acc_ev) / max(sum(tot_ev), 1.0) * 100.0) if tot_ev else None,
                "target_relation_rule_f1_pct": _mean(rel_f1s),
                "target_support_edge_validity_pct": _mean(sup_vals),
                "reliability_ece": _mean(eces),
                "mean_active_notes": _mean(active_ns),
                "active_index_cap": _mean(caps),
            })
    _write_csv(out_dir / "table5_feedback_and_memory_audit.csv", t5_rows)

    # --- 4. table6_sensitivity_3x3.csv ---
    t6_rows = []
    sens_keys = ["nominal_k10_m10_q30_70", *(s["name"] for s in SENSITIVITY_SPECS)]
    for sname in sens_keys:
        row = {"setting": sname}
        t_accs = []
        for ds, src, tgt in REPRESENTATIVE_3X3_TASKS:
            vals = [addon_by_stage["ablation_3x3"][("bundle_3x3", ds, src, tgt, sd)]["sensitivity"]["results"][sname] for sd in ADDON_SEEDS]
            accs = [v["accuracy"] * 100.0 for v in vals]
            f1s = [v["macro_f1"] * 100.0 for v in vals]
            wfrs = [v["wfr_weighted"] * 100.0 for v in vals if v.get("wfr_weighted") is not None]
            notes = [v["active_notes"] for v in vals]
            prefix = f"{ds}_{src}_to_{tgt}".replace("/", "_")
            row[f"{prefix}_acc_pct"] = _mean(accs)
            row[f"{prefix}_sd_pp"] = _stdev(accs)
            row[f"{prefix}_macro_f1_pct"] = _mean(f1s)
            row[f"{prefix}_wfr_w_pct"] = _mean(wfrs)
            row[f"{prefix}_active_notes"] = _mean(notes)
            t_accs.append(_mean(accs))
        row["three_task_mean_acc_pct"] = _mean(t_accs)
        t6_rows.append(row)
    _write_csv(out_dir / "table6_sensitivity_3x3.csv", t6_rows)

    # --- 5. table7_latency_and_resources.csv ---
    t7_rows = []
    for ds, src, tgt in REPRESENTATIVE_3X3_TASKS:
        bench = addon_by_stage["benchmark"][("steady_state_bench", ds, src, tgt, 2021)]
        for vname, res in bench["results"].items():
            t7_rows.append({
                "dataset": ds,
                "task": f"{src}->{tgt}",
                "seed": 2021,
                "variant": vname,
                "gpu_name": bench.get("gpu_name"),
                **res,
            })
    _write_csv(out_dir / "table7_latency_and_resources.csv", t7_rows)

    # --- 6. table_negative_transfer_all_methods.csv ---
    nt_rows = []
    for mkey in ("conf_only", "dann_style", "cdan_style", "shot_style", "tent_style", "acp_style", "pf", "sdalr_stream", "sdalr_native", "full_r0"):
        for ds in (*DATASETS, "ALL"):
            cells = list(T30_CELLS) if ds == "ALL" else ds_cells[ds]
            deltas = [per_method[mkey][c]["after_acc"] - per_method[mkey][c]["before_acc"] for c in cells]
            vs_dsteg = [per_method["full_r0"][c]["after_acc"] - per_method[mkey][c]["after_acc"] for c in cells]
            nt_rows.append({
                "variant": mkey,
                "method": METHOD_PROTOCOLS[mkey][0],
                "dataset": ds,
                "runs": len(cells),
                "drop_lt_0pp": sum(d < -1e-9 for d in deltas),
                "drop_lt_1pp": sum(d < -1.0 for d in deltas),
                "drop_lt_3pp": sum(d < -3.0 for d in deltas),
                "drop_lt_5pp": sum(d < -5.0 for d in deltas),
                "worst_delta_pp": min(deltas),
                "mean_delta_pp": _mean(deltas),
                "dsteg_wins": sum(x > 1e-9 for x in vs_dsteg),
                "dsteg_ties": sum(abs(x) <= 1e-9 for x in vs_dsteg),
                "dsteg_losses": sum(x < -1e-9 for x in vs_dsteg),
            })
    _write_csv(out_dir / "table_negative_transfer_all_methods.csv", nt_rows)

    # --- 7. table_evidence_chain_examples.csv ---
    ev_rows = []
    for ds, src, tgt in REPRESENTATIVE_3X3_TASKS:
        rec = v5_runs[("full_r0", ds, src, tgt, 2021)]
        ev_csv = rec["dir"] / "target_feedback_events.csv"
        tr_jsonl = rec["dir"] / "adaptation_trace.jsonl"
        if not (ev_csv.is_file() and tr_jsonl.is_file()):
            continue
        with ev_csv.open("r", encoding="utf-8-sig", newline="") as f:
            csv_rows = list(csv.DictReader(f))
        tr_map = {}
        with tr_jsonl.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    obj = json.loads(line)
                    if "sample_id" in obj:
                        tr_map[str(obj["sample_id"])] = obj
        groups = {
            "A_right_passed": [r for r in csv_rows if int(r["source_correct"]) == 1 and float(r["eta"]) > 0],
            "B_wrong_passed": [r for r in csv_rows if int(r["source_correct"]) == 0 and float(r["eta"]) > 0],
            "C_wrong_withheld": [r for r in csv_rows if int(r["source_correct"]) == 0 and float(r["eta"]) == 0],
        }
        for gname, gitems in groups.items():
            if not gitems:
                continue
            gitems.sort(key=lambda r: float(r["reliability"]))
            mid = gitems[len(gitems) // 2]
            tr = tr_map.get(str(mid["sample_id"]), {})
            ev_rows.append({
                "dataset": ds,
                "task": f"{src}->{tgt}",
                "seed": 2021,
                "case_group": gname,
                "group_count": len(gitems),
                "step": int(mid["step"]),
                "sample_id": mid["sample_id"],
                "source_state": int(mid["source_state"]),
                "best_expert": tr.get("best_expert"),
                "true_label": int(mid["true_label"]),
                "instant_support": tr.get("instant_support"),
                "reliability": float(mid["reliability"]),
                "sufficiency": float(mid["sufficiency"]),
                "anchor": tr.get("anchor"),
                "effective_anchor": tr.get("effective_anchor"),
                "eta": float(mid["eta"]),
            })
    _write_csv(
        out_dir / "table_evidence_chain_examples.csv",
        ev_rows,
        fieldnames=[
            "dataset", "task", "seed", "case_group", "group_count", "step", "sample_id",
            "source_state", "best_expert", "true_label", "instant_support", "reliability",
            "sufficiency", "anchor", "effective_anchor", "eta",
        ],
    )

    print(f"[Export] Successfully exported all 7 final paper tables to {out_dir}", flush=True)
    return status


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--release_dir", type=Path, required=True)
    p.add_argument("--v5_completed_dir", type=Path, required=True)
    p.add_argument("--addon_completed_dir", type=Path, required=True)
    p.add_argument("--out_dir", type=Path, required=True)
    p.add_argument("--progress_only", action="store_true")
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    export_tables(
        release_dir=args.release_dir,
        v5_completed_dir=args.v5_completed_dir,
        addon_completed_dir=args.addon_completed_dir,
        out_dir=args.out_dir,
        progress_only=args.progress_only,
    )


if __name__ == "__main__":
    main()
