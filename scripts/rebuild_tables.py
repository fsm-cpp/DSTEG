"""Rebuild all complete and paper-selected CSV tables from lightweight shipped run records.

CPU-only, repo-relative paths, zero G-drive dependency, no training/adaptation executed.
Explicitly distinguishes recomputation provenance for every output table and cross-checks
rebuilt numbers against results/tables/{complete,paper}/.
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
from pathlib import Path

import pandas as pd
from scipy.stats import wilcoxon

SEEDS = (2021, 2022, 2023)
DATASETS = ("cwru", "pu", "kaist")
REP_3X3_TASKS = (
    ("cwru", "1797", "1750"),
    ("pu", "N15_M01_F10", "N09_M07_F10"),
    ("kaist", "2Nm", "0Nm"),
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

PAPER_ABLATION_8 = (
    "full_dsteg",
    "wo_target_interpolation",
    "wo_graph_pf_plus",
    "wo_marginal_graph_only",
    "pf_instantaneous",
    "pf_lr_025",
    "mcp_direct",
    "link_aware_direct_output",
)

PAPER_SENSITIVITY_5 = (
    "nominal_k10_m10_q30_70",
    "k5_m10_q30_70",
    "k20_m10_q30_70",
    "k10_m5_q30_70",
    "k10_m20_q30_70",
)

SUPP_ABLATION_LABELS = {
    "full_dsteg": "Full DSTEG",
    "wo_graph_pf_plus": "PF with logit correction (PF+)",
    "wo_marginal_graph_only": "Graph feedback without logit correction",
    "pf_instantaneous": "PF (instantaneous control)",
    "wo_target_interpolation": "Without target interpolation",
    "wo_balance_ratio": "Without positive-evidence teacher balancing",
    "wo_relative_trust_weight": "Without relative trust scaling",
    "pf_lr_025": "PF at one-quarter learning rate",
    "pf_lr_050": "PF at one-half learning rate",
    "pf_lr_075": "PF at three-quarters learning rate",
    "flat_event_memory": "Flat event memory (no link propagation or context evolution)",
    "entropy_cache_only": "Support-cache retrieval only",
    "entropy_align_caches": "Support and alignment retrieval only",
    "three_caches_no_reflection": "Three caches without reflected distribution",
    "no_contradiction": "Without contradiction evidence",
    "no_confusion": "Without confusion evidence",
    "no_contradiction_and_confusion": "Without contradiction or confusion evidence",
    "rule_only_links": "Rule-only links",
    "similarity_only_links": "Similarity-only links",
    "learned_links_no_evolution": "Learned links without context evolution",
    "link_aware_direct_output": "Link-aware direct readout",
    "mcp_direct": "MCP-style direct readout",
}


def _mean(vals: list[float]) -> float | None:
    return float(statistics.fmean(vals)) if vals else None


def _sd(vals: list[float]) -> float:
    return float(statistics.stdev(vals)) if len(vals) >= 2 else 0.0


def _wilcoxon_p(a_vals: list[float], b_vals: list[float]) -> float:
    diffs = [a - b for a, b in zip(a_vals, b_vals, strict=True) if abs(a - b) > 1e-12]
    if not diffs:
        return 1.0
    _, p = wilcoxon(diffs)
    return float(p)


def _write_csv(path: Path, rows: list[dict], fieldnames: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    cols = fieldnames or list(rows[0].keys())
    with path.open("w", encoding="utf-8", newline="\n") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)


def rebuild_all_tables(repo_root: Path, out_dir: Path) -> dict:
    runs_dir = repo_root / "results" / "runs"
    fig_data = repo_root / "results" / "figure_data"
    out_comp = out_dir / "complete"
    out_paper = out_dir / "paper"
    out_comp.mkdir(parents=True, exist_ok=True)
    out_paper.mkdir(parents=True, exist_ok=True)

    main_df = pd.read_csv(runs_dir / "main_comparison_runs.csv", float_precision="round_trip")
    abl_df = pd.read_csv(runs_dir / "ablation_3x3_bundle_runs.csv", float_precision="round_trip")
    sen_df = pd.read_csv(runs_dir / "sensitivity_3x3_bundle_runs.csv", float_precision="round_trip")
    bmk_df = pd.read_csv(runs_dir / "benchmark_3x1_runs.csv", float_precision="round_trip")
    tr_df = pd.read_csv(fig_data / "fig6_representative_traces_seed2021.csv", float_precision="round_trip")

    per_method = {}
    for mkey in METHOD_PROTOCOLS:
        sub = main_df[main_df["variant"] == mkey]
        per_method[mkey] = {
            (r.dataset, str(r.source), str(r.target), int(r.seed)): r
            for r in sub.itertuples(index=False)
        }
    all_cells = sorted(per_method["full_r0"].keys())
    ds_cells = {ds: [c for c in all_cells if c[0] == ds] for ds in DATASETS}

    # 1. Table 3 overall comparison (60 rows: 5 scopes x 12 methods)
    t3_rows = []
    scopes = [
        ("cwru", [ds_cells["cwru"]]),
        ("pu", [ds_cells["pu"]]),
        ("kaist", [ds_cells["kaist"]]),
        ("three_datasets_equal", [ds_cells[d] for d in DATASETS]),
        ("all_30_tasks_equal", [all_cells]),
    ]
    for scope_name, strata in scopes:
        def agg(mkey: str, field: str, seed: int | None = None) -> float:
            return statistics.fmean(
                statistics.fmean(float(getattr(per_method[mkey][c], field)) for c in st if seed is None or c[3] == seed)
                for st in strata
            )

        tasks_in_scope = [(ds, s, t) for st in strata for (ds, s, t) in sorted({c[:3] for c in st})]
        dsteg_acc = agg("full_r0", "after_accuracy_pct")
        dsteg_f1 = agg("full_r0", "after_macro_f1_pct")
        dsteg_seeds = [agg("full_r0", "after_accuracy_pct", sd) for sd in SEEDS]
        dsteg_t_acc = [
            statistics.fmean(float(per_method["full_r0"][(ds, s, t, sd)].after_accuracy_pct) for sd in SEEDS)
            for ds, s, t in tasks_in_scope
        ]
        dsteg_t_f1 = [
            statistics.fmean(float(per_method["full_r0"][(ds, s, t, sd)].after_macro_f1_pct) for sd in SEEDS)
            for ds, s, t in tasks_in_scope
        ]
        for mkey, (label, proto, budget, access, uses_src) in METHOD_PROTOCOLS.items():
            b_acc, a_acc = agg(mkey, "before_accuracy_pct"), agg(mkey, "after_accuracy_pct")
            b_f1, a_f1 = agg(mkey, "before_macro_f1_pct"), agg(mkey, "after_macro_f1_pct")
            s_acc = [agg(mkey, "after_accuracy_pct", sd) for sd in SEEDS]
            s_f1 = [agg(mkey, "after_macro_f1_pct", sd) for sd in SEEDS]
            m_t_acc = [
                statistics.fmean(float(per_method[mkey][(ds, s, t, sd)].after_accuracy_pct) for sd in SEEDS)
                for ds, s, t in tasks_in_scope
            ]
            m_t_f1 = [
                statistics.fmean(float(per_method[mkey][(ds, s, t, sd)].after_macro_f1_pct) for sd in SEEDS)
                for ds, s, t in tasks_in_scope
            ]
            t3_rows.append({
                "scope": scope_name,
                "variant": mkey,
                "method": label,
                "protocol_group": proto,
                "target_update_passes": budget,
                "target_access": access,
                "uses_source_samples": uses_src,
                "tasks": len(tasks_in_scope),
                "runs": len(tasks_in_scope) * len(SEEDS),
                "before_accuracy_pct": b_acc,
                "after_accuracy_pct": a_acc,
                "after_accuracy_seed_sd_pp": _sd(s_acc),
                "delta_accuracy_pp": a_acc - b_acc,
                "before_macro_f1_pct": b_f1,
                "after_macro_f1_pct": a_f1,
                "after_macro_f1_seed_sd_pp": _sd(s_f1),
                "delta_macro_f1_pp": a_f1 - b_f1,
                "dsteg_minus_method_acc_pp": dsteg_acc - a_acc,
                "dsteg_minus_method_acc_seed_sd_pp": _sd([x - y for x, y in zip(dsteg_seeds, s_acc)]),
                "dsteg_minus_method_f1_pp": dsteg_f1 - a_f1,
                "wilcoxon_p_acc_vs_dsteg": "" if mkey == "full_r0" else _wilcoxon_p(dsteg_t_acc, m_t_acc),
                "wilcoxon_p_f1_vs_dsteg": "" if mkey == "full_r0" else _wilcoxon_p(dsteg_t_f1, m_t_f1),
            })
    _write_csv(out_comp / "table3_overall_comparison.csv", t3_rows)
    _write_csv(out_paper / "paper_table3_overall_comparison.csv", t3_rows)

    # 2. Negative transfer (40 rows)
    nt_rows = []
    for mkey in ("conf_only", "dann_style", "cdan_style", "shot_style", "tent_style", "acp_style", "pf", "sdalr_stream", "sdalr_native", "full_r0"):
        for ds in (*DATASETS, "ALL"):
            cells = all_cells if ds == "ALL" else ds_cells[ds]
            deltas = [float(per_method[mkey][c].delta_acc_pp) for c in cells]
            vs_dsteg = [float(per_method["full_r0"][c].after_accuracy_pct) - float(per_method[mkey][c].after_accuracy_pct) for c in cells]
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
    _write_csv(out_comp / "table_negative_transfer_all_methods.csv", nt_rows)

    # 3. Table 5 feedback & memory audit (12 rows)
    t5_rows = []
    for ds in DATASETS:
        cells = ds_cells[ds]
        for mkey in ("conf_only", "acp_style", "pf", "full_r0"):
            wfrs = [float(per_method[mkey][c].wfr_weighted_pct) for c in cells if pd.notna(per_method[mkey][c].wfr_weighted_pct)]
            efas = [float(per_method[mkey][c].efa_weighted_pct) for c in cells if pd.notna(per_method[mkey][c].efa_weighted_pct)]
            masses = [float(per_method[mkey][c].feedback_mass) for c in cells if pd.notna(per_method[mkey][c].feedback_mass)]
            acc_ev = [float(per_method[mkey][c].accepted_events) for c in cells if pd.notna(per_method[mkey][c].accepted_events)]
            tot_ev = [float(per_method[mkey][c].events) for c in cells if pd.notna(per_method[mkey][c].events)]
            rel_f1s = [float(per_method[mkey][c].target_relation_rule_f1_pct) for c in cells if pd.notna(per_method[mkey][c].target_relation_rule_f1_pct)]
            vsups = [float(per_method[mkey][c].target_support_edge_validity_pct) for c in cells if pd.notna(per_method[mkey][c].target_support_edge_validity_pct)]
            eces = [float(per_method[mkey][c].reliability_ece) for c in cells if pd.notna(per_method[mkey][c].reliability_ece)]
            acts = [float(per_method[mkey][c].active_notes) for c in cells if pd.notna(per_method[mkey][c].active_notes)]
            caps = [float(per_method[mkey][c].active_index_cap) for c in cells if pd.notna(per_method[mkey][c].active_index_cap)]
            t5_rows.append({
                "dataset": ds,
                "method": METHOD_PROTOCOLS[mkey][0],
                "variant": mkey,
                "defined_wfr_runs": len(wfrs),
                "wfr_weighted_pct": _mean(wfrs),
                "efa_weighted_pct": _mean(efas),
                "mean_feedback_mass": _mean(masses),
                "mean_accept_rate_pct": (sum(acc_ev) / max(sum(tot_ev), 1.0) * 100.0) if tot_ev else "",
                "target_relation_rule_f1_pct": _mean(rel_f1s) if rel_f1s else "",
                "target_support_edge_validity_pct": _mean(vsups) if vsups else "",
                "reliability_ece": _mean(eces) if eces else "",
                "mean_active_notes": _mean(acts) if acts else "",
                "active_index_cap": _mean(caps) if caps else "",
            })
    _write_csv(out_comp / "table5_feedback_and_memory_audit.csv", t5_rows)
    _write_csv(out_paper / "paper_table5_feedback_and_memory_audit.csv", t5_rows)

    # 4. Table 4 ablation (full 22 rows, paper 8 rows, supplementary 22 rows)
    setting_order = list(dict.fromkeys(abl_df["setting"].tolist()))
    full_lookup = {
        (r.dataset, str(r.source), str(r.target), int(r.seed)): float(r.accuracy_pct)
        for r in abl_df[abl_df["setting"] == "full_dsteg"].itertuples(index=False)
    }
    t4_full = []
    for sname in setting_order:
        sub = abl_df[abl_df["setting"] == sname]
        row = {"setting": sname, "kind": sub["kind"].iloc[0]}
        tm_acc, tm_f1, tm_del = [], [], []
        for ds, s, t in REP_3X3_TASKS:
            tsub = sub[(sub["dataset"] == ds) & (sub["source"].astype(str) == s) & (sub["target"].astype(str) == t)]
            by_seed = {int(r.seed): r for r in tsub.itertuples(index=False)}
            accs = [float(by_seed[sd].accuracy_pct) for sd in SEEDS]
            f1s = [float(by_seed[sd].macro_f1_pct) for sd in SEEDS]
            deltas = [float(by_seed[sd].accuracy_pct) - full_lookup[(ds, s, t, sd)] for sd in SEEDS]
            wfrs = [float(by_seed[sd].wfr_weighted_pct) for sd in SEEDS if pd.notna(by_seed[sd].wfr_weighted_pct)]
            prefix = f"{ds}_{s}_to_{t}"
            row[f"{prefix}_acc_pct"] = _mean(accs)
            row[f"{prefix}_sd_pp"] = _sd(accs)
            row[f"{prefix}_delta_vs_full_pp"] = _mean(deltas)
            row[f"{prefix}_macro_f1_pct"] = _mean(f1s)
            row[f"{prefix}_wfr_w_pct"] = _mean(wfrs) if wfrs else ""
            tm_acc.append(_mean(accs))
            tm_f1.append(_mean(f1s))
            tm_del.append(_mean(deltas))
        row["three_task_mean_acc_pct"] = _mean(tm_acc)
        row["three_task_mean_delta_vs_full_pp"] = _mean(tm_del)
        row["three_task_mean_macro_f1_pct"] = _mean(tm_f1)
        t4_full.append(row)

    _write_csv(out_comp / "table4_ablation_3x3_full_22rows.csv", t4_full)
    t4_by_name = {r["setting"]: r for r in t4_full}
    _write_csv(out_paper / "paper_table4_ablation_8rows.csv", [t4_by_name[k] for k in PAPER_ABLATION_8])

    # Export paper Supplementary 22-row CSV in identical schema
    t4_df = pd.DataFrame(t4_full).set_index("setting")
    tasks_pretty = {
        "cwru_1797_to_1750": "CWRU 1797 to 1750 r/min",
        "pu_N15_M01_F10_to_N09_M07_F10": "PU P2 to P0",
        "kaist_2Nm_to_0Nm": "KAIST 2 to 0 N m",
    }
    cols_supp = {
        f"{key}_{metric}": f"{name}: {unit}"
        for key, name in tasks_pretty.items()
        for metric, unit in (
            ("acc_pct", "mean accuracy (%)"),
            ("sd_pp", "accuracy sample SD (pp)"),
            ("macro_f1_pct", "mean Macro-F1 (%)"),
            ("wfr_w_pct", "wrong-feedback weight (%)"),
        )
    }
    cols_supp.update({
        "three_task_mean_acc_pct": "Three-task mean accuracy (%)",
        "three_task_mean_delta_vs_full_pp": "Accuracy difference vs. Full DSTEG (pp)",
        "three_task_mean_macro_f1_pct": "Three-task mean Macro-F1 (%)",
    })
    t4_df[list(cols_supp)].rename(columns=cols_supp).rename(index=SUPP_ABLATION_LABELS).to_csv(
        out_paper / "Supplementary_ablation_results_22rows.csv",
        index_label="Variant (seeds 2021, 2022, 2023)",
        float_format="%.4f",
    )

    # 5. Sensitivity (full 7 rows & paper 5 rows)
    sen_order = list(dict.fromkeys(sen_df["setting"].tolist()))
    t6_full = []
    for sname in sen_order:
        sub = sen_df[sen_df["setting"] == sname]
        row = {"setting": sname}
        t_accs = []
        for ds, s, t in REP_3X3_TASKS:
            tsub = sub[(sub["dataset"] == ds) & (sub["source"].astype(str) == s) & (sub["target"].astype(str) == t)]
            accs = [float(x) for x in tsub["accuracy_pct"]]
            f1s = [float(x) for x in tsub["macro_f1_pct"]]
            wfrs = [float(x) for x in tsub["wfr_weighted_pct"].dropna()]
            notes = [float(x) for x in tsub["active_notes"]]
            prefix = f"{ds}_{s}_to_{t}"
            row[f"{prefix}_acc_pct"] = _mean(accs)
            row[f"{prefix}_sd_pp"] = _sd(accs)
            row[f"{prefix}_macro_f1_pct"] = _mean(f1s)
            row[f"{prefix}_wfr_w_pct"] = _mean(wfrs)
            row[f"{prefix}_active_notes"] = _mean(notes)
            t_accs.append(_mean(accs))
        row["three_task_mean_acc_pct"] = _mean(t_accs)
        t6_full.append(row)
    _write_csv(out_comp / "table6_sensitivity_3x3_full_7rows.csv", t6_full)
    t6_by_name = {r["setting"]: r for r in t6_full}
    _write_csv(out_paper / "paper_sensitivity_5rows.csv", [t6_by_name[k] for k in PAPER_SENSITIVITY_5])

    # 6. Resource benchmark table (reformatted from benchmark_3x1_runs.csv)
    bmk_cols = [
        "dataset", "task", "seed", "variant", "gpu_name", "windows", "post_warmup_windows",
        "total_sec", "mean_ms_per_window", "p50_ms_per_window", "p95_ms_per_window",
        "throughput_wps", "peak_vram_mib", "active_notes", "active_index_cap", "active_memory_mib",
    ]
    bmk_df[bmk_cols].to_csv(out_comp / "table7_latency_and_resources.csv", index=False)

    # 7. Table 7 evidence chain (recomputed from fig6_representative_traces_seed2021.csv)
    ev_rows = []
    for ds, s, t in REP_3X3_TASKS:
        sub = tr_df[tr_df["dataset"] == ds]
        groups = {
            "A_right_passed": sub[(sub["source_correct"] == 1) & (sub["eta"] > 0)],
            "B_wrong_passed": sub[(sub["source_correct"] == 0) & (sub["eta"] > 0)],
            "C_wrong_withheld": sub[(sub["source_correct"] == 0) & (sub["eta"] == 0)],
        }
        for gname, gdf in groups.items():
            if len(gdf) == 0:
                continue
            mid = gdf.sort_values("reliability", kind="mergesort").iloc[len(gdf) // 2]
            ev_rows.append({
                "dataset": ds,
                "task": f"{s}->{t}",
                "seed": 2021,
                "case_group": gname,
                "group_count": len(gdf),
                "step": int(mid["step"]),
                "sample_id": str(mid["sample_id"]),
                "source_state": int(mid["source_state"]),
                "best_expert": int(mid["best_expert"]),
                "true_label": int(mid["true_label"]),
                "instant_support": float(mid["instant_support"]),
                "reliability": float(mid["reliability"]),
                "sufficiency": float(mid["sufficiency"]),
                "anchor": float(mid["anchor"]),
                "effective_anchor": float(mid["effective_anchor"]),
                "eta": float(mid["eta"]),
            })
    _write_csv(out_comp / "table_evidence_chain_examples.csv", ev_rows)
    _write_csv(out_paper / "paper_table7_evidence_chain_examples.csv", ev_rows)

    # Cross-check every rebuilt CSV numerically against shipped reference tables
    checks = {}
    pairs = [
        (out_comp / "table3_overall_comparison.csv", repo_root / "results/tables/complete/table3_overall_comparison.csv"),
        (out_comp / "table4_ablation_3x3_full_22rows.csv", repo_root / "results/tables/complete/table4_ablation_3x3_full_22rows.csv"),
        (out_comp / "table5_feedback_and_memory_audit.csv", repo_root / "results/tables/complete/table5_feedback_and_memory_audit.csv"),
        (out_comp / "table6_sensitivity_3x3_full_7rows.csv", repo_root / "results/tables/complete/table6_sensitivity_3x3_full_7rows.csv"),
        (out_comp / "table7_latency_and_resources.csv", repo_root / "results/tables/complete/table7_latency_and_resources.csv"),
        (out_comp / "table_negative_transfer_all_methods.csv", repo_root / "results/tables/complete/table_negative_transfer_all_methods.csv"),
        (out_comp / "table_evidence_chain_examples.csv", repo_root / "results/tables/complete/table_evidence_chain_examples.csv"),
        (out_paper / "paper_table4_ablation_8rows.csv", repo_root / "results/tables/paper/paper_table4_ablation_8rows.csv"),
        (out_paper / "paper_sensitivity_5rows.csv", repo_root / "results/tables/paper/paper_sensitivity_5rows.csv"),
        (out_paper / "Supplementary_ablation_results_22rows.csv", repo_root / "results/tables/paper/Supplementary_ablation_results_22rows.csv"),
    ]
    for rebuilt_p, ref_p in pairs:
        a = pd.read_csv(rebuilt_p)
        b = pd.read_csv(ref_p)
        assert list(a.columns) == list(b.columns) and len(a) == len(b), (rebuilt_p.name, a.shape, b.shape)
        max_diff = 0.0
        for col in a.columns:
            if pd.api.types.is_bool_dtype(a[col]):
                assert (a[col] == b[col]).all(), (rebuilt_p.name, col)
            elif pd.api.types.is_numeric_dtype(a[col]) and pd.api.types.is_numeric_dtype(b[col]):
                diff = (a[col] - b[col]).abs().dropna()
                if len(diff):
                    max_diff = max(max_diff, float(diff.max()))
        assert max_diff < 1e-4, (rebuilt_p.name, max_diff)
        checks[rebuilt_p.name] = {"rows": len(a), "max_abs_diff_vs_shipped": max_diff}

    return {
        "rebuilt_out_dir": str(out_dir),
        "provenance": {
            "table3_overall_comparison.csv": "recomputed_from_per_run_records (results/runs/main_comparison_runs.csv)",
            "table_negative_transfer_all_methods.csv": "recomputed_from_per_run_records (results/runs/main_comparison_runs.csv)",
            "table5_feedback_and_memory_audit.csv": "recomputed_from_per_run_records (results/runs/main_comparison_runs.csv)",
            "table4_ablation_3x3_full_22rows.csv": "recomputed_from_bundle_variant_records (results/runs/ablation_3x3_bundle_runs.csv)",
            "paper_table4_ablation_8rows.csv": "recomputed_from_bundle_variant_records (results/runs/ablation_3x3_bundle_runs.csv)",
            "Supplementary_ablation_results_22rows.csv": "recomputed_from_bundle_variant_records (results/runs/ablation_3x3_bundle_runs.csv)",
            "table6_sensitivity_3x3_full_7rows.csv": "recomputed_from_bundle_variant_records (results/runs/sensitivity_3x3_bundle_runs.csv)",
            "paper_sensitivity_5rows.csv": "recomputed_from_bundle_variant_records (results/runs/sensitivity_3x3_bundle_runs.csv)",
            "table7_latency_and_resources.csv": "extracted_from_saved_benchmark_records (results/runs/benchmark_3x1_runs.csv)",
            "table_evidence_chain_examples.csv": "recomputed_from_seed2021_trace_events (results/figure_data/fig6_representative_traces_seed2021.csv)",
        },
        "checks": checks,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parents[1])
    p.add_argument("--out-dir", type=Path, default=None)
    args = p.parse_args()
    repo_root = args.repo_root.resolve()
    out_dir = args.out_dir.resolve() if args.out_dir else (repo_root / "outputs" / "rebuilt_tables")
    summary = rebuild_all_tables(repo_root, out_dir)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
