"""Build Paper Figs. 3-6 offline on CPU from shipped repository results.

Uses strictly repo-relative paths (zero Google Drive or machine-specific paths).
Filename mapping to final Neurocomputing.pdf figure numbers:
  - Fig. 3 -> fig5_three_dataset_overview.{pdf,png}
  - Fig. 4 -> fig3_relation_contamination.{pdf,png}
  - Fig. 5 -> fig4_feedback_governance.{pdf,png}
  - Fig. 6 -> fig6_feedback_trace.{pdf,png}
"""

from __future__ import annotations

import argparse
import gzip
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import numpy as np
import pandas as pd

SEEDS = (2021, 2022, 2023)
BLUE = "#2166AC"
GREEN = "#16826B"
RED = "#C45148"
CORAL = "#E39B94"
AMBER = "#B36A1E"
ORANGE = "#D97B34"
SLATE = "#7E8C99"
LIGHT_SLATE = "#B4C0CA"
INK = "#202930"

PU_DOMAIN_MAP = {
    "N09_M07_F10": "P0",
    "N15_M07_F10": "P1",
    "N15_M01_F10": "P2",
    "N15_M07_F04": "P3",
}

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 8,
    "axes.titlesize": 8.8,
    "axes.labelsize": 7.8,
    "xtick.labelsize": 6.8,
    "ytick.labelsize": 6.8,
    "legend.fontsize": 6.6,
    "axes.linewidth": 0.65,
    "lines.linewidth": 1.0,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "savefig.dpi": 400,
})


def assert_close(actual, expected, tol=0.015):
    if abs(float(actual) - float(expected)) > tol:
        raise AssertionError(f"Mismatch: actual={actual}, expected={expected}, tol={tol}")


def style_axis(ax, grid_axis="y"):
    ax.spines[["top", "right"]].set_visible(False)
    if grid_axis:
        ax.grid(axis=grid_axis, color="#D9DDE1", linewidth=0.5, alpha=0.75)
    ax.set_axisbelow(True)
    ax.tick_params(width=0.6, length=2.8)


def save(fig, out_dir: Path, name: str):
    out_dir.mkdir(parents=True, exist_ok=True)
    pdf_path = out_dir / f"{name}.pdf"
    png_path = out_dir / f"{name}.png"
    fig.savefig(pdf_path, bbox_inches="tight", pad_inches=0.05)
    fig.savefig(png_path, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    print(f"Saved {pdf_path} & .png")


def make_fig3_overview(repo_root: Path, out_dir: Path):
    """Paper Fig. 3 (fig5_three_dataset_overview): 12 methods, per-run deltas, negative transfer."""
    t3 = pd.read_csv(repo_root / "results/tables/complete/table3_overall_comparison.csv")
    nt = pd.read_csv(repo_root / "results/tables/complete/table_negative_transfer_all_methods.csv")
    runs = pd.read_csv(repo_root / "results/runs/main_comparison_runs.csv")

    all_variants_ordered = [
        ("full_r0",      "DSTEG (Proposed)"),
        ("sdalr_native", "SDALR (20 epochs)"),
        ("tent_style",   "Tent-style"),
        ("sdalr_stream", "SDALR (1-pass)"),
        ("dann_style",   "DANN-style"),
        ("cdan_style",   "CDAN-style"),
        ("shot_style",   "SHOT-style"),
        ("conf_only",    "Conf-only"),
        ("source_only",  "Source-only"),
        ("pf",           "PF"),
        ("acp_style",    "ACP-style"),
        ("source_rf",    "Source-RF"),
    ]
    t3_bench = t3[t3["scope"] == "three_datasets_equal"].set_index("variant")
    t3_ds = {ds: t3[t3["scope"] == ds].set_index("variant") for ds in ("cwru", "pu", "kaist")}
    assert_close(t3_bench.loc["full_r0", "after_accuracy_pct"], 86.88, tol=0.01)
    assert_close(t3_bench.loc["sdalr_native", "after_accuracy_pct"], 85.87, tol=0.01)
    assert_close(t3_bench.loc["pf", "after_accuracy_pct"], 81.74, tol=0.01)

    fig = plt.figure(figsize=(7.15, 2.75))
    gs_outer = GridSpec(1, 2, figure=fig, width_ratios=[1.42, 2.02], wspace=0.52)
    gs_right = gs_outer[0, 1].subgridspec(1, 2, width_ratios=[1.10, 0.92], wspace=0.14)
    axes = [
        fig.add_subplot(gs_outer[0, 0]),
        fig.add_subplot(gs_right[0, 0]),
        fig.add_subplot(gs_right[0, 1]),
    ]

    ax = axes[0]
    y_pos = np.arange(len(all_variants_ordered))[::-1]
    means = [float(t3_bench.loc[v, "after_accuracy_pct"]) for v, _ in all_variants_ordered]
    bar_colors = [
        GREEN if v == "full_r0" else ("#DCE6F1" if v == "sdalr_native" else "#CFD7DF")
        for v, _ in all_variants_ordered
    ]
    bars = ax.barh(y_pos, means, height=0.64, color=bar_colors, edgecolor="none", zorder=2)
    for bar, (v, _) in zip(bars, all_variants_ordered):
        if v == "sdalr_native":
            bar.set_edgecolor(BLUE)
            bar.set_linewidth(0.8)
            bar.set_linestyle("--")
        elif v == "full_r0":
            bar.set_edgecolor("#0D5948")
            bar.set_linewidth(0.8)

    for ds, label, marker, col in [("cwru", "CWRU", "o", BLUE), ("pu", "PU", "s", GREEN), ("kaist", "KAIST", "^", AMBER)]:
        xs = [float(t3_ds[ds].loc[v, "after_accuracy_pct"]) for v, _ in all_variants_ordered]
        ax.scatter(xs, y_pos, marker=marker, s=18, color=col, edgecolor="white", linewidth=0.35, zorder=4, label=label)

    src_val = float(t3_bench.loc["source_only", "after_accuracy_pct"])
    ax.axvline(src_val, color="#59636C", linestyle=":", linewidth=0.85, zorder=1)

    for yp, (v, _), val in zip(y_pos, all_variants_ordered, means):
        ax.text(50.2, yp, f"{val:.2f}", va="center", ha="left", fontsize=5.8,
                fontweight="bold" if v == "full_r0" else "normal",
                color="white" if v == "full_r0" else INK, zorder=5)

    ax.set_yticks(y_pos, [lbl for _, lbl in all_variants_ordered])
    for tick, (v, _) in zip(ax.get_yticklabels(), all_variants_ordered):
        if v == "full_r0":
            tick.set_fontweight("bold")
            tick.set_color(GREEN)
    ax.set(xlim=(49.0, 105.0), xlabel="Accuracy (%)", title="(a) Accuracy across 12 methods")
    ax.set_title("(a) Accuracy across 12 methods", pad=19)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=3, frameon=False,
              fontsize=6.4, handletextpad=0.25, columnspacing=0.6, borderaxespad=0)
    style_axis(ax, grid_axis="x")

    adapt_ordered = [(v, lbl) for v, lbl in all_variants_ordered if v not in ("source_only", "source_rf")]
    y_ad = np.arange(len(adapt_ordered))[::-1]
    rng = np.random.default_rng(20261214)

    ax_b = axes[1]
    ax_b.axvline(0.0, color="#6B747C", linewidth=0.75, linestyle="-", zorder=1)
    ds_colors = {"cwru": BLUE, "pu": GREEN, "kaist": AMBER}
    ds_offsets = {"cwru": 0.16, "pu": 0.0, "kaist": -0.16}
    for yp, (v, _) in zip(y_ad, adapt_ordered):
        sub = runs[runs["variant"] == v]
        assert len(sub) == 90, (v, len(sub))
        for ds in ("cwru", "pu", "kaist"):
            vals = sub[sub["dataset"] == ds]["delta_acc_pp"].to_numpy()
            jy = yp + ds_offsets[ds] + rng.uniform(-0.07, 0.07, size=len(vals))
            ax_b.scatter(vals, jy, s=5.5, color=ds_colors[ds], alpha=0.58, linewidths=0, zorder=2)
        mean_d = float(sub["delta_acc_pp"].mean())
        ax_b.scatter([mean_d], [yp], marker="D", s=16, color=INK, edgecolor="white", linewidth=0.4, zorder=4)

    ax_b.set_yticks(y_ad, [lbl for _, lbl in adapt_ordered])
    for tick, (v, _) in zip(ax_b.get_yticklabels(), adapt_ordered):
        if v == "full_r0":
            tick.set_fontweight("bold")
            tick.set_color(GREEN)
    plotted_deltas = runs.loc[runs["variant"].isin(v for v, _ in adapt_ordered), "delta_acc_pp"]
    extent = max(20, int(np.ceil((plotted_deltas.abs().max() + 1) / 10)) * 10)
    assert len(plotted_deltas) == len(adapt_ordered) * 90 and np.isfinite(plotted_deltas).all()
    ax_b.set(xlim=(-extent, extent), xlabel=r"Accuracy change (pp)", title=r"(b) Per-run $\Delta$Acc (90 runs)")
    ax_b.set_title(r"(b) Per-run $\Delta$Acc (90 runs)", pad=19)
    ax_b.scatter([], [], marker="D", s=16, color=INK, label="90-run mean")
    ax_b.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=1, frameon=False,
                fontsize=6.2, handletextpad=0.3, borderaxespad=0)
    style_axis(ax_b, grid_axis="x")

    ax_c = axes[2]
    nt_all = nt[nt["dataset"] == "ALL"].set_index("variant")
    lt1_counts = [int(nt_all.loc[v, "drop_lt_1pp"]) for v, _ in adapt_ordered]
    lt3_counts = [int(nt_all.loc[v, "drop_lt_3pp"]) for v, _ in adapt_ordered]
    assert lt1_counts[0] == 5 and lt3_counts[0] == 1

    ax_c.barh(y_ad, lt1_counts, height=0.62, color=CORAL, label=r"$\Delta < -1$ pp", zorder=2)
    ax_c.barh(y_ad, lt3_counts, height=0.40, color=RED, label=r"$\Delta < -3$ pp", zorder=3)
    for yp, (v, _), n1, n3 in zip(y_ad, adapt_ordered, lt1_counts, lt3_counts):
        if v == "full_r0":
            ax_c.text(n1 + 0.8, yp, f"{n1} / {n3}", va="center", ha="left", fontsize=6.3, fontweight="bold", color=GREEN)
        elif v == "conf_only":
            ax_c.text(0.8, yp, "0 / 0 (control)", va="center", ha="left", fontsize=5.6, color=SLATE)
        else:
            ax_c.text(n1 + 0.8, yp, f"{n1} / {n3}", va="center", ha="left", fontsize=5.9, color=INK)

    ax_c.set_yticks(y_ad, [])
    ax_c.set(xlim=(0, 31), xlabel="Drops out of 90 runs", title="(c) Negative-transfer risk")
    ax_c.set_title("(c) Negative-transfer risk", pad=19)
    ax_c.legend(loc="lower center", bbox_to_anchor=(0.45, 1.01), ncol=2, frameon=False,
                fontsize=6.1, handletextpad=0.3, columnspacing=0.6, borderaxespad=0)
    style_axis(ax_c, grid_axis="x")

    save(fig, out_dir, "fig5_three_dataset_overview")


def make_fig4_ablation(repo_root: Path, out_dir: Path):
    """Paper Fig. 4 (fig3_relation_contamination): ablation, feedback coverage, graph evaluation."""
    t4 = pd.read_csv(repo_root / "results/tables/paper/paper_table4_ablation_8rows.csv").set_index("setting")
    t5 = pd.read_csv(repo_root / "results/tables/complete/table5_feedback_and_memory_audit.csv")
    abl_runs = pd.read_csv(repo_root / "results/runs/ablation_3x3_bundle_runs.csv")
    main_runs = pd.read_csv(repo_root / "results/runs/main_comparison_runs.csv")
    f4b = pd.read_csv(repo_root / "results/figure_data/fig4b_cwru_1797_to_1750_events.csv")

    # Compute exact 3-seed SD for 3-task mean accuracy from ablation_3x3_bundle_runs.csv
    mean_sd_3task = {}
    for variant, grp in abl_runs.groupby("setting"):
        seed_means = [float(grp[grp["seed"] == s]["accuracy_pct"].mean()) for s in SEEDS]
        mean_sd_3task[variant] = (float(np.mean(seed_means)), float(np.std(seed_means, ddof=1)))

    assert_close(t4.loc["full_dsteg", "three_task_mean_acc_pct"], 81.64, tol=0.01)
    assert_close(t4.loc["wo_target_interpolation", "three_task_mean_acc_pct"], 78.81, tol=0.01)
    assert_close(t4.loc["wo_graph_pf_plus", "three_task_mean_acc_pct"], 77.45, tol=0.01)
    assert_close(t4.loc["wo_marginal_graph_only", "three_task_mean_acc_pct"], 66.07, tol=0.01)
    assert_close(t4.loc["pf_instantaneous", "three_task_mean_acc_pct"], 61.13, tol=0.01)
    assert_close(t4.loc["pf_lr_025", "three_task_mean_acc_pct"], 65.70, tol=0.01)

    fig, axes = plt.subplots(
        1, 3, figsize=(7.15, 2.28),
        gridspec_kw={"width_ratios": [1.14, 1.06, 1.02], "wspace": 0.25},
    )

    task_cols = [
        ("cwru_1797_to_1750_acc_pct", "cwru_1797_to_1750_sd_pp", "CWRU\n1797\n" + r"$\to$1750"),
        ("pu_N15_M01_F10_to_N09_M07_F10_acc_pct", "pu_N15_M01_F10_to_N09_M07_F10_sd_pp", "PU\nP2" + r"$\to$" + "P0"),
        ("kaist_2Nm_to_0Nm_acc_pct", "kaist_2Nm_to_0Nm_sd_pp", "KAIST\n2" + r"$\to$" + "0"),
        ("three_task_mean_acc_pct", None, "3-Task\nMean"),
    ]

    ax = axes[0]
    variants_a = [
        ("pf_instantaneous",       "PF",             SLATE),
        ("wo_marginal_graph_only", "Graph feedback", "#4C8EC4"),
        ("wo_graph_pf_plus",       "PF+",            ORANGE),
        ("full_dsteg",             "Full DSTEG",     GREEN),
    ]
    x = np.arange(len(task_cols))
    w = 0.19
    offsets = [-1.5 * w, -0.5 * w, 0.5 * w, 1.5 * w]
    for off, (vkey, label, col) in zip(offsets, variants_a):
        vals, errs = [], []
        for acc_c, sd_c, _ in task_cols:
            vals.append(float(t4.loc[vkey, acc_c]))
            errs.append(float(t4.loc[vkey, sd_c]) if sd_c is not None else mean_sd_3task[vkey][1])
        ax.bar(x + off, vals, width=w, yerr=errs, capsize=1.6, color=col,
               error_kw={"elinewidth": 0.65}, label=label, zorder=3)
    ax.set_xticks(x, [lbl for _, _, lbl in task_cols])
    ax.set(ylim=(0, 118), ylabel="Accuracy (%)", title="(a) Graph feedback and logit correction")
    ax.set_title("(a) Graph feedback and logit correction", pad=22)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, frameon=False,
              fontsize=6.1, handletextpad=0.3, columnspacing=0.7, borderaxespad=0)
    style_axis(ax)

    ax_b = axes[1]
    prevalence, teacher_mass = [], []
    for s in SEEDS:
        table = f4b[f4b["seed"] == s]
        assert len(table) == 1137
        prevalence.append(table["true_label"].value_counts(normalize=True).reindex(range(4), fill_value=0) * 100)
        shares = table.groupby("q_base_top")["eta"].sum().reindex(range(4), fill_value=0)
        teacher_mass.append(100 * shares / shares.sum())
        assert not (table["source_state"] == 1).any()
    assert_close(min(m.iloc[0] for m in teacher_mass), 96.81)
    assert_close(max(m.iloc[0] for m in teacher_mass), 97.24)
    assert all(m.iloc[1] == 0 for m in teacher_mass)

    for j, (series, label, color) in enumerate(
        [(prevalence, "Windows by true class", SLATE), (teacher_mass, "Weight by dominant class", GREEN)]
    ):
        vals = np.mean(series, axis=0)
        errs = np.std(series, axis=0, ddof=1)
        positions = x + (j - 0.5) * 0.36
        ax_b.bar(positions, vals, width=0.36, yerr=errs, capsize=1.5, color=color,
                 error_kw={"elinewidth": 0.65}, label=label, zorder=3)
        if j == 1:
            for pos, val, err in zip(positions, vals, errs):
                ax_b.text(pos, val + err + 2.5, f"{val:.2f}", ha="center", va="bottom", fontsize=5.3, color=GREEN)
    ax_b.set_xticks(x, ["N", "IR", "B", "OR"])
    ax_b.set(ylim=(0, 118), ylabel="Share (%)", xlabel=r"CWRU $1797\to1750$")
    ax_b.set_title("(b) Class-wise feedback coverage", pad=22)
    ax_b.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), frameon=False,
                fontsize=6.1, handletextpad=0.3, borderaxespad=0)
    style_axis(ax_b)

    ax_c = axes[2]
    ds_list = ["cwru", "pu", "kaist"]
    t5_dsteg = t5[t5["variant"] == "full_r0"].set_index("dataset")
    dsteg_runs = main_runs[main_runs["variant"] == "full_r0"]
    rf1_by_ds, vsup_by_ds = {}, {}
    for ds in ds_list:
        dsub = dsteg_runs[dsteg_runs["dataset"] == ds]
        rf1_arr = [float(dsub[dsub["seed"] == s]["target_relation_rule_f1_pct"].mean()) for s in SEEDS]
        vsup_arr = [float(dsub[dsub["seed"] == s]["target_support_edge_validity_pct"].mean()) for s in SEEDS]
        rf1_by_ds[ds] = (float(np.mean(rf1_arr)), float(np.std(rf1_arr, ddof=1)))
        vsup_by_ds[ds] = (float(np.mean(vsup_arr)), float(np.std(vsup_arr, ddof=1)))
        assert_close(rf1_by_ds[ds][0], t5_dsteg.loc[ds, "target_relation_rule_f1_pct"], tol=0.02)
        assert_close(vsup_by_ds[ds][0], t5_dsteg.loc[ds, "target_support_edge_validity_pct"], tol=0.02)

    xc = np.arange(3)
    wc = 0.34
    rf1_m = [rf1_by_ds[ds][0] for ds in ds_list]
    rf1_sd = [rf1_by_ds[ds][1] for ds in ds_list]
    vsup_m = [vsup_by_ds[ds][0] for ds in ds_list]
    vsup_sd = [vsup_by_ds[ds][1] for ds in ds_list]

    ax_c.bar(xc - wc / 2, rf1_m, width=wc, yerr=rf1_sd, capsize=2.0, color=BLUE,
             error_kw={"elinewidth": 0.7}, label="Rule-agreement F1", zorder=3)
    ax_c.bar(xc + wc / 2, vsup_m, width=wc, yerr=vsup_sd, capsize=2.0, color=GREEN,
             error_kw={"elinewidth": 0.7}, label=r"Support validity $V_{\mathrm{sup}}$", zorder=3)
    for idx in range(3):
        ax_c.text(xc[idx] - wc / 2 - 0.05, rf1_m[idx] + rf1_sd[idx] + 2.2, f"{rf1_m[idx]:.2f}",
                  ha="center", va="bottom", fontsize=5.1, color=BLUE)
        ax_c.text(xc[idx] + wc / 2 + 0.05, vsup_m[idx] + vsup_sd[idx] + 2.2, f"{vsup_m[idx]:.2f}",
                  ha="center", va="bottom", fontsize=5.1, color=GREEN)

    ax_c.set_xticks(xc, ["CWRU", "PU", "KAIST"])
    ax_c.set(ylim=(0, 118), ylabel="Score (%)", title="(c) Graph relation evaluation (90 runs)")
    ax_c.set_title("(c) Graph relation evaluation (90 runs)", pad=22)
    ax_c.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, frameon=False,
                fontsize=6.0, handletextpad=0.3, columnspacing=0.6, borderaxespad=0)
    style_axis(ax_c)

    save(fig, out_dir, "fig3_relation_contamination")


def make_fig5_governance(repo_root: Path, out_dir: Path):
    """Paper Fig. 5 (fig4_feedback_governance): WFR_w, PU 12 task gains, and PU reliability bins."""
    t5 = pd.read_csv(repo_root / "results/tables/complete/table5_feedback_and_memory_audit.csv")
    runs = pd.read_csv(repo_root / "results/runs/main_comparison_runs.csv")
    with gzip.open(repo_root / "results/figure_data/fig5c_pu_reliability_events.csv.gz", "rt", encoding="utf-8") as gz:
        f5c = pd.read_csv(gz)

    fig, axes = plt.subplots(
        1, 3, figsize=(7.15, 2.48),
        gridspec_kw={"width_ratios": [1.10, 1.18, 0.96], "wspace": 0.34},
    )

    ax = axes[0]
    methods_a = [
        ("conf_only", "Conf-only", SLATE),
        ("acp_style", "ACP-style", RED),
        ("pf",        "PF",        LIGHT_SLATE),
        ("full_r0",   "DSTEG",     GREEN),
    ]
    ds_list = ["cwru", "pu", "kaist"]
    x = np.arange(3)
    w = 0.19
    offsets = [-1.5 * w, -0.5 * w, 0.5 * w, 1.5 * w]
    for off, (vkey, lbl, col) in zip(offsets, methods_a):
        means, sds = [], []
        for ds in ds_list:
            sub = runs[(runs["variant"] == vkey) & (runs["dataset"] == ds)]
            seed_means = [float(sub[sub["seed"] == s]["wfr_weighted_pct"].mean()) for s in SEEDS]
            m_val, sd_val = float(np.mean(seed_means)), float(np.std(seed_means, ddof=1))
            ref_val = float(t5[(t5["variant"] == vkey) & (t5["dataset"] == ds)]["wfr_weighted_pct"].iloc[0])
            assert_close(m_val, ref_val, tol=0.02)
            means.append(m_val)
            sds.append(sd_val)
        ax.bar(x + off, means, width=w, yerr=sds, capsize=1.6, color=col,
               error_kw={"elinewidth": 0.65}, label=lbl, zorder=3)
        for i, (m_v, sd_v) in enumerate(zip(means, sds)):
            ax.text(x[i] + off, m_v + sd_v + 0.8, f"{m_v:.2f}", ha="center", va="bottom",
                    fontsize=5.2, rotation=90,
                    fontweight="bold" if vkey == "full_r0" else "normal",
                    color=GREEN if vkey == "full_r0" else INK)

    ax.set_xticks(x, ["CWRU", "PU", "KAIST"])
    ax.set(ylim=(0, 44.5), ylabel=r"$\mathrm{WFR}_w$ (%)", title=r"(a) Wrong-feedback rate $\mathrm{WFR}_w$")
    ax.set_title(r"(a) Wrong-feedback rate $\mathrm{WFR}_w$", pad=22)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, frameon=False,
              fontsize=6.0, handletextpad=0.3, columnspacing=0.6, borderaxespad=0)
    style_axis(ax)

    # Panel (b): PU 12 transfers gain recomputed directly from main_comparison_runs.csv
    ax_b = axes[1]
    pu_runs = runs[runs["dataset"] == "pu"].copy()
    pu_runs["pair_label"] = pu_runs["source"].map(PU_DOMAIN_MAP) + r"$\to$" + pu_runs["target"].map(PU_DOMAIN_MAP)
    pu_dsteg = pu_runs[pu_runs["variant"] == "full_r0"].set_index(["pair_label", "seed"])["after_accuracy_pct"]
    pu_pf_s = pu_runs[pu_runs["variant"] == "pf"].set_index(["pair_label", "seed"])["after_accuracy_pct"]
    pu_sd_s = pu_runs[pu_runs["variant"] == "sdalr_stream"].set_index(["pair_label", "seed"])["after_accuracy_pct"]

    pf_diff_stats, sd_diff_stats = {}, {}
    for pair in sorted(pu_runs["pair_label"].unique()):
        d_pf = [float(pu_dsteg.loc[(pair, s)] - pu_pf_s.loc[(pair, s)]) for s in SEEDS]
        d_sd = [float(pu_dsteg.loc[(pair, s)] - pu_sd_s.loc[(pair, s)]) for s in SEEDS]
        pf_diff_stats[pair] = (float(np.mean(d_pf)), float(np.std(d_pf, ddof=1)))
        sd_diff_stats[pair] = (float(np.mean(d_sd)), float(np.std(d_sd, ddof=1)))
    assert len(pf_diff_stats) == 12

    task_order = sorted(pf_diff_stats, key=lambda s: sd_diff_stats[s][0])
    yb = np.arange(len(task_order))
    ax_b.axvline(0.0, color="#6B747C", linestyle="--", linewidth=0.75, zorder=1)
    ax_b.errorbar([pf_diff_stats[t][0] for t in task_order], yb + 0.14,
                  xerr=[pf_diff_stats[t][1] for t in task_order], fmt="o", markersize=3.4,
                  color=BLUE, elinewidth=0.75, capsize=1.6, label="vs. PF", zorder=3)
    ax_b.errorbar([sd_diff_stats[t][0] for t in task_order], yb - 0.14,
                  xerr=[sd_diff_stats[t][1] for t in task_order], fmt="s", markersize=3.2,
                  color=RED, elinewidth=0.75, capsize=1.6, label="vs. SDALR (1-pass)", zorder=3)

    ax_b.set_yticks(yb, task_order)
    ax_b.set(xlabel="DSTEG accuracy gain (pp)", title="(b) PU transfer gains (12 tasks)")
    ax_b.set_title("(b) PU transfer gains (12 tasks)", pad=22)
    ax_b.legend(loc="lower center", bbox_to_anchor=(0.48, 1.01), ncol=2, frameon=False,
                fontsize=6.0, handletextpad=0.3, columnspacing=0.6, borderaxespad=0)
    style_axis(ax_b, grid_axis="x")

    # Panel (c): PU pooled empirical source-hypothesis correctness vs evidence score R_i
    ax_c = axes[2]
    r_all = f5c["reliability"].to_numpy()
    c_all = f5c["source_correct"].to_numpy()
    assert len(r_all) == 31104

    bins = np.linspace(0.0, 1.0, 6)
    bin_r, bin_acc = [], []
    for idx in range(5):
        lo, hi = bins[idx], bins[idx + 1]
        mask = (r_all >= lo) & (r_all <= hi if idx == 4 else r_all < hi)
        bin_r.append(float(r_all[mask].mean()))
        bin_acc.append(float(c_all[mask].mean()))

    ax_c.plot([0, 1], [0, 1], color=SLATE, linestyle="--", linewidth=0.8, label="Score = correctness")
    ax_c.plot(bin_r, bin_acc, marker="o", markersize=4.5, color=BLUE, linewidth=1.3, label="Observed", zorder=3)
    for rx, ay in zip(bin_r, bin_acc):
        ax_c.text(rx - 0.025, ay + 0.038, f"{ay * 100:.1f}%", ha="center", va="bottom", fontsize=5.8, color=BLUE)

    pu_ece = float(t5[(t5["variant"] == "full_r0") & (t5["dataset"] == "pu")]["reliability_ece"].iloc[0])
    assert_close(pu_ece, 0.235, tol=0.005)
    ax_c.text(0.03, 0.96, f"PU (36 runs, $n={len(r_all):,}$)\nMean per-run ECE = {pu_ece:.3f}",
              transform=ax_c.transAxes, ha="left", va="top", fontsize=5.7, color=INK, linespacing=1.15)
    ax_c.set(xlim=(0.0, 1.0), ylim=(0.0, 1.08),
             xlabel=r"Mean evidence score $R_i$ per bin",
             ylabel="Source-hypothesis correctness",
             title="(c) PU reliability audit")
    ax_c.set_title("(c) PU reliability audit", pad=22)
    ax_c.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, frameon=False,
                fontsize=6.0, handletextpad=0.3, columnspacing=0.6, borderaxespad=0)
    style_axis(ax_c)

    save(fig, out_dir, "fig4_feedback_governance")


def make_fig6_trace(repo_root: Path, out_dir: Path):
    """Paper Fig. 6 (fig6_feedback_trace): seed 2021 real traces for 3 selected tasks."""
    ex = pd.read_csv(repo_root / "results/tables/complete/table_evidence_chain_examples.csv")
    tr_all = pd.read_csv(repo_root / "results/figure_data/fig6_representative_traces_seed2021.csv")
    specs = [
        ("cwru",  r"(a) CWRU 1797$\to$1750",        "CWRU"),
        ("pu",    r"(b) PU P2$\to$P0",              "PU"),
        ("kaist", r"(c) KAIST 2$\to$0 N$\cdot$m",   "KAIST"),
    ]

    fig = plt.figure(figsize=(7.15, 3.40))
    gs = GridSpec(2, 6, figure=fig, height_ratios=[1.02, 0.96], hspace=0.58, wspace=0.56)
    fig.subplots_adjust(left=0.075, right=0.985, top=0.92, bottom=0.10)

    withheld_rates, passed_rates = [], []
    s_wrong_shares, eta_wrong_shares = [], []
    short_labels = []

    for col_idx, (ds_key, title, short_name) in enumerate(specs):
        ax = fig.add_subplot(gs[0, 2 * col_idx : 2 * col_idx + 2])
        sub = tr_all[tr_all["dataset"] == ds_key].sort_values("step")

        steps = sub["step"].to_numpy(dtype=int)
        s_i = sub["instant_support"].to_numpy(dtype=float)
        eta = sub["eta"].to_numpy(dtype=float)
        agree = (sub["source_state"].to_numpy() == sub["best_expert"].to_numpy())
        src_right = sub["source_correct"].to_numpy().astype(bool)

        withheld = float((~agree & ~src_right).sum() / (~src_right).sum() * 100.0)
        passed = float((agree & src_right).sum() / src_right.sum() * 100.0)
        s_w = float(s_i[~src_right].sum() / (s_i.sum() + 1e-12) * 100.0)
        eta_w = float(eta[~src_right].sum() / (eta.sum() + 1e-12) * 100.0)

        withheld_rates.append(withheld)
        passed_rates.append(passed)
        s_wrong_shares.append(s_w)
        eta_wrong_shares.append(eta_w)
        short_labels.append(short_name)

        ax.scatter(steps[src_right], eta[src_right], s=4.5, color=BLUE, alpha=0.65,
                   linewidths=0, label="Correct RF" if col_idx == 0 else None, zorder=2)
        ax.scatter(steps[~src_right], eta[~src_right], s=4.5, color=RED, alpha=0.65,
                   linewidths=0, label="Incorrect RF" if col_idx == 0 else None, zorder=3)

        sub_ex = ex[ex["dataset"] == ds_key]
        ann_offsets = {
            ("cwru",  "A"): (587, 0.78),
            ("cwru",  "B"): (140, 0.34),
            ("cwru",  "C"): (677, 0.095),
            ("pu",    "A"): (615, 0.57),
            ("pu",    "B"): (310, 0.57),
            ("pu",    "C"): (594, 0.11),
            ("kaist", "A"): (220, 0.56),
            ("kaist", "C"): (507, 0.10),
        }
        for _, row in sub_ex.iterrows():
            tag = row["case_group"][0]
            sx, sy = int(row["step"]), float(row["eta"])
            assert_close(eta[sx - 1], sy, tol=1e-4)
            ring_col = GREEN if tag == "A" else (ORANGE if tag == "B" else INK)
            ax.scatter([sx], [sy], s=26, facecolors="none", edgecolors=ring_col, linewidth=1.1, zorder=5)
            tx, ty = ann_offsets[(ds_key, tag)]
            ax.annotate(
                tag, xy=(sx, sy), xytext=(tx, ty),
                fontsize=6.4, fontweight="bold", color=ring_col, ha="center", va="center",
                bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.88),
                arrowprops=dict(arrowstyle="-", color=ring_col, lw=0.7, shrinkA=0, shrinkB=2),
                zorder=6,
            )

        ax.set(xlim=(-30, len(steps) + 30), ylim=(-0.05, 0.90), xlabel="Target stream step", title=title)
        if col_idx == 0:
            ax.set_ylabel(r"Feedback weight $\eta_i$")
            ax.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.88,
                      edgecolor="none", fontsize=6.0, markerscale=1.4, handletextpad=0.2)
        style_axis(ax)

    assert_close(withheld_rates[0], 50.17, tol=0.02)
    assert_close(withheld_rates[1], 33.39, tol=0.02)
    assert_close(withheld_rates[2], 100.00, tol=0.02)
    assert_close(passed_rates[0], 68.98, tol=0.02)
    assert_close(passed_rates[1], 92.90, tol=0.02)
    assert_close(passed_rates[2], 100.00, tol=0.02)
    assert_close(s_wrong_shares[0], 20.53, tol=0.02)
    assert_close(eta_wrong_shares[0], 20.48, tol=0.02)
    assert_close(s_wrong_shares[1], 43.73, tol=0.02)
    assert_close(eta_wrong_shares[1], 42.75, tol=0.02)

    ax_d = fig.add_subplot(gs[1, 0:3])
    xd = np.arange(3)
    wd = 0.34
    ax_d.bar(xd - wd / 2, withheld_rates, width=wd, color=RED, label=r"Incorrect RF withheld ($h_i\ne b_i$)", zorder=3)
    ax_d.bar(xd + wd / 2, passed_rates, width=wd, color=BLUE, label=r"Correct RF passed ($h_i=b_i$)", zorder=3)
    for i in range(3):
        ax_d.text(xd[i] - wd / 2 - 0.03, withheld_rates[i] + 2.5, f"{withheld_rates[i]:.2f}%", ha="center", va="bottom", fontsize=5.8, color=RED)
        ax_d.text(xd[i] + wd / 2 + 0.03, passed_rates[i] + 2.5, f"{passed_rates[i]:.2f}%", ha="center", va="bottom", fontsize=5.8, color=BLUE)
    ax_d.set_xticks(xd, short_labels)
    ax_d.set(ylim=(0, 144), ylabel="Share of events (%)", title=r"(d) Agreement test ($h_i=b_i$) selectivity")
    ax_d.legend(loc="upper center", ncol=2, frameon=False, fontsize=6.1, handletextpad=0.3, columnspacing=0.8)
    style_axis(ax_d)

    ax_e = fig.add_subplot(gs[1, 3:6])
    ax_e.bar(xd - wd / 2, s_wrong_shares, width=wd, color=CORAL, label=r"Original weight $s_i$", zorder=3)
    ax_e.bar(xd + wd / 2, eta_wrong_shares, width=wd, color=RED, label=r"Adjusted weight $\eta_i=s_i u_i$", zorder=3)
    for i in range(3):
        ax_e.text(xd[i] - wd / 2, s_wrong_shares[i] + 1.2, f"{s_wrong_shares[i]:.2f}%", ha="center", va="bottom", fontsize=6.2, color=INK)
        ax_e.text(xd[i] + wd / 2, eta_wrong_shares[i] + 1.2, f"{eta_wrong_shares[i]:.2f}%", ha="center", va="bottom", fontsize=6.2, color=RED, fontweight="bold")
    ax_e.set_xticks(xd, short_labels)
    ax_e.set(ylim=(0, 62), ylabel="Wrong-RF weight share (%)", title=r"(e) Wrong-RF weight share ($s_i$ vs. $\eta_i$)")
    ax_e.legend(loc="upper right", ncol=1, frameon=False, fontsize=6.2, handletextpad=0.3)
    style_axis(ax_e)

    save(fig, out_dir, "fig6_feedback_trace")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parents[1])
    p.add_argument("--out-dir", type=Path, default=None)
    p.add_argument("--figs", nargs="+", type=int, choices=[3, 4, 5, 6], default=[3, 4, 5, 6])
    args = p.parse_args()
    repo_root = args.repo_root.resolve()
    out_dir = args.out_dir.resolve() if args.out_dir else (repo_root / "outputs" / "figures")
    builders = {
        3: make_fig3_overview,
        4: make_fig4_ablation,
        5: make_fig5_governance,
        6: make_fig6_trace,
    }
    for fno in args.figs:
        builders[fno](repo_root, out_dir)


if __name__ == "__main__":
    main()
