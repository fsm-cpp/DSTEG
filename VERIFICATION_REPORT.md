# Open-Source Release Verification Report (CPU-Only)

> **Scope Disclosure:** **No training, adaptation, Colab execution, or GPU runs were performed during this release pass.** The offline reproduction commands were verified on CPU in an isolated copy without Google Drive or the training environment. Only the optional Fig. 1 check used an external recording (the official CWRU `100.mat`).

---

## 1. Provenance & Completeness Audit (`360/360` + `642/642` = `1,002` Cells)

Verified directly against the frozen manifests from the two official experiment batches (full machine-readable ledger in `results/manifest_completeness_audit.json`):

| Batch | Frozen Manifest | Manifest SHA-256 (prefix) | Planned Cells | Verified Completed | Missing / Extra / Duplicate / Mismatch | Status |
|---|---|---|---:|---:|---:|---|
| Batch 1 | `configs/manifests/r20261212_v5_jobs.csv` | `f71f7ab01793` | 360 | 360 | 0 / 0 / 0 / 0 | **PASS** |
| Batch 2 | `configs/manifests/r20261214_v5_addon_jobs.csv` | `0b82f76b2c77` | 642 | 642 | 0 / 0 / 0 / 0 | **PASS** |
| **Total** | **2 frozen manifests** | — | **1,002** | **1,002** | **0 / 0 / 0 / 0** | **PASS** |

- **No cross-version backfilling**: Zero results were borrowed from `v1`–`v4` or pilot/tuning runs.
- **No double-counting of ablation variants or derived controls**:
  - `results/runs/main_comparison_runs.csv` contains **990** `manifest_run` rows (`360` Batch 1 + `540` Batch 2 baselines + `90` Batch 2 `source_rf`) plus **90** `source_only` rows explicitly tagged `derived_pre_adaptation`.
  - `results/runs/ablation_3x3_bundle_runs.csv` (198 variant rows = 9 × 22) and `results/runs/sensitivity_3x3_bundle_runs.csv` (63 rows = 9 × 7) explicitly retain the **9 distinct `bundle_run_id`s** (with all 9 `equivalence_check.json` verified `true`).
  - `results/runs/benchmark_3x1_runs.csv` retains the **3 distinct `benchmark_run_id`s** (4 measured variants each = 12 rows).
  - `results/runs/pf_plus_matched_readout_runs.csv` preserves the **90** embedded `PF+` CPU readouts separately for full transparency (`86.21%` 3-benchmark mean, `83.56%` 30-task mean).

---

## 2. Independent Recomputation vs. Final Manuscript PDF

All main metrics, statistical tests, and tables were recomputed from scratch on CPU inside an isolated clean temporary directory using `scripts/verify_manifest_and_recompute.py` and `scripts/rebuild_tables.py` (with IEEE-754 exact `float_precision="round_trip"` CSV parsing so rational `1/375` task-mean rank ties match original JSON precision to `<1e-12`):

| Metric (Final Manuscript PDF) | Recomputed From `results/runs/` | Final PDF Value | Match |
|---|---:|---:|---|
| DSTEG 3-benchmark equal mean Acc / Macro-F1 | `86.8794%` / `86.0031%` | `86.88%` / `86.00%` | Exact |
| Source-only (ResNet) 3-benchmark equal mean Acc | `81.8124%` (`+5.07 pp` gain) | `81.81%` (`+5.07 pp`) | Exact |
| PF 3-benchmark equal mean Acc | `81.7377%` (`+5.14 pp` gain) | `81.74%` (`+5.14 pp`) | Exact |
| SDALR (20-epoch) 3-benchmark equal mean Acc | `85.8705%` | `85.87%` | Exact |
| DSTEG 30-task equal mean Acc / Macro-F1 | `84.2553%` / `83.2037%` | `84.26%` / `83.20%` | Exact |
| DSTEG PU benchmark mean Acc | `73.1867%` (rank #1) | `73.19%` | Exact |
| Negative transfer (`Δ < -1 pp` / `Δ < -3 pp`, all 90 runs) | DSTEG `5 / 1` (PF `21 / 18`, SDALR 1-pass `19 / 12`) | `5/90` (`1/90`), PF `21/90`, SDALR `19/90` | Exact |
| Paired Wilcoxon `p` (30 task means, unadjusted exploratory) | Source-only `0.000673`, PF `0.004897`, SDALR 1-pass `0.010109`, Tent `0.025139`, SHOT `0.032894`, DANN `0.043103`, SDALR 20-ep `0.261520` | `0.0007`, `0.0049`, `0.0101`, `0.0251`, `0.0329`, `0.0431`, `0.262` | Exact |
| CWRU `1797->1750` recall recovery (Graph feedback → Full DSTEG) | IR: `0.00% -> 53.55%`; Ball: `0.35% -> 87.23%` | `0.00% -> 53.55%`; `0.35% -> 87.23%` | Exact |
| Table 4 ablations (8 paper rows and 22 full-precision rows) | Max abs diff vs shipped CSV: `<1e-12` | Matches Table 4 and the full-precision ablation table | Exact |
| Supplementary ablation CSV (22 rows) | Max abs diff before rounding: `4.69e-5` | Matches the rounded values in the Supplementary CSV | Matches at reported precision |
| Table 5 Panels A & B (90-run feedback & graph audits) | Max abs diff vs shipped CSV: `<1e-12` | Matches Table 5 | Exact |
| Table 7 evidence chain (8 seed-2021 examples) | Recomputed directly from `fig6_representative_traces_seed2021.csv`; exact 8/8 match | Matches Table 7 | Exact |

---

## 3. Clean-Directory Figure & Table Rebuild Summary

| Final Paper Artifact | Rebuilt in Clean Isolated Dir? | Method / Provenance | External Data Dependency |
|---|---|---|---|
| **Table 3** (`paper_table3_overall_comparison.csv`) | **Yes** | **Recomputed from per-run records** (`main_comparison_runs.csv`) | None |
| **Table 4** (`paper_table4_ablation_8rows.csv`) & **Supplementary 22-row CSV** | **Yes** | **Recomputed from 9 bundle runs** (`ablation_3x3_bundle_runs.csv`) | None |
| **Table 5** (`paper_table5_feedback_and_memory_audit.csv`) | **Yes** | **Recomputed from 90-run records** (`main_comparison_runs.csv`); serialized graph sizes (`3.532 / 3.125 / 2.777 MiB`) read from saved `benchmark_3x1_runs.csv` | None |
| **Table 7** (`paper_table7_evidence_chain_examples.csv`) | **Yes** | **Recomputed from seed-2021 trace events** (`fig6_representative_traces_seed2021.csv`) | None |
| **Complete tables** (Sensitivity 7/5 rows, Negative Transfer 40 rows, Latency/VRAM 12 rows) | **Yes** | Sensitivity & Negative Transfer recomputed from run/bundle CSVs; Latency/VRAM formatted from saved 3-run `benchmark_3x1_runs.csv` | None |
| **Fig. 1** (`fig1_dsteg_architecture_vector.pdf`) | **Skipped offline; Yes when `--cwru-mat` supplied** | Native vector art + real CWRU `100.mat` DE/FE waveforms (refuses to simulate waveforms when absent) | **Requires official CWRU `100.mat`** |
| **Fig. 2** (`fig2_dsteg_mechanism_vector.pdf`) | **Yes** | Pure native vector art | None |
| **Fig. 3** (`fig5_three_dataset_overview.pdf`) | **Yes** | Plotted from recomputed Table 3, negative-transfer table, and 900 per-run deltas | None |
| **Fig. 4** (`fig3_relation_contamination.pdf`) | **Yes** | Plotted from recomputed 3-seed ablation SDs, 3,411 CWRU `1797->1750` events, and 90-run graph audits | None |
| **Fig. 5** (`fig4_feedback_governance.pdf`) | **Yes** | Plotted from recomputed per-run $\mathrm{WFR}_w$, recomputed PU 12-task paired gains, and 31,104 pooled PU reliability events | None |
| **Fig. 6** (`fig6_feedback_trace.pdf`) | **Yes** | Plotted from 3,201 seed-2021 per-event trace records and recomputed 8 Table-7 examples | None |

---

## 4. Hygiene, Privacy & Size Audit

- **Repository footprint**: 102 files, ~6.88 MiB total (no raw `.mat`/`.npz` datasets, no `.pt`/`.safetensors` weights, no `.whl` bundles, no `graph.json.gz`, no logs, no notebooks, no `__pycache__`). Git attributes preserve the exact bytes of the hash-checked manifests, splits, and target orders.
- **Privacy & path scan**: `0` occurrences of local workstation drive paths, cloud-drive mount paths, personal usernames, container hostnames, credentials, or non-paper dataset prefixes across all files.
- **Read-only guarantee**: Original G-drive releases, manuscript `.tex`/`.pdf`, and `Neurocomputing_Source.zip` were not modified.
