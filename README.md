# DSTEG: What Verified Feedback Misses — Coverage-Aware Adaptation with a Dynamic Evidence Graph for Cross-Condition Bearing Fault Diagnosis

Official reproducibility candidate repository for the *Neurocomputing* manuscript:

> **What Verified Feedback Misses: Coverage-Aware Adaptation with a Dynamic Evidence Graph for Cross-Condition Bearing Fault Diagnosis**
>
> Simo Feng, Jinsong Yu, Zhanbao Gao (Beihang University)

This repository is organized to support two distinct workflows:
1. **Offline CPU Verification & Table/Figure Reproduction (Verified in this release):** Verify the provenance of all 1,002 official experiment manifest cells (`r20261212_v5`: 360 + `r20261214_v5_addon`: 642), independently recompute all main metrics, statistical tests, and tables from lightweight per-run records, and redraw Paper Figs. 2–6 on CPU with **zero GPU, Colab, Google Drive, or raw dataset downloads** (Fig. 1 additionally requires downloading the official CWRU `100.mat` recording so that its top-panel waveforms remain genuine experimental measurements).
2. **Training & Adaptation (Not re-run in this release pass):** Deduplicated experiment code, frozen splits, deterministic stream orders, and both job manifests. Running these experiments requires separately obtaining the source recordings and pretrained `MOMENT-1-small` weights and converting the recordings to the documented input layout.

---

## Repository Structure

```text
.
├── README.md                             # This file
├── LICENSE / LEGAL.md                    # Apache-2.0 license and legal notice
├── THIRD_PARTY_LICENSES.md               # Official download URLs & license notes for CWRU, PU, KAIST, MOMENT-1-small
├── RELEASE_MANIFEST_AND_EXCLUSIONS.md    # Complete inclusion/exclusion ledger and v5/addon deduplication proof
├── VERIFICATION_REPORT.md                # Clean-directory CPU verification report against final Neurocomputing.pdf
├── requirements.txt                      # Lightweight CPU requirements for offline reproduction
├── configs/
│   ├── protocol_summary.json             # Consolidated protocol, 30 directed tasks, 3 seeds, hyperparameters
│   ├── hardware_and_environment.json     # Anonymized original GPU/CUDA/Python/library versions from completed runs
│   ├── requirements_colab.txt            # Exact Colab Linux training dependencies
│   ├── env_reference_windows.txt         # Reference Windows environment snapshot
│   ├── splits.csv / splits_summary.json  # Frozen 18,353-window train/val/test split ledger
│   ├── target_orders.json / .sha256      # Frozen deterministic target stream orderings (33 streams)
│   ├── manifests/                        # Frozen Batch-1 (360) and Batch-2 (642) manifests & SHA-256 checksums
│   └── preprocessing/                    # Data preparation guide + split & stream-order generation scripts
├── src/                                  # Deduplicated official DSTEG, baselines, ablation, sensitivity & audit code
├── results/
│   ├── manifest_completeness_audit.json  # Full 360/360 + 642/642 manifest verification audit
│   ├── runs/                             # Lightweight per-run CSVs (main, embedded PF+, 3x3 ablation, 3x3 sensitivity, 3x1 benchmark)
│   ├── tables/
│   │   ├── complete/                     # Complete unpruned official tables (all 22 ablations, 7 sensitivity, latency/VRAM, 40 negative-transfer rows, v5 tables)
│   │   └── paper/                        # Paper-selected concise tables matching Neurocomputing.pdf + Supplementary 22-row CSV
│   └── figure_data/                      # Minimal event/trace slices required to redraw Figs. 4(b), 5(c), and 6 offline
└── scripts/
    ├── verify_manifest_and_recompute.py  # Independent CPU metric & Wilcoxon test recomputation and assertions
    ├── rebuild_tables.py                 # Rebuilds complete/ and paper/ CSVs from results/runs/ and figure_data/
    ├── build_architecture_figure.py      # Paper Fig. 1 (requires official CWRU 100.mat; never simulates waveforms)
    ├── build_mechanism_figure.py         # Paper Fig. 2 (pure native vector graphic)
    ├── build_paper_figures.py            # Paper Figs. 3-6 (strictly repo-relative paths)
    └── run_all_offline_reproduction.py   # One-command CPU entrypoint for verification + tables + figures
```

---

## Part A: Rebuilding Tables and Figures From Shipped Results (CPU-Only, Verified)

### 1. Install Lightweight CPU Dependencies
```bash
pip install -r requirements.txt
```

### 2. Run Full Offline Verification, Table Rebuild, and Figure Rebuild
```bash
python scripts/run_all_offline_reproduction.py
```
This runs four steps into `outputs/` (without modifying `results/`):
1. `scripts/verify_manifest_and_recompute.py` — verifies manifest SHA-256 checksums, confirms all **1,002** distinct manifest `run_id`s (`360` Batch 1 + `642` Batch 2), recomputes benchmark-equal means, 30-task means, 3-seed sample SDs, negative-transfer counts, paired Wilcoxon tests, feedback/graph audits, 22-row ablations, CWRU per-class recall recovery, and 8 evidence-chain examples from `results/runs/` and `results/figure_data/`.
2. `scripts/rebuild_tables.py` — regenerates all tables in `outputs/rebuilt_tables/{complete,paper}/` and asserts numerical match against `results/tables/`.
3. `scripts/build_mechanism_figure.py` — regenerates **Fig. 2** (`fig2_dsteg_mechanism_vector.pdf/.png`).
4. `scripts/build_paper_figures.py` — regenerates **Figs. 3–6** (`fig5_three_dataset_overview`, `fig3_relation_contamination`, `fig4_feedback_governance`, `fig6_feedback_trace`).

### 3. Rebuilding Fig. 1 With Official CWRU Waveforms
The top panel of **Fig. 1** displays real drive-end and fan-end waveforms from the official CWRU 48 kHz Normal Baseline file `100.mat` (`X100_DE_time`, `X100_FE_time`). Because raw third-party dataset files are not redistributed here, **Fig. 1 is skipped automatically unless `100.mat` is provided** (simulated waveforms are strictly disallowed).

To rebuild Fig. 1:
1. Download `100.mat` from the [CWRU Bearing Data Center](https://engineering.case.edu/bearingdatacenter) (48 kHz Normal Baseline, 3 hp / 1730 r/min).
2. Place it at `data/raw/cwru/100.mat` or pass its path explicitly:
```bash
python scripts/build_architecture_figure.py --cwru-mat path/to/100.mat --out-dir outputs/figures
```

---

## Manuscript Figure & Table Mapping (Final PDF Numbering)

| Final Paper Item | Shipped Input File(s) | Generating Script | Provenance Category |
|---|---|---|---|
| **Fig. 1** (`fig1_dsteg_architecture_vector.pdf`) | Official external CWRU `100.mat` (`X100_DE_time`, `X100_FE_time`) | `scripts/build_architecture_figure.py` | Native vector + **external official CWRU download** |
| **Fig. 2** (`fig2_dsteg_mechanism_vector.pdf`) | None (pure native vector art) | `scripts/build_mechanism_figure.py` | Self-contained native vector |
| **Fig. 3** (`fig5_three_dataset_overview.pdf`) | `results/runs/main_comparison_runs.csv`, `results/tables/complete/{table3_overall_comparison,table_negative_transfer_all_methods}.csv` | `scripts/build_paper_figures.py --figs 3` | Recomputed per-run deltas + recomputed summary tables |
| **Fig. 4** (`fig3_relation_contamination.pdf`) | `results/runs/{ablation_3x3_bundle_runs,main_comparison_runs}.csv`, `results/figure_data/fig4b_cwru_1797_to_1750_events.csv`, `results/tables/paper/paper_table4_ablation_8rows.csv`, `results/tables/complete/table5_feedback_and_memory_audit.csv` | `scripts/build_paper_figures.py --figs 4` | Recomputed 3-seed ablation SDs, per-event class shares & 90-run graph audits |
| **Fig. 5** (`fig4_feedback_governance.pdf`) | `results/runs/main_comparison_runs.csv`, `results/figure_data/fig5c_pu_reliability_events.csv.gz`, `results/tables/complete/table5_feedback_and_memory_audit.csv` | `scripts/build_paper_figures.py --figs 5` | Recomputed per-run $\mathrm{WFR}_w$, PU paired gains & 31,104 pooled PU reliability events |
| **Fig. 6** (`fig6_feedback_trace.pdf`) | `results/figure_data/fig6_representative_traces_seed2021.csv`, `results/tables/complete/table_evidence_chain_examples.csv` | `scripts/build_paper_figures.py --figs 6` | Recomputed from seed-2021 per-event traces (3,201 events) |
| **Table 1** (Datasets & tasks) | `configs/splits_summary.json`, `configs/protocol_summary.json` | Protocol specification | Frozen split ledger (`18,353` windows) |
| **Table 2** (Implementation settings) | `configs/protocol_summary.json`, `src/colab/protocol_config.py`, `src/colab/addon/addon_config.py` | Protocol specification | Exact source hyperparameters |
| **Table 3** (12-method overall comparison + Wilcoxon) | `results/runs/main_comparison_runs.csv` | `scripts/rebuild_tables.py` → `paper_table3_overall_comparison.csv` | **Recomputed from per-run records** (990 manifest runs + 90 derived pre-adaptation rows) |
| **Table 4** (8-row core ablation) & **Supplementary CSV** (22-row full ablation) | `results/runs/ablation_3x3_bundle_runs.csv` | `scripts/rebuild_tables.py` → `paper_table4_ablation_8rows.csv`, `Supplementary_ablation_results_22rows.csv` | **Recomputed from 9 bundle runs** (each bundle evaluates 22 variants under verified 0-sample equivalence) |
| **Table 5** (Panel A feedback quality & Panel B graph evaluation + serialized active graph size) | `results/runs/main_comparison_runs.csv` + `results/runs/benchmark_3x1_runs.csv` (`active_memory_mib` for serialized size) | `scripts/rebuild_tables.py` → `paper_table5_feedback_and_memory_audit.csv`, `table7_latency_and_resources.csv` | **Recomputed from 90-run audits** + saved 3-run steady-state serialized size records |
| **Table 6** (Supervision & adaptation protocols) | `src/README.md`, `src/colab/addon/export_final_paper_tables.py` | Protocol summary | Method design summary |
| **Table 7** (8 per-event feedback examples, seed 2021) | `results/figure_data/fig6_representative_traces_seed2021.csv` | `scripts/rebuild_tables.py` → `paper_table7_evidence_chain_examples.csv` | **Recomputed from seed-2021 per-event trace records** |
| **Complete Additional Tables** (Sensitivity 7/5 rows, Latency/VRAM 12 rows, Full negative transfer 40 rows, 90-run PF+ readout) | `results/runs/{sensitivity_3x3_bundle_runs,benchmark_3x1_runs,main_comparison_runs,pf_plus_matched_readout_runs}.csv` | `scripts/rebuild_tables.py` → `complete/` | Preserved in full alongside paper-selected subsets |

---

## Part B: Running Training and Adaptation Experiments From Scratch (GPU)

> **Important Disclosure:** End-to-end training and adaptation from raw datasets were **NOT re-run** during the preparation of this open-source release package. The shipped results in `results/` were verified directly against the original frozen completed outputs from `r20261212_v5` (360 runs) and `r20261214_v5_addon` (642 runs) executed on NVIDIA Tesla T4 GPUs (see `configs/hardware_and_environment.json`).

If you wish to execute the full 1,002-cell experimental grid on a CUDA GPU:
1. Install PyTorch with CUDA plus `configs/requirements_colab.txt` (including `momentfm==0.1.5`).
2. Download the three public bearing datasets and `AutonLab/MOMENT-1-small` and prepare the inputs following [`configs/preprocessing/DATA_PREPARATION.md`](configs/preprocessing/DATA_PREPARATION.md). In Bash, set these paths from the repository root before running the commands below:
```bash
DATA_ROOT=./data
WORK_ROOT=./work
OUTPUT_ROOT=./outputs/experiments
```
3. Run Batch 1 (`r20261212_v5`, 360 runs: `full_r0`, `pf`, `sdalr_stream`, `sdalr_native`):
```bash
python src/colab/run_jobs.py \
  --manifest configs/manifests/r20261212_v5_jobs.csv \
  --splits_summary configs/splits_summary.json \
  --target_orders configs/target_orders.json \
  --data_root "$DATA_ROOT" \
  --work_root "$WORK_ROOT/v5" \
  --drive_artifacts "$OUTPUT_ROOT/artifacts/r20261212_v5" \
  --drive_completed "$OUTPUT_ROOT/completed/r20261212_v5"
```
4. Run Batch 2 (`r20261214_v5_addon`, 642 runs: `source_rf`, 6 ResNet baselines, 9 `3x3` ablation/sensitivity bundles, 3 steady-state resource benchmarks) reusing Batch 1's frozen source checkpoints:
```bash
python src/colab/addon/run_addon_jobs.py \
  --manifest configs/manifests/r20261214_v5_addon_jobs.csv \
  --splits_summary configs/splits_summary.json \
  --data_root "$DATA_ROOT" \
  --work_root "$WORK_ROOT/v5_addon" \
  --drive_artifacts_v5 "$OUTPUT_ROOT/artifacts/r20261212_v5" \
  --drive_completed_v5 "$OUTPUT_ROOT/completed/r20261212_v5" \
  --drive_completed_addon "$OUTPUT_ROOT/completed/r20261214_v5_addon" \
  --drive_analysis_addon "$OUTPUT_ROOT/analysis/r20261214_v5_addon" \
  --stage all
```
5. Export combined tables from the completed run directories. Prepare a local copy of the manifest files under the original names expected by the exporter:
```bash
RELEASE_DIR="$WORK_ROOT/export_manifest"
mkdir -p "$RELEASE_DIR"
cp configs/manifests/r20261214_v5_addon_jobs.csv "$RELEASE_DIR/addon_jobs.csv"
cp configs/manifests/r20261214_v5_addon_jobs.sha256 "$RELEASE_DIR/addon_jobs.sha256"
cp configs/splits_summary.json "$RELEASE_DIR/splits_summary.json"
python src/colab/addon/export_final_paper_tables.py \
  --release_dir "$RELEASE_DIR" \
  --v5_completed_dir "$OUTPUT_ROOT/completed/r20261212_v5" \
  --addon_completed_dir "$OUTPUT_ROOT/completed/r20261214_v5_addon" \
  --out_dir "$OUTPUT_ROOT/analysis/r20261214_v5_addon"
```

---

## Citation & License

- Code license: Apache License 2.0 (`LICENSE`).
- Third-party datasets and pretrained weights remain subject to their respective upstream licenses (`THIRD_PARTY_LICENSES.md`).
