# Release Inclusion & Exclusion Manifest

This document records the exact provenance, deduplication check, and inclusion/exclusion rationale for every artifact in `open_source_release`. All files were copied **read-only** from the official frozen releases `r20261212_v5` (360 cells) and `r20261214_v5_addon` (642 cells); no official result archives, manuscript `.tex`/`.pdf` files, or submission ZIP files were modified.

---

## 1. Deduplication Audit Between `r20261212_v5` and `r20261214_v5_addon`

Before combining the two experiment batches, a byte-for-byte SHA-256 comparison was performed across both official release tarballs (`src_bundle.tar.gz`) and shared configuration files:

| Component | `r20261212_v5` | `r20261214_v5_addon` | SHA-256 Comparison Result | Action Taken |
|---|---:|---:|---|---|
| Shared source files in `src_bundle.tar.gz` | 70 files | 70 overlapping + 12 new files | **70/70 byte-identical (0 differing)** | Kept single deduplicated copy of active files + 12 addon files; no blind overwrite |
| `splits.csv` | 18,353 rows (`dd9d691e...`) | 18,353 rows (`dd9d691e...`) | Identical | Stored once in `configs/splits.csv` |
| `splits_summary.json` | `0f998761...` | `0f998761...` | Identical | Stored once in `configs/splits_summary.json` |
| `target_orders.json` / `.sha256` | `9370088f...` | `9370088f...` | Identical | Stored once in `configs/target_orders.json` |
| `requirements_colab.txt`, `env_reference_windows.txt` | `748fb655...`, `a8875dbd...` | Identical | Identical | Stored once in `configs/` |
| Batch manifests (`jobs.csv` vs `addon_jobs.csv`) | 360 cells (`f71f7ab0...`) | 642 cells (`0b82f76b...`) | Disjoint batches | **Both preserved separately** under `configs/manifests/` |

---

## 2. Included Items (Upload Candidate Inventory)

| Path in Candidate Repo | Source / Provenance | Purpose & Scope |
|---|---|---|
| `README.md`, `THIRD_PARTY_LICENSES.md`, `RELEASE_MANIFEST_AND_EXCLUSIONS.md`, `VERIFICATION_REPORT.md`, `requirements.txt` | Authored for this public release | Clear workflow separation (offline CPU rebuild vs. from-scratch GPU run), third-party license notices, provenance manifest, and verification report |
| `LICENSE`, `LEGAL.md` | Official `r20261212_v5` / `r20261214_v5_addon` release | Apache-2.0 code license and legal notice |
| `src/` (42 Python files + `src/README.md`) | Deduplicated from `r20261212_v5` + `r20261214_v5_addon` (`run_dsteg.py`, `colab/*`, `colab/addon/*`, `data_provider/*`, `layers/*`, `models/*`, `utils/*`, `scripts/paper_experiments/audit_target_feedback.py`) | Complete DSTEG, PF, SDALR (1-pass & 20-epoch), Conf-only, DANN/CDAN/SHOT/Tent/ACP-style, Source-RF, 3×3 ablation/sensitivity, steady-state benchmark, and offline audit code. One unused legacy default string (`--release`) in `audit_target_feedback.py` was sanitized to `""` |
| `configs/manifests/*` (8 files) | Official `r20261212_v5` & `r20261214_v5_addon` releases | Frozen 360-cell and 642-cell manifests, `.sha256` files, expected summaries, and release manifests |
| `configs/{splits.csv, splits_summary.json, target_orders.json, target_orders.sha256, requirements_colab.txt, env_reference_windows.txt}` | Shared frozen configs (identical across both releases) | Exact split boundaries, stream orders, and dependency pins |
| `configs/protocol_summary.json`, `configs/hardware_and_environment.json` | Consolidated from protocol configs & anonymized completed `versions.json` (container hostnames/timestamps stripped) | Machine-readable protocol spec + original NVIDIA Tesla T4 / CUDA 13.0 / PyTorch 2.14.1 environment record |
| `configs/preprocessing/{DATA_PREPARATION.md, generate_splits.py, target_orders.py}` | Official split/order scripts + documented official download/schema steps | Preprocessing scripts, `A -> B` directed task list, train/val/test split rules, and CWRU `100.mat` instructions for Fig. 1 |
| `results/manifest_completeness_audit.json` | Generated from read-only verification of all 360 + 642 completed runs | Machine-readable 1,002-cell completeness & zero-missing/duplicate/mismatch ledger |
| `results/runs/main_comparison_runs.csv` | Extracted from 360 `v5` + 540 `addon/baselines` + 90 `addon/source_rf` completed runs (+ 90 `source_only` rows explicitly tagged `derived_pre_adaptation`) | Lightweight per-run accuracy, Macro-F1, deltas, per-class recall, feedback quality, and graph audit records |
| `results/runs/pf_plus_matched_readout_runs.csv` | Extracted from embedded `matched_pf_plus` CPU readouts in the 90 `v5` PF `metrics.json` files | Full 90-run matched PF+ reference (kept separate from manifest run counts and not hidden) |
| `results/runs/{ablation_3x3_bundle_runs, sensitivity_3x3_bundle_runs}.csv` | Extracted from the 9 `ablation_3x3` bundle runs (22 ablation variants + 7 sensitivity settings per bundle) | Explicit `bundle_run_id` traceability so 22 variants inside 1 bundle are never miscounted as 22 independent manifest runs |
| `results/runs/benchmark_3x1_runs.csv` | Extracted from the 3 `steady_state_bench` runs (4 variants each) | Complete steady-state latency, throughput, VRAM, and serialized active graph size records |
| `results/tables/complete/*` (11 CSVs) | Official `analysis/r20261212_v5` & `analysis/r20261214_v5_addon` exports | Complete unpruned tables: 12-method comparison, full 22-row ablation, full 7-row sensitivity, latency/VRAM benchmark, 40-row negative transfer, feedback audit, evidence chain, and Batch-1 4-method tables |
| `results/tables/paper/*` (6 CSVs) | Official paper-selected tables + manuscript `Supplementary_ablation_results.csv` | Exact paper-selected subsets (Tables 3, 4, 5, 7, 5-row sensitivity, and 22-row Supplementary ablation table) |
| `results/figure_data/*` (3 compact files) | Extracted minimal columns from CWRU `1797->1750` (3 seeds), PU DSTEG (36 runs, `.csv.gz`), and 3 seed-2021 traces | Enables 100% offline CPU redraw of Figs. 3–6 and Table 7 without shipping giant raw run directories |
| `scripts/*` (6 Python scripts) | Refactored repo-relative versions of verification, table rebuild, and manuscript figure scripts | Zero G-drive/machine paths; CPU-only verification, table rebuild, and Fig. 1–6 drawing entrypoints |

---

## 3. Excluded Items (Explicitly Omitted From Public Upload)

| Excluded Category | Original Location / Examples | Reason for Exclusion |
|---|---|---|
| **Raw bearing datasets & preprocessed `.npz` archives** | `inputs/v20261209_bearing3/{cwru,pu,kaist_pilot}.tar.gz` (~1.37 GB), `CWRU_100.mat` (~7.8 MB) | Third-party datasets without blanket redistribution license; users must download directly from official CWRU, PU, and KAIST portals (`THIRD_PARTY_LICENSES.md`, `DATA_PREPARATION.md`). Fig. 1 refuses to simulate waveforms when `100.mat` is absent. |
| **Pretrained foundation model weights** | `inputs/v20261209_bearing3/moment_1_small.tar.gz` (~141 MB) | Third-party weights (`AutonLab/MOMENT-1-small`, MIT License); download directly from Hugging Face. |
| **Bundled wheel files & virtual environments** | `releases/*/wheels/momentfm-0.1.5-py3-none-any.whl`, local `.venv*` | Third-party packaged wheel / platform-specific environment; install via `pip` using `requirements.txt` / `configs/requirements_colab.txt`. |
| **Full 1,002 completed run directories & giant artifacts** | `completed/r20261212_v5/*` & `completed/r20261214_v5_addon/*`, all `graph.json.gz` (~24 MB each), `replay_bundle.pt`, `source_cache.pt`, `adaptation_trace.jsonl`, `target_feedback_events.csv` (full), `target_input_order.json`, `command.txt` | Multi-gigabyte intermediate checkpoints/graphs/traces; all necessary scalar metrics and minimal figure-event slices were extracted into `results/runs/` and `results/figure_data/`, and giant files were excluded. |
| **Run logs, failure/temp directories, caches** | `logs/*`, `*.log`, `__pycache__/`, `.ipynb_checkpoints/`, `artifacts/*` | Runtime logs and environment caches not needed for reproduction and prone to leaking host/session paths. |
| **Google Drive / Colab launcher notebooks** | `colab/run_experiments*.ipynb`, `colab/run_addon*.ipynb` | Hardcoded to Colab Drive mount layouts and pre-bundled Drive tarballs/wheels; underlying platform-independent CLI runners (`src/colab/run_jobs.py` and `src/colab/addon/run_addon_jobs.py`) are preserved in `src/`. |
| **Pre-v5 releases and local pilot/staging/tuning folders** | `releases/r20261209_v1..v4`, `tuning/*`, internal planning memos, and local staging/pilot/tuning work directories | Exploratory/superseded drafts and internal work directories outside the official `r20261212_v5` + `r20261214_v5_addon` basis. |
| **Legacy non-paper scripts & internal tests** | `scripts/cloud_setup/*`, `scripts/paper_experiments/*` (except `audit_target_feedback.py`), `tests/*` | Pre-v5/v8 legacy orchestrators, internal cloud asset packager containing non-paper path prefixes, and internal tests containing hardcoded local workstation test paths. |
| **Manuscript source & submission archive** | `Neurocomputing.tex`, `Neurocomputing.pdf`, `Neurocomputing_Source.zip` | Kept separate from the code release repository; manuscript Data Availability link will only be added after the repository is publicly live. |
