# Source Code Map and Method Implementation Taxonomy (`src/`)

## 1. Deduplication Provenance (`r20261212_v5` + `r20261214_v5_addon`)

The official results come from two sequential, non-overlapping experiment batches:
- **Batch 1 (`r20261212_v5`, 360 manifest cells)**: `full_r0` (DSTEG), `pf` (Protected Feedback), `sdalr_stream` (SDALR single-pass), and `sdalr_native` (SDALR 20-epoch). Entrypoint: `src/colab/run_jobs.py`.
- **Batch 2 (`r20261214_v5_addon`, 642 manifest cells)**: `source_rf` (90), six matched-checkpoint ResNet baselines (540), 3×3 ablation & sensitivity bundles (9 bundles), and 3 steady-state latency/memory benchmarks (3). Entrypoint: `src/colab/addon/run_addon_jobs.py`.

A byte-for-byte SHA-256 comparison confirmed that **all 70 shared files** between `r20261212_v5` and `r20261214_v5_addon` are **100% identical (0 differing files)**, and `r20261214_v5_addon` strictly adds the `colab/addon/` module without modifying any Batch-1 source file. No blind overwrite occurred.

---

## 2. Method Taxonomy: Proposed vs. Controls vs. Reimplementations vs. Protocol Variants

| Paper Method | Manifest Variant | Category | Source Implementation |
|---|---|---|---|
| **DSTEG (Proposed)** | `full_r0` | Proposed method | `src/run_dsteg.py`, `src/utils/dynamic_note_evidence_memory.py`, `src/utils/shared_resnet_head.py`, `src/utils/diagnostic_hypothesis.py`, `src/models/MomentHierarchical.py` |
| **Protected Feedback (PF)** | `pf` | Current-window verification control (no graph memory or logit correction) | `src/run_dsteg.py`, `src/utils/shared_resnet_head.py` (with embedded `PF+` CPU readout recorded in `metrics.json`) |
| **Source-only (ResNet)** | `source_only` | Unadapted matched 1D-ResNet-18 checkpoint baseline | Pre-adaptation evaluation from `full_r0` (identical across all 11 ResNet-based methods per `(dataset, source, seed)`) |
| **Source-RF ($H_s$)** | `source_rf` | Standalone frozen 300-tree vibration-descriptor random forest | `src/colab/addon/run_source_rf.py`, `src/utils/diagnostic_hypothesis.py` |
| **Conf-only** | `conf_only` | Frozen self-distillation control (targets $\mathbf{p}_i^0$, weight $\max_k p_i^0(k)$) | `src/colab/addon/run_resnet_baselines.py` (`_adapt_conf_only`) |
| **SDALR (single-pass)** | `sdalr_stream` | **Reimplementation + streaming protocol variant** of SDALR (1 causal pass, batch size 64) | `src/colab/sdalr_core.py`, `src/colab/run_sdalr.py` |
| **SDALR (20-epoch)** | `sdalr_native` | **Reimplementation** of native 20-epoch offline SDALR (4 pseudo-label refreshes + class-balanced augmentation) | `src/colab/sdalr_core.py`, `src/colab/run_sdalr.py` |
| **DANN-style** | `dann_style` | **Protocol-adapted baseline** (GRL 0.3, labeled source mini-batches, 1 target pass, batch size 12) | `src/colab/addon/run_resnet_baselines.py` |
| **CDAN-style** | `cdan_style` | **Protocol-adapted baseline** (class-conditional domain discriminator, GRL 0.3, batch size 12) | `src/colab/addon/run_resnet_baselines.py` |
| **SHOT-style** | `shot_style` | **Protocol-adapted baseline** (frozen source-prototype pseudo-labeling w=0.3 + entropy + diversity, batch size 12) | `src/colab/addon/run_resnet_baselines.py` |
| **Tent-style** | `tent_style` | **Protocol-adapted baseline** (updating all 1D BatchNorm affine parameters via target entropy, batch size 12) | `src/colab/addon/run_resnet_baselines.py` |
| **ACP-style** | `acp_style` | **Protocol-adapted baseline** (prototype warmup on first $\min(500,T)$ windows + 1-pass head/prototype agreement $\ge 0.70$, hard prototype pseudo-labels) | `src/colab/addon/run_resnet_baselines.py` (`_adapt_acp_style`) |
| **3×3 Ablation (22 variants), Sensitivity (7 settings), Steady-state Resource Benchmark** | `bundle_3x3`, `steady_state_bench` | Official ablation, sensitivity, and steady-state latency/VRAM/graph-size measurement scripts | `src/colab/addon/run_ablation_and_sensitivity_3x3.py`, `src/colab/addon/addon_config.py` |
| **Offline Feedback & Graph Audit** | — | Post-adaptation offline computation of $\mathrm{WFR}_w$, $\mathrm{EFA}_w$, Rule-agreement F1, $V_{\mathrm{sup}}$, and ECE | `src/scripts/paper_experiments/audit_target_feedback.py` (invoked by `src/colab/run_jobs.py`) |

---

## 3. Note on Retained Utility Module Filenames

Two helper modules—`src/utils/flywheel_runtime_profile.py` and `src/utils/flywheel_static_inference.py`—retain their historical filenames because they are imported directly by `src/run_dsteg.py`, `src/data_provider/data_loader.py`, and `src/scripts/paper_experiments/audit_target_feedback.py`, and `utils/flywheel_runtime_profile.py` is checksummed by `src/colab/addon/validate_addon.py`. **No proprietary or non-public data are included anywhere in this repository.**
