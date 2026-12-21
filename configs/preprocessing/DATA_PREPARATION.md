# Data Preparation, Directed Tasks, and Split Protocol

Raw vibration recordings and pretrained model weights are **not** redistributed in this repository. Follow the steps below to obtain the official public datasets and pretrained MOMENT-1-small weights if you plan to run training/adaptation from scratch or redraw Fig. 1 with real CWRU waveforms.

---

## 1. Official Downloads

1. **CWRU Bearing Dataset (48 kHz DE + FE)**
   - Official portal: https://engineering.case.edu/bearingdatacenter
   - Required recordings: 16 `.mat` files covering 4 operating speeds (`1730`, `1750`, `1772`, `1797` r/min corresponding to 3, 2, 1, 0 hp motor load) × 4 health states:
     - `Normal` (`100.mat` for 1730 r/min, `99.mat` for 1750 r/min, `98.mat` for 1772 r/min, `97.mat` for 1797 r/min)
     - `IR_21_DE48` (0.021" inner-race fault, 48 kHz drive-end)
     - `B_21_DE48` (0.021" ball fault, 48 kHz drive-end)
     - `OR@6_21_DE48` (0.021" outer-race fault centered at 6 o'clock, 48 kHz drive-end)
   - **For Paper Fig. 1 only**: Download the official 48 kHz Normal Baseline file `100.mat` (containing MATLAB variables `X100_DE_time` and `X100_FE_time`) and place it at `data/raw/cwru/100.mat` (or pass `--cwru-mat PATH` to `scripts/build_architecture_figure.py`).

2. **Paderborn University (PU) Bearing Dataset (64 kHz)**
   - Official portal: https://mb.uni-paderborn.de/en/kat/research/bearing-datacenter
   - Operating conditions (`P0`–`P3`): `N09_M07_F10` (`P0`), `N15_M07_F10` (`P1`), `N15_M01_F10` (`P2`), `N15_M07_F04` (`P3`).
   - 9 single-condition bearing instances (3 per class):
     - Class 0 (Normal): `K001`, `K002`, `K003`
     - Class 1 (Outer-race damage): `KA01`, `KA03`, `KA05`
     - Class 2 (Inner-race damage): `KI01`, `KI03`, `KI05`
   - 20 acquisitions of 4 s each per `(operating_condition, bearing_instance)`.

3. **KAIST Bearing Dataset (25.6 kHz, Housing A)**
   - Reference: W. Jung et al., *Data in Brief*, vol. 48, 109049, 2023 (DOI: `10.1016/j.dib.2023.109049`).
   - Varying-load recordings used here: https://doi.org/10.17632/ztmf3m7h5x.6
   - Operating loads: `0Nm`, `2Nm`, `4Nm` at 3010 r/min.
   - 3 states (2:1:1 normal-to-fault window ratio): `Normal`, `BPFI_10` (1.0 mm inner-race crack), `BPFO_10` (1.0 mm outer-race crack), dual-channel Housing A `(x, y)` vibration signals.

4. **Pretrained MOMENT-1-small**
   - Official Hugging Face repo: https://huggingface.co/AutonLab/MOMENT-1-small (MIT License)
   - Place `config.json` and `model.safetensors` under `<DATA_ROOT>/pretrained/MOMENT-1-small/`.

---

## 2. Expected `.npz` Directory Structure (for Full From-Scratch Training)

The window loader (`src/data_provider/data_loader.py`) and split verifier (`configs/preprocessing/generate_splits.py`) expect the following converted `.npz` layout under `<DATA_ROOT>`:

The commands below regenerate split and order files from already converted recordings; they do not convert the original archives to `.npz`.

```text
<DATA_ROOT>/
├── pretrained/
│   └── MOMENT-1-small/
│       ├── config.json
│       └── model.safetensors
└── dataset/
    ├── ETT-small/                         # CWRU 48 kHz dual-channel (DE, FE)
    │   ├── 1730/{1730_Normal,1730_IR_21_DE48,1730_B_21_DE48,1730_OR@6_21_DE48}.npz
    │   ├── 1750/{1750_Normal,1750_IR_21_DE48,1750_B_21_DE48,1750_OR@6_21_DE48}.npz
    │   ├── 1772/{1772_Normal,1772_IR_21_DE48,1772_B_21_DE48,1772_OR@6_21_DE48}.npz
    │   └── 1797/{1797_Normal,1797_IR_21_DE48,1797_B_21_DE48,1797_OR@6_21_DE48}.npz
    ├── PU/                                # PU 64 kHz: 36 files (<condition>_<bearing>.npz)
    │   └── {N09_M07_F10,N15_M07_F10,N15_M01_F10,N15_M07_F04}_{K001..KI05}.npz
    └── KAIST_pilot/                       # KAIST 25.6 kHz Housing A dual-channel
        ├── 0Nm/{0Nm_Normal,0Nm_BPFI_10,0Nm_BPFO_10}.npz
        ├── 2Nm/{2Nm_Normal,2Nm_BPFI_10,2Nm_BPFO_10}.npz
        └── 4Nm/{4Nm_Normal,4Nm_BPFI_10,4Nm_BPFO_10}.npz
```

### Expected `.npz` Array Keys
- **CWRU** (`<domain>_<state>.npz`): 2 equal-length 1D float32 arrays (`DE`, `FE`) extracted from the official CWRU `.mat` drive-end and fan-end channels.
- **PU** (`<condition>_<bearing>.npz`): array `x` of shape `(20, C, L)` (20 acquisitions × channels × samples per 4 s acquisition) and 1D string array `x_keys` containing `"Vibration_1"`.
- **KAIST** (`<load>_<state>.npz`): 2 equal-length 1D float32 arrays (`DE`, `FE` / Housing A x, y channels).

---

## 3. Directed `A -> B` Tasks, Splits, and Normalization

- **30 Within-Benchmark Directed Tasks (`source -> target`, `source != target`)**:
  - **CWRU (12 tasks)**: All ordered pairs among `{1730, 1750, 1772, 1797}` r/min.
  - **PU (12 tasks)**: All ordered pairs among `{P0=N09_M07_F10, P1=N15_M07_F10, P2=N15_M01_F10, P3=N15_M07_F04}`.
  - **KAIST (6 tasks)**: All ordered pairs among `{0Nm, 2Nm, 4Nm}`.
- **Train / Validation / Test Partitioning (Zero Window Overlap Across Splits)**:
  - **CWRU & KAIST**: Each continuous recording is partitioned chronologically into **60% / 20% / 20%** (`train` / `val` / `test`) *before* sliding-window extraction (`seq_len=2048`, `stride=1024` for CWRU; `seq_len=2048`, `stride=3072` for KAIST).
  - **PU**: The 20 acquisitions per `(bearing, condition)` are partitioned at the acquisition level into **12 / 4 / 4** (`train` / `val` / `test`), with 8 equidistant 8192-point windows extracted per acquisition (`864 / 288 / 288` windows per domain). Note that the same 9 bearing instances appear across P0–P3, so PU evaluates cross-condition transfer rather than unseen-bearing generalization.
  - **Target Usage**: On the target domain `B`, the `train` split serves as the **unlabeled target adaptation stream** (ordered deterministically per seed in `configs/target_orders.json`); the disjoint `test` split is reserved strictly for post-adaptation evaluation.
- **Per-Window Standardization**: Every window is standardized per window and per channel to zero mean and unit population standard deviation (floored at `1e-6`) before entering any model (`src/data_provider/data_loader.py`).

### Regenerating / Checking Split & Stream-Order Ledgers
Once the input data have been converted and the training dependencies installed, run from the repository root (adjust the input path if needed):
```bash
python src/colab/generate_splits.py --data_root ./data --out_dir ./outputs/splits_check
python src/colab/target_orders.py --splits_csv ./outputs/splits_check/splits.csv --out_json ./outputs/splits_check/target_orders.json
```
Compare the resulting SHA-256 digests against `configs/splits.csv` (`dd9d691e...`) and `configs/target_orders.json` (`9370088f...`).
