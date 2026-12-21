# Third-Party Datasets, Models, and Reference Licenses

This repository distributes **only** our source code, protocol configurations, and lightweight derived numeric summaries/audit records. **No raw third-party datasets, pretrained model weights, or bundled Python environments/wheels are redistributed.** Before redistributing any third-party files externally, users must verify and comply with the respective upstream licenses and terms of use.

## 1. Bearing Vibration Datasets (Download Directly from Official Sources)

| Dataset | Official Source / Citation | Subset Used in This Paper | License / Redistribution Note |
|---|---|---|---|
| **Case Western Reserve University (CWRU)** | [CWRU Bearing Data Center](https://engineering.case.edu/bearingdatacenter) | 48 kHz drive-end (DE) & fan-end (FE) recordings at 1730 / 1750 / 1772 / 1797 r/min (3, 2, 1, 0 hp); 4 states: Normal, IR 0.021", B 0.021", OR@6 0.021" (16 recordings). Also `100.mat` (48 kHz Normal Baseline, 3 hp) for Fig. 1 top panel. | Public academic benchmark; no blanket redistribution license stated—download directly from CWRU. |
| **Paderborn University (PU)** | [KAt-DataCenter, Paderborn University](https://mb.uni-paderborn.de/en/kat/research/bearing-datacenter) (Lessmeier et al., PHME 2016, DOI: `10.36001/phme.2016.v3i1.1577`) | 64 kHz `Vibration_1` channel across 4 operating conditions (`P0=N09_M07_F10`, `P1=N15_M07_F10`, `P2=N15_M01_F10`, `P3=N15_M07_F04`) and 9 bearing instances (`K001–K003` Normal, `KA01/KA03/KA05` Outer-race, `KI01/KI03/KI05` Inner-race; 20 × 4 s acquisitions per bearing and condition). | Public academic benchmark; download directly from Paderborn University KAt-DataCenter and follow their citation/terms. |
| **KAIST Bearing Dataset** | Jung et al., *Data in Brief*, vol. 48, 109049, 2023 (DOI: `10.1016/j.dib.2023.109049`) | Housing A dual-channel (x, y) 25.6 kHz accelerometer recordings at 3010 r/min under 0 / 2 / 4 N·m load; 3 states (Normal, 1.0 mm BPFI, 1.0 mm BPFO; 2:1:1 class ratio). | Published under Creative Commons / Data in Brief terms; download directly from the official dataset repository linked in the paper. |

## 2. Pretrained Foundation Model Weights

| Model | Official Source | Exact Package & Checkpoint Used | License |
|---|---|---|---|
| **MOMENT-1-small** | [AutonLab/MOMENT-1-small](https://huggingface.co/AutonLab/MOMENT-1-small) (Goswami et al., ICML 2024) | `momentfm==0.1.5` (`config.json`, `model.safetensors`) | MIT License (check upstream Hugging Face / GitHub repository before redistribution). |

## 3. Baseline Reference Implementations

- **SDALR** (`src/colab/sdalr_core.py`, `src/colab/run_sdalr.py`): Clean PyTorch reimplementation of the 1D-ResNet-18 backbone and multi-view prototype pseudo-labeling algorithm following the published SDALR methodology, evaluated in both a single-pass streaming protocol (`sdalr_stream`) and a 20-epoch offline protocol (`sdalr_native`).
- **DANN-style, CDAN-style, SHOT-style, Tent-style, ACP-style** (`src/colab/addon/run_resnet_baselines.py`): Protocol-adapted implementations of published domain-adaptation / test-time-adaptation objectives running on the matched source-trained 1D-ResNet-18 checkpoints (`-style` explicitly denotes adaptation of the cited objective to our shared 1D-ResNet-18 architecture and streaming split).
- **Repository Code License**: Apache License 2.0 (see [`LICENSE`](LICENSE) and [`LEGAL.md`](LEGAL.md)).
