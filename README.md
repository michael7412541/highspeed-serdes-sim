# High-Speed NRZ & PAM4 SerDes End-to-End Link Simulator (`serdes-sim`)

[![CI](https://github.com/michael7412541/highspeed-serdes-sim/actions/workflows/ci.yml/badge.svg)](https://github.com/michael7412541/highspeed-serdes-sim/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Modulation](https://img.shields.io/badge/Signaling-28G%20NRZ%20%7C%2056G%20PAM4-ff69b4)]()
[![Verification](https://img.shields.io/badge/BER%20Target-10⁻¹²%20Bathtub-blueviolet)]()

> **一個從零打造的高速 28 Gbps NRZ / 56 Gbps (28 GBaud) PAM4 SerDes 端到端鏈路與數位訊號處理（DSP）模擬框架。**  
> An industry-oriented behavioral & DSP transceiver simulator modeling physical copper channel loss, **TX FFE**, **RX Analog CTLE**, **VGA/AGC**, **Adaptive LMS DFE**, and **2nd-Order Type-II CDR** (Alexander / Gardner / Baud-rate Mueller-Muller), complete with oscilloscope persistence eye diagrams and semi-analytical $10^{-12}$ horizontal bathtub BER curves.

---

## System Architecture / 系統架構

```mermaid
flowchart LR
    A["PRBS-7/15/31\nLFSR"] --> B["Mapper\nNRZ / Gray PAM4"]
    B --> C["TX 3-Tap FFE\nL1 Peak-Constrained\n+ Driver RJ/Rise"]
    C --> D["Lossy PCB Channel\nSkin √f + Dielectric f\n+ Thermal AWGN"]
    D --> E["RX Analog CTLE\n1-Zero / 2-Pole\nAC Peaking"]
    E --> F["VGA + Slicer\n& N-Tap LMS DFE"]
    E --> G["Type-II PI CDR\nAlexander / Gardner /\nMueller-Muller PD"]
    G -- "Sampling Strobe τ_k\n(Phase + PPM Lock)" --> F
    F -- "Past Decisions d̂_{k-i}" --> F
    F --> H["Scope Eye, RLM &\n10⁻¹² Bathtub BER"]
```

---

## Visual Showcase & Simulation Results / 模擬成果展示

### 1. Physical Channel Insertion Loss & Single-Bit Response (SBR)
Models conductor skin-effect ($\propto \sqrt{f}$) and dielectric loss ($\propto f$) with causal minimum-phase real-cepstrum synthesis, capturing authentic **pre-cursor ($c_{-1}$)** and **long post-cursor ($c_{+1} \dots c_{+6}$) ISI** alongside RX CTLE tail compression:

![Channel Characterization](docs/figures/channel_characterization.png)

### 2. 28 Gbps NRZ Long-Reach Link (`-22 dB @ 14 GHz Nyquist`)
Demonstrates why linear equalization alone (`TX FFE + RX CTLE`) fails $10^{-12}$ BER on high-loss channels due to noise amplification vs. residual ISI, and how a **5-Tap Adaptive LMS DFE** cancels post-cursor ISI *without amplifying thermal noise* (note the authentic discrete-time DFE feedback steps at $\pm 0.50\text{ UI}$):

![28G NRZ Eye Progression](docs/figures/nrz_28g_eye_progression.png)

### 3. 56 Gbps (28 GBaud) Gray-Coded PAM4 Link (`-15 dB @ 14 GHz Nyquist`)
Recovers three collapsed vertical sub-eyes using Gray-code mapping (`00 → -1`, `01 → -1/3`, `11 → +1/3`, `10 → +1`), joint **VGA amplitude tracking**, **5-Tap PAM4 LMS DFE**, and **1x Baud-Rate Mueller-Muller CDR**, achieving `RLM > 0.96` and `Counted BER = 0`:

![56G PAM4 Eye Comparison](docs/figures/pam4_56g_eye_comparison.png)

### 4. Closed-Loop LMS DFE Tap Convergence & Type-II CDR (`+80 ppm` Lock)
Simultaneous symbol-by-symbol adaptation of 5 DFE taps ($w_1 \dots w_5$), phase recovery from a severe `+0.32 UI` initial sampling offset, and integral frequency tracking of a **`+80 ppm` TX/RX reference crystal mismatch**:

![DFE and CDR Convergence](docs/figures/dfe_cdr_convergence.png)

### 5. Semi-Analytical Horizontal Timing Bathtub Curve ($\text{BER}$ down to $10^{-15}$)
Convolves bounded deterministic residual ISI trajectories with post-equalizer Gaussian thermal/jitter noise tails ($\frac{1}{2}\operatorname{erfc}(\cdot)$) across $\tau \in [-0.5, +0.5]\text{ UI}$, matching IBIS-AMI / StatEye statistical methodology:

![Bathtub BER Curve](docs/figures/bathtub_ber_curve.png)

---

## Quantitative Benchmark Summary / 數據總覽

| Signaling Mode | Nyquist Loss @ 14 GHz | Stage | Min Eye Height | Horizontal Opening @ $10^{-12}$ BER | Counted BER | PAM4 RLM |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: |
| **28 Gbps NRZ** | `-22.0 dB` | Raw Channel Only | `0.00 V` (Closed) | `0.00 UI` | `1.52e-01` | — |
| **28 Gbps NRZ** | `-22.0 dB` | TX FFE + RX CTLE | `0.54 V` | `0.00 UI` (Floors @ `8e-6`) | `0.00e+00` | — |
| **28 Gbps NRZ** | `-22.0 dB` | **FFE + CTLE + 5-Tap DFE + CDR** | **`1.35 V`** | **`0.44 UI`** | **`0.00e+00`** | `1.000` |
| **56 Gbps PAM4** | `-15.0 dB` | Raw Channel Only | `0.00 V` (Closed) | `0.00 UI` | `1.84e-01` | — |
| **56 Gbps PAM4** | `-15.0 dB` | **FFE + CTLE + VGA + 5-Tap DFE + MM-CDR** | **`0.53 V`** | **`0.09 UI`** | **`0.00e+00`** | **`0.962`** |

---

## Key Engineering Highlights / 核心硬體工程細節

1. **Peak-Power Constrained TX FFE (`src/serdes_sim/tx.py`)**  
   Enforces CMOS SST/CML driver headroom normalization $\sum_k |w_k| = 1.0$, modeling real de-emphasis rather than unphysical infinite-swing amplification, and uniquely canceling **pre-cursor ISI ($c_{-1}$)**.
2. **Causal Minimum-Phase Lossy Channel (`src/serdes_sim/channel.py`)**  
   Synthesizes causal impulse responses from skin-effect ($\sqrt{f}$) and dielectric ($f$) attenuation via real-cepstrum Hilbert reconstruction—preserving physical group-delay dispersion.
3. **Exact Zero/Pole Analog RX CTLE (`src/serdes_sim/rx_ctle.py`)**  
   Implements IEEE 802.3 1-zero / 2-pole continuous-time transfer function mapped via bilinear transform, boosting Nyquist while rolling off out-of-band noise above $f_{p2}$.
4. **Joint VGA + Adaptive LMS DFE (`src/serdes_sim/rx_dfe.py`)**  
   Cancels post-cursor ISI using noiseless sliced symbols ($\hat{d}_{k-i}$) without noise enhancement, paired with closed-loop VGA gain adaptation essential for multi-threshold PAM4 slicing (`±2/3, 0`).
5. **Multi-Architecture Type-II CDR (`src/serdes_sim/cdr.py`)**  
   Implements **2x Alexander (Bang-Bang)**, **2x Gardner**, and **1x Baud-Rate Mueller-Muller** phase detectors driving a Proportional-Integral (PI) loop filter that locks both static phase error and $\pm 100\text{ ppm}$ clock frequency offset.

---

## Quick Start / 快速執行

```bash
# 1. Install dependencies & package
pip install -r requirements.txt
pip install -e .

# 2. Run 28G NRZ & 56G PAM4 link simulations in terminal
python -m serdes_sim.cli --mode all

# 3. Regenerate all 5 benchmark figures in docs/figures/
python scripts/generate_showcase.py

# 4. Run unit & integration test suite
pytest -v
```

---

## Project Structure / 專案結構

```text
├── src/serdes_sim/
│   ├── prbs.py          # PRBS-7/15/31 LFSR & NRZ / Gray-coded PAM4 mappers
│   ├── channel.py       # Causal skin-effect + dielectric lossy channel & SBR analyzer
│   ├── tx.py            # L1 peak-constrained FIR TX FFE + driver rise-time & RJ
│   ├── rx_ctle.py       # 1-zero, 2-pole continuous-time linear equalizer
│   ├── rx_dfe.py        # Adaptive LMS Decision Feedback Equalizer + VGA loop
│   ├── cdr.py           # Alexander / Gardner / Mueller-Muller PD + Type-II PI loop
│   ├── metrics.py       # 2D persistence eye diagram, PAM4 RLM, semi-analytical Bathtub BER
│   ├── link.py          # End-to-end transceiver orchestration pipeline
│   └── cli.py           # Command-line simulation runner
├── scripts/
│   └── generate_showcase.py  # Generates all publication-grade figures
├── tests/               # Pytest suite verifying PRBS, Gray PAM4, FFE/CTLE/DFE, and CDR lock
└── docs/
    ├── INTERVIEW_GUIDE.md    # Step-by-step SerDes tutorial & IC design interview Q&A
    └── figures/              # High-DPI benchmark plots
```

---

## Learning & Interview Guide / 關鍵知識與面試指南

See **[`docs/INTERVIEW_GUIDE.md`](docs/INTERVIEW_GUIDE.md)** for a complete step-by-step walkthrough of SerDes fundamentals, mathematical derivations, and top IC design / DSP / SI interview questions mapped directly to this codebase.
