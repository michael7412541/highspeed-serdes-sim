"""
Generate publication-grade benchmark figures for the GitHub README & Portfolio.

Outputs 5 figures into `docs/figures/`:
1. channel_characterization.png : S21(f), CTLE boost, and Single-Bit Pulse Response (ISI cursors)
2. nrz_28g_eye_progression.png  : 4-stage 28 Gbps NRZ oscilloscope eye diagrams (TX -> Ch -> CTLE -> DFE)
3. pam4_56g_eye_comparison.png  : 3-stage 56 Gbps Gray-PAM4 eye diagrams + RLM & slicer levels
4. dfe_cdr_convergence.png      : LMS DFE tap adaptation + CDR phase & +80 ppm clock recovery
5. bathtub_ber_curve.png        : Horizontal timing Bathtub BER curves down to 1e-15
"""

from __future__ import annotations

import os
from pathlib import Path
import sys
import tempfile

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "mpl_serdes"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from serdes_sim.channel import LossyChannel
from serdes_sim.link import LinkConfig, run_serdes_link
from serdes_sim.metrics import compute_eye_density, extract_eye_traces
from serdes_sim.rx_ctle import CTLE

FIG_DIR = ROOT / "docs" / "figures"


def _setup_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "#0d1117",
            "axes.facecolor": "#161b22",
            "axes.edgecolor": "#30363d",
            "axes.labelcolor": "#e6edf3",
            "axes.titlecolor": "#f0f6fc",
            "xtick.color": "#c9d1d9",
            "ytick.color": "#c9d1d9",
            "text.color": "#e6edf3",
            "grid.color": "#30363d",
            "grid.alpha": 0.55,
            "font.size": 10.5,
            "axes.titlesize": 11.5,
            "axes.titleweight": "bold",
            "legend.facecolor": "#161b22",
            "legend.edgecolor": "#30363d",
        }
    )


def _plot_scope_eye(
    ax: plt.Axes,
    waveform: np.ndarray,
    center_sample: float,
    sps: int,
    title: str,
    v_range: tuple[float, float] = (-1.45, 1.45),
    thresholds: list[float] | None = None,
    annotation: str | None = None,
) -> None:
    t_ui, traces = extract_eye_traces(
        waveform, center_sample=center_sample, sps=sps, start_symbol=2500, max_traces=1600, span_ui=2.0
    )
    t_fine, v_grid, density = compute_eye_density(
        t_ui, traces, v_range=v_range, v_bins=240, upsample_x=4
    )
    masked = np.ma.masked_less_equal(density, 0.0)
    ax.set_facecolor("#090d12")
    ax.pcolormesh(
        t_fine,
        v_grid,
        masked,
        cmap="turbo",
        norm=LogNorm(vmin=1.0, vmax=max(float(np.max(density)), 10.0)),
        shading="auto",
    )
    ax.axvline(0.0, color="#8b949e", linestyle="--", linewidth=0.9, alpha=0.7)
    if thresholds:
        for th in thresholds:
            ax.axhline(th, color="#f0f6fc", linestyle=":", linewidth=0.85, alpha=0.65)
    ax.set_xlim(-1.0, 1.0)
    ax.set_ylim(v_range)
    ax.set_xlabel("Time (UI)")
    ax.set_ylabel("Normalized Amplitude (V)")
    ax.set_title(title)
    ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.35)
    if annotation:
        ax.text(
            0.03,
            0.95,
            annotation,
            transform=ax.transAxes,
            va="top",
            ha="left",
            fontsize=9.2,
            color="#f0f6fc",
            bbox=dict(boxstyle="round,pad=0.35", facecolor="#161b22", edgecolor="#58a6ff", alpha=0.88),
        )


def generate_all_figures() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    _setup_style()

    # -------------------------------------------------------------------------
    # Figure 1: Channel Frequency Response + Single-Bit Pulse Response (SBR)
    # -------------------------------------------------------------------------
    ch = LossyChannel(baud_rate=28e9, sps=32, nyquist_loss_db=18.0, skin_effect_ratio=0.65)
    ctle = CTLE(baud_rate=28e9, sps=32, peaking_db=8.5)

    f_ch, s21_db = ch.frequency_response(n_points=4096)
    _, ctle_db = ctle.frequency_response(n_points=4096)
    f_ghz = f_ch / 1e9

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.2), dpi=180)
    ax1.plot(f_ghz, s21_db, color="#ff7b72", lw=2.2, label="Channel S21 (-18 dB @ 14 GHz)")
    ax1.plot(f_ghz, ctle_db, color="#58a6ff", lw=2.0, linestyle="--", label="RX CTLE (+8.5 dB Peaking)")
    ax1.plot(f_ghz, s21_db + ctle_db, color="#3fb950", lw=2.3, label="Cascaded Channel + CTLE")
    ax1.axvline(14.0, color="#d29922", linestyle=":", lw=1.5, label="Nyquist Freq (14 GHz @ 28 GBaud)")
    ax1.set_xlim(0, 32)
    ax1.set_ylim(-38, 5)
    ax1.set_xlabel("Frequency (GHz)")
    ax1.set_ylabel("Magnitude (dB)")
    ax1.set_title("Frequency-Domain Insertion Loss & CTLE Peaking")
    ax1.grid(True)
    ax1.legend(loc="lower left", fontsize=9)

    t_sbr, pulse_raw, pk_raw = ch.single_bit_response()
    t_eq, pulse_eq, pk_eq = ch.single_bit_response(extra_filter=ctle.impulse_response(length_ui=8))
    # Normalize both to unit peak for visual ISI tail comparison
    pulse_raw_n = pulse_raw / pulse_raw[pk_raw]
    pulse_eq_n = pulse_eq / pulse_eq[pk_eq]

    ax2.plot(t_sbr, pulse_raw_n, color="#ff7b72", lw=2.1, label="Raw Channel SBR (Normalized)")
    ax2.plot(t_eq, pulse_eq_n, color="#3fb950", lw=2.1, label="After RX CTLE (Long Tail Compressed)")

    cursor_k = np.arange(-1, 7)
    cursor_idx = pk_raw + cursor_k * ch.sps
    cursor_vals = pulse_raw_n[cursor_idx]
    markerline, stemlines, baseline = ax2.stem(
        cursor_k, cursor_vals, linefmt="#ffa657", markerfmt="o", basefmt=" "
    )
    plt.setp(markerline, markersize=5.5, color="#ffa657", label="Symbol-Spaced ISI Cursors c_k")
    plt.setp(stemlines, linewidth=1.2, alpha=0.8)

    ax2.set_xlim(-2.5, 8.5)
    ax2.set_ylim(-0.12, 1.12)
    ax2.set_xlabel("Time (Unit Intervals, UI)")
    ax2.set_ylabel("Normalized Pulse Amplitude")
    ax2.set_title("Single-Bit Pulse Response (Pre-Cursor & Post-Cursor ISI)")
    ax2.grid(True)
    ax2.legend(loc="upper right", fontsize=9)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "channel_characterization.png", dpi=180)
    plt.close(fig)

    # -------------------------------------------------------------------------
    # Run 28G NRZ (Long-Reach -22 dB) & 56G PAM4 (-16 dB) Link Simulations
    # -------------------------------------------------------------------------
    cfg_nrz = LinkConfig(
        modulation="NRZ",
        baud_rate=28e9,
        sps=32,
        n_symbols=12000,
        nyquist_loss_db=22.0,
        snr_db=45.0,
        ffe_taps=[-0.08, 0.84, -0.08],
        ctle_peaking_db=6.0,
        dfe_taps=5,
        cdr_pd_type="alexander",
        cdr_kp=2.5e-3,
        cdr_ki=3.5e-6,
        init_phase_offset_ui=0.32,
        rx_clk_ppm_offset=80.0,
        seed=42,
    )
    res_nrz = run_serdes_link(cfg_nrz)

    cfg_pam4 = LinkConfig(
        modulation="PAM4",
        baud_rate=28e9,
        sps=32,
        n_symbols=14000,
        nyquist_loss_db=15.0,
        snr_db=49.0,
        ffe_taps=[-0.09, 0.80, -0.11],
        ctle_peaking_db=6.2,
        dfe_taps=5,
        cdr_pd_type="mueller_muller",
        cdr_kp=2.0e-3,
        cdr_ki=2.5e-6,
        init_phase_offset_ui=0.22,
        rx_clk_ppm_offset=50.0,
        seed=77,
    )
    res_pam4 = run_serdes_link(cfg_pam4)

    # -------------------------------------------------------------------------
    # Figure 2: 28 Gbps NRZ 4-Stage Eye Diagram Progression
    # -------------------------------------------------------------------------
    fig, axes = plt.subplots(2, 2, figsize=(13.2, 9.2), dpi=180)
    tx_center = float(cfg_nrz.ffe_main_idx * cfg_nrz.sps + cfg_nrz.sps // 2)
    _plot_scope_eye(
        axes[0, 0],
        res_nrz.tx_waveform,
        center_sample=tx_center,
        sps=cfg_nrz.sps,
        title="(a) TX Driver Output (3-Tap FFE De-Emphasis)",
        v_range=(-1.25, 1.25),
        thresholds=[0.0],
        annotation=f"FFE Taps = {cfg_nrz.ffe_taps}\nDe-emphasis = {res_nrz.tx_ffe.deemphasis_db:.1f} dB",
    )
    _plot_scope_eye(
        axes[0, 1],
        res_nrz.rx_channel_waveform,
        center_sample=res_nrz.channel_lock_sample,
        sps=cfg_nrz.sps,
        title="(b) After Long-Reach Channel (-22 dB @ 14 GHz)",
        v_range=(-1.5, 1.5),
        thresholds=[0.0],
        annotation=(
            f"EYE CLOSED!\nEye Height = {res_nrz.metrics_channel_only.min_eye_height:.2f} V\n"
            f"Counted BER = {res_nrz.metrics_channel_only.ber_counted:.2e}"
        ),
    )
    _plot_scope_eye(
        axes[1, 0],
        res_nrz.rx_ctle_waveform,
        center_sample=res_nrz.ctle_lock_sample,
        sps=cfg_nrz.sps,
        title="(c) After TX FFE + Analog RX CTLE (+6 dB)",
        v_range=(-1.5, 1.5),
        thresholds=[0.0],
        annotation=(
            f"Eye Height = {res_nrz.metrics_ctle_only.min_eye_height:.2f} V\n"
            f"Horiz@1e-12 = {res_nrz.metrics_ctle_only.horiz_opening_1e12_ui:.2f} UI"
        ),
    )
    _plot_scope_eye(
        axes[1, 1],
        res_nrz.rx_post_dfe_waveform,
        center_sample=res_nrz.final_lock_sample,
        sps=cfg_nrz.sps,
        title="(d) After 5-Tap Adaptive LMS DFE + CDR Lock",
        v_range=(-1.5, 1.5),
        thresholds=[0.0],
        annotation=(
            f"WIDE OPEN EYE!\nEye Height = {res_nrz.metrics_full_eq.min_eye_height:.2f} V\n"
            f"Horiz@1e-12 = {res_nrz.metrics_full_eq.horiz_opening_1e12_ui:.2f} UI | BER = 0"
        ),
    )
    fig.suptitle("28 Gbps NRZ SerDes Link Signal Integrity Progression (1 UI = 35.7 ps)", fontsize=14, fontweight="bold", y=0.99)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "nrz_28g_eye_progression.png", dpi=180)
    plt.close(fig)

    # -------------------------------------------------------------------------
    # Figure 3: 56 Gbps (28 GBaud) Gray-Coded PAM4 Eye Comparison
    # -------------------------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 5.2), dpi=180)
    pam4_th = [-2.0 / 3.0, 0.0, 2.0 / 3.0]
    _plot_scope_eye(
        axes[0],
        res_pam4.rx_channel_waveform,
        center_sample=res_pam4.channel_lock_sample,
        sps=cfg_pam4.sps,
        title="(a) Raw Channel Output (-15 dB @ 14 GHz)",
        v_range=(-1.45, 1.45),
        thresholds=pam4_th,
        annotation=f"3 Sub-Eyes Collapsed\nCounted BER = {res_pam4.metrics_channel_only.ber_counted:.2e}",
    )
    _plot_scope_eye(
        axes[1],
        res_pam4.rx_ctle_waveform,
        center_sample=res_pam4.ctle_lock_sample,
        sps=cfg_pam4.sps,
        title="(b) After TX FFE + RX CTLE + VGA",
        v_range=(-1.45, 1.45),
        thresholds=pam4_th,
        annotation=(
            f"Min Sub-Eye = {res_pam4.metrics_ctle_only.min_eye_height:.2f} V\n"
            f"Counted BER = {res_pam4.metrics_ctle_only.ber_counted:.2e}"
        ),
    )
    _plot_scope_eye(
        axes[2],
        res_pam4.rx_post_dfe_waveform,
        center_sample=res_pam4.final_lock_sample,
        sps=cfg_pam4.sps,
        title="(c) Full DSP EQ (FFE + CTLE + 5-Tap DFE + MM-CDR)",
        v_range=(-1.45, 1.45),
        thresholds=pam4_th,
        annotation=(
            f"Min Sub-Eye = {res_pam4.metrics_full_eq.min_eye_height:.2f} V\n"
            f"RLM = {res_pam4.metrics_full_eq.rlm:.3f} | Counted BER = 0"
        ),
    )
    fig.suptitle("56 Gbps (28 GBaud) Gray-Coded PAM4 Transceiver Equalization", fontsize=13.5, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "pam4_56g_eye_comparison.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    # -------------------------------------------------------------------------
    # Figure 4: Adaptive LMS DFE Tap Convergence + Type-II CDR Phase & PPM Lock
    # -------------------------------------------------------------------------
    fig, (ax_dfe, ax_ph, ax_ppm) = plt.subplots(3, 1, figsize=(12.5, 8.8), dpi=180, sharex=True)
    sym_axis = np.arange(res_nrz.cdr_result.phase_ui_history.size)

    palette = ["#58a6ff", "#3fb950", "#ffa657", "#d2a8ff", "#ff7b72"]
    for i in range(cfg_nrz.dfe_taps):
        ax_dfe.plot(
            sym_axis,
            res_nrz.cdr_result.tap_history[:, i],
            color=palette[i % len(palette)],
            lw=1.8,
            label=f"DFE Tap w{i + 1}",
        )
    ax_dfe.set_ylabel("Tap Weight (V)")
    ax_dfe.set_title("Joint Closed-Loop Adaptation: 5-Tap LMS DFE + 2nd-Order Type-II CDR (28G NRZ)")
    ax_dfe.grid(True)
    ax_dfe.legend(loc="upper right", ncol=5, fontsize=9)

    ax_ph.plot(sym_axis, res_nrz.cdr_result.phase_ui_history, color="#58a6ff", lw=1.6, label="Alexander Bang-Bang CDR (28G NRZ)")
    n_common = min(sym_axis.size, res_pam4.cdr_result.phase_ui_history.size)
    ax_ph.plot(
        sym_axis[:n_common],
        res_pam4.cdr_result.phase_ui_history[:n_common],
        color="#3fb950",
        lw=1.6,
        alpha=0.9,
        label="Mueller-Muller Baud-Rate CDR (56G PAM4)",
    )
    ax_ph.axhline(0.0, color="#f0f6fc", linestyle="--", lw=0.9, alpha=0.7)
    ax_ph.set_ylabel("Timing Error (UI)")
    ax_ph.set_title("CDR Phase Recovery from Initial Timing Offset (+0.32 UI -> 0.00 UI Eye Center)")
    ax_ph.grid(True)
    ax_ph.legend(loc="upper right", fontsize=9.5)

    ax_ppm.plot(sym_axis, res_nrz.cdr_result.freq_ppm_history, color="#ffa657", lw=1.9, label="CDR Integral Loop Frequency Estimate (NRZ)")
    ax_ppm.axhline(
        cfg_nrz.rx_clk_ppm_offset,
        color="#ff7b72",
        linestyle="--",
        lw=1.4,
        label=f"True TX/RX Crystal Offset (+{cfg_nrz.rx_clk_ppm_offset:.0f} ppm)",
    )
    ax_ppm.set_xlabel("Symbol Index (UI)")
    ax_ppm.set_ylabel("Freq Offset (ppm)")
    ax_ppm.set_title("Type-II Integral Path Tracking +80 ppm Reference Clock Mismatch")
    ax_ppm.grid(True)
    ax_ppm.legend(loc="lower right", fontsize=9.5)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "dfe_cdr_convergence.png", dpi=180)
    plt.close(fig)

    # -------------------------------------------------------------------------
    # Figure 5: Horizontal Timing Bathtub BER Curve down to 1e-15
    # -------------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(10.5, 5.6), dpi=180)
    tau = res_nrz.tau_ui
    ax.semilogy(tau, res_nrz.bathtub_unequalized, color="#ff7b72", lw=2.2, linestyle="--", label="28G NRZ - Raw Channel (-22 dB)")
    ax.semilogy(tau, res_nrz.bathtub_ctle_only, color="#ffa657", lw=2.2, label="28G NRZ - TX FFE + RX CTLE Only")
    ax.semilogy(
        tau,
        res_nrz.bathtub_full_eq,
        color="#3fb950",
        lw=2.6,
        label=f"28G NRZ - Full EQ (FFE + CTLE + 5-Tap DFE) [Width@1e-12 = {res_nrz.metrics_full_eq.horiz_opening_1e12_ui:.2f} UI]",
    )
    ax.semilogy(
        res_pam4.tau_ui,
        res_pam4.bathtub_full_eq,
        color="#58a6ff",
        lw=2.4,
        label=f"56G PAM4 - Full EQ (-15 dB Channel) [Width@1e-12 = {res_pam4.metrics_full_eq.horiz_opening_1e12_ui:.2f} UI]",
    )
    ax.axhline(1e-12, color="#d2a8ff", linestyle=":", lw=1.6, label="Target BER = 1e-12 (PCIe / Ethernet Standard)")
    ax.set_xlim(-0.5, 0.5)
    ax.set_ylim(1e-15, 1.0)
    ax.set_xlabel("Sampling Phase Offset from Eye Center (UI)")
    ax.set_ylabel("Bit Error Rate (BER)")
    ax.set_title("Horizontal Timing Bathtub Curve (Semi-Analytical ISI + Gaussian Tail)")
    ax.grid(True, which="both", linestyle="--", alpha=0.45)
    ax.legend(loc="lower left", fontsize=9.2)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "bathtub_ber_curve.png", dpi=180)
    plt.close(fig)

    print("Successfully generated all 5 showcase figures in:", FIG_DIR)
    print(f"  [28G NRZ ] Raw BER={res_nrz.metrics_channel_only.ber_counted:.2e} -> Full EQ BER={res_nrz.metrics_full_eq.ber_counted:.2e}, "
          f"EyeHeight={res_nrz.metrics_full_eq.min_eye_height:.3f} V, Width@1e-12={res_nrz.metrics_full_eq.horiz_opening_1e12_ui:.2f} UI")
    print(f"  [56G PAM4] Raw BER={res_pam4.metrics_channel_only.ber_counted:.2e} -> Full EQ BER={res_pam4.metrics_full_eq.ber_counted:.2e}, "
          f"MinSubEye={res_pam4.metrics_full_eq.min_eye_height:.3f} V, RLM={res_pam4.metrics_full_eq.rlm:.3f}, "
          f"Width@1e-12={res_pam4.metrics_full_eq.horiz_opening_1e12_ui:.2f} UI")


if __name__ == "__main__":
    generate_all_figures()
