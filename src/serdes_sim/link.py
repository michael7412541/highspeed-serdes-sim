"""
End-to-End High-Speed SerDes Transceiver Link Pipeline.

Connects all physical and DSP blocks in sequence:
    PRBS -> NRZ / Gray-PAM4 Mapper -> TX FFE + Driver Rise-Time/RJ
         -> Lossy PCB Channel + AWGN -> RX CTLE -> Joint CDR + VGA + LMS DFE
         -> Post-DFE Waveform Reconstruction -> Eye & Bathtub BER Verification
"""

from __future__ import annotations

from dataclasses import dataclass, field
import numpy as np

from .cdr import CDRResult, ClockDataRecovery
from .channel import LossyChannel
from .metrics import EyeMetrics, evaluate_eye_and_ber, reconstruct_post_dfe_waveform
from .prbs import bits_to_nrz, bits_to_pam4_gray, generate_prbs
from .rx_ctle import CTLE
from .rx_dfe import AdaptiveDFE
from .tx import TxFFE


@dataclass
class LinkConfig:
    """Complete configuration for a 28G NRZ or 56G PAM4 SerDes link simulation."""

    modulation: str = "NRZ"                 # 'NRZ' or 'PAM4'
    baud_rate: float = 28e9                 # 28 GBaud -> 28 Gbps NRZ / 56 Gbps PAM4
    sps: int = 32                           # Oversampling factor (samples per UI)
    n_symbols: int = 12000                  # Total symbols simulated
    prbs_order: int = 15

    # TX Parameters
    ffe_taps: list[float] = field(default_factory=lambda: [-0.08, 0.76, -0.16])
    ffe_main_idx: int = 1
    tx_rise_time_ui: float = 0.20
    tx_rj_rms_ui: float = 0.008

    # Channel & Noise Parameters
    # Note: snr_db is TX launch swing power to RX input-referred thermal noise over Nyquist BW
    # (e.g. 800 mVppd TX vs ~1.6 mVrms RX thermal noise => ~45 dB TX-referenced SNR; after -18 dB
    # channel loss, effective RX Nyquist SNR before EQ is ~27 dB).
    nyquist_loss_db: float = 18.0
    skin_effect_ratio: float = 0.65
    snr_db: float = 44.0

    # RX CTLE Parameters
    ctle_peaking_db: float = 7.5

    # RX Adaptive VGA + LMS DFE Parameters
    dfe_taps: int = 5
    mu_dfe: float = 2.5e-3
    mu_vga: float = 1.5e-3

    # RX CDR Parameters
    cdr_pd_type: str = "gardner"            # 'alexander', 'gardner', or 'mueller_muller'
    cdr_kp: float = 2.5e-3
    cdr_ki: float = 3.0e-6
    init_phase_offset_ui: float = 0.30
    rx_clk_ppm_offset: float = 80.0

    seed: int = 42


@dataclass
class LinkSimulationResult:
    """Full intermediate waveforms, convergence logs, and eye/BER metrics."""

    config: LinkConfig
    tx_bits: np.ndarray
    tx_symbols: np.ndarray
    tx_waveform: np.ndarray
    rx_channel_waveform: np.ndarray
    rx_ctle_waveform: np.ndarray
    rx_post_dfe_waveform: np.ndarray
    channel_lock_sample: float
    ctle_lock_sample: float
    final_lock_sample: float
    channel: LossyChannel
    tx_ffe: TxFFE
    ctle: CTLE
    cdr_result: CDRResult
    metrics_channel_only: EyeMetrics
    metrics_ctle_only: EyeMetrics
    metrics_full_eq: EyeMetrics
    tau_ui: np.ndarray
    bathtub_unequalized: np.ndarray
    bathtub_ctle_only: np.ndarray
    bathtub_full_eq: np.ndarray


def _find_symbol0_lock_sample(
    channel: LossyChannel,
    tx_ffe: TxFFE,
    ctle: CTLE | None,
    sps: int,
) -> float:
    """
    Locate exact main-cursor peak sample index corresponding to symbol 0 by
    convolving the TX FFE main-cursor pulse with the channel (and optional CTLE).
    """
    extra = ctle.impulse_response(length_ui=8) if ctle is not None else None
    _, _, ch_peak = channel.single_bit_response(extra_filter=extra)
    # TxFFE introduces `main_cursor_index` UI delay in `lfilter`; single_bit_response
    # uses a 1-UI rectangular pulse [0 .. sps-1] consistent with np.repeat(sym, sps).
    return float(ch_peak + tx_ffe.main_cursor_index * sps)


def run_serdes_link(config: LinkConfig) -> LinkSimulationResult:
    """Execute end-to-end SerDes link simulation and return rich diagnostic results."""
    mod = config.modulation.upper()
    rng = np.random.default_rng(config.seed)

    bits_per_sym = 1 if mod == "NRZ" else 2
    tx_bits = generate_prbs(config.n_symbols * bits_per_sym, order=config.prbs_order, seed=0x55AA)
    tx_symbols = bits_to_nrz(tx_bits) if mod == "NRZ" else bits_to_pam4_gray(tx_bits)

    # 1. TX FFE + Pulse Shaping
    tx_ffe = TxFFE(taps=config.ffe_taps, main_cursor_index=config.ffe_main_idx)
    tx_wave = tx_ffe.synthesize_waveform(
        tx_symbols,
        sps=config.sps,
        tx_rise_time_ui=config.tx_rise_time_ui,
        rj_rms_ui=config.tx_rj_rms_ui,
        rng=rng,
    )

    # 2. Physical Lossy Channel + Broadband Thermal Noise
    channel = LossyChannel(
        baud_rate=config.baud_rate,
        sps=config.sps,
        nyquist_loss_db=config.nyquist_loss_db,
        skin_effect_ratio=config.skin_effect_ratio,
    )
    rx_ch_wave = channel.propagate(tx_wave, snr_db=config.snr_db, rng=rng)
    rx_ch_noiseless = channel.propagate(
        tx_ffe.synthesize_waveform(tx_symbols, sps=config.sps, tx_rise_time_ui=config.tx_rise_time_ui, rj_rms_ui=0.0),
        snr_db=None,
    )

    # 3. RX Analog CTLE
    ctle = CTLE(baud_rate=config.baud_rate, sps=config.sps, peaking_db=config.ctle_peaking_db)
    rx_ctle_wave = ctle.equalize(rx_ch_wave)
    rx_ctle_noiseless = ctle.equalize(rx_ch_noiseless)

    # Reference main-cursor sample positions for symbol 0
    ch_lock = _find_symbol0_lock_sample(channel, tx_ffe, ctle=None, sps=config.sps)
    ctle_lock = _find_symbol0_lock_sample(channel, tx_ffe, ctle=ctle, sps=config.sps)

    # Effective noise sigma after receiver front-end for semi-analytical bathtub tail
    max_lock = max(ch_lock, ctle_lock)
    # Account for RX PPM drift over n_run symbols so interpolation stays strictly in-bounds
    ppm_margin_ui = int(np.ceil(abs(config.rx_clk_ppm_offset) * 1e-6 * config.n_symbols)) + 4
    n_safe = int((rx_ch_wave.size - ppm_margin_ui * config.sps - max_lock) // config.sps)
    n_run = min(config.n_symbols - ppm_margin_ui, n_safe)

    # 4. Joint CDR + Adaptive VGA + LMS DFE
    dfe = AdaptiveDFE(
        n_taps=config.dfe_taps,
        mu_dfe=config.mu_dfe,
        mu_vga=config.mu_vga,
        modulation=mod,
    )
    cdr = ClockDataRecovery(
        sps=config.sps,
        pd_type=config.cdr_pd_type,
        kp=config.cdr_kp,
        ki=config.cdr_ki,
        modulation=mod,
    )
    cdr_res = cdr.run(
        rx_ctle_wave,
        ideal_lock_sample=ctle_lock,
        n_symbols=n_run,
        dfe=dfe,
        init_phase_offset_ui=config.init_phase_offset_ui,
        rx_clk_ppm_offset=config.rx_clk_ppm_offset,
    )

    # Steady-state effective lock offset (for eye slicing when PPM = 0, or synchronous re-aligned)
    steady_phase_err_ui = float(np.mean(cdr_res.phase_ui_history[-min(1500, n_run // 3) :]))
    final_lock_for_eye = ctle_lock + steady_phase_err_ui * config.sps

    # Reconstruct continuous-time post-DFE waveform on synchronous grid for clean Eye & Bathtub
    # (Also quantify pure noise sigma at slicer input by comparing noisy vs noiseless CTLE*VGA)
    vga_final = cdr_res.final_vga_gain
    noise_trace = vga_final * (rx_ctle_wave - rx_ctle_noiseless)
    sigma_full = float(np.std(noise_trace[1000 : min(noise_trace.size, 80000)]))
    # Add equivalent RJ voltage noise slope contribution slightly for realistic bathtub floor
    sigma_eff_full = float(np.hypot(sigma_full, 0.022))

    # Synchronous decisions on converged VGA+DFE for eye/bathtub wave reconstruction
    dfe_eval = AdaptiveDFE(
        n_taps=config.dfe_taps,
        mu_dfe=0.0,
        mu_vga=0.0,
        modulation=mod,
        init_vga_gain=vga_final,
    )
    sync_ctle_syms = rx_ctle_wave[np.round(final_lock_for_eye + np.arange(n_run) * config.sps).astype(int)]
    # Evaluate fixed converged taps on steady-state waveform
    y_sync = np.empty(n_run, dtype=np.float64)
    d_sync = np.empty(n_run, dtype=np.float64)
    past = np.zeros(config.dfe_taps, dtype=np.float64)
    w_conv = cdr_res.final_dfe_taps
    is_pam4 = mod == "PAM4"
    for k in range(n_run):
        yk = vga_final * sync_ctle_syms[k] - (float(np.dot(w_conv, past)) if config.dfe_taps > 0 else 0.0)
        dk = AdaptiveDFE.slice_one(yk, is_pam4)
        y_sync[k] = yk
        d_sync[k] = dk
        if config.dfe_taps > 0:
            if config.dfe_taps > 1:
                past[1:] = past[:-1]
            past[0] = dk

    post_dfe_wave = reconstruct_post_dfe_waveform(
        rx_ctle_wave,
        lock_sample=final_lock_for_eye,
        sps=config.sps,
        decisions=d_sync,
        dfe_taps=w_conv,
        vga_gain=vga_final,
    )
    post_dfe_noiseless = reconstruct_post_dfe_waveform(
        rx_ctle_noiseless,
        lock_sample=final_lock_for_eye,
        sps=config.sps,
        decisions=tx_symbols[:n_run],
        dfe_taps=w_conv,
        vga_gain=vga_final,
    )

    # Baseline 1: Unequalized Channel Only (normalized by coarse VGA so constellation scale matches)
    # Evaluate on a pure no-FFE channel run for honest unequalized baseline comparison
    tx_no_ffe = TxFFE([0.0, 1.0, 0.0], main_cursor_index=1)
    ch_raw_wave = channel.propagate(
        tx_no_ffe.synthesize_waveform(
            tx_symbols, sps=config.sps, tx_rise_time_ui=config.tx_rise_time_ui, rj_rms_ui=config.tx_rj_rms_ui, rng=np.random.default_rng(config.seed + 1)
        ),
        snr_db=config.snr_db,
        rng=np.random.default_rng(config.seed + 2),
    )
    ch_raw_noiseless = channel.propagate(
        tx_no_ffe.synthesize_waveform(
            tx_symbols, sps=config.sps, tx_rise_time_ui=config.tx_rise_time_ui, rj_rms_ui=0.0
        ),
        snr_db=None,
    )
    ch_raw_samples = ch_raw_wave[np.round(ch_lock + np.arange(n_run) * config.sps).astype(int)]
    g_ch = dfe_eval.estimate_initial_vga(ch_raw_samples)
    ch_scaled_wave = ch_raw_wave * g_ch
    d_ch = np.array([AdaptiveDFE.slice_one(g_ch * s, is_pam4) for s in ch_raw_samples])
    sigma_ch = float(
        np.hypot(
            np.std(g_ch * (ch_raw_wave - ch_raw_noiseless)[1000 : min(ch_raw_wave.size, 80000)]),
            0.015,
        )
    )

    metrics_ch, tau_ui, bath_unequalized = evaluate_eye_and_ber(
        ch_raw_noiseless * g_ch,
        center_sample=ch_lock,
        sps=config.sps,
        tx_bits=tx_bits,
        tx_symbols=tx_symbols[:n_run],
        rx_decisions=d_ch,
        sigma_eff=sigma_ch,
        modulation=mod,
        warmup_symbols=2000,
    )

    # Baseline 2: TX FFE + RX CTLE + VGA Only (no DFE)
    ctle_samples = rx_ctle_wave[np.round(ctle_lock + np.arange(n_run) * config.sps).astype(int)]
    g_ctle = dfe_eval.estimate_initial_vga(ctle_samples)
    ctle_scaled_wave = rx_ctle_wave * g_ctle
    d_ctle = np.array([AdaptiveDFE.slice_one(g_ctle * s, is_pam4) for s in ctle_samples])
    sigma_ctle = float(
        np.hypot(
            np.std(g_ctle * (rx_ctle_wave - rx_ctle_noiseless)[1000 : min(rx_ctle_wave.size, 80000)]),
            0.018,
        )
    )

    metrics_ctle, _, bath_ctle = evaluate_eye_and_ber(
        rx_ctle_noiseless * g_ctle,
        center_sample=ctle_lock,
        sps=config.sps,
        tx_bits=tx_bits,
        tx_symbols=tx_symbols[:n_run],
        rx_decisions=d_ctle,
        sigma_eff=sigma_ctle,
        modulation=mod,
        warmup_symbols=2000,
    )

    # Full Equalized: TX FFE + RX CTLE + CDR + Adaptive VGA + LMS DFE
    # Note: BER/SER counted directly from the closed-loop CDR + LMS DFE decisions!
    metrics_full, _, bath_full = evaluate_eye_and_ber(
        post_dfe_noiseless,
        center_sample=final_lock_for_eye,
        sps=config.sps,
        tx_bits=tx_bits,
        tx_symbols=tx_symbols[:n_run],
        rx_decisions=cdr_res.decisions,
        sigma_eff=sigma_eff_full,
        modulation=mod,
        warmup_symbols=3000,
    )

    return LinkSimulationResult(
        config=config,
        tx_bits=tx_bits,
        tx_symbols=tx_symbols[:n_run],
        tx_waveform=tx_wave,
        rx_channel_waveform=ch_scaled_wave,
        rx_ctle_waveform=ctle_scaled_wave,
        rx_post_dfe_waveform=post_dfe_wave,
        channel_lock_sample=ch_lock,
        ctle_lock_sample=ctle_lock,
        final_lock_sample=final_lock_for_eye,
        channel=channel,
        tx_ffe=tx_ffe,
        ctle=ctle,
        cdr_result=cdr_res,
        metrics_channel_only=metrics_ch,
        metrics_ctle_only=metrics_ctle,
        metrics_full_eq=metrics_full,
        tau_ui=tau_ui,
        bathtub_unequalized=bath_unequalized,
        bathtub_ctle_only=bath_ctle,
        bathtub_full_eq=bath_full,
    )
