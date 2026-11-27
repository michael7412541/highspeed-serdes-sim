"""
Eye Diagram, PAM4 RLM, Error Counting, and Semi-Analytical Bathtub BER Analysis.

Implements industry-standard high-speed link verification metrics:
- 2D Persistence / Color-Density Eye Matrix construction (2-UI window)
- Continuous-time Post-DFE waveform reconstruction (showing authentic DFE UI steps)
- Vertical Eye Height, Horizontal Eye Width, and IEEE 802.3 PAM4 RLM
- Semi-Analytical Horizontal Bathtub BER(tau) down to 1e-15 (averaging Gaussian noise
  tail erfc() over deterministic ISI trajectories, matching StatEye / IBIS-AMI methodology)
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from scipy.special import erfc

from .prbs import PAM4_LEVELS, PAM4_THRESHOLDS, nrz_to_bits, pam4_gray_to_bits


@dataclass
class EyeMetrics:
    """Quantitative eye opening and link quality summary."""

    modulation: str
    eye_heights: list[float]          # 1 value for NRZ, 3 values (lower/mid/upper) for PAM4
    min_eye_height: float
    eye_width_ui: float               # Zero-crossing / threshold deterministic width in UI
    horiz_opening_1e12_ui: float      # Horizontal eye opening at BER = 1e-12 in UI
    rlm: float                        # Ratio of Level Mismatch (1.0 for ideal PAM4 / NRZ)
    ber_counted: float                # Empirical counted Bit Error Rate after warmup
    ser_counted: float                # Empirical counted Symbol Error Rate after warmup


def reconstruct_post_dfe_waveform(
    ctle_waveform: np.ndarray,
    lock_sample: float,
    sps: int,
    decisions: np.ndarray,
    dfe_taps: np.ndarray,
    vga_gain: float,
) -> np.ndarray:
    """
    Reconstruct the continuous-time-like waveform at the slicer input *after* VGA and
    staircase DFE feedback subtraction across each UI window [t_k - 0.5 UI, t_k + 0.5 UI).
    """
    wave = np.asarray(ctle_waveform, dtype=np.float64) * float(vga_gain)
    out = wave.copy()
    n_sym = decisions.size
    n_taps = dfe_taps.size
    if n_taps == 0:
        return out

    half_sps = sps // 2
    for k in range(n_taps, n_sym):
        past_d = decisions[k - n_taps : k][::-1]  # [d_{k-1}, d_{k-2}, ..., d_{k-N}]
        fb_val = float(np.dot(dfe_taps, past_d))
        center = int(round(lock_sample + k * sps))
        start = max(0, center - half_sps)
        end = min(out.size, start + sps)
        out[start:end] -= fb_val

    return out


def extract_eye_traces(
    waveform: np.ndarray,
    center_sample: float,
    sps: int,
    start_symbol: int = 1000,
    max_traces: int = 1500,
    span_ui: float = 2.0,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Slice oversampled waveform into symbol-aligned `span_ui` eye traces centered at `0 UI`.

    Returns
    -------
    t_ui : np.ndarray, shape (n_win,)
        Time axis in UI over [-span_ui/2, +span_ui/2).
    traces : np.ndarray, shape (n_traces, n_win)
        Stacked eye traces.
    """
    half_win = int(round(0.5 * span_ui * sps))
    win_len = 2 * half_win
    t_ui = (np.arange(win_len) - half_win) / float(sps)

    wave = np.asarray(waveform, dtype=np.float64)
    total_avail = int((wave.size - half_win - center_sample) // sps) - start_symbol
    n_traces = max(0, min(max_traces, total_avail))
    if n_traces == 0:
        return t_ui, np.empty((0, win_len), dtype=np.float64)

    traces = np.empty((n_traces, win_len), dtype=np.float64)
    for i in range(n_traces):
        sym_idx = start_symbol + i
        c = int(round(center_sample + sym_idx * sps))
        s = c - half_win
        traces[i] = wave[s : s + win_len]

    return t_ui, traces


def compute_eye_density(
    t_ui: np.ndarray,
    traces: np.ndarray,
    v_range: tuple[float, float] = (-1.5, 1.5),
    v_bins: int = 220,
    upsample_x: int = 4,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Build a high-resolution 2D persistence histogram (like a real-time digital scope).
    """
    if traces.size == 0:
        v_edges = np.linspace(v_range[0], v_range[1], v_bins + 1)
        return t_ui, 0.5 * (v_edges[:-1] + v_edges[1:]), np.zeros((v_bins, t_ui.size))

    n_traces, n_x = traces.shape
    if upsample_x > 1:
        t_fine = np.linspace(t_ui[0], t_ui[-1], n_x * upsample_x)
        idx_orig = np.arange(n_x, dtype=np.float64)
        idx_fine = np.linspace(0, n_x - 1, n_x * upsample_x)
        i0 = np.clip(np.floor(idx_fine).astype(int), 0, n_x - 2)
        frac = idx_fine - i0
        traces_fine = traces[:, i0] * (1.0 - frac) + traces[:, i0 + 1] * frac
    else:
        t_fine = t_ui
        traces_fine = traces

    x_tiled = np.broadcast_to(t_fine, traces_fine.shape).ravel()
    y_flat = traces_fine.ravel()

    hist, x_edges, y_edges = np.histogram2d(
        x_tiled,
        y_flat,
        bins=[t_fine.size, v_bins],
        range=[[t_fine[0], t_fine[-1]], [v_range[0], v_range[1]]],
    )
    v_centers = 0.5 * (y_edges[:-1] + y_edges[1:])
    return t_fine, v_centers, hist.T


def compute_bathtub_ber(
    waveform_clean_or_eq: np.ndarray,
    center_sample: float,
    sps: int,
    tx_symbols: np.ndarray,
    sigma_noise: float,
    modulation: str = "NRZ",
    start_symbol: int = 1500,
    max_symbols: int = 3000,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Compute Semi-Analytical Horizontal Bathtub BER(tau) across tau in [-0.5, +0.5] UI.

    For each phase offset tau and symbol k, evaluates exact conditional Gaussian tail
    error probability given the deterministic residual ISI voltage v_k(tau).
    """
    mod = modulation.upper()
    sigma = max(float(sigma_noise), 1e-4)
    inv_sqrt2_sigma = 1.0 / (np.sqrt(2.0) * sigma)

    half_sps = sps // 2
    offsets = np.arange(-half_sps, half_sps + 1)
    tau_ui = offsets / float(sps)

    wave = np.asarray(waveform_clean_or_eq, dtype=np.float64)
    max_avail = min(tx_symbols.size, int((wave.size - half_sps - 2 - center_sample) // sps))
    end_symbol = min(start_symbol + max_symbols, max_avail)
    if end_symbol <= start_symbol + 10:
        return tau_ui, np.full_like(tau_ui, 0.5, dtype=np.float64)

    sym_indices = np.arange(start_symbol, end_symbol)
    d_ref = tx_symbols[sym_indices]

    ber_curve = np.empty(offsets.size, dtype=np.float64)
    for idx_o, off in enumerate(offsets):
        sample_idx = np.round(center_sample + sym_indices * sps + off).astype(int)
        v = wave[sample_idx]

        if mod == "NRZ":
            # Margin to 0.0 threshold: positive when sign(v) == sign(d_ref)
            margin = d_ref * v
            pe = 0.5 * erfc(margin * inv_sqrt2_sigma)
            ber_curve[idx_o] = float(np.mean(pe))
        else:
            # Gray-coded PAM4: adjacent symbol error flips 1 of 2 bits => factor 0.5 per boundary
            pe_sym = np.zeros_like(v)
            # Lowest level (-1.0): error if v > -2/3
            m0 = d_ref < -0.6
            pe_sym[m0] = 0.5 * erfc((PAM4_THRESHOLDS[0] - v[m0]) * inv_sqrt2_sigma)
            # Inner-low (-1/3): error if v < -2/3 or v > 0
            m1 = (d_ref >= -0.6) & (d_ref < 0.0)
            pe_sym[m1] = 0.5 * erfc((v[m1] - PAM4_THRESHOLDS[0]) * inv_sqrt2_sigma) + 0.5 * erfc(
                (PAM4_THRESHOLDS[1] - v[m1]) * inv_sqrt2_sigma
            )
            # Inner-high (+1/3): error if v < 0 or v > +2/3
            m2 = (d_ref >= 0.0) & (d_ref < 0.6)
            pe_sym[m2] = 0.5 * erfc((v[m2] - PAM4_THRESHOLDS[1]) * inv_sqrt2_sigma) + 0.5 * erfc(
                (PAM4_THRESHOLDS[2] - v[m2]) * inv_sqrt2_sigma
            )
            # Highest level (+1.0): error if v < +2/3
            m3 = d_ref >= 0.6
            pe_sym[m3] = 0.5 * erfc((v[m3] - PAM4_THRESHOLDS[2]) * inv_sqrt2_sigma)
            # Gray code: 1 bit error per 2-bit symbol for adjacent threshold crossing
            ber_curve[idx_o] = float(0.5 * np.mean(np.clip(pe_sym, 0.0, 1.0)))

    return tau_ui, np.clip(ber_curve, 1e-18, 0.5)


def evaluate_eye_and_ber(
    post_eq_waveform: np.ndarray,
    center_sample: float,
    sps: int,
    tx_bits: np.ndarray,
    tx_symbols: np.ndarray,
    rx_decisions: np.ndarray,
    sigma_eff: float,
    modulation: str = "NRZ",
    warmup_symbols: int = 2500,
) -> tuple[EyeMetrics, np.ndarray, np.ndarray]:
    """
    Compute comprehensive EyeMetrics + Horizontal Bathtub BER curve.
    """
    mod = modulation.upper()
    n_eval_start = min(warmup_symbols, max(0, tx_symbols.size // 4))

    # 1. Empirical SER & Gray-coded BER after warmup
    d_true = tx_symbols[n_eval_start : rx_decisions.size]
    d_dec = rx_decisions[n_eval_start : d_true.size + n_eval_start]
    ser = float(np.mean(np.abs(d_true - d_dec) > 0.1)) if d_true.size > 0 else 1.0

    if mod == "NRZ":
        b_true = tx_bits[n_eval_start : n_eval_start + d_dec.size]
        b_dec = nrz_to_bits(d_dec)
    else:
        b_true = tx_bits[2 * n_eval_start : 2 * (n_eval_start + d_dec.size)]
        b_dec = pam4_gray_to_bits(d_dec)
    ber_emp = float(np.mean(b_true != b_dec)) if b_true.size > 0 else 0.5

    # 2. Sampled center amplitudes & Eye Heights / PAM4 RLM
    sym_idx = np.arange(n_eval_start, min(tx_symbols.size, int((post_eq_waveform.size - sps) // sps)))
    center_samples = post_eq_waveform[np.round(center_sample + sym_idx * sps).astype(int)]
    ref_syms = tx_symbols[sym_idx]

    if mod == "NRZ":
        hi_vals = center_samples[ref_syms > 0.0]
        lo_vals = center_samples[ref_syms < 0.0]
        eh = float(max(0.0, np.percentile(hi_vals, 1.0) - np.percentile(lo_vals, 99.0)))
        eye_heights = [eh]
        rlm = 1.0
    else:
        means = []
        p_low = []
        p_high = []
        for lvl in PAM4_LEVELS:
            vals = center_samples[np.abs(ref_syms - lvl) < 0.15]
            if vals.size == 0:
                means.append(float(lvl))
                p_low.append(float(lvl))
                p_high.append(float(lvl))
            else:
                means.append(float(np.mean(vals)))
                p_low.append(float(np.percentile(vals, 1.5)))
                p_high.append(float(np.percentile(vals, 98.5)))

        eye_heights = [
            float(max(0.0, p_low[1] - p_high[0])),
            float(max(0.0, p_low[2] - p_high[1])),
            float(max(0.0, p_low[3] - p_high[2])),
        ]
        v0, v1, v2, v3 = means
        v_mid = 0.5 * (v0 + v3)
        denom0 = v0 - v_mid
        denom3 = v3 - v_mid
        if abs(denom0) > 1e-6 and abs(denom3) > 1e-6:
            es1 = (v1 - v_mid) / denom0
            es2 = (v2 - v_mid) / denom3
            rlm = float(np.clip(min(3.0 * es1, 3.0 * es2, 2.0 - 3.0 * es1, 2.0 - 3.0 * es2), 0.0, 1.0))
        else:
            rlm = 0.0

    # 3. Bathtub BER & Horizontal Opening
    tau_ui, ber_bathtub = compute_bathtub_ber(
        post_eq_waveform,
        center_sample=center_sample,
        sps=sps,
        tx_symbols=tx_symbols,
        sigma_noise=sigma_eff,
        modulation=mod,
        start_symbol=n_eval_start,
    )
    open_1e3 = tau_ui[ber_bathtub < 1e-3]
    eye_width_ui = float(open_1e3[-1] - open_1e3[0]) if open_1e3.size >= 2 else 0.0

    open_1e12 = tau_ui[ber_bathtub <= 1e-12]
    horiz_1e12 = float(open_1e12[-1] - open_1e12[0]) if open_1e12.size >= 2 else 0.0

    metrics = EyeMetrics(
        modulation=mod,
        eye_heights=eye_heights,
        min_eye_height=float(min(eye_heights)),
        eye_width_ui=eye_width_ui,
        horiz_opening_1e12_ui=horiz_1e12,
        rlm=rlm,
        ber_counted=ber_emp,
        ser_counted=ser,
    )
    return metrics, tau_ui, ber_bathtub
