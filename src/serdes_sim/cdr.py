"""
Clock and Data Recovery (CDR) & Joint RX Timing/Equalization Loop.

Supports three industry-standard Phase Detectors (PDs):
1. Alexander (Bang-Bang) 2x-Oversampled PD:
   Uses data[k-1], edge[k-0.5], data[k] transitions to vote Early (-1) / Late (+1).
2. Gardner 2x-Oversampled Linear PD:
   pd_err = x_edge * (d_hat[k-1] - d_hat[k]), constellation-agnostic (NRZ & PAM4!).
3. Mueller-Muller 1x Baud-Rate PD:
   pd_err = y[k-1] * d_hat[k] - y[k] * d_hat[k-1], eliminating the 2x edge ADC/slicer
   in 56G/112G DSP PAM4 receivers!

Coupled with a 2nd-Order Type-II Proportional-Integral (PI) Digital Loop Filter:
- Proportional path (Kp): corrects instantaneous phase offset.
- Integral path (Ki)    : tracks TX/RX crystal clock frequency mismatch (PPM offset)
                          with zero steady-state phase error!
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from .rx_dfe import AdaptiveDFE


@dataclass
class CDRResult:
    """Outputs of CDR timing recovery (+ optional joint VGA/DFE)."""

    sampled_ctle: np.ndarray
    equalized_samples: np.ndarray
    decisions: np.ndarray
    errors: np.ndarray
    phase_ui_history: np.ndarray
    freq_ppm_history: np.ndarray
    pd_error_history: np.ndarray
    sample_indices: np.ndarray
    tap_history: np.ndarray
    vga_history: np.ndarray
    final_dfe_taps: np.ndarray
    final_vga_gain: float


class ClockDataRecovery:
    """
    2nd-Order Type-II Digital CDR with linear phase interpolation.

    Parameters
    ----------
    sps : int
        Samples per UI of the incoming oversampled RX waveform.
    pd_type : str
        Phase detector architecture: 'alexander', 'gardner', or 'mueller_muller'.
    kp : float
        Proportional loop gain (UI per unit PD error), e.g., 2e-3.
    ki : float
        Integral loop gain (UI/symbol per unit PD error), e.g., 2e-6.
    modulation : str
        'NRZ' or 'PAM4'.
    """

    def __init__(
        self,
        sps: int = 32,
        pd_type: str = "gardner",
        kp: float = 3e-3,
        ki: float = 4e-6,
        modulation: str = "NRZ",
    ) -> None:
        self.sps = int(sps)
        self.pd_type = pd_type.lower()
        if self.pd_type not in ("alexander", "gardner", "mueller_muller"):
            raise ValueError("pd_type must be 'alexander', 'gardner', or 'mueller_muller'.")
        self.kp = float(kp)
        self.ki = float(ki)
        self.modulation = modulation.upper()

    @staticmethod
    def _interp_linear(wave: np.ndarray, pos: float) -> float:
        """Fast boundary-safe linear interpolation at fractional sample index `pos`."""
        n = wave.size
        if pos <= 0.0:
            return float(wave[0])
        if pos >= n - 1.0:
            return float(wave[-1])
        i0 = int(pos)
        frac = pos - i0
        return float(wave[i0] * (1.0 - frac) + wave[i0 + 1] * frac)

    def run(
        self,
        rx_waveform: np.ndarray,
        ideal_lock_sample: float,
        n_symbols: int,
        dfe: AdaptiveDFE | None = None,
        init_phase_offset_ui: float = 0.30,
        rx_clk_ppm_offset: float = 0.0,
    ) -> CDRResult:
        """
        Execute symbol-by-symbol closed-loop CDR + VGA + Adaptive LMS DFE.

        Parameters
        ----------
        rx_waveform : np.ndarray
            Oversampled receiver waveform (typically after CTLE).
        ideal_lock_sample : float
            Sample offset corresponding to the ideal main-cursor eye center of symbol 0.
        n_symbols : int
            Number of symbols to recover.
        dfe : AdaptiveDFE, optional
            Joint symbol-rate VGA + LMS DFE instance. If None, uses 0-tap slicer.
        init_phase_offset_ui : float
            Initial sampling phase error in UI relative to `ideal_lock_sample`
            (e.g., +0.35 UI starts near the eye boundary!).
        rx_clk_ppm_offset : float
            Frequency mismatch (in parts-per-million) of the RX reference clock
            period relative to TX UI (e.g., +100.0 ppm).
        """
        wave = np.asarray(rx_waveform, dtype=np.float64)
        if dfe is None:
            dfe = AdaptiveDFE(n_taps=0, mu_dfe=0.0, mu_vga=2e-3, modulation=self.modulation)

        is_pam4 = self.modulation == "PAM4"
        n_taps = dfe.n_taps

        # Estimate initial VGA gain from coarse synchronous samples
        coarse_idx = np.clip(
            np.round(ideal_lock_sample + np.arange(min(n_symbols, 2000)) * self.sps).astype(int),
            0,
            wave.size - 1,
        )
        g = (
            dfe.estimate_initial_vga(wave[coarse_idx])
            if dfe.init_vga_gain is None
            else float(dfe.init_vga_gain)
        )
        w = np.zeros(n_taps, dtype=np.float64)
        past_d = np.zeros(n_taps, dtype=np.float64)

        # Free-running RX nominal clock step in samples/symbol (includes crystal PPM error)
        rx_nominal_step_ui = 1.0 + rx_clk_ppm_offset * 1e-6

        # PI controller state:
        # `pi_phase_ui` is the CDR Phase Interpolator offset relative to RX nominal strobe.
        # Actual sample time in UI (relative to ideal_lock_sample):
        #     t_ui[k] = k * rx_nominal_step_ui + pi_phase_ui
        # Relative to true TX symbol k center (k * 1.0 UI), residual timing error is:
        #     timing_err_ui[k] = k * (rx_nominal_step_ui - 1.0) + pi_phase_ui
        pi_phase_ui = float(init_phase_offset_ui)
        freq_integrator_ui = 0.0

        sampled_ctle = np.empty(n_symbols, dtype=np.float64)
        y_out = np.empty(n_symbols, dtype=np.float64)
        d_out = np.empty(n_symbols, dtype=np.float64)
        e_out = np.empty(n_symbols, dtype=np.float64)
        phase_err_hist = np.empty(n_symbols, dtype=np.float64)
        freq_ppm_hist = np.empty(n_symbols, dtype=np.float64)
        pd_hist = np.empty(n_symbols, dtype=np.float64)
        sample_idx_hist = np.empty(n_symbols, dtype=np.float64)
        w_hist = np.empty((n_symbols, n_taps), dtype=np.float64)
        g_hist = np.empty(n_symbols, dtype=np.float64)

        prev_v = 0.0
        prev_d = 1.0

        for k in range(n_symbols):
            curr_ui_pos = k * rx_nominal_step_ui + pi_phase_ui
            sample_pos = ideal_lock_sample + curr_ui_pos * self.sps
            edge_pos = sample_pos - 0.5 * self.sps

            xk = self._interp_linear(wave, sample_pos)
            vk = g * xk
            fb = float(np.dot(w, past_d)) if n_taps > 0 else 0.0
            yk = vk - fb
            d_hat = AdaptiveDFE.slice_one(yk, is_pam4)
            ek = yk - d_hat

            # Compute Phase Detector error (convention: pd_err > 0 => sampled LATE)
            if k == 0:
                pd_err = 0.0
            elif self.pd_type == "alexander":
                x_edge = g * self._interp_linear(wave, edge_pos)
                # Transition check (for PAM4, symmetric sign transitions across 0 give cleanest edge)
                s_prev = 1.0 if prev_d >= 0.0 else -1.0
                s_curr = 1.0 if d_hat >= 0.0 else -1.0
                if s_prev != s_curr:
                    s_edge = 1.0 if x_edge >= 0.0 else -1.0
                    pd_err = 1.0 if (s_edge == s_curr) else -1.0
                else:
                    pd_err = 0.0
            elif self.pd_type == "gardner":
                v_edge = g * self._interp_linear(wave, edge_pos)
                # Rising transition (prev_d < d_hat): if LATE, v_edge > midpoint => positive
                mid_level = 0.5 * (prev_d + d_hat)
                pd_err = (v_edge - mid_level) * (d_hat - prev_d)
            else:  # mueller_muller (baud-rate!)
                # Using pre-DFE VGA-normalized samples (or partially post-DFE excluding w1)
                # avoids w1 vs timing drift degeneracy while needing ONLY 1 sample/UI!
                v_mm = vk - (float(np.dot(w[1:], past_d[1:])) if n_taps > 1 else 0.0)
                pd_err = prev_v * d_hat - v_mm * prev_d
                prev_v = v_mm

            # Record true residual sampling phase error (mod/relative to symbol k center)
            true_phase_err_ui = curr_ui_pos - float(k)
            # Recovered clock frequency correction in PPM (negates rx_clk_ppm_offset at lock)
            recovered_ppm = -freq_integrator_ui * 1e6

            sampled_ctle[k] = xk
            y_out[k] = yk
            d_out[k] = d_hat
            e_out[k] = ek
            phase_err_hist[k] = true_phase_err_ui
            freq_ppm_hist[k] = recovered_ppm
            pd_hist[k] = pd_err
            sample_idx_hist[k] = sample_pos
            if n_taps > 0:
                w_hist[k] = w
            g_hist[k] = g

            # Update VGA + DFE via LMS
            if dfe.mu_vga > 0.0:
                g = float(np.clip(g - dfe.mu_vga * ek * xk, 0.1, 30.0))
            if n_taps > 0 and dfe.mu_dfe > 0.0:
                w = np.clip(w + dfe.mu_dfe * ek * past_d, -dfe.tap_clip, dfe.tap_clip)

            if n_taps > 0:
                if n_taps > 1:
                    past_d[1:] = past_d[:-1]
                past_d[0] = d_hat

            # Update 2nd-order Type-II PI Loop Filter (pd_err > 0 means LATE -> step earlier)
            freq_integrator_ui -= self.ki * pd_err
            pi_phase_ui += freq_integrator_ui - self.kp * pd_err

            if self.pd_type != "mueller_muller":
                prev_v = vk
            prev_d = d_hat

        return CDRResult(
            sampled_ctle=sampled_ctle,
            equalized_samples=y_out,
            decisions=d_out,
            errors=e_out,
            phase_ui_history=phase_err_hist,
            freq_ppm_history=freq_ppm_hist,
            pd_error_history=pd_hist,
            sample_indices=sample_idx_hist,
            tap_history=w_hist,
            vga_history=g_hist,
            final_dfe_taps=w.copy(),
            final_vga_gain=g,
        )
