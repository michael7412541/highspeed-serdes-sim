"""
Adaptive Decision Feedback Equalizer (RX DFE) + Variable Gain Amplifier (VGA).

Why DFE is indispensable in high-speed SerDes:
- Linear equalizers (CTLE) amplify high-frequency AWGN and crosstalk along with
  the attenuated signal.
- DFE subtracts post-cursor ISI using *noiseless* sliced past symbols d_hat[k-i]:
      y[k] = g * x[k] - sum_{i=1}^{N} w_i * d_hat[k - i]
  canceling post-cursor ISI *without amplifying thermal noise*!
- Trade-off: Slicing errors can cause bursty Error Propagation if |w_1| is too large,
  and feedback loop timing closure within 1 UI (e.g. 35.7 ps at 28 GBaud) is critical.
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from .prbs import PAM4_LEVELS, PAM4_THRESHOLDS


@dataclass
class DFEResult:
    """Outputs and adaptation history of the VGA + LMS DFE loop."""

    equalized_samples: np.ndarray
    decisions: np.ndarray
    errors: np.ndarray
    tap_history: np.ndarray
    vga_history: np.ndarray
    final_taps: np.ndarray
    final_vga_gain: float


class AdaptiveDFE:
    """
    Symbol-spaced Decision Feedback Equalizer with joint LMS tap + VGA adaptation.

    Supports both NRZ ({-1, +1}) and PAM4 ({-1, -1/3, +1/3, +1}) constellations,
    as well as training-sequence (data-aided) warmup followed by decision-directed
    tracking.
    """

    def __init__(
        self,
        n_taps: int = 5,
        mu_dfe: float = 3e-3,
        mu_vga: float = 2e-3,
        modulation: str = "NRZ",
        init_vga_gain: float | None = None,
        tap_clip: float = 0.85,
    ) -> None:
        if n_taps < 0:
            raise ValueError("n_taps must be >= 0.")
        self.n_taps = int(n_taps)
        self.mu_dfe = float(mu_dfe)
        self.mu_vga = float(mu_vga)
        self.modulation = modulation.upper()
        if self.modulation not in ("NRZ", "PAM4"):
            raise ValueError("modulation must be 'NRZ' or 'PAM4'.")
        self.init_vga_gain = init_vga_gain
        self.tap_clip = float(tap_clip)

    @staticmethod
    def slice_one(val: float, is_pam4: bool) -> float:
        """Fast scalar hard slicer for inner symbol-rate feedback loop."""
        if not is_pam4:
            return 1.0 if val >= 0.0 else -1.0
        if val < PAM4_THRESHOLDS[0]:
            return float(PAM4_LEVELS[0])
        if val < PAM4_THRESHOLDS[1]:
            return float(PAM4_LEVELS[1])
        if val < PAM4_THRESHOLDS[2]:
            return float(PAM4_LEVELS[2])
        return float(PAM4_LEVELS[3])

    def estimate_initial_vga(self, samples: np.ndarray) -> float:
        """Estimate initial VGA gain from input RMS vs target constellation RMS."""
        rms_in = float(np.sqrt(np.mean(np.square(samples[: min(len(samples), 2048)]))))
        if rms_in < 1e-9:
            return 1.0
        # Ideal RMS: NRZ {-1,+1} -> 1.0; PAM4 {-1,-1/3,+1/3,+1} -> sqrt(5/9) = 0.745356
        target_rms = 1.0 if self.modulation == "NRZ" else np.sqrt(5.0 / 9.0)
        return float(np.clip(target_rms / rms_in, 0.2, 20.0))

    def process_symbols(
        self,
        rx_symbols: np.ndarray,
        training_symbols: np.ndarray | None = None,
        n_train: int = 0,
    ) -> DFEResult:
        """
        Run symbol-rate VGA + LMS DFE over already baud-sampled inputs `rx_symbols`.
        """
        x = np.asarray(rx_symbols, dtype=np.float64)
        n_sym = x.size
        is_pam4 = self.modulation == "PAM4"

        g = self.estimate_initial_vga(x) if self.init_vga_gain is None else float(self.init_vga_gain)
        w = np.zeros(self.n_taps, dtype=np.float64)
        past_d = np.zeros(self.n_taps, dtype=np.float64)

        y_out = np.empty(n_sym, dtype=np.float64)
        d_out = np.empty(n_sym, dtype=np.float64)
        e_out = np.empty(n_sym, dtype=np.float64)
        w_hist = np.empty((n_sym, self.n_taps), dtype=np.float64)
        g_hist = np.empty(n_sym, dtype=np.float64)

        use_train = training_symbols is not None and n_train > 0

        for k in range(n_sym):
            xk = x[k]
            fb = float(np.dot(w, past_d)) if self.n_taps > 0 else 0.0
            yk = g * xk - fb
            d_hat = self.slice_one(yk, is_pam4)

            ref_d = float(training_symbols[k]) if (use_train and k < n_train) else d_hat
            ek = yk - ref_d

            # LMS updates: minimize 0.5 * ek^2
            if self.mu_vga > 0.0:
                g = float(np.clip(g - self.mu_vga * ek * xk, 0.1, 30.0))
            if self.n_taps > 0 and self.mu_dfe > 0.0:
                w = np.clip(w + self.mu_dfe * ek * past_d, -self.tap_clip, self.tap_clip)

            if self.n_taps > 0:
                if self.n_taps > 1:
                    past_d[1:] = past_d[:-1]
                past_d[0] = ref_d

            y_out[k] = yk
            d_out[k] = d_hat
            e_out[k] = ek
            if self.n_taps > 0:
                w_hist[k] = w
            g_hist[k] = g

        return DFEResult(
            equalized_samples=y_out,
            decisions=d_out,
            errors=e_out,
            tap_history=w_hist,
            vga_history=g_hist,
            final_taps=w.copy(),
            final_vga_gain=g,
        )
