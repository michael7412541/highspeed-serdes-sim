"""
Transmitter Feed-Forward Equalizer (TX FFE) & Pulse Shaper.

Key Hardware Constraint (Peak-Swing / Headroom Normalization):
In CMOS voltage-mode (SST) or current-mode (CML) TX drivers, total DAC segments
or tail current is fixed, imposing an L1 peak-amplitude constraint:
    sum_k |w[k]| = 1.0

Consequently, TX FFE equalizes the channel by *de-emphasizing* low-frequency UI runs
rather than boosting peak swing above V_max. It uniquely cancels PRE-CURSOR ISI
(which causal RX DFE cannot touch) as well as first post-cursor ISI.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import numpy as np
from scipy import signal


@dataclass
class TxFFE:
    """
    Symbol-spaced FIR Feed-Forward Equalizer with peak-power L1 normalization.

    Parameters
    ----------
    taps : list[float] or np.ndarray
        Symbol-spaced FIR tap weights, e.g. [-0.10, 0.72, -0.18] for 1 pre-cursor,
        main cursor, and 1 post-cursor. Automatically normalized so sum(|taps|) = 1.
    main_cursor_index : int
        Index of the main cursor c_0 in `taps` (default: 1 for 3-tap FFE).
    """

    taps: list[float] | np.ndarray = field(default_factory=lambda: [0.0, 1.0, 0.0])
    main_cursor_index: int = 1

    def __post_init__(self) -> None:
        raw = np.asarray(self.taps, dtype=np.float64)
        if raw.ndim != 1 or raw.size == 0:
            raise ValueError("TX FFE taps must be a non-empty 1D array.")
        l1_norm = np.sum(np.abs(raw))
        if l1_norm <= 0.0:
            raise ValueError("TX FFE taps cannot all be zero.")
        self.weights: np.ndarray = raw / l1_norm
        if not (0 <= self.main_cursor_index < self.weights.size):
            self.main_cursor_index = int(np.argmax(np.abs(self.weights)))

    @property
    def dc_gain(self) -> float:
        """Normalized steady-state swing for long identical-bit runs (sum of taps)."""
        return float(np.sum(self.weights))

    @property
    def deemphasis_db(self) -> float:
        """
        Ratio of Nyquist alternating pattern gain to DC steady-state gain in dB:
        20 * log10( |H(f_nyq)| / |H(0)| ).
        """
        alternating = np.sum(self.weights * ((-1.0) ** np.arange(self.weights.size)))
        dc = max(abs(self.dc_gain), 1e-12)
        return float(20.0 * np.log10(max(abs(alternating), 1e-12) / dc))

    def filter_symbols(self, symbols: np.ndarray) -> np.ndarray:
        """Apply symbol-rate FIR equalization prior to DAC / ZOH pulse shaping."""
        sym = np.asarray(symbols, dtype=np.float64)
        # Causal FIR output aligned to symbol stream length
        return signal.lfilter(self.weights, [1.0], sym)

    def synthesize_waveform(
        self,
        symbols: np.ndarray,
        sps: int = 32,
        tx_rise_time_ui: float = 0.20,
        rj_rms_ui: float = 0.0,
        rng: np.random.Generator | None = None,
    ) -> np.ndarray:
        """
        Convert symbol stream into an oversampled continuous-time-like TX waveform
        with Zero-Order Hold (1-UI rectangular pulse), optional TX rise/fall bandwidth
        filtering, and optional Random Jitter (RJ) on transitions.
        """
        eq_symbols = self.filter_symbols(symbols)

        if rj_rms_ui <= 0.0:
            waveform = np.repeat(eq_symbols, sps)
        else:
            if rng is None:
                rng = np.random.default_rng(123)
            # Perturb symbol transition edges by Gaussian random jitter
            n_sym = eq_symbols.size
            n_total = n_sym * sps
            waveform = np.empty(n_total, dtype=np.float64)
            nominal_edges = np.arange(n_sym + 1, dtype=np.float64) * sps
            jitter_samples = rng.normal(0.0, rj_rms_ui * sps, size=n_sym + 1)
            jitter_samples[0] = 0.0
            jitter_samples[-1] = 0.0
            edges = np.clip(np.round(nominal_edges + jitter_samples).astype(int), 0, n_total)
            edges = np.maximum.accumulate(edges)
            for k in range(n_sym):
                waveform[edges[k] : edges[k + 1]] = eq_symbols[k]
            if edges[-1] < n_total:
                waveform[edges[-1] :] = eq_symbols[-1]

        # Smooth sharp digital edges with a Gaussian / 1st-order driver bandwidth filter
        if tx_rise_time_ui > 0.0:
            # 20%-80% rise time of Gaussian filter ~ 1.68 * sigma
            sigma_samples = max((tx_rise_time_ui * sps) / 1.68, 0.5)
            half_win = max(int(np.ceil(3.5 * sigma_samples)), 2)
            n_grid = np.arange(-half_win, half_win + 1, dtype=np.float64)
            gauss_kernel = np.exp(-0.5 * (n_grid / sigma_samples) ** 2)
            gauss_kernel /= np.sum(gauss_kernel)
            waveform = signal.fftconvolve(waveform, gauss_kernel, mode="same")

        return waveform
