"""
Physical High-Speed Copper / PCB Trace Channel Model.

Models frequency-dependent attenuation caused by:
1. Conductor Skin Effect     : loss_dB(f) ~ k_skin * sqrt(f)
2. Dielectric Loss (tan d)   : loss_dB(f) ~ k_diel * f

Constructs a strictly causal, minimum-phase discrete-time impulse response via
real-cepstrum Hilbert reconstruction so that group delay dispersion produces
realistic pre-cursor (~1 UI) and long post-cursor (5-12 UI) inter-symbol
interference (ISI), matching FR4 / Megtron-6 backplane channels.
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from scipy import signal


@dataclass
class LossyChannel:
    """
    Causal frequency-dependent wireline channel model.

    Parameters
    ----------
    baud_rate : float
        Symbol rate in Baud (Hz), e.g., 28e9 for 28G NRZ or 56G PAM4.
    sps : int
        Oversampling ratio (samples per symbol / UI), e.g., 32.
    nyquist_loss_db : float
        Positive insertion loss (in dB) at Nyquist frequency (baud_rate / 2).
        E.g., 16.0 means S21(f_nyq) = -16 dB.
    skin_effect_ratio : float
        Fraction [0, 1] of Nyquist loss attributed to skin effect (~sqrt(f));
        the remainder (1 - skin_effect_ratio) is dielectric loss (~f).
    impulse_ui : int
        Truncated impulse response length in Unit Intervals (UI).
    bulk_delay_ui : float
        Pure propagation delay prepended (in UI) for clean causal visualization.
    """

    baud_rate: float = 28e9
    sps: int = 32
    nyquist_loss_db: float = 16.0
    skin_effect_ratio: float = 0.65
    impulse_ui: int = 20
    bulk_delay_ui: float = 1.5

    def __post_init__(self) -> None:
        if self.nyquist_loss_db < 0:
            raise ValueError("nyquist_loss_db should be non-negative (e.g. 16.0 for -16 dB S21).")
        self.fs = self.baud_rate * self.sps
        self.f_nyquist = self.baud_rate / 2.0
        self.impulse_response = self._synthesize_causal_impulse()

    def attenuation_db(self, freqs_hz: np.ndarray) -> np.ndarray:
        """Compute positive attenuation (dB) at given frequencies (Hz)."""
        f_norm = np.maximum(np.asarray(freqs_hz, dtype=np.float64), 0.0) / self.f_nyquist
        r = np.clip(self.skin_effect_ratio, 0.0, 1.0)
        return self.nyquist_loss_db * (r * np.sqrt(f_norm) + (1.0 - r) * f_norm)

    def frequency_response(self, n_points: int = 2048) -> tuple[np.ndarray, np.ndarray]:
        """Return (freqs_hz, s21_db) from synthesized discrete impulse response."""
        w, h = signal.freqz(self.impulse_response, worN=n_points, fs=self.fs)
        s21_db = 20.0 * np.log10(np.maximum(np.abs(h), 1e-15))
        return w, s21_db

    def _synthesize_causal_impulse(self) -> np.ndarray:
        """Synthesize minimum-phase causal impulse response via real cepstrum."""
        n_fft = max(8192, int(2 ** np.ceil(np.log2(self.impulse_ui * self.sps * 8))))
        # Full two-sided frequency axis magnitudes
        freqs_pos = np.fft.rfftfreq(n_fft, d=1.0 / self.fs)
        atten_pos_db = self.attenuation_db(freqs_pos)
        mag_pos = 10.0 ** (-atten_pos_db / 20.0)
        mag_pos = np.maximum(mag_pos, 1e-12)

        # Mirror to two-sided symmetric spectrum of length n_fft
        mag_full = np.concatenate([mag_pos, mag_pos[-2:0:-1]])
        log_mag = np.log(mag_full)

        # Real cepstrum minimum-phase reconstruction
        cepstrum = np.fft.ifft(log_mag).real
        causal_win = np.zeros(n_fft, dtype=np.float64)
        causal_win[0] = 1.0
        causal_win[1 : n_fft // 2] = 2.0
        causal_win[n_fft // 2] = 1.0

        h_min_spec = np.exp(np.fft.fft(cepstrum * causal_win))

        # Apply fractional/integer bulk delay in frequency domain
        delay_samples = self.bulk_delay_ui * self.sps
        k_bins = np.fft.fftfreq(n_fft) * n_fft  # integer bin indices (-N/2 .. N/2-1)
        phase_delay = np.exp(-1j * 2.0 * np.pi * k_bins * delay_samples / n_fft)

        h_time = np.fft.ifft(h_min_spec * phase_delay).real
        n_keep = int(self.impulse_ui * self.sps)
        h_trunc = h_time[:n_keep].copy()

        # Apply gentle raised-cosine tail taper on last 1 UI to prevent truncation ripple
        taper_len = self.sps
        if n_keep > 2 * taper_len:
            taper = 0.5 * (1.0 + np.cos(np.linspace(0.0, np.pi, taper_len)))
            h_trunc[-taper_len:] *= taper

        return h_trunc

    def single_bit_response(self, extra_filter: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray, int]:
        """
        Compute the Single-Bit Response (SBR) / Pulse Response for a 1-UI rectangular NRZ pulse.

        Parameters
        ----------
        extra_filter : np.ndarray, optional
            Optional oversampled impulse response (e.g., CTLE) to cascade with channel.

        Returns
        -------
        t_ui : np.ndarray
            Time axis in Unit Intervals (UI) centered at main cursor peak (t = 0 UI).
        pulse : np.ndarray
            Oversampled pulse response waveform.
        peak_idx : int
            Sample index of the main cursor peak.
        """
        rect_pulse = np.ones(self.sps, dtype=np.float64)
        pulse = signal.fftconvolve(rect_pulse, self.impulse_response, mode="full")
        if extra_filter is not None:
            pulse = signal.fftconvolve(pulse, extra_filter, mode="full")
        peak_idx = int(np.argmax(np.abs(pulse)))
        t_ui = (np.arange(pulse.size) - peak_idx) / float(self.sps)
        return t_ui, pulse, peak_idx

    def cursor_taps(self, n_pre: int = 2, n_post: int = 8) -> tuple[np.ndarray, np.ndarray]:
        """
        Extract symbol-spaced ISI cursors [c_{-n_pre}, ..., c_0, ..., c_{+n_post}]
        sampled around the main cursor peak of the Single-Bit Response.
        """
        _, pulse, peak_idx = self.single_bit_response()
        offsets = np.arange(-n_pre, n_post + 1)
        sample_indices = peak_idx + offsets * self.sps
        taps = np.zeros_like(offsets, dtype=np.float64)
        valid = (sample_indices >= 0) & (sample_indices < pulse.size)
        taps[valid] = pulse[sample_indices[valid]]
        return offsets, taps

    def propagate(
        self,
        tx_waveform: np.ndarray,
        snr_db: float | None = 28.0,
        rng: np.random.Generator | None = None,
    ) -> np.ndarray:
        """
        Convolve oversampled TX waveform with channel impulse response and add AWGN.

        Note: Noise variance is referenced to unit TX swing over the receiver
        Nyquist bandwidth so equalizers (CTLE vs DFE) fairly reflect high-frequency
        noise amplification!
        """
        rx_clean = signal.fftconvolve(tx_waveform, self.impulse_response, mode="full")[: tx_waveform.size]
        if snr_db is None:
            return rx_clean

        if rng is None:
            rng = np.random.default_rng(42)

        # Reference broadband noise density N0 such that integrated noise inside [0, f_nyquist]
        # yields sigma_nyq^2 = 10^(-snr_db / 10). Since fs/2 = sps * f_nyquist, broadband
        # sample variance at fs is sigma_sample^2 = sps * 10^(-snr_db / 10).
        sigma_nyq = 10.0 ** (-snr_db / 20.0)
        sigma_sample = sigma_nyq * np.sqrt(self.sps / 2.0)
        noise = rng.normal(0.0, sigma_sample, size=rx_clean.shape)
        return rx_clean + noise
