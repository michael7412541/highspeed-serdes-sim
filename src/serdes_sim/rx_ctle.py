"""
Receiver Continuous-Time Linear Equalizer (RX CTLE).

Implements the IEEE 802.3 standard 1-zero, 2-pole analog active CTLE transfer
function mapped to discrete time via the bilinear transform:

                     omega_p1 * omega_p2       s + omega_z
    H_CTLE(s) = G0 * ------------------- * -------------------------
                          omega_z          (s + omega_p1)(s + omega_p2)

where:
- G0 = 10^(-peaking_db / 20) sets DC attenuation so peak gain near Nyquist is ~0 dB
  (preventing front-end saturation while providing `peaking_db` of high-frequency boost).
- f_z  = f_p1 / 10^(peaking_db / 20) places the zero below Nyquist to boost high frequencies.
- f_p1 ~ 0.85 * f_nyquist, f_p2 ~ 1.8 * f_nyquist roll off out-of-band high-frequency noise!
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from scipy import signal


@dataclass
class CTLE:
    """
    Analog-modeled Continuous-Time Linear Equalizer (1-zero, 2-pole).

    Parameters
    ----------
    baud_rate : float
        Symbol rate in Hz (e.g., 28e9).
    sps : int
        Oversampling factor (samples per UI).
    peaking_db : float
        Target AC peaking boost relative to DC gain (in dB), e.g., 0 to 12 dB.
    dc_gain_db : float | None
        Explicit DC gain in dB. If None, defaults to `-peaking_db` so max gain ~ 0 dB
        (passive-like peak ceiling matching standard CML source-degenerated CTLE).
    f_pole1_ratio : float
        First pole frequency normalized to Nyquist frequency (default 0.90).
    f_pole2_ratio : float
        Second pole frequency normalized to Nyquist frequency (default 1.90).
    """

    baud_rate: float = 28e9
    sps: int = 32
    peaking_db: float = 7.5
    dc_gain_db: float | None = None
    f_pole1_ratio: float = 0.70
    f_pole2_ratio: float = 1.45

    def __post_init__(self) -> None:
        self.fs = self.baud_rate * self.sps
        self.f_nyquist = self.baud_rate / 2.0
        if self.dc_gain_db is None:
            self._dc_gain_db = -float(self.peaking_db)
        else:
            self._dc_gain_db = float(self.dc_gain_db)

        self.b_analog, self.a_analog, self.b_dig, self.a_dig = self._design_filter()

    def _design_filter(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        if abs(self.peaking_db) < 1e-6 and abs(self._dc_gain_db) < 1e-6:
            one = np.array([1.0], dtype=np.float64)
            return one, one, one, one

        g_dc = 10.0 ** (self._dc_gain_db / 20.0)
        fp1 = self.f_pole1_ratio * self.f_nyquist
        fp2 = self.f_pole2_ratio * self.f_nyquist

        # Exact zero placement so peak-to-DC gain at geometric mean sqrt(fp1*fp2) ~ f_nyquist
        # equals `peaking_db` after accounting for both poles' roll-off!
        target_power_boost = 10.0 ** (max(self.peaking_db, 0.0) / 10.0)
        pole_factor = (1.0 + fp2 / fp1) * (1.0 + fp1 / fp2)
        denom_sq = max(target_power_boost * pole_factor - 1.0, (fp2 / fp1) + 1e-6)
        fz = np.sqrt((fp1 * fp2) / denom_sq)

        wz = 2.0 * np.pi * fz
        wp1 = 2.0 * np.pi * fp1
        wp2 = 2.0 * np.pi * fp2

        # H(s) = g_dc * (wp1 * wp2 / wz) * (s + wz) / ((s + wp1)*(s + wp2))
        scale = g_dc * (wp1 * wp2) / wz
        b_s = scale * np.array([1.0, wz], dtype=np.float64)
        a_s = np.convolve([1.0, wp1], [1.0, wp2]).astype(np.float64)

        b_z, a_z = signal.bilinear(b_s, a_s, fs=self.fs)
        return b_s, a_s, b_z, a_z

    def equalize(self, rx_waveform: np.ndarray) -> np.ndarray:
        """Pass oversampled RX waveform through causal discrete-time CTLE."""
        return signal.lfilter(self.b_dig, self.a_dig, np.asarray(rx_waveform, dtype=np.float64))

    def impulse_response(self, length_ui: int = 8) -> np.ndarray:
        """Compute discrete-time CTLE impulse response for pulse analysis."""
        imp = np.zeros(int(length_ui * self.sps), dtype=np.float64)
        imp[0] = 1.0
        return self.equalize(imp)

    def frequency_response(self, n_points: int = 2048) -> tuple[np.ndarray, np.ndarray]:
        """Return (freqs_hz, mag_db) of the CTLE transfer function."""
        w, h = signal.freqz(self.b_dig, self.a_dig, worN=n_points, fs=self.fs)
        mag_db = 20.0 * np.log10(np.maximum(np.abs(h), 1e-15))
        return w, mag_db

    @property
    def realized_peaking_db(self) -> float:
        """Actual peak-to-DC boost in dB realized by the pole/zero pair."""
        _, mag_db = self.frequency_response(n_points=2048)
        return float(np.max(mag_db) - mag_db[0])
