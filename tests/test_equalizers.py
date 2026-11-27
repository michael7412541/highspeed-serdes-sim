"""Unit tests for TX FFE, Physical Channel, RX CTLE, and Adaptive LMS DFE."""

import numpy as np

from serdes_sim.channel import LossyChannel
from serdes_sim.prbs import bits_to_nrz, bits_to_pam4_gray, generate_prbs
from serdes_sim.rx_ctle import CTLE
from serdes_sim.rx_dfe import AdaptiveDFE
from serdes_sim.tx import TxFFE


def test_tx_ffe_peak_power_constraint():
    ffe = TxFFE(taps=[-0.2, 1.4, -0.4], main_cursor_index=1)
    # Peak output swing constraint requires L1 norm == 1.0
    assert np.isclose(np.sum(np.abs(ffe.weights)), 1.0)
    assert ffe.deemphasis_db > 5.0


def test_lossy_channel_nyquist_insertion_loss():
    target_loss_db = 16.0
    ch = LossyChannel(baud_rate=28e9, sps=32, nyquist_loss_db=target_loss_db)
    freqs, s21_db = ch.frequency_response(n_points=4096)
    idx_nyq = int(np.argmin(np.abs(freqs - 14e9)))
    # Synthesized causal truncated FIR S21 at Nyquist should match within 0.5 dB
    assert np.isclose(s21_db[idx_nyq], -target_loss_db, atol=0.5)

    # Single-bit pulse response should have dominant positive main cursor and causal tail
    _, pulse, peak_idx = ch.single_bit_response()
    assert pulse[peak_idx] > 0.2
    assert np.max(np.abs(pulse[: max(1, peak_idx - 3 * ch.sps)])) < 0.02


def test_ctle_ac_peaking():
    ctle = CTLE(baud_rate=28e9, sps=32, peaking_db=8.0)
    freqs, mag_db = ctle.frequency_response(n_points=4096)
    dc_gain = mag_db[0]
    peak_gain = np.max(mag_db)
    assert peak_gain - dc_gain > 5.5
    # Out-of-band gain well above 2nd pole should roll off
    idx_high = int(np.argmin(np.abs(freqs - 80e9)))
    assert mag_db[idx_high] < peak_gain - 3.0


def test_adaptive_lms_dfe_identifies_post_cursors_nrz_and_pam4():
    # Known discrete post-cursor channel: x[k] = 0.5 * (d[k] + 0.35*d[k-1] - 0.15*d[k-2] + 0.08*d[k-3])
    true_post = np.array([0.35, -0.15, 0.08])
    h_sym = np.concatenate([[1.0], true_post]) * 0.5

    for mod in ("NRZ", "PAM4"):
        bits = generate_prbs(16000, order=15, seed=101)
        d = bits_to_nrz(bits) if mod == "NRZ" else bits_to_pam4_gray(bits)
        rx_sym = np.convolve(d, h_sym, mode="full")[: d.size]

        dfe = AdaptiveDFE(n_taps=3, mu_dfe=4e-3, mu_vga=3e-3, modulation=mod)
        res = dfe.process_symbols(rx_sym, training_symbols=d, n_train=1500)

        assert np.isclose(res.final_vga_gain, 2.0, atol=0.08)
        assert np.allclose(res.final_taps, true_post, atol=0.04)
        # Zero symbol errors in steady state
        assert np.allclose(res.decisions[3000:], d[3000:])
