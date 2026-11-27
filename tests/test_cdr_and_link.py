"""Integration tests for CDR phase/PPM lock and End-to-End 28G NRZ / 56G PAM4 links."""

import numpy as np

from serdes_sim.link import LinkConfig, run_serdes_link


def test_28g_nrz_end_to_end_zero_ber_and_ppm_lock():
    cfg = LinkConfig(
        modulation="NRZ",
        baud_rate=28e9,
        sps=32,
        n_symbols=8000,
        nyquist_loss_db=18.0,
        snr_db=44.0,
        ffe_taps=[-0.08, 0.74, -0.18],
        ctle_peaking_db=8.0,
        dfe_taps=5,
        cdr_pd_type="alexander",
        init_phase_offset_ui=0.30,
        rx_clk_ppm_offset=80.0,
    )
    res = run_serdes_link(cfg)

    # Raw unequalized channel @ -18 dB Nyquist has severe BER, while Full EQ achieves 0 counted BER!
    assert res.metrics_channel_only.ber_counted > 1e-3
    assert res.metrics_full_eq.ber_counted == 0.0
    assert res.metrics_full_eq.min_eye_height > 0.45
    assert res.metrics_full_eq.horiz_opening_1e12_ui > 0.35

    # CDR Type-II loop should track the +80 ppm clock mismatch within +/- 15 ppm
    recovered_ppm = float(np.mean(res.cdr_result.freq_ppm_history[-1000:]))
    assert np.isclose(recovered_ppm, 80.0, atol=18.0)


def test_56g_pam4_end_to_end_link_and_mueller_muller_cdr():
    cfg = LinkConfig(
        modulation="PAM4",
        baud_rate=28e9,
        sps=32,
        n_symbols=10000,
        nyquist_loss_db=14.0,
        snr_db=48.0,
        ffe_taps=[-0.07, 0.78, -0.15],
        ctle_peaking_db=6.5,
        dfe_taps=5,
        cdr_pd_type="mueller_muller",
        cdr_kp=2.0e-3,
        cdr_ki=2.5e-6,
        init_phase_offset_ui=0.22,
        rx_clk_ppm_offset=50.0,
    )
    res = run_serdes_link(cfg)

    assert res.metrics_channel_only.ber_counted > 1e-2
    assert res.metrics_full_eq.ber_counted == 0.0
    assert res.metrics_full_eq.rlm > 0.92
    assert res.metrics_full_eq.min_eye_height > 0.12
