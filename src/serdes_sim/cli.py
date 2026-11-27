"""
Command-Line Interface for running 28G NRZ / 56G PAM4 SerDes link simulations.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from .link import LinkConfig, run_serdes_link


def main() -> None:
    parser = argparse.ArgumentParser(
        description="High-Speed NRZ & PAM4 SerDes End-to-End Link Simulator"
    )
    parser.add_argument(
        "--mode",
        choices=["NRZ", "PAM4", "all"],
        default="all",
        help="Modulation format to simulate (28G NRZ, 56G PAM4, or both).",
    )
    parser.add_argument(
        "--loss",
        type=float,
        default=None,
        help="Override channel Nyquist insertion loss in dB (e.g., 18.0).",
    )
    parser.add_argument(
        "--symbols",
        type=int,
        default=12000,
        help="Number of symbols to simulate (default: 12000).",
    )
    parser.add_argument(
        "--pd",
        choices=["alexander", "gardner", "mueller_muller"],
        default="gardner",
        help="CDR Phase Detector architecture.",
    )
    args = parser.parse_args()

    modes = ["NRZ", "PAM4"] if args.mode == "all" else [args.mode]

    for mod in modes:
        default_loss = 22.0 if mod == "NRZ" else 16.0
        loss_db = args.loss if args.loss is not None else default_loss
        snr_db = 45.0 if mod == "NRZ" else 49.0
        ffe_taps = [-0.08, 0.84, -0.08] if mod == "NRZ" else [-0.07, 0.85, -0.08]
        ctle_db = 6.0 if mod == "NRZ" else 5.5

        cfg = LinkConfig(
            modulation=mod,
            baud_rate=28e9,
            n_symbols=args.symbols,
            nyquist_loss_db=loss_db,
            snr_db=snr_db,
            ffe_taps=ffe_taps,
            ctle_peaking_db=ctle_db,
            cdr_pd_type=args.pd,
        )
        line_rate_gbps = 28.0 if mod == "NRZ" else 56.0
        print("=" * 74)
        print(
            f" Simulating {line_rate_gbps:.0f} Gbps {mod} Link "
            f"(28 GBaud | Channel S21 = -{loss_db:.1f} dB @ 14 GHz | CDR = {args.pd})"
        )
        print("=" * 74)

        res = run_serdes_link(cfg)
        m0 = res.metrics_channel_only
        m1 = res.metrics_ctle_only
        m2 = res.metrics_full_eq

        print(f"  [1] Raw Channel Only   : Min Eye Height = {m0.min_eye_height:6.3f} V | "
              f"Horiz@1e-12 = {m0.horiz_opening_1e12_ui:5.2f} UI | BER = {m0.ber_counted:.2e}")
        print(f"  [2] TX FFE + RX CTLE   : Min Eye Height = {m1.min_eye_height:6.3f} V | "
              f"Horiz@1e-12 = {m1.horiz_opening_1e12_ui:5.2f} UI | BER = {m1.ber_counted:.2e}")
        print(f"  [3] Full EQ (DFE + CDR): Min Eye Height = {m2.min_eye_height:6.3f} V | "
              f"Horiz@1e-12 = {m2.horiz_opening_1e12_ui:5.2f} UI | BER = {m2.ber_counted:.2e} | "
              f"RLM = {m2.rlm:.3f}")
        print(f"      Converged VGA Gain = {res.cdr_result.final_vga_gain:.2f}x | "
              f"Converged DFE Taps = {[round(float(w), 4) for w in res.cdr_result.final_dfe_taps]}")
        print(f"      CDR Recovered Clock Offset = {res.cdr_result.freq_ppm_history[-1]:+.1f} ppm "
              f"(True RX Offset = +{cfg.rx_clk_ppm_offset:.1f} ppm)\n")


if __name__ == "__main__":
    main()
