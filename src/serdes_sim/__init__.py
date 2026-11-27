"""
serdes_sim: End-to-End High-Speed NRZ & PAM4 SerDes Transceiver Simulator.

Modules:
- prbs: LFSR PRBS-7/15/31 generators and NRZ / Gray-coded PAM4 symbol mappers
- channel: Causal minimum-phase skin-effect + dielectric lossy channel model
- tx: Peak-power constrained Feed-Forward Equalizer (FFE)
- rx_ctle: Continuous-Time Linear Equalizer (analog zero/pole transfer function)
- rx_dfe: Adaptive LMS Decision Feedback Equalizer for NRZ & PAM4
- cdr: Alexander (Bang-Bang) & Mueller-Muller CDR with Type-II PI loop filter
- metrics: 2D Eye Diagram, Eye Height/Width, PAM4 RLM, and Bathtub BER analysis
- link: Full end-to-end link simulation pipeline
"""

from .channel import LossyChannel
from .cdr import ClockDataRecovery
from .link import LinkConfig, LinkSimulationResult, run_serdes_link
from .prbs import (
    bits_to_nrz,
    bits_to_pam4_gray,
    generate_prbs,
    nrz_to_bits,
    pam4_gray_to_bits,
)
from .rx_ctle import CTLE
from .rx_dfe import AdaptiveDFE
from .tx import TxFFE

__all__ = [
    "generate_prbs",
    "bits_to_nrz",
    "nrz_to_bits",
    "bits_to_pam4_gray",
    "pam4_gray_to_bits",
    "LossyChannel",
    "TxFFE",
    "CTLE",
    "AdaptiveDFE",
    "ClockDataRecovery",
    "LinkConfig",
    "LinkSimulationResult",
    "run_serdes_link",
]
