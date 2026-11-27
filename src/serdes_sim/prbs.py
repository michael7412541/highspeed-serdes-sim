"""
PRBS Generators and NRZ / Gray-coded PAM4 Modulation Mappers.

Implements standard ITU-T / IEEE 802.3 LFSR polynomials:
- PRBS-7 : x^7 + x^6 + 1          (period = 127, short stress / framing test)
- PRBS-15: x^15 + x^14 + 1        (period = 32,767, medium ISI test)
- PRBS-31: x^31 + x^28 + 1        (period = 2^31 - 1, long stress test)

PAM4 Gray Mapping (IEEE 802.3bs/cd/ck standard):
    MSB LSB | Gray Symbol | Normalized Voltage
    --------+-------------+-------------------
     0   0  |     -3      |       -1.0
     0   1  |     -1      |       -1/3
     1   1  |     +1      |       +1/3
     1   0  |     +3      |       +1.0
Adjacent amplitude levels differ by strictly 1 bit to minimize BER under AWGN/ISI.
"""

from __future__ import annotations

import numpy as np

PAM4_LEVELS = np.array([-1.0, -1.0 / 3.0, 1.0 / 3.0, 1.0], dtype=np.float64)
PAM4_THRESHOLDS = np.array([-2.0 / 3.0, 0.0, 2.0 / 3.0], dtype=np.float64)


def generate_prbs(n_bits: int, order: int = 15, seed: int = 0x5A5A) -> np.ndarray:
    """
    Generate pseudo-random binary sequence using Fibonacci LFSR.

    Parameters
    ----------
    n_bits : int
        Number of bits to generate.
    order : int
        PRBS polynomial order in {7, 9, 11, 15, 23, 31}.
    seed : int
        Non-zero initial LFSR state.

    Returns
    -------
    bits : np.ndarray of uint8, shape (n_bits,)
        Binary sequence in {0, 1}.
    """
    taps_map = {
        7: (7, 6),
        9: (9, 5),
        11: (11, 9),
        15: (15, 14),
        23: (23, 18),
        31: (31, 28),
    }
    if order not in taps_map:
        raise ValueError(f"Unsupported PRBS order {order}. Choose from {list(taps_map)}.")
    if n_bits <= 0:
        raise ValueError("n_bits must be positive.")

    tap_a, tap_b = taps_map[order]
    mask = (1 << order) - 1
    state = seed & mask
    if state == 0:
        state = 1  # Avoid all-zero lock-up state

    bits = np.empty(n_bits, dtype=np.uint8)
    shift_a = tap_a - 1
    shift_b = tap_b - 1

    for i in range(n_bits):
        out_bit = (state >> shift_a) & 1
        fb_bit = out_bit ^ ((state >> shift_b) & 1)
        bits[i] = out_bit
        state = ((state << 1) & mask) | fb_bit

    return bits


def bits_to_nrz(bits: np.ndarray) -> np.ndarray:
    """Map {0, 1} bits to normalized NRZ levels {-1.0, +1.0}."""
    return 2.0 * np.asarray(bits, dtype=np.float64) - 1.0


def nrz_to_bits(symbols_or_samples: np.ndarray) -> np.ndarray:
    """Slice NRZ voltages around 0.0 back to {0, 1} bits."""
    return (np.asarray(symbols_or_samples) >= 0.0).astype(np.uint8)


def bits_to_pam4_gray(bits: np.ndarray) -> np.ndarray:
    """
    Map pairs of bits (MSB, LSB) into Gray-coded normalized PAM4 levels
    {-1.0, -1/3, +1/3, +1.0}.

    Mapping:
        00 -> -1.0
        01 -> -1/3
        11 -> +1/3
        10 -> +1.0
    """
    bits_arr = np.asarray(bits, dtype=np.uint8)
    if bits_arr.size % 2 != 0:
        raise ValueError("Bit length must be even for PAM4 (2 bits per symbol).")

    pairs = bits_arr.reshape(-1, 2)
    msb = pairs[:, 0]
    lsb = pairs[:, 1]

    # Binary index = 2*MSB + LSB -> {0:00, 1:01, 2:10, 3:11}
    # Lookup table maps {0->-1.0, 1->-1/3, 2->+1.0, 3->+1/3}
    lut = np.array([-1.0, -1.0 / 3.0, 1.0, 1.0 / 3.0], dtype=np.float64)
    idx = (msb << 1) | lsb
    return lut[idx]


def slice_symbols(samples: np.ndarray, modulation: str = "NRZ") -> np.ndarray:
    """Hard-decision slicer returning ideal constellation levels."""
    mod = modulation.upper()
    x = np.asarray(samples, dtype=np.float64)
    if mod == "NRZ":
        return np.where(x >= 0.0, 1.0, -1.0)
    if mod == "PAM4":
        idx = np.digitize(x, PAM4_THRESHOLDS)
        return PAM4_LEVELS[idx]
    raise ValueError(f"Unsupported modulation '{modulation}'. Use 'NRZ' or 'PAM4'.")


def pam4_gray_to_bits(samples: np.ndarray) -> np.ndarray:
    """
    Demap PAM4 voltages (or hard-sliced levels) back to Gray-coded bits (MSB, LSB).

    Level index from thresholds [-2/3, 0, +2/3]:
        0 (-1.0) -> 00
        1 (-1/3) -> 01
        2 (+1/3) -> 11
        3 (+1.0) -> 10
    """
    idx = np.digitize(np.asarray(samples, dtype=np.float64), PAM4_THRESHOLDS)
    msb_lut = np.array([0, 0, 1, 1], dtype=np.uint8)
    lsb_lut = np.array([0, 1, 1, 0], dtype=np.uint8)

    out = np.empty((idx.size, 2), dtype=np.uint8)
    out[:, 0] = msb_lut[idx]
    out[:, 1] = lsb_lut[idx]
    return out.reshape(-1)
