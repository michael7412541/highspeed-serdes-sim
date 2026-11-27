"""Unit tests for PRBS LFSR generators and NRZ / Gray-coded PAM4 mappers."""

import numpy as np
import pytest

from serdes_sim.prbs import (
    PAM4_LEVELS,
    bits_to_nrz,
    bits_to_pam4_gray,
    generate_prbs,
    nrz_to_bits,
    pam4_gray_to_bits,
    slice_symbols,
)


def test_prbs7_periodicity_and_balance():
    # PRBS-7 has maximal period 2^7 - 1 = 127, with 64 ones and 63 zeros
    seq = generate_prbs(254, order=7, seed=0x7F)
    first_period = seq[:127]
    second_period = seq[127:254]
    assert np.array_equal(first_period, second_period)
    assert int(np.sum(first_period)) == 64


def test_nrz_roundtrip():
    bits = generate_prbs(1000, order=15)
    sym = bits_to_nrz(bits)
    assert set(np.unique(sym)).issubset({-1.0, 1.0})
    recovered = nrz_to_bits(sym * 0.65)
    assert np.array_equal(bits, recovered)


def test_pam4_gray_property_and_roundtrip():
    # Verify adjacent PAM4 voltage levels differ by exactly 1 bit (Gray code property!)
    test_bits = np.array([0, 0, 0, 1, 1, 1, 1, 0], dtype=np.uint8)
    levels = bits_to_pam4_gray(test_bits)
    assert np.allclose(levels, PAM4_LEVELS)

    # Check Hamming distance between adjacent sorted constellation points is strictly 1
    demapped_pairs = pam4_gray_to_bits(PAM4_LEVELS).reshape(-1, 2)
    for i in range(3):
        hamming_dist = int(np.sum(demapped_pairs[i] != demapped_pairs[i + 1]))
        assert hamming_dist == 1

    # Random PRBS round-trip with small additive noise (< 1/3 margin)
    rng = np.random.default_rng(7)
    bits = generate_prbs(2000, order=15)
    tx_sym = bits_to_pam4_gray(bits)
    noisy_sym = tx_sym + rng.uniform(-0.25, 0.25, size=tx_sym.shape)
    sliced = slice_symbols(noisy_sym, modulation="PAM4")
    assert np.allclose(tx_sym, sliced)
    rx_bits = pam4_gray_to_bits(noisy_sym)
    assert np.array_equal(bits, rx_bits)
