"""Regression tests for the MATLAB-compatible QAM mapper."""
import numpy as np

from ofdm.qam import qammod, qamdemod, de2bi

SQRT2 = np.sqrt(2.0)
SQRT10 = np.sqrt(10.0)


def test_qam4_known_vector():
    # MATLAB R2025b: qammod(0:3, 4, 'UnitAveragePower', true)
    y = qammod(np.arange(4), 4)
    expected = np.array(
        [(-1 + 1j), (-1 - 1j), (1 + 1j), (1 - 1j)], dtype=complex
    ) / SQRT2
    np.testing.assert_allclose(y, expected, atol=1e-12)


def test_qam16_known_vector():
    # MATLAB R2025b: qammod(0:15, 16, 'UnitAveragePower', true).
    y = qammod(np.arange(16), 16)
    grid = np.array(
        [
            -3 + 3j, -3 + 1j, -3 - 3j, -3 - 1j,
            -1 + 3j, -1 + 1j, -1 - 3j, -1 - 1j,
            +3 + 3j, +3 + 1j, +3 - 3j, +3 - 1j,
            +1 + 3j, +1 + 1j, +1 - 3j, +1 - 1j,
        ],
        dtype=complex,
    ) / SQRT10
    np.testing.assert_allclose(y, grid, atol=1e-12)


def test_qam2_known_vector():
    # MATLAB: qammod(0:1, 2, 'UnitAveragePower', true) -> [-1, +1]
    y = qammod(np.arange(2), 2)
    np.testing.assert_allclose(y, [-1.0, 1.0], atol=1e-12)


def test_unit_average_power():
    for m in (2, 4, 16, 64):
        y = qammod(np.arange(m), m)
        avg_power = np.mean(np.abs(y) ** 2)
        assert abs(avg_power - 1.0) < 1e-12, f"M={m} avg power {avg_power}"


def test_qam_roundtrip_all_orders():
    for m in (2, 4, 16, 64):
        x = np.arange(m)
        y = qammod(x, m)
        x_hat = qamdemod(y, m)
        np.testing.assert_array_equal(x_hat, x)


def test_qam_roundtrip_noisy():
    rng = np.random.default_rng(7)
    for m in (4, 16, 64):
        x = rng.integers(0, m, size=2000)
        y = qammod(x, m)
        noise = (rng.standard_normal(x.size) + 1j * rng.standard_normal(x.size))
        y_noisy = y + noise * 0.05
        x_hat = qamdemod(y_noisy, m)
        # 0.05 noise on unit-power constellation: error rate tiny
        assert np.mean(x_hat != x) < 0.01


def test_qam64_axis_gray_order():
    """64-QAM: with the first half of bits fixed to 0 (v1 = 0 -> I = -7), the
    Q coordinates for v2 = 0..7 must follow the per-axis Gray order.

    gray(v) = v ^ (v>>1): 0,1,3,2,6,7,5,4
    coord  = 2*gray - 7  =>  -7,-5,-1,-3,+5,+7,+3,+1
    """
    y = qammod(np.arange(8), 64, unit_average_power=False)
    # v1 = 0 -> I = c(0) = -7; Q = -c(v2) for v2 = 0..7
    expected_q = np.array([7, 5, 1, 3, -7, -5, -1, -3], dtype=float)
    np.testing.assert_allclose(y.imag, expected_q, atol=1e-12)
    np.testing.assert_allclose(y.real, -7.0, atol=1e-12)
