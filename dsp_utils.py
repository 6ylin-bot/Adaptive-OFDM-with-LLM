"""Small DSP helpers mirroring MATLAB built-ins used by the original App.

  * lfilter       : FIR filter y[n] = sum_k b[k] x[n-k]  (MATLAB filter(b,1,x))
  * hann_periodic : MATLAB hann(N, 'periodic')
  * polyfit1      : degree-1 polynomial fit [slope, intercept] (MATLAB polyfit)
"""

from __future__ import annotations

import numpy as np

__all__ = ["lfilter", "hann_periodic", "polyfit1"]


def lfilter(b, x) -> np.ndarray:
    """FIR filter with unity denominator (MATLAB ``filter(b, 1, x)``).

    Output has the same length as ``x``; the input is zero-padded before
    index 0 (zero initial conditions).
    """
    b = np.asarray(b, dtype=np.complex128).reshape(-1)
    x = np.asarray(x, dtype=np.complex128).reshape(-1)
    full = np.convolve(b, x)  # 'full' mode
    return full[: x.size]


def hann_periodic(n: int) -> np.ndarray:
    """MATLAB ``hann(n, 'periodic')`` window."""
    return 0.5 * (1.0 - np.cos(2.0 * np.pi * np.arange(n) / n))


def polyfit1(x, y):
    """Degree-1 least-squares fit returning ``[slope, intercept]``.

    Equivalent to MATLAB ``polyfit(x, y, 1)`` (coefficients in descending
    power order).
    """
    x = np.asarray(x, dtype=np.float64).reshape(-1)
    y = np.asarray(y, dtype=np.float64).reshape(-1)
    a = np.vstack([x, np.ones_like(x)]).T
    coef, *_ = np.linalg.lstsq(a, y, rcond=None)
    return coef
