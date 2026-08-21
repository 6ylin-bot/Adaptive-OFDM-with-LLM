"""Test-only simulated channel.

The production path uses the real ``api.usrp_channel.UsrpChannel`` (hardware).
This AWGN simulator exists ONLY for automated tests / development without a
USRP -- it is never used by ``main.py`` / ``run_gui.py`` and there is no
simulation fallback in the running system.
"""
from __future__ import annotations

import numpy as np


class SimulatedChannel:
    """Applies delay, CFO and AWGN to the transmitted frame (test-only)."""

    def __init__(self, snr_db: float = 26.0, cfo_hz: float = 0.0,
                 delay: int = 997, seed: int = 0, sample_rate: float = 1e6,
                 ref_power: float = 1.0):
        self.snr_db = float(snr_db)
        self.cfo_hz = float(cfo_hz)
        self.delay = int(delay)
        self.seed = int(seed)
        self.sample_rate = float(sample_rate)
        self.ref_power = float(ref_power)
        self.rng = np.random.default_rng(self.seed)

    def transmit_receive(self, tx_frame: np.ndarray) -> np.ndarray:
        tx_frame = np.asarray(tx_frame, dtype=np.complex128).reshape(-1)
        rx = np.concatenate([np.zeros(self.delay, dtype=np.complex128), tx_frame])
        if self.cfo_hz != 0.0:
            n = np.arange(rx.size)
            rx = rx * np.exp(1j * 2.0 * np.pi * self.cfo_hz * n / self.sample_rate)
        noise_pow = self.ref_power / 10.0 ** (self.snr_db / 10.0)
        noise = (self.rng.standard_normal(rx.size)
                 + 1j * self.rng.standard_normal(rx.size)) * np.sqrt(noise_pow / 2.0)
        return rx + noise
