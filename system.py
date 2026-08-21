"""High-level OFDM system: TX frame + RX processing + seamless reconfiguration.

Mirrors the MATLAB App's outer monitoring loop:
  * ``start()`` resets the PRNG (rng(123)), builds the full frame and the
    receiver state;
  * ``process_frame(r_valid)`` runs one receive frame through the pipeline;
  * ``switch_modulation(mod)`` regenerates only the payload symbols and the
    TX frame (preamble/training kept) and clears the EVM statistics;
  * ``update_ofdm_params(fft_len, tx_gain, rx_gain)`` updates hardware gains
    (stored here; applied to the SDR layer later) and, when the FFT length
    changes, rebuilds the preamble / modulators / frame / subcarrier layout.

The TCP/JSON API stage will talk to this class, keeping the exact behaviour
of the MATLAB App.
"""

from __future__ import annotations

import numpy as np

from .ofdm_core import OFDMConfig, OfdmFrameBuilder, ofdm_modulate
from .rx import OfdmReceiver

__all__ = ["OfdmSystem"]


class OfdmSystem:
    """One TX/RX system instance (the Python equivalent of the MATLAB App)."""

    def __init__(self, cfg: OFDMConfig | None = None):
        self.cfg = cfg or OFDMConfig()
        self.builder = OfdmFrameBuilder(self.cfg)
        self.refs: dict = {}
        self.receiver: OfdmReceiver | None = None
        self.tx_gain: float = 10.0
        self.rx_gain: float = 10.0
        self.center_freq: float = 2.4e9
        self.tx_ip: str = "192.168.10.11"
        self.rx_ip: str = "192.168.10.4"
        self.is_running: bool = False

    # ------------------------------------------------------------------
    # frame / receiver lifecycle
    # ------------------------------------------------------------------
    def start(self) -> None:
        """Reset PRNG and build a fresh frame + receiver (like pressing START)."""
        self.builder.rng = np.random.default_rng(self.cfg.seed)  # rng(123)
        self.refs = self.builder.build()
        self.receiver = OfdmReceiver(
            self.cfg, self.refs, self.payload_rate_mbps()
        )
        self.is_running = True

    def stop(self) -> None:
        self.is_running = False

    def payload_rate_mbps(self) -> float:
        """Nominal payload rate: N_DSC * NumPaySym * Nb * Fs / pktLen / 1e6."""
        cfg = self.cfg
        bits = cfg.n_data_subc * cfg.num_pay_sym * cfg.nb
        return bits * cfg.sample_rate / self.refs["pkt_len"] / 1e6

    def process_frame(self, r_valid: np.ndarray) -> dict:
        if self.receiver is None:
            raise RuntimeError("call start() before process_frame()")
        return self.receiver.process_frame(r_valid)

    # ------------------------------------------------------------------
    # seamless reconfiguration (mirrors the MATLAB API handlers)
    # ------------------------------------------------------------------
    def switch_modulation(self, mod_order: int) -> None:
        """Seamless modulation switch: regenerate payload only, keep the
        preamble and training symbol, clear EVM statistics."""
        if mod_order == self.cfg.mod_order:
            return
        self.cfg.mod_order = mod_order
        self.cfg.nb = int(round(np.log2(mod_order)))

        pay_int, pay_grid = self.builder.make_payload(mod_order)
        self.refs["pay_int_ref"] = pay_int.reshape(-1)
        self.refs["pay_grid"] = pay_grid
        pay_wave = ofdm_modulate(pay_grid, self.cfg)
        self.refs["pay_wave"] = pay_wave

        packet = np.concatenate(
            [self.refs["preamble"], self.refs["tr_wave"].reshape(-1, order="F"),
             pay_wave.reshape(-1, order="F"),
             np.zeros(self.cfg.gap_len, dtype=np.complex128)]
        )
        packet = packet / (np.max(np.abs(packet)) + 1e-12) * self.cfg.peak_packet
        self.refs["packet"] = packet
        self.refs["pkt_len"] = packet.size
        reps = int(np.ceil(self.cfg.frame_len / packet.size))
        self.refs["tx_frame"] = np.tile(packet, reps)[: self.cfg.frame_len]

        if self.receiver is not None:
            self.receiver.payload_rate_mbps = self.payload_rate_mbps()
            self.receiver.current_goodput_mbps = np.nan
            self.receiver.reset_evm_stats()

    def update_ofdm_params(self, fft_len: int | None = None,
                           tx_gain: float | None = None,
                           rx_gain: float | None = None) -> bool:
        """Seamless parameter update. Returns True if the FFT length changed
        (and thus the whole frame was rebuilt)."""
        fft_changed = False
        if tx_gain is not None:
            self.tx_gain = float(tx_gain)
        if rx_gain is not None:
            self.rx_gain = float(rx_gain)
        if fft_len is not None and fft_len != self.cfg.fft_len:
            self.cfg.fft_len = int(fft_len)
            self.cfg.__post_init__()  # recompute derived fields
            # regenerate everything (preamble, modulators, grids, frame)
            self.refs = self.builder.build()
            if self.receiver is not None:
                self.receiver.cfg = self.cfg
                self.receiver.refs = self.refs
                self.receiver.payload_rate_mbps = self.payload_rate_mbps()
                self.receiver.current_goodput_mbps = np.nan
                self.receiver.reset_evm_stats()
            fft_changed = True
        return fft_changed
