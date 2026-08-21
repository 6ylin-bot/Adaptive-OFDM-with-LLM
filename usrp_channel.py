"""Real USRP TX/RX channel (Phase 2) -- 1:1 with the MATLAB App's SDR objects.

Mirrors ``comm.SDRuTransmitter`` / ``comm.SDRuReceiver`` used by
``RIS_USRP09_english_version_bitrate.mlapp``:

    Platform          X310
    MasterClockRate   200 MHz
    SampleRate        1 MHz   (Interpolation/Decimation factor 200)
    CenterFrequency   from the UI
    Gain              from the UI
    ChannelMapping    1

``transmit_receive(tx_frame)`` sends the whole frame on TX and returns one
received frame (``frame_len`` samples) from RX, matching the MATLAB loop::

    underrun = tx(tx_frame);
    [r_raw, len, overrun] = rx();

Underflow / overflow are accumulated in ``underrun_count`` / ``overrun_count``.

Requires the UHD runtime (``uhd.dll``) on the system and the two USRPs on the
configured static IPs.  ``import uhd`` happens lazily so the rest of the system
can still load (and explain the missing runtime) without the DLL.
"""
from __future__ import annotations

import numpy as np

__all__ = ["UsrpChannel"]


class UsrpChannel:
    """Drives two X310 USRPs (TX and RX) with the same interface as SimulatedChannel."""

    def __init__(self, tx_ip: str = "192.168.10.11", rx_ip: str = "192.168.10.4",
                 center_freq: float = 2.4e9, tx_gain: float = 10.0,
                 rx_gain: float = 10.0, sample_rate: float = 1e6,
                 master_clock_rate: float = 200e6, frame_len: int = 100000,
                 tx_chunk: int = 10000, timeout: float = 2.0):
        self.tx_ip = tx_ip
        self.rx_ip = rx_ip
        self.center_freq = float(center_freq)
        self.tx_gain = float(tx_gain)
        self.rx_gain = float(rx_gain)
        self.sample_rate = float(sample_rate)
        self.master_clock_rate = float(master_clock_rate)
        self.frame_len = int(frame_len)
        self.tx_chunk = int(tx_chunk)
        self.timeout = float(timeout)
        self.underrun_count = 0
        self.overrun_count = 0

        self._tx = None
        self._rx = None
        self._tx_streamer = None
        self._rx_streamer = None
        self._tx_meta = None
        self._rx_meta = None
        self._rx_cmd = None
        self.connect()

    # ------------------------------------------------------------------
    # device lifecycle
    # ------------------------------------------------------------------
    def connect(self) -> None:
        """Open both USRPs and configure clock / rate / freq / gain / streamers."""
        import uhd  # lazy: raises ImportError with a clear message if no runtime

        self._tx = uhd.usrp.MultiUSRP(f"addr={self.tx_ip}")
        self._tx.set_master_clock_rate(self.master_clock_rate)
        self._tx.set_tx_rate(self.sample_rate)
        self._tx.set_tx_freq(self.center_freq)
        self._tx.set_tx_gain(self.tx_gain)

        self._rx = uhd.usrp.MultiUSRP(f"addr={self.rx_ip}")
        self._rx.set_master_clock_rate(self.master_clock_rate)
        self._rx.set_rx_rate(self.sample_rate)
        self._rx.set_rx_freq(self.center_freq)
        self._rx.set_rx_gain(self.rx_gain)

        stream_args = uhd.usrp.StreamArgs("fc32", "sc16")
        stream_args.channels = [0]
        self._tx_streamer = self._tx.get_tx_stream(stream_args)
        self._rx_streamer = self._rx.get_rx_stream(stream_args)

        self._tx_meta = uhd.types.TXMetadata()
        self._rx_meta = uhd.types.RXMetadata()
        # one-shot RX of exactly one frame per transmit_receive call
        self._rx_cmd = uhd.types.StreamCMD(uhd.types.StreamMode.num_done)
        self._rx_cmd.num_samps = self.frame_len
        self._rx_cmd.stream_now = True

    def configure(self, tx_ip: str | None = None, rx_ip: str | None = None,
                  center_freq: float | None = None, tx_gain: float | None = None,
                  rx_gain: float | None = None) -> None:
        """Reconnect if device addresses / centre frequency changed, then apply.

        Mirrors the MATLAB App creating fresh SDR objects on each Start
        (release + re-create when IPs or frequency change).
        """
        need_reconnect = False
        if tx_ip is not None and tx_ip != self.tx_ip:
            self.tx_ip = tx_ip
            need_reconnect = True
        if rx_ip is not None and rx_ip != self.rx_ip:
            self.rx_ip = rx_ip
            need_reconnect = True
        if center_freq is not None and abs(float(center_freq) - self.center_freq) > 1.0:
            self.center_freq = float(center_freq)
            need_reconnect = True
        if tx_gain is not None:
            self.tx_gain = float(tx_gain)
        if rx_gain is not None:
            self.rx_gain = float(rx_gain)

        if need_reconnect:
            self.close()
            self.connect()
        elif center_freq is not None:
            self._tx.set_tx_freq(self.center_freq)
            self._rx.set_rx_freq(self.center_freq)
        self.set_gain(self.tx_gain, self.rx_gain)

    def set_gain(self, tx_gain: float | None = None, rx_gain: float | None = None) -> None:
        """Apply gains to the devices (called on every seamless reconfiguration)."""
        if tx_gain is not None:
            self.tx_gain = float(tx_gain)
            if self._tx is not None:
                self._tx.set_tx_gain(self.tx_gain)
        if rx_gain is not None:
            self.rx_gain = float(rx_gain)
            if self._rx is not None:
                self._rx.set_rx_gain(self.rx_gain)

    def close(self) -> None:
        """Drop device/streamer references (release hardware)."""
        self._rx_cmd = None
        self._rx_meta = None
        self._tx_meta = None
        self._rx_streamer = None
        self._tx_streamer = None
        self._rx = None
        self._tx = None

    # ------------------------------------------------------------------
    # frame exchange (matches MATLAB's tx()/rx() loop)
    # ------------------------------------------------------------------
    def transmit_receive(self, tx_frame: np.ndarray) -> np.ndarray:
        """Send one frame on TX and return one received frame (frame_len samples)."""
        if self._tx_streamer is None:
            raise RuntimeError("UsrpChannel is not connected")

        tx_frame = np.ascontiguousarray(tx_frame, dtype=np.complex64).reshape(-1)

        # ---- TX: send the whole frame (chunked; metadata tracks underflow) ----
        sent = 0
        while sent < tx_frame.size:
            n = self._tx_streamer.send(
                tx_frame[sent: sent + self.tx_chunk], self._tx_meta, self.timeout)
            if n is None or n <= 0:
                break
            sent += int(n)
        if (self._tx_meta.error_code
                == self._tx_meta.ERROR_CODE_UNDERFLOW):
            self.underrun_count += 1

        # ---- RX: fetch exactly one frame (blocking; metadata tracks overflow) ----
        buf = np.zeros(self.frame_len, dtype=np.complex64)
        self._rx_streamer.issue_stream_cmd(self._rx_cmd)
        got = 0
        while got < self.frame_len:
            n = self._rx_streamer.recv(buf[got:], self._rx_meta, self.timeout)
            if n is None or n <= 0:
                break
            got += int(n)
            if (self._rx_meta.error_code
                    == self._rx_meta.ERROR_CODE_OVERFLOW):
                self.overrun_count += 1
        return buf.astype(np.complex128)
