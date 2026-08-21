"""TCP/JSON API server -- a 1:1 port of the MATLAB App's ``apiCommandHandler``.

Protocol (identical to the MATLAB side):
  * listens on ``0.0.0.0:40000`` (configurable);
  * newline-delimited JSON messages; one connection may carry one or more
    commands; each command gets exactly one JSON response line;
  * actions: ``get_status``, ``start_monitor``, ``stop_monitor``,
    ``update_modulation`` (valid 2/4/16/64), ``update_ofdm_params``
    (fft_len / tx_gain / rx_gain);
  * non-finite metrics are serialised as ``null`` (MATLAB jsonencode of NaN),
    which the existing ``ofdm_llm_controller_adaptive_v5.py`` handles via its
    ``normalize_number`` helper.

MATLAB semantics preserved:
  * ``update_ofdm_params`` / ``update_modulation`` update the "UI values"
    immediately, but the actual system reconfiguration is deferred to the next
    *locked* frame (the ``api_params_change_flag`` / ``api_mod_change_flag``
    behaviour).
  * ``get_status`` reports fft_len/tx_gain/rx_gain from the UI values, and
    ``mod`` from the actual current modulation (4 when not running).
  * ``start_monitor`` always (re)builds the frame at 4-QAM (MATLAB hardcodes
    ``app.OFDM.ModOrder = 4`` in the outer loop) and consumes any pending
    modulation change on the first locked frame.
"""
from __future__ import annotations

import json
import math
import socket
import threading
import time

import numpy as np

from ofdm.system import OfdmSystem

__all__ = ["OfdmApiServer", "round_matlab", "clean_for_json"]

VALID_MOD_ORDERS = (2, 4, 16, 64)


def round_matlab(x, ndigits: int):
    """MATLAB ``round(x, n)``: half away from zero, NaN stays NaN."""
    if x is None or isinstance(x, bool):
        return x
    try:
        f = float(x)
    except (TypeError, ValueError):
        return x
    if not math.isfinite(f):
        return x
    factor = 10.0 ** ndigits
    return math.copysign(math.floor(abs(f) * factor + 0.5) / factor, f)


def clean_for_json(obj):
    """Recursively convert non-finite floats to None (MATLAB jsonencode -> null)."""
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {k: clean_for_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [clean_for_json(v) for v in obj]
    return obj


class MonitorThread(threading.Thread):
    """Runs the TX -> channel -> RX -> metrics loop (MATLAB inner loop)."""

    def __init__(self, server: "OfdmApiServer"):
        super().__init__(daemon=True, name="ofdm-monitor")
        self.server = server
        self._stop_event = threading.Event()

    def stop(self) -> None:
        self._stop_event.set()

    def run(self) -> None:
        system = self.server.system
        channel = self.server.channel
        if hasattr(channel, "ref_power"):  # test SimulatedChannel only
            channel.ref_power = _payload_power(system)
        ui_count = 0
        while not self._stop_event.is_set() and system.is_running:
            r_valid = channel.transmit_receive(system.refs["tx_frame"])
            res = system.process_frame(r_valid)
            ui_count += 1
            # reconfiguration flags are consumed only on a locked frame
            if res["lock"]:
                self.server.apply_pending()
            if ui_count % 3 == 0:
                self.server.ui_callback(res)
        system.is_running = False


def _payload_power(system: OfdmSystem) -> float:
    refs = system.refs
    return float(
        np.mean(np.abs(refs["pay_wave"].reshape(-1, order="F") * refs["norm_scale"]) ** 2)
    )


class OfdmApiServer:
    """TCP server + command handler + monitor lifecycle."""

    def __init__(self, system: OfdmSystem | None = None, host: str = "0.0.0.0",
                 port: int = 40000, channel=None,
                 ui_callback=None):
        if channel is None:
            raise ValueError("channel is required: pass UsrpChannel (hardware) "
                             "or the test SimulatedChannel")
        self.system = system or OfdmSystem()
        self.host = host
        self.port = port
        self.channel = channel
        self.ui_callback = ui_callback or (lambda res: None)

        # "UI values" (MATLAB dropdown/edit fields)
        self.ui_fft_len = int(self.system.cfg.fft_len)
        self.ui_tx_gain = float(self.system.tx_gain)
        self.ui_rx_gain = float(self.system.rx_gain)

        # pending reconfiguration flags (consumed on next locked frame)
        self.pending_mod: int | None = None
        self.pending_params: dict | None = None

        self._lock = threading.Lock()
        self._server_sock: socket.socket | None = None
        self._listener: threading.Thread | None = None
        self._monitor: MonitorThread | None = None
        self._running = False

    # ------------------------------------------------------------------
    # lifecycle
    # ------------------------------------------------------------------
    def start(self) -> None:
        """Start the TCP listener (does NOT start monitoring)."""
        if self._running:
            return
        self._running = True
        self._server_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._server_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._server_sock.bind((self.host, self.port))
        self._server_sock.listen(8)
        self._server_sock.settimeout(0.5)
        self.port = self._server_sock.getsockname()[1]
        self._listener = threading.Thread(target=self._serve_loop, daemon=True,
                                          name="ofdm-api")
        self._listener.start()

    def stop(self) -> None:
        """Stop monitoring and the TCP listener."""
        self._stop_monitor()
        self._running = False
        if self._server_sock is not None:
            try:
                self._server_sock.close()
            except OSError:
                pass
            self._server_sock = None

    @property
    def is_listening(self) -> bool:
        return self._running and self._listener is not None and self._listener.is_alive()

    # ------------------------------------------------------------------
    # TCP serving
    # ------------------------------------------------------------------
    def _serve_loop(self) -> None:
        assert self._server_sock is not None
        while self._running:
            try:
                conn, _addr = self._server_sock.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            threading.Thread(target=self._handle_conn, args=(conn,),
                             daemon=True, name="ofdm-api-conn").start()

    def _handle_conn(self, conn: socket.socket) -> None:
        with conn:
            conn.settimeout(10.0)
            buf = b""
            try:
                while True:
                    chunk = conn.recv(4096)
                    if not chunk:
                        break
                    buf += chunk
                    while b"\n" in buf:
                        line, buf = buf.split(b"\n", 1)
                        line = line.strip()
                        if not line:
                            continue
                        try:
                            req = json.loads(line.decode("utf-8", errors="ignore"))
                        except Exception:
                            req = {}
                        if not isinstance(req, dict):
                            req = {}
                        resp = self.handle_command(req)
                        payload = json.dumps(clean_for_json(resp),
                                             ensure_ascii=False) + "\n"
                        conn.sendall(payload.encode("utf-8"))
            except (socket.timeout, ConnectionError, OSError):
                pass

    # ------------------------------------------------------------------
    # command handler (1:1 with MATLAB apiCommandHandler)
    # ------------------------------------------------------------------
    def handle_command(self, data: dict) -> dict:
        try:
            action = data.get("action")
            if action == "update_ofdm_params":
                return self._cmd_update_ofdm_params(data)
            if action == "update_modulation":
                return self._cmd_update_modulation(data)
            if action == "get_status":
                return self.get_status()
            if action == "start_monitor":
                if not self.system.is_running:
                    self._start_monitor()
                    return {"status": "success", "message": "Monitoring started"}
                return {"status": "warning", "message": "Already running"}
            if action == "stop_monitor":
                if self.system.is_running:
                    self._stop_monitor()
                    return {"status": "success", "message": "Monitoring stopped"}
                return {"status": "warning", "message": "Already stopped"}
            return {"status": "warning", "message": "Unknown action"}
        except Exception as exc:  # noqa: BLE001  (MATLAB catch ME -> error response)
            return {"status": "error", "message": str(exc)}

    def _cmd_update_ofdm_params(self, data: dict) -> dict:
        if "fft_len" in data:
            self.ui_fft_len = int(data["fft_len"])
        if "tx_gain" in data:
            self.ui_tx_gain = float(data["tx_gain"])
        if "rx_gain" in data:
            self.ui_rx_gain = float(data["rx_gain"])
        if self.system.is_running:
            self.pending_params = {
                "fft_len": self.ui_fft_len,
                "tx_gain": self.ui_tx_gain,
                "rx_gain": self.ui_rx_gain,
            }
        else:
            # not running: values are stored and used by the next start()
            self.system.tx_gain = self.ui_tx_gain
            self.system.rx_gain = self.ui_rx_gain
            if self.ui_fft_len != self.system.cfg.fft_len:
                self.system.cfg.fft_len = self.ui_fft_len
                self.system.cfg.__post_init__()
        return {"status": "success", "message": "Parameters updating seamlessly..."}

    def _cmd_update_modulation(self, data: dict) -> dict:
        if "mod" not in data:
            return {"status": "error", "message": "Missing 'mod' field"}
        mod = int(data["mod"])
        if mod in VALID_MOD_ORDERS:
            # MATLAB sets target_mod + flag; the actual switch happens on the
            # next locked frame (or at the next start if not running).
            self.pending_mod = mod
            if not self.system.is_running:
                self.system.cfg.mod_order = mod
                self.system.cfg.nb = int(round(np.log2(mod)))
            return {"status": "success",
                    "message": f"Modulation switching to {mod}-QAM"}
        return {"status": "error",
                "message": "Invalid ModOrder. Use 2, 4, 16, or 64."}

    def get_status(self) -> dict:
        rx = self.system.receiver
        # MATLAB: mod reverts to the default 4 when not running, but the
        # payload rate / goodput persist from the last monitoring session
        # (they are read straight from SYS.current_* regardless of isRunning).
        if self.system.is_running and rx is not None:
            current_mod = self.system.cfg.mod_order
        else:
            current_mod = 4  # MATLAB: default 4 when not running
        payload_rate = rx.payload_rate_mbps if rx is not None else math.nan
        goodput = rx.current_goodput_mbps if rx is not None else math.nan
        return {
            "status": "success",
            "is_running": self.system.is_running,
            "fft_len": self.ui_fft_len,
            "tx_gain": self.ui_tx_gain,
            "rx_gain": self.ui_rx_gain,
            "mod": current_mod,
            "snr": round_matlab(rx.current_snr if rx is not None else math.nan, 2),
            "evm": round_matlab(rx.current_evm if rx is not None else math.nan, 2),
            "ber": round_matlab(rx.current_ber if rx is not None else math.nan, 6),
            "payload_rate_mbps": round_matlab(payload_rate, 3),
            "estimated_goodput_mbps": round_matlab(goodput, 3),
        }

    # ------------------------------------------------------------------
    # monitor lifecycle (public wrappers used by the GUI)
    # ------------------------------------------------------------------
    def start_monitoring(self) -> None:
        """Start the TX->channel->RX monitoring loop (public wrapper)."""
        self._start_monitor()

    def stop_monitoring(self) -> None:
        """Stop the monitoring loop (public wrapper)."""
        self._stop_monitor()

    def _start_monitor(self) -> None:
        with self._lock:
            # mirror MATLAB outer loop: read UI values, force 4-QAM, rng(123)
            self.system.tx_gain = self.ui_tx_gain
            self.system.rx_gain = self.ui_rx_gain
            if self.ui_fft_len != self.system.cfg.fft_len:
                self.system.cfg.fft_len = self.ui_fft_len
                self.system.cfg.__post_init__()
            self.system.cfg.mod_order = 4
            self.system.cfg.nb = 2
            self.system.start()
            self.system.is_running = True
            # hardware channel: apply UI values (reconnect if IP/freq changed),
            # mirroring MATLAB creating fresh SDR objects on each Start.
            if hasattr(self.channel, "configure"):
                self.channel.configure(
                    tx_ip=self.system.tx_ip,
                    rx_ip=self.system.rx_ip,
                    center_freq=self.system.center_freq,
                    tx_gain=self.ui_tx_gain,
                    rx_gain=self.ui_rx_gain,
                )
            self._monitor = MonitorThread(self)
            self._monitor.start()

    def _stop_monitor(self) -> None:
        monitor = None
        with self._lock:
            monitor = self._monitor
            self._monitor = None
            if monitor is not None:
                monitor.stop()
            self.system.stop()
        # join without holding the lock: the monitor may be blocked inside
        # apply_pending() waiting for the same lock.
        if monitor is not None:
            monitor.join(timeout=5.0)

    def apply_pending(self) -> None:
        """Consume pending reconfiguration flags (called on a locked frame)."""
        with self._lock:
            if self.pending_mod is not None:
                self.system.switch_modulation(self.pending_mod)
                self.pending_mod = None
            if self.pending_params is not None:
                params = self.pending_params
                self.system.update_ofdm_params(
                    fft_len=params.get("fft_len"),
                    tx_gain=params.get("tx_gain"),
                    rx_gain=params.get("rx_gain"),
                )
                if hasattr(self.channel, "ref_power"):  # test SimulatedChannel only
                    self.channel.ref_power = _payload_power(self.system)
                if hasattr(self.channel, "set_gain"):
                    self.channel.set_gain(tx_gain=params.get("tx_gain"),
                                          rx_gain=params.get("rx_gain"))
                self.pending_params = None
