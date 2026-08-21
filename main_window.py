"""Main window -- a PySide6 port of the MATLAB App's UI and behaviour.

Layout mirrors RIS_USRP09_english_version_bitrate.mlapp:
  * left panel: TX/RX IP, carrier frequency, TX/RX gain, FFT length, START/STOP,
    Set Baseline, metrics text area;
  * 2x3 plot grid: Spectrum | EVM / Receive Power | Constellation / CIR | CFR.

The window owns the OfdmSystem + a channel (UsrpChannel) + OfdmApiServer (TCP :40000,
so the existing LLM controller can drive the same loop, exactly like MATLAB).
Frame results arrive on a background thread; a QTimer marshals them to the GUI
thread for painting.
"""
from __future__ import annotations

import queue
import sys
import threading
from pathlib import Path

import numpy as np
from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QComboBox, QDoubleSpinBox, QGridLayout, QGroupBox, QHBoxLayout, QLabel,
    QLineEdit, QMainWindow, QPushButton, QSpinBox, QTextEdit, QVBoxLayout,
    QWidget,
)

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from api.server import OfdmApiServer  # noqa: E402
from gui.plots import PlotWidget  # noqa: E402
from ofdm.system import OfdmSystem  # noqa: E402

HISTORY_LEN = 200
NFFT_SPEC = 4096
UI_TICK_MS = 50


class MainWindow(QMainWindow):
    def __init__(self, system: OfdmSystem | None = None, channel=None,
                 api_host: str = "0.0.0.0", api_port: int = 40000,
                 start_api: bool = True):
        super().__init__()
        if channel is None:
            raise ValueError("channel is required (UsrpChannel for hardware, "
                             "SimulatedChannel for tests)")
        self.system = system or OfdmSystem()
        self.channel = channel
        self.frame_queue: queue.Queue = queue.Queue()
        self.baseline_db = float("nan")

        self.setWindowTitle("Adaptive OFDM - Python (Phase 4)")
        self.resize(996, 794)

        self._build_ui()
        self._wire_ui()

        self.api = OfdmApiServer(self.system, host=api_host, port=api_port,
                                 channel=self.channel, ui_callback=self._on_frame)
        if start_api:
            try:
                self.api.start()
                self._append_metrics(f"[API] TCP server listening on port {self.api.port}")
            except OSError as exc:
                self._append_metrics(f"[API ERROR] {exc}")

        self._timer = QTimer(self)
        self._timer.timeout.connect(self._poll_frames)
        self._timer.start(UI_TICK_MS)

    # ------------------------------------------------------------------
    # UI construction
    # ------------------------------------------------------------------
    def _build_ui(self) -> None:
        central = QWidget()
        self.setCentralWidget(central)
        root = QHBoxLayout(central)
        root.setContentsMargins(8, 8, 8, 8)
        root.setSpacing(8)

        # ---- left panel -------------------------------------------------
        left = QWidget()
        left.setFixedWidth(300)
        lv = QVBoxLayout(left)
        lv.setSpacing(8)

        ipbox = QGroupBox("Devices")
        f = QGridLayout(ipbox)
        f.addWidget(QLabel("TX IP"), 0, 0)
        self.tx_ip = QLineEdit("192.168.10.11")
        self.tx_ip.setAlignment(Qt.AlignCenter)
        f.addWidget(self.tx_ip, 0, 1)
        f.addWidget(QLabel("RX IP"), 1, 0)
        self.rx_ip = QLineEdit("192.168.10.4")
        self.rx_ip.setAlignment(Qt.AlignCenter)
        f.addWidget(self.rx_ip, 1, 1)
        f.addWidget(QLabel("TX device"), 2, 0)
        f.addWidget(QLabel("NI USRP-2943R"), 2, 1)
        f.addWidget(QLabel("RX device"), 3, 0)
        f.addWidget(QLabel("NI USRP-2943R"), 3, 1)
        lv.addWidget(ipbox)

        pbox = QGroupBox("RF parameters")
        f = QGridLayout(pbox)
        f.addWidget(QLabel("CarrierFreq (Hz)"), 0, 0)
        self.freq = QDoubleSpinBox()
        self.freq.setRange(1e6, 1e10)
        self.freq.setDecimals(0)
        self.freq.setValue(2.4e9)
        f.addWidget(self.freq, 0, 1)
        f.addWidget(QLabel("TxGain (dB)"), 1, 0)
        self.tx_gain = QSpinBox()
        self.tx_gain.setRange(0, 30)
        self.tx_gain.setValue(10)
        f.addWidget(self.tx_gain, 1, 1)
        f.addWidget(QLabel("RxGain (dB)"), 2, 0)
        self.rx_gain = QSpinBox()
        self.rx_gain.setRange(0, 30)
        self.rx_gain.setValue(10)
        f.addWidget(self.rx_gain, 2, 1)
        f.addWidget(QLabel("FFTLength"), 3, 0)
        self.fft_combo = QComboBox()
        self.fft_combo.addItems(["64", "128", "256", "512", "1024"])
        self.fft_combo.setCurrentText("64")
        f.addWidget(self.fft_combo, 3, 1)
        lv.addWidget(pbox)

        self.start_btn = QPushButton("开始监测")
        self.start_btn.setMinimumHeight(34)
        lv.addWidget(self.start_btn)

        self.baseline_btn = QPushButton("Set Baseline")
        self.baseline_btn.setMinimumHeight(30)
        lv.addWidget(self.baseline_btn)

        self.metrics = QTextEdit()
        self.metrics.setReadOnly(True)
        self.metrics.setLineWrapMode(QTextEdit.NoWrap)
        self.metrics.setStyleSheet("font-family: Consolas; font-size: 12px;")
        lv.addWidget(self.metrics, 1)

        root.addWidget(left)

        # ---- plots ------------------------------------------------------
        grid = QGridLayout()
        grid.setSpacing(6)
        self.plot_spec = PlotWidget("Spectrum", "Frequency", "dB")
        self.plot_evm = PlotWidget("EVM (smoothly)", "Time History", "EVM %")
        self.plot_pwr = PlotWidget("Receive Power", "Time History", "Power dB")
        self.plot_con = PlotWidget("Constellation", "I", "Q")
        self.plot_cir = PlotWidget("CIR", "Delay", "Magnitude")
        self.plot_cfr = PlotWidget("CFR", "Subcarrier index", "Magnitude dB")
        for pw in (self.plot_spec, self.plot_evm, self.plot_pwr,
                   self.plot_con, self.plot_cir, self.plot_cfr):
            pw.setMinimumWidth(300)
            pw.setMinimumHeight(170)
        grid.addWidget(self.plot_spec, 0, 0)
        grid.addWidget(self.plot_evm, 0, 1)
        grid.addWidget(self.plot_pwr, 1, 0)
        grid.addWidget(self.plot_con, 1, 1)
        grid.addWidget(self.plot_cir, 2, 0)
        grid.addWidget(self.plot_cfr, 2, 1)
        grid.setRowStretch(0, 1)
        grid.setRowStretch(1, 1)
        grid.setRowStretch(2, 1)
        root.addLayout(grid, 1)

        # axis defaults (mirror the App)
        self.plot_pwr.set_xlim(1, HISTORY_LEN)
        self.plot_evm.set_xlim(1, HISTORY_LEN)
        self.plot_evm.set_ylim(0, 100)
        self.plot_spec.set_ylim(-140, 10)
        self.plot_cfr.set_ylim(-20, 20)
        self.plot_con.set_xlim(-2, 2)
        self.plot_con.set_ylim(-2, 2)
        self.plot_cir.set_ylim(0, 2)

    def _wire_ui(self) -> None:
        self.start_btn.clicked.connect(self._toggle_start)
        self.baseline_btn.clicked.connect(self._set_baseline)

    # ------------------------------------------------------------------
    # actions (mirror the MATLAB callbacks)
    # ------------------------------------------------------------------
    def _toggle_start(self) -> None:
        if self.system.is_running:
            self.api.stop_monitoring()
            self.start_btn.setText("开始监测")
            self.start_btn.setStyleSheet("")
            self._append_metrics("监测已停止，底层硬件已释放。")
        else:
            # sync UI values into the API server (like MATLAB's UI fields)
            self.api.ui_tx_gain = float(self.tx_gain.value())
            self.api.ui_rx_gain = float(self.rx_gain.value())
            self.api.ui_fft_len = int(self.fft_combo.currentText())
            self.system.tx_ip = self.tx_ip.text().strip()
            self.system.rx_ip = self.rx_ip.text().strip()
            self.system.center_freq = float(self.freq.value())
            self.api.start_monitoring()
            self.start_btn.setText("STOP")
            self.start_btn.setStyleSheet("background-color: #e66666; color: white;")
            self._append_metrics("正在接收数据，请稍候...")

    def _set_baseline(self) -> None:
        buf = self.system.receiver.pwr_buf if self.system.receiver else np.full(HISTORY_LEN, np.nan)
        valid = buf[~np.isnan(buf)]
        if valid.size:
            self.baseline_db = float(np.mean(valid[max(0, len(valid) - 10):]))
            self.plot_pwr.set_hline(self.baseline_db)

    # ------------------------------------------------------------------
    # frame consumption (monitor thread -> GUI thread)
    # ------------------------------------------------------------------
    def _on_frame(self, res: dict) -> None:
        # called from the monitor thread; just enqueue
        self.frame_queue.put(res)

    def _poll_frames(self) -> None:
        try:
            while True:
                res = self.frame_queue.get_nowait()
                self._render_frame(res)
        except queue.Empty:
            pass
        self._sync_ui_from_api()

    def _sync_ui_from_api(self) -> None:
        """Reflect API/LLM-driven changes back into the widgets (like MATLAB)."""
        if self.fft_combo.currentText() != str(self.api.ui_fft_len):
            self.fft_combo.setCurrentText(str(self.api.ui_fft_len))
        if self.tx_gain.value() != int(self.api.ui_tx_gain):
            self.tx_gain.setValue(int(self.api.ui_tx_gain))
        if self.rx_gain.value() != int(self.api.ui_rx_gain):
            self.rx_gain.setValue(int(self.api.ui_rx_gain))
        # start/stop button state driven externally (e.g. LLM controller)
        running = bool(self.system.is_running)
        if running and self.start_btn.text() != "STOP":
            self.start_btn.setText("STOP")
            self.start_btn.setStyleSheet("background-color: #e66666; color: white;")
        elif not running and self.start_btn.text() == "STOP":
            self.start_btn.setText("开始监测")
            self.start_btn.setStyleSheet("")

    def _render_frame(self, res: dict) -> None:
        rx = self.system.receiver
        if rx is None:
            return
        self.plot_pwr.set_data(np.arange(1, HISTORY_LEN + 1), rx.pwr_buf)
        self.plot_pwr.set_hline(self.baseline_db if np.isfinite(self.baseline_db) else None)
        self.plot_evm.set_data(np.arange(1, HISTORY_LEN + 1), rx.evm_buf)
        if rx.spec_lock_smooth.size:
            self.plot_spec.set_data(rx.spec_lock_smooth)

        if res["lock"]:
            cfg = self.system.cfg
            self.plot_cfr.set_data(np.arange(1, cfg.n_data_subc + 1), res["mag_cfr"])
            self.plot_cir.set_stem(np.arange(1, cfg.fft_len + 1), res["mag_cir"])
            sym = res["rx_sym"]
            if isinstance(sym, np.ndarray) and sym.size:
                sym = sym[: min(4000, sym.size)]
                self.plot_con.set_scatter(np.real(sym), np.imag(sym))
            self._update_metrics(res)
        else:
            self._update_metrics(res)

    # ------------------------------------------------------------------
    def _update_metrics(self, res: dict) -> None:
        rx = self.system.receiver
        cfg = self.system.cfg
        if res["lock"]:
            lines = [
                "[状态] 锁定",
                f"当前调制阶数: {cfg.mod_order}-QAM",
                "",
                "--- Throughput ---",
                f"Payload Rate: {rx.payload_rate_mbps:.3f} Mbps",
                f"Estimated Goodput: {rx.current_goodput_mbps:.3f} Mbps",
                "",
                "--- Link quality ---",
                f"EVM: {res['evm_rms']:.2f} %",
                f"Equivalent SNR: {res['snr_db']:.1f} dB",
                f"BER: {res['ber']:.2e}",
                "",
                "--- 信号质量 ---",
                f"PAPR: {res['papr_db']:.1f} dB",
                f"CFO: {res['cfo_hz']:.0f} Hz",
                f"相位漂移: {res['phase_drift_rate']:.3f} rad/sym",
                "",
                "--- 硬件 ---",
                f"TX 欠载: {getattr(self.channel, 'underrun_count', 0)}",
                f"RX 溢出: {getattr(self.channel, 'overrun_count', 0)}",
            ]
        else:
            lines = [
                "[状态] 失锁",
                "",
                f"PAPR: {res['papr_db']:.1f} dB",
                "",
                "--- 硬件 ---",
                f"TX 欠载: {getattr(self.channel, 'underrun_count', 0)}",
                f"RX 溢出: {getattr(self.channel, 'overrun_count', 0)}",
            ]
        self.metrics.setPlainText("\n".join(lines))

    def _append_metrics(self, text: str) -> None:
        current = self.metrics.toPlainText()
        self.metrics.setPlainText(current + ("\n" if current else "") + text)

    def closeEvent(self, event) -> None:  # noqa: N802
        try:
            self.api.stop_monitoring()
            self.api.stop()
        except Exception:
            pass
        event.accept()
