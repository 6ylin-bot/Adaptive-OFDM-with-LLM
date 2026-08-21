"""Offscreen smoke test for the Phase 4 GUI (no window shown)."""
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np  # noqa: E402
from PySide6.QtCore import QTimer  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from sim_channel import SimulatedChannel  # noqa: E402
from gui.main_window import MainWindow  # noqa: E402
from ofdm.system import OfdmSystem  # noqa: E402

_app = None


def _get_app():
    global _app
    if _app is None:
        _app = QApplication.instance() or QApplication([])
    return _app


def _pump(ms):
    app = _get_app()
    end = 0
    from time import monotonic

    start = monotonic()
    while (monotonic() - start) * 1000 < ms:
        app.processEvents()
        QTimer().singleShot(5, lambda: None)


def test_gui_start_render_stop():
    app = _get_app()
    win = MainWindow(system=OfdmSystem(), channel=SimulatedChannel(snr_db=26.0),
                     start_api=False)
    win.show()
    app.processEvents()

    # click start
    win._toggle_start()
    assert win.system.is_running is True
    assert win.start_btn.text() == "STOP"

    # wait for frames to flow through the monitor thread -> queue -> timer
    _pump(2000)
    app.processEvents()

    rx = win.system.receiver
    assert rx is not None
    # plots got data
    assert win.plot_pwr._line_y is not None and np.any(~np.isnan(win.plot_pwr._line_y))
    assert win.plot_evm._line_y is not None
    assert win.plot_spec._line_y is not None and win.plot_spec._line_y.size == 4096
    # metrics show a locked status
    text = win.metrics.toPlainText()
    assert "[状态] 锁定" in text, text
    assert "Payload Rate" in text
    # locked-only plots must have data too (CIR stem + constellation scatter)
    assert win.plot_cir._stem_y is not None and win.plot_cir._stem_y.size == win.system.cfg.fft_len
    assert win.plot_con._scatter_x is not None and win.plot_con._scatter_x.size > 0

    # stop
    win._toggle_start()
    assert win.system.is_running is False
    assert win.start_btn.text() == "开始监测"
    win.close()


def test_gui_baseline():
    app = _get_app()
    win = MainWindow(system=OfdmSystem(), channel=SimulatedChannel(snr_db=26.0),
                     start_api=False)
    win.show()
    win._toggle_start()
    _pump(1200)
    win._set_baseline()
    assert np.isfinite(win.baseline_db)
    assert win.plot_pwr._hline_y is not None
    win._toggle_start()
    win.close()
