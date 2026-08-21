"""Launch the PySide6 GUI for the OFDM system (hardware only).

The GUI drives two real USRPs exactly like the MATLAB App.  There is NO
simulated fallback: if the UHD runtime or the devices are unavailable, a dialog
shows the full error and the program exits.

Usage:
    python run_gui.py
    python run_gui.py --tx-ip 192.168.10.11 --rx-ip 192.168.10.4 --freq 2.4e9
"""
from __future__ import annotations

import argparse
import sys
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from PySide6.QtWidgets import QApplication, QMessageBox  # noqa: E402

from gui.main_window import MainWindow  # noqa: E402
from ofdm.system import OfdmSystem  # noqa: E402


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tx-ip", default="192.168.10.11")
    parser.add_argument("--rx-ip", default="192.168.10.4")
    parser.add_argument("--freq", type=float, default=2.4e9)
    parser.add_argument("--tx-gain", type=float, default=10.0)
    parser.add_argument("--rx-gain", type=float, default=10.0)
    args = parser.parse_args(argv)

    system = OfdmSystem()
    app = QApplication(sys.argv)
    try:
        from api.usrp_channel import UsrpChannel

        channel = UsrpChannel(tx_ip=args.tx_ip, rx_ip=args.rx_ip,
                              center_freq=args.freq, tx_gain=args.tx_gain,
                              rx_gain=args.rx_gain)
    except Exception:  # noqa: BLE001  -- surface the full error for diagnosis
        traceback.print_exc()
        QMessageBox.critical(
            None,
            "USRP 初始化失败",
            "无法连接 USRP 硬件，完整错误如下：\n\n"
            + traceback.format_exc()
            + "\n\n排查：1) UHD 运行时(uhd.dll)是否可导入；"
              "2) 设备上电且 IP 可达（TX/RX）；3) uhd_usrp_probe 能否发现设备。",
        )
        return 1

    system.tx_ip = channel.tx_ip
    system.rx_ip = channel.rx_ip
    system.center_freq = channel.center_freq
    system.tx_gain = channel.tx_gain
    system.rx_gain = channel.rx_gain

    win = MainWindow(system=system, channel=channel)
    win.setWindowTitle(f"Adaptive OFDM - USRP TX@{channel.tx_ip} RX@{channel.rx_ip}")
    win.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
