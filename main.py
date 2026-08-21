"""Entry point: real USRP OFDM system + TCP/JSON API server (hardware only).

Talks to two USRPs (TX/RX) exactly like the MATLAB App.  There is NO simulated
fallback: if the UHD runtime or the devices are unavailable, the program fails
loudly with the full error so it is easy to diagnose.

Usage:
    python main.py
    python main.py --tx-ip 192.168.10.11 --rx-ip 192.168.10.4 --freq 2.4e9
"""
from __future__ import annotations

import argparse
import sys
import time
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from api.server import OfdmApiServer  # noqa: E402
from api.usrp_channel import UsrpChannel  # noqa: E402
from ofdm.system import OfdmSystem  # noqa: E402


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=40000)
    parser.add_argument("--tx-ip", default="192.168.10.11")
    parser.add_argument("--rx-ip", default="192.168.10.4")
    parser.add_argument("--freq", type=float, default=2.4e9)
    parser.add_argument("--tx-gain", type=float, default=10.0)
    parser.add_argument("--rx-gain", type=float, default=10.0)
    args = parser.parse_args(argv)

    system = OfdmSystem()
    try:
        channel = UsrpChannel(tx_ip=args.tx_ip, rx_ip=args.rx_ip,
                              center_freq=args.freq, tx_gain=args.tx_gain,
                              rx_gain=args.rx_gain)
    except Exception:  # noqa: BLE001  -- surface the full error for diagnosis
        print("[硬件错误] USRP 信道初始化失败，完整错误如下：", file=sys.stderr)
        traceback.print_exc()
        print("\n排查提示：", file=sys.stderr)
        print("  1) UHD 运行时（uhd.dll）是否已安装并可在 Python 中导入：", file=sys.stderr)
        print("     python -c \"import uhd; print(uhd.__version__)\"", file=sys.stderr)
        print("  2) 两台 USRP 是否上电、网线连通、IP 可达：", file=sys.stderr)
        print(f"     ping {args.tx_ip} / ping {args.rx_ip}", file=sys.stderr)
        print("  3) 可用 uhd_usrp_probe 确认设备可发现。", file=sys.stderr)
        return 1

    system.tx_ip = channel.tx_ip
    system.rx_ip = channel.rx_ip
    system.center_freq = channel.center_freq
    system.tx_gain = channel.tx_gain
    system.rx_gain = channel.rx_gain

    server = OfdmApiServer(system, host=args.host, port=args.port, channel=channel)

    def on_frame(res):
        if res["lock"]:
            print("[frame] mod={} fft={} snr={:.1f}dB evm={:.2f}% ber={:.2e} "
                  "rate={:.3f} goodput={:.3f}".format(
                      system.cfg.mod_order, system.cfg.fft_len, res["snr_db"],
                      res["evm_rms"], res["ber"], system.receiver.payload_rate_mbps,
                      system.receiver.current_goodput_mbps), flush=True)

    server.ui_callback = on_frame
    server.start()
    print(f"[api] TCP server listening on {args.host}:{args.port} "
          f"(USRP TX@{channel.tx_ip} RX@{channel.rx_ip}, "
          f"freq={channel.center_freq/1e6:.1f} MHz)")
    print("[api] start the LLM controller and type 'start'; Ctrl+C to stop.")
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        print("\n[api] shutting down...")
    finally:
        server.stop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
