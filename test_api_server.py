"""Contract tests for the TCP/JSON API server (Phase 3).

These tests use a real TCP socket, mirroring how
``ofdm_llm_controller_adaptive_v5.py`` talks to the MATLAB App, and assert the
responses match the README / MATLAB source contract exactly.
"""
import json
import socket
import time

import numpy as np

from sim_channel import SimulatedChannel
from api.server import OfdmApiServer, round_matlab, clean_for_json
from ofdm.system import OfdmSystem


def _start_server():
    system = OfdmSystem()
    channel = SimulatedChannel(snr_db=28.0, cfo_hz=0.0, delay=997, seed=1)
    server = OfdmApiServer(system, host="127.0.0.1", port=0, channel=channel)
    server.start()
    return server


def _send(server, payload):
    """Send one newline-delimited JSON command, read one JSON response line."""
    with socket.create_connection(("127.0.0.1", server.port), timeout=5.0) as sock:
        sock.sendall((json.dumps(payload) + "\n").encode("utf-8"))
        buf = b""
        while b"\n" not in buf:
            chunk = sock.recv(4096)
            if not chunk:
                break
            buf += chunk
        line = buf.split(b"\n", 1)[0].strip()
        return json.loads(line.decode("utf-8"))


def test_round_matlab_semantics():
    assert round_matlab(2.5, 0) == 3.0
    assert round_matlab(-2.5, 0) == -3.0
    assert round_matlab(1.23456, 2) == 1.23
    assert round_matlab(1.235, 2) == 1.24
    assert round_matlab(float("nan"), 2) != round_matlab(float("nan"), 2)  # NaN
    assert clean_for_json(float("nan")) is None
    assert clean_for_json(float("inf")) is None


def test_get_status_before_start():
    server = _start_server()
    try:
        resp = _send(server, {"action": "get_status"})
        assert resp["status"] == "success"
        assert resp["is_running"] is False
        assert resp["mod"] == 4
        assert resp["fft_len"] == 64
        assert resp["snr"] is None          # NaN -> null
        assert resp["evm"] is None
        assert resp["ber"] is None
        assert resp["payload_rate_mbps"] is None
        assert resp["estimated_goodput_mbps"] is None
        assert set(resp.keys()) == {
            "status", "is_running", "fft_len", "tx_gain", "rx_gain", "mod",
            "snr", "evm", "ber", "payload_rate_mbps", "estimated_goodput_mbps",
        }
    finally:
        server.stop()


def test_start_monitor_and_status():
    server = _start_server()
    try:
        resp = _send(server, {"action": "start_monitor"})
        assert resp == {"status": "success", "message": "Monitoring started"}
        # give the monitor loop a few frames to lock
        time.sleep(0.4)
        resp = _send(server, {"action": "get_status"})
        assert resp["is_running"] is True
        assert resp["mod"] == 4
        assert resp["snr"] is not None and resp["snr"] > 20.0
        assert resp["evm"] is not None and 0 < resp["evm"] < 40
        assert resp["ber"] is not None and resp["ber"] < 1e-3
        assert resp["payload_rate_mbps"] > 0
        assert resp["estimated_goodput_mbps"] > 0
        # strict JSON: raw line must not contain NaN/Infinity
        raw = _raw_status(server)
        assert "NaN" not in raw and "Infinity" not in raw
    finally:
        server.stop()


def _raw_status(server):
    with socket.create_connection(("127.0.0.1", server.port), timeout=5.0) as sock:
        sock.sendall((json.dumps({"action": "get_status"}) + "\n").encode("utf-8"))
        buf = b""
        while b"\n" not in buf:
            chunk = sock.recv(4096)
            if not chunk:
                break
            buf += chunk
        return buf.split(b"\n", 1)[0].decode("utf-8")


def test_update_modulation_valid_and_invalid():
    server = _start_server()
    try:
        _send(server, {"action": "start_monitor"})
        time.sleep(0.2)

        resp = _send(server, {"action": "update_modulation", "mod": 16})
        assert resp["status"] == "success"
        assert resp["message"] == "Modulation switching to 16-QAM"
        time.sleep(0.3)  # let the next locked frame consume the pending change
        st = _send(server, {"action": "get_status"})
        assert st["mod"] == 16

        resp = _send(server, {"action": "update_modulation", "mod": 8})
        assert resp["status"] == "error"
        assert resp["message"] == "Invalid ModOrder. Use 2, 4, 16, or 64."
        # invalid request must not change the current modulation
        st = _send(server, {"action": "get_status"})
        assert st["mod"] == 16
    finally:
        server.stop()


def test_update_ofdm_params_and_fft_rebuild():
    server = _start_server()
    try:
        _send(server, {"action": "start_monitor"})
        time.sleep(0.2)
        resp = _send(server, {"action": "update_ofdm_params",
                              "fft_len": 128, "tx_gain": 12, "rx_gain": 14})
        assert resp == {"status": "success",
                        "message": "Parameters updating seamlessly..."}
        # UI values update immediately
        st = _send(server, {"action": "get_status"})
        assert st["fft_len"] == 128
        assert st["tx_gain"] == 12 and st["rx_gain"] == 14
        time.sleep(0.4)  # let the FFT rebuild apply on a locked frame
        st = _send(server, {"action": "get_status"})
        assert st["is_running"] is True
        assert st["fft_len"] == 128
        assert st["snr"] is not None and st["snr"] > 20.0
    finally:
        server.stop()


def test_stop_monitor_flow():
    server = _start_server()
    try:
        resp = _send(server, {"action": "stop_monitor"})
        assert resp == {"status": "warning", "message": "Already stopped"}

        _send(server, {"action": "start_monitor"})
        time.sleep(0.2)
        resp = _send(server, {"action": "stop_monitor"})
        assert resp == {"status": "success", "message": "Monitoring stopped"}
        time.sleep(0.2)
        st = _send(server, {"action": "get_status"})
        assert st["is_running"] is False

        resp = _send(server, {"action": "stop_monitor"})
        assert resp == {"status": "warning", "message": "Already stopped"}
    finally:
        server.stop()


def test_unknown_action_and_bad_json():
    server = _start_server()
    try:
        resp = _send(server, {"action": "foobar"})
        assert resp == {"status": "warning", "message": "Unknown action"}

        with socket.create_connection(("127.0.0.1", server.port), timeout=5.0) as sock:
            sock.sendall(b"not-json\n")
            buf = sock.recv(4096)
        resp = json.loads(buf.decode("utf-8"))
        assert resp["status"] == "warning"  # unknown action for non-dict JSON
    finally:
        server.stop()


def test_multiple_commands_one_connection():
    server = _start_server()
    try:
        with socket.create_connection(("127.0.0.1", server.port), timeout=5.0) as sock:
            for payload in ({"action": "get_status"}, {"action": "get_status"}):
                sock.sendall((json.dumps(payload) + "\n").encode("utf-8"))
                buf = b""
                while b"\n" not in buf:
                    chunk = sock.recv(4096)
                    if not chunk:
                        break
                    buf += chunk
                resp = json.loads(buf.split(b"\n", 1)[0].decode("utf-8"))
                assert resp["status"] == "success"
    finally:
        server.stop()


def test_metrics_persist_after_stop():
    """MATLAB keeps reporting the last payload rate / goodput / snr after
    stop_monitor; only mod reverts to the default 4."""
    server = _start_server()
    try:
        _send(server, {"action": "start_monitor"})
        time.sleep(0.4)
        st = _send(server, {"action": "get_status"})
        assert st["payload_rate_mbps"] is not None
        _send(server, {"action": "stop_monitor"})
        time.sleep(0.2)
        st = _send(server, {"action": "get_status"})
        assert st["is_running"] is False
        assert st["mod"] == 4
        assert st["payload_rate_mbps"] is not None  # persists
        assert st["snr"] is not None                 # persists
    finally:
        server.stop()
