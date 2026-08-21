"""Python side of the MATLAB <-> Python 1:1 comparison harness.

Usage:
    python cross_check/python/run_python.py [--mode matlab|selfcheck]

  * --mode matlab (default): reads cross_check/data/matlab/*.json (generated
    by cross_check/matlab/run_reference.m on a MATLAB machine), rebuilds the
    frames from the MATLAB-exported random integers and runs the numpy OFDM
    kernel on the MATLAB-exported received samples, writing results to
    cross_check/data/python/.  Then run:  python cross_check/compare.py --mode matlab
  * --mode selfcheck: generates reference files with the Python kernel itself
    (same JSON schema as the MATLAB script) into data/selfcheck/ and runs the
    same computation -- validates the harness plumbing only.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]  # .../adaptive_ofdm_python
sys.path.insert(0, str(ROOT))

from ofdm.ofdm_core import OFDMConfig, OfdmFrameBuilder  # noqa: E402
from ofdm.qam import qammod  # noqa: E402
from ofdm.rx import OfdmReceiver  # noqa: E402

DATA_DIR = ROOT / "cross_check" / "data"


# ----------------------------------------------------------------------
# JSON <-> numpy helpers (MATLAB c2j flattens column-major)
# ----------------------------------------------------------------------
def c2j_load(d: dict) -> np.ndarray:
    shape = tuple(int(v) for v in d["shape"])
    re = np.asarray(d["re"], dtype=np.float64).reshape(shape, order="F")
    im = np.asarray(d["im"], dtype=np.float64).reshape(shape, order="F")
    return re + 1j * im


def c2j_dump(x: np.ndarray) -> dict:
    x = np.asarray(x)
    return {
        "shape": list(x.shape),
        "re": np.real(x).reshape(-1, order="F").tolist(),
        "im": np.imag(x).reshape(-1, order="F").tolist(),
    }


def load_json(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def write_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(data, fh, ensure_ascii=False)


def _maybe_c2j(v):
    return c2j_dump(v) if isinstance(v, np.ndarray) else v


def _int(x) -> int:
    return int(round(float(x)))


# ----------------------------------------------------------------------
# scenario implementations
# ----------------------------------------------------------------------
def run_qam(ref_dir: Path, out_dir: Path) -> None:
    ref = load_json(ref_dir / "qam_ref.json")
    out = {}
    for key in ref:
        m = int(key[1:])  # "M16" -> 16
        out[key] = c2j_dump(qammod(np.arange(m), m))
    write_json(out_dir / "qam_py.json", out)


def _cfg_from_frame_ref(meta: dict) -> OFDMConfig:
    cfg = OFDMConfig(
        fft_len=_int(meta["fft_len"]),
        mod_order=_int(meta["mod_order"]),
        gap_len=_int(meta.get("gap_len", 1000)),
        frame_len=_int(meta.get("frame_len", 100000)),
    )
    if "data_indices" in meta:
        golden = np.asarray(meta["data_indices"], dtype=np.int64).reshape(-1)
        if not np.array_equal(golden, cfg.data_indices + 1):
            raise AssertionError(
                f"data_indices mismatch for FFT {cfg.fft_len}: "
                f"MATLAB {golden.tolist()[:8]}... vs Python {cfg.data_indices.tolist()[:8]}..."
            )
    return cfg


def run_frame(ref_dir: Path, out_dir: Path) -> None:
    ref = load_json(ref_dir / "ofdm_frame_ref.json")
    out = {}
    for key, meta in ref.items():
        cfg = _cfg_from_frame_ref(meta)
        builder = OfdmFrameBuilder(cfg)
        refs = builder.build_from_ints(meta["pre_int"], meta["tr_int"], meta["pay_int"])
        entry = {
            "pkt_len": int(refs["pkt_len"]),
            "tr_len": int(refs["tr_len"]),
            "pay_len": int(refs["pay_len"]),
            "n_data_subc": int(cfg.n_data_subc),
            "preamble": c2j_dump(refs["preamble"]),
            "tr_grid": c2j_dump(refs["tr_grid"]),
            "pay_grid": c2j_dump(refs["pay_grid"]),
            "packet": c2j_dump(refs["packet"]),
        }
        if "tx_frame" in meta:
            entry["tx_frame"] = c2j_dump(refs["tx_frame"])
        out[key] = entry
    write_json(out_dir / "ofdm_frame_py.json", out)


def run_rx(ref_dir: Path, out_dir: Path) -> None:
    ref = load_json(ref_dir / "ofdm_rx_ref.json")
    out = {}
    for key, meta in ref.items():
        cfg = _cfg_from_frame_ref(meta["cfg"])
        builder = OfdmFrameBuilder(cfg)
        refs = builder.build_from_ints(meta["pre_int"], meta["tr_int"], meta["pay_int"])
        payload_rate = (
            cfg.n_data_subc * cfg.num_pay_sym * cfg.nb
            * cfg.sample_rate / refs["pkt_len"] / 1e6
        )
        rx = OfdmReceiver(cfg, refs, payload_rate)
        res = rx.process_frame(c2j_load(meta["r_valid"]))
        out[key] = {
            "lock": bool(res["lock"]),
            "start_idx": int(res["start_idx"]) + 1,  # MATLAB 1-based
            "cmax": float(res["cmax"]),
            "cfo_hz_est": float(res["cfo_hz"]),
            "evm_raw": float(res["evm_raw"]),
            "snr_db": float(res["snr_db"]),
            "ber": float(res["ber"]),
            "phase_drift_rate": float(res["phase_drift_rate"]),
            "mag_cfr": _maybe_c2j(res["mag_cfr"]),
            "mag_cir": _maybe_c2j(res["mag_cir"]),
            "rx_sym": _maybe_c2j(res["rx_sym"]),
            # intermediates (only meaningful when locked)
            "phi_vec": _phi_vec_from_state(rx),
            "p_phi": _p_phi_from_state(rx),
            "h_est": _h_est_from_state(rx, cfg),
        }
    write_json(out_dir / "ofdm_rx_py.json", out)


def _phi_vec_from_state(rx) -> list:
    v = getattr(rx, "_last_phi_vec", None)
    return None if v is None else v.tolist()


def _p_phi_from_state(rx) -> list:
    v = getattr(rx, "_last_p_phi", None)
    return None if v is None else [float(v[0]), float(v[1])]


def _h_est_from_state(rx, cfg) -> dict | None:
    v = getattr(rx, "_last_h_est", None)
    return None if v is None else c2j_dump(v.reshape(-1, 1))


def run_rx_multi(ref_dir: Path, out_dir: Path) -> None:
    ref = load_json(ref_dir / "ofdm_rx_multi_ref.json")
    out = {}
    for key, meta in ref.items():
        cfg_meta = meta["cfg"]
        cfg = OFDMConfig(fft_len=_int(cfg_meta["fft_len"]),
                         mod_order=_int(cfg_meta["mod_order"]))
        builder = OfdmFrameBuilder(cfg)
        refs = builder.build_from_ints(meta["pre_int"], meta["tr_int"], meta["pay_int"])
        payload_rate = (
            cfg.n_data_subc * cfg.num_pay_sym * cfg.nb
            * cfg.sample_rate / refs["pkt_len"] / 1e6
        )
        rx = OfdmReceiver(cfg, refs, payload_rate)
        frames_out = {}
        for fkey in sorted(meta["frames"], key=lambda s: int(s[1:])):
            fmeta = meta["frames"][fkey]
            res = rx.process_frame(c2j_load(fmeta["r_valid"]))
            frames_out[fkey] = {
                "pwr_smooth": float(rx.p_smooth),
                "evm_rms": float(res["evm_rms"]),
                "snr_db": float(res["snr_db"]),
                "current_snr": float(rx.current_snr),
                "current_evm": float(rx.current_evm),
                "current_ber": float(rx.current_ber),
                "current_goodput": float(rx.current_goodput_mbps),
                "lock": bool(res["lock"]),
                "evm_window_len": int(len(rx.evm_window)),
            }
        out[key] = {"frames": frames_out}
    write_json(out_dir / "ofdm_rx_multi_py.json", out)


# ----------------------------------------------------------------------
# selfcheck: generate reference files with the Python kernel
# ----------------------------------------------------------------------
def generate_selfcheck(ref_dir: Path) -> None:
    qam = {f"M{m}": c2j_dump(qammod(np.arange(m), m)) for m in (2, 4, 16, 64)}
    write_json(ref_dir / "qam_ref.json", qam)

    frames = {}
    for key, (fft_len, mod, with_tx) in (
        ("fft64_qam4", (64, 4, True)),
        ("fft128_qam16", (128, 16, True)),
        ("fft64_qam2", (64, 2, False)),
        ("fft64_qam16", (64, 16, False)),
        ("fft64_qam64", (64, 64, False)),
        ("fft256_qam4", (256, 4, False)),
        ("fft512_qam16", (512, 16, False)),
        ("fft1024_qam4", (1024, 4, False)),
    ):
        cfg = OFDMConfig(fft_len=fft_len, mod_order=mod)
        refs = OfdmFrameBuilder(cfg).build()
        entry = {
            "fft_len": cfg.fft_len, "mod_order": cfg.mod_order,
            "fs": cfg.sample_rate, "gap_len": cfg.gap_len, "frame_len": cfg.frame_len,
            "cp_len": cfg.cp_len, "gb": int(cfg.guard_band[0]), "L": cfg.l_half,
            "nb": cfg.nb, "data_indices": (cfg.data_indices + 1).tolist(),
            "n_data_subc": cfg.n_data_subc, "norm_scale": float(refs["norm_scale"]),
            "pre_int": refs["pre_int"].tolist(), "tr_int": refs["tr_int"].tolist(),
            "pay_int": refs["pay_int_ref"].tolist(),
            "preamble": c2j_dump(refs["preamble"]), "tr_grid": c2j_dump(refs["tr_grid"]),
            "pay_grid": c2j_dump(refs["pay_grid"]), "packet": c2j_dump(refs["packet"]),
            "tr_len": int(refs["tr_len"]), "pay_len": int(refs["pay_len"]),
            "pkt_len": int(refs["pkt_len"]),
        }
        if with_tx:
            entry["tx_frame"] = c2j_dump(refs["tx_frame"])
        frames[key] = entry
    write_json(ref_dir / "ofdm_frame_ref.json", frames)

    rng_noise = np.random.default_rng(2024)

    def single(fft_len, mod, cfo_hz, snr_db):
        cfg = OFDMConfig(fft_len=fft_len, mod_order=mod)
        builder = OfdmFrameBuilder(cfg)
        refs = builder.build()
        rx = _channel(refs, cfg, cfo_hz, snr_db, rng_noise, delay=997)
        payload_rate = (
            cfg.n_data_subc * cfg.num_pay_sym * cfg.nb
            * cfg.sample_rate / refs["pkt_len"] / 1e6
        )
        rec = OfdmReceiver(cfg, refs, payload_rate)
        res = rec.process_frame(rx)
        return {
            "cfg": {"fft_len": fft_len, "mod_order": mod, "cfo_hz": cfo_hz,
                    "snr_db": snr_db, "delay": 997},
            "pre_int": refs["pre_int"].tolist(), "tr_int": refs["tr_int"].tolist(),
            "pay_int": refs["pay_int_ref"].tolist(),
            "r_valid": c2j_dump(rx),
            "expected": {
                "lock": bool(res["lock"]), "start_idx": int(res["start_idx"]) + 1,
                "cmax": float(res["cmax"]), "cfo_hz_est": float(res["cfo_hz"]),
                "evm_raw": float(res["evm_raw"]), "snr_db": float(res["snr_db"]),
                "ber": float(res["ber"]),
                "phase_drift_rate": float(res["phase_drift_rate"]),
                "mag_cfr": _maybe_c2j(res["mag_cfr"]), "mag_cir": _maybe_c2j(res["mag_cir"]),
                "rx_sym": _maybe_c2j(res["rx_sym"]),
                "phi_vec": _phi_vec_from_state(rec), "p_phi": _p_phi_from_state(rec),
                "h_est": _h_est_from_state(rec, cfg),
            },
        }

    rx = {
        "clean_fft64_qam2": single(64, 2, 0.0, None),
        "clean_fft64_qam4": single(64, 4, 0.0, None),
        "cfo_fft64_qam4": single(64, 4, 2000.0, None),
        "negcfo_fft64_qam4": single(64, 4, -4000.0, None),
        "noisy_fft64_qam4": single(64, 4, 0.0, 30.0),
        "noisy_fft64_qam16": single(64, 16, 0.0, 30.0),
        "noisy_fft64_qam64": single(64, 64, 0.0, 36.0),
        "noisy_fft128_qam16": single(128, 16, 1500.0, 30.0),
        "noisy_fft256_qam4": single(256, 4, -2500.0, 30.0),
        "noisy_fft512_qam16": single(512, 16, 0.0, 30.0),
        "clean_fft1024_qam4": single(1024, 4, 0.0, None),
    }
    write_json(ref_dir / "ofdm_rx_ref.json", rx)

    # multi-frame smoothing
    rxm = {}
    for key, (fft_len, mod, snr_db, n_frames) in (
        ("noisy_fft64_qam4_5f", (64, 4, 30.0, 5)),
        ("noisy_fft128_qam16_5f", (128, 16, 30.0, 5)),
    ):
        cfg = OFDMConfig(fft_len=fft_len, mod_order=mod)
        builder = OfdmFrameBuilder(cfg)
        refs = builder.build()
        payload_rate = (
            cfg.n_data_subc * cfg.num_pay_sym * cfg.nb
            * cfg.sample_rate / refs["pkt_len"] / 1e6
        )
        rec = OfdmReceiver(cfg, refs, payload_rate)
        frames = {}
        for f in range(1, n_frames + 1):
            frame_rng = np.random.default_rng(5000 + f)
            r = _channel(refs, cfg, 0.0, snr_db, frame_rng, delay=997)
            res = rec.process_frame(r)
            frames[f"f{f}"] = {
                "r_valid": c2j_dump(r),
                "pwr_smooth": float(rec.p_smooth),
                "evm_rms": float(res["evm_rms"]),
                "snr_db": float(res["snr_db"]),
                "current_snr": float(rec.current_snr),
                "current_evm": float(rec.current_evm),
                "current_ber": float(rec.current_ber),
                "current_goodput": float(rec.current_goodput_mbps),
                "lock": bool(res["lock"]),
                "evm_window_len": int(len(rec.evm_window)),
            }
        rxm[key] = {
            "cfg": {"fft_len": fft_len, "mod_order": mod, "snr_db": snr_db,
                    "n_frames": n_frames, "delay": 997, "seed0": 5000},
            "pre_int": refs["pre_int"].tolist(), "tr_int": refs["tr_int"].tolist(),
            "pay_int": refs["pay_int_ref"].tolist(),
            "frames": frames,
        }
    write_json(ref_dir / "ofdm_rx_multi_ref.json", rxm)


def _channel(refs, cfg, cfo_hz, snr_db, rng_noise, delay=997) -> np.ndarray:
    rx = np.concatenate([np.zeros(delay, dtype=complex), refs["tx_frame"]])
    if cfo_hz:
        n = np.arange(rx.size)
        rx = rx * np.exp(1j * 2 * np.pi * cfo_hz * n / cfg.sample_rate)
    if snr_db is not None:
        pay_pow = np.mean(
            np.abs(refs["pay_wave"].reshape(-1, order="F") * refs["norm_scale"]) ** 2
        )
        noise_pow = pay_pow / 10 ** (snr_db / 10.0)
        noise = (rng_noise.standard_normal(rx.size)
                 + 1j * rng_noise.standard_normal(rx.size)) * np.sqrt(noise_pow / 2)
        rx = rx + noise
    return rx


# ----------------------------------------------------------------------
def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["matlab", "selfcheck"], default="matlab")
    args = parser.parse_args(argv)

    ref_dir = DATA_DIR / args.mode
    out_dir = DATA_DIR / ("python" if args.mode == "matlab" else "python_selfcheck")
    if args.mode == "selfcheck":
        generate_selfcheck(ref_dir)
        print(f"[selfcheck] reference files written to {ref_dir}")

    if not (ref_dir / "qam_ref.json").exists():
        print(f"error: {ref_dir}/qam_ref.json not found. "
              f"Run cross_check/matlab/run_reference.m in MATLAB first, "
              f"or use --mode selfcheck.")
        return 1

    run_qam(ref_dir, out_dir)
    run_frame(ref_dir, out_dir)
    run_rx(ref_dir, out_dir)
    run_rx_multi(ref_dir, out_dir)
    print(f"[python] results written to {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
