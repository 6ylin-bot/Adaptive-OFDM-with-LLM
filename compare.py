"""External comparator: MATLAB golden reference vs Python kernel results.

Usage:
    python cross_check/compare.py [--mode matlab|selfcheck]

  * matlab (default): compares cross_check/data/matlab/*.json (from
    cross_check/matlab/run_reference.m) against cross_check/data/python/*.json
    (from cross_check/python/run_python.py).
  * selfcheck: compares the self-generated reference files
    (cross_check/data/selfcheck) against the Python results -- validates the
    harness plumbing only (no MATLAB involved).

Exits 0 if every field is within tolerance, 1 otherwise.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"


def _load(path: Path):
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def _c2j(d):
    # MATLAB c2j flattens column-major (reshape(x,[],1))
    shape = tuple(int(v) for v in d["shape"])
    re = np.asarray(d["re"], dtype=np.float64).reshape(shape, order="F")
    im = np.asarray(d["im"], dtype=np.float64).reshape(shape, order="F")
    return re + 1j * im


def _as_complex(v):
    if isinstance(v, dict) and "re" in v and "im" in v:
        return _c2j(v)
    return np.asarray(v, dtype=np.float64)


class Reporter:
    def __init__(self):
        self.checks = []
        self.failures = []
        self.worst_diff = 0.0

    def check(self, name, ok, detail=""):
        self.checks.append(name)
        if ok:
            print(f"  PASS  {name}" + (f"   [{detail}]" if detail else ""))
        else:
            self.failures.append(name)
            print(f"  FAIL  {name}  {detail}")

    def compare_scalar(self, name, ref, got, tol, rel_tol=0.0):
        if ref is None or (isinstance(ref, float) and not np.isfinite(ref)):
            ok = got is None or (isinstance(got, float) and not np.isfinite(got))
        else:
            ok = abs(float(got) - float(ref)) <= tol + rel_tol * abs(float(ref))
        self.check(name, ok, f"ref={ref!r} got={got!r}")

    def compare_int(self, name, ref, got):
        self.check(name, int(got) == int(ref), f"ref={ref!r} got={got!r}")

    def compare_bool(self, name, ref, got):
        self.check(name, bool(got) == bool(ref), f"ref={ref!r} got={got!r}")

    def compare_array(self, name, ref, got, rtol=1e-9, atol=1e-12):
        a = _as_complex(ref).reshape(-1)
        b = _as_complex(got).reshape(-1)
        if a.size != b.size:
            self.check(name, False, f"size {a.size} vs {b.size}")
            return
        if a.size == 0:
            self.check(name, True)
            return
        diff = np.abs(a - b)
        scale = np.maximum(np.abs(a), 1e-30)
        ok = bool(np.all(diff <= atol + rtol * scale))
        self.worst_diff = max(self.worst_diff, float(diff.max()))
        if ok:
            self.check(name, True, f"max|diff|={diff.max():.3e}")
        else:
            i = int(np.argmax(diff))
            self.check(name, False,
                       f"max|diff|={diff.max():.3e} at idx {i} "
                       f"(ref={a[i]!r} got={b[i]!r})")

    def compare_array_phase_invariant(self, name, ref, got, rtol=1e-9, atol=1e-12):
        """Compare complex arrays up to a common rotation.

        The raw channel estimate Hest carries an arbitrary common phase that
        depends on which repeated-packet copy the sync locked onto (a CFO
        rotates the absolute phase per packet).  The physically meaningful
        content -- magnitude and relative subcarrier phase -- must match.
        """
        a = _as_complex(ref).reshape(-1)
        b = _as_complex(got).reshape(-1)
        if a.size != b.size:
            self.check(name, False, f"size {a.size} vs {b.size}")
            return
        if a.size == 0:
            self.check(name, True)
            return
        rot = np.angle(np.sum(np.conj(a) * b)) if a.size else 0.0
        b2 = b * np.exp(-1j * rot)
        diff = np.abs(a - b2)
        scale = np.maximum(np.abs(a), 1e-30)
        ok = bool(np.all(diff <= atol + rtol * scale))
        self.worst_diff = max(self.worst_diff, float(diff.max()))
        if ok:
            self.check(name, True, f"max|diff|={diff.max():.3e} (common phase removed)")
        else:
            i = int(np.argmax(diff))
            self.check(name, False,
                       f"max|diff|={diff.max():.3e} at idx {i} (ref={a[i]!r} got={b[i]!r})")

    def summary(self):
        n_pass = len(self.checks) - len(self.failures)
        print(f"\n{len(self.checks)} checks, {n_pass} passed, "
              f"{len(self.failures)} failed  (worst array |diff| = {self.worst_diff:.3e})")
        return 0 if not self.failures else 1


# ----------------------------------------------------------------------
def compare_qam(reporter, ref_dir, py_dir):
    print("[QAM constellation]")
    ref = _load(ref_dir / "qam_ref.json")
    got = _load(py_dir / "qam_py.json")
    for key in ref:
        reporter.compare_array(f"qam/{key}", ref[key], got[key], rtol=1e-9, atol=1e-12)


def compare_frame(reporter, ref_dir, py_dir):
    print("[OFDM frame construction]")
    ref = _load(ref_dir / "ofdm_frame_ref.json")
    got = _load(py_dir / "ofdm_frame_py.json")
    for key in ref:
        prefix = f"frame/{key}"
        r, g = ref[key], got[key]
        reporter.compare_int(f"{prefix}/pkt_len", r["pkt_len"], g["pkt_len"])
        reporter.compare_int(f"{prefix}/tr_len", r["tr_len"], g["tr_len"])
        reporter.compare_int(f"{prefix}/pay_len", r["pay_len"], g["pay_len"])
        reporter.compare_int(f"{prefix}/n_data_subc", r["n_data_subc"], g["n_data_subc"])
        for field in ("preamble", "tr_grid", "pay_grid", "packet"):
            reporter.compare_array(f"{prefix}/{field}", r[field], g[field],
                                   rtol=1e-9, atol=1e-12)
        if "tx_frame" in r:
            reporter.compare_array(f"{prefix}/tx_frame", r["tx_frame"], g["tx_frame"],
                                   rtol=1e-9, atol=1e-12)


def _compare_start_idx(reporter, prefix, ref, got, pkt_len):
    if int(ref) == int(got):
        reporter.check(f"{prefix}/start_idx", True)
        return
    if pkt_len and (int(ref) - int(got)) % pkt_len == 0:
        reporter.check(f"{prefix}/start_idx", True,
                       f"equivalent packet copy (ref={ref} got={got})")
        return
    reporter.compare_int(f"{prefix}/start_idx", ref, got)


def _pkt_len_for(ref_dir):
    try:
        fr = _load(ref_dir / "ofdm_frame_ref.json")
        for key in fr:
            return int(fr[key]["pkt_len"])
    except Exception:
        return 0


def compare_rx(reporter, ref_dir, py_dir):
    print("[RX pipeline metrics]")
    ref = _load(ref_dir / "ofdm_rx_ref.json")
    got = _load(py_dir / "ofdm_rx_py.json")
    pkt_len = _pkt_len_for(ref_dir)
    for key in ref:
        prefix = f"rx/{key}"
        r, g = ref[key]["expected"], got[key]
        reporter.compare_bool(f"{prefix}/lock", r["lock"], g["lock"])
        _compare_start_idx(reporter, prefix, r["start_idx"], g["start_idx"], pkt_len)
        reporter.compare_scalar(f"{prefix}/cmax", r["cmax"], g["cmax"], 1e-6)
        reporter.compare_scalar(f"{prefix}/cfo_hz_est", r["cfo_hz_est"],
                                g["cfo_hz_est"], 1e-3)
        reporter.compare_scalar(f"{prefix}/evm_raw", r["evm_raw"], g["evm_raw"],
                                1e-6, rel_tol=1e-6)
        reporter.compare_scalar(f"{prefix}/snr_db", r["snr_db"], g["snr_db"], 1e-4)
        reporter.compare_scalar(f"{prefix}/ber", r["ber"], g["ber"], 1e-12)
        reporter.compare_scalar(f"{prefix}/phase_drift_rate",
                                r["phase_drift_rate"], g["phase_drift_rate"], 1e-8)
        # intermediates
        reporter.compare_array(f"{prefix}/phi_vec", np.asarray(r["phi_vec"], dtype=float),
                               np.asarray(g["phi_vec"], dtype=float), rtol=1e-6, atol=1e-9)
        reporter.compare_array(f"{prefix}/p_phi", np.asarray(r["p_phi"], dtype=float),
                               np.asarray(g["p_phi"], dtype=float), rtol=1e-6, atol=1e-9)
        reporter.compare_array_phase_invariant(f"{prefix}/h_est", r["h_est"],
                                               g["h_est"], rtol=1e-9, atol=1e-12)
        for field in ("mag_cfr", "mag_cir", "rx_sym"):
            reporter.compare_array(f"{prefix}/{field}", r[field], g[field],
                                   rtol=1e-9, atol=1e-12)


def compare_rx_multi(reporter, ref_dir, py_dir):
    print("[RX multi-frame smoothing state]")
    ref = _load(ref_dir / "ofdm_rx_multi_ref.json")
    got = _load(py_dir / "ofdm_rx_multi_py.json")
    for key in ref:
        prefix = f"rxm/{key}"
        for fkey in ref[key]["frames"]:
            r = ref[key]["frames"][fkey]
            g = got[key]["frames"][fkey]
            p = f"{prefix}/{fkey}"
            reporter.compare_bool(f"{p}/lock", r["lock"], g["lock"])
            for field in ("pwr_smooth", "evm_rms", "snr_db", "current_snr",
                          "current_evm", "current_ber", "current_goodput"):
                reporter.compare_scalar(f"{p}/{field}", r[field], g[field],
                                        1e-6, rel_tol=1e-6)
            reporter.compare_int(f"{p}/evm_window_len", r["evm_window_len"],
                                 g["evm_window_len"])


# ----------------------------------------------------------------------
def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["matlab", "selfcheck"], default="matlab")
    args = parser.parse_args(argv)

    ref_dir = DATA_DIR / args.mode
    py_dir = DATA_DIR / ("python" if args.mode == "matlab" else "python_selfcheck")
    needed = {
        "qam_ref.json": "qam_py.json",
        "ofdm_frame_ref.json": "ofdm_frame_py.json",
        "ofdm_rx_ref.json": "ofdm_rx_py.json",
        "ofdm_rx_multi_ref.json": "ofdm_rx_multi_py.json",
    }
    for ref_f, py_f in needed.items():
        if not (ref_dir / ref_f).exists():
            print(f"error: missing {ref_dir / ref_f}")
            return 1
        if not (py_dir / py_f).exists():
            print(f"error: missing {py_dir / py_f} (run run_python.py first)")
            return 1

    reporter = Reporter()
    compare_qam(reporter, ref_dir, py_dir)
    compare_frame(reporter, ref_dir, py_dir)
    compare_rx(reporter, ref_dir, py_dir)
    compare_rx_multi(reporter, ref_dir, py_dir)
    return reporter.summary()


if __name__ == "__main__":
    raise SystemExit(main())
