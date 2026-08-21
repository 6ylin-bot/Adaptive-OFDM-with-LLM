"""Receive-side OFDM processing: a 1:1 port of the MATLAB App's frame loop.

Ports the per-frame processing in ``RIS_USRP09_english_version_bitrate.m``
(inner monitoring loop): received power / PAPR, smoothed spectrum, frame
synchronisation via sliding correlation with the preamble, CFO estimation
and correction, channel estimation / CFR / CIR, zero-forcing equalisation,
per-symbol phase-drift compensation, EVM (moving average), EVM-derived SNR,
and BER against the known payload reference.

Stateful smoothing (power, spectrum, EVM window, SNR) is kept inside the
receiver so behaviour matches the MATLAB App across consecutive frames.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .dsp_utils import hann_periodic, lfilter, polyfit1
from .ofdm_core import OFDMConfig, ofdm_demodulate
from .qam import de2bi, qamdemod

__all__ = ["OfdmReceiver", "compute_evm_rms", "process_frame"]

# --- constants copied from the MATLAB App ---
HISTORY_LEN = 200      # length of pwr_buf / evm_buf
NFFT_SPEC = 4096       # spectrum FFT size
ALPHA_PWR = 0.85       # received power smoothing
ALPHA_SNR = 0.8        # SNR smoothing
MA_LEN = 50            # EVM moving-average window
EVM_MAX_THRESHOLD = 40 # EVM samples above this are discarded (%)
CMAX_LOCK_THRESHOLD = 0.5


def compute_evm_rms(rx_sym: np.ndarray, tx_sym: np.ndarray) -> float:
    """RMS EVM in %, replicating the MATLAB App's ``comm.EVM`` call exactly.

    The App calls ``evmObj(rxSym, txSym)`` -- note the documented comm.EVM
    syntax is ``evm(refSym, rxSym)``, so the arguments are *swapped* and the
    RMS EVM is normalised by the power of the first argument (the received
    symbols), not the transmitted reference:

        EVM = sqrt(mean(|rx - tx|^2) / mean(|rx|^2)) * 100

    (Verified against MATLAB R2025b: for the noisy scenario this yields
    3.922006 exactly, whereas normalising by the reference gives 3.936820.)
    """
    rx_sym = np.asarray(rx_sym, dtype=np.complex128).reshape(-1)
    tx_sym = np.asarray(tx_sym, dtype=np.complex128).reshape(-1)
    err_pow = np.mean(np.abs(rx_sym - tx_sym) ** 2)
    meas_pow = np.mean(np.abs(rx_sym) ** 2)
    return float(np.sqrt(err_pow / meas_pow) * 100.0)


def _evm_to_snr_db(evm_rms: float) -> float:
    """Equivalent SNR from EVM (MATLAB: 10*log10(1/((EVM/100)^2 + 1e-12)))."""
    return float(10.0 * np.log10(1.0 / ((evm_rms / 100.0) ** 2 + 1e-12)))


@dataclass
class OfdmReceiver:
    """Stateful OFDM receiver mirroring the MATLAB App's monitoring loop.

    Parameters
    ----------
    cfg : OFDMConfig
        System configuration (FFT length, modulation, frame sizes...).
    refs : dict
        Transmit-side references returned by ``OfdmFrameBuilder.build()``:
        preamble, tr_grid, pay_grid, pay_int_ref, pkt_len, tr_len, pay_len.
    payload_rate_mbps : float
        Nominal payload rate (bits/symbols * symbols * bits * Fs / pktLen).
    """

    cfg: OFDMConfig
    refs: dict
    payload_rate_mbps: float

    # smoothing / history state
    pwr_buf: np.ndarray = field(init=False)
    evm_buf: np.ndarray = field(init=False)
    spec_lock_smooth: np.ndarray = field(init=False)
    evm_window: list = field(init=False)
    p_smooth: float = field(init=False, default=np.nan)
    snr_smooth: float = field(init=False, default=np.nan)
    ui_cnt: int = field(init=False, default=0)

    # published metrics (only updated when a frame locks)
    current_snr: float = field(init=False, default=np.nan)
    current_evm: float = field(init=False, default=np.nan)
    current_ber: float = field(init=False, default=np.nan)
    current_goodput_mbps: float = field(init=False, default=np.nan)

    # last-frame intermediates (exposed for cross-language verification)
    _last_phi_vec: np.ndarray = field(init=False, default=None)
    _last_p_phi: np.ndarray = field(init=False, default=None)
    _last_h_est: np.ndarray = field(init=False, default=None)

    def __post_init__(self) -> None:
        self.reset_history()

    def reset_history(self) -> None:
        """Clear smoothing buffers (called on Start and on reconfiguration)."""
        self.pwr_buf = np.full(HISTORY_LEN, np.nan)
        self.evm_buf = np.full(HISTORY_LEN, np.nan)
        self.spec_lock_smooth = np.empty(0)
        self.evm_window = []
        self.p_smooth = np.nan
        # NOTE: snr_smooth is intentionally NOT reset on mod/FFT change,
        # matching the MATLAB App (only evm_window/evm_buf are cleared).
        self.ui_cnt = 0

    def reset_evm_stats(self) -> None:
        """Clear only the EVM statistics (MATLAB does this on mod switch)."""
        self.evm_window = []
        self.evm_buf = np.full_like(self.evm_buf, np.nan)

    def process_frame(self, r_valid: np.ndarray) -> dict:
        """Process one received frame (len samples) and return metrics.

        This is the 1:1 port of the MATLAB inner loop body (lines 362-431 of
        the extracted source).  ``r_valid`` must be a 1-D complex array.
        """
        cfg = self.cfg
        refs = self.refs
        r_valid = np.asarray(r_valid, dtype=np.complex128).reshape(-1)
        length = r_valid.size
        self.ui_cnt += 1

        # ---- received power / PAPR -------------------------------------
        p_watt = float(np.mean(np.abs(r_valid) ** 2) + 1e-15)
        p_db_inst = float(10.0 * np.log10(p_watt))
        papr_db = float(10.0 * np.log10(np.max(np.abs(r_valid) ** 2) / p_watt))
        if np.isnan(self.p_smooth):
            self.p_smooth = p_db_inst
        else:
            self.p_smooth = ALPHA_PWR * self.p_smooth + (1 - ALPHA_PWR) * p_db_inst
        self.pwr_buf = np.concatenate([self.pwr_buf[1:], [self.p_smooth]])

        # ---- spectrum (fixed 4096-point, Hann periodic) ----------------
        x_spec = r_valid[max(0, length - NFFT_SPEC):]
        if x_spec.size < NFFT_SPEC:
            x_spec = np.concatenate([x_spec, np.zeros(NFFT_SPEC - x_spec.size, dtype=complex)])
        x_spec = x_spec[-NFFT_SPEC:]
        x_win = x_spec * hann_periodic(NFFT_SPEC)
        x_raw = np.fft.fftshift(np.fft.fft(x_win, NFFT_SPEC))
        spec_db_raw = 20.0 * np.log10(np.abs(x_raw) / NFFT_SPEC + 1e-12)
        if self.spec_lock_smooth.size == 0:
            self.spec_lock_smooth = spec_db_raw
        else:
            self.spec_lock_smooth = 0.2 * self.spec_lock_smooth + 0.8 * spec_db_raw

        # ---- frame synchronisation -------------------------------------
        preamble = refs["preamble"]
        corr = np.abs(lfilter(np.conj(preamble[::-1]), r_valid))
        idx = int(np.argmax(corr))
        cmax = float(corr[idx])

        exact_start = idx - preamble.size + 1
        cp_backoff = int(np.floor(cfg.cp_len / 4))
        start_idx = exact_start - cp_backoff

        # ---- default "not locked" outputs ------------------------------
        result = {
            "lock": False,
            "cmax": cmax,
            "start_idx": start_idx,
            "p_db_inst": p_db_inst,
            "pwr_smooth": self.p_smooth,
            "papr_db": papr_db,
            "spec_db": self.spec_lock_smooth.copy(),
            "cfo_hz": np.nan,
            "phase_drift_rate": np.nan,
            "mag_cfr": np.nan,
            "mag_cir": np.nan,
            "evm_raw": np.nan,
            "evm_rms": np.nan,
            "snr_db": np.nan,
            "ber": np.nan,
            "rx_sym": np.nan,
        }

        pkt_len = refs["pkt_len"]
        gap_len = cfg.gap_len
        if (
            start_idx >= 0
            and (start_idx + pkt_len - gap_len) <= length
            and cmax > CMAX_LOCK_THRESHOLD
        ):
            r_pkt = r_valid[start_idx: start_idx + pkt_len - gap_len]

            # ---- CFO estimation / correction ---------------------------
            l_half = cfg.l_half
            cfo_hz = float(
                np.angle(
                    np.sum(np.conj(r_pkt[:l_half]) * r_pkt[l_half: 2 * l_half])
                )
                * cfg.sample_rate
                / (2.0 * np.pi * l_half)
            )
            n = np.arange(r_pkt.size)
            r_pkt = r_pkt * np.exp(-1j * 2.0 * np.pi * cfo_hz * n / cfg.sample_rate)

            # ---- demodulate training + payload -------------------------
            off = preamble.size
            tr_len = refs["tr_len"]
            pay_len = refs["pay_len"]
            y_tr = ofdm_demodulate(r_pkt[off: off + tr_len], cfg, 1)
            y_pay = ofdm_demodulate(
                r_pkt[off + tr_len: off + tr_len + pay_len], cfg, cfg.num_pay_sym
            )

            # ---- channel estimation (zero-forcing on training symbol) ---
            h_est = y_tr / (refs["tr_grid"] + 1e-12)
            mag_cfr = 20.0 * np.log10(np.abs(h_est) + 1e-12)

            h_full = np.zeros(cfg.fft_len, dtype=np.complex128)
            h_full[cfg.data_indices] = h_est.reshape(-1)
            mag_cir = np.abs(np.fft.ifft(h_full))
            self._last_h_est = h_est.copy()

            # ---- equalisation + per-symbol phase-drift compensation -----
            y_eq = y_pay / (h_est + 1e-12)
            phi_vec = np.unwrap(
                np.angle(np.mean(np.conj(refs["pay_grid"]) * y_eq, axis=0))
            )
            sym_idx = np.arange(1, cfg.num_pay_sym + 1, dtype=np.float64)
            p_phi = polyfit1(sym_idx, phi_vec)
            phi_fit = np.polyval(p_phi, sym_idx)
            phase_drift_rate = float(p_phi[0])
            self._last_phi_vec = phi_vec.copy()
            self._last_p_phi = p_phi.copy()
            y_eq = y_eq * np.exp(-1j * phi_fit)[None, :]

            # MATLAB yEq(:) / txPayGrid(:) flatten column-major (symbol-major):
            # symbol 0's subcarriers, then symbol 1's, ... (== pay_int order).
            rx_sym = y_eq.reshape(-1, order="F")
            tx_sym = refs["pay_grid"].reshape(-1, order="F")

            # ---- EVM (moving average, threshold 40%) --------------------
            evm_raw = compute_evm_rms(rx_sym, tx_sym)
            if np.isfinite(evm_raw) and evm_raw < EVM_MAX_THRESHOLD:
                self.evm_window.append(evm_raw)
                if len(self.evm_window) > MA_LEN:
                    self.evm_window.pop(0)
            evm_rms = float(np.mean(self.evm_window)) if self.evm_window else np.nan

            snr_db = _evm_to_snr_db(evm_rms)
            self.evm_buf = np.concatenate([self.evm_buf[1:], [evm_rms]])

            # ---- BER against the known payload reference ----------------
            rx_bits = de2bi(qamdemod(rx_sym, cfg.mod_order, unit_average_power=True),
                            cfg.nb, left_msb=True)
            tx_bits = de2bi(refs["pay_int_ref"], cfg.nb, left_msb=True)
            ber = float(np.mean(rx_bits != tx_bits))

            # ---- publish state ------------------------------------------
            if np.isnan(self.snr_smooth):
                self.snr_smooth = snr_db
            else:
                self.snr_smooth = ALPHA_SNR * self.snr_smooth + (1 - ALPHA_SNR) * snr_db
            self.current_snr = self.snr_smooth
            self.current_evm = evm_rms
            self.current_ber = ber
            self.current_goodput_mbps = self.payload_rate_mbps * max(0.0, 1.0 - ber)

            result.update(
                {
                    "lock": True,
                    "cfo_hz": cfo_hz,
                    "phase_drift_rate": phase_drift_rate,
                    "mag_cfr": mag_cfr.reshape(-1),
                    "mag_cir": mag_cir.reshape(-1),
                    "evm_raw": evm_raw,
                    "evm_rms": evm_rms,
                    "snr_db": snr_db,
                    "ber": ber,
                    "rx_sym": rx_sym,
                }
            )
        else:
            # not locked: EVM buffer keeps the last known good window mean
            if self.evm_window:
                self.evm_buf = np.concatenate([self.evm_buf[1:], [np.mean(self.evm_window)]])
            else:
                self.evm_buf = np.concatenate([self.evm_buf[1:], [np.nan]])

        return result


def process_frame(cfg: OFDMConfig, refs: dict, r_valid: np.ndarray,
                  payload_rate_mbps: float) -> dict:
    """One-shot convenience wrapper around :class:`OfdmReceiver`."""
    rx = OfdmReceiver(cfg, refs, payload_rate_mbps)
    return rx.process_frame(r_valid)
