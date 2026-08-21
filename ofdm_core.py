"""OFDM modulation / demodulation and frame construction.

1:1 port of the OFDM signal chain used by the MATLAB App
(``RIS_USRP09_english_version_bitrate.m``):

  * ``comm.OFDMModulator`` / ``comm.OFDMDemodulator`` equivalents with
    FFTLength, CyclicPrefixLength = FFTLen/8,
    NumGuardBandCarriers = [floor(FFTLen*0.08) floor(FFTLen*0.08)],
    InsertDCNull = true, PilotInputPort = false.
  * Frame structure: [preamble; training symbol; 10 payload symbols; gap],
    whole packet normalised to peak 0.7, preamble normalised to peak 0.9,
    then repeated to fill ``FrameLen = 100000`` samples.

Subcarrier mapping (0-based FFT bins, matching MATLAB 1-based indices):
  dataIndices (MATLAB 1-based) = [(GB+1 : N/2), (N/2+2 : N-GB)]
  => 0-based bins             = [GB : N/2-1]  +  [N/2+1 : N-GB-1]
The first group is positive frequencies, the second group negative
(wraparound) frequencies; the DC bin and both guard bands are nulled.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .qam import qammod

__all__ = [
    "OFDMConfig",
    "ofdm_modulate",
    "ofdm_demodulate",
    "OfdmFrameBuilder",
]


@dataclass
class OFDMConfig:
    """Holds every OFDM / system parameter used by the MATLAB App."""

    fft_len: int = 64
    mod_order: int = 4
    num_pay_sym: int = 10
    sample_rate: float = 1e6
    frame_len: int = 100000
    gap_len: int = 1000
    seed: int = 123
    peak_packet: float = 0.7
    peak_preamble: float = 0.9

    # Derived (computed in __post_init__)
    cp_len: int = field(init=False)
    guard_band: np.ndarray = field(init=False)   # [GB_left, GB_right]
    n_data_subc: int = field(init=False)
    data_indices: np.ndarray = field(init=False)  # App formula: CIR placement (0-based)
    mod_indices: np.ndarray = field(init=False)   # actual OFDM subcarrier map (0-based)
    l_half: int = field(init=False)               # FFTLen / 2 (preamble half)
    nb: int = field(init=False)                   # log2(mod_order)

    def __post_init__(self) -> None:
        self.cp_len = int(self.fft_len / 8)
        gb = int(np.floor(self.fft_len * 0.08))
        self.guard_band = np.array([gb, gb], dtype=np.int64)
        self.n_data_subc = self.fft_len - 2 * gb - 1
        # 0-based FFT bin indices: positive frequencies then negative ones.
        self.data_indices = np.concatenate(
            [
                np.arange(gb, self.fft_len // 2),
                np.arange(self.fft_len // 2 + 1, self.fft_len - gb),
            ]
        ).astype(np.int64)
        self.l_half = self.fft_len // 2
        self.nb = int(round(np.log2(self.mod_order)))
        # Actual OFDM subcarrier mapping (verified against MATLAB R2025b
        # comm.OFDMModulator by single-impulse probing): the first
        # N/2-GB data symbols occupy the negative-frequency bins (from the
        # most negative up to just below DC), the remaining N/2-GB-1 occupy
        # the positive-frequency bins (from +1 up to N/2-GB).
        self.mod_indices = np.concatenate(
            [
                np.arange(self.fft_len // 2 + gb, self.fft_len),   # negative
                np.arange(1, self.fft_len // 2 - gb),              # positive
            ]
        ).astype(np.int64)

    @property
    def symbol_len(self) -> int:
        """Time-domain length of one OFDM symbol incl. cyclic prefix."""
        return self.fft_len + self.cp_len

    @property
    def tr_len(self) -> int:
        """Number of time samples in the (1-symbol) training waveform."""
        return self.symbol_len * 1

    @property
    def pay_len(self) -> int:
        """Number of time samples in the payload waveform (NumPaySym symbols)."""
        return self.symbol_len * self.num_pay_sym


def ofdm_modulate(grid: np.ndarray, cfg: OFDMConfig) -> np.ndarray:
    """OFDM modulate a data grid (N_DSC x NumSym) -> (N+CP) x NumSym.

    Mirrors ``comm.OFDMModulator(..., NumSymbols=...)`` called on a
    ``DataInputSize``-shaped grid: map data onto subcarriers, IFFT each
    column, prepend the cyclic prefix.
    """
    grid = np.asarray(grid, dtype=np.complex128)
    n_sym = grid.shape[1]
    freq_grid = np.zeros((cfg.fft_len, n_sym), dtype=np.complex128)
    freq_grid[cfg.mod_indices, :] = grid
    time_sym = np.fft.ifft(freq_grid, axis=0)
    return np.vstack([time_sym[-cfg.cp_len:], time_sym])


def ofdm_demodulate(vec: np.ndarray, cfg: OFDMConfig, num_sym: int) -> np.ndarray:
    """OFDM demodulate a time vector -> data grid (N_DSC x NumSym).

    Mirrors ``comm.OFDMDemodulator``: reshape the (column-major) time vector
    into symbols, drop the cyclic prefix, FFT each column, pick data bins.
    """
    vec = np.asarray(vec, dtype=np.complex128).reshape(-1)
    expected = cfg.symbol_len * num_sym
    if vec.size != expected:
        raise ValueError(
            f"OFDM demod input length {vec.size} != {expected} "
            f"(symbol_len={cfg.symbol_len} x num_sym={num_sym})"
        )
    mat = vec.reshape(num_sym, cfg.symbol_len)  # rows = symbols
    freq = np.fft.fft(mat[:, cfg.cp_len : cfg.cp_len + cfg.fft_len], axis=1)
    return freq[:, cfg.mod_indices].T  # (N_DSC, NumSym)


class OfdmFrameBuilder:
    """Builds the transmit frame exactly like the MATLAB App.

    The builder is re-runnable: each call regenerates the random preamble /
    training / payload with a fresh ``default_rng(cfg.seed)``, matching the
    MATLAB ``rng(123)`` reset at the start of every monitoring session.
    """

    def __init__(self, cfg: OFDMConfig):
        self.cfg = cfg
        self.rng = np.random.default_rng(cfg.seed)

    # -- transmit references ------------------------------------------------
    def make_preamble(self, mod_order: int | None = None) -> np.ndarray:
        """[2*L] preamble: two repeated random QAM halves, peak-normalised 0.9."""
        cfg = self.cfg
        m = cfg.mod_order if mod_order is None else mod_order
        pre_half = qammod(self.rng.integers(0, m, size=cfg.l_half), m,
                          unit_average_power=True)
        preamble = np.concatenate([pre_half, pre_half])
        return preamble / (np.max(np.abs(preamble)) + 1e-12) * cfg.peak_preamble

    def make_training_grid(self, mod_order: int | None = None) -> np.ndarray:
        """(N_DSC, 1) random QAM training grid."""
        cfg = self.cfg
        m = cfg.mod_order if mod_order is None else mod_order
        return qammod(self.rng.integers(0, m, size=cfg.n_data_subc), m,
                      unit_average_power=True).reshape(cfg.n_data_subc, 1)

    def make_payload(self, mod_order: int | None = None):
        """Random payload: returns (pay_int (N_DSC*NumPaySym,), pay_grid (N_DSC, NumPaySym))."""
        cfg = self.cfg
        m = cfg.mod_order if mod_order is None else mod_order
        pay_int = self.rng.integers(0, m, size=cfg.n_data_subc * cfg.num_pay_sym)
        # MATLAB reshape() fills column-major: symbol j occupies pay_int[j*N_DSC : ...]
        pay_grid = qammod(pay_int, m, unit_average_power=True).reshape(
            cfg.n_data_subc, cfg.num_pay_sym, order="F"
        )
        return pay_int, pay_grid

    # -- full frame ----------------------------------------------------------
    def build(self, mod_order: int | None = None, normalize: bool = True):
        """Build the full transmit frame and all transmit-side references.

        Random symbols are drawn from the builder RNG (``default_rng(seed)``,
        MATLAB ``rng(123)``).  To rebuild a frame from externally-supplied
        random integers (cross-language golden-vector testing), use
        :meth:`build_from_ints`.
        """
        cfg = self.cfg
        m = cfg.mod_order if mod_order is None else mod_order
        pre_int = self.rng.integers(0, m, size=cfg.l_half)
        tr_int = self.rng.integers(0, m, size=cfg.n_data_subc)
        pay_int = self.rng.integers(0, m, size=cfg.n_data_subc * cfg.num_pay_sym)
        return self.build_from_ints(pre_int, tr_int, pay_int,
                                    mod_order=m, normalize=normalize)

    def build_from_ints(self, pre_int, tr_int, pay_int,
                        mod_order: int | None = None, normalize: bool = True) -> dict:
        """Build the frame from externally-supplied symbol integers.

        This is the cross-language entry point: the MATLAB reference script
        exports the random integers it drew with ``rng(123)``, and this method
        rebuilds the *identical* frame from those integers (no PRNG involved),
        so MATLAB vs Python can be compared exactly.

        Returns the same dict as :meth:`build` plus ``pre_int`` / ``tr_int``.
        """
        cfg = self.cfg
        m = cfg.mod_order if mod_order is None else mod_order
        pre_int = np.asarray(pre_int, dtype=np.int64).reshape(-1)
        tr_int = np.asarray(tr_int, dtype=np.int64).reshape(-1)
        pay_int = np.asarray(pay_int, dtype=np.int64).reshape(-1)
        if pre_int.size != cfg.l_half:
            raise ValueError(f"pre_int size {pre_int.size} != L={cfg.l_half}")
        if tr_int.size != cfg.n_data_subc:
            raise ValueError(f"tr_int size {tr_int.size} != N_DSC={cfg.n_data_subc}")
        if pay_int.size != cfg.n_data_subc * cfg.num_pay_sym:
            raise ValueError(
                f"pay_int size {pay_int.size} != N_DSC*NumPaySym={cfg.n_data_subc * cfg.num_pay_sym}"
            )

        pre_half = qammod(pre_int, m, unit_average_power=True)
        preamble = np.concatenate([pre_half, pre_half])
        preamble = preamble / (np.max(np.abs(preamble)) + 1e-12) * cfg.peak_preamble
        tr_grid = qammod(tr_int, m, unit_average_power=True).reshape(
            cfg.n_data_subc, 1, order="F"
        )
        # MATLAB reshape() fills column-major: symbol j occupies pay_int[j*N_DSC : ...]
        pay_grid = qammod(pay_int, m, unit_average_power=True).reshape(
            cfg.n_data_subc, cfg.num_pay_sym, order="F"
        )

        tr_wave = ofdm_modulate(tr_grid, cfg)                 # (N+CP, 1)
        pay_wave = ofdm_modulate(pay_grid, cfg)               # (N+CP, NumPaySym)

        # MATLAB stores the [N+CP, NumSym] waveform column-major, i.e. all
        # time samples of symbol 0 first, then symbol 1, ... (order='F').
        packet = np.concatenate(
            [preamble, tr_wave.reshape(-1, order='F'), pay_wave.reshape(-1, order='F'),
             np.zeros(cfg.gap_len, dtype=np.complex128)]
        )
        pkt_len = packet.size
        norm_scale = 1.0
        if normalize:
            norm_scale = cfg.peak_packet / (np.max(np.abs(packet)) + 1e-12)
            packet = packet * norm_scale

        reps = int(np.ceil(cfg.frame_len / pkt_len))
        tx_frame = np.tile(packet, reps)[: cfg.frame_len]

        return {
            "preamble": preamble,
            "pre_int": pre_int,
            "tr_int": tr_int,
            "tr_grid": tr_grid,
            "pay_int_ref": pay_int.reshape(-1),
            "pay_grid": pay_grid,
            "tr_wave": tr_wave,
            "pay_wave": pay_wave,
            "packet": packet,
            "pkt_len": pkt_len,
            "norm_scale": norm_scale,
            "tr_len": tr_wave.size,
            "pay_len": pay_wave.size,
            "tx_frame": tx_frame,
        }
