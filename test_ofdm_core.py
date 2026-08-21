"""Tests for the OFDM modulator / demodulator and frame construction."""
import numpy as np

from ofdm.ofdm_core import OFDMConfig, OfdmFrameBuilder, ofdm_modulate, ofdm_demodulate


def test_subcarrier_layout_fft64():
    cfg = OFDMConfig(fft_len=64)
    # GB = floor(64*0.08) = 5, DC null -> 64 - 2*5 - 1 = 53 data subcarriers
    assert cfg.n_data_subc == 53
    # MATLAB 1-based dataIndices = [(6:32), (34:59)] -> 0-based [5:32) + [33:59)
    expected = np.concatenate([np.arange(5, 32), np.arange(33, 59)])
    np.testing.assert_array_equal(cfg.data_indices, expected)
    assert cfg.cp_len == 8


def test_derived_sizes():
    for fft_len in (64, 128, 256, 512, 1024):
        cfg = OFDMConfig(fft_len=fft_len)
        assert cfg.cp_len == fft_len // 8
        gb = int(np.floor(fft_len * 0.08))
        assert cfg.n_data_subc == fft_len - 2 * gb - 1
        assert cfg.l_half == fft_len // 2


def test_modem_roundtrip_multiple_fft_and_mod():
    rng = np.random.default_rng(3)
    for fft_len in (64, 128, 256, 512):
        for mod in (4, 16, 64):
            cfg = OFDMConfig(fft_len=fft_len, mod_order=mod)
            ns = 10
            grid = qammod_fill(rng, cfg, ns)
            wave = ofdm_modulate(grid, cfg)
            assert wave.shape == (cfg.fft_len + cfg.cp_len, ns)
            back = ofdm_demodulate(wave.reshape(-1, order="F"), cfg, ns)
            np.testing.assert_allclose(back, grid, atol=1e-9)


def qammod_fill(rng, cfg, ns):
    from ofdm.qam import qammod

    return qammod(rng.integers(0, cfg.mod_order, size=cfg.n_data_subc * ns),
                  cfg.mod_order).reshape(cfg.n_data_subc, ns)


def test_frame_structure():
    cfg = OFDMConfig(fft_len=64, mod_order=4)
    b = OfdmFrameBuilder(cfg)
    f = b.build()
    assert f["tx_frame"].shape == (cfg.frame_len,)
    assert f["pkt_len"] == f["packet"].size
    # packet = preamble(2L) + tr(N+CP) + pay(10*(N+CP)) + gap
    expected_len = 2 * cfg.l_half + (cfg.fft_len + cfg.cp_len) * (1 + cfg.num_pay_sym) + cfg.gap_len
    assert f["pkt_len"] == expected_len
    # whole packet normalised to peak 0.7
    assert abs(np.max(np.abs(f["packet"])) - 0.7) < 1e-9
    # preamble peak 0.9 (before packet normalisation we store it raw)
    assert abs(np.max(np.abs(f["preamble"])) - 0.9) < 1e-9
    # tx_frame is the packet repeated and truncated
    np.testing.assert_allclose(f["tx_frame"][: f["pkt_len"]], f["packet"], atol=1e-12)


def test_frame_repeat_consistency():
    cfg = OFDMConfig(fft_len=64)
    b = OfdmFrameBuilder(cfg)
    f = b.build()
    pkt = f["packet"]
    # every full packet in the frame equals the reference packet
    for off in range(0, cfg.frame_len - f["pkt_len"], f["pkt_len"]):
        np.testing.assert_allclose(f["tx_frame"][off: off + f["pkt_len"]], pkt, atol=1e-12)
