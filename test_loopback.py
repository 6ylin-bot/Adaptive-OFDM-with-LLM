"""Closed-loop simulation tests: TX frame -> channel -> RX pipeline.

The channel model mirrors the USRP scenario: the TX frame is delayed by a
random number of samples (so the first packet is not aligned to sample 0),
optionally frequency-shifted (CFO), then AWGN is added.

Noise power is defined relative to the *payload* time-domain power so the
nominal SNR equals the constellation SNR (the quantity the EVM measures).
"""
import numpy as np

from ofdm.ofdm_core import OFDMConfig
from ofdm.system import OfdmSystem


def _channel(sys, delay=997, cfo_hz=0.0, snr_db=None, rng=None):
    rng = rng or np.random.default_rng(0)
    tx = sys.refs["tx_frame"]
    rx = np.concatenate([np.zeros(delay, dtype=complex), tx])
    n = np.arange(rx.size)
    rx = rx * np.exp(1j * 2 * np.pi * cfo_hz * n / sys.cfg.sample_rate)
    if snr_db is not None:
        pay_pow = np.mean(
            np.abs(sys.refs["pay_wave"].reshape(-1, order="F") * sys.refs["norm_scale"]) ** 2
        )
        noise_pow = pay_pow / 10 ** (snr_db / 10.0)
        noise = (rng.standard_normal(rx.size) + 1j * rng.standard_normal(rx.size)) * np.sqrt(noise_pow / 2)
        rx = rx + noise
    return rx


def _evm_to_snr(evm):
    return 10.0 * np.log10(1.0 / ((evm / 100.0) ** 2 + 1e-12))


def test_clean_channel_locks_and_zero_ber():
    sys = OfdmSystem(OFDMConfig(fft_len=64, mod_order=4))
    sys.start()
    res = sys.process_frame(_channel(sys))
    assert res["lock"] is True
    assert res["ber"] == 0.0
    assert res["evm_raw"] < 1e-6
    # EVM -> SNR saturates at the 1e-12 floor (~120 dB)
    assert _evm_to_snr(res["evm_rms"]) > 100.0
    # payload rate formula: N_DSC * NumPaySym * Nb * Fs / pktLen / 1e6
    expected = (
        sys.cfg.n_data_subc * sys.cfg.num_pay_sym * sys.cfg.nb
        * sys.cfg.sample_rate / sys.refs["pkt_len"] / 1e6
    )
    assert abs(sys.receiver.payload_rate_mbps - expected) < 1e-12


def test_snr_tracking_and_ber_vs_snr():
    rng = np.random.default_rng(11)
    snrs = [12.0, 18.0, 24.0, 30.0]
    evm_snrs, bers = [], []
    for snr_db in snrs:
        sys = OfdmSystem(OFDMConfig(fft_len=64, mod_order=4))
        sys.start()
        res = sys.process_frame(_channel(sys, snr_db=snr_db, rng=rng))
        assert res["lock"] is True
        est = _evm_to_snr(res["evm_raw"])
        evm_snrs.append(est)
        bers.append(res["ber"])
        # single-training-symbol channel estimation adds ~2-3 dB noise
        # enhancement; accept a 4 dB tolerance band around nominal.
        assert est >= snr_db - 4.5, (snr_db, est)
        assert est <= snr_db + 3.0, (snr_db, est)
    # BER must be monotonically non-increasing with SNR (and 0 at high SNR)
    assert bers[0] >= bers[-1]
    assert bers[-1] == 0.0


def test_cfo_estimation_and_correction():
    for cfo_hz in (1500.0, -3500.0, 7000.0):
        sys = OfdmSystem(OFDMConfig(fft_len=64, mod_order=4))
        sys.start()
        res = sys.process_frame(_channel(sys, cfo_hz=cfo_hz, snr_db=25.0))
        assert res["lock"] is True
        # CFO estimate should be within ~1% of the true value
        assert abs(res["cfo_hz"] - cfo_hz) < 0.01 * abs(cfo_hz) + 20.0
        # after CFO correction the link is still clean enough for zero BER
        assert res["ber"] == 0.0


def test_multiple_fft_and_mod():
    rng = np.random.default_rng(5)
    # 64-QAM needs a higher SNR: the single-training-symbol channel estimate
    # costs ~3 dB, so at 34 dB nominal the effective SNR is ~31 dB.
    cases = ((64, 16, 30.0), (128, 64, 34.0), (256, 4, 30.0), (512, 16, 30.0))
    for fft_len, mod, snr_db in cases:
        sys = OfdmSystem(OFDMConfig(fft_len=fft_len, mod_order=mod))
        sys.start()
        res = sys.process_frame(_channel(sys, delay=777, snr_db=snr_db, rng=rng))
        assert res["lock"] is True, (fft_len, mod)
        assert res["ber"] < 1e-3, (fft_len, mod, res["ber"])


def test_seamless_modulation_switch():
    sys = OfdmSystem(OFDMConfig(fft_len=64, mod_order=4))
    sys.start()
    res = sys.process_frame(_channel(sys, snr_db=30.0))
    assert res["ber"] == 0.0
    old_preamble = sys.refs["preamble"].copy()
    old_pkt_len = sys.refs["pkt_len"]

    sys.switch_modulation(16)
    assert sys.cfg.mod_order == 16
    assert sys.refs["pkt_len"] == old_pkt_len  # structure unchanged
    np.testing.assert_array_equal(sys.refs["preamble"], old_preamble)  # preamble kept
    assert sys.refs["pay_int_ref"].dtype == np.int64
    # new frame still locks and is error-free at high SNR
    res = sys.process_frame(_channel(sys, snr_db=30.0))
    assert res["lock"] is True
    assert res["ber"] == 0.0
    # EVM stats were cleared on switch
    assert len(sys.receiver.evm_window) <= 1


def test_seamless_fft_change():
    sys = OfdmSystem(OFDMConfig(fft_len=64, mod_order=4))
    sys.start()
    assert sys.process_frame(_channel(sys, snr_db=30.0))["ber"] == 0.0

    changed = sys.update_ofdm_params(fft_len=128, tx_gain=12, rx_gain=14)
    assert changed is True
    assert sys.cfg.fft_len == 128
    assert sys.tx_gain == 12.0 and sys.rx_gain == 14.0
    res = sys.process_frame(_channel(sys, snr_db=30.0))
    assert res["lock"] is True
    assert res["ber"] == 0.0


def test_not_locked_when_noise_overwhelms():
    sys = OfdmSystem(OFDMConfig(fft_len=64, mod_order=4))
    sys.start()
    rng = np.random.default_rng(2)
    rx = rng.standard_normal(100000) + 1j * rng.standard_normal(100000)
    res = sys.process_frame(rx * 1e-3)  # pure noise, no signal
    assert res["lock"] is False
    assert np.isnan(res["snr_db"]) and np.isnan(res["ber"])
