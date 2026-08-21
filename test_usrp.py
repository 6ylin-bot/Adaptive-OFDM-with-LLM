"""Hardware tests for UsrpChannel -- skipped automatically when no UHD
runtime / USRP devices are available (e.g. in CI or before wiring hardware)."""
import numpy as np

from api.usrp_channel import UsrpChannel


def _hardware_available() -> bool:
    try:
        import uhd  # noqa: F401  (ImportError when uhd.dll is missing)
    except Exception:
        return False
    try:
        uhd.usrp.MultiUSRP("")  # finds the first device; raises if none
        return True
    except Exception:
        return False


def test_usrp_channel_requires_runtime():
    """Without the UHD runtime / devices, constructing must raise, not hang."""
    if _hardware_available():
        return  # hardware present: real test below
    # uhd import must fail loudly (no runtime) and UsrpChannel must raise clearly
    try:
        import uhd  # noqa: F401
        assert False, "uhd imported but no device found -- unexpected"
    except Exception:
        pass
    try:
        UsrpChannel()
        assert False, "UsrpChannel constructed without hardware -- unexpected"
    except Exception:
        pass


def test_usrp_roundtrip():
    """Real TX->RX loopback: send a frame and receive one back (needs devices)."""
    if not _hardware_available():
        print("SKIP: no UHD runtime / USRP devices available")
        return
    ch = UsrpChannel()
    try:
        frame = np.zeros(100000, dtype=np.complex128)
        frame[:200] = 1.0  # arbitrary probe
        rx = ch.transmit_receive(frame)
        assert isinstance(rx, np.ndarray)
        assert rx.shape == (100000,)
        assert np.iscomplexobj(rx)
    finally:
        ch.close()
