import pytest


@pytest.fixture(autouse=True)
def identity_joint_zero_offset(monkeypatch):
    """JOINT_ZERO_OFFSET_RAD is per-device hardware calibration (constants.py): wire/servo contract tests run with
    the identity mapping.  test_zero_offset.py patches its own offsets.  (The accelerometer calibration is a
    per-device file that tests do not create, so the runtime starts uncalibrated: offset 0 / scale 1.)"""
    import mozi.wire as wire
    monkeypatch.setattr(wire, "ZERO_OFFSET", (0.0,) * wire.COUNT)
    monkeypatch.setattr(wire, "HOST_SIGN", (1.0,) * wire.COUNT)


@pytest.fixture(autouse=True)
def separate_imu_stream(monkeypatch, request):
    """Most tests inject IMU samples with receive_imu (legacy separate stream) next to synthetic state packets
    whose IMU fields are placeholders; they run with IMU_FROM_STATE off.  Tests marked imu_from_state exercise
    the current firmware path (IMU taken from the state packet)."""
    import mozi.runtime as runtime
    monkeypatch.setattr(runtime, "IMU_FROM_STATE", request.node.get_closest_marker("imu_from_state") is not None)


@pytest.fixture(autouse=True)
def walk_only_unless_walk_getup(monkeypatch, request):
    """The factory default walk is the walk + get-up policy (constants.WALK_GETUP_MODEL_FILE).  Walk-only behaviour
    tests (attitude stop, target margins, arm envelope) run with the walk-only policy; tests marked walk_getup use
    the factory walk + get-up model."""
    if request.node.get_closest_marker("walk_getup") is None:
        import mozi.moves.walk as walk
        monkeypatch.setattr(walk, "WALK_GETUP_MODEL_FILE", None)
