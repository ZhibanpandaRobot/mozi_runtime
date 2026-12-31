import math
import pytest

from mozi import wire


def test_device_mode_names_preserve_v2_wire_values():
    """Device terminology must encode identically to legacy v2 mode names."""
    assert (wire.DISARM, wire.ARM, wire.TIMED_TARGET, wire.HOLD, wire.MAINTENANCE) == (0, 1, 2, 3, 4)
    assert wire.POLICY == wire.TIMED_TARGET
    assert wire.CALIBRATE == wire.MAINTENANCE
    targets = [0.0] * wire.COUNT
    for current, legacy in ((wire.TIMED_TARGET, wire.POLICY), (wire.MAINTENANCE, wire.CALIBRATE)):
        assert wire.encode_command(1, 2, current, targets, 125) == wire.encode_command(1, 2, legacy, targets, 125)


def state_packet(sequence=1, sample_us=10000, flags=37, mask=wire.ALL_MASK):
    return wire.STATE.pack(b"MZS3", 3, flags, 0, sequence, sample_us, sample_us,
                           0, mask, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, *([0.0] * (2 * wire.COUNT)))


def test_abi_sizes():
    assert (wire.STATE.size, wire.COMMAND.size, wire.IMU.size, wire.SERVICE.size) == (220, 92, 32, 16)
    feedback = wire.decode_state(state_packet())
    assert len(feedback.positions) == 19
    assert feedback.acc == (0, 0, 1)
    assert feedback.mask == wire.ALL_MASK


def test_degraded_state_requires_matching_mask_flags_and_age():
    values = list(wire.STATE.unpack(state_packet(mask=wire.ALL_MASK ^ 1)))
    values[2] |= wire.ENABLED | wire.FEEDBACK_DEGRADED
    values[3] = 12
    decoded = wire.decode_state(wire.STATE.pack(*values))
    assert decoded.degraded_age_ms == 12 and decoded.mask == wire.ALL_MASK ^ 1
    values[8] = wire.ALL_MASK ^ 0x1f
    assert wire.decode_state(wire.STATE.pack(*values)).mask == values[8]
    for flags, age, mask in ((values[2], 0, values[8]),
                             (values[2] | wire.FAULT, 12, values[8]),
                             (values[2] & ~wire.ENABLED, 12, values[8]),
                             (values[2], 12, wire.ALL_MASK),
                             (values[2] & ~wire.FEEDBACK_DEGRADED, 12, values[8])):
        invalid = values.copy()
        invalid[2], invalid[3], invalid[8] = flags, age, mask
        with pytest.raises(ValueError):
            wire.decode_state(wire.STATE.pack(*invalid))


def test_servo_diagnostic_ring_order_and_validation():
    count = wire.SERVO_HISTORY_SIZE + 2
    header = wire.SERVO_DIAGNOSTIC_HEADER.pack(b"MZF1", count, 3, *range(7))
    cycles = [wire.SERVO_DIAGNOSTIC_CYCLE.pack(index, index * 10, 6000,
              wire.ALL_MASK ^ (1 if index == 2 else 0)) for index in range(wire.SERVO_HISTORY_SIZE)]
    payload = header + b"".join(cycles)
    result = wire.decode_servo_diagnostic(payload)
    assert result["fault_count"] == 3 and result["counters"]["checksum_errors"] == 1
    assert result["cycles"][0]["sequence"] == 2
    assert result["cycles"][0]["offline_ids"] == [12]
    assert result["cycles"][-1]["sequence"] == 1
    with pytest.raises(ValueError):
        wire.decode_servo_diagnostic(payload[:-1])
    with pytest.raises(ValueError):
        wire.decode_servo_diagnostic(b"bad!" + payload[4:])


def test_servo_missing_runs_recovery_multiple_ids_gaps_and_sequence_wrap():
    sequences = [0xFFFFFFFE, 0xFFFFFFFF, 0, 1, 3, 4]
    masks = [wire.ALL_MASK, wire.ALL_MASK ^ 1, wire.ALL_MASK ^ 3,
             wire.ALL_MASK ^ 2, wire.ALL_MASK ^ 2, wire.ALL_MASK]
    records = [wire.SERVO_DIAGNOSTIC_CYCLE.pack(seq, 0, 0, mask)
               for seq, mask in zip(sequences, masks)]
    records += [bytes(wire.SERVO_DIAGNOSTIC_CYCLE.size)] * (wire.SERVO_HISTORY_SIZE - len(records))
    header = wire.SERVO_DIAGNOSTIC_HEADER.pack(b"MZF1", len(sequences), 1, *([0] * 7))
    runs = wire.decode_servo_diagnostic(header + b"".join(records))["missing_runs"]
    assert runs == [
        {"id": 12, "first_sequence": 0xFFFFFFFF, "last_sequence": 0, "cycles": 2, "recovered_sequence": 1},
        {"id": 11, "first_sequence": 0, "last_sequence": 1, "cycles": 2, "recovered_sequence": None},
        {"id": 11, "first_sequence": 3, "last_sequence": 3, "cycles": 1, "recovered_sequence": 4},
    ]


@pytest.mark.parametrize("payload", [b"", bytes(368), bytes(216), state_packet(mask=1 << 20)])
def test_bad_state(payload):
    with pytest.raises(ValueError):
        wire.decode_state(payload)


def test_command_rejects_nonfinite():
    with pytest.raises(ValueError):
        wire.encode_command(1, 0, wire.ARM, [math.nan] * wire.COUNT, 400)
    with pytest.raises(ValueError):
        wire.encode_service(1, wire.ZERO, True)


def test_sequence_wrap():
    assert wire.newer(0, 0xFFFFFFFF)
    assert not wire.newer(1, 1)
    assert not wire.newer(0xFFFFFFFF, 0)


def test_previous_hardware_protocol_is_rejected():
    old = bytearray(state_packet())
    old[:5] = b"MZS1\x01"
    with pytest.raises(ValueError):
        wire.decode_state(old)
    with pytest.raises(ValueError):
        wire.decode_reply(wire.REPLY.pack(b"MZA1", 1, 0, 0, 0, 0))
    assert wire.encode_command(1, 0, wire.DISARM, [0] * wire.COUNT, 400)[:4] == b"MZC2"
    assert wire.encode_service(1, wire.ZERO, 0)[:4] == b"MZV2"


def test_mcu_trace_decodes_exact_raw_values_and_rejects_bad_packets():
    from mozi import wire
    count = wire.COUNT
    data = wire.TRACE.pack(b"MZT1", 7, 10, 20, 30, 3,
                           *([0.25] * count), *range(4 * count))
    trace = wire.decode_trace(data)
    assert trace["command_sequence"] == 7 and trace["mask"] == 3
    assert trace["targets_rad"] == [0.25] * count
    assert trace["goal_raw"] == list(range(count))
    assert trace["load_raw"] == list(range(3 * count, 4 * count))
    with pytest.raises(ValueError):
        wire.decode_trace(data[:-1])
    with pytest.raises(ValueError):
        wire.decode_trace(b"bad!" + data[4:])


def test_gain_service_value_round_trip():
    assert wire.decode_gains(wire.REPLY.unpack(wire.REPLY.pack(
        wire.REPLY_MAGIC, 1, wire.GAINS_READ, 0, 0, -0x7F00_0000 + (32 | 30 << 8 | 5 << 16)))[-1]) == {
        "eeprom_p": 32, "eeprom_d": 30, "live_p": 5, "live_d": 0x81}
    assert wire.encode_gains(5, 20) == 5 | 20 << 8
    assert wire.SERVICE.unpack(wire.encode_service(2, wire.GAINS_WRITE, 4, wire.encode_gains(5, 20)))[-1] == 5 | 20 << 8
    for operation, value in ((wire.READ, 5), (wire.GAINS_READ, 1), (wire.GAINS_WRITE, 0x10005),
                             (wire.GAINS_WRITE, 20 << 8), (wire.GAINS_WRITE, -1)):
        with pytest.raises(ValueError):
            wire.encode_service(1, operation, 0, value)


def test_reset_service_and_scan_error_status_round_trip():
    packed = wire.encode_service(2, wire.RESET_SERVO, 0, 1)
    assert wire.RESET_SERVO == 9 and wire.RESET_SERVO in wire.OPERATIONS
    assert wire.SERVICE.unpack(packed)[2:] == (wire.RESET_SERVO, 0, 0, 1)
    for value in (254, -1):
        with pytest.raises(ValueError):
            wire.encode_service(1, wire.RESET_SERVO, 0, value)
    decoded = wire.decode_scan(1 | wire.SCAN_FOUND | wire.SCAN_DEVICE_ERROR | wire.SCAN_STATUS |
                               (0x22 << wire.SCAN_POSITION_SHIFT))
    assert decoded == {"id": 1, "found": True, "shared": False, "unstable": False,
                       "device_error": True, "position": None, "status": 0x22}


def test_overrange_mask_is_decoded_and_must_be_online():
    values = list(wire.STATE.unpack(state_packet()))
    overrange_index = wire.STATE_HEADER_FIELDS + wire.STATE_COUNTER_COUNT - 1
    values[overrange_index] = 1 << 17
    assert wire.decode_state(wire.STATE.pack(*values)).overrange == 1 << 17
    values[overrange_index - 4] = wire.ALL_MASK ^ (1 << 17)  # mask: the over-range joint is not online.
    with pytest.raises(ValueError):
        wire.decode_state(wire.STATE.pack(*values))
    assert wire.MCU_FAULT_REASONS[128] == "joint_out_of_range"


def test_runtime_reports_out_of_range_joints_and_refuses_to_arm():
    from test_runtime import Bridge, Clock
    from mozi.runtime import Runtime
    values = list(wire.STATE.unpack(state_packet()))
    values[wire.STATE_HEADER_FIELDS + wire.STATE_COUNTER_COUNT - 1] = 1 << 17
    runtime = Runtime(Bridge(), Clock())
    runtime.receive(wire.STATE.pack(*values))
    for index in range(50):
        runtime.receive_imu(wire.IMU.pack(b"MZI1", (index + 1) * 5000, 0, -1, 0, 0, 0, 0))
    status = runtime.status()
    assert status["overrange_joints"] == [list(wire.MOTOR_TO_ID)[17]] == ["right_elbow"]
    assert status["mask"] == wire.ALL_MASK
    assert "joints_out_of_range" in status["health_blockers"]
    with pytest.raises(ValueError, match="joints_out_of_range"):
        runtime.set_mode("neutral")
