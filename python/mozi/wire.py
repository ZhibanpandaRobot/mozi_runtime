"""Little-endian mozi ABI transported as Bridge MessagePack binary values."""

from dataclasses import dataclass
import math
import struct

from mozi.constants import (MOTOR_TO_ID, GAIN_PROFILE_DEFAULT, GAIN_PROFILE_WALK, UINT32_MASK, UINT32_HALF_RANGE,
                            SPATIAL_AXES, JOINT_ZERO_OFFSET_RAD,
                            HOST_MOTOR_SIGN_OVERRIDE, SERVO_MAX_DEVICE_ID)

# Command-packet gain profiles the MCU accepts (sketch.ino validates the same set).
GAIN_PROFILES = (GAIN_PROFILE_WALK, GAIN_PROFILE_DEFAULT)
# Joint masks and arrays share the insertion order of MOTOR_TO_ID.
COUNT = len(MOTOR_TO_ID)
ALL_MASK = (1 << COUNT) - 1
# Optional flash-free host sign flip in bridge order (+1.0 or -1.0), see constants.HOST_MOTOR_SIGN_OVERRIDE.
HOST_SIGN = tuple(float(HOST_MOTOR_SIGN_OVERRIDE.get(name, 1.0)) for name in MOTOR_TO_ID)
_CACHED_HOST_SIGN = HOST_SIGN
_HAS_HOST_SIGN = any(s != 1.0 for s in HOST_SIGN)
assert set(HOST_MOTOR_SIGN_OVERRIDE) <= set(MOTOR_TO_ID), "host sign override for an unknown joint"
assert all(s in (-1.0, 1.0) for s in HOST_SIGN), "host sign override must be +1.0 or -1.0"
# Per-joint zero compensation in bridge order (mechanical = encoder + offset), see constants.JOINT_ZERO_OFFSET_RAD.
ZERO_OFFSET = tuple(float(JOINT_ZERO_OFFSET_RAD.get(name, 0.0)) for name in MOTOR_TO_ID)
_CACHED_ZERO_OFFSET = ZERO_OFFSET
_HAS_ZERO_OFFSET = any(ZERO_OFFSET)
_MOTOR_IDS = tuple(MOTOR_TO_ID.values())
assert set(JOINT_ZERO_OFFSET_RAD) <= set(MOTOR_TO_ID), "zero offset for an unknown joint"
# Sanity bound on any configured zero offset; real offsets are a few degrees.
ZERO_OFFSET_LIMIT_RAD = math.radians(10.0)
assert all(math.isfinite(v) and abs(v) < ZERO_OFFSET_LIMIT_RAD for v in ZERO_OFFSET), "zero offset out of range"
# Wire field widths mirror the packed structs in sketch/protocol.h.
MAGIC_BYTES = 4
STATE_VERSION = 3
STATE_MAGIC, COMMAND_MAGIC, SERVICE_MAGIC, REPLY_MAGIC, IMU_MAGIC = (
    b"MZS3", b"MZC2", b"MZV2", b"MZA2", b"MZI1",
)
# sequence, sample_us, imu_us, command_sequence, mask, overruns, drops, invalid, overrange (joints answering with a
# position outside the encoder range 0..4095: online and zeroable, but they block arming).
STATE_COUNTER_COUNT = 9
# Position, velocity.  State v3 dropped the reserved current channel and the applied-target echo (2 x 76 bytes of
# UART per state); the applied targets come with the 1 Hz telemetry packet (decode_telemetry "targets_rad").
STATE_JOINT_CHANNELS = 2
STATE = struct.Struct(f"<{MAGIC_BYTES}sBBH{STATE_COUNTER_COUNT}I{2 * SPATIAL_AXES}f{STATE_JOINT_CHANNELS * COUNT}f")
COMMAND = struct.Struct(f"<{MAGIC_BYTES}sIIBBH{COUNT}f")
COMMAND_HEADER_FIELDS = 6  # Magic, sequence, sample timestamp, mode, reserved, gain.
SERVICE = struct.Struct(f"<{MAGIC_BYTES}sIBBHi")
REPLY = struct.Struct(f"<{MAGIC_BYTES}sIBBHi")
IMU = struct.Struct(f"<{MAGIC_BYTES}sI{2 * SPATIAL_AXES}f")
# Numeric values below are v2 wire contracts mirrored by sketch/protocol.h.
DISARM, ARM, TIMED_TARGET, HOLD, MAINTENANCE = range(5)
# Preserve the v2 names for existing callers; these aliases do not change the ABI.
POLICY, CALIBRATE = TIMED_TARGET, MAINTENANCE
# Joint service operations (sketch/protocol.h Operation).  JOINT_ENABLE holds the present position with torque;
# JOINT_RELEASE turns one joint's torque off.  SET_SERVO_ID rewrites the bus ID of the servo answering at the request
# value (its current ID) to the joint's configured ID.  SCAN_IDS probes bus IDs from the request value (read-only,
# index ignored; see decode_scan).  All run only in MAINTENANCE (web calibration) mode.
ZERO, CENTER, READ, GAINS_READ, GAINS_WRITE, JOINT_ENABLE, JOINT_RELEASE, SET_SERVO_ID, SCAN_IDS = range(9)
# ENABLED is an overall MCU flag, not individual torque readback.
IMU_OK, ENABLED, BRIDGE_OK, CALIBRATING, FAULT, HARDWARE_READY, FEEDBACK_DEGRADED = 1, 2, 4, 8, 16, 32, 64
MODES = (DISARM, ARM, TIMED_TARGET, HOLD, MAINTENANCE)
OPERATIONS = (ZERO, CENTER, READ, GAINS_READ, GAINS_WRITE, JOINT_ENABLE, JOINT_RELEASE, SET_SERVO_ID, SCAN_IDS)
# A successful reply to one of these leaves the joint torqued (held); RELEASE_OPERATIONS leave it limp.
HOLD_OPERATIONS = (ZERO, CENTER, JOINT_ENABLE)
RELEASE_OPERATIONS = (JOINT_RELEASE, GAINS_WRITE, SET_SERVO_ID)
GAIN_OPERATIONS = (GAINS_READ, GAINS_WRITE)
KNOWN_FLAGS = IMU_OK | ENABLED | BRIDGE_OK | CALIBRATING | FAULT | HARDWARE_READY | FEEDBACK_DEGRADED
FLAG_NAMES = {IMU_OK: "imu_ok", ENABLED: "enabled", BRIDGE_OK: "bridge_ok",
              CALIBRATING: "calibrating", FAULT: "fault", HARDWARE_READY: "hardware_ready",
              FEEDBACK_DEGRADED: "feedback_degraded"}
SERVO_HISTORY_SIZE = 16
SERVO_DIAGNOSTIC_FIELDS = ("no_valid_response", "checksum_errors", "length_errors", "device_errors",
                           "invalid_positions", "duplicate_ids", "receive_timeouts")
SERVO_DIAGNOSTIC_MAGIC = b"MZF1"  # sketch/diagnostic.h SERVO_DIAGNOSTIC_MAGIC.
SERVO_DIAGNOSTIC_HEADER = struct.Struct(f"<{MAGIC_BYTES}sII{len(SERVO_DIAGNOSTIC_FIELDS)}I")
SERVO_DIAGNOSTIC_CYCLE = struct.Struct("<4I")


def decode_servo_diagnostic(payload):
    """Decode a bounded MCU ring, preserving cycle order and the fault association."""
    size = SERVO_DIAGNOSTIC_HEADER.size + SERVO_HISTORY_SIZE * SERVO_DIAGNOSTIC_CYCLE.size
    if not isinstance(payload, (bytes, bytearray)) or len(payload) != size:
        raise ValueError("Invalid servo diagnostic length")
    magic, count, fault_count, *counters = SERVO_DIAGNOSTIC_HEADER.unpack_from(payload)
    if magic != SERVO_DIAGNOSTIC_MAGIC:
        raise ValueError("Invalid servo diagnostic magic")
    length = min(count, SERVO_HISTORY_SIZE)
    cycles = []
    for offset in range(length):
        index = (count - length + offset) % SERVO_HISTORY_SIZE
        sequence, started_us, elapsed_us, mask = SERVO_DIAGNOSTIC_CYCLE.unpack_from(
            payload, SERVO_DIAGNOSTIC_HEADER.size + index * SERVO_DIAGNOSTIC_CYCLE.size)
        if mask & ~ALL_MASK:
            raise ValueError("Invalid servo diagnostic mask")
        cycles.append({"sequence": sequence, "started_us": started_us, "elapsed_us": elapsed_us,
                       "mask": mask, "offline_ids": [servo_id for index, servo_id in enumerate(_MOTOR_IDS)
                                                    if not mask & (1 << index)]})
    missing_runs = []
    active = {}
    previous_sequence = None
    for cycle in cycles:
        sequence = cycle["sequence"]
        if previous_sequence is not None and sequence != ((previous_sequence + 1) & UINT32_MASK):
            missing_runs.extend(active.values())
            active = {}
        missing = set(cycle["offline_ids"])
        for servo_id in list(active):
            if servo_id not in missing:
                run = active.pop(servo_id)
                run["recovered_sequence"] = sequence
                missing_runs.append(run)
        for servo_id in cycle["offline_ids"]:
            if servo_id not in active:
                active[servo_id] = {"id": servo_id, "first_sequence": sequence, "last_sequence": sequence,
                                    "cycles": 0, "recovered_sequence": None}
            active[servo_id]["last_sequence"] = sequence
            active[servo_id]["cycles"] += 1
        previous_sequence = sequence
    missing_runs.extend(active.values())
    return {"count": count, "fault_count": fault_count, "counters": dict(zip(SERVO_DIAGNOSTIC_FIELDS, counters)),
            "cycles": cycles, "missing_runs": missing_runs}
# Optional diagnostic side-channel; no change to commands, state, IMU or servo ABI.
TRACE_MAGIC = b"MZT1"  # sketch/sketch.ino trace packet magic.
TRACE_RAW_CHANNELS = 4  # Raw goal, position, speed and load words per joint (sketch/protocol.h TracePacket).
TRACE = struct.Struct(f"<{MAGIC_BYTES}s5I{COUNT}f{TRACE_RAW_CHANNELS * COUNT}H")
TRACE_CONFIG = struct.Struct("<I")
# Additive latency channel. No motor/state ABI changes. All event times use MCU uint32 us.
LATENCY_MAGIC = b"MZL1"  # sketch/protocol.h LATENCY_MAGIC.
# Latency header flags (sketch/protocol.h): recording active, and stopped with this batch the final one.
LATENCY_FLAG_ACTIVE, LATENCY_FLAG_DRAINED = 1, 2
LATENCY_KNOWN_FLAGS = LATENCY_FLAG_ACTIVE | LATENCY_FLAG_DRAINED
LATENCY_CONFIG = struct.Struct(f"<{MAGIC_BYTES}sII")
LATENCY_HEADER = struct.Struct(f"<{MAGIC_BYTES}s5I")
LATENCY_FIELDS = ("event_sequence", "command_sequence", "sample_us", "received_us", "due_us",
                  "event_us", "aux_us", "code", "queue_depth", "detail")
LATENCY_EVENT = struct.Struct(f"<{len(LATENCY_FIELDS)}I")
LATENCY_BATCH_MAX = 8
LATENCY_CODES = {1: "received", 2: "goal_written", 3: "late_drop", 4: "superseded",
                 5: "queue_overflow", 6: "cancelled", 7: "rejected", 8: "goal_failed",
                 9: "feedback_read"}


def decode_latency(payload):
    """Validate a bounded batch; retain exact MCU timestamps, session and loss counters."""
    if not isinstance(payload, (bytes, bytearray)) or len(payload) < LATENCY_HEADER.size:
        raise ValueError("Invalid latency length")
    magic, token, count, dropped, emitted, flags = LATENCY_HEADER.unpack_from(payload)
    if (magic != LATENCY_MAGIC or not token or count > LATENCY_BATCH_MAX or flags & ~LATENCY_KNOWN_FLAGS or
            flags == LATENCY_KNOWN_FLAGS or
            len(payload) != LATENCY_HEADER.size + count * LATENCY_EVENT.size):
        raise ValueError("Invalid latency packet")
    events = []
    for i in range(count):
        event = dict(zip(LATENCY_FIELDS, LATENCY_EVENT.unpack_from(payload, LATENCY_HEADER.size + i * LATENCY_EVENT.size)))
        if event["code"] not in LATENCY_CODES:
            raise ValueError("Invalid latency event code")
        event["event"] = LATENCY_CODES[event["code"]]
        events.append(event)
    return dict(token=token, dropped=dropped, emitted_us=emitted, active=bool(flags & LATENCY_FLAG_ACTIVE),
                drained=bool(flags & LATENCY_FLAG_DRAINED), events=events)


def decode_trace(payload):
    """Raw first-policy MCU transaction; mask identifies valid servo replies."""
    if not isinstance(payload, (bytes, bytearray)) or len(payload) != TRACE.size:
        raise ValueError("Invalid trace length")
    magic, sequence, received, goal, feedback, mask, *values = TRACE.unpack(payload)
    if magic != TRACE_MAGIC or mask >> COUNT or not all(math.isfinite(v) for v in values[:COUNT]):
        raise ValueError("Invalid trace packet")
    targets = values[:COUNT]
    raw = values[COUNT:]
    return {"command_sequence": sequence, "received_us": received, "goal_us": goal,
            "feedback_us": feedback, "mask": mask, "targets_rad": targets,
            "goal_raw": raw[:COUNT], "position_raw": raw[COUNT:2*COUNT],
            "speed_raw": raw[2*COUNT:3*COUNT], "load_raw": raw[3*COUNT:4*COUNT]}


DIAGNOSTIC_MAGIC = b"MZD1"
DIAGNOSTIC_FIELDS = ("fault_count", "fault_us", "fault_command_sequence", "fault_mask",
                     "fault_reasons", "fault_host_age_us", "fault_imu_age_us", "rejected_count",
                     "rejected_sequence", "rejection_reasons", "commission_index", "bridge_reconnects")
DIAGNOSTIC = struct.Struct(f"<{MAGIC_BYTES}s{len(DIAGNOSTIC_FIELDS)}I")
# Additive hardware telemetry & RAM-only per-policy gain channels (MZH2 also carries the applied targets that state v3
# dropped; MZH3 adds the active joint direction mask and whether the host set it; MZH4 adds the servo error status
# bytes, sketch/protocol.h TelemetryPacket).
TELEMETRY_MAGIC = b"MZH4"
TELEMETRY_BYTE_FIELDS = 6  # eeprom_p, eeprom_d, live_p, live_d, voltage, temperature (one byte per joint each).
TELEMETRY = struct.Struct(f"<{MAGIC_BYTES}sBB{TELEMETRY_BYTE_FIELDS * COUNT}B{COUNT}h{COUNT}fI{2 * COUNT}B{COUNT}H")
# Error status bits of a servo reply (Feetech STS memory table 0x41).  The servo answered: they warn, never disarm.
SERVO_STATUS_NAMES = {1: "voltage", 2: "encoder", 4: "overheat", 8: "overcurrent", 32: "overload"}
# Per-robot joint directions (sketch/protocol.h MotorSignsPacket): bit i set = joint i (Bridge order) has sign -1.
MOTOR_SIGNS_MAGIC = b"MZD1"
MOTOR_SIGNS = struct.Struct(f"<{MAGIC_BYTES}sII")
LIVE_GAINS_MAGIC = b"MZG1"
LIVE_GAINS = struct.Struct(f"<{MAGIC_BYTES}sI{2 * COUNT}B")
TELEMETRY_DECI_SCALE = 10.0  # Voltage (0.1 V) and load (0.1 %) raw units per display unit.
TELEMETRY_LOAD_RAW_MAX = 1000  # |load| raw limit (100.0 %).
GAIN_BYTE_MAX = 255  # Live-gain byte range; D = 255 keeps the EEPROM D.


def servo_status_names(status):
    """Names of the set servo error status bits; undocumented bits stay visible as bitN."""
    return [SERVO_STATUS_NAMES.get(1 << bit, f"bit{bit}") for bit in range(8) if status >> bit & 1]


def decode_telemetry(payload):
    """Decode MCU hardware telemetry: cached EEPROM/RAM gains, voltage (V), temperature (C), load (%)."""
    if not isinstance(payload, (bytes, bytearray)) or len(payload) != TELEMETRY.size:
        raise ValueError("Invalid telemetry length")
    values = TELEMETRY.unpack(payload)
    magic, commissioned, signs_set = values[:3]
    if magic != TELEMETRY_MAGIC or signs_set not in (0, 1):
        raise ValueError("Invalid telemetry header")
    off = 3
    eeprom_p = values[off:off + COUNT]; off += COUNT
    eeprom_d = values[off:off + COUNT]; off += COUNT
    live_p = values[off:off + COUNT]; off += COUNT
    live_d = values[off:off + COUNT]; off += COUNT
    volt_raw = values[off:off + COUNT]; off += COUNT
    temp_raw = values[off:off + COUNT]; off += COUNT
    load_raw = values[off:off + COUNT]; off += COUNT
    targets = values[off:off + COUNT]; off += COUNT
    negative_signs = values[off]; off += 1
    status_recent = values[off:off + COUNT]; off += COUNT
    status_seen = values[off:off + COUNT]; off += COUNT
    status_count = values[off:off + COUNT]
    if negative_signs & ~ALL_MASK:
        raise ValueError("Invalid telemetry sign mask")
    if any(abs(v) > TELEMETRY_LOAD_RAW_MAX for v in load_raw):
        raise ValueError("Invalid telemetry load range")
    if not all(math.isfinite(v) for v in targets):
        raise ValueError("Invalid telemetry targets")
    return {
        "commissioned": bool(commissioned),
        "eeprom_p": eeprom_p,
        "eeprom_d": eeprom_d,
        "live_p": live_p,
        "live_d": live_d,
        "voltage_v": tuple(round(v / TELEMETRY_DECI_SCALE, 1) if v > 0 else None for v in volt_raw),
        "temp_c": tuple(int(t) if t > 0 else None for t in temp_raw),
        "load_pct": tuple(round(v / TELEMETRY_DECI_SCALE, 1) for v in load_raw),
        "targets_rad": decode_joint_positions(targets),
        "signs_set": bool(signs_set),
        "negative_signs": negative_signs,
        # Joints whose servo answered with an error status since the MCU booted; "recent" = during the last second.
        "servo_errors": [{"id": _MOTOR_IDS[index], "recent": servo_status_names(status_recent[index]),
                          "seen": servo_status_names(status_seen[index]), "count": status_count[index]}
                         for index in range(COUNT) if status_seen[index]],
    }


def negative_sign_mask(signs):
    """Bridge-order joint signs (+1 / -1) -> MotorSignsPacket mask (bit set = sign -1)."""
    if len(signs) != COUNT or any(sign not in (1, -1) for sign in signs):
        raise ValueError(f"Expected {COUNT} signs of +1 or -1")
    return sum(1 << index for index, sign in enumerate(signs) if sign == -1)


def encode_motor_signs(sequence, signs):
    """Encode the robot's joint direction table for the MCU (it validates the mask again)."""
    return MOTOR_SIGNS.pack(MOTOR_SIGNS_MAGIC, int(sequence) & UINT32_MASK, negative_sign_mask(signs))



def encode_live_gains(sequence, p_values, d_values=None):
    """Encode RAM-only per-joint P/D gains (p=0 reverts joint to EEPROM; d=255 keeps EEPROM D)."""
    if len(p_values) != COUNT:
        raise ValueError(f"Expected {COUNT} P values")
    if d_values is None:
        d_values = (GAIN_BYTE_MAX,) * COUNT
    elif len(d_values) != COUNT:
        raise ValueError(f"Expected {COUNT} D values")
    p_int = [int(v) for v in p_values]
    d_int = [int(v) for v in d_values]
    if any(not 0 <= v <= GAIN_BYTE_MAX for v in p_int) or any(not 0 <= v <= GAIN_BYTE_MAX for v in d_int):
        raise ValueError("Live gain bytes must be in 0..255")
    return LIVE_GAINS.pack(LIVE_GAINS_MAGIC, int(sequence) & UINT32_MASK, *p_int, *d_int)
MCU_FAULT_REASONS = {1: "bridge_lost", 2: "host_watchdog", 4: "imu_stale",
                     8: "preflight_incomplete", 16: "arm_cancelled", 32: "joints_missing",
                     64: "invalid_goal", 128: "joint_out_of_range", 256: "motor_signs_unset"}
MCU_REJECTION_REASONS = {1: "invalid_packet", 2: "old_sequence", 4: "bridge_not_ready",
                         8: "echoed_sample_expired"}
STATE_HEADER_FIELDS = 4  # Magic, version, flags, reserved.
STATE_FLOAT_OFFSET = STATE_HEADER_FIELDS + STATE_COUNTER_COUNT


_FLAG_NAMES_TABLE = tuple(
    tuple(name for mask, name in FLAG_NAMES.items() if flags & mask)
    for flags in range(KNOWN_FLAGS + 1)
)


def flag_names(flags):
    """Return names of known state bits without interpreting unknown bits."""
    return list(_FLAG_NAMES_TABLE[flags & KNOWN_FLAGS])


def decode_diagnostic(payload):
    """Decode latched MCU causes; unknown future bits remain visible as raw integers."""
    if not isinstance(payload, (bytes, bytearray)) or len(payload) != DIAGNOSTIC.size:
        raise ValueError("Invalid diagnostic length")
    magic, *values = DIAGNOSTIC.unpack(payload)
    if magic != DIAGNOSTIC_MAGIC:
        raise ValueError("Invalid diagnostic magic")
    result = dict(zip(DIAGNOSTIC_FIELDS, values))
    result["fault_names"] = [name for mask, name in MCU_FAULT_REASONS.items() if result["fault_reasons"] & mask]
    result["rejection_names"] = [name for mask, name in MCU_REJECTION_REASONS.items() if result["rejection_reasons"] & mask]
    result["fault_offline_ids"] = [servo_id for index, servo_id in enumerate(MOTOR_TO_ID.values())
                                   if result["fault_count"] and not result["fault_mask"] & (1 << index)]
    return result


def newer(sequence, previous):
    """Compare uint32 serial numbers, including wraparound but not half-range jumps."""
    return 0 < ((sequence - previous) & UINT32_MASK) < UINT32_HALF_RANGE


def decode_imu(payload):
    """Validate the separate sensor stream before any fusion state is changed."""
    if not isinstance(payload, (bytes, bytearray)) or len(payload) != IMU.size:
        raise ValueError("Invalid IMU length")
    values = IMU.unpack(payload)
    magic, sample_us = values[0], values[1]
    sensors = values[2:]
    if magic != IMU_MAGIC or (not math.isfinite(sum(sensors)) and not all(math.isfinite(v) for v in sensors)):
        raise ValueError("Invalid IMU packet")
    return sample_us, sensors[:SPATIAL_AXES], sensors[SPATIAL_AXES:]


@dataclass(frozen=True, slots=True)
class Feedback:
    """One MCU snapshot (state v3: no current channel, no applied-target echo)."""
    flags: int
    sequence: int
    sample_us: int
    imu_us: int
    command_sequence: int
    mask: int
    overruns: int
    drops: int
    invalid: int
    acc: tuple
    gyro: tuple
    positions: tuple
    velocities: tuple
    degraded_age_ms: int = 0
    overrange: int = 0


_STATE_SENSORS_END = STATE_FLOAT_OFFSET + 2 * SPATIAL_AXES
_STATE_POS_END = _STATE_SENSORS_END + COUNT


def _host_sign_enabled():
    return _HAS_HOST_SIGN if HOST_SIGN is _CACHED_HOST_SIGN else any(s != 1.0 for s in HOST_SIGN)


def decode_joint_positions(positions):
    """Convert wire positions or targets to mechanical joint angles."""
    if _host_sign_enabled():
        positions = tuple(p * s for p, s in zip(positions, HOST_SIGN))
    if (_HAS_ZERO_OFFSET if ZERO_OFFSET is _CACHED_ZERO_OFFSET else any(ZERO_OFFSET)):
        positions = tuple(p + o for p, o in zip(positions, ZERO_OFFSET))
    return positions


def decode_state(payload):
    """Reject incompatible or corrupt packets before slicing fixed-order channels."""
    if not isinstance(payload, (bytes, bytearray)) or len(payload) != STATE.size:
        raise ValueError(f"Expected {STATE.size} state bytes")
    values = STATE.unpack(payload)
    magic, version, flags, reserved = values[0], values[1], values[2], values[3]
    sequence, sample_us, imu_us, command_sequence, mask, overruns, drops, invalid, overrange = values[4:13]
    degraded = bool(flags & FEEDBACK_DEGRADED)
    if (magic != STATE_MAGIC or version != STATE_VERSION or flags & ~KNOWN_FLAGS or
            (not degraded and reserved) or
            (degraded and (not reserved or not flags & ENABLED or flags & (FAULT | CALIBRATING) or
                           not ALL_MASK & ~mask))):
        raise ValueError("Invalid state header")
    floats = values[STATE_FLOAT_OFFSET:]
    if mask & ~ALL_MASK or overrange & ~mask or (not math.isfinite(sum(floats)) and not all(math.isfinite(v) for v in floats)):
        raise ValueError("Invalid state values")
    positions = decode_joint_positions(values[_STATE_SENSORS_END:_STATE_POS_END])
    velocities = values[_STATE_POS_END:]
    if _host_sign_enabled():
        velocities = tuple(v * s for v, s in zip(velocities, HOST_SIGN))
    return Feedback(flags, sequence, sample_us, imu_us, command_sequence, mask, overruns, drops, invalid,
                    values[STATE_FLOAT_OFFSET:STATE_FLOAT_OFFSET + SPATIAL_AXES],
                    values[STATE_FLOAT_OFFSET + SPATIAL_AXES:_STATE_SENSORS_END],
                    positions, velocities, reserved, overrange)


def encode_command(sequence, sample_us, mode, targets, kp):
    """Encode policy targets and echo the MCU sample timestamp as a command lease."""
    if mode not in MODES or kp not in GAIN_PROFILES:
        raise ValueError("Invalid command mode or gain")
    if len(targets) != COUNT or (not math.isfinite(sum(targets)) and not all(math.isfinite(v) for v in targets)):
        raise ValueError(f"Expected {COUNT} finite targets")
    if (_HAS_ZERO_OFFSET if ZERO_OFFSET is _CACHED_ZERO_OFFSET else any(ZERO_OFFSET)):    # mechanical -> encoder
        targets = [t - o for t, o in zip(targets, ZERO_OFFSET)]
    if _host_sign_enabled():
        targets = [t * s for t, s in zip(targets, HOST_SIGN)]
    return COMMAND.pack(COMMAND_MAGIC, sequence & UINT32_MASK, sample_us & UINT32_MASK,
                        mode, 0, kp, *targets)


# Gain service values (sketch/protocol.h): one byte per gain.  GAINS_WRITE request = P | D << 8; the reply packs
# EEPROM P, EEPROM D, RAM P, RAM D from the least significant byte up.
GAIN_BYTE_MASK = 0xFF
GAIN_BYTE_BITS = 8
GAIN_EEPROM_D_SHIFT = GAIN_BYTE_BITS
GAIN_RAM_P_SHIFT = 2 * GAIN_BYTE_BITS
GAIN_RAM_D_SHIFT = 3 * GAIN_BYTE_BITS
GAINS_REQUEST_MAX = 0xFFFF  # Largest GAINS_WRITE request value (two gain bytes).
# SCAN_IDS reply value (sketch/protocol.h SCAN_*): bus ID in the low byte, flags, raw present position word on top.
SCAN_ID_MASK = 0xFF
SCAN_FOUND, SCAN_SHARED, SCAN_UNSTABLE, SCAN_DEVICE_ERROR, SCAN_POSITION = 1 << 8, 1 << 9, 1 << 10, 1 << 11, 1 << 12
SCAN_POSITION_SHIFT = 16
SCAN_POSITION_SIGN = 0x8000  # Sign-magnitude position word (sketch/mozi_config.h SERVO_POSITION_SIGN).


def encode_service(sequence, operation, index, value=0):
    """Encode one joint service request.

    Only GAINS_WRITE (gain pair, see encode_gains), SET_SERVO_ID (the servo's current bus ID) and SCAN_IDS (the
    first bus ID to probe) carry a value.
    """
    if type(index) is not int or not 0 <= index < COUNT or operation not in OPERATIONS:
        raise ValueError("Invalid service operation or joint index")
    if operation in (SET_SERVO_ID, SCAN_IDS):
        if type(value) is not int or not 0 <= value <= SERVO_MAX_DEVICE_ID:
            raise ValueError("Invalid servo bus ID")
        return SERVICE.pack(SERVICE_MAGIC, sequence & UINT32_MASK, operation, index, 0, value)
    if type(value) is not int or (value != 0 and operation != GAINS_WRITE) or not 0 <= value <= GAINS_REQUEST_MAX:
        raise ValueError("Invalid service value")
    if operation == GAINS_WRITE and not value & GAIN_BYTE_MASK:
        raise ValueError("Gain write requires a nonzero P")
    return SERVICE.pack(SERVICE_MAGIC, sequence & UINT32_MASK, operation, index, 0, value)


def encode_gains(kp, kd):
    """GAINS_WRITE request value: P in the low byte, D in the next (sketch/protocol.h)."""
    return (kp & GAIN_BYTE_MASK) | (kd & GAIN_BYTE_MASK) << GAIN_EEPROM_D_SHIFT


def decode_gains(value):
    """GAINS_READ/GAINS_WRITE reply value: EEPROM P/D (persistent) and RAM P/D (in use)."""
    value &= UINT32_MASK
    return {"eeprom_p": value & GAIN_BYTE_MASK, "eeprom_d": value >> GAIN_EEPROM_D_SHIFT & GAIN_BYTE_MASK,
            "live_p": value >> GAIN_RAM_P_SHIFT & GAIN_BYTE_MASK, "live_d": value >> GAIN_RAM_D_SHIFT & GAIN_BYTE_MASK}


def decode_scan(value):
    """SCAN_IDS reply value: the ID it stopped at, whether it answered, and what the answers looked like."""
    value &= UINT32_MASK
    raw = value >> SCAN_POSITION_SHIFT
    position = (-(raw & ~SCAN_POSITION_SIGN) if raw & SCAN_POSITION_SIGN else raw) if value & SCAN_POSITION else None
    return {"id": value & SCAN_ID_MASK, "found": bool(value & SCAN_FOUND), "shared": bool(value & SCAN_SHARED),
            "unstable": bool(value & SCAN_UNSTABLE), "device_error": bool(value & SCAN_DEVICE_ERROR),
            "position": position}


def decode_reply(payload):
    """Decode a hardware acknowledgement; Runtime matches it to the request."""
    if not isinstance(payload, (bytes, bytearray)) or len(payload) != REPLY.size:
        raise ValueError("Invalid service reply length")
    magic, sequence, operation, index, error, value = REPLY.unpack(payload)
    if magic != REPLY_MAGIC or operation not in OPERATIONS or index >= COUNT:
        raise ValueError("Invalid service reply")
    return dict(sequence=sequence, operation=operation, index=index, error=error, value=value)
