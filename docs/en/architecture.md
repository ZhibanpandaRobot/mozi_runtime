# Runtime architecture

[English](architecture.md) | [中文](../zh/架构.md) · [Documentation index](index.md)

`python/main.py` is the control process: Bridge, the runtime, the 50 Hz policy thread and the command sender. It starts `python/webui.py`, the web process (FastAPI, uvicorn, Socket.IO), and restarts it if it exits. Each HTTP endpoint is forwarded to a runtime method over a local Unix-socket RPC (`mozi/rpc.py`), so web traffic never holds the control loop's GIL; validation and safety checks stay in the runtime, and a lost web process only stops input (the command lease and the MCU host watchdog still stop motion). Publication and board execution use the same policy loader.

| Stage | Code | Responsibility |
| --- | --- | --- |
| Model selection | `python/mozi/policy/bundle.py`, `spec.py`, `velocity.py` | Read the descriptor, check the hash, joints, observations and timing, and construct a playback or velocity actor. |
| Observations | `policy/player.py`, `moves/walk.py` | Motion playback uses reference frames, history and orientation. Walking uses IMU, joint feedback, action history and velocity commands. |
| Inference | `policy/actor.py` | Both roles use the CPU ONNX Runtime wrapper. Callers own their control state. |
| Control | `python/mozi/runtime.py` | The 50 Hz loop checks mode and feedback after inference before applying targets. |
| Hardware | `python/mozi/wire.py`, `sketch/` | Linux/STM32 frames, servo and IMU access. |
| Publication | `tools/deploy_policy.py`, `policy/publisher.py`, `pack.py`, `transport.py` | Verify training/evaluation, construct and check the bundle, upload and confirm registration. |

Policy order, MJCF tree order and servo-ID order differ. Map by joint name and consult the trained descriptor, `constants.py` and `sketch/mozi_config.h`. For wiring and firmware, see the [hardware reference](deployment.md).

The bridge arrays and feedback masks follow `12,11,10,13,14,15,22,21,20,23,24,25,30,31,32,40,41,42,50`. The binary layouts and versions live in `python/mozi/wire.py` and `sketch/protocol.h`. Map policies by joint name. Update both ends and the byte-level checks in `tests/native/` when changing the protocol.

### From the control page to hardware

```mermaid
flowchart LR
    UI[Web UI] -->|HTTP 1024| Web[python/webui.py]
    Web -->|RPC| App[python/main.py]
    App --> Loop[mozi/runtime.py]
    Model[ONNX + policy.json] --> Actor[mozi/policy]
    Loop --> Actor
    Actor --> Loop
    Loop -->|MZC2| MCU[STM32 / sketch]
    MCU -->|MZS3| Loop
    MCU <--> Servos[Servos]
    IMU[QMI8658] --> MCU
```

The control page and the HTTP API share port `1024`. After supporting the robot and checking health, the operator explicitly selects the default pose (`neutral`) before entering `walk` or `play`. `hold` and playback with `lifecycle.start_pose: current` may also start straight from disarmed; walking after a hold entered that way needs neutral first. Playback approaches its first frame from the measured joints. A motion that holds its final pose stays in HOLD on completion. Select neutral explicitly to return. Cyclic clips follow the lifecycle in their descriptor.

| Question | Endpoint or fields | Interpretation |
| --- | --- | --- |
| Current mode and admission | `GET /api/status`, `mode`, `health_blockers`, `walk_blockers`, `play_blockers` | Check the current mode and its admission failures, including stale feedback, offline joints or excessive tilt. |
| Mode, command and joint service | `POST /api/mode`, `/api/command`, `/api/servo`, `/api/servo/scan` | The browser submits the mode or command. A calibration service returns a sequence number. Wait for its MCU reply before interpreting joint state. |
| Calibration | `POST /api/imu/calibrate`, `/api/imu/accel-calibrate` | Update gyro bias and the accelerometer calibration for this robot. The [deployment guide](deployment.md) covers the UI and orientation checks. |
| Host or MCU communication fault | `GET /api/diagnostics`, `fault_details`, `fault_events`, `fault_command_history` | Compare the conditions at the trip with recent host commands and MCU rejection reasons. Decode the servo online mask in bridge order. |
| Policy management | `POST /api/policies/reload`, `GET /api/status` | Reload while disarmed. Check the registry and `policy_errors` in the UI for each package. |

Linux sends joint commands in `MZC2`. The MCU returns joint positions, velocities and IMU samples in `MZS3` (220 bytes). Maintenance requests and replies use `MZV2` and `MZA2`. Servo gain, voltage, temperature, load, the last applied targets, the active joint direction table and servo error statuses arrive in `MZH4` once a second. Linux sends the robot's joint directions (`logs/motor-signs.json` over the firmware default) in `MZD1`, again whenever telemetry shows the MCU holds a different table, for example after an MCU reboot. The MCU applies a table only while every servo is torque-off and does not arm without one. A playback policy can request per-joint RAM gains through `MZG1`. Disarming restores the EEPROM settings. Gravity fusion uses a 0.2 g accelerometer-norm trust band. Inspect the corrected IMU measurements alongside the fused orientation when checking bias or tilt.

### Runtime status and captures

The board UI shows motion blockers, IMU readiness and servo state. After a disarm, `fault_details` in `/api/status` preserves the triggering conditions. `/api/diagnostics` provides the event ring and MCU diagnostics. Record a capture from the diagnostics page and download its JSONL. To analyse a disarm, export the status from the diagnostics page (`mozi-diagnostics.json`). `fault_report` explains the disarm in plain language and lists checks, such as which servos dropped out together and which harness segment is most likely at fault. It prints Chinese by default; add `--lang en` for English or `--json` for structured output. It needs only the Python standard library. On the development machine, first-frame replay accepts a capture from a 63-input walking policy and its matching ONNX. Latency analysis takes a JSONL recorded with the `latency` profile.

```sh
conda activate mozi_train
WALK_ONNX=python/mozi/models/walk/walk.onnx
PYTHONPATH=python python -m mozi.capture_analysis.fault_report mozi-diagnostics.json
PYTHONPATH=python python -m mozi.capture_analysis.first_policy "$CAPTURE" --model "$WALK_ONNX"
PYTHONPATH=python python -m mozi.capture_analysis.latency "$LATENCY_CAPTURE" --out latency.json
```

### Development checks

Activate the Conda environment `mozi_train` and run these commands from the repository root (no separate `.venv` required; see the [deployment guide](deployment.md) for environment setup). Native protocol tests use a C++17 compiler. Set `MOZI_ARDUINO_ARCHIVES` to the directory containing the versioned ZIPs listed in `tests/test_bridge_upstream.py` to enable patch and compiler tests against the official libraries. See the [deployment guide](deployment.md) for the UNO Q firmware build.

```sh
conda activate mozi_train
python -m pytest -q
node --check assets/app.js
```
