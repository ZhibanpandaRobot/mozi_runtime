# Deploy to UNO Q

[English](deployment.md) | [中文](../zh/部署.md) · [Documentation index](index.md)

### Initial UNO Q setup

1. Disconnect motor power. Import the checkout as an Arduino App Lab project, preserving `app.yaml`, `assets/`, `python/` and `sketch/`. The profile in `sketch/sketch.yaml` pins the UNO Q Zephyr core 1.0.0, RouterBridge 0.4.3 and RPClite 0.3.1. The patch also supports RPClite 0.3.0.
2. Run the commands below from the project root. The first build identifies the two selected libraries and may fail on missing Bridge APIs before patching. Preparation saves the initial headers as `.original`. If the log does not identify both libraries, pass `--bridge-dir` and `--rpc-dir` with the directories containing their respective `library.properties` files, including on the second, read-only check.

```sh
arduino-cli core list
arduino-cli compile --profile default --verbose sketch > /tmp/mozi-build.log 2>&1
python3 sketch/support/prepare-bridge.py --build-log /tmp/mozi-build.log
python3 sketch/support/prepare-bridge.py --build-log /tmp/mozi-build.log --check
arduino-cli compile --profile default --clean --verbose sketch
```

3. On the board, run `sudo bash sketch/support/router-2m.sh` from the app root to set the internal Linux/MCU link to 2 Mbps, and `sudo bash sketch/support/cpu-performance.sh` to pin the CPU clock at its maximum at every boot (required by the single-thread inference default; undo with `--uninstall`). Also run `sudo bash sketch/support/wifi-powersave-off.sh` so Wi-Fi power saving stays off (it reconnects Wi-Fi once; an SSH session over Wi-Fi drops for a few seconds). For the lowest command latency also run `sudo bash sketch/support/router-rt.sh` and `sudo bash sketch/support/python-rt.sh`, which give the router and the app's control threads real-time priority (stop running apps first: the router restart drops their Bridge connection). After a successful clean build, upload the firmware to the selected UNO Q and run the app using App Lab. The board provides `arduino.app_utils` and WebUI. Its Python dependencies are in `python/requirements.txt`.
4. The 19 Feetech 1910 servos use a separate motor supply and a 1 Mbps half-duplex bus. The QMI8658 uses 400 kHz I²C at 0x6A or 0x6B. Before assembling the bus, check each physical ID, position mode, direction and mechanical travel. The shared table below gives the bridge order and signs.
5. Support the robot and prepare an independent power cutoff before connecting motor power. Open `http://<UNO-Q-host-or-IP>:1024` in a browser. Keep the robot disarmed and check all 19 servo IDs, fresh IMU feedback and MCU preflight in Diagnostics. Commission a newly assembled robot in the order below.

### Calibrate the IMU and servos

1. **Gyroscope.** Let the sensor warm up, fix the robot upright on a rigid stand, keep it disarmed and start stationary gyro calibration in Diagnostics. Hold it still for 1.5 s. Wait for at least 90 samples and the success indication. The board saves `logs/gyro-calibration.json`.
2. **Accelerometer.** Start a multi-orientation calibration in Diagnostics. Support the robot upright, upside down, face down, face up, on each side and at two or more oblique angles. Press capture when each pose is steady and wait 1.5 s. The solver needs at least eight distinct poses covering ≤ −0.5 g and ≥ +0.5 g on every sensor axis. Poses within 20° of an accepted pose are rejected. When coverage is sufficient, press solve and write. Check that the RMS norm residual is ≤ 0.01 g. The result takes effect immediately, is saved in `logs/accel-calibration.json` on that board and loads on startup. Calibrate each IMU individually. An uncalibrated unit uses offset 0 and scale 1. When a capture is rejected, use the displayed reason to add a pose or undo the last one.
3. **Check orientation.** Both calibration states in `/api/status` should read `complete` or `loaded`. Upright and still, expect acceleration near `(0, −1, 0)` g, corrected angular velocity near zero and projected body gravity near `(0, 0, −1)`. Forward tilt should increase its x component, and tipping the left side down should increase y. Check the axis mapping and repeat calibration after replacing or reorienting the IMU.
4. **Centering, gains and direction.** Open the web calibration workbench. Read each joint, then confirm zeroing at its known mechanical zero. Shoulder pitch is zeroed the same way with the arm hanging down; the MCU then rewrites the servo's position offset so its mid sits 45 deg forward. Zeroing uses only the current shaft angle: turns the servo made before do not matter and need not be undone. After updating to this firmware, zero both shoulder pitch joints once. Use the robot's Kp/Kd settings and verify both EEPROM and RAM readback. Test joint directions individually against the table below. Left elbow ID 32 uses -1 (training model: +0.3 swings the left forearm outward). The table is the firmware default. A joint that turns the other way on this robot is fixed on the `05 Joint Direction` page: mark it "reversed", disarm, then press "change to …". The direction is saved on the board in `logs/motor-signs.json` and sent to the MCU at once; it survives restarts and code updates, with no code change or reflash. Arming waits until the MCU has confirmed the table. Shoulder pitch directions are tied to their zero offset and can only be changed in the code. Test the changed joint again. Leave calibration and disarm after testing. The board operator may then enter the neutral pose from the control page and separately select walk or playback.

### Calibration workbench

- **Writing Kp/Kd.** Single and group writes release the target joint first. A group is written one joint at a time: a joint with no feedback in the last 2 s, or that does not answer the MCU's probe before the write, is skipped, the remaining online joints are still written, and the result lists the skipped IDs. If the EEPROM cannot be read before the write, or the EEPROM/RAM readback fails or differs afterwards, the MCU reads again at 1 s intervals, at most 3 extra reads per request, and never repeats the EEPROM write. Linux waits up to 5 s for each gain-write reply. A failed write or check, a reply timeout or an interrupted calibration session still stops the whole group. After a timeout, read the joint's gains first and decide from the actual values whether to write again.
- **Keep the joint still at its mechanical zero until the reply arrives.** After confirming that the joint is released, the MCU writes the zero once and reads the actual position back before enabling torque (shoulder pitch is checked at its shifted zero). Torque comes on only within ±0.05 rad. Otherwise the zero is written again, at least 1 s after the previous write and at most 3 more times. If the last attempt is still out of tolerance, the request fails with error 27 (zero verification timeout) and every joint is released. Failed reads and position errors are reported separately; a lost packet never rewrites the zero.
- **The calibration heartbeat depends on torque.** While the MCU keeps reporting calibration mode with every joint released, the web heartbeat may pause for 30 s, which leaves time to number servos and set mechanical zeros. From the moment a zero, center or enable request is sent, the limit is 1.5 s; it is also 1.5 s while any joint is held or MCU feedback is not fresh. The write-ID confirmation dialog does not pause the heartbeat. The walking input timeout is still 0.3 s: lost input sets the velocity to zero.
- Enable holds a joint at its current position. Release removes torque from that joint. Check the MCU reply and the UI's `held_joints` state. You can hold a few joints while calibrating a neighbour. A failed operation, leaving calibration, an expired calibration heartbeat or an offline held joint releases all holds.
- **Changing a servo ID.** This changes servo EEPROM permanently.
  1. Disarmed, connect the servo and click Enter calibration.
  2. Click Scan bus (read-only, probes IDs 0–253, about 6 s). The current-ID dropdown lists every servo that answered, with its present position (raw).
  3. To tell servos apart, turn one by hand and scan again: the entry whose position changed is that servo.
  4. Choose the servo and the destination joint (joints already online cannot be the destination), then confirm Write ID. After the MCU replies, check that the new ID is online and torque is off.
  - Factory-new servos all use ID 1, so connect only one new servo at a time and rewrite it before connecting the next. An ID shared by several servos is marked as duplicate in the scan and cannot be chosen: Feetech servos have no serial number, so a write would rename all of them (the MCU refuses it with error 24).
  - A wrong ID can be rewritten directly: after a scan in this calibration session, an online joint's ID may be chosen as the source, and the confirmation names the joint that will go offline. After any ID write, the MCU runs preflight on every joint again when you leave calibration.
  - Scan, read and write failures show details. A servo error status byte is decoded as voltage, encoder, overheat, overcurrent or overload; without one, the message says the reply may be missing or the readback may differ. A failed ID write also names the source ID and destination joint.
  - Try factory reset sends the Feetech RESET instruction to the selected source ID, then waits about 0.5 s. It cannot be undone: it may restore ID, baud rate, center, gains and position offset to factory defaults (some models return to ID 1). It requires every calibration hold to be released. After success the page clears the scan and scans again; the MCU re-runs preflight on every joint when you leave calibration. Use it only on a servo you are prepared to renumber and recalibrate, not on an assembled joint in use.

### Joints past an encoder end

The servo encoder range is 0-4095. When a joint is pushed past an end, or its zero is far off, the servo reports a present position below 0 (sign-magnitude, bit 15 is the sign) or above 4095. The MCU decodes every reading (-32767..32767) as the real angle:

- The joint stays online. The web joint table shows it as "online · past encoder range", and link diagnostics list the IDs past the encoder range.
- Motion is blocked with `joints_out_of_range`. If it happens while enabled, the MCU faults with `joint_out_of_range`.
- To recover, move the joint to its mechanical zero and zero it on the calibration page, or use center to pull it back to the mid. Single-joint torque (hold present position) on such a joint is refused with error 23.
- Error 28: the reading is whole turns away from the zero, because a powered servo counts the turns it makes. When zeroing, the zero has been stored, but the joint is not torqued: it would turn all the way round to reach it. Power the servos off and on and read again. A joint at its zero should read 2048 (left shoulder pitch 1536, right shoulder pitch 2560). If it is still whole turns off, zero it once more.

### Servo error status and lost feedback

A servo under sustained load can answer with an error status (overload, overcurrent, overheat, voltage or encoder). It is still online:

- The MCU uses its feedback as usual and does not disarm. With an encoder error, a position that jumps or leaves the encoder range counts as missing.
- A servo in its own protection can cut its output, so the robot may sag or fall without a disarm. Reduce the load on that joint.
- The MCU latches `joints_missing` and disarms only when a joint gives no valid reply for 3 control cycles in a row, or its last valid sample is older than 45 ms. Typical causes are a loose cable or a power dropout.

### Prepare and check

Use the Conda environment `mozi_train` directly on the development machine (**Ubuntu 22.04 / 24.04 LTS** recommended and verified; no separate `.venv` needed) and run from `mozi_runtime/`. Set `POLICY_JSON` to the absolute path of the selected export and `MOZI_BOARD_HOST` to the hostname or IP of a UNO Q with the runtime installed. Motion release verification uses the adjacent `mozi_rl/` checkout or the directory named by `MOZI_RL_DIR`.

The training project is not included here; obtain a compatible checkout separately for motion-policy validation. The publisher defaults to `ArduinoApps/mozi_runtime` under the remote SSH user's home directory. For another installation, pass its absolute path with `--app-dir`; override `--user` and `--app-id` as needed. Use `--dry-run` for local checks without connecting to the board.

```bash
conda activate mozi_train
```

If an existing `mozi_train` environment was created before runtime dependencies were added to `set_up.sh`, install only the pure-Python packages below (avoid `pip install -e '.[test]'` inside `mozi_train`, which would overwrite `onnxruntime-gpu` with CPU `onnxruntime`):

```bash
pip install "ahrs==0.4.0" "fastapi>=0.115,<1" "httpx>=0.27,<1"
```

On a machine without the training environment, create a standalone Conda environment (Python >= 3.10) and run `pip install -e '.[test]'`.

### Deploy the same weights

Positional targets accept one or more items in any of these forms:
- Path to an exported `policy.json` (e.g. `../mozi_rl/rl/runs/<motion>/<timestamp>/policy.json`)
- Export directory containing `policy.json`
- Motion name or `motion/timestamp` (auto-selects the best eligible run under the sibling `mozi_rl/rl/runs/<motion>/` and directly replaces the same-name bundle locally and on the board)

The first command stages and validates a temporary package offline. The second atomically updates local `python/mozi/models/<name>/`, publishes over SSH using the default user `arduino` and status port `1024`, and hot-reloads the board. Disarm the robot through the board UI first.

```bash
# Offline validation and staging (no board connection)
python tools/deploy_policy.py "$POLICY_JSON" --strict --dry-run

# Publish to UNO Q over SSH (also updates local python/mozi/models/<name>/) and hot-reload
python tools/deploy_policy.py "$POLICY_JSON" --strict --host "$MOZI_BOARD_HOST"

# Publish multiple motions at once (replaces same-name bundles directly)
python tools/deploy_policy.py hiphop/20260410_120000 jazz --host "$MOZI_BOARD_HOST"
```

For motion, `--strict` requires a stress evaluation covering every current scenario, with all passing. Explicit motion selection without this option follows the trial criteria, including rejection of nominal falls and stale reports. Strict velocity publication checks a complete fall-free replay bound to the same weights. Operators start a registered policy separately from its entry in the web UI.

| Option | Purpose |
| --- | --- |
| `--host` / `--ip HOST` | Hostname or IP address of the UNO Q board. |
| `--user USER` | SSH username (default `arduino`). |
| `--password PASS` | Optional SSH password (SSH key authentication is recommended). |
| `--port PORT` | Board web/status HTTP port (default `1024`). |
| `--app-dir DIR` | Board app directory (defaults to `ArduinoApps/mozi_runtime` under the remote user's home, or an absolute path). |
| `--app-id ID` | App Lab application ID used if a container restart is required (default `user:mozi_runtime`). |
| `--runtime-dir DIR` | Override the local `mozi_runtime` directory path. |
| `--loop` / `--no-loop` | Override looping; only motions trained with `--cyclic` can enable looping. |
| `--strict` | Enforce strict release gates (full passing stress suite for playback; weight-bound fall-free replay for velocity). |
| `--dry-run` | Stage and validate locally without connecting to or modifying local `models/` or the board. |
| `--no-restart` | Upload files only and defer reload to the operator via the web UI. |
| `--force-restart` | Restart the UNO Q app container even when hot reload would suffice. |
| `--legacy-runtime` | Produce a bundle readable by the older board runtime loader. |
| `--list --dry-run` | List locally eligible motion versions and validation status. |

The board stores deployed bundles under `python/mozi/models/<name>/` (`policy.json`, `policy.onnx`, and `golden.npz` for playback; no redundant `motor.json` is copied). The built-in walk model lives at `python/mozi/models/walk/` (`walk.onnx` and `policy.json`). The publisher verifies transferred file digests, attempts hot reload and checks registration through `/api/status`.

### Default walking policy (walk + get-up)

- **Flashed by default: walk + get-up.** The built-in walk runs the single walk + get-up policy `python/mozi/models/walkgetup.onnx`. It keeps running when the robot falls and gets itself up; while getting up the velocity command is held at 0, `walk_blockers` reports `getting_up`, and commands resume 0.2 s after the robot is upright. `walk_getup.model_sha256` in `/api/status` shows the active model. Get-up motions are large: keep the area clear; `Esc` disarms at any time.
- **Walk only:** before flashing, set in `python/mozi/constants.py`

  ```python
  WALK_GETUP_MODEL_FILE = None   # default "walkgetup.onnx"
  ```

  The built-in walk then uses `python/mozi/models/walk/walk.onnx` and stops inference when the robot falls (previous behaviour).
- **Deploying your own walking policy:**
  - Walk only (63-D velocity policy): publish it with `tools/deploy_policy.py` as described above; it appears in the web UI "walking policy" list and can be selected on its own. To replace the built-in walk, replace `walk.onnx` under `python/mozi/models/walk/` and update `sha256` in `policy.json`; every `training_contract` field must match the ONNX metadata exactly.
  - Walk + get-up: replace `python/mozi/models/walkgetup.onnx` with your model (63-D input, 18-D output, same joint order and default pose as the built-in walk) and set `WALK_GETUP_TARGET_LIMITS` in `constants.py` to the action bounds used in training.

### Operating the robot from the web UI

Once a policy is deployed, operate the robot in a browser while keeping clear space around the robot and an independent hardware power cutoff within reach:

1. **Open the control UI:** Navigate to `http://<UNO-Q-host-or-IP>:1024`. The top-right header always provides **Emergency Disarm (`Esc`)** to cut torque to all servos immediately (software disarm is not a substitute for a hardware e-stop).
2. **Check readiness (`01 Overview`):**
   - Confirm 19/19 servos are online, IMU telemetry is fresh, and both gyro and accelerometer calibrations are complete/loaded.
   - Verify `health_blockers`, `walk_blockers` and `play_blockers` are clear. For a newly commissioned or modified robot, complete checks in `04 Diagnostics`, `03 Zeroing & Gains` and `05 Joint Direction` first.
3. **Enter neutral pose (`02 Motion Control` → `01 / ARM & POLICY`):**
   - Support the robot upright and press **① Neutral / Arm**. Wait until all 19 joints finish ramping smoothly into the neutral standing pose.
   - Neutral is not required for holding: while disarmed, with every joint online and within limits (inside the encoder range and no more than 3° past its joint limit), press **Hold current pose** in any pose to enable the robot at its measured pose and hold it, with no neutral ramp. After such a hold, press **① Neutral / Arm** before walking.
4. **Run walk / velocity policies:**
   - Choose the built-in `walk` or a deployed velocity policy from the **Walk policy** dropdown (it lists only the default walk unless a velocity policy has been deployed) and press **② Start selected gait**.
   - In `02 / HOLD TO MOVE`, hold **W/A/S/D/Q/E** (or press and hold the on-screen buttons) to command forward, lateral and yaw motion; adjust the **Command scale** slider to cap speed; release keys or press **Stop moving** to zero commands; press **Hold current pose** to pause walking.
5. **Play dance / motion policies (`02 Motion Control` → `03 / POLICY PLAYBACK`):**
   - If you uploaded a policy with `--no-restart`, click **Hot reload policies** while disarmed to refresh the list; use **Delete selected** to remove unused bundles.
   - Pick the target motion in the **Motion** dropdown, verify clearance around the robot, and press **▶ Start playback** (policies with `lifecycle.start_pose = current`, such as stand-up motions, may also start directly from disarmed or hold).
   - Playback ramps smoothly from measured joint positions into frame 0. Any per-joint gains declared by the policy are written to servo RAM via `MZG1` (never EEPROM) and restored automatically on disarm.
   - Non-cyclic motions remain in **HOLD** after the final frame and policy tail (2 s by default). Click **Stop & hold pose** at any time to interrupt, then explicitly press **① Neutral / Arm** to return to standing or **`Esc`** to disarm.
6. **Shutdown and troubleshooting:**
   - Support the robot before pressing **Disarm (`Esc`)**.
   - If a safety guard trips (excessive tilt, link timeout or servo fault), inspect `fault_details`, recent commands and MCU diagnostics under **`04 Diagnostics`**, and optionally record/download a JSONL capture for offline analysis on the host.

### Other host and firmware tools

Alongside `tools/deploy_policy.py`, this repository includes offline diagnostics and firmware setup utilities (run host analysis tools from the `mozi_runtime/` root with Conda env `mozi_train` active):

| Tool / module | Runs on | Purpose and example |
| --- | --- | --- |
| `tools/deploy_policy.py` | Dev host | Validate, package, upload over SSH and hot-reload policy bundles (see above). |
| `mozi.capture_analysis.first_policy` | Dev host | Replay a captured 63-input walking first policy frame offline to verify observations and ONNX outputs (supports `--model`, `--reverse-feedback-ids`): `PYTHONPATH=python python -m mozi.capture_analysis.first_policy "$CAPTURE" --model python/mozi/models/walk/walk.onnx` |
| `mozi.capture_analysis.latency` | Dev host | Join host and MCU events by command sequence to analyze `latency`-profile JSONL captures (supports `--generation`, `--out`): `PYTHONPATH=python python -m mozi.capture_analysis.latency "$LATENCY_CAPTURE" --out latency.json` |
| `sketch/support/prepare-bridge.py` | Build host | Locate and patch Arduino RouterBridge / RPClite headers for high-speed binary framing (`--build-log`, `--bridge-dir`, `--rpc-dir`, `--check`). |
| `sketch/support/router-2m.sh` | UNO Q board | Configure the internal Linux ↔ MCU router serial link to 2 Mbps: `sudo bash sketch/support/router-2m.sh`. |
| `sketch/support/cpu-performance.sh` | UNO Q board | Install a boot service that sets the cpufreq governor to `performance`; under `schedutil` the cores idle at ~614 MHz between policy ticks and the control chain slows ~1.7×: `sudo bash sketch/support/cpu-performance.sh` (`--uninstall` restores the saved governor). |
| `sketch/support/wifi-powersave-off.sh` | UNO Q board | Turn Wi-Fi power saving off for every Wi-Fi connection, now and after every reconnect or reboot (NetworkManager global default `wifi.powersave = 2`); with power saving on, Wi-Fi drops out for about 1 s at a time and loses packets, which breaks web calibration: `sudo bash sketch/support/wifi-powersave-off.sh` (`--uninstall` returns to the NetworkManager default). |
| `sketch/support/router-rt.sh` | UNO Q board | Run `arduino-router` as SCHED_FIFO 40 (systemd drop-in) so ordinary processes cannot delay the Linux ↔ MCU relay; refuses to run with RT throttling disabled: `sudo bash sketch/support/router-rt.sh` (`--uninstall` removes it; both restart the router). |
| `sketch/support/python-rt.sh` | UNO Q board | Install a host service that sets SCHED_FIFO 30 on the app threads the runtime names `mozi-bridge-rx`, `mozi-bridge-cb`, `mozi-policy50` and `mozi-sender` (the container cannot raise its own priority), rescanning every 5 s: `sudo bash sketch/support/python-rt.sh` (`--uninstall` returns them to SCHED_OTHER). |

### Walking latency A/B

1. Compare inference backends with `MOZI_WALK_BACKEND=ort` (default) and `MOZI_WALK_BACKEND=numpy` in the app process environment. Restart the app for each setting and use the standard control page. NumPy is enabled for supported walk and walk/get-up models after a startup parity check. On the UNO Q (Cortex-A53) it measured slower than ONNX Runtime (2.0 vs 1.1 ms per step): the 512 KB hidden layer is memory-bound and OpenBLAS is slow for the two-row product, so keep `ort`. Use capture metadata `walk_inference` to verify the active model hash, backend, and any fallback reason.
2. Keep the inference backend fixed for the status experiment. Use the standard control page for A and append `?status_ab=motion` to the same URL for B. While walking, B polls lightweight status once a second and pauses detailed telemetry refresh. Direction commands and disarm use their existing endpoints. Close App Lab, use a single control tab, and enter walk before starting each 60-second `latency` capture. Repeat the same motion sequence and download each capture when it finishes.
3. Use the latency analyzer above on both files. Inspect request counts, mutex wait and hold times, and overlap with the slowest 1% in `status_ab`. Compare `p99`, `p999`, and `max` under `mcu_ms.source_to_first_goal_ms` and verify final MCU drain, event-loss counts, and first-write coverage.

For reference motion retargeting, SuperMimic RL training and Sim2Sim verification tools, see the sibling training repository docs at `mozi_rl/docs/en/tools.md` and `mozi_rl/docs/en/tasks/dance.md`.

### Joint map

| Index | Servo ID | Joint | Description | Sign |
| --- | --- | --- | --- | --- |
| 0 | 12 | `left_hip_yaw` | Left hip yaw | +1 |
| 1 | 11 | `left_hip_roll` | Left hip roll | -1 |
| 2 | 10 | `left_hip_pitch` | Left hip pitch | -1 |
| 3 | 13 | `left_knee` | Left knee | -1 |
| 4 | 14 | `left_ankle_pitch` | Left ankle pitch | +1 |
| 5 | 15 | `left_ankle_roll` | Left ankle roll | +1 |
| 6 | 22 | `right_hip_yaw` | Right hip yaw | +1 |
| 7 | 21 | `right_hip_roll` | Right hip roll | -1 |
| 8 | 20 | `right_hip_pitch` | Right hip pitch | +1 |
| 9 | 23 | `right_knee` | Right knee | +1 |
| 10 | 24 | `right_ankle_pitch` | Right ankle pitch | -1 |
| 11 | 25 | `right_ankle_roll` | Right ankle roll | +1 |
| 12 | 30 | `left_shoulder_pitch` | Left shoulder pitch | -1 |
| 13 | 31 | `left_shoulder_roll` | Left shoulder roll | +1 |
| 14 | 32 | `left_elbow` | Left elbow | -1 |
| 15 | 40 | `right_shoulder_pitch` | Right shoulder pitch | +1 |
| 16 | 41 | `right_shoulder_roll` | Right shoulder roll | +1 |
| 17 | 42 | `right_elbow` | Right elbow | -1 |
| 18 | 50 | `head` | Head | -1 |
