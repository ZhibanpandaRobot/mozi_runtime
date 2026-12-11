# Policy format

[English](policy-format.md) | [中文](../zh/策略格式.md) · [Documentation index](index.md)

Exports place `policy.json` beside `policy.onnx`. The public schema is `mozi.policy/v2`: `onnx.file` names the adjacent ONNX actor and `onnx.sha256` binds its exact bytes. Copy the model and description together, keep the original `policy_contract.json` and training records for release verification, and re-export and re-evaluate whenever weights change.

---

## 1. Roles and maturity boundaries

| `role` | Use | Accepted `policy.json` forms | UNO Q hardware | Offline / simulation (`mozi.policy`) |
| --- | --- | --- | --- | --- |
| `playback` | Fixed reference motion clips (e.g. dance, get-up) | Form A (`training_contract` wrapper) or Form B (declarative) | Supported (`PolicyPlayer`, `deploy_policy.py`) | Supported (`PolicyBundle` + `PolicyPlayer`) |
| `velocity` | Continuous `(vx, vy, vtheta)` velocity commands | Form A (`training_contract` wrapper) or Form B (declarative) | Form A (`VelocityBundle` / `WalkMove`, `deploy_policy.py`); declarative `PolicyBundle` is not yet wired into `WalkMove` or board packaging | Both Form A (`VelocityBundle`) and Form B (`PolicyBundle` + `PolicyPlayer`) supported |
| `recovery` | Historical stand-up recovery task | Form B only (Form A rejected) | Blocked (`load_bundle()` rejects by default; unvalidated on hardware) | Form B loads only with `load_bundle(..., allow_recovery=True)` |

- **Bundled walking models:** the factory default runs the walk + get-up policy `python/mozi/models/walkgetup.onnx`; `python/mozi/models/walk/policy.json` describes the walk-only 18-joint velocity actor (`walk.onnx`). See the [deployment guide](deployment.md) to switch. When forward and lateral commands are both zero, shaped pure-yaw commands below `0.2 rad/s` in magnitude are fed to the policy as zero; turning while translating uses the normal yaw command. Commission joint signs, zeros, and the IMU on the physical robot using the [deployment guide](deployment.md).
- **Backward compatibility:** The loader (`mozi.policy.bundle.load_bundle`) also reads legacy `mozi.policy/v1` playback bundles and supported `policy_contract.json` exports (`mozi-supermimic-v1`, `mozi-mimic-v1`, and 63-dim `mjlab` velocity contracts). Pass `--legacy-runtime` when publishing to a board running an older reader.

---

## 2. Two structural forms of `mozi.policy/v2`

Every `mozi.policy/v2` document shares a validated envelope (`public_model()` in `python/mozi/policy/spec.py`):

| Key | Required | Constraint |
| --- | --- | --- |
| `schema` | Yes | Must be `"mozi.policy/v2"`. |
| `role` | Yes | One of `"playback"`, `"velocity"`, `"recovery"`. |
| `onnx.file` | Yes | Relative filename adjacent to `policy.json` (`.onnx`, no subdirectories or `..`). |
| `onnx.sha256` | Yes | Lowercase SHA-256 hex digest matching the adjacent ONNX file bytes. |
| `name` | Optional (Form A) / Required (Form B) | Non-empty bundle name (Form A defaults to the directory name). |

Depending on whether `observation` or `training_contract` is present at the top level, `load_bundle()` routes the document along one of two paths:

### Form A — Training-contract wrapper (`training_contract` present, no top-level `observation`)

Emitted by training exporters (e.g. `mozi_rl/rl/policy_manifest.py`) and by `mozi.policy.velocity.velocity_document()` for packaged velocity bundles (`python/mozi/models/walk/policy.json`).

- **`role: "velocity"`** → loaded as `VelocityBundle` (`python/mozi/policy/velocity.py`):
  - Requires `training_contract.task == "velocity"` without a `contract_version` (versioned velocity contracts are rejected).
  - Any key present in `training_contract` among `observation_names`, `command_names`, `joint_names`, `default_joint_pos`, `action_scale`, and `policy_dt` must match the ONNX `custom_metadata_map` exactly. Optional keys read by the loader include `command_limits`, `recipe`, `onnx_sha256`, `input_shape`, and `output_shape`.
  - Enforces 18-joint `OBSERVATION_DOF_ORDER` action dimension and `policy_dt == 0.02 s` (50 Hz). Supports only the 63-dim `mjlab` layout (`base_ang_vel,projected_gravity,joint_pos,joint_vel,actions,command` with `command_names == "twist"`); any other input width is rejected at load time.
  - Velocity packaging (`mozi.policy.pack`) verifies ONNX parity on 32 fixed inputs.
- **`role: "playback"`** → `load_document()` translates `training_contract` via registered importers (`mozi-supermimic-v1` or `mozi-mimic-v1`) into the declarative representation and validates it with `parse_spec()` → `PolicyBundle`. Missing split-gain/delay fields in `actuator` are enriched from a sibling `motor.json` if present.
- **`role: "recovery"`** → rejected by `load_bundle()` because no validated UNO Q recovery controller exists.

### Form B — Declarative self-contained spec (`observation` present at top level, no `training_contract`)

Emitted by board playback packaging (`mozi.policy.pack`, e.g. `python/mozi/models/shanshenbu/policy.json`) and declarative velocity exporters (such as 12-DoF lower-body / 19-DoF full-observation locomotion policies).

`parse_spec()` enforces a **strict top-level key whitelist**—unknown top-level keys are rejected before any inference runs. There is **no** top-level `sim2sim` key; simulation-plant and servo parameters live inside `actuator`.

---

## 3. Declarative `mozi.policy/v2` field reference

### 3.1 Top-level fields

| Field | Required | Type / Constraints | Meaning |
| --- | --- | --- | --- |
| `schema` | Yes | `"mozi.policy/v2"` (legacy `"mozi.policy/v1"` still readable) | Descriptor schema version. |
| `role` | Yes (v2) | `"playback"` \| `"velocity"` \| `"recovery"` | Policy role (defaults to `"playback"` in v1). |
| `name` | Yes | Non-empty string | Policy name shown in status and registry. |
| `task` | Yes | Non-empty string | Task family identifier (e.g. `"supermimic"`, `"teleop_loco"`). |
| `source` | No | String (default `"mozi.policy/v1"`) | Exporter / contract provenance tag (e.g. `"mozi-supermimic-v1"`, `"mozi-mimic-v1"`, `"mozi-teleop-loco-v1"`). |
| `deployment_status` | No | String (default `"unspecified"`) | Validation status label (e.g. `"candidate_not_hardware_validated"`, `"sim2sim_ready"`). |
| `dt` | Yes | Finite float in `(0, 0.1]` | Policy control period in seconds (typically `0.02` for 50 Hz). |
| `onnx` | Yes | Object | Adjacent ONNX binding, tensor names, and metadata assertions (Section 3.2). |
| `joints` | Yes | Non-empty list of unique strings | Ordered **action (controlled)** joint names; every name must exist in `MOTOR_TO_ID`. |
| `home` | Yes | Finite float list, length `len(joints)` | Default/home pose (rad) for `joints`. |
| `obs_joints` | No | Non-empty list of unique strings | Ordered **observed** joint names used by `joint_pos`, `joint_vel`, and `safety.unwrap_joints` when observation joints differ from controlled `joints` (e.g. observing 19 joints while controlling 12 leg joints). Every name must exist in `MOTOR_TO_ID`. Defaults to `joints`. |
| `obs_home` | No | Finite float list, length `len(obs_joints)` | Home pose (rad) for `obs_joints`. Requires `obs_joints` to be present; required whenever `obs_joints` contains joints outside `joints`. If omitted and `obs_joints ⊆ joints`, derived from `home`. |
| `command_limits` | No | Object `{vx, vy, vtheta}` | Declared `[min, max]` command bounds (`min <= 0 <= max`) for velocity policies (`m/s`, `m/s`, `rad/s`). |
| `observation` | Yes | Non-empty list of term objects | Explicit ordered observation layout (Section 3.3). |
| `action` | Yes | Object | Action mapping, clipping, scaling, and joint limits (Section 3.4). |
| `reference` | Conditional | Object | Reference trajectory source; required when using reference observation terms, `reference_residual`, `cyclic`, or `reference_clock: "time"` (Section 3.5). |
| `lifecycle` | Yes | Object | Start approach, settle, looping, and end behaviour (Section 3.6). |
| `safety` | Yes | Object | Attitude fall/wait windows and encoder unwrapping (Section 3.7). |
| `golden` | No | Object | Load-time ONNX numerical self-test vectors (Section 3.8). |
| `actuator` | No | Object (default `{}`) | Hardware RAM gain metadata and optional simulation-plant parameters (Section 3.9). |

### 3.2 `onnx`

| Field | Required | Type / Constraints | Meaning |
| --- | --- | --- | --- |
| `file` | Yes | Adjacent `.onnx` filename | Path to the ONNX actor in the same directory as `policy.json`. |
| `sha256` | Yes (v2) | Hex string | SHA-256 digest checked against the ONNX file bytes on load. |
| `input` | No | Non-empty string | Explicit ONNX observation input tensor name (e.g. `"obs"`). |
| `output` | No | Non-empty string | Explicit ONNX action output tensor name (e.g. `"actions"`). |
| `time_step_input` | No | Non-empty string | Additional ONNX input tensor name for baked reference lookup (e.g. `"time_step"`). |
| `extra_outputs` | No | Boolean (default `false`) | Set `true` when the ONNX graph emits additional baked motion-buffer outputs beyond `output`. |
| `metadata` | No | `dict[str, str]` | Key/value pairs that must exactly match `custom_metadata_map` inside the ONNX file. |

### 3.3 `observation`

`observation` is an ordered, non-empty list of term objects. The sum of `width * history` across all terms must equal the ONNX input width, or loading is rejected.

- **History stacking:** Per-term **term-major, oldest-first**. On the first step before any commit, each term with `history > 1` is initialized by repeating its initial frame `history` times.
- **Common optional keys on every term:**
  - `history`: integer `>= 1` (default `1`).
  - `scale`: finite scalar or float list of length `width` multiplied element-wise onto the term (default `1.0`).

| `term` | Per-frame `width` | Required parameters | Optional parameters (default) | Semantics |
| --- | --- | --- | --- | --- |
| `gyro` | `3` | `frame`: `"body"` \| `"sensor"`, `filter`: `"none"` | — | Unfiltered 3-axis angular velocity in trunk (`body`) or IMU (`sensor`) frame. |
| `gravity` | `3` | `frame`: `"body"` | — | Unit projected gravity vector in body frame (`(0, 0, -1)` upright). |
| `joint_pos` | `len(obs_joints)` | `relative_to`: `"home"` | — | Measured joint positions minus `obs_home` (with `safety.unwrap_joints` applied first). |
| `joint_vel` | `len(obs_joints)` | — | `source`: `"servo"` \| `"encoder_fd"` (`"servo"`) | Joint velocities from servo telemetry (`servo`) or encoder finite differences (`encoder_fd`, falling back to `joint_vel` if unavailable). |
| `last_action` | `len(joints)` | — | — | Previous actor output (`clipped` or `raw` per `action.last_action`), initialized to zeros. |
| `velocity_command` | `3` | — | — | Commanded `(vx, vy, vtheta)` velocity vector; defaults to `(0.0, 0.0, 0.0)` when absent from sensors. |
| `gait_phase` | `2` | `order`: `"sin_cos"` \| `"cos_sin"`, `period_s`: float `> 0` | `active_threshold`: float `>= 0` (`0.0`) | Periodic `(sin φ, cos φ)` or `(cos φ, sin φ)` with `φ = 2π * eff_step * dt / period_s`. When `active_threshold > 0`, `eff_step` increments only while `(|vx| + |vy| + |vtheta|) / 3 > active_threshold` and resets to `0` otherwise. |
| `ref_joint_pos` | `len(joints)` | `relative_to`: `"home"` | — | Reference joint position at current frame minus `home`. Requires `reference`. |
| `ref_joint_vel` | `len(joints)` | — | — | Reference joint velocity at current frame. Requires `reference`. |
| `clip_phase` | `2` | `order`: `"sin_cos"` \| `"cos_sin"` | — | Clip progress phase `2π * frame / (frames - 1)`. Requires `reference`. |
| `ref_joint_window` | `frames * 2 * len(joints)` | `frames`: int `>= 1`, `stride`: int `>= 1` | — | Lookahead window concatenating absolute `[joint_pos, joint_vel]` (not `home`-subtracted) for each frame `k = 0..frames-1` at `step + k * stride`. Requires `reference`. |
| `ref_anchor_ori_b` | `frames * 6` | `frames`: int `>= 1`, `stride`: int `>= 1` | `yaw_align`: `"none"` \| `"current"` (`"none"`) | 6D relative anchor orientation (first two rotation-matrix columns) per lookahead frame. `"none"` integrates gyro yaw on SO(3) (legacy SuperMimic); `"current"` aligns frame-0 yaw to the current heading (heading-free). Requires `reference` and `reference.anchor_body`. |

### 3.4 `action`

| Field | Required | Type / Constraints | Meaning |
| --- | --- | --- | --- |
| `type` | Yes | `"default_offset"` \| `"reference_residual"` | Target formula: `base + scale * clipped`, where `base` is `home` (`default_offset`) or current reference pose (`reference_residual`, requires `reference`). |
| `clip` | Yes | Positive finite float or `null` | Symmetric clip `[-clip, +clip]` applied to raw actor outputs before scaling (`null` disables clipping). |
| `scale` | Yes | Finite scalar or float list of length `len(joints)` | Action scale (rad) multiplied by clipped output. |
| `limits` | Yes | Object `{joint: [low, high]}` or `null` | Per-joint target clamp bounds covering every joint in `joints` exactly once (`low <= high`). May be `null` for `default_offset`; required non-null for `reference_residual`. |
| `last_action` | Yes | `"clipped"` \| `"raw"` | Selects whether clipped or unclipped actor output is fed into the `last_action` observation term. |

Joints on the robot that are not listed in `joints` (for example `head` or uncontrolled upper-body joints) hold `start_targets` (the rest pose or captured initial pose when `start_pose == "current"`).

### 3.5 `reference`

Optional; required whenever any reference observation term (`ref_joint_pos`, `ref_joint_vel`, `clip_phase`, `ref_joint_window`, `ref_anchor_ori_b`), `action.type: "reference_residual"`, `lifecycle.cyclic: true`, or `lifecycle.reference_clock: "time"` is used.

- **File mode** (standard for packaged playback bundles such as `motion.npz`):
  - `file` (req): relative `.npz` path inside the bundle directory. Must contain `joint_names`, `joint_pos`, `joint_vel` (`>= 2` frames; optional `fps` must satisfy `fps * dt ≈ 1`), plus `body_names` and `body_quat_w` when `anchor_body` is set.
  - `sha256` (req): SHA-256 hex digest of the `.npz` file.
  - `anchor_body` (opt): anchor body name (required by `ref_anchor_ori_b`, e.g. `"trunk"`).
- **Baked ONNX buffer mode** (`source: "onnx_buffers"`, used when importing raw SuperMimic exports with baked motion arrays):
  - `source` (req): `"onnx_buffers"`. Requires `onnx.time_step_input` and `onnx.extra_outputs: true`.
  - `tree_joints` (req): unique list of joint names matching baked `_joint_pos` / `_joint_vel`.
  - `bodies` (req): unique list of body names matching baked `_body_quat_w`.
  - `anchor_body` (opt): must appear in `bodies`.
  - `motion_length` (opt): integer `>= 2`.
  - When `mozi.policy.pack` packages a board bundle (non-compact), it extracts baked ONNX buffers into `motion.npz` and writes file-mode `reference`.

### 3.6 `lifecycle`

| Field | Required | Type / Constraints | Meaning |
| --- | --- | --- | --- |
| `start_pose` | Yes | `"reference_first_frame"` \| `"home"` \| `"current"` | `"reference_first_frame"` or `"home"` ramps linearly from the measured pose. `"current"` (get-up) holds the measured pose and may start straight from disarmed; the web start button is then enabled in disarmed, neutral, and hold. Without `reference`, must be `"home"` or `"current"`. |
| `ramp_s` | Yes | Finite float `> 0` | Linear ramp duration (s) from measured joint positions to `start_pose`. |
| `settle_s` | Yes | Finite float `>= 0` | Hold duration (s) at `start_pose` after ramping before inference starts. |
| `end` | Yes | `"hold_after"` \| `"run_until_stopped"` | Finite playback (`hold_after`) or continuous run (`run_until_stopped`). Policies without `reference` or with `cyclic: true` must use `"run_until_stopped"`. |
| `end_policy_s` | Yes | Finite float `>= 0` | Policy tail duration (s) executed after the last reference frame before transitioning into hold (default `2.0` s for non-cyclic SuperMimic playback). |
| `cyclic` | No | Boolean (default `false`) | Seamless reference looping (requires `reference` and `end: "run_until_stopped"`). |
| `reference_clock` | No | `"step"` \| `"time"` (default `"step"`) | `"step"` advances one reference frame per committed inference; `"time"` tracks wall-clock elapsed time (`elapsed / dt`, requires `reference`). |

### 3.7 `safety`

| Field | Required | Type / Constraints | Meaning |
| --- | --- | --- | --- |
| `fall_gravity_z` | Yes | Finite float in `(-1, 1]` | Upper body-gravity-z threshold: inference is skipped while exceeded and sustained excess ends playback into hold. Setting `1` disables the upper check (e.g. handstand). |
| `min_gravity_z` | No | Finite float in `[-1, fall_gravity_z)` (default `-1`, off) | Optional lower attitude window: while body gravity z is below this value, the player holds its last targets and waits without counting as a fall (e.g. waiting to be inverted). |
| `unwrap_joints` | No | List of unique names in `obs_joints` (default `[]`) | Measured joint positions above `+π/2` are shifted by `-2π` before entering `joint_pos` (handles encoder wrap at `±180°`). |

### 3.8 `golden`

Optional object written by `mozi.policy.pack` for packaged playback bundles so the board loader verifies ONNX runtime equivalence before admitting the bundle:

| Field | Required | Type / Constraints | Meaning |
| --- | --- | --- | --- |
| `file` | Yes | Relative `.npz` path (typically `"golden.npz"`) | Archive containing `input` (`[N, obs_dim]`) and expected `output` (`[N, action_dim]`), default 32 samples. |
| `tolerance` | Yes | Finite float `> 0` (typically `1e-4`) | Maximum allowed `max(|infer(input) - output|)` error on load. |

### 3.9 `actuator`

Optional JSON object (default `{}`). `parse_spec()` preserves all keys in `actuator` and, when `kp_fw_legs` is absent and a sibling `motor.json` exists, backfills `kp_fw_legs`, `kp_fw_others`, `kp_fw_per_joint`, `delay_min_ms`, `delay_max_ms`, and `delay_nominal_ms`.

- **UNO Q live RAM gains & BAM HD1910M metadata:** During playback on UNO Q, `_desired_ram_gains()` resolves per-joint integer servo RAM P gains (written via `MZG1` without touching EEPROM and restored on disarm) in priority order:
  1. `kp_fw_per_joint` (`dict[str, float]`; joints absent from the map fall back to `kp_fw_others`, then `kp_fw`, then `5.0`)
  2. `kp_fw_legs` + `kp_fw_others` (split legs vs. arms + head)
  3. `kp_fw` + `kp_fw_arms` (legacy split)
  4. `kp_fw` alone (uniform gain, only when `source != "mozi-supermimic-v1"`)
  Additional hardware/BAM metadata keys commonly recorded here are `motor` (e.g. `"hd1910M"`), `vin_range`, `delay_min_ms`, `delay_max_ms`, and `delay_nominal_ms`.
- **Optional simulation-plant metadata:** Declarative policies trained with an alternate simulator actuator law (for example MuJoCo affine PD) may also store simulator parameters inside `actuator`, such as `type` (`"mujoco_pd"`), `sim_dt`, `effort_limit`, `kp_per_joint`, `kd_per_joint`, `standing_height`, `fall_height_m`, `foot_friction`, and `floor_friction`. These keys are ignored by the UNO Q RAM-gain resolver.

---

## 4. Examples

### 4.1 Built-in velocity wrapper (`python/mozi/models/walk/policy.json`)

```json
{
  "schema": "mozi.policy/v2",
  "role": "velocity",
  "name": "walk",
  "onnx": {
    "file": "walk.onnx",
    "sha256": "<64-hex-sha256>"
  },
  "training_contract": {
    "task": "velocity",
    "observation_names": "base_ang_vel,projected_gravity,joint_pos,joint_vel,actions,command",
    "command_names": "twist",
    "joint_names": "head,right_shoulder_pitch,...,left_ankle_roll",
    "default_joint_pos": "0.000,0.000,-0.087,...,0.000",
    "action_scale": "1.0"
  }
}
```

### 4.2 Packaged SuperMimic playback bundle (`python/mozi/models/shanshenbu/policy.json`, abridged)

```json
{
  "schema": "mozi.policy/v2",
  "role": "playback",
  "name": "shanshenbu",
  "task": "supermimic",
  "source": "mozi-supermimic-v1",
  "deployment_status": "candidate_not_hardware_validated",
  "onnx": {
    "file": "policy.onnx",
    "sha256": "<64-hex-sha256>",
    "input": "obs",
    "output": "actions",
    "time_step_input": "time_step",
    "extra_outputs": true,
    "metadata": {
      "contract_version": "mozi-supermimic-v1",
      "task": "supermimic",
      "task_slot": "motion"
    }
  },
  "dt": 0.02,
  "joints": ["head", "right_shoulder_pitch", "...", "left_ankle_roll"],
  "home": [0.0, 0.0, 0.0],
  "observation": [
    {"term": "gravity", "frame": "body", "history": 8},
    {"term": "gyro", "frame": "body", "filter": "none", "history": 8},
    {"term": "joint_pos", "relative_to": "home", "history": 8},
    {"term": "joint_vel", "history": 8, "source": "encoder_fd"},
    {"term": "last_action", "history": 8},
    {"term": "ref_joint_window", "frames": 10, "stride": 5},
    {"term": "ref_anchor_ori_b", "frames": 10, "stride": 5, "yaw_align": "current"}
  ],
  "action": {
    "type": "default_offset",
    "clip": 3.0,
    "scale": [0.25, 1.05, 0.2],
    "limits": {"head": [-0.785, 0.785]},
    "last_action": "clipped"
  },
  "reference": {
    "file": "motion.npz",
    "sha256": "<64-hex-sha256>",
    "anchor_body": "trunk"
  },
  "lifecycle": {
    "start_pose": "reference_first_frame",
    "ramp_s": 3.0,
    "settle_s": 1.0,
    "end": "hold_after",
    "end_policy_s": 2.0,
    "cyclic": false
  },
  "safety": {"fall_gravity_z": -0.65},
  "actuator": {
    "motor": "hd1910M",
    "kp_fw": 10.0,
    "kp_fw_legs": 16.0,
    "kp_fw_others": 10.0,
    "delay_min_ms": 16.0,
    "delay_max_ms": 48.0,
    "delay_nominal_ms": 24.0,
    "kp_fw_per_joint": {"head": 8.0, "right_hip_roll": 20.0}
  },
  "golden": {"file": "golden.npz", "tolerance": 0.0001}
}
```

### 4.3 Declarative `velocity` policy with split `obs_joints` and `command_limits` (offline / simulation, abridged)

```json
{
  "schema": "mozi.policy/v2",
  "role": "velocity",
  "name": "lower_body_vel",
  "task": "teleop_loco",
  "source": "mozi-teleop-loco-v1",
  "deployment_status": "sim2sim_ready",
  "onnx": {
    "file": "policy.onnx",
    "sha256": "<64-hex-sha256>",
    "input": "obs",
    "output": "actions"
  },
  "dt": 0.02,
  "joints": ["right_hip_pitch", "right_hip_roll", "...", "left_ankle_roll"],
  "home": [-0.18, 0.0, 0.0],
  "obs_joints": ["left_hip_yaw", "left_hip_roll", "...", "head"],
  "obs_home": [0.0, 0.0, 0.0],
  "command_limits": {
    "vx": [-0.35, 0.55],
    "vy": [-0.25, 0.25],
    "vtheta": [-1.1, 1.1]
  },
  "observation": [
    {"term": "gyro", "frame": "body", "filter": "none", "history": 5},
    {"term": "gravity", "frame": "body", "history": 5},
    {"term": "joint_pos", "relative_to": "home", "history": 5},
    {"term": "joint_vel", "history": 5},
    {"term": "last_action", "history": 5},
    {"term": "velocity_command", "history": 5},
    {"term": "gait_phase", "order": "cos_sin", "period_s": 0.5, "active_threshold": 0.05}
  ],
  "action": {
    "type": "default_offset",
    "clip": 4.0,
    "scale": 0.5,
    "limits": null,
    "last_action": "clipped"
  },
  "lifecycle": {
    "start_pose": "home",
    "ramp_s": 2.0,
    "settle_s": 0.0,
    "end": "run_until_stopped",
    "end_policy_s": 0.0,
    "cyclic": false
  },
  "safety": {"fall_gravity_z": -0.45},
  "actuator": {
    "type": "mujoco_pd",
    "sim_dt": 0.005,
    "effort_limit": 1.5,
    "kp_per_joint": {"left_hip_roll": 6.5, "head": 2.5},
    "kd_per_joint": {"left_hip_roll": 0.18, "head": 0.09},
    "delay_nominal_ms": 0.0,
    "standing_height": 0.2429,
    "fall_height_m": 0.14
  }
}
```
