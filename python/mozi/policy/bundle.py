"""Load a validated bundle: ONNX session, reference motion and equivalence self-test."""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import onnxruntime as ort

from mozi.policy.actor import OnnxActor
from mozi.policy.orientation import quat_to_mat, wrap_to_pi, yaw_from_quat
from mozi.policy.spec import (CONTRACT_FILE, PUBLIC_SCHEMA, SPEC_FILE,
                              PolicyError, PolicySpec, load_document, parse_spec, public_model)
from mozi.policy.velocity import VelocityBundle, load_velocity

POLICY_DIR_ENV = "MOZI_POLICY_DIR"
REFERENCE_LIMIT_TOLERANCE = 1e-5  # Matches the training-side reference validation.
FPS_DECIMALS = 6  # Rounding of the exported reference frame rate derived from 1 / dt.
QUATERNION_WIDTH = 4  # wxyz.
MIN_QUATERNION_NORM = 1e-6  # A reference anchor quaternion below this norm cannot be normalized.


def default_policy_root() -> Path:
    """Bundles live under python/mozi/models/ unless the environment overrides it."""
    override = os.environ.get(POLICY_DIR_ENV)
    return Path(override) if override else Path(__file__).resolve().parents[1] / "models"


def _extract_onnx_motion_arrays(spec: PolicySpec, session: ort.InferenceSession,
                                input_name: str, time_step_input: str) -> dict:
    """Extract baked reference motion arrays from a SuperMimic ONNX model."""
    from mozi.policy.graph_opt import extract_motion_initializers

    positions = velocities = body_quats = None
    inits = extract_motion_initializers(spec.onnx_path)
    if inits is not None:
        positions = np.asarray(inits["_joint_pos"], dtype=np.float32)
        velocities = np.asarray(inits["_joint_vel"], dtype=np.float32)
        body_quats = np.asarray(inits["_body_quat_w"], dtype=np.float32)
    else:
        try:
            import onnx
            from onnx import numpy_helper

            proto = onnx.load(str(spec.onnx_path))
            raw_inits = {init.name: numpy_helper.to_array(init) for init in proto.graph.initializer}
            if all(key in raw_inits for key in ("_joint_pos", "_joint_vel", "_body_quat_w")):
                positions = np.asarray(raw_inits["_joint_pos"], dtype=np.float32)
                velocities = np.asarray(raw_inits["_joint_vel"], dtype=np.float32)
                body_quats = np.asarray(raw_inits["_body_quat_w"], dtype=np.float32)
        except Exception:
            positions = velocities = body_quats = None

    if positions is None:
        if spec.reference_length is None:
            raise PolicyError("Extracting ONNX motion buffers without onnx requires reference.motion_length")
        output_names = [node.name for node in session.get_outputs()]
        needed = ["joint_pos", "joint_vel", "body_quat_w"]
        missing = [name for name in needed if name not in output_names]
        if missing:
            raise PolicyError(f"ONNX model lacks baked motion outputs: {missing}")
        zeros = np.zeros((1, spec.observation_dim), dtype=np.float32)
        jp_list, jv_list, bq_list = [], [], []
        for step in range(spec.reference_length):
            jp, jv, bq = session.run(
                needed,
                {input_name: zeros, time_step_input: np.array([[float(step)]], dtype=np.float32)},
            )
            jp_list.append(jp[0])
            jv_list.append(jv[0])
            bq_list.append(bq[0])
        positions = np.stack(jp_list, axis=0).astype(np.float32)
        velocities = np.stack(jv_list, axis=0).astype(np.float32)
        body_quats = np.stack(bq_list, axis=0).astype(np.float32)

    if spec.reference_length is not None and len(positions) != spec.reference_length:
        raise PolicyError(
            f"Baked motion length {len(positions)} disagrees with description {spec.reference_length}"
        )
    return {
        "fps": np.float64(round(1.0 / spec.dt, FPS_DECIMALS)),
        "joint_names": np.asarray(spec.reference_tree_joints),
        "joint_pos": positions,
        "joint_vel": velocities,
        "body_names": np.asarray(spec.reference_bodies),
        "body_quat_w": body_quats,
    }


class ReferenceMotion:
    """Policy-ordered reference joint positions/velocities and optional anchor orientations."""

    def __init__(self, spec: PolicySpec, arrays: dict | None = None):
        """Load, validate and reorder reference frames into policy joint order."""
        if arrays is None:
            with np.load(spec.reference_path, allow_pickle=False) as data:
                for key in ("joint_names", "joint_pos", "joint_vel"):
                    if key not in data.files:
                        raise PolicyError(f"Reference motion lacks {key}")
                names = [str(name) for name in data["joint_names"].tolist()]
                positions = np.asarray(data["joint_pos"], dtype=np.float64)
                velocities = np.asarray(data["joint_vel"], dtype=np.float64)
                fps = float(data["fps"]) if "fps" in data.files else None
                body_names = ([str(name) for name in data["body_names"].tolist()]
                              if "body_names" in data.files else None)
                body_quats = (np.asarray(data["body_quat_w"], dtype=np.float64)
                              if "body_quat_w" in data.files else None)
        else:
            for key in ("joint_names", "joint_pos", "joint_vel"):
                if key not in arrays:
                    raise PolicyError(f"Reference motion lacks {key}")
            names = [str(name) for name in np.asarray(arrays["joint_names"]).tolist()]
            positions = np.asarray(arrays["joint_pos"], dtype=np.float64)
            velocities = np.asarray(arrays["joint_vel"], dtype=np.float64)
            fps = float(arrays["fps"]) if "fps" in arrays and arrays["fps"] is not None else None
            body_names = ([str(name) for name in np.asarray(arrays["body_names"]).tolist()]
                          if "body_names" in arrays and arrays["body_names"] is not None else None)
            body_quats = (np.asarray(arrays["body_quat_w"], dtype=np.float64)
                          if "body_quat_w" in arrays and arrays["body_quat_w"] is not None else None)

        if len(set(names)) != len(names):
            raise PolicyError("Reference joint names must be unique")
        missing = [name for name in spec.joints if name not in names]
        if missing:
            raise PolicyError(f"Reference motion lacks policy joints: {missing}")
        frames = len(positions)
        if frames < 2 or positions.shape != (frames, len(names)) or velocities.shape != positions.shape:
            raise PolicyError("Reference arrays must be [frames, joints] with at least two frames")
        if not np.isfinite(positions).all() or not np.isfinite(velocities).all():
            raise PolicyError("Reference motion contains non-finite values")
        if fps is not None and not np.isclose(fps * spec.dt, 1.0):
            raise PolicyError(f"Reference rate {fps} Hz differs from policy dt {spec.dt}")
        order = [names.index(name) for name in spec.joints]
        self.positions = positions[:, order].astype(np.float32)
        self.positions_rel_home = np.ascontiguousarray(self.positions - spec.home, dtype=np.float32)
        self.velocities = velocities[:, order].astype(np.float32)
        self.joint_pos_vel = np.ascontiguousarray(
            np.concatenate((self.positions, self.velocities), axis=-1), dtype=np.float32
        )
        self.frames = frames
        self._window_offsets_cache: dict[tuple[int, int], np.ndarray] = {}
        self._static_window_cache: dict[tuple[int, int], tuple[np.ndarray, np.ndarray | None]] = {}
        if spec.action_low is not None and (
                np.any(self.positions < spec.action_low - REFERENCE_LIMIT_TOLERANCE) or
                np.any(self.positions > spec.action_high + REFERENCE_LIMIT_TOLERANCE)):
            raise PolicyError("Reference motion exceeds the policy joint limits")

        self.anchor_quats: np.ndarray | None = None
        self.anchor_mats_2col: np.ndarray | None = None
        self.anchor_yaws: np.ndarray | None = None
        self.initial_anchor_yaw: float = 0.0
        self.clip_yaw_delta: float = 0.0
        if spec.reference_anchor_body is not None:
            if body_names is None or body_quats is None:
                raise PolicyError("Reference motion lacks body_names or body_quat_w for anchor orientation")
            if len(set(body_names)) != len(body_names):
                raise PolicyError("Reference body names must be unique")
            if spec.reference_anchor_body not in body_names:
                raise PolicyError(f"Reference motion lacks anchor body: {spec.reference_anchor_body}")
            if body_quats.shape != (frames, len(body_names), QUATERNION_WIDTH) or not np.isfinite(body_quats).all():
                raise PolicyError("Reference body_quat_w must be finite [frames, bodies, 4]")
            anchor_idx = body_names.index(spec.reference_anchor_body)
            anchor_quats = body_quats[:, anchor_idx].astype(np.float64)
            if np.any(np.linalg.norm(anchor_quats, axis=-1) < MIN_QUATERNION_NORM):
                raise PolicyError("Reference anchor quaternions contain near-zero norm")
            self.anchor_quats = anchor_quats
            self.anchor_mats_2col = np.ascontiguousarray(quat_to_mat(anchor_quats)[:, :, :2], dtype=np.float64)
            self.anchor_rot6d_f32 = np.ascontiguousarray(self.anchor_mats_2col.reshape(frames, 6), dtype=np.float32)
            qw, qx, qy, qz = anchor_quats[:, 0], anchor_quats[:, 1], anchor_quats[:, 2], anchor_quats[:, 3]
            self.anchor_yaws = np.ascontiguousarray(
                np.arctan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz)), dtype=np.float64
            )
            self.initial_anchor_yaw = float(self.anchor_yaws[0])
            self.clip_yaw_delta = wrap_to_pi(float(self.anchor_yaws[-1]) - self.initial_anchor_yaw)

        self._reference_path = spec.reference_path if arrays is None else None
        self._spec_dt = spec.dt
        if arrays is not None:
            self._export_arrays = {
                "fps": np.float64(fps if fps is not None else round(1.0 / spec.dt, FPS_DECIMALS)),
                "joint_names": np.asarray(names),
                "joint_pos": positions.astype(np.float32),
                "joint_vel": velocities.astype(np.float32),
            }
            if body_names is not None and body_quats is not None:
                self._export_arrays["body_names"] = np.asarray(body_names)
                self._export_arrays["body_quat_w"] = body_quats.astype(np.float32)
        else:
            self._export_arrays = None

    @classmethod
    def from_onnx_buffers(cls, spec: PolicySpec, session: ort.InferenceSession,
                          input_name: str, time_step_input: str) -> ReferenceMotion:
        """Load reference motion from baked SuperMimic ONNX buffers."""
        return cls(spec, arrays=_extract_onnx_motion_arrays(spec, session, input_name, time_step_input))

    def export_arrays(self) -> dict:
        """Return np.savez-compatible arrays preserving joint/body metadata."""
        if self._export_arrays is not None:
            return dict(self._export_arrays)
        with np.load(self._reference_path, allow_pickle=False) as data:
            out = {
                "fps": np.float64(float(data["fps"]) if "fps" in data.files else round(1.0 / self._spec_dt, FPS_DECIMALS)),
                "joint_names": np.asarray([str(n) for n in data["joint_names"].tolist()]),
                "joint_pos": np.asarray(data["joint_pos"], dtype=np.float32),
                "joint_vel": np.asarray(data["joint_vel"], dtype=np.float32),
            }
            if "body_names" in data.files and "body_quat_w" in data.files:
                out["body_names"] = np.asarray([str(n) for n in data["body_names"].tolist()])
                out["body_quat_w"] = np.asarray(data["body_quat_w"], dtype=np.float32)
            return out

    def index(self, step):
        """Map a playback step to a bounded reference frame index."""
        return min(max(int(step), 0), self.frames - 1)

    def window_indices(self, step: int, frames: int, stride: int, cyclic: bool, loop_yaw_offset: float = 0.0):
        """Return ``(frame_indices, yaw_shifts_or_None)`` for a strided future lookahead window."""
        base = max(int(step), 0)
        key = (frames, stride)
        offsets = self._window_offsets_cache.get(key)
        if offsets is None:
            offsets = np.arange(frames, dtype=np.intp) * stride
            self._window_offsets_cache[key] = offsets
        if cyclic:
            raw_t = base + offsets
            n_wraps = raw_t // self.frames
            idx = raw_t % self.frames
            yaw_shifts = float(loop_yaw_offset) + n_wraps.astype(np.float64) * self.clip_yaw_delta
            return idx, yaw_shifts
        if base + int(offsets[-1]) < self.frames:
            return base + offsets, None
        return np.minimum(base + offsets, self.frames - 1), None

    def static_windows(self, frames: int, stride: int) -> tuple[np.ndarray, np.ndarray | None]:
        """Lazily build contiguous per-step (joint_window, anchor_rot6d_window) tables for non-cyclic playback."""
        key = (frames, stride)
        cached = self._static_window_cache.get(key)
        if cached is not None:
            return cached
        all_idx = np.minimum(
            np.arange(self.frames, dtype=np.intp)[:, None] + np.arange(frames, dtype=np.intp)[None, :] * stride,
            self.frames - 1,
        )  # (F, frames)
        jw = np.ascontiguousarray(self.joint_pos_vel[all_idx].reshape(self.frames, -1), dtype=np.float32)
        aw = (
            np.ascontiguousarray(self.anchor_rot6d_f32[all_idx], dtype=np.float32)
            if getattr(self, "anchor_rot6d_f32", None) is not None else None
        )
        res = (jw, aw)
        if self.frames <= 4096:
            self._static_window_cache[key] = res
        return res


class PolicyBundle(OnnxActor):
    """Immutable, shareable policy resources; per-run state lives in PolicyPlayer."""

    role = "playback"

    def __init__(self, spec: PolicySpec):
        """Create and validate the configured inference session."""
        self.spec = spec
        self.role = spec.role
        super().__init__(spec.onnx_path, input_name=spec.onnx_input_name, output_name=spec.onnx_output_name,
                         time_step_input=spec.onnx_time_step_input, extra_outputs=spec.onnx_extra_outputs,
                         observation_dim=spec.observation_dim, action_dim=len(spec.joints))
        metadata = self.session.get_modelmeta().custom_metadata_map
        mismatched = [key for key, value in spec.onnx_metadata.items() if metadata.get(key) != value]
        if mismatched:
            raise PolicyError(f"ONNX metadata differs from the description: {mismatched}")
        if spec.reference_source == "onnx_buffers":
            self.reference = ReferenceMotion.from_onnx_buffers(
                spec, self.session, self.input_name, self.time_step_input_name,
            )
        elif spec.reference_path is not None:
            self.reference = ReferenceMotion(spec)
        else:
            self.reference = None
        self.golden_error = self.self_test()
        reference = self.reference
        self._summary = {
            **self.spec.summary(), "role": self.role,
            "frames": reference.frames if reference else None,
            "duration_s": (reference.frames - 1) * self.spec.dt if reference else None,
            "golden_error": self.golden_error,
        }

    @property
    def name(self):
        """Expose the policy name from its validated specification."""
        return self.spec.name

    @property
    def end_steps(self):
        """Total policy steps for finite clips; None for policies that run until stopped."""
        if self.spec.end != "hold_after" or self.reference is None:
            return None
        return self.reference.frames - 1 + round(self.spec.end_policy_s / self.spec.dt)

    def start_pose(self):
        """Policy-ordered start pose: first reference frame or the trained home pose."""
        if self.spec.start_pose == "reference_first_frame":
            return self.reference.positions[0].copy()
        return self.spec.home.copy()

    def self_test(self):
        """Compare exported golden vectors; without them only check shape and finiteness."""
        if self.spec.golden_path is None:
            self.infer(np.zeros((1, self.spec.observation_dim), dtype=np.float32))
            return None
        with np.load(self.spec.golden_path, allow_pickle=False) as data:
            inputs = np.asarray(data["input"], dtype=np.float32)
            expected = np.asarray(data["output"], dtype=np.float32)
        if inputs.ndim != 2 or inputs.shape[1] != self.spec.observation_dim or expected.shape != (
                len(inputs), len(self.spec.joints)):
            raise PolicyError("Golden vectors disagree with the description dimensions")
        error = float(np.max(np.abs(self.infer(inputs) - expected)))
        if not error <= self.spec.golden_tolerance:
            raise PolicyError(f"Golden equivalence failed: {error} > {self.spec.golden_tolerance}")
        return error

    def summary(self):
        """Return the public bundle description for status reporting."""
        return dict(self._summary)


def load_bundle(root, *, allow_recovery: bool = False):
    """Select the trained contract before admitting a model to the runtime registry."""
    root = Path(root)
    selected = root if root.is_file() else None
    if selected is not None:
        root = selected.parent
    model = selected if selected is not None and selected.suffix.lower() == ".onnx" else None
    if selected is not None and model is None:
        if selected.name not in {SPEC_FILE, CONTRACT_FILE}:
            raise PolicyError(f"Expected {SPEC_FILE}, {CONTRACT_FILE} or an ONNX file")
        descriptor = selected
    else:
        descriptor = root / SPEC_FILE
        if not descriptor.exists():
            descriptor = root / CONTRACT_FILE
    if not descriptor.exists():
        if model is None and not any(root.glob("*.onnx")):
            raise PolicyError(f"No policy description or model in {root}")
        return load_velocity(model or root)
    doc = json.loads(descriptor.read_text(encoding="utf-8"))
    if not isinstance(doc, dict):
        raise PolicyError("Policy description must be a JSON object")
    if doc.get("schema") == PUBLIC_SCHEMA:
        declared = public_model(root, doc)
        if model is not None and model.resolve() != declared.resolve():
            raise PolicyError("Selected ONNX differs from policy.json")
        if doc["role"] == "recovery":
            if not allow_recovery or "observation" not in doc:
                raise PolicyError("Recovery has no validated UNO Q controller")
        elif doc["role"] == "velocity" and "observation" not in doc:
            contract = doc.get("training_contract")
            if not isinstance(contract, dict) or contract.get("task") != "velocity":
                raise PolicyError("Unsupported velocity training contract")
            return VelocityBundle(declared, contract, name=doc.get("name") or root.name)
    elif "schema" not in doc and doc.get("task") == "velocity":   # VelocityBundle accepts the 63-D layout only
        return load_velocity(model or root, doc)
    spec = parse_spec(root, load_document(root, doc))
    if model is not None and model.resolve() != spec.onnx_path.resolve():
        raise PolicyError("Selected ONNX differs from the model named by the policy description")
    return PolicyBundle(spec)


def _bundle_dir_signature(directory: Path) -> tuple:
    """Fast metadata signature (relative path, byte size, mtime_ns) of all files in one bundle folder."""
    items = []
    for path in sorted(directory.rglob("*")):
        if path.is_file():
            st = path.stat()
            items.append((str(path.relative_to(directory)), st.st_size, st.st_mtime_ns))
    return tuple(items)


def load_policies(root=None, *, existing: dict | None = None):
    """Load every bundle directory; reuse unchanged bundles when ``existing`` is provided."""
    root = Path(root) if root is not None else default_policy_root()
    bundles, errors = {}, {}
    if not root.is_dir():
        return bundles, errors
    by_dir: dict[Path, object] = {}
    if existing:
        for b in existing.values():
            b_dir = getattr(getattr(b, "spec", None), "root", None) or getattr(b, "path", Path()).parent
            if b_dir is not None:
                by_dir[Path(b_dir).resolve()] = b
    for directory in sorted(
        path for path in root.iterdir()
        if path.is_dir() and not path.name.startswith(".") and path.name != "__pycache__"
    ):
        try:
            resolved_dir = directory.resolve()
            sig = _bundle_dir_signature(resolved_dir)
            cached = by_dir.get(resolved_dir)
            if cached is not None and getattr(cached, "_dir_signature", None) == sig:
                bundle = cached
            else:
                bundle = load_bundle(directory)
                bundle._dir_signature = sig
        except Exception as exc:  # Report every failure; one bad bundle must not stop the robot app.
            errors[directory.name] = f"{type(exc).__name__}: {exc}"
            continue
        if bundle.name in bundles:
            errors[directory.name] = f"Duplicate policy name {bundle.name!r}"
            continue
        bundles[bundle.name] = bundle
    return bundles, errors
