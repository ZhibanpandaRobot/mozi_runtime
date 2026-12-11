"""CPU ONNX actor shared by velocity control and motion playback."""

import math
import os

import numpy as np
import onnxruntime as ort

from mozi.constants import POLICY_INFERENCE_THREADS, POLICY_WARMUP_RUNS
from mozi.policy.graph_opt import _DT_FLOAT, compile_onnx_file
from mozi.policy.spec import PolicyError

INFERENCE_THREADS_ENV = "MOZI_INFERENCE_THREADS"
ORT_SPIN_ENV = "MOZI_ORT_SPIN"
GRAPH_OPT_ENV = "MOZI_GRAPH_OPT"
GLOBAL_TP_ENV = "MOZI_GLOBAL_THREAD_POOL"
_GLOBAL_TP_CONFIGURED: int | None = None


def _ensure_global_thread_pool(threads: int) -> bool:
    """Configure one shared ORT global intra-op pool when enabled by main.py."""
    global _GLOBAL_TP_CONFIGURED
    if os.environ.get(GLOBAL_TP_ENV) != "1":
        return False
    if _GLOBAL_TP_CONFIGURED == threads:
        return True
    if _GLOBAL_TP_CONFIGURED is not None:
        return False
    if not hasattr(ort, "set_global_thread_pool_sizes"):
        return False
    try:
        ort.set_global_thread_pool_sizes(threads, 1)
        _GLOBAL_TP_CONFIGURED = threads
        return True
    except Exception:
        return False


def _inference_threads() -> int:
    raw = os.environ.get(INFERENCE_THREADS_ENV)
    if raw is None:
        return POLICY_INFERENCE_THREADS
    try:
        value = int(raw)
        return value if value >= 1 else POLICY_INFERENCE_THREADS
    except ValueError:
        return POLICY_INFERENCE_THREADS


def _port(ports, name, role):
    if name is None:
        return ports[0]
    for port in ports:
        if port.name == name:
            return port
    raise PolicyError(f"ONNX lacks {role} {name!r}")


class _ParsedPort:
    __slots__ = ("name", "type", "shape")

    def __init__(self, name: str, elem_type: int, dims: list):
        self.name = name
        self.type = "tensor(float)" if elem_type == _DT_FLOAT else f"tensor({elem_type})"
        self.shape = dims


class OnnxActor:
    """One CPU session per model. The control worker owns the batch-one buffers."""

    def __init__(self, path, *, input_name=None, output_name=None, time_step_input=None,
                 extra_outputs=False, observation_dim=None, action_dim=None):
        threads = _inference_threads()
        spin = os.environ.get(ORT_SPIN_ENV, "0")
        options = ort.SessionOptions()
        if _ensure_global_thread_pool(threads):
            options.use_per_session_threads = False
        else:
            options.intra_op_num_threads = threads
            options.inter_op_num_threads = 1
            options.add_session_config_entry("session.intra_op.allow_spinning", spin)
            options.add_session_config_entry("session.inter_op.allow_spinning", "0")
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        options.enable_cpu_mem_arena = os.environ.get("MOZI_ORT_ARENA", "0") == "1"
        options.add_session_config_entry("session.set_denormal_as_zero", "1")

        compiled_bytes = None
        dynamic_batch = False
        parsed = None
        if os.environ.get(GRAPH_OPT_ENV, "1") != "0":
            try:
                parsed, compiled_bytes, dynamic_batch = compile_onnx_file(path)
            except Exception:
                parsed = compiled_bytes = None

        if compiled_bytes is not None and parsed is not None:
            orig_inputs = [_ParsedPort(*p) for p in parsed["inputs"]]
            orig_outputs = [_ParsedPort(*p) for p in parsed["outputs"]]
            self.session = ort.InferenceSession(compiled_bytes, sess_options=options,
                                                providers=["CPUExecutionProvider"])
            inputs, outputs = orig_inputs, orig_outputs
            self._compiled = True
            self._compiled_dynamic_batch = dynamic_batch
        else:
            self.session = ort.InferenceSession(str(path), sess_options=options,
                                                providers=["CPUExecutionProvider"])
            inputs, outputs = self.session.get_inputs(), self.session.get_outputs()
            self._compiled = False
            self._compiled_dynamic_batch = False

        if len(inputs) != (2 if time_step_input is not None else 1) or not outputs:
            raise PolicyError("Unexpected number of ONNX input or output ports")
        if not extra_outputs and len(outputs) != 1:
            raise PolicyError("Expected a single ONNX action output")
        obs = _port(inputs, input_name, "input")
        action = _port(outputs, output_name, "output")
        for node, width, role in ((obs, observation_dim, "input"), (action, action_dim, "output")):
            if (node.type != "tensor(float)" or len(node.shape) != 2
                    or not isinstance(node.shape[1], int) or node.shape[1] <= 0
                    or (width is not None and node.shape[1] != width)):
                raise PolicyError(f"ONNX {role} {node.shape} disagrees with the description width {width}")
            if isinstance(node.shape[0], int) and node.shape[0] != 1:
                raise PolicyError(f"Real-time ONNX {role} must accept batch size 1")
        self.input_name, self.output_name = obs.name, action.name
        self.observation_dim, self.action_dim = obs.shape[1], action.shape[1]
        self.batch = 1 if obs.shape[0] == 1 or action.shape[0] == 1 else None
        self.time_step_input_name = time_step_input
        self._obs_buf = np.zeros((1, self.observation_dim), dtype=np.float32)
        self._out_buf = np.empty((1, self.action_dim), dtype=np.float32)
        self._iob = self.session.io_binding()
        self._iob.bind_cpu_input(self.input_name, self._obs_buf)
        if time_step_input is not None:
            ts = _port(inputs, time_step_input, "time_step input")
            if (ts.name == obs.name or ts.type != "tensor(float)" or len(ts.shape) != 2 or ts.shape[1] != 1
                    or isinstance(ts.shape[0], int) and ts.shape[0] != 1):
                raise PolicyError("ONNX time_step must be a separate float [B, 1] input")
            if ts.shape[0] == 1:
                self.batch = 1
            if not self._compiled:
                self._ts_buf = np.zeros((1, 1), dtype=np.float32)
                self._iob.bind_cpu_input(ts.name, self._ts_buf)
        self._iob.bind_output(self.output_name, "cpu", 0, np.float32, self._out_buf.shape,
                              self._out_buf.ctypes.data)
        for _ in range(POLICY_WARMUP_RUNS):
            self.infer(self._obs_buf)

    def _run_chunk(self, chunk: np.ndarray) -> np.ndarray:
        """Run one batch chunk, fetching only the actor action output."""
        if len(chunk) == 1:
            np.copyto(self._obs_buf, chunk)
            self.session.run_with_iobinding(self._iob)
            return self._out_buf.copy()
        feed = {self.input_name: chunk}
        if self.time_step_input_name is not None and not self._compiled:
            feed[self.time_step_input_name] = np.zeros((len(chunk), 1), dtype=np.float32)
        return self.session.run([self.output_name], feed)[0]

    def infer(self, observation):
        """Stateless actor call; callers own history, action memory and timing."""
        if (type(observation) is np.ndarray and observation.dtype == np.float32
                and observation.shape == (1, self.observation_dim)):
            if not math.isfinite(float(observation.sum())) and not np.isfinite(observation).all():
                raise ValueError(f"Expected finite [N,{self.observation_dim}] observations")
            np.copyto(self._obs_buf, observation)
            self.session.run_with_iobinding(self._iob)
            out = self._out_buf
            if not math.isfinite(float(out.sum())) and not np.isfinite(out).all():
                raise ValueError("Policy returned invalid action shape or values")
            return out.copy()
        value = np.asarray(observation, dtype=np.float32)
        if value.ndim != 2 or not len(value) or value.shape[1] != self.observation_dim or not np.isfinite(value).all():
            raise ValueError(f"Expected finite [N,{self.observation_dim}] observations")
        if self.batch is None or len(value) == 1 or self._compiled_dynamic_batch:
            result = self._run_chunk(value)
        else:
            result = np.concatenate([self._run_chunk(row[None, :]) for row in value])
        if result.shape != (len(value), self.action_dim) or not np.isfinite(result).all():
            raise ValueError("Policy returned invalid action shape or values")
        return result
