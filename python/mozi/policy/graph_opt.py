"""Zero-dependency ONNX wire parser, motion-buffer reader and graph compiler.

The UNO Q runtime container ships ``onnxruntime`` and ``numpy`` without the heavy
``onnx`` protobuf package. This module parses and emits standard ONNX protobuf wire
streams directly in pure Python + NumPy so ``OnnxActor`` can:
  1. Extract baked SuperMimic reference motion initializers without running 500+
     fallback ``InferenceSession.run`` calls when ``onnx`` is absent.
  2. Compile redundant PyTorch export graphs in memory before ``InferenceSession``
     creation while preserving on-disk ``.onnx`` files, SHA-256 hashes and custom
     model metadata:
       * SuperMimic ``MultiEncoderAE`` (197 nodes -> 25 ``MatMul+Add+LayerNorm+Gelu``
         nodes; folds static history permutation, normalizers and unused motion outputs).
       * Symmetric velocity MLP ``walk.onnx`` (24 dual-branch nodes -> 13 single
         Batch-2 ``MatMul+Add+Elu`` nodes, halving weight memory traffic).
       * Standard normalized ELU MLP (folds input normalizer into layer 0 and emits
         prepack-friendly ``MatMul+Add``).
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import struct
import tempfile

import numpy as np

# TensorProto.DataType constants (onnx.proto3)
_DT_FLOAT = 1
_DT_INT32 = 6
_DT_INT64 = 7
_DT_DOUBLE = 11
_NP_TO_ONNX_DT = {
    np.dtype(np.float32): _DT_FLOAT,
    np.dtype(np.int32): _DT_INT32,
    np.dtype(np.int64): _DT_INT64,
    np.dtype(np.float64): _DT_DOUBLE,
}
_ONNX_DT_TO_NP = {v: k for k, v in _NP_TO_ONNX_DT.items()}


# ---- Minimal Protobuf wire decoder ------------------------------------------------

def _read_varint(buf: memoryview, pos: int) -> tuple[int, int]:
    b = buf[pos]
    if b < 0x80:
        return b, pos + 1
    result = b & 0x7F
    pos += 1
    shift = 7
    while True:
        b = buf[pos]
        pos += 1
        result |= (b & 0x7F) << shift
        if b < 0x80:
            return result, pos
        shift += 7


def _signed64(val: int) -> int:
    return val - (1 << 64) if val & (1 << 63) else val


def _iter_fields(buf: memoryview):
    pos = 0
    n = len(buf)
    while pos < n:
        tag, pos = _read_varint(buf, pos)
        field_num = tag >> 3
        wire_type = tag & 0x7
        if wire_type == 0:
            val, pos = _read_varint(buf, pos)
            yield field_num, wire_type, val
        elif wire_type == 1:
            yield field_num, wire_type, buf[pos:pos + 8]
            pos += 8
        elif wire_type == 2:
            length, pos = _read_varint(buf, pos)
            yield field_num, wire_type, buf[pos:pos + length]
            pos += length
        elif wire_type == 5:
            yield field_num, wire_type, buf[pos:pos + 4]
            pos += 4
        else:
            raise ValueError(f"Unsupported protobuf wire type {wire_type}")


def _parse_packed_varints(buf: memoryview) -> list[int]:
    out = []
    pos = 0
    n = len(buf)
    while pos < n:
        v, pos = _read_varint(buf, pos)
        out.append(_signed64(v))
    return out


_MOTION_TENSOR_NAMES = frozenset({
    "_joint_pos", "_joint_vel", "_body_pos_w", "_body_quat_w", "_body_lin_vel_w", "_body_ang_vel_w",
})


def _parse_tensor(buf: memoryview, wanted_names: set[str] | None = None,
                  skip_names: frozenset[str] | None = None) -> tuple[str, np.ndarray | None]:
    dims: list[int] = []
    data_type = 0
    name = ""
    raw_data: memoryview | None = None
    float_chunks: list[bytes] = []
    int32_vals: list[int] = []
    int64_vals: list[int] = []
    double_chunks: list[bytes] = []

    for fnum, wtype, val in _iter_fields(buf):
        if fnum == 8 and wtype == 2:
            name = bytes(val).decode("utf-8")
            if wanted_names is not None and name not in wanted_names:
                return name, None
            if skip_names is not None and name in skip_names:
                return name, None
        elif fnum == 1:
            if wtype == 0:
                dims.append(_signed64(val))
            elif wtype == 2:
                dims.extend(_parse_packed_varints(val))
        elif fnum == 2 and wtype == 0:
            data_type = val
        elif fnum == 9 and wtype == 2:
            raw_data = val
        elif fnum == 4:
            float_chunks.append(bytes(val))
        elif fnum == 5:
            if wtype == 0:
                int32_vals.append(_signed64(val))
            elif wtype == 2:
                int32_vals.extend(_parse_packed_varints(val))
        elif fnum == 7:
            if wtype == 0:
                int64_vals.append(_signed64(val))
            elif wtype == 2:
                int64_vals.extend(_parse_packed_varints(val))
        elif fnum == 10:
            double_chunks.append(bytes(val))

    if wanted_names is not None and name not in wanted_names:
        return name, None
    dtype = _ONNX_DT_TO_NP.get(data_type)
    if dtype is None:
        return name, None
    shape = tuple(dims)
    if raw_data is not None:
        arr = np.frombuffer(raw_data, dtype=dtype).reshape(shape).copy()
    elif float_chunks:
        arr = np.frombuffer(b"".join(float_chunks), dtype=np.float32).reshape(shape).copy()
    elif int64_vals:
        arr = np.array(int64_vals, dtype=np.int64).reshape(shape)
    elif int32_vals:
        arr = np.array(int32_vals, dtype=np.int32).reshape(shape)
    elif double_chunks:
        arr = np.frombuffer(b"".join(double_chunks), dtype=np.float64).reshape(shape).copy()
    else:
        arr = np.empty(shape, dtype=dtype)
    return name, arr


def _parse_value_info(buf: memoryview) -> tuple[str, int, list[int | str | None]]:
    name = ""
    elem_type = 0
    dims: list[int | str | None] = []
    for fnum, wtype, val in _iter_fields(buf):
        if fnum == 1 and wtype == 2:
            name = bytes(val).decode("utf-8")
        elif fnum == 2 and wtype == 2:
            for tfnum, twtype, tval in _iter_fields(val):
                if tfnum == 1 and twtype == 2:  # tensor_type
                    for ttfnum, ttwtype, ttval in _iter_fields(tval):
                        if ttfnum == 1 and ttwtype == 0:
                            elem_type = ttval
                        elif ttfnum == 2 and ttwtype == 2:  # shape
                            for sfnum, swtype, sval in _iter_fields(ttval):
                                if sfnum == 1 and swtype == 2:  # dim
                                    dim_entry: int | str | None = None
                                    for dfnum, dwtype, dval in _iter_fields(sval):
                                        if dfnum == 1 and dwtype == 0:
                                            dim_entry = _signed64(dval)
                                        elif dfnum == 2 and dwtype == 2:
                                            dim_entry = bytes(dval).decode("utf-8")
                                    dims.append(dim_entry)
    return name, elem_type, dims


def _parse_attribute(buf: memoryview) -> tuple[str, object]:
    name = ""
    value: object = None
    ints: list[int] = []
    floats: list[float] = []
    has_ints = False
    has_floats = False
    for fnum, wtype, val in _iter_fields(buf):
        if fnum == 1 and wtype == 2:
            name = bytes(val).decode("utf-8")
        elif fnum == 2 and wtype == 5:
            value = struct.unpack("<f", val)[0]
        elif fnum == 3 and wtype == 0:
            value = _signed64(val)
        elif fnum == 4 and wtype == 2:
            value = bytes(val)
        elif fnum == 5 and wtype == 2:
            _, value = _parse_tensor(val)
        elif fnum == 7:
            has_floats = True
            if wtype == 5:
                floats.append(struct.unpack("<f", val)[0])
            elif wtype == 2:
                floats.extend(np.frombuffer(val, dtype=np.float32).tolist())
        elif fnum == 8:
            has_ints = True
            if wtype == 0:
                ints.append(_signed64(val))
            elif wtype == 2:
                ints.extend(_parse_packed_varints(val))
    if has_ints:
        value = ints
    elif has_floats:
        value = floats
    return name, value


def _parse_node(buf: memoryview) -> dict:
    inputs: list[str] = []
    outputs: list[str] = []
    name = ""
    op_type = ""
    domain = ""
    raw_attrs: list[memoryview] = []
    for fnum, wtype, val in _iter_fields(buf):
        if fnum == 1 and wtype == 2:
            inputs.append(bytes(val).decode("utf-8"))
        elif fnum == 2 and wtype == 2:
            outputs.append(bytes(val).decode("utf-8"))
        elif fnum == 3 and wtype == 2:
            name = bytes(val).decode("utf-8")
        elif fnum == 4 and wtype == 2:
            op_type = bytes(val).decode("utf-8")
        elif fnum == 7 and wtype == 2:
            domain = bytes(val).decode("utf-8")
        elif fnum == 5 and wtype == 2:
            raw_attrs.append(val)
    attrs: dict[str, object] = {}
    if op_type == "Constant" and raw_attrs:
        for aval in raw_attrs:
            ak, av = _parse_attribute(aval)
            attrs[ak] = av
    return {"name": name, "op_type": op_type, "domain": domain,
            "input": inputs, "output": outputs, "attrs": attrs}


def extract_motion_initializers(onnx_path: Path, keys: tuple[str, ...] = ("_joint_pos", "_joint_vel", "_body_quat_w")) -> dict[str, np.ndarray] | None:
    """Read named TensorProto initializers directly from an ONNX file without ``onnx``."""
    try:
        raw = memoryview(Path(onnx_path).read_bytes())
        wanted = set(keys)
        found: dict[str, np.ndarray] = {}
        for fnum, wtype, val in _iter_fields(raw):
            if fnum == 7 and wtype == 2:  # ModelProto.graph
                for gfnum, gwtype, gval in _iter_fields(val):
                    if gfnum == 5 and gwtype == 2:  # GraphProto.initializer
                        tname, tarr = _parse_tensor(gval, wanted_names=wanted)
                        if tarr is not None:
                            found[tname] = tarr
                            if len(found) == len(wanted):
                                return found
        return found if len(found) == len(wanted) else None
    except Exception:
        return None


def parse_onnx_proto(raw_bytes: bytes) -> dict:
    """Parse ONNX ModelProto structure, initializers and custom metadata."""
    view = memoryview(raw_bytes)
    ir_version = 8
    opsets: list[tuple[str, int]] = []
    metadata_props: list[tuple[str, str]] = []
    nodes: list[dict] = []
    inits: dict[str, np.ndarray] = {}
    inputs: list[tuple[str, int, list]] = []
    outputs: list[tuple[str, int, list]] = []
    graph_name = "graph"

    for fnum, wtype, val in _iter_fields(view):
        if fnum == 1 and wtype == 0:
            ir_version = _signed64(val)
        elif fnum == 8 and wtype == 2:
            dom, ver = "", 0
            for ofnum, owtype, oval in _iter_fields(val):
                if ofnum == 1 and owtype == 2:
                    dom = bytes(oval).decode("utf-8")
                elif ofnum == 2 and owtype == 0:
                    ver = _signed64(oval)
            opsets.append((dom, ver))
        elif fnum == 14 and wtype == 2:
            k, v = "", ""
            for mfnum, mwtype, mval in _iter_fields(val):
                if mfnum == 1 and mwtype == 2:
                    k = bytes(mval).decode("utf-8")
                elif mfnum == 2 and mwtype == 2:
                    v = bytes(mval).decode("utf-8")
            metadata_props.append((k, v))
        elif fnum == 7 and wtype == 2:
            for gfnum, gwtype, gval in _iter_fields(val):
                if gfnum == 1 and gwtype == 2:
                    nodes.append(_parse_node(gval))
                elif gfnum == 2 and gwtype == 2:
                    graph_name = bytes(gval).decode("utf-8")
                elif gfnum == 5 and gwtype == 2:
                    tname, tarr = _parse_tensor(gval, skip_names=_MOTION_TENSOR_NAMES)
                    if tarr is not None:
                        inits[tname] = tarr
                elif gfnum == 11 and gwtype == 2:
                    inputs.append(_parse_value_info(gval))
                elif gfnum == 12 and gwtype == 2:
                    outputs.append(_parse_value_info(gval))

    return {
        "ir_version": ir_version,
        "opsets": opsets,
        "metadata_props": metadata_props,
        "metadata_map": dict(metadata_props),
        "graph_name": graph_name,
        "nodes": nodes,
        "initializers": inits,
        "inputs": inputs,
        "outputs": outputs,
    }


# ---- Minimal Protobuf wire encoder ------------------------------------------------

def _enc_varint(val: int) -> bytes:
    if val < 0:
        val += 1 << 64
    out = bytearray()
    while val > 0x7F:
        out.append((val & 0x7F) | 0x80)
        val >>= 7
    out.append(val & 0x7F)
    return bytes(out)


def _enc_tag(field_num: int, wire_type: int) -> bytes:
    return _enc_varint((field_num << 3) | wire_type)


def _enc_bytes_field(field_num: int, payload: bytes) -> bytes:
    return _enc_tag(field_num, 2) + _enc_varint(len(payload)) + payload


def _enc_str_field(field_num: int, text: str) -> bytes:
    return _enc_bytes_field(field_num, text.encode("utf-8"))


def _enc_int_field(field_num: int, val: int) -> bytes:
    return _enc_tag(field_num, 0) + _enc_varint(val)


def _enc_tensor(name: str, arr: np.ndarray) -> bytes:
    arr = np.ascontiguousarray(arr)
    dt = _NP_TO_ONNX_DT[arr.dtype]
    parts = [_enc_int_field(1, int(d)) for d in arr.shape]
    parts.append(_enc_int_field(2, dt))
    parts.append(_enc_str_field(8, name))
    parts.append(_enc_bytes_field(9, arr.tobytes()))
    return b"".join(parts)


def _enc_value_info(name: str, elem_type: int, dims: list[int | str]) -> bytes:
    dim_msgs = []
    for d in dims:
        if isinstance(d, int):
            dim_msgs.append(_enc_bytes_field(1, _enc_int_field(1, d)))
        else:
            dim_msgs.append(_enc_bytes_field(1, _enc_str_field(2, str(d))))
    shape_msg = b"".join(dim_msgs)
    tensor_type_msg = _enc_int_field(1, elem_type) + _enc_bytes_field(2, shape_msg)
    type_msg = _enc_bytes_field(1, tensor_type_msg)
    return _enc_str_field(1, name) + _enc_bytes_field(2, type_msg)


def _enc_attr_int(name: str, val: int) -> bytes:
    # AttributeProto.INT == 2
    return _enc_str_field(1, name) + _enc_int_field(3, val) + _enc_int_field(20, 2)


def _enc_attr_float(name: str, val: float) -> bytes:
    # AttributeProto.FLOAT == 1
    return _enc_str_field(1, name) + _enc_tag(2, 5) + struct.pack("<f", val) + _enc_int_field(20, 1)


def _enc_node(op_type: str, inputs: list[str], outputs: list[str], *, domain: str = "",
              int_attrs: dict[str, int] | None = None, float_attrs: dict[str, float] | None = None) -> bytes:
    parts = [_enc_str_field(1, x) for x in inputs]
    parts.extend(_enc_str_field(2, y) for y in outputs)
    parts.append(_enc_str_field(4, op_type))
    if domain:
        parts.append(_enc_str_field(7, domain))
    if int_attrs:
        for k, v in int_attrs.items():
            parts.append(_enc_bytes_field(5, _enc_attr_int(k, v)))
    if float_attrs:
        for k, v in float_attrs.items():
            parts.append(_enc_bytes_field(5, _enc_attr_float(k, v)))
    return b"".join(parts)


def _enc_model(
    *,
    ir_version: int,
    opset_version: int,
    graph_name: str,
    inputs: list[tuple[str, int, list[int | str]]],
    outputs: list[tuple[str, int, list[int | str]]],
    nodes: list[bytes],
    initializers: list[tuple[str, np.ndarray]],
    metadata_props: list[tuple[str, str]],
) -> bytes:
    g_parts = [_enc_bytes_field(1, n) for n in nodes]
    g_parts.append(_enc_str_field(2, graph_name))
    g_parts.extend(_enc_bytes_field(5, _enc_tensor(name, arr)) for name, arr in initializers)
    g_parts.extend(_enc_bytes_field(11, _enc_value_info(n, et, sh)) for n, et, sh in inputs)
    g_parts.extend(_enc_bytes_field(12, _enc_value_info(n, et, sh)) for n, et, sh in outputs)
    graph_bytes = b"".join(g_parts)

    opset_bytes = _enc_str_field(1, "") + _enc_int_field(2, opset_version)
    m_parts = [
        _enc_int_field(1, ir_version),
        _enc_str_field(2, "mozi_graph_opt"),
        _enc_bytes_field(7, graph_bytes),
        _enc_bytes_field(8, opset_bytes),
    ]
    for k, v in metadata_props:
        m_parts.append(_enc_bytes_field(14, _enc_str_field(1, k) + _enc_str_field(2, v)))
    return b"".join(m_parts)


# ---- Graph-family compilers -------------------------------------------------------

def _find_norm_std(nodes: list[dict], inits: dict[str, np.ndarray], mean_name: str) -> np.ndarray | None:
    sub_out = None
    for n in nodes:
        if n["op_type"] == "Sub" and len(n["input"]) == 2 and n["input"][1] == mean_name:
            sub_out = n["output"][0]
            break
    if sub_out is None:
        return None
    for n in nodes:
        if n["op_type"] == "Div" and len(n["input"]) == 2 and n["input"][0] == sub_out:
            return inits.get(n["input"][1])
    return None


def _compile_supermimic(parsed: dict) -> tuple[bytes, bool] | None:
    inits = parsed["initializers"]
    nodes = parsed["nodes"]
    meta = parsed["metadata_map"]
    required = (
        "actor.obs_normalizer._mean",
        "actor.goal_normalizer._mean",
        "actor.encoder.0.weight", "actor.encoder.0.bias",
        "actor.encoder.1.weight", "actor.encoder.1.bias",
        "actor.encoder.3.weight", "actor.encoder.3.bias",
        "actor.encoder.4.weight", "actor.encoder.4.bias",
        "actor.encoder.6.weight", "actor.encoder.6.bias",
        "actor.history_encoder.0.weight", "actor.history_encoder.0.bias",
        "actor.history_encoder.1.weight", "actor.history_encoder.1.bias",
        "actor.decoder.0.weight", "actor.decoder.0.bias",
        "actor.decoder.1.weight", "actor.decoder.1.bias",
        "actor.decoder.3.weight", "actor.decoder.3.bias",
        "actor.decoder.4.weight", "actor.decoder.4.bias",
        "actor.decoder.6.weight", "actor.decoder.6.bias",
    )
    if not all(k in inits for k in required):
        return None
    if "history_length" not in meta or "term_widths" not in meta:
        return None

    import json
    hist_len = int(meta["history_length"])
    term_widths = [int(x) for x in json.loads(meta["term_widths"])]
    proprio_dim = sum(term_widths)
    hist_total = hist_len * proprio_dim

    obs_std_arr = _find_norm_std(nodes, inits, "actor.obs_normalizer._mean")
    goal_std_arr = _find_norm_std(nodes, inits, "actor.goal_normalizer._mean")
    if obs_std_arr is None or goal_std_arr is None:
        return None

    W_e0_orig = inits["actor.encoder.0.weight"].astype(np.float64)
    W_h0_orig = inits["actor.history_encoder.0.weight"].astype(np.float64)
    W_d0_orig = inits["actor.decoder.0.weight"].astype(np.float64)
    W_e6_orig = inits["actor.encoder.6.weight"]
    W_d6_orig = inits["actor.decoder.6.weight"]

    goal_dim = W_e0_orig.shape[1]
    obs_dim = hist_total + goal_dim
    act_dim = W_d6_orig.shape[0]
    if (W_h0_orig.shape[1] != hist_total
            or obs_std_arr.size != proprio_dim
            or goal_std_arr.size != goal_dim
            or W_d0_orig.shape[1] != W_e6_orig.shape[0] + W_h0_orig.shape[0] + proprio_dim):
        return None

    # Verify inputs/outputs match SuperMimic
    in_name = parsed["inputs"][0][0]
    out_name = parsed["outputs"][0][0]
    if parsed["inputs"][0][2][1] != obs_dim or parsed["outputs"][0][2][1] != act_dim:
        return None

    # Constant lookup for Gather index (latest frame) and final Clip bounds
    consts = {n["output"][0]: n["attrs"].get("value") for n in nodes if n["op_type"] == "Constant"}
    clip_nodes = [n for n in nodes if n["op_type"] == "Clip" and n["output"] and n["output"][0] == out_name]
    if not clip_nodes:
        return None
    clip_n = clip_nodes[0]
    c_min_arr = consts.get(clip_n["input"][1])
    c_max_arr = consts.get(clip_n["input"][2])
    if c_min_arr is None or c_max_arr is None:
        return None
    clip_min = float(np.asarray(c_min_arr).reshape(-1)[0])
    clip_max = float(np.asarray(c_max_arr).reshape(-1)[0])

    # Build exact term-major -> frame-major permutation
    blocks = []
    off = 0
    for w in term_widths:
        blocks.append(np.arange(off, off + hist_len * w, dtype=np.int64).reshape(hist_len, w))
        off += hist_len * w
    perm_mat = np.concatenate(blocks, axis=1)  # (H, proprio_dim)
    perm_hist = perm_mat.reshape(-1)
    perm_latest = perm_mat[-1].copy()

    obs_mean_63 = inits["actor.obs_normalizer._mean"].reshape(proprio_dim).astype(np.float64)
    obs_std_63 = obs_std_arr.reshape(proprio_dim).astype(np.float64)
    obs_mean_full = np.tile(obs_mean_63, hist_len)
    obs_std_full = np.tile(obs_std_63, hist_len)

    # Fold history normalizer + static column permutation into W_h0
    W_h0_s = W_h0_orig / obs_std_full[None, :]
    b_h0_f = (inits["actor.history_encoder.0.bias"].astype(np.float64) - W_h0_s @ obs_mean_full).astype(np.float32)
    W_h0_f = np.zeros_like(W_h0_s)
    W_h0_f[:, perm_hist] = W_h0_s
    WT_h0 = np.ascontiguousarray(W_h0_f.T, dtype=np.float32)

    # Fold goal normalizer into W_e0
    goal_mean = inits["actor.goal_normalizer._mean"].reshape(goal_dim).astype(np.float64)
    goal_std = goal_std_arr.reshape(goal_dim).astype(np.float64)
    W_e0_s = W_e0_orig / goal_std[None, :]
    b_e0_f = (inits["actor.encoder.0.bias"].astype(np.float64) - W_e0_s @ goal_mean).astype(np.float32)
    WT_e0 = np.ascontiguousarray(W_e0_s.T, dtype=np.float32)

    # Fold latest-frame obs_normalizer into decoder.0 tail columns
    lat_dim = W_e6_orig.shape[0] + W_h0_orig.shape[0]
    W_d0_f = W_d0_orig.copy()
    W_d0_tail_s = W_d0_orig[:, lat_dim:] / obs_std_63[None, :]
    b_d0_f = (inits["actor.decoder.0.bias"].astype(np.float64) - W_d0_tail_s @ obs_mean_63).astype(np.float32)
    W_d0_f[:, lat_dim:] = W_d0_tail_s
    WT_d0 = np.ascontiguousarray(W_d0_f.T, dtype=np.float32)

    c_nodes = [
        _enc_node("Split", [in_name, "sp_hg"], ["obs_hist", "obs_goal"], int_attrs={"axis": 1}),
        _enc_node("Gather", [in_name, "perm_latest"], ["obs_cur"], int_attrs={"axis": 1}),
        # Goal encoder
        _enc_node("MatMul", ["obs_goal", "WT_e0"], ["e0_m"]),
        _enc_node("Add", ["e0_m", "b_e0"], ["e0"]),
        _enc_node("LayerNormalization", ["e0", "g_e1", "b_e1"], ["e1"], int_attrs={"axis": -1}, float_attrs={"epsilon": 1e-5}),
        _enc_node("Gelu", ["e1"], ["e2"]),
        _enc_node("MatMul", ["e2", "WT_e3"], ["e3_m"]),
        _enc_node("Add", ["e3_m", "b_e3"], ["e3"]),
        _enc_node("LayerNormalization", ["e3", "g_e4", "b_e4"], ["e4"], int_attrs={"axis": -1}, float_attrs={"epsilon": 1e-5}),
        _enc_node("Gelu", ["e4"], ["e5"]),
        _enc_node("MatMul", ["e5", "WT_e6"], ["e6_m"]),
        _enc_node("Add", ["e6_m", "b_e6"], ["e6"]),
        _enc_node("Tanh", ["e6"], ["eg"]),
        # History encoder
        _enc_node("MatMul", ["obs_hist", "WT_h0"], ["h0_m"]),
        _enc_node("Add", ["h0_m", "b_h0"], ["h0"]),
        _enc_node("LayerNormalization", ["h0", "g_h1", "b_h1"], ["h1"], int_attrs={"axis": -1}, float_attrs={"epsilon": 1e-5}),
        _enc_node("Gelu", ["h1"], ["eh"]),
        # Decoder
        _enc_node("Concat", ["eg", "eh", "obs_cur"], ["dec_in"], int_attrs={"axis": 1}),
        _enc_node("MatMul", ["dec_in", "WT_d0"], ["d0_m"]),
        _enc_node("Add", ["d0_m", "b_d0"], ["d0"]),
        _enc_node("LayerNormalization", ["d0", "g_d1", "b_d1"], ["d1"], int_attrs={"axis": -1}, float_attrs={"epsilon": 1e-5}),
        _enc_node("Gelu", ["d1"], ["d2"]),
        _enc_node("MatMul", ["d2", "WT_d3"], ["d3_m"]),
        _enc_node("Add", ["d3_m", "b_d3"], ["d3"]),
        _enc_node("LayerNormalization", ["d3", "g_d4", "b_d4"], ["d4"], int_attrs={"axis": -1}, float_attrs={"epsilon": 1e-5}),
        _enc_node("Gelu", ["d4"], ["d5"]),
        _enc_node("MatMul", ["d5", "WT_d6"], ["d6_m"]),
        _enc_node("Add", ["d6_m", "b_d6"], ["d6"]),
        _enc_node("Clip", ["d6", "c_min", "c_max"], [out_name]),
    ]
    c_inits = [
        ("sp_hg", np.array([hist_total, goal_dim], dtype=np.int64)),
        ("perm_latest", perm_latest),
        ("WT_e0", WT_e0), ("b_e0", b_e0_f),
        ("g_e1", inits["actor.encoder.1.weight"].astype(np.float32)),
        ("b_e1", inits["actor.encoder.1.bias"].astype(np.float32)),
        ("WT_e3", np.ascontiguousarray(inits["actor.encoder.3.weight"].T, dtype=np.float32)),
        ("b_e3", inits["actor.encoder.3.bias"].astype(np.float32)),
        ("g_e4", inits["actor.encoder.4.weight"].astype(np.float32)),
        ("b_e4", inits["actor.encoder.4.bias"].astype(np.float32)),
        ("WT_e6", np.ascontiguousarray(W_e6_orig.T, dtype=np.float32)),
        ("b_e6", inits["actor.encoder.6.bias"].astype(np.float32)),
        ("WT_h0", WT_h0), ("b_h0", b_h0_f),
        ("g_h1", inits["actor.history_encoder.1.weight"].astype(np.float32)),
        ("b_h1", inits["actor.history_encoder.1.bias"].astype(np.float32)),
        ("WT_d0", WT_d0), ("b_d0", b_d0_f),
        ("g_d1", inits["actor.decoder.1.weight"].astype(np.float32)),
        ("b_d1", inits["actor.decoder.1.bias"].astype(np.float32)),
        ("WT_d3", np.ascontiguousarray(inits["actor.decoder.3.weight"].T, dtype=np.float32)),
        ("b_d3", inits["actor.decoder.3.bias"].astype(np.float32)),
        ("g_d4", inits["actor.decoder.4.weight"].astype(np.float32)),
        ("b_d4", inits["actor.decoder.4.bias"].astype(np.float32)),
        ("WT_d6", np.ascontiguousarray(W_d6_orig.T, dtype=np.float32)),
        ("b_d6", inits["actor.decoder.6.bias"].astype(np.float32)),
        ("c_min", np.array(clip_min, dtype=np.float32)),
        ("c_max", np.array(clip_max, dtype=np.float32)),
    ]
    model_bytes = _enc_model(
        ir_version=9,
        opset_version=20,
        graph_name="supermimic_compiled",
        inputs=[(in_name, _DT_FLOAT, ["batch", obs_dim])],
        outputs=[(out_name, _DT_FLOAT, ["batch", act_dim])],
        nodes=c_nodes,
        initializers=c_inits,
        metadata_props=parsed["metadata_props"],
    )
    return model_bytes, True  # dynamic_batch=True


def symmetric_walk_layers(parsed: dict):
    """Fold the shared walk actor's input and output transforms into its dense layers."""
    inits = parsed["initializers"]
    nodes = parsed["nodes"]
    required = (
        "obs_normalizer._mean", "mirror_obs_matrix", "mirror_action_matrix",
        "mlp.0.weight", "mlp.0.bias", "mlp.2.weight", "mlp.2.bias",
        "mlp.4.weight", "mlp.4.bias", "mlp.6.weight", "mlp.6.bias",
    )
    if not all(k in inits for k in required) or len(parsed["inputs"]) != 1:
        return None
    op_seq = [n["op_type"] for n in nodes]
    if op_seq.count("Gemm") != 8 or op_seq.count("Elu") != 6:
        return None

    std_arr = _find_norm_std(nodes, inits, "obs_normalizer._mean")
    if std_arr is None:
        return None
    in_name, _, in_dims = parsed["inputs"][0]
    out_name, _, out_dims = parsed["outputs"][0]
    in_dim = int(in_dims[1])
    act_dim = int(out_dims[1])

    mean_full = inits["obs_normalizer._mean"].reshape(-1).astype(np.float64)
    std_full = std_arr.reshape(-1).astype(np.float64)
    full_dim = len(mean_full)
    if in_dim != full_dim:
        return None

    M_obs = inits["mirror_obs_matrix"].astype(np.float64)
    M_act = inits["mirror_action_matrix"].astype(np.float64)
    W0 = inits["mlp.0.weight"].astype(np.float64)
    b0 = inits["mlp.0.bias"].astype(np.float64)
    W0_s = W0 / std_full[None, :]

    A0 = W0_s[:, :in_dim]
    c0 = b0 - W0_s @ mean_full
    A1 = (M_obs[:in_dim, :] @ W0_s.T).T
    c1 = b0 - W0_s @ mean_full

    WT_0 = np.ascontiguousarray(np.concatenate([A0, A1], axis=0).T, dtype=np.float32)
    b0_b2 = np.concatenate([c0, c1], axis=0).astype(np.float32)

    W2 = inits["mlp.2.weight"]
    W4 = inits["mlp.4.weight"]
    W6 = inits["mlp.6.weight"].astype(np.float64)
    b6 = inits["mlp.6.bias"].astype(np.float64)

    # Check final scale constant (0.5 average)
    consts = {n["output"][0]: n["attrs"].get("value") for n in nodes if n["op_type"] == "Constant"}
    mul_nodes = [n for n in nodes if n["op_type"] == "Mul" and n["output"] and n["output"][0] == out_name]
    if not mul_nodes:
        return None
    scale_val = consts.get(mul_nodes[0]["input"][1])
    if scale_val is None:
        return None
    alpha = float(np.asarray(scale_val).reshape(-1)[0])

    W6_fused = np.concatenate([alpha * W6, alpha * (M_act.T @ W6)], axis=1)
    WT_6 = np.ascontiguousarray(W6_fused.T, dtype=np.float32)
    b6_fused = (alpha * (b6 + b6 @ M_act)).astype(np.float32)

    return (
        (WT_0, b0_b2),
        (np.ascontiguousarray(W2.T, dtype=np.float32), inits["mlp.2.bias"].astype(np.float32)),
        (np.ascontiguousarray(W4.T, dtype=np.float32), inits["mlp.4.bias"].astype(np.float32)),
        (WT_6, b6_fused),
    )


def _compile_symmetric_walk(parsed: dict) -> tuple[bytes, bool] | None:
    layers = symmetric_walk_layers(parsed)
    if layers is None:
        return None
    (WT_0, b0_b2), (WT_2, b2), (WT_4, b4), (WT_6, b6_fused) = layers
    in_name, _, (_, in_dim) = parsed["inputs"][0]
    out_name, _, (_, act_dim) = parsed["outputs"][0]
    h0_dim, h2_dim = WT_2.shape[0], WT_4.shape[1]
    c_nodes = [
        _enc_node("MatMul", [in_name, "WT_0"], ["h0_m"]),
        _enc_node("Add", ["h0_m", "b0_b2"], ["h0_flat"]),
        _enc_node("Elu", ["h0_flat"], ["e0_flat"]),
        _enc_node("Reshape", ["e0_flat", "sh_2_h0"], ["e0"]),
        _enc_node("MatMul", ["e0", "WT_2"], ["h1_m"]),
        _enc_node("Add", ["h1_m", "b2"], ["h1"]),
        _enc_node("Elu", ["h1"], ["e1"]),
        _enc_node("MatMul", ["e1", "WT_4"], ["h2_m"]),
        _enc_node("Add", ["h2_m", "b4"], ["h2"]),
        _enc_node("Elu", ["h2"], ["e2"]),
        _enc_node("Reshape", ["e2", "sh_1_2h2"], ["e2_flat"]),
        _enc_node("MatMul", ["e2_flat", "WT_6"], ["out_m"]),
        _enc_node("Add", ["out_m", "b6_fused"], [out_name]),
    ]
    c_inits = [
        ("WT_0", WT_0), ("b0_b2", b0_b2),
        ("sh_2_h0", np.array([2, h0_dim], dtype=np.int64)),
        ("WT_2", WT_2), ("b2", b2),
        ("WT_4", WT_4), ("b4", b4),
        ("sh_1_2h2", np.array([1, 2 * h2_dim], dtype=np.int64)),
        ("WT_6", WT_6), ("b6_fused", b6_fused),
    ]
    model_bytes = _enc_model(
        ir_version=9,
        opset_version=18,
        graph_name="walk_symmetric_b2",
        inputs=[(in_name, _DT_FLOAT, [1, in_dim])],
        outputs=[(out_name, _DT_FLOAT, [1, act_dim])],
        nodes=c_nodes,
        initializers=c_inits,
        metadata_props=parsed["metadata_props"],
    )
    return model_bytes, False


def _compile_standard_mlp(parsed: dict) -> tuple[bytes, bool] | None:
    inits = parsed["initializers"]
    nodes = parsed["nodes"]
    required = (
        "obs_normalizer._mean",
        "mlp.0.weight", "mlp.0.bias", "mlp.2.weight", "mlp.2.bias",
        "mlp.4.weight", "mlp.4.bias", "mlp.6.weight", "mlp.6.bias",
    )
    if not all(k in inits for k in required) or "mirror_obs_matrix" in inits:
        return None
    if [n["op_type"] for n in nodes] != ["Sub", "Div", "Gemm", "Elu", "Gemm", "Elu", "Gemm", "Elu", "Gemm"]:
        return None
    std_arr = _find_norm_std(nodes, inits, "obs_normalizer._mean")
    if std_arr is None:
        return None
    in_name, _, in_dims = parsed["inputs"][0]
    out_name, _, out_dims = parsed["outputs"][0]
    in_dim = int(in_dims[1])
    act_dim = int(out_dims[1])

    mean = inits["obs_normalizer._mean"].reshape(in_dim).astype(np.float64)
    std = std_arr.reshape(in_dim).astype(np.float64)
    W0 = inits["mlp.0.weight"].astype(np.float64)
    b0 = inits["mlp.0.bias"].astype(np.float64)
    W0_s = W0 / std[None, :]
    b0_f = (b0 - W0_s @ mean).astype(np.float32)
    WT_0 = np.ascontiguousarray(W0_s.T, dtype=np.float32)

    c_nodes = [
        _enc_node("MatMul", [in_name, "WT_0"], ["h0_m"]),
        _enc_node("Add", ["h0_m", "b0"], ["h0"]),
        _enc_node("Elu", ["h0"], ["e0"]),
        _enc_node("MatMul", ["e0", "WT_2"], ["h1_m"]),
        _enc_node("Add", ["h1_m", "b2"], ["h1"]),
        _enc_node("Elu", ["h1"], ["e1"]),
        _enc_node("MatMul", ["e1", "WT_4"], ["h2_m"]),
        _enc_node("Add", ["h2_m", "b4"], ["h2"]),
        _enc_node("Elu", ["h2"], ["e2"]),
        _enc_node("MatMul", ["e2", "WT_6"], ["out_m"]),
        _enc_node("Add", ["out_m", "b6"], [out_name]),
    ]
    c_inits = [
        ("WT_0", WT_0), ("b0", b0_f),
        ("WT_2", np.ascontiguousarray(inits["mlp.2.weight"].T, dtype=np.float32)),
        ("b2", inits["mlp.2.bias"].astype(np.float32)),
        ("WT_4", np.ascontiguousarray(inits["mlp.4.weight"].T, dtype=np.float32)),
        ("b4", inits["mlp.4.bias"].astype(np.float32)),
        ("WT_6", np.ascontiguousarray(inits["mlp.6.weight"].T, dtype=np.float32)),
        ("b6", inits["mlp.6.bias"].astype(np.float32)),
    ]
    model_bytes = _enc_model(
        ir_version=9,
        opset_version=18,
        graph_name="mlp_compiled",
        inputs=[(in_name, _DT_FLOAT, ["batch", in_dim])],
        outputs=[(out_name, _DT_FLOAT, ["batch", act_dim])],
        nodes=c_nodes,
        initializers=c_inits,
        metadata_props=parsed["metadata_props"],
    )
    return model_bytes, True


_CACHE_MAGIC = b"MZGO"
_CACHE_VERSION = "v2"


def _graph_cache_dir() -> Path | None:
    if os.environ.get("MOZI_GRAPH_CACHE", "1") == "0":
        return None
    override = os.environ.get("MOZI_GRAPH_CACHE_DIR")
    if override:
        return Path(override)
    app_cache = Path("/app/.cache")
    if app_cache.is_dir():
        return app_cache / "mozi_graph_opt"
    return Path(tempfile.gettempdir()) / f"mozi_graph_opt_{os.getuid()}"


def compile_onnx_file(path: Path) -> tuple[dict, bytes | None, bool]:
    """Parse an ONNX file and return ``(parsed_header, compiled_bytes_or_None, dynamic_batch)``."""
    raw = Path(path).read_bytes()
    cache_dir = _graph_cache_dir()
    cache_file: Path | None = None
    if cache_dir is not None:
        digest = hashlib.sha256(raw).hexdigest()
        cache_file = cache_dir / f"{digest}_{_CACHE_VERSION}.bin"
        try:
            if cache_file.is_file():
                blob = cache_file.read_bytes()
                if len(blob) > 8 and blob[:4] == _CACHE_MAGIC:
                    meta_len = struct.unpack_from("<I", blob, 4)[0]
                    if 8 + meta_len < len(blob):
                        meta = json.loads(blob[8:8 + meta_len].decode("utf-8"))
                        return meta["parsed"], blob[8 + meta_len:], bool(meta["dynamic_batch"])
        except Exception:
            pass

    parsed = parse_onnx_proto(raw)
    for compiler in (_compile_supermimic, _compile_symmetric_walk, _compile_standard_mlp):
        try:
            res = compiler(parsed)
        except Exception:
            res = None
        if res is not None:
            model_bytes, dynamic_batch = res
            if cache_file is not None:
                try:
                    cache_dir.mkdir(parents=True, exist_ok=True)
                    meta_bytes = json.dumps(
                        {
                            "parsed": {
                                "inputs": parsed["inputs"],
                                "outputs": parsed["outputs"],
                                "metadata_props": parsed["metadata_props"],
                            },
                            "dynamic_batch": dynamic_batch,
                        },
                        separators=(",", ":"),
                    ).encode("utf-8")
                    tmp_path = None
                    try:
                        with tempfile.NamedTemporaryFile(dir=cache_dir, prefix=".tmp_", delete=False) as tf:
                            tmp_path = tf.name
                            tf.write(_CACHE_MAGIC)
                            tf.write(struct.pack("<I", len(meta_bytes)))
                            tf.write(meta_bytes)
                            tf.write(model_bytes)
                        os.replace(tmp_path, cache_file)
                    finally:
                        if tmp_path and os.path.exists(tmp_path):
                            os.unlink(tmp_path)
                except Exception:
                    pass
            return parsed, model_bytes, dynamic_batch
    return parsed, None, False
