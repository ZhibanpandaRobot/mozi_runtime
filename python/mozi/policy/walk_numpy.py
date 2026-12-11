"""Batch-one NumPy inference for the folded walk and walk/get-up actors."""

import numpy as np

from mozi.policy.graph_opt import parse_onnx_proto, symmetric_walk_layers


def _walk_getup_layers(graph):
    # The two branches share normalization but have different MLP weights.
    nodes = iter(graph["nodes"])
    weights = graph["initializers"]
    obs = graph["inputs"][0][0]

    def take(op, *inputs):
        node = next(nodes)
        if (node["domain"] or node["op_type"] != op or len(node["output"]) != 1
                or tuple(node["input"]) != inputs):
            raise ValueError("Unsupported walk/get-up graph")
        return node

    def branch(prefix, source):
        centered = take("Sub", source, "mean")["output"][0]
        current = take("Div", centered, "den")["output"][0]
        layers = []
        for i in (0, 2, 4, 6):
            w, b = f"{prefix}.{i}.weight", f"{prefix}.{i}.bias"
            current = take("Gemm", current, w, b)["output"][0]
            layers.append((weights[w].astype(np.float64), weights[b].astype(np.float64)))
            if i != 6:
                current = take("Elu", current)["output"][0]
        return layers, current

    direct, direct_out = branch("f", obs)
    mirrored = take("MatMul", obs, "Mo")["output"][0]
    mirror, mirror_out = branch("g", mirrored)
    remapped = take("MatMul", mirror_out, "Ma")["output"][0]
    added = take("Add", direct_out, remapped)["output"][0]
    scale = take("Constant")
    output = take("Mul", added, scale["output"][0])["output"][0]
    if output != graph["outputs"][0][0] or next(nodes, None) is not None:
        raise ValueError("Unsupported walk/get-up output")
    alpha = float(np.asarray(scale["attrs"]["value"]).item())
    mean, den = weights["mean"], weights["den"]
    (w0, b0), (w2, b2), (w4, b4), (w6, b6) = direct
    (v0, c0), (v2, c2), (v4, c4), (v6, c6) = mirror
    w0, v0 = w0 / den, v0 / den
    ma = weights["Ma"]
    return (
        (np.concatenate((w0.T, weights["Mo"] @ v0.T), axis=1),
         np.concatenate((b0 - w0 @ mean, c0 - v0 @ mean))),
        (np.stack((w2.T, v2.T)), np.stack((b2, c2))),
        (np.stack((w4.T, v4.T)), np.stack((b4, c4))),
        (alpha * np.concatenate((w6.T, v6.T @ ma)), alpha * (b6 + c6 @ ma)),
    )


class NumpyWalk:
    """Reuse float32 work buffers. The policy worker is the sole inference caller."""

    def __init__(self, path):
        graph = parse_onnx_proto(path.read_bytes())
        layers = (_walk_getup_layers(graph) if "f.0.weight" in graph["initializers"]
                  else symmetric_walk_layers(graph))
        if layers is None:
            raise ValueError("Unsupported NumPy walk graph")
        self.layers = tuple(tuple(np.ascontiguousarray(a, dtype=np.float32) for a in layer)
                            for layer in layers)
        if not all(np.isfinite(a).all() for layer in self.layers for a in layer):
            raise ValueError("Nonfinite folded walk weights")
        widths = (self.layers[0][1].size, 2 * self.layers[1][0].shape[-1],
                  2 * self.layers[2][0].shape[-1], self.layers[3][1].size)
        self.buffers = tuple(np.empty((1, width), dtype=np.float32) for width in widths)
        self.negative = tuple(np.empty_like(buf, dtype=bool) for buf in self.buffers[:-1])

    def _hidden(self, index, value):
        weight, bias = self.layers[index]
        buf = self.buffers[index]
        if index:
            rows = value.reshape(2, -1)
            if weight.ndim == 3:
                np.matmul(rows[:, None, :], weight, out=buf.reshape(2, 1, -1))
            else:
                np.matmul(rows, weight, out=buf.reshape(2, -1))
        else:
            np.matmul(value, weight, out=buf)
        if index:
            buf.reshape(2, -1)[:] += bias
        else:
            buf += bias
        negative = self.negative[index]
        np.less(buf, 0, out=negative)
        np.expm1(buf, out=buf, where=negative)
        return buf

    def __call__(self, value):
        for index in range(len(self.negative)):
            value = self._hidden(index, value)
        weight, bias = self.layers[-1]
        out = self.buffers[-1]
        np.matmul(value, weight, out=out)
        out += bias
        return out.copy()
