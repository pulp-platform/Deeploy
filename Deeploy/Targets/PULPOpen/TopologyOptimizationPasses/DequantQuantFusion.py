# SPDX-FileCopyrightText: 2026 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import onnx_graphsurgeon as gs

from Deeploy.CommonExtensions.OptimizationPasses.Matchers import Match
from Deeploy.CommonExtensions.OptimizationPasses.PassClasses import Pass, ReplaceSequentialPatternPass, contextagnostic


def _scalar(attr) -> float:
    return float(np.asarray(attr.values if isinstance(attr, gs.Constant) else attr).item())


def _constInput(node: gs.Node):
    return next((t for t in node.inputs if isinstance(t, gs.Constant)), None)


def _producer(tensor: gs.Tensor):
    return tensor.inputs[0] if len(tensor.inputs) == 1 else None


def _skipBiasAdd(node):
    if node is not None and node.op == 'Add' and _constInput(node) is not None:
        return _producer(next(t for t in node.inputs if not isinstance(t, gs.Constant)))
    return node


def _isLayer(node) -> bool:
    return node is not None and node.op in ('MatMul', 'Gemm', 'Conv') and isinstance(node.inputs[1], gs.Constant)


def _signedRows(layer: gs.Node) -> np.ndarray:
    w = np.asarray(layer.inputs[1].values, dtype = np.float64)
    if layer.op == 'MatMul' or (layer.op == 'Gemm' and not layer.attrs.get('transB', 0)):
        w = w.T
    return w.reshape(w.shape[0], -1)


def _range(tensor: gs.Tensor):
    node = _producer(tensor)
    if node is None:
        return -2.0**31, 2.0**31 - 1
    if node.op in ('Quant', 'RequantShift'):
        if node.op == 'Quant':
            n = 2.0**_scalar(node.attrs['bit_width'])
        else:
            n = _scalar(node.attrs.get('n_levels_out', node.attrs.get('n_levels')))
        return (-n / 2, n / 2 - 1) if _scalar(node.attrs['signed']) else (0.0, n - 1)
    if node.op in ('Reshape', 'Transpose', 'Flatten', 'Squeeze', 'Unsqueeze', 'MaxPool', 'Relu', 'Pad'):
        lo, hi = _range(node.inputs[0])
        lo, hi = float(np.min(lo)), float(np.max(hi))
        if node.op == 'Relu':
            return max(lo, 0.0), max(hi, 0.0)
        if node.op == 'Pad':
            return min(lo, 0.0), max(hi, 0.0)
        return lo, hi
    if node.op == 'Add' and _constInput(node) is not None:
        lo, hi = _range(next(t for t in node.inputs if not isinstance(t, gs.Constant)))
        b = np.asarray(_constInput(node).values, dtype = np.float64).reshape(-1)
        if b.size not in (1, np.size(lo)) or np.size(lo) != np.size(hi):
            return float(np.min(lo)) + b.min(), float(np.max(hi)) + b.max()
        return lo + b, hi + b
    if _isLayer(node):
        lo, hi = _range(node.inputs[0])
        lo, hi = float(np.min(lo)), float(np.max(hi))
        w = _signedRows(node)
        down, up = np.minimum(w * lo, w * hi).sum(axis = 1), np.maximum(w * lo, w * hi).sum(axis = 1)
        if len(node.inputs) > 2 and isinstance(node.inputs[2], gs.Constant):
            b = np.asarray(node.inputs[2].values, dtype = np.float64).reshape(-1)
            down, up = down + b, up + b
        return down, up
    if node.op == 'MatMul' and node.inputs[0].shape is not None and isinstance(node.inputs[0].shape[-1], int):
        (alo, ahi), (blo, bhi) = ((float(np.min(lo)), float(np.max(hi))) for lo, hi in map(_range, node.inputs))
        corners = [x * y for x in (alo, ahi) for y in (blo, bhi)]
        return node.inputs[0].shape[-1] * min(corners), node.inputs[0].shape[-1] * max(corners)
    return -2.0**24, 2.0**24


def _layerChannels(tensor: gs.Tensor):
    layer = _skipBiasAdd(_producer(tensor))
    return _signedRows(layer).shape[0] if _isLayer(layer) else None


def _fixedPoint(M: float, zIn: int, zOut: int, xRange, offset: np.ndarray):
    lo, hi = (np.asarray(v, dtype = np.float64) for v in xRange)
    for log2D in range(31, 0, -1):
        mul = int(round(M * 2**log2D))
        add = zOut * 2**log2D - zIn * mul + np.round(offset * 2**log2D).astype(np.int64)
        rnd = 2**(log2D - 1)
        partials = [x * mul + a for x in (lo, hi) for a in (0, add, add + rnd)] + [add + rnd]
        peak = max(float(np.abs(p).max()) for p in partials)
        if mul > 0 and peak < 2**31:
            return mul, add, log2D
    return None


def _isSameGrid(tensor: gs.Tensor, bits: int, signed: int) -> bool:
    node = _producer(tensor)
    return node is not None and node.op == 'Quant' and \
        (_scalar(node.attrs['bit_width']), _scalar(node.attrs['signed'])) == (bits, signed)


def _replaceWithRequantShift(graph: gs.Graph, dq: gs.Node, q: gs.Node, name: str, bias = None):
    x = dq.inputs[0]

    zIn, zOut = _scalar(dq.attrs['zero_point']), _scalar(q.attrs['zero_point'])
    if zIn != round(zIn) or zOut != round(zOut):
        return graph

    # Deeploy's Quant node stores 1/scale
    M = _scalar(dq.attrs['scale']) * _scalar(q.attrs['scale'])
    bits, signed = int(_scalar(q.attrs['bit_width'])), int(_scalar(q.attrs['signed']))

    C = _layerChannels(x)
    offset = np.zeros(C or 1)
    if bias is not None:
        values = np.asarray(bias.values, dtype = np.float64).reshape(-1)
        if values.size not in (1, C or 1):
            return graph
        offset = offset + values * _scalar(q.attrs['scale'])

    fp = _fixedPoint(M, int(zIn), int(zOut), _range(x), offset)
    if fp is None:
        return graph
    mul, addVec, log2D = fp

    if bias is None and mul == 2**log2D and not np.any(addVec) and _isSameGrid(x, bits, signed):
        graph.deleteNode(q)
        graph.deleteNode(dq)
        return graph

    # Without a layer to merge into, only Deeploy's uniform requant tiles, and it outputs signed 8 bits
    if C is None and not (signed and bits <= 8):
        return graph

    conv = _producer(x)
    if conv is not None and conv.op == 'Conv' and len(conv.inputs) == 3 and \
            isinstance(conv.inputs[2], gs.Constant) and len(x.outputs) == 1:
        addVec = addVec + mul * np.round(conv.inputs[2].values.reshape(-1)).astype(np.int64)
        conv.inputs.pop(2)

    attrs = {
        'div': gs.Constant(name + '_div', np.array(2**log2D)),
        'n_levels_out': gs.Constant(name + '_n_levels', np.array(2**bits)),
        'signed': gs.Constant(name + '_signed', np.array(signed)),
    }
    _inputs = [
        x,
        gs.Constant(name + '_mul', np.full(C or 1, mul, dtype = np.int32)),
        gs.Constant(name + '_add', addVec.astype(np.int32)),
    ]
    graph.replaceInsertNode(_inputs, q.outputs, gs.Node(op = 'RequantShift', name = name, attrs = attrs))
    return graph


def _dequant_quant_to_rqs_fun(graph: gs.Graph, match: Match, name: str):
    dq, q = [m for k, m in match.nodes_map.items()]
    if len(dq.outputs[0].outputs) != 1 or dq.outputs[0] in graph.outputs:
        return graph
    return _replaceWithRequantShift(graph, dq, q, name)


def _dequant_bias_quant_to_rqs_fun(graph: gs.Graph, match: Match, name: str):
    dq, add, q = [m for k, m in match.nodes_map.items()]
    bias = _constInput(add)
    if bias is None or len(dq.outputs[0].outputs) != 1 or len(add.outputs[0].outputs) != 1 or \
            dq.outputs[0] in graph.outputs or add.outputs[0] in graph.outputs:
        return graph
    return _replaceWithRequantShift(graph, dq, q, name, bias)


@contextagnostic
class DequantQuantToRequantShiftPass(ReplaceSequentialPatternPass):

    def __init__(self):
        graph = gs.Graph()
        _input = gs.Variable(name = 'input_1')
        output = graph.layer(inputs = [_input], outputs = ['dq_out'], op = 'Dequant', name = 'dequant')
        output = graph.layer(inputs = output, outputs = ['q_out'], op = 'Quant', name = 'quant')
        graph.outputs.append(output)
        graph.inputs.append(_input)

        name = "_DEQUANT_QUANT_TO_RQS_PASS"
        super().__init__(graph, _dequant_quant_to_rqs_fun, name)


@contextagnostic
class DequantBiasQuantToRequantShiftPass(ReplaceSequentialPatternPass):

    def __init__(self):
        graph = gs.Graph()
        _input = gs.Variable(name = 'input_1')
        output = graph.layer(inputs = [_input], outputs = ['dq_out'], op = 'Dequant', name = 'dequant')
        output = graph.layer(inputs = output, outputs = ['add_out'], op = 'Add', name = 'bias_add')
        output = graph.layer(inputs = output, outputs = ['q_out'], op = 'Quant', name = 'quant')
        graph.outputs.append(output)
        graph.inputs.append(_input)

        name = "_DEQUANT_BIAS_QUANT_TO_RQS_PASS"
        super().__init__(graph, _dequant_bias_quant_to_rqs_fun, name)


_ORDER_PRESERVING = ('Reshape', 'Flatten', 'Transpose', 'Squeeze', 'Unsqueeze', 'MaxPool')


def _positiveFactor(node):
    const = _constInput(node)
    if node.op not in ('Mul', 'Div') or const is None or const.values.size != 1 or \
            (node.op == 'Div' and node.inputs[0] is const):
        return None
    value = float(const.values.reshape(-1)[0])
    if value <= 0:
        return None
    return value if node.op == 'Mul' else 1.0 / value


def _hoistQuant(graph: gs.Graph, q: gs.Node) -> bool:
    # With zero point 0, Quant(Relu(x)) is Relu(Quant(x)), and an unsigned Quant already clamps at 0
    relu = 'Relu' if _scalar(q.attrs['zero_point']) == 0 else None
    signed = _scalar(q.attrs['signed'])
    chain, factor, tensor = [], 1.0, q.inputs[0]
    while True:
        node = _producer(tensor)
        if node is None or len(tensor.outputs) != 1 or tensor in graph.outputs:
            break
        f = _positiveFactor(node)
        if f is not None:
            factor *= f
            tensor = next(t for t in node.inputs if not isinstance(t, gs.Constant))
        elif node.op in _ORDER_PRESERVING or node.op == relu:
            tensor = node.inputs[0]
        else:
            break
        chain.append(node)
    if not chain:
        return False

    kept = lambda n: n.op in _ORDER_PRESERVING or (n.op == 'Relu' and signed)
    ops = [n for n in reversed(chain) if kept(n)]
    out = q.outputs[0]
    hoisted = gs.Variable(q.name + '_hoisted', dtype = np.float32, shape = tensor.shape)
    attrs = dict(q.attrs)
    attrs['scale'] = np.array([_scalar(q.attrs['scale']) * factor], dtype = np.float32)
    q.inputs.clear()
    q.outputs.clear()
    graph.nodes.append(gs.Node(op = 'Quant', name = q.name, attrs = attrs, inputs = [tensor], outputs = [hoisted]))
    for n in chain:
        if not kept(n):
            n.inputs.clear()
            n.outputs.clear()
    prev = hoisted
    for i, n in enumerate(ops):
        n.inputs[0] = prev
        if i == len(ops) - 1:
            n.outputs[0] = out
        prev = n.outputs[0]
    if not ops:
        graph.nodes[-1].outputs[0] = out
    return True


@contextagnostic
class QuantHoistPass(Pass):

    def run_pass(self, graph: gs.Graph) -> gs.Graph:
        for q in [n for n in graph.nodes if n.op == 'Quant']:
            if _hoistQuant(graph, q):
                graph.cleanup().toposort()
        return graph


def _codes(tensor: gs.Tensor):
    lo, hi = _range(tensor)
    lo, hi = float(np.min(lo)), float(np.max(hi))
    if lo >= -128 and hi <= 127:
        return 'int8'
    if lo >= 0 and hi <= 255:
        return 'uint8'
    return None


def _feedsQuant(tensor: gs.Tensor, graph: gs.Graph) -> bool:
    while len(tensor.outputs) == 1 and tensor not in graph.outputs:
        node = tensor.outputs[0]
        if node.op == 'Quant':
            return True
        if node.op not in _ORDER_PRESERVING and _positiveFactor(node) is None:
            return False
        tensor = node.outputs[0]
    return False


def _integerMatMul(graph: gs.Graph, mm: gs.Node) -> bool:
    if mm.op != 'MatMul' or len(mm.inputs) != 2:
        return False
    dqs = [_producer(t) for t in mm.inputs]
    if any(d is None or d.op != 'Dequant' or _scalar(d.attrs['zero_point']) != 0 for d in dqs):
        return False
    if any(len(t.outputs) != 1 or t in graph.outputs for t in mm.inputs):
        return False
    # Without a following requant, PULPOpen only has the int8 x int8 integer MatMul
    a, b = (_codes(d.inputs[0]) for d in dqs)
    if b != 'int8' or a not in ('int8', 'uint8') or (a == 'uint8' and not _feedsQuant(mm.outputs[0], graph)):
        return False
    out = mm.outputs[0]
    acc = gs.Variable(mm.name + '_acc', dtype = np.float32, shape = out.shape)
    scale = _scalar(dqs[0].attrs['scale']) * _scalar(dqs[1].attrs['scale'])
    mm.inputs[0], mm.inputs[1] = dqs[0].inputs[0], dqs[1].inputs[0]
    mm.outputs[0] = acc
    for d in dqs:
        d.inputs.clear()
        d.outputs.clear()
    attrs = {'scale': scale, 'zero_point': 0.0, 'bit_width': 32, 'signed': True}
    graph.nodes.append(
        gs.Node(op = 'Dequant', name = mm.name + '_dequant', attrs = attrs, inputs = [acc], outputs = [out]))
    return True


@contextagnostic
class DequantMatMulPass(Pass):

    def run_pass(self, graph: gs.Graph) -> gs.Graph:
        for mm in [n for n in graph.nodes if n.op == 'MatMul']:
            if _integerMatMul(graph, mm):
                graph.cleanup().toposort()
        return graph
