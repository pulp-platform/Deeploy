# SPDX-FileCopyrightText: 2021 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import onnx_graphsurgeon as gs

from Deeploy.CommonExtensions.OptimizationPasses.Matchers import Match
from Deeploy.CommonExtensions.OptimizationPasses.PassClasses import ReplaceSequentialPatternPass, contextagnostic


def _merge_conv_rq_fun(graph: gs.Graph, match: Match, name: str):
    matched_nodes = [m for k, m in match.nodes_map.items()]
    conv = matched_nodes[0]
    rqs = matched_nodes[1]

    total_shift = 31 - np.log2(rqs.attrs['div'].values)

    add, mul = rqs.inputs[-1].values, rqs.inputs[-2].values
    if add.ndim == 0 and mul.ndim == 0:
        add, mul = add.astype(np.float64), mul.astype(np.float64)
    rqs.inputs[-1].values = np.round(add / (mul + 1e-3))  # normalize add

    # Reweight multiplicators:
    # Get maximum:
    max_mult = rqs.inputs[1].values.max()
    # Get maximum shift possible:
    mult_shift = min(total_shift, np.floor(32 - np.log2(max_mult)))
    # get remaining shift:
    remaining_shift = total_shift - mult_shift

    # shift mult:
    rqs.inputs[1].values = rqs.inputs[1].values * 2**mult_shift
    shift_node = gs.Constant(f'{conv.name}_shift', np.array(remaining_shift))
    # rqs.inputs[-1].values = np.round(rqs.inputs[-1].values / rqs.inputs[-2].values) # normalize add
    # shiftNode = gs.Constant(f'{conv.name}_shift', np.array((31-np.log2(rqs.attrs['div'].values),)))

    shift_node = gs.Constant(f'{conv.name}_shift', np.array(remaining_shift))
    _inputs = list(conv.inputs) + list(rqs.inputs[1:]) + [shift_node]

    _outputs = rqs.outputs

    rqs_conv = gs.Node(op = 'RequantizedConv', name = name, attrs = {**conv.attrs, **rqs.attrs})
    graph.replace_insert_node(_inputs, _outputs, rqs_conv)

    return graph


@contextagnostic
class ConvRequantMergePass(ReplaceSequentialPatternPass):

    def __init__(self):
        graph = gs.Graph()
        _input = gs.Variable(name = 'input_1')
        output = graph.layer(inputs = [_input], outputs = ['conv_out'], op = 'Conv', name = 'conv1')
        output = graph.layer(inputs = output, outputs = ['rqs'], op = 'RequantShift', name = 'rqs1')
        graph.outputs.append(output)
        graph.inputs.append(_input)

        name = "_MERGE_CONVRQ_PASS"
        super().__init__(graph, _merge_conv_rq_fun, name)


def _merge_gemm_rq_fun(graph: gs.Graph, match: Match, name: str):
    matched_nodes = [m for k, m in match.nodes_map.items()]
    gemm = matched_nodes[0]
    rqs = matched_nodes[1]

    total_shift = 31 - np.log2(rqs.attrs['div'].values)

    add, mul = rqs.inputs[-1].values, rqs.inputs[-2].values
    if add.ndim == 0 and mul.ndim == 0:
        add, mul = add.astype(np.float64), mul.astype(np.float64)
    rqs.inputs[-1].values = np.round(add / (mul + 1e-3))  # normalize add

    # Reweight multiplicators:
    # Get maximum shift possible:
    mult_shift = min(total_shift, np.floor(np.log2(2**31 - rqs.inputs[1].values.max())))
    # get remaining shift:
    remaining_shift = total_shift - mult_shift

    # shift mult:
    rqs.inputs[1].values = rqs.inputs[1].values * 2**mult_shift
    # rqs.inputs[-1].values = np.round(rqs.inputs[-1].values / rqs.inputs[-2].values) # normalize add
    # shiftNode = gs.Constant(f'{gemm.name}_shift', np.array((31-np.log2(rqs.attrs['div'].values),)))

    # GEMM has add
    if len(list(gemm.inputs)) == 3:

        add, mul = rqs.inputs[2].values, rqs.inputs[1].values
        if add.ndim == 0 and mul.ndim == 0:
            add, mul = add.astype(np.float64), mul.astype(np.float64)
        offset = np.round(add / (mul + 1e-3))
        bias = gemm.inputs[2].values
        if offset.ndim == 0 and bias.ndim > 0 and np.issubdtype(bias.dtype, np.floating):
            offset = offset.astype(bias.dtype)  # numpy 1 kept a float array's type when adding a scalar
        gemm.inputs[2].values = bias + offset

        # Keep input, weight from GEMM
        # Take mul from RQS
        _inputs = list(gemm.inputs) + list(rqs.inputs[1:2])
    else:
        _inputs = list(gemm.inputs) + list(rqs.inputs[2:]) + list(rqs.inputs[1:2])
    _outputs = rqs.outputs
    attrs = {**gemm.attrs, **rqs.attrs}
    attrs['shift'] = gs.Constant(name = 'shift', values = np.array(remaining_shift))
    #attrs['mul']=gs.Constant(name='mul',values = np.array(rqs.inputs[1].values))
    rqs_gemm = gs.Node(op = 'RequantizedGemm', name = name, attrs = attrs)
    graph.replace_insert_node(_inputs, _outputs, rqs_gemm)

    return graph


@contextagnostic
class GEMMRequantMergePass(ReplaceSequentialPatternPass):

    def __init__(self):
        graph = gs.Graph()
        _input = gs.Variable(name = 'input_1')
        output = graph.layer(inputs = [_input], outputs = ['gemm_out'], op = 'Gemm', name = 'gemm')
        output = graph.layer(inputs = output, outputs = ['rqs'], op = 'RequantShift', name = 'rqs1')
        graph.outputs.append(output)
        graph.inputs.append(_input)

        name = "_MERGE_GEMM_RQ_PASS"
        super().__init__(graph, _merge_gemm_rq_fun, name)


@contextagnostic
class MatMulRequantMergePass(ReplaceSequentialPatternPass):

    def __init__(self):
        graph = gs.Graph()
        _input = gs.Variable(name = 'input_1')
        output = graph.layer(inputs = [_input], outputs = ['gemm_out'], op = 'MatMul', name = 'gemm')
        output = graph.layer(inputs = output, outputs = ['rqs'], op = 'RequantShift', name = 'rqs1')
        graph.outputs.append(output)
        graph.inputs.append(_input)

        name = "_MERGE_MATMUL_RQ_PASS"
        super().__init__(graph, _merge_gemm_rq_fun, name)


def _align_mhsa_fun(graph: gs.Graph, match: Match, name: str):
    matched_nodes = [m for k, m in match.nodes_map.items()]
    mhsa = matched_nodes[0]

    for idx, name in enumerate(["wq", "wk", "wv", "wo", "postattn", "preattn"]):
        total_shift = 31 - np.log2(mhsa.attrs[f'{name}_requant_div'].values)
        # Reweight multiplicators:
        # Get maximum:
        max_mult = mhsa.attrs[f'{name}_requant_mul'].values.max()
        # Get maximum shift possible:
        mult_shift = min(total_shift, np.floor(np.log2(2**31 / max_mult)))
        # get remaining shift:
        remaining_shift = total_shift - mult_shift

        # shift mult:
        mhsa.attrs[f'{name}_requant_mul'].values = mhsa.attrs[f'{name}_requant_mul'].values * 2**mult_shift
        mhsa.attrs[f'{name}_requant_shift'] = gs.Constant(name = f'{name}_requant_shift',
                                                          values = np.array(remaining_shift))

    return graph


@contextagnostic
class MHSAAlignmentPass(ReplaceSequentialPatternPass):

    def __init__(self):
        graph = gs.Graph()
        _input = gs.Variable(name = 'input_1')
        output = graph.layer(inputs = [_input], outputs = ['gemm_out'], op = 'MultiHeadSelfAttention', name = 'mhsa')
        graph.outputs.append(output)
        graph.inputs.append(_input)

        name = "_ALIGN_MHSA_PASS"
        super().__init__(graph, _align_mhsa_fun, name)


def _align_linear_attention_fun(graph: gs.Graph, match: Match, name: str):
    matched_nodes = [m for k, m in match.nodes_map.items()]
    linearattn = matched_nodes[0]

    for idx, name in enumerate(["wq", "wk", "wv", "wo", "postattn", "preattn", 'normalizer']):

        total_shift = 31 - np.log2(linearattn.attrs[f'{name}_requant_div'].values)
        # Reweight multiplicators:
        # Get maximum:
        max_mult = linearattn.attrs[f'{name}_requant_mul'].values.max()
        # Get maximum shift possible:
        assert max_mult < 2**31, "{linearattn.name} requant mul is too large!"
        mult_shift = min(total_shift, np.floor(np.log2(2**31 / max_mult)))

        # get remaining shift:
        remaining_shift = total_shift - mult_shift

        # shift mult:
        linearattn.attrs[f'{name}_requant_mul'].values = linearattn.attrs[f'{name}_requant_mul'].values * 2**mult_shift
        linearattn.attrs[f'{name}_requant_shift'] = gs.Constant(name = f'{name}_requant_shift',
                                                                values = np.array(remaining_shift))

    return graph


@contextagnostic
class LinearAttentionAlignmentPass(ReplaceSequentialPatternPass):

    def __init__(self):
        graph = gs.Graph()
        _input = gs.Variable(name = 'input_1')
        output = graph.layer(inputs = [_input], outputs = ['gemm_out'], op = 'LinearAttention', name = 'LA')
        graph.outputs.append(output)
        graph.inputs.append(_input)

        name = "_ALIGN_LinearAttention_PASS"
        super().__init__(graph, _align_linear_attention_fun, name)
