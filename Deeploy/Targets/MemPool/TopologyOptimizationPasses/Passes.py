# SPDX-FileCopyrightText: 2022 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

from functools import partial

import numpy as np
import onnx_graphsurgeon as gs

from Deeploy.CommonExtensions.OptimizationPasses.Matchers import BranchingMatcher, Match, NonBranchingMatcher
from Deeploy.CommonExtensions.OptimizationPasses.PassClasses import ReplaceSequentialPatternPass, contextagnostic


def merge_matmul_rq_fun(graph: gs.Graph, match: Match, name: str):
    matched_nodes = [m for k, m in match.nodes_map.items()]
    matmul = matched_nodes[0]
    rqs = matched_nodes[1]

    # WIESEP: Per element quantization is not supported for RQMatMul
    if len(rqs.inputs[2].shape) > 0 and rqs.inputs[2].shape[-1] != 1:
        return graph

    _inputs = list(matmul.inputs) + list(rqs.inputs[2:]) + list(rqs.inputs[1:2])
    _outputs = rqs.outputs

    attrs = {**matmul.attrs, **rqs.attrs}
    rqs_mat_mul = gs.Node(op = 'RQMatMul', name = name, attrs = attrs)
    graph.replace_insert_node(_inputs, _outputs, rqs_mat_mul)

    return graph


@contextagnostic
class MemPoolMatMulRequantMergePass(ReplaceSequentialPatternPass):

    def __init__(self):
        passes = []
        graph = gs.Graph()
        _input = gs.Variable(name = 'input_1')
        output = graph.layer(inputs = [_input], outputs = ['matmul_out'], op = 'MatMul', name = 'matmul')
        output = graph.layer(inputs = output, outputs = ['rqs'], op = 'RequantShift', name = 'rqs')
        graph.outputs.append(output)
        graph.inputs.append(_input)

        name = f"_MERGE_MATMUL_RQ_PASS"
        super().__init__(graph, merge_matmul_rq_fun, name)


def merge_gemm_rq_fun(graph: gs.Graph, match: Match, name: str):
    matched_nodes = [m for k, m in match.nodes_map.items()]
    gemm = matched_nodes[0]
    rqs = matched_nodes[1]

    # WIESEP: Per element quantization is not supported for RQGemm
    if len(rqs.inputs[2].shape) > 0 and rqs.inputs[2].shape[-1] != 1:
        return graph

    # WIESEP: Per column quantization is not supported for RQGemm
    if len(rqs.inputs[2].shape) > 2 and rqs.inputs[2].shape[-3] != 1:
        return graph

    _inputs = list(gemm.inputs) + list(rqs.inputs[2:]) + list(rqs.inputs[1:2])
    _outputs = rqs.outputs

    attrs = {**gemm.attrs, **rqs.attrs}
    rqs_gemm = gs.Node(op = 'RQGemm', name = name, attrs = attrs)
    graph.replace_insert_node(_inputs, _outputs, rqs_gemm)

    return graph


@contextagnostic
class MemPoolGEMMRequantMergePass(ReplaceSequentialPatternPass):

    def __init__(self):
        passes = []
        graph = gs.Graph()
        _input = gs.Variable(name = 'input_1')
        output = graph.layer(inputs = [_input], outputs = ['matmul_out'], op = 'Gemm', name = 'gemm')
        output = graph.layer(inputs = output, outputs = ['rqs'], op = 'RequantShift', name = 'rqs')
        graph.outputs.append(output)
        graph.inputs.append(_input)

        name = f"_MERGE_GEMM_RQ_PASS"
        super().__init__(graph, merge_gemm_rq_fun, name)


def _fuse_mhsa_fun(graph: gs.Graph, match: Match, name: str, batched_mat_mul = False):
    # matched_nodes = [m for k, m in match.nodes_map.items()]

    def get_named_node(nodes_map: dict, name: str) -> gs.Node | None:
        if name in nodes_map:
            return nodes_map[name]
        return None

    projection_q = get_named_node(match.nodes_map, 'Projection_q')
    bias_pq = get_named_node(match.nodes_map, 'Bias_Pq')
    requant_shift_pq = get_named_node(match.nodes_map, 'RequantShift_Pq')
    reshape_pq = get_named_node(match.nodes_map, 'Reshape_Pq')
    transpose_pq = get_named_node(match.nodes_map, 'Transpose_Pq')
    projection_k = get_named_node(match.nodes_map, 'Projection_k')
    bias_pk = get_named_node(match.nodes_map, 'Bias_Pk')
    requant_shift_pk = get_named_node(match.nodes_map, 'RequantShift_Pk')
    # Reshape_Pk = get_named_node(match.nodes_map, 'Reshape_Pk')
    # Transpose_Pk = get_named_node(match.nodes_map, 'Transpose_Pk')
    projection_v = get_named_node(match.nodes_map, 'Projection_v')
    bias_pv = get_named_node(match.nodes_map, 'Bias_Pv')
    requant_shift_pv = get_named_node(match.nodes_map, 'RequantShift_Pv')
    # Reshape_Pv = get_named_node(match.nodes_map, 'Reshape_Pv')
    transpose_pv = get_named_node(match.nodes_map, 'Transpose_Pv')
    # MatMul_a = get_named_node(match.nodes_map, 'MatMul_a')
    requant_shift_a = get_named_node(match.nodes_map, 'RequantShift_a')
    integer_div_a = get_named_node(match.nodes_map, 'IntegerDiv_a')
    # Softmax_a = get_named_node(match.nodes_map, 'Softmax_a')
    # MatMul_o = get_named_node(match.nodes_map, 'MatMul_o')
    requant_shift_o = get_named_node(match.nodes_map, 'RequantShift_o')

    # Check if we accidentally swapped Q and K
    if transpose_pq.attrs['perm'] != transpose_pv.attrs['perm']:
        projection_q = get_named_node(match.nodes_map, 'Projection_k')
        bias_pq = get_named_node(match.nodes_map, 'Bias_Pk')
        requant_shift_pq = get_named_node(match.nodes_map, 'RequantShift_Pk')
        reshape_pq = get_named_node(match.nodes_map, 'Reshape_Pk')
        transpose_pq = get_named_node(match.nodes_map, 'Transpose_Pk')
        projection_k = get_named_node(match.nodes_map, 'Projection_q')
        bias_pk = get_named_node(match.nodes_map, 'Bias_Pq')
        requant_shift_pk = get_named_node(match.nodes_map, 'RequantShift_Pq')
        # Reshape_Pk = get_named_node(match.nodes_map, 'Reshape_Pq')
        # Transpose_Pk = get_named_node(match.nodes_map, 'Transpose_Pq')

        assert transpose_pq.attrs['perm'] == transpose_pv.attrs[
            'perm'], "[MemPoolFuseMHSAPass] MHSA key and value permutation is not the same!"

    attrs = {}
    num_heads = reshape_pq.inputs[1].values[2]
    attrs['heads'] = num_heads
    attrs['dim_head'] = reshape_pq.inputs[1].values[-1]  # Projection Size
    attrs['dim'] = projection_q.inputs[0].shape[-2]  # Sequence Length
    attrs['S'] = projection_q.inputs[0].shape[-2]  # Sequence Length
    attrs['E'] = projection_q.inputs[1].shape[0]  # Embedding Size
    attrs['P'] = reshape_pq.inputs[1].values[-1]  # Projection Size

    attrs['wq_requant_mul'] = np.broadcast_to(requant_shift_pq.inputs[1].values.reshape(-1), [num_heads])
    attrs['wk_requant_mul'] = np.broadcast_to(requant_shift_pk.inputs[1].values.reshape(-1), [num_heads])
    attrs['wv_requant_mul'] = np.broadcast_to(requant_shift_pv.inputs[1].values.reshape(-1), [num_heads])

    # WIESEP: We also have to handle the integer div node!
    if integer_div_a is not None:
        attrs['preattn_requant_mul'] = np.broadcast_to(
            np.round(requant_shift_a.inputs[1].values.reshape(-1) / integer_div_a.inputs[1].values.reshape(-1)),
            [num_heads])
    else:
        attrs['preattn_requant_mul'] = np.broadcast_to(requant_shift_a.inputs[1].values.reshape(-1), [num_heads])

    attrs['postattn_requant_mul'] = np.broadcast_to(requant_shift_o.inputs[1].values.reshape(-1), [num_heads])

    attrs['wq_requant_div'] = np.broadcast_to(requant_shift_pq.attrs['div'].values.reshape(-1), [num_heads])
    attrs['wk_requant_div'] = np.broadcast_to(requant_shift_pk.attrs['div'].values.reshape(-1), [num_heads])
    attrs['wv_requant_div'] = np.broadcast_to(requant_shift_pv.attrs['div'].values.reshape(-1), [num_heads])
    attrs['preattn_requant_div'] = np.broadcast_to(requant_shift_a.attrs['div'].values.reshape(-1), [num_heads])
    attrs['postattn_requant_div'] = np.broadcast_to(requant_shift_o.attrs['div'].values.reshape(-1), [num_heads])

    _inputs = []
    _inputs.append(projection_q.inputs[0])
    _inputs.append(projection_k.inputs[0])
    _inputs.append(projection_v.inputs[0])

    def separate_heads(x: np.ndarray, heads: int, dim_head: int):
        return np.transpose(np.reshape(x, (-1, heads, dim_head)), (1, 0, 2))

    def get_constant_input(n: gs.Node):
        for input in n.inputs:
            if isinstance(input, gs.Constant):
                return input.values
        assert False, f"Did not find constant input for {n} node"

    def get_constant_input_or_zeros(n: gs.Node, shape):
        if n is None:
            return np.zeros(shape)
        else:
            return get_constant_input(n)

    # Transform from MUL-DIV-ADD to MUL-ADD-DIV
    attrs['wq_requant_add'] = np.broadcast_to(requant_shift_pq.inputs[2].values.reshape(-1) // attrs['wq_requant_div'],
                                              [num_heads])
    attrs['wk_requant_add'] = np.broadcast_to(requant_shift_pk.inputs[2].values.reshape(-1) // attrs['wk_requant_div'],
                                              [num_heads])
    attrs['wv_requant_add'] = np.broadcast_to(requant_shift_pv.inputs[2].values.reshape(-1) // attrs['wv_requant_div'],
                                              [num_heads])
    attrs['preattn_requant_add'] = np.broadcast_to(
        requant_shift_a.inputs[2].values.reshape(-1) // attrs['preattn_requant_div'], [num_heads])
    attrs['postattn_requant_add'] = np.broadcast_to(
        requant_shift_o.inputs[2].values.reshape(-1) // attrs['postattn_requant_div'], [num_heads])

    _inputs += [
        gs.Constant(name = name + '_wq_weight',
                    values = separate_heads(get_constant_input(projection_q), attrs['heads'], attrs['P']))
    ]
    _inputs += [
        gs.Constant(name = name + '_wq_bias',
                    values = separate_heads(get_constant_input_or_zeros(bias_pq, (1, attrs['heads'], 1, attrs['P'])),
                                            attrs['heads'], attrs['P']))
    ]

    _inputs += [
        gs.Constant(name = name + '_wk_weight',
                    values = separate_heads(get_constant_input(projection_k), attrs['heads'], attrs['P']))
    ]
    _inputs += [
        gs.Constant(name = name + '_wk_bias',
                    values = separate_heads(get_constant_input_or_zeros(bias_pk, (1, attrs['heads'], 1, attrs['P'])),
                                            attrs['heads'], attrs['P']))
    ]

    _inputs += [
        gs.Constant(name = name + '_wv_weight',
                    values = separate_heads(get_constant_input(projection_v), attrs['heads'], attrs['P']))
    ]
    _inputs += [
        gs.Constant(name = name + '_wv_bias',
                    values = separate_heads(get_constant_input_or_zeros(bias_pv, (1, attrs['heads'], 1, attrs['P'])),
                                            attrs['heads'], attrs['P']))
    ]

    if batched_mat_mul:
        projection_po = get_named_node(match.nodes_map, 'Projection_Po')
        bias_po = get_named_node(match.nodes_map, 'Bias_Po')
        requant_shift_po = get_named_node(match.nodes_map, 'RequantShift_Po')

        attrs['n_levels'] = requant_shift_po.attrs['n_levels_out'].values.reshape(1)
        attrs['signed'] = requant_shift_po.attrs['signed'].values.reshape(1)
        attrs['wo_requant_mul'] = np.broadcast_to(requant_shift_po.inputs[1].values.reshape(-1), [num_heads])
        attrs['wo_requant_div'] = np.broadcast_to(requant_shift_po.attrs['div'].values.reshape(-1), [num_heads])
        attrs['wo_requant_add'] = np.broadcast_to(requant_shift_po.inputs[2].values.reshape(-1),
                                                  [num_heads]) // attrs['wo_requant_div']

        _inputs += [
            gs.Constant(name = name + '_wo_weight',
                        values = np.reshape(get_constant_input(projection_po), (attrs['heads'], attrs['P'], -1)))
        ]
        _inputs += [
            gs.Constant(name = name + '_wo_bias',
                        values = np.reshape(get_constant_input_or_zeros(bias_po, (1, attrs['heads'], 1, attrs['E'])),
                                            (attrs['heads'], attrs['E'])))
        ]

        _outputs = requant_shift_po.outputs
        mhsa = gs.Node(op = 'MHSA', name = name, attrs = attrs)
        graph.replace_insert_node(_inputs, _outputs, mhsa)
    else:
        # Extract ouptut projection for each head
        attrs['wo_requant_mul'] = np.empty((num_heads))
        attrs['wo_requant_div'] = np.empty((num_heads))
        attrs['wo_requant_add'] = np.empty((num_heads))
        wo_weight = np.empty((num_heads, attrs['P'], attrs['E']))
        wo_bias = np.empty((num_heads, 1, attrs['E']))
        outputs = []
        for h in range(num_heads):
            gather_po = get_named_node(match.nodes_map, f'Gather_o_{h}')
            index_h = int(get_constant_input(gather_po))
            mat_mul_po = get_named_node(match.nodes_map, f'MatMul_Po_{h}')
            bias_po = get_named_node(match.nodes_map, f'Bias_Po_{h}')
            requant_shift_po = get_named_node(match.nodes_map, f'RequantShift_Po_{h}')
            outputs.append(requant_shift_po.outputs[0])

            attrs['wo_requant_mul'][index_h] = requant_shift_po.inputs[1].values.item()
            attrs['wo_requant_div'][index_h] = requant_shift_po.attrs['div'].values.item()
            attrs['wo_requant_add'][index_h] = requant_shift_po.inputs[2].values.item(
            ) // attrs['wo_requant_div'][index_h]
            wo_weight[index_h] = get_constant_input(mat_mul_po)
            wo_bias[index_h] = get_constant_input_or_zeros(bias_po, (1, attrs['E']))

        _inputs += [gs.Constant(name = name + '_wo_weight', values = wo_weight)]
        _inputs += [gs.Constant(name = name + '_wo_bias', values = wo_bias)]

        # Extract final output
        attrs['n_levels'] = requant_shift_po.attrs['n_levels_out'].values.reshape(1)
        attrs['signed'] = requant_shift_po.attrs['signed'].values.reshape(1)

        if num_heads > 1:
            _output = get_named_node(match.nodes_map, f'Add_Po_{num_heads-2}').outputs[0]
        else:
            _output = get_named_node(match.nodes_map, f'RequantShift_Po_0').outputs[0]

        mhsa_out = graph.layer(inputs = _inputs, outputs = [name + f'_out'], op = 'MHSA', name = name, attrs = attrs)
        graph.layer(inputs = mhsa_out,
                    outputs = [_output],
                    op = 'ReduceSum',
                    name = name + "_sum",
                    attrs = {
                        'axes': [1],
                        "keepdims": "0"
                    })

        mhsa_out[0].shape = [_output.shape[0]] + [int(num_heads)] + _output.shape[1:]
        mhsa_out[0].dtype = np.float32
        # Disconnect input nodes of all output tensors
        _output.inputs = _output.inputs[-1:]

        graph.cleanup().toposort()

    return graph


@contextagnostic
class MemPoolFuseMHSAPass(ReplaceSequentialPatternPass):

    def __init__(self, num_heads, integer_div = False, pre_soft_max_rq = True, bias = False):

        graph = gs.Graph()
        _input_q = gs.Variable(name = 'input_q')
        _input_k = gs.Variable(name = 'input_k')
        _input_v = gs.Variable(name = 'input_v')

        # Query Projection
        output_q = graph.layer(inputs = [_input_q], outputs = ['pQ'], op = 'MatMul', name = 'Projection_q')
        if bias:
            output_q = graph.layer(inputs = output_q, outputs = ['pQ_b'], op = 'Add', name = 'Bias_Pq')
        output_q = graph.layer(inputs = output_q, outputs = ['pQ_rq'], op = 'RequantShift', name = 'RequantShift_Pq')
        output_q = graph.layer(inputs = output_q, outputs = ['pQ_r'], op = 'Reshape', name = 'Reshape_Pq')
        output_q = graph.layer(inputs = output_q, outputs = ['pQ_t'], op = 'Transpose', name = 'Transpose_Pq')

        # Key Projection
        output_k = graph.layer(inputs = [_input_k], outputs = ['pK'], op = 'MatMul', name = 'Projection_k')
        if bias:
            output_k = graph.layer(inputs = output_k, outputs = ['pK_b'], op = 'Add', name = 'Bias_Pk')
        output_k = graph.layer(inputs = output_k, outputs = ['pK_rq'], op = 'RequantShift', name = 'RequantShift_Pk')
        output_k = graph.layer(inputs = output_k, outputs = ['pK_r'], op = 'Reshape', name = 'Reshape_Pk')
        output_k = graph.layer(inputs = output_k, outputs = ['pK_t'], op = 'Transpose', name = 'Transpose_Pk')

        # Value Projection
        output_v = graph.layer(inputs = [_input_v], outputs = ['pV'], op = 'MatMul', name = 'Projection_v')
        if bias:
            output_v = graph.layer(inputs = output_v, outputs = ['pV_b'], op = 'Add', name = 'Bias_Pv')
        output_v = graph.layer(inputs = output_v, outputs = ['pV_rq'], op = 'RequantShift', name = 'RequantShift_Pv')
        output_v = graph.layer(inputs = output_v, outputs = ['pV_r'], op = 'Reshape', name = 'Reshape_Pv')
        output_v = graph.layer(inputs = output_v, outputs = ['pV_t'], op = 'Transpose', name = 'Transpose_Pv')

        # Attention Matrix
        output_a = graph.layer(inputs = output_q + output_k, outputs = ['a'], op = 'MatMul', name = 'MatMul_a')
        if pre_soft_max_rq:
            output_a = graph.layer(inputs = output_a, outputs = ['a_rq'], op = 'RequantShift', name = 'RequantShift_a')

        if integer_div:
            output_a = graph.layer(inputs = output_a, outputs = ['a_d'], op = 'IntegerDiv', name = 'IntegerDiv_a')

        output_a = graph.layer(inputs = output_a, outputs = ['a_s'], op = 'ITAPartialMax', name = 'Softmax_a')

        # Attention
        output = graph.layer(inputs = output_v + output_a, outputs = ['o'], op = 'MatMul', name = 'MatMul_o')

        if num_heads == -1:
            # WIESEP: This only works if the output projection is a batched matrix multiplication
            output = graph.layer(inputs = output, outputs = ['o_rq'], op = 'RequantShift', name = 'RequantShift_o')
            # output = graph.layer(inputs = output, outputs = ['o_t'], op = 'Transpose', name = 'Transpose_o')
            # output = graph.layer(inputs = output, outputs = ['o_r'], op = 'Reshape', name = 'Reshape_Po')
            output = graph.layer(inputs = output, outputs = ['pO'], op = 'MatMul', name = 'Projection_Po')
            if bias:
                output = graph.layer(inputs = output, outputs = ['pO_b'], op = 'Add', name = 'Bias_Po')
            output = graph.layer(inputs = output, outputs = ['pO_rq'], op = 'RequantShift', name = 'RequantShift_Po')
        else:
            attention = graph.layer(inputs = output, outputs = ['o_rq'], op = 'RequantShift', name = 'RequantShift_o')

            projection_out = []
            for i in range(num_heads):
                output = graph.layer(inputs = attention, outputs = [f'o_{i}'], op = 'Gather', name = f'Gather_o_{i}')
                output = graph.layer(inputs = output, outputs = [f'pO_{i}'], op = 'MatMul', name = f'MatMul_Po_{i}')
                if bias:
                    output = graph.layer(inputs = output, outputs = ['pO_{i}_b'], op = 'Add', name = f'Bias_Po_{i}')
                output = graph.layer(inputs = output,
                                     outputs = [f'pO_{i}_rq'],
                                     op = 'RequantShift',
                                     name = f'RequantShift_Po_{i}')
                projection_out.extend(output)

            for i in range(num_heads - 1):
                if i == 0:
                    inp = [projection_out[0], projection_out[i + 1]]
                else:
                    inp = [output[0], projection_out[i + 1]]

                output = graph.layer(inputs = inp, outputs = [f'pO_sum_{i}'], op = 'Add', name = f'Add_Po_{i}')

        graph.outputs.append(output[0])
        graph.inputs.append(_input_q)
        graph.inputs.append(_input_k)
        graph.inputs.append(_input_v)

        name = "_FUSE_MHSA_PASS"

        # WIESEP: Debug Export pattern graph to ONNX
        # model = gs.export_onnx(graph, False)
        # onnx.save(model, f'pattern_{name}.onnx')

        super().__init__(graph,
                         partial(_fuse_mhsa_fun, batched_mat_mul = (num_heads == -1)),
                         name,
                         matcher = BranchingMatcher())


def _split_mhsa_fun(graph: gs.Graph, match: Match, name: str):

    def get_named_node(nodes_map: dict, name: str) -> gs.Node:
        if name in nodes_map:
            return nodes_map[name]
        raise KeyError(f"Did not find node with name {name}")

    mhsa = get_named_node(match.nodes_map, 'MHSA')

    input_q = mhsa.inputs[0]
    input_kv = mhsa.inputs[1]
    reduce_sum = get_named_node(match.nodes_map, 'ReduceSum')
    requant_shift = get_named_node(match.nodes_map, 'RequantShift')

    _outputs = requant_shift.outputs

    # Calculate the number of heads
    num_heads = int(np.asarray(mhsa.attrs['heads']).item())
    s = int(np.asarray(mhsa.attrs['dim']).item())
    e = input_kv.shape[-1]
    p = int(np.asarray(mhsa.attrs['dim_head']).item())

    if num_heads == 1:
        return graph

    # Create a list to hold the output nodes
    mhsa_outputs = []

    def extract_head(num_heads: int, i: int):
        _attrs = {}
        _attrs['dim'] = mhsa.attrs['dim']
        _attrs['dim_head'] = mhsa.attrs['dim_head']
        _attrs['heads'] = num_heads
        _attrs['n_levels'] = mhsa.attrs['n_levels']
        _attrs['signed'] = mhsa.attrs['signed']

        _attr_names = [
            "wq_requant_add", "wk_requant_add", "wv_requant_add", "wo_requant_add", "preattn_requant_add",
            "postattn_requant_add", "wq_requant_mul", "wk_requant_mul", "wv_requant_mul", "wo_requant_mul",
            "preattn_requant_mul", "postattn_requant_mul", "wq_requant_div", "wk_requant_div", "wv_requant_div",
            "wo_requant_div", "preattn_requant_div", "postattn_requant_div"
        ]
        for att in _attr_names:
            _attrs[att] = mhsa.attrs[att][i:i + num_heads]

        _inputs = [input_q, input_kv, input_kv]
        _inputs_names = ["wq_weight", "wq_bias", "wk_weight", "wk_bias", "wv_weight", "wv_bias", "wo_weight", "wo_bias"]
        for idx, inp in enumerate(_inputs_names):
            _inputs += [
                gs.Constant(name = name + f'_MHSA_H{i}_{i+num_heads-1}_{inp}',
                            values = mhsa.inputs[idx + 3].values[i:i + num_heads])
            ]

        # Create a new MHSA node for the current set of 4 heads
        mhsa_out = graph.layer(inputs = _inputs,
                               outputs = [name + f'_MHSA_H{i}_{i+num_heads-1}_out'],
                               op = 'MHSA',
                               name = name + f'_MHSA_H{i}_{i+num_heads-1}',
                               attrs = _attrs)

        # Append the new MHSA node to the output nodes list
        output_sum = graph.layer(inputs = mhsa_out,
                                 outputs = [name + f'_MHSA_H{i}_{i+num_heads-1}_out_sum'],
                                 op = 'ReduceSum',
                                 name = name + f'_ReduceSum_H{i}_{i+num_heads-1}',
                                 attrs = reduce_sum.attrs)
        mhsa_outputs.extend(output_sum)

    # Split the MHSA node into multiple MHSA nodes calculating 4, 2 or 1 heads each
    for i in range(0, num_heads, 4):
        if i + 4 <= num_heads:
            extract_head(4, i)
        elif i + 3 <= num_heads:
            extract_head(2, i)
            extract_head(1, i + 2)
        elif i + 2 <= num_heads:
            extract_head(2, i)
        else:
            extract_head(1, i)

    # Add layer to sum all heads
    out_sum = graph.layer(inputs = mhsa_outputs, outputs = [name + '_Out_sum'], op = 'Add', name = name + '_Add')

    # Add final requantiztion step
    requant_shift.inputs = out_sum + requant_shift.inputs[1:]
    # graph.layer(inputs=out_sum, outputs = _outputs, op = 'RequantShift', name = name + '_RequantShift')

    graph.delete_node(mhsa)
    # graph.deleteNode(ReduceSum)
    # graph.deleteNode(RequantShift)

    graph.cleanup().toposort()

    return graph


@contextagnostic
class MemPoolSplitMHSAPass(ReplaceSequentialPatternPass):

    def __init__(self):
        graph = gs.Graph()
        _input_q = gs.Variable(name = 'input_q')
        _input_kv = gs.Variable(name = 'input_kv')

        output = graph.layer(inputs = [_input_q, _input_kv], outputs = ['Out'], op = 'MHSA', name = 'MHSA')

        output = graph.layer(inputs = output, outputs = ['Out_sum'], op = 'ReduceSum', name = 'ReduceSum')
        output = graph.layer(inputs = output, outputs = ['Out_sum_rqs'], op = 'RequantShift', name = 'RequantShift')

        graph.outputs.append(output)
        graph.inputs.append(_input_q)
        graph.inputs.append(_input_kv)

        name = "_SPLIT_MHSA_PASS"
        super().__init__(graph, _split_mhsa_fun, name, matcher = NonBranchingMatcher())
