# SPDX-FileCopyrightText: 2021 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

import copy
from itertools import zip_longest

import numpy as np

from deeploy import ConstantBuffer, NetworkContext, NodeMapper, ONNXLayer, OperatorRepresentation, Shape
from deeploy.reference.parsers import ReduceLogSumExpParser, resolve_channels_first

__all__ = [
    "AddLayer",
    "AveragePoolLayer",
    "BatchNormalizationLayer",
    "CLCALayer",
    "CeilLayer",
    "ClipLayer",
    "Col2ImLayer",
    "ConcatLayer",
    "ConvLayer",
    "ConvTransposeLayer",
    "DebugPrintLayer",
    "DequantLayer",
    "DivLayer",
    "EluLayer",
    "ExpLayer",
    "FloorLayer",
    "GELUGradLayer",
    "GELULayer",
    "GEMMLayer",
    "GatherLayer",
    "GlobalAveragePoolLayer",
    "GlobalMaxPoolLayer",
    "GroupNormLayer",
    "HardSwishLayer",
    "ITAMaxLayer",
    "InstanceNormLayer",
    "LayerNormGradLayer",
    "LayerNormLayer",
    "LeakyReluLayer",
    "LinearAttentionLayer",
    "MHSALayer",
    "MatMulLayer",
    "MaxPoolLayer",
    "MulLayer",
    "PadLayer",
    "PowLayer",
    "QuantLayer",
    "RMSNormLayer",
    "RQGEMMLayer",
    "RQIntegerDivLayer",
    "RQMatMulLayer",
    "RQSConvLayer",
    "RQSiGELULayer",
    "RQSiHardswishLayer",
    "ReduceLogSumExpLayer",
    "ReduceMeanLayer",
    "ReduceSumLayer",
    "ReluLayer",
    "RequantShiftLayer",
    "ReshapeLayer",
    "ResizeLayer",
    "SGDLayer",
    "ScatterLayer",
    "SeluLayer",
    "SigmoidLayer",
    "SliceLayer",
    "SoftmaxCrossEntropyLossGradLayer",
    "SoftmaxCrossEntropyLossLayer",
    "SoftmaxGradLayer",
    "SoftmaxLayer",
    "SplitLayer",
    "SqrtLayer",
    "SubLayer",
    "SwishLayer",
    "TanhLayer",
    "TransposeLayer",
    "iHardswishLayer",
    "iNoNormLayer",
    "iRMSNormLayer",
]


class SingleOperationPerElementLayer(ONNXLayer):

    def compute_ops(self):
        return self.mapper.parser.op_repr['size']


class ConcatLayer(ONNXLayer):

    def __init__(self, maps: list[NodeMapper]):
        super().__init__(maps)


class SplitLayer(ONNXLayer):
    pass


class iRMSNormLayer(ONNXLayer):

    def __init__(self, maps: list[NodeMapper]):
        super().__init__(maps)


class SliceLayer(ONNXLayer):

    def __init__(self, maps: list[NodeMapper]):
        super().__init__(maps)


class ReshapeLayer(ONNXLayer):

    def __init__(self, maps: list[NodeMapper]):
        super().__init__(maps)


class GatherLayer(ONNXLayer):

    def __init__(self, maps: list[NodeMapper]):
        super().__init__(maps)


class GELULayer(ONNXLayer):

    def __init__(self, maps: list[NodeMapper]):
        super().__init__(maps)

    def compute_ops(self):
        size = self.mapper.parser.op_repr['size']
        # RW: Sigmoid approximation
        mul1 = size  # Multiply by 1.702
        neg = size  # Negate the result
        exp = size  # Compute exponential
        add = size  # Add 1
        div = size  # Division for sigmoid
        mul2 = size  # Final multiplication by x

        return mul1 + neg + exp + add + div + mul2


class GELUGradLayer(ONNXLayer):

    def __init__(self, maps: list[NodeMapper]):
        super().__init__(maps)

    def compute_ops(self):
        size = self.mapper.parser.op_repr['size']
        ops_per_element = 9
        gelu_grad_ops = size * ops_per_element
        return gelu_grad_ops


class iHardswishLayer(ONNXLayer):

    def __init__(self, maps: list[NodeMapper]):
        super().__init__(maps)


class iNoNormLayer(ONNXLayer):

    def __init__(self, maps: list[NodeMapper]):
        super().__init__(maps)

    def compute_ops(self):
        return self.mapper.parser.op_repr['size'] * 4  # 2 mul, 1 add, 1 right shift

    def compute_shapes(self, input_shapes: Shape, output_shapes: Shape, op_repr: OperatorRepresentation,
                       channels_first: bool) -> tuple[Shape]:

        # JUNGVI: Broadcast the weights and bias to have as many dimensions as the inputs
        input_shapes[1] = [1] * (len(input_shapes[0]) - len(input_shapes[1])) + list(input_shapes[1])
        input_shapes[2] = input_shapes[1]
        return (input_shapes, output_shapes)


class RQSiGELULayer(GELULayer):

    def __init__(self, maps: list[NodeMapper]):
        super().__init__(maps)


class RQSiHardswishLayer(iHardswishLayer):

    def __init__(self, maps: list[NodeMapper]):
        super().__init__(maps)


class SoftmaxLayer(ONNXLayer):

    def __init__(self, maps: list[NodeMapper]):
        super().__init__(maps)

    def compute_ops(self):

        size = self.mapper.parser.op_repr['size']
        last_dim_length = self.mapper.parser.op_repr['lastDimLength']
        batch_size = size // last_dim_length

        max_ops = last_dim_length - 1
        exp_ops = last_dim_length * 2
        sum_ops = last_dim_length - 1
        div_ops = last_dim_length
        ops_per_batch = max_ops + exp_ops + sum_ops + div_ops
        total_ops = ops_per_batch * batch_size

        return total_ops


class SoftmaxGradLayer(ONNXLayer):

    def __init__(self, maps: list[NodeMapper]):
        super().__init__(maps)

    def compute_ops(self):
        input_size = self.mapper.parser.op_repr['size']

        # SoftmaxGrad operation: dy * (y - (y * sum(dy * y)))
        mul_ops = input_size
        sum_ops = input_size
        broadcast_mul_ops = input_size
        sub_ops = input_size
        final_mul_ops = input_size

        return mul_ops + sum_ops + broadcast_mul_ops + sub_ops + final_mul_ops


class ITAMaxLayer(ONNXLayer):

    def __init__(self, maps: list[NodeMapper]):
        super().__init__(maps)


class RequantShiftLayer(ONNXLayer):

    def __init__(self, maps: list[NodeMapper]):
        super().__init__(maps)

    def compute_shapes(self, input_shapes: list[Shape], output_shapes: Shape, op_repr,
                       channels_first) -> tuple[Shape, Shape]:

        # Resolve the layout once, from the parameter shapes before broadcasting. RequantShiftParser.parseNodeCtxt and
        # the templates read it back from operatorRepresentation.
        parameter_size = int(max(np.prod(input_shapes[idx]) for idx in (1, 2)))
        channels_first = resolve_channels_first(self.node, input_shapes[0],
                                                parameter_size if parameter_size > 1 else None, channels_first)
        op_repr['channels_first'] = channels_first

        if channels_first:
            channel_dim = input_shapes[0][1]
            input_shapes[2] = [input_shapes[0][0], channel_dim] + list(input_shapes[2][1:])
            input_shapes[1] = [input_shapes[0][0], channel_dim] + list(input_shapes[1][1:])
        else:
            channel_dim = input_shapes[0][-1]
            for idx in (1, 2):
                if np.prod(input_shapes[idx]) == 1:
                    input_shapes[idx] = [input_shapes[0][0], channel_dim]
                else:
                    input_shapes[idx] = [input_shapes[0][0]] + list(input_shapes[idx])

        return (input_shapes, output_shapes)

    def compute_ops(self):
        return self.mapper.parser.op_repr['size'] * 3  # One add, one mul, one div


class AddLayer(SingleOperationPerElementLayer):

    def compute_shapes(self, input_shapes: Shape, output_shapes: Shape, op_repr, channels_first) -> tuple[Shape, Shape]:

        if len(input_shapes[0]) > len(input_shapes[1]):
            input_shapes[1] = input_shapes[0]
        else:
            input_shapes[0] = input_shapes[1]

        output_shapes = [input_shapes[0]]
        return (input_shapes, output_shapes)


SubLayer = AddLayer


class MatMulLayer(ONNXLayer):

    def __init__(self, maps: list[NodeMapper]):
        super().__init__(maps)

    def compute_ops(self):
        return 2 * self.mapper.parser.op_repr['M'] * self.mapper.parser.op_repr['N'] * self.mapper.parser.op_repr[
            'O'] * self.mapper.parser.op_repr['batch']

    def compute_shapes(self, input_shapes: tuple[Shape, Shape], output_shapes: Shape, op_repr,
                       channels_first) -> tuple[tuple[Shape, Shape], Shape]:

        a_shape, b_shape = input_shapes
        if len(a_shape) < 2:
            a_shape = [1] * (2 - len(a_shape)) + a_shape

        if len(b_shape) < 2:
            b_shape = b_shape + [1] * (2 - len(b_shape))

        if a_shape[-1] != b_shape[-2]:
            raise ValueError(f"MatMul requires A.shape[-1] == B.shape[-2], but got {a_shape} and {b_shape}")

        if len(a_shape) > len(b_shape):
            b_shape = [1] * (len(a_shape) - len(b_shape)) + list(b_shape)

        elif len(a_shape) < len(b_shape):
            a_shape = [1] * (len(b_shape) - len(a_shape)) + list(a_shape)

        return [a_shape, b_shape], output_shapes


class RQMatMulLayer(MatMulLayer):

    def __init__(self, maps: list[NodeMapper]):
        super().__init__(maps)

    def compute_shapes(self, input_shapes: list[Shape], output_shapes: Shape, op_repr,
                       channels_first) -> tuple[Shape, Shape]:

        channel_dim = input_shapes[0][1]
        input_shapes[3] = [input_shapes[0][0]] + list(input_shapes[3][1:])
        input_shapes[2] = [input_shapes[0][0]] + list(input_shapes[2][1:])

        return (input_shapes, output_shapes)

    def compute_ops(self):
        matmul = super().compute_ops()
        rqs = self.mapper.parser.op_repr['size'] * 3
        return matmul + rqs


class PowLayer(ONNXLayer):

    def __init__(self, maps: list[NodeMapper]):
        super().__init__(maps)


class SqrtLayer(ONNXLayer):

    def __init__(self, maps: list[NodeMapper]):
        super().__init__(maps)


class DivLayer(ONNXLayer):

    def __init__(self, maps: list[NodeMapper]):
        super().__init__(maps)


class RQIntegerDivLayer(DivLayer):

    def __init__(self, maps: list[NodeMapper]):
        super().__init__(maps)


class GEMMLayer(ONNXLayer):

    def __init__(self, maps: list[NodeMapper]):
        super().__init__(maps)

    def compute_shapes(self, input_shapes: Shape, output_shapes: Shape, op_repr, channels_first) -> tuple[Shape, Shape]:
        if op_repr['transA']:
            m = input_shapes[0][-1]
        else:
            m = input_shapes[0][-2]

        if op_repr['transB']:
            n = input_shapes[1][-2]
        else:
            n = input_shapes[1][-1]

        if len(input_shapes) == 3:
            input_shapes[2] = [m, n]

        return (input_shapes, output_shapes)

    def compute_ops(self):
        matmul = 2 * self.mapper.parser.op_repr['M'] * self.mapper.parser.op_repr['N'] * self.mapper.parser.op_repr[
            'O'] * self.mapper.parser.op_repr['batch']
        gemm = matmul + 3 * self.mapper.parser.op_repr['M'] * self.mapper.parser.op_repr[
            'O'] * self.mapper.parser.op_repr['batch']

        return gemm


class RQGEMMLayer(GEMMLayer):

    def __init__(self, maps: list[NodeMapper]):
        super().__init__(maps)

    def compute_shapes(self, input_shapes: list[Shape], output_shapes: Shape, op_repr,
                       channels_first) -> tuple[Shape, Shape]:
        if op_repr['transA']:
            m = input_shapes[0][-1]
        else:
            m = input_shapes[0][-2]

        if op_repr['transB']:
            n = input_shapes[1][-2]
        else:
            n = input_shapes[1][-1]

        if len(input_shapes) == 5:
            input_shapes[2] = [m, n]
            input_shapes[4] = [input_shapes[0][0]] + list(input_shapes[4][1:])
            input_shapes[3] = [input_shapes[0][0]] + list(input_shapes[3][1:])
        else:
            input_shapes[3] = [input_shapes[0][0]] + list(input_shapes[3][1:])
            input_shapes[2] = [
                input_shapes[0][0],
            ] + list(input_shapes[2][1:])

        return (input_shapes, output_shapes)

    def compute_ops(self):
        gemm = super().compute_ops()
        rqs = self.mapper.parser.op_repr['size'] * 3
        return gemm + rqs


class MulLayer(SingleOperationPerElementLayer):
    """Mul with the subset of ONNX broadcasting that the Mul kernels implement.

    The kernels index each operand either element-wise (``X[i]`` for ``i < size``) or as a single scalar (``X[0]``),
    so ``compute_shapes`` never gives an operand a shape with more elements than it actually stores:

    - an operand with as many elements as the output is relabeled to the output shape (same data, same layout);
    - a single-element operand is relabeled to ``(1,)``;
    - any other constant operand is relabeled to the output shape, which makes ``ONNXLayer.broadcast`` materialize
      its values with ``np.broadcast_to`` (this costs one element per output element);
    - any other non-constant operand keeps its real shape. Relabeling it would not give it more data, so
      ``MulParser`` rejects the node instead.
    """

    # Per input: whether it is a ConstantBuffer. Set by broadcast(), since computeShapes only receives shapes.
    _constant_inputs: tuple[bool, ...] = ()

    @staticmethod
    def broadcast_shape(lhs_shape: Shape, rhs_shape: Shape) -> tuple[int, ...]:
        lhs_shape = tuple(lhs_shape)
        rhs_shape = tuple(rhs_shape)
        broadcast_shape = []

        for lhs_dim, rhs_dim in zip_longest(reversed(lhs_shape), reversed(rhs_shape), fillvalue = 1):
            if lhs_dim != rhs_dim and lhs_dim != 1 and rhs_dim != 1:
                raise ValueError(f"Cannot broadcast Mul input shapes {lhs_shape} and {rhs_shape}")
            broadcast_shape.append(rhs_dim if lhs_dim == 1 else lhs_dim)

        return tuple(reversed(broadcast_shape))

    def compute_shapes(self, input_shapes: Shape, output_shapes: Shape, op_repr, channels_first) -> tuple[Shape, Shape]:

        out_shape = self.broadcast_shape(input_shapes[0], input_shapes[1])
        out_size = int(np.prod(out_shape))

        for idx in range(2):
            size = int(np.prod(input_shapes[idx]))
            is_constant = idx < len(self._constant_inputs) and self._constant_inputs[idx]
            if size == out_size or (is_constant and size != 1):
                input_shapes[idx] = out_shape
            elif size == 1:
                input_shapes[idx] = (1,)
            else:
                input_shapes[idx] = tuple(input_shapes[idx])

        return (input_shapes, output_shapes)

    def broadcast(self, ctxt: NetworkContext, default_channels_first: bool = True) -> NetworkContext:
        self._constant_inputs = tuple(
            isinstance(ctxt.lookup(tensor.name), ConstantBuffer) for tensor in self.node.inputs)
        return super().broadcast(ctxt, default_channels_first)


class ConvLayer(ONNXLayer):

    def __init__(self, maps: list[NodeMapper]):
        super().__init__(maps)

    def compute_shapes(self, input_shapes: Shape, output_shapes: Shape, op_repr, channels_first) -> tuple[Shape, Shape]:
        if len(input_shapes) == 3:
            input_shapes[2] = (input_shapes[1][0],)
        return (input_shapes, output_shapes)

    def compute_ops(self):
        if "group" in self.mapper.parser.op_repr:
            groups = self.mapper.parser.op_repr['group']
        else:
            groups = 1
        ops_per_px = int(
            np.prod(self.mapper.parser.op_repr['kernel_shape']) * self.mapper.parser.op_repr['ch_im_in'] *
            self.mapper.parser.op_repr['ch_im_out'] / groups) * 2
        if 'dim_im_out_y' in self.mapper.parser.op_repr:
            num_px = self.mapper.parser.op_repr['dim_im_out_x'] * self.mapper.parser.op_repr['dim_im_out_y']
        else:
            num_px = self.mapper.parser.op_repr['dim_im_out_x']
        return num_px * ops_per_px


class RQSConvLayer(ConvLayer):

    def __init__(self, maps: list[NodeMapper]):
        super().__init__(maps)

    def compute_ops(self):
        conv = super().compute_ops()

        if 'dim_im_out_y' in self.mapper.parser.op_repr:
            rqs = self.mapper.parser.op_repr['dim_im_out_x'] * self.mapper.parser.op_repr['dim_im_out_y'] * 3
        else:
            rqs = self.mapper.parser.op_repr['dim_im_out_x'] * 3

        return conv + rqs


class PadLayer(ONNXLayer):

    def __init__(self, maps: list[NodeMapper]):
        super().__init__(maps)


class MaxPoolLayer(ONNXLayer):

    def __init__(self, maps: list[NodeMapper]):
        super().__init__(maps)

    def compute_ops(self):
        kernel_shape = self.mapper.parser.op_repr['kernel_shape']
        elements_per_window = int(np.prod(kernel_shape))
        data_out_size = self.mapper.parser.op_repr['data_out_size']
        comparisons_per_window = elements_per_window - 1
        total_ops = data_out_size * comparisons_per_window
        return total_ops


class ReduceMeanLayer(ONNXLayer):

    def __init__(self, maps: list[NodeMapper]):
        super().__init__(maps)


class ReduceSumLayer(ONNXLayer):

    def __init__(self, maps: list[NodeMapper]):
        super().__init__(maps)

    def compute_shapes(self, input_shapes: Shape, output_shapes: Shape, op_repr, channels_first) -> tuple[Shape, Shape]:
        output_shapes = copy.deepcopy(input_shapes)
        axis = op_repr['axes'][0]

        if op_repr['keepdims']:
            output_shapes[0][axis] = 1
        else:
            output_shapes[0] = output_shapes[0][:axis] + output_shapes[0][axis + 1:]
        return (input_shapes, output_shapes)


class ReduceLogSumExpLayer(ONNXLayer):

    def __init__(self, maps: list[NodeMapper]):
        super().__init__(maps)

    def compute_shapes(self, input_shapes: Shape, output_shapes: Shape, op_repr, channels_first) -> tuple[Shape, Shape]:
        # parseNode already normalized the axes (non-negative, sorted) and rejected non-consecutive ones.
        axes = [int(axis) for axis in op_repr['axes']]
        reduction = ReduceLogSumExpParser._reduction_shape_and_sizes(list(input_shapes[0]), axes, op_repr['keepdims'])
        if reduction is None:
            raise RuntimeError(f"ReduceLogSumExp: unsupported non-consecutive axes {axes} for input shape "
                               f"{list(input_shapes[0])}")

        return (input_shapes, [reduction[0]])


class ReluLayer(SingleOperationPerElementLayer):
    pass


class LayerNormLayer(ONNXLayer):

    def __init__(self, maps: list[NodeMapper]):
        super().__init__(maps)

    def compute_ops(self):
        comp_average = self.mapper.parser.op_repr['size']
        comp_normalize = self.mapper.parser.op_repr['size']
        comp_sqr = self.mapper.parser.op_repr['size']
        comp_sum = self.mapper.parser.op_repr['size']
        comp_sqrt = self.mapper.parser.op_repr['size']
        comp_div = self.mapper.parser.op_repr['size']
        return comp_average + comp_normalize + comp_sqr + comp_sum + comp_sqrt + comp_div


class LayerNormGradLayer(ONNXLayer):

    def __init__(self, maps: list[NodeMapper]):
        super().__init__(maps)


class TransposeLayer(ONNXLayer):

    def __init__(self, maps: list[NodeMapper]):
        super().__init__(maps)


class SoftmaxCrossEntropyLossLayer(ONNXLayer):

    def __init__(self, maps: list[NodeMapper]):
        super().__init__(maps)


class SoftmaxCrossEntropyLossGradLayer(ONNXLayer):

    def __init__(self, maps: list[NodeMapper]):
        super().__init__(maps)


class SGDLayer(ONNXLayer):

    def __init__(self, maps: list[NodeMapper]):
        super().__init__(maps)


class LinearAttentionLayer(ONNXLayer):

    def __init__(self, maps: list[NodeMapper]):
        super().__init__(maps)

    def compute_shapes(self, input_shapes: Shape, output_shapes: Shape, op_repr, channels_first) -> tuple[Shape, Shape]:
        input_shapes[4] = input_shapes[3][0]
        input_shapes[6] = input_shapes[5][0]
        input_shapes[8] = input_shapes[7][0]
        input_shapes[10] = input_shapes[9][0]

        return (input_shapes, output_shapes)

    def compute_ops(self):
        return 0


class CLCALayer(ONNXLayer):

    def __init__(self, maps: list[NodeMapper]):
        super().__init__(maps)

    def compute_shapes(self, input_shapes: Shape, output_shapes: Shape, op_repr, channels_first) -> tuple[Shape, Shape]:
        input_shapes[3] = input_shapes[2][0]
        input_shapes[5] = input_shapes[4][0]
        input_shapes[7] = input_shapes[6][0]
        # WQ Requant
        input_shapes[8] = [op_repr['dim_head'] * op_repr['heads'], 1]
        input_shapes[9] = [op_repr['dim_head'] * op_repr['heads'], 1]
        input_shapes[10] = [op_repr['dim_head'] * op_repr['heads'], 1]
        # WK Requant
        input_shapes[11] = [1, 1]
        input_shapes[12] = [1, 1]
        input_shapes[13] = [1, 1]
        # WV Requant
        input_shapes[14] = [op_repr['dim_head'] * op_repr['heads'], 1]
        input_shapes[15] = [op_repr['dim_head'] * op_repr['heads'], 1]
        input_shapes[16] = [op_repr['dim_head'] * op_repr['heads'], 1]
        # Kdiv Requanat
        input_shapes[17] = [1, 1]
        input_shapes[18] = [1, 1]
        input_shapes[19] = [1, 1]
        # Preattn Requant
        input_shapes[20] = [1, 1]
        input_shapes[21] = [1, 1]
        input_shapes[22] = [1, 1]
        # Postattn Requant
        input_shapes[23] = [1, 1]
        input_shapes[24] = [1, 1]
        input_shapes[25] = [1, 1]
        # WO Requant
        input_shapes[26] = [op_repr['out_dim'], 1]
        input_shapes[27] = [op_repr['out_dim'], 1]
        input_shapes[28] = [op_repr['out_dim'], 1]
        return (input_shapes, output_shapes)

    def compute_ops(self):

        q_len = self.mapper.parser.op_repr['q_shape'][-1]
        k_len = self.mapper.parser.op_repr['kv_shape'][-1]
        in_dim = self.mapper.parser.op_repr['q_shape'][-2]
        heads = self.mapper.parser.op_repr['heads']
        dim_head = self.mapper.parser.op_repr['dim_head']
        out_dim = self.mapper.parser.op_repr['out_dim']

        # q -> Q
        q_ops = q_len * 1 * in_dim * heads * dim_head * 2
        # v -> V
        v_ops = k_len * 1 * in_dim * heads * dim_head * 2
        # V -> K
        k_ops = k_len * heads * dim_head * 2
        # KOps = 0

        e_ops = heads * k_len * heads * dim_head

        mmktv = heads * dim_head * k_len * dim_head * 2
        mmqa = heads * q_len * dim_head * dim_head * 2
        mmqe = heads * q_len * dim_head * 1 * 2

        # Divs, Adds(eps), muls(delta, eps)
        div_ops = heads * q_len * dim_head + heads * q_len + 2 * heads * q_len * dim_head

        o_ops = (heads * dim_head) * q_len * out_dim * 1 * 2

        return q_ops + v_ops + k_ops + e_ops + mmktv + mmqa + mmqe + div_ops + o_ops


class MHSALayer(ONNXLayer):

    def __init__(self, maps: list[NodeMapper]):
        super().__init__(maps)

    def compute_shapes(self, input_shapes: Shape, output_shapes: Shape, op_repr, channels_first) -> tuple[Shape, Shape]:
        output_shapes = [[input_shapes[0][0], op_repr['heads']] + input_shapes[0][1:]]

        return (input_shapes, output_shapes)

    def compute_ops(self):
        seq_len = self.mapper.parser.op_repr['S']
        dim = self.mapper.parser.op_repr['dim']
        dim_head = self.mapper.parser.op_repr['dim_head']
        heads = self.mapper.parser.op_repr['heads']
        q_ops = seq_len * dim * dim_head * heads * 2
        # WQ * Q (H )
        k_ops = seq_len * dim * dim_head * heads * 2
        # WK * K
        v_ops = seq_len * dim * dim_head * heads * 2
        # WV * V
        qk_ops = seq_len * seq_len * dim_head * heads * 2
        # Q * KT
        av_ops = seq_len * seq_len * dim_head * heads * 2
        # N H S S * N H S D -> N H S D
        out_ops = seq_len * dim_head * heads * dim * 2
        # WO * O
        tot_ops = q_ops + k_ops + v_ops + qk_ops + av_ops + out_ops
        return tot_ops


class DebugPrintLayer(ONNXLayer):

    def __init__(self, maps: list[NodeMapper]):
        super().__init__(maps)


class QuantLayer(ONNXLayer):

    def __init__(self, maps: list[NodeMapper]):
        super().__init__(maps)


class DequantLayer(ONNXLayer):

    def __init__(self, maps: list[NodeMapper]):
        super().__init__(maps)


class BatchNormalizationLayer(ONNXLayer):

    def __init__(self, maps: list[NodeMapper]):
        super().__init__(maps)

    def compute_ops(self):
        # 5 operations per element: sub, mul, add, sqrt, div
        b = self.mapper.parser.op_repr['batch_size']
        c = self.mapper.parser.op_repr['channel_size']
        w = self.mapper.parser.op_repr['window_size']
        return b * c * w * 5


class ConvTransposeLayer(ONNXLayer):

    def compute_shapes(self, input_shapes: Shape, output_shapes: Shape, op_repr, channels_first) -> tuple[Shape, Shape]:
        """
        Infers output shapes for ConvTranspose using only static info.
        - input_shapes[0]: input tensor shape (e.g., [N, C_in, W] for 1D, [N, C_in, H, W] for 2D)
        - input_shapes[1]: weight tensor shape (e.g., [C_in, C_out // group, kW] for 1D)
        - output_shapes[0]: output tensor shape (to be updated)
        """
        assert channels_first, "ConvTransposeLayer only supports channels_first (NCHW) layout: " \
            "there is no NHWC lowering pass for ConvTranspose, and ConvTransposeParser/computeOps assume NCHW indexing."

        in_shapes = list(input_shapes)
        out_shapes = list(output_shapes)
        group = op_repr.get('group', 1)
        weight_shape = input_shapes[1]

        if out_shapes and len(out_shapes[0]) >= 2:
            # For 1D: weight_shape = [C_in, C_out // group, kW]
            # For 2D: weight_shape = [C_in, C_out // group, kH, kW]
            ch_out = weight_shape[1] * group
            out_shapes[0][1] = ch_out

        return in_shapes, out_shapes

    def compute_ops(self):
        rep = self.mapper.parser.op_repr

        group = rep.get('group', 1)
        kernel_shape = np.prod(rep['kernel_shape'])  # es. [3, 3] -> 9
        channels = rep['channels']
        feature_maps = rep['feature_maps']

        ops_per_px = int(kernel_shape * feature_maps * channels // group) * 2
        num_px = np.prod(rep['output_shape'])

        return num_px * ops_per_px


class RMSNormLayer(ONNXLayer):
    """Layer support for the ONNX RMSNormalization operator.

    Supported opset: 23

    It is computed as follows:
        - XSquared = Mul(X, X)
        - XSquaredMean = ReduceMean<axes=normalized_axes>(XSquared)
        - MeanSquareEpsilon = Add(XSquaredMean, epsilon)
        - RMS = Sqrt(MeanSquareEpsilon)
        - Normalized = Div(X, RMS)
        - Y = Mul(Normalized, Scale)

    For more details, this is the official ONNX documentation:
    https://onnx.ai/onnx/operators/onnx__RMSNormalization.html#rmsnormalization-23
    """

    def __init__(self, maps: list[NodeMapper]):
        super().__init__(maps)

    def compute_ops(self):
        input_size = self.mapper.parser.op_repr['inputSize']
        normalized_axes_size = self.mapper.parser.op_repr['NormalizedAxesSize']
        scale = self.mapper.parser.op_repr['scale']

        # a. XSquared = Mul(X, X) => inputSize ops
        # b. XSquaredMean = ReduceMean<axes=normalized_axes>(XSquared)
        #    => inputSize ops (additions) + (inputSize - NormalizedAxesSize) ops (divisions)
        # c. MeanSquareEpsilon = Add(XSquaredMean, epsilon) => (inputSize - NormalizedAxesSize) ops
        # d. RMS = Sqrt(MeanSquareEpsilon) => (inputSize - NormalizedAxesSize) ops
        # e. Normalized = Div(X, RMS) => inputSize ops
        # f. Y = Mul(Normalized, Scale) => 0 if all(Scale == 1.0), else inputSize ops
        scale_ops = 0 if (scale == 1.0).all() else input_size
        ops = 6 * input_size - 3 * normalized_axes_size + scale_ops
        return ops


class CeilLayer(SingleOperationPerElementLayer):
    pass


class FloorLayer(SingleOperationPerElementLayer):
    pass


class ClipLayer(ONNXLayer):

    def compute_ops(self):
        # compare vs min and max
        return self.mapper.parser.op_repr['size'] * 2


class ExpLayer(SingleOperationPerElementLayer):
    pass


class TanhLayer(SingleOperationPerElementLayer):
    pass


class SigmoidLayer(ONNXLayer):

    def compute_ops(self):
        # sigmoid(x) = 1 / (1 + exp(-x)): neg, exp, add, div
        return self.mapper.parser.op_repr['size'] * 4


class SwishLayer(ONNXLayer):

    def compute_ops(self):
        # x * sigmoid(x): 4 ops for sigmoid + 1 mul
        return self.mapper.parser.op_repr['size'] * 5


class HardSigmoidLayer(ONNXLayer):

    def compute_ops(self):
        # max(0, min(1, alpha*x + beta)): mul, add, clip(min), clip(max)
        return self.mapper.parser.op_repr['size'] * 4


class HardSwishLayer(ONNXLayer):

    def compute_ops(self):
        # x * HardSigmoid(x): 4 ops for hard sigmoid + 1 mul
        return self.mapper.parser.op_repr['size'] * 5


class EluLayer(ONNXLayer):

    def compute_ops(self):
        # input > 0 -> y = x (just an assignment)
        # input <=0 -> y = alpha * (expf(x) - 1): exp, add, mul
        # consider the worst case, which is 3 ops
        return self.mapper.parser.op_repr['size'] * 3


class SeluLayer(ONNXLayer):

    def compute_ops(self):
        # input > 0 -> y = gamma * x: mul
        # input <=0 -> y = gamma * alpha * (expf(x) - 1): exp, add, 2 mul
        # consider the worst case, which is 4 ops
        return self.mapper.parser.op_repr['size'] * 4


class LeakyReluLayer(SingleOperationPerElementLayer):
    pass


class InstanceNormLayer(ONNXLayer):

    def compute_ops(self):
        # per element: mean-sum(1) + variance(sub+sq+add=3) + normalize(sub+div=2) + affine(mul+add=2) = 8
        # per (batch, channel): mean(div=1) + variance(sqrt+div=2) = 3
        op_rep = self.mapper.parser.op_repr
        b, c, s = int(op_rep['batch_size']), int(op_rep['num_channels']), int(op_rep['spatial'])
        return b * c * (s * 8 + 3)


class GroupNormLayer(ONNXLayer):

    def compute_ops(self):
        # same structure as InstanceNorm: 8 ops/element + 3 ops per (batch, channel)
        op_rep = self.mapper.parser.op_repr
        b, c, s = int(op_rep['batch_size']), int(op_rep['num_channels']), int(op_rep['spatial'])
        return b * c * (s * 8 + 3)


class AveragePoolLayer(ONNXLayer):

    def compute_ops(self):
        op_rep = self.mapper.parser.op_repr
        kernel_elements = int(np.prod(op_rep['kernel_shape']))
        # (kernel_elements - 1) additions + 1 division per output element
        return op_rep['data_out_size'] * kernel_elements


class GlobalAveragePoolLayer(ONNXLayer):

    def compute_ops(self):
        op_rep = self.mapper.parser.op_repr
        # (spatial_size - 1) additions + 1 division per output channel
        return int(op_rep['batch_size'] * op_rep['num_channels'] * op_rep['spatial_size'])


class GlobalMaxPoolLayer(ONNXLayer):

    def compute_ops(self):
        op_rep = self.mapper.parser.op_repr
        # (spatial_size - 1) comparisons per output channel
        return int(op_rep['batch_size'] * op_rep['num_channels'] * (op_rep['spatial_size'] - 1))


class Col2ImLayer(ONNXLayer):

    def compute_ops(self):
        # Col2Im iterates over every element of the input tensor and adds it
        # into the corresponding output position. The total number of
        # accumulations is exactly the number of input elements which is
        # N x C x block_volume x L
        rep = self.mapper.parser.op_repr
        block_volume = int(np.prod(rep['block_shape']))
        l = int(np.prod(rep['col_dims']))
        return rep['batch_size'] * rep['channels'] * block_volume * l


class ScatterLayer(ONNXLayer):

    def compute_ops(self):
        op_rep = self.mapper.parser.op_repr
        if op_rep.get('reduction', 'none') == 'none':
            # no arithmetic operations
            return 0
        else:
            # 1 op per index element
            return int(np.prod(op_rep['indices_shape']))


class ResizeLayer(ONNXLayer):

    def compute_ops(self):
        rep = self.mapper.parser.op_repr
        size = rep['batch_size'] * rep['channels'] * int(np.prod(rep['output_shape']))
        spatial_dims: int = rep['spatial_dims']
        ops = 0  # default: Nearest-neighbour is a pure copy — no arithmetic operations.
        if rep['mode'] == 'linear':  # 2^spatial_dims multiply-accumulates per output element.
            ops = size * (1 << spatial_dims)
        elif rep['mode'] == 'cubic':  # 4^spatial_dims multiply-accumulates per output element.
            ops = size * (4**spatial_dims)
        return ops
