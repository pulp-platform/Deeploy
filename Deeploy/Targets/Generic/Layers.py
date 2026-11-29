# SPDX-FileCopyrightText: 2021 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

import copy
from itertools import zip_longest
from typing import List, Tuple

import numpy as np

from Deeploy.DeeployTypes import ConstantBuffer, NetworkContext, NodeMapper, ONNXLayer, OperatorRepresentation, Shape
from Deeploy.Targets.Generic.Parsers import ReduceLogSumExpParser, resolveChannelsFirst


class SingleOperationPerElementLayer(ONNXLayer):

    def computeOps(self):
        return self.mapper.parser.operatorRepresentation['size']


class ConcatLayer(ONNXLayer):

    def __init__(self, maps: List[NodeMapper]):
        super().__init__(maps)


class SplitLayer(ONNXLayer):
    pass


class iRMSNormLayer(ONNXLayer):

    def __init__(self, maps: List[NodeMapper]):
        super().__init__(maps)


class SliceLayer(ONNXLayer):

    def __init__(self, maps: List[NodeMapper]):
        super().__init__(maps)


class ReshapeLayer(ONNXLayer):

    def __init__(self, maps: List[NodeMapper]):
        super().__init__(maps)


class GatherLayer(ONNXLayer):

    def __init__(self, maps: List[NodeMapper]):
        super().__init__(maps)


class GELULayer(ONNXLayer):

    def __init__(self, maps: List[NodeMapper]):
        super().__init__(maps)

    def computeOps(self):
        size = self.mapper.parser.operatorRepresentation['size']
        # RW: Sigmoid approximation
        mul1 = size  # Multiply by 1.702
        neg = size  # Negate the result
        exp = size  # Compute exponential
        add = size  # Add 1
        div = size  # Division for sigmoid
        mul2 = size  # Final multiplication by x

        return mul1 + neg + exp + add + div + mul2


class GELUGradLayer(ONNXLayer):

    def __init__(self, maps: List[NodeMapper]):
        super().__init__(maps)

    def computeOps(self):
        size = self.mapper.parser.operatorRepresentation['size']
        ops_per_element = 9
        gelu_grad_ops = size * ops_per_element
        return gelu_grad_ops


class iHardswishLayer(ONNXLayer):

    def __init__(self, maps: List[NodeMapper]):
        super().__init__(maps)


class iNoNormLayer(ONNXLayer):

    def __init__(self, maps: List[NodeMapper]):
        super().__init__(maps)

    def computeOps(self):
        return self.mapper.parser.operatorRepresentation['size'] * 4  # 2 mul, 1 add, 1 right shift

    def computeShapes(self, inputShapes: Shape, outputShapes: Shape, operatorRepresentation: OperatorRepresentation,
                      channels_first: bool) -> Tuple[Shape]:

        # JUNGVI: Broadcast the weights and bias to have as many dimensions as the inputs
        inputShapes[1] = [1] * (len(inputShapes[0]) - len(inputShapes[1])) + list(inputShapes[1])
        inputShapes[2] = inputShapes[1]
        return (inputShapes, outputShapes)


class RQSiGELULayer(GELULayer):

    def __init__(self, maps: List[NodeMapper]):
        super().__init__(maps)


class RQSiHardswishLayer(iHardswishLayer):

    def __init__(self, maps: List[NodeMapper]):
        super().__init__(maps)


class SoftmaxLayer(ONNXLayer):

    def __init__(self, maps: List[NodeMapper]):
        super().__init__(maps)

    def computeOps(self):

        size = self.mapper.parser.operatorRepresentation['size']
        last_dim_length = self.mapper.parser.operatorRepresentation['lastDimLength']
        batch_size = size // last_dim_length

        max_ops = last_dim_length - 1
        exp_ops = last_dim_length * 2
        sum_ops = last_dim_length - 1
        div_ops = last_dim_length
        ops_per_batch = max_ops + exp_ops + sum_ops + div_ops
        total_ops = ops_per_batch * batch_size

        return total_ops


class SoftmaxGradLayer(ONNXLayer):

    def __init__(self, maps: List[NodeMapper]):
        super().__init__(maps)

    def computeOps(self):
        input_size = self.mapper.parser.operatorRepresentation['size']

        # SoftmaxGrad operation: dy * (y - (y * sum(dy * y)))
        mul_ops = input_size
        sum_ops = input_size
        broadcast_mul_ops = input_size
        sub_ops = input_size
        final_mul_ops = input_size

        return mul_ops + sum_ops + broadcast_mul_ops + sub_ops + final_mul_ops


class ITAMaxLayer(ONNXLayer):

    def __init__(self, maps: List[NodeMapper]):
        super().__init__(maps)


class RequantShiftLayer(ONNXLayer):

    def __init__(self, maps: List[NodeMapper]):
        super().__init__(maps)

    def computeShapes(self, inputShapes: List[Shape], outputShapes: Shape, operatorRepresentation,
                      channels_first) -> Tuple[Shape, Shape]:

        # Resolve the layout once, from the parameter shapes before broadcasting. RequantShiftParser.parseNodeCtxt and
        # the templates read it back from operatorRepresentation.
        parameterSize = int(max(np.prod(inputShapes[idx]) for idx in (1, 2)))
        channels_first = resolveChannelsFirst(self.node, inputShapes[0], parameterSize if parameterSize > 1 else None,
                                              channels_first)
        operatorRepresentation['channels_first'] = channels_first

        if channels_first:
            channel_dim = inputShapes[0][1]
            inputShapes[2] = [inputShapes[0][0], channel_dim] + list(inputShapes[2][1:])
            inputShapes[1] = [inputShapes[0][0], channel_dim] + list(inputShapes[1][1:])
        else:
            channel_dim = inputShapes[0][-1]
            for idx in (1, 2):
                if np.prod(inputShapes[idx]) == 1:
                    inputShapes[idx] = [inputShapes[0][0], channel_dim]
                else:
                    inputShapes[idx] = [inputShapes[0][0]] + list(inputShapes[idx])

        return (inputShapes, outputShapes)

    def computeOps(self):
        return self.mapper.parser.operatorRepresentation['size'] * 3  # One add, one mul, one div


class AddLayer(SingleOperationPerElementLayer):

    def computeShapes(self, inputShapes: Shape, outputShapes: Shape, operatorRepresentation,
                      channels_first) -> Tuple[Shape, Shape]:

        if len(inputShapes[0]) > len(inputShapes[1]):
            inputShapes[1] = inputShapes[0]
        else:
            inputShapes[0] = inputShapes[1]

        outputShapes = [inputShapes[0]]
        return (inputShapes, outputShapes)


SubLayer = AddLayer


class MatMulLayer(ONNXLayer):

    def __init__(self, maps: List[NodeMapper]):
        super().__init__(maps)

    def computeOps(self):
        return 2 * self.mapper.parser.operatorRepresentation['M'] * self.mapper.parser.operatorRepresentation[
            'N'] * self.mapper.parser.operatorRepresentation['O'] * self.mapper.parser.operatorRepresentation['batch']

    def computeShapes(self, inputShapes: Tuple[Shape, Shape], outputShapes: Shape, operatorRepresentation,
                      channels_first) -> Tuple[Tuple[Shape, Shape], Shape]:

        A_shape, B_shape = inputShapes
        if len(A_shape) < 2:
            A_shape = [1] * (2 - len(A_shape)) + A_shape

        if len(B_shape) < 2:
            B_shape = B_shape + [1] * (2 - len(B_shape))

        if A_shape[-1] != B_shape[-2]:
            raise ValueError(f"MatMul requires A.shape[-1] == B.shape[-2], but got {A_shape} and {B_shape}")

        if len(A_shape) > len(B_shape):
            B_shape = [1] * (len(A_shape) - len(B_shape)) + list(B_shape)

        elif len(A_shape) < len(B_shape):
            A_shape = [1] * (len(B_shape) - len(A_shape)) + list(A_shape)

        return [A_shape, B_shape], outputShapes


class RQMatMulLayer(MatMulLayer):

    def __init__(self, maps: List[NodeMapper]):
        super().__init__(maps)

    def computeShapes(self, inputShapes: List[Shape], outputShapes: Shape, operatorRepresentation,
                      channels_first) -> Tuple[Shape, Shape]:

        channel_dim = inputShapes[0][1]
        inputShapes[3] = [inputShapes[0][0]] + list(inputShapes[3][1:])
        inputShapes[2] = [inputShapes[0][0]] + list(inputShapes[2][1:])

        return (inputShapes, outputShapes)

    def computeOps(self):
        matmul = super().computeOps()
        rqs = self.mapper.parser.operatorRepresentation['size'] * 3
        return matmul + rqs


class PowLayer(ONNXLayer):

    def __init__(self, maps: List[NodeMapper]):
        super().__init__(maps)


class SqrtLayer(ONNXLayer):

    def __init__(self, maps: List[NodeMapper]):
        super().__init__(maps)


class DivLayer(ONNXLayer):

    def __init__(self, maps: List[NodeMapper]):
        super().__init__(maps)


class RQIntegerDivLayer(DivLayer):

    def __init__(self, maps: List[NodeMapper]):
        super().__init__(maps)


class GEMMLayer(ONNXLayer):

    def __init__(self, maps: List[NodeMapper]):
        super().__init__(maps)

    def computeShapes(self, inputShapes: Shape, outputShapes: Shape, operatorRepresentation,
                      channels_first) -> Tuple[Shape, Shape]:
        if operatorRepresentation['transA']:
            M = inputShapes[0][-1]
        else:
            M = inputShapes[0][-2]

        if operatorRepresentation['transB']:
            N = inputShapes[1][-2]
        else:
            N = inputShapes[1][-1]

        if len(inputShapes) == 3:
            inputShapes[2] = [M, N]

        return (inputShapes, outputShapes)

    def computeOps(self):
        matmul = 2 * self.mapper.parser.operatorRepresentation['M'] * self.mapper.parser.operatorRepresentation[
            'N'] * self.mapper.parser.operatorRepresentation['O'] * self.mapper.parser.operatorRepresentation['batch']
        gemm = matmul + 3 * self.mapper.parser.operatorRepresentation['M'] * self.mapper.parser.operatorRepresentation[
            'O'] * self.mapper.parser.operatorRepresentation['batch']

        return gemm


class RQGEMMLayer(GEMMLayer):

    def __init__(self, maps: List[NodeMapper]):
        super().__init__(maps)

    def computeShapes(self, inputShapes: List[Shape], outputShapes: Shape, operatorRepresentation,
                      channels_first) -> Tuple[Shape, Shape]:
        if operatorRepresentation['transA']:
            M = inputShapes[0][-1]
        else:
            M = inputShapes[0][-2]

        if operatorRepresentation['transB']:
            N = inputShapes[1][-2]
        else:
            N = inputShapes[1][-1]

        if len(inputShapes) == 5:
            inputShapes[2] = [M, N]
            inputShapes[4] = [inputShapes[0][0]] + list(inputShapes[4][1:])
            inputShapes[3] = [inputShapes[0][0]] + list(inputShapes[3][1:])
        else:
            inputShapes[3] = [inputShapes[0][0]] + list(inputShapes[3][1:])
            inputShapes[2] = [
                inputShapes[0][0],
            ] + list(inputShapes[2][1:])

        return (inputShapes, outputShapes)

    def computeOps(self):
        gemm = super().computeOps()
        rqs = self.mapper.parser.operatorRepresentation['size'] * 3
        return gemm + rqs


class MulLayer(SingleOperationPerElementLayer):
    """Mul with the subset of ONNX broadcasting that the Mul kernels implement.

    The kernels index each operand either element-wise (``X[i]`` for ``i < size``) or as a single scalar (``X[0]``),
    so ``computeShapes`` never gives an operand a shape with more elements than it actually stores:

    - an operand with as many elements as the output is relabeled to the output shape (same data, same layout);
    - a single-element operand is relabeled to ``(1,)``;
    - any other constant operand is relabeled to the output shape, which makes ``ONNXLayer.broadcast`` materialize
      its values with ``np.broadcast_to`` (this costs one element per output element);
    - any other non-constant operand keeps its real shape. Relabeling it would not give it more data, so
      ``MulParser`` rejects the node instead.
    """

    # Per input: whether it is a ConstantBuffer. Set by broadcast(), since computeShapes only receives shapes.
    _constantInputs: Tuple[bool, ...] = ()

    @staticmethod
    def broadcastShape(lhsShape: Shape, rhsShape: Shape) -> Tuple[int, ...]:
        lhsShape = tuple(lhsShape)
        rhsShape = tuple(rhsShape)
        broadcastShape = []

        for lhsDim, rhsDim in zip_longest(reversed(lhsShape), reversed(rhsShape), fillvalue = 1):
            if lhsDim != rhsDim and lhsDim != 1 and rhsDim != 1:
                raise ValueError(f"Cannot broadcast Mul input shapes {lhsShape} and {rhsShape}")
            broadcastShape.append(rhsDim if lhsDim == 1 else lhsDim)

        return tuple(reversed(broadcastShape))

    def computeShapes(self, inputShapes: Shape, outputShapes: Shape, operatorRepresentation,
                      channels_first) -> Tuple[Shape, Shape]:

        outShape = self.broadcastShape(inputShapes[0], inputShapes[1])
        outSize = int(np.prod(outShape))

        for idx in range(2):
            size = int(np.prod(inputShapes[idx]))
            isConstant = idx < len(self._constantInputs) and self._constantInputs[idx]
            if size == outSize or (isConstant and size != 1):
                inputShapes[idx] = outShape
            elif size == 1:
                inputShapes[idx] = (1,)
            else:
                inputShapes[idx] = tuple(inputShapes[idx])

        return (inputShapes, outputShapes)

    def broadcast(self, ctxt: NetworkContext, default_channels_first: bool = True) -> NetworkContext:
        self._constantInputs = tuple(
            isinstance(ctxt.lookup(tensor.name), ConstantBuffer) for tensor in self.node.inputs)
        return super().broadcast(ctxt, default_channels_first)


class ConvLayer(ONNXLayer):

    def __init__(self, maps: List[NodeMapper]):
        super().__init__(maps)

    def computeShapes(self, inputShapes: Shape, outputShapes: Shape, operatorRepresentation,
                      channels_first) -> Tuple[Shape, Shape]:
        if len(inputShapes) == 3:
            inputShapes[2] = (inputShapes[1][0],)
        return (inputShapes, outputShapes)

    def computeOps(self):
        if "group" in self.mapper.parser.operatorRepresentation:
            groups = self.mapper.parser.operatorRepresentation['group']
        else:
            groups = 1
        opsPerPx = int(
            np.prod(self.mapper.parser.operatorRepresentation['kernel_shape']) *
            self.mapper.parser.operatorRepresentation['ch_im_in'] *
            self.mapper.parser.operatorRepresentation['ch_im_out'] / groups) * 2
        if 'dim_im_out_y' in self.mapper.parser.operatorRepresentation:
            numPx = self.mapper.parser.operatorRepresentation[
                'dim_im_out_x'] * self.mapper.parser.operatorRepresentation['dim_im_out_y']
        else:
            numPx = self.mapper.parser.operatorRepresentation['dim_im_out_x']
        return numPx * opsPerPx


class RQSConvLayer(ConvLayer):

    def __init__(self, maps: List[NodeMapper]):
        super().__init__(maps)

    def computeOps(self):
        conv = super().computeOps()

        if 'dim_im_out_y' in self.mapper.parser.operatorRepresentation:
            rqs = self.mapper.parser.operatorRepresentation['dim_im_out_x'] * self.mapper.parser.operatorRepresentation[
                'dim_im_out_y'] * 3
        else:
            rqs = self.mapper.parser.operatorRepresentation['dim_im_out_x'] * 3

        return conv + rqs


class PadLayer(ONNXLayer):

    def __init__(self, maps: List[NodeMapper]):
        super().__init__(maps)


class MaxPoolLayer(ONNXLayer):

    def __init__(self, maps: List[NodeMapper]):
        super().__init__(maps)

    def computeOps(self):
        kernel_shape = self.mapper.parser.operatorRepresentation['kernel_shape']
        elements_per_window = int(np.prod(kernel_shape))
        data_out_size = self.mapper.parser.operatorRepresentation['data_out_size']
        comparisons_per_window = elements_per_window - 1
        total_ops = data_out_size * comparisons_per_window
        return total_ops


class ReduceMeanLayer(ONNXLayer):

    def __init__(self, maps: List[NodeMapper]):
        super().__init__(maps)


class ReduceSumLayer(ONNXLayer):

    def __init__(self, maps: List[NodeMapper]):
        super().__init__(maps)

    def computeShapes(self, inputShapes: Shape, outputShapes: Shape, operatorRepresentation,
                      channels_first) -> Tuple[Shape, Shape]:
        outputShapes = copy.deepcopy(inputShapes)
        axis = operatorRepresentation['axes'][0]

        if operatorRepresentation['keepdims']:
            outputShapes[0][axis] = 1
        else:
            outputShapes[0] = outputShapes[0][:axis] + outputShapes[0][axis + 1:]
        return (inputShapes, outputShapes)


class ReduceLogSumExpLayer(ONNXLayer):

    def __init__(self, maps: List[NodeMapper]):
        super().__init__(maps)

    def computeShapes(self, inputShapes: Shape, outputShapes: Shape, operatorRepresentation,
                      channels_first) -> Tuple[Shape, Shape]:
        # parseNode already normalized the axes (non-negative, sorted) and rejected non-consecutive ones.
        axes = [int(axis) for axis in operatorRepresentation['axes']]
        reduction = ReduceLogSumExpParser._reductionShapeAndSizes(list(inputShapes[0]), axes,
                                                                  operatorRepresentation['keepdims'])
        if reduction is None:
            raise RuntimeError(f"ReduceLogSumExp: unsupported non-consecutive axes {axes} for input shape "
                               f"{list(inputShapes[0])}")

        return (inputShapes, [reduction[0]])


class ReluLayer(SingleOperationPerElementLayer):
    pass


class LayerNormLayer(ONNXLayer):

    def __init__(self, maps: List[NodeMapper]):
        super().__init__(maps)

    def computeOps(self):
        compAverage = self.mapper.parser.operatorRepresentation['size']
        compNormalize = self.mapper.parser.operatorRepresentation['size']
        compSqr = self.mapper.parser.operatorRepresentation['size']
        compSum = self.mapper.parser.operatorRepresentation['size']
        compSqrt = self.mapper.parser.operatorRepresentation['size']
        compDiv = self.mapper.parser.operatorRepresentation['size']
        return compAverage + compNormalize + compSqr + compSum + compSqrt + compDiv


class LayerNormGradLayer(ONNXLayer):

    def __init__(self, maps: List[NodeMapper]):
        super().__init__(maps)


class TransposeLayer(ONNXLayer):

    def __init__(self, maps: List[NodeMapper]):
        super().__init__(maps)


class SoftmaxCrossEntropyLossLayer(ONNXLayer):

    def __init__(self, maps: List[NodeMapper]):
        super().__init__(maps)


class SoftmaxCrossEntropyLossGradLayer(ONNXLayer):

    def __init__(self, maps: List[NodeMapper]):
        super().__init__(maps)


class SGDLayer(ONNXLayer):

    def __init__(self, maps: List[NodeMapper]):
        super().__init__(maps)


class LinearAttentionLayer(ONNXLayer):

    def __init__(self, maps: List[NodeMapper]):
        super().__init__(maps)

    def computeShapes(self, inputShapes: Shape, outputShapes: Shape, operatorRepresentation,
                      channels_first) -> Tuple[Shape, Shape]:
        inputShapes[4] = inputShapes[3][0]
        inputShapes[6] = inputShapes[5][0]
        inputShapes[8] = inputShapes[7][0]
        inputShapes[10] = inputShapes[9][0]

        return (inputShapes, outputShapes)

    def computeOps(self):
        return 0


class CLCALayer(ONNXLayer):

    def __init__(self, maps: List[NodeMapper]):
        super().__init__(maps)

    def computeShapes(self, inputShapes: Shape, outputShapes: Shape, operatorRepresentation,
                      channels_first) -> Tuple[Shape, Shape]:
        inputShapes[3] = inputShapes[2][0]
        inputShapes[5] = inputShapes[4][0]
        inputShapes[7] = inputShapes[6][0]
        # WQ Requant
        inputShapes[8] = [operatorRepresentation['dim_head'] * operatorRepresentation['heads'], 1]
        inputShapes[9] = [operatorRepresentation['dim_head'] * operatorRepresentation['heads'], 1]
        inputShapes[10] = [operatorRepresentation['dim_head'] * operatorRepresentation['heads'], 1]
        # WK Requant
        inputShapes[11] = [1, 1]
        inputShapes[12] = [1, 1]
        inputShapes[13] = [1, 1]
        # WV Requant
        inputShapes[14] = [operatorRepresentation['dim_head'] * operatorRepresentation['heads'], 1]
        inputShapes[15] = [operatorRepresentation['dim_head'] * operatorRepresentation['heads'], 1]
        inputShapes[16] = [operatorRepresentation['dim_head'] * operatorRepresentation['heads'], 1]
        # Kdiv Requanat
        inputShapes[17] = [1, 1]
        inputShapes[18] = [1, 1]
        inputShapes[19] = [1, 1]
        # Preattn Requant
        inputShapes[20] = [1, 1]
        inputShapes[21] = [1, 1]
        inputShapes[22] = [1, 1]
        # Postattn Requant
        inputShapes[23] = [1, 1]
        inputShapes[24] = [1, 1]
        inputShapes[25] = [1, 1]
        # WO Requant
        inputShapes[26] = [operatorRepresentation['out_dim'], 1]
        inputShapes[27] = [operatorRepresentation['out_dim'], 1]
        inputShapes[28] = [operatorRepresentation['out_dim'], 1]
        return (inputShapes, outputShapes)

    def computeOps(self):

        qLen = self.mapper.parser.operatorRepresentation['q_shape'][-1]
        kLen = self.mapper.parser.operatorRepresentation['kv_shape'][-1]
        inDim = self.mapper.parser.operatorRepresentation['q_shape'][-2]
        heads = self.mapper.parser.operatorRepresentation['heads']
        dim_head = self.mapper.parser.operatorRepresentation['dim_head']
        out_dim = self.mapper.parser.operatorRepresentation['out_dim']

        # q -> Q
        QOps = qLen * 1 * inDim * heads * dim_head * 2
        # v -> V
        VOps = kLen * 1 * inDim * heads * dim_head * 2
        # V -> K
        KOps = kLen * heads * dim_head * 2
        # KOps = 0

        EOps = heads * kLen * heads * dim_head

        MMKTV = heads * dim_head * kLen * dim_head * 2
        MMQA = heads * qLen * dim_head * dim_head * 2
        MMQE = heads * qLen * dim_head * 1 * 2

        # Divs, Adds(eps), muls(delta, eps)
        DivOps = heads * qLen * dim_head + heads * qLen + 2 * heads * qLen * dim_head

        OOps = (heads * dim_head) * qLen * out_dim * 1 * 2

        return QOps + VOps + KOps + EOps + MMKTV + MMQA + MMQE + DivOps + OOps


class MHSALayer(ONNXLayer):

    def __init__(self, maps: List[NodeMapper]):
        super().__init__(maps)

    def computeShapes(self, inputShapes: Shape, outputShapes: Shape, operatorRepresentation,
                      channels_first) -> Tuple[Shape, Shape]:
        outputShapes = [[inputShapes[0][0], operatorRepresentation['heads']] + inputShapes[0][1:]]

        return (inputShapes, outputShapes)

    def computeOps(self):
        seqLen = self.mapper.parser.operatorRepresentation['S']
        dim = self.mapper.parser.operatorRepresentation['dim']
        dim_head = self.mapper.parser.operatorRepresentation['dim_head']
        heads = self.mapper.parser.operatorRepresentation['heads']
        QOps = seqLen * dim * dim_head * heads * 2
        # WQ * Q (H )
        KOps = seqLen * dim * dim_head * heads * 2
        # WK * K
        VOps = seqLen * dim * dim_head * heads * 2
        # WV * V
        QKOps = seqLen * seqLen * dim_head * heads * 2
        # Q * KT
        AVOps = seqLen * seqLen * dim_head * heads * 2
        # N H S S * N H S D -> N H S D
        OutOps = seqLen * dim_head * heads * dim * 2
        # WO * O
        totOps = QOps + KOps + VOps + QKOps + AVOps + OutOps
        return totOps


class DebugPrintLayer(ONNXLayer):

    def __init__(self, maps: List[NodeMapper]):
        super().__init__(maps)


class QuantLayer(ONNXLayer):

    def __init__(self, maps: List[NodeMapper]):
        super().__init__(maps)


class DequantLayer(ONNXLayer):

    def __init__(self, maps: List[NodeMapper]):
        super().__init__(maps)


class BatchNormalizationLayer(ONNXLayer):

    def __init__(self, maps: List[NodeMapper]):
        super().__init__(maps)

    def computeOps(self):
        # 5 operations per element: sub, mul, add, sqrt, div
        B = self.mapper.parser.operatorRepresentation['batch_size']
        C = self.mapper.parser.operatorRepresentation['channel_size']
        W = self.mapper.parser.operatorRepresentation['window_size']
        return B * C * W * 5


class ConvTransposeLayer(ONNXLayer):

    def computeShapes(self, inputShapes: Shape, outputShapes: Shape, operatorRepresentation,
                      channels_first) -> Tuple[Shape, Shape]:
        """
        Infers output shapes for ConvTranspose using only static info.
        - inputShapes[0]: input tensor shape (e.g., [N, C_in, W] for 1D, [N, C_in, H, W] for 2D)
        - inputShapes[1]: weight tensor shape (e.g., [C_in, C_out // group, kW] for 1D)
        - outputShapes[0]: output tensor shape (to be updated)
        """
        assert channels_first, "ConvTransposeLayer only supports channels_first (NCHW) layout: " \
            "there is no NHWC lowering pass for ConvTranspose, and ConvTransposeParser/computeOps assume NCHW indexing."

        input_shapes = list(inputShapes)
        output_shapes = list(outputShapes)
        group = operatorRepresentation.get('group', 1)
        weight_shape = inputShapes[1]

        if output_shapes and len(output_shapes[0]) >= 2:
            # For 1D: weight_shape = [C_in, C_out // group, kW]
            # For 2D: weight_shape = [C_in, C_out // group, kH, kW]
            ch_out = weight_shape[1] * group
            output_shapes[0][1] = ch_out

        return input_shapes, output_shapes

    def computeOps(self):
        rep = self.mapper.parser.operatorRepresentation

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

    def __init__(self, maps: List[NodeMapper]):
        super().__init__(maps)

    def computeOps(self):
        inputSize = self.mapper.parser.operatorRepresentation['inputSize']
        NormalizedAxesSize = self.mapper.parser.operatorRepresentation['NormalizedAxesSize']
        scale = self.mapper.parser.operatorRepresentation['scale']

        # a. XSquared = Mul(X, X) => inputSize ops
        # b. XSquaredMean = ReduceMean<axes=normalized_axes>(XSquared)
        #    => inputSize ops (additions) + (inputSize - NormalizedAxesSize) ops (divisions)
        # c. MeanSquareEpsilon = Add(XSquaredMean, epsilon) => (inputSize - NormalizedAxesSize) ops
        # d. RMS = Sqrt(MeanSquareEpsilon) => (inputSize - NormalizedAxesSize) ops
        # e. Normalized = Div(X, RMS) => inputSize ops
        # f. Y = Mul(Normalized, Scale) => 0 if all(Scale == 1.0), else inputSize ops
        scale_ops = 0 if (scale == 1.0).all() else inputSize
        ops = 6 * inputSize - 3 * NormalizedAxesSize + scale_ops
        return ops


class CeilLayer(SingleOperationPerElementLayer):
    pass


class FloorLayer(SingleOperationPerElementLayer):
    pass


class ClipLayer(ONNXLayer):

    def computeOps(self):
        # compare vs min and max
        return self.mapper.parser.operatorRepresentation['size'] * 2


class ExpLayer(SingleOperationPerElementLayer):
    pass


class TanhLayer(SingleOperationPerElementLayer):
    pass


class SigmoidLayer(ONNXLayer):

    def computeOps(self):
        # sigmoid(x) = 1 / (1 + exp(-x)): neg, exp, add, div
        return self.mapper.parser.operatorRepresentation['size'] * 4


class SwishLayer(ONNXLayer):

    def computeOps(self):
        # x * sigmoid(x): 4 ops for sigmoid + 1 mul
        return self.mapper.parser.operatorRepresentation['size'] * 5


class HardSigmoidLayer(ONNXLayer):

    def computeOps(self):
        # max(0, min(1, alpha*x + beta)): mul, add, clip(min), clip(max)
        return self.mapper.parser.operatorRepresentation['size'] * 4


class HardSwishLayer(ONNXLayer):

    def computeOps(self):
        # x * HardSigmoid(x): 4 ops for hard sigmoid + 1 mul
        return self.mapper.parser.operatorRepresentation['size'] * 5


class EluLayer(ONNXLayer):

    def computeOps(self):
        # input > 0 -> y = x (just an assignment)
        # input <=0 -> y = alpha * (expf(x) - 1): exp, add, mul
        # consider the worst case, which is 3 ops
        return self.mapper.parser.operatorRepresentation['size'] * 3


class SeluLayer(ONNXLayer):

    def computeOps(self):
        # input > 0 -> y = gamma * x: mul
        # input <=0 -> y = gamma * alpha * (expf(x) - 1): exp, add, 2 mul
        # consider the worst case, which is 4 ops
        return self.mapper.parser.operatorRepresentation['size'] * 4


class LeakyReluLayer(SingleOperationPerElementLayer):
    pass


class InstanceNormLayer(ONNXLayer):

    def computeOps(self):
        # per element: mean-sum(1) + variance(sub+sq+add=3) + normalize(sub+div=2) + affine(mul+add=2) = 8
        # per (batch, channel): mean(div=1) + variance(sqrt+div=2) = 3
        opRep = self.mapper.parser.operatorRepresentation
        B, C, S = int(opRep['batch_size']), int(opRep['num_channels']), int(opRep['spatial'])
        return B * C * (S * 8 + 3)


class GroupNormLayer(ONNXLayer):

    def computeOps(self):
        # same structure as InstanceNorm: 8 ops/element + 3 ops per (batch, channel)
        opRep = self.mapper.parser.operatorRepresentation
        B, C, S = int(opRep['batch_size']), int(opRep['num_channels']), int(opRep['spatial'])
        return B * C * (S * 8 + 3)


class AveragePoolLayer(ONNXLayer):

    def computeOps(self):
        opRep = self.mapper.parser.operatorRepresentation
        kernel_elements = int(np.prod(opRep['kernel_shape']))
        # (kernel_elements - 1) additions + 1 division per output element
        return opRep['data_out_size'] * kernel_elements


class GlobalAveragePoolLayer(ONNXLayer):

    def computeOps(self):
        opRep = self.mapper.parser.operatorRepresentation
        # (spatial_size - 1) additions + 1 division per output channel
        return int(opRep['batch_size'] * opRep['num_channels'] * opRep['spatial_size'])


class GlobalMaxPoolLayer(ONNXLayer):

    def computeOps(self):
        opRep = self.mapper.parser.operatorRepresentation
        # (spatial_size - 1) comparisons per output channel
        return int(opRep['batch_size'] * opRep['num_channels'] * (opRep['spatial_size'] - 1))


class Col2ImLayer(ONNXLayer):

    def computeOps(self):
        # Col2Im iterates over every element of the input tensor and adds it
        # into the corresponding output position. The total number of
        # accumulations is exactly the number of input elements which is
        # N x C x block_volume x L
        rep = self.mapper.parser.operatorRepresentation
        block_volume = int(np.prod(rep['block_shape']))
        L = int(np.prod(rep['col_dims']))
        return rep['batch_size'] * rep['channels'] * block_volume * L


class ScatterLayer(ONNXLayer):

    def computeOps(self):
        opRep = self.mapper.parser.operatorRepresentation
        if opRep.get('reduction', 'none') == 'none':
            # no arithmetic operations
            return 0
        else:
            # 1 op per index element
            return int(np.prod(opRep['indices_shape']))


class ResizeLayer(ONNXLayer):

    def computeOps(self):
        rep = self.mapper.parser.operatorRepresentation
        size = rep['batch_size'] * rep['channels'] * int(np.prod(rep['output_shape']))
        spatial_dims: int = rep['spatial_dims']
        ops = 0  # default: Nearest-neighbour is a pure copy — no arithmetic operations.
        if rep['mode'] == 'linear':  # 2^spatial_dims multiply-accumulates per output element.
            ops = size * (1 << spatial_dims)
        elif rep['mode'] == 'cubic':  # 4^spatial_dims multiply-accumulates per output element.
            ops = size * (4**spatial_dims)
        return ops
