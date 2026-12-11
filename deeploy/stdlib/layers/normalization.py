# SPDX-FileCopyrightText: 2021 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

from deeploy import ONNXLayer, OperatorRepresentation, Shape


class iRMSNormLayer(ONNXLayer):
    pass


class iNoNormLayer(ONNXLayer):

    def compute_ops(self):
        return self.mapper.parser.op_repr['size'] * 4  # 2 mul, 1 add, 1 right shift

    def compute_shapes(self, input_shapes: Shape, output_shapes: Shape, op_repr: OperatorRepresentation,
                       channels_first: bool) -> tuple[Shape]:

        # JUNGVI: Broadcast the weights and bias to have as many dimensions as the inputs
        input_shapes[1] = [1] * (len(input_shapes[0]) - len(input_shapes[1])) + list(input_shapes[1])
        input_shapes[2] = input_shapes[1]
        return (input_shapes, output_shapes)


class LayerNormLayer(ONNXLayer):

    def compute_ops(self):
        comp_average = self.mapper.parser.op_repr['size']
        comp_normalize = self.mapper.parser.op_repr['size']
        comp_sqr = self.mapper.parser.op_repr['size']
        comp_sum = self.mapper.parser.op_repr['size']
        comp_sqrt = self.mapper.parser.op_repr['size']
        comp_div = self.mapper.parser.op_repr['size']
        return comp_average + comp_normalize + comp_sqr + comp_sum + comp_sqrt + comp_div


class LayerNormGradLayer(ONNXLayer):
    pass


class BatchNormalizationLayer(ONNXLayer):

    def compute_ops(self):
        # 5 operations per element: sub, mul, add, sqrt, div
        b = self.mapper.parser.op_repr['batch_size']
        c = self.mapper.parser.op_repr['channel_size']
        w = self.mapper.parser.op_repr['window_size']
        return b * c * w * 5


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
