# SPDX-FileCopyrightText: 2021 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

from deeploy import ONNXLayer
from deeploy.reference.layers.elementwise import SingleOperationPerElementLayer


class GELULayer(ONNXLayer):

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

    def compute_ops(self):
        size = self.mapper.parser.op_repr['size']
        ops_per_element = 9
        gelu_grad_ops = size * ops_per_element
        return gelu_grad_ops


class iHardswishLayer(ONNXLayer):
    pass


class RQSiGELULayer(GELULayer):
    pass


class RQSiHardswishLayer(iHardswishLayer):
    pass


class ReluLayer(SingleOperationPerElementLayer):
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
