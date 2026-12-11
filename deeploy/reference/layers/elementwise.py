# SPDX-FileCopyrightText: 2021 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

from itertools import zip_longest

import numpy as np

from deeploy import ConstantBuffer, NetworkContext, ONNXLayer, Shape


class SingleOperationPerElementLayer(ONNXLayer):

    def compute_ops(self):
        return self.mapper.parser.op_repr['size']


class AddLayer(SingleOperationPerElementLayer):

    def compute_shapes(self, input_shapes: Shape, output_shapes: Shape, op_repr, channels_first) -> tuple[Shape, Shape]:

        if len(input_shapes[0]) > len(input_shapes[1]):
            input_shapes[1] = input_shapes[0]
        else:
            input_shapes[0] = input_shapes[1]

        output_shapes = [input_shapes[0]]
        return (input_shapes, output_shapes)


class SubLayer(AddLayer):
    pass


class PowLayer(ONNXLayer):
    pass


class DivLayer(ONNXLayer):
    pass


class RQIntegerDivLayer(DivLayer):
    pass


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

    # Per input: whether it is a ConstantBuffer. Set by broadcast(),
    # since compute_shapes only receives shapes.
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
