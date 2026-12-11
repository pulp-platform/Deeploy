# SPDX-FileCopyrightText: 2021 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

import copy

from deeploy import ONNXLayer, Shape
from deeploy.reference.parsers.reduce import ReduceLogSumExpParser


class ReduceMeanLayer(ONNXLayer):
    pass


class ReduceSumLayer(ONNXLayer):

    def compute_shapes(self, input_shapes: Shape, output_shapes: Shape, op_repr, channels_first) -> tuple[Shape, Shape]:
        output_shapes = copy.deepcopy(input_shapes)
        axis = op_repr['axes'][0]

        if op_repr['keepdims']:
            output_shapes[0][axis] = 1
        else:
            output_shapes[0] = output_shapes[0][:axis] + output_shapes[0][axis + 1:]
        return (input_shapes, output_shapes)


class ReduceLogSumExpLayer(ONNXLayer):

    def compute_shapes(self, input_shapes: Shape, output_shapes: Shape, op_repr, channels_first) -> tuple[Shape, Shape]:
        # parse_node already normalized the axes (non-negative, sorted)
        # and rejected non-consecutive ones.
        axes = [int(axis) for axis in op_repr['axes']]
        reduction = ReduceLogSumExpParser._reduction_shape_and_sizes(list(input_shapes[0]), axes, op_repr['keepdims'])
        if reduction is None:
            raise RuntimeError(f"ReduceLogSumExp: unsupported non-consecutive axes {axes} for input shape "
                               f"{list(input_shapes[0])}")

        return (input_shapes, [reduction[0]])
