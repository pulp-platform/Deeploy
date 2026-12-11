# SPDX-FileCopyrightText: 2021 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

import numpy as np

from deeploy import ONNXLayer, Shape
from deeploy.reference.parsers.normalization import resolve_channels_first


class RequantShiftLayer(ONNXLayer):

    def compute_shapes(self, input_shapes: list[Shape], output_shapes: Shape, op_repr,
                       channels_first) -> tuple[Shape, Shape]:

        # Resolve the layout once, from the parameter shapes before
        # broadcasting. RequantShiftParser.parse_node_ctxt and the
        # templates read it back from op_repr.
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


class QuantLayer(ONNXLayer):
    pass


class DequantLayer(ONNXLayer):
    pass
