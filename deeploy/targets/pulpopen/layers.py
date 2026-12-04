# SPDX-FileCopyrightText: 2021 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

from deeploy.deeploy_types import NodeMapper, Shape
from deeploy.targets.generic.layers import RQGEMMLayer, RQSConvLayer


class PULPRQSConvLayer(RQSConvLayer):

    def __init__(self, maps: list[NodeMapper]):
        super().__init__(maps)

    def compute_shapes(self, input_shapes: Shape, output_shapes: Shape, op_repr, channels_first) -> tuple[Shape, Shape]:
        # the pointwise kernel writes channels-first while reading channels-last, so
        # the requantization constants follow the output's own channel axis
        channel_dim = 1 if (channels_first or op_repr.get('channels_first_output', False)) else -1
        input_shapes[2] = [output_shapes[0][channel_dim]]  # Channels out dimension of Kernel
        input_shapes[3] = [output_shapes[0][channel_dim]]  # Channels out dimension of Kernel
        return (input_shapes, output_shapes)


class PULPRQSGEMMLayer(RQGEMMLayer):

    def __init__(self, maps: list[NodeMapper]):
        super().__init__(maps)

    def compute_shapes(self, input_shapes: Shape, output_shapes: Shape, op_repr, channels_first) -> tuple[Shape, Shape]:

        if op_repr['transB']:
            channel_dim = -2
        else:
            channel_dim = -1

        input_shapes[2] = [input_shapes[1][channel_dim]]  # Channels out dimension of Kernel
        input_shapes[3] = [input_shapes[1][channel_dim]]  # Channels out dimension of Kernel

        return (input_shapes, output_shapes)
