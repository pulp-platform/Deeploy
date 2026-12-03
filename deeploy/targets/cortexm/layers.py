# SPDX-FileCopyrightText: 2021 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

from deeploy.deeploy_types import NodeMapper, Shape
from deeploy.targets.generic.layers import RQGEMMLayer, RQSConvLayer


class CMSISRQSConvLayer(RQSConvLayer):

    def __init__(self, maps: list[NodeMapper]):
        super().__init__(maps)

    def compute_shapes(self, input_shapes: Shape, output_shapes: Shape, op_repr, channels_first) -> tuple[Shape, Shape]:
        if channels_first:
            input_shapes[2] = output_shapes[0][1]  # Channels out dimension of Kernel
            input_shapes[3] = output_shapes[0][1]  # Channels out dimension of Kernel
            input_shapes[4] = output_shapes[0][1]  # Channels out dimension of Kernel
        else:
            input_shapes[2] = output_shapes[0][-1]  # Channels out dimension of Kernel
            input_shapes[3] = output_shapes[0][-1]  # Channels out dimension of Kernel
            input_shapes[4] = output_shapes[0][-1]  # Channels out dimension of Kernel
        return (input_shapes, output_shapes)


class CMSISRQSGEMMLayer(RQGEMMLayer):

    def __init__(self, maps: list[NodeMapper]):
        super().__init__(maps)

    def compute_shapes(self, input_shapes: Shape, output_shapes: Shape, op_repr, channels_first) -> tuple[Shape, Shape]:
        input_shapes[2] = input_shapes[1][-2]  # Channels out dimension of Kernel
        return (input_shapes, output_shapes)
