# SPDX-FileCopyrightText: 2021 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

import numpy as np

from deeploy import ONNXLayer, Shape


class ConvLayer(ONNXLayer):

    def compute_shapes(self, input_shapes: Shape, output_shapes: Shape, op_repr, channels_first) -> tuple[Shape, Shape]:
        if len(input_shapes) == 3:
            input_shapes[2] = (input_shapes[1][0],)
        return (input_shapes, output_shapes)

    def compute_ops(self):
        groups = self.mapper.parser.op_repr.get('group', 1)
        ops_per_px = int(
            np.prod(self.mapper.parser.op_repr['kernel_shape']) * self.mapper.parser.op_repr['ch_im_in'] *
            self.mapper.parser.op_repr['ch_im_out'] / groups) * 2
        if 'dim_im_out_y' in self.mapper.parser.op_repr:
            num_px = self.mapper.parser.op_repr['dim_im_out_x'] * self.mapper.parser.op_repr['dim_im_out_y']
        else:
            num_px = self.mapper.parser.op_repr['dim_im_out_x']
        return num_px * ops_per_px


class RQSConvLayer(ConvLayer):

    def compute_ops(self):
        conv = super().compute_ops()

        if 'dim_im_out_y' in self.mapper.parser.op_repr:
            rqs = self.mapper.parser.op_repr['dim_im_out_x'] * self.mapper.parser.op_repr['dim_im_out_y'] * 3
        else:
            rqs = self.mapper.parser.op_repr['dim_im_out_x'] * 3

        return conv + rqs
