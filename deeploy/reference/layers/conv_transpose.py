# SPDX-FileCopyrightText: 2021 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

import numpy as np

from deeploy import ONNXLayer, Shape


class ConvTransposeLayer(ONNXLayer):

    def compute_shapes(self, input_shapes: Shape, output_shapes: Shape, op_repr, channels_first) -> tuple[Shape, Shape]:
        """
        Infers output shapes for ConvTranspose using only static info.
        - input_shapes[0]: input tensor shape (e.g., [N, C_in, W] for 1D, [N, C_in, H, W] for 2D)
        - input_shapes[1]: weight tensor shape (e.g., [C_in, C_out // group, kW] for 1D)
        - output_shapes[0]: output tensor shape (to be updated)
        """
        assert channels_first, "ConvTransposeLayer only supports channels_first (NCHW) layout: there is no NHWC " \
            "lowering pass for ConvTranspose, and ConvTransposeParser/compute_ops assume NCHW indexing."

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
