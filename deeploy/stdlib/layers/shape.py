# SPDX-FileCopyrightText: 2021 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

import numpy as np

from deeploy import ONNXLayer


class ConcatLayer(ONNXLayer):
    pass


class SplitLayer(ONNXLayer):
    pass


class SliceLayer(ONNXLayer):
    pass


class ReshapeLayer(ONNXLayer):
    pass


class GatherLayer(ONNXLayer):
    pass


class PadLayer(ONNXLayer):
    pass


class TransposeLayer(ONNXLayer):
    pass


class ScatterLayer(ONNXLayer):

    def compute_ops(self):
        op_rep = self.mapper.parser.op_repr
        if op_rep.get('reduction', 'none') == 'none':
            # no arithmetic operations
            return 0

        # 1 op per index element
        return int(np.prod(op_rep['indices_shape']))


class ResizeLayer(ONNXLayer):

    def compute_ops(self):
        rep = self.mapper.parser.op_repr
        size = rep['batch_size'] * rep['channels'] * int(np.prod(rep['output_shape']))
        spatial_dims: int = rep['spatial_dims']
        ops = 0  # default: Nearest-neighbour is a pure copy — no arithmetic operations.
        if rep['mode'] == 'linear':  # 2^spatial_dims multiply-accumulates per output element.
            ops = size * (1 << spatial_dims)
        elif rep['mode'] == 'cubic':  # 4^spatial_dims multiply-accumulates per output element.
            ops = size * (4**spatial_dims)
        return ops
