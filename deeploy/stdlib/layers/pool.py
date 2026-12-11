# SPDX-FileCopyrightText: 2021 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

import numpy as np

from deeploy import ONNXLayer


class MaxPoolLayer(ONNXLayer):

    def compute_ops(self):
        kernel_shape = self.mapper.parser.op_repr['kernel_shape']
        elements_per_window = int(np.prod(kernel_shape))
        data_out_size = self.mapper.parser.op_repr['data_out_size']
        comparisons_per_window = elements_per_window - 1
        total_ops = data_out_size * comparisons_per_window
        return total_ops


class AveragePoolLayer(ONNXLayer):

    def compute_ops(self):
        op_rep = self.mapper.parser.op_repr
        kernel_elements = int(np.prod(op_rep['kernel_shape']))
        # (kernel_elements - 1) additions + 1 division per output element
        return op_rep['data_out_size'] * kernel_elements


class GlobalAveragePoolLayer(ONNXLayer):

    def compute_ops(self):
        op_rep = self.mapper.parser.op_repr
        # (spatial_size - 1) additions + 1 division per output channel
        return int(op_rep['batch_size'] * op_rep['num_channels'] * op_rep['spatial_size'])


class GlobalMaxPoolLayer(ONNXLayer):

    def compute_ops(self):
        op_rep = self.mapper.parser.op_repr
        # (spatial_size - 1) comparisons per output channel
        return int(op_rep['batch_size'] * op_rep['num_channels'] * (op_rep['spatial_size'] - 1))
