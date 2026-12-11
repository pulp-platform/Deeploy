# SPDX-FileCopyrightText: 2021 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

from deeploy import ONNXLayer


class SoftmaxLayer(ONNXLayer):

    def compute_ops(self):

        size = self.mapper.parser.op_repr['size']
        last_dim_length = self.mapper.parser.op_repr['lastDimLength']
        batch_size = size // last_dim_length

        max_ops = last_dim_length - 1
        exp_ops = last_dim_length * 2
        sum_ops = last_dim_length - 1
        div_ops = last_dim_length
        ops_per_batch = max_ops + exp_ops + sum_ops + div_ops
        total_ops = ops_per_batch * batch_size

        return total_ops


class SoftmaxGradLayer(ONNXLayer):

    def compute_ops(self):
        input_size = self.mapper.parser.op_repr['size']

        # SoftmaxGrad operation: dy * (y - (y * sum(dy * y)))
        mul_ops = input_size
        sum_ops = input_size
        broadcast_mul_ops = input_size
        sub_ops = input_size
        final_mul_ops = input_size

        return mul_ops + sum_ops + broadcast_mul_ops + sub_ops + final_mul_ops


class ITAMaxLayer(ONNXLayer):
    pass
