# SPDX-FileCopyrightText: 2021 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

from deeploy import ONNXLayer, Shape


class LinearAttentionLayer(ONNXLayer):

    def compute_shapes(self, input_shapes: Shape, output_shapes: Shape, op_repr, channels_first) -> tuple[Shape, Shape]:
        input_shapes[4] = input_shapes[3][0]
        input_shapes[6] = input_shapes[5][0]
        input_shapes[8] = input_shapes[7][0]
        input_shapes[10] = input_shapes[9][0]

        return (input_shapes, output_shapes)

    def compute_ops(self):
        return 0


class CLCALayer(ONNXLayer):

    def compute_shapes(self, input_shapes: Shape, output_shapes: Shape, op_repr, channels_first) -> tuple[Shape, Shape]:
        input_shapes[3] = input_shapes[2][0]
        input_shapes[5] = input_shapes[4][0]
        input_shapes[7] = input_shapes[6][0]
        # WQ Requant
        input_shapes[8] = [op_repr['dim_head'] * op_repr['heads'], 1]
        input_shapes[9] = [op_repr['dim_head'] * op_repr['heads'], 1]
        input_shapes[10] = [op_repr['dim_head'] * op_repr['heads'], 1]
        # WK Requant
        input_shapes[11] = [1, 1]
        input_shapes[12] = [1, 1]
        input_shapes[13] = [1, 1]
        # WV Requant
        input_shapes[14] = [op_repr['dim_head'] * op_repr['heads'], 1]
        input_shapes[15] = [op_repr['dim_head'] * op_repr['heads'], 1]
        input_shapes[16] = [op_repr['dim_head'] * op_repr['heads'], 1]
        # Kdiv Requanat
        input_shapes[17] = [1, 1]
        input_shapes[18] = [1, 1]
        input_shapes[19] = [1, 1]
        # Preattn Requant
        input_shapes[20] = [1, 1]
        input_shapes[21] = [1, 1]
        input_shapes[22] = [1, 1]
        # Postattn Requant
        input_shapes[23] = [1, 1]
        input_shapes[24] = [1, 1]
        input_shapes[25] = [1, 1]
        # WO Requant
        input_shapes[26] = [op_repr['out_dim'], 1]
        input_shapes[27] = [op_repr['out_dim'], 1]
        input_shapes[28] = [op_repr['out_dim'], 1]
        return (input_shapes, output_shapes)

    def compute_ops(self):

        q_len = self.mapper.parser.op_repr['q_shape'][-1]
        k_len = self.mapper.parser.op_repr['kv_shape'][-1]
        in_dim = self.mapper.parser.op_repr['q_shape'][-2]
        heads = self.mapper.parser.op_repr['heads']
        dim_head = self.mapper.parser.op_repr['dim_head']
        out_dim = self.mapper.parser.op_repr['out_dim']

        # q -> Q
        q_ops = q_len * 1 * in_dim * heads * dim_head * 2
        # v -> V
        v_ops = k_len * 1 * in_dim * heads * dim_head * 2
        # V -> K
        k_ops = k_len * heads * dim_head * 2
        # KOps = 0

        e_ops = heads * k_len * heads * dim_head

        mmktv = heads * dim_head * k_len * dim_head * 2
        mmqa = heads * q_len * dim_head * dim_head * 2
        mmqe = heads * q_len * dim_head * 1 * 2

        # Divs, Adds(eps), muls(delta, eps)
        div_ops = heads * q_len * dim_head + heads * q_len + 2 * heads * q_len * dim_head

        o_ops = (heads * dim_head) * q_len * out_dim * 1 * 2

        return q_ops + v_ops + k_ops + e_ops + mmktv + mmqa + mmqe + div_ops + o_ops


class MHSALayer(ONNXLayer):

    def compute_shapes(self, input_shapes: Shape, output_shapes: Shape, op_repr, channels_first) -> tuple[Shape, Shape]:
        output_shapes = [[input_shapes[0][0], op_repr['heads']] + input_shapes[0][1:]]

        return (input_shapes, output_shapes)

    def compute_ops(self):
        seq_len = self.mapper.parser.op_repr['S']
        dim = self.mapper.parser.op_repr['dim']
        dim_head = self.mapper.parser.op_repr['dim_head']
        heads = self.mapper.parser.op_repr['heads']
        q_ops = seq_len * dim * dim_head * heads * 2
        # WQ * Q (H )
        k_ops = seq_len * dim * dim_head * heads * 2
        # WK * K
        v_ops = seq_len * dim * dim_head * heads * 2
        # WV * V
        qk_ops = seq_len * seq_len * dim_head * heads * 2
        # Q * KT
        av_ops = seq_len * seq_len * dim_head * heads * 2
        # N H S S * N H S D -> N H S D
        out_ops = seq_len * dim_head * heads * dim * 2
        # WO * O
        tot_ops = q_ops + k_ops + v_ops + qk_ops + av_ops + out_ops
        return tot_ops
