# SPDX-FileCopyrightText: 2021 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

from deeploy import ONNXLayer, Shape


class MatMulLayer(ONNXLayer):

    def compute_ops(self):
        return 2 * self.mapper.parser.op_repr['M'] * self.mapper.parser.op_repr['N'] * self.mapper.parser.op_repr[
            'O'] * self.mapper.parser.op_repr['batch']

    def compute_shapes(self, input_shapes: tuple[Shape, Shape], output_shapes: Shape, op_repr,
                       channels_first) -> tuple[tuple[Shape, Shape], Shape]:

        a_shape, b_shape = input_shapes
        if len(a_shape) < 2:
            a_shape = [1] * (2 - len(a_shape)) + a_shape

        if len(b_shape) < 2:
            b_shape = b_shape + [1] * (2 - len(b_shape))

        if a_shape[-1] != b_shape[-2]:
            raise ValueError(f"MatMul requires A.shape[-1] == B.shape[-2], but got {a_shape} and {b_shape}")

        if len(a_shape) > len(b_shape):
            b_shape = [1] * (len(a_shape) - len(b_shape)) + list(b_shape)

        elif len(a_shape) < len(b_shape):
            a_shape = [1] * (len(b_shape) - len(a_shape)) + list(a_shape)

        return [a_shape, b_shape], output_shapes


class RQMatMulLayer(MatMulLayer):

    def compute_shapes(self, input_shapes: list[Shape], output_shapes: Shape, op_repr,
                       channels_first) -> tuple[Shape, Shape]:

        input_shapes[3] = [input_shapes[0][0]] + list(input_shapes[3][1:])
        input_shapes[2] = [input_shapes[0][0]] + list(input_shapes[2][1:])

        return (input_shapes, output_shapes)

    def compute_ops(self):
        matmul = super().compute_ops()
        rqs = self.mapper.parser.op_repr['size'] * 3
        return matmul + rqs


class GEMMLayer(ONNXLayer):

    def compute_shapes(self, input_shapes: Shape, output_shapes: Shape, op_repr, channels_first) -> tuple[Shape, Shape]:
        if op_repr['transA']:
            m = input_shapes[0][-1]
        else:
            m = input_shapes[0][-2]

        if op_repr['transB']:
            n = input_shapes[1][-2]
        else:
            n = input_shapes[1][-1]

        if len(input_shapes) == 3:
            input_shapes[2] = [m, n]

        return (input_shapes, output_shapes)

    def compute_ops(self):
        matmul = 2 * self.mapper.parser.op_repr['M'] * self.mapper.parser.op_repr['N'] * self.mapper.parser.op_repr[
            'O'] * self.mapper.parser.op_repr['batch']
        gemm = matmul + 3 * self.mapper.parser.op_repr['M'] * self.mapper.parser.op_repr[
            'O'] * self.mapper.parser.op_repr['batch']

        return gemm


class RQGEMMLayer(GEMMLayer):

    def compute_shapes(self, input_shapes: list[Shape], output_shapes: Shape, op_repr,
                       channels_first) -> tuple[Shape, Shape]:
        if op_repr['transA']:
            m = input_shapes[0][-1]
        else:
            m = input_shapes[0][-2]

        if op_repr['transB']:
            n = input_shapes[1][-2]
        else:
            n = input_shapes[1][-1]

        if len(input_shapes) == 5:
            input_shapes[2] = [m, n]
            input_shapes[4] = [input_shapes[0][0]] + list(input_shapes[4][1:])
            input_shapes[3] = [input_shapes[0][0]] + list(input_shapes[3][1:])
        else:
            input_shapes[3] = [input_shapes[0][0]] + list(input_shapes[3][1:])
            input_shapes[2] = [
                input_shapes[0][0],
            ] + list(input_shapes[2][1:])

        return (input_shapes, output_shapes)

    def compute_ops(self):
        gemm = super().compute_ops()
        rqs = self.mapper.parser.op_repr['size'] * 3
        return gemm + rqs
