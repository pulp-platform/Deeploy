# SPDX-FileCopyrightText: 2021 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

from collections.abc import Sequence

from Deeploy.AbstractDataTypes import Pointer
from Deeploy.CommonExtensions.TypeCheckers.SignPropTypeChecker import SignPropTypeChecker
from Deeploy.DeeployTypes import OperatorRepresentation, VariableBuffer


class CMSISSaturatingAddChecker(SignPropTypeChecker):

    def __init__(self, input_types: Sequence[type[Pointer]], output_types: Sequence[type[Pointer]]):
        super().__init__(input_types, output_types)

    def _infer_num_levels(self, inputs: list[VariableBuffer], op_repr: OperatorRepresentation) -> list[int]:
        return [min(inputs[0].n_levels + inputs[1].n_levels, 2**(self.input_types[0].referenced_type.type_width))]

    def _infer_signedness(self, inputs: list[VariableBuffer], op_repr: OperatorRepresentation) -> list[bool]:
        if inputs[0]._signed or inputs[1]._signed:
            return [True]
        else:
            return [False]


class CMSISLinearChecker(SignPropTypeChecker):

    def __init__(self, input_types: Sequence[type[Pointer]], output_types: Sequence[type[Pointer]]):
        super().__init__(input_types, output_types)

    def _infer_num_levels(self, inputs: list[VariableBuffer], op_repr: OperatorRepresentation) -> list[int]:
        return [op_repr['n_levels']]

    def _infer_signedness(self, inputs: list[VariableBuffer], op_repr: OperatorRepresentation) -> list[bool]:
        return [bool(op_repr["signed"])]


class CMSISConvChecker(SignPropTypeChecker):

    def __init__(self, input_types: Sequence[type[Pointer]], output_types: Sequence[type[Pointer]]):
        super().__init__(input_types, output_types)

    def _infer_num_levels(self, inputs: list[VariableBuffer], op_repr: OperatorRepresentation) -> list[int]:
        return [op_repr['n_levels']]

    def _infer_signedness(self, inputs: list[VariableBuffer], op_repr: OperatorRepresentation) -> list[bool]:
        return [bool(op_repr["signed"])]


class CMSISMaxPoolChecker(SignPropTypeChecker):

    def __init__(self, input_types: Sequence[type[Pointer]], output_types: Sequence[type[Pointer]]):
        super().__init__(input_types, output_types)

    def _infer_num_levels(self, inputs: list[VariableBuffer], op_repr: OperatorRepresentation) -> list[int]:
        return [inputs[0].n_levels]

    def _infer_signedness(self, inputs: list[VariableBuffer], op_repr: OperatorRepresentation) -> list[bool]:
        if inputs[0]._signed:
            return [True]
        else:
            return [False]
