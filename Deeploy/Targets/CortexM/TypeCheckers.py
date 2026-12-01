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

    def _inferNumLevels(self, inputs: list[VariableBuffer],
                        operatorRepresentation: OperatorRepresentation) -> list[int]:
        return [min(inputs[0].nLevels + inputs[1].nLevels, 2**(self.input_types[0].referencedType.typeWidth))]

    def _inferSignedness(self, inputs: list[VariableBuffer],
                         operatorRepresentation: OperatorRepresentation) -> list[bool]:
        if inputs[0]._signed or inputs[1]._signed:
            return [True]
        else:
            return [False]


class CMSISLinearChecker(SignPropTypeChecker):

    def __init__(self, input_types: Sequence[type[Pointer]], output_types: Sequence[type[Pointer]]):
        super().__init__(input_types, output_types)

    def _inferNumLevels(self, inputs: list[VariableBuffer],
                        operatorRepresentation: OperatorRepresentation) -> list[int]:
        return [operatorRepresentation['n_levels']]

    def _inferSignedness(self, inputs: list[VariableBuffer],
                         operatorRepresentation: OperatorRepresentation) -> list[bool]:
        return [bool(operatorRepresentation["signed"])]


class CMSISConvChecker(SignPropTypeChecker):

    def __init__(self, input_types: Sequence[type[Pointer]], output_types: Sequence[type[Pointer]]):
        super().__init__(input_types, output_types)

    def _inferNumLevels(self, inputs: list[VariableBuffer],
                        operatorRepresentation: OperatorRepresentation) -> list[int]:
        return [operatorRepresentation['n_levels']]

    def _inferSignedness(self, inputs: list[VariableBuffer],
                         operatorRepresentation: OperatorRepresentation) -> list[bool]:
        return [bool(operatorRepresentation["signed"])]


class CMSISMaxPoolChecker(SignPropTypeChecker):

    def __init__(self, input_types: Sequence[type[Pointer]], output_types: Sequence[type[Pointer]]):
        super().__init__(input_types, output_types)

    def _inferNumLevels(self, inputs: list[VariableBuffer],
                        operatorRepresentation: OperatorRepresentation) -> list[int]:
        return [inputs[0].nLevels]

    def _inferSignedness(self, inputs: list[VariableBuffer],
                         operatorRepresentation: OperatorRepresentation) -> list[bool]:
        if inputs[0]._signed:
            return [True]
        else:
            return [False]
