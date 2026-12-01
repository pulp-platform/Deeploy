# SPDX-FileCopyrightText: 2023 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

from collections.abc import Sequence

from Deeploy.AbstractDataTypes import Pointer
from Deeploy.CommonExtensions.TypeCheckers.SignPropTypeChecker import SignPropTypeChecker
from Deeploy.DeeployTypes import OperatorRepresentation, VariableBuffer


class PULPDMASliceChecker(SignPropTypeChecker):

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


class PULPRQAddChecker(SignPropTypeChecker):

    def __init__(self, input_types: Sequence[type[Pointer]], output_types: Sequence[type[Pointer]]):
        super().__init__(input_types, output_types)

    def _inferNumLevels(self, inputs: list[VariableBuffer],
                        operatorRepresentation: OperatorRepresentation) -> list[int]:
        return [operatorRepresentation['rqsOut_n_levels']]

    def _inferSignedness(self, inputs: list[VariableBuffer],
                         operatorRepresentation: OperatorRepresentation) -> list[bool]:
        return [bool(operatorRepresentation["rqsOut_signed"])]

    # Override this. This should compute the signednes of each output node of the Layer
    def checkOutputType(self, inputs: list[VariableBuffer], operatorRepresentation: OperatorRepresentation) -> bool:
        outputTypeSigned = self.output_types[0].referencedType.typeMin < 0
        if operatorRepresentation['rqsOut_signed'] and outputTypeSigned:
            return True
        if (not operatorRepresentation['rqsOut_signed']) and (not outputTypeSigned):
            return True
        return False


class PULPRequantShiftChecker(SignPropTypeChecker):

    def __init__(self, input_types: Sequence[type[Pointer]], output_types: Sequence[type[Pointer]]):
        super().__init__(input_types, output_types)

    def _inferNumLevels(self, inputs: list[VariableBuffer],
                        operatorRepresentation: OperatorRepresentation) -> list[int]:
        return [operatorRepresentation['n_levels']]

    def _inferSignedness(self, inputs: list[VariableBuffer],
                         operatorRepresentation: OperatorRepresentation) -> list[bool]:
        return [operatorRepresentation["signed"]]

    def checkOutputType(self, inputs: list[VariableBuffer], operatorRepresentation: OperatorRepresentation) -> bool:
        outputTypeSigned = self.output_types[0].referencedType.typeMin < 0
        if operatorRepresentation['signed'] and outputTypeSigned:
            return True
        if (not operatorRepresentation['signed']) and (not outputTypeSigned):
            return True
        return False


class PULPConvChecker(SignPropTypeChecker):

    def __init__(self, input_types: Sequence[type[Pointer]], output_types: Sequence[type[Pointer]]):
        super().__init__(input_types, output_types)

    def _inferNumLevels(self, inputs: list[VariableBuffer],
                        operatorRepresentation: OperatorRepresentation) -> list[int]:
        return [operatorRepresentation['n_levels']]

    def _inferSignedness(self, inputs: list[VariableBuffer],
                         operatorRepresentation: OperatorRepresentation) -> list[bool]:
        return [bool(operatorRepresentation["signed"])]

    # Override this. This should compute the signednes of each output node of the Layer
    def checkOutputType(self, inputs: list[VariableBuffer], operatorRepresentation: OperatorRepresentation) -> bool:
        outputTypeSigned = self.output_types[0].referencedType.typeMin < 0
        if operatorRepresentation['signed'] and outputTypeSigned:
            return True
        if (not operatorRepresentation['signed']) and (not outputTypeSigned):
            return True
        return False


class PULPLinearChecker(SignPropTypeChecker):

    def __init__(self, input_types: Sequence[type[Pointer]], output_types: Sequence[type[Pointer]]):
        super().__init__(input_types, output_types)

    def _inferNumLevels(self, inputs: list[VariableBuffer],
                        operatorRepresentation: OperatorRepresentation) -> list[int]:
        return [operatorRepresentation['n_levels']]

    def _inferSignedness(self, inputs: list[VariableBuffer],
                         operatorRepresentation: OperatorRepresentation) -> list[bool]:
        return [bool(operatorRepresentation["signed"])]

    # Override this. This should compute the signednes of each output node of the Layer
    def checkOutputType(self, inputs: list[VariableBuffer], operatorRepresentation: OperatorRepresentation) -> bool:
        outputTypeSigned = self.output_types[0].referencedType.typeMin < 0
        if operatorRepresentation['signed'] and outputTypeSigned:
            return True
        if (not operatorRepresentation['signed']) and (not outputTypeSigned):
            return True
        return False


class PULPMaxPoolChecker(SignPropTypeChecker):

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

    # Override this. This should compute the signednes of each output node of the Layer
    def checkOutputType(self, inputs: list[VariableBuffer], operatorRepresentation: OperatorRepresentation) -> bool:
        return True
