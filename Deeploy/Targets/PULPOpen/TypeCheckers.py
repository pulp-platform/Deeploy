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

    def _infer_num_levels(self, inputs: list[VariableBuffer], op_repr: OperatorRepresentation) -> list[int]:
        return [inputs[0].n_levels]

    def _infer_signedness(self, inputs: list[VariableBuffer], op_repr: OperatorRepresentation) -> list[bool]:
        if inputs[0]._signed:
            return [True]
        else:
            return [False]


class PULPRQAddChecker(SignPropTypeChecker):

    def __init__(self, input_types: Sequence[type[Pointer]], output_types: Sequence[type[Pointer]]):
        super().__init__(input_types, output_types)

    def _infer_num_levels(self, inputs: list[VariableBuffer], op_repr: OperatorRepresentation) -> list[int]:
        return [op_repr['rqsOut_n_levels']]

    def _infer_signedness(self, inputs: list[VariableBuffer], op_repr: OperatorRepresentation) -> list[bool]:
        return [bool(op_repr["rqsOut_signed"])]

    # Override this. This should compute the signednes of each output node of the Layer
    def check_output_type(self, inputs: list[VariableBuffer], op_repr: OperatorRepresentation) -> bool:
        output_type_signed = self.output_types[0].referenced_type.type_min < 0
        if op_repr['rqsOut_signed'] and output_type_signed:
            return True
        if (not op_repr['rqsOut_signed']) and (not output_type_signed):
            return True
        return False


class PULPRequantShiftChecker(SignPropTypeChecker):

    def __init__(self, input_types: Sequence[type[Pointer]], output_types: Sequence[type[Pointer]]):
        super().__init__(input_types, output_types)

    def _infer_num_levels(self, inputs: list[VariableBuffer], op_repr: OperatorRepresentation) -> list[int]:
        return [op_repr['n_levels']]

    def _infer_signedness(self, inputs: list[VariableBuffer], op_repr: OperatorRepresentation) -> list[bool]:
        return [op_repr["signed"]]

    def check_output_type(self, inputs: list[VariableBuffer], op_repr: OperatorRepresentation) -> bool:
        output_type_signed = self.output_types[0].referenced_type.type_min < 0
        if op_repr['signed'] and output_type_signed:
            return True
        if (not op_repr['signed']) and (not output_type_signed):
            return True
        return False


class PULPConvChecker(SignPropTypeChecker):

    def __init__(self, input_types: Sequence[type[Pointer]], output_types: Sequence[type[Pointer]]):
        super().__init__(input_types, output_types)

    def _infer_num_levels(self, inputs: list[VariableBuffer], op_repr: OperatorRepresentation) -> list[int]:
        return [op_repr['n_levels']]

    def _infer_signedness(self, inputs: list[VariableBuffer], op_repr: OperatorRepresentation) -> list[bool]:
        return [bool(op_repr["signed"])]

    # Override this. This should compute the signednes of each output node of the Layer
    def check_output_type(self, inputs: list[VariableBuffer], op_repr: OperatorRepresentation) -> bool:
        output_type_signed = self.output_types[0].referenced_type.type_min < 0
        if op_repr['signed'] and output_type_signed:
            return True
        if (not op_repr['signed']) and (not output_type_signed):
            return True
        return False


class PULPLinearChecker(SignPropTypeChecker):

    def __init__(self, input_types: Sequence[type[Pointer]], output_types: Sequence[type[Pointer]]):
        super().__init__(input_types, output_types)

    def _infer_num_levels(self, inputs: list[VariableBuffer], op_repr: OperatorRepresentation) -> list[int]:
        return [op_repr['n_levels']]

    def _infer_signedness(self, inputs: list[VariableBuffer], op_repr: OperatorRepresentation) -> list[bool]:
        return [bool(op_repr["signed"])]

    # Override this. This should compute the signednes of each output node of the Layer
    def check_output_type(self, inputs: list[VariableBuffer], op_repr: OperatorRepresentation) -> bool:
        output_type_signed = self.output_types[0].referenced_type.type_min < 0
        if op_repr['signed'] and output_type_signed:
            return True
        if (not op_repr['signed']) and (not output_type_signed):
            return True
        return False


class PULPMaxPoolChecker(SignPropTypeChecker):

    def __init__(self, input_types: Sequence[type[Pointer]], output_types: Sequence[type[Pointer]]):
        super().__init__(input_types, output_types)

    def _infer_num_levels(self, inputs: list[VariableBuffer], op_repr: OperatorRepresentation) -> list[int]:
        return [inputs[0].n_levels]

    def _infer_signedness(self, inputs: list[VariableBuffer], op_repr: OperatorRepresentation) -> list[bool]:
        if inputs[0]._signed:
            return [True]
        else:
            return [False]

    # Override this. This should compute the signednes of each output node of the Layer
    def check_output_type(self, inputs: list[VariableBuffer], op_repr: OperatorRepresentation) -> bool:
        return True
