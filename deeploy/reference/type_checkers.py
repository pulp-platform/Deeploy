# SPDX-FileCopyrightText: 2021 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import onnx_graphsurgeon as gs

from deeploy import ConstantBuffer, NetworkContext, OperatorRepresentation, SignPropTypeChecker, VariableBuffer
from deeploy.data_types import FloatImmediate

__all__ = [
    "AddChecker",
    "BatchNormChecker",
    "CLCAChecker",
    "ConcatChecker",
    "ConvChecker",
    "DebugPrintChecker",
    "DequantChecker",
    "DivChecker",
    "DummyChecker",
    "FloatConcatChecker",
    "GELUChecker",
    "GEMMChecker",
    "GatherChecker",
    "HardswishChecker",
    "LayerNormChecker",
    "LinearAttentionChecker",
    "MHSAChecker",
    "MatMulChecker",
    "MaxPoolChecker",
    "MulChecker",
    "PadChecker",
    "PassThroughTypeChecker",
    "QuantChecker",
    "RMSNormChecker",
    "RQAddChecker",
    "RQGEMMChecker",
    "RQHardswishChecker",
    "RQIntegerDivChecker",
    "RQMatMulChecker",
    "ReduceLogSumExpChecker",
    "ReduceMeanChecker",
    "ReduceSumChecker",
    "ReluChecker",
    "RequantShiftChecker",
    "ReshapeChecker",
    "SGDChecker",
    "SigmoidChecker",
    "SliceChecker",
    "SoftmaxChecker",
    "SoftmaxCrossEntropyLossChecker",
    "SplitChecker",
    "TransposeChecker",
    "iNoNormChecker",
]


class DummyChecker(SignPropTypeChecker):

    def _infer_num_levels(self, inputs: list[VariableBuffer], op_repr: OperatorRepresentation) -> list[int]:
        return [2**(self.input_types[0].referenced_type.type_width)]


class PassThroughTypeChecker(SignPropTypeChecker):

    def _infer_num_levels(self, inputs: list[VariableBuffer], op_repr: OperatorRepresentation) -> list[int] | None:
        return [inputs[0].n_levels]

    def _infer_signedness(self, inputs: list[VariableBuffer], op_repr: OperatorRepresentation) -> list[bool] | None:
        return [bool(inputs[0]._signed)]


SliceChecker = PassThroughTypeChecker
TransposeChecker = PassThroughTypeChecker
PadChecker = PassThroughTypeChecker
GatherChecker = PassThroughTypeChecker
ReshapeChecker = PassThroughTypeChecker
MaxPoolChecker = PassThroughTypeChecker
DebugPrintChecker = PassThroughTypeChecker


class SignedOutputTypeChecker(SignPropTypeChecker):

    def _infer_signedness(self, inputs: list[VariableBuffer], op_repr: OperatorRepresentation) -> list[bool]:
        return [True]


class ConcatChecker(SignPropTypeChecker):

    def _infer_num_levels(self, inputs: list[VariableBuffer], op_repr: OperatorRepresentation) -> list[int] | None:

        max_n_level = max(i.n_levels for i in inputs)

        return [max_n_level]

    def _infer_signedness(self, inputs: list[VariableBuffer], op_repr: OperatorRepresentation) -> list[bool] | None:
        assert (all([inp._signed for inp in inputs])
                or all([[not inp._signed for inp in inputs]])), "Some inputs in concat operation have different signs!"

        if inputs[0]._signed:
            return [True]
        else:
            return [False]


class AddChecker(SignPropTypeChecker):

    def _infer_num_levels(self, inputs: list[VariableBuffer], op_repr: OperatorRepresentation) -> list[int]:
        return [inputs[0].n_levels + inputs[1].n_levels]

    def _infer_signedness(self, inputs: list[VariableBuffer], op_repr: OperatorRepresentation) -> list[bool]:
        if inputs[0]._signed or isinstance(inputs[1], ConstantBuffer):
            return [True]
        else:
            return [False]


class MHSAChecker(SignPropTypeChecker):

    def _infer_num_levels(self, inputs: list[VariableBuffer], op_repr: OperatorRepresentation) -> list[int]:
        return [op_repr['n_levels']]

    def _infer_signedness(self, inputs: list[VariableBuffer], op_repr: OperatorRepresentation) -> list[bool]:
        return [True]


class CLCAChecker(DummyChecker):

    def _infer_signedness(self, inputs: list[VariableBuffer], op_repr: OperatorRepresentation) -> list[bool]:
        return [True]


class LinearAttentionChecker(DummyChecker):

    def _infer_signedness(self, inputs: list[VariableBuffer], op_repr: OperatorRepresentation) -> list[bool]:
        return [True]


class GEMMChecker(SignPropTypeChecker):

    def _infer_num_levels(self, inputs: list[VariableBuffer], op_repr: OperatorRepresentation) -> list[int]:
        return [2**((self.input_types[0].referenced_type.type_width) * 2) * inputs[0].shape[-1 - op_repr['transA']]]

    def _infer_signedness(self, inputs: list[VariableBuffer], op_repr: OperatorRepresentation) -> list[bool]:
        return [True]


class LayerNormChecker(DummyChecker):

    def _infer_signedness(self, inputs: list[VariableBuffer], op_repr: OperatorRepresentation) -> list[bool]:
        return [True]


class MulChecker(SignPropTypeChecker):

    def _infer_num_levels(self, inputs: list[VariableBuffer], op_repr: OperatorRepresentation) -> list[int]:
        return [2**(self.input_types[1].type_width)]

    def _infer_signedness(self, inputs: list[VariableBuffer], op_repr: OperatorRepresentation) -> list[bool]:
        if inputs[0]._signed or isinstance(inputs[1], ConstantBuffer):
            return [True]
        else:
            return [False]


class DivChecker(SignPropTypeChecker):

    def _infer_num_levels(self, inputs: list[VariableBuffer], op_repr: OperatorRepresentation) -> list[int]:
        return [2**(self.output_types[0].referenced_type.type_width)]

    def _infer_signedness(self, inputs: list[VariableBuffer], op_repr: OperatorRepresentation) -> list[bool]:
        if inputs[0]._signed or isinstance(inputs[1], ConstantBuffer):
            return [True]
        else:
            return [False]


class RQIntegerDivChecker(SignPropTypeChecker):

    def _infer_num_levels(self, inputs: list[VariableBuffer], op_repr: OperatorRepresentation) -> list[int]:
        return [2**(self.output_types[0].referenced_type.type_width)]

    def _infer_signedness(self, inputs: list[VariableBuffer], op_repr: OperatorRepresentation) -> list[bool]:
        if inputs[0]._signed or isinstance(inputs[1], ConstantBuffer):
            return [True]
        else:
            return [False]


class MatMulChecker(SignPropTypeChecker):

    def _infer_num_levels(self, inputs: list[VariableBuffer], op_repr: OperatorRepresentation) -> list[int]:
        return [np.max(inputs[0].shape) * np.max(inputs[1].shape) * 2**(self.input_types[0].referenced_type.type_width)]

    def _infer_signedness(self, inputs: list[VariableBuffer], op_repr: OperatorRepresentation) -> list[bool]:
        # WIESEP: Hack because previous kernel implementation assumed signed to always be true.
        return [True]


class RQMatMulChecker(SignPropTypeChecker):

    def _infer_num_levels(self, inputs: list[VariableBuffer], op_repr: OperatorRepresentation) -> list[int]:
        return [op_repr['n_levels']]

    def _infer_signedness(self, inputs: list[VariableBuffer], op_repr: OperatorRepresentation) -> list[bool]:
        return [bool(op_repr["signed"])]


class RQGEMMChecker(SignPropTypeChecker):

    def _infer_num_levels(self, inputs: list[VariableBuffer], op_repr: OperatorRepresentation) -> list[int]:
        return [op_repr['n_levels']]

    def _infer_signedness(self, inputs: list[VariableBuffer], op_repr: OperatorRepresentation) -> list[bool]:
        return [bool(op_repr["signed"])]


class ReduceMeanChecker(DummyChecker):

    def _infer_signedness(self, inputs: list[VariableBuffer], op_repr: OperatorRepresentation) -> list[bool]:
        if inputs[0]._signed:
            return [True]
        else:
            return [False]


class ReduceSumChecker(SignPropTypeChecker):

    def _infer_num_levels(self, inputs: list[VariableBuffer], op_repr: OperatorRepresentation) -> list[int]:
        return [op_repr['axisLength'] * 2**(self.input_types[0].referenced_type.type_width)]

    def _infer_signedness(self, inputs: list[VariableBuffer], op_repr: OperatorRepresentation) -> list[bool]:
        if inputs[0]._signed:
            return [True]
        else:
            return [False]


class ReduceLogSumExpChecker(SignPropTypeChecker):

    def _infer_num_levels(self, inputs: list[VariableBuffer], op_repr: OperatorRepresentation) -> list[int]:
        return [2**(self.input_types[0].referenced_type.type_width)]

    def _infer_signedness(self, inputs: list[VariableBuffer], op_repr: OperatorRepresentation) -> list[bool]:
        return [True]


class ReluChecker(SignPropTypeChecker):

    def _infer_num_levels(self, inputs, op_repr):
        return [2**(self.input_types[0].referenced_type.type_width)]

    def _infer_signedness(self, inputs: list[VariableBuffer], op_repr: OperatorRepresentation) -> list[bool]:
        return [False]


class SoftmaxChecker(DummyChecker):

    def _infer_signedness(self, inputs: list[VariableBuffer], op_repr: OperatorRepresentation) -> list[bool]:
        return [False]


class iNoNormChecker(SignPropTypeChecker):

    def _infer_num_levels(self, inputs: list[VariableBuffer], op_repr: OperatorRepresentation) -> list[int]:
        return [2**(4 * self.input_types[0].referenced_type.type_width)]

    def _infer_signedness(self, inputs: list[VariableBuffer], op_repr: OperatorRepresentation) -> list[bool]:
        if inputs[0]._signed:
            return [True]
        else:
            return [False]


class GELUChecker(DummyChecker):

    def _infer_signedness(self, inputs: list[VariableBuffer], op_repr: OperatorRepresentation) -> list[bool]:
        if inputs[0]._signed:
            return [True]
        else:
            return [False]


class HardswishChecker(SignPropTypeChecker):

    def _infer_num_levels(self, inputs: list[VariableBuffer], op_repr: OperatorRepresentation) -> list[int]:
        input_type = self.input_types[0].referenced_type
        if issubclass(input_type, FloatImmediate):
            return [2**(input_type.type_width)]
        return [2**(4 * input_type.type_width)]

    def _infer_signedness(self, inputs: list[VariableBuffer], op_repr: OperatorRepresentation) -> list[bool]:
        if inputs[0]._signed:
            return [True]
        else:
            return [False]


class RQHardswishChecker(DummyChecker):

    def _infer_signedness(self, inputs: list[VariableBuffer], op_repr: OperatorRepresentation) -> list[bool]:
        if inputs[0]._signed:
            return [True]
        else:
            return [False]


class ConvChecker(SignPropTypeChecker):

    def _infer_num_levels(self, inputs: list[VariableBuffer], op_repr: OperatorRepresentation) -> list[int]:
        weight = inputs[1]
        return [
            np.prod(op_repr['kernel_shape']) * weight.n_levels * weight.shape[1] *
            2**(self.input_types[0].referenced_type.type_width)
        ]

    def _infer_signedness(self, inputs: list[VariableBuffer], op_repr: OperatorRepresentation) -> list[bool]:
        if inputs[0]._signed:
            return [True]
        else:
            return [False]


class RequantShiftChecker(SignPropTypeChecker):

    def _infer_num_levels(self, inputs: list[VariableBuffer], op_repr: OperatorRepresentation) -> list[int]:
        return [op_repr['n_levels']]

    def _infer_signedness(self, inputs: list[VariableBuffer], op_repr: OperatorRepresentation) -> list[bool]:
        return [op_repr["signed"]]


class RQAddChecker(SignPropTypeChecker):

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


class QuantChecker(SignPropTypeChecker):

    def _infer_num_levels(self, inputs: list[VariableBuffer], op_repr: OperatorRepresentation) -> list[int]:
        # Calculate number of levels based on bit_width
        bit_width = op_repr['bit_width']
        return [2**bit_width]

    def _infer_signedness(self, inputs: list[VariableBuffer], op_repr: OperatorRepresentation) -> list[bool]:
        # Return signedness from the operation attributes
        return [bool(op_repr['signed'])]


class DequantChecker(SignPropTypeChecker):

    def _infer_num_levels(self, inputs: list[VariableBuffer], op_repr: OperatorRepresentation) -> list[int]:
        return [2**(self.output_types[0].referenced_type.type_width)]

    def _infer_signedness(self, inputs: list[VariableBuffer], op_repr: OperatorRepresentation) -> list[bool]:
        return [True]


class SoftmaxCrossEntropyLossChecker(SignPropTypeChecker):

    def _infer_num_levels(self, inputs: list[VariableBuffer], op_repr: OperatorRepresentation) -> list[int] | None:

        return [2**(self.input_types[0].referenced_type.type_width)]

    def _infer_signedness(self, inputs: list[VariableBuffer], op_repr: OperatorRepresentation) -> list[bool] | None:
        return [False]


class SGDChecker(SignPropTypeChecker):

    def _infer_num_levels(self, inputs: list[VariableBuffer], op_repr: OperatorRepresentation) -> list[int] | None:
        return [2**(self.input_types[0].referenced_type.type_width)]

    def _infer_signedness(self, inputs: list[VariableBuffer], op_repr: OperatorRepresentation) -> list[bool] | None:
        return [True]


class BatchNormChecker(DummyChecker):

    def _infer_signedness(self, inputs: list[VariableBuffer], op_repr: OperatorRepresentation) -> list[bool]:
        return [True]


class RMSNormChecker(SignPropTypeChecker):

    def _infer_num_levels(self, inputs: list[VariableBuffer], op_repr: OperatorRepresentation) -> list[int]:
        # RMSNorm: square, mean, sqrt, reciprocal, multiply
        # Output precision similar to input
        return [2**(self.input_types[0].referenced_type.type_width)]

    def _infer_signedness(self, inputs: list[VariableBuffer], op_repr: OperatorRepresentation) -> list[bool]:
        # RMSNorm output can be signed (depending on input signedness)
        if inputs[0]._signed:
            return [True]
        else:
            return [False]


class SigmoidChecker(DummyChecker):

    def _infer_signedness(self, inputs: list[VariableBuffer], op_repr: OperatorRepresentation) -> list[bool]:
        return [bool(inputs[0]._signed)]


class SplitChecker(SignPropTypeChecker):
    """Type checker for operators with a variadic number of outputs which all
    share the type of the first input, e.g. Split.
    """

    def type_infer_output(self, ctxt: NetworkContext, node: gs.Node, op_repr: OperatorRepresentation) -> NetworkContext:
        # declares a single output type and broadcasts it over all outputs
        # number of outputs is graph-dependent
        declared_output_types = self.output_types
        self.output_types = [declared_output_types[0]] * len(node.outputs)
        try:
            return super().type_infer_output(ctxt, node, op_repr)
        finally:
            self.output_types = declared_output_types

    def _infer_num_levels(self, inputs: list[VariableBuffer], op_repr: OperatorRepresentation) -> list[int] | None:
        return [inputs[0].n_levels] * op_repr['num_outputs']

    def _infer_signedness(self, inputs: list[VariableBuffer], op_repr: OperatorRepresentation) -> list[bool] | None:
        return [bool(inputs[0]._signed)] * op_repr['num_outputs']


class FloatConcatChecker(SignPropTypeChecker):

    def _infer_num_levels(self, inputs, op_repr):
        return None

    def _infer_signedness(self, inputs, op_repr):
        return None
