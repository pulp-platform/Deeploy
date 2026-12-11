# SPDX-FileCopyrightText: 2023 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

import onnx_graphsurgeon as gs

from deeploy.data_types.abstract import IntegerImmediate
from deeploy.ir.context import ConstantBuffer, NetworkContext, OperatorRepresentation, VariableBuffer
from deeploy.ir.nodes import NodeTypeChecker
from deeploy.logging import DEFAULT_LOGGER as log


class SignPropTypeChecker(NodeTypeChecker):

    def _infer_num_levels(self, inputs: list[VariableBuffer], op_repr: OperatorRepresentation) -> list[int] | None:
        return None

    def _infer_signedness(self, inputs: list[VariableBuffer], op_repr: OperatorRepresentation) -> list[int] | None:
        return None

    def type_infer_global_ctxt(self, ctxt: NetworkContext, node: gs.Node) -> NetworkContext:
        ctxt = super().type_infer_global_ctxt(ctxt, node)

        for input_node, _type in zip(node.inputs, self.input_types):
            if isinstance(ctxt.lookup(input_node.name), ConstantBuffer):
                reference = ctxt.lookup(input_node.name)

                # Absent optional input: zero-sized placeholder, nothing to infer
                if reference.values.size == 0:
                    continue

                if not _type.referenced_type.check_promotion(reference.values):
                    raise Exception(f"Can't cast {reference} to {_type}!")

                reference.n_levels = reference.values.max() - reference.values.min()
                reference._signed = _type.referenced_type.type_min < 0

        return ctxt

    def type_infer_output(self, ctxt: NetworkContext, node: gs.Node, op_repr: OperatorRepresentation) -> NetworkContext:
        ctxt = super().type_infer_output(ctxt, node, op_repr)

        inputs = [ctxt.lookup(input_node.name) for input_node in node.inputs]
        outputs = [ctxt.lookup(output_node.name) for output_node in node.outputs]

        sign_prop = all([hasattr(_input, "_signed") and hasattr(_input, "n_levels") for _input in inputs])

        if sign_prop:
            n_levels = self._infer_num_levels(inputs, op_repr)
            signedness = self._infer_signedness(inputs, op_repr)

            if n_levels is None or signedness is None:
                return ctxt
            for obj, n_level, sign in zip(outputs, n_levels, signedness):
                obj.n_levels = n_level
                obj._signed = sign

                if issubclass(obj._type.referenced_type, IntegerImmediate) and not obj._type.fits_num_levels(n_level):
                    log.warning(
                        f"{obj.name} has {n_level} levels, but {obj._type.referenced_type.type_name} only supports {obj._type.referenced_type.n_levels} levels."
                    )

        return ctxt
