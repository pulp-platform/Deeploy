# SPDX-FileCopyrightText: 2024 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

import math

import numpy as np
import onnx_graphsurgeon as gs

from deeploy import NetworkContext, NodeParser
from deeploy.logging import DEFAULT_LOGGER as log
from deeploy.reference.parsers.quantization import RQSParserInterface


class AddParser(NodeParser):

    def parse_node(self, node: gs.Node) -> bool:
        return all([len(node.inputs) == 2, len(node.outputs) == 1])

    def parse_node_ctxt(self,
                        ctxt: NetworkContext,
                        node: gs.Node,
                        channels_first: bool = True) -> tuple[NetworkContext, bool]:
        data_in_1 = ctxt.lookup(node.inputs[0].name)
        data_in_2 = ctxt.lookup(node.inputs[1].name)
        data_out = ctxt.lookup(node.outputs[0].name)

        self.op_repr['data_in_1'] = data_in_1.name
        self.op_repr['data_in_2'] = data_in_2.name
        self.op_repr['data_out'] = data_out.name
        self.op_repr['size'] = np.prod(data_out.shape)

        return ctxt, True


class SubParser(AddParser):
    pass


class MulParser(NodeParser):

    def parse_node(self, node: gs.Node) -> bool:

        return all([len(node.inputs) == 2, len(node.outputs) == 1])

    def parse_node_ctxt(self,
                        ctxt: NetworkContext,
                        node: gs.Node,
                        channels_first: bool = True) -> tuple[NetworkContext, bool]:

        # The Mul kernels compute C[i] = A[i] * B[i] or, when
        # sizeB == 1, C[i] = A[i] * B[0], for i < size. They must never
        # index an operand beyond the elements it stores, so only these
        # patterns are accepted:
        #   - both inputs have as many elements as the output
        #     (element-wise);
        #   - one input has a single element. Mul is commutative, so a
        #     single-element A is swapped into B.
        # MulLayer.compute_shapes keeps the real shape of any other
        # non-constant operand, which is rejected here.
        a = ctxt.lookup(node.inputs[0].name)
        b = ctxt.lookup(node.inputs[1].name)
        c = ctxt.lookup(node.outputs[0].name)

        size = int(np.prod(c.shape))
        size_a = int(np.prod(a.shape))
        size_b = int(np.prod(b.shape))

        if size == 0:
            log.warning(f"Mul node '{node.name}': zero-size output {tuple(c.shape)} is not supported")
            return ctxt, False

        if size_a == 1 and size_b == size and size > 1:
            a, b = b, a
            size_a, size_b = size_b, size_a

        if size_a != size or size_b not in (size, 1):
            log.warning(f"Mul node '{node.name}': cannot broadcast input shapes {tuple(a.shape)} and {tuple(b.shape)} "
                        f"to output shape {tuple(c.shape)}. Only equal-size inputs or a single-element input are "
                        f"supported, other non-constant broadcasts are not")
            return ctxt, False

        self.op_repr['A'] = a.name
        self.op_repr['B'] = b.name
        self.op_repr['C'] = c.name
        self.op_repr['size'] = size
        self.op_repr['sizeB'] = size_b

        return ctxt, True


class IntegerDivParser(NodeParser):

    def parse_node(self, node: gs.Node) -> bool:

        if not all([
                len(node.inputs) >= 2,
                len(node.outputs) == 1,
                'Delta' in node.attrs,
                'eps' in node.attrs,
                'eta' in node.attrs,
        ]):
            return False

        self.op_repr['Delta'] = node.attrs['Delta']
        self.op_repr['eps'] = node.attrs['eps']
        self.op_repr['eta'] = node.attrs['eta']

        return True

    def parse_node_ctxt(self,
                        ctxt: NetworkContext,
                        node: gs.Node,
                        channels_first: bool = True) -> tuple[NetworkContext, bool]:

        inputs = ["A", "B"]
        outputs = ["C"]
        for idx, input_node in enumerate(node.inputs):
            if idx < len(inputs):
                self.op_repr[inputs[idx]] = ctxt.lookup(input_node.name).name
        for idx, output_node in enumerate(node.outputs):
            self.op_repr[outputs[idx]] = ctxt.lookup(output_node.name).name

        self.op_repr['sizeA'] = np.prod(ctxt.lookup(self.op_repr['A']).shape)
        self.op_repr['sizeB'] = np.prod(ctxt.lookup(self.op_repr['B']).shape)

        for idx, (a, b) in enumerate(zip(ctxt.lookup(self.op_repr['A']).shape, ctxt.lookup(self.op_repr['B']).shape)):
            if a != b:
                self.op_repr['nomStep'] = np.prod(ctxt.lookup(self.op_repr['A']).shape[idx:])
                self.op_repr['denomStep'] = np.prod(ctxt.lookup(self.op_repr['B']).shape[idx:])
                break

        return ctxt, True


class PowParser(NodeParser):

    def parse_node(self, node: gs.Node) -> bool:
        return node.op == 'Pow' and len(node.inputs) == 2 and len(node.outputs) == 1

    def parse_node_ctxt(self,
                        ctxt: NetworkContext,
                        node: gs.Node,
                        channels_first: bool = True) -> tuple[NetworkContext, bool]:

        # Lookup both inputs (data and exponent)
        data_in = ctxt.lookup(node.inputs[0].name)
        exponent_tensor = ctxt.lookup(node.inputs[1].name)
        data_out = ctxt.lookup(node.outputs[0].name)

        self.op_repr['data_in'] = data_in.name
        self.op_repr['exponent'] = exponent_tensor.name
        self.op_repr['data_out'] = data_out.name
        self.op_repr['size'] = int(np.prod(data_in.shape))

        return ctxt, True


class DivParser(NodeParser):

    def parse_node(self, node: gs.Node) -> bool:

        return all([len(node.inputs) == 2, len(node.outputs) == 1])

    def parse_node_ctxt(self,
                        ctxt: NetworkContext,
                        node: gs.Node,
                        channels_first: bool = True) -> tuple[NetworkContext, bool]:

        inputs = ["A", "B"]
        outputs = ["C"]
        for idx, input_node in enumerate(node.inputs):
            if idx < len(inputs):
                self.op_repr[inputs[idx]] = ctxt.lookup(input_node.name).name
        for idx, output_node in enumerate(node.outputs):
            self.op_repr[outputs[idx]] = ctxt.lookup(output_node.name).name

        self.op_repr['size'] = np.prod(ctxt.lookup(self.op_repr['A']).shape)

        return ctxt, True


class RQIntegerDivParser(IntegerDivParser, RQSParserInterface):

    def parse_node(self, node: gs.Node) -> bool:

        if not RQSParserInterface.parse_node(self, node):
            return False

        if not IntegerDivParser.parse_node(self, node):
            return False

        return len(node.inputs) == 5

    def parse_node_ctxt(self,
                        ctxt: NetworkContext,
                        node: gs.Node,
                        channels_first: bool = True) -> tuple[NetworkContext, bool]:
        new_ctxt, ret = super().parse_node_ctxt(ctxt, node, channels_first)
        if not ret:
            return new_ctxt, False

        inputs = ["A", "B", "requant_mul", "requant_add", "requant_div"]
        outputs = ["C"]
        for idx, input_node in enumerate(node.inputs):
            self.op_repr[inputs[idx]] = new_ctxt.lookup(input_node.name).name
        for idx, output_node in enumerate(node.outputs):
            self.op_repr[outputs[idx]] = new_ctxt.lookup(output_node.name).name

        return new_ctxt, True


class RQAddParser(AddParser):

    def parse_node(self, node: gs.Node) -> bool:

        if not super().parse_node(node):
            return False

        if not all([
                'rqs1_mul' in node.attrs,
                'rqs1_add' in node.attrs,
                'rqs1_div' in node.attrs,
                'rqs1_signed' in node.attrs,
                any(['rqs1_n_levels' in node.attrs, 'rqs1_n_levels_out' in node.attrs]),
                'rqs2_mul' in node.attrs,
                'rqs2_add' in node.attrs,
                'rqs2_div' in node.attrs,
                'rqs2_signed' in node.attrs,
                any(['rqs2_n_levels' in node.attrs, 'rqs2_n_levels_out' in node.attrs]),
                'rqsOut_mul' in node.attrs,
                'rqsOut_add' in node.attrs,
                'rqsOut_div' in node.attrs,
                'rqsOut_signed' in node.attrs,
                any(['rqsOut_n_levels' in node.attrs, 'rqsOut_n_levels_out' in node.attrs]),
        ]):
            return False

        if 'rqs1_n_levels' in node.attrs:
            self.op_repr['rqs1_n_levels'] = int(node.attrs['rqs1_n_levels'].values.item())
        else:
            self.op_repr['rqs1_n_levels'] = int(node.attrs['rqs1_n_levels_out'].values.item())
        self.op_repr['rqs1_mul'] = int(self._unpack_const(node.attrs['rqs1_mul']))
        self.op_repr['rqs1_add'] = int(self._unpack_const(node.attrs['rqs1_add']))
        self.op_repr['rqs1_signed'] = int(node.attrs['rqs1_signed'].values.item())
        self.op_repr['rqs1_log2D'] = int(math.log2(node.attrs['rqs1_div'].values))

        if 'rqs2_n_levels' in node.attrs:
            self.op_repr['rqs2_n_levels'] = int(node.attrs['rqs2_n_levels'].values.item())
        else:
            self.op_repr['rqs2_n_levels'] = int(node.attrs['rqs2_n_levels_out'].values.item())
        self.op_repr['rqs2_mul'] = int(self._unpack_const(node.attrs['rqs2_mul']))
        self.op_repr['rqs2_add'] = int(self._unpack_const(node.attrs['rqs2_add']))
        self.op_repr['rqs2_signed'] = int(node.attrs['rqs2_signed'].values.item())
        self.op_repr['rqs2_log2D'] = int(math.log2(node.attrs['rqs2_div'].values))

        if 'rqsOut_n_levels' in node.attrs:
            self.op_repr['rqsOut_n_levels'] = int(node.attrs['rqsOut_n_levels'].values.item())
        else:
            self.op_repr['rqsOut_n_levels'] = int(node.attrs['rqsOut_n_levels_out'].values.item())
        self.op_repr['rqsOut_mul'] = int(self._unpack_const(node.attrs['rqsOut_mul']))
        self.op_repr['rqsOut_add'] = int(self._unpack_const(node.attrs['rqsOut_add']))
        self.op_repr['rqsOut_signed'] = int(node.attrs['rqsOut_signed'].values.item())
        self.op_repr['rqsOut_log2D'] = int(math.log2(node.attrs['rqsOut_div'].values))

        return True
