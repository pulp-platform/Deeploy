# SPDX-FileCopyrightText: 2024 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import onnx_graphsurgeon as gs

from deeploy import ConstantBuffer, NetworkContext, NodeParser
from deeploy.reference.parsers.quantization import RQSParserInterface


class MatMulParser(NodeParser):

    def __init__(self, no_bias_hoisting = True):
        super().__init__()
        self.no_bias_hoisting = no_bias_hoisting

    def parse_node(self, node: gs.Node) -> bool:

        if not all([len(node.inputs) >= 2, len(node.outputs) == 1]):
            return False

        # Assign GEMM-like attributes to be able to reuse same kernel binding
        self.op_repr['alpha'] = 1
        self.op_repr['beta'] = 1
        self.op_repr['transB'] = 0
        self.op_repr['transA'] = 0

        return True

    def parse_node_ctxt(self,
                        ctxt: NetworkContext,
                        node: gs.Node,
                        channels_first: bool = True) -> tuple[NetworkContext, bool]:

        inputs = ['A', 'B']
        outputs = ['data_out']

        for idx, input_node in enumerate(node.inputs):
            if idx < len(inputs):
                self.op_repr[inputs[idx]] = ctxt.lookup(input_node.name).name
        for idx, output_node in enumerate(node.outputs):
            self.op_repr[outputs[idx]] = ctxt.lookup(output_node.name).name

        # Store the input and output shapes in the operator representation
        self.op_repr['size'] = np.prod(ctxt.lookup(node.inputs[0].name).shape)
        self.op_repr['A_shape'] = ctxt.lookup(node.inputs[0].name).shape
        self.op_repr['B_shape'] = ctxt.lookup(node.inputs[1].name).shape
        self.op_repr['data_out_shape'] = ctxt.lookup(node.outputs[0].name).shape

        # Store the matrix dimensions in the operator representation
        self.op_repr['M'] = ctxt.lookup(node.inputs[0].name).shape[(-2 + self.op_repr['transA'])]
        self.op_repr['N'] = ctxt.lookup(node.inputs[0].name).shape[(-1 - self.op_repr['transA'])]
        self.op_repr['O'] = ctxt.lookup(node.inputs[1].name).shape[(-1 - self.op_repr['transB'])]

        # SCHEREMO: Assert that reduction dimension is the same on both matrices
        if self.op_repr['N'] != ctxt.lookup(node.inputs[1].name).shape[-2 + self.op_repr['transB']]:
            return ctxt, False

        # Check if the batch dimensions are compatible
        self.op_repr['batch_A'] = np.prod(ctxt.lookup(node.inputs[0].name).shape[:-2])
        self.op_repr['batch_B'] = np.prod(ctxt.lookup(node.inputs[1].name).shape[:-2])

        self.op_repr['batch'] = max(self.op_repr['batch_A'], self.op_repr['batch_B'])

        assert (self.op_repr["batch_A"] == self.op_repr["batch_B"]) or (self.op_repr["batch_A"] == 1) or (
            self.op_repr["batch_B"] == 1
        ), "Incompatible dimensions for input matrices. Broadcasting not yet supported for dimensions larger than 1 on one of the inputs, or equal dimensions between the 2."

        # Create flags for same dimension between each input matrix and the final batch dimension
        self.op_repr['A_batched'] = (self.op_repr['batch'] == np.prod(ctxt.lookup(node.inputs[0].name).shape[:-2]))
        self.op_repr['W_batched'] = self.op_repr['B_batched'] = (self.op_repr['batch'] == np.prod(
            ctxt.lookup(node.inputs[1].name).shape[:-2]))

        return ctxt, True


class RQMatMulParser(MatMulParser, RQSParserInterface):

    def parse_node(self, node: gs.Node) -> bool:
        if not RQSParserInterface.parse_node(self, node):
            return False

        if not MatMulParser.parse_node(self, node):
            return False

        return all([len(node.inputs) == 4, len(node.outputs) == 1])

    def parse_node_ctxt(self,
                        ctxt: NetworkContext,
                        node: gs.Node,
                        channels_first: bool = True) -> tuple[NetworkContext, bool]:

        new_ctxt, ret = super().parse_node_ctxt(ctxt, node, channels_first)

        if not ret:
            return new_ctxt, False

        inputs = ['A', 'B', 'add', 'mul']
        outputs = ['data_out']

        for idx, input_node in enumerate(node.inputs):
            self.op_repr[inputs[idx]] = new_ctxt.lookup(input_node.name).name
        for idx, output_node in enumerate(node.outputs):
            self.op_repr[outputs[idx]] = new_ctxt.lookup(output_node.name).name

        return new_ctxt, True


# This parser combines Matmul nodes and GEMM nodes to the more general GEMM nodes
class GEMMParser(MatMulParser):

    def parse_node(self, node: gs.Node) -> bool:

        if not all([
                len(node.inputs) >= 2,
                len(node.outputs) == 1,
        ]):
            return False

        self.op_repr['alpha'] = node.attrs.get('alpha', 1)
        self.op_repr['beta'] = node.attrs.get('beta', 1)
        self.op_repr['transA'] = node.attrs.get('transA', 0)
        self.op_repr['transB'] = node.attrs.get('transB', 0)

        if len(node.inputs) == 2 and not self.no_bias_hoisting:
            c = gs.Constant(f"{node.name}_C", np.zeros((1,)))
            node.inputs.append(c)

        return True

    def parse_node_ctxt(self,
                        ctxt: NetworkContext,
                        node: gs.Node,
                        channels_first: bool = True) -> tuple[NetworkContext, bool]:

        new_ctxt, ret = super().parse_node_ctxt(ctxt, node, channels_first)

        if not ret:
            return new_ctxt, False

        # We are a true GEMM
        inputs = ['A', 'B']
        outputs = ['data_out']

        for idx, input_node in enumerate(node.inputs):
            if idx < len(inputs):
                self.op_repr[inputs[idx]] = new_ctxt.lookup(input_node.name).name
        for idx, output_node in enumerate(node.outputs):
            self.op_repr[outputs[idx]] = new_ctxt.lookup(output_node.name).name

        if len(node.inputs) == 3:
            # Compute bias name and shape if present in the inputs
            self.op_repr['C'] = new_ctxt.lookup(node.inputs[2].name).name
            self.op_repr['C_shape'] = new_ctxt.lookup(node.inputs[2].name).shape

            # Create flag for same dimension between bias matrix and the
            # final batch dimension
            self.op_repr['C_batched'] = (self.op_repr['batch'] == np.prod(
                new_ctxt.lookup(node.inputs[2].name).shape[:-2]))

        self.op_repr['size'] = np.prod(new_ctxt.lookup(node.inputs[0].name).shape)

        return new_ctxt, True


class RQGEMMParser(GEMMParser, RQSParserInterface):

    def parse_node(self, node: gs.Node) -> bool:
        if not RQSParserInterface.parse_node(self, node):
            return False

        if not GEMMParser.parse_node(self, node):
            return False

        return all([len(node.inputs) == 5, len(node.outputs) == 1])

    def parse_node_ctxt(self,
                        ctxt: NetworkContext,
                        node: gs.Node,
                        channels_first: bool = True) -> tuple[NetworkContext, bool]:

        new_ctxt, ret = super().parse_node_ctxt(ctxt, node, channels_first)

        if not ret:
            return new_ctxt, False

        # We are a true GEMM
        inputs = ['A', 'B', 'C', 'add', 'mul']
        outputs = ['data_out']

        for idx, input_node in enumerate(node.inputs):
            if idx < len(inputs):
                self.op_repr[inputs[idx]] = new_ctxt.lookup(input_node.name).name
        for idx, output_node in enumerate(node.outputs):
            self.op_repr[outputs[idx]] = new_ctxt.lookup(output_node.name).name

        if len(node.inputs) == 5:
            self.op_repr['C'] = new_ctxt.lookup(node.inputs[2].name).name
        elif not self.no_bias_hoisting:
            values = np.zeros((1))
            zero_tensor = gs.Constant(f'{node.name}_C_Tensor', values = values)
            new_ctxt.hoist_constant(zero_tensor)
            self.op_repr['C'] = f'{node.name}_C_Tensor'

        return new_ctxt, True


class GenericGEMMParser(GEMMParser):

    def __init__(self, no_bias_hoisting = False):
        super().__init__(no_bias_hoisting)

    def parse_node_ctxt(self,
                        ctxt: NetworkContext,
                        node: gs.Node,
                        channels_first: bool = True) -> tuple[NetworkContext, bool]:

        new_ctxt, ret = super().parse_node_ctxt(ctxt, node, channels_first)
        if not ret:
            return ctxt, False

        # Try to scale A offline if possible, else fail
        if not self.op_repr['alpha'].is_integer():
            name_a = self.op_repr['A']
            if not (new_ctxt.is_global(name_a) and isinstance(new_ctxt.lookup(name_a), ConstantBuffer)):
                return new_ctxt, False
            a = new_ctxt.lookup(name_a)
            np_a = np.asarray(a.values).reshape(a.shape)
            new_a = np_a * self.op_repr['alpha']
            new_ctxt.global_objects[name_a].values = new_a
            self.op_repr['alpha'] = 1.0

        # Try to scale C offline if possible, else fail
        if not self.op_repr['beta'].is_integer():
            name_c = self.op_repr.get('C')
            if not (name_c is not None and new_ctxt.is_global(name_c)
                    and isinstance(new_ctxt.lookup(name_c), ConstantBuffer)):
                return new_ctxt, False
            c = new_ctxt.lookup(name_c)
            np_c = np.asarray(c.values).reshape(c.shape)
            new_c = np_c * self.op_repr['beta']
            new_ctxt.global_objects[name_c].values = new_c
            self.op_repr['beta'] = 1.0

        self.op_repr['alpha'] = int(self.op_repr['alpha'])
        self.op_repr['beta'] = int(self.op_repr['beta'])
        return new_ctxt, True
