# SPDX-FileCopyrightText: 2024 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import onnx_graphsurgeon as gs

from deeploy.deeploy_types import NetworkContext
from deeploy.targets.generic.parsers import AddParser, DivParser, GEMMParser, MulParser, RQGEMMParser, \
    iHardswishParser, iRMSNormParser


class SnitchGEMMParser(GEMMParser):

    def parse_node(self, node: gs.Node) -> bool:
        ret = super().parse_node(node)

        if not ret:
            return False

        if not all([
                self.op_repr['transA'] == 0,
        ]):
            return False

        return True

    def parse_node_ctxt(self,
                        ctxt: NetworkContext,
                        node: gs.Node,
                        channels_first: bool = True) -> tuple[NetworkContext, bool]:
        new_ctxt, ret = super().parse_node_ctxt(ctxt, node, channels_first)

        if not ret:
            return ctxt, False

        if not all([
                self.op_repr['batch'] == 1,
        ]):
            return ctxt, False

        return new_ctxt, True


class SnitchRQGEMMParser(RQGEMMParser):

    def parse_node(self, node: gs.Node) -> bool:
        ret = super().parse_node(node)

        if not ret:
            return False

        if not all([
                self.op_repr['transA'] == 0,
        ]):
            return False

        return True

    def parse_node_ctxt(self,
                        ctxt: NetworkContext,
                        node: gs.Node,
                        channels_first: bool = True) -> tuple[NetworkContext, bool]:
        new_ctxt, ret = super().parse_node_ctxt(ctxt, node, channels_first)

        if not ret:
            return ctxt, False

        if not all([
                self.op_repr['batch'] == 1,
        ]):
            return ctxt, False

        return new_ctxt, True


class SnitchRMSNormParser(iRMSNormParser):
    """FP32 RMSNorm parser. Inherits parse_node_ctxt from iRMSNormParser."""

    def parse_node(self, node: gs.Node) -> bool:
        if node.op != 'RMSNorm':
            return False
        if len(node.inputs) != 2 or len(node.outputs) != 1:
            return False

        eps = node.attrs.get('eps', node.attrs.get('epsilon', 1e-6))
        self.op_repr['eps'] = f"{float(eps):.10e}f"

        stash_type = node.attrs.get('stash_type', 1)
        if stash_type != 1:
            raise ValueError(f"RMSNorm: only stash_type=1 (FP32) is supported, got {stash_type}")

        return True


class SnitchHardSwishParser(iHardswishParser):
    """FP32 HardSwish parser. Inherits parse_node_ctxt from iHardswishParser."""

    def parse_node(self, node: gs.Node) -> bool:
        if node.op != 'HardSwish':
            return False
        if len(node.inputs) != 1 or len(node.outputs) != 1:
            return False
        return True


class _ScalarElementwiseMixin:
    """Shared parsing for FP32 Add/Div/Mul on Snitch.

    The kernels (Add_fp32/Div_fp32/Mul_fp32) only support equal-shape element-wise
    operation or a scalar second operand (they read input2[0]); there is no
    broadcasting kernel. Reject any genuine broadcast so unsupported shapes
    fail to bind instead of generating out-of-bounds reads.
    """

    def parse_node_ctxt(self,
                        ctxt: NetworkContext,
                        node: gs.Node,
                        channels_first: bool = True) -> tuple[NetworkContext, bool]:
        ctxt, ret = super().parse_node_ctxt(ctxt, node, channels_first)
        if not ret:
            return ctxt, False

        shape1 = list(ctxt.lookup(node.inputs[0].name).shape)
        shape2 = list(ctxt.lookup(node.inputs[1].name).shape)

        second_is_scalar = (np.prod(shape2) == 1)
        if shape1 != shape2 and not second_is_scalar:
            return ctxt, False

        self.op_repr['size'] = int(np.prod(shape1))
        self.op_repr['is_scalar'] = second_is_scalar

        return ctxt, True


class SnitchAddParser(_ScalarElementwiseMixin, AddParser):
    pass


class SnitchDivParser(_ScalarElementwiseMixin, DivParser):
    pass


class SnitchMulParser(_ScalarElementwiseMixin, MulParser):
    pass
