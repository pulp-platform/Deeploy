# SPDX-FileCopyrightText: 2024 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

import onnx_graphsurgeon as gs

from deeploy.deeploy_types import DeploymentEngine, NodeMapper
from deeploy.targets.generic.layers import ConvLayer
from deeploy.targets.neureka.parsers import NeurekaDenseConv2DParser, NeurekaDWConv2DParser, NeurekaPWConv2DParser, \
    NeurekaRQSDenseConv2DParser, NeurekaRQSDWConv2DParser, NeurekaRQSPWConv2DParser
from deeploy.targets.neureka.tiler import neureka_dense_conv2d_tiling_ready_bindings, \
    neureka_dw_conv2d_tiling_ready_bindings, neureka_pw_conv2d_tiling_ready_bindings, \
    neureka_rqs_dense_conv2d_tiling_ready_bindings, neureka_rqs_dw_conv2d_tiling_ready_bindings, \
    neureka_rqs_pw_conv2d_tiling_ready_bindings
from deeploy.targets.pulpopen.layers import PULPRQSConvLayer

neureka_rqnt_pw_conv2d_mapper = NodeMapper(NeurekaRQSPWConv2DParser(), neureka_rqs_pw_conv2d_tiling_ready_bindings)
neureka_pw_conv2d_mapper = NodeMapper(NeurekaPWConv2DParser(), neureka_pw_conv2d_tiling_ready_bindings)

neureka_rqnt_dw_conv2d_mapper = NodeMapper(NeurekaRQSDWConv2DParser(), neureka_rqs_dw_conv2d_tiling_ready_bindings)
neureka_dw_conv2d_mapper = NodeMapper(NeurekaDWConv2DParser(), neureka_dw_conv2d_tiling_ready_bindings)

neureka_rqnt_dense_conv2d_mapper = NodeMapper(NeurekaRQSDenseConv2DParser(),
                                              neureka_rqs_dense_conv2d_tiling_ready_bindings)
neureka_dense_conv2d_mapper = NodeMapper(NeurekaDenseConv2DParser(), neureka_dense_conv2d_tiling_ready_bindings)

neureka_mapping = {
    'RequantizedConv':
        PULPRQSConvLayer(
            [neureka_rqnt_pw_conv2d_mapper, neureka_rqnt_dw_conv2d_mapper, neureka_rqnt_dense_conv2d_mapper]),
    'Conv':
        ConvLayer([neureka_pw_conv2d_mapper, neureka_dw_conv2d_mapper, neureka_dense_conv2d_mapper]),
}

_include_list = [
    "pulp_nnx_neureka.h", "pulp_nnx_util.h", "neureka_siracusa_bsp.h", "neureka.h", "neureka_task.h", "neureka_gvsoc.h"
]

_neureka_init_code = r"""
neureka_siracusa_conf_t conf = {.max_stall = 8};
neureka_nnx_init(neureka_siracusa_get_dev(), &conf);
// neureka_gvsoc_log_activate(neureka_siracusa_get_dev(), NEUREKA_GVSOC_LOG_LEVEL_ALL, NEUREKA_GVSOC_LOG_FORMAT_HEXADECIMAL);
"""


class NeurekaEngine(DeploymentEngine):

    def __init__(self,
                 name: str,
                 mapping = neureka_mapping,
                 init_code: str = _neureka_init_code,
                 include_list: list[str] = _include_list,
                 enable_strides: bool = False) -> None:
        super().__init__(name, mapping, init_code, include_list)

        self.enable_strides = enable_strides

    @staticmethod
    def _is_supported_conv_node(node: gs.Node) -> bool:
        # Common N-EUREKA preconditions for all convolution flavors. Keep this
        # structural: engine coloring runs before Deeploy has reliable type info.
        return node.op in ["Conv", "RequantizedConv"] and \
            len(node.inputs) > 1 and \
            isinstance(node.inputs[1], gs.Constant) and \
            node.attrs.get('dilations') == [1, 1]

    def _has_supported_strides(self, node: gs.Node) -> bool:
        # Strided convolutions are opt-in because not every N-EUREKA setup enables
        # them, while unit strides are always supported.
        return node.attrs.get('strides') == [1, 1] or self.enable_strides

    def is_dense_conv(self, node) -> bool:
        return self._is_supported_conv_node(node) and \
            node.attrs.get('kernel_shape') == [3, 3] and \
            node.attrs.get('group', 1) == 1 and \
            self._has_supported_strides(node)

    def is_pw_conv(self, node) -> bool:
        return self._is_supported_conv_node(node) and \
            node.attrs.get('kernel_shape') == [1, 1] and \
            self._has_supported_strides(node)

    def is_dw_conv(self, node) -> bool:
        return self._is_supported_conv_node(node) and \
            node.attrs.get('kernel_shape') == [3, 3] and \
            node.attrs.get('group', 1) != 1 and \
            self._has_supported_strides(node)

    def can_execute(self, node: gs.Node) -> bool:
        return self.is_pw_conv(node) or self.is_dw_conv(node) or self.is_dense_conv(node)
