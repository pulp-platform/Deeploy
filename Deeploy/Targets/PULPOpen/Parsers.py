# SPDX-FileCopyrightText: 2023 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

import math

import onnx_graphsurgeon as gs

from Deeploy.CommonExtensions.OptimizationPasses.TopologyOptimizationPasses.LoweringOptimizationPasses import \
    is_pulp_pointwise, is_pulp_stem_conv
from Deeploy.DeeployTypes import NetworkContext
from Deeploy.Targets.Generic.Parsers import Conv2DParser, ConvTranspose2DParser, GEMMParser, ReduceMeanParser, \
    RQSConv1DParser, RQSConv2DParser, RQSParserInterface


class PULPConv2DParser(RQSConv2DParser):

    def __init__(self, no_bias_hoisting = True):
        super().__init__(no_bias_hoisting)

    def parse_node(self, node: gs.Node) -> (bool):

        well_formed = super().parse_node(node)
        if well_formed:
            ret = all([
                # Make sure padding is square
                self.op_repr['group'] == 1,
                self.op_repr['pads'][0] == self.op_repr['pads'][2],
                self.op_repr['pads'][1] == self.op_repr['pads'][3],
                self.op_repr['pads'][0] == self.op_repr['pads'][1],
                len(node.inputs) == 4,
                'shift' in node.attrs,
            ])

            self.op_repr['dim_kernel_x'] = int(self.op_repr['kernel_shape'][0])
            self.op_repr['dim_kernel_y'] = int(self.op_repr['kernel_shape'][1])
            self.op_repr['dilation_x'] = int(self.op_repr['dilations'][0])
            self.op_repr['dilation_y'] = int(self.op_repr['dilations'][1])
            self.op_repr['padding_y_top'] = int(self.op_repr['pads'][0])
            self.op_repr['padding_x_left'] = int(self.op_repr['pads'][1])
            self.op_repr['padding_y_bottom'] = int(self.op_repr['pads'][2])
            self.op_repr['padding_x_right'] = int(self.op_repr['pads'][3])
            self.op_repr['stride_x'] = int(self.op_repr['strides'][0])
            self.op_repr['stride_y'] = int(self.op_repr['strides'][1])

            return ret
        return False

    def parse_node_ctxt(self,
                        ctxt: NetworkContext,
                        node: gs.Node,
                        channels_first: bool = True) -> tuple[NetworkContext, bool]:

        new_ctxt, ret = super().parse_node_ctxt(ctxt, node, channels_first)

        if ret:
            inputs = ['data_in', 'weight', 'mul', 'add']
            for idx, input_node in enumerate(node.inputs):
                self.op_repr[inputs[idx]] = ctxt.lookup(input_node.name).name

            return new_ctxt, True

        return ctxt, False


class PULPPWConv2DParser(PULPConv2DParser):
    """Gate for the channels-first-output pointwise kernel.

    Rejecting here is the safety net: anything this turns down falls through to
    PULPConv2DParser, which keeps the channels-last output and its transpose.
    The predicate has to match is_pulp_pointwise, which the lowering pass used to
    decide whether to emit that transpose at all.
    """

    def parse_node(self, node: gs.Node) -> (bool):
        if not is_pulp_pointwise(node):
            return False
        if not super().parse_node(node):
            return False
        self.op_repr['channels_first_output'] = True
        return True

    def parse_node_ctxt(self,
                        ctxt: NetworkContext,
                        node: gs.Node,
                        channels_first: bool = True) -> tuple[NetworkContext, bool]:

        new_ctxt, ret = super().parse_node_ctxt(ctxt, node, channels_first)

        if ret:
            # the base parser read the output as channels-last
            data_out = new_ctxt.lookup(self.op_repr['data_out'])
            self.op_repr['ch_im_out'] = data_out.shape[1]
            self.op_repr['dim_im_out_x'] = data_out.shape[2]
            self.op_repr['dim_im_out_y'] = data_out.shape[3]

        return new_ctxt, ret


class PULPStemConv2DParser(PULPConv2DParser):
    """Gate for the channels-first stem kernel; matches is_pulp_stem_conv, which the
    lowering pass used to leave this node's layout alone."""

    def parse_node(self, node: gs.Node) -> (bool):
        if not is_pulp_stem_conv(node):
            return False
        if not super().parse_node(node):
            return False
        self.op_repr['channels_first_output'] = True
        return True

    def parse_node_ctxt(self,
                        ctxt: NetworkContext,
                        node: gs.Node,
                        channels_first: bool = True) -> tuple[NetworkContext, bool]:
        # both sides of this node kept the channels-first order
        return super().parse_node_ctxt(ctxt, node, True)


class PULPFPConv2DParser(Conv2DParser):

    def __init__(self, no_bias_hoisting = True):
        super().__init__(no_bias_hoisting)

    def parse_node(self, node: gs.Node) -> (bool):

        well_formed = super().parse_node(node)
        if well_formed:
            ret = all([
                # Current PULP kernel only supports grouping of 1
                self.op_repr['group'] == 1,

                # Make sure padding is square
                self.op_repr['pads'][0] == self.op_repr['pads'][2],
                self.op_repr['pads'][1] == self.op_repr['pads'][3],
                self.op_repr['pads'][0] == self.op_repr['pads'][1],

                # Check number of inputs
                # 2 inputs if no bias, 3 if layer has bias
                len(node.inputs) in [2, 3],
            ])

            # Extract additional attributes
            self.op_repr['padding_y_top'] = int(self.op_repr['pads'][0])
            self.op_repr['padding_x_left'] = int(self.op_repr['pads'][1])
            self.op_repr['padding_y_bottom'] = int(self.op_repr['pads'][2])
            self.op_repr['padding_x_right'] = int(self.op_repr['pads'][3])

            return ret
        return False

    def parse_node_ctxt(self,
                        ctxt: NetworkContext,
                        node: gs.Node,
                        channels_first: bool = True) -> tuple[NetworkContext, bool]:

        new_ctxt, ret = super().parse_node_ctxt(ctxt, node, channels_first)

        if ret:
            # Set inputs names
            inputs = ['data_in', 'weight']

            # Handle bias, if present
            if len(node.inputs) == 2:
                self.op_repr["has_bias"] = "false"
                self.op_repr["bias"] = "NULL"
            else:
                inputs.append("bias")
                self.op_repr["has_bias"] = "true"

            for idx, input_node in enumerate(node.inputs):
                self.op_repr[inputs[idx]] = ctxt.lookup(input_node.name).name

            return new_ctxt, True

        return ctxt, False


class PULPFPDWConv2DParser(Conv2DParser):

    def __init__(self, no_bias_hoisting = True):
        super().__init__(no_bias_hoisting)

    def parse_node(self, node: gs.Node) -> (bool):
        # Parse root conv 2D information
        well_formed = super().parse_node(node)

        if well_formed:
            # Check if the node is a depthwise convolution
            ret = all([
                # Make sure padding is square
                self.op_repr['pads'][0] == self.op_repr['pads'][2],
                self.op_repr['pads'][1] == self.op_repr['pads'][3],
                self.op_repr['pads'][0] == self.op_repr['pads'][1],

                # Check number of inputs
                # 2 inputs if no bias, 3 if layer has bias
                len(node.inputs) in [2, 3],
            ])

            # Extract additional attributes
            self.op_repr['padding_y_top'] = int(self.op_repr['pads'][0])
            self.op_repr['padding_x_left'] = int(self.op_repr['pads'][1])
            self.op_repr['padding_y_bottom'] = int(self.op_repr['pads'][2])
            self.op_repr['padding_x_right'] = int(self.op_repr['pads'][3])

            return ret
        return False

    def parse_node_ctxt(self,
                        ctxt: NetworkContext,
                        node: gs.Node,
                        channels_first: bool = True) -> tuple[NetworkContext, bool]:
        # Parse node context for 2D conv
        new_ctxt, ret = super().parse_node_ctxt(ctxt, node, channels_first)

        if ret:
            # Define input names
            inputs = ['data_in', 'weight']

            # Handle bias, if present
            if len(node.inputs) == 2:
                self.op_repr["has_bias"] = "false"
                self.op_repr["bias"] = "NULL"
            else:
                inputs.append("bias")
                self.op_repr["has_bias"] = "true"

            # Map input nodes to operator representation
            for idx, input_node in enumerate(node.inputs):
                self.op_repr[inputs[idx]] = ctxt.lookup(input_node.name).name

            # Check if DW
            if self.op_repr['group'] == self.op_repr['ch_im_in']:
                return new_ctxt, True

        return ctxt, False


class PULPConvTranspose2DParser(ConvTranspose2DParser):

    def __init__(self):
        super().__init__()

    def parse_node(self, node: gs.Node) -> bool:
        well_formed = super().parse_node(node)

        if well_formed:
            # ConvTranspose kernels on PULP/Siracusa are emitted in CHW layout.
            # This must be visible before broadcast() runs, otherwise output shapes
            # are reinterpreted as NHWC and the last dimension gets clobbered.
            self.op_repr['channels_first'] = True

        return well_formed

    def parse_node_ctxt(self,
                        ctxt: NetworkContext,
                        node: gs.Node,
                        channels_first: bool = True) -> tuple[NetworkContext, bool]:
        if node.attrs.get("channels_first", True) == False:
            return ctxt, False

        new_ctxt, ret = super().parse_node_ctxt(ctxt, node, True)
        if not ret:
            return ctxt, False

        # The PULP template and tile constraint follow the PULPOpen Conv naming. The ``x`` fields refer to the
        # height axis and the ``y`` fields to the width axis.
        rep = self.op_repr
        rep['batch'] = rep['batch_size']
        rep['ch_im_in'] = rep['channels']
        rep['ch_im_out'] = rep['feature_maps']
        rep['dim_im_in_x'], rep['dim_im_in_y'] = rep['input_shape']
        rep['dim_im_out_x'], rep['dim_im_out_y'] = rep['output_shape']
        rep['dim_kernel_x'], rep['dim_kernel_y'] = rep['kernel_shape']
        rep['stride_x'], rep['stride_y'] = rep['strides']
        rep['dilation_x'], rep['dilation_y'] = rep['dilations']
        rep['padding_y_top'], rep['padding_x_left'], rep['padding_y_bottom'], rep['padding_x_right'] = \
            [int(p) for p in rep['pads']]
        # The PULP template and tile constraint expect a C boolean literal
        rep['has_bias'] = "true" if rep['has_bias'] else "false"

        return new_ctxt, True


class PULPDWConv1DParser(RQSConv1DParser):

    def __init__(self, no_bias_hoisting = True):
        super().__init__(no_bias_hoisting)

    def parse_node(self, node: gs.Node) -> (bool):

        well_formed = super().parse_node(node)
        if well_formed:
            ret = all([
                # Make sure padding is square
                self.op_repr['pads'][0] == self.op_repr['pads'][1],
                #self.operatorRepresentation['pads'][0] == 0,
                # Don't support dilations
                #all([coeff == 1 for coeff in self.operatorRepresentation['dilations']]),
                len(node.inputs) == 4,
            ])

            if ret:

                self.op_repr['dim_kernel_y'] = int(self.op_repr['kernel_shape'][0])
                self.op_repr['dilation_y'] = int(self.op_repr['dilations'][0])
                self.op_repr['padding_y_top'] = int(self.op_repr['pads'][0])
                self.op_repr['padding_y_bottom'] = int(self.op_repr['pads'][1])
                self.op_repr['stride_y'] = int(self.op_repr['strides'][0])

                if 'n_levels' in node.attrs:
                    self.op_repr['n_levels'] = int(node.attrs['n_levels'].values.item())
                else:
                    self.op_repr['n_levels'] = int(node.attrs['n_levels_out'].values.item())

                self.op_repr['signed'] = int(node.attrs['signed'].values.item())
                self.op_repr['log2D'] = int(math.log2(node.attrs['div'].values))
            return ret

    def parse_node_ctxt(self,
                        ctxt: NetworkContext,
                        node: gs.Node,
                        channels_first: bool = True) -> tuple[NetworkContext, bool]:

        new_ctxt, ret = super().parse_node_ctxt(ctxt, node, channels_first)

        if ret:

            inputs = ['data_in', 'weight', 'mul', 'add']
            for idx, input_node in enumerate(node.inputs):
                self.op_repr[inputs[idx]] = new_ctxt.lookup(input_node.name).name

            if not self.op_repr['group'] == new_ctxt.lookup(self.op_repr['weight']).shape[0]:
                return ctxt, False

            # if not newCtxt.is_global(self.operatorRepresentation['weight']):
            #     return ctxt, False

            # SCHEREMO: Transpose weights to be num filters last
            # newCtxt.globalObjects[self.operatorRepresentation['weight']].values = np.transpose(weight.values, list(range(len(weight.shape)))[1:] + [0])

            return new_ctxt, True

        return ctxt, False


class PULPDWConv2DParser(RQSConv2DParser):

    def __init__(self, no_bias_hoisting = True):
        super().__init__(no_bias_hoisting)

    def parse_node(self, node: gs.Node) -> (bool):

        well_formed = super().parse_node(node)
        if well_formed:
            ret = all([
                # Make sure padding is square
                node.op == 'RequantizedConv',
                self.op_repr['pads'][0] == self.op_repr['pads'][2],
                self.op_repr['pads'][1] == self.op_repr['pads'][3],
                self.op_repr['pads'][0] == self.op_repr['pads'][1],
                #self.operatorRepresentation['pads'][0] == 0,
                # Don't support dilations
                #all([coeff == 1 for coeff in self.operatorRepresentation['dilations']]),
                len(node.inputs) == 4,
                'shift' in node.attrs,
                any(['n_levels' in node.attrs, 'n_levels_out' in node.attrs]),
                'signed' in node.attrs
            ])

            if ret:
                self.op_repr['dim_kernel_x'] = int(self.op_repr['kernel_shape'][0])
                self.op_repr['dim_kernel_y'] = int(self.op_repr['kernel_shape'][1])
                self.op_repr['dilation_x'] = int(self.op_repr['dilations'][0])
                self.op_repr['dilation_y'] = int(self.op_repr['dilations'][1])
                self.op_repr['padding_y_top'] = int(self.op_repr['pads'][0])
                self.op_repr['padding_x_left'] = int(self.op_repr['pads'][1])
                self.op_repr['padding_y_bottom'] = int(self.op_repr['pads'][2])
                self.op_repr['padding_x_right'] = int(self.op_repr['pads'][3])
                self.op_repr['stride_x'] = int(self.op_repr['strides'][0])
                self.op_repr['stride_y'] = int(self.op_repr['strides'][1])

                if 'n_levels' in node.attrs:
                    self.op_repr['n_levels'] = int(node.attrs['n_levels'].values.item())
                else:
                    self.op_repr['n_levels'] = int(node.attrs['n_levels_out'].values.item())
                self.op_repr['signed'] = int(node.attrs['signed'].values.item())
                self.op_repr['log2D'] = int(math.log2(node.attrs['div'].values))

            return ret
        return False

    def parse_node_ctxt(self,
                        ctxt: NetworkContext,
                        node: gs.Node,
                        channels_first: bool = True) -> tuple[NetworkContext, bool]:

        new_ctxt, ret = super().parse_node_ctxt(ctxt, node)

        if ret:

            inputs = ['data_in', 'weight', 'mul', 'add']
            for idx, input_node in enumerate(node.inputs):
                self.op_repr[inputs[idx]] = new_ctxt.lookup(input_node.name).name

            if not self.op_repr['group'] == new_ctxt.lookup(self.op_repr['weight']).shape[0]:
                return ctxt, False

            data_in = new_ctxt.lookup(self.op_repr['data_in'])
            data_out = new_ctxt.lookup(self.op_repr['data_out'])
            _ = new_ctxt.lookup(self.op_repr['weight'])

            # if not newCtxt.is_global(self.operatorRepresentation['weight']):
            #     return ctxt, False

            # SCHEREMO: Transpose weights to be num filters last
            # newCtxt.globalObjects[self.operatorRepresentation['weight']].values = np.transpose(weight.values, list(range(len(weight.shape)))[1:] + [0])

            if channels_first:
                self.op_repr['ch_im_in'] = data_in.shape[1]
                self.op_repr['dim_im_in_x'] = data_in.shape[2]
                self.op_repr['dim_im_in_y'] = data_in.shape[3]
                self.op_repr['ch_im_out'] = data_out.shape[1]
                self.op_repr['dim_im_out_x'] = data_out.shape[2]
                self.op_repr['dim_im_out_y'] = data_out.shape[3]
            else:
                self.op_repr['ch_im_in'] = data_in.shape[1]
                self.op_repr['dim_im_in_x'] = data_in.shape[2]
                self.op_repr['dim_im_in_y'] = data_in.shape[3]
                self.op_repr['ch_im_out'] = data_out.shape[3]
                self.op_repr['dim_im_out_x'] = data_out.shape[1]
                self.op_repr['dim_im_out_y'] = data_out.shape[2]

            return new_ctxt, True

        return ctxt, False


class PULPConv1DParser(RQSConv1DParser):

    def __init__(self, no_bias_hoisting = True):
        super().__init__(no_bias_hoisting)

    def parse_node(self, node: gs.Node) -> (bool):

        well_formed = super().parse_node(node)
        if well_formed:
            ret = all([
                # Make sure padding is square
                self.op_repr['group'] == 1,
                self.op_repr['pads'][0] == self.op_repr['pads'][1],
                #self.operatorRepresentation['pads'][0] == 0,
                # Don't support dilations
                #all([coeff == 1 for coeff in self.operatorRepresentation['dilations']]),
                len(node.inputs) == 4,
            ])

            self.op_repr['dim_kernel_y'] = int(self.op_repr['kernel_shape'][0])
            self.op_repr['dilation_y'] = int(self.op_repr['dilations'][0])
            self.op_repr['padding_y_top'] = int(self.op_repr['pads'][0])
            self.op_repr['padding_y_bottom'] = int(self.op_repr['pads'][1])
            self.op_repr['stride_y'] = int(self.op_repr['strides'][0])

            return ret

    def parse_node_ctxt(self,
                        ctxt: NetworkContext,
                        node: gs.Node,
                        channels_first: bool = True) -> tuple[NetworkContext, bool]:

        new_ctxt, ret = super().parse_node_ctxt(ctxt, node, channels_first)

        if ret:
            inputs = ['data_in', 'weight', 'mul', 'add']
            for idx, input_node in enumerate(node.inputs):
                self.op_repr[inputs[idx]] = ctxt.lookup(input_node.name).name

            return new_ctxt, True

        return ctxt, False


class PULPGEMMParser(GEMMParser, RQSParserInterface):

    def __init__(self):
        super().__init__(no_bias_hoisting = True)

    def parse_node(self, node: gs.Node) -> (bool):

        ret_rqs = RQSParserInterface.parse_node(self, node)
        ret_matmul = GEMMParser.parse_node(self, node)

        ret = all([
            ret_rqs == True,
            ret_matmul == True,
            'shift' in node.attrs,
            len(node.inputs) == 4,
        ])

        if ret:
            self.op_repr['shift'] = int(node.attrs['shift'].values.item())

        return ret

    def parse_node_ctxt(self,
                        ctxt: NetworkContext,
                        node: gs.Node,
                        channels_first: bool = True) -> tuple[NetworkContext, bool]:

        new_ctxt, ret = super().parse_node_ctxt(ctxt, node, channels_first)

        if ret:
            inputs = ['A', 'B', 'C', 'mul']
            for idx, input_node in enumerate(node.inputs):
                self.op_repr[inputs[idx]] = new_ctxt.lookup(input_node.name).name

            return new_ctxt, True

        else:
            return ctxt, False


class PULPMatrixVecParser(PULPGEMMParser):

    def parse_node_ctxt(self,
                        ctxt: NetworkContext,
                        node: gs.Node,
                        channels_first: bool = True) -> tuple[NetworkContext, bool]:

        new_ctxt, ret = super().parse_node_ctxt(ctxt, node, channels_first)

        if not ret:
            return ctxt, False

        if not (self.op_repr['M'] == 1 and self.op_repr['batch'] >= 8):
            return ctxt, False

        return new_ctxt, True


class PULPTallGEMMParser(PULPGEMMParser):

    def parse_node_ctxt(self,
                        ctxt: NetworkContext,
                        node: gs.Node,
                        channels_first: bool = True) -> tuple[NetworkContext, bool]:

        new_ctxt, ret = super().parse_node_ctxt(ctxt, node, channels_first)

        if not ret:
            return ctxt, False

        ret = all([
            self.op_repr['batch'] < 8,
            self.op_repr['M'] >= 8,
            self.op_repr['M'] % 8 < self.op_repr['O'] % 8,
        ])

        if not ret:
            return ctxt, False

        return new_ctxt, True


class PULPReduceMeanParser(ReduceMeanParser):

    def parse_node_ctxt(self,
                        ctxt: NetworkContext,
                        node: gs.Node,
                        channels_first: bool = True) -> tuple[NetworkContext, bool]:
        # Inherit the generic ReduceMean parsing
        new_ctxt, ret = super().parse_node_ctxt(ctxt, node, channels_first)

        if ret:
            # Add to operator representation the non-reduced dimensions for tiling purposes
            original_input_shape = new_ctxt.lookup(self.op_repr['data_in']).shape
            reduced_axes = self.op_repr['axes']

            for ax in range(len(original_input_shape)):
                if ax not in reduced_axes:
                    self.op_repr['dim_in_' + str(ax)] = original_input_shape[ax]

            return new_ctxt, True
        else:
            return ctxt, False
