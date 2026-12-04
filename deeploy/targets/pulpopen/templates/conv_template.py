# SPDX-FileCopyrightText: 2023 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

from ortools.constraint_solver.pywrapcp import IntVar

from deeploy.deeploy_types import NetworkContext, NodeTemplate, OperatorRepresentation


class PULP2DConvTemplate(NodeTemplate):

    def __init__(self, template_str):
        super().__init__(template_str)

    def align_to_context(self, ctxt: NetworkContext,
                         op_repr: OperatorRepresentation) -> tuple[NetworkContext, dict, list[str]]:
        # Extract signedness information of input, weights and output
        signed_w = ctxt.lookup(op_repr['weight'])._type.referenced_type.type_min < 0
        signed_i = ctxt.lookup(op_repr['data_in'])._type.referenced_type.type_min < 0
        signed_o = ctxt.lookup(op_repr['data_out'])._type.referenced_type.type_min < 0
        op_repr['weight_signed'] = signed_w
        op_repr['input_signed'] = signed_i
        op_repr['output_signed'] = signed_o

        return ctxt, op_repr, []

    def compute_transient_buffers_size(self, ctxt: NetworkContext,
                                       op_repr: OperatorRepresentation) -> list[tuple[str, int | IntVar]]:
        im2col_dim = 2 * 8 * (op_repr['ch_im_in'] * op_repr['dim_kernel_x'] * op_repr['dim_kernel_y'])
        im2col_name = op_repr['nodeName'] + "_buffer"
        return [(im2col_name, im2col_dim)]

    def hoist_transient_buffers(self, ctxt: NetworkContext,
                                op_repr: OperatorRepresentation) -> tuple[NetworkContext, dict, list[str]]:
        im2col_name, im2col_dim = self.compute_transient_buffers_size(ctxt, op_repr)[0]
        ctxt.hoist_transient_buffer(im2col_name, im2col_dim)

        op_repr['ctxtBuffer'] = im2col_name
        op_repr['ctxtBufferSize'] = im2col_dim
        return ctxt, op_repr, [im2col_name]


class PULPStemConvTemplate(PULP2DConvTemplate):

    @staticmethod
    def compute_transient_buffers_size(ctxt: NetworkContext,
                                       op_repr: OperatorRepresentation) -> list[tuple[str, int | IntVar]]:
        # PULPStemConv3x3.c sums the input channels through one column of 32-bit
        # accumulators per core, so this follows the output tile's height.
        dim = 4 * 8 * op_repr['dim_im_out_x']
        name = op_repr['nodeName'] + "_buffer"
        return [(name, dim)]

    def hoist_transient_buffers(self, ctxt: NetworkContext,
                                op_repr: OperatorRepresentation) -> tuple[NetworkContext, dict, list[str]]:
        # the inherited one asks PULP2DConvTemplate for the size by name, which
        # would hand back the im2col bound instead of the one above
        name, dim = self.compute_transient_buffers_size(ctxt, op_repr)[0]
        ctxt.hoist_transient_buffer(name, dim)
        op_repr['ctxtBuffer'] = name
        op_repr['ctxtBufferSize'] = dim
        return ctxt, op_repr, [name]


class PULP2DDWConvTemplate(PULP2DConvTemplate):

    def __init__(self, template_str):
        super().__init__(template_str)

    def align_to_context(self, ctxt: NetworkContext,
                         op_repr: OperatorRepresentation) -> tuple[NetworkContext, dict, list[str]]:
        # Extract signedness information of input, weights and output
        signed_w = ctxt.lookup(op_repr['weight'])._type.referenced_type.type_min < 0
        signed_i = ctxt.lookup(op_repr['data_in'])._type.referenced_type.type_min < 0
        signed_o = ctxt.lookup(op_repr['data_out'])._type.referenced_type.type_min < 0
        op_repr['weight_signed'] = signed_w
        op_repr['input_signed'] = signed_i
        op_repr['output_signed'] = signed_o

        return ctxt, op_repr, []

    def compute_transient_buffers_size(self, ctxt: NetworkContext,
                                       op_repr: OperatorRepresentation) -> list[tuple[str, int | IntVar]]:
        # One column-shaped im2col scratch per core, sized with the kernel's parameters. The call
        # below passes the spatial axes transposed, so dim_in_y is dim_im_in_x and dim_kernel_x is
        # dim_kernel_y.
        pad_top = op_repr['padding_y_top']
        pad_bot = op_repr['padding_y_bottom']
        per_core = (op_repr['dim_kernel_y'] * (op_repr['dim_im_in_x'] + pad_top + pad_bot) + op_repr['dim_kernel_y'])
        im2col_dim = 8 * per_core
        im2col_name = op_repr['nodeName'] + "_buffer"
        return [(im2col_name, im2col_dim)]


class PULP1DConvTemplate(NodeTemplate):

    def __init__(self, template_str):
        super().__init__(template_str)

    def align_to_context(self, ctxt: NetworkContext,
                         op_repr: OperatorRepresentation) -> tuple[NetworkContext, dict, list[str]]:
        # Extract signedness information of input, weights and output
        signed_w = ctxt.lookup(op_repr['weight'])._type.referenced_type.type_min < 0
        signed_i = ctxt.lookup(op_repr['data_in'])._type.referenced_type.type_min < 0
        signed_o = ctxt.lookup(op_repr['data_out'])._type.referenced_type.type_min < 0
        op_repr['weight_signed'] = signed_w
        op_repr['input_signed'] = signed_i
        op_repr['output_signed'] = signed_o

        op_repr['pad_x_left'] = op_repr['pads'][0]
        op_repr['pad_x_right'] = op_repr['pads'][1]
        op_repr['stride_x'] = op_repr['strides'][0]

        return ctxt, op_repr, []

    def compute_transient_buffers_size(self, ctxt: NetworkContext,
                                       op_repr: OperatorRepresentation) -> list[tuple[str, int | IntVar]]:
        im2col_dim = 8 * 2 * op_repr['ch_im_in'] * op_repr['dim_kernel_y']
        im2col_name = op_repr['nodeName'] + "_buffer"
        return [(im2col_name, im2col_dim)]

    def hoist_transient_buffers(self, ctxt: NetworkContext,
                                op_repr: OperatorRepresentation) -> tuple[NetworkContext, dict, list[str]]:
        im2col_name, im2col_dim = self.compute_transient_buffers_size(ctxt, op_repr)[0]
        ctxt.hoist_transient_buffer(im2col_name, im2col_dim)
        op_repr['ctxtBuffer'] = im2col_name
        op_repr['ctxtBufferSize'] = im2col_dim
        return ctxt, op_repr, [im2col_name]


class PULP1DDWConvTemplate(PULP1DConvTemplate):

    def __init__(self, template_str):
        super().__init__(template_str)

    def compute_transient_buffers_size(self, ctxt: NetworkContext,
                                       op_repr: OperatorRepresentation) -> list[tuple[str, int | IntVar]]:
        # The depthwise pulp-nn kernel reuses one column-shaped im2col scratch
        # per core. Per core it needs `dim_kernel_y * (dim_in_y + pad_top + pad_bot) + dim_kernel_y` bytes (the trailing `+ dim_kernel_y` is the safety zone for the last v4u write).
        pad_top = op_repr['padding_y_top']
        pad_bot = op_repr['padding_y_bottom']
        per_core = (op_repr['dim_kernel_y'] * (op_repr['dim_im_in_y'] + pad_top + pad_bot) + op_repr['dim_kernel_y'])
        im2col_dim = 8 * per_core
        im2col_name = op_repr['nodeName'] + "_buffer"
        return [(im2col_name, im2col_dim)]


pulp_conv2d_8_template = PULP2DConvTemplate("""
// PULP NN CONV
<%
signatureString = ''
if input_signed:
    signatureString += '_i8'
else:
    signatureString += '_u8'
if output_signed:
    signatureString += '_i8'
else:
    signatureString += '_u8'
if weight_signed:
    signatureString += '_i8'
else:
    signatureString += '_u8'
%>

<%
operatorString = ''
# A 1x1 kernel makes the im2col copy the identity in HWC, so pulp_nn_pointwise
# indexes the input with the output coordinate and skips it. That only holds
# without stride or padding. Shapes PULPPWConv2D_8_Template handles never reach
# here; this covers the ones its parser turns down.
if (dim_kernel_x == 1 and dim_kernel_y == 1 and stride_x == 1 and stride_y == 1 and
        padding_x_left == 0 and padding_x_right == 0 and padding_y_top == 0 and
        padding_y_bottom == 0):
    kernelName = 'pulp_nn_pointwise' + signatureString
else:
    kernelName = 'pulp_nn_conv' + signatureString
%>

${kernelName}(${data_in}, ${ctxtBuffer}, NULL, ${data_out}, ${weight}, ${mul}, ${add}, 1, ${log2D}, ${dim_im_in_y}, ${dim_im_in_x}, ${ch_im_in}, ${dim_im_out_y}, ${dim_im_out_x}, ${ch_im_out}, ${dim_kernel_y}, ${dim_kernel_x}, ${padding_y_top}, ${padding_y_bottom}, ${padding_x_left}, ${padding_x_right}, ${stride_y}, ${stride_x}, 1, 1);
""")

pulp_dw_conv2d_8_template = PULP2DDWConvTemplate("""
// PULP NN CONV
<%
signatureString = ''
if input_signed:
    signatureString += '_i8'
else:
    signatureString += '_u8'
if output_signed:
    signatureString += '_i8'
else:
    signatureString += '_u8'
if weight_signed:
    signatureString += '_i8'
else:
    signatureString += '_u8'
# PULPDWConv3x3.c specialises 3x3/stride-1/pad-1 and falls back for other shapes.
if signatureString == '_u8_u8_i8':
    kernelName = 'DeeployPULP_DW_Conv2d_3x3_u8_u8_i8'
else:
    kernelName = 'pulp_nn_depthwise' + signatureString
%>
${kernelName}(${data_in}, ${ctxtBuffer}, NULL, ${data_out}, ${weight}, NULL, ${mul}, ${add}, 1, ${log2D}, ${dim_im_in_y}, ${dim_im_in_x}, ${ch_im_in}, ${dim_im_out_y}, ${dim_im_out_x}, ${ch_im_out}, ${dim_kernel_y}, ${dim_kernel_x}, ${padding_y_top}, ${padding_y_bottom}, ${padding_x_left}, ${padding_x_right}, ${stride_y}, ${stride_x}, 1, 1);
""")

pulp_conv1d_8_template = PULP1DConvTemplate("""
// PULP NN CONV
<%
signatureString = ''
if input_signed:
    signatureString += '_i8'
else:
    signatureString += '_u8'
if output_signed:
    signatureString += '_i8'
else:
    signatureString += '_u8'
if weight_signed:
    signatureString += '_i8'
else:
    signatureString += '_u8'
%>

pulp_nn_conv${signatureString}(${data_in}, ${ctxtBuffer}, NULL, ${data_out}, ${weight}, ${mul}, ${add}, 1, ${log2D}, 1, ${dim_im_in_y}, ${ch_im_in}, 1, ${dim_im_out_y}, ${ch_im_out}, 1, ${dim_kernel_y}, ${padding_y_top}, ${padding_y_bottom}, 0, 0, 1, ${stride_y}, 1, 1);
""")

pulp_dw_conv1d_8_template = PULP1DDWConvTemplate("""
// PULP NN CONV
<%
signatureString = ''
if input_signed:
    signatureString += '_i8'
else:
    signatureString += '_u8'
if output_signed:
    signatureString += '_i8'
else:
    signatureString += '_u8'
if weight_signed:
    signatureString += '_i8'
else:
    signatureString += '_u8'
%>
pulp_nn_depthwise${signatureString}(${data_in}, ${ctxtBuffer}, NULL, ${data_out}, ${weight}, NULL, ${mul}, ${add}, 1, ${log2D}, 1, ${dim_im_in_y}, ${ch_im_in}, 1, ${dim_im_out_y}, ${ch_im_out}, 1, ${dim_kernel_y}, ${padding_y_top}, ${padding_y_bottom}, 0, 0, 1, ${stride_y}, 1, 1);
""")

pulp_pw_conv2d_8_template = PULP2DConvTemplate("""
// PULP NN POINTWISE, channels-first output
<%
signatureString = ''
if input_signed:
    signatureString += '_i8'
else:
    signatureString += '_u8'
if output_signed:
    signatureString += '_i8'
else:
    signatureString += '_u8'
if weight_signed:
    signatureString += '_i8'
else:
    signatureString += '_u8'
%>
DeeployPULP_PW_Conv2d_1x1_CHWOut${signatureString}(${data_in}, ${ctxtBuffer}, NULL, ${data_out}, ${weight}, ${mul}, ${add}, 1, ${log2D}, ${dim_im_in_y}, ${dim_im_in_x}, ${ch_im_in}, ${dim_im_out_y}, ${dim_im_out_x}, ${ch_im_out}, ${dim_kernel_y}, ${dim_kernel_x}, ${padding_y_top}, ${padding_y_bottom}, ${padding_x_left}, ${padding_x_right}, ${stride_y}, ${stride_x}, 1, 1);
""")

pulp_stem_conv2d_8_template = PULPStemConvTemplate("""
// PULP NN CONV, channels-first in and out
<%
signatureString = ''
if input_signed:
    signatureString += '_i8'
else:
    signatureString += '_u8'
if output_signed:
    signatureString += '_i8'
else:
    signatureString += '_u8'
if weight_signed:
    signatureString += '_i8'
else:
    signatureString += '_u8'
%>
DeeployPULP_Conv2d_3x3_CHW${signatureString}(${data_in}, ${ctxtBuffer}, NULL, ${data_out}, ${weight}, ${mul}, ${add}, 1, ${log2D}, ${dim_im_in_y}, ${dim_im_in_x}, ${ch_im_in}, ${dim_im_out_y}, ${dim_im_out_x}, ${ch_im_out}, ${dim_kernel_y}, ${dim_kernel_x}, ${padding_y_top}, ${padding_y_bottom}, ${padding_x_left}, ${padding_x_right}, ${stride_y}, ${stride_x}, 1, 1);
""")
