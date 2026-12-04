# SPDX-FileCopyrightText: 2023 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

from ortools.constraint_solver.pywrapcp import IntVar

from deeploy.deeploy_types import NetworkContext, NodeTemplate, OperatorRepresentation


class PULP2DFloatConvIm2ColTemplate(NodeTemplate):

    def __init__(self, template_str):
        super().__init__(template_str)

    def compute_transient_buffers_size(self, ctxt: NetworkContext,
                                       op_repr: OperatorRepresentation) -> list[tuple[str, int | IntVar]]:
        # Memory allocation for the im2col buffer can be dynamic, based on the number of cores.
        im2col_dim = (op_repr["weight_type"].type_width //
                      8) * op_repr["n_cores"] * op_repr['ch_im_in'] * op_repr['dim_kernel_x'] * op_repr['dim_kernel_y']

        im2col_name = op_repr['nodeName'] + "_buffer"

        return [(im2col_name, im2col_dim)]

    def hoist_transient_buffers(self, ctxt: NetworkContext,
                                op_repr: OperatorRepresentation) -> tuple[NetworkContext, dict, list[str]]:
        im2col_name, im2col_dim = self.compute_transient_buffers_size(ctxt, op_repr)[0]
        ctxt.hoist_transient_buffer(im2col_name, im2col_dim)

        op_repr['ctxtBuffer'] = im2col_name
        op_repr['ctxtBufferSize'] = im2col_dim
        return ctxt, op_repr, [im2col_name]


class PULP2DFloatDWConvIm2ColTemplate(NodeTemplate):

    def __init__(self, template_str):
        super().__init__(template_str)

    def compute_transient_buffers_size(self, ctxt: NetworkContext,
                                       op_repr: OperatorRepresentation) -> list[tuple[str, int | IntVar]]:

        # Memory allocation for the im2col buffer can be dynamic, based on the number of cores.
        im2col_dim = (op_repr["weight_type"].type_width //
                      8) * op_repr["n_cores"] * op_repr['dim_kernel_x'] * op_repr['dim_kernel_y']

        im2col_name = op_repr['nodeName'] + "_buffer"

        return [(im2col_name, im2col_dim)]

    def hoist_transient_buffers(self, ctxt: NetworkContext,
                                op_repr: OperatorRepresentation) -> tuple[NetworkContext, dict, list[str]]:
        im2col_name, im2col_dim = self.compute_transient_buffers_size(ctxt, op_repr)[0]
        ctxt.hoist_transient_buffer(im2col_name, im2col_dim)

        # Manually set the type of the im2col buffer to match the input type, since it defaults to void for transient buffers
        ctxt.lookup(im2col_name)._type.referenced_type = ctxt.lookup(op_repr['data_in'])._type.referenced_type

        op_repr['ctxtBuffer'] = im2col_name
        op_repr['ctxtBufferSize'] = im2col_dim
        return ctxt, op_repr, [im2col_name]


reference2d_template = NodeTemplate("""
// 2D FP Conv HWC with ChannelOut parallelism (Name: ${nodeName}, Op: ${nodeOp})

${data_in_type.type_name} ref_${data_out}_${data_in} = ${data_in};
${data_out_type.type_name} ref_${data_out}_${data_out} = ${data_out};

for (uint32_t n=0; n<${batch}; ++n) {
    PULP_Conv2d_fp${data_in_type.referenced_type.type_width}_fp${weight_type.referenced_type.type_width}_fp${data_out_type.referenced_type.type_width}_HWC(
        ref_${data_out}_${data_in},
        ${dim_im_in_y}, ${dim_im_in_x}, ${ch_im_in},
        ${weight}, ${ch_im_out},
        ${dim_kernel_y}, ${dim_kernel_x},
        ${stride_y}, ${stride_x},
        ${bias}, ${has_bias},
        ref_${data_out}_${data_out},
        ${padding_y_top}, ${padding_y_bottom}, ${padding_x_left}, ${padding_x_right}
    );


    ref_${data_out}_${data_in} += ${ch_im_in} * ${dim_im_in_x} * ${dim_im_in_y};
    ref_${data_out}_${data_out} += ${ch_im_out} * ${dim_im_out_x} * ${dim_im_out_y};
}
""")

reference2d_im2col_template = PULP2DFloatConvIm2ColTemplate("""
// 2D FP Conv HWC with Im2Col and ChannelOout parallelism (Name: ${nodeName}, Op: ${nodeOp})

${data_in_type.type_name} ref_${data_out}_${data_in} = ${data_in};
${data_out_type.type_name} ref_${data_out}_${data_out} = ${data_out};

for (uint32_t n=0; n<${batch}; ++n) {
    PULP_Conv2d_Im2Col_fp${data_in_type.referenced_type.type_width}_fp${weight_type.referenced_type.type_width}_fp${data_out_type.referenced_type.type_width}_HWC(
        ref_${data_out}_${data_in},
        ${dim_im_in_x},
        ${dim_im_in_y},
        ${ch_im_in},
        ${weight},
        ${ch_im_out},
        ${dim_kernel_x},
        ${dim_kernel_y},
        ${stride_x},
        ${stride_y},
        ${bias}, ${has_bias},
        ref_${data_out}_${data_out},
        ${padding_y_top},
        ${padding_y_bottom},
        ${padding_x_left},
        ${padding_x_right},
        ${ctxtBuffer}
    );

    ref_${data_out}_${data_in} += ${ch_im_in} * ${dim_im_in_x} * ${dim_im_in_y};
    ref_${data_out}_${data_out} += ${ch_im_out} * ${dim_im_out_x} * ${dim_im_out_y};
}
""")

reference_dw_2d_im2col_template = PULP2DFloatDWConvIm2ColTemplate("""
// 2D DW FP Conv HWC with Im2Col and ChannelOout parallelism (Name: ${nodeName}, Op: ${nodeOp})

${data_in_type.type_name} ref_${data_out}_${data_in} = ${data_in};
${data_out_type.type_name} ref_${data_out}_${data_out} = ${data_out};

for (uint32_t n=0; n<${batch}; ++n) {
    PULP_DW_Conv2d_Im2Col_fp${data_in_type.referenced_type.type_width}_fp${weight_type.referenced_type.type_width}_fp${data_out_type.referenced_type.type_width}_HWC(
        ref_${data_out}_${data_in},
        ${dim_im_in_x},
        ${dim_im_in_y},
        ${ch_im_in},
        ${weight},
        ${ch_im_out},
        ${dim_kernel_x},
        ${dim_kernel_y},
        ${stride_x},
        ${stride_y},
        ${bias}, ${has_bias},
        ref_${data_out}_${data_out},
        ${padding_y_top},
        ${padding_y_bottom},
        ${padding_x_left},
        ${padding_x_right},
        ${ctxtBuffer}
    );

    ref_${data_out}_${data_in} += ${ch_im_in} * ${dim_im_in_x} * ${dim_im_in_y};
    ref_${data_out}_${data_out} += ${ch_im_out} * ${dim_im_out_x} * ${dim_im_out_y};
}
""")
