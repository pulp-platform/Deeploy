# SPDX-FileCopyrightText: 2025 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import onnx_graphsurgeon as gs

from deeploy.deeploy_types import ConstantBuffer, DeploymentPlatform, NetworkContext, NodeMapper, NodeTemplate, \
    StructBuffer, TransientBuffer, VariableBuffer
from deeploy.memory_hierarchy.memory_levels import MemoryHierarchy, MemoryLevel
from deeploy.memory_hierarchy.network_deployers.memory_level_deployer import MemoryPlatform, MemoryPlatformWrapper
from deeploy.targets.gap9.templates import allocate_template, free_template
# Import GAP9-specific tiler bindings
from deeploy.targets.gap9.tiler import gap9_add_tiling_ready_bindings, gap9_concat_tiling_ready_bindings, \
    gap9_conv2d_tiling_ready_bindings, gap9_dw_conv2d_tiling_ready_bindings, gap9_flatten_tiling_ready_bindings, \
    gap9_fp_gelu_tiling_ready_bindings, gap9_fp_gemm_tiling_ready_bindings, gap9_gather_tiling_ready_bindings, \
    gap9_layernorm_tiling_ready_bindings, gap9_mat_mul_tiling_ready_bindings, gap9_max_pool2d_tiling_ready_bindings, \
    gap9_mul_tiling_ready_bindings, gap9_reduce_sum_tiling_ready_bindings, gap9_relu_tiling_ready_bindings, \
    gap9_rq_add_tiling_ready_bindings, gap9_rqs_conv2d_tiling_ready_bindings, \
    gap9_rqs_dw_conv2d_tiling_ready_bindings, gap9_rqs_gemm_tiling_ready_bindings, \
    gap9_rqs_i_hardswish_tiling_ready_bindings, gap9_rqs_matrix_vec_tiling_ready_bindings, \
    gap9_rqs_pw_conv2d_tiling_ready_bindings, gap9_rqs_stem_conv2d_tiling_ready_bindings, \
    gap9_rqs_tall_gemm_tiling_ready_bindings, gap9_rqs_tiling_ready_bindings, gap9_sgd_tiling_ready_bindings, \
    gap9_softmax_cross_entropy_grad_tiling_ready_bindings, gap9_softmax_cross_entropy_tiling_ready_bindings, \
    gap9_softmax_grad_tiling_ready_bindings, gap9_softmax_tiling_ready_bindings, gap9_transpose_tiling_ready_bindings, \
    gap9_uniform_rqs_tiling_ready_bindings, gap9i_hardswish_tiling_ready_bindings, \
    gap9i_rms_norm_tiling_ready_bindings, gap9i_rqs_gelu_tiling_ready_bindings
from deeploy.targets.generic.bindings import basic_gemm_bindings, basic_pad1d_bindings, basic_pad2d_bindings, \
    basic_rq_integer_div_binding
from deeploy.targets.generic.layers import AddLayer, ConcatLayer, ConvLayer, GatherLayer, GELULayer, GEMMLayer, \
    LayerNormLayer, MatMulLayer, MaxPoolLayer, MulLayer, PadLayer, QuantLayer, ReduceMeanLayer, ReduceSumLayer, \
    ReluLayer, RequantShiftLayer, ReshapeLayer, RQIntegerDivLayer, RQSiGELULayer, RQSiHardswishLayer, SGDLayer, \
    SliceLayer, SoftmaxCrossEntropyLossGradLayer, SoftmaxCrossEntropyLossLayer, SoftmaxGradLayer, SoftmaxLayer, \
    TransposeLayer, iHardswishLayer, iRMSNormLayer
from deeploy.targets.generic.parsers import AddParser, ConcatParser, DequantParser, FlattenParser, GatherParser, \
    GELUParser, GEMMParser, LayerNormParser, MatMulParser, MaxPool2DParser, MulParser, Pad1DParser, Pad2DParser, \
    QuantParser, ReduceMeanParser, ReduceSumParser, ReluParser, RequantShiftParser, ReshapeParser, RQAddParser, \
    RQIntegerDivParser, RQSiGELUParser, RQSiHardswishParser, SGDParser, SliceParser, \
    SoftmaxCrossEntropyLossGradParser, SoftmaxCrossEntropyLossParser, SoftmaxGradParser, SoftmaxParser, \
    TransposeParser, UniformRequantShiftParser, UnsqueezeParser, iHardswishParser, iRMSNormParser, iSoftmaxParser
from deeploy.targets.generic.templates import allocate_template as basic_allocate_template
from deeploy.targets.pulpopen.bindings import basic_dequant_bindings, basic_quant_bindings, pulp_dma_slice_bindings, \
    pulp_dw_conv1d_binding, pulp_reduce_mean_bindings, pulp_rqs_conv1d_bindings, pulp_slice_bindings
from deeploy.targets.pulpopen.layers import PULPRQSConvLayer, PULPRQSGEMMLayer
from deeploy.targets.pulpopen.parsers import PULPConv1DParser, PULPConv2DParser, PULPDWConv1DParser, \
    PULPDWConv2DParser, PULPFPConv2DParser, PULPFPDWConv2DParser, PULPGEMMParser, PULPMatrixVecParser, \
    PULPPWConv2DParser, PULPStemConv2DParser, PULPTallGEMMParser
from deeploy.targets.pulpopen.platform import PULPClusterEngine

# Create GAP9-specific NodeMappers
gap9_rq_add_mapper = NodeMapper(RQAddParser(), gap9_rq_add_tiling_ready_bindings)
gap9_add_mapper = NodeMapper(AddParser(), gap9_add_tiling_ready_bindings)
gap9_flatten_mapper = NodeMapper(FlattenParser(), gap9_flatten_tiling_ready_bindings)
gap9_gelu_mapper = NodeMapper(GELUParser(), gap9_fp_gelu_tiling_ready_bindings)
gap9_gather_mapper = NodeMapper(GatherParser(), gap9_gather_tiling_ready_bindings)
gap9_mul_mapper = NodeMapper(MulParser(), gap9_mul_tiling_ready_bindings)
gap9_pad1d_mapper = NodeMapper(Pad1DParser(), basic_pad1d_bindings)
gap9_pad2d_mapper = NodeMapper(Pad2DParser(), basic_pad2d_bindings)
gap9_reshape_mapper = NodeMapper(ReshapeParser(), gap9_flatten_tiling_ready_bindings)
gap9_transpose_mapper = NodeMapper(TransposeParser(), gap9_transpose_tiling_ready_bindings)
gap9_unsqueeze_mapper = NodeMapper(UnsqueezeParser(), gap9_flatten_tiling_ready_bindings)
gap9_requant_shift_mapper = NodeMapper(RequantShiftParser(), gap9_rqs_tiling_ready_bindings)
gap9_uniform_requant_shift_mapper = NodeMapper(UniformRequantShiftParser(), gap9_uniform_rqs_tiling_ready_bindings)
gap9_reduce_mean_mapper = NodeMapper(ReduceMeanParser(), pulp_reduce_mean_bindings)
gap9_reduce_sum_mapper = NodeMapper(ReduceSumParser(), gap9_reduce_sum_tiling_ready_bindings)
gap9_mat_mul_mapper = NodeMapper(MatMulParser(), gap9_mat_mul_tiling_ready_bindings)
gap9_rq_integer_div_mapper = NodeMapper(RQIntegerDivParser(), [basic_rq_integer_div_binding])
gap9_rq_gelu_int8_mapper = NodeMapper(RQSiGELUParser(), gap9i_rqs_gelu_tiling_ready_bindings)
gap9_conv1d_mapper = NodeMapper(PULPConv1DParser(), pulp_rqs_conv1d_bindings)
gap9_dw_conv1d_mapper = NodeMapper(PULPDWConv1DParser(), [pulp_dw_conv1d_binding])
gap9_fp_conv2d_mapper = NodeMapper(PULPFPConv2DParser(), gap9_conv2d_tiling_ready_bindings)
gap9_conv2d_mapper = NodeMapper(PULPConv2DParser(), gap9_rqs_conv2d_tiling_ready_bindings)
# the stem and pointwise gates are narrower, so both are tried before the dense one
gap9_pw_conv2d_mapper = NodeMapper(PULPPWConv2DParser(), gap9_rqs_pw_conv2d_tiling_ready_bindings)
gap9_stem_conv2d_mapper = NodeMapper(PULPStemConv2DParser(), gap9_rqs_stem_conv2d_tiling_ready_bindings)
gap9_fp_dw_conv2d_mapper = NodeMapper(PULPFPDWConv2DParser(), gap9_dw_conv2d_tiling_ready_bindings)
gap9_dw_conv2d_mapper = NodeMapper(PULPDWConv2DParser(), gap9_rqs_dw_conv2d_tiling_ready_bindings)
gap9_gemm_mapper = NodeMapper(PULPGEMMParser(), gap9_rqs_gemm_tiling_ready_bindings)
gap9_float_gemm_mapper = NodeMapper(GEMMParser(), gap9_fp_gemm_tiling_ready_bindings)
gap9_matrix_vec_mapper = NodeMapper(PULPMatrixVecParser(), gap9_rqs_matrix_vec_tiling_ready_bindings)
gap9_tall_gemm_mapper = NodeMapper(PULPTallGEMMParser(), gap9_rqs_tall_gemm_tiling_ready_bindings)
gap9_max_pool2d_mapper = NodeMapper(MaxPool2DParser(), gap9_max_pool2d_tiling_ready_bindings)
gap9_layer_norm_mapper = NodeMapper(LayerNormParser(), gap9_layernorm_tiling_ready_bindings)
gap9_relu_mapper = NodeMapper(ReluParser(), gap9_relu_tiling_ready_bindings)
gap9_softmax_mapper = NodeMapper(SoftmaxParser(), gap9_softmax_tiling_ready_bindings)
gap9_softmax_grad_mapper = NodeMapper(SoftmaxGradParser(), gap9_softmax_grad_tiling_ready_bindings)
gap9_softmax_int8_mapper = NodeMapper(iSoftmaxParser(), gap9_softmax_tiling_ready_bindings)
gap9_concat_mapper = NodeMapper(ConcatParser(), gap9_concat_tiling_ready_bindings)
gap9_dma_slice_mapper = NodeMapper(SliceParser(), pulp_dma_slice_bindings)
gap9_slice_mapper = NodeMapper(SliceParser(), pulp_slice_bindings)
gap9i_rms_norm_mapper = NodeMapper(iRMSNormParser(), gap9i_rms_norm_tiling_ready_bindings)
gap9i_hardswish_mapper = NodeMapper(iHardswishParser(), gap9i_hardswish_tiling_ready_bindings)
gap9_rqs_i_hardswish_mapper = NodeMapper(RQSiHardswishParser(), gap9_rqs_i_hardswish_tiling_ready_bindings)
gap9_softmax_cross_entropy_loss_mapper = NodeMapper(SoftmaxCrossEntropyLossParser(),
                                                    gap9_softmax_cross_entropy_tiling_ready_bindings)
gap9_softmax_cross_entropy_loss_grad_mapper = NodeMapper(SoftmaxCrossEntropyLossGradParser(),
                                                         gap9_softmax_cross_entropy_grad_tiling_ready_bindings)
gap9_sgd_mapper = NodeMapper(SGDParser(), gap9_sgd_tiling_ready_bindings)
gap9_quant_mapper = NodeMapper(QuantParser(), basic_quant_bindings)
gap9_dequant_mapper = NodeMapper(DequantParser(), basic_dequant_bindings)
gap9_gemm_dequant_mapper = NodeMapper(PULPGEMMParser(), basic_gemm_bindings)

# GAP9-specific mapping using ClDma
gap9_mapping = {
    'Conv':
        ConvLayer([gap9_fp_conv2d_mapper, gap9_fp_dw_conv2d_mapper]),
    'RequantizedConv':
        PULPRQSConvLayer([
            gap9_stem_conv2d_mapper, gap9_pw_conv2d_mapper, gap9_conv2d_mapper, gap9_dw_conv2d_mapper,
            gap9_conv1d_mapper, gap9_dw_conv1d_mapper
        ]),
    'RequantizedGemm':
        PULPRQSGEMMLayer([gap9_matrix_vec_mapper, gap9_tall_gemm_mapper, gap9_gemm_mapper]),
    'Gemm':
        GEMMLayer([gap9_float_gemm_mapper, gap9_gemm_dequant_mapper]),
    'Gelu':
        GELULayer([gap9_gelu_mapper]),
    'LayerNormalization':
        LayerNormLayer([gap9_layer_norm_mapper]),
    'MaxPool':
        MaxPoolLayer([gap9_max_pool2d_mapper]),
    'RequantizediGELU':
        RQSiGELULayer([gap9_rq_gelu_int8_mapper]),
    'RQIntegerDiv':
        RQIntegerDivLayer([gap9_rq_integer_div_mapper]),
    'MatMul':
        MatMulLayer([gap9_mat_mul_mapper]),
    'IntegerMean':
        ReduceMeanLayer([gap9_reduce_mean_mapper]),
    'iSoftmax':
        SoftmaxLayer([gap9_softmax_int8_mapper]),
    'Softmax':
        SoftmaxLayer([gap9_softmax_mapper]),
    'ReduceMean':
        ReduceMeanLayer([gap9_reduce_mean_mapper]),
    'ReduceSum':
        ReduceSumLayer([gap9_reduce_sum_mapper]),
    'RequantShift':
        RequantShiftLayer([gap9_uniform_requant_shift_mapper, gap9_requant_shift_mapper]),
    'Add':
        AddLayer([gap9_add_mapper]),
    'Flatten':
        ReshapeLayer([gap9_flatten_mapper]),
    'Gather':
        GatherLayer([gap9_gather_mapper]),
    'Mul':
        MulLayer([gap9_mul_mapper]),
    'Pad':
        PadLayer([gap9_pad1d_mapper, gap9_pad2d_mapper]),
    'Relu':
        ReluLayer([gap9_relu_mapper]),
    'Reshape':
        ReshapeLayer([gap9_reshape_mapper]),
    'Squeeze':
        ReshapeLayer([gap9_unsqueeze_mapper]),
    'Transpose':
        TransposeLayer([gap9_transpose_mapper]),
    'Unsqueeze':
        ReshapeLayer([gap9_unsqueeze_mapper]),
    'Slice':
        SliceLayer([gap9_slice_mapper, gap9_dma_slice_mapper]),
    'RequantizedAdd':
        AddLayer([gap9_rq_add_mapper]),
    'Concat':
        ConcatLayer([gap9_concat_mapper]),
    'iRMSNorm':
        iRMSNormLayer([gap9i_rms_norm_mapper]),
    'iHardswish':
        iHardswishLayer([gap9i_hardswish_mapper]),
    'RequantizediHardswish':
        RQSiHardswishLayer([gap9_rqs_i_hardswish_mapper]),
    'Quant':
        QuantLayer([gap9_quant_mapper]),
    'Dequant':
        QuantLayer([gap9_dequant_mapper]),
    'SoftmaxGrad':
        SoftmaxGradLayer([gap9_softmax_grad_mapper]),
    'SoftmaxCrossEntropyLoss':
        SoftmaxCrossEntropyLossLayer([gap9_softmax_cross_entropy_loss_mapper]),
    'SoftmaxCrossEntropyLossGrad':
        SoftmaxCrossEntropyLossGradLayer([gap9_softmax_cross_entropy_loss_grad_mapper]),
    'SGD':
        SGDLayer([gap9_sgd_mapper])
}


class GAP9VariableBuffer(VariableBuffer):

    init_template = allocate_template.gap9_l2_init_template
    # allocTemplate = AllocateTemplate.gap9L2AllocateTemplate
    # deallocTemplate = FreeTemplate.gap9L2LocalTemplate

    alloc_template = allocate_template.gap9_generic_allocate
    dealloc_template = free_template.gap9_generic_free

    def _buffer_representation(self):

        if hasattr(self, "_memoryLevel"):
            memory_level = self._memoryLevel
        else:
            memory_level = None

        return {
            "type": self._instance,
            "name": self.name,
            "size": int(np.prod(self.shape)),
            "_memoryLevel": memory_level
        }


class GAP9TransientBuffer(TransientBuffer):

    init_template = allocate_template.gap9_l2_init_template
    alloc_template = allocate_template.gap9_generic_allocate
    dealloc_template = free_template.gap9_generic_free

    # allocTemplate = AllocateTemplate.gap9L2AllocateTemplate
    # deallocTemplate = FreeTemplate.gap9L2GlobalTemplate

    def _buffer_representation(self):

        if hasattr(self, "_memoryLevel"):
            memory_level = self._memoryLevel
        else:
            memory_level = None

        return {"type": self._type, "name": self.name, "size": self.size, "_memoryLevel": memory_level}


class GAP9ConstantBuffer(ConstantBuffer):

    init_template = allocate_template.gap9_generic_global_init_template
    alloc_template = allocate_template.gap9_l2_global_allocate_template
    dealloc_template = free_template.gap9_l2_global_template

    def _buffer_representation(self):
        op_repr = super()._buffer_representation()

        if hasattr(self, "_memoryLevel"):
            memory_level = self._memoryLevel
        else:
            memory_level = None

        op_repr["_memoryLevel"] = memory_level

        return op_repr


class GAP9StructBuffer(StructBuffer):

    init_template = basic_allocate_template.reference_struct_init_template
    alloc_template = basic_allocate_template.reference_struct_allocate_template
    dealloc_template = NodeTemplate("")


_include_list = ["pmsis.h", "DeeployGAP9Math.h", "pulp_nn_kernels.h", "DeeployMchan.h"]


class GAP9ClusterEngine(PULPClusterEngine):

    def __init__(self,
                 name: str,
                 mapping = gap9_mapping,
                 init_code = "",
                 include_list = _include_list,
                 n_cores: int = 8) -> None:
        super().__init__(name, mapping, init_code, include_list, n_cores)


class GAP9Platform(DeploymentPlatform):

    def __init__(self,
                 engines = None,
                 variable_buffer = GAP9VariableBuffer,
                 constant_buffer = GAP9ConstantBuffer,
                 struct_buffer = GAP9StructBuffer,
                 transient_buffer = GAP9TransientBuffer) -> None:
        if engines is None:
            engines = [GAP9ClusterEngine("GAP9Cluster")]
        super().__init__(engines, variable_buffer, constant_buffer, struct_buffer, transient_buffer)


class MemoryGAP9Platform(MemoryPlatform):

    untiled_ops = ["add"]

    def __init__(self,
                 memory_hierarchy: MemoryHierarchy,
                 default_target_memory_level: MemoryLevel,
                 engines = None,
                 variable_buffer = GAP9VariableBuffer,
                 constant_buffer = GAP9ConstantBuffer,
                 struct_buffer = GAP9StructBuffer,
                 transient_buffer = GAP9TransientBuffer) -> None:
        if engines is None:
            engines = [GAP9ClusterEngine("GAP9Cluster")]
        super().__init__(memory_hierarchy, default_target_memory_level, engines, variable_buffer, constant_buffer,
                         struct_buffer, transient_buffer)

    def get_target_memory_level(self, node: gs.Node, tensor_name: str, ctxt: NetworkContext) -> str:
        if node.op in self.untiled_ops:
            return ctxt.lookup(tensor_name)._memoryLevel
        return super().get_target_memory_level(node, tensor_name, ctxt)


class MemoryGAP9PlatformWrapper(MemoryPlatformWrapper):

    untiled_ops = []

    def __init__(self, platform: GAP9Platform, memory_hierarchy: MemoryHierarchy,
                 default_target_memory_level: MemoryLevel):
        assert isinstance(platform, GAP9Platform), \
        f"Given platform is not an instance of GAP9Platform. Platform type: {type(platform).__name__}"
        super().__init__(platform, memory_hierarchy, default_target_memory_level)

    def get_target_memory_level(self, node: gs.Node, tensor_name: str, ctxt: NetworkContext) -> str:
        if node.op in self.untiled_ops:
            return ctxt.lookup(tensor_name)._memoryLevel
        return super().get_target_memory_level(node, tensor_name, ctxt)
