# SPDX-FileCopyrightText: 2023 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import onnx_graphsurgeon as gs

from deeploy.common.optimization_passes.topology_optimization_passes.lowering_optimization_passes import \
    RemoveEmptyConvBiasPass, RemoveOnlySingletonReduceMeanPass
from deeploy.deeploy_types import ConstantBuffer, DeploymentEngine, DeploymentPlatform, NetworkContext, NodeMapper, \
    NodeTemplate, StructBuffer, TopologyOptimizer, TransientBuffer, VariableBuffer
from deeploy.memory_hierarchy.memory_levels import MemoryHierarchy, MemoryLevel
from deeploy.memory_hierarchy.network_deployers.memory_level_deployer import MemoryPlatform, MemoryPlatformWrapper
from deeploy.targets.generic.bindings import basic_gemm_bindings, basic_rq_integer_div_binding
from deeploy.targets.generic.layers import AddLayer, BatchNormalizationLayer, ConcatLayer, ConvLayer, \
    ConvTransposeLayer, GatherLayer, GELUGradLayer, GELULayer, GEMMLayer, LayerNormGradLayer, LayerNormLayer, \
    MatMulLayer, MaxPoolLayer, MulLayer, PadLayer, QuantLayer, ReduceLogSumExpLayer, ReduceMeanLayer, ReduceSumLayer, \
    ReluLayer, RequantShiftLayer, ReshapeLayer, RQIntegerDivLayer, RQSiGELULayer, RQSiHardswishLayer, SGDLayer, \
    SliceLayer, SoftmaxCrossEntropyLossGradLayer, SoftmaxCrossEntropyLossLayer, SoftmaxGradLayer, SoftmaxLayer, \
    TransposeLayer, iHardswishLayer, iRMSNormLayer
from deeploy.targets.generic.parsers import AddParser, BatchNormParser, ConcatParser, DequantParser, FlattenParser, \
    GatherParser, GELUGradParser, GELUParser, GEMMParser, LayerNormGradParser, LayerNormParser, MatMulParser, \
    MaxPool1DParser, MaxPool2DParser, MulParser, Pad1DParser, Pad2DParser, QuantParser, ReduceLogSumExpParser, \
    ReduceSumParser, ReluParser, RequantShiftParser, ReshapeParser, RQAddParser, RQIntegerDivParser, RQSiGELUParser, \
    RQSiHardswishParser, SGDParser, SliceParser, SoftmaxCrossEntropyLossGradParser, SoftmaxCrossEntropyLossParser, \
    SoftmaxGradParser, SoftmaxParser, TransposeParser, UniformRequantShiftParser, UnsqueezeParser, iHardswishParser, \
    iRMSNormParser, iSoftmaxParser
from deeploy.targets.generic.templates import allocate_template as basic_allocate_template
from deeploy.targets.generic.topology_optimization_passes.passes import DequantPatternPass, \
    IntegerDivRequantMergePass, MergeConstAddAndRequantPass, MergeTrueIntegerDivRequantShiftPass, QuantPatternPass, \
    RQSSplitPass, SkipEmptyConcatPass, SkipUnityRequantPass, iGELURequantMergePass, iHardswishRequantMergePass
from deeploy.targets.pulpopen.bindings import basic_dequant_bindings, basic_quant_bindings, pulp_dma_slice_bindings, \
    pulp_dw_conv1d_binding
from deeploy.targets.pulpopen.layers import PULPRQSConvLayer, PULPRQSGEMMLayer
from deeploy.targets.pulpopen.parsers import PULPConv1DParser, PULPConv2DParser, PULPConvTranspose2DParser, \
    PULPDWConv1DParser, PULPDWConv2DParser, PULPFPConv2DParser, PULPFPDWConv2DParser, PULPGEMMParser, \
    PULPMatrixVecParser, PULPPWConv2DParser, PULPReduceMeanParser, PULPStemConv2DParser, PULPTallGEMMParser
from deeploy.targets.pulpopen.templates import allocate_template, free_template
from deeploy.targets.pulpopen.tiler import pulp_add_tiling_ready_bindings, pulp_batch_norm_tiling_ready_bindings, \
    pulp_concat_tiling_ready_bindings, pulp_conv2d_tiling_ready_bindings, pulp_conv_transpose2d_tiling_ready_bindings, \
    pulp_dw_conv2d_tiling_ready_bindings, pulp_flatten_tiling_ready_bindings, pulp_fp_gelu_grad_tiling_ready_bindings, \
    pulp_fp_gelu_tiling_ready_bindings, pulp_fp_gemm_tiling_ready_bindings, pulp_gather_tiling_ready_bindings, \
    pulp_i_hardswish_tiling_ready_bindings, pulp_i_rms_norm_tiling_ready_bindings, \
    pulp_i_rqs_gelu_tiling_ready_bindings, pulp_layernorm_grad_tiling_ready_bindings, \
    pulp_layernorm_tiling_ready_bindings, pulp_mat_mul_tiling_ready_bindings, pulp_max_pool1d_tiling_ready_bindings, \
    pulp_max_pool2d_tiling_ready_bindings, pulp_mul_tiling_ready_bindings, pulp_pad1d_tiling_ready_bindings, \
    pulp_pad2d_tiling_ready_bindings, pulp_reduce_log_sum_exp_tiling_ready_bindings, \
    pulp_reduce_mean_tiling_ready_bindings, pulp_reduce_sum_tiling_ready_bindings, pulp_relu_tiling_ready_bindings, \
    pulp_rq_add_tiling_ready_bindings, pulp_rqs_conv1d_tiling_ready_bindings, pulp_rqs_conv2d_tiling_ready_bindings, \
    pulp_rqs_dw_conv2d_tiling_ready_bindings, pulp_rqs_gemm_tiling_ready_bindings, \
    pulp_rqs_i_hardswish_tiling_ready_bindings, pulp_rqs_matrix_vec_tiling_ready_bindings, \
    pulp_rqs_pw_conv2d_tiling_ready_bindings, pulp_rqs_stem_conv2d_tiling_ready_bindings, \
    pulp_rqs_tall_gemm_tiling_ready_bindings, pulp_rqs_tiling_ready_bindings, pulp_sgd_tiling_ready_bindings, \
    pulp_slice_tiling_ready_bindings, pulp_softmax_cross_entropy_grad_tiling_ready_bindings, \
    pulp_softmax_cross_entropy_tiling_ready_bindings, pulp_softmax_grad_tiling_ready_bindings, \
    pulp_softmax_tiling_ready_bindings, pulp_transpose_tiling_ready_bindings, pulp_uniform_rqs_tiling_ready_bindings
from deeploy.targets.pulpopen.topology_optimization_passes.passes import PULPAddRequantMergePass, \
    PULPConvRequantMergePass, PULPGEMMRequantMergePass, PULPMatMulRequantMergePass

rq_add_mapper = NodeMapper(RQAddParser(), pulp_rq_add_tiling_ready_bindings)
add_mapper = NodeMapper(AddParser(), pulp_add_tiling_ready_bindings)
flatten_mapper = NodeMapper(FlattenParser(), pulp_flatten_tiling_ready_bindings)
gelu_mapper = NodeMapper(GELUParser(), pulp_fp_gelu_tiling_ready_bindings)
gelu_grad_mapper = NodeMapper(GELUGradParser(), pulp_fp_gelu_grad_tiling_ready_bindings)
gather_mapper = NodeMapper(GatherParser(), pulp_gather_tiling_ready_bindings)
mul_mapper = NodeMapper(MulParser(), pulp_mul_tiling_ready_bindings)
pad1d_mapper = NodeMapper(Pad1DParser(), pulp_pad1d_tiling_ready_bindings)
pad2d_mapper = NodeMapper(Pad2DParser(), pulp_pad2d_tiling_ready_bindings)
reshape_mapper = NodeMapper(ReshapeParser(), pulp_flatten_tiling_ready_bindings)
transpose_mapper = NodeMapper(TransposeParser(), pulp_transpose_tiling_ready_bindings)
unsqueeze_mapper = NodeMapper(UnsqueezeParser(), pulp_flatten_tiling_ready_bindings)

requant_shift_mapper = NodeMapper(RequantShiftParser(), pulp_rqs_tiling_ready_bindings)
uniform_requant_shift_mapper = NodeMapper(UniformRequantShiftParser(), pulp_uniform_rqs_tiling_ready_bindings)

reduce_mean_mapper = NodeMapper(PULPReduceMeanParser(), pulp_reduce_mean_tiling_ready_bindings)
reduce_log_sum_exp_mapper = NodeMapper(ReduceLogSumExpParser(), pulp_reduce_log_sum_exp_tiling_ready_bindings)
reduce_sum_mapper = NodeMapper(ReduceSumParser(), pulp_reduce_sum_tiling_ready_bindings)
mat_mul_mapper = NodeMapper(MatMulParser(), pulp_mat_mul_tiling_ready_bindings)
rq_integer_div_mapper = NodeMapper(RQIntegerDivParser(), [basic_rq_integer_div_binding])
rq_gelu_int8_mapper = NodeMapper(RQSiGELUParser(), pulp_i_rqs_gelu_tiling_ready_bindings)

conv1d_mapper = NodeMapper(PULPConv1DParser(), pulp_rqs_conv1d_tiling_ready_bindings)
dw_conv1d_mapper = NodeMapper(PULPDWConv1DParser(), [pulp_dw_conv1d_binding])
fp_conv2d_mapper = NodeMapper(PULPFPConv2DParser(), pulp_conv2d_tiling_ready_bindings)
conv2d_mapper = NodeMapper(PULPConv2DParser(), pulp_rqs_conv2d_tiling_ready_bindings)
pw_conv2d_mapper = NodeMapper(PULPPWConv2DParser(), pulp_rqs_pw_conv2d_tiling_ready_bindings)
stem_conv2d_mapper = NodeMapper(PULPStemConv2DParser(), pulp_rqs_stem_conv2d_tiling_ready_bindings)
fp_dw_conv2d_mapper = NodeMapper(PULPFPDWConv2DParser(), pulp_dw_conv2d_tiling_ready_bindings)
dw_conv2d_mapper = NodeMapper(PULPDWConv2DParser(), pulp_rqs_dw_conv2d_tiling_ready_bindings)
conv_transpose2d_mapper = NodeMapper(PULPConvTranspose2DParser(), pulp_conv_transpose2d_tiling_ready_bindings)
gemm_mapper = NodeMapper(PULPGEMMParser(), pulp_rqs_gemm_tiling_ready_bindings)
float_gemm_mapper = NodeMapper(GEMMParser(), pulp_fp_gemm_tiling_ready_bindings)
matrix_vec_mapper = NodeMapper(PULPMatrixVecParser(), pulp_rqs_matrix_vec_tiling_ready_bindings)
tall_gemm_mapper = NodeMapper(PULPTallGEMMParser(), pulp_rqs_tall_gemm_tiling_ready_bindings)
max_pool1d_mapper = NodeMapper(MaxPool1DParser(), pulp_max_pool1d_tiling_ready_bindings)
max_pool2d_mapper = NodeMapper(MaxPool2DParser(), pulp_max_pool2d_tiling_ready_bindings)
layer_norm_mapper = NodeMapper(LayerNormParser(), pulp_layernorm_tiling_ready_bindings)
layer_norm_grad_mapper = NodeMapper(LayerNormGradParser(), pulp_layernorm_grad_tiling_ready_bindings)
relu_mapper = NodeMapper(ReluParser(), pulp_relu_tiling_ready_bindings)
softmax_mapper = NodeMapper(SoftmaxParser(), pulp_softmax_tiling_ready_bindings)
softmax_grad_mapper = NodeMapper(SoftmaxGradParser(), pulp_softmax_grad_tiling_ready_bindings)
softmax_int8_mapper = NodeMapper(iSoftmaxParser(), pulp_softmax_tiling_ready_bindings)

concat_mapper = NodeMapper(ConcatParser(), pulp_concat_tiling_ready_bindings)

dma_slice_mapper = NodeMapper(SliceParser(), pulp_dma_slice_bindings)

slice_mapper = NodeMapper(SliceParser(), pulp_slice_tiling_ready_bindings)

i_rms_norm_mapper = NodeMapper(iRMSNormParser(), pulp_i_rms_norm_tiling_ready_bindings)

i_hardswish_mapper = NodeMapper(iHardswishParser(), pulp_i_hardswish_tiling_ready_bindings)
rqs_i_hardswish_mapper = NodeMapper(RQSiHardswishParser(), pulp_rqs_i_hardswish_tiling_ready_bindings)
softmax_cross_entropy_loss_mapper = NodeMapper(SoftmaxCrossEntropyLossParser(),
                                               pulp_softmax_cross_entropy_tiling_ready_bindings)
softmax_cross_entropy_loss_grad_mapper = NodeMapper(SoftmaxCrossEntropyLossGradParser(),
                                                    pulp_softmax_cross_entropy_grad_tiling_ready_bindings)
sgd_mapper = NodeMapper(SGDParser(), pulp_sgd_tiling_ready_bindings)
quant_mapper = NodeMapper(QuantParser(), basic_quant_bindings)
dequant_mapper = NodeMapper(DequantParser(), basic_dequant_bindings)
gemm_dequant_mapper = NodeMapper(PULPGEMMParser(), basic_gemm_bindings)
# the stem and pointwise gates are narrower, so both are tried before the dense one
rqs_conv_mappers = [
    stem_conv2d_mapper, pw_conv2d_mapper, conv2d_mapper, dw_conv2d_mapper, conv1d_mapper, dw_conv1d_mapper
]

batch_normalization_mapper = NodeMapper(BatchNormParser(), pulp_batch_norm_tiling_ready_bindings)

pulp_mapping = {
    'Conv': ConvLayer([fp_conv2d_mapper, fp_dw_conv2d_mapper]),
    'ConvTranspose': ConvTransposeLayer([conv_transpose2d_mapper]),
    'RequantizedConv': PULPRQSConvLayer(rqs_conv_mappers),
    'RequantizedGemm': PULPRQSGEMMLayer([matrix_vec_mapper, tall_gemm_mapper, gemm_mapper]),
    'Gemm': GEMMLayer([float_gemm_mapper, gemm_dequant_mapper]),
    'Gelu': GELULayer([gelu_mapper]),
    'GeluGrad': GELUGradLayer([gelu_grad_mapper]),
    'LayerNormalization': LayerNormLayer([layer_norm_mapper]),
    'LayerNormalizationGrad': LayerNormGradLayer([layer_norm_grad_mapper]),
    'MaxPool': MaxPoolLayer([max_pool1d_mapper, max_pool2d_mapper]),
    'RequantizediGELU': RQSiGELULayer([rq_gelu_int8_mapper]),
    'RQIntegerDiv': RQIntegerDivLayer([rq_integer_div_mapper]),
    'MatMul': MatMulLayer([mat_mul_mapper]),
    'IntegerMean': ReduceMeanLayer([reduce_mean_mapper]),
    'iSoftmax': SoftmaxLayer([softmax_int8_mapper]),
    'Softmax': SoftmaxLayer([softmax_mapper]),
    'ReduceMean': ReduceMeanLayer([reduce_mean_mapper]),
    'ReduceLogSumExp': ReduceLogSumExpLayer([reduce_log_sum_exp_mapper]),
    'ReduceSum': ReduceSumLayer([reduce_sum_mapper]),
    'RequantShift': RequantShiftLayer([uniform_requant_shift_mapper, requant_shift_mapper]),
    'Add': AddLayer([add_mapper]),
    'Flatten': ReshapeLayer([flatten_mapper]),
    'Gather': GatherLayer([gather_mapper]),
    'Mul': MulLayer([mul_mapper]),
    'Pad': PadLayer([pad1d_mapper, pad2d_mapper]),
    'Relu': ReluLayer([relu_mapper]),
    'Reshape': ReshapeLayer([reshape_mapper]),
    'Squeeze': ReshapeLayer([unsqueeze_mapper]),
    'Transpose': TransposeLayer([transpose_mapper]),
    'Unsqueeze': ReshapeLayer([unsqueeze_mapper]),
    'Slice': SliceLayer([slice_mapper, dma_slice_mapper]),
    'RequantizedAdd': AddLayer([rq_add_mapper]),
    'Concat': ConcatLayer([concat_mapper]),
    'iRMSNorm': iRMSNormLayer([i_rms_norm_mapper]),
    'iHardswish': iHardswishLayer([i_hardswish_mapper]),
    'RequantizediHardswish': RQSiHardswishLayer([rqs_i_hardswish_mapper]),
    'Quant': QuantLayer([quant_mapper]),
    'Dequant': QuantLayer([dequant_mapper]),
    'BatchNormalization': BatchNormalizationLayer([batch_normalization_mapper]),
    'SoftmaxGrad': SoftmaxGradLayer([softmax_grad_mapper]),
    'SoftmaxCrossEntropyLoss': SoftmaxCrossEntropyLossLayer([softmax_cross_entropy_loss_mapper]),
    'SoftmaxCrossEntropyLossGrad': SoftmaxCrossEntropyLossGradLayer([softmax_cross_entropy_loss_grad_mapper]),
    'SGD': SGDLayer([sgd_mapper])
}


class PULPVariableBuffer(VariableBuffer):

    init_template = allocate_template.pulp_l2_init_template
    # allocTemplate = AllocateTemplate.pulpL2AllocateTemplate
    # deallocTemplate = FreeTemplate.pulpL2LocalTemplate

    alloc_template = allocate_template.pulp_generic_allocate
    dealloc_template = free_template.pulp_generic_free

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


class PULPTransientBuffer(TransientBuffer):

    init_template = allocate_template.pulp_l2_init_template
    alloc_template = allocate_template.pulp_generic_allocate
    dealloc_template = free_template.pulp_generic_free

    # allocTemplate = AllocateTemplate.pulpL2AllocateTemplate
    # deallocTemplate = FreeTemplate.pulpL2GlobalTemplate

    def _buffer_representation(self):

        if hasattr(self, "_memoryLevel"):
            memory_level = self._memoryLevel
        else:
            memory_level = None

        return {"type": self._type, "name": self.name, "size": self.size, "_memoryLevel": memory_level}


class PULPConstantBuffer(ConstantBuffer):

    init_template = allocate_template.pulp_generic_global_init_template
    alloc_template = allocate_template.pulp_l2_global_allocate_template
    dealloc_template = free_template.pulp_l2_global_template

    def _buffer_representation(self):
        op_repr = super()._buffer_representation()

        if hasattr(self, "_memoryLevel"):
            memory_level = self._memoryLevel
        else:
            memory_level = None

        op_repr["_memoryLevel"] = memory_level

        return op_repr


class PULPStructBuffer(StructBuffer):

    init_template = basic_allocate_template.reference_struct_init_template
    alloc_template = basic_allocate_template.reference_struct_allocate_template
    dealloc_template = NodeTemplate("")


pulp_optimizer = TopologyOptimizer([
    QuantPatternPass(),
    DequantPatternPass(),
    SkipEmptyConcatPass(),
    SkipUnityRequantPass(previous_op_regex = "Concat", num_inputs = 2),
    SkipUnityRequantPass(previous_op_regex = "Reshape|Transpose", num_inputs = 1),
    SkipUnityRequantPass(previous_op_regex = "Reshape|Transpose", num_inputs = 1),
    RQSSplitPass(),
    MergeTrueIntegerDivRequantShiftPass(),
    IntegerDivRequantMergePass(),
    iGELURequantMergePass(),
    iHardswishRequantMergePass(),
    PULPConvRequantMergePass(),
    MergeConstAddAndRequantPass(),
    PULPGEMMRequantMergePass(),
    PULPMatMulRequantMergePass(),
    PULPAddRequantMergePass(),
    RemoveEmptyConvBiasPass(),
    RemoveOnlySingletonReduceMeanPass(),
],
                                   name = "PULPOptimizer")

# SCHEREMO: stdint is included before pulp_nn_kernels.h because it is supposed to be included in there, but isn't...
_include_list = [
    "pmsis.h", "stdint.h", "pulp_nn_kernels.h", "DeeployPULPMath.h", "mchan_siracusa.h", "dory_mem.h", "bsp/ram.h",
    "perf_utils.h"
]


class PULPClusterEngine(DeploymentEngine):

    def __init__(self,
                 name: str,
                 mapping = pulp_mapping,
                 init_code = "",
                 include_list = _include_list,
                 n_cores: int = 8) -> None:
        super().__init__(name, mapping, init_code, include_list)
        self.n_cores = n_cores


class PULPPlatform(DeploymentPlatform):

    def __init__(self,
                 engines = None,
                 variable_buffer = PULPVariableBuffer,
                 constant_buffer = PULPConstantBuffer,
                 struct_buffer = PULPStructBuffer,
                 transient_buffer = PULPTransientBuffer) -> None:
        if engines is None:
            engines = [PULPClusterEngine("PULPCluster")]
        super().__init__(engines, variable_buffer, constant_buffer, struct_buffer, transient_buffer)


class MemoryPULPPlatform(MemoryPlatform):

    untiled_ops = ["add"]

    def __init__(self,
                 memory_hierarchy: MemoryHierarchy,
                 default_target_memory_level: MemoryLevel,
                 engines = None,
                 variable_buffer = PULPVariableBuffer,
                 constant_buffer = PULPConstantBuffer,
                 struct_buffer = PULPStructBuffer,
                 transient_buffer = PULPTransientBuffer) -> None:
        if engines is None:
            engines = [PULPClusterEngine("PULPCluster")]
        super().__init__(memory_hierarchy, default_target_memory_level, engines, variable_buffer, constant_buffer,
                         struct_buffer, transient_buffer)

    def get_target_memory_level(self, node: gs.Node, tensor_name: str, ctxt: NetworkContext) -> str:
        if node.op in self.untiled_ops:
            return ctxt.lookup(tensor_name)._memoryLevel
        return super().get_target_memory_level(node, tensor_name, ctxt)


class MemoryPULPPlatformWrapper(MemoryPlatformWrapper):

    untiled_ops = ["add"]

    def __init__(self, platform: PULPPlatform, memory_hierarchy: MemoryHierarchy,
                 default_target_memory_level: MemoryLevel):
        assert isinstance(platform, PULPPlatform), \
        f"Given platform is not an instance of PULPPlatform. Platform type: {type(platform).__name__}"
        super().__init__(platform, memory_hierarchy, default_target_memory_level)

    def get_target_memory_level(self, node: gs.Node, tensor_name: str, ctxt: NetworkContext) -> str:
        if node.op in self.untiled_ops:
            return ctxt.lookup(tensor_name)._memoryLevel
        return super().get_target_memory_level(node, tensor_name, ctxt)
