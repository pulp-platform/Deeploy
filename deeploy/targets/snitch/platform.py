# SPDX-FileCopyrightText: 2024 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

import numpy as np

from deeploy.abstract_data_types import Pointer, VoidType, pointer_class
from deeploy.deeploy_types import ConstantBuffer, DeploymentEngine, DeploymentPlatform, NodeMapper, NodeTemplate, \
    StructBuffer, TopologyOptimizer, TransientBuffer, VariableBuffer
from deeploy.targets.generic.bindings import basic_layer_norm_bindings, basic_pad1d_bindings, basic_pad2d_bindings, \
    basic_rq_integer_div_binding
from deeploy.targets.generic.layers import AddLayer, ConcatLayer, DivLayer, GatherLayer, GEMMLayer, HardSwishLayer, \
    LayerNormLayer, MatMulLayer, MulLayer, PadLayer, ReshapeLayer, RMSNormLayer, RQGEMMLayer, RQIntegerDivLayer, \
    SoftmaxLayer, TransposeLayer, iNoNormLayer
from deeploy.targets.generic.parsers import ConcatParser, GatherParser, MatMulParser, Pad1DParser, Pad2DParser, \
    ReshapeParser, RQAddParser, RQIntegerDivParser, SoftmaxParser, TransposeParser, UnsqueezeParser, iLayerNormParser, \
    iNoNormParser, iSoftmaxParser
from deeploy.targets.generic.templates import allocate_template as basic_allocate_template
from deeploy.targets.generic.topology_optimization_passes.passes import AddRequantMergePass, GEMMRequantMergePass, \
    IntegerDivRequantMergePass, MergeConstAddAndRequantPass, MergeTrueIntegerDivRequantShiftPass, RQSSplitPass, \
    SkipEmptyConcatPass, SkipUnityRequantPass, iGELURequantMergePass, iHardswishRequantMergePass
from deeploy.targets.pulpopen.platform import rq_add_mapper
from deeploy.targets.snitch.parsers import SnitchAddParser, SnitchDivParser, SnitchGEMMParser, SnitchHardSwishParser, \
    SnitchMulParser, SnitchRMSNormParser, SnitchRQGEMMParser
from deeploy.targets.snitch.templates import allocate_template, free_template
from deeploy.targets.snitch.tiler import snitch_add_tile_ready_bindings, snitch_concat_tiling_ready_bindings, \
    snitch_div_tiling_ready_bindings, snitch_gather_tiling_ready_bindings, snitch_gemm_tiling_ready_bindings, \
    snitch_hard_swish_tiling_ready_bindings, snitch_i_no_norm_tiling_ready_bindings, \
    snitch_i_softmax_tiling_ready_bindings, snitch_mat_mul_tiling_ready_bindings, snitch_mul_tiling_ready_bindings, \
    snitch_reshape_tiling_ready_bindings, snitch_rms_norm_tiling_ready_bindings, snitch_rq_add_tiling_ready_bindings, \
    snitch_rq_gemm_tiling_ready_bindings, snitch_transpose_tiling_ready_bindings

pad1d_mapper = NodeMapper(Pad1DParser(), basic_pad1d_bindings)
pad2d_mapper = NodeMapper(Pad2DParser(), basic_pad2d_bindings)
rq_integer_div_mapper = NodeMapper(RQIntegerDivParser(), [basic_rq_integer_div_binding])
i_layer_norm_mapper = NodeMapper(iLayerNormParser(), basic_layer_norm_bindings)

# All other mappers use TilingReadyBindings (works for both tiled and untiled)
gather_mapper = NodeMapper(GatherParser(), snitch_gather_tiling_ready_bindings)
unsqueeze_mapper = NodeMapper(UnsqueezeParser(), snitch_reshape_tiling_ready_bindings)
reshape_mapper = NodeMapper(ReshapeParser(), snitch_reshape_tiling_ready_bindings)
transpose_mapper = NodeMapper(TransposeParser(), snitch_transpose_tiling_ready_bindings)
concat_mapper = NodeMapper(ConcatParser(), snitch_concat_tiling_ready_bindings)
mat_mul_mapper = NodeMapper(MatMulParser(), snitch_mat_mul_tiling_ready_bindings)
gemm_mapper = NodeMapper(SnitchGEMMParser(), snitch_gemm_tiling_ready_bindings)
rq_gemm_mapper = NodeMapper(SnitchRQGEMMParser(), snitch_rq_gemm_tiling_ready_bindings)
i_softmax_mapper = NodeMapper(iSoftmaxParser(), snitch_i_softmax_tiling_ready_bindings)
softmax_mapper = NodeMapper(SoftmaxParser(), snitch_i_softmax_tiling_ready_bindings)
i_no_norm_mapper = NodeMapper(iNoNormParser(), snitch_i_no_norm_tiling_ready_bindings)
rq_add_mapper = NodeMapper(RQAddParser(), snitch_rq_add_tiling_ready_bindings)
add_mapper = NodeMapper(SnitchAddParser(), snitch_add_tile_ready_bindings)
rms_norm_mapper = NodeMapper(SnitchRMSNormParser(), snitch_rms_norm_tiling_ready_bindings)
hard_swish_mapper = NodeMapper(SnitchHardSwishParser(), snitch_hard_swish_tiling_ready_bindings)
div_mapper = NodeMapper(SnitchDivParser(), snitch_div_tiling_ready_bindings)
mul_mapper = NodeMapper(SnitchMulParser(), snitch_mul_tiling_ready_bindings)

snitch_mapping = {
    'RQIntegerDiv': RQIntegerDivLayer([rq_integer_div_mapper]),
    'Gather': GatherLayer([gather_mapper]),
    'Pad': PadLayer([pad1d_mapper, pad2d_mapper]),
    'Unsqueeze': ReshapeLayer([unsqueeze_mapper]),
    'MatMul': MatMulLayer([mat_mul_mapper]),
    'Gemm': GEMMLayer([gemm_mapper]),
    'RQGemm': RQGEMMLayer([rq_gemm_mapper]),
    'iSoftmax': SoftmaxLayer([i_softmax_mapper]),
    'Softmax': SoftmaxLayer([softmax_mapper]),
    'iNoNorm': iNoNormLayer([i_no_norm_mapper]),
    'iLayerNorm': LayerNormLayer([i_layer_norm_mapper]),
    'RequantizedAdd': AddLayer([rq_add_mapper]),
    'Add': AddLayer([add_mapper]),
    'RMSNorm': RMSNormLayer([rms_norm_mapper]),
    'HardSwish': HardSwishLayer([hard_swish_mapper]),
    'Div': DivLayer([div_mapper]),
    'Mul': MulLayer([mul_mapper]),
    'Reshape': ReshapeLayer([reshape_mapper]),
    'Transpose': TransposeLayer([transpose_mapper]),
    'Concat': ConcatLayer([concat_mapper]),
}


class SnitchVariableBuffer(VariableBuffer):

    init_template = allocate_template.snitch_l2_init_template
    alloc_template = allocate_template.snitch_generic_guarded_allocate
    dealloc_template = free_template.snitch_generic_free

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


class SnitchTransientBuffer(TransientBuffer):

    init_template = allocate_template.snitch_l2_init_template
    alloc_template = allocate_template.snitch_generic_guarded_allocate
    dealloc_template = free_template.snitch_generic_free

    # allocTemplate = AllocateTemplate.snitchL2AllocateTemplate
    # deallocTemplate = FreeTemplate.snitchL2GlobalTemplate

    def _buffer_representation(self):

        if hasattr(self, "_memoryLevel"):
            memory_level = self._memoryLevel
        else:
            memory_level = None

        return {"type": self._type, "name": self.name, "size": self.size, "_memoryLevel": memory_level}


class SnitchConstantBuffer(ConstantBuffer):

    init_template = allocate_template.snitch_generic_global_init_template
    alloc_template = allocate_template.snitch_l2_global_allocate_template
    dealloc_template = free_template.snitch_l2_global_template

    def __init__(self, name: str = '', shape = [1], values = [0]):
        super().__init__(name, shape, values)
        # Initialize _type with a default value to prevent AttributeError
        # The actual type will be set later via annotateType
        self._type: type[Pointer] = pointer_class(VoidType)

    def _buffer_representation(self):
        op_repr = super()._buffer_representation()

        if hasattr(self, "_memoryLevel"):
            memory_level = self._memoryLevel
        else:
            memory_level = None

        op_repr["_memoryLevel"] = memory_level

        return op_repr


class SnitchStructBuffer(StructBuffer):

    init_template = basic_allocate_template.reference_struct_init_template
    alloc_template = basic_allocate_template.reference_struct_allocate_template
    dealloc_template = NodeTemplate("")


snitch_optimizer = TopologyOptimizer([
    SkipEmptyConcatPass(),
    SkipUnityRequantPass(previous_op_regex = "Concat", num_inputs = 2),
    SkipUnityRequantPass(previous_op_regex = "Reshape|Transpose", num_inputs = 1),
    SkipUnityRequantPass(previous_op_regex = "Reshape|Transpose", num_inputs = 1),
    RQSSplitPass(),
    MergeTrueIntegerDivRequantShiftPass(),
    IntegerDivRequantMergePass(),
    iGELURequantMergePass(),
    iHardswishRequantMergePass(),
    MergeConstAddAndRequantPass(),
    AddRequantMergePass(),
    GEMMRequantMergePass(),
],
                                     name = "SnitchOptimizer")

_include_list = [
    "snrt.h",
    "DeeploySnitchMath.h",
]


class SnitchClusterEngine(DeploymentEngine):

    def __init__(self, name: str, mapping = snitch_mapping, init_code = "", include_list = _include_list) -> None:
        super().__init__(name, mapping, init_code, include_list)


class SnitchPlatform(DeploymentPlatform):

    def __init__(self,
                 engines = [SnitchClusterEngine("SnitchCluster")],
                 variable_buffer = SnitchVariableBuffer,
                 constant_buffer = SnitchConstantBuffer,
                 struct_buffer = SnitchStructBuffer,
                 transient_buffer = SnitchTransientBuffer,
                 include_list: list[str] = _include_list):
        super().__init__(engines, variable_buffer, constant_buffer, struct_buffer, transient_buffer)
