# SPDX-FileCopyrightText: 2025 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0


from Deeploy.DeeployTypes import ConstantBuffer, DeploymentEngine, DeploymentPlatform, NodeMapper, NodeTemplate, \
    StructBuffer, TopologyOptimizer, TransientBuffer, VariableBuffer
from Deeploy.Targets.Chimera.Templates import AllocateTemplate as ChimeraAllocateTemplate
from Deeploy.Targets.Generic.Bindings import basic_add_bindings
from Deeploy.Targets.Generic.Layers import AddLayer
from Deeploy.Targets.Generic.Parsers import AddParser
from Deeploy.Targets.Generic.Templates import AllocateTemplate as BasicAllocateTemplate

add_mapper = NodeMapper(AddParser(), basic_add_bindings)

chimera_mapping = {
    'Add': AddLayer([add_mapper]),
}


class ChimeraVariableBuffer(VariableBuffer):

    init_template = BasicAllocateTemplate.reference_init_template
    alloc_template = ChimeraAllocateTemplate.memory_island_allocate_template
    dealloc_template = ChimeraAllocateTemplate.memory_island_free_template


class ChimeraTransientBuffer(TransientBuffer):

    init_template = BasicAllocateTemplate.reference_init_template
    alloc_template = ChimeraAllocateTemplate.memory_island_allocate_template
    dealloc_template = ChimeraAllocateTemplate.memory_island_free_template


class ChimeraConstantBuffer(ConstantBuffer):

    init_template = BasicAllocateTemplate.reference_global_init_template
    alloc_template = BasicAllocateTemplate.reference_global_init_template
    dealloc_template = NodeTemplate("")


class ChimeraStructBuffer(StructBuffer):

    init_template = BasicAllocateTemplate.reference_struct_init_template
    alloc_template = BasicAllocateTemplate.reference_struct_allocate_template
    dealloc_template = NodeTemplate("")


chimera_optimizer = TopologyOptimizer(
    [
        # JUNGVI: Nothing for now
    ],
    name = "ChimeraOptimizer")

_include_list = [
    "uart.h",
    "DeeployChimeraMath.h",
]


class ChimeraHostEngine(DeploymentEngine):

    def __init__(self, name: str, mapping = chimera_mapping, init_code = "", include_list = _include_list) -> None:
        super().__init__(name, mapping, init_code, include_list)


class ChimeraPlatform(DeploymentPlatform):

    def __init__(self,
                 engines = None,
                 variable_buffer = ChimeraVariableBuffer,
                 constant_buffer = ChimeraConstantBuffer,
                 struct_buffer = ChimeraStructBuffer,
                 transient_buffer = ChimeraTransientBuffer,
                 include_list: list[str] = _include_list):
        if engines is None:
            engines = [ChimeraHostEngine("ChimeraHost")]
        super().__init__(engines, variable_buffer, constant_buffer, struct_buffer, transient_buffer)
