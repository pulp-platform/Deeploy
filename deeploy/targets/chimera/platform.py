# SPDX-FileCopyrightText: 2025 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0


from deeploy.deeploy_types import ConstantBuffer, DeploymentEngine, DeploymentPlatform, NodeMapper, NodeTemplate, \
    StructBuffer, TopologyOptimizer, TransientBuffer, VariableBuffer
from deeploy.targets.chimera.templates import allocate_template as chimera_allocate_template
from deeploy.targets.generic.bindings import basic_add_bindings
from deeploy.targets.generic.layers import AddLayer
from deeploy.targets.generic.parsers import AddParser
from deeploy.targets.generic.templates import allocate_template as basic_allocate_template

add_mapper = NodeMapper(AddParser(), basic_add_bindings)

chimera_mapping = {
    'Add': AddLayer([add_mapper]),
}


class ChimeraVariableBuffer(VariableBuffer):

    init_template = basic_allocate_template.reference_init_template
    alloc_template = chimera_allocate_template.memory_island_allocate_template
    dealloc_template = chimera_allocate_template.memory_island_free_template


class ChimeraTransientBuffer(TransientBuffer):

    init_template = basic_allocate_template.reference_init_template
    alloc_template = chimera_allocate_template.memory_island_allocate_template
    dealloc_template = chimera_allocate_template.memory_island_free_template


class ChimeraConstantBuffer(ConstantBuffer):

    init_template = basic_allocate_template.reference_global_init_template
    alloc_template = basic_allocate_template.reference_global_init_template
    dealloc_template = NodeTemplate("")


class ChimeraStructBuffer(StructBuffer):

    init_template = basic_allocate_template.reference_struct_init_template
    alloc_template = basic_allocate_template.reference_struct_allocate_template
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
