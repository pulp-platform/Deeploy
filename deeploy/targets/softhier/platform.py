# SPDX-FileCopyrightText: 2025 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

import numpy as np

from deeploy.deeploy_types import ConstantBuffer, DeploymentEngine, DeploymentPlatform, NodeMapper, NodeTemplate, \
    StructBuffer, TopologyOptimizer, TransientBuffer, VariableBuffer
from deeploy.targets.generic.bindings import basic_add_bindings
from deeploy.targets.generic.layers import AddLayer
from deeploy.targets.generic.parsers import AddParser
from deeploy.targets.softhier.templates import allocate_template, free_template

# Basic bindings
add_mapper = NodeMapper(AddParser(), basic_add_bindings)

# Dummy nodes are intended for development purposes only!
# They should always generate compiler errors to not accidentally end up in production code
# DummyMapper = NodeMapper(DummyParser(), [DummyBinding])

softhier_l_mapping = {'Add': AddLayer([add_mapper])}


class SoftHierVariableBuffer(VariableBuffer):

    init_template = allocate_template.softhier_init_template
    alloc_template = allocate_template.softhier_allocate_template
    dealloc_template = free_template.softhier_local_template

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


class SoftHierTransientBuffer(TransientBuffer):

    init_template = allocate_template.softhier_init_template
    alloc_template = allocate_template.softhier_allocate_template
    dealloc_template = free_template.softhier_local_template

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


class SoftHierConstantBuffer(ConstantBuffer):

    init_template = allocate_template.softhier_global_init_template
    alloc_template = allocate_template.softhier_global_allocate_template
    dealloc_template = free_template.softhier_global_template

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


class SoftHierStructBuffer(StructBuffer):

    init_template = allocate_template.softhier_struct_init_template
    alloc_template = allocate_template.softhier_struct_allocate_template
    dealloc_template = NodeTemplate("")


softhier_optimizer = TopologyOptimizer([], name = "SoftHierOptimizer")
include_list = ["DeeployBasicMath.h", "flex_alloc_api.h"]


class SoftHierEngine(DeploymentEngine):

    def __init__(self,
                 name: str,
                 mapping = softhier_l_mapping,
                 init_code: str = "",
                 include_list = include_list) -> None:
        super().__init__(name, mapping, init_code, include_list)


class SoftHierPlatform(DeploymentPlatform):

    def __init__(self,
                 engines = None,
                 variable_buffer = SoftHierVariableBuffer,
                 constant_buffer = SoftHierConstantBuffer,
                 struct_buffer = SoftHierStructBuffer,
                 transient_buffer = SoftHierTransientBuffer):
        if engines is None:
            engines = [SoftHierEngine("SoftHier")]
        super().__init__(engines, variable_buffer, constant_buffer, struct_buffer, transient_buffer)
