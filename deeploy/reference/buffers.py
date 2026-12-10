# SPDX-FileCopyrightText: 2024 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

from deeploy import ConstantBuffer, NodeTemplate, StructBuffer, TransientBuffer, VariableBuffer
from deeploy.reference.templates import allocate_template, free_template

__all__ = [
    "ReferenceConstantBuffer",
    "ReferenceStructBuffer",
    "ReferenceTransientBuffer",
    "ReferenceVariableBuffer",
]


class ReferenceVariableBuffer(VariableBuffer):

    init_template = allocate_template.reference_init_template
    alloc_template = allocate_template.reference_allocate_template
    dealloc_template = free_template.reference_local_template


class ReferenceTransientBuffer(TransientBuffer):

    init_template = allocate_template.reference_init_template
    alloc_template = allocate_template.reference_allocate_template
    dealloc_template = free_template.reference_local_template


class ReferenceConstantBuffer(ConstantBuffer):

    init_template = allocate_template.reference_global_init_template
    alloc_template = allocate_template.reference_global_allocate_template
    dealloc_template = free_template.reference_global_template


class ReferenceStructBuffer(StructBuffer):

    init_template = allocate_template.reference_struct_init_template
    alloc_template = allocate_template.reference_struct_allocate_template
    dealloc_template = NodeTemplate("")
