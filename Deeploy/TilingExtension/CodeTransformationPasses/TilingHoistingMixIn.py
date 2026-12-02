# SPDX-FileCopyrightText: 2025 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

import math
from collections.abc import Mapping, Sequence
from typing import TypeVar

import Deeploy.CommonExtensions.DataTypes as BasicDataTypes
from Deeploy.AbstractDataTypes import BaseType, VoidType, pointer_class
from Deeploy.DeeployTypes import ConstantBuffer, NetworkContext, NodeTemplate, OperatorRepresentation, VariableBuffer, \
    _ReferenceBuffer
from Deeploy.TilingExtension.MemoryConstraints import TensorMemoryConstraint
from Deeploy.TilingExtension.TilingCodegen import TilingSchedule

KT = TypeVar('KT')
vt = TypeVar('vt')


def dict_of_arrays(array_of_dicts: Sequence[Mapping[KT, vt]]) -> Mapping[KT, list[vt]]:
    ret: Mapping[KT, list[vt]] = {}
    for i, _dict in enumerate(array_of_dicts):
        if i == 0:
            ret.update({key: [value] for key, value in _dict.items()})
        else:
            assert set(ret.keys()) == set(_dict.keys()), "Keys should be the same"
            for key, value in _dict.items():
                ret[key].append(value)
    return ret


class TilingHoistingMixIn:

    # JUNGVI: This attributes is here to override manually where the tiling informations are stored.
    # It is useful for debugging purposes but too nice to expose to the CLI.
    tile_control_table_memory_level: str | None = None

    _DEFAULT_HOIST_PREFIX = "TILING_CODEGEN_"

    def __init__(self, memory: str) -> None:
        self.memory = memory
        self._prefix = None

    def _init_prefix(self, node_name: str) -> None:
        self._prefix = f"{self._DEFAULT_HOIST_PREFIX}{self.memory}_{node_name}_"

    def _deinit_prefix(self) -> None:
        self._prefix = None

    @property
    def prefix(self) -> str:
        assert self._prefix is not None, "Prefix is not initialized!"
        return self._prefix

    def _hoist_values(self,
                      ctxt: NetworkContext,
                      name: str,
                      values: list[int],
                      override_type: type[BaseType] | None = None) -> ConstantBuffer:
        assert all(isinstance(value, int) for value in values)
        cb = ctxt.constant_buffer_cls(self.prefix + name, [len(values)], values)
        ctxt.add(cb, 'global')
        if override_type is not None:
            cb._type = pointer_class(override_type)
        else:
            cb._type = pointer_class(BasicDataTypes.minimal_integer_type(values))
        cb._instance = cb._type(cb.name, ctxt)
        cb._memoryLevel = self.tile_control_table_memory_level or self.memory
        return cb

    def _hoist_reference(self,
                         ctxt: NetworkContext,
                         name: str,
                         reference: VariableBuffer,
                         shape: tuple[int, ...] = (1,),
                         offset: int | str | VariableBuffer = 0,
                         override_type: type[BaseType] | None = None) -> _ReferenceBuffer:
        ref_name = self.prefix + name

        # The same tensor can appear in multiple transfer schedules of one tiled node. Those
        # schedules intentionally share a generated reference name, so reuse the existing reference
        # after verifying that both requests describe exactly the same alias.
        if ctxt.is_local(ref_name):
            ref = ctxt.lookup(ref_name)
            assert isinstance(ref, _ReferenceBuffer)
            assert ref._reference_name == reference.name
            assert tuple(ref.shape) == tuple(shape)
            expected_offset = offset.name if isinstance(offset, VariableBuffer) else offset
            assert ref._offset == expected_offset
            if override_type is not None:
                assert ref._type == pointer_class(override_type)
            else:
                assert ref._type == reference._type
            return ref

        ref = ctxt.hoist_reference(ref_name, reference, shape, offset, override_type)
        ref._memoryLevel = self.memory
        return ref

    def _hoist_tile_num_and_idx_ptr(self, ctxt: NetworkContext,
                                    tiling_schedules: list[TilingSchedule]) -> tuple[ConstantBuffer, VariableBuffer]:
        steps_num_tiles = [len(tiling_schedule.output_load_schedule) for tiling_schedule in tiling_schedules]

        cumulative_num_tiles = [0]
        for num_tiles in steps_num_tiles:
            cumulative_num_tiles.append(cumulative_num_tiles[-1] + num_tiles)

        tile_num = self._hoist_values(ctxt, "numTiles", cumulative_num_tiles)

        tile_idx_ptr = ctxt.variable_buffer_cls(f"{self.prefix}tileIdxPtr", shape = [1])
        ctxt.add(tile_idx_ptr, "local")

        tile_idx_ptr._type = tile_num._type
        tile_idx_ptr._instance = tile_idx_ptr._type(tile_idx_ptr.name, ctxt)
        # LMACAN: Intentionally don't annotate memory level so it gets allocated
        # outside of the tiling loops

        tile_idx_ptr.alloc_template = NodeTemplate("""
        ${type.referenced_type.type_name} bu_${name} = 0;
        ${type.referenced_type.type_name}* ${name} = &bu_${name};""")
        tile_idx_ptr.dealloc_template = NodeTemplate("")
        tile_idx_ptr.init_template = NodeTemplate("")

        return (tile_num, tile_idx_ptr)

    def _hoist_op_repr_updates(self,
                               ctxt: NetworkContext,
                               op_reprs: list[OperatorRepresentation],
                               prefix: str = "") -> tuple[OperatorRepresentation, list[str]]:
        # Early exit if the opReprs list is empty because the following code assumes at least 1 opRepr is in the list
        if len(op_reprs) == 0:
            return {}, []

        new_op_repr = {}
        hoisted_repr_names = []
        for var, updates in dict_of_arrays(op_reprs).items():
            if all(update == updates[0] for update in updates):
                new_op_repr[var] = updates[0]
            else:
                cb = self._hoist_values(ctxt, f"{prefix}{var}", updates)
                new_op_repr[var] = cb.name
                hoisted_repr_names.append(var)
        return new_op_repr, hoisted_repr_names

    def _hoist_multibuffer_references(self, ctxt: NetworkContext, buffer: VariableBuffer,
                                      tensor_memory_constraint: TensorMemoryConstraint) -> list[_ReferenceBuffer]:
        tensor_name = tensor_memory_constraint.tensor_name
        memory_constraint = tensor_memory_constraint.memory_constraints[self.memory]
        assert memory_constraint.addr_space is not None, "Assuming address space is set"
        total_size = memory_constraint.addr_space[1] - memory_constraint.addr_space[0]
        assert isinstance(memory_constraint.multi_buffer_coefficient,
                          int), "Assuming multi buffer coefficient has been assigned"
        assert total_size % memory_constraint.multi_buffer_coefficient == 0, "Assuming total size is divisible by the multi buffer coefficient"
        buffer_size = total_size // memory_constraint.multi_buffer_coefficient

        assert memory_constraint.multi_buffer_coefficient == 2, "Multi buffer coefficient has to be equal to 2 since this is for double buffering"
        assert memory_constraint.shape is not None
        # A scalar occupies one element in each of the two DMA buffers.
        tile_shape = memory_constraint.shape if memory_constraint.shape else (1,)
        assert isinstance(tile_shape[0], int)
        tile_length = math.prod(tile_shape)
        tile_size = int(math.ceil(tile_length * buffer._type.referenced_type.type_width / 8))

        assert buffer_size >= tile_size, f"Provided buffer size is not enough to fit the tile. Buffer size: {buffer_size}, tile size: {tile_size}"

        refs = [
            self._hoist_reference(
                ctxt,
                f"{tensor_name}_buffer_{i}",
                buffer,
                tile_shape,
                offset = i * buffer_size,
                override_type = VoidType,
            ) for i in range(memory_constraint.multi_buffer_coefficient)
        ]

        return refs
