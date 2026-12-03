# SPDX-FileCopyrightText: 2024 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

from Deeploy.AbstractDataTypes import Pointer, pointer_class
from Deeploy.CommonExtensions.DataTypes import uint8_t, uint16_t, uint32_t
from Deeploy.DeeployTypes import NetworkContext, OperatorRepresentation, VariableBuffer
from Deeploy.Targets.Neureka.Templates.ConvTemplate import NeurekaConvTemplate, get_input_addr_offset, \
    io_strides_from_dimensions
from Deeploy.Targets.Neureka.TileConstraints.RequantHelpers import requant_add_geometrical_constraint, \
    requant_load_schedule
from Deeploy.Targets.PULPOpen.TileConstraints.ConvTileConstraint import Conv2DTileConstraint
from Deeploy.TilingExtension.MemoryConstraints import NodeMemoryConstraint
from Deeploy.TilingExtension.TileConstraint import TileConstraint
from Deeploy.TilingExtension.TilingCodegen import AbsoluteHyperRectangle, HyperRectangle, TilingSchedule, \
    VariableReplacementScheme

# Order in which the N-EUREKA hardware subtile counters are returned by every template's getCounters().
_COUNTER_NAMES = ("nKo", "nKi", "nHo", "nWo", "bKo", "bKi", "bHo", "bWo", "bHi", "bWi")


class PerTileReplacements:
    """Accumulate per-tile template-variable replacements together with their C type.

    Each ``append`` records both the value and the variable's pointer type.
    Call ``scheme`` once at the end to materialize the :class:`VariableReplacementScheme` the tiler expects.
    """

    def __init__(self) -> None:
        self._types: dict[str, type] = {}
        self._values: dict[str, list] = {}

    def append(self, name: str, dtype: type, value) -> None:
        if name not in self._types:
            self._types[name] = dtype
            self._values[name] = []
        self._values[name].append(value)

    def scheme(self) -> VariableReplacementScheme:
        replacement_types: dict[str, type[Pointer]] = {name: pointer_class(dtype) for name, dtype in self._types.items()}
        return VariableReplacementScheme(self._values, replacement_types)


class NeurekaConvTileConstraint(TileConstraint):
    """Shared tiling logic for the N-EUREKA convolution variants (pointwise, depthwise, dense).

    The serialization skeleton (input-cube computation, I/O strides, subtile counters, load
    schedules) is identical across the three; the parts that genuinely differ are exposed as hooks:

    - ``_ConvTemplate``   : the template class providing ``get_counters`` for this variant.
    - ``_adjustInputCube``: post-process the computed input cube (depthwise slices channels).
    - ``_addWeightSchedule``: emit the weight base offset / load schedule (packing differs per variant).
    """

    # Set by each concrete variant to its Neureka2D*ConvTemplate subclass.
    _conv_template: type[NeurekaConvTemplate]

    @classmethod
    def _adjust_input_cube(cls, in_cube: HyperRectangle, output_cube: HyperRectangle) -> HyperRectangle:
        """Adjust the input cube derived from an output tile. Identity by default."""
        return in_cube

    @classmethod
    def _add_weight_schedule(cls, rep: PerTileReplacements, input_load_schedule: list[dict[str, HyperRectangle]],
                             input_base_offsets: dict[str, list[int]], output_base_offsets: dict[str, list[int]],
                             absolute_output_cubes: list[AbsoluteHyperRectangle], tiling_solution: NodeMemoryConstraint,
                             target_mem_level: str, ctxt: NetworkContext, op_repr: OperatorRepresentation) -> None:
        """Emit the per-tile weight addressing (offset and/or load schedule). Variant-specific."""
        raise NotImplementedError(f"{cls.__name__} must implement _addWeightSchedule")

    @classmethod
    def serialize_tiling_solution(cls, tiling_solution: NodeMemoryConstraint,
                                  absolute_output_cubes: list[AbsoluteHyperRectangle], target_mem_level: str,
                                  ctxt: NetworkContext,
                                  op_repr: OperatorRepresentation) -> tuple[VariableReplacementScheme, TilingSchedule]:
        output_cubes = [cube.rectangle for cube in absolute_output_cubes]

        input_base_offsets, output_base_offsets = cls.extract_base_addr(tiling_solution, target_mem_level, op_repr,
                                                                        ['data_in', 'data_out'])

        output_buffer = ctxt.lookup(op_repr['data_out'])
        assert isinstance(output_buffer, VariableBuffer)

        weight_h: int = op_repr['dim_kernel_y']
        weight_w: int = op_repr['dim_kernel_x']
        weight_c: int = op_repr['ch_im_in']
        pads: tuple[int, int, int, int] = op_repr['pads']
        strides: tuple[int, int] = op_repr['strides']

        input_bits: int = op_repr["input_bits"]
        output_bits: int = op_repr["output_bits"]

        rep = PerTileReplacements()
        input_cubes = []

        for cube in output_cubes:
            (_, _, _, c_offset) = cube.offset
            (_, h_size, w_size, c_size) = cube.dims

            in_cube, pads_tuple = Conv2DTileConstraint.compute_input_cube((weight_h, weight_w), pads, strides, weight_c,
                                                                          cube, output_buffer.shape)
            in_cube = cls._adjust_input_cube(in_cube, cube)

            pad_left, pad_right, pad_top, pad_bottom = pads_tuple
            rep.append('padding_y_top', uint8_t, pad_top)
            rep.append('padding_y_bottom', uint8_t, pad_bottom)
            rep.append('padding_x_left', uint8_t, pad_left)
            rep.append('padding_x_right', uint8_t, pad_right)

            _, _, in_w_size, in_c_size = in_cube.dims
            dim_im_in_x_stride, dim_im_in_y_stride = io_strides_from_dimensions(in_w_size, in_c_size, input_bits)
            rep.append('dim_im_in_x_stride', uint32_t, dim_im_in_x_stride)
            rep.append('dim_im_in_y_stride', uint32_t, dim_im_in_y_stride)
            dim_im_out_x_stride, dim_im_out_y_stride = io_strides_from_dimensions(w_size, c_size, output_bits)
            rep.append('dim_im_out_x_stride', uint32_t, dim_im_out_x_stride)
            rep.append('dim_im_out_y_stride', uint32_t, dim_im_out_y_stride)

            rep.append('input_addr_offset', uint32_t,
                       get_input_addr_offset(in_w_size, dim_im_in_y_stride, pad_top, pad_left))

            counters = cls._conv_template.get_counters(in_c_size, h_size, w_size, c_size, pad_bottom, pad_right,
                                                       op_repr)
            for name, value in zip(_COUNTER_NAMES, counters):
                rep.append(name, uint16_t, value)

            input_cubes.append(in_cube)

        input_load_schedule = [{"data_in": cube} for cube in input_cubes]
        output_load_schedule = [{"data_out": cube} for cube in output_cubes]

        cls._add_weight_schedule(rep, input_load_schedule, input_base_offsets, output_base_offsets,
                                 absolute_output_cubes, tiling_solution, target_mem_level, ctxt, op_repr)

        tiling_schedule = TilingSchedule(input_base_offsets, output_base_offsets, input_load_schedule,
                                         output_load_schedule)

        return rep.scheme(), tiling_schedule


class NeurekaRQSConvTileConstraint(NeurekaConvTileConstraint):
    """Mixin adding requantization to any :class:`NeurekaConvTileConstraint` variant.

    Combine it (listed first) with a concrete variant, e.g.::

        class NeurekaRQSDWConv2DTileConstraint(NeurekaRQSConvTileConstraint, NeurekaDWConv2DTileConstraint):
            pass

    Cooperative ``super()`` dispatch then routes to the variant's geometrical constraint and
    serialization before layering the requant offsets/loads on top.
    """

    @classmethod
    def add_geometrical_constraint(cls, tiler_model, parse_dict: dict, ctxt: NetworkContext):
        tiler_model = super().add_geometrical_constraint(tiler_model, parse_dict, ctxt)
        return requant_add_geometrical_constraint(tiler_model, parse_dict, ctxt)

    @classmethod
    def serialize_tiling_solution(cls, tiling_solution: NodeMemoryConstraint,
                                  absolute_output_cubes: list[AbsoluteHyperRectangle], target_mem_level: str,
                                  ctxt: NetworkContext,
                                  op_repr: OperatorRepresentation) -> tuple[VariableReplacementScheme, TilingSchedule]:

        variable_replacement_schedule, tiling_schedule = super().serialize_tiling_solution(
            tiling_solution, absolute_output_cubes, target_mem_level, ctxt, op_repr)

        input_requant_base_offsets, _ = cls.extract_base_addr(tiling_solution, target_mem_level, op_repr,
                                                              ['mul', 'add'])
        new_input_base_offsets = {**tiling_schedule.input_base_offsets, **input_requant_base_offsets}

        requant_schedule = requant_load_schedule(absolute_output_cubes, ctxt, op_repr)
        new_input_load_schedule = [{
            **load,
            **rq_load
        } for load, rq_load in zip(tiling_schedule.input_load_schedule, requant_schedule)]

        new_tiling_schedule = TilingSchedule(new_input_base_offsets, tiling_schedule.output_base_offsets,
                                             new_input_load_schedule, tiling_schedule.output_load_schedule)

        return variable_replacement_schedule, new_tiling_schedule
