# SPDX-FileCopyrightText: 2026 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

from fractions import Fraction
from typing import Dict, List, Tuple

from Deeploy.AbstractDataTypes import FloatImmediate
from Deeploy.DeeployTypes import NetworkContext, NodeTemplate, OperatorRepresentation

# Must match RESIZE_MAX_SPATIAL_DIMS in TargetLibraries/Generic/inc/kernel/Resize.h.
# The kernel returns without writing the output for more spatial dims than this.
_RESIZE_MAX_SPATIAL_DIMS = 4

_TYPE_TAG_MAP = {
    'fp32': 'RESIZE_TYPE_FLOAT32',
    's8': 'RESIZE_TYPE_INT8',
    'u8': 'RESIZE_TYPE_UINT8',
    's16': 'RESIZE_TYPE_INT16',
    'u16': 'RESIZE_TYPE_UINT16',
    's32': 'RESIZE_TYPE_INT32',
    'u32': 'RESIZE_TYPE_UINT32',
}

_MODE_MAP = {
    "nearest": "RESIZE_MODE_NEAREST",
    "linear": "RESIZE_MODE_LINEAR",
    "cubic": "RESIZE_MODE_CUBIC",
}

_COORD_MAP = {
    "asymmetric": "RESIZE_COORD_ASYMMETRIC",
    "half_pixel": "RESIZE_COORD_HALF_PIXEL",
    "half_pixel_symmetric": "RESIZE_COORD_HALF_PIXEL_SYMMETRIC",
    "align_corners": "RESIZE_COORD_ALIGN_CORNERS",
    "pytorch_half_pixel": "RESIZE_COORD_PYTORCH_HALF_PIXEL",
    "tf_crop_and_resize": "RESIZE_COORD_TF_CROP_AND_RESIZE",
}

_NEAREST_MAP = {
    "floor": "RESIZE_NEAREST_FLOOR",
    "ceil": "RESIZE_NEAREST_CEIL",
    "round_prefer_floor": "RESIZE_NEAREST_ROUND_PREFER_FLOOR",
    "round_prefer_ceil": "RESIZE_NEAREST_ROUND_PREFER_CEIL",
}


def _typeSuffix(ref_type) -> str:
    if issubclass(ref_type, FloatImmediate):
        return f'fp{ref_type.typeWidth}'
    elif ref_type.signed:
        return f's{ref_type.typeWidth}'
    else:
        return f'u{ref_type.typeWidth}'


class _ResizeTemplate(NodeTemplate):

    def alignToContext(self, ctxt: NetworkContext,
                       operatorRepresentation: OperatorRepresentation) -> Tuple[NetworkContext, Dict, List[str]]:

        rep = operatorRepresentation

        if rep.get('roi', None) is not None:
            raise ValueError("Resize: 'roi' input is not supported.")
        if len(rep['input_shape']) > _RESIZE_MAX_SPATIAL_DIMS:
            raise ValueError(f"Resize: {len(rep['input_shape'])} spatial dimensions are not supported; "
                             f"the kernel handles at most {_RESIZE_MAX_SPATIAL_DIMS}.")
        scales = rep.get('scales', None)
        if scales is not None:
            # The kernel only receives input_shape/output_shape and derives its coordinate
            # scale as output_shape / input_shape. It never reads the ONNX 'scales' input.
            # A 'scales' input is therefore only accepted when it is *exactly* equal to
            # output_shape / input_shape on every axis, so that the kernel's mapping
            # (x_original = x_resized / scale) is identical to the one ONNX uses.
            # Anything else is rejected.

            # 'scales' has one entry per axis (N, C, spatial...), while input_shape/output_shape
            # only hold the spatial dims. Batch and channels are never resized by this kernel.
            inShape = [int(rep['batch_size']), int(rep['channels'])] + [int(d) for d in rep['input_shape']]
            outShape = [int(rep['batch_size']), int(rep['channels'])] + [int(d) for d in rep['output_shape']]

            if not (len(scales) == len(inShape) == len(outShape)):
                raise ValueError(
                    f"Resize: 'scales' has {len(scales)} entries but the tensor has {len(inShape)} dimensions.")

            for axis, (scale, i, o) in enumerate(zip(scales, inShape, outShape)):
                # Exact rational comparison: the (float32) scale must equal o / i with no rounding error.
                if Fraction(float(scale)) != Fraction(o, i):
                    raise ValueError(
                        f"Resize: scales[{axis}]={float(scale)!r} does not equal output_shape[{axis}]/input_shape[{axis}] "
                        f"= {o}/{i}; use 'sizes' or an exact ratio.")
        if rep.get('antialias', 0) != 0:
            raise ValueError(f"Resize: antialias={rep['antialias']} is not supported by this kernel.")
        if rep.get('exclude_outside', 0) != 0:
            raise ValueError(f"Resize: exclude_outside={rep['exclude_outside']} is not supported by this kernel.")
        if rep.get('axes', None) is not None:
            raise ValueError(f"Resize: axes={rep['axes']} is not supported; all axes must be resized.")
        if rep.get('keep_aspect_ratio_policy', 'stretch') != 'stretch':
            raise ValueError(
                f"Resize: keep_aspect_ratio_policy='{rep['keep_aspect_ratio_policy']}' is not supported by this kernel."
            )
        if rep.get('coord_mode', 'half_pixel') == 'tf_crop_and_resize':
            raise ValueError(
                "Resize: coordinate_transformation_mode='tf_crop_and_resize' is not supported by this kernel.")
        if rep.get('mode', 'nearest') == 'cubic':
            raise ValueError("Resize: mode='cubic' is not supported by this kernel.")

        data_in = ctxt.lookup(rep['data_in'])
        type_suffix = _typeSuffix(data_in._type.referencedType)
        rep['type_tag'] = _TYPE_TAG_MAP[type_suffix]
        rep['mode'] = _MODE_MAP[rep['mode']]
        rep['coord_mode'] = _COORD_MAP[rep['coord_mode']]
        rep['nearest_mode'] = _NEAREST_MAP[rep['nearest_mode']]

        return ctxt, rep, []


referenceTemplate = _ResizeTemplate("""
// Resize (Name: ${nodeName}, Op: ${nodeOp})
Resize(
    ${data_in}, ${data_out}, ${type_tag},
    ${batch_size}, ${channels}, ${spatial_dims},
    (int32_t[]){${', '.join(str(s) for s in input_shape)}},
    (int32_t[]){${', '.join(str(s) for s in output_shape)}},
    ${mode}, ${coord_mode}, ${nearest_mode}
);
""")
