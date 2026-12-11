# SPDX-FileCopyrightText: 2025 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

from deeploy.abstract_data_types import pointer_class
from deeploy.common.data_types import bfloat16_t
from deeploy.deeploy_types import NodeBinding
from deeploy.mlir_aie_types import MLIRCodeTransformation
from deeploy.targets.xdna2.code_transformation_passes.mlir_compute_core_pass import MLIRComputeCorePass
from deeploy.targets.xdna2.code_transformation_passes.mlir_object_fifo_pass import MLIRObjectFifoPass
from deeploy.targets.xdna2.code_transformation_passes.mlir_runtime_sequence_pass import MLIRRuntimeSequencePass
from deeploy.targets.xdna2.templates import add_template
from deeploy.targets.xdna2.type_checkers import XDNA2AddChecker

_ADD_INPUT_KEYS = ['data_in_1', 'data_in_2']
_ADD_OUTPUT_KEYS = ['data_out']

# JUNGVI: TODO: This logic should not be boiled down for 1 operator but should be applied on every nodes of the network
# Likewise the kernelName and object file name should be specified in the node template of each operator.
xdna2_transformer = MLIRCodeTransformation(
    device_passes = [
        MLIRObjectFifoPass(
            input_tensor_keys = _ADD_INPUT_KEYS,
            output_tensor_keys = _ADD_OUTPUT_KEYS,
            kernel_func_name = "eltwise_add_bf16_vector",
            kernel_obj_file = "add.o",
        ),
        MLIRComputeCorePass(
            input_tensor_keys = _ADD_INPUT_KEYS,
            output_tensor_keys = _ADD_OUTPUT_KEYS,
        ),
    ],
    runtime_sequence_passes = [
        MLIRRuntimeSequencePass(
            input_tensor_keys = _ADD_INPUT_KEYS,
            output_tensor_keys = _ADD_OUTPUT_KEYS,
        ),
    ],
)

xdna2_add_bindings = [
    NodeBinding(
        XDNA2AddChecker([pointer_class(bfloat16_t), pointer_class(bfloat16_t)], [pointer_class(bfloat16_t)]),
        add_template.reference_template,
        xdna2_transformer,
    )
]
