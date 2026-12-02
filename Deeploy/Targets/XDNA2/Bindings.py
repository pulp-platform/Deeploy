# SPDX-FileCopyrightText: 2025 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

from Deeploy.AbstractDataTypes import pointer_class
from Deeploy.CommonExtensions.DataTypes import bfloat16_t
from Deeploy.DeeployTypes import NodeBinding
from Deeploy.MLIRAIETypes import MLIRCodeTransformation
from Deeploy.Targets.XDNA2.CodeTransformationPasses.MLIRComputeCorePass import MLIRComputeCorePass
from Deeploy.Targets.XDNA2.CodeTransformationPasses.MLIRObjectFifoPass import MLIRObjectFifoPass
from Deeploy.Targets.XDNA2.CodeTransformationPasses.MLIRRuntimeSequencePass import MLIRRuntimeSequencePass
from Deeploy.Targets.XDNA2.Templates import AddTemplate
from Deeploy.Targets.XDNA2.TypeCheckers import XDNA2AddChecker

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
        AddTemplate.reference_template,
        xdna2_transformer,
    )
]
