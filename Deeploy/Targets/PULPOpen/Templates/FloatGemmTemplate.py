# SPDX-FileCopyrightText: 2023 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

from typing import Dict, List, Tuple

from Deeploy.AbstractDataTypes import PointerClass
from Deeploy.CommonExtensions.DataTypes import float32_t
from Deeploy.DeeployTypes import NetworkContext, NodeTemplate, OperatorRepresentation


class PULPFloatGEMMTemplate(NodeTemplate):

    def __init__(self, templateStr):
        super().__init__(templateStr)

    def alignToContext(self, ctxt: NetworkContext,
                       operatorRepresentation: OperatorRepresentation) -> Tuple[NetworkContext, Dict, List[str]]:

        hasC = operatorRepresentation.get('C') is not None
        if operatorRepresentation['alpha'] != 1 or (hasC and operatorRepresentation['beta'] != 1):
            raise ValueError(f"Float GEMM {operatorRepresentation['nodeName']} supports only alpha = 1 and beta = 1, "
                             f"got alpha = {operatorRepresentation['alpha']}, beta = {operatorRepresentation['beta']}")

        if 'C' not in operatorRepresentation or operatorRepresentation['C'] is None:
            # No bias case - set C to NULL and provide a default type
            operatorRepresentation['C'] = None
            operatorRepresentation['C_type'] = PointerClass(float32_t)  # Default to fp32 type
            operatorRepresentation['C_batched'] = False

        return ctxt, operatorRepresentation, []


referenceTemplate = PULPFloatGEMMTemplate("""
// GEMM (Name: ${nodeName}, Op: ${nodeOp})
${A_type.typeName} ref_${data_out}_${A} = ${A};
${B_type.typeName} ref_${data_out}_${B} = ${B};
% if C is not None:
${C_type.typeName} ref_${data_out}_${C} = ${C};
% else:
${C_type.typeName} ref_${data_out}_C = NULL;
% endif
${data_out_type.typeName} ref_${data_out}_${data_out} = ${data_out};

for(uint32_t i=0; i<${batch}; i++){
    % if C is not None:
    PULP_Gemm_fp${A_type.referencedType.typeWidth}_fp${B_type.referencedType.typeWidth}_fp${C_type.referencedType.typeWidth}_fp${data_out_type.referencedType.typeWidth}(
        ref_${data_out}_${A},
        ref_${data_out}_${B},
        ref_${data_out}_${C},
        ref_${data_out}_${data_out},
        ${M},
        ${N},
        ${O},
        ${transA},
        ${transB}
    );
    % else:
    PULP_Gemm_fp${A_type.referencedType.typeWidth}_fp${B_type.referencedType.typeWidth}_fp${C_type.referencedType.typeWidth}_fp${data_out_type.referencedType.typeWidth}(
        ref_${data_out}_${A},
        ref_${data_out}_${B},
        NULL,
        ref_${data_out}_${data_out},
        ${M},
        ${N},
        ${O},
        ${transA},
        ${transB}
    );
    % endif
    % if A_batched:
    ref_${data_out}_${A} += ${M} * ${N};
    % endif

    % if B_batched:
    ref_${data_out}_${B} += ${N} * ${O};
    % endif

    % if C is not None and C_batched:
    ref_${data_out}_${C} += ${M} * ${O};
    % endif

    ref_${data_out}_${data_out} += ${M} * ${O};
}
""")
