# SPDX-FileCopyrightText: 2021 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

from deeploy.deeploy_types import NodeTemplate

reference_template = NodeTemplate("""
// Dummy (Name: ${nodeName}, Op: ${nodeOp})
SINGLE_CORE void DummyOP(${data_in}, ${data_out}, ${size});
""")
