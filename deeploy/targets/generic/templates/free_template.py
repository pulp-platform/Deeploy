# SPDX-FileCopyrightText: 2021 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

from deeploy.deeploy_types import NodeTemplate

reference_local_template = NodeTemplate("""
SINGLE_CORE deeploy_free(${name});
""")

reference_global_template = NodeTemplate("""
SINGLE_CORE deeploy_free(${name});
""")
