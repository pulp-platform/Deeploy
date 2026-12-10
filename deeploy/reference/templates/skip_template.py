# SPDX-FileCopyrightText: 2021 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

from deeploy import NodeTemplate

reference_template = NodeTemplate("""
SINGLE_CORE ${data_out} = ${data_in};
""")
