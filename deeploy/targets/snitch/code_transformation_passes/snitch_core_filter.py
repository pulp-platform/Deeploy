# SPDX-FileCopyrightText: 2024 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

from typing import Literal

from deeploy.deeploy_types import CodeGenVerbosity, CodeTransformationPass, ExecutionBlock, NetworkContext, \
    NodeTemplate, _no_verbosity


class SnitchCoreFilterPass(CodeTransformationPass):

    def __init__(self, core_type: Literal["dm", "compute"]):
        super().__init__()
        self.core_type = core_type

    def apply(self,
              ctxt: NetworkContext,
              execution_block: ExecutionBlock,
              name: str,
              verbose: CodeGenVerbosity = _no_verbosity) -> tuple[NetworkContext, ExecutionBlock]:
        execution_block.add_left(NodeTemplate(f"if (snrt_is_{self.core_type}_core()) {{\n"), {})
        if self.core_type == "compute":
            # The FPU is decoupled from the integer core: wait until all issued
            # FP instructions (e.g. a trailing fdiv + store) have completed, so
            # the following barrier / DMA transfer sees the final results.
            execution_block.add_right(NodeTemplate("snrt_fpu_fence();\n}\n"), {})
        else:
            execution_block.add_right(NodeTemplate("}\n"), {})
        return ctxt, execution_block
