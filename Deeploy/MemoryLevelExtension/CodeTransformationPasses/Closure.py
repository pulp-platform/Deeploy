# SPDX-FileCopyrightText: 2023 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

from Deeploy.AbstractDataTypes import VoidType, pointer_class, struct_class
from Deeploy.CommonExtensions.CodeTransformationPasses.Closure import ClosureGeneration, _closure_call_template
from Deeploy.DeeployTypes import ExecutionBlock, NetworkContext, NodeTemplate, StructBuffer, TransientBuffer


class MemoryAwareClosureGeneration(ClosureGeneration):
    """
    Memory-aware closure generation for multi-level memory hierarchies.

    This class extends ClosureGeneration to handle memory-aware closure
    generation where only certain memory levels are included in the closure
    arguments. It filters buffers based on their memory level, including
    only those that belong to specific memory regions in the hierarchy.

    Notes
    -----
    This class is useful for multi-level memory systems where different
    memory levels have different access patterns and only certain levels
    should be passed as closure arguments. Buffers are included if they:
    - Have no memory level annotation
    - Belong to the start region
    - Do not belong to the end region (are in higher levels)
    """

    def __init__(self,
                 closure_call_template: NodeTemplate = _closure_call_template,
                 closure_suffix = "_closure",
                 writeback: bool = True,
                 generate_struct: bool = True,
                 start_region: str = "L2",
                 end_region: str = "L1"):
        """
        Initialize the MemoryAwareClosureGeneration transformation pass.

        Parameters
        ----------
        closure_call_template : NodeTemplate, optional
            Template for generating closure function calls. Default is the
            global _closureCallTemplate.
        closure_suffix : str, optional
            Suffix to append to closure function names. Default is "_closure".
        writeback : bool, optional
            Whether to generate writeback code for closure arguments.
            Default is True.
        generate_struct : bool, optional
            Whether to generate argument structure definitions. Default is True.
        start_region : str, optional
            The starting memory region to include in closures. Default is "L2".
        end_region : str, optional
            The ending memory region to include in closures. Default is "L1".
        """
        super().__init__(closure_call_template, closure_suffix, writeback, generate_struct)
        self.start_region = start_region
        self.end_region = end_region

    # Don't override this
    def _generate_closure_struct(self, ctxt: NetworkContext, execution_block: ExecutionBlock):
        """
        Generate memory-aware closure argument structure.

        Overrides the base class method to implement memory-level filtering.
        Only includes buffers that belong to appropriate memory levels based
        on the configured start and end regions.

        Parameters
        ----------
        ctxt : NetworkContext
            The network context containing buffer information.
        execution_block : ExecutionBlock
            The execution block to analyze for dynamic references.

        Notes
        -----
        This method filters dynamic references based on memory levels:
        - Includes buffers with no memory level annotation
        - Includes buffers from the start region
        - Includes buffers not from the end region (higher memory levels)

        The filtering logic ensures that only relevant buffers are passed
        as closure arguments, reducing memory transfer overhead in
        multi-level memory hierarchies.
        """

        # Add closure struct info to operatorRepresentation
        closure_struct_args_type = {}
        closure_struct = {}
        mako_dynamic_references = self.extract_dynamic_references(ctxt, execution_block, unroll_structs = True)

        filtered_mako_dynamic_references = []

        for ref in mako_dynamic_references:
            buf = ctxt.lookup(ref)
            if not hasattr(buf, "_memoryLevel") or buf._memoryLevel is None:
                filtered_mako_dynamic_references.append(ref)
                continue

            if buf._memoryLevel == self.start_region or buf._memoryLevel != self.end_region:
                filtered_mako_dynamic_references.append(ref)

        for arg in list(dict.fromkeys(filtered_mako_dynamic_references)):
            ref = ctxt.lookup(arg)
            if isinstance(ref, TransientBuffer):
                closure_struct_args_type[ctxt._mangle(arg)] = pointer_class(VoidType)
            elif not isinstance(ref, StructBuffer):
                closure_struct_args_type[ctxt._mangle(arg)] = ref._type

            if not isinstance(ref, StructBuffer):
                closure_struct[ctxt._mangle(arg)] = arg

        struct_cls = struct_class(self.closure_name + "_args_t", closure_struct_args_type)
        self.closure_struct_arg_type = struct_cls
        self.closure_struct_args = self.closure_struct_arg_type(closure_struct, ctxt)
