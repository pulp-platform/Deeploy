# SPDX-FileCopyrightText: 2023 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0


from Deeploy.CommonExtensions.CodeTransformationPasses.IntrospectiveCodeTransformation import \
    IntrospectiveCodeTransformationMixIn
from Deeploy.DeeployTypes import CodeGenVerbosity, CodeTransformationPass, ExecutionBlock, NetworkContext, _no_verbosity
from Deeploy.FutureExtension.Future import Future


class FutureGeneration(CodeTransformationPass, IntrospectiveCodeTransformationMixIn):

    def apply(self,
              ctxt: NetworkContext,
              execution_block: ExecutionBlock,
              name: str,
              verbose: CodeGenVerbosity = _no_verbosity) -> tuple[NetworkContext, ExecutionBlock]:
        ctxt, execution_block = self._dispatch_futures(ctxt, execution_block, name)
        ctxt, execution_block = self._resolve_futures(ctxt, execution_block, name)
        return ctxt, execution_block

    def _extract_future_args(self, ctxt: NetworkContext, execution_block: ExecutionBlock) -> list[str]:
        futures = []
        dynamic_references = self.extract_dynamic_references(ctxt, execution_block, unroll_structs = True)
        references = [ctxt.lookup(key) for key in dynamic_references]
        future_references = [ref for ref in references if issubclass(ref._type, Future)]

        for reference in future_references:
            if not hasattr(reference._instance, "state_reference"):
                raise Exception(f"Buffer {reference} is a Future type but has no state element!")
            if reference._deploy:
                futures.append(reference)

        return futures

    def _resolve_futures(self, ctxt: NetworkContext, execution_block: ExecutionBlock,
                         name: str) -> tuple[NetworkContext, ExecutionBlock]:

        futures = self._extract_future_args(ctxt, execution_block)
        for reference in futures:
            state_reference = reference._instance.state_reference.name
            # SCHEREMO: Late resolve if we are in the output of the network
            if reference._users == []:
                execution_block.add_right(reference._type.resolve_check_template, {
                    **reference._buffer_representation(),
                    **reference._instance._buffer_representation()
                })
                if name not in ctxt.lookup(state_reference)._users:
                    ctxt.lookup(state_reference)._users.append(name)

            # SCHEREMO: Early resolve if we are the first user - otherwise it has been resolved already (in a static scheduler)!
            elif name == reference._users[0]:
                execution_block.add_left(reference._type.resolve_check_template, {
                    **reference._buffer_representation(),
                    **reference._instance._buffer_representation()
                })
                if name not in ctxt.lookup(state_reference)._users:
                    ctxt.lookup(state_reference)._users.append(name)
        return ctxt, execution_block

    def _dispatch_futures(self, ctxt: NetworkContext, execution_block: ExecutionBlock,
                          name: str) -> tuple[NetworkContext, ExecutionBlock]:
        futures = self._extract_future_args(ctxt, execution_block)
        for reference in futures:
            state_reference = reference._instance.state_reference.name
            # Dispatch iff we are not a user, i.e. we are the producer
            if name not in reference._users:
                execution_block.add_left(reference._type.dispatch_check_template, {
                    **reference._buffer_representation(),
                    **reference._instance._buffer_representation()
                })
                if name not in ctxt.lookup(state_reference)._users:
                    ctxt.lookup(state_reference)._users.append(name)
        return ctxt, execution_block
