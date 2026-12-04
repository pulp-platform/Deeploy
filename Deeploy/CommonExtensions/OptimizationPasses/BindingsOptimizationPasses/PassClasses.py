# SPDX-FileCopyrightText: 2023 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

import onnx_graphsurgeon as gs

from Deeploy.CommonExtensions.OptimizationPasses.PassClasses import Pass, ReplaceSequentialPatternPass, SequentialPass
from Deeploy.DeeployTypes import NetworkContext


class BindingAwarePassMixIn():
    # DO NOT OVERWRITE this function in custom pass subclasses unless you have
    # a very good reason!
    def apply(self, ctxt, graph, layer_binding):
        ctxt, layer_binding = self.retarget(ctxt, graph, layer_binding)
        ctxt, layer_binding = self.run_pass(ctxt, graph, layer_binding)
        return ctxt, layer_binding

    def __call__(self, ctxt: NetworkContext, graph: gs.Graph, layer_binding):
        return self.apply(ctxt, graph, layer_binding)

    # overwrite this if your pass is specific to a graph instance (e.g., most
    # "dynamic" SequentialPass derivatives will be, as the list of passes to
    # execute probably depends on the graph. See e.g.
    # ReplaceSequentialPatternPass for an example)
    def retarget(self, ctxt: NetworkContext, graph: gs.Graph, layer_binding):
        return ctxt, layer_binding


class BindingAwareSequentialPassMixIn(BindingAwarePassMixIn):

    def run_pass(self, ctxt: NetworkContext, graph: gs.Graph, layer_binding):
        for p in self.named_subpasses().values():
            ctxt, layer_binding = p.apply(ctxt, graph, layer_binding)
        return ctxt, layer_binding


class BindingAwareReplaceSequentialPatternPassMixIn(BindingAwareSequentialPassMixIn):

    def retarget(self, ctxt: NetworkContext, graph: gs.Graph, layer_binding):
        # to retarget to a new graph, clear all registered subpasses.
        for k in self.named_subpasses().keys():
            self.remove_subpass(k)
        self.matches = self.matcher.match(graph, self.pattern)
        for i, m in enumerate(self.matches):
            ctxt, layer_binding = self.replacement_fn(ctxt, layer_binding, m, f"{self.name}_{i}", **self.kwargs)
        return ctxt, layer_binding


def bindingaware(cls):
    mixin_class = None
    # These need to be sorted from most specific parent class to least specific parent class!
    # if issubclass(cls, ReplaceMatchWithModulePass):
    #     mixinClass = BindingAwareReplaceMatchWithModulePassMixIn
    if issubclass(cls, ReplaceSequentialPatternPass):
        mixin_class = BindingAwareReplaceSequentialPatternPassMixIn
    elif issubclass(cls, SequentialPass):
        mixin_class = BindingAwareSequentialPassMixIn
    elif issubclass(cls, Pass):
        mixin_class = BindingAwarePassMixIn
    else:
        raise Exception(f"Tried to decorate class {cls} as bindingaware, but failed!")
    return type(cls.__name__, (cls, mixin_class), {})
