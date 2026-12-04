# SPDX-FileCopyrightText: 2021 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

import onnx_graphsurgeon as gs

from deeploy.deeploy_types import NetworkContext
from deeploy.logging import DEFAULT_LOGGER as log

from .matchers import Match, NonBranchingMatcher, SubgraphMatcher


class _MemoReach():

    def __init__(self, graph, input_tensors, output_tensors):
        self.memo = {}
        self.graph = graph
        self.input_tensors = input_tensors
        self.output_tensors = output_tensors

    def reaching_set(self):
        reaching_set = []
        for in_tensor in self.input_tensors:
            for user in in_tensor.outputs:
                reaching_set += self._reaching_set(user)

        node_names = {node.name for node in reaching_set}
        ret_list = [node for node in self.graph.nodes if node.name in node_names]
        return ret_list

    def _reaching_set(self, node: gs.Node) -> list[gs.Node]:

        if node.name in self.memo.keys():
            return self.memo[node.name]

        reaching_set = []

        if any([output in self.output_tensors for output in node.outputs]):
            self.memo[node.name] = [node]
            return [node]

        o_set = []
        for outp in node.outputs:
            for out in outp.outputs:
                if outp not in self.input_tensors:
                    o_set.append(out)

        for potential_node in o_set:
            if potential_node.name in self.memo.keys():
                node_ret = self.memo[potential_node.name]
            else:
                node_ret = self._reaching_set(potential_node)

            reaching_set += node_ret

        if reaching_set != []:
            reaching_set.append(node)

        self.memo[node.name] = reaching_set

        return reaching_set


@gs.Graph.register()
def delete_node(self, node: gs.Node):
    # LMACAN: Assume only one input and only one output tensor

    input_tensor = node.inputs[0]
    output_tensor = node.outputs[0]

    is_global_output_tensor = len(output_tensor.outputs) == 0

    if is_global_output_tensor:
        input_tensor.name = output_tensor.name  # Preserve the output tensor name
        output_tensor.name = output_tensor.name + "_throwaway"  # Avoid same named tensors in graph; gets immediately removed with cleanup
        self.outputs[self.outputs.index(output_tensor)] = input_tensor
    else:
        for output_node in list(output_tensor.outputs):
            # Swap the outputTensor with inputTensor in the downstream nodes
            output_node.inputs[output_node.inputs.index(output_tensor)] = input_tensor
        node.inputs.clear()
        node.outputs.clear()

    self.cleanup()


def _reachable_nodes(graph: gs.Graph, input_tensors: list[gs.Tensor], output_tensors: list[gs.Tensor]) -> list[gs.Node]:

    _input_tensors = [tensor for tensor in input_tensors.copy() if tensor.name in graph.tensors().keys()]
    _output_tensors = [tensor for tensor in output_tensors.copy() if tensor.name in graph.tensors().keys()]

    ret_list = _MemoReach(graph, _input_tensors, _output_tensors).reaching_set()

    return ret_list


@gs.Graph.register()
def replace_insert_node(self, inputs, outputs, new_node):
    reachable_set = _reachable_nodes(self, inputs, outputs)

    ret = self.layer(op = new_node.op, name = new_node.name, attrs = new_node.attrs, inputs = inputs, outputs = outputs)

    for node in reachable_set:
        node.outputs = []

    self.toposort().cleanup()


class Pass():

    def __init__(self):
        self.parent = None
        self._subpasses = {}

    def __setattr__(self, attribute, value):
        if isinstance(value, Pass) and attribute != 'parent':
            self.register_subpass(attribute, value)
        super(Pass, self).__setattr__(attribute, value)

    def register_subpass(self, name, value):
        if name in self._subpasses.keys():
            del self._subpasses[name]

        value.parent = self
        self._subpasses[name] = value

    def remove_subpass(self, name):
        try:
            del self._subpasses[name]
        except KeyError:
            log.error(f"No subpass with name {name}, cannot remove!")
        except AttributeError:
            raise AttributeError("Cannot remove sub-pass before calling Pass.__init__!")

    def __getattr__(self, attribute):
        if self._subpasses is not None and attribute in self._subpasses.keys():
            return self._subpasses[attribute]

        raise AttributeError(f"'{type(self).__name__}' object has no attribute '{attribute}")

    def named_subpasses(self):
        return self._subpasses.copy()


class ContextAwarePassMixIn():
    # DO NOT OVERWRITE this function in custom pass subclasses unless you have
    # a very good reason!
    def apply(self, ctxt, graph):
        ctxt, graph = self.retarget(ctxt, graph)
        ctxt, graph = self.run_pass(ctxt, graph)
        return ctxt, graph

    def __call__(self, ctxt: NetworkContext, graph: gs.Graph):
        return self.apply(ctxt, graph)

    # overwrite this if your pass is specific to a graph instance (e.g., most
    # "dynamic" SequentialPass derivatives will be, as the list of passes to
    # execute probably depends on the graph. See e.g.
    # ReplaceSequentialPatternPass for an example)
    def retarget(self, ctxt: NetworkContext, graph: gs.Graph):
        return ctxt, graph


class ContextAgnosticPassMixIn():
    # DO NOT OVERWRITE this function in custom pass subclasses unless you have
    # a very good reason!
    def apply(self, graph: gs.Graph) -> gs.Graph:
        graph = self.retarget(graph)
        graph = self.run_pass(graph)
        return graph

    def __call__(self, graph: gs.Graph):
        return self.apply(graph)

    # overwrite this if your pass is specific to a graph instance (e.g., most
    # "dynamic" SequentialPass derivatives will be, as the list of passes to
    # execute probably depends on the graph. See e.g.
    # ReplaceSequentialPatternPass for an example)
    def retarget(self, graph: gs.Graph) -> gs.Graph:
        return graph


class ContextAwareSequentialPassMixIn(ContextAwarePassMixIn):

    def run_pass(self, ctxt: NetworkContext, graph: gs.Graph):
        for p in self.named_subpasses().values():
            ctxt, graph = p.apply(ctxt, graph)
        return ctxt, graph


class ContextAgnosticSequentialPassMixIn(ContextAgnosticPassMixIn):

    def run_pass(self, graph: gs.Graph):
        for p in self.named_subpasses().values():
            graph = p.apply(graph)
        return graph


class SequentialPass(Pass):

    def __init__(self, *passes, name_prefix = ''):
        super(SequentialPass, self).__init__()
        self.name_prefix = name_prefix
        self.setup_passes(passes)

    def setup_passes(self, passes):
        for i, p in enumerate(passes):
            self.register_subpass(self.name_prefix + '_' + str(i), p)


class ContextAwareReplaceMatchWithModulePassMixIn(ContextAwarePassMixIn):

    def run_pass(self, ctxt: NetworkContext, graph: gs.Graph):
        if self.replacement_node is not None:
            graph.replace_insert_node(self.replacement_node)
        return ctxt, graph


class ContextAgnosticReplaceMatchWithModulePassMixIn(ContextAgnosticPassMixIn):

    def run_pass(self, graph: gs.Graph) -> gs.Graph:
        if self.replacement_node is not None:
            graph.replace_insert_node(self.replacement_node)
        return graph


class ReplaceMatchWithModulePass(Pass):
    #Matches are specific to graph instances, so don't use this type of pass on its
    #own if you want to reuse it!
    def __init__(self, match: Match, module: gs.Node):
        # this class needs a name field because the inserted submodules will be named
        super(ReplaceMatchWithModulePass, self).__init__()
        self.match = match
        self.replacement_node = module


class ContextAwareReplaceSequentialPatternPassMixIn(ContextAwareSequentialPassMixIn):

    def retarget(self, ctxt: NetworkContext, graph: gs.Graph):
        # to retarget to a new graph, clear all registered subpasses.
        for k in self.named_subpasses().keys():
            self.remove_subpass(k)
        self.matches = self.matcher.match(graph, self.pattern)
        for i, m in enumerate(self.matches):
            ctxt, graph = self.replacement_fn(ctxt, graph, m, f"{self.name}_{i}", **self.kwargs)
        graph.cleanup().toposort()
        return ctxt, graph


class ContextAgnosticReplaceSequentialPatternPassMixIn(ContextAgnosticSequentialPassMixIn):

    def retarget(self, graph: gs.Graph):
        # to retarget to a new graph, clear all registered subpasses.
        for k in self.named_subpasses().keys():
            self.remove_subpass(k)
        self.matches = self.matcher.match(graph, self.pattern)
        for i, m in enumerate(self.matches):
            graph = self.replacement_fn(graph, m, f"{self.name}_{i}", **self.kwargs)
        graph.cleanup().toposort()
        return graph


class ReplaceSequentialPatternPass(SequentialPass):
    # finds all instances of pattern in the graph, calls the replacement_fn on
    # the matches and replaces the matched nodes with the module returned by
    # replacement_fn.
    def __init__(self,
                 pattern: gs.Graph,
                 replacement_fn: callable,
                 name: str,
                 matcher: SubgraphMatcher | None = None,
                 **kwargs):
        super().__init__(name_prefix = name)
        self.pattern = pattern
        self.matcher = matcher
        if matcher is None:
            self.matcher = NonBranchingMatcher()
        self.replacement_fn = replacement_fn
        self.name = name
        self.kwargs = kwargs


def contextagnostic(cls):
    mixin_class = None
    # These need to be sorted from most specific parent class to least specific parent class!
    if issubclass(cls, ReplaceMatchWithModulePass):
        mixin_class = ContextAgnosticReplaceMatchWithModulePassMixIn
    elif issubclass(cls, ReplaceSequentialPatternPass):
        mixin_class = ContextAgnosticReplaceSequentialPatternPassMixIn
    elif issubclass(cls, SequentialPass):
        mixin_class = ContextAgnosticSequentialPassMixIn
    elif issubclass(cls, Pass):
        mixin_class = ContextAgnosticPassMixIn
    else:
        raise Exception(f"Tried to decorate class {cls} as contextagnostic, but failed!")
    return type(cls.__name__, (cls, mixin_class), {})


def contextaware(cls):
    mixin_class = None
    # These need to be sorted from most specific parent class to least specific parent class!
    if issubclass(cls, ReplaceMatchWithModulePass):
        mixin_class = ContextAwareReplaceMatchWithModulePassMixIn
    elif issubclass(cls, ReplaceSequentialPatternPass):
        mixin_class = ContextAwareReplaceSequentialPatternPassMixIn
    elif issubclass(cls, SequentialPass):
        mixin_class = ContextAwareSequentialPassMixIn
    elif issubclass(cls, Pass):
        mixin_class = ContextAwarePassMixIn
    else:
        raise Exception(f"Tried to decorate class {cls} as contextaware, but failed!")
    return type(cls.__name__, (cls, mixin_class), {})
