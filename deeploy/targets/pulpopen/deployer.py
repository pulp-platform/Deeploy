# SPDX-FileCopyrightText: 2023 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

from collections.abc import Callable

import numpy as np
import onnx_graphsurgeon as gs

from deeploy import NO_VERBOSITY, CodeGenVerbosity, ConstantBuffer, DeploymentPlatform, NodeTemplate, \
    SignPropDeployer, TopologyOptimizer, VariableBuffer
from deeploy.data_types import Pointer
from deeploy.stdlib.passes import RemoveGlobalOutputReshapePass, ReshapeConstOptPass, TransposeConstOptPass, \
    TransposeMatmulInputsPass, TransposeMergePass, TransposeNoPermOptPass, TransposeSplitPass
from deeploy.targets.pulpopen.platform import PULPClusterEngine
from deeploy.targets.pulpopen.topology_optimization_passes.layout_passes import PULPNCHWtoNHWCPass
from deeploy.targets.pulpopen.topology_optimization_passes.passes import RQAddTransposeSquashPass

_l3_alloc_template = NodeTemplate("""
${locPtr} = cl_ram_malloc(${size});
""")

_l3_init_template = NodeTemplate("""
load_file_to_ram(${locPtr}, "${ext_name}.hex");
""")


class PULPDeployer(SignPropDeployer):

    def __init__(self,
                 graph: gs.Graph,
                 deployment_platform: DeploymentPlatform,
                 input_types: dict[str, type[Pointer]],
                 lowering_optimizer: TopologyOptimizer,
                 scheduler: Callable = lambda x: x,
                 name: str = 'DeeployNetwork',
                 default_channels_first = False,
                 deeploy_state_dir: str = "DeeployStateDir",
                 input_offsets = {}):
        super().__init__(graph,
                         deployment_platform,
                         input_types,
                         lowering_optimizer,
                         scheduler,
                         name,
                         default_channels_first = default_channels_first,
                         deeploy_state_dir = deeploy_state_dir,
                         input_offsets = input_offsets)

        self.lowering_optimizer.passes += [
            TransposeMatmulInputsPass(),
            PULPNCHWtoNHWCPass(self.default_channels_first),
            TransposeSplitPass(),
            RQAddTransposeSquashPass(),
            TransposeSplitPass(),
            TransposeMergePass(),
            TransposeConstOptPass(),
            ReshapeConstOptPass(),
            TransposeNoPermOptPass(),
            RemoveGlobalOutputReshapePass(),
        ]

    def annotate_n_cores(self) -> None:
        for layer in self.layer_binding.values():
            node = layer.node
            engine = self._select_engine(node)
            op_repr = layer.mapper.parser.op_repr
            if isinstance(engine, PULPClusterEngine):
                op_repr["n_cores"] = engine.n_cores

    def bind(self) -> bool:
        # LMACAN: THIS IS A STOP GAP SOLUTION. DONT REUSE. I MEAN IT. I WILL FIND YOU.
        self.annotate_n_cores()

        # SCHEREMO: THIS IS A STOP GAP SOLUTION. DONT REUSE. I MEAN IT. I WILL FIND YOU.
        if not super().bind():
            return False

        self.ctxt.hoist_global_definition("cluster_dev", "extern struct pi_device cluster_dev;")
        return True

    def _l3_const_buffer(self) -> list[VariableBuffer]:
        return [
            buf for buf in self.ctxt.global_objects.values() if isinstance(buf, VariableBuffer) and buf._deploy
            and len(buf._users) > 0 and getattr(buf, "_memory_level", None) == "L3"
        ]

    def code_transform(self, verbose: CodeGenVerbosity = NO_VERBOSITY):
        super().code_transform(verbose)

        output_names = [buf.name for buf in self.graph.outputs]
        l3_buffers = [buf for buf in self._l3_const_buffer() if buf.name not in output_names]
        for idx, buf in enumerate(l3_buffers):
            buf.ext_name = str(idx)

    def generate_buffer_allocation_code(self) -> str:
        ret_str = super().generate_buffer_allocation_code()

        l3_file_str = ""
        l3_const_buffer = [
            buf for buf in self.ctxt.global_objects.values()
            if isinstance(buf, VariableBuffer) and buf.ext_name is not None
        ]

        for buf in l3_const_buffer:

            loc_ptr = str(buf._instance)
            ext_name = buf.ext_name
            size = np.prod(buf.shape) * (buf._type.referenced_type.type_width // 8)

            if isinstance(buf, ConstantBuffer):
                l3_file_str += _l3_alloc_template.generate({"locPtr": loc_ptr, "ext_name": ext_name, "size": size})

            l3_file_str += _l3_init_template.generate({"locPtr": loc_ptr, "ext_name": ext_name, "size": size})

        ret_str = ret_str + l3_file_str

        return ret_str
