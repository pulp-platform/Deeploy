# SPDX-FileCopyrightText: 2023 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

from collections.abc import Callable

import numpy as np
import onnx_graphsurgeon as gs

from Deeploy.AbstractDataTypes import Pointer
from Deeploy.CommonExtensions.NetworkDeployers.SignPropDeployer import SignPropDeployer
from Deeploy.CommonExtensions.OptimizationPasses.BindingsOptimizationPasses.AutoTranspose import AutoTransposeMergePass
from Deeploy.CommonExtensions.OptimizationPasses.TopologyOptimizationPasses.LoweringOptimizationPasses import \
    PULPNCHWtoNHWCPass, RemoveGlobalOutputReshapePass, TransposeMatmulInputsPass
from Deeploy.DeeployTypes import ConstantBuffer, DeploymentPlatform, NodeTemplate, TopologyOptimizer, VariableBuffer
from Deeploy.Targets.Generic.TopologyOptimizationPasses.Passes import ReshapeConstOptPass, TransposeConstOptPass, \
    TransposeMergePass, TransposeNoPermOptPass, TransposeSplitPass
from Deeploy.Targets.PULPOpen.Platform import PULPClusterEngine
from Deeploy.Targets.PULPOpen.TopologyOptimizationPasses.Passes import RQAddTransposeSquashPass

_l3_alloc_template = NodeTemplate("""
${locPtr} = cl_ram_malloc(${size});
""")

_l3_init_template = NodeTemplate("""
load_file_to_ram(${locPtr}, "${extName}.hex");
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

        self.ext_name_count = 0

    def annotate_n_cores(self) -> None:
        for layer in self.layer_binding.values():
            node = layer.node
            engine = self._select_engine(node)
            op_repr = layer.mapper.parser.op_repr
            if isinstance(engine, PULPClusterEngine):
                op_repr["n_cores"] = engine.n_cores

    def bind(self) -> bool:
        # SCHEREMO: THIS IS A STOP GAP SOLUTION. DONT REUSE. I MEAN IT. I WILL FIND YOU.
        # SCHEREMO: The BindingOptimizationPass system is fairly fragile;
        # it was designed this way because implementing further topology optimizations after
        # parsing is very involved. If there are further use-cases, we should consider making this effort,
        # but if there is only very few cases, this solution is okay.
        auto_transpose_pass = AutoTransposeMergePass()
        #self.ctxt, self.layerBinding = autoTransposePass.apply(self.ctxt, self.graph, self.layerBinding)

        # LMACAN: THIS IS A STOP GAP SOLUTION. DONT REUSE. I MEAN IT. I WILL FIND YOU.
        self.annotate_n_cores()

        # SCHEREMO: THIS IS A STOP GAP SOLUTION. DONT REUSE. I MEAN IT. I WILL FIND YOU.
        if not super().bind():
            return False

        self.ctxt.hoist_global_definition("cluster_dev", "extern struct pi_device cluster_dev;")
        return True

    def _l3_const_buffer(self) -> list[VariableBuffer]:
        return [
            buf for buf in self.ctxt.global_objects.values() if all([
                isinstance(buf, VariableBuffer) and buf._deploy,
                hasattr(buf, "_users") and len(buf._users) > 0,
                hasattr(buf, "_memoryLevel") and buf._memoryLevel == "L3",
            ])
        ]

    def _new_ext_name(self) -> str:
        name = str(self.ext_name_count)
        self.ext_name_count += 1
        return name

    def generate_buffer_allocation_code(self) -> str:
        ret_str = super().generate_buffer_allocation_code()

        l3_file_str = ""
        global_const_buffers = [
            buf for key, buf in self.ctxt.global_objects.items() if isinstance(buf, VariableBuffer) and buf._deploy
        ]
        non_arena_buffers = [buf for buf in global_const_buffers if buf._users != []]
        output_buff_names = [output_buffer.name for output_buffer in self.graph.outputs]

        l3_const_buffer = []
        for buf in non_arena_buffers:
            if hasattr(buf, "_memoryLevel") and buf._memoryLevel == "L3" and not buf.name in output_buff_names:
                l3_const_buffer.append(buf)

        for idx, buf in enumerate(l3_const_buffer):

            loc_ptr = str(buf._instance)
            ext_name = str(idx)
            buf.extName = ext_name
            size = np.prod(buf.shape) * (buf._type.referenced_type.type_width // 8)

            if isinstance(buf, ConstantBuffer):
                l3_file_str += _l3_alloc_template.generate({"locPtr": loc_ptr, "extName": ext_name, "size": size})

            l3_file_str += _l3_init_template.generate({"locPtr": loc_ptr, "extName": ext_name, "size": size})

        ret_str = ret_str + l3_file_str

        return ret_str
