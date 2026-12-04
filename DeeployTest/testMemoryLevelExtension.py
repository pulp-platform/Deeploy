# SPDX-FileCopyrightText: 2022 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

import copy
import os

import numpy as np
import onnx
import onnx_graphsurgeon as gs
from testUtils.platformMapping import default_scheduler, map_deployer, map_platform, setup_memory_platform
from testUtils.testRunner import TestGeneratorArgumentParser, get_paths
from testUtils.typeMapping import infer_type_and_offset

from Deeploy.CommonExtensions.OptimizationPasses.TopologyOptimizationPasses.LoweringOptimizationPasses import \
    NCHWtoNHWCPass, TransposeMatmulInputsPass
from Deeploy.DeeployTypes import StructBuffer, VariableBuffer
from Deeploy.MemoryLevelExtension.MemoryLevels import MemoryHierarchy, MemoryLevel
from Deeploy.MemoryLevelExtension.NetworkDeployers.MemoryLevelDeployer import MemoryDeployerWrapper, \
    MemoryLevelAwareSignPropDeployer
from Deeploy.Targets.CortexM.Platform import CMSISEngine, CMSISPlatform, cmsis_mapping, cmsis_optimizer
from Deeploy.Targets.Generic.Platform import GenericEngine, GenericPlatform, generic_mapping, generic_optimizer
from Deeploy.Targets.Generic.TopologyOptimizationPasses.Passes import TransposeConstOptPass, TransposeMergePass
from Deeploy.Targets.MemPool.Platform import MemPoolEngine, MemPoolPlatform, mempool_mapping, mempool_optimizer
from Deeploy.Targets.PULPOpen.Platform import PULPClusterEngine, PULPPlatform, pulp_mapping, pulp_optimizer

if __name__ == '__main__':

    parser = TestGeneratorArgumentParser(description = "Test Utility for the Memory Level Extension.")
    args = parser.parse_args()

    input_types = {}
    input_offsets = {}

    _GENDIRROOT = f'TEST_{args.platform.upper()}'
    _GENDIR, _TESTDIR, _TESTNAME = get_paths(args.dir, _GENDIRROOT)

    print("GENDIR    : ", _GENDIR)
    print("TESTDIR   : ", _TESTDIR)
    print("TESTNAME  : ", _TESTNAME)

    _deeploy_state_dir = os.path.join(_GENDIR, "TEST_MEMORYLEVEL", "deeployStates")
    _DEEPLOYSTATEDIRMOCK = os.path.join(_GENDIR, "TEST_MEMORYLEVEL", "deeployStatesMock")

    onnx_graph = onnx.load_model(f'{_TESTDIR}/network.onnx')
    graph = gs.import_onnx(onnx_graph)
    # JUNGVI: Load a second graph for the mock deployer to avoid side effect of the graph being modified by the mocked deployer and then used by the regular deployer. gs.Graph don't support deepcopy hence I reload it.
    mock_graph = gs.import_onnx(onnx_graph)

    inputs = np.load(f'{_TESTDIR}/inputs.npz')
    tensors = graph.tensors()

    # Load as int64 and infer types later
    test_inputs = [inputs[x].reshape(-1).astype(np.int64) for x in inputs.files]

    # Instantiate Classes Requried for Memory Level Annotation Extension
    l3 = MemoryLevel(name = "L3", neighbour_names = ["L2"], size = 1024000)
    l2 = MemoryLevel(name = "L2", neighbour_names = ["L3", "L1"], size = 512000)
    l1 = MemoryLevel(name = "L1", neighbour_names = ["L2"], size = 128000)

    memory_hierarchy = MemoryHierarchy([l3, l2, l1])
    memory_hierarchy.set_default_memory_level("L3")
    default_target_memory_level = l1

    platform, sign_prop = map_platform(args.platform)

    for index, num in enumerate(test_inputs):
        _type, offset = infer_type_and_offset(num, sign_prop)
        input_types[f"input_{index}"] = _type
        input_offsets[f"input_{index}"] = offset
        if "CNN_Linear2" in args.dir:
            input_offsets[f"input_{index}"] = 0

    deployer = map_deployer(platform,
                            graph,
                            input_types,
                            deeploy_state_dir = _deeploy_state_dir,
                            input_offsets = input_offsets)

    if args.platform == "QEMU-ARM":

        mock_engine = CMSISEngine("MockCmsis", mapping = copy.copy(cmsis_mapping))
        mock_platform = CMSISPlatform(engines = [mock_engine])
        mock_platform = setup_memory_platform(mock_platform, memory_hierarchy, default_target_memory_level)

        mock_deployer = MemoryLevelAwareSignPropDeployer(mock_graph,
                                                         mock_platform,
                                                         input_types,
                                                         cmsis_optimizer,
                                                         default_scheduler,
                                                         name = "DeeployNetwork",
                                                         deeploy_state_dir = _deeploy_state_dir,
                                                         default_channels_first = False)

        # # Manually add the necessary optimization passes to parse WaveFormer
        mock_deployer.lowering_optimizer.passes += [
            TransposeMatmulInputsPass(),
            NCHWtoNHWCPass(deployer.default_channels_first),
            TransposeMergePass(),
            TransposeConstOptPass()
        ]

    elif args.platform == "MemPool":

        mock_engine = MemPoolEngine("MockMemPool", mapping = copy.copy(mempool_mapping))
        mock_platform = MemPoolPlatform(engines = [mock_engine])
        mock_platform = setup_memory_platform(mock_platform, memory_hierarchy, default_target_memory_level)

        mock_deployer = MemoryLevelAwareSignPropDeployer(mock_graph,
                                                         mock_platform,
                                                         input_types,
                                                         mempool_optimizer,
                                                         default_scheduler,
                                                         name = "DeeployNetwork",
                                                         deeploy_state_dir = _deeploy_state_dir,
                                                         default_channels_first = True)

    elif args.platform == "Generic":

        mock_engine = GenericEngine("MockGeneric", mapping = copy.copy(generic_mapping))
        mock_platform = GenericPlatform(engines = [mock_engine])
        mock_platform = setup_memory_platform(mock_platform, memory_hierarchy, default_target_memory_level)

        mock_deployer = MemoryLevelAwareSignPropDeployer(mock_graph,
                                                         mock_platform,
                                                         input_types,
                                                         generic_optimizer,
                                                         default_scheduler,
                                                         name = "DeeployNetworkMock",
                                                         deeploy_state_dir = _DEEPLOYSTATEDIRMOCK,
                                                         default_channels_first = True)

    elif args.platform == "Siracusa":

        mock_engine = PULPClusterEngine("MockPulpCluster", mapping = copy.copy(pulp_mapping))
        mock_platform = PULPPlatform(engines = [mock_engine])
        mock_platform = setup_memory_platform(mock_platform, memory_hierarchy, default_target_memory_level)

        mock_deployer = MemoryLevelAwareSignPropDeployer(mock_graph,
                                                         mock_platform,
                                                         input_types,
                                                         pulp_optimizer,
                                                         default_scheduler,
                                                         name = "DeeployNetworkMock",
                                                         deeploy_state_dir = _DEEPLOYSTATEDIRMOCK,
                                                         default_channels_first = False)

        # Manually add the necessary optimization pass to parse WaveFormer
        mock_deployer.lowering_optimizer.passes += [
            TransposeMatmulInputsPass(),
            NCHWtoNHWCPass(mock_deployer.default_channels_first),
            TransposeMergePass(),
            TransposeConstOptPass()
        ]

    else:
        raise RuntimeError(f"Deployment platform {args.platform} is not implemented")

    # Make the deployer memory-level aware
    deployer.platform = setup_memory_platform(deployer.platform, memory_hierarchy, default_target_memory_level)
    deployer = MemoryDeployerWrapper(deployer)

    # Run the middleware and backend
    mock_deployer.generate_function()
    deployer.generate_function()

    # Test if the Contexts are correctly annotated for both the deployer and the mockDeployer
    default_memory_level = deployer.platform.memory_hierarchy.get_default_memory_level()

    for buffer_name, buffer in deployer.ctxt.global_objects.items():
        if isinstance(buffer, VariableBuffer) and not isinstance(buffer, StructBuffer):
            assert buffer._memoryLevel == default_memory_level.name, f"Tensor {buffer_name} in global scope of the deployer is not annotated with the default memory level"

    for buffer_name, buffer in deployer.ctxt.local_objects.items():
        if isinstance(buffer, VariableBuffer) and not isinstance(buffer, StructBuffer):
            assert buffer._memoryLevel == default_memory_level.name, f"Tensor {buffer_name} in local scope of the deployer is not annotated with the default memory level"

    for buffer_name, buffer in mock_deployer.ctxt.global_objects.items():
        if isinstance(buffer, VariableBuffer) and not isinstance(buffer, StructBuffer):
            assert buffer._memoryLevel == default_memory_level.name, f"Tensor {buffer_name} in global scope of the mock deployer is not annotated with the default memory level"

    for buffer_name, buffer in mock_deployer.ctxt.local_objects.items():
        if isinstance(buffer, VariableBuffer) and not isinstance(buffer, StructBuffer):
            assert buffer._memoryLevel == default_memory_level.name, f"Tensor {buffer_name} in local scope of the mock deployer is not annotated with the default memory level"

    # Test if the memoryHierarchy attribute of the deployer and mockDeployer are equal
    assert mock_deployer.platform.memory_hierarchy == deployer.platform.memory_hierarchy, "Memory hierarchy of the deployer and mock deployer are not equal"

    # Test if the equality fails correctly if the memory hierarchy does not contain the same nodes
    l3 = MemoryLevel(name = "L3", neighbour_names = [], size = 1024000)
    memory_hierarchy_altered1 = MemoryHierarchy([l3])
    memory_hierarchy_altered1.set_default_memory_level("L3")
    mock_deployer.platform.memory_hierarchy = memory_hierarchy_altered1
    assert not mock_deployer.platform.memory_hierarchy == deployer.platform.memory_hierarchy, "Memory hierarchy of the deployer and mock deployer are equal but are not supposed to be"

    # Test if the equality fails correctly if the default memory hierarchy is not the same
    l3 = MemoryLevel(name = "L3", neighbour_names = ["L2"], size = 1024000)
    l2 = MemoryLevel(name = "L2", neighbour_names = ["L3", "L1"], size = 752000)
    l1 = MemoryLevel(name = "L1", neighbour_names = ["L2"], size = 128000)
    memory_hierarchy_altered2 = MemoryHierarchy([l3, l2, l1])
    memory_hierarchy_altered2.set_default_memory_level("L3")
    mock_deployer.platform.memory_hierarchy = memory_hierarchy_altered2
    assert not mock_deployer.platform.memory_hierarchy == deployer.platform.memory_hierarchy, "Memory hierarchy of the deployer and mock deployer are equal but are not supposed to be"

    print("Memory Level Extension test passed!")
