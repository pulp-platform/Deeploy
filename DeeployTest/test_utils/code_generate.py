# SPDX-FileCopyrightText: 2023 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

import os

import numpy as np

from deeploy import CodeGenVerbosity, ConstantBuffer, NetworkDeployer, VariableBuffer
from deeploy.logging import DEFAULT_LOGGER as log
from deeploy.targets.mempool.platform import MemPoolPlatform
from deeploy.targets.pulpopen.platform import MemoryPULPPlatform, MemoryPULPPlatformWrapper, PULPPlatform
from deeploy.targets.snitch.platform import SnitchPlatform

_TEXT_ALIGN = 30


def _shape_broadcast(ctxt, value, name):
    if ctxt.is_global(f"{name}"):
        broadcast_shape = ctxt.lookup(f"{name}").shape
        repeat = np.prod(broadcast_shape) / np.prod(value.shape)
        # Raise error if repeat is not an integer
        if repeat % 1 != 0:
            raise ValueError(f"Input {name} has to be broadcastable to shape {broadcast_shape}!")
        repeat_num = np.tile(value, int(repeat))
        broadcast_num = repeat_num.reshape(-1)
        ctxt.lookup(f"{name}").shape = broadcast_num.shape
    else:
        broadcast_num = value

    return broadcast_num


def generate_test_inputs_header(deployer: NetworkDeployer, test_inputs: list) -> str:
    vectors = []
    ret_str = ""
    for index, values in enumerate(test_inputs):
        # WIESEP: Correctly handle empty arrays
        if np.prod(values.shape) == 0:
            continue

        buffer_name = f"input_{index}"

        #LMACAN: We have some tests which have extra inputs and this is a hack to circumvent that
        if not deployer.ctxt.is_buffer(buffer_name):
            continue

        values = _shape_broadcast(deployer.ctxt, values, buffer_name)

        buffer = deployer.ctxt.lookup(buffer_name)

        # When the input lives in L3, its data is delivered at runtime from
        # the readfs hex file (load_file_to_ram) and every L3-capable harness
        # skips the testInputVector memcpy for external (L3) addresses. Emitting
        # the data here would just duplicate the whole input tensor inside the
        # binary, so keep a NULL placeholder to preserve testInputVector[]
        # indexing without storing the data twice.
        if getattr(buffer, "_memory_level", None) == "L3":
            vectors.append("NULL")
            continue
        type_name = buffer._type.referenced_type.type_name
        type_width = buffer._type.referenced_type.type_width

        vector_name = f"testInputVector{index}"
        vectors.append(vector_name)

        ret_str += f"{type_name} {vector_name}[] ="
        ret_str += "{"
        if type_name == 'float32_t':
            list_str = (", ").join([f'{x}f' if not (np.isinf(x) or np.isnan(x)) else str(x) for x in values])
        else:
            list_str = (", ").join([str(x) for x in values])

        # WIESEP: Arrays have to be 4 byte aligned (at least in banshee)
        total_bytes = (values.size * type_width) // 8
        pad_bytes = (-total_bytes) % 4
        if pad_bytes:
            padding_elements = (pad_bytes * 8 + type_width - 1) // type_width
            list_str += ", " + (", ").join("0" for _ in range(padding_elements))

        ret_str += list_str
        ret_str += "};\n"

    ret_str += f"void* testInputVector[{len(vectors)}] = {{"
    ret_str += ", ".join(vectors)
    ret_str += "};\n"

    return ret_str


def generate_test_outputs_header(deployer: NetworkDeployer, test_outputs: list[np.ndarray]) -> str:
    ret_str = ""
    for index, values in enumerate(test_outputs):
        type_name = deployer.ctxt.lookup(f'output_{index}')._type.referenced_type.type_name
        type_width = deployer.ctxt.lookup(f'output_{index}')._type.referenced_type.type_width

        ret_str += f"#define OUTPUTTYPE {type_name}\n"
        ret_str += f"#define ISOUTPUTFLOAT {int(type_name == 'float32_t')}\n"
        ret_str += f"{type_name} testOutputVector{index}[] ="
        ret_str += "{"

        values = values.flatten()

        if type_name == "float32_t":
            list_str = (", ").join([f'{x}f' if not (np.isinf(x) or np.isnan(x)) else str(x) for x in values])
        else:
            list_str = (", ").join([str(x) for x in values])

        # WIESEP: Arrays have to be 4 byte aligned (at least in banshee)
        total_bytes = (len(values) * type_width) // 8
        pad_bytes = (-total_bytes) % 4
        if pad_bytes:
            padding_elements = (pad_bytes * 8 + type_width - 1) // type_width
            list_str += ", " + (", ").join("0" for _ in range(padding_elements))

        ret_str += list_str
        ret_str += "};\n"

    ret_str += f"void* testOutputVector[{len(test_outputs)}] = " + "{"
    ret_str += ", ".join([f"testOutputVector{idx}" for idx, _ in enumerate(test_outputs)])
    ret_str += "};\n"

    return ret_str


def generate_test_network_header(deployer: NetworkDeployer) -> str:

    ret_str = ""

    ret_str += """
    #ifndef __DEEPLOY_HEADER__
    #define __DEEPLOY_HEADER__
    #include <stdio.h>
    #include <stdint.h>
    #include <stdlib.h>
    """
    ret_str += deployer.generate_include_string()
    if isinstance(deployer.platform, (PULPPlatform, MemoryPULPPlatform, MemoryPULPPlatformWrapper)):
        ret_str += """
        void RunNetwork();
        void InitNetwork();

        """
    else:
        ret_str += """
        void RunNetwork(uint32_t core_id, uint32_t numThreads);
        void InitNetwork(uint32_t core_id, uint32_t numThread);

        """

    ret_str += deployer.generate_io_buffer_initialization_code()
    ret_str += """
    #endif
    """

    return ret_str


def generate_test_network_implementation(deployer: NetworkDeployer, verbosity_cfg: CodeGenVerbosity) -> str:
    ret_str = ""

    ret_str += """#include <stdio.h>
    #include <stdlib.h>
    #include <math.h>
    """
    ret_str += deployer.generate_include_string()
    ret_str += """

    #include "Network.h"

    """

    ret_str += deployer.generate_buffer_initialization_code()
    ret_str += deployer.generate_global_definition_code()

    # MemPool and Snitch declare intermediate buffers at file scope (before RunNetwork) so they are shared across cores.
    if isinstance(deployer.platform, (MemPoolPlatform, SnitchPlatform)):
        ret_str += deployer.generate_inference_initialization_code()
        ret_str += """
        void RunNetwork(__attribute__((unused)) uint32_t core_id, __attribute__((unused)) uint32_t numThreads){
        """
    elif isinstance(deployer.platform, (PULPPlatform, MemoryPULPPlatform, MemoryPULPPlatformWrapper)):
        ret_str += """
        void RunNetwork(){
        """
        ret_str += deployer.generate_inference_initialization_code()
    else:
        ret_str += """
        void RunNetwork(__attribute__((unused)) uint32_t core_id, __attribute__((unused)) uint32_t numThreads){
        """
        ret_str += deployer.generate_inference_initialization_code()

    ret_str += deployer.generate_function(verbosity_cfg)
    if isinstance(deployer.platform, (PULPPlatform, MemoryPULPPlatform, MemoryPULPPlatformWrapper)):
        ret_str += """
        }

        void InitNetwork(){
        """
    else:
        ret_str += """
        }

        void InitNetwork(__attribute__((unused)) uint32_t core_id, __attribute__((unused)) uint32_t numThreads){
        """
    ret_str += deployer.generate_engine_initialization_code()
    ret_str += deployer.generate_buffer_allocation_code()
    ret_str += """
    }
    """

    return ret_str


def generate_l3_hex_dump(deployer: NetworkDeployer, path: str, test_inputs: list, test_outputs: list):

    def type2_type_str(data_type) -> tuple[str, int]:
        if data_type.referenced_type.type_name == "float32_t":
            ret_str = "float32"
            width = 32
        else:
            width = data_type.referenced_type.type_width
            signed = (data_type.referenced_type.type_min < 0)

            ret_str = ""

            if signed:
                ret_str += "int"
            else:
                ret_str += "uint"

            ret_str += str(width)

        return ret_str, width

    def dump_buffer(buf: VariableBuffer, path: str):

        # Check if buffer name matches exactly "input_N" or "output_N" pattern
        parts = buf.name.split("_")
        if len(parts) == 2 and parts[0] == "input" and parts[1].isdigit():
            idx = int(parts[1])
            array = _shape_broadcast(deployer.ctxt, test_inputs[idx], f"input_{idx}")

        elif len(parts) == 2 and parts[0] == "output" and parts[1].isdigit():
            idx = int(parts[1])
            array = _shape_broadcast(deployer.ctxt, test_outputs[idx], f"output_{idx}")

        elif isinstance(buf, ConstantBuffer):
            array = buf.values
        else:
            raise Exception(f"Unexpected buffer {buf}!")

        type_str, width = type2_type_str(buf._type)

        # Word alignment (types of 32 bits or wider are already word-aligned)
        mod = max(1, 32 // width)
        padding_length = (mod - (array.size % mod)) % mod
        padded_array = np.pad(array.flatten(), (0, padding_length), 'constant')

        padded_array.astype(type_str).tofile(path)

    # LMACAN: Dump all global buffers with an "ext_name"
    os.makedirs(path, exist_ok = True)
    for buf in deployer.ctxt.global_objects.values():
        if isinstance(buf, VariableBuffer) and buf.ext_name is not None:
            path_name = os.path.join(path, f"{buf.ext_name}.hex")
            dump_buffer(buf, path_name)


def generate_test_network(deployer: NetworkDeployer, test_inputs: list[np.ndarray], test_outputs: list[np.ndarray],
                          dumpdir: str, verbosity_cfg: CodeGenVerbosity) -> None:
    assert deployer.prepared, "An unprepared deployer was given"

    # Create input and output vectors
    os.makedirs(dumpdir, exist_ok = True)

    test_input_str = generate_test_inputs_header(deployer, test_inputs)
    with open(f'{dumpdir}/testinputs.h', "w") as f:
        f.write(test_input_str)

    test_output_str = generate_test_outputs_header(deployer, test_outputs)
    with open(f'{dumpdir}/testoutputs.h', "w") as f:
        f.write(test_output_str)

    # Generate code for Network
    test_network_header_str = generate_test_network_header(deployer)
    with open(f'{dumpdir}/Network.h', "w") as f:
        f.write(test_network_header_str)

    test_network_implementation_str = generate_test_network_implementation(deployer, verbosity_cfg)
    with open(f'{dumpdir}/Network.c', "w") as f:
        f.write(test_network_implementation_str)

    generate_l3_hex_dump(deployer, os.path.join(f'{dumpdir}', 'hex'), test_inputs, test_outputs)

    clang_format = "{BasedOnStyle: llvm, IndentWidth: 2, ColumnLimit: 160}"
    for file_name in ("Network.c", "Network.h", "testoutputs.h", "testinputs.h"):
        status = os.system(f'clang-format -i --style="{clang_format}" {dumpdir}/{file_name}')
        if status != 0:
            log.warning(f"clang-format failed on {dumpdir}/{file_name} (status {status}); left unformatted")
