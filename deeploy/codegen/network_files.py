# SPDX-FileCopyrightText: 2026 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0
"""C files of a deployed network and of its test vectors."""

import os
import subprocess

import numpy as np

from deeploy.data_types.abstract import BaseType
from deeploy.ir.context import NO_VERBOSITY, CodeGenVerbosity, NetworkContext
from deeploy.ir.deployment import NetworkDeployer
from deeploy.logging import DEFAULT_LOGGER as log

_CLANG_FORMAT_STYLE = "{BasedOnStyle: llvm, IndentWidth: 2, ColumnLimit: 160}"


def _shape_broadcast(ctxt: NetworkContext, value: np.ndarray, name: str) -> np.ndarray:
    if not ctxt.is_global(name):
        return value

    broadcast_shape = ctxt.lookup(name).shape
    broadcast_size = np.prod(broadcast_shape)
    value_size = np.prod(value.shape)
    if broadcast_size % value_size != 0:
        raise ValueError(f"Input {name} has to be broadcastable to shape {broadcast_shape}!")
    repeat_num = np.tile(value, int(broadcast_size // value_size))
    return repeat_num.reshape(-1)


def _c_array(data_type: type[BaseType], name: str, values: np.ndarray) -> str:
    values = values.flatten()
    if data_type.type_name == "float32_t":
        elements = [f"{x}f" if not (np.isinf(x) or np.isnan(x)) else str(x) for x in values]
    else:
        elements = [str(int(x)) for x in values]

    # WIESEP: Arrays have to be 4 byte aligned (at least in Banshee)
    pad_bytes = (-(values.size * data_type.type_width // 8)) % 4
    if pad_bytes:
        elements += ["0"] * ((pad_bytes * 8 + data_type.type_width - 1) // data_type.type_width)

    return f"const {data_type.type_name} {name}[] = {{{', '.join(elements)}}};\n"


def _write(out_dir: str, file_name: str, source: str) -> None:
    path = os.path.join(out_dir, file_name)
    with open(path, "w") as f:
        f.write(source)
    try:
        subprocess.run(["clang-format", "-i", f"--style={_CLANG_FORMAT_STYLE}", path], check = True)
    except (OSError, subprocess.CalledProcessError) as e:
        log.warning(f"clang-format failed on {path} ({e}); left unformatted")


def generate_network_header(deployer: NetworkDeployer) -> str:
    """Returns ``<name>.h``: the I/O buffers and the entry points.

    ``<name>`` is the deployer's name.
    """
    name = deployer.name
    params = deployer.entry_point_parameters
    return f"""
    #ifndef {name.upper()}_H
    #define {name.upper()}_H
    #include <stdint.h>
    {deployer.generate_include_string()}
    void {name}_run({params});
    void {name}_init({params});

    {deployer.generate_io_buffer_initialization_code()}
    #endif
    """


def generate_network_source(deployer: NetworkDeployer, verbosity_cfg: CodeGenVerbosity = NO_VERBOSITY) -> str:
    """Returns ``<name>.c``: ``<name>_run`` and ``<name>_init``.

    ``<name>`` is the deployer's name.
    """
    name = deployer.name
    params = deployer.entry_point_parameters
    file_scope = deployer.generate_buffer_initialization_code() + deployer.generate_global_definition_code()
    run_scope = deployer.generate_inference_initialization_code()
    if deployer.file_scope_buffers:
        file_scope, run_scope = file_scope + run_scope, ""

    return f"""#include <stdio.h>
    #include <stdlib.h>
    #include <math.h>

    #include "{name}.h"

    {file_scope}
    void {name}_run({params}){{
    {run_scope}{deployer.generate_function(verbosity_cfg)}
    }}

    void {name}_init({params}){{
    {deployer.generate_engine_initialization_code()}{deployer.generate_buffer_allocation_code()}
    }}
    """


def generate_test_vectors_header(deployer: NetworkDeployer) -> str:
    """Returns ``<name>_test_vectors.h``: the declarations of the test
    inputs, the expected outputs and which outputs are float.

    ``<name>`` is the deployer's name.
    """
    name = deployer.name
    return f"""
    #ifndef {name.upper()}_TEST_VECTORS_H
    #define {name.upper()}_TEST_VECTORS_H
    #include <stdint.h>
    extern const void* const {name}_test_inputs[];
    extern const void* const {name}_test_outputs[];
    extern const uint8_t {name}_test_outputs_is_float[];
    #endif
    """


def generate_test_vectors_source(deployer: NetworkDeployer, test_inputs: list[np.ndarray],
                                 test_outputs: list[np.ndarray]) -> str:
    """Returns ``<name>_test_vectors.c``: the test inputs and the
    expected outputs as C arrays, and a flag per output that is 1 for a
    float output.

    ``<name>`` is the deployer's name.
    """
    name = deployer.name
    arrays = ""

    inputs = []
    for index, values in enumerate(test_inputs):
        if np.prod(values.shape) == 0:
            continue

        buffer_name = f"input_{index}"

        # Skip inputs the network does not use
        if not deployer.ctxt.is_buffer(buffer_name):
            continue

        values = _shape_broadcast(deployer.ctxt, values, buffer_name)

        vector_name = f"{name}_test_input_{index}"
        inputs.append(vector_name)
        arrays += _c_array(deployer.ctxt.lookup(buffer_name)._type.referenced_type, vector_name, values)

    outputs = []
    is_float = []
    for index, values in enumerate(test_outputs):
        data_type = deployer.ctxt.lookup(f"output_{index}")._type.referenced_type

        vector_name = f"{name}_test_output_{index}"
        outputs.append(vector_name)
        is_float.append(str(int(data_type.type_name == "float32_t")))
        arrays += _c_array(data_type, vector_name, values)

    return f"""
    #include "{name}.h"
    #include "{name}_test_vectors.h"

    {arrays}
    const void* const {name}_test_inputs[{len(inputs)}] = {{{', '.join(inputs)}}};
    const void* const {name}_test_outputs[{len(outputs)}] = {{{', '.join(outputs)}}};
    const uint8_t {name}_test_outputs_is_float[{len(outputs)}] = {{{', '.join(is_float)}}};
    """


def write_network(deployer: NetworkDeployer, out_dir: str, verbosity_cfg: CodeGenVerbosity = NO_VERBOSITY) -> None:
    """Writes ``<name>.c`` and ``<name>.h``, formatted with
    clang-format when it is installed.

    ``<name>`` is the deployer's name. The header declares the network's
    I/O buffers, ``<name>_init``, which allocates them, and
    ``<name>_run``, which runs the network once.

    Parameters
    ----------
    deployer : NetworkDeployer
        A prepared deployer.
    out_dir : str
        Folder for the files; created if missing.
    verbosity_cfg : CodeGenVerbosity
        Passed to the deployer's code generation.
    """
    assert deployer.prepared, "An unprepared deployer was given"

    os.makedirs(out_dir, exist_ok = True)
    _write(out_dir, f"{deployer.name}.h", generate_network_header(deployer))
    _write(out_dir, f"{deployer.name}.c", generate_network_source(deployer, verbosity_cfg))


def write_test_vectors(deployer: NetworkDeployer, test_inputs: list[np.ndarray], test_outputs: list[np.ndarray],
                       out_dir: str) -> None:
    """Writes ``<name>_test_vectors.c`` and ``<name>_test_vectors.h``,
    formatted with clang-format when it is installed.

    ``<name>`` is the deployer's name. The header declares
    ``<name>_test_inputs`` and ``<name>_test_outputs``, one pointer per
    network input and output, and ``<name>_test_outputs_is_float``, 1
    for each float output. The arrays are const, so a microcontroller
    keeps them in flash.

    Parameters
    ----------
    deployer : NetworkDeployer
        A prepared deployer.
    test_inputs : list[np.ndarray]
        Input values, one array per network input.
    test_outputs : list[np.ndarray]
        Expected outputs, one array per network output.
    out_dir : str
        Folder for the files; created if missing.
    """
    assert deployer.prepared, "An unprepared deployer was given"

    os.makedirs(out_dir, exist_ok = True)
    _write(out_dir, f"{deployer.name}_test_vectors.h", generate_test_vectors_header(deployer))
    source = generate_test_vectors_source(deployer, test_inputs, test_outputs)
    _write(out_dir, f"{deployer.name}_test_vectors.c", source)
