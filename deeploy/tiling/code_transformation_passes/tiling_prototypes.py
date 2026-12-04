# SPDX-FileCopyrightText: 2024 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

from abc import ABC
from dataclasses import dataclass
from typing import Literal

from deeploy.deeploy_types import CodeSnippet, ExecutionBlock, NodeTemplate


@dataclass
class TilingMetaInfo:
    node_name: str
    node_ops: int
    num_tiles: str
    total_num_tiles: int
    tile_idx_ptr: str
    tile_idx_var: str
    kernel_level_tiling: bool


class PrototypeTilingMixIn(ABC):

    @classmethod
    def generate_setup_and_teardown_code(cls, execution_block: ExecutionBlock, meta_info: TilingMetaInfo,
                                         setup_statements: list[CodeSnippet],
                                         teardown_statements: list[CodeSnippet]) -> ExecutionBlock:

        for transaction in reversed(setup_statements):
            execution_block.add_left(transaction.template, transaction.op_repr)

        for transaction in teardown_statements:
            execution_block.add_right(transaction.template, transaction.op_repr)

        return execution_block

    @classmethod
    def generate_loop_code(cls, execution_block: ExecutionBlock, meta_info: TilingMetaInfo,
                           open_loop_statements: list[CodeSnippet], ingress_dma_statements: list[CodeSnippet],
                           egress_dma_statements: list[CodeSnippet],
                           close_loop_statements: list[CodeSnippet]) -> ExecutionBlock:

        for transaction in reversed(open_loop_statements + ingress_dma_statements):
            execution_block.add_left(transaction.template, transaction.op_repr)

        for transaction in egress_dma_statements + close_loop_statements:
            execution_block.add_right(transaction.template, transaction.op_repr)

        return execution_block

    @classmethod
    def generate_all_tiling_code(cls, execution_block: ExecutionBlock, meta_info: TilingMetaInfo,
                                 ingress_dma_statements: list[CodeSnippet], egress_dma_statements: list[CodeSnippet],
                                 open_loop_statements: list[CodeSnippet], close_loop_statements: list[CodeSnippet],
                                 setup_statements: list[CodeSnippet],
                                 teardown_statements: list[CodeSnippet]) -> ExecutionBlock:

        execution_block = cls.generate_loop_code(execution_block, meta_info, open_loop_statements,
                                                 ingress_dma_statements, egress_dma_statements, close_loop_statements)

        execution_block = cls.generate_setup_and_teardown_code(execution_block, meta_info, setup_statements,
                                                               teardown_statements)

        return execution_block


class ProfilingPrototypeMixIn(ABC):
    _measure_cycles = NodeTemplate("""
    ${measurements}[${tileIdxVar}] = getCycles();
    """)

    _measurement_array_declaration = NodeTemplate("""
    uint32_t ${measurements}[${totalNumTiles}];
    """)

    _string_declaration = NodeTemplate("""
    const static char ${name}[] = "${string}";
    """)

    _print_loop_setup = NodeTemplate("""
    StopTimer();
    printf("===== Profiling ${nodeName} =====\\n");
    for (int ${profileIdxVar} = ((*${tileIdxPtr} > 0) ? ${numTiles}[(*${tileIdxPtr} - 1)] : 0);
        ${profileIdxVar} < ${numTiles}[*${tileIdxPtr}];
        ${profileIdxVar}++){
    """)

    _measurement_declaration = NodeTemplate("""
    uint32_t ${measurement} = ${measurementsEnd}[${profileIdxVar}] - ${measurementsStart}[${profileIdxVar}];
    """)

    _print_cycle_difference = NodeTemplate("""
    printf("%s%u] %s%6u%s", ${prefixStr}, ${profileIdxVar}, "${flavorStr}", \
    ${measurement}, ${suffixStr});
    """)

    _print_cycle_contribution = NodeTemplate("""
    uint32_t total = ${measurementInput} + ${measurementKernel} + ${measurementOutput};
    uint32_t dma = ${measurementInput} + ${measurementOutput};
    float overhead_percentage = (total == 0) ? 0 : dma * 100.0f / total;
    float kernel_percentage = (total == 0) ? 0 : ${measurementKernel} * 100.0f / total;
    printf("%s%u] Total      :%6u cycles (%2.1f%% Kernel + %2.1f%% Overhead, %u + %u)\\n", ${prefixStr}, ${profileIdxVar}, total, kernel_percentage, overhead_percentage    , ${measurementKernel}, dma);
    """)

    _print_loop_teardown = NodeTemplate("""
    }
    StartTimer();
    """)

    _measure_condition_setup = NodeTemplate("""
    if(${cond}){
    """)

    _measure_condition_end = NodeTemplate("""
    }
    """)

    @classmethod
    def measurement_array_declaration(cls, execution_block: ExecutionBlock, meta_info: TilingMetaInfo,
                                      buffering_str: Literal["SB", "DB"]) -> ExecutionBlock:

        node_name = meta_info.node_name
        num_tiles = meta_info.num_tiles
        total_num_tiles = meta_info.total_num_tiles
        node_ops = meta_info.node_ops

        measurements_list = [
            "ingress_dma_wait_start", "ingress_dma_wait_end", "egress_dma_wait_start", "egress_dma_wait_end"
        ]

        if meta_info.kernel_level_tiling:
            measurements_list = ["kernel_start", "kernel_end"] + measurements_list

        for measurements in measurements_list:
            execution_block.add_left(cls._measurement_array_declaration, {
                "measurements": f"{node_name}_{measurements}_measurements",
                "totalNumTiles": total_num_tiles
            })

        execution_block.add_left(cls._string_declaration, {
            "name": f"{node_name}_prefix",
            "string": f"[{node_name}][{buffering_str}][{node_ops} ops][Tile ",
        })

        execution_block.add_left(cls._string_declaration, {
            "name": f"{node_name}_suffix",
            "string": " cycles \\n",
        })

        return execution_block

    @classmethod
    def inject_print_cycle_diff(cls, execution_block: ExecutionBlock, meta_info: TilingMetaInfo) -> ExecutionBlock:

        num_tiles = meta_info.num_tiles
        node_name = meta_info.node_name
        tile_idx_ptr = meta_info.tile_idx_ptr
        profile_idx_var = "PROFILING_I"

        execution_block.add_right(cls._print_loop_setup, {
            "numTiles": num_tiles,
            "nodeName": node_name,
            "profileIdxVar": profile_idx_var,
            "tileIdxPtr": tile_idx_ptr,
        })

        execution_block.add_right(
            cls._measurement_declaration, {
                "measurement": f"{node_name}_ingress_dma_wait_measurement",
                "measurementsStart": f"{node_name}_ingress_dma_wait_start_measurements",
                "measurementsEnd": f"{node_name}_ingress_dma_wait_end_measurements",
                "profileIdxVar": profile_idx_var,
            })

        if meta_info.kernel_level_tiling:
            execution_block.add_right(
                cls._measurement_declaration, {
                    "measurement": f"{node_name}_kernel_measurement",
                    "measurementsStart": f"{node_name}_kernel_start_measurements",
                    "measurementsEnd": f"{node_name}_kernel_end_measurements",
                    "profileIdxVar": profile_idx_var,
                })

        execution_block.add_right(
            cls._measurement_declaration, {
                "measurement": f"{node_name}_egress_dma_wait_measurement",
                "measurementsStart": f"{node_name}_egress_dma_wait_start_measurements",
                "measurementsEnd": f"{node_name}_egress_dma_wait_end_measurements",
                "profileIdxVar": profile_idx_var,
            })

        execution_block.add_right(
            cls._print_cycle_difference, {
                "prefixStr": f"{node_name}_prefix",
                "suffixStr": f"{node_name}_suffix",
                "flavorStr": "Pre-Kernel :",
                "measurement": f"{node_name}_ingress_dma_wait_measurement",
                "profileIdxVar": profile_idx_var,
            })

        if meta_info.kernel_level_tiling:
            execution_block.add_right(
                cls._print_cycle_difference, {
                    "prefixStr": f"{node_name}_prefix",
                    "suffixStr": f"{node_name}_suffix",
                    "flavorStr": "Kernel     :",
                    "measurement": f"{node_name}_kernel_measurement",
                    "profileIdxVar": profile_idx_var,
                })

        execution_block.add_right(
            cls._print_cycle_difference, {
                "prefixStr": f"{node_name}_prefix",
                "suffixStr": f"{node_name}_suffix",
                "flavorStr": "Post-Kernel:",
                "measurement": f"{node_name}_egress_dma_wait_measurement",
                "profileIdxVar": profile_idx_var,
            })

        # Total Time: Input + Kernel + Output
        # Overhead: (Input + Output) / Total
        if meta_info.kernel_level_tiling:
            execution_block.add_right(
                cls._print_cycle_contribution, {
                    "prefixStr": f"{node_name}_prefix",
                    "measurementInput": f"{node_name}_ingress_dma_wait_measurement",
                    "measurementKernel": f"{node_name}_kernel_measurement",
                    "measurementOutput": f"{node_name}_egress_dma_wait_measurement",
                    "profileIdxVar": profile_idx_var,
                })

        execution_block.add_right(cls._print_loop_teardown, {})

        return execution_block

    @classmethod
    def kernel_profiling_wrap(cls, execution_block: ExecutionBlock, meta_info: TilingMetaInfo) -> ExecutionBlock:
        node_name = meta_info.node_name
        tile_idx_var = meta_info.tile_idx_var

        if meta_info.kernel_level_tiling:
            execution_block.add_left(cls._measure_cycles, {
                "measurements": f"{node_name}_kernel_start_measurements",
                "tileIdxVar": tile_idx_var
            })
            execution_block.add_right(cls._measure_cycles, {
                "measurements": f"{node_name}_kernel_end_measurements",
                "tileIdxVar": tile_idx_var
            })

        return execution_block
