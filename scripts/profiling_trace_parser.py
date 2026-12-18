# SPDX-FileCopyrightText: 2024 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

import re
from dataclasses import dataclass
from typing import Literal, get_args

BufferingMode = Literal["SB", "DB"]


@dataclass
class LayerProfiling:
    buffering_mode: BufferingMode
    ops: int
    kernel_cycles: list[int]
    input_dma_cycles: list[int]
    output_dma_cycles: list[int]


class ProfilingTraceParser:

    line_regex = re.compile(
        r"\[(\w+)\]\[(SB|DB)\]\[(\d+) ops\]\[Tile \d+\] (Input DMA|Output DMA|Kernel) took (\d+) cycles\n")

    def parse(self, trace: str) -> dict[str, LayerProfiling]:
        layer_profilings: dict[str, LayerProfiling] = {}
        for match in ProfilingTraceParser.line_regex.finditer(trace):
            layer_name, buffering_mode, ops, measurement_name, cycles = match.groups()

            if layer_name not in layer_profilings:
                assert buffering_mode in get_args(BufferingMode), f"Unsupported bufferingMode {buffering_mode}"
                layer_profilings[layer_name] = LayerProfiling(
                    buffering_mode = buffering_mode,  # type: ignore
                    ops = int(ops),
                    kernel_cycles = [],
                    input_dma_cycles = [],
                    output_dma_cycles = [])

            if measurement_name == "Kernel":
                layer_profilings[layer_name].kernel_cycles.append(int(cycles))
            elif measurement_name == "Input DMA":
                layer_profilings[layer_name].input_dma_cycles.append(int(cycles))
            elif measurement_name == "Output DMA":
                layer_profilings[layer_name].output_dma_cycles.append(int(cycles))
            else:
                raise RuntimeError(f"Unsupported measurement name: {measurement_name}")

        return layer_profilings
