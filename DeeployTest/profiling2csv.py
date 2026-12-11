# SPDX-FileCopyrightText: 2024 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

import argparse
import csv
import dataclasses

from prettytable import PrettyTable
from test_utils.profiling_trace_parser import LayerProfiling, ProfilingTraceParser


@dataclasses.dataclass
class LayerInfo:
    name: str
    buffering_mode: str
    ops: int
    total_kernel_cycles: int
    total_input_dma_cycles: int
    total_output_dma_cycles: int


def layer_info_from_profiling(name: str, profiling: LayerProfiling) -> LayerInfo:
    return LayerInfo(name = name,
                     buffering_mode = profiling.buffering_mode,
                     ops = profiling.ops,
                     total_kernel_cycles = sum(profiling.kernel_cycles),
                     total_input_dma_cycles = sum(profiling.input_dma_cycles),
                     total_output_dma_cycles = sum(profiling.output_dma_cycles))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description = 'Parse and visualize profiling results')
    parser.add_argument('trace_path', type = str, help = 'Path to the profiling trace file')
    parser.add_argument('-o',
                        '--output_path',
                        type = str,
                        default = "profile.csv",
                        help = 'Path to the output CSV file')
    parser.add_argument('--table',
                        action = 'store_true',
                        default = False,
                        help = 'Print a table of the profiled results.')
    args = parser.parse_args()

    profiling_parser = ProfilingTraceParser()

    with open(args.trace_path, "r") as f:
        layer_profilings = profiling_parser.parse(f.read())

    fieldnames = [field.name for field in dataclasses.fields(LayerInfo)]
    layer_infos = [layer_info_from_profiling(name, profiling) for name, profiling in layer_profilings.items()]

    with open(args.output_path, 'w', newline = '') as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames = fieldnames)

        writer.writeheader()
        for info in layer_infos:
            writer.writerow(dataclasses.asdict(info))

    if args.table:
        table = PrettyTable(field_names = fieldnames)
        for info in layer_infos:
            table.add_row(dataclasses.astuple(info))
        print(table)
