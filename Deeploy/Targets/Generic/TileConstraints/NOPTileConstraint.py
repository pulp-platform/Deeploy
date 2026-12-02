# SPDX-FileCopyrightText: 2023 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

from Deeploy.DeeployTypes import NetworkContext
from Deeploy.TilingExtension.TileConstraint import TileConstraint
from Deeploy.TilingExtension.TilerModel import TilerModel


class NOPTileConstraint(TileConstraint):

    @staticmethod
    def add_geometrical_constraint(tiler_model: TilerModel, parse_dict: dict, ctxt: NetworkContext) -> TilerModel:

        input_buffer_name = parse_dict['data_in']
        output_buffer_name = parse_dict['data_out']

        pointer: list[str] = []

        for key, value in parse_dict.items():
            if not isinstance(value, str):
                continue

            if ctxt.is_global(value) or ctxt.is_local(value):
                pointer.append(value)

        #Add I/O dimensions to the model as variables
        for buffer_name in [input_buffer_name, output_buffer_name]:

            _buffer = ctxt.lookup(buffer_name)

            tiler_model.add_tensor_dim_to_model(ctxt, buffer_name)

            for idx, shape_dim in enumerate(_buffer.shape):
                tiler_model.add_constraint(
                    tiler_model.get_tensor_dim_var(tensor_name = buffer_name, dim_idx = idx) <= shape_dim)

        # Remove unused tensors from deployment
        for buffer_name in pointer:
            if buffer_name not in [input_buffer_name, output_buffer_name]:
                ctxt.lookup(buffer_name)._deploy = False

        return tiler_model
