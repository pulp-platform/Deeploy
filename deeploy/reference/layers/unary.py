# SPDX-FileCopyrightText: 2021 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

from deeploy import ONNXLayer
from deeploy.reference.layers.elementwise import SingleOperationPerElementLayer


class SqrtLayer(ONNXLayer):
    pass


class CeilLayer(SingleOperationPerElementLayer):
    pass


class FloorLayer(SingleOperationPerElementLayer):
    pass


class ClipLayer(ONNXLayer):

    def compute_ops(self):
        # compare vs min and max
        return self.mapper.parser.op_repr['size'] * 2


class ExpLayer(SingleOperationPerElementLayer):
    pass
