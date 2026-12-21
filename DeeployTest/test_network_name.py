# SPDX-FileCopyrightText: 2026 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

import pytest

from deeploy import ConstantBuffer, NetworkContext, VariableBuffer

pytestmark = pytest.mark.deeploy_internal


def test_network_name_prefixes_global_names():
    ctxt = NetworkContext(VariableBuffer, ConstantBuffer, None, None, name = "deeploy_network")
    assert ctxt._mangle("inputs") == "deeploy_network_inputs"


@pytest.mark.parametrize("name", ["Net-1", "1net", "net.v2", ""])
def test_network_name_must_be_c_identifier(name: str):
    with pytest.raises(ValueError):
        NetworkContext(VariableBuffer, ConstantBuffer, None, None, name = name)
