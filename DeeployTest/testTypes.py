# SPDX-FileCopyrightText: 2023 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

import pickle

import pytest

from Deeploy.AbstractDataTypes import pointer_class, struct_class
from Deeploy.CommonExtensions.DataTypes import bfloat16_t, float32_t, int8_t, int16_t, int32_t, integer_data_types
from Deeploy.DeeployTypes import ConstantBuffer, NetworkContext, StructBuffer, TransientBuffer, VariableBuffer


def test_immediate_serialization():
    for _type in integer_data_types:
        val = _type(17)
        assert pickle.loads(pickle.dumps(val)) == val, f"Serialized value {val} should be equal!"
        assert pickle.loads(pickle.dumps(_type))(17) == _type(17), f"Serialized type {_type} should be equal to type!"
    return True


def test_struct_serialization():
    struct_type = {"f1": int32_t, "f2": int8_t}
    s = struct_class("s", struct_type)
    val = {"f1": 7, "f2": 8}

    assert pickle.loads(pickle.dumps(s))(val) == s(val), f"Serialized type {s} should be equal to type!"
    assert pickle.loads(pickle.dumps(s(val))) == s(val), f"Serialized type {s} should be equal to type!"
    globals()[s] = None
    return True


def test_immediate_type_equivalence():
    for _type in integer_data_types:
        val = _type(17)
        assert _type(17) == val, f"Type {_type} should be equal if content is the same!"
    return True


def test_struct_type_equivalence():
    struct_type = {"f1": int32_t, "f2": int8_t}
    s = struct_class("s4", struct_type)
    val = {"f1": 7, "f2": 8}
    assert s(val) == s(val), f"Type {s} should be equal if content is same!"

    return True


def test_immediate_promotion():
    with pytest.raises(Exception):
        _ = int8_t(2**7)
        _ = int16_t(2**15)
        _ = int32_t(2**31)
    a = int8_t(2**7 - 1)
    b = int16_t(2**15 - 1)
    c = int32_t(2**31 - 1)

    with pytest.raises(Exception):
        _ = int8_t(b)
        _ = int8_t(c)
        _ = int16_t(c)

    _ = int8_t(a)
    _ = int16_t(a)
    _ = int32_t(a)

    _ = int16_t(b)
    _ = int32_t(b)

    _ = int32_t(c)

    return True


def test_immediate_promotion_float():
    with pytest.raises(Exception):
        _ = bfloat16_t(0.1)
        _ = bfloat16_t(7777777.0)
        _ = bfloat16_t(0.2)
        _ = float32_t(77777777.0)
        _ = float32_t(0.0000800006853044033050537109375)
        c = bfloat16_t(7777777)
    a = bfloat16_t(12.375)
    b = bfloat16_t(0.5)
    c = float32_t(7777777.0)
    d = float32_t(77777776.0)

    e = float32_t(0.0000900006853044033050537109375)

    _ = bfloat16_t(0.000079631805419921875)

    with pytest.raises(Exception):
        _ = bfloat16_t(c)
        _ = bfloat16_t(d)
        _ = bfloat16_t(e)
        _ = bfloat16_t(0.000079631805419921885)

    return True


def generate_test_struct() -> struct_class:
    test_struct_type = {"f1": int32_t, "f2": int8_t}
    s1 = struct_class("s2", test_struct_type)
    struct_type = {"f1": int32_t, "struct": s1}
    s = struct_class("s3", struct_type)
    return s, s1


def test_struct_promotion():

    s, s1 = generate_test_struct()

    _ = s({"f1": 15, "struct": s1({"f1": 8, "f2": 8})})

    globals()["s"] = None
    globals()["s1"] = None


def test_struct_key_checking():

    s, _ = generate_test_struct()
    with pytest.raises(Exception):
        _ = s({"struct": {"f1": 2540, "f2": 17}})
    with pytest.raises(Exception):
        _ = s({"f1": 2**14, "struct": {"f2": 17}})
    with pytest.raises(Exception):
        _ = s({"f1": 2**14, "struct": {"f1": 2540, "f3": 18}})
    with pytest.raises(Exception):
        _ = s({"f1": 2**14, "strct": {"f1": 2540, "f3": 18}})

    _ = s({"struct": {"f1": 2540, "f2": 17}, "f1": 2**14})
    _ = s({"struct": {"f2": 17, "f1": 2540}, "f1": 2**14})

    return True


def test_struct_recursive_equivalence():

    s, _ = generate_test_struct()

    with pytest.raises(Exception):
        _ = s({"f1": 2**14, "struct": {"f1": 2540, "f2": 2**8}})

    _ = s({"f1": 2**14, "struct": {"f1": 2540, "f2": 18}})
    return True


def generate_test_ctxt() -> NetworkContext:
    test_ctxt = NetworkContext(VariableBuffer, ConstantBuffer, StructBuffer, TransientBuffer)

    var = ConstantBuffer("testConstant", shape = [
        16,
    ], values = [14] * 16)
    test_ctxt.add(var, 'global')

    return test_ctxt


def test_pointer_promotion():

    test_ctxt = generate_test_ctxt()
    i8p = pointer_class(int8_t)
    i16p = pointer_class(int16_t)
    sp = pointer_class(generate_test_struct()[0])
    test_ctxt.annotate_type(name = "testConstant", _type = i8p)

    with pytest.raises(Exception):
        _ = i16p("testConstant", test_ctxt)
    with pytest.raises(Exception):
        _ = sp("testConstant", test_ctxt)
    _ = i8p("testConstant", test_ctxt)

    return True


def test_pointer_serialization():

    test_ctxt = generate_test_ctxt()

    i8p = pointer_class(int8_t)
    test_ctxt.annotate_type(name = "testConstant", _type = i8p)

    _ = i8p("testConstant", test_ctxt)
    _ = i8p("testConstant", pickle.loads(pickle.dumps(test_ctxt)))
    _ = pickle.loads(pickle.dumps(i8p))("testConstant", test_ctxt)
    _ = pickle.loads(pickle.dumps(i8p))("testConstant", pickle.loads(pickle.dumps(test_ctxt)))

    return True


def test_pointer_type_equivalence():

    test_ctxt = generate_test_ctxt()

    i8p = pointer_class(int8_t)
    i16p = pointer_class(int16_t)

    var = ConstantBuffer("testConstant2", shape = [
        16,
    ], values = [14] * 16)
    test_ctxt.add(var, 'global')

    test_ctxt.annotate_type(name = "testConstant", _type = i8p)
    test_ctxt.annotate_type(name = "testConstant2", _type = i8p)

    with pytest.raises(Exception):
        _ = i16p("testConstant2", test_ctxt)
        _ = i16p("testConstant", test_ctxt)

    assert i8p("testConstant",
               test_ctxt) != i8p("testConstant2",
                                 test_ctxt), "Pointers testConstant and testConstant2 should not be equal!"
    assert i8p("testConstant", test_ctxt) == i8p("testConstant",
                                                 test_ctxt), "Pointers constructed from same reference should be equal!"

    assert pickle.loads(pickle.dumps(i8p("testConstant", test_ctxt))) == i8p(
        "testConstant", test_ctxt), "Pointers constructed from same reference should be equal!"

    assert pickle.loads(pickle.dumps(i8p("testConstant", pickle.loads(pickle.dumps(test_ctxt))))) == i8p(
        "testConstant", test_ctxt), "Pointers constructed from same reference should be equal!"
    assert pickle.loads(pickle.dumps(i8p("testConstant", test_ctxt))) == i8p(
        "testConstant", test_ctxt), "Pointers constructed from same reference should be equal!"

    return True


def test_dealias_buffer_uses_alias_of():
    """Regression for #201: dealias_buffer walks directed alias_of"""
    ctxt = NetworkContext(VariableBuffer, ConstantBuffer, StructBuffer, TransientBuffer)

    buffer_in = VariableBuffer("reshape_in", shape = [4, 4])
    buffer_out = VariableBuffer("reshape_out", shape = [16])
    ctxt.add(buffer_in, "local")
    ctxt.add(buffer_out, "local")

    buffer_in.aliases.add(buffer_out.name)
    buffer_out.aliases.add(buffer_in.name)
    buffer_out.alias_of.add(buffer_in.name)

    assert not hasattr(buffer_out, "_alias"), "legacy _alias must not be required for dealiasing"
    assert ctxt.dealias_buffer(buffer_out.name) == buffer_in.name
    assert ctxt.dealias_buffer(buffer_in.name) == buffer_in.name

    buffer_out2 = VariableBuffer("reshape_out2", shape = [2, 8])
    ctxt.add(buffer_out2, "local")
    buffer_out.aliases.add(buffer_out2.name)
    buffer_out2.aliases.add(buffer_out.name)
    buffer_out2.alias_of.add(buffer_out.name)

    assert ctxt.dealias_buffer(buffer_out2.name) == buffer_in.name

    # Multi-parent: both parents share one storage root. Lex order of parents
    # must not change the resolved root (zzz sorts before mid).
    mid = VariableBuffer("mid", shape = [16])
    zzz = VariableBuffer("zzz", shape = [16])
    multi = VariableBuffer("multi", shape = [16])
    ctxt.add(mid, "local")
    ctxt.add(zzz, "local")
    ctxt.add(multi, "local")
    mid.alias_of.add(buffer_in.name)
    zzz.alias_of.add(buffer_in.name)
    multi.alias_of.update({zzz.name, mid.name})
    assert ctxt.dealias_buffer(multi.name) == buffer_in.name

    # Conflicting roots must be rejected.
    other_root = VariableBuffer("other_root", shape = [16])
    conflict = VariableBuffer("conflict", shape = [16])
    ctxt.add(other_root, "local")
    ctxt.add(conflict, "local")
    conflict.alias_of.update({buffer_in.name, other_root.name})
    with pytest.raises(AssertionError):
        ctxt.dealias_buffer(conflict.name)

    return True


if __name__ == "__main__":
    test_immediate_serialization()
    test_immediate_promotion()
    test_immediate_type_equivalence()
    test_immediate_promotion_float()

    test_struct_serialization()
    test_struct_promotion()
    test_struct_type_equivalence()
    test_struct_key_checking()
    test_struct_recursive_equivalence()

    test_pointer_serialization()
    test_pointer_promotion()
    test_pointer_type_equivalence()
    test_dealias_buffer_uses_alias_of()
