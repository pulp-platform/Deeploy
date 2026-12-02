# SPDX-FileCopyrightText: 2024 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

from Deeploy.AbstractDataTypes import pointer_class
from Deeploy.CommonExtensions.DataTypes import int8_t, int32_t, uint8_t
from Deeploy.DeeployTypes import NodeBinding
from Deeploy.Targets.Generic.TypeCheckers import ConvChecker
from Deeploy.Targets.Neureka.Templates.ConvTemplate import neureka_dense_conv2d_template, neureka_dw_conv2d_template, \
    neureka_pw_conv2d_template, neureka_rqnt_dense_conv2d_template, neureka_rqnt_dw_conv2d_template, \
    neureka_rqnt_pw_conv2d_template
from Deeploy.Targets.PULPOpen.Bindings import cluster_transformer
from Deeploy.Targets.PULPOpen.TypeCheckers import PULPConvChecker

neureka_rqs_pw_conv2d_bindings = [
    NodeBinding(
        PULPConvChecker(
            [pointer_class(data_in_type),
             pointer_class(weight_type),
             pointer_class(int32_t),
             pointer_class(int32_t)], [pointer_class(data_out_type)]), neureka_rqnt_pw_conv2d_template,
        cluster_transformer)
    for data_in_type in [uint8_t, int8_t]
    for data_out_type in [uint8_t, int8_t]
    for weight_type in [uint8_t, int8_t]
]
neureka_pw_conv2d_bindings = [
    NodeBinding(
        ConvChecker([pointer_class(data_in_type),
                     pointer_class(weight_type),
                     pointer_class(int32_t)], [pointer_class(int32_t)]), neureka_pw_conv2d_template,
        cluster_transformer) for data_in_type in [uint8_t, int8_t] for weight_type in [uint8_t, int8_t]
]

neureka_rqs_dw_conv2d_bindings = [
    NodeBinding(
        PULPConvChecker(
            [pointer_class(data_in_type),
             pointer_class(weight_type),
             pointer_class(int32_t),
             pointer_class(int32_t)], [pointer_class(data_out_type)]), neureka_rqnt_dw_conv2d_template,
        cluster_transformer)
    for data_in_type in [uint8_t, int8_t]
    for data_out_type in [uint8_t, int8_t]
    for weight_type in [uint8_t, int8_t]
]
neureka_dw_conv2d_bindings = [
    NodeBinding(
        ConvChecker([pointer_class(data_in_type),
                     pointer_class(weight_type),
                     pointer_class(int32_t)], [pointer_class(int32_t)]), neureka_dw_conv2d_template,
        cluster_transformer) for data_in_type in [uint8_t, int8_t] for weight_type in [uint8_t, int8_t]
]

neureka_rqs_dense_conv2d_bindings = [
    NodeBinding(
        PULPConvChecker(
            [pointer_class(data_in_type),
             pointer_class(weight_type),
             pointer_class(int32_t),
             pointer_class(int32_t)], [pointer_class(data_out_type)]), neureka_rqnt_dense_conv2d_template,
        cluster_transformer)
    for data_in_type in [uint8_t, int8_t]
    for data_out_type in [uint8_t, int8_t]
    for weight_type in [uint8_t, int8_t]
]
neureka_dense_conv2d_bindings = [
    NodeBinding(
        ConvChecker([pointer_class(data_in_type),
                     pointer_class(weight_type),
                     pointer_class(int32_t)], [pointer_class(int32_t)]), neureka_dense_conv2d_template,
        cluster_transformer) for data_in_type in [uint8_t, int8_t] for weight_type in [uint8_t, int8_t]
]
