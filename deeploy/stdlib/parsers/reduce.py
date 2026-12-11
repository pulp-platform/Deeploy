# SPDX-FileCopyrightText: 2024 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import onnx_graphsurgeon as gs

from deeploy import NetworkContext, NodeParser


class ReduceParser(NodeParser):

    def parse_node(self, node: gs.Node) -> bool:

        if not all(['axes' in node.attrs, 'keepdims' in node.attrs, len(node.inputs) == 1, len(node.outputs) == 1]):
            return False

        if isinstance(node.attrs['axes'], int):
            self.op_repr['axes'] = [node.attrs['axes']]
        else:
            self.op_repr['axes'] = node.attrs['axes']
        self.op_repr['keepdims'] = int(self._unpack_const(node.attrs['keepdims']))

        return True

    def parse_node_ctxt(self,
                        ctxt: NetworkContext,
                        node: gs.Node,
                        channels_first: bool = True) -> tuple[NetworkContext, bool]:

        data_in = ctxt.lookup(node.inputs[0].name)
        data_out = ctxt.lookup(node.outputs[0].name)
        self.op_repr['data_in'] = data_in.name
        self.op_repr['data_out'] = data_out.name
        self.op_repr['data_in_shape'] = data_in.shape
        self.op_repr['data_out_shape'] = data_out.shape
        self.op_repr['size'] = np.prod(data_in.shape)
        self.op_repr['axisLength'] = data_in.shape[self.op_repr['axes'][0]]

        return ctxt, True


class ReduceMeanParser(ReduceParser):

    def parse_node(self, node: gs.Node) -> bool:
        # Integer node, requiring 1 input (ONNX opset version < 18)
        if "axes" in node.attrs:
            return super().parse_node(node)

        # Float node (ONNX opset version >= 18), requiring 1 or 2
        # inputs. The "axes" input is optional: without it, the
        # reduction happens over all dimensions.
        #
        # WARNING: noop_with_empty_axes attribute not handled
        if not all(['keepdims' in node.attrs, 1 <= len(node.inputs) <= 2, len(node.outputs) == 1]):
            return False

        self.op_repr['keepdims'] = int(self._unpack_const(node.attrs['keepdims']))
        return True

    def parse_node_ctxt(self,
                        ctxt: NetworkContext,
                        node: gs.Node,
                        channels_first: bool = True) -> tuple[NetworkContext, bool]:

        # Integer node (ONNX opset version < 18)
        if "axes" in node.attrs:
            return super().parse_node_ctxt(ctxt, node, channels_first)

        # Float node (ONNX opset version >= 18)
        data_in = ctxt.lookup(node.inputs[0].name)
        data_out = ctxt.lookup(node.outputs[0].name)

        # Extract axes as numpy sorted array. If not provided,
        # according to the ONNX specification, reduction happens over
        # all dimensions.
        if len(node.inputs) == 2:
            axes = ctxt.lookup(node.inputs[1].name)

            # Mark the axes variable to be excluded from the context,
            # since only used in the template, as part of the operator
            # representation
            axes._live = False
            axes._deploy = False

            # Sort axes
            axes = axes.values
            axes.sort()
        else:
            axes = np.array(list(range(len(data_in.shape))))

        # Remove axes reduced over singleton dimensions
        # Keep first axis if only singleton dimensions are reduced
        non_singleton_axes = []
        for axis in axes:
            if data_in.shape[axis] != 1:
                non_singleton_axes.append(axis)
        if len(non_singleton_axes) == 0:
            non_singleton_axes.append(axes[0])
        axes = np.array(non_singleton_axes)

        # Update operator representation
        self.op_repr['data_in'] = data_in.name
        self.op_repr['data_out'] = data_out.name

        self.op_repr['data_in_shape'] = data_in.shape
        self.op_repr['data_out_shape'] = data_out.shape

        self.op_repr['size'] = np.prod(data_in.shape)

        self.op_repr['axes'] = axes
        self.op_repr['axisLength'] = data_in.shape[axes[0]]

        return ctxt, True


class ReduceSumParser(ReduceParser):
    pass


class ReduceLogSumExpParser(NodeParser):

    @staticmethod
    def _normalize_axes(axes, rank: int):
        """Convert negative axes to their non-negative ONNX representation."""
        normalized_axes = []
        for axis in np.asarray(axes, dtype = np.int64).reshape(-1):
            normalized_axis = int(axis)
            if normalized_axis < 0:
                normalized_axis += rank
            if normalized_axis < 0 or normalized_axis >= rank or normalized_axis in normalized_axes:
                return None
            normalized_axes.append(normalized_axis)

        return sorted(normalized_axes)

    @staticmethod
    def _reduction_shape_and_sizes(input_shape, axes, keepdims):
        """Return the output shape and flattened regions around consecutive reduction axes."""
        first_axis = axes[0]
        last_axis = axes[-1]

        # The kernel flattens the dimensions before, within, and after the reduced block into
        # outerSize, axisLength, and innerSize respectively. Non-consecutive axes cannot be
        # represented by this layout without first transposing the input.
        if axes != list(range(first_axis, last_axis + 1)):
            return None

        outer_size = int(np.prod(input_shape[:first_axis])) if first_axis > 0 else 1
        axis_length = int(np.prod(input_shape[first_axis:last_axis + 1]))
        inner_size = int(np.prod(input_shape[last_axis + 1:])) if last_axis + 1 < len(input_shape) else 1

        if keepdims:
            output_shape = list(input_shape)
            for axis in axes:
                output_shape[axis] = 1
        else:
            output_shape = [dim for idx, dim in enumerate(input_shape) if idx not in axes]
            if len(output_shape) == 0:
                output_shape = [1]

        return output_shape, outer_size, axis_length, inner_size

    def parse_node(self, node: gs.Node) -> bool:
        if len(node.outputs) != 1:
            return False

        if len(node.inputs) == 1:
            axes = node.attrs.get('axes', [])
        elif len(node.inputs) == 2:
            if not isinstance(node.inputs[1], gs.Constant):
                return False
            axes = node.inputs[1].values
        else:
            return False

        if len(node.inputs[0].shape) == 0:
            return False

        rank = len(node.inputs[0].shape)
        axes = np.asarray(axes, dtype = np.int64).reshape(-1)
        if len(axes) == 0:
            if int(node.attrs.get('noop_with_empty_axes', 0)):
                return False
            axes = np.arange(rank, dtype = np.int64)

        normalized_axes = self._normalize_axes(axes, rank)
        keepdims = int(node.attrs.get('keepdims', 1))
        reduction = None if normalized_axes is None else self._reduction_shape_and_sizes(
            node.inputs[0].shape, normalized_axes, keepdims)
        if reduction is None:
            return False

        self.op_repr['keepdims'] = keepdims
        self.op_repr['axes'] = np.asarray(normalized_axes, dtype = np.int64)
        node.outputs[0].shape = reduction[0]
        return True

    def parse_node_ctxt(self,
                        ctxt: NetworkContext,
                        node: gs.Node,
                        channels_first: bool = True) -> tuple[NetworkContext, bool]:

        data_in = ctxt.lookup(node.inputs[0].name)
        data_out = ctxt.lookup(node.outputs[0].name)

        if len(node.inputs) == 2:
            axes_buffer = ctxt.lookup(node.inputs[1].name)
            axes_buffer._live = False
            axes_buffer._deploy = False

        axes = list(self.op_repr['axes'])
        reduction = self._reduction_shape_and_sizes(data_in.shape, axes, self.op_repr['keepdims'])
        if reduction is None:
            return ctxt, False
        output_shape, outer_size, axis_length, inner_size = reduction

        data_out.shape = output_shape
        node.outputs[0].shape = output_shape

        self.op_repr['data_in'] = data_in.name
        self.op_repr['data_out'] = data_out.name
        self.op_repr['data_in_shape'] = data_in.shape
        self.op_repr['data_out_shape'] = output_shape
        self.op_repr['size'] = int(np.prod(data_in.shape))
        self.op_repr['axisLength'] = axis_length
        self.op_repr['outerSize'] = outer_size
        self.op_repr['innerSize'] = inner_size

        return ctxt, True
