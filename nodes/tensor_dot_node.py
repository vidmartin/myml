
from __future__ import annotations
from typing import *
import numpy as np
import itertools
from node_visitor.node_visitor import NodeVisitor
from nodes.tensor_node import TensorNode
from nodes.lazy_dependent_node import LazyDependentNode

TResult = TypeVar("TResult")

class TensorDotNode(LazyDependentNode):
    def __init__(
        self,
        lhs: TensorNode,
        rhs: TensorNode,
        n_axes_to_contract: int,
        n_batch_axes: int = 0,
    ):
        super().__init__([lhs, rhs])

        lhs_sh = lhs.get_shape()
        rhs_sh = rhs.get_shape()
        assert len(lhs_sh) >= n_axes_to_contract + n_batch_axes
        assert len(rhs_sh) >= n_axes_to_contract + n_batch_axes
        assert lhs_sh[:n_batch_axes] == rhs_sh[:n_batch_axes], \
            f"the batch axes of inputs to TensorDotNode aren't compatible; lhs shape is {lhs_sh}, rhs shape is {rhs_sh}"
        assert lhs_sh[(-n_axes_to_contract):] == rhs_sh[n_batch_axes:(n_batch_axes + n_axes_to_contract)], \
            f"the contracted axes of inputs to TensorDotNode aren't compatible; lhs shape is {lhs_sh}, rhs shape is {rhs_sh}"

        self._lhs = lhs
        self._rhs = rhs
        self._n_axes_to_contract = n_axes_to_contract
        self._n_batch_axes = n_batch_axes
        self._shape = lhs_sh[:-n_axes_to_contract] + rhs_sh[(n_batch_axes + n_axes_to_contract):]

        # generate arrays used to construct einsum args:
        counter = itertools.count()
        self._batch_axes_identifiers = list(itertools.islice(counter, self._n_batch_axes))
        self._lhs_index_axes_identifiers = list(itertools.islice(counter, len(lhs_sh) - self._n_batch_axes - self._n_axes_to_contract))
        self._rhs_index_axes_identifiers = list(itertools.islice(counter, len(rhs_sh) - self._n_batch_axes - self._n_axes_to_contract))
        self._contracted_axes_identifiers = list(itertools.islice(counter, self._n_axes_to_contract))
    
    @override
    def get_shape(self):
        return self._shape
    @override
    def _get_value(self) -> np.ndarray:
        lhs_v = self._lhs.get_value()
        rhs_v = self._rhs.get_value()

        return np.einsum(
            lhs_v, self._batch_axes_identifiers + self._lhs_index_axes_identifiers + self._contracted_axes_identifiers,
            rhs_v, self._batch_axes_identifiers + self._contracted_axes_identifiers + self._rhs_index_axes_identifiers,
            self._batch_axes_identifiers + self._lhs_index_axes_identifiers + self._rhs_index_axes_identifiers
        )
    
    @override
    def _get_input_gradients(self, output_gradient):
        lhs_v = self._lhs.get_value()
        rhs_v = self._rhs.get_value()
        
        return [
            np.einsum(
                output_gradient, self._batch_axes_identifiers + self._lhs_index_axes_identifiers + self._rhs_index_axes_identifiers,
                rhs_v, self._batch_axes_identifiers + self._contracted_axes_identifiers + self._rhs_index_axes_identifiers,
                self._batch_axes_identifiers + self._lhs_index_axes_identifiers + self._contracted_axes_identifiers
            ),
            np.einsum(
                output_gradient, self._batch_axes_identifiers + self._lhs_index_axes_identifiers + self._rhs_index_axes_identifiers,
                lhs_v, self._batch_axes_identifiers + self._lhs_index_axes_identifiers + self._contracted_axes_identifiers,
                self._batch_axes_identifiers + self._contracted_axes_identifiers + self._rhs_index_axes_identifiers
            )
        ]
    
    @override
    def __repr__(self):
        return f"TensorDotNode({self._lhs}, {self._rhs}, {self._n_axes_to_contract})"
    
    @override
    def accept(self, visitor: NodeVisitor[TResult]) -> TResult:
        return visitor.visit_tensor_dot_node(self)
