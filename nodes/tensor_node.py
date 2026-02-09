
from __future__ import annotations
from typing import *
from abc import ABC, abstractmethod
import functools
import numpy as np
from node_visitor.node_visitor import NodeVisitor

if TYPE_CHECKING:
    from nodes.constant_node import ConstantNode

TResult = TypeVar("TResult")

class TensorNode(ABC):
    @abstractmethod
    def get_value(self) -> np.ndarray:
        raise NotImplementedError()
    
    @abstractmethod
    def get_shape(self) -> tuple[int, ...]:
        raise NotImplementedError()
    
    @abstractmethod
    def get_direct_dependencies(self) -> list[TensorNode]:
        raise NotImplementedError()
    
    @abstractmethod
    def get_leaf_dependencies(self) -> set[ConstantNode]:
        raise NotImplementedError()
    
    @abstractmethod
    def __repr__(self) -> str:
        raise NotImplementedError()
    
    def get_gradients_against(self, leaves: list[ConstantNode], output_gradient: np.ndarray | None = None):
        shape = self.get_shape()
        if output_gradient is None:
            assert functools.reduce(lambda a, b: a * b, shape, 1) == 1, "`output_gradient` is optional only for nodes with scalar outputs"
            output_gradient = np.ones(shape, dtype=np.float32)
        assert output_gradient.shape == shape, "`output_gradient` must have the same shape as the output of the given node"

        ordering: list[TensorNode] = []
        gradients: dict[TensorNode, np.ndarray] = {}

        def build_topo(node: TensorNode):
            if node in gradients:
                return
            if not node.get_leaf_dependencies().intersection(leaves):
                return
            
            gradients[node] = np.zeros(node.get_shape())
            for dep in node.get_direct_dependencies():
                build_topo(dep)
            ordering.append(node)

        build_topo(self)
        gradients[self] = output_gradient

        for node in reversed(ordering):
            input_grads = node._get_input_gradients(gradients[node])
            direct_deps = node.get_direct_dependencies()
            for grad, dep in zip(input_grads, direct_deps):
                if dep in gradients:
                    gradients[dep] += grad

        return [gradients[leaf] for leaf in leaves]

    @abstractmethod
    def _get_input_gradients(self, output_gradient: np.ndarray) -> list[np.ndarray]:
        """
        Returns "local gradients" of inputs given the gradient of the output
        in order corresponding to the return value of `get_direct_dependencies`.
        """
        raise NotImplementedError()
    
    @abstractmethod
    def accept(self, visitor: NodeVisitor[TResult]) -> TResult:
        raise NotImplementedError()
