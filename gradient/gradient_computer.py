
from typing import *
from abc import ABC, abstractmethod
import numpy as np
import nodes

class GradientComputer(ABC):
    @abstractmethod
    def get_leaf_gradients(self, node: nodes.TensorNode, output_gradient: np.ndarray) -> dict[nodes.ConstantNode, np.ndarray]:
        raise NotImplementedError()
