
from typing import *
import enum
import numpy as np
from neural_network.neural_network import NeuralNetwork, ComputationalGraph, EvaluationMode, ParameterSpecification
from neural_network_visitor.neural_network_visitor import NeuralNetworkVisitor
import nodes
import elementwise

# implemented according to https://docs.pytorch.org/docs/stable/generated/torch.nn.LSTM.html

WII_PARAM_NAME = "Wii"
WIF_PARAM_NAME = "Wif"
WIG_PARAM_NAME = "Wig"
WIO_PARAM_NAME = "Wio"
WHI_PARAM_NAME = "Whi"
WHF_PARAM_NAME = "Whf"
WHG_PARAM_NAME = "Whg"
WHO_PARAM_NAME = "Who"

BII_PARAM_NAME = "bii"
BIF_PARAM_NAME = "bif"
BIG_PARAM_NAME = "big"
BIO_PARAM_NAME = "bio"
BHI_PARAM_NAME = "bhi"
BHF_PARAM_NAME = "bhf"
BHG_PARAM_NAME = "bhg"
BHO_PARAM_NAME = "bho"

class LSTMOutputMode(enum.Enum):
    ONLY_H = 0
    ONLY_C = 1
    STACK_HC = 2

class LSTMModule(NeuralNetwork[nodes.TensorNode]):
    def __init__(self, input_dim: int, state_dim: int, output_mode: LSTMOutputMode):
        self._input_dim = input_dim
        self._state_dim = state_dim
        self._output_mode = output_mode
    @override
    def get_params(self):
        return {
            WII_PARAM_NAME: ParameterSpecification((self._input_dim, self._state_dim)),
            WIF_PARAM_NAME: ParameterSpecification((self._input_dim, self._state_dim)),
            WIG_PARAM_NAME: ParameterSpecification((self._input_dim, self._state_dim)),
            WIO_PARAM_NAME: ParameterSpecification((self._input_dim, self._state_dim)),
            WHI_PARAM_NAME: ParameterSpecification((self._state_dim, self._state_dim)),
            WHF_PARAM_NAME: ParameterSpecification((self._state_dim, self._state_dim)),
            WHG_PARAM_NAME: ParameterSpecification((self._state_dim, self._state_dim)),
            WHO_PARAM_NAME: ParameterSpecification((self._state_dim, self._state_dim)),
            BII_PARAM_NAME: ParameterSpecification((self._state_dim,)),
            BIF_PARAM_NAME: ParameterSpecification((self._state_dim,)),
            BIG_PARAM_NAME: ParameterSpecification((self._state_dim,)),
            BIO_PARAM_NAME: ParameterSpecification((self._state_dim,)),
            BHI_PARAM_NAME: ParameterSpecification((self._state_dim,)),
            BHF_PARAM_NAME: ParameterSpecification((self._state_dim,)),
            BHG_PARAM_NAME: ParameterSpecification((self._state_dim,)),
            BHO_PARAM_NAME: ParameterSpecification((self._state_dim,)),
        }
    def _get_initial_state(self, input: nodes.TensorNode, params: Dict[str, np.ndarray], mode: EvaluationMode) -> tuple[nodes.TensorNode, dict[str, nodes.TensorNode]]:
        input_shape = input.get_shape()
        state_shape = input_shape[:-2] + (self._state_dim,)
        return nodes.ConstantNode(np.zeros(state_shape)), {}
    @override
    def _construct(self, input: nodes.TensorNode, params: Dict[str, np.ndarray], mode: EvaluationMode, metadata: dict[str, Any]) -> ComputationalGraph:
        input_shape = input.get_shape()
        sequence_length = input_shape[-2] # input shape: (..., sequence length, sequence item vector)

        initial_state, initial_state_param_dict = self._get_initial_state(input, params, mode)
        states: list[nodes.TensorNode] = [initial_state]

        param_nodes = {
            param_name: nodes.ConstantNode(params[param_name])
            for param_name in self.get_params().keys()
        }

        for i in range(sequence_length):
            item_input = nodes.SliceNode(input, len(input_shape) - 2, i)