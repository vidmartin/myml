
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

TResult = TypeVar("TResult")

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
    def _get_initial_state(
        self, input: nodes.TensorNode, params: Dict[str, np.ndarray], mode: EvaluationMode
    ) -> tuple[tuple[nodes.TensorNode, nodes.TensorNode], dict[str, nodes.TensorNode]]:
        input_shape = input.get_shape()
        state_shape = input_shape[:-2] + (self._state_dim,)
        return (nodes.ConstantNode(np.zeros(state_shape)), nodes.ConstantNode(np.zeros(state_shape))), {}
    @override
    def _construct(self, input: nodes.TensorNode, params: Dict[str, np.ndarray], mode: EvaluationMode, metadata: dict[str, Any]) -> ComputationalGraph:
        input_shape = input.get_shape()
        sequence_length = input_shape[-2] # input shape: (..., sequence length, sequence item vector)

        (initial_state_h, initial_state_c), initial_state_param_dict = self._get_initial_state(input, params, mode)
        states_h: list[nodes.TensorNode] = [initial_state_h]
        states_c: list[nodes.TensorNode] = [initial_state_c]

        param_nodes = {
            param_name: nodes.ConstantNode(params[param_name])
            for param_name in self.get_params().keys()
        }

        for i in range(sequence_length):
            item_input = nodes.SliceNode(input, len(input_shape) - 2, i)

            i_t = nodes.ElementwiseNode(
                elementwise.ElementwiseSigmoid(), [
                    nodes.ElementwiseNode(
                        elementwise.ElementwiseAdd(4), [
                            nodes.TensorDotNode(item_input, param_nodes[WII_PARAM_NAME], 1),
                            nodes.ExtendNode(param_nodes[BII_PARAM_NAME], input_shape[:-2]),
                            nodes.TensorDotNode(states_h[-1], param_nodes[WHI_PARAM_NAME], 1),
                            nodes.ExtendNode(param_nodes[BHI_PARAM_NAME], input_shape[:-2]),
                        ]
                    )
                ]
            )
            f_t = nodes.ElementwiseNode(
                elementwise.ElementwiseSigmoid(), [
                    nodes.ElementwiseNode(
                        elementwise.ElementwiseAdd(4), [
                            nodes.TensorDotNode(item_input, param_nodes[WIF_PARAM_NAME], 1),
                            nodes.ExtendNode(param_nodes[BIF_PARAM_NAME], input_shape[:-2]),
                            nodes.TensorDotNode(states_h[-1], param_nodes[WHF_PARAM_NAME], 1),
                            nodes.ExtendNode(param_nodes[BHF_PARAM_NAME], input_shape[:-2]),
                        ]
                    )
                ]
            )
            o_t = nodes.ElementwiseNode(
                elementwise.ElementwiseSigmoid(), [
                    nodes.ElementwiseNode(
                        elementwise.ElementwiseAdd(4), [
                            nodes.TensorDotNode(item_input, param_nodes[WIO_PARAM_NAME], 1),
                            nodes.ExtendNode(param_nodes[BIO_PARAM_NAME], input_shape[:-2]),
                            nodes.TensorDotNode(states_h[-1], param_nodes[WHO_PARAM_NAME], 1),
                            nodes.ExtendNode(param_nodes[BHO_PARAM_NAME], input_shape[:-2]),
                        ]
                    )
                ]
            )

            g_t = nodes.ElementwiseNode(
                elementwise.ElementwiseTanH(), [
                    nodes.ElementwiseNode(
                        elementwise.ElementwiseAdd(4), [
                            nodes.TensorDotNode(item_input, param_nodes[WIG_PARAM_NAME], 1),
                            nodes.ExtendNode(param_nodes[BIG_PARAM_NAME], input_shape[:-2]),
                            nodes.TensorDotNode(states_h[-1], param_nodes[WHG_PARAM_NAME], 1),
                            nodes.ExtendNode(param_nodes[BHG_PARAM_NAME], input_shape[:-2]),
                        ]
                    )
                ]
            )

            c_t = nodes.ElementwiseNode(
                elementwise.ElementwiseAdd(2), [
                    nodes.ElementwiseNode(elementwise.ElementwiseMul(2), [f_t, states_c[-1]]),
                    nodes.ElementwiseNode(elementwise.ElementwiseMul(2), [i_t, g_t])
                ]
            )
            h_t = nodes.ElementwiseNode(
                elementwise.ElementwiseMul(2), [
                    o_t, nodes.ElementwiseNode(elementwise.ElementwiseTanH(), [c_t])
                ]
            )

            states_c.append(c_t)
            states_h.append(h_t)

        get_states_h_stacked = lambda: nodes.StackNode(states_h[1:], len(input_shape) - 2)
        get_states_c_stacked = lambda: nodes.StackNode(states_c[1:], len(input_shape) - 2)

        if self._output_mode == LSTMOutputMode.ONLY_H:
            return ComputationalGraph(
                output_node=get_states_h_stacked(),
                param_nodes=param_nodes | initial_state_param_dict
            )
        elif self._output_mode == LSTMOutputMode.ONLY_C:
            return ComputationalGraph(
                output_node=get_states_c_stacked(),
                param_nodes=param_nodes | initial_state_param_dict
            )
        elif self._output_mode == LSTMOutputMode.STACK_HC:
            return ComputationalGraph(
                output_node=nodes.StackNode([
                    get_states_h_stacked(),
                    get_states_c_stacked(),
                ], 0),
                param_nodes=param_nodes | initial_state_param_dict
            )
        else:
            raise NotImplementedError(f"unknown output mode {self._output_mode}")

    @override
    def accept(self, visitor: NeuralNetworkVisitor[TResult]) -> TResult:
        raise NotImplementedError() # TODO
