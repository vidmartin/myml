
from typing import *
import numpy as np
from neural_network.self_attention_head import SelfAttentionHead
from neural_network_visitor.neural_network_visitor import NeuralNetworkVisitor
from neural_network import NeuralNetwork, ComputationalGraph, EvaluationMode, ParameterSpecification
import nodes
import elementwise
import permutation

WO = "WO"

TResult = TypeVar("TResult")

class MultiheadAttention(NeuralNetwork[nodes.TensorNode]):
    def __init__(
        self,
        n_heads: int,
        d_input_token_embedding: int,
        d_key: int,
        d_value: int,
        d_output_token_embedding: int,
    ):
        self._heads = [
            (f"head{i}.", SelfAttentionHead(d_input_token_embedding, d_key, d_value))
            for i in range(n_heads)
        ]
        self._d_input_token_embedding = d_input_token_embedding
        self._d_key = d_key
        self._d_value = d_value
        self._d_output_token_embedding = d_output_token_embedding
    @override
    def get_params(self) -> Dict[str, ParameterSpecification]:
        return {
            f"{param_prefix}{name}": param
            for param_prefix, head in self._heads
            for name, param in head.get_params().items()
        } | {
            WO: ParameterSpecification((len(self._heads), self._d_value, self._d_output_token_embedding))
        }
    @override
    def _construct(
        self,
        input: nodes.TensorNode,
        params: Dict[str, np.ndarray],
        mode: EvaluationMode,
        metadata: dict[str, Any] = {},
    ):
        wo_param_node = nodes.ConstantNode(params[WO])

        head_graphs = [
            head.construct(
                input, {
                    name[len(param_prefix):]: param
                    for name, param in params.items()
                    if name.startswith(param_prefix)
                }, mode, metadata
            )
            for param_prefix, head in self._heads
        ]

        output_stack_node = nodes.StackNode([
            graph.output_node for graph in head_graphs
        ], -2)
        output_node = nodes.TensorDotNode(output_stack_node, wo_param_node, 2)

        return ComputationalGraph(
            output_node, {
                f"{param_prefix}{name}": param_node
                for (param_prefix, _head), graph in zip(self._heads, head_graphs)
                for name, param_node in graph.param_nodes.items()
            } | { WO: wo_param_node }
        )
    @override
    def accept(self, visitor: NeuralNetworkVisitor[TResult]) -> TResult:
        return visitor.visit_multihead_attention(self)
