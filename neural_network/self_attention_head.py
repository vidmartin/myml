
from typing import *
import numpy as np
from neural_network_visitor.neural_network_visitor import NeuralNetworkVisitor
from neural_network import NeuralNetwork, ComputationalGraph, EvaluationMode, ParameterSpecification
import nodes
import elementwise
import permutation

WQ = "WQ"
WK = "WK"
WV = "WV"

TResult = TypeVar("TResult")

class SelfAttentionHead(NeuralNetwork[nodes.TensorNode]):
    def __init__(self, d_token_embedding: int, d_key: int, d_value: int):
        self._d_token_embedding = d_token_embedding
        self._d_key = d_key
        self._d_value = d_value
    @override
    def get_params(self) -> Dict[str, ParameterSpecification]:
        return {
            WQ: ParameterSpecification((self._d_token_embedding, self._d_key)),
            WK: ParameterSpecification((self._d_token_embedding, self._d_key)),
            WV: ParameterSpecification((self._d_token_embedding, self._d_value)),
        }
    @override
    def _construct(
        self,
        input: nodes.TensorNode,
        params: Dict[str, np.ndarray],
        mode: EvaluationMode,
        metadata: dict[str, Any] = {},
    ) -> ComputationalGraph:
        batch_dims = len(input.get_shape()) - 2

        WQ_node = nodes.ConstantNode(params[WQ])
        WK_node = nodes.ConstantNode(params[WK])
        WV_node = nodes.ConstantNode(params[WV])

        Q_node = nodes.TensorDotNode(input, WQ_node, 1)
        K_node = nodes.TensorDotNode(input, WK_node, 1)
        V_node = nodes.TensorDotNode(input, WV_node, 1)

        KT_node = nodes.TransposeNode(
            K_node, permutation.Permutation.swap((-1, -2), len(K_node.get_shape()))
        )
        # QKT[i_1, ..., i_N, :, :] = Q[i_1, ..., i_N, :, :] @ K[i_1, ..., i_N, :, :].T
        QKT_node = nodes.TensorDotNode(Q_node, KT_node, 1, batch_dims)
        QKT_scaled_node = nodes.ElementwiseNode(
            elementwise.ElementwiseMul(2), [
                QKT_node,
                nodes.ConstantNode(
                    np.full(QKT_node.get_shape(), Q_node.get_shape()[-1] ** (-0.5))
                    # TODO: find a way to do this without materializing a big array of redundant values
                )
            ]
        )
        softmax_node = nodes.SoftmaxNode(QKT_scaled_node)
        weighted_sum_node = nodes.TensorDotNode(softmax_node, V_node, 1, batch_dims)
        return ComputationalGraph(
            output_node=weighted_sum_node,
            param_nodes={
                WQ: WQ_node,
                WK: WK_node,
                WV: WV_node,
            }
        )
    @override
    def accept(self, visitor: NeuralNetworkVisitor[TResult]) -> TResult:
        return visitor.visit_self_attention_head(self)
