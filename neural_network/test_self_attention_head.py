
from typing import *
import unittest
import numpy as np
import torch
import nodes
import neural_network
from neural_network.self_attention_head import WK, WQ, WV

class SelfAttentionHeadTestCase(unittest.TestCase):
    def setUp(self):
        self._rng = np.random.default_rng(101202)

    def test_self_attention_head_against_multihead_attention_module(self):
        input = self._rng.random((10, 10, 10), dtype=np.float32)
        output_grad = self._rng.random((10, 10, 10), dtype=np.float32)

        head = neural_network.SelfAttentionHead(10, 10, 10)
        input_node = nodes.ConstantNode(input)
        wk, wq, wv = [ self._rng.random((10, 10), dtype=np.float32) for _ in range(3) ]
        graph = head.construct(input_node, { WQ: wq, WK: wk, WV: wv })
        my_grad_input, my_grad_wq, my_grad_wk, my_grad_wv = graph.output_node.get_gradients_against([
            input_node,
            graph.param_nodes[WQ],
            graph.param_nodes[WK],
            graph.param_nodes[WV]
        ], output_grad)

        head_torch = torch.nn.MultiheadAttention(10, 1, batch_first=True)
        head_torch.get_parameter("in_proj_weight").data[:10,:] = torch.from_numpy(wq).T
        head_torch.get_parameter("in_proj_weight").data[10:20,:] = torch.from_numpy(wk).T
        head_torch.get_parameter("in_proj_weight").data[20:,:] = torch.from_numpy(wv).T
        head_torch.get_parameter("out_proj.weight").data = torch.eye(10, dtype=torch.float32)

        input_torch = torch.tensor(input, requires_grad=True)
        output_torch: tuple[torch.Tensor, None] = head_torch(input_torch, input_torch, input_torch, need_weights=False)
        output_torch[0].backward(torch.tensor(output_grad))

        self.assertTrue(np.allclose(graph.output_node.get_value(), output_torch[0].detach().numpy()))
        self.assertTrue(np.allclose(my_grad_input, input_torch.grad.detach().numpy(), atol=0.001))
        self.assertTrue(np.allclose(my_grad_wq, head_torch.get_parameter("in_proj_weight").grad[:10,:].detach().numpy().T, atol=0.001))
        self.assertTrue(np.allclose(my_grad_wk, head_torch.get_parameter("in_proj_weight").grad[10:20,:].detach().numpy().T, atol=0.001))
        self.assertTrue(np.allclose(my_grad_wv, head_torch.get_parameter("in_proj_weight").grad[20:,:].detach().numpy().T, atol=0.001))

    def test_self_attention_head_against_functional(self):
        input = self._rng.random((10, 10, 10), dtype=np.float32)
        output_grad = self._rng.random((10, 10, 10), dtype=np.float32)

        head = neural_network.SelfAttentionHead(10, 10, 10)
        input_node = nodes.ConstantNode(input)
        wk, wq, wv = [ self._rng.random((10, 10), dtype=np.float32) for _ in range(3) ]
        graph = head.construct(input_node, { WQ: wq, WK: wk, WV: wv })
        my_grad_input, my_grad_wq, my_grad_wk, my_grad_wv = graph.output_node.get_gradients_against([
            input_node,
            graph.param_nodes[WQ],
            graph.param_nodes[WK],
            graph.param_nodes[WV]
        ], output_grad)

        wk_torch, wq_torch, wv_torch = [ torch.tensor(v, requires_grad=True) for v in (wk, wq, wv) ]
        input_torch = torch.tensor(input, requires_grad=True)
        output_torch = torch.nn.functional.scaled_dot_product_attention(
            torch.tensordot(input_torch, wq_torch, 1),
            torch.tensordot(input_torch, wk_torch, 1),
            torch.tensordot(input_torch, wv_torch, 1),
        )
        output_torch.backward(torch.tensor(output_grad))

        self.assertTrue(np.allclose(graph.output_node.get_value(), output_torch.detach().numpy()))
        self.assertTrue(np.allclose(my_grad_input, input_torch.grad.detach().numpy(), atol=0.001))
        self.assertTrue(np.allclose(my_grad_wq, wq_torch.grad.detach().numpy(), atol=0.001))
        self.assertTrue(np.allclose(my_grad_wk, wk_torch.grad.detach().numpy(), atol=0.001))
        self.assertTrue(np.allclose(my_grad_wv, wv_torch.grad.detach().numpy(), atol=0.001))
        