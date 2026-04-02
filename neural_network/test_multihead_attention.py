
from typing import *
import unittest
import numpy as np
import torch
from neural_network import MultiheadAttention
from neural_network.self_attention_head import WK, WQ, WV
from neural_network.multihead_attention import WO
import nodes

class MultiheadAttentionTestCase(unittest.TestCase):
    def setUp(self):
        self._rng = np.random.default_rng(1234)
    def test_multihead_attention(self):
        n_heads = 4
        head_dim = 5
        embed_dim = n_heads * head_dim

        input = self._rng.random((10, 10, embed_dim), dtype=np.float32)
        wk, wq, wv = [
            [ self._rng.random((embed_dim, head_dim), dtype=np.float32) for _ in range(n_heads) ]
            for _ in range(3)
        ]
        wo = self._rng.random((n_heads, head_dim, embed_dim), dtype=np.float32)

        input_node = nodes.ConstantNode(input)
        mha_myml = MultiheadAttention(n_heads, embed_dim, head_dim, head_dim, embed_dim)
        graph = mha_myml.construct(
            input_node, {
                f"head{i}.{WK}": wk[i] for i in range(n_heads)
            } | {
                f"head{i}.{WQ}": wq[i] for i in range(n_heads)
            } | {
                f"head{i}.{WV}": wv[i] for i in range(n_heads)
            } | { WO: wo }
        )

        mha_torch = torch.nn.MultiheadAttention(embed_dim, n_heads, batch_first=True)
        mha_torch.get_parameter("in_proj_weight").data[:20,:] = torch.from_numpy(np.concatenate(wq, axis=1)).T
        mha_torch.get_parameter("in_proj_weight").data[20:40,:] = torch.from_numpy(np.concatenate(wk, axis=1)).T
        mha_torch.get_parameter("in_proj_weight").data[40:,:] = torch.from_numpy(np.concatenate(wv, axis=1)).T
        mha_torch.get_parameter("out_proj.weight").data = torch.from_numpy(wo).reshape((-1, embed_dim)).T

        input_torch = torch.tensor(input, requires_grad=True)
        output_torch: tuple[torch.Tensor, None] = mha_torch(input_torch, input_torch, input_torch, need_weights=False)

        self.assertTrue(np.allclose(graph.output_node.get_value(), output_torch[0].detach().numpy(), atol=0.001))
