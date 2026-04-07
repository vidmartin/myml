
from typing import *
import unittest
import numpy as np
import torch
import nodes
import neural_network
import neural_network.lstm

class LSTMTestCase(unittest.TestCase):
    def setUp(self):
        self._rng = np.random.default_rng(313123)

    def test_lstm(self):
        input_dim = 11
        hidden_dim = 12
        n_steps = 5

        lstm_my = neural_network.LSTMModule(input_dim, hidden_dim, neural_network.lstm.LSTMOutputMode.STACK_HC)

        input_arr = self._rng.standard_normal((5, n_steps, input_dim), dtype=np.float32)
        param_arrs = {
            name: self._rng.standard_normal(spec.shape, dtype=np.float32)
            for name, spec in lstm_my.get_params().items()
        }
        output_grad = self._rng.standard_normal((5, n_steps, hidden_dim), dtype=np.float32)
        
        input_node = nodes.ConstantNode(input_arr)
        graph = lstm_my.construct(input_node, param_arrs, mode=neural_network.EvaluationMode.TRAINING)

        param_ord = list(param_arrs.keys())
        grads_my = dict(zip(
            param_ord,
            nodes.SliceNode(graph.output_node, 0, 0).get_gradients_against(
                [ graph.param_nodes[name] for name in param_ord ],
                output_grad
            )
        ))

        lstm_torch = torch.nn.LSTM(input_dim, hidden_dim, batch_first=True)
        input_torch = torch.tensor(input_arr)
        params_torch = {
            name: torch.tensor(value)
            for name, value in param_arrs.items()
        }
        output_grad_torch = torch.tensor(output_grad)

        for i, param_name in enumerate([
            neural_network.lstm.WII_PARAM_NAME,
            neural_network.lstm.WIF_PARAM_NAME,
            neural_network.lstm.WIG_PARAM_NAME,
            neural_network.lstm.WIO_PARAM_NAME,
        ]):
            lstm_torch.get_parameter("weight_ih_l0").data[(i * hidden_dim):((i + 1) * hidden_dim),:] = params_torch[param_name].T

        for i, param_name in enumerate([
            neural_network.lstm.BII_PARAM_NAME,
            neural_network.lstm.BIF_PARAM_NAME,
            neural_network.lstm.BIG_PARAM_NAME,
            neural_network.lstm.BIO_PARAM_NAME,
        ]):
            lstm_torch.get_parameter("bias_ih_l0").data[(i * hidden_dim):((i + 1) * hidden_dim)] = params_torch[param_name]

        for i, param_name in enumerate([
            neural_network.lstm.WHI_PARAM_NAME,
            neural_network.lstm.WHF_PARAM_NAME,
            neural_network.lstm.WHG_PARAM_NAME,
            neural_network.lstm.WHO_PARAM_NAME,
        ]):
            lstm_torch.get_parameter("weight_hh_l0").data[(i * hidden_dim):((i + 1) * hidden_dim),:] = params_torch[param_name].T

        for i, param_name in enumerate([
            neural_network.lstm.BHI_PARAM_NAME,
            neural_network.lstm.BHF_PARAM_NAME,
            neural_network.lstm.BHG_PARAM_NAME,
            neural_network.lstm.BHO_PARAM_NAME,
        ]):
            lstm_torch.get_parameter("bias_hh_l0").data[(i * hidden_dim):((i + 1) * hidden_dim)] = params_torch[param_name]

        output_torch_all_hs, (output_torch_h_n, output_torch_c_n) = lstm_torch(input_torch)
        output_torch_all_hs: torch.Tensor
        output_torch_all_hs.backward(output_grad_torch)

        self.assertEqual(graph.output_node.get_shape()[1:], tuple(output_torch_all_hs.shape))
        self.assertTrue(np.allclose(graph.output_node.get_value()[0,...], output_torch_all_hs.detach().numpy(), atol=0.001))
        self.assertTrue(np.allclose(graph.output_node.get_value()[0,:,-1,:], output_torch_h_n.detach().numpy()))
        self.assertTrue(np.allclose(graph.output_node.get_value()[1,:,-1,:], output_torch_c_n.detach().numpy()))

        for i, param_name in enumerate([
            neural_network.lstm.WII_PARAM_NAME,
            neural_network.lstm.WIF_PARAM_NAME,
            neural_network.lstm.WIG_PARAM_NAME,
            neural_network.lstm.WIO_PARAM_NAME,
        ]):
            self.assertTrue(np.allclose(
                grads_my[param_name],
                lstm_torch.get_parameter("weight_ih_l0").grad[(i * hidden_dim):((i + 1) * hidden_dim),:].T.detach().numpy(),
                atol=0.001
            ))

        for i, param_name in enumerate([
            neural_network.lstm.BII_PARAM_NAME,
            neural_network.lstm.BIF_PARAM_NAME,
            neural_network.lstm.BIG_PARAM_NAME,
            neural_network.lstm.BIO_PARAM_NAME,
        ]):
            self.assertTrue(np.allclose(
                grads_my[param_name],
                lstm_torch.get_parameter("bias_ih_l0").grad[(i * hidden_dim):((i + 1) * hidden_dim)].detach().numpy(),
                atol=0.001
            ))

        for i, param_name in enumerate([
            neural_network.lstm.WHI_PARAM_NAME,
            neural_network.lstm.WHF_PARAM_NAME,
            neural_network.lstm.WHG_PARAM_NAME,
            neural_network.lstm.WHO_PARAM_NAME,
        ]):
            self.assertTrue(np.allclose(
                grads_my[param_name],
                lstm_torch.get_parameter("weight_hh_l0").grad[(i * hidden_dim):((i + 1) * hidden_dim),:].T.detach().numpy(),
                atol=0.001
            ))

        for i, param_name in enumerate([
            neural_network.lstm.BHI_PARAM_NAME,
            neural_network.lstm.BHF_PARAM_NAME,
            neural_network.lstm.BHG_PARAM_NAME,
            neural_network.lstm.BHO_PARAM_NAME,
        ]):
            self.assertTrue(np.allclose(
                grads_my[param_name],
                lstm_torch.get_parameter("bias_hh_l0").grad[(i * hidden_dim):((i + 1) * hidden_dim)].detach().numpy(),
                atol=0.001
            ))