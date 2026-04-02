
from typing import *
import numpy as np
from neural_network_visitor.neural_network_visitor import NeuralNetworkVisitor
from neural_network.neural_network import ParameterSpecification
import neural_network.batch_norm
import neural_network.linear
import neural_network.multichannel_convolution
import neural_network.multichannel_convolution_v2
import neural_network.self_attention_head
import neural_network.multihead_attention
import utils

class ParamInitializationNeuralNetworkVisitor(NeuralNetworkVisitor[Dict[str, np.ndarray]]):
    def __init__(
        self,
        rng: np.random.Generator,
        dtype: np.dtype,
        linear_weight: Callable[[ParameterSpecification], np.ndarray] | None = None,
        linear_bias: Callable[[ParameterSpecification], np.ndarray] | None = None,
        multichannel_convolution_kernels: Callable[[ParameterSpecification], np.ndarray] | None = None,
        multichannel_convolution_bias: Callable[[ParameterSpecification], np.ndarray] | None = None,
        batch_norm_gamma: Callable[[ParameterSpecification], np.ndarray] | None = None,
        batch_norm_beta: Callable[[ParameterSpecification], np.ndarray] | None = None,
        self_attention_wq: Callable[[ParameterSpecification], np.ndarray] | None = None,
        self_attention_wk: Callable[[ParameterSpecification], np.ndarray] | None = None,
        self_attention_wv: Callable[[ParameterSpecification], np.ndarray] | None = None,
        multihead_attention_wo: Callable[[ParameterSpecification], np.ndarray] | None = None,
    ):
        self._rng = rng
        self._dtype = dtype
        self._linear_weight = linear_weight
        self._linear_bias = linear_bias
        self._multichannel_convolution_kernels = multichannel_convolution_kernels
        self._multichannel_convolution_bias = multichannel_convolution_bias
        self._batch_norm_gamma = batch_norm_gamma
        self._batch_norm_beta = batch_norm_beta
        self._self_attention_wq = self_attention_wq
        self._self_attention_wk = self_attention_wk
        self._self_attention_wv = self_attention_wv
        self._multihead_attention_wo = multihead_attention_wo
    @override
    def visit_batch_norm(self, module: neural_network.BatchNormModule):
        if not module._learnable_affine:
            return {}
        params = module.get_params()
        gamma_spec, beta_spec = [
            params[s] for s in (
                neural_network.batch_norm.GAMMA_PARAM_NAME,
                neural_network.batch_norm.BETA_PARAM_NAME,
            )
        ]
        return {
            neural_network.batch_norm.GAMMA_PARAM_NAME: \
                np.ones(gamma_spec.shape, dtype=self._dtype) \
                if self._batch_norm_gamma is None else self._batch_norm_gamma(gamma_spec),
            neural_network.batch_norm.BETA_PARAM_NAME: \
                np.zeros(beta_spec.shape, dtype=self._dtype) \
                if self._batch_norm_beta is None else self._batch_norm_beta(beta_spec),
        }
    @override
    def visit_dropout(self, module: neural_network.DropoutModule):
        return {}
    @override
    def visit_elementwise(self, module: neural_network.ElementwiseModule):
        return {}
    @override
    def visit_flatten(self, module: neural_network.FlattenModule):
        return {}
    @override
    def visit_input_numpy(self, module: neural_network.InputNumpyModule):
        return module._wrapped.accept(self)
    @override
    def visit_linear(self, module: neural_network.LinearModule):
        params = module.get_params()
        weight_spec, bias_spec = [
            params[s] for s in (
                neural_network.linear.WEIGHT_PARAM_NAME,
                neural_network.linear.BIAS_PARAM_NAME,
            )
        ]
        return {
            neural_network.linear.WEIGHT_PARAM_NAME: \
                utils.xavier_init(weight_spec.shape, self._dtype, self._rng) \
                if self._linear_weight is None else self._linear_weight(weight_spec),
            neural_network.linear.BIAS_PARAM_NAME: \
                np.zeros(bias_spec.shape, dtype=self._dtype) \
                if self._linear_bias is None else self._linear_bias(bias_spec)
        }
    @override
    def visit_multichannel_convolution(self, module: neural_network.MultichannelConvolutionModule):
        raise NotImplementedError() # TODO
    @override
    def visit_multichannel_convolution_v2(self, module: neural_network.MultichannelConvolutionV2Module):
        params = module.get_params()
        kernels_spec, bias_spec = [
            params[s] for s in (
                neural_network.multichannel_convolution_v2.KERNELS_PARAM_NAME,
                neural_network.multichannel_convolution_v2.BIAS_PARAM_NAME,
            )
        ]
        return {
            neural_network.multichannel_convolution_v2.KERNELS_PARAM_NAME: \
                utils.xavier_init(kernels_spec.shape, self._dtype, self._rng) \
                if self._multichannel_convolution_kernels is None else self._multichannel_convolution_kernels(kernels_spec),
            neural_network.multichannel_convolution_v2.BIAS_PARAM_NAME: \
                np.zeros(bias_spec.shape, dtype=self._dtype) \
                if self._multichannel_convolution_bias is None else self._multichannel_convolution_bias(bias_spec)
        }
    @override
    def visit_sequential(self, module: neural_network.SequentialModule):
        return {
            f"{i}.{name}": value
            for i, child in enumerate(module._children)
            for name, value in child.accept(self).items()
        }
    @override
    def visit_lstm(self, module: neural_network.LSTMModule):
        raise NotImplementedError() # TODO
    @override
    def visit_multihead_attention(self, module: neural_network.MultiheadAttention):
        wo_spec = module.get_params()[neural_network.multihead_attention.WO]

        return {
            f"{param_prefix}{name}": value
            for param_prefix, head in module._heads
            for name, value in head.accept(self).items()
        } | {
            neural_network.multihead_attention.WO: \
                utils.xavier_init(wo_spec.shape) \
                if self._multihead_attention_wo is None else self._multihead_attention_wo(wo_spec)
        }
    @override
    def visit_rnn(self, module: neural_network.RNNModule):
        raise NotImplementedError() # TODO
    @override
    def visit_select_last_state(self, module: neural_network.SelectLastStateModule):
        return {}
    @override
    def visit_self_attention_head(self, module: neural_network.SelfAttentionHead):
        params = module.get_params()
        wq_spec, wk_spec, wv_spec = [
            params[s] for s in (
                neural_network.self_attention_head.WQ,
                neural_network.self_attention_head.WK,
                neural_network.self_attention_head.WV
            )
        ]
        return {
            neural_network.self_attention_head.WQ: \
                utils.xavier_init(wq_spec.shape, self._dtype, self._rng) \
                if self._self_attention_wq is None else self._self_attention_wq(wq_spec),
            neural_network.self_attention_head.WK: \
                utils.xavier_init(wk_spec.shape, self._dtype, self._rng) \
                if self._self_attention_wk is None else self._self_attention_wk(wk_spec),
            neural_network.self_attention_head.WV: \
                utils.xavier_init(wv_spec.shape, self._dtype, self._rng) \
                if self._self_attention_wv is None else self._self_attention_wv(wv_spec),
        }
