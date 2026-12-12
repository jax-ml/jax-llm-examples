# Copyright 2026 The JAX Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Numerical parity tests comparing ergo_jax against HuggingFace transformers.models.ergo.

The tests can be run on both CPU (which is the default, with 4 simulated devices) and TPU (set ERGO_TEST_USE_TPU=1).
"""

import dataclasses
from functools import partial
import os
import random as pyrandom

from absl.testing import absltest, parameterized
import jax
from jax import numpy as jnp
from jax import random
from jax.sharding import AxisType, NamedSharding, PartitionSpec as P, reshard
import numpy as np
import torch

if not os.environ.get("ERGO_TEST_USE_TPU"):
    jax.config.update("jax_platforms", "cpu")
    jax.config.update("jax_num_cpu_devices", 4)
if hasattr(jax.config, "jax_partitioning"):
    jax.config.update("jax_partitioning", True)

from transformers.models.ergo.configuration_ergo import ErgoConfig
from transformers.models.ergo.modeling_ergo import (
    ErgoAttention,
    ErgoDecoderLayer,
    ErgoForCausalLM,
    ErgoMLP,
    ErgoMoE,
    ErgoRMSNorm,
    ErgoRotaryEmbedding,
    ErgoTopkRouter,
    apply_rotary_pos_emb,
)

from ergo_jax import chkpt_utils as utils
from ergo_jax import model as ergo_jax


def err_fn(x, y, axis=-1):
    x = np.asarray(x, dtype=np.float32)
    y = np.asarray(y, dtype=np.float32)
    return np.linalg.norm(x - y, axis=axis) / (np.linalg.norm(y, axis=axis) + 1e-9)


def _j2t(x: jax.Array) -> torch.Tensor:
    if x.dtype == jnp.bfloat16:
        return torch.from_numpy(np.array(x.astype(jnp.float32))).to(torch.bfloat16)
    return torch.from_numpy(np.array(x))


def _set_seed(seed: int):
    np.random.seed(seed)
    torch.manual_seed(seed)
    pyrandom.seed(seed)
    return iter(random.split(random.key(seed), 8192))


def _small_hf_config() -> ErgoConfig:
    return ErgoConfig(
        vocab_size=128,
        hidden_size=64,
        num_hidden_layers=4,
        num_attention_heads=8,
        num_key_value_heads=4,
        first_dense_intermediate_size=64,
        num_dense_blocks=1,
        moe_intermediate_size=32,
        shared_intermediate_size=32,
        num_experts=8,
        num_experts_per_tok=2,
        sliding_window=8,
        global_attention_every_n_layers=4,
        rms_norm_eps=1e-12,
        max_position_embeddings=128,
        _attn_implementation="eager",
    )


def _cast_hf_bf16(module: torch.nn.Module):
    fp32_patterns = tuple(ErgoForCausalLM._keep_in_fp32_modules_strict) + ("gate.linear.weight",)
    with torch.no_grad():
        for name, param in module.named_parameters():
            if not any(pat in name for pat in fp32_patterns):
                param.data = param.data.to(torch.bfloat16)


def _causal_attn_mask(seq_len: int, sliding_window: int | None, dtype: torch.dtype) -> torch.Tensor:
    q_pos = torch.arange(seq_len)[:, None]
    k_pos = torch.arange(seq_len)[None, :]
    allowed = q_pos >= k_pos
    if sliding_window is not None:
        allowed = allowed & ((q_pos - k_pos) < sliding_window)
    return torch.where(allowed, 0.0, torch.finfo(dtype).min).to(dtype)[None, None, :, :]


class TestNumerics(parameterized.TestCase):
    def setUp(self):
        n_dev = len(jax.devices())
        tp = 2 if n_dev >= 4 else 1
        ep = n_dev // tp
        self.mesh = jax.make_mesh((1, tp, ep), ("x", "y", "z"), axis_types=(AxisType.Explicit,) * 3)
        self.hf_cfg = _small_hf_config()
        self.cfg_small = dataclasses.replace(
            ergo_jax.hf_to_jax_config(self.hf_cfg, max_seq_len=64),
            mesh=self.mesh,
            quant_attn=False,
            quant_mlp=False,
            quant_moe=False,
        )

    @parameterized.product(seed=[0, 1, 2])
    def test_rms_norm(self, seed):
        keyit = _set_seed(seed)
        n = self.cfg_small.embed
        norm_hf = ErgoRMSNorm(n, eps=self.cfg_small.norm_eps).eval()
        gamma = utils.t2j(norm_hf.weight.data)
        x = random.normal(next(keyit), (4, n), dtype=jnp.float32)
        y1 = ergo_jax.rms_norm(x, gamma, self.cfg_small.norm_eps)
        with torch.no_grad():
            y2 = utils.t2j(norm_hf(_j2t(x)))
        np.testing.assert_allclose(np.asarray(y1), np.asarray(y2), atol=1e-3, rtol=1e-2)

    @parameterized.product(seed=[0, 1, 2])
    def test_rotary_embeddings(self, seed):
        keyit = _set_seed(seed)
        seq_len = 64
        rotary_hf = ErgoRotaryEmbedding(self.hf_cfg)
        q = random.normal(next(keyit), (2, self.cfg_small.q_heads, seq_len, self.cfg_small.head_dim), dtype=jnp.float32)
        k = random.normal(
            next(keyit), (2, self.cfg_small.kv_heads, seq_len, self.cfg_small.head_dim), dtype=jnp.float32
        )
        position_ids = jnp.broadcast_to(jnp.arange(seq_len, dtype=jnp.int32), (q.shape[0], seq_len))

        with torch.no_grad():
            cos_pt, sin_pt = rotary_hf(_j2t(q), _j2t(position_ids), layer_type="sliding_attention")
            q_emb2, k_emb2 = apply_rotary_pos_emb(_j2t(q), _j2t(k), cos_pt, sin_pt)

        cfg_fp32 = dataclasses.replace(self.cfg_small, dtype=jnp.float32)
        with jax.sharding.set_mesh(self.mesh):
            sin1, cos1 = ergo_jax.generate_pos_embeddings(reshard(position_ids, P(None, None)), cfg_fp32)
            q_emb1 = ergo_jax.apply_rotary_embedding(q, sin1, cos1)
            k_emb1 = ergo_jax.apply_rotary_embedding(k, sin1, cos1)

        tol = dict(atol=1e-5, rtol=1e-5)
        np.testing.assert_allclose(np.asarray(sin1), sin_pt[..., ::2].numpy(), **tol)
        np.testing.assert_allclose(np.asarray(cos1), cos_pt[..., ::2].numpy(), **tol)
        np.testing.assert_allclose(np.asarray(q_emb1), q_emb2.numpy(), **tol)
        np.testing.assert_allclose(np.asarray(k_emb1), k_emb2.numpy(), **tol)

    @parameterized.product(seed=[0, 1, 2], layer_idx=[0, 3])
    def test_attention(self, seed, layer_idx):
        keyit = _set_seed(seed)
        is_sliding = self.hf_cfg.layer_types[layer_idx] == "sliding_attention"
        attn_hf = ErgoAttention(self.hf_cfg, layer_idx=layer_idx).eval()
        _cast_hf_bf16(attn_hf)

        prefixed_sd = {f"model.layers.{layer_idx}.self_attn.{k}": v for k, v in attn_hf.state_dict().items()}
        layer = utils.convert_model_or_layer(
            ergo_jax.AttentionLayer.abstract(self.cfg_small),
            prefixed_sd,
            self.cfg_small,
            prefix=f"layers.{layer_idx}.attn",
        )
        cfg_quant = dataclasses.replace(self.cfg_small, quant_attn=True)
        with jax.sharding.set_mesh(self.mesh):
            layer_quant = ergo_jax.AttentionLayer.quantize(layer, cfg_quant)

            seq_len = 16
            x = random.normal(next(keyit), (2, seq_len, self.cfg_small.embed), dtype=jnp.bfloat16)
            segment_ids = jnp.ones((2, seq_len), dtype=jnp.int32)
            positions = jnp.broadcast_to(jnp.arange(seq_len, dtype=jnp.int32), (2, seq_len))

            x_s = reshard(x, P("x", None, None))
            seg_s = reshard(segment_ids, P("x", None))
            if is_sliding:
                sin1, cos1 = ergo_jax.generate_pos_embeddings(reshard(positions, P("x", None)), self.cfg_small)
            else:
                sin1, cos1 = None, None

            y1 = jax.jit(partial(ergo_jax.attention_block, cfg=self.cfg_small, idx=layer_idx))(
                x_s, seg_s, layer, sin1, cos1
            )[0]
            y3 = jax.jit(partial(ergo_jax.attention_block, cfg=cfg_quant, idx=layer_idx))(
                x_s, seg_s, layer_quant, sin1, cos1
            )[0]

        with torch.no_grad():
            x_pt = _j2t(x)
            pos_emb = (
                ErgoRotaryEmbedding(self.hf_cfg)(x_pt, _j2t(positions), layer_type="sliding_attention")
                if is_sliding
                else None
            )
            attn_mask = _causal_attn_mask(seq_len, self.hf_cfg.sliding_window if is_sliding else None, x_pt.dtype)
            y2 = attn_hf(x_pt, position_embeddings=pos_emb, attention_mask=attn_mask)[0].float().numpy()

        np.testing.assert_allclose(float(np.max(err_fn(y1, y2))), 0, atol=5e-2)
        np.testing.assert_allclose(float(np.max(err_fn(y3, y2))), 0, atol=1e-1)

    @parameterized.product(seed=[0, 1, 2])
    def test_mlp(self, seed):
        keyit = _set_seed(seed)
        mlp_hf = ErgoMLP(self.hf_cfg).eval()
        _cast_hf_bf16(mlp_hf)
        prefixed_sd = {f"model.layers.0.mlp.{k}": v for k, v in mlp_hf.state_dict().items()}
        mlp = utils.convert_model_or_layer(
            ergo_jax.MLPLayer.abstract(self.cfg_small), prefixed_sd, self.cfg_small, prefix="layers.0.mlp"
        )
        cfg_quant = dataclasses.replace(self.cfg_small, quant_mlp=True)
        with jax.sharding.set_mesh(self.mesh):
            mlp_quant = ergo_jax.MLPLayer.quantize(mlp, cfg_quant)
            x = random.normal(next(keyit), (2, 8, self.cfg_small.embed), dtype=jnp.bfloat16)
            x_s = reshard(x, P("x", None, None))
            y1 = jax.jit(partial(ergo_jax.mlp_block, cfg=self.cfg_small))(x_s, mlp)
            y3 = jax.jit(partial(ergo_jax.mlp_block, cfg=cfg_quant))(x_s, mlp_quant)

        with torch.no_grad():
            y2 = mlp_hf(_j2t(x)).float().numpy()

        np.testing.assert_allclose(float(np.max(err_fn(y1, y2))), 0, atol=5e-2)
        np.testing.assert_allclose(float(np.max(err_fn(y3, y2))), 0, atol=1e-1)

    @parameterized.product(seed=[0, 1, 2])
    def test_moe_router(self, seed):
        keyit = _set_seed(seed)
        router_hf = ErgoTopkRouter(self.hf_cfg).eval()
        with torch.no_grad():
            router_hf.linear.weight.normal_(0.0, 0.5)
            router_hf.e_score_correction_bias.normal_(0.0, 0.1)

        w_router = utils.t2j(router_hf.linear.weight.data.T).astype(jnp.float32)
        bias = utils.t2j(router_hf.e_score_correction_bias.data).astype(jnp.float32)
        x = random.normal(next(keyit), (2, 8, self.cfg_small.embed), dtype=jnp.bfloat16)

        with jax.sharding.set_mesh(self.mesh):
            topk_weights1, topk_idx1 = jax.jit(partial(ergo_jax._route_tokens_to_moe_experts, cfg=self.cfg_small))(
                jax.device_put(x, NamedSharding(self.mesh, P("x", None, None))),
                jax.device_put(w_router, NamedSharding(self.mesh, P(None, None))),
                jax.device_put(bias, NamedSharding(self.mesh, P(None))),
            )

        with torch.no_grad():
            _, topk_weights2, topk_idx2 = router_hf(_j2t(x))
            topk_weights2 = topk_weights2.reshape(x.shape[:2] + (-1,)).numpy()
            topk_idx2 = topk_idx2.reshape(x.shape[:2] + (-1,)).numpy()

        idx1 = np.asarray(topk_idx1)
        w1 = np.asarray(topk_weights1)
        order1 = np.argsort(idx1, axis=-1)
        order2 = np.argsort(topk_idx2, axis=-1)
        np.testing.assert_array_equal(np.take_along_axis(idx1, order1, axis=-1), np.take_along_axis(topk_idx2, order2, axis=-1))
        np.testing.assert_allclose(
            np.take_along_axis(w1, order1, axis=-1), np.take_along_axis(topk_weights2, order2, axis=-1), atol=1e-2, rtol=1e-2
        )

    @parameterized.product(seed=[0, 1, 2])
    def test_moe_layer(self, seed):
        keyit = _set_seed(seed)
        errs, errs_quant = [], []

        # Random init MoE layers can experience router boundary flips; take minimum error across 5 trials.
        for _ in range(5):
            moe_hf = ErgoMoE(self.hf_cfg).eval()
            with torch.no_grad():
                moe_hf.experts.up_proj.normal_(0.0, self.hf_cfg.initializer_range)
                moe_hf.experts.down_proj.normal_(0.0, self.hf_cfg.initializer_range)
                moe_hf.gate.linear.weight.normal_(0.0, 0.5)
                moe_hf.gate.e_score_correction_bias.normal_(0.0, 0.1)
            _cast_hf_bf16(moe_hf)

            prefixed_sd = {f"model.layers.1.mlp.{k}": v for k, v in moe_hf.state_dict().items()}
            moe = utils.convert_model_or_layer(
                ergo_jax.MoELayer.abstract(self.cfg_small), prefixed_sd, self.cfg_small, prefix="layers.1.moe"
            )
            cfg_quant = dataclasses.replace(self.cfg_small, quant_moe=True, quant_mlp=True)
            with jax.sharding.set_mesh(self.mesh):
                moe_quant = ergo_jax.MoELayer.quantize(moe, cfg_quant)
                x = random.normal(next(keyit), (2, 16, self.cfg_small.embed), dtype=jnp.bfloat16)
                x_s = reshard(x, P("x", None, None))
                y1 = jax.jit(partial(ergo_jax.moe_block, cfg=self.cfg_small))(x_s, moe)
                y3 = jax.jit(partial(ergo_jax.moe_block, cfg=cfg_quant))(x_s, moe_quant)

            with torch.no_grad():
                y2 = moe_hf(_j2t(x)).float().numpy()

            errs.append(float(np.max(err_fn(y1, y2))))
            errs_quant.append(float(np.max(err_fn(y3, y2))))

        np.testing.assert_allclose(min(errs), 0, atol=1e-1)
        np.testing.assert_allclose(min(errs_quant), 0, atol=1e-1)

    @parameterized.product(seed=[0, 1, 2], layer_idx=[0, 1, 3])
    def test_combined_layer(self, seed, layer_idx):
        keyit = _set_seed(seed)
        is_sliding = self.hf_cfg.layer_types[layer_idx] == "sliding_attention"
        errs, errs_quant = [], []
        for _ in range(5):
            layer_hf = ErgoDecoderLayer(self.hf_cfg, layer_idx=layer_idx).eval()
            with torch.no_grad():
                layer_hf.attention_residual_gate.weight.normal_(0.0, 0.5)
                layer_hf.feedforward_residual_gate.weight.normal_(0.0, 0.5)
                if hasattr(layer_hf.mlp, "experts"):
                    layer_hf.mlp.experts.up_proj.normal_(0.0, self.hf_cfg.initializer_range)
                    layer_hf.mlp.experts.down_proj.normal_(0.0, self.hf_cfg.initializer_range)
                if hasattr(layer_hf.mlp, "gate"):
                    layer_hf.mlp.gate.linear.weight.normal_(0.0, 0.5)
                    layer_hf.mlp.gate.e_score_correction_bias.normal_(0.0, 0.1)
            _cast_hf_bf16(layer_hf)

            prefixed_sd = {f"model.layers.{layer_idx}.{k}": v for k, v in layer_hf.state_dict().items()}
            layer = utils.convert_model_or_layer(
                ergo_jax.Layer.abstract(self.cfg_small, layer_idx),
                prefixed_sd,
                self.cfg_small,
                prefix=f"layers.{layer_idx}",
            )
            cfg_quant = dataclasses.replace(self.cfg_small, quant_attn=True, quant_mlp=True, quant_moe=True)
            with jax.sharding.set_mesh(self.mesh):
                layer_quant = ergo_jax.Layer.quantize(layer, cfg_quant)
                seq_len = 16
                x = random.normal(next(keyit), (2, seq_len, self.cfg_small.embed), dtype=jnp.float32)
                segment_ids = jnp.ones((2, seq_len), dtype=jnp.int32)
                positions = jnp.broadcast_to(jnp.arange(seq_len, dtype=jnp.int32), (2, seq_len))
                x_s = reshard(x, P("x", None, None))
                seg_s = reshard(segment_ids, P("x", None))
                if is_sliding:
                    sin, cos = ergo_jax.generate_pos_embeddings(reshard(positions, P("x", None)), self.cfg_small)
                else:
                    sin, cos = None, None

                y1 = jax.jit(partial(ergo_jax.forward_layer, idx=layer_idx, cfg=self.cfg_small))(
                    x_s, seg_s, layer, sin, cos
                )[0]
                y3 = jax.jit(partial(ergo_jax.forward_layer, idx=layer_idx, cfg=cfg_quant))(
                    x_s, seg_s, layer_quant, sin, cos
                )[0]

            with torch.no_grad():
                x_pt = _j2t(x)
                branch_dtype = layer_hf.self_attn.o_proj.weight.dtype
                pos_emb = (
                    ErgoRotaryEmbedding(self.hf_cfg)(x_pt.to(branch_dtype), _j2t(positions), layer_type="sliding_attention")
                    if is_sliding
                    else None
                )
                attn_mask = _causal_attn_mask(seq_len, self.hf_cfg.sliding_window if is_sliding else None, branch_dtype)
                y2 = layer_hf(x_pt, position_embeddings=pos_emb, attention_mask=attn_mask).float().numpy()

            errs.append(float(np.max(err_fn(y1, y2))))
            errs_quant.append(float(np.max(err_fn(y3, y2))))

        np.testing.assert_allclose(min(errs), 0, atol=2e-1)
        np.testing.assert_allclose(min(errs_quant), 0, atol=2e-1)

    @parameterized.product(seed=[0, 1, 2], use_cache=[True, False], quant_cache=[True, False])
    def test_model(self, seed, use_cache, quant_cache):
        keyit = _set_seed(seed)
        hf_model = ErgoForCausalLM(self.hf_cfg).eval()
        _cast_hf_bf16(hf_model)
        with torch.no_grad():
            for layer in hf_model.model.layers:
                layer.attention_residual_gate.weight.normal_(0.0, 0.5)
                layer.feedforward_residual_gate.weight.normal_(0.0, 0.5)
                if hasattr(layer.mlp, "gate"):
                    layer.mlp.gate.linear.weight.normal_(0.0, 0.5)
                    layer.mlp.gate.e_score_correction_bias.normal_(0.0, 0.1)

        cfg = dataclasses.replace(self.cfg_small, quant_cache=quant_cache)
        cfg_quant = dataclasses.replace(cfg, quant_attn=True, quant_mlp=True, quant_moe=True)
        weights = utils.convert_model_or_layer(
            ergo_jax.Weights.abstract(cfg), hf_model.state_dict(), cfg, allow_unconverted_parameters=False
        )
        input_ids = random.randint(next(keyit), (2, 16), 1, self.hf_cfg.vocab_size, dtype=jnp.int32)
        segment_ids = jnp.ones_like(input_ids, dtype=jnp.int32)

        with torch.no_grad():
            y2 = hf_model(input_ids=_j2t(input_ids).long(), use_cache=False).logits.float().numpy()

        with jax.sharding.set_mesh(self.mesh):
            weights_quant = dataclasses.replace(
                weights, layers=[ergo_jax.Layer.quantize(l, cfg_quant) for l in weights.layers]
            )
            cache1 = ergo_jax.KVCache.init(next(keyit), cfg, input_ids.shape[0]) if use_cache else None
            cache2 = ergo_jax.KVCache.init(next(keyit), cfg_quant, input_ids.shape[0]) if use_cache else None
            y1, _ = jax.jit(ergo_jax.forward)(input_ids, segment_ids, weights, cfg, cache1)
            y3, _ = jax.jit(ergo_jax.forward)(input_ids, segment_ids, weights_quant, cfg_quant, cache2)

        err = err_fn(y1, y2)
        err_quant = err_fn(y3, y2)

        np.testing.assert_allclose(float(np.median(err)), 0, atol=1e-1 if quant_cache else 5e-2)
        np.testing.assert_allclose(float(np.median(err_quant)), 0, atol=2e-1)


if __name__ == "__main__":
    absltest.main()
