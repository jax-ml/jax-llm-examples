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

import json
import dataclasses
from absl.testing import absltest, parameterized

import jax
from jax import numpy as jnp
from jax import random
from jax.sharding import AxisType, PartitionSpec as P, reshard
import numpy as np
from nemotron3_jax import model as n3jax

jax.config.update("jax_platforms", "cpu")
jax.config.update("jax_num_cpu_devices", 4)


NEMOTRON3_30B_JSON = """
{
  "architectures": [
    "NemotronHForCausalLM"
  ],
  "attention_bias": false,
  "attention_dropout": 0.0,
  "auto_map": {
    "AutoConfig": "configuration_nemotron_h.NemotronHConfig",
    "AutoModel": "modeling_nemotron_h.NemotronHForCausalLM",
    "AutoModelForCausalLM": "modeling_nemotron_h.NemotronHForCausalLM"
  },
  "bos_token_id": 1,
  "chunk_size": 128,
  "conv_kernel": 4,
  "eos_token_id": 2,
  "expand": 2,
  "head_dim": 128,
  "hidden_dropout": 0.0,
  "hidden_size": 2688,
  "hybrid_override_pattern": "MEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEMEM*EMEMEMEME",
  "initializer_range": 0.02,
  "intermediate_size": 1856,
  "layer_norm_epsilon": 1e-05,
  "mamba_head_dim": 64,
  "mamba_hidden_act": "silu",
  "mamba_num_heads": 64,
  "mamba_proj_bias": false,
  "mamba_ssm_cache_dtype": "float32",
  "max_position_embeddings": 262144,
  "mlp_bias": false,
  "mlp_hidden_act": "relu2",
  "model_type": "nemotron_h",
  "moe_intermediate_size": 1856,
  "moe_shared_expert_intermediate_size": 3712,
  "n_group": 1,
  "n_groups": 8,
  "n_routed_experts": 128,
  "n_shared_experts": 1,
  "norm_eps": 1e-05,
  "norm_topk_prob": true,
  "num_attention_heads": 32,
  "num_experts_per_tok": 6,
  "num_hidden_layers": 52,
  "num_key_value_heads": 2,
  "num_logits_to_keep": 1,
  "pad_token_id": 0,
  "partial_rotary_factor": 1.0,
  "rescale_prenorm_residual": true,
  "residual_in_fp32": false,
  "rope_theta": 10000,
  "routed_scaling_factor": 2.5,
  "sliding_window": null,
  "ssm_state_size": 128,
  "tie_word_embeddings": false,
  "time_step_floor": 0.0001,
  "time_step_max": 0.1,
  "time_step_min": 0.001,
  "topk_group": 1,
  "torch_dtype": "bfloat16",
  "transformers_version": "4.55.4",
  "use_bias": false,
  "use_cache": true,
  "use_conv_bias": true,
  "use_mamba_kernels": true,
  "vocab_size": 131072
}
"""

FULL_CFG = n3jax.hf_to_jax_config(json.loads(NEMOTRON3_30B_JSON))


class TestModel(parameterized.TestCase):
    def setUp(self):
        self.mesh = jax.make_mesh(
            (1, len(jax.devices()), 1), ("x", "y", "z"), axis_types=(AxisType.Explicit,) * 3
        )
        # small config: 2 layers with pattern "ME" (one Mamba, one MoE)
        self.small_cfg = dataclasses.replace(
            FULL_CFG, mesh=self.mesh, num_layers=2, layer_pattern="ME", embed=32, vocab_size=128,
        )

    @parameterized.product(quant=[False, True])
    def test_model_init(self, quant):
        cfg = dataclasses.replace(self.small_cfg, quant_attn=quant, quant_moe=quant, quant_mamba=quant)
        weights = n3jax.Weights.init(random.key(0), cfg)
        del weights

    @parameterized.product(quant=[False, True])
    def test_init_hashing(self, quant):
        cfg = dataclasses.replace(self.small_cfg, quant_cache=quant)
        hash_fn = lambda x: hash(tuple(jax.tree.leaves(x, is_leaf=n3jax.is_param)))
        with self.subTest("Testing weights abstract and shardings hashing"):
            abstract = n3jax.Weights.abstract(cfg)
            abstract2 = n3jax.Weights.abstract(cfg)
            self.assertEqual(hash_fn(abstract), hash_fn(abstract2))
            shardings = n3jax.Weights.shardings(cfg)
            shardings2 = n3jax.Weights.shardings(cfg)
            self.assertEqual(hash_fn(shardings), hash_fn(shardings2))

        with self.subTest("Testing kv-cache abstract and shardings hashing"):
            abstract = n3jax.KVCache.abstract(cfg, 2, cfg.max_seq_len)
            abstract2 = n3jax.KVCache.abstract(cfg, 2, cfg.max_seq_len)
            self.assertEqual(hash_fn(abstract), hash_fn(abstract2))
            shardings = n3jax.KVCache.shardings(cfg, 2, cfg.max_seq_len)
            shardings2 = n3jax.KVCache.shardings(cfg, 2, cfg.max_seq_len)
            self.assertEqual(hash_fn(shardings), hash_fn(shardings2))

    @parameterized.product(quant=[False, True])
    def test_cache_init(self, quant):
        cfg = dataclasses.replace(self.small_cfg, quant_cache=quant)
        cache = n3jax.KVCache.init(random.key(0), cfg, 2, cfg.max_seq_len)
        del cache

    @parameterized.product(quant_weights=[False, True], quant_cache=[True, False])
    def test_kernel_prefill(self, quant_weights, quant_cache):
        # use a pattern with attention ("*") so the kernel path is exercised
        cfg = dataclasses.replace(
            self.small_cfg, layer_pattern="*E",
            quant_attn=quant_weights, quant_moe=quant_weights, quant_mamba=quant_weights, quant_cache=quant_cache,
            use_prefill_attn_kernel=True,
        )
        tokens = jnp.ones((1, 32), dtype=jnp.int32)
        weights = n3jax.Weights.init(random.key(0), cfg)
        cache = n3jax.KVCache.init(random.key(0), cfg, tokens.shape[0], cfg.max_seq_len)
        with jax.sharding.set_mesh(cfg.mesh):
            with self.assertRaisesRegex(NotImplementedError, r"Currently, only TPU supports prefill attention.*"):
                _ = n3jax.prefill(tokens, weights, cache, cfg)

    @parameterized.product(quant_weights=[False, True], quant_cache=[True, False])
    def test_prefill_decode(self, quant_weights, quant_cache):
        cfg = dataclasses.replace(
            self.small_cfg,
            quant_attn=quant_weights, quant_moe=quant_weights, quant_mamba=quant_weights, quant_cache=quant_cache,
        )
        tokens = jnp.ones((1, 32), dtype=jnp.int32)
        weights = n3jax.Weights.init(random.key(0), cfg)
        cache = n3jax.KVCache.init(random.key(0), cfg, tokens.shape[0], cfg.max_seq_len)
        with jax.sharding.set_mesh(cfg.mesh):
            max_tokens, _, cache = n3jax.prefill(tokens, weights, cache, cfg)
        next_tokens = max_tokens[:, :-1]
        with jax.sharding.set_mesh(cfg.mesh):
            for _ in range(2):
                next_tokens, cache = n3jax.decode_step(next_tokens, weights, cache, cfg)

    def test_mamba_prefill_non_power_of_2_preserves_first_token(self):
        cfg = dataclasses.replace(
            self.small_cfg,
            layer_pattern="ME",
            moe_num_experts=8,
            moe_experts_per_tok=2,
            moe_ffw_size=32,
            moe_shared_ffw_size=32,
            mamba_intermediate_size=128,
            mamba_num_heads=8,
            mamba_n_groups=4,
            mamba_ssm_state_size=8,
            mamba_head_dim=16,
            mamba_chunk_size=16,
            dtype=jnp.float32,
            mamba_dtype=jnp.float32,
            quant_cache=False,
        )
        weights = n3jax.Weights.init(random.key(0), cfg)
        toks_a = jnp.array([[10, 20, 30, 40, 50], [0, 0, 30, 40, 50]], dtype=jnp.int32)
        toks_b = jnp.array([[99, 20, 30, 40, 50], [0, 0, 30, 40, 50]], dtype=jnp.int32)
        seg_5 = (toks_a != 0).astype(jnp.int32)
        dec_tok = jnp.array([[60], [60]], dtype=jnp.int32)
        toks_6 = jnp.concatenate([toks_a, dec_tok], axis=1)

        with jax.sharding.set_mesh(cfg.mesh):
            gt_a, _ = n3jax.forward(toks_a, seg_5, weights, cfg, None)
            gt_6, _ = n3jax.forward(toks_6, (toks_6 != 0).astype(jnp.int32), weights, cfg, None)

            cache_a = n3jax.KVCache.init(random.key(0), cfg, 2, cfg.max_seq_len)
            _, pf_a, cache_a = n3jax.prefill(toks_a, weights, cache_a, cfg)
            dec_a, _ = n3jax.forward(dec_tok, jnp.ones((2, 1), jnp.int32), weights, cfg, cache_a)

            cache_b = n3jax.KVCache.init(random.key(0), cfg, 2, cfg.max_seq_len)
            _, pf_b, _ = n3jax.prefill(toks_b, weights, cache_b, cfg)

        np.testing.assert_allclose(np.asarray(pf_a)[0, :5], np.asarray(gt_a)[0, :5], atol=1e-4)
        np.testing.assert_allclose(np.asarray(pf_a)[1, 2:5], np.asarray(gt_a)[1, 2:5], atol=1e-4)
        np.testing.assert_allclose(np.asarray(dec_a)[0, 0], np.asarray(gt_6)[0, 5], atol=1e-4)
        self.assertGreater(float(np.max(np.abs(np.asarray(pf_a)[0, 1:5] - np.asarray(pf_b)[0, 1:5]))), 1e-3)

    def test_mamba_heterogeneous_right_padding_batch(self):
        cfg = dataclasses.replace(
            self.small_cfg,
            layer_pattern="ME",
            moe_num_experts=8,
            moe_experts_per_tok=2,
            moe_ffw_size=32,
            moe_shared_ffw_size=32,
            mamba_intermediate_size=128,
            mamba_num_heads=8,
            mamba_n_groups=4,
            mamba_ssm_state_size=8,
            mamba_head_dim=16,
            mamba_chunk_size=16,
            dtype=jnp.float32,
            mamba_dtype=jnp.float32,
            quant_cache=False,
        )
        weights = n3jax.Weights.init(random.key(0), cfg)
        row0 = jnp.array([[10, 20, 30, 40, 50, 60]], dtype=jnp.int32)
        row1 = jnp.array([[15, 25, 35, 45]], dtype=jnp.int32)
        mixed = jnp.array([[10, 20, 30, 40, 50, 60, 0, 0], [15, 25, 35, 45, 0, 0, 0, 0]], dtype=jnp.int32)

        with jax.sharding.set_mesh(cfg.mesh):
            gt0, _ = n3jax.forward(row0, jnp.ones((1, 6), jnp.int32), weights, cfg, None)
            gt1, _ = n3jax.forward(row1, jnp.ones((1, 4), jnp.int32), weights, cfg, None)
            out, _ = n3jax.forward(mixed, (mixed != 0).astype(jnp.int32), weights, cfg, None)

        np.testing.assert_allclose(np.asarray(out)[0, :6], np.asarray(gt0)[0, :6], atol=1e-4)
        np.testing.assert_allclose(np.asarray(out)[1, :4], np.asarray(gt1)[0, :4], atol=1e-4)

    @parameterized.product(
        moe_num_experts=[16, 32],
        replicated_routing=[True, False],
    )
    def test_moe_grouped_routing_mask_broadcast(self, moe_num_experts, replicated_routing):
        n_groups, topk_groups, experts_per_tok = 4, 2, 2
        cfg = dataclasses.replace(
            self.small_cfg,
            layer_pattern="E",
            num_layers=1,
            moe_num_experts=moe_num_experts,
            moe_experts_per_tok=experts_per_tok,
            moe_router_n_groups=n_groups,
            moe_router_topk_groups=topk_groups,
            moe_ffw_size=32,
            moe_shared_ffw_size=32,
            moe_routed_scaling_factor=1.0,
            dtype=jnp.float32,
        )
        weights = n3jax.Weights.init(random.key(0), cfg)
        with jax.sharding.set_mesh(cfg.mesh):
            x = reshard(random.normal(random.key(1), (2, 4, cfg.embed), dtype=jnp.float32), P("x", None, None))
            w_r = weights.layers[0].ffw.w_router
            b_r = random.normal(random.key(2), weights.layers[0].ffw.b_router.shape, dtype=jnp.float32)
            topk_weights, topk_idx = n3jax._route_tokens_to_moe_experts(x, w_r, b_r, replicated_routing, cfg)

        x_np = np.asarray(x).reshape(-1, cfg.embed)
        scores = 1.0 / (1.0 + np.exp(-(x_np @ np.asarray(w_r))))
        sfc = (scores + np.asarray(b_r)).reshape(-1, n_groups, moe_num_experts // n_groups)
        group_scores = np.sort(sfc, axis=-1)[..., -2:].sum(-1)
        group_choices = np.argsort(-group_scores, axis=-1)[:, :topk_groups]
        group_mask = np.zeros((x_np.shape[0], n_groups), dtype=bool)
        for i in range(x_np.shape[0]):
            group_mask[i, group_choices[i]] = True
        sfc_masked = np.where(group_mask[:, :, None], sfc, -np.inf).reshape(-1, moe_num_experts)
        ref_idx = np.argsort(-sfc_masked, axis=-1)[:, :experts_per_tok]
        ref_w = np.take_along_axis(scores, ref_idx, axis=-1)
        ref_w = ref_w / (np.sum(ref_w, axis=-1, keepdims=True) + 1e-20)

        np.testing.assert_array_equal(np.asarray(topk_idx).reshape(-1, experts_per_tok), ref_idx)
        np.testing.assert_allclose(np.asarray(topk_weights).reshape(-1, experts_per_tok), ref_w, atol=1e-5)


if __name__ == "__main__":
    absltest.main()
