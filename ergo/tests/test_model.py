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

import dataclasses
import json
import os

from absl.testing import absltest, parameterized
import jax
from jax import numpy as jnp
from jax import random
from jax.sharding import AxisType

if not os.environ.get("ERGO_TEST_USE_TPU"):
    jax.config.update("jax_platforms", "cpu")
    jax.config.update("jax_num_cpu_devices", 4)
if hasattr(jax.config, "jax_partitioning"):
    jax.config.update("jax_partitioning", True)

from ergo_jax import hf_configs
from ergo_jax import model as ergo_jax


BASE_CFG = ergo_jax.hf_to_jax_config(json.loads(hf_configs.ERGO_CONFIG_JSON))


class TestModel(parameterized.TestCase):
    def setUp(self):
        n_dev = len(jax.devices())
        tp = 2 if n_dev >= 4 else 1
        ep = n_dev // tp
        self.mesh = jax.make_mesh((1, tp, ep), ("x", "y", "z"), axis_types=(AxisType.Explicit,) * 3)
        self.small_cfg = dataclasses.replace(
            BASE_CFG,
            mesh=self.mesh,
            num_layers=4,
            num_dense_blocks=1,
            global_attention_every_n_layers=4,
            layer_types=("sliding_attention", "sliding_attention", "sliding_attention", "full_attention"),
            mlp_layer_types=("dense", "sparse", "sparse", "sparse"),
            embed=64,
            q_heads=8,
            kv_heads=4,
            head_dim=16,
            first_dense_intermediate_size=64,
            moe_ffw_size=32,
            shared_ffw_size=32,
            moe_num_experts=8,
            moe_experts_per_tok=2,
            sliding_window_size=16,
            vocab_size=128,
            max_seq_len=64,
            sample_temp=0.0,
        )

    @parameterized.product(quant=[False, True])
    def test_model_init(self, quant):
        cfg = dataclasses.replace(self.small_cfg, quant_attn=quant, quant_mlp=quant, quant_moe=quant)
        weights = ergo_jax.Weights.init(random.key(0), cfg)
        del weights

    @parameterized.product(quant=[False, True])
    def test_init_hashing(self, quant):
        cfg = dataclasses.replace(self.small_cfg, quant_cache=quant)
        hash_fn = lambda x: hash(tuple(jax.tree.leaves(x, is_leaf=ergo_jax.is_param)))
        with self.subTest("Testing weights abstract and shardings hashing"):
            abstract = ergo_jax.Weights.abstract(cfg)
            abstract2 = ergo_jax.Weights.abstract(cfg)
            self.assertEqual(hash_fn(abstract), hash_fn(abstract2))
            shardings = ergo_jax.Weights.shardings(cfg)
            shardings2 = ergo_jax.Weights.shardings(cfg)
            self.assertEqual(hash_fn(shardings), hash_fn(shardings2))

        with self.subTest("Testing kv-cache abstract and shardings hashing"):
            abstract = ergo_jax.KVCache.abstract(cfg, 2)
            abstract2 = ergo_jax.KVCache.abstract(cfg, 2)
            self.assertEqual(hash_fn(abstract), hash_fn(abstract2))
            shardings = ergo_jax.KVCache.shardings(cfg, 2)
            shardings2 = ergo_jax.KVCache.shardings(cfg, 2)
            self.assertEqual(hash_fn(shardings), hash_fn(shardings2))

    @parameterized.product(quant=[False, True])
    def test_cache_init(self, quant):
        cfg = dataclasses.replace(self.small_cfg, quant_cache=quant)
        cache = ergo_jax.KVCache.init(random.key(0), cfg, 2)
        del cache

    @parameterized.product(quant_weights=[False, True], quant_cache=[True, False])
    def test_prefill_decode(self, quant_weights, quant_cache):
        cfg = dataclasses.replace(
            self.small_cfg,
            quant_attn=quant_weights,
            quant_mlp=quant_weights,
            quant_moe=quant_weights,
            quant_cache=quant_cache,
        )
        tokens = jnp.ones((1, 32), dtype=jnp.int32)
        weights = ergo_jax.Weights.init(random.key(0), cfg)
        with jax.sharding.set_mesh(cfg.mesh):
            cache = ergo_jax.KVCache.init(random.key(0), cfg, tokens.shape[0])
            max_tokens, _, cache = ergo_jax.prefill(tokens, weights, cache, cfg)
            next_tokens = max_tokens[:, -1:]
            for _ in range(2):
                next_tokens, cache = ergo_jax.decode_step(next_tokens, weights, cache, cfg)

    def test_optimal_formats(self):
        weights_formats, cache_formats = ergo_jax.optimal_formats(self.small_cfg, batch_size=2)
        self.assertEqual(
            jax.tree.structure(weights_formats),
            jax.tree.structure(ergo_jax.Weights.shardings(self.small_cfg)),
        )
        self.assertEqual(
            jax.tree.structure(cache_formats),
            jax.tree.structure(ergo_jax.KVCache.shardings(self.small_cfg, 2)),
        )


if __name__ == "__main__":
    absltest.main()
