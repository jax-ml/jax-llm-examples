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
from functools import partial
import itertools

from absl.testing import absltest, parameterized
import jax
from jax import numpy as jnp
from jax import random
from jax.sharding import AxisType, reshard
import numpy as np

from gemma4_jax import hf_configs
from gemma4_jax import model as g4jax


named_product = lambda **kw: [
  dict(testcase_name="_".join(f"{k}_{v}" for k, v in zip(kw, c)), **dict(zip(kw, c)))
  for c in itertools.product(*kw.values())
]

jax.config.update("jax_platforms", "cpu")
jax.config.update("jax_num_cpu_devices", 2)

MOE_CFG = g4jax.hf_to_jax_config(json.loads(hf_configs.GEMMA4_26B_A4B_JSON)["text_config"])
DENSE_CFG = g4jax.hf_to_jax_config(json.loads(hf_configs.GEMMA4_31B_JSON)["text_config"])
DENSE12B_CFG = g4jax.hf_to_jax_config(json.loads(hf_configs.GEMMA4_12B_JSON)["text_config"])
E2B_CFG = g4jax.hf_to_jax_config(json.loads(hf_configs.GEMMA4_E2B_JSON)["text_config"])

MODELS = ["moe", "dense", "dense12b", "e2b"]


class TestModel(parameterized.TestCase):
    def setUp(self):
        self.mesh = jax.make_mesh((1, 1, len(jax.devices())), ("x", "y", "z"), axis_types=(AxisType.Explicit,) * 3)
        _small = lambda cfg, **kw: dataclasses.replace(
            cfg, mesh=self.mesh,
            num_layers=8, embed=32,
            vocab_size=128, mlp_ffw_size=32,
            per_layer_input_dim=min(cfg.per_layer_input_dim, 16),
            vocab_size_per_layer_input=min(cfg.vocab_size_per_layer_input, 128),
            q_heads=8,
            local_kv_heads=4,
            local_head_dim=16,
            global_head_dim=32,
            attention_types=cfg.attention_types[:8], **kw,
        )
        self.cfgs = dict(
            moe=_small(MOE_CFG, moe_ffw_size=16, moe_num_experts=16),
            dense=_small(DENSE_CFG),
            dense12b=_small(DENSE12B_CFG),
            e2b=_small(E2B_CFG, num_kv_shared_layers=2),
        )

    @staticmethod
    def err_fn(x, y, axis: int | None = None):
        x, y = np.array(x), np.array(y)
        axis_ = axis if axis is not None else (-1 if x.ndim <= 3 else (-1, -2))
        norm = partial(np.linalg.norm, axis=axis_)
        return norm(x - y) / np.maximum(norm(y), 1e-7)

    @parameterized.named_parameters(*named_product(model=MODELS, quant=[False]))
    def test_model_init(self, model, quant):
        cfg = dataclasses.replace(self.cfgs[model], quant_attn=quant, quant_moe=quant, quant_mlp=quant)
        weights = g4jax.Weights.init(random.key(0), cfg)
        del weights

    @parameterized.named_parameters(*named_product(model=MODELS, quant=[False, True]))
    def test_init_hashing(self, model, quant):
        cfg = dataclasses.replace(self.cfgs[model], quant_cache=quant)
        hash_fn = lambda x: hash(tuple(jax.tree.leaves(x, is_leaf=g4jax.is_param)))
        with self.subTest("Testing weights abstract and shardings hashing"):
            abstract = g4jax.Weights.abstract(cfg)
            abstract2 = g4jax.Weights.abstract(cfg)
            self.assertEqual(hash_fn(abstract), hash_fn(abstract2))
            shardings = g4jax.Weights.shardings(cfg)
            shardings2 = g4jax.Weights.shardings(cfg)
            self.assertEqual(hash_fn(shardings), hash_fn(shardings2))

        with self.subTest("Testing kv-cache abstract and shardings hashing"):
            abstract = g4jax.KVCache.abstract(cfg, 2)
            abstract2 = g4jax.KVCache.abstract(cfg, 2)
            self.assertEqual(hash_fn(abstract), hash_fn(abstract2))
            shardings = g4jax.KVCache.shardings(cfg, 2)
            shardings2 = g4jax.KVCache.shardings(cfg, 2)
            self.assertEqual(hash_fn(shardings), hash_fn(shardings2))

    @parameterized.named_parameters(*named_product(model=MODELS, quant=[False, True]))
    def test_cache_init(self, model, quant):
        cfg = dataclasses.replace(self.cfgs[model], quant_cache=quant)
        cache = g4jax.KVCache.init(random.key(0), cfg, 2)
        del cache

    @parameterized.named_parameters(*(
        named_product(model=MODELS, quant_weights=[False], quant_cache=[False])
        + named_product(model=["e2b"], quant_weights=[True], quant_cache=[True])
    ))
    def test_prefill_logits(self, model, quant_weights, quant_cache):
        cfg: g4jax.Config = dataclasses.replace(
            self.cfgs[model], quant_attn=quant_weights, quant_moe=quant_weights, quant_mlp=quant_weights,
            quant_cache=quant_cache,
        )
        keys = iter(jax.random.split(jax.random.key(0), 2048))
        input = jax.random.randint(next(keys), (4, 25), minval=1, maxval=cfg.vocab_size, dtype=jnp.int32)
        segment_ids = jnp.array([0, 7, 2, 11])[:, None] <= jnp.arange(input.shape[-1])[None, :]
        input = jnp.where(segment_ids, input, g4jax.PAD_ID)
        weights = g4jax.Weights.init(random.key(0), cfg)

        @partial(jax.jit, donate_argnames=("cache",))
        def decode_step(key: jax.typing.ArrayLike, last_tokens: jax.Array, weights, cache):
            assert last_tokens.ndim == 2
            segment_ids = (last_tokens != g4jax.PAD_ID).astype(jnp.int32)
            next_logits, cache = g4jax.forward(last_tokens, segment_ids, weights, cfg, cache)
            next_tokens = g4jax.sample_top(key, next_logits, k=cfg.sample_topk, temp=cfg.sample_temp)
            return next_tokens, next_logits, cache

        assert cfg.mesh is not None
        with jax.sharding.set_mesh(cfg.mesh):
            all_tokens, all_logits = [], []
            cache = g4jax.KVCache.init(random.key(0), cfg, input.shape[0])
            max_tokens, logits, cache = g4jax.prefill(input, weights, cache, cfg)
            next_tokens = max_tokens[:, input.shape[-1]-1:input.shape[-1]]
            all_tokens.append(next_tokens)
            for _ in range(7):
                next_tokens, next_logits, cache = decode_step(next(keys), next_tokens, weights, cache)
                all_logits.append(next_logits)
                all_tokens.append(next_tokens)

            # all_tokens = all_tokens[:15] + all_tokens[16:]  # DEBUG
            # all_tokens = jnp.concat([input, jnp.concat(all_tokens, axis=1)], axis=1)
            all_tokens = jnp.concat([input, jnp.concat(all_tokens, axis=1)], axis=1)[:, :-1]
            all_logits = jnp.concat([
                logits[:, :input.shape[1], :], reshard(jnp.concat(all_logits, axis=1), jax.typeof(logits).sharding.spec)
            ], axis=1)
            cache = g4jax.KVCache.init(random.key(0), cfg, input.shape[0])
            _, comparison_logits, _ = g4jax.prefill(all_tokens, weights, cache, cfg)
            comparison_logits = comparison_logits[:, :all_logits.shape[1], :]
            mask = jnp.pad(segment_ids, ((0, 0), (0, all_tokens.shape[1] - segment_ids.shape[1])), constant_values=True)
            err = jnp.where(mask, self.err_fn(comparison_logits, all_logits), 0)
            with jnp.printoptions(linewidth=200):
                print(f"{model=} {quant_weights=} {quant_cache=}")
                print(err[:, -10:])

    def test_unroll_kvs_full_and_wrapped_ring_buffer(self):
        cfg = dataclasses.replace(
            self.cfgs["dense"],
            num_layers=4,
            attention_types=("local_attention", "local_attention", "local_attention", "global_attention"),
            sliding_window_size=8,
            max_seq_len=32,
            dtype=jnp.float32,
            weight_dtype=jnp.float32,
            quant_cache=False,
        )
        with jax.sharding.set_mesh(cfg.mesh):
            cache = g4jax.KVCache.init(random.key(0), cfg, 2)
            # 1. Uninitialized cache with all rows left-padded must unroll to iter=0, starts=[0, 0].
            c_uninit = dataclasses.replace(
                cache,
                starts=[reshard(jnp.array([2, 4], dtype=jnp.int32), jax.typeof(s).sharding.spec) for s in cache.starts],
            )
            _, it_u, st_u = c_uninit.unroll_kvs(0)
            self.assertEqual(int(it_u), 0)
            np.testing.assert_array_equal(np.asarray(st_u), [0, 0])

            # 2. Mixed wrapped + unwrapped batch: size=8, iter=2, starts=[4, 0] (row0 len=6 wrapped, row1 len=2).
            k0 = np.zeros(cache.k[0].shape, dtype=np.float32)
            for t, phys in enumerate([4, 5, 6, 7, 0, 1]):
                k0[0, :, phys, :] = 100.0 + t
            for t, phys in enumerate([0, 1]):
                k0[1, :, phys, :] = 200.0 + t
            k_list = list(cache.k)
            k_list[0] = reshard(jnp.asarray(k0), jax.typeof(cache.k[0]).sharding.spec)
            iters_list = list(cache.iters)
            iters_list[0] = reshard(jnp.int32(2), jax.typeof(cache.iters[0]).sharding.spec)
            starts_list = list(cache.starts)
            starts_list[0] = reshard(jnp.array([4, 0], dtype=jnp.int32), jax.typeof(cache.starts[0]).sharding.spec)
            c_wrap = dataclasses.replace(cache, k=k_list, iters=iters_list, starts=starts_list)

            (ku, _), it_w, st_w = c_wrap.unroll_kvs(0)
            self.assertEqual(int(it_w), 6)
            np.testing.assert_array_equal(np.asarray(st_w), [0, 4])
            ku_np = np.asarray(ku)
            np.testing.assert_allclose(ku_np[0, 0, :6, 0], [100.0, 101.0, 102.0, 103.0, 104.0, 105.0])
            np.testing.assert_allclose(ku_np[1, 0, 4:6, 0], [200.0, 201.0])

    @parameterized.named_parameters(
        ("full_unwrapped_8_plus_4", 8, 0, False),
        ("full_wrapped_9_plus_3", 8, 1, False),
        ("partial_unwrapped_7_plus_5", 7, 0, False),
        ("full_wrapped_quant_cache", 8, 1, True),
    )
    def test_multiturn_chunked_prefill_parity(self, first_turn_len, decode_steps, quant_cache):
        cfg = dataclasses.replace(
            self.cfgs["dense"],
            num_layers=4,
            attention_types=("local_attention", "local_attention", "local_attention", "global_attention"),
            sliding_window_size=8,
            max_seq_len=32,
            dtype=jnp.float32,
            weight_dtype=jnp.float32,
            quant_cache=quant_cache,
        )
        weights = g4jax.Weights.init(random.key(0), cfg)
        full = jnp.arange(1, 13, dtype=jnp.int32)[None, :]
        turn2_start = first_turn_len + decode_steps

        with jax.sharding.set_mesh(cfg.mesh):
            _, gt_logits, _ = g4jax.prefill(full, weights, g4jax.KVCache.init(random.key(0), cfg, 1), cfg)
            cache = g4jax.KVCache.init(random.key(0), cfg, 1)
            _, _, cache = g4jax.prefill(full[:, :first_turn_len], weights, cache, cfg)
            for s in range(decode_steps):
                tok = full[:, first_turn_len + s : first_turn_len + s + 1]
                _, cache = g4jax.forward(tok, jnp.ones((1, 1), jnp.int32), weights, cfg, cache)
            turn2 = full[:, turn2_start:]
            logits_turn2, cache = g4jax.forward(turn2, jnp.ones((1, turn2.shape[1]), jnp.int32), weights, cfg, cache)

        atol = 1e-4 if not quant_cache else 5e-2
        np.testing.assert_allclose(np.asarray(logits_turn2), np.asarray(gt_logits)[:, turn2_start:12], atol=atol)

    def test_multiturn_batched_mixed_wrapped_unwrapped_parity(self):
        cfg = dataclasses.replace(
            self.cfgs["dense"],
            num_layers=4,
            attention_types=("local_attention", "local_attention", "local_attention", "global_attention"),
            sliding_window_size=8,
            max_seq_len=32,
            dtype=jnp.float32,
            weight_dtype=jnp.float32,
            quant_cache=False,
        )
        weights = g4jax.Weights.init(random.key(0), cfg)
        p0 = jnp.arange(1, 7, dtype=jnp.int32)[None, :]
        p1 = jnp.arange(21, 23, dtype=jnp.int32)[None, :]
        turn2 = jnp.array([[10, 11, 12], [30, 31, 32]], dtype=jnp.int32)
        full0 = jnp.concatenate([p0, turn2[:1]], axis=1)
        full1 = jnp.concatenate([p1, turn2[1:]], axis=1)

        with jax.sharding.set_mesh(cfg.mesh):
            _, gt0, _ = g4jax.prefill(full0, weights, g4jax.KVCache.init(random.key(0), cfg, 1), cfg)
            _, gt1, _ = g4jax.prefill(full1, weights, g4jax.KVCache.init(random.key(0), cfg, 1), cfg)
            _, _, c0 = g4jax.prefill(p0, weights, g4jax.KVCache.init(random.key(0), cfg, 1), cfg)
            _, _, c1 = g4jax.prefill(p1, weights, g4jax.KVCache.init(random.key(0), cfg, 1), cfg)

            dc = g4jax.KVCache.init(random.key(0), cfg, 2)
            new_k, new_v, new_iters, new_starts = [], [], [], []
            for l, sz in enumerate(dc.sizes):
                it = 2
                s0, s1 = (it - 6) % sz, (it - 2) % sz
                k_buf = np.zeros(dc.k[l].shape, dtype=np.float32)
                v_buf = np.zeros(dc.v[l].shape, dtype=np.float32)
                k0_np, v0_np = np.asarray(c0.k[l])[0], np.asarray(c0.v[l])[0]
                k1_np, v1_np = np.asarray(c1.k[l])[0], np.asarray(c1.v[l])[0]
                for t in range(6):
                    k_buf[0, :, (s0 + t) % sz, :] = k0_np[:, t, :]
                    v_buf[0, :, (s0 + t) % sz, :] = v0_np[:, t, :]
                for t in range(2):
                    k_buf[1, :, (s1 + t) % sz, :] = k1_np[:, t, :]
                    v_buf[1, :, (s1 + t) % sz, :] = v1_np[:, t, :]
                new_k.append(reshard(jnp.asarray(k_buf), jax.typeof(dc.k[l]).sharding.spec))
                new_v.append(reshard(jnp.asarray(v_buf), jax.typeof(dc.v[l]).sharding.spec))
                new_iters.append(reshard(jnp.int32(it), jax.typeof(dc.iters[l]).sharding.spec))
                new_starts.append(reshard(jnp.array([s0, s1], dtype=jnp.int32), jax.typeof(dc.starts[l]).sharding.spec))
            dc = dataclasses.replace(dc, k=new_k, v=new_v, iters=new_iters, starts=new_starts)

            logits_turn2, dc = g4jax.forward(turn2, jnp.ones((2, 3), jnp.int32), weights, cfg, dc)
            next_tok = jnp.array([[13], [33]], dtype=jnp.int32)
            logits_next, _ = g4jax.forward(next_tok, jnp.ones((2, 1), jnp.int32), weights, cfg, dc)
            _, gt0_next, _ = g4jax.prefill(
                jnp.concatenate([full0, next_tok[:1]], axis=1), weights, g4jax.KVCache.init(random.key(0), cfg, 1), cfg
            )
            _, gt1_next, _ = g4jax.prefill(
                jnp.concatenate([full1, next_tok[1:]], axis=1), weights, g4jax.KVCache.init(random.key(0), cfg, 1), cfg
            )

        np.testing.assert_allclose(np.asarray(logits_turn2)[0], np.asarray(gt0)[0, 6:9], atol=1e-4)
        np.testing.assert_allclose(np.asarray(logits_turn2)[1], np.asarray(gt1)[0, 2:5], atol=1e-4)
        np.testing.assert_allclose(np.asarray(logits_next)[0, 0], np.asarray(gt0_next)[0, 9], atol=1e-4)
        np.testing.assert_allclose(np.asarray(logits_next)[1, 0], np.asarray(gt1_next)[0, 5], atol=1e-4)


if __name__ == "__main__":
    absltest.main()
