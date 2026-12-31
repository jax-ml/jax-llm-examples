# Copyright 2025 The JAX Authors.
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
import importlib.util
from pathlib import Path

from absl.testing import absltest, parameterized
import jax
import jax.numpy as jnp
from jax.sharding import AxisType, PartitionSpec as P, reshard
import numpy as np

try:
    from serving_jax import attention_cache_utils as attn_utils
except ModuleNotFoundError:
    _mod_path = Path(__file__).resolve().parents[1] / "serving_jax" / "attention_cache_utils.py"
    _spec = importlib.util.spec_from_file_location("serving_jax.attention_cache_utils", _mod_path)
    assert _spec is not None and _spec.loader is not None
    attn_utils = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(attn_utils)

jax.config.update("jax_platforms", "cpu")
jax.config.update("jax_num_cpu_devices", 2)


@jax.tree_util.register_dataclass
@dataclasses.dataclass
class _DummyGemmaKVCache:
    k: list[jax.Array]
    v: list[jax.Array]
    iters: list[jax.Array]
    starts: list[jax.Array]
    time_axis: int = dataclasses.field(default=2, metadata=dict(static=True))
    sizes: list[int] = dataclasses.field(default_factory=list, metadata=dict(static=True))
    _first_global_layer_idx: int = dataclasses.field(default=1, metadata=dict(static=True))

    @staticmethod
    def fill_len(iter_val, starts, size):
        return jnp.where(iter_val >= 0, (iter_val - (starts + 1)) % size + 1, 0)

    def global_fill_len(self):
        idx = self._first_global_layer_idx
        return self.fill_len(self.iters[idx], self.starts[idx], self.sizes[idx])


@jax.tree_util.register_dataclass
@dataclasses.dataclass
class _DummyKVCache:
    k: list[jax.Array]
    v: list[jax.Array]
    iter: jax.Array
    starts: jax.Array
    time_axis: int = dataclasses.field(default=2, metadata=dict(static=True))
    size: int = dataclasses.field(default=8, metadata=dict(static=True))

    @property
    def buffers(self):
        return (self.k, self.v)

    def fill_len(self):
        return jnp.where(self.iter >= 0, (self.iter - self.starts) % self.size, 0)


class TestAttentionCacheUtils(parameterized.TestCase):
    def setUp(self):
        self.mesh = jax.make_mesh((1, 1, len(jax.devices())), ("x", "y", "z"), axis_types=(AxisType.Explicit,) * 3)

    @parameterized.named_parameters(
        ("lt_window_uninit", [5, 3], -1, False),
        ("eq_window_uninit", [8, 5], -1, False),
        ("gt_window_uninit", [10, 5], -1, False),
        ("both_gt_window_uninit", [12, 9], -1, False),
        ("gt_window_erase", [10, 5], 3, True),
        ("gt_window_initialized_mid", [10, 5], 5, False),
        ("gt_window_initialized_zero", [10, 5], 0, False),
    )
    def test_gemma_kvcache_insert_iter_bounds_and_ring_alignment(self, actual_lens, init_iter, erase):
        sizes = [8, 32]  # layer 0 local sliding window (8), layer 1 global (32)
        batch_size, kv_heads, head_dim = 2, 2, 4

        with jax.sharding.set_mesh(self.mesh):
            cache = _DummyGemmaKVCache(
                k=[reshard(jnp.zeros((batch_size, kv_heads, sz, head_dim), jnp.float32), P("x", "z", None, None)) for sz in sizes],
                v=[reshard(jnp.zeros((batch_size, kv_heads, sz, head_dim), jnp.float32), P("x", "z", None, None)) for sz in sizes],
                iters=[reshard(jnp.int32(init_iter), P()) for _ in sizes],
                starts=[reshard(jnp.zeros((batch_size,), jnp.int32), P("x")) for _ in sizes],
                sizes=sizes,
                _first_global_layer_idx=1,
            )

            kvs = []
            for req_idx, req_len in enumerate(actual_lens):
                req_k, req_v = [], []
                for sz in sizes:
                    retained = min(req_len, sz)
                    vals = jnp.zeros((kv_heads, sz, head_dim), dtype=jnp.float32)
                    tok_ids = jnp.arange(retained, dtype=jnp.float32) + (req_idx + 1) * 100.0
                    vals = vals.at[:, :retained, :].set(tok_ids[None, :, None])
                    req_k.append(reshard(vals, P("z", None, None)))
                    req_v.append(reshard(-vals, P("z", None, None)))
                kvs.append((req_k, req_v))

            updated = attn_utils.gemma_kvcache_insert_sequences(
                cache,
                kvs,
                [jnp.int32(0), jnp.int32(1)],
                [jnp.int32(l) for l in actual_lens],
                erase=erase,
            )

            for l, sz in enumerate(sizes):
                it = int(updated.iters[l])
                self.assertGreaterEqual(it, 0)
                self.assertLess(it, sz, f"Layer {l} iter={it} out of ring-buffer bounds [0, {sz})")

                starts = np.asarray(updated.starts[l])
                self.assertTrue(
                    np.all((starts >= 0) & (starts < sz)),
                    f"Layer {l} starts={starts.tolist()} out of ring-buffer bounds [0, {sz})",
                )
                fill_lens = np.asarray(_DummyGemmaKVCache.fill_len(updated.iters[l], updated.starts[l], sz))
                k_np = np.asarray(updated.k[l])
                for b, req_len in enumerate(actual_lens):
                    expected_len = min(req_len, sz)
                    self.assertEqual(int(fill_lens[b]), expected_len)
                    phys_indices = [(int(starts[b]) + t) % sz for t in range(expected_len)]
                    expected_vals = np.arange(expected_len, dtype=np.float32) + (b + 1) * 100.0
                    np.testing.assert_allclose(k_np[b, 0, phys_indices, 0], expected_vals)

                # Simulating the next single-token decode write at `it` must NOT overwrite the last prompt token.
                next_k = jax.lax.dynamic_update_slice_in_dim(
                    updated.k[l],
                    reshard(jnp.full((batch_size, kv_heads, 1, head_dim), 999.0, jnp.float32), P("x", "z", None, None)),
                    updated.iters[l],
                    axis=2,
                )
                next_k_np = np.asarray(next_k)
                for b, req_len in enumerate(actual_lens):
                    expected_len = min(req_len, sz)
                    last_prompt_slot = (int(starts[b]) + expected_len - 1) % sz
                    self.assertNotEqual(last_prompt_slot, it)
                    self.assertAlmostEqual(float(next_k_np[b, 0, last_prompt_slot, 0]), (b + 1) * 100.0 + expected_len - 1)
                    self.assertAlmostEqual(float(next_k_np[b, 0, it, 0]), 999.0)

    @parameterized.named_parameters(
        ("full_and_zero_uninit", [8, 0], -1, False),
        ("gt_window_and_zero_uninit", [10, 0], -1, False),
        ("full_and_zero_erase", [8, 0], 3, True),
    )
    def test_gemma_kvcache_insert_zero_len_bounds(self, actual_lens, init_iter, erase):
        sizes = [8, 32]
        batch_size, kv_heads, head_dim = 2, 2, 4
        with jax.sharding.set_mesh(self.mesh):
            cache = _DummyGemmaKVCache(
                k=[reshard(jnp.zeros((batch_size, kv_heads, sz, head_dim), jnp.float32), P("x", "z", None, None)) for sz in sizes],
                v=[reshard(jnp.zeros((batch_size, kv_heads, sz, head_dim), jnp.float32), P("x", "z", None, None)) for sz in sizes],
                iters=[reshard(jnp.int32(init_iter), P()) for _ in sizes],
                starts=[reshard(jnp.zeros((batch_size,), jnp.int32), P("x")) for _ in sizes],
                sizes=sizes,
                _first_global_layer_idx=1,
            )
            kvs = []
            for req_idx, req_len in enumerate(actual_lens):
                req_k, req_v = [], []
                for sz in sizes:
                    retained = min(req_len, sz)
                    vals = jnp.zeros((kv_heads, sz, head_dim), dtype=jnp.float32)
                    if retained > 0:
                        tok_ids = jnp.arange(retained, dtype=jnp.float32) + (req_idx + 1) * 100.0
                        vals = vals.at[:, :retained, :].set(tok_ids[None, :, None])
                    req_k.append(reshard(vals, P("z", None, None)))
                    req_v.append(reshard(-vals, P("z", None, None)))
                kvs.append((req_k, req_v))

            updated = attn_utils.gemma_kvcache_insert_sequences(
                cache,
                kvs,
                [jnp.int32(0), jnp.int32(1)],
                [jnp.int32(l) for l in actual_lens],
                erase=erase,
            )
            for l, sz in enumerate(sizes):
                it = int(updated.iters[l])
                self.assertGreaterEqual(it, 0)
                self.assertLess(it, sz, f"Layer {l} iter={it} out of [0, {sz})")
                starts = np.asarray(updated.starts[l])
                self.assertTrue(
                    np.all((starts >= 0) & (starts < sz)),
                    f"Layer {l} starts={starts.tolist()} out of [0, {sz})",
                )
            self.assertEqual(int(updated.iters[0]), 0)
            np.testing.assert_array_equal(np.asarray(updated.starts[0]), np.array([0, 0], dtype=np.int32))

    @parameterized.named_parameters(
        ("full_and_partial_uninit", [8, 5], -1, False, [0, 3]),
        ("full_and_zero_uninit", [8, 0], -1, False, [0, 0]),
        ("full_and_zero_erase", [8, 0], 3, True, [0, 0]),
    )
    def test_kvcache_insert_iter_and_starts_modulo_on_full_size(
        self, actual_lens, init_iter, erase, expected_starts
    ):
        size, batch_size, kv_heads, head_dim = 8, 2, 2, 4
        with jax.sharding.set_mesh(self.mesh):
            cache = _DummyKVCache(
                k=[reshard(jnp.zeros((batch_size, kv_heads, size, head_dim), jnp.float32), P("x", "z", None, None))],
                v=[reshard(jnp.zeros((batch_size, kv_heads, size, head_dim), jnp.float32), P("x", "z", None, None))],
                iter=reshard(jnp.int32(init_iter), P()),
                starts=reshard(jnp.zeros((batch_size,), jnp.int32), P("x")),
                size=size,
            )
            kv = (
                reshard(jnp.ones((1, kv_heads, size, head_dim), jnp.float32), P(None, "z", None, None)),
                reshard(jnp.ones((1, kv_heads, size, head_dim), jnp.float32), P(None, "z", None, None)),
            )
            updated = attn_utils.kvcache_insert_sequences(
                cache,
                [kv, kv],
                [jnp.int32(0), jnp.int32(1)],
                [jnp.int32(l) for l in actual_lens],
                erase=erase,
            )
            it = int(updated.iter)
            starts = np.asarray(updated.starts)
            self.assertGreaterEqual(it, 0)
            self.assertLess(it, size)
            self.assertEqual(it, 0)
            self.assertTrue(
                np.all((starts >= 0) & (starts < size)),
                f"starts={starts.tolist()} out of [0, {size})",
            )
            np.testing.assert_array_equal(starts, np.array(expected_starts, dtype=np.int32))


if __name__ == "__main__":
    absltest.main()
