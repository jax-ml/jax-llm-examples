#!/usr/bin/env python3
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

"""Prefill and decode performance benchmark for Amazon Ergo."""

from argparse import ArgumentParser, BooleanOptionalAction
import dataclasses
from functools import partial
import json
import math
import time

from etils import epath
import jax
from jax import random
from jax.experimental.compilation_cache import compilation_cache
import jax.numpy as jnp
from jax.sharding import AxisType, NamedSharding, PartitionSpec as P, reshard, set_mesh
import numpy as np

if hasattr(jax.config, "jax_partitioning"):
    jax.config.update("jax_partitioning", True)

compilation_cache.set_cache_dir(str(epath.Path("~/.cache/jax_cache").expanduser()))

from ergo_jax import chkpt_utils as utils
from ergo_jax import hf_configs
from ergo_jax import model as ergo_jax


def _parse_int_list(val: str) -> list[int]:
    items = [int(x.strip()) for x in val.split(",") if x.strip()]
    if not items or any(x <= 0 for x in items):
        raise ValueError(f"Expected comma-separated positive integers, got: {val!r}")
    return items


def _log(msg: str = ""):
    if jax.process_index() == 0:
        print(msg, flush=True)


def _make_prefill_fn(cfg: ergo_jax.Config, batch_size: int):
    cache_shardings = ergo_jax.KVCache.shardings(cfg, batch_size)
    next_tok_sharding = NamedSharding(cfg.mesh, P(ergo_jax.BATCH_AXIS_NAME, None))

    @partial(jax.jit, donate_argnums=(3,), out_shardings=(next_tok_sharding, cache_shardings))
    def _prefill(prompt, prompt_segment_ids, weights, cache):
        logits, cache = ergo_jax.forward(prompt, prompt_segment_ids, weights, cfg, cache)
        return jnp.argmax(logits, axis=-1), cache

    return _prefill


def _bench_case(
    weights: ergo_jax.Weights,
    cfg: ergo_jax.Config,
    batch_size: int,
    prefill_len: int,
    decode_lens: list[int],
    warmup_prefill: int,
    prefill_iters: int,
    warmup_decode: int,
) -> list[dict]:
    l2p = lambda *logical: ergo_jax.logical_to_physical(logical, cfg.rules)
    pad_to = 2 ** math.ceil(math.log2(max(prefill_len, 1)))

    # avoid pad/eos/bos ids (0, 1, 2) so all prompt tokens are active
    rng = np.random.default_rng(0)
    raw_tokens = rng.integers(3, cfg.vocab_size, size=(batch_size, prefill_len), dtype=np.int32)
    prompt, prompt_segment_ids = ergo_jax.prepare_chunk(raw_tokens, pad_to=pad_to, pad_id=cfg.pad_token_id)
    prompt = reshard(prompt, l2p("batch", "sequence"))
    prompt_segment_ids = reshard(prompt_segment_ids, l2p("batch", "sequence"))
    jax.block_until_ready((prompt, prompt_segment_ids))

    prefill_fn = _make_prefill_fn(cfg, batch_size)

    # prefill warmup (to trigger JIT compilation)
    for _ in range(warmup_prefill):
        cache = ergo_jax.KVCache.init(random.key(0), cfg, batch_size)
        next_tokens, cache = prefill_fn(prompt, prompt_segment_ids, weights, cache)
        jax.block_until_ready((next_tokens, cache))
        del next_tokens, cache

    # timed prefill runs, keep the last cache/tokens for decode
    prefill_times = []
    cache = None
    next_tokens = None
    for _ in range(prefill_iters):
        del next_tokens, cache
        cache = ergo_jax.KVCache.init(random.key(0), cfg, batch_size)
        jax.block_until_ready(cache)
        t0 = time.perf_counter()
        next_tokens, cache = prefill_fn(prompt, prompt_segment_ids, weights, cache)
        jax.block_until_ready((next_tokens, cache))
        prefill_times.append(time.perf_counter() - t0)

    prefill_s = sum(prefill_times) / len(prefill_times)
    prefill_min_s = min(prefill_times)
    prefill_tok_s = (batch_size * prefill_len) / prefill_s

    curr_tokens = next_tokens.at[:, prefill_len - 1 : prefill_len].get(out_sharding=P(None, None))
    del next_tokens

    # decode warmup (triggers JIT compilation for this batch size)
    for _ in range(warmup_decode):
        curr_tokens, cache = ergo_jax.decode_step(curr_tokens, weights, cache, cfg, pad_id=cfg.pad_token_id)
    jax.block_until_ready((curr_tokens, cache))

    # timed decode run, recording stats at each requested decode length milestone
    sorted_decode_lens = sorted(decode_lens)
    max_decode = sorted_decode_lens[-1]
    milestones = set(sorted_decode_lens)
    results = []

    t0 = time.perf_counter()
    for step in range(1, max_decode + 1):
        curr_tokens, cache = ergo_jax.decode_step(curr_tokens, weights, cache, cfg, pad_id=cfg.pad_token_id)
        if step in milestones:
            jax.block_until_ready(curr_tokens)
            decode_s = time.perf_counter() - t0
            results.append(
                dict(
                    batch_size=batch_size,
                    prefill_len=prefill_len,
                    decode_len=step,
                    prefill_ms=prefill_s * 1e3,
                    prefill_min_ms=prefill_min_s * 1e3,
                    prefill_tok_s=prefill_tok_s,
                    decode_ms=decode_s * 1e3,
                    decode_ms_per_tok=(decode_s * 1e3) / step,
                    decode_tok_s=(batch_size * step) / decode_s,
                )
            )

    del curr_tokens, cache
    return results


def _format_row(r: dict) -> str:
    return (
        f"{r['batch_size']:>5d}  {r['prefill_len']:>7d}  {r['decode_len']:>6d}  "
        f"{r['prefill_ms']:>10.2f}  {r['prefill_tok_s']:>11.1f}  "
        f"{r['decode_ms']:>10.2f}  {r['decode_ms_per_tok']:>8.2f}  {r['decode_tok_s']:>10.1f}"
    )


def main():
    parser = ArgumentParser(description="Benchmark Amazon Ergo prefill and decode performance.")
    parser.add_argument(
        "--ckpt-path",
        type=str,
        default=None,
        help="Path to JAX Ergo checkpoint (local or gs://).",
    )
    parser.add_argument(
        "--random-weights",
        action="store_true",
        help="Initialize random weights from the default Ergo config instead of loading a checkpoint.",
    )
    parser.add_argument(
        "--quant",
        action=BooleanOptionalAction,
        default=True,
        help="Use int8 quantized MoE/MLP weights (pass --no-quant for bf16).",
    )
    parser.add_argument("--quant-cache", action="store_true", help="Use int8 quantized KV cache.")
    parser.add_argument("--dp", type=int, default=1, help="Data/batch-parallel mesh size along axis x.")
    parser.add_argument("--tp", type=int, default=4, help="Tensor-parallel mesh size along axis y.")
    parser.add_argument(
        "--batch-sizes",
        type=_parse_int_list,
        default=[1, 4, 16],
        help="Comma-separated batch sizes to benchmark (default: 1,4,16).",
    )
    parser.add_argument(
        "--prefill-lens",
        type=_parse_int_list,
        default=[128, 1024, 4096],
        help="Comma-separated prefill lengths in tokens (default: 128,1024,4096).",
    )
    parser.add_argument(
        "--decode-lens",
        type=_parse_int_list,
        default=[32, 128],
        help="Comma-separated decode lengths in tokens (default: 32,128).",
    )
    parser.add_argument("--warmup-prefill", type=int, default=1, help="Warmup prefill iterations per shape.")
    parser.add_argument("--prefill-iters", type=int, default=3, help="Timed prefill iterations per shape.")
    parser.add_argument("--warmup-decode", type=int, default=2, help="Warmup decode steps before timing.")
    args = parser.parse_args()

    jax.distributed.initialize()

    assert args.prefill_iters >= 1, "--prefill-iters must be >= 1"
    n_dev = jax.device_count()
    assert n_dev % (args.dp * args.tp) == 0, f"Device count {n_dev} not divisible by dp*tp={args.dp * args.tp}"
    for b in args.batch_sizes:
        assert b % args.dp == 0, f"Batch size {b} must be divisible by dp={args.dp}"

    ep = n_dev // (args.dp * args.tp)
    mesh = jax.make_mesh(
        (args.dp, args.tp, ep),
        ("x", "y", "z"),
        devices=jax.devices(),
        axis_types=(AxisType.Explicit,) * 3,
    )

    max_needed = max(args.prefill_lens) + max(args.decode_lens) + args.warmup_decode + 1
    max_seq_len = 2 ** math.ceil(math.log2(max_needed))

    if args.random_weights:
        cfg = ergo_jax.hf_to_jax_config(json.loads(hf_configs.ERGO_CONFIG_JSON), max_seq_len=max_seq_len)
        ckpt_path = None
    else:
        if args.ckpt_path is not None:
            ckpt_path = epath.Path(args.ckpt_path).expanduser()
        else:
            ckpt_path = epath.Path("~/bucket/ergo_jax/Ergo").expanduser()
            if args.quant:
                ckpt_path = ckpt_path.parent / f"{ckpt_path.name}-quant"
        cfg = ergo_jax.load_config(ckpt_path / "config.json", max_seq_len=max_seq_len)

    cfg = dataclasses.replace(
        cfg,
        mesh=mesh,
        quant_attn=False,
        quant_moe=args.quant,
        quant_mlp=args.quant,
        quant_cache=args.quant_cache,
        sample_temp=0.0,
    )

    _log(
        f"Ergo perf benchmark: devices={n_dev} mesh=({args.dp}, {args.tp}, {ep}) "
        f"quant={args.quant} quant_cache={args.quant_cache} max_seq_len={max_seq_len}"
    )

    t_load = time.perf_counter()
    if args.random_weights:
        _log("Initializing random weights...")
        weights = ergo_jax.Weights.init(random.key(0), cfg)
    else:
        _log(f"Loading weights from {ckpt_path}...")
        weights_formats, _ = ergo_jax.optimal_formats(cfg, batch_size=max(args.batch_sizes))
        weights = utils.load_model(ckpt_path, cfg, weights_sharding=weights_formats)
    jax.block_until_ready(weights)
    _log(f"Weights ready in {time.perf_counter() - t_load:.1f}s\n")

    header = (
        f"{'batch':>5}  {'prefill':>7}  {'decode':>6}  "
        f"{'prefill_ms':>10}  {'pref_tok/s':>11}  "
        f"{'decode_ms':>10}  {'ms/tok':>8}  {'dec_tok/s':>10}"
    )
    sep = "-" * len(header)
    _log(header)
    _log(sep)

    all_results = []
    with set_mesh(cfg.mesh):
        for batch_size in args.batch_sizes:
            for prefill_len in args.prefill_lens:
                rows = _bench_case(
                    weights=weights,
                    cfg=cfg,
                    batch_size=batch_size,
                    prefill_len=prefill_len,
                    decode_lens=args.decode_lens,
                    warmup_prefill=args.warmup_prefill,
                    prefill_iters=args.prefill_iters,
                    warmup_decode=args.warmup_decode,
                )
                for r in rows:
                    _log(_format_row(r))
                all_results.extend(rows)

    _log(sep)


if __name__ == "__main__":
    main()
