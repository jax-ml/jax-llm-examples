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

"""Needle-in-a-haystack decode evaluation for Amazon Ergo."""

from argparse import ArgumentParser, BooleanOptionalAction
import dataclasses

from etils import epath
import jax
from jax import random
from jax.sharding import AxisType, PartitionSpec as P, set_mesh
import numpy as np

if hasattr(jax.config, "jax_partitioning"):
    jax.config.update("jax_partitioning", True)

from ergo_jax import chkpt_utils as utils
from ergo_jax import model as ergo_jax

# repeated many times to construct a ~4k tokens of text for prefill
_FILLER_PARAGRAPH = (
    "The archival log records routine sensor calibrations across northern meteorological stations. "
    "Barometric pressure remained steady at 1013 hPa while anemometers reported light westerly winds. "
    "Technicians verified telemetry checksums, replaced aging desiccant cartridges, and noted clear skies "
    "throughout the observation interval without any instrument anomalies.\n\n"
)


def build_needle_prompt(tokenizer, target_tokens: int, needle: str, depth: float = 0.5) -> tuple[np.ndarray, int]:
    """Builds a chat-formatted needle-in-a-haystack prompt of roughly `target_tokens` with the `needle` placed at `depth`."""
    question = (
        "What is the secret passkey mentioned in the text above? "
        "Reply with ONLY the exact passkey and nothing else."
    )
    needle_sentence = f"IMPORTANT RECORD: The secret passkey for the vault is {needle}.\n\n"

    def _render(n_before: int, n_after: int) -> list[int]:
        context = (_FILLER_PARAGRAPH * n_before) + needle_sentence + (_FILLER_PARAGRAPH * n_after)
        user_msg = f"{context}\n{question}"
        ids = tokenizer.apply_chat_template(
            [{"role": "user", "content": user_msg}],
            add_generation_prompt=True,
        )
        return list(getattr(ids, "input_ids", ids))

    base_len = len(_render(0, 0))
    para_len = max(len(_render(1, 0)) - base_len, 1)
    total_paras = max(1, (target_tokens - base_len) // para_len)
    n_before = max(0, min(total_paras, round(total_paras * depth)))
    n_after = total_paras - n_before
    token_ids = _render(n_before, n_after)
    while len(token_ids) > target_tokens and (n_before > 0 or n_after > 0):
        if n_after > 0:
            n_after -= 1
        else:
            n_before -= 1
        token_ids = _render(n_before, n_after)
    return np.array([token_ids], dtype=np.int32), len(token_ids)


def main():
    parser = ArgumentParser()
    parser.add_argument(
        "--ckpt-path",
        type=str,
        default=None,
        help="Path to JAX Ergo checkpoint (local or gs://).",
    )
    parser.add_argument(
        "--quant",
        action=BooleanOptionalAction,
        default=True,
        help="Use int8 quantized MoE/MLP weights (pass --no-quant for bf16).",
    )
    parser.add_argument("--quant-cache", action="store_true", help="Use int8 quantized KV cache.")
    parser.add_argument("--prefill-tokens", type=int, default=4096, help="Target prefill length in tokens.")
    parser.add_argument("--needle-depth", type=float, default=0.5, help="Relative depth (0..1) to place the needle.")
    parser.add_argument("--needle", type=str, default="ALBATROSS-7392-COBALT", help="Secret passkey to retrieve.")
    parser.add_argument("--max-new-tokens", type=int, default=256, help="Number of decode tokens to generate.")
    parser.add_argument("--tp", type=int, default=4, help="Tensor-parallel mesh size along axis y.")
    args = parser.parse_args()

    # requires multi-host setup
    jax.distributed.initialize()

    if args.ckpt_path is not None:
        ckpt_path = epath.Path(args.ckpt_path).expanduser()
    else:
        ckpt_path = epath.Path("~/bucket/ergo_jax/Ergo").expanduser()
        if args.quant:
            ckpt_path = ckpt_path.parent / f"{ckpt_path.name}-quant"
    tokenizer = ergo_jax.load_tokenizer(ckpt_dir=ckpt_path)
    config_path = ckpt_path / "config.json"

    n_dev = jax.device_count()
    assert n_dev % args.tp == 0, f"Device count {n_dev} not divisible by tp={args.tp}"
    mesh = jax.make_mesh(
        (1, args.tp, n_dev // args.tp), ("x", "y", "z"), devices=jax.devices(), axis_types=(AxisType.Explicit,) * 3
    )

    input_ids, actual_len = build_needle_prompt(tokenizer, args.prefill_tokens, args.needle, depth=args.needle_depth)
    max_seq_len = 2 ** int(np.ceil(np.log2(actual_len + args.max_new_tokens + 64)))
    cfg = ergo_jax.load_config(config_path, max_seq_len=max_seq_len)
    cfg = dataclasses.replace(
        cfg,
        mesh=mesh,
        quant_attn=False,
        quant_moe=args.quant,
        quant_mlp=args.quant,
        quant_cache=args.quant_cache,
        sample_temp=0.0,
    )

    print(
        f"Loading weights from {ckpt_path} "
        f"(quant={args.quant}, quant_cache={args.quant_cache}, devices={n_dev}, tp={args.tp})"
    )
    print(f"Prompt length: {actual_len} tokens, needle={args.needle!r} at depth={args.needle_depth}")

    weights_formats, _ = ergo_jax.optimal_formats(cfg)
    weights = utils.load_model(ckpt_path, cfg, weights_sharding=weights_formats)
    decode_step = jax.jit(ergo_jax.decode_step, donate_argnames=("cache",))

    with set_mesh(cfg.mesh):
        cache = ergo_jax.KVCache.init(random.key(0), cfg, input_ids.shape[0])
        next_tokens, _, cache = ergo_jax.prefill(input_ids, weights, cache, cfg, pad_id=cfg.pad_token_id)
        idx = input_ids.shape[-1] - 1
        curr_tokens = next_tokens.at[:, idx : idx + 1].get(out_sharding=P(None, None))

        eos_ids = {cfg.eos_token_id}
        if tokenizer.eos_token_id is not None:
            eos_ids.add(tokenizer.eos_token_id)
        generated = []
        for _ in range(args.max_new_tokens):
            tok = jax.sharding.reshard(curr_tokens, P(None, None))
            generated.append(int(np.array(tok)[0, 0]))
            if generated[-1] in eos_ids:
                break
            curr_tokens, cache = decode_step(curr_tokens, weights, cache, cfg, pad_id=cfg.pad_token_id)

    decoded = tokenizer.decode(generated, skip_special_tokens=True)
    print(f"Decoded response: {decoded!r}")
    assert args.needle in decoded, f"Needle eval FAILED: expected {args.needle!r} in {decoded!r}"
    print("Needle eval PASSED")


if __name__ == "__main__":
    main()
