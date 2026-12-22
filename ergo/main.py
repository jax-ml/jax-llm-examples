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

from argparse import ArgumentParser, BooleanOptionalAction
import dataclasses
from etils import epath

import jax
from jax import random
from jax.experimental.compilation_cache import compilation_cache
from jax.sharding import set_mesh, AxisType, PartitionSpec as P
import numpy as np

from ergo_jax import chkpt_utils as utils
from ergo_jax import model as ergo_jax

if hasattr(jax.config, "jax_partitioning"):
    jax.config.update("jax_partitioning", True)

compilation_cache.set_cache_dir(str(epath.Path("~/.cache/jax_cache").expanduser()))


def encode_input(tokenizer, texts, pad_id: int = ergo_jax.PAD_ID):
    assert isinstance(texts, list)
    inputs = [
        tokenizer.apply_chat_template([{"role": "user", "content": text}], add_generation_prompt=True)
        for text in texts
    ]
    inputs = [getattr(text, "input_ids", text) for text in inputs]
    print(f"Text lengths: {list(map(len, inputs))}")
    max_len = max([len(x) for x in inputs])
    inputs = [(max_len - len(x)) * [pad_id] + x for x in inputs]
    return np.array(inputs, dtype=np.int32)


if __name__ == "__main__":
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
        help="Load int8 quantized MoE/MLP weights (pass --no-quant for bf16).",
    )
    parser.add_argument(
        "--tp",
        type=int,
        default=4,
        help="Tensor-parallel mesh size along axis y.",
    )
    args = parser.parse_args()

    jax.distributed.initialize()
    quant = args.quant

    if args.ckpt_path is not None:
        ckpt_path = epath.Path(args.ckpt_path).expanduser()
    else:
        ckpt_path = epath.Path("~/bucket/ergo_jax/Ergo").expanduser()
        if quant:
            ckpt_path = ckpt_path.parent / f"{ckpt_path.name}-quant"
    tokenizer = ergo_jax.load_tokenizer(ckpt_dir=ckpt_path)

    tp = args.tp
    n_dev = jax.device_count()
    assert n_dev % tp == 0, f"Device count {n_dev} not divisible by tp={tp}"
    mesh = jax.make_mesh(
        (1, tp, n_dev // tp),
        ("x", "y", "z"),
        devices=jax.devices(),
        axis_types=(AxisType.Explicit,) * 3,
    )
    cfg = ergo_jax.load_config(ckpt_path / "config.json", max_seq_len=4096)
    cfg = dataclasses.replace(
        cfg,
        mesh=mesh,
        quant_attn=False,
        quant_moe=quant,
        quant_mlp=quant,
        quant_cache=False,
    )
    weights_formats, _ = ergo_jax.optimal_formats(cfg)
    weights = utils.load_model(ckpt_path, cfg, weights_sharding=weights_formats)
    decode_step = jax.jit(ergo_jax.decode_step, donate_argnames=("cache",))

    input = encode_input(
        tokenizer,
        [
            "Tell me your name",
            "What is the weather like expressed in long prose in Old English",
            "Do you like ice cream, be extremely precise",
        ],
        pad_id=cfg.pad_token_id,
    )

    with set_mesh(cfg.mesh):
        zero_cache = ergo_jax.KVCache.init(random.key(1), cfg, input.shape[0])
        next_tokens, logits, cache = ergo_jax.prefill(input, weights, zero_cache, cfg, pad_id=cfg.pad_token_id)
        idx = input.shape[-1] - 1
        curr_tokens = next_tokens.at[:, idx : idx + 1].get(out_sharding=P(None, None))
        tokens_list = []
        for _ in range(128):
            tokens_list.append(jax.sharding.reshard(curr_tokens, P(None, None)))
            curr_tokens, cache = decode_step(curr_tokens, weights, cache, cfg, pad_id=cfg.pad_token_id)
        tokens = np.concatenate(list(map(np.array, tokens_list)), axis=-1)
    responses = [tokenizer.decode(row) for row in tokens]
    print("Responses:")
    for response in responses:
        print(response)
        print("\n".join(3 * ["-" * 80]))
