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

from argparse import ArgumentParser, BooleanOptionalAction
import dataclasses
from pathlib import Path
import sys

import jax
from jax.sharding import AxisType


def main(
    source_path: str | Path | None,
    dest_path: str | Path,
    quant: bool = True,
    hf_repo: str | None = None,
    stream_cache_dir: str | Path = "/tmp/ergo_hf_stream",
):
    try:
        from ergo_jax import chkpt_utils as utils
        from ergo_jax.model import ShardingRules, load_config
    except ImportError:
        sys.path.append(str(Path(__file__).parents[1].absolute()))
        from ergo_jax import chkpt_utils as utils
        from ergo_jax.model import ShardingRules, load_config

    if hf_repo is not None:
        from huggingface_hub import hf_hub_download

        cache_dir = Path(stream_cache_dir).expanduser()
        cache_dir.mkdir(parents=True, exist_ok=True)
        config_path = Path(hf_hub_download(repo_id=hf_repo, filename="config.json", local_dir=cache_dir))
    else:
        config_path = Path(source_path).expanduser() / "config.json"

    cfg = load_config(config_path)
    rules = ShardingRules(*(None for _ in dataclasses.fields(ShardingRules)))  # fully replicated
    cfg = dataclasses.replace(
        cfg,
        mesh=jax.make_mesh((1,), ("x",), axis_types=(AxisType.Explicit,)),
        rules=rules,
        quant_mlp=quant,
        quant_attn=False,
        quant_moe=quant,
    )

    utils.convert_hf_checkpoint(
        dest_path=dest_path,
        cfg=cfg,
        root_path=source_path,
        hf_repo=hf_repo,
        stream_cache_dir=stream_cache_dir,
    )


if __name__ == "__main__":
    parser = ArgumentParser()
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--source-path", help="Local HF Ergo model directory with *.safetensors files.")
    src.add_argument(
        "--hf-repo",
        help="HF repo id (e.g. Amazon-FMR/Ergo or Amazon-FMR/Ergo-bf16) to stream shard-by-shard without pre-downloading.",
    )
    parser.add_argument("--dest-path", required=True, help="Output JAX checkpoint directory (local or gs://).")
    parser.add_argument(
        "--quant",
        action=BooleanOptionalAction,
        default=True,
        help="Quantize MoE and MLP weights to int8 during conversion (pass --no-quant for bf16).",
    )
    parser.add_argument(
        "--stream-cache-dir",
        default="/tmp/ergo_hf_stream",
        help="Temporary directory for shard-by-shard downloads when using --hf-repo.",
    )
    args = parser.parse_args()
    main(
        source_path=args.source_path,
        dest_path=args.dest_path,
        quant=args.quant,
        hf_repo=args.hf_repo,
        stream_cache_dir=args.stream_cache_dir,
    )
