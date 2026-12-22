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

"""Checkpoint conversion and int8 quantization utilities for Amazon Ergo."""

from concurrent.futures import ThreadPoolExecutor
import dataclasses
import gc
import json
import os
from pathlib import Path
import re

from etils import epath
from huggingface_hub import hf_hub_download
import jax
from jax import numpy as jnp
from safetensors import safe_open
import torch
from tqdm import tqdm

from . import model as ergo_jax


# OCP MXFP4 (E2M1) lookup table for 4-bit unsigned indices 0..15
_FP4_E2M1_LUT = torch.tensor(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=torch.float32,
)


def dequantize_mxfp4(packed_u8: torch.Tensor, scales_e8m0: torch.Tensor, dtype=torch.bfloat16) -> torch.Tensor:
    assert packed_u8.dtype == torch.uint8
    assert scales_e8m0.dtype == torch.uint8
    # packed_u8: (..., out_dim, in_dim // 2) -> (..., out_dim, in_dim // 32, 16)
    blocks = packed_u8.reshape(*packed_u8.shape[:-1], packed_u8.shape[-1] // 16, 16).to(torch.int64)
    lo = _FP4_E2M1_LUT[blocks & 0x0F]
    hi = _FP4_E2M1_LUT[(blocks >> 4) & 0x0F]
    vals = torch.stack([lo, hi], dim=-1).reshape(*blocks.shape[:-1], 32)
    scales = torch.exp2(scales_e8m0.to(torch.float32) - 127.0)[..., None]
    return (vals * scales).reshape(*packed_u8.shape[:-1], packed_u8.shape[-1] * 2).to(dtype)


def dequantize_mxfp8(weight_fp8: torch.Tensor, scales_e8m0: torch.Tensor, dtype=torch.bfloat16) -> torch.Tensor:
    assert scales_e8m0.dtype == torch.uint8
    vals = weight_fp8.to(torch.float32).reshape(*weight_fp8.shape[:-1], weight_fp8.shape[-1] // 32, 32)
    scales = torch.exp2(scales_e8m0.to(torch.float32) - 127.0)[..., None]
    return (vals * scales).reshape(weight_fp8.shape).to(dtype)


is_leaf = lambda x: isinstance(x, ergo_jax.ArrayInfo)


def t2j(x: torch.Tensor) -> jax.Array:
    prev_level = os.environ.get("TF_CPP_MIN_LOG_LEVEL", None)
    os.environ["TF_CPP_MIN_LOG_LEVEL"] = "9"
    try:
        return jnp.from_dlpack(x.detach().contiguous())
    finally:
        if prev_level is not None:
            os.environ["TF_CPP_MIN_LOG_LEVEL"] = prev_level
        else:
            os.environ.pop("TF_CPP_MIN_LOG_LEVEL", None)


def _index_to_str(x) -> str:
    for field in ["name", "idx", "key"]:
        if hasattr(x, field):
            return str(getattr(x, field))
    raise ValueError(f"Unsupported key type: {x}")


def _normalize_hf_params(torch_params: dict[str, torch.Tensor], cfg: ergo_jax.Config) -> dict[str, torch.Tensor]:
    """Normalizes raw Amazon-FMR/Ergo safetensors or ErgoForCausalLM state_dict into unified keys.

    Dequantizes MXFP4/MXFP8 routed experts to bfloat16 and splits fused qkv_proj into q/k/v.
    """
    params = dict(torch_params)

    # 1) dequantize MXFP4 / MXFP8 routed experts if scale tensors are present
    scale_keys = [k for k in list(params.keys()) if k.endswith("_proj_scale")]
    for sk in scale_keys:
        wk = sk[: -len("_scale")]
        if wk not in params:
            continue
        w = params[wk]
        s = params.pop(sk)
        if w.dtype == torch.uint8:
            # MXFP4 stored transposed as (E, out, in // 2) -> dequantize -> transpose to (E, in, out)
            w = dequantize_mxfp4(w, s, dtype=torch.bfloat16).transpose(-1, -2).contiguous()
        else:
            # MXFP8 stored transposed as (E, out, in) -> dequantize -> transpose to (E, in, out)
            w = dequantize_mxfp8(w, s, dtype=torch.bfloat16).transpose(-1, -2).contiguous()
        params[wk] = w

    # 2) rename raw Amazon-FMR/Ergo safetensors keys to ErgoForCausalLM naming
    renames = [
        (r"^tok_embeddings\.", "model.embed_tokens."),
        (r"^norm\.", "model.norm."),
        (r"^output\.", "lm_head."),
        (r"^layers\.", "model.layers."),
        (r"\.attention_norm\.", ".input_layernorm."),
        (r"\.post_attention_norm\.", ".post_attention_layernorm."),
        (r"\.ffn_norm\.", ".pre_feedforward_layernorm."),
        (r"\.post_ffn_norm\.", ".post_feedforward_layernorm."),
        (r"\.post_attention_residual\.scale$", ".attention_residual_gate.weight"),
        (r"\.post_ffn_residual\.scale$", ".feedforward_residual_gate.weight"),
        (r"\.attention\.wqkv\.", ".self_attn.qkv_proj."),
        (r"\.attention\.wo\.", ".self_attn.o_proj."),
        (r"\.attention\.q_norm\.", ".self_attn.q_norm."),
        (r"\.attention\.k_norm\.", ".self_attn.k_norm."),
        (r"\.feed_forward\.up\.", ".mlp.up_proj."),
        (r"\.feed_forward\.down\.", ".mlp.down_proj."),
        (r"\.feed_forward\.router_bias$", ".mlp.gate.e_score_correction_bias"),
        (r"\.feed_forward\.up_proj$", ".mlp.experts.up_proj"),
        (r"\.feed_forward\.down_proj$", ".mlp.experts.down_proj"),
        (r"\.feed_forward\.expert_output_norm\.scale$", ".mlp.experts.post_expert_norm.weight"),
        (r"\.feed_forward\.shared_expert_output_norm\.scale$", ".mlp.shared_experts.norm.weight"),
    ]
    transpose_renames = [
        (r"\.feed_forward\.gate_kernel$", ".mlp.gate.linear.weight"),
        (r"\.feed_forward\.shared_up_proj$", ".mlp.shared_experts.up_proj.weight"),
        (r"\.feed_forward\.shared_down_proj$", ".mlp.shared_experts.down_proj.weight"),
    ]

    normalized = {}
    for key, val in params.items():
        new_key = key
        needs_transpose = False
        for pat, repl in renames:
            new_key = re.sub(pat, repl, new_key)
        for pat, repl in transpose_renames:
            if re.search(pat, new_key):
                new_key = re.sub(pat, repl, new_key)
                needs_transpose = True
        if needs_transpose:
            val = val.T.contiguous()
        normalized[new_key] = val

    # 3) split fused qkv_proj.weight into q_proj.weight, k_proj.weight, v_proj.weight
    q_size = cfg.q_heads * cfg.head_dim
    kv_size = cfg.kv_heads * cfg.head_dim
    for key in [k for k in list(normalized.keys()) if k.endswith(".self_attn.qkv_proj.weight")]:
        w_qkv = normalized.pop(key)
        assert w_qkv.shape == (q_size + 2 * kv_size, cfg.embed), f"Unexpected qkv_proj shape {w_qkv.shape}"
        q_w, k_w, v_w = torch.split(w_qkv, [q_size, kv_size, kv_size], dim=0)
        prefix = key[: -len("qkv_proj.weight")]
        normalized[prefix + "q_proj.weight"] = q_w
        normalized[prefix + "k_proj.weight"] = k_w
        normalized[prefix + "v_proj.weight"] = v_w

    return normalized


def convert_weight(key: str, value: torch.Tensor, cfg: ergo_jax.Config) -> jax.Array:
    value = value.detach()
    # attention
    if re.search(r"self_attn\.q_proj\.weight$", key):
        assert value.shape == (cfg.q_heads * cfg.head_dim, cfg.embed)
        return t2j(value.T.reshape(cfg.embed, cfg.q_heads, cfg.head_dim)).astype(cfg.weight_dtype)
    elif re.search(r"self_attn\.[kv]_proj\.weight$", key):
        assert value.shape == (cfg.kv_heads * cfg.head_dim, cfg.embed)
        return t2j(value.T.reshape(cfg.embed, cfg.kv_heads, cfg.head_dim)).astype(cfg.weight_dtype)
    elif re.search(r"self_attn\.o_proj\.weight$", key):
        assert value.shape == (cfg.embed, cfg.q_heads * cfg.head_dim)
        return t2j(value.T.reshape(cfg.q_heads, cfg.head_dim, cfg.embed)).astype(cfg.weight_dtype)
    elif re.search(r"self_attn\.[qk]_norm\.weight$", key):
        assert value.shape == (cfg.head_dim,)
        return t2j(value).astype(jnp.float32)

    # dense MLP
    elif re.search(r"\.mlp\.up_proj\.weight$", key):
        assert value.shape == (cfg.first_dense_intermediate_size, cfg.embed)
        return t2j(value.T).astype(cfg.weight_dtype)
    elif re.search(r"\.mlp\.down_proj\.weight$", key):
        assert value.shape == (cfg.embed, cfg.first_dense_intermediate_size)
        return t2j(value.T).astype(cfg.weight_dtype)

    # the shared expert (Ergo has an unconditional shared expert alongside the routed ones)
    elif re.search(r"\.mlp\.shared_experts\.up_proj\.weight$", key):
        assert value.shape == (cfg.shared_ffw_size, cfg.embed)
        return t2j(value.T).astype(cfg.weight_dtype)
    elif re.search(r"\.mlp\.shared_experts\.down_proj\.weight$", key):
        assert value.shape == (cfg.embed, cfg.shared_ffw_size)
        return t2j(value.T).astype(cfg.weight_dtype)
    elif re.search(r"\.mlp\.shared_experts\.norm\.weight$", key):
        assert value.shape == (cfg.embed,)
        return t2j(value).astype(jnp.float32)

    # MoE router & the routed experts
    elif re.search(r"\.mlp\.gate\.linear\.weight$", key):
        assert value.shape == (cfg.moe_num_experts, cfg.embed)
        return t2j(value.T).astype(jnp.float32)
    elif re.search(r"\.mlp\.gate\.e_score_correction_bias$", key):
        assert value.shape == (cfg.moe_num_experts,)
        return t2j(value).astype(jnp.float32)
    elif re.search(r"\.mlp\.experts\.up_proj$", key):
        assert value.shape == (cfg.moe_num_experts, cfg.embed, cfg.moe_ffw_size)
        return t2j(value).astype(cfg.weight_dtype)
    elif re.search(r"\.mlp\.experts\.down_proj$", key):
        assert value.shape == (cfg.moe_num_experts, cfg.moe_ffw_size, cfg.embed)
        return t2j(value).astype(cfg.weight_dtype)
    elif re.search(r"\.mlp\.experts\.post_expert_norm\.weight$", key):
        assert value.shape == (cfg.moe_num_experts, cfg.embed)
        return t2j(value).astype(jnp.float32)

    # layer norms & residual gates (note: all FP32)
    elif re.search(
        r"(input_layernorm|post_attention_layernorm|pre_feedforward_layernorm|post_feedforward_layernorm|attention_residual_gate|feedforward_residual_gate)\.weight$",
        key,
    ):
        assert value.shape == (cfg.embed,)
        return t2j(value).astype(jnp.float32)

    # top-level weights
    elif re.search(r"embed_tokens\.weight$", key):
        assert value.shape == (cfg.vocab_size, cfg.embed)
        return t2j(value).astype(jnp.float32)
    elif re.search(r"(^model\.|^)norm\.weight$", key):
        assert value.shape == (cfg.embed,)
        return t2j(value).astype(jnp.float32)
    elif re.search(r"lm_head\.weight$", key):
        assert value.shape == (cfg.vocab_size, cfg.embed)
        return t2j(value.T).astype(cfg.weight_dtype)

    raise ValueError(f"Unknown weight key: {key}")


_WEIGHT_MAP = {
    # top-level
    r"embedding": r".*embed_tokens\.weight$",
    r"gamma_final": r"^(model\.)?norm\.weight$",
    r"lm_head": r".*lm_head\.weight$",
    # attention
    r"layers\.([0-9]+)\.attn\.q$": r".*layers\.\1\.self_attn\.q_proj\.weight$",
    r"layers\.([0-9]+)\.attn\.k$": r".*layers\.\1\.self_attn\.k_proj\.weight$",
    r"layers\.([0-9]+)\.attn\.v$": r".*layers\.\1\.self_attn\.v_proj\.weight$",
    r"layers\.([0-9]+)\.attn\.o$": r".*layers\.\1\.self_attn\.o_proj\.weight$",
    r"layers\.([0-9]+)\.attn\.q_gamma$": r".*layers\.\1\.self_attn\.q_norm\.weight$",
    r"layers\.([0-9]+)\.attn\.k_gamma$": r".*layers\.\1\.self_attn\.k_norm\.weight$",
    # dense MLP
    r"layers\.([0-9]+)\.mlp\.w_up$": r".*layers\.\1\.mlp\.up_proj\.weight$",
    r"layers\.([0-9]+)\.mlp\.w_down$": r".*layers\.\1\.mlp\.down_proj\.weight$",
    # MoE
    r"layers\.([0-9]+)\.moe\.w_router$": r".*layers\.\1\.mlp\.gate\.linear\.weight$",
    r"layers\.([0-9]+)\.moe\.router_bias$": r".*layers\.\1\.mlp\.gate\.e_score_correction_bias$",
    r"layers\.([0-9]+)\.moe\.we_up$": r".*layers\.\1\.mlp\.experts\.up_proj$",
    r"layers\.([0-9]+)\.moe\.we_down$": r".*layers\.\1\.mlp\.experts\.down_proj$",
    r"layers\.([0-9]+)\.moe\.post_expert_norm$": r".*layers\.\1\.mlp\.experts\.post_expert_norm\.weight$",
    r"layers\.([0-9]+)\.moe\.shared_expert\.w_up$": r".*layers\.\1\.mlp\.shared_experts\.up_proj\.weight$",
    r"layers\.([0-9]+)\.moe\.shared_expert\.w_down$": r".*layers\.\1\.mlp\.shared_experts\.down_proj\.weight$",
    r"layers\.([0-9]+)\.moe\.shared_expert\.norm_gamma$": r".*layers\.\1\.mlp\.shared_experts\.norm\.weight$",
    # layer norms & residual gates
    r"layers\.([0-9]+)\.input_layernorm_gamma$": r".*layers\.\1\.input_layernorm\.weight$",
    r"layers\.([0-9]+)\.post_attention_layernorm_gamma$": r".*layers\.\1\.post_attention_layernorm\.weight$",
    r"layers\.([0-9]+)\.attn_residual_gate$": r".*layers\.\1\.attention_residual_gate\.weight$",
    r"layers\.([0-9]+)\.pre_feedforward_layernorm_gamma$": r".*layers\.\1\.pre_feedforward_layernorm\.weight$",
    r"layers\.([0-9]+)\.post_feedforward_layernorm_gamma$": r".*layers\.\1\.post_feedforward_layernorm\.weight$",
    r"layers\.([0-9]+)\.ffw_residual_gate$": r".*layers\.\1\.feedforward_residual_gate\.weight$",
}


def _jax_key_to_hf_pattern(jax_key: str) -> str:
    for pat, repl in _WEIGHT_MAP.items():
        if re.fullmatch(pat, jax_key):
            return re.sub(pat, repl, jax_key)
    raise ValueError(f"No HF mapping found for JAX key: {jax_key}")


def convert_model_or_layer(
    layer: ergo_jax.Weights | ergo_jax.Layer,
    torch_params: dict[str, torch.Tensor],
    cfg: ergo_jax.Config,
    prefix: str | None = None,
    sequential: bool = True,
    allow_unconverted_parameters: bool = False,
):
    """Converts a torch state_dict (either raw HF safetensors or ErgoForCausalLM) into a JAX pytree.

    The reason HF safetensors and ErgoForCausalLM are both accepted is because `convert_hf_checkpoint`
    passes raw `Amazon-FMR/Ergo*` safetensors, whereas `test_numerics.py` passes in-memory
    `ErgoForCausalLM` state dicts.
    """
    torch_params = _normalize_hf_params(torch_params, cfg)
    layer_params = {
        ".".join(map(_index_to_str, k)): v for k, v in jax.tree.flatten_with_path(layer, is_leaf=is_leaf)[0]
    }
    layer_params = {f"{prefix}.{k}" if prefix else k: v for k, v in layer_params.items()}

    key_to_hf = {}
    for jax_key in layer_params:
        hf_pat = _jax_key_to_hf_pattern(jax_key)
        matches = [k for k in torch_params if re.fullmatch(hf_pat, k)]
        if len(matches) != 1:
            raise ValueError(f"Expected 1 HF match for {jax_key} (pattern {hf_pat}), got {matches}")
        key_to_hf[jax_key] = matches[0]

    def _convert_one(jax_key: str):
        hf_key = key_to_hf[jax_key]
        info = layer_params[jax_key]
        arr = convert_weight(hf_key, torch_params[hf_key], cfg)
        assert arr.shape == info.shape, f"Shape mismatch for {jax_key}: got {arr.shape}, expected {info.shape}"
        assert arr.dtype == info.dtype, f"Dtype mismatch for {jax_key}: got {arr.dtype}, expected {info.dtype}"
        if cfg.mesh is not None:
            sharding = ergo_jax.logical_to_sharding(info.logical_axes, cfg.mesh, cfg.rules)
            arr = jax.device_put(arr, sharding)
        return arr

    if sequential:
        converted = {k: _convert_one(k) for k in layer_params}
    else:
        with ThreadPoolExecutor(max_workers=16) as pool:
            converted = dict(zip(layer_params.keys(), pool.map(_convert_one, layer_params.keys())))

    if not allow_unconverted_parameters:
        used = set(key_to_hf.values())
        unused = set(torch_params.keys()) - used
        if unused:
            raise ValueError(f"Unconverted HF parameters: {sorted(unused)}")

    leaves = [converted[k] for k in layer_params]
    return jax.tree.unflatten(jax.tree.structure(layer, is_leaf=is_leaf), leaves)


def convert_hf_checkpoint(
    dest_path: str | Path,
    cfg: ergo_jax.Config,
    *,
    root_path: str | Path | None = None,
    hf_repo: str | None = None,
    stream_cache_dir: str | Path = "/tmp/ergo_hf_stream",
):
    """Converts a source HF Ergo checkpoint (bf16, mxfp4, or mxfp8) into per-layer JAX checkpoints.

    For `dest_path`, either local disk or `gs://` will work.

    This function can be used in two ways:
    - If you give it `hf_repo` (recommended): because the weights are multi-TB, this option downloads, converts, and deletes
      one shard at a time from `hf_repo` (e.g. `Amazon-FMR/Ergo`, `Amazon-FMR/Ergo-mxfp8`, `Amazon-FMR/Ergo-bf16`) using
      some `tmp` space in `stream_cache_dir`.
    - If you give it `root_path`: converts from HF safetensors already downloaded in `root_path` (local disk or mounted storage).
    """
    if (root_path is None) == (hf_repo is None):
        raise ValueError("Specify exactly one of `root_path` or `hf_repo`.")

    if hf_repo is not None:
        # hf_repo mode: download files on a streaming basis into stream_cache_dir
        cache_dir = Path(stream_cache_dir).expanduser()
        cache_dir.mkdir(parents=True, exist_ok=True)
        fetch = lambda fname: Path(hf_hub_download(repo_id=hf_repo, filename=fname, local_dir=cache_dir))
    else:
        # root_path mode: read files directly from local disk
        src_dir = Path(root_path).expanduser()
        fetch = lambda fname: src_dir / fname

    # mapping each weight name to the safetensors file that it's stored in
    weight_map: dict[str, str] = json.loads(fetch("model.safetensors.index.json").read_text())["weight_map"]

    # here, we always convert weights to bf16 first, then optionally quantize each layer
    # to int8 in a later step
    cfg_bf16 = dataclasses.replace(cfg, quant_moe=False, quant_mlp=False, quant_attn=False)
    quantize_any = cfg.quant_moe or cfg.quant_mlp or cfg.quant_attn
    abstract_bf16 = ergo_jax.Weights.abstract(cfg_bf16)

    dest, dest_str = ergo_jax._norm_ckpt_path(dest_path)
    if not dest_str.startswith("gs://"):
        dest.mkdir(parents=True, exist_ok=True)

    # group weight names into non-layer (misc things like embeddings, final norm, lm_head) and per-layer
    top_keys = {k for k in weight_map if not re.match(r"^(model\.)?layers\.", k)}
    layer_keys = [
        {k for k in weight_map if re.match(rf"^(model\.)?layers\.{i}\.", k)} for i in range(cfg.num_layers)
    ]

    # hf_repo mode: track the last step (-1 for misc, 0..N-1 for layers) needing each shard for cleanup
    last_use = {weight_map[k]: -1 for k in top_keys}
    for i, ks in enumerate(layer_keys):
        for k in ks:
            last_use[weight_map[k]] = i

    def _load_keys(keys: set[str], step: int) -> dict[str, torch.Tensor]:
        out: dict[str, torch.Tensor] = {}
        for fn in sorted({weight_map[k] for k in keys}):
            lp = fetch(fn)
            with safe_open(lp, framework="torch") as sf:
                for k in sf.keys():
                    if k in keys:
                        out[k] = sf.get_tensor(k)
            # hf_repo mode: delete streamed shard once its last consumer has read it
            if hf_repo is not None and last_use[fn] == step and lp.exists():
                lp.unlink()
        return out

    # convert and save non-layer weights (i.e., embedding, final norm, lm_head)
    top_params = _normalize_hf_params(_load_keys(top_keys, step=-1), cfg_bf16)
    weights_misc = {
        name: jax.device_put(
            convert_weight(hf_key, top_params[hf_key], cfg_bf16),
            ergo_jax.logical_to_sharding(info.logical_axes, cfg.mesh, cfg.rules),
        )
        for name, hf_key, info in [
            ("embedding", "model.embed_tokens.weight", abstract_bf16.embedding),
            ("gamma_final", "model.norm.weight", abstract_bf16.gamma_final),
            ("lm_head", "lm_head.weight", abstract_bf16.lm_head),
        ]
    }
    ergo_jax.save_pytree(weights_misc, dest / "weights_misc")
    del weights_misc, top_params
    gc.collect()

    # now convert, optionally quantize, and save one layer at a time
    for idx in tqdm(range(cfg.num_layers), desc="Converting Ergo layers"):
        layer_torch = _load_keys(layer_keys[idx], step=idx)
        layer_jax = convert_model_or_layer(
            abstract_bf16.layers[idx], layer_torch, cfg_bf16, prefix=f"layers.{idx}", sequential=True
        )
        del layer_torch
        if quantize_any:
            with jax.sharding.set_mesh(cfg.mesh):
                layer_jax = ergo_jax.Layer.quantize(layer_jax, cfg)
        ergo_jax.save_pytree(layer_jax, dest / f"layer_{idx}")
        del layer_jax
        gc.collect()

    # finally, copy config and tokenizer files alongside the converted weights
    for fname in ("config.json", "tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "generation_config.json"):
        lp = fetch(fname)
        if lp.exists():
            (dest / fname).write_bytes(lp.read_bytes())


def load_model(root_path: str | Path | epath.Path, cfg: ergo_jax.Config, weights_sharding=None) -> ergo_jax.Weights:
    """Loads a per-layer JAX Ergo checkpoint (`weights_misc` + `layer_0`..`layer_{N-1}`) with shardings/formats."""
    root_path, _ = ergo_jax._norm_ckpt_path(root_path)
    if weights_sharding is None:
        weights_sharding = ergo_jax.Weights.shardings(cfg)
    weights_abst = ergo_jax.Weights.abstract(cfg)
    _check_shapes = lambda w, other=weights_abst: jax.tree.all(
        jax.tree.map(lambda x, z: x.shape == z.shape, w, other, is_leaf=ergo_jax.is_param)
    )
    weights = ergo_jax.Weights.abstract(cfg)

    # load embedding, gamma_final, lm_head
    misc_sharding = {
        "embedding": weights_sharding.embedding,
        "gamma_final": weights_sharding.gamma_final,
        "lm_head": weights_sharding.lm_head,
    }
    weights_misc = ergo_jax.load_pytree(root_path / "weights_misc", sharding=misc_sharding)
    weights.embedding = weights_misc["embedding"]
    weights.gamma_final = weights_misc["gamma_final"]
    weights.lm_head = weights_misc["lm_head"]
    assert _check_shapes(weights)

    pbar = tqdm(list(range(cfg.num_layers)))
    pbar.set_description(f"Loaded misc weights. Loading layers 0 through {cfg.num_layers}")
    for layer_idx in pbar:
        sharding = weights_sharding.layers[layer_idx]
        layer = ergo_jax.load_pytree(root_path / f"layer_{layer_idx}", sharding=sharding)
        weights.layers[layer_idx] = layer
        assert _check_shapes(weights), f"Shape check failed after layer idx = {layer_idx}"

    return weights
