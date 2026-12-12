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

"""Minimal implementation of Amazon Ergo."""

import asyncio
from collections import OrderedDict as odict
import dataclasses
from functools import lru_cache, partial
import json
import math
import os
from pathlib import Path
import tempfile
from typing import Any, Callable, NamedTuple

from etils import epath
import jax
from jax import random
from jax.experimental import multihost_utils
from jax.experimental.array_serialization import pytree_serialization as ser
from jax.experimental.array_serialization import pytree_serialization_utils as ser_utils
from jax.experimental.array_serialization import tensorstore_impl as ts_impl
from jax.experimental.layout import Format, Layout
import jax.numpy as jnp
from jax.sharding import reshard, PartitionSpec as P

if hasattr(jax.config, "jax_partitioning"):
    jax.config.update("jax_partitioning", True)

PAD_ID = 0

AxisName = str | tuple[str, ...] | None
Axes = tuple[AxisName, ...]
PathT = str | os.PathLike[str] | Path

# x - batch
# y - 1st of 2D tensor sharding (and attention heads)
# z - 2nd of 2D tensor sharding (and expert parallelism)
BATCH_AXIS_NAME = "x"
TENSOR_ONLY_AXIS_NAME = "y"
EXPERT_AXIS_NAME = "z"
ATTN_HEADS_AXIS_NAME = "y"
TENSOR_AXIS_NAME = ("y", "z")


@dataclasses.dataclass(unsafe_hash=True)
class ShardingRules:
    """Mapping from logical data axes to physical mesh axes."""

    batch: AxisName = BATCH_AXIS_NAME
    sequence: AxisName = None
    act_embed: AxisName = None
    act_heads: AxisName = None
    head_dim: AxisName = None
    # attention
    qkv_embed: AxisName = None
    q_heads: AxisName = ATTN_HEADS_AXIS_NAME
    kv_heads: AxisName = ATTN_HEADS_AXIS_NAME
    o_heads: AxisName = ATTN_HEADS_AXIS_NAME
    o_embed: AxisName = None
    # dense MLP & shared expert
    mlp_up_embed: AxisName = None
    mlp_up_ffw: AxisName = TENSOR_AXIS_NAME
    mlp_down_ffw: AxisName = TENSOR_AXIS_NAME
    mlp_down_embed: AxisName = None
    # MoE routed experts
    moe_e_experts: AxisName = EXPERT_AXIS_NAME
    moe_e_up_embed: AxisName = None
    moe_e_up_ffw: AxisName = TENSOR_ONLY_AXIS_NAME
    moe_e_down_ffw: AxisName = TENSOR_ONLY_AXIS_NAME
    moe_e_down_embed: AxisName = None
    moe_e_tp: AxisName = TENSOR_ONLY_AXIS_NAME
    moe_e_ep: AxisName = EXPERT_AXIS_NAME
    # vocab
    vocab_in: AxisName = None
    vocab_out: AxisName = TENSOR_AXIS_NAME


def logical_to_physical(logical: Axes, rules: ShardingRules) -> jax.sharding.PartitionSpec:
    """Translates logical axis names to a physical PartitionSpec."""
    spec = jax.tree.map(lambda x: getattr(rules, x) if x is not None else None, logical)
    flat_axes = jax.tree.leaves(spec)
    if len(set(flat_axes)) != len(flat_axes):
        raise ValueError(f"Colliding physical axes from translating logical spec {logical} -> {spec}")
    return P(*spec)


def logical_to_sharding(logical: Axes, mesh: jax.sharding.Mesh, rules: ShardingRules) -> jax.sharding.Sharding:
    """Returns NamedSharding for logical axis names."""
    assert mesh is not None
    return jax.sharding.NamedSharding(mesh, logical_to_physical(logical, rules))


static_field = lambda val=dataclasses.MISSING: dataclasses.field(default=val, metadata=dict(static=True))


@jax.tree_util.register_static
@dataclasses.dataclass
class Config:
    embed: int
    q_heads: int
    kv_heads: int
    head_dim: int
    num_layers: int
    vocab_size: int
    max_seq_len: int
    causal: bool = True
    # dense & moe MLP
    first_dense_intermediate_size: int = 32768
    num_dense_blocks: int = 1
    moe_ffw_size: int = 4096
    shared_ffw_size: int = 8192
    moe_num_experts: int = 256
    moe_experts_per_tok: int = 8
    moe_routed_scaling_factor: float = 8**0.5
    mlp_layer_types: tuple[str, ...] = ()
    # attention & positional embeddings
    layer_types: tuple[str, ...] = ()
    sliding_window_size: int = 512
    global_attention_every_n_layers: int = 4
    global_attention_scale: float | None = None
    rope_theta: float = 1_000_000.0
    # norms & dtypes
    norm_eps: float = 1e-12
    dtype: jax.typing.DTypeLike = jnp.bfloat16
    weight_dtype: jax.typing.DTypeLike = jnp.bfloat16
    # sharding
    rules: ShardingRules = dataclasses.field(default_factory=ShardingRules)
    mesh: jax.sharding.Mesh | None = None
    # quantization (2 runtime modes: bf16 or int8)
    quant_moe: bool = False
    quant_mlp: bool = False
    quant_attn: bool = False
    quant_cache: bool = False
    quant_scale_dtype: jax.typing.DTypeLike = jnp.bfloat16
    # tokens & sampling
    pad_token_id: int = 0
    eos_token_id: int = 1
    bos_token_id: int = 2
    sample_topk: int = 4
    sample_temp: float = 0.0

    def __post_init__(self):
        if not self.layer_types:
            self.layer_types = tuple(
                "sliding_attention" if (i + 1) % self.global_attention_every_n_layers else "full_attention"
                for i in range(self.num_layers)
            )
        if not self.mlp_layer_types:
            self.mlp_layer_types = tuple("dense" if i < self.num_dense_blocks else "sparse" for i in range(self.num_layers))


def hf_to_jax_config(hf_config: Any | dict[str, Any], max_seq_len: int = 8192) -> Config:
    _get = lambda x, k, default=None: (
        getattr(x, k, default) if not isinstance(hf_config, dict) else hf_config.get(k, default)
    )
    hidden_size = _get(hf_config, "hidden_size")
    num_heads = _get(hf_config, "num_attention_heads")
    head_dim = _get(hf_config, "head_dim", None) or (hidden_size // num_heads)
    num_layers = _get(hf_config, "num_hidden_layers")
    global_every = _get(hf_config, "global_attention_every_n_layers", 4)
    num_dense = _get(hf_config, "num_dense_blocks", 1)

    layer_types = tuple(_get(hf_config, "layer_types", None) or ())
    mlp_layer_types = tuple(_get(hf_config, "mlp_layer_types", None) or ())

    sliding_window = _get(hf_config, "sliding_window", None)
    if sliding_window is None:
        sliding_window = _get(hf_config, "local_attention_window", 512)

    rope_params = _get(hf_config, "rope_parameters", None)
    rope_theta = _get(hf_config, "rope_theta", None)
    if rope_theta is None and isinstance(rope_params, dict):
        sliding_rope = rope_params.get("sliding_attention", rope_params)
        if isinstance(sliding_rope, dict):
            rope_theta = sliding_rope.get("rope_theta", 1_000_000.0)
    rope_theta = float(rope_theta if rope_theta is not None else 1_000_000.0)

    eos = _get(hf_config, "eos_token_id", 1)
    if isinstance(eos, (list, tuple)):
        eos = eos[0]
    pad = _get(hf_config, "pad_token_id", None)
    bos = _get(hf_config, "bos_token_id", None)

    return Config(
        embed=hidden_size,
        q_heads=num_heads,
        kv_heads=_get(hf_config, "num_key_value_heads"),
        head_dim=head_dim,
        num_layers=num_layers,
        vocab_size=_get(hf_config, "vocab_size"),
        max_seq_len=max_seq_len,
        causal=True,
        first_dense_intermediate_size=_get(hf_config, "first_dense_intermediate_size", 32768),
        num_dense_blocks=num_dense,
        moe_ffw_size=_get(hf_config, "moe_intermediate_size", 4096),
        shared_ffw_size=_get(hf_config, "shared_intermediate_size", 8192),
        moe_num_experts=_get(hf_config, "num_experts", 256),
        moe_experts_per_tok=_get(hf_config, "num_experts_per_tok", 8),
        moe_routed_scaling_factor=float(_get(hf_config, "moe_routed_scaling_factor", 8**0.5)),
        mlp_layer_types=mlp_layer_types,
        layer_types=layer_types,
        sliding_window_size=int(sliding_window),
        global_attention_every_n_layers=int(global_every),
        global_attention_scale=_get(hf_config, "global_attention_scale", None),
        rope_theta=rope_theta,
        norm_eps=float(_get(hf_config, "rms_norm_eps", 1e-12)),
        pad_token_id=int(pad if pad is not None else 0),
        eos_token_id=int(eos if eos is not None else 1),
        bos_token_id=int(bos if bos is not None else 2),
    )


def load_config(config_path: PathT, max_seq_len: int = 8192) -> Config:
    return hf_to_jax_config(json.loads(epath.Path(config_path).read_text()), max_seq_len=max_seq_len)


def load_tokenizer(ckpt_dir: PathT):
    from transformers import AutoTokenizer

    ckpt_str = str(ckpt_dir)
    if ckpt_str.startswith("gs://"):
        with tempfile.TemporaryDirectory(prefix="ergo_tok_") as tmp:
            local_dir = Path(tmp)
            src_dir = epath.Path(ckpt_str)
            for fname in (
                "tokenizer.json",
                "tokenizer_config.json",
                "chat_template.jinja",
                "special_tokens_map.json",
            ):
                f = src_dir / fname
                if f.exists():
                    (local_dir / fname).write_bytes(f.read_bytes())
            return AutoTokenizer.from_pretrained(str(local_dir))
    return AutoTokenizer.from_pretrained(ckpt_str)


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class ArrayInfo:
    shape: tuple[int, ...] = static_field()
    dtype: jax.typing.DTypeLike = static_field()
    logical_axes: tuple = static_field()
    initializer: Callable | None = static_field(None)


specof = lambda x: jax.typeof(x).sharding.spec
is_type = lambda x, cls: (type(x).__name__ == cls.__name__) and (type(x).__module__ == cls.__module__)
is_param = lambda x: is_type(x, ArrayInfo)
_count_left_padding = lambda ids, pad_id=PAD_ID: jnp.sum(jnp.cumsum(ids != pad_id, axis=-1) == 0, axis=-1)
_length_minus_right_padding = lambda segment_ids: jnp.sum(
    jnp.cumsum(jnp.flip(segment_ids != 0, -1), axis=-1) > 0, -1
)
_he_normal = lru_cache(jax.nn.initializers.he_normal)
_const_init = lru_cache(jax.nn.initializers.constant)


@lru_cache
def _init_leaves(abstract, shardings):
    @partial(jax.jit, out_shardings=shardings)
    def _init_fn(key):
        num_leaves = len(jax.tree.leaves(abstract, is_leaf=is_param))
        k = iter(random.split(key, num_leaves))
        return jax.tree.map(lambda info: info.initializer(next(k), info.shape, info.dtype), abstract, is_leaf=is_param)

    return _init_fn


class _Init:
    @classmethod
    def abstract(cls, cfg: Config, *args, **kw):
        raise NotImplementedError

    @classmethod
    def shardings(cls, cfg: Config, *args, **kw):
        abstract = cls.abstract(cfg, *args, **kw)
        return jax.tree.map(
            lambda info: logical_to_sharding(info.logical_axes, cfg.mesh, cfg.rules), abstract, is_leaf=is_param
        )

    @classmethod
    def init(cls, key: jax.typing.ArrayLike, cfg: Config, *args, **kw):
        """Returns a pytree of randomly-initialized jax.Arrays matching abstract()."""
        abstract = cls.abstract(cfg, *args, **kw)
        shardings = jax.tree.map(
            lambda info: logical_to_sharding(info.logical_axes, cfg.mesh, cfg.rules), abstract, is_leaf=is_param
        )
        abstract_leaves, abstract_struct = jax.tree.flatten(abstract, is_leaf=is_param)
        shardings_leaves = jax.tree.leaves(shardings, is_leaf=is_param)
        return jax.tree.unflatten(abstract_struct, _init_leaves(tuple(abstract_leaves), tuple(shardings_leaves))(key))


@jax.tree_util.register_dataclass
@dataclasses.dataclass
class QuantArray:
    quant: jax.Array | ArrayInfo
    scale: jax.Array | ArrayInfo
    out_scaling: bool = static_field(False)
    scale_expand_dims: int | tuple[int, ...] = static_field(())
    shape = property(lambda self: self.quant.shape)
    ndim = property(lambda self: self.quant.ndim)


def einsum(
    subscripts: str,
    lhs: jax.Array,
    rhs: jax.Array | QuantArray,
    out_sharding: P | None = None,
    preferred_element_type: jax.typing.DTypeLike | None = None,
):
    """jnp.einsum wrapper that handles regular arrays and int8 QuantArrays."""
    kw = {}
    if out_sharding is not None:
        kw["out_sharding"] = out_sharding
    if preferred_element_type is not None:
        kw["preferred_element_type"] = preferred_element_type
    if is_type(rhs, QuantArray):
        scale = jnp.expand_dims(rhs.scale, rhs.scale_expand_dims)
        if rhs.out_scaling:
            return jnp.einsum(subscripts, lhs, rhs.quant, **kw) * scale
        else:
            return jnp.einsum(subscripts, lhs * scale, rhs.quant, **kw)
    else:
        return jnp.einsum(subscripts, lhs, rhs, **kw)


def _contract_einsum(
    subscripts: str,
    lhs: jax.Array,
    rhs: jax.Array | QuantArray,
    reduce_axes: AxisName,
    out_sharding: P,
    mesh: jax.sharding.Mesh,
):
    """Contracts over sharded axis/axes via shard_map + psum for jax_partitioning=True."""
    if reduce_axes is None:
        return einsum(subscripts, lhs, rhs, out_sharding=out_sharding)
    lhs_spec = specof(lhs)
    if is_type(rhs, QuantArray):
        rhs_spec = dataclasses.replace(rhs, quant=specof(rhs.quant), scale=specof(rhs.scale))
    else:
        rhs_spec = specof(rhs)

    @partial(jax.shard_map, mesh=mesh, in_specs=(lhs_spec, rhs_spec), out_specs=out_sharding, check_vma=False)
    def _fn(l, r):
        if is_type(r, QuantArray):
            scale = jnp.expand_dims(r.scale, r.scale_expand_dims)
            if r.out_scaling:
                out = jnp.einsum(subscripts, l, r.quant) * scale
            else:
                out = jnp.einsum(subscripts, l * scale, r.quant)
        else:
            out = jnp.einsum(subscripts, l, r)
        return jax.lax.psum(out, reduce_axes)

    return _fn(lhs, rhs)


_int8_quant_init = lambda key, shape, dtype=jnp.int8: random.randint(key, shape, -128, 128, dtype=dtype)
_int8_scale_init = lambda key, shape, dtype: random.normal(key, shape, dtype=dtype) / math.sqrt(math.prod(shape)) / 127


def quantize(x: jax.Array | ArrayInfo, axis: int | tuple[int, ...], scale_dtype=jnp.bfloat16, zero_init: bool = False):
    if is_type(x, QuantArray):
        raise ValueError("Attempting to quantize an already quantized QuantArray.")
    if not isinstance(axis, (list, tuple)):
        axis = (axis,)
    axis = tuple(z % len(x.shape) for z in axis)

    if isinstance(x, jax.Array):
        amax = jnp.max(jnp.abs(x), axis=axis, keepdims=True)
        scale = (amax / 127.0 + jnp.finfo(scale_dtype).tiny).astype(scale_dtype)
        quant = jnp.round(x / scale).astype(jnp.int8)
        scale = scale.reshape([z for i, z in enumerate(x.shape) if i not in axis])
        return quant, scale

    if is_type(x, ArrayInfo):
        new_shape = tuple(z for i, z in enumerate(x.shape) if i not in axis)
        new_logical_axes = tuple(z for i, z in enumerate(x.logical_axes) if i not in axis)
        if zero_init:
            quant_init, scale_init = jax.nn.initializers.zeros, jax.nn.initializers.ones
        else:
            quant_init, scale_init = _int8_quant_init, _int8_scale_init
        quant = dataclasses.replace(x, shape=x.shape, dtype=jnp.int8, initializer=quant_init)
        scale = ArrayInfo(new_shape, scale_dtype, new_logical_axes, scale_init)
        return quant, scale
    raise ValueError(f"quantize got unexpected type: {type(x)}")


def update_slice(
    x: jax.Array | QuantArray, y: jax.Array | QuantArray, pos: int, update_axis: int, quant_axis: int = -1
):
    """Dynamic slice update supporting both unquantized arrays and QuantArrays."""
    if is_type(x, QuantArray):
        assert x.quant.ndim == y.ndim
        quant_axis, update_axis = quant_axis % x.quant.ndim, update_axis % x.quant.ndim
        if is_type(y, QuantArray):
            y_quant, y_scale = y.quant, y.scale
        else:
            y_quant, y_scale = quantize(y, axis=quant_axis, scale_dtype=x.scale.dtype)
        y_quant = reshard(y_quant.astype(x.quant.dtype), jax.typeof(x.quant).sharding.spec)
        y_scale = reshard(y_scale.astype(x.scale.dtype), jax.typeof(x.scale).sharding.spec)
        new_quant = jax.lax.dynamic_update_slice_in_dim(x.quant, y_quant, pos, axis=update_axis)
        scale_update_axis = [ax for ax in range(x.quant.ndim) if ax != quant_axis][update_axis]
        new_scale = jax.lax.dynamic_update_slice_in_dim(x.scale, y_scale, pos, axis=scale_update_axis)
        return dataclasses.replace(x, quant=new_quant, scale=new_scale)
    else:
        y = reshard(y.astype(x.dtype), jax.typeof(x).sharding.spec)
        return jax.lax.dynamic_update_slice_in_dim(x, y, pos, axis=update_axis)


def _zeros_like(x: jax.Array | QuantArray, new_size: int, update_axis: int, quant_axis: int = -1):
    """Allocates a zeroed buffer matching x's sharding with a new size along the update_axis."""
    if is_type(x, QuantArray):
        quant_axis, update_axis = quant_axis % x.quant.ndim, update_axis % x.quant.ndim
        q_shape = list(x.quant.shape)
        q_shape[update_axis] = new_size
        s_shape = list(x.scale.shape)
        scale_update_axis = [ax for ax in range(x.quant.ndim) if ax != quant_axis][update_axis]
        s_shape[scale_update_axis] = new_size
        new_quant = jnp.zeros(q_shape, dtype=x.quant.dtype, out_sharding=specof(x.quant))
        new_scale = jnp.ones(s_shape, dtype=x.scale.dtype, out_sharding=specof(x.scale))
        return dataclasses.replace(x, quant=new_quant, scale=new_scale)
    else:
        shape = list(x.shape)
        shape[update_axis] = new_size
        return jnp.zeros(shape, dtype=x.dtype, out_sharding=specof(x))


def _dynamic_slice(x: jax.Array | QuantArray, start: int, length: int, update_axis: int, quant_axis: int = -1):
    """Slices length elements along update_axis for regular arrays and QuantArrays."""
    if is_type(x, QuantArray):
        quant_axis, update_axis = quant_axis % x.quant.ndim, update_axis % x.quant.ndim
        new_quant = jax.lax.dynamic_slice_in_dim(x.quant, start, length, axis=update_axis)
        scale_update_axis = [ax for ax in range(x.quant.ndim) if ax != quant_axis][update_axis]
        new_scale = jax.lax.dynamic_slice_in_dim(x.scale, start, length, axis=scale_update_axis)
        return dataclasses.replace(x, quant=new_quant, scale=new_scale)
    else:
        return jax.lax.dynamic_slice_in_dim(x, start, length, axis=update_axis)


@jax.tree_util.register_dataclass
@dataclasses.dataclass
class AttentionLayer(_Init):
    q: jax.Array | ArrayInfo | QuantArray
    k: jax.Array | ArrayInfo | QuantArray
    v: jax.Array | ArrayInfo | QuantArray
    o: jax.Array | ArrayInfo | QuantArray
    q_gamma: jax.Array | ArrayInfo
    k_gamma: jax.Array | ArrayInfo

    @classmethod
    def abstract(cls, cfg: Config):
        dtype = cfg.weight_dtype
        layer = AttentionLayer(
            q=ArrayInfo((cfg.embed, cfg.q_heads, cfg.head_dim), dtype, ("qkv_embed", "q_heads", "head_dim"), _he_normal(0, (1, 2))),
            k=ArrayInfo((cfg.embed, cfg.kv_heads, cfg.head_dim), dtype, ("qkv_embed", "kv_heads", "head_dim"), _he_normal(0, (1, 2))),
            v=ArrayInfo((cfg.embed, cfg.kv_heads, cfg.head_dim), dtype, ("qkv_embed", "kv_heads", "head_dim"), _he_normal(0, (1, 2))),
            o=ArrayInfo((cfg.q_heads, cfg.head_dim, cfg.embed), dtype, ("o_heads", "head_dim", "o_embed"), _he_normal((0, 1), 2)),
            q_gamma=ArrayInfo((cfg.head_dim,), jnp.float32, ("head_dim",), _const_init(1.0)),
            k_gamma=ArrayInfo((cfg.head_dim,), jnp.float32, ("head_dim",), _const_init(1.0)),
        )
        return cls.quantize(layer, cfg)

    @staticmethod
    def quantize(layer: "AttentionLayer", cfg: Config):
        if not cfg.quant_attn:
            return layer
        scale_dtype = cfg.quant_scale_dtype
        return dataclasses.replace(
            layer,
            q=QuantArray(*quantize(layer.q, 0, scale_dtype), out_scaling=True, scale_expand_dims=(-2, -4)),
            k=QuantArray(*quantize(layer.k, 0, scale_dtype), out_scaling=True, scale_expand_dims=(-2, -4)),
            v=QuantArray(*quantize(layer.v, 0, scale_dtype), out_scaling=True, scale_expand_dims=(-2, -4)),
            o=QuantArray(*quantize(layer.o, (0, 1), scale_dtype), out_scaling=True, scale_expand_dims=(-2, -3)),
        )


@jax.tree_util.register_dataclass
@dataclasses.dataclass
class MLPLayer(_Init):
    """Dense MLP (up_proj -> relu2 -> down_proj) used in leading dense blocks."""

    w_up: jax.Array | ArrayInfo | QuantArray
    w_down: jax.Array | ArrayInfo | QuantArray

    @classmethod
    def abstract(cls, cfg: Config):
        dtype = cfg.weight_dtype
        ffw = cfg.first_dense_intermediate_size
        layer = MLPLayer(
            w_up=ArrayInfo((cfg.embed, ffw), dtype, ("mlp_up_embed", "mlp_up_ffw"), _he_normal(0, 1)),
            w_down=ArrayInfo((ffw, cfg.embed), dtype, ("mlp_down_ffw", "mlp_down_embed"), _he_normal(0, 1)),
        )
        return cls.quantize(layer, cfg)

    @staticmethod
    def quantize(layer: "MLPLayer", cfg: Config):
        if not cfg.quant_mlp:
            return layer
        scale_dtype = cfg.quant_scale_dtype
        return dataclasses.replace(
            layer,
            w_up=QuantArray(*quantize(layer.w_up, 0, scale_dtype), out_scaling=True),
            w_down=QuantArray(*quantize(layer.w_down, 0, scale_dtype), out_scaling=True),
        )


@jax.tree_util.register_dataclass
@dataclasses.dataclass
class SharedExpertLayer(_Init):
    """Shared expert MLP followed by FP32 RMSNorm."""

    w_up: jax.Array | ArrayInfo | QuantArray
    w_down: jax.Array | ArrayInfo | QuantArray
    norm_gamma: jax.Array | ArrayInfo

    @classmethod
    def abstract(cls, cfg: Config):
        dtype = cfg.weight_dtype
        ffw = cfg.shared_ffw_size
        layer = SharedExpertLayer(
            w_up=ArrayInfo((cfg.embed, ffw), dtype, ("mlp_up_embed", "mlp_up_ffw"), _he_normal(0, 1)),
            w_down=ArrayInfo((ffw, cfg.embed), dtype, ("mlp_down_ffw", "mlp_down_embed"), _he_normal(0, 1)),
            norm_gamma=ArrayInfo((cfg.embed,), jnp.float32, ("act_embed",), _const_init(1.0)),
        )
        return cls.quantize(layer, cfg)

    @staticmethod
    def quantize(layer: "SharedExpertLayer", cfg: Config):
        if not cfg.quant_mlp:
            return layer
        scale_dtype = cfg.quant_scale_dtype
        return dataclasses.replace(
            layer,
            w_up=QuantArray(*quantize(layer.w_up, 0, scale_dtype), out_scaling=True),
            w_down=QuantArray(*quantize(layer.w_down, 0, scale_dtype), out_scaling=True),
        )


@jax.tree_util.register_dataclass
@dataclasses.dataclass
class MoELayer(_Init):
    """Sparse MoE block: sigmoid top-k router, routed experts with per-expert norm, and a shared expert."""

    w_router: jax.Array | ArrayInfo
    router_bias: jax.Array | ArrayInfo
    we_up: jax.Array | ArrayInfo | QuantArray
    we_down: jax.Array | ArrayInfo | QuantArray
    post_expert_norm: jax.Array | ArrayInfo
    shared_expert: SharedExpertLayer

    @classmethod
    def abstract(cls, cfg: Config):
        dtype = cfg.weight_dtype
        e, d, f = cfg.moe_num_experts, cfg.embed, cfg.moe_ffw_size
        layer = MoELayer(
            w_router=ArrayInfo((d, e), jnp.float32, (None, None), _he_normal(0, 1)),
            router_bias=ArrayInfo((e,), jnp.float32, (None,), _const_init(0.0)),
            we_up=ArrayInfo((e, d, f), dtype, ("moe_e_experts", "moe_e_up_embed", "moe_e_up_ffw"), _he_normal(1, 2)),
            we_down=ArrayInfo((e, f, d), dtype, ("moe_e_experts", "moe_e_down_ffw", "moe_e_down_embed"), _he_normal(1, 2)),
            post_expert_norm=ArrayInfo((e, d), jnp.float32, ("moe_e_experts", None), _const_init(1.0)),
            shared_expert=SharedExpertLayer.abstract(cfg),
        )
        return cls.quantize(layer, cfg)

    @staticmethod
    def quantize(layer: "MoELayer", cfg: Config):
        shared = SharedExpertLayer.quantize(layer.shared_expert, cfg) if not is_type(layer.shared_expert.w_up, QuantArray) else layer.shared_expert
        if not cfg.quant_moe:
            return dataclasses.replace(layer, shared_expert=shared)
        scale_dtype = cfg.quant_scale_dtype
        return dataclasses.replace(
            layer,
            we_up=QuantArray(*quantize(layer.we_up, 1, scale_dtype), out_scaling=True),
            we_down=QuantArray(*quantize(layer.we_down, 1, scale_dtype), out_scaling=True),
            shared_expert=shared,
        )


@jax.tree_util.register_dataclass
@dataclasses.dataclass
class Layer(_Init):
    attn: AttentionLayer
    mlp: MLPLayer | None
    moe: MoELayer | None
    input_layernorm_gamma: jax.Array | ArrayInfo
    post_attention_layernorm_gamma: jax.Array | ArrayInfo
    attn_residual_gate: jax.Array | ArrayInfo
    pre_feedforward_layernorm_gamma: jax.Array | ArrayInfo
    post_feedforward_layernorm_gamma: jax.Array | ArrayInfo
    ffw_residual_gate: jax.Array | ArrayInfo

    @classmethod
    def abstract(cls, cfg: Config, layer_idx: int):
        is_dense = cfg.mlp_layer_types[layer_idx] == "dense"
        return Layer(
            attn=AttentionLayer.abstract(cfg),
            mlp=MLPLayer.abstract(cfg) if is_dense else None,
            moe=None if is_dense else MoELayer.abstract(cfg),
            input_layernorm_gamma=ArrayInfo((cfg.embed,), jnp.float32, ("act_embed",), _const_init(1.0)),
            post_attention_layernorm_gamma=ArrayInfo((cfg.embed,), jnp.float32, ("act_embed",), _const_init(1.0)),
            attn_residual_gate=ArrayInfo((cfg.embed,), jnp.float32, ("act_embed",), _const_init(0.0)),
            pre_feedforward_layernorm_gamma=ArrayInfo((cfg.embed,), jnp.float32, ("act_embed",), _const_init(1.0)),
            post_feedforward_layernorm_gamma=ArrayInfo((cfg.embed,), jnp.float32, ("act_embed",), _const_init(1.0)),
            ffw_residual_gate=ArrayInfo((cfg.embed,), jnp.float32, ("act_embed",), _const_init(0.0)),
        )

    @staticmethod
    def quantize(layer: "Layer", cfg: Config):
        return dataclasses.replace(
            layer,
            attn=AttentionLayer.quantize(layer.attn, cfg),
            mlp=MLPLayer.quantize(layer.mlp, cfg) if layer.mlp is not None else None,
            moe=MoELayer.quantize(layer.moe, cfg) if layer.moe is not None else None,
        )


@jax.tree_util.register_dataclass
@dataclasses.dataclass
class Weights(_Init):
    layers: list[Layer]
    embedding: jax.Array | ArrayInfo
    gamma_final: jax.Array | ArrayInfo
    lm_head: jax.Array | ArrayInfo

    @classmethod
    def abstract(cls, cfg: Config):
        return Weights(
            layers=[Layer.abstract(cfg, idx) for idx in range(cfg.num_layers)],
            embedding=ArrayInfo((cfg.vocab_size, cfg.embed), jnp.float32, (None, "vocab_in"), _he_normal(0, 1)),
            gamma_final=ArrayInfo((cfg.embed,), jnp.float32, ("act_embed",), _const_init(1.0)),
            lm_head=ArrayInfo((cfg.embed, cfg.vocab_size), cfg.weight_dtype, ("vocab_in", "vocab_out"), _he_normal(1, 0)),
        )


@jax.tree_util.register_dataclass
@dataclasses.dataclass
class KVCache(_Init):
    k: list[jax.Array | QuantArray]  # (batch_size, kv_heads, layer_cache_len, head_dim)
    v: list[jax.Array | QuantArray]
    iters: list[jax.Array]  # []
    starts: list[jax.Array]  # [batch_size]
    time_axis: int = static_field(2)
    sizes: list[int] = dataclasses.field(default_factory=list, metadata=dict(static=True))
    _first_global_layer_idx: int = static_field(0)

    @classmethod
    def abstract(cls, cfg: Config, batch_size: int):
        local_max_seq_len = min(cfg.sliding_window_size or cfg.max_seq_len, cfg.max_seq_len)
        local_shape = (batch_size, cfg.kv_heads, local_max_seq_len, cfg.head_dim)
        global_shape = (batch_size, cfg.kv_heads, cfg.max_seq_len, cfg.head_dim)
        dtype = cfg.weight_dtype
        _zeros = jax.nn.initializers.zeros
        local_info = ArrayInfo(local_shape, dtype, ("batch", "kv_heads", "sequence", "head_dim"), _zeros)
        global_info = ArrayInfo(global_shape, dtype, ("batch", "kv_heads", "sequence", "head_dim"), _zeros)
        is_local = [t == "sliding_attention" for t in cfg.layer_types]
        sizes = [local_max_seq_len if is_local[i] else cfg.max_seq_len for i in range(cfg.num_layers)]
        if "full_attention" not in cfg.layer_types:
            raise ValueError("Config.layer_types must include at least one 'full_attention' layer.")
        first_global = cfg.layer_types.index("full_attention")
        cache = KVCache(
            k=[local_info if is_local[i] else global_info for i in range(cfg.num_layers)],
            v=[local_info if is_local[i] else global_info for i in range(cfg.num_layers)],
            iters=[ArrayInfo((), jnp.int32, (), _const_init(-1)) for _ in range(cfg.num_layers)],
            starts=[ArrayInfo((batch_size,), jnp.int32, ("batch",), _const_init(0)) for _ in range(cfg.num_layers)],
            sizes=sizes,
            _first_global_layer_idx=first_global,
        )
        if cfg.quant_cache:
            _quantize = partial(quantize, axis=-1, scale_dtype=cfg.quant_scale_dtype, zero_init=True)
            cache = dataclasses.replace(
                cache,
                k=[
                    QuantArray(*_quantize(cache.k[idx]), out_scaling=True, scale_expand_dims=(-2, -3))
                    for idx in range(cfg.num_layers)
                ],
                v=[
                    QuantArray(*_quantize(cache.v[idx]), out_scaling=False, scale_expand_dims=(-2, -3))
                    for idx in range(cfg.num_layers)
                ],
            )
        return cache

    def unroll_kvs(self, idx: int):
        min_start = jnp.min(self.starts[idx])
        k, v = self.k[idx], self.v[idx]
        kvs_unrolled = []
        for buf in [k, v]:
            if is_type(buf, QuantArray):
                quant_unrolled = jnp.roll(buf.quant, -min_start, axis=self.time_axis)
                scale_unrolled = jnp.roll(buf.scale, -min_start, axis=self.time_axis)
                buf = dataclasses.replace(buf, quant=quant_unrolled, scale=scale_unrolled)
            else:
                buf = jnp.roll(buf, -min_start, axis=self.time_axis)
            kvs_unrolled.append(buf)
        new_starts = (self.starts[idx] - min_start) % self.sizes[idx]
        new_iter = self.fill_len(self.iters[idx], min_start, self.sizes[idx])
        return tuple(kvs_unrolled), new_iter, new_starts

    @staticmethod
    def fill_len(it, starts, size) -> jax.Array:
        return jnp.where(it >= 0, (it - (starts + 1)) % size + 1, 0)

    def global_fill_len(self) -> jax.Array:
        idx = self._first_global_layer_idx
        return self.fill_len(self.iters[idx], self.starts[idx], self.sizes[idx])


def rms_norm(x: jax.Array, gamma: jax.Array, eps: float) -> jax.Array:
    """ErgoRMSNorm: normalizes and scales in float32, then casts back to x.dtype."""
    x_fp32 = x.astype(jnp.float32)
    rms = jax.lax.rsqrt(jnp.mean(jnp.square(x_fp32), axis=-1, keepdims=True) + eps)
    return (x_fp32 * rms * gamma.astype(jnp.float32)).astype(x.dtype)


def residual_gate(hidden_states: jax.Array, residual: jax.Array, weight: jax.Array) -> jax.Array:
    """ErgoResidualGate: mixes branch output and residual stream in float32."""
    w = weight.astype(jnp.float32)
    branch_gate = jax.nn.sigmoid(w)
    res_gate = jnp.sqrt(1.0 + branch_gate) * jnp.exp(-0.5 * jax.nn.softplus(w))
    return branch_gate * hidden_states.astype(jnp.float32) + res_gate * residual.astype(jnp.float32)


def relu2(x: jax.Array) -> jax.Array:
    return jnp.square(jax.nn.relu(x))


def segment_ids_to_positions(segment_ids: jax.Array) -> jax.Array:
    """Counts per-segment positions starting from 0."""
    same = jnp.pad(
        segment_ids[..., 1:] == segment_ids[..., :-1],
        ((0, 0),) * (segment_ids.ndim - 1) + ((1, 0),),
        constant_values=False,
    )
    starts = jnp.where(~same, jnp.arange(segment_ids.shape[-1]), 0)
    return (jnp.arange(segment_ids.shape[-1]) - jax.lax.cummax(starts, axis=segment_ids.ndim - 1)).astype(jnp.int32)


def generate_pos_embeddings(positions: jax.Array, cfg: Config) -> tuple[jax.Array, jax.Array]:
    """Generates sin/cos tables for Ergo's interleaved RoPE (sliding attention layers only)."""
    inv_freq = 1.0 / (cfg.rope_theta ** (jnp.arange(0, cfg.head_dim, 2, dtype=jnp.float32) / cfg.head_dim))
    angle_dtype = jnp.float64 if jax.config.jax_enable_x64 else jnp.float32
    freqs = jnp.einsum(
        "BT,k->BTk",
        positions.astype(angle_dtype),
        inv_freq.astype(angle_dtype),
        precision=jax.lax.Precision.HIGHEST,
        out_sharding=P(specof(positions)[0], None, None),
    )
    return jnp.sin(freqs).astype(cfg.dtype), jnp.cos(freqs).astype(cfg.dtype)


def apply_rotary_embedding(x: jax.Array, sin: jax.Array, cos: jax.Array) -> jax.Array:
    """Applies interleaved RoPE."""
    assert x.ndim == 4 and sin.ndim == 3 and cos.ndim == 3
    sin, cos = sin[:, None, :, :], cos[:, None, :, :]
    x_even, x_odd = x[..., ::2], x[..., 1::2]
    out_even = x_even * cos - x_odd * sin
    out_odd = x_odd * cos + x_even * sin
    return jnp.stack([out_even, out_odd], axis=-1).reshape(x.shape)


def make_attention_mask(
    q_len: int,
    k_len: int,
    q_segment_ids: jax.Array,
    kv_segment_ids: jax.Array,
    q_offset: jax.Array,
    kv_offset: jax.Array,
    causal: bool,
    sliding_window: int | None = None,
) -> jax.Array:
    segment_mask = (q_segment_ids[:, :, None] == kv_segment_ids[:, None, :])[:, None, :, :]
    if causal:
        qk = (1, 1, q_len, k_len)
        q_positions = jax.lax.broadcasted_iota(jnp.int32, qk, 2) + q_offset[:, None, None, None]
        kv_positions = (jax.lax.broadcasted_iota(jnp.int32, qk, 3) + kv_offset[:, None, None, None]) % k_len
        causal_mask = q_positions >= kv_positions
        if sliding_window is not None:
            causal_mask = causal_mask & ((q_positions - kv_positions) < sliding_window)
        return segment_mask & causal_mask
    return segment_mask


def attention(
    q: jax.Array,
    k: jax.Array | QuantArray,
    v: jax.Array | QuantArray,
    q_segment_ids: jax.Array,
    kv_segment_ids: jax.Array,
    q_offset: jax.Array,
    kv_offset: jax.Array,
    cfg: Config,
    sliding_window: int | None = None,
) -> jax.Array:
    """Grouped query attention."""
    b, qh, t, d = q.shape
    _, kh, T, _ = k.shape
    scale = cfg.head_dim**-0.5
    q_spec = P(BATCH_AXIS_NAME, ATTN_HEADS_AXIS_NAME, None, None)
    qg_spec = P(BATCH_AXIS_NAME, ATTN_HEADS_AXIS_NAME, None, None, None)

    q_ = q.reshape((b, kh, qh // kh, t, d), out_sharding=qg_spec)
    qk = einsum("bhgtd,bhTd->bhgtT", q_, k, out_sharding=qg_spec) * scale
    qk = qk.reshape((b, qh, t, T), out_sharding=q_spec)

    mask = make_attention_mask(t, T, q_segment_ids, kv_segment_ids, q_offset, kv_offset, cfg.causal, sliding_window)
    qk = jnp.where(mask, qk, -1e30)
    attn = jax.nn.softmax(qk.astype(jnp.float32), axis=-1).astype(q.dtype)

    attn_ = attn.reshape((b, kh, qh // kh, t, T), out_sharding=qg_spec)
    qkv = einsum("bhgtN,bhNd->bhgtd", attn_, v, out_sharding=qg_spec).astype(cfg.dtype)
    return qkv.reshape((b, qh, t, d), out_sharding=q_spec)


class _CacheLayerState(NamedTuple):
    k: jax.Array | QuantArray
    v: jax.Array | QuantArray
    q_segment_ids: jax.Array
    kv_segment_ids: jax.Array
    q_offset: jax.Array
    kv_offset: jax.Array


class _CacheLayerUpdate(NamedTuple):
    k: jax.Array | QuantArray
    v: jax.Array | QuantArray
    iter: jax.Array
    starts: jax.Array


def _build_cache_state(k, v, starts, fill_len, segment_ids, q_offset) -> _CacheLayerState:
    size = k.shape[-2]
    physical_idx = jnp.arange(size)[None, :]
    logical_pos = (physical_idx - starts[:, None]) % size
    kv_segment_ids = logical_pos < fill_len[:, None]
    q_segment_ids = jnp.where(segment_ids != 0, True, False)
    kv_offset = -starts
    return _CacheLayerState(k, v, q_segment_ids, kv_segment_ids, q_offset, kv_offset)


def update_cache_space_sufficient(k_update, v_update, segment_ids, cache: KVCache, idx: int, quant_axis: int = -1):
    k, v = cache.k[idx], cache.v[idx]
    it = jnp.maximum(cache.iters[idx], 0)
    k_new = update_slice(k, k_update, it, update_axis=cache.time_axis, quant_axis=quant_axis)
    v_new = update_slice(v, v_update, it, update_axis=cache.time_axis, quant_axis=quant_axis)

    num_new_tokens_per_elem = _length_minus_right_padding(segment_ids)
    num_new_tokens_max = jnp.max(num_new_tokens_per_elem)

    old_fill_len = jnp.where(cache.iters[idx] >= 0, (cache.iters[idx] - (cache.starts[idx] + 1)) % cache.sizes[idx] + 1, 0)
    cache_spill = old_fill_len + num_new_tokens_max > cache.sizes[idx]

    new_fill_len = jnp.minimum(old_fill_len + num_new_tokens_per_elem, cache.sizes[idx])
    new_it = (it + num_new_tokens_max) % cache.sizes[idx]
    new_starts = jnp.where(cache_spill, new_it, cache.starts[idx])

    q_offset = jnp.where(cache.iters[idx] >= 0, old_fill_len, -_count_left_padding(segment_ids))
    q_offset = jnp.where(cache_spill, q_offset - num_new_tokens_per_elem, q_offset)

    cache_state = _build_cache_state(k_new, v_new, new_starts, new_fill_len, segment_ids, q_offset)
    cache_update = _CacheLayerUpdate(k_new, v_new, new_it, new_starts)
    return cache_update, cache_state


def update_cache_space_insufficient(k_update, v_update, segment_ids, cache: KVCache, idx: int, quant_axis: int = -1):
    k, v = cache.k[idx], cache.v[idx]
    new_size = cache.sizes[idx] + k_update.shape[cache.time_axis]
    new_size = ((new_size + 512 - 1) // 512) * 512
    k_new = _zeros_like(k, new_size, cache.time_axis, quant_axis)
    v_new = _zeros_like(v, new_size, cache.time_axis, quant_axis)
    (k_unrolled, v_unrolled), iter_unrolled, starts_unrolled = cache.unroll_kvs(idx)
    k_new = update_slice(k_new, k_unrolled, 0, update_axis=cache.time_axis, quant_axis=quant_axis)
    k_new = update_slice(k_new, k_update, iter_unrolled, update_axis=cache.time_axis, quant_axis=quant_axis)
    v_new = update_slice(v_new, v_unrolled, 0, update_axis=cache.time_axis, quant_axis=quant_axis)
    v_new = update_slice(v_new, v_update, iter_unrolled, update_axis=cache.time_axis, quant_axis=quant_axis)
    initialized = cache.iters[idx] >= 0
    starts = jnp.where(initialized, starts_unrolled, _count_left_padding(segment_ids))

    num_new_tokens_per_elem = jnp.sum(segment_ids != 0, axis=-1)
    num_new_tokens_max = jnp.max(_length_minus_right_padding(segment_ids))
    old_fill_len = jnp.where(initialized, (cache.iters[idx] - (cache.starts[idx] + 1)) % cache.sizes[idx] + 1, 0)
    logical_iter = jnp.where(initialized, iter_unrolled + num_new_tokens_max - starts, 0)
    fill_len = jnp.where(initialized, jnp.maximum(old_fill_len, logical_iter), num_new_tokens_per_elem)
    q_offset = jnp.where(initialized, old_fill_len, -_count_left_padding(segment_ids))
    cache_state = _build_cache_state(k_new, v_new, starts, fill_len, segment_ids, q_offset)

    slice_start = jnp.maximum(0, iter_unrolled + num_new_tokens_max - cache.sizes[idx])
    k_cache = _dynamic_slice(k_new, slice_start, cache.sizes[idx], cache.time_axis, quant_axis)
    v_cache = _dynamic_slice(v_new, slice_start, cache.sizes[idx], cache.time_axis, quant_axis)
    new_iter = iter_unrolled + num_new_tokens_max - slice_start
    new_starts = jnp.maximum(0, starts - slice_start)
    cache_update = _CacheLayerUpdate(k_cache, v_cache, new_iter % cache.sizes[idx], new_starts)
    return cache_update, cache_state


def attention_block(
    x: jax.Array,
    segment_ids: jax.Array,
    layer: AttentionLayer,
    sin: jax.Array | None,
    cos: jax.Array | None,
    cfg: Config,
    cache: KVCache | None = None,
    *,
    idx: int,
):
    l2p = lambda *specs: logical_to_physical(specs, cfg.rules)
    x = x.astype(cfg.dtype)
    is_sliding = cfg.layer_types[idx] == "sliding_attention"
    sliding_window = cfg.sliding_window_size if is_sliding else None

    with jax.named_scope("qkv_matmul"):
        q = einsum("btd,dhq->bhtq", x, layer.q).astype(cfg.dtype)
        k = einsum("btd,dhq->bhtq", x, layer.k).astype(cfg.dtype)
        v = einsum("btd,dhq->bhtq", x, layer.v).astype(cfg.dtype)

    with jax.named_scope("qk_norm_and_rope"):
        q = rms_norm(q, layer.q_gamma, cfg.norm_eps)
        k = rms_norm(k, layer.k_gamma, cfg.norm_eps)
        if is_sliding and sin is not None and cos is not None:
            q = apply_rotary_embedding(q, sin, cos)
            k = apply_rotary_embedding(k, sin, cos)
        if not is_sliding and cfg.global_attention_scale is not None:
            qk_scale = jnp.asarray(cfg.global_attention_scale**0.5, dtype=q.dtype)
            q = q * qk_scale
            k = k * qk_scale

    with jax.named_scope("cache_update"):
        if is_type(cache, KVCache):
            if q.shape[cache.time_axis] == 1:
                cache_update, cache_state = update_cache_space_sufficient(k, v, segment_ids, cache, idx, -1)
            else:
                cache_update, cache_state = update_cache_space_insufficient(k, v, segment_ids, cache, idx, -1)
            k, v = cache_state.k, cache_state.v
            q_segment_ids, kv_segment_ids = cache_state.q_segment_ids, cache_state.kv_segment_ids
            q_offset, kv_offset = cache_state.q_offset, cache_state.kv_offset
        else:
            q_segment_ids, kv_segment_ids = segment_ids, segment_ids
            starts = _count_left_padding(kv_segment_ids, 0)
            q_offset, kv_offset = -starts, -starts
            cache_update = (k, v)

    with jax.named_scope("attention"):
        attn_out = attention(q, k, v, q_segment_ids, kv_segment_ids, q_offset, kv_offset, cfg, sliding_window)

    with jax.named_scope("o_proj"):
        attn_out = _contract_einsum(
            "bhtq,hqd->btd",
            attn_out,
            layer.o,
            reduce_axes=cfg.rules.o_heads,
            out_sharding=l2p("batch", "sequence", "act_embed"),
            mesh=cfg.mesh,
        ).astype(cfg.dtype)
    return attn_out, cache_update


def mlp_block(x: jax.Array, layer: MLPLayer, cfg: Config) -> jax.Array:
    l2p = lambda *specs: logical_to_physical(specs, cfg.rules)
    with jax.named_scope("up_proj"):
        h = relu2(einsum("btd,df->btf", x, layer.w_up)).astype(cfg.dtype)
    with jax.named_scope("down_proj"):
        return _contract_einsum(
            "btf,fd->btd",
            h,
            layer.w_down,
            reduce_axes=cfg.rules.mlp_down_ffw,
            out_sharding=l2p("batch", "sequence", "act_embed"),
            mesh=cfg.mesh,
        ).astype(cfg.dtype)


def shared_expert_block(x: jax.Array, layer: SharedExpertLayer, cfg: Config) -> jax.Array:
    l2p = lambda *specs: logical_to_physical(specs, cfg.rules)
    with jax.named_scope("shared_up_proj"):
        h = relu2(einsum("btd,df->btf", x, layer.w_up)).astype(cfg.dtype)
    with jax.named_scope("shared_down_proj"):
        out = _contract_einsum(
            "btf,fd->btd",
            h,
            layer.w_down,
            reduce_axes=cfg.rules.mlp_down_ffw,
            out_sharding=l2p("batch", "sequence", "act_embed"),
            mesh=cfg.mesh,
        ).astype(cfg.dtype)
    with jax.named_scope("shared_norm"):
        return rms_norm(out, layer.norm_gamma, cfg.norm_eps)


def _route_tokens_to_moe_experts(
    x: jax.Array, w_router: jax.Array, router_bias: jax.Array, cfg: Config
) -> tuple[jax.Array, jax.Array]:
    """Top K Router, with FP32-accumulated router logits, sigmoid + bias top-k, scaled weights."""
    l2p = lambda *axes: logical_to_physical(axes, cfg.rules)
    x_shape = x.shape
    x_flat = reshard(x.reshape((-1, x.shape[-1])), P(None, None))
    w_r = reshard(w_router, P(None, None)).astype(x.dtype)
    bias = reshard(router_bias, P(None)).astype(jnp.float32)

    router_logits = jnp.einsum(
        "Sk,kj->Sj", x_flat, w_r, preferred_element_type=jnp.float32, out_sharding=P(None, None)
    )
    scores = jax.nn.sigmoid(router_logits)
    _, topk_idx = jax.lax.top_k(scores + bias[None, :], cfg.moe_experts_per_tok)
    topk_weights = jnp.take_along_axis(scores, topk_idx, axis=-1)
    topk_weights = (
        topk_weights / (jnp.sum(topk_weights, axis=-1, keepdims=True) + 1e-20) * cfg.moe_routed_scaling_factor
    )
    # Round to hidden_states.dtype then cast back to float32.
    topk_weights = topk_weights.astype(x.dtype).astype(jnp.float32)
    out_spec = l2p("batch", "sequence", None)
    topk_weights = reshard(topk_weights.reshape(x_shape[:-1] + (cfg.moe_experts_per_tok,)), out_spec)
    topk_idx = reshard(topk_idx.reshape(x_shape[:-1] + (cfg.moe_experts_per_tok,)), out_spec)
    return topk_weights, topk_idx


def _moe_gmm(lhs: jax.Array, rhs: jax.Array | QuantArray, group_sizes: jax.Array, topk_idx: jax.Array, cfg: Config):
    assert lhs.ndim == 2 and rhs.ndim == 3
    group_sizes = group_sizes.astype(jnp.int32)
    with jax.named_scope("ragged_dot"):
        if is_type(rhs, QuantArray):
            scale = jnp.take_along_axis(rhs.scale, topk_idx[:, None], axis=-2)
            ret = jax.lax.ragged_dot(lhs, rhs.quant, group_sizes) * scale
        else:
            ret = jax.lax.ragged_dot(lhs, rhs, group_sizes)
    return ret.astype(cfg.dtype)


def moe_block(x: jax.Array, layer: MoELayer, cfg: Config) -> jax.Array:
    assert x.ndim == 3
    l2p = lambda *axes: logical_to_physical(axes, cfg.rules)
    _psc = lambda z, spec: reshard(z, P(*spec))
    _qpsc = lambda z, spec: dataclasses.replace(z, quant=_psc(z.quant, spec.quant), scale=_psc(z.scale, spec.scale))
    psc = lambda z, spec: _qpsc(z, spec) if is_type(z, QuantArray) else _psc(z, spec)

    topk_weights, topk_idx = _route_tokens_to_moe_experts(x, layer.w_router, layer.router_bias, cfg)
    tensor_axname, expert_axname = l2p("moe_e_tp")[0], l2p("moe_e_ep")[0]

    x_spec = l2p("batch", "sequence", None)
    topk_spec = l2p("batch", "sequence", None)
    out_spec = l2p("batch", "sequence", None)

    we_up_spec = l2p("moe_e_ep", None, "moe_e_tp")
    we_down_spec = l2p("moe_e_ep", "moe_e_tp", None)
    norm_spec = l2p("moe_e_ep", None)
    if is_type(layer.we_up, QuantArray):
        we_up_spec = dataclasses.replace(layer.we_up, quant=we_up_spec, scale=P(we_up_spec[0], we_up_spec[2]))
    if is_type(layer.we_down, QuantArray):
        we_down_spec = dataclasses.replace(layer.we_down, quant=we_down_spec, scale=P(we_down_spec[0], we_down_spec[2]))

    we_up = psc(layer.we_up, we_up_spec)
    we_down = psc(layer.we_down, we_down_spec)
    post_expert_norm = psc(layer.post_expert_norm, norm_spec)

    expert_count = cfg.mesh.shape.get(expert_axname, 1) if expert_axname is not None else 1
    assert cfg.moe_num_experts % expert_count == 0
    expert_size = cfg.moe_num_experts // expert_count

    in_specs = (x_spec, we_up_spec, we_down_spec, norm_spec, topk_spec, topk_spec)

    @partial(jax.shard_map, mesh=cfg.mesh, in_specs=in_specs, out_specs=out_spec, check_vma=False)
    def _expert_fn(x, we_up, we_down, post_expert_norm, topk_weights, topk_idx):
        (b, s, d), e = x.shape, cfg.moe_experts_per_tok
        expert_idx = jax.lax.axis_index(expert_axname) if expert_axname is not None else 0

        topk_idx_ = topk_idx.reshape(-1)
        valid_group_mask_ = (topk_idx_ >= expert_size * expert_idx) & (topk_idx_ < expert_size * (expert_idx + 1))
        expert_mapped_topk_idx_ = jnp.where(valid_group_mask_, topk_idx_ - expert_idx * expert_size, 2**30)

        sort_idx_ = jnp.argsort(expert_mapped_topk_idx_, axis=-1)
        isort_idx_ = jnp.argsort(sort_idx_)

        topk_idx_sort_ = topk_idx_[sort_idx_]
        expert_mapped_topk_idx_sort_ = expert_mapped_topk_idx_[sort_idx_]
        valid_group_mask_sort_ = expert_mapped_topk_idx_sort_ < 2**30
        expert_mapped_topk_idx_sort_ = jnp.where(valid_group_mask_sort_, expert_mapped_topk_idx_sort_, 0)

        x_repeat_sort_ = jnp.take_along_axis(x.reshape((-1, d)), sort_idx_[:, None] // e, axis=-2)

        group_sizes = jnp.bincount(topk_idx_sort_, length=cfg.moe_num_experts)
        group_sizes_shard = jax.lax.dynamic_slice_in_dim(group_sizes, expert_idx * expert_size, expert_size, 0)

        with jax.named_scope("we_up"):
            ff_up = relu2(_moe_gmm(x_repeat_sort_, we_up, group_sizes_shard, expert_mapped_topk_idx_sort_, cfg))
            ff_up = jnp.where(valid_group_mask_sort_[..., None], ff_up, 0).astype(cfg.dtype)
        with jax.named_scope("we_down"):
            ff_out = _moe_gmm(ff_up, we_down, group_sizes_shard, expert_mapped_topk_idx_sort_, cfg)

        # Reduce across tensor-parallel shards before per-expert RMSNorm across full hidden_size.
        if tensor_axname is not None:
            ff_out = jax.lax.psum(ff_out, tensor_axname)

        with jax.named_scope("post_expert_norm"):
            norm_w = jnp.take_along_axis(post_expert_norm, expert_mapped_topk_idx_sort_[:, None], axis=0)
            ff_out = rms_norm(ff_out, norm_w, cfg.norm_eps)
            ff_out = jnp.where(valid_group_mask_sort_[..., None], ff_out, 0)

        ff_out = ff_out.astype(jnp.float32) * topk_weights.reshape(-1)[sort_idx_][:, None]

        with jax.named_scope("unpermute_and_sum"):
            ff_out = jnp.take_along_axis(ff_out, isort_idx_[..., None], axis=-2)
            ff_out_expert = jnp.sum(ff_out.reshape((b * s, e, d)), axis=-2)

        if expert_axname is not None:
            ff_out_expert = jax.lax.psum(ff_out_expert, expert_axname)

        return ff_out_expert.astype(cfg.dtype).reshape((b, s, d))

    with jax.named_scope("moe_routed_experts"):
        routed_out = _expert_fn(psc(x, x_spec), we_up, we_down, post_expert_norm, topk_weights, topk_idx)
        routed_out = psc(routed_out, l2p("batch", "sequence", "act_embed"))
    with jax.named_scope("moe_shared_expert"):
        shared_out = shared_expert_block(x, layer.shared_expert, cfg)
    return (routed_out + shared_out).astype(cfg.dtype)


def forward_layer(
    x: jax.Array,
    segment_ids: jax.Array,
    layer: Layer,
    sin: jax.Array | None,
    cos: jax.Array | None,
    idx: int,
    cfg: Config,
    cache: KVCache | None = None,
):
    # residual stream x stays in float32; branches run in cfg.dtype (bfloat16)
    residual = x
    with jax.named_scope("input_layernorm"):
        h = rms_norm(x, layer.input_layernorm_gamma, cfg.norm_eps).astype(cfg.dtype)
    attn_out, cache_update = attention_block(h, segment_ids, layer.attn, sin, cos, cfg, cache, idx=idx)
    with jax.named_scope("post_attention_layernorm"):
        attn_out = rms_norm(attn_out.astype(jnp.float32), layer.post_attention_layernorm_gamma, cfg.norm_eps)
    with jax.named_scope("attention_residual_gate"):
        x = residual_gate(attn_out, residual, layer.attn_residual_gate)

    residual = x
    with jax.named_scope("pre_feedforward_layernorm"):
        h = rms_norm(x, layer.pre_feedforward_layernorm_gamma, cfg.norm_eps).astype(cfg.dtype)
    if layer.mlp is not None:
        with jax.named_scope("dense_mlp"):
            ff_out = mlp_block(h, layer.mlp, cfg)
    else:
        with jax.named_scope("moe"):
            ff_out = moe_block(h, layer.moe, cfg)
    with jax.named_scope("post_feedforward_layernorm"):
        ff_out = rms_norm(ff_out.astype(jnp.float32), layer.post_feedforward_layernorm_gamma, cfg.norm_eps)
    with jax.named_scope("feedforward_residual_gate"):
        x = residual_gate(ff_out, residual, layer.ffw_residual_gate)
    return x, cache_update


def forward(x: jax.Array, segment_ids: jax.Array, weights: Weights, cfg: Config, cache: KVCache | None = None):
    l2p = lambda *args: logical_to_physical(args, cfg.rules)
    x = reshard(x, l2p("batch", "sequence"))
    segment_ids = reshard(segment_ids, l2p("batch", "sequence"))
    # embeddings are float32 and initialize the f32 residual stream
    x = weights.embedding.at[x, :].get(out_sharding=l2p("batch", "sequence", "act_embed")).astype(jnp.float32)

    positions = segment_ids_to_positions(segment_ids)
    if is_type(cache, KVCache):
        positions = positions + cache.global_fill_len()[:, None]
    sin_sliding, cos_sliding = generate_pos_embeddings(positions, cfg)

    all_kvs = []
    for idx, layer in enumerate(weights.layers):
        is_sliding = cfg.layer_types[idx] == "sliding_attention"
        sin, cos = (sin_sliding, cos_sliding) if is_sliding else (None, None)
        x, cache_update = forward_layer(x, segment_ids, layer, sin, cos, idx, cfg, cache)
        if is_type(cache, KVCache):
            cache.k[idx], cache.v[idx] = cache_update.k, cache_update.v
            cache.iters[idx], cache.starts[idx] = cache_update.iter, cache_update.starts
        else:
            all_kvs.append(cache_update)

    x = rms_norm(x, weights.gamma_final, cfg.norm_eps)

    # cast input to lm_head weight dtype (bf16), accumulate logits in fp32
    logits = einsum(
        "btd,dv->btv",
        x.astype(cfg.dtype),
        weights.lm_head,
        out_sharding=P(BATCH_AXIS_NAME, None, TENSOR_AXIS_NAME),
        preferred_element_type=jnp.float32,
    )
    return (logits, all_kvs) if not is_type(cache, KVCache) else (logits, cache)


def optimal_formats(cfg: Config, batch_size: int = 16):
    """Compiles a decode step with Layout.AUTO to get optimal HBM layouts for weights and the KV cache."""
    SDS, tree_map = jax.ShapeDtypeStruct, partial(jax.tree.map, is_leaf=is_param)
    weights_abstract, cache_abstract = Weights.abstract(cfg), KVCache.abstract(cfg, batch_size)
    weights_shardings, cache_shardings = Weights.shardings(cfg), KVCache.shardings(cfg, batch_size)
    weights_shapes = tree_map(lambda x, s: SDS(x.shape, x.dtype, sharding=s), weights_abstract, weights_shardings)
    cache_shapes = tree_map(lambda x, s: SDS(x.shape, x.dtype, sharding=s), cache_abstract, cache_shardings)
    with jax.sharding.set_mesh(cfg.mesh):
        dummy_x = SDS((batch_size, 1), jnp.int32, sharding=P(BATCH_AXIS_NAME, None))
        dummy_segment_ids = SDS((batch_size, 1), jnp.int32, sharding=P(BATCH_AXIS_NAME, None))
        fn = jax.jit(
            forward, in_shardings=Format(Layout.AUTO), out_shardings=Format(Layout.AUTO), donate_argnames=("cache",)
        )
        fn_trace = fn.trace(dummy_x, dummy_segment_ids, weights_shapes, cfg=cfg, cache=cache_shapes)
        args_formats, kw_formats = fn_trace.lower().compile().input_formats
        (_, _, weights_formats), cache_formats = args_formats, kw_formats["cache"]
    return weights_formats, cache_formats


def _norm_ckpt_path(path: PathT):
    p_str = str(path)
    if p_str.startswith("gs://"):
        return epath.Path(p_str), p_str
    resolved = Path(p_str).expanduser().resolve()
    return epath.Path(resolved), str(resolved)


def save_pytree(weights, path):
    """Saves a JAX pytree to local disk or GCS via TensorStore OCDBT.

    Calls `tensorstore_impl` directly instead of `pytree_serialization.save` because
    `pytree_serialization` invokes `multihost_utils.broadcast_one_to_all` on an Auto mesh,
    which is currently unsupported under `jax_partitioning=True`.
    """
    dest, dest_str = _norm_ckpt_path(path)
    multi = jax.process_count() > 1
    if jax.process_index() == 0:
        if dest.exists():
            dest.rmtree()
        dest.mkdir(parents=True, exist_ok=True)
    if multi:
        multihost_utils.sync_global_devices("ergo_save_pytree_mkdir")

    flat_data = odict(("weights" + "".join(map(str, k)), v) for k, v in jax.tree.flatten_with_path(weights)[0])
    data_flat, pytreedef = jax.tree.flatten(flat_data, is_leaf=lambda x: x is None)
    if jax.process_index() == 0:
        pytreedef_repr = ser_utils.serialize_pytreedef(pytreedef)
        pytreedef_repr[ser_utils._LEAF_IDS_KEY] = [ser._leaf_to_desc(x) for x in data_flat]
        (dest / ser._PYTREEDEF_FILE).write_text(json.dumps(pytreedef_repr, indent=2))

    kvstore = os.path.join(dest_str, ser._ARRAY_STORE_DIRNAME)
    proc_idx = jax.process_index() if multi else None
    arr_items = [(i, x) for i, x in enumerate(data_flat) if ser._is_array_like(x)]

    async def _write():
        await asyncio.gather(
            *[
                ts_impl.async_serialize(
                    arr,
                    ts_impl.get_tensorstore_spec(os.path.join(kvstore, str(i)), ocdbt=True, process_idx=proc_idx),
                    primary_host=None,
                )
                for i, arr in arr_items
            ]
        )

    asyncio.run(_write())
    if multi:
        multihost_utils.sync_global_devices("ergo_save_pytree_write")
        if jax.process_index() == 0 and arr_items:
            ser._finalize_array_store(kvstore, distinct_locations=False)
        multihost_utils.sync_global_devices("ergo_save_pytree_done")


def load_pytree(path, sharding=None):
    """Loads a JAX pytree from local disk or GCS via TensorStore OCDBT."""
    if sharding is None:
        raise ValueError("`sharding` must be provided to load_pytree.")

    root, root_str = _norm_ckpt_path(path)
    flat_sharding = odict(("weights" + "".join(map(str, k)), v) for k, v in jax.tree.flatten_with_path(sharding)[0])
    sharding_flat, sharding_pytreedef = jax.tree.flatten(flat_sharding, is_leaf=lambda x: x is None)
    pytreedef_path = root / ser._PYTREEDEF_FILE
    if pytreedef_path.exists():
        saved_pytreedef = ser_utils.deserialize_pytreedef(json.loads(pytreedef_path.read_text()))
        if saved_pytreedef != sharding_pytreedef:
            raise ValueError(
                f"Checkpoint pytree structure mismatch at {root_str}: "
                f"saved has {saved_pytreedef.num_leaves} leaves, "
                f"expected {sharding_pytreedef.num_leaves} leaves "
                "(check that --quant / --no-quant matches the checkpoint)."
            )
    kvstore = os.path.join(root_str, ser._ARRAY_STORE_DIRNAME)
    read_items = [(i, s) for i, s in enumerate(sharding_flat) if s is not None]

    async def _read():
        return await asyncio.gather(
            *[
                ts_impl.async_deserialize(
                    s, ts_impl.get_tensorstore_spec(os.path.join(kvstore, str(i)), ocdbt=True, process_idx=None)
                )
                for i, s in read_items
            ]
        )

    loaded_arrs = asyncio.run(_read())
    return jax.tree.unflatten(jax.tree.structure(sharding), loaded_arrs)


@partial(jax.jit, static_argnums=(1, 2))
def prepare_chunk(chunk, pad_to: int, pad_id: int):
    if chunk.ndim == 1:
        chunk = chunk[None, :]
    chunk = jnp.pad(chunk, [(0, 0), (0, pad_to - chunk.shape[-1])], mode="constant", constant_values=pad_id)
    segment_ids = jnp.where(chunk != pad_id, 1, 0).astype(jnp.int32)
    return chunk, segment_ids


def prefill(
    tokens: jax.Array, weights: Weights, cache: KVCache, cfg: Config, pad_id: int = PAD_ID
) -> tuple[jax.Array, jax.Array, KVCache]:
    """Runs prefill over a batch of prompts and fills the KV cache."""
    l2p = lambda *logical: logical_to_physical(logical, cfg.rules)
    assert tokens.shape[-1] <= cfg.max_seq_len
    pad_to = 2 ** math.ceil(math.log2(max(tokens.shape[-1], 1)))
    prompt, prompt_segment_ids = prepare_chunk(tokens, pad_to=pad_to, pad_id=pad_id)
    prompt = reshard(prompt, l2p("batch", "sequence"))
    assert prompt.ndim == 2

    cache_shardings = KVCache.shardings(cfg, prompt.shape[0])
    if is_type(cache, KVCache):
        uninitialized_iter = [-jnp.ones_like(it) for it in cache.iters]
        starts = [_count_left_padding(prompt, pad_id=pad_id) for _ in cache.starts]
        cache = dataclasses.replace(cache, starts=starts, iters=uninitialized_iter)
    else:
        cache_shardings = [(cache_shardings.k[idx], cache_shardings.v[idx]) for idx in range(cfg.num_layers)]
    logits_shardings = jax.sharding.NamedSharding(cfg.mesh, P(BATCH_AXIS_NAME, None, TENSOR_AXIS_NAME))
    logits, cache = jax.jit(forward, donate_argnums=(4,), out_shardings=(logits_shardings, cache_shardings))(
        prompt, prompt_segment_ids, weights, cfg, cache
    )
    next_tokens = jax.jit(partial(jnp.argmax, axis=-1))(logits)
    return next_tokens, logits, cache


def sample_top(key: jax.typing.ArrayLike, logits: jax.Array, *, k: int = 16, temp: float = 1.0):
    def sample_multinomial(logits):
        shard_vocab = P(BATCH_AXIS_NAME, None, TENSOR_AXIS_NAME)
        logits = reshard(logits / temp, shard_vocab)

        def sample(key, logits):
            idx = jax.lax.axis_index(TENSOR_AXIS_NAME)
            top_logits, top_tokens = jax.lax.approx_max_k(logits, k=k)
            top_tokens = top_tokens + logits.shape[-1] * idx
            top_logits = jax.lax.all_gather(top_logits, TENSOR_AXIS_NAME, axis=-1, tiled=True)
            top_tokens = jax.lax.all_gather(top_tokens, TENSOR_AXIS_NAME, axis=-1, tiled=True)
            top_logits, idx = jax.lax.top_k(top_logits, k=k)
            top_tokens = jnp.take_along_axis(top_tokens, idx, -1)

            idx = jnp.argmax(top_logits + jax.random.gumbel(key, top_logits.shape, top_logits.dtype), axis=-1)
            next_token = jnp.take_along_axis(top_tokens, idx[..., None], -1)[..., 0]
            return jax.lax.pmax(next_token, TENSOR_AXIS_NAME)

        return jax.shard_map(sample, in_specs=(P(), shard_vocab), out_specs=P(BATCH_AXIS_NAME, None))(key, logits)

    return jax.lax.cond(temp > 1e-3, sample_multinomial, partial(jnp.argmax, axis=-1), logits)


@partial(jax.jit, donate_argnames=("cache",))
def decode_step(
    last_tokens: jax.Array, weights: Weights, cache: KVCache, cfg: Config, pad_id: int = PAD_ID, key=None
):
    assert last_tokens.ndim == 2
    segment_ids = (last_tokens != pad_id).astype(jnp.int32)
    next_logits, cache = forward(last_tokens, segment_ids, weights, cfg=cfg, cache=cache)
    key = key if key is not None else random.key(cache.iters[cache._first_global_layer_idx])
    next_tokens = sample_top(key, next_logits, k=cfg.sample_topk, temp=cfg.sample_temp)
    return reshard(next_tokens, P()), cache
