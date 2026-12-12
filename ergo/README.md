# Amazon Ergo in JAX

Pure JAX implementation of [Amazon Ergo](https://huggingface.co/Amazon-FMR/Ergo) (1.1T total / 55B active MoE) with explicit sharding (`jax_partitioning=True`) and without kernels (for now).

## Features

* Hybrid sliding-window (512) + global attention (every 4th layer, NoPE) with GQA (64 Q / 8 KV heads) and QK RMSNorm.
* Interleaved RoPE on sliding-window layers (`rope_theta=1e6`).
* Leading dense `relu2` MLP layer followed by 63 MoE layers (256 routed experts, top-8 sigmoid routing with load-balance bias, per-expert output RMSNorm, and a shared expert).
* `float32` residual stream with learned per-channel residual gates, `float32` norms/router/embeddings, and `float32`-accumulated logits.
* Two runtime precision modes: `bfloat16` and per-channel `int8` (`QuantArray`) for MoE/MLP/attention weights and KV cache.
* Checkpoint conversion from `Amazon-FMR/Ergo` (MXFP4), `Amazon-FMR/Ergo-mxfp8` (MXFP8), and `Amazon-FMR/Ergo-bf16` (BF16).

## Usage

```bash
cd ergo
pip install -e .
```

### 1. Prepare a JAX checkpoint

First, convert the HuggingFace safetensors weights into a JAX checkpoint format.

**Option A: Stream from HuggingFace**

The weights are very large (multi-TB size), so rather than downloading them from HF in bulk and converting afterward, `scripts/convert_hf_ergo_checkpoint.py` can be used to download, convert, and delete one shard at a time using temporary space in `/tmp`.

To use `scripts/convert_hf_ergo_checkpoint.py` in that way:
- Specify `--dest-path`, which supports both `gs://` and local disk.
- Select your source HF weights with `--hf-repo`: `Amazon-FMR/Ergo` (MXFP4), `Amazon-FMR/Ergo-mxfp8` (MXFP8), or `Amazon-FMR/Ergo-bf16` (BF16).
- By default, MoE and MLP weights are quantized to `int8` during conversion. Pass `--no-quant` to get `bf16` weights.

For example:

```bash
# MXFP4 source weights from HF -> int8 JAX checkpoint (~1.13 TB output, ~10-20 GB tmp disk)
python scripts/convert_hf_ergo_checkpoint.py \
  --hf-repo Amazon-FMR/Ergo \
  --dest-path gs://<bucket>/ergo_jax/Ergo-quant

# BF16 source weights from HF -> int8 JAX checkpoint (~1.13 TB output, ~35-70 GB tmp disk)
python scripts/convert_hf_ergo_checkpoint.py \
  --hf-repo Amazon-FMR/Ergo-bf16 \
  --dest-path gs://<bucket>/ergo_jax/Ergo-quant

# BF16 source weights from HF -> bf16 JAX checkpoint (~2.22 TB output, ~35-70 GB tmp disk)
python scripts/convert_hf_ergo_checkpoint.py \
  --hf-repo Amazon-FMR/Ergo-bf16 \
  --dest-path gs://<bucket>/ergo_jax/Ergo \
  --no-quant
```

**Option B: Convert from local safetensors**

You can also choose to convert weights in bulk if you've already downloaded the HuggingFace safetensors to local disk or mounted storage (e.g. via `huggingface-cli download Amazon-FMR/Ergo --local-dir ~/checkpoints/Ergo-hf`). You just have to specify a `--source-path` instead of `--hf-repo`. Example:

```bash
# Convert local HF checkpoint -> int8 JAX checkpoint (pass --no-quant for bf16)
python scripts/convert_hf_ergo_checkpoint.py \
  --source-path ~/checkpoints/Ergo-hf \
  --dest-path ~/checkpoints/Ergo-quant
```

As before, `--dest-path` can also be `gs://`, and `--no-quant` can be passed for `bf16`.

### 2. Run inference

Due to the large model size (1.1T parameters; ~1.13 TB in `int8`, ~2.22 TB in `bf16`), a multi-host platform is required to run the full model on TPU (see [multi_host_README.md](../multi_host_README.md)).

This must be run on all hosts in the TPU slice (`--ckpt-path` accepts local paths or `gs://`; pass `--no-quant` for a `bf16` checkpoint):

```bash
python main.py --ckpt-path gs://<bucket>/ergo_jax/Ergo-quant
```

E.g. for Cloud TPU VMs:

```bash
gcloud compute tpus tpu-vm ssh {TPU_NAME} --worker=all \
  --command="cd ~/jax-llm-examples/ergo && python main.py --ckpt-path gs://<bucket>/ergo_jax/Ergo-quant"
```

## Tests

The unit tests run on a single host (CPU or TPU):

```bash
# pure-JAX CPU smoke tests (init, sharding/hashing, prefill + decode in bf16 and int8)
pytest tests/test_model.py

# numerical parity check against HuggingFace transformers.models.ergo
pytest tests/test_numerics.py
```

The needle-in-a-haystack check requires a JAX checkpoint in advance and should be run on all hosts in a multi-host TPU slice. E.g., each host running:

```bash
python tests/eval_needle.py --ckpt-path gs://<bucket>/ergo_jax/Ergo-quant
```
