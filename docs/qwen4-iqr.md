# StillDeadcode Qwen4-35B-A3B IQ3R-S V4

This experimental GGUF extension targets the text network in
[StillDeadcode's RAD2 release](https://huggingface.co/StillDeadcode/qwen4-35b-a3b-iqr-v4).
The tested input is `qwen4-35b-a3b-iq3r-s-v4-df2-1215.rad`,
SHA-256 `6af6ca68208acd0b08bb19ea1b9aace36a2cdc2659842ece031bd99ce5c3fda5`.
Use trusted files and this fork's CPU or HIP backend. The private GGML types are
not portable to upstream tools. The GGUF runs independently of RAD and excludes
the vision encoder, MTP and speculative DFlash draft model.

Supply the matching Qwen4-35B-A3B qwen4exp native BF16 GGUF (41 blocks including
MTP, merged HC and GDN projections and separate gate and up expert banks).
Only its metadata, tokenizer and tensor directory are used. All text weights come
from the RAD. The converter writes a partial file first and renames it on success.

```bash
python3 convert_qwen4_iqr.py qwen4-35b-a3b-iq3r-s-v4-df2-1215.rad native.gguf Qwen4-35B-A3B-IQ3R-S-V4.gguf
build/bin/llama-server -m Qwen4-35B-A3B-IQ3R-S-V4.gguf -ngl 99 -c 4096 -np 1 --jinja --no-warmup
```

The fused expert banks keep the original 3- or 4-bit trellis codes, separate
column and row scales and the exceptional uncompressed BF16 experts. The
bank header stores byte offsets relative to the beginning of the bank.
Only the complete bank can be moved as a unit. Do not split it across devices.
IQR8 stores signed 8-bit projections with a scale and an optional FWHT flag.
IQR5 keeps its paired value heads in original order until after multiplication.
Engram uses the original FP8 table with its tensor scale. Different arithmetic
and attention implementations can yield different tokens from Radiance.

## Experimental OpenCL path on Adreno

Use the matching fork with GGML_OPENCL enabled. The GPU path accepts the
original text GGUFs. No conversion to a second quantization is needed.
The IQR kernel transforms the input in blocks of 128 and reconstructs 16
weight rows per workgroup. It supports IQR2, IQR3, IQR5, signed IQR8 with
optional rotation, and the mixed IQR3/IQR4 expert banks. Muse uses QAD4 for
its output projection and token embeddings.

Run the standalone test from docs/muse-iqr.md with --gpu in an OpenCL-only
accelerator build. Verify that it reports OpenCL. It covers wraparound,
mixed expert formats, a QAD4 gather and projection, and both IQR8 modes.

Set GGML_REQUIRE_ACCELERATOR=1 for benchmarking. This guard returns a
graph error on CPU matmuls or private-type embedding lookups. It does not
disable CPU orchestration, sampling, or auxiliary operations. Check the log
for graph errors, including failed speculative requests, before using timings.

Use --device GPUOpenCL -ngl 999 --fit off -fa on -ctk q8_0 -ctv q8_0
and -ot "^token_embd.weight=OpenCL" for Muse. A single slot at 131072
tokens allocated the full target on Snapdragon X Elite. This first version
is intended for correctness experiments. Full-model accuracy has not been
evaluated. The target-only smoke run was too slow for interactive use.

For Qwen4 keep --lazy-mode on and -ot "per_layer_token_embd=CPU" for the
Engram table. The full set of expert weights can exceed the Windows OpenCL
heap budget. Host-backed expert banks may be staged in full by the scheduler
for GPU computation. The directory offsets are relative to the complete bank.
Do not slice a bank at a nominal expert stride.
