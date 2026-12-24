# Experimental Muse Glimmer 1.5 IQR V4 text inference

This fork reads its own GGUF extension for the Muse Glimmer 1.5 30B INT4-QAD
IQ3R-S-V4 DFlash2 RAD container. Only the text target is converted. The original
RAD remains the authority for the weights. This does not run the speculative
drafter, support images, or quantize new weights. Use trusted inputs only.
The type IDs are private to this fork and may conflict with future upstream
types. Stock llama.cpp, other backends and GGUF editing tools are unsupported.

## Convert

Install the usual gguf-py dependencies. The converter uses the official
[GGUF](https://huggingface.co/ggml-org/Muse-Glimmer-1.5-30B-GGUF) as an exact
architecture and tokenizer template. A 32 MiB prefix is sufficient. Only the
metadata and tensor directory are used. Supply the matching 1.5 text template.
Check the original license and usage policy before redistribution.

```bash
curl -fL --range 0-33554431 --max-filesize 33554432 \
  https://huggingface.co/ggml-org/Muse-Glimmer-1.5-30B-GGUF/resolve/4d7120d7c9272fb8b6a99856c30d1a551dcbc2aa/Muse-Glimmer-1.5-30B-Q4_K_M.gguf \
  -o Muse-1.5-header.bin
python3 convert_muse_iqr.py source.rad Muse-1.5-header.bin Muse-IQ3R-S-V4.gguf
```

## Build and run

Use a recent ROCm installation and adjust the architecture for your device.
For CPU only, omit the HIP flags and set `-ngl 0`. The CPU path is a slow reference.

```bash
cmake -B build-iqr -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_HIP=ON -DAMDGPU_TARGETS=gfx1201
cmake --build build-iqr --target llama-server llama-completion -j12
build-iqr/bin/llama-server -m Muse-IQ3R-S-V4.gguf -ngl 99 -c 4096 -np 1 \
  --jinja --no-warmup --chat-template-kwargs '{"reasoning_effort":"low"}'
```

Allow enough generation tokens for the reasoning phase. For raw completion use
`llama-completion --jinja -no-cnv`. Test one device at a time. Multi-device
splitting, adapters, embedding extraction and speculative decoding are untested.

## Representation and checks

The [Radiance source](https://github.com/rkcth/radiance/tree/a0958bd695a422f2a4f592b780b1bf9b144a1868)
defines the RAD v2 directory and computed trellis in abi/rad_format.h,
libquant/lq_grid.cpp and libr3d/r3d_iqr.h. Credit to the Radiance authors.
IQR2/3/5 (144–146) store a float32 effective scale and uint32 run length per
128 values followed by little-endian packed codes. Row runs wrap independently.
Matmul reconstructs the column state and applies the unnormalized 128-point
Hadamard transform to the input. Q/K rows are reordered in the graph to preserve
the original trellis. QAD4 (147) stores a float16 scale, float16 offset and
128 bytes of low-nibble-first codes per 256 values. The reference operation
is scale times (code + offset). No dense full-model temporary is required.
The implementation uses floating-point activations. Expect numerical differences
from Radiance's quantized activation kernels. No full-model KL parity claim.

Run the focused wraparound and transform test from the repository root:

```bash
g++ -std=c++17 -Iggml/include tests/test-muse-iqr.cpp -Lbuild-iqr/bin -lggml -lggml-base \
  -Wl,-rpath,"$PWD/build-iqr/bin" -o build-iqr/bin/test-muse-iqr
build-iqr/bin/test-muse-iqr
build-iqr/bin/test-muse-iqr --gpu
```

## Experimental Hexagon v73

The opt-in path handles contiguous FP32 activations with IQR2/3/5 and QAD4
matrix weights, plus QAD4 embedding lookup with int32 indices. It decodes
the original packed format on DSP and shares weights across up to 16 tokens.
It requires ordinary mapped buffers (no DMA64 extended addresses). This
first implementation has no hardware accuracy or performance validation yet.

Build both the host and the matching DSP library following
[Windows Snapdragon setup](backend/snapdragon/windows.md). For the v73 target,
build the CMake targets `htp-v73`, `ggml-hexagon` and `llama-server`.
Windows requires a trusted catalog covering this particular DSP binary.
The catalog bundled with GenieX covers only its own binaries. Do not enable
the custom types with stock firmware libraries.

Build the standalone test above against this build. With the matching
library and catalog in ADSP_LIBRARY_PATH, run in PowerShell:

```powershell
$env:GGML_HEXAGON_DEVICES = 'HTP0:0'
$env:GGML_HEXAGON_MUSE = '1'
.\test-muse-iqr.exe --hexagon
```

The explicit device test has no CPU fallback. It checks trellis wraparound,
QAD4 embedding lookup and a 17-token projection across a tile boundary.
The environment switch enables operator support, but does not enforce
device placement in llama-server. Check graph placement before benchmarking.
