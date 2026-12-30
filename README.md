<div align="center">

# bitnet.cpp

[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](https://opensource.org/licenses/MIT)
![version](https://img.shields.io/badge/version-1.0-blue)
[![Hugging Face](https://img.shields.io/badge/HuggingFace-Collection-orange?logo=huggingface)](https://huggingface.co/collections/microsoft/bitnet)
[![Technical Report](https://img.shields.io/badge/Technical-Report-red?logo=arxiv)](https://arxiv.org/abs/2502.11880)
[![Demo](https://img.shields.io/badge/Online-Demo-green?logo=microsoft)](https://demo-bitnet-h0h8hcfqeqhrf5gf.canadacentral-01.azurewebsites.net/)
[![GPU Kernel](https://img.shields.io/badge/GPU-Kernel-6F42C1?logo=github)](https://github.com/microsoft/BitNet/blob/main/gpu/README.md)
</div>

# Introduction

This is a copy-and-paste of various material I found on GitHub.
I made numerous changes, often chaotic and without thinking too much about form, with the sole goal of enabling the TL1 format for my Apple M1. I'll cover TL2 later.

In this repository you will find third-party material: the official source is Microsoft, but it also contains patches from other authors. The governing license is the one from Microsoft, and remember that it is a registered trademark. I'm citing them just to let you know who is the 'idea-owner'.

I warn visitors that this repository needs cleaning up and tidying, and that for now what you find here has a single purpose:

> **Run the BitNet-b1.58-2B-4T model in TL1 format — CPU ONLY**

## Why is this repository necessary?

With the Microsoft repository, the model is only available in the `ggml-model-i2_s.gguf` format; TL1/TL2 are blocked, and they are exactly the formats that should enable maximum optimization in terms of speed. i2_s is still usable, fits well on a GPU but not so well on CPUs.

Inside the official repository, the provided instructions clearly show that the model is not used in TL1 format (Apple), much less TL2 (Intel).

In fact, you will find:

```bash
huggingface-cli download microsoft/BitNet-b1.58-2B-4T-gguf --local-dir models/BitNet-b1.58-2B-4T

python setup_env.py -md models/BitNet-b1.58-2B-4T -q i2_s
```

See `-q i2_s`? Well, this should be TL1 for Apple or TL2 for Intel, and it would seem the problem can be solved simply with:

```bash
python setup_env.py -md models/BitNet-b1.58-2B-4T -q tl1
```

...and instead the code stops with an exception: `Not implemented`.


Why `i2_s` format and such a preference for it? Maximum compatibility: it works on almost all CPUs and does not require complex lookup tables (LUTs).

As for TL1 and TL2:

| Format | Supported CPUs | Description |
| ------ | -------------- | ----------- |
| **TL1** | ARM only (e.g. Mac M1/M2/M3) | Uses lookup tables optimized for ARM chips. |
| **TL2** | x86 only | Uses lookup tables optimized for Intel and AMD processors. |

The `i2_s` (or `I2_S`) parameter indicates a specific quantization format and compute kernel introduced by Microsoft BitNet.cpp.


The examples in the official repository did not work as expected, and in the end a number of changes were necessary. The bitnet.cpp inference engine already supports 3 types of kernels: `i2_s`, `tl1`, and `tl2`.

This is where my work begins: making it possible for a ternary model, downloadable from Hugging Face, to be converted into TL1 format so it can be processed in an optimized way on Apple and, more generally speaking, on ARM.

## Why should TL1 and TL2 be preferable solutions?

### NOTES: QUANTIZATION KERNELS IN BITNET.CPP (I2_S vs TL1 vs TL2)

In ternary models (1.58-bit), each weight can only take three values: `{-1, 0, +1}`. The bitnet.cpp framework uses three different compute kernels to perform CPU calculations efficiently: `I2_S`, `TL1`, and `TL2`.

- **I2_S (2-bit Integer Signed)**: compatible with x86 and ARM CPUs. Unpacks 2-bit weights into INT8 and performs standard matrix calculations. Maximum compatibility.
- **TL1 (Table Lookup 1)**: optimized for ARM architectures (e.g. Apple Silicon).
- **TL2 (Table Lookup 2)**: optimized for x86 architectures (Intel/AMD).

#### How TL1 Optimization Works (Table Lookup)

The TL1 kernel eliminates multiplications by replacing them with an instant lookup in a precomputed table stored in the CPU's vector registers (SIMD instructions such as ARM NEON).

The 3 key steps of TL1:

- **a) Precomputation (LUT):** takes 2 input activations at a time and computes in advance all 3² = 9 possible combinations of sums/subtractions.
- **b) Bit-packing:** groups 2 ternary weights into a single index (from 0 to 8), occupying only 4 bits total (since 2⁴ = 16 > 9).
- **c) Hardware lookup:** instead of multiplying, uses a vector instruction (e.g. `tbl` on ARM) to extract the result directly from the table.

#### Practical Calculation Example with TL1

Input data (this toy example uses each ternary value exactly once; in a real weight tensor the same value appears many times):

- Activations (A): `[10, 25, 4]`
- Ternary weights (W): `[-1, 0, +1]` — BitNet b1.58 weights are ternary: `{-1, 0, +1}` (the original 1-bit BitNet used only `{-1, +1}`)

**Traditional method (I2_S):**

Unpack the weights and perform multiplications and sums:

```text
(10 * -1) + (25 * 0) + (4 * +1) = -10 + 0 + 4 = -6
```

**TL1 method:**

TL1 processes two weights at a time; each pair is packed into a 4-bit index with `index = (w0 * 3 + w1) + 4`, where `w0, w1 ∈ {-1, 0, +1}`. Because the example has an odd number of weights, the last weight is paired with a zero padding weight (real BitNet dimensions are always multiples of 128, so no padding is needed in practice).

Step 1 — Building the table for the activations:

For the first pair `[10, 25]`, all 3² = 9 combinations are precomputed:

```text
Index 0 -> [-1, -1] = -10 - 25 = -35
Index 1 -> [-1,  0] = -10 +  0 = -10
Index 2 -> [-1, +1] = -10 + 25 = +15
Index 3 -> [ 0, -1] =   0 - 25 = -25
Index 4 -> [ 0,  0] =   0 +  0 =   0
Index 5 -> [ 0, +1] =   0 + 25 = +25
Index 6 -> [+1, -1] = +10 - 25 = -15
Index 7 -> [+1,  0] = +10 +  0 = +10
Index 8 -> [+1, +1] = +10 + 25 = +35
```

The second pair `[4, 0]` (activation `4` plus zero padding) gets the same 9-entry table; the relevant entry is:

```text
Index 7 -> [+1, 0] = +4 + 0 = +4
```

Step 2 — Execution:

- The weight pair `[-1, 0]` is encoded as Index 1 (4 bits); the lookup gives `-10`.
- The remaining weight pair `[+1, 0]` is encoded as Index 7 (4 bits); the lookup gives `+4`.
- The CPU sums the pair results: `-10 + +4 = -6`, the same value as I2_S, with zero multiplications.

#### Main Advantages of TL1

- **Zero multiplications:** lookup instructions are much faster and more energy-efficient.
- **SIMD parallelism:** on ARM NEON a single instruction reads up to 16 indices in parallel (processing 32 weights in a single cycle).
- **Lower RAM bandwidth usage:** moving compact 4-bit indices reduces the memory bottleneck during local inference.

---

Anything but simple.
It was hard to get BitNet-b1.58-2B-4T working in TL1 format, and much work is still to be done.

Anyway, is there a gain?

```bash
build/bin/llama-cli -m models/BitNet-b1.58-2B-4T/ggml-model-i2_s.gguf --jinja --chat-template-file bitnet.jinja -p "the capital of France is " -cnv -c 2048 -n -1  --temp 0.5
```

```text
> the capital of France is

The capital of France is Paris.

[ Prompt: 45.2 t/s | Generation: 32.6 t/s ]
```

```bash
build/bin/llama-cli -m models/BitNet-b1.58-2B-4T/ggml-model-tl1.gguf --jinja --chat-template-file bitnet.jinja -p "the capital of France is " -cnv -c 2048 -n -1  --temp 0.5
```

```text
> the capital of France is

The capital of France is Paris.

[ Prompt: 79.7 t/s | Generation: 44.1 t/s ]
```

**+35.28%**

Not bad, not to mention battery life and the fact that ARM is everywhere (including Raspberry-Pis).

So, YES, it has been worth the pain.

Be aware that we are talking about a dense model with 2 billion parameters, and we are using ONLY the processor. It is unlikely that DeepSeek Flash could run this way, but it certainly opens the door to numerous models that become decidedly usable without a GPU.

## Quick Start: TL1 on Apple Silicon (macOS arm64)

Complete path from a clean checkout to running `BitNet-b1.58-2B-4T` in **TL1** format on CPU. Verified on macOS arm64 (Apple M1, 4 threads). All commands are run from the repository root.

### Requirements

- Apple Silicon Mac (arm64), Xcode Command Line Tools (`clang`, `clang++`), CMake >= 3.22, git, Python >= 3.10 with `pip`.
- About 4 GB of free disk space (build tree plus the input and output GGUFs, ~1.1 GiB each).
- Python packages: `numpy` and `gguf` are installed automatically from the submodule by `setup_env.py`; `huggingface_hub` is only needed for the model download.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install huggingface_hub   # only needed for the download step
```

### 1. Clone the repository with its submodule

```bash
git clone --recursive git@github.com:ozw1z5rd/ternary_models.git cpp-bitnet
cd cpp-bitnet
```

If you already cloned it, make sure the submodule is present:

```bash
git submodule update --init --recursive
```

### 2. Download the official I2_S GGUF

As in the Microsoft instructions, download the official `microsoft/BitNet-b1.58-2B-4T-gguf` model (about 1.2 GB). Microsoft does not distribute a TL1 GGUF: TL1 is produced locally in step 3 from this I2_S file.

```bash
huggingface-cli download microsoft/BitNet-b1.58-2B-4T-gguf \
    --local-dir models/BitNet-b1.58-2B-4T
```

(With newer `huggingface_hub` releases the equivalent command is `hf download ...`.) If `models/BitNet-b1.58-2B-4T/ggml-model-i2_s.gguf` already exists, skip this step.

### 3. Generate TL1 kernels, build, and convert the model

```bash
python setup_env.py -md models/BitNet-b1.58-2B-4T -q tl1
```

This single command:

1. installs `gguf` from `3rdparty/llama.cpp/gguf-py`;
2. runs `utils/codegen_tl1.py --model BitNet-b1.58-2B-4T --BM 320,384,320,160 --BK 128,64,128,64 --bm 64,64,64,32`, generating `include/bitnet-lut-kernels.h` and `include/kernel_config.ini` for the 2B-4T tensor shapes;
3. configures CMake with `-DBITNET_ARM_TL1=ON` (patches in `patches/llama.cpp/` are applied automatically; on macOS the build is CPU-only and static by default) and builds all tools — note that `setup_env.py` builds without `-j`, which takes about 7–8 minutes on an M1;
4. converts `models/BitNet-b1.58-2B-4T/ggml-model-i2_s.gguf` into `models/BitNet-b1.58-2B-4T/ggml-model-tl1.gguf` with `utils/convert-i2s-to-tl1.py`.

The conversion is a lossless repack of the 210 I2_S tensors and verifies itself. `logs/convert_i2s_to_tl1.log` must end with:

```text
output: models/BitNet-b1.58-2B-4T/ggml-model-tl1.gguf (332 tensors, 210 TL1, 0 I2_S)
OK: lossless I2_S -> TL1 conversion (round-trip verified)
```

### 4. Run the TL1 model

```bash
./build/bin/llama-completion \
    -m models/BitNet-b1.58-2B-4T/ggml-model-tl1.gguf \
    -ngl 0 -t 4 \
    -p "The capital of France is" \
    -n 16 -no-cnv --temp 0
```

Expected output (greedy, 4 threads):

```text
The capital of France is Paris. Paris is a city that is known for its rich history, culture,
```

`-ngl 0` forces CPU execution (there are no Metal kernels for TL1, and the macOS build is CPU-only by default). Adjust `-t` to your number of cores. `llama-cli`, `llama-bench`, and `llama-server` use the same model and CPU path.

### Manual equivalent of step 3

Use this if you prefer a parallel build (`setup_env.py` builds serially):

```bash
# Python dependency for the converter (same package setup_env.py installs)
pip install 3rdparty/llama.cpp/gguf-py

# 1. Generate TL1 kernels and tiling config for BitNet-b1.58-2B-4T
python utils/codegen_tl1.py --model BitNet-b1.58-2B-4T \
    --BM 320,384,320,160 --BK 128,64,128,64 --bm 64,64,64,32

# 2. Configure (patches/llama.cpp applied automatically, CPU-only static build on macOS)
cmake -B build -DBITNET_ARM_TL1=ON \
    -DCMAKE_C_COMPILER=clang -DCMAKE_CXX_COMPILER=clang++ \
    -DLLAMA_BUILD_TOOLS=ON -DLLAMA_BUILD_EXAMPLES=ON \
    -DLLAMA_BUILD_COMMON=ON -DLLAMA_BUILD_SERVER=ON

# 3. Build (parallel)
cmake --build build --config Release -j "$(sysctl -n hw.ncpu)"

# 4. Convert official I2_S GGUF to TL1 (lossless repack + round-trip verification)
python utils/convert-i2s-to-tl1.py \
    models/BitNet-b1.58-2B-4T/ggml-model-i2_s.gguf \
    models/BitNet-b1.58-2B-4T/ggml-model-tl1.gguf
```

### Notes

- `tokenizer.ggml.pre is missing; assuming 'llama-bpe' ...` is expected for the official GGUF (patch `0005`); `no usable GPU found` is expected for the CPU-only build.
- The compiled `include/bitnet-lut-kernels.h`, `include/kernel_config.ini`, and the TL1 GGUF must always match. If you change `BM`/`BK`/`bm`, regenerate the kernels, rebuild, and **reconvert** the model.
- TL1 and I2_S GGUFs are not interchangeable: use `ggml-model-tl1.gguf` only with a binary built with `BITNET_ARM_TL1=ON` and the matching config.
- Detailed notes and troubleshooting: [`docs/tl1-macos-arm64.md`](docs/tl1-macos-arm64.md) and [`docs/macos-arm64.md`](docs/macos-arm64.md).

### Perplexity check on WikiText-2

`utils/test_perplexity.py` evaluates model quality (perplexity) with `build/bin/llama-perplexity` on CPU (`-ngl 0`), on any dataset stored as `data/<dataset>/test.txt`. The datasets are not part of this repository.

For the standard WikiText-2 test set, use the helper script shipped in the `llama.cpp` submodule (`wget`/`curl` + `unzip` required). It downloads `wikitext-2-raw-v1.zip` from the `ggml-org/ci` Hugging Face dataset, extracts `wikitext-2-raw/wiki.test.raw`, and then you copy it to the path expected by `test_perplexity.py`:

```bash
# Download and extract WikiText-2 (creates 3rdparty/llama.cpp/wikitext-2-raw/wiki.test.raw)
(cd 3rdparty/llama.cpp && sh scripts/get-wikitext-2.sh)

# Place it where utils/test_perplexity.py looks for datasets
mkdir -p data/wikitext-2
cp 3rdparty/llama.cpp/wikitext-2-raw/wiki.test.raw data/wikitext-2/test.txt
```

Alternatively, download the `test` split of [`Salesforce/wikitext`](https://huggingface.co/datasets/Salesforce/wikitext) (`wikitext-2-raw-v1`, `text` column, ~1.23 MB / 2891 lines) and save it directly as `data/wikitext-2/test.txt`.

Run the quick comparison for I2_S and TL1:

```bash
# I2_S reference
python utils/test_perplexity.py \
    -m models/BitNet-b1.58-2B-4T/ggml-model-i2_s.gguf \
    -d data -t 8 -c 512 -q -o /tmp/ppl-quick-i2s

# TL1 repacked model
python utils/test_perplexity.py \
    -m models/BitNet-b1.58-2B-4T/ggml-model-tl1.gguf \
    -d data -t 8 -c 512 -q -o /tmp/ppl-quick-tl1
```

`-q` (quick mode) uses only the first 4096 characters of `test.txt` and caps the context to 128 tokens; omit `-q` for the full WikiText-2 test set (several hours on CPU). Results are printed and saved as `.csv` and `.log` files in the output directory. Use `-t` for the thread count, `-c` for the context size, and `--test-embeddings` to also compare embedding quantization types.

Quick-mode results measured on macOS arm64 (Apple M1, 8 threads, CPU-only, 7 chunks, context 128):

| Model | Perplexity (WikiText-2, quick) | Time |
|---|---:|---:|
| `ggml-model-i2_s.gguf` | 21.7191 ± 3.4826 | 23.80 s |
| `ggml-model-tl1.gguf` | 21.7307 ± 3.4882 | 48.02 s |

Lower perplexity is better. The two formats agree within 0.05%, as expected from the lossless I2_S → TL1 repack (same ternary weights and scales). TL1 is slower in this test because perplexity is dominated by prompt processing (prefill) with batch > 1, where the TL1 wrapper builds the LUT for each column sequentially; the TL1 speedup shows up during single-token decode.

## Differences from Microsoft repository

This repository (`ozw1z5rd/ternary_models`) is a fork of the official [microsoft/BitNet](https://github.com/microsoft/BitNet) repository, based on upstream commit `0b341e5`. On top of the Microsoft code it adds:

- **TL1 support on Apple Silicon (ARM)**:
  - `setup_env.py`: enables `-DBITNET_ARM_TL1=ON` on arm64 and, for `-q tl1`, repacks an existing `ggml-model-i2_s.gguf` into TL1 through the new `utils/convert-i2s-to-tl1.py`; fixes the codegen shapes for `BitNet-b1.58-2B-4T`.
  - `include/kernel_config.ini` and `include/bitnet-lut-kernels.h`: regenerated for the 2B-4T tensor shapes (`2560×6912`, `6912×2560`, `2560×2560`, `640×2560`).
  - `src/ggml-bitnet-lut.cpp` and `utils/codegen_tl1.py`: updated TL1 runtime/preprocessing, including looping over batch columns so prompt processing works.
  - `bitnet.jinja`: chat template included.
- **Patch queue for the `llama.cpp` submodule**: `patches/llama.cpp/0001`–`0005`, applied automatically at configure time by `cmake/ApplyLlamaPatches.cmake` (option `BITNET_APPLY_LLAMA_PATCHES`, default `ON`). They cover the I2_S build fix, the ARM NEON kernel with canonical layout, squared-ReLU FFN, canonical I2_S quantization, and the `llama-bpe` pre-tokenizer fallback. See [Patches to `llama.cpp`](#patches-to-llamacpp).
- **macOS build fixes** (`CMakeLists.txt`): static libraries by default on Apple and CPU-only build (Metal and BLAS/Accelerate disabled by default), fixing link and runtime failures on macOS arm64.
- **I2_S correctness tests**: `utils/i2s_gate/` (end-to-end comparison against the `mlx_lm` reference) and `utils/i2s_kernel_test/`.
- **Documentation**: `docs/macos-arm64.md`, `docs/tl1-macos-arm64.md`, and an expanded `README.md` (introduction, TL1/TL2 notes, patch documentation).
- **Local models only**: `models/*` is gitignored and not part of the repository; local `ggml-model-i2_s.gguf` and `ggml-model-tl1.gguf` files must be downloaded or generated separately (the TL1 GGUF is not distributed by Microsoft).

Everything else (models, kernels, scripts) is the original Microsoft code and retains its license.

## Patches to `llama.cpp`

`3rdparty/llama.cpp` is a git submodule pinned to Microsoft's fork (detached HEAD at `390c30775`). All the changes needed to build and run BitNet in TL1/I2_S format on Apple Silicon are kept in the working tree of that submodule, which means they would be lost on any `git submodule update` or fresh clone. To make them persistent, reviewable, and reproducible, every change has been exported as a patch in [`patches/llama.cpp/`](patches/llama.cpp/).

The patches are the source of truth; the submodule working tree already has all of them applied. Applying the five patches in numeric order to a clean submodule checkout reproduces the modified tree exactly.

### Applying the patches

```bash
cd 3rdparty/llama.cpp
for p in ../../patches/llama.cpp/*.patch; do git apply "$p"; done
```

Order matters: `0004` builds on top of `0002` (both touch `ggml/src/ggml-cpu/quants.c`). To revert them, apply the same patches in reverse order with `git apply -R`.

### Patch index

| Patch | Files touched | Purpose |
| ----- | ------------- | ------- |
| [`0001-ggml-cpu-declare-src1_cont-in-I2_S-fast-path.patch`](patches/llama.cpp/0001-ggml-cpu-declare-src1_cont-in-I2_S-fast-path.patch) | `ggml/src/ggml-cpu/ggml-cpu.c` | Build fix |
| [`0002-ggml-cpu-i2_s-NEON-kernel-canonical-layout.patch`](patches/llama.cpp/0002-ggml-cpu-i2_s-NEON-kernel-canonical-layout.patch) | `ggml/src/ggml-cpu/quants.c` | ARM NEON I2_S kernel + canonical layout |
| [`0003-bitnet-b158-ffn-squared-relu.patch`](patches/llama.cpp/0003-bitnet-b158-ffn-squared-relu.patch) | `src/models/bitnet.cpp` | Correct FFN activation (ReLU²) |
| [`0004-i2_s-llama-quantize-canonical-layout.patch`](patches/llama.cpp/0004-i2_s-llama-quantize-canonical-layout.patch) | `ggml/src/ggml-cpu/quants.c`, `ggml/src/ggml-quants.c`, `src/llama-quant.cpp`, `tools/quantize/quantize.cpp` | Canonical I2_S quantization + `I2_S` option |
| [`0005-bitnet-b158-default-llama-bpe-pre-tokenizer.patch`](patches/llama.cpp/0005-bitnet-b158-default-llama-bpe-pre-tokenizer.patch) | `src/llama-vocab.cpp` | Default `llama-bpe` pre-tokenizer |

### 0001 — Declare `src1_cont` in the I2_S fast path

The I2_S fast path in `ggml-cpu.c` used `src1_cont` without declaring it. The patch adds the missing `const bool src1_cont = ggml_is_contiguous(src1);` declaration so the file compiles and the column stride is chosen correctly for contiguous versus non-contiguous `src1`.

### 0002 — NEON I2_S kernel and canonical interleaved layout

Adds an ARM NEON implementation of `ggml_vec_dot_i2_i8_s_1x1` for the canonical **interleaved** I2_S layout — the same layout and raw-code convention (`0/1/2`, with callers subtracting `act_sums` to undo the +1 offset) used by the AVX2 kernel:

- within each 32-byte (128-element) superblock, byte `b` holds elements `{b, b+32, b+64, b+96}` at bit positions `6, 4, 2, 0`;
- uses `vdotq_s32` when `__ARM_FEATURE_DOTPROD` is available (Apple Silicon), with a widening `vmull_s8`/`vmlal_s8` fallback;
- supports both calling conventions (`by == 0`: `nrc` weight rows; `by != 0`: `nrc` activation columns);
- rewrites the scalar fallback to parse the same interleaved layout and raw codes instead of the previous inconsistent mapping;
- adds `GGML_ASSERT((n & 127) == 0)` because the kernel addresses full 128-element superblocks while storage is only `n/4` bytes; a non-multiple `n` would read out of bounds. All BitNet I2_S dimensions are multiples of 128.

This is the patch that makes BitNet I2_S inference fast on Apple Silicon.

### 0003 — Correct BitNet b1.58 FFN activation (squared ReLU)

The BitNet b1.58 2B-4T model (`BitNetForCausalLM`) uses `hidden_act = relu2` on the gate branch: `down(ffn_sub_norm(relu(gate)^2 * up))`. The original graph used `LLM_FFN_SILU`, which is reported to cause an approximately 6x perplexity regression (microsoft/BitNet#588). The patch selects `LLM_FFN_RELU_SQR` for the `LLM_ARCH_BITNET_B158` architecture and keeps `LLM_FFN_SILU` for other architectures.

### 0004 — Canonical I2_S layout in `llama-quantize`

Makes the quantization side match the canonical layout used by dequantization and the vector kernels:

- `quantize_i2_s` (`ggml-cpu/quants.c`): writes packed codes in 32-byte groups per 128 elements (byte `gp` holds elements `gp, 32+gp, 64+gp, 96+gp` at bits `6, 4, 2, 0`), replaces the bare scale write with a deterministic 32-byte trailer (zeroed then the `float` scale copied in), and asserts `n_per_row % 128 == 0`;
- `llama-quant.cpp`: adds the missing `GGML_TYPE_I2_S` mapping in `llama_ftype_get_default_type`; since I2_S stores a single per-tensor scale after the packed data, the tensor is quantized in one call with no row chunking, no threading, and no expert slicing, and 2D-only tensors are enforced;
- `ggml-quants.c`: allows `GGML_TYPE_I2_S` in `ggml_validate_row_data` (no float lanes to validate);
- `tools/quantize/quantize.cpp`: exposes the `I2_S` option (`LLAMA_FTYPE_MOSTLY_I2_S`, 2 bpw ternary quantization for weights that are already ternary × scale).

### 0005 — Default `llama-bpe` pre-tokenizer for BitNet b1.58

The official BitNet b1.58 2B-4T GGUF ships the Llama-3 BPE vocabulary (128256 tokens, 280147 merges, identical merge table) but no `tokenizer.ggml.pre` key. Without it, llama.cpp falls back to the generic regex, which splits text differently from the Llama-3 tokenizer used during training. When `tokenizer_pre` is empty, the patch checks that the architecture is `bitnet-b1.58` and the token/merge counts match the Llama-3 vocabulary, then assumes `llama-bpe` with a warning. Files that cannot be identified as that tokenizer keep the original warning and fallback.

<div align="left">

<h3>📰 News</h3>

<strong>07/23/2026:</strong> 📣 We released <a href="https://github.com/microsoft/VibeASR.cpp"><strong>VibeASR.cpp</strong></a> — a real-time multilingual ASR inference engine on CPU using BitNet I2_S quantization, achieving RTF < 1 with very few threads on x86 (AVX2) and ARM (NEON) platforms. [<a href="https://github.com/microsoft/VibeASR.cpp">Code</a>] [<a href="https://huggingface.co/microsoft/VibeVoice-ASR-BitNet">Models</a>] [<a href="https://arxiv.org/abs/2607.21075">Report</a>] ![NEW](https://img.shields.io/badge/NEW-red)

<strong>07/20/2026:</strong> 📣 We released <a href="https://huggingface.co/microsoft/BitNet-embedding-0.6B"><strong>BitNet-embedding-0.6B</strong></a> and <a href="https://huggingface.co/microsoft/BitNet-embedding-270M"><strong>BitNet-embedding-270M</strong></a> on Hugging Face — the first 1-bit embedding models that deliver competitive embedding quality with significantly faster inference on CPUs.
- **1.42x to 2.28x speedup** over F16 on BitNet-embedding-0.6B prefill (8 threads)
- **1.32x to 1.74x speedup** over F16 on BitNet-embedding-270M prefill (8 threads)
- Supports I2_S conversion with optimized kernels on x86 CPUs
- Lossless inference with 2 bits per weight

07/16/2026: 📣 Released [BitNet Embeddings 0.6B/270M: I2_S Conversion and Inference Optimization](docs/bitnet-embeddings-i2s-guide.md) — detailed guide for converting and running BitNet embedding models with optimized I2_S kernels.

01/15/2026: 📣 Released [BitNet CPU Inference Optimization](https://github.com/microsoft/BitNet/blob/main/src/README.md) — parallel kernel implementations with configurable tiling and embedding quantization support, achieving **1.15x to 2.1x** additional speedup over the original implementation.

05/20/2025: 📣 Released [BitNet Official GPU inference kernel](https://github.com/microsoft/BitNet/blob/main/gpu/README.md) — extending 1-bit inference beyond CPUs.

04/14/2025: 📣 Released [BitNet Official 2B Parameter Model](https://huggingface.co/microsoft/BitNet-b1.58-2B-4T) on Hugging Face — the first official BitNet b1.58 model trained with 4T tokens.

02/18/2025: 📑 [Bitnet.cpp: Efficient Edge Inference for Ternary LLMs](https://arxiv.org/abs/2502.11880) — system-level paper on bitnet.cpp's architecture and design.

11/08/2024: 📑 [BitNet a4.8: 4-bit Activations for 1-bit LLMs](https://arxiv.org/abs/2411.04965) — enabling 4-bit activations for further efficiency gains.

10/21/2024: 📑 [1-bit AI Infra: Part 1.1, Fast and Lossless BitNet b1.58 Inference on CPUs](https://arxiv.org/abs/2410.16144) — the technical report behind bitnet.cpp.

10/17/2024: 📣 bitnet.cpp 1.0 released.

03/21/2024: 📑 [The-Era-of-1-bit-LLMs: Training Tips, Code, FAQ](https://github.com/microsoft/unilm/blob/master/bitnet/The-Era-of-1-bit-LLMs__Training_Tips_Code_FAQ.pdf)

02/27/2024: 📑 [The Era of 1-bit LLMs: All Large Language Models are in 1.58 Bits](https://arxiv.org/abs/2402.17764) — the foundational paper introducing BitNet b1.58.

10/17/2023: 📑 [BitNet: Scaling 1-bit Transformers for Large Language Models](https://arxiv.org/abs/2310.11453) — the original BitNet paper.

</div>

## Overview

bitnet.cpp is the official inference framework for 1-bit LLMs (e.g., BitNet b1.58). It offers a suite of optimized kernels that support **fast** and **lossless** inference of 1.58-bit models on **CPU** and **GPU** (NPU support coming next).

Try it out via this [online demo](https://demo-bitnet-h0h8hcfqeqhrf5gf.canadacentral-01.azurewebsites.net/), or build and run it on your own [CPU](https://github.com/microsoft/BitNet?tab=readme-ov-file#build-from-source) or [GPU](https://github.com/microsoft/BitNet/blob/main/gpu/README.md).

bitnet.cpp achieves speedups of **1.37x** to **5.07x** on ARM CPUs, with larger models experiencing greater performance gains. Additionally, it reduces energy consumption by **55.4%** to **70.0%**, further boosting overall efficiency. On x86 CPUs, speedups range from **2.37x** to **6.17x** with energy reductions between **71.9%** to **82.2%**. Furthermore, bitnet.cpp can run a 100B BitNet b1.58 model on a single CPU, achieving speeds comparable to human reading (5-7 tokens per second), significantly enhancing the potential for running LLMs on local devices. Please refer to the [technical report](https://arxiv.org/abs/2410.16144) for more details.

<img src="./assets/performance.png" alt="performance_comparison" width="800"/>

## Model Releases

### 1. [BitNet-b1.58-2B-4T](https://huggingface.co/microsoft/BitNet-b1.58-2B-4T) - 1-bit Large Language Model

**BitNet-b1.58-2B-4T** is the first official BitNet b1.58 model with **2.4B parameters**, trained on **4 trillion tokens**. It is a ternary (1.58-bit) language model that delivers competitive performance with full-precision models of similar size while enabling significantly faster and more energy-efficient inference.

- **Fast CPU Inference**: Achieves up to **6.17x speedup** on x86 CPUs and **5.07x** on ARM CPUs compared to full-precision models.
- **Energy Efficient**: Reduces energy consumption by up to **82.2%** on x86 and **70.0%** on ARM.
- **GPU Support**: Official GPU inference kernel available for accelerated deployment.
- **Chat-Ready**: Supports conversational mode for interactive use.

[🤗 Hugging Face](https://huggingface.co/microsoft/BitNet-b1.58-2B-4T) | [🔗 Online Demo](https://demo-bitnet-h0h8hcfqeqhrf5gf.canadacentral-01.azurewebsites.net/) | [📄 Technical Report](https://arxiv.org/abs/2410.16144)

<img src="./assets/bitnet_b1.58_2b_benchmark.png" alt="BitNet b1.58 2B Benchmark" width="600"/>

### 2. [BitNet-embedding-0.6B](https://huggingface.co/microsoft/BitNet-embedding-0.6B) - 1-bit Embedding Model

**BitNet-embedding-0.6B** is a **0.6B-parameter** 1-bit embedding model that achieves competitive embedding quality with significantly faster CPU inference. It is the first model to demonstrate that ternary weights can deliver strong performance on embedding tasks.

- **1.42x to 2.28x speedup** over F16 on prefill (8 threads, x86)
- **Lossless Quality**: Competitive embedding quality with 2 bits per weight
- **I2_S Kernel**: Supports optimized I2_S conversion on x86 CPUs

[🤗 Hugging Face](https://huggingface.co/microsoft/BitNet-embedding-0.6B) | [📄 I2_S Guide](docs/bitnet-embeddings-i2s-guide.md)

<img src="./assets/embedding_prefill_0.6B.png" alt="BitNet Embedding 0.6B Prefill Performance" width="600"/>

### 3. [BitNet-embedding-270M](https://huggingface.co/microsoft/BitNet-embedding-270M) - Lightweight 1-bit Embedding Model

**BitNet-embedding-270M** is a compact **270M-parameter** 1-bit embedding model designed for resource-constrained environments, offering fast inference with minimal memory footprint.

- **1.32x to 1.74x speedup** over F16 on prefill (8 threads, x86)
- **Lossless Quality**: Competitive embedding quality with 2 bits per weight
- **Lightweight**: Only 270M parameters for edge deployment scenarios

[🤗 Hugging Face](https://huggingface.co/microsoft/BitNet-embedding-270M) | [📄 I2_S Guide](docs/bitnet-embeddings-i2s-guide.md)

<img src="./assets/embedding_prefill_270M.png" alt="BitNet Embedding 270M Prefill Performance" width="600"/>


## Supported Models

<table>
    <tr>
        <th rowspan="2">Model</th>
        <th rowspan="2">Parameters</th>
        <th rowspan="2">CPU</th>
        <th colspan="3">Kernel</th>
    </tr>
    <tr>
        <th>I2_S</th>
        <th>TL1</th>
        <th>TL2</th>
    </tr>
    <tr>
        <th colspan="6" style="text-align:left;">Official Models</th>
    </tr>
    <tr>
        <td rowspan="2"><a href="https://huggingface.co/microsoft/BitNet-b1.58-2B-4T">BitNet-b1.58-2B-4T</a></td>
        <td rowspan="2">2.4B</td>
        <td>x86</td>
        <td>&#9989;</td>
        <td>&#10060;</td>
        <td>&#9989;</td>
    </tr>
    <tr>
        <td>ARM</td>
        <td>&#9989;</td>
        <td>&#9989;</td>
        <td>&#10060;</td>
    </tr>
    <tr>
        <td rowspan="2"><a href="https://huggingface.co/microsoft/BitNet-embedding-0.6B">BitNet-embedding-0.6B</a></td>
        <td rowspan="2">0.6B</td>
        <td>x86</td>
        <td>&#9989;</td>
        <td>&#10060;</td>
        <td>&#10060;</td>
    </tr>
    <tr>
        <td>ARM</td>
        <td>&#10060;</td>
        <td>&#10060;</td>
        <td>&#10060;</td>
    </tr>
    <tr>
        <td rowspan="2"><a href="https://huggingface.co/microsoft/BitNet-embedding-270M">BitNet-embedding-270M</a></td>
        <td rowspan="2">270M</td>
        <td>x86</td>
        <td>&#9989;</td>
        <td>&#10060;</td>
        <td>&#10060;</td>
    </tr>
    <tr>
        <td>ARM</td>
        <td>&#10060;</td>
        <td>&#10060;</td>
        <td>&#10060;</td>
    </tr>
    <tr>
        <th colspan="6" style="text-align:left;">Community Models</th>
    </tr>
    <tr>
        <td rowspan="2"><a href="https://huggingface.co/1bitLLM/bitnet_b1_58-large">bitnet_b1_58-large</a></td>
        <td rowspan="2">0.7B</td>
        <td>x86</td>
        <td>&#9989;</td>
        <td>&#10060;</td>
        <td>&#9989;</td>
    </tr>
    <tr>
        <td>ARM</td>
        <td>&#9989;</td>
        <td>&#9989;</td>
        <td>&#10060;</td>
    </tr>
    <tr>
        <td rowspan="2"><a href="https://huggingface.co/1bitLLM/bitnet_b1_58-3B">bitnet_b1_58-3B</a></td>
        <td rowspan="2">3.3B</td>
        <td>x86</td>
        <td>&#10060;</td>
        <td>&#10060;</td>
        <td>&#9989;</td>
    </tr>
    <tr>
        <td>ARM</td>
        <td>&#10060;</td>
        <td>&#9989;</td>
        <td>&#10060;</td>
    </tr>
    <tr>
        <td rowspan="2"><a href="https://huggingface.co/HF1BitLLM/Llama3-8B-1.58-100B-tokens">Llama3-8B-1.58-100B-tokens</a></td>
        <td rowspan="2">8.0B</td>
        <td>x86</td>
        <td>&#9989;</td>
        <td>&#10060;</td>
        <td>&#9989;</td>
    </tr>
    <tr>
        <td>ARM</td>
        <td>&#9989;</td>
        <td>&#9989;</td>
        <td>&#10060;</td>
    </tr>
    <tr>
        <td rowspan="2"><a href="https://huggingface.co/collections/tiiuae/falcon3-67605ae03578be86e4e87026">Falcon3 Family</a></td>
        <td rowspan="2">1B-10B</td>
        <td>x86</td>
        <td>&#9989;</td>
        <td>&#10060;</td>
        <td>&#9989;</td>
    </tr>
    <tr>
        <td>ARM</td>
        <td>&#9989;</td>
        <td>&#9989;</td>
        <td>&#10060;</td>
    </tr>
    <tr>
        <td rowspan="2"><a href="https://huggingface.co/collections/tiiuae/falcon-edge-series-6804fd13344d6d8a8fa71130">Falcon-E Family</a></td>
        <td rowspan="2">1B-3B</td>
        <td>x86</td>
        <td>&#9989;</td>
        <td>&#10060;</td>
        <td>&#9989;</td>
    </tr>
    <tr>
        <td>ARM</td>
        <td>&#9989;</td>
        <td>&#9989;</td>
        <td>&#10060;</td>
    </tr>
</table>

❗️**We use existing 1-bit LLMs available on [Hugging Face](https://huggingface.co/) to demonstrate the inference capabilities of bitnet.cpp. We hope the release of bitnet.cpp will inspire the development of 1-bit LLMs in large-scale settings in terms of model size and training tokens.**

## Installation

### Requirements
- python>=3.10
- cmake>=3.22
- clang>=18
    - For Windows users, install [Visual Studio 2022](https://visualstudio.microsoft.com/downloads/). In the installer, toggle on at least the following options(this also automatically installs the required additional tools like CMake):
        -  Desktop-development with C++
        -  C++-CMake Tools for Windows
        -  Git for Windows
        -  C++-Clang Compiler for Windows
        -  MS-Build Support for LLVM-Toolset (clang)
    - For Debian/Ubuntu users, you can download with [Automatic installation script](https://apt.llvm.org/)

        `bash -c "$(wget -O - https://apt.llvm.org/llvm.sh)"`
- conda (highly recommend)

### Build from source

> [!IMPORTANT]
> If you are using Windows, please remember to always use a Developer Command Prompt / PowerShell for VS2022 for the following commands. Please refer to the FAQs below if you see any issues.

1. Clone the repo
```bash
git clone --recursive https://github.com/microsoft/BitNet.git
cd BitNet
```
2. Install the dependencies
```bash
# (Recommended) Create a new conda environment
conda create -n bitnet-cpp python=3.10
conda activate bitnet-cpp

pip install -r requirements.txt
```
3. Build the project
```bash
# Manually download the model and run with local path
huggingface-cli download microsoft/BitNet-b1.58-2B-4T-gguf --local-dir models/BitNet-b1.58-2B-4T
python setup_env.py -md models/BitNet-b1.58-2B-4T -q i2_s

```
<pre>
usage: setup_env.py [-h] [--hf-repo {1bitLLM/bitnet_b1_58-large,1bitLLM/bitnet_b1_58-3B,HF1BitLLM/Llama3-8B-1.58-100B-tokens,tiiuae/Falcon3-1B-Instruct-1.58bit,tiiuae/Falcon3-3B-Instruct-1.58bit,tiiuae/Falcon3-7B-Instruct-1.58bit,tiiuae/Falcon3-10B-Instruct-1.58bit}] [--model-dir MODEL_DIR] [--log-dir LOG_DIR] [--quant-type {i2_s,tl1}] [--quant-embd]
                    [--use-pretuned]

Setup the environment for running inference

optional arguments:
  -h, --help            show this help message and exit
  --hf-repo {1bitLLM/bitnet_b1_58-large,1bitLLM/bitnet_b1_58-3B,HF1BitLLM/Llama3-8B-1.58-100B-tokens,tiiuae/Falcon3-1B-Instruct-1.58bit,tiiuae/Falcon3-3B-Instruct-1.58bit,tiiuae/Falcon3-7B-Instruct-1.58bit,tiiuae/Falcon3-10B-Instruct-1.58bit}, -hr {1bitLLM/bitnet_b1_58-large,1bitLLM/bitnet_b1_58-3B,HF1BitLLM/Llama3-8B-1.58-100B-tokens,tiiuae/Falcon3-1B-Instruct-1.58bit,tiiuae/Falcon3-3B-Instruct-1.58bit,tiiuae/Falcon3-7B-Instruct-1.58bit,tiiuae/Falcon3-10B-Instruct-1.58bit}
                        Model used for inference
  --model-dir MODEL_DIR, -md MODEL_DIR
                        Directory to save/load the model
  --log-dir LOG_DIR, -ld LOG_DIR
                        Directory to save the logging info
  --quant-type {i2_s,tl1}, -q {i2_s,tl1}
                        Quantization type
  --quant-embd          Quantize the embeddings to f16
  --use-pretuned, -p    Use the pretuned kernel parameters
</pre>

## Usage
### Basic usage
```bash
# Run inference with the quantized model
python run_inference.py -m models/BitNet-b1.58-2B-4T/ggml-model-i2_s.gguf -p "You are a helpful assistant" -cnv
```
<pre>
usage: run_inference.py [-h] [-m MODEL] [-n N_PREDICT] -p PROMPT [-t THREADS] [-c CTX_SIZE] [-temp TEMPERATURE] [-cnv]

Run inference

optional arguments:
  -h, --help            show this help message and exit
  -m MODEL, --model MODEL
                        Path to model file
  -n N_PREDICT, --n-predict N_PREDICT
                        Number of tokens to predict when generating text
  -p PROMPT, --prompt PROMPT
                        Prompt to generate text from
  -t THREADS, --threads THREADS
                        Number of threads to use
  -c CTX_SIZE, --ctx-size CTX_SIZE
                        Size of the prompt context
  -temp TEMPERATURE, --temperature TEMPERATURE
                        Temperature, a hyperparameter that controls the randomness of the generated text
  -cnv, --conversation  Whether to enable chat mode or not (for instruct models.)
                        (When this option is turned on, the prompt specified by -p will be used as the system prompt.)
</pre>

### Demo

A demo of bitnet.cpp running a BitNet b1.58 3B model on Apple M2:

https://github.com/user-attachments/assets/7f46b736-edec-4828-b809-4be780a3e5b1

### Benchmark
We provide scripts to run the inference benchmark providing a model.

```  
usage: e2e_benchmark.py -m MODEL [-n N_TOKEN] [-p N_PROMPT] [-t THREADS]  
   
Setup the environment for running the inference  
   
required arguments:  
  -m MODEL, --model MODEL  
                        Path to the model file. 
   
optional arguments:  
  -h, --help  
                        Show this help message and exit. 
  -n N_TOKEN, --n-token N_TOKEN  
                        Number of generated tokens. 
  -p N_PROMPT, --n-prompt N_PROMPT  
                        Prompt to generate text from. 
  -t THREADS, --threads THREADS  
                        Number of threads to use. 
```  
   
Here's a brief explanation of each argument:  
   
- `-m`, `--model`: The path to the model file. This is a required argument that must be provided when running the script.  
- `-n`, `--n-token`: The number of tokens to generate during the inference. It is an optional argument with a default value of 128.  
- `-p`, `--n-prompt`: The number of prompt tokens to use for generating text. This is an optional argument with a default value of 512.  
- `-t`, `--threads`: The number of threads to use for running the inference. It is an optional argument with a default value of 2.  
- `-h`, `--help`: Show the help message and exit. Use this argument to display usage information.  
   
For example:  
   
```sh  
python utils/e2e_benchmark.py -m /path/to/model -n 200 -p 256 -t 4  
```  
   
This command would run the inference benchmark using the model located at `/path/to/model`, generating 200 tokens from a 256 token prompt, utilizing 4 threads.  

For the model layout that do not supported by any public model, we provide scripts to generate a dummy model with the given model layout, and run the benchmark on your machine:

```bash
python utils/generate-dummy-bitnet-model.py models/bitnet_b1_58-large --outfile models/dummy-bitnet-125m.tl1.gguf --outtype tl1 --model-size 125M

# Run benchmark with the generated model, use -m to specify the model path, -p to specify the prompt processed, -n to specify the number of token to generate
python utils/e2e_benchmark.py -m models/dummy-bitnet-125m.tl1.gguf -p 512 -n 128
```

### Convert from `.safetensors` Checkpoints

```sh
# Prepare the .safetensors model file
huggingface-cli download microsoft/bitnet-b1.58-2B-4T-bf16 --local-dir ./models/bitnet-b1.58-2B-4T-bf16

# Convert to gguf model
python ./utils/convert-helper-bitnet.py ./models/bitnet-b1.58-2B-4T-bf16
```

## Acknowledgements

This project is based on the [llama.cpp](https://github.com/ggerganov/llama.cpp) framework. We would like to thank all the authors for their contributions to the open-source community. Also, bitnet.cpp's kernels are built on top of the Lookup Table methodologies pioneered in [T-MAC](https://github.com/microsoft/T-MAC/). For inference of general low-bit LLMs beyond ternary models, we recommend using T-MAC.

### FAQ (Frequently Asked Questions)📌 

#### Q1: The build dies with errors building llama.cpp due to issues with std::chrono in log.cpp?

**A:**
This is an issue introduced in recent version of llama.cpp. Please refer to this [commit](https://github.com/tinglou/llama.cpp/commit/4e3db1e3d78cc1bcd22bcb3af54bd2a4628dd323) in the [discussion](https://github.com/abetlen/llama-cpp-python/issues/1942) to fix this issue.

#### Q2: How to build with clang in conda environment on windows?

**A:** 
Before building the project, verify your clang installation and access to Visual Studio tools by running:
```
clang -v
```

This command checks that you are using the correct version of clang and that the Visual Studio tools are available. If you see an error message such as:
```
'clang' is not recognized as an internal or external command, operable program or batch file.
```

It indicates that your command line window is not properly initialized for Visual Studio tools.

• If you are using Command Prompt, run:
```
"C:\Program Files\Microsoft Visual Studio\2022\Professional\Common7\Tools\VsDevCmd.bat" -startdir=none -arch=x64 -host_arch=x64
```

• If you are using Windows PowerShell, run the following commands:
```
Import-Module "C:\Program Files\Microsoft Visual Studio\2022\Professional\Common7\Tools\Microsoft.VisualStudio.DevShell.dll" Enter-VsDevShell 3f0e31ad -SkipAutomaticLocation -DevCmdArguments "-arch=x64 -host_arch=x64"
```

These steps will initialize your environment and allow you to use the correct Visual Studio tools.
