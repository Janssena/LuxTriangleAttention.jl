<p align="left">
  <a href="https://github.com/Janssena/LuxTriangleAttention.jl/actions/workflows/test.yml"><img src="https://github.com/Janssena/LuxTriangleAttention.jl/actions/workflows/test.yml/badge.svg?branch=main" alt="CPU tests"></a>
  <a href="https://janssena.github.io/LuxTriangleAttention.jl/stable/"><img src="https://img.shields.io/badge/docs-stable-blue.svg" alt="Documentation (stable)"></a>
  <a href="https://janssena.github.io/LuxTriangleAttention.jl/dev/"><img src="https://img.shields.io/badge/docs-dev-blue.svg" alt="Documentation (dev)"></a>
  <a href="https://github.com/Janssena/LuxTriangleAttention.jl/actions/workflows/docs.yml"><img src="https://github.com/Janssena/LuxTriangleAttention.jl/actions/workflows/docs.yml/badge.svg?branch=main" alt="Documentation build"></a>
  <a href="https://julialang.org"><img src="https://img.shields.io/badge/Julia-1.12-9558B2?logo=julia&logoColor=white" alt="Julia 1.12"></a>
</p>

# LuxTriangleAttention.jl

<p align="center">
  <img src="assets/logo.svg" alt="LuxTriangleAttention.jl logo" width="200">
</p>

Triangle Attention and Triangle Multiplication layers for [Lux.jl](https://github.com/LuxDL/Lux.jl), built for protein structure prediction models such as AlphaFold and Boltz.

## Benchmarks

Forward pass of `TriangleMultiplication`, `TriangleAttention` and the pair-bias `Attention` layer over the number of residues N, at
AlphaFold3's sizes (pair width 128, 4 attention heads of 32, `Float32`, batch of 1), against AlphaFold3's PyTorch layers on the
same GPU. Every output is compared with PyTorch on the CPU before it is timed (relative error below 1e-6 for everything compared).
Median of 10 runs; lower is better.

| Method | |
|---|---|
| `julia_gpu` | the Julia layer, eagerly, on the GPU (Metal.jl) |
| `julia_gpu_kernel` | the same with our KernelAbstractions GPU kernels |
| `torch_gpu` | PyTorch on the GPU (MPS) |
| `xla_cpu` | the layer compiled by Reactant and run on CPU |
| `xla_gpu`, `xla_gpu_kernel` | the layer compiled by Reactant, run on GPU (jax-mps PJRT plugin), using our KernelAbstractions gpu kernels |

<p align="center">
  <img src="assets/bench_triangleattention_alphafold3_starting__mask.png" alt="Triangle attention, starting node, with a mask" width="48%">
  <img src="assets/bench_trianglemultiplication_alphafold3_outgoing__no_mask.png" alt="Triangle multiplication, outgoing" width="48%">
</p>

- **Triangle multiplication, N=1024:** Reactant on the GPU takes 374 ms, PyTorch 672 ms and the eager Julia layer 1192 ms.
- **Triangle attention:** without the fused kernel the scores take `4·H·N³` bytes, so the unfused paths stop around N=768 (above
  N=768 the benchmark skips them). With it, Reactant on the GPU takes 402 ms at N=768 and 820 ms at N=1024 (starting node, with a mask), against
  1247 ms for PyTorch at N=768.
- Eager Julia on the GPU is mostly the slowest GPU method here (with the kernel it is on par with PyTorch for triangle attention at
  N=768); compiling the layer with Reactant is the fast path.

System info:

```
System Version: macOS 26.6 (25G72)
Kernel Version: Darwin 25.6.0
Model Name: MacBook Pro
Model Identifier: MacBookPro18,1
Chip: Apple M1 Pro
Memory: 32 GB
```

Reproduce with `julia --project=test test/triangle_attention.bench.jl` (likewise `triangle_multiplication.bench.jl` and
`attention.bench.jl`); results go to `test/results.layers.csv` and `julia --project=test test/plot_bench.jl` redraws the plots.
Sequence lengths, methods and the GPU (`metal` or `cuda`) are set by environment variables, listed in `test/bench_utils.jl`.

## Features

- **Triangle Attention** — Starting and Ending axial attention with triangle bias (AlphaFold2 Algorithms 13 & 14).
- **Triangle Multiplication** — Outgoing and Incoming triangle multiplication (AlphaFold2 Algorithms 11 & 12).
- Built natively on `Lux.jl`, using `Lux.scaled_dot_product_attention` and `Lux.batched_matmul` for performance.
- Gated attention and Gated Linear Units (GLU / SwiGLU) support.
- Fused flash-attention kernels for Apple (Metal) and NVIDIA (CUDA) GPUs, scalar and on the matrix units, in Float32, Float16 and BFloat16; see [GPU backends](#gpu-backends).
- Numerically verified against reference PyTorch implementations (AlphaFold2, AlphaFold3, Boltz2) across precisions and input configurations.

## Installation

```julia
using Pkg
Pkg.add("LuxTriangleAttention")
```

## GPU backends

The fused attention kernels (`use_kernel=static(true)`, see the [fused kernels tutorial](https://janssena.github.io/LuxTriangleAttention.jl/dev/tutorials/2-fused-kernels/)) run on Apple GPUs and on NVIDIA GPUs. Load the package for your GPU next to this one and the kernels are found by themselves (they are Julia package extensions):

```julia
using Lux, LuxTriangleAttention, Metal   # Apple GPU
using Lux, LuxTriangleAttention, CUDA    # NVIDIA GPU, sm_80 (Ampere) and newer for the tensor-core kernel
```

| | Metal | CUDA |
|:--|:--|:--|
| `:default`, the scalar flash kernel | Float32, Float16, BFloat16 | Float32, Float16, BFloat16 |
| `:flash_mma`, the matrix-unit kernel | 8×8 `simdgroup_matrix` products | tensor cores (`mma.sync` m16n8k16), Ampere (sm_80) and newer |
| `:flash_mma` head dimension | a multiple of 8 | a multiple of 16; other heads (the AlphaFold size 8) run `:default` |
| `:flash_mma` Float32 data | computed in Float32 | computed at Float16, see below |

Select the matrix-unit kernel with `use_kernel!(SDPA, :flash_mma)`; `:default` runs otherwise. Both keep every accumulator in Float32 and return the types you passed in.

- **Float32 on an NVIDIA GPU.** The tensor cores take 16-bit operands, so `:flash_mma` rounds Float32 inputs to Float16 inside the call (values beyond ±65504 saturate instead of overflowing, so a bias of `-1e9` still means "masked") and returns Float32. Expect Float16-level accuracy (about 1e-3 relative); `:default` keeps Float32 exact.
- **Unsupported cases run `:default`** with a one-time message: a head dimension the matrix units cannot contract over, a type they cannot take, a GPU older than sm_80.
- **Tuning.** The first call for a data type, head dimension and length tunes the kernel on your device (seconds to minutes, verified against a reference) and caches the result under `~/.cache/KernelDispatch` (`KERNELDISPATCH_CACHE` moves it). Tune ahead of time with `tune_flash_kernel!` / `tune_flash_mma!`, and always before compiling with Reactant, which cannot tune mid-trace. Give concurrent sessions their own cache directory: they otherwise delete each other's binaries.
- **Speed.** On an NVIDIA A40 (triangle attention shapes, 4 heads, n = 128–384) `:flash_mma` is 1.5–2.3× faster than `:default` in Float16 and 2.4–4.4× in BFloat16, forward; the backward gains are 1.7–3.3×. Float32 gains 1.1–1.6× (including the conversions). The kernels reach roughly 10–17 TFLOP/s there, well below the tensor-core peak: this is a first version, written for correctness. The benchmark is `test/bench/kernels/cuda.bench.jl`.
- **Compiling with Reactant on NVIDIA.** Fused kernels in a Reactant-compiled program need KernelDispatch 0.2.1 or newer (this package requires 0.3), which
  declares the custom call's operand layouts (0.2.0 does not, and XLA can then hand the kernel a transposed bias: the result
  is wrong, silently). XLA also multiplies Float32 matrices at TF32 precision by default; the [Reactant tutorial](https://janssena.github.io/LuxTriangleAttention.jl/dev/tutorials/3-reactant/) shows how to ask for full Float32.
- **Other backends.** KernelDispatch.jl also has a ROCm tag. A backend is a handful of methods (device limits, an array constructor, an atomic add and the matrix-unit hooks, `ext/LuxTriangleAttentionCUDAExt/` is the template).

## Quick Start

### Triangle Attention

```julia
using Lux, LuxTriangleAttention, Random

# [Channels, Ni, Nj, Batch]
x = randn(Float32, 64, 32, 32, 1)

model = TriangleAttention(
    64,      # input channels
    32,      # head dimension
    4;       # number of heads
    is_starting=true # true for Starting Node, false for Ending Node
)

rng = Random.default_rng()
ps, st = Lux.setup(rng, model)

y, st = model(x, ps, st)
```

### Triangle Multiplication

```julia
model = TriangleMultiplication(
    64,      # input channels
    128,     # hidden channels
    is_outgoing=true # true for Outgoing, false for Incoming
)

y, st = model(x, ps, st)
```

## Layer Details

### Triangle Attention
Axial attention over the pair representation, incorporating a triangle bias:
- **Starting Node**: attends over the $j$ dimension.
- **Ending Node**: attends over the $i$ dimension.

Input shape is `[C, Ni, Nj, B]`, queries are `[D, H, Ni, Nj, B]`. This implementation attends over the **3rd** dimension (`token_dim=3`), which differs from some Python implementations (e.g. AlphaFold, Boltz) that attend over the 4th.

### Triangle Multiplication
Updates the pair representation by combining edges sharing a common node:
- **Outgoing**: $`\mathbf{z}_{ij} = \sum_k \mathbf{a}_{ik} \odot \mathbf{b}_{jk}`$
- **Incoming**: $`\mathbf{z}_{ij} = \sum_k \mathbf{a}_{ki} \odot \mathbf{b}_{kj}`$

On a GPU, `TriangleMultiplication(...; use_kernel=true)` runs a staged, memory-lean forward (the `TriMul` op): vendor
GEMMs for the products, fused kernels for the LayerNorms, gates and mask, over blocks of tokens. On an Apple M1 Pro it
needs about 5× less peak memory than the plain layer and is 1.7–2.4× faster (N = 256–1024). It covers Float32, Float16
and BFloat16 data (gradients: Float32); anything else runs the plain forward. Under Reactant on Metal the default hands over to a
second kernel, `:functional`, which can be traced forward and backward (elsewhere a trace runs the plain layer;
`use_kernel!(TriMul, :functional)` selects it explicitly).

## Masking and Bias

### Boolean Masking
Masks of shape `[N, B]`, `[Ni, Nj, B]`, or `[N, S, B]` are reshaped automatically to fit the internal attention score format.

```julia
# Sequence padding mask, [N, B]
mask = rand(Bool, 32, 1)
y, st = model((; x, mask), ps, st)

# Pairwise mask, [Ni, Nj, B]
mask_ij = rand(Bool, 32, 32, 1)
y, st = model((; x, mask=mask_ij), ps, st)
```

### Attention Bias and Layouts (`prep_bias`)

`prep_bias` shapes a custom attention bias tensor according to the `Attention` layer's `bias_layout`:

- **`bias_layout=:qk`** — symmetric/triangle layout, used by `TriangleAttention`. Input `[C, Ni, Nj, B]`, bias `[H, Ni, Nj, B]`, permuted internally to `[Ni, Nj, H, 1, B]`.
- **`bias_layout=:kq`** — asymmetric/pair layout, matching the `AttentionPairBias` module in the AlphaFold3/Boltz Python references. Input `[C, N, S, B]`, bias `[H, Nq, Nk, B]`, permuted/transposed internally to `[Nk, Nq, H, 1, B]`.

```julia
x = randn(Float32, 16, 32, 32, 1)
bias = randn(Float32, 4, 32, 32, 1)

bias_qk = prep_bias(bias, x, :qk) # [Ni, Nj, Heads, 1, Batch]
bias_kq = prep_bias(bias, x, :kq) # [Nj, Ni, Heads, 1, Batch]

# Or pass through the layer directly (prep_bias is called internally)
y, st = model((; x, bias), ps, st)
```

## Custom kernels

The kernel machinery — registry, selection, eager launch, embedding a kernel in a Reactant-compiled
program, the Enzyme rule — lives in [KernelDispatch.jl](https://github.com/Janssena/KernelDispatch.jl) (a registered package, `0.3`), where attention is one declared
op, `SDPA`. KernelDispatch is generic: the same declaration mechanism works for any operation.

Bringing your own compiled forward/backward attention kernels (`.metallib`, `.cubin`/`.ptx`) is covered in the
[documentation](https://janssena.github.io/LuxTriangleAttention.jl/dev/tutorials/5-custom-kernels/): the
kernel type and its `forward`/`backward`, the argument-type `signature`, and pinning your argument lists. The
shapes, element types and offsets your kernel reads are on the
[Kernel operands](https://janssena.github.io/LuxTriangleAttention.jl/dev/kernel-operands/) page.

## Documentation

| | |
|:--|:--|
| [Layers, masks and bias](https://janssena.github.io/LuxTriangleAttention.jl/dev/tutorials/1-layers/) | the layers, boolean masks, `prep_bias` and the `:qk` / `:kq` layouts |
| [Fused attention kernels](https://janssena.github.io/LuxTriangleAttention.jl/dev/tutorials/2-fused-kernels/) | `use_kernel`, the built-in kernels, tuning and persisting the result |
| [Compiling with Reactant](https://janssena.github.io/LuxTriangleAttention.jl/dev/tutorials/3-reactant/) | `@compile`, `chunk_size` and keeping the chunk loop rolled |
| [Half precision](https://janssena.github.io/LuxTriangleAttention.jl/dev/tutorials/4-half-precision/) | Float16 / BFloat16 and the contraction modes |
| [Your own attention kernel](https://janssena.github.io/LuxTriangleAttention.jl/dev/tutorials/5-custom-kernels/) | registering a `.metallib` or `.cubin` |
| [Preferences](https://janssena.github.io/LuxTriangleAttention.jl/dev/preferences/) | every setting that persists across sessions: tuning lengths, deterministic bias gradient, the CUDA kernel switches |
| [API reference](https://janssena.github.io/LuxTriangleAttention.jl/dev/api/) | every exported and public name |

## Testing

The tests are in `test/` and mirror `src/`: `test/layers/attention.test.jl` tests `src/layers/attention.jl`,
`test/layers/attention.af2.test.jl` compares the same layer with AlphaFold2's PyTorch version (also `af3`, `boltz2`),
`attention.gpu.test.jl` needs the machine's GPU (Metal or CUDA; the tests use only the names its adapter in
`test/ext/<backend>/backend.jl` defines). What is traced by Reactant is in `test/ext/reactant/`, and what is specific to one GPU
backend in `test/ext/<backend>/`. A run can be limited by *component* (the src file, or a group: `kernels`,
`layers`, `ext`), by *backend* (`cpu`, `gpu`, `reactant`) and by Python *model*; the axes combine:

```
julia --project=test test/runtests.jl                        # everything
julia --project=test test/runtests.jl kernels gpu            # the kernel tests that run on the GPU
julia --project=test test/runtests.jl attention af3 cpu      # AlphaFold3 attention parity, on the host
```

From Julia, `Pkg.test("LuxTriangleAttention"; test_args=["attention", "cpu"])`. The pkg REPL's `test` takes no arguments;
set `ENV["LTA_TEST"] = "attention cpu"` first. The parity units compare with the outputs of the Python references, recorded in `test/fixtures/python/` (the lazy artifact
`python_fixtures`, downloaded on first use); Python itself only runs to record them again, see `test/python/README.md`. The GPU is found when a `gpu` unit is selected
(`LTA_TEST_GPU=none|metal|cuda` overrides it), the traced kernel tests run only if one was found, and without one those
units are skipped with a note. On Metal, tracing kernels needs the jax-mps PJRT plugin: set `JAX_MPS_PLUGIN` to the path of
`libpjrt_plugin_mps.dylib` (there is no default location), otherwise those tests are skipped with a warning; the eager Metal
tests do not need it. NVIDIA GPUs need nothing extra: Reactant's own client is used. Run the GPU suites with a private kernel cache, `KERNELDISPATCH_CACHE=$(mktemp -d)`: the tuned
binaries are a shared on-disk registry, and two concurrent sessions delete each other's. The tokens and how they combine are documented in `test/sections.jl`.

## License
GNU General Public License
