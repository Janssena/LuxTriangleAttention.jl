# Preferences

Every setting of this package that persists across sessions is a [Preferences.jl](https://github.com/JuliaPackaging/Preferences.jl)
preference of `LuxTriangleAttention`. This page lists all of them.

## Setting a preference

```julia
using Preferences, LuxTriangleAttention
set_preferences!(LuxTriangleAttention, "deterministic_dbias" => true)
```

This writes `LocalPreferences.toml` next to the active project's `Project.toml`:

```toml
[LuxTriangleAttention]
deterministic_dbias = true
```

You can also edit that file by hand (it needs no Julia), and `delete_preferences!(LuxTriangleAttention, "key")` or removing the line
restores the default. `using Preferences` needs Preferences in the active environment.

A **compile-time** preference is read when the package is loaded, so changing it recompiles the package (and its extensions) the next
time you start Julia. (Julia's cache key skips a preference that is not set, so when you edit the file by hand set all three of
`deterministic_dbias`, `scale_in_scores` and `output_residual`; the package warns when it finds it was compiled with other values.) A **run-time** preference takes effect at once. Variants of the built-in kernels are cached on disk; a
compile-time preference that changes a kernel is part of that kernel's cache key where it can be (`deterministic_dbias` is), and
where it cannot be (the CUDA switches below) you must use a fresh cache: `KERNELDISPATCH_CACHE=$(mktemp -d)`.

## All preferences

| Preference | Default | When read | Applies to | What it does |
|:--|:--|:--|:--|:--|
| `tune_lengths` | `[256, 512]` | run time | all backends | The sequence lengths the built-in kernels are tuned for when none is given. Set it with `set_tune_lengths!([256, 512, 768, 1024])`. |
| `deterministic_dbias` | `false` | compile time | `:flash_mma`, all backends | Makes the bias gradient bit-for-bit repeatable, see below. |
| `scale_in_scores` | `true` | compile time | `:flash_mma`, all backends | Applies the `1/√d · log2(e)` factor to the scores in Float32 instead of to `q` before it is rounded to the storage type. Cuts the 16-bit gradient errors by 20-40 % (median); see below. |
| `output_residual` | `false` | compile time | `:flash_mma`, 16-bit storage | The forward also stores what rounding its output dropped, and the backward uses it; see below. Costs one output-sized tensor. |
| `cuda_smem_pad` | `8` | compile time | `:flash_mma`, CUDA | Padding, in elements, of the leading dimension of the shared-memory tiles (`0` is no padding). |
| `cuda_ldmatrix` | `true` | compile time | `:flash_mma`, CUDA | Load the matrix-unit operands with `ldmatrix` instead of scalar loads. |
| `cuda_stage_bias` | `true` | compile time | `:flash_mma`, CUDA | Stage each key tile's pair bias in shared memory in the forward pass. |

The three `cuda_*` switches exist to measure what each shared-memory change contributes; the defaults are the fastest combination
measured on an A40 (`docs/cuda_kernel_speed_improvements.md`, "Phase 1"), so leave them alone unless you are benchmarking.

Two settings that are **not** preferences: `set_trimul_tunables!` overrides the triangle-multiplication tile sizes for the current
process only, and the environment variable `KERNELDISPATCH_CACHE` moves the root of the compiled-kernel cache.

## `deterministic_dbias`

The gradient of the attention bias sums, over the outer axis of the triangle (the other pair index), the score gradients of every outer
slice. The built-in `:flash_mma` kernel runs those slices in parallel and adds them into the same output with float atomics, so the
order of the additions is whatever the GPU scheduler does. Floating-point addition is not associative, so **two runs of the same call can
differ in the last bits of the bias gradient**. (The gradients of `q`, `k` and `v` are not affected: each is written by exactly one thread.)

That does **not** make the result wrong. Every one of those results is a valid rounding of the same sum, and each is within the usual
error of the reference gradient; the accuracy tests pass for all of them. What you lose is reproducibility: two training runs with the same
seed drift apart, a saved gradient cannot be compared bit for bit, and a small change elsewhere cannot be told from atomic noise.

With `deterministic_dbias = true` each outer slice stores its contribution in a partial buffer of its own, and the operation sums the
partials in a fixed order, so repeated calls return identical bits. It is **not more accurate**, only fixed. It costs memory: a
Float32 workspace of `Nq² × Nouter × H × B` elements, for a triangle cubic in the sequence length (0.84 GiB at n = 384, 2 GiB at
n = 512, 6.8 GiB at n = 768, with 4 heads and batch 1). A call that needs more than 8 GiB is refused with an error rather than run out
of memory. The `:default` kernel is not affected by this preference.

## `scale_in_scores`

The attention scores are `q·kᵀ · (1/√d)`, and the kernel works in base 2, so it also needs a factor `log2(e)`. Without this preference the kernel multiplies that factor
into `q` while it stages `q` for the matrix unit, and rounds the product to the storage type: a **second rounding** of `q`, which was already in that type.
With `scale_in_scores = true` (the default), `q` is staged exactly and the factor is applied to each score in Float32 after the matrix product, at the price of one
Float32 multiply per score. Measured on Apple M1 Pro (Float16 and BFloat16, error relative to the rounding floor of the type), the median error of
`dq`, `dk`, `dbias` and `dv` drops to 0.78, 0.74, 0.74 and 0.63 of the default's, and BFloat16 `dv` reaches the floor. It does nothing for Float32 storage on
a backend that computes it at Float32. Measured on an NVIDIA A40 as well: no change in speed (forward 1.004, backward 0.993 of the old kernel's time, against 0.99 for the same build run twice), and the same error reduction (`dq` 3.16 → 2.45, `dk` 2.48 → 1.81, `dv` 2.01 → 1.37, `dbias` 1.83 → 1.31 times the floor, median). It is therefore **on by default**; set it to `false` to get the old double-rounding kernel back.

## `output_residual`

The backward needs `δ = Σ dO·o` for every query, and `o` is stored rounded to the storage type, so `δ` carries that rounding into the gradients of `q`, `k` and the bias.
With `output_residual = true` the forward also stores `e = O − o`, the part of its Float32 result that the rounding dropped (in the storage type, the same size as `o`), and
the backward uses `o + e`. With it, together with `scale_in_scores`, the BFloat16 gradients of `q`, `k` and the bias reach the rounding floor of the type (Apple M1 Pro; Float16
reaches 1.0-1.4×). The price is one extra output-sized tensor kept from the forward to the backward, and one more store per output element. When it is on, `SDPA()(…)` returns
`(output, lse, residual)`; take the output with `first` as the layers do. Float32 storage on a backend that computes it at Float32 has no residual and returns the pair.
