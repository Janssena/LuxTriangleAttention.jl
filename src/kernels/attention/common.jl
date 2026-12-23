# What the built-in attention kernels (`FlashScalar`, `FlashMMA`) share: how a call is keyed and sized, the variant lookup, building
# a missing variant, and which kernel runs by default.

const BuiltinKernel = Union{FlashScalar,FlashMMA}

const RESERVED_KERNEL_NAME = :default
# What runs unless `use_kernel!` says otherwise: `:default`, or the kernel the package preference
# `kernel.sdpa` names (`KernelDispatch.set_default_kernel!(SDPA, :flash_mma)`).
KernelDispatch.@default_kernel SDPA FlashScalar() FlashMMA()
# The variant-key format is part of what a manifest means: bumped when `_key`'s shape or the binaries'
# launch description changes, so an old manifest is dropped (and the kernel re-tuned on demand) rather
# than misread. k3: launch size from `KernelBinary.tile` (KernelDispatch' `extent`), `is_ka` replaces `ka`.
# k4: the length element is the tuned length itself (was a power-of-two bucket).
# k5: KernelDispatch 0.2 — every binary records its `signature` and a launch is checked against it. A
# variant registered before has none (it loads unchecked and warns on its first launch), so those are
# dropped and re-tuned rather than kept.
# k6: a variant's binaries also record the tuned point as their `params` (`build_stage`).
# k7: `:flash_mma`'s forward takes the output-residual buffer `e` after `lse`.
const _KEY_FORMAT = "k7"

# --- the built-in kernels -------------------------------------------------------------------------

# Variant key: storage type, head dim, sequence length, and whether a bias / mask is present —
# absent-operand specialisations are separate binaries, so they are separate variants. A call keys
# on its own length; the variants are keyed on the lengths they were tuned for (`tune_lengths`), and
# `nearest` picks the closest. Not the outer
# extent or head count: measured on an M1 Pro over triangle, MSA-row and plain-sequence shapes, the
# best configuration chosen per (device, dtype, dim) and length costs at most ~10% against one tuned
# per geometry (mean ≤3%), so geometry is not worth a tuning dimension (docs/done/FEATURE_flash_mma.md).
_key(d) = (nameof(d.T), d.hd, d.Nq, d.hasbias, d.hasmask)

# The launch size every built-in stage covers: one row per query, every outer row and head slice. A
# binary's `tile` is `(rows, 1, 1)`, its queries per group, so it launches `(cld(Nq, rows), Nj, H·B)`.
_extent(d) = (d.Nq, d.Nj, d.H * d.B)

"""
    nearest(::SDPA, ::BuiltinKernel, keys, key)

The variant for a call with no exact one: same dtype, head dim and bias/mask presence (a different
ABI or binary is never substituted), then the tuned length closest to the call's, ties to the larger.
Every variant computes every length; the length only decides which tuning fits best.
"""
function KernelDispatch.nearest(::SDPA, ::BuiltinKernel, keys, key)
    cands = [k for k in keys if length(k) == length(key) &&
                                (k[1], k[2], k[4], k[5]) == (key[1], key[2], key[4], key[5])]
    isempty(cands) && return nothing
    return argmin(k -> (abs(k[3] - key[3]), -k[3]), cands)
end

# The storage type a variant key names (`nameof(T)`): BFloat16 is BFloat16s.jl's (`Core.BFloat16` from Julia 1.12), which `Base`
# does not export on every Julia version.
_storage_type(name::Symbol) = name === :BFloat16 ? BFloat16 : getfield(Base, name)

# No variant at all for this dtype, head dim and bias/mask presence: tune the default lengths now
# (`tune_lengths`) — the kernels are ours, and a fresh install should just work. Never mid-trace:
# tuning is eager device work the tracer would capture.
function KernelDispatch.build!(::SDPA, k::BuiltinKernel, key)
    T, dim, n = _storage_type(key[1]), key[2], key[3]
    name, ls = KernelDispatch.kernelname(k), tune_lengths()
    tune = (k isa FlashScalar ? "tune_flash_kernel!" : "tune_flash_mma!") * "($ls; dim=$dim, T=$T)"
    KernelDispatch.tracing() && throw(ErrorException(
        "no compiled `:$name` kernel for (T=$T, dim=$dim), and it cannot be built during tracing — " *
        "compiling it runs eager device work, which the tracer would capture. Run `$tune` before " *
        "compiling (any lengths: a call runs the closest tuned one)."))
    @info "Tuning `:$name` for dim=$dim, T=$T at lengths $ls (the call has n=$n; it runs the closest). " *
          "This runs once and is cached; call `$tune` ahead of time to avoid it here, and " *
          "`set_tune_lengths!` to change the default lengths."
    tune!(k, ls; dim, T)
    return nothing
end

_attention_variant_key(k::BuiltinKernel, ::Type{T}, dim, n; hasbias=true, hasmask=true) where {T} =
    (nameof(T), Int(dim), Int(n), hasbias, hasmask)

# Julia keys its precompile cache on the compile-time preferences that are SET (an unset one adds nothing to the hash), so with
# one left unset a build made with another value can be reused. Compare what was compiled with what is set now.
_compiled_preferences() = (deterministic_dbias=(DET_DBIAS, false), scale_in_scores=(SCALE_IN_SCORES, true),
    output_residual=(OUTPUT_RESID, false))      # (compiled value, default)

function check_compiled_preferences(compiled=_compiled_preferences())
    cache = joinpath(DEPOT_PATH[1], "compiled", "v$(VERSION.major).$(VERSION.minor)", "LuxTriangleAttention")
    for (key, (value, default)) in pairs(compiled)
        want = Preferences.load_preference(@__MODULE__, String(key), default)
        want == value || @warn "LuxTriangleAttention was compiled with $key = $value, but the preference is $want: Julia reused a " *
                               "stale precompile cache. Set all three of deterministic_dbias, scale_in_scores and output_residual " *
                               "in LocalPreferences.toml, or delete `$cache`."
    end
end
