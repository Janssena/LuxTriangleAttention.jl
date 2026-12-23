# `:default`, attention's `FlashScalar` kernel: the op's `forward`/`backward` for it. How its operands become each binary's
# argument list is `stage_args.jl` (the exact slot order the compiled kernels take); the kernels themselves are `forward.jl` and
# `backward.jl`, their tuning `tune.jl`. A built-in binary records the `signature` it was compiled for (`kernel_argtypes`), and
# a launch whose buffers or scalars have other types is refused by KernelDispatch.

"""
    FlashScalar

`:default`: this package's flash-attention kernel with SCALAR arithmetic, built by [`tune_flash_kernel!`](@ref).

Each thread owns one query. A threadgroup stages a tile of keys and values in local memory and every thread
walks it with ordinary fused multiply-adds, keeping its running softmax state and output row in registers;
the work is spread over queries, never over the matrix units. Contrast [`FlashMMA`](@ref), which computes
the same algorithm on the GPU's matrix units. Both are written in KernelAbstractions; what differs is how
the products are computed. The tuned parameters are the threadgroup size `tg`, the key-tile size `kt` and
the sub-block size `sb` (`attention/`).
"""
struct FlashScalar <: KernelDispatch.AbstractKernel end

KernelDispatch.kernelname(::FlashScalar) = RESERVED_KERNEL_NAME
KernelDispatch.source_tag(::FlashScalar) = kernel_source_tag() * "-" * _KEY_FORMAT

# Each launch's arguments come from `stage_args` (`attention/stage_args.jl`), the one place they are written.

function KernelDispatch.forward(op::SDPA, k::FlashScalar, q0, k0, v0, mask, bias)
    q, kk, v, m, b, d = _sdpa_prep(q0, k0, v0, mask, bias, true)
    a = (; o=OutArray(d.T, _full(d)), lse=OutArray(Float32, _res(d)), q, k=kk, v, bias_t=_pair_t(b, d), mask=m)
    o, lse = call_binary(op, k, :fwd, stage_args(k, Val(:fwd), a, _scalars(d))...;
        key=_key(d), extent=_extent(d))
    return _finish(o, lse, q0)
end

function KernelDispatch.backward(op::SDPA, k::FlashScalar, (q0, k0, v0, mask, bias), (o, lse), (dO, _))
    q, kk, v, m, b, d = _sdpa_prep(q0, k0, v0, mask, bias, true)
    o, dO, lse = reshape(o, _full(d)), _store(d.T, reshape(dO, _full(d))), reshape(lse, _res(d))
    s, key, extent = _scalars(d), _key(d), _extent(d)
    a = (; q, k=kk, v, bias=b, bias_t=_pair_t(b, d), mask=m, dO, lse, delta=_delta(o, dO),
        dq=OutArray(d.T, _full(d)), dk=OutArray(d.T, _full(d)), dv=OutArray(d.T, _full(d)),
        dbias_t=OutArray(Float32, d.hasbias ? (d.Nq, d.Nq, d.H * d.B) : (1,); zero=true))
    dq, dbt = call_binary(op, k, :dq, stage_args(k, Val(:dq), a, s)...; key, extent)
    dk, = call_binary(op, k, :dk, stage_args(k, Val(:dk), a, s)...; key, extent)
    dv, = call_binary(op, k, :dv, stage_args(k, Val(:dv), a, s)...; key, extent)
    db = d.hasbias ? _as(permutedims(dbt, (2, 1, 3)), bias) : nothing
    return (_as(dq, q0), _as(dk, k0), _as(dv, v0), nothing, db)
end
