# The stage kernels of `TriMul`'s `:default` kernel (`TriMulBlocked`, `default/kernel.jl`): everything of a
# `TriangleMultiplication` forward that is not a matrix product. The products themselves are vendor GEMMs
# (`mul!`, `_contract`) run by the host code between these launches.
#
# Backend-agnostic, like `attention/default/forward.jl`, and written under the same conventions (see its header):
#   * buffers are RAW POINTERS, read with `unsafe_load` and written with `unsafe_store!`, so the binary's ABI is the
#     plain one a custom call binds;
#   * the grid is 1-D and the kernel decodes its own indices;
#   * no code that can throw: runtime conversions are `_i32`, runtime division `_sdiv` / `_srem` (CUDA binaries
#     are built without the state an exception needs, and are refused otherwise);
#   * index arithmetic is Int32 (64-bit `÷` and `%` are emulated on GPUs and were half the elementwise time on
#     Metal); only the final linear offsets are Int64, so a large `C·N²·B` cannot overflow.
#
# Layouts (T = N²·B tokens, token t = i + N·j + N²·b, 0-based):
#   x, out      [C, T]  channel-first (the layer's own layout)
#   a, b, X     [T, H]  token-major: column h is the B contiguous [N, N] planes `_contract` takes
#   blocks      a block of n ≤ nb tokens from t0 on: xn / y channel-first [D, n], P token-major [n, 4H],
#               V / G channel-first [C, n]
#
# Storage is Float32, Float16 or BFloat16 (the element type of each buffer); ALL arithmetic is Float32: loads widen,
# stores narrow (`eltype(y)(v)`), and every reduction and statistic is Float32 whatever the storage.

"""
    trimul_ln!(y, x, γ, β, t0, n, ldx, eps, Val(D), Val(TB), Val(NT), Val(TOKMAJ))

LayerNorm over `D` channels of the `n` tokens `t0 + 1 … t0 + n` of `x`, written channel-first to the block
`y[:, 1:n]`. The source is channel-first `x[d, t]` (`TOKMAJ = false`, the input `x`) or token-major `x[t, d]`
with leading dimension `ldx` (`true`, the contraction result `X`). A group of `NT` threads handles `TB` tokens:
it stages the `[D, TB]` tile in local memory (padded by one row against bank conflicts), so both the read and
the write are coalesced whichever layout the source has, then reduces each token's mean and variance with
`NT ÷ TB` threads per token. Two-pass statistics, like `Lux.LayerNorm`.

No private value lives across a `@synchronize` (KernelAbstractions' semantics: its CPU backend splits the
kernel there); each segment re-derives the thread's indices.
"""
@kernel unsafe_indices = true function trimul_ln!(y, x, γ, β, t0::Int32, n::Int32, ldx::Int32, eps::Float32,
    ::Val{D}, ::Val{TB}, ::Val{NT}, ::Val{TOKMAJ}) where {D,TB,NT,TOKMAJ}
    tile = @localmem Float32 (D + 1, TB)
    part = @localmem Float32 (NT ÷ TB, TB)
    stat = @localmem Float32 (2, TB)

    tid = _i32(@index(Local, Linear)) - Int32(1)
    tb0 = (_i32(@index(Group, Linear)) - Int32(1)) * Int32(TB)
    e = tid
    while e < Int32(D * TB)
        if TOKMAJ                                  # consecutive threads on tokens: coalesced along t
            tt = _srem(e, Int32(TB)); d = _sdiv(e, Int32(TB))
        else                                       # consecutive threads on channels
            d = _srem(e, Int32(D)); tt = _sdiv(e, Int32(D))
        end
        t = tb0 + tt
        v = 0.0f0
        if t < n
            g = Int64(t0 + t)
            v = Float32(TOKMAJ ? unsafe_load(x, g + Int64(ldx) * d + 1) : unsafe_load(x, Int64(D) * g + d + 1))
        end
        @inbounds tile[d + 1, tt + 1] = v
        e += Int32(NT)
    end
    @synchronize

    tid = _i32(@index(Local, Linear)) - Int32(1)
    tok = _srem(tid, Int32(TB)); p = _sdiv(tid, Int32(TB))       # token `tok`, channels p, p + NT÷TB, …
    s = 0.0f0
    d = p
    while d < Int32(D)
        s += @inbounds tile[d + 1, tok + 1]
        d += Int32(NT ÷ TB)
    end
    @inbounds part[p + 1, tok + 1] = s
    @synchronize

    tid = _i32(@index(Local, Linear)) - Int32(1)
    if tid < Int32(TB)
        s = 0.0f0
        for q in 1:(NT ÷ TB)
            s += @inbounds part[q, tid + 1]
        end
        @inbounds stat[1, tid + 1] = s / Float32(D)
    end
    @synchronize

    tid = _i32(@index(Local, Linear)) - Int32(1)
    tok = _srem(tid, Int32(TB)); p = _sdiv(tid, Int32(TB))
    μ = @inbounds stat[1, tok + 1]
    s = 0.0f0
    d = p
    while d < Int32(D)
        δ = @inbounds(tile[d + 1, tok + 1]) - μ
        s += δ * δ
        d += Int32(NT ÷ TB)
    end
    @inbounds part[p + 1, tok + 1] = s
    @synchronize

    tid = _i32(@index(Local, Linear)) - Int32(1)
    if tid < Int32(TB)
        s = 0.0f0
        for q in 1:(NT ÷ TB)
            s += @inbounds part[q, tid + 1]
        end
        @inbounds stat[2, tid + 1] = inv(Base.sqrt_llvm(s / Float32(D) + eps))
    end
    @synchronize

    tid = _i32(@index(Local, Linear)) - Int32(1)
    tb0 = (_i32(@index(Group, Linear)) - Int32(1)) * Int32(TB)
    e = tid
    while e < Int32(D * TB)
        d = _srem(e, Int32(D)); tt = _sdiv(e, Int32(D)); t = tb0 + tt
        if t < n
            v = @inbounds (tile[d + 1, tt + 1] - stat[1, tt + 1]) * stat[2, tt + 1]
            unsafe_store!(y, eltype(y)(v * Float32(unsafe_load(γ, d + 1)) + Float32(unsafe_load(β, d + 1))), Int64(D) * t + d + 1)
        end
        e += Int32(NT)
    end
end

@inline _sigmoid(x::Float32) = inv(1.0f0 + exp(-x))

"""
    trimul_glu!(a, b, P, bias, mask, t0, n, lda, mmod, Val(H), Val(NTE), Val(HB), Val(HM))

The gated, masked `a` and `b` of a block, from its projection `P` (`[n, 4H]`, columns `a` values, `b` values, `a`
gates, `b` gates — the rows of the fused `glu_ab` weight): `a[t, h] = keep·(P[t, h] + b₁)·σ(P[t, 2H+h] + b₃)` and
the same for `b` with columns `H+h` and `3H+h`, written token-major into `a`/`b` (leading dimension `lda`) at
token `t0 + t`. `keep = mask[(t0 + t) % mmod]`: a `[N, N, B]` mask has `mmod = N²·B`, a shared `[N, N]` one
`mmod = N²`. `HB`: add the bias; `HM`: read the mask. One thread per (token, channel), consecutive threads on
tokens, so every read and write is coalesced.
"""
@kernel unsafe_indices = true function trimul_glu!(a, b, P, bias, mask, t0::Int32, n::Int32, lda::Int32,
    mmod::Int32, ::Val{H}, ::Val{NTE}, ::Val{HB}, ::Val{HM}) where {H,NTE,HB,HM}
    i = (_i32(@index(Group, Linear)) - Int32(1)) * Int32(NTE) + _i32(@index(Local, Linear)) - Int32(1)
    if i < n * Int32(H)
        tt = _srem(i, n); h = _sdiv(i, n); t = t0 + tt
        keep = HM ? unsafe_load(mask, _srem(t, mmod) + 1) : true
        pn = Int64(n)
        p0 = Int64(tt) + 1
        av = Float32(unsafe_load(P, p0 + pn * h))
        bv = Float32(unsafe_load(P, p0 + pn * (Int32(H) + h)))
        ag = Float32(unsafe_load(P, p0 + pn * (Int32(2H) + h)))
        bg = Float32(unsafe_load(P, p0 + pn * (Int32(3H) + h)))
        if HB
            av += Float32(unsafe_load(bias, h + 1))
            bv += Float32(unsafe_load(bias, Int32(H) + h + 1))
            ag += Float32(unsafe_load(bias, Int32(2H) + h + 1))
            bg += Float32(unsafe_load(bias, Int32(3H) + h + 1))
        end
        o = Int64(t) + Int64(lda) * h + 1
        unsafe_store!(a, eltype(a)(keep ? av * _sigmoid(ag) : 0.0f0), o)
        unsafe_store!(b, eltype(b)(keep ? bv * _sigmoid(bg) : 0.0f0), o)
    end
end

"""
    trimul_gate!(out, V, G, bo, bg, t0, n, Val(C), Val(NTE), Val(HB))

The gated output of a block: `out[c, t0 + t] = (V[c, t] + b_o[c])·σ(G[c, t] + b_g[c])`, all channel-first, one
thread per element, consecutive threads on channels. `V` is the output projection of the normalised contraction,
`G` the gate projection of the normalised input; `HB` adds their biases.
"""
@kernel unsafe_indices = true function trimul_gate!(out, V, G, bo, bg, t0::Int32, n::Int32,
    ::Val{C}, ::Val{NTE}, ::Val{HB}) where {C,NTE,HB}
    i = (_i32(@index(Group, Linear)) - Int32(1)) * Int32(NTE) + _i32(@index(Local, Linear)) - Int32(1)
    if i < n * Int32(C)
        c = _srem(i, Int32(C)); tt = _sdiv(i, Int32(C))
        v = Float32(unsafe_load(V, Int64(i) + 1))
        g = Float32(unsafe_load(G, Int64(i) + 1))
        if HB
            v += Float32(unsafe_load(bo, c + 1))
            g += Float32(unsafe_load(bg, c + 1))
        end
        unsafe_store!(out, eltype(out)(v * _sigmoid(g)), Int64(C) * (t0 + tt) + c + 1)
    end
end

# --- the backward stages ------------------------------------------------------------------------------------------------
#
# The backward recomputes the forward's `xn`, `y`, `V`, `G`, `P` block by block (it keeps only `a`, `b` and `X`), so it
# reuses the forward stage kernels above for that, and these four for the derivatives. The matrix products of the
# backward (weight and input gradients) are vendor GEMMs again, between the launches (`default/kernel.jl`).
