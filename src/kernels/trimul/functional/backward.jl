# The stage kernels `TriMul`'s `:functional` kernel (`TriMulFunctional`) adds to `:default`'s (`default/forward.jl`, `default/backward.jl`).
#
# `:functional` runs each stage once over all T tokens and writes every result to a buffer of its own, so it can be
# traced (jax-mps cannot alias a result to an operand). `:default`'s LayerNorm, GLU and gate kernels already write to
# their own buffers and are reused as they are; its two gate derivatives work in place, so these are their out-of-place
# copies: the same arithmetic, the derivatives written beside the inputs instead of over them.

"""
    trimul_gate_bwd_out!(dV, dG, V, G, dout, bo, bg, n, Val(C), Val(NTE), Val(HB))

[`trimul_gate_bwd!`](@ref) over all `n` tokens, out of place: `dV = dout·σ(g)`, `dG = dout·v·σ(g)(1 − σ(g))`, all `[C, n]`.
"""
@kernel unsafe_indices = true function trimul_gate_bwd_out!(dV, dG, V, G, dout, bo, bg, n::Int32,
    ::Val{C}, ::Val{NTE}, ::Val{HB}) where {C,NTE,HB}
    i = (_i32(@index(Group, Linear)) - Int32(1)) * Int32(NTE) + _i32(@index(Local, Linear)) - Int32(1)
    if i < n * Int32(C)
        c = _srem(i, Int32(C))
        o = Int64(i) + 1
        v = Float32(unsafe_load(V, o))
        g = Float32(unsafe_load(G, o))
        if HB
            v += Float32(unsafe_load(bo, c + 1))
            g += Float32(unsafe_load(bg, c + 1))
        end
        d = Float32(unsafe_load(dout, o))
        s = _sigmoid(g)
        unsafe_store!(dV, eltype(dV)(d * s), o)
        unsafe_store!(dG, eltype(dG)(d * v * s * (1.0f0 - s)), o)
    end
end

"""
    trimul_glu_bwd_out!(dP, P, da, db, bias, mask, n, mmod, Val(H), Val(NTE), Val(HB), Val(HM))

[`trimul_glu_bwd!`](@ref) over all `n` tokens, out of place: the projection's cotangent `dP` (`[n, 4H]`, columns
`du_a`, `du_b`, `dg_a`, `dg_b`) from the projection `P` and the cotangents `da`, `db` of `a`, `b` (`[n, H]`).
"""
@kernel unsafe_indices = true function trimul_glu_bwd_out!(dP, P, da, db, bias, mask, n::Int32, mmod::Int32,
    ::Val{H}, ::Val{NTE}, ::Val{HB}, ::Val{HM}) where {H,NTE,HB,HM}
    i = (_i32(@index(Group, Linear)) - Int32(1)) * Int32(NTE) + _i32(@index(Local, Linear)) - Int32(1)
    if i < n * Int32(H)
        t = _srem(i, n); h = _sdiv(i, n)
        keep = HM ? unsafe_load(mask, _srem(t, mmod) + 1) : true
        pn = Int64(n)
        p0 = Int64(t) + 1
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
        o = Int64(i) + 1
        ga = keep ? Float32(unsafe_load(da, o)) : 0.0f0
        gb = keep ? Float32(unsafe_load(db, o)) : 0.0f0
        sa = _sigmoid(ag); sb = _sigmoid(bg)
        unsafe_store!(dP, eltype(dP)(ga * sa), p0 + pn * h)
        unsafe_store!(dP, eltype(dP)(gb * sb), p0 + pn * (Int32(H) + h))
        unsafe_store!(dP, eltype(dP)(ga * av * sa * (1.0f0 - sa)), p0 + pn * (Int32(2H) + h))
        unsafe_store!(dP, eltype(dP)(gb * bv * sb * (1.0f0 - sb)), p0 + pn * (Int32(3H) + h))
    end
end

# The stages of `:functional`: `:default`'s, with the two gate derivatives swapped for the out-of-place kernels above
# (their argument types and slot order below, the rest `trimul_argtypes`' and `trimul_args`').
trimulf_stage_kernel(stage::Symbol) =
    stage === :gate_bwd ? trimul_gate_bwd_out! : stage === :glu_bwd ? trimul_glu_bwd_out! : trimul_stage_kernel(stage)

function trimulf_argtypes(stage::Symbol, C::Int, H::Int, p, hb::Bool, hm::Bool, ::Type{T}=Float32, ::Type{Ta}=T) where {T,Ta}
    A = AbstractArray{T}
    stage === :gate_bwd && return (A, A, A, A, A, A, A, Int32, Val{C}, Val{p.NTE}, Val{hb})
    stage === :glu_bwd && return (A, A, A, A, A, AbstractArray{Bool}, Int32, Int32, Val{H}, Val{p.NTE}, Val{hb}, Val{hm})
    return trimul_argtypes(stage, C, H, p, hb, hm, T, Ta)
end

trimulf_args(::Val{:gate_bwd}, a, s) = (a.dV, a.dG, a.V, a.G, a.dout, a.bo, a.bg, s.n)
trimulf_args(::Val{:glu_bwd}, a, s) = (a.dP, a.P, a.da, a.db, a.bias, a.mask, s.n, s.mmod)
trimulf_args(stage::Val, a, s) = trimul_args(stage, a, s)
