# The layer's parameters as the kernels read them, and the gradients assembled back in the layer's own layout (the inverse).

# --- the parameters, as the kernel reads them --------------------------------------------------------------------------

# A LayerNorm's scale and bias as vectors. `LayerNormNoBias` keeps its (zero) bias frozen in the state.
function _ln_affine(p, s)
    γ = vec(p.scale)
    haskey(p, :bias) && return γ, vec(p.bias)
    fp = s isa NamedTuple ? get(s, :frozen_params, (;)) : (;)
    # The state need not have been cast with the parameters (`Lux.f16(ps)` leaves it): the kernel wants one type.
    T = realtype(eltype(γ))
    return γ, haskey(fp, :bias) ? T.(vec(fp.bias)) : KernelDispatch.device_zeros(γ, T, length(γ))
end

# The `a`/`b` projection as ONE `[4H, C]` weight with rows (a values, b values, a gates, b gates), and its bias (or
# `nothing`). The default layout (`fused = fused_glu = true`) IS that weight, so it is used as is; the others are
# assembled, a copy of `4H·C` numbers per call.
_ab_weight(core::TriMulCore{True}, pc) = _fused_ab_weight(core.glu_ab.layer, pc.glu_ab)
_fused_ab_weight(::GatedLinearUnit{True}, p) = p.linear.weight, get(p.linear, :bias, nothing)
function _fused_ab_weight(::GatedLinearUnit{False}, p)                  # one GLU, separate gate Dense
    v, g = p.linear, p.gate
    return vcat(v.weight, g.weight), haskey(v, :bias) ? vcat(v.bias, g.bias) : nothing
end
function _ab_weight(core::TriMulCore{False}, pc)                          # separate GLUs for a and b
    av, ag, ab = _glu_parts(core.glu_a.layer, pc.glu_a)
    bv, bg, bb = _glu_parts(core.glu_b.layer, pc.glu_b)
    W = vcat(av.weight, bv.weight, ag.weight, bg.weight)
    return W, ab ? vcat(av.bias, bv.bias, ag.bias, bg.bias) : nothing
end
# One GLU's value and gate Dense parameters, and whether they have biases.
function _glu_parts(g::GatedLinearUnit{True}, p)
    n, l = g.out_chn, p.linear
    hb = haskey(l, :bias)
    v = (; weight=l.weight[1:n, :], (hb ? (; bias=l.bias[1:n]) : (;))...)
    gt = (; weight=l.weight[(n + 1):(2n), :], (hb ? (; bias=l.bias[(n + 1):(2n)]) : (;))...)
    return v, gt, hb
end
_glu_parts(::GatedLinearUnit{False}, p) = p.linear, p.gate, haskey(p.linear, :bias)

function _trimul_params(m, ps, st, mode=FullPrecision())
    core, pc, sc = m.core, ps.core, st.core
    γi, βi = _ln_affine(ps.layer_norm, st.layer_norm)
    γo, βo = _ln_affine(pc.layer_norm_out, sc.layer_norm_out)
    Wab, bab = _ab_weight(core, pc)
    lo, lg = pc.glu_out.linear, pc.glu_out.gate
    hb = bab !== nothing
    return (; γi, βi, εi=Float32(_inner_layernorm(m.layer_norm).epsilon),
        γo, βo, εo=_eps_out(mode, Float32(_inner_layernorm(core.layer_norm_out).epsilon)),
        Wab, bab, Wo=lo.weight, bo=get(lo, :bias, nothing), Wg=lg.weight, bg=get(lg, :bias, nothing), hb)
end

# The output LayerNorm's ε. A `Folded(k)` layer has X scaled by 4⁻ᵏ, so its variance is 16⁻ᵏ of the unscaled one and ε
# scales with it (`_normalize_out(::Folded)` in `tri_mul_core.jl`): the LayerNorm then returns exactly the unscaled result.
_eps_out(::ContractionMode, ε) = ε
_eps_out(mode::Folded, ε) = ε * 16.0f0^(-mode.k)

# --- the parameter gradients, in the layer's own layout -------------------------------------------------------------------
#
# The inverse of `_trimul_params`: the gradient arrays above assembled into a `NamedTuple` shaped like `ps` (zeros for
# whatever the kernel does not use, such as `LayerNormNoBias`'s frozen bias).

function _trimul_grads(m, ps, g)
    core, pc = m.core, ps.core
    z = Lux.fmap(zero, ps)
    glu_out = (; linear=_dense_grad(pc.glu_out.linear, g.dWo, g.dbo), gate=_dense_grad(pc.glu_out.gate, g.dWg, g.dbg))
    dcore = merge(z.core, _ab_grads(core, pc, g.dWab, g.dbab),
        (; layer_norm_out=_ln_grad(pc.layer_norm_out, g.dγo, g.dβo), glu_out=merge(z.core.glu_out, glu_out)))
    return merge(z, (; layer_norm=_ln_grad(ps.layer_norm, g.dγi, g.dβi), core=dcore))
end

_ln_grad(p, dγ, dβ) = merge(Lux.fmap(zero, p), (; scale=reshape(dγ, size(p.scale))),
    haskey(p, :bias) ? (; bias=reshape(dβ, size(p.bias))) : (;))
_dense_grad(p, dW, db) = haskey(p, :bias) ? (; weight=dW, bias=db) : (; weight=dW)

# The fused `a`/`b` projection's rows are (a values, b values, a gates, b gates).
_ab_grads(core::TriMulCore{True}, pc, dW, db) = (; glu_ab=_fused_ab_grads(core.glu_ab.layer, pc.glu_ab, dW, db))
_fused_ab_grads(::GatedLinearUnit{True}, p, dW, db) = (; linear=_dense_grad(p.linear, dW, db))
function _fused_ab_grads(::GatedLinearUnit{False}, p, dW, db)       # one GLU, a separate gate Dense
    n = size(dW, 1) ÷ 2
    return (; linear=_dense_grad(p.linear, dW[1:n, :], _rows(db, 1:n)),
        gate=_dense_grad(p.gate, dW[(n + 1):(2n), :], _rows(db, (n + 1):(2n))))
end
function _ab_grads(core::TriMulCore{False}, pc, dW, db)             # separate GLUs for a and b
    H = core.chn_hidden
    r(i) = ((i - 1) * H + 1):(i * H)
    part(i) = (dW[r(i), :], _rows(db, r(i)))
    return (; glu_a=_glu_grads(core.glu_a.layer, pc.glu_a, part(1), part(3)),
        glu_b=_glu_grads(core.glu_b.layer, pc.glu_b, part(2), part(4)))
end
_rows(::Nothing, r) = nothing
_rows(v, r) = v[r]
_glu_grads(::GatedLinearUnit{True}, p, (Wv, bv), (Wg, bg)) =
    (; linear=_dense_grad(p.linear, vcat(Wv, Wg), bv === nothing ? nothing : vcat(bv, bg)))
_glu_grads(::GatedLinearUnit{False}, p, (Wv, bv), (Wg, bg)) =
    (; linear=_dense_grad(p.linear, Wv, bv), gate=_dense_grad(p.gate, Wg, bg))
