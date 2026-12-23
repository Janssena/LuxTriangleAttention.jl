# `TriMul`'s `:functional` kernel, `TriMulFunctional`: the stages of `:default` (`default/kernel.jl`), each run ONCE over all
# T tokens and writing a buffer of its own. No block loop and no in-place update, so the same code runs eagerly and under
# a Reactant trace, where its backward makes a traced gradient (`KernelDispatch.Experimental.@compile`) run kernels in
# both directions. The price is memory: the whole `[T, 4H]` projection exists at once, as in the layer's own forward.

"""
    TriMulFunctional

`:functional`, a `TriMul` kernel for Reactant: the stages of [`TriMulBlocked`](@ref) over all tokens at once, every
result in a buffer of its own, so it can be traced, forward and backward. Selected explicitly,
`use_kernel!(TriMul, :functional)`; covers what `:default` covers (backward: `Float32`). Eagerly it holds the whole
`[N²·B, 4H]` projection, as the layer's own forward does, where `:default` works on blocks of tokens.
"""
struct TriMulFunctional <: KernelDispatch.AbstractKernel end
KernelDispatch.kernelname(::TriMulFunctional) = :functional

const TRIMULF_SOURCE_TAG = string(hash(read(joinpath(@__DIR__, "backward.jl"), String), hash(TRIMUL_SOURCE_TAG)) % UInt32; base=36)
KernelDispatch.source_tag(::TriMulFunctional) = TRIMULF_SOURCE_TAG * "-" * _TRIMUL_KEY_FORMAT

# The keys are `:default`'s (`_trimul_key`, `_trimul_bwd_key`); the stages are its own.
function KernelDispatch.build!(::TriMul, k::TriMulFunctional, key)
    bwd = key[1] === :bwd
    C, H, TB, NT, NTE, hb, hm = key[3:end]
    T, Ta = bwd ? (Float32, Float32) : (_storage(key[1]), _storage(key[2]))
    p = (; TB, NT, NTE)
    be = KernelDispatch.device_backend()
    bins = map(bwd ? TRIMUL_BWD_STAGES : TRIMUL_STAGES) do stage
        name = replace("lta_trimulf_$(stage)_$(KernelDispatch.source_tag(k))", r"[^A-Za-z0-9_]" => "_")
        stage => KernelDispatch.ka_compile(be, trimulf_stage_kernel(stage), trimulf_argtypes(stage, C, H, p, hb, hm, T, Ta);
            tg=trimul_stage_threads(stage, p), name, tile=(trimul_stage_tile(stage, p), 1, 1),
            params=(; TB, NT, NTE), dir=_staging_dir())
    end
    KernelDispatch.add_variant!(TriMul(), k, key; bins...)
    return nothing
end

_trimulf_launch(op, k, key, stage, a, s; extent) =
    call_binary(op, k, stage, trimulf_args(Val(stage), a, s)...; key, extent)

# What the forward needs besides the arrays: the sizes, the launch key and scalars, the parameters, and the placeholders
# of an absent bias and mask.
function _trimulf_setup(m, x, mask, ps, st)
    core = m.core
    C, N, _, B = size(x)
    H, T = core.chn_hidden, N * N * B
    be, Tx = backend_of(x), realtype(eltype(x))
    mode = contraction_mode(x, st.core)
    Ta = trimul_contraction_type(be, Tx, mode)
    p = _trimul_point(be, C, H)
    w = _trimul_params(m, ps, st, mode)
    key = _trimul_key(Tx, Ta, C, H, p, w.hb, mask !== nothing)
    ph = KernelDispatch.device_zeros(x, Tx, 1)                       # an absent bias's placeholder
    mm = mask === nothing ? KernelDispatch.device_zeros(x, Bool, 1) : reshape(mask, :)
    s = (; t0=Int32(0), n=Int32(T), T=Int32(T), C=Int32(C), mmod=Int32(mask === nothing ? 1 : length(mask)),
        εi=w.εi, εo=w.εo)
    return (; core, C, H, T, N, B, Tx, Ta, p, w, key, ph, mm, s)
end

# The forward up to the output gate, as the backward needs it too: `xn`, `P`, `a`, `b`, `X`, `y`, `V`, `G` (whole, `[·, T]`
# channel-first or `[T, ·]` token-major as in `default/forward.jl`), the parameters `w`, the launch scalars `s` and the
# forward stages' variant `key`.
function _trimulf_stages(op, k, m, x, mask, ps, st)
    (; core, C, H, T, N, B, Tx, Ta, w, key, ph, mm, s) = _trimulf_setup(m, x, mask, ps, st)
    launch(stage, a; extent) = _trimulf_launch(op, k, key, stage, a, s; extent)
    x2 = reshape(x, C, T)
    out = KernelDispatch.OutArray

    xn, = launch(:ln_in, (; xn=out(Tx, C, T), x=x2, w.γi, w.βi); extent=T)
    P = transpose(xn) * transpose(w.Wab)                                                      # [T, 4H]
    a, b = launch(:glu, (; a=out(Ta, T, H), b=out(Ta, T, H), P, bias=something(w.bab, ph), mask=mm); extent=T * H)
    X = reshape(_contract(core.is_outgoing, reshape(a, N, N, B * H), reshape(b, N, N, B * H)), T, H)
    y, = launch(:ln_out, (; y=out(Tx, H, T), X, w.γo, w.βo); extent=T)
    return (; w, s, key, ph, mm, x2, xn, P, a, b, X, y, V=w.Wo * y, G=w.Wg * xn, C, H, T, N, B)
end

function KernelDispatch.forward(op::TriMul, k::TriMulFunctional, m, x, mask, ps, st)
    why = _trimul_unsupported(m, x, mask, ps, st)
    isnothing(why) || return _trimul_fallback(why, m, x, mask, ps, st)
    if KernelDispatch.tracing()
        f = _trimulf_setup(m, x, mask, ps, st)
        nblocks = _block_count(f.T, f.p.nblocks)
        nblocks > 1 && return _trimulf_blocked(f, x, mask, Val(nblocks))
    end
    f = _trimulf_stages(op, k, m, x, mask, ps, st)
    w = f.w
    y, = _trimulf_launch(op, k, f.key, :gate, (; out=KernelDispatch.OutArray(realtype(eltype(x)), f.C, f.T), f.V, f.G,
        bo=something(w.bo, f.ph), bg=something(w.bg, f.ph)), f.s; extent=f.T * f.C)
    return reshape(y, size(x))
end

# --- the blocked forward, under a trace ----------------------------------------------------------------------------------
#
# `nblocks` blocks of `n = T/nblocks` tokens in a rolled loop, as in `ext/LuxTriangleAttentionReactantExt/chunk_trimul.jl`
# (`_trimulf_blocked`): the input stages (`ln_in`, the `P` GEMM, `glu`) of a block, the contraction over all tokens, then the
# output stages (`ln_in` again, `ln_out`, the `V`, `G` GEMMs, `gate`) of a block. The projection `P` is one block's.
# The blocks see offset-0 slices (`t0 = 0`), so a block's mask is the slice of the mask broadcast to length `T`.
#
# A plain number used in a loop body becomes a traced one, and a launch needs real ones: the sizes, the key and the scalars
# travel in `S`, a `Val`, as a type.

_unval(::Val{V}) where {V} = V

function _trimulf_block_statics(f, n)
    s = merge(f.s, (; n=Int32(n), T=Int32(n), mmod=Int32(f.key[end] ? n : 1)))
    return Val((; f.key, s, f.C, f.H, n))
end

_trimulf_block_launch(S) = (stage, a; extent) ->
    _trimulf_launch(TriMul(), TriMulFunctional(), _unval(S).key, stage, a, _unval(S).s; extent)

# A block of the input stages: `xb` `[C, n]`, `mb` its mask `[n]` -> `a`, `b` `[n, H]`.
function _trimulf_ab_block(S::Val, w, ph, xb, mb)
    (; key, C, H, n) = _unval(S)
    Tx, Ta = _storage(key[1]), _storage(key[2])
    launch, out = _trimulf_block_launch(S), KernelDispatch.OutArray
    xn, = launch(:ln_in, (; xn=out(Tx, C, n), x=xb, w.γi, w.βi); extent=n)
    P = transpose(xn) * transpose(w.Wab)
    return launch(:glu, (; a=out(Ta, n, H), b=out(Ta, n, H), P, bias=something(w.bab, ph), mask=mb); extent=n * H)
end

# A block of the output stages: `xb` `[C, n]`, the contraction's rows `Xb` `[n, H]` -> the block of the output `[C, n]`.
function _trimulf_out_block(S::Val, w, ph, xb, Xb)
    (; key, C, H, n) = _unval(S)
    Tx = _storage(key[1])
    launch, out = _trimulf_block_launch(S), KernelDispatch.OutArray
    xn, = launch(:ln_in, (; xn=out(Tx, C, n), x=xb, w.γi, w.βi); extent=n)
    y, = launch(:ln_out, (; y=out(Tx, H, n), X=Xb, w.γo, w.βo); extent=n)
    o, = launch(:gate, (; out=out(Tx, C, n), V=w.Wo * y, G=w.Wg * xn, bo=something(w.bo, ph), bg=something(w.bg, ph)); extent=n * C)
    return o
end

"""
    _trimulf_blocked(setup, x, mask, Val(nblocks))

`:functional`'s forward in `nblocks` token blocks, as a rolled loop; implemented by the Reactant extension, the only
place a trace exists.
"""
function _trimulf_blocked end

# --- the backward ------------------------------------------------------------------------------------------------------

# The backward of `TriMul`'s `:functional` kernel: `:default`'s backward (`default/kernel.jl`) over all tokens at once,
# every result in a buffer of its own. It recomputes the forward (`_trimulf_stages`); under a trace XLA merges that with
# the forward's own call. The weight gradients are whole GEMMs and the LayerNorms' scale and bias gradients sums over
# the backward LayerNorm's per-group partials, so the result is deterministic.
#
#   output gate   dV, dG = :gate_bwd(V, G, dout)          dW_o = dV·yᵀ, dW_g = dG·xnᵀ, db_o, db_g = Σ_t
#                 dy = W_oᵀ·dV, dxn_g = W_gᵀ·dG
#   output LN     dX = LN_H⁻¹(dy)                          :ln_out_bwd
#   contraction   dA, dB from dX, a, b                     (batched GEMMs)
#   input gate    dP = :glu_bwd(P, dA, dB)                 dW_ab = dPᵀ·xnᵀ, db_ab = Σ_t
#   input LN      dx = LN_C⁻¹(dxn_g + W_abᵀ·dPᵀ)           :ln_in_bwd (adds the two parts itself)

"""
    KernelDispatch.backward(::TriMul, ::TriMulFunctional, (m, x, mask, ps, st), out, dout)
        -> (nothing, dx, nothing, dps, nothing)

The cotangent `dx` of the input and `dps`, the gradient of every parameter, shaped like `ps`. Float32 only, as
`:default`'s; other calls throw, pointing to `use_kernel=false`.
"""
function KernelDispatch.backward(op::TriMul, k::TriMulFunctional, (m, x, mask, ps, st), _, dout)
    why = _trimul_bwd_unsupported(m, x, mask, ps, st, dout)
    isnothing(why) || throw(ArgumentError(
        "`TriMul`'s `:functional` backward does not run this call ($why): build the `TriangleMultiplication` with " *
        "`use_kernel=false` to differentiate it"))

    f = _trimulf_stages(op, k, m, x, mask, ps, st)
    (; w, s, C, H, T, N, B) = f
    pb = _trimul_bwd_point(backend_of(x), C, H)
    key = _trimul_bwd_key(C, H, pb, w.hb, mask !== nothing)
    launch(stage, a, s; extent) = _trimulf_launch(op, k, key, stage, a, s; extent)
    out(dims...) = KernelDispatch.OutArray(Float32, dims...)
    rowsum(A) = vec(sum(A; dims=2))
    ng = cld(T, pb.TB)                                               # LayerNorm groups

    dV, dG = launch(:gate_bwd, (; dV=out(C, T), dG=out(C, T), f.V, f.G, dout=reshape(dout, C, T),
        bo=something(w.bo, f.ph), bg=something(w.bg, f.ph)), s; extent=C * T)
    dWo, dWg = dV * transpose(f.y), dG * transpose(f.xn)
    dbo, dbg = w.bo === nothing ? nothing : rowsum(dV), w.bg === nothing ? nothing : rowsum(dG)

    dX, go = launch(:ln_out_bwd, (; dx=out(T, H), xin=f.X, dy=transpose(w.Wo) * dV, dy2=f.ph, γ=w.γo, part=out(2H, ng)),
        merge(s, (; ldx=Int32(T), dyoff=Int32(0), ε=w.εo)); extent=T)

    planes(z) = reshape(z, N, N, B * H)
    da = reshape(_contract_bwd_a(m.core.is_outgoing, planes(dX), planes(f.a), planes(f.b)), T, H)
    db = reshape(_contract_bwd_b(m.core.is_outgoing, planes(dX), planes(f.a), planes(f.b)), T, H)

    dP, = launch(:glu_bwd, (; dP=out(T, 4H), f.P, da, db, bias=something(w.bab, f.ph), mask=f.mm), s; extent=T * H)
    dWab, dbab = transpose(dP) * transpose(f.xn), w.bab === nothing ? nothing : vec(sum(dP; dims=1))

    dx, gi = launch(:ln_in_bwd, (; dx=out(C, T), xin=f.x2, dy=transpose(w.Wg) * dG, dy2=transpose(w.Wab) * transpose(dP),
        γ=w.γi, part=out(2C, ng)), merge(s, (; ldx=Int32(C), dyoff=Int32(0), ε=w.εi)); extent=T)

    gi, go = rowsum(gi), rowsum(go)
    dps = _trimul_grads(m, ps, (; dγi=gi[1:C], dβi=gi[(C + 1):(2C)], dγo=go[1:H], dβo=go[(H + 1):(2H)],
        dWab, dbab, dWo, dbo, dWg, dbg))
    return (nothing, reshape(dx, size(x)), nothing, dps, nothing)
end
