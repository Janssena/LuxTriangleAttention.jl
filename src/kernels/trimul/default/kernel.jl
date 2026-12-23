# `TriMul`'s `:default` kernel, `TriMulBlocked`: the host side of the forward and the backward. The stage kernels are
# `forward.jl` and `backward.jl`, the launches' arguments `common.jl`'s `trimul_args`.
#
# The kernel follows TurboPairFormer's three-stage design (arXiv 2610.05854, App. J, Fig. 12) with the matrix
# products left to the vendor (MPS, cuBLAS) and everything around them in this package's stage kernels
# (`default/forward.jl`). It works on blocks of `nb` tokens, so the `[T, 4H]` projection never exists whole, and it
# owns its workspaces and frees them as it goes: eagerly, a forward's peak memory is the sum of what it allocates
# (the GC does not run inside a call), so that is what decides the peak. docs/done/FEATURE_trimul_kernel.md has the design
# and the measurements.
#
#   K1, per block:  xn = LN_C(x)                    :ln_in
#                   P  = xnᵀ·W_abᵀ                   GEMM          [n, 4H]
#                   a, b = mask·P_v·σ(P_g)           :glu          -> a, b [T, H] token-major
#   K2:             X = a ⊗ b per channel            `_contract`   (batched GEMM, as the layer)
#   K3, per block:  y  = LN_H(X)                     :ln_out
#                   V  = W_o·y;  G = W_g·LN_C(x)     GEMMs         (the gate's LayerNorm is recomputed: :ln_in)
#                   out = (V + b_o)·σ(G + b_g)       :gate         -> out [C, T] channel-first
#
# 16-bit data (Float16, BFloat16) runs the same stages with Float32 arithmetic inside the kernels; the contraction
# mode (`src/precision.jl`) only decides the type of a, b and X: `HalfSafe` keeps them in Float32, `Folded` and Float32
# data in the data's type. What the op does not cover runs the layer's own forward (`_trimul_fallback`): other
# activations, mixed precision, and a Reactant trace (on Metal `:functional` takes over, below). The backward (below) covers Float32.

"""
    TriMulBlocked

`:default`, `TriMul`'s kernel: three stages (input, contraction, output) with vendor GEMMs for the matrix products
and this package's KernelAbstractions kernels for the LayerNorms, gates and mask, over blocks of tokens. Portable:
the same code runs on every GPU backend; a backend chooses only its tile and block sizes
([`trimul_tunables`](@ref)).

Covers `Float32`, `Float16` and `BFloat16` data (parameters of the same type) with sigmoid gates, for every
parameter layout of the layer (`fused`, `fused_glu`, `use_bias`, `layer_norm_bias`), every [`ContractionMode`](@ref)
(plain, [`HalfSafe`](@ref), [`Folded`](@ref)) and a `[N, N, B]`, `[N, N]` or absent mask. All arithmetic is `Float32`,
the matrix products run in the storage type. Other configurations run the layer's own forward, with a note logged
once; so does a Reactant trace, except on Metal, where [`TriMulFunctional`](@ref) takes over (jax-mps cannot trace the
in-place workspaces). The backward ([`KernelDispatch.backward`](@ref)) covers `Float32` only.
"""
struct TriMulBlocked <: KernelDispatch.AbstractKernel end
KernelDispatch.kernelname(::TriMulBlocked) = :default

# A manifest written from other kernel sources is dropped: the binaries are rebuilt rather than served stale.
const TRIMUL_SOURCE_TAG = string(hash(read(joinpath(@__DIR__, "backward.jl"), String), hash(read(joinpath(@__DIR__, "forward.jl"), String))) % UInt32; base=36)
KernelDispatch.source_tag(::TriMulBlocked) = TRIMUL_SOURCE_TAG * "-" * _TRIMUL_KEY_FORMAT

# A variant is compiled on first use (no tuning: the block size, a host-side choice, is the one that matters; see
# the feature doc). Four binaries, one per stage, built for the loaded device backend.
function KernelDispatch.build!(::TriMul, k::TriMulBlocked, key)
    key[1] === :bwd && return _build_bwd!(k, key)
    Tn, Tan, C, H, TB, NT, NTE, hb, hm = key
    T, Ta = _storage(Tn), _storage(Tan)
    p = (; TB, NT, NTE)
    be = KernelDispatch.device_backend()
    bins = map(TRIMUL_STAGES) do stage
        name = replace("lta_trimul_$(stage)_$(KernelDispatch.source_tag(k))", r"[^A-Za-z0-9_]" => "_")
        stage => KernelDispatch.ka_compile(be, trimul_stage_kernel(stage), trimul_argtypes(stage, C, H, p, hb, hm, T, Ta);
            tg=trimul_stage_threads(stage, p), name, tile=(trimul_stage_tile(stage, p), 1, 1),
            params=(; TB, NT, NTE), dir=_staging_dir())
    end
    KernelDispatch.add_variant!(TriMul(), k, key; bins...)
    return nothing
end

# jax-mps cannot trace the in-place workspaces (`InOutArray`), so under a trace on Metal `:functional` runs instead: the same
# stages over all tokens, every result in a buffer of its own. (Other backends trace the layer's own forward.)
function _traced_on_metal(x)
    backend_of(x) isa MetalBackendTag || return false
    @info "`TriMul`'s `:default` kernel works in place, which jax-mps cannot trace; running `:functional` under this trace" maxlog = 1
    return true
end

# --- the forward ------------------------------------------------------------------------------------------------------

function KernelDispatch.forward(op::TriMul, k::TriMulBlocked, m, x, mask, ps, st)
    if KernelDispatch.tracing()
        _traced_on_metal(x) && return KernelDispatch.forward(op, TriMulFunctional(), m, x, mask, ps, st)
        # Elsewhere the layer's own forward is traced: XLA fuses its elementwise work and schedules its products itself.
        @info "`TriMul`'s `:default` kernel is an eager pipeline; under a Reactant trace the layer's own forward is traced" maxlog = 1
        return first(_trimul_layer(m, x, mask, ps, st))
    end
    why = _trimul_unsupported(m, x, mask, ps, st)
    isnothing(why) || return _trimul_fallback(why, m, x, mask, ps, st)

    core = m.core
    C, N, _, B = size(x)
    H, T = core.chn_hidden, N * N * B
    be = backend_of(x)
    Tx = eltype(x)
    mode = contraction_mode(x, st.core)
    Ta = trimul_contraction_type(be, Tx, mode)                      # a, b, X: what the contraction runs in
    p = _trimul_point(be, C, H)
    w = _trimul_params(m, ps, st, mode)
    key = _trimul_key(Tx, Ta, C, H, p, w.hb, mask !== nothing)
    nb = min(p.nb, T)

    ws(dims...) = similar(x, Tx, dims...)                            # workspaces on x's device
    wa(dims...) = similar(x, Ta, dims...)
    ph = ws(1)                                                       # an absent bias's placeholder
    x2 = reshape(x, C, T)
    out = ws(C, N, N, B)
    xn, P = ws(C, nb), ws(nb * 4H)
    a, b = wa(T, H), wa(T, H)
    io = KernelDispatch.InOutArray
    launch(stage, buf, s; extent) = call_binary(op, k, stage, trimul_args(Val(stage), buf, s)...; key, extent)
    s0 = (; T=Int32(T), C=Int32(C), mmod=Int32(mask === nothing ? 1 : length(mask)), εi=w.εi, εo=w.εo)
    abuf = (; xn=io(xn), x=x2, w.γi, w.βi, a=io(a), b=io(b), bias=something(w.bab, ph),
        mask=mask === nothing ? similar(x, Bool, 1) : reshape(mask, :))

    # K1: LayerNorm, the a/b projection, gates and mask, block by block.
    _trimul_k1!(launch, w, abuf, s0, P, xn, nb, T, H)
    release!(be, P)

    # K2: the contraction, as the layer runs it. A reshape of a device array shares its buffer's reference count, so
    # each one is released too, or the buffer stays until the GC runs.
    pa, pb = reshape(a, N, N, B * H), reshape(b, N, N, B * H)
    X = _contract(core.is_outgoing, pa, pb)
    foreach(z -> release!(be, z), (pa, pb, a, b))
    Xt = reshape(X, T, H)

    # K3: LayerNorm over H, the output projection, the recomputed gate, the gated store.
    y, V, G = ws(H, nb), ws(C, nb), ws(C, nb)
    obuf = (; xn=io(xn), x=x2, w.γi, w.βi, y=io(y), X=Xt, w.γo, w.βo, out=io(reshape(out, C, T)), V, G,
        bo=something(w.bo, ph), bg=something(w.bg, ph))
    for t0 in 0:nb:(T - 1)
        n = min(nb, T - t0)
        s = merge(s0, (; t0=Int32(t0), n=Int32(n)))
        launch(:ln_out, obuf, s; extent=n)
        LinearAlgebra.mul!(view(V, :, 1:n), w.Wo, view(y, :, 1:n))
        launch(:ln_in, obuf, s; extent=n)
        LinearAlgebra.mul!(view(G, :, 1:n), w.Wg, view(xn, :, 1:n))
        launch(:gate, obuf, s; extent=n * C)
    end
    foreach(z -> release!(be, z), (xn, y, V, G, Xt, X))
    return out
end

# K1 of the forward, and of the backward's recomputation: `a`, `b` (in `abuf`) from the input, block by block.
function _trimul_k1!(launch, w, abuf, s0, P, xn, nb, T, H)
    for t0 in 0:nb:(T - 1)
        n = min(nb, T - t0)
        s = merge(s0, (; t0=Int32(t0), n=Int32(n)))
        Pb = _block(P, n, 4H)
        launch(:ln_in, abuf, s; extent=n)
        LinearAlgebra.mul!(Pb, transpose(view(xn, :, 1:n)), transpose(w.Wab))
        launch(:glu, merge(abuf, (; P=Pb)), s; extent=n * H)
    end
    return nothing
end

# A contiguous `[n, m]` block from the front of a flat buffer. `view(P, 1:n, :)` would be strided, and Metal.jl
# then skips MPS for the product (10× slower); cuBLAS would take the leading dimension, so this costs nothing there.
_block(buf, n, m) = reshape(view(buf, 1:(n * m)), n, m)

# The backward of `TriMul`'s `:default` kernel (`TriMulBlocked`): the reverse of the forward's three stages, in the same
# block-wise, workspace-owning style. docs/done/FEATURE_trimul_kernel.md has the design and the measurements.
#
# It keeps nothing from the forward but the inputs: `xn`, `y`, `V`, `G` and the projection `P` are recomputed block by
# block (the paper's choice, arXiv 2610.05854 App. J), and `a`, `b`, `X` are recomputed whole, because the contraction is
# global. The weight gradients are block-summed GEMMs (`mul!` with β = 1) in a fixed block order, and the LayerNorms'
# scale and bias gradients are per-group partial sums (written by the backward LayerNorm kernel) reduced by a GEMV with
# ones, so the result is deterministic (no atomics).
#
#   A  recompute      a, b (K1, as the forward), X = a ⊗ b
#   B  per block      xn = LN_C(x); y = LN_H(X); V = W_o·y; G = W_g·xn
#                     dV = dout·σ(G), dG = dout·V·σ'(G)                       :gate_bwd, in place on V, G
#                     dW_o += dV·yᵀ, dW_g += dG·xnᵀ, db_o += Σ dV, db_g += Σ dG   GEMMs / GEMVs
#                     dy = W_oᵀ·dV;  dxn = W_gᵀ·dG  -> the block of dx (the gate path of the input's cotangent)
#                     dX = LN_H⁻¹(dy), written over X;  dγ_o, dβ_o                :ln_out_bwd
#   C  contraction    dA, dB from dX, a, b (batched GEMMs, the transposes of the forward's)
#   D  per block      xn, P recomputed; dP from dA, dB, P                          :glu_bwd, in place on P
#                     dW_ab += dPᵀ·xnᵀ, db_ab += Σ dP;  t = W_abᵀ·dPᵀ
#                     dx = LN_C⁻¹(dx + t), in place;  dγ_i, dβ_i                  :ln_in_bwd (adds `t` itself)
#
# Every GEMM and GEMV runs on buffers at offset zero (Metal.jl takes a slow path for a view that starts mid-buffer: 12 ms
# against 0.4 ms for a 128 × 16384 GEMV), so the blocks of `dx` are filled by `copyto!` and read by the kernels.
#
# The memory peak is the inputs plus a, b, X (3 units of N²·H), the cotangent dx (1) and, for the contraction's
# backward, dA and dB (2): `a`, `b` and `X` go as soon as dA and dB exist.

function _build_bwd!(k::TriMulBlocked, key)
    _, _, C, H, TB, NT, NTE, hb, hm = key
    p = (; TB, NT, NTE)
    be = KernelDispatch.device_backend()
    bins = map(TRIMUL_BWD_STAGES) do stage
        name = replace("lta_trimul_$(stage)_$(KernelDispatch.source_tag(k))", r"[^A-Za-z0-9_]" => "_")
        stage => KernelDispatch.ka_compile(be, trimul_stage_kernel(stage), trimul_argtypes(stage, C, H, p, hb, hm);
            tg=trimul_stage_threads(stage, p), name, tile=(trimul_stage_tile(stage, p), 1, 1),
            params=(; TB, NT, NTE), dir=_staging_dir())
    end
    KernelDispatch.add_variant!(TriMul(), k, key; bins...)
    return nothing
end

# The flat range of columns `t0+1 … t0+n` of a `[C, T]` buffer. It is only ever copied or read by a kernel: a GEMM or GEMV
# on a buffer at a non-zero offset takes Metal.jl's slow path (12 ms against 0.4 ms for a 128 × 16384 GEMV), so every
# product runs on offset-zero blocks (`_block`, `view(buf, :, 1:n)`).
_colrange(C, t0, n) = (t0 * C + 1):((t0 + n) * C)

"""
    KernelDispatch.backward(::TriMul, ::TriMulBlocked, (m, x, mask, ps, st), out, dout)
        -> (nothing, dx, nothing, dps, nothing)

The reverse of the staged forward: the cotangent `dx` of the input and `dps`, the gradient of every parameter, shaped
like `ps`. Float32 only, for every parameter layout the forward covers; other calls throw, pointing to
`use_kernel=false` (the layer's own forward, which any AD differentiates).
"""
function KernelDispatch.backward(op::TriMul, k::TriMulBlocked, (m, x, mask, ps, st), _, dout)
    why = _trimul_bwd_unsupported(m, x, mask, ps, st, dout)
    isnothing(why) || throw(ArgumentError(
        "`TriMul`'s `:default` backward does not run this call ($why): build the `TriangleMultiplication` with " *
        "`use_kernel=false` to differentiate it"))
    if KernelDispatch.tracing()
        _traced_on_metal(x) && return KernelDispatch.backward(op, TriMulFunctional(), (m, x, mask, ps, st), nothing, dout)
        throw(ArgumentError("`TriMul`'s `:default` kernel runs eagerly only, and traces only on Metal: select `:functional` " *
            "(`use_kernel!(TriMul, :functional)`), or build the layer with `use_kernel=false`"))
    end

    core = m.core
    C, N, _, B = size(x)
    H, T = core.chn_hidden, N * N * B
    be = backend_of(x)
    p, pb = _trimul_point(be, C, H), _trimul_bwd_point(be, C, H)
    w = _trimul_params(m, ps, st)
    hm = mask !== nothing
    kf, kb = _trimul_key(Float32, Float32, C, H, p, w.hb, hm), _trimul_bwd_key(C, H, pb, w.hb, hm)
    nb = min(p.nb, T)
    ng = cld(nb, pb.TB)                                              # LayerNorm groups of a block

    ws(dims...) = similar(x, Float32, dims...)
    zs(dims...) = fill!(ws(dims...), 0.0f0)
    ph = ws(1)
    one_vec = fill!(ws(max(nb, ng)), 1.0f0)
    ones_(n) = view(one_vec, 1:n)
    x2, do2 = reshape(x, C, T), reshape(dout, C, T)
    io = KernelDispatch.InOutArray
    launchf(stage, buf, s; extent) = call_binary(op, k, stage, trimul_args(Val(stage), buf, s)...; key=kf, extent)
    launchb(stage, buf, s; extent) = call_binary(op, k, stage, trimul_args(Val(stage), buf, s)...; key=kb, extent)
    mmask = mask === nothing ? similar(x, Bool, 1) : reshape(mask, :)
    s0 = (; T=Int32(T), C=Int32(C), mmod=Int32(mask === nothing ? 1 : length(mask)), εi=w.εi, εo=w.εo)
    block(t0) = (n = min(nb, T - t0); (n, merge(s0, (; t0=Int32(t0), n=Int32(n)))))
    mm! = LinearAlgebra.mul!

    # A: recompute a, b and X.
    xn, P = ws(C, nb), ws(nb * 4H)
    a, b = ws(T, H), ws(T, H)
    abuf = (; xn=io(xn), x=x2, w.γi, w.βi, a=io(a), b=io(b), bias=something(w.bab, ph), mask=mmask)
    _trimul_k1!(launchf, w, abuf, s0, P, xn, nb, T, H)
    pa, pbb = reshape(a, N, N, B * H), reshape(b, N, N, B * H)
    X = _contract(core.is_outgoing, pa, pbb)
    Xt = reshape(X, T, H)

    # The gradients (accumulated by the blocks) and the cotangent of the input.
    dxv = ws(C * T)
    dWab, dbab = zs(size(w.Wab)...), w.bab === nothing ? nothing : zs(4H)
    dWo, dbo = zs(size(w.Wo)...), w.bo === nothing ? nothing : zs(C)
    dWg, dbg = zs(size(w.Wg)...), w.bg === nothing ? nothing : zs(C)
    gi, go = zs(2C), zs(2H)                                          # (dγ, dβ) of the input / output LayerNorm

    # B: the output stage, per block.
    y, V, G, dyb = ws(H, nb), ws(C, nb), ws(C, nb), ws(H, nb)
    part, dxb = ws(2 * max(C, H) * ng), ws(C, nb)
    obuf = (; xn=io(xn), x=x2, w.γi, w.βi, y=io(y), X=Xt, w.γo, w.βo, V=io(V), G=io(G), dout=do2,
        bo=something(w.bo, ph), bg=something(w.bg, ph))
    for t0 in 0:nb:(T - 1)
        n, s = block(t0)
        Vn, Gn, yn, xnn, dyn, dxn = view(V, :, 1:n), view(G, :, 1:n), view(y, :, 1:n), view(xn, :, 1:n),
            view(dyb, :, 1:n), view(dxb, :, 1:n)
        launchf(:ln_in, obuf, s; extent=n)
        launchf(:ln_out, obuf, s; extent=n)
        mm!(Vn, w.Wo, yn)
        mm!(Gn, w.Wg, xnn)
        launchb(:gate_bwd, obuf, s; extent=n * C)                      # V, G now hold dV, dG
        mm!(dWo, Vn, transpose(yn), 1.0f0, 1.0f0)
        mm!(dWg, Gn, transpose(xnn), 1.0f0, 1.0f0)
        dbo === nothing || mm!(dbo, Vn, ones_(n), 1.0f0, 1.0f0)
        dbg === nothing || mm!(dbg, Gn, ones_(n), 1.0f0, 1.0f0)
        mm!(dyn, transpose(w.Wo), Vn)
        mm!(dxn, transpose(w.Wg), Gn)
        copyto!(view(dxv, _colrange(C, t0, n)), view(vec(dxb), 1:(C * n)))      # the gate path's share of dx
        lb = (; dx=io(Xt), xin=Xt, dy=dyb, dy2=ph, γ=w.γo, part)
        launchb(:ln_out_bwd, lb, merge(s, (; ldx=Int32(T), dyoff=Int32(0), ε=w.εo)); extent=n)   # dX over X
        ngn = cld(n, pb.TB)
        mm!(go, _block(part, 2H, ngn), ones_(ngn), 1.0f0, 1.0f0)
    end
    foreach(z -> release!(be, z), (y, V, G, dyb))

    # C: the contraction's backward. a and b go once dA and dB exist.
    dX = reshape(Xt, N, N, B * H)
    da3 = _contract_bwd_a(core.is_outgoing, dX, pa, pbb)
    db3 = _contract_bwd_b(core.is_outgoing, dX, pa, pbb)
    foreach(z -> release!(be, z), (pa, pbb, a, b, dX, Xt, X))
    dat, dbt = reshape(da3, T, H), reshape(db3, T, H)

    # D: the input stage, per block.
    dbuf = (; xn=io(xn), x=x2, w.γi, w.βi, da=dat, db=dbt, bias=something(w.bab, ph), mask=mmask)
    for t0 in 0:nb:(T - 1)
        n, s = block(t0)
        xnn, Pb, dxn = view(xn, :, 1:n), _block(P, n, 4H), view(dxb, :, 1:n)
        launchf(:ln_in, dbuf, s; extent=n)
        mm!(Pb, transpose(xnn), transpose(w.Wab))
        launchb(:glu_bwd, merge(dbuf, (; P=Pb)), s; extent=n * H)       # Pb now holds dP
        dbab === nothing || mm!(dbab, transpose(Pb), ones_(n), 1.0f0, 1.0f0)
        mm!(dWab, transpose(Pb), transpose(xnn), 1.0f0, 1.0f0)
        mm!(dxn, transpose(w.Wab), transpose(Pb))                        # the projection's share of dxn
        lb = (; dx=io(dxv), xin=x2, dy=dxv, dy2=dxb, γ=w.γi, part)        # dxn = the gate path's (in dx) + this
        launchb(:ln_in_bwd, lb, merge(s, (; ldx=Int32(C), dyoff=Int32(t0), ε=w.εi)); extent=n)
        ngn = cld(n, pb.TB)
        mm!(gi, _block(part, 2C, ngn), ones_(ngn), 1.0f0, 1.0f0)
    end
    foreach(z -> release!(be, z), (xn, P, part, dxb, one_vec, da3, db3, dat, dbt))

    dps = _trimul_grads(m, ps, (; dγi=gi[1:C], dβi=gi[(C + 1):(2C)], dγo=go[1:H], dβo=go[(H + 1):(2H)],
        dWab, dbab, dWo, dbo, dWg, dbg))
    return (nothing, reshape(dxv, size(x)), nothing, dps, nothing)
end
