# `:functional`'s kernels in token blocks, rolled into two `stablehlo.while` loops (`src/kernels/trimul/functional/kernel.jl`, where
# the block bodies and the reasons for their shape are). Compile under `chunked_compile_options()` (`chunk.jl`): the same two
# passes that unroll attention's loop undo these.

# A block's mask: the slice of the broadcast mask, or the one-element placeholder when there is none (`Val`: a loop body
# makes a plain flag a traced one).
_mask_block(::Val{true}, mm3, c) = mm3[:, c]
_mask_block(::Val{false}, mm3, _) = mm3

function LuxTriangleAttention._trimulf_blocked(f, x, _, ::Val{nblocks}) where {nblocks}
    (; C, H, T, N, B, Tx, Ta, ph, mm, core) = f
    n = T ÷ nblocks
    S, hm = LuxTriangleAttention._trimulf_block_statics(f, n), Val(f.key[end])
    w = map(_materialize, Base.structdiff(f.w, (; εi=0, εo=0, hb=0)))   # arrays only (a number in a loop body is traced), as real buffers
    x3 = _materialize(reshape(x, C, n, nblocks))
    mm3 = hm isa Val{true} ? copy(reshape(length(mm) == T ? mm : repeat(mm, B), n, nblocks)) : _materialize(mm)

    a3, b3 = fill!(similar(x3, Ta, n, nblocks, H), zero(Ta)), fill!(similar(x3, Ta, n, nblocks, H), zero(Ta))
    @trace checkpointing = false for c in 1:nblocks
        a, b = LuxTriangleAttention._trimulf_ab_block(S, w, ph, x3[:, :, c], _mask_block(hm, mm3, c))
        a3[:, c, :] = a
        b3[:, c, :] = b
    end

    pa, pb = reshape(a3, N, N, B * H), reshape(b3, N, N, B * H)
    X3 = _materialize(reshape(LuxTriangleAttention._contract(core.is_outgoing, pa, pb), n, nblocks, H))

    out = fill!(similar(x3), zero(Tx))
    @trace checkpointing = false for c in 1:nblocks
        out[:, :, c] = LuxTriangleAttention._trimulf_out_block(S, w, ph, x3[:, :, c], X3[:, c, :])
    end
    return reshape(out, size(x))
end
