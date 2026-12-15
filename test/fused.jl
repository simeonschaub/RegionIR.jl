# Structural equivalence, applied regions, inlining and added function arguments together,
# as a consumer uses them that fuses elementwise Julia functions into its own operations.

using RegionIR: IR, Op, Builder, Literal, ROOT, add!, value!, build!, yield!, return!,
                region_builders, arguments, results, result, regions, region, kind, walk,
                terminator, edges, transfer, bindings, verify, register_kind!, RegionOwner,
                entry, completion, applied, signature, inline!, at_end, isequivalent,
                structural_hash, cse!, dce!, licm!, effects, callee, source_location,
                add_argument!

const FU_PURE = (; removable = true, speculatable = true, repeatable = true, memory = :none)
# `fu.map` applies its body to the elements of its operands and collects what it yields.
const FU_MAP = register_kind!(:fu, :map; operands = [Symbol("xs...")], results = 1,
    regions = [:body],
    owner = RegionOwner(
        entry_successors = (ir, op) -> (entry(only(regions(ir, op))), completion(op)),
        produced = (ir, op, t) -> 1:length(signature(ir, t)),
        region_successors = (ir, op, r) -> (applied(op),)),
    summary = FU_PURE)
const FU_ADD = register_kind!(:fu, :add; operands = [:a, :b], results = 1, summary = FU_PURE)

fu_kernel(x::Float32, y::Float32, s::Float32) = muladd(x, y, s) + 1f0
fu_checked(x::Float32, y::Float32, s::Float32) = x > y ? sqrt(x - y) : s

# Two maps of `f` over the same arrays, added up. Each body doubles the scalar `scale`
# and passes it to `f` with a pair of elements.
function fu_fused(f; swap::Bool = false)
    src, _ = only(RegionIR.code_structured(f, (Float32, Float32, Float32); profile = :single_exit))
    V = Vector{Float32}
    # The inputs become arguments as the recorder meets them.
    ir = IR(Any[Nothing])
    xs, ys, scale = add_argument!(ir, V), add_argument!(ir, V), add_argument!(ir, Float32)
    b = Builder(ir)
    maps = map(1:2) do k
        ins = swap && k == 2 ? (ys, xs) : (xs, ys)
        build!(b, FU_MAP, ins...; types = (V,), regions = 1, region_args = ((Float32, Float32),)) do op
            body = region(ir, op, :body)
            x, y = arguments(ir, body)
            bb = only(region_builders(b, op))
            twice = value!(bb, FU_ADD, scale, scale; type = Float32)
            yield!(bb, inline!(ir, at_end(body), src, Any[Literal(f), x, y, twice]))
        end
    end
    return!(b, value!(b, FU_ADD, result(ir, maps[1]), result(ir, maps[2]); type = V))
    verify(ir)
    return ir, maps
end

fu_count(ir, k) = (n = 0; walk(op -> n += kind(ir, op) == k, ir); n)

@testset "fusing inlined functions" begin
    for f in (fu_kernel, fu_checked)
        ir, maps = fu_fused(f)
        # The element a body yields binds nothing of its map.
        y = terminator(ir, region(ir, maps[1], :body))
        @test isempty(bindings(ir, transfer(ir, only(edges(ir, y)))))
        # The same construction gives the same structure, and other operands another.
        other, _ = fu_fused(f)
        swapped, _ = fu_fused(f; swap = true)
        @test isequivalent(ir, other) && structural_hash(ir) == structural_hash(other)
        @test !isequivalent(ir, swapped) && structural_hash(ir) != structural_hash(swapped)
        @test isequivalent(ir, maps[1], maps[2]) && !isequivalent(swapped, ROOT, ir, ROOT)
        # Inlined calls keep inference's effects, so the two maps merge.
        calls = Op[]
        walk(op -> kind(ir, op) == RegionIR.K_JL_CALL && push!(calls, op), ir)
        @test !isempty(calls) && all(op -> callee(ir, op) !== nothing, calls)
        @test any(op -> !isempty(source_location(ir, op)), calls)
        @test cse!(swapped) == 0 && fu_count(swapped, FU_MAP) == 2
        # Doubling the scalar does not depend on an element and leaves both bodies. The
        # two results merge, and then the maps do. A body with a branch that throws is
        # not removable, so those maps stay apart.
        @test licm!(ir) == 2
        pure = f === fu_kernel
        @test cse!(ir) == (pure ? 2 : 1)
        @test fu_count(ir, FU_MAP) == (pure ? 1 : 2) && fu_count(ir, FU_ADD) == 2
        @test dce!(ir).ops == 0
        @test isempty(verify(ir; throw = false))
    end
end
