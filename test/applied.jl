# Owners that apply a region to each element and use the yielded operands themselves.

using RegionIR: IR, Op, Region, Builder, Literal, Absent, Slot, Edge, ROOT, add!, value!,
                build!, yield!, return!, loop!, break!, region_builders, arguments, results,
                result, regions, region, operands, kind, terminator, edges, target, transfer,
                transfers, incoming, bindings, signature, owner, verify, isalive,
                register_kind!, RegionOwner, entry, completion, applied, function_exit,
                isentry, iscompletion, isapplied, isexit, entry_region, completed_op,
                dce!, cse!, licm!, effects, removable, add_input!, redirect!

const AP_PURE = (; removable = true, speculatable = true, repeatable = true, memory = :none)
const AP_F = register_kind!(:ap, :f; operands = [Symbol("x...")], results = 1, summary = AP_PURE)
const AP_LOG = register_kind!(:ap, :log; operands = [Symbol("x...")], results = 1,
    summary = (; removable = false, speculatable = false, repeatable = false, memory = :ordered))

# `ap.map` yields one element per application. `ap.unzip` has one result per yielded
# operand. Both supply the body arguments and their own results.
const AP_OWNER = RegionOwner(
    entry_successors = (ir, op) -> (entry(only(regions(ir, op))), completion(op)),
    produced = (ir, op, t) -> 1:length(signature(ir, t)),
    region_successors = (ir, op, r) -> (applied(op),))
function ap_check(ir, op)
    y = terminator(ir, region(ir, op, :body))
    y === nothing && return String[]
    n = length(operands(ir, y))
    return n == length(results(ir, op)) ? String[] :
        ["the body yields $n values for $(length(results(ir, op))) results"]
end
const AP_MAP = register_kind!(:ap, :map; operands = [Symbol("xs...")], results = 1,
                              regions = [:body], owner = AP_OWNER, check = ap_check,
                              summary = AP_PURE)
const AP_UNZIP = register_kind!(:ap, :unzip; operands = [Symbol("xs...")], results = -1,
                                regions = [:body], owner = AP_OWNER, check = ap_check,
                                summary = AP_PURE)
# An owner that may only complete, and one that names another operation's application.
const AP_SCOPE = register_kind!(:ap, :scope; results = -1, regions = [:body],
    owner = RegionOwner(entry_successors = (ir, op) -> (entry(only(regions(ir, op))),),
                        region_successors = (ir, op, r) -> (completion(op),)),
    summary = AP_PURE)
const AP_STRAY = register_kind!(:ap, :stray; operands = [:other], results = 0, regions = [:body],
    owner = RegionOwner(entry_successors = (ir, op) -> (entry(only(regions(ir, op))),),
                        region_successors = (ir, op, r) -> (applied(Op(op.id - 1)),)),
    summary = AP_PURE)
const AP_EAGER = register_kind!(:ap, :eager; results = 0, regions = [:body],
    owner = RegionOwner(entry_successors = (ir, op) -> (applied(op),),
                        region_successors = (ir, op, r) -> (completion(op),)),
    summary = AP_PURE)

const AP_V = Vector{Int}

# `body(bb, elements...)` returns the yielded operands.
function ap_map!(body, b::Builder, xs...; kind = AP_MAP, types = (AP_V,))
    ir = b.ir
    return build!(b, kind, xs...; types, regions = 1, region_args = (map(_ -> Int, xs),)) do op
        bb = only(region_builders(b, op))
        yield!(bb, body(bb, arguments(ir, region(ir, op, :body))...)...)
    end
end

function ap_ir(build, argtypes = Any[AP_V])
    ir = IR(Any[Nothing, argtypes...])
    build(ir, Builder(ir), arguments(ir, ROOT)[2:end])
    return ir
end

ap_count(ir, k) = (n = 0; RegionIR.walk(op -> n += kind(ir, op) == k, ir); n)

@testset "applied regions" begin

@testset "targets" begin
    t = applied(Op(3))
    @test isapplied(t) && !isentry(t) && !iscompletion(t) && !isexit(t)
    @test t == applied(Op(3)) && t != completion(Op(3)) && t != applied(Op(4))
    @test !isapplied(completion(Op(3))) && !isapplied(function_exit) && !isapplied(entry(ROOT))
    @test repr(t) == "applied(#3)"
    @test_throws ArgumentError completed_op(t)
    @test_throws ArgumentError entry_region(t)
end

@testset "transfers and bindings" begin
    local m, inner
    ir = ap_ir() do ir, b, (xs,)
        m = ap_map!(b, xs) do bb, el
            inner = value!(bb, AP_F, el, Literal(1); type = Int)
            (inner,)
        end
        return!(b, result(ir, m))
    end
    @test isempty(verify(ir; throw = false))
    body = region(ir, m, :body)
    y = terminator(ir, body)
    e = only(edges(ir, y))
    @test target(ir, e) == applied(m)
    @test owner(ir, applied(m)) == m
    @test isempty(signature(ir, applied(m)))
    tr = transfer(ir, e)
    @test tr.source == e && tr.target == applied(m) && isempty(tr.inputs)
    # The element does not bind the array.
    @test isempty(bindings(ir, tr))
    @test collect(arguments(ir, e)) == [inner]
    @test incoming(ir, applied(m)) == [tr]
    @test [x.target for x in transfers(ir)] ==
          [entry(body), completion(m), applied(m), function_exit]
    # The owner produces its result. No transfer supplies it from an operand.
    done = only(incoming(ir, completion(m)))
    @test done.source == m && collect(bindings(ir, done)) == [(result(ir, m), nothing)]
    @test_throws ArgumentError RegionIR.binding(ir, Slot(applied(m), 1))
    text = sprint(show, MIME"text/plain"(), ir)
    @test occursin("= ap.map %", text) && occursin("core.yield %", text)
end

@testset "any number of operands" begin
    for n in 0:3
        ir = ap_ir() do ir, b, (xs,)
            u = ap_map!(b, xs; kind = AP_UNZIP, types = fill(AP_V, n)) do bb, el
                ntuple(k -> k == 2 ? Literal(k) : value!(bb, AP_F, el, Literal(k); type = Int), n)
            end
            return!(b, xs)
        end
        @test isempty(verify(ir; throw = false))
        @test all(tr -> all(((v, u),) -> u === nothing, bindings(ir, tr)), transfers(ir))
    end
    # The dialect's own check decides how many operands are right.
    ir = ap_ir() do ir, b, (xs,)
        ap_map!((bb, el) -> (el, el), b, xs)
        return!(b, xs)
    end
    @test [i.message for i in verify(ir; throw = false)] ==
          ["the body yields 2 values for 1 results"]
    # An absent operand is the owner's to interpret, as in other transfers.
    ir = ap_ir() do ir, b, (xs,)
        ap_map!((bb, el) -> (Absent(),), b, xs)
        return!(b, xs)
    end
    @test isempty(verify(ir; throw = false))
end

@testset "where the target is valid" begin
    # A completion still takes as many operands as it has slots.
    ir = ap_ir() do ir, b, (xs,)
        unchecked() do
            build!(b, AP_SCOPE; types = (Int,), regions = 1) do op
                yield!(only(region_builders(b, op)), xs, xs)
            end
        end
        return!(b, xs)
    end
    @test any(i -> occursin("carries 2 values to completion", i.message), verify(ir; throw = false))
    # Only the owner of the region can be named.
    ir = ap_ir() do ir, b, (xs,)
        first = ap_map!((bb, el) -> (el,), b, xs)
        build!(b, AP_STRAY, result(ir, first); regions = 1) do op
            yield!(only(region_builders(b, op)))
        end
        return!(b, xs)
    end
    @test any(i -> occursin("which another operation applies", i.message), verify(ir; throw = false))
    # Control reaching an owner cannot be the end of an application.
    ir = ap_ir() do ir, b, (xs,)
        build!(b, AP_EAGER; regions = 1) do op
            yield!(only(region_builders(b, op)))
        end
        return!(b, xs)
    end
    @test any(i -> occursin("entry successor applied(", i.message), verify(ir; throw = false))
    # No edge can name the target and it has no slots to edit.
    local m
    ir = ap_ir() do ir, b, (xs,)
        m = ap_map!((bb, el) -> (el,), b, xs)
        return!(b, result(ir, m))
    end
    ret = terminator(ir, ROOT)
    @test_throws "has no slots and no edge can name it" redirect!(ir, Edge(ret, 1), applied(m), ())
    @test_throws "has no slots and no edge can name it" add_input!(ir, applied(m), Int;
                                                                  value = _ -> Literal(0))
    @test isempty(verify(ir; throw = false))
end

@testset "passes" begin
    # A live owner keeps what its body yields, however the operands are computed.
    local m, kept, dead, unused
    ir = ap_ir() do ir, b, (xs,)
        m = ap_map!(b, xs) do bb, el
            kept = value!(bb, AP_F, el, Literal(1); type = Int)
            dead = value!(bb, AP_F, el, Literal(2); type = Int)
            (kept,)
        end
        unused = ap_map!((bb, el) -> (value!(bb, AP_F, el; type = Int),), b, xs)
        return!(b, result(ir, m))
    end
    @test removable(ir, m) && effects(ir, m) == AP_PURE
    @test dce!(ir) == (; ops = 2, slots = 0)
    @test isalive(ir, m) && isalive(ir, kept) && !isalive(ir, dead) && !isalive(ir, unused)
    @test isempty(verify(ir; throw = false)) && dce!(ir).ops == 0
    for n in (0, 2)
        ir = ap_ir() do ir, b, (xs,)
            u = ap_map!(b, xs; kind = AP_UNZIP, types = fill(AP_V, n)) do bb, el
                ntuple(k -> value!(bb, AP_F, el, Literal(k); type = Int), n)
            end
            add!(b, AP_LOG, results(ir, u)...; types = (Int,))
            return!(b, xs)
        end
        @test dce!(ir).ops == (n == 0 ? 1 : 0) && ap_count(ir, AP_F) == n
        @test isempty(verify(ir; throw = false))
    end
    # An effect in the body keeps the owner.
    ir = ap_ir() do ir, b, (xs,)
        ap_map!((bb, el) -> (value!(bb, AP_LOG, el; type = Int),), b, xs)
        return!(b, xs)
    end
    @test !removable(ir, only(o for o in RegionIR.ops(ir, ROOT) if kind(ir, o) == AP_MAP))
    @test dce!(ir).ops == 0 && ap_count(ir, AP_MAP) == 1
    # So does a binding that the yield reads, since the read can fail.
    ir = ap_ir() do ir, b, (xs,)
        ap_map!((bb, el) -> (GlobalRef(Base, :ap_undefined_global),), b, xs)
        return!(b, xs)
    end
    @test dce!(ir).ops == 0 && ap_count(ir, AP_MAP) == 1

    # Merging works inside the body and leaves the yield alone.
    ir = ap_ir() do ir, b, (xs,)
        m = ap_map!(b, xs) do bb, el
            (value!(bb, AP_F, value!(bb, AP_F, el; type = Int), value!(bb, AP_F, el; type = Int); type = Int),)
        end
        return!(b, result(ir, m))
    end
    @test cse!(ir) == 1 && isempty(verify(ir; throw = false)) && ap_count(ir, AP_F) == 2

    # The body runs any number of times, so invariant operations leave it. Operations
    # that use an element or have effects stay.
    local inv, varying, logged
    ir = ap_ir(Any[AP_V, Int]) do ir, b, (xs, c)
        m = ap_map!(b, xs) do bb, el
            inv = value!(bb, AP_F, c, Literal(2); type = Int)
            logged = value!(bb, AP_LOG, c; type = Int)
            varying = value!(bb, AP_F, el, inv, logged; type = Int)
            (varying,)
        end
        return!(b, result(ir, m))
    end
    m = only(o for o in RegionIR.ops(ir, ROOT) if kind(ir, o) == AP_MAP)
    body = region(ir, m, :body)
    @test RegionIR.isloop(ir, m)
    @test licm!(ir) == 1
    @test RegionIR.def_region(ir, inv) == ROOT
    @test RegionIR.def_region(ir, varying) == body && RegionIR.def_region(ir, logged) == body
    @test isempty(verify(ir; throw = false))
    # An owner whose regions only complete it is no loop.
    ir = ap_ir(Any[AP_V, Int]) do ir, b, (xs, c)
        s = build!(b, AP_SCOPE; types = (Int,), regions = 1) do op
            bb = only(region_builders(b, op))
            yield!(bb, value!(bb, AP_F, c; type = Int))
        end
        return!(b, result(ir, s))
    end
    @test licm!(ir) == 0
end

@testset "Julia IR" begin
    # The Julia layer has no statement for a foreign owner.
    ir = RegionIR.structurize(only(Base.code_ircode(identity, (AP_V,)))[1]; profile = :single_exit)
    ret = terminator(ir, ROOT)
    xs = arguments(ir, ROOT)[2]
    b = Builder(ir, RegionIR.before(ret))
    unchecked() do
        ap_map!((bb, el) -> (el,), b, xs)
    end
    @test_throws "cannot export ap.map to Julia IR" Core.Compiler.IRCode(ir)
end

end
