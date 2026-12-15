# Copy operations and regions from one IR into another.

using RegionIR: IR, Op, Value, Region, Builder, Literal, Absent, Token, ROOT, add!, value!,
                build!, if!, loop!, yield!, break!, continue!, return!, region_builders,
                arguments, results, result, regions, region, operands, operand, attributes,
                kind, ops, terminator, walk, verify, isalive, before, after, at_end, at_start,
                inline!, copy_region!, CopyMap, julia_info, lattice, known_constant, callee,
                source_location, effects, dce!, cse!, setoperand!, expand_loops!,
                K_JL_CALL, K_JL_VALUE, K_RETURN, K_IF, K_LOOP, K_TRY, K_CFG

il_ops(ir) = (out = Op[]; walk(op -> push!(out, op), ir); out)
il_printed(ir) = sprint(show, MIME"text/plain"(), ir)

# Check every copy against its original: kind, attributes, flags, types, and operands,
# edges and regions that name what `map` gives for those of the original.
function il_faithful(dst, src, map::CopyMap, copied)
    through(x) = x isa Value ? map.values[x] : x isa Token ? Token(map.ops[x.op]) : x
    function target(t)
        RegionIR.isentry(t) && return RegionIR.entry(map.regions[RegionIR.entry_region(t)])
        RegionIR.iscompletion(t) && return RegionIR.completion(map.ops[RegionIR.completed_op(t)])
        return t
    end
    return all(copied) do op
        new = map.ops[op]
        kind(dst, new) == kind(src, op) && attributes(dst, new) === attributes(src, op) &&
            RegionIR.flags(dst, new) == RegionIR.flags(src, op) &&
            Any[through(x) for x in operands(src, op)] == collect(operands(dst, new)) &&
            [RegionIR.type(src, v) for v in results(src, op)] ==
                [RegionIR.type(dst, map.values[v]) for v in results(src, op)] &&
            [map.values[v] for v in results(src, op)] == collect(results(dst, new)) &&
            [map.regions[r] for r in regions(src, op)] == collect(regions(dst, new)) &&
            all(r -> [RegionIR.type(src, v) for v in arguments(src, r)] ==
                     [RegionIR.type(dst, map.values[v]) for v in arguments(src, r)], regions(src, op)) &&
            (!RegionIR.isexplicit(src, op) ||
             [(target(RegionIR.target(src, e)), Any[through(x) for x in arguments(src, e)])
              for e in RegionIR.edges(src, op)] ==
             [(RegionIR.target(dst, e), collect(arguments(dst, e))) for e in RegionIR.edges(dst, new)]) &&
            (RegionIR.next_op(src, op) === nothing ? RegionIR.next_op(dst, new) === nothing ||
                                                    !(RegionIR.next_op(dst, new) in values(map.ops)) :
             !haskey(map.ops, RegionIR.next_op(src, op)) ||
             RegionIR.next_op(dst, new) == map.ops[RegionIR.next_op(src, op)])
    end
end

module IL
    counter::Int = 0
    const table = [1, 2, 3]
    @noinline bump(x) = (global counter += 1; x)
end

il_axpy(a::Float32, x::Float32, y::Float32) = muladd(a, x, y) + 1f0
il_sum(x::Int, n::Int) = (s = 0; for i in 1:n; s += i > x ? 2i : x + IL.table[1]; end; s)
il_checked(x::Int) = (x > 0 ? x : throw(DomainError(x))) * 2
il_guarded(x::Float64) = try
    x > 0 ? sqrt(x) : error("negative")
catch
    -1.0
end
function il_recovered(x::Float64)
    y = try
        x > 0 ? sqrt(x) : error("negative")
    catch
        -1.0
    end
    return y + IL.table[1]
end
il_effect(x::Int) = IL.bump(x) + IL.bump(x)
il_nested(x::Float32, y::Float32, s::Float32) = x > y ? sqrt(x - y) : s
il_early(x::Int) = (x > 0 && return 1; s = 0; for i in x:0; s += i; end; s)
il_never(x::Int) = throw(DomainError(x))
il_found(v::Vector{Int}) = (for x in v; x > 3 && return x; end; 0)
il_const(x::Int) = 42
il_identity(x::Int) = x
il_static(x::Vector{T}) where {T} = T
il_site(x::Int, n::Int) = x - n
il_host(x) = x
il_host(x, y) = x
il_host(x, y, z) = x

il_src(f, tt; profile = :single_exit, kwargs...) =
    only(RegionIR.code_structured(f, tt; profile, kwargs...))[1]

# Replace what `host(args...)` returns by `f` of its arguments and run it.
function il_into_host(f, tt, inputs; args = nothing)
    src = il_src(f, tt)
    dst = il_src(il_host, tt)
    ret = terminator(dst, ROOT)
    params = arguments(dst, ROOT)
    r = inline!(dst, before(ret), src, args === nothing ? Any[Literal(f), params[2:end]...] : args(params))
    setoperand!(dst, RegionIR.Use(ret, 1), r)
    verify(dst; profile = :single_exit)
    any(op -> kind(dst, op) in (RegionIR.K_SCF_FOR, RegionIR.K_SCF_WHILE), il_ops(dst)) &&
        expand_loops!(dst)
    back = CC.IRCode(dst)
    CC.verify_ir(back)
    oc = rt_lower(back)
    return dst, all(x -> oc(x...) == f(x...), inputs)
end

@testset "inlining" begin

@testset "into an IR built by hand" begin
    src = il_src(il_axpy, (Float32, Float32, Float32))
    printed, nbindings, nliterals = il_printed(src), length(src.bindings), length(src.literals)
    dst = IR(Any[Nothing, Float32, Float32])
    _, x, y = arguments(dst, ROOT)
    b = Builder(dst)
    r = inline!(dst, at_end(ROOT), src, Any[Literal(il_axpy), x, Literal(2f0), y])
    return!(b, r)
    @test isempty(verify(dst; throw = false, profile = :single_exit))
    # The source is as it was.
    @test il_printed(src) == printed && length(src.bindings) == nbindings &&
          length(src.literals) == nliterals
    originals = filter(op -> kind(src, op) != K_RETURN, il_ops(src))
    copies = filter(op -> kind(dst, op) != K_RETURN, il_ops(dst))
    @test length(copies) == length(originals) >= 2
    @test r == result(dst, last(copies))
    # Julia's facts came along: callees resolve, constants are known and effects are those
    # of the source.
    info = julia_info(dst)
    @test info.valid_worlds == julia_info(src).valid_worlds
    @test all(zip(originals, copies)) do (op, new)
        kind(dst, new) == kind(src, op) && RegionIR.flags(dst, new) == RegionIR.flags(src, op) &&
            callee(dst, new) == callee(src, op) && effects(dst, new) == effects(src, op) &&
            lattice(dst, result(dst, new)) == lattice(src, result(src, op)) &&
            info.info[new] === julia_info(src).info[op]
    end
    @test any(op -> callee_is(dst, op, Core.Intrinsics.muladd_float), copies)
    @test Literal(2f0) in operands(dst, first(copies))
    @test something(known_constant(dst, Literal(2f0))) === 2f0
    # Each copy reports the frames of its original.
    @test all(zip(originals, copies)) do (op, new)
        source_location(dst, new) == source_location(src, op)
    end
    @test any(op -> !isempty(source_location(dst, op)), copies)
    # The destination is not Julia IR, so it cannot be exported.
    @test_throws "converted to a consumer's types" CC.IRCode(dst)
    @test dce!(dst).ops == 0 && cse!(dst) == 0
    # A second copy of the same computation merges with the first.
    dst2 = IR(Any[Nothing, Float32, Float32])
    _, x, y = arguments(dst2, ROOT)
    b = Builder(dst2)
    rs = [inline!(dst2, at_end(ROOT), src, Any[Literal(il_axpy), x, Literal(2f0), y]) for _ in 1:2]
    return!(b, value!(b, K_TEST_ADD, rs...; type = Float32))
    @test cse!(dst2) == length(originals)
    @test isempty(verify(dst2; throw = false))
end

@testset "a consumer's rules stay in force" begin
    struct ILRules end
    RegionIR.layer_problems(::ILRules, ir::IR) =
        [op => "no test.mul here" for op in il_ops(ir) if kind(ir, op) == K_TEST_MUL]
    src = il_src(il_axpy, (Float32, Float32, Float32))
    dst = IR(Any[Nothing, Float32]; ext = ILRules())
    x = arguments(dst, ROOT)[2]
    b = Builder(dst)
    r = inline!(dst, at_end(ROOT), src, Any[Literal(il_axpy), x, x, x])
    return!(b, value!(b, K_TEST_MUL, r, r; type = Float32))
    @test julia_info(dst).rules === ILRules()
    @test [i.message for i in verify(dst; throw = false)] == ["no test.mul here"]
end

@testset "into Julia IR" begin
    for (f, tt, inputs) in ((il_axpy, (Float32, Float32, Float32), [(1f0, 2f0, 3f0), (-2f0, 0.5f0, 1f0)]),
                            (il_sum, (Int, Int), [(0, 0), (2, 5), (7, 3)]),
                            (il_effect, (Int,), [(1,), (5,)]))
        dst, same = il_into_host(f, tt, inputs)
        @test same
    end
    # A throwing arm ends in `unreachable` and stays inside its `if`.
    dst, same = il_into_host(il_checked, (Int,), [(3,), (9,)])
    @test same
    @test_throws DomainError rt_lower(CC.IRCode(dst))(-1)
    # After an `if` that never completes, the arm around it ends in a `yield` that is
    # never reached. The result comes through both `if`s.
    src = il_src(il_nested, (Float32, Float32, Float32))
    @test any(r -> kind(src, terminator(src, r)) == RegionIR.K_YIELD,
              [r for op in il_ops(src) if kind(src, op) == K_IF for r in regions(src, op)])
    dst, same = il_into_host(il_nested, (Float32, Float32, Float32), [(5f0, 1f0, 2f0), (1f0, 5f0, 2f0)])
    @test same && count(op -> kind(dst, op) == K_RETURN, il_ops(dst)) == 1

    # A `try` comes with its handler, cells and tokens.
    src = il_src(il_recovered, (Float64,))
    @test any(op -> kind(src, op) == K_TRY, il_ops(src))
    dst, same = il_into_host(il_recovered, (Float64,), [(4.0,), (-4.0,)])
    @test same && any(op -> kind(dst, op) == K_TRY, il_ops(dst))
    # A function that returns early has its remaining code in the other arm of an `if`.
    # Each `return` becomes a `yield` to a result of that `if`.
    src = il_src(il_early, (Int,))
    @test count(op -> kind(src, op) == K_RETURN, il_ops(src)) == 2
    dst, same = il_into_host(il_early, (Int,), [(3,), (0,), (-4,)])
    @test same && count(op -> kind(dst, op) == K_RETURN, il_ops(dst)) == 1

    # A copy keeps the line of its call site and adds the frames of the source.
    src = il_src(il_sum, (Int, Int))
    dst = il_src(il_site, (Int, Int))
    call = first(ops(dst, ROOT))
    site = source_location(dst, call)
    mark = RegionIR.nops(dst)
    inline!(dst, after(call), src, Any[Literal(il_sum), arguments(dst, ROOT)[2:3]...])
    copies = filter(op -> op.id > mark, il_ops(dst))
    originals = il_ops(src)
    @test length(site) >= 2 && source_location(dst, call) == site
    @static if VERSION >= v"1.12-"
        # The tail `if` of the source has one more operation, the `yield` of each arm.
        located = [(op, julia_info(dst).debuginfo.edges[RegionIR.location(dst, new)[2]], new)
                   for (op, new) in zip(originals, copies) if kind(dst, new) == kind(src, op) &&
                                                             !isempty(source_location(src, op))]
        @test length(located) > 10
        @test all(located) do (op, _, new)
            frames = source_location(dst, new)
            frames[1] == site[1] && frames[2:end] == source_location(src, op)
        end
    end
    @test all(op -> length(source_location(dst, op)) >= 1 && source_location(dst, op)[1] == site[1], copies)
    @test isempty(verify(dst; throw = false, profile = :single_exit))
end

@testset "what the call returns" begin
    function returned(f, tt, args...)
        dst = IR(Any[Nothing, Int])
        x = arguments(dst, ROOT)[2]
        r = inline!(dst, at_end(ROOT), il_src(f, tt), Any[Literal(f), (a === :x ? x : a for a in args)...])
        return dst, x, r
    end
    dst, x, r = returned(il_const, (Int,), :x)
    @test r == Literal(42) && isempty(ops(dst, ROOT))
    dst, x, r = returned(il_identity, (Int,), :x)
    @test r == x
    dst, x, r = returned(il_identity, (Int,), Literal(7))
    @test r == Literal(7) && something(known_constant(dst, r)) === 7
    # A binding that the return reads is read once where the return was.
    src = IR(Any[Nothing, Int]; ext = fresh_info(Any[Nothing, Int]))
    b = Builder(src)
    value!(b, K_JL_CALL, Literal(IL.bump), arguments(src, ROOT)[2]; type = Int)
    return!(b, GlobalRef(IL, :counter))
    dst = IR(Any[Nothing, Int])
    r = inline!(dst, at_end(ROOT), src, Any[Literal(nothing), arguments(dst, ROOT)[2]])
    read = last(collect(ops(dst, ROOT)))
    @test r == result(dst, read) && kind(dst, read) == K_JL_VALUE
    @test operand(dst, read, :value) == GlobalRef(IL, :counter)
    @test [kind(dst, op) for op in ops(dst, ROOT)] == [K_JL_CALL, K_JL_VALUE]
    # An arm that never completes can still end in a `yield`. It cannot supply the result
    # of the `if`, so its copy ends in `unreachable`.
    src = IR(Any[Bool, Int])
    c, p = arguments(src, ROOT)
    b = Builder(src)
    if!(b, c) do t, e, _
        return!(t, p)
        if!(e, c) do t2, e2, _
            add!(t2, K_TEST_EFFECT, p)
            RegionIR.unreachable!(t2)
            RegionIR.unreachable!(e2)
        end
        yield!(e)
    end
    RegionIR.unreachable!(b)
    verify(src)
    dst = IR(Any[Bool, Int])
    r = inline!(dst, at_end(ROOT), src, Any[arguments(dst, ROOT)...])
    return!(Builder(dst), r)
    @test isempty(verify(dst; throw = false, profile = :single_exit))
    outer = RegionIR.def(dst, r).op
    @test kind(dst, outer) == K_IF && RegionIR.type(dst, r) == Int
    @test kind(dst, terminator(dst, region(dst, outer, :then))) == RegionIR.K_YIELD
    @test kind(dst, terminator(dst, region(dst, outer, :else))) == RegionIR.K_UNREACHABLE
    @test count(op -> kind(dst, op) == K_TEST_EFFECT, il_ops(dst)) == 1
    # A layer without such an operation cannot move the read.
    plain = IR(Any[Int])
    return!(Builder(plain), GlobalRef(IL, :counter))
    dst = IR(Any[Int])
    @test_throws "evaluated at the return" inline!(dst, at_end(ROOT), plain, Any[Literal(1)])
end

@testset "what cannot be inlined" begin
    src = il_src(il_axpy, (Float32, Float32, Float32))
    dst = IR(Any[Nothing, Float32])
    x = arguments(dst, ROOT)[2]
    unchanged(f) = (n = RegionIR.nops(dst); ext = dst.ext; f(); RegionIR.nops(dst) == n && dst.ext === ext)
    here = at_end(ROOT)
    @test unchanged() do
        @test_throws "the source takes 4 arguments" inline!(dst, here, src, Any[x, x, x])
        @test_throws "argument 3 is" inline!(dst, here, src, Any[Literal(il_axpy), x, GlobalRef(IL, :counter), x])
        @test_throws "argument 2 is" inline!(dst, here, src, Any[Literal(il_axpy), Absent(), x, x])
        @test_throws "argument 4 is" inline!(dst, here, src, Any[Literal(il_axpy), x, x, Literal(Expr(:boundscheck))])
        @test_throws "argument 4 is" inline!(dst, here, src, Any[Literal(il_axpy), x, x, Value(99)])
        # Also when the source never uses the argument, or returns it as it is.
        @test_throws "argument 2 is" inline!(dst, here, il_src(il_const, (Int,)), Any[Literal(il_const), Value(99)])
        @test_throws "argument 2 is" inline!(dst, here, il_src(il_identity, (Int,)), Any[Literal(il_identity), Value(99)])
        @test_throws "the same IR" inline!(src, at_start(ROOT), src, Any[arguments(src, ROOT)...])
        @test_throws "unstructured `cfg`" inline!(dst, here, il_src(il_axpy, (Float32, Float32, Float32); profile = :cfg),
                                                  Any[Literal(il_axpy), x, x, x])
        @test_throws "never returns" inline!(dst, here, il_src(il_never, (Int,)), Any[Literal(il_never), x])
        # A source under construction has no terminator in its root region.
        unfinished = IR(Any[Int])
        @test_throws "has no terminator" inline!(dst, here, unfinished, Any[x])
        value!(Builder(unfinished), K_TEST_OPAQUE, arguments(unfinished, ROOT)[1]; type = Int)
        @test_throws "has no terminator" inline!(dst, here, unfinished, Any[x])
        @test_throws "reads a static parameter" inline!(dst, here, il_src(il_static, (Vector,)),
                                                        Any[Literal(il_static), x])
    end
    # Returns that the code after their `if` can follow, or inside a `try` or a loop,
    # would need another control structure. A `return` that leaves a loop follows the loop
    # in such an `if` in both profiles.
    for (f, tt, profile) in ((il_early, (Int,), :exits), (il_guarded, (Float64,), :single_exit),
                             (il_found, (Vector{Int},), :exits),
                             (il_found, (Vector{Int},), :single_exit))
        early = il_src(f, tt; profile)
        @test count(op -> kind(early, op) == K_RETURN, il_ops(early)) > 1
        @test unchanged() do
            @test_throws "`inline!` follows a `core.return` only at the end of the function body" inline!(
                dst, here, early, Any[Literal(f), x])
        end
    end
    # Arms that return values of a consumer's types need one type.
    mixed = IR(Any[Bool, :scalar])
    c, p = arguments(mixed, ROOT)
    b = Builder(mixed)
    if!(b, c) do t, e, _
        return!(t, p)
        return!(e, value!(e, K_TEST_OPAQUE, p; type = :vector))
    end
    RegionIR.unreachable!(b)
    verify(mixed)
    @test unchanged() do
        @test_throws "which have no common type" inline!(dst, here, mixed, Any[Literal(true), x])
    end
    same = IR(Any[Bool, :wide])
    c, p = arguments(same, ROOT)
    b = Builder(same)
    if!(b, c) do t, e, _
        return!(t, p)
        return!(e, value!(e, K_TEST_OPAQUE, p; type = :scalar))
    end
    RegionIR.unreachable!(b)
    host = IR(Any[Bool, :scalar])
    hc, hp = arguments(host, ROOT)
    r = inline!(host, at_end(ROOT), same, Any[hc, hp])
    return!(Builder(host), r)
    @test RegionIR.type(host, r) === :scalar
    @test isempty(verify(host; throw = false))
    # Nothing can follow a terminator.
    return!(Builder(dst), x)
    @test unchanged() do
        @test_throws "nothing can follow the terminator" inline!(dst, here, src, Any[Literal(il_axpy), x, x, x])
    end
    @static if VERSION >= v"1.12-"
        # The facts of both functions must hold in one world.
        code, _ = only(Base.code_ircode(il_axpy, (Float32, Float32, Float32)))
        w = Base.get_world_counter()
        old = RegionIR.structurize(with_worlds(code, w - 2, w - 1); profile = :single_exit)
        new = RegionIR.structurize(with_worlds(code, w, w); profile = :single_exit)
        wide = RegionIR.structurize(with_worlds(code, w - 1, typemax(UInt)); profile = :single_exit)
        args(ir) = Any[Literal(il_axpy), arguments(ir, ROOT)[2:end]...]
        @test_throws "do not overlap" inline!(new, before(terminator(new, ROOT)), old, args(new))
        @test julia_info(new).valid_worlds == CC.WorldRange(w, w)
        inline!(wide, before(terminator(wide, ROOT)), old, args(wide))
        @test julia_info(wide).valid_worlds == CC.WorldRange(w - 1, w - 1)
        @test isempty(verify(wide; throw = false))
    end
end

@testset "copies of copies" begin
    # An IR built by hand has no lines of its own. Inlining it passes on the frames of
    # what was inlined into it.
    src = il_src(il_axpy, (Float32, Float32, Float32))
    mid = IR(Any[Nothing, Float32])
    x = arguments(mid, ROOT)[2]
    b = Builder(mid)
    return!(b, inline!(mid, at_end(ROOT), src, Any[Literal(il_axpy), x, x, x]))
    originals = filter(op -> kind(src, op) != K_RETURN, il_ops(src))
    for dst in (IR(Any[Nothing, Float32]), il_src(il_host, (Float32,)))
        fresh = !(dst.ext isa RegionIR.JuliaInfo)
        ret = terminator(dst, ROOT)
        pos = ret === nothing ? at_end(ROOT) : before(ret)
        mark = RegionIR.nops(dst)
        r = inline!(dst, pos, mid, Any[Literal(nothing), arguments(dst, ROOT)[2]])
        copies = filter(op -> op.id > mark, il_ops(dst))
        @test length(copies) == length(originals)
        @test all(zip(originals, copies)) do (op, new)
            callee(dst, new) == callee(src, op) && effects(dst, new) == effects(src, op)
        end
        @static if VERSION >= v"1.12-"
            @test all(zip(originals, copies)) do (op, new)
                frames = source_location(dst, new)
                frames[max(end - length(source_location(src, op)) + 1, 1):end] == source_location(src, op)
            end
        end
        fresh || (setoperand!(dst, RegionIR.Use(ret, 1), r); @test rt_lower(CC.IRCode(dst))(2f0) == il_axpy(2f0, 2f0, 2f0))
    end
end

@testset "copy_region!" begin
    # A loop over a pair of counters with an early exit, built from the test dialect.
    function source()
        src = IR(Any[Int, Int])
        n, m = arguments(src, ROOT)
        b = Builder(src)
        local pinned
        lp = loop!(b, Literal(0), n; types = (Int,)) do body, (i, acc), lp
            pinned = value!(body, K_TEST_SCALE, acc; type = Int, attributes = (; factor = 3), flags = 64)
            add!(body, K_TEST_REF, Token(RegionIR.def(src, pinned).op))
            c = value!(body, K_TEST_LT, i, m; type = Bool)
            if!(body, c) do t, e, _
                p, q = results(src, add!(t, K_TEST_PAIR, i, pinned; types = (Int, Float64)))
                continue!(t, lp, value!(t, K_TEST_ADD, i, Literal(1); type = Int), p)
                break!(e, lp, acc)
            end
            RegionIR.unreachable!(body)
        end
        return!(b, result(src, lp))
        verify(src)
        return src, lp
    end
    src, lp = source()
    printed = il_printed(src)
    body = region(src, lp, :body)
    # Copy the whole function. Its arguments become a value and a literal.
    dst = IR(Any[Float64, Int])
    x = arguments(dst, ROOT)[2]
    map = CopyMap()
    map.values[arguments(src, ROOT)[1]] = x
    map.values[arguments(src, ROOT)[2]] = Literal(10)
    @test copy_region!(dst, at_end(ROOT), src, ROOT, map) === map
    @test isempty(verify(dst; throw = false))
    @test il_faithful(dst, src, map, il_ops(src)) && il_printed(src) == printed
    @test length(il_ops(dst)) == length(il_ops(src)) && dst.ext === nothing
    @test Literal(10) in operands(dst, map.ops[first(o for o in il_ops(src) if kind(src, o) == K_TEST_LT)])
    # The copies take the location of the place they go to.
    @test all(op -> RegionIR.location(dst, op) == RegionIR.NO_LOC, il_ops(dst))

    # Copy the loop body without its terminator into a loop of another IR. Its edges need
    # the loop they continue and complete.
    function target()
        dst = IR(Any[Int])
        b = Builder(dst)
        lp2 = add!(b, K_LOOP, Literal(1), Literal(2); types = (Int,), regions = 1,
                   region_args = ((Int, Int),))
        return dst, lp2, region(dst, lp2, :body)
    end
    stop = terminator(src, body)
    dst, lp2, body2 = target()
    function outside(dst, lp2, body2)
        map = CopyMap()
        foreach((v, w) -> map.values[v] = w, arguments(src, body), arguments(dst, body2))
        map.values[arguments(src, ROOT)[2]] = arguments(dst, ROOT)[1]
        map.ops[lp] = lp2
        map.regions[body] = body2
        return map
    end
    map = outside(dst, lp2, body2)
    copy_region!(dst, at_end(body2), src, body, map; stop)
    RegionIR.unreachable!(Builder(dst, body2))
    return!(Builder(dst), result(dst, lp2))
    @test isempty(verify(dst; throw = false))
    copied = filter(op -> op != stop && RegionIR.encloses(src, body, src.op_parent[op.id]), il_ops(src))
    @test il_faithful(dst, src, map, copied) && !haskey(map.ops, stop)
    # Every outside reference needs an entry, and nothing changes without one.
    for (drop, message) in ((m -> delete!(m.values, arguments(src, ROOT)[2]), "give it a value in `map.values`"),
                            (m -> delete!(m.ops, lp), "give it an operation in `map.ops`"),
                            (m -> delete!(m.regions, body), "give it a region in `map.regions`"),
                            (m -> m.values[arguments(src, body)[1]] = GlobalRef(IL, :counter), "not a live `Value` or a `Literal`"))
        dst, lp2, body2 = target()
        map = outside(dst, lp2, body2)
        drop(map)
        n = RegionIR.nops(dst)
        @test_throws message copy_region!(dst, at_end(body2), src, body, map; stop)
        @test RegionIR.nops(dst) == n
    end
    dst, lp2, body2 = target()
    @test_throws "`stop` must be an operation directly in" copy_region!(dst, at_end(body2), src, body,
                                                                         outside(dst, lp2, body2); stop = lp)
    # A token that names an operation outside the copy needs one as well.
    named = IR(Any[Int])
    b = Builder(named)
    outer = add!(b, K_TEST_EFFECT, arguments(named, ROOT)[1])
    blk = build!(b, RegionIR.K_BLOCK; regions = 1) do op
        bb = only(region_builders(b, op))
        add!(bb, K_TEST_REF, Token(outer))
        yield!(bb)
    end
    return!(b, Literal(0))
    dst = IR(Any[Int])
    other = add!(Builder(dst), K_TEST_EFFECT, arguments(dst, ROOT)[1])
    inside = region(named, blk, :body)
    @test_throws "names $outer of the source by token" copy_region!(dst, at_end(ROOT), named, inside;
                                                                     stop = terminator(named, inside))
    map = CopyMap()
    map.ops[outer] = other
    copy_region!(dst, at_end(ROOT), named, inside, map; stop = terminator(named, inside))
    @test operand(dst, last(collect(ops(dst, ROOT))), :of) == Token(other)

    # The blocks of a `cfg` can use a value before the block that defines it comes.
    src = IR(Any[Int])
    b = Builder(src)
    cfg = add!(b, K_CFG; regions = 3, types = ())
    first_block, last_block, middle = regions(src, cfg)
    add!(Builder(src, first_block), RegionIR.K_BR; edges = [RegionIR.entry(middle) => ()])
    late = value!(Builder(src, middle), K_TEST_ADD, arguments(src, ROOT)[1], Literal(1); type = Int)
    add!(Builder(src, middle), RegionIR.K_BR; edges = [RegionIR.entry(last_block) => ()])
    add!(Builder(src, last_block), K_TEST_REF, Token(RegionIR.def(src, late).op))
    return!(Builder(src, last_block), late)
    RegionIR.unreachable!(b)
    verify(src; profile = :cfg)
    dst = IR(Any[Int])
    map = CopyMap()
    map.values[arguments(src, ROOT)[1]] = arguments(dst, ROOT)[1]
    copy_region!(dst, at_end(ROOT), src, ROOT, map)
    @test isempty(verify(dst; throw = false, profile = :cfg))
    @test il_faithful(dst, src, map, il_ops(src))
end

end
