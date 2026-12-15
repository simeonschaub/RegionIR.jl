# Place the body of a function from another IR at a call site (see `copy_region!` in
# core/copy.jl), and carry the facts of Julia's layer along.

"""
    inline!(dst, pos, src, args) -> operand

Copy the body of the function `src` to `pos` in `dst` and return the operand that holds
its return value there, in the form [`operands`](@ref) uses. `args` gives one `Value` or
[`Literal`](@ref) of `dst` per argument of the root region of `src`. For IR imported from
Julia the first one stands for the function itself.

`src` must be structured so that its returns end the function body: lift imported IR to
`:single_exit` first (see [`structurize`](@ref)). The root region ends in `core.return`,
or in a `core.if` whose arms each end in a `return`, in a nested `if` of this form, or
without completing, as after a call that throws. Such an `if` gets a result in `dst` and
each `return` becomes the `yield` that supplies it, so a `dst` in `:single_exit` form
stays in that form. Everything else is copied as it is, including loops, a `core.try`
with its cells and tokens, and `unreachable`.

The copies keep their kinds, attributes, flags and types. If `src` has Julia's layer, `dst`
receives its facts as well:

- Lattice elements, call information and phi flags, as [`lattice`](@ref),
  [`known_constant`](@ref), [`callee`](@ref) and [`effects`](@ref) read them.
- Source locations. [`source_location`](@ref) gives the frames of the source function
  after the frames of the location at `pos`.
- Bindings stay `GlobalRef` operands. `dst` takes the world range of `src`, or the
  intersection with its own, so that they resolve as inference saw them.

A `dst` that was not imported from Julia gets a [`JuliaInfo`](@ref) for these facts and
counts as converted to a consumer's types, as after [`setlayer!`](@ref). Its own layer
keeps supplying the verification rules.

An `ArgumentError` reports, before `dst` changes,

- a wrong number of arguments, or one that is not a live `Value` or a `Literal` that
  needs no evaluation,
- a source that never returns, that still holds an unstructured `cfg`, or whose root
  region has no terminator yet,
- a `core.return` anywhere else: inside a loop or a `try`, or in an `if` that the code
  after it can follow (an early return). A `return` that leaves a loop early has this
  form after the loop in `:single_exit` too,
- arms that return values of different types that are not Julia types,
- an operation that reads a static parameter of the source method,
- world ranges of `src` and `dst` that do not overlap,
- a position after a terminator.

The values of `args` must belong to the argument types of `src`, since the copied facts
assume them. `src` is never modified and must be another IR than `dst`. Like a
[`Builder`](@ref), `inline!` does not verify `dst`.
"""
function inline!(dst::IR, pos::Position, src::IR, args)
    dst === src && throw(ArgumentError("the source and the destination are the same IR"))
    args = anyvec(args)
    params = arguments(src, ROOT)
    length(args) == length(params) || throw(ArgumentError(
        "the source takes $(length(params)) arguments, including the function itself " *
        "for imported Julia IR, not $(length(args))"))
    map = CopyMap()
    for (i, (p, a)) in enumerate(zip(params, args))
        a isa Value && isalive(dst, a) ||
            a isa Literal && !evaluated(src, a) && !evaluated(dst, a) ||
            throw(ArgumentError("argument $i is $(repr(a)): pass a live `Value` of the " *
                                "destination or a `Literal` that needs no evaluation"))
        map.values[p] = a
    end
    tails = return_tails(dst, src, map)
    check_placement(dst, K_IF, pos)
    check_references(dst, src, collect(ops(src, ROOT)), map)
    c = Copier(dst, src, map, pos)
    x = inline_region!(c, Builder(dst, pos), ROOT, tails)
    finish!(c)
    return x
end

# The operation that ends each region on the way to a `return`, with the type in `dst` of
# the value returned through it: the `return` itself, or an `if` without results that is the
# last operation before the terminator and whose arms all return this way or never complete.
function return_tails(dst::IR, src::IR, map::CopyMap)
    terminator(src, ROOT) === nothing && throw(ArgumentError(
        "the root region of the source has no terminator: finish the function first"))
    src.op_kind[first_op(src, ROOT).id] == K_CFG && throw(ArgumentError(
        "the source is an unstructured `cfg`: lift it to :single_exit before inlining it"))
    tails = Dict{Region, Tuple{Op, Any}}()
    function returned_type(ret::Op)
        problem = copy_problem(src.ext, src, ret)
        problem === nothing || throw(ArgumentError("cannot copy core.return $ret: $problem"))
        x = operand(src, ret, :value)
        x isa Value || !evaluated(src, x) || reads_operands(src.ext) || throw(ArgumentError(
            "$ret of the source returns $(repr(x)), which is evaluated at the return, " *
            "and its layer has no operation that reads it earlier"))
        x isa Value || return init_type(src.ext, src, x)
        a = get(map.values, x, nothing)         # an argument of the source
        a === nothing && return src.val_type[x.id]
        return a isa Value ? dst.val_type[a.id] : init_type(src.ext, src, a)
    end
    # How control leaves region `r`: through an accepted `return`, never, or by completing
    # its owner. A `yield` after an `if` that never completes is itself never reached.
    function ending!(r::Region)
        t = terminator(src, r)
        t === nothing && return :completes
        k = src.op_kind[t.id]
        if k == K_RETURN
            tails[r] = (t, returned_type(t))
            return :returns
        end
        k == K_UNREACHABLE || k == K_YIELD || return :completes
        p = prev_op(src, t)
        if p !== nothing && src.op_kind[p.id] == K_IF && isempty(results(src, p))
            endings = Symbol[ending!(arm) for arm in regions(src, p)]
            if !(:completes in endings) && :returns in endings
                types = Any[tails[arm][2] for arm in regions(src, p) if haskey(tails, arm)]
                tails[r] = (p, join_types(types))
                return :returns
            end
            all(==(:never), endings) && return :never
        end
        return k == K_UNREACHABLE ? :never : :completes
    end
    reached = ending!(ROOT) === :returns
    accepted = reached ? reachable_returns(src, tails) : Set{Op}()
    walk(src) do op
        src.op_kind[op.id] == K_RETURN && !(op in accepted) && throw(ArgumentError(
            "$op of the source returns from inside " *
            "$(src.op_kind[owner(src, src.op_parent[op.id]).id]): `inline!` follows a " *
            "`core.return` only at the end of the function body, through `if`s whose every " *
            "arm returns or never completes"))
    end
    reached || throw(ArgumentError(
        "the source never returns: its root region ends in " *
        "$(src.op_kind[terminator(src, ROOT).id]), so there is no value to return here"))
    return tails
end

function reachable_returns(src::IR, tails::Dict{Region, Tuple{Op, Any}})
    out = Set{Op}()
    work = Region[ROOT]
    while !isempty(work)
        t = tails[pop!(work)][1]
        if src.op_kind[t.id] == K_RETURN
            push!(out, t)
        else
            append!(work, filter(arm -> haskey(tails, arm), regions(src, t)))
        end
    end
    return out
end

# One type for the values of several arms. Julia types join in a `Union`.
function join_types(types::Vector{Any})
    T = types[1]
    all(S -> S === T, types) && return T
    all(S -> S isa Type, types) && return Union{types...}
    throw(ArgumentError("the arms of the source return values of types " *
                        "$(join(unique(types), ", ")), which have no common type"))
end

# Copy region `r` up to the operation that ends it and return the operand that holds the
# value returned through it.
function inline_region!(c::Copier, b::Builder, r::Region, tails::Dict{Region, Tuple{Op, Any}})
    src, dst = c.src, c.dst
    t, T = tails[r]
    copy_ops!(c, b, r, t)
    if src.op_kind[t.id] == K_RETURN
        o = words(src, t)[1]
        isvalue(o) && return c.map.values[value(o)]
        x = unpack(src, o)
        # The return evaluates this operand, so read it where the return was.
        return evaluated(src, x) ? read_operand!(c.layer, b, src, o) : x
    end
    # Give the `if` a result and let each returning arm yield it.
    new = emit!(b, K_IF, Any[translate(c, words(src, t)[1])], Any[T]; regions = 2,
                attributes = src.op_attrs[t.id], loc = copied_loc(c.layer, src.op_loc[t.id]),
                flags = src.op_flags[t.id])
    record!(c, t, new)
    for (arm, newarm) in zip(regions(src, t), regions(dst, new))
        bb = Builder(dst, at_end(newarm))
        if haskey(tails, arm)
            x = inline_region!(c, bb, arm, tails)
            emit!(bb, K_YIELD, Any[x]; loc = copied_loc(c.layer, src.op_loc[tails[arm][1].id]))
        else
            # This arm never completes. A `yield` at its end cannot supply the result.
            last = terminator(src, arm)
            copy_ops!(c, bb, arm, last)
            emit!(bb, K_UNREACHABLE; loc = copied_loc(c.layer, src.op_loc[last.id]))
        end
    end
    return result(dst, new)
end


## The Julia layer

# A destination without Julia facts has no rules of its own to keep.
struct NoRules end

@static if VERSION >= v"1.12-"
    mutable struct JuliaCopy
        dst::IR
        src::IR
        site::Loc
        edge::Int32                     # the edge that holds `locs`, or 0
        locs::Vector{Int32}             # source locations of the copies, three words each
        edges::Dict{Int32, Int32}       # edges of a source that has no lines of its own
    end
else
    struct JuliaCopy
        dst::IR
        src::IR
        site::Loc
        offset::Int32                   # where the line table of the source starts
    end
end

const K_JL_STATIC_PARAMETER = Kind(:julia, :static_parameter)

function copy_problem(info::JuliaInfo, src::IR, op::Op)
    static(x) = x isa Expr && (x.head === :static_parameter || any(static, x.args))
    reads = src.op_kind[op.id] == K_JL_STATIC_PARAMETER ||
            any(o -> isliteral(o) && static(literal(src, o)), all_words(src, op))
    return reads ? "it reads a static parameter of the source method, which has no " *
                   "meaning in another function" : nothing
end

# With both ranges known, bindings must resolve as inference saw them in each IR. Without
# one of them, queries on the destination use the current world.
function common_worlds(a, b)
    (a === nothing || b === nothing) && return nothing
    lo, hi = max(a.min_world, b.min_world), min(a.max_world, b.max_world)
    lo <= hi || throw(ArgumentError(
        "the source is valid in worlds $(a.min_world):$(a.max_world) and the destination in " *
        "$(b.min_world):$(b.max_world), which do not overlap"))
    return CC.WorldRange(lo, hi)
end

function layer_copy(@nospecialize(dst_ext), sinfo::JuliaInfo, dst::IR, src::IR, pos::Position)
    if dst_ext isa JuliaInfo
        dinfo = dst_ext
        dinfo.valid_worlds = common_worlds(sinfo.valid_worlds, dinfo.valid_worlds)
    else
        dinfo = JuliaInfo(Any[dst.val_type[v.id] for v in dst.reg_args[ROOT.id]], Any[], Expr[],
                          empty_debuginfo(), sinfo.valid_worlds)
        dinfo.rules = dst_ext === nothing ? NoRules() : dst_ext
        adopt_layer!(dst, dinfo)
    end
    return JuliaCopy(dst, src, dinfo, sinfo, anchor_loc(dst, pos))
end

@static if VERSION >= v"1.12-"
    function empty_debuginfo()
        di = CC.DebugInfoStream(Int32[])
        di.edges = Core.DebugInfo[]
        return di
    end

    function JuliaCopy(dst::IR, src::IR, dinfo::JuliaInfo, sinfo::JuliaInfo, site::Loc)
        # The stream of an imported IR belongs to the `IRCode` it came from.
        old = dinfo.debuginfo
        if old !== nothing
            di = copy(old)
            di.edges = copy(old.edges)
            dinfo.debuginfo = di
        end
        return JuliaCopy(dst, src, site, Int32(0), Int32[], Dict{Int32, Int32}())
    end

    # Follow Julia's inliner: the copy keeps the line of the call site and names the
    # statement of an edge that describes the source. A source that was not imported has
    # no lines of its own, so its locations only pass on edges it received.
    function copied_loc(c::JuliaCopy, loc::Loc)
        ddi = julia_info(c.dst).debuginfo
        sdi = julia_info(c.src).debuginfo
        (loc == NO_LOC || ddi === nothing || sdi === nothing) && return c.site
        if sdi.def === nothing
            loc[2] == 0 && return c.site
            e = get!(c.edges, loc[2]) do
                push!(ddi.edges, sdi.edges[loc[2]])
                Int32(length(ddi.edges))
            end
            return (c.site[1], e, loc[3])
        end
        if c.edge == 0
            push!(ddi.edges, source_edge(sdi, Int32[]))
            c.edge = Int32(length(ddi.edges))
        end
        append!(c.locs, loc)
        return (c.site[1], c.edge, Int32(length(c.locs) ÷ 3))
    end

    function source_edge(sdi::CC.DebugInfoStream, locs::Vector{Int32})
        s = CC.DebugInfoStream(locs)
        s.def = sdi.def
        s.linetable = sdi.linetable
        s.edges = sdi.edges
        s.firstline = sdi.firstline
        return Core.DebugInfo(s, length(locs) ÷ 3)
    end

    function finish_locs!(c::JuliaCopy)
        c.edge == 0 && return
        julia_info(c.dst).debuginfo.edges[c.edge] = source_edge(julia_info(c.src).debuginfo, c.locs)
        return
    end
else
    empty_debuginfo() = Core.LineInfoNode[]

    # Append the line table of the source. Its outermost frames are inlined at the site.
    function JuliaCopy(dst::IR, src::IR, dinfo::JuliaInfo, sinfo::JuliaInfo, site::Loc)
        old, lt = dinfo.debuginfo, sinfo.debuginfo
        (old === nothing || lt === nothing) && return JuliaCopy(dst, src, site, Int32(0))
        offset = Int32(length(old))
        new = copy(old)
        for n in lt
            at = n.inlined_at == 0 ? site[1] : n.inlined_at + offset
            push!(new, Core.LineInfoNode(n.module, n.method, n.file, n.line, at))
        end
        dinfo.debuginfo = new
        return JuliaCopy(dst, src, site, offset)
    end

    function copied_loc(c::JuliaCopy, loc::Loc)
        (loc[1] == 0 || julia_info(c.dst).debuginfo === nothing ||
         julia_info(c.src).debuginfo === nothing) && return c.site
        return (loc[1] + c.offset, Int32(0), Int32(0))
    end

    finish_locs!(c::JuliaCopy) = nothing
end

function copy_facts!(c::JuliaCopy, ops::Vector{Pair{Op, Op}}, values::Vector{Pair{Value, Value}})
    dinfo, sinfo = julia_info(c.dst), julia_info(c.src)
    for (op, new) in ops
        haskey(sinfo.info, op) && (dinfo.info[new] = sinfo.info[op])
        haskey(sinfo.stmt_type, op) && (dinfo.stmt_type[new] = sinfo.stmt_type[op])
        haskey(sinfo.goto, op) && (dinfo.goto[new] = sinfo.goto[op])
    end
    for (v, new) in values
        l = sinfo.lattice[v]
        l === nothing || (dinfo.lattice[new] = l)
        haskey(sinfo.arg_flags, v) && (dinfo.arg_flags[new] = sinfo.arg_flags[v])
        haskey(sinfo.arg_loc, v) && (dinfo.arg_loc[new] = copied_loc(c, sinfo.arg_loc[v]))
    end
    finish_locs!(c)
    return
end

reads_operands(::JuliaInfo) = true

# Read a binding or an expression once with `julia.value` and return the result.
function read_operand!(c::JuliaCopy, b::Builder, src::IR, o::Operand)
    l = operand_lattice(julia_info(src), src, o)
    v = value!(b, K_JL_VALUE, unpack(src, o); type = CC.widenconst(l), loc = c.site)
    l isa Type || (julia_info(c.dst).lattice[v] = l)
    return v
end
