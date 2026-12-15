# Copy operations from one IR into another. `copy_region!` copies the contents of a
# region. `inline!` (passes/inline.jl), the public entry point, uses it to place the body
# of a whole function at a call site.
#
# The core copies structure: kinds, operands, attributes, flags, types, regions and edges.
# Source locations and facts belong to the layer of each IR, so an object chosen from the
# two layers by `layer_copy` translates them. The Julia layer gives the destination the
# inferred facts and the debug information of the source.

"""
    CopyMap()

What the values, operations and regions of a source IR stand for in a destination IR.
[`copy_region!`](@ref) reads and extends its three dictionaries.

- `values::Dict{Value, Any}` maps a source value to a destination `Value` or `Literal`.
- `ops::Dict{Op, Op}` maps a source operation to its copy.
- `regions::Dict{Region, Region}` maps a source region to its copy.
"""
struct CopyMap
    values::Dict{Value, Any}
    ops::Dict{Op, Op}
    regions::Dict{Region, Region}
end
CopyMap() = CopyMap(Dict{Value, Any}(), Dict{Op, Op}(), Dict{Region, Region}())

# Without layer data to carry, a copy takes the location of the place it goes to.
struct PlainCopy
    site::Loc
end

"""
    layer_copy(dst_ext, src_ext, dst, src, pos) -> LayerCopy

Prepare `dst` to receive operations of `src` at `pos` and return the object that
translates source locations (`copied_loc`), reads an evaluated operand into a value
(`read_operand!`, if `reads_operands`) and copies facts once the operations exist
(`copy_facts!`). Throw before changing `dst` if its layer cannot hold what `src` needs.

A source without Julia facts carries nothing. Its copies take the location of `pos`.
"""
layer_copy(@nospecialize(dst_ext), @nospecialize(src_ext), dst::IR, src::IR, pos::Position) =
    PlainCopy(anchor_loc(dst, pos))

copied_loc(c::PlainCopy, loc::Loc) = c.site
copy_facts!(c::PlainCopy, ops::Vector{Pair{Op, Op}}, values::Vector{Pair{Value, Value}}) = nothing

# Whether the layer has an operation that reads an evaluated operand into a value
# (`read_operand!`).
reads_operands(@nospecialize(src_ext)) = false

"""
    copy_problem(src_ext, src, op) -> Union{Nothing, String}

Return why the layer of `src` cannot let `op` leave its IR, or `nothing`.
"""
copy_problem(@nospecialize(src_ext), src::IR, op::Op) = nothing

struct Copier{L}
    dst::IR
    src::IR
    map::CopyMap
    layer::L
    ops::Vector{Pair{Op, Op}}               # what this copy created
    values::Vector{Pair{Value, Value}}
    pending::Vector{Tuple{Op, Int, Operand}}        # operands that name a later definition
end

"""
    copy_region!(dst, pos, src, r, map = CopyMap(); stop = nothing) -> map

Copy the operations of region `r` of `src` to `pos` in `dst`, in order and with their
nested regions. With `stop`, an operation directly in `r`, copy only the operations
before it. For example, pass the terminator of `r` to leave the transfer out.

`map` connects the copy to its surroundings. `map.values` must give a `Value` or
[`Literal`](@ref) of `dst` for every argument of `r` and every other outside value that
the copied operations use. `map.ops` and `map.regions` must do the same for operations and
regions outside the copy that a token or an edge names. An edge to
[`function_exit`](@ref) stays one. On return, `map` also holds every copied value,
operation and region.

Each copy has the kind, attributes, flags, result types and region argument types of its
original. The Julia layer carries source locations and inferred facts over (see
[`inline!`](@ref)). Other layers carry nothing, and the copies take the location of `pos`.

All checks run before the first change: a missing entry of `map`, an operation the layer
cannot copy, or a position that cannot take the operations throws an `ArgumentError` and
leaves `dst` unchanged. `src` is never modified and must be another IR than `dst`.
Like a [`Builder`](@ref), the copy does not verify `dst`.
"""
function copy_region!(dst::IR, pos::Position, src::IR, r::Region, map::CopyMap = CopyMap();
                      stop::Union{Op, Nothing} = nothing)
    dst === src && throw(ArgumentError("the source and the destination are the same IR"))
    isalive(src, r) || throw(ArgumentError("$r of the source does not exist or was erased"))
    stop === nothing || isalive(src, stop) && src.op_parent[stop.id] == r ||
        throw(ArgumentError("`stop` must be an operation directly in $r, not $stop"))
    top = Op[]
    for op in ops(src, r)
        op == stop && break
        push!(top, op)
    end
    isempty(top) ? resolve(dst, pos) : check_placement(dst, src.op_kind[last(top).id], pos)
    check_references(dst, src, top, map)
    c = Copier(dst, src, map, pos)
    copy_ops!(c, Builder(dst, pos), r, stop)
    finish!(c)
    return map
end

Copier(dst::IR, src::IR, map::CopyMap, pos::Position) =
    Copier(dst, src, map, layer_copy(dst.ext, src.ext, dst, src, pos), Pair{Op, Op}[],
           Pair{Value, Value}[], Tuple{Op, Int, Operand}[])

# A block of a `cfg` can use a value that a later block defines, and a token can name a
# later operation. Fill those in once every copy exists, then hand over the facts.
function finish!(c::Copier)
    for (new, i, o) in c.pending
        write_word!(c.dst, Use(new, i), encode!(c.dst, translate(c, o)))
    end
    empty!(c.pending)
    copy_facts!(c.layer, c.ops, c.values)
    return
end

# Find everything the operations `top` and those nested in them name without defining it,
# before anything changes.
function check_references(dst::IR, src::IR, top::Vector{Op}, map::CopyMap)
    values, inside, regs = Set{Value}(), Set{Op}(), Set{Region}()
    function define(op::Op)
        push!(inside, op)
        union!(values, results(src, op))
        for sub in regions(src, op)
            push!(regs, sub)
            union!(values, src.reg_args[sub.id])
        end
    end
    each(f) = for op in top
        f(op)
        foreach(sub -> walk(f, src, sub), regions(src, op))
    end
    each(define)
    function bound(v::Value)
        x = get(map.values, v, nothing)
        x === nothing && throw(ArgumentError(
            "the copy uses $v of the source, which it does not define: give it a value in `map.values`"))
        x isa Literal || x isa Value && isalive(dst, x) ||
            throw(ArgumentError("`map.values` gives $(repr(x)) for $v of the source, " *
                                "which is not a live `Value` or a `Literal` of the destination"))
    end
    each() do op
        problem = copy_problem(src.ext, src, op)
        problem === nothing ||
            throw(ArgumentError("cannot copy $(src.op_kind[op.id]) $op: $problem"))
        for o in all_words(src, op)
            if isvalue(o)
                value(o) in values || bound(value(o))
            elseif istoken(o)
                t = token(o)
                t in inside || isalive(dst, get(map.ops, t, NO_OP)) || throw(ArgumentError(
                    "$op names $t of the source by token, which the copy does not include: " *
                    "give it an operation in `map.ops`"))
            end
        end
        for k in 1:src.op_nedges[op.id]
            t = src.edge_target[src.op_edges[op.id] + k]
            if isentry(t)
                Region(t.id) in regs || isalive(dst, get(map.regions, Region(t.id), NO_REGION)) ||
                    throw(ArgumentError("$op enters ^$(t.id) of the source, which the copy " *
                                        "does not include: give it a region in `map.regions`"))
            elseif iscompletion(t)
                Op(t.id) in inside || isalive(dst, get(map.ops, Op(t.id), NO_OP)) ||
                    throw(ArgumentError("$op completes $(Op(t.id)) of the source, which the " *
                                        "copy does not include: give it an operation in `map.ops`"))
            end
        end
    end
end

# Copy in preorder. An explicit stack of pending regions lets the source nest deeper than
# Julia's call stack.
function copy_ops!(c::Copier, b0::Builder, r::Region, stop::Union{Op, Nothing})
    src, dst = c.src, c.dst
    stack = Tuple{Int32, Builder}[(src.reg_first[r.id], b0)]
    while !isempty(stack)
        cur, b = pop!(stack)
        cur == 0 && continue
        b === b0 && stop !== nothing && cur == stop.id && continue
        push!(stack, (src.op_next[cur], b))
        op = Op(cur)
        new = copy_op!(c, b, op)
        subs, newsubs = regions(src, op), regions(dst, new)
        for i in length(subs):-1:1
            push!(stack, (src.reg_first[subs[i].id], Builder(dst, at_end(newsubs[i]))))
        end
    end
    return
end

missing_definition(c::Copier, o::Operand) =
    isvalue(o) ? !haskey(c.map.values, value(o)) : istoken(o) && !haskey(c.map.ops, token(o))

# The destination operand for word `o` of the source. A definition the copy has not
# reached yet gets a placeholder.
function translate(c::Copier, o::Operand)
    src = c.src
    isvalue(o) && return get(c.map.values, value(o), Absent())
    isliteral(o) && return Literal(literal(src, o))
    isbinding(o) && return globalref(src, o)
    istoken(o) && return Token(get(c.map.ops, token(o), NO_OP))
    return Absent()
end

function translate(c::Copier, t::Target)
    isentry(t) && return entry(c.map.regions[Region(t.id)])
    iscompletion(t) && return completion(c.map.ops[Op(t.id)])
    return t
end

function copy_op!(c::Copier, b::Builder, op::Op)
    src, dst = c.src, c.dst
    id = op.id
    ws = all_words(src, op)
    nown = Int(src.op_nown[id])
    operands = Any[translate(c, ws[i]) for i in 1:nown]
    edges = EdgeSpec[]
    for k in 1:src.op_nedges[id]
        row = src.op_edges[id] + k
        off = src.edge_off[row]
        args = Any[translate(c, ws[i]) for i in off+1:off+src.edge_len[row]]
        push!(edges, (translate(c, src.edge_target[row]), args))
    end
    types = Any[src.val_type[v.id] for v in results(src, op)]
    subs = regions(src, op)
    region_args = Vector{Any}[Any[src.val_type[v.id] for v in src.reg_args[sub.id]] for sub in subs]
    new = emit!(b, src.op_kind[id], operands, types; edges, attributes = src.op_attrs[id],
                regions = length(subs), region_args, loc = copied_loc(c.layer, src.op_loc[id]),
                flags = src.op_flags[id])
    record!(c, op, new)
    foreach((v, w) -> record!(c, v, w), results(src, op), results(dst, new))
    return new
end

record!(c::Copier, v::Value, w::Value) = (c.map.values[v] = w; push!(c.values, v => w); nothing)

# Remember the copy `new` of `op`, its regions and their arguments. Note the operands
# that wait for a later definition.
function record!(c::Copier, op::Op, new::Op)
    src, dst = c.src, c.dst
    for (i, o) in enumerate(all_words(src, op))
        missing_definition(c, o) && push!(c.pending, (new, i, o))
    end
    c.map.ops[op] = new
    push!(c.ops, op => new)
    for (sub, newsub) in zip(regions(src, op), regions(dst, new))
        c.map.regions[sub] = newsub
        foreach((v, w) -> record!(c, v, w), src.reg_args[sub.id], dst.reg_args[newsub.id])
    end
    return
end

# Give `ir` the layer that holds the facts of what was copied into it.
function adopt_layer!(ir::IR, @nospecialize(ext))
    ir.ext = ext
    return ir
end
