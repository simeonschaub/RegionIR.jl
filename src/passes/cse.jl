# Compare keys by `===`. Using `isequal` would conflate attributes such as 1 and 1.0.
struct Same
    x::Any
end
Base.:(==)(a::Same, b::Same) = a.x === b.x
Base.hash(a::Same, h::UInt) = hash(objectid(a.x), h)

"""
    cse!(ir) -> Int

Reuse the results of earlier, equivalent operations. Return the number of operations
removed. The kind, operands, attributes and result types must all match by `===`.

An operation is visible to later operations in its region and their nested regions.
For example, a result computed in one arm of an `if` is unavailable in the other arm
and after the `if`. The pass never removes a terminator or an operation named by a
token.

[`effects`](@ref) must mark each candidate as removable, repeatable and free of memory
accesses. This applies to custom dialects and to imported Julia IR.

An operation that owns regions can also reuse an earlier one. The two must match under
[`isequivalent`](@ref), which compares their regions by structure. The owner must be
[`removable`](@ref), so every transfer inside stays in it or completes it. The owner and
every operation inside must be repeatable and free of memory accesses, terminators
included, and no operation outside may name one of them by token. The pass merges the
contents of an owner first, so two owners match once their regions do. A `core.try` and
the general loops `core.loop` and `scf.while` never qualify.

Julia operations qualify only when their operands are SSA values or data. A callee
often appears as a global binding such as `Base.add_int`. The Julia layer treats a
binding as data only if it can prove the binding is constant and reads have no
observable effects throughout the IR's world range. Otherwise [`effects`](@ref)
reports a memory read.
"""
function cse!(ir::IR)
    return batch!(ir) do
        cse_region!(ir, ROOT, Available())
    end
end

# The computations visible at the current operation. Nested regions inherit the entries
# of their owner's region, so record what each region adds and remove it on the way out.
struct Available
    leaves::Dict{Same, Op}
    added::Vector{Same}
    owners::Dict{UInt, Vector{Op}}      # by `owner_hash`
    added_owners::Vector{UInt}
end
Available() = Available(Dict{Same, Op}(), Same[], Dict{UInt, Vector{Op}}(), UInt[])

function cse_region!(ir::IR, r::Region, seen::Available)
    mark, owner_mark = length(seen.added), length(seen.added_owners)
    n = 0
    for op in ops(ir, r)
        if ir.op_regions[op.id] != 0
            for sub in regions(ir, op)
                n += cse_region!(ir, sub, seen)
            end
            n += cse_owner!(ir, op, r, seen)
            continue
        end
        key = cse_key(ir, op)
        key === nothing && continue
        same = get(seen.leaves, key, nothing)
        if same === nothing
            seen.leaves[key] = op
            r == ROOT || push!(seen.added, key)
        elseif !has_token_uses(ir, op)
            replace!(ir, op => results(ir, same))
            n += 1
        end
    end
    while length(seen.added) > mark
        delete!(seen.leaves, pop!(seen.added))
    end
    while length(seen.added_owners) > owner_mark
        pop!(seen.owners[pop!(seen.added_owners)])
    end
    return n
end

# Return a key only for operations eligible for elimination.
function cse_key(ir::IR, op::Op)
    k = ir.op_kind[op.id]
    isterminator(k) && return nothing
    s = effects(ir, op)
    s.removable && s.repeatable && s.memory === :none || return nothing
    return Same((k, Tuple(words(ir, op)), ir.op_attrs[op.id], Tuple(type(ir, v) for v in results(ir, op))))
end

# Replace the owner `op` by an equivalent visible one, or record it. Return the number of
# operations removed.
function cse_owner!(ir::IR, op::Op, r::Region, seen::Available)
    mergeable(ir, op) || return 0
    h = owner_hash(ir, op)
    candidates = get!(Vector{Op}, seen.owners, h)
    for same in candidates
        equivalent(ir, same, ir, op, false) || continue
        replace!(ir, op => results(ir, same))
        return 1
    end
    push!(candidates, op)
    r == ROOT || push!(seen.added_owners, h)
    return 0
end

# Equivalent owners of one IR have the same structure and the same operands. The outside
# values that their regions use only enter the hash by position and type, so the candidates
# found through it still need `equivalent`.
owner_hash(ir::IR, op::Op) = structure_hash(ir, op, hash(Tuple(words(ir, op))))

# Evaluating an owner again must change nothing and give the same results. Token
# references from outside would dangle once the owner is gone.
function mergeable(ir::IR, op::Op)
    removable(ir, op) || return false
    inside(x::Op) = x == op || any(r -> encloses(ir, r, ir.op_parent[x.id]), regions(ir, op))
    function pure(x::Op)
        s = effects(ir, x)
        return s.repeatable && s.memory === :none &&
               all(u -> inside(u.op), token_uses(ir, x))
    end
    pure(op) || return false
    ok = true
    for r in regions(ir, op)
        walk(x -> ok = ok && pure(x), ir, r)
        ok || return false
    end
    return true
end
