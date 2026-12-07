# Preserve Base's special handling: share reflection objects, tasks and regexes; copy strings and
# big numbers; reset locks; reject modules.
const BaseCopied = Union{
    String, Symbol, Module, Task, Regex, GlobalRef, Method, Core.MethodInstance,
    BigInt, BigFloat, Base.AbstractLock,
}

specialized_deepcopy_internal(x::BaseCopied, copies) = Base.deepcopy_internal(x, copies)::typeof(x)

# Where Core defines them, as in Julia 1.15, Base shares cancellation token sources and gives a wait
# entry, which has storage beyond its fields, a new entry from the runtime. A field copy of a wait entry
# would lack that storage.
@static if isdefined(Core, :CancellationTokenSource)
    specialized_deepcopy_internal(x::Core.CancellationTokenSource, copies) = Base.deepcopy_internal(x, copies)::typeof(x)
end
@static if isdefined(Core, :WaitEntryN)
    specialized_deepcopy_internal(x::Core.WaitEntryN, copies) = Base.deepcopy_internal(x, copies)::typeof(x)
end

# Reset the wait queue and copy the lock. get! preserves a condition copy registered by a cycle
# through the lock, keeping repeated conditions on one copied queue.
function specialized_deepcopy_internal(x::Base.GenericCondition, copies)
    cached = get(copies, x, _NOT_FOUND)
    cached !== _NOT_FOUND && return cached::typeof(x)
    y = typeof(x)(_copy_value(getfield(x, :lock), copies))
    return get!(copies, x, y)::typeof(x)
end

specialized_deepcopy_internal(x::Type, copies) = x

# SimpleVector stores its elements outside its fields. `get!` keeps a copy registered by a cycle
# through a mutable element, matching `Base.GenericCondition`, without hashing `x` per element.
function specialized_deepcopy_internal(x::Core.SimpleVector, copies)
    x === Core.svec() && return x
    cached = get(copies, x, _NOT_FOUND)
    cached !== _NOT_FOUND && return cached::Core.SimpleVector
    elems = Vector{Any}(undef, length(x))
    for i in eachindex(elems)
        xi = x[i]
        elems[i] = _copy_value(xi, copies)::typeof(xi)
    end
    y = Core.svec(elems...)
    return get!(copies, x, y)::Core.SimpleVector
end

# Field reconstruction would bypass the garbage collector's WeakRef registration.
specialized_deepcopy_internal(::WeakRef, copies) = throw(PointerCopyError(WeakRef, nothing))

# The copy of a plain, String or Symbol key is equal to the key and hashes the same: a plain value
# bypasses custom methods, and a method for String or Symbol would be type piracy. So a Dict with
# such keys keeps its slots, and the copy replaces its keys and values in place. Base.deepcopy
# reinserts the entries unless the keys and values are bits types. Other keys can hash differently
# in the copy: a key can hash by identity or by its fields, a method can change a tuple that holds
# a type of its own, and a method can give a raw pointer another address. Those tables, and
# IdDicts, are rebuilt by reinserting the copied keys.
function _stable_hash(@nospecialize(K))
    (_is_plain(K) || K === String || K === Symbol) && return true
    return K isa Union && all(_stable_hash, Base.uniontypes(K))
end
@generated _stable(::Type{K}) where {K} = _stable_hash(K)

# Plain values, Symbols, and Unions of them copy as themselves with unchanged identity and hash.
function _identity_copied(@nospecialize(K))
    (_is_plain(K) || K === Symbol) && return true
    return K isa Union && all(_identity_copied, Base.uniontypes(K))
end
@generated _unchanged_key(::Type{K}) where {K} = _identity_copied(K)

function specialized_deepcopy_internal(x::D, copies) where {D <: Union{Dict, IdDict}}
    cached = get(copies, x, _NOT_FOUND)
    cached !== _NOT_FOUND && return cached::D
    if _plain_or_plain_union(keytype(D)) && _plain_or_plain_union(valtype(D))
        y = copy(x)
        copies[x] = y
        return y
    end
    if D <: Dict && _stable(keytype(D))
        y = copy(x)
        copies[x] = y
        return _copy_slots!(y, copies)
    end
    y = empty(x)
    copies[x] = y
    isempty(x) && return y
    sizehint!(y, length(x))
    if D <: Dict && !_settled(keytype(D))
        entries = Vector{Pair{keytype(D), valtype(D)}}(undef, length(x))
        _copy_entries!(y, x, copies, entries)
        _check_later!(copies, y, entries)
    else
        _copy_entries!(y, x, copies, nothing)
    end
    return y
end

# A key that refers back to its table, directly or through other objects, enters the copied table
# before the copy has set all fields of the key and of the objects between them. Until then, its hash
# and its equality can read placeholders, so the key can land in a wrong slot, and two keys can compare
# equal for a moment, so that one entry replaces the other. So a Dict whose keys can change (see
# _settled_key) keeps its copied entries, and the top-level call refills the table from them after the
# copy has set every field, unless the table holds exactly those entries. A C function pointer for
# each table type keeps the list of tables free of runtime dispatch.
# The list is in `copies` under a mutable key: an IdDict hashes it by its address, which costs less
# in each top-level call than the hash of a singleton instance.
mutable struct _RebuiltTables end
const _REBUILT_TABLES = _RebuiltTables()

# A plain, String or Symbol key, or an immutable key whose fields have such types, is complete when
# the copied table receives it, and no mutable object is reachable from it. So its hash and its
# equality cannot change after the insertion, and its table needs no check. Any other type without
# fields, such as a raw pointer, can lead to objects outside its fields. A type that refers to itself
# through a Union field adds no other type.
function _settled_key(@nospecialize(K), seen = Any[])
    (_is_plain(K) || K === String || K === Symbol) && return true
    any(T -> T === K, seen) && return true
    push!(seen, K)
    K isa Union && return all(T -> _settled_key(T, seen), Base.uniontypes(K))
    return isconcretetype(K) && !ismutabletype(K) && fieldcount(K) > 0 && all(T -> _settled_key(T, seen), fieldtypes(K))
end
@generated _settled(::Type{K}) where {K} = _settled_key(K)

# An IdDict finds a key by its identity, which does not change during the copy.
_check_later!(copies, ::IdDict, entries) = nothing
function _check_later!(copies, table::D, entries) where {D <: Dict}
    tables = get!(Vector{Tuple{Ptr{Cvoid}, Any, Any}}, copies, _REBUILT_TABLES)::Vector{Tuple{Ptr{Cvoid}, Any, Any}}
    push!(tables, (_check_table_function_pointer(D), table, entries))
    return nothing
end

# Refill the table from its copied entries unless it holds exactly them: as many entries, each key
# found with its own value. Return whether it refilled the table.
function _check_table!(table::Dict, entries)
    if length(table) == length(entries)
        ok = true
        for (k, v) in entries
            if get(table, k, _NOT_FOUND) !== v
                ok = false
                break
            end
        end
        ok && return false
    end
    empty!(table)
    sizehint!(table, length(entries))
    for (k, v) in entries
        table[k] = v
    end
    return true
end

# Defined after _check_table!: the generated @cfunction needs its binding, also when the package loads
# without compiled modules.
@generated function _check_table_function_pointer(::Type{D}) where {D}
    return :(@cfunction(_check_table!, Bool, (Ref{$D}, Ref{Vector{Pair{$(keytype(D)), $(valtype(D))}}})))
end

# A refilled table can change the keys of another table whose hash or equality reads it, so the passes
# repeat until none refills a table. The passes are limited to one more than the number of tables,
# which settles tables whose keys depend on other tables without a cycle. If the last pass still
# refills a table, the check raises an error instead of losing an entry: two copied keys of one table
# are equal, or the keys of tables depend on each other in a cycle that needs more passes.
function _check_tables!(copies)
    tables = get(copies, _REBUILT_TABLES, nothing)
    tables === nothing && return nothing
    list = tables::Vector{Tuple{Ptr{Cvoid}, Any, Any}}
    passes = length(list) + 1
    for _ in 1:passes
        refilled = false
        for (function_pointer, table, entries) in list
            refilled |= ccall(function_pointer, Bool, (Any, Any), table, entries)
        end
        if !refilled
            # A later call with the same `copies` checks only its own tables: a refill of a table from
            # this call would undo the changes that the caller made to it in between.
            delete!(copies, _REBUILT_TABLES)
            return nothing
        end
    end
    throw(ArgumentError("the check of copied Dicts refilled a Dict in all $passes passes that it allows: two " *
        "copied keys of one Dict are equal, or refilling a copied Dict changes the keys of another"))
end

# Replace the keys and values of the filled slots in place; Base.isslotfilled reads the slot byte.
@generated function _copy_slots!(y, copies)
    K, V = keytype(y), valtype(y)
    body = Expr[]
    _identity_copied(K) || push!(body, :(k = keys[i]; $(_copy_with_expr(rhs -> :(keys[i] = $rhs), :k, K))))
    _is_plain_or_plain_union(V) || push!(body, :(v = vals[i]; $(_copy_with_expr(rhs -> :(vals[i] = $rhs), :v, V))))
    isempty(body) && return :y
    return quote
        keys, vals = y.keys, y.vals
        for i in eachindex(vals)
            Base.isslotfilled(y, i) || continue
            $(body...)
        end
        return y
    end
end

# Generate these loops so _copy_expr can split declared key, value and element types, as for fields.
# A pre-allocated vector `entries` keeps each copied pair.
@generated function _copy_entries!(y, x, copies, entries)
    copy_key = _copy_expr(:k, keytype(x))
    copy_value = _copy_expr(:v, valtype(x))
    if entries === Nothing
        return quote
            for (k, v) in x
                key, value = $copy_key, $copy_value
                y[key] = value
            end
            return y
        end
    end
    return quote
        idx = 0
        for (k, v) in x
            key, value = $copy_key, $copy_value
            y[key] = value
            idx += 1
            entries[idx] = key => value
        end
        return y
    end
end

# From Julia 1.11, an IdSet indexes its members by identity in fields of its own, and Base copies
# that index unchanged, so the copied set does not find its copied members. Reinserting them
# rebuilds the index; plain/Symbol members keep the same objectids and can copy directly. Before
# 1.11, an IdSet wraps an IdDict, which the generic field copy rebuilds while keeping aliases to it,
# as Base does.
@static if !hasfield(Base.IdSet{Any}, :dict)
    function specialized_deepcopy_internal(x::S, copies) where {S <: Base.IdSet}
        cached = get(copies, x, _NOT_FOUND)
        cached !== _NOT_FOUND && return cached::S
        if _unchanged_key(eltype(S))
            y = copy(x)
            copies[x] = y
            return y
        end
        y = S()
        copies[x] = y
        isempty(x) && return y
        sizehint!(y, length(x))
        return _copy_members!(y, x, copies)
    end

    @generated function _copy_members!(y, x, copies)
        step = _copy_with_expr(rhs -> :(push!(y, $rhs)), :k, eltype(x))
        return quote
            for k in x
                $step
            end
            return y
        end
    end
end

@generated function _copy_elements!(y, x, copies)
    step = _copy_with_expr(rhs -> :(y[i] = $rhs), :xi, eltype(x))
    return quote
        for i in eachindex(y, x)
            if isassigned(x, i)
                xi = x[i]
                $step
            end
        end
        return y
    end
end

@static if isdefined(Base, :Memory)
    # Spare or popped slots of a Memory with an inline pointer-containing element type are readable
    # as raw pointers even when no Array covers them. When an Array covers only part of its Memory,
    # record which slots have been copied so unreached spare capacity is skipped while shared
    # slices, direct Memory references, and custom Memory{T} methods still work.
    # A single contiguous copied interval `lo:hi` handles the common case (one spare-capacity Vector
    # or repeated overlapping aliases) in O(1) without allocating a BitVector; `copied` is allocated
    # lazily only when disjoint or left-extending slices arrive.
    mutable struct _SlotMask
        lo::Int
        hi::Int
        remaining::Int
        copied::Union{Nothing, BitVector}
    end
    mutable struct _CopiedSlots
        pending_mem::Any
        pending_first::Int
        pending_last::Int
        masks::IdDict{Any, _SlotMask}
    end
    _CopiedSlots() = _CopiedSlots(nothing, 1, 0, IdDict{Any, _SlotMask}())
    mutable struct _CopiedSlotsKey end
    const _COPIED_SLOTS = _CopiedSlotsKey()

    # After a top-level copy returns, the caller owns any returned partial Arrays and may mutate
    # their spare capacity (e.g. via `push!`). Remove still-incomplete Memories from `copies` so a
    # later call sharing `copies` never overwrites caller data in those slots, and drop the tracker.
    function _finish_copied_slots!(copies)
        slots_any = get(copies, _COPIED_SLOTS, nothing)
        slots_any === nothing && return nothing
        slots = slots_any::_CopiedSlots
        for mem in keys(slots.masks)
            delete!(copies, mem)
        end
        delete!(copies, _COPIED_SLOTS)
        return nothing
    end

    function _has_inline_raw_pointer(@nospecialize(T))
        inline = isbitstype(T) || Base.isbitsunion(T) ||
            (isconcretetype(T) && !ismutabletype(T) && Base.allocatedinline(T) && Base.datatype_pointerfree(T))
        return inline && _holds_raw_pointer(T)
    end
    @generated _inline_raw_pointer(::Type{T}) where {T} = _has_inline_raw_pointer(T)

    @generated function _copy_element_range_bits!(y, x, copies, first_idx::Int, last_idx::Int, state::_SlotMask, copied::BitVector)
        step = _copy_with_expr(rhs -> :(y[i] = $rhs), :xi, eltype(x))
        return quote
            i = first_idx
            while i <= last_idx
                j = findnext(!, copied, i)
                (j === nothing || j > last_idx) && break
                i = j::Int
                # Mark the slot before copying it so a cycle back to the Memory does not re-enter it.
                copied[i] = true
                state.remaining -= 1
                if isassigned(x, i)
                    xi = x[i]
                    $step
                end
                i += 1
            end
            if state.lo > state.hi
                state.lo, state.hi = first_idx, last_idx
            elseif first_idx <= state.hi + 1 && last_idx >= state.lo - 1
                state.lo = min(state.lo, first_idx)
                state.hi = max(state.hi, last_idx)
            elseif (last_idx - first_idx) > (state.hi - state.lo)
                state.lo, state.hi = first_idx, last_idx
            end
            return y
        end
    end

    @generated function _copy_element_range!(y, x, copies, first_idx::Int, last_idx::Int, state::_SlotMask)
        step = _copy_with_expr(rhs -> :(y[i] = $rhs), :xi, eltype(x))
        return quote
            first_idx > last_idx && return y
            state.lo <= first_idx && last_idx <= state.hi && return y
            copied = state.copied
            if copied !== nothing
                return _copy_element_range_bits!(y, x, copies, first_idx, last_idx, state, copied)
            end
            if state.lo > state.hi
                state.lo = first_idx
                state.hi = first_idx - 1
                i = first_idx
            elseif state.lo <= first_idx && first_idx <= state.hi + 1
                i = state.hi + 1
            else
                copied = falses(length(x))
                copied[state.lo:state.hi] .= true
                state.copied = copied
                return _copy_element_range_bits!(y, x, copies, first_idx, last_idx, state, copied)
            end
            while i <= last_idx
                copied = state.copied
                if copied !== nothing
                    return _copy_element_range_bits!(y, x, copies, i, last_idx, state, copied)
                end
                if state.lo <= i && i <= state.hi
                    i = state.hi + 1
                    continue
                end
                # Mark the slot before copying it so a cycle back to the Memory does not re-enter it.
                state.hi = i
                state.remaining -= 1
                if isassigned(x, i)
                    xi = x[i]
                    $step
                end
                i += 1
            end
            return y
        end
    end

    # Construct an Array shell with an empty singleton Memory (0 bytes for every N, including N = 0).
    @generated _new_array(ref::MemoryRef{T}, dims::NTuple{N, Int}) where {T, N} = Expr(:new, Array{T, N}, :ref, :dims)

    # Since Julia 1.11, Array stores its shape and a MemoryRef in `size` and `ref`. Register the
    # shell before copying `ref` so cycles through elements or a custom Memory{T} method see one
    # copied Array.
    function specialized_deepcopy_internal(x::Array{T, N}, copies) where {T, N}
        cached = get(copies, x, _NOT_FOUND)
        cached !== _NOT_FOUND && return cached::Array{T, N}
        y = _new_array(memoryref(Memory{T}(undef, 0)), ntuple(_ -> 0, Val(N)))
        copies[x] = y
        ref = getfield(x, :ref)
        if _inline_raw_pointer(T)
            mem = getfield(ref, :mem)
            off = Base.memoryrefoffset(ref)
            len = length(x)
            if off != 1 || len != length(mem)
                slots = get!(_CopiedSlots, copies, _COPIED_SLOTS)::_CopiedSlots
                prev_mem, prev_first, prev_last = slots.pending_mem, slots.pending_first, slots.pending_last
                slots.pending_mem = mem
                slots.pending_first = off
                slots.pending_last = off + len - 1
                copied_ref = _copy_value(ref, copies)
                slots.pending_mem, slots.pending_first, slots.pending_last = prev_mem, prev_first, prev_last
                prev_mem === nothing && isempty(slots.masks) && delete!(copies, _COPIED_SLOTS)
                setfield!(y, :ref, copied_ref)
                setfield!(y, :size, getfield(x, :size))
                return y
            else
                slots_any = get(copies, _COPIED_SLOTS, nothing)
                if slots_any !== nothing
                    slots = slots_any::_CopiedSlots
                    if slots.pending_mem === mem
                        prev_mem, prev_first, prev_last = slots.pending_mem, slots.pending_first, slots.pending_last
                        slots.pending_mem = nothing
                        copied_ref = _copy_value(ref, copies)
                        slots.pending_mem, slots.pending_first, slots.pending_last = prev_mem, prev_first, prev_last
                        setfield!(y, :ref, copied_ref)
                        setfield!(y, :size, getfield(x, :size))
                        return y
                    end
                end
            end
        end
        setfield!(y, :ref, _copy_value(ref, copies))
        setfield!(y, :size, getfield(x, :size))
        return y
    end

    function specialized_deepcopy_internal(x::MemoryRef{T}, copies) where {T}
        ref = memoryref(_copy_value(getfield(x, :mem), copies))
        i = Base.memoryrefoffset(x)
        # The initial reference also represents empty memory, where a bounds-checked move would fail.
        return i == 1 ? ref : Core.memoryrefnew(ref, i, true)
    end

    function specialized_deepcopy_internal(x::Memory{T}, copies) where {T}
        if _inline_raw_pointer(T)
            slots_any = get(copies, _COPIED_SLOTS, nothing)
            if slots_any !== nothing
                slots = slots_any::_CopiedSlots
                has_pending = slots.pending_mem === x
                first_idx = has_pending ? slots.pending_first : 1
                last_idx = has_pending ? slots.pending_last : length(x)
                has_pending && (slots.pending_mem = nothing)
                cached = get(copies, x, _NOT_FOUND)
                if cached !== _NOT_FOUND
                    y = cached::Memory{T}
                    state = get(slots.masks, x, nothing)
                    if state !== nothing
                        full = first_idx == 1 && last_idx == length(x)
                        # Remove from masks before a full scan so recursive references back to `x`
                        # return `y` immediately instead of re-entering the scan and overflowing the stack.
                        full && delete!(slots.masks, x)
                        _copy_element_range!(y, x, copies, first_idx, last_idx, state)
                        !full && state.remaining == 0 && delete!(slots.masks, x)
                        slots.pending_mem === nothing && isempty(slots.masks) && delete!(copies, _COPIED_SLOTS)
                    end
                    return y
                elseif has_pending
                    y = Memory{T}(undef, length(x))
                    copies[x] = y
                    state = _SlotMask(1, 0, length(x), nothing)
                    slots.masks[x] = state
                    _copy_element_range!(y, x, copies, first_idx, last_idx, state)
                    if state.remaining == 0
                        delete!(slots.masks, x)
                        slots.pending_mem === nothing && isempty(slots.masks) && delete!(copies, _COPIED_SLOTS)
                    end
                    return y
                end
            end
        end
        cached = get(copies, x, _NOT_FOUND)
        cached !== _NOT_FOUND && return cached::Memory{T}
        y = _plain_or_plain_union(T) ? copy(x) : Memory{T}(undef, length(x))
        copies[x] = y
        if !_plain_or_plain_union(T)
            # Every mutable element gets an entry; reserving them avoids repeated rehashing.
            isconcretetype(T) && ismutabletype(T) && sizehint!(copies, length(copies) + length(x))
            _copy_elements!(y, x, copies)
        end
        return y
    end
else
    _finish_copied_slots!(copies) = nothing
    # Julia 1.10: copy each array's buffer separately, matching Base.deepcopy for reshape aliases.
    function specialized_deepcopy_internal(x::Array{T, N}, copies) where {T, N}
        cached = get(copies, x, _NOT_FOUND)
        cached !== _NOT_FOUND && return cached::Array{T, N}
        y = _plain_or_plain_union(T) ? copy(x) : similar(x)
        copies[x] = y
        if !_plain_or_plain_union(T)
            # Every mutable element gets an entry; reserving them avoids repeated rehashing.
            isconcretetype(T) && ismutabletype(T) && sizehint!(copies, length(copies) + length(x))
            _copy_elements!(y, x, copies)
        end
        return y
    end
end
