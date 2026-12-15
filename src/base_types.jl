const BaseShared = Union{Symbol, Task, Regex, GlobalRef, Method, Core.MethodInstance}
const BaseCopied = Union{Module, BigInt, BigFloat}

specialized_deepcopy_internal(x::BaseShared, copies) = x
specialized_deepcopy_internal(x::BaseCopied, copies) = Base.deepcopy_internal(x, copies)::typeof(x)

function specialized_deepcopy_internal(x::String, copies)
    cached = get(copies, x, _NOT_FOUND)
    cached !== _NOT_FOUND && return cached::String
    y = GC.@preserve x unsafe_string(pointer(x), sizeof(x))
    copies[x] = y
    return y
end

function specialized_deepcopy_internal(x::Base.AbstractLock, copies)
    cached = get(copies, x, _NOT_FOUND)
    cached !== _NOT_FOUND && return cached::typeof(x)
    y = typeof(x)()
    copies[x] = y
    return y
end

# Wait entries have runtime-owned storage beyond their fields.
@static if isdefined(Core, :CancellationTokenSource)
    specialized_deepcopy_internal(x::Core.CancellationTokenSource, copies) = x
end
@static if isdefined(Core, :WaitEntryN)
    specialized_deepcopy_internal(x::Core.WaitEntryN, copies) = Base.deepcopy_internal(x, copies)::typeof(x)
end

# A cycle through the lock can register a copy before this constructor returns.
function specialized_deepcopy_internal(x::Base.GenericCondition, copies)
    cached = get(copies, x, _NOT_FOUND)
    cached !== _NOT_FOUND && return cached::typeof(x)
    lock = getfield(x, :lock)
    y = typeof(x)(_copy_value(lock, copies)::typeof(lock))
    return get!(copies, x, y)::typeof(x)
end

specialized_deepcopy_internal(x::Type, copies) = x

# SimpleVector has no element fields. A cycle through an element can register its copy first.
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

# Sample at least 1/16 of the storage before extrapolating. The smaller of the two
# batches discounts a dense prefix followed by unused capacity or shared values.
_sample_size(total::Int) = max(64, cld(total, 32))
const _MAX_ENTRIES = 8

struct _EntrySample
    start::Int   # length(copies) before the first element
    middle::Int  # length(copies) after the first batch
    count::Int   # elements copied
    total::Int   # elements of the container
end
_EntrySample(copies, total::Int) = _EntrySample(length(copies), 0, 0, total)

@inline function _count_element(s::_EntrySample, copies)
    batch = _sample_size(s.total)
    count = s.count + 1
    middle = s.middle
    if count == batch
        middle = length(copies)
    elseif count == 2 * batch && s.total > count
        _reserve_rest!(copies, s.start, middle, s.total, batch)
    end
    return _EntrySample(s.start, middle, count, s.total)
end

@noinline function _reserve_rest!(copies, start::Int, middle::Int, total::Int, batch::Int)
    added = min(middle - start, length(copies) - middle, _MAX_ENTRIES * batch)
    added > 0 || return nothing
    # Keep the capacity estimate representable on 32-bit Julia.
    need = widen(length(copies)) + cld(widemul(added, total - 2 * batch), batch)
    hint = need + (need >> 1)
    # sizehint! doubles the hint for its slot count.
    hint <= typemax(Int) >> 2 && sizehint!(copies, Int(hint))
    return nothing
end

# Read the value inside get! so a tuple with union fields does not force
# dynamic dispatch on the value type under --trim=safe.
@inline _insert_slot!(dest, src, i) = get!(() -> src.vals[i], dest, src.keys[i])

function _reindex(table::Dict)
    out = sizehint!(empty(table), length(table))
    for i in eachindex(table.slots)
        Base.isslotfilled(table, i) || continue
        _insert_slot!(out, table, i)
    end
    return out
end

function specialized_deepcopy_internal(x::D, copies) where {D <: Union{Dict, IdDict}}
    cached = get(copies, x, _NOT_FOUND)
    cached !== _NOT_FOUND && return cached::D
    isempty(x) && return (copies[x] = empty(x))
    K, V = keytype(D), valtype(D)
    if x isa Dict
        # Keep ordinary layouts, including one entry in 16 slots. Compact
        # sparser tables using the original keys before copying any fields.
        y = length(x) < length(x.slots) ÷ 16 ? _reindex(x) : copy(x)
        copies[x] = y
        _copy_slots!(y, copies) && _check_later!(copies, y)
        return y
    end
    _unchanged(K) && _unchanged(V) && return (copies[x] = copy(x))
    y = empty(x)
    copies[x] = y
    sizehint!(y, length(x))
    _copy_entries!(y, x, copies)
    length(y) == length(x) || throw(ArgumentError("distinct keys have equal copies in $D"))
    return y
end

# A cyclic key's hash can read fields that have yet to be initialized. Copy its
# table's occupied slots first and repair the index once the graph is complete.
mutable struct _RebuiltTables end
const _REBUILT_TABLES = _RebuiltTables()

# Bound retries by dependency depth, independent of the number of unrelated keys.
const MAX_TABLE_PASSES = 32
const _TableChecks = Vector{Tuple{Ptr{Cvoid}, Any}}
function _check_later!(copies, table::D) where {D <: Dict}
    tables = get!(_TableChecks, copies, _REBUILT_TABLES)::_TableChecks
    push!(tables, (_check_table_function_pointer(D), table))
    return nothing
end

# false = valid, true = replaced, nothing = collision awaiting another table.
function _check_table!(table::Dict)
    for i in eachindex(table.slots)
        if Base.isslotfilled(table, i) && Base.ht_keyindex(table, table.keys[i]) != i
            # Keep all entries available to keys that read their own table.
            rebuilt = _reindex(table)
            length(rebuilt) == length(table) || return nothing
            _replace_table!(table, rebuilt)
            return true
        end
    end
    return false
end

# A key may look up another key in this very table. A separate index cannot
# satisfy that lookup. Publish successful insertions and retry only missing ones.
function _retry_lookups!(table::Dict, failure::KeyError)
    original = copy(table)
    pending = Int[i for i in eachindex(original.slots) if Base.isslotfilled(original, i)]
    empty!(table)
    try
        for _ in 1:MAX_TABLE_PASSES
            count = length(pending)
            filter!(pending) do i
                try
                    _insert_slot!(table, original, i)
                    return false
                catch e
                    e isa KeyError || rethrow()
                    return true
                end
            end
            isempty(pending) && break
            length(pending) < count || throw(failure)
        end
        isempty(pending) || throw(failure)
    catch
        _replace_table!(table, original)
        rethrow()
    end
    length(table) == length(original) && return true
    # Keep every pair if two keys temporarily compare equal.
    return _replace_table!(table, original)
end

@generated function _replace_table!(table::D, rebuilt::D) where {D <: Dict}
    fields = [:(setfield!(table, $i, getfield(rebuilt, $i))) for i in 1:fieldcount(D)]
    return Expr(:block, fields..., :nothing)
end

# A typed callback keeps the heterogeneous queue callable under --trim=safe.
struct _TableError
    exception::Any
end
function _try_check_table!(table::Dict)
    try
        return _check_table!(table)
    catch e
        e isa KeyError || return _TableError(e)
        try
            return _retry_lookups!(table, e)
        catch err
            return _TableError(err)
        end
    end
end
@generated function _check_table_function_pointer(::Type{D}) where {D}
    return :(@cfunction(_try_check_table!, Any, (Ref{$D},)))
end

@inline function _check_tables!(copies)
    isempty(copies) && return nothing
    tables = get(copies, _REBUILT_TABLES, nothing)
    tables === nothing && return nothing
    return _refill_tables!(copies, tables::_TableChecks)
end

@noinline function _refill_tables!(copies, list::_TableChecks)
    # A lookup using get can see its default until the preceding key is indexed.
    for pass in 1:MAX_TABLE_PASSES
        refilled = false
        collision = false
        missing_key = nothing
        for (function_pointer, table) in list
            result = ccall(function_pointer, Any, (Any,), table)
            if result isa _TableError
                e = result.exception
                e isa KeyError && pass < MAX_TABLE_PASSES || throw(e)
                missing_key = e
            elseif result === nothing
                collision = true
            else
                refilled |= result::Bool
            end
        end
        if !refilled
            # Only a replacement can unblock a missing key or a collision.
            missing_key === nothing || throw(missing_key)
            collision && throw(ArgumentError("distinct Dict keys have equal copies"))
            # A caller reusing this memo may mutate the completed tables between calls.
            delete!(copies, _REBUILT_TABLES)
            return nothing
        end
    end
    throw(ArgumentError("copied Dict keys still collide or change their hash after $MAX_TABLE_PASSES passes"))
end

# Copy the filled slots in place and return whether a key changed. A copy identical to the
# original key, such as a number or a String, keeps its hash and equality, so its slot stays valid.
@generated function _copy_slots!(y, copies)
    K, V = keytype(y), valtype(y)
    body = Expr[]
    # A copied String always equals its original. Skip comparing the bytes.
    store_key = K === String ? (rhs -> :(keys[i] = $rhs)) : (rhs -> :(key = $rhs; keys[i] = key; changed |= key !== k))
    _identity_copied(K) || push!(body, :(k = keys[i]; $(_copy_with_expr(store_key, :k, K))))
    _identity_copied(V) || push!(body, :(v = vals[i]; $(_copy_with_expr(rhs -> :(vals[i] = $rhs), :v, V))))
    isempty(body) && return false
    return quote
        keys, vals = y.keys, y.vals
        changed = false
        sample = _EntrySample(copies, length(y))
        for i in eachindex(vals)
            Base.isslotfilled(y, i) || continue
            $(body...)
            sample = _count_element(sample, copies)
        end
        return changed
    end
end

@generated function _copy_entries!(dest, x, copies)
    copy_key = _copy_expr(:k, keytype(x))
    copy_value = _copy_expr(:v, valtype(x))
    return quote
        sample = _EntrySample(copies, length(x))
        for (k, v) in x
            key, value = $copy_key, $copy_value
            dest[key] = value
            sample = _count_element(sample, copies)
        end
        return dest
    end
end

# Since Julia 1.11 an IdSet stores its own identity index. Older versions wrap an
# IdDict, whose copier already rebuilds the index and preserves aliases to it.
@static if !hasfield(Base.IdSet{Any}, :dict)
    function specialized_deepcopy_internal(x::S, copies) where {S <: Base.IdSet}
        cached = get(copies, x, _NOT_FOUND)
        cached !== _NOT_FOUND && return cached::S
        E = eltype(S)
        if _unchanged(E)
            y = copy(x)
            copies[x] = y
            return y
        end
        y = S()
        copies[x] = y
        isempty(x) && return y
        sizehint!(y, length(x))
        _copy_members!(y, x, copies)
        length(y) == length(x) || throw(ArgumentError("distinct members have identical copies in $S"))
        return y
    end

    @generated function _copy_members!(y, x, copies)
        step = _copy_with_expr(rhs -> :(push!(y, $rhs)), :k, eltype(x))
        return quote
            sample = _EntrySample(copies, length(x))
            for k in x
                $step
                sample = _count_element(sample, copies)
            end
            return y
        end
    end
end

_inline_without_refs(@nospecialize(T)) = Base.isbitsunion(T) ||
    (isconcretetype(T) && Base.allocatedinline(T) && Base.datatype_pointerfree(T))

@generated function _copy_elements!(y, x, copies, indices = eachindex(y, x), shift = 0, seen = nothing)
    T = eltype(x)
    step = _copy_with_expr(rhs -> :(y[i - shift] = $rhs), :xi, T)
    # Only a custom method can add memo entries for inline values without references.
    sample = !_inline_without_refs(T)
    return quote
        $sample && (state = _EntrySample(copies, length(x)))
        for i in indices
            if seen !== nothing
                seen[i] && continue
                seen[i] = true
                # A caller reusing the memo may have pushed into this spare slot.
                y[i] === x[i] || continue
            end
            if isassigned(x, i)
                xi = x[i]
                $step
            end
            $sample && (state = _count_element(state, copies))
        end
        return y
    end
end

@static if isdefined(Base, :Memory)
    # Array -> MemoryRef -> Memory dispatches at both boundaries. A partial array passes
    # its visible range to the Memory copier through the shared memo.
    mutable struct _PartialMemoryKey end
    const _PARTIAL_MEMORY = _PartialMemoryKey()

    # As an IdDict key, this immutable range matches by Memory identity and bounds.
    struct _ArrayRange
        memory::Memory
        first::Int
        len::Int
        rebase::Bool
    end
    function _pending_range(mem, copies)
        range = get(copies, _PARTIAL_MEMORY, nothing)
        return range isa _ArrayRange && range.memory === mem ? range : nothing
    end

    function _needs_visible_range(@nospecialize(T))
        # These slots have no undef marker. A popped slot can hold a pointer, and
        # even a zeroed slot can violate a custom copier's constructor invariants.
        return _inline_without_refs(T) && !_identity_copied(T)
    end
    @generated _visible_range(::Type{T}) where {T} = _needs_visible_range(T)
    @generated _compact_range(::Type{T}) where {T} = _needs_visible_range(T) && _holds_raw_pointer(T)

    # Pointer-free slices keep their offsets into one buffer. Only run custom
    # methods for newly exposed slots, even across overlapping slices or cycles.
    struct _CopiedSlots
        memory::Memory
    end
    function _copy_shared!(x::Memory{T}, copies, pending) where {T}
        key = _CopiedSlots(x)
        partial = get(copies, key, nothing)
        if partial === nothing
            pending === nothing && return nothing
            # Start with the original bytes so a later copy can recognize changed slots.
            y = copy(x)
            seen = fill!(Memory{Bool}(undef, length(x)), false)
            copies[key] = (y, seen)
        else
            y, seen = partial::Tuple{Memory{T}, Memory{Bool}}
        end
        if pending === nothing
            copies[x] = y
            delete!(copies, key)
        end
        indices = pending === nothing ? eachindex(x) : _indices(pending)
        return _copy_elements!(y, x, copies, indices, 0, seen)
    end
    _indices(r::_ArrayRange) = r.first:(r.first + r.len - 1)

    @generated _new_array(ref::MemoryRef{T}, dims::NTuple{N, Int}) where {T, N} = Expr(:new, Array{T, N}, :ref, :dims)

    # A cycle through the Memory or one of its elements must see the registered shell.
    function specialized_deepcopy_internal(x::Array{T, N}, copies) where {T, N}
        cached = get(copies, x, _NOT_FOUND)
        cached !== _NOT_FOUND && return cached::Array{T, N}
        y = _new_array(memoryref(Memory{T}(undef, 0)), ntuple(_ -> 0, Val(N)))
        copies[x] = y
        ref = getfield(x, :ref)
        copied_ref = (_visible_range(T) ? _copy_visible_ref(x, ref, copies) : _copy_value(ref, copies))::MemoryRef{T}
        # A custom Memory or MemoryRef copier can return shorter storage.
        offset = Base.memoryrefoffset(copied_ref) - 1
        0 <= offset <= length(getfield(copied_ref, :mem)) - length(x) ||
            throw(DimensionMismatch("copied storage does not cover the array's visible range"))
        dims = getfield(x, :size)
        @static if VERSION < v"1.12-"
            # Julia 1.11 derives a matrix's length from its Memory. Its array constructor
            # slices oversized storage to match the dimensions.
            copied_ref = Base._wrap(copied_ref, dims)
        end
        setfield!(y, :ref, copied_ref)
        setfield!(y, :size, dims)
        return y
    end

    function _copy_visible_ref(x::Array, ref::MemoryRef, copies)
        mem = getfield(ref, :mem)
        off = Base.memoryrefoffset(ref)
        len = length(x)
        prev = get(copies, _PARTIAL_MEMORY, nothing)
        if off != 1 || len != length(mem)
            copies[_PARTIAL_MEMORY] = _ArrayRange(mem, off, len, false)
        elseif prev isa _ArrayRange && prev.memory === mem
            # A nested Array can cover the entire Memory of an outer partial Array.
            copies[_PARTIAL_MEMORY] = nothing
        else
            return _copy_value(ref, copies)
        end
        try
            return _copy_value(ref, copies)
        finally
            prev === nothing ? delete!(copies, _PARTIAL_MEMORY) : (copies[_PARTIAL_MEMORY] = prev)
        end
    end

    function specialized_deepcopy_internal(x::MemoryRef{T}, copies) where {T}
        mem = getfield(x, :mem)
        i = Base.memoryrefoffset(x)
        pending = _compact_range(T) ? _pending_range(mem, copies) : nothing
        if pending !== nothing && i != 1
            # Ask the default Memory copier to copy the range to offset 1.
            pending = _ArrayRange(mem, pending.first, pending.len, true)
            copies[_PARTIAL_MEMORY] = pending
        end
        copied_mem = _copy_value(mem, copies)::Memory{T}
        ref = memoryref(copied_mem)
        # The initial reference also represents empty memory, where a bounds-checked move would fail.
        i == 1 && return ref
        # A full copy or a custom Memory copier retains the original offset.
        pending !== nothing && get(copies, pending, nothing) === copied_mem && return ref
        return Core.memoryrefnew(ref, i, true)
    end

    function specialized_deepcopy_internal(x::Memory{T}, copies) where {T}
        pending = _visible_range(T) ? _pending_range(x, copies) : nothing
        pending !== nothing && (copies[_PARTIAL_MEMORY] = nothing)
        cached = get(copies, x, _NOT_FOUND)
        if pending !== nothing && _compact_range(T)
            # Keep matching arrays together even if the full Memory was copied later.
            compact = get(copies, pending, _NOT_FOUND)
            compact !== _NOT_FOUND && return compact::Memory{T}
            cached !== _NOT_FOUND && return cached::Memory{T}
            first_idx, len, rebase = pending.first, pending.len, pending.rebase
            # A custom MemoryRef copier may keep its original offset, even for an
            # empty slice. Only the default copier opts into moving the slice to index 1.
            capacity = rebase || first_idx == 1 ? len : first_idx + max(0, len - 1)
            y = Memory{T}(undef, capacity)
            copies[pending] = y
            return _copy_elements!(y, x, copies, _indices(pending), rebase ? first_idx - 1 : 0)
        end
        cached !== _NOT_FOUND && return cached::Memory{T}
        if _visible_range(T) && !_compact_range(T)
            shared = _copy_shared!(x, copies, pending)
            shared !== nothing && return shared
        end
        y = _unchanged(T) ? copy(x) : Memory{T}(undef, length(x))
        copies[x] = y
        if !_unchanged(T)
            _copy_elements!(y, x, copies)
        end
        return y
    end
else
    # Julia 1.10: copy each array's buffer separately, matching Base.deepcopy for reshape aliases.
    function specialized_deepcopy_internal(x::Array{T, N}, copies) where {T, N}
        cached = get(copies, x, _NOT_FOUND)
        cached !== _NOT_FOUND && return cached::Array{T, N}
        y = _unchanged(T) ? copy(x) : similar(x)
        copies[x] = y
        if !_unchanged(T)
            _copy_elements!(y, x, copies)
        end
        return y
    end
end
