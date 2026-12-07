module SpecializedDeepcopyFunctionWrappersExt

using FunctionWrappers: FunctionWrapper
using SpecializedDeepcopy: SpecializedDeepcopy, specialized_deepcopy

# FunctionWrappers keeps the cconvert root in `obj` and the callable type in `objT`, both as Any.
# The root keeps the callable's storage alive; `objptr` addresses it and `ptr` points to compiled code.
# Register the wrapper before copying the root to preserve cycles. The Any fields require dispatch,
# so this is not trim-safe.
#
# Base's RefValue conversion uses the Ref's storage or the assigned callable's address. Custom
# roots or conversions may reach unfinished storage, so defer them until the first call. Setting
# `ptr` to C_NULL uses FunctionWrappers' reinit_wrapper path, which rebuilds both pointers without
# synchronization.
function SpecializedDeepcopy.specialized_deepcopy_internal(x::FunctionWrapper{R, A}, copies) where {R, A}
    cached = get(copies, x, SpecializedDeepcopy._NOT_FOUND)
    cached !== SpecializedDeepcopy._NOT_FOUND && return cached::FunctionWrapper{R, A}
    y = ccall(:jl_new_struct_uninit, Any, (Any,), FunctionWrapper{R, A})::FunctionWrapper{R, A}
    copies[x] = y
    root = getfield(x, :obj)
    objT = getfield(x, :objT)
    copied = SpecializedDeepcopy._copy_value(root, copies)::typeof(root)
    setfield!(y, :obj, copied)
    setfield!(y, :objT, objT)
    # A cycle may reach an unfinished Ref. Mutable callables already have memoized copies, so fill
    # the Ref before unsafe_convert reads it. Inline callables use the Ref's stable inline storage
    # directly (unsafe_convert does not read copied.x), so let the outer Ref copy populate it once.
    # Defer boxed immutables: filling the Ref now would create a box that the outer Ref copy later replaces.
    if base_conversion(objT, root) && (isdefined(copied, :x) || ismutabletype(objT) || Base.allocatedinline(objT))
        if !isdefined(copied, :x) && ismutabletype(objT)
            setfield!(copied, :x, SpecializedDeepcopy._copy_value(root[], copies))
        end
        setfield!(y, :ptr, getfield(x, :ptr))
        setfield!(y, :objptr, _base_ref_ptr(copied))
    else
        setfield!(y, :ptr, C_NULL)
        setfield!(y, :objptr, C_NULL)
    end
    return y
end

# Extract T from the concrete RefValue type so `Ref{T}` is a compile-time constant instead of a
# dynamic `apply_type(Ref, objT)` on every wrapper copy, and without relying on overridable `eltype`.
_ref_param(::Base.RefValue{T}) where {T} = T
_base_ref_ptr(copied::Base.RefValue{T}) where {T} = convert(Ptr{Cvoid}, Base.unsafe_convert(Ref{T}, copied))

# Cache `which(Base.unsafe_convert, ...)` per `(world, objT)` in a write-once open-addressed table
# so hot-path copies avoid ~3 µs / 64 allocations of method-table lookup with O(1) lock-free reads
# and O(1) amortized insertions (doubling only at 50% load). Any method definition bumps the world
# counter and immediately invalidates the table.
struct _EmptySlot end
const _EMPTY_SLOT = _EmptySlot()

mutable struct _ConversionSlot
    @atomic value::Bool
    @atomic key::Any
end

mutable struct _ConversionTable
    const world::UInt
    const mask::UInt
    const slots::Vector{_ConversionSlot}
end

const _EMPTY_CONVERSION_TABLE = _ConversionTable(UInt(0), UInt(0), _ConversionSlot[])

function _new_conversion_table(world::UInt, n::Int)
    return _ConversionTable(world, UInt(n - 1), [_ConversionSlot(false, _EMPTY_SLOT) for _ in 1:n])
end

function _table_insert!(tbl::_ConversionTable, @nospecialize(objT), ok::Bool)
    slots = tbl.slots
    mask = tbl.mask
    idx = objectid(objT) & mask
    while true
        slot = slots[idx + 1]
        k = @atomic :monotonic slot.key
        k === objT && return false
        if k === _EMPTY_SLOT
            @atomic :monotonic slot.value = ok
            @atomic :release slot.key = objT
            return true
        end
        idx = (idx + 1) & mask
    end
end

mutable struct _ConversionCache
    @atomic table::_ConversionTable
    count::Int
end
const _CONVERSION_CACHE = _ConversionCache(_EMPTY_CONVERSION_TABLE, 0)
const _CONVERSION_LOCK = ReentrantLock()

function _compute_base_conversion(::Type{T}) where {T}
    return which(Base.unsafe_convert, Tuple{Type{Ref{T}}, Base.RefValue{T}}).module === Base &&
           which(Base.unsafe_convert, Tuple{Type{Ptr{T}}, Base.RefValue{T}}).module === Base
end

@noinline function _base_conversion_slow(@nospecialize(objT), world::UInt)
    ok = _compute_base_conversion(objT)
    Base.get_world_counter() == world || return ok
    lock(_CONVERSION_LOCK) do
        Base.get_world_counter() == world || return
        tbl = @atomic :monotonic _CONVERSION_CACHE.table
        if tbl.world != world
            tbl = _new_conversion_table(world, 64)
            _table_insert!(tbl, objT, ok)
            _CONVERSION_CACHE.count = 1
            @atomic :release _CONVERSION_CACHE.table = tbl
            return
        end
        if 2 * (_CONVERSION_CACHE.count + 1) > length(tbl.slots)
            grown = _new_conversion_table(world, 2 * length(tbl.slots))
            for slot in tbl.slots
                k = @atomic :monotonic slot.key
                k === _EMPTY_SLOT && continue
                _table_insert!(grown, k, @atomic :monotonic slot.value)
            end
            inserted = _table_insert!(grown, objT, ok)
            inserted && (_CONVERSION_CACHE.count += 1)
            @atomic :release _CONVERSION_CACHE.table = grown
            return
        end
        if _table_insert!(tbl, objT, ok)
            _CONVERSION_CACHE.count += 1
        end
    end
    return ok
end

# Base's unsafe_convert(Ref{T}, root) delegates to unsafe_convert(Ptr{T}, root). Check both methods:
# a user override at either level may read storage that is still being copied.
function base_conversion(@nospecialize(objT), @nospecialize(root))
    root isa Base.RefValue && _ref_param(root) === objT || return false
    world = Base.get_world_counter()
    tbl = @atomic :acquire _CONVERSION_CACHE.table
    if tbl.world == world
        slots = tbl.slots
        mask = tbl.mask
        idx = objectid(objT) & mask
        while true
            slot = slots[idx + 1]
            k = @atomic :acquire slot.key
            k === objT && return @atomic :monotonic slot.value
            k === _EMPTY_SLOT && break
            idx = (idx + 1) & mask
        end
    end
    return _base_conversion_slow(objT, world)
end

if ccall(:jl_generating_output, Cint, ()) == 1
    let
        specialized_deepcopy(FunctionWrapper{Float64, Tuple{Float64}}(identity))
        @atomic :release _CONVERSION_CACHE.table = _EMPTY_CONVERSION_TABLE
        _CONVERSION_CACHE.count = 0
    end
end

end
