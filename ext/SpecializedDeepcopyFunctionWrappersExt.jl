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
# dynamic `apply_type(Ref, objT)` on every wrapper copy.
_base_ref_ptr(copied::Base.RefValue{T}) where {T} = convert(Ptr{Cvoid}, Base.unsafe_convert(Ref{T}, copied))

# Cache `which(Base.unsafe_convert, ...)` per `(world, objT)` in an immutable copy-on-write
# snapshot so hot-path copies avoid ~3 µs / 64 allocations of method-table lookup while remaining
# thread-safe and immediately invalidated whenever any new method advances the world counter.
mutable struct _ConversionCache
    @atomic snapshot::Tuple{UInt, IdDict{Any, Bool}}
end
const _CONVERSION_CACHE = _ConversionCache((UInt(0), IdDict{Any, Bool}()))
const _CONVERSION_LOCK = ReentrantLock()

function _compute_base_conversion(::Type{T}) where {T}
    return which(Base.unsafe_convert, Tuple{Type{Ref{T}}, Base.RefValue{T}}).module === Base &&
           which(Base.unsafe_convert, Tuple{Type{Ptr{T}}, Base.RefValue{T}}).module === Base
end

@noinline function _base_conversion_slow(@nospecialize(objT), world::UInt)
    ok = _compute_base_conversion(objT)
    lock(_CONVERSION_LOCK) do
        w, dict = @atomic _CONVERSION_CACHE.snapshot
        if w == world
            new_dict = copy(dict)
            new_dict[objT] = ok
            @atomic :release _CONVERSION_CACHE.snapshot = (world, new_dict)
        else
            @atomic :release _CONVERSION_CACHE.snapshot = (world, IdDict{Any, Bool}(objT => ok))
        end
    end
    return ok
end

# Base's unsafe_convert(Ref{T}, root) delegates to unsafe_convert(Ptr{T}, root). Check both methods:
# a user override at either level may read storage that is still being copied.
function base_conversion(@nospecialize(objT), @nospecialize(root))
    root isa Base.RefValue && eltype(root) === objT || return false
    world = Base.get_world_counter()
    w, dict = @atomic :acquire _CONVERSION_CACHE.snapshot
    if w == world
        cached = get(dict, objT, nothing)
        cached !== nothing && return cached::Bool
    end
    return _base_conversion_slow(objT, world)
end

if ccall(:jl_generating_output, Cint, ()) == 1
    let
        specialized_deepcopy(FunctionWrapper{Float64, Tuple{Float64}}(identity))
        @atomic :release _CONVERSION_CACHE.snapshot = (UInt(0), IdDict{Any, Bool}())
    end
end

end
