module SpecializedDeepcopyFunctionWrappersExt

using FunctionWrappers: FunctionWrapper
using SpecializedDeepcopy: SpecializedDeepcopy, specialized_deepcopy, specialized_deepcopy_internal

function SpecializedDeepcopy.specialized_deepcopy_internal(x::FunctionWrapper{R, A}, copies) where {R, A}
    cached = get(copies, x, SpecializedDeepcopy._NOT_FOUND)
    cached !== SpecializedDeepcopy._NOT_FOUND && return cached::FunctionWrapper{R, A}
    y = ccall(:jl_new_struct_uninit, Any, (Any,), FunctionWrapper{R, A})::FunctionWrapper{R, A}
    copies[x] = y
    root, T = x.obj, x.objT
    policy = _root_methods(root, T)
    copied = if policy.copy_callable && copies isa IdDict{Any, Any}
        _copy_assigned_ref(root, copies)
    else
        SpecializedDeepcopy._copy_value(root, copies)::typeof(root)
    end
    y.obj, y.objT = copied, T
    # C_NULL tells FunctionWrappers to run its conversion on the first call, after the graph is ready.
    y.objptr = x.ptr != C_NULL && policy.base_pointer ? _object_pointer(copied) : C_NULL
    y.ptr = y.objptr == C_NULL ? C_NULL : x.ptr
    return y
end

# Base's cconvert and convert initialize the Ref. Copy its callable directly when the generic
# field copier would preserve its bits or reject a potentially unset pointer.
function _copy_assigned_ref(root::Base.RefValue{T}, copies) where {T}
    cached = get(copies, root, SpecializedDeepcopy._NOT_FOUND)
    cached !== SpecializedDeepcopy._NOT_FOUND && return cached::Base.RefValue{T}
    y = Base.RefValue{T}()
    copies[root] = y
    setfield!(y, :x, SpecializedDeepcopy._copy_value(getfield(root, :x), copies)::T)
    return y
end

function _object_pointer(root::Base.RefValue{T}) where {T}
    # A cycle can reach an unfinished Ref. Its inline storage already has a stable address.
    # A boxed callable has to be rooted here before its address can be used.
    Base.allocatedinline(T) || isdefined(root, :x) || return C_NULL
    return convert(Ptr{Cvoid}, Base.unsafe_convert(Ref{T}, root))
end

const _CUSTOM_ROOT = (base_pointer = false, copy_callable = false)
const _ROOT_METHODS = IdDict{Any, typeof(_CUSTOM_ROOT)}()
const _METHODS_LOCK = ReentrantLock()
const _METHODS_WORLD = Ref(UInt(0))
const _FIELD_COPY = which(specialized_deepcopy_internal, (Any, Any))

_root_methods(root, T) = _CUSTOM_ROOT
function _root_methods(root::Base.RefValue{T}, objT) where {T}
    objT === T || return _CUSTOM_ROOT
    world = ccall(:jl_get_tls_world_age, UInt, ())
    lock(_METHODS_LOCK) do
        if _METHODS_WORLD[] != world
            empty!(_ROOT_METHODS)
            _METHODS_WORLD[] = world
        end
        get!(_ROOT_METHODS, T) do
            _lookup_root_methods(T, world)
        end
    end
end

# Inspect the same methods that dispatch sees in the copying task. An ambiguous method counts as
# custom, so ordinary dispatch can report it. Base's Ref conversion delegates to its Ptr conversion.
function _method(f, types, world)
    match = Base._which(Base.signature_type(f, types); world, raise = false)
    return isnothing(match) ? nothing : match.method
end
function _base_method(f, types, world)
    method = _method(f, types, world)
    return method !== nothing && method.module === Base
end
function _lookup_root_methods(::Type{T}, world) where {T}
    R = Base.RefValue{T}
    base_pointer = _base_method(Base.unsafe_convert, (Type{Ref{T}}, R), world) &&
                   _base_method(Base.unsafe_convert, (Type{Ptr{T}}, R), world)
    copy_callable = SpecializedDeepcopy._unset_type(R, 1) === T && !SpecializedDeepcopy._is_plain(T) &&
                    _base_method(Base.cconvert, (Type{Ref{T}}, T), world) &&
                    _base_method(Base.convert, (Type{Ref{T}}, T), world) &&
                    _method(specialized_deepcopy_internal, (R, IdDict{Any, Any}), world) === _FIELD_COPY
    return (; base_pointer, copy_callable)
end

if ccall(:jl_generating_output, Cint, ()) == 1
    specialized_deepcopy(FunctionWrapper{Float64, Tuple{Float64}}(identity))
    empty!(_ROOT_METHODS)
    _METHODS_WORLD[] = 0
end

end
