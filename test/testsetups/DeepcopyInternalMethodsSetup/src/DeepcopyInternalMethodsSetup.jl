module DeepcopyInternalMethodsSetup

using SpecializedDeepcopy

# The element copier clears borrowed addresses.
const ADDRESS_COPY_CALLS = Ref(0)
struct Address
    pointer::Ptr{Cvoid}
end
function SpecializedDeepcopy.specialized_deepcopy_internal(::Address, copies)
    ADDRESS_COPY_CALLS[] += 1
    return Address(C_NULL)
end

struct NativeHandle end
const NATIVE_PTR_CALLS = Ref(0)
function SpecializedDeepcopy.specialized_deepcopy_internal(::Ptr{NativeHandle}, copies)
    NATIVE_PTR_CALLS[] += 1
    return Ptr{NativeHandle}(C_NULL)
end

struct TaggedNativeHandle{N} end
SpecializedDeepcopy.specialized_deepcopy_internal(::Ptr{T}, copies) where {T <: TaggedNativeHandle} = Ptr{T}(C_NULL)

struct NativePtrStruct
    ptr::Ptr{NativeHandle}
end
mutable struct LazyNativeHandle
    id::Int
    ptr::Ptr{NativeHandle}
    LazyNativeHandle(id) = new(id)
end
mutable struct LazyNativeBox
    id::Int
    box::NativePtrStruct
    LazyNativeBox(id) = new(id)
    LazyNativeBox(id, box) = new(id, box)
end
struct ImmutableLazyNativeBox
    id::Int
    box::NativePtrStruct
    ImmutableLazyNativeBox(id) = new(id)
    ImmutableLazyNativeBox(id, box) = new(id, box)
end
mutable struct LazyNativeUnion
    id::Int
    handle::Union{Ptr{NativeHandle}, UInt8}
    LazyNativeUnion(id) = new(id)
    LazyNativeUnion(id, handle) = new(id, handle)
end
struct ImmutableLazyNativeUnion
    id::Int
    handle::Union{Ptr{NativeHandle}, UInt8}
    ImmutableLazyNativeUnion(id) = new(id)
    ImmutableLazyNativeUnion(id, handle) = new(id, handle)
end
mutable struct LazyMaybeNativeBox
    id::Int
    box::Union{Nothing, NativePtrStruct}
    LazyMaybeNativeBox(id) = new(id)
    LazyMaybeNativeBox(id, box) = new(id, box)
end
mutable struct LazyAbstractPtr
    id::Int
    ptr::Ptr
    LazyAbstractPtr(id) = new(id)
    LazyAbstractPtr(id, ptr) = new(id, ptr)
end
struct CyclicNativeHandle end
mutable struct CyclicNativePtrOwner
    ptr::Ptr{CyclicNativeHandle}
end
const CYCLIC_NATIVE_OWNERS = Dict{Ptr{CyclicNativeHandle}, CyclicNativePtrOwner}()
function SpecializedDeepcopy.specialized_deepcopy_internal(p::Ptr{CyclicNativeHandle}, copies)
    owner = get(CYCLIC_NATIVE_OWNERS, p, nothing)
    owner === nothing && return Ptr{CyclicNativeHandle}(C_NULL)
    copied = specialized_deepcopy_internal(owner, copies)
    return Ptr{CyclicNativeHandle}(pointer_from_objref(copied))
end

# Each method is more specific in a different argument.
abstract type AbstractAmbiguousHandle end
struct AmbiguousHandle <: AbstractAmbiguousHandle end
SpecializedDeepcopy.specialized_deepcopy_internal(::Ptr{<:AbstractAmbiguousHandle}, ::IdDict{Any, Any}) = Ptr{AmbiguousHandle}(C_NULL)
SpecializedDeepcopy.specialized_deepcopy_internal(::Ptr{AmbiguousHandle}, ::Any) = Ptr{AmbiguousHandle}(C_NULL)

# A SharedArray element whose custom copier follows a pointer back to its owning SharedArray.
struct SelfRefSharedAddress
    owner::Ptr{Cvoid}
end
const SHARED_SELF_OWNERS = Dict{Ptr{Cvoid}, Any}()
const SHARED_SELF_CALLS = Ref(0)
function SpecializedDeepcopy.specialized_deepcopy_internal(x::SelfRefSharedAddress, copies)
    SHARED_SELF_CALLS[] += 1
    owner = SHARED_SELF_OWNERS[x.owner]
    copied_owner = specialized_deepcopy_internal(owner, copies)
    addr = pointer_from_objref(copied_owner)
    SHARED_SELF_OWNERS[addr] = copied_owner
    return SelfRefSharedAddress(addr)
end

for name in names(@__MODULE__; all = true)
    (startswith(string(name), '#') || name in (:eval, :include, nameof(@__MODULE__))) && continue
    Core.eval(@__MODULE__, Expr(:export, name))
end

end
