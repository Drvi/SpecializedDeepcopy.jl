module SpecializedDeepcopySetup

using SpecializedDeepcopy
using TypesSetup
using FunctionWrappers: FunctionWrapper

# A wrong-type override, also reachable through FunctionWrapper.
mutable struct WrongType
    id::Int
end
SpecializedDeepcopy.specialized_deepcopy_internal(x::WrongType, copies) = Float64(x.id)
(x::WrongType)(n::Int) = n * x.id

mutable struct WrongLock <: Base.AbstractLock end
SpecializedDeepcopy.specialized_deepcopy_internal(::WrongLock, copies) = ReentrantLock()

@static if isdefined(Base, :Memory)
    struct WrongStorage end
    SpecializedDeepcopy.specialized_deepcopy_internal(::Memory{WrongStorage}, copies) = WrongStorage[]
end

# Wrong-type methods for both copies, at the top level, in a field and in an array.
mutable struct Misfit
    id::Int
end
struct MisfitHolder
    misfit::Misfit
end
SpecializedDeepcopy.specialized_deepcopy_internal(x::Misfit, copies) = Float64(x.id)
Base.deepcopy_internal(x::Misfit, ::IdDict) = Float64(x.id)

# A vector whose method returns a Vector{Int}, which still fits a field of type AbstractVector{Int}.
struct WrongVector <: AbstractVector{Int}
    values::Vector{Int}
end
Base.size(x::WrongVector) = size(x.values)
Base.getindex(x::WrongVector, i::Int) = x.values[i]
SpecializedDeepcopy.specialized_deepcopy_internal(x::WrongVector, copies) = copy(x.values)

# Plain values must bypass this override.
struct PlainId
    id::Int
end
SpecializedDeepcopy.specialized_deepcopy_internal(x::PlainId, copies) = error("a method was called for a plain value")
(x::PlainId)(n::Int) = n * x.id

# Callables that hold another wrapper, as a composed model function can: one stored inline in its Ref,
# and one mutable.
struct InlineTwice
    inner::FunctionWrapper{Float64, Tuple{Float64}}
end
mutable struct MutableTwice
    inner::FunctionWrapper{Float64, Tuple{Float64}}
end
(t::Union{InlineTwice, MutableTwice})(x::Float64) = 2 * t.inner(x)

# A callable that refers to its own FunctionWrapper.
mutable struct SelfAwareLaw
    wrapper::Any
end
(::SelfAwareLaw)(x::Float64) = x

# A callable used directly as its conversion root, without a Ref.
mutable struct OwnRootLaw
    gain::Int
end
(law::OwnRootLaw)(n::Int) = law.gain * n
Base.cconvert(::Type{Ref{OwnRootLaw}}, law::OwnRootLaw) = law
Base.unsafe_convert(::Type{Ref{OwnRootLaw}}, law::OwnRootLaw) = Ptr{OwnRootLaw}(pointer_from_objref(law))

# A custom conversion root that can refer back to its wrapper.
struct RootedLaw
    gain::Int
end
(law::RootedLaw)(n::Int) = law.gain * n
mutable struct ConversionRoot
    wrapper::Any
    value::Base.RefValue{RootedLaw}
end
Base.cconvert(::Type{Ref{RootedLaw}}, law::RootedLaw) = ConversionRoot(nothing, Ref(law))
Base.unsafe_convert(::Type{Ref{RootedLaw}}, root::ConversionRoot) = Base.unsafe_convert(Ref{RootedLaw}, root.value)

# Array-backed conversion roots form cycles through mutable or immutable callables.
mutable struct ArrayRootLaw
    gain::Int
    back::Any
end
(law::ArrayRootLaw)(n::Int) = law.gain * n
Base.cconvert(::Type{Ref{ArrayRootLaw}}, law::ArrayRootLaw) = Ref([law], 1)
struct ImmutableArrayRootLaw
    gain::Int
    back::Base.RefValue{Any}
end
(law::ImmutableArrayRootLaw)(n::Int) = law.gain * n
Base.cconvert(::Type{Ref{ImmutableArrayRootLaw}}, law::ImmutableArrayRootLaw) = Ref([law], 1)

# An indirect root: wrapper -> root -> mutable storage -> Ref -> callable.
struct StoredLaw
    gain::Int
end
(law::StoredLaw)(n::Int) = law.gain * n
mutable struct LawStorage
    wrapper::Any
    value::Base.RefValue{StoredLaw}
end
mutable struct LawRoot
    storage::LawStorage
end
Base.cconvert(::Type{Ref{StoredLaw}}, law::StoredLaw) = LawRoot(LawStorage(nothing, Ref(law)))
Base.unsafe_convert(::Type{Ref{StoredLaw}}, root::LawRoot) = Base.unsafe_convert(Ref{StoredLaw}, root.storage.value)

# Plain conversion roots must bypass overrides, just like plain fields.
struct StaticLaw end
(::StaticLaw)(n::Int) = 2n
struct PlainRoot
    slot::Int
end
const STATIC_ROOTS = [Ref(StaticLaw())]
Base.cconvert(::Type{Ref{StaticLaw}}, ::StaticLaw) = PlainRoot(1)
Base.unsafe_convert(::Type{Ref{StaticLaw}}, root::PlainRoot) = Base.unsafe_convert(Ref{StaticLaw}, STATIC_ROOTS[root.slot])
SpecializedDeepcopy.specialized_deepcopy_internal(::PlainRoot, copies) = error("a method was called for a plain root")

# A callable that overrides conversion of Base.cconvert's Ref.
struct PtrLaw
    gain::Int
end
(law::PtrLaw)(n::Int) = law.gain * n
Base.unsafe_convert(::Type{Ptr{PtrLaw}}, r::Base.RefValue{PtrLaw}) = Ptr{PtrLaw}(pointer_from_objref(r))

# The reported eltype differs from the Ref's actual storage type.
struct CustomEltypeLaw
    gain::Int
end
(law::CustomEltypeLaw)(n::Int) = law.gain * n
const CUSTOM_ELTYPE_BOXES = IdDict{Any, Base.RefValue{CustomEltypeLaw}}()
Base.eltype(::Type{Base.RefValue{Union{Nothing, CustomEltypeLaw}}}) = CustomEltypeLaw
Base.cconvert(::Type{Ref{CustomEltypeLaw}}, law::CustomEltypeLaw) = Base.RefValue{Union{Nothing, CustomEltypeLaw}}(law)
function Base.unsafe_convert(::Type{Ref{CustomEltypeLaw}}, r::Base.RefValue{Union{Nothing, CustomEltypeLaw}})
    box = get!(CUSTOM_ELTYPE_BOXES, r) do
        Ref(r[]::CustomEltypeLaw)
    end
    return Base.unsafe_convert(Ref{CustomEltypeLaw}, box)
end

# A valid conversion can ignore the contents of its root.
struct EmptyRootLaw end
(::EmptyRootLaw)(x::Int) = x
const EMPTY_ROOT_CALLABLE = Ref(EmptyRootLaw())
Base.cconvert(::Type{Ref{EmptyRootLaw}}, ::EmptyRootLaw) = Ref{Vector{EmptyRootLaw}}()
Base.unsafe_convert(::Type{Ref{EmptyRootLaw}}, ::Base.RefValue{Vector{EmptyRootLaw}}) =
    Base.unsafe_convert(Ref{EmptyRootLaw}, EMPTY_ROOT_CALLABLE)

# The custom copier belongs to the Ref, while the callable uses ordinary field copying.
struct RootGain
    gain::Union{Int8, Int16}
end
(f::RootGain)(x::Int) = f.gain * x
function SpecializedDeepcopy.specialized_deepcopy_internal(root::Base.RefValue{RootGain}, copies)
    return get!(copies, root) do
        Ref(RootGain(root[].gain + Int8(1)))
    end
end

# An immutable callable that its Ref stores boxed, because a constructor can leave a field unset.
mutable struct LawGain
    wrapper::Any
    gain::Int
end
struct BoxedLaw
    state::LawGain
    extra::Vector{Int}
    BoxedLaw(state) = new(state)
    BoxedLaw(state, extra) = new(state, extra)
end
(law::BoxedLaw)(n::Int) = law.state.gain * n

# An immutable callable stored inline in its Ref while holding a reference back to its wrapper,
# with a custom copy method that counts calls to verify cycles copy it once.
const INLINE_REF_LAW_CALLS = Ref(0)
struct InlineRefLaw
    box::Vector{Any}
    gain::Int
end
(law::InlineRefLaw)(n::Int) = law.gain * n
function SpecializedDeepcopy.specialized_deepcopy_internal(law::InlineRefLaw, copies)
    INLINE_REF_LAW_CALLS[] += 1
    return InlineRefLaw(specialized_deepcopy_internal(law.box, copies), law.gain)
end

# An isbits callable that holds a pointer, whose handle type has a method that shares it, and a
# callable that a wrapper's Ref stores inline, whose copy method changes it.
struct HandleGain
    handle::SharedHandle
    gain::Float64
end
(f::HandleGain)(x::Float64) = f.gain * x
handle_closure(handle::SharedHandle, gain::Float64) = (x::Float64) -> gain * x + Float64(handle.address == C_NULL)
struct BumpedGain
    gain::Union{Int8, Int16}
end
(f::BumpedGain)(n::Int) = f.gain * n
SpecializedDeepcopy.specialized_deepcopy_internal(f::BumpedGain, copies) = BumpedGain(f.gain + Int8(1))

# A SimpleVector cycle through a mutable node paired with a counting custom-method element.
mutable struct SvecNode
    sv::Core.SimpleVector
end
const SVEC_TAG_CALLS = Ref(0)
struct SvecTag
    id::Union{Int, Float64}
end
SpecializedDeepcopy.specialized_deepcopy_internal(t::SvecTag, copies) = (SVEC_TAG_CALLS[] += 1; SvecTag(SVEC_TAG_CALLS[]))

# A Cstring can occupy the same inline array slot as an Int.
struct WrappedCstring
    value::Union{Cstring, Int}
end

# A struct holding a raw pointer whose Memory{ClearedHandle} has a custom ownership copier.
struct ClearedHandle
    address::Ptr{Cvoid}
end
const CLEARED_HANDLE_MEM_CALLS = Ref(0)
@static if isdefined(Base, :Memory)
    function SpecializedDeepcopy.specialized_deepcopy_internal(x::Memory{ClearedHandle}, copies)
        haskey(copies, x) && return copies[x]::Memory{ClearedHandle}
        CLEARED_HANDLE_MEM_CALLS[] += 1
        y = Memory{ClearedHandle}(undef, length(x))
        copies[x] = y
        fill!(y, ClearedHandle(C_NULL))
        return y
    end
end

# A pointer element whose custom copier follows the pointer back to its backing Memory.
struct SelfRelocPtr
    owner::Ptr{Cvoid}
end
const SELF_RELOC_OWNERS = Dict{Ptr{Cvoid}, Any}()
const SELF_RELOC_CALLS = Ref(0)
function SpecializedDeepcopy.specialized_deepcopy_internal(x::SelfRelocPtr, copies)
    SELF_RELOC_CALLS[] += 1
    owner = get(SELF_RELOC_OWNERS, x.owner, nothing)
    owner === nothing && return SelfRelocPtr(C_NULL)
    copied_owner = specialized_deepcopy_internal(owner, copies)
    addr = pointer_from_objref(copied_owner)
    SELF_RELOC_OWNERS[addr] = copied_owner
    return SelfRelocPtr(addr)
end

# A plain element type whose custom Memory copier reaches its owning Array through a registry.
struct PlainMemElem
    id::Int
end
const PLAIN_MEM_OWNERS = IdDict{Any, Any}()
const PLAIN_MEM_SEEN = Ref{Any}(nothing)
@static if isdefined(Base, :Memory)
    function SpecializedDeepcopy.specialized_deepcopy_internal(x::Memory{PlainMemElem}, copies)
        cached = get(copies, x, nothing)
        cached !== nothing && return cached::Memory{PlainMemElem}
        y = copy(x)
        copies[x] = y
        owner = get(PLAIN_MEM_OWNERS, x, nothing)
        if owner !== nothing
            PLAIN_MEM_SEEN[] = specialized_deepcopy_internal(owner, copies)
        end
        return y
    end
end

# A second partial array is copied while the outer MemoryRef still has a pending range.
struct NestedRefElem
    value::Union{Int, Cstring}
end
const NESTED_REF_INNER = Ref{Any}(nothing)
@static if isdefined(Base, :Memory)
    function SpecializedDeepcopy.specialized_deepcopy_internal(x::MemoryRef{NestedRefElem}, copies)
        inner = NESTED_REF_INNER[]
        if inner !== nothing && getfield(x, :mem) !== getfield(getfield(inner, :ref), :mem)
            specialized_deepcopy_internal(inner, copies)
        end
        ref = memoryref(SpecializedDeepcopy._copy_value(getfield(x, :mem), copies))
        i = Base.memoryrefoffset(x)
        return i == 1 ? ref : Core.memoryrefnew(ref, i, true)
    end
end

# Copying this element reaches its entire backing Memory and a slice of a second Memory.
struct TrackerElem
    owner::Ptr{Cvoid}
    tag::Int
end
const TRACKER_OWNERS = Dict{Ptr{Cvoid}, Any}()
const TRACKER_SECOND = Ref{Any}(nothing)
@static if isdefined(Base, :Memory)
    function SpecializedDeepcopy.specialized_deepcopy_internal(x::TrackerElem, copies)
        owner = get(TRACKER_OWNERS, x.owner, nothing)
        if owner !== nothing
            copied_owner = specialized_deepcopy_internal(owner, copies)
            second = TRACKER_SECOND[]
            if second !== nothing
                TRACKER_SECOND[] = nothing
                specialized_deepcopy_internal(second, copies)
            end
            return TrackerElem(pointer_from_objref(copied_owner), x.tag)
        end
        return TrackerElem(C_NULL, x.tag)
    end
end

# A user type with a custom method on Type{CustomTypeTag} to verify 1-arg and 2-arg parity.
struct CustomTypeTag end
const CUSTOM_TYPE_TAG_CALLS = Ref(0)
SpecializedDeepcopy.specialized_deepcopy_internal(::Type{CustomTypeTag}, copies) = (CUSTOM_TYPE_TAG_CALLS[] += 1; CustomTypeTag)

# Struct holding a Union of Nothing and non-isbits inline Tagged (must not bypass Tagged's method).
struct OptionalTagged
    tag::Union{Nothing, Tagged}
end

# Two closures that capture one reassigned variable, so they share one Core.Box.
function shared_counter()
    count = 0
    add() = (count += 1)
    read() = count
    return add, read
end

# A local function that calls itself captures itself through a Core.Box.
function recursive_closure()
    fib = n -> n < 2 ? n : fib(n - 1) + fib(n - 2)
    return fib
end

# Tuple and named tuple keys that hold a type of their own, with methods that change them.
struct KeyTag
    id::Int
end
struct CanonicalLabel
    label::String
end
SpecializedDeepcopy.specialized_deepcopy_internal(::CanonicalLabel, copies) = CanonicalLabel("same")
SpecializedDeepcopy.specialized_deepcopy_internal(k::Tuple{KeyTag, String}, copies) = (k[1], "copied-" * k[2])
SpecializedDeepcopy.specialized_deepcopy_internal(k::@NamedTuple{tag::KeyTag, name::String}, copies) = (tag = k.tag, name = "copied-" * k.name)

# A key that reaches its table through other objects, with a hash that reads a field of one of them.
mutable struct Circuit
    pins::Any
    owner::Vector{Int}
end
struct Pin
    circuit::Circuit
end
Base.hash(p::Pin, h::UInt) = hash(objectid(p.circuit.owner), h)

# A key that holds the address of its owner, which a registry keeps alive. Its hash reads a field of
# the owner, and its copy method copies the owner.
struct OwnerAddress
    address::Ptr{Cvoid}
end
mutable struct AddressOwner
    table::Dict{OwnerAddress, Int}
    storage::Vector{Int}
end
const ADDRESS_OWNERS = Dict{Ptr{Cvoid}, AddressOwner}()
function owner_address(owner::AddressOwner)
    address = pointer_from_objref(owner)
    ADDRESS_OWNERS[address] = owner
    return OwnerAddress(address)
end
Base.hash(k::OwnerAddress, h::UInt) = hash(objectid(ADDRESS_OWNERS[k.address].storage), h)
SpecializedDeepcopy.specialized_deepcopy_internal(k::OwnerAddress, copies) = owner_address(specialized_deepcopy_internal(ADDRESS_OWNERS[k.address], copies))

# PairKey equality observes aliases. SizeKey's hash observes a table's length.
mutable struct PairKey
    left::Vector{Int}
    table::Dict{PairKey, Any}
    right::Vector{Int}
end
Base.hash(k::PairKey, h::UInt) = hash(k.left === k.right, h)
Base.isequal(a::PairKey, b::PairKey) = (a.left === a.right) == (b.left === b.right)
struct SizeKey
    table::Dict{PairKey, Any}
    id::Int
end
Base.hash(k::SizeKey, h::UInt) = hash(length(k.table), hash(k.id, h))

struct LookupKey
    table::Dict{Any, Any}
    owner::Owner
end
Base.hash(k::LookupKey, h::UInt) = hash(k.table[k.owner], h)

# Place the dependent key before its owner in iteration order. Copying the
# owner changes its bucket from 4 to 2, making the old index miss reliably.
mutable struct LookupOwner end
const LOOKUP_OWNER = LookupOwner()
Base.hash(owner::LookupOwner, h::UInt) = h ⊻ UInt(owner === LOOKUP_OWNER ? 3 : 1)
struct SelfLookup
    table::Dict{Any, Int}
    owner::Union{LookupOwner, SelfLookup}
    with_default::Bool
end
function Base.hash(k::SelfLookup, h::UInt)
    value = k.with_default ? get(k.table, k.owner, 0) : k.table[k.owner]
    return h ⊻ UInt(value)
end

# In the copy, key 0 switches between slots before and after key 1 on every rebuild.
struct OrderKey
    id::Int
    table::Dict{OrderKey, Int}
end
const ORDER_TABLE = Dict{OrderKey, Int}()
const ORDER_CHECKS = Ref(0)
function Base.hash(k::OrderKey, ::UInt)
    (k.id != 0 || k.table === ORDER_TABLE) && return UInt(k.id)
    ORDER_CHECKS[] += 1
    return UInt(first(keys(k.table)).id == 0 ? 2 : 0)
end

# Keys of two tables whose equality reads the length of the other table, a cycle between the tables.
mutable struct PeerKey
    id::Int
    peer::Any
end
peer_class(k::PeerKey) = min(k.id, length(k.peer) + 1)
Base.hash(k::PeerKey, h::UInt) = hash(peer_class(k), h)
Base.isequal(a::PeerKey, b::PeerKey) = peer_class(a) == peer_class(b)

# Run code in a fresh Julia process with this test project and capture stdout.
run_isolated(code, flags = ``) =
    read(`$(Base.julia_cmd()) --startup-file=no $flags --project=$(Base.active_project()) -e $code`, String)

# Run code that can fail or crash in a fresh Julia process. Return whether the process succeeded,
# and its stdout. The stderr of a process that fails, such as a crash report, goes to the test log.
function run_outcome(code)
    output, errors = IOBuffer(), IOBuffer()
    command = `$(Base.julia_cmd()) --startup-file=no --project=$(Base.active_project()) -e $code`
    process = run(pipeline(ignorestatus(command); stdout = output, stderr = errors))
    finished = success(process)
    finished || print(stderr, "The child process ended with exit code $(process.exitcode) and signal $(process.termsignal).\n",
        String(take!(errors)))
    return finished, String(take!(output))
end

for name in names(@__MODULE__; all = true)
    (startswith(string(name), '#') || name in (:eval, :include, nameof(@__MODULE__))) && continue
    Core.eval(@__MODULE__, Expr(:export, name))
end

end
