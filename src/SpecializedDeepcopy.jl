module SpecializedDeepcopy

export specialized_deepcopy, specialized_deepcopy_internal, PointerCopyError

"""
    specialized_deepcopy(x[, copies::IdDict{Any,Any}])

Deep-copy `x`, preserving its type, aliases and cycles. Concrete field and element types and
small unions let the copier specialize calls for `juliac --trim=safe`. Custom methods and
inference limits can still require runtime dispatch.

To preserve sharing across roots, copy them together or reuse the same identity map.

```julia
weights = [1.0, 2.0]
a, b = specialized_deepcopy((weights, weights))
@assert a === b && a !== weights

copies = IdDict{Any,Any}()
c = specialized_deepcopy(weights, copies)
d = specialized_deepcopy((weights,), copies)
@assert d[1] === c
```

Each call repairs copied dictionaries whose keys changed during traversal. If the copied entries
cannot coexist or the tables fail to stabilize, it throws `ArgumentError`. Discard `copies` after
an exception because it may contain unfinished objects.

Raw pointers and weak references require an explicit copy method and otherwise raise
[`PointerCopyError`](@ref). See [`specialized_deepcopy_internal`](@ref) for custom methods and
the README for differences from `Base.deepcopy`.
"""
function specialized_deepcopy(x::T) where {T}
    _unchanged(T) && return x
    return specialized_deepcopy(x, IdDict{Any, Any}())
end
function specialized_deepcopy(x, copies::IdDict{Any, Any})
    y = _copy_value(x, copies)::typeof(x)
    _check_tables!(copies)
    return y
end

struct _NotFound end
const _NOT_FOUND = _NotFound()

"""
    specialized_deepcopy_internal(x, copies::IdDict{Any,Any})

Define a method for your type to customize [`specialized_deepcopy`](@ref). Start each copy with
`specialized_deepcopy`. This internal function is for recursion and does not finalize dictionaries.
The generic copier traverses fields directly and ignores custom `Base.deepcopy_internal` methods.

1. Return a value of the same type as `x`.
2. Recurse with `specialized_deepcopy_internal(value, copies)`, passing the same identity map.
   Never call `specialized_deepcopy` from a copy method. It could finalize unfinished dictionaries.
3. For mutable objects, return an existing `copies[x]` or register the new object in `copies[x]`
   before following a reference that can lead back to `x`.

Do not inspect unfinished copies retrieved from `copies`. Wait until the outermost
`specialized_deepcopy` returns before looking up keys in a copied `Dict` or testing membership
in a copied `Set`. Even without cycles, a copied key can have a new hash while still occupying
its original slot. A trim-safe method must avoid runtime dispatch.

Generic copying reuses `isbitstype` values that contain no raw pointers without calling custom methods.
Constructor-omitted inline fields without references can contain uninitialized bits. An unset
field reads as its declared type, or the first member of `Base.uniontypes` for an inline union.
For that type the copier preserves the bits or throws [`PointerCopyError`](@ref) if they can
contain an address. This also applies when the field is set. Other union members copy normally.

A method can share a lookup table across copies.

```julia
struct LookupTable
    values::Vector{Float64}
end
SpecializedDeepcopy.specialized_deepcopy_internal(x::LookupTable, copies) = x
```
"""
specialized_deepcopy_internal(x, copies) = _copy_by_fields(x, copies)

_copy_value(x::T, copies) where {T} = _plain(T) ? x : specialized_deepcopy_internal(x, copies)

# Limit inference by type-parameter depth. Linked-list length does not affect this bound.
const MAX_INFERRED_TYPE_DEPTH = 16

# Let inference follow recursive copies of bounded types under --trim.
function _copy_recursion_ends(method, callee_method, @nospecialize(sig), @nospecialize(earlier_sig))
    s = Base.unwrap_unionall(sig)
    s isa DataType && length(s.parameters) >= 2 || return false
    return _type_depth(s.parameters[2]) <= MAX_INFERRED_TYPE_DEPTH
end

function _type_depth(@nospecialize(t))
    t isa Union && return max(_type_depth(t.a), _type_depth(t.b))
    t isa UnionAll && return _type_depth(t.body)
    t isa DataType || return 0
    return 1 + maximum(_type_depth, t.parameters; init = 0)
end

# Attach to the method so precompilation preserves the hook.
for m in methods(_copy_value)
    m.recursion_relation = _copy_recursion_ends
end

"""
    PointerCopyError(type, field)

The default copier encountered a raw pointer (`Ptr`, `Cstring`, `Cwstring` or `Core.LLVMPtr`),
a field whose uninitialized bits can contain an address, or a `WeakRef`. The exception identifies
the enclosing type and field, or the value's type and `nothing` for a bare pointer or weak reference.

Define [`specialized_deepcopy_internal`](@ref) for the resource owner to share or duplicate it.
"""
struct PointerCopyError <: Exception
    type::Type
    field::Union{Symbol, Int, Nothing}
end

function Base.showerror(io::IO, e::PointerCopyError)
    print(io, "PointerCopyError: cannot copy ", e.type)
    if e.field === nothing
        if e.type === WeakRef
            print(io, ". A fieldwise copy would bypass weak-reference registration")
        else
            print(io, ". Copying the address does not retain its owner")
        end
    else
        print(io, " field `", e.field, "`")
        if isconcretetype(e.type)
            i = e.field isa Symbol ? Base.fieldindex(e.type, e.field, false) : e.field
            if 1 <= i <= fieldcount(e.type)
                print(io, " of type ", fieldtype(e.type, i))
                U = _unset_type(e.type, i)
                if U !== nothing && _holds_raw_pointer(U)
                    print(io, ". An unset field can look like ", U, " with an uninitialized address")
                end
            end
        end
    end
    print(io, ". Define SpecializedDeepcopy.specialized_deepcopy_internal for an enclosing type you own.")
end

const RawPointer = Union{Ptr, Core.LLVMPtr, Cstring, Cwstring}

# `Union{}` is a subtype of every type, but a field of that type never holds a value.
_is_raw_pointer(@nospecialize(T)) = T !== Union{} && T <: RawPointer

# The bits of a plain value are a complete copy of it.
_is_plain(@nospecialize(T)) = isbitstype(T) && !_holds_raw_pointer(T)
# An inline union can contain non-isbits structs with custom copy methods. Check each member.
function _identity_copied(@nospecialize(T))
    (_is_plain(T) || T === Symbol) && return true
    return T isa Union && all(_identity_copied, Base.uniontypes(T))
end
function _holds_raw_pointer(@nospecialize(T))
    # Type objects are shared, including the inline singleton Type{Union{}}.
    T <: Type && return false
    T isa Union && return any(_holds_raw_pointer, Base.uniontypes(T))
    return _is_raw_pointer(T) || any(_holds_raw_pointer, fieldtypes(T))
end

# Return the type an unset inline field reads as. A boxed field has a definedness flag.
# Julia zeroes the outer selector of an inline union but leaves the payload uninitialized.
function _unset_type(T::DataType, i::Int)
    i > fieldcount(T) - T.name.n_uninitialized || return nothing
    Base.DataTypeFieldDesc(T)[i].isptr && return nothing
    F = fieldtype(T, i)
    F isa Union && return first(Base.uniontypes(F))
    return Base.datatype_pointerfree(F) ? F : nothing
end

# Emit a literal Bool for each type so inference can resolve the branch.
@generated _plain(::Type{T}) where {T} = _is_plain(T)
@generated _unchanged(::Type{T}) where {T} = _identity_copied(T)

_may_be_undefined(T::DataType, i::Int, unset = _unset_type(T, i)) =
    i > fieldcount(T) - T.name.n_uninitialized && unset === nothing

_construct_expr(T::DataType, args) = T <: Tuple ? Expr(:tuple, args...) : Expr(:new, T, args...)

# Fieldless runtime types with variable-sized storage, such as SimpleVector, need dedicated copies.
function _has_hidden_contents(T::DataType)
    (fieldcount(T) == 0 && !isbitstype(T)) || return false
    try
        sizeof(T)
        return false
    catch
        return true
    end
end

# Bound the generated branches and calls for declared unions and tuples. Larger sets use an unsplit
# call, which can require runtime dispatch.
const MAX_SPLIT_TYPES = 16

# Enumerate up to MAX_SPLIT_TYPES concrete value types, or return nothing.
# Tuple covariance matters: a Tuple{Union{Missing, Int}} value has type Tuple{Missing} or Tuple{Int}.
function _concrete_types(@nospecialize(F))
    isconcretetype(F) && return Any[F]
    if F isa Union
        parts = map(_concrete_types, Base.uniontypes(F))
        any(isnothing, parts) && return nothing
        types = reduce(vcat, parts)
    elseif F isa DataType && F <: Tuple && !any(Base.isvarargtype, F.parameters)
        parts = map(_concrete_types, F.parameters)
        any(isnothing, parts) && return nothing
        count = 1
        for part in parts
            # The product is checked at each step, so it cannot overflow.
            count *= length(part)
            count <= MAX_SPLIT_TYPES || return nothing
        end
        types = vec(Any[Tuple{combination...} for combination in Iterators.product(parts...)])
    else
        return nothing
    end
    return length(types) <= MAX_SPLIT_TYPES ? types : nothing
end

# Runtime-allocated types whose layout cannot be reconstructed via `Expr(:new, ...)`.
@static if isdefined(Core, :GenericMemory)
    const _RuntimeOnlyStruct = Union{Core.OpaqueClosure, Core.GenericMemory, Core.GenericMemoryRef}
else
    const _RuntimeOnlyStruct = Core.OpaqueClosure
end

function _cannot_construct_by_fields(T::DataType)
    T <: _RuntimeOnlyStruct && return true
    @static if isdefined(Base, :datatype_hashiddenfields)
        Base.datatype_hashiddenfields(T) && return true
    end
    return false
end

# Preserve custom pointer methods. Add field context only to an unhandled bare pointer.
@inline function _copy_raw_pointer_field(v::P, copies, ::Type{T}, field::Union{Symbol, Int}) where {P <: RawPointer, T}
    try
        return specialized_deepcopy_internal(v, copies)::P
    catch e
        if e isa PointerCopyError
            err = e::PointerCopyError
            err.type === P && err.field === nothing && throw(PointerCopyError(T, field))
        end
        rethrow()
    end
end

# Emit the consumer (e.g. setfield!) inside each branch so Julia can use its concrete result type.
# Explicit branches keep recursive union copies resolvable under --trim.
function _copy_with_expr(use, v::Symbol, @nospecialize(F))
    _identity_copied(F) && return use(v)
    fn = GlobalRef(SpecializedDeepcopy, :_copy_value)
    isconcretetype(F) && return use(:($fn($v, copies)::$F))
    types = _concrete_types(F)
    if types === nothing
        # Boxed numbers and singletons are plain. Checking for them is cheaper than the dispatch.
        return :(isbits($v) && nfields($v) == 0 && !($v isa RawPointer) ? $(use(v)) : $(use(:($fn($v, copies)::typeof($v)))))
    end
    split = :(throw(TypeError(:specialized_deepcopy, "declared type", $F, $v)))
    for U in reverse(types)
        rhs = _identity_copied(U) ? v : :($fn($v, copies)::$U)
        split = :($v isa $U ? $(use(rhs)) : $split)
    end
    return split
end
_copy_expr(v::Symbol, @nospecialize(F)) = _copy_with_expr(identity, v, F)

# Never traverse possibly uninitialized bits. Other union members have valid payloads.
function _copy_field_with_expr(use, T::DataType, i::Int, v::Symbol, @nospecialize(F), @nospecialize(U))
    field = QuoteNode(fieldname(T, i))
    copy = if _is_raw_pointer(F)
        use(:($(GlobalRef(SpecializedDeepcopy, :_copy_raw_pointer_field))($v, copies, $T, $field)))
    else
        _copy_with_expr(use, v, F)
    end
    (U === nothing || _is_plain(U)) && return copy
    unset = _holds_raw_pointer(U) ? :(throw(PointerCopyError($T, $field))) : use(v)
    return U === F ? unset : :($v isa $U ? $unset : $copy)
end

_field_pointer_error(T::DataType, i::Int) = :(throw(PointerCopyError($T, $(QuoteNode(fieldname(T, i))))))

# Write fields directly, as Base.deepcopy does; constructors and their checks do not run.
function _copy_by_fields_expr(T::DataType)
    _is_raw_pointer(T) && return :(throw(PointerCopyError($T, nothing)))
    _is_plain(T) && return :x
    if _cannot_construct_by_fields(T) || _has_hidden_contents(T)
        for i in 1:fieldcount(T)
            _is_raw_pointer(fieldtype(T, i)) && return _field_pointer_error(T, i)
        end
        message = "$T has runtime-managed storage and requires a specialized_deepcopy_internal method"
        return :(throw(ArgumentError($message)))
    end
    ismutabletype(T) && return _mutable_copy_expr(T)
    # An immutable value whose fields are all reused is its own copy. Skip allocating an equal one.
    all(_identity_copied, fieldtypes(T)) && return :x
    return _immutable_copy_expr(T)
end

# An atomic field can only be read and written with an ordering.
_order(T::DataType, i::Int) = Base.isfieldatomic(T, i) ? (QuoteNode(:sequentially_consistent),) : ()

function _mutable_copy_expr(T::DataType)
    # n_uninitialized counts trailing fields that some constructor leaves unset.
    initialized = fieldcount(T) - T.name.n_uninitialized
    # The interpreter requires these arguments to new. Keep them for the recursive copy below.
    body = Expr(:block,
        :(cached = get(copies, x, _NOT_FOUND)),
        :(cached !== _NOT_FOUND && return cached::$T),
    )
    placeholders = Symbol[]
    for i in 1:initialized
        v = Symbol(:v, i)
        push!(body.args, :($v = getfield(x, $i, $(_order(T, i)...))))
        push!(placeholders, v)
    end
    push!(body.args,
        :(y = $(Expr(:new, T, placeholders...))),
        :(copies[x] = y),
    )
    for i in 1:fieldcount(T)
        F = fieldtype(T, i)
        # Required identity-copied fields already have their final values in y.
        (F === Union{} || (i <= initialized && _identity_copied(F))) && continue
        order = _order(T, i)
        v = Symbol(:v, i)
        U = _unset_type(T, i)
        # setfield! rejects const fields; use Base.deepcopy's runtime setter to initialize them.
        setter = if isconst(T, i)
            rhs -> :(ccall(:jl_set_nth_field, Cvoid, (Any, Csize_t, Any), y, $(i - 1), $rhs))
        else
            rhs -> :(setfield!(y, $i, $rhs, $(order...)))
        end
        step = if i <= initialized
            _copy_field_with_expr(setter, T, i, v, F, U)
        elseif U === F && _holds_raw_pointer(F)
            _field_pointer_error(T, i)
        else
            quote
                $v = getfield(x, $i, $(order...))
                $(_copy_field_with_expr(setter, T, i, v, F, U))
            end
        end
        if _may_be_undefined(T, i, U)
            step = :(if isdefined(x, $i, $(order...)); $step; end)
        end
        push!(body.args, step)
    end
    push!(body.args, :(return y))
    return body
end

function _immutable_copy_expr(T::DataType)
    body = Expr(:block)
    copied = Symbol[]
    for i in 1:fieldcount(T)
        F = fieldtype(T, i)
        # An uninhabited field ends the defined prefix. Avoid isdefined here: after another field's
        # definedness check, it can make Julia 1.13 inference fail.
        if F === Union{}
            push!(body.args, :(return $(_construct_expr(T, copied))))
            return body
        end
        U = _unset_type(T, i)
        if _may_be_undefined(T, i, U)
            # Like Base.deepcopy, reconstruct only the defined prefix.
            push!(body.args, :(isdefined(x, $i) || return $(_construct_expr(T, copied))))
        end
        if U === F && _holds_raw_pointer(F)
            push!(body.args, _field_pointer_error(T, i))
            return body
        end
        v, c = Symbol(:v, i), Symbol(:c, i)
        push!(body.args, :($v = getfield(x, $i)), :($c = $(_copy_field_with_expr(identity, T, i, v, F, U))))
        push!(copied, c)
    end
    push!(body.args, :(return $(_construct_expr(T, copied))))
    return body
end

@generated function _copy_by_fields(x::T, copies) where {T}
    return _copy_by_fields_expr(T)
end

include("base_types.jl")

if ccall(:jl_generating_output, Cint, ()) == 1
    let
        # Exercise the container types used in numerical and nonnumeric parameter buffers.
        samples = (
            Float64[1.0],
            Float32[1.0f0],
            Int[1],
            Bool[true],
            zeros(1, 1),
            String["a"],
            Symbol[:a],
            Union{Missing, Float64}[missing, 1.0],
            Union{Nothing, Vector{Float64}}[nothing, [1.0]],
            Tuple{Float64, Union{Missing, Float64}}[(0.0, missing), (1.0, 2.0)],
            BitVector([true, false]),
            Ref(1),
            Ref(1.0),
            Ref([1.0]),
            Core.Box(1),
            Threads.Atomic{Int}(1),
            Dict("a" => [1.0]),
            Dict(:a => [1.0]),
            Dict("a" => 1.0),
            Dict(:a => 1.0),
            Dict{String, Any}("a" => 1),
            Dict{Symbol, Any}(:a => 1),
            Dict{Vector{Int}, Vector{Float64}}([1] => [1.0]),
            IdDict{Any, Any}(),
            Set([:a]),
            Base.IdSet{Int}([1]),
            Base.IdSet{Symbol}([:a]),
            Core.svec(1, [1.0]),
            (a = [1.0], b = ([1], missing), c = Some{Union{Nothing, Vector{Float64}}}([1.0])),
            Any[1, "a", [1.0]],
            ReentrantLock(),
            Threads.Condition(),
        )
        for s in samples
            specialized_deepcopy(s)
        end
        # Also precompile the recursion-relation hook used during inference on user structs.
        _copy_recursion_ends(nothing, nothing, Tuple{typeof(_copy_value), Vector{Float64}, IdDict{Any, Any}}, Tuple{typeof(_copy_value), Int, IdDict{Any, Any}})
    end
end

end # module
