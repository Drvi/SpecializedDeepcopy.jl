# Explicit graph shapes and extension contracts for the fuzz runs. Random layouts rarely build these
# shapes, and Fuzz.check cannot judge every contract: a method can reset a cache, share a table or
# reject a pointer. Each case builds its value from an rng, so the stress runner varies sizes, values
# and sharing in each round, and the test suite runs fixed seeds. Each case copies its value in two
# root orders and with a repeated root. The trim probes do not load this file.
module FuzzCases

using ..Fuzz: Fuzz
using SpecializedDeepcopy: SpecializedDeepcopy, PointerCopyError, specialized_deepcopy
using FunctionWrappers: FunctionWrapper
using LinearAlgebra: cholesky, ldiv!
using PreallocationTools: DiffCache, get_tmp
using SharedArrays: SharedArray
using SparseArrays: SparseArrays, sparse

# The README's examples of caches that share a result table, and of a callable with state.
include(joinpath(@__DIR__, "examples", "result_cache.jl"))
include(joinpath(@__DIR__, "examples", "wrapped_mutable_callable.jl"))

# A SharedArray element that holds a raw pointer. The copy does not own the target, so the method
# gives it a null pointer.
struct Address
    pointer::Ptr{Cvoid}
end
SpecializedDeepcopy.specialized_deepcopy_internal(x::Address, copies) = Address(C_NULL)

# A SharedArray element whose custom copier follows a pointer back to its owning SharedArray.
struct SelfSharedAddress
    owner::Ptr{Cvoid}
end
const SELF_SHARED_OWNERS = Dict{Ptr{Cvoid}, Any}()
function SpecializedDeepcopy.specialized_deepcopy_internal(x::SelfSharedAddress, copies)
    owner = SELF_SHARED_OWNERS[x.owner]
    copied = SpecializedDeepcopy.specialized_deepcopy_internal(owner, copies)
    addr = pointer_from_objref(copied)
    SELF_SHARED_OWNERS[addr] = copied
    return SelfSharedAddress(addr)
end

# Inline pointer-containing struct, custom Memory{ClearedPtr} copier, and self-relocating pointer
# element for randomized spare-capacity, partial-slice, and cyclic-Memory cases.
struct WrappedCstr
    value::Union{Cstring, Int}
end
struct ClearedPtr
    address::Ptr{Cvoid}
end
@static if isdefined(Base, :Memory)
    function SpecializedDeepcopy.specialized_deepcopy_internal(x::Memory{ClearedPtr}, copies)
        haskey(copies, x) && return copies[x]::Memory{ClearedPtr}
        y = Memory{ClearedPtr}(undef, length(x))
        copies[x] = y
        fill!(y, ClearedPtr(C_NULL))
        return y
    end
end
struct MemSelfPtr
    owner::Ptr{Cvoid}
end
const MEM_SELF_OWNERS = Dict{Ptr{Cvoid}, Any}()
function SpecializedDeepcopy.specialized_deepcopy_internal(x::MemSelfPtr, copies)
    owner = get(MEM_SELF_OWNERS, x.owner, nothing)
    owner === nothing && return MemSelfPtr(C_NULL)
    copied = SpecializedDeepcopy.specialized_deepcopy_internal(owner, copies)
    addr = pointer_from_objref(copied)
    MEM_SELF_OWNERS[addr] = copied
    return MemSelfPtr(addr)
end

# A mutable node for randomized SimpleVector cycles.
mutable struct SvecHolder
    sv::Core.SimpleVector
end

# Counting inline callable for randomized FunctionWrapper (ref, fw) cycle checks.
const INLINE_COUNT = Ref(0)
struct CountingInlineCallable
    box::Vector{Any}
    gain::Int
end
(c::CountingInlineCallable)(n::Int) = c.gain * n
function SpecializedDeepcopy.specialized_deepcopy_internal(c::CountingInlineCallable, copies)
    INLINE_COUNT[] += 1
    return CountingInlineCallable(SpecializedDeepcopy.specialized_deepcopy_internal(c.box, copies), c.gain)
end

"""
    Case(name, run)

An explicit case. `run()` copies the value of the case and returns its failed checks as strings.
"""
struct Case
    name::String
    run::Function
end

note!(reports, stage, message) = (message === nothing || push!(reports, string(stage, ": ", message)); nothing)

# Copy `value`, and copy the copy. Check both copies with Fuzz.check when `check` is true, and with
# `contract(original, copied)`, which returns a message for a failed check. With `base`, check a copy
# that Base.deepcopy makes too. Return the first copy.
function checked!(reports, value; base = true, check = true, contract = (x, y) -> nothing)
    copied = specialized_deepcopy(value)
    again = specialized_deepcopy(copied)
    for (stage, x, y) in (("copy", value, copied), ("copy of the copy", copied, again))
        check && note!(reports, stage, Fuzz.check(x, y))
        note!(reports, stage, contract(x, y))
    end
    if base
        b = deepcopy(value)
        check && note!(reports, "Base.deepcopy", Fuzz.check(value, b; bits_fields = false))
        note!(reports, "Base.deepcopy", contract(value, b))
    end
    return copied
end

name(rng) = String(rand(rng, 'a':'z', rand(rng, 0:3)))

# Keys in one table that refers to them. Each LoopKey hashes by the identity of its owner, which the
# copy sets after the copied table receives the key. The two AliasKeys compare equal for a moment of
# the copy that starts from the key with one vector. Base.deepcopy reads unset fields and crashes.
function cyclic_keys(rng)
    table = Dict{Fuzz.LoopKey, Int}()
    loop_keys = Fuzz.LoopKey[]
    for i in 1:rand(rng, 1:5)
        owner = i > 1 && rand(rng, Bool) ? loop_keys[1].owner : rand(rng, Int, rand(rng, 0:2))
        push!(loop_keys, Fuzz.LoopKey(i, table, owner))
        table[loop_keys[i]] = i
    end
    aliases = Dict{Fuzz.AliasKey, Int}()
    vector = rand(rng, Int, rand(rng, 0:2))
    alias_keys = [Fuzz.AliasKey(1, vector, aliases, vector), Fuzz.AliasKey(2, rand(rng, Int, 1), aliases, rand(rng, Int, 1))]
    for (i, k) in pairs(alias_keys)
        aliases[k] = i
    end
    return Case("cyclic keys", function ()
        reports = String[]
        for value in ((loop_keys..., table), (table, loop_keys...), (loop_keys[1], table, loop_keys[1]),
                (alias_keys..., aliases), (aliases, alias_keys...))
            checked!(reports, value; base = false)
        end
        return reports
    end)
end

# Keys that hash by their contents, with owners that values and another root share.
function shared_owners(rng)
    owners = [rand(rng, Int, rand(rng, 0:2)) for _ in 1:rand(rng, 1:3)]
    table = Dict{Fuzz.ContentKey, Any}()
    for i in 1:rand(rng, 1:5)
        owner = rand(rng, owners)
        table[Fuzz.ContentKey(i, owner)] = rand(rng, Bool) ? owner : (owner, i)
    end
    return Case("keys that share owners with values and roots", function ()
        reports = String[]
        for value in ((table, owners), (owners, table), (table, table))
            checked!(reports, value)
        end
        return reports
    end)
end

# Tuple and named tuple keys whose copy method changes them, also with a Union key type. Some
# entries share their value vector.
function tagged_keys(rng)
    n = rand(rng, 1:5)
    vectors = [[i] for i in 1:n]
    value_of(i) = rand(rng, Bool) ? vectors[1] : vectors[i]
    tuples = Dict{Fuzz.TaggedKey, Vector{Int}}()
    named = Dict{Fuzz.NamedKey, Vector{Int}}()
    optional = Dict{Union{Nothing, Fuzz.TaggedKey}, Vector{Int}}(nothing => vectors[1])
    for i in 1:n
        tuples[(Fuzz.Tag(i), name(rng))] = value_of(i)
        named[(tag = Fuzz.Tag(i), name = name(rng))] = value_of(i)
        optional[(Fuzz.Tag(i), name(rng))] = value_of(i)
    end
    return Case("tuple keys with copy methods", function ()
        reports = String[]
        for value in ((tuples, named, optional, vectors), (vectors, optional, named, tuples), (tuples, tuples))
            checked!(reports, value)
        end
        return reports
    end)
end

# Keys that hash by identity, in tables and sets, and as values and roots.
function identity_keys(rng)
    members = [Fuzz.IdentityKey(i) for i in 1:rand(rng, 1:5)]
    ids = IdDict{Fuzz.IdentityKey, Int}(k => k.id for k in members)
    table = Dict{Fuzz.IdentityKey, Fuzz.IdentityKey}(k => rand(rng, members) for k in members)
    set = Set(members)
    idset = Base.IdSet{Fuzz.IdentityKey}(members)
    return Case("identity keys in tables and sets", function ()
        reports = String[]
        for value in ((ids, table, set, members), (members, set, table, ids), (table, table))
            checked!(reports, value)
        end
        # From Julia 1.11, Base.deepcopy keeps stale objectids in a copied IdSet; see the README.
        for value in ((idset, members), (members, idset))
            checked!(reports, value; base = VERSION < v"1.11")
        end
        return reports
    end)
end

# Two caches that share one result table. The method of ResultCache starts an empty table, so
# Fuzz.check and Base.deepcopy, which keep the results, do not apply.
function shared_result_tables(rng)
    models = [Model(i) for i in 1:rand(rng, 1:3)]
    results = WeakKeyDict{Model, Vector{Float64}}(m => rand(rng, 2) for m in models)
    caches = (ResultCache(results), ResultCache(results))
    function one_empty_table(x, y)
        tables = [c.results for c in y]
        all(t -> t === tables[1], tables) && isempty(tables[1]) && tables[1] !== x[1].results && return nothing
        return "the copied caches do not share one new, empty table"
    end
    return Case("caches that share a result table", function ()
        reports = String[]
        # The models keep the entries of the weak table alive.
        GC.@preserve models for value in ((caches..., caches[1]), (caches[2], caches[1], caches[2]))
            checked!(reports, value; base = false, check = false, contract = one_empty_table)
        end
        return reports
    end)
end

# A DiffCache with a workspace from get_tmp. Each workspace container gets one copy: a new, empty
# container, unless the copy reaches the container before a cache that holds it.
function diff_caches(rng)
    n = rand(rng, 1:4)
    cache = DiffCache(rand(rng, n))
    get_tmp(cache, 1.0im) .= 1.0im
    workspaces(c) = getfield(c, 3)
    function one_empty_container(x, y)
        workspaces(y[1]) === workspaces(y[2]) && isempty(workspaces(y[1])) || return "the copied caches do not share one empty workspace container"
        y[1].du == x[1].du && y[1].du !== x[1].du || return "the data of the cache was not copied"
        size(get_tmp(y[1], 1.0im)) == size(y[1].du) || return "the copy did not allocate its own workspace"
        return nothing
    end
    function container_first(x, y)
        workspaces(y[2]) === y[1] && length(y[1]) == length(x[1]) && y[1] !== x[1] && return nothing
        return "the cache did not get the copy of its container, with its entries"
    end
    return Case("DiffCache workspaces", function ()
        reports = String[]
        checked!(reports, (cache, cache); base = false, check = false, contract = one_empty_container)
        checked!(reports, (workspaces(cache), cache); base = false, check = false, contract = container_first)
        return reports
    end)
end

# SharedArrays on this process only. Numbers get a new segment, raw pointers raise PointerCopyError,
# and an element type with a method gets the method's value.
function shared_arrays(rng)
    n = rand(rng, 1:4)
    numbers = SharedArray{Float64}(n; pids = [1])
    numbers .= rand(rng, n)
    addresses = SharedArray{Address}(n; pids = [1])
    fill!(addresses, Address(Ptr{Cvoid}(UInt(rand(rng, 1:1000) * 16))))
    # Write to the copy, check the original, and restore the copy for the next comparison.
    function independent(x, y)
        y[1] === y[2] && y[1] == x[1] && y[1].id != x[1].id || return "the copy is not one new SharedArray with the same numbers"
        before = x[1][1]
        y[1][1] = before + 1.0
        unchanged = x[1][1] == before
        y[1][1] = before
        return unchanged ? nothing : "a write to the copy changed the original"
    end
    nulled(x, y) = all(a -> a.pointer == C_NULL, y[1]) && y[1] === y[2] ? nothing : "the method of the element type did not run"
    return Case("SharedArray elements", function ()
        reports = String[]
        checked!(reports, (numbers, numbers); check = false, contract = independent)
        checked!(reports, (addresses, addresses); base = false, check = false, contract = nulled)
        storage = rand(rng, 2)
        GC.@preserve storage begin
            pointers = SharedArray{Ptr{Float64}}(1; pids = [1])
            pointers[1] = pointer(storage)
            ptr_copies = IdDict{Any, Any}()
            try
                specialized_deepcopy(pointers, ptr_copies)
                push!(reports, "copy: a SharedArray of raw pointers was copied")
            catch e
                e isa PointerCopyError || rethrow()
                haskey(ptr_copies, pointers) && push!(reports, "copy: failed SharedArray registered itself in copies")
            end
        end
        # Self-referential custom element copier must find the registered SharedArray copy.
        self_sa = SharedArray{SelfSharedAddress}(n; pids = [1])
        self_addr = pointer_from_objref(self_sa)
        SELF_SHARED_OWNERS[self_addr] = self_sa
        fill!(self_sa, SelfSharedAddress(self_addr))
        copied_sa = specialized_deepcopy(self_sa)
        expected_addr = pointer_from_objref(copied_sa)
        if copied_sa.id == self_sa.id || !all(a -> a.owner == expected_addr, copied_sa)
            push!(reports, "copy: self-referential SharedArray element did not relocate to copied SharedArray")
        end
        delete!(SELF_SHARED_OWNERS, self_addr)
        delete!(SELF_SHARED_OWNERS, expected_addr)
        return reports
    end)
end

# A callable with state, called or not before the copy. Calls on one copy change only its state.
function stateful_wrappers(rng)
    gain = CountingGain(rand(rng, 1:5), 0)
    wrapper = FunctionWrapper{Real, Tuple{Real}}(gain)
    rand(rng, Bool) && wrapper(1.0)
    return Case("callable with state in a FunctionWrapper", function ()
        reports = String[]
        checked!(reports, (wrapper, wrapper))
        calls = gain.calls
        first_copy, second_copy = specialized_deepcopy(wrapper), specialized_deepcopy(wrapper)
        GC.gc()
        first_copy(1.0) == gain.k || push!(reports, "call: the copy gives a wrong result")
        first_copy(1.0)
        counts = (gain.calls, first_copy.obj[].calls, second_copy.obj[].calls)
        counts == (calls, calls + 2, calls) || push!(reports, "call: the counts of the original and the copies are $counts, not $((calls, calls + 2, calls))")
        return reports
    end)
end

# A CHOLMOD workspace with buffers from a solve: both implementations give a repeated workspace one
# new, empty copy, which solves with buffers of its own.
function cholmod_workspaces(rng)
    a = rand(rng, 0.1:0.1:1.0)
    matrix = sparse([4.0 a; a 3.0])
    factor = cholesky(matrix)
    rhs = rand(rng, 2)
    workspace = SparseArrays.CHOLMOD.CholmodWS(factor)
    ldiv!(zeros(2), factor, rhs; workspace)
    buffers(w) = (w.Y[], w.E[])
    function fresh(x, y)
        y[1] === y[2] && y[1] !== x[1] && all(==(C_NULL), buffers(y[1])) || return "the copy is not one new, empty workspace"
        solution = zeros(2)
        ldiv!(solution, factor, rhs; workspace = y[1])
        solution ≈ matrix \ rhs || return "a solve with the copy gives a wrong result"
        all(((o, c),) -> o == C_NULL || c != o, zip(buffers(x[1]), buffers(y[1]))) || return "the copy uses the buffers of the original"
        return nothing
    end
    return Case("CHOLMOD workspace", function ()
        reports = String[]
        checked!(reports, (workspace, workspace); check = false, contract = fresh)
        return reports
    end)
end

# Randomized pointer-union Array spare capacity, popped slots, ordered/shuffled slices,
# custom Memory{ClearedPtr} copiers, and cyclic element copiers back to backing Memory.
function pointer_array_slices(rng)
    n = rand(rng, 2:8)
    addr = Ptr{Cvoid}(UInt(rand(rng, 1:1000) * 16))
    return Case("pointer array spare capacity and slices", function ()
        reports = String[]
        # push!/pop! on Union{Cstring, Int}, Union{Ptr{Cvoid}, UInt8}, WrappedCstr
        for (U, mk, ptr_val) in (
                (Union{Cstring, Int}, i -> i, reinterpret(Cstring, C_NULL)),
                (Union{Ptr{Cvoid}, UInt8}, i -> UInt8(i), addr),
                (WrappedCstr, i -> WrappedCstr(i), WrappedCstr(reinterpret(Cstring, C_NULL))))
            v = U[]
            for i in 1:n
                push!(v, mk(i))
            end
            push!(v, ptr_val)
            try
                specialized_deepcopy(v)
                push!(reports, "copy: live pointer in $U vector was copied")
            catch e
                e isa PointerCopyError || rethrow()
            end
            pop!(v)
            c = specialized_deepcopy(v)
            c == v && c !== v || push!(reports, "copy: popped $U vector did not match original")
            c2 = specialized_deepcopy(c)
            c2 == v && c2 !== c || push!(reports, "copy of the copy: popped $U vector did not match")
        end
        @static if isdefined(Base, :Memory)
            # Random permutation of 1-element slices over a shared Memory{Union{Cstring, Int}}.
            mem = Memory{Union{Cstring, Int}}(undef, n)
            for i in 1:n
                mem[i] = i
            end
            perm = sortperm([rand(rng) for _ in 1:n])
            slices = [Base.wrap(Array, memoryref(mem, i), (1,)) for i in perm]
            copies = IdDict{Any, Any}()
            copied_slices = specialized_deepcopy(slices, copies)
            shared_mem = copied_slices[1].ref.mem
            if shared_mem === mem || !all(k -> copied_slices[k].ref.mem === shared_mem && copied_slices[k][1] == perm[k], 1:n)
                push!(reports, "copy: shuffled slices did not preserve shared Memory and values")
            end
            slots = get(copies, SpecializedDeepcopy._COPIED_SLOTS, nothing)
            slots !== nothing && !isempty(slots.masks) && push!(reports, "copy: completed slice mask was not cleared")
            # Hidden pointer slot: visible-only succeeds, (visible, mem) rejects.
            hidden_mem = Memory{Union{Cstring, Int}}(undef, n)
            for i in 1:(n - 1)
                hidden_mem[i] = i
            end
            hidden_mem[n] = reinterpret(Cstring, C_NULL)
            vis = Base.wrap(Array, memoryref(hidden_mem, 1), (n - 1,))
            specialized_deepcopy(vis) == Union{Cstring, Int}[1:(n - 1)...] || push!(reports, "copy: visible prefix failed")
            for pair in ((vis, hidden_mem), (hidden_mem, vis))
                try
                    specialized_deepcopy(pair)
                    push!(reports, "copy: hidden pointer reachable via Memory was copied")
                catch e
                    e isa PointerCopyError || rethrow()
                end
            end
            # Custom Memory{ClearedPtr} copier runs for both exact-capacity and push! spare-capacity vectors.
            exact = [ClearedPtr(addr) for _ in 1:n]
            pushed = ClearedPtr[]
            for _ in 1:n
                push!(pushed, ClearedPtr(addr))
            end
            for vec in (exact, pushed)
                c = specialized_deepcopy(vec)
                all(p -> p.address == C_NULL, c) || push!(reports, "copy: custom Memory{ClearedPtr} copier did not run")
            end
            # Partial view over Memory{MemSelfPtr} whose element copier follows pointer back to Memory.
            reloc = Memory{MemSelfPtr}(undef, n)
            reloc_addr = pointer_from_objref(reloc)
            MEM_SELF_OWNERS[reloc_addr] = reloc
            for i in 1:n
                reloc[i] = isodd(i) ? MemSelfPtr(reloc_addr) : MemSelfPtr(C_NULL)
            end
            view_len = rand(rng, 1:(n - 1))
            part = Base.wrap(Array, memoryref(reloc, 1), (view_len,))
            copied_part = specialized_deepcopy(part)
            copied_addr = pointer_from_objref(copied_part.ref.mem)
            if copied_part.ref.mem === reloc || !all(i -> copied_part[i].owner == (isodd(i) ? copied_addr : C_NULL), 1:view_len)
                push!(reports, "copy: self-relocating Memory{MemSelfPtr} partial view failed")
            end
            delete!(MEM_SELF_OWNERS, reloc_addr)
            delete!(MEM_SELF_OWNERS, copied_addr)
        end
        return reports
    end)
end

# Cycles through Core.SimpleVector paired with Bumped elements, plus the empty Core.svec() singleton.
function simplevector_cycles(rng)
    n = rand(rng, 1:4)
    pos = rand(rng, 1:(n + 1))
    return Case("SimpleVector cycles", function ()
        reports = String[]
        node = SvecHolder(Core.svec())
        elems = Any[Fuzz.Bumped(rand(rng, 1:50)) for _ in 1:n]
        insert!(elems, pos, node)
        sv = Core.svec(elems...)
        node.sv = sv
        for root in (sv, (sv, node), (node, sv))
            copied = specialized_deepcopy(root)
            c_sv = root isa Core.SimpleVector ? copied : (root[1] isa Core.SimpleVector ? copied[1] : copied[2])
            c_node = c_sv[pos]
            c_node !== node && c_node.sv === c_sv || push!(reports, "copy: SimpleVector cycle identity was not preserved")
            for i in 1:length(sv)
                i == pos && continue
                c_sv[i] === Fuzz.bumped(sv[i]) || push!(reports, "copy: Bumped element $i in SimpleVector did not copy once")
            end
        end
        empty_copies = IdDict{Any, Any}()
        specialized_deepcopy(Core.svec(), empty_copies) === Core.svec() && isempty(empty_copies) ||
            push!(reports, "copy: Core.svec() was not returned directly")
        return reports
    end)
end

# Inline callable holding a reference back to its FunctionWrapper, tested in all root orders.
function inline_wrapper_cycles(rng)
    gain = rand(rng, 1:9)
    return Case("inline callable FunctionWrapper cycles", function ()
        reports = String[]
        box = Any[nothing]
        fw = FunctionWrapper{Int, Tuple{Int}}(CountingInlineCallable(box, gain))
        box[1] = fw
        ref = fw.obj
        for value in ((ref, fw), (fw, ref), (box, ref, fw))
            INLINE_COUNT[] = 0
            copied = specialized_deepcopy(value)
            c_fw = copied[findfirst(v -> v === fw, value)]
            c_ref = copied[findfirst(v -> v === ref, value)]
            INLINE_COUNT[] == 1 || push!(reports, "copy: inline callable was copied $(INLINE_COUNT[]) times instead of 1")
            c_fw.obj === c_ref && c_ref[].box[1] === c_fw || push!(reports, "copy: inline wrapper cycle aliases broke")
            GC.gc()
            c_fw(3) == 3 * gain || push!(reports, "call: copied inline wrapper returned wrong result after GC")
        end
        return reports
    end)
end

# Non-isbits inline structs with custom copy methods inside Unions, including Base.IdSet on 1.11+.
function union_custom_methods(rng)
    n = rand(rng, 1:5)
    vals = Union{Nothing, Fuzz.Bumped}[rand(rng, Bool) ? nothing : Fuzz.Bumped(i) for i in 1:n]
    push!(vals, Fuzz.Bumped(n + 1))
    expected_set(xs) = Base.IdSet{Union{Nothing, Fuzz.Bumped}}(x === nothing ? nothing : Fuzz.bumped(x) for x in xs)
    function bumped_set_ok(orig, copied)
        s_orig, v_orig = orig
        s_copy, v_copy = copied
        s_copy !== s_orig && s_copy == expected_set(s_orig) && all(m -> m in s_copy, s_copy) ||
            return "IdSet{Union{Nothing, Bumped}} members were not bumped or indexed properly"
        Fuzz.check(v_orig, v_copy)
    end
    return Case("inline Union custom copy methods", function ()
        reports = String[]
        v = Union{Nothing, Fuzz.Bumped}[]
        for x in vals
            push!(v, x)
        end
        d = Dict{Int, Union{Nothing, Fuzz.Bumped}}(i => vals[i] for i in eachindex(vals))
        s = Base.IdSet{Union{Nothing, Fuzz.Bumped}}(vals)
        checked!(reports, (v, d))
        checked!(reports, (s, v); base = false, check = false, contract = bumped_set_ok)
        return reports
    end)
end

"""
    cases(rng) -> Vector{Case}

The explicit cases, with values from `rng`.
"""
function cases(rng)
    all_cases = Case[cyclic_keys(rng), shared_owners(rng), tagged_keys(rng), identity_keys(rng),
        shared_result_tables(rng), diff_caches(rng), shared_arrays(rng), stateful_wrappers(rng),
        pointer_array_slices(rng), simplevector_cycles(rng), inline_wrapper_cycles(rng), union_custom_methods(rng)]
    isdefined(SparseArrays.CHOLMOD, :CholmodWS) && push!(all_cases, cholmod_workspaces(rng))
    return all_cases
end

end # module
