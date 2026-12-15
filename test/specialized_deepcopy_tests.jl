@testitem "method table" begin
    using FunctionWrappers: FunctionWrapper
    using PreallocationTools: DiffCache
    using SharedArrays: SharedArray
    using SparseArrays: SparseArrays

    @test isempty(Test.detect_ambiguities(SpecializedDeepcopy))
end

@testitem "aliases and cycles" begin
    using TypesSetup

    owner = Owner(0.0)
    buffer = [owner, owner]
    numeric = [1.0, 2.0]
    a, b, c, d = specialized_deepcopy((buffer, buffer, [owner], [numeric, numeric]))
    @test a === b !== buffer
    @test a[1] === a[2] === c[1] !== owner
    @test d[1] === d[2] !== numeric
    @test d[1] == numeric
    a[1].id = 1.0
    d[1][1] = 3.0
    @test owner.id == 0.0 && numeric == [1.0, 2.0]
    fresh = specialized_deepcopy(buffer)
    @test fresh[1].id == 0.0 && fresh[1] !== a[1]

    node = Node("loop", nothing)
    node.next = node
    copied = specialized_deepcopy(node)
    @test copied !== node && copied.next === copied && copied.label == "loop"

    cyclic = Any[]
    push!(cyclic, cyclic)
    copied = specialized_deepcopy(cyclic)
    @test copied !== cyclic && copied[1] === copied

    group = Group(Group[])
    push!(group.members, group)
    copied = specialized_deepcopy(group)
    @test copied !== group && only(copied.members) === copied

    # Calls that share `copies` share their copies.
    copies = IdDict{Any, Any}()
    inputs = specialized_deepcopy(buffer, copies)
    outputs = specialized_deepcopy((buffer, [owner]), copies)
    @test outputs[1] === inputs !== buffer && outputs[2][1] === inputs[1] !== owner
    @test copies[owner] === inputs[1]
    # `copies` reserves room from the entries that a copy adds, not from the number of elements,
    # so copies of shared values keep its table small.
    shared_copies = IdDict{Any, Any}()
    specialized_deepcopy(fill(Owner(1.0), 10_000), shared_copies)
    @test length(shared_copies) <= 3 && length(shared_copies.ht) <= 64
    first_owners, second_owners = [Owner(1.0) for _ in 1:100], [Owner(2.0) for _ in 1:100]
    alternating_copies = IdDict{Any, Any}()
    specialized_deepcopy([isodd(i) ? first_owners : second_owners for i in 1:10_000], alternating_copies)
    @test length(alternating_copies.ht) <= 8192
    dict_copies = IdDict{Any, Any}()
    specialized_deepcopy(Dict(i => first_owners for i in 1:10_000), dict_copies)
    @test length(dict_copies.ht) <= 8192
    # Neither a single outlier nor a dense prefix should size the memo for an empty tail.
    function padded(n, filled)
        v = Vector{Any}(nothing, n)
        for (i, x) in filled
            v[i] = x
        end
        return v
    end
    outlier_copies = IdDict{Any, Any}()
    specialized_deepcopy(padded(50_000, [70 => [Owner(i) for i in 1:10_000]]), outlier_copies)
    @test length(outlier_copies.ht) <= 2^16
    front_copies = IdDict{Any, Any}()
    specialized_deepcopy(padded(50_000, [i => [Owner(j) for j in 1:100] for i in 1:200]), front_copies)
    @test length(front_copies.ht) <= 2^17
    dense_prefix = Any[Ref.(1:6) for _ in 1:128]
    for v in (sizehint!(copy(dense_prefix), 100_000), vcat(dense_prefix, fill(nothing, 99_872)))
        memo = IdDict{Any, Any}()
        copied = specialized_deepcopy(v, memo)
        @test length(copied) == length(v) && copied[128][6][] == 6
        @test length(memo.ht) <= 2^14
    end
    # A reservation too large for the arithmetic is skipped, not wrapped around.
    huge_copies = IdDict{Any, Any}(Owner(i) => i for i in 1:128)
    slots = length(huge_copies.ht)
    SpecializedDeepcopy._reserve_rest!(huge_copies, 0, 64, typemax(Int) ÷ 2, 64)
    @test length(huge_copies.ht) == slots
end

@testitem "undefined fields and elements" begin
    using TypesSetup

    lazy = specialized_deepcopy(Lazy(1))
    @test lazy.id == 1 && !isdefined(lazy, :cache)
    @test !isdefined(specialized_deepcopy(Prefix(1)), :first)
    partial = specialized_deepcopy(Prefix(1, [2.0]))
    @test partial.first == [2.0] && !isdefined(partial, :second)
    full = Prefix(1, [2.0], [3.0])
    copied = specialized_deepcopy(full)
    @test copied.second == [3.0] && copied.second !== full.second
    @test !isdefined(specialized_deepcopy(LateTuple()), :parts)
    late = LateTuple((1, [2.0]))
    copied = specialized_deepcopy(late)
    @test copied.parts == late.parts && copied.parts[2] !== late.parts[2]
    @test !isdefined(specialized_deepcopy(Never()), :value)
    @test !isdefined(specialized_deepcopy(MutableNever()), :value)

    holes = Vector{Owner}(undef, 2)
    holes[1] = Owner(1.0)
    copied = specialized_deepcopy(holes)
    @test copied[1].id == 1.0 && copied[1] !== holes[1] && !isassigned(copied, 2)
    @test !isdefined(specialized_deepcopy(Core.Box()), :contents)
end

@testitem "exact types" begin
    using TypesSetup

    # Like HVACComponents' refrigerant data: declared field types are abstract, values are concrete.
    Data = NamedTuple{(:name, :PMin, :PVector), Tuple{String, AbstractFloat, AbstractVector{<:AbstractFloat}}}
    medium = Record(Data(("R32", 1.0f0, Float32[1, 2])))
    copied = specialized_deepcopy(medium)
    @test typeof(copied) === typeof(medium)
    @test copied.value.PVector == medium.value.PVector && copied.value.PVector !== medium.value.PVector

    @test typeof(specialized_deepcopy(Record{Real}(1.0))) === Record{Real}

    optional = Union{Nothing, Owner}[nothing, Owner(1.0)]
    copied = specialized_deepcopy(optional)
    @test typeof(copied) === typeof(optional) && copied[1] === nothing && copied[2].id == 1.0
end

@testitem "const and atomic fields" begin
    using TypesSetup

    owner = Owner(1.0)
    counter = Counter("hits", owner, 3)
    copied = specialized_deepcopy(counter)
    @test copied.name == "hits" && copied.owner !== owner && copied.owner.id == 1.0
    @test (@atomic copied.count) == 3
    @atomic copied.count += 1
    @test (@atomic counter.count) == 3
end

@testitem "arrays" begin
    using TypesSetup, SpecializedDeepcopySetup
    using OffsetArrays: OffsetArray

    matrix = reshape(collect(1.0:6.0), 2, 3)
    copied = specialized_deepcopy(matrix)
    @test copied == matrix && copied !== matrix

    bits = BitVector([true, false])
    copied, again = specialized_deepcopy((bits, bits))
    @test copied === again !== bits && copied == bits
    copied[1] = false
    @test bits[1]

    # Match Base's reshape sharing: separate buffers on 1.10, shared Memory from 1.11.
    shared = isdefined(Base, :Memory)
    flat = collect(1.0:4.0)
    square = reshape(flat, 2, 2)
    same_shape = reshape(square, 4)
    copied_flat, copied_square, copied_same_shape = specialized_deepcopy((flat, square, same_shape))
    base_flat, base_square, base_same_shape = deepcopy((flat, square, same_shape))
    copied_flat[1] = 10.0
    base_flat[1] = 10.0
    @test flat[1] == 1.0 && copied_same_shape !== copied_flat
    @test (copied_square[1, 1] == 10.0) == (base_square[1, 1] == 10.0) == shared
    @test (copied_same_shape[1] == 10.0) == (base_same_shape[1] == 10.0) == shared

    # From 1.12 a reshape also retains the original Memory when the vector has spare capacity.
    @static if VERSION >= v"1.12-"
        T = Some{Union{Nothing, Int}}
        values = T[T(1), T(2), T(3)]
        pop!(values)
        vector, grid = specialized_deepcopy((values, reshape(values, 1, 2)))
        vector[1] = T(9)
        @test grid[1, 1] === T(9) && values[1] === T(1)

        # A push within capacity leaves the reshape sharing a shorter range.
        values = sizehint!(T[T(i) for i in 1:4], 8)
        grid = reshape(values, 2, 2)
        push!(values, T(5))
        @test values.ref.mem === grid.ref.mem
        for roots in ((values, grid), (grid, values))
            a, b = specialized_deepcopy(roots)
            @test a == roots[1] && b == roots[2]
            a[1] = T(9)
            @test b[1] === T(9) && values[1] === T(1)
        end

        # A later copy must preserve writes into the copied vector's spare capacity.
        pop!(values)
        pop!(values)
        memo = IdDict{Any, Any}()
        vector = specialized_deepcopy(values, memo)
        push!(vector, T(9))
        copied_grid = specialized_deepcopy(grid, memo)
        @test vector[4] === copied_grid[4] === T(9) && grid[4] === T(4)
    end

    grows(v) = try
        push!(v, 0.0)
        true
    catch
        false
    end
    @test grows(copied_flat) == grows(base_flat)
    owners = [Owner(1.0), Owner(2.0)]
    copied_grid, copied_owners = specialized_deepcopy((reshape(owners, 1, 2), owners))
    copied_owners[2] = Owner(5.0)
    @test copied_grid[1, 1] === copied_owners[1] !== owners[1]
    @test (copied_grid[1, 2] === copied_owners[2]) == shared

    owners = [Owner(1.0), Owner(2.0)]
    copied_owners, copied_view = specialized_deepcopy((owners, view(owners, 2:2)))
    @test copied_view[1] === copied_owners[2] !== owners[2]

    shifted = OffsetArray([Owner(1.0), Owner(2.0)], -1)
    copied = specialized_deepcopy(shifted)
    @test axes(copied) == axes(shifted)
    @test copied[0].id == 1.0 && copied[0] !== shifted[0]

    # popfirst! moves the start of the vector inside its storage.
    moved = [Owner(1.0), Owner(2.0), Owner(3.0)]
    popfirst!(moved)
    copied = specialized_deepcopy(moved)
    @test length(copied) == 2 && copied[1].id == 2.0 && copied[1] !== moved[1]

    zero_dimensional = fill(Owner(1.0))
    @test specialized_deepcopy(zero_dimensional)[].id == 1.0
    zero_plain = fill(3.0)
    copied_zero, again_zero = specialized_deepcopy((zero_plain, zero_plain))
    @test copied_zero === again_zero !== zero_plain && copied_zero[] == 3.0
    copied_zero[] = 4.0
    @test zero_plain[] == 3.0
    @static if isdefined(Base, :Memory)
        # A custom or memoized buffer still has to cover the source dimensions at its offset.
        mem = Memory{Int}(undef, 4)
        for (offset, dims, capacity) in ((1, (4,), 3), (3, (2,), 3), (1, (), 0))
            array = Base.wrap(Array, memoryref(mem, offset), dims)
            short = Memory{Int}(undef, capacity)
            storage = array.ref.mem
            @test_throws DimensionMismatch specialized_deepcopy(array, IdDict{Any, Any}(storage => short))
        end
        @test_throws TypeError specialized_deepcopy(memoryref(Memory{WrongStorage}(undef, 1)))
        matrix = fill(7, 2, 2)
        larger = fill!(Memory{Int}(undef, 9), 7)
        copied_matrix = specialized_deepcopy(matrix, IdDict{Any, Any}(matrix.ref.mem => larger))
        @test size(copied_matrix) == (2, 2) && length(copied_matrix) == 4 && copied_matrix == matrix
    end

    # Plain isbitsunion arrays take the direct copy path and preserve missing/values and aliases.
    union_values = Union{Missing, Float64}[missing, 1.5, missing, 2.5]
    copied_union, again_union = specialized_deepcopy((union_values, union_values))
    @test copied_union === again_union !== union_values && isequal(copied_union, union_values)
    copied_union[2] = 9.0
    @test union_values[2] == 1.5

    # An empty comprehension has the element type Union{}.
    no_elements = [x for x in ()]
    @test eltype(no_elements) === Union{} && typeof(specialized_deepcopy(no_elements)) === Vector{Union{}}
    @test specialized_deepcopy(no_elements) !== no_elements && length(specialized_deepcopy(Vector{Union{}}(undef, 2))) == 2
end

@testitem "hash tables" begin
    using TypesSetup, SpecializedDeepcopySetup, FuzzSetup

    owner = Owner(1.0)
    table = Dict(owner => [1.0])
    copied = specialized_deepcopy(table)
    key = only(keys(copied))
    @test key !== owner && copied[key] == [1.0] && copied[key] !== table[owner]

    copied_owners, copied_table = specialized_deepcopy(([owner], Dict(owner => 1)))
    @test copied_table[only(copied_owners)] == 1

    ids = specialized_deepcopy(IdDict(owner => 2))
    @test ids[only(keys(ids))] == 2 && !haskey(ids, owner)

    set = specialized_deepcopy(Base.IdSet{Owner}([owner]))
    @test only(set) in set && !(owner in set)
    # Plain and Symbol IdSets preserve membership after deletion and copy independently.
    for s in (Base.IdSet{Int}([1, 2, 3]), Base.IdSet{Symbol}([:a, :b, :c]), Base.IdSet{Union{Nothing, Int}}([nothing, 1, 2]))
        delete!(s, first(s))
        copied, again = specialized_deepcopy((s, s))
        @test copied === again !== s && copied == s && all(k -> k in copied, s)
        empty!(copied)
        @test !isempty(s)
    end
    # An empty Dict needs no index check.
    empty_copies = IdDict{Any, Any}()
    empty_mut = Dict{Owner, Int}()
    copied_empty = SpecializedDeepcopy.specialized_deepcopy_internal(empty_mut, empty_copies)
    @test copied_empty !== empty_mut && isempty(copied_empty) && !haskey(empty_copies, SpecializedDeepcopy._REBUILT_TABLES)
    # Entry loops copy each key before its value in both Dict and IdDict.
    @test_throws PointerCopyError(Ptr{Cvoid}, nothing) specialized_deepcopy(Dict{Any, Any}(Ptr{Cvoid}(UInt(0x1000)) => reinterpret(Cstring, C_NULL)))
    @test_throws PointerCopyError(Ptr{Cvoid}, nothing) specialized_deepcopy(IdDict{Any, Any}(Ptr{Cvoid}(UInt(0x1000)) => reinterpret(Cstring, C_NULL)))
    # Dicts and IdDicts with plain isbitsunion keys/values copy directly.
    union_dict = Dict{Union{Nothing, Int}, Union{Missing, Float64}}(nothing => missing, 1 => 2.5)
    copied_ud = specialized_deepcopy(union_dict)
    @test copied_ud !== union_dict && isequal(copied_ud, union_dict)
    union_iddict = IdDict{Union{Nothing, Int}, Union{Missing, Float64}}(nothing => missing, 1 => 2.5)
    copied_uid = specialized_deepcopy(union_iddict)
    @test copied_uid !== union_iddict && isequal(copied_uid, union_iddict)

    copied_set = specialized_deepcopy(Set([owner]))
    @test only(copied_set) in copied_set

    plain = Dict("gain" => 2.0)
    copied = specialized_deepcopy(plain)
    @test copied == plain && copied !== plain

    # Copying a table with a deleted slot preserves lookups and copies its values.
    stable = (
        Dict("key$i" => [Float64(i)] for i in 1:40),
        Dict(("key$i", i) => [i] for i in 1:40),
        Dict((name = "key$i", id = i) => [i] for i in 1:40),
        Dict{Union{Int, String}, Vector{Int}}((isodd(i) ? i : "key$i") => [i] for i in 1:40),
        Dict{Union{Nothing, Symbol}, Vector{Int}}(nothing => [0], :a => [1]),
        Set("key$i" for i in 1:40),
    )
    for table in stable
        delete!(table, first(table isa AbstractSet ? table : keys(table)))
        copied = specialized_deepcopy(table)
        @test typeof(copied) === typeof(table) && length(copied) == length(table) && copied == table
        if table isa AbstractDict
            @test all(haskey(copied, k) && copied[k] == v && copied[k] !== v for (k, v) in table)
            @test all(haskey(table, k) for k in keys(copied))
        else
            @test all(k in copied for k in table) && all(k in table for k in copied)
        end
    end
    by_symbol = Dict(Symbol("key$i") => Owner(i) for i in 1:40)
    copied = specialized_deepcopy(by_symbol)
    @test all(copied[k].id == v.id && copied[k] !== v for (k, v) in by_symbol)
    shared = [1.0]
    copied = specialized_deepcopy(Dict("a" => shared, "b" => shared))
    @test copied["a"] === copied["b"] !== shared
    cyclic = Dict{String, Any}()
    cyclic["self"] = cyclic
    copied = specialized_deepcopy(cyclic)
    @test copied["self"] === copied !== cyclic
    mixed = Dict{Any, Any}(owner => 1, "s" => 2, 3 => 3)
    copied = specialized_deepcopy(mixed)
    @test copied[only(k for k in keys(copied) if k isa Owner)] == 1 && copied["s"] == 2 && !haskey(copied, owner)
    # Reserving capacity on the source must not duplicate the spare slots.
    sparse = sizehint!(Dict{Any, Any}(), 100_000)
    sparse[1] = Ref(1)
    compact = specialized_deepcopy(sparse)
    @test length(compact) == 1 && compact[1][] == 1 && compact[1] !== sparse[1]
    @test length(compact.slots) <= 32
    # A custom method changes these tuple keys, including those declared inside a Union.
    tagged = [(KeyTag(i), "key$i") for i in 1:40]
    named = [(tag = KeyTag(i), name = "key$i") for i in 1:40]
    for table in (Dict(k => [i] for (i, k) in pairs(tagged)), Dict(k => [i] for (i, k) in pairs(named)),
            Dict{Union{Nothing, Tuple{KeyTag, String}}, Vector{Int}}(k => [i] for (i, k) in pairs(tagged)))
        copied = specialized_deepcopy(table)
        @test length(copied) == 40 && all(k -> startswith(k[2], "copied-") && haskey(copied, k), keys(copied))
    end
    a, b = CanonicalLabel("a"), CanonicalLabel("b")
    for collection in (Dict(a => 1, b => 1), Dict{Any, Int}(a => 1, b => 1),
            IdDict(a => 1, b => 1), Set([a, b]), Base.IdSet{CanonicalLabel}([a, b]))
        @test length(collection) == 2
        @test_throws ArgumentError specialized_deepcopy(collection)
    end
    # Pin's hash reads a Circuit field that the copier reaches after the table.
    circuit = Circuit(nothing, [1])
    circuit.pins = (Dict(Pin(circuit) => 1),)
    copied = specialized_deepcopy(circuit)
    @test copied.pins[1][Pin(copied)] == 1 && copied.owner !== circuit.owner
    # Equality depends on whether the two vector fields alias.
    shared = [0]
    aliases = Dict{Fuzz.AliasKey, Int}()
    alias_keys = (Fuzz.AliasKey(1, shared, aliases, shared), Fuzz.AliasKey(2, [1], aliases, [2]))
    aliases[alias_keys[1]], aliases[alias_keys[2]] = 1, 2
    for value in (alias_keys, (aliases, alias_keys...))
        copied = specialized_deepcopy(value)
        @test Fuzz.check(value, copied) === nothing && length(copied[end].table) == 2
    end
    # Hashing follows the address through a registry to the copied owner's storage.
    address_owners = [AddressOwner(Dict{OwnerAddress, Int}(), [i]) for i in 1:8]
    for (i, owner) in pairs(address_owners)
        owner.table[owner_address(owner)] = i
    end
    copied = specialized_deepcopy(address_owners)
    @test all(pairs(copied)) do (i, owner)
        key = only(keys(owner.table))
        ADDRESS_OWNERS[key.address] === owner && get(owner.table, key, 0) == i &&
            owner.storage == [i] && owner.storage !== address_owners[i].storage
    end
    # The hash of a key in `sizes` depends on the number of entries in `pair_table`.
    pair_table = Dict{PairKey, Any}()
    vector = [1]
    pair_keys = (PairKey(vector, pair_table, vector), PairKey([2], pair_table, [3]))
    pair_table[pair_keys[1]], pair_table[pair_keys[2]] = 1, 2
    sizes = Dict(SizeKey(pair_table, 1) => 42)
    pair_table[pair_keys[1]], pair_table[pair_keys[2]] = sizes, sizes
    first_key, second_key, copied_table, copied_sizes = specialized_deepcopy((pair_keys..., pair_table, sizes))
    @test length(copied_table) == 2 && copied_table[first_key] === copied_table[second_key] === copied_sizes
    @test get(copied_sizes, SizeKey(copied_table, 1), 0) == 42
    @test first_key.table === copied_table === second_key.table
    @test first_key.left === first_key.right && second_key.left !== second_key.right
    # Both tables must retain their size while rebuilding the other's keys.
    peers = [Dict(PeerKey(i, zeros(Int, 6)) => i for i in 1:6) for _ in 1:2]
    foreach(k -> k.peer = peers[2], keys(peers[1]))
    foreach(k -> k.peer = peers[1], keys(peers[2]))
    copied_peers = specialized_deepcopy(peers)
    @test all(d -> length(d) == 6 && all(k -> d[k] == k.id, keys(d)), copied_peers)
    # A hash can depend on a lookup in a table whose identity keys need new slots.
    labels = Dict{Any, Any}(owner => 7)
    dependent = Dict(LookupKey(labels, owner) => 2)
    labels[:dependent] = dependent
    for root in ((labels, dependent), (dependent, labels))
        c = specialized_deepcopy(root)
        a, b = root[1] === labels ? c : reverse(c)
        key = only(keys(b))
        @test b[key] == 2 && a[key.owner] == 7 && key.table === a && a[:dependent] === b
    end
    # The lookup can also read the same table that is being repaired. A missing
    # owner can throw or supply a temporary default while the index is stale.
    for with_default in (false, true), capacity in (2, 1_000)
        d = sizehint!(Dict{Any, Int}(), capacity)
        d[LOOKUP_OWNER] = 2
        first_lookup = SelfLookup(d, LOOKUP_OWNER, with_default)
        d[first_lookup] = 4
        d[SelfLookup(d, first_lookup, with_default)] = 99
        c, copied_owner = specialized_deepcopy((d, LOOKUP_OWNER))
        @test copied_owner !== LOOKUP_OWNER && length(c) == 3 && c[copied_owner] == 2
        copied_lookup = SelfLookup(c, copied_owner, with_default)
        @test c[copied_lookup] == 4 && c[SelfLookup(c, copied_lookup, with_default)] == 99
        @test d[SelfLookup(d, first_lookup, with_default)] == 99
    end
    # Unrelated entries must not increase the retry budget of an unstable index.
    for i in [0; 1; 3:128]
        ORDER_TABLE[OrderKey(i, ORDER_TABLE)] = i
    end
    ORDER_CHECKS[] = 0
    @test_throws ArgumentError specialized_deepcopy(ORDER_TABLE)
    @test 0 < ORDER_CHECKS[] <= 2 * SpecializedDeepcopy.MAX_TABLE_PASSES
    @test ORDER_TABLE[OrderKey(0, ORDER_TABLE)] == 0
    # Errors from user hash methods must cross the typed callback intact.
    @test run_isolated("""
        using SpecializedDeepcopy
        struct BrokenKey; values::Vector{Int}; end
        const failure = Ref{Any}(nothing)
        Base.hash(k::BrokenKey, h::UInt) = isnothing(failure[]) ? hash(k.values, h) : throw(failure[])
        d = Dict(BrokenKey([1]) => 1)
        for err in (KeyError(:missing), DomainError(:bad_hash))
            failure[] = err
            try
                specialized_deepcopy(d)
            catch e
                print(e === err)
            end
        end
        """) == "truetrue"
    # A call with your `copies` checks its tables too, and then removes them from `copies`: a later call
    # does not refill a table of an earlier call, which can have changed in between.
    copies = IdDict{Any, Any}()
    copied = specialized_deepcopy(circuit, copies)
    @test copied.pins[1][Pin(copied)] == 1 && !haskey(copies, SpecializedDeepcopy._REBUILT_TABLES)
    owners = specialized_deepcopy(Dict(Owner(1.0) => 1), copies)
    owners[Owner(2.0)] = 2
    specialized_deepcopy(Dict(Owner(3.0) => 3), copies)
    @test length(owners) == 2
end

@testitem "Base types" begin
    using TypesSetup, SpecializedDeepcopySetup, FuzzSetup

    let
        text = "text"
        @test specialized_deepcopy(text) == text
        @test specialized_deepcopy(:symbol) === :symbol
        @test specialized_deepcopy(Vector{Int}) === Vector{Int}
        regex = r"a+"
        @test specialized_deepcopy(regex) === regex
        task = Task(() -> nothing)
        @test specialized_deepcopy(task) === task

        large = big(2)^100
        copied = specialized_deepcopy(large)
        @test copied == large && copied !== large
        precise = BigFloat(1.5; precision = 300)
        copied = specialized_deepcopy(precise)
        @test copied == precise && copied !== precise && precision(copied) == 300

        @test_throws ErrorException specialized_deepcopy(Base)

        held = ReentrantLock()
        lock(held)
        copied = specialized_deepcopy(held)
        @test copied !== held && !islocked(copied)
        unlock(held)
        condition = Threads.Condition()
        @test specialized_deepcopy(condition).lock !== condition.lock
        shared = SharedLock()
        for value in ((shared, Base.GenericCondition(shared)), (Base.GenericCondition(shared), shared))
            copied = specialized_deepcopy(value)
            copied_condition = value[1] isa SharedLock ? copied[2] : copied[1]
            @test copied_condition.lock === shared && copied_condition !== value[1] && copied_condition !== value[2]
        end
        @test_throws TypeError specialized_deepcopy(Base.GenericCondition(WrongLock()))
        first_copy, second_copy = specialized_deepcopy((condition, condition))
        @test first_copy === second_copy && first_copy.waitq === second_copy.waitq
        # Follow the cycle condition -> lock -> condition.
        back = BackLock(nothing)
        back.condition = Base.GenericCondition(back)
        copied = specialized_deepcopy(back.condition)
        @test copied.lock.condition === copied && copied.lock !== back

        state = [0]
        bump = () -> (state[1] += 1)
        specialized_deepcopy(bump)()
        @test state == [0]

        increment = boxed_counter()
        increment()
        copied = specialized_deepcopy(increment)
        @test copied() == 2
        @test increment() == 2
    end
end

@testitem "raw pointers" begin
    using TypesSetup, SpecializedDeepcopySetup

    address = Ptr{Cvoid}(UInt(0x1000))
    @test_throws PointerCopyError(Handle, :address) specialized_deepcopy(Handle(address))
    @test_throws PointerCopyError(Handle, :address) specialized_deepcopy(Device(Handle(address), 1.0))
    @test_throws PointerCopyError(Handle, :address) specialized_deepcopy([Handle(address)])
    @test_throws PointerCopyError(RawBuffer, :data) specialized_deepcopy(RawBuffer(Ptr{UInt8}(C_NULL)))
    @test_throws PointerCopyError(Name, :text) specialized_deepcopy(Name(reinterpret(Cstring, C_NULL)))
    @test_throws PointerCopyError(Ptr{Cvoid}, nothing) specialized_deepcopy(address)
    @test_throws PointerCopyError(Ptr{Cvoid}, nothing) specialized_deepcopy(Any[address])
    @test_throws PointerCopyError(Tuple{Ptr{Cvoid}, Int}, 1) specialized_deepcopy((address, 1))
    @test specialized_deepcopy(MaybePointer(nothing)).address === nothing
    @test_throws PointerCopyError(Ptr{Cvoid}, nothing) specialized_deepcopy(MaybePointer(address))
    # A struct that nests into itself through a Union with a pointer member, with a const field in
    # the mutable form: a chain that ends with `nothing` copies, one that ends with a pointer throws.
    levels(x) = x === nothing ? 0 : 1 + levels(x.t)
    for T in (Tricky, ImmutableTricky)
        chain = tricky_chain(T, nothing, Val(4))
        copied = specialized_deepcopy(chain)
        @test typeof(copied) === T && levels(copied) == 4 && copied.t.t.ref[] == 2
        @test copied.ref === copied.cref !== chain.ref && copied.t.ref === copied.t.cref !== chain.t.ref
        copied.t.cref[] = 20
        @test chain.t.cref[] == 3
        @test_throws PointerCopyError(Ptr{UInt}, nothing) specialized_deepcopy(tricky_chain(T, Ptr{UInt}(UInt(0x10)), Val(4)))
    end
    # The same through two types that refer to each other, also when the chain closes into a cycle.
    chain = ping_chain(3, nothing)
    copied = specialized_deepcopy(chain)
    @test copied.id == 3 && copied.next.back.id == 2 && copied.next.back.next.back.next === nothing
    @test copied.next !== chain.next && copied.next.back.next.back !== chain.next.back.next.back
    @test_throws PointerCopyError(Ptr{Cvoid}, nothing) specialized_deepcopy(ping_chain(3, address))
    @test_throws PointerCopyError(Cstring, nothing) specialized_deepcopy(ping_chain(3, Pong(reinterpret(Cstring, C_NULL))))
    chain.next.back.next.back.next = Pong(chain)
    copied = specialized_deepcopy(chain)
    @test copied.next.back.next.back.next.back === copied !== chain
    # A Union with a pointer member is also split as an element type.
    maybe = Union{Nothing, Ptr{Cvoid}}[nothing, nothing]
    @test specialized_deepcopy(maybe) == maybe && typeof(specialized_deepcopy(maybe)) === typeof(maybe)
    maybe[2] = address
    @test_throws PointerCopyError(Ptr{Cvoid}, nothing) specialized_deepcopy(maybe)
    # Spare capacity and popped slots in an Array whose element type can hold a raw pointer must
    # not trigger false PointerCopyErrors, while live elements and directly reachable Memory still do.
    for (U, live_val, alt_val, ptr_val, err_type) in (
            (Union{Cstring, Int}, 1, 2, reinterpret(Cstring, C_NULL), Cstring),
            (Union{Ptr{Cvoid}, UInt8}, 0x01, 0x02, address, Ptr{Cvoid}),
            (WrappedCstring, WrappedCstring(1), WrappedCstring(2), WrappedCstring(reinterpret(Cstring, C_NULL)), Cstring))
        pushed = U[]
        push!(pushed, live_val)
        copied = specialized_deepcopy(pushed)
        @test copied == pushed && copied !== pushed && specialized_deepcopy(copied) == pushed
        push!(pushed, ptr_val)
        @test_throws PointerCopyError(err_type, nothing) specialized_deepcopy(pushed)
        pop!(pushed)
        @test specialized_deepcopy(pushed) == U[live_val]
        reshaped = reshape(pushed, 1, 1)
        copied_v, copied_r = specialized_deepcopy((pushed, reshaped))
        @test copied_v == pushed && copied_r == reshaped
        copied_v[1] = alt_val
        shared = !(reshaped isa Array) || (isdefined(Base, :Memory) && pushed.ref.mem === reshaped.ref.mem)
        @test copied_r[1, 1] == (shared ? alt_val : live_val) && pushed[1] == live_val
        @static if isdefined(Base, :Memory)
            wrapped = Base.wrap(Array, pushed.ref, (1,))
            cw_v, cw_r = specialized_deepcopy((pushed, wrapped))
            @test cw_v == pushed && cw_r == wrapped && cw_v.ref.mem !== pushed.ref.mem && cw_r.ref.mem !== pushed.ref.mem
            cw_v[1] = alt_val
            @test cw_r[1] == alt_val && pushed[1] == live_val
        end
    end
    popped_ptr = Union{Nothing, Ptr{Cvoid}}[address]
    pop!(popped_ptr)
    @test isempty(specialized_deepcopy(popped_ptr))
    popped_handle = [Handle(address)]
    pop!(popped_handle)
    @test isempty(specialized_deepcopy(popped_handle))
    @static if isdefined(Base, :Memory)
        # A custom method must run exactly once for each visible slot, even
        # across overlapping ranges and a later copy of the full Memory.
        labels = fill!(Memory{SvecTag}(undef, 4), SvecTag(0))
        label_slice = Base.wrap(Array, memoryref(labels, 2), (2,))
        same_slice = Base.wrap(Array, memoryref(labels, 2), (2,))
        SVEC_TAG_CALLS[] = 0
        label_copies = IdDict{Any, Any}()
        copied_labels = specialized_deepcopy(label_slice, label_copies)
        copied_again = specialized_deepcopy(same_slice, label_copies)
        @test copied_again !== copied_labels && copied_again.ref === copied_labels.ref
        @test SVEC_TAG_CALLS[] == 2 && [t.id for t in copied_labels] == [1, 2]
        @test Base.memoryrefoffset(copied_labels.ref) == 2
        overlap = specialized_deepcopy(Base.wrap(Array, memoryref(labels, 3), (2,)), label_copies)
        @test SVEC_TAG_CALLS[] == 3 && [t.id for t in overlap] == [2, 3]
        overlap[1] = SvecTag(9)
        all_labels = specialized_deepcopy(labels, label_copies)
        @test all_labels === copied_labels.ref.mem === overlap.ref.mem !== labels
        @test SVEC_TAG_CALLS[] == 4 && [t.id for t in all_labels] == [4, 1, 9, 3]
        @test copied_labels[2].id == 9 && labels[3].id == 0
        # Partial slices copy their visible elements without touching spare capacity; when the
        # full Memory is reached first, subsequent partial slices reuse its complete copy.
        mem = Memory{Union{Cstring, Int}}(undef, 2)
        mem[1], mem[2] = 10, 20
        seg1 = Base.wrap(Array, memoryref(mem, 1), (1,))
        seg2 = Base.wrap(Array, memoryref(mem, 2), (1,))
        for value in ((seg1, seg2), (seg2, seg1))
            c1, c2 = specialized_deepcopy(value)
            @test c1.ref.mem !== mem && c2.ref.mem !== mem
            @test (value[1] === seg1 ? (c1[1], c2[1]) : (c2[1], c1[1])) == (10, 20)
        end
        c_seg, c_mem = specialized_deepcopy((seg1, mem))
        @test c_seg[1] == 10 && c_mem !== mem && c_mem[1] == 10 && c_mem[2] == 20
        c_mem2, c_seg2 = specialized_deepcopy((mem, seg2))
        @test c_seg2.ref.mem === c_mem2 !== mem && c_seg2[1] == c_mem2[2] == 20
        # A later full copy must not split an already copied range.
        same_seg2 = Base.wrap(Array, memoryref(mem, 2), (1,))
        before, full, after = specialized_deepcopy((seg2, mem, same_seg2))
        before[1] = 30
        @test after[1] == 30 && full[2] == mem[2] == 20
        # After a partial slice copy returns, the caller owns its spare capacity (e.g. `push!`).
        # Copying the original Memory later with the same `copies` must not overwrite pushed data,
        # and `_PARTIAL_MEMORY` must not remain in `copies` after the call returns.
        mem3 = Memory{Union{Cstring, Int}}(undef, 3)
        mem3[1] = 1; mem3[2] = 2; mem3[3] = 3
        slice1 = Base.wrap(Array, memoryref(mem3, 1), (1,))
        shared_copies = IdDict{Any, Any}()
        c_slice1 = specialized_deepcopy(slice1, shared_copies)
        @test !haskey(shared_copies, SpecializedDeepcopy._PARTIAL_MEMORY)
        # Compaction to visible length leaves no uninitialized tag-0 pointer slots in `c_slice1.ref.mem`.
        @test length(c_slice1.ref.mem) == 1
        @test specialized_deepcopy((c_slice1, c_slice1.ref.mem))[1] == Union{Cstring, Int}[1]
        push!(c_slice1, 40)
        c_mem3 = specialized_deepcopy(mem3, shared_copies)
        @test c_slice1 == Union{Cstring, Int}[1, 40]
        @test collect(c_mem3) == Union{Cstring, Int}[1, 2, 3] && c_mem3 !== mem3
        @test !haskey(shared_copies, SpecializedDeepcopy._PARTIAL_MEMORY)
        # A hidden pointer slot is ignored when only `seg1` is copied, but rejected when `mem` is reached.
        mem_hidden_ptr = Memory{Union{Cstring, Int}}(undef, 2)
        mem_hidden_ptr[1] = 10
        mem_hidden_ptr[2] = reinterpret(Cstring, C_NULL)
        vis_only = Base.wrap(Array, memoryref(mem_hidden_ptr, 1), (1,))
        @test specialized_deepcopy(vis_only) == Union{Cstring, Int}[10]
        @test_throws PointerCopyError(Cstring, nothing) specialized_deepcopy((vis_only, mem_hidden_ptr))
        @test_throws PointerCopyError(Cstring, nothing) specialized_deepcopy((mem_hidden_ptr, vis_only))
        # A custom copier on Memory{ClearedHandle} must run for both exact-capacity and spare-capacity Vectors.
        CLEARED_HANDLE_MEM_CALLS[] = 0
        exact_handles = [ClearedHandle(address)]
        copied_exact = specialized_deepcopy(exact_handles)
        @test CLEARED_HANDLE_MEM_CALLS[] == 1 && copied_exact[1].address == C_NULL
        pushed_handles = ClearedHandle[]
        push!(pushed_handles, ClearedHandle(address))
        @test length(pushed_handles) < length(pushed_handles.ref.mem)
        pushed_copies = IdDict{Any, Any}()
        copied_pushed = specialized_deepcopy(pushed_handles, pushed_copies)
        @test CLEARED_HANDLE_MEM_CALLS[] == 2 && copied_pushed[1].address == C_NULL
        @test !haskey(pushed_copies, SpecializedDeepcopy._PARTIAL_MEMORY)
        # A custom Memory copier for a plain element type that reaches its owning Array sees one copy.
        plain_arr = [PlainMemElem(1), PlainMemElem(2)]
        PLAIN_MEM_OWNERS[plain_arr.ref.mem] = plain_arr
        PLAIN_MEM_SEEN[] = nothing
        try
            copied_plain = specialized_deepcopy(plain_arr)
            @test copied_plain !== plain_arr && copied_plain == plain_arr
            @test PLAIN_MEM_SEEN[] === copied_plain
        finally
            delete!(PLAIN_MEM_OWNERS, plain_arr.ref.mem)
            PLAIN_MEM_SEEN[] = nothing
        end
        # A custom MemoryRef copier that copies a second partial Array before delegating must
        # not erase the outer Array's pending slice range.
        inner_mem = Memory{NestedRefElem}(undef, 2)
        inner_mem[1] = NestedRefElem(10)
        inner_mem[2] = NestedRefElem(reinterpret(Cstring, C_NULL))
        outer_mem = Memory{NestedRefElem}(undef, 3)
        outer_mem[1] = NestedRefElem(15)
        outer_mem[2] = NestedRefElem(20)
        outer_mem[3] = NestedRefElem(reinterpret(Cstring, C_NULL))
        NESTED_REF_INNER[] = Base.wrap(Array, memoryref(inner_mem, 1), (1,))
        try
            copied_outer = specialized_deepcopy(Base.wrap(Array, memoryref(outer_mem, 1), (1,)))
            @test copied_outer == NestedRefElem[NestedRefElem(15)]
            # Also verify offset > 1 through a custom MemoryRef method without trailing spare capacity.
            offset_slices = [Base.wrap(Array, memoryref(outer_mem, 2), (1,)) for _ in 1:2]
            copied_outer2, alias = specialized_deepcopy(offset_slices)
            @test copied_outer2 == NestedRefElem[NestedRefElem(20)] && Base.memoryrefoffset(copied_outer2.ref) == 2
            @test alias.ref === copied_outer2.ref
        finally
            NESTED_REF_INNER[] = nothing
        end
        # Through a custom MemoryRef method, an empty slice at offset 1 gets an empty Memory, so the
        # copy has no unset slot that reads as a pointer.
        empty_outer = specialized_deepcopy(Base.wrap(Array, memoryref(outer_mem, 1), (0,)))
        @test isempty(empty_outer) && isempty(empty_outer.ref.mem)
        @test isempty(specialized_deepcopy((empty_outer, empty_outer.ref.mem))[2])
        # A partial view over a Memory whose element copier follows a pointer back to the backing Memory
        # must avoid infinite recursion and stack overflow (including 50,000 flat elements).
        reloc_mem = Memory{SelfRelocPtr}(undef, 2)
        reloc_addr = pointer_from_objref(reloc_mem)
        SELF_RELOC_OWNERS[reloc_addr] = reloc_mem
        reloc_mem[1] = SelfRelocPtr(reloc_addr)
        reloc_mem[2] = SelfRelocPtr(C_NULL)
        reloc_view = Base.wrap(Array, memoryref(reloc_mem, 1), (1,))
        SELF_RELOC_CALLS[] = 0
        copied_view = specialized_deepcopy(reloc_view)
        copied_reloc_mem = SELF_RELOC_OWNERS[copied_view[1].owner]
        @test copied_reloc_mem !== reloc_mem && copied_view.ref.mem !== reloc_mem
        @test copied_reloc_mem[1].owner == copied_view[1].owner && copied_reloc_mem[2].owner == C_NULL
        delete!(SELF_RELOC_OWNERS, reloc_addr)
        delete!(SELF_RELOC_OWNERS, copied_view[1].owner)
        big_reloc_mem = Memory{SelfRelocPtr}(undef, 50_000)
        big_reloc_addr = pointer_from_objref(big_reloc_mem)
        SELF_RELOC_OWNERS[big_reloc_addr] = big_reloc_mem
        for i in 1:50_000
            big_reloc_mem[i] = SelfRelocPtr(big_reloc_addr)
        end
        big_view = Base.wrap(Array, memoryref(big_reloc_mem, 1), (1,))
        copied_big = nothing
        try
            copied_big = specialized_deepcopy(big_view)
            big_copied_addr = copied_big[1].owner
            big_copied_mem = SELF_RELOC_OWNERS[big_copied_addr]
            @test big_copied_mem !== big_reloc_mem && copied_big.ref.mem !== big_reloc_mem
            @test all(e -> e.owner == big_copied_addr, big_copied_mem)
        finally
            delete!(SELF_RELOC_OWNERS, big_reloc_addr)
            copied_big !== nothing && delete!(SELF_RELOC_OWNERS, copied_big[1].owner)
        end
        # Ordered, descending, and overlapping slices copy their visible values cleanly and leave no tracker key.
        ordered_mem = Memory{Union{Cstring, Int}}(undef, 128)
        for i in 1:128
            ordered_mem[i] = i
        end
        ordered_slices = [Base.wrap(Array, memoryref(ordered_mem, i), (1,)) for i in 1:128]
        for slices in (ordered_slices, reverse(ordered_slices))
            ordered_copies = IdDict{Any, Any}()
            copied_slices = specialized_deepcopy(slices, ordered_copies)
            expected_vals = [s[1] for s in slices]
            @test all(i -> copied_slices[i][1] == expected_vals[i] && copied_slices[i].ref.mem !== ordered_mem, 1:128)
            @test !haskey(ordered_copies, SpecializedDeepcopy._PARTIAL_MEMORY)
            # Each slice deletes the key of its range once.
            @test ordered_copies.ndel <= length(slices)
        end
        overlap_slices = [Base.wrap(Array, memoryref(ordered_mem, 1), (64,)) for _ in 1:10]
        overlap_copies = IdDict{Any, Any}()
        copied_overlaps = specialized_deepcopy(overlap_slices, overlap_copies)
        @test all(s -> s == Union{Cstring, Int}[1:64...] && s.ref.mem !== ordered_mem, copied_overlaps)
        @test !haskey(overlap_copies, SpecializedDeepcopy._PARTIAL_MEMORY)
        # Completing one Memory and then starting a partial copy of a second Memory inside an
        # element copier must neither half-copy the second Memory nor leave it in `copies`.
        tr_mem1 = Memory{TrackerElem}(undef, 2)
        tr_addr1 = pointer_from_objref(tr_mem1)
        TRACKER_OWNERS[tr_addr1] = tr_mem1
        tr_mem1[1] = TrackerElem(tr_addr1, 1)
        tr_mem1[2] = TrackerElem(C_NULL, 2)
        tr_v1 = Base.wrap(Array, memoryref(tr_mem1, 1), (1,))
        tr_mem2 = Memory{TrackerElem}(undef, 2)
        tr_mem2[1] = TrackerElem(C_NULL, 4)
        tr_mem2[2] = TrackerElem(C_NULL, 5)
        tr_v2 = Base.wrap(Array, memoryref(tr_mem2, 1), (1,))
        try
            TRACKER_SECOND[] = tr_v2
            c_tr_v1, c_tr_m2 = specialized_deepcopy((tr_v1, tr_mem2))
            @test c_tr_v1[1].tag == 1 && c_tr_m2[1].tag == 4 && c_tr_m2[2].tag == 5
            TRACKER_SECOND[] = tr_v2
            tr_copies = IdDict{Any, Any}()
            specialized_deepcopy(tr_v1, tr_copies)
            @test !haskey(tr_copies, tr_mem2) && !haskey(tr_copies, SpecializedDeepcopy._PARTIAL_MEMORY)
        finally
            TRACKER_SECOND[] = nothing
            delete!(TRACKER_OWNERS, tr_addr1)
        end
    end
    @test_throws PointerCopyError(WeakRef, nothing) specialized_deepcopy(WeakRef(Owner(1.0)))
    mktemp() do _, io
        @test_throws PointerCopyError(IOStream, :handle) specialized_deepcopy(io)
    end

    message = sprint(showerror, PointerCopyError(Handle, :address))
    @test occursin("Handle", message) && occursin("`address`", message) && occursin("Ptr{Nothing}", message)
    @test occursin("specialized_deepcopy_internal", message)
    @test occursin("weak-reference registration", sprint(showerror, PointerCopyError(WeakRef, nothing)))

    device = SharedDevice(SharedHandle(address), 2.0)
    @test specialized_deepcopy(device) === device
    @test only(specialized_deepcopy([device])) === device

    # A table finds every key whose method gives the copy another pointer and so another hash.
    table = Dict(BytesKey(UInt8[i]) => Int(i) for i in 0x01:0x10)
    copied = specialized_deepcopy(table)
    @test length(copied) == 16 && all(k -> haskey(copied, k), keys(copied)) && isdisjoint(keys(copied), keys(table))
    @test all(k -> KEY_BYTES[k.address] == UInt8[copied[k]], keys(copied))
    # Only a table with a changed key is queued for the index check, whatever its declared key type.
    queued(table) = (copies = IdDict{Any, Any}();
        SpecializedDeepcopy.specialized_deepcopy_internal(table, copies);
        haskey(copies, SpecializedDeepcopy._REBUILT_TABLES))
    @test queued(table) && queued(Dict{Any, Int}(1 => 1, BytesKey(UInt8[1]) => 2)) && queued(Dict([1] => 1))
    @test !queued(Dict{Any, Any}(1 => [1], :a => [2], "b" => [3], (1, "c") => [4], nothing => [5]))
    @test !queued(Dict(("a", 1) => [1.0])) && !queued(Dict("a" => [1.0])) && !queued(Set(Any[1, "a"]))
end

@testitem "methods for user types" begin
    using TypesSetup, SpecializedDeepcopySetup
    using FunctionWrappers: FunctionWrapper

    @test_throws TypeError specialized_deepcopy([WrongType(1)])
    @test_throws TypeError specialized_deepcopy(WrongType(1))
    @test_throws TypeError specialized_deepcopy(Core.svec(WrongType(1)))

    plain = PlainId(1)
    @test specialized_deepcopy(plain) === plain
    @test only(specialized_deepcopy([plain])) === plain
    @test specialized_deepcopy(Record(plain)).value === plain
    @test only(specialized_deepcopy(Any[plain])) === plain
    @test only(keys(specialized_deepcopy(Dict(plain => [1])))) === plain

    # Tagged's override also runs inside containers; fields that constructors can leave unset use a bit copy.
    tag = Tagged(3)
    @test specialized_deepcopy(tag).value == 4
    @test specialized_deepcopy(TaggedHolder(tag)).tag.value == 4
    @test specialized_deepcopy((tag, 1))[1].value == 4 && specialized_deepcopy((a = tag,)).a.value == 4
    @test specialized_deepcopy(Some(tag)).value.value == 4 && only(specialized_deepcopy([tag])).value == 4
    @test specialized_deepcopy(Dict(1 => tag))[1].value == 4
    @test specialized_deepcopy(LateTagged(1, tag)).tag.value == 3
    # Non-isbits inline structs inside Unions (where Base.isbitsunion is true) must still run their copy method.
    opt_tags = Union{Nothing, Tagged}[tag, nothing]
    copied_opt_tags = specialized_deepcopy(opt_tags)
    @test copied_opt_tags[1] == Tagged(4) && copied_opt_tags[2] === nothing
    @test specialized_deepcopy(OptionalTagged(tag)).tag == Tagged(4)
    @test specialized_deepcopy(OptionalTagged(nothing)).tag === nothing
    @test specialized_deepcopy(Dict{Int, Union{Nothing, Tagged}}(1 => tag, 2 => nothing))[1] == Tagged(4)
    @test Tagged(4) in specialized_deepcopy(Base.IdSet{Union{Nothing, Tagged}}([tag, nothing]))
    # Custom methods on Type{T} must run identically for 1-arg and 2-arg specialized_deepcopy.
    CUSTOM_TYPE_TAG_CALLS[] = 0
    @test specialized_deepcopy(CustomTypeTag) === CustomTypeTag && CUSTOM_TYPE_TAG_CALLS[] == 1
    @test specialized_deepcopy(CustomTypeTag, IdDict{Any, Any}()) === CustomTypeTag && CUSTOM_TYPE_TAG_CALLS[] == 2
end

@testitem "closures" begin
    using TypesSetup, SpecializedDeepcopySetup

    let
        # Call closures to check captured state without depending on lowered field names.
        weights = [1.0, 2.0]
        owner = Owner(1.0)
        scale = x -> weights[1] * x * owner.id
        copied_scale, copied_weights, copied_owner = specialized_deepcopy((scale, weights, owner))
        copied_weights[1] = 10.0
        copied_owner.id = 3.0
        @test copied_scale(1.0) == 30.0 && scale(1.0) == 1.0

        # A function without captures is a singleton, so the copy is the function itself.
        @test specialized_deepcopy(sin) === sin
        increment = x -> x + 1
        @test specialized_deepcopy(increment) === increment

        # Shared captured variables must remain shared through one copied Core.Box.
        add, read = shared_counter()
        add()
        copied_add, copied_read = specialized_deepcopy((add, read))
        copied_add()
        @test copied_read() == 2 && read() == 1

        # The only field of this closure is the Core.Box that holds the closure itself.
        fib = recursive_closure()
        copied = specialized_deepcopy(fib)
        @test getfield(copied, 1).contents === copied !== fib && copied(10) == 55

        outer = let inner = x -> weights[2] * x
            x -> inner(x) + 1
        end
        copied = specialized_deepcopy(outer)
        weights[2] = 100.0
        @test copied(1.0) == 3.0 && outer(1.0) == 101.0

        fixed = Base.Fix1(*, [2.0])
        copied = specialized_deepcopy(fixed)
        @test copied.x !== fixed.x && copied(3.0) == [6.0]
        copied = specialized_deepcopy(first ∘ Returns(weights))
        @test copied.inner.value !== weights && copied() == 1.0

        # A closure that captures a raw pointer needs a method for the type that holds the pointer.
        handle = Handle(Ptr{Cvoid}(UInt(0x1000)))
        @test_throws PointerCopyError(Handle, :address) specialized_deepcopy(() -> handle)
        # An opaque closure holds pointers to compiled code.
        opaque = Base.Experimental.@opaque x -> x + 1
        @test_throws PointerCopyError(typeof(opaque), :invoke) specialized_deepcopy(opaque)
    end
end

@testitem "nonnumeric parameters" begin
    using TypesSetup, FuzzSetup
    using FunctionWrappers: FunctionWrapper

    buffers = nonnumeric_buffers()
    medium = only(buffers[1])
    density = buffers[2][1]
    parent, child = buffers[3]
    everything = (buffers..., AbstractTable[density, ConstantTable(1.0)], Any[medium, 1.0, "text"],
        [FunctionWrapper{Float64, Tuple{Float64}}(parent.law)])
    copied = specialized_deepcopy(everything)
    @test typeof(copied) === typeof(everything)

    # Preserve aliases across concrete, abstract and Any element types.
    copied_medium = only(copied[1])
    copied_parent, copied_child = copied[3]
    @test copied[2][1] === copied_medium.tables[:density] === copied[7][1] !== density
    @test copied[8][1] === copied_medium !== medium
    @test copied_child.parent === copied_parent !== parent && copied_parent.medium === copied_medium

    # Mutations through several copied buffers must leave the originals unchanged.
    copied_medium.tables[:density].last_index[] = 2
    copied_medium.data.coefficients[1] = 10.0
    push!(copied_parent.history, 2.0)
    copied_parent.active[1] = false
    copied[4][1]["a"][1] = 10.0
    @test density.last_index[] == 1 && medium.data.coefficients[1] == 1.0
    @test length(parent.history) == 2 && parent.active[1] && buffers[4][1]["a"] == [1.0]

    # Both controllers and the wrapper must use the same copied weights.
    copied_weights = getfield(copied_parent.law, 1)
    copied_weights[1] = 5.0
    @test copied_child.law(1.0) == 5.0 && only(copied[9])(1.0) == 5.0 && parent.law(1.0) == 1.0

    @test copied_medium.unit === :SI && copied_medium.limits === (0.0, missing)
    @test copied[2][2] === nothing && copied_child.medium === nothing
    @test isequal(copied_parent.history, [missing, 1.0, 2.0])

    # Arrays preserve a declared tuple element type containing a Union.
    pairs_ = Tuple{Float64, Union{Missing, Float64}}[(0.0, missing), (1.0, 2.0)]
    @test isequal(specialized_deepcopy(pairs_), pairs_) && typeof(specialized_deepcopy(pairs_)) === typeof(pairs_)
end

@testitem "PreallocationTools caches" begin
    using TypesSetup, SpecializedDeepcopySetup
    using PreallocationTools: DiffCache, FixedSizeDiffCache, get_tmp

    # The workspace field is `any_du` or `typed_du`, depending on the PreallocationTools version.
    workspaces(cache) = getfield(cache, 3)
    # A cache of the family C from its fields. From PreallocationTools 1.2, a DiffCache has a fourth
    # field, warn_on_resize. The FixedSizeDiffCache constructors need ForwardDiff, so every test cache
    # other than DiffCache(zeros(3)) is built from its fields.
    W = fieldtype(FixedSizeDiffCache, 3)
    build(C, du, dual_du, workspace = W()) =
        fieldcount(C{typeof(du), typeof(dual_du)}) == 4 ? C(du, dual_du, workspace, true) : C(du, dual_du, workspace)
    

    cache = DiffCache(zeros(3))
    get_tmp(cache, 1.0im) .= 1.0im
    @test !isempty(workspaces(cache))
    copied, du = specialized_deepcopy((cache, cache.du))
    @test typeof(copied) === typeof(cache) && copied.du === du !== cache.du
    @test copied.du == cache.du && copied.dual_du == cache.dual_du && copied.dual_du !== cache.dual_du
    @test all(i -> getfield(copied, i) == getfield(cache, i), 4:nfields(cache))
    # The copy starts without workspaces and allocates its own.
    @test isempty(workspaces(copied))
    @test size(get_tmp(copied, 1.0im)) == size(copied.du) && get_tmp(copied, 1.0im) !== get_tmp(cache, 1.0im)
    @test get_tmp(copied, 1.0) === copied.du
    copied.du[1] = 5.0
    @test cache.du[1] == 0.0
    # Repeated caches stay one value with one workspace container, as with Base.deepcopy, so a
    # table keyed by the cache finds the copy in either root order.
    pair = [cache, cache]
    copied_pair, base_pair = specialized_deepcopy(pair), deepcopy(pair)
    @test copied_pair[1] === copied_pair[2] && base_pair[1] === base_pair[2]
    @test copied_pair[1].du == base_pair[1].du && copied_pair[1].dual_du == base_pair[1].dual_du
    # get_tmp gives the copies one scratch array exactly when it gives the original one; whether it
    # does depends on the PreallocationTools version.
    @test (get_tmp(copied_pair[1], 1.0im) === get_tmp(copied_pair[2], 1.0im)) == (get_tmp(cache, 1.0im) === get_tmp(cache, 1.0im))
    table = Dict(cache => 1)
    for value in ((table, cache), (cache, table))
        copied = specialized_deepcopy(value)
        copied_table, copied_cache = value[1] isa Dict ? copied : reverse(copied)
        @test copied_table[copied_cache] == 1
    end
    # A cache that shares the dual buffer and the workspace container of another, as
    # `reshape(cache, ...)` makes one from PreallocationTools 1.3.
    shaped = build(DiffCache, reshape(cache.du, 3, 1), cache.dual_du, workspaces(cache))
    for value in ((cache, shaped), (shaped, cache))
        a, b = specialized_deepcopy(value)
        @test workspaces(a) === workspaces(b) && isempty(workspaces(a)) && a.dual_du === b.dual_du
    end
    # A container that the copy reaches before any cache that holds it keeps its workspaces.
    copied_workspaces, copied = specialized_deepcopy((workspaces(cache), cache))
    @test workspaces(copied) === copied_workspaces && length(copied_workspaces) == length(workspaces(cache))
    copied, copied_workspaces = specialized_deepcopy((cache, workspaces(cache)))
    @test workspaces(copied) === copied_workspaces && isempty(copied_workspaces)
    fixed = build(FixedSizeDiffCache, zeros(2), zeros(2))
    get_tmp(fixed, 1.0im)
    copied_fixed = specialized_deepcopy(fixed)
    @test typeof(copied_fixed) === typeof(fixed) && copied_fixed.du == fixed.du && copied_fixed.du !== fixed.du
    @test copied_fixed.dual_du !== fixed.dual_du && isempty(workspaces(copied_fixed))
    @test size(get_tmp(copied_fixed, 1.0im)) == size(fixed.du)
    copied_pair = specialized_deepcopy([fixed, fixed])
    @test copied_pair[1] === copied_pair[2]
    # Data buffers are copied, also when they have the type of a workspace container.
    for untyped in (build(DiffCache, Any[1.0, 2.0], Any[3.0, 4.0]), build(FixedSizeDiffCache, Any[1.0, 2.0], Any[3.0, 4.0]))
        copied = specialized_deepcopy(untyped)
        @test copied.du == untyped.du !== copied.du && copied.dual_du == untyped.dual_du !== copied.dual_du
    end
    # Data buffers follow the pointer rule and the methods of their types.
    memory = [3.0, 4.0]
    GC.@preserve memory begin
        borrowed, shared = BorrowedVector(pointer(memory), 2), SharedVector(pointer(memory), 2)
        @test_throws PointerCopyError(BorrowedVector, :address) specialized_deepcopy(build(DiffCache, borrowed, zeros(2)))
        @test_throws PointerCopyError(BorrowedVector, :address) specialized_deepcopy(build(FixedSizeDiffCache, borrowed, zeros(2)))
        @test specialized_deepcopy(build(DiffCache, shared, zeros(2))).du === shared
    end
    # The copy of a data buffer must have the type of the buffer, also when the declared type of
    # the field is abstract.
    for C in (DiffCache, FixedSizeDiffCache)
        T = C{AbstractVector{Int}, Vector{Int}}
        wrong = fieldcount(T) == 4 ? T(WrongVector([1, 2]), [3, 4], W(), true) : T(WrongVector([1, 2]), [3, 4], W())
        @test_throws TypeError specialized_deepcopy(wrong)
    end
    # Union-typed data buffers preserve the cache's concrete type and copy independently.
    FiveArrays = Union{Vector{Float64}, Vector{Float32}, Vector{Int}, Matrix{Float64}, Matrix{Float32}}
    for C in (DiffCache, FixedSizeDiffCache)
        T = C{FiveArrays, Vector{Float64}}
        u_cache = fieldcount(T) == 4 ? T([1.0, 2.0], [3.0, 4.0], W(), true) : T([1.0, 2.0], [3.0, 4.0], W())
        copied_u = specialized_deepcopy(u_cache)
        @test typeof(copied_u) === T && copied_u.du == u_cache.du && copied_u.du !== u_cache.du
    end
end

@testitem "BlockedArray" begin
    using BlockArrays: BlockArrays, BlockedArray

    blocked = BlockedArray([1.0, 2.0, 3.0], [2, 1])
    copied = specialized_deepcopy(blocked)
    @test typeof(copied) === typeof(blocked) === typeof(deepcopy(blocked)) && copied == blocked
    @test copied.blocks !== blocked.blocks && axes(copied, 1).lasts !== axes(blocked, 1).lasts
    copied[1] = 10.0
    @test blocked[1] == 1.0 && copied[BlockArrays.Block(1)] == [10.0, 2.0] && copied[BlockArrays.Block(2)] == [3.0]
end

@testitem "abstract arrays" begin
    using TypesSetup
    using BlockArrays: BlockedArray
    using LinearAlgebra: Diagonal, Symmetric, transpose
    using OffsetArrays: OffsetArray
    using SparseArrays: nonzeros, sparse

    owners = [Owner(i + 10j) for i in 1:3, j in 1:3]
    selection = view(owners, [3, 1], 2:3)
    copied_owners, copied_selection = specialized_deepcopy((owners, selection))
    @test copied_selection[1, 1] === copied_owners[3, 2] !== owners[3, 2]
    @test parent(specialized_deepcopy(selection)) !== owners

    copied_owners, copied_permuted = specialized_deepcopy((owners, PermutedDimsArray(owners, (2, 1))))
    @test copied_permuted[3, 1] === copied_owners[1, 3]

    copied_columns, copied_owners = specialized_deepcopy((eachcol(owners), owners))
    @test copied_columns[2][1] === copied_owners[1, 2]

    shifted = OffsetArray(view(owners, 1:2, 1:2), -1, 5)
    copied = specialized_deepcopy(shifted)
    @test axes(copied) == axes(shifted)
    @test copied[0, 6] !== owners[1, 1] && copied[0, 6].id == owners[1, 1].id

    values = collect(1.0:6.0)
    copied_values, copied_reshaped = specialized_deepcopy((values, reshape(view(values, 2:5), 2, 2)))
    copied_reshaped[1, 1] = 20.0
    @test copied_values[2] == 20.0 && values[2] == 2.0

    matrix = [1.0 2.0; 3.0 4.0]
    copied_matrix, copied_transpose, copied_symmetric = specialized_deepcopy((matrix, transpose(matrix), Symmetric(matrix, :L)))
    copied_matrix[2, 1] = 30.0
    @test copied_transpose[1, 2] == 30.0 && copied_symmetric[1, 2] == 30.0 && matrix[2, 1] == 3.0
    @test specialized_deepcopy(Diagonal([1.0, 2.0])) == Diagonal([1.0, 2.0])

    sparse_matrix = sparse([1, 2], [1, 2], [1.0, 2.0])
    copied = specialized_deepcopy(sparse_matrix)
    nonzeros(copied)[1] = 10.0
    @test copied[1, 1] == 10.0 && sparse_matrix[1, 1] == 1.0

    bits = falses(2, 3)
    bits[1, 2] = true
    copied_bits, copied_row = specialized_deepcopy((bits, view(bits, 1, :)))
    copied_row[2] = false
    @test !copied_bits[1, 2] && bits[1, 2]

    storage = Storage([1.0, 2.0, 3.0])
    copied_left, copied_right = specialized_deepcopy((Window(storage, 1:2), Window(storage, 2:3)))
    copied_left[2] = 20.0
    @test copied_right[1] == 20.0 && storage.data[2] == 2.0

    shared = [1.0, 2.0, 3.0]
    copied = specialized_deepcopy(Any[shared, view(shared, 1:2), shared])
    @test copied[1] === copied[3] !== shared && parent(copied[2]) === copied[1]

    for lazy in (1:5, range(0.0, 1.0; length = 11), Base.OneTo(3), LinRange(0, 1, 5), CartesianIndices((2, 3)))
        @test specialized_deepcopy(lazy) === lazy
    end
    cube = [Owner(i) for i in 1:2, j in 1:2, k in 1:2]
    copied = specialized_deepcopy(cube)
    @test size(copied) == (2, 2, 2) && copied[2, 2, 2].id == 2.0 && copied[2, 2, 2] !== cube[2, 2, 2]
end

@testitem "abstract dicts" begin
    using TypesSetup

    owner = Owner(1.0)
    nested = Base.ImmutableDict(Base.ImmutableDict(owner => [1.0]), Owner(2.0) => [2.0])
    copied = specialized_deepcopy(nested)
    copied_owner = only(k for k in keys(copied) if k.id == 1.0)
    @test copied[copied_owner] == [1.0] && copied_owner !== owner && !haskey(copied, owner)

    keywords = pairs((weights = [1.0, 2.0], owner = owner))
    copied = specialized_deepcopy(keywords)
    @test copied[:weights] == [1.0, 2.0] && copied[:weights] !== keywords[:weights] && copied[:owner] !== owner

    @test specialized_deepcopy(ENV) === ENV

    key = [1, 2]
    copied = specialized_deepcopy(Dict(key => "a"))
    @test copied[key] == "a" && only(keys(copied)) !== key

    cyclic = Dict{String, Any}()
    cyclic["self"] = cyclic
    copied = specialized_deepcopy(cyclic)
    @test copied["self"] === copied !== cyclic

    weights = [1.0]
    first_table, second_table = specialized_deepcopy((Dict("a" => weights), Dict("b" => weights)))
    @test first_table["a"] === second_table["b"] !== weights

    @test specialized_deepcopy(BitSet([1, 5, 100])) == BitSet([1, 5, 100])

    # Stored objectids go stale unless the table is rebuilt.
    table = IdentityTable{Owner, Int}()
    table[owner] = 1
    copied = specialized_deepcopy(table)
    @test !haskey(copied, only(keys(copied)))
    rebuilt = RebuiltIdentityTable{Owner, Int}()
    rebuilt[owner] = 1
    copied, again = specialized_deepcopy((rebuilt, rebuilt))
    @test copied === again && copied[only(keys(copied))] == 1 && !haskey(copied, owner)

    @test_throws PointerCopyError(WeakRef, nothing) specialized_deepcopy(WeakKeyDict(owner => 1))
end

@testitem "situations that need a method" begin
    using TypesSetup, SpecializedDeepcopySetup, FuzzSetup
    using FunctionWrappers: FunctionWrapper
    include(joinpath(@__DIR__, "testfixtures", "examples", "externally_allocated_memory.jl"))
    include(joinpath(@__DIR__, "testfixtures", "examples", "wrapped_mutable_callable.jl"))
    include(joinpath(@__DIR__, "testfixtures", "examples", "result_cache.jl"))
    # Defined locally so `@eval Base.unsafe_convert` does not mutate a shared setup type.
    struct LatePtrLaw
        gain::Int
    end
    (law::LatePtrLaw)(n::Int) = law.gain * n

    # Base.deepcopy keeps the address of C memory, and a method duplicates the memory.
    test_externally_allocated_memory()

    # The strdup copy must survive finalizing the original string owner.
    text = CText("parameters")
    copied, again = specialized_deepcopy((text, text))
    @test copied === again && copied.text != text.text
    finalize(text)
    @test unsafe_string(copied.text) == "parameters"

    # Base leaves an interior pointer aimed at the original array.
    bytes = UInt8[1, 2, 3]
    @test deepcopy(ByteView(bytes, pointer(bytes, 2))).cursor == pointer(bytes, 2)
    @test_throws PointerCopyError(ByteView, :cursor) specialized_deepcopy(ByteView(bytes, pointer(bytes, 2)))
    # The override redirects the pointer into the copied array.
    copied = specialized_deepcopy(OwnedByteView(bytes, pointer(bytes, 2)))
    GC.gc()
    bytes[2] = 0x09
    GC.@preserve copied begin
        @test copied.cursor == pointer(copied.bytes, 2) && unsafe_load(copied.cursor) == 0x02
    end

    # The owner's override explicitly shares pointed-to C objects.
    address = Ptr{Cvoid}(UInt(0x1000))
    @test_throws PointerCopyError(Ptr{Cvoid}, nothing) specialized_deepcopy([address])
    table = PointerTable([address])
    copied = specialized_deepcopy(table)
    @test copied.addresses == [address] && copied.addresses !== table.addresses

    # The extension points the copy of a closure's wrapper at the copied closure.
    let
        weights = [1.0]
        wrapper = FunctionWrapper{Float64, Tuple{Float64}}(x -> weights[1] * x)
        copied, again = specialized_deepcopy((wrapper, wrapper))
        weights[1] = 2.0
        @test copied === again && copied(1.0) == 1.0 && wrapper(1.0) == 2.0
    end
    # A stateful callable, as ModelingToolkit wraps `f(::Real)`, and Base.deepcopy's copy of it.
    test_wrapped_mutable_callable()
    # A copied wrapper whose callable holds another wrapper calls the copied inner state.
    for Twice in (InlineTwice, MutableTwice)
        inner = FunctionWrapper{Float64, Tuple{Float64}}(let w = [3.0]; x -> w[1] * x end)
        outer = FunctionWrapper{Float64, Tuple{Float64}}(Twice(inner))
        copied_outer, copied_inner = specialized_deepcopy((outer, inner))
        @test copied_outer.obj[].inner === copied_inner !== inner
        copied_inner.obj[].w[1] = 5.0
        @test copied_outer(1.0) == 10.0 && outer(1.0) == 6.0 && copied_inner(1.0) == 5.0
    end
    # Memoize the wrapper before following its callable's back-reference.
    law = SelfAwareLaw(nothing)
    wrapper = FunctionWrapper{Float64, Tuple{Float64}}(law)
    law.wrapper = wrapper
    for value in ((wrapper, law), (law, wrapper))
        copied = specialized_deepcopy(value)
        copied_wrapper, copied_law = value[1] isa FunctionWrapper ? copied : reverse(copied)
        @test copied_law.wrapper === copied_wrapper !== wrapper && copied_wrapper.obj[] === copied_law !== law
        @test copied_wrapper(2.0) == 2.0
    end
    # Every traversal order must preserve wrapper, Ref and callable aliases.
    ref = wrapper.obj
    for value in ((wrapper, ref, law), (wrapper, law, ref), (ref, wrapper, law), (ref, law, wrapper), (law, wrapper, ref), (law, ref, wrapper))
        copied = specialized_deepcopy(value)
        copied_wrapper = copied[findfirst(v -> v === wrapper, value)]
        copied_ref = copied[findfirst(v -> v === ref, value)]
        copied_law = copied[findfirst(v -> v === law, value)]
        @test copied_wrapper.obj === copied_ref && copied_ref[] === copied_law && copied_law.wrapper === copied_wrapper
        @test copied_wrapper !== wrapper && copied_ref !== ref && copied_law !== law && copied_wrapper(2.0) == 2.0
        @test copied_wrapper.objptr == convert(Ptr{Cvoid}, Base.unsafe_convert(Ref{SelfAwareLaw}, copied_ref))
    end
    @test specialized_deepcopy(FunctionWrapper{Int, Tuple{Int}}(PlainId(3)))(2) == 6
    @test_throws TypeError specialized_deepcopy(FunctionWrapper{Int, Tuple{Int}}(WrongType(1)))
    # The conversion root need not be a Ref.
    own = FunctionWrapper{Int, Tuple{Int}}(OwnRootLaw(3))
    copied = specialized_deepcopy(own)
    @test copied.obj isa OwnRootLaw && copied.obj !== own.obj && copied(2) == 6
    copied.obj.gain = 5
    @test copied(2) == 10 && own(2) == 6
    # Custom roots defer pointer conversion until the first call, after the cycle is complete.
    rooted = FunctionWrapper{Int, Tuple{Int}}(RootedLaw(3))
    rooted.obj.wrapper = rooted
    for value in ((rooted, rooted.obj), (rooted.obj, rooted))
        copied = specialized_deepcopy(value)
        copied_wrapper, copied_root = value[1] isa FunctionWrapper ? copied : reverse(copied)
        @test copied_wrapper.obj === copied_root && copied_root.wrapper === copied_wrapper && copied_root !== rooted.obj
        @test copied_wrapper.ptr == C_NULL
        @test copied_wrapper(2) == 6
        @test copied_wrapper.objptr == convert(Ptr{Cvoid}, Base.unsafe_convert(Ref{RootedLaw}, copied_root))
    end
    # Array storage can move during copying; defer conversion for both callable layouts and orders.
    for law in (ArrayRootLaw(3, nothing), ImmutableArrayRootLaw(3, Ref{Any}()))
        wrapper = FunctionWrapper{Int, Tuple{Int}}(law)
        law isa ArrayRootLaw ? (law.back = wrapper) : (law.back[] = wrapper)
        for value in ((wrapper, wrapper.obj), (wrapper.obj, wrapper))
            copied = specialized_deepcopy(value)
            copied_wrapper, copied_root = value[1] isa FunctionWrapper ? copied : reverse(copied)
            @test copied_wrapper.obj === copied_root && copied_root.x !== wrapper.obj.x && copied_root.x[1] !== law
            @test copied_wrapper.ptr == C_NULL && copied_wrapper.objptr == C_NULL
            @test copied_wrapper(2) == 6
            @test copied_wrapper.objptr == convert(Ptr{Cvoid}, Base.unsafe_convert(Ref{typeof(law)}, copied_root))
        end
    end
    # Defer conversion through an enclosing, still-incomplete storage object.
    stored = FunctionWrapper{Int, Tuple{Int}}(StoredLaw(3))
    stored.obj.storage.wrapper = stored
    copied_storage, copied_wrapper = specialized_deepcopy((stored.obj.storage, stored))
    @test copied_wrapper.obj.storage === copied_storage && copied_storage.wrapper === copied_wrapper
    @test copied_wrapper.ptr == C_NULL && copied_wrapper(2) == 6
    @test copied_wrapper.objptr == convert(Ptr{Cvoid}, Base.unsafe_convert(Ref{StoredLaw}, copied_wrapper.obj))
    # Plain roots bypass overrides.
    static = FunctionWrapper{Int, Tuple{Int}}(StaticLaw())
    copied = specialized_deepcopy(static)
    @test copied.obj === static.obj && copied(3) == 6
    # A cycle reaches the Ref of a boxed immutable callable first. Filling the unfinished Ref
    # copy would point the wrapper at a box that the Ref copy then replaces.
    gain = LawGain(nothing, 3)
    boxed = FunctionWrapper{Int, Tuple{Int}}(BoxedLaw(gain, [1]))
    gain.wrapper = boxed
    @test !Base.allocatedinline(BoxedLaw)
    for value in ((boxed.obj, boxed), (boxed.obj, gain, boxed))
        copied = specialized_deepcopy(value)
        copied_ref, copied_wrapper = first(copied), last(copied)
        @test copied_wrapper.obj === copied_ref && copied_ref[].state.wrapper === copied_wrapper
        GC.gc()
        gain.gain = 5
        @test copied_wrapper(2) == 6
        @test copied_wrapper.objptr == convert(Ptr{Cvoid}, Base.unsafe_convert(Ref{BoxedLaw}, copied_ref))
        gain.gain = 3
    end
    # Custom Ref conversion must wait: copying the state first reaches the wrapper while
    # the copied state still holds the original callable.
    stateful = FunctionWrapper{Int, Tuple{Int}}(Fuzz.StateLaw(3))
    state = stateful.obj[]
    state.wrapper = stateful
    for value in ((stateful, state), (state, stateful))
        copied = specialized_deepcopy(value)
        copied_wrapper, copied_state = value[1] isa FunctionWrapper ? copied : reverse(copied)
        @test copied_wrapper.ptr == C_NULL && copied_wrapper.obj[] === copied_state && copied_state.wrapper === copied_wrapper
        GC.gc()
        @test copied_wrapper(2) == 6
        @test copied_wrapper.objptr == convert(Ptr{Cvoid}, Base.unsafe_convert(Ref{Fuzz.StateLaw}, copied_wrapper.obj))
        @test copied_wrapper.objptr != stateful.objptr
    end
    # Defer custom pointer conversion for Base.cconvert's Ref too.
    own_conversion = specialized_deepcopy(FunctionWrapper{Int, Tuple{Int}}(PtrLaw(3)))
    @test own_conversion.ptr == C_NULL && own_conversion(2) == 6
    # A newer conversion method is visible only to callers in the newer world.
    late_fw = FunctionWrapper{Int, Tuple{Int}}(LatePtrLaw(3))
    old_world = Base.get_world_counter()
    before_override = specialized_deepcopy(late_fw)
    @test before_override.ptr != C_NULL && before_override(2) == 6
    @eval Base.unsafe_convert(::Type{Ptr{LatePtrLaw}}, r::Base.RefValue{LatePtrLaw}) = Ptr{LatePtrLaw}(pointer_from_objref(r))
    after_override = Base.invokelatest(specialized_deepcopy, late_fw)
    @test after_override.ptr == C_NULL && Base.invokelatest(after_override, 2) == 6
    @test Base.invoke_in_world(old_world, specialized_deepcopy, late_fw).ptr != C_NULL
    # Check the actual RefValue type parameter rather than overridable `eltype(root)`.
    custom_eltype_fw = FunctionWrapper{Int, Tuple{Int}}(CustomEltypeLaw(7))
    copied_custom_eltype = specialized_deepcopy(custom_eltype_fw)
    @test copied_custom_eltype.ptr == C_NULL && copied_custom_eltype(2) == custom_eltype_fw(2) == 14
    empty_root = FunctionWrapper{Int, Tuple{Int}}(EmptyRootLaw())
    copied_empty = specialized_deepcopy(empty_root)
    @test copied_empty.obj !== empty_root.obj && !isassigned(copied_empty.obj)
    @test Fuzz.check(empty_root, copied_empty) === nothing
    @test copied_empty(2) == 2
    @test Fuzz.check(empty_root, copied_empty) === nothing
    copied_empty.obj[] = EmptyRootLaw[]
    @test Fuzz.check(empty_root, copied_empty) !== nothing
    gain_root = FunctionWrapper{Int, Tuple{Int}}(RootGain(Int8(2)))
    for root_first in (true, false)
        pair = root_first ? (gain_root.obj, gain_root) : (gain_root, gain_root.obj)
        copied = specialized_deepcopy(pair)
        ref, wrapper = root_first ? copied : reverse(copied)
        @test wrapper.obj === ref !== gain_root.obj && wrapper(2) == 6 && gain_root(2) == 4
    end
    # An inline callable holding a reference back to its wrapper must be copied once when the
    # cycle visits the Ref first: unsafe_convert uses the Ref's inline address without reading `x`.
    inline_box = Any[nothing]
    inline_fw = FunctionWrapper{Int, Tuple{Int}}(InlineRefLaw(inline_box, 3))
    inline_box[1] = inline_fw
    @test Base.allocatedinline(InlineRefLaw)
    INLINE_REF_LAW_CALLS[] = 0
    copied_ref, copied_fw = specialized_deepcopy((inline_fw.obj, inline_fw))
    @test INLINE_REF_LAW_CALLS[] == 1
    @test copied_fw.obj === copied_ref && copied_ref[].box[1] === copied_fw && copied_fw !== inline_fw
    GC.gc()
    @test copied_fw(2) == 6 && copied_fw.objptr == convert(Ptr{Cvoid}, Base.unsafe_convert(Ref{InlineRefLaw}, copied_ref))
    # Base.cconvert initializes the Ref, so these callables can run their copy methods.
    handle = SharedHandle(Ptr{Cvoid}(UInt(0x1000)))
    gain_fw = FunctionWrapper{Float64, Tuple{Float64}}(HandleGain(handle, 2.5))
    copied_gain = specialized_deepcopy(gain_fw)
    @test copied_gain.obj !== gain_fw.obj && copied_gain.obj[] === HandleGain(handle, 2.5) && copied_gain(2.0) == 5.0
    @test specialized_deepcopy(FunctionWrapper{Float64, Tuple{Float64}}(handle_closure(handle, 3.0)))(1.0) == 3.0
    @test specialized_deepcopy(FunctionWrapper{Int, Tuple{Int}}(BumpedGain(Int8(2))))(1) == 3
    # A Ref outside a wrapper keeps the rule for fields that a constructor can leave unset.
    @test_throws PointerCopyError(Base.RefValue{HandleGain}, :x) specialized_deepcopy(Ref(HandleGain(handle, 1.0)))

    # Rebuild indexes derived from copied object identities.
    owners = [Owner(1.0), Owner(2.0)]
    stale = specialized_deepcopy(StaleOwnerIndex(owners))
    @test !haskey(stale.slots, objectid(stale.owners[2]))
    copied = specialized_deepcopy(OwnerIndex(owners))
    @test copied.owners[2] !== owners[2] && copied.slots[objectid(copied.owners[2])] == 2

    # Only the override runs the numbering constructor again.
    ticket = Ticket()
    @test specialized_deepcopy(ticket).number == ticket.number
    numbered = NumberedTicket()
    copied = specialized_deepcopy(numbered)
    @test copied.number != numbered.number && copied.number == TICKET_COUNT[]

    # Share the stream explicitly instead of copying its internal C handle.
    mktemp() do path, io
        @test deepcopy(io).handle == io.handle
        @test_throws PointerCopyError(IOStream, :handle) specialized_deepcopy(LoggerWithoutMethod(io, 1))
        copied = specialized_deepcopy(Record(Logger(io, 1)))
        print(copied.value.io, "shared")
        flush(io)
        @test copied.value.io === io && read(path, String) == "shared"
    end

    # The method clears the cache instead of copying weak keys.
    test_result_cache()

    # Registry's assertion removes dispatch; the trim suite also tests the unhandled abstract field.
    @test specialized_deepcopy(Registry(Owner(3.0))).owner.id == 3.0
end

@testitem "Julia internals" begin
    using TypesSetup, SpecializedDeepcopySetup
    using FunctionWrappers: FunctionWrapper

    # `n_uninitialized` counts the last fields that a constructor can leave undefined.
    @test (Owner.name.n_uninitialized, Lazy.name.n_uninitialized, Prefix.name.n_uninitialized) == (0, 1, 2)
    @test SpecializedDeepcopy._may_be_undefined(Lazy, 2) && !SpecializedDeepcopy._may_be_undefined(Lazy, 1)
    # Inline bits Unions are always defined; inline references and atomic Unions can be undefined.
    @test !SpecializedDeepcopy._may_be_undefined(UnionTail, 2)
    @test SpecializedDeepcopy._may_be_undefined(LateTuple, 1)
    @test SpecializedDeepcopy._may_be_undefined(AtomicUnionTail, 2)
    @test specialized_deepcopy(UnionTail(1)).id == 1
    copied = specialized_deepcopy(AtomicUnionTail(1))
    @test copied.id == 1 && !isdefined(copied, :tag, :sequentially_consistent)
    tail = AtomicUnionTail(1)
    @atomic tail.tag = 2
    @test (@atomic specialized_deepcopy(tail).tag) == 2

    # Skip `isdefined` on an uninhabited field: after another field check, it breaks Julia 1.13 inference.
    for T in (RefThenNever, MutableRefThenNever)
        @test only(Base.return_types(specialized_deepcopy, (T,))) === T
        copied = specialized_deepcopy(T(1, [2.0]))
        @test copied.id == 1 && copied.weights == [2.0] && !isdefined(copied, :value)
        @test !isdefined(specialized_deepcopy(T(1)), :weights)
    end

    # Only the outer union tag is initialized when the constructor omits the field.
    @test SpecializedDeepcopy._unset_type(AtomicPair, 2) === SpecializedDeepcopy._unset_type(UnsetPair, 2) === UnionPair
    @test SpecializedDeepcopy._unset_type(MutableUnsetInlineUnion, 2) === SpecializedDeepcopy._unset_type(ImmutableUnsetInlineUnion, 2) === InlineUnionA
    @test SpecializedDeepcopy._unset_type(MutableUnsetMixedUnion, 2) === InlineUnionA
    @test SpecializedDeepcopy._unset_type(UnsetPair, 1) === SpecializedDeepcopy._unset_type(TaggedHolder, 1) === nothing
    @test all(p -> specialized_deepcopy(p).id == p.id, [AtomicPair(i) for i in 1:1000])
    @test (@atomic specialized_deepcopy(AtomicPair(1, (a = 2, b = Int8(3)))).pair) === UnionPair((2, Int8(3)))
    @test [p.id for p in specialized_deepcopy([UnsetPair(i) for i in 1:1000])] == 1:1000
    for T in (MutableUnsetInlineUnion, ImmutableUnsetInlineUnion, MutableUnsetMixedUnion)
        @test specialized_deepcopy(T(1)).id == 1
        @test specialized_deepcopy(T(1, InlineUnionA(Int8(7)))).pair === InlineUnionA(Int8(7))
    end
    for T in (MutableUnsetInlineUnion, ImmutableUnsetInlineUnion)
        @test specialized_deepcopy(T(1, InlineUnionB(Int32(8)))).pair === InlineUnionB(Int32(0))
    end
    @test specialized_deepcopy(MutableUnsetMixedUnion(1, InlineUnionPtr(Int8(9)))).pair === InlineUnionPtr(Int8(9))
    @test_throws PointerCopyError(Ptr{Cvoid}, nothing) specialized_deepcopy(MutableUnsetMixedUnion(1, InlineUnionPtr(Ptr{Cvoid}(UInt(0x1000)))))
    # An undefined optional prefix on an immutable struct returns before reaching a later pointer field.
    unset_prefix = specialized_deepcopy(PrefixBeforePtr(5))
    @test unset_prefix.id == 5 && !isdefined(unset_prefix, :weights)
    @test_throws PointerCopyError(PrefixBeforePtr, :ptr) specialized_deepcopy(PrefixBeforePtr(5, [1.0], Ptr{Cvoid}(UInt(0x1000))))
    # Copying an already-deferred Base-RefValue FunctionWrapper preserves deferred initialization.
    deferred_gain = LawGain(nothing, 4)
    deferred_fw = FunctionWrapper{Int, Tuple{Int}}(BoxedLaw(deferred_gain, [1]))
    deferred_gain.wrapper = deferred_fw
    lazy_boxed = specialized_deepcopy((deferred_fw.obj, deferred_fw))[2]
    @test lazy_boxed.ptr == C_NULL && lazy_boxed.objptr == C_NULL
    recopied_lazy = specialized_deepcopy(lazy_boxed)
    @test recopied_lazy.ptr == C_NULL && recopied_lazy.objptr == C_NULL && recopied_lazy(3) == 12
    # Symbol arrays (including unassigned holes) and Symbol-valued Dicts/IdDicts preserve holes and independence.
    sym_holes = Vector{Symbol}(undef, 3)
    sym_holes[1] = :first
    sym_holes[3] = :third
    copied_syms = specialized_deepcopy(sym_holes)
    @test copied_syms !== sym_holes && copied_syms[1] === :first && !isassigned(copied_syms, 2) && copied_syms[3] === :third
    sym_iddict = IdDict{Symbol, Union{Nothing, Symbol}}(:a => :b, :c => nothing)
    copied_sym_iddict = specialized_deepcopy(sym_iddict)
    @test copied_sym_iddict !== sym_iddict && copied_sym_iddict == sym_iddict

    # Under --compile=min, `new` requires the fields initialized by every constructor.
    # Supply those fields when allocating the copy.
    code = """
        using SpecializedDeepcopy
        mutable struct Node
            label::String
            next::Union{Nothing, Node}
        end
        node = Node("loop", nothing)
        node.next = node
        copied = specialized_deepcopy((node, [node], Dict(1 => node)))
        print(copied[1].next === copied[1] === copied[2][1] === copied[3][1] !== node)
        """
    @test run_isolated(code, `--compile=min`) == "true"
    # Without compiled modules, Julia 1.12 and later resolve the bindings of a generated function
    # in source order; the @cfunction of the table check needs its function defined first.
    @test run_isolated("using SpecializedDeepcopy; print(specialized_deepcopy(Dict([1] => 2))[[1]])", `--compiled-modules=no`) == "2"

    # The recursion relation is set on the loaded, precompiled package.
    @test all(m -> isdefined(m, :recursion_relation) && m.recursion_relation === SpecializedDeepcopy._copy_recursion_ends,
        methods(SpecializedDeepcopy._copy_value))
    @test SpecializedDeepcopy._type_depth(Union{Int, Vector{Vector{Int}}}) == 3
    @test SpecializedDeepcopy._type_depth(Vector) == 1

    # A zero-field mutable object still needs a distinct, memoized copy.
    token = Token()
    copied, again = specialized_deepcopy((token, token))
    @test copied === again !== token
    # Builtins with hidden contents need explicit methods rather than field copying.
    @test all(SpecializedDeepcopy._has_hidden_contents, (Core.SimpleVector, String, Symbol, Module))
    @test SpecializedDeepcopy._has_hidden_contents(Vector{Int}) == !isdefined(Base, :Memory)
    @test !SpecializedDeepcopy._has_hidden_contents(Token) && !SpecializedDeepcopy._has_hidden_contents(Owner)
    @test_throws ArgumentError SpecializedDeepcopy._copy_by_fields(Core.svec(1), IdDict{Any, Any}())
    vector = Core.svec(1, [2.0])
    copied, again = specialized_deepcopy((vector, vector))
    @test copied === again !== vector && copied[1] == 1 && copied[2] == [2.0] && copied[2] !== vector[2]
    # Empty SimpleVector singleton stays untouched without populating `copies`.
    svec_copies = IdDict{Any, Any}()
    @test specialized_deepcopy(Core.svec(), svec_copies) === Core.svec() && isempty(svec_copies)
    # Cycles through a SimpleVector keep one copied SimpleVector identity (`get!`), matching Base.GenericCondition.
    svec_node = SvecNode(Core.svec())
    cyclic_sv = Core.svec(svec_node, SvecTag(0))
    svec_node.sv = cyclic_sv
    SVEC_TAG_CALLS[] = 0
    copied_sv = specialized_deepcopy(cyclic_sv)
    @test copied_sv === copied_sv[1].sv && copied_sv[2] === copied_sv[1].sv[2]
    svec_node2 = SvecNode(Core.svec())
    cyclic_sv2 = Core.svec(SvecTag(0), svec_node2)
    svec_node2.sv = cyclic_sv2
    copied_sv2 = specialized_deepcopy(cyclic_sv2)
    @test copied_sv2 === copied_sv2[2].sv && copied_sv2[1] === copied_sv2[2].sv[1]
    large_sv = Core.svec(collect(1:1000)...)
    @test specialized_deepcopy(large_sv) == large_sv

    # Top-level 1-arg copies of plain values and Symbols avoid allocating `copies`.
    allocs_1arg(v::T) where {T} = (specialized_deepcopy(v); @allocated specialized_deepcopy(v))
    for val in (42, (1.0, 2.0), :sym)
        @test specialized_deepcopy(val) === val
        @test allocs_1arg(val) == 0
    end

    # Const fields go through `jl_set_nth_field`.
    fixed = Fixed(1, 2, [3.0])
    copied = specialized_deepcopy(fixed)
    @test (copied.id, copied.tag, copied.weights) == (1, 2, [3.0]) && copied.weights !== fixed.weights
    @test specialized_deepcopy(Fixed(1, nothing, Float64[])).tag === nothing
    @test !isdefined(specialized_deepcopy(ConstLater()), :weights)

    # Check undefined and initialized atomic reference fields.
    @test !isdefined(specialized_deepcopy(AtomicLater()), :weights)
    later = AtomicLater()
    @atomic later.weights = [1.0]
    copied = specialized_deepcopy(later)
    @test (@atomic copied.weights) == [1.0] && (@atomic copied.weights) !== (@atomic later.weights)

    # Expand Unions and tuple variants only within MAX_SPLIT_TYPES.
    concrete_types = SpecializedDeepcopy._concrete_types
    @test Set(concrete_types(Union{Nothing, Int})) == Set([Nothing, Int])
    @test Set(concrete_types(Tuple{Float64, Union{Missing, Float64}})) == Set([Tuple{Float64, Missing}, Tuple{Float64, Float64}])
    @test length(concrete_types(Union{Nothing, Tuple{Int, Union{Missing, Int}}})) == 3
    @test length(concrete_types(Union{Nothing, Int, Float64, String, Owner})) == 5
    @test concrete_types(AbstractVector{Float64}) === nothing && concrete_types(Tuple{Vararg{Int}}) === nothing
    @test length(concrete_types(Tuple{ntuple(_ -> Union{Missing, Int}, 4)...})) == 16
    @test concrete_types(Tuple{ntuple(_ -> Union{Missing, Int}, 5)...}) === nothing
    # 2^63 variants overflow a signed 64-bit count.
    @test concrete_types(Tuple{ntuple(_ -> Union{Missing, Int}, 63)...}) === nothing
    wide = Wide(ntuple(_ -> missing, 63))
    @test specialized_deepcopy(wide).values === wide.values

    # Split concrete Union alternatives; leave abstract alternatives to dispatch.
    @test specialized_deepcopy(ThreeWay(Owner(1.0))).value.id == 1.0
    @test specialized_deepcopy(ThreeWay(2)).value == 2
    @test specialized_deepcopy(ThreeWay(nothing)).value === nothing
    @test specialized_deepcopy(FiveWay(Owner(1.0))).value.id == 1.0
    @test specialized_deepcopy(FiveWay("text")).value == "text"
    @test specialized_deepcopy(OptionalVector(view([1.0, 2.0], 1:1))).data == [1.0]

    @test_throws PointerCopyError(Cwstring, nothing) specialized_deepcopy(reinterpret(Cwstring, C_NULL))
    llvm_pointer = reinterpret(Core.LLVMPtr{Float32, 1}, C_NULL)
    @test_throws PointerCopyError(typeof(llvm_pointer), nothing) specialized_deepcopy(llvm_pointer)
    # An abstract slot reuses boxed numbers and singletons without dispatch, but not a pointer.
    @test_throws PointerCopyError(typeof(llvm_pointer), nothing) specialized_deepcopy(Any[llvm_pointer])
    @test_throws PointerCopyError(Cwstring, nothing) specialized_deepcopy(Ref{Any}(reinterpret(Cwstring, C_NULL)))
    boxed = Any[1, 2.0, 'c', nothing, missing, sin, Val(1), big(1)]
    copied = specialized_deepcopy(boxed)
    @test all(copied[i] === boxed[i] for i in 1:7) && copied[8] == boxed[8] && copied[8] !== boxed[8]
    # An immutable value with only reused fields is its own copy.
    @test SpecializedDeepcopy._copy_by_fields_expr(Tuple{Symbol, Union{Nothing, Int}}) === :x
    @test SpecializedDeepcopy._copy_by_fields_expr(Tuple{Symbol, Vector{Int}}) !== :x

    # The Base types that `Base.deepcopy_internal` shares or rebuilds.
    reference = GlobalRef(Base, :sin)
    @test specialized_deepcopy(reference) === reference
    method = first(methods(sin))
    @test specialized_deepcopy(method) === method
    instance = first(Base.method_instances(sin, (Float64,), Base.get_world_counter()))
    @test specialized_deepcopy(instance) === instance
    spin = Threads.SpinLock()
    lock(spin)
    @test !islocked(specialized_deepcopy(spin))
    unlock(spin)
    event = Threads.Event()
    notify(event)
    copied = specialized_deepcopy(event)
    wait(copied)
    @test copied !== event && copied.notify.lock !== event.notify.lock
    semaphore = Base.Semaphore(2)
    Base.acquire(semaphore)
    copied = specialized_deepcopy(semaphore)
    Base.acquire(copied)
    @test copied.curr_cnt == 2 && semaphore.curr_cnt == 1
    # A channel's conditions share one lock, and so do the conditions of its copy.
    channel = Channel{Int}(4)
    put!(channel, 1)
    copied = specialized_deepcopy(channel)
    put!(copied, 2)
    @test take!(copied) == 1 && take!(copied) == 2 && take!(channel) == 1 && !isready(channel)
    @test copied.cond_take.lock === copied.cond_put.lock !== channel.cond_take.lock

    # Arrays with spare capacity, with an offset in their storage, and without elements.
    grown = Owner[]
    sizehint!(grown, 10)
    push!(grown, Owner(1.0))
    @test only(specialized_deepcopy(grown)).id == 1.0
    # A plain Union copies in bulk. A struct with a Union field copies only live elements.
    grown_union = Union{Missing, Float64}[1.0, missing]
    grown_inline = [Some{Union{Int8, UInt8}}(Int8(1))]
    sizehint!(grown_union, 64)
    sizehint!(grown_inline, 64)
    @test isequal(specialized_deepcopy(grown_union), grown_union) && specialized_deepcopy(grown_inline) == grown_inline
    shortened = [Owner(1.0), Owner(2.0), Owner(3.0)]
    deleteat!(shortened, 1)
    copied = specialized_deepcopy(shortened)
    push!(copied, Owner(4.0))
    @test length(copied) == 3 && copied[1].id == 2.0 && length(shortened) == 2
    emptied = [Owner(1.0)]
    empty!(emptied)
    @test isempty(specialized_deepcopy(emptied)) && isempty(specialized_deepcopy(Owner[]))

    # Memory and MemoryRef exist from Julia 1.11.
    @static if isdefined(Base, :Memory)
        memory = Memory{Owner}(undef, 3)
        memory[1] = Owner(1.0)
        memory[3] = memory[1]
        copied_memory, copied_reference = specialized_deepcopy((memory, memoryref(memory, 3)))
        @test !isassigned(copied_memory, 2) && copied_memory[1] === copied_memory[3] !== memory[1]
        @test copied_reference[] === copied_memory[3]
        @test specialized_deepcopy(Memory{Float64}(undef, 0)) isa Memory{Float64}
    end
end

@testitem "recursion relation" begin
    using TypesSetup, FuzzSetup
    # Reserve this type family for the inference test to avoid earlier cached specializations.
    mutable struct Layer{T}
        value::T
    end
    @generated nested_layers(x, ::Val{N}) where {N} = foldl((ex, _) -> :(Layer($ex)), 1:N; init = :x)

    signature(T) = Tuple{typeof(SpecializedDeepcopy._copy_value), T, IdDict{Any, Any}}
    ends(T) = SpecializedDeepcopy._copy_recursion_ends(nothing, nothing, signature(T), signature(Owner))
    # Record nested k times around an Owner has type depth k + 1.
    nested_type(k) = typeof(nested_records(Owner(0.0), Val(k)))
    limit = SpecializedDeepcopy.MAX_INFERRED_TYPE_DEPTH
    @test ends(nested_type(limit - 1))
    @test !ends(nested_type(limit))

    # Log actual inference calls using uncached Layer types: no refusal at the bound,
    # one refusal just beyond it.
    refused = Any[]
    logged(method, callee, sig, earlier) = begin
        ok = SpecializedDeepcopy._copy_recursion_ends(method, callee, sig, earlier)
        ok || push!(refused, sig)
        ok
    end
    method = only(methods(SpecializedDeepcopy._copy_value))
    method.recursion_relation = logged
    try
        for (k, refusals) in ((limit, 0), (limit + 1, 1))
            empty!(refused)
            value = (nested_layers(Owner(0.0), Val(k)),)
            Base.code_typed(SpecializedDeepcopy._copy_value, (typeof(value), IdDict{Any, Any}))
            @test length(refused) == refusals
            @test all(sig -> SpecializedDeepcopy._type_depth(Base.unwrap_unionall(sig).parameters[2]) == limit + 1, refused)
        end
    finally
        method.recursion_relation = SpecializedDeepcopy._copy_recursion_ends
    end
end

@testitem "limits shared with Base.deepcopy" begin
    using TypesSetup, SpecializedDeepcopySetup
    using SharedArrays: SharedArray, sdata

    copiers = (specialized_deepcopy, deepcopy)
    # Both implementations are recursive: 1000 nodes copy, and a million overflow the stack of a fresh process.
    chain(n) = foldl((next, _) -> Node("node", next), 1:n; init = nothing)
    length_of(node) = (n = 0; while node !== nothing; n += 1; node = node.next; end; n)
    @test all(copier -> length_of(copier(chain(1000))) == 1000, copiers)
    # Each overflow runs in a process of its own: after a stack overflow, the state of the process can
    # be corrupt (see JuliaLang/julia#46870). On Windows, the process can also end at the overflow
    # without an error, and the test accepts that there.
    for copier in (:specialized_deepcopy, :deepcopy)
        code = """
            using SpecializedDeepcopy
            include($(repr(joinpath(@__DIR__, "testfixtures", "types.jl"))))
            function overflow(copy, value)
                try
                    copy(value)
                    return "copied"
                catch e
                    return string(nameof(typeof(e)))
                end
            end
            long = foldl((next, _) -> Node("node", next), 1:1_000_000; init = nothing)
            print(overflow($copier, long))
            flush(stdout)
            """
        finished, output = run_outcome(code)
        @test (finished, output) == (true, "StackOverflowError") ||
            (Sys.iswindows() && !finished && output in ("", "StackOverflowError"))
    end
    # A method that returns the wrong type, and a module.
    for copier in copiers
        @test_throws TypeError copier(Misfit(1))
        @test_throws TypeError copier(MisfitHolder(Misfit(1)))
        @test_throws TypeError copier([Misfit(1)])
        @test_throws ErrorException copier(Base)
        @test_throws ErrorException copier((1, Base))
    end
    # A reshape and the sdata array use the segment of the original SharedArray, but not of its copy.
    array = SharedArray{Float64}(2; pids = [1])
    array .= 0.0
    for copier in copiers
        copied, backing, shaped = copier((array, sdata(array), reshape(array, 1, 2)))
        copied[1] = 9.0
        @test backing[1] == 0.0 && shaped[1] == 0.0
    end
    # From Julia 1.11, neither implementation copies a GenericMemory other than Memory. This
    # package raises a PointerCopyError that names the field. Base.deepcopy raises a TypeError,
    # or an ErrorException where Base marks the types that only the runtime can allocate, as
    # in Julia 1.15.
    @static if isdefined(Base, :AtomicMemory)
        atomic = Base.AtomicMemory{Int}(undef, 2)
        @test_throws PointerCopyError(Base.AtomicMemory{Int}, :ptr) specialized_deepcopy(atomic)
        @test_throws (isdefined(Base, :datatype_hashiddenfields) ? ErrorException : TypeError) deepcopy(atomic)
        message = sprint(showerror, PointerCopyError(Base.AtomicMemory{Int}, :ptr))
        @test occursin("`ptr`", message) && occursin("specialized_deepcopy_internal", message)
    end
end

@testitem "limits that differ from Base.deepcopy" begin
    using TypesSetup
    include(joinpath(@__DIR__, "testfixtures", "examples", "cyclic_key.jl"))

    # A key whose hash reads a field that the copy has not finished: Base.deepcopy crashes the
    # process, and this package completes, with a method that fixes the key's table.
    test_cyclic_key()

    # From Julia 1.11, Base.deepcopy keeps the stale objectids of the original members in the
    # index of the copied IdSet.
    members = [Owner(Float64(i)) for i in 1:5]
    set = Base.IdSet{Owner}(members)
    storage = getfield(set, 1)  # the IdDict before Julia 1.11, the member list from 1.11
    copied, copied_storage = specialized_deepcopy((set, storage))
    @test length(copied) == 5 && all(m -> m in copied, collect(copied)) && !any(m -> m in copied, members)
    @test (getfield(copied, 1) === copied_storage) == (VERSION < v"1.11")
    base_copied, base_storage = deepcopy((set, storage))
    @test getfield(base_copied, 1) === base_storage
    @test all(m -> m in base_copied, collect(base_copied)) == (VERSION < v"1.11")
end

@testitem "fuzz oracle" begin
    using TypesSetup, SpecializedDeepcopySetup, FuzzSetup
    using FunctionWrappers: FunctionWrapper
    using Random: Xoshiro

    vector = [1.0]
    @test Fuzz.check(vector, vector) !== nothing
    @test Fuzz.check((vector, vector), ([1.0], [1.0])) !== nothing
    @test Fuzz.check((vector, [1.0]), let other = [1.0]; (other, other) end) !== nothing
    @test Fuzz.check(vector, [1.0]) === nothing
    shadowed = Base.ImmutableDict(Base.ImmutableDict(1 => [2]), 1 => [3])
    @test Fuzz.check(shadowed, specialized_deepcopy(shadowed)) === nothing
    @test Fuzz.check(shadowed, Base.ImmutableDict(Base.ImmutableDict(1 => [9]), 1 => [3])) !== nothing
    set = Set([1])
    @test Fuzz.check(set, set) !== nothing
    # With `trim`, the generator keeps the 16 tuple types of `wide_tuple(4)` out of a Union, which
    # would exceed the split limit and fail the trim build of a fixed seed on Julia 1.12 and later.
    wide_in_union(ex) = ex isa Expr && ((ex.head === :curly && ex.args[1] === :Union &&
        any(arg -> arg === Fuzz.wide_tuple(4), ex.args)) || any(wide_in_union, ex.args))
    draws(trim) = (Fuzz.random_type(Xoshiro(seed), DataType[], :Self, 2; trim, methods = true) for seed in 1:5000)
    @test any(wide_in_union, draws(false)) && !any(wide_in_union, draws(true))
    # The generator sets every field, Ref content and array element whose unset state `isdefined`
    # cannot see, because that state holds arbitrary bytes. An unset array element shows the state
    # for a type. An uninitialized mutable object, as Base.deepcopy allocates one, shows it for a
    # field, which can be atomic. An immutable object with unset required fields is invalid.
    unseen = Any[]
    fuzz_types = [FUZZ_FAMILY; FUZZ_METHOD_FAMILY; FUZZ_TRIM_FAMILY]
    listed = Any[Int, Nothing, Union{Nothing, Int}, Some{Union{Int8, UInt8}}, Tuple{Float64, Union{Missing, Float64}},
        Some{Vector{Int}}, Union{Nothing, Vector{Int}}, Owner]
    for F in unique([listed; [F for T in fuzz_types for F in fieldtypes(T)]])
        isassigned(Vector{F}(undef, 1), 1) && !Fuzz.inline_type(F) && push!(unseen, F)
        isdefined(Base.RefValue{F}(), :x) && !Fuzz.inline_type(F) && push!(unseen, Base.RefValue{F})
    end
    for T in filter(ismutabletype, fuzz_types), j in 1:fieldcount(T)
        unset = ccall(:jl_new_struct_uninit, Any, (Any,), T)
        isdefined(unset, j, Fuzz.order(T, j)...) && !Fuzz.inline(T, j) && push!(unseen, (T, j))
    end
    @test isempty(unseen) && Fuzz.inline_type(Some{Union{Int8, UInt8}}) && !Fuzz.inline_type(Some{Vector{Int}})
    # The oracle expects a bits copy exactly where the package makes one, and the generator leaves no
    # field unset whose values the copy rejects.
    @test all(T -> all(j -> Fuzz.unset_type(T, j) === SpecializedDeepcopy._unset_type(T, j), 1:fieldcount(T)), fuzz_types)
    optional_fields(T) = (fieldcount(T) - T.name.n_uninitialized + 1):fieldcount(T)
    @test !any(T -> any(j -> Fuzz.rejected_when_unset(fieldtype(T, j)), optional_fields(T)), fuzz_types)
    # A wrapper awaiting its first call must itself be copyable.
    rooted = FunctionWrapper{Int, Tuple{Int}}(RootedLaw(3))
    rooted.obj.wrapper = rooted
    lazy = specialized_deepcopy((rooted.obj, rooted))[2]
    @test lazy.ptr == C_NULL && Fuzz.check(lazy, specialized_deepcopy(lazy)) === nothing
    # Undefined fields must not hide later initialized fields from the oracle.
    gapped, other, sharing = Gapped(), Gapped(), Gapped()
    gapped.second = [1]
    other.second = [9]
    sharing.second = gapped.second
    @test Fuzz.check(gapped, other) !== nothing && Fuzz.check(gapped, sharing) !== nothing
    @test Fuzz.check(gapped, specialized_deepcopy(gapped)) === nothing
    @static if isdefined(Base, :Memory)
        # Reject original-storage sharing and lost aliases; accept one independent shared Memory.
        flat = [1, 2]
        @test Fuzz.check(flat, reshape(reshape(flat, 1, 2), 2)) !== nothing
        @test Fuzz.check((flat, reshape(flat, 1, 2)), (copy(flat), copy(reshape(flat, 1, 2)))) !== nothing
        @test Fuzz.check((flat, reshape(flat, 1, 2)), let other = copy(flat); (other, reshape(other, 1, 2)) end) === nothing
        # Arrays keep their offsets into a shared Memory.
        segment(memory, i) = Base.wrap(Array, memoryref(memory, i), (1,))
        memory, other_memory = fill!(Memory{Int}(undef, 2), 1), fill!(Memory{Int}(undef, 2), 1)
        segments = (segment(memory, 1), segment(memory, 2))
        @test Fuzz.check(segments, (segment(other_memory, 1), segment(other_memory, 1))) !== nothing
        @test Fuzz.check(segments, (segment(other_memory, 1), segment(other_memory, 2))) === nothing
        # Check the whole backing Memory, including elements outside the array, in both root orders.
        hidden = Memory{Vector{Int}}(undef, 2)
        hidden[1], hidden[2] = [1], [2]
        visible = Base.wrap(Array, memoryref(hidden, 1), (1,))
        wrong = Memory{Vector{Int}}(undef, 2)
        wrong[1], wrong[2] = [1], [999]
        wrong_visible = Base.wrap(Array, memoryref(wrong, 1), (1,))
        @test Fuzz.check((visible, hidden), (wrong_visible, wrong)) !== nothing
        @test Fuzz.check((hidden, visible), (wrong, wrong_visible)) !== nothing
        wrong[2] = hidden[2]
        @test Fuzz.check((visible, hidden), (wrong_visible, wrong)) !== nothing
        @test Fuzz.check((visible,), (wrong_visible,)) !== nothing
        @test Fuzz.check((visible, hidden), specialized_deepcopy((visible, hidden))) === nothing
        # A partial array whose inline elements can hold a raw pointer is compared by its elements:
        # the copy has a compact Memory of its own, which must still not be the original's.
        pushed = Union{Cstring, Int}[]
        push!(pushed, 1)
        @test length(pushed) < length(pushed.ref.mem) && Fuzz.separate_copy(pushed)
        @test Fuzz.check(pushed, specialized_deepcopy(pushed)) === nothing
        @test Fuzz.check(pushed, Union{Cstring, Int}[1]) === nothing
        @test Fuzz.check(pushed, deepcopy(pushed); copier = deepcopy) === nothing
        @test Fuzz.check(pushed, Union{Cstring, Int}[1]; copier = deepcopy) !== nothing
        @test Fuzz.check(pushed, Union{Cstring, Int}[2]) !== nothing
        @test Fuzz.check(pushed, Base.wrap(Array, pushed.ref, (1,))) !== nothing
    end
    # Tables with fixture keys: the checker pairs entries by key ID and compares keys like values.
    # A key in a stale slot: the only entry of a copied table moves to another slot, so a lookup
    # from the key's hash reaches an empty slot.
    function move_entry!(d::Dict)
        i = findfirst(j -> Base.isslotfilled(d, j), eachindex(d.slots))
        j = i == lastindex(d.slots) ? firstindex(d.slots) : i + 1
        d.keys[j], d.vals[j], d.slots[j], d.slots[i] = d.keys[i], d.vals[i], d.slots[i], 0x00
        d.idxfloor = firstindex(d.slots)
        return d
    end
    table = Dict(Fuzz.IdentityKey(1) => [1])
    @test Fuzz.check(table, specialized_deepcopy(table)) === nothing
    @test occursin("does not find its entry", Fuzz.check(table, move_entry!(specialized_deepcopy(table))))
    # A key and a value that share an owner, and a copy where they do not.
    owner = [1]
    shared = Dict(Fuzz.ContentKey(1, owner) => owner)
    @test Fuzz.check(shared, specialized_deepcopy(shared)) === nothing
    @test occursin("not shared by the copy", Fuzz.check(shared, Dict(Fuzz.ContentKey(1, [1]) => [1])))
    # Distinct keys that become one: two copied keys with one ID, or one entry for two.
    ids = IdDict(Fuzz.IdentityKey(1) => 1, Fuzz.IdentityKey(2) => 2)
    @test occursin("two keys of the copy", Fuzz.check(ids, IdDict(Fuzz.IdentityKey(1) => 1, Fuzz.IdentityKey(1) => 2)))
    contents = Dict(Fuzz.ContentKey(1, [1]) => 1, Fuzz.ContentKey(2, [2]) => 2)
    @test occursin("length 2 became 1", Fuzz.check(contents, Dict(Fuzz.ContentKey(1, [1]) => 1)))
    # A copy method that changes a tuple key, and a copy without the change.
    tagged = Dict((Fuzz.Tag(1), "a") => 1)
    @test Fuzz.check(tagged, specialized_deepcopy(tagged)) === nothing
    @test occursin("did not run", Fuzz.check(tagged, Dict((Fuzz.Tag(1), "a") => 1)))
    # Two original keys with one ID make the pairing ambiguous.
    @test_throws ErrorException Fuzz.check(IdDict(Fuzz.IdentityKey(1) => 1, Fuzz.IdentityKey(1) => 2), ids)
    # Reject lost aliases, merged aliases and reused originals for big numbers.
    number, equal_number = big(1), big(1)
    @test Fuzz.check((number, number), (big(1), big(1))) !== nothing
    @test Fuzz.check((number, equal_number), let c = big(1); (c, c) end) !== nothing
    @test Fuzz.check((number, equal_number), (equal_number, big(1))) !== nothing
    @test Fuzz.check((number, number), let c = big(1); (c, c) end) === nothing
    # The fuzz oracle's lazy wrapper copy must handle Ref-first, boxed-callable and state-first cycles.
    gain = LawGain(nothing, 3)
    boxed = FunctionWrapper{Int, Tuple{Int}}(BoxedLaw(gain, [1]))
    gain.wrapper = boxed
    aware = FunctionWrapper{Float64, Tuple{Float64}}(SelfAwareLaw(nothing))
    aware.obj[].wrapper = aware
    stateful = FunctionWrapper{Int, Tuple{Int}}(Fuzz.StateLaw(3))
    stateful.obj[].wrapper = stateful
    for value in ((boxed.obj, boxed), (aware.obj, aware), (aware.obj[], aware), (stateful.obj[], stateful), (stateful, stateful.obj[]))
        copied = deepcopy(value)
        @test Fuzz.check(value, copied; copier = deepcopy) === nothing
        GC.gc()
        wrapper, copied_wrapper = value[1] isa FunctionWrapper ? (value[1], copied[1]) : (value[2], copied[2])
        @test copied_wrapper(2) == wrapper(2)
    end
    # Seeded trim fixtures: compare both copiers against the oracle.
    for (i, value) in enumerate(FUZZ_TRIM_VALUES), copier in (specialized_deepcopy, deepcopy)
        report = Fuzz.check(value, copier(value); copier)
        @test report === nothing
        report === nothing || println("fuzz trim value $i, $copier: $report")
    end
end

# Base.deepcopy has matching methods for the types with a method of their own, so both copies
# must pass for every family. Base.deepcopy reads every field as a value.
@testitem "fuzz plain family" begin
    using FuzzSetup
    using Random: Xoshiro

    for seed in 1:200, copier in (specialized_deepcopy, deepcopy)
        report = try
            value = Fuzz.generate(Xoshiro(seed), FUZZ_FAMILY)
            Fuzz.check(value, copier(value); copier)
        catch e
            "exception: " * sprint(showerror, e)
        end
        @test report === nothing
        report === nothing || println("fuzz plain family, seed $seed, $copier: $report")
    end
end

@testitem "fuzz method family" begin
    using FuzzSetup
    using Random: Xoshiro

    for seed in 1:200, copier in (specialized_deepcopy, deepcopy)
        report = try
            value = Fuzz.generate(Xoshiro(seed), FUZZ_METHOD_FAMILY)
            Fuzz.check(value, copier(value); copier)
        catch e
            "exception: " * sprint(showerror, e)
        end
        @test report === nothing
        report === nothing || println("fuzz method family, seed $seed, $copier: $report")
    end
end

@testitem "fuzz cases" begin
    using FuzzSetup
    using Random: Xoshiro

    for seed in 1:3, case in FuzzCases.cases(Xoshiro(seed))
        reports = case.run()
        isempty(reports) || println("fuzz case $(case.name), seed $seed: ", join(reports, "; "))
        @test isempty(reports)
    end
end

@testitem "stress runner: helpers and processes" begin
    using FuzzSetup
    # The stress runner of scripts/fuzz_hammer.jl, with the Fuzz module of this process.
    module HammerTool
    import ..Fuzz, ..FuzzCases
    include(joinpath(dirname(@__DIR__), "scripts", "fuzz_hammer.jl"))
    end

    @test HammerTool.settings(["5", "2"]) == (5.0, 2)
    for args in (["0"], ["-1"], ["NaN"], ["Inf"], ["5", "0"])
        @test_throws ArgumentError HammerTool.settings(args)
    end
    @test_throws ArgumentError HammerTool.reproduce(1, "unknown")
    @test HammerTool.reproduce_arguments(["7", "42"]) == (7, 42)
    @test HammerTool.reproduce_arguments(["7", "method", "42"]) == (7, "method", 42)
    # A worker that ends early, ends by a signal, or exits with a status that does not match its
    # FAIL lines has crashed. A worker without a FAMILY line did not start.
    family, done = "FAMILY round=1 family=plain layouts=8", "DONE round=1 failures=0"
    fail = "FAIL round=1 family=plain seed=2 rng=0x01 copy: at the root: family=trim seed=9"
    @test HammerTool.completed([done], 0, 0) && HammerTool.completed([fail, done], 1, 0)
    @test !HammerTool.completed([family], 0, 0) && !HammerTool.completed([done], 0, 9)
    @test !HammerTool.completed([done], 1, 0) && !HammerTool.completed([fail, done], 0, 0)
    @test HammerTool.outcome([family, done], 0, 0) == "ok" && HammerTool.outcome([family, fail, done], 1, 0) == "failed"
    @test HammerTool.outcome([family], 0, 9) == "crash" && HammerTool.outcome(String[], 1, 0) == "infrastructure"
    @test HammerTool.outcome([family], 0, 0; timed_out = true) == "timeout"
    @test HammerTool.outcome([family], 0, 0; interrupted = true) == "interrupted"
    # The fields of a FAIL line come from its prefix, not from its message.
    @test HammerTool.fields(fail)["family"] == "plain" && HammerTool.fields(fail)["seed"] == "2"
    # Exact seed counts below the 25 seeds between PROGRESS lines: from COMPLETED lines, and for a
    # family that did not complete, the seeds before the case in the case file.
    lines = [family, "COMPLETED round=1 family=plain seeds=7", "FAMILY round=1 family=method layouts=9"]
    @test HammerTool.completed_seeds(lines, "round=1 family=method seed=4 rng=0x02 stage=copy") == Dict("plain" => 7, "method" => 3)
    # A PROGRESS line confirms the case in the record when the worker ended before the next record.
    progress = [family, "PROGRESS round=1 family=plain seed=25"]
    @test HammerTool.completed_seeds(progress, "round=1 family=plain seed=25 rng=0x02 stage=wrapper calls after GC") == Dict("plain" => 25)
    # A log that shows a failure stays, also when the driver stopped its worker.
    @test HammerTool.keep_log("interrupted", [family, fail]) && HammerTool.keep_log("crash", [family])
    @test !HammerTool.keep_log("interrupted", [family]) && !HammerTool.keep_log("ok", [family, done])
    # A replay sets the compile mode of its run, whatever the mode of the process that starts it.
    @test HammerTool.replay_flag("compiled") == `--compile=yes` && HammerTool.replay_flag("interpreted") == `--compile=min`
    # A run starts only through the script, which copies the source for replays.
    @test_throws ArgumentError HammerTool.hammer(["5", "2"])
    @test_throws ArgumentError HammerTool.reproduce(1, "cases", 999)
    # An exception ends a case with its stage and backtrace; here generation finds no types.
    report = only(HammerTool.exercise(DataType[], true, 1, 1))
    @test startswith(report, "exception in stage generate: ArgumentError") && occursin("Stacktrace", report)
    # Both output streams of a worker reach its log, also after the driver closes its handle.
    log = tempname()
    code = "sleep(0.5); print(stdout, \"out\\n\"); flush(stdout); print(stderr, \"err\\n\")"
    wait(HammerTool.launch(`$(Base.julia_cmd()) --startup-file=no -e $code`, log))
    @test readlines(log) == ["out", "err"]
    # The watchdog stops a worker past its limit, by force if SIGTERM does not end it, and the
    # driver can collect it. The sleeper ignores SIGTERM, except on Windows, where kill ends a
    # process at once. It prints `ready` when it is ready to be stopped.
    sleeper_log = tempname()
    sleep_code = "println(\"ready\"); flush(stdout); sleep(600)"
    sleep_command = Sys.iswindows() ? `$(Base.julia_cmd()) --startup-file=no -e $sleep_code` : `sh -c 'trap "" TERM; echo ready; exec sleep 600'`
    sleeper = HammerTool.launch(sleep_command, sleeper_log)
    @test timedwait(() -> occursin("ready", read(sleeper_log, String)), 60) === :ok
    start = time_ns()
    @test !HammerTool.overdue(start, 60) && HammerTool.overdue(start - UInt64(61e9), 60)
    HammerTool.stop!([sleeper])
    @test process_exited(sleeper) && !success(sleeper)
    @test Sys.iswindows() || sleeper.termsignal == Base.SIGKILL
    # Ctrl-C stops the active worker, which is not a crash, and the driver still writes its summary.
    # Rounds count from 1 in each run, and a run leaves the files of an earlier run alone.
    parent = mktempdir()
    earlier = mkpath(joinpath(parent, "run-earlier"))
    write(joinpath(earlier, "round-7.log"), "FAIL round=7 family=plain seed=3 rng=0x03 copy: at the root\n")
    run = joinpath(parent, "run-later")
    status = redirect_stdout(devnull) do
        task = @async HammerTool.driver(1, 1; run)
        # Once the round log exists, the driver task waits in `sleep`, where Ctrl-C reaches it.
        timedwait(() -> isfile(joinpath(run, "round-1.log")), 60)
        schedule(task, InterruptException(); error = true)
        fetch(task)
    end
    @test status == 1
    @test readdir(run) == ["environment", "hammer.log", "run.toml"]
    @test isfile(joinpath(earlier, "round-7.log"))
    summary = readlines(joinpath(run, "hammer.log"))
    @test any(startswith("hammer: interrupted after 0 min, 1 rounds, 0 cases"), summary)
    # A run that checked no case does not pass.
    @test last(summary) == "hammer: no case completed"
    @test occursin("status = \"interrupted\"", read(joinpath(run, "run.toml"), String))
end

@testitem "stress runner: reproduce and worker" begin
    using FuzzSetup
    using Random: Xoshiro
    # The stress runner of scripts/fuzz_hammer.jl, with the Fuzz module of this process.
    module HammerTool
    import ..Fuzz, ..FuzzCases
    include(joinpath(dirname(@__DIR__), "scripts", "fuzz_hammer.jl"))
    end
    # The stress runner with stand-ins for the fixtures.
    module StubbedHammerTool
    module Fuzz
    define_types!(rng, n; kwargs...) = DataType[]
    end
    module FuzzCases
    const LOG, SEEN = Ref(""), Ref("")
    cases(_) = [(name = "failed check", run = () -> ["copy: wrong value"]),
        (name = "stopped", run = () -> (SEEN[] = read(LOG[], String); throw(InterruptException())))]
    end
    include(joinpath(dirname(@__DIR__), "scripts", "fuzz_hammer.jl"))
    end

    # The explicit cases of a round, one at a time.
    @test HammerTool.reproduce(1, "cases", 2) == 0
    # The checks of a worker for one seed of each family, and for one seed of one family only.
    @test HammerTool.reproduce(1, 1) == 0
    @test HammerTool.reproduce(1, "plain", 3) == 0
    # The replay of a run requires the package from the run's source.
    @test HammerTool.hammer(["replay", pkgdir(SpecializedDeepcopy), "7", "1", "plain", "1"]) == 0
    @test redirect_stdout(() -> HammerTool.hammer(["replay", tempdir(), "7", "1", "plain", "1"]), devnull) == 1
    # A worker reports the exact count of each family and of the explicit cases.
    output = tempname()
    status = open(io -> redirect_stdout(() -> HammerTool.worker(1, 0.0, mktempdir(), UInt(7)), io), output, "w")
    lines = readlines(output)
    @test status == 0 && last(lines) == "DONE round=1 failures=0"
    expected = Dict("plain" => 0, "method" => 0, "trim" => 0, "cases" => length(FuzzCases.cases(Xoshiro(1))))
    @test HammerTool.completed_seeds(lines, "") == expected
    # The failed check of an explicit case reaches the log of a worker or a replay before the next
    # case starts, so Ctrl-C in a later case keeps it. The second case reads the log.
    stub = StubbedHammerTool.FuzzCases
    first_failure = r"^FAIL round=1 family=cases seed=1 "m
    stub.LOG[], stub.SEEN[] = tempname(), ""
    @test_throws InterruptException open(io -> redirect_stdout(() -> StubbedHammerTool.worker(1, 0.0, mktempdir(), UInt(7)), io), stub.LOG[], "w")
    @test occursin(first_failure, stub.SEEN[])
    stub.LOG[], stub.SEEN[] = tempname(), ""
    @test open(io -> redirect_stdout(() -> StubbedHammerTool.reproduce(1, "cases"), io), stub.LOG[], "w") == 1
    @test occursin(first_failure, stub.SEEN[])
end

@testitem "trim test values" begin
    using FuzzSetup, TrimSetup

    # Check ordinary copying for every trim fixture, including expected trim failures.
    fixture_shapes = filter(n -> occursin(r"^(failing_)?shape_", String(n)), names(FuzzSetup; all = true))
    @testset "trim test values: $name" for name in fixture_shapes
        value = getfield(FuzzSetup, name)()
        @test typeof(specialized_deepcopy(value)) === typeof(value)
    end
    # Every trim shape fixture must have a matching trim @testitem in test/trim/trim_tests.jl.
    trim_tests = read(joinpath(@__DIR__, "trim", "trim_tests.jl"), String)
    tested_shapes = [m[1] for m in eachmatch(r"check_trim_shape\(JuliaC,\s*\"((?:failing_)?shape_\w+)\"\)", trim_tests)]
    @test sort(string.(fixture_shapes)) == sort(trim_shape_names()) == sort(tested_shapes)
end

