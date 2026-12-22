@testitem "pointer copy methods in fields" begin
    using TypesSetup, DeepcopyInternalMethodsSetup

    raw_native = Ptr{NativeHandle}(UInt(0x1000))
    NATIVE_PTR_CALLS[] = 0
    @test specialized_deepcopy((raw_native, 1)) === (Ptr{NativeHandle}(C_NULL), 1)
    @test specialized_deepcopy((ptr = raw_native,)) === (ptr = Ptr{NativeHandle}(C_NULL),)
    @test specialized_deepcopy(Some(raw_native)) === Some(Ptr{NativeHandle}(C_NULL))
    @test specialized_deepcopy(NativePtrStruct(raw_native)) === NativePtrStruct(Ptr{NativeHandle}(C_NULL))
    @test NATIVE_PTR_CALLS[] == 4
    # These fields have no flag to distinguish an initialized pointer from unset bytes.
    @test_throws PointerCopyError(Base.RefValue{Ptr{NativeHandle}}, :x) specialized_deepcopy(Ref(raw_native))
    @test_throws PointerCopyError(Base.RefValue{Ptr{NativeHandle}}, :x) specialized_deepcopy(Base.RefValue{Ptr{NativeHandle}}())
    @test_throws PointerCopyError(LazyNativeHandle, :ptr) specialized_deepcopy(LazyNativeHandle(1))
    native_box = NativePtrStruct(raw_native)
    for T in (LazyNativeBox, ImmutableLazyNativeBox)
        @test_throws PointerCopyError(T, :box) specialized_deepcopy(T(1))
        @test_throws PointerCopyError(T, :box) specialized_deepcopy(T(1, native_box))
    end
    @test_throws PointerCopyError(Base.RefValue{NativePtrStruct}, :x) specialized_deepcopy(Ref(native_box))
    # An unset Union field reads as the first member of its Union, so only values of that member raise.
    @test first(Base.uniontypes(fieldtype(LazyNativeUnion, :handle))) === Ptr{NativeHandle}
    for Lazy in (LazyNativeUnion, ImmutableLazyNativeUnion)
        @test_throws PointerCopyError(Lazy, :handle) specialized_deepcopy(Lazy(1))
        @test_throws PointerCopyError(Lazy, :handle) specialized_deepcopy(Lazy(1, raw_native))
        @test specialized_deepcopy(Lazy(1, 0x05)).handle === 0x05
    end
    @test specialized_deepcopy(LazyMaybeNativeBox(1)).box === nothing
    @test !isdefined(specialized_deepcopy(LazyAbstractPtr(1)), :ptr)
    @test NATIVE_PTR_CALLS[] == 4
    @test specialized_deepcopy(LazyMaybeNativeBox(1, native_box)).box === NativePtrStruct(Ptr{NativeHandle}(C_NULL))
    @test specialized_deepcopy(LazyAbstractPtr(1, raw_native)).ptr === Ptr{NativeHandle}(C_NULL)
    @test NATIVE_PTR_CALLS[] == 6
    # Julia boxes large unions even when every member could be stored inline on its own.
    pointers = Union{ntuple(i -> Ptr{TaggedNativeHandle{i}}, 256)...}
    P = first(Base.uniontypes(pointers))
    @test !isdefined(specialized_deepcopy(Ref{pointers}()), :x)
    @test specialized_deepcopy(Ref{pointers}(P(UInt(1))))[] === P(C_NULL)
    # A type token stored inline has no address to copy.
    token = Some{Type{Union{}}}(Union{})
    @test specialized_deepcopy(Ref(token))[] === token
    # An omitted inline struct can contain both an invalid inner tag and an address.
    @test_throws PointerCopyError(Base.RefValue{MaybePointer}, :x) specialized_deepcopy(Ref(MaybePointer(nothing)))
    box_message = sprint(showerror, PointerCopyError(LazyNativeBox, :box))
    @test occursin("field `box` of type $NativePtrStruct", box_message) && occursin("uninitialized address", box_message)
    union_message = sprint(showerror, PointerCopyError(LazyNativeUnion, :handle))
    @test occursin("unset field can look like $(Ptr{NativeHandle})", union_message)
    raw_amb = Ptr{AmbiguousHandle}(UInt(0x1000))
    @test_throws MethodError specialized_deepcopy((raw_amb,))
    @test_throws PointerCopyError(Base.RefValue{Ptr{AmbiguousHandle}}, :x) specialized_deepcopy(Ref(raw_amb))
    cyc_owner = CyclicNativePtrOwner(Ptr{CyclicNativeHandle}(C_NULL))
    cyc_ptr = Ptr{CyclicNativeHandle}(pointer_from_objref(cyc_owner))
    cyc_owner.ptr = cyc_ptr
    CYCLIC_NATIVE_OWNERS[cyc_ptr] = cyc_owner
    try
        copied_cyc = specialized_deepcopy(cyc_owner)
        @test copied_cyc !== cyc_owner && copied_cyc.ptr == Ptr{CyclicNativeHandle}(pointer_from_objref(copied_cyc))
    finally
        delete!(CYCLIC_NATIVE_OWNERS, cyc_ptr)
    end
end

# Base and the standard libraries define Base.deepcopy_internal for some of their types. The package
# copies each of those types as Base.deepcopy does, with a method of its own or by calling Base's.
@testitem "deepcopy_internal methods of Base and stdlib inventory" begin
    # The methods of Base and every standard library, by module and type names, for each Julia
    # version. A fresh process loads every standard library, then marks each method whose types the
    # package does not handle. A Julia version without a list fails, so that its methods get a review.
    common = ["Base.GMP: BigInt", "Base.MPFR: BigFloat", "Base: AbstractLock", "Base: Any", "Base: Array",
        "Base: Dict, IdDict", "Base: GenericCondition", "Base: Module", "Base: SimpleVector", "Base: String",
        "Base: Tuple", "SharedArrays: SharedArray"]
    shared_types = "Base: DataType, GlobalRef, Method, MethodInstance, Regex, Symbol, Task, Union, UnionAll"
    memory = ["Base: GenericMemory", "Base: GenericMemoryRef"]
    # Julia 1.15 and early builds of 1.14 define cancellation token sources and wait entries. The release
    # branch of 1.14 does not (JuliaLang/julia#64651). The package's methods for them use the same checks.
    cancellation = isdefined(Core, :CancellationTokenSource) ?
        "Base: CancellationTokenSource," * chopprefix(shared_types, "Base:") : shared_types
    wait_entries = isdefined(Core, :WaitEntryN) ? ["Base: WaitEntryN"] : String[]
    from_1_14 = [common; memory; cancellation; wait_entries; "SparseArrays.CHOLMOD: CholmodWS";
        "SparseArrays.CHOLMOD: Dense, Factor, Sparse"; "SparseArrays.UMFPACK: UmfpackLU"]
    # From Julia 1.15, SuiteSparse owns CHOLMOD and UMFPACK directly rather than inside SparseArrays.
    from_1_15 = [common; memory; cancellation; wait_entries; "SuiteSparse.CHOLMOD: CholmodWS";
        "SuiteSparse.CHOLMOD: Dense, Factor, Sparse"; "SuiteSparse.UMFPACK: UmfpackLU"]
    expected = Dict(
        v"1.10" => [common; shared_types],
        v"1.11" => [common; shared_types; memory],
        v"1.12" => [common; shared_types; memory],
        v"1.13" => [common; shared_types; memory],
        v"1.14" => from_1_14,
        v"1.15" => from_1_15,
    )
    code = """
        for name in readdir(Sys.STDLIB)
            startswith(name, ".") || Base.require(Main, Symbol(name))
        end
        using SpecializedDeepcopy
        library(m) = m.module in (Base, Core) || parentmodule(m.module) === Base ||
            (dir = pkgdir(m.module); dir !== nothing && startswith(dir, Sys.STDLIB))
        generic = which(SpecializedDeepcopy.specialized_deepcopy_internal, Tuple{Any, Any})
        # Base's methods for Any and Tuple copy fields, as the generic copy does. A method signature
        # can drop the bounds of the type's parameters, so the type is narrowed to its declaration.
        # Base's method for GenericMemoryRef covers MemoryRef; other kinds of memory are a limit of
        # both implementations.
        function handled(T)
            (T === Any || T === Tuple) && return true
            T = typeintersect(T, Base.unwrap_unionall(T).name.wrapper)
            nameof(Base.unwrap_unionall(T)) === :GenericMemoryRef && (T = MemoryRef)
            return which(SpecializedDeepcopy.specialized_deepcopy_internal, Tuple{T, IdDict{Any, Any}}) !== generic
        end
        for m in methods(Base.deepcopy_internal)
            library(m) || continue
            types = Base.uniontypes(Base.rewrap_unionall(Base.unwrap_unionall(m.sig).parameters[2], m.sig))
            names = join(sort([string(nameof(Base.unwrap_unionall(T))) for T in types]), ", ")
            println(m.module, ": ", names, all(handled, types) ? "" : " (not handled)")
        end
        """
    # Only the test project and the standard libraries, so that no other installed package shadows one.
    variables = merge(ENV, Dict("JULIA_LOAD_PATH" => join(["@", "@stdlib"], Sys.iswindows() ? ';' : ':')))
    delete!(variables, "JULIA_PROJECT")
    output = IOBuffer()
    command = setenv(`$(Base.julia_cmd()) --startup-file=no --project=$(Base.active_project()) -e $code`, variables)
    errors = IOBuffer()
    finished = success(pipeline(command; stdout = output, stderr = errors))
    finished || print(String(take!(errors)))
    inventory = sort(split(strip(String(take!(output))), '\n'))
    @test finished
    @test inventory == sort(get(expected, VersionNumber(VERSION.major, VERSION.minor), String[]))

    # Both implementations share these values.
    shared = Any[:name, current_task(), r"a+", GlobalRef(Base, :sin), first(methods(sin)), Int, Union{Int, Nothing}, Vector]
    @static if isdefined(Core, :CancellationTokenSource)
        push!(shared, Core.CancellationTokenSource())
    end
    for x in shared, copier in (specialized_deepcopy, deepcopy)
        @test copier(x) === x
    end

    # Both implementations copy these values, with new mutable contents.
    vector = [1]
    held = ReentrantLock()
    lock(held)
    condition = Threads.Condition()
    for copier in (specialized_deepcopy, deepcopy)
        @test copier(big(2)^100) == big(2)^100 && copier("text") == "text"
        copied = copier(big"1.5")
        @test copied == big"1.5" && copied isa BigFloat
        copied = copier(Core.svec(vector, 2))
        @test copied[1] == vector && copied[1] !== vector && copied[2] == 2
        copied = copier((vector, 2))
        @test copied[1] == vector && copied[1] !== vector
        copied = copier(Dict(vector => vector))
        @test only(keys(copied)) == vector && only(keys(copied)) !== vector && only(values(copied)) !== vector
        copied = copier(IdDict(:key => vector))
        @test copied[:key] == vector && copied[:key] !== vector
        copied = copier([vector])
        @test copied[1] == vector && copied[1] !== vector
        copied = copier(held)
        @test copied isa ReentrantLock && copied !== held && !islocked(copied)
        copied = copier(condition)
        @test copied isa Threads.Condition && copied !== condition && copied.lock !== condition.lock
        @static if isdefined(Base, :Memory)
            memory = Memory{Vector{Int}}(undef, 1)
            memory[1] = vector
            copied = copier(memory)
            @test copied[1] == vector && copied[1] !== vector
            copied = copier(memoryref(memory, 1))
            @test copied.mem !== memory && copied[] == vector && copied[] !== vector
        end
        @static if isdefined(Core, :WaitEntryN)
            entry = Core.WaitEntryN(nothing, 2)
            copied = copier(entry)
            @test copied isa Core.WaitEntryN && copied !== entry
        end
    end
    unlock(held)
end

@testitem "deepcopy_internal methods of SparseArrays" skip = !Base.USE_GPL_LIBS begin
    using LinearAlgebra: cholesky, ldiv!, lu
    using SparseArrays: SparseArrays, sparse

    # A CHOLMOD workspace that holds buffers from a solve. Both implementations give a repeated
    # workspace one new, empty copy, which solves with buffers of its own.
    @static if isdefined(SparseArrays.CHOLMOD, :CholmodWS)
        matrix = sparse([4.0 1.0; 1.0 3.0])
        factor = cholesky(matrix)
        rhs = [1.0, 2.0]
        workspace = SparseArrays.CHOLMOD.CholmodWS(factor)
        solution = zeros(2)
        ldiv!(solution, factor, rhs; workspace)
        buffers(w) = (w.Y[], w.E[])
        @test solution ≈ matrix \ rhs && any(!=(C_NULL), buffers(workspace))
        for copier in (specialized_deepcopy, deepcopy)
            copied, again = copier((workspace, workspace))
            @test copied === again && copied isa typeof(workspace) && copied !== workspace
            @test all(==(C_NULL), buffers(copied))
            fill!(solution, 0.0)
            ldiv!(solution, factor, rhs; workspace = copied)
            @test solution ≈ matrix \ rhs
            @test all(((o, c),) -> o == C_NULL || c != o, zip(buffers(workspace), buffers(copied)))
            @test SparseArrays.CHOLMOD.free!(copied)
        end
        @test SparseArrays.CHOLMOD.free!(workspace)
    end

    # CHOLMOD matrices and factorizations and UMFPACK factorizations own C memory through raw pointers.
    # Where SparseArrays defines Base's method for them, both implementations give a repeated value one
    # copy with C memory of its own, which works after the original is freed. In older versions,
    # Base.deepcopy copies the addresses, and this package raises PointerCopyError.
    matrix = sparse([4.0 1.0; 1.0 3.0])
    rhs = [1.0, 2.0]
    owners = ((() -> cholesky(matrix), SparseArrays.CHOLMOD, F -> F \ rhs ≈ matrix \ rhs),
        (() -> SparseArrays.CHOLMOD.Sparse(matrix), SparseArrays.CHOLMOD, S -> sparse(S) == matrix),
        (() -> SparseArrays.CHOLMOD.Dense(rhs), SparseArrays.CHOLMOD, D -> vec(Matrix(D)) == rhs),
        (() -> lu(matrix), SparseArrays.UMFPACK, F -> F \ rhs ≈ matrix \ rhs))
    for (make, owner, works) in owners
        if which(Base.deepcopy_internal, Tuple{typeof(make()), IdDict}).module === owner
            for copier in (specialized_deepcopy, deepcopy)
                original = make()
                copied, again = copier((original, original))
                @test copied === again && copied !== original
                finalize(original)
                @test works(copied)
            end
        else
            @test_throws PointerCopyError specialized_deepcopy(make())
        end
    end
end

@testitem "deepcopy_internal methods of SharedArrays" begin
    using SpecializedDeepcopySetup, DeepcopyInternalMethodsSetup
    using SharedArrays: SharedArray

    # A SharedArray gets a new shared segment, also when several references reach it.
    array = SharedArray{Float64}(4; pids = [1])
    array .= 1.0
    for copier in (specialized_deepcopy, deepcopy)
        copied, again = copier((array, array))
        @test copied === again && copied == array && copied.id != array.id
        copied[1] = 2.0
        @test array[1] == 1.0
    end
    # Elements of a type that can hold a raw pointer get the rule for Array elements: the method for
    # their type, or PointerCopyError. Base.deepcopy copies their bits.
    storage = [2.0]
    GC.@preserve storage begin
        pointers = SharedArray{Ptr{Float64}}(1; pids = [1])
        pointers[1] = pointer(storage)
        @test_throws PointerCopyError(Ptr{Float64}, nothing) specialized_deepcopy(pointers)
    end
    empty_pointers = SharedArray{Ptr{Float64}}(0; pids = [1])
    copied_empty_ptrs = specialized_deepcopy(empty_pointers)
    @test isempty(copied_empty_ptrs) && copied_empty_ptrs.id != empty_pointers.id
    native_ptrs = SharedArray{Ptr{NativeHandle}}(2; pids = [1])
    fill!(native_ptrs, Ptr{NativeHandle}(UInt(0x1000)))
    NATIVE_PTR_CALLS[] = 0
    copied_native = specialized_deepcopy(native_ptrs)
    @test NATIVE_PTR_CALLS[] == 2 && copied_native.id != native_ptrs.id
    @test all(==(Ptr{NativeHandle}(C_NULL)), copied_native) && all(!=(Ptr{NativeHandle}(C_NULL)), native_ptrs)
    amb_ptrs = SharedArray{Ptr{AmbiguousHandle}}(1; pids = [1])
    @test_throws MethodError specialized_deepcopy(amb_ptrs)
    addresses = SharedArray{Address}(2; pids = [1])
    fill!(addresses, Address(Ptr{Cvoid}(UInt(0x1000))))
    ADDRESS_COPY_CALLS[] = 0
    copied, again = specialized_deepcopy((addresses, addresses))
    @test ADDRESS_COPY_CALLS[] == length(addresses)
    @test copied === again && copied.id != addresses.id
    @test all(a -> a.pointer == C_NULL, copied) && all(a -> a.pointer != C_NULL, addresses)
    # Follow the back-reference through the element to the new segment.
    self_shared = SharedArray{SelfRefSharedAddress}(1; pids = [1])
    self_addr = pointer_from_objref(self_shared)
    SHARED_SELF_OWNERS[self_addr] = self_shared
    self_shared[1] = SelfRefSharedAddress(self_addr)
    SHARED_SELF_CALLS[] = 0
    copied_self_shared = specialized_deepcopy(self_shared)
    @test SHARED_SELF_CALLS[] == 1
    @test copied_self_shared.id != self_shared.id
    @test copied_self_shared[1].owner == pointer_from_objref(copied_self_shared)
    # A worker that writes into the copy changes the copy, not the original.
    code = """
        using Distributed
        addprocs(1)
        @everywhere using SharedArrays
        using SpecializedDeepcopy
        original = SharedArray{Float64}(4; pids = [1, 2])
        original .= 0.0
        copied = specialized_deepcopy(original)
        remotecall_fetch(c -> (c[1] = 7.0; nothing), 2, copied)
        print(original[1], " ", copied[1])
        """
    @test run_outcome(code) == (true, "0.0 7.0")
end
