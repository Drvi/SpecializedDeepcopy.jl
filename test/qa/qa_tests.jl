# Aqua checks the package; JET checks package definitions and representative extension calls.
# test/qa/Project.toml keeps these tools out of the main test dependencies; test/runtests.jl
# skips this environment on Julia prereleases where JET is unsupported.

@testitem "Aqua" tags = [:qa] begin
    using FunctionWrappers: FunctionWrapper
    using PreallocationTools: DiffCache
    using SharedArrays: SharedArray
    using SparseArrays: SparseArrays
    import Aqua
    Aqua.test_all(SpecializedDeepcopy)
end

@testitem "JET" tags = [:qa] begin
    using FunctionWrappers: FunctionWrapper
    using PreallocationTools: DiffCache
    using SharedArrays: SharedArray
    using SparseArrays: SparseArrays
    import JET

    JET.test_package(SpecializedDeepcopy; target_modules = (SpecializedDeepcopy,))
    # JET 0.9 cannot analyze extensions as packages; check representative calls instead.
    extension = Base.get_extension(SpecializedDeepcopy, :SpecializedDeepcopyFunctionWrappersExt)
    JET.test_call(SpecializedDeepcopy.specialized_deepcopy_internal, (FunctionWrapper{Int, Tuple{Int}}, IdDict{Any, Any}); target_modules = (extension,))
    extension = Base.get_extension(SpecializedDeepcopy, :SpecializedDeepcopyPreallocationToolsExt)
    JET.test_call(SpecializedDeepcopy.specialized_deepcopy_internal, (DiffCache{Vector{Float64}, Vector{Float64}}, IdDict{Any, Any}); target_modules = (extension,))
    extension = Base.get_extension(SpecializedDeepcopy, :SpecializedDeepcopySharedArraysExt)
    JET.test_call(SpecializedDeepcopy.specialized_deepcopy_internal, (SharedArray{Float64, 1}, IdDict{Any, Any}); target_modules = (extension,))
    # The SparseArrays extension has a method only where SparseArrays defines CholmodWS.
    extension = Base.get_extension(SpecializedDeepcopy, :SpecializedDeepcopySparseArraysExt)
    @test extension !== nothing
    @static if isdefined(SparseArrays, :CHOLMOD) && isdefined(SparseArrays.CHOLMOD, :CholmodWS)
        JET.test_call(SpecializedDeepcopy.specialized_deepcopy_internal, (SparseArrays.CHOLMOD.CholmodWS{Int}, IdDict{Any, Any}); target_modules = (extension,))
    end
end
