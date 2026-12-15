module FuzzSetup

using SpecializedDeepcopy
using TypesSetup
using BlockArrays: BlockArrays, BlockedArray
using FunctionWrappers: FunctionWrapper
using LinearAlgebra: cholesky, ldiv!
using PreallocationTools: DiffCache, FixedSizeDiffCache, get_tmp
using Random: AbstractRNG, Xoshiro, randperm
using SharedArrays: SharedArray
using SparseArrays: SparseArrays, sparse
using Test

include(pkgdir(SpecializedDeepcopy, "test", "testfixtures", "trim", "shapes.jl")) # includes fuzz.jl
include(pkgdir(SpecializedDeepcopy, "test", "testfixtures", "fuzz_cases.jl"))

# Compare the plain family with Base.deepcopy; test custom overrides in a separate family.
const FUZZ_FAMILY = Fuzz.define_types!(Xoshiro(1), 12)
const FUZZ_METHOD_FAMILY = Fuzz.define_types!(Xoshiro(3), 12; methods = true)

for name in names(@__MODULE__; all = true)
    (startswith(string(name), '#') || name in (:eval, :include, nameof(@__MODULE__))) && continue
    Core.eval(@__MODULE__, Expr(:export, name))
end

end
