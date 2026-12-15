# `Pkg.test(; test_args = ["hammer", ...])` selects the stress runner in scripts/fuzz_hammer.jl.
if !isempty(ARGS) && ARGS[1] == "hammer"
    include(joinpath(dirname(@__DIR__), "scripts", "fuzz_hammer.jl"))
    exit(hammer(ARGS[2:end]))
end

using Runtests
skipped = String[]
isempty(VERSION.prerelease) || push!(skipped, "test/qa")
VERSION < v"1.12" && push!(skipped, "test/trim")
Runtests.runtests(; skip_environment = isempty(skipped) ? nothing : skipped)
