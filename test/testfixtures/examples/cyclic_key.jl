# Run with julia --project test/testfixtures/examples/cyclic_key.jl.
# Hashing the key during traversal would read `owner` before the copier sets it.
using SpecializedDeepcopy
using Test

mutable struct CyclicKey
    table::Dict{CyclicKey, Int}
    owner::Vector{Int}
    CyclicKey(table) = new(table)
    CyclicKey(table, owner) = new(table, owner)
end
Base.hash(k::CyclicKey, h::UInt) = hash(objectid(k.owner), h)

function test_cyclic_key()
    @testset "cyclic key" begin
        key = CyclicKey(Dict{CyclicKey, Int}(), [1])
        key.table[key] = 1
        for value in ((key,), (key, key.table), (key.table, key), (key.owner, key))
            copied = specialized_deepcopy(value)
            k = only(c for c in copied if c isa CyclicKey)
            @test k.owner == [1] && k.owner !== key.owner && only(keys(k.table)) === k && k.table[k] == 1
            @test all(c -> !(c isa Dict) || c === k.table, copied)
        end

        # Base.deepcopy fails: it crashes the process, raises an exception or makes a table that does
        # not find the key. The child prints "started" first, so a failure before the copy does not
        # count. A working copy means that Base.deepcopy changed, and the README needs an update.
        code = """
            mutable struct CyclicKey
                table::Dict{CyclicKey, Int}
                owner::Vector{Int}
                CyclicKey(table) = new(table)
                CyclicKey(table, owner) = new(table, owner)
            end
            Base.hash(k::CyclicKey, h::UInt) = hash(objectid(k.owner), h)
            key = CyclicKey(Dict{CyclicKey, Int}(), [1])
            key.table[key] = 1
            print("started ")
            flush(stdout)
            try
                copied = deepcopy(key)
                print("completed: found ", haskey(copied.table, copied))
            catch e
                print(nameof(typeof(e)))
            end
            """
        output, errors = IOBuffer(), IOBuffer()
        success(pipeline(`$(Base.julia_cmd()) --startup-file=no -e $code`; stdout = output, stderr = errors))
        result = String(take!(output))
        base_failed = startswith(result, "started ") && result != "started completed: found true"
        base_failed || print(result, "\n", String(take!(errors)))
        @test base_failed
    end
end

abspath(PROGRAM_FILE) == (@__FILE__) && test_cyclic_key()
