module TrimSetup

using SpecializedDeepcopy
using Test

export compile_trim, check_trim_shape, trim_main_file, trim_shape_names

trim_fixtures_dir() = pkgdir(SpecializedDeepcopy, "test", "testfixtures", "trim")
trim_types_file() = pkgdir(SpecializedDeepcopy, "test", "testfixtures", "types.jl")
trim_shapes_file() = joinpath(trim_fixtures_dir(), "shapes.jl")
trim_main_file() = joinpath(trim_fixtures_dir(), "main.jl")

# Julia 1.14 accepts the depth-limited call; dynamic-dispatch cases still fail.
const COMPILED_ANYWAY = VERSION >= v"1.14-" ? ("failing_shape_nesting_beyond_depth_limit",) : ()

function trim_shape_names()
    return String[m[1] for m in (match(r"^((?:failing_)?shape_\w+)\(\)", line) for line in eachline(trim_shapes_file())) if m !== nothing]
end

# Return (outcome, recipe); failed compilations have no recipe.
# Rejection requires a verifier error and SpecializedDeepcopy in the log.
function compile_trim(JuliaC::Module, file::AbstractString, log::AbstractString, img_path::AbstractString;
                      project::AbstractString = dirname(Base.active_project()))
    image = JuliaC.ImageRecipe(; output_type = "--output-exe", trim_mode = "safe", file, project, img_path)
    compiled = open(log, "w") do io
        redirect_stdout(io) do
            redirect_stderr(io) do
                try
                    JuliaC.compile_products(image)
                    true
                catch e
                    showerror(io, e)
                    false
                end
            end
        end
    end
    compiled && return "compiled", image
    isempty(image.instantiated_project) || rm(image.instantiated_project; recursive = true, force = true)
    # Strip ANSI color before matching either verifier diagnostic format.
    text = replace(read(log, String), r"\e\[[0-9;]*[A-Za-z]" => "")
    verified = occursin("Verifier error", text) || occursin(r"Trim verify finished with [1-9]\d* errors?\b", text)
    rejected = verified && occursin("SpecializedDeepcopy", text)
    return rejected ? "rejected" : "failed", nothing
end

# Linking is unnecessary for the probes: compilation runs the trim verifier.
function check_trim_shape(JuliaC::Module, name::AbstractString)
    dir = mktempdir()
    image = nothing
    try
        file = joinpath(dir, "main.jl")
        write(file, """
            include($(repr(trim_types_file())))
            include($(repr(trim_shapes_file())))
            function @main(ARGS)
                value = $name()
                copied = specialized_deepcopy(value)
                println(Core.stdout, typeof(copied) === typeof(value))
                return 0
            end
            """)
        log = joinpath(dir, "build.log")
        outcome, image = compile_trim(JuliaC, file, log, joinpath(dir, "image.o.a"))
        expected = startswith(name, "failing_") && name ∉ COMPILED_ANYWAY ? "rejected" : "compiled"
        outcome == expected || print(read(log, String))
        @test outcome == expected
    finally
        image !== nothing && !isempty(image.instantiated_project) &&
            rm(image.instantiated_project; recursive = true, force = true)
        rm(dir; recursive = true, force = true)
    end
    return nothing
end

end
