@testitem "juliac --trim=safe: executable" tags = [:trim] begin
    using JuliaC, TrimSetup

    out = mktempdir()
    image = nothing
    try
        program = mkpath(joinpath(out, "program"))
        log = joinpath(program, "build.log")
        outcome, image = compile_trim(JuliaC, trim_main_file(), log, joinpath(program, "image.o.a"))
        outcome == "compiled" || print(read(log, String))
        @test outcome == "compiled"
        if image !== nothing
            open(log, "a") do io
                redirect_stdout(io) do
                    redirect_stderr(io) do
                        link = JuliaC.LinkRecipe(; image_recipe = image, outname = joinpath(program, "specialized_deepcopy_trim"))
                        JuliaC.link_products(link)
                        JuliaC.bundle_products(JuliaC.BundleRecipe(; link_recipe = link, output_dir = program))
                    end
                end
            end
        end
        # JuliaC adds .exe to the executable on Windows.
        executable = joinpath(program, "bin", "specialized_deepcopy_trim" * (Sys.iswindows() ? ".exe" : ""))
        @test isfile(executable)
        if isfile(executable)
            lines = readlines(`$executable`)
            foreach(println, filter(line -> !startswith(line, "ok"), lines))
            @test !isempty(lines) && last(lines) == "done"
            @test all(startswith("ok"), lines[1:(end - 1)])
        elseif outcome == "compiled"
            print(read(log, String))
        end
    finally
        image !== nothing && !isempty(image.instantiated_project) &&
            rm(image.instantiated_project; recursive = true, force = true)
        rm(out; recursive = true, force = true)
    end
end

@testitem "juliac --trim=safe: shape_struct_with_vector_field" tags = [:trim] begin
    using JuliaC, TrimSetup
    check_trim_shape(JuliaC, "shape_struct_with_vector_field")
end

@testitem "juliac --trim=safe: shape_tuple_field" tags = [:trim] begin
    using JuliaC, TrimSetup
    check_trim_shape(JuliaC, "shape_tuple_field")
end

@testitem "juliac --trim=safe: shape_self_containing_group" tags = [:trim] begin
    using JuliaC, TrimSetup
    check_trim_shape(JuliaC, "shape_self_containing_group")
end

@testitem "juliac --trim=safe: shape_same_type_name_nesting" tags = [:trim] begin
    using JuliaC, TrimSetup
    check_trim_shape(JuliaC, "shape_same_type_name_nesting")
end

@testitem "juliac --trim=safe: shape_vector_of_vectors" tags = [:trim] begin
    using JuliaC, TrimSetup
    check_trim_shape(JuliaC, "shape_vector_of_vectors")
end

@testitem "juliac --trim=safe: shape_union_field" tags = [:trim] begin
    using JuliaC, TrimSetup
    check_trim_shape(JuliaC, "shape_union_field")
end

@testitem "juliac --trim=safe: shape_union_field_with_parametric_member" tags = [:trim] begin
    using JuliaC, TrimSetup
    check_trim_shape(JuliaC, "shape_union_field_with_parametric_member")
end

@testitem "juliac --trim=safe: shape_union_field_with_pointer_member" tags = [:trim] begin
    using JuliaC, TrimSetup
    check_trim_shape(JuliaC, "shape_union_field_with_pointer_member")
end

@testitem "juliac --trim=safe: shape_union_field_with_five_members" tags = [:trim] begin
    using JuliaC, TrimSetup
    check_trim_shape(JuliaC, "shape_union_field_with_five_members")
end

@testitem "juliac --trim=safe: shape_union_elements" tags = [:trim] begin
    using JuliaC, TrimSetup
    check_trim_shape(JuliaC, "shape_union_elements")
end

@testitem "juliac --trim=safe: shape_union_dict_values" tags = [:trim] begin
    using JuliaC, TrimSetup
    check_trim_shape(JuliaC, "shape_union_dict_values")
end

@testitem "juliac --trim=safe: shape_union_set_members" tags = [:trim] begin
    using JuliaC, TrimSetup
    check_trim_shape(JuliaC, "shape_union_set_members")
end

@testitem "juliac --trim=safe: shape_nesting_at_depth_limit" tags = [:trim] begin
    using JuliaC, TrimSetup
    check_trim_shape(JuliaC, "shape_nesting_at_depth_limit")
end

@testitem "juliac --trim=safe: failing_shape_nesting_beyond_depth_limit" tags = [:trim] begin
    using JuliaC, TrimSetup
    check_trim_shape(JuliaC, "failing_shape_nesting_beyond_depth_limit")
end

@testitem "juliac --trim=safe: failing_shape_abstract_field" tags = [:trim] begin
    using JuliaC, TrimSetup
    check_trim_shape(JuliaC, "failing_shape_abstract_field")
end

@testitem "juliac --trim=safe: shape_nonnumeric_buffers" tags = [:trim] begin
    using JuliaC, TrimSetup
    check_trim_shape(JuliaC, "shape_nonnumeric_buffers")
end

@testitem "juliac --trim=safe: shape_tuple_with_union_field" tags = [:trim] begin
    using JuliaC, TrimSetup
    check_trim_shape(JuliaC, "shape_tuple_with_union_field")
end

@testitem "juliac --trim=safe: shape_tuple_with_union_elements" tags = [:trim] begin
    using JuliaC, TrimSetup
    check_trim_shape(JuliaC, "shape_tuple_with_union_elements")
end

@testitem "juliac --trim=safe: shape_tuple_with_union_dict_values" tags = [:trim] begin
    using JuliaC, TrimSetup
    check_trim_shape(JuliaC, "shape_tuple_with_union_dict_values")
end

@testitem "juliac --trim=safe: shape_tuple_with_union_set_members" tags = [:trim] begin
    using JuliaC, TrimSetup
    check_trim_shape(JuliaC, "shape_tuple_with_union_set_members")
end

@testitem "juliac --trim=safe: shape_closure" tags = [:trim] begin
    using JuliaC, TrimSetup
    check_trim_shape(JuliaC, "shape_closure")
end

@testitem "juliac --trim=safe: shape_struct_with_closure_field" tags = [:trim] begin
    using JuliaC, TrimSetup
    check_trim_shape(JuliaC, "shape_struct_with_closure_field")
end

@testitem "juliac --trim=safe: shape_base_function_types" tags = [:trim] begin
    using JuliaC, TrimSetup
    check_trim_shape(JuliaC, "shape_base_function_types")
end

@testitem "juliac --trim=safe: failing_shape_function_wrapper" tags = [:trim] begin
    using JuliaC, TrimSetup
    check_trim_shape(JuliaC, "failing_shape_function_wrapper")
end

@testitem "juliac --trim=safe: shape_blocked_array" tags = [:trim] begin
    using JuliaC, TrimSetup
    check_trim_shape(JuliaC, "shape_blocked_array")
end

@testitem "juliac --trim=safe: shape_diffcache" tags = [:trim] begin
    using JuliaC, TrimSetup
    check_trim_shape(JuliaC, "shape_diffcache")
end

@testitem "juliac --trim=safe: failing_shape_boxed_closure" tags = [:trim] begin
    using JuliaC, TrimSetup
    check_trim_shape(JuliaC, "failing_shape_boxed_closure")
end

@testitem "juliac --trim=safe: shape_struct_holding_mutable_struct" tags = [:trim] begin
    using JuliaC, TrimSetup
    check_trim_shape(JuliaC, "shape_struct_holding_mutable_struct")
end

@testitem "juliac --trim=safe: shape_tuple_of_mutable_structs" tags = [:trim] begin
    using JuliaC, TrimSetup
    check_trim_shape(JuliaC, "shape_tuple_of_mutable_structs")
end

@testitem "juliac --trim=safe: shape_named_tuple_with_mutable_struct" tags = [:trim] begin
    using JuliaC, TrimSetup
    check_trim_shape(JuliaC, "shape_named_tuple_with_mutable_struct")
end

@testitem "juliac --trim=safe: shape_struct_with_matrix_field" tags = [:trim] begin
    using JuliaC, TrimSetup
    check_trim_shape(JuliaC, "shape_struct_with_matrix_field")
end

@testitem "juliac --trim=safe: shape_bitvector" tags = [:trim] begin
    using JuliaC, TrimSetup
    check_trim_shape(JuliaC, "shape_bitvector")
end

@testitem "juliac --trim=safe: shape_methods_without_inline" tags = [:trim] begin
    using JuliaC, TrimSetup
    check_trim_shape(JuliaC, "shape_methods_without_inline")
end

@testitem "juliac --trim=safe: shape_struct_with_string_field" tags = [:trim] begin
    using JuliaC, TrimSetup
    check_trim_shape(JuliaC, "shape_struct_with_string_field")
end

@testitem "juliac --trim=safe: shape_dict_with_plain_values" tags = [:trim] begin
    using JuliaC, TrimSetup
    check_trim_shape(JuliaC, "shape_dict_with_plain_values")
end

@testitem "juliac --trim=safe: shape_vector_of_union_elements" tags = [:trim] begin
    using JuliaC, TrimSetup
    check_trim_shape(JuliaC, "shape_vector_of_union_elements")
end

@testitem "juliac --trim=safe: shape_fuzz_1" tags = [:trim] begin
    using JuliaC, TrimSetup
    check_trim_shape(JuliaC, "shape_fuzz_1")
end

@testitem "juliac --trim=safe: shape_fuzz_2" tags = [:trim] begin
    using JuliaC, TrimSetup
    check_trim_shape(JuliaC, "shape_fuzz_2")
end

@testitem "juliac --trim=safe: shape_fuzz_3" tags = [:trim] begin
    using JuliaC, TrimSetup
    check_trim_shape(JuliaC, "shape_fuzz_3")
end
