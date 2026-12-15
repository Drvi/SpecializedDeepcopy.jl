module SpecializedDeepcopyPreallocationToolsExt

using PreallocationTools: DiffCache, FixedSizeDiffCache
using SpecializedDeepcopy: SpecializedDeepcopy

# get_tmp can recreate either workspace on demand. Match the field name as well as its type
# because an ordinary data buffer can also be a Vector{Any}.
_is_workspace(name, F) = (name === :any_du && F === Vector{Any}) || (name === :typed_du && F === Dict{DataType, Any})

_workspace_copy(x::W, copies) where {W} = get!(W, copies, x)::W

@generated function SpecializedDeepcopy.specialized_deepcopy_internal(x::Union{DiffCache, FixedSizeDiffCache}, copies)
    fields = map(1:fieldcount(x)) do i
        F = fieldtype(x, i)
        if _is_workspace(fieldname(x, i), F)
            return :(_workspace_copy(getfield(x, $i), copies))
        end
        return :(let v = getfield(x, $i)
            $(SpecializedDeepcopy._copy_expr(:v, F))
        end)
    end
    return Expr(:new, x, fields...)
end

if ccall(:jl_generating_output, Cint, ()) == 1
    SpecializedDeepcopy.specialized_deepcopy(DiffCache(zeros(2)))
end

end
