module SpecializedDeepcopyPreallocationToolsExt

using PreallocationTools: DiffCache, FixedSizeDiffCache
using SpecializedDeepcopy: SpecializedDeepcopy

# PreallocationTools keeps get_tmp's workspaces in a field any_du::Vector{Any} or
# typed_du::Dict{DataType, Any}, depending on its version. Copying their Any entries needs runtime
# dispatch, so each original container gets one new empty container, memoized in `copies`: caches that
# share a container, such as a cache and its reshape, keep sharing one, and a container that the copy
# already reached through another reference keeps that copy. get_tmp allocates again on demand. Every
# other field, including a data buffer of type Vector{Any}, takes the generic path with its pointer rule
# and custom methods. As there, its copy must have the type of the original value, which can be
# narrower than the declared type of the field.
_is_workspace(name, F) = (name === :any_du && F === Vector{Any}) || (name === :typed_du && F === Dict{DataType, Any})

function _workspace_copy(x::W, copies) where {W}
    cached = get(copies, x, SpecializedDeepcopy._NOT_FOUND)
    cached !== SpecializedDeepcopy._NOT_FOUND && return cached::W
    y = W()
    copies[x] = y
    return y
end

@generated function SpecializedDeepcopy.specialized_deepcopy_internal(x::Union{DiffCache, FixedSizeDiffCache}, copies)
    for i in 1:fieldcount(x)
        if SpecializedDeepcopy._is_raw_pointer(fieldtype(x, i))
            return :(throw(SpecializedDeepcopy.PointerCopyError($x, $(QuoteNode(fieldname(x, i))))))
        end
    end
    body = Expr(:block)
    copied = Symbol[]
    for i in 1:fieldcount(x)
        F = fieldtype(x, i)
        v, c = Symbol(:v, i), Symbol(:c, i)
        push!(body.args, :($v = getfield(x, $i)))
        if _is_workspace(fieldname(x, i), F)
            push!(body.args, :($c = _workspace_copy($v, copies)))
        else
            push!(body.args, :($c = $(SpecializedDeepcopy._copy_expr(v, F))))
        end
        push!(copied, c)
    end
    push!(body.args, :(return $(Expr(:new, x, copied...))))
    return body
end

if ccall(:jl_generating_output, Cint, ()) == 1
    let
        SpecializedDeepcopy.specialized_deepcopy(DiffCache(zeros(2)))
    end
end

end
