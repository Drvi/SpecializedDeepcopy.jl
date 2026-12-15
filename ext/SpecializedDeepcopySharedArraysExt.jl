module SpecializedDeepcopySharedArraysExt

using SharedArrays: SharedArray
using SpecializedDeepcopy: SpecializedDeepcopy

# Base allocates and registers a new segment on the same workers. It copies element bytes, so
# pointer-containing elements still need their ownership methods.
function SpecializedDeepcopy.specialized_deepcopy_internal(x::SharedArray{T}, copies) where {T}
    cached = get(copies, x, SpecializedDeepcopy._NOT_FOUND)
    cached !== SpecializedDeepcopy._NOT_FOUND && return cached::typeof(x)
    y = Base.deepcopy_internal(x, copies)::typeof(x)
    if !SpecializedDeepcopy._plain(T)
        for i in eachindex(y, x)
            y[i] = SpecializedDeepcopy._copy_value(x[i], copies)::T
        end
    end
    return y
end

end
