module SpecializedDeepcopySharedArraysExt

using SharedArrays: SharedArray
using SpecializedDeepcopy: SpecializedDeepcopy

# A SharedArray finds its data through an id and remote references to a shared-memory segment that
# its workers map. A field copy keeps them, so workers would write into the original's segment.
# Base's method makes a new segment on the same workers and copies the bits of the elements. Elements
# of a type that can hold a raw pointer then get the rule for Array elements: the method for their
# type, or PointerCopyError.
function SpecializedDeepcopy.specialized_deepcopy_internal(x::SharedArray{T}, copies) where {T}
    cached = get(copies, x, SpecializedDeepcopy._NOT_FOUND)
    cached !== SpecializedDeepcopy._NOT_FOUND && return cached::typeof(x)
    # Reject bare raw-pointer elements before allocating a new shared-memory segment; user-defined
    # element types must run after `Base.deepcopy_internal` registers `x` in `copies` so a custom
    # copier that follows a pointer back to `x` can find the registered copy.
    if SpecializedDeepcopy._is_raw_pointer(T) && !isempty(x)
        throw(SpecializedDeepcopy.PointerCopyError(T, nothing))
    end
    y = Base.deepcopy_internal(x, copies)::typeof(x)
    if !SpecializedDeepcopy._plain(T)
        for i in eachindex(y, x)
            y[i] = SpecializedDeepcopy._copy_value(x[i], copies)::T
        end
    end
    return y
end

end
