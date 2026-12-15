module TypesSetup

using SpecializedDeepcopy

include(pkgdir(SpecializedDeepcopy, "test", "testfixtures", "types.jl"))

for name in names(@__MODULE__; all = true)
    (startswith(string(name), '#') || name in (:eval, :include, nameof(@__MODULE__))) && continue
    Core.eval(@__MODULE__, Expr(:export, name))
end

end
