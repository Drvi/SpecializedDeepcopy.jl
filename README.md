# SpecializedDeepcopy

`specialized_deepcopy(x)` copies a Julia object graph while preserving its types, aliases and cycles. It generates copy code for concrete types, so a program built with `juliac --trim=safe` can copy graphs that would require runtime dispatch with `Base.deepcopy`. Each new concrete type can require another compiled method. Pointer-backed types need an explicit ownership policy.

Supports Julia 1.10–1.13. Trim tests require Julia 1.12 or later.

## Usage

```julia
using SpecializedDeepcopy

x = (weights = [1.0, 2.0],)
y = specialized_deepcopy(x)
@assert typeof(y) === typeof(x) && y.weights == x.weights
@assert y.weights !== x.weights
```

Copy related values together to preserve their shared objects:

```julia
weights = [1.0, 2.0]
inputs, outputs = specialized_deepcopy((weights, weights))
@assert inputs === outputs && inputs !== weights
```

To preserve sharing between values that you cannot put in one tuple, pass the same `IdDict{Any,Any}` to several calls. It maps each original to its copy.

```julia
weights = [1.0, 2.0]
copies = IdDict{Any,Any}()
inputs = specialized_deepcopy(weights, copies)
outputs = specialized_deepcopy((weights,), copies)
@assert outputs[1] === inputs
```

Keep the input graph unchanged during a copy. If a call throws, discard its `copies` dictionary because it can contain unfinished objects.

## Differences from Base.deepcopy

| Value | `specialized_deepcopy` behavior |
| --- | --- |
| `Ptr`, `Cstring`, `Cwstring`, `Core.LLVMPtr` | Throws `PointerCopyError` unless a copy method handles ownership. Copying an address alone cannot keep its target alive. |
| `WeakRef`, `WeakKeyDict` | Throws `PointerCopyError`. A field copy of a weak reference bypasses registration with the garbage collector. |
| `FunctionWrapper` | Copies the callable storage and rebuilds the object pointer. With Base, the copy can still call the original stateful callable. |
| `DiffCache`, `FixedSizeDiffCache` | Reuses a previously copied workspace or creates an empty one for `get_tmp`. |
| `IdSet` (Julia 1.11+) | Rebuilds the identity index. Base's copied index can still contain the original members' object IDs. |
| `Dict` and `Set` | Defers index repairs until the outermost copy returns, even for acyclic keys. See [Dictionary keys](#dictionary-keys). |
| Partial arrays (Julia 1.11+) | Limits element-wise copying of inline, reference-free values to the visible range. See [Array storage](#array-storage). |

### Fields a constructor can leave unset

Julia can distinguish an unset reference from a stored object. An inline field containing only data bytes has no such flag. If a constructor omits it, its bytes can include an arbitrary address or an invalid nested union tag.

For these optional fields, the copier preserves the bytes without calling a method. If their type can contain a raw pointer, it throws `PointerCopyError`, even for an initialized instance. For example, `Ref(ptr)` and `Ref{typeof(ptr)}()` have the same layout.

For an inline union field, this rule applies only to the member selected by the unset tag (the first in Julia's `Base.uniontypes` order). Other members use their normal copy methods. For example, a field declared as `Union{Nothing, Handle}` reads as `nothing` when unset, and an initialized `Handle` can use its ownership method. Copying an immutable struct stops at its first undefined reference field, as with `Base.deepcopy`.

### Dictionary keys

A key can refer back to its dictionary. Hashing a copied key during traversal can read an unfinished field or make two keys temporarily compare equal. The copier normally keeps the original slots. For a sparse dictionary it first builds a smaller index from the original keys. Once all fields are ready, it checks that each copied key finds its own slot. [Cyclic key example](test/testfixtures/examples/cyclic_key.jl)

The copier rebuilds a stale index in a separate table. If a key's hash or equality method raises `KeyError`, it retries missing lookups as it inserts entries into the copied dictionary itself. A chain of lookups using `get` can temporarily see default values.

Checks stop when no index changes. The copier allows up to 32 passes over the pending dictionaries, regardless of their size. Each rebuild can retry missing lookups for up to 32 rounds while it makes progress. Longer dependency chains can exceed these limits. Collisions and indexes that fail to stabilize raise `ArgumentError`. Persistent lookup errors and other errors from the key's methods propagate.

A dictionary needs no check if every copied key is identical (`===`) to its original, as numbers, symbols, strings and tuples of these are, whatever the declared key type. `IdDict` uses object identity and reinserts copied keys. A custom identity-based collection may also need to rebuild its index.

### Array storage

On Julia 1.11+, arrays that share a backing `Memory` normally share one copy of it. On Julia 1.10 each array gets its own buffer, as with Base.

A partial array can have unused slots outside its visible range. Inline elements without GC references have no marker for an unused slot. Even a zeroed slot can violate the assumptions of a custom copy method. The default copier visits only visible elements when these types require element-wise copying.

For pointer-free inline elements that require a copy method, such as a struct with a numeric union field, overlapping arrays keep their offsets into one copy of the full buffer. If a partial array is copied first, the copier tracks visited slots using one byte per slot. Later arrays run element methods only on newly exposed slots whose values still match the original under `===`.

If a custom method changes values, finish copying related ranges before resizing a copied vector. A write identical to the original value is indistinguishable from an untouched slot.

If the inline type can contain a raw pointer, the default copier uses a compact buffer to keep spare addresses out of the copy. The `copies` dictionary retains one entry per compacted range. Arrays covering the same range of the same memory reuse that buffer, even across calls. Different ranges can have separate buffers even if they overlap. If the full backing memory was copied first, the arrays reuse that copy.

Custom `Memory` and `MemoryRef` methods must supply enough storage for the array at the copied offset. When copying the backing `Memory` directly, every slot is visible. Initialize reference-free inline elements that require a copy method before exposing that storage.

### Other Base types

The field copier bypasses constructors and preserves field types, const and atomic fields, and undefined references. It registers mutable copies before descending into their fields so cycles retain the same object. A **plain value** is an `isbitstype` value containing no raw pointers. The copier reuses it without calling a custom method.

Strings, big numbers and `Core.SimpleVector` elements are copied. Locks are reset, and a copied condition starts with an empty wait queue. Symbols, types, tasks, regular expressions, methods, method instances and `GlobalRef` are shared.

## Custom copy methods

Define `SpecializedDeepcopy.specialized_deepcopy_internal(x::YourType, copies)`. The `copies::IdDict{Any,Any}` argument maps originals to copies, some still under construction.

A custom `Base.deepcopy_internal` method from another package must be ported to this API to apply here. To migrate from version 0.1, rename two-argument `specialized_deepcopy` method definitions and their recursive calls to `specialized_deepcopy_internal`. Leave public entry points as `specialized_deepcopy`.

1. Return the same concrete type as `x`. The public entry points and generic field and container copiers check this and raise `TypeError` on a mismatch.
2. Call `specialized_deepcopy_internal(value, copies)` for nested values. Never call `specialized_deepcopy` inside a copy method because that can finalize unfinished dictionaries.
3. For mutable objects, return an existing `copies[x]` or register the new copy before following a reference back to it. Its fields may still be unfinished.

Always start a copy with `specialized_deepcopy`. Wait until it returns before looking up keys in a copied `Dict` or checking membership in a copied `Set`. A recursive call can return a table with the right entries in stale slots. Even without cycles, a lookup can throw `KeyError` or silently return a default.

For a pointer in a Base container, such as `Vector{Ptr{Cvoid}}`, define the method on a type you own that holds the container. A method can also rebuild a weak-key cache on demand. [Weak-key cache example](test/testfixtures/examples/result_cache.jl)

For example, deliberately share a lookup table:

```julia
struct LookupTable
    values::Vector{Float64}
end
SpecializedDeepcopy.specialized_deepcopy_internal(x::LookupTable, copies) = x
```

Rebuild an index whose keys depend on object identity:

```julia
mutable struct Owner
    id::Int
end
struct OwnerIndex
    owners::Vector{Owner}
    slots::Dict{UInt, Int}
end
function OwnerIndex(owners)
    slots = Dict(objectid(owner) => i for (i, owner) in pairs(owners))
    return OwnerIndex(owners, slots)
end

function SpecializedDeepcopy.specialized_deepcopy_internal(x::OwnerIndex, copies)
    return OwnerIndex(specialized_deepcopy_internal(x.owners, copies))
end
```

For externally allocated memory, see `ExternBuffer` in [test/testfixtures/examples/externally_allocated_memory.jl](test/testfixtures/examples/externally_allocated_memory.jl). Its method allocates independent storage, preserves both owners while copying bytes, and installs a finalizer.

### FunctionWrappers

With FunctionWrappers 1.1.2 or later, the extension copies the wrapper's conversion root and points the wrapper at the copied storage. Base's standard conversion places the callable in an initialized `Ref`, so a wrapped callable can use its custom copy method even if it contains a pointer. A separate reference visited before the wrapper follows the ordinary rules for a `Ref`. [Stateful callable example](test/testfixtures/examples/wrapped_mutable_callable.jl)

Custom pointer conversions and cycles through unfinished boxed callables can defer pointer initialization until the first call. Make that call before using the wrapper concurrently. The wrapper erases the callable type, so copying it requires runtime dispatch and fails trim verification.

### PreallocationTools

The extension copies the data buffers of `DiffCache` and `FixedSizeDiffCache`. It memoizes one empty workspace container (`any_du` or `typed_du`, depending on the version) for `get_tmp` to fill on demand. If the graph already contains a copy of that container, the cache reuses it with its entries intact.

The trim suite covers `DiffCache` with a `Vector{Float64}` buffer. `LazyBufferCache` and `GeneralLazyBufferCache` use the generic copier. Their `Dict{Any, Any}` buffers require runtime dispatch.

### SharedArrays and SparseArrays

Each copied `SharedArray` gets a new shared-memory segment on the same workers. Pointer-containing elements use their ownership methods. Copying a reshaped `SharedArray` or its `sdata` separately also creates independent storage.

With Julia 1.14's SparseArrays, the extension uses the library's copy methods for CHOLMOD matrices, factorizations and solve workspaces, and for UMFPACK factorizations. A copied workspace starts empty and allocates its C buffers on demand. Older library versions lack these ownership methods and the package raises `PointerCopyError`.

## Trimmed programs

The generated path targets concrete field and element types. It also splits unions of concrete types and tuples with union elements, up to **16 concrete alternatives**. For example, `Tuple{Int, Union{Missing, Float64}}` has two alternatives. Captured variables in a closure follow the same rules as fields.

Abstract fields such as `Any` require runtime dispatch unless a custom method supplies the concrete type:

```julia
struct Registry
    owner::Any
end
function SpecializedDeepcopy.specialized_deepcopy_internal(x::Registry, copies)
    return Registry(specialized_deepcopy_internal(x.owner::Owner, copies))
end
```

This method requires the stored value to be an `Owner`. A reassigned closure capture lives in a `Core.Box` with an `Any` field and has the same dispatch problem.

The inference hook permits recursive copy calls up to a **type depth of 16**, subject to Julia's hard limits. A linked list can have any number of nodes at the same type depth. Nesting type parameters increases the depth from 1 for `Float64` to 3 for `Tuple{Vector{Float64}}`. Deeper calls can fail trim compilation. [Trim test cases](test/testfixtures/trim/shapes.jl)

Test the intended entry point with `juliac --trim=safe`, including any custom methods it calls.

## Other limits and errors

- Traversal is recursive. A sufficiently long linked list can raise `StackOverflowError`.
- Objects must satisfy their type's initialization rules. Using Julia internals to leave a required field unset can crash either copier.
- Copying a module raises `ErrorException`, as with Base.
- The package supports `Memory`. Other `GenericMemory` types, such as `AtomicMemory`, raise `PointerCopyError` because their storage is runtime-managed.

## Performance

Run `julia --project bench/deepcopy.jl`. It reports the lowest batch-average time per copy over one second, plus allocated bytes. These measurements used one Julia 1.13.4 thread on an Apple M5 Pro.

| Value | `Base.deepcopy` | `specialized_deepcopy` |
| --- | --- | --- |
| Numeric buffers (10 210 numbers in four vectors) | 1.06 µs, 84.7 kB | 0.89 µs, 84.3 kB |
| Small value (a vector, a struct and a string) | 0.10 µs, 3.7 kB | 0.06 µs, 512 B |
| 10 000 mutable structs in a vector | 719 µs, 1.70 MB | 169 µs, 512 kB |
| 100 media (nested structs, dicts and Union fields) | 137 µs, 375 kB | 35 µs, 252 kB |
| Dict of 1 000 vectors, String keys | 128 µs, 391 kB | 72 µs, 367 kB |
| Dict of 1 000 vectors, Symbol keys | 83 µs, 359 kB | 42 µs, 269 kB |
| Dict of 1 000 vectors, mutable keys | 142 µs, 391 kB | 83 µs, 386 kB |
| 1 000 immutable structs holding vectors | 384 µs, 1.11 MB | 107 µs, 761 kB |
| 10 000 mutable structs in a `Vector{Any}` | 714 µs, 1.70 MB | 238 µs, 512 kB |
| Linked list of 1 000 nodes | 78 µs, 122 kB | 44 µs, 122 kB |
| 10 000 `Union{Missing, Float64}` elements | 415 µs, 1.12 MB | 1.32 µs, 98.7 kB |
| 1 000 strings | 72 µs, 210 kB | 32 µs, 81.2 kB |

## Julia internals

The field copier reads constructor and layout metadata (`n_uninitialized` and `Base.DataTypeFieldDesc`) and uses Julia's runtime setter for const fields. It uses `Method.recursion_relation` to guide inference for recursive calls. Container copying depends on Julia's array storage layout and dictionary slot representation.

## Tests

```sh
julia --project -e 'import Pkg; Pkg.test()'
```

On Julia 1.12+, the suite also builds and runs a trimmed executable. Each trim shape compiles separately so shared compiled code cannot hide an inference failure.

The suite runs seeded and explicit fuzz cases, checks coverage of Base and standard-library copy methods, and tests ambiguities with extensions loaded. Released Julia versions also run Aqua and JET in the separate `test/qa` environment. CI exercises release and prerelease versions on Linux, macOS and Windows. [CI matrix](.github/workflows/CI.yml) · [Nightly matrix](.github/workflows/Nightly.yml)

The stress runners document their command-line options in [fuzz_hammer.jl](scripts/fuzz_hammer.jl) and [fuzz_trim.jl](scripts/fuzz_trim.jl).

To run the suite on Julia 1.10 through the newest prerelease at once, with juliaup installed:

```sh
julia scripts/test_all_versions.jl
```

Each run uses a temporary environment and writes `scripts/logs/tests_<channel>.log`. Any failed channel makes the script fail.

## License

[MIT](LICENSE).

## AI disclosure

AI coding assistants (Claude, by Anthropic) wrote large parts of the code, the tests and the documentation. The maintainer directed the work and reviewed each change before the commit.
