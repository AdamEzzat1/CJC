# The memory mosaic, as the code implements it

**Status: CONFIRMED by Adam, 2026-12-23** (Phase 5 Q1 and Q2; answers in section 6).
Written 2026-12-13 against master `ebe9cf7`. Sources: `docs/memory_model_2_0.md`,
`CJC-Lang_Obsidian_Vault/04_Runtime/*`, and the code cited below. Where the code and the docs
disagree, this note follows the code and lists the disagreement in section 4.

The word "mosaic" does not appear anywhere in the repository. It names the whole arrangement
below: several small, specialised memory mechanisms, each with its own determinism contract,
instead of one general allocator plus a collector.

## 1. The model in one paragraph

CJC has no tracing garbage collector. Every heap value in the `Value` enum is reference
counted (`Rc`), so memory is freed at the exact program point where the last reference goes
away, which makes freeing deterministic for a deterministic program. Mutation of shared data is
copy-on-write: a write checks the reference count and copies only when someone else can see
the data. Escape analysis in MIR labels each `let` as Stack, Arena or Rc, and `@nogc` functions
are statically checked to perform no heap allocation. Around this core sit special-purpose
regions (a scratchpad and a paged KV cache for inference, an aligned pool for SIMD weights,
a slab behind the legacy `gc_alloc` builtin) whose job is to allocate once up front and then
never again in the hot loop. The design rule is "no cycles": with no collector, a strong
cycle would leak.

## 2. The pieces, and what each actually does today

| Piece | Code | Live in executors? | Contract |
| --- | --- | --- | --- |
| **Rc heap** (the real default) | `Value` variants in `crates/cjc-runtime/src/value.rs:138-250` (`String(Rc<String>)`, `Array(Rc<Vec<Value>>)`, `Map(Rc<RefCell<DetMap>>)`, `Tensor` via `Buffer`, opaque `Rc<dyn Any>` for GradGraph, TidyView, etc.) | Yes, everywhere | Freed when refcount reaches 0. No `impl Drop` exists in any runtime crate, so dropping has no side effects. |
| **COW buffer** | `crates/cjc-runtime/src/buffer.rs:28-120`: `Buffer<T>` is `Rc<RefCell<Vec<T>>>`; `set()` calls `make_unique()`, which deep-copies iff `Rc::strong_count > 1` | Yes: every `Tensor` holds one (`tensor.rs:74-86`, plus `shape`, `strides`, `offset` for views) | Writes never become visible through another handle. `borrow_data_mut()` skips the check: callers must `make_unique()` first (`buffer.rs:94`). |
| **Uniqueness for arrays** | `Rc::make_mut` in builtins; move-on-last-use (ADR-0048) in both executors | Yes | `x = array_push(x, v)` moves `x` into the call when it is the last use, so refcount is 1 and `make_mut` mutates in place: O(1) amortised instead of O(n). |
| **Escape analysis** | `crates/cjc-mir/src/escape.rs` | Annotation only | Seeds every `let` as Arena, demotes to Rc on return, closure capture, storage in a literal/container, unknown callee, field/index assignment, or `mut`. Primitives are Stack. Intraprocedural; unknown = escapes. |
| **`@nogc` verifier** | `crates/cjc-mir/src/nogc_verify.rs` (call-graph fixpoint over `may_gc`, seeded from `cjc_types::effect_registry`; indirect calls are conservatively `may_gc`) plus `escape::has_heap_alloc` | Yes, at compile time | A `@nogc` function may not reach a GC-effect builtin or bind an Arena/Rc value. |
| **Frame arena** | `crates/cjc-runtime/src/frame_arena.rs` (`FrameArena`, `ArenaStore`: 4 KB pages, bump cursor, `reset()`) | **No.** See section 4 | Tested primitive only. |
| **Object slab** | `crates/cjc-runtime/src/object_slab.rs`, wrapped by `gc.rs::GcHeap` | Only behind the `gc_alloc` / `gc_collect` / `gc_live_count` builtins (`cjc-mir-exec/src/lib.rs:2656-2675`, `cjc-eval/src/lib.rs:2448`) | LIFO slot reuse, same alloc sequence = same slot indices; `collect` is a no-op. |
| **Binned allocator** | `crates/cjc-runtime/src/binned_alloc.rs` (13 size classes 16 B-64 KB, LIFO free lists, one backing `Vec<u8>`) | **No.** Only re-exported from `lib.rs` | Same free/alloc sequence = same addresses. |
| **Tensor pool** | `crates/cjc-runtime/src/tensor_pool.rs` (thread-local, size-keyed buffer reuse) | **No.** No caller outside its own file | Reuse changes addresses, never values. |
| **Aligned pool** | `crates/cjc-runtime/src/aligned_pool.rs` | Yes, via `AlignedByteSlice.from_bytes` | 16-byte alignment; copies once only when the source is misaligned. |
| **Scratchpad** | `crates/cjc-runtime/src/scratchpad.rs` | Yes, `Scratchpad.new` | One `[max_seq_len, dim]` allocation at construction; `append` copies into it, `as_tensor` is a zero-copy view sharing the buffer. |
| **Paged KV cache** | `crates/cjc-runtime/src/paged_kv.rs` | Yes, `PagedKvCache.new` | Fixed 16-token blocks, all allocated at construction, logical-to-physical block table. **No sharing between sequences, no refcounts per block.** |
| **Tiled matmul** | `crates/cjc-runtime/src/tensor_tiled.rs` | Listed in docs as memory layer 5; it is a compute kernel, not an allocator | Fixed tile order. |

## 3. The invariants I would have to preserve

These are what I take "preserve the mosaic" to mean. Each is stated so it can be tested.

1. **Deterministic free points.** Memory is released when the last `Rc` drops, which depends
   only on program order. No collector, no finaliser, no `Drop` side effects.
2. **COW visibility.** After `b = a` (sharing) and a write through `b`, `a` reads unchanged.
   This holds for `Buffer`, and for arrays via `Rc::make_mut`.
3. **In-place only when unique.** An in-place write happens only when the refcount is 1
   (`make_unique`, `make_mut`, ADR-0048's moved argument). This is the Perceus / Lean 4
   "reuse when unique" idea, done at runtime rather than proven at compile time.
4. **`@nogc` is a static guarantee.** If the verifier accepts a function, no path through it
   reaches a GC-effect builtin or an Arena/Rc binding. Indirect calls count as allocating.
5. **Escape analysis is sound in one direction only.** Anything labelled Arena or Stack truly
   does not escape; Rc is always a safe answer.
6. **Allocation layout is a function of the allocation sequence** (slab, binned allocator,
   arena), and allocator state never influences numerical values. Addresses may differ
   between runs on the global allocator; values may not.
7. **No strong cycles.** Enforced since 2026-12-23: an insert that would make a map contain itself is an error
   (ADR-0063). Rules 1 to 3, 7 and 8 are tested in `tests/mosaic`.
8. **Both executors behave identically**, including the `arena_alloc_count` counter, which
   feeds the CANA energy model and must not change (`cjc-mir-exec/src/lib.rs:258-271`).

## 4. Where the code and the docs disagree

These matter for Phase 5, because several "tiers" the prompt and the docs describe are not
wired in.

1. **There is no runtime frame arena.** `AllocHint::Arena` is computed and counted, but no
   value is allocated in an arena. The comment at `cjc-mir-exec/src/lib.rs:258-271` says the
   `ArenaStore` machinery was removed because it never allocated anything, and that arena
   elision is unimplemented (`docs/PERF_P3_LITERAL_ELISION_DESIGN.md`). So today the
   effective tiers are **Stack and Rc**; Arena is a label.
2. **`BinnedAllocator` and `TensorPool` have no callers.** They are tested library code.
3. **`ObjectSlab` backs only the legacy `gc_alloc` builtins**, not ordinary values.
4. **"Weak only" is not enforced, and `Weak` is not used.** `grep Weak` finds nothing in
   `crates/`. `Value::Map` is `Rc<RefCell<DetMap>>` and `m.insert(k, v)` mutates in place
   (`cjc-mir-exec/src/lib.rs:5271-5277`, `cjc-eval/src/lib.rs:4028`), so `m.insert("self", m)`
   looks like it would create a strong cycle and leak. **Unverified**: I have not run it.
   **Update 2026-12-22: verified.** 20,000 such maps, each holding a 1,000-element tensor, peak at 205 MB,
   against 6 MB without the self-insert (`bench_results/phase5_design/`, `cyc` and `nocyc`).
   The functional `map_set` copies (`builtins.rs:4664-4672`) and cannot cycle.
5. **The paged KV cache has no copy-on-write block sharing.** The vLLM idea the prompt asks
   to generalise (refcounted prefix blocks shared between sequences) would be new work, not
   an extension of existing sharing.
6. `memory_model_2_0.md` reports "2,273 tests"; the workspace is far larger now. Its file
   inventory and line counts are stale.

## 5. How this differs from Rust ownership (for the record)

Rust ownership is checked at compile time and frees at scope end. The mosaic is dynamic:
sharing is free (an `Rc` clone), uniqueness is discovered at runtime from the refcount, and
the only static checks are escape analysis and `@nogc`. That is why Perceus and Lean 4 are
the right teachers for Phase 5 (they make the runtime refcount check a compile-time fact)
and the borrow checker is not.

## 6. Questions for Adam before anything memory-related changes

**Answered 2026-12-23** by approving the recommendations in `docs/program/PHASE5-DESIGN.md` section 5:
(1) yes, the working tiers are Stack and Rc, and Arena is only a label. (2) Enforced at run time: an insert that would
create a cycle becomes an error in both executors. (3) Both stay unused unless Phase 5 step 6 measures a gain.
(4) The same free points, not the same addresses. (5) The mosaic is the mechanisms in section 2.

1. Is section 2 right that the effective tiers today are Stack and Rc, with Arena only a
   label? Or is there a branch where P3 arena elision landed?
2. Should "no cycles" be **enforced** (reject or copy on `Map.insert` of a map into itself or
   an ancestor), or is it a programmer obligation? If enforced, where: type checker, runtime
   check, or making `Map.insert` copy like `map_set`?
3. Are `BinnedAllocator` and `TensorPool` meant to be wired in, or kept as tested
   primitives? Phase 5's "liveness-based tensor-pool reuse" would wire `TensorPool`.
4. Does "deterministic drop order" mean only "same program, same free points" (true today),
   or also "same addresses" (true only for the slab and binned allocator, not for the global
   allocator that `Rc` uses)?
5. Is the mosaic the set of mechanisms in section 2, or is there a design note of yours I
   haven't found (the word "mosaic" isn't in the repo or the vault)?
