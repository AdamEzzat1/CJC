# Phase 5 step 6: memory ideas evaluated, not built

- **Date:** 2026-12-24. **Decided with:** `PHASE5-STEP6-DESIGN.md` (Q1 and Q2)
- **Measurements:** `bench_results/phase5_step6/`, ten programs

## 1. Explicit allocators (Zig): not now

**The idea.** A function that allocates takes the allocator as a parameter, so the caller chooses: an arena, a fixed buffer, the general
heap. This is as the program describes it; the Zig manual could not be opened from here, so nothing below rests on its details.

**Where it could go in CJC-Lang:**

| Place | For | Against |
|---|---|---|
| The language (`fn f(x: Tensor, mem: Any)`) | the reader sees which functions allocate | `@nogc` already states and checks that, without a parameter in every signature |
| The runtime (`Tensor::add(&self, other, mem)`) | tensors of one call could come from an arena | a tensor is a `Buffer` = `Rc<RefCell<Vec<f64>>>`, freed when its last handle goes; an arena frees all at once, so it needs proof that no handle is left |
| A destination (`add_into(a, b, out)`) | no allocator, no lifetime question | works only for a buffer that already exists; `tensor_arith` (ADR-0066) does this for temporaries |

**Decision.** Take the destination form where a profile asks for it, and leave the other two. `FrameArena`, `BinnedAllocator` and `TensorPool`
exist and no executor uses them (`docs/MEMORY-MOSAIC.md`, section 2). Passing allocators around would not change that: what is missing is
the proof of lifetime, not the parameter.

**Look again when** escape analysis also decides where a value lives in an executor.

## 2. Shared KV-cache blocks (vLLM): a good design, no program for it yet

**What vLLM does** ([Automatic Prefix Caching](https://docs.vllm.ai/en/latest/design/prefix_caching.html)): a block is identified by a hash of
its parent block's hash and its own tokens. Only full blocks are shared. Each block counts the requests that use it; at zero it joins a queue
and the least recently used is evicted first. The page does not mention copy-on-write, although the program asks for it by that name: a full
block is never written again, so there is nothing to copy.

**What CJC-Lang has** (`crates/cjc-runtime/src/paged_kv.rs`): blocks of 16 tokens, all allocated at the start, and a table from logical to
physical block that is always the identity. One cache serves one sequence. `as_tensor` copies all tokens at each read.

**How it would look here:** `Vec<Rc<KvBlock>>` and a `fork` that clones the handles. Full blocks stay shared; `Rc::make_mut` copies the last,
partly filled one at the next `append`. Reference counts free the blocks, so no queue is needed. Forking is explicit, so no hash and no
collision can decide which numbers are read. Results cannot change: a shared block holds the bits that a copy would hold.

**Decision.** Not built. Only two programs use the cache, both benchmarks, and each has one sequence. Sharing saves memory for several sequences
with a common start, such as beam search. The first improvement would be another: a read that does not copy.

**Beyond the KV cache:** arrays and tensors already share whole buffers and copy at the first write. Sharing *parts* would help a program
that changes a few elements of a large shared tensor. No program measured does that.

## 3. Recomputing forward values: from about 1 GB of them

The tape keeps the result of each operation. A dense layer has at most three (product, bias, activation), so a network keeps about

    24 bytes x batch x width x layers

| Network | Forward values |
|---|---|
| the largest measured here (peak of the whole program) | 1.5 MB |
| batch 64, width 256, 8 layers | 3 MB |
| batch 256, width 1024, 32 layers | 201 MB |
| batch 256, width 1024, 160 layers | 1 GB |

This is arithmetic, not a measurement. Keeping every k-th layer, with k near the square root of the layers, costs about one more forward pass and
keeps about 2k layers. **Build it when** a program's forward values reach about 1 GB; until then it only costs time.

## 4. The other two ideas

- **Reuse of named tensors at their last use.** At most 4% of the allocations measured. Look again when a program spends its time in
  operations on large *named* tensors; the quantum demo is the nearest (up to 30% of its bytes).
- **`TensorPool`.** Its buffers hold elements, and most allocations are handles, shapes and argument lists. Look again when large buffers of
  the same size are allocated and freed in a loop.
