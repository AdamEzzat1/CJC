# DAPP Phase 5 design: performance and memory, within the mosaic

- **Status:** APPROVED 2026-12-23 with the recommended answers (section 5). Every step still ends with a stop.
- **Branch:** `claude/dapp-phase5-performance`, base `dc7ef1c` (Phases 1-4 and the ABNG fix merged).
- **Program:** `docs/program/DAPP-PROGRAM-v2.md`, "Phase 5".
- **Free numbers:** journal 0059, claim C-77, ADR-0063 (0061 is held for Phase 3 step 5's open Q2).

## 1. What exists today (survey, 2026-12-22)

| Area | What the code has | Where |
|---|---|---|
| Kernels | `matmul` against Julia: 0.30-1.49x at 1 thread, 0.33-1.11x at 8 (last measured 2026-12-16). Exact `sum` and `dot` were improved in Phase 1; their Rust and Julia ratios were not re-measured | `docs/CLAIMS.md` C-21, C-22 |
| Compiled code | none. MIR is interpreted as a tree; every operation goes through the dynamic `Value` enum | `cjc-mir-exec/src/lib.rs:1229`, `:1664` |
| Scalar loops | about 270x slower than compiled Rust in MIR, 511x in eval (Phase 0) | C-23 |
| SSA | built for analysis; its optimizer has no caller in a shipped path | `docs/ARCHITECTURE-NOTES.md` section 2 |
| Static types | parameter annotations reach MIR as names (`ty_name`); expressions have no type | `cjc-mir/src/lib.rs:169` |
| Fusion | one pattern, `matmul` then `norm`; opt-in | `cjc-mir/src/fusion_rewrite.rs` |
| Schedules | who runs which chunk is already separate from how the work is partitioned (ADR-0060) | `cjc-runtime/src/runtime_policy.rs` |
| Uniqueness | `x = f(x, ..)` moves `x` into a few listed builtins (ADR-0048). Nothing else moves | `cjc-mir-exec/src/lib.rs:779` |
| Arena, tensor pool, binned allocator | tested code that no executor uses | `docs/MEMORY-MOSAIC.md` section 4 |
| Tape | keeps every node's tensor until the graph is dropped; no checkpointing | `cjc-ad/src/lib.rs:393`, `:1116` |

### Measured for this design

Probes and raw output: `bench_results/phase5_design/`. Three rounds, wall clock, release build from Phase 4. The
machine was not isolated, so only large effects count.

| Finding | Evidence |
|---|---|
| **M-1. Every `a[i] = v` copies the whole array, in both executors.** | 20,000 writes to a 4,000-element array take 0.63-0.68 s; 40,000 writes to an 8,000-element one take 2.6-2.8 s: twice the writes, twice the length, four times the time |
| **M-2. `t = t.set(i, v)` copies the whole tensor.** | By reading: `t.clone()` then a copy-on-write `set` (`cjc-mir-exec/src/lib.rs:4354`). The timings are too noisy to give a cost. Confirmed by byte counts in step 1 (C-77) |
| **M-3. A map inserted into itself leaks.** | 20,000 maps holding a 1,000-element tensor: peak 205 MB with `m.insert("self", m)`, 6 MB without |
| **M-4. The tape's memory is the forward values.** | 100 `tanh` nodes of 100,000 elements hold 80 MB; peak 89 MB |
| **M-5. An interpreted loop costs about 0.3 us per iteration in MIR, 0.8-0.9 us in eval.** | `scalar` and `call`, 1,000,000 iterations |

**Why M-1 happens.** The write clones the variable's `Rc` handle, then asks `Rc::make_mut` for a unique one. The
variable still holds the first handle, so the count is 2 and `make_mut` always copies (`cjc-mir-exec/src/lib.rs:6183`,
`cjc-eval/src/lib.rs:4632`). Moving the value out of the variable, writing, and moving it back keeps the count at 1.

## 2. Goal and limits

Close the gaps that are implementation cost, and leave the ones that are the price of determinism.

- **Same bits.** No step changes a numerical result. A step that would is named and approved first.
- **No FMA, no reassociation, no LLVM or Cranelift dependency.** Schedules never change the reduction tree.
- **Mosaic invariants** (`docs/MEMORY-MOSAIC.md` section 3) become property tests before any memory change.
- **The interpreters stay.** They are the reference that faster paths are compared against.
- **CANA's inputs do not move.** `arena_alloc_count` and trace events stay as they are. New work happens after the MIR
  passes, not as a new default pass, so CANA's trained models stay valid.
- **Speed claims** need interleaved A/B runs with an A/A control, or allocation counts.

## 3. Steps

### Step 1: measure again
Rerun `bench/baseline` against Rust and Julia, since Phase 0's numbers are stale. Add cases for M-1, M-2, M-4 and
element-wise chains, with allocation counts. Refresh the assembly gap list: each item is open, closed or declined.
**Done 2026-12-23:** journal 0059, `docs/ASM-GAP-ANALYSIS.md` "Status". Its additions to later steps are marked below.

### Step 2: stop needless copies (needs Q1)
- Property tests for the mosaic's invariants, on today's code first.
- Fix M-1 in both executors, for arrays and struct fields. When the array is shared, it still copies.
- Fix M-2 by extending ADR-0048's move to `t = t.set(..)`.
- M-3 as Q2 decides.
- *Added by step 1:* the `dot` builtin reads its inputs in place instead of copying them.
- **Done 2026-12-23:** journal 0060, ADR-0063.
- Gates: aliasing tests (`b = a; b[0] = 1` leaves `a` alone), failed writes leave the variable intact, fuzzer.

### Step 3: typed register code for numeric functions (needs Q3)
- Infer types from annotations and literals. A function whose locals are all `i64`, `f64` or `bool` qualifies;
  anything else runs in today's interpreter.
- Lower it to SSA, then to a flat register instruction list, and assign registers with linear scan (Poletto and Sarkar;
  Cranelift's allocator is the design to study).
- A small loop runs those instructions on unboxed 64-bit registers: no `Value`, no allocation, no `unsafe`.
- *Added by step 1:* calls between qualifying functions are covered too; they cost more than loops (537x Rust).
- It must match the interpreter in results, errors, integer wrap-around, division by zero and call depth. The fuzzer
  gets it as another executor.
- **Learning gate: you write the linear-scan allocator.** I prepare its contract, tests and a brute-force checker.

### Step 4: decide on machine code (stop and ask)
Measure step 3. If the remaining gap justifies it, step 3's instructions are the input to a small x86-64 encoder, SSE2
only. That needs `unsafe` executable memory through the operating system, and a second encoder for ARM Macs, where
CI often gets no machine. I bring the numbers and you decide then.

### Step 5: fusion and schedules
- Element-wise chains such as `a * b + c - d` run in one pass over blocks, with no temporary tensors. Each element sees
  the same operations in the same order, so the bits cannot change.
- Write the schedule/algorithm contract as an extension of ADR-0060: block size and threads are schedule; the
  reduction tree is algorithm. Property tests vary the schedule and compare bits.
- Tiling only where step 1 shows a gap.

### Step 6: memory (needs Q1)
In order of expected value, each kept only if it measures better:
1. Reuse analysis: extend "last use" beyond self-assignment, so a dead buffer is updated in place (Perceus).
2. Backward pass: add into a gradient buffer in place when its count is 1.
3. Tape checkpointing: keep some forward values and recompute the rest with `forward_op`, which runs the same
   operations and so gives the same bits. Opt-in; it trades time for memory.
4. `TensorPool` reuse, if allocation still shows up in profiles.
5. Written evaluations, no code: explicit allocator parameters (Zig), shared KV-cache blocks (vLLM).

### Step 7: accuracy bounds (needs Q4)
Bounds for `matmul`, `dot`, `sum` and `exp`, recorded beside Scholium's measured errors.

### Step 8: report
Benchmarks, fuzzer, Scholium sweep and ledger check, `cargo tree`, claims from C-77, the Phase 5 report, then stop.

## 4. Risks

- **Step 3 creates a third execution path.** A semantic mismatch is the main danger; the fallback and the fuzzer are
  the defence.
- **`cjcl run` uses the slower AST interpreter by default** (`cjc-cli/src/lib.rs`, ARCHITECTURE-NOTES section 2), so
  step 3 only helps `--mir-opt`. Changing the default is not in this plan.
- **This machine is noisy** (floor 52% in Phase 0). Small wins may not be provable here.
- **Size.** Step 3 is the largest piece of the program so far; every step ends with a stop for approval.

## 5. Questions for the owner

**Answered 2026-12-23: "Approve recommended".** Q1 yes, with the four answers listed in it. Q2 (a). Q3 (a). Q4 (a).

- **Q1, the mosaic.** Confirm `docs/MEMORY-MOSAIC.md` as the description of your memory model, with these answers to
  its section 6? (1) Today's working tiers are Stack and Rc; Arena is only a label. (3) The tensor pool and binned
  allocator stay unused unless step 6 measures a gain. (4) "Deterministic drop order" means the same free points, not
  the same addresses. (5) The mosaic is the set of mechanisms in its section 2. *Recommended: yes.*
- **Q2, cycles (M-3).** (a) An insert that would create a cycle becomes a runtime error in both executors.
  (b) `Map.insert` stores a copy; this also changes programs without cycles that rely on sharing. (c) Document the
  leak only. *Recommended: (a). Only programs that leak today change. The check walks the inserted value when it can
  contain a map, so nested inserts get slower; I would measure that.*
- **Q3, compiled code.** (a) Typed register code first, machine code decided at step 4. (b) Commit to machine code now.
  (c) Neither: kernels and memory only. *Recommended: (a). Step 3 is needed for (b) anyway.*
- **Q4, bounds.** (a) Derive the bounds by hand and test them against mpmath on hard inputs. (b) Install FPTaylor or
  Gappa. *Recommended: (a) first. Neither tool is installed, and I have not tried building them on Windows.*
