---
title: "ADR-0063: Element Writes in Place and No Map Cycles"
tags: [adr, runtime, memory, perf, determinism]
status: Accepted
date: 2026-12-23
---

# ADR-0063: Element Writes in Place and No Map Cycles

- **Status:** Accepted (2026-12-23), owner decisions Q1 and Q2 of `docs/program/PHASE5-DESIGN.md`
- **Crates:** `cjc-mir-exec` and `cjc-eval` (`exec_assign`, `assigned_object`, `try_tensor_set`), `cjc-runtime`
  (`det_map::insert_acyclic`, the `dot` builtin)
- **Extends:** [[ADR-0048 Executor Move on Last Use]], from listed builtins to element writes
- **Tests:** `tests/mosaic/mod.rs`
- **Journal:** `docs/journal/0060-writes-in-place.md`

## Context

`a[i] = v` cloned the variable's handle and then asked `Rc::make_mut` for a unique one. The variable still held the
first handle, so the count was always 2 and every write copied the array: n writes allocated n x n x 72 bytes.
`t = t.set(i, v)` did the same through a method call. Separately, `m.insert("self", m)` made a reference cycle, which
is never freed because CJC has no collector.

## Options considered

- **Move the value out of the variable and back** (the plan in the design). It needs a placeholder and a restore on
  every error path. Writing through the variable needs neither.
- **Extend the `OWNED_ARG_BUILTINS` list to methods.** `set` is a method with executor-side dispatch, not a shared builtin.
- **Cycles: `Map.insert` stores a copy.** It changes programs without cycles that rely on sharing.
- **Cycles: document the leak.** Leaves "no strong cycles" as an unchecked obligation.

## Decision

### D1: An element write goes through the variable
`a[i] = v`, `s.x = v` and `t = t.set(i, v)` take `&mut` access to the variable and write there. Copy-on-write decides as
before: a shared value is copied once, an unshared one never. A failed write leaves the variable as it was.

### D2: `t = t.set(..)` keeps the order of evaluation
The arguments run before `t` is read, as in any method call, so an argument may assign `t`. The fast path applies only
to the same variable on both sides, holding a tensor, with no function named `<variable>.set`.

### D3: An insert that would create a cycle is an error
`insert` and `add` on a map or set fail if the key or value already holds that map, directly or through arrays, tuples,
structs, enums, closures or other maps. `Value::Map` is the only container of values that is written through a shared
handle, so no other place can make a cycle.

## Measured cost

Interleaved old (`dc7ef1c`) and new, 9 rounds, release, i7-11390H, Windows 11, 2026-12-23
(`bench_results/phase5_step2/ab.md`). Output bits equal in every row.

| Case | new / old (range) | Bytes, old to new |
|---|---|---|
| 4,000 array writes, MIR | 0.0134 (0.0130-0.0177) | 1,153 MB to 1.2 MB |
| 4,000 array writes, eval | 0.0216 (0.0181-0.0234) | 1,153 MB to 1.2 MB |
| 4,000 tensor writes, MIR | 0.51 (0.38-0.58) | 130 MB to 2.7 MB |
| 4,000 tensor writes, eval | 0.49 (0.37-0.56) | 130 MB to 2.6 MB |
| `dot`, 1e6 | 0.58 (0.54-0.60) | 16 MB to 24 bytes |
| `dot`, 1e3; loops; calls | 0.95-1.08, ranges include 1 | unchanged except `dot` |
| map insert of a number | 1.10 (0.93-1.27); old against itself 1.06 (0.77-1.32) | not measured |
| **map insert of a 1,000-element array** | **6.7 (5.9-8.7), slower** | not measured |

The last row is D3's cost: about 2.6 us per insert, because the check looks at every element of the inserted value.

## Consequences

- Programs that used to leak through a map cycle now stop with "insert would create a cycle". A closure that captured
  a map can no longer be stored in that map.
- Inserting a large array or a nested map costs time proportional to its size. Numbers, strings and tensors cost nothing.
- A new `Value` variant that holds other values must be added to `reaches` in `det_map.rs`; its `match` has no default,
  so the compiler asks.
- Found here and fixed in ADR-0048 (its amendment of 2026-12-23): `a = array_push(a, x)` read `a` after `x`, so it gave
  a different result from `let c = array_push(a, x)` when `x` assigns `a`.

## Verification

`tests/mosaic`: random programs that share and write arrays, tensors and structs against a model with one Rust `Vec` per
variable (256 cases, three executors); allocation growth; one copy when shared; ten ways to close a cycle; a graph with
2^40 paths and no cycle. Mutants: copy-on-write switched off, and closures skipped in the cycle check; both caught. Full
suite 12,903 passed, 0 failed, 125 ignored (with the ADR-0048 fix). Fuzzer: 10,000 programs, no disagreement.
