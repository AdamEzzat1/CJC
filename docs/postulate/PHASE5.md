# Postulate Phase 5 — what the network view reads from a run

Phase 5 of Postulate (the IDE, in its own workspace) draws the GradGraph a
run built and traces its first NaN/Inf. This is the CJC side: four read-only
additions to what Phase 1 exports. Nothing here changes a computed value,
and CJC still does not depend on Postulate.

## What was added

| Piece | Where |
|---|---|
| `NodeStats` per exported node: count, non-finite count, finite min/max, a 16-bin histogram (`HIST_BINS`) over `[min, max]`, and unit health (saturated sigmoid/tanh, dead ReLU; `null` for other ops) | `crates/cjc-ad/src/export.rs` |
| `NodeExport::hash`: FNV-1a 64 over the value's length and bits, then the gradient's (`value_hash`) | `crates/cjc-ad/src/export.rs` |
| `GradGraph::non_finite_origin()`: the first node in tape order whose value is non-finite while its operands are all finite; else the first parameter with a non-finite gradient (`in_gradient = true`) | `crates/cjc-ad/src/lib.rs` |
| `Tracker` records that origin on the backward pass it first appears (`NonFiniteOrigin { step, node, op, span, in_gradient, count }`), counts backward passes, and exposes `graph_len()` (`GradGraph::len()` of the last tape) | `crates/cjc-ad/src/tracker.rs` |
| `postulate/gradGraph` returns `graph_len` and `non_finite_origin`; nodes carry `stats` and `hash` | `crates/cjc-analyzer/src/postulate.rs` |

JSON per node gains:

```json
"stats": {"count": 8, "non_finite": 0, "min": -0.3, "max": 0.9,
          "hist": [1, 0, ...16 bins], "saturated": 2, "dead": null},
"hash": "9f3a61c2e07b0a11"
```

and the `gradGraph` response gains `"graph_len": 15` and
`"non_finite_origin": {"step": 0, "node": 4, "op": "Ln", "span": {...},
"in_gradient": false, "count": 4}` (or `null`).

### Why the origin is recorded per pass, not read from the export

The export is the **last** tape. A NaN born on pass 0 usually reaches the
parameters through the update, and from then on the first non-finite node of
every tape is a parameter. Reading the last tape would blame the wrong op on
the wrong line. So `Tracker` asks the graph on each backward pass, until it
has an answer, and keeps the first one.

### Determinism

The stats use only order-independent min/max and integer counts; the
histogram bins each value independently. The hash is over bits in tape order.
Both executors produce byte-identical exports
(`mlp_export_agrees_across_executors_byte_for_byte`).

## Gates (`tests/postulate_phase5.rs`)

| Gate | Check |
|---|---|
| MLP export = the tape and `grad()` | For `tests/postulate/mlp_gate.cjcl` (the Postulate fixture, copied): export node count = `graph_len()` = 15, and each parameter's `grad_norm` has the same bits as the Kahan L2 of the elements the program printed with `g.grad()`. Both executors. Poison: one ulp off, rejected. |
| Planted `log(0)` | Traced to op `Ln`, pass 0, the `g.ln(z)` line, 4 values, on both executors. Poison: the last tape's first bad node (`Parameter`, pass 4) is rejected by the same check. |
| Gradient-only NaN | `sqrt` of a zero parameter: finite forward, infinite gradient; traced to the parameter with `in_gradient = true`. |
| Stats | Hand-picked inputs: σ(±20) saturated (2), relu of four non-positives dead (4), tanh with \|x\| ∈ {3, 20} saturated (3); histogram sums equal finite counts. |
| Hashes | Equal across runs on the same seed; inputs equal across seeds; parameters (randn) differ. |

The HUD-side gates (real clicks, node count, norm bits against a separate
`cjcl run`, the NaN banner, run diff), with their poisons, are in Postulate's
`docs/PHASE5.md`.

A note on the MLP fixture: `mean(mul(d, d))` with `d` a `sub` is fused into
one `MseMean` node **in place**, so `Sub` and `Mul` stay on the tape and the
count is 15.

## The run panel: run probes and `.horus` traces

The second half of Phase 5. Postulate's run panel names the lines that copy
data still shared elsewhere, the call behind the peak, allocations per
backward pass and time per function, all computed from a saved trace.

### Probes (`crates/cjc-runtime/src/probe.rs`)

Thread-local and off unless a session is open (`probe::start` /
`probe::stop`). When off, every hook reads one `Cell<bool>` and returns:
no allocation, no other state, no effect on any value.

| Hook | Placed in | Records |
|---|---|---|
| `copied(SharedBuffer, …)` | `Buffer::make_unique` when the buffer is shared | a copy-on-write of a buffer |
| `cow_array` | `array_push` / `array_pop` / `array_reverse` and array index assignment, both executors | a copy-on-write of an array still held elsewhere |
| `copied(ViewMaterialized, …)` | `Tensor::to_contiguous` on a strided view | a view turned into a new tensor (not avoidable by sharing) |
| `on_alloc` / `on_free` | `cjc-analyzer`'s `CountingAlloc` | the executor thread's heap traffic |
| `site` | `eval_call` and the move-on-last-use path (`try_assign_move`), both executors | the call that is running |
| `fn_enter` / `fn_exit` | `Tracker::enter_fn` / `exit_fn` | user-function time (measured) |
| `mark(BACKWARD_PASS)` | `Tracker::after_graph_method` for `backward` | the end of each backward pass |

While a session is open the log allocates; those allocations are made under
a re-entrancy guard and are not logged.

### The trace (`crates/cjc-analyzer/src/run_probe.rs`)

`postulate/runReport` with `"profile": true` (and an optional
`"trace_path"`) does three things:
- interleaves 5 probed runs with the 5 plain timing runs;
- saves the first probed run's log as a polytrace `.horus` trace;
- returns, under `"profile"`: the path, the content hash, the event counts,
  and the overhead. The overhead is the median paired difference, as ms and
  as a share of the plain median.

The module doc gives the frame layout the HUD relies on:
- call sites, copies, `outside any call` and user functions are all
  `FrameKind::Native` frames, named by what they are;
- allocations, frees and copies are attributed to call sites;
- time is cut into samples of one quantum each;
- each backward pass is a zero-length zone.

### Gates (`crates/cjc-analyzer/tests/run_panel.rs`, 10 tests)

The binary installs `CountingAlloc`, as `cjc-analyzer` does. On
`tests/postulate/run_gate.cjcl` (a copy of Postulate's fixture):

- **The planted copy:** the alias plus push is the only copy in the run,
  exactly 200 copies of Σ k slots, charged to the push's line.
- **The control:** without the alias, nothing is copied.
- **The planted spike:** the 1 MiB `Tensor.zeros` is the peak's largest
  contributor, on its line.
- **Executors:** both record the same copies.
- **View copies:** a transposed reshape is a `ViewMaterialized` copy,
  marked unavoidable.
- **Backward passes:** there are 200 marks, one per step.
- **Reproducible:** copies, allocations and frees are identical from run to
  run.
- **No effect:** a probed run prints the same output and leaves the same
  tape bits as a plain one.
- **Off means off:** nothing is logged without a session.
- **Round trip:** the trace replays to the same content hash and report
  hash.

The HUD-side gate (real clicks on both lines, the overhead against a
probes-off run, reopening a copied trace) and its poisons are in Postulate's
`docs/PHASE5.md`.

### Limits

- **Coverage of copies:** only the three probed kinds are seen. A copy made
  inside an op (for example by `to_vec`) is not reported as one.
- **Attribution:** allocations by operators and literals between calls are
  charged to `outside any call`.
- **Cost when off:** "nothing" is by construction (one thread-local read
  per hook). It was not timed against a build without the hooks.
