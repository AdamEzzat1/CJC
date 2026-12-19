# cjc-difffuzz

Generates well-typed CJC-Lang programs and checks that `cjc-eval`, MIR and `--mir-opt` agree on
each one, to the bit. Design: `docs/program/PHASE2-DESIGN.md`.

```
cargo run --release -p cjc-difffuzz -- run --seed 0 --count 10000 --profile mixed
cargo run --release -p cjc-difffuzz -- show --seed 42
cargo run --release -p cjc-difffuzz -- probe file.cjcl
```

`run` prints one minimized program per distinct disagreement and exits with 1 if there is any.
`--out DIR` also writes the minimized and the original program. A program depends only on the seed,
the profile and `--with-gaps`, so `show` with the same three reproduces it.

| File | Holds |
|---|---|
| `src/ast.rs` | Typed programs and their source form. Array lengths and tensor shapes are in the types |
| `src/gen.rs` | Generator, profiles, the list of known gaps |
| `src/run.rs` | Runs the executors, decides whether they agree, names the failure |
| `src/shrink.rs` | Makes a failing program small while it still fails the same way |

When a process dies without a report (stack overflow, out of memory), `--trace FILE` keeps the last
program that was started.

This is a separate tool from the cargo-fuzz targets in `fuzz/` and the bolero targets in
`tests/bolero_fuzz/`, which feed bytes to single components.
