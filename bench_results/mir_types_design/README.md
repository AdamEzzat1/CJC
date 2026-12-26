# Evidence for `docs/program/MIR-TYPES-DESIGN.md` (2026-12-26, code at `d8c28cb`)

The prototype lived in a scratch clone. It is kept here as text; nothing builds it.

- `corpus.txt`: which kinds inference knows in the repository's 212 `.cjcl` programs outside the fuzzer's own folder, and where the time goes.
  Synthetic programs (`bench_results/phase*`, `fuzz/`) are left out of the counts, not of the check for wrong kinds.
- Kinds checked against real values while the programs ran: 129,542,785 / 197,641,603 / 210,153,838 checks for the three levels, 0 wrong.
  With one rule made wrong on purpose (`Int / Int` is `Float`): 14 / 2,822 / 3,666 wrong, in 10 programs.
- `builtin_kinds_seen.txt`: builtin, argument kinds, result kind, as observed. The third level uses it, on the same programs it was
  learned from, so that level is an estimate.
- `loop/`: one hot loop, 15 interleaved rounds, release without LTO, Windows 11. Median ns per iteration (range):
  `a_indexed` 394 (362-425), `b` without indexing 381 (346-415), `c` as register code 17.2 (15.8-27.7), empty program 0.3.
- `loop/e1`, `loop/e2`: the same function with and without `let i = k * 3`. With the label refused, as today: 67.4, 72.6, 71.0 ms.
  With the refusal removed in the clone: 3.67, 3.62, 3.77 ms. Functions compiled in the corpus: 43 with the refusal, 44 without.
- `annotations/`: programs whose values do not match their annotations. All of them run in both executors.
- `cjcl check` rejects 38 of 41 programs in `examples/`, `demos/` and `demo/`.
- Files: `patch.py` adds the hooks, `run.py` runs the programs, `sum.py` prints `corpus.txt`.
