# Job 0002 result: accepted (attempt 2)

- **CJC revision checked:** `ebc0cfe` (change in `15d911d`, CJC ADR-0050); Scholium branch `cjc-phase3-jobs`.
- **Gate:** attempt 1 `retry` (`25d8930f29f4`): no failing check; the second-order record could not carry
  gradcheck / adjoint / determinism. Attempt 2 `accept` (`dbf926969c48`): the second-order record now has its own
  required checks (owner decision 2026-12-21), including two new ones, `determinism` and `hvp_symmetry`
  (`crates/scholium-cjc/src/second_order.rs`). Ledger: `gate.jsonl`, intact.
- **Records:** 144, all pass: the 141-record sweep and the second-order record at seeds 1, 42, 987654321.

## Done when
- [x] `second_order_exact:{hessian,hessian_diag,double_backward}` pass: relative error ≤ 1.62e-16 at 4 seeds
  (bound 1e-13); off-diagonal exactly 0.
- [x] ⟨u, Hv⟩ = ⟨Hu, v⟩: new check `hvp_symmetry` on f(x) = sum(x)·sum(sin x), whose Hessian is full: relative
  5.1e-17. Also CJC's `hessian_vector_products_are_symmetric`.
- [x] independent of any step size: no `eps` in `hessian`, `hessian_diag`, `double_backward` (source); the new
  `determinism` check gives bit-identical Hessians on fresh graphs and on repeated calls.

## Weaknesses
- The exactness check uses one function, sum(sin(x)·x) in R⁴. The Checker added sigmoid and tanh `hessian_diag` at
  18 points to ±800 against mpmath: ≤ 1 and ≤ 4 ulp.
- `double_backward` is `hessian_diag` under its old name (it was the diagonal before the job too), so two of the
  three exactness checks run the same code.
- CJC's executors still accept an unused third `eps` argument to `hessian_diag` from `.cjcl`.

## Adapter change
`crates/scholium-cjc/src/second_order.rs`: no `eps`, `Result` returns, as the new cjc-ad API requires.
