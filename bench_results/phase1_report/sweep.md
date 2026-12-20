# Scholium sweep of cjc-ad

- CJC revision: `ba93fd510184ed8e1100b2ada7c0fea373a9ebc8`
- Seed: `20261117` (rerun with `--seed 20261117` to reproduce)
- Records: 141 total, 5 not passing

## Not passing

| Op | Case | Check | Verdict | Summary |
| --- | --- | --- | --- | --- |
| cjc-ad::ln | [5] via backward | backward_consistency | Fail | backward and backward_with_seed disagree (max abs diff 1.110e-16) |
| cjc-ad::ln | [2, 3] via backward | backward_consistency | Fail | backward and backward_with_seed disagree (max abs diff 5.551e-17) |
| cjc-ad::clamp(-0.5,0.5) | [5] via backward | backward_consistency | Fail | backward and backward_with_seed differ only in the sign of zero (+0.0 vs -0.0): same values, different bits |
| cjc-ad::clamp(-0.5,0.5) | [2, 3] via backward | backward_consistency | Fail | backward and backward_with_seed differ only in the sign of zero (+0.0 vs -0.0): same values, different bits |
| cjc-ad::second_order | f(x)=sum(sin(x)*x), x in R^4 | second_order_exact:hessian | Fail | hessian is approximate: rel err 3.50e-11 vs closed form (exact AD would be ≲1e-13); consistent with finite differences |
| cjc-ad::second_order | f(x)=sum(sin(x)*x), x in R^4 | second_order_exact:hessian_diag | Fail | hessian_diag is approximate: rel err 3.50e-11 vs closed form (exact AD would be ≲1e-13); consistent with finite differences |
| cjc-ad::second_order | f(x)=sum(sin(x)*x), x in R^4 | second_order_exact:double_backward | Fail | double_backward is approximate: rel err 3.50e-11 vs closed form (exact AD would be ≲1e-13); consistent with finite differences |

## Passing

- cjc-ad::abs — [2, 3] via backward
- cjc-ad::abs — [2, 3] via backward_with_seed
- cjc-ad::abs — [5] via backward
- cjc-ad::abs — [5] via backward_with_seed
- cjc-ad::add — [2, 3] , [1, 3] via backward
- cjc-ad::add — [2, 3] , [1, 3] via backward_with_seed
- cjc-ad::add — [2, 3] , [1] via backward
- cjc-ad::add — [2, 3] , [1] via backward_with_seed
- cjc-ad::add — [2, 3] , [2, 1] via backward
- cjc-ad::add — [2, 3] , [2, 1] via backward_with_seed
- cjc-ad::add — [2, 3] , [2, 3] via backward
- cjc-ad::add — [2, 3] , [2, 3] via backward_with_seed
- cjc-ad::add — [2, 3] , [3] via backward
- cjc-ad::add — [2, 3] , [3] via backward_with_seed
- cjc-ad::add — [3] , [2, 3] via backward
- cjc-ad::add — [3] , [2, 3] via backward_with_seed
- cjc-ad::clamp(-0.5,0.5) — [2, 3] via backward_with_seed
- cjc-ad::clamp(-0.5,0.5) — [5] via backward_with_seed
- cjc-ad::cos — [2, 3] via backward
- cjc-ad::cos — [2, 3] via backward_with_seed
- cjc-ad::cos — [5] via backward
- cjc-ad::cos — [5] via backward_with_seed
- cjc-ad::div — [2, 3] , [1, 3] via backward
- cjc-ad::div — [2, 3] , [1, 3] via backward_with_seed
- cjc-ad::div — [2, 3] , [1] via backward
- cjc-ad::div — [2, 3] , [1] via backward_with_seed
- cjc-ad::div — [2, 3] , [2, 1] via backward
- cjc-ad::div — [2, 3] , [2, 1] via backward_with_seed
- cjc-ad::div — [2, 3] , [2, 3] via backward
- cjc-ad::div — [2, 3] , [2, 3] via backward_with_seed
- cjc-ad::div — [2, 3] , [3] via backward
- cjc-ad::div — [2, 3] , [3] via backward_with_seed
- cjc-ad::div — [3] , [2, 3] via backward
- cjc-ad::div — [3] , [2, 3] via backward_with_seed
- cjc-ad::elu — [2, 3] via backward
- cjc-ad::elu — [2, 3] via backward_with_seed
- cjc-ad::elu — [5] via backward
- cjc-ad::elu — [5] via backward_with_seed
- cjc-ad::exp — [2, 3] via backward
- cjc-ad::exp — [2, 3] via backward_with_seed
- cjc-ad::exp — [5] via backward
- cjc-ad::exp — [5] via backward_with_seed
- cjc-ad::gelu — [2, 3] via backward
- cjc-ad::gelu — [2, 3] via backward_with_seed
- cjc-ad::gelu — [5] via backward
- cjc-ad::gelu — [5] via backward_with_seed
- cjc-ad::layernorm — [2, 3] via backward
- cjc-ad::layernorm — [2, 3] via backward_with_seed
- cjc-ad::layernorm — [5] via backward
- cjc-ad::layernorm — [5] via backward_with_seed
- cjc-ad::ln — [2, 3] via backward_with_seed
- cjc-ad::ln — [5] via backward_with_seed
- cjc-ad::log2 — [2, 3] via backward
- cjc-ad::log2 — [2, 3] via backward_with_seed
- cjc-ad::log2 — [5] via backward
- cjc-ad::log2 — [5] via backward_with_seed
- cjc-ad::matmul — [2, 3] , [3, 4] via backward
- cjc-ad::matmul — [2, 3] , [3, 4] via backward_with_seed
- cjc-ad::mean — [2, 3] via backward
- cjc-ad::mean — [2, 3] via backward_with_seed
- cjc-ad::mean — [5] via backward
- cjc-ad::mean — [5] via backward_with_seed
- cjc-ad::mul — [2, 3] , [1, 3] via backward
- cjc-ad::mul — [2, 3] , [1, 3] via backward_with_seed
- cjc-ad::mul — [2, 3] , [1] via backward
- cjc-ad::mul — [2, 3] , [1] via backward_with_seed
- cjc-ad::mul — [2, 3] , [2, 1] via backward
- cjc-ad::mul — [2, 3] , [2, 1] via backward_with_seed
- cjc-ad::mul — [2, 3] , [2, 3] via backward
- cjc-ad::mul — [2, 3] , [2, 3] via backward_with_seed
- cjc-ad::mul — [2, 3] , [3] via backward
- cjc-ad::mul — [2, 3] , [3] via backward_with_seed
- cjc-ad::mul — [3] , [2, 3] via backward
- cjc-ad::mul — [3] , [2, 3] via backward_with_seed
- cjc-ad::neg — [2, 3] via backward
- cjc-ad::neg — [2, 3] via backward_with_seed
- cjc-ad::neg — [5] via backward
- cjc-ad::neg — [5] via backward_with_seed
- cjc-ad::pow(2.5) — [2, 3] via backward
- cjc-ad::pow(2.5) — [2, 3] via backward_with_seed
- cjc-ad::pow(2.5) — [5] via backward
- cjc-ad::pow(2.5) — [5] via backward_with_seed
- cjc-ad::relu — [2, 3] via backward
- cjc-ad::relu — [2, 3] via backward_with_seed
- cjc-ad::relu — [5] via backward
- cjc-ad::relu — [5] via backward_with_seed
- cjc-ad::scalar_mul(-1.75) — [2, 3] via backward
- cjc-ad::scalar_mul(-1.75) — [2, 3] via backward_with_seed
- cjc-ad::scalar_mul(-1.75) — [5] via backward
- cjc-ad::scalar_mul(-1.75) — [5] via backward_with_seed
- cjc-ad::selu — [2, 3] via backward
- cjc-ad::selu — [2, 3] via backward_with_seed
- cjc-ad::selu — [5] via backward
- cjc-ad::selu — [5] via backward_with_seed
- cjc-ad::sigmoid — [2, 3] via backward
- cjc-ad::sigmoid — [2, 3] via backward_with_seed
- cjc-ad::sigmoid — [5] via backward
- cjc-ad::sigmoid — [5] via backward_with_seed
- cjc-ad::silu — [2, 3] via backward
- cjc-ad::silu — [2, 3] via backward_with_seed
- cjc-ad::silu — [5] via backward
- cjc-ad::silu — [5] via backward_with_seed
- cjc-ad::sin — [2, 3] via backward
- cjc-ad::sin — [2, 3] via backward_with_seed
- cjc-ad::sin — [5] via backward
- cjc-ad::sin — [5] via backward_with_seed
- cjc-ad::softmax — [2, 3] via backward
- cjc-ad::softmax — [2, 3] via backward_with_seed
- cjc-ad::softmax — [5] via backward
- cjc-ad::softmax — [5] via backward_with_seed
- cjc-ad::sqrt — [2, 3] via backward
- cjc-ad::sqrt — [2, 3] via backward_with_seed
- cjc-ad::sqrt — [5] via backward
- cjc-ad::sqrt — [5] via backward_with_seed
- cjc-ad::sub — [2, 3] , [1, 3] via backward
- cjc-ad::sub — [2, 3] , [1, 3] via backward_with_seed
- cjc-ad::sub — [2, 3] , [1] via backward
- cjc-ad::sub — [2, 3] , [1] via backward_with_seed
- cjc-ad::sub — [2, 3] , [2, 1] via backward
- cjc-ad::sub — [2, 3] , [2, 1] via backward_with_seed
- cjc-ad::sub — [2, 3] , [2, 3] via backward
- cjc-ad::sub — [2, 3] , [2, 3] via backward_with_seed
- cjc-ad::sub — [2, 3] , [3] via backward
- cjc-ad::sub — [2, 3] , [3] via backward_with_seed
- cjc-ad::sub — [3] , [2, 3] via backward
- cjc-ad::sub — [3] , [2, 3] via backward_with_seed
- cjc-ad::sum — [2, 3] via backward
- cjc-ad::sum — [2, 3] via backward_with_seed
- cjc-ad::sum — [5] via backward
- cjc-ad::sum — [5] via backward_with_seed
- cjc-ad::tanhact — [2, 3] via backward
- cjc-ad::tanhact — [2, 3] via backward_with_seed
- cjc-ad::tanhact — [5] via backward
- cjc-ad::tanhact — [5] via backward_with_seed
- cjc-ad::transpose — [2, 3] via backward
- cjc-ad::transpose — [2, 3] via backward_with_seed
