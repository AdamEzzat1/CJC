Seeds from 0: mixed 2000, scalar 2000, tensor 2000, parallel 100, teacher 2000, tidy 2000, grad 2000 programs.

Only crates that are linked into the fuzzer appear. Unit tests are not counted.

| Crate | Lines | Reached | Functions reached | mixed | scalar | tensor | parallel | teacher | tidy | grad |
|---|---|---|---|---|---|---|---|---|---|---|
| `cjc-abng` | 8024 | 1% | 0% | 0% | 0% | 0% | 0% | 0% | 1% | 0% |
| `cjc-ad` | 6236 | 42% | 59% | 0% | 0% | 0% | 0% | 0% | 1% | 41% |
| `cjc-ast` | 2141 | 0% | 1% | 0% | 0% | 0% | 0% | 0% | 0% | 0% |
| `cjc-cana` | 2250 | 43% | 37% | 43% | 40% | 43% | 34% | 0% | 33% | 33% |
| `cjc-cana-nss` | 210 | 0% | 0% | 0% | 0% | 0% | 0% | 0% | 0% | 0% |
| `cjc-data` | 10911 | 14% | 14% | 0% | 0% | 0% | 0% | 0% | 14% | 0% |
| `cjc-dharht` | 873 | 0% | 0% | 0% | 0% | 0% | 0% | 0% | 0% | 0% |
| `cjc-diag` | 736 | 4% | 11% | 4% | 4% | 4% | 3% | 3% | 3% | 3% |
| `cjc-eval` | 3712 | 30% | 34% | 26% | 19% | 26% | 15% | 0% | 17% | 14% |
| `cjc-hir` | 1227 | 31% | 36% | 31% | 30% | 31% | 13% | 13% | 12% | 12% |
| `cjc-lexer` | 827 | 30% | 60% | 29% | 28% | 29% | 22% | 28% | 23% | 23% |
| `cjc-locke` | 10245 | 0% | 0% | 0% | 0% | 0% | 0% | 0% | 0% | 0% |
| `cjc-mir` | 6007 | 39% | 42% | 39% | 39% | 39% | 20% | 7% | 18% | 19% |
| `cjc-mir-exec` | 5174 | 26% | 31% | 22% | 16% | 22% | 13% | 17% | 15% | 12% |
| `cjc-module` | 582 | 0% | 0% | 0% | 0% | 0% | 0% | 0% | 0% | 0% |
| `cjc-nss` | 5126 | 0% | 0% | 0% | 0% | 0% | 0% | 0% | 0% | 0% |
| `cjc-parser` | 1732 | 35% | 49% | 34% | 33% | 34% | 21% | 23% | 19% | 18% |
| `cjc-quantum` | 7819 | 0% | 0% | 0% | 0% | 0% | 0% | 0% | 0% | 0% |
| `cjc-regex` | 1129 | 0% | 0% | 0% | 0% | 0% | 0% | 0% | 0% | 0% |
| `cjc-repro` | 1336 | 46% | 41% | 15% | 15% | 15% | 11% | 12% | 5% | 44% |
| `cjc-runtime` | 19547 | 9% | 11% | 6% | 2% | 6% | 4% | 6% | 2% | 6% |
| `cjc-snap` | 1072 | 0% | 0% | 0% | 0% | 0% | 0% | 0% | 0% | 0% |
| `cjc-types` | 3321 | 14% | 4% | 14% | 14% | 14% | 14% | 14% | 14% | 14% |
| `cjc-vizor` | 4684 | 0% | 0% | 0% | 0% | 0% | 0% | 0% | 0% | 0% |
| `horus` | 121 | 3% | 4% | 0% | 0% | 0% | 0% | 0% | 3% | 0% |
| `polytrace` | 1882 | 0% | 0% | 0% | 0% | 0% | 0% | 0% | 0% | 0% |

## Files with the most lines never reached

| File | Lines | Reached | Never reached |
|---|---|---|---|
| `cjc-runtime/src/builtins.rs` | 4846 | 11% | 4312 |
| `cjc-data/src/lib.rs` | 4683 | 18% | 3848 |
| `cjc-mir-exec/src/lib.rs` | 5119 | 26% | 3807 |
| `cjc-ad/src/pinn.rs` | 3118 | 0% | 3118 |
| `cjc-types/src/lib.rs` | 2734 | 0% | 2728 |
| `cjc-eval/src/lib.rs` | 3712 | 30% | 2602 |
| `cjc-abng/src/graph.rs` | 2101 | 0% | 2101 |
| `cjc-vizor/src/render.rs` | 1746 | 0% | 1746 |
| `cjc-abng/src/serialize.rs` | 1693 | 0% | 1693 |
| `cjc-quantum/src/dispatch.rs` | 1617 | 2% | 1588 |
| `cjc-runtime/src/tensor.rs` | 2110 | 26% | 1556 |
| `cjc-locke/src/validation.rs` | 1552 | 0% | 1552 |
| `cjc-abng/src/dispatch.rs` | 1358 | 6% | 1274 |
| `cjc-runtime/src/linalg.rs` | 1160 | 0% | 1160 |
| `cjc-parser/src/lib.rs` | 1732 | 35% | 1133 |
| `cjc-regex/src/lib.rs` | 1129 | 0% | 1129 |
| `cjc-quantum/src/pure.rs` | 1126 | 0% | 1126 |
| `cjc-runtime/src/ml.rs` | 1045 | 0% | 1045 |
| `cjc-data/src/lazy.rs` | 963 | 0% | 963 |
| `cjc-locke/src/categorical.rs` | 910 | 0% | 910 |
| `cjc-runtime/src/hypothesis.rs` | 901 | 0% | 901 |
| `cjc-data/src/tidy_dispatch.rs` | 1239 | 27% | 899 |
| `cjc-dharht/src/dharht.rs` | 873 | 0% | 873 |
| `cjc-hir/src/lib.rs` | 1227 | 31% | 849 |
| `cjc-locke/src/drift.rs` | 765 | 0% | 765 |
