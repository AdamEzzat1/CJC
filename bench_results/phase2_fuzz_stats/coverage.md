Seeds from 0: mixed 2000, scalar 2000, tensor 2000, parallel 100, stats 2000, teacher 2000, tidy 2000, grad 2000 programs.

Only crates that are linked into the fuzzer appear. Unit tests are not counted.

| Crate | Lines | Reached | Functions reached | mixed | scalar | tensor | parallel | stats | teacher | tidy | grad |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `cjc-abng` | 8024 | 1% | 0% | 0% | 0% | 0% | 0% | 0% | 0% | 1% | 0% |
| `cjc-ad` | 6191 | 41% | 59% | 0% | 0% | 0% | 0% | 0% | 0% | 1% | 41% |
| `cjc-ast` | 2138 | 0% | 0% | 0% | 0% | 0% | 0% | 0% | 0% | 0% | 0% |
| `cjc-cana` | 2374 | 41% | 36% | 41% | 38% | 41% | 32% | 40% | 0% | 31% | 31% |
| `cjc-cana-nss` | 229 | 0% | 0% | 0% | 0% | 0% | 0% | 0% | 0% | 0% | 0% |
| `cjc-data` | 10794 | 14% | 14% | 0% | 0% | 0% | 0% | 0% | 0% | 14% | 0% |
| `cjc-dharht` | 873 | 0% | 0% | 0% | 0% | 0% | 0% | 0% | 0% | 0% | 0% |
| `cjc-diag` | 733 | 3% | 8% | 3% | 3% | 3% | 2% | 3% | 2% | 2% | 2% |
| `cjc-eval` | 3704 | 30% | 34% | 26% | 19% | 26% | 16% | 20% | 0% | 17% | 14% |
| `cjc-hir` | 1227 | 31% | 36% | 31% | 30% | 31% | 13% | 30% | 13% | 12% | 12% |
| `cjc-lexer` | 827 | 29% | 56% | 28% | 27% | 28% | 21% | 28% | 27% | 22% | 22% |
| `cjc-locke` | 10245 | 0% | 0% | 0% | 0% | 0% | 0% | 0% | 0% | 0% | 0% |
| `cjc-mir` | 6007 | 40% | 42% | 39% | 39% | 39% | 20% | 39% | 7% | 18% | 19% |
| `cjc-mir-exec` | 5166 | 26% | 31% | 22% | 16% | 22% | 13% | 17% | 17% | 15% | 12% |
| `cjc-module` | 582 | 0% | 0% | 0% | 0% | 0% | 0% | 0% | 0% | 0% | 0% |
| `cjc-nss` | 5126 | 0% | 0% | 0% | 0% | 0% | 0% | 0% | 0% | 0% | 0% |
| `cjc-parser` | 1732 | 35% | 49% | 34% | 33% | 34% | 21% | 34% | 23% | 19% | 18% |
| `cjc-quantum` | 7819 | 0% | 0% | 0% | 0% | 0% | 0% | 0% | 0% | 0% | 0% |
| `cjc-regex` | 1129 | 0% | 0% | 0% | 0% | 0% | 0% | 0% | 0% | 0% | 0% |
| `cjc-repro` | 1389 | 43% | 27% | 13% | 13% | 13% | 10% | 28% | 11% | 2% | 39% |
| `cjc-runtime` | 19658 | 21% | 22% | 6% | 2% | 6% | 4% | 15% | 6% | 2% | 6% |
| `cjc-snap` | 1072 | 0% | 0% | 0% | 0% | 0% | 0% | 0% | 0% | 0% | 0% |
| `cjc-types` | 3321 | 14% | 4% | 14% | 14% | 14% | 14% | 14% | 14% | 14% | 14% |
| `cjc-vizor` | 4702 | 0% | 0% | 0% | 0% | 0% | 0% | 0% | 0% | 0% | 0% |
| `horus` | 121 | 3% | 4% | 0% | 0% | 0% | 0% | 0% | 0% | 3% | 0% |
| `polytrace` | 1882 | 0% | 0% | 0% | 0% | 0% | 0% | 0% | 0% | 0% | 0% |

## Files with the most lines never reached

| File | Lines | Reached | Never reached |
|---|---|---|---|
| `cjc-runtime/src/builtins.rs` | 4849 | 21% | 3828 |
| `cjc-mir-exec/src/lib.rs` | 5111 | 26% | 3798 |
| `cjc-data/src/lib.rs` | 4603 | 18% | 3782 |
| `cjc-ad/src/pinn.rs` | 3118 | 0% | 3118 |
| `cjc-types/src/lib.rs` | 2734 | 0% | 2728 |
| `cjc-eval/src/lib.rs` | 3704 | 30% | 2594 |
| `cjc-abng/src/graph.rs` | 2101 | 0% | 2101 |
| `cjc-vizor/src/render.rs` | 1749 | 0% | 1749 |
| `cjc-abng/src/serialize.rs` | 1693 | 0% | 1693 |
| `cjc-quantum/src/dispatch.rs` | 1617 | 2% | 1588 |
| `cjc-locke/src/validation.rs` | 1552 | 0% | 1552 |
| `cjc-runtime/src/tensor.rs` | 2069 | 27% | 1516 |
| `cjc-abng/src/dispatch.rs` | 1358 | 6% | 1274 |
| `cjc-runtime/src/linalg.rs` | 1160 | 0% | 1160 |
| `cjc-parser/src/lib.rs` | 1732 | 35% | 1133 |
| `cjc-regex/src/lib.rs` | 1129 | 0% | 1129 |
| `cjc-quantum/src/pure.rs` | 1126 | 0% | 1126 |
| `cjc-runtime/src/ml.rs` | 1045 | 3% | 1011 |
| `cjc-data/src/lazy.rs` | 938 | 0% | 938 |
| `cjc-locke/src/categorical.rs` | 910 | 0% | 910 |
| `cjc-data/src/tidy_dispatch.rs` | 1240 | 27% | 900 |
| `cjc-dharht/src/dharht.rs` | 873 | 0% | 873 |
| `cjc-hir/src/lib.rs` | 1227 | 31% | 849 |
| `cjc-locke/src/drift.rs` | 765 | 0% | 765 |
| `cjc-ast/src/lib.rs` | 715 | 0% | 715 |
