# Scholium tensor sweep of cjc-runtime

- CJC revision: `d2bbd7577dd01d9a12d3d8259ebd4ae30837c6c7`
- Seed: `20261117`

| Family | Checks | Pass | Fail |
| --- | --- | --- | --- |
| elementwise and broadcasting | 79 | 79 | 0 |
| views, strides and layout | 37 | 37 | 0 |
| reductions | 58 | 58 | 0 |
| matmul family | 33 | 33 | 0 |
| indexing and sorting | 20 | 20 | 0 |
| neural-network ops | 12 | 12 | 0 |
| edge shapes | 18 | 17 | 1 |
| view consistency | 152 | 152 | 0 |

## Not passing

| Family | Check | Verdict | Summary |
| --- | --- | --- | --- |
| edge shapes | argmax of an empty tensor | Fail | returns index 0 for an empty tensor; there is no valid answer (should be an error) |
