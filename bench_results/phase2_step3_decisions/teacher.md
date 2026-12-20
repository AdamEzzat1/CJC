60298 cases. Error columns: largest error over the bound (above 1 breaks it). The teachers' bound is looser.

| Operation | Cases | Judged exactly | CJC | NumPy | Julia |
|---|---|---|---|---|---|
| `!=` | 678 |  |  |  |  |
| `%` | 1288 |  |  |  |  |
| `*` | 1527 |  |  |  |  |
| `* tensor` | 1676 |  |  |  |  |
| `**` | 455 |  |  |  |  |
| `+` | 8427 |  |  |  |  |
| `+ tensor` | 1698 |  |  |  |  |
| `-` | 1551 |  |  |  |  |
| `- tensor` | 1753 |  |  |  |  |
| `.abs` | 1030 |  |  |  |  |
| `.add` | 601 |  |  |  |  |
| `.binned_sum` | 667 | 667 | 1 | 0.522 | 0.593 |
| `.bmm` | 725 | 725 | 0.986 | 0.986 | 0.986 |
| `.gelu` | 1116 | 1116 | 0.5 | 0.5 | 0.5 |
| `.get` | 1494 |  |  |  |  |
| `.matmul` | 1385 | 1385 | 0.983 | 0.983 | 0.983 |
| `.max` | 632 |  |  |  |  |
| `.max_axis` | 269 |  |  |  |  |
| `.mean` | 614 | 614 | 0.719 | 0.504 | 0.504 |
| `.mean_axis` | 276 | 276 | 0.719 | 0.563 | 0.563 |
| `.min` | 663 |  |  |  |  |
| `.min_axis` | 286 |  |  |  |  |
| `.mul` | 574 |  |  |  |  |
| `.neg` | 1007 |  |  |  |  |
| `.relu` | 1071 |  |  |  |  |
| `.reshape` | 962 |  |  |  |  |
| `.scalar_mul` | 598 |  |  |  |  |
| `.set` | 593 |  |  |  |  |
| `.softmax` | 926 | 926 | 0.921 | 0.921 | 0.921 |
| `.std` | 585 | 585 | 0.188 | 0.188 | 0.188 |
| `.sub` | 613 |  |  |  |  |
| `.sum` | 635 | 635 | 1 | 0.5 | 0.5 |
| `.sum_axis` | 428 | 428 | 1 | 0.51 | 0.51 |
| `.transpose` | 775 |  |  |  |  |
| `.transpose_last_two` | 812 |  |  |  |  |
| `.var` | 625 | 625 | 0.381 | 0.381 | 0.381 |
| `.view_reshape` | 952 |  |  |  |  |
| `/` | 1306 |  |  |  |  |
| `/ tensor` | 1787 |  |  |  |  |
| `<` | 263 |  |  |  |  |
| `<=` | 310 |  |  |  |  |
| `==` | 675 |  |  |  |  |
| `>` | 307 |  |  |  |  |
| `>=` | 297 |  |  |  |  |
| `abs()` | 283 |  |  |  |  |
| `exp()` | 284 | 284 | 0.81 | 0.268 | 0.253 |
| `float()` | 180 |  |  |  |  |
| `floor()` | 296 |  |  |  |  |
| `len()` | 435 |  |  |  |  |
| `matmul()` | 1290 | 1290 | 0.971 | 0.971 | 0.971 |
| `neg` | 1023 |  |  |  |  |
| `neg tensor` | 2861 |  |  |  |  |
| `scalar * tensor` | 827 |  |  |  |  |
| `scalar + tensor` | 787 |  |  |  |  |
| `scalar - tensor` | 845 |  |  |  |  |
| `scalar / tensor` | 801 |  |  |  |  |
| `sqrt()` | 310 |  |  |  |  |
| `tanh()` | 297 | 297 | 0.5 | 0.387 | 0.437 |
| `tensor * scalar` | 823 |  |  |  |  |
| `tensor + scalar` | 812 |  |  |  |  |
| `tensor - scalar` | 827 |  |  |  |  |
| `tensor / scalar` | 812 |  |  |  |  |
| `tensor_slice()` | 1593 |  |  |  |  |

## semantics: `.max`, 6 cases (known: NaN rule for max, min and relu undecided, journal 0011)

CJC -inf, numpy nan, julia nan

`a.max()` with a = `nan`

## semantics: `.max_axis`, 2 cases (known: NaN rule for max, min and relu undecided, journal 0011)

CJC 1.3160155636816383e-10, numpy nan, julia nan

`a.max_axis(b)` with a = `Tensor.from_vec([-inf, 1.3160155636816383e-10, -106.7248280056763, nan, -inf, 0.06580077818408192, 506.2502411190367, -inf], [2, 4])`, b = `1`

## semantics: `.min`, 10 cases (known: NaN rule for max, min and relu undecided, journal 0011)

CJC inf, numpy nan, julia nan

`a.min()` with a = `Tensor.from_vec([nan], [1, 1, 1])`

## semantics: `.min_axis`, 6 cases (known: NaN rule for max, min and relu undecided, journal 0011)

CJC -inf, numpy nan, julia nan

`a.min_axis(b)` with a = `Tensor.from_vec([-inf, nan, nan, inf], [2, 2])`, b = `0`

## semantics: `.relu`, 17 cases (known: NaN rule for max, min and relu undecided, journal 0011)

CJC 0.0, numpy nan, julia nan

`a.relu()` with a = `nan`

## overflow shared with a teacher: `.std`, 115 cases (known: journal 0011)

CJC inf, exact 5e+299, inf x its bound; numpy inf, julia inf

`a.std()` with a = `Tensor.from_vec([-8.813638786384086, -1e+300], [2])`
