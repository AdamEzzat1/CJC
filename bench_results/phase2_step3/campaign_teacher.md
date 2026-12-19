116168 cases. Error columns: largest error over the bound (above 1 breaks it). The teachers' bound is looser.

| Operation | Cases | Judged exactly | CJC | NumPy | Julia |
|---|---|---|---|---|---|
| `!=` | 1327 |  |  |  |  |
| `%` | 2342 |  |  |  |  |
| `*` | 2717 |  |  |  |  |
| `* tensor` | 3421 |  |  |  |  |
| `**` | 687 |  |  |  |  |
| `+` | 15612 |  |  |  |  |
| `+ tensor` | 3561 |  |  |  |  |
| `-` | 2788 |  |  |  |  |
| `- tensor` | 3568 |  |  |  |  |
| `.abs` | 2099 |  |  |  |  |
| `.add` | 1212 |  |  |  |  |
| `.binned_sum` | 1204 | 1204 | 1 | 0.462 | 0.462 |
| `.bmm` | 1392 | 1392 | 0.989 | 0.989 | 0.989 |
| `.gelu` | 2119 | 2119 | 0.5 | 0.5 | 0.5 |
| `.get` | 2834 |  |  |  |  |
| `.matmul` | 2734 | 2734 | 0.986 | 0.986 | 0.986 |
| `.max` | 1201 |  |  |  |  |
| `.max_axis` | 524 |  |  |  |  |
| `.mean` | 1226 | 1226 | 0.729 | 0.388 | 0.36 |
| `.mean_axis` | 557 | 557 | 0.769 | 0.54 | 0.54 |
| `.min` | 1177 |  |  |  |  |
| `.min_axis` | 508 |  |  |  |  |
| `.mul` | 1221 |  |  |  |  |
| `.neg` | 2098 |  |  |  |  |
| `.relu` | 2155 |  |  |  |  |
| `.reshape` | 1808 |  |  |  |  |
| `.scalar_mul` | 1250 |  |  |  |  |
| `.set` | 1205 |  |  |  |  |
| `.softmax` | 1842 | 1842 | 0.976 | 0.976 | 0.976 |
| `.std` | 1171 | 1171 | 0.168 | 0.168 | 0.168 |
| `.sub` | 1174 |  |  |  |  |
| `.sum` | 1222 | 1222 | 1 | 0.484 | 0.484 |
| `.sum_axis` | 884 | 884 | 1 | 0.631 | 0.631 |
| `.transpose` | 1647 |  |  |  |  |
| `.transpose_last_two` | 1684 |  |  |  |  |
| `.var` | 1231 | 1231 | 0.357 | 0.357 | 0.357 |
| `.view_reshape` | 1907 |  |  |  |  |
| `/` | 2430 |  |  |  |  |
| `/ tensor` | 3404 |  |  |  |  |
| `<` | 593 |  |  |  |  |
| `<=` | 595 |  |  |  |  |
| `==` | 1335 |  |  |  |  |
| `>` | 577 |  |  |  |  |
| `>=` | 606 |  |  |  |  |
| `abs()` | 574 |  |  |  |  |
| `exp()` | 569 | 569 | 0.81 | 0.296 | 0.257 |
| `float()` | 269 |  |  |  |  |
| `floor()` | 522 |  |  |  |  |
| `len()` | 772 |  |  |  |  |
| `matmul()` | 2656 | 2656 | 0.991 | 0.991 | 0.991 |
| `neg` | 1820 |  |  |  |  |
| `neg tensor` | 5338 |  |  |  |  |
| `scalar * tensor` | 1536 |  |  |  |  |
| `scalar + tensor` | 1551 |  |  |  |  |
| `scalar - tensor` | 1507 |  |  |  |  |
| `scalar / tensor` | 1593 |  |  |  |  |
| `sqrt()` | 544 |  |  |  |  |
| `tanh()` | 571 | 571 | 0.789 | 0.555 | 0.445 |
| `tensor * scalar` | 1541 |  |  |  |  |
| `tensor + scalar` | 1619 |  |  |  |  |
| `tensor - scalar` | 1625 |  |  |  |  |
| `tensor / scalar` | 1599 |  |  |  |  |
| `tensor_slice()` | 3113 |  |  |  |  |

## CJC wrong: `**`, 28 cases (known: integer power goes through f64, journal 0011)

CJC 79792266297612000, exact 79792266297612001, numpy 79792266297612001

`(a ** b)` with a = `2401`, b = `5`

## semantics: `**`, 178 cases (known: integer power saturates while `*` wraps, journal 0011)

CJC 9223372036854775807, exact 18446744073709551616, numpy 0

`(a ** b)` with a = `65536`, b = `4`

## semantics: `.max`, 15 cases (known: NaN rule for max, min and relu undecided, journal 0011)

CJC -inf, numpy nan, julia nan

`a.max()` with a = `nan`

## semantics: `.max_axis`, 2 cases (known: NaN rule for max, min and relu undecided, journal 0011)

CJC 0.0, numpy nan, julia nan

`a.max_axis(b)` with a = `Tensor.from_vec([4.081632653061224e+298, inf, 2.6666666666666668e+300, 0.0, 0.0, nan], [2, 3])`, b = `1`

## semantics: `.min`, 15 cases (known: NaN rule for max, min and relu undecided, journal 0011)

CJC inf, numpy nan, julia nan

`a.min()` with a = `nan`

## semantics: `.min_axis`, 5 cases (known: NaN rule for max, min and relu undecided, journal 0011)

CJC inf, numpy nan, julia nan

`a.min_axis(b)` with a = `Tensor.from_vec([nan, nan, nan, nan, nan, nan], [2, 3])`, b = `0`

## semantics: `.relu`, 33 cases (known: NaN rule for max, min and relu undecided, journal 0011)

CJC 0.0, numpy nan, julia nan

`a.relu()` with a = `nan`

## overflow shared with a teacher: `.std`, 228 cases (known: journal 0011)

CJC inf, exact 5e+299, inf x its bound; numpy inf, julia inf

`a.std()` with a = `Tensor.from_vec([1e+300, 4.215328299717724], [2])`

## overflow shared with a teacher: `.var`, 2 cases (known: journal 0011)

CJC inf, exact 0.0, inf x its bound; numpy 0.0, julia inf

`a.var()` with a = `Tensor.from_vec([-1e+300, -1e+300, -1e+300, -1e+300, -1e+300, -1e+300, -1e+300, -1e+300, -1e+300, -1e+300, -1e+300, -1e+300, -1e+300, -1e+300, -1e+300, -1e+300], [4, 4])`
