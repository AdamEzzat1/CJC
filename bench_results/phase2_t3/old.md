30955 cases. Error columns: largest error over the bound (above 1 breaks it). The teachers' bound is looser.

| Operation | Cases | Judged exactly | CJC | NumPy | Julia |
|---|---|---|---|---|---|
| `!=` | 334 |  |  |  |  |
| `%` | 714 |  |  |  |  |
| `*` | 853 |  |  |  |  |
| `* tensor` | 845 |  |  |  |  |
| `**` | 296 |  |  |  |  |
| `+` | 4533 |  |  |  |  |
| `+ tensor` | 881 |  |  |  |  |
| `-` | 865 |  |  |  |  |
| `- tensor` | 865 |  |  |  |  |
| `.abs` | 488 |  |  |  |  |
| `.add` | 308 |  |  |  |  |
| `.binned_sum` | 319 | 319 | 1 | 0.45 | 0.45 |
| `.bmm` | 333 | 333 | 0.986 | 0.986 | 0.986 |
| `.gelu` | 584 | 584 | 0.5 | 0.5 | 0.5 |
| `.get` | 728 |  |  |  |  |
| `.matmul` | 627 | 627 | 0.986 | 0.986 | 0.986 |
| `.max` | 330 |  |  |  |  |
| `.max_axis` | 122 |  |  |  |  |
| `.mean` | 345 | 345 | 0.6 | 0.302 | 0.302 |
| `.mean_axis` | 132 | 132 | 0.676 | 0.353 | 0.353 |
| `.min` | 308 |  |  |  |  |
| `.min_axis` | 117 |  |  |  |  |
| `.mul` | 306 |  |  |  |  |
| `.neg` | 526 |  |  |  |  |
| `.relu` | 556 |  |  |  |  |
| `.reshape` | 451 |  |  |  |  |
| `.scalar_mul` | 321 |  |  |  |  |
| `.set` | 345 |  |  |  |  |
| `.softmax` | 447 | 447 | 0.906 | 0.906 | 0.906 |
| `.std` | 302 | 302 | 0.162 | 0.162 | 0.162 |
| `.sub` | 280 |  |  |  |  |
| `.sum` | 304 | 304 | 1 | 0.45 | 0.45 |
| `.sum_axis` | 198 | 198 | 1 | 0.564 | 0.564 |
| `.transpose` | 374 |  |  |  |  |
| `.transpose_last_two` | 410 |  |  |  |  |
| `.var` | 353 | 353 | 0.331 | 0.331 | 0.331 |
| `.view_reshape` | 464 |  |  |  |  |
| `/` | 777 |  |  |  |  |
| `/ tensor` | 878 |  |  |  |  |
| `<` | 170 |  |  |  |  |
| `<=` | 161 |  |  |  |  |
| `==` | 348 |  |  |  |  |
| `>` | 157 |  |  |  |  |
| `>=` | 171 |  |  |  |  |
| `abs()` | 181 |  |  |  |  |
| `exp()` | 184 | 184 | 0.81 | 0.248 | 0.252 |
| `float()` | 115 |  |  |  |  |
| `floor()` | 166 |  |  |  |  |
| `len()` | 251 |  |  |  |  |
| `matmul()` | 641 | 641 | 0.991 | 0.991 | 0.991 |
| `neg` | 582 |  |  |  |  |
| `neg tensor` | 1354 |  |  |  |  |
| `scalar * tensor` | 403 |  |  |  |  |
| `scalar + tensor` | 343 |  |  |  |  |
| `scalar - tensor` | 363 |  |  |  |  |
| `scalar / tensor` | 430 |  |  |  |  |
| `sqrt()` | 162 |  |  |  |  |
| `tanh()` | 191 | 191 | 0.789 | 0.412 | 0.442 |
| `tensor * scalar` | 381 |  |  |  |  |
| `tensor + scalar` | 403 |  |  |  |  |
| `tensor - scalar` | 420 |  |  |  |  |
| `tensor / scalar` | 396 |  |  |  |  |
| `tensor_slice()` | 763 |  |  |  |  |

## semantics: `.max`, 2 cases

CJC inf, numpy nan, julia nan

`a.max()` with a = `Tensor.from_vec([inf, inf, nan, inf, inf, nan, nan, inf], [2, 4])`

## semantics: `.max_axis`, 1 cases

CJC -0.0, numpy nan, julia nan

`a.max_axis(b)` with a = `Tensor.from_vec([-5.084647732645621, 7e-300, -16.333333333333332, nan, -inf, 0.875, -11.20083270084888, -0.0, -1.7e-299, 0.5, -49.00000000000001, 0.0, -1.8888888888888888, -0.5, -16.918347066086277, -0.0, -0.3469387755102041, 5.928968146064262, -27.111181480984722, -0.0], [5, 4])`, b = `0`

## semantics: `.min`, 2 cases

CJC inf, numpy nan, julia nan

`a.min()` with a = `Tensor.from_vec([nan, nan, nan, nan, nan, nan], [3, 2])`

## semantics: `.min_axis`, 2 cases

CJC -0.06370508863012525, numpy nan, julia nan

`a.min_axis(b)` with a = `Tensor.from_vec([-0.06370508863012525, nan, nan, -9.647563985997634e-07, -0.0, -0.04175043965502135, 6.314841965538287, 4.707027881629145e+20, 2859845.3379829917, 3.62846133682955], [5, 2])`, b = `1`

## semantics: `.relu`, 9 cases

CJC 0.0, numpy nan, julia nan

`a.relu()` with a = `nan`

## overflow shared with a teacher: `.std`, 50 cases (known: journal 0011)

CJC inf, exact 5e+299, inf x its bound; numpy inf, julia inf

`a.std()` with a = `Tensor.from_vec([1e+300, 4.215328299717724], [2])`
