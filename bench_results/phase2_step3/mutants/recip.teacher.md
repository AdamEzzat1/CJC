16054 cases. Error columns: largest error over the bound (above 1 breaks it). The teachers' bound is looser.

| Operation | Cases | Judged exactly | CJC | NumPy | Julia |
|---|---|---|---|---|---|
| `!=` | 184 |  |  |  |  |
| `%` | 385 |  |  |  |  |
| `*` | 459 |  |  |  |  |
| `* tensor` | 476 |  |  |  |  |
| `**` | 183 |  |  |  |  |
| `+` | 2336 |  |  |  |  |
| `+ tensor` | 505 |  |  |  |  |
| `-` | 511 |  |  |  |  |
| `- tensor` | 505 |  |  |  |  |
| `.abs` | 244 |  |  |  |  |
| `.add` | 145 |  |  |  |  |
| `.binned_sum` | 147 | 147 | 1 | 0.396 | 0.396 |
| `.bmm` | 140 | 140 | 0.98 | 0.98 | 0.98 |
| `.gelu` | 252 | 252 | 0.5 | 0.5 | 0.5 |
| `.get` | 321 |  |  |  |  |
| `.matmul` | 362 | 362 | 0.953 | 0.953 | 0.953 |
| `.max` | 145 |  |  |  |  |
| `.max_axis` | 75 |  |  |  |  |
| `.mean` | 161 | 161 | 0.534 | 0.201 | 0.205 |
| `.mean_axis` | 58 | 58 | 0.691 | 0.5 | 0.5 |
| `.min` | 149 |  |  |  |  |
| `.min_axis` | 68 |  |  |  |  |
| `.mul` | 151 |  |  |  |  |
| `.neg` | 247 |  |  |  |  |
| `.relu` | 265 |  |  |  |  |
| `.reshape` | 265 |  |  |  |  |
| `.scalar_mul` | 129 |  |  |  |  |
| `.set` | 141 |  |  |  |  |
| `.softmax` | 222 | 222 | 0.946 | 0.946 | 0.946 |
| `.std` | 145 | 145 | 0.213 | 0.213 | 0.213 |
| `.sub` | 131 |  |  |  |  |
| `.sum` | 163 | 163 | 1 | 0.453 | 0.453 |
| `.sum_axis` | 107 | 107 | 1 | 0.507 | 0.507 |
| `.transpose` | 224 |  |  |  |  |
| `.transpose_last_two` | 224 |  |  |  |  |
| `.var` | 144 | 144 | 0.339 | 0.339 | 0.339 |
| `.view_reshape` | 244 |  |  |  |  |
| `/` | 433 |  |  |  |  |
| `/ tensor` | 489 |  |  |  |  |
| `<` | 86 |  |  |  |  |
| `<=` | 78 |  |  |  |  |
| `==` | 180 |  |  |  |  |
| `>` | 61 |  |  |  |  |
| `>=` | 84 |  |  |  |  |
| `abs()` | 98 |  |  |  |  |
| `exp()` | 91 | 91 | 0.686 | 0.247 | 0.253 |
| `float()` | 83 |  |  |  |  |
| `floor()` | 85 |  |  |  |  |
| `len()` | 125 |  |  |  |  |
| `matmul()` | 340 | 340 | 0.97 | 0.97 | 0.97 |
| `neg` | 335 |  |  |  |  |
| `neg tensor` | 771 |  |  |  |  |
| `scalar * tensor` | 176 |  |  |  |  |
| `scalar + tensor` | 188 |  |  |  |  |
| `scalar - tensor` | 164 |  |  |  |  |
| `scalar / tensor` | 217 |  |  |  |  |
| `sqrt()` | 93 |  |  |  |  |
| `tanh()` | 111 | 111 | 0.337 | 0.383 | 0.337 |
| `tensor * scalar` | 189 |  |  |  |  |
| `tensor + scalar` | 183 |  |  |  |  |
| `tensor - scalar` | 199 |  |  |  |  |
| `tensor / scalar` | 204 |  |  |  |  |
| `tensor_slice()` | 378 |  |  |  |  |

## semantics: `**`, 35 cases (known: integer power saturates while `*` wraps, journal 0011)

CJC 9223372036854775807, exact 1208925819614629174706176, numpy 0

`(a ** b)` with a = `65536`, b = `5`

## semantics: `.min`, 5 cases (known: NaN rule for max, min and relu undecided, journal 0011)

CJC inf, numpy nan, julia nan

`a.min()` with a = `Tensor.from_vec([nan, nan], [2, 1])`

## semantics: `.min_axis`, 1 cases (known: NaN rule for max, min and relu undecided, journal 0011)

CJC 5.506863224479672e+301, numpy nan, julia nan

`a.min_axis(b)` with a = `Tensor.from_vec([nan, nan, nan, inf, 5.506863224479672e+301, inf, inf, inf, inf, 2.89059842914234e+301, -inf, -inf, nan, nan, -1.0152171765639294e+302], [3, 5])`, b = `1`

## semantics: `.relu`, 4 cases (known: NaN rule for max, min and relu undecided, journal 0011)

CJC 0.0, numpy nan, julia nan

`a.relu()` with a = `Tensor.from_vec([nan], [1])`

## overflow shared with a teacher: `.std`, 34 cases (known: journal 0011)

CJC inf, exact 5e+299, inf x its bound; numpy inf, julia inf

`a.std()` with a = `Tensor.from_vec([7.572810704342119, 1e+300], [2])`

## CJC wrong: `tensor / scalar`, 58 cases

CJC -5.618526457347288, exact -5.618526457347287, numpy -5.618526457347287

`(a / b)` with a = `-6.0`, b = `1.0678956565477882`

## semantics: `tensor / scalar`, 3 cases

CJC 0.01380368997760655, numpy 0.013803689977606552, julia 0.013803689977606552

`(a / b)` with a = `Tensor.from_vec([138036983717280.11, inf, 138036899776065.52, 138036899776065.52], [4])`, b = `1e+16`

