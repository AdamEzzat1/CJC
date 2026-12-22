861 cases. Versions: {"julia": "1.10.13", "ForwardDiff": "1.5.0", "ChainRules": "1.74.15"}, {"jax": "0.4.35", "python": "3.11.3"}. Tolerance (ulp): {'y': 4, 'd': 8, 'h': 32}.

## Largest error against the 60-digit reference (ulp; inf = another kind)

| Op | CJC y | CJC d | CJC h | ChainRules d | ChainRules h | JAX d | JAX h |
|---|---|---|---|---|---|---|---|
| `abs` | 0 | 0 | 0 | 0 | 0 | 9.01e+15 | 0 |
| `clamp` | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| `cos` | 0.46 | 0.432 | 0.46 | 0.432 | 0.46 | inf | 0.46 |
| `cross_entropy` | 0.686 | 2.67 | 0.605 |  |  | 2.67 | 1.01 |
| `cross_entropy_onehot` | 0.591 | 0.461 | 0.605 |  |  | 0.667 | 1.01 |
| `div_num(2.0)` | 0.5 | 0 | 0 | 0 | 0 | 0 | 0 |
| `elu` | 0.39 | 0.429 | 0.429 |  |  | inf | inf |
| `exp` | 0.674 | 0.674 | 0.674 | 0.499 | inf | inf | inf |
| `gelu` | inf | inf | inf |  |  | inf | inf |
| `ln` | 0.495 | 0.468 | 0.791 | 0.468 | inf | 0.468 | 0.791 |
| `log2` | 0.366 | 0.582 | 1.31 | 0.582 | inf | 0.582 | 1.73 |
| `neg` | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| `pow(-0.5)` | 0.565 | 0.565 | 0.64 | 0.764 | inf | 0.471 | 0.64 |
| `pow(-1.0)` | 0.468 | 0.367 | 0.512 | 0.367 | inf | 0.367 | 0.488 |
| `pow(0.0)` | 0 | 0 | 0 | 0 | inf | inf | inf |
| `pow(0.5)` | 0.448 | 0.565 | 0.565 | 1.23 | 2.24 | 5.34e+22 | 0.471 |
| `pow(1.0)` | 0 | 0 | 0 | 0 | inf | 0 | inf |
| `pow(2.0)` | 0.491 | 0 | 0 | inf | inf | inf | 0 |
| `pow(2.5)` | 0.565 | 0.706 | 0.729 | 0.992 | inf | 0.569 | 4.53e+15 |
| `pow(3.0)` | 0.243 | 0.618 | 0.5 | 0.618 | inf | 0.618 | inf |
| `recip` | 0.468 | 0.791 | 0.657 | 0.367 | inf | 0.791 | 0.657 |
| `relu` | 0 | 0 | 0 |  |  | inf | 0 |
| `scalar_mul` | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| `selu` | 1.06 | 1.1 | 1.1 |  |  | inf | inf |
| `sigmoid` | inf | 0.945 | 1.2 |  |  | inf | inf |
| `silu` | inf | inf | inf |  |  | inf | inf |
| `sin` | 0.432 | 0.46 | 0.432 | 0.46 | 0.432 | 0.46 | inf |
| `softmax` | 0.621 | 0 | 0 |  |  | inf | inf |
| `sqrt` | 0.448 | 0.767 | 1.76 | 0.767 | 1.76 | inf | 1.97 |
| `square` | 0.491 | 0 | 0 | 0 | 0 | inf | 0 |
| `tanh` | 0.395 | 0.945 | 1.2 | 1.35 | 1.89 | inf | inf |

## CJC off the reference: 17 cases, 0 not known

### `gelu` d: 4 (known: GELU's tails, a Scholium job (journals 0047, 0049))
- ('[-2.0]', '[-0.08609925662361825]', '[-0.08609925662361838]', 9.244581002743073, {'JAX': '[-0.08609925662361831]'})
- ('[-20.0]', '[0.0]', '[-2.9424328724945027e-259]', inf, {'JAX': '[0.0]'})
- ('[1e+300]', '[nan]', '[1.0]', inf, {'JAX': '[nan]'})
- ('[-1e+300]', '[nan]', '[-0.0]', inf, {'JAX': '[nan]'})

### `gelu` h: 4 (known: GELU's tails, a Scholium job (journals 0047, 0049))
- ('[20.0]', '[-2.5664355193390006e-257]', '[-2.5620732028460162e-257]', 11799490285191.656, {'JAX': '[0.0]'})
- ('[-20.0]', '[-2.5664355193390006e-257]', '[-2.5620732028460162e-257]', 11799490285191.656, {'JAX': '[0.0]'})
- ('[1e+300]', '[nan]', '[-0.0]', inf, {'JAX': '[nan]'})
- ('[-1e+300]', '[nan]', '[-0.0]', inf, {'JAX': '[nan]'})

### `gelu` y: 2 (known: GELU's tails, a Scholium job (journals 0047, 0049))
- ('[-2.0]', '[-0.04540230591222494]', '[-0.04540230591222498]', 6.172449271209656, {'JAX': '[-0.04540230591222494]'})
- ('[-20.0]', '[-0.0]', '[-3.3754509563109673e-261]', inf, {'JAX': '[-0.0]'})

### `sigmoid` y: 1 (known: underflow below x = -745, as JAX (journal 0049, spec))
- ('[-745.0]', '[0.0]', '[5e-324]', inf, {'JAX': '[0.0]'})

### `silu` d: 2 (known: underflow below x = -745, as JAX (journal 0049, spec))
- ('[-745.0]', '[-0.0]', '[-2.1e-321]', inf, {'JAX': '[0.0]'})
- ('[-746.0]', '[-0.0]', '[-7.76e-322]', inf, {'JAX': '[0.0]'})

### `silu` h: 2 (known: underflow below x = -745, as JAX (journal 0049, spec))
- ('[-745.0]', '[-3.67e-321]', '[-2.095e-321]', 318.56114042900674, {'JAX': '[0.0]'})
- ('[-746.0]', '[-0.0]', '[-7.7e-322]', inf, {'JAX': '[0.0]'})

### `silu` y: 2 (known: underflow below x = -745, as JAX (journal 0049, spec))
- ('[-745.0]', '[-0.0]', '[-2.105e-321]', inf, {'JAX': '[-0.0]'})
- ('[-746.0]', '[-0.0]', '[-7.76e-322]', inf, {'JAX': '[-0.0]'})

## Conventions: no reference, CJC's kind differs from a teacher's

| Op | Quantity | CJC | Teachers | Inputs |
|---|---|---|---|---|
| `abs` | d | +0 | ChainRules +0, JAX finite | [0.0] |
| `abs` | d | +0 | ChainRules -0, JAX finite | [-0.0] |
| `abs` | d | +0 | ChainRules NaN, JAX finite | [nan] |
| `abs` | h | +0 | ChainRules NaN, JAX +0 | [nan] |
| `abs` | h | -0 | ChainRules +0, JAX +0 | [-inf] |
| `clamp` | d | +0 | ChainRules finite, JAX +0 | [nan] |
| `div_num(-0.0)` | h | -0 | ChainRules NaN, JAX +0 | [0.0], [-0.0], [5e-324], [-5e-324], [1e-310], [-1e-310] … |
| `div_num(-0.0)` | y | +inf | ChainRules +inf, JAX NaN | [-5e-324], [-1e-310] |
| `div_num(-0.0)` | y | -inf | ChainRules -inf, JAX NaN | [5e-324], [1e-310] |
| `div_num(0.0)` | h | +0 | ChainRules NaN, JAX +0 | [0.0], [-0.0], [5e-324], [-5e-324], [1e-310], [-1e-310] … |
| `div_num(0.0)` | y | +inf | ChainRules +inf, JAX NaN | [5e-324], [1e-310] |
| `div_num(0.0)` | y | -inf | ChainRules -inf, JAX NaN | [-5e-324], [-1e-310] |
| `exp` | h | +inf | ChainRules NaN, JAX +inf | [inf] |
| `ln` | h | -0 | ChainRules +0, JAX -0 | [inf] |
| `ln` | h | -inf | ChainRules NaN, JAX -inf | [0.0], [-0.0] |
| `ln` | y | NaN | JAX -inf | [-5e-324], [-1e-310] |
| `log2` | h | +0 | ChainRules +0, JAX -0 | [inf] |
| `log2` | h | -inf | ChainRules NaN, JAX -inf | [0.0], [-0.0] |
| `log2` | y | NaN | JAX -inf | [-5e-324], [-1e-310] |
| `neg` | h | -0 | ChainRules -0, JAX +0 | [inf], [-inf], [nan] |
| `pow(-0.5)` | d | -inf | ChainRules +inf, JAX -inf | [-0.0] |
| `pow(-0.5)` | h | +inf | ChainRules NaN, JAX +inf | [0.0], [-0.0] |
| `pow(-1.0)` | d | -0 | ChainRules +0, JAX -0 | [-inf] |
| `pow(-1.0)` | h | +0 | ChainRules +0, JAX -0 | [-inf] |
| `pow(-1.0)` | h | +inf | ChainRules NaN, JAX +inf | [0.0] |
| `pow(-1.0)` | h | -inf | ChainRules NaN, JAX -inf | [-0.0] |
| `pow(-1.0)` | y | -0 | ChainRules +0, JAX -0 | [-inf] |
| `pow(0.0)` | d | +0 | ChainRules -0, JAX -0 | [-inf] |
| `pow(0.0)` | d | +0 | ChainRules NaN, JAX NaN | [nan] |
| `pow(0.0)` | h | +0 | ChainRules +0, JAX -0 | [inf] |
| `pow(0.0)` | h | +0 | ChainRules -0, JAX -0 | [-inf] |
| `pow(0.0)` | h | +0 | ChainRules NaN, JAX NaN | [nan] |
| `pow(0.5)` | d | +0 | ChainRules NaN, JAX +0 | [inf] |
| `pow(0.5)` | h | +0 | ChainRules NaN, JAX -0 | [inf] |
| `pow(0.5)` | h | +0 | JAX -0 | [-inf] |
| `pow(0.5)` | h | -inf | ChainRules NaN, JAX -inf | [0.0], [-0.0] |
| `pow(1.0)` | d | finite | ChainRules NaN, JAX finite | [inf], [-inf], [nan] |
| `pow(1.0)` | h | +0 | ChainRules NaN, JAX +0 | [inf] |
| `pow(1.0)` | h | +0 | ChainRules NaN, JAX -0 | [-inf] |
| `pow(1.0)` | h | +0 | ChainRules NaN, JAX NaN | [nan] |
| `pow(2.0)` | d | +inf | ChainRules NaN, JAX +inf | [inf] |
| `pow(2.0)` | d | -inf | ChainRules NaN, JAX -inf | [-inf] |
| `pow(2.0)` | h | finite | ChainRules NaN, JAX finite | [inf], [-inf], [nan] |
| `pow(2.5)` | d | +inf | ChainRules NaN, JAX +inf | [inf] |
| `pow(2.5)` | h | +inf | ChainRules NaN, JAX +inf | [inf] |
| `pow(3.0)` | d | +inf | ChainRules NaN, JAX +inf | [inf], [-inf] |
| `pow(3.0)` | h | +inf | ChainRules NaN, JAX +inf | [inf] |
| `pow(3.0)` | h | -inf | ChainRules NaN, JAX -inf | [-inf] |
| `recip` | h | +0 | ChainRules NaN, JAX +inf | [0.0] |
| `recip` | h | +0 | ChainRules NaN, JAX -inf | [-0.0] |
| `recip` | h | NaN | ChainRules +0, JAX +0 | [inf] |
| `recip` | h | NaN | ChainRules -0, JAX -0 | [-inf] |
| `sqrt` | d | NaN | JAX -inf | [-5e-324], [-1e-310] |
| `sqrt` | h | +0 | ChainRules +0, JAX -0 | [inf] |
| `sqrt` | h | +inf | ChainRules NaN, JAX +inf | [-0.0] |
| `sqrt` | h | -inf | ChainRules NaN, JAX -inf | [0.0] |
| `sqrt` | h | NaN | JAX +inf | [-5e-324], [-1e-310] |
| `sqrt` | y | NaN | JAX -0 | [-5e-324], [-1e-310] |
| `square` | h | finite | ChainRules NaN, JAX finite | [inf], [-inf], [nan] |
