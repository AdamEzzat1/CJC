# Importing a library: BAS-1 and core blockers 1 to 3

- **Date:** 2026-12-26
- **Status:** approved by Adam as recommended (Q1 to Q4), 2026-12-26. PR 1 done, see section 8
- **From:** Run 2 prompt, Phase 0, BAS-1 (`bas1_bastion_is_importable`)
- **Base:** `94aa49a`. The import code did not change in `673d314`.
- **Follows:** ADR-0047, which left qualified calls and access through a second module open

## 1. What happens today

Tried with `cjcl run --multi-file` and the shipped files:

| Program | Today | With `pub` on Bastion's functions |
|---|---|---|
| `import bastion.rolling`, then `rolling_var(..)` | undefined function | **works** |
| `import bastion.dist.norm_sf as tail`, then `tail(1.0)` | undefined function | **works** |
| `import bastion`, then `rolling_var(..)` | undefined function | undefined function |
| `import bastion.rolling as r`, then `r.rolling_var(..)` | undefined variable `r` | undefined variable `r` |
| `bastion.rolling::rolling_var(..)`, as `mod.cjcl` shows | does not parse | does not parse |
| `import` of a module that does not exist | no message; later "undefined function" | the same |

So BAS-1 has a small part, `pub`, and a design part: re-exports and qualified calls. Every later library depends on the second.

## 2. Six functions exist twice

Bastion has 62 functions, no name twice, and no calls between its files. Six have the name of a builtin. An imported function wins over a builtin (ADR-0047, rule 3), so `import bastion.infer` would silently change what `jarque_bera` means.

300 inputs each, half of them with NaN, infinities, huge values or very short arrays; `jarque_bera` tried once:

| Function | Against the builtin |
|---|---|
| `diff`, `ewma` | same output, 300 of 300 |
| `acf` | last digits differ in 144 |
| `cohens_d` | differs in 28, of these 6 of the 150 ordinary inputs, there in the last digit |
| `robust_scale` | differs in 54, all unusual: data with NaN becomes **all zeros**, the builtin gives NaN; empty data is an error, the builtin gives `[]` |
| `jarque_bera` | another type: an array; the builtin gives a record with names |

## 3. Design

### D1. `pub` on Bastion's functions
All except the six of D2. None is an internal helper: each has a documented purpose of its own.

### D2. Remove the six duplicates from Bastion
The builtins stay, and a program can call them without any import. `pacf`, `acf_with_ci`, `rolling_autocorr` and `hedges_g` then use the builtins. The last digits of their results may change; the commit names it.

### D3. Re-export with `pub import`
```
// bastion/mod.cjcl
pub import bastion.rolling
```
Then `import bastion` provides what `bastion.rolling` provides. A plain `import` stays private to its module, as today. Alternatives:
- *Every import is passed on.* No new syntax, but the helpers that a library imports would become visible to its users.
- *Only `mod.cjcl` passes on.* Short, but a file name would change the meaning of its content.

### D4. Qualified calls with a dot
```
import bastion.rolling as r
import bastion.dist
r.rolling_var(xs, 2)
dist.norm_sf(1.0)
```
- The name before the dot is the alias, or else the last part of the path. A variable of the same name wins.
- This parses today, as a method call on `r`. Only the resolver changes. A prototype of about 25 lines runs the example above.
- Alternative `r::rolling_var(..)`: cannot be confused with a method, but needs a new form in the parser, and every library call would look different from `Tensor.zeros(..)`.
- With an alias, `import m as r` provides only `r.f`, not also `f`. Today the alias of a module is ignored. This changes programs that use one.

With D4, libraries no longer need prefixes such as `sw_`.

### D5. Two imports with the same function
Today the first import wins silently. New: an error, but only if the name is used without a qualifier. It names both modules.

### D6. A missing module is an error
`import bastoin.rolling` says that the module was not found and where it was searched. Names that the runtime provides, such as `vizor`, stay allowed.

## 4. Steps

**PR 1, BAS-1:** D1 and D2. `tests/test_bastion_library.rs` loads the shipped files; today it uses copies. `bas1_*` turns green and joins the tests. `bas2_*` and `bas3_*` then fail for their real reason.
**PR 2, imports:** D3 to D6, an ADR that amends ADR-0047, both executors, `import bastion` in the tests.

**Gate for each:** both executors agree, planted mistakes are caught, and the full suite passes. For PR 1 also: the remaining 56 functions give the same bits as before, except the ones that D2 names.

## 5. Questions for Adam

- **Q1, duplicates (D2).** Remove the six, or keep them and accept that an import changes the builtin? *Recommended: remove. Two versions of one statistic with different digits do not fit this project.*
- **Q2, re-export (D3).** `pub import`, every import, or only `mod.cjcl`? *Recommended: `pub import`.*
- **Q3, qualified calls (D4).** Dot or `::`? *Recommended: dot.*
- **Q4, stricter errors (D5, D6).** *Recommended: yes. Both cases are silent mistakes today.*

## 6. Not part of this

- **Where libraries are found.** `import bastion` looks only next to the program, so a user must copy `lib/bastion` there. That belongs to the package manager, Phase A.
- **Core blockers 4 to 7:** Vizor in multi-file programs, `m[i][j] = v`, `==` and `sum` on arrays, and the reserved name `col`. They get a design of their own.
- **BAS-2 and BAS-3.** Adam writes the `rolling_var` fix (learning gate).

## 7. Risks

- **D4 and data.** If a module and a record in a global variable have the same name, the variable wins. So a new variable can hide a module; the error then says "no method".
- **D2 changes results** in the last digits for four functions. No test with stored values depends on them as far as known; PR 1 checks it.

## 8. After PR 1

- The names of the six and their users are as in D2. `hedges_g` also changes in one special case: with fewer than two values in a group it gives an error, not NaN.
- Two functions had never worked: `norm_logpdf` and `lognorm_pdf` used `PI`, which is the function `PI()`. Corrected in PR 1.
- `fractional_diff` computes (1+B)^d, not (1-B)^d. **Not** corrected in PR 1, because it changes results and Adam has not decided it. The test names it as known wrong.
