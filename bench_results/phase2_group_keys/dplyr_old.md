1000 cases. Error columns: largest error over the bound (above 1 breaks it). The teachers' bound is looser.

| Operation | Cases | Judged exactly | CJC | NumPy | Julia |
|---|---|---|---|---|---|
| `data frames` | 1000 |  |  |  |  |

## CJC differs: `data frames`, 112 cases

mutate+summarise: column m, row 0: CJC '-3.5569564759579078', R -3.5569564759579078

```
fn main() -> Any {
    let a = Csv.parse("k,g,x,y\ndog,1,-2.5569564759579078,-1\n").view();
    let b = Csv.parse("k,w,z\nbee,-2.2576571314533744,4\n").view();
    let r = a.mutate("m", dexpr_binop("+", col("y"), col("x"))).group_by(["m"]).summarise("n", tidy_count(), "s0", tidy_min("g"));
    [r.column("m"), r.column("n"), r.column("s0")]
}
```
