1000 cases. Error columns: largest error over the bound (above 1 breaks it). The teachers' bound is looser.

| Operation | Cases | Judged exactly | CJC | NumPy | Julia |
|---|---|---|---|---|---|
| `data frames` | 1000 |  |  |  |  |

## CJC differs: `data frames`, 9 cases

mutate+filter+left_join+summarise: 2 rows, R 1

```
fn main() -> Any {
    let a = Csv.parse("k,g,x,y\na b,0,0.0,-1\nbee,-1,-0.0,2\n").view();
    let b = Csv.parse("k,w,z\nbee,1.75,0\n").view();
    let r = a.mutate("m", dexpr_binop("-", col("g"), col("x"))).filter(dexpr_binop(">=", col("y"), -2.0)).left_join(b, "k", "k").group_by(["x"]).summarise("n", tidy_count(), "s0", tidy_last("x"));
    [r.column("x"), r.column("n"), r.column("s0")]
}
```
