500 cases. Error columns: largest error over the bound (above 1 breaks it). The teachers' bound is looser.

| Operation | Cases | Judged exactly | CJC | NumPy | Julia |
|---|---|---|---|---|---|
| `data frames` | 500 |  |  |  |  |

## CJC differs: `data frames`, 5 cases

inner_join+arrange+filter+summarise: column s1, row 0: CJC 3.0, R 2.0

```
fn main() -> Any {
    let a = Csv.parse("k,g,x,y\na b,4,1.25,2\nbee,4,1.75,5\nCat,1,-0.5,2\na b,0,-0.75,5\n").view();
    let b = Csv.parse("k,w,z\na b,-1.25,2\nant,6.375809982566696,3\nCat,-0.25,3\nCat,0.0,3\n").view();
    let r = a.inner_join(b, "k", "k").arrange([desc("x")]).filter(dexpr_binop("<=", col("w"), 0.0)).group_by(["y"]).summarise("n", tidy_count(), "s0", tidy_max("y"), "s1", tidy_mean("y"));
    [r.column("y"), r.column("n"), r.column("s0"), r.column("s1")]
}
```

