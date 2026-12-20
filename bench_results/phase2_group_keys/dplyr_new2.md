5000 cases. Error columns: largest error over the bound (above 1 breaks it). The teachers' bound is looser.

| Operation | Cases | Judged exactly | CJC | NumPy | Julia |
|---|---|---|---|---|---|
| `data frames` | 5000 |  |  |  |  |

## CJC differs: `data frames`, 2 cases

mutate+summarise: 7 rows, R 6

```
fn main() -> Any {
    let a = Csv.parse("k,g,x,y\na b,0,-1.75,4\nCat,-1,-2.0,-1\ndog,0,1.75,0\nCat,-2,0.25,-3\na b,2,-0.5,0\nbee,-2,1.25,-1\nant,-1,3.681093548010126,5\n").view();
    let b = Csv.parse("k,w,z\ndog,-1.0,-1\n").view();
    let r = a.mutate("m", dexpr_binop("*", col("y"), col("x"))).group_by(["m"]).summarise("n", tidy_count(), "s0", tidy_mean("m"), "s1", tidy_first("y"));
    [r.column("m"), r.column("n"), r.column("s0"), r.column("s1")]
}
```
