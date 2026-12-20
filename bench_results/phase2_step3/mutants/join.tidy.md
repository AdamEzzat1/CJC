500 cases. Error columns: largest error over the bound (above 1 breaks it). The teachers' bound is looser.

| Operation | Cases | Judged exactly | CJC | NumPy | Julia |
|---|---|---|---|---|---|
| `data frames` | 500 |  |  |  |  |

## CJC differs: `data frames`, 12 cases

filter+distinct+distinct+left_join: 2 rows, R 3

```
fn main() -> Any {
    let a = Csv.parse("k,g,x,y\ndog,5,2.0,4\nant,5,1.25,-3\nbee,3,-1.9089625661865828,5\n").view();
    let b = Csv.parse("k,w,z\nbee,9.672564071083318,3\ndog,-6.503673309080464,-3\nant,-1.3543377837339676,1\nbee,1.0,1\nél,6.9087891612683645,-2\nant,-5.089638065196953,4\n").view();
    let r = a.filter(dexpr_binop(">", col("g"), -0.5)).distinct(["k"]).distinct(["g"]).left_join(b, "k", "k");
    [r.column("k"), r.column("g"), r.column("x"), r.column("y"), r.column("w"), r.column("z")]
}
```

