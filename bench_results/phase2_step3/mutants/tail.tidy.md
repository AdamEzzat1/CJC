500 cases. Error columns: largest error over the bound (above 1 breaks it). The teachers' bound is looser.

| Operation | Cases | Judged exactly | CJC | NumPy | Julia |
|---|---|---|---|---|---|
| `data frames` | 500 |  |  |  |  |

## CJC differs: `data frames`, 37 cases

slice_tail+distinct+slice_tail+arrange+summarise: 1 rows, R 0

```
fn main() -> Any {
    let a = Csv.parse("k,g,x,y\nant,3,-2.0,4\n").view();
    let b = Csv.parse("k,w,z\nant,0.0,4\nant,-2.0,3\nCat,2.2283997231346353,5\n").view();
    let r = a.slice_tail(0).distinct(["k"]).slice_tail(2).arrange([desc("k"), asc("g")]).group_by(["y"]).summarise("n", tidy_count(), "s0", tidy_sum("x"), "s1", tidy_mean("g"));
    [r.column("y"), r.column("n"), r.column("s0"), r.column("s1")]
}
```

