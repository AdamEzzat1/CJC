500 cases. Error columns: largest error over the bound (above 1 breaks it). The teachers' bound is looser.

| Operation | Cases | Judged exactly | CJC | NumPy | Julia |
|---|---|---|---|---|---|
| `data frames` | 500 |  |  |  |  |

## CJC differs: `data frames`, 17 cases

inner_join+distinct+arrange+mutate+summarise: column z, row 0: CJC 3, R 0.0

```
fn main() -> Any {
    let a = Csv.parse("k,g,x,y\nant,4,-1.6910093841774865,5\n").view();
    let b = Csv.parse("k,w,z\nCat,0.0,2\nCat,0.0,1\nél,-1.25,-1\nant,-7.324627944054654,0\nant,1.2990658086090168,3\n").view();
    let r = a.inner_join(b, "k", "k").distinct(["w"]).arrange([desc("g"), desc("y")]).mutate("m", dexpr_binop("*", col("g"), col("x"))).group_by(["z"]).summarise("n", tidy_count(), "s0", tidy_min("g"), "s1", tidy_max("y"));
    [r.column("z"), r.column("n"), r.column("s0"), r.column("s1")]
}
```

