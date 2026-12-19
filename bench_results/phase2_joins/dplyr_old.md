829 cases. Error columns: largest error over the bound (above 1 breaks it). The teachers' bound is looser.

| Operation | Cases | Judged exactly | CJC | NumPy | Julia |
|---|---|---|---|---|---|
| `data frames` | 829 |  |  |  |  |

## CJC differs: `data frames`, 143 cases

arrange+left_join+summarise: column z, row 0: CJC 0, R nan

```
fn main() -> Any {
    let a = Csv.parse("k,g,x,y\na b,-1,-0.25,-2\n").view();
    let b = Csv.parse("k,w,z\ndog,8.450270555701875,-1\n").view();
    let r = a.arrange([asc("g"), desc("x")]).left_join(b, "k", "k").group_by(["z"]).summarise("n", tidy_count(), "s0", tidy_last("z"), "s1", tidy_max("y"));
    [r.column("z"), r.column("n"), r.column("s0"), r.column("s1")]
}
```
