5000 cases. Error columns: largest error over the bound (above 1 breaks it). The teachers' bound is looser.

| Operation | Cases | Judged exactly | CJC | NumPy | Julia |
|---|---|---|---|---|---|
| `data frames` | 5000 |  |  |  |  |

In 51 cases `summarise` wrote a Float key as text (a CJC rule).

## CJC differs: `data frames`, 1 cases

filter+mutate+distinct: 8 rows, R 7

```
fn main() -> Any {
    let a = Csv.parse("k,g,x,y\nCat,5,-1.0,0\nCat,1,0.75,-3\na b,2,0.5,-1\nél,-3,-1.2679586357311345,4\ndog,2,0.25,4\na b,-2,3.2061193470800897,-2\nél,1,4.94982660878277,5\nél,3,1.75,0\nél,0,0.0,1\n").view();
    let b = Csv.parse("k,w,z\na b,0.0,4\nCat,-3.0245500098017453,0\nant,0.75,0\nbee,9.525461583379833,5\nCat,-5.17950591221457,0\nbee,1.75,2\n").view();
    let r = a.filter(dexpr_binop("!=", col("g"), -0.5)).mutate("m", dexpr_binop("*", col("y"), col("x"))).distinct(["m"]);
    [r.column("k"), r.column("g"), r.column("x"), r.column("y"), r.column("m")]
}
```
