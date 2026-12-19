//! Tier D for data frames: random verb chains, for R's dplyr.
//!
//! A chain is kept as CJC source and as JSON steps that `oracles/r/batch.R`
//! interprets. Frames come from CSV text, the only way a program can build one
//! from literals.

use crate::rng::Rng;
use crate::teach::{json_str, json_value};
use crate::run::{Canon, Outcome};

#[derive(Clone, Copy, PartialEq)]
enum Kind {
    Str,
    Int,
    Float,
}

#[derive(Clone)]
struct Col {
    name: &'static str,
    kind: Kind,
    cells: Vec<String>,
}

pub struct Chain {
    pub source: String,
    /// The verbs, for the report.
    pub kernel: String,
    columns: Vec<String>,
    steps: Vec<String>,
    frames: String,
}

fn column(rng: &mut Rng, name: &'static str, kind: Kind, rows: usize) -> Col {
    let cells = (0..rows)
        .map(|r| match kind {
            Kind::Str => rng.pick(&["ant", "bee", "Cat", "dog", "\u{e9}l", "a b"]).to_string(),
            // The CSV reader takes the type from the first row, where 0 and 1
            // mean Bool.
            Kind::Int if r == 0 => (2 + rng.below(4)).to_string(),
            Kind::Int => (rng.below(9) as i64 - 3).to_string(),
            Kind::Float if rng.chance(60) => format!("{:?}", (rng.below(17) as f64 - 8.0) / 4.0),
            Kind::Float => format!("{:?}", ((rng.next() >> 11) as f64 / (1u64 << 53) as f64 - 0.5) * 20.0),
        })
        .collect();
    Col { name, kind, cells }
}

fn csv(cols: &[Col]) -> String {
    let line = |f: &dyn Fn(&Col) -> String| cols.iter().map(f).collect::<Vec<_>>().join(",");
    let mut out = line(&|c| c.name.into()) + "\\n";
    for r in 0..cols[0].cells.len() {
        out += &(line(&|c| c.cells[r].clone()) + "\\n");
    }
    out
}

fn frame_json(cols: &[Col]) -> String {
    let items: Vec<String> = cols
        .iter()
        .map(|c| {
            let (dtype, key) = match c.kind {
                Kind::Str => ("str", "values"),
                Kind::Int => ("i64", "values"),
                Kind::Float => ("f64", "bits"),
            };
            let cells: Vec<String> = c
                .cells
                .iter()
                .map(|v| match c.kind {
                    Kind::Str => json_str(v),
                    Kind::Int => format!("\"{v}\""),
                    Kind::Float => format!("\"{:016x}\"", v.parse::<f64>().expect("printed above").to_bits()),
                })
                .collect();
            format!("{{\"name\":\"{}\",\"dtype\":\"{dtype}\",\"{key}\":[{}]}}", c.name, cells.join(","))
        })
        .collect();
    format!("[{}]", items.join(","))
}

/// The chain for `seed`.
pub fn generate(seed: u64) -> Chain {
    let rng = &mut Rng::new(seed);
    let n = 1 + rng.below(9);
    let a = [("k", Kind::Str), ("g", Kind::Int), ("x", Kind::Float), ("y", Kind::Int)]
        .map(|(name, kind)| column(rng, name, kind, n));
    let n = 1 + rng.below(6);
    let b = [("k", Kind::Str), ("w", Kind::Float), ("z", Kind::Int)]
        .map(|(name, kind)| column(rng, name, kind, n));

    let mut cols: Vec<(String, Kind)> = a.iter().map(|c| (c.name.into(), c.kind)).collect();
    let mut code = String::from("a");
    let (mut steps, mut verbs) = (Vec::new(), Vec::new());
    let mut joined = false;
    let pick = |rng: &mut Rng, cols: &[(String, Kind)], keep: fn(Kind) -> bool| {
        let fit: Vec<&String> = cols.iter().filter(|c| keep(c.1)).map(|c| &c.0).collect();
        (*rng.pick(&fit)).clone()
    };
    let number = |k| k != Kind::Str;
    for _ in 0..1 + rng.below(4) {
        let verb = match rng.below(8) {
            0 | 1 => {
                let c = pick(rng, &cols, number);
                let op = *rng.pick(&["<", "<=", ">", ">=", "==", "!="]);
                let v = format!("{:?}", (rng.below(13) as f64 - 6.0) / 2.0);
                code += &format!(".filter(dexpr_binop(\"{op}\", col(\"{c}\"), {v}))");
                steps.push(format!("{{\"verb\":\"filter\",\"col\":\"{c}\",\"op\":\"{op}\",\"value\":{v}}}"));
                "filter"
            }
            2 => {
                let keys: Vec<(String, bool)> =
                    (0..1 + rng.below(2)).map(|_| (pick(rng, &cols, |_| true), rng.chance(50))).collect();
                let dir = |d: bool| if d { "desc" } else { "asc" };
                let cjc: Vec<String> = keys.iter().map(|(c, d)| format!("{}(\"{c}\")", dir(*d))).collect();
                let json: Vec<String> =
                    keys.iter().map(|(c, d)| format!("{{\"col\":\"{c}\",\"desc\":{d}}}")).collect();
                code += &format!(".arrange([{}])", cjc.join(", "));
                steps.push(format!("{{\"verb\":\"arrange\",\"keys\":[{}]}}", json.join(",")));
                "arrange"
            }
            3 => {
                let c = pick(rng, &cols, |_| true);
                code += &format!(".distinct([\"{c}\"])");
                steps.push(format!("{{\"verb\":\"distinct\",\"col\":\"{c}\"}}"));
                "distinct"
            }
            4 => {
                let (verb, n) = (*rng.pick(&["slice_head", "slice_tail"]), rng.below(6));
                code += &format!(".{verb}({n})");
                steps.push(format!("{{\"verb\":\"{verb}\",\"n\":{n}}}"));
                verb
            }
            5 if !cols.iter().any(|c| c.0 == "m") => {
                let (l, r) = (pick(rng, &cols, number), pick(rng, &cols, |k| k == Kind::Float));
                let op = *rng.pick(&["+", "-", "*"]);
                code += &format!(".mutate(\"m\", dexpr_binop(\"{op}\", col(\"{l}\"), col(\"{r}\")))");
                steps.push(format!("{{\"verb\":\"mutate\",\"left\":\"{l}\",\"op\":\"{op}\",\"right\":\"{r}\"}}"));
                cols.push(("m".into(), Kind::Float));
                "mutate"
            }
            6 | 7 if !joined => {
                let verb = *rng.pick(&["inner_join", "left_join", "semi_join", "anti_join"]);
                code += &format!(".{verb}(b, \"k\", \"k\")");
                steps.push(format!("{{\"verb\":\"{verb}\"}}"));
                if verb == "inner_join" || verb == "left_join" {
                    cols.extend(b[1..].iter().map(|c| (c.name.into(), c.kind)));
                    joined = true;
                }
                verb
            }
            _ => continue,
        };
        verbs.push(verb);
    }
    if verbs.is_empty() || rng.chance(50) {
        let key = pick(rng, &cols, |k| k != Kind::Float);
        let mut cjc = vec!["\"n\", tidy_count()".to_string()];
        let mut json = Vec::new();
        for i in 0..1 + rng.below(3) {
            let c = pick(rng, &cols, number);
            let agg = *rng.pick(&["sum", "mean", "min", "max", "first", "last"]);
            cjc.push(format!("\"s{i}\", tidy_{agg}(\"{c}\")"));
            json.push(format!("{{\"agg\":\"{agg}\",\"col\":\"{c}\"}}"));
        }
        code += &format!(".group_by([\"{key}\"]).summarise({})", cjc.join(", "));
        steps.push(format!("{{\"verb\":\"summarise\",\"by\":\"{key}\",\"aggs\":[{}]}}", json.join(",")));
        cols = vec![(key, Kind::Str), ("n".into(), Kind::Int)];
        cols.extend((0..json.len()).map(|i| (format!("s{i}"), Kind::Float)));
        verbs.push("summarise");
    }
    let columns: Vec<String> = cols.into_iter().map(|c| c.0).collect();
    let reads: Vec<String> = columns.iter().map(|c| format!("r.column(\"{c}\")")).collect();
    let source = format!(
        "fn main() -> Any {{\n    let a = Csv.parse(\"{}\").view();\n    let b = Csv.parse(\"{}\").view();\n    \
         let r = {code};\n    [{}]\n}}\n",
        csv(&a),
        csv(&b),
        reads.join(", ")
    );
    let frames = format!("{{\"a\":{},\"b\":{}}}", frame_json(&a), frame_json(&b));
    Chain { source, kernel: verbs.join(" | "), columns, steps, frames }
}

impl Chain {
    /// The case line without its `id`, from the outcome CJC gave.
    pub fn case(&self, got: &Outcome) -> Result<String, String> {
        let Outcome::Value(Canon::Array(cols)) = got else { return Err(format!("{got:?}")) };
        let mut out = Vec::new();
        for (name, c) in self.columns.iter().zip(cols) {
            let Canon::Array(cells) = c else { return Err(format!("column {name}: {c:?}")) };
            let cells: Option<Vec<String>> = cells.iter().map(json_value).collect();
            let cells = cells.ok_or(format!("column {name}: {c:?}"))?;
            out.push(format!("{{\"name\":\"{name}\",\"cells\":[{}]}}", cells.join(",")));
        }
        Ok(format!(
            "\"kernel\":{},\"expr\":{},\"op\":\"tidy\",\"params\":{{\"steps\":[{}]}},\"inputs\":{},\"cjc\":[{}]",
            json_str(&self.kernel),
            json_str(&self.source),
            self.steps.join(","),
            self.frames,
            out.join(",")
        ))
    }
}
