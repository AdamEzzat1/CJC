//! Code hashes and the runtime hash (Run 2, step A2; journal 0102).
//!
//! The main question: does an edit change the hashes of exactly the functions that can reach it?

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use cjc_cli::pkg::exports::{find, open};
use cjc_cli::pkg::hashes::{code_hashes, runtime_crates, runtime_hash};
use cjc_cli::pkg::manifest::{with_hashes, Manifest};

type Files = BTreeMap<String, String>;
type Hashes = BTreeMap<String, String>;

fn write(root: &Path, files: &Files) {
    for (name, text) in files {
        let path = root.join(name);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(path, text).unwrap();
    }
}

fn try_hashes(files: &Files) -> Result<Hashes, String> {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path().join("demo");
    write(&root, files);
    code_hashes(&root, &find(&root)?)
}

fn hashes(files: &Files) -> Hashes {
    try_hashes(files).unwrap_or_else(|e| panic!("{e}\n{files:?}"))
}

fn files(list: &[(&str, &str)]) -> Files {
    list.iter().map(|(n, t)| (n.to_string(), t.to_string())).collect()
}

/// The functions with another hash.
fn changed(before: &Hashes, after: &Hashes) -> Vec<String> {
    assert!(before.keys().eq(after.keys()));
    before.iter().filter(|(n, h)| after[*n] != **h).map(|(n, _)| n.clone()).collect()
}

/// What changes if `old` becomes `new` in one file?
fn edit(library: &[(&str, &str)], file: &str, old: &str, new: &str) -> Vec<String> {
    let before = files(library);
    let mut after = before.clone();
    let text = after.get_mut(file).unwrap();
    assert_eq!(text.matches(old).count(), 1, "{old}");
    *text = text.replace(old, new);
    changed(&hashes(&before), &hashes(&after))
}

struct Rng(u64);

impl Rng {
    fn below(&mut self, n: usize) -> usize {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((self.0 >> 33) % n as u64) as usize
    }
}

/// Function i lies in module i % 3 and has a body with the number `values[i]`; it uses the
/// functions `calls[i]` and the constants `reads[i]`.
#[derive(Clone)]
struct Library {
    values: Vec<usize>,
    calls: Vec<Vec<usize>>,
    reads: Vec<Vec<usize>>,
    constants: Vec<usize>,
    style: usize,
}

impl Library {
    fn random(rng: &mut Rng) -> Library {
        let n = 6 + rng.below(7);
        // Modules cannot import each other in a circle: calls go to the same or a later module.
        let targets = |i: usize| (0..n).filter(|j| j % 3 >= i % 3).collect::<Vec<_>>();
        let pick = |rng: &mut Rng, from: Vec<usize>| {
            (0..rng.below(3)).map(|_| from[rng.below(from.len())]).collect::<Vec<_>>()
        };
        Library {
            values: (0..n).collect(),
            calls: (0..n).map(|i| pick(rng, targets(i))).collect(),
            reads: (0..n).map(|i| pick(rng, (0..3).filter(|c| *c == i % 3).collect())).collect(),
            constants: vec![1, 2, 3],
            style: rng.below(4),
        }
    }

    /// The name of function `to`, seen from module `from`.
    fn name(&self, from: usize, to: usize) -> String {
        match (from == to % 3, self.style) {
            (false, 1) => format!("m{}.f{to}", to % 3),
            (false, 2) => format!("other{}.f{to}", to % 3),
            (false, 3) => format!("g{to}"),
            _ => format!("f{to}"),
        }
    }

    fn files(&self) -> Files {
        let mut files = Files::from([("mod.cjcl".to_string(), String::new())]);
        for m in 0..3 {
            let mut text = String::new();
            for other in m + 1..3 {
                text += &match self.style {
                    2 => format!("import demo.m{other} as other{other}\n"),
                    3 => (0..self.values.len())
                        .filter(|f| f % 3 == other)
                        .map(|f| format!("import demo.m{other}.f{f} as g{f}\n"))
                        .collect(),
                    _ => format!("import demo.m{other}\n"),
                };
            }
            text += &format!("const LIMIT{m}: i64 = {};\n", self.constants[m]);
            for f in (0..self.values.len()).filter(|f| f % 3 == m) {
                // A call, a function as a value, and a name inside an f-string.
                let uses: String = (self.calls[f].iter().enumerate())
                    .map(|(k, to)| match (k + f) % 3 {
                        0 => format!("    s = s + {}(x);\n", self.name(m, *to)),
                        1 => format!("    let h = {};\n", self.name(m, *to)),
                        _ => format!("    let t = f\"{{{}(x)}}\";\n", self.name(m, *to)),
                    })
                    .chain(self.reads[f].iter().map(|c| format!("    s = s + LIMIT{c};\n")))
                    .collect();
                text += &format!("pub fn f{f}(x: i64) -> i64 {{\n    let s = {};\n{uses}    s\n}}\n", self.values[f]);
            }
            files.insert(format!("m{m}.cjcl"), text);
        }
        files
    }

    /// Everything that can reach a function in `start`, found by repeating until nothing is added.
    fn reach(&self, mut set: BTreeSet<usize>) -> Vec<String> {
        loop {
            let more: Vec<usize> =
                (0..self.values.len()).filter(|f| !set.contains(f) && self.calls[*f].iter().any(|c| set.contains(c))).collect();
            if more.is_empty() {
                let mut names: Vec<String> = set.iter().map(|f| format!("m{}.f{f}", f % 3)).collect();
                names.sort();
                return names;
            }
            set.extend(more);
        }
    }
}

#[test]
fn a_random_edit_changes_exactly_the_functions_that_reach_it() {
    let mut rng = Rng(7);
    let mut sizes = BTreeSet::new();
    for _ in 0..60 {
        let library = Library::random(&mut rng);
        let before = hashes(&library.files());
        for _ in 0..3 {
            let mut edited = library.clone();
            let f = rng.below(library.values.len());
            let want = match rng.below(3) {
                0 => {
                    let c = f % 3;
                    edited.constants[c] = 99;
                    library.reach((0..library.values.len()).filter(|f| library.reads[*f].contains(&c)).collect())
                }
                1 => {
                    edited.calls[f].push(f);
                    library.reach(BTreeSet::from([f]))
                }
                _ => {
                    edited.values[f] = 99;
                    library.reach(BTreeSet::from([f]))
                }
            };
            assert_eq!(changed(&before, &hashes(&edited.files())), want, "{:#?}", library.files());
            sizes.insert(want.len());
        }
    }
    assert!(sizes.len() > 4, "the libraries are too simple: {sizes:?}");
}

const LIB: &[(&str, &str)] = &[
    ("mod.cjcl", "pub import demo.a\n"),
    (
        "a.cjcl",
        "import demo.b.one as first\nimport demo.b.two as second\n\
         pub fn calls(x: i64) -> i64 { first(x) + 10 * second(x) }\n\
         pub fn alone(x: i64) -> i64 { let one = x; one }\n\
         // a comment\n\
         pub fn text(x: i64) -> String { \"one two\" }\n",
    ),
    ("b.cjcl", "pub fn one(x: i64) -> i64 { x }\npub fn two(x: i64) -> i64 { x + 1 }\n"),
];

#[test]
fn comments_spaces_and_order_change_nothing() {
    let none: [String; 0] = [];
    assert_eq!(edit(LIB, "a.cjcl", "// a comment", "// another\n\n\n  // two"), none);
    assert_eq!(edit(LIB, "a.cjcl", "{ let one = x; one }", "{\r\n  let one =   x;\r\n  one\r\n}"), none);
    let (one, two) = ("pub fn one(x: i64) -> i64 { x }\n", "pub fn two(x: i64) -> i64 { x + 1 }\n");
    assert_eq!(edit(LIB, "b.cjcl", &format!("{one}{two}"), &format!("{two}{one}")), none);
}

#[test]
fn local_names_and_texts_are_not_calls() {
    assert_eq!(edit(LIB, "b.cjcl", "{ x }", "{ x * 1 }"), ["a.calls", "b.one"]);
}

/// The text of `calls` is the same, and it reaches the same functions.
#[test]
fn swapped_imports_change_the_hash() {
    let (old, new) = ("import demo.b.one as first\nimport demo.b.two as second", "import demo.b.two as first\nimport demo.b.one as second");
    assert_eq!(edit(LIB, "a.cjcl", old, new), ["a.calls"]);
}

#[test]
fn two_functions_with_the_same_text_have_different_hashes() {
    let h = hashes(&files(&[("a.cjcl", "pub fn f() -> i64 { 1 }"), ("b.cjcl", "pub fn f() -> i64 { 1 }")]));
    assert_ne!(h["a.f"], h["b.f"]);
    let circle = "pub fn f(x: i64) -> i64 { g(x) }\npub fn g(x: i64) -> i64 { f(x) }";
    let h = hashes(&files(&[("a.cjcl", circle)]));
    assert_ne!(h["a.f"], h["a.g"]);
}

const TYPES: &[(&str, &str)] = &[
    ("mod.cjcl", ""),
    (
        "t.cjcl",
        "struct P { x: i64 }\nenum E { Full(i64), Empty }\nimpl P { fn twice(self: P) -> i64 { self.x * inner() } }\n\
         let scale = 3;\nnogc fn inner() -> i64 { 2 }\n",
    ),
    (
        "u.cjcl",
        "import demo.t\npub fn make() -> P { P { x: 1 } }\npub fn method(p: Any) -> i64 { p.twice() }\n\
         pub fn variant() -> Any { Empty }\npub fn global() -> i64 { scale }\npub fn hidden() -> String { f\"{scale}\" }\n\
         pub fn none() -> i64 { 1 }\n\
         pub fn within(p: Any) -> String { f\"{p.twice()}\" }\n",
    ),
];

#[test]
fn types_methods_and_global_values_are_followed() {
    let t = |old, new| edit(TYPES, "t.cjcl", old, new);
    assert_eq!(t("P { x: i64 }", "P { x: i64, y: i64 }"), ["u.make", "u.method", "u.within"]);
    assert_eq!(t("self.x * inner()", "self.x + inner()"), ["u.method", "u.within"]);
    assert_eq!(t("{ 2 }", "{ 3 }"), ["u.method", "u.within"]);
    assert_eq!(t("nogc ", ""), ["u.method", "u.within"]);
    assert_eq!(t("Empty }", "Empty, More }"), ["u.variant"]);
    assert_eq!(t("scale = 3", "scale = 4"), ["u.global", "u.hidden"]);
}

#[test]
fn decorators_and_default_values_are_followed() {
    let library = [(
        "a.cjcl",
        "fn wrap(f: Any) -> Any { f }\nfn seven() -> i64 { 7 }\npub @wrap\nfn decorated() -> i64 { 1 }\n\
         pub fn default(x: i64 = seven()) -> i64 { x }\npub fn plain() -> i64 { 1 }\n",
    )];
    assert_eq!(edit(&library, "a.cjcl", "{ f }", "{ 1 }"), ["a.decorated"]);
    assert_eq!(edit(&library, "a.cjcl", "@wrap\n", ""), ["a.decorated"]);
    assert_eq!(edit(&library, "a.cjcl", "{ 7 }", "{ 8 }"), ["a.default"]);
}

/// Code that runs at the import can do anything, so it counts for every function.
#[test]
fn code_at_the_top_counts_for_all() {
    let all = ["u.global", "u.hidden", "u.make", "u.method", "u.none", "u.variant", "u.within"];
    for (code, old, new) in [
        ("print(1);", "print(1)", "print(2)"),
        ("if scale > 2 { print(1); } else { print(2); }", "print(2)", "print(3)"),
        ("while false { print(1); }", "false", "true"),
        ("for i in 0..2 { print(i); }", "0..2", "0..3"),
        ("let start = inner();", "start = inner()", "start = 1 + inner()"),
        ("let start = inner();", "{ 2 }", "{ 3 }"),
    ] {
        let mut library = TYPES.to_vec();
        let text = format!("{}{code}\n", library[1].1);
        library[1].1 = &text;
        assert_eq!(edit(&library, "t.cjcl", old, new), all, "{code}: {old} -> {new}");
    }
}

#[test]
fn libraries_that_do_not_load_are_errors() {
    let e = try_hashes(&files(&[("a.cjcl", "import demo.missing\npub fn f() -> i64 { 1 }")])).unwrap_err();
    assert!(e.contains("the files of `demo` do not load"), "{e}");
    let e = try_hashes(&files(&[("Big.cjcl", "pub fn f() -> i64 { 1 }")])).unwrap_err();
    assert!(e.contains("do not load") || e.contains("cannot be imported"), "{e}");
}

fn bastion() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("lib/bastion")
}

/// Real code, against a search for words in the text.
#[test]
fn edits_of_bastion() {
    let mut library = Files::new();
    for path in find(&bastion()).unwrap().modules.values() {
        let text = std::fs::read_to_string(path).unwrap().replace("\r\n", "\n");
        library.insert(path.file_name().unwrap().to_str().unwrap().to_string(), text);
    }
    // Function → file and body; every function starts at the beginning of a line.
    let mut bodies: BTreeMap<String, (String, String)> = BTreeMap::new();
    for (file, text) in &library {
        let code: String = text.lines().map(|l| l.split("//").next().unwrap().to_string() + "\n").collect();
        for part in format!("\n{code}").replace("\npub fn ", "\nfn ").split("\nfn ").skip(1) {
            let name = part.split('(').next().unwrap();
            bodies.insert(name.to_string(), (file.clone(), part.to_string()));
        }
    }
    let uses = |body: &str, name: &str| body.split(|c: char| !c.is_alphanumeric() && c != '_').skip(1).any(|w| w == name);
    library.insert("mod.cjcl".into(), String::new()); // it imports `bastion.x`, and this copy is `demo`
    let before = hashes(&library);
    let mut largest = 0;
    for (name, (file, _)) in &bodies {
        let mut set = BTreeSet::from([name.clone()]);
        while let Some(more) = bodies.iter().find(|(f, (_, b))| !set.contains(*f) && set.iter().any(|s| uses(b, s))) {
            set.insert(more.0.clone());
        }
        let mut edited = library.clone();
        let text = edited.get_mut(file).unwrap();
        let at = text.find(&format!("fn {name}(")).unwrap();
        let brace = at + text[at..].find(" {\n").unwrap() + 2;
        text.insert_str(brace, "\n    let added = 1;");
        let got: BTreeSet<String> =
            changed(&before, &hashes(&edited)).iter().map(|n| n.split('.').last().unwrap().to_string()).collect();
        let want: BTreeSet<String> =
            set.into_iter().filter(|f| before.keys().any(|k| k.ends_with(&format!(".{f}")))).collect();
        assert_eq!(got, want, "{name}");
        largest = largest.max(got.len());
    }
    assert_eq!((bodies.len(), largest), (56, 5), "`rolling_var` and the four functions that use it");
}

#[test]
fn bastions_hashes_are_up_to_date() {
    let package = open(&bastion()).unwrap();
    assert_eq!(package.changed(), Vec::<&str>::new(), "run: cjcl pkg hash --write lib/bastion");
    assert_eq!(package.without_hash(), 0);
}

const MANIFEST: &str = "# top\n[package]\nname = \"demo\"\nversion = \"0.1.0\"\n\n[[export]] # one\nname = \"a.f\"\ntrust = \"Tested\"\n\
     determinism = \"attested\" # yes\nscope = \"code_hash = 1\"\nassumptions = []\n\n[[export]]\nname = \"a.g\"\ntrust = \"Tested\"\n\
     determinism = \"attested\"\nscope = \"G.\"\nassumptions = []\n";

#[test]
fn hashes_are_written_into_the_manifest() {
    let hash = |c: &str| format!("sha256:{}", c.repeat(64));
    let map = |f: &str, g: &str| BTreeMap::from([("a.f".to_string(), hash(f)), ("a.g".to_string(), hash(g))]);
    let first = with_hashes(MANIFEST, &map("1", "2")).unwrap();
    let written: Vec<_> = Manifest::parse(&first).unwrap().exports.into_iter().map(|e| e.code_hash.unwrap()).collect();
    assert_eq!(written, [hash("1"), hash("2")]);
    let without: String = first.split_inclusive('\n').filter(|l| !l.starts_with("code_hash")).collect();
    assert_eq!(without, MANIFEST, "only lines with hashes are new");
    let second = with_hashes(&first, &map("3", "2")).unwrap();
    assert_eq!(second, first.replace(&hash("1"), &hash("3")));
    assert_eq!(with_hashes(&second, &map("3", "2")).unwrap(), second);
    let windows = with_hashes(&MANIFEST.replace('\n', "\r\n"), &map("1", "2")).unwrap();
    assert_eq!(windows, first.replace('\n', "\r\n"));
}

/// The value from `build.rs`, computed again with the other SHA-256.
#[test]
fn the_runtime_hash_covers_the_sources() {
    let crates = Path::new(env!("CARGO_MANIFEST_DIR")).join("crates");
    let names = runtime_crates();
    let mut listing = BTreeMap::new();
    for name in &names {
        let mut open = vec![crates.join(name).join("src")];
        open.extend(["Cargo.toml", "build.rs"].map(|f| crates.join(name).join(f)).into_iter().filter(|p| p.exists()));
        while let Some(path) = open.pop() {
            if path.is_dir() {
                open.extend(std::fs::read_dir(path).unwrap().map(|e| e.unwrap().path()));
            } else {
                let short = path.strip_prefix(&crates).unwrap().to_str().unwrap().replace('\\', "/");
                let text = String::from_utf8(std::fs::read(&path).unwrap()).unwrap().replace("\r\n", "\n");
                listing.insert(short, text);
            }
        }
    }
    let text: String = listing.iter().map(|(n, t)| format!("{n}\n{}\n{t}", t.len())).collect();
    let want = format!("sha256:{}", cjc_snap::hash::hex_string(&cjc_snap::hash::sha256(text.as_bytes())));
    assert_eq!(runtime_hash(), Some(want.as_str()));

    // Every dependency of a listed crate is listed, and the crates that only make tools are not.
    for name in &names {
        let toml = std::fs::read_to_string(crates.join(name).join("Cargo.toml")).unwrap();
        // `build.rs` reads only the table `[dependencies]`.
        for form in ["[dependencies.cjc", "[dependencies.horus", "[target", "[build-dependencies"] {
            assert!(!toml.contains(form), "{name}: {form}");
        }
        let normal = toml.split("[dependencies]").nth(1).unwrap_or("").split("\n[").next().unwrap().to_string();
        for line in normal.lines().filter(|l| l.starts_with("cjc-") || l.starts_with("horus")) {
            let dependency = line.split(['.', ' ', '=']).next().unwrap();
            assert!(names.contains(&dependency), "{name} needs {dependency}");
        }
    }
    for name in ["cjc-lexer", "cjc-parser", "cjc-eval", "cjc-mir-exec", "cjc-runtime", "cjc-repro", "cjc-egraph"] {
        assert!(names.contains(&name), "{name}");
    }
    assert!(!names.contains(&"cjc-cli") && !names.contains(&"cjc-analyzer"));
}

#[test]
fn the_command() {
    let run = |args: &[&str]| {
        let out = std::process::Command::new(env!("CARGO_BIN_EXE_cjcl")).arg("pkg").args(args).output().unwrap();
        (out.status.code().unwrap(), String::from_utf8(out.stdout).unwrap(), String::from_utf8(out.stderr).unwrap())
    };
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path().join("demo");
    let folder = root.to_str().unwrap();
    let mut library = files(&[("a.cjcl", "pub fn f() -> i64 { g() }\npub fn g() -> i64 { 1 }"), ("cjc.toml", MANIFEST)]);
    write(&root, &library);

    let (code, out, _) = run(&["hash", folder]);
    assert_eq!((code, out.lines().count()), (0, 3), "{out}");
    assert!(out.starts_with(&format!("{}  (runtime, ", runtime_hash().unwrap())), "{out}");
    assert!(run(&["check", folder]).1.contains("without a code hash   2"));
    assert_eq!(run(&["hash", "--write", folder]).1, "2 functions: 0 changed, 2 had no hash\n");
    let (code, out, _) = run(&["check", folder]);
    assert!(code == 0 && !out.contains("without a code hash"), "{out}");

    library.remove("cjc.toml");
    library.insert("a.cjcl".into(), "pub fn f() -> i64 { g() + 1 }\npub fn g() -> i64 { 1 }".into());
    write(&root, &library);
    let (code, out, _) = run(&["check", folder]);
    assert!(code == 1 && out.contains("problem: the code of `a.f` is not") && !out.contains("`a.g`"), "{out}");
    assert_eq!(run(&["hash", "--write", folder]).1, "changed: a.f\n2 functions: 1 changed, 0 had no hash\n");
    assert_eq!(run(&["check", folder]).0, 0);

    // A new function has no entry in the manifest yet.
    library.insert("b.cjcl".into(), "pub fn h() -> i64 { 1 }".into());
    write(&root, &library);
    let (code, _, err) = run(&["hash", "--write", folder]);
    assert!(code == 1 && err.contains("`b.h` is `pub`") && err.contains("nothing was written"), "{err}");
    for wrong in [&["hash", "--read"][..], &["hash", folder, "--write"], &["check", "--write", folder]] {
        assert_eq!(run(wrong).0, 2, "{wrong:?}");
    }
}
