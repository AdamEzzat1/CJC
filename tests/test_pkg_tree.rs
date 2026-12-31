//! Dependencies, policy and `cjcl pkg audit` (Run 2, step A5; journal 0105).

use std::path::PathBuf;
use std::process::Command;

use cjc_cli::pkg::audit::Audit;
use cjc_cli::pkg::hashes;
use cjc_cli::pkg::manifest::{Manifest, Trust};
use cjc_cli::pkg::tree;

const PACKAGE: &str = "[package]\nname = \"demo\"\nversion = \"0.1.0\"\n";

/// `top` uses `mid` and `base`, and `mid` uses `base`. Every package has one file, `m.cjcl`.
struct World {
    dir: tempfile::TempDir,
}

const BASE: &str = "pub fn b(x: f64) -> f64 { h(x) }\nfn h(x: f64) -> f64 { x + 1.0 }\npub fn unused(x: f64) -> f64 { x }";
const MID: &str = "import base.m as base\npub fn c(x: f64) -> f64 { base.b(x) * 2.0 }";
const TOP: &str = "import mid.m as mid\nimport base.m as base\npub fn t(x: f64) -> f64 { mid.c(x) }";

impl World {
    /// All certificates are written.
    fn new() -> World {
        let world = World { dir: tempfile::tempdir().unwrap() };
        for (name, code, functions, dependencies) in [
            ("base", BASE, &[("b", 2), ("unused", 1)][..], &[][..]),
            ("mid", MID, &[("c", 4)], &["base"]),
            ("top", TOP, &[("t", 4)], &["mid", "base"]),
        ] {
            let mut manifest = format!("[package]\nname = \"{name}\"\nversion = \"0.1.0\"\n");
            for d in dependencies {
                manifest += &format!("\n[[dependency]]\nname = \"{d}\"\npath = \"../{d}\"\n");
            }
            let mut attest = format!("import {name}.m\n");
            let mut references = String::new();
            for (f, of_one) in functions {
                manifest += &format!(
                    "\n[[export]]\nname = \"m.{f}\"\ntrust = \"Tested\"\ndeterminism = \"attested\"\n\
                     certificates = [\"certs/parity.toml\", \"certs/replay.toml\", \"certs/tests.toml\"]\nscope = \"One.\"\nassumptions = []\n"
                );
                attest += &format!("print({f}(1.0));\n");
                references += &format!("m ; {f}(1.0) ; {of_one} ; 0\n");
            }
            std::fs::create_dir_all(world.path(name, "certs")).unwrap();
            world.write(name, "cjc.toml", &manifest);
            world.write(name, "m.cjcl", code);
            world.write(name, "certs/attest.cjcl", &attest);
            world.write(name, "certs/references.txt", &references);
            world.attest(name);
            // `tests` begins as a copy of `parity`; a run fills in its result.
            let parity = std::fs::read_to_string(world.path(name, "certs/parity.toml")).unwrap();
            let tests = parity
                .replace("kind = \"parity\"", "kind = \"tests\"")
                .replace("certs/attest.cjcl", "certs/references.txt");
            world.write(name, "certs/tests.toml", &tests);
            let (code, out) = world.pkg(&["verify", "--write"], name);
            assert_eq!(code, 0, "{out}");
        }
        world
    }

    fn path(&self, package: &str, file: &str) -> PathBuf {
        self.dir.path().join(package).join(file)
    }

    fn write(&self, package: &str, file: &str, text: &str) {
        std::fs::write(self.path(package, file), text).unwrap();
    }

    fn edit(&self, package: &str, file: &str, old: &str, new: &str) {
        let text = std::fs::read_to_string(self.path(package, file)).unwrap();
        assert!(text.contains(old), "{package}/{file}: {old}");
        self.write(package, file, &text.replacen(old, new, 1));
    }

    fn attest(&self, package: &str) {
        let (code, out) = self.pkg(&["attest", "--write"], package);
        assert_eq!(code, 0, "{out}");
    }

    fn pkg(&self, args: &[&str], package: &str) -> (i32, String) {
        let mut command = Command::new(env!("CARGO_BIN_EXE_cjcl"));
        command.arg("pkg").args(args).arg(self.dir.path().join(package));
        let out = command.env("CJC_CACHE_DIR", self.dir.path().join("cache")).output().unwrap();
        let text = |bytes: Vec<u8>| String::from_utf8(bytes).unwrap();
        (out.status.code().unwrap(), text(out.stdout) + &text(out.stderr))
    }

    fn problems(&self, package: &str) -> Vec<String> {
        let tree = tree::load(&self.dir.path().join(package)).unwrap();
        Audit::new(&tree).unwrap().problems
    }

    fn load_error(&self, package: &str) -> String {
        tree::load(&self.dir.path().join(package)).err().expect("an error")
    }
}

#[test]
fn a_tree_is_read_and_verified() {
    let world = World::new();
    let tree = tree::load(&world.dir.path().join("top")).unwrap();
    assert_eq!(tree.packages.keys().collect::<Vec<_>>(), ["base", "mid", "top"]);
    // `b` is used through `mid`; `h` is private, so it is part of `b`.
    assert_eq!(tree.used("base").into_iter().collect::<Vec<_>>(), ["m.b"]);
    assert_eq!(tree.used("mid").into_iter().collect::<Vec<_>>(), ["m.c"]);
    assert_eq!(world.problems("top"), Vec::<String>::new());

    let (code, out) = world.pkg(&["verify"], "top");
    assert_eq!(code, 0, "{out}");
    for part in [
        "\ndependency base 0.1.0, 1 of 2 functions used\nparity ",
        "\ndependency mid 0.1.0, 1 of 1 functions used\nparity ",
        "\npolicy: 0 violations\n",
    ] {
        assert!(out.contains(part), "{part} in {out}");
    }
    let (code, out) = world.pkg(&["check"], "top");
    assert!(code == 0 && out.contains("  depends on mid\n  depends on base\n"), "{out}");
    // Without dependencies the policy is not mentioned.
    assert!(!world.pkg(&["verify"], "base").1.contains("policy"));
}

/// The hash of a function covers what it reaches in other packages.
#[test]
fn a_change_below_reaches_everything_above() {
    let world = World::new();
    world.edit("base", "m.cjcl", "x + 1.0", "x + 2.0"); // private, in the lowest package
    let worth = |name: &str| format!("`{name}` claims Tested, but is worth Unverified");
    let policy = |name: &str| format!("`{name}` is worth Unverified, and the policy asks for Tested");
    assert_eq!(world.problems("top"), [worth("m.t"), policy("base.m.b"), policy("mid.m.c")]);
    let (code, out) = world.pkg(&["verify"], "top");
    assert!(code == 1 && out.contains("problem: `base.m.b` is worth Unverified") && out.contains("policy: 2 violations"), "{out}");

    // An unused function does not reach anything. `verify` shows it, and the policy holds.
    let world = World::new();
    world.edit("base", "m.cjcl", "{ x }", "{ x * 1.0 }");
    assert_eq!(world.problems("top"), Vec::<String>::new());
    let (code, out) = world.pkg(&["verify"], "top");
    assert!(code == 0 && out.contains("m.unused: Tested, but worth Unverified"), "{out}");
    // With another result, the certificate says nothing about the used function either.
    world.edit("base", "m.cjcl", "{ x * 1.0 }", "{ x * 3.0 }");
    let (code, out) = world.pkg(&["verify"], "top");
    assert!(code == 1 && out.contains("certs/parity.toml: OLD: `m.unused` is another function now, and"), "{out}");
}

/// `trust` in a dependency compares hashes; only a run shows that its certificate is invented.
#[test]
fn verify_runs_the_evidence_of_dependencies() {
    let world = World::new();
    let good = hashes::text_hash("2\n1\n");
    world.edit("base", "certs/parity.toml", &good, &hashes::text_hash("3\n1\n"));
    assert_eq!(world.problems("top"), Vec::<String>::new());
    let (code, out) = world.pkg(&["verify"], "top");
    assert!(code == 1 && out.contains("certs/parity.toml: FAILED: the result is sha256:"), "{out}");
    assert!(out.contains("problem: `base.m.b` is worth Unverified, and the policy asks for Tested"), "{out}");
}

#[test]
fn a_policy_can_be_stricter_and_have_exceptions() {
    let world = World::new();
    let policy = "\n[policy]\nmin_trust = \"Checked\"\n";
    let manifest = std::fs::read_to_string(world.path("top", "cjc.toml")).unwrap();
    let rule = |name: &str| format!("\n[[override]]\ndependency = \"{name}\"\nmin_trust = \"Tested\"\nreason = \"Small\\n# part\"\n");
    let with = |more: &str| {
        world.write("top", "cjc.toml", &format!("{manifest}{policy}{more}"));
        world.problems("top")
    };
    let broken = |name: &str| format!("`{name}` is worth Tested, and the policy asks for Checked");
    assert_eq!(with(""), [broken("base.m.b"), broken("mid.m.c")]);
    // All evidence holds, and the policy alone makes it fail.
    let (code, out) = world.pkg(&["verify"], "top");
    assert!(code == 1 && out.contains("policy: 2 violations") && !out.contains("OLD"), "{out}");
    // A dependency of a dependency can have its own rule.
    assert_eq!(with(&rule("base")), [broken("mid.m.c")]);
    assert_eq!(with(&format!("{}{}", rule("base"), rule("mid"))), Vec::<String>::new());
    assert_eq!(world.pkg(&["verify"], "top").0, 0);
    let text = world.pkg(&["audit"], "top").1;
    // The reason stays on its line.
    assert!(text.contains("- Except `base`, at least Tested: Small # part\n"), "{text}");
    for name in ["bse", "top"] {
        let found = with(&format!("{}{}{}", rule("base"), rule("mid"), rule(name)));
        assert_eq!(found, [format!("there is an override for `{name}`, which is no dependency")]);
    }
    // The policy of `mid` is about what `mid` uses, not about `mid` in `top`.
    world.write("top", "cjc.toml", &manifest);
    world.edit("mid", "cjc.toml", "\n[[export]]", &format!("{policy}\n[[export]]"));
    assert_eq!(world.problems("top"), Vec::<String>::new());
    assert_eq!(world.problems("mid"), [broken("base.m.b")]);
}

#[test]
fn imports_and_the_manifest_must_agree() {
    let world = World::new();
    world.edit("mid", "cjc.toml", "\n[[dependency]]\nname = \"base\"\npath = \"../base\"\n", "");
    let want = "a file imports `base`, which is no `[[dependency]]` in the manifest";
    assert_eq!(world.problems("mid"), [want]);
    assert_eq!(world.problems("top"), [format!("in `mid`: {want}")]);
    assert_eq!(world.pkg(&["verify"], "top"), (1, format!("error: in `mid`: {want}\n")));

    // A file next to the package has no manifest at all.
    let world = World::new();
    std::fs::write(world.dir.path().join("loose.cjcl"), "pub fn l() -> f64 { 1.0 }").unwrap();
    world.edit("base", "m.cjcl", "pub fn b", "import loose\npub fn b");
    assert_eq!(world.problems("base")[0], want.replace("`base`", "`loose`"));

    let world = World::new();
    world.write("mid", "m.cjcl", "pub import base.m\npub fn c(x: f64) -> f64 { b(x) * 2.0 }");
    assert_eq!(world.problems("mid")[0], "`pub import` of `base`: a package can export only its own functions");
}

#[test]
fn a_dependency_lies_next_to_the_package() {
    let world = World::new();
    world.edit("mid", "cjc.toml", "\"../base\"", "\"../other\"");
    assert!(world.load_error("mid").starts_with("`mid` depends on ../other: cannot read it: "));
    std::fs::create_dir_all(world.path("mid", "vendor/base")).unwrap();
    world.edit("mid", "cjc.toml", "\"../other\"", "\"vendor/base\"");
    assert_eq!(world.load_error("mid"), "`mid` depends on vendor/base, but `import base` finds only ../base");

    let world = World::new();
    world.edit("base", "cjc.toml", "\"0.1.0\"\n", "\"0.1.0\"\n\n[[dependency]]\nname = \"top\"\npath = \"../top\"\n");
    assert_eq!(world.load_error("top"), "packages depend on each other: top -> mid -> base -> top");

    let world = World::new();
    world.edit("base", "cjc.toml", "name = \"base\"", "name = \"basis\"");
    assert_eq!(world.load_error("mid"), "the package in ../base is called `basis`");
    // In the root it is a problem that the report shows.
    let (code, out) = world.pkg(&["check"], "base");
    assert!(code == 1 && out.contains("the package is called `basis`, its folder `base`"), "{out}");
    assert_eq!(world.pkg(&["audit"], "base").0, 1);
}

#[test]
fn a_weaker_function_of_another_package_must_be_named() {
    let world = World::new();
    world.edit("mid", "cjc.toml", "trust = \"Tested\"", "trust = \"Checked\"");
    let want = "`mid.m.c` claims Checked, but uses `base.m.b`, which claims Tested; `assumptions` must name it";
    assert!(world.problems("mid").contains(&want.to_string()));
    assert!(world.problems("top").contains(&want.to_string()));
    world.edit("mid", "cjc.toml", "assumptions = []", "assumptions = [\"m.b is right\"]");
    assert!(world.problems("mid").contains(&want.to_string()), "without the package's name");
    world.edit("mid", "cjc.toml", "m.b is right", "base.m.b is right");
    assert!(!world.problems("mid").iter().any(|p| p.contains("must name it")));
}

/// Otherwise the evidence would depend on code that no hash in the certificate covers.
#[test]
fn the_attest_program_imports_only_its_package() {
    let world = World::new();
    world.edit("mid", "certs/attest.cjcl", "import mid.m\n", "import mid.m\nimport base.m as base\n");
    let (code, out) = world.pkg(&["attest"], "mid");
    assert!(code == 1 && out.contains("certs/attest.cjcl imports `base`; it can import only `mid`"), "{out}");
}

/// A Lean file is a program. It runs for the package itself, for others only on demand.
#[test]
fn proofs_of_dependencies_wait() {
    let world = World::new();
    let proof = "theorem t : 1 = 1 := rfl\n";
    world.write("base", "certs/proof.lean", proof);
    let parity = std::fs::read_to_string(world.path("base", "certs/parity.toml")).unwrap();
    let certificate = parity
        .replace("kind = \"parity\"", "theorems = [\"t\"]\nkind = \"lean\"")
        .replace("certs/attest.cjcl", "certs/proof.lean")
        .replace(&hashes::text_hash("import base.m\nprint(b(1.0));\nprint(unused(1.0));\n"), &hashes::text_hash(proof));
    world.write("base", "certs/lean.toml", &certificate);
    world.edit("base", "cjc.toml", "\"certs/tests.toml\"]", "\"certs/tests.toml\", \"certs/lean.toml\"]");
    let line = |args: &[&str], package: &str| {
        let (code, out) = world.pkg(args, package);
        let line = out.lines().find(|l| l.contains("certs/lean.toml: ")).unwrap_or_else(|| panic!("{out}"));
        (code, line.split_once(".toml: ").unwrap().1.to_string())
    };
    let waits = "NOT CHECKED HERE: proofs of a dependency run only with --run-proofs";
    // The policy asks for Tested, which does not need the proof.
    assert_eq!(line(&["verify"], "mid"), (0, waits.to_string()));
    assert_ne!(line(&["verify", "--run-proofs"], "mid").1, waits);
    assert_ne!(line(&["verify"], "base").1, waits);
    // An old certificate is an error, also where the policy does not need it.
    world.edit("base", "certs/lean.toml", hashes::runtime_hash().unwrap(), &format!("sha256:{}", "0".repeat(64)));
    let (code, out) = world.pkg(&["verify"], "mid");
    assert!(code == 1 && out.contains("OLD: the runtime") && out.contains("policy: 0 violations"), "{out}");
}

#[test]
fn an_audit_for_people_and_programs() {
    let world = World::new();
    world.edit("base", "cjc.toml", "assumptions = []", "assumptions = [\"a \\\"b\\\"\\n- c\"]");
    let (code, out) = world.pkg(&["audit"], "top");
    assert_eq!(code, 0);
    assert_eq!(
        out,
        "\
# Audit of top 0.1.0

The levels follow from the hashes in the certificates. The evidence was not run; `cjcl pkg verify` does that.

Policy: every used function of a dependency is worth at least Tested.

## Packages

- `top` 0.1.0: 1 functions
  - `mid` 0.1.0: 1 of 1 functions used
    - `base` 0.1.0: 1 of 2 functions used
  - `base` 0.1.0: 1 of 2 functions used

## Functions

Of dependencies, only those that are used.

| Function | Claimed | Worth | Needed |
|---|---|---|---|
| `top.m.t` | Tested | Tested | - |
| `base.m.b` | Tested | Tested | Tested |
| `mid.m.c` | Tested | Tested | Tested |

## Assumptions

- `base.m.b`: a \"b\" - c

## Problems

None.
"
    );

    let (code, json) = world.pkg(&["audit", "--json"], "top");
    assert_eq!(code, 0);
    let hash = |package: &str, name: &str| {
        let tree = tree::load(&world.dir.path().join(package)).unwrap();
        tree.root().package.hashes[name].clone()
    };
    let function = |package: &str, name: &str, assumptions: &str, used: bool| {
        format!(
            "\n        {{\"assumptions\": [{assumptions}], \"claimed\": \"Tested\", \"code_hash\": \"{}\", \"name\": \"{name}\", \
             \"scope\": \"One.\", \"used\": {used}, \"worth\": \"Tested\"}}",
            hash(package, name)
        )
    };
    let package = |name: &str, dependencies: &str, functions: String| {
        format!(
            "\n    {{\n      \"dependencies\": [{dependencies}],\n      \"functions\": [{functions}],\n      \
             \"name\": \"{name}\",\n      \"version\": \"0.1.0\"\n    }}"
        )
    };
    let base = function("base", "m.b", "\"a \\\"b\\\"\\u000a- c\"", true) + ", " + &function("base", "m.unused", "", false);
    let packages = [
        package("base", "", base),
        package("mid", "\"base\"", function("mid", "m.c", "", true)),
        package("top", "\"mid\", \"base\"", function("top", "m.t", "", true)),
    ];
    assert_eq!(
        json,
        format!(
            "{{\n  \"evidence_was_run\": false,\n  \"package\": \"top\",\n  \"packages\": [{}],\n  \
             \"policy\": {{\"min_trust\": \"Tested\", \"overrides\": []}},\n  \"problems\": []\n}}\n",
            packages.join(", ")
        )
    );

    // Something is wrong: both say it, and the exit code is 1.
    world.edit("base", "m.cjcl", "x + 1.0", "x + 2.0");
    let want = "`base.m.b` is worth Unverified, and the policy asks for Tested";
    for args in [&["audit"][..], &["audit", "--json"]] {
        let (code, out) = world.pkg(args, "top");
        assert!(code == 1 && out.contains(want), "{out}");
    }
}

#[test]
fn mistakes_in_the_new_tables_are_errors() {
    let dependency = "[[dependency]]\nname = \"base\"\npath = \"../base\"\n";
    let policy = "[policy]\nmin_trust = \"Bounded\"\n";
    let rule = "[[override]]\ndependency = \"base\"\nmin_trust = \"Checked\"\nreason = \"Small.\"\n";
    let good = format!("{PACKAGE}{dependency}{policy}{rule}");
    let m = Manifest::parse(&good).unwrap();
    assert_eq!((m.dependencies.len(), m.min_trust), (1, Trust::Bounded));
    assert_eq!((m.needed("base"), m.needed("other")), (Trust::Checked, Trust::Bounded));
    // Without a policy, evidence is needed all the same.
    assert_eq!(Manifest::parse(PACKAGE).unwrap().min_trust, Trust::Tested);
    for (old, new, want) in [
        ("path = \"../base\"\n", "", "[[dependency]]: `path` is missing"),
        ("path =", "git = \"x\"\npath =", "[[dependency]]: unknown key `git`"),
        ("name = \"base\"", "name = \"Base\"", "`Base` cannot be the name of a dependency"),
        ("name = \"base\"", "name = \"demo\"", "`demo` cannot be the name of a dependency"),
        (dependency, &format!("{dependency}{dependency}"), "dependency `base` is listed twice"),
        ("\"Bounded\"", "\"Unverified\"", "[policy]: unknown trust level `Unverified`"),
        ("min_trust = \"Bounded\"", "", "[policy]: `min_trust` is missing"),
        ("\"Bounded\"\n", "\"Bounded\"\nx = 1\n", "[policy]: unknown key `x`"),
        ("reason = \"Small.\"\n", "", "[[override]]: `reason` is missing"),
        ("\"Small.\"", "\" \"", "[[override]]: `reason` is empty"),
        ("\"Checked\"", "\"Unverified\"", "[[override]]: unknown trust level `Unverified`"),
        ("\"Checked\"", "\"Bounded\"", "override for `base`: Bounded is not weaker than the policy, Bounded"),
        ("\"Checked\"", "\"Proven-Model\"", "Proven-Model is not weaker than the policy, Bounded"),
        (rule, &format!("{rule}{rule}"), "there are two overrides for `base`"),
    ] {
        assert!(good.contains(old), "{old}");
        let e = Manifest::parse(&good.replacen(old, new, 1)).expect_err(new);
        assert!(e.contains(want), "{new}: {e}");
    }
}
