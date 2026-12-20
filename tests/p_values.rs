//! A p-value that is not known stays NaN. It never reads as "not significant"
//! (docs/journal/0034).

/// Run an expression in both executors with NaN of each sign as `n`.
fn run(expr: &str) -> String {
    let outputs = ["let n = 0.0 / 0.0;", "let n = -(0.0 / 0.0);"].map(|nan| {
        let (program, diags) = cjc_parser::parse_source(&format!("{nan}\nprint({expr});\n"));
        assert!(!diags.has_errors(), "{expr}");
        let mut eval = cjc_eval::Interpreter::new(1);
        eval.exec(&program).unwrap();
        let (_, mir) = cjc_mir_exec::run_program_with_executor(&program, 1).unwrap();
        assert_eq!(eval.output, mir.output, "{expr}");
        eval.output.join("\n")
    });
    assert_eq!(outputs[0], outputs[1], "{expr}");
    outputs[0].clone()
}

/// The answers of `p.adjust` in R 4.4.0.
#[test]
fn corrections_skip_nan() {
    for (call, want) in [
        ("fdr_bh([n, 0.01, 0.04])", "[NaN, 0.02, 0.04]"),
        ("fdr_bh([0.04, n, 0.01, n])", "[0.04, NaN, 0.02, NaN]"),
        ("fdr_bh([n, 0.25])", "[NaN, 0.25]"),
        ("fdr_bh([n, n])", "[NaN, NaN]"),
        ("bonferroni([n, 0.01, 0.04])", "[NaN, 0.02, 0.08]"),
        ("bonferroni([0.75, n, 0.5])", "[1, NaN, 1]"),
        ("bonferroni([n])", "[NaN]"),
    ] {
        assert_eq!(run(call), want, "{call}");
    }
}

/// With a NaN anywhere in the data, every p-value is NaN.
#[test]
fn tests_of_data_with_nan() {
    let a = ["1.0", "3.5", "3.0", "4.5", "2.0", "7.0", "5.5", "6.0", "9.0", "4.0", "8.5", "2.5"];
    let b = ["2.0", "1.0", "5.0", "4.0", "7.0", "3.0", "9.0", "6.5", "8.0", "1.5", "2.5", "6.0"];
    let y = ["0.0", "1.0", "0.0", "1.0", "0.0", "1.0", "1.0", "0.0", "1.0", "0.0", "1.0", "0.0"];
    for (name, second, more) in [
        ("t_test_two_sample", b, ""),
        ("t_test_paired", b, ""),
        ("chi_squared_test", b, ""),
        ("f_test", b, ""),
        ("anova_oneway", b, ""),
        ("mann_whitney", b, ""),
        ("kruskal_wallis", b, ""),
        ("wilcoxon_signed_rank", b, ""),
        ("levene_test", b, ""),
        ("bartlett_test", b, ""),
        ("tukey_hsd", b, ""),
        ("tukey_hsd", b, ", [4.0, 2.0, 6.0]"),
        ("lm", b, ", 12, 1"),
        ("logistic_regression", y, ", 12, 1"),
    ] {
        for at in 0..24 {
            let (mut x, mut z) = (a, second);
            if at < 12 { x[at] = "n" } else { z[at - 12] = "n" }
            all_nan(&format!("{name}([{}], [{}]{more})", x.join(", "), z.join(", ")));
        }
    }
    for name in ["adf_test", "kpss_test", "pp_test", "jarque_bera", "anderson_darling", "ks_test"] {
        for at in 0..12 {
            let mut x = a;
            x[at] = "n";
            all_nan(&format!("{name}([{}])", x.join(", ")));
        }
    }
}

fn all_nan(call: &str) {
    let out = run(call);
    let p_values: Vec<&str> = out.split("p_value").skip(1).map(|s| s.trim_start_matches(['s', ':', ' '])).collect();
    assert!(!p_values.is_empty(), "{call}: {out}");
    for p in p_values {
        assert!(p.starts_with("NaN") || p.starts_with("[NaN, NaN]"), "{call}: {out}");
    }
}

/// The statistics next to the p-value say the same.
#[test]
fn a_fit_of_nan_has_no_statistics() {
    let lm = run("lm([1.0, 2.0, 3.0, 4.0], [1.0, n, 2.0, 5.0], 4, 1)");
    for field in ["r_squared: NaN", "f_statistic: NaN", "t_values: [NaN, NaN]"] {
        assert!(lm.contains(field), "{lm}");
    }
    let wls = run("wls([1.0, 2.0, 3.0, 4.0], [1.0, n, 2.0, 5.0], [1.0, 1.0, 2.0, 1.0], 4, 1)");
    assert!(wls.contains("r_squared: NaN"), "{wls}");
    let logistic = run("logistic_regression([1.0, n, 3.0, 4.0], [0.0, 1.0, 0.0, 1.0], 4, 1)");
    for field in ["aic: NaN", "std_errors: [NaN, NaN]", "z_values: [NaN, NaN]"] {
        assert!(logistic.contains(field), "{logistic}");
    }
    // A constant outcome is no NaN.
    let flat = run("lm([1.0, 2.0, 3.0, 4.0], [0.0, 0.0, 0.0, 0.0], 4, 1)");
    assert!(flat.contains("f_statistic: 0") && flat.contains("p_values: [1, 1]"), "{flat}");
}
