//! The rolling functions of Bastion against exact results (journal 0115). The values are whole
//! numbers, so the moments of a window are fractions of `i128`.

/// Runs `calls` in both executors, which must agree, and returns the output.
fn run(calls: &str) -> Vec<String> {
    let library = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("lib/bastion/rolling.cjcl");
    let src = format!("{}\n{calls}", std::fs::read_to_string(library).unwrap());
    let (program, diags) = cjc_parser::parse_source(&src);
    assert!(!diags.has_errors(), "{:?}", diags.diagnostics);
    let mut eval = cjc_eval::Interpreter::new(1);
    let eval_end = eval.exec(&program).map(|_| ()).map_err(|e| e.to_string());
    for optimized in [false, true] {
        let mir = if optimized {
            cjc_mir_exec::run_program_optimized_with_executor(&program, 1)
        } else {
            cjc_mir_exec::run_program_with_executor(&program, 1)
        };
        match (mir, &eval_end) {
            (Ok((_, mir)), Ok(())) => assert_eq!(eval.output, mir.output),
            (Err(a), Err(b)) => assert_eq!(&a.to_string(), b),
            (a, b) => panic!("{:?} {b:?}", a.map(|_| ()).map_err(|e| e.to_string())),
        }
    }
    eval_end.map(|()| eval.output.clone()).unwrap_or_else(|e| vec![e])
}

fn numbers(line: &str) -> Vec<f64> {
    line.trim_matches(['[', ']']).split(", ").filter(|x| !x.is_empty()).map(|x| x.parse().unwrap()).collect()
}

fn list(xs: &[i64]) -> String {
    format!("[{}]", xs.iter().map(|x| format!("{x}.0")).collect::<Vec<_>>().join(", "))
}

/// For each window: w² times the variance of `a`, that of `b` and the covariance, and w times
/// the difference of the last value of `a` and the mean.
fn exact(a: &[i64], b: &[i64], w: usize) -> Vec<[i128; 4]> {
    let sum = |u: &[i64], v: &[i64]| -> i128 { u.iter().zip(v).map(|(x, y)| *x as i128 * *y as i128).sum() };
    let total = |u: &[i64]| -> i128 { u.iter().map(|x| *x as i128).sum() };
    let n = w as i128;
    a.windows(w)
        .zip(b.windows(w))
        .map(|(u, v)| {
            let (s, t) = (total(u), total(v));
            [n * sum(u, u) - s * s, n * sum(v, v) - t * t, n * sum(u, v) - s * t, n * u[w - 1] as i128 - s]
        })
        .collect()
}

#[test]
fn every_window_agrees_with_exact_arithmetic() {
    let mut state = 7u64;
    let mut random = |below: i64| {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (state >> 33) as i64 % below
    };
    for level in [0, 100_000_000, 1_000_000_000_000] {
        for (n, w) in [(1, 1), (5, 1), (9, 2), (10, 3), (11, 3), (12, 3), (12, 12), (12, 13), (40, 7), (64, 32), (65, 32), (300, 90)] {
            // A walk from 0 that jumps to `level`, with two outliers, and a flat part, so that some
            // windows are constant.
            let mut at = 0;
            let mut a: Vec<i64> = (0..n).map(|i| { at += random(21) - 10 + level * i64::from(i == n / 4); at }).collect();
            let b: Vec<i64> = a.iter().map(|x| 2 * level - x + random(9)).collect();
            if n >= 40 {
                a[n / 3] += 100_000;
                a[n / 2] -= 5_000;
                let flat = a[n - 15];
                a[n - 15..].fill(flat);
            }
            let (x, y) = (list(&a), list(&b));
            let out = run(&format!(
                "let x = {x}; let y = {y}; print(rolling_var(x, {w})); print(rolling_std(x, {w})); print(rolling_zscore(x, {w}));
                 print(rolling_cov(x, y, {w})); print(rolling_corr(x, y, {w})); print(rolling_beta(x, y, {w}));"
            ));
            let got: Vec<Vec<f64>> = out.iter().map(|line| numbers(line)).collect();
            let want = exact(&a, &b, w);
            assert!(got.iter().all(|g| g.len() == want.len()), "n {n}, w {w}");
            for (i, &[vx, vy, cov, last]) in want.iter().enumerate() {
                let size = w as f64;
                let (dx, dy, c, z) = ((vx as f64).sqrt() / size, (vy as f64).sqrt() / size, cov as f64 / size / size, last as f64 / size);
                let close = |k: usize, want: f64, scale: f64| {
                    let got: f64 = got[k][i];
                    assert!((got - want).abs() <= 2e-13 * scale, "function {k}, level {level}, n {n}, w {w}, window {i}: {got}, not {want}");
                };
                close(0, dx * dx, dx * dx);
                close(1, dx, dx);
                close(3, c, dx * dy);
                close(2, if vx == 0 { 0.0 } else { z / dx }, size);
                match vx == 0 {
                    true => assert!(got[5][i].is_nan()),
                    false => close(5, c / dx / dx, dy / dx),
                }
                match vx == 0 || vy == 0 {
                    true => assert!(got[4][i].is_nan()),
                    false => close(4, c / dx / dy, 1.0),
                }
            }
        }
    }
}

#[test]
fn nan_and_infinity_stay_in_their_windows() {
    let moments = |xs: &[String]| -> Vec<Vec<f64>> {
        let x = xs.join(", ");
        let y = "[3.0, 1.0, 4.0, 1.0, 5.0, 9.0, 2.0]";
        run(&format!("print(rolling_var([{x}], 3)); print(rolling_cov([{x}], {y}, 3));")).iter().map(|l| numbers(l)).collect()
    };
    let xs = ["1.0", "4.0", "2.0", "7.0", "5.0", "9.0", "3.0"].map(String::from);
    let good = moments(&xs);
    for bad in ["0.0 / 0.0", "1.0 / 0.0", "-1.0 / 0.0"] {
        for at in 0..7 {
            let mut xs = xs.clone();
            xs[at] = bad.into();
            let out = moments(&xs);
            for i in 0..5 {
                let (var, cov) = (out[0][i], out[1][i]);
                if (i..i + 3).contains(&at) {
                    // The covariance with an infinite value can also be infinite.
                    assert!(var.is_nan() && !cov.is_finite(), "{bad} at {at}, window {i}: {var}, {cov}");
                } else {
                    assert!((var - good[0][i]).abs() < 1e-14 && (cov - good[1][i]).abs() < 1e-14, "{bad} at {at}, window {i}");
                }
            }
        }
    }
}

#[test]
fn edges() {
    for (call, want) in [
        ("rolling_var([1.0, 2.0], 0)", "[]"),
        ("rolling_zscore([1.0, 2.0], 0)", "[]"),
        ("rolling_cov([1.0, 2.0], [1.0, 2.0], 0)", "[]"),
        ("rolling_corr([1.0, 2.0], [1.0, 2.0], 0)", "[]"),
        ("rolling_beta([1.0, 2.0], [1.0, 2.0], 0)", "[]"),
        ("rolling_corr([1.0, 5.0], [3.0, 3.0], 2)", "[NaN]"),
        ("rolling_corr([3.0, 3.0], [1.0, 5.0], 2)", "[NaN]"),
        ("rolling_beta([1.0, 5.0], [3.0, 3.0], 2)", "[0]"),
        ("rolling_var([], 1)", "[]"),
        ("rolling_var([1.0, 2.0], 3)", "[]"),
        ("rolling_var([1, 5, 2, 7], 2)", "[4, 2.25, 6.25]"),
        ("rolling_cov([1, 5, 2, 7], [2, 3, 9, 1], 2)", "[1, -4.5, -10]"),
        ("rolling_cov([1.0, 5.0], [1.0, 3.0, 9.0], 2)", "[2]"),
        ("rolling_var([0.1, 0.1, 0.1], 2)", "[0, 0]"),
    ] {
        assert_eq!(run(&format!("print({call});")), [want], "{call}");
    }
    for (call, error) in [
        ("rolling_var([1.0, 2.0], -1)", "must be non-negative, got -1"),
        ("rolling_cov([1.0, 2.0], [1.0, 2.0], -1)", "must be non-negative, got -1"),
        ("rolling_corr([1.0, 2.0], [1.0, 2.0], -1)", "must be non-negative, got -1"),
        ("rolling_beta([1.0, 2.0], [1.0, 2.0], -1)", "must be non-negative, got -1"),
        ("rolling_zscore([1.0, 2.0], 2.0)", "requires Int window_size"),
        ("rolling_cov([1.0, 2.0, 3.0], [1.0, 2.0], 2)", "index 2 out of bounds"),
    ] {
        let out = run(&format!("print({call});"));
        assert!(out[0].contains(error), "{call}: {out:?}");
    }
}
