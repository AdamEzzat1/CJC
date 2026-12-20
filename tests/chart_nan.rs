//! Charts leave out values that are not finite (docs/journal/0033).

use cjc_repro::Rng;
use cjc_vizor::spec::{DataColumn, PlotSpec};
use cjc_vizor::{render::build_scene, stats, svg::render_svg};

const NAN: f64 = f64::NAN;

fn svg(spec: PlotSpec) -> String {
    render_svg(&build_scene(&spec))
}

fn count(svg: &str, what: &str) -> usize {
    svg.matches(what).count()
}

type Chart = (&'static str, fn(PlotSpec) -> PlotSpec);

const XY: [Chart; 13] = [
    ("point", |p| p.geom_point()),
    ("bar", |p| p.geom_bar()),
    ("histogram", |p| p.geom_histogram(7)),
    ("density", |p| p.geom_density()),
    ("rug", |p| p.geom_rug()),
    ("ecdf", |p| p.geom_ecdf()),
    ("regression", |p| p.geom_regression()),
    ("residuals", |p| p.geom_residplot()),
    ("density2d", |p| p.geom_density2d()),
    ("contour", |p| p.geom_contour()),
    ("errorbar", |p| p.geom_errorbar()),
    ("log points", |p| p.geom_point().scale_x_log(10.0)),
    ("two layers", |p| p.geom_point().geom_regression()),
];

const BY_CATEGORY: [Chart; 8] = [
    ("box", |p| p.geom_box()),
    ("violin", |p| p.geom_violin()),
    ("strip", |p| p.geom_strip()),
    ("swarm", |p| p.geom_swarm()),
    ("boxen", |p| p.geom_boxen()),
    ("pie", |p| p.geom_pie()),
    ("rose", |p| p.geom_rose()),
    ("radar", |p| p.geom_radar()),
];

/// A chart with broken rows is the chart without them, byte for byte.
#[test]
fn broken_rows_leave_no_trace() {
    let mut rng = Rng::seeded(33);
    let mut below = |n: u64| rng.next_u64() % n;
    for round in 0..40 {
        let n = 8 + below(50) as usize;
        let mut rows: Vec<([f64; 3], String)> = (0..n)
            .map(|i| ([below(90) as f64 / 9.0 + 1.0, below(90) as f64 / 7.0 + 1.0, 0.25], format!("c{}", i % 3)))
            .collect();
        let clean = rows.clone();
        for _ in 0..1 + below(12) {
            let mut row = ([NAN; 3], format!("c{}", below(3)));
            if below(3) == 0 {
                row.0 = [f64::INFINITY, f64::NEG_INFINITY, -NAN];
            }
            let at = below(rows.len() as u64 + 1) as usize;
            // Not before the first three rows, which set the order of the categories.
            rows.insert(at.max(3), row);
        }
        let col = |r: &[([f64; 3], String)], k: usize| r.iter().map(|v| v.0[k]).collect::<Vec<_>>();
        let xy = |r: &[([f64; 3], String)]| {
            PlotSpec::from_xy(col(r, 0), col(r, 1)).add_column("error", DataColumn::Float(col(r, 2)))
        };
        let cat = |r: &[([f64; 3], String)]| PlotSpec::from_cat(r.iter().map(|v| v.1.clone()).collect(), col(r, 1));
        for (name, chart) in XY {
            assert!(svg(chart(xy(&rows))) == svg(chart(xy(&clean))), "{name}, round {round}");
        }
        for (name, chart) in BY_CATEGORY {
            assert!(svg(chart(cat(&rows))) == svg(chart(cat(&clean))), "{name}, round {round}");
        }
    }
}

#[test]
fn nothing_broken_is_drawn() {
    // One broken value in a row, and data with no good value at all.
    let x = vec![1.0, NAN, 3.0, 4.0, f64::INFINITY, 6.0, 7.0];
    let y = vec![2.0, 1.0, NAN, 5.0, 3.0, f64::NEG_INFINITY, 4.0];
    let bad = vec![NAN; 7];
    let extra: [Chart; 3] = [("line", |p| p.geom_line()), ("area", |p| p.geom_area()), ("step", |p| p.geom_step())];
    for (x, y) in [(x.clone(), y.clone()), (x.clone(), bad.clone()), (bad.clone(), y.clone()), (bad.clone(), bad)] {
        for (name, chart) in XY.into_iter().chain(extra) {
            let e = DataColumn::Float(vec![0.1, 0.1, 0.1, NAN, 0.1, 0.1, 0.1]);
            let out = svg(chart(PlotSpec::from_xy(x.clone(), y.clone()).add_column("error", e)));
            assert!(!out.contains("NaN") && !out.contains("inf"), "{name}: {out}");
        }
        for (name, chart) in BY_CATEGORY {
            let cats = ["a", "b", "a", "c", "b", "a", "c"].map(String::from).to_vec();
            let out = svg(chart(PlotSpec::from_cat(cats, y.clone())));
            assert!(!out.contains("NaN") && !out.contains("inf"), "{name}: {out}");
        }
    }
}

#[test]
fn a_line_has_a_gap_where_a_point_is_missing() {
    let xy = || PlotSpec::from_xy(vec![1.0, 2.0, 3.0, 4.0, 5.0], vec![1.0, 2.0, NAN, 4.0, 5.0]);
    assert_eq!(count(&svg(xy().geom_line()), "<polyline"), 2);
    assert_eq!(count(&svg(xy().geom_step()), "<polyline"), 2);
    // A filled part and its edge on each side of the gap.
    assert_eq!(count(&svg(xy().geom_area()), "<polyline"), 4);
}

#[test]
fn labels_stay_with_their_values() {
    let cats = || ["a", "b", "c"].map(String::from).to_vec();
    // The bar of "c" does not move into the place of "b".
    let full = svg(PlotSpec::from_cat(cats(), vec![1.0, 2.0, 3.0]).geom_bar());
    let hole = svg(PlotSpec::from_cat(cats(), vec![1.0, NAN, 3.0]).geom_bar());
    let bars = |s: &str| s.lines().filter(|l| l.contains("<rect") && l.contains("#1f77b4")).map(String::from).collect::<Vec<_>>();
    let (full, hole) = (bars(&full), bars(&hole));
    assert_eq!((full.len(), hole.len()), (3, 2));
    assert_eq!([&full[0], &full[2]], [&hole[0], &hole[1]]);
    // A category without a good value keeps its place.
    let strip = |b| svg(PlotSpec::from_cat(cats(), vec![1.0, b, 3.0]).geom_strip());
    let circles = |s: &str| s.lines().filter(|l| l.contains("<circle")).map(String::from).collect::<Vec<_>>();
    let (full, hole) = (circles(&strip(2.0)), circles(&strip(NAN)));
    assert_eq!([&full[0], &full[2]], [&hole[0], &hole[1]]);
}

#[test]
fn matrices() {
    let labels = || ["a", "b"].map(String::from).to_vec();
    let out = svg(PlotSpec::from_matrix(vec![vec![1.0, NAN], vec![2.0, 3.0]], labels(), labels()).geom_tile());
    // A missing cell is grey, not the colour of a value.
    assert_eq!(count(&out, "#7f7f7f"), 1, "{out}");
    // A column of NaN has no distance to the others. Every leaf still appears once.
    for n in 2..14usize {
        for broken in [1, n] {
            let dist: Vec<Vec<f64>> = (0..n)
                .map(|i| (0..n).map(|j| if i != j && (i < broken || j < broken) { NAN } else { (i as f64 - j as f64).abs() }).collect())
                .collect();
            for linkage in [stats::Linkage::Single, stats::Linkage::Complete, stats::Linkage::Average] {
                let merges = stats::hierarchical_cluster(&dist, linkage);
                assert!(merges.iter().all(|m| m.left != m.right && m.distance.is_finite()));
                let mut order = stats::dendrogram_leaf_order(&merges, n);
                order.sort();
                assert_eq!(order, (0..n).collect::<Vec<_>>());
            }
        }
    }
}

#[test]
fn statistics_use_the_good_values() {
    let mut broken: Vec<f64> = (0..40).map(|i| if i % 4 == 0 { NAN } else { ((i * 7) % 40) as f64 }).collect();
    broken[8] = f64::INFINITY;
    let good: Vec<f64> = broken.iter().copied().filter(|v| v.is_finite()).collect();
    assert_eq!(stats::five_number_summary(&broken), stats::five_number_summary(&good));
    assert_eq!(format!("{:?}", stats::box_stats(&broken)), format!("{:?}", stats::box_stats(&good)));
    assert_eq!(stats::ecdf(&broken), stats::ecdf(&good));
    assert_eq!(stats::letter_value_stats(&broken), stats::letter_value_stats(&good));
    assert_eq!(stats::kde(&broken, 20), stats::kde(&good, 20));
    assert_eq!(stats::linear_regression(&[1.0, 2.0, NAN, 3.0], &[2.0, 4.0, 9.0, 6.0]), (2.0, 0.0, 1.0));
    assert_eq!(cjc_vizor::layout::histogram_counts(&[5.0, NAN, 5.0], 5.0, 5.0, 2), [2, 0]);
}

#[test]
fn scripts_draw_with_nan() {
    let src = "import vizor\nlet n = 0.0 / 0.0;\nprint(vizor_plot([3.0, n, 1.0], [1.0, 2.0, 3.0]).geom_step().to_svg());\n\
               print(vizor_lmplot([1.0, 2.0, n, 3.0], [2.0, 4.0, 9.0, 6.0]).to_svg());\n";
    let (program, diags) = cjc_parser::parse_source(src);
    assert!(!diags.has_errors());
    let mut eval = cjc_eval::Interpreter::new(1);
    eval.exec(&program).unwrap();
    let (_, mir) = cjc_mir_exec::run_program_with_executor(&program, 1).unwrap();
    assert_eq!(eval.output, mir.output);
    let out = eval.output.join("\n");
    assert!(out.contains("y = 2.00x + 0.00") && !out.contains("NaN"), "{out}");
}
