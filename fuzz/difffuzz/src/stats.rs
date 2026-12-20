//! The statistics functions that the generator calls, and what they take.

/// An argument. The generator draws valid ones, and others only in programs that may fail.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Arg {
    /// Any number.
    X,
    /// Between 0 and 1.
    P,
    /// Degrees of freedom or another positive parameter. A literal: a huge one takes seconds.
    Size,
    /// A whole number from 0 to 12.
    K,
    /// A proportion below one half.
    Trim,
    /// An array. Its length is the same for all arguments of a call, except `Other`.
    Data,
    /// An array of another length.
    Other,
    /// An array of positive numbers.
    Positive,
    /// An array of 0.0 and 1.0 with both in it.
    Labels,
    /// A whole-number literal: the length of the arrays, or this number.
    Len,
    Int(i64),
}

pub struct Stat {
    pub name: &'static str,
    pub args: &'static [Arg],
    /// What follows the call, such as `.p_value`. One is picked. Each gives a `Float`.
    pub parts: &'static [&'static str],
    /// Shortest array that the function takes.
    pub min: usize,
    /// The order of the data cannot change the result, not even its last bit: the function sorts or ranks.
    pub order_free: bool,
}

/// Lengths of arrays. Few, so that a program uses one array in several calls.
pub const LENGTHS: [usize; 3] = [3, 5, 8];

use Arg::*;

const fn f(name: &'static str, args: &'static [Arg]) -> Stat {
    Stat { name, args, parts: &[""], min: 2, order_free: false }
}

const fn sorted(name: &'static str, args: &'static [Arg]) -> Stat {
    Stat { name, args, parts: &[""], min: 2, order_free: true }
}

const fn test(name: &'static str, args: &'static [Arg], parts: &'static [&'static str], min: usize) -> Stat {
    Stat { name, args, parts, min, order_free: false }
}

const fn ranks(name: &'static str, args: &'static [Arg], parts: &'static [&'static str]) -> Stat {
    Stat { name, args, parts, min: 2, order_free: true }
}

/// Functions that give a number.
pub const NUMBERS: &[Stat] = &[
    f("normal_cdf", &[X]),
    f("normal_pdf", &[X]),
    f("normal_ppf", &[P]),
    f("erf", &[X]),
    f("erfc", &[X]),
    f("t_cdf", &[X, Size]),
    f("t_ppf", &[P, Size]),
    f("chi2_cdf", &[X, Size]),
    f("chi2_ppf", &[P, Size]),
    f("f_cdf", &[X, Size, Size]),
    f("f_ppf", &[P, Size, Size]),
    f("beta_cdf", &[P, Size, Size]),
    f("beta_pdf", &[P, Size, Size]),
    f("gamma_cdf", &[X, Size, Size]),
    f("gamma_pdf", &[X, Size, Size]),
    f("exp_cdf", &[X, Size]),
    f("exp_pdf", &[X, Size]),
    f("weibull_cdf", &[X, Size, Size]),
    f("weibull_pdf", &[X, Size, Size]),
    f("binomial_pmf", &[K, K, P]),
    f("binomial_cdf", &[K, K, P]),
    f("poisson_pmf", &[K, Size]),
    f("poisson_cdf", &[K, Size]),
    f("mean", &[Data]),
    f("variance", &[Data]),
    f("sd", &[Data]),
    f("se", &[Data]),
    f("sample_variance", &[Data]),
    f("sample_sd", &[Data]),
    f("skewness", &[Data]),
    test("kurtosis", &[Data], &[""], 4),
    f("cor", &[Data, Data]),
    f("cov", &[Data, Data]),
    f("sample_cov", &[Data, Data]),
    f("spearman_cor", &[Data, Data]),
    f("weighted_mean", &[Data, Positive]),
    f("weighted_var", &[Data, Positive]),
    f("cohens_d", &[Data, Other]),
    f("eta_squared", &[Data, Other]),
    // A table of 2 by 4.
    test("cramers_v", &[Positive, Int(2), Int(4)], &[""], 8),
    sorted("median", &[Data]),
    sorted("quantile", &[Data, P]),
    sorted("iqr", &[Data]),
    sorted("mad", &[Data]),
    sorted("mode", &[Data]),
    sorted("trimmed_mean", &[Data, Trim]),
    sorted("kendall_cor", &[Data, Data]),
    sorted("auc_roc", &[Data, Labels]),
    ranks("mann_whitney", &[Data, Other], &[".u_statistic", ".z_score", ".p_value"]),
    ranks("kruskal_wallis", &[Data, Other, Data], &[".h_statistic", ".p_value", ".df"]),
    ranks("wilcoxon_signed_rank", &[Data, Data], &[".w_statistic", ".z_score", ".p_value"]),
    test("t_test", &[Data, X], &[".t_statistic", ".p_value", ".df", ".mean", ".se"], 2),
    test("t_test_two_sample", &[Data, Other], &[".t_statistic", ".p_value", ".df"], 2),
    test("t_test_paired", &[Data, Data], &[".t_statistic", ".p_value"], 2),
    test("chi_squared_test", &[Positive, Positive], &[".chi2", ".p_value"], 2),
    test("anova_oneway", &[Data, Other, Data], &[".f_statistic", ".p_value", ".ss_between", ".ss_within"], 2),
    test("f_test", &[Data, Other], &[".f_statistic", ".p_value"], 2),
    test("levene_test", &[Data, Other], &[".statistic", ".p_value"], 2),
    test("bartlett_test", &[Data, Other], &[".statistic", ".p_value"], 2),
    test("tukey_hsd", &[Data, Other], &["[0].mean_diff", "[0].q_statistic", "[0].p_value"], 2),
    test("jarque_bera", &[Data], &[".statistic", ".p_value"], 3),
    test("anderson_darling", &[Data], &[".statistic", ".p_value"], 8),
    test("ks_test", &[Data], &[".statistic", ".p_value"], 5),
    test("lm", &[Data, Data, Len, Int(1)], &[".p_values[1]", ".coefficients[0]", ".r_squared", ".f_statistic"], 5),
    test("wls", &[Data, Data, Positive, Len, Int(1)], &[".coefficients[1]", ".r_squared"], 5),
    test("logistic_regression", &[Data, Labels, Len, Int(1)], &[".p_values[1]", ".coefficients[0]", ".aic"], 8),
];

/// Functions that give an array of numbers as long as their data.
pub const ARRAYS: &[Stat] = &[
    f("z_score", &[Data]),
    f("standardize", &[Data]),
    f("cumsum", &[Data]),
    f("cumprod", &[Data]),
    f("cummax", &[Data]),
    f("cummin", &[Data]),
    f("lag", &[Data, K]),
    f("lead", &[Data, K]),
    f("rank", &[Data]),
    f("dense_rank", &[Data]),
    f("row_number", &[Data]),
    f("percent_rank", &[Data]),
    f("cume_dist", &[Data]),
    f("ntile", &[Data, Int(3)]),
    f("winsorize", &[Data, Trim]),
    f("bonferroni", &[Positive]),
    f("fdr_bh", &[Positive]),
];

pub fn find(name: &str) -> Option<&'static Stat> {
    NUMBERS.iter().find(|s| s.name == name)
}
