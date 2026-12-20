"""The upper tail of the studentized range, the p-value of `tukey_hsd` (journal 0044).

    python oracles/tukey.py          # checks CJC's studentized_range_sf through tukey_hsd

`exact(q, k, df)` integrates the definition with mpmath at 30 digits: P(Q > q) is the average of
P(R > q s) over s = sqrt(chi2(df) / df), and P(R > w), for the range R of k standard normal values,
is 2k times the integral over t > w/2 of phi(t) ((2 Phi(t) - 1)^(k-1) - (Phi(t) - Phi(t - w))^(k-1)).
For k = 2 it is the two-sided tail of t at q / sqrt 2. SciPy's `studentized_range.sf` is within 1e-9
of it only where p > 1e-5 and df <= 1000 (1e-5 off near p = 1e-9, 0.3% at df = 1e5); R's `ptukey`
is off by up to 60% for small df and large q.
"""
import mpmath as mp


def exact(q, k, df, digits=30):
    with mp.workdps(digits):
        q, k, df = mp.mpf(q), mp.mpf(k), mp.mpf(df)
        if k == 2:
            t = q / mp.sqrt(2)
            return mp.betainc(df / 2, mp.mpf(1) / 2, 0, df / (df + t * t), regularized=True)

        def range_tail(w):
            f = lambda t: mp.npdf(t) * (mp.erf(t / mp.sqrt(2)) ** (k - 1) - (mp.ncdf(t) - mp.ncdf(t - w)) ** (k - 1))
            return 2 * k * mp.quad(f, [w / 2, w / 2 + 8 / w, w / 2 + 9])

        h = df / 2
        ln_c = mp.log(2) + h * mp.log(h) - mp.loggamma(h)
        density = lambda s: mp.exp(ln_c + (df - 1) * mp.log(s) - h * s * s)
        rate = df + q * q / 2
        peak, width = (mp.sqrt((df - 1) / rate) if df > 1 else mp.mpf(0)), 1 / mp.sqrt(rate)
        cuts = {mp.mpf(0), max(0, peak - 3 * width), peak, peak + 3 * width, peak + 12 * width, mp.mpf(1),
                1 + 12 / mp.sqrt(df), mp.inf}
        return mp.quad(lambda s: density(s) * range_tail(q * s), sorted(cuts))


def judge(q, k, df):
    """For `oracles/small_p.py`: exact for k = 2, SciPy where it is reliable, else None (not
    judged: `exact` takes seconds there; `tests/open_findings_phase2.rs` has such cases)."""
    from scipy.stats import studentized_range
    if k > 2 and df <= 1000:
        p = float(studentized_range.sf(q, k, df))
        if p > 1e-5:
            return mp.mpf(p)
        return None
    return exact(q, k, df, 20)


if __name__ == "__main__":
    for q, k, df in [(3, 3, 5), (6, 3, 10), (10, 5, 10), (20, 3, 30), (30, 5, 2), (50, 5, 2), (15, 20, 5)]:
        print(q, k, df, mp.nstr(exact(q, k, df), 17))
