# Studentized range upper tail: checks

Grid: q in 15 values from 0.1 to 50, k in (2, 3, 5, 10, 20), df in (1, 2, 5, 10, 30, 100, 1000, 1e5): 600 cases.

- k = 2, exact identity 2 P(t < -q/sqrt 2): 120 cases, largest relative error 4.9e-09 (smallest p 4.0e-272).
- k > 2, mpmath at 30 digits (`oracles/tukey.py`): 7 cases, largest relative error 2.5e-15.
- SciPy 1.16.1 `studentized_range.sf`: within 1e-9 of us only where p > 1e-5; 1e-5 apart near p = 1e-9 (mpmath sides with us),
  0.27% apart at df = 1e5 for every k (the k = 2 identity sides with us), and a floor near 1e-13.
- R 4.4.0 `ptukey(lower.tail = FALSE)`: (q 50, k 5, df 2) gives 0.00102, mpmath and SciPy 0.0024580; up to 60% apart for small df and large q.
- Time: about 3.5 ms per p-value (release, 4 and 12 panels); the old approximation was one normal tail.

Panels (inner, outer) against the exact k = 2 values: 12/64 3.7e-11, 4/12 4.9e-9 (chosen), 3/8 4.5e-8, 2/6 4.0e-7.
