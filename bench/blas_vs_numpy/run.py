"""Time lib/blas against NumPy and SciPy, in alternating rounds.

    cargo build --release -p cjc-cli
    python bench/blas_vs_numpy/run.py target/release/cjc.exe

Each program times itself, so its start does not count, and reports the fastest of 25 batches.
Ours runs twice per round: A/A is the range of the ratio of these two, the noise of this machine.
The last line uses all threads, the others one. `--threads 1` alone is a limit for
steady load only, and RAYON_NUM_THREADS for short load only; `--no-adaptive` makes the first one strict.
"""
import math, os, pathlib, shutil, statistics, subprocess, sys, tempfile

HERE = pathlib.Path(__file__).resolve().parent
CJC = str(pathlib.Path(sys.argv[1]).resolve())
ROUNDS = 7


def run(command, env):
    r = subprocess.run(command, env=env, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    return {l.split()[0]: tuple(map(float, l.split()[1:])) for l in r.stdout.splitlines()}


def table(ours, teacher, env):
    a, b, t = [], [], []
    for i in range(ROUNDS):
        for to in [a, t, b] if i % 2 == 0 else [b, t, a]:
            to.append(run(teacher if to is t else ours, env))
    for k in a[0]:
        noise = [x[k][0] / y[k][0] for x, y in zip(a, b)]
        assert len({r[k][1] for r in a + b}) == 1, "our results must be the same in every run"
        line = f"{k:17} ours {statistics.median(r[k][0] for r in a + b):10.0f} ns, A/A {min(noise):.2f} to {max(noise):.2f}"
        if k in t[0]:
            ratio = [math.sqrt(x[k][0] * y[k][0]) / z[k][0] for x, y, z in zip(a, b, t)]
            line += (f"; teacher {statistics.median(r[k][0] for r in t):9.0f} ns; ratio {statistics.median(ratio):.2f} "
                     f"({min(ratio):.2f} to {max(ratio):.2f}); sums differ by {abs(a[0][k][1] / t[0][k][1] - 1):.0e}")
        print(line, flush=True)


with tempfile.TemporaryDirectory() as tmp:
    shutil.copytree(HERE.parents[1] / "lib" / "blas", f"{tmp}/blas")
    for name, limit, env in [("products", ["--threads", "1", "--no-adaptive"], dict(os.environ, OPENBLAS_NUM_THREADS="1")), ("threads", [], dict(os.environ))]:
        shutil.copy(HERE / f"{name}.cjcl", tmp)
        table([CJC, "run", "--multi-file", *limit, f"{tmp}/{name}.cjcl"], [sys.executable, str(HERE / f"{name}.py")], env)
