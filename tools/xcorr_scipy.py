#!/usr/bin/env python3
"""SciPy and NumPy timings for the cases sigcpp-xcorr-vs-ref runs.

    tools/xcorr_scipy.py [--set quick|full] [--repeat N] > scipy.csv

Times, as a user calls them:
  scipy_auto    scipy.signal.correlate(x, y, mode)         (SciPy picks direct or FFT)
  scipy_fft     scipy.signal.correlate(x, y, mode, method="fft")
  numpy         numpy.correlate(x, y, mode)                 (direct; full and valid only,
                                                             skipped above 2^31 products)
For "maxlag" SciPy has no lag window: the full correlation is computed and
the lags sliced out, which is what calling code does. "ref" is the same call
as "valid": SciPy cannot keep y's spectrum between calls.

Each figure is the best of --repeat timing runs of enough calls to take about
0.2 s, in nanoseconds per call, Python call overhead included (a few
microseconds; it is part of using these libraries from Python). Run pinned to
one core, e.g. taskset -c 2. The inputs have the dtype of the case (float32,
complex64, float64, complex128); SciPy keeps it.
"""
import argparse
import sys
import timeit

import numpy as np
import scipy
import scipy.signal as ss

DT = {"f32r": np.float32, "f32c": np.complex64, "f64r": np.float64, "f64c": np.complex128}


def cases(full):
    lens = ([8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768, 65536, 131072, 262144, 524288]
            if full else [8, 32, 128, 512, 2048, 8192, 32768, 131072, 524288])
    out = []
    for n in lens:
        out.append(("full", n, n, -(n - 1), 2 * n - 1))
    for n in lens:
        out.append(("auto", n, n, -(n - 1), 2 * n - 1))
    for n in (4096, 65536, 1 << 20):
        for l in (16, 256):
            out.append(("maxlag", n, n, -l, 2 * l + 1))
    nys = [4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048] if full else [8, 32, 128, 512, 2048]
    for kind in ("valid", "ref"):
        for nx in (4096, 65536, 1 << 20):
            for ny in nys:
                out.append((kind, nx, ny, 0, nx - ny + 1))
    return out


def best_ns(fn, repeat):
    t = timeit.Timer(fn)
    n, _ = t.autorange()
    n = max(1, int(n * 0.2 / max(t.timeit(n), 1e-9)))
    return min(t.repeat(repeat=repeat, number=n)) / n * 1e9


def signal(n, dt, seed):
    rng = np.random.default_rng(seed)
    if np.issubdtype(dt, np.complexfloating):
        v = (rng.standard_normal(n) + 1j * rng.standard_normal(n)) / np.sqrt(2)
    else:
        v = rng.standard_normal(n)
    return v.astype(dt)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", default="quick")
    ap.add_argument("--repeat", type=int, default=5)
    ap.add_argument("--type", default="f32r,f32c,f64r,f64c")
    a = ap.parse_args()
    print(f"# scipy {scipy.__version__} numpy {np.__version__} python {sys.version.split()[0]}", file=sys.stderr)
    print("type,kind,nx,ny,first_lag,lags,scipy_auto_ns,scipy_fft_ns,numpy_ns")
    for typ in a.type.split(","):
        dt = DT[typ]
        for kind, nx, ny, first, count in cases(a.set == "full"):
            x = signal(nx, dt, 11)
            y = x if kind == "auto" else signal(ny, dt, 23)
            if kind in ("full", "auto"):
                f_auto = lambda: ss.correlate(x, y, "full")
                f_fft = lambda: ss.correlate(x, y, "full", method="fft")
                f_np = lambda: np.correlate(x, y, "full")
            elif kind == "maxlag":
                lo = (ny - 1) - (-first)
                hi = lo + count
                f_auto = lambda: ss.correlate(x, y, "full")[lo:hi]
                f_fft = lambda: ss.correlate(x, y, "full", method="fft")[lo:hi]
                f_np = lambda: np.correlate(x, y, "full")[lo:hi]
            else:
                f_auto = lambda: ss.correlate(x, y, "valid")
                f_fft = lambda: ss.correlate(x, y, "valid", method="fft")
                f_np = lambda: np.correlate(x, y, "valid")
            products = nx * ny
            t_auto = best_ns(f_auto, a.repeat) if products <= (1 << 34) else float("nan")
            t_fft = best_ns(f_fft, a.repeat)
            t_np = best_ns(f_np, a.repeat) if products <= (1 << 31) else float("nan")
            print(f"{typ},{kind},{nx},{ny},{first},{count},{t_auto:.1f},{t_fft:.1f},{t_np:.1f}", flush=True)


if __name__ == "__main__":
    main()
