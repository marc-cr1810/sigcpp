#!/usr/bin/env python3
"""Fit xcorr_plan_t's time model to `sigcpp-xcorr-vs-ref --tune` output.

    tools/xcorr_fit.py TUNE.csv [TUNE.csv ...]

For each sample type the direct sums are fitted as
    t = mac_ns * lane_macs + edge_ns * edge_macs + lag_ns * lags + call_ns
and the FFT method, run with `transforms` transforms of nc complex points
(nc = fft_n / 2 for real input), as
    t = transforms * ((fft_ns + big * fft_big_ns) * nc log2 nc + point_ns * nc + transform_ns)
where big is 1 once a transform's data passes big_bytes (the power of two
from 16 KiB to 4 MiB that fits best), by least squares on
relative error, coefficients kept non-negative. edge_ns, often too small a
share of any point's time to fit, is floored at mac_ns: a product summed
alone costs at least what one vector lane's does. It then
prints the coefficients, how well each model predicts, and how the plan that
picks the method from the fitted models compares with the faster method at
each point (regret = time of the pick / time of the faster), next to what the
binary that produced the file picked (auto_regret).
"""
import csv
import math
import sys

import numpy as np


def nnls_rel(a, t):
    """Non-negative least squares on relative error: minimise |(A c - t) / t|."""
    a = np.asarray(a, dtype=float)
    t = np.asarray(t, dtype=float)
    w = 1.0 / t
    aw = a * w[:, None]
    bw = np.ones_like(t)
    # Small active-set NNLS (Lawson-Hanson) to avoid needing SciPy.
    n = aw.shape[1]
    active = list(range(n))
    while True:
        c = np.zeros(n)
        if active:
            sol, *_ = np.linalg.lstsq(aw[:, active], bw, rcond=None)
            c[active] = sol
        neg = [i for i in active if c[i] < 0]
        if not neg:
            return c
        active.remove(min(neg, key=lambda i: c[i]))


def main():
    rows = []
    for path in sys.argv[1:]:
        with open(path) as f:
            rows += list(csv.DictReader(f))
    for typ in ("f32r", "f32c", "f64r", "f64c"):
        r = [x for x in rows if x["type"] == typ]
        if not r:
            continue
        cplx = typ.endswith("c")
        macs = np.array([float(x["lane_macs"]) for x in r])
        edge = np.array([float(x["edge_macs"]) for x in r])
        lags = np.array([float(x["lags"]) for x in r])
        td = np.array([float(x["direct_ns"]) for x in r])
        tf = np.array([float(x["fft_ns"]) for x in r])
        nc = np.array([float(x["fft_n"]) / (1 if cplx else 2) for x in r])
        tr = np.array([float(x["transforms"]) for x in r])
        esize = 8 if typ.startswith("f32") else 16
        ad = np.stack([macs, lags, np.ones_like(macs), edge], axis=1)
        nl = tr * nc * np.log2(np.maximum(nc, 2))
        cd = nnls_rel(ad, td)
        cd[3] = max(cd[3], cd[0])
        best = None
        for lb in range(14, 23):
            big = (nc * esize > (1 << lb)).astype(float)
            af_try = np.stack([nl, tr * nc, tr, big * nl], axis=1)
            cf_try = nnls_rel(af_try, tf)
            err = float(np.sum(((af_try @ cf_try) / tf - 1) ** 2))
            if best is None or err < best[0]:
                best = (err, lb, af_try, cf_try)
        _, big_lb, af, cf = best
        pd = ad @ cd
        pf = af @ cf
        ed = np.abs(pd / td - 1)
        ef = np.abs(pf / tf - 1)
        pick_direct = pd < pf
        t_pick = np.where(pick_direct, td, tf)
        regret = t_pick / np.minimum(td, tf)
        auto = np.array([float(x["auto_regret"]) for x in r])
        print(f"{typ}: mac_ns={cd[0]:.4g} lag_ns={cd[1]:.4g} call_ns={cd[2]:.4g} edge_ns={cd[3]:.4g} "
              f"fft_ns={cf[0]:.4g} point_ns={cf[1]:.4g} transform_ns={cf[2]:.4g} fft_big_ns={cf[3]:.4g} big_bytes={1 << big_lb}")
        print(f"  model error: direct median {np.median(ed):.1%} max {ed.max():.1%}; "
              f"fft median {np.median(ef):.1%} max {ef.max():.1%}")
        print(f"  fitted pick: median regret {np.median(regret):.3f}, worst {regret.max():.3f}, "
              f">5% at {int((regret > 1.05).sum())}/{len(r)}; "
              f"binary's pick: worst {auto.max():.3f}, >5% at {int((auto > 1.05).sum())}/{len(r)}")
        worst = np.argsort(-regret)[:4]
        for i in worst:
            if regret[i] > 1.02:
                x = r[i]
                print(f"    {x['kind']} nx={x['nx']} ny={x['ny']} lags={x['lags']}: direct {td[i]:.0f} ns, "
                      f"fft {tf[i]:.0f} ns, picks {'direct' if pick_direct[i] else 'fft'} ({regret[i]:.2f})")
        print(f"  C++: {{.mac_ns = {cd[0]:.4g}, .lag_ns = {cd[1]:.4g}, .call_ns = {cd[2]:.4g}, "
              f".fft_ns = {cf[0]:.4g}, .point_ns = {cf[1]:.4g}, .transform_ns = {cf[2]:.4g}, "
              f".edge_ns = {cd[3]:.4g}, .fft_big_ns = {cf[3]:.4g}, .big_bytes = {1 << big_lb}}}")


if __name__ == "__main__":
    main()
