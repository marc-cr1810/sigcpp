#!/usr/bin/env python3
"""Summarise sigcpp-xcorr-vs-ref --csv output (and xcorr_scipy.py's, if given).

    tools/xcorr_report.py cmp.csv [scipy.csv]

For each case, "speedup" is the fastest reference's time over sigcpp's: the
better of FFTW (its best layout, as sigcpp-xcorr-vs-ref plans it), pocketfft
and, where it applies, liquid-dsp. SciPy and NumPy are reported apart, since
their times include the Python call. Prints Markdown: a summary per type and
kind, then every case where sigcpp is not ahead, and the error columns.
"""
import csv
import math
import sys
from collections import defaultdict


def num(v):
    try:
        f = float(v)
        return f if f > 0 and math.isfinite(f) else None
    except (TypeError, ValueError):
        return None


def gmean(v):
    return math.exp(sum(math.log(x) for x in v) / len(v)) if v else float("nan")


def main():
    rows = list(csv.DictReader(open(sys.argv[1])))
    scipy = {}
    if len(sys.argv) > 2:
        for r in csv.DictReader(open(sys.argv[2])):
            scipy[(r["type"], r["kind"], r["nx"], r["ny"], r["first_lag"], r["lags"])] = r

    groups = defaultdict(list)
    worst = []
    err_max = defaultdict(float)
    fw_err_max = defaultdict(float)
    for r in rows:
        sig = num(r["sig_ns"])
        refs = {"FFTW": num(r["fftw_ns"]), "pocketfft": num(r["pocket_ns"]), "liquid": num(r.get("liquid_ns"))}
        refs = {k: v for k, v in refs.items() if v}
        best_name, best = min(refs.items(), key=lambda kv: kv[1])
        sp = best / sig
        key = (r["type"], r["kind"], r["nx"], r["ny"], r["first_lag"], r["lags"])
        s = scipy.get(key)
        sc = None
        if s:
            cand = [num(s["scipy_auto_ns"]), num(s["scipy_fft_ns"]), num(s["numpy_ns"])]
            cand = [c for c in cand if c]
            sc = min(cand) / sig if cand else None
        groups[(r["type"], r["kind"])].append((sp, sc))
        err_max[r["type"]] = max(err_max[r["type"]], float(r["err"]))
        fw_err_max[r["type"]] = max(fw_err_max[r["type"]], float(r["fftw_err"]))
        if sp < 1.0:
            worst.append((sp, r, best_name, best))

    print("| type | kind | cases | speedup vs best C/C++ ref: geomean | min | max | vs best of SciPy/NumPy: geomean | min |")
    print("|---|---|---|---|---|---|---|---|")
    for (t, k), v in groups.items():
        sps = [a for a, _ in v]
        scs = [b for _, b in v if b]
        sc = f"{gmean(scs):.1f}x | {min(scs):.1f}x" if scs else "- | -"
        print(f"| {t} | {k} | {len(v)} | {gmean(sps):.2f}x | {min(sps):.2f}x | {max(sps):.2f}x | {sc} |")
    print()
    print(f"Cases where sigcpp is slower than the best reference: {len(worst)} of {len(rows)}")
    if worst:
        print()
        print("| type | kind | nx | ny | lags | sigcpp method | sigcpp ns | best ref | ref ns | speedup |")
        print("|---|---|---|---|---|---|---|---|---|---|")
        for sp, r, name, best in sorted(worst, key=lambda w: w[0]):
            m = r["sig_method"] + (f" {r['sig_fft']}" if r["sig_method"] != "direct" else "")
            print(f"| {r['type']} | {r['kind']} | {r['nx']} | {r['ny']} | {r['lags']} | {m} | "
                  f"{float(r['sig_ns']):.0f} | {name} | {best:.0f} | {sp:.2f}x |")
    print()
    print("Largest error against the reference, relative to the output's peak, sigcpp (FFTW): " +
          ", ".join(f"{t} {e:.2g} ({fw_err_max[t]:.2g})" for t, e in err_max.items()))


if __name__ == "__main__":
    main()
