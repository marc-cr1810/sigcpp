#!/usr/bin/env python3
# analyze.py <raw file> <v_old> <v_mid> <v_new> [--md]
# Per mode and version: each round's median over its batches, then the median of
# those over rounds, with the lowest and highest round as the spread. A speedup
# is median(old) / median(new); its range takes the worst and best rounds
# against each other, and a range that includes 1.00 is reported as no change.
import sys, statistics as st
from collections import defaultdict
raw, vo, vm, vn = sys.argv[1:5]
md = '--md' in sys.argv
per = defaultdict(lambda: defaultdict(list))
order = []
for line in open(raw):
    p = line.split()
    if len(p) < 4: continue
    r, v, m, xs = p[0], p[1], p[2], [float(x) for x in p[3:]]
    if m not in order: order.append(m)
    per[m][v].append(st.median(xs))
def summ(xs): return st.median(xs), min(xs), max(xs)
def sp(m, a, b):
    if not per[m][a] or not per[m][b]: return '-'
    ma, la, ha = summ(per[m][a]); mb, lb, hb = summ(per[m][b])
    s, lo, hi = ma / mb, la / hb, ha / lb
    tag = '' if (lo > 1.0 or hi < 1.0) else ' (no change)'
    return f"{s:.2f}x [{lo:.2f}-{hi:.2f}]{tag}"
hdr = ['mode', f'{vo} ns/item', f'{vm} ns/item', f'{vn} ns/item', f'spread {vn}', f'{vm}->{vn}', f'{vo}->{vn}', 'rounds']
rows = []
for m in order:
    c = [m]
    for v in (vo, vm, vn):
        c.append(f"{summ(per[m][v])[0]:.3f}" if per[m][v] else '-')
    a, lo, hi = summ(per[m][vn]); c.append(f"±{100*max(hi-a, a-lo)/a:.1f}%")
    c += [sp(m, vm, vn), sp(m, vo, vn), str(len(per[m][vn]))]
    rows.append(c)
if md:
    print('| ' + ' | '.join(hdr) + ' |'); print('|' + '---|' * len(hdr))
    for c in rows: print('| ' + ' | '.join(c) + ' |')
else:
    w = [max(len(h), *(len(r[i]) for r in rows)) for i, h in enumerate(hdr)]
    print('  '.join(h.ljust(w[i]) for i, h in enumerate(hdr)))
    for c in rows: print('  '.join(x.ljust(w[i]) for i, x in enumerate(c)))
