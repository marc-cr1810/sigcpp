#!/usr/bin/env python3
# survey_parse.py <survey output> [MHz] [--md]: per-item counts from survey.sh lines.
import sys
mhz = float(sys.argv[2]) if len(sys.argv) > 2 and not sys.argv[2].startswith('-') else 2016.0
md = '--md' in sys.argv
rows = []
for line in open(sys.argv[1]):
    if '|' not in line: continue
    head, a, z = line.split('|')
    m, items = head.split()[0], float(head.split()[1])
    try:
        av = [float(x) for x in a.split()]; zv = [float(x) for x in z.split()]
    except ValueError:
        continue
    # Totals minus the zero-call run; a count that small can come out a hair
    # below zero from run-to-run noise, and is shown as 0.
    cyc, ins, l1r, l2r, brm, l1a = [max(0.0, (x - y) / items) for x, y in zip(av, zv)]
    ipc = ins / cyc if cyc else 0
    rows.append((m, cyc, ins, ipc, l1r, l2r, brm, l1a))
hdr = ['mode', 'cycles/item', 'instr/item', 'IPC', 'L1D refill/item', 'L2 refill/item', 'mispredicts/item', 'L1D access/item', 'M items/s at %.0f MHz' % mhz]
fmt = lambda r: [r[0], f"{r[1]:.2f}", f"{r[2]:.2f}", f"{r[3]:.2f}", f"{r[4]:.3f}", f"{r[5]:.3f}", f"{r[6]:.3f}", f"{r[7]:.2f}", f"{mhz / r[1]:.1f}" if r[1] else '-']
if md:
    print('| ' + ' | '.join(hdr) + ' |'); print('|' + '---|' * len(hdr))
    for r in rows: print('| ' + ' | '.join(fmt(r)) + ' |')
else:
    print('  '.join(hdr))
    for r in rows: print('  '.join(fmt(r)))
