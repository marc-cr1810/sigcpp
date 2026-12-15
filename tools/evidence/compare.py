#!/usr/bin/env python3
# compare.py <dir> <base> <new> : per mode, how the new version's output differs from the base version's.
import sys, os, struct, math
d, base, new = sys.argv[1:4]
INT8 = {'qam64_llr8', 'qam16_llr8'}
BYTES = {'qam64_hard', 'qam16_hard'}
modes = sorted({f.rsplit('.', 1)[0] for f in os.listdir(d) if f.endswith('.' + base)})
print(f"{'mode':16s} {'values':>8s}  {'identical':>9s}  {'differ':>7s}  max |diff| / rms(base)")
for m in modes:
    a = open(f"{d}/{m}.{base}", 'rb').read(); b = open(f"{d}/{m}.{new}", 'rb').read()
    if m in BYTES or m in INT8:
        fa = list(struct.unpack(f'{len(a)}b', a)) if m in INT8 else list(a)
        fb = list(struct.unpack(f'{len(b)}b', b)) if m in INT8 else list(b)
        nd = sum(x != y for x, y in zip(fa, fb))
        md = max((abs(x - y) for x, y in zip(fa, fb)), default=0)
        print(f"{m:16s} {len(fa):8d}  {'yes' if a == b else 'no':>9s}  {nd:7d}  max |diff| {md} (integer units)")
        continue
    # The fftd_ modes write complex<double>; the rest write floats.
    t, w = ('d', 8) if m.startswith('fftd_') else ('f', 4)
    n = len(a) // w
    fa = struct.unpack(f'{n}{t}', a[:w*n]); fb = struct.unpack(f'{n}{t}', b[:w*n])
    nd = sum(1 for x, y in zip(fa, fb) if struct.pack(t, x) != struct.pack(t, y))
    rms = math.sqrt(sum(x*x for x in fa if math.isfinite(x)) / max(n, 1)) or 1.0
    md = max((abs(x - y) for x, y in zip(fa, fb) if math.isfinite(x) and math.isfinite(y)), default=0.0)
    print(f"{m:16s} {n:8d}  {'yes' if a == b else 'no':>9s}  {nd:7d}  {md/rms:.2e}")
