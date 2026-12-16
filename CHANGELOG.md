# Changelog

Versioning follows [semver](https://semver.org) from 1.0. Before 1.0, a minor
release (0.x.0) may break source compatibility, and every break is listed here
with what to change; a patch release (0.x.y) never breaks it. The version is set
in one place, `include/sig/core/version.hpp`, and is available to code as
`sig::VERSION`.

Areas marked *evolving* in [docs/stability.md](docs/stability.md) may change in
any minor release; the rest change only when something here says so.

## 0.2.0 — unreleased

The release that makes the library consistent with itself. Every break below
is a compile error at the old call site, not a silent change of meaning.

### Breaking

- **One stream contract.** Blocks that change the rate or work in whole groups
  return `sig::io_count_t {consumed, produced}`: FIR and CIC decimators and
  interpolators, resamplers, timing loops, the PFB channelizer and synthesizer,
  and pipes. It replaces `resample_count_t`, `timing_count_t` and `pipe_io_t`,
  and decimators and interpolators, which returned only a count. Use
  `.produced` where a count was used.
- **One validation policy.** `configure()` on `pll_t`, `costas_loop_t`,
  `agc_t`, both timing loops, the scramblers and `mirrored_delay_t` returns
  `result_t<void>` and rejects settings it cannot honour instead of clamping
  them.
- **Cycles/sample everywhere.** PLL and Costas frequency limits are set with
  `set_frequency_limit()` in cycles/sample and seeded with
  `set_normalized_frequency()`; `reset()` takes only a phase.
- **Named settings instead of bare booleans.** `log_map_e` (turbo decoding,
  soft demapping), `batch_e` (turbo and LDPC decoders), `combine_e` (rate
  dematching), `interleave_dir_e` (convolutional interleaver), `tap_gain_e`
  (FIR design, FIR and polyphase interpolators) and `freq_order_e`
  (`fft_freqs`). `decode(llrs, out, 8, true)` becomes
  `decode(llrs, out, 8, sig::log_map_e::exact)`.
- `viterbi_decoder_t::decode_soft` and `decode_soft_f32` are both `decode`,
  overloaded on the LLR type.
- `nco_t::generate` returns the number of samples written.
- `agc_t`'s settings constructor requires the target level.
- `additive_scrambler_t::ccsds()` takes no seed: CCSDS fixes the starting
  state.
- **Constructors with bad settings fail visibly.** A constructor that takes
  settings still cannot return `configure()`'s error, but it no longer drops
  it: in a `constexpr` or `constinit` object the settings stop compilation, and
  in a build with assertions (no `NDEBUG`) they assert. Release builds behave
  as before (the block reports `valid() == false`). Code that built a block
  from untrusted settings through its constructor and then checked `valid()`
  should use `sig::create` instead. The FM blocks' `from_hz()` behaves the same
  way; `configure_hz()` is new, so `sig::create<&fm_demodulator_t<>::configure_hz>`
  returns the error.
- `additive_scrambler_t::prbs15()` and `prbs23()` produce ITU-T O.150's
  patterns, which O.150 sends inverted (longest run: 15 or 23 zeros). They
  produced the uninverted generator output before; pass
  `sig::prbs_output_e::direct` for that.
- Pipes size their tiles themselves. `DEFAULT_PIPE_TILE_SAMPLES` is now
  `PIPE_TILE_AUTO` (0) rather than 512, so a chain's `TILE_SAMPLES` is 0
  unless built with `make_pipeline<N>()`; `tile_samples<InT>()` gives the size
  in use. Output is unchanged; only speed and stack use differ.

### Added

- `sig::create<T>(args...)` and `sig::create<&T::configure_x>(args...)`:
  checked construction that returns the block only if it configured.
- `sig::prbs_output_e` and an optional last argument to
  `additive_scrambler_t`'s constructor and `configure()`: a PRBS used as
  generated or inverted.
- Clang is supported: the whole suite builds without warnings and passes on
  every x86 target with Clang 21 and libstdc++, and CI checks it.
- clangd works on the tree: a `.clangd` points it at the release build's
  `compile_commands.json` and strips GCC's module-scanning flags, which the
  build no longer adds (`CMAKE_CXX_SCAN_FOR_MODULES OFF`; the library has no
  modules). With a GCC whose own directory lacks libstdc++ headers, point
  clangd at the system driver: `--query-driver=/usr/bin/c++,/usr/bin/*g++*`.
- Double-precision FFTs run on each target's vector kernels, as float does:
  the decimation-in-time and Stockham stages, and the short kernels to 60
  points (two complex values per register on AVX2 and AVX-512, one on SSE4.1
  and NEON). They ran in portable scalar code before, at 0.1-0.3x FFTW's
  speed from 64 points up; most lengths are now at 0.85-1.1x, and short ones
  1.5-3x ahead.
- `tools/check_target_symbols.sh`: fails the build check if any function is
  defined in more than one per-ISA object (see Fixed). CI runs it on GCC,
  Clang and AArch64 builds.
- `fft_plan_t::staged_scratch_size()`. A transform into an output that is not
  64-byte aligned runs in aligned scratch and copies out once, recovering part
  of the 15-40% such outputs cost.
- `fast_convolver_t` follows `fir_t`'s contract and composes in pipes.
- `pfb_synthesizer_t::process`.
- Real-float SIMD resampler kernel; dispatch tables filled by name.
- Golden vectors in `tests/vectors/`, checked by `make test` with no reference
  library installed: turbofec's turbo encoder on all 188 LTE block sizes, its
  rate matcher from heavy puncturing to repetition at every redundancy
  version, and noisy frames its decoder recovers. Regenerate them with
  `sigcpp-gen-vectors`.
- `sig::VERSION` and `SIG_VERSION_MAJOR/MINOR/PATCH` in
  `<sig/core/version.hpp>`; the shared library's SONAME carries the minor
  version while the major is 0.
- Pipe tiles sized from a stack budget, `SIG_PIPE_TILE_STACK_BYTES` (64 KB
  hosted, 16 KB freestanding), and no longer cleared on every call: the
  benchmark receiver goes from 512- to 2048-sample tiles, and the pipe from
  8-20% behind calling the blocks yourself to level with it.
- Pipe bursts: `chain.flush<InT>(out)` feeds zeros until the response to the
  last real input is out (`flush_length()` of them, resumable), and
  `chain.preroll(history)` settles a chain on samples it then discards.
- Buffered pipes: `(a | b | c).buffered<InT>()` keeps the tiles between
  `process()` calls, so every stage, the first included, runs on full tiles
  whatever size the calls are. Fed 64 samples a call, the benchmark receiver
  runs 2.5x faster than calling the blocks yourself (and than a plain pipe),
  the transmitter 2.3x and the FM receiver 1.9x; at 1024 and up, all are level.
  It costs latency (up to a tile per boundary, `held()` reports it), the tiles
  in the object rather than on the stack, and bursty output (`max_burst(n)`
  sizes `out`). Positions, `flush()`, `preroll()` and profiling work as on a
  plain pipe.
- Pipe fan-out: `tee_stage(branch, sink)` passes its input through and also
  feeds it to another stage or chain, whose output goes to `sink`.
- Pipe profiling: `chain.process(in, out, profile)` counts each stage's calls,
  samples and time; without a profile the call compiles as before.
- Pipe diagnostics: composing a non-stage with `|` fails at the `|` with a
  message saying what a stage needs, and a call whose stages do not fit names
  the first stage that cannot take its input
  (`sig::stage_cannot_take_input<Stage, In>`). The pipelines guide has a
  "Writing a stage" section.
- Flowgraph: idle workers sleep until a node makes progress instead of
  polling every 25 us (sources still poll, every 50 us). An idle-heavy
  ten-node graph used 61% less CPU. `run_threaded(n)` and `start(n)` run the
  graph on a pool of `n` workers.
- FFT, odd and twice-odd lengths: the Stockham path vectorizes every stage
  on every target, NEON included, with one shared kernel, and runs pairs of
  3s as one radix-9 stage. From 30 points up 1.4-3.2x faster than before,
  and from 45 points up 1.1-2.3x faster than FFTW (1183: 8.7 to 2.7 us).
- FFT, lengths with a prime factor from 17 to 97: each such prime runs as
  one stage of a runtime-radix butterfly in the decimation-in-time or
  Stockham path, instead of the whole length going to Bluestein. 1.3-5.4x
  faster than before, and 2.1-4.6x faster than FFTW (4352 = 17 * 256: 49 to
  9.2 us). Lengths below four times the prime, and primes above 97, stay on
  Bluestein, which is faster there (17, 19, 34 and 38 now have short
  kernels, below).
- FFT, short lengths: most lengths to 60 run a straight-line kernel of their
  own, generated at compile time with every twiddle a constant and every
  value in a register, two complex values per register on AVX2, AVX-512 and
  NEON (`sig/fft/fft_small.hpp`). Float on AVX2 from 2 to 22 points:
  1.75-4.8x faster than before and 1.3-2.8x faster than FFTW (8 points: 22
  to 7 ns). From 2 to 64 points the slowest length against FFTW is now at
  0.89x, where it was at 0.40x (39 points). Double, in scalar kernels for 2 to 24 points: 1.3-8.4x faster.
  The plan's own per-call cost fell from about 9 to 4 ns, and it now calls
  the kernel it looked up for as long as the active target is unchanged
  (`sig::simd::arch_epoch()`): 2 points take about 7 cycles, 16 points 29.
- FFT, 64 to 768 points: lengths that split as N1 * N2 with both from 4 to 19
  or 23 run as two passes of codelets, FFTW's structure for these lengths: an
  N1-point codelet down each column with the twiddles, then an N2-point one
  along each row, every value in a register from load to store and one
  transform per vector lane (`src/simd/fft_twopass_simd.hpp`). Seventeen
  common splits (64, 72, 80, 96, 120, 128, 144, 160, 192, 240, 256, 320, 384,
  400, 512, 640, 768) are compiled with both lengths fixed, five of them with
  20-, 32- or 64-point codelets. Against the paths they replace: float
  1.05-2.5x (77: 2.5x, 384: 1.20x), double 1.1-2.1x (384: 1.43x, 768:
  1.26x). Against FFTW, 0.89-2.3x in float and 0.88-1.3x in double, where
  these lengths were at 0.65-0.96x. Seven float lengths (104 to 252) stay on
  decimation in time, which measured faster there.
- FFT, lengths up to 100 with a prime factor above 13 and no such split
  (primes 23 to 97, 3 * 17, 3 * 19, and in double twice a prime from 23):
  a direct DFT, the inputs paired as x_j +- x_(N-j) and every output computed
  at once as a matrix-vector product on full vectors
  (`src/simd/fft_direct_simd.hpp`). Against Bluestein and the prime-radix
  stage it replaces, double 1.2-4.1x and float 1.03-2.2x faster; against
  FFTW, 1.2-3x ahead (23 in double: 0.47x to 1.83x).
- The codelets fold each multiplication by -i into the add that follows it
  where the target has FMA (a swap and one `addsub` or `fmsubadd`, against a
  swap, a sign flip and an add): 3-11% fewer cycles for 128- to 256-point
  two-pass transforms.
- Soft demapping to 8-bit LLRs (`demodulate_llr8`): the PSK and QAM demappers
  demap 64 symbols at a time to float LLRs, then quantize them in one loop,
  and choose Max-Log or Log-MAP at compile time. `llr8_t::quantize` clamps on
  the magnitude's bit pattern instead of comparing floats: with float compares
  GCC branched on saturation (two mispredictions per 64-QAM symbol, found with
  `perf`) and, under its default `-ftrapping-math`, would not vectorize a loop
  of them. Cycles per symbol at `-march=native`: QPSK 50 to 1.8, 16-QAM 78 to
  7.9, 64-QAM 134 to 16; at plain `-O3`, 2.8-12x faster. 64-QAM is now 24x
  faster than liquid-dsp, where it was 2.3x. The output is bit for bit the
- FFT planning follows the target. Rules measured on AVX2 alone now apply per
  target, checked at every length to 1024 with `sigcpp-tune-headroom`, which
  times every route the plan could take against the one it takes. On a
  Cortex-A53 the plan's route is within 5% of the fastest at 97% of lengths in
  both precisions (was 89% and 92%), and none is more than 25% off (was 21).
  - Double-precision two-pass splits that lose on NEON are skipped: 512 runs
    1.38x faster (30.7 to 22.2 us at 1 GHz), 768 1.33x, 640 1.18x.
  - Four times an odd number runs as Stockham stages on NEON: 1.04-1.15x
    (396 in float: 12.1 to 11.1 us).
  - The float lengths whose split AVX2 skips keep it on SSE4.1 and NEON:
    1.09-1.47x.
  - A direct DFT where the target has no short kernel (19, 34 and 38 on
    SSE4.1 and in double on NEON: 1.4-2.7x), at even lengths on NEON
    (1.36-1.57x), and no longer where Bluestein is faster (x86 float from 71;
    the scalar target from 37 in float and at composites in double).
  same, but a NaN LLR now quantizes to 0, an erasure, where the conversion
  was undefined.
- CRC-32C (`crc32c_t`) on x86: three interleaved `crc32` streams, merged with
  shift tables built at compile time, hide the instruction's 3-cycle latency
  (found with `perf`: one dependency chain, IPC 0.88). 2.4-2.8x faster from
  4 KB (0.375 to 0.136 cycles a byte), 1.7x on 1500-byte packets and 2.1x at
  384 bytes; shorter inputs are unchanged.
- AArch64, measured on a Cortex-A53 at 2.016 GHz (an Arduino UNO Q, the
  in-order core of the deployed ARM boards); [docs/benchmarks.md](docs/benchmarks.md#4-cortex-a53-arduino-uno-q)
  has the whole comparison:
  - Block FIR (`fir_block`, and through it the FIR filters, decimators,
    interpolators and the PFB channelizer): eight outputs per pass for unit
    stride, four otherwise, with four independent accumulators and `fmla` by
    lane, where the generic loop ran one load-bound chain. 2.2-2.8x faster
    (129 taps: 18.7 to 8.3 ms per 65536 samples, from 0.92x liquid-dsp to
    2.07x); decimator x4 1.9x, interpolator x4 2.1x, channelizer 1.3x.
  - CRC-32 and CRC-32C use the `crc32` instructions when the CPU has them
    (`HWCAP_CRC32`), three streams interleaved and merged with the same shift
    tables as x86 (now shared, `scalar::CRC32_SHIFT`). 20x faster: 4.5 GB/s,
    97x liquid-dsp.
  - int16 turbo decoding, 16 frames or 16 windows (`decode_batch`): a NEON
    kernel holding the state metrics in registers and prefetching the alpha
    rows ahead, bit-exact with the other targets. K = 6144: 16 frames 1.04 to
    2.00 Mb/s, 16 windows 2.06 to 3.41 Mb/s, against turbofec's 1.55 Mb/s
    (built through sse2neon), which was ahead of the 16-frame decoder before.
  - Float max-log turbo decoding of one frame: the recursions in NEON, the
    eight states as even and odd halves so a step is two max operations and
    a pair of permutes. 1.34x faster (K = 6144: 0.91 to 1.22 Mb/s), with the
    same error rates. Exact log-map still runs in scalar code there.
  - FM modulator: a NEON phase accumulator and sine/cosine, two chains of
    four samples interleaved, bit for bit the scalar output. 1.9x faster
    (1134 to 604 us per 65536 samples), from 0.69x liquid-dsp to 1.30x.
  - Power-of-two FFT tables: each twiddle stored once as (cos, sin) instead
    of as duplicated cosine and sine rows, half the size
    (`fft_dit::TW_COMPACT`, AArch64 only). The full table had crowded the
    data out of L2: at 16384 points L2 refills fell from 1718 to 599 per
    transform. 1.18x faster at 16384 and 1.29x at 65536, and no length
    slower; both are now ahead of FFTW's `FFTW_ESTIMATE` plans, by 1.04-1.15x
    and 1.10-1.26x across runs, where they were at 0.88x and 0.93x. x86
    keeps the full rows, where the compact ones were 7% slower at 1024
    points.
  - Viterbi with 64 states and a code whose generators tap both ends of the
    register (K = 7: 802.11, LTE, DVB): the whole recursion with the metrics
    in eight registers, the interleave a zip instead of a store and reload,
    each step's 64 decisions packed by `trn1` and pairwise adds instead of
    eight `addv`, and at rates 1/2 and 1/3 the branch-metric tables built
    eight steps at a time ahead of the recursion. Bit-exact with the other
    targets. 2048 bits: 205 to 99 us, from 0.97x turbofec to 2.02x. The
    other trellises pack their decisions the same way.
  - Real-valued block FIR (`fir_t<float, float>`): sixteen outputs a pass at
    unit stride and four with a decimator's stride, `fmla` by lane, where
    each output was a dot product of its own with a horizontal sum. 4.7x
    faster at 17 taps, 3.4x at 33, 2.7x at 65.
- FFT splits: 512 points runs as two passes of 16 and 32 points instead of 8
  and 64, and 240 as 12 and 20 instead of 15 and 16. On the Cortex-A53, where
  the 64-point codelet spills, 512 goes from 6.87 to 5.70 us (0.86x FFTW's
  `FFTW_ESTIMATE` plans to 1.03x) and 240 from 2.72 to 2.45 us (0.88x to
  0.98x). On x86, 240 is 3-4% faster in float and 10% in double; 512 is 7%
  faster on SSE4.1, level on AVX2 in float and 2% slower in double.
- QPSK, QAM and DPSK modulation (`modulate_bits`): each symbol's bits are
  read in one load and packed by one multiply, four symbols a pass with every
  lookup before any store. The old loop's chain of shifts, a table load
  waiting on it and a store waiting on that cost 15 cycles a QPSK symbol and
  22 a 64-QAM one on the A53. A53: QPSK 1.75x faster, 64-QAM 2.2x, 16-QAM
  level; x86 (AVX2): QPSK 1.2x, 16-QAM 1.8x, 64-QAM 2.1x. Same output.
- GMSK/GFSK modulation in float (`gfsk_modulator_t<float>`): a block at a
  time, the Gaussian pulse through the block FIR and the phase through the FM
  modulator's kernel on a 32-bit turn count, instead of a FIR step, a float
  phase wrap and a sine/cosine per sample. 4.3x faster on the A53 (1.24x
  liquid-dsp to 5.41x) and 2.4x on x86 (0.94x to 2.0x). The output moves by
  rounding: it stays within 3e-5 of the double-precision modulator, as
  before. Double precision is unchanged.
- FFT odd-radix butterflies (radix 3 to 13, every target): written as folds
  over compile-time indices instead of loops. GCC had left the radix-11 and
  -13 loops rolled, computing each constant's index (k u mod P) and loading
  the constant at run time, one chain through all the outputs. Cortex-A53:
  1183 points 39.9 to 24.8 us (0.87x FFTW's `FFTW_ESTIMATE` plans to 1.42x),
  2197 1.7x, other lengths with a factor of 11 or 13 1.2-1.3x. x86: 1183
  1.6x and 2197 1.9x on SSE4.1, 1.1-1.4x in scalar code, level on AVX2.
- FFT radix 9: two factors of 3 run as one stage (a 3 x 3 butterfly) in the
  decimation-in-time and Stockham kernels. On NEON the radix-3 and radix-5
  stages also take two vectors of columns a pass. Cortex-A53: 2016 points
  47.3 to 40.0 us (0.83x FFTW to level), 900 to 6300 points with a factor of 9
  1.15-1.25x; x86: 1.0-1.1x.
- Exact Log-MAP turbo decoding as the normalized MAP recursion: the trellis
  run on probabilities instead of their logarithms, where max* is an addition,
  so the only exponentials are two a step, which depend on the inputs alone,
  and the only logarithm is one a bit, the extrinsic's. The extrinsic is
  formed without the systematic weight, so huge and infinite LLRs keep it.
  - `decode_batch(..., log_map_e::exact)`, every target (the shared batch
    kernel): K = 6144, 16 frames, 0.5 dB, AVX2 0.23 to 15.1 Mb/s (65x), SSE4.1
    24x, scalar 21x, A53 0.038 to 0.37 Mb/s (10x). It called `log1p` and `exp`
    for every lane of every max*. Every decoded bit is the same over 400
    frames at K = 1408 and two SNRs, and the same on every target.
  - `decode(..., log_map_e::exact)` on NEON, where it ran in scalar code: a
    new kernel, K = 6144 0.02-0.04 to 0.70 Mb/s on the Cortex-A53 (17-30x, 58%
    of the max-log decoder's speed), with the scalar decoder's bit and frame
    errors over 200 frames and the same BER and BLER in `sigcpp-bench-ref`. On
    the A53 it is faster than the batch kernel, the other way round from x86.
  - `decode(..., log_map_e::exact)` on x86. AVX2: a new kernel, the eight
    states in one register and the forward and backward recursions
    interleaved, half the frame each at a time, the extrinsic sums reduced
    eight bits at a time; it had put an exponential, a division and a
    logarithm on the recursion for every max*. K = 6144, 0.25-0.5 dB: 0.64-0.96
    to 7.1-7.2 Mb/s (7-11x, 1.2x the max-log decoder's time); K = 1408 8-10x.
    AVX-512 runs the same kernel and SSE4.1 the batch kernel on one lane, both
    in place of the scalar log-domain SISO: SSE4.1 K = 6144 9-11x. Every
    decoded bit is the log-domain decoder's over 300 frames at K = 1408 and
    6144, 0.25 and 0.5 dB; the soft outputs are within 1.1e-5 of the scalar
    SISO's. AVX-512 is built but was not run (no AVX-512 machine to hand).
  - A NaN input to the batch kernel and the x86 single-frame one (an infinite
    LLR added to its opposite) weighs as no evidence. It had poisoned the batch
    kernel's whole frame (every extrinsic 0).
- Float turbo batch decoding (`decode_batch`, every target): the state loops
  written out at compile time, the backward step's candidates, APP sums and
  new state metrics made in one pass, and the alpha rows the backward sweep
  reads in reverse prefetched. On NEON a batch runs as groups of 4 frames,
  whose metrics fit the registers, and max is `fmax`: the 8-frame kernel had
  spilled every state to the stack. Cortex-A53, 16 frames, 0.5 dB: max-log
  K = 1408 0.45 to 1.3 Mb/s (level with `decode`), K = 6144 0.45 to 0.75;
  exact K = 1408 0.50 to 0.92, K = 6144 0.37 to 0.59. x86 max-log: SSE4.1
  1.4x, scalar 1.2x, AVX2 1.05-1.08x. Every decoded bit is the same over 400
  frames at two SNRs, on the A53, AVX2 and scalar. At K = 6144 the A53 batch
  is still behind `decode` (1.22 Mb/s): 16 frames' inputs and outputs, 2 MB,
  outgrow its L2.
- Faster `biquad_sos_t::process`, QAM hard demodulation and
  `frame_correlator_t::find_best`, on every target (header code):
  - The IIR cascade keeps its state in registers for a whole block, runs a
    complex sample's I and Q as two vector lanes, and skews the sections so
    they overlap. Its output is bit for bit `step()`'s. Cortex-A53, 6th order:
    21.5 to 54 MS/s; x86 577 to 337 µs per 65536 samples.
  - `qam_modem_t::demodulate_hard` slices four rails at a time without
    branches, then writes each rail's bits from a table. Its output is bit
    for bit the same. A53: 16-QAM 1797 to 535 µs per 65536 symbols, 64-QAM
    1926 to 648; x86: 162 to 53 and 175 to 50.
  - `find_best` correlates long blocks by overlap-save FFT and keeps the
    window energy as a running sum. It reports the same detections as calling
    `step()` on every sample, with scores equal to rounding, and leaves the
    same state. A53, 63-sample preamble: 2.7 to 15.5 MS/s; x86 5.8x.
- 1024-point FFTs on x86 run as two passes of 16- and 64-point codelets
  instead of decimation in time: float 1.12x faster on AVX2 and 1.11x on
  SSE4.1, double 1.10x and 1.19x. Against FFTW (MEASURE) on AVX2 that is
  1.01-1.04x, was 0.95x. NEON keeps decimation in time, which the split lost
  to on a Cortex-A53 (float 6%, double 31%).
- Faster single-frame QC-LDPC decoding: each layer's check rows sit a whole
  number of vectors apart (802.11's z = 27 padded to 28 on ARM, 32 on x86),
  the extra rows unread, so the layer kernel no longer finishes 3 rows of
  every 27 in scalar code. Decoded bits and iteration counts are the same.
  802.11 N = 648, per iteration, all four rates: x86 AVX2 1.15-1.39x, SSE4.1
  1.2-1.47x, Cortex-A53 1.11-1.14x. The forced-scalar build does the extra
  rows too and is 6-10% slower.
- Faster rational resampling: `polyphase_resampler_t` works its output
  schedule out once at `configure` (which arm and how far the input moves,
  over one period of L outputs) and fills its blocks from that table, a
  whole number of periods at a time. Before, working the schedule out output
  by output was 38-45% of the time on x86. Output is bit for bit the same.
  x86, 16 taps: 3/2 1.42x, 2/3 1.32x, 160/147 1.30x; Cortex-A53 1.12-1.14x.
- Long power-of-two FFTs on ARM (float, from 32768 points) run in four
  steps: column transforms a block of 8 columns at a time, the twiddles,
  then row transforms, so the data passes through memory twice instead of
  once per radix stage. The block's columns are padded by a cache line, so
  that columns a power of two apart do not evict each other. Cortex-A53:
  65536 points from 102-104 or 118-122 ns a point (which of the two depended
  on the process) to 62-66, 262144 from 171 to 71-77, 1M from 166-175 to
  87-92. The output differs from the DIT path's by
  rounding; against a double transform its error is 1.50e-7 of the RMS,
  was 1.42e-7. The faster path needs
  `staged_scratch_size()` of scratch; a shared `const` plan given only
  `scratch_size()` (still 0) runs the DIT tables as before. x86 keeps the
  DIT path, which measured 2.1x faster there at 65536 and 3.1x at 262144.
- Small FFT codelets whose length is a product of two coprime factors that
  each have a butterfly (6, 10, 12, 14, 15, 20, 21, 28 and so on) use the
  prime factor algorithm: the input and output are permuted instead of
  multiplied by twiddles between the two stages. 240 points (12 x 20):
  x86 AVX2 134-139 to 115-118 ns, SSE4.1 247 to 203-212; Cortex-A53 2.46 to
  1.91-1.93 us, now 1.24x FFTW's ESTIMATE plan there (was 0.98x), and x86
  1.09-1.12x FFTW's MEASURE plan (was 0.91-0.96x). 144 and 400 are 14-18%
  faster. Swept against the old codelets at every length to 4096 whose
  factors are all at most 23; no length is slower outside run-to-run noise.
  Output differs by rounding and is slightly more accurate: against a double
  transform, 240 points has 9.2e-8 of the RMS on AVX2, was 9.8e-8. Building
  with `-DSIG_FFT_SMALL_PFA=0` restores the twiddled codelets.
- On ARM, decimation-in-time FFTs whose power of two is 2^(3k+1) (1024,
  8192, 3072 = 3 x 1024, 1408 = 11 x 128 and so on) start with a radix-16
  pass, 16 x 8 x 8 instead of 4 x 4 x 8 x 8: one pass over the data fewer.
  x86, with 16 vector registers, keeps the radix-4 start. Cortex-A53, float:
  1024 points 16.5-18.1 us to 13.1-13.4, 1.22x FFTW's ESTIMATE plan (was
  0.98x); 1408 1.24x, 8192 1.05-1.29x, 3072 1.22x. Across the 114 lengths
  affected up to 16384 the median ran 1.16x faster in float and 1.12x in
  double. One is slower: 16016 in double, 5% (1.79 to 1.88 ms), where the
  16 input streams 16 KB apart collide in the L1 cache; in float it is 1.10x
  faster. Output differs by rounding: against a double transform, 1024
  points has 1.12e-7 of the RMS, was 1.09e-7.
- On ARM, long FFTs of any length the decimation-in-time or Stockham path
  takes now run in four steps, in float and double, once the array outgrows
  the cache: from 128 KB for Stockham lengths, 384 KB (float) or 256 KB
  (double; powers of two from 64 KB) for decimation-in-time ones. Before,
  only float powers of two from 32768 did, and lengths built from 3s and 5s
  streamed the whole array through memory once per radix stage. The split
  keeps both sides lengths the Stockham stages cover, prefers sides
  divisible by 4, and runs the column transforms out of place. Cortex-A53,
  every length from 16384 to 1M in a 286-length sweep against FFTW's
  ESTIMATE plans: in double the median went from 0.91x FFTW to 1.89x and the
  lengths more than 3% behind from 52 of 73 to 1 (65521, a prime); in float
  from 1.06x to 1.62x, 17 behind to 4. sigcpp itself, double: 13122 2.0x
  faster, 54675 2.8x, 1M 3.0x; float: 109350 2.3x, 297675 2.4x. Bluestein
  lengths gain through their convolution. Outputs differ by rounding. With
  less than `staged_scratch_size()` of caller scratch a plan runs the
  decimation-in-time or Stockham tables it also builds, so `scratch_size()`
  is unchanged. x86 keeps its whole-array passes: its 2 MB L2 holds them, and
  there four steps won only past 900000 points in double, and then only with
  some splits. The data are in `docs/evidence/2026-12-15e/`, from the new
  `sigcpp-fft-vs-fftw` tool (built with the reference bench when double
  FFTW is found).
- On Cortex-A53-class cores (Arm A53 and A35, Qualcomm's A53-based Kryo
  Silver, recognised from MIDR_EL1), double-precision decimation-in-time
  FFT passes run in scalar code unless a stage has a prime radix of 11 or
  more. A 128-bit double operation there costs two scalar ones, so NEON's
  one complex per register only adds the swaps and sign flips; scalar ran
  1.05-1.39x faster from 200 points up. The two-pass, direct, short and
  Stockham kernels stay NEON, which won below 200 points; 16 two-pass splits
  that lost to the faster decimation in time are skipped, and lengths from 79
  to 100 except 97 go to Bluestein instead of the direct DFT. Same binary, 286 double
  lengths against FFTW's ESTIMATE plans: lengths more than 3% behind 74 to
  58; from 200 to 16383 points the median 1.04x to 1.14x FFTW (47 behind to
  34), from 16384 up 1.88x to 1.98x (1 to 0). `SIGCPP_NEON_F64=vector`
  restores all-NEON double FFTs; other ARM cores keep them by default.
- On the same cores, Stockham stages of radix 2 to 9 in double transforms of
  128 points or more hold real and imaginary parts in separate NEON
  registers, two complex values a pair: 1.03-1.19x faster from 147 points
  (243 1.12x, 378 1.18x, 486 1.19x). The double four-step thresholds there
  now follow the faster passes (Stockham from 112 KB, decimation in time
  from 448 KB, multiples of 4096 from 64 KB; layouts with a radix-11 or
  larger stage keep the old ones), so 16384-32767 points no longer take
  four steps where the whole-array passes were up to 1.56x faster, and odd
  lengths from 7168 take them. Double lengths more than 3% behind FFTW 58 to
  48.
- Fixed: the earlier entry made 30- and 32-point double transforms 10-12%
  slower on those cores (a guarded static read on every call) and 97 points
  7% slower (sent to Bluestein); both are back to or ahead of where they
  were. `fft_plan_t` no longer asks the dispatcher for a short kernel on
  every call when configure found none.
- 1280 points is a fixed two-pass split, 20 x 64: on x86 1.45x faster in
  float and 1.14x in double than decimation in time (AVX2), on SSE4.1 1.17x
  and 1.14x. A Cortex-A53 runs it 14% (float) and 37% (double) slower, so
  ARM keeps decimation in time there.
- A faster CMA equalizer for float, up to 32 taps on ARM and at any length
  elsewhere. Each output is computed from weights one update old plus a
  correction from the input alone, so the weight update no longer sits
  between one sample and the next. The taps run four to a vector, real and
  imaginary parts apart, with the weights in registers for a block of 64
  samples. `step()` and `process()` agree bit for bit for any chunking, also
  with FMA contraction on. Outputs differ from 0.2.0's by float rounding:
  against the same loop in double the RMS error is 7.0e-7 of the output
  at 11 taps, was 4.3e-7. A test follows the update written out tap by tap
  in double. 11 taps:
  Cortex-A53 1.94x, x86 1.76x; 3 to 21 taps 1.6-1.9x on the A53. Longer
  equalizers on ARM keep the previous code, which was faster there.
- A faster per-sample AGC, QAM soft demapper and element-wise kernels:
  - `agc_t` with a gain update every sample (the default) measures the
    output level as the input's log2 power plus the log2 gain it holds, so
    its loop no longer waits for a multiply, a log2 and an exp2 each sample;
    the levels and the gains are computed four samples at a time around it.
    The float AGC's log2 and exp2 are branch-free polynomials (log2 as
    `fast_log2`, exp2 relative error below 2e-7) shared by `step()` and
    `process()`, which give the same output bit for bit. Outputs move by
    float rounding (2.9e-7 of the RMS against 0.2.0's). Cortex-A53 2.25x,
    x86 4.1x.
  - QAM max-log soft demapping (`demodulate_llr`, `demodulate_llr8`) works on
    distances rather than negated metrics, and from 64-QAM up four rails at
    a time; on x86 the minimum is one `minps`. The LLRs are unchanged bit for
    bit (a new test holds them to the rail-by-rail definition, with NaN,
    infinities and huge inputs). 64-QAM: A53 1.75x (1.5x at 65536 symbols,
    out of cache), x86 2.2x; 16-QAM 1.05-1.09x in cache.
  - NEON element-wise kernels (complex multiply, conjugate multiply, |x|^2,
    scale, window) do two vectors a pass, and the complex dot products keep
    two accumulator pairs: 1.16x to 1.58x on the A53 at 1024 points.
  - An AVX2 kernel for the complex resamplers, two outputs at a time:
    rational and arbitrary 1.26-1.28x.
  - Measured version against version, with spreads, output comparisons and
    raw data: [docs/performance_evidence.md](docs/performance_evidence.md),
    harness in `tools/evidence`.
- Faster resamplers on NEON and a faster CMA equalizer everywhere:
  - A NEON kernel for the complex polyphase and arbitrary resamplers (NEON
    ran the generic loop), two outputs at a time with fused multiply-adds,
    and the rational scheduler compares where it divided per output.
    Cortex-A53: rational 3/2 1.65x (6771 to 4105 µs per 65536 samples),
    arbitrary 1.3x at every ratio; x86 rational 1.69x.
  - `cma_equalizer_t` and `nlms_equalizer_t` spell their complex products out
    in real arithmetic (`std::complex`'s operator* checks every product for
    NaN and kept the tap update from vectorizing) and, up to 32 taps, sum the
    output and window energy in one inline pass rather than a dispatched call
    per sample. CMA, 11 taps: A53 1.72x, x86 1.57x. For finite values the
    update is the same arithmetic.
- Cross-correlation (`<sig/fft/correlate.hpp>`, in `<sig/fft.hpp>`):
  `xcorr_plan_t` (reusable, no allocation per call, with a cached reference
  spectrum for repeated searches), `xcorr` and `autocorr`, with SciPy's
  `full`, `same` and `valid` lags or any lag window, and `none`, `biased`,
  `unbiased`, `coeff` and `local` (normalised cross-correlation) scaling.
  The plan picks direct sums (one SIMD kernel call, vectorised across lags),
  one FFT product sized to the lags asked for, or overlap-save blocks, from
  a time model fitted per target on x86 and the Cortex-A53. Also
  `xcorr_peak` (sub-sample peak and phase), `gcc_phat_t` (time difference
  of arrival) and `matched_filter_t` (streaming). Against FFTW, pocketfft,
  liquid-dsp, SciPy and NumPy: see
  [docs/performance_evidence.md](docs/performance_evidence.md).
  `tools/xcorr_vs_ref.cpp` (`sigcpp-xcorr-vs-ref`), `tools/xcorr_fit.py`,
  `tools/xcorr_scipy.py` and `tools/xcorr_report.py` reproduce it.
- FFT core, double precision and real transforms (every `fft_plan_t` and
  `rfft_plan_t` user; same results to rounding):
  - Long double transforms on AVX2 and AVX-512 (from 240000 points) take a
    column pass of codelets across adjacent columns, then contiguous rows:
    1.35x faster from 240000 points on x86 (geomean, 1.00-1.65x); 1M
    points went from 0.67x to 0.77x of FFTW in the full sweep.
  - The real FFT's twist between the half-length transform and the spectrum
    is a SIMD kernel per target (planar on NEON in float): x86 real float
    1.12-1.44x and real double 1.01-1.15x by length range; A53 real float
    inverse 1.15-1.31x.
  - The four-step route's transposes and twiddles are vectorised: A53
    complex float 1.14-1.19x at 18750, 524288 and 1M points.
  - No `__muldc3`/`__mulsc3` calls remain: the scalar Stockham stages and
    `convolve.hpp` spell their complex products out.
  - `sigcpp-fft-vs-fftw --real` times real transforms against FFTW's r2c and
    c2r. Measurements and what remains behind FFTW (double still is, at 64
    complex lengths on x86):
    [docs/performance_evidence.md](docs/performance_evidence.md).
- The reference-vector tests read `SIGCPP_VECTORS_DIR` when it is set, so a
  cross-built test binary can run on a board that has no source tree.
- [docs/stability.md](docs/stability.md): what is tested where, what is
  stable, and what each part guarantees.
- Continuous integration (`.github/workflows/ci.yml`): the test suite on every
  x86 target, under AddressSanitizer and UBSan, and on AArch64 under QEMU, and
  a downstream project built against an installed copy. The AArch64 toolchain
  file is now in the tree, `cmake/toolchains/aarch64-linux-gnu.cmake`.
- The test suite fails when `SIGCPP_FORCE_ARCH` names a target the CPU cannot
  run, instead of passing on whichever target dispatch fell back to.

### Fixed

- **QAM hard decisions took a huge or infinite rail to the opposite edge.**
  `qam_modem_t::slice_symbol` (and so `demodulate_hard`) converted a rail to
  an integer before clamping it, and that conversion is undefined past
  +-2^31: on x86 it gave INT_MIN, so +inf, or anything past about 2e9 times the
  level spacing, sliced as the most negative level. It now clamps first; every
  rail within range slices as before.
- **A NaN LLR wrecked whole frames.** One NaN in 500 inputs failed every
  frame of the float turbo decoders (`decode`, `decode_batch`); LDPC and
  polar lost each frame holding one, and one in 20 failed the int16 turbo
  paths too. The turbo, LDPC and polar decoders now read a NaN as 0, an
  erasure, as rate dematching marks punctured bits, and decode exactly as
  they would with 0 there. A NaN usually comes from 0/0 in a demapper, a
  sample on the decision boundary with no noise, where 0 is the right
  value. Every other input decodes bit for bit as before (checked over all
  2^32 floats), and the 8-bit demappers' quantizer still vectorizes.
  `simd::quantize_llr8`, behind the Viterbi decoder's float overload, does
  not make NaN 0 yet.
- **The float turbo decoders failed every frame that marked a known bit with
  a huge LLR.** `decode` and `decode_batch` mark unreachable trellis states
  with -1e9, and a channel LLR much past 1e7 (+-inf is the usual mark for a
  known or filler bit) pushed live path metrics beyond it: at 0.5 dB, with
  one systematic bit in ten known, K = 1408 frames failed 100% of the time
  against 2% with the known bits marked at +-30. `decode` also turned an
  all-+-inf channel into inf - inf = NaN and coin flips. Both now clamp
  their input to +-1e6, an Es/N0 of about 54 dB, so every LLR up to that
  decodes bit for bit as before.
- **The int16 turbo decoders turned huge or infinite LLRs into confident
  1s.** `decode_batch_i16` and `decode_windowed` rounded each LLR before
  clipping it, and the conversion of anything beyond +-2^31 / 32 (an LLR of
  about 6.7e7, or +-inf, as callers mark known bits) was undefined, giving
  INT_MIN on x86. Both signs became -768: a perfect channel marked with
  +-inf decoded as coin flips (4120 of 8192 bits wrong). They now clip
  first, with the branch-free quantizer `llr8_t` uses, so every finite
  input below that magnitude decodes bit for bit as before. The sign test
  it replaces was also a mispredicted branch on every noisy LLR: they are
  1.3-1.5x faster (K = 6144 int16 batch, 0.25-1.25 dB: 12.0-13.6 Mb/s to
  16.4-19.0), and `decode_batch_i16` is now faster than the float
  `decode_batch` on AVX2 (K = 6144: 280 µs a frame against 360).
- **Per-ISA kernels could run another ISA's code.** Several templates and
  inline functions in the shared kernel headers (the batched turbo decoders,
  the FM modulator, the FIR and resampler block loops, the FFT fallback stages,
  a polar-decoder transpose) were compiled into every SIMD target with external
  linkage, and the linker kept one copy for all. The AVX2 target ran the
  scalar target's batched turbo decoder and non-AVX copies of the others, and
  the AVX2 polar transpose could have come from the AVX-512 object, which
  would crash an AVX2-only CPU on a different link order. Each target now has
  its own copy. Float batch turbo decoding (`decode_batch`) is 2.2x faster on
  AVX2 (K = 1408: 74–82 µs a frame, from 173–187), int16 batch decoding 1.3x
  and the windowed decoder 1.25x.
- The DVB energy-dispersal preset (`additive_scrambler_t::dvb()`) loaded its
  start value bit-reversed (0x4A80 instead of 0x00A9) and did not produce the
  DVB sequence. It now does (03 F6 08 34 ...), checked against a model of the
  standard's generator.
- The library is built with `-ffp-contract=off`, so the compiler fuses no
  multiply-add the code does not ask for. GCC's default for C++ fuses freely
  and Clang's does not, so results differed between them; the FM modulator's
  `process()` matched its `step()` bit for bit only because of the linkage bug
  above. The odd-radix FFT stages that relied on GCC fusing now ask for FMA
  explicitly, at the same speed.
- The installed CMake package said any 0.x release satisfied a request for any
  other 0.x; it now requires the same minor version, as the versioning policy
  says.
- The pkg-config file adds `-std=c++23` and, for static linking, `-pthread`.
- `find_package(sigcpp)` failed in any CMake project that had not already
  found Threads: the installed package links `Threads::Threads` but never
  looked it up.
- `agc_t` in block-gain mode depended on how its input was split into calls.
- `agc_t` could not be default-constructed.
- `additive_scrambler_t::ccsds()` had its taps reversed and did not produce the
  CCSDS 131.0-B sequence. Found by the new golden-vector test, which checks it
  and the 802.11 scrambler against the sequences printed in the standards.

## 0.1.0

The first public state of the library (commit a46bbda): FFT, filters and
multirate, spectral analysis, modems, synchronization, FEC (convolutional,
Reed-Solomon, BCH, turbo, LDPC, polar), compile-time pipes and a threaded
flowgraph runtime, with runtime SIMD dispatch for SSE4.1, AVX2, AVX-512 and
NEON.
