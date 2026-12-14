# Pipelines, Lock-Free Streaming Runtime & File I/O

Modules covered:
* `<sig/pipe.hpp>` — Layer 2 compile-time zero-allocation `operator|` pipeline fusion (`pipe_chain_t`, `buffered_pipe_t`, `make_pipeline`, `mix_down_stage`, `mix_up_stage`, `scale_stage`, `map_stage`, `tap_stage`, `ci16_to_cf32_stage`, `cf32_to_ci16_stage`, `cu8_to_cf32_stage`).
* `<sig/runtime.hpp>` — Layer 3 hosted streaming runtime (`vm_ring_buffer_t<T>`, `stream_tag_t`, `tag_ring_t`, `channel_t<T>`, `flowgraph_t`).
* `<sig/io.hpp>` — Zero-dependency SDR & audio I/O (`iq_file_reader_t` / `iq_file_writer_t`, `wav_reader_t` / `wav_writer_t`, `sigmf_metadata_t` / `sigmf_reader_t` / `sigmf_writer_t`).

---

## 1. Layer 2: Compile-Time Tiled `operator|` Pipelines

Layer 2 in `sigcpp` (`<sig/pipe.hpp>`) composes chains of DSP stages with C++23 `operator|` into one object that owns the buffers between them, tracks rate, position and delay through every stage, and resets, flushes and profiles as one. A chain made `.buffered<In>()` also decouples the DSP from the size of your reads: every stage runs on full tiles however few samples each call brings, which is where a chain beats calling its blocks yourself (see [Buffered pipes](#buffered-pipes-buffered)).

* **Stack-resident tiles**: Intermediate buffers (`static_buffer_t<MidT, TileN>`), one per stage boundary, live on the stack inside `process()`. A chain sizes them itself: the largest power of two from 64 to 4096 samples whose tiles fit in `SIG_PIPE_TILE_STACK_BYTES` (64 KB hosted, 16 KB freestanding; define the macro to change it). A four-boundary `complex<float>` receiver gets 2048-sample tiles. Tiles are not cleared between calls, so small calls cost no more with large tiles. `make_pipeline<N>(...)` fixes the size instead.
* **Full tiles at every stage**: a stage runs when its input tile is full (or everything upstream has drained), so the stages after a ×4 decimator get full tiles, not quarter tiles. A stage that takes only part of its tile keeps the rest for its next run, and every sample a call admits is through the chain by the time it returns, so nothing is held between calls.
* **Zero dynamic allocations**: Safe for `-fno-exceptions -fno-rtti` and bare-metal targets (`SIG_HOSTED == 0` when using static-extent stages like `fir_t<..., N>`, `biquad_sos_t`, `nco_t`, `agc_t`, `cic_decimator_t`).
* **Lvalue vs Rvalue semantics**: Existing stateful objects (`fir`, `decim`, `agc`) bind by reference (`Stage&`), while temporary adapters (`scale_stage(0.5f)`, `mix_down_stage(lo)`, `map_stage(...)`) are owned by value.
* **Automatic rate propagation**: 1:1 stages (`fir_t`, `fast_convolver_t`, `biquad_sos_t`, `agc_t`) return a count; integer decimators (`fir_decimator_t`, `cic_decimator_t`), integer interpolators (`fir_interpolator_t`, `cic_interpolator_t`), arbitrary ratio blocks (`polyphase_resampler_t`, `arbitrary_resampler_t`, `symbol_sync_gardner_t`) and the PFB channelizer return `io_count_t { consumed, produced }`. The pipe needs nothing else from a stage: any block of your own that returns one or the other composes the same way.

### Digital Downconverter (DDC) example

```cpp
#include <sig/sig.hpp>

constexpr auto LP_TAPS = sig::design_fir_lowpass<float, 33>(0.10, sig::window_e::blackman_harris_4);

sig::nco_t<float> lo(0.11f);
sig::fir_decimator_t<std::complex<float>, float, 33> decim(LP_TAPS, 4);
sig::agc_t<std::complex<float>> agc(1.0f, 0.02f);

std::size_t seen = 0;
auto ddc = sig::ci16_to_cf32_stage()
         | sig::mix_down_stage(lo)
         | decim
         | agc
         | sig::tap_stage([&](std::span<const std::complex<float>> s) noexcept {
             seen += s.size();
           });

// Single pass over wire IQ -> DDC baseband in L1 cache, 0 heap allocations:
const sig::io_count_t io = ddc.process(wire_iq16, baseband_out);
```

**Measured cost.** A plain pipe runs level with calling the same blocks yourself: a few percent either way at every chunk size. It finishes each call within the call, so below a tile its stages run on each call's samples, as yours would. A buffered pipe does not: fed 64 samples a call it is 2.5× faster than either on the benchmark receiver, and level from 1024 up. Against liquid-dsp the chains are 2–8× faster. See [Benchmarks](benchmarks.md#2-chains-sigpipe-vs-block-by-block-vs-liquid).

When `out` is exactly full a pipe may stop a few inputs short -- it admits input only while it can prove room for everything that input may become -- and reports them as not consumed, for the next call.

When every stage supports `.step(x)` (for instance `biquad_sos_t | scale_stage | map_stage`), `chain.step(x)` also evaluates a single sample completely in registers. Call `make_pipeline<TileN>(s0, s1, ...)` to fix the tile size (e.g., `64` for a small stack); `decltype(chain)::tile_samples<InT>()` says what a chain uses.

### Bursts: `flush()` and `preroll()`

Burst receivers start and stop. `chain.reset()` clears every stage. `chain.preroll(history)` runs samples through the chain and discards what comes out, so filters and loops have settled before the first output you keep; feed it the samples just before the burst, or a known preamble. At the end, `chain.flush<InT>(out)` feeds zeros until the output representing the last real input has come out: `chain.flush_length()` of them, the chain's group delay rounded up. If `out` fills first it stops, and the next `flush` call continues.

```cpp
ddc.reset();
ddc.preroll(std::span(capture).subspan(start - ddc.flush_length(), ddc.flush_length()));
auto io = ddc.process(std::span(capture).subspan(start, burst_len), baseband);
io.produced += ddc.flush<sig::iq16_t>(std::span(baseband).subspan(io.produced)).produced;
```

### Buffered pipes: `.buffered<In>()`

A plain pipe finishes every call: each sample a call admits is through the chain by the return, which is what lets its tiles live on the stack. It also means no stage ever runs on more than one call's worth of input. Fed 64 samples at a time, every stage is called with 64 samples (16 after a ×4 decimator) and pays its per-call setup that often. Radios, sound cards and sockets hand you small reads, and that is where a chain loses most of its speed.

`.buffered<In>()` keeps the tiles in the chain between calls. A stage runs only when its input tile is full, and the input is gathered into a tile of its own before the first stage, so every stage runs on full tiles whatever size the calls are. Calls that bring whole tiles skip the input copy.

```cpp
auto rx = (sig::ci16_to_cf32_stage() | sig::mix_down_stage(lo) | decim | agc | resamp).buffered<sig::iq16_t>();

std::vector<std::complex<float>> out(rx.max_burst(read_size));
while (const auto chunk = radio.read(read_size))
{
  const auto io = rx.process(chunk, out);        // often produces 0, sometimes a burst
  sink.write(std::span(out).first(io.produced));
}
(void)rx.flush(out);                             // end of stream: what the tiles hold, then the delay
```

The benchmark receiver, ms per 1M input samples, by samples per call:

| per call | 64 | 256 | 1024 | 4096 | all at once |
|---|---:|---:|---:|---:|---:|
| plain pipe | 23.6 | 12.4 | 9.28 | 8.78 | 8.77 |
| blocks by hand | 23.0 | 12.3 | 9.24 | 8.59 | 8.98 |
| buffered pipe | **9.05** | **8.83** | 8.63 | 8.63 | 8.60 |

What it costs, and why it is not the default:

* **Latency.** Output trails input by up to a tile at every boundary and one at the input, each counted at its own rate; for that receiver, with 2048-sample tiles, up to 22528 input samples. `held()` says how many input samples' worth are waiting; `flush()` drains them.
* **Size.** The tiles are members, not stack locals: the receiver's object holds 72 KB of them. The tiles between stages are sized by the same `SIG_PIPE_TILE_STACK_BYTES` budget as a plain pipe's, and `.buffered<In, N>()` fixes `N`.
* **Bursts.** One call can write far more than its input implies, when it completes a tile. `max_burst(n)` is the room in `out` with which a call of `n` samples is sure to take them all. With less, what does not fit waits in the chain and `process()` reports the input it could not take, as any stage does.
* **A fixed input type.** The tiles hold samples between calls, so the chain is built for one input type: `buffered<In>()`.

Everything else works as on a plain pipe: positions (`input_position`, `output_position`, `group_delay`), `preroll()` (which also empties the tiles), `flush()`, `reset()` (which empties them) and profiling. Choose the plain pipe for offline work, where the whole input goes in at once anyway, and for loops that need every output by the end of the call; choose a buffered one for live streams read in small pieces.

### Fan-out: `tee_stage`

`tee_stage(branch, sink)` passes its input through unchanged and also runs it through `branch` (any stage or chain), handing the branch's output to `sink`. One front end then feeds several back ends without being computed twice:

```cpp
auto rx = sig::ci16_to_cf32_stage() | sig::mix_down_stage(lo) | decim
        | sig::tee_stage(audio_chain, [&](std::span<const float> pcm) { play(pcm); })
        | symbol_sync;
```

The tee is 1:1 with no delay, so positions downstream are unchanged. The branch runs on each tile before the stages after the tee, and its output arrives in pieces of up to 256 samples.

### Profiling a chain

`chain.process(in, out, profile)` with a `decltype(chain)::profile_t` adds each stage's calls, samples consumed and produced, and nanoseconds spent (hosted builds) to `profile.stages[i]`. It shows which stage is slow without taking the chain apart. A plain `process(in, out)` compiles to the same code as before, so the hook costs nothing unless used.

### Writing a stage

Any class composes with `|` if it has one of:

* `process(std::span<const In>, std::span<Out>) -> std::size_t`: a 1:1 block; return how many samples it handled, `min(in.size(), out.size())`.
* `process(std::span<const In>, std::span<Out>) -> sig::io_count_t`: a block that changes the rate or works in groups; return what it took and what it wrote, and keep any partial group as state.
* `step(In) -> Out`: one sample at a time; the chain loops it and can also use it for `chain.step(x)`.

The output type comes from, in order: a member template `pipe_output_for_t<In>`, a member `pipe_output_t`, the return type of `step`, a member `output_t`, or else the input type. A rate changer also needs `max_expansion()` (outputs per input, at most, for an interpolator) or `factor`/`rate`, and `input_position(sample_pos_t)` if positions or tags are to pass through it. `reset()` is called by `chain.reset()` if present.

```cpp
struct clip_stage_t
{
  float limit = 1.0f;
  auto process(std::span<const float> in, std::span<float> out) noexcept -> std::size_t
  {
    const std::size_t n = std::min(in.size(), out.size());
    for (std::size_t i = 0; i < n; ++i) { out[i] = std::clamp(in[i], -limit, limit); }
    return n;
  }
};

auto chain = demod | clip_stage_t{0.8f} | deemph;
```

If a stage cannot take what the stage before it produces, the failing `process` call names it: the expected output span's type becomes `sig::stage_cannot_take_input<Stage, In>`. Composing with something that is not a stage at all fails at the `|`, with a message listing what a stage needs.

The one rule a stage must keep: given room to write, it takes its input. A stage that takes nothing while it has output room would stall the chain; a debug build asserts on it.

### Sample positions through rate changes

A chain can say which input instant each of its outputs represents, through every decimator, interpolator, resampler and symbol sync, with each filter's delay taken out. A detection becomes a timestamp with no bookkeeping:

```cpp
const std::uint64_t before = ddc.produced();       // outputs since reset()
const sig::io_count_t io = ddc.process(wire_iq16, baseband_out);

const std::size_t peak = find_preamble(std::span(baseband_out).first(io.produced));
const sig::sample_pos_t at = ddc.input_position(before + peak);
// at.index: whole input samples since reset(), exact at any stream length
// at.frac:  the fraction of an input sample, in [0, 1)
```

* **`sample_pos_t`** keeps the whole part as an `int64_t` and only the fraction in a `double`, so positions stay exact for as long as an `int64_t` lasts rather than degrading once a double runs out of integer bits (at 100 MS/s that happens within hours).
* **`input_position(k)`** maps chain output `k` back to the chain's input; **`output_position(p)`** goes the other way, for moving a marker from an input sample to the output that carries it; **`group_delay()`** is how many more input samples to feed to flush out the output representing the last real one.
* **What is exact.** Fixed-ratio stages (`fir_t`, `fir_decimator_t`, `fir_interpolator_t`, `polyphase_resampler_t`, `halfband_interpolator_t`, CIC) are exact at any index. `arbitrary_resampler_t` is anchored at its own state and remembers its last 8 `set_rate()` changes, so outputs from before a change keep the spacing that made them. The symbol syncs keep the exact instants of their last 32 symbols and extrapolate before that. On a test tone the reported positions agree with the true ones to about 1e-6 input samples for plain FIRs and 6e-4 for the arbitrary resampler (8e-3 in its nearest-arm mode, which is that mode's phase quantization).
* **Delays.** Each stage's `group_delay()` is its filter's delay -- (N - 1) / 2 for the symmetric taps `design_fir_*` produces. 1:1 stages without one (`agc_t`, mixers, maps, IIR filters) count as delay-free.
* **No silent guesses.** A stage that changes the rate but does not provide `input_position(sample_pos_t)` makes `chain.input_position()` a compile-time error naming the problem, rather than a wrong answer. Custom stages that keep the rate need nothing.
* **The axes start at `reset()`.** Reset the chain (which resets every stage) before relying on positions; a stage bound by reference that ran before joining the chain shifts the axis until then.

---

## 2. Layer 3: Double-Mapped Virtual Ring Buffers (`vm_ring_buffer_t<T>`)

On Linux/POSIX (`SIG_HOSTED == 1`), `sig::vm_ring_buffer_t<T>` allocates an anonymous memory file (`memfd_create`, falling back to unlinked `shm_open`) and maps **two adjacent virtual memory regions** (`[base, base + B)` and `[base + B, base + 2B)`) onto the **same physical pages**, rounding `B` to `std::lcm(page_size, sizeof(T))`.

Because both halves alias identically:

* `write_span()` **always** returns a single contiguous `std::span<T>` of the full free capacity — even across physical wrap-around.
* `read_span(reader_id)` **always** returns a single contiguous `std::span<const T>` of all unread samples — even across wrap-around.
* Lock-free cache-line-aligned atomic cursors support **SPSC** (`num_readers = 1`) and **1-to-N SPMC fan-out** (`num_readers <= 8`) with backpressure governed automatically by the slowest reader.

```cpp
sig::vm_ring_buffer_t<std::complex<float>> ring;
(void)ring.configure(8192);

// Producer: write SIMD/FFT output directly into contiguous ring span across wrap-around
auto w = ring.write_span();
lo.generate(w.first(1024));
ring.commit_write(1024);

// Consumer: read directly in one contiguous span (0 bounce copies)
auto r = ring.read_span();
fft.forward(r.first(1024), spectrum);
ring.commit_read(1024);
```

---

## 3. Typed Stream Tags & Multi-Threaded Flowgraphs

`sig::stream_tag_t` is a fixed 24-byte trivially copyable metadata struct (zero heap allocations, no PMT objects) timestamped by absolute monotonic sample index `offset`:

* Keys (`tag_key_e`): `sample_rate_hz`, `center_freq_hz`, `rx_time_ns`, `tx_time_ns`, `gain_db`, `rssi_db`, `snr_db`, `cfo_hz`, `burst_start`, `burst_end`, `packet_len`, `frame_id`, `overflow_dropped`, `custom`.
* Payloads: empty marker, `uint64_t`, `int64_t`, `double`, or inline 8-character `label8`.

`sig::channel_t<T>` pairs `vm_ring_buffer_t<T>` with a lock-free sideband `tag_ring_t` and atomic EOF closure. `sig::flowgraph_t` wires sources, Layer 1/Layer 2 processing stages, and sinks for either:

* `fg.run_until_done()` — deterministic single-threaded scheduling (reproducible unit testing), or
* `fg.run_threaded()` / `fg.start()` / `fg.wait()` — one `std::jthread` per node with lock-free backpressure.
* `fg.run_threaded(n)` / `fg.start(n)` — a pool of `n` workers, each running a fixed share of the nodes in turn, for graphs with more nodes than cores.

A worker whose nodes are all idle spins briefly, then sleeps until some node in the graph makes progress. Stages and sinks wait only on other nodes, so their workers sleep until woken (at most 2 ms, a safety net for channels fed from outside the graph). Sources and `add_node` nodes may become ready on their own, from hardware, a socket or a clock, so their workers also wake every 50 µs to poll them. On a ten-node graph fed 1000 samples every 10 ms, this took CPU use from 0.23 s to 0.09 s per 0.5 s of wall time, most of what is left being the source polling its own clock. A node that blocks (a source waiting on a device read) blocks the other nodes sharing its worker, so in a pool give it its own thread by running it outside the graph, or make it return `idle` instead of waiting.

```cpp
sig::channel_t<std::complex<float>> ch_in(4096), ch_out(4096);
sig::flowgraph_t fg;

fg.add_source<std::complex<float>, 512>("src", ch_in.writer(), [&](auto& w) noexcept -> bool {
  // w.push_tag(...); w.commit(n); return more_left;
  return false;
});

fg.add_stage<std::complex<float>, std::complex<float>, 512, 512>(
    "ddc", ch_in.reader(), ch_out.writer(), std::move(ddc_stage));

fg.add_sink<std::complex<float>, 512>("sink", ch_out.reader(), [&](auto& r) noexcept {
  // read r.read_tags(...) and r.read_span(), then r.commit(...)
});

fg.run_threaded();
```

**Tags follow the samples they mark.** `add_stage` moves each tag with the stage's own sample positions (see *Sample positions through rate changes* above): a tag on input sample `j` lands on the first output that represents an instant at or after `j`, with every filter's delay taken out, through decimators, interpolators, resamplers and symbol syncs, and however the runtime happens to chunk the stream. A tag therefore never arrives before the event it marks and trails it by less than one output. A tag on the last group delay's worth of input, whose output the stage never produces before the stream ends, is dropped along with that input. Positions count from the stage's last reset, so give each node a fresh stage.

A `sample_rate_hz` tag's value is rescaled on the way through, so it always states the rate of the stream it is on: 1 MHz through a 3/25 resampler arrives as exactly 120000, not 119999.99999999999. For fixed-ratio stages the flowgraph recovers the exact ratio from the stage's positions; for the arbitrary resampler and the symbol syncs it uses their current spacing (a symbol sync's output rate is its symbol rate). Integer payloads round to the nearest Hz. `sig::scale_tag_rate(tag, interp, decim)` does the same for code moving tags by hand.

A custom stage that changes the rate without providing `input_position()` is a compile-time error here, as it is for `chain.input_position()`. Either give it `input_position()` (and `group_delay()`, if it delays), or state its ratio, which places tags by `j * interp / decim` (ignoring any delay) and scales `sample_rate_hz` by `interp / decim`:

```cpp
fg.add_stage<cf, cf, 512, 512>("mine", in, out, my_decimator, sig::tag_rate_t{.interp = 1, .decim = 2});
```

A stage that does report positions does not accept a `tag_rate_t`, so each stage has exactly one way its tags move. Per-node settings go in `sig::stage_options_t` (`.max_chunk_samples`, default 16384).

Readers can pick up any number of tags in a window by passing a cursor to `read_tags(window, buf, cursor)` and calling again while a call fills `buf`.

---

## 4. File & SDR Format I/O (`<sig/io.hpp>`)

All `<sig/io.hpp>` readers and writers operate dependency-free with fixed internal scratch buffers (zero heap allocations during `read_*` / `write_*` loops) and dispatch `ci16 <-> cf32` and `cu8 -> cf32` through `sig::simd`:

### Raw IQ / Real Binary Streams (`iq_file_reader_t`, `iq_file_writer_t`)

Supports `cf32_le`, `cf64_le`, `ci16_le` (USRP/BladeRF/PlutoSDR), `ci8` (HackRF), `cu8` (RTL-SDR), `rf32_le`, `rf64_le`, `ri16_le`, `ri8`, and `ru8`, with 64-bit random-access `seek_sample()` and `tell_sample()`.

```cpp
sig::iq_file_reader_t rx;
if (rx.open("capture_cu8.bin", sig::wire_format_e::cu8))
{
  sig::aligned_buffer_t<std::complex<float>> buf(4096);
  auto got = rx.read_cf32(buf.span());
}
```

### RIFF/WAVE Audio & Stereo I/Q (`wav_reader_t`, `wav_writer_t`)

Reads and writes standard `pcm16`, `pcm32`, and `ieee_float32` WAV files (including `WAVE_FORMAT_EXTENSIBLE`), with `read_f32` / `write_f32` for multi-channel audio and `read_iq_cf32` / `write_iq_cf32` for stereo I/Q SDR recordings. `wav_writer_t::close()` automatically patches final RIFF and `data` chunk sizes.

### SigMF Datasets (`sigmf_metadata_t`, `sigmf_reader_t`, `sigmf_writer_t`)

Includes a dependency-free RFC 8259 JSON parser/serializer supporting full `core:datatype`, `core:sample_rate`, `captures` (`core:sample_start`, `core:frequency`, `core:datetime`), and `annotations` (`core:sample_start`, `core:sample_count`, `core:freq_lower_edge`, `core:freq_upper_edge`, `core:label`, `core:comment`), preserving any unknown vendor namespaces cleanly. Pass a dataset stem, `.sigmf-meta`, or `.sigmf-data` path — paired files resolve automatically.

```cpp
sig::sigmf_metadata_t meta;
meta.global.datatype = sig::wire_format_e::ci16_le;
meta.global.sample_rate_hz = 2.0e6;
meta.global.description = "915 MHz QPSK Burst";
meta.captures.push_back({.sample_start = 0, .frequency_hz = 915.0e6, .has_frequency = true});

sig::sigmf_writer_t writer;
(void)writer.open("/tmp/rx_capture", meta);
(void)writer.write_cf32(iq.span());
writer.add_annotation({.sample_start = 128, .sample_count = 640, .label = "PKT_0"});
(void)writer.close();
```
