# Pipelines, Lock-Free Streaming Runtime & File I/O

Modules covered:
* `<sig/pipe.hpp>` — Layer 2 compile-time zero-allocation `operator|` pipeline fusion (`pipe_chain_t`, `make_pipeline`, `mix_down_stage`, `mix_up_stage`, `scale_stage`, `map_stage`, `tap_stage`, `ci16_to_cf32_stage`, `cf32_to_ci16_stage`, `cu8_to_cf32_stage`).
* `<sig/runtime.hpp>` — Layer 3 hosted streaming runtime (`vm_ring_buffer_t<T>`, `stream_tag_t`, `tag_ring_t`, `channel_t<T>`, `flowgraph_t`).
* `<sig/io.hpp>` — Zero-dependency SDR & audio I/O (`iq_file_reader_t` / `iq_file_writer_t`, `wav_reader_t` / `wav_writer_t`, `sigmf_metadata_t` / `sigmf_reader_t` / `sigmf_writer_t`).

---

## 1. Layer 2: Compile-Time L1-Tiled `operator|` Pipelines

Standard GNU Radio graphs copy samples into shared ring buffers between every tiny block, thrashing L1/L2 caches on every hop. Layer 2 in `sigcpp` (`<sig/pipe.hpp>`) fuses arbitrary chains of DSP stages directly via C++23 `operator|`:

* **L1-cache resident**: Intermediate buffers (`static_buffer_t<MidT, TileN>`, default `512` samples = 4 KB for `complex<float>`) live on the stack inside `process()` and stay completely inside L1d cache across all stages.
* **Full tiles at every stage**: a stage runs when its input tile is full (or everything upstream has drained), so the stages after a ×4 decimator see 512-sample calls, not 128. A stage that takes only part of its tile keeps the rest for its next run, and every sample a call admits is through the chain by the time it returns, so nothing is held between calls.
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

**Measured cost.** A pipe is not faster than calling the same blocks yourself over chunks of 1024 samples or more: on the benchmark chains it takes 8–20% longer, because it runs every stage on a 512-sample tile where block by block runs each once per chunk. A stage after a decimator still gets full 512-sample tiles: the pipe runs a stage only once its input tile is full. A larger tile (`make_pipeline<2048>`) closes most of the gap, at four times the stack. Against liquid-dsp the same chains are 3–5× faster either way. See [Benchmarks](benchmarks.md#2-chains-sigpipe-vs-block-by-block-vs-liquid).

When `out` is exactly full a pipe may stop a few inputs short -- it admits input only while it can prove room for everything that input may become -- and reports them as not consumed, for the next call.

When every stage supports `.step(x)` (for instance `biquad_sos_t | scale_stage | map_stage`), `chain.step(x)` also evaluates a single sample completely in registers. Call `make_pipeline<TileN>(s0, s1, ...)` to choose a custom L1 tile size (e.g., `64` or `1024`).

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
