// Evidence harness: one source, compiled unchanged against several versions of
// sigcpp, so a timing difference is the library's and nothing else.
//
//   evidence list
//   evidence time <mode> <batch_ms> <batches>   -> one line: mode, ns/item for each batch
//   evidence dump <mode> <file>                 -> the mode's output bytes after 3 calls on fresh objects
//
// Every mode runs on the same seeded input in every version. Stateful blocks
// (loops, filters) run in steady state: the time is per call on a block that
// has already processed earlier calls, as in a stream.
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <map>
#include <memory>
#include <random>
#include <string>
#include <vector>

using namespace sig;
using cf = std::complex<float>;

namespace
{
volatile float g_sink;

struct ev_mode_t
{
  std::size_t items;           // items one call processes (samples, symbols, bits)
  std::function<void()> fn;    // one call
  const void* out;             // what the call writes
  std::size_t out_bytes;
};

constexpr std::size_t N = 16384;

struct world_t
{
  aligned_buffer_t<cf> a{N}, b{N}, out{N * 4};
  aligned_buffer_t<float> mag{N};
  std::vector<float> msg = std::vector<float>(N);
  aligned_buffer_t<llr8_t> llr{N * 6};
  std::vector<std::uint8_t> bits = std::vector<std::uint8_t>(N * 6);
  aligned_buffer_t<cf> big{262144}, bigo{262144};
  float scalar_out[2]{};

  polyphase_resampler_t<cf> res34{3, 4, 16, 80.0};
  polyphase_resampler_t<cf> res32;
  arbitrary_resampler_t<cf> arb;
  biquad_sos_t<cf, 8> sos6;
  qam_modem_t<float, 64> q64;
  qam_modem_t<float, 16> q16;
  costas_loop_t<float> costas{costas_mode_e::qpsk, 0.02};
  symbol_sync_gardner_t<float> gard{4.0, 0.01};
  aligned_buffer_t<cf> zc{63};
  std::unique_ptr<frame_correlator_t<float>> corr;
  cma_equalizer_t<float> cma{11, 0.01f, 1.0f};
  agc_t<cf> agc{1.0f, 0.01f};
  fm_modulator_t<float> fmm{0.3f};
  fft_plan_t<float> f4k, f64k;
  // Added 2026-12-15, second round: modes the later changes touch.
  fft_plan_t<float> f240, f1k, f256k;
  polyphase_resampler_t<cf> res160;
  qc_ldpc_code_t ldpc_code{wlan_ldpc_rate_e::r1_2};
  ldpc_decoder_t ldpc{ldpc_code};
  std::vector<float> ldpc_llr = std::vector<float>(648);
  std::vector<std::uint8_t> ldpc_bits = std::vector<std::uint8_t>(324);
  // Added 2026-12-16: double-precision FFTs and mixed-radix lengths, for the
  // four-step, scalar-double and split real/imaginary changes.
  aligned_buffer_t<std::complex<double>> dbig{65536}, dbigo{65536};
  std::map<std::size_t, std::unique_ptr<fft_plan_t<float>>> fplans;
  std::map<std::size_t, std::unique_ptr<fft_plan_t<double>>> dplans;

  world_t()
  {
    std::mt19937 rng(7);
    std::uniform_real_distribution<float> d(-0.9f, 0.9f);
    for (std::size_t i = 0; i < N; ++i)
    {
      a[i] = {d(rng), d(rng)};
      b[i] = {d(rng), d(rng)};
      mag[i] = 0.5f + 0.5f * d(rng);
      msg[i] = 0.7f * std::sin(0.0628f * static_cast<float>(i));
    }
    for (std::size_t i = 0; i < 262144; ++i)
    {
      big[i] = {d(rng), d(rng)};
    }
    for (std::size_t i = 0; i < 65536; ++i)
    {
      dbig[i] = {static_cast<double>(big[i].real()), static_cast<double>(big[i].imag())};
    }
    // Pure noise: the decoder never converges, so every call runs all its
    // iterations.
    for (auto& l : ldpc_llr)
    {
      l = 4.0f * d(rng);
    }
    (void)res32.configure(3, 2, 16, 60.0);
    (void)arb.configure(1.5, 16, 64, 60.0);
    (void)design_butterworth_lowpass<cf, 8>(6, 0.15, sos6);
    (void)fill_zadoff_chu<float>(1, zc.span());
    corr = std::make_unique<frame_correlator_t<float>>(zc.span(), 0.75f);
    (void)f4k.configure(4096);
    (void)f64k.configure(65536);
    (void)f240.configure(240);
    (void)f1k.configure(1024);
    (void)f256k.configure(262144);
    (void)res160.configure(160, 147, 16, 60.0);
  }
};

auto make_modes(world_t& w) -> std::map<std::string, ev_mode_t>
{
  std::map<std::string, ev_mode_t> m;
  const auto outc = [&](std::size_t n) { return std::pair<const void*, std::size_t>{w.out.data(), n * sizeof(cf)}; };
  auto add = [&](const char* name, std::size_t items, std::function<void()> fn, std::pair<const void*, std::size_t> o)
  { m[name] = ev_mode_t{items, std::move(fn), o.first, o.second}; };

  // Element-wise kernels (dispatched SIMD).
  add("cmul_16k", N, [&] { simd::complex_mul(w.a.span(), w.b.span(), w.out.span().first(N)); }, outc(N));
  add("cmul_1k", 1024, [&] { simd::complex_mul(w.a.span().first(1024), w.b.span().first(1024), w.out.span().first(1024)); }, outc(1024));
  add("cconjmul_1k", 1024, [&] { simd::complex_conj_mul(w.a.span().first(1024), w.b.span().first(1024), w.out.span().first(1024)); }, outc(1024));
  add("cmagsq_1k", 1024, [&] { simd::complex_mag_sq(w.a.span().first(1024), w.mag.span().first(1024)); },
      {w.mag.data(), 1024 * sizeof(float)});
  add("cscale_1k", 1024, [&] { simd::complex_scale(w.a.span().first(1024), 0.7f, w.out.span().first(1024)); }, outc(1024));
  add("window_1k", 1024, [&] { simd::apply_window(w.a.span().first(1024), w.mag.span().first(1024), w.out.span().first(1024)); }, outc(1024));
  add("dot_cc_1k", 1024, [&] { const cf r = simd::dot_product(w.a.span().first(1024), w.b.span().first(1024)); w.scalar_out[0] = r.real(); w.scalar_out[1] = r.imag(); },
      {w.scalar_out, sizeof w.scalar_out});
  add("dot_conj_1k", 1024, [&] { const cf r = simd::dot_conj_product(w.a.span().first(1024), w.b.span().first(1024)); w.scalar_out[0] = r.real(); w.scalar_out[1] = r.imag(); },
      {w.scalar_out, sizeof w.scalar_out});
  add("dot_cf_1k", 1024, [&] { const cf r = simd::dot_product(w.a.span().first(1024), std::span<const float>(w.mag.span().first(1024))); w.scalar_out[0] = r.real(); w.scalar_out[1] = r.imag(); },
      {w.scalar_out, sizeof w.scalar_out});

  // Filters and resamplers (items = input samples).
  add("resamp_3_4", N, [&] { (void)w.res34.process(w.a.span(), w.out.span()); }, outc(N * 3 / 4));
  add("resamp_3_2", N, [&] { w.res32.reset(); (void)w.res32.process(w.a.span(), w.out.span()); }, outc(N * 3 / 2));
  add("resamp_arb_x1p5", N, [&] { w.arb.reset(); (void)w.arb.process(w.a.span(), w.out.span()); }, outc(N * 3 / 2 - 64));
  add("iir_sos6", N, [&] { (void)w.sos6.process(w.a.span(), w.out.span().first(N)); }, outc(N));

  // Modems (items = symbols).
  add("qam64_llr8", N, [&] { (void)w.q64.demodulate_llr8(w.a.span(), 0.05f, 8.0f, w.llr.span()); }, {w.llr.data(), N * 6 * sizeof(llr8_t)});
  add("qam16_llr8", N, [&] { (void)w.q16.demodulate_llr8(w.a.span(), 0.05f, 8.0f, w.llr.span().first(N * 4)); }, {w.llr.data(), N * 4 * sizeof(llr8_t)});
  add("qam64_hard", N, [&] { (void)w.q64.demodulate_hard(w.a.span(), w.bits); }, {w.bits.data(), N * 6});
  add("qam16_hard", N, [&] { (void)w.q16.demodulate_hard(w.a.span(), std::span(w.bits).first(N * 4)); }, {w.bits.data(), N * 4});
  add("fm_modulate", N, [&] { w.fmm.reset(); (void)w.fmm.process(w.msg, w.out.span().first(N)); }, outc(N));

  // Synchronization and gain (items = samples).
  add("agc", N, [&] { (void)w.agc.process(w.a.span(), w.out.span().first(N)); }, outc(N));
  add("cma_11", N, [&] { (void)w.cma.process(w.a.span(), w.out.span().first(N)); }, outc(N));
  add("costas_qpsk", N, [&] { (void)w.costas.process(w.a.span(), w.out.span().first(N)); }, outc(N));
  add("gardner", N, [&] { (void)w.gard.process(w.a.span(), w.out.span().first(N)); }, outc(N / 4));
  add("zc63_correlate", 4096, [&] { const auto h = w.corr->find_best(w.a.span().first(4096)); w.scalar_out[0] = h.score; w.scalar_out[1] = static_cast<float>(h.end_sample_index); },
      {w.scalar_out, sizeof w.scalar_out});

  // FFT (items = points).
  add("fft_4096", 4096, [&] { (void)w.f4k.forward(w.big.span().first(4096), w.bigo.span().first(4096)); }, {w.bigo.data(), 4096 * sizeof(cf)});
  add("fft_65536", 65536, [&] { (void)w.f64k.forward(w.big.span().first(65536), w.bigo.span().first(65536)); }, {w.bigo.data(), 65536 * sizeof(cf)});
  add("fft_240", 240, [&] { (void)w.f240.forward(w.big.span().first(240), w.bigo.span().first(240)); }, {w.bigo.data(), 240 * sizeof(cf)});
  add("fft_1024", 1024, [&] { (void)w.f1k.forward(w.big.span().first(1024), w.bigo.span().first(1024)); }, {w.bigo.data(), 1024 * sizeof(cf)});
  add("fft_262144", 262144, [&] { (void)w.f256k.forward(w.big.span(), w.bigo.span()); }, {w.bigo.data(), 262144 * sizeof(cf)});
  add("resamp_160_147", N, [&] { w.res160.reset(); (void)w.res160.process(w.a.span(), w.out.span()); }, outc(N * 160 / 147));
  // Float FFTs at mixed-radix lengths, and double FFTs (items = points).
  for (const std::size_t n : {std::size_t{1280}, std::size_t{13122}, std::size_t{54675}})
  {
    auto& p = w.fplans[n];
    p = std::make_unique<fft_plan_t<float>>();
    (void)p->configure(n);
    const std::string name = "fft_" + std::to_string(n);
    fft_plan_t<float>* pp = p.get();
    add(name.c_str(), n, [&w, pp, n] { (void)pp->forward(w.big.span().first(n), w.bigo.span().first(n)); },
        {w.bigo.data(), n * sizeof(cf)});
  }
  for (const std::size_t n : {std::size_t{32}, std::size_t{30}, std::size_t{97}, std::size_t{300}, std::size_t{490},
                              std::size_t{1024}, std::size_t{3840}, std::size_t{12250}, std::size_t{65536}})
  {
    auto& p = w.dplans[n];
    p = std::make_unique<fft_plan_t<double>>();
    (void)p->configure(n);
    const std::string name = "fftd_" + std::to_string(n);
    fft_plan_t<double>* pp = p.get();
    add(name.c_str(), n, [&w, pp, n] { (void)pp->forward(w.dbig.span().first(n), w.dbigo.span().first(n)); },
        {w.dbigo.data(), n * sizeof(std::complex<double>)});
  }
  // Items = code bits times the 10 iterations every call runs.
  add("ldpc_648_10it", 6480, [&] { (void)w.ldpc.decode(w.ldpc_code, w.ldpc_llr, w.ldpc_bits, 10); }, {w.ldpc_bits.data(), w.ldpc_bits.size()});
  return m;
}
} // namespace

int main(int argc, char** argv)
{
  if (argc < 2)
  {
    std::puts("usage: evidence list | time <mode> <batch_ms> <batches> | dump <mode> <file>");
    return 1;
  }
  const std::string cmd = argv[1];
  auto w = std::make_unique<world_t>();
  auto modes = make_modes(*w);
  if (cmd == "list")
  {
    for (const auto& [k, v] : modes)
    {
      std::printf("%s %zu\n", k.c_str(), v.items);
    }
    return 0;
  }
  if (argc < 3 || modes.find(argv[2]) == modes.end())
  {
    std::fprintf(stderr, "unknown mode\n");
    return 1;
  }
  ev_mode_t& m = modes.at(argv[2]);
  if (cmd == "dump" && argc >= 4)
  {
    for (int i = 0; i < 3; ++i)
    {
      m.fn();
    }
    std::FILE* f = std::fopen(argv[3], "wb");
    std::fwrite(m.out, 1, m.out_bytes, f);
    std::fclose(f);
    return 0;
  }
  if (cmd == "run" && argc >= 4)
  {
    // Fixed work for counters: 20 warm-up calls, then <calls> calls. Run once
    // with 0 calls and subtract to leave only the measured calls.
    for (int i = 0; i < 20; ++i)
    {
      m.fn();
    }
    const long calls = std::atol(argv[3]);
    for (long i = 0; i < calls; ++i)
    {
      m.fn();
    }
    float probe = 0.0f;
    std::memcpy(&probe, m.out, std::min(sizeof probe, m.out_bytes));
    g_sink = probe;
    return 0;
  }
  if (cmd == "time" && argc >= 5)
  {
    const double batch_s = std::atof(argv[3]) / 1000.0;
    const int batches = std::atoi(argv[4]);
    using clk = std::chrono::steady_clock;
    // Warm up: caches, branch predictors, and the block's state.
    const auto w0 = clk::now();
    while (std::chrono::duration<double>(clk::now() - w0).count() < 0.1)
    {
      m.fn();
    }
    std::printf("%s", argv[2]);
    for (int bt = 0; bt < batches; ++bt)
    {
      std::size_t calls = 0;
      const auto t0 = clk::now();
      double el = 0;
      do
      {
        m.fn();
        m.fn();
        calls += 2;
        el = std::chrono::duration<double>(clk::now() - t0).count();
      } while (el < batch_s);
      std::printf(" %.4f", el / static_cast<double>(calls * m.items) * 1e9);
      float probe = 0.0f;
      std::memcpy(&probe, m.out, std::min(sizeof probe, m.out_bytes));
      g_sink = probe;
    }
    std::printf("\n");
    return 0;
  }
  std::fprintf(stderr, "bad command\n");
  return 1;
}
