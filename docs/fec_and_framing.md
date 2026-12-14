# Forward error correction & framing (`<sig/fec.hpp>`)

`sigcpp` includes a complete, MIT-licensed Forward Error Correction (FEC) and bit-framing suite spanning bit-packers, hardware-accelerated CRCs, scramblers, block/convolutional/QPP interleavers, multi-ISA SIMD Viterbi, Reed-Solomon & binary BCH, 3GPP LTE BCJR Turbo, IEEE 802.11 Quasi-Cyclic LDPC, and 5G-style CRC-Aided Successive Cancellation List (CA-SCL) Polar codes.

All encoders and decoders adhere to the library-wide real-time contract: **zero dynamic heap allocations** during steady-state `encode()`, `decode()`, `compute()`, `interleave()`, and `deinterleave()`, and seamless interop with `sig::llr8_t` / `float` soft demappers (`L > 0` favours bit **`0`**, `L < 0` favours bit **`1`**). `L == 0` is an erasure, as depuncturing and rate dematching mark the bits they never received, and the turbo, LDPC and polar decoders read a NaN as one too: the commonest source is 0/0 in a demapper, a sample on the decision boundary with no noise. `±inf` is a valid way to mark a known bit.

---

## 1. Bit packing, LLR utilities & error counting (`<sig/fec/bits.hpp>`)

* **`pack_bits(bits, bytes, order)`** / **`unpack_bits(bytes, bits, order)`**: `constexpr` conversion between unpacked `{0, 1}` bit arrays and packed byte buffers in `bit_order_e::msb_first` (network / 3GPP / DVB) or `bit_order_e::lsb_first` (UART / IEEE 802.15.4) order, including non-byte-multiple bit counts.
* **`hard_decide(llrs, bits)`**: slices `llr8_t` or `float` soft decisions (`llr < 0 ? 1 : 0`).
* **`bits_to_llr8(bits, llrs, magnitude)`**: maps hard `{0, 1}` bits to ideal `llr8_t` soft values (`+magnitude` / `-magnitude`).
* **`count_bit_errors(a, b)`**: `constexpr` Hamming bit-error counter.

---

## 2. Parameterized `constexpr` & CLMUL/SSE4.2 CRCs (`<sig/fec/crc.hpp>`)

`crc_t<Width, Poly, Init, RefIn, RefOut, XorOut>` supports any CRC width in `[1, 64]` following the Rocksoft / parametrized catalogue model:

* Evaluates at `constexpr` compile time via a 256-entry Sarwate table (`compute(bytes)` or streaming `update(bytes)` + `finalize()`).
* Transparently accelerates **`crc32_t`** (IEEE 802.3 `0x04C11DB7`) via 4-way 128-bit **PCLMULQDQ** carryless-multiplication folding and **`crc32c_t`** (Castagnoli `0x1EDC6F41`) via the SSE4.2 **`crc32`** instruction, run as three interleaved streams from 384 bytes up to hide its latency (AVX2 and AVX-512 targets), selected at runtime.
* Supports bit-accurate transport-block CRCs of arbitrary bit width (including 3GPP 5G NR 6-bit and 11-bit CRCs) via `compute_bits(bits)`, `attach_bits(payload_bits, frame_out)`, and `check_bits(frame_bits)`.

Built-in presets include `crc8_smbus_t`, `crc16_ccitt_false_t`, `crc16_xmodem_t`, `crc16_arc_t`, `crc24a_lte_t`, `crc24b_lte_t`, `crc24_openpgp_t`, `crc32_t`, `crc32c_t`, `crc64_xz_t`, `crc6_nr_t`, and `crc11_nr_t`.

```cpp
#include <sig/fec.hpp>

// Byte-oriented CRC-32 (compile-time or PCLMULQDQ-accelerated runtime):
uint32_t c32 = sig::crc32_t::compute(packet_bytes);

// Bit-level 24-bit 3GPP transport-block CRC attachment & verification:
(void)sig::crc24a_lte_t::attach_bits(payload_bits, tb_with_crc);
bool ok = sig::crc24a_lte_t::check_bits(tb_with_crc);
```

---

## 3. Additive & self-synchronizing LFSR scramblers (`<sig/fec/scrambler.hpp>`)

* **`additive_scrambler_t`**: Frame-synchronous PRBS scrambler/descrambler (`process_bits`, `process_bytes`, and soft-domain `descramble_llrs` which flips LLR signs where PRBS bit == `1`). Presets: `ieee80211()`, `dvb()` (DVB energy dispersal, starting 03 F6 08 34), `ccsds()`, `prbs15()`, `prbs23()` (ITU-T O.150, inverted as O.150 sends them; `prbs_output_e::direct` for the generator output).
* **`multiplicative_scrambler_t`**: Self-synchronizing LFSR scrambler/descrambler (`scramble_bits`, `descramble_bits`) requiring no frame-sync reset (`g3ruh()`, `itu_v34()`).

---

## 4. Block, Forney convolutional & 3GPP QPP interleavers (`<sig/fec/interleaver.hpp>`)

All interleavers are templated over element type `T` so they work identically on unpacked bits (`uint8_t`), soft LLRs (`llr8_t`, `float`), or complex IQ symbols:

* **`static_block_interleaver_t<Rows, Cols>`** & **`block_interleaver_t`**: `constexpr`-capable matrix write-by-row, read-by-column interleaving.
* **`convolutional_interleaver_t<T>`**: DVB-style Forney triangular FIFO delay-line streaming interleaver (`interleave_dir_e::interleave`) and complementary deinterleaver (`interleave_dir_e::deinterleave`) with constant end-to-end latency `pair_delay() == B * (B - 1) * M`.
* **`qpp_interleaver_t`**: 3GPP TS 36.212 contention-free Quadratic Permutation Polynomial $\pi(i) = (f_1 i + f_2 i^2) \bmod K$ with built-in LTE block-size lookup (`lookup_lte_qpp(K)` for $K \in [40, 6144]$) plus automatic bijection validation for custom `(K, f1, f2)`.

---

## 5. Convolutional codes, puncturing & SIMD Viterbi (`<sig/fec/viterbi.hpp>`)

* **`conv_code_spec_t`** & **`conv_encoder_t`**: Feed-forward convolutional codes for constraint lengths $K \in [3, 9]$ (`4..256` states), rates $1/2, 1/3, 1/4$, output stream inversion masks, and `conv_term_e::zero_tailed`, `truncated`, or `tail_biting` termination. Presets: `conv_presets::wlan_k7_r12()`, `ccsds_k7_r12()`, `gsm_k5_r12()`, `lte_k7_r13()`, `nasa_k9_r12()`.
* **`puncture_pattern_t`**: Periodic puncturing (`puncture_bits`) and zero-erasure LLR depuncturing (`depuncture`) with presets `ieee80211_r23()`, `ieee80211_r34()`, `ieee80211_r56()`, `dvb_r78()`.
* **`viterbi_decoder_t`**: Pre-allocates trellis state once in `configure(spec, max_info_bits)` and runs its forward recursion in one call to `sig::simd::viterbi_forward` (`PSHUFB`/`VPSHUFB`/`VTBL` 16-entry LUT + saturating `int16_t` ACS butterflies across SSE4.1, AVX2, AVX-512, and ARM64 NEON; one lookup per butterfly when every generator taps both ends of the register, and decisions packed one bit per state), supporting `decode(llr8_span, out)` and `decode(f32_span, out)` (overloaded on the LLR type, as every soft decoder is), `decode_hard(bit_span, out)`, and **Wrap-Around Viterbi (WAVA)** for 3GPP tail-biting codes.

```cpp
#include <sig/fec.hpp>

auto spec = sig::conv_presets::wlan_k7_r12();
sig::conv_encoder_t enc(spec);
sig::viterbi_decoder_t dec(spec, /*max_info_bits=*/2048);

const std::size_t k = 1024;
sig::aligned_buffer_t<uint8_t> tx_bits(k);
sig::aligned_buffer_t<uint8_t> coded(enc.coded_length(k));
sig::aligned_buffer_t<sig::llr8_t> rx_llrs(coded.size());
sig::aligned_buffer_t<uint8_t> rx_bits(k);

(void)enc.encode(tx_bits.span(), coded.span());
// ... modulate -> channel -> demodulate_llr8 into rx_llrs ...
(void)dec.decode(rx_llrs.span(), rx_bits.span());
```

---

## 6. Galois Fields, Reed-Solomon & binary BCH (`<sig/fec/reed_solomon.hpp>`)

* **`gf2m_t<M, PrimPoly>`**: Compile-time `GF(2^M)` log/antilog arithmetic for $M \in [3, 8]$ (`gf16_t`, `gf32_t`, `gf64_t`, `gf128_t`, `gf256_ieee_t`, `gf256_ccsds_t`).
* **`reed_solomon_t<M, T_Corr, PrimPoly, Fcr>`**: Systematic `constexpr`-capable RS encoder and Berlekamp-Massey + Chien + Forney decoder supporting full error + erasure decoding ($2 E_{\text{err}} + E_{\text{erase}} \le 2 t$) and shortened blocks `RS(N_MAX - s, K_MAX - s)` with zero heap allocations. Standard aliases: `rs_255_223_dvb_t`, `rs_255_223_ccsds_t`, `rs_255_239_t`.
* **`bch_codec_t<M, T_Corr, PrimPoly>`**: Narrow-sense binary BCH codec whose minimal-polynomial LCM generator $g(x) \in \mathbb{F}_2[x]$ is constructed automatically at compile time from cyclotomic cosets (`bch_15_7_t`, `bch_31_21_t`, `bch_63_45_t`, `bch_127_106_t`, `bch_255_231_t`).

```cpp
sig::aligned_buffer_t<uint8_t> msg(188); // e.g. 188-byte MPEG-TS packet (shortened from 239)
sig::aligned_buffer_t<uint8_t> cw(204);  // 188 + 16 parity bytes (RS(204, 188), t = 8)

(void)sig::rs_255_239_t::encode(msg.span(), cw.span());
// In-place decode (optionally passing known erasure positions):
if (auto fixed = sig::rs_255_239_t::decode(cw.span()); fixed)
{
  // *fixed symbols repaired; cw.span().first(188) holds the clean payload
}
```

---

## 7. 3GPP LTE BCJR Turbo codes (`<sig/fec/turbo.hpp>`)

`turbo_encoder_t` and `turbo_decoder_t` implement the 3GPP TS 36.212 rate-1/3 Parallel Concatenated Convolutional Code ($G(D) = [1, (1 + D + D^3)/(1 + D^2 + D^3)]$) with QPP interleaving and dual 3-step trellis termination (`3 * K + 12` coded bits):

* Supports both fast **Normalized Max-Log-MAP** (`log_map_e::max_log`, the default, 0.75 extrinsic scaling) and **Log-MAP** (`log_map_e::exact`), dispatched through single-register 8-state `sig::simd::turbo_lte_siso_f32` kernels on AVX2.
* Early-stopping cross-constituent hard-decision agreement check exits automatically once converged.

```cpp
sig::turbo_encoder_t t_enc(/*lte_block_size=*/1024);
sig::turbo_decoder_t t_dec(/*lte_block_size=*/1024);

(void)t_enc.encode(info_bits.span(), coded_bits.span());
auto stats = t_dec.decode(rx_llrs.span(), decoded_bits.span(), /*max_iterations=*/6);
```

### Choosing a turbo decoder

One decoder object offers six ways to decode. They differ in speed, latency and coding gain, and the fastest is not always the right one:

| method | what it is | use it for |
|---|---|---|
| `decode` (float) | Max-Log-MAP, one frame at a time | the reference: full coding gain, one frame in and out |
| `decode(..., log_map_e::exact)` | exact Log-MAP | sensitivity-limited links where 0.1–0.2 dB is worth about 1.2× the time (AVX2; 3× on SSE4.1) |
| `decode_batch` | float Max-Log-MAP, 8 frames in the 8 lanes | throughput with exactly `decode`'s coding gain, when you have 8 frames to hand |
| `decode_batch(..., log_map_e::exact)` | exact Log-MAP, 8 frames in the 8 lanes | exact Log-MAP's coding gain in a third of max-log `decode`'s time, when you have 8 frames to hand |
| `decode_batch_i16` | int16, 16 frames in the 16 lanes | throughput: the fastest on AVX2, about 1.3× `decode_batch`, at nearly `decode`'s coding gain, where 16 frames come together |
| `decode_windowed` | int16, one frame cut into 16 windows | latency: near batch speed on a single frame, at some coding gain |

All need `configure_lte(k, sig::batch_e::enabled)` except `decode`. Measured on one P-core (AVX2), 6 iterations, 1024 frames per point, BLER (frame error rate) and µs per frame. The µs/frame column comes from one later run that timed all six on the same 256 frames per point, best of 5 passes:

| K = 1408 | 0.5 dB | 0.75 dB | 1.0 dB | µs/frame |
|---|---:|---:|---:|---:|
| `decode` | 0.28 | 0.041 | 0.0010 | 227–286 |
| `decode`, exact | 0.13 | 0.0098 | 0 | 185–194 |
| `decode_batch`, exact | 0.11 | 0.0078 | 0 | 91–93 |
| `decode_batch` | 0.28 | 0.036 | 0.0039 | 59–72 |
| `decode_batch_i16` | 0.28 | 0.044 | 0.0010 | 53–66 |
| `decode_windowed` | 0.39 | 0.076 | 0.0029 | 72–77 |
| turbofec | 0.77 | 0.34 | 0.061 | 173–185 |

| K = 6144 | 0.25 dB | 0.5 dB | 0.75 dB | µs/frame |
|---|---:|---:|---:|---:|
| `decode` | 0.96 | 0.25 | 0.0020 | 1256–1309 |
| `decode`, exact | 0.65 | 0.017 | 0 | 854–864 |
| `decode_batch`, exact | 0.64 | 0.023 | 0 | 409–411 |
| `decode_batch` | 0.95 | 0.25 | 0.0059 | 356–371 |
| `decode_batch_i16` | 0.97 | 0.25 | 0.0020 | 279–283 |
| `decode_windowed` | 0.98 | 0.32 | 0.0029 | 352–368 |
| turbofec | 1.00 | 0.98 | 0.36 | 806–820 |

The `decode_batch`, exact rows come from a later run with different noise, in which `decode_batch` (max-log) took 35 µs a frame at K = 1408 and 176–180 at K = 6144: compare its time within that run. It runs the recursion on probabilities rather than their logarithms (normalized MAP), so exact Log-MAP's max* becomes an addition; on the same frames it decodes every bit as the log-domain kernel did, which took 6000 µs a frame at K = 1408. The `decode`, exact times come from another run, 300 frames at 0.25 and 0.5 dB, in which `decode` took 154–157 µs a frame at K = 1408 and 701–711 at K = 6144. It runs the same recursion with the eight states in one register and the forward and backward recursions side by side, and on the same frames decodes every bit as the log-domain kernel did, which took 1560–1880 and 6400–9600 µs a frame in that run. The `decode_batch` error rates come from a separate run with different noise; it runs `decode`'s algorithm, and on the same frames the two agree to within that run's sampling spread (1024 frames). The other rows share one run.

**The windowed decoder's loss grows with fewer iterations.** Each window starts from its neighbours' edge metrics of the previous iteration, so every iteration also refines the window boundaries. At K = 1408 and 1 dB, with 4 iterations instead of 6, `decode` gives a BLER of 0.034 and `decode_windowed` 0.13: a quarter of a dB, where at 6 iterations it is a few hundredths. Give the windowed decoder at least 6 iterations, or use the batch decoder if frames can wait for each other.

The decoders stop early once the two constituent decoders agree on every bit, so the time per frame falls as the SNR rises; a CRC stop hook (`lte_crc24b_stop_hook()`) makes that check exact.

---

## 8. Quasi-Cyclic LDPC & Layered Min-Sum (`<sig/fec/ldpc.hpp>`)

* **`qc_ldpc_code_t`**: Expands compact `M_b x N_b` circulant shift matrices (`expansion_z = Z`) into CSR check-node graphs. Includes built-in **IEEE 802.11n/ac/ax (`N = 648, Z = 27`)** presets (`wlan_ldpc_rate_e::r1_2`, `r2_3`, `r3_4`, `r5_6`) with $\mathcal{O}(N)$ linear-time dual-diagonal systematic encoding, plus an automatic Gauss-Jordan $\mathbb{F}_2$ systematic generator fallback for arbitrary user QC-LDPC matrices.
* **`ldpc_decoder_t`**: **Horizontal Layered Normalized / Offset Min-Sum** belief-propagation decoder (`norm_factor = 0.75f`, configurable `offset_beta`) with `sig::simd::ldpc_qc_layer_f32` multi-ISA vectorization across circulant expansion $Z$ (AVX-512, AVX2, SSE4.1, ARM64 NEON) and per-iteration syndrome early stopping.

```cpp
sig::qc_ldpc_code_t wifi_ldpc(sig::wlan_ldpc_rate_e::r1_2); // N = 648, K = 324
sig::ldpc_decoder_t ldpc_dec(wifi_ldpc);

(void)wifi_ldpc.encode(tx_324.span(), cw_648.span());
auto res = ldpc_dec.decode(wifi_ldpc, rx_llrs_648.span(), rx_324.span(), /*max_iterations=*/15);
// res->syndrome_valid == true, res->iterations_used
```

---

## 9. Polar & CRC-Aided Successive Cancellation List (`<sig/fec/polar.hpp>`)

* **`polar_code_t`**: Power-of-two Arikan Polar codes ($N = 2^n$) with Bhattacharyya channel polarization construction, embedded outer CRC framing (`polar_crc_e::none`, `crc8`, `crc11`, `crc16`, `crc24c`), and $\mathcal{O}(N \log N)$ `polar_transform_inplace` encoding.
* **`polar_decoder_t`**: Pre-allocated **Fast-SSC Successive Cancellation (`list_size = 1`, Rate-0/Rate-1/Repetition/SPC)** and **CRC-Aided Successive Cancellation List (`CA-SCL`, `list_size` up to `32`, Rate-0/Repetition pruning)** decoder selecting the minimum-penalty survivor path that satisfies the outer CRC.

```cpp
sig::polar_code_t polar(/*N=*/256, /*K=*/128, sig::polar_crc_e::crc11, /*design_snr_db=*/2.5);
sig::polar_decoder_t scl(polar, /*max_list_size=*/8);

(void)polar.encode(tx_128.span(), cw_256.span());
auto st = scl.decode(polar, rx_llrs_256.span(), rx_128.span(), /*list_size=*/8);
// st->crc_passed == true
```
