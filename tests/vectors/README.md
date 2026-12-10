# Golden vectors

Expected outputs from implementations other than sigcpp, checked by
`tests/reference_vectors_test.cpp` as part of `make test`. No reference
library is needed to run the tests; only to regenerate these files.

| File | Source | What it pins down |
|---|---|---|
| `turbo_encode.txt` | turbofec `lte_turbo_encode` | The LTE turbo encoder, payload and all 12 tail bits, on all 188 block sizes, which also pins every QPP (f1, f2) pair: a wrong pair still round-trips but encodes differently. |
| `turbo_rate_match.txt` | turbofec `lte_rate_match_fw` | Rate matching (TS 36.212 5.1.4.1) at E from below K to five times the codeword, every redundancy version, K = 40, 512, 1408, 6144. |
| `turbo_decode_llr8.txt` | turbofec's encoder and decoder | Noisy frames at K = 40, 1408 and 6144 that turbofec's decoder recovers; sigcpp's decoder must recover them too. |

Each file's header says exactly how its inputs are generated and its outputs
hashed. Inputs come from `std::mt19937_64`, whose output the C++ standard fixes,
so the tests regenerate them identically on every platform.

To regenerate (needs turbofec):

```sh
cmake -B build -DSIGCPP_BENCH_REFERENCE=ON
cmake --build build --target sigcpp-gen-vectors
./build/sigcpp-gen-vectors tests/vectors
```

The scrambler sequences checked alongside these are printed in their
standards (IEEE 802.11 17.3.5.5, CCSDS 131.0-B) and live in the test itself.
CRC check values on "123456789" are in `tests/fec_framing_test.cpp`.
