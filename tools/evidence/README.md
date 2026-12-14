# Evidence harness

Measures what a change did to speed and to output, with the same benchmark
source compiled against each library version, so the only thing that differs
between two timings is the library.

| File | What it does |
|---|---|
| `evidence.cpp` | The modes: element-wise kernels, filters, resamplers, demappers, loops, FFTs. `list`, `time <mode> <batch ms> <batches>`, `dump <mode> <file>`, `run <mode> <calls>`. |
| `build.sh <commit> <dir>` | Exports the commit with `git archive`, builds its library for x86-64 and the Cortex-A53 with the same CMake settings for every commit, then the harness against it with a user's CMake Release flags (`-O3 -DNDEBUG -std=gnu++23`; `-mcpu=cortex-a53` for the board). |
| `run.sh <prefix> <rounds> <cpu> <versions>...` | One process per round, mode and version, the versions in a new random order for every mode so drift in clock or temperature falls on all of them alike. Prints raw ns/item per batch. |
| `rounds.sh <prefix> <rounds> <cpu> <raw> <env> <versions>...` | `run.sh` a round at a time, logging the core's clock, governor and temperatures before each round. |
| `analyze.py <raw> <old> <mid> <new>` | Median over rounds of each round's median batch, the spread, and speedups with a range from the worst and best rounds; a range that includes 1.00 is reported as no change. |
| `compare.py <dir> <base> <new>` | Output of each mode from two versions: bit-identical or not, how many values differ, largest difference relative to the base output's RMS. |
| `survey.sh <binary> <items>`, `survey_parse.py` | Cortex-A53 PMU counts per item (cycles, instructions, L1D and L2 refills, mispredicts), with a zero-call run subtracted so setup drops out. |

Reproduce, from the repository root:

```bash
W=/tmp/sigcpp-evidence; mkdir -p $W
for c in 04ef71d 88c06c6 1a51332; do tools/evidence/build.sh $c $W; done
cd $W && cp $OLDPWD/tools/evidence/run.sh . && ./run.sh ev-x86 7 2 04ef71d 88c06c6 1a51332 > raw-x86.txt
python3 $OLDPWD/tools/evidence/analyze.py raw-x86.txt 04ef71d 88c06c6 1a51332
```

The results of the run this was written for, with its raw data, are in
[docs/performance_evidence.md](../../docs/performance_evidence.md).
