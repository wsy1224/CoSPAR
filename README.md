# CoSPAR

Reference C++17 / AVX-512 implementation for the paper **"CoSPAR: Convolutional Amortized FHEW Bootstrapping from Sparse Secrets"**, providing **CoSPAR-S** (shift-based) and **CoSPAR-B** (bucket-based) amortized programmable bootstrapping for packed RLWE ciphertexts under sparse binary and ternary secrets.

## Requirements

- C++17 compiler (`g++` or `clang++`) and GNU `make`
- Linux `x86_64` with AVX-512 and VAES recommended for full performance
  - AVX2-only fallback: `make FFT_LIB=spqlios A_PRNG=none ENABLE_VAES=false`
  - Portable / non-`x86_64` fallback: `make PORTABLE_BUILD=1`
- [MOSFHET](https://github.com/antoniocgj/MOSFHET) backend — **vendored in-tree at `./mosfhet`** (Apache-2.0, unmodified), so no separate checkout or download is needed. To build against an external copy instead: `make MOSFHET_DIR=/path/to/MOSFHET`

## Build & Run

```bash
# Build (override MOSFHET_DIR if MOSFHET is located elsewhere)
make
# make MOSFHET_DIR=/path/to/mosfhet

# Run unit & 3-round chained PBS integration tests
make test
# or: ./run.sh test

# Run benchmarks (CoSPAR-S main / compact / arbitrary-support, and CoSPAR-B main)
./run.sh bench

# Run endpoint noise & DFR validation
./run.sh validate

# Build, test, and run all benchmarks
./run.sh all
```

Individual CLIs also support selecting presets and writing JSON summaries:

```bash
./build/bench_cospar_s --all-main [--all-compact | --all-arb | --preset <id>] [--validate] [--json-out <file>]
./build/bench_cospar_b --all-main [--preset <id>] [--validate] [--json-out <file>]
```

## Acknowledgments

This codebase was developed with the help of ChatGPT 6 Astra and Gemini 4 Carbon. It builds on the [MOSFHET](https://github.com/antoniocgj/MOSFHET) library.

## License

CoSPAR is released under the Apache License 2.0 — see [LICENSE](LICENSE).
The vendored `mosfhet/` tree keeps its own Apache-2.0 license (`mosfhet/LICENSE`); attribution details are in [NOTICE](NOTICE).
