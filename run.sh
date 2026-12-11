#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

MODE="${1:-all}"

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1

echo "==> Building CoSPAR..."
make -j"$(nproc 2>/dev/null || sysctl -n hw.ncpu 2>/dev/null || echo 1)"

run_tests() {
  echo "==> Running CoSPAR unit & 3-round chained PBS tests..."
  ./build/test_cospar
}

run_benchmarks() {
  mkdir -p results
  echo "==> Running CoSPAR-S main benchmarks (4/6/8-bit, binary & ternary)..."
  ./build/bench_cospar_s --all-main \
    --json-out results/cospar_s_main_bench.json

  echo "==> Running CoSPAR-S 3-stage compact-key benchmarks..."
  ./build/bench_cospar_s --all-compact \
    --json-out results/cospar_s_compact_bench.json

  echo "==> Running CoSPAR-S arbitrary-support compiled benchmarks..."
  ./build/bench_cospar_s --all-arb \
    --json-out results/cospar_s_arb_bench.json

  echo "==> Running CoSPAR-B main benchmarks (4/6/8-bit, binary & ternary)..."
  ./build/bench_cospar_b --all-main \
    --json-out results/cospar_b_main_bench.json
}

run_validations() {
  mkdir -p results
  echo "==> Running CoSPAR-S endpoint noise & DFR validation..."
  ./build/bench_cospar_s --all-main --validate \
    --json-out results/cospar_s_main_validate.json

  echo "==> Running CoSPAR-B endpoint noise & DFR validation..."
  ./build/bench_cospar_b --all-main --validate \
    --json-out results/cospar_b_main_validate.json
}

case "${MODE}" in
  test)
    run_tests
    ;;
  bench)
    run_benchmarks
    ;;
  validate)
    run_validations
    ;;
  all)
    run_tests
    run_benchmarks
    if [[ "${RUN_VALIDATION:-0}" == "1" ]]; then
      run_validations
    fi
    ;;
  *)
    echo "Usage: $0 [test|bench|validate|all]"
    exit 1
    ;;
esac
