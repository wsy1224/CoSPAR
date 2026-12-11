#include "cospar_b.hpp"
#include "cospar_s.hpp"

#include <iostream>

namespace {

void test_avx512_torus_kernels() {
  cospar::CsPrng rng(true, 42);
  constexpr int N = 1024;
  TorusPolynomial p_in = polynomial_new_torus_polynomial(N);
  TorusPolynomial p_ref = polynomial_new_torus_polynomial(N);
  TorusPolynomial p_got = polynomial_new_torus_polynomial(N);

  for (int i = 0; i < N; ++i) p_in->coeffs[i] = rng();

  for (int ell : {1, 2, 6, 10}) {
    for (int base : {2, 3, 19, 22}) {
      if (ell * base >= 64) continue;
      for (int idx = 0; idx < ell; ++idx) {
        polynomial_decompose_i(p_ref, p_in, base, ell, idx);
        cospar::poly_decompose_avx512(p_got->coeffs, p_in->coeffs, N, base, ell, idx);
        for (int c = 0; c < N; ++c) {
          if (p_ref->coeffs[c] != p_got->coeffs[c]) {
            throw std::runtime_error("poly_decompose_avx512 mismatch");
          }
        }
      }
    }
  }

  for (int a : {0, 1, 7, 8, 9, 15, 16, 17, 511, 512, 1023, 1024, 1025, 1535, 2040, 2047}) {
    torus_polynomial_mul_by_xai(p_ref, p_in, a);
    cospar::poly_mul_by_xai_avx512(p_got->coeffs, p_in->coeffs, N, a);
    for (int c = 0; c < N; ++c) {
      if (p_ref->coeffs[c] != p_got->coeffs[c]) {
        throw std::runtime_error("poly_mul_by_xai_avx512 mismatch at a=" + std::to_string(a));
      }
    }

    torus_polynomial_mul_by_xai_minus_1(p_ref, p_in, a);
    cospar::poly_mul_by_xai_minus_1_avx512(p_got->coeffs, p_in->coeffs, N, a);
    for (int c = 0; c < N; ++c) {
      if (p_ref->coeffs[c] != p_got->coeffs[c]) {
        throw std::runtime_error("poly_mul_by_xai_minus_1_avx512 mismatch at a=" +
                                 std::to_string(a));
      }
    }
  }

  polynomial_permute(p_ref, p_in, 2 * N - 1);
  cospar::poly_permute_neg1_avx512(p_got->coeffs, p_in->coeffs, N);
  for (int c = 0; c < N; ++c) {
    if (p_ref->coeffs[c] != p_got->coeffs[c]) {
      throw std::runtime_error("poly_permute_neg1_avx512 mismatch");
    }
  }

  free_polynomial(p_got);
  free_polynomial(p_ref);
  free_polynomial(p_in);
  std::cout << "[PASS] AVX-512 Torus polynomial kernels bitwise match MOSFHET\n";
}

void test_outer_fft() {
  std::mt19937_64 rng(12345);
  std::uniform_real_distribution<double> dist(-1.0, 1.0);

  for (size_t M : {size_t(64), size_t(128), size_t(512)}) {
    for (size_t P : {size_t(8), size_t(16), size_t(32)}) {
      cospar::BatchedOuterFFT fft(M);
      cospar::AlignedBuffer<double> re(M * P), im(M * P);
      cospar::AlignedBuffer<double> orig_re(M * P), orig_im(M * P);
      for (size_t i = 0; i < M * P; ++i) {
        orig_re[i] = re[i] = dist(rng);
        orig_im[i] = im[i] = dist(rng);
      }

      // Full round-trip
      fft.transform_forward(re.data(), im.data(), P);
      fft.transform_inverse(re.data(), im.data(), P);
      for (size_t i = 0; i < M * P; ++i) {
        if (std::abs(re[i] - orig_re[i]) > 1e-11 || std::abs(im[i] - orig_im[i]) > 1e-11) {
          throw std::runtime_error("BatchedOuterFFT round-trip error exceeded tolerance");
        }
      }

      // Half-input forward vs full forward
      cospar::AlignedBuffer<double> h_re(M * P), h_im(M * P);
      cospar::AlignedBuffer<double> f_re(M * P), f_im(M * P);
      for (size_t i = 0; i < (M / 2) * P; ++i) {
        h_re[i] = f_re[i] = orig_re[i];
        h_im[i] = f_im[i] = orig_im[i];
      }
      for (size_t i = (M / 2) * P; i < M * P; ++i) {
        h_re[i] = 999.0;
        h_im[i] = -999.0;
        f_re[i] = 0.0;
        f_im[i] = 0.0;
      }
      fft.transform_forward_first_half(h_re.data(), h_im.data(), P);
      fft.transform_forward(f_re.data(), f_im.data(), P);
      for (size_t i = 0; i < M * P; ++i) {
        if (std::abs(h_re[i] - f_re[i]) > 1e-11 || std::abs(h_im[i] - f_im[i]) > 1e-11) {
          throw std::runtime_error("transform_forward_first_half mismatch");
        }
      }

      // Half-output inverse vs full unscaled inverse
      for (size_t i = 0; i < M * P; ++i) {
        h_re[i] = f_re[i];
        h_im[i] = f_im[i];
      }
      fft.transform_inverse_first_half_unscaled(h_re.data(), h_im.data(), P);
      fft.transform_inverse_unscaled(f_re.data(), f_im.data(), P);
      for (size_t i = 0; i < (M / 2) * P; ++i) {
        if (std::abs(h_re[i] - f_re[i]) > 1e-9 || std::abs(h_im[i] - f_im[i]) > 1e-9) {
          throw std::runtime_error("transform_inverse_first_half_unscaled mismatch");
        }
      }
    }
  }
  std::cout << "[PASS] BatchedOuterFFT full, half-forward, and half-inverse transforms exact\n";
}

void test_gap_compiler() {
  const int n = 8192;
  const int D = 1024;
  // Clustered support at [0..27] forces maximal gap > 8100.
  std::vector<int> clustered;
  for (int i = 0; i < 28; ++i) clustered.push_back(i);
  auto steps = cospar::compile_gap_steps(clustered, n, D, false);
  const size_t expected_K = 28 + n / (D - 1) + 1;
  if (steps.size() != expected_K) {
    throw std::runtime_error("unexpected compiled K");
  }
  int sum_gaps = 0, active_cnt = 0;
  for (size_t i = 0; i < steps.size(); ++i) {
    if (steps[i].gap < 0 || steps[i].gap >= D) throw std::runtime_error("gap out of [0, D)");
    if (!steps[i].active && i + 1 < steps.size()) {
      if (steps[i].gap != 0 && steps[i].gap != D - 1) {
        throw std::runtime_error("non-terminal empty step has gap outside {0, D-1}");
      }
    }
    sum_gaps += steps[i].gap;
    if (steps[i].active) ++active_cnt;
  }
  if (sum_gaps != n || active_cnt != 28 || steps.back().active) {
    throw std::runtime_error("compiled gap sequence invariant failed");
  }
  std::cout << "[PASS] Arbitrary-support fixed-length compiler invariants verified\n";
}

void run_cospar_s_chain_test(const cospar::CoSPARSConfig& cfg, uint64_t seed) {
  cospar::CsPrng rng(true, seed);
  cospar::CoSPARSEvaluator ev(cfg, rng);
  const int alphabet = 1 << cfg.precision;
  std::vector<uint64_t> lut(alphabet);
  for (int x = 0; x < alphabet; ++x) lut[x] = (5 * x + 3) & (alphabet - 1);

  TRLWE tv = trlwe_alloc_new_sample(1, cfg.N);
  cospar::build_test_vector(tv, lut, cfg.precision);
  TRLWE ct_in = trlwe_alloc_new_sample(1, cfg.n);
  TRLWE ct_out = trlwe_alloc_new_sample(1, cfg.n);

  std::vector<uint64_t> msgs(cfg.n), expected(cfg.n);
  for (int i = 0; i < cfg.n; ++i) {
    msgs[i] = rng.uniform_u32(alphabet);
    expected[i] = lut[msgs[i]];
  }
  cospar::encrypt_exact_rlwe(ct_in, msgs, ev.outer_secret(), cfg.precision,
                             std::exp2(cfg.input_sigma_bits), rng);

  cospar::EndpointStats stats;
  for (int round = 0; round < 3; ++round) {
    cospar::CoSPARSTimings t;
    ev.bootstrap_batch(ct_out, ct_in, tv, t);
    stats.observe_rlwe_output(ct_out, ev.outer_secret(), expected, cfg.N, cfg.precision);
    if (stats.decode_failures != 0 || stats.next_ms_failures != 0) {
      throw std::runtime_error("CoSPAR-S 3-round chain failure in " + cfg.name +
                               " at round " + std::to_string(round));
    }
    trlwe_copy(ct_in, ct_out);
    for (int i = 0; i < cfg.n; ++i) expected[i] = lut[expected[i]];
  }

  free_trlwe(ct_out);
  free_trlwe(ct_in);
  free_trlwe(tv);
  std::cout << "[PASS] CoSPAR-S 3-round chained PBS (" << cfg.name
            << "): 0/" << stats.samples << " errors, RMS=" << stats.rms() << "\n";
}

void run_cospar_b_chain_test(const cospar::CoSPARBConfig& cfg, uint64_t seed) {
  cospar::CsPrng rng(true, seed);
  cospar::CoSPARBEvaluator ev(cfg, rng);
  const int alphabet = 1 << cfg.precision;
  std::vector<uint64_t> lut(alphabet);
  for (int x = 0; x < alphabet; ++x) lut[x] = (5 * x + 3) & (alphabet - 1);

  TRLWE tv = trlwe_alloc_new_sample(1, cfg.N);
  cospar::build_test_vector(tv, lut, cfg.precision);
  TRLWE ct_in = trlwe_alloc_new_sample(1, cfg.n);
  TRLWE ct_out = trlwe_alloc_new_sample(1, cfg.n);

  std::vector<uint64_t> msgs(cfg.n), expected(cfg.n);
  for (int i = 0; i < cfg.n; ++i) {
    msgs[i] = rng.uniform_u32(alphabet);
    expected[i] = lut[msgs[i]];
  }
  cospar::encrypt_exact_rlwe(ct_in, msgs, ev.outer_secret(), cfg.precision,
                             std::exp2(cfg.input_sigma_bits), rng);

  cospar::EndpointStats stats;
  for (int round = 0; round < 3; ++round) {
    cospar::CoSPARBTimings t;
    ev.bootstrap_batch(ct_out, ct_in, tv, t);
    stats.observe_rlwe_output(ct_out, ev.outer_secret(), expected, cfg.N, cfg.precision);
    if (stats.decode_failures != 0 || stats.next_ms_failures != 0) {
      throw std::runtime_error("CoSPAR-B 3-round chain failure in " + cfg.name +
                               " at round " + std::to_string(round));
    }
    trlwe_copy(ct_in, ct_out);
    for (int i = 0; i < cfg.n; ++i) expected[i] = lut[expected[i]];
  }

  free_trlwe(ct_out);
  free_trlwe(ct_in);
  free_trlwe(tv);
  std::cout << "[PASS] CoSPAR-B 3-round chained PBS (" << cfg.name
            << "): 0/" << stats.samples << " errors, RMS=" << stats.rms() << "\n";
}

}  // namespace

int main() {
  try {
    test_avx512_torus_kernels();
    test_outer_fft();
    test_gap_compiler();

    {
      cospar::CoSPARSConfig c;
      c.name = "s_bounded_bin"; c.precision = 4; c.n = 1024; c.N = 1024; c.h = 24;
      c.inner_weight = 256; c.ternary = false; c.bounded_gap = true; c.gap_bits = 8;
      c.radix_bits = {4, 4}; c.window_M = 64; c.panel_P = 32;
      c.base_bits = 22; c.sign_base_bits = 22; c.auto_base_bits = 22;
      c.pack_ell = 1; c.pack_base_bits = 23; c.ks_ell = 6; c.ks_base_bits = 3;
      c.input_sigma_bits = -24.0; c.inner_sigma_bits = -50.0;
      run_cospar_s_chain_test(c, 101);

      c.name = "s_bounded_ter"; c.ternary = true;
      run_cospar_s_chain_test(c, 102);

      c.name = "s_compact3_bin"; c.ternary = false; c.radix_bits = {2, 3, 3}; c.window_M = 32;
      run_cospar_s_chain_test(c, 103);

      c.name = "s_arb_fused_bin"; c.ternary = false; c.bounded_gap = false; c.h = 12;
      c.radix_bits = {4, 4}; c.window_M = 64;
      run_cospar_s_chain_test(c, 104);

      c.name = "s_arb_fused_ter"; c.ternary = true; c.bounded_gap = false; c.h = 12;
      run_cospar_s_chain_test(c, 105);
    }

    {
      cospar::CoSPARBConfig b;
      b.name = "b_pbc_bin"; b.precision = 4; b.n = 1024; b.N = 1024; b.h = 12; b.buckets = 15;
      b.inner_weight = 256; b.ternary = false; b.panel_P = 32;
      b.base_bits = 20; b.pack_ell = 1; b.pack_base_bits = 23; b.ks_ell = 6; b.ks_base_bits = 3;
      b.input_sigma_bits = -25.0; b.inner_sigma_bits = -50.0;
      run_cospar_b_chain_test(b, 201);

      b.name = "b_pbc_ter"; b.ternary = true;
      run_cospar_b_chain_test(b, 202);

      b.name = "b_dimred_r2_bin"; b.n = 1024; b.N = 2048; b.ternary = false;
      run_cospar_b_chain_test(b, 203);

      b.name = "b_dimred_r4_ter"; b.n = 1024; b.N = 4096; b.ternary = true;
      run_cospar_b_chain_test(b, 204);
    }

    std::cout << "All CoSPAR unit and 3-round PBS integration tests PASSED.\n";
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "[FAIL] " << e.what() << "\n";
    return 1;
  }
}
