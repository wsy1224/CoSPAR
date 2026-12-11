#pragma once

#include "cospar_common.hpp"
#include "outer_fft.hpp"
#include "revtrace_packing.hpp"

#include <memory>

namespace cospar {

struct CoSPARSConfig {
  std::string name;
  int precision = 6;
  int n = 8192;
  int N = 2048;
  int h = 28;
  int inner_weight = 512;
  bool ternary = false;
  bool bounded_gap = true;
  int gap_bits = 10;

  std::vector<int> radix_bits = {5, 5};
  int window_M = 128;
  int panel_P = 64;

  int ell = 1;
  int base_bits = 22;
  int sign_ell = 1;
  int sign_base_bits = 22;
  int auto_ell = 1;
  int auto_base_bits = 22;
  int pack_ell = 1;
  int pack_base_bits = 23;
  int ks_ell = 6;
  int ks_base_bits = 3;

  double input_sigma_bits = -24.0;
  double inner_sigma_bits = -50.0;

  static CoSPARSConfig preset(const std::string& id) {
    CoSPARSConfig c;
    c.name = id;
    if (id == "main_bin_4" || id == "main_bin_6") {
      c.precision = (id == "main_bin_4") ? 4 : 6;
      c.N = 2048; c.h = 28; c.ternary = false; c.bounded_gap = true;
      c.radix_bits = {5, 5}; c.window_M = 128; c.panel_P = 64;
      c.base_bits = 22; c.sign_base_bits = 22; c.auto_base_bits = 22;
      c.ks_ell = 6; c.ks_base_bits = 3;
      c.input_sigma_bits = -24.0; c.inner_sigma_bits = -50.0;
    } else if (id == "main_bin_8") {
      c.precision = 8;
      c.N = 8192; c.h = 28; c.ternary = false; c.bounded_gap = true;
      c.radix_bits = {5, 5}; c.window_M = 128; c.panel_P = 64;
      c.base_bits = 21; c.sign_base_bits = 21; c.auto_base_bits = 21;
      c.ks_ell = 10; c.ks_base_bits = 2;
      c.input_sigma_bits = -24.0; c.inner_sigma_bits = -51.0;
    } else if (id == "main_ter_4" || id == "main_ter_6") {
      c.precision = (id == "main_ter_4") ? 4 : 6;
      c.N = 2048; c.h = 27; c.ternary = true; c.bounded_gap = true;
      c.radix_bits = {5, 5}; c.window_M = 128; c.panel_P = 64;
      c.base_bits = 22; c.sign_base_bits = 22; c.auto_base_bits = 22;
      c.ks_ell = 6; c.ks_base_bits = 3;
      c.input_sigma_bits = -24.0; c.inner_sigma_bits = -50.0;
    } else if (id == "main_ter_8") {
      c.precision = 8;
      c.N = 8192; c.h = 27; c.ternary = true; c.bounded_gap = true;
      c.radix_bits = {5, 5}; c.window_M = 128; c.panel_P = 64;
      c.base_bits = 21; c.sign_base_bits = 21; c.auto_base_bits = 21;
      c.ks_ell = 10; c.ks_base_bits = 2;
      c.input_sigma_bits = -24.0; c.inner_sigma_bits = -51.0;
    } else if (id == "compact_bin_4" || id == "compact_bin_6") {
      c.precision = (id == "compact_bin_4") ? 4 : 6;
      c.N = 2048; c.h = 28; c.ternary = false; c.bounded_gap = true;
      c.radix_bits = {3, 3, 4}; c.window_M = 64; c.panel_P = 128;
      c.base_bits = 22; c.sign_base_bits = 22; c.auto_base_bits = 22;
      c.ks_ell = 6; c.ks_base_bits = 3;
      c.input_sigma_bits = -24.0; c.inner_sigma_bits = -50.0;
    } else if (id == "compact_bin_8") {
      c.precision = 8;
      c.N = 8192; c.h = 28; c.ternary = false; c.bounded_gap = true;
      c.radix_bits = {3, 3, 4}; c.window_M = 64; c.panel_P = 128;
      c.base_bits = 22; c.sign_base_bits = 22; c.auto_base_bits = 22;
      c.ks_ell = 10; c.ks_base_bits = 2;
      c.input_sigma_bits = -24.0; c.inner_sigma_bits = -51.0;
    } else if (id == "arb_bin_4" || id == "arb_bin_6" || id == "arb_bin_8" ||
               id == "arb_ter_4" || id == "arb_ter_6" || id == "arb_ter_8") {
      std::string base_id = "main_" + id.substr(4);
      c = preset(base_id);
      c.name = id;
      c.bounded_gap = false;
    } else {
      throw std::invalid_argument("unknown CoSPAR-S preset: " + id);
    }
    return c;
  }
};

struct CoSPARSTimings {
  double init_ms = 0.0;
  double br_ms = 0.0;
  double pack_ms = 0.0;
  double ks_ms = 0.0;
  double total_ms() const noexcept { return init_ms + br_ms + pack_ms + ks_ms; }
};

struct CompiledGapStep {
  int gap = 0;
  bool active = false;
  int coefficient = 0;
};

inline std::vector<CompiledGapStep> compile_gap_steps(const std::vector<int>& positions,
                                                      int n, int max_radix_product,
                                                      bool bounded_gap) {
  std::vector<CompiledGapStep> steps;
  if (bounded_gap) {
    int prev = n;
    for (auto it = positions.rbegin(); it != positions.rend(); ++it) {
      const int g = prev - *it;
      if (g < 0 || g >= max_radix_product) {
        throw std::runtime_error("bounded-gap secret exceeds radix product D");
      }
      steps.push_back({g, true, 0});
      prev = *it;
    }
    if (prev < 0 || prev >= max_radix_product) {
      throw std::runtime_error("terminal gap exceeds radix product D");
    }
    steps.push_back({prev, false, 0});
    return steps;
  }

  const int max_dummy = max_radix_product - 1;
  const int target_K = static_cast<int>(positions.size()) + n / max_dummy + 1;
  int prev = n;
  for (auto it = positions.rbegin(); it != positions.rend(); ++it) {
    int g = prev - *it;
    while (g >= max_dummy) {
      steps.push_back({max_dummy, false, 0});
      g -= max_dummy;
    }
    steps.push_back({g, true, 0});
    prev = *it;
  }
  while (prev >= max_dummy) {
    steps.push_back({max_dummy, false, 0});
    prev -= max_dummy;
  }
  if (static_cast<int>(steps.size()) + 1 > target_K) {
    throw std::runtime_error("arbitrary-support padded step bound violated");
  }
  while (static_cast<int>(steps.size()) + 1 < target_K) {
    steps.push_back({0, false, 0});
  }
  steps.push_back({prev, false, 0});
  return steps;
}

class CoSPARSEvaluator {
 public:
  CoSPARSEvaluator(const CoSPARSConfig& cfg, CsPrng& rng)
      : cfg_(cfg),
        F_(cfg.N / 2),
        panels_(F_ / cfg.panel_P),
        ch_(2 * cfg.ell),
        outer_fft_(cfg.window_M),
        halo_ws_(cfg.N) {
    validate_config();

    const double si = std::exp2(cfg_.input_sigma_bits);
    const double so = std::exp2(cfg_.inner_sigma_bits);
    outer_key_ = trlwe_alloc_key(cfg_.n, 1, si);
    support_attempts_ = sample_sparse_secret(
        outer_key_, cfg_.h, cfg_.ternary, cfg_.bounded_gap, cfg_.gap_bits, rng);
    outer_secret_ = extract_sparse_secret(outer_key_);

    std::vector<int> positions;
    positions.reserve(outer_secret_.size());
    for (auto [p, _] : outer_secret_) positions.push_back(p);

    inner_key_ = trlwe_new_ternary_key(cfg_.N, 1, cfg_.inner_weight, so);
    gsw_key_ = trgsw_new_key(inner_key_, cfg_.ell, cfg_.base_bits);
    if (cfg_.ternary) {
      sign_gsw_key_ = trgsw_new_key(inner_key_, cfg_.sign_ell, cfg_.sign_base_bits);
    }

    int radix_sum_bits = 0;
    for (int b : cfg_.radix_bits) radix_sum_bits += b;
    const int total_D = 1 << radix_sum_bits;
    steps_ = compile_gap_steps(positions, cfg_.n, total_D, cfg_.bounded_gap);

    int coord = cfg_.n;
    for (auto& st : steps_) {
      coord -= st.gap;
      if (st.active) {
        if (coord < 0 || coord >= cfg_.n) {
          throw std::runtime_error("compiled coordinate out of range");
        }
        st.coefficient = static_cast<int>(static_cast<int64_t>(outer_key_->s[0]->coeffs[coord]));
        if (st.coefficient != 1 && st.coefficient != -1) {
          throw std::runtime_error("active sparse secret entry must be +1 or -1");
        }
      }
    }

    uint64_t neg1_gen = uint64_t(2) * cfg_.N - 1;
    auto* ak = trlwe_new_automorphism_KS_keyset_2(
        inner_key_, &neg1_gen, 1, cfg_.auto_ell, cfg_.auto_base_bits);
    aut_neg1_key_ = ak[0];
    std::free(ak);
    aut_payload_bytes_ = UINT64_C(16) * cfg_.N * cfg_.auto_ell;

    TRGSW tmp = trgsw_alloc_new_sample(cfg_.ell, cfg_.base_bits, 1, cfg_.N);
    auto encrypt_rgsw = [&](bool bit) {
      TRGSW_DFT dft = trgsw_alloc_new_DFT_sample(cfg_.ell, cfg_.base_bits, 1, cfg_.N);
      trgsw_monomial_sample(tmp, bit ? 1 : 0, 0, gsw_key_);
      trgsw_to_DFT(dft, tmp);
      brk_payload_bytes_ += UINT64_C(32) * cfg_.N * cfg_.ell;
      return dft;
    };

    TRGSW sign_tmp = cfg_.ternary
                         ? trgsw_alloc_new_sample(cfg_.sign_ell, cfg_.sign_base_bits, 1, cfg_.N)
                         : nullptr;

    stage_keys_.resize(steps_.size());
    negative_keys_.resize(steps_.size(), nullptr);
    for (size_t si = 0; si < steps_.size(); ++si) {
      const auto& st = steps_[si];
      const bool is_final = (si + 1 == steps_.size());
      int w = 1;
      for (size_t lvl = 0; lvl < cfg_.radix_bits.size(); ++lvl) {
        const int D = 1 << cfg_.radix_bits[lvl];
        const int d = (st.gap / w) % D;
        const bool fuse = (!cfg_.bounded_gap) && (!is_final) && (lvl + 1 == cfg_.radix_bits.size());
        StageKey sk;
        sk.D = D;
        sk.w = w;
        sk.kernel.reserve(D);
        for (int v = 0; v < D; ++v) {
          sk.kernel.push_back(encrypt_rgsw((v == d) && (!fuse || st.active)));
        }
        if (fuse) {
          sk.e0 = encrypt_rgsw((!st.active) && (st.gap == 0));
          sk.e1 = encrypt_rgsw((!st.active) && (st.gap == total_D - 1));
        }
        stage_keys_[si].push_back(std::move(sk));
        w *= D;
      }
      if (cfg_.ternary && !is_final) {
        TRGSW_DFT neg = trgsw_alloc_new_DFT_sample(cfg_.sign_ell, cfg_.sign_base_bits, 1, cfg_.N);
        trgsw_monomial_sample(sign_tmp, (st.active && st.coefficient < 0) ? 1 : 0, 0, sign_gsw_key_);
        trgsw_to_DFT(neg, sign_tmp);
        negative_keys_[si] = neg;
        const uint64_t b = UINT64_C(32) * cfg_.N * cfg_.sign_ell;
        sign_payload_bytes_ += b;
        brk_payload_bytes_ += b;
      }
    }
    free_trgsw(tmp);
    if (sign_tmp) free_trgsw(sign_tmp);

    packing_tail_ = std::make_unique<RevTracePackingTail>(
        cfg_.n, cfg_.N, cfg_.pack_ell, cfg_.pack_base_bits,
        cfg_.ks_ell, cfg_.ks_base_bits, outer_key_, inner_key_);

    init_workspace();
  }

  ~CoSPARSEvaluator() {
    packing_tail_.reset();
    for (auto& vec : stage_keys_) {
      for (auto& sk : vec) {
        for (auto p : sk.kernel) free_trgsw(p);
        if (sk.e0) free_trgsw(sk.e0);
        if (sk.e1) free_trgsw(sk.e1);
      }
    }
    for (auto p : negative_keys_) {
      if (p) free_trgsw(p);
    }
    if (aut_neg1_key_) free_trlwe_ks_key(aut_neg1_key_);
    if (gsw_key_) free_trgsw_key(gsw_key_);
    if (sign_gsw_key_) free_trgsw_key(sign_gsw_key_);
    if (inner_key_) free_trlwe_key(inner_key_);
    if (outer_key_) free_trlwe_key(outer_key_);
    if (halo_tmp_) free_trlwe(halo_tmp_);
    if (local_ct_) free_trlwe(local_ct_);
    if (sign_diff_) free_trlwe(sign_diff_);
    if (sign_dft_) free_trlwe(sign_dft_);
    if (digit_poly_) free_polynomial(digit_poly_);
    if (digit_dft_) free_DFT_polynomial(digit_dft_);
  }

  CoSPARSEvaluator(const CoSPARSEvaluator&) = delete;
  CoSPARSEvaluator& operator=(const CoSPARSEvaluator&) = delete;

  void bootstrap_batch(TRLWE out, TRLWE in, TRLWE tv, CoSPARSTimings& timings) {
    const int log_2N = exact_log2(2 * cfg_.N);
    const uint64_t b_offset = UINT64_C(1) << (64 - (cfg_.precision + 1) - 1);

    auto t0 = Clock::now();
    for (int i = 0; i < cfg_.n; ++i) {
      a_mask_[i] = torus2int(in->a[0]->coeffs[i], log_2N);
      const int b_exp = static_cast<int>(torus2int(in->b->coeffs[i] + b_offset, log_2N));
      trlwe_mul_by_xai_fast(buf_a_[i], tv, b_exp);
    }
    timings.init_ms += elapsed_ms(t0);

    t0 = Clock::now();
    ContiguousTRLWEArray* cur = &buf_a_;
    ContiguousTRLWEArray* nxt = &buf_b_;
    for (size_t si = 0; si < stage_keys_.size(); ++si) {
      const bool is_final_step = (si + 1 == stage_keys_.size());
      const auto& levels = stage_keys_[si];
      for (size_t lvl = 0; lvl < levels.size(); ++lvl) {
        const bool is_last_lvl = (lvl + 1 == levels.size());
        run_radix_stage(*nxt, *cur, levels[lvl], !is_final_step && is_last_lvl, negative_keys_[si]);
        std::swap(cur, nxt);
      }
    }
    timings.br_ms += elapsed_ms(t0);

    packing_tail_->pack_and_keyswitch(out, cur->data(), timings.pack_ms, timings.ks_ms);
  }

  const CoSPARSConfig& config() const noexcept { return cfg_; }
  TRLWE_Key outer_key() const noexcept { return outer_key_; }
  const SparseSecret& outer_secret() const noexcept { return outer_secret_; }
  uint64_t support_attempts() const noexcept { return support_attempts_; }
  size_t num_horner_steps() const noexcept { return steps_.size(); }

  uint64_t brk_payload_bytes() const noexcept { return brk_payload_bytes_; }
  uint64_t sign_payload_bytes() const noexcept { return sign_payload_bytes_; }
  uint64_t aut_payload_bytes() const noexcept { return aut_payload_bytes_; }
  uint64_t packing_payload_bytes() const noexcept { return packing_tail_->packing_payload_bytes(); }
  uint64_t return_ks_payload_bytes() const noexcept { return packing_tail_->return_ks_payload_bytes(); }
  uint64_t total_key_payload_bytes() const noexcept {
    return brk_payload_bytes_ + aut_payload_bytes_ +
           packing_tail_->packing_payload_bytes() + packing_tail_->return_ks_payload_bytes();
  }

 private:
  struct StageKey {
    int D = 0;
    int w = 1;
    std::vector<TRGSW_DFT> kernel;
    TRGSW_DFT e0 = nullptr;
    TRGSW_DFT e1 = nullptr;
  };

  void validate_config() const {
    if (!is_power_of_two(cfg_.n) || !is_power_of_two(cfg_.N) || cfg_.N > cfg_.n) {
      throw std::invalid_argument("n and N must be powers of two with N <= n");
    }
    if (!is_power_of_two(cfg_.window_M) || !is_power_of_two(cfg_.panel_P) ||
        cfg_.panel_P > F_ || (F_ % cfg_.panel_P) != 0) {
      throw std::invalid_argument("window_M and panel_P must be valid powers of two");
    }
    for (int b : cfg_.radix_bits) {
      if ((1 << b) >= cfg_.window_M) {
        throw std::invalid_argument("window_M must strictly exceed each stage radix D");
      }
    }
  }

  void init_workspace() {
    a_mask_.resize(cfg_.n);
    buf_a_.init(cfg_.n, cfg_.N);
    buf_b_.init(cfg_.n, cfg_.N);

    int min_D = 1 << cfg_.radix_bits[0];
    for (int b : cfg_.radix_bits) min_D = std::min(min_D, 1 << b);
    const int max_J = cfg_.window_M - min_D + 1;
    win_dft_.init(max_J, cfg_.N);

    const size_t tile = size_t(cfg_.window_M) * size_t(cfg_.panel_P);
    ring_re_.resize(size_t(panels_) * size_t(ch_) * tile);
    ring_im_.resize(size_t(panels_) * size_t(ch_) * tile);
    kern_re_.resize(size_t(panels_) * size_t(ch_) * 2 * tile);
    kern_im_.resize(size_t(panels_) * size_t(ch_) * 2 * tile);
    x_re_.resize(tile);
    x_im_.resize(tile);
    acc_a_re_.resize(tile);
    acc_a_im_.resize(tile);
    acc_b_re_.resize(tile);
    acc_b_im_.resize(tile);
    rot_re_.resize(cfg_.panel_P);
    rot_im_.resize(cfg_.panel_P);

    halo_tmp_ = trlwe_alloc_new_sample(1, cfg_.N);
    local_ct_ = trlwe_alloc_new_sample(1, cfg_.N);
    if (cfg_.ternary) {
      sign_diff_ = trlwe_alloc_new_sample(1, cfg_.N);
      sign_dft_ = trlwe_alloc_new_DFT_sample(1, cfg_.N);
    }
    digit_poly_ = polynomial_new_torus_polynomial(cfg_.N);
    digit_dft_ = polynomial_new_DFT_polynomial(cfg_.N);

    if (!cfg_.bounded_gap) {
      const double pi = std::acos(-1.0);
      mono_roots_re_.resize(2 * cfg_.N);
      mono_roots_im_.resize(2 * cfg_.N);
      for (int j = 0; j < 2 * cfg_.N; ++j) {
        const Complex z = std::polar(1.0, pi * static_cast<double>(j) / static_cast<double>(cfg_.N));
        mono_roots_re_[j] = z.real();
        mono_roots_im_[j] = z.imag();
      }
      mono_indices_.resize(F_);
      TorusPolynomial p = polynomial_new_torus_polynomial(cfg_.N);
      DFT_Polynomial d = polynomial_new_DFT_polynomial(cfg_.N);
      std::fill_n(p->coeffs, cfg_.N, uint64_t(0));
      p->coeffs[1] = 1;
      polynomial_torus_to_DFT(d, p);
      for (int f = 0; f < F_; ++f) {
        const double ang = std::atan2(d->coeffs[f + F_], d->coeffs[f]);
        mono_indices_[f] = static_cast<int>((std::llround(ang * cfg_.N / pi) + 2 * cfg_.N) % (2 * cfg_.N));
        if ((mono_indices_[f] & 1) == 0) {
          throw std::runtime_error("unexpected inner DFT odd-root mapping");
        }
      }
      free_polynomial(p);
      free_DFT_polynomial(d);
    }
  }

  inline double* ring_re_ptr(int panel, int u, int slot) noexcept {
    return ring_re_.data() +
           ((size_t(panel) * size_t(ch_) + size_t(u)) * size_t(cfg_.window_M) + size_t(slot)) *
               size_t(cfg_.panel_P);
  }

  inline double* ring_im_ptr(int panel, int u, int slot) noexcept {
    return ring_im_.data() +
           ((size_t(panel) * size_t(ch_) + size_t(u)) * size_t(cfg_.window_M) + size_t(slot)) *
               size_t(cfg_.panel_P);
  }

  inline double* kern_re_ptr(int panel, int u, int comp) noexcept {
    return kern_re_.data() +
           (((size_t(panel) * size_t(ch_) + size_t(u)) * 2 + size_t(comp)) *
            size_t(cfg_.window_M) * size_t(cfg_.panel_P));
  }

  inline double* kern_im_ptr(int panel, int u, int comp) noexcept {
    return kern_im_.data() +
           (((size_t(panel) * size_t(ch_) + size_t(u)) * 2 + size_t(comp)) *
            size_t(cfg_.window_M) * size_t(cfg_.panel_P));
  }

  void expand_stage_kernel(const StageKey& sk) {
    const int M = cfg_.window_M;
    const int P = cfg_.panel_P;
    const int D = sk.D;
    const double inv_M = 1.0 / static_cast<double>(M);
    const bool use_half_fft = (2 * D <= M);
    const int clear_end = use_half_fft ? (M / 2) : M;

    for (int panel = 0; panel < panels_; ++panel) {
      const int first = panel * P;
      for (int u = 0; u < ch_; ++u) {
        for (int comp = 0; comp < 2; ++comp) {
          double* __restrict__ kr = kern_re_ptr(panel, u, comp);
          double* __restrict__ ki = kern_im_ptr(panel, u, comp);
          for (int d = 0; d < D; ++d) {
            const double* __restrict__ p =
                (comp ? sk.kernel[d]->samples[u]->b : sk.kernel[d]->samples[u]->a[0])->coeffs;
            double* __restrict__ dr = kr + size_t(d) * size_t(P);
            double* __restrict__ di = ki + size_t(d) * size_t(P);
            int f = 0;
#if defined(AVX512_OPT) && defined(__AVX512F__)
            const __m512d vf = _mm512_set1_pd(inv_M);
            for (; f + 8 <= P; f += 8) {
              _mm512_store_pd(dr + f, _mm512_mul_pd(_mm512_loadu_pd(p + first + f), vf));
              _mm512_store_pd(di + f, _mm512_mul_pd(_mm512_loadu_pd(p + F_ + first + f), vf));
            }
#endif
            for (; f < P; ++f) {
              dr[f] = p[first + f] * inv_M;
              di[f] = p[F_ + first + f] * inv_M;
            }
          }
          if (clear_end > D) {
            const size_t z_elems = size_t(clear_end - D) * size_t(P);
            std::memset(kr + size_t(D) * size_t(P), 0, z_elems * sizeof(double));
            std::memset(ki + size_t(D) * size_t(P), 0, z_elems * sizeof(double));
          }
          if (use_half_fft) {
            outer_fft_.transform_forward_first_half(kr, ki, P);
          } else {
            outer_fft_.transform_forward(kr, ki, P);
          }
        }
      }
    }
  }

  void load_streaming_window(const ContiguousTRLWEArray& input, int r, int q,
                             int w, int D, int J, int m) {
    const int M = cfg_.window_M;
    const int P = cfg_.panel_P;
    const int first_z = (q == 0) ? (1 - D) : q;
    const int end_z = std::min(m, q + J);
    for (int z = first_z; z < end_z; ++z) {
      const int idx = r + w * z;
      TRLWE src;
      if (idx < 0) {
        halo_ws_.eval_auto_neg1(halo_tmp_, input[cfg_.n + idx], aut_neg1_key_);
        src = halo_tmp_;
      } else {
        src = input[idx];
      }
      const int slot = static_cast<int>(static_cast<uint32_t>(z) & static_cast<uint32_t>(M - 1));
      for (int u = 0; u < ch_; ++u) {
        const uint64_t* coeffs = (u < cfg_.ell ? src->a[0] : src->b)->coeffs;
        poly_decompose_avx512(digit_poly_->coeffs, coeffs, cfg_.N, cfg_.base_bits, cfg_.ell,
                              u % cfg_.ell);
        polynomial_torus_to_DFT(digit_dft_, digit_poly_);
        const double* __restrict__ df_re = digit_dft_->coeffs;
        const double* __restrict__ df_im = digit_dft_->coeffs + F_;
        for (int panel = 0; panel < panels_; ++panel) {
          std::memcpy(ring_re_ptr(panel, u, slot), df_re + panel * P, size_t(P) * sizeof(double));
          std::memcpy(ring_im_ptr(panel, u, slot), df_im + panel * P, size_t(P) * sizeof(double));
        }
      }
    }
  }

  void copy_ring_to_tile(int panel, int u, int z0, int m) {
    const int M = cfg_.window_M;
    const int P = cfg_.panel_P;
    const int valid_p = std::max(0, std::min(M, m - z0));
    const int s0 = static_cast<int>(static_cast<uint32_t>(z0) & static_cast<uint32_t>(M - 1));
    const int first_chunk = std::min(valid_p, M - s0);
    const int second_chunk = valid_p - first_chunk;

    const double* ring_r0 = ring_re_ptr(panel, u, 0);
    const double* ring_i0 = ring_im_ptr(panel, u, 0);
    if (first_chunk > 0) {
      std::memcpy(x_re_.data(), ring_r0 + size_t(s0) * size_t(P),
                  size_t(first_chunk) * size_t(P) * sizeof(double));
      std::memcpy(x_im_.data(), ring_i0 + size_t(s0) * size_t(P),
                  size_t(first_chunk) * size_t(P) * sizeof(double));
    }
    if (second_chunk > 0) {
      std::memcpy(x_re_.data() + size_t(first_chunk) * size_t(P), ring_r0,
                  size_t(second_chunk) * size_t(P) * sizeof(double));
      std::memcpy(x_im_.data() + size_t(first_chunk) * size_t(P), ring_i0,
                  size_t(second_chunk) * size_t(P) * sizeof(double));
    }
    if (valid_p < M) {
      const size_t rem = size_t(M - valid_p) * size_t(P);
      std::memset(x_re_.data() + size_t(valid_p) * size_t(P), 0, rem * sizeof(double));
      std::memset(x_im_.data() + size_t(valid_p) * size_t(P), 0, rem * sizeof(double));
    }
  }

  template <bool Accumulate>
  static inline void pointwise_dual_mac(double* __restrict__ ar, double* __restrict__ ai,
                                        double* __restrict__ br, double* __restrict__ bi,
                                        const double* __restrict__ xr, const double* __restrict__ xi,
                                        const double* __restrict__ kar, const double* __restrict__ kai,
                                        const double* __restrict__ kbr, const double* __restrict__ kbi,
                                        size_t count) noexcept {
    size_t z = 0;
#if defined(AVX512_OPT) && defined(__AVX512F__)
    for (; z + 8 <= count; z += 8) {
      const __m512d r = _mm512_load_pd(xr + z);
      const __m512d i = _mm512_load_pd(xi + z);
      const __m512d ka_r = _mm512_load_pd(kar + z);
      const __m512d ka_i = _mm512_load_pd(kai + z);
      const __m512d kb_r = _mm512_load_pd(kbr + z);
      const __m512d kb_i = _mm512_load_pd(kbi + z);
      const __m512d pa_r = _mm512_fmsub_pd(r, ka_r, _mm512_mul_pd(i, ka_i));
      const __m512d pa_i = _mm512_fmadd_pd(r, ka_i, _mm512_mul_pd(i, ka_r));
      const __m512d pb_r = _mm512_fmsub_pd(r, kb_r, _mm512_mul_pd(i, kb_i));
      const __m512d pb_i = _mm512_fmadd_pd(r, kb_i, _mm512_mul_pd(i, kb_r));
      if constexpr (Accumulate) {
        _mm512_store_pd(ar + z, _mm512_add_pd(_mm512_load_pd(ar + z), pa_r));
        _mm512_store_pd(ai + z, _mm512_add_pd(_mm512_load_pd(ai + z), pa_i));
        _mm512_store_pd(br + z, _mm512_add_pd(_mm512_load_pd(br + z), pb_r));
        _mm512_store_pd(bi + z, _mm512_add_pd(_mm512_load_pd(bi + z), pb_i));
      } else {
        _mm512_store_pd(ar + z, pa_r);
        _mm512_store_pd(ai + z, pa_i);
        _mm512_store_pd(br + z, pb_r);
        _mm512_store_pd(bi + z, pb_i);
      }
    }
#endif
    for (; z < count; ++z) {
      const double pa_r = std::fma(xr[z], kar[z], -xi[z] * kai[z]);
      const double pa_i = std::fma(xr[z], kai[z], xi[z] * kar[z]);
      const double pb_r = std::fma(xr[z], kbr[z], -xi[z] * kbi[z]);
      const double pb_i = std::fma(xr[z], kbi[z], xi[z] * kbr[z]);
      if constexpr (Accumulate) {
        ar[z] += pa_r;
        ai[z] += pa_i;
        br[z] += pb_r;
        bi[z] += pb_i;
      } else {
        ar[z] = pa_r;
        ai[z] = pa_i;
        br[z] = pb_r;
        bi[z] = pb_i;
      }
    }
  }

  static inline void endpoint_add_split(double* __restrict__ ar, double* __restrict__ ai,
                                        double* __restrict__ br, double* __restrict__ bi,
                                        const double* __restrict__ dr, const double* __restrict__ di,
                                        TRGSW_DFT key, int u, int first, int P, int F) noexcept {
    const double* __restrict__ ka = key->samples[u]->a[0]->coeffs;
    const double* __restrict__ kb = key->samples[u]->b->coeffs;
    int f = 0;
#if defined(AVX512_OPT) && defined(__AVX512F__)
    for (; f + 8 <= P; f += 8) {
      const __m512d xr = _mm512_load_pd(dr + f);
      const __m512d xi = _mm512_load_pd(di + f);
      const __m512d kar = _mm512_loadu_pd(ka + first + f);
      const __m512d kai = _mm512_loadu_pd(ka + F + first + f);
      const __m512d kbr = _mm512_loadu_pd(kb + first + f);
      const __m512d kbi = _mm512_loadu_pd(kb + F + first + f);
      _mm512_store_pd(ar + f, _mm512_add_pd(_mm512_load_pd(ar + f),
                                            _mm512_fmsub_pd(xr, kar, _mm512_mul_pd(xi, kai))));
      _mm512_store_pd(ai + f, _mm512_add_pd(_mm512_load_pd(ai + f),
                                            _mm512_fmadd_pd(xr, kai, _mm512_mul_pd(xi, kar))));
      _mm512_store_pd(br + f, _mm512_add_pd(_mm512_load_pd(br + f),
                                            _mm512_fmsub_pd(xr, kbr, _mm512_mul_pd(xi, kbi))));
      _mm512_store_pd(bi + f, _mm512_add_pd(_mm512_load_pd(bi + f),
                                            _mm512_fmadd_pd(xr, kbi, _mm512_mul_pd(xi, kbr))));
    }
#endif
    for (; f < P; ++f) {
      const double xr = dr[f], xi = di[f];
      const double kar = ka[first + f], kai = ka[F + first + f];
      const double kbr = kb[first + f], kbi = kb[F + first + f];
      ar[f] += std::fma(xr, kar, -xi * kai);
      ai[f] += std::fma(xr, kai, xi * kar);
      br[f] += std::fma(xr, kbr, -xi * kbi);
      bi[f] += std::fma(xr, kbi, xi * kbr);
    }
  }

  void apply_fused_endpoints(double* __restrict__ ar, double* __restrict__ ai,
                             double* __restrict__ br, double* __restrict__ bi,
                             int panel, int z_curr, int out_idx, const StageKey& sk) {
    const int P = cfg_.panel_P;
    const int M = cfg_.window_M;
    const int first = panel * P;
    const uint64_t exp = a_mask_[out_idx];
    const uint64_t mask_2N = uint64_t(2 * cfg_.N - 1);
    for (int f = 0; f < P; ++f) {
      const uint64_t ridx = (uint64_t(mono_indices_[first + f]) * exp) & mask_2N;
      rot_re_[f] = mono_roots_re_[ridx];
      rot_im_[f] = mono_roots_im_[ridx];
    }
    int f = 0;
#if defined(AVX512_OPT) && defined(__AVX512F__)
    for (; f + 8 <= P; f += 8) {
      const __m512d rr = _mm512_load_pd(rot_re_.data() + f);
      const __m512d ri = _mm512_load_pd(rot_im_.data() + f);
      const __m512d xr = _mm512_load_pd(ar + f);
      const __m512d xi = _mm512_load_pd(ai + f);
      const __m512d yr = _mm512_load_pd(br + f);
      const __m512d yi = _mm512_load_pd(bi + f);
      _mm512_store_pd(ar + f, _mm512_fmsub_pd(xr, rr, _mm512_mul_pd(xi, ri)));
      _mm512_store_pd(ai + f, _mm512_fmadd_pd(xr, ri, _mm512_mul_pd(xi, rr)));
      _mm512_store_pd(br + f, _mm512_fmsub_pd(yr, rr, _mm512_mul_pd(yi, ri)));
      _mm512_store_pd(bi + f, _mm512_fmadd_pd(yr, ri, _mm512_mul_pd(yi, rr)));
    }
#endif
    for (; f < P; ++f) {
      const double rr = rot_re_[f], ri = rot_im_[f];
      const double xr = ar[f], xi = ai[f], yr = br[f], yi = bi[f];
      ar[f] = std::fma(xr, rr, -xi * ri);
      ai[f] = std::fma(xr, ri, xi * rr);
      br[f] = std::fma(yr, rr, -yi * ri);
      bi[f] = std::fma(yr, ri, yi * rr);
    }

    const int slot_curr = static_cast<int>(static_cast<uint32_t>(z_curr) & static_cast<uint32_t>(M - 1));
    const int slot_prev =
        static_cast<int>(static_cast<uint32_t>(z_curr - (sk.D - 1)) & static_cast<uint32_t>(M - 1));
    for (int u = 0; u < ch_; ++u) {
      endpoint_add_split(ar, ai, br, bi, ring_re_ptr(panel, u, slot_curr),
                         ring_im_ptr(panel, u, slot_curr), sk.e0, u, first, P, F_);
      endpoint_add_split(ar, ai, br, bi, ring_re_ptr(panel, u, slot_prev),
                         ring_im_ptr(panel, u, slot_prev), sk.e1, u, first, P, F_);
    }
  }

  void sign_external_product(TRLWE_DFT out, TRLWE in, TRGSW_DFT neg_key) {
    const int L = neg_key->l;
    for (int row = 0; row < 2 * L; ++row) {
      const uint64_t* coeffs = (row < L ? in->a[0] : in->b)->coeffs;
      poly_decompose_avx512(digit_poly_->coeffs, coeffs, cfg_.N, neg_key->Bg_bit, L, row % L);
      polynomial_torus_to_DFT(digit_dft_, digit_poly_);
      if (row == 0) {
        polynomial_mul_DFT(out->a[0], digit_dft_, neg_key->samples[0]->a[0]);
        polynomial_mul_DFT(out->b, digit_dft_, neg_key->samples[0]->b);
      } else {
        polynomial_mul_addto_DFT(out->a[0], digit_dft_, neg_key->samples[row]->a[0]);
        polynomial_mul_addto_DFT(out->b, digit_dft_, neg_key->samples[row]->b);
      }
    }
  }

  void run_radix_stage(ContiguousTRLWEArray& out, const ContiguousTRLWEArray& in,
                       const StageKey& sk, bool finish_horner_step, TRGSW_DFT neg_key) {
    const int M = cfg_.window_M;
    const int P = cfg_.panel_P;
    const int D = sk.D;
    const int J = M - D + 1;
    const int m = cfg_.n / sk.w;
    const size_t tile = size_t(M) * size_t(P);

    expand_stage_kernel(sk);

    for (int r = 0; r < sk.w; ++r) {
      for (int q = 0; q < m; q += J) {
        load_streaming_window(in, r, q, sk.w, D, J, m);
        const int valid = std::min(J, m - q);
        const int z0 = q - (D - 1);

        for (int panel = 0; panel < panels_; ++panel) {
          const int first = panel * P;
          for (int u = 0; u < ch_; ++u) {
            copy_ring_to_tile(panel, u, z0, m);
            outer_fft_.transform_forward(x_re_.data(), x_im_.data(), P);
            const double* kar = kern_re_ptr(panel, u, 0);
            const double* kai = kern_im_ptr(panel, u, 0);
            const double* kbr = kern_re_ptr(panel, u, 1);
            const double* kbi = kern_im_ptr(panel, u, 1);
            if (u == 0) {
              pointwise_dual_mac<false>(acc_a_re_.data(), acc_a_im_.data(), acc_b_re_.data(),
                                        acc_b_im_.data(), x_re_.data(), x_im_.data(), kar, kai,
                                        kbr, kbi, tile);
            } else {
              pointwise_dual_mac<true>(acc_a_re_.data(), acc_a_im_.data(), acc_b_re_.data(),
                                       acc_b_im_.data(), x_re_.data(), x_im_.data(), kar, kai,
                                       kbr, kbi, tile);
            }
          }

          outer_fft_.transform_inverse_unscaled(acc_a_re_.data(), acc_a_im_.data(), P);
          outer_fft_.transform_inverse_unscaled(acc_b_re_.data(), acc_b_im_.data(), P);

          for (int j = 0; j < valid; ++j) {
            const int out_idx = r + sk.w * (q + j);
            const size_t off = size_t(D - 1 + j) * size_t(P);
            double* ar = acc_a_re_.data() + off;
            double* ai = acc_a_im_.data() + off;
            double* br = acc_b_re_.data() + off;
            double* bi = acc_b_im_.data() + off;
            if (sk.e0 != nullptr) {
              apply_fused_endpoints(ar, ai, br, bi, panel, q + j, out_idx, sk);
            }
            double* dst_a = win_dft_[j]->a[0]->coeffs;
            double* dst_b = win_dft_[j]->b->coeffs;
            std::memcpy(dst_a + first, ar, size_t(P) * sizeof(double));
            std::memcpy(dst_a + F_ + first, ai, size_t(P) * sizeof(double));
            std::memcpy(dst_b + first, br, size_t(P) * sizeof(double));
            std::memcpy(dst_b + F_ + first, bi, size_t(P) * sizeof(double));
          }
        }

        for (int j = 0; j < valid; ++j) {
          const int out_idx = r + sk.w * (q + j);
          TRLWE dst_ct = out[out_idx];
          if (finish_horner_step && cfg_.bounded_gap) {
            trlwe_from_DFT(local_ct_, win_dft_[j]);
            trlwe_mul_by_xai_fast(dst_ct, local_ct_, static_cast<int>(a_mask_[out_idx]));
          } else {
            trlwe_from_DFT(dst_ct, win_dft_[j]);
          }
          if (finish_horner_step && neg_key != nullptr) {
            const int neg_two_a =
                static_cast<int>((uint64_t(0) - 2 * a_mask_[out_idx]) & uint64_t(2 * cfg_.N - 1));
            trlwe_mul_by_xai_minus_1_fast(sign_diff_, dst_ct, neg_two_a);
            sign_external_product(sign_dft_, sign_diff_, neg_key);
            trlwe_from_DFT(sign_diff_, sign_dft_);
            trlwe_addto_fast(dst_ct, sign_diff_);
          }
        }
      }
    }
  }

  CoSPARSConfig cfg_;
  int F_ = 0;
  int panels_ = 0;
  int ch_ = 0;
  BatchedOuterFFT outer_fft_;
  KSWorkspace halo_ws_;

  TRLWE_Key outer_key_ = nullptr;
  TRLWE_Key inner_key_ = nullptr;
  TRGSW_Key gsw_key_ = nullptr;
  TRGSW_Key sign_gsw_key_ = nullptr;
  TRLWE_KS_Key aut_neg1_key_ = nullptr;
  SparseSecret outer_secret_;
  uint64_t support_attempts_ = 0;

  std::vector<CompiledGapStep> steps_;
  std::vector<std::vector<StageKey>> stage_keys_;
  std::vector<TRGSW_DFT> negative_keys_;
  std::unique_ptr<RevTracePackingTail> packing_tail_;

  uint64_t brk_payload_bytes_ = 0;
  uint64_t sign_payload_bytes_ = 0;
  uint64_t aut_payload_bytes_ = 0;

  std::vector<uint64_t> a_mask_;
  ContiguousTRLWEArray buf_a_;
  ContiguousTRLWEArray buf_b_;
  ContiguousTRLWEDFTArray win_dft_;
  AlignedBuffer<double> ring_re_;
  AlignedBuffer<double> ring_im_;
  AlignedBuffer<double> kern_re_;
  AlignedBuffer<double> kern_im_;
  AlignedBuffer<double> x_re_;
  AlignedBuffer<double> x_im_;
  AlignedBuffer<double> acc_a_re_;
  AlignedBuffer<double> acc_a_im_;
  AlignedBuffer<double> acc_b_re_;
  AlignedBuffer<double> acc_b_im_;
  AlignedBuffer<double> rot_re_;
  AlignedBuffer<double> rot_im_;

  TRLWE halo_tmp_ = nullptr;
  TRLWE local_ct_ = nullptr;
  TRLWE sign_diff_ = nullptr;
  TRLWE_DFT sign_dft_ = nullptr;
  TorusPolynomial digit_poly_ = nullptr;
  DFT_Polynomial digit_dft_ = nullptr;

  std::vector<double> mono_roots_re_;
  std::vector<double> mono_roots_im_;
  std::vector<int> mono_indices_;
};

}  // namespace cospar
