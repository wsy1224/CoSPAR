#pragma once

#include "cospar_common.hpp"
#include "outer_fft.hpp"
#include "revtrace_packing.hpp"

#include <functional>
#include <memory>

namespace cospar {

struct CoSPARBConfig {
  std::string name;
  int precision = 6;
  int n = 8192;
  int N = 2048;
  int h = 29;
  int buckets = 32;
  int inner_weight = 512;
  bool ternary = false;

  int panel_P = 16;

  int ell = 1;
  int base_bits = 20;
  int pack_ell = 1;
  int pack_base_bits = 23;
  int ks_ell = 6;
  int ks_base_bits = 3;

  double input_sigma_bits = -25.0;
  double inner_sigma_bits = -50.0;

  static CoSPARBConfig preset(const std::string& id) {
    CoSPARBConfig c;
    c.name = id;
    if (id == "main_bin_4" || id == "main_bin_6") {
      c.precision = (id == "main_bin_4") ? 4 : 6;
      c.N = 2048; c.h = 29; c.buckets = 32; c.inner_weight = 512; c.ternary = false;
      c.panel_P = 16; c.base_bits = 20;
      c.ks_ell = 6; c.ks_base_bits = 3;
      c.input_sigma_bits = -25.0; c.inner_sigma_bits = -50.0;
    } else if (id == "main_bin_8") {
      c.precision = 8;
      c.N = 8192; c.h = 29; c.buckets = 32; c.inner_weight = 128; c.ternary = false;
      c.panel_P = 16; c.base_bits = 20;
      c.ks_ell = 10; c.ks_base_bits = 2;
      c.input_sigma_bits = -25.0; c.inner_sigma_bits = -51.0;
    } else if (id == "main_ter_4" || id == "main_ter_6") {
      c.precision = (id == "main_ter_4") ? 4 : 6;
      c.N = 2048; c.h = 27; c.buckets = 30; c.inner_weight = 512; c.ternary = true;
      c.panel_P = 16; c.base_bits = 20;
      c.ks_ell = 6; c.ks_base_bits = 3;
      c.input_sigma_bits = -24.0; c.inner_sigma_bits = -50.0;
    } else if (id == "main_ter_8") {
      c.precision = 8;
      c.N = 8192; c.h = 27; c.buckets = 30; c.inner_weight = 128; c.ternary = true;
      c.panel_P = 16; c.base_bits = 20;
      c.ks_ell = 10; c.ks_base_bits = 2;
      c.input_sigma_bits = -24.0; c.inner_sigma_bits = -51.0;
    } else if (id == "match_bin_4") {
      c.precision = 4;
      c.n = 1024; c.N = 2048; c.h = 96; c.buckets = 100; c.inner_weight = 512; c.ternary = false;
      c.panel_P = 16; c.base_bits = 20;
      c.ks_ell = 4; c.ks_base_bits = 4;
      c.input_sigma_bits = -20.0; c.inner_sigma_bits = -50.0;
    } else if (id == "match_ter_4") {
      c.precision = 4;
      c.n = 1024; c.N = 2048; c.h = 82; c.buckets = 100; c.inner_weight = 512; c.ternary = true;
      c.panel_P = 16; c.base_bits = 20;
      c.ks_ell = 4; c.ks_base_bits = 4;
      c.input_sigma_bits = -20.0; c.inner_sigma_bits = -50.0;
    } else if (id == "match_bin_6") {
      c.precision = 6;
      c.n = 1024; c.N = 4096; c.h = 96; c.buckets = 100; c.inner_weight = 512; c.ternary = false;
      c.panel_P = 16; c.base_bits = 20;
      c.ks_ell = 8; c.ks_base_bits = 2;
      c.input_sigma_bits = -20.0; c.inner_sigma_bits = -50.0;
    } else if (id == "match_ter_6") {
      c.precision = 6;
      c.n = 1024; c.N = 4096; c.h = 82; c.buckets = 100; c.inner_weight = 512; c.ternary = true;
      c.panel_P = 16; c.base_bits = 20;
      c.ks_ell = 8; c.ks_base_bits = 2;
      c.input_sigma_bits = -20.0; c.inner_sigma_bits = -50.0;
    } else if (id == "match_bin_8_n4k") {
      c.precision = 8;
      c.n = 4096; c.N = 8192; c.h = 36; c.buckets = 41; c.inner_weight = 128; c.ternary = false;
      c.panel_P = 16; c.base_bits = 20;
      c.ks_ell = 20; c.ks_base_bits = 1;
      c.input_sigma_bits = -24.0; c.inner_sigma_bits = -51.0;
    } else if (id == "match_ter_8_n4k") {
      c.precision = 8;
      c.n = 4096; c.N = 8192; c.h = 34; c.buckets = 38; c.inner_weight = 128; c.ternary = true;
      c.panel_P = 16; c.base_bits = 20;
      c.ks_ell = 20; c.ks_base_bits = 1;
      c.input_sigma_bits = -24.0; c.inner_sigma_bits = -51.0;
    } else if (id == "match_bin_8_n2k_N16k") {
      c.precision = 8;
      c.n = 2048; c.N = 16384; c.h = 50; c.buckets = 60; c.inner_weight = 128; c.ternary = false;
      c.panel_P = 16; c.base_bits = 20;
      c.ks_ell = 18; c.ks_base_bits = 1;
      c.input_sigma_bits = -22.0; c.inner_sigma_bits = -51.0;
    } else if (id == "match_ter_8_n2k_N16k") {
      c.precision = 8;
      c.n = 2048; c.N = 16384; c.h = 46; c.buckets = 54; c.inner_weight = 128; c.ternary = true;
      c.panel_P = 16; c.base_bits = 20;
      c.ks_ell = 18; c.ks_base_bits = 1;
      c.input_sigma_bits = -22.0; c.inner_sigma_bits = -51.0;
    } else if (id == "match_bin_8_n1k_N16k") {
      c.precision = 8;
      c.n = 1024; c.N = 16384; c.h = 108; c.buckets = 132; c.inner_weight = 128; c.ternary = false;
      c.panel_P = 16; c.base_bits = 20;
      c.ks_ell = 18; c.ks_base_bits = 1;
      c.input_sigma_bits = -22.0; c.inner_sigma_bits = -51.0;
    } else if (id == "match_ter_8_n1k_N16k") {
      c.precision = 8;
      c.n = 1024; c.N = 16384; c.h = 90; c.buckets = 110; c.inner_weight = 128; c.ternary = true;
      c.panel_P = 16; c.base_bits = 20;
      c.ks_ell = 18; c.ks_base_bits = 1;
      c.input_sigma_bits = -22.0; c.inner_sigma_bits = -51.0;
    } else {
      throw std::invalid_argument("unknown CoSPAR-B preset: " + id);
    }
    return c;
  }
};

struct CoSPARBTimings {
  double public_fft_ms = 0.0;
  double br_ms = 0.0;
  double pack_ms = 0.0;
  double ks_ms = 0.0;
  double total_ms() const noexcept { return public_fft_ms + br_ms + pack_ms + ks_ms; }
};

struct PbcLayout {
  std::vector<std::array<int, 3>> candidates;
  std::vector<std::vector<int>> coordinates;
  std::vector<int> selected;
  uint64_t attempts = 0;
};

inline PbcLayout compile_pbc_layout(int n, const std::vector<int>& support,
                                    int buckets, CsPrng& rng) {
  PbcLayout out;
  out.candidates.resize(n);
  for (uint64_t attempt = 1; attempt <= 1000000; ++attempt) {
    for (int p = 0; p < n; ++p) {
      auto& c = out.candidates[p];
      for (int j = 0; j < 3; ++j) {
        do {
          c[j] = static_cast<int>(rng.uniform_u32(static_cast<uint32_t>(buckets)));
        } while ((j > 0 && c[j] == c[0]) || (j > 1 && c[j] == c[1]));
      }
    }
    std::vector<int> owner(buckets, -1);
    bool ok = true;
    for (int p : support) {
      std::vector<uint8_t> seen(buckets, 0);
      std::function<bool(int)> place = [&](int cur) -> bool {
        for (int b : out.candidates[cur]) {
          if (seen[b]) continue;
          seen[b] = 1;
          if (owner[b] == -1 || place(owner[b])) {
            owner[b] = cur;
            return true;
          }
        }
        return false;
      };
      if (!place(p)) {
        ok = false;
        break;
      }
    }
    if (!ok) continue;
    out.selected = std::move(owner);
    out.coordinates.assign(buckets, {});
    for (int p = 0; p < n; ++p) {
      for (int b : out.candidates[p]) out.coordinates[b].push_back(p);
    }
    out.attempts = attempt;
    return out;
  }
  throw std::runtime_error("3-choice Cuckoo layout failed within 1,000,000 attempts");
}

class CoSPARBEvaluator {
 public:
  CoSPARBEvaluator(const CoSPARBConfig& cfg, CsPrng& rng)
      : cfg_(cfg),
        F_(cfg.N / 2),
        m_(2 * cfg.n),
        panels_(F_ / cfg.panel_P),
        rows_(2 * cfg.ell),
        outer_fft_(2 * cfg.n) {
    validate_config();

    const double si = std::exp2(cfg_.input_sigma_bits);
    const double so = std::exp2(cfg_.inner_sigma_bits);
    outer_key_ = trlwe_alloc_key(cfg_.n, 1, si);
    support_attempts_ = sample_sparse_secret(
        outer_key_, cfg_.h, cfg_.ternary, false, 0, rng);
    outer_secret_ = extract_sparse_secret(outer_key_);

    std::vector<int> support;
    support.reserve(outer_secret_.size());
    for (auto [p, _] : outer_secret_) support.push_back(p);

    inner_key_ = trlwe_new_ternary_key(cfg_.N, 1, cfg_.inner_weight, so);
    gsw_key_ = trgsw_new_key(inner_key_, cfg_.ell, cfg_.base_bits);

    layout_ = compile_pbc_layout(cfg_.n, support, cfg_.buckets, rng);

    const size_t polys_per_rgsw = size_t(4 * cfg_.ell);
    bucket_offsets_.resize(cfg_.buckets + 1, 0);
    max_bucket_slots_ = 0;
    for (int g = 0; g < cfg_.buckets; ++g) {
      const size_t cnt = layout_.coordinates[g].size();
      bucket_offsets_[g + 1] = bucket_offsets_[g] + cnt;
      max_bucket_slots_ = std::max(max_bucket_slots_, cnt);
    }
    const size_t total_slots = bucket_offsets_[cfg_.buckets];
    pos_keys_.resize(total_slots * polys_per_rgsw * size_t(cfg_.N));
    if (cfg_.ternary) {
      neg_keys_.resize(total_slots * polys_per_rgsw * size_t(cfg_.N));
    }
    dummy_keys_.resize(size_t(cfg_.buckets) * polys_per_rgsw * size_t(cfg_.N));

    TRGSW tmp = trgsw_alloc_new_sample(cfg_.ell, cfg_.base_bits, 1, cfg_.N);
    auto copy_trgsw_to_slab = [&](Torus* dst, TRGSW src) {
      for (int row = 0; row < rows_; ++row) {
        std::memcpy(dst + size_t(2 * row) * size_t(cfg_.N),
                    src->samples[row]->a[0]->coeffs, size_t(cfg_.N) * sizeof(Torus));
        std::memcpy(dst + size_t(2 * row + 1) * size_t(cfg_.N),
                    src->samples[row]->b->coeffs, size_t(cfg_.N) * sizeof(Torus));
      }
    };

    for (int g = 0; g < cfg_.buckets; ++g) {
      const auto& coords = layout_.coordinates[g];
      for (size_t s = 0; s < coords.size(); ++s) {
        const int p = coords[s];
        const bool sel = (layout_.selected[g] == p);
        const size_t slot_idx = bucket_offsets_[g] + s;

        trgsw_monomial_sample(tmp, (sel && outer_key_->s[0]->coeffs[p] == 1) ? 1 : 0, 0, gsw_key_);
        copy_trgsw_to_slab(pos_keys_.data() + slot_idx * polys_per_rgsw * size_t(cfg_.N), tmp);

        if (cfg_.ternary) {
          trgsw_monomial_sample(tmp, (sel && outer_key_->s[0]->coeffs[p] == UINT64_MAX) ? 1 : 0, 0,
                                gsw_key_);
          copy_trgsw_to_slab(neg_keys_.data() + slot_idx * polys_per_rgsw * size_t(cfg_.N), tmp);
        }
      }
      trgsw_monomial_sample(tmp, (layout_.selected[g] == -1) ? 1 : 0, 0, gsw_key_);
      copy_trgsw_to_slab(dummy_keys_.data() + size_t(g) * polys_per_rgsw * size_t(cfg_.N), tmp);
    }
    free_trgsw(tmp);

    brk_payload_bytes_ =
        UINT64_C(32) * cfg_.N * cfg_.ell *
        static_cast<uint64_t>((cfg_.ternary ? 6 : 3) * cfg_.n + cfg_.buckets);

    packing_tail_ = std::make_unique<RevTracePackingTail>(
        cfg_.n, cfg_.N, cfg_.pack_ell, cfg_.pack_base_bits,
        cfg_.ks_ell, cfg_.ks_base_bits, outer_key_, inner_key_);

    init_workspace();
  }

  ~CoSPARBEvaluator() {
    packing_tail_.reset();
    if (gsw_key_) free_trgsw_key(gsw_key_);
    if (inner_key_) free_trlwe_key(inner_key_);
    if (outer_key_) free_trlwe_key(outer_key_);
    if (local_acc_) free_trlwe(local_acc_);
    if (digit_poly_) free_polynomial(digit_poly_);
    if (digit_dft_) free_DFT_polynomial(digit_dft_);
  }

  CoSPARBEvaluator(const CoSPARBEvaluator&) = delete;
  CoSPARBEvaluator& operator=(const CoSPARBEvaluator&) = delete;

  // Complete amortized PBS: RLWE(s, n) -> n refreshed slots -> RLWE(s, n).
  void bootstrap_batch(TRLWE out, TRLWE in, TRLWE tv, CoSPARBTimings& timings) {
    const int log_2N = exact_log2(2 * cfg_.N);
    const uint64_t b_offset = UINT64_C(1) << (64 - (cfg_.precision + 1) - 1);

    auto t0 = Clock::now();
    for (int i = 0; i < cfg_.n; ++i) {
      a_mask_[i] = static_cast<int>(torus2int(in->a[0]->coeffs[i], log_2N));
      a_mask_[i + cfg_.n] = (2 * cfg_.N - a_mask_[i]) & (2 * cfg_.N - 1);
    }
    build_public_spectrum();
    timings.public_fft_ms += elapsed_ms(t0);

    t0 = Clock::now();
    std::memset(local_acc_->a[0]->coeffs, 0, size_t(cfg_.N) * sizeof(Torus));
    for (int r = 0; r < cfg_.n; ++r) {
      const int b_exp = static_cast<int>(torus2int(in->b->coeffs[r] + b_offset, log_2N));
      poly_mul_by_xai_avx512(local_acc_->b->coeffs, tv->b->coeffs, cfg_.N, b_exp);
      decompose_into_panels(local_acc_, r);
    }

    for (int g = 0; g < cfg_.buckets; ++g) {
      const bool is_last_bucket = (g + 1 == cfg_.buckets);
      run_bucket(g, is_last_bucket);
    }
    timings.br_ms += elapsed_ms(t0);

    packing_tail_->pack_and_keyswitch(out, leaves_.data(), timings.pack_ms, timings.ks_ms);
  }

  const CoSPARBConfig& config() const noexcept { return cfg_; }
  TRLWE_Key outer_key() const noexcept { return outer_key_; }
  const SparseSecret& outer_secret() const noexcept { return outer_secret_; }
  uint64_t support_attempts() const noexcept { return support_attempts_; }
  uint64_t layout_attempts() const noexcept { return layout_.attempts; }

  uint64_t brk_payload_bytes() const noexcept { return brk_payload_bytes_; }
  uint64_t packing_payload_bytes() const noexcept { return packing_tail_->packing_payload_bytes(); }
  uint64_t return_ks_payload_bytes() const noexcept { return packing_tail_->return_ks_payload_bytes(); }
  uint64_t total_key_payload_bytes() const noexcept {
    return brk_payload_bytes_ + packing_tail_->packing_payload_bytes() +
           packing_tail_->return_ks_payload_bytes();
  }

 private:
  void validate_config() const {
    if (!is_power_of_two(cfg_.n) || !is_power_of_two(cfg_.N)) {
      throw std::invalid_argument("n and N must be powers of two");
    }
    if (!is_power_of_two(cfg_.panel_P) || cfg_.panel_P > F_ || (F_ % cfg_.panel_P) != 0) {
      throw std::invalid_argument("panel_P must divide N/2 and be a power of two");
    }
  }

  void init_workspace() {
    const int P = cfg_.panel_P;
    const size_t polys_per_rgsw = size_t(4 * cfg_.ell);

    a_mask_.resize(m_);
    leaves_.init(cfg_.n, cfg_.N);
    acc_dft_.init(cfg_.n, cfg_.N);

    pub_re_.resize(size_t(panels_) * size_t(m_) * size_t(P));
    pub_im_.resize(size_t(panels_) * size_t(m_) * size_t(P));
    kern_re_.resize(size_t(m_) * size_t(P));
    kern_im_.resize(size_t(m_) * size_t(P));
    work_a_re_.resize(size_t(m_) * size_t(P));
    work_a_im_.resize(size_t(m_) * size_t(P));
    work_b_re_.resize(size_t(m_) * size_t(P));
    work_b_im_.resize(size_t(m_) * size_t(P));

    // Panel-major digit spectra: [panel][row][r][2 (re, im)][P]
    dig_panels_.resize(size_t(panels_) * size_t(rows_) * size_t(cfg_.n) * 2 * size_t(P));
    if (rows_ > 1) {
      panel_acc_.resize(size_t(cfg_.n) * 4 * size_t(P));
    }

    exp_pos_.resize(max_bucket_slots_ * polys_per_rgsw * size_t(cfg_.N));
    if (cfg_.ternary) {
      exp_neg_.resize(max_bucket_slots_ * polys_per_rgsw * size_t(cfg_.N));
    }
    exp_dummy_.resize(polys_per_rgsw * size_t(cfg_.N));

    local_acc_ = trlwe_alloc_new_sample(1, cfg_.N);
    digit_poly_ = polynomial_new_torus_polynomial(cfg_.N);
    digit_dft_ = polynomial_new_DFT_polynomial(cfg_.N);

    // Precompute odd SPQLIOS root indices and exact (1 / 2n)-scaled unit roots.
    root_indices_.resize(F_);
    scaled_roots_re_.resize(2 * cfg_.N);
    scaled_roots_im_.resize(2 * cfg_.N);
    TorusPolynomial mono = polynomial_new_torus_polynomial(cfg_.N);
    DFT_Polynomial roots = polynomial_new_DFT_polynomial(cfg_.N);
    std::memset(mono->coeffs, 0, size_t(cfg_.N) * sizeof(Torus));
    mono->coeffs[1] = 1;
    polynomial_torus_to_DFT(roots, mono);
    const double pi = std::acos(-1.0);
    for (int f = 0; f < F_; ++f) {
      const int idx = static_cast<int>(
          std::llround(std::atan2(roots->coeffs[f + F_], roots->coeffs[f]) * cfg_.N / pi));
      if ((idx & 1) == 0) {
        throw std::runtime_error("inner DFT root index must be odd");
      }
      root_indices_[f] = ((idx % (2 * cfg_.N)) + 2 * cfg_.N) % (2 * cfg_.N);
    }
    const double inv_m = 1.0 / static_cast<double>(m_);
    for (int ph = 0; ph < 2 * cfg_.N; ++ph) {
      const Complex z = std::polar(inv_m, pi * static_cast<double>(ph) / static_cast<double>(cfg_.N));
      scaled_roots_re_[ph] = z.real();
      scaled_roots_im_[ph] = z.imag();
    }
    free_polynomial(mono);
    free_DFT_polynomial(roots);
  }

  inline double* dig_ptr(int panel, int row, int r) noexcept {
    return dig_panels_.data() +
           (((size_t(panel) * size_t(rows_) + size_t(row)) * size_t(cfg_.n) + size_t(r)) * 2 *
            size_t(cfg_.panel_P));
  }

  void build_public_spectrum() {
    const int P = cfg_.panel_P;
    const int mask_2N = 2 * cfg_.N - 1;
    for (int panel = 0; panel < panels_; ++panel) {
      const int first = panel * P;
      double* __restrict__ re = pub_re_.data() + size_t(panel) * size_t(m_) * size_t(P);
      double* __restrict__ im = pub_im_.data() + size_t(panel) * size_t(m_) * size_t(P);
      for (int i = 0; i < cfg_.n; ++i) {
        const int exp_neg = (2 * cfg_.N - a_mask_[i]) & mask_2N;
        double* __restrict__ r0 = re + size_t(i) * size_t(P);
        double* __restrict__ i0 = im + size_t(i) * size_t(P);
        double* __restrict__ r1 = re + size_t(i + cfg_.n) * size_t(P);
        double* __restrict__ i1 = im + size_t(i + cfg_.n) * size_t(P);
        for (int lane = 0; lane < P; ++lane) {
          const int ph = (root_indices_[first + lane] * exp_neg) & mask_2N;
          const double vr = scaled_roots_re_[ph];
          const double vi = scaled_roots_im_[ph];
          r0[lane] = vr;
          i0[lane] = vi;
          // Canonical conjugate relation v_{i+n} = conj(v_i) = X^{+a_i}.
          r1[lane] = vr;
          i1[lane] = -vi;
        }
      }
      outer_fft_.transform_forward(re, im, P);
    }
  }

  void decompose_into_panels(TRLWE src, int r) {
    const int P = cfg_.panel_P;
    for (int row = 0; row < rows_; ++row) {
      const uint64_t* coeffs = (row < cfg_.ell ? src->a[0] : src->b)->coeffs;
      poly_decompose_avx512(digit_poly_->coeffs, coeffs, cfg_.N, cfg_.base_bits, cfg_.ell,
                            row % cfg_.ell);
      polynomial_torus_to_DFT(digit_dft_, digit_poly_);
      const double* __restrict__ df_re = digit_dft_->coeffs;
      const double* __restrict__ df_im = digit_dft_->coeffs + F_;
      for (int panel = 0; panel < panels_; ++panel) {
        double* __restrict__ dst = dig_ptr(panel, row, r);
        std::memcpy(dst, df_re + panel * P, size_t(P) * sizeof(double));
        std::memcpy(dst + P, df_im + panel * P, size_t(P) * sizeof(double));
      }
    }
  }

  static inline void expand_slab_to_dft(double* __restrict__ dst_dft,
                                        const Torus* __restrict__ src_torus,
                                        size_t num_polys, int N) {
    for (size_t idx = 0; idx < num_polys; ++idx) {
      _TorusPolynomial tp{const_cast<Torus*>(src_torus + idx * size_t(N)), N};
      _DFT_Polynomial dp{dst_dft + idx * size_t(N), N};
      polynomial_torus_to_DFT(&dp, &tp);
    }
  }

  static inline void pointwise_mul_panel(double* __restrict__ zr, double* __restrict__ zi,
                                         const double* __restrict__ ar, const double* __restrict__ ai,
                                         const double* __restrict__ br, const double* __restrict__ bi,
                                         size_t count) noexcept {
    size_t i = 0;
#if defined(AVX512_OPT) && defined(__AVX512F__)
    for (; i + 8 <= count; i += 8) {
      const __m512d a = _mm512_load_pd(ar + i);
      const __m512d b = _mm512_load_pd(ai + i);
      const __m512d c = _mm512_load_pd(br + i);
      const __m512d d = _mm512_load_pd(bi + i);
      _mm512_store_pd(zr + i, _mm512_fmsub_pd(a, c, _mm512_mul_pd(b, d)));
      _mm512_store_pd(zi + i, _mm512_fmadd_pd(a, d, _mm512_mul_pd(b, c)));
    }
#endif
    for (; i < count; ++i) {
      zr[i] = std::fma(ar[i], br[i], -ai[i] * bi[i]);
      zi[i] = std::fma(ar[i], bi[i], ai[i] * br[i]);
    }
  }

  void synthesize_component(double* __restrict__ wr, double* __restrict__ wi,
                            const double* __restrict__ pr, const double* __restrict__ pi,
                            const std::vector<int>& coords, int poly_idx, int first) {
    const int P = cfg_.panel_P;
    const size_t polys_per_rgsw = size_t(4 * cfg_.ell);
    const size_t clear_elems = size_t(cfg_.ternary ? m_ : cfg_.n) * size_t(P);
    std::memset(kern_re_.data(), 0, clear_elems * sizeof(double));
    std::memset(kern_im_.data(), 0, clear_elems * sizeof(double));

    for (size_t s = 0; s < coords.size(); ++s) {
      const int p = coords[s];
      const double* __restrict__ pos =
          exp_pos_.data() + (s * polys_per_rgsw + size_t(poly_idx)) * size_t(cfg_.N);
      const size_t at = size_t(p) * size_t(P);
      std::memcpy(kern_re_.data() + at, pos + first, size_t(P) * sizeof(double));
      std::memcpy(kern_im_.data() + at, pos + F_ + first, size_t(P) * sizeof(double));
      if (cfg_.ternary) {
        const double* __restrict__ neg =
            exp_neg_.data() + (s * polys_per_rgsw + size_t(poly_idx)) * size_t(cfg_.N);
        const size_t at_neg = size_t(p + cfg_.n) * size_t(P);
        std::memcpy(kern_re_.data() + at_neg, neg + first, size_t(P) * sizeof(double));
        std::memcpy(kern_im_.data() + at_neg, neg + F_ + first, size_t(P) * sizeof(double));
      }
    }

    if (cfg_.ternary) {
      outer_fft_.transform_forward(kern_re_.data(), kern_im_.data(), P);
    } else {
      outer_fft_.transform_forward_first_half(kern_re_.data(), kern_im_.data(), P);
    }

    pointwise_mul_panel(wr, wi, kern_re_.data(), kern_im_.data(), pr, pi, size_t(m_) * size_t(P));
    outer_fft_.transform_inverse_first_half_unscaled(wr, wi, P);
  }

  // Fused dual-output (a, b) external-product accumulation across all n outputs
  // for a single (panel, row).
  void ep_panel_dual(int panel, int row) {
    const int P = cfg_.panel_P;
    const int first = panel * P;
    const bool is_first_row = (row == 0);
    const bool is_last_row = (row + 1 == rows_);

    const double* __restrict__ dummy_a = exp_dummy_.data() + size_t(2 * row) * size_t(cfg_.N);
    const double* __restrict__ dummy_b = exp_dummy_.data() + size_t(2 * row + 1) * size_t(cfg_.N);
    const double* __restrict__ d_ar = dummy_a + first;
    const double* __restrict__ d_ai = dummy_a + F_ + first;
    const double* __restrict__ d_br = dummy_b + first;
    const double* __restrict__ d_bi = dummy_b + F_ + first;

    for (int r = 0; r < cfg_.n; ++r) {
      const double* __restrict__ dig = dig_ptr(panel, row, r);
      const double* __restrict__ dr = dig;
      const double* __restrict__ di = dig + P;
      const double* __restrict__ war = work_a_re_.data() + size_t(r) * size_t(P);
      const double* __restrict__ wai = work_a_im_.data() + size_t(r) * size_t(P);
      const double* __restrict__ wbr = work_b_re_.data() + size_t(r) * size_t(P);
      const double* __restrict__ wbi = work_b_im_.data() + size_t(r) * size_t(P);

      double* __restrict__ dst_ar = nullptr;
      double* __restrict__ dst_ai = nullptr;
      double* __restrict__ dst_br = nullptr;
      double* __restrict__ dst_bi = nullptr;
      double* __restrict__ acc_base =
          (rows_ > 1) ? (panel_acc_.data() + size_t(r) * 4 * size_t(P)) : nullptr;

      if (is_last_row) {
        dst_ar = acc_dft_[r]->a[0]->coeffs + first;
        dst_ai = acc_dft_[r]->a[0]->coeffs + F_ + first;
        dst_br = acc_dft_[r]->b->coeffs + first;
        dst_bi = acc_dft_[r]->b->coeffs + F_ + first;
      } else {
        dst_ar = acc_base;
        dst_ai = acc_base + P;
        dst_br = acc_base + 2 * P;
        dst_bi = acc_base + 3 * P;
      }

      int lane = 0;
#if defined(AVX512_OPT) && defined(__AVX512F__)
      for (; lane + 8 <= P; lane += 8) {
        const __m512d xr = _mm512_load_pd(dr + lane);
        const __m512d xi = _mm512_load_pd(di + lane);
        const __m512d car = _mm512_add_pd(_mm512_load_pd(war + lane), _mm512_load_pd(d_ar + lane));
        const __m512d cai = _mm512_add_pd(_mm512_load_pd(wai + lane), _mm512_load_pd(d_ai + lane));
        const __m512d cbr = _mm512_add_pd(_mm512_load_pd(wbr + lane), _mm512_load_pd(d_br + lane));
        const __m512d cbi = _mm512_add_pd(_mm512_load_pd(wbi + lane), _mm512_load_pd(d_bi + lane));

        __m512d par = _mm512_fmsub_pd(xr, car, _mm512_mul_pd(xi, cai));
        __m512d pai = _mm512_fmadd_pd(xr, cai, _mm512_mul_pd(xi, car));
        __m512d pbr = _mm512_fmsub_pd(xr, cbr, _mm512_mul_pd(xi, cbi));
        __m512d pbi = _mm512_fmadd_pd(xr, cbi, _mm512_mul_pd(xi, cbr));

        if (!is_first_row) {
          par = _mm512_add_pd(par, _mm512_load_pd(acc_base + lane));
          pai = _mm512_add_pd(pai, _mm512_load_pd(acc_base + P + lane));
          pbr = _mm512_add_pd(pbr, _mm512_load_pd(acc_base + 2 * P + lane));
          pbi = _mm512_add_pd(pbi, _mm512_load_pd(acc_base + 3 * P + lane));
        }
        _mm512_store_pd(dst_ar + lane, par);
        _mm512_store_pd(dst_ai + lane, pai);
        _mm512_store_pd(dst_br + lane, pbr);
        _mm512_store_pd(dst_bi + lane, pbi);
      }
#endif
      for (; lane < P; ++lane) {
        const double xr = dr[lane], xi = di[lane];
        const double car = war[lane] + d_ar[lane], cai = wai[lane] + d_ai[lane];
        const double cbr = wbr[lane] + d_br[lane], cbi = wbi[lane] + d_bi[lane];
        double par = std::fma(xr, car, -xi * cai);
        double pai = std::fma(xr, cai, xi * car);
        double pbr = std::fma(xr, cbr, -xi * cbi);
        double pbi = std::fma(xr, cbi, xi * cbr);
        if (!is_first_row) {
          par += acc_base[lane];
          pai += acc_base[P + lane];
          pbr += acc_base[2 * P + lane];
          pbi += acc_base[3 * P + lane];
        }
        dst_ar[lane] = par;
        dst_ai[lane] = pai;
        dst_br[lane] = pbr;
        dst_bi[lane] = pbi;
      }
    }
  }

  void run_bucket(int g, bool is_last_bucket) {
    const auto& coords = layout_.coordinates[g];
    const size_t num_slots = coords.size();
    const size_t polys_per_rgsw = size_t(4 * cfg_.ell);
    const size_t slot_off = bucket_offsets_[g] * polys_per_rgsw * size_t(cfg_.N);

    expand_slab_to_dft(exp_pos_.data(), pos_keys_.data() + slot_off, num_slots * polys_per_rgsw,
                       cfg_.N);
    if (cfg_.ternary) {
      expand_slab_to_dft(exp_neg_.data(), neg_keys_.data() + slot_off, num_slots * polys_per_rgsw,
                         cfg_.N);
    }
    expand_slab_to_dft(exp_dummy_.data(),
                       dummy_keys_.data() + size_t(g) * polys_per_rgsw * size_t(cfg_.N),
                       polys_per_rgsw, cfg_.N);

    const int P = cfg_.panel_P;
    for (int panel = 0; panel < panels_; ++panel) {
      const int first = panel * P;
      const double* pr = pub_re_.data() + size_t(panel) * size_t(m_) * size_t(P);
      const double* pi = pub_im_.data() + size_t(panel) * size_t(m_) * size_t(P);
      for (int row = 0; row < rows_; ++row) {
        synthesize_component(work_a_re_.data(), work_a_im_.data(), pr, pi, coords, 2 * row, first);
        synthesize_component(work_b_re_.data(), work_b_im_.data(), pr, pi, coords, 2 * row + 1,
                             first);
        ep_panel_dual(panel, row);
      }
    }

    if (!is_last_bucket) {
      for (int r = 0; r < cfg_.n; ++r) {
        trlwe_from_DFT(local_acc_, acc_dft_[r]);
        decompose_into_panels(local_acc_, r);
      }
    } else {
      for (int r = 0; r < cfg_.n; ++r) {
        trlwe_from_DFT(leaves_[r], acc_dft_[r]);
      }
    }
  }

  CoSPARBConfig cfg_;
  int F_ = 0;
  int m_ = 0;
  int panels_ = 0;
  int rows_ = 0;
  BatchedOuterFFT outer_fft_;

  TRLWE_Key outer_key_ = nullptr;
  TRLWE_Key inner_key_ = nullptr;
  TRGSW_Key gsw_key_ = nullptr;
  SparseSecret outer_secret_;
  uint64_t support_attempts_ = 0;
  PbcLayout layout_;

  size_t max_bucket_slots_ = 0;
  std::vector<size_t> bucket_offsets_;
  AlignedBuffer<Torus> pos_keys_;
  AlignedBuffer<Torus> neg_keys_;
  AlignedBuffer<Torus> dummy_keys_;
  std::unique_ptr<RevTracePackingTail> packing_tail_;
  uint64_t brk_payload_bytes_ = 0;

  // Persistent runtime workspace
  std::vector<int> a_mask_;
  ContiguousTRLWEArray leaves_;
  ContiguousTRLWEDFTArray acc_dft_;
  AlignedBuffer<double> pub_re_;
  AlignedBuffer<double> pub_im_;
  AlignedBuffer<double> kern_re_;
  AlignedBuffer<double> kern_im_;
  AlignedBuffer<double> work_a_re_;
  AlignedBuffer<double> work_a_im_;
  AlignedBuffer<double> work_b_re_;
  AlignedBuffer<double> work_b_im_;
  AlignedBuffer<double> dig_panels_;
  AlignedBuffer<double> panel_acc_;
  AlignedBuffer<double> exp_pos_;
  AlignedBuffer<double> exp_neg_;
  AlignedBuffer<double> exp_dummy_;

  TRLWE local_acc_ = nullptr;
  TorusPolynomial digit_poly_ = nullptr;
  DFT_Polynomial digit_dft_ = nullptr;

  std::vector<int> root_indices_;
  std::vector<double> scaled_roots_re_;
  std::vector<double> scaled_roots_im_;
};

}  // namespace cospar
