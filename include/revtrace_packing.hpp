#pragma once

#include "cospar_common.hpp"
#include <memory>

namespace cospar {

class KSWorkspace {
 public:
  explicit KSWorkspace(int degree)
      : N_(degree),
        digit_(polynomial_new_torus_polynomial(degree)),
        digit_dft_(polynomial_new_DFT_polynomial(degree)),
        acc_(trlwe_alloc_new_DFT_sample(1, degree)),
        prod_(trlwe_alloc_new_sample(1, degree)),
        perm_(trlwe_alloc_new_sample(1, degree)) {}

  ~KSWorkspace() {
    free_polynomial(digit_);
    free_DFT_polynomial(digit_dft_);
    free_trlwe(acc_);
    free_trlwe(prod_);
    free_trlwe(perm_);
  }

  KSWorkspace(const KSWorkspace&) = delete;
  KSWorkspace& operator=(const KSWorkspace&) = delete;

  void keyswitch(TRLWE out, TRLWE in, TRLWE_KS_Key key) {
    bool first = true;
    for (int c = 0; c < key->k; ++c) {
      for (int j = 0; j < key->t; ++j) {
        poly_decompose_avx512(digit_->coeffs, in->a[c]->coeffs, N_, key->base_bit, key->t, j);
        polynomial_torus_to_DFT(digit_dft_, digit_);
        if (first) {
          polynomial_mul_DFT(acc_->a[0], key->s[c][j]->a[0], digit_dft_);
          polynomial_mul_DFT(acc_->b, key->s[c][j]->b, digit_dft_);
          first = false;
        } else {
          polynomial_mul_addto_DFT(acc_->a[0], key->s[c][j]->a[0], digit_dft_);
          polynomial_mul_addto_DFT(acc_->b, key->s[c][j]->b, digit_dft_);
        }
      }
    }
    trlwe_from_DFT(prod_, acc_);
    vec_sub_u64(out->b->coeffs, in->b->coeffs, prod_->b->coeffs, N_);
    vec_negate_copy_u64(out->a[0]->coeffs, prod_->a[0]->coeffs, N_);
  }

  void eval_auto_neg1(TRLWE out, TRLWE in, TRLWE_KS_Key aut_neg1_key) {
    poly_permute_neg1_avx512(perm_->a[0]->coeffs, in->a[0]->coeffs, N_);
    poly_permute_neg1_avx512(perm_->b->coeffs, in->b->coeffs, N_);
    keyswitch(out, perm_, aut_neg1_key);
  }

  // General HomAuto_{gen} for odd Galois generator `gen`.
  void eval_auto_gen(TRLWE out, TRLWE in, uint64_t gen, TRLWE_KS_Key aut_key) {
    polynomial_permute(perm_->a[0], in->a[0], gen);
    polynomial_permute(perm_->b, in->b, gen);
    keyswitch(out, perm_, aut_key);
  }

 private:
  int N_;
  TorusPolynomial digit_;
  DFT_Polynomial digit_dft_;
  TRLWE_DFT acc_;
  TRLWE prod_;
  TRLWE perm_;
};

class RevTracePackingTail {
 public:
  RevTracePackingTail(int outer_n, int inner_N, int pack_ell, int pack_base_bits,
                      int ks_ell, int ks_base_bits, TRLWE_Key outer_key, TRLWE_Key inner_key)
      : n_(outer_n),
        N_(inner_N),
        groups_((outer_n >= inner_N) ? (outer_n / inner_N) : 1),
        ks_rank_((outer_n < inner_N) ? (inner_N / outer_n) : 1),
        levels_(exact_log2(std::min(outer_n, inner_N))),
        rt_ws_(inner_N),
        ret_ws_(outer_n != inner_N ? std::make_unique<KSWorkspace>(outer_n) : nullptr) {
    if (!is_power_of_two(outer_n) || !is_power_of_two(inner_N) ||
        outer_n < 1024 || inner_N < 1024 || outer_n > 16384 || inner_N > 16384) {
      throw std::invalid_argument(
          "RevTracePackingTail requires power-of-two n, N in [1024, 16384]");
    }

    lifted_key_ = trlwe_alloc_key(n_, ks_rank_, inner_key->sigma);
    if (ks_rank_ == 1) {
      std::fill_n(lifted_key_->s[0]->coeffs, n_, uint64_t(0));
      for (int i = 0; i < N_; ++i) {
        lifted_key_->s[0]->coeffs[groups_ * i] = inner_key->s[0]->coeffs[i];
      }
      polynomial_torus_to_DFT(lifted_key_->s_dft[0], lifted_key_->s[0]);
    } else {
      const Torus* z = inner_key->s[0]->coeffs;
      for (int i = 0; i < n_; ++i) {
        lifted_key_->s[0]->coeffs[i] = z[ks_rank_ * i];
      }
      polynomial_torus_to_DFT(lifted_key_->s_dft[0], lifted_key_->s[0]);
      for (int c = 1; c < ks_rank_; ++c) {
        lifted_key_->s[c]->coeffs[0] = uint64_t(0) - z[N_ - c];
        for (int u = 1; u < n_; ++u) {
          lifted_key_->s[c]->coeffs[u] = z[ks_rank_ * (u - 1) + (ks_rank_ - c)];
        }
        polynomial_torus_to_DFT(lifted_key_->s_dft[c], lifted_key_->s[c]);
      }
    }

    TRLWE_Key perm_key = trlwe_alloc_key(N_, 1, inner_key->sigma);
    for (int ell = 1; ell <= levels_; ++ell) {
      polynomial_permute(perm_key->s[0], inner_key->s[0], (UINT64_C(1) << ell) + 1);
      rt_keys_.push_back(trlwe_new_KS_key(inner_key, perm_key, pack_ell, pack_base_bits));
    }
    free_trlwe_key(perm_key);

    return_key_ = trlwe_new_KS_key(outer_key, lifted_key_, ks_ell, ks_base_bits);
    packed_ = trlwe_alloc_new_sample(ks_rank_, n_);
    block_ = trlwe_alloc_new_sample(1, N_);
    for (int d = 0; d < levels_; ++d) {
      even_.push_back(trlwe_alloc_new_sample(1, N_));
      odd_.push_back(trlwe_alloc_new_sample(1, N_));
      rotated_.push_back(trlwe_alloc_new_sample(1, N_));
      aut_.push_back(trlwe_alloc_new_sample(1, N_));
    }

    packing_payload_bytes_ = UINT64_C(16) * N_ * pack_ell * levels_;
    return_ks_payload_bytes_ = UINT64_C(16) * n_ * ks_rank_ * ks_ell;
  }

  ~RevTracePackingTail() {
    for (auto k : rt_keys_) free_trlwe_ks_key(k);
    if (return_key_) free_trlwe_ks_key(return_key_);
    for (auto* vec : {&even_, &odd_, &rotated_, &aut_}) {
      for (auto c : *vec) free_trlwe(c);
    }
    if (block_) free_trlwe(block_);
    if (packed_) free_trlwe(packed_);
    if (lifted_key_) free_trlwe_key(lifted_key_);
  }

  RevTracePackingTail(const RevTracePackingTail&) = delete;
  RevTracePackingTail& operator=(const RevTracePackingTail&) = delete;

  void pack_and_keyswitch(TRLWE out, TRLWE* leaves, double& pack_ms, double& ks_ms) {
    auto t0 = Clock::now();
    if (ks_rank_ == 1) {
      for (int g = 0; g < groups_; ++g) {
        recurse(block_, leaves, g, groups_, levels_);
        if (groups_ == 1) {
          std::memcpy(packed_->a[0]->coeffs, block_->a[0]->coeffs, size_t(N_) * sizeof(uint64_t));
          std::memcpy(packed_->b->coeffs, block_->b->coeffs, size_t(N_) * sizeof(uint64_t));
        } else {
          for (int t = 0; t < N_; ++t) {
            const int idx = groups_ * t + g;
            packed_->a[0]->coeffs[idx] = block_->a[0]->coeffs[t];
            packed_->b->coeffs[idx] = block_->b->coeffs[t];
          }
        }
      }
    } else {
      recurse(block_, leaves, 0, 1, levels_);
      const Torus* a_src = block_->a[0]->coeffs;
      const Torus* b_src = block_->b->coeffs;
      for (int c = 0; c < ks_rank_; ++c) {
        Torus* dst_a = packed_->a[c]->coeffs;
        for (int i = 0; i < n_; ++i) {
          dst_a[i] = a_src[ks_rank_ * i + c];
        }
      }
      for (int i = 0; i < n_; ++i) {
        packed_->b->coeffs[i] = b_src[ks_rank_ * i];
      }
    }
    pack_ms += elapsed_ms(t0);

    t0 = Clock::now();
    (ret_ws_ ? *ret_ws_ : rt_ws_).keyswitch(out, packed_, return_key_);
    ks_ms += elapsed_ms(t0);
  }

  uint64_t packing_payload_bytes() const noexcept { return packing_payload_bytes_; }
  uint64_t return_ks_payload_bytes() const noexcept { return return_ks_payload_bytes_; }

 private:
  void recurse(TRLWE out, TRLWE* leaves, int offset, int stride, int ell) {
    if (ell == 0) {
      trlwe_copy(out, leaves[offset]);
      return;
    }
    const int d = ell - 1;
    recurse(even_[d], leaves, offset, 2 * stride, d);
    recurse(odd_[d], leaves, offset + stride, 2 * stride, d);
    trlwe_mul_by_xai_fast(rotated_[d], odd_[d], N_ / (1 << ell));
    trlwe_sub_fast(even_[d], even_[d], rotated_[d]);
    poly_halve_avx512(even_[d]->a[0]->coeffs, N_);
    poly_halve_avx512(even_[d]->b->coeffs, N_);
    const uint64_t gen = (UINT64_C(1) << ell) + 1;
    rt_ws_.eval_auto_gen(aut_[d], even_[d], gen, rt_keys_[d]);
    trlwe_add_fast(out, even_[d], aut_[d]);
    trlwe_addto_fast(out, rotated_[d]);
  }

  int n_;
  int N_;
  int groups_;
  int ks_rank_;
  int levels_;
  TRLWE_Key lifted_key_ = nullptr;
  TRLWE packed_ = nullptr;
  TRLWE block_ = nullptr;
  TRLWE_KS_Key return_key_ = nullptr;
  std::vector<TRLWE_KS_Key> rt_keys_;
  std::vector<TRLWE> even_, odd_, rotated_, aut_;
  KSWorkspace rt_ws_;
  std::unique_ptr<KSWorkspace> ret_ws_;
  uint64_t packing_payload_bytes_ = 0;
  uint64_t return_ks_payload_bytes_ = 0;
};

}  // namespace cospar
