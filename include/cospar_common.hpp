#pragma once

#include <mosfhet.h>
#if defined(AVX512_OPT) && defined(__AVX512F__)
#include <immintrin.h>
#endif

#include <algorithm>
#include <array>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <unistd.h>
#include <utility>
#include <vector>

#if defined(__linux__)
#include <sys/mman.h>
#endif

namespace cospar {

using Complex = std::complex<double>;
using Clock = std::chrono::steady_clock;

inline double elapsed_ms(Clock::time_point start) {
  return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

inline constexpr bool is_power_of_two(int n) {
  return n > 0 && (n & (n - 1)) == 0;
}

inline int exact_log2(int n) {
  int r = 0;
  while ((1 << r) < n) ++r;
  return r;
}

// 64B-aligned RAII buffer; Linux THP for allocations >= 2 MiB.
template <typename T>
class AlignedBuffer {
 public:
  AlignedBuffer() = default;
  explicit AlignedBuffer(size_t count) { resize(count); }
  ~AlignedBuffer() { release(); }

  AlignedBuffer(const AlignedBuffer&) = delete;
  AlignedBuffer& operator=(const AlignedBuffer&) = delete;

  AlignedBuffer(AlignedBuffer&& other) noexcept
      : data_(other.data_), count_(other.count_), capacity_(other.capacity_) {
    other.data_ = nullptr;
    other.count_ = 0;
    other.capacity_ = 0;
  }

  AlignedBuffer& operator=(AlignedBuffer&& other) noexcept {
    if (this != &other) {
      release();
      data_ = other.data_;
      count_ = other.count_;
      capacity_ = other.capacity_;
      other.data_ = nullptr;
      other.count_ = 0;
      other.capacity_ = 0;
    }
    return *this;
  }

  void resize(size_t count) {
    if (count <= capacity_) {
      count_ = count;
      return;
    }
    release();
    if (count == 0) return;
    const size_t bytes = ((count * sizeof(T) + 63) / 64) * 64;
    void* ptr = nullptr;
#if defined(__linux__)
    constexpr size_t kHugeThreshold = size_t(2) << 20;
    const size_t align = (bytes >= kHugeThreshold) ? (size_t(2) << 20) : 64;
    if (::posix_memalign(&ptr, align, bytes) != 0 || !ptr) {
      throw std::bad_alloc();
    }
#ifdef MADV_HUGEPAGE
    if (bytes >= kHugeThreshold) {
      (void)::madvise(ptr, bytes, MADV_HUGEPAGE);
    }
#endif
#else
    if (::posix_memalign(&ptr, 64, bytes) != 0 || !ptr) {
      throw std::bad_alloc();
    }
#endif
    std::memset(ptr, 0, bytes);
    data_ = static_cast<T*>(ptr);
    count_ = count;
    capacity_ = count;
  }

  void zero() {
    if (data_ && count_ > 0) {
      std::memset(data_, 0, count_ * sizeof(T));
    }
  }

  T* data() noexcept { return data_; }
  const T* data() const noexcept { return data_; }
  size_t size() const noexcept { return count_; }
  size_t bytes() const noexcept { return count_ * sizeof(T); }

  T& operator[](size_t i) noexcept { return data_[i]; }
  const T& operator[](size_t i) const noexcept { return data_[i]; }

 private:
  void release() noexcept {
    if (data_) {
      std::free(data_);
      data_ = nullptr;
      count_ = 0;
      capacity_ = 0;
    }
  }

  T* data_ = nullptr;
  size_t count_ = 0;
  size_t capacity_ = 0;
};

// /dev/urandom stream; deterministic override is for tests only.
class CsPrng {
 public:
  using result_type = uint64_t;

  explicit CsPrng(bool deterministic_test = false, uint64_t seed = 1)
      : deterministic_(deterministic_test), test_rng_(seed) {
    if (!deterministic_) {
      fd_ = ::open("/dev/urandom", O_RDONLY | O_CLOEXEC);
      if (fd_ < 0) {
        throw std::runtime_error("failed to open /dev/urandom");
      }
    }
  }

  ~CsPrng() {
    if (fd_ >= 0) ::close(fd_);
  }

  CsPrng(const CsPrng&) = delete;
  CsPrng& operator=(const CsPrng&) = delete;

  static constexpr result_type min() { return 0; }
  static constexpr result_type max() { return std::numeric_limits<result_type>::max(); }

  result_type operator()() {
    if (deterministic_) return test_rng_();
    if (pos_ == buf_.size()) refill();
    return buf_[pos_++];
  }

  uint32_t next_u32() {
    return static_cast<uint32_t>((*this)());
  }

  // Unbiased integer in [0, bound) via rejection threshold.
  uint32_t uniform_u32(uint32_t bound) {
    if (bound <= 1) return 0;
    const uint32_t threshold = (uint32_t(0) - bound) % bound;
    uint32_t x;
    do {
      x = next_u32();
    } while (x < threshold);
    return x % bound;
  }

 private:
  void refill() {
    size_t filled = 0;
    auto* dst = reinterpret_cast<unsigned char*>(buf_.data());
    while (filled < sizeof(buf_)) {
      const ssize_t got = ::read(fd_, dst + filled, sizeof(buf_) - filled);
      if (got < 0 && errno == EINTR) continue;
      if (got <= 0) throw std::runtime_error("short read from /dev/urandom");
      filled += static_cast<size_t>(got);
    }
    pos_ = 0;
  }

  bool deterministic_ = false;
  int fd_ = -1;
  std::mt19937_64 test_rng_;
  std::array<uint64_t, 512> buf_{};
  size_t pos_ = 512;
};

inline void poly_decompose_avx512(uint64_t* __restrict__ out,
                                  const uint64_t* __restrict__ in,
                                  int N, int Bg_bit, int ell, int digit_idx) {
  const uint64_t half_Bg = UINT64_C(1) << (Bg_bit - 1);
  const uint64_t h_mask = (UINT64_C(1) << Bg_bit) - 1;
  const int h_bit = 64 - (digit_idx + 1) * Bg_bit;
  uint64_t offset = UINT64_C(1) << (64 - ell * Bg_bit - 1);
  for (int k = 0; k < ell; ++k) {
    offset += UINT64_C(1) << (64 - k * Bg_bit - 1);
  }
  int c = 0;
#if defined(AVX512_OPT) && defined(__AVX512F__)
  const __m512i v_off = _mm512_set1_epi64(static_cast<int64_t>(offset));
  const __m512i v_mask = _mm512_set1_epi64(static_cast<int64_t>(h_mask));
  const __m512i v_half = _mm512_set1_epi64(static_cast<int64_t>(half_Bg));
  const __m128i v_shift = _mm_cvtsi64_si128(h_bit);
  for (; c + 16 <= N; c += 16) {
    __m512i x0 = _mm512_add_epi64(_mm512_loadu_si512(in + c), v_off);
    __m512i x1 = _mm512_add_epi64(_mm512_loadu_si512(in + c + 8), v_off);
    x0 = _mm512_sub_epi64(_mm512_and_si512(_mm512_srl_epi64(x0, v_shift), v_mask), v_half);
    x1 = _mm512_sub_epi64(_mm512_and_si512(_mm512_srl_epi64(x1, v_shift), v_mask), v_half);
    _mm512_storeu_si512(out + c, x0);
    _mm512_storeu_si512(out + c + 8, x1);
  }
  for (; c + 8 <= N; c += 8) {
    __m512i x0 = _mm512_add_epi64(_mm512_loadu_si512(in + c), v_off);
    x0 = _mm512_sub_epi64(_mm512_and_si512(_mm512_srl_epi64(x0, v_shift), v_mask), v_half);
    _mm512_storeu_si512(out + c, x0);
  }
#endif
  for (; c < N; ++c) {
    out[c] = (((in[c] + offset) >> h_bit) & h_mask) - half_Bg;
  }
}

inline void vec_negate_copy_u64(uint64_t* __restrict__ dst,
                                const uint64_t* __restrict__ src,
                                int len) {
  int i = 0;
#if defined(AVX512_OPT) && defined(__AVX512F__)
  const __m512i zero = _mm512_setzero_si512();
  for (; i + 16 <= len; i += 16) {
    _mm512_storeu_si512(dst + i, _mm512_sub_epi64(zero, _mm512_loadu_si512(src + i)));
    _mm512_storeu_si512(dst + i + 8, _mm512_sub_epi64(zero, _mm512_loadu_si512(src + i + 8)));
  }
  for (; i + 8 <= len; i += 8) {
    _mm512_storeu_si512(dst + i, _mm512_sub_epi64(zero, _mm512_loadu_si512(src + i)));
  }
  if (i < len) {
    const __mmask8 mask = static_cast<__mmask8>((1u << (len - i)) - 1u);
    const __m512i v = _mm512_maskz_loadu_epi64(mask, src + i);
    _mm512_mask_storeu_epi64(dst + i, mask, _mm512_sub_epi64(zero, v));
    return;
  }
#endif
  for (; i < len; ++i) dst[i] = uint64_t(0) - src[i];
}

inline void vec_add_u64(uint64_t* __restrict__ out,
                        const uint64_t* __restrict__ a,
                        const uint64_t* __restrict__ b,
                        int len) {
  int i = 0;
#if defined(AVX512_OPT) && defined(__AVX512F__)
  for (; i + 16 <= len; i += 16) {
    _mm512_storeu_si512(out + i, _mm512_add_epi64(_mm512_loadu_si512(a + i), _mm512_loadu_si512(b + i)));
    _mm512_storeu_si512(out + i + 8, _mm512_add_epi64(_mm512_loadu_si512(a + i + 8), _mm512_loadu_si512(b + i + 8)));
  }
  for (; i + 8 <= len; i += 8) {
    _mm512_storeu_si512(out + i, _mm512_add_epi64(_mm512_loadu_si512(a + i), _mm512_loadu_si512(b + i)));
  }
  if (i < len) {
    const __mmask8 mask = static_cast<__mmask8>((1u << (len - i)) - 1u);
    const __m512i va = _mm512_maskz_loadu_epi64(mask, a + i);
    const __m512i vb = _mm512_maskz_loadu_epi64(mask, b + i);
    _mm512_mask_storeu_epi64(out + i, mask, _mm512_add_epi64(va, vb));
    return;
  }
#endif
  for (; i < len; ++i) out[i] = a[i] + b[i];
}

inline void vec_sub_u64(uint64_t* __restrict__ out,
                        const uint64_t* __restrict__ a,
                        const uint64_t* __restrict__ b,
                        int len) {
  int i = 0;
#if defined(AVX512_OPT) && defined(__AVX512F__)
  for (; i + 16 <= len; i += 16) {
    _mm512_storeu_si512(out + i, _mm512_sub_epi64(_mm512_loadu_si512(a + i), _mm512_loadu_si512(b + i)));
    _mm512_storeu_si512(out + i + 8, _mm512_sub_epi64(_mm512_loadu_si512(a + i + 8), _mm512_loadu_si512(b + i + 8)));
  }
  for (; i + 8 <= len; i += 8) {
    _mm512_storeu_si512(out + i, _mm512_sub_epi64(_mm512_loadu_si512(a + i), _mm512_loadu_si512(b + i)));
  }
  if (i < len) {
    const __mmask8 mask = static_cast<__mmask8>((1u << (len - i)) - 1u);
    const __m512i va = _mm512_maskz_loadu_epi64(mask, a + i);
    const __m512i vb = _mm512_maskz_loadu_epi64(mask, b + i);
    _mm512_mask_storeu_epi64(out + i, mask, _mm512_sub_epi64(va, vb));
    return;
  }
#endif
  for (; i < len; ++i) out[i] = a[i] - b[i];
}

inline void vec_neg_sub_u64(uint64_t* __restrict__ out,
                            const uint64_t* __restrict__ a,
                            const uint64_t* __restrict__ b,
                            int len) {
  // out[i] = -a[i] - b[i]
  int i = 0;
#if defined(AVX512_OPT) && defined(__AVX512F__)
  const __m512i zero = _mm512_setzero_si512();
  for (; i + 16 <= len; i += 16) {
    const __m512i s0 = _mm512_add_epi64(_mm512_loadu_si512(a + i), _mm512_loadu_si512(b + i));
    const __m512i s1 = _mm512_add_epi64(_mm512_loadu_si512(a + i + 8), _mm512_loadu_si512(b + i + 8));
    _mm512_storeu_si512(out + i, _mm512_sub_epi64(zero, s0));
    _mm512_storeu_si512(out + i + 8, _mm512_sub_epi64(zero, s1));
  }
  for (; i + 8 <= len; i += 8) {
    const __m512i s0 = _mm512_add_epi64(_mm512_loadu_si512(a + i), _mm512_loadu_si512(b + i));
    _mm512_storeu_si512(out + i, _mm512_sub_epi64(zero, s0));
  }
  if (i < len) {
    const __mmask8 mask = static_cast<__mmask8>((1u << (len - i)) - 1u);
    const __m512i va = _mm512_maskz_loadu_epi64(mask, a + i);
    const __m512i vb = _mm512_maskz_loadu_epi64(mask, b + i);
    _mm512_mask_storeu_epi64(out + i, mask, _mm512_sub_epi64(zero, _mm512_add_epi64(va, vb)));
    return;
  }
#endif
  for (; i < len; ++i) out[i] = uint64_t(0) - a[i] - b[i];
}

// out = X^a * in mod (X^N + 1)
inline void poly_mul_by_xai_avx512(uint64_t* __restrict__ out,
                                   const uint64_t* __restrict__ in,
                                   int N, int a) {
  a &= (2 * N - 1);
  if (a == 0) {
    std::memcpy(out, in, size_t(N) * sizeof(uint64_t));
    return;
  }
  if (a < N) {
    vec_negate_copy_u64(out, in + (N - a), a);
    std::memcpy(out + a, in, size_t(N - a) * sizeof(uint64_t));
  } else {
    const int s = a - N;
    if (s > 0) std::memcpy(out, in + (N - s), size_t(s) * sizeof(uint64_t));
    vec_negate_copy_u64(out + s, in, N - s);
  }
}

inline void trlwe_mul_by_xai_fast(TRLWE out, TRLWE in, int a) {
  const int N = out->b->N;
  poly_mul_by_xai_avx512(out->a[0]->coeffs, in->a[0]->coeffs, N, a);
  poly_mul_by_xai_avx512(out->b->coeffs, in->b->coeffs, N, a);
}

// out = (X^a - 1) * in mod (X^N + 1)
inline void poly_mul_by_xai_minus_1_avx512(uint64_t* __restrict__ out,
                                           const uint64_t* __restrict__ in,
                                           int N, int a) {
  a &= (2 * N - 1);
  if (a == 0) {
    std::memset(out, 0, size_t(N) * sizeof(uint64_t));
    return;
  }
  if (a < N) {
    vec_neg_sub_u64(out, in + (N - a), in, a);
    vec_sub_u64(out + a, in, in + a, N - a);
  } else {
    const int s = a - N;
    if (s > 0) vec_sub_u64(out, in + (N - s), in, s);
    vec_neg_sub_u64(out + s, in, in + s, N - s);
  }
}

inline void trlwe_mul_by_xai_minus_1_fast(TRLWE out, TRLWE in, int a) {
  const int N = out->b->N;
  poly_mul_by_xai_minus_1_avx512(out->a[0]->coeffs, in->a[0]->coeffs, N, a);
  poly_mul_by_xai_minus_1_avx512(out->b->coeffs, in->b->coeffs, N, a);
}

inline void vec_addto_u64(uint64_t* __restrict__ out,
                          const uint64_t* __restrict__ in,
                          int len) {
  int i = 0;
#if defined(AVX512_OPT) && defined(__AVX512F__)
  for (; i + 16 <= len; i += 16) {
    _mm512_storeu_si512(out + i, _mm512_add_epi64(_mm512_loadu_si512(out + i), _mm512_loadu_si512(in + i)));
    _mm512_storeu_si512(out + i + 8, _mm512_add_epi64(_mm512_loadu_si512(out + i + 8), _mm512_loadu_si512(in + i + 8)));
  }
  for (; i + 8 <= len; i += 8) {
    _mm512_storeu_si512(out + i, _mm512_add_epi64(_mm512_loadu_si512(out + i), _mm512_loadu_si512(in + i)));
  }
  if (i < len) {
    const __mmask8 mask = static_cast<__mmask8>((1u << (len - i)) - 1u);
    const __m512i vo = _mm512_maskz_loadu_epi64(mask, out + i);
    const __m512i vi = _mm512_maskz_loadu_epi64(mask, in + i);
    _mm512_mask_storeu_epi64(out + i, mask, _mm512_add_epi64(vo, vi));
    return;
  }
#endif
  for (; i < len; ++i) out[i] += in[i];
}

inline void vec_subto_u64(uint64_t* __restrict__ out,
                          const uint64_t* __restrict__ in,
                          int len) {
  int i = 0;
#if defined(AVX512_OPT) && defined(__AVX512F__)
  for (; i + 16 <= len; i += 16) {
    _mm512_storeu_si512(out + i, _mm512_sub_epi64(_mm512_loadu_si512(out + i), _mm512_loadu_si512(in + i)));
    _mm512_storeu_si512(out + i + 8, _mm512_sub_epi64(_mm512_loadu_si512(out + i + 8), _mm512_loadu_si512(in + i + 8)));
  }
  for (; i + 8 <= len; i += 8) {
    _mm512_storeu_si512(out + i, _mm512_sub_epi64(_mm512_loadu_si512(out + i), _mm512_loadu_si512(in + i)));
  }
  if (i < len) {
    const __mmask8 mask = static_cast<__mmask8>((1u << (len - i)) - 1u);
    const __m512i vo = _mm512_maskz_loadu_epi64(mask, out + i);
    const __m512i vi = _mm512_maskz_loadu_epi64(mask, in + i);
    _mm512_mask_storeu_epi64(out + i, mask, _mm512_sub_epi64(vo, vi));
    return;
  }
#endif
  for (; i < len; ++i) out[i] -= in[i];
}

inline void trlwe_addto_fast(TRLWE out, TRLWE in) {
  const int N = out->b->N;
  vec_addto_u64(out->a[0]->coeffs, in->a[0]->coeffs, N);
  vec_addto_u64(out->b->coeffs, in->b->coeffs, N);
}

inline void trlwe_subto_fast(TRLWE out, TRLWE in) {
  const int N = out->b->N;
  vec_subto_u64(out->a[0]->coeffs, in->a[0]->coeffs, N);
  vec_subto_u64(out->b->coeffs, in->b->coeffs, N);
}

inline void trlwe_add_fast(TRLWE out, TRLWE a, TRLWE b) {
  const int N = out->b->N;
  vec_add_u64(out->a[0]->coeffs, a->a[0]->coeffs, b->a[0]->coeffs, N);
  vec_add_u64(out->b->coeffs, a->b->coeffs, b->b->coeffs, N);
}

inline void trlwe_sub_fast(TRLWE out, TRLWE a, TRLWE b) {
  const int N = out->b->N;
  vec_sub_u64(out->a[0]->coeffs, a->a[0]->coeffs, b->a[0]->coeffs, N);
  vec_sub_u64(out->b->coeffs, a->b->coeffs, b->b->coeffs, N);
}

// Q=2^64 -> Q/2=2^63 nearest-ties-up raised back to canonical representative.
inline void poly_halve_avx512(uint64_t* __restrict__ coeffs, int N) {
  int i = 0;
#if defined(AVX512_OPT) && defined(__AVX512F__)
  const __m512i v_one = _mm512_set1_epi64(1);
  const __m512i v_mask = _mm512_set1_epi64(0x7fffffffffffffffLL);
  for (; i + 16 <= N; i += 16) {
    const __m512i x0 = _mm512_loadu_si512(coeffs + i);
    const __m512i x1 = _mm512_loadu_si512(coeffs + i + 8);
    const __m512i r0 = _mm512_and_si512(
        _mm512_add_epi64(_mm512_srli_epi64(x0, 1), _mm512_and_si512(x0, v_one)), v_mask);
    const __m512i r1 = _mm512_and_si512(
        _mm512_add_epi64(_mm512_srli_epi64(x1, 1), _mm512_and_si512(x1, v_one)), v_mask);
    _mm512_storeu_si512(coeffs + i, r0);
    _mm512_storeu_si512(coeffs + i + 8, r1);
  }
  for (; i + 8 <= N; i += 8) {
    const __m512i x0 = _mm512_loadu_si512(coeffs + i);
    const __m512i r0 = _mm512_and_si512(
        _mm512_add_epi64(_mm512_srli_epi64(x0, 1), _mm512_and_si512(x0, v_one)), v_mask);
    _mm512_storeu_si512(coeffs + i, r0);
  }
#endif
  for (; i < N; ++i) {
    coeffs[i] = ((coeffs[i] >> 1) + (coeffs[i] & 1)) & UINT64_C(0x7fffffffffffffff);
  }
}

// tau_{-1}: out[0] = in[0]; out[j] = -in[N - j] for j = 1..N-1.
inline void poly_permute_neg1_avx512(uint64_t* __restrict__ out,
                                     const uint64_t* __restrict__ in,
                                     int N) {
  out[0] = in[0];
  int j = 1;
#if defined(AVX512_OPT) && defined(__AVX512F__)
  const __m512i zero = _mm512_setzero_si512();
  const __m512i rev_idx = _mm512_set_epi64(0, 1, 2, 3, 4, 5, 6, 7);
  for (; j + 8 <= N; j += 8) {
    const __m512i v = _mm512_loadu_si512(in + (N - j - 7));
    const __m512i rev = _mm512_permutexvar_epi64(rev_idx, v);
    _mm512_storeu_si512(out + j, _mm512_sub_epi64(zero, rev));
  }
#endif
  for (; j < N; ++j) {
    out[j] = uint64_t(0) - in[N - j];
  }
}

using SparseSecret = std::vector<std::pair<int, int64_t>>;

inline SparseSecret extract_sparse_secret(TRLWE_Key key) {
  SparseSecret s;
  const int n = key->s[0]->N;
  for (int i = 0; i < n; ++i) {
    const uint64_t raw = key->s[0]->coeffs[i];
    if (raw != 0) s.emplace_back(i, static_cast<int64_t>(raw));
  }
  return s;
}

template <typename URBG>
inline uint64_t sample_sparse_secret(TRLWE_Key key, int h, bool ternary,
                                     bool bounded_gap, int gap_bits, URBG& rng) {
  const int n = key->s[0]->N;
  std::vector<int> pos;
  pos.reserve(n);
  uint64_t attempts = 0;
  do {
    ++attempts;
    pos.resize(n);
    for (int i = 0; i < n; ++i) pos[i] = i;
    std::shuffle(pos.begin(), pos.end(), rng);
    pos.resize(h);
    std::sort(pos.begin(), pos.end());
    if (!bounded_gap) break;
    int prev = 0, max_gap = 0;
    for (int p : pos) {
      max_gap = std::max(max_gap, p - prev);
      prev = p;
    }
    max_gap = std::max(max_gap, n - prev);
    int bits = 0;
    for (int x = max_gap; x > 0; x >>= 1) ++bits;
    if (bits <= gap_bits) break;
    if (attempts >= 100000) {
      throw std::runtime_error("bounded-gap rejection sampling exceeded 100000 attempts");
    }
  } while (true);

  std::fill_n(key->s[0]->coeffs, n, uint64_t(0));
  for (int p : pos) key->s[0]->coeffs[p] = 1;
  if (ternary) {
    auto sign_pos = pos;
    std::shuffle(sign_pos.begin(), sign_pos.end(), rng);
    for (size_t j = 0; j < sign_pos.size(); ++j) {
      key->s[0]->coeffs[sign_pos[j]] = (j & 1) ? UINT64_MAX : UINT64_C(1);
    }
  }
  polynomial_torus_to_DFT(key->s_dft[0], key->s[0]);
  return attempts;
}

template <typename URBG>
inline void encrypt_exact_rlwe(TRLWE out, const std::vector<uint64_t>& msgs,
                               const SparseSecret& secret, int precision,
                               double sigma, URBG& rng) {
  const int n = out->b->N;
  for (int i = 0; i < n; ++i) {
    out->a[0]->coeffs[i] = rng();
    out->b->coeffs[i] = int2torus(msgs[i], precision + 1);
  }
  for (auto [p, coeff] : secret) {
    const uint64_t c = static_cast<uint64_t>(coeff);
    for (int j = 0; j < n; ++j) {
      const int idx = j + p;
      if (idx < n) out->b->coeffs[idx] += out->a[0]->coeffs[j] * c;
      else out->b->coeffs[idx - n] -= out->a[0]->coeffs[j] * c;
    }
  }
  std::normal_distribution<long double> gauss(0.0L, std::ldexp(static_cast<long double>(sigma), 64));
  for (int i = 0; i < n; ++i) {
    out->b->coeffs[i] += static_cast<uint64_t>(std::llround(gauss(rng)));
  }
}

inline std::vector<uint64_t> exact_rlwe_phase(TRLWE ct, const SparseSecret& secret) {
  const int n = ct->b->N;
  std::vector<uint64_t> phase(ct->b->coeffs, ct->b->coeffs + n);
  for (auto [p, coeff] : secret) {
    const uint64_t c = static_cast<uint64_t>(coeff);
    for (int j = 0; j < n; ++j) {
      const int idx = j + p;
      if (idx < n) phase[idx] -= ct->a[0]->coeffs[j] * c;
      else phase[idx - n] += ct->a[0]->coeffs[j] * c;
    }
  }
  return phase;
}

inline void build_test_vector(TRLWE tv, const std::vector<uint64_t>& lut, int precision) {
  const int N = tv->b->N;
  const int alphabet = 1 << precision;
  trlwe_noiseless_trivial_sample(tv, nullptr);
  tv->b->coeffs[0] = int2torus(lut[0], precision + 1);
  for (int j = 1; j < N; ++j) {
    tv->b->coeffs[N - j] = uint64_t(0) - int2torus(lut[j / (N / alphabet)], precision + 1);
  }
}

inline long double gaussian_tail_log2_dfr(long double radius, long double rms) {
  if (rms <= 0.0L) return -std::numeric_limits<long double>::infinity();
  const long double z = radius / rms;
  if (z < 12.0L) {
    return std::log2(std::erfc(z / std::sqrt(2.0L)));
  }
  long double term = 1.0L, series = 1.0L, prev = 1.0L;
  for (int k = 1; k < 80; ++k) {
    term *= -static_cast<long double>(2 * k - 1) / (z * z);
    if (std::abs(term) >= prev) break;
    series += term;
    if (std::abs(term) < std::abs(series) * std::numeric_limits<long double>::epsilon()) break;
    prev = std::abs(term);
  }
  const long double pi = std::acos(-1.0L);
  return (std::log(2.0L) - 0.5L * z * z - std::log(z) - 0.5L * std::log(2.0L * pi) + std::log(series)) /
         std::log(2.0L);
}

struct EndpointStats {
  uint64_t samples = 0;
  uint64_t decode_failures = 0;
  uint64_t next_ms_failures = 0;
  long double sum = 0.0L;
  long double sum_sq = 0.0L;
  long double max_abs = 0.0L;

  void observe_rlwe_output(TRLWE output, const SparseSecret& secret,
                           const std::vector<uint64_t>& expected_msgs,
                           int N, int precision) {
    const int n = output->b->N;
    const uint64_t q = uint64_t(2) * N;
    const int log_q = exact_log2(static_cast<int>(q));
    const uint64_t spacing = q >> (precision + 1);
    const uint64_t margin = q >> (precision + 2);
    const uint64_t offset = UINT64_C(1) << (62 - precision);

    const auto final_phase = exact_rlwe_phase(output, secret);
    std::vector<uint64_t> a_ms(n), p_ms(n);
    for (int i = 0; i < n; ++i) {
      a_ms[i] = torus2int(output->a[0]->coeffs[i], log_q);
      p_ms[i] = torus2int(output->b->coeffs[i] + offset, log_q);
    }
    for (auto [pos, coeff] : secret) {
      const uint64_t c = static_cast<uint64_t>(coeff);
      for (int j = 0; j < n; ++j) {
        const int idx = j + pos;
        if (idx < n) p_ms[idx] -= a_ms[j] * c;
        else p_ms[idx - n] += a_ms[j] * c;
      }
    }
    for (int i = 0; i < n; ++i) {
      if (torus2int(final_phase[i], precision + 1) != expected_msgs[i]) {
        ++decode_failures;
      }
      const uint64_t exp_q = p_ms[i] & (q - 1);
      const uint64_t ideal_q = expected_msgs[i] * spacing + margin;
      const uint64_t diff_u = (exp_q - ideal_q) & (q - 1);
      const long double err = (diff_u >= q / 2)
                                  ? static_cast<long double>(diff_u) - static_cast<long double>(q)
                                  : static_cast<long double>(diff_u);
      ++samples;
      sum += err;
      sum_sq += err * err;
      max_abs = std::max(max_abs, std::abs(err));
      if ((exp_q / spacing) != expected_msgs[i]) ++next_ms_failures;
    }
  }

  long double mean() const { return samples ? sum / samples : 0.0L; }
  long double rms() const { return samples ? std::sqrt(sum_sq / samples) : 0.0L; }
  long double log2_dfr(int N, int precision) const {
    const long double radius = static_cast<long double>((uint64_t(2) * N) >> (precision + 2));
    return gaussian_tail_log2_dfr(radius, rms());
  }

  void merge(const EndpointStats& other) {
    samples += other.samples;
    decode_failures += other.decode_failures;
    next_ms_failures += other.next_ms_failures;
    sum += other.sum;
    sum_sq += other.sum_sq;
    max_abs = std::max(max_abs, other.max_abs);
  }
};

inline double mib_from_bytes(uint64_t bytes) {
  return static_cast<double>(bytes) / static_cast<double>(UINT64_C(1) << 20);
}

// All coefficients in one aligned slab, exposed as MOSFHET TRLWE descriptors.
class ContiguousTRLWEArray {
 public:
  ContiguousTRLWEArray() = default;
  ContiguousTRLWEArray(int count, int N) { init(count, N); }

  ContiguousTRLWEArray(const ContiguousTRLWEArray&) = delete;
  ContiguousTRLWEArray& operator=(const ContiguousTRLWEArray&) = delete;
  ContiguousTRLWEArray(ContiguousTRLWEArray&&) = delete;
  ContiguousTRLWEArray& operator=(ContiguousTRLWEArray&&) = delete;

  void init(int count, int N) {
    count_ = count;
    N_ = N;
    slab_.resize(size_t(count) * 2 * size_t(N));
    poly_a_.resize(count);
    poly_b_.resize(count);
    a_ptrs_.resize(count);
    samples_.resize(count);
    ptrs_.resize(count);
    for (int i = 0; i < count; ++i) {
      poly_a_[i].coeffs = slab_.data() + size_t(i) * 2 * size_t(N);
      poly_a_[i].N = N;
      poly_b_[i].coeffs = slab_.data() + (size_t(i) * 2 + 1) * size_t(N);
      poly_b_[i].N = N;
      a_ptrs_[i] = &poly_a_[i];
      samples_[i].a = &a_ptrs_[i];
      samples_[i].b = &poly_b_[i];
      samples_[i].k = 1;
      ptrs_[i] = &samples_[i];
    }
  }

  TRLWE operator[](int i) noexcept { return ptrs_[i]; }
  TRLWE operator[](int i) const noexcept { return ptrs_[i]; }
  TRLWE* data() noexcept { return ptrs_.data(); }
  int size() const noexcept { return count_; }
  int degree() const noexcept { return N_; }
  size_t bytes() const noexcept { return slab_.bytes(); }

 private:
  int count_ = 0;
  int N_ = 0;
  AlignedBuffer<Torus> slab_;
  std::vector<_TorusPolynomial> poly_a_;
  std::vector<_TorusPolynomial> poly_b_;
  std::vector<TorusPolynomial> a_ptrs_;
  std::vector<_TRLWE> samples_;
  std::vector<TRLWE> ptrs_;
};

class ContiguousTRLWEDFTArray {
 public:
  ContiguousTRLWEDFTArray() = default;
  ContiguousTRLWEDFTArray(int count, int N) { init(count, N); }

  ContiguousTRLWEDFTArray(const ContiguousTRLWEDFTArray&) = delete;
  ContiguousTRLWEDFTArray& operator=(const ContiguousTRLWEDFTArray&) = delete;
  ContiguousTRLWEDFTArray(ContiguousTRLWEDFTArray&&) = delete;
  ContiguousTRLWEDFTArray& operator=(ContiguousTRLWEDFTArray&&) = delete;

  void init(int count, int N) {
    count_ = count;
    N_ = N;
    slab_.resize(size_t(count) * 2 * size_t(N));
    poly_a_.resize(count);
    poly_b_.resize(count);
    a_ptrs_.resize(count);
    samples_.resize(count);
    ptrs_.resize(count);
    for (int i = 0; i < count; ++i) {
      poly_a_[i].coeffs = slab_.data() + size_t(i) * 2 * size_t(N);
      poly_a_[i].N = N;
      poly_b_[i].coeffs = slab_.data() + (size_t(i) * 2 + 1) * size_t(N);
      poly_b_[i].N = N;
      a_ptrs_[i] = &poly_a_[i];
      samples_[i].a = &a_ptrs_[i];
      samples_[i].b = &poly_b_[i];
      samples_[i].k = 1;
      ptrs_[i] = &samples_[i];
    }
  }

  TRLWE_DFT operator[](int i) noexcept { return ptrs_[i]; }
  TRLWE_DFT operator[](int i) const noexcept { return ptrs_[i]; }
  TRLWE_DFT* data() noexcept { return ptrs_.data(); }
  int size() const noexcept { return count_; }
  int degree() const noexcept { return N_; }
  size_t bytes() const noexcept { return slab_.bytes(); }

 private:
  int count_ = 0;
  int N_ = 0;
  AlignedBuffer<double> slab_;
  std::vector<_DFT_Polynomial> poly_a_;
  std::vector<_DFT_Polynomial> poly_b_;
  std::vector<DFT_Polynomial> a_ptrs_;
  std::vector<_TRLWE_DFT> samples_;
  std::vector<TRLWE_DFT> ptrs_;
};

}  // namespace cospar
