#pragma once

#include "cospar_common.hpp"

namespace cospar {

class BatchedOuterFFT {
 public:
  BatchedOuterFFT() = default;
  explicit BatchedOuterFFT(size_t length) { init(length); }

  void init(size_t length) {
    if (length < 2 || (length & (length - 1)) != 0) {
      throw std::invalid_argument("BatchedOuterFFT length must be a power of two >= 2");
    }
    m_ = length;
    bits_ = 0;
    for (size_t z = m_; z > 1; z >>= 1) ++bits_;
    roots_.resize(m_ / 2);
    const double pi = std::acos(-1.0);
    for (size_t i = 0; i < m_ / 2; ++i) {
      roots_[i] = std::polar(1.0, -2.0 * pi * static_cast<double>(i) / static_cast<double>(m_));
    }
  }

  size_t length() const noexcept { return m_; }

  void transform_forward(double* __restrict__ re, double* __restrict__ im, size_t width) const {
    const bool odd = (bits_ & 1u) != 0;
    const size_t top = odd ? (m_ / 2) : m_;
    if (odd) radix2_stage<false>(re, im, width, m_);
    for (size_t len = top; len >= 4; len /= 4) {
      radix4_stage<false>(re, im, width, len);
    }
  }

  void transform_forward_first_half(double* __restrict__ re, double* __restrict__ im,
                                    size_t width) const {
    if (m_ == 2) {
      const size_t half_elems = width;
      std::memcpy(re + half_elems, re, half_elems * sizeof(double));
      std::memcpy(im + half_elems, im, half_elems * sizeof(double));
      return;
    }
    const bool odd = (bits_ & 1u) != 0;
    if (odd) {
      radix2_stage_first_half_forward(re, im, width);
      for (size_t len = m_ / 2; len >= 4; len /= 4) {
        radix4_stage<false>(re, im, width, len);
      }
    } else {
      radix4_stage_first_half_forward(re, im, width);
      for (size_t len = m_ / 4; len >= 4; len /= 4) {
        radix4_stage<false>(re, im, width, len);
      }
    }
  }

  void transform_inverse_unscaled(double* __restrict__ re, double* __restrict__ im,
                                  size_t width) const {
    const bool odd = (bits_ & 1u) != 0;
    const size_t top = odd ? (m_ / 2) : m_;
    for (size_t len = 4; len <= top; len *= 4) {
      radix4_stage<true>(re, im, width, len);
    }
    if (odd) radix2_stage<true>(re, im, width, m_);
  }

  void transform_inverse(double* __restrict__ re, double* __restrict__ im, size_t width) const {
    transform_inverse_unscaled(re, im, width);
    scale_buffer(re, im, m_ * width, 1.0 / static_cast<double>(m_));
  }

  void transform_inverse_first_half_unscaled(double* __restrict__ re, double* __restrict__ im,
                                             size_t width) const {
    if (m_ == 2) {
      for (size_t lane = 0; lane < width; ++lane) {
        re[lane] += re[width + lane];
        im[lane] += im[width + lane];
      }
      return;
    }
    const bool odd = (bits_ & 1u) != 0;
    if (odd) {
      for (size_t len = 4; len <= m_ / 2; len *= 4) {
        radix4_stage<true>(re, im, width, len);
      }
      radix2_stage_first_half_inverse(re, im, width);
    } else {
      for (size_t len = 4; len <= m_ / 4; len *= 4) {
        radix4_stage<true>(re, im, width, len);
      }
      radix4_stage_first_half_inverse(re, im, width);
    }
  }

  static void scale_buffer(double* __restrict__ re, double* __restrict__ im,
                           size_t total, double factor) {
    size_t i = 0;
#if defined(AVX512_OPT) && defined(__AVX512F__)
    const __m512d vf = _mm512_set1_pd(factor);
    for (; i + 8 <= total; i += 8) {
      _mm512_store_pd(re + i, _mm512_mul_pd(_mm512_load_pd(re + i), vf));
      _mm512_store_pd(im + i, _mm512_mul_pd(_mm512_load_pd(im + i), vf));
    }
#endif
    for (; i < total; ++i) {
      re[i] *= factor;
      im[i] *= factor;
    }
  }

 private:
  struct Twiddle {
    double re, im;
    int kind;  // 0 general, 1: +1, 2: -i, 3: +i, 4: -1
  };

  inline Twiddle get_twiddle(size_t exp, bool inverse) const noexcept {
    if (exp == 0) return {1.0, 0.0, 1};
    if (4 * exp == m_) return {0.0, inverse ? 1.0 : -1.0, inverse ? 3 : 2};
    if (2 * exp == m_) return {-1.0, 0.0, 4};
    if (4 * exp == 3 * m_) return {0.0, inverse ? -1.0 : 1.0, inverse ? 2 : 3};
    const Complex z = (exp < m_ / 2) ? roots_[exp] : -roots_[exp - m_ / 2];
    return {z.real(), inverse ? -z.imag() : z.imag(), 0};
  }

  static inline void twiddle_mul(double ar, double ai, const Twiddle& w,
                                 double& re, double& im) noexcept {
    if (w.kind == 1) {
      re = ar;
      im = ai;
    } else if (w.kind == 2) {
      re = ai;
      im = -ar;
    } else if (w.kind == 3) {
      re = -ai;
      im = ar;
    } else if (w.kind == 4) {
      re = -ar;
      im = -ai;
    } else {
      re = std::fma(ar, w.re, -ai * w.im);
      im = std::fma(ar, w.im, ai * w.re);
    }
  }

#if defined(AVX512_OPT) && defined(__AVX512F__)
  static inline void twiddle_mul(__m512d ar, __m512d ai, const Twiddle& w,
                                 __m512d& re, __m512d& im) noexcept {
    const __m512d zero = _mm512_setzero_pd();
    if (w.kind == 1) {
      re = ar;
      im = ai;
    } else if (w.kind == 2) {
      re = ai;
      im = _mm512_sub_pd(zero, ar);
    } else if (w.kind == 3) {
      re = _mm512_sub_pd(zero, ai);
      im = ar;
    } else if (w.kind == 4) {
      re = _mm512_sub_pd(zero, ar);
      im = _mm512_sub_pd(zero, ai);
    } else {
      const __m512d wr = _mm512_set1_pd(w.re);
      const __m512d wi = _mm512_set1_pd(w.im);
      re = _mm512_fmsub_pd(ar, wr, _mm512_mul_pd(ai, wi));
      im = _mm512_fmadd_pd(ar, wi, _mm512_mul_pd(ai, wr));
    }
  }
#endif

  template <bool Inverse>
  void radix2_stage(double* __restrict__ re, double* __restrict__ im,
                    size_t width, size_t len) const {
    const size_t half = len / 2;
    const size_t stride = m_ / len;
    for (size_t start = 0; start < m_; start += len) {
      for (size_t j = 0; j < half; ++j) {
        const Twiddle w = get_twiddle(j * stride, Inverse);
        const size_t a = (start + j) * width;
        const size_t b = (start + j + half) * width;
        size_t lane = 0;
#if defined(AVX512_OPT) && defined(__AVX512F__)
        if ((width & 7) == 0) {
          for (; lane < width; lane += 8) {
            const __m512d ar = _mm512_load_pd(re + a + lane);
            const __m512d ai = _mm512_load_pd(im + a + lane);
            const __m512d br = _mm512_load_pd(re + b + lane);
            const __m512d bi = _mm512_load_pd(im + b + lane);
            __m512d r0, i0, r1, i1;
            if constexpr (Inverse) {
              __m512d tr, ti;
              twiddle_mul(br, bi, w, tr, ti);
              r0 = _mm512_add_pd(ar, tr);
              i0 = _mm512_add_pd(ai, ti);
              r1 = _mm512_sub_pd(ar, tr);
              i1 = _mm512_sub_pd(ai, ti);
            } else {
              r0 = _mm512_add_pd(ar, br);
              i0 = _mm512_add_pd(ai, bi);
              twiddle_mul(_mm512_sub_pd(ar, br), _mm512_sub_pd(ai, bi), w, r1, i1);
            }
            _mm512_store_pd(re + a + lane, r0);
            _mm512_store_pd(im + a + lane, i0);
            _mm512_store_pd(re + b + lane, r1);
            _mm512_store_pd(im + b + lane, i1);
          }
        }
#endif
        for (; lane < width; ++lane) {
          const double ar = re[a + lane], ai = im[a + lane];
          const double br = re[b + lane], bi = im[b + lane];
          double r0, i0, r1, i1;
          if constexpr (Inverse) {
            double tr, ti;
            twiddle_mul(br, bi, w, tr, ti);
            r0 = ar + tr;
            i0 = ai + ti;
            r1 = ar - tr;
            i1 = ai - ti;
          } else {
            r0 = ar + br;
            i0 = ai + bi;
            twiddle_mul(ar - br, ai - bi, w, r1, i1);
          }
          re[a + lane] = r0;
          im[a + lane] = i0;
          re[b + lane] = r1;
          im[b + lane] = i1;
        }
      }
    }
  }

  void radix2_stage_first_half_forward(double* __restrict__ re, double* __restrict__ im,
                                       size_t width) const {
    const size_t half = m_ / 2;
    for (size_t j = 0; j < half; ++j) {
      const Twiddle w = get_twiddle(j, false);
      const size_t a = j * width;
      const size_t b = (j + half) * width;
      size_t lane = 0;
#if defined(AVX512_OPT) && defined(__AVX512F__)
      if ((width & 7) == 0) {
        for (; lane < width; lane += 8) {
          const __m512d ar = _mm512_load_pd(re + a + lane);
          const __m512d ai = _mm512_load_pd(im + a + lane);
          __m512d r1, i1;
          twiddle_mul(ar, ai, w, r1, i1);
          _mm512_store_pd(re + b + lane, r1);
          _mm512_store_pd(im + b + lane, i1);
        }
      }
#endif
      for (; lane < width; ++lane) {
        double r1, i1;
        twiddle_mul(re[a + lane], im[a + lane], w, r1, i1);
        re[b + lane] = r1;
        im[b + lane] = i1;
      }
    }
  }

  void radix2_stage_first_half_inverse(double* __restrict__ re, double* __restrict__ im,
                                       size_t width) const {
    const size_t half = m_ / 2;
    for (size_t j = 0; j < half; ++j) {
      const Twiddle w = get_twiddle(j, true);
      const size_t a = j * width;
      const size_t b = (j + half) * width;
      size_t lane = 0;
#if defined(AVX512_OPT) && defined(__AVX512F__)
      if ((width & 7) == 0) {
        for (; lane < width; lane += 8) {
          const __m512d ar = _mm512_load_pd(re + a + lane);
          const __m512d ai = _mm512_load_pd(im + a + lane);
          const __m512d br = _mm512_load_pd(re + b + lane);
          const __m512d bi = _mm512_load_pd(im + b + lane);
          __m512d tr, ti;
          twiddle_mul(br, bi, w, tr, ti);
          _mm512_store_pd(re + a + lane, _mm512_add_pd(ar, tr));
          _mm512_store_pd(im + a + lane, _mm512_add_pd(ai, ti));
        }
      }
#endif
      for (; lane < width; ++lane) {
        double tr, ti;
        twiddle_mul(re[b + lane], im[b + lane], w, tr, ti);
        re[a + lane] += tr;
        im[a + lane] += ti;
      }
    }
  }

  template <bool Inverse>
  void radix4_stage(double* __restrict__ re, double* __restrict__ im,
                    size_t width, size_t len) const {
    const size_t quarter = len / 4;
    const size_t stride = m_ / len;
    for (size_t start = 0; start < m_; start += len) {
      for (size_t j = 0; j < quarter; ++j) {
        const Twiddle w1 = get_twiddle(j * stride, Inverse);
        const Twiddle w2 = get_twiddle(2 * j * stride, Inverse);
        const Twiddle w3 = get_twiddle(3 * j * stride, Inverse);
        const size_t a = (start + j) * width;
        const size_t b = a + quarter * width;
        const size_t c = b + quarter * width;
        const size_t d = c + quarter * width;
        size_t lane = 0;
#if defined(AVX512_OPT) && defined(__AVX512F__)
        if ((width & 7) == 0) {
          for (; lane < width; lane += 8) {
            __m512d ar = _mm512_load_pd(re + a + lane), ai = _mm512_load_pd(im + a + lane);
            __m512d br = _mm512_load_pd(re + b + lane), bi = _mm512_load_pd(im + b + lane);
            __m512d cr = _mm512_load_pd(re + c + lane), ci = _mm512_load_pd(im + c + lane);
            __m512d dr = _mm512_load_pd(re + d + lane), di = _mm512_load_pd(im + d + lane);
            if constexpr (Inverse) {
              __m512d tr, ti;
              twiddle_mul(br, bi, w1, tr, ti); br = tr; bi = ti;
              twiddle_mul(cr, ci, w2, tr, ti); cr = tr; ci = ti;
              twiddle_mul(dr, di, w3, tr, ti); dr = tr; di = ti;
            }
            const __m512d s0r = _mm512_add_pd(ar, cr), s0i = _mm512_add_pd(ai, ci);
            const __m512d s1r = _mm512_sub_pd(ar, cr), s1i = _mm512_sub_pd(ai, ci);
            const __m512d s2r = _mm512_add_pd(br, dr), s2i = _mm512_add_pd(bi, di);
            const __m512d s3r = _mm512_sub_pd(br, dr), s3i = _mm512_sub_pd(bi, di);
            ar = _mm512_add_pd(s0r, s2r); ai = _mm512_add_pd(s0i, s2i);
            cr = _mm512_sub_pd(s0r, s2r); ci = _mm512_sub_pd(s0i, s2i);
            if constexpr (Inverse) {
              br = _mm512_sub_pd(s1r, s3i); bi = _mm512_add_pd(s1i, s3r);
              dr = _mm512_add_pd(s1r, s3i); di = _mm512_sub_pd(s1i, s3r);
            } else {
              br = _mm512_add_pd(s1r, s3i); bi = _mm512_sub_pd(s1i, s3r);
              dr = _mm512_sub_pd(s1r, s3i); di = _mm512_add_pd(s1i, s3r);
              __m512d tr, ti;
              twiddle_mul(br, bi, w1, tr, ti); br = tr; bi = ti;
              twiddle_mul(cr, ci, w2, tr, ti); cr = tr; ci = ti;
              twiddle_mul(dr, di, w3, tr, ti); dr = tr; di = ti;
            }
            _mm512_store_pd(re + a + lane, ar); _mm512_store_pd(im + a + lane, ai);
            _mm512_store_pd(re + b + lane, br); _mm512_store_pd(im + b + lane, bi);
            _mm512_store_pd(re + c + lane, cr); _mm512_store_pd(im + c + lane, ci);
            _mm512_store_pd(re + d + lane, dr); _mm512_store_pd(im + d + lane, di);
          }
        }
#endif
        for (; lane < width; ++lane) {
          double ar = re[a + lane], ai = im[a + lane];
          double br = re[b + lane], bi = im[b + lane];
          double cr = re[c + lane], ci = im[c + lane];
          double dr = re[d + lane], di = im[d + lane];
          if constexpr (Inverse) {
            double tr, ti;
            twiddle_mul(br, bi, w1, tr, ti); br = tr; bi = ti;
            twiddle_mul(cr, ci, w2, tr, ti); cr = tr; ci = ti;
            twiddle_mul(dr, di, w3, tr, ti); dr = tr; di = ti;
          }
          const double s0r = ar + cr, s0i = ai + ci, s1r = ar - cr, s1i = ai - ci;
          const double s2r = br + dr, s2i = bi + di, s3r = br - dr, s3i = bi - di;
          ar = s0r + s2r; ai = s0i + s2i;
          cr = s0r - s2r; ci = s0i - s2i;
          if constexpr (Inverse) {
            br = s1r - s3i; bi = s1i + s3r;
            dr = s1r + s3i; di = s1i - s3r;
          } else {
            br = s1r + s3i; bi = s1i - s3r;
            dr = s1r - s3i; di = s1i + s3r;
            double tr, ti;
            twiddle_mul(br, bi, w1, tr, ti); br = tr; bi = ti;
            twiddle_mul(cr, ci, w2, tr, ti); cr = tr; ci = ti;
            twiddle_mul(dr, di, w3, tr, ti); dr = tr; di = ti;
          }
          re[a + lane] = ar; im[a + lane] = ai;
          re[b + lane] = br; im[b + lane] = bi;
          re[c + lane] = cr; im[c + lane] = ci;
          re[d + lane] = dr; im[d + lane] = di;
        }
      }
    }
  }

  void radix4_stage_first_half_forward(double* __restrict__ re, double* __restrict__ im,
                                       size_t width) const {
    const size_t quarter = m_ / 4;
    for (size_t j = 0; j < quarter; ++j) {
      const Twiddle w1 = get_twiddle(j, false);
      const Twiddle w2 = get_twiddle(2 * j, false);
      const Twiddle w3 = get_twiddle(3 * j, false);
      const size_t a = j * width;
      const size_t b = a + quarter * width;
      const size_t c = b + quarter * width;
      const size_t d = c + quarter * width;
      size_t lane = 0;
#if defined(AVX512_OPT) && defined(__AVX512F__)
      if ((width & 7) == 0) {
        for (; lane < width; lane += 8) {
          const __m512d ar = _mm512_load_pd(re + a + lane), ai = _mm512_load_pd(im + a + lane);
          const __m512d br = _mm512_load_pd(re + b + lane), bi = _mm512_load_pd(im + b + lane);
          const __m512d out_ar = _mm512_add_pd(ar, br), out_ai = _mm512_add_pd(ai, bi);
          __m512d out_br, out_bi, out_cr, out_ci, out_dr, out_di;
          twiddle_mul(_mm512_add_pd(ar, bi), _mm512_sub_pd(ai, br), w1, out_br, out_bi);
          twiddle_mul(_mm512_sub_pd(ar, br), _mm512_sub_pd(ai, bi), w2, out_cr, out_ci);
          twiddle_mul(_mm512_sub_pd(ar, bi), _mm512_add_pd(ai, br), w3, out_dr, out_di);
          _mm512_store_pd(re + a + lane, out_ar); _mm512_store_pd(im + a + lane, out_ai);
          _mm512_store_pd(re + b + lane, out_br); _mm512_store_pd(im + b + lane, out_bi);
          _mm512_store_pd(re + c + lane, out_cr); _mm512_store_pd(im + c + lane, out_ci);
          _mm512_store_pd(re + d + lane, out_dr); _mm512_store_pd(im + d + lane, out_di);
        }
      }
#endif
      for (; lane < width; ++lane) {
        const double ar = re[a + lane], ai = im[a + lane];
        const double br = re[b + lane], bi = im[b + lane];
        double out_br, out_bi, out_cr, out_ci, out_dr, out_di;
        twiddle_mul(ar + bi, ai - br, w1, out_br, out_bi);
        twiddle_mul(ar - br, ai - bi, w2, out_cr, out_ci);
        twiddle_mul(ar - bi, ai + br, w3, out_dr, out_di);
        re[a + lane] = ar + br; im[a + lane] = ai + bi;
        re[b + lane] = out_br;  im[b + lane] = out_bi;
        re[c + lane] = out_cr;  im[c + lane] = out_ci;
        re[d + lane] = out_dr;  im[d + lane] = out_di;
      }
    }
  }

  void radix4_stage_first_half_inverse(double* __restrict__ re, double* __restrict__ im,
                                       size_t width) const {
    const size_t quarter = m_ / 4;
    for (size_t j = 0; j < quarter; ++j) {
      const Twiddle w1 = get_twiddle(j, true);
      const Twiddle w2 = get_twiddle(2 * j, true);
      const Twiddle w3 = get_twiddle(3 * j, true);
      const size_t a = j * width;
      const size_t b = a + quarter * width;
      const size_t c = b + quarter * width;
      const size_t d = c + quarter * width;
      size_t lane = 0;
#if defined(AVX512_OPT) && defined(__AVX512F__)
      if ((width & 7) == 0) {
        for (; lane < width; lane += 8) {
          const __m512d ar = _mm512_load_pd(re + a + lane), ai = _mm512_load_pd(im + a + lane);
          __m512d br = _mm512_load_pd(re + b + lane), bi = _mm512_load_pd(im + b + lane);
          __m512d cr = _mm512_load_pd(re + c + lane), ci = _mm512_load_pd(im + c + lane);
          __m512d dr = _mm512_load_pd(re + d + lane), di = _mm512_load_pd(im + d + lane);
          __m512d tr, ti;
          twiddle_mul(br, bi, w1, tr, ti); br = tr; bi = ti;
          twiddle_mul(cr, ci, w2, tr, ti); cr = tr; ci = ti;
          twiddle_mul(dr, di, w3, tr, ti); dr = tr; di = ti;
          const __m512d s0r = _mm512_add_pd(ar, cr), s0i = _mm512_add_pd(ai, ci);
          const __m512d s1r = _mm512_sub_pd(ar, cr), s1i = _mm512_sub_pd(ai, ci);
          const __m512d s2r = _mm512_add_pd(br, dr), s2i = _mm512_add_pd(bi, di);
          const __m512d s3r = _mm512_sub_pd(br, dr), s3i = _mm512_sub_pd(bi, di);
          _mm512_store_pd(re + a + lane, _mm512_add_pd(s0r, s2r));
          _mm512_store_pd(im + a + lane, _mm512_add_pd(s0i, s2i));
          _mm512_store_pd(re + b + lane, _mm512_sub_pd(s1r, s3i));
          _mm512_store_pd(im + b + lane, _mm512_add_pd(s1i, s3r));
        }
      }
#endif
      for (; lane < width; ++lane) {
        const double ar = re[a + lane], ai = im[a + lane];
        double br = re[b + lane], bi = im[b + lane];
        double cr = re[c + lane], ci = im[c + lane];
        double dr = re[d + lane], di = im[d + lane];
        double tr, ti;
        twiddle_mul(br, bi, w1, tr, ti); br = tr; bi = ti;
        twiddle_mul(cr, ci, w2, tr, ti); cr = tr; ci = ti;
        twiddle_mul(dr, di, w3, tr, ti); dr = tr; di = ti;
        const double s0r = ar + cr, s0i = ai + ci, s1r = ar - cr, s1i = ai - ci;
        const double s2r = br + dr, s2i = bi + di, s3r = br - dr, s3i = bi - di;
        re[a + lane] = s0r + s2r; im[a + lane] = s0i + s2i;
        re[b + lane] = s1r - s3i; im[b + lane] = s1i + s3r;
      }
    }
  }

  size_t m_ = 0;
  unsigned bits_ = 0;
  std::vector<Complex> roots_;
};

}  // namespace cospar
