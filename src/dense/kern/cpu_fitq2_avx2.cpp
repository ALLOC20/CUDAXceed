#include "kern/cpu_fitq2_avx2.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

#include "core/error.h"
#include "fitq/fitq2_codec.h"
#include "platform/platform.h"

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
#include <immintrin.h>
#define VX_FQ2_X86 1
#if defined(__GNUC__) || defined(__clang__)
#define VX_FQ2_AVX2_TARGET __attribute__((target("avx2,fma,f16c")))
#else
#define VX_FQ2_AVX2_TARGET
#endif
#else
#define VX_FQ2_X86 0
#define VX_FQ2_AVX2_TARGET
#endif

namespace vx::dense_fitq2_cpu {
namespace {

using vx::fitq2::Fitq2Code;
using vx::fitq2::Fitq2CodeSpec;

inline int resolve_b_a8(int K, int manifest_block_size) noexcept {
  if (K <= 0) return 128;
  const int64_t b = vx::fitq2::effective_a8_block_size(static_cast<int64_t>(K), manifest_block_size);
  return static_cast<int>(b > 0 ? b : K);
}

inline float f16_bits_to_f32_host(uint16_t bits) noexcept {
  const uint32_t sign = static_cast<uint32_t>(bits & 0x8000u) << 16;
  const uint32_t exp = (bits >> 10) & 0x1Fu;
  const uint32_t mant = bits & 0x03FFu;
  uint32_t out = 0u;
  if (exp == 0u) {
    if (mant == 0u) {
      out = sign;
    } else {
      uint32_t m = mant;
      int e = -14;
      while ((m & 0x0400u) == 0u) {
        m <<= 1;
        --e;
      }
      m &= 0x03FFu;
      out = sign | (static_cast<uint32_t>(e + 127) << 23) | (m << 13);
    }
  } else if (exp == 31u) {
    out = sign | 0x7F800000u | (mant << 13);
  } else {
    out = sign | ((exp - 15u + 127u) << 23) | (mant << 13);
  }
  float f = 0.0f;
  std::memcpy(&f, &out, sizeof(f));
  return f;
}

inline void fwht_inplace_f32_scalar(float* data, int n, int b) {
  if (b <= 1) return;
  const float inv_s = 1.0f / std::sqrt(static_cast<float>(b));
  for (int blk = 0; blk < n; blk += b) {
    float* p = data + blk;
    for (int h = 1; h < b; h <<= 1) {
      const int step = h << 1;
      for (int i = 0; i < b; i += step) {
        for (int j = 0; j < h; ++j) {
          const float a = p[i + j];
          const float c = p[i + j + h];
          p[i + j] = a + c;
          p[i + j + h] = a - c;
        }
      }
    }
    for (int i = 0; i < b; ++i) p[i] *= inv_s;
  }
}

#if VX_FQ2_X86
VX_FQ2_AVX2_TARGET void fwht_inplace_f32_avx2(float* data, int n, int b) {
  if (b <= 1) return;
  if (b < 16) {
    fwht_inplace_f32_scalar(data, n, b);
    return;
  }
  const float inv_s = 1.0f / std::sqrt(static_cast<float>(b));
  const __m256 vinv = _mm256_set1_ps(inv_s);
  for (int blk = 0; blk < n; blk += b) {
    float* p = data + blk;
    // h = 1, 2, 4 scalar/in-reg
    for (int i = 0; i < b; i += 2) {
      const float a = p[i], c = p[i + 1];
      p[i] = a + c; p[i + 1] = a - c;
    }
    for (int i = 0; i < b; i += 4) {
      const float a0 = p[i + 0], c0 = p[i + 2]; p[i + 0] = a0 + c0; p[i + 2] = a0 - c0;
      const float a1 = p[i + 1], c1 = p[i + 3]; p[i + 1] = a1 + c1; p[i + 3] = a1 - c1;
    }
    for (int i = 0; i < b; i += 8) {
      for (int j = 0; j < 4; ++j) {
        const float a = p[i + j], c = p[i + j + 4];
        p[i + j] = a + c; p[i + j + 4] = a - c;
      }
    }
    // h >= 8 vectorized AVX2
    for (int h = 8; h < b; h <<= 1) {
      const int step = h << 1;
      for (int i = 0; i < b; i += step) {
        for (int j = 0; j < h; j += 8) {
          const __m256 a = _mm256_loadu_ps(p + i + j);
          const __m256 c = _mm256_loadu_ps(p + i + j + h);
          _mm256_storeu_ps(p + i + j, _mm256_add_ps(a, c));
          _mm256_storeu_ps(p + i + j + h, _mm256_sub_ps(a, c));
        }
      }
    }
    for (int i = 0; i < b; i += 8) {
      _mm256_storeu_ps(p + i, _mm256_mul_ps(_mm256_loadu_ps(p + i), vinv));
    }
  }
}

VX_FQ2_AVX2_TARGET inline int32_t hsum_epi32_avx2(__m256i v) {
  const __m128i lo = _mm256_castsi256_si128(v);
  const __m128i hi = _mm256_extracti128_si256(v, 1);
  __m128i s = _mm_add_epi32(lo, hi);
  s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(2, 3, 0, 1)));
  s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(1, 0, 3, 2)));
  return _mm_cvtsi128_si32(s);
}

// Overflow-free exact signed s8 x s8 dot product of 16 elements via `_mm256_cvtepi8_epi16` + `_mm256_madd_epi16`.
// Safe for ALL 15 FITQ 2.0 codes (including fq5/fq5p5/fq6) and plain8 with ZERO int16 saturation!
template <bool XOR128>
VX_FQ2_AVX2_TARGET inline int32_t dot16_q_x_avx2(const uint8_t* q16, const int8_t* x16) {
  __m128i qv = _mm_loadu_si128(reinterpret_cast<const __m128i*>(q16));
  if constexpr (XOR128) {
    qv = _mm_xor_si128(qv, _mm_set1_epi8(static_cast<char>(0x80)));
  }
  const __m128i xv = _mm_loadu_si128(reinterpret_cast<const __m128i*>(x16));
  const __m256i q16_i16 = _mm256_cvtepi8_epi16(qv);
  const __m256i x16_i16 = _mm256_cvtepi8_epi16(xv);
  const __m256i prod32 = _mm256_madd_epi16(q16_i16, x16_i16);
  return hsum_epi32_avx2(prod32);
}

// Quantize one Block-`b_a8` of rotated floats into `int8` with ties-to-even rounding + `1e-8f` floor.
VX_FQ2_AVX2_TARGET void quantize_a8_row_avx2(const float* x, int K, int b_a8,
                                             int8_t* a_out, float* sc_out,
                                             int32_t* sum_out, float* wsum_out) {
  const int n_blks = K / b_a8;
  const __m256 sign_mask = _mm256_set1_ps(-0.0f);
  const __m256 vmin = _mm256_set1_ps(-127.0f);
  const __m256 vmax = _mm256_set1_ps(127.0f);
  double wsum = 0.0;

  for (int blk = 0; blk < n_blks; ++blk) {
    const float* xb = x + blk * b_a8;
    int8_t* ab = a_out + blk * b_a8;
    __m256 vmx = _mm256_setzero_ps();
    int i = 0;
    for (; i + 8 <= b_a8; i += 8) {
      const __m256 v = _mm256_andnot_ps(sign_mask, _mm256_loadu_ps(xb + i));
      vmx = _mm256_max_ps(vmx, v);
    }
    alignas(32) float tmp[8];
    _mm256_store_ps(tmp, vmx);
    float amax = std::max({tmp[0], tmp[1], tmp[2], tmp[3], tmp[4], tmp[5], tmp[6], tmp[7]});
    for (; i < b_a8; ++i) amax = std::max(amax, std::fabs(xb[i]));
    if (amax < 1e-8f) amax = 1e-8f;
    const float s_inv = 127.0f / amax;
    const float sc = amax / 127.0f;
    sc_out[blk] = sc;

    const __m256 vinv = _mm256_set1_ps(s_inv);
    __m256i vsum = _mm256_setzero_si256();
    i = 0;
    for (; i + 8 <= b_a8; i += 8) {
      __m256 scaled = _mm256_mul_ps(_mm256_loadu_ps(xb + i), vinv);
      __m256 rnd = _mm256_round_ps(scaled, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
      rnd = _mm256_min_ps(vmax, _mm256_max_ps(vmin, rnd));
      const __m256i qi = _mm256_cvtps_epi32(rnd);
      vsum = _mm256_add_epi32(vsum, qi);
      alignas(32) int32_t qbuf[8];
      _mm256_store_si256(reinterpret_cast<__m256i*>(qbuf), qi);
      for (int k = 0; k < 8; ++k) ab[i + k] = static_cast<int8_t>(qbuf[k]);
    }
    int32_t bsum = hsum_epi32_avx2(vsum);
    for (; i < b_a8; ++i) {
      float r = std::nearbyintf(xb[i] * s_inv);
      if (r < -127.0f) r = -127.0f;
      if (r > 127.0f) r = 127.0f;
      const int8_t q = static_cast<int8_t>(static_cast<int>(r));
      ab[i] = q;
      bsum += static_cast<int32_t>(q);
    }
    if (sum_out) sum_out[blk] = bsum;
    wsum += static_cast<double>(sc) * static_cast<double>(bsum);
  }
  if (wsum_out) *wsum_out = static_cast<float>(wsum);
}

template <bool XOR128>
VX_FQ2_AVX2_TARGET void packed_linear_slice_avx2(
    const Fitq2CodeSpec& sp, const uint32_t* streams, const float* s_row,
    float unit, float eff_centre, int b_a8,
    const int8_t* x_i8, const float* x_scale, const int32_t* x_sum, const float* x_wsum,
    int M, int N, int K, int nt0, int nt1, bool add_to_y, float* y_out) {
  const int NT = N / 16;
  const int n_blks = K / b_a8;
  const int kt_per_blk = b_a8 / 16;

  // Precompute per-token weighted sum if x_wsum not provided
  std::vector<double> ws_buf;
  if (!x_wsum && x_sum) {
    ws_buf.resize(static_cast<size_t>(M));
    for (int m = 0; m < M; ++m) {
      ws_buf[static_cast<size_t>(m)] = vx::fitq2::compute_weighted_sum_a_f64(
          x_scale + static_cast<size_t>(m) * n_blks,
          x_sum + static_cast<size_t>(m) * n_blks, n_blks);
    }
  }

  alignas(16) uint8_t tile_q[256];
  std::vector<double> facc(static_cast<size_t>(M) * 16u);
  std::vector<int32_t> acc_blk(static_cast<size_t>(M) * 16u);

  for (int nt = nt0; nt < nt1; ++nt) {
    std::fill(facc.begin(), facc.end(), 0.0);
    for (int blk = 0; blk < n_blks; ++blk) {
      std::fill(acc_blk.begin(), acc_blk.end(), 0);
      const int kt0 = blk * kt_per_blk;
      for (int dt = 0; dt < kt_per_blk; ++dt) {
        const int kt = kt0 + dt;
        const uint32_t* w_ptr = streams + (static_cast<size_t>(kt) * NT + nt) * sp.W;
        vx::fitq2::decode_ring(w_ptr, 256, sp, tile_q);
        const int k_off = kt * 16;
        for (int m = 0; m < M; ++m) {
          const int8_t* xm = x_i8 + static_cast<size_t>(m) * K + k_off;
          int32_t* am = acc_blk.data() + static_cast<size_t>(m) * 16u;
          for (int lr = 0; lr < 16; ++lr) {
            am[lr] += dot16_q_x_avx2<XOR128>(tile_q + lr * 16, xm);
          }
        }
      }
      for (int m = 0; m < M; ++m) {
        const double sc = static_cast<double>(x_scale[static_cast<size_t>(m) * n_blks + blk]);
        const int32_t* am = acc_blk.data() + static_cast<size_t>(m) * 16u;
        double* fm = facc.data() + static_cast<size_t>(m) * 16u;
        for (int lr = 0; lr < 16; ++lr) {
          fm[lr] += sc * static_cast<double>(am[lr]);
        }
      }
    }
    const int r0 = nt * 16;
    for (int m = 0; m < M; ++m) {
      const double ws = x_wsum ? static_cast<double>(x_wsum[m])
                               : (!ws_buf.empty() ? ws_buf[static_cast<size_t>(m)] : 0.0);
      const double* fm = facc.data() + static_cast<size_t>(m) * 16u;
      float* ym = y_out + static_cast<size_t>(m) * N + r0;
      for (int lr = 0; lr < 16; ++lr) {
        const double v = static_cast<double>(s_row[r0 + lr]) * static_cast<double>(unit) *
                         (fm[lr] - static_cast<double>(eff_centre) * ws);
        ym[lr] = add_to_y ? (ym[lr] + static_cast<float>(v)) : static_cast<float>(v);
      }
    }
  }
}

VX_FQ2_AVX2_TARGET void plain8_linear_slice_avx2(
    const uint8_t* u8_w, const float* s_row, int b_a8,
    const int8_t* x_i8, const float* x_scale,
    int M, int N, int K, int r0, int r1, bool add_to_y, float* y_out) {
  const int n_blks = K / b_a8;
  const __m128i vxor = _mm_set1_epi8(static_cast<char>(0x80));
  for (int r = r0; r < r1; ++r) {
    const uint8_t* wr = u8_w + static_cast<size_t>(r) * K;
    const double sr = static_cast<double>(s_row[r]);
    for (int m = 0; m < M; ++m) {
      const int8_t* xm = x_i8 + static_cast<size_t>(m) * K;
      const float* sm = x_scale + static_cast<size_t>(m) * n_blks;
      double total = 0.0;
      for (int blk = 0; blk < n_blks; ++blk) {
        const int c0 = blk * b_a8;
        __m256i vacc = _mm256_setzero_si256();
        int c = 0;
        for (; c + 16 <= b_a8; c += 16) {
          const __m128i wv = _mm_xor_si128(_mm_loadu_si128(reinterpret_cast<const __m128i*>(wr + c0 + c)), vxor);
          const __m128i xv = _mm_loadu_si128(reinterpret_cast<const __m128i*>(xm + c0 + c));
          const __m256i w16 = _mm256_cvtepi8_epi16(wv);
          const __m256i x16 = _mm256_cvtepi8_epi16(xv);
          vacc = _mm256_add_epi32(vacc, _mm256_madd_epi16(w16, x16));
        }
        int32_t acc = hsum_epi32_avx2(vacc);
        for (; c < b_a8; ++c) {
          const int8_t ws = static_cast<int8_t>(wr[c0 + c] ^ 0x80u);
          acc += static_cast<int32_t>(ws) * static_cast<int32_t>(xm[c0 + c]);
        }
        total += static_cast<double>(sm[blk]) * static_cast<double>(acc);
      }
      float& dst = y_out[static_cast<size_t>(m) * N + r];
      const float val = static_cast<float>(total * sr);
      dst = add_to_y ? (dst + val) : val;
    }
  }
}
#endif  // VX_FQ2_X86

void packed_linear_slice_scalar(
    const Fitq2CodeSpec& sp, const uint32_t* streams, const float* s_row,
    float unit, float eff_centre, int b_a8,
    const int8_t* x_i8, const float* x_scale, const int32_t* x_sum, const float* x_wsum,
    int M, int N, int K, int nt0, int nt1, bool add_to_y, float* y_out) {
  const int NT = N / 16;
  const int n_blks = K / b_a8;
  const int kt_per_blk = b_a8 / 16;
  const bool xor128 = vx::fitq2::needs_xor_128(sp);

  std::vector<double> ws_buf;
  if (!x_wsum && x_sum) {
    ws_buf.resize(static_cast<size_t>(M));
    for (int m = 0; m < M; ++m) {
      ws_buf[static_cast<size_t>(m)] = vx::fitq2::compute_weighted_sum_a_f64(
          x_scale + static_cast<size_t>(m) * n_blks,
          x_sum + static_cast<size_t>(m) * n_blks, n_blks);
    }
  }

  uint8_t tile_q[256];
  std::vector<double> facc(static_cast<size_t>(M) * 16u);
  std::vector<int32_t> acc_blk(static_cast<size_t>(M) * 16u);

  for (int nt = nt0; nt < nt1; ++nt) {
    std::fill(facc.begin(), facc.end(), 0.0);
    for (int blk = 0; blk < n_blks; ++blk) {
      std::fill(acc_blk.begin(), acc_blk.end(), 0);
      const int kt0 = blk * kt_per_blk;
      for (int dt = 0; dt < kt_per_blk; ++dt) {
        const int kt = kt0 + dt;
        const uint32_t* w_ptr = streams + (static_cast<size_t>(kt) * NT + nt) * sp.W;
        vx::fitq2::decode_ring(w_ptr, 256, sp, tile_q);
        const int k_off = kt * 16;
        for (int m = 0; m < M; ++m) {
          const int8_t* xm = x_i8 + static_cast<size_t>(m) * K + k_off;
          int32_t* am = acc_blk.data() + static_cast<size_t>(m) * 16u;
          for (int lr = 0; lr < 16; ++lr) {
            const uint8_t* qr = tile_q + lr * 16;
            int32_t s = 0;
            for (int c = 0; c < 16; ++c) {
              const int8_t qs = vx::fitq2::q_to_s8(qr[c], xor128);
              s += static_cast<int32_t>(qs) * static_cast<int32_t>(xm[c]);
            }
            am[lr] += s;
          }
        }
      }
      for (int m = 0; m < M; ++m) {
        const double sc = static_cast<double>(x_scale[static_cast<size_t>(m) * n_blks + blk]);
        const int32_t* am = acc_blk.data() + static_cast<size_t>(m) * 16u;
        double* fm = facc.data() + static_cast<size_t>(m) * 16u;
        for (int lr = 0; lr < 16; ++lr) fm[lr] += sc * static_cast<double>(am[lr]);
      }
    }
    const int r0 = nt * 16;
    for (int m = 0; m < M; ++m) {
      const double ws = x_wsum ? static_cast<double>(x_wsum[m])
                               : (!ws_buf.empty() ? ws_buf[static_cast<size_t>(m)] : 0.0);
      const double* fm = facc.data() + static_cast<size_t>(m) * 16u;
      float* ym = y_out + static_cast<size_t>(m) * N + r0;
      for (int lr = 0; lr < 16; ++lr) {
        const double v = static_cast<double>(s_row[r0 + lr]) * static_cast<double>(unit) *
                         (fm[lr] - static_cast<double>(eff_centre) * ws);
        ym[lr] = add_to_y ? (ym[lr] + static_cast<float>(v)) : static_cast<float>(v);
      }
    }
  }
}

void plain8_linear_slice_scalar(
    const uint8_t* u8_w, const float* s_row, int b_a8,
    const int8_t* x_i8, const float* x_scale,
    int M, int N, int K, int r0, int r1, bool add_to_y, float* y_out) {
  const int n_blks = K / b_a8;
  for (int r = r0; r < r1; ++r) {
    const uint8_t* wr = u8_w + static_cast<size_t>(r) * K;
    const double sr = static_cast<double>(s_row[r]);
    for (int m = 0; m < M; ++m) {
      const int8_t* xm = x_i8 + static_cast<size_t>(m) * K;
      const float* sm = x_scale + static_cast<size_t>(m) * n_blks;
      double total = 0.0;
      for (int blk = 0; blk < n_blks; ++blk) {
        const int c0 = blk * b_a8;
        int32_t acc = 0;
        for (int c = 0; c < b_a8; ++c) {
          const int8_t ws = static_cast<int8_t>(wr[c0 + c] ^ 0x80u);
          acc += static_cast<int32_t>(ws) * static_cast<int32_t>(xm[c0 + c]);
        }
        total += static_cast<double>(sm[blk]) * static_cast<double>(acc);
      }
      float& dst = y_out[static_cast<size_t>(m) * N + r];
      const float val = static_cast<float>(total * sr);
      dst = add_to_y ? (dst + val) : val;
    }
  }
}

inline float host_glu_elem(float g, float u, bool is_geglu) noexcept {
  if (is_geglu) {
    constexpr float kSqrt2OverPi = 0.7978845608028654f;
    constexpr float kCoeff = 0.044715f;
    const float inner = kSqrt2OverPi * (g + kCoeff * g * g * g);
    return (0.5f * g * (1.0f + std::tanh(inner))) * u;
  }
  return (g / (1.0f + std::exp(-g))) * u;
}

}  // namespace

CpuIsa select_cpu_isa() {
  if (const char* env = std::getenv("VX_CPU_ISA"); env && *env) {
    if (std::strcmp(env, "scalar") == 0) return CpuIsa::Scalar;
#if VX_FQ2_X86
    if (std::strcmp(env, "avx2") == 0) return CpuIsa::Avx2;
#endif
  }
#if VX_FQ2_X86
  const auto flags = vx::platform::isa_flags();
  if (flags.avx2 && flags.fma && flags.f16c) {
    return CpuIsa::Avx2;
  }
#endif
  return CpuIsa::Scalar;
}

const char* cpu_isa_name(CpuIsa isa) {
  return (isa == CpuIsa::Avx2) ? "avx2" : "scalar";
}

int default_cpu_threads() {
  if (const char* env = std::getenv("VX_M5_CPU_THREADS"); env && *env) {
    const int n = std::atoi(env);
    if (n > 0) return std::clamp(n, 1, 128);
  }
  const int hw = static_cast<int>(std::thread::hardware_concurrency());
  if (hw <= 2) return 1;
  if (hw >= 8) return std::min(32, hw - 1);
  return hw - 1;
}

void rot_a8_cpu(const float* x, const uint32_t* sign_in,
                int M, int K, int rot_in, int a8_block_size,
                int8_t* x_i8, float* x_scale, int32_t* x_sum, float* x_wsum,
                CpuIsa isa) {
  if (M <= 0 || K <= 0) return;
  if (rot_in > 1 && (rot_in > K || (K % rot_in) != 0 || (rot_in & (rot_in - 1)) != 0)) {
    vx::fail("cpu_fitq2::rot_a8_cpu: invalid rot_in={} for K={}", rot_in, K);
  }
  const int b_a8 = resolve_b_a8(K, a8_block_size);
  const int n_blks = K / b_a8;
  std::vector<float> tmp(static_cast<size_t>(K));

  for (int m = 0; m < M; ++m) {
    const float* xm = x + static_cast<size_t>(m) * K;
    for (int c = 0; c < K; ++c) {
      float v = xm[c];
      if (sign_in && (((sign_in[c >> 5] >> (c & 31)) & 1u) != 0u)) v = -v;
      tmp[static_cast<size_t>(c)] = v;
    }
    if (rot_in > 1) {
#if VX_FQ2_X86
      if (isa == CpuIsa::Avx2) {
        fwht_inplace_f32_avx2(tmp.data(), K, rot_in);
      } else {
        fwht_inplace_f32_scalar(tmp.data(), K, rot_in);
      }
#else
      (void)isa;
      fwht_inplace_f32_scalar(tmp.data(), K, rot_in);
#endif
    }

    int8_t* dst_i8 = x_i8 + static_cast<size_t>(m) * K;
    float* dst_sc = x_scale + static_cast<size_t>(m) * n_blks;
    int32_t* dst_su = x_sum ? (x_sum + static_cast<size_t>(m) * n_blks) : nullptr;
    float* dst_ws = x_wsum ? (x_wsum + m) : nullptr;

#if VX_FQ2_X86
    if (isa == CpuIsa::Avx2) {
      quantize_a8_row_avx2(tmp.data(), K, b_a8, dst_i8, dst_sc, dst_su, dst_ws);
      continue;
    }
#endif
    std::vector<int32_t> local_sum(static_cast<size_t>(n_blks));
    vx::fitq2::quantize_a8_blocks(tmp.data(), K, b_a8, dst_i8, dst_sc, local_sum.data());
    if (dst_su) std::memcpy(dst_su, local_sum.data(), static_cast<size_t>(n_blks) * sizeof(int32_t));
    if (dst_ws) {
      *dst_ws = static_cast<float>(vx::fitq2::compute_weighted_sum_a_f64(dst_sc, local_sum.data(), n_blks));
    }
  }
}

void inv_rot_out_cpu(const float* y_tilde, const uint32_t* out_signs,
                     int M, int N, int rot_out, bool add_to_y, float* y_out) {
  if (M <= 0 || N <= 0 || rot_out <= 1) return;
  if (rot_out > N || (N % rot_out) != 0 || (rot_out & (rot_out - 1)) != 0) {
    vx::fail("cpu_fitq2::inv_rot_out_cpu: invalid rot_out={} for N={}", rot_out, N);
  }
  std::vector<float> tmp(static_cast<size_t>(N));
  for (int m = 0; m < M; ++m) {
    const float* src = y_tilde + static_cast<size_t>(m) * N;
    float* dst = y_out + static_cast<size_t>(m) * N;
    std::memcpy(tmp.data(), src, static_cast<size_t>(N) * sizeof(float));
    fwht_inplace_f32_scalar(tmp.data(), N, rot_out);
    for (int r = 0; r < N; ++r) {
      float v = tmp[static_cast<size_t>(r)];
      if (out_signs && (((out_signs[r >> 5] >> (r & 31)) & 1u) != 0u)) v = -v;
      dst[r] = add_to_y ? (dst[r] + v) : v;
    }
  }
}

void packed_linear_a8_cpu(uint8_t code_v2, const uint32_t* streams, const float* s_row,
                          const uint32_t* out_signs, float unit, int rot_out, int a8_block_size,
                          const int8_t* x_i8, const float* x_scale, const int32_t* x_sum,
                          const float* x_wsum,
                          int M, int N, int K, bool add_to_y, float* y_out,
                          CpuIsa isa, int n_threads) {
  if (M <= 0 || N <= 0 || K <= 0) return;
  const Fitq2CodeSpec* spp = vx::fitq2::fitq2_code_spec(static_cast<Fitq2Code>(code_v2));
  if (!spp) vx::fail("cpu_fitq2: unsupported FITQ 2.0 code {}", static_cast<int>(code_v2));
  const Fitq2CodeSpec sp = *spp;
  const bool xor128 = vx::fitq2::needs_xor_128(sp);
  const float eff_centre = vx::fitq2::effective_centre_s8(sp);
  const int b_a8 = resolve_b_a8(K, a8_block_size);
  const int NT = N / 16;

  const bool need_rot_out = (rot_out > 1);
  std::vector<float> y_tmp;
  float* raw_dst = y_out;
  bool raw_add = add_to_y;
  if (need_rot_out && add_to_y) {
    y_tmp.resize(static_cast<size_t>(M) * N);
    raw_dst = y_tmp.data();
    raw_add = false;
  }

  auto run_range = [&](int nt0, int nt1) {
#if VX_FQ2_X86
    if (isa == CpuIsa::Avx2) {
      if (xor128) {
        packed_linear_slice_avx2<true>(sp, streams, s_row, unit, eff_centre, b_a8,
                                       x_i8, x_scale, x_sum, x_wsum, M, N, K, nt0, nt1, raw_add, raw_dst);
      } else {
        packed_linear_slice_avx2<false>(sp, streams, s_row, unit, eff_centre, b_a8,
                                        x_i8, x_scale, x_sum, x_wsum, M, N, K, nt0, nt1, raw_add, raw_dst);
      }
      return;
    }
#else
    (void)isa;
#endif
    packed_linear_slice_scalar(sp, streams, s_row, unit, eff_centre, b_a8,
                               x_i8, x_scale, x_sum, x_wsum, M, N, K, nt0, nt1, raw_add, raw_dst);
  };

  const int eff_t = std::clamp(n_threads, 1, std::max(1, NT));
  if (eff_t <= 1) {
    run_range(0, NT);
  } else {
    std::vector<std::thread> workers;
    workers.reserve(static_cast<size_t>(eff_t - 1));
    for (int t = 1; t < eff_t; ++t) {
      const int a = (NT * t) / eff_t;
      const int b = (NT * (t + 1)) / eff_t;
      workers.emplace_back([&, a, b]() { run_range(a, b); });
    }
    run_range(0, NT / eff_t);
    for (auto& w : workers) w.join();
  }

  if (need_rot_out) {
    inv_rot_out_cpu(raw_dst, out_signs, M, N, rot_out, add_to_y, y_out);
  }
}

void plain8_linear_a8_cpu(const uint8_t* u8_w, const float* s_row,
                          const uint32_t* out_signs, int rot_out, int a8_block_size,
                          const int8_t* x_i8, const float* x_scale,
                          int M, int N, int K, bool add_to_y, float* y_out,
                          CpuIsa isa, int n_threads) {
  if (M <= 0 || N <= 0 || K <= 0) return;
  const int b_a8 = resolve_b_a8(K, a8_block_size);
  const bool need_rot_out = (rot_out > 1);
  std::vector<float> y_tmp;
  float* raw_dst = y_out;
  bool raw_add = add_to_y;
  if (need_rot_out && add_to_y) {
    y_tmp.resize(static_cast<size_t>(M) * N);
    raw_dst = y_tmp.data();
    raw_add = false;
  }

  auto run_range = [&](int r0, int r1) {
#if VX_FQ2_X86
    if (isa == CpuIsa::Avx2) {
      plain8_linear_slice_avx2(u8_w, s_row, b_a8, x_i8, x_scale, M, N, K, r0, r1, raw_add, raw_dst);
      return;
    }
#else
    (void)isa;
#endif
    plain8_linear_slice_scalar(u8_w, s_row, b_a8, x_i8, x_scale, M, N, K, r0, r1, raw_add, raw_dst);
  };

  const int eff_t = std::clamp(n_threads, 1, std::max(1, N));
  if (eff_t <= 1) {
    run_range(0, N);
  } else {
    std::vector<std::thread> workers;
    workers.reserve(static_cast<size_t>(eff_t - 1));
    for (int t = 1; t < eff_t; ++t) {
      const int a = (N * t) / eff_t;
      const int b = (N * (t + 1)) / eff_t;
      workers.emplace_back([&, a, b]() { run_range(a, b); });
    }
    run_range(0, N / eff_t);
    for (auto& w : workers) w.join();
  }

  if (need_rot_out) {
    inv_rot_out_cpu(raw_dst, out_signs, M, N, rot_out, add_to_y, y_out);
  }
}

void decode_packedrow_row_cpu(uint8_t code_v2, const uint32_t* streams, const uint16_t* scales_f16,
                              float unit, int64_t row_idx, int d,
                              float* out_f32, float embd_scale) {
  const Fitq2CodeSpec* spp = vx::fitq2::fitq2_code_spec(static_cast<Fitq2Code>(code_v2));
  if (!spp) vx::fail("cpu_fitq2: unsupported packedrow code {}", static_cast<int>(code_v2));
  const Fitq2CodeSpec sp = *spp;
  const int rw = vx::fitq2::row_words(d, sp);
  const float scale = f16_bits_to_f32_host(scales_f16[row_idx]) * unit * embd_scale;
  const uint32_t* w = streams + row_idx * rw;
  const int nfull = d / 256;
  const int rem = d % 256;
  std::vector<uint8_t> q(static_cast<size_t>(d));
  if (nfull > 0) vx::fitq2::decode_rings(w, static_cast<size_t>(nfull), 256, sp, q.data());
  if (rem > 0) vx::fitq2::decode_ring(w + nfull * sp.W, rem, sp, q.data() + nfull * 256);
  for (int c = 0; c < d; ++c) {
    out_f32[c] = (static_cast<float>(q[static_cast<size_t>(c)]) - sp.centre) * scale;
  }
}

void decode_int8row_row_cpu(const uint8_t* u8, const uint16_t* scales_f16,
                            int64_t row_idx, int d,
                            float* out_f32, float embd_scale) {
  const float scale = f16_bits_to_f32_host(scales_f16[row_idx]) * embd_scale;
  const uint8_t* src = u8 + row_idx * d;
  for (int c = 0; c < d; ++c) {
    out_f32[c] = (static_cast<float>(src[c]) - 128.0f) * scale;
  }
}

// ============================================================================
// Persistent Multi-Threaded FITQ 2.0 Dense FFN Offload Pool
// ============================================================================

struct Fitq2DenseFfnCpuPool::Impl {
  int n_threads = 1;
  CpuIsa isa = CpuIsa::Scalar;

  std::mutex mtx;
  std::condition_variable cv_start;
  std::condition_variable cv_done;
  bool stop = false;
  bool busy = false;
  uint64_t gen = 0;

  // Persistent inner worker pool (avoids spawning/joining OS threads 3x per layer = 156x per token!)
  std::mutex work_mtx;
  std::condition_variable work_cv_go;
  std::condition_variable work_cv_done;
  bool work_stop = false;
  uint64_t work_gen = 0;
  int work_remaining = 0;
  int work_total_tiles = 0;
  int work_active_threads = 1;
  const std::function<void(int, int)>* work_fn = nullptr;
  std::vector<std::thread> workers;

  DenseFfnJob2 cur_job{};
  std::vector<float> gate_buf;
  std::vector<float> up_buf;
  std::vector<float> mid_buf;
  std::vector<int8_t> mid_i8;
  std::vector<float> mid_sc;
  std::vector<int32_t> mid_sum;
  std::vector<float> mid_wsum;
  std::chrono::steady_clock::time_point t_start;
  double last_ms = 0.0;

  std::thread runner;

  static int resolve_pool_threads(int nt) {
    if (nt > 0) return nt;
    const unsigned hc = std::thread::hardware_concurrency();
    const int p_cores = (hc >= 2u) ? static_cast<int>(hc / 2u) : 1;
    return std::clamp(p_cores, 1, 32);
  }

  Impl(int nt, CpuIsa i) : n_threads(resolve_pool_threads(nt)), isa(i) {
    workers.reserve(static_cast<size_t>(std::max(0, n_threads - 1)));
    for (int t = 1; t < n_threads; ++t) {
      workers.emplace_back([this, t]() { worker_loop(t); });
    }
    runner = std::thread([this]() { loop(); });
  }

  ~Impl() {
    {
      std::lock_guard<std::mutex> lk(mtx);
      stop = true;
    }
    cv_start.notify_all();
    if (runner.joinable()) runner.join();
    {
      std::lock_guard<std::mutex> lk(work_mtx);
      work_stop = true;
    }
    work_cv_go.notify_all();
    for (auto& w : workers) {
      if (w.joinable()) w.join();
    }
  }

  void worker_loop(int tid) {
    uint64_t seen = 0;
    for (;;) {
      int total_tiles = 0;
      int eff_t = 1;
      const std::function<void(int, int)>* fn = nullptr;
      {
        std::unique_lock<std::mutex> lk(work_mtx);
        work_cv_go.wait(lk, [&]() { return work_stop || work_gen != seen; });
        if (work_stop) return;
        seen = work_gen;
        total_tiles = work_total_tiles;
        eff_t = work_active_threads;
        fn = work_fn;
      }
      if (tid < eff_t && fn) {
        const int a = (total_tiles * tid) / eff_t;
        const int b = (total_tiles * (tid + 1)) / eff_t;
        if (a < b) (*fn)(a, b);
      }
      {
        std::lock_guard<std::mutex> lk(work_mtx);
        if (--work_remaining == 0) {
          work_cv_done.notify_one();
        }
      }
    }
  }

  void parallel_tiles(int total_tiles, const std::function<void(int, int)>& fn) {
    if (total_tiles <= 0) return;
    const int eff_t = std::clamp(n_threads, 1, total_tiles);
    if (eff_t <= 1 || workers.empty()) {
      fn(0, total_tiles);
      return;
    }
    {
      std::lock_guard<std::mutex> lk(work_mtx);
      work_total_tiles = total_tiles;
      work_active_threads = eff_t;
      work_fn = &fn;
      work_remaining = static_cast<int>(workers.size());
      ++work_gen;
    }
    work_cv_go.notify_all();
    const int a0 = 0;
    const int b0 = total_tiles / eff_t;
    if (a0 < b0) fn(a0, b0);
    {
      std::unique_lock<std::mutex> lk(work_mtx);
      work_cv_done.wait(lk, [&]() { return work_remaining == 0; });
      work_fn = nullptr;
    }
  }

  void run_packed_linear_pool(uint8_t code_v2, const uint32_t* streams, const float* s_row,
                              const uint32_t* out_signs, float unit, int rot_out, int a8_block_size,
                              const int8_t* x_i8, const float* x_scale, const int32_t* x_sum, const float* x_wsum,
                              int M, int N, int K, float* y_out) {
    const Fitq2CodeSpec* spp = vx::fitq2::fitq2_code_spec(static_cast<Fitq2Code>(code_v2));
    if (!spp) vx::fail("cpu_fitq2: unsupported FITQ 2.0 code {}", static_cast<int>(code_v2));
    const Fitq2CodeSpec sp = *spp;
    const bool xor128 = vx::fitq2::needs_xor_128(sp);
    const float eff_centre = xor128 ? (sp.centre - 128.0f) : sp.centre;
    const int b_a8 = resolve_b_a8(K, a8_block_size);
    const int NT = N / 16;

    std::function<void(int, int)> slice_fn = [&](int nt0, int nt1) {
#if VX_FQ2_X86
      if (isa == CpuIsa::Avx2) {
        if (xor128) {
          packed_linear_slice_avx2<true>(sp, streams, s_row, unit, eff_centre, b_a8,
                                         x_i8, x_scale, x_sum, x_wsum, M, N, K, nt0, nt1, false, y_out);
        } else {
          packed_linear_slice_avx2<false>(sp, streams, s_row, unit, eff_centre, b_a8,
                                          x_i8, x_scale, x_sum, x_wsum, M, N, K, nt0, nt1, false, y_out);
        }
        return;
      }
#endif
      packed_linear_slice_scalar(sp, streams, s_row, unit, eff_centre, b_a8,
                                 x_i8, x_scale, x_sum, x_wsum, M, N, K, nt0, nt1, false, y_out);
    };
    parallel_tiles(NT, slice_fn);

    if (rot_out > 1) {
      inv_rot_out_cpu(y_out, out_signs, M, N, rot_out, /*add_to_y=*/false, y_out);
    }
  }

  void execute_job(const DenseFfnJob2& job) {
    const int R = job.R;
    const int K = job.n_embd;
    const int F = job.n_cpu;
    if (R <= 0 || K <= 0 || F <= 0) return;

    const size_t rf = static_cast<size_t>(R) * static_cast<size_t>(F);
    up_buf.resize(rf);
    if (job.has_gate) gate_buf.resize(rf);
    mid_buf.resize(rf);

    // Phase 1: Up (+ Gate) across persistent worker pool
    run_packed_linear_pool(job.up_code, job.up_streams, job.up_s_row, job.up_out_signs,
                           job.up_unit, job.up_rot_out, job.a8_block_size,
                           job.x_i8, job.x_scale, job.x_sum, job.x_wsum,
                           R, F, K, up_buf.data());
    if (job.has_gate) {
      run_packed_linear_pool(job.gate_code, job.gate_streams, job.gate_s_row, job.gate_out_signs,
                             job.gate_unit, job.gate_rot_out, job.a8_block_size,
                             job.x_i8, job.x_scale, job.x_sum, job.x_wsum,
                             R, F, K, gate_buf.data());
    }

    // Phase 2: Bias + SwiGLU / GeGLU + Down input rotation + Block-`b_a8` A8 quant
    for (int m = 0; m < R; ++m) {
      float* ub = up_buf.data() + static_cast<size_t>(m) * F;
      float* mb = mid_buf.data() + static_cast<size_t>(m) * F;
      if (job.b_up) {
        for (int c = 0; c < F; ++c) ub[c] += job.b_up[c];
      }
      if (job.has_gate) {
        float* gb = gate_buf.data() + static_cast<size_t>(m) * F;
        if (job.b_gate) {
          for (int c = 0; c < F; ++c) gb[c] += job.b_gate[c];
        }
        for (int c = 0; c < F; ++c) mb[c] = host_glu_elem(gb[c], ub[c], job.is_geglu);
      } else {
        std::memcpy(mb, ub, static_cast<size_t>(F) * sizeof(float));
      }
    }

    const int b_dn = resolve_b_a8(F, job.a8_block_size);
    const int n_blks_dn = F / b_dn;
    mid_i8.resize(rf);
    mid_sc.resize(static_cast<size_t>(R) * static_cast<size_t>(n_blks_dn));
    mid_sum.resize(static_cast<size_t>(R) * static_cast<size_t>(n_blks_dn));
    mid_wsum.resize(static_cast<size_t>(R));

    rot_a8_cpu(mid_buf.data(), job.dn_sign_in, R, F, job.dn_rot_in, job.a8_block_size,
               mid_i8.data(), mid_sc.data(), mid_sum.data(), mid_wsum.data(), isa);

    // Phase 3: Down projection (`[n_embd, n_cpu]`) across persistent worker pool
    const int eff_rot_out = job.apply_dn_rot_out ? static_cast<int>(job.dn_rot_out) : 1;
    run_packed_linear_pool(job.dn_code, job.dn_streams, job.dn_s_row,
                           job.apply_dn_rot_out ? job.dn_out_signs : nullptr,
                           job.dn_unit, eff_rot_out, job.a8_block_size,
                           mid_i8.data(), mid_sc.data(), mid_sum.data(), mid_wsum.data(),
                           R, K, F, job.y_out);
  }

  void loop() {
    uint64_t seen = 0;
    for (;;) {
      DenseFfnJob2 job{};
      {
        std::unique_lock<std::mutex> lk(mtx);
        cv_start.wait(lk, [&]() { return stop || gen != seen; });
        if (stop) return;
        seen = gen;
        job = cur_job;
      }
      execute_job(job);
      const auto t_end = std::chrono::steady_clock::now();
      {
        std::lock_guard<std::mutex> lk(mtx);
        last_ms = std::chrono::duration<double, std::milli>(t_end - t_start).count();
        busy = false;
      }
      cv_done.notify_all();
    }
  }
};

Fitq2DenseFfnCpuPool::Fitq2DenseFfnCpuPool(int n_threads, CpuIsa isa)
    : impl_(std::make_unique<Impl>(n_threads, isa)) {}

Fitq2DenseFfnCpuPool::~Fitq2DenseFfnCpuPool() = default;

int Fitq2DenseFfnCpuPool::num_threads() const { return impl_->n_threads; }
CpuIsa Fitq2DenseFfnCpuPool::isa() const { return impl_->isa; }

void Fitq2DenseFfnCpuPool::submit(const DenseFfnJob2& job) {
  std::lock_guard<std::mutex> lk(impl_->mtx);
  if (impl_->busy) vx::fail("Fitq2DenseFfnCpuPool::submit: previous job still in flight");
  impl_->cur_job = job;
  impl_->t_start = std::chrono::steady_clock::now();
  impl_->busy = true;
  ++impl_->gen;
  impl_->cv_start.notify_one();
}

double Fitq2DenseFfnCpuPool::wait() {
  std::unique_lock<std::mutex> lk(impl_->mtx);
  impl_->cv_done.wait(lk, [&]() { return !impl_->busy; });
  return impl_->last_ms;
}

}  // namespace vx::dense_fitq2_cpu
