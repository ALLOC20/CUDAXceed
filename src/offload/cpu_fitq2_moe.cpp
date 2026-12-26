#include "offload/cpu_fitq2_moe.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <unordered_map>

#include "core/error.h"
#include "core/parallel.h"

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#define VX_FITQ2_CPU_X86 1
#if defined(_MSC_VER)
#define VX_FITQ2_AVX2_FN
#else
#define VX_FITQ2_AVX2_FN __attribute__((target("avx2,fma,f16c")))
#endif
#else
#define VX_FITQ2_CPU_X86 0
#define VX_FITQ2_AVX2_FN
#endif

namespace vx::fitq2::cpu {

namespace {

inline uint16_t read_u16_le(const uint8_t* p) {
  uint16_t v = 0;
  std::memcpy(&v, p, sizeof(v));
  return v;
}

inline float read_f32_le(const uint8_t* p) {
  float v = 0.0f;
  std::memcpy(&v, p, sizeof(v));
  return v;
}

inline float silu_f32(float x) {
  return x / (1.0f + std::exp(-x));
}

inline float apply_swiglu(float g, float u, float limit) {
  if (limit > 0.0f) {
    if (g > limit) g = limit;
    if (u < -limit) u = -limit;
    if (u > limit) u = limit;
  }
  return silu_f32(g) * u;
}

// Compile-time specialized full 256-value tile decoder for a specific Fitq2Code.
// Eliminates all branches in extract_coarse_window, extract_fine_word, and decode_coarse_quad.
template <Fitq2Code CODE>
void decode_tile_256_impl(const uint32_t* words, uint8_t q_out[256]) {
  constexpr Fitq2CodeSpec spec = fitq2_code_spec_value(CODE);
  constexpr int V = spec.V;
  constexpr int L = spec.L;
  constexpr int kS_c = spec.kS_c;
  constexpr int f_bits = spec.f_bits;
  constexpr int ns = 256 / V;
  constexpr RingWordCounts rc = ring_word_counts(ns, spec);
  constexpr int w_c = rc.w_c;
  constexpr int B = ns * kS_c;  // Guaranteed == 32 * w_c for all 15 codes on full 256-value tiles.
  static_assert(B == 32 * w_c, "full 256-value FITQ 2.0 tile must have B == 32 * w_c");

  const uint32_t* wf = words + w_c;
  for (int t = 0; t < ns; ++t) {
    int s0 = ((t + 1) * kS_c - L) % B;
    if (s0 < 0) s0 += B;
    const int j = s0 >> 5;
    const int off = s0 & 31;
    const uint64_t hi = static_cast<uint64_t>(words[j]);
    const uint64_t lo = static_cast<uint64_t>(words[(j + 1 == w_c) ? 0 : (j + 1)]);
    const uint64_t comb = (hi << 32) | lo;
    uint32_t st;
    if constexpr (L == 32) {
      st = static_cast<uint32_t>(comb >> (32 - off));
    } else {
      st = static_cast<uint32_t>((comb >> (40 - off)) & 0xFFFFFFULL);
    }

    const int ph = t & 3;
    const uint32_t A = st * fitq2_k0(ph);
    const uint32_t Bw = st * fitq2_k1(ph);

    uint32_t fw = 0u;
    if constexpr (f_bits == 1) {
      fw = (wf[t >> 3] >> (t & 7)) & 0x01010101u;
    } else if constexpr (f_bits == 2) {
      fw = (wf[t >> 2] >> (2 * (t & 3))) & 0x03030303u;
    } else if constexpr (f_bits == 3) {
      const int g = t >> 3;
      const int s = t & 7;
      if (s == 0) fw = wf[3 * g + 0] & 0x07070707u;
      else if (s == 1) fw = (wf[3 * g + 0] >> 3) & 0x07070707u;
      else if (s == 2) fw = wf[3 * g + 1] & 0x07070707u;
      else if (s == 3) fw = (wf[3 * g + 1] >> 3) & 0x07070707u;
      else if (s == 4) fw = wf[3 * g + 2] & 0x07070707u;
      else if (s == 5) fw = (wf[3 * g + 2] >> 3) & 0x07070707u;
      else if (s == 6) fw = ((wf[3 * g + 0] >> 6) & 0x03030303u) | ((wf[3 * g + 1] >> 4) & 0x04040404u);
      else fw = ((wf[3 * g + 1] >> 7) & 0x01010101u) | ((wf[3 * g + 2] >> 5) & 0x06060606u);
    } else if constexpr (f_bits == 4) {
      fw = (wf[t >> 1] >> (4 * (t & 1))) & 0x0F0F0F0Fu;
    }

    if constexpr (V == 16) {
      if constexpr (spec.family == Fitq2Family::V16_LIN) {
        const uint32_t q0 = A & 0x03030303u;
        const uint32_t q1 = (A >> 2) & 0x03030303u;
        const uint32_t q2 = (A >> 4) & 0x03030303u;
        const uint32_t q3 = (A >> 6) & 0x03030303u;
        std::memcpy(q_out + t * 16 + 0, &q0, 4);
        std::memcpy(q_out + t * 16 + 4, &q1, 4);
        std::memcpy(q_out + t * 16 + 8, &q2, 4);
        std::memcpy(q_out + t * 16 + 12, &q3, 4);
      } else {  // V16_TERN
        const uint32_t S = A - ((A >> 1) & 0x55555555u);
        const uint32_t q0 = S & 0x03030303u;
        const uint32_t q1 = (S >> 2) & 0x03030303u;
        const uint32_t q2 = (S >> 4) & 0x03030303u;
        const uint32_t q3 = (S >> 6) & 0x03030303u;
        std::memcpy(q_out + t * 16 + 0, &q0, 4);
        std::memcpy(q_out + t * 16 + 4, &q1, 4);
        std::memcpy(q_out + t * 16 + 8, &q2, 4);
        std::memcpy(q_out + t * 16 + 12, &q3, 4);
      }
    } else if constexpr (V == 8) {
      if constexpr (spec.family == Fitq2Family::U4_V8) {
        const uint32_t q0 = A & 0x0F0F0F0Fu;
        const uint32_t q1 = (A >> 4) & 0x0F0F0F0Fu;
        std::memcpy(q_out + t * 8 + 0, &q0, 4);
        std::memcpy(q_out + t * 8 + 4, &q1, 4);
      } else {  // Q2
        const uint32_t q0 = A - 15u * ((A >> 4) & 0x0F0F0F0Fu);
        const uint32_t q1 = Bw - 15u * ((Bw >> 4) & 0x0F0F0F0Fu);
        std::memcpy(q_out + t * 8 + 0, &q0, 4);
        std::memcpy(q_out + t * 8 + 4, &q1, 4);
      }
    } else {  // V == 4
      uint32_t cw = 0u;
      if constexpr (spec.family == Fitq2Family::Q2) {
        cw = A - 15u * ((A >> 4) & 0x0F0F0F0Fu);
      } else if constexpr (spec.family == Fitq2Family::Q3) {
        cw = (A - 15u * ((A >> 4) & 0x0F0F0F0Fu)) + (Bw & 0x0F0F0F0Fu);
      } else {  // Q4
        cw = (A - 15u * ((A >> 4) & 0x0F0F0F0Fu)) + (Bw - 15u * ((Bw >> 4) & 0x0F0F0F0Fu));
      }
      uint32_t q0 = cw;
      if constexpr (f_bits > 0) {
        // Max lane value <= 240 < 256 -> guaranteed zero inter-byte carry across all 4 packed bytes!
        q0 = static_cast<uint32_t>(spec.sc) * cw + static_cast<uint32_t>(spec.delta) * fw;
      }
      std::memcpy(q_out + t * 4, &q0, 4);
    }
  }
}

#if VX_FITQ2_CPU_X86
VX_FITQ2_AVX2_FN inline int32_t hsum_epi32_avx2(__m256i v) {
  const __m128i lo = _mm256_castsi256_si128(v);
  const __m128i hi = _mm256_extracti128_si256(v, 1);
  __m128i s = _mm_add_epi32(lo, hi);
  s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(1, 0, 3, 2)));
  s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(2, 3, 0, 1)));
  return _mm_cvtsi128_si32(s);
}

VX_FITQ2_AVX2_FN inline float hsum_ps_avx2(__m256 v) {
  const __m128 lo = _mm256_castps256_ps128(v);
  const __m128 hi = _mm256_extractf128_ps(v, 1);
  __m128 s = _mm_add_ps(lo, hi);
  s = _mm_add_ps(s, _mm_movehl_ps(s, s));
  s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
  return _mm_cvtss_f32(s);
}

// Zero-saturation unsigned-u8 x signed-i8 dot product over 16 elements in exact int32 (bit-exact with GPU dp4a.u32.s32).
VX_FITQ2_AVX2_FN inline __m256i dot16_u8_s8_acc_avx2(const uint8_t* q16, __m256i x16_i16, __m256i acc) {
  const __m128i qv = _mm_loadu_si128(reinterpret_cast<const __m128i*>(q16));
  const __m256i q16_i16 = _mm256_cvtepu8_epi16(qv);
  const __m256i p = _mm256_madd_epi16(q16_i16, x16_i16);
  return _mm256_add_epi32(acc, p);
}

VX_FITQ2_AVX2_FN void linear_packed_a8_avx2(const CpuMatView& mat, const CpuActQuant& act,
                                            float* y_out, bool add_to_y) {
  const Fitq2CodeSpec* sp = fitq2_code_spec(mat.code);
  if (!sp) fail("fitq2::cpu: invalid Fitq2Code {}", static_cast<int>(mat.code));
  const int N = mat.N;
  const int K = mat.K;
  const int M = act.M;
  const int tr_n = N / 16;
  const int b_a8 = act.block_size;
  const int n_blocks = act.n_blocks;
  const int tiles_per_blk = b_a8 / 16;
  const int W = sp->W;
  const int64_t c2 = static_cast<int64_t>(sp->c256) / 128;  // exact 2 * centre for all 15 codes
  const float unit = mat.unit;
  const uint32_t* streams = mat.streams;
  const float* s_row = mat.s_row;

  // Tile up to 4 tokens per pass to amortize trellis tile decode 4x.
  for (int m0 = 0; m0 < M; m0 += 4) {
    const int mlen = std::min(4, M - m0);
    for (int nt = 0; nt < tr_n; ++nt) {
      float f_acc[4][16] = {};
      for (int bi = 0; bi < n_blocks; ++bi) {
        __m256i vacc[4][16];
        for (int tm = 0; tm < mlen; ++tm) {
          for (int r = 0; r < 16; ++r) vacc[tm][r] = _mm256_setzero_si256();
        }
        const int kt0 = bi * tiles_per_blk;
        for (int t_off = 0; t_off < tiles_per_blk; ++t_off) {
          const int kt = kt0 + t_off;
          const uint32_t* tw = streams + (static_cast<size_t>(kt) * tr_n + nt) * static_cast<size_t>(W);
          alignas(32) uint8_t q_tile[256];
          decode_tile_256_u8(tw, mat.code, q_tile);
          for (int tm = 0; tm < mlen; ++tm) {
            const int8_t* xp = act.a.data() + static_cast<size_t>(m0 + tm) * K + static_cast<size_t>(kt) * 16;
            const __m128i xv = _mm_loadu_si128(reinterpret_cast<const __m128i*>(xp));
            const __m256i x16 = _mm256_cvtepi8_epi16(xv);
            for (int r = 0; r < 16; ++r) {
              vacc[tm][r] = dot16_u8_s8_acc_avx2(q_tile + r * 16, x16, vacc[tm][r]);
            }
          }
        }
        for (int tm = 0; tm < mlen; ++tm) {
          const size_t b_idx = static_cast<size_t>(m0 + tm) * n_blocks + bi;
          const float x_sc = act.scale[b_idx];
          const int64_t sa = static_cast<int64_t>(act.sum_a[b_idx]);
          for (int r = 0; r < 16; ++r) {
            const int32_t blk_dot = hsum_epi32_avx2(vacc[tm][r]);
            const int64_t centered2 = 2LL * static_cast<int64_t>(blk_dot) - c2 * sa;
            f_acc[tm][r] += static_cast<float>(centered2) * 0.5f * x_sc;
          }
        }
      }
      for (int tm = 0; tm < mlen; ++tm) {
        float* dst = y_out + static_cast<size_t>(m0 + tm) * N + static_cast<size_t>(nt) * 16;
        for (int r = 0; r < 16; ++r) {
          const float val = f_acc[tm][r] * (s_row[nt * 16 + r] * unit);
          if (add_to_y) dst[r] += val;
          else dst[r] = val;
        }
      }
    }
  }
}

VX_FITQ2_AVX2_FN void linear_plain8_a8_avx2(const CpuMatView& mat, const CpuActQuant& act,
                                            float* y_out, bool add_to_y) {
  const int N = mat.N;
  const int K = mat.K;
  const int M = act.M;
  const int b_a8 = act.block_size;
  const int n_blocks = act.n_blocks;
  const uint8_t* u8 = mat.u8;
  const float* s_row = mat.s_row;

  for (int m = 0; m < M; ++m) {
    const int8_t* a_row = act.a.data() + static_cast<size_t>(m) * K;
    const float* sc_row = act.scale.data() + static_cast<size_t>(m) * n_blocks;
    const int32_t* sa_row = act.sum_a.data() + static_cast<size_t>(m) * n_blocks;
    float* dst = y_out + static_cast<size_t>(m) * N;

    for (int r = 0; r < N; ++r) {
      const uint8_t* w_row = u8 + static_cast<size_t>(r) * K;
      float f_acc = 0.0f;
      for (int bi = 0; bi < n_blocks; ++bi) {
        const int c0 = bi * b_a8;
        const int c1 = c0 + b_a8;
        __m256i vacc = _mm256_setzero_si256();
        int c = c0;
        for (; c + 16 <= c1; c += 16) {
          const __m128i qv = _mm_loadu_si128(reinterpret_cast<const __m128i*>(w_row + c));
          const __m128i xv = _mm_loadu_si128(reinterpret_cast<const __m128i*>(a_row + c));
          vacc = _mm256_add_epi32(vacc, _mm256_madd_epi16(_mm256_cvtepu8_epi16(qv), _mm256_cvtepi8_epi16(xv)));
        }
        int32_t blk_dot = hsum_epi32_avx2(vacc);
        for (; c < c1; ++c) {
          blk_dot += static_cast<int32_t>(w_row[c]) * static_cast<int32_t>(a_row[c]);
        }
        const int64_t centered = static_cast<int64_t>(blk_dot) - 128LL * static_cast<int64_t>(sa_row[bi]);
        f_acc += static_cast<float>(centered) * sc_row[bi];
      }
      const float val = f_acc * s_row[r];
      if (add_to_y) dst[r] += val;
      else dst[r] = val;
    }
  }
}

VX_FITQ2_AVX2_FN void linear_packed_exact_avx2(const CpuMatView& mat, const float* x_rot, int M,
                                               float* y_out, bool add_to_y) {
  const Fitq2CodeSpec* sp = fitq2_code_spec(mat.code);
  if (!sp) fail("fitq2::cpu: invalid Fitq2Code {}", static_cast<int>(mat.code));
  const int N = mat.N;
  const int K = mat.K;
  const int tr_n = N / 16;
  const int tc_n = K / 16;
  const int W = sp->W;
  const float centre = sp->centre;
  const float unit = mat.unit;
  const uint32_t* streams = mat.streams;
  const float* s_row = mat.s_row;
  const __m256 v_centre = _mm256_set1_ps(centre);

  for (int m0 = 0; m0 < M; m0 += 4) {
    const int mlen = std::min(4, M - m0);
    for (int nt = 0; nt < tr_n; ++nt) {
      float f_acc[4][16] = {};
      for (int kt = 0; kt < tc_n; ++kt) {
        const uint32_t* tw = streams + (static_cast<size_t>(kt) * tr_n + nt) * static_cast<size_t>(W);
        alignas(32) uint8_t q_tile[256];
        decode_tile_256_u8(tw, mat.code, q_tile);
        __m256 xlo[4], xhi[4];
        for (int tm = 0; tm < mlen; ++tm) {
          const float* xp = x_rot + static_cast<size_t>(m0 + tm) * K + static_cast<size_t>(kt) * 16;
          xlo[tm] = _mm256_loadu_ps(xp + 0);
          xhi[tm] = _mm256_loadu_ps(xp + 8);
        }
        for (int r = 0; r < 16; ++r) {
          const uint8_t* qr = q_tile + r * 16;
          const __m128i q8_lo = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(qr + 0));
          const __m128i q8_hi = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(qr + 8));
          const __m256 wlo = _mm256_sub_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(q8_lo)), v_centre);
          const __m256 whi = _mm256_sub_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(q8_hi)), v_centre);
          for (int tm = 0; tm < mlen; ++tm) {
            const __m256 p = _mm256_fmadd_ps(whi, xhi[tm], _mm256_mul_ps(wlo, xlo[tm]));
            f_acc[tm][r] += hsum_ps_avx2(p);
          }
        }
      }
      for (int tm = 0; tm < mlen; ++tm) {
        float* dst = y_out + static_cast<size_t>(m0 + tm) * N + static_cast<size_t>(nt) * 16;
        for (int r = 0; r < 16; ++r) {
          const float val = f_acc[tm][r] * (s_row[nt * 16 + r] * unit);
          if (add_to_y) dst[r] += val;
          else dst[r] = val;
        }
      }
    }
  }
}

VX_FITQ2_AVX2_FN void table_dequant_int8row_avx2(const uint8_t* src, int dim, float sc, float* out_f32) {
  const __m256 v_sc = _mm256_set1_ps(sc);
  const __m256 v_128 = _mm256_set1_ps(128.0f);
  int c = 0;
  for (; c + 8 <= dim; c += 8) {
    const __m128i u = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(src + c));
    const __m256 f = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(u));
    _mm256_storeu_ps(out_f32 + c, _mm256_mul_ps(_mm256_sub_ps(f, v_128), v_sc));
  }
  for (; c < dim; ++c) out_f32[c] = sc * (static_cast<float>(src[c]) - 128.0f);
}

VX_FITQ2_AVX2_FN void table_dequant_q_avx2(const uint8_t* q, int dim, float centre, float unit, float sc, float* out_f32) {
  const __m256 v_c = _mm256_set1_ps(centre);
  const __m256 v_u = _mm256_set1_ps(unit);
  const __m256 v_s = _mm256_set1_ps(sc);
  int c = 0;
  for (; c + 8 <= dim; c += 8) {
    const __m128i u = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(q + c));
    const __m256 f = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(u));
    const __m256 d = _mm256_mul_ps(_mm256_sub_ps(f, v_c), v_u);
    _mm256_storeu_ps(out_f32 + c, _mm256_mul_ps(d, v_s));
  }
  for (; c < dim; ++c) out_f32[c] = ((static_cast<float>(q[c]) - centre) * unit) * sc;
}

VX_FITQ2_AVX2_FN void table_exact_bf16_to_f32_avx2(const uint8_t* src, int dim, float* out_f32) {
  int c = 0;
  for (; c + 8 <= dim; c += 8) {
    const __m128i h = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + 2 * c));
    const __m256i i32 = _mm256_slli_epi32(_mm256_cvtepu16_epi32(h), 16);
    _mm256_storeu_ps(out_f32 + c, _mm256_castsi256_ps(i32));
  }
  for (; c < dim; ++c) out_f32[c] = bf16_bits_to_f32(read_u16_le(src + 2 * c));
}

VX_FITQ2_AVX2_FN void table_exact_f16_to_f32_avx2(const uint8_t* src, int dim, float* out_f32) {
  int c = 0;
  for (; c + 8 <= dim; c += 8) {
    const __m128i h = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + 2 * c));
    _mm256_storeu_ps(out_f32 + c, _mm256_cvtph_ps(h));
  }
  for (; c < dim; ++c) out_f32[c] = f16_bits_to_f32(read_u16_le(src + 2 * c));
}

VX_FITQ2_AVX2_FN void convert_f32_to_f16_avx2(const float* src, int dim, uint16_t* dst) {
  int c = 0;
  for (; c + 8 <= dim; c += 8) {
    const __m256 v = _mm256_loadu_ps(src + c);
    const __m128i h = _mm256_cvtps_ph(v, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + c), h);
  }
  for (; c < dim; ++c) dst[c] = f32_to_f16_bits(src[c]);
}

VX_FITQ2_AVX2_FN void fwht_inplace_avx2(float* x, int n, int block_size) {
  if (block_size <= 1) return;
  const float inv_sqrt = 1.0f / std::sqrt(static_cast<float>(block_size));
  const __m256 v_scale = _mm256_set1_ps(inv_sqrt);
  for (int blk = 0; blk < n; blk += block_size) {
    float* p = x + blk;
    for (int h = 1; h < block_size; h <<= 1) {
      const int step = h << 1;
      if (h >= 8) {
        for (int i = 0; i < block_size; i += step) {
          for (int j = 0; j < h; j += 8) {
            const __m256 a = _mm256_loadu_ps(p + i + j);
            const __m256 c = _mm256_loadu_ps(p + i + j + h);
            _mm256_storeu_ps(p + i + j, _mm256_add_ps(a, c));
            _mm256_storeu_ps(p + i + j + h, _mm256_sub_ps(a, c));
          }
        }
      } else {
        for (int i = 0; i < block_size; i += step) {
          for (int j = 0; j < h; ++j) {
            const float a = p[i + j];
            const float c = p[i + j + h];
            p[i + j] = a + c;
            p[i + j + h] = a - c;
          }
        }
      }
    }
    int j = 0;
    for (; j + 8 <= block_size; j += 8) {
      _mm256_storeu_ps(p + j, _mm256_mul_ps(_mm256_loadu_ps(p + j), v_scale));
    }
    for (; j < block_size; ++j) p[j] *= inv_sqrt;
  }
}
#endif  // VX_FITQ2_CPU_X86

void linear_packed_a8_scalar(const CpuMatView& mat, const CpuActQuant& act,
                             float* y_out, bool add_to_y) {
  const Fitq2CodeSpec* sp = fitq2_code_spec(mat.code);
  if (!sp) fail("fitq2::cpu: invalid Fitq2Code {}", static_cast<int>(mat.code));
  const int N = mat.N;
  const int K = mat.K;
  const int M = act.M;
  const int tr_n = N / 16;
  const int b_a8 = act.block_size;
  const int n_blocks = act.n_blocks;
  const int tiles_per_blk = b_a8 / 16;
  const int W = sp->W;
  const int64_t c2 = static_cast<int64_t>(sp->c256) / 128;
  const float unit = mat.unit;
  const uint32_t* streams = mat.streams;
  const float* s_row = mat.s_row;

  for (int m0 = 0; m0 < M; m0 += 4) {
    const int mlen = std::min(4, M - m0);
    for (int nt = 0; nt < tr_n; ++nt) {
      float f_acc[4][16] = {};
      for (int bi = 0; bi < n_blocks; ++bi) {
        int32_t blk_dot[4][16] = {};
        const int kt0 = bi * tiles_per_blk;
        for (int t_off = 0; t_off < tiles_per_blk; ++t_off) {
          const int kt = kt0 + t_off;
          const uint32_t* tw = streams + (static_cast<size_t>(kt) * tr_n + nt) * static_cast<size_t>(W);
          uint8_t q_tile[256];
          decode_tile_256_u8(tw, mat.code, q_tile);
          for (int tm = 0; tm < mlen; ++tm) {
            const int8_t* xp = act.a.data() + static_cast<size_t>(m0 + tm) * K + static_cast<size_t>(kt) * 16;
            for (int r = 0; r < 16; ++r) {
              const uint8_t* qr = q_tile + r * 16;
              int32_t s = 0;
              for (int c = 0; c < 16; ++c) {
                s += static_cast<int32_t>(qr[c]) * static_cast<int32_t>(xp[c]);
              }
              blk_dot[tm][r] += s;
            }
          }
        }
        for (int tm = 0; tm < mlen; ++tm) {
          const size_t b_idx = static_cast<size_t>(m0 + tm) * n_blocks + bi;
          const float x_sc = act.scale[b_idx];
          const int64_t sa = static_cast<int64_t>(act.sum_a[b_idx]);
          for (int r = 0; r < 16; ++r) {
            const int64_t centered2 = 2LL * static_cast<int64_t>(blk_dot[tm][r]) - c2 * sa;
            f_acc[tm][r] += static_cast<float>(centered2) * 0.5f * x_sc;
          }
        }
      }
      for (int tm = 0; tm < mlen; ++tm) {
        float* dst = y_out + static_cast<size_t>(m0 + tm) * N + static_cast<size_t>(nt) * 16;
        for (int r = 0; r < 16; ++r) {
          const float val = f_acc[tm][r] * (s_row[nt * 16 + r] * unit);
          if (add_to_y) dst[r] += val;
          else dst[r] = val;
        }
      }
    }
  }
}

void linear_plain8_a8_scalar(const CpuMatView& mat, const CpuActQuant& act,
                             float* y_out, bool add_to_y) {
  const int N = mat.N;
  const int K = mat.K;
  const int M = act.M;
  const int b_a8 = act.block_size;
  const int n_blocks = act.n_blocks;
  const uint8_t* u8 = mat.u8;
  const float* s_row = mat.s_row;

  for (int m = 0; m < M; ++m) {
    const int8_t* a_row = act.a.data() + static_cast<size_t>(m) * K;
    const float* sc_row = act.scale.data() + static_cast<size_t>(m) * n_blocks;
    const int32_t* sa_row = act.sum_a.data() + static_cast<size_t>(m) * n_blocks;
    float* dst = y_out + static_cast<size_t>(m) * N;
    for (int r = 0; r < N; ++r) {
      const uint8_t* w_row = u8 + static_cast<size_t>(r) * K;
      float f_acc = 0.0f;
      for (int bi = 0; bi < n_blocks; ++bi) {
        const int c0 = bi * b_a8;
        const int c1 = c0 + b_a8;
        int32_t blk_dot = 0;
        for (int c = c0; c < c1; ++c) {
          blk_dot += static_cast<int32_t>(w_row[c]) * static_cast<int32_t>(a_row[c]);
        }
        const int64_t centered = static_cast<int64_t>(blk_dot) - 128LL * static_cast<int64_t>(sa_row[bi]);
        f_acc += static_cast<float>(centered) * sc_row[bi];
      }
      const float val = f_acc * s_row[r];
      if (add_to_y) dst[r] += val;
      else dst[r] = val;
    }
  }
}

void linear_packed_exact_scalar(const CpuMatView& mat, const float* x_rot, int M,
                                float* y_out, bool add_to_y) {
  const Fitq2CodeSpec* sp = fitq2_code_spec(mat.code);
  if (!sp) fail("fitq2::cpu: invalid Fitq2Code {}", static_cast<int>(mat.code));
  const int N = mat.N;
  const int K = mat.K;
  const int tr_n = N / 16;
  const int tc_n = K / 16;
  const int W = sp->W;
  const float centre = sp->centre;
  const float unit = mat.unit;
  const uint32_t* streams = mat.streams;
  const float* s_row = mat.s_row;

  for (int m0 = 0; m0 < M; m0 += 4) {
    const int mlen = std::min(4, M - m0);
    for (int nt = 0; nt < tr_n; ++nt) {
      float f_acc[4][16] = {};
      for (int kt = 0; kt < tc_n; ++kt) {
        const uint32_t* tw = streams + (static_cast<size_t>(kt) * tr_n + nt) * static_cast<size_t>(W);
        uint8_t q_tile[256];
        decode_tile_256_u8(tw, mat.code, q_tile);
        for (int tm = 0; tm < mlen; ++tm) {
          const float* xp = x_rot + static_cast<size_t>(m0 + tm) * K + static_cast<size_t>(kt) * 16;
          for (int r = 0; r < 16; ++r) {
            const uint8_t* qr = q_tile + r * 16;
            float s = 0.0f;
            for (int c = 0; c < 16; ++c) {
              s += (static_cast<float>(qr[c]) - centre) * xp[c];
            }
            f_acc[tm][r] += s;
          }
        }
      }
      for (int tm = 0; tm < mlen; ++tm) {
        float* dst = y_out + static_cast<size_t>(m0 + tm) * N + static_cast<size_t>(nt) * 16;
        for (int r = 0; r < 16; ++r) {
          const float val = f_acc[tm][r] * (s_row[nt * 16 + r] * unit);
          if (add_to_y) dst[r] += val;
          else dst[r] = val;
        }
      }
    }
  }
}

void linear_plain8_exact_f32(const CpuMatView& mat, const float* x_rot, int M,
                             float* y_out, bool add_to_y) {
  const int N = mat.N;
  const int K = mat.K;
  const uint8_t* u8 = mat.u8;
  const float* s_row = mat.s_row;
  for (int m = 0; m < M; ++m) {
    const float* xr = x_rot + static_cast<size_t>(m) * K;
    float* dst = y_out + static_cast<size_t>(m) * N;
    for (int r = 0; r < N; ++r) {
      const uint8_t* wr = u8 + static_cast<size_t>(r) * K;
      float acc = 0.0f;
      for (int c = 0; c < K; ++c) {
        acc += (static_cast<float>(wr[c]) - 128.0f) * xr[c];
      }
      const float val = acc * s_row[r];
      if (add_to_y) dst[r] += val;
      else dst[r] = val;
    }
  }
}

void linear_exact_mat_f32(const CpuMatView& mat, const float* x, int M,
                          float* y_out, bool add_to_y) {
  const int N = mat.N;
  const int K = mat.K;
  const uint8_t* p = mat.u8;
  for (int m = 0; m < M; ++m) {
    const float* xr = x + static_cast<size_t>(m) * K;
    float* dst = y_out + static_cast<size_t>(m) * N;
    for (int r = 0; r < N; ++r) {
      float acc = 0.0f;
      if (mat.exact_dtype == ExactDtype::F32) {
        const uint8_t* wr = p + static_cast<size_t>(r) * K * 4u;
        for (int c = 0; c < K; ++c) acc += read_f32_le(wr + 4u * c) * xr[c];
      } else if (mat.exact_dtype == ExactDtype::F16) {
        const uint8_t* wr = p + static_cast<size_t>(r) * K * 2u;
        for (int c = 0; c < K; ++c) acc += f16_bits_to_f32(read_u16_le(wr + 2u * c)) * xr[c];
      } else if (mat.exact_dtype == ExactDtype::BF16) {
        const uint8_t* wr = p + static_cast<size_t>(r) * K * 2u;
        for (int c = 0; c < K; ++c) acc += bf16_bits_to_f32(read_u16_le(wr + 2u * c)) * xr[c];
      } else {
        fail("fitq2::cpu: unsupported exact matrix dtype '{}'", exact_dtype_name(mat.exact_dtype));
      }
      if (add_to_y) dst[r] += acc;
      else dst[r] = acc;
    }
  }
}

}  // namespace

uint16_t f32_to_f16_bits(float f) {
  uint32_t bits = 0u;
  std::memcpy(&bits, &f, sizeof(bits));
  const uint32_t sign = (bits >> 16) & 0x8000u;
  const int32_t exp = static_cast<int32_t>((bits >> 23) & 0xFFu) - 127;
  uint32_t mant = bits & 0x007FFFFFu;
  if (exp == 128) {
    if (mant == 0) return static_cast<uint16_t>(sign | 0x7C00u);
    return static_cast<uint16_t>(sign | 0x7E00u | (mant >> 13));
  }
  const int32_t h_exp = exp + 15;
  if (h_exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
  if (h_exp <= 0) {
    if (h_exp < -10) return static_cast<uint16_t>(sign);
    mant |= 0x00800000u;
    const uint32_t shift = static_cast<uint32_t>(14 - h_exp);
    const uint32_t round_bit = 1u << (shift - 1u);
    const uint32_t rem_mask = (1u << shift) - 1u;
    uint32_t res = mant >> shift;
    const uint32_t rem = mant & rem_mask;
    if (rem > round_bit || (rem == round_bit && (res & 1u))) ++res;
    return static_cast<uint16_t>(sign | res);
  }
  uint32_t res = (static_cast<uint32_t>(h_exp) << 10) | (mant >> 13);
  const uint32_t rem = mant & 0x1FFFu;
  if (rem > 0x1000u || (rem == 0x1000u && (res & 1u))) ++res;
  return static_cast<uint16_t>(sign | res);
}

CpuMatView CpuMatView::from_record(const Fitq2Model& model, const TensorRecord& rec) {
  CpuMatView v;
  v.kind = rec.kind;
  v.code = rec.code;
  v.exact_dtype = rec.dtype;
  if (rec.shape.size() >= 2) {
    v.N = static_cast<int>(rec.shape[0]);
    v.K = static_cast<int>(rec.shape[1]);
  }
  v.unit = rec.unit;
  v.rot_in = rec.rot_in;
  v.rot_out = rec.rot_out;
  v.a8_block_size = model.a8_block_size().value_or(0);

  if (rec.kind == StorageKind::Packed) {
    v.streams = model.streams_ptr(rec);
    v.s_row = model.s_row_ptr(rec);
  } else if (rec.kind == StorageKind::Plain8) {
    v.u8 = model.u8_ptr(rec);
    v.s_row = model.s_row_ptr(rec);
  } else if (rec.kind == StorageKind::Exact) {
    v.u8 = model.data_ptr(rec);
  } else {
    fail("fitq2::cpu: CpuMatView::from_record unsupported kind '{}' for '{}'",
         storage_kind_name(rec.kind), rec.name);
  }
  if (rec.rot_in > 1 && !rec.sign_in.empty()) {
    const TensorRecord& srec = model.require(rec.sign_in);
    v.sig_in = model.signs_bits_ptr(srec);
  }
  if (rec.rot_out > 1 && rec.has_out_signs) {
    v.sig_out = model.out_signs_ptr(rec);
  }
  return v;
}

CpuTableView CpuTableView::from_record(const Fitq2Model& model, const TensorRecord& rec) {
  CpuTableView v;
  v.kind = rec.kind;
  v.code = rec.code;
  v.exact_dtype = rec.dtype;
  if (rec.shape.size() >= 2) {
    v.rows = rec.shape[0];
    v.dim = static_cast<int>(rec.shape[1]);
  }
  v.unit = rec.unit;
  if (rec.kind == StorageKind::PackedRow) {
    v.streams = model.streams_ptr(rec);
    v.scales_f16 = model.scales_ptr(rec);
  } else if (rec.kind == StorageKind::Int8Row) {
    v.u8 = model.u8_ptr(rec);
    v.scales_f16 = model.scales_ptr(rec);
  } else if (rec.kind == StorageKind::Exact) {
    v.u8 = model.data_ptr(rec);
  } else {
    fail("fitq2::cpu: CpuTableView::from_record unsupported kind '{}' for '{}'",
         storage_kind_name(rec.kind), rec.name);
  }
  return v;
}

void decode_tile_256_u8(const uint32_t* words, Fitq2Code code, uint8_t q_out[256]) {
  switch (code) {
    case Fitq2Code::FQ0P5:  decode_tile_256_impl<Fitq2Code::FQ0P5>(words, q_out); return;
    case Fitq2Code::FQ0P75: decode_tile_256_impl<Fitq2Code::FQ0P75>(words, q_out); return;
    case Fitq2Code::FQ1:    decode_tile_256_impl<Fitq2Code::FQ1>(words, q_out); return;
    case Fitq2Code::FQ1P25: decode_tile_256_impl<Fitq2Code::FQ1P25>(words, q_out); return;
    case Fitq2Code::FQ1P5:  decode_tile_256_impl<Fitq2Code::FQ1P5>(words, q_out); return;
    case Fitq2Code::FQ1P75: decode_tile_256_impl<Fitq2Code::FQ1P75>(words, q_out); return;
    case Fitq2Code::FQ2:    decode_tile_256_impl<Fitq2Code::FQ2>(words, q_out); return;
    case Fitq2Code::FQ2P5:  decode_tile_256_impl<Fitq2Code::FQ2P5>(words, q_out); return;
    case Fitq2Code::FQ3:    decode_tile_256_impl<Fitq2Code::FQ3>(words, q_out); return;
    case Fitq2Code::FQ3P5:  decode_tile_256_impl<Fitq2Code::FQ3P5>(words, q_out); return;
    case Fitq2Code::FQ4:    decode_tile_256_impl<Fitq2Code::FQ4>(words, q_out); return;
    case Fitq2Code::FQ4P5:  decode_tile_256_impl<Fitq2Code::FQ4P5>(words, q_out); return;
    case Fitq2Code::FQ5:    decode_tile_256_impl<Fitq2Code::FQ5>(words, q_out); return;
    case Fitq2Code::FQ5P5:  decode_tile_256_impl<Fitq2Code::FQ5P5>(words, q_out); return;
    case Fitq2Code::FQ6:    decode_tile_256_impl<Fitq2Code::FQ6>(words, q_out); return;
    default: fail("fitq2::cpu: unknown Fitq2Code {}", static_cast<int>(code));
  }
}

void fwht_inplace_f32(float* x, int n, int block_size) {
  if (block_size <= 1) return;
#if VX_FITQ2_CPU_X86
  if (vx::offload::cpu::is_x86_simd(vx::offload::cpu::select_isa()) && block_size >= 8) {
    fwht_inplace_avx2(x, n, block_size);
    return;
  }
#endif
  const float inv_sqrt = 1.0f / std::sqrt(static_cast<float>(block_size));
  for (int blk = 0; blk < n; blk += block_size) {
    float* p = x + blk;
    for (int h = 1; h < block_size; h <<= 1) {
      const int step = h << 1;
      for (int i = 0; i < block_size; i += step) {
        for (int j = 0; j < h; ++j) {
          const float a = p[i + j];
          const float c = p[i + j + h];
          p[i + j] = a + c;
          p[i + j + h] = a - c;
        }
      }
    }
    for (int j = 0; j < block_size; ++j) p[j] *= inv_sqrt;
  }
}

void rot_input_f32(const float* x, int M, int K, const uint32_t* sig_in, int rot_in, float* out) {
  for (int m = 0; m < M; ++m) {
    const float* src = x + static_cast<size_t>(m) * K;
    float* dst = out + static_cast<size_t>(m) * K;
    if (rot_in > 1 && sig_in != nullptr) {
      for (int c = 0; c < K; ++c) {
        const bool neg = ((sig_in[c >> 5] >> (c & 31)) & 1u) != 0u;
        dst[c] = neg ? -src[c] : src[c];
      }
    } else if (dst != src) {
      std::memcpy(dst, src, static_cast<size_t>(K) * sizeof(float));
    }
    if (rot_in > 1) fwht_inplace_f32(dst, K, rot_in);
  }
}

void inv_rot_output_f32(float* y, int M, int N, const uint32_t* sig_out, int rot_out) {
  if (rot_out <= 1) return;
  for (int m = 0; m < M; ++m) {
    float* row = y + static_cast<size_t>(m) * N;
    fwht_inplace_f32(row, N, rot_out);
    if (sig_out != nullptr) {
      for (int c = 0; c < N; ++c) {
        if ((sig_out[c >> 5] >> (c & 31)) & 1u) row[c] = -row[c];
      }
    }
  }
}

void rot_and_quantize_a8(const float* x, int M, int K,
                         const uint32_t* sig_in, int rot_in,
                         int manifest_a8_block_size,
                         CpuActQuant& out,
                         vx::offload::cpu::Isa /*isa*/) {
  const int b_a8 = static_cast<int>(effective_a8_block_size(K, manifest_a8_block_size));
  if (b_a8 <= 0 || (K % b_a8) != 0) {
    fail("fitq2::cpu: invalid effective A8 block size {} for K={}", b_a8, K);
  }
  const int n_blocks = K / b_a8;
  out.M = M;
  out.K = K;
  out.block_size = b_a8;
  out.n_blocks = n_blocks;
  out.a.resize(static_cast<size_t>(M) * K);
  out.scale.resize(static_cast<size_t>(M) * n_blocks);
  out.sum_a.resize(static_cast<size_t>(M) * n_blocks);

  std::vector<float> tmp(static_cast<size_t>(K));
  for (int m = 0; m < M; ++m) {
    const float* src = x + static_cast<size_t>(m) * K;
    const float* qsrc = src;
    if (rot_in > 1) {
      rot_input_f32(src, 1, K, sig_in, rot_in, tmp.data());
      qsrc = tmp.data();
    }
    quantize_a8_blocks(qsrc, K, b_a8,
                       out.a.data() + static_cast<size_t>(m) * K,
                       out.scale.data() + static_cast<size_t>(m) * n_blocks,
                       out.sum_a.data() + static_cast<size_t>(m) * n_blocks);
  }
}

void linear_a8_f32(const CpuMatView& mat, const CpuActQuant& act, float* y_out,
                   bool add_to_y, vx::offload::cpu::Isa isa) {
  if (!mat.valid()) fail("fitq2::cpu: invalid CpuMatView in linear_a8_f32");
  if (act.K != mat.K) fail("fitq2::cpu: activation K={} != mat K={}", act.K, mat.K);
  const int M = act.M;
  const int N = mat.N;
  const bool need_rot_out = (mat.rot_out > 1);
  std::vector<float> tmp;
  float* target = y_out;
  bool target_add = add_to_y;
  if (need_rot_out && add_to_y) {
    tmp.assign(static_cast<size_t>(M) * N, 0.0f);
    target = tmp.data();
    target_add = false;
  }

  if (mat.kind == StorageKind::Packed) {
    if ((mat.N % 16) != 0 || (mat.K % 16) != 0 || (act.block_size % 16) != 0) {
      fail("fitq2::cpu: packed matrix requires N,K,b_a8 divisible by 16 (got N={},K={},b_a8={})",
           mat.N, mat.K, act.block_size);
    }
#if VX_FITQ2_CPU_X86
    if (vx::offload::cpu::is_x86_simd(isa)) {
      linear_packed_a8_avx2(mat, act, target, target_add);
    } else
#endif
    {
      linear_packed_a8_scalar(mat, act, target, target_add);
    }
  } else if (mat.kind == StorageKind::Plain8) {
#if VX_FITQ2_CPU_X86
    if (vx::offload::cpu::is_x86_simd(isa)) {
      linear_plain8_a8_avx2(mat, act, target, target_add);
    } else
#endif
    {
      linear_plain8_a8_scalar(mat, act, target, target_add);
    }
  } else {
    // Exact matrix with quantized activations: dequantize activations back to FP32.
    std::vector<float> x_deq(static_cast<size_t>(M) * mat.K);
    for (int m = 0; m < M; ++m) {
      for (int bi = 0; bi < act.n_blocks; ++bi) {
        const float sc = act.scale[static_cast<size_t>(m) * act.n_blocks + bi];
        const int c0 = bi * act.block_size;
        for (int i = 0; i < act.block_size; ++i) {
          x_deq[static_cast<size_t>(m) * mat.K + c0 + i] =
              static_cast<float>(act.a[static_cast<size_t>(m) * mat.K + c0 + i]) * sc;
        }
      }
    }
    linear_exact_mat_f32(mat, x_deq.data(), M, target, target_add);
  }

  if (need_rot_out) {
    inv_rot_output_f32(target, M, N, mat.sig_out, mat.rot_out);
    if (add_to_y) {
      for (size_t i = 0; i < static_cast<size_t>(M) * N; ++i) y_out[i] += tmp[i];
    }
  }
}

void linear_exact_f32(const CpuMatView& mat, const float* x, int M, float* y_out,
                      bool add_to_y, vx::offload::cpu::Isa isa) {
  if (!mat.valid()) fail("fitq2::cpu: invalid CpuMatView in linear_exact_f32");
  const int N = mat.N;
  const int K = mat.K;

  std::vector<float> x_buf;
  const float* x_use = x;
  if (mat.rot_in > 1) {
    x_buf.resize(static_cast<size_t>(M) * K);
    rot_input_f32(x, M, K, mat.sig_in, mat.rot_in, x_buf.data());
    x_use = x_buf.data();
  }

  const bool need_rot_out = (mat.rot_out > 1);
  std::vector<float> tmp;
  float* target = y_out;
  bool target_add = add_to_y;
  if (need_rot_out && add_to_y) {
    tmp.assign(static_cast<size_t>(M) * N, 0.0f);
    target = tmp.data();
    target_add = false;
  }

  if (mat.kind == StorageKind::Packed) {
    if ((N % 16) != 0 || (K % 16) != 0) {
      fail("fitq2::cpu: packed exact mat requires N,K divisible by 16");
    }
#if VX_FITQ2_CPU_X86
    if (vx::offload::cpu::is_x86_simd(isa)) {
      linear_packed_exact_avx2(mat, x_use, M, target, target_add);
    } else
#endif
    {
      linear_packed_exact_scalar(mat, x_use, M, target, target_add);
    }
  } else if (mat.kind == StorageKind::Plain8) {
    linear_plain8_exact_f32(mat, x_use, M, target, target_add);
  } else {
    linear_exact_mat_f32(mat, x_use, M, target, target_add);
  }

  if (need_rot_out) {
    inv_rot_output_f32(target, M, N, mat.sig_out, mat.rot_out);
    if (add_to_y) {
      for (size_t i = 0; i < static_cast<size_t>(M) * N; ++i) y_out[i] += tmp[i];
    }
  }
}

void linear_f32(const CpuMatView& mat, const float* x, int M, float* y_out,
                bool use_a8, bool add_to_y, bool force_a8, vx::offload::cpu::Isa isa) {
  if (mat.kind == StorageKind::Exact || (!force_a8 && (!use_a8 || mat.rot_in <= 1))) {
    linear_exact_f32(mat, x, M, y_out, add_to_y, isa);
    return;
  }
  CpuActQuant act;
  rot_and_quantize_a8(x, M, mat.K, mat.sig_in, mat.rot_in, mat.a8_block_size, act, isa);
  linear_a8_f32(mat, act, y_out, add_to_y, isa);
}

void moe_routed_experts_f32(const CpuExpertView* experts, int n_experts,
                            const float* x, int M,
                            const int32_t* topk_ids, const float* topk_weights, int top_k,
                            float* y_out, bool add_to_y, float swiglu_limit,
                            const uint8_t* run_mask, vx::offload::cpu::Isa isa) {
  if (M <= 0 || top_k <= 0 || n_experts <= 0) return;
  int H = 0;
  for (int e = 0; e < n_experts; ++e) {
    if (experts[e].valid()) {
      H = experts[e].hidden_dim();
      break;
    }
  }
  if (H <= 0) fail("fitq2::cpu: moe_routed_experts_f32 has no valid expert views");
  if (!add_to_y) {
    std::memset(y_out, 0, static_cast<size_t>(M) * H * sizeof(float));
  }

  // Group cells by expert ID so multi-token prefill amortizes weight reads across tokens hitting the same expert!
  struct CellRef {
    int tok = 0;
    float weight = 0.0f;
  };
  std::unordered_map<int, std::vector<CellRef>> by_expert;
  for (int m = 0; m < M; ++m) {
    for (int k = 0; k < top_k; ++k) {
      const int e = topk_ids[m * top_k + k];
      if (e < 0 || e >= n_experts) continue;
      if (run_mask != nullptr && run_mask[e] == 0) continue;
      by_expert[e].push_back({m, topk_weights[m * top_k + k]});
    }
  }
  if (by_expert.empty()) return;

  // Check if all active experts share the same input rotation (the standard FITQ 2.0 layout),
  // so we only rotate + A8-quantize x[0..M-1] ONCE across all experts!
  bool shared_in_rot = true;
  int shared_rot_in = -1;
  const uint32_t* shared_sig_in = nullptr;
  int shared_a8_blk = 128;
  for (const auto& [e, _] : by_expert) {
    const CpuExpertView& ex = experts[e];
    if (!ex.valid()) fail("fitq2::cpu: routed expert {} is invalid", e);
    const CpuMatView& in_mat = ex.fused_gate_up ? ex.gate_up : ex.gate;
    if (shared_rot_in < 0) {
      shared_rot_in = in_mat.rot_in;
      shared_sig_in = in_mat.sig_in;
      shared_a8_blk = in_mat.a8_block_size;
    } else if (in_mat.rot_in != shared_rot_in || in_mat.sig_in != shared_sig_in ||
               in_mat.a8_block_size != shared_a8_blk) {
      shared_in_rot = false;
    }
    if (!ex.fused_gate_up && (ex.up.rot_in != in_mat.rot_in || ex.up.sig_in != in_mat.sig_in)) {
      shared_in_rot = false;
    }
  }

  CpuActQuant full_act;
  const bool use_shared_a8 = shared_in_rot && shared_rot_in > 1;
  if (use_shared_a8) {
    rot_and_quantize_a8(x, M, H, shared_sig_in, shared_rot_in, shared_a8_blk, full_act, isa);
  }

  std::vector<float> x_gather;
  std::vector<float> gu_buf;
  std::vector<float> u_buf;
  std::vector<float> mid_buf;
  std::vector<float> out_buf;
  CpuActQuant sub_act;

  for (const auto& [e, cells] : by_expert) {
    const CpuExpertView& ex = experts[e];
    const int n_c = static_cast<int>(cells.size());
    const int I = ex.inter_dim();

    mid_buf.resize(static_cast<size_t>(n_c) * I);
    if (use_shared_a8) {
      sub_act.M = n_c;
      sub_act.K = H;
      sub_act.block_size = full_act.block_size;
      sub_act.n_blocks = full_act.n_blocks;
      sub_act.a.resize(static_cast<size_t>(n_c) * H);
      sub_act.scale.resize(static_cast<size_t>(n_c) * full_act.n_blocks);
      sub_act.sum_a.resize(static_cast<size_t>(n_c) * full_act.n_blocks);
      for (int ci = 0; ci < n_c; ++ci) {
        const int tok = cells[ci].tok;
        std::memcpy(sub_act.a.data() + static_cast<size_t>(ci) * H,
                    full_act.a.data() + static_cast<size_t>(tok) * H, static_cast<size_t>(H));
        std::memcpy(sub_act.scale.data() + static_cast<size_t>(ci) * full_act.n_blocks,
                    full_act.scale.data() + static_cast<size_t>(tok) * full_act.n_blocks,
                    static_cast<size_t>(full_act.n_blocks) * sizeof(float));
        std::memcpy(sub_act.sum_a.data() + static_cast<size_t>(ci) * full_act.n_blocks,
                    full_act.sum_a.data() + static_cast<size_t>(tok) * full_act.n_blocks,
                    static_cast<size_t>(full_act.n_blocks) * sizeof(int32_t));
      }
      if (ex.fused_gate_up) {
        gu_buf.resize(static_cast<size_t>(n_c) * 2 * I);
        linear_a8_f32(ex.gate_up, sub_act, gu_buf.data(), false, isa);
        for (int ci = 0; ci < n_c; ++ci) {
          const float* g = gu_buf.data() + static_cast<size_t>(ci) * 2 * I;
          const float* u = g + I;
          float* mid = mid_buf.data() + static_cast<size_t>(ci) * I;
          for (int i = 0; i < I; ++i) mid[i] = apply_swiglu(g[i], u[i], swiglu_limit);
        }
      } else {
        gu_buf.resize(static_cast<size_t>(n_c) * I);
        u_buf.resize(static_cast<size_t>(n_c) * I);
        linear_a8_f32(ex.gate, sub_act, gu_buf.data(), false, isa);
        linear_a8_f32(ex.up, sub_act, u_buf.data(), false, isa);
        for (int ci = 0; ci < n_c; ++ci) {
          const float* g = gu_buf.data() + static_cast<size_t>(ci) * I;
          const float* u = u_buf.data() + static_cast<size_t>(ci) * I;
          float* mid = mid_buf.data() + static_cast<size_t>(ci) * I;
          for (int i = 0; i < I; ++i) mid[i] = apply_swiglu(g[i], u[i], swiglu_limit);
        }
      }
    } else {
      x_gather.resize(static_cast<size_t>(n_c) * H);
      for (int ci = 0; ci < n_c; ++ci) {
        std::memcpy(x_gather.data() + static_cast<size_t>(ci) * H,
                    x + static_cast<size_t>(cells[ci].tok) * H,
                    static_cast<size_t>(H) * sizeof(float));
      }
      if (ex.fused_gate_up) {
        gu_buf.resize(static_cast<size_t>(n_c) * 2 * I);
        linear_f32(ex.gate_up, x_gather.data(), n_c, gu_buf.data(), true, false, false, isa);
        for (int ci = 0; ci < n_c; ++ci) {
          const float* g = gu_buf.data() + static_cast<size_t>(ci) * 2 * I;
          const float* u = g + I;
          float* mid = mid_buf.data() + static_cast<size_t>(ci) * I;
          for (int i = 0; i < I; ++i) mid[i] = apply_swiglu(g[i], u[i], swiglu_limit);
        }
      } else {
        gu_buf.resize(static_cast<size_t>(n_c) * I);
        u_buf.resize(static_cast<size_t>(n_c) * I);
        linear_f32(ex.gate, x_gather.data(), n_c, gu_buf.data(), true, false, false, isa);
        linear_f32(ex.up, x_gather.data(), n_c, u_buf.data(), true, false, false, isa);
        for (int ci = 0; ci < n_c; ++ci) {
          const float* g = gu_buf.data() + static_cast<size_t>(ci) * I;
          const float* u = u_buf.data() + static_cast<size_t>(ci) * I;
          float* mid = mid_buf.data() + static_cast<size_t>(ci) * I;
          for (int i = 0; i < I; ++i) mid[i] = apply_swiglu(g[i], u[i], swiglu_limit);
        }
      }
    }

    out_buf.resize(static_cast<size_t>(n_c) * H);
    linear_f32(ex.down, mid_buf.data(), n_c, out_buf.data(), true, false, false, isa);
    for (int ci = 0; ci < n_c; ++ci) {
      const float w = cells[ci].weight;
      float* dst = y_out + static_cast<size_t>(cells[ci].tok) * H;
      const float* src = out_buf.data() + static_cast<size_t>(ci) * H;
      for (int h = 0; h < H; ++h) dst[h] += w * src[h];
    }
  }
}

void table_lookup_row_f32(const CpuTableView& tbl, int64_t row_idx, float* out_f32,
                          vx::offload::cpu::Isa isa) {
  if (!tbl.valid()) fail("fitq2::cpu: invalid CpuTableView");
  if (row_idx < 0 || row_idx >= tbl.rows) {
    fail("fitq2::cpu: table row {} out of range [0..{})", row_idx, tbl.rows);
  }
  const int dim = tbl.dim;
  if (tbl.kind == StorageKind::Int8Row) {
    const float sc = f16_bits_to_f32(tbl.scales_f16[row_idx]);
    const uint8_t* src = tbl.u8 + static_cast<size_t>(row_idx) * dim;
#if VX_FITQ2_CPU_X86
    if (vx::offload::cpu::is_x86_simd(isa)) {
      table_dequant_int8row_avx2(src, dim, sc, out_f32);
      return;
    }
#endif
    for (int c = 0; c < dim; ++c) out_f32[c] = sc * (static_cast<float>(src[c]) - 128.0f);
    return;
  }
  if (tbl.kind == StorageKind::PackedRow) {
    const Fitq2CodeSpec* sp = fitq2_code_spec(tbl.code);
    if (!sp) fail("fitq2::cpu: invalid packedrow Fitq2Code");
    const int rw = row_words(dim, *sp);
    const float sc = f16_bits_to_f32(tbl.scales_f16[row_idx]);
    const uint32_t* w = tbl.streams + static_cast<size_t>(row_idx) * rw;
    const int nfull = dim / 256;
    const int rem = dim % 256;
    uint8_t q_stack[512];
    std::vector<uint8_t> q_heap;
    uint8_t* q = q_stack;
    if (dim > static_cast<int>(sizeof(q_stack))) {
      q_heap.resize(static_cast<size_t>(dim));
      q = q_heap.data();
    }
    for (int f = 0; f < nfull; ++f) {
      decode_tile_256_u8(w + static_cast<size_t>(f) * sp->W, tbl.code, q + f * 256);
    }
    if (rem > 0) {
      decode_ring(w + static_cast<size_t>(nfull) * sp->W, rem, *sp, q + nfull * 256);
    }
#if VX_FITQ2_CPU_X86
    if (vx::offload::cpu::is_x86_simd(isa)) {
      table_dequant_q_avx2(q, dim, sp->centre, tbl.unit, sc, out_f32);
      return;
    }
#endif
    for (int c = 0; c < dim; ++c) out_f32[c] = dequant_q_f32(q[c], *sp, tbl.unit, sc);
    return;
  }
  // Exact
  const size_t elem_bytes = exact_dtype_bytes(tbl.exact_dtype);
  const uint8_t* src = tbl.u8 + static_cast<size_t>(row_idx) * dim * elem_bytes;
  if (tbl.exact_dtype == ExactDtype::BF16) {
#if VX_FITQ2_CPU_X86
    if (vx::offload::cpu::is_x86_simd(isa)) {
      table_exact_bf16_to_f32_avx2(src, dim, out_f32);
      return;
    }
#endif
    for (int c = 0; c < dim; ++c) out_f32[c] = bf16_bits_to_f32(read_u16_le(src + 2 * c));
  } else if (tbl.exact_dtype == ExactDtype::F16) {
#if VX_FITQ2_CPU_X86
    if (vx::offload::cpu::is_x86_simd(isa)) {
      table_exact_f16_to_f32_avx2(src, dim, out_f32);
      return;
    }
#endif
    for (int c = 0; c < dim; ++c) out_f32[c] = f16_bits_to_f32(read_u16_le(src + 2 * c));
  } else if (tbl.exact_dtype == ExactDtype::F32) {
    std::memcpy(out_f32, src, static_cast<size_t>(dim) * sizeof(float));
  } else {
    fail("fitq2::cpu: unsupported exact table dtype '{}'", exact_dtype_name(tbl.exact_dtype));
  }
}

void table_lookup_row_f16(const CpuTableView& tbl, int64_t row_idx, uint16_t* out_f16,
                          vx::offload::cpu::Isa isa) {
  const int dim = tbl.dim;
  if (tbl.kind == StorageKind::Exact && tbl.exact_dtype == ExactDtype::F16) {
    if (row_idx < 0 || row_idx >= tbl.rows) {
      fail("fitq2::cpu: table row {} out of range [0..{})", row_idx, tbl.rows);
    }
    std::memcpy(out_f16, tbl.u8 + static_cast<size_t>(row_idx) * dim * 2u, static_cast<size_t>(dim) * 2u);
    return;
  }
  float f_stack[512];
  std::vector<float> f_heap;
  float* tmp = f_stack;
  if (dim > static_cast<int>(sizeof(f_stack) / sizeof(float))) {
    f_heap.resize(static_cast<size_t>(dim));
    tmp = f_heap.data();
  }
  table_lookup_row_f32(tbl, row_idx, tmp, isa);
#if VX_FITQ2_CPU_X86
  if (vx::offload::cpu::is_x86_simd(isa)) {
    convert_f32_to_f16_avx2(tmp, dim, out_f16);
    return;
  }
#endif
  for (int c = 0; c < dim; ++c) out_f16[c] = f32_to_f16_bits(tmp[c]);
}

void table_lookup_rows_f32(const CpuTableView& tbl, const int64_t* row_ids, int count, float* out_f32,
                           vx::offload::cpu::Isa isa) {
  for (int i = 0; i < count; ++i) {
    table_lookup_row_f32(tbl, row_ids[i], out_f32 + static_cast<size_t>(i) * tbl.dim, isa);
  }
}

void table_lookup_sharded_row_f32(const CpuTableView* shards, int n_shards, int64_t rows_per_shard,
                                  int64_t global_row, float* out_f32, vx::offload::cpu::Isa isa) {
  if (n_shards <= 0 || rows_per_shard <= 0) fail("fitq2::cpu: invalid sharded table parameters");
  const int64_t sh = global_row / rows_per_shard;
  const int64_t lo = global_row % rows_per_shard;
  if (sh < 0 || sh >= n_shards) {
    fail("fitq2::cpu: sharded global_row {} -> shard {} out of range [0..{})", global_row, sh, n_shards);
  }
  table_lookup_row_f32(shards[sh], lo, out_f32, isa);
}

}  // namespace vx::fitq2::cpu
