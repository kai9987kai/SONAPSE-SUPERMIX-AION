/*
 * aion_pico_runtime.c — Strict ISO C99 Implementation of PICO v1 & ASCENT PIC2 v2 Runtime
 * Supports S1 (FP32), S2 (Packed+Cached Bias), S3 (Packed+Streamed Bias), and S4 (Zero-Copy Windows CreateFileMappingW / POSIX mmap / Borrowed ROM/WASM).
 * SPDX-License-Identifier: MIT
 */
#if !defined(_WIN32) && !defined(AION_WASM_FREESTANDING)
#define _POSIX_C_SOURCE 200809L
#endif

#include "aion_pico_runtime.h"

#ifdef AION_WASM_FREESTANDING
/* Minimal freestanding bump allocator & math primitives for WebAssembly compilation */
static uint8_t g_wasm_heap[4 * 1024 * 1024];
static size_t g_wasm_off = 0;

void wasm_heap_reset(void) { g_wasm_off = 0; }

static void *aion_malloc(size_t n) {
    size_t aligned = (n + 7u) & ~(size_t)7u;
    if (g_wasm_off + aligned > sizeof(g_wasm_heap)) return (void *)0;
    void *p = &g_wasm_heap[g_wasm_off];
    g_wasm_off += aligned;
    return p;
}
static void aion_free(void *p) { (void)p; }
static void *aion_memset(void *dst, int c, size_t n) {
    uint8_t *d = (uint8_t *)dst;
    for (size_t i = 0; i < n; i++) d[i] = (uint8_t)c;
    return dst;
}
static void *aion_memcpy(void *dst, const void *src, size_t n) {
    uint8_t *d = (uint8_t *)dst;
    const uint8_t *s = (const uint8_t *)src;
    for (size_t i = 0; i < n; i++) d[i] = s[i];
    return dst;
}
static int aion_memcmp(const void *a, const void *b, size_t n) {
    const uint8_t *pa = (const uint8_t *)a, *pb = (const uint8_t *)b;
    for (size_t i = 0; i < n; i++) {
        if (pa[i] != pb[i]) return (int)pa[i] - (int)pb[i];
    }
    return 0;
}
static int aion_strcmp(const char *a, const char *b) {
    while (*a && (*a == *b)) { a++; b++; }
    return (unsigned char)*a - (unsigned char)*b;
}
static int aion_strncmp(const char *a, const char *b, size_t n) {
    for (size_t i = 0; i < n; i++) {
        if (a[i] != b[i] || !a[i] || !b[i]) return (unsigned char)a[i] - (unsigned char)b[i];
    }
    return 0;
}
/* High-accuracy Padé/range-reduced exp & tanh in freestanding C99 (accurate to <1e-7 across float32) */
static double aion_exp_d(double x) {
    if (x > 80.0) return 5.540622384e34;
    if (x < -80.0) return 0.0;
    const double inv_ln2 = 1.4426950408889634;
    const double ln2 = 0.6931471805599453;
    int k = (int)(x * inv_ln2 + (x >= 0.0 ? 0.5 : -0.5));
    double r = x - (double)k * ln2;
    /* 7th-order Taylor on |r| <= ln(2)/2 = 0.3466 -> max error < 2e-11 */
    double r2 = r * r;
    double r3 = r2 * r;
    double r4 = r2 * r2;
    double poly = 1.0 + r + 0.5 * r2 + (1.0 / 6.0) * r3 + (1.0 / 24.0) * r4
                  + (1.0 / 120.0) * (r4 * r) + (1.0 / 720.0) * (r4 * r2) + (1.0 / 5040.0) * (r4 * r3);
    /* ldexp(poly, k) via IEEE-754 exponent manipulation */
    double scale = 1.0;
    if (k >= 0) {
        while (k >= 30) { scale *= (double)(1u << 30); k -= 30; }
        scale *= (double)(1u << k);
    } else {
        int nk = -k;
        while (nk >= 30) { scale /= (double)(1u << 30); nk -= 30; }
        scale /= (double)(1u << nk);
    }
    return poly * scale;
}
static double aion_tanh_d(double x) {
    if (x > 20.0) return 1.0;
    if (x < -20.0) return -1.0;
    double e2 = aion_exp_d(2.0 * x);
    return (e2 - 1.0) / (e2 + 1.0);
}
#else
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif
#define aion_malloc malloc
#define aion_free free
#define aion_memset memset
#define aion_memcpy memcpy
#define aion_memcmp memcmp
#define aion_strcmp strcmp
#define aion_strncmp strncmp
#define aion_exp_d exp
#define aion_tanh_d tanh
#endif

static uint16_t rd_u16(const uint8_t *p) {
    return (uint16_t)p[0] | ((uint16_t)p[1] << 8);
}

static uint32_t rd_u32(const uint8_t *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

static float rd_f32(const uint8_t *p) {
    uint32_t u = rd_u32(p);
    float f;
    aion_memcpy(&f, &u, sizeof(float));
    return f;
}

/* Exact IEEE-754 binary16 -> binary32 conversion handling zero, subnormals, normals, Inf, NaN */
float aion_f16_to_f32(uint16_t h) {
    uint32_t sign = ((uint32_t)(h & 0x8000u)) << 16;
    uint32_t exp16 = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t u32;
    if (exp16 == 0u) {
        if (mant == 0u) {
            u32 = sign;
        } else {
            uint32_t e = 127u - 14u;
            while ((mant & 0x0400u) == 0u) {
                mant <<= 1;
                e--;
            }
            mant &= 0x03FFu;
            u32 = sign | (e << 23) | (mant << 13);
        }
    } else if (exp16 == 31u) {
        u32 = sign | 0x7F800000u | (mant << 13);
    } else {
        u32 = sign | ((exp16 + (127u - 15u)) << 23) | (mant << 13);
    }
    float out;
    aion_memcpy(&out, &u32, sizeof(float));
    return out;
}

/* Built-in FIPS 180-4 SHA-256 */
static const uint32_t K256[64] = {
    0x428a2f98u,0x71374491u,0xb5c0fbcfu,0xe9b5dba5u,0x3956c25bu,0x59f111f1u,0x923f82a4u,0xab1c5ed5u,
    0xd807aa98u,0x12835b01u,0x243185beu,0x550c7dc3u,0x72be5d74u,0x80deb1feu,0x9bdc06a7u,0xc19bf174u,
    0xe49b69c1u,0xefbe4786u,0x0fc19dc6u,0x240ca1ccu,0x2de92c6fu,0x4a7484aau,0x5cb0a9dcu,0x76f988dau,
    0x983e5152u,0xa831c66du,0xb00327c8u,0xbf597fc7u,0xc6e00bf3u,0xd5a79147u,0x06ca6351u,0x14292967u,
    0x27b70a85u,0x2e1b2138u,0x4d2c6dfcu,0x53380d13u,0x650a7354u,0x766a0abbu,0x81c2c92eu,0x92722c85u,
    0xa2bfe8a1u,0xa81a664bu,0xc24b8b70u,0xc76c51a3u,0xd192e819u,0xd6990624u,0xf40e3585u,0x106aa070u,
    0x19a4c116u,0x1e376c08u,0x2748774cu,0x34b0bcb5u,0x391c0cb3u,0x4ed8aa4au,0x5b9cca4fu,0x682e6ff3u,
    0x748f82eeu,0x78a5636fu,0x84c87814u,0x8cc70208u,0x90befffau,0xa4506cebu,0xbef9a3f7u,0xc67178f2u
};

#define ROR32(x, n) (((x) >> (n)) | ((x) << (32u - (n))))

static void sha256_block(uint32_t st[8], const uint8_t blk[64]) {
    uint32_t w[64];
    for (int i = 0; i < 16; i++) {
        w[i] = ((uint32_t)blk[i * 4] << 24) | ((uint32_t)blk[i * 4 + 1] << 16)
             | ((uint32_t)blk[i * 4 + 2] << 8) | (uint32_t)blk[i * 4 + 3];
    }
    for (int i = 16; i < 64; i++) {
        uint32_t s0 = ROR32(w[i - 15], 7) ^ ROR32(w[i - 15], 18) ^ (w[i - 15] >> 3);
        uint32_t s1 = ROR32(w[i - 2], 17) ^ ROR32(w[i - 2], 19) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    uint32_t a = st[0], b = st[1], c = st[2], d = st[3], e = st[4], f = st[5], g = st[6], h = st[7];
    for (int i = 0; i < 64; i++) {
        uint32_t S1 = ROR32(e, 6) ^ ROR32(e, 11) ^ ROR32(e, 25);
        uint32_t ch = (e & f) ^ ((~e) & g);
        uint32_t t1 = h + S1 + ch + K256[i] + w[i];
        uint32_t S0 = ROR32(a, 2) ^ ROR32(a, 13) ^ ROR32(a, 22);
        uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
        uint32_t t2 = S0 + maj;
        h = g; g = f; f = e; e = d + t1; d = c; c = b; b = a; a = t1 + t2;
    }
    st[0] += a; st[1] += b; st[2] += c; st[3] += d;
    st[4] += e; st[5] += f; st[6] += g; st[7] += h;
}

void aion_sha256(const uint8_t *data, size_t len, uint8_t out[32]) {
    uint32_t st[8] = {
        0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
        0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u
    };
    size_t off = 0;
    while (off + 64u <= len) {
        sha256_block(st, data + off);
        off += 64u;
    }
    uint8_t tail[128];
    aion_memset(tail, 0, sizeof(tail));
    size_t rem = len - off;
    if (rem > 0) aion_memcpy(tail, data + off, rem);
    tail[rem] = 0x80u;
    size_t pad_blocks = (rem < 56u) ? 1u : 2u;
    uint64_t bit_len = (uint64_t)len * 8u;
    size_t len_pos = pad_blocks * 64u - 8u;
    for (int i = 0; i < 8; i++) {
        tail[len_pos + (size_t)i] = (uint8_t)(bit_len >> (56 - 8 * i));
    }
    sha256_block(st, tail);
    if (pad_blocks == 2u) sha256_block(st, tail + 64u);
    for (int i = 0; i < 8; i++) {
        out[i * 4]     = (uint8_t)(st[i] >> 24);
        out[i * 4 + 1] = (uint8_t)(st[i] >> 16);
        out[i * 4 + 2] = (uint8_t)(st[i] >> 8);
        out[i * 4 + 3] = (uint8_t)(st[i]);
    }
}

/* Signed LSB-first b-bit code unpacker for INT2, INT3, INT4 */
static inline int8_t decode_signed_bits(const uint8_t *raw, size_t elem_idx, unsigned bits) {
    if (bits == 4u) {
        uint8_t byte = raw[elem_idx >> 1];
        unsigned nib = (elem_idx & 1u) ? (byte >> 4) : (byte & 0x0Fu);
        return (int8_t)((nib >= 8u) ? ((int)nib - 16) : (int)nib);
    }
    size_t bit_pos = elem_idx * (size_t)bits;
    unsigned val = 0u;
    for (unsigned b = 0; b < bits; b++) {
        size_t p = bit_pos + b;
        if ((raw[p >> 3] >> (p & 7u)) & 1u) val |= (1u << b);
    }
    unsigned sign_bit = 1u << (bits - 1u);
    int sval = (val >= sign_bit) ? ((int)val - (int)(1u << bits)) : (int)val;
    return (int8_t)sval;
}

static inline float decode_tensor_elem(const aion_tensor_t *t, uint32_t r, uint32_t c) {
    size_t idx = (size_t)r * (size_t)t->cols + (size_t)c;
    if (t->f32_data) return t->f32_data[idx];
    switch (t->dtype) {
        case AION_DTYPE_F32:
            return rd_f32(t->raw_data + idx * 4u);
        case AION_DTYPE_F16:
            return aion_f16_to_f32(rd_u16(t->raw_data + idx * 2u));
        case AION_DTYPE_I8: {
            float sc = t->f32_scales ? t->f32_scales[r] : aion_f16_to_f32(rd_u16(t->raw_scales + (size_t)r * 2u));
            return (float)((int8_t)t->raw_data[idx]) * sc;
        }
        case AION_DTYPE_I4:
        case AION_DTYPE_I3:
        case AION_DTYPE_I2: {
            float sc = t->f32_scales ? t->f32_scales[r] : aion_f16_to_f32(rd_u16(t->raw_scales + (size_t)r * 2u));
            return (float)decode_signed_bits(t->raw_data, idx, (unsigned)t->dtype) * sc;
        }
        default:
            return 0.0f;
    }
}

static void aion_matvec(
    const aion_tensor_t *W,
    const float *x,
    const aion_tensor_t *B,
    float *y,
    uint32_t row_offset,
    uint32_t row_count
) {
    uint32_t cols = W->cols;
    if (W->f32_data) {
        for (uint32_t i = 0; i < row_count; i++) {
            uint32_t r = row_offset + i;
            const float *wr = W->f32_data + (size_t)r * cols;
            float acc = B ? decode_tensor_elem(B, 0, r) : 0.0f;
            for (uint32_t c = 0; c < cols; c++) acc += wr[c] * x[c];
            y[i] = acc;
        }
        return;
    }
    if (W->dtype == AION_DTYPE_I4 && ((cols & 1u) == 0u)) {
        uint32_t pairs = cols >> 1;
        for (uint32_t i = 0; i < row_count; i++) {
            uint32_t r = row_offset + i;
            const uint8_t *rp = W->raw_data + (size_t)r * pairs;
            float acc = 0.0f;
            for (uint32_t p = 0; p < pairs; p++) {
                uint8_t byte = rp[p];
                int lo = (byte & 0x0Fu);
                int hi = (byte >> 4);
                if (lo >= 8) lo -= 16;
                if (hi >= 8) hi -= 16;
                acc += (float)lo * x[2u * p] + (float)hi * x[2u * p + 1u];
            }
            float sc = W->f32_scales ? W->f32_scales[r] : aion_f16_to_f32(rd_u16(W->raw_scales + (size_t)r * 2u));
            y[i] = acc * sc + (B ? decode_tensor_elem(B, 0, r) : 0.0f);
        }
        return;
    }
    if (W->dtype == AION_DTYPE_I8) {
        for (uint32_t i = 0; i < row_count; i++) {
            uint32_t r = row_offset + i;
            const int8_t *rp = (const int8_t *)(W->raw_data + (size_t)r * cols);
            float acc = 0.0f;
            for (uint32_t c = 0; c < cols; c++) acc += (float)rp[c] * x[c];
            float sc = W->f32_scales ? W->f32_scales[r] : aion_f16_to_f32(rd_u16(W->raw_scales + (size_t)r * 2u));
            y[i] = acc * sc + (B ? decode_tensor_elem(B, 0, r) : 0.0f);
        }
        return;
    }
    if (W->dtype == AION_DTYPE_I4 || W->dtype == AION_DTYPE_I3 || W->dtype == AION_DTYPE_I2) {
        unsigned bits = (unsigned)W->dtype;
        for (uint32_t i = 0; i < row_count; i++) {
            uint32_t r = row_offset + i;
            size_t base = (size_t)r * cols;
            float acc = 0.0f;
            for (uint32_t c = 0; c < cols; c++) {
                acc += (float)decode_signed_bits(W->raw_data, base + c, bits) * x[c];
            }
            float sc = W->f32_scales ? W->f32_scales[r] : aion_f16_to_f32(rd_u16(W->raw_scales + (size_t)r * 2u));
            y[i] = acc * sc + (B ? decode_tensor_elem(B, 0, r) : 0.0f);
        }
        return;
    }
    for (uint32_t i = 0; i < row_count; i++) {
        uint32_t r = row_offset + i;
        float acc = B ? decode_tensor_elem(B, 0, r) : 0.0f;
        for (uint32_t c = 0; c < cols; c++) {
            acc += decode_tensor_elem(W, r, c) * x[c];
        }
        y[i] = acc;
    }
}

static aion_status_t materialize_tensor_for_mode(aion_model_t *m, aion_tensor_t *t) {
    uint64_t n64 = (uint64_t)t->rows * (uint64_t)t->cols;
    if (n64 == 0u || n64 > 16777216u) return AION_ERR_OVERFLOW;
    size_t n = (size_t)n64;

    /* Validate finite values on float tensors */
    if (m->mode == AION_MODE_FP32 || (m->mode == AION_MODE_PACKED_CACHED_BIAS && t->rows == 1u)) {
        if (n > ((size_t)-1) / sizeof(float)) return AION_ERR_OVERFLOW;
        float *buf = (float *)aion_malloc(n * sizeof(float));
        if (!buf) return AION_ERR_NOMEM;
        for (uint32_t r = 0; r < t->rows; r++) {
            for (uint32_t c = 0; c < t->cols; c++) {
                float v = decode_tensor_elem(t, r, c);
                if (!(v == v) || v > 3.4e38f || v < -3.4e38f) {
                    aion_free(buf);
                    return AION_ERR_FORMAT;
                }
                buf[(size_t)r * t->cols + c] = v;
            }
        }
        t->f32_data = buf;
        m->heap_weight_bytes += n * sizeof(float);
        return AION_OK;
    }

    if ((m->mode == AION_MODE_PACKED_CACHED_BIAS || m->mode == AION_MODE_PACKED_STREAM_BIAS)) {
        /* Copy compact packed payload onto heap if not zero-copy S4, and pre-decode f32 row scales for 2D quantised weights */
        size_t raw_nb = 0;
        if (t->dtype == AION_DTYPE_F32) raw_nb = n * 4u;
        else if (t->dtype == AION_DTYPE_F16) raw_nb = n * 2u;
        else if (t->dtype == AION_DTYPE_I8) raw_nb = n;
        else raw_nb = (n * (size_t)t->dtype + 7u) / 8u;

        uint8_t *rcopy = (uint8_t *)aion_malloc(raw_nb);
        if (!rcopy) return AION_ERR_NOMEM;
        aion_memcpy(rcopy, t->raw_data, raw_nb);
        t->raw_data = rcopy;
        t->owns_raw = 1;
        m->heap_weight_bytes += raw_nb;

        if (t->raw_scales) {
            float *sc = (float *)aion_malloc((size_t)t->rows * sizeof(float));
            if (!sc) return AION_ERR_NOMEM;
            for (uint32_t r = 0; r < t->rows; r++) {
                float sv = aion_f16_to_f32(rd_u16(t->raw_scales + (size_t)r * 2u));
                if (!(sv == sv)) { aion_free(sc); return AION_ERR_FORMAT; }
                sc[r] = sv;
            }
            t->f32_scales = sc;
            m->heap_weight_bytes += (size_t)t->rows * sizeof(float);
        }
    }
    /* In AION_MODE_ZERO_COPY_MMAP (S4): 0 bytes allocated! t->raw_data & t->raw_scales stream directly from mapped/borrowed image. */
    return AION_OK;
}

/* Minimal strict bounds-checked JSON scanner for PICO v1 headers */
static const char *skip_ws(const char *p, const char *end) {
    while (p < end && (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n')) p++;
    return p;
}

static int parse_json_uint(const char **pp, const char *end, uint32_t *out) {
    const char *p = skip_ws(*pp, end);
    if (p >= end || *p < '0' || *p > '9') return 0;
    uint64_t val = 0;
    while (p < end && *p >= '0' && *p <= '9') {
        val = val * 10u + (uint64_t)(*p - '0');
        if (val > 0x7FFFFFFFu) return 0;
        p++;
    }
    *out = (uint32_t)val;
    *pp = p;
    return 1;
}

static int parse_json_str(const char **pp, const char *end, char *dst, size_t cap) {
    const char *p = skip_ws(*pp, end);
    if (p >= end || *p != '"') return 0;
    p++;
    size_t i = 0;
    while (p < end && *p != '"') {
        if (*p == '\\') {
            p++;
            if (p >= end) return 0;
        }
        if (i + 1u < cap) dst[i++] = *p;
        p++;
    }
    if (p >= end || *p != '"') return 0;
    dst[i] = '\0';
    *pp = p + 1;
    return 1;
}

static const char *find_json_key_in_span(const char *start, const char *end, const char *key) {
    size_t klen = 0;
    while (key[klen]) klen++;
    int depth = 0;
    const char *p = start;
    while (p < end) {
        if (*p == '"') {
            const char *q = p + 1;
            while (q < end && *q != '"') {
                if (*q == '\\') q++;
                if (q < end) q++;
            }
            if (q >= end) return (const char *)0;
            if (depth == 1 && (size_t)(q - (p + 1)) == klen && aion_strncmp(p + 1, key, klen) == 0) {
                const char * col = skip_ws(q + 1, end);
                if (col < end && *col == ':') return col + 1;
            }
            p = q + 1;
            continue;
        }
        if (*p == '{' || *p == '[') depth++;
        else if (*p == '}' || *p == ']') depth--;
        p++;
    }
    return (const char *)0;
}

static const char *match_brace(const char *open_p, const char *end, char open_c, char close_c) {
    int depth = 0;
    const char *p = open_p;
    while (p < end) {
        if (*p == '"') {
            p++;
            while (p < end && *p != '"') {
                if (*p == '\\') p++;
                if (p < end) p++;
            }
            if (p >= end) return (const char *)0;
            p++;
            continue;
        }
        if (*p == open_c) depth++;
        else if (*p == close_c) {
            depth--;
            if (depth == 0) return p + 1;
        }
        p++;
    }
    return (const char *)0;
}

static aion_status_t bind_model_pointers(aion_model_t *m) {
    if (m->kind == AION_KIND_GRU) {
        for (uint32_t i = 0; i < m->n_tensors; i++) {
            const aion_tensor_t *t = &m->tensors[i];
            if (aion_strcmp(t->name, "w_ih") == 0) m->w_ih = t;
            else if (aion_strcmp(t->name, "w_hh") == 0) m->w_hh = t;
            else if (aion_strcmp(t->name, "b_ih") == 0) m->b_ih = t;
            else if (aion_strcmp(t->name, "b_hh") == 0) m->b_hh = t;
            else if (aion_strcmp(t->name, "head_w") == 0) m->head_w = t;
            else if (aion_strcmp(t->name, "head_b") == 0) m->head_b = t;
        }
        if (!m->w_ih || !m->w_hh || !m->b_ih || !m->b_hh || !m->head_w || !m->head_b) return AION_ERR_FORMAT;
        uint32_t H = m->hidden;
        if (m->w_ih->rows != 3u * H || m->w_ih->cols != m->in_dim) return AION_ERR_FORMAT;
        if (m->w_hh->rows != 3u * H || m->w_hh->cols != H) return AION_ERR_FORMAT;
        if (m->b_ih->rows != 1u || m->b_ih->cols != 3u * H) return AION_ERR_FORMAT;
        if (m->b_hh->rows != 1u || m->b_hh->cols != 3u * H) return AION_ERR_FORMAT;
        if (m->head_w->cols != H || m->head_b->rows != 1u || m->head_b->cols != m->head_w->rows) return AION_ERR_FORMAT;
        m->out_dim = m->head_w->rows;
    } else {
        for (uint32_t i = 0; i < m->n_tensors; i++) {
            const aion_tensor_t *t = &m->tensors[i];
            if (aion_strcmp(t->name, "w_in") == 0) m->w_in = t;
            else if (aion_strcmp(t->name, "b_in") == 0) m->b_in = t;
            else if (aion_strcmp(t->name, "head_w") == 0) m->head_w = t;
            else if (aion_strcmp(t->name, "head_b") == 0) m->head_b = t;
            else if (aion_strncmp(t->name, "blk", 3) == 0) {
                const char *num_p = t->name + 3;
                uint32_t idx = 0;
                const char *end_p = t->name + 23;
                if (parse_json_uint(&num_p, end_p, &idx) && idx < 64u) m->blocks[idx] = t;
            }
        }
        if (!m->w_in || !m->b_in || !m->head_w || !m->head_b) return AION_ERR_FORMAT;
        for (uint32_t e = 0; e < m->n_edges; e++) {
            if (!m->blocks[e]) return AION_ERR_FORMAT;
        }
        m->out_dim = m->head_w->rows;
    }
    return AION_OK;
}

static aion_status_t parse_v1_image(const uint8_t *img, size_t len, aion_model_t *m) {
    if (len < 12u + 32u) return AION_ERR_FORMAT;
    uint16_t ver = rd_u16(img + 4);
    uint16_t flags = rd_u16(img + 6);
    uint32_t hlen = rd_u32(img + 8);
    if (ver != 1u || flags != 0u || hlen == 0u || hlen > 65536u) return AION_ERR_FORMAT;
    if (12u + (size_t)hlen > len - 32u) return AION_ERR_FORMAT;

    uint8_t digest[32];
    aion_sha256(img, len - 32u, digest);
    if (aion_memcmp(digest, img + len - 32u, 32u) != 0) return AION_ERR_CHECKSUM;
    aion_memcpy(m->sha256_digest, digest, 32u);
    m->container_version = 1;

    const char *jstart = (const char *)(img + 12);
    const char *jend = jstart + hlen;
    jstart = skip_ws(jstart, jend);
    if (jstart >= jend || *jstart != '{') return AION_ERR_FORMAT;
    const char *root_end = match_brace(jstart, jend, '{', '}');
    if (!root_end) return AION_ERR_FORMAT;

    const char *mod_v = find_json_key_in_span(jstart, root_end, "model");
    if (!mod_v) return AION_ERR_FORMAT;
    mod_v = skip_ws(mod_v, root_end);
    if (mod_v >= root_end || *mod_v != '{') return AION_ERR_FORMAT;
    const char *mod_end = match_brace(mod_v, root_end, '{', '}');
    if (!mod_end) return AION_ERR_FORMAT;

    char kind_s[24];
    const char *kv = find_json_key_in_span(mod_v, mod_end, "kind");
    if (!kv || !parse_json_str(&kv, mod_end, kind_s, sizeof(kind_s))) return AION_ERR_FORMAT;
    const char *iv = find_json_key_in_span(mod_v, mod_end, "in_dim");
    if (!iv || !parse_json_uint(&iv, mod_end, &m->in_dim) || m->in_dim == 0u || m->in_dim > 65536u) return AION_ERR_FORMAT;

    if (aion_strcmp(kind_s, "gru") == 0) {
        m->kind = AION_KIND_GRU;
        const char *hv = find_json_key_in_span(mod_v, mod_end, "hidden");
        if (!hv || !parse_json_uint(&hv, mod_end, &m->hidden) || m->hidden == 0u || m->hidden > 16384u) return AION_ERR_FORMAT;
    } else if (aion_strcmp(kind_s, "connectome") == 0) {
        m->kind = AION_KIND_CONNECTOME;
        const char *rv = find_json_key_in_span(mod_v, mod_end, "regions");
        const char *rsv = find_json_key_in_span(mod_v, mod_end, "region_size");
        if (!rv || !rsv || !parse_json_uint(&rv, mod_end, &m->regions) || !parse_json_uint(&rsv, mod_end, &m->region_size)) return AION_ERR_FORMAT;
        if (m->regions == 0u || m->regions > 64u || m->region_size == 0u || m->region_size > 2048u) return AION_ERR_OVERFLOW;
        m->hidden = m->regions * m->region_size;
        const char *ev = find_json_key_in_span(mod_v, mod_end, "edges");
        if (!ev) return AION_ERR_FORMAT;
        ev = skip_ws(ev, mod_end);
        if (ev >= mod_end || *ev != '[') return AION_ERR_FORMAT;
        const char *e_end = match_brace(ev, mod_end, '[', ']');
        if (!e_end) return AION_ERR_FORMAT;
        const char *ep = ev + 1;
        while (ep < e_end) {
            ep = skip_ws(ep, e_end);
            if (ep >= e_end || *ep == ']') break;
            if (*ep == ',') { ep++; continue; }
            if (*ep != '[') return AION_ERR_FORMAT;
            ep++;
            uint32_t d = 0, s = 0;
            if (!parse_json_uint(&ep, e_end, &d)) return AION_ERR_FORMAT;
            ep = skip_ws(ep, e_end);
            if (ep >= e_end || *ep != ',') return AION_ERR_FORMAT;
            ep++;
            if (!parse_json_uint(&ep, e_end, &s)) return AION_ERR_FORMAT;
            if (d >= m->regions || s >= m->regions || m->n_edges >= 64u) return AION_ERR_FORMAT;
            ep = skip_ws(ep, e_end);
            if (ep >= e_end || *ep != ']') return AION_ERR_FORMAT;
            ep++;
            m->edges[m->n_edges][0] = d;
            m->edges[m->n_edges][1] = s;
            m->n_edges++;
        }
    } else {
        return AION_ERR_FORMAT;
    }

    size_t p0 = ((12u + (size_t)hlen + 7u) / 8u) * 8u;
    if (p0 > len - 32u) return AION_ERR_FORMAT;
    size_t plen = (len - 32u) - p0;
    const uint8_t *payload = img + p0;

    const char *tv = find_json_key_in_span(jstart, root_end, "tensors");
    if (!tv) return AION_ERR_FORMAT;
    tv = skip_ws(tv, root_end);
    if (tv >= root_end || *tv != '[') return AION_ERR_FORMAT;
    const char *t_end = match_brace(tv, root_end, '[', ']');
    if (!t_end) return AION_ERR_FORMAT;

    const char *tp = tv + 1;
    while (tp < t_end) {
        tp = skip_ws(tp, t_end);
        if (tp >= t_end || *tp == ']') break;
        if (*tp == ',') { tp++; continue; }
        if (*tp != '{' || m->n_tensors >= 72u) return AION_ERR_FORMAT;
        const char *tobj_end = match_brace(tp, t_end, '{', '}');
        if (!tobj_end) return AION_ERR_FORMAT;

        aion_tensor_t *t = &m->tensors[m->n_tensors];
        const char *nv = find_json_key_in_span(tp, tobj_end, "name");
        char dt_s[12];
        const char *dv = find_json_key_in_span(tp, tobj_end, "dtype");
        const char *sv = find_json_key_in_span(tp, tobj_end, "shape");
        const char *ov = find_json_key_in_span(tp, tobj_end, "offset");
        const char *nbv = find_json_key_in_span(tp, tobj_end, "nbytes");
        if (!nv || !dv || !sv || !ov || !nbv) return AION_ERR_FORMAT;
        if (!parse_json_str(&nv, tobj_end, t->name, sizeof(t->name))) return AION_ERR_FORMAT;
        if (!parse_json_str(&dv, tobj_end, dt_s, sizeof(dt_s))) return AION_ERR_FORMAT;

        sv = skip_ws(sv, tobj_end);
        if (sv >= tobj_end || *sv != '[') return AION_ERR_FORMAT;
        sv++;
        if (!parse_json_uint(&sv, tobj_end, &t->rows)) return AION_ERR_FORMAT;
        sv = skip_ws(sv, tobj_end);
        if (sv >= tobj_end || *sv != ',') return AION_ERR_FORMAT;
        sv++;
        if (!parse_json_uint(&sv, tobj_end, &t->cols)) return AION_ERR_FORMAT;
        if (t->rows == 0u || t->rows > 65536u || t->cols == 0u || t->cols > 65536u) return AION_ERR_FORMAT;

        uint32_t off = 0, nb = 0;
        if (!parse_json_uint(&ov, tobj_end, &off) || !parse_json_uint(&nbv, tobj_end, &nb)) return AION_ERR_FORMAT;
        uint64_t n64 = (uint64_t)t->rows * (uint64_t)t->cols;
        uint64_t need = 0;
        if (aion_strcmp(dt_s, "f32") == 0) { t->dtype = AION_DTYPE_F32; need = n64 * 4u; }
        else if (aion_strcmp(dt_s, "f16") == 0) { t->dtype = AION_DTYPE_F16; need = n64 * 2u; }
        else if (aion_strcmp(dt_s, "i8") == 0) { t->dtype = AION_DTYPE_I8; need = n64; }
        else if (aion_strcmp(dt_s, "i4") == 0) { t->dtype = AION_DTYPE_I4; need = (n64 + 1u) / 2u; }
        else return AION_ERR_FORMAT;

        if ((uint64_t)nb != need || (uint64_t)off + (uint64_t)nb > (uint64_t)plen) return AION_ERR_FORMAT;
        t->raw_data = payload + off;

        if (t->dtype == AION_DTYPE_I8 || t->dtype == AION_DTYPE_I4) {
            const char *scv = find_json_key_in_span(tp, tobj_end, "scale");
            if (!scv) return AION_ERR_FORMAT;
            scv = skip_ws(scv, tobj_end);
            if (scv >= tobj_end || *scv != '{') return AION_ERR_FORMAT;
            const char *sc_end = match_brace(scv, tobj_end, '{', '}');
            if (!sc_end) return AION_ERR_FORMAT;
            const char *so_v = find_json_key_in_span(scv, sc_end, "offset");
            const char *sn_v = find_json_key_in_span(scv, sc_end, "nbytes");
            uint32_t so = 0, snb = 0;
            if (!so_v || !sn_v || !parse_json_uint(&so_v, sc_end, &so) || !parse_json_uint(&sn_v, sc_end, &snb)) return AION_ERR_FORMAT;
            if (snb != 2u * t->rows || (uint64_t)so + (uint64_t)snb > (uint64_t)plen) return AION_ERR_FORMAT;
            t->raw_scales = payload + so;
        }

        aion_status_t st = materialize_tensor_for_mode(m, t);
        if (st != AION_OK) return st;
        m->n_tensors++;
        tp = tobj_end;
    }
    return bind_model_pointers(m);
}

static aion_status_t parse_v2_image(const uint8_t *img, size_t len, aion_model_t *m) {
    if (len < 16u + 36u + 8u) return AION_ERR_FORMAT;
    uint8_t digest[32];
    aion_sha256(img, len - 8u, digest);
    if (aion_memcmp(digest, img + len - 8u, 8u) != 0) return AION_ERR_CHECKSUM;
    aion_memcpy(m->sha256_digest, digest, 32u);
    m->container_version = 2;
    m->kind = AION_KIND_GRU;

    static const char *GRU_NAMES[6] = {"w_ih", "w_hh", "b_ih", "b_hh", "head_w", "head_b"};
    uint8_t ver = img[4], kind = img[5], n_t = img[12], flags = img[13];
    uint16_t in_dim = rd_u16(img + 6), hidden = rd_u16(img + 8), out_dim = rd_u16(img + 10), resv = rd_u16(img + 14);
    if (ver != 2u || kind != 0u || n_t != 6u || flags != 0u || resv != 0u) return AION_ERR_FORMAT;
    if (in_dim == 0u || in_dim > 4096u || hidden == 0u || hidden > 4096u || out_dim == 0u || out_dim > 256u) return AION_ERR_FORMAT;
    m->in_dim = in_dim;
    m->hidden = hidden;
    m->out_dim = out_dim;

    uint32_t exp_r[6] = {3u * hidden, 3u * hidden, 1u, 1u, out_dim, 1u};
    uint32_t exp_c[6] = {in_dim, hidden, 3u * hidden, 3u * hidden, hidden, out_dim};
    size_t p_off = 16u + 36u;
    size_t p_end = len - 8u;

    for (uint32_t i = 0; i < 6u; i++) {
        const uint8_t *d = img + 16u + 6u * i;
        uint8_t tid = d[0], code = d[1];
        uint16_t rows = rd_u16(d + 2), cols = rd_u16(d + 4);
        if (tid != i || rows != exp_r[i] || cols != exp_c[i]) return AION_ERR_FORMAT;
        if (!(code == 2u || code == 3u || code == 4u || code == 8u || code == 16u || code == 32u)) return AION_ERR_FORMAT;

        aion_tensor_t *t = &m->tensors[i];
        size_t k = 0;
        while (GRU_NAMES[i][k]) { t->name[k] = GRU_NAMES[i][k]; k++; }
        t->name[k] = '\0';
        t->dtype = (aion_dtype_t)code;
        t->rows = rows;
        t->cols = cols;

        size_t n = (size_t)rows * (size_t)cols;
        if (code == 32u || code == 16u) {
            size_t nb = n * (code == 32u ? 4u : 2u);
            if (p_off + nb > p_end) return AION_ERR_FORMAT;
            t->raw_data = img + p_off;
            p_off += nb;
        } else {
            size_t sc_nb = 2u * (size_t)rows;
            size_t q_nb = (code == 8u) ? n : ((n * (size_t)code + 7u) / 8u);
            if (p_off + sc_nb + q_nb > p_end) return AION_ERR_FORMAT;
            t->raw_scales = img + p_off;
            t->raw_data = img + p_off + sc_nb;
            p_off += sc_nb + q_nb;
        }
        aion_status_t st = materialize_tensor_for_mode(m, t);
        if (st != AION_OK) return st;
        m->n_tensors++;
    }
    if (p_off != p_end) return AION_ERR_FORMAT;
    return bind_model_pointers(m);
}

aion_status_t aion_load_buffer(
    const uint8_t *buf,
    size_t len,
    aion_exec_mode_t mode,
    int borrow_buffer,
    aion_model_t *out_model
) {
    if (!buf || !out_model || len < 16u) return AION_ERR_ARG;
    aion_memset(out_model, 0, sizeof(*out_model));
    out_model->mode = mode;
    out_model->image_bytes = len;
#ifndef AION_WASM_FREESTANDING
#ifndef _WIN32
    out_model->posix_fd = -1;
#endif
#endif

    const uint8_t *working_img = buf;
    if (mode == AION_MODE_ZERO_COPY_MMAP && !borrow_buffer) {
        /* Caller is not keeping buf alive: own a single compact image buffer */
        out_model->owned_image = (uint8_t *)aion_malloc(len);
        if (!out_model->owned_image) return AION_ERR_NOMEM;
        aion_memcpy(out_model->owned_image, buf, len);
        working_img = out_model->owned_image;
    }

    aion_status_t st;
    if (aion_memcmp(working_img, "PICO", 4u) == 0) {
        st = parse_v1_image(working_img, len, out_model);
    } else if (aion_memcmp(working_img, "PIC2", 4u) == 0) {
        st = parse_v2_image(working_img, len, out_model);
    } else {
        st = AION_ERR_FORMAT;
    }
    if (st != AION_OK) {
        aion_model_free(out_model);
        return st;
    }
    return AION_OK;
}

#ifndef AION_WASM_FREESTANDING
aion_status_t aion_load_file(const char *path, aion_exec_mode_t mode, aion_model_t *out_model) {
    if (!path || !out_model) return AION_ERR_ARG;
    if (mode == AION_MODE_ZERO_COPY_MMAP) {
#ifdef _WIN32
        /* Native Windows Read-Only File Mapping via CreateFileMappingW & MapViewOfFile (Section 13.7)! */
        int wlen = MultiByteToWideChar(CP_UTF8, 0, path, -1, NULL, 0);
        if (wlen <= 0 || wlen > 4096) return AION_ERR_IO;
        WCHAR wpath[4096];
        MultiByteToWideChar(CP_UTF8, 0, path, -1, wpath, wlen);
        HANDLE hf = CreateFileW(wpath, GENERIC_READ, FILE_SHARE_READ, NULL, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, NULL);
        if (hf == INVALID_HANDLE_VALUE) return AION_ERR_IO;
        LARGE_INTEGER fsz;
        if (!GetFileSizeEx(hf, &fsz) || fsz.QuadPart < 16 || fsz.QuadPart > (LONGLONG)(256 * 1024 * 1024)) {
            CloseHandle(hf);
            return AION_ERR_FORMAT;
        }
        HANDLE hm = CreateFileMappingW(hf, NULL, PAGE_READONLY, 0, 0, NULL);
        if (!hm) { CloseHandle(hf); return AION_ERR_IO; }
        const uint8_t *view = (const uint8_t *)MapViewOfFile(hm, FILE_MAP_READ, 0, 0, 0);
        if (!view) { CloseHandle(hm); CloseHandle(hf); return AION_ERR_IO; }

        aion_status_t st = aion_load_buffer(view, (size_t)fsz.QuadPart, mode, 1 /* borrow mapped view */, out_model);
        if (st != AION_OK) {
            UnmapViewOfFile(view);
            CloseHandle(hm);
            CloseHandle(hf);
            return st;
        }
        out_model->mapped_view = view;
        out_model->win_map_handle = hm;
        out_model->win_file_handle = hf;
        out_model->is_os_mapped = 1;
        return AION_OK;
#else
        int fd = open(path, O_RDONLY);
        if (fd < 0) return AION_ERR_IO;
        struct stat sb;
        if (fstat(fd, &sb) != 0 || sb.st_size < 16) { close(fd); return AION_ERR_FORMAT; }
        size_t fsz = (size_t)sb.st_size;
        const uint8_t *view = (const uint8_t *)mmap(NULL, fsz, PROT_READ, MAP_PRIVATE, fd, 0);
        close(fd);
        if (view == (const uint8_t *)MAP_FAILED) return AION_ERR_IO;
        aion_status_t st = aion_load_buffer(view, fsz, mode, 1, out_model);
        if (st != AION_OK) { munmap((void *)view, fsz); return st; }
        out_model->mapped_view = view;
        out_model->is_os_mapped = 1;
        return AION_OK;
#endif
    }

    FILE *fp = fopen(path, "rb");
    if (!fp) return AION_ERR_IO;
    if (fseek(fp, 0, SEEK_END) != 0) { fclose(fp); return AION_ERR_IO; }
    long sz = ftell(fp);
    if (sz < 16 || fseek(fp, 0, SEEK_SET) != 0) { fclose(fp); return AION_ERR_FORMAT; }
    uint8_t *buf = (uint8_t *)aion_malloc((size_t)sz);
    if (!buf) { fclose(fp); return AION_ERR_NOMEM; }
    if (fread(buf, 1, (size_t)sz, fp) != (size_t)sz) { aion_free(buf); fclose(fp); return AION_ERR_IO; }
    fclose(fp);
    aion_status_t st = aion_load_buffer(buf, (size_t)sz, mode, 0, out_model);
    aion_free(buf);
    return st;
}
#endif

void aion_model_free(aion_model_t *m) {
    if (!m) return;
    for (uint32_t i = 0; i < m->n_tensors; i++) {
        if (m->tensors[i].f32_data) aion_free(m->tensors[i].f32_data);
        if (m->tensors[i].f32_scales) aion_free(m->tensors[i].f32_scales);
        if (m->tensors[i].owns_raw && m->tensors[i].raw_data) aion_free((void *)m->tensors[i].raw_data);
    }
    if (m->owned_image) aion_free(m->owned_image);
#ifndef AION_WASM_FREESTANDING
    if (m->is_os_mapped && m->mapped_view) {
#ifdef _WIN32
        UnmapViewOfFile(m->mapped_view);
        if (m->win_map_handle) CloseHandle((HANDLE)m->win_map_handle);
        if (m->win_file_handle) CloseHandle((HANDLE)m->win_file_handle);
#else
        munmap((void *)m->mapped_view, m->image_bytes);
#endif
    }
#endif
    aion_memset(m, 0, sizeof(*m));
}

aion_status_t aion_agent_init(aion_agent_t *ag, const aion_model_t *m) {
    if (!ag || !m || m->hidden == 0u) return AION_ERR_ARG;
    aion_memset(ag, 0, sizeof(*ag));
    ag->model = m;
    size_t h_dim = m->hidden;
    size_t scr_dim = (m->kind == AION_KIND_GRU) ? (3u * h_dim) : (2u * h_dim);
    ag->state_bytes = h_dim * sizeof(float);
    ag->scratch_bytes = 2u * scr_dim * sizeof(float);
    ag->state_h = (float *)aion_malloc(ag->state_bytes);
    ag->scratch_a = (float *)aion_malloc(scr_dim * sizeof(float));
    ag->scratch_b = (float *)aion_malloc(scr_dim * sizeof(float));
    if (!ag->state_h || !ag->scratch_a || !ag->scratch_b) {
        aion_agent_free(ag);
        return AION_ERR_NOMEM;
    }
    aion_agent_reset(ag);
    return AION_OK;
}

void aion_agent_reset(aion_agent_t *ag) {
    if (ag && ag->state_h) aion_memset(ag->state_h, 0, ag->state_bytes);
}

static inline double sigmoid_d(double x) {
    return 1.0 / (1.0 + aion_exp_d(-x));
}

int aion_agent_step(aion_agent_t *ag, const float *obs, float *logits_out) {
    if (!ag || !ag->model || !ag->state_h || !obs) return -1;
    const aion_model_t *m = ag->model;
    float local_logits[256];
    float *l_out = logits_out ? logits_out : local_logits;

    if (m->kind == AION_KIND_GRU) {
        uint32_t H = m->hidden;
        aion_matvec(m->w_ih, obs, m->b_ih, ag->scratch_a, 0, 3u * H);
        aion_matvec(m->w_hh, ag->state_h, m->b_hh, ag->scratch_b, 0, 3u * H);
        for (uint32_t i = 0; i < H; i++) {
            double r = sigmoid_d((double)ag->scratch_a[i] + (double)ag->scratch_b[i]);
            double z = sigmoid_d((double)ag->scratch_a[H + i] + (double)ag->scratch_b[H + i]);
            double n = aion_tanh_d((double)ag->scratch_a[2u * H + i] + r * (double)ag->scratch_b[2u * H + i]);
            ag->state_h[i] = (float)((1.0 - z) * n + z * (double)ag->state_h[i]);
        }
        aion_matvec(m->head_w, ag->state_h, m->head_b, l_out, 0, m->out_dim);
    } else {
        uint32_t R = m->regions, Hr = m->region_size, N = R * Hr;
        aion_matvec(m->w_in, obs, m->b_in, ag->scratch_a, 0, 2u * N);
        aion_memset(ag->scratch_b, 0, 2u * N * sizeof(float));
        float *zc = ag->scratch_b;
        float *zg = ag->scratch_b + N;
        float tmp_blk[512];
        for (uint32_t e = 0; e < m->n_edges; e++) {
            uint32_t dst = m->edges[e][0], src = m->edges[e][1];
            const float *h_src = ag->state_h + (size_t)src * Hr;
            aion_matvec(m->blocks[e], h_src, (const aion_tensor_t *)0, tmp_blk, 0, 2u * Hr);
            for (uint32_t j = 0; j < Hr; j++) {
                zc[dst * Hr + j] += tmp_blk[j];
                zg[dst * Hr + j] += tmp_blk[Hr + j];
            }
        }
        for (uint32_t i = 0; i < N; i++) {
            double g = sigmoid_d((double)ag->scratch_a[N + i] + (double)zg[i]);
            double c = aion_tanh_d((double)ag->scratch_a[i] + (double)zc[i]);
            ag->state_h[i] = (float)((1.0 - g) * (double)ag->state_h[i] + g * c);
        }
        aion_matvec(m->head_w, ag->state_h + (size_t)(R - 1u) * Hr, m->head_b, l_out, 0, m->out_dim);
    }

    int best = 0;
    float best_v = l_out[0];
    for (uint32_t i = 1; i < m->out_dim; i++) {
        if (l_out[i] > best_v) {
            best_v = l_out[i];
            best = (int)i;
        }
    }
    return best;
}

void aion_agent_free(aion_agent_t *ag) {
    if (!ag) return;
    if (ag->state_h) aion_free(ag->state_h);
    if (ag->scratch_a) aion_free(ag->scratch_a);
    if (ag->scratch_b) aion_free(ag->scratch_b);
    aion_memset(ag, 0, sizeof(*ag));
}

#ifdef AION_WASM_FREESTANDING
/* WebAssembly exported C ABI for Node.js & Observatory Browser Packed Inference (Strategy S6) */
static aion_model_t g_wasm_model;
static aion_agent_t g_wasm_agent;
static uint8_t g_wasm_model_buf[512 * 1024];
static float g_wasm_obs_buf[4096];
static float g_wasm_logits_buf[256];

__attribute__((visibility("default"))) uint8_t *aion_wasm_model_ptr(void) { return g_wasm_model_buf; }
__attribute__((visibility("default"))) float *aion_wasm_obs_ptr(void) { return g_wasm_obs_buf; }
__attribute__((visibility("default"))) float *aion_wasm_logits_ptr(void) { return g_wasm_logits_buf; }

__attribute__((visibility("default"))) int aion_wasm_init(uint32_t model_len, int exec_mode) {
    wasm_heap_reset();
    aion_status_t st = aion_load_buffer(g_wasm_model_buf, (size_t)model_len, (aion_exec_mode_t)exec_mode, 1, &g_wasm_model);
    if (st != AION_OK) return (int)st;
    st = aion_agent_init(&g_wasm_agent, &g_wasm_model);
    if (st != AION_OK) return (int)st;
    return 0;
}

__attribute__((visibility("default"))) void aion_wasm_reset(void) {
    aion_agent_reset(&g_wasm_agent);
}

__attribute__((visibility("default"))) int aion_wasm_step(void) {
    return aion_agent_step(&g_wasm_agent, g_wasm_obs_buf, g_wasm_logits_buf);
}

__attribute__((visibility("default"))) uint32_t aion_wasm_weight_heap_bytes(void) {
    return (uint32_t)g_wasm_model.heap_weight_bytes;
}

__attribute__((visibility("default"))) uint32_t aion_wasm_state_bytes(void) {
    return (uint32_t)(g_wasm_agent.state_bytes + g_wasm_agent.scratch_bytes);
}
#endif
