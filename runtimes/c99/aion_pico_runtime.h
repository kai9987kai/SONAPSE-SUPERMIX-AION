/*
 * aion_pico_runtime.h — Strict ISO C99 Multi-Strategy Inference Runtime for .pico v1 and canonical ASCENT PIC2 v2
 * Part of SONAPSE-SUPERMIX-AION (AION-STREAM-X).
 * SPDX-License-Identifier: MIT
 *
 * Attribution:
 *   - .pico v1 & PIC2 v2 formats: Kai William Piper (kai9987kai, SONAPSE-PICO & SONAPSE-PICO-ASCENT)
 *   - C99 parity & S1-S4 memory strategy concepts adapted from Gemini 4 Neon (sonapse-pico-c99)
 *     and Gemini 4 Argon (pico_5strategy_audit.c).
 */
#ifndef AION_PICO_RUNTIME_H
#define AION_PICO_RUNTIME_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
    AION_OK = 0,
    AION_ERR_ARG = -1,
    AION_ERR_IO = -2,
    AION_ERR_NOMEM = -3,
    AION_ERR_FORMAT = -4,
    AION_ERR_CHECKSUM = -5,
    AION_ERR_OVERFLOW = -6
} aion_status_t;

typedef enum {
    AION_MODE_FP32 = 1,               /* S1: Expanded FP32 weights + FP32 biases */
    AION_MODE_PACKED_CACHED_BIAS = 2, /* S2: Packed weights + decoded f32 row scales + cached f32 1D biases */
    AION_MODE_PACKED_STREAM_BIAS = 3, /* S3: Packed weights + decoded f32 row scales + streamed raw 1D biases */
    AION_MODE_ZERO_COPY_MMAP = 4      /* S4: Zero-copy OS mmap / CreateFileMappingW / borrowed ROM (0 B tensor heap!) */
} aion_exec_mode_t;

typedef enum {
    AION_DTYPE_I2 = 2,
    AION_DTYPE_I3 = 3,
    AION_DTYPE_I4 = 4,
    AION_DTYPE_I8 = 8,
    AION_DTYPE_F16 = 16,
    AION_DTYPE_F32 = 32
} aion_dtype_t;

typedef enum {
    AION_KIND_GRU = 0,
    AION_KIND_CONNECTOME = 1
} aion_model_kind_t;

typedef struct {
    char name[24];
    aion_dtype_t dtype;
    uint32_t rows;
    uint32_t cols;
    const uint8_t *raw_data;   /* points into owned heap copy or zero-copy mapped/borrowed image */
    const uint8_t *raw_scales; /* raw f16 per-row scales (2 * rows bytes) */
    float *f32_data;           /* non-NULL only in S1 (all tensors) or S2 (1D biases) */
    float *f32_scales;         /* non-NULL in S2/S3 for quantised 2D weights */
    int owns_raw;
} aion_tensor_t;

typedef struct {
    int container_version; /* 1 for PICO v1, 2 for PIC2 v2 */
    aion_model_kind_t kind;
    aion_exec_mode_t mode;
    uint32_t in_dim;
    uint32_t hidden;      /* hidden units for GRU, or regions*region_size for Connectome */
    uint32_t out_dim;
    uint32_t regions;
    uint32_t region_size;
    uint32_t n_edges;
    uint32_t edges[128][2];

    uint32_t n_tensors;
    aion_tensor_t tensors[72];

    /* Fast pointers for GRU */
    const aion_tensor_t *w_ih;
    const aion_tensor_t *w_hh;
    const aion_tensor_t *b_ih;
    const aion_tensor_t *b_hh;
    const aion_tensor_t *head_w;
    const aion_tensor_t *head_b;
    /* Fast pointers for Connectome */
    const aion_tensor_t *w_in;
    const aion_tensor_t *b_in;
    const aion_tensor_t *blocks[64];

    /* Backing storage handle (owned buffer, borrowed buffer, or OS file mapping) */
    uint8_t *owned_image;
    const uint8_t *mapped_view;
    size_t image_bytes;
    int is_os_mapped;
#ifdef _WIN32
    void *win_file_handle;
    void *win_map_handle;
#else
    int posix_fd;
#endif

    size_t heap_weight_bytes; /* exact heap bytes allocated for weights/scales/biases (0 in S4!) */
    uint8_t sha256_digest[32];
} aion_model_t;

typedef struct {
    const aion_model_t *model;
    float *state_h;
    float *scratch_a;
    float *scratch_b;
    size_t state_bytes;
    size_t scratch_bytes;
} aion_agent_t;

void aion_sha256(const uint8_t *data, size_t len, uint8_t out[32]);
float aion_f16_to_f32(uint16_t h);

aion_status_t aion_load_buffer(
    const uint8_t *buf,
    size_t len,
    aion_exec_mode_t mode,
    int borrow_buffer,
    aion_model_t *out_model
);

#ifndef AION_WASM_FREESTANDING
aion_status_t aion_load_file(
    const char *path,
    aion_exec_mode_t mode,
    aion_model_t *out_model
);
#endif

void aion_model_free(aion_model_t *m);

aion_status_t aion_agent_init(aion_agent_t *ag, const aion_model_t *m);
void aion_agent_reset(aion_agent_t *ag);
int aion_agent_step(aion_agent_t *ag, const float *obs, float *logits_out);
void aion_agent_free(aion_agent_t *ag);

#ifdef __cplusplus
}
#endif

#endif /* AION_PICO_RUNTIME_H */
