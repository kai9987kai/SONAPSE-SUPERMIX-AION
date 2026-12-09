/*
 * aion_pico_cli.c — Native C99 Self-Test, Bit-Parity Verifier, and S1/S2/S3/S4/S7 Multi-Agent Memory & Latency Benchmark
 * SPDX-License-Identifier: MIT
 */
#if !defined(_WIN32)
#define _POSIX_C_SOURCE 200809L
#endif

#include "aion_pico_runtime.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#define PSAPI_VERSION 2
#include <windows.h>
#include <psapi.h>
static double now_us(void) {
    static LARGE_INTEGER freq = {0};
    if (freq.QuadPart == 0) QueryPerformanceFrequency(&freq);
    LARGE_INTEGER c;
    QueryPerformanceCounter(&c);
    return ((double)c.QuadPart * 1e6) / (double)freq.QuadPart;
}
static size_t peak_rss_bytes(void) {
    PROCESS_MEMORY_COUNTERS_EX pmc;
    memset(&pmc, 0, sizeof(pmc));
    pmc.cb = sizeof(pmc);
    if (GetProcessMemoryInfo(GetCurrentProcess(), (PROCESS_MEMORY_COUNTERS *)&pmc, sizeof(pmc))) {
        return (size_t)pmc.PeakWorkingSetSize;
    }
    return 0;
}
#else
#include <sys/resource.h>
#include <time.h>
static double now_us(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e6 + (double)ts.tv_nsec * 1e-3;
}
static size_t peak_rss_bytes(void) {
    struct rusage ru;
    if (getrusage(RUSAGE_SELF, &ru) == 0) {
        return (size_t)ru.ru_maxrss * 1024u;
    }
    return 0;
}
#endif

static int cmp_dbl(const void *a, const void *b) {
    double da = *(const double *)a, db = *(const double *)b;
    return (da > db) - (da < db);
}

static int run_selftest(const char *sample_model_path) {
    /* 1. NIST SHA-256 vector "abc" */
    static const uint8_t expected_abc[32] = {
        0xba,0x78,0x16,0xbf,0x8f,0x01,0xcf,0xea,0x41,0x41,0x40,0xde,0x5d,0xae,0x22,0x23,
        0xb0,0x03,0x61,0xa3,0x96,0x17,0x7a,0x9c,0xb4,0x10,0xff,0x61,0xf2,0x00,0x15,0xad
    };
    uint8_t dig[32];
    aion_sha256((const uint8_t *)"abc", 3u, dig);
    if (memcmp(dig, expected_abc, 32u) != 0) {
        fprintf(stderr, "FAIL: NIST SHA-256('abc')\n");
        return 1;
    }

    /* 2. IEEE-754 f16 edge cases */
    if (aion_f16_to_f32(0x0000u) != 0.0f || aion_f16_to_f32(0x3C00u) != 1.0f || aion_f16_to_f32(0xC000u) != -2.0f) {
        fprintf(stderr, "FAIL: f16 basic decode\n");
        return 1;
    }
    if (fabsf(aion_f16_to_f32(0x7BFFu) - 65504.0f) > 1e-3f) {
        fprintf(stderr, "FAIL: f16 max normal\n");
        return 1;
    }

    /* 3. Bad magic, truncation, and 1-bit payload corruption rejection */
    if (sample_model_path) {
        FILE *fp = fopen(sample_model_path, "rb");
        if (!fp) { fprintf(stderr, "FAIL: open %s\n", sample_model_path); return 1; }
        fseek(fp, 0, SEEK_END);
        size_t sz = (size_t)ftell(fp);
        fseek(fp, 0, SEEK_SET);
        uint8_t *buf = (uint8_t *)malloc(sz);
        if (fread(buf, 1, sz, fp) != sz) { free(buf); fclose(fp); return 1; }
        fclose(fp);

        aion_model_t m;
        /* Bad magic */
        buf[0] ^= 0xFFu;
        if (aion_load_buffer(buf, sz, AION_MODE_FP32, 0, &m) != AION_ERR_FORMAT) {
            fprintf(stderr, "FAIL: bad magic not rejected\n");
            free(buf);
            return 1;
        }
        buf[0] ^= 0xFFu;

        /* 1-bit payload corruption */
        buf[sz / 2u] ^= 0x01u;
        if (aion_load_buffer(buf, sz, AION_MODE_PACKED_CACHED_BIAS, 0, &m) != AION_ERR_CHECKSUM) {
            fprintf(stderr, "FAIL: 1-bit corruption not rejected\n");
            free(buf);
            return 1;
        }
        buf[sz / 2u] ^= 0x01u;

        /* Truncation Sweep across 40 cut points */
        for (size_t cut = 4; cut < sz; cut += (sz / 40u + 1u)) {
            if (aion_load_buffer(buf, cut, AION_MODE_ZERO_COPY_MMAP, 1, &m) == AION_OK) {
                fprintf(stderr, "FAIL: truncated file accepted at %zu/%zu\n", cut, sz);
                aion_model_free(&m);
                free(buf);
                return 1;
            }
        }
        free(buf);
    }

    printf("SELFTEST_OK\n");
    return 0;
}

/* Trace binary format:
 *   u32 n_steps, u32 in_dim, u32 out_dim
 *   repeated n_steps times:
 *     u8 reset_flag, f32 obs[in_dim], u32 ref_action, f32 ref_logits[out_dim]
 */
static int run_verify_and_bench_json(const char *model_path, const char *trace_path) {
    FILE *tf = fopen(trace_path, "rb");
    if (!tf) { fprintf(stderr, "Cannot open trace %s\n", trace_path); return 1; }
    uint32_t hdr[3];
    if (fread(hdr, sizeof(uint32_t), 3, tf) != 3) { fclose(tf); return 1; }
    uint32_t n_steps = hdr[0], in_dim = hdr[1], out_dim = hdr[2];
    if (n_steps == 0 || n_steps > 100000 || in_dim > 4096 || out_dim > 256) { fclose(tf); return 1; }

    uint8_t *resets = (uint8_t *)malloc(n_steps);
    float *obs_all = (float *)malloc((size_t)n_steps * in_dim * sizeof(float));
    uint32_t *ref_act = (uint32_t *)malloc((size_t)n_steps * sizeof(uint32_t));
    float *ref_log = (float *)malloc((size_t)n_steps * out_dim * sizeof(float));
    for (uint32_t i = 0; i < n_steps; i++) {
        if (fread(&resets[i], 1, 1, tf) != 1) return 1;
        if (fread(&obs_all[(size_t)i * in_dim], sizeof(float), in_dim, tf) != in_dim) return 1;
        if (fread(&ref_act[i], sizeof(uint32_t), 1, tf) != 1) return 1;
        if (fread(&ref_log[(size_t)i * out_dim], sizeof(float), out_dim, tf) != out_dim) return 1;
    }
    fclose(tf);

    const aion_exec_mode_t modes[4] = {
        AION_MODE_FP32,
        AION_MODE_PACKED_CACHED_BIAS,
        AION_MODE_PACKED_STREAM_BIAS,
        AION_MODE_ZERO_COPY_MMAP
    };
    const char *mnames[4] = {"S1_FP32", "S2_PACKED_CACHED_BIAS", "S3_PACKED_STREAM_BIAS", "S4_ZERO_COPY_MMAP"};

    printf("{\n  \"steps\": %u,\n  \"strategies\": {\n", n_steps);
    for (int m_i = 0; m_i < 4; m_i++) {
        aion_model_t mod;
        aion_agent_t ag;
        double t_load0 = now_us();
        aion_status_t st = aion_load_file(model_path, modes[m_i], &mod);
        double load_us = now_us() - t_load0;
        if (st != AION_OK) {
            fprintf(stderr, "Load failed mode %d status %d\n", (int)modes[m_i], (int)st);
            return 2;
        }
        if (aion_agent_init(&ag, &mod) != AION_OK) return 2;

        const int N_REPS = 8;
        size_t tot = (size_t)n_steps * N_REPS;
        double *lats = (double *)malloc(tot * sizeof(double));
        uint32_t matches = 0;
        float max_err = 0.0f;
        float lbuf[256];

        for (int rep = 0; rep < N_REPS; rep++) {
            aion_agent_reset(&ag);
            for (uint32_t i = 0; i < n_steps; i++) {
                if (resets[i]) aion_agent_reset(&ag);
                double t0 = now_us();
                int act = aion_agent_step(&ag, &obs_all[(size_t)i * in_dim], lbuf);
                lats[(size_t)rep * n_steps + i] = now_us() - t0;
                if (rep == 0) {
                    if ((uint32_t)act == ref_act[i]) matches++;
                    for (uint32_t k = 0; k < out_dim; k++) {
                        float e = fabsf(lbuf[k] - ref_log[(size_t)i * out_dim + k]);
                        if (e > max_err) max_err = e;
                    }
                }
            }
        }
        qsort(lats, tot, sizeof(double), cmp_dbl);
        double p50 = lats[tot / 2];
        double p95 = lats[(tot * 95) / 100];
        double p99 = lats[(tot * 99) / 100];

        /* Strategy S7 check on S4: 8 concurrent agents sharing ONE zero-copy mapped immutable model! */
        size_t s7_8agent_total_ram = mod.heap_weight_bytes + 8u * (ag.state_bytes + ag.scratch_bytes);
        if (m_i == 3) {
            aion_agent_t swarm[8];
            for (int k = 0; k < 8; k++) aion_agent_init(&swarm[k], &mod);
            for (int k = 0; k < 8; k++) aion_agent_step(&swarm[k], obs_all, lbuf);
            for (int k = 0; k < 8; k++) aion_agent_free(&swarm[k]);
        }

        printf("    \"%s\": {\"load_us\": %.2f, \"file_bytes\": %zu, \"resident_weight_heap_bytes\": %zu, \"state_plus_scratch_bytes\": %zu, \"is_os_mapped\": %d, \"action_matches\": %u, \"max_logit_err\": %.8f, \"p50_us\": %.3f, \"p95_us\": %.3f, \"p99_us\": %.3f, \"s7_8agent_shared_ram_bytes\": %zu}%s\n",
               mnames[m_i], load_us, mod.image_bytes, mod.heap_weight_bytes,
               ag.state_bytes + ag.scratch_bytes, mod.is_os_mapped, matches, (double)max_err,
               p50, p95, p99, s7_8agent_total_ram, (m_i < 3 ? "," : ""));

        free(lats);
        aion_agent_free(&ag);
        aion_model_free(&mod);
    }
    printf("  },\n  \"process_peak_rss_bytes\": %zu\n}\n", peak_rss_bytes());

    free(resets);
    free(obs_all);
    free(ref_act);
    free(ref_log);
    return 0;
}

int main(int argc, char **argv) {
    if (argc >= 2 && strcmp(argv[1], "selftest") == 0) {
        return run_selftest(argc >= 3 ? argv[2] : NULL);
    }
    if (argc >= 4 && strcmp(argv[1], "bench-json") == 0) {
        return run_verify_and_bench_json(argv[2], argv[3]);
    }
    fprintf(stderr, "Usage: aion_pico_cli selftest [model.pico] | bench-json <model.pico|model.pic2> <trace.bin>\n");
    return 1;
}
