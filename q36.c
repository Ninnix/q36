/* =========================================================================
 * q36.c - Qwen 3.6 bootstrap.
 * =========================================================================
 *
 * This file is the one active q36 engine implementation.
 * It owns:
 * - GGUF loading and model validation
 * - Qwen 3.6 tensor binding
 * - tokenizer and chat rendering
 * - CPU inference/reference helpers
 * - session and runtime scaffolding
 *
 */

#include <ctype.h>
#include <errno.h>
#include <dirent.h>
#include <fcntl.h>
#include <float.h>
#include <inttypes.h>
#include <limits.h>
#include <math.h>
#include <pthread.h>
#include <stdarg.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/types.h>
#ifdef __linux__
#include <sys/uio.h>
#endif
#include <unistd.h>

#include "q36.h"
#include "q36_distributed.h"
#include "q36_mtp.h"
#include "q36_image.h"
#include "q36_gpu.h"
#include "q36_iq_tables.h"
#include "q36_quant.h"
#include "q36_ssd.h"

#define Q36_GGUF_MAGIC 0x46554747u
#define Q36_GGUF_FTYPE_Q6_K 18u
#define Q36_MAX_DIMS 8
#define Q36_NEG_INF (-1.0e30f)
#define Q36_RMS_EPS (1.0e-6f)
/* DS4 enables Think Max at 3/8 of its full context window. */
#define Q36_THINK_MAX_MIN_CONTEXT 98304u
#define Q36_QK8_0 32u
#define Q36_Q8_0_BYTES 34u
#define Q36_QK4_0 32u
#define Q36_Q4_0_BYTES 18u
#define Q36_QK_K 256u
#define Q36_K_SCALE_SIZE 12u
#define Q36_Q8_K_BYTES 292u
#define Q36_VK_Q8_K_BYTES 296u
#define Q36_MAX_Q8_K_BYTES (78u * Q36_Q8_K_BYTES)

#if defined(__GNUC__) || defined(__clang__)
#define Q36_MAYBE_UNUSED __attribute__((unused))
#else
#define Q36_MAYBE_UNUSED
#endif

static float q36_f16_to_f32(uint16_t h);
static uint16_t q36_f32_to_f16(float f);

static const char Q36_REASONING_EFFORT_MAX_PREFIX[] =
    "Reasoning Effort: Absolute maximum with no shortcuts permitted.\n"
    "You MUST be very thorough in your thinking and comprehensively decompose the problem to resolve the root cause, rigorously stress-testing your logic against all potential paths, edge cases, and adversarial scenarios.\n"
    "Explicitly write out your entire deliberation process, documenting every intermediate step, considered alternative, and rejected hypothesis to ensure absolutely no assumption is left unchecked.\n\n";

enum {
    Q36_MAX_LAYER = 64,
    INK_SLOTS = 48,
    Q36_MTP_MAX_DRAFT = 16,
    Q36_MTP_VERIFY_MAX = Q36_DIST_VERIFY_MAX,
    Q36_MOE_MTP_TENSORS = 20,
    Q36_DENSE_MTP_TENSORS = 15,
    Q36_CPU_MAX_THREADS = 32,
    Q36_CPU_PREFILL_CHUNK_DEFAULT = 16,
};

/* Only sliding layers apply RoPE. The other thirteen layers
 * attend to the entire prefix without position encoding. */
enum {
    MUSE_LAYERS=52, MUSE_D=6656, MUSE_F=19968, MUSE_H=32, MUSE_KH=2,
    MUSE_HD=128, MUSE_Q=MUSE_H*MUSE_HD, MUSE_K=MUSE_KH*MUSE_HD,
    MUSE_WINDOW=2048, MUSE_BATCH_MAX=512, MUSE_VOCAB=202048,
    DF_L=5, DF_K=1024, DF_MAX=8, DF_RING=MUSE_WINDOW+DF_MAX, DF_TOP=16,
    DF_SCORE=32*((DF_RING+63)/64)*130, DF_CONV=1664, DF_RANK=256
};
#define MUSE_EPS 1e-5f
#define MUSE_POST_EPS 1e-8f
#define MUSE_LOGIT_SCALE 0.1961161345243454f
#define MUSE_SOFTCAP 20.0f

enum {
    NC_L=40, NC_SPARSE=8, NC_MAX_BATCH=4096, NC_D=3072, NC_VOCAB=262144,
    NC_H=16, NC_HD=256, NC_Q=NC_H*NC_HD, NC_IH=4, NC_ID=128, NC_TOP=2048,
    NC_G=24, NC_K=128, NC_V=64, NC_INNER=NC_G*NC_V, NC_CONV=NC_G*(4*NC_K+3*NC_V),
    NC_E=512, NC_USED=10, NC_F=4096, NC_LATENT=768, NC_DENSE=12288,
    NC_REC=3*NC_CONV+NC_INNER*NC_K, NC_ROW=2*NC_HD+NC_ID, NC_FP8_ROW=NC_ROW+5*4
};
#define NC_EPS 1e-5f
#define NC_INDEX_EPS 1e-6f
#define NC_SCALE 3.16f

typedef enum {
    Q36_VARIANT_35B_A3B,
    Q36_VARIANT_27B,
    Q36_VARIANT_FLASH_NEXT,
    Q36_VARIANT_INKLING,
    Q36_VARIANT_QWEN4_35B,
    Q36_VARIANT_MUSE,
    Q36_VARIANT_NEMOCHONK,
} q36_variant;

static bool q36_variant_is_qwen4(q36_variant variant) {
    return variant == Q36_VARIANT_FLASH_NEXT || variant == Q36_VARIANT_QWEN4_35B;
}

typedef struct {
    const char *name;
    const char *arch;
    q36_variant variant;
    uint32_t n_layer;
    uint32_t n_embd;
    uint32_t n_vocab;
    uint32_t n_tensor;
    uint32_t n_head;
    uint32_t n_head_kv;
    uint32_t n_head_dim;
    uint32_t n_value_dim;
    uint32_t n_rot;
    uint32_t n_expert;
    uint32_t n_expert_used;
    uint32_t n_ff_exp;
    uint32_t n_ff_shared;
    uint32_t n_ssm_conv;
    uint32_t n_ssm_state;
    uint32_t n_ssm_group;
    uint32_t n_ssm_dt_rank;
    uint32_t n_ssm_inner;
    uint32_t full_attention_interval;
    bool dense;
    unsigned dflash_width;
} q36_shape;

static const q36_shape Q36_SHAPE_35B_A3B = {
    .name = "Qwen 3.6 35B A3B",
    .arch = "qwen35moe",
    .variant = Q36_VARIANT_35B_A3B,
    .n_layer = 40,
    .n_embd = 2048,
    .n_vocab = 248320,
    .n_tensor = 733,
    .n_head = 16,
    .n_head_kv = 2,
    .n_head_dim = 256,
    .n_value_dim = 256,
    .n_rot = 64,
    .n_expert = 256,
    .n_expert_used = 8,
    .n_ff_exp = 512,
    .n_ff_shared = 512,
    .n_ssm_conv = 4,
    .n_ssm_state = 128,
    .n_ssm_group = 16,
    .n_ssm_dt_rank = 32,
    .n_ssm_inner = 4096,
    .full_attention_interval = 4,
};

static const q36_shape Q36_SHAPE_27B = {
    .name = "Qwen 3.8 27B",
    .arch = "qwen35",
    .variant = Q36_VARIANT_27B,
    .n_layer = 64,
    .n_embd = 5120,
    .n_vocab = 248320,
    .n_tensor = 851,
    .n_head = 24,
    .n_head_kv = 4,
    .n_head_dim = 256,
    .n_value_dim = 256,
    .n_rot = 64,
    .n_expert = 1,
    .n_expert_used = 1,
    .n_ff_exp = 17408,
    .n_ff_shared = 17408,
    .n_ssm_conv = 4,
    .n_ssm_state = 128,
    .n_ssm_group = 16,
    .n_ssm_dt_rank = 48,
    .n_ssm_inner = 6144,
    .full_attention_interval = 4,
    .dense = true,
};

static q36_shape g_q36_shape = {
    .name = "Qwen 3.6 35B A3B",
    .arch = "qwen35moe",
    .variant = Q36_VARIANT_35B_A3B,
    .n_layer = 40,
    .n_embd = 2048,
    .n_vocab = 248320,
    .n_tensor = 733,
    .n_head = 16,
    .n_head_kv = 2,
    .n_head_dim = 256,
    .n_value_dim = 256,
    .n_rot = 64,
    .n_expert = 256,
    .n_expert_used = 8,
    .n_ff_exp = 512,
    .n_ff_shared = 512,
    .n_ssm_conv = 4,
    .n_ssm_state = 128,
    .n_ssm_group = 16,
    .n_ssm_dt_rank = 32,
    .n_ssm_inner = 4096,
    .full_attention_interval = 4,
};

#define Q36_N_LAYER                 (g_q36_shape.n_layer)
#define Q36_N_EMBD                  (g_q36_shape.n_embd)
#define Q36_N_VOCAB                 (g_q36_shape.n_vocab)
#define Q36_TENSOR_COUNT            (g_q36_shape.n_tensor)
#define Q36_QWEN3_CONTEXT           262144
#define Q36_N_HEAD                  (g_q36_shape.n_head)
#define Q36_N_HEAD_KV               (g_q36_shape.n_head_kv)
#define Q36_N_HEAD_DIM              (g_q36_shape.n_head_dim)
#define Q36_N_VALUE_DIM             (g_q36_shape.n_value_dim)
#define Q36_N_ROT                   (g_q36_shape.n_rot)
#define Q36_N_EXPERT                (g_q36_shape.n_expert)
#define Q36_N_EXPERT_USED           (g_q36_shape.n_expert_used)
#define Q36_N_FF_EXP                (g_q36_shape.n_ff_exp)
#define Q36_N_FF_SHARED             (g_q36_shape.n_ff_shared)
#define Q36_N_SSM_CONV              (g_q36_shape.n_ssm_conv)
#define Q36_N_SSM_STATE             (g_q36_shape.n_ssm_state)
#define Q36_N_SSM_GROUP             (g_q36_shape.n_ssm_group)
#define Q36_N_SSM_DT_RANK           (g_q36_shape.n_ssm_dt_rank)
#define Q36_N_SSM_INNER             (g_q36_shape.n_ssm_inner)
#define Q36_FULL_ATTENTION_INTERVAL (g_q36_shape.full_attention_interval)
#define Q36_MODEL_DENSE             (g_q36_shape.dense)
#define Q36_N_SSM_QK                (Q36_N_SSM_GROUP * Q36_N_SSM_STATE)
#define Q36_N_SSM_CONV_DIM          (Q36_N_SSM_QK * 2u + Q36_N_SSM_INNER)
#define Q36_CPU_SCRATCH_FLOATS      (Q36_N_SSM_CONV * Q36_N_SSM_CONV_DIM)

#ifndef Q36_NO_GPU
#include "q36_streaming_hotlist.inc"
#endif

static const uint32_t Q36_ROPE_SECTIONS[4] = {11, 11, 10, 0};

typedef struct {
    const char *ptr;
    uint64_t len;
} q36_str;

typedef q36_tokens token_vec;

typedef struct {
    const uint8_t *base;
    uint64_t size;
    uint64_t pos;
    char error[256];
} q36_cursor;

enum {
    GGUF_VALUE_UINT8   = 0,
    GGUF_VALUE_INT8    = 1,
    GGUF_VALUE_UINT16  = 2,
    GGUF_VALUE_INT16   = 3,
    GGUF_VALUE_UINT32  = 4,
    GGUF_VALUE_INT32   = 5,
    GGUF_VALUE_FLOAT32 = 6,
    GGUF_VALUE_BOOL    = 7,
    GGUF_VALUE_STRING  = 8,
    GGUF_VALUE_ARRAY   = 9,
    GGUF_VALUE_UINT64  = 10,
    GGUF_VALUE_INT64   = 11,
    GGUF_VALUE_FLOAT64 = 12,
};

typedef struct {
    const char *name;
    uint32_t block_elems;
    uint32_t block_bytes;
} gguf_type_info;

static const gguf_type_info gguf_types[] = {
    [0]  = {"f32", 1, 4},
    [1]  = {"f16", 1, 2},
    [3]  = {"q4_1", 32, 20},
    [8]  = {"q8_0", 32, 34},
    [10] = {"q2_k", 256, 84},
    [11] = {"q3_k", 256, 110},
    [12] = {"q4_k", 256, 144},
    [13] = {"q5_k", 256, 176},
    [14] = {"q6_k", 256, 210},
    [15] = {"q8_k", 256, 292},
    [16] = {"iq2_xxs", 256, 66},
    [17] = {"iq2_xs", 256, 74},
    [18] = {"iq3_xxs", 256, 98},
    [19] = {"iq1_s", 256, 50},
    [20] = {"iq4_nl", 32, 18},
    [21] = {"iq3_s", 256, 110},
    [22] = {"iq2_s", 256, 82},
    [23] = {"iq4_xs", 256, 136},
    [26] = {"i32", 1, 4},
    [29] = {"iq1_m", 256, 56},
    [30] = {"bf16", 1, 2},
    [39] = {"mxfp4", 32, 17},
    [40] = {"nvfp4", 64, 36},
    [41] = {"q1_0", 128, 18},
    [42] = {"q2_0", 64, 18},
};

enum {
    Q36_TENSOR_F32 = 0,
    Q36_TENSOR_F16 = 1,
    Q36_TENSOR_Q4_1 = 3,
    Q36_TENSOR_Q8_0 = 8,
    Q36_TENSOR_Q2_K = 10,
    Q36_TENSOR_Q3_K = 11,
    Q36_TENSOR_Q4_K = 12,
    Q36_TENSOR_Q5_K = 13,
    Q36_TENSOR_Q6_K = 14,
    Q36_TENSOR_IQ2_XXS = 16,
    Q36_TENSOR_IQ2_XS = 17,
    Q36_TENSOR_IQ3_XXS = 18,
    Q36_TENSOR_IQ1_S = 19,
    Q36_TENSOR_IQ4_NL = 20,
    Q36_TENSOR_IQ3_S = 21,
    Q36_TENSOR_IQ2_S = 22,
    Q36_TENSOR_IQ4_XS = 23,
    Q36_TENSOR_I32 = 26,
    Q36_TENSOR_IQ1_M = 29,
    Q36_TENSOR_BF16 = 30,
    Q36_TENSOR_MXFP4 = 39,
    Q36_TENSOR_NVFP4 = 40,
    Q36_TENSOR_Q1_0 = 41,
    Q36_TENSOR_Q2_0 = 42,
};

typedef struct {
    q36_str key;
    uint32_t type;
    uint64_t value_pos;
} q36_kv;

typedef struct q36_tensor {
    q36_str name;
    uint32_t ndim;
    uint64_t dim[Q36_MAX_DIMS];
    uint32_t type;
    uint64_t rel_offset;
    uint64_t abs_offset;
    uint64_t elements;
    uint64_t bytes;
    const struct q36_tensor *parent; /* GGUF tensor owning a projection view. */
} q36_tensor;

typedef struct {
    int fd;
    int ngram_fd;
    bool ngram_dontcache;
    char *ngram_path;
    q36_tensor ngram;
    q36_tensor (*projection_views)[8];
    const uint8_t *map;
    uint64_t size;
    uint32_t version;
    uint64_t n_kv;
    uint64_t n_tensors;
    uint64_t alignment;
    uint64_t tensor_data_pos;
    uint64_t max_tensor_bytes;
    q36_kv *kv;
    q36_tensor *tensors;
} q36_model;

typedef struct {
    uint32_t type;
    uint64_t len;
    uint64_t data_pos;
} q36_array_ref;

typedef struct {
    uint16_t d;
    int8_t qs[Q36_QK8_0];
} q36_block_q8_0;

typedef struct {
    uint16_t d;
    uint8_t qs[Q36_QK4_0 / 2u];
} q36_block_q4_0;

typedef struct {
    float d;
    int8_t qs[Q36_QK_K];
    int16_t bsums[Q36_QK_K / 16];
} q36_block_q8_k;

typedef struct {
    uint8_t scales[Q36_QK_K / 16];
    uint8_t qs[Q36_QK_K / 4];
    uint16_t d;
    uint16_t dmin;
} q36_block_q2_k;

typedef struct {
    uint8_t hmask[Q36_QK_K / 8];
    uint8_t qs[Q36_QK_K / 4];
    uint8_t scales[12];
    uint16_t d;
} q36_block_q3_k;

typedef struct {
    uint16_t d;
    uint16_t dmin;
    uint8_t scales[Q36_K_SCALE_SIZE];
    uint8_t qs[Q36_QK_K / 2];
} q36_block_q4_k;

typedef struct {
    uint16_t d;
    uint16_t qs[Q36_QK_K / 8];
} q36_block_iq2_xxs;

typedef struct {
    uint16_t d;
    uint16_t qs[Q36_QK_K / 8];
    uint8_t scales[Q36_QK_K / 32];
} q36_block_iq2_xs;

typedef struct {
    uint16_t d;
    uint8_t qs[3 * Q36_QK_K / 8];
} q36_block_iq3_xxs;

typedef struct {
    uint16_t d;
    uint8_t qs[Q36_QK_K / 4];
    uint8_t qh[Q36_QK_K / 32];
    uint8_t scales[Q36_QK_K / 32];
} q36_block_iq2_s;

#define Q36_IQ3S_N_SCALE (Q36_QK_K / 64)
typedef struct {
    uint16_t d;
    uint8_t qs[Q36_QK_K / 4];
    uint8_t qh[Q36_QK_K / 32];
    uint8_t signs[Q36_QK_K / 8];
    uint8_t scales[Q36_IQ3S_N_SCALE];
} q36_block_iq3_s;

typedef struct {
    uint16_t d;
    uint8_t qs[Q36_QK_K / 8];
    uint16_t qh[Q36_QK_K / 32];
} q36_block_iq1_s;

typedef struct {
    uint16_t d;
    uint8_t qs[16];
} q36_block_iq4_nl;

typedef struct {
    uint16_t d;
    uint16_t scales_h;
    uint8_t scales_l[Q36_QK_K / 64];
    uint8_t qs[Q36_QK_K / 2];
} q36_block_iq4_xs;

typedef struct {
    uint8_t qs[Q36_QK_K / 8];
    uint8_t qh[Q36_QK_K / 16];
    uint8_t scales[Q36_QK_K / 32];
} q36_block_iq1_m;

typedef struct {
    uint16_t d;
    uint16_t dmin;
    uint8_t scales[Q36_K_SCALE_SIZE];
    uint8_t qh[Q36_QK_K / 8];
    uint8_t qs[Q36_QK_K / 2];
} q36_block_q5_k;

typedef struct {
    uint8_t ql[Q36_QK_K / 2];
    uint8_t qh[Q36_QK_K / 4];
    int8_t scales[Q36_QK_K / 16];
    uint16_t d;
} q36_block_q6_k;

typedef struct {
    q36_str key;
    int value;
    bool used;
} str_i32_entry;

typedef struct {
    str_i32_entry *entry;
    uint64_t cap;
} str_i32_table;

typedef struct {
    q36_str text;
    int id;
} q36_special_token;

typedef struct q36_vocab {
    q36_str *token;
    q36_special_token *special;
    int n_vocab;
    int n_special;
    int bos_id;
    int eos_id;
    int im_start_id;
    int im_end_id;
    int think_start_id;
    int think_end_id;
    int vision_start_id;
    int vision_end_id;
    int image_pad_id;
    int video_pad_id;
    bool inkling_tokenizer;
    bool tekken;
    bool qwen4_tokenizer;
    int content_text_id;
    bool add_bos;
    str_i32_table token_to_id;
    str_i32_table merge_rank;
} q36_vocab;

typedef enum {
    Q36_LAYER_RECURRENT,
    Q36_LAYER_FULL_ATTN,
} q36_layer_kind;

typedef struct {
    q36_layer_kind kind;
    q36_tensor *hc_attn_norm, *hc_attn_down, *hc_attn_up, *hc_attn_inject;
    q36_tensor *hc_ffn_norm, *hc_ffn_down, *hc_ffn_up, *hc_ffn_inject;
    q36_tensor *ple_key, *ple_value, *ple_norm_key, *ple_norm_query, *ple_norm_conv, *ple_conv;
    q36_tensor *indexer_q_proj, *indexer_k_proj, *indexer_q_norm, *indexer_k_norm;
    q36_tensor *attn_norm;
    q36_tensor *post_attention_norm;
    q36_tensor *ffn_norm, *post_ffn_norm;

    q36_tensor *attn_gate;
    q36_tensor *attn_qkv;
    q36_tensor *ssm_a;
    q36_tensor *ssm_alpha;
    q36_tensor *ssm_beta;
    q36_tensor *ssm_conv1d;
    q36_tensor *ssm_dt;
    q36_tensor *ssm_norm;
    q36_tensor *ssm_out;
    q36_tensor *attn_gate_scale;
    q36_tensor *attn_qkv_scale;
    q36_tensor *ssm_alpha_scale;
    q36_tensor *ssm_beta_scale;
    q36_tensor *ssm_out_scale;

    q36_tensor *attn_q;
    q36_tensor *attn_q_norm;
    q36_tensor *attn_k;
    q36_tensor *attn_k_norm;
    q36_tensor *attn_v;
    q36_tensor *attn_output;
    q36_tensor *attn_sinks;
    q36_tensor *attn_q_scale;
    q36_tensor *attn_k_scale;
    q36_tensor *attn_v_scale;
    q36_tensor *attn_output_scale;

    q36_tensor *ffn_gate_inp;
    q36_tensor *ffn_gate_inp_shexp;
    q36_tensor *ffn_gate_exps;
    q36_tensor *ffn_gate_shexp;
    q36_tensor *ffn_up_exps;
    q36_tensor *ffn_up_shexp;
    q36_tensor *ffn_down_exps;
    q36_tensor *ffn_down_shexp;
    q36_tensor *ffn_gate_exps_scale;
    q36_tensor *ffn_gate_shexp_scale;
    q36_tensor *ffn_up_exps_scale;
    q36_tensor *ffn_up_shexp_scale;
    q36_tensor *ffn_down_exps_scale;
    q36_tensor *ffn_down_shexp_scale;
} q36_layer_weights;

typedef struct {
    q36_tensor *token_embd;
    q36_tensor *output_hc_norm, *output_hc_down, *output_hc_up;
    q36_tensor *output_norm;
    q36_tensor *output;
    q36_tensor *output_scale;
    q36_layer_weights layer[Q36_MAX_LAYER];
} q36_weights;

typedef struct {
    q36_tensor *token_embd;
    q36_tensor *output_norm;
    q36_tensor *output;
    q36_tensor *output_scale;
    q36_tensor *eh_proj;
    q36_tensor *enorm;
    q36_tensor *hnorm;
    q36_tensor *shared_head_norm;
    q36_layer_weights block;
} q36_mtp_weights;

enum {
    Q36_DUMP_RESIDUAL_PRE, Q36_DUMP_ATTN_NORM, Q36_DUMP_ATTN_OUT,
    Q36_DUMP_RESIDUAL_ATTN, Q36_DUMP_FFN_NORM, Q36_DUMP_FFN_OUT,
    Q36_DUMP_RESIDUAL_POST, Q36_DUMP_OUTPUT_NORM, Q36_DUMP_COUNT
};

static const char *q36_dump_names[Q36_DUMP_COUNT] = {
    "residual_pre", "attn_norm", "attn_out", "residual_attn",
    "ffn_norm", "ffn_out", "residual_post", "output_norm"
};

struct q36_engine {
    struct nc_weights *nc;
    q36_engine *nc_draft;
    struct ink_weights *ink;
    struct ink_dspark_weights *dspark;
    struct muse_dflash *dflash;
    struct q36_q4_mtp_weights *q4_mtp;
    q36_dist_options distributed;
    q36_dist_engine *dist;
    uint32_t layer_start, layer_end;
    q36_model model;
    q36_model mtp_model;
    bool mtp_embedded;
    uint64_t mtp_embedded_bytes;
    q36_model vision_model;
    struct muse_vision *muse_vision;
    struct nc_vision *nc_vision;
    uint32_t vision_ple_token;
    q36_vocab vocab;
    q36_weights weights;
    q36_mtp_weights mtp_weights;
    q36_backend backend;
    uint32_t n_threads;
    uint32_t cpu_prefill_cap;
    uint32_t prefill_cap_override;
    bool precise_prefill;
    int context_size, context_limit;
    uint32_t planned_sessions, live_sessions;
    uint64_t session_bytes, context_hint_bytes;
    uint64_t dense_session_limit;
    uint64_t streaming_model_limit;
    int power_percent;
    int mtp_draft_tokens;
    float mtp_margin;
    float mtp_expert_weights_scale;
    q36_kv_cache_type cache_type_k;
    q36_kv_cache_type cache_type_v;
    bool hybrid_kv;
    char *directional_steering_file;
    float *directional_steering_dirs;
    uint64_t directional_steering_hash;
    uint64_t directional_steering_layers;
#ifndef Q36_NO_GPU
    q36_gpu_tensor *directional_steering_gpu;
    q36_gpu_tensor *activation_dump_gpu;
    q36_gpu_tensor *session_batch_logits;
    uint32_t session_batch_logits_cap;
#endif
    float directional_steering_attn_scale;
    float directional_steering_ffn_scale;
    char *activation_dump_prefix;
    uint32_t activation_dump_mask;
    int activation_dump_layer;
    int activation_dump_pos; /* -1: last prompt token; -2: every committed token. */
    int activation_dump_slot[Q36_DUMP_COUNT];
    uint32_t activation_dump_slots;
    int routed_quant_bits;
    float expert_weights_scale;
    uint32_t ssd_streaming_cache_experts;
    uint32_t ssd_streaming_full_layers;
    uint64_t ssd_streaming_cache_bytes;
    uint32_t ssd_streaming_preload_experts;
    q36_ssd_memory_lock simulated_memory;
    q36_ssd_prefetch *route_reader;
    bool autotomy;
    q36_session *sessions;
    bool ssd_streaming;
    bool ssd_streaming_cold;
    bool ssd_streaming_full_layers_set;
    bool mtp_ready;
    bool vision_ready;
    bool gsq_rco;
    q36_variant variant;
    const char *display_name;
};

struct q36_session {
    q36_session *next;
    unsigned autotomy_check;
    q36_dist_session *dist;
    uint32_t slice_pos, slice_spec_pos, slice_spec_n;
    int slice_spec_tokens[Q36_MTP_VERIFY_MAX];
    bool slice_spec_active;
    q36_engine *engine;
    int ctx_size;
    q36_tokens checkpoint;
    q36_tokens ink_batches; /* Start and length of each batched prompt segment. */
    bool checkpoint_valid;
    bool vision_state;
    bool ink_disk_cache;
    uint64_t muse_disk_key, dflash_disk_key, qwen4_disk_key;
    q36_vision_span *vision_spans;
    size_t vision_count;
    int32_t rope_delta;
    uint64_t reserved_context_bytes;
    float *logits;
    float *prompt_logits;
    float *sample_probs;
    float presence_penalty;
    float *presence_bias, *penalized_logits;
    float *mtp_logits;
    bool logits_host_valid;
    bool gpu_top2_valid;
    bool dump_active;
    uint32_t dump_first, dump_count, dump_pos;
    int gpu_top2[2];
    void *runtime;
    q36_session_progress_fn progress;
    void *progress_ud;
    q36_session_progress_fn display_progress;
    void *display_progress_ud;
    q36_session_cancel_fn cancel;
    void *cancel_ud;
    float directional_steering_attn_scale;
    float directional_steering_ffn_scale;
    uint32_t route_layer, route_ids[4];
#ifndef Q36_NO_GPU
    q36_gpu_tensor *route_stage, *route_input;
#endif
    bool route_pending;
    uint64_t route_total, route_top4_hits, route_active_hits, route_hint_bytes;
};

typedef struct {
    uint32_t magic;
    uint32_t version;
    uint32_t n_tokens;
} q36_payload_header;

typedef struct {
    uint32_t len;
    uint32_t cap;
    q36_kv_cache_type type_k;
    q36_kv_cache_type type_v;
    uint32_t k_row_bytes;
    uint32_t v_row_bytes;
    uint8_t *k;
    uint8_t *v;
} q36_full_attn_cache;

typedef struct {
    float *conv;
    float *state;
} q36_recurrent_cache;

typedef struct {
    q36_full_attn_cache full[Q36_MAX_LAYER];
    q36_recurrent_cache recurrent[Q36_MAX_LAYER];
    uint32_t prefill_cap;
    float *hidden;
    float *next_hidden;
    float *work0;
    float *work1;
    float *work2;
    float *work3;
    float *work4;
    float *work5;
    float *scores;
    float *batch_hidden;
    float *batch_next_hidden;
    float *batch_norm;
    float *batch_qg;
    float *batch_q;
    float *batch_k;
    float *batch_v;
    float *batch_attn_out;
    float *batch_recur_qkv;
    float *batch_recur_z;
    float *batch_recur_alpha;
    float *batch_recur_beta;
    float *batch_recur_proj;
    float *batch_ffn_gate_logits;
    float *batch_ffn_shared_gate;
    float *batch_ffn_shared_up;
    float *batch_ffn_shared_mid;
    float *batch_ffn_shared_out;
    float *batch_ffn_scalar;
    uint8_t *batch_xq;
} q36_cpu_runtime;

typedef void (*q36_parallel_fn)(void *ctx, uint64_t row0, uint64_t row1);

typedef struct {
    pthread_mutex_t mu;
    pthread_mutex_t submit_mu;
    pthread_cond_t work_cv;
    pthread_cond_t done_cv;
    pthread_t threads[Q36_CPU_MAX_THREADS];
    uint32_t n_threads;
    uint32_t n_workers;
    uint32_t active_threads;
    uint32_t generation;
    uint32_t done;
    bool initialized;
    bool shutdown;
    q36_parallel_fn fn;
    void *ctx;
    uint64_t n_rows;
} q36_cpu_pool;

static q36_cpu_pool q36_cpu_workers;
static pthread_mutex_t q36_cpu_workers_init_mu = PTHREAD_MUTEX_INITIALIZER;
static bool q36_cpu_workers_atexit;
static __thread int q36_cpu_parallel_depth;

#ifndef Q36_NO_GPU
/* Activation rows allocated for batched prefill. Resident MoE also supports
 * 2048 rows; recurrent half-state stores retain the 1024-row boundaries.
 * SSD streaming keeps its own 512 default. */
enum { Q36_GPU_PREFILL_CHUNK_DEFAULT = 1024 };

typedef struct {
    uint32_t cap;
    q36_kv_cache_type type_k;
    q36_kv_cache_type type_v;
    uint32_t k_row_bytes;
    uint32_t v_row_bytes;
    q36_gpu_tensor *k;
    q36_gpu_tensor *v;
} q36_vulkan_full_attn_cache;

typedef struct {
    q36_gpu_tensor *conv;
    q36_gpu_tensor *state;
} q36_vulkan_recurrent_cache;

typedef struct {
    uint32_t prefill_cap;
    bool recur_conv_fused;
    bool recur_state_f16;
    q36_vulkan_full_attn_cache full[Q36_MAX_LAYER];
    q36_vulkan_recurrent_cache recurrent[Q36_MAX_LAYER];
    q36_gpu_tensor *hidden;
    q36_gpu_tensor *next_hidden;
    /* Host-written embed staging, ping-ponged across prefill chunks: the
     * CPU fills the next chunk's rows while the GPU still runs the current
     * one, instead of mapping the GPU-written hidden tensor (which drains
     * the whole in-flight batch).  Two buffers suffice: the submit ring
     * bounds record-ahead to 4 batches, far less than one chunk. */
    q36_gpu_tensor *embed_stage[2];
    uint32_t embed_flip;
    q36_gpu_tensor *norm;
    q36_gpu_tensor *last_h;
    q36_gpu_tensor *inp_q8;
    q36_gpu_tensor *attn_qg;
    q36_gpu_tensor *attn_q;
    q36_gpu_tensor *attn_k;
    q36_gpu_tensor *attn_v;
    q36_gpu_tensor *attn_out;
    q36_gpu_tensor *recur_qkv;
    q36_gpu_tensor *recur_window;
    q36_gpu_tensor *recur_conv;
    q36_gpu_tensor *recur_z;
    q36_gpu_tensor *recur_alpha;
    q36_gpu_tensor *recur_beta;
    q36_gpu_tensor *recur_gb;
    q36_gpu_tensor *recur_q;
    q36_gpu_tensor *recur_k;
    q36_gpu_tensor *recur_v;
    q36_gpu_tensor *recur_proj;
    q36_gpu_tensor *ffn_gate_logits;
    q36_gpu_tensor *ffn_selected;
    q36_gpu_tensor *ffn_weights;
    q36_gpu_tensor *ffn_shared_gate;
    q36_gpu_tensor *ffn_shared_up;
    q36_gpu_tensor *ffn_shared_mid;
    q36_gpu_tensor *ffn_shared_out;
    q36_gpu_tensor *ffn_scalar;
    q36_gpu_tensor *logits;
    q36_gpu_tensor *top2;
    q36_gpu_tensor *scores;
    q36_vulkan_full_attn_cache mtp_full;
    q36_vulkan_recurrent_cache spec_recurrent[Q36_MAX_LAYER];
    q36_gpu_tensor *spec_inputs[Q36_MAX_LAYER];
    q36_gpu_tensor *spec_logits;
    q36_gpu_tensor *mtp_concat;
    q36_gpu_tensor *mtp_cur;
    q36_gpu_tensor *mtp_logits;
    q36_gpu_tensor *mtp_target_h;
    uint32_t spec_row;
    bool mtp_enabled, autotomy;
    bool spec_verifying;
} q36_vulkan_runtime;
#endif

enum {
    Q36_PAYLOAD_MAGIC = 0x51563336u,
    Q36_PAYLOAD_VERSION_TOKEN_ONLY = 1,
    Q36_PAYLOAD_VERSION = 2,
    Q36_PAYLOAD_VERSION_TYPED_KV = 3,
    Q36_PAYLOAD_VERSION_MTP = 4,
    Q36_PAYLOAD_VERSION_INK_BATCHES = 5,
    Q36_PAYLOAD_VERSION_INK_VULKAN = 6,
    Q36_PAYLOAD_VERSION_INK_STATE = 7,
    Q36_PAYLOAD_VERSION_MUSE = 8,
    Q36_PAYLOAD_VERSION_NANO = 9,
    Q36_PAYLOAD_VERSION_QWEN4 = 10,
    Q36_PAYLOAD_VERSION_DFLASH = 11,
    Q36_PAYLOAD_VERSION_PIPELINE = 12,
    Q36_PAYLOAD_U32_FIELDS = 14,
    Q36_PAYLOAD_U32_FIELDS_TYPED_KV = 16,
};

static void q36_session_reset_runtime(q36_session *s);
static int sample_argmax(const float *logits, uint32_t n_vocab);
#ifndef Q36_NO_GPU
static int sample_argmax_margin(const float *logits, uint32_t n_vocab, int excluded_id, float *margin);
static float *session_sampling_logits(q36_session *s,float *raw,const int *pending,int n);

static int session_verify_prefix(q36_session *s, const int *tokens, const int *tops,
                                 int count, int eos, int excluded,
                                 const q36_gpu_tensor *rows, uint32_t stride);

static uint64_t q36_mtp_stat_calls;
static uint64_t q36_mtp_stat_drafted;
static uint64_t q36_mtp_stat_accepted;
static uint64_t q36_mtp_stat_full;
static uint64_t q36_mtp_stat_lookup;
static uint64_t q36_mtp_stat_lookup_drafted;
static uint64_t q36_mtp_stat_lookup_accepted;
static uint64_t q36_mtp_stat_depth[5];
static bool q36_mtp_stat_registered;
static pthread_mutex_t q36_mtp_stat_mu=PTHREAD_MUTEX_INITIALIZER;

static void q36_mtp_stats_report(void) {
    if (!q36_mtp_stat_calls) return;
    fprintf(stderr,
            "q36: MTP stats calls=%" PRIu64 " drafted=%" PRIu64 " accepted=%" PRIu64 " full=%" PRIu64 " accept=%.1f%% lookup=%" PRIu64 " lookup_accept=%.1f%%\n",
            q36_mtp_stat_calls,
            q36_mtp_stat_drafted,
            q36_mtp_stat_accepted,
            q36_mtp_stat_full,
            q36_mtp_stat_drafted ? 100.0 * (double)q36_mtp_stat_accepted / (double)q36_mtp_stat_drafted : 0.0,
            q36_mtp_stat_lookup,
            q36_mtp_stat_lookup_drafted ? 100.0 * (double)q36_mtp_stat_lookup_accepted / (double)q36_mtp_stat_lookup_drafted : 0.0);
    fprintf(stderr, "q36: MTP recursive depths 2=%" PRIu64 " 3=%" PRIu64 " 4=%" PRIu64 "\n",
            q36_mtp_stat_depth[2], q36_mtp_stat_depth[3], q36_mtp_stat_depth[4]);
}

static void q36_mtp_stats_add(int drafted, int accepted, bool full, int depth, int lookup_start) {
    if (!getenv("Q36_MTP_STATS")) return;
    pthread_mutex_lock(&q36_mtp_stat_mu);
    if (!q36_mtp_stat_registered) {
        atexit(q36_mtp_stats_report);
        q36_mtp_stat_registered = true;
    }
    q36_mtp_stat_calls++;
    if (depth >= 2 && depth <= 4) q36_mtp_stat_depth[depth]++;
    if (drafted > 0) q36_mtp_stat_drafted += (uint64_t)drafted;
    if (accepted > 0) q36_mtp_stat_accepted += (uint64_t)accepted;
    if (full) q36_mtp_stat_full++;
    if (lookup_start) {
        q36_mtp_stat_lookup++;
        q36_mtp_stat_lookup_drafted += drafted+1-lookup_start;
        if (accepted>=lookup_start) q36_mtp_stat_lookup_accepted += accepted+1-lookup_start;
    }
    pthread_mutex_unlock(&q36_mtp_stat_mu);
}
#endif

static uint32_t q36_online_cpus(void) {
    long n = sysconf(_SC_NPROCESSORS_ONLN);
    if (n < 1) return 1;
    if ((unsigned long)n > Q36_CPU_MAX_THREADS) return Q36_CPU_MAX_THREADS;
    return (uint32_t)n;
}

static uint32_t q36_parse_env_u32(const char *name, uint32_t fallback) {
    const char *env = getenv(name);
    if (env && env[0]) {
        char *end = NULL;
        long v = strtol(env, &end, 10);
        if (end != env && v > 0) {
            if ((unsigned long)v > UINT32_MAX) return UINT32_MAX;
            return (uint32_t)v;
        }
    }
    return fallback;
}

static uint32_t q36_resolve_thread_count(int requested) {
    uint32_t n = q36_online_cpus();
    if (requested > 0) n = (uint32_t)requested;
    else n = q36_parse_env_u32("Q36_THREADS", n);
    if (n < 1) n = 1;
    if (n > Q36_CPU_MAX_THREADS) n = Q36_CPU_MAX_THREADS;
    return n;
}

static uint32_t q36_default_cpu_prefill_cap(void) {
    uint32_t cap = q36_parse_env_u32("Q36_CPU_PREFILL_CHUNK", Q36_CPU_PREFILL_CHUNK_DEFAULT);
    if (cap < 1) cap = 1;
    return cap;
}

#ifndef Q36_NO_GPU
static uint32_t q36_default_gpu_prefill_cap(void) {
    /* Keep the established environment name for compatibility; this graph
     * default is shared by Vulkan and Metal. */
    uint32_t cap = q36_parse_env_u32(
        "Q36_VK_PREFILL_CHUNK", Q36_GPU_PREFILL_CHUNK_DEFAULT);
    if (cap < 1) cap = 1;
    return cap;
}

/* SSD streaming prefill is IO-bound: each chunk re-streams close to the
 * whole routed expert set per layer, so expert bytes per token scale as
 * 1/chunk.  Measured on UD-Q4_K_M (ctx512, thermal-gated A/B): chunk 512
 * doubles prefill throughput over the resident-path default of 64.  An
 * explicit --prefill-chunk or Q36_VK_PREFILL_CHUNK still wins. */
static uint32_t q36_engine_gpu_prefill_cap(const q36_engine *e) {
#ifdef Q36_METAL
    if (e->ssd_streaming) {
        uint32_t cap = e->prefill_cap_override ?
            e->prefill_cap_override : q36_default_gpu_prefill_cap();
        uint32_t cache_tokens =
            e->ssd_streaming_cache_experts / Q36_N_EXPERT_USED;
        if (cache_tokens < 1) cache_tokens = 1;
        if (cap > cache_tokens) cap = cache_tokens;
        return cap;
    }
#endif
    if (e->prefill_cap_override) return e->prefill_cap_override;
    if (e->precise_prefill && q36_dist_enabled(&e->distributed) &&
        !getenv("Q36_VK_PREFILL_CHUNK")) return 64;
    if (e->ssd_streaming && !getenv("Q36_VK_PREFILL_CHUNK")) return 512;
    return q36_default_gpu_prefill_cap();
}
#endif

static uint32_t q36_q8k_row_bytes(uint32_t n) {
    return ((n + Q36_QK_K - 1u) / Q36_QK_K) * Q36_Q8_K_BYTES;
}

static uint32_t q36_q8_0_row_bytes(uint32_t n) {
    return ((n + Q36_QK8_0 - 1u) / Q36_QK8_0) * Q36_Q8_0_BYTES;
}

static uint32_t q36_q4_0_row_bytes(uint32_t n) {
    return ((n + Q36_QK4_0 - 1u) / Q36_QK4_0) * Q36_Q4_0_BYTES;
}

const char *q36_kv_cache_type_name(q36_kv_cache_type type) {
    switch (type) {
    case Q36_KV_CACHE_F16: return "f16";
    case Q36_KV_CACHE_Q8_0: return "q8_0";
    case Q36_KV_CACHE_Q4_0: return "q4_0";
    case Q36_KV_CACHE_AUTO: return "auto";
    case Q36_KV_CACHE_E4M3: return "fp8-e4m3";
    default: return "unknown";
    }
}

q36_kv_cache_type q36_default_kv_cache_type_k(q36_backend backend, bool ssd_streaming) {
    if (ssd_streaming || backend == Q36_BACKEND_CPU) return Q36_KV_CACHE_F16;
    return backend == Q36_BACKEND_VULKAN ? Q36_KV_CACHE_AUTO : Q36_KV_CACHE_Q8_0;
}

q36_kv_cache_type q36_default_kv_cache_type_v(q36_backend backend, bool ssd_streaming) {
    if (ssd_streaming || backend == Q36_BACKEND_CPU) return Q36_KV_CACHE_F16;
    return backend == Q36_BACKEND_VULKAN ? Q36_KV_CACHE_AUTO : Q36_KV_CACHE_Q4_0;
}

/* Either explicit flag selects a uniform layout. Keep the historical
 * default for the other half of a partially specified pair. */
static bool q36_resolve_kv(q36_backend backend, q36_kv_cache_type *k, q36_kv_cache_type *v) {
    bool automatic = *k == Q36_KV_CACHE_AUTO && *v == Q36_KV_CACHE_AUTO;
    if (*k == Q36_KV_CACHE_AUTO)
        *k = backend == Q36_BACKEND_CPU ? Q36_KV_CACHE_F16 : Q36_KV_CACHE_Q8_0;
    if (*v == Q36_KV_CACHE_AUTO)
        *v = backend == Q36_BACKEND_CPU ? Q36_KV_CACHE_F16 : Q36_KV_CACHE_Q4_0;
    if (!automatic || backend != Q36_BACKEND_VULKAN) return false;
    switch (g_q36_shape.variant) {
    case Q36_VARIANT_QWEN4_35B:
    case Q36_VARIANT_INKLING:
    case Q36_VARIANT_MUSE:
        *k = Q36_KV_CACHE_Q4_0;
        return true;
    default:
        return false;
    }
}

bool q36_parse_kv_cache_type(const char *s, q36_kv_cache_type *out) {
    if (!s || !out) return false;
    if (!strcmp(s, "f16")) {
        *out = Q36_KV_CACHE_F16;
        return true;
    }
    if (!strcmp(s, "q8_0") || !strcmp(s, "q8_o")) {
        *out = Q36_KV_CACHE_Q8_0;
        return true;
    }
    if (!strcmp(s, "q4_0") || !strcmp(s, "q4_o")) {
        *out = Q36_KV_CACHE_Q4_0;
        return true;
    }
    return false;
}

static uint32_t q36_kv_cache_row_bytes(q36_kv_cache_type type, uint32_t n) {
    switch (type) {
    case Q36_KV_CACHE_F16: return n * (uint32_t)sizeof(uint16_t);
    case Q36_KV_CACHE_Q8_0: return q36_q8_0_row_bytes(n);
    case Q36_KV_CACHE_Q4_0: return q36_q4_0_row_bytes(n);
    default: return 0;
    }
}

static float q36_kv_cache_at(const uint8_t *row, q36_kv_cache_type type, uint32_t i) {
    if (type == Q36_KV_CACHE_F16) {
        const uint16_t *h = (const uint16_t *)row;
        return q36_f16_to_f32(h[i]);
    }
    if (type == Q36_KV_CACHE_Q8_0) {
        const q36_block_q8_0 *b = (const q36_block_q8_0 *)row;
        const q36_block_q8_0 *x = b + i / Q36_QK8_0;
        return q36_f16_to_f32(x->d) * (float)x->qs[i % Q36_QK8_0];
    }
    if (type == Q36_KV_CACHE_Q4_0) {
        const q36_block_q4_0 *b = (const q36_block_q4_0 *)row;
        const q36_block_q4_0 *x = b + i / Q36_QK4_0;
        uint32_t j = i % Q36_QK4_0;
        uint8_t q = x->qs[j % (Q36_QK4_0 / 2u)];
        q = j < Q36_QK4_0 / 2u ? q & 0x0fu : q >> 4;
        return q36_f16_to_f32(x->d) * (float)((int)q - 8);
    }
    return 0.0f;
}

static void q36_kv_cache_store_row(uint8_t *dst, q36_kv_cache_type type, const float *src, uint32_t n) {
    if (type == Q36_KV_CACHE_F16) {
        uint16_t *h = (uint16_t *)dst;
        for (uint32_t i = 0; i < n; i++) h[i] = q36_f32_to_f16(src[i]);
    } else if (type == Q36_KV_CACHE_Q8_0) {
        q36_quant_q8_0(src, dst, (int64_t)n);
    } else if (type == Q36_KV_CACHE_Q4_0) {
        q36_quant_q4_0_kv(src, dst, (int64_t)n);
    }
}

static uint64_t q36_cpu_prefill_scratch_bytes(uint32_t cap) {
    uint64_t total = 0;
    total += (uint64_t)Q36_N_EMBD * 2u * sizeof(float);
    total += (uint64_t)Q36_CPU_SCRATCH_FLOATS * 6u * sizeof(float);
    total += (uint64_t)cap * Q36_N_EMBD * 3u * sizeof(float);
    total += (uint64_t)cap * (Q36_N_HEAD * Q36_N_HEAD_DIM * 2u) * sizeof(float);
    total += (uint64_t)cap * Q36_N_SSM_INNER * 3u * sizeof(float);
    total += (uint64_t)cap * Q36_N_HEAD_KV * (Q36_N_HEAD_DIM + Q36_N_VALUE_DIM) * sizeof(float);
    total += (uint64_t)cap * Q36_N_SSM_CONV_DIM * sizeof(float);
    total += (uint64_t)cap * Q36_N_SSM_DT_RANK * 2u * sizeof(float);
    total += (uint64_t)cap * Q36_N_EXPERT * sizeof(float);
    total += (uint64_t)cap * Q36_N_FF_SHARED * 4u * sizeof(float);
    total += (uint64_t)cap * sizeof(float);
    total += (uint64_t)cap * Q36_MAX_Q8_K_BYTES;
    return total;
}

static void q36_cpu_threads_shutdown(void) {
    pthread_mutex_lock(&q36_cpu_workers_init_mu);
    if (!q36_cpu_workers.initialized) {
        pthread_mutex_unlock(&q36_cpu_workers_init_mu);
        return;
    }
    pthread_mutex_lock(&q36_cpu_workers.submit_mu);
    pthread_mutex_lock(&q36_cpu_workers.mu);
    q36_cpu_workers.shutdown = true;
    q36_cpu_workers.generation++;
    pthread_cond_broadcast(&q36_cpu_workers.work_cv);
    pthread_mutex_unlock(&q36_cpu_workers.mu);
    for (uint32_t i = 1; i < q36_cpu_workers.n_threads; i++) {
        pthread_join(q36_cpu_workers.threads[i], NULL);
    }
    pthread_mutex_unlock(&q36_cpu_workers.submit_mu);
    pthread_cond_destroy(&q36_cpu_workers.done_cv);
    pthread_cond_destroy(&q36_cpu_workers.work_cv);
    pthread_mutex_destroy(&q36_cpu_workers.submit_mu);
    pthread_mutex_destroy(&q36_cpu_workers.mu);
    memset(&q36_cpu_workers, 0, sizeof(q36_cpu_workers));
    pthread_mutex_unlock(&q36_cpu_workers_init_mu);
}

static void *q36_cpu_worker_main(void *arg) {
    uint32_t tid = (uint32_t)(uintptr_t)arg;
    uint32_t seen_generation = 0;
    for (;;) {
        pthread_mutex_lock(&q36_cpu_workers.mu);
        while (seen_generation == q36_cpu_workers.generation && !q36_cpu_workers.shutdown) {
            pthread_cond_wait(&q36_cpu_workers.work_cv, &q36_cpu_workers.mu);
        }
        if (q36_cpu_workers.shutdown) {
            pthread_mutex_unlock(&q36_cpu_workers.mu);
            return NULL;
        }
        seen_generation = q36_cpu_workers.generation;
        q36_parallel_fn fn = q36_cpu_workers.fn;
        void *ctx = q36_cpu_workers.ctx;
        uint64_t n_rows = q36_cpu_workers.n_rows;
        uint32_t n_threads = q36_cpu_workers.active_threads;
        pthread_mutex_unlock(&q36_cpu_workers.mu);

        if (fn && n_threads > 0) {
            uint64_t rows_per_thread = (n_rows + n_threads - 1u) / n_threads;
            uint64_t row0 = (uint64_t)tid * rows_per_thread;
            uint64_t row1 = row0 + rows_per_thread;
            if (row1 > n_rows) row1 = n_rows;
            if (row0 < row1) {
                q36_cpu_parallel_depth++;
                fn(ctx, row0, row1);
                q36_cpu_parallel_depth--;
            }
        }

        pthread_mutex_lock(&q36_cpu_workers.mu);
        q36_cpu_workers.done++;
        if (q36_cpu_workers.done == q36_cpu_workers.n_workers) {
            pthread_cond_signal(&q36_cpu_workers.done_cv);
        }
        pthread_mutex_unlock(&q36_cpu_workers.mu);
    }
}

static void q36_cpu_threads_reserve(uint32_t n_threads) {
    pthread_mutex_lock(&q36_cpu_workers_init_mu);
    if (!q36_cpu_workers.initialized) {
        pthread_mutex_init(&q36_cpu_workers.mu, NULL);
        pthread_mutex_init(&q36_cpu_workers.submit_mu, NULL);
        pthread_cond_init(&q36_cpu_workers.work_cv, NULL);
        pthread_cond_init(&q36_cpu_workers.done_cv, NULL);
        q36_cpu_workers.n_threads = 1;
        q36_cpu_workers.n_workers = 0;
        q36_cpu_workers.initialized = true;
        if (!q36_cpu_workers_atexit) {
            atexit(q36_cpu_threads_shutdown);
            q36_cpu_workers_atexit = true;
        }
    }
    if (n_threads > Q36_CPU_MAX_THREADS) n_threads = Q36_CPU_MAX_THREADS;
    while (q36_cpu_workers.n_threads < n_threads) {
        uint32_t tid = q36_cpu_workers.n_threads;
        if (pthread_create(&q36_cpu_workers.threads[tid], NULL, q36_cpu_worker_main,
                           (void *)(uintptr_t)tid) != 0) {
            break;
        }
        q36_cpu_workers.n_threads++;
        q36_cpu_workers.n_workers = q36_cpu_workers.n_threads - 1u;
    }
    pthread_mutex_unlock(&q36_cpu_workers_init_mu);
}

static void q36_parallel_for_rows(uint64_t n_rows,
                                  uint64_t min_parallel_rows,
                                  uint32_t requested_threads,
                                  q36_parallel_fn fn,
                                  void *ctx) {
    uint32_t n_threads;
    uint64_t rows_per_thread;
    uint64_t main_row1;
    if (!fn || n_rows == 0) return;
    if (requested_threads <= 1 || n_rows < min_parallel_rows || q36_cpu_parallel_depth > 0) {
        fn(ctx, 0, n_rows);
        return;
    }
    q36_cpu_threads_reserve(requested_threads);
    n_threads = q36_cpu_workers.n_threads;
    if (n_threads > requested_threads) n_threads = requested_threads;
    if (n_threads <= 1) {
        fn(ctx, 0, n_rows);
        return;
    }

    pthread_mutex_lock(&q36_cpu_workers.submit_mu);
    pthread_mutex_lock(&q36_cpu_workers.mu);
    q36_cpu_workers.fn = fn;
    q36_cpu_workers.ctx = ctx;
    q36_cpu_workers.n_rows = n_rows;
    q36_cpu_workers.active_threads = n_threads;
    q36_cpu_workers.done = 0;
    q36_cpu_workers.generation++;
    pthread_cond_broadcast(&q36_cpu_workers.work_cv);
    rows_per_thread = (n_rows + n_threads - 1u) / n_threads;
    main_row1 = rows_per_thread > n_rows ? n_rows : rows_per_thread;
    pthread_mutex_unlock(&q36_cpu_workers.mu);

    q36_cpu_parallel_depth++;
    fn(ctx, 0, main_row1);
    q36_cpu_parallel_depth--;

    pthread_mutex_lock(&q36_cpu_workers.mu);
    while (q36_cpu_workers.done < q36_cpu_workers.n_workers) {
        pthread_cond_wait(&q36_cpu_workers.done_cv, &q36_cpu_workers.mu);
    }
    pthread_mutex_unlock(&q36_cpu_workers.mu);
    pthread_mutex_unlock(&q36_cpu_workers.submit_mu);
}

static bool q36_backend_uses_graph(q36_backend backend) {
    return backend == Q36_BACKEND_VULKAN || backend == Q36_BACKEND_METAL;
}

static bool q36_backend_supports_ssd_streaming(q36_backend backend) {
    return q36_backend_uses_graph(backend);
}


static bool q36_engine_uses_qwen3_runtime(const q36_engine *e) {
    return e->variant==Q36_VARIANT_35B_A3B || e->variant==Q36_VARIANT_27B;
}

static bool q36_engine_uses_vulkan_runtime(const q36_engine *e) {
    return e && q36_engine_uses_qwen3_runtime(e) && q36_backend_uses_graph(e->backend);
}

static void q36_die(const char *msg) {
    fprintf(stderr, "q36: %s\n", msg);
    exit(1);
}

static void q36_die_errno(const char *what, const char *path) {
    fprintf(stderr, "q36: %s '%s': %s\n", what, path, strerror(errno));
    exit(1);
}

static void *xmalloc(size_t n) {
    void *p = malloc(n ? n : 1);
    if (!p) q36_die("out of memory");
    return p;
}

static void *xcalloc(size_t n, size_t size) {
    void *p = calloc(n ? n : 1, size ? size : 1);
    if (!p) q36_die("out of memory");
    return p;
}

static void *xrealloc(void *ptr, size_t n) {
    void *p = realloc(ptr, n ? n : 1);
    if (!p) q36_die("out of memory");
    return p;
}

static void *xmalloc_zeroed(size_t n, size_t size) {
    return xcalloc(n, size);
}

static char *q36_strdup(const char *s) {
    size_t n = strlen(s) + 1;
    char *out = xmalloc(n);
    memcpy(out, s, n);
    return out;
}

static double q36_now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1.0e-9;
}

static bool q36_str_eq(q36_str a, q36_str b) {
    return a.len == b.len && memcmp(a.ptr, b.ptr, a.len) == 0;
}

static bool q36_streq(q36_str s, const char *z) {
    size_t n = strlen(z);
    return s.len == n && memcmp(s.ptr, z, n) == 0;
}

static bool q36_str_contains(q36_str s, const char *needle) {
    size_t n = strlen(needle);
    if (!n || n > s.len) return false;
    for (uint64_t i = 0; i <= s.len - n; i++) {
        if (!memcmp(s.ptr + i, needle, n)) return true;
    }
    return false;
}

static uint64_t hash_bytes(const void *ptr, uint64_t len) {
    const uint8_t *p = ptr;
    uint64_t h = 1469598103934665603ull;
    for (uint64_t i = 0; i < len; i++) {
        h ^= p[i];
        h *= 1099511628211ull;
    }
    return h;
}

static const char *q36_log_color_code(q36_log_type type) {
    switch (type) {
    case Q36_LOG_PREFILL:
    case Q36_LOG_TIMING:
        return "\x1b[36m";
    case Q36_LOG_GENERATION:
    case Q36_LOG_OK:
        return "\x1b[32m";
    case Q36_LOG_KVCACHE:
        return "\x1b[33m";
    case Q36_LOG_TOOL:
        return "\x1b[90m";
    case Q36_LOG_WARNING:
        return "\x1b[38;5;208m";
    case Q36_LOG_ERROR:
        return "\x1b[31m";
    default:
        return "";
    }
}

bool q36_log_is_tty(FILE *fp) {
    int fd = fileno(fp);
    return fd >= 0 && isatty(fd) != 0;
}

void q36_log(FILE *fp, q36_log_type type, const char *fmt, ...) {
    va_list ap;
    const bool colorize = type != Q36_LOG_DEFAULT && q36_log_is_tty(fp);
    va_start(ap, fmt);
    if (colorize) fputs(q36_log_color_code(type), fp);
    vfprintf(fp, fmt, ap);
    if (colorize) fputs("\x1b[0m", fp);
    va_end(ap);
}

const char *q36_backend_name(q36_backend backend) {
    switch (backend) {
    case Q36_BACKEND_VULKAN: return "vulkan";
    case Q36_BACKEND_METAL: return "metal";
    case Q36_BACKEND_CPU: return "cpu";
    default: return "unknown";
    }
}

bool q36_think_mode_enabled(q36_think_mode mode) {
    return mode != Q36_THINK_NONE;
}

const char *q36_think_mode_name(q36_think_mode mode) {
    switch (mode) {
    case Q36_THINK_MINIMAL: return "minimal";
    case Q36_THINK_NONE: return "none";
    case Q36_THINK_HIGH: return "high";
    case Q36_THINK_MAX: case Q36_THINK_NATIVE_MAX: return "max";
    case Q36_THINK_LOW: return "low";
    case Q36_THINK_MEDIUM: return "medium";
    case Q36_THINK_XHIGH: return "xhigh";
    default: return "unknown";
    }
}

bool q36_parse_think_option(const char *name, q36_think_mode *mode) {
    if (!strcmp(name, "nothink")) *mode = Q36_THINK_NONE;
    else if (!strcmp(name, "think")) *mode = Q36_THINK_HIGH;
    else if (!strncmp(name, "think-", 6)) {
        for (int i = Q36_THINK_HIGH; i <= Q36_THINK_MINIMAL; i++) {
            if (strcmp(name + 6, q36_think_mode_name(i))) continue;
            *mode = i;
            return true;
        }
        return false;
    } else return false;
    return true;
}

/* Resolve native aliases before applying the long-context Think Max limit. */
q36_think_mode q36_model_think_mode(q36_engine *e, q36_think_mode mode) {
    if (mode == Q36_THINK_NATIVE_MAX) mode = Q36_THINK_MAX;
    if (q36_engine_is_nemochonk(e)) {
        if (mode == Q36_THINK_MEDIUM) return Q36_THINK_HIGH;
        if (mode == Q36_THINK_MAX || mode == Q36_THINK_XHIGH) return Q36_THINK_NATIVE_MAX;
    }
    if (q36_engine_is_qwen4(e)) {
        if (mode == Q36_THINK_MEDIUM) return Q36_THINK_HIGH;
        if (mode == Q36_THINK_MAX) return Q36_THINK_XHIGH;
    }
    if (q36_engine_is_inkling(e)) return mode == Q36_THINK_MAX ? Q36_THINK_XHIGH : mode;
    if (q36_engine_is_muse(e) && mode == Q36_THINK_MAX) return Q36_THINK_XHIGH;
    return mode == Q36_THINK_MINIMAL ? Q36_THINK_LOW : mode;
}

const char *q36_qwen38_effort_instruction(q36_think_mode mode) {
    if (mode == Q36_THINK_LOW)
        return "Reasoning effort is set to low. Keep your thinking brief and focused, moving directly to the conclusion without unnecessary elaboration.";
    if (mode == Q36_THINK_MEDIUM || mode == Q36_THINK_NONE) return NULL;
    return "Reasoning effort is set to xhigh. Please think carefully through the task, validate key assumptions, consider plausible alternatives, and prioritize correctness, consistency, and clarity in the final answer.";
}

q36_think_mode q36_qwen38_mode_for_budget(int budget) {
    if (budget <= 8000) return Q36_THINK_LOW;
    if (budget <= 16000) return Q36_THINK_MEDIUM;
    if (budget <= 24000) return Q36_THINK_HIGH;
    return Q36_THINK_XHIGH;
}

int q36_think_close_rank_limit(int think_tokens, int start_tokens) {
    if (think_tokens < start_tokens || start_tokens <= 0) return 0;
    int64_t elapsed = (int64_t)think_tokens - start_tokens;
    if (start_tokens < 8000) {
        if (elapsed * 100 >= (int64_t)start_tokens * 98) return 64;
        if (elapsed * 100 >= (int64_t)start_tokens * 95) return 32;
        if (elapsed * 100 >= (int64_t)start_tokens * 90) return 16;
        if (elapsed * 100 >= (int64_t)start_tokens * 80) return 8;
        if (elapsed >= 4096) return 5;
        if (elapsed >= 2048) return 4;
        if (elapsed >= 1024) return 3;
        if (elapsed >= 512) return 2;
        return 1;
    }
    int64_t window = start_tokens / 2;
    if (window > 8192) window = 8192;
    if (elapsed * 4 >= window * 5) return 256;
    if (elapsed * 8 >= window * 9) return 128;
    if (elapsed >= window) return 64;
    if (elapsed * 16 >= window * 15) return 32;
    if (elapsed * 8 >= window * 7) return 16;
    if (elapsed * 4 >= window * 3) return 8;
    int64_t rank5 = window * 3 / 4;
    if (rank5 > 4096) rank5 = 4096;
    if (elapsed >= rank5) return 5;
    int64_t rank4 = window / 2;
    if (rank4 > 2048) rank4 = 2048;
    if (elapsed >= rank4) return 4;
    int64_t rank3 = window / 4;
    if (rank3 > 1024) rank3 = 1024;
    if (elapsed >= rank3) return 3;
    int64_t rank2 = window / 8;
    if (rank2 > 512) rank2 = 512;
    if (elapsed >= rank2) return 2;
    return 1;
}

const char *q36_think_max_prefix(void) {
    return Q36_REASONING_EFFORT_MAX_PREFIX;
}

uint32_t q36_think_max_min_context(void) {
    return Q36_THINK_MAX_MIN_CONTEXT;
}

q36_think_mode q36_think_mode_for_context(q36_think_mode mode, int ctx_size) {
    if (mode == Q36_THINK_MAX && ctx_size < (int)Q36_THINK_MAX_MIN_CONTEXT) {
        return Q36_THINK_HIGH;
    }
    return mode;
}

static uint64_t q36_metal_attention_scratch_bytes(
        uint32_t ctx, uint32_t cap,
        q36_kv_cache_type cache_type_k,
        q36_kv_cache_type cache_type_v) {
#ifdef Q36_METAL
    uint64_t bytes;
    const char *gqa_env = getenv("Q36_METAL_ATTN_GQA");
    const char *split_env = getenv("Q36_METAL_ATTN_SPLIT");
    const bool gqa = !gqa_env || !gqa_env[0] || gqa_env[0] != '0';
    const bool split = !split_env || !split_env[0] || split_env[0] != '0';
    const bool compact = cache_type_k == Q36_KV_CACHE_Q8_0 &&
                         cache_type_v == Q36_KV_CACHE_Q4_0;

    if (!compact) return (uint64_t)cap * Q36_N_HEAD * ctx * sizeof(float);

    /* Up to 1024 keys Metal uses the dense parallel kernel.  Above that,
     * normal multi-token prefill uses one partial per 4096-key GQA group;
     * a one-token tail/decode uses split-K partials.  Size for each path so
     * compacting this buffer cannot change kernel selection or numerics. */
    const uint32_t prefix = ctx < 1024u ? ctx : 1024u;
    const uint32_t prefix_rows = cap < prefix ? cap : prefix;
    bytes = (uint64_t)prefix_rows * Q36_N_HEAD * prefix * sizeof(float);
    if (gqa) {
        uint64_t grouped = (uint64_t)cap * Q36_N_HEAD *
            ((ctx + 4095u) / 4096u) * (Q36_N_HEAD_DIM + 2u) * sizeof(float);
        if (grouped > bytes) bytes = grouped;
    } else if (split) {
        uint64_t grouped = (uint64_t)cap * Q36_N_HEAD *
            ((ctx + 511u) / 512u) * (Q36_N_HEAD_DIM + 2u) * sizeof(float);
        if (grouped > bytes) bytes = grouped;
    } else {
        uint64_t dense = (uint64_t)cap * Q36_N_HEAD * ctx * sizeof(float);
        if (dense > bytes) bytes = dense;
    }
    if (split) {
        uint64_t tail = (uint64_t)Q36_N_HEAD *
            ((ctx + 511u) / 512u) * (Q36_N_HEAD_DIM + 2u) * sizeof(float);
        if (tail > bytes) bytes = tail;
    } else {
        uint64_t dense_rows = (uint64_t)Q36_N_HEAD * ctx * sizeof(float);
        if (dense_rows > bytes) bytes = dense_rows;
    }
    return bytes;
#else
    (void)cache_type_k;
    (void)cache_type_v;
    return (uint64_t)cap * Q36_N_HEAD * ctx * sizeof(float);
#endif
}

static uint64_t q36_vulkan_scratch_bytes(
        q36_backend backend, uint32_t ctx, uint32_t cap,
        q36_kv_cache_type cache_type_k,
        q36_kv_cache_type cache_type_v) {
    uint64_t bytes = 0;
    uint64_t metal_attention_bytes = backend == Q36_BACKEND_METAL ?
        q36_metal_attention_scratch_bytes(
            ctx, cap, cache_type_k, cache_type_v) : 0;
    bytes += (uint64_t)cap * Q36_N_EMBD * 5u * sizeof(float);
    bytes += (uint64_t)Q36_N_EMBD * sizeof(float);
    if (backend != Q36_BACKEND_METAL) {
        bytes += (uint64_t)cap *
                 ((Q36_N_EMBD + Q36_QK_K - 1u) / Q36_QK_K) *
                 Q36_VK_Q8_K_BYTES;
    }
    bytes += (uint64_t)cap *
             (Q36_N_HEAD * Q36_N_HEAD_DIM * 4u +
              (backend == Q36_BACKEND_METAL ? 0u : Q36_N_HEAD_KV) *
                  (Q36_N_HEAD_DIM + Q36_N_VALUE_DIM)) *
             sizeof(float);
    bytes += (uint64_t)cap * Q36_N_SSM_INNER *
             (backend == Q36_BACKEND_METAL ? 1u :
              Q36_MODEL_DENSE ? 0u : 3u) * sizeof(float);
    {
        uint64_t recurrent_aux_bytes = (uint64_t)cap *
            (Q36_N_SSM_CONV_DIM + Q36_N_SSM_DT_RANK * 4u) * sizeof(float);
        if ((!Q36_MODEL_DENSE && backend != Q36_BACKEND_METAL) ||
            (backend == Q36_BACKEND_METAL &&
             metal_attention_bytes < recurrent_aux_bytes)) {
            bytes += recurrent_aux_bytes;
        }
    }
    if (backend == Q36_BACKEND_METAL && Q36_MODEL_DENSE) {
        const uint64_t dense_ffn_panel_bytes =
            (uint64_t)cap * Q36_N_FF_SHARED * sizeof(float);
        const uint64_t reusable_panels = metal_attention_bytes /
            dense_ffn_panel_bytes > 2u ? 2u :
            metal_attention_bytes / dense_ffn_panel_bytes;
        /* Attention/recurrent scratch is dead before dense FFN starts.  Reuse
         * it for as many complete FFN panels as it can hold. */
        bytes += (2u - reusable_panels) * dense_ffn_panel_bytes;
    } else if (backend != Q36_BACKEND_METAL) {
        bytes += (uint64_t)cap *
                 (Q36_N_FF_SHARED * 2u +
                  (Q36_MODEL_DENSE ? 0u :
                   Q36_N_EXPERT + Q36_N_EXPERT_USED * 2u + Q36_N_EMBD + 1u)) *
                 sizeof(float);
    }
    bytes += (uint64_t)Q36_N_VOCAB * sizeof(float);
    if (backend == Q36_BACKEND_METAL) {
        bytes += metal_attention_bytes;
    } else {
        bytes += (uint64_t)cap * Q36_N_HEAD *
                 ((ctx + 8191u) / 8192u) *
                 (Q36_N_HEAD_DIM + 2u) * sizeof(float);
    }
    return bytes;
}

#if !defined(Q36_NO_GPU) && !defined(Q36_METAL)
static uint64_t ink_vk_scratch_bytes(unsigned nt,unsigned context,unsigned fmt);
#endif
static uint64_t ink_vk_rows(unsigned n) {
    return ((uint64_t)n+31)&~31ull;
}

static uint32_t ink_kv_row_bytes(q36_kv_cache_type k, q36_kv_cache_type v) {
    return q36_kv_cache_row_bytes(k,1024) + q36_kv_cache_row_bytes(v,1024);
}

static unsigned muse_batch(unsigned requested,unsigned ctx) {
    if (!requested) requested=ctx<=32768 ? 512 : 128;
    if (requested>MUSE_BATCH_MAX) requested=MUSE_BATCH_MAX;
    return requested<ctx ? requested : ctx;
}

static size_t muse_prompt_bytes(unsigned ring,unsigned row,bool draft) {
    size_t bytes=(size_t)(MUSE_LAYERS*3/4)*ring*row;
    if (draft) bytes+=(size_t)DF_L*(ring+DF_MAX)*4*DF_K;
    return bytes;
}

/* Subdivide long attention for occupancy while bounding partial sums to
 * 2048 query/span pairs. Small contexts only need one pass. */
static unsigned muse_partial_bytes(unsigned n,unsigned ctx) {
    unsigned spans=(ctx+511)/512;
    if (spans>2048/n) spans=2048/n;
    return n*spans*MUSE_H*(MUSE_HD+2)*sizeof(float);
}

static unsigned ink_vk_batch(unsigned requested) {
    return requested && requested<512 ? requested : 512;
}

static uint64_t q36_q4_index_bytes(uint32_t tokens, bool fp8) {
    return 3*128*sizeof(float)+(uint64_t)(tokens/4)*128*(fp8 ? 1 : sizeof(float));
}

enum { Q36_Q4_SPAN = 128, Q36_Q4_SPAN_BATCH = 256 };

static uint64_t q36_q4_score_bytes(uint32_t ctx, uint32_t rows, bool qwen4,
                                   uint32_t *score_stride, uint32_t *span_stride) {
    uint32_t selected=ctx<2051 ? ctx : 2051;
    uint32_t score=(ctx/4+1)*sizeof(float);
    uint32_t span=((selected+Q36_Q4_SPAN-1)/Q36_Q4_SPAN)*Q36_N_HEAD*258*sizeof(float);
    if (qwen4) {
        score=(score+15u)&~15u;
        uint32_t limit=score>span ? score : span;
        /* QSA refinement needs a score and an error bound per block. */
        score=score<=limit/2 ? 2*score : limit;
    } else if (score<65536) score=65536;
    if (score_stride) *score_stride=score;
    if (span_stride) *span_stride=span;
    uint64_t index_bytes=(uint64_t)rows*score;
    uint64_t span_bytes=(uint64_t)(rows<Q36_Q4_SPAN_BATCH ? rows : Q36_Q4_SPAN_BATCH)*span;
    return index_bytes>span_bytes ? index_bytes : span_bytes;
}

/* A row keeps the residual, shared result, router logits, and one
 * quantized UP and one DOWN result per route until the ordered sum. */
enum {
    NC_ROUTE_TILE=32, NC_TILE=8, NC_MID=NC_TILE*NC_DENSE, NC_PACKED=NC_MID/256*Q36_VK_Q8_K_BYTES,
    NC_LATENT_Q=(NC_LATENT/256*Q36_VK_Q8_K_BYTES+255)&~255,
    NC_UP_Q=(NC_F/256*Q36_VK_Q8_K_BYTES+255)&~255,
    NC_BATCH_BYTES=(4*NC_D+2*NC_E)*4+NC_LATENT_Q+NC_USED*(NC_UP_Q+4*NC_LATENT)
};

static unsigned nc_batch(unsigned cap,unsigned ctx) {
    if (!cap) cap=q36_parse_env_u32("Q36_VK_PREFILL_CHUNK",NC_MAX_BATCH);
    if (cap>NC_MAX_BATCH) cap=NC_MAX_BATCH;
    return cap<ctx ? cap : ctx;
}

static unsigned nc_score_count(unsigned ctx) {
    unsigned n=NC_TILE*NC_H*NC_TOP;
    return n<ctx ? ctx : n;
}

static q36_context_memory context_memory(
        const q36_engine *e,
        q36_backend backend,
        int ctx_size,
        uint32_t prefill_chunk,
        q36_kv_cache_type cache_type_k,
        q36_kv_cache_type cache_type_v,
        unsigned dflash_width) {
    q36_context_memory m = {0};
    uint32_t cpu_prefill_cap = q36_default_cpu_prefill_cap();
#ifndef Q36_NO_GPU
    uint32_t gpu_prefill_cap = q36_default_gpu_prefill_cap();
#endif
    if (ctx_size <= 0) return m;
    bool hybrid = q36_resolve_kv(backend, &cache_type_k, &cache_type_v);
    if (g_q36_shape.variant==Q36_VARIANT_NEMOCHONK) {
        m.prefill_cap=backend==Q36_BACKEND_VULKAN ? nc_batch(prefill_chunk,ctx_size) : 1;
        m.raw_cap=ctx_size;
        m.raw_bytes=(uint64_t)ctx_size*NC_SPARSE*(backend==Q36_BACKEND_VULKAN ? NC_FP8_ROW : NC_ROW*2);
        m.compressed_bytes=(NC_L-NC_SPARSE)*NC_REC*sizeof(float);
        m.scratch_bytes=(2*NC_VOCAB+NC_TOP)*sizeof(float);
        if (backend==Q36_BACKEND_VULKAN) m.scratch_bytes+=4*(NC_VOCAB+nc_score_count(ctx_size)+(NC_TILE-1)*NC_TOP+
            NC_ROUTE_TILE*(NC_D+2*NC_LATENT)+NC_TILE*(NC_D+NC_CONV+NC_INNER+4*NC_G+NC_Q)+NC_PACKED/4+
            NC_TILE*(NC_ID*(1+NC_IH)+NC_IH)+NC_MID)+(uint64_t)m.prefill_cap*NC_BATCH_BYTES;
        m.total_bytes=m.raw_bytes+m.compressed_bytes+m.scratch_bytes;
        return m;
    }
    if (g_q36_shape.variant==Q36_VARIANT_MUSE) {
        uint32_t window=ctx_size<MUSE_WINDOW ? ctx_size : MUSE_WINDOW;
        m.prefill_cap=1;
        m.raw_cap=ctx_size;
        uint32_t row=q36_kv_cache_row_bytes(cache_type_k,MUSE_K)+
                     q36_kv_cache_row_bytes(cache_type_v,MUSE_K);
        if (hybrid) row=4*MUSE_K;
        m.scratch_bytes=(2ull*MUSE_VOCAB+ctx_size)*sizeof(float);
        if (backend==Q36_BACKEND_VULKAN) {
            unsigned n=muse_batch(prefill_chunk,ctx_size);
            m.prefill_cap=n;
            window=MUSE_WINDOW+n-1;
            if (window>(unsigned)ctx_size) window=ctx_size;
            m.scratch_bytes=4ull*(3*MUSE_VOCAB+n*(3*MUSE_D+MUSE_Q+2*MUSE_K+3*MUSE_F+MUSE_HD))+
                            n*(MUSE_F/256)*Q36_VK_Q8_K_BYTES+muse_partial_bytes(n,ctx_size);
            unsigned width=dflash_width;
            if (width>n) width=n;
            if (width>1) {
                m.raw_bytes=4ull*DF_L*(DF_RING+n-1)*DF_K;
                m.scratch_bytes+=4ull*(n*DF_L*MUSE_D+MUSE_D+(width-1)*MUSE_VOCAB+
                                      width*(DF_SCORE+DF_CONV+DF_RANK));
            }
            if ((unsigned)ctx_size>window) m.raw_bytes+=muse_prompt_bytes(window,row,width>1);
        }
        uint64_t global = hybrid ? 2*q36_muse_global_bytes(ctx_size) : (uint64_t)ctx_size*row;
        m.raw_bytes+=(MUSE_LAYERS/4)*(global+3ull*window*row);
        m.total_bytes=m.raw_bytes+m.scratch_bytes;
        return m;
    }
    if (g_q36_shape.variant == Q36_VARIANT_INKLING) {
        uint32_t window = ctx_size < 1024 ? (uint32_t)ctx_size : 1024;
        m.prefill_cap = 1;
        m.raw_cap = ctx_size;
        uint32_t row = ink_kv_row_bytes(cache_type_k,cache_type_v);
        m.raw_bytes = (8ull*ctx_size + 40ull*window)*row;
        m.compressed_bytes = 48ull*(2*1024+2*2304)*3*sizeof(float);
        m.scratch_bytes = (2ull*Q36_N_VOCAB + ctx_size)*sizeof(float);
        if (backend == Q36_BACKEND_VULKAN) {
            m.prefill_cap=ink_vk_batch(prefill_chunk);
            if (m.prefill_cap>(unsigned)ctx_size) m.prefill_cap=ctx_size;
            unsigned ring=1024+(m.prefill_cap<32 ? m.prefill_cap : 32)-1;
            if (ring>(unsigned)ctx_size) ring=ctx_size;
            unsigned local = hybrid ? ink_kv_row_bytes(Q36_KV_CACHE_Q8_0,Q36_KV_CACHE_Q8_0) : row;
            m.raw_bytes=8*ink_vk_rows(ctx_size)*row + 40*ink_vk_rows(ring)*local;
#if !defined(Q36_NO_GPU) && !defined(Q36_METAL)
            m.scratch_bytes=ink_vk_scratch_bytes(m.prefill_cap,ctx_size,cache_type_k+3*cache_type_v);
#endif
        }
        m.total_bytes = m.raw_bytes + m.compressed_bytes + m.scratch_bytes;
        return m;
    }
    if (q36_variant_is_qwen4(g_q36_shape.variant)) {
        m.prefill_cap = 1;
        if (backend == Q36_BACKEND_VULKAN) {
            m.prefill_cap = prefill_chunk ? prefill_chunk : g_q36_shape.variant == Q36_VARIANT_QWEN4_35B ? Q36_GPU_QWEN4_BATCH_DEFAULT : 1;
            uint32_t limit=g_q36_shape.variant==Q36_VARIANT_QWEN4_35B ? Q36_GPU_QWEN4_BATCH_MAX : 32;
            if (m.prefill_cap>limit) m.prefill_cap=limit;
            if (m.prefill_cap > (uint32_t)ctx_size) m.prefill_cap = ctx_size;
        }
        m.raw_cap = ctx_size;
        uint32_t kv = backend == Q36_BACKEND_VULKAN ?
            q36_kv_cache_row_bytes(cache_type_k,512) + q36_kv_cache_row_bytes(cache_type_v,512) :
            1024*sizeof(uint16_t);
        uint64_t index_bytes=(uint64_t)ctx_size*128*sizeof(float);
        if (backend==Q36_BACKEND_VULKAN && g_q36_shape.variant==Q36_VARIANT_QWEN4_35B) {
            const char *cache=getenv("Q36_VK_FLASH_QSA_CACHE");
            if (!cache || strcmp(cache,"0")) index_bytes=q36_q4_index_bytes(ctx_size,hybrid);
        }
        /* Vulkan owns only the local layer slice. The embedded predictor
         * adds one attention cache on the stage that runs it. */
        bool gpu = e && backend == Q36_BACKEND_VULKAN;
        uint32_t first = gpu ? e->layer_start : 0;
        uint32_t end = gpu ? e->layer_end + 1 : Q36_N_LAYER;
        uint32_t full = end / 4 - first / 4;
        uint64_t recurrent = end - first - full;
        m.raw_bytes = (full + (gpu && e->q4_mtp)) * ((uint64_t)ctx_size*kv + index_bytes);
        m.compressed_bytes = recurrent * (Q36_N_SSM_DT_RANK * 128 * 128 + 3 * Q36_N_SSM_CONV_DIM) * sizeof(float);
        if (first <= 1 && end > 1) m.compressed_bytes += 9u * 4 * Q36_N_EMBD * sizeof(float);
        m.scratch_bytes=2ull*248320*sizeof(float) + 10240u*16;
        if (backend==Q36_BACKEND_VULKAN) {
            uint32_t cap=m.prefill_cap>1 ? 8 : 1;
            while (cap<m.prefill_cap) cap*=2;
            bool qwen4=g_q36_shape.variant==Q36_VARIANT_QWEN4_35B;
            uint32_t buffers=qwen4 && cap>1 ? 8 : 21;
            m.scratch_bytes=2ull*248320*sizeof(float)+(16u<<20)+(uint64_t)cap*buffers*65536+
                q36_q4_score_bytes(ctx_size,cap,qwen4,NULL,NULL);
        }
        m.total_bytes = m.raw_bytes + m.compressed_bytes + m.scratch_bytes;
        return m;
    }
#ifndef Q36_NO_GPU
    m.prefill_cap = q36_backend_uses_graph(backend) ? gpu_prefill_cap : cpu_prefill_cap;
#else
    m.prefill_cap = cpu_prefill_cap;
#endif
    if (prefill_chunk != 0) m.prefill_cap = prefill_chunk;
    m.raw_cap = q36_backend_uses_graph(backend) ? (uint32_t)ctx_size : 0;
    m.comp_cap = 0;
    if (q36_backend_uses_graph(backend)) {
        uint64_t full_layers = Q36_N_LAYER / Q36_FULL_ATTENTION_INTERVAL;
        uint64_t recurrent_layers = Q36_N_LAYER - full_layers;
        uint64_t k_row = q36_kv_cache_row_bytes(cache_type_k,
                                                Q36_N_HEAD_KV * Q36_N_HEAD_DIM);
        uint64_t v_row = q36_kv_cache_row_bytes(cache_type_v,
                                                Q36_N_HEAD_KV * Q36_N_VALUE_DIM);
        m.raw_bytes = full_layers * (uint64_t)ctx_size * (k_row + v_row);
        m.compressed_bytes = recurrent_layers *
                             ((uint64_t)(Q36_N_SSM_CONV - 1u) *
                                  Q36_N_SSM_CONV_DIM * sizeof(float) +
                              (uint64_t)Q36_N_SSM_STATE * Q36_N_SSM_STATE *
                                  Q36_N_SSM_DT_RANK * sizeof(float));
        m.scratch_bytes = q36_vulkan_scratch_bytes(
            backend, (uint32_t)ctx_size, m.prefill_cap,
            cache_type_k, cache_type_v);
    } else {
        m.raw_bytes = (uint64_t)Q36_N_LAYER * Q36_N_HEAD_KV *
                      Q36_N_HEAD_DIM * (uint64_t)ctx_size * sizeof(float);
        m.compressed_bytes = (uint64_t)Q36_N_LAYER * Q36_N_SSM_STATE *
                             Q36_N_SSM_GROUP * sizeof(float);
        m.scratch_bytes = q36_cpu_prefill_scratch_bytes(m.prefill_cap);
    }
    m.total_bytes = m.raw_bytes + m.compressed_bytes + m.scratch_bytes;
    return m;
}

/* The worker keeps one previous state. The coordinator can also have
 * an unconfirmed prefix in flight while the worker commits a token. */
static unsigned nc_banks(const q36_engine *e) {
    if (e->nc_draft) return e->ssd_streaming ? 2 : 3;
    return q36_dist_nano_worker_mtp(e->dist) ? 2 : 1;
}

/* A resident NemoChonk stage allocates history only for its own layers.
 * Both stages have their own scratch buffers and sparse selection workspace. */
q36_context_memory q36_engine_context_memory(const q36_engine *e, int ctx_size, uint32_t prefill_chunk) {
    if (e->nc) prefill_chunk=e->activation_dump_prefix ? 1 : e->prefill_cap_override;
    q36_context_memory m=context_memory(e,e->backend,ctx_size,prefill_chunk,
            e->hybrid_kv ? Q36_KV_CACHE_AUTO : e->cache_type_k,
            e->hybrid_kv ? Q36_KV_CACHE_AUTO : e->cache_type_v,g_q36_shape.dflash_width);
    if (!e->nc || e->backend!=Q36_BACKEND_VULKAN || ctx_size<=0) return m;
    m.raw_bytes=m.compressed_bytes=0;
    for (unsigned i=e->layer_start;i<=e->layer_end;i++) {
        if (e->weights.layer[i].kind==Q36_LAYER_RECURRENT) m.compressed_bytes+=NC_REC*4;
        else m.raw_bytes+=(uint64_t)ctx_size*NC_FP8_ROW;
    }
    uint64_t recurrent=m.compressed_bytes/(NC_REC*4);
    m.scratch_bytes+=recurrent*(nc_banks(e)-1)*(NC_INNER*NC_K+NC_CONV)*4;
    if (e->nc_draft) {
        q36_context_memory draft=q36_engine_context_memory(e->nc_draft,ctx_size,NC_TILE);
        m.scratch_bytes+=draft.scratch_bytes+(e->ssd_streaming ? 2 : 5)*NC_D*4;
        m.raw_bytes+=draft.raw_bytes;
    }
    m.total_bytes=m.raw_bytes+m.compressed_bytes+m.scratch_bytes;
    return m;
}

q36_context_memory q36_context_memory_estimate_configured(
        q36_backend backend, int ctx_size, uint32_t prefill_chunk,
        q36_kv_cache_type k, q36_kv_cache_type v) {
    return context_memory(NULL,backend,ctx_size,prefill_chunk,k,v,g_q36_shape.dflash_width);
}

q36_context_memory q36_context_memory_estimate(q36_backend backend, int ctx_size) {
    return q36_context_memory_estimate_configured(
            backend, ctx_size, 0,
            q36_default_kv_cache_type_k(backend, false),
            q36_default_kv_cache_type_v(backend, false));
}

q36_context_memory q36_context_memory_estimate_with_prefill(q36_backend backend,
                                                            int ctx_size,
                                                            uint32_t prefill_chunk) {
    return q36_context_memory_estimate_configured(
            backend, ctx_size, prefill_chunk,
            q36_default_kv_cache_type_k(backend, false),
            q36_default_kv_cache_type_v(backend, false));
}

void q36_tokens_push(q36_tokens *tv, int token) {
    if (tv->len == tv->cap) {
        tv->cap = tv->cap ? tv->cap * 2 : 64;
        tv->v = xrealloc(tv->v, (size_t)tv->cap * sizeof(tv->v[0]));
    }
    tv->v[tv->len++] = token;
}

void q36_tokens_free(q36_tokens *tv) {
    free(tv->v);
    memset(tv, 0, sizeof(*tv));
}

void q36_tokens_copy(q36_tokens *dst, const q36_tokens *src) {
    dst->len = 0;
    for (int i = 0; i < src->len; i++) q36_tokens_push(dst, src->v[i]);
}

bool q36_tokens_starts_with(const q36_tokens *tokens, const q36_tokens *prefix) {
    if (!tokens || !prefix || prefix->len > tokens->len) return false;
    for (int i = 0; i < prefix->len; i++) {
        if (tokens->v[i] != prefix->v[i]) return false;
    }
    return true;
}

static float q36_f16_to_f32(uint16_t h) {
    return q36_quant_f16_to_f32(h);
}

static uint16_t q36_f32_to_f16(float f) {
    return q36_quant_f32_to_f16(f);
}

float q36_quant_f16_to_f32(uint16_t h) {
    const uint32_t sign = ((uint32_t)h & 0x8000u) << 16;
    uint32_t exp = ((uint32_t)h >> 10) & 0x1fu;
    uint32_t mant = (uint32_t)h & 0x03ffu;
    uint32_t bits;
    float out;

    if (exp == 0) {
        if (mant == 0) bits = sign;
        else {
            exp = 1;
            while ((mant & 0x0400u) == 0) {
                mant <<= 1;
                exp--;
            }
            mant &= 0x03ffu;
            bits = sign | ((exp + 112u) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7f800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    memcpy(&out, &bits, sizeof(out));
    return out;
}

uint16_t q36_quant_f32_to_f16(float f) {
    const float scale_to_inf = 0x1.0p+112f;
    const float scale_to_zero = 0x1.0p-110f;
    uint32_t w;
    uint32_t out;
    float base;

    memcpy(&w, &f, sizeof(w));
    base = (fabsf(f) * scale_to_inf) * scale_to_zero;
    {
        const uint32_t shl1 = w + w;
        const uint32_t sign = w & UINT32_C(0x80000000);
        uint32_t bias = shl1 & UINT32_C(0xff000000);
        float bias_f;
        if (bias < UINT32_C(0x71000000)) bias = UINT32_C(0x71000000);
        bias = (bias >> 1) + UINT32_C(0x07800000);
        memcpy(&bias_f, &bias, sizeof(bias_f));
        base += bias_f;
        memcpy(&out, &base, sizeof(out));
        out = ((out >> 13) & UINT32_C(0x00007c00)) +
              (out & UINT32_C(0x00000fff));
        return (uint16_t)((sign >> 16) |
                          (shl1 > UINT32_C(0xff000000) ? UINT16_C(0x7e00) : out));
    }
}

/* Compiled without fast-math: -ffast-math substitutes rcpss approximations
 * for the scale divisions (off by 1 ulp on some inputs, varying across
 * CPUs), which breaks bit-identity with the GPU quantization kernels. */
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC push_options
#pragma GCC optimize ("no-fast-math")
#endif
static void q36_quant_q8_0_impl(const float *x, void *out, int64_t n,
                               bool activation) {
    q36_block_q8_0 *y = out;
    int64_t blocks = n / Q36_QK8_0;
    if (!x || !out || n < 0 || n % Q36_QK8_0) return;
    for (int64_t b = 0; b < blocks; b++) {
        float amax = 0.0f;
        for (int j = 0; j < (int)Q36_QK8_0; j++) {
            float a = fabsf(x[b * Q36_QK8_0 + j]);
            if (a > amax) amax = a;
        }
        /* Double-rounded divisions: -ffast-math -march=native substitutes
         * rcpss approximations for f32 division, which is off by 1 ulp on
         * some inputs and varies across CPUs. Going through double keeps
         * the result correctly rounded, so the GPU twin can match bit for
         * bit. */
        float d = (float)((double)amax / 127.0);
        /* GGML activations divide by amax directly. KV caches retain the
         * inverse of the rounded scale for their existing byte format. */
        float inv = activation ? (amax ? (float)(127.0 / (double)amax) : 0.0f) :
                                 (d ? (float)(1.0 / (double)d) : 0.0f);
        y[b].d = q36_quant_f32_to_f16(d);
        for (int j = 0; j < (int)Q36_QK8_0; j++)
            y[b].qs[j] = (int8_t)nearbyintf(x[b * Q36_QK8_0 + j] * inv);
    }
}

void q36_quant_q8_0(const float *x, void *out, int64_t n) {
    q36_quant_q8_0_impl(x,out,n,false);
}

/* Keep the rounded codes, then minimize reconstruction error for
 * that fixed vector. This only changes the scale in each Q8_0 block. */
void q36_quant_q8_0_fit(const float *x, void *out, int64_t n) {
    if (!x || !out || n < 0 || n % Q36_QK8_0) return;
    q36_quant_q8_0(x, out, n);
    q36_block_q8_0 *b = out;
    for (; n; n -= Q36_QK8_0, x += Q36_QK8_0, b++) {
        double dot = 0;
        int len = 0;
        for (int i = 0; i < (int)Q36_QK8_0; i++) {
            int q = b->qs[i];
            dot += (double)x[i] * q;
            len += q * q;
        }
        if (len) b->d = q36_quant_f32_to_f16((float)(dot / len));
    }
}

void q36_quant_q8_0_activation(const float *x, void *out, int64_t n) {
    q36_quant_q8_0_impl(x,out,n,true);
}

static void q36_quant_q4_0_impl(const float *x, void *out, int64_t n,
                               bool refine) {
    q36_block_q4_0 *y = out;
    int64_t blocks = n / Q36_QK4_0;
    if (!x || !out || n < 0 || n % Q36_QK4_0) return;
    for (int64_t b = 0; b < blocks; b++) {
        const float *row = x + b * Q36_QK4_0;
        float max = 0.0f;
        float amax = 0.0f;
        for (uint32_t i = 0; i < Q36_QK4_0; i++) {
            float a = fabsf(row[i]);
            if (a > amax) {
                amax = a;
                max = row[i];
            }
        }
        float d = max / -8.0f;
        float inv = d ? (float)(1.0 / (double)d) : 0.0f;
        /* KV values favor reconstruction error over canonical Q4_0 bytes. */
        if (refine) {
            double num = 0.0;
            int den = 0;
            for (uint32_t i = 0; i < Q36_QK4_0; i++) {
                int q = (int)(row[i] * inv + 8.5f);
                if (q < 0) q = 0;
                if (q > 15) q = 15;
                q -= 8;
                num += (double)row[i] * (double)q;
                den += q * q;
            }
            if (den) {
                float fit = (float)(num / (double)den);
                d = d + (fit - d) * 0.25f;
                inv = d ? (float)(1.0 / (double)d) : 0.0f;
            }
        }
        y[b].d = q36_quant_f32_to_f16(d);
        for (uint32_t i = 0; i < Q36_QK4_0 / 2u; i++) {
            int q0 = (int8_t)(row[i] * inv + 8.5f);
            int q1 = (int8_t)(row[i + Q36_QK4_0 / 2u] * inv + 8.5f);
            if (refine && q0 < 0) q0 = 0;
            if (refine && q1 < 0) q1 = 0;
            if (q0 > 15) q0 = 15;
            if (q1 > 15) q1 = 15;
            y[b].qs[i] = (uint8_t)(q0 | (q1 << 4));
        }
    }
}

void q36_quant_q4_0(const float *x, void *out, int64_t n) {
    q36_quant_q4_0_impl(x, out, n, false);
}

void q36_quant_q4_0_kv(const float *x, void *out, int64_t n) {
    q36_quant_q4_0_impl(x, out, n, true);
}

static float q36_q4_key_error(const float *x, float d) {
    float dh = q36_quant_f16_to_f32(q36_quant_f32_to_f16(d));
    float inv = d ? (float)(1.0 / (double)d) : 0.0f;
    double err = 0.0;
    for (int i = 0; i < 32; i++) {
        int q = (int)(x[i] * inv + 8.5f);
        if (q < 0) q = 0;
        if (q > 15) q = 15;
        double e = (double)x[i] - (double)dh * (q - 8);
        err += e * e;
    }
    return (float)err;
}

static float q36_q4_key_fit(const float *x, float d) {
    float inv = d ? (float)(1.0 / (double)d) : 0.0f;
    double num = 0.0;
    int den = 0;
    for (int i = 0; i < 32; i++) {
        int q = (int)(x[i] * inv + 8.5f);
        if (q < 0) q = 0;
        if (q > 15) q = 15;
        q -= 8;
        num += (double)x[i] * q;
        den += q * q;
    }
    return den ? (float)(num / den) : d;
}

void q36_quant_q4_0_key(const float *x, void *out, int64_t n) {
    if (!x || !out || n < 0 || n % 32) return;
    q36_block_q4_0 *y = out;
    for (int64_t b = 0; b < n / 32; b++) {
        const float *row = x + b * 32;
        float extreme = 0.0f;
        for (int i = 0; i < 32; i++)
            if (fabsf(row[i]) > fabsf(extreme)) extreme = row[i];
        float initial = extreme / -8.0f;
        float best = initial + (q36_q4_key_fit(row, initial) - initial) * 0.25f;
        float error = q36_q4_key_error(row, best);
        /* Keep the existing encoding unless a rounded scale improves it.
         * Both signs matter: Q4_0 has eight negative levels and seven positive. */
        for (int sign = 0; sign < 2; sign++) {
            float d = sign ? (float)(-(double)initial * 8.0 / 7.0) : initial;
            for (int pass = 0; pass < 2; pass++) {
                d = q36_quant_f16_to_f32(q36_quant_f32_to_f16(d));
                d = q36_q4_key_fit(row, d);
                d = q36_quant_f16_to_f32(q36_quant_f32_to_f16(d));
                float e = q36_q4_key_error(row, d);
                if (e < error) { error = e; best = d; }
            }
        }
        if (extreme == 0.0f) best = -0.0f;
        float inv = best ? (float)(1.0 / (double)best) : 0.0f;
        y[b].d = q36_quant_f32_to_f16(best);
        for (int i = 0; i < 16; i++) {
            int q0 = (int)(row[i] * inv + 8.5f);
            int q1 = (int)(row[i + 16] * inv + 8.5f);
            if (q0 < 0) q0 = 0;
            if (q1 < 0) q1 = 0;
            if (q0 > 15) q0 = 15;
            if (q1 > 15) q1 = 15;
            y[b].qs[i] = (uint8_t)(q0 | (q1 << 4));
        }
    }
}

/* In a value block, clipping the peak can buy finer spacing for
 * the other channels. For codes q the least-squares error is xx-xq*xq/qq.
 * The Vulkan encoder tries the same candidates in parallel. */
static void q36_fit_q4(const float *x,void *out,int64_t n,double projection) {
    q36_block_q4_0 *y=out;
    if (!x || !out || n<0 || n%32) return;
    for (;n;n-=32,x+=32,y++) {
        float peak=0;
        double xx=0,xq=0;
        int qq=1;
        for (int i=0;i<32;i++) {
            if (fabsf(x[i])>fabsf(peak)) peak=x[i];
            xx+=(double)x[i]*x[i];
        }
        memset(y->qs,0x88,sizeof(y->qs));
        for (int j=0;peak && j<=16;j++) {
            float gain=(float)((6.0+0.25*j)/(double)peak);
            /* Only one polarity has an eighth level beyond zero. */
            for (int rev=0;rev<(j>6 ? 2 : 1);rev++) {
                float inv=rev ? gain : -gain;
                int q[32],len=0;
                double dot=0;
                for (int i=0;i<32;i++) {
                    int c=(int)(x[i]*inv+8.5f);
                    q[i]=c<0 ? -8 : c>15 ? 7 : c-8;
                    dot+=(double)x[i]*q[i];
                    len+=q[i]*q[i];
                }
                if (dot*dot*qq<=xq*xq*len) continue;
                xq=dot;
                qq=len;
                for (int i=0;i<16;i++) y->qs[i]=(q[i]+8)|((q[i+16]+8)<<4);
            }
        }
        /* Inkling fits the codes by least squares. Other value caches
         * blend that fit with the scale preserving the projection on x. */
        float d=xq ? (float)((1-projection)*(xq/qq)+projection*(xx/xq)) : -0.0f;
        y->d=q36_quant_f32_to_f16(d);
    }
}

void q36_quant_q4_0_search(const float *x, void *out, int64_t n) {
    q36_fit_q4(x,out,n,0.5);
}

/* For values, preserve the projection onto the input: <x, d*q> = <x, x>.
 * Least-squares rounding alone tends to shrink attention output. */
void q36_quant_q4_0_value(const float *x, void *out, int64_t n) {
    if (!x || !out || n < 0 || n % 32) return;
    q36_quant_q4_0_key(x,out,n);
    q36_block_q4_0 *y=out;
    for (int64_t b=0;b<n/32;b++) {
        double xx=0, xq=0;
        for (unsigned i=0;i<32;i++) {
            double v=x[b*32+i];
            int q=((y[b].qs[i%16] >> (i<16 ? 0 : 4)) & 15)-8;
            xx+=v*v;
            xq+=v*q;
        }
        if (xq) y[b].d=q36_quant_f32_to_f16((float)(xx/xq));
    }
}
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC pop_options
#endif

void q36_quant_q8_k(const float *x, void *out, int64_t n) {
    q36_block_q8_k *y = out;
    int64_t blocks = n / Q36_QK_K;
    if (!x || !out || n < 0 || n % Q36_QK_K) return;
    for (int64_t b = 0; b < blocks; b++) {
        float max = 0.0f;
        float amax = 0.0f;
        const float *row = x + b * Q36_QK_K;
        for (int j = 0; j < (int)Q36_QK_K; j++) {
            float a = fabsf(row[j]);
            if (a > amax) {
                amax = a;
                max = row[j];
            }
        }
        if (amax == 0.0f) {
            memset(&y[b], 0, sizeof(y[b]));
            continue;
        }
        float inv = -127.0f / max;
        for (int j = 0; j < (int)Q36_QK_K; j++) {
            int v = (int)lrintf(inv * row[j]);
            if (v > 127) v = 127;
            if (v < -128) v = -128;
            y[b].qs[j] = (int8_t)v;
        }
        for (int j = 0; j < (int)Q36_QK_K / 16; j++) {
            int sum = 0;
            for (int i = 0; i < 16; i++) sum += y[b].qs[j * 16 + i];
            y[b].bsums[j] = (int16_t)sum;
        }
        y[b].d = 1.0f / inv;
    }
}

static float q36_sum8(const float *v) {
    return ((v[0] + v[4]) + (v[2] + v[6])) +
           ((v[1] + v[5]) + (v[3] + v[7]));
}

float q36_quant_dot_q8_0(const void *a, const void *b, int n) {
    const q36_block_q8_0 *x = a;
    const q36_block_q8_0 *y = b;
    float sums[8] = {0};
    if (!a || !b || n < 0 || n % Q36_QK8_0) return 0.0f;
    for (int block = 0; block < n / (int)Q36_QK8_0; block++) {
        float d = q36_f16_to_f32(x[block].d) * q36_f16_to_f32(y[block].d);
        for (int i = 0; i < 8; i++) {
            int dot = 0;
            for (int j = 0; j < 4; j++) dot += x[block].qs[4 * i + j] * y[block].qs[4 * i + j];
            sums[i] = fmaf(d,(float)dot,sums[i]);
        }
    }
    return q36_sum8(sums);
}

static const int8_t q36_fp4[16] = {0,1,2,3,4,6,8,12,0,-1,-2,-3,-4,-6,-8,-12};

static float q36_nvfp4_scale(uint8_t v) {
    unsigned e = (v >> 3) & 15u, m = v & 7u;
    if (v == 127) return 0;
    return e ? ldexpf(8 + m, (int)e - 11) : ldexpf(m, -10);
}

/* IQ4_NL and Q2_0 use 32-element activation scales, including when a
 * weight block spans two activation blocks. Keep the dot integer until
 * applying those scales, as in the GGUF CPU kernels. */
bool q36_quant_dot_q8_0_type(uint32_t type, const void *weights,
                             const void *activation, uint32_t n, float *out) {
    const uint8_t *w = weights;
    const q36_block_q8_0 *x = activation;
    static const int8_t values[16] = {-127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113};
    if (!w || !x || !out || n % 32) return false;
    if (type == Q36_TENSOR_Q8_0) { *out = q36_quant_dot_q8_0(weights,activation,n); return true; }
    if (type == Q36_TENSOR_NVFP4) {
        if (n % 64) return false;
        float lanes[8] = {0};
        for (uint32_t b = 0; b < n/64; b++, w += 36) {
            for (int g = 0; g < 4; g++) {
                const q36_block_q8_0 *q = x + 2*b + g/2;
                const int8_t *a = q->qs + 16*(g%2);
                float scale = q36_nvfp4_scale(w[g])*q36_f16_to_f32(q->d);
                for (int j = 0; j < 16; j += 4) {
                    int dot = 0;
                    for (int k = j; k < j+4; k++) {
                        uint8_t v = w[4+8*g+k%8];
                        dot += q36_fp4[(v >> (k<8 ? 0 : 4))&15]*a[k];
                    }
                    int lane = 4*(g%2)+j/4;
                    lanes[lane] = fmaf(scale,(float)dot,lanes[lane]);
                }
            }
        }
        *out = q36_sum8(lanes);
        return true;
    }
    if (type != Q36_TENSOR_IQ4_NL && type != Q36_TENSOR_Q2_0) return false;
    if (type == Q36_TENSOR_Q2_0 && n % 64) return false;
    uint32_t groups = type == Q36_TENSOR_Q2_0 ? 2 : 1;
    float lanes[2][8] = {{0}};
    for (uint32_t b = 0; b < n / (32 * groups); b++, w += 18) {
        uint16_t h;
        memcpy(&h,w,2);
        for (uint32_t g = 0; g < groups; g++) {
            const q36_block_q8_0 *q = x + b * groups + g;
            float scale = q36_f16_to_f32(h) * q36_f16_to_f32(q->d);
            for (uint32_t lane = 0; lane < 8; lane++) {
                int dot = 0;
                for (uint32_t k = 0; k < 4; k++) {
                    uint32_t j = 4 * lane + k;
                    int v = type == Q36_TENSOR_IQ4_NL ?
                        values[(w[2 + j % 16] >> (j < 16 ? 0 : 4)) & 15] :
                        (int)((w[2 + 8*g + lane] >> (2*k)) & 3) - 1;
                    dot += v * q->qs[j];
                }
                lanes[b%2][lane] = fmaf(scale, (float)dot, lanes[b%2][lane]);
            }
        }
    }
    for (uint32_t lane = 0; lane < 8; lane++) lanes[0][lane] += lanes[1][lane];
    *out = q36_sum8(lanes[0]);
    return true;
}

static float q36_ref_rsqrtf(float x) {
    return 1.0f / sqrtf(x);
}

static void q36_ref_rms_norm(float *dst, const float *src, const float *weight, uint32_t n, float eps) {
    double ss = 0.0;
    for (uint32_t i = 0; i < n; i++) ss += (double)(src[i] * src[i]);
    float scale = q36_ref_rsqrtf((float)(ss / (double)n) + eps);
    for (uint32_t i = 0; i < n; i++) {
        float v = src[i] * scale;
        dst[i] = weight ? v * weight[i] : v;
    }
}

static Q36_MAYBE_UNUSED void q36_ref_matmul_f32(float *out, const float *w, const float *x, uint32_t in_dim, uint32_t out_dim) {
    for (uint32_t row = 0; row < out_dim; row++) {
        const float *wr = w + (uint64_t)row * in_dim;
        double acc = 0.0;
        for (uint32_t i = 0; i < in_dim; i++) acc += (double)wr[i] * (double)x[i];
        out[row] = (float)acc;
    }
}

static float q36_sigmoidf(float x) {
    return 1.0f / (1.0f + expf(-x));
}

/* F32 range reduction and polynomial used by the vector activation kernels. */
static float q36_vector_expf(float x) {
    if (!(x >= -80 && x <= 80)) return expf(x);
    float z = fmaf(x,0x1.715476p0f,0x1.8p23f);
    float n = z - 0x1.8p23f;
    float r = fmaf(-n,0x1.7f7d1cp-20f,fmaf(-n,0x1.62e4p-1f,x));
    uint32_t bits;
    memcpy(&bits,&z,4);
    bits = (bits << 23) + 0x3f800000u;
    float scale;
    memcpy(&scale,&bits,4);
    float rr = r * r;
    float p = fmaf(fmaf(fmaf(0x1.0e4020p-7f,r,0x1.573e2ep-5f),rr,
                        fmaf(0x1.555e66p-3f,r,0x1.fffdb6p-2f)),rr,0x1.ffffecp-1f * r);
    return fmaf(p,scale,scale);
}

static float q36_siluf(float x) {
    return x / (1.0f + q36_vector_expf(0.0f - x));
}

static float q36_softplusf(float x) {
    if (x > 20.0f) return x;
    return log1pf(expf(x));
}

static void q36_l2_norm(float *x, uint32_t n, float eps) {
    double ss = 0.0;
    for (uint32_t i = 0; i < n; i++) ss += (double)(x[i] * x[i]);
    /* GDN uses x / sqrt(sum(x*x) + eps). Keep the reference RMS-then-scale
     * order, including epsilon inside the root. */
    float rms = q36_ref_rsqrtf((float)(ss / (double)n) + eps / (float)n);
    float scale = q36_ref_rsqrtf((float)n);
    for (uint32_t i = 0; i < n; i++) x[i] = (x[i] * rms) * scale;
}

#ifndef Q36_NO_GPU
void q36_gpu_host_rms_norm(float *dst, const float *src, const float *weight,
                            uint32_t n, float eps) {
    q36_ref_rms_norm(dst,src,weight,n,eps);
}

void q36_gpu_host_l2_norm(float *x, uint32_t n, float eps) {
    q36_l2_norm(x,n,eps);
}

float q36_gpu_host_silu(float x) { return q36_siluf(x); }
float q36_gpu_host_softplus(float x) { return q36_softplusf(x); }
#endif

static void q36_softmax_inplace(float *x, uint32_t n) {
    float maxv = -INFINITY;
    double sum = 0.0;
    for (uint32_t i = 0; i < n; i++) if (x[i] > maxv) maxv = x[i];
    uint32_t i = 0;
    for (; i + 8 <= n; i += 8) {
        for (uint32_t j = 0; j < 8; j++) x[i + j] = q36_vector_expf(x[i + j] - maxv);
        sum += q36_sum8(x + i);
    }
    for (; i < n; i++) {
        x[i] = expf(x[i] - maxv);
        sum += x[i];
    }
    if (sum == 0.0) return;
    float inv = (float)(1.0 / sum);
    for (i = 0; i < n; i++) x[i] *= inv;
}

static bool q36_all_finite(const float *x, uint32_t n) {
    for (uint32_t i = 0; i < n; i++) {
        if (!isfinite(x[i])) return false;
    }
    return true;
}

static void q36_topk_indices(const float *x, uint32_t n, uint32_t k, uint32_t *idx, float *val) {
    for (uint32_t i = 0; i < k; i++) {
        idx[i] = 0;
        val[i] = -INFINITY;
    }
    for (uint32_t i = 0; i < n; i++) {
        float v = x[i];
        if (k && v <= val[k-1]) continue;
        for (uint32_t j = 0; j < k; j++) {
            if (v > val[j]) {
                for (uint32_t t = k - 1; t > j; t--) {
                    idx[t] = idx[t - 1];
                    val[t] = val[t - 1];
                }
                idx[j] = i;
                val[j] = v;
                break;
            }
        }
    }
}

static void q36_get_scale_min_k4(int j, const uint8_t *q, uint8_t *d, uint8_t *m) {
    if (j < 4) {
        *d = q[j] & 63u;
        *m = q[j + 4] & 63u;
    } else {
        *d = (uint8_t)((q[j + 4] & 0x0fu) | ((q[j - 4] >> 6) << 4));
        *m = (uint8_t)((q[j + 4] >> 4) | ((q[j] >> 6) << 4));
    }
}

static bool tensor_nbytes(uint32_t type, uint64_t elements, uint64_t *bytes);
static void q36_dequantize_row_q8_0(const q36_block_q8_0 *x, float *y, uint64_t k);
static void q36_dequantize_row_q2_k(const q36_block_q2_k *x, float *y, uint64_t k);
static void q36_dequantize_row_q3_k(const q36_block_q3_k *x, float *y, uint64_t k);
static void q36_dequantize_row_q4_k(const q36_block_q4_k *x, float *y, uint64_t k);
static void q36_dequantize_row_q5_k(const q36_block_q5_k *x, float *y, uint64_t k);
static void q36_dequantize_row_q6_k(const q36_block_q6_k *x, float *y, uint64_t k);
static void q36_dequantize_row_iq2_xxs(const q36_block_iq2_xxs *x, float *y, uint64_t k);
static void q36_dequantize_row_iq2_xs(const q36_block_iq2_xs *x, float *y, uint64_t k);
static void q36_dequantize_row_iq3_xxs(const q36_block_iq3_xxs *x, float *y, uint64_t k);
static void q36_dequantize_row_iq1_s(const q36_block_iq1_s *x, float *y, uint64_t k);
static void q36_dequantize_row_iq4_nl(const q36_block_iq4_nl *x, float *y, uint64_t k);
static void q36_dequantize_row_iq2_s(const q36_block_iq2_s *x, float *y, uint64_t k);
static void q36_dequantize_row_iq3_s(const q36_block_iq3_s *x, float *y, uint64_t k);
static void q36_dequantize_row_iq4_xs(const q36_block_iq4_xs *x, float *y, uint64_t k);
static void q36_dequantize_row_iq1_m(const q36_block_iq1_m *x, float *y, uint64_t k);

static const uint8_t *q36_iq2xs_grid_at(uint32_t idx) {
    return (const uint8_t *)&q36_iq2xs_grid[idx];
}

static const uint8_t *q36_iq2s_grid_at(uint32_t idx) {
    return (const uint8_t *)&q36_iq2s_grid[idx];
}

static const uint8_t *q36_iq3s_grid_at(uint32_t idx) {
    return (const uint8_t *)&q36_iq3s_grid[idx];
}

static const uint8_t *q36_iq3xxs_grid_at(uint32_t idx) {
    return (const uint8_t *)&q36_iq3xxs_grid[idx];
}

static float q36_bf16_to_f32(uint16_t value) {
    uint32_t bits = (uint32_t)value << 16;
    float out;
    memcpy(&out, &bits, sizeof(out));
    return out;
}

/* BF16 GEMM rounds the activations as well as the weights. */
static float q36_round_bf16(float value) {
    uint32_t bits;
    memcpy(&bits, &value, sizeof(bits));
    if ((bits & 0x7fffffffu) > 0x7f800000u)
        bits = (bits & 0xffff0000u) | 0x00400000u;
    else
        bits = (bits + 0x7fffu + ((bits >> 16) & 1u)) & 0xffff0000u;
    memcpy(&value, &bits, sizeof(value));
    return value;
}

static float q36_reduce32(const float sums[32], bool adjacent) {
    /* BF16 and F32 kernels pair their final four lanes differently. */
    float lanes[8];
    for (uint32_t j = 0; j < 8; j++)
        lanes[j] = (sums[j] + sums[j + 16]) + (sums[j + 8] + sums[j + 24]);
    for (uint32_t j = 0; j < 4; j++) lanes[j] += lanes[j + 4];
    return adjacent ? (lanes[0] + lanes[1]) + (lanes[2] + lanes[3]) :
                      (lanes[0] + lanes[2]) + (lanes[1] + lanes[3]);
}

static float q36_dot_f32_strided(const float *a, uint32_t stride,
                                  const float *b, uint32_t n) {
    float sums[32] = {0};
    uint32_t i = 0;
    for (; i + 32 <= n; i += 32)
        for (uint32_t j = 0; j < 32; j++)
            sums[j] = fmaf(a[(uint64_t)(i + j) * stride],b[i + j],sums[j]);
    double sum = q36_reduce32(sums,true);
    for (; i < n; i++) sum += a[(uint64_t)i * stride] * b[i];
    return (float)sum;
}


float q36_quant_dot_bf16(const void *weights, const float *x, uint32_t n) {
    const uint16_t *w = weights;
    if (!w || !x) return 0;
    float sums[32] = {0};
    uint32_t i = 0;
    for (; i + 32 <= n; i += 32)
        for (uint32_t j = 0; j < 32; j++)
            sums[j] += q36_bf16_to_f32(w[i + j]) * q36_round_bf16(x[i + j]);
    double sum = q36_reduce32(sums,false);
    for (; i < n; i++) sum += q36_bf16_to_f32(w[i]) * q36_round_bf16(x[i]);
    return (float)sum;
}

static bool q36_dequantize_row_from_ptr(uint32_t type, const uint8_t *src, float *dst, uint32_t n) {
    switch (type) {
    case Q36_TENSOR_NVFP4:
        if (n % 64) return false;
        for (uint32_t i = 0; i < n; i++) {
            const uint8_t *b = src + i/64*36;
            unsigned g = (i%64)/16;
            uint8_t v = b[4+g*8+i%8];
            dst[i] = q36_nvfp4_scale(b[g]) * q36_fp4[(v >> ((i&8) ? 4 : 0)) & 15];
        }
        return true;
    case Q36_TENSOR_Q2_0: {
        if (n % 64) return false;
        for (uint32_t b = 0; b < n / 64; b++, src += 18) {
            uint16_t h;
            memcpy(&h, src, sizeof(h));
            float d = q36_f16_to_f32(h);
            for (uint32_t j = 0; j < 64; j++)
                dst[b * 64 + j] = d * ((int)((src[2 + j / 4] >> (2 * (j % 4))) & 3) - 1);
        }
        return true;
    }
    case Q36_TENSOR_F32:
        memcpy(dst, src, (size_t)n * sizeof(*dst));
        return true;
    case Q36_TENSOR_F16: {
        const uint16_t *h = (const uint16_t *)src;
        for (uint32_t i = 0; i < n; i++) dst[i] = q36_f16_to_f32(h[i]);
        return true;
    }
    case Q36_TENSOR_BF16: {
        const uint16_t *h = (const uint16_t *)src;
        for (uint32_t i = 0; i < n; i++) dst[i] = q36_bf16_to_f32(h[i]);
        return true;
    }
    case Q36_TENSOR_Q8_0:
        q36_dequantize_row_q8_0((const q36_block_q8_0 *)src, dst, n);
        return true;
    case Q36_TENSOR_Q2_K:
        q36_dequantize_row_q2_k((const q36_block_q2_k *)src, dst, n);
        return true;
    case Q36_TENSOR_Q3_K:
        q36_dequantize_row_q3_k((const q36_block_q3_k *)src, dst, n);
        return true;
    case Q36_TENSOR_Q4_K:
        q36_dequantize_row_q4_k((const q36_block_q4_k *)src, dst, n);
        return true;
    case Q36_TENSOR_Q5_K:
        q36_dequantize_row_q5_k((const q36_block_q5_k *)src, dst, n);
        return true;
    case Q36_TENSOR_Q6_K:
        q36_dequantize_row_q6_k((const q36_block_q6_k *)src, dst, n);
        return true;
    case Q36_TENSOR_IQ2_XXS:
        q36_dequantize_row_iq2_xxs((const q36_block_iq2_xxs *)src, dst, n);
        return true;
    case Q36_TENSOR_IQ2_XS:
        q36_dequantize_row_iq2_xs((const q36_block_iq2_xs *)src, dst, n);
        return true;
    case Q36_TENSOR_IQ3_XXS:
        q36_dequantize_row_iq3_xxs((const q36_block_iq3_xxs *)src, dst, n);
        return true;
    case Q36_TENSOR_IQ1_S:
        q36_dequantize_row_iq1_s((const q36_block_iq1_s *)src, dst, n);
        return true;
    case Q36_TENSOR_IQ4_NL:
        q36_dequantize_row_iq4_nl((const q36_block_iq4_nl *)src, dst, n);
        return true;
    case Q36_TENSOR_IQ2_S:
        q36_dequantize_row_iq2_s((const q36_block_iq2_s *)src, dst, n);
        return true;
    case Q36_TENSOR_IQ3_S:
        q36_dequantize_row_iq3_s((const q36_block_iq3_s *)src, dst, n);
        return true;
    case Q36_TENSOR_IQ4_XS:
        q36_dequantize_row_iq4_xs((const q36_block_iq4_xs *)src, dst, n);
        return true;
    case Q36_TENSOR_IQ1_M:
        q36_dequantize_row_iq1_m((const q36_block_iq1_m *)src, dst, n);
        return true;
    default:
        return false;
    }
}

bool q36_quant_dequantize(uint32_t type, const void *src, float *out, uint32_t n) {
    return src && out && q36_dequantize_row_from_ptr(type, src, out, n);
}

void q36_quant_pack_iq1_grid(void *dst) {
    memcpy(dst, q36_iq1s_grid, sizeof(q36_iq1s_grid));
}

static void q36_dequantize_row_q8_0(const q36_block_q8_0 *x, float *y, uint64_t k) {
    uint64_t nb;
    if ((k % Q36_QK8_0) != 0) q36_die("q8_0 row size mismatch");
    nb = k / Q36_QK8_0;
    for (uint64_t i = 0; i < nb; i++) {
        float d = q36_f16_to_f32(x[i].d);
        for (uint32_t j = 0; j < Q36_QK8_0; j++) *y++ = d * (float)x[i].qs[j];
    }
}

static void q36_dequantize_row_q2_k(const q36_block_q2_k *x, float *y, uint64_t k) {
    uint64_t nb;
    if ((k % Q36_QK_K) != 0) q36_die("q2_k row size mismatch");
    nb = k / Q36_QK_K;
    for (uint64_t i = 0; i < nb; i++) {
        const uint8_t *q = x[i].qs;
        float d = q36_f16_to_f32(x[i].d);
        float min = q36_f16_to_f32(x[i].dmin);
        int is = 0;
        for (uint32_t n = 0; n < Q36_QK_K; n += 128) {
            int shift = 0;
            for (int j = 0; j < 4; j++) {
                uint8_t sc = x[i].scales[is++];
                float dl = d * (float)(sc & 0x0f);
                float ml = min * (float)(sc >> 4);
                for (int l = 0; l < 16; l++) *y++ = dl * (float)((q[l] >> shift) & 3u) - ml;

                sc = x[i].scales[is++];
                dl = d * (float)(sc & 0x0f);
                ml = min * (float)(sc >> 4);
                for (int l = 0; l < 16; l++) *y++ = dl * (float)((q[l + 16] >> shift) & 3u) - ml;

                shift += 2;
            }
            q += 32;
        }
    }
}

static void q36_dequantize_row_q3_k(const q36_block_q3_k *x, float *y, uint64_t k) {
    const uint32_t mask2 = 0x03030303u;
    const uint32_t mask4 = 0x0f0f0f0fu;
    if ((k % Q36_QK_K) != 0) q36_die("q3_k row size mismatch");
    for (uint64_t i = 0; i < k / Q36_QK_K; i++) {
        uint32_t aux[4] = {0};
        memcpy(aux, x[i].scales, 12);
        uint32_t tmp = aux[2];
        aux[2] = ((aux[0] >> 4) & mask4) | (((tmp >> 4) & mask2) << 4);
        aux[3] = ((aux[1] >> 4) & mask4) | (((tmp >> 6) & mask2) << 4);
        aux[0] = (aux[0] & mask4) | (((tmp >> 0) & mask2) << 4);
        aux[1] = (aux[1] & mask4) | (((tmp >> 2) & mask2) << 4);

        const int8_t *scales = (const int8_t *)aux;
        const uint8_t *q = x[i].qs;
        const uint8_t *hm = x[i].hmask;
        float d = q36_f16_to_f32(x[i].d);
        uint8_t m = 1;
        int is = 0;
        for (uint32_t n = 0; n < Q36_QK_K; n += 128) {
            int shift = 0;
            for (int j = 0; j < 4; j++) {
                float dl = d * (float)(scales[is++] - 32);
                for (int l = 0; l < 16; l++)
                    *y++ = dl * (float)((int)((q[l] >> shift) & 3u) - ((hm[l] & m) ? 0 : 4));
                dl = d * (float)(scales[is++] - 32);
                for (int l = 0; l < 16; l++)
                    *y++ = dl * (float)((int)((q[l + 16] >> shift) & 3u) - ((hm[l + 16] & m) ? 0 : 4));
                shift += 2;
                m = (uint8_t)(m << 1);
            }
            q += 32;
        }
    }
}

static void q36_dequantize_row_q4_k(const q36_block_q4_k *x, float *y, uint64_t k) {
    uint64_t nb;
    if ((k % Q36_QK_K) != 0) q36_die("q4_k row size mismatch");
    nb = k / Q36_QK_K;
    for (uint64_t i = 0; i < nb; i++) {
        const uint8_t *q = x[i].qs;
        float d = q36_f16_to_f32(x[i].d);
        float min = q36_f16_to_f32(x[i].dmin);
        int is = 0;
        for (uint32_t j = 0; j < Q36_QK_K; j += 64) {
            uint8_t sc;
            uint8_t m;
            float d1;
            float d2;
            float m1;
            float m2;
            q36_get_scale_min_k4(is + 0, x[i].scales, &sc, &m);
            d1 = d * (float)sc;
            m1 = min * (float)m;
            q36_get_scale_min_k4(is + 1, x[i].scales, &sc, &m);
            d2 = d * (float)sc;
            m2 = min * (float)m;
            for (int l = 0; l < 32; ++l) *y++ = d1 * (float)(q[l] & 0x0f) - m1;
            for (int l = 0; l < 32; ++l) *y++ = d2 * (float)(q[l] >> 4) - m2;
            q += 32;
            is += 2;
        }
    }
}

static void q36_dequantize_row_q5_k(const q36_block_q5_k *x, float *y, uint64_t k) {
    uint64_t nb;
    if ((k % Q36_QK_K) != 0) q36_die("q5_k row size mismatch");
    nb = k / Q36_QK_K;
    for (uint64_t i = 0; i < nb; i++) {
        const uint8_t *ql = x[i].qs;
        const uint8_t *qh = x[i].qh;
        float d = q36_f16_to_f32(x[i].d);
        float min = q36_f16_to_f32(x[i].dmin);
        int is = 0;
        uint8_t u1 = 1;
        uint8_t u2 = 2;
        for (uint32_t j = 0; j < Q36_QK_K; j += 64) {
            uint8_t sc;
            uint8_t m;
            float d1;
            float d2;
            float m1;
            float m2;
            q36_get_scale_min_k4(is + 0, x[i].scales, &sc, &m);
            d1 = d * (float)sc;
            m1 = min * (float)m;
            q36_get_scale_min_k4(is + 1, x[i].scales, &sc, &m);
            d2 = d * (float)sc;
            m2 = min * (float)m;
            for (int l = 0; l < 32; ++l) *y++ = d1 * (float)((ql[l] & 0x0f) + (qh[l] & u1 ? 16 : 0)) - m1;
            for (int l = 0; l < 32; ++l) *y++ = d2 * (float)((ql[l] >> 4) + (qh[l] & u2 ? 16 : 0)) - m2;
            ql += 32;
            is += 2;
            u1 = (uint8_t)(u1 << 2);
            u2 = (uint8_t)(u2 << 2);
        }
    }
}

static void q36_dequantize_row_q6_k(const q36_block_q6_k *x, float *y, uint64_t k) {
    uint64_t nb;
    if ((k % Q36_QK_K) != 0) q36_die("q6_k row size mismatch");
    nb = k / Q36_QK_K;
    for (uint64_t i = 0; i < nb; i++) {
        const float d = q36_f16_to_f32(x[i].d);
        const uint8_t *ql = x[i].ql;
        const uint8_t *qh = x[i].qh;
        const int8_t *sc = x[i].scales;
        for (uint32_t n = 0; n < Q36_QK_K; n += 128) {
            for (int l = 0; l < 32; ++l) {
                int is = l / 16;
                int8_t q1 = (int8_t)((ql[l + 0] & 0x0f) | (((qh[l] >> 0) & 3) << 4)) - 32;
                int8_t q2 = (int8_t)((ql[l + 32] & 0x0f) | (((qh[l] >> 2) & 3) << 4)) - 32;
                int8_t q3 = (int8_t)((ql[l + 0] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
                int8_t q4 = (int8_t)((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
                y[l + 0] = d * (float)sc[is + 0] * (float)q1;
                y[l + 32] = d * (float)sc[is + 2] * (float)q2;
                y[l + 64] = d * (float)sc[is + 4] * (float)q3;
                y[l + 96] = d * (float)sc[is + 6] * (float)q4;
            }
            y += 128;
            ql += 64;
            qh += 32;
            sc += 8;
        }
    }
}

static void q36_dequantize_row_iq2_xxs(const q36_block_iq2_xxs *x, float *y, uint64_t k) {
    if ((k % Q36_QK_K) != 0) q36_die("iq2_xxs row size mismatch");
    for (uint64_t i=0;i<k/Q36_QK_K;i++)
        q36_iq2xxs_unpack(y+i*Q36_QK_K,(const uint8_t *)x[i].qs,q36_f16_to_f32(x[i].d));
}

static void q36_dequantize_row_iq2_xs(const q36_block_iq2_xs *x, float *y, uint64_t k) {
    if ((k % Q36_QK_K) != 0) q36_die("iq2_xs row size mismatch");
    for (uint64_t i = 0; i < k / Q36_QK_K; i++) {
        float d = q36_f16_to_f32(x[i].d);
        for (uint32_t ib = 0; ib < Q36_QK_K / 32; ib++) {
            float db[2] = {
                d * (0.5f + (float)(x[i].scales[ib] & 15u)) * 0.25f,
                d * (0.5f + (float)(x[i].scales[ib] >> 4)) * 0.25f,
            };
            for (uint32_t l = 0; l < 4; l++) {
                uint16_t qs = x[i].qs[4 * ib + l];
                const uint8_t *grid = q36_iq2xs_grid_at(qs & 511u);
                uint8_t signs = q36_ksigns_iq2xs[qs >> 9];
                for (uint32_t j = 0; j < 8; j++)
                    y[j] = db[l / 2] * (float)grid[j] *
                        ((signs & q36_kmask_iq2xs[j]) ? -1.0f : 1.0f);
                y += 8;
            }
        }
    }
}

static void q36_dequantize_row_iq2_s(const q36_block_iq2_s *x, float *y, uint64_t k) {
    uint64_t nb;
    if ((k % Q36_QK_K) != 0) q36_die("iq2_s row size mismatch");
    nb = k / Q36_QK_K;
    for (uint64_t i = 0; i < nb; i++) {
        const float d = q36_f16_to_f32(x[i].d);
        const uint8_t *qs = x[i].qs;
        const uint8_t *qh = x[i].qh;
        const uint8_t *signs = qs + Q36_QK_K / 8;
        for (uint32_t ib32 = 0; ib32 < Q36_QK_K / 32; ++ib32) {
            float db0 = d * (0.5f + (float)(x[i].scales[ib32] & 0x0f)) * 0.25f;
            float db1 = d * (0.5f + (float)(x[i].scales[ib32] >> 4)) * 0.25f;
            for (int l = 0; l < 4; ++l) {
                const float dl = l < 2 ? db0 : db1;
                const uint8_t *grid = q36_iq2s_grid_at((uint32_t)(qs[l] | ((qh[ib32] << (8 - 2 * l)) & 0x300)));
                for (int j = 0; j < 8; ++j) {
                    y[j] = dl * (float)grid[j] * ((signs[l] & q36_kmask_iq2xs[j]) ? -1.0f : 1.0f);
                }
                y += 8;
            }
            qs += 4;
            signs += 4;
        }
    }
}

static void q36_dequantize_row_iq3_xxs(const q36_block_iq3_xxs *x, float *y, uint64_t k) {
    if ((k % Q36_QK_K) != 0) q36_die("iq3_xxs row size mismatch");
    for (uint64_t i = 0; i < k / Q36_QK_K; i++) {
        const float d = q36_f16_to_f32(x[i].d);
        const uint8_t *qs = x[i].qs;
        const uint8_t *scales_and_signs = qs + Q36_QK_K / 4;
        for (uint32_t ib32 = 0; ib32 < Q36_QK_K / 32; ib32++) {
            uint32_t aux;
            memcpy(&aux, scales_and_signs + 4 * ib32, sizeof(aux));
            const float db = d * (0.5f + (float)(aux >> 28)) * 0.5f;
            for (int l = 0; l < 4; l++) {
                const uint8_t signs = q36_ksigns_iq2xs[(aux >> (7 * l)) & 127u];
                const uint8_t *grid1 = q36_iq3xxs_grid_at(qs[2 * l]);
                const uint8_t *grid2 = q36_iq3xxs_grid_at(qs[2 * l + 1]);
                for (int j = 0; j < 4; j++) {
                    y[j] = db * (float)grid1[j] *
                        ((signs & q36_kmask_iq2xs[j]) ? -1.0f : 1.0f);
                    y[j + 4] = db * (float)grid2[j] *
                        ((signs & q36_kmask_iq2xs[j + 4]) ? -1.0f : 1.0f);
                }
                y += 8;
            }
            qs += 8;
        }
    }
}

static void q36_dequantize_row_iq3_s(const q36_block_iq3_s *x, float *y, uint64_t k) {
    uint64_t nb;
    if ((k % Q36_QK_K) != 0) q36_die("iq3_s row size mismatch");
    nb = k / Q36_QK_K;
    for (uint64_t i = 0; i < nb; i++) {
        const float d = q36_f16_to_f32(x[i].d);
        const uint8_t *qs = x[i].qs;
        const uint8_t *qh = x[i].qh;
        const uint8_t *signs = x[i].signs;
        for (uint32_t ib32 = 0; ib32 < Q36_QK_K / 32; ib32 += 2) {
            const float db1 = d * (1.0f + 2.0f * (float)(x[i].scales[ib32 / 2] & 0x0f));
            const float db2 = d * (1.0f + 2.0f * (float)(x[i].scales[ib32 / 2] >> 4));
            for (int l = 0; l < 4; ++l) {
                const uint8_t *grid1 = q36_iq3s_grid_at((uint32_t)(qs[2 * l + 0] | ((qh[0] << (8 - 2 * l)) & 256)));
                const uint8_t *grid2 = q36_iq3s_grid_at((uint32_t)(qs[2 * l + 1] | ((qh[0] << (7 - 2 * l)) & 256)));
                for (int j = 0; j < 4; ++j) {
                    y[j + 0] = db1 * (float)grid1[j] * ((signs[l] & q36_kmask_iq2xs[j + 0]) ? -1.0f : 1.0f);
                    y[j + 4] = db1 * (float)grid2[j] * ((signs[l] & q36_kmask_iq2xs[j + 4]) ? -1.0f : 1.0f);
                }
                y += 8;
            }
            qs += 8;
            signs += 4;
            for (int l = 0; l < 4; ++l) {
                const uint8_t *grid1 = q36_iq3s_grid_at((uint32_t)(qs[2 * l + 0] | ((qh[1] << (8 - 2 * l)) & 256)));
                const uint8_t *grid2 = q36_iq3s_grid_at((uint32_t)(qs[2 * l + 1] | ((qh[1] << (7 - 2 * l)) & 256)));
                for (int j = 0; j < 4; ++j) {
                    y[j + 0] = db2 * (float)grid1[j] * ((signs[l] & q36_kmask_iq2xs[j + 0]) ? -1.0f : 1.0f);
                    y[j + 4] = db2 * (float)grid2[j] * ((signs[l] & q36_kmask_iq2xs[j + 4]) ? -1.0f : 1.0f);
                }
                y += 8;
            }
            qh += 2;
            qs += 8;
            signs += 4;
        }
    }
}

static void q36_dequantize_row_iq4_xs(const q36_block_iq4_xs *x, float *y, uint64_t k) {
    static const int8_t values[16] = {
        -127, -104, -83, -65, -49, -35, -22, -10,
           1,   13,  25,  38,  53,  69,  89, 113,
    };
    if ((k % Q36_QK_K) != 0) q36_die("iq4_xs row size mismatch");
    for (uint64_t b = 0; b < k / Q36_QK_K; b++) {
        const uint8_t *qs = x[b].qs;
        const float d = q36_f16_to_f32(x[b].d);
        for (uint32_t ib = 0; ib < Q36_QK_K / 32; ib++) {
            int ls = ((x[b].scales_l[ib / 2] >> (4 * (ib & 1))) & 15) |
                     (((x[b].scales_h >> (2 * ib)) & 3) << 4);
            float dl = d * (float)(ls - 32);
            for (uint32_t j = 0; j < 16; j++) {
                y[j] = dl * values[qs[j] & 15];
                y[j + 16] = dl * values[qs[j] >> 4];
            }
            y += 32;
            qs += 16;
        }
    }
}

static void q36_dequantize_row_iq1_s(const q36_block_iq1_s *x, float *y, uint64_t k) {
    if ((k % Q36_QK_K) != 0) q36_die("iq1_s row size mismatch");
    for (uint64_t b = 0; b < k / Q36_QK_K; b++) {
        float d = q36_f16_to_f32(x[b].d);
        const uint8_t *qs = x[b].qs;
        for (uint32_t ib = 0; ib < Q36_QK_K / 32; ib++) {
            uint16_t qh = x[b].qh[ib];
            float dl = d * (float)(2u * ((qh >> 12) & 7u) + 1u);
            float delta = qh & 0x8000u ? -0.125f : 0.125f;
            for (uint32_t l = 0; l < 4; l++) {
                uint32_t idx = qs[l] | (((qh >> (3u * l)) & 7u) << 8);
                const int8_t *grid = (const int8_t *)&q36_iq1s_grid[idx];
                for (uint32_t j = 0; j < 8; j++) y[j] = dl * ((float)grid[j] + delta);
                y += 8;
            }
            qs += 4;
        }
    }
}

static void q36_dequantize_row_iq4_nl(const q36_block_iq4_nl *x, float *y, uint64_t k) {
    static const int8_t values[16] = {
        -127, -104, -83, -65, -49, -35, -22, -10,
           1,   13,  25,  38,  53,  69,  89, 113,
    };
    if ((k % 32u) != 0) q36_die("iq4_nl row size mismatch");
    for (uint64_t b = 0; b < k / 32u; b++) {
        float d = q36_f16_to_f32(x[b].d);
        for (uint32_t j = 0; j < 16; j++) {
            y[j] = d * (float)values[x[b].qs[j] & 15u];
            y[j + 16] = d * (float)values[x[b].qs[j] >> 4];
        }
        y += 32;
    }
}

static void q36_dequantize_row_iq1_m(const q36_block_iq1_m *x, float *y, uint64_t k) {
    if ((k % Q36_QK_K) != 0) q36_die("iq1_m row size mismatch");
    for (uint64_t b = 0; b < k / Q36_QK_K; b++) {
        const uint16_t *sc = (const uint16_t *)x[b].scales;
        uint16_t dh = (sc[0] >> 12) | ((sc[1] >> 8) & 0x00f0) |
                      ((sc[2] >> 4) & 0x0f00) | (sc[3] & 0xf000);
        float d = q36_f16_to_f32(dh);
        const uint8_t *qs = x[b].qs;
        const uint8_t *qh = x[b].qh;
        for (uint32_t ib = 0; ib < Q36_QK_K / 32; ib++) {
            float dl[2] = {
                d * (float)(2 * ((sc[ib / 2] >> (6 * (ib & 1))) & 7) + 1),
                d * (float)(2 * ((sc[ib / 2] >> (6 * (ib & 1) + 3)) & 7) + 1),
            };
            for (uint32_t l = 0; l < 4; l++) {
                uint32_t hi = l & 1 ? qh[l / 2] << 4 : qh[l / 2] << 8;
                const int8_t *grid = (const int8_t *)&q36_iq1s_grid[qs[l] | (hi & 0x700)];
                float delta = qh[l / 2] & (l & 1 ? 0x80 : 0x08) ? -0.125f : 0.125f;
                for (uint32_t j = 0; j < 8; j++) y[j] = dl[l / 2] * ((float)grid[j] + delta);
                y += 8;
            }
            qs += 4;
            qh += 2;
        }
    }
}

static bool q36_tensor_row_to_float(const q36_model *m, const q36_tensor *t, uint64_t row, float *dst, uint32_t n) {
    const uint8_t *src;
    uint64_t row_count;
    uint64_t row_bytes;
    if (!m || !t || !dst || t->ndim == 0 || t->dim[0] != (uint64_t)n) return false;
    row_count = t->elements / t->dim[0];
    if (row >= row_count || !tensor_nbytes(t->type, t->dim[0], &row_bytes)) return false;
    src = m->map + t->abs_offset + row * row_bytes;
    return q36_dequantize_row_from_ptr(t->type, src, dst, n);
}

static bool q36_tensor_row_ptr(const q36_model *m, const q36_tensor *t, uint64_t row, const uint8_t **src, uint64_t *row_bytes) {
    uint64_t row_count;
    uint64_t got_row_bytes;
    if (!m || !t || !src || t->ndim == 0) return false;
    row_count = t->elements / t->dim[0];
    if (row >= row_count || !tensor_nbytes(t->type, t->dim[0], &got_row_bytes)) return false;
    *src = m->map + t->abs_offset + row * got_row_bytes;
    if (row_bytes) *row_bytes = got_row_bytes;
    return true;
}

static bool q36_tensor_expert_row_ptr(const q36_model *m, const q36_tensor *t, uint32_t expert, uint32_t row,
                                      const uint8_t **src, uint64_t *row_bytes) {
    uint64_t rows_per_expert;
    uint64_t flat_row;
    if (!m || !t || !src || t->ndim != 3) return false;
    rows_per_expert = t->dim[1];
    if (expert >= t->dim[2] || row >= rows_per_expert) return false;
    flat_row = (uint64_t)expert * rows_per_expert + row;
    return q36_tensor_row_ptr(m, t, flat_row, src, row_bytes);
}

static Q36_MAYBE_UNUSED bool q36_tensor_expert_row_to_float(const q36_model *m, const q36_tensor *t, uint32_t expert, uint32_t row,
                                           float *dst, uint32_t n) {
    const uint8_t *src;
    uint64_t rows_per_expert;
    uint64_t flat_row;
    if (!m || !t || !dst || t->ndim != 3 || t->dim[0] != (uint64_t)n) return false;
    rows_per_expert = t->dim[1];
    if (expert >= t->dim[2] || row >= rows_per_expert) return false;
    flat_row = (uint64_t)expert * rows_per_expert + row;
    if (!q36_tensor_row_ptr(m, t, flat_row, &src, NULL)) return false;
    return q36_dequantize_row_from_ptr(t->type, src, dst, n);
}

static bool q36_tensor_get_plain(const q36_model *m, const q36_tensor *t, float *dst, uint32_t n) {
    if (!m || !t || !dst || t->ndim != 1 || t->dim[0] != (uint64_t)n) return false;
    return q36_dequantize_row_from_ptr(t->type, m->map + t->abs_offset, dst, n);
}

static float q36_tensor_scalar_or(const q36_model *m, const q36_tensor *t, float fallback) {
    float v = fallback;
    if (!t) return fallback;
    if (!q36_tensor_get_plain(m, t, &v, 1)) return fallback;
    return v;
}

static float q36_tensor_index_or(const q36_model *m, const q36_tensor *t, uint32_t idx, float fallback) {
    if (!m || !t || t->ndim != 1 || idx >= t->dim[0]) return fallback;
    if (t->type == Q36_TENSOR_F32) {
        const float *src = (const float *)(m->map + t->abs_offset);
        return src[idx];
    }
    if (t->type == Q36_TENSOR_F16 || t->type == Q36_TENSOR_BF16) {
        const uint16_t *src = (const uint16_t *)(m->map + t->abs_offset);
        return t->type == Q36_TENSOR_BF16 ? q36_bf16_to_f32(src[idx]) : q36_f16_to_f32(src[idx]);
    }
    return fallback;
}

static void q36_scale_inplace(float *x, uint32_t n, float scale) {
    if (!x || scale == 1.0f) return;
    for (uint32_t i = 0; i < n; i++) x[i] *= scale;
}

static bool q36_tensor_type_supports_q8k_dot(uint32_t type) {
    switch (type) {
    case Q36_TENSOR_Q2_K:
    case Q36_TENSOR_Q3_K:
    case Q36_TENSOR_Q4_K:
    case Q36_TENSOR_Q5_K:
    case Q36_TENSOR_Q6_K:
    case Q36_TENSOR_IQ2_XXS:
    case Q36_TENSOR_IQ2_XS:
    case Q36_TENSOR_IQ3_XXS:
    case Q36_TENSOR_IQ1_S:
    case Q36_TENSOR_IQ4_NL:
    case Q36_TENSOR_IQ2_S:
    case Q36_TENSOR_IQ3_S:
    case Q36_TENSOR_IQ4_XS:
    case Q36_TENSOR_IQ1_M:
        return true;
    default:
        return false;
    }
}

static bool q36_tensor_type_supports_q8_0_dot(uint32_t type) {
    return type == Q36_TENSOR_Q8_0 || type == Q36_TENSOR_IQ4_NL ||
           type == Q36_TENSOR_Q2_0 || type == Q36_TENSOR_NVFP4;
}

static bool q36_tensor_type_supports_prequant_dot(uint32_t type) {
    return q36_tensor_type_supports_q8k_dot(type) || q36_tensor_type_supports_q8_0_dot(type);
}

static bool q36_tensor_pair_can_fuse(const q36_tensor *t0,
                                     const q36_tensor *t1,
                                     uint32_t ndim,
                                     uint32_t in_dim,
                                     uint32_t out_dim) {
    if (!t0 || !t1 || t0->type != t1->type || t0->ndim != ndim || t1->ndim != ndim) return false;
    if (t0->dim[0] != in_dim || t1->dim[0] != in_dim || t0->dim[1] != out_dim || t1->dim[1] != out_dim) return false;
    if (ndim == 3 && t0->dim[2] != t1->dim[2]) return false;
    return q36_tensor_type_supports_prequant_dot(t0->type);
}

static float q36_dot_iq1(uint32_t type, const void *packed,
                           const q36_block_q8_k *x, uint32_t n) {
    float acc[8] = {0}, delta[8] = {0}, offset = 0;
    const q36_block_iq1_s *s = packed;
    const q36_block_iq1_m *m = packed;
    for (uint32_t b = 0; b < n / Q36_QK_K; b++) {
        int sums[8] = {0}, shifts[8] = {0}, shift = 0;
        const uint16_t *sc = type == Q36_TENSOR_IQ1_M ? (const uint16_t *)m[b].scales : NULL;
        uint16_t h = type == Q36_TENSOR_IQ1_S ? s[b].d :
            (sc[0] >> 12) | ((sc[1] >> 8) & 0xf0) |
            ((sc[2] >> 4) & 0xf00) | (sc[3] & 0xf000);
        for (uint32_t g = 0; g < 8; g++) {
            for (uint32_t l = 0; l < 4; l++) {
                uint32_t idx;
                int scale, sign;
                if (type == Q36_TENSOR_IQ1_S) {
                    uint16_t qh = s[b].qh[g];
                    idx = s[b].qs[g * 4 + l] | (((qh >> (3 * l)) & 7) << 8);
                    scale = 2 * ((qh >> 12) & 7) + 1;
                    sign = qh & 0x8000 ? -1 : 1;
                } else {
                    uint8_t qh = m[b].qh[g * 2 + l / 2];
                    idx = m[b].qs[g * 4 + l] | ((qh << (l & 1 ? 4 : 8)) & 0x700);
                    scale = 2 * ((sc[g / 2] >> (6 * (g & 1) + 3 * (l / 2))) & 7) + 1;
                    sign = qh & (l & 1 ? 0x80 : 8) ? -1 : 1;
                }
                const int8_t *grid = (const int8_t *)&q36_iq1s_grid[idx];
                const int8_t *q = x[b].qs + g * 32 + l * 8;
                for (uint32_t j = 0; j < 2; j++) {
                    int dot = 0, sum = 0;
                    for (uint32_t k = 0; k < 4; k++) {
                        dot += grid[j * 4 + k] * q[j * 4 + k];
                        sum += q[j * 4 + k];
                    }
                    sums[l * 2 + j] += dot * scale;
                    shifts[l * 2 + j] += sum * sign * scale;
                    shift += sum * sign * scale;
                }
            }
        }
        float d = q36_f16_to_f32(h) * x[b].d;
        for (uint32_t j = 0; j < 8; j++) {
            acc[j] = fmaf(d,(float)sums[j],acc[j]);
            if (type == Q36_TENSOR_IQ1_M) delta[j] = fmaf(d,(float)shifts[j],delta[j]);
        }
        if (type == Q36_TENSOR_IQ1_S) offset = fmaf(d,(float)shift,offset);
    }
    return q36_sum8(acc) + 0.125f * (type == Q36_TENSOR_IQ1_S ? offset : q36_sum8(delta));
}

static float q36_dot_iq3_xxs(const q36_block_iq3_xxs *w,
                              const q36_block_q8_k *x, uint32_t n) {
    /* Keep the eight integer-dot lanes until the final reduction. Folding
     * each block into one float changes rounding before the next quantizer. */
    float acc[8] = {0};
    for (uint32_t b = 0; b < n / Q36_QK_K; b++) {
        int sums[8] = {0};
        for (uint32_t g = 0; g < 8; g++) {
            uint32_t control;
            memcpy(&control,w[b].qs + 64 + 4 * g,4);
            int scale = 2 * (control >> 28) + 1;
            for (uint32_t j = 0; j < 8; j++) {
                const uint8_t *grid = q36_iq3xxs_grid_at(w[b].qs[g * 8 + j]);
                uint8_t signs = q36_ksigns_iq2xs[(control >> (7 * (j / 2))) & 127];
                int dot = 0;
                for (uint32_t k = 0; k < 4; k++) {
                    int value = grid[k];
                    if (signs & (1u << ((j % 2) * 4 + k))) value = -value;
                    dot += value * x[b].qs[g * 32 + j * 4 + k];
                }
                sums[j] += dot * scale;
            }
        }
        float d = q36_f16_to_f32(w[b].d) * x[b].d;
        for (uint32_t j = 0; j < 8; j++) acc[j] = fmaf(d,(float)sums[j],acc[j]);
    }
    for (uint32_t j = 0; j < 4; j++) acc[j] += acc[j + 4];
    return 0.25f * ((acc[0] + acc[2]) + (acc[1] + acc[3]));
}

static float q36_dot_q2_q6(bool q2, const void *weights,
                             const q36_block_q8_k *x, uint32_t n) {
    const q36_block_q2_k *w2 = weights;
    const q36_block_q6_k *w6 = weights;
    float acc[8] = {0};
    for (uint32_t b = 0; b < n / Q36_QK_K; b++) {
        int columns[32] = {0};
        for (uint32_t g = 0; g < 8; g++) {
            for (uint32_t half = 0; half < 2; half++) {
                int scale = q2 ? w2[b].scales[2 * g + half] & 15 : w6[b].scales[2 * g + half];
                for (uint32_t j = half * 16; j < half * 16 + 16; j++) {
                    int value;
                    if (q2) {
                        value = (w2[b].qs[(g / 4) * 32 + j] >> (2 * (g % 4))) & 3;
                    } else {
                        uint8_t low = w6[b].ql[(g / 4) * 64 + (g % 2) * 32 + j];
                        uint8_t high = w6[b].qh[(g / 4) * 32 + j];
                        value = ((low >> (4 * ((g % 4) / 2))) & 15) |
                                (((high >> (2 * (g % 4))) & 3) << 4);
                    }
                    columns[j] += value * scale * x[b].qs[g * 32 + j];
                }
            }
        }
        float d = q36_f16_to_f32(q2 ? w2[b].d : w6[b].d) * x[b].d;
        float dmin = q2 ? -q36_f16_to_f32(w2[b].dmin) * x[b].d : 0;
        for (uint32_t j = 0; j < 8; j++) {
            int dot = (columns[4 * j] + columns[4 * j + 1]) +
                      (columns[4 * j + 2] + columns[4 * j + 3]);
            if (q2) {
                int min = (w2[b].scales[2 * j] >> 4) * x[b].bsums[2 * j] +
                          (w2[b].scales[2 * j + 1] >> 4) * x[b].bsums[2 * j + 1];
                acc[j] = fmaf(dmin,(float)min,acc[j]);
            } else {
                dot -= 32 * (w6[b].scales[2 * j] * x[b].bsums[2 * j] +
                             w6[b].scales[2 * j + 1] * x[b].bsums[2 * j + 1]);
            }
            acc[j] = fmaf(d,(float)dot,acc[j]);
        }
    }
    return q36_sum8(acc);
}

#include "q36_dot_avx2.inc"

bool q36_quant_dot_q8_k(uint32_t type, const void *packed, const void *activation,
                         uint32_t n, float *out) {
    const uint8_t *row = packed;
    const q36_block_q8_k *q = activation;
    float weights[Q36_QK_K];
    float acc = 0.0f;
    float partial[8] = {0};
    float minimum[4] = {0};
    uint32_t block_bytes;
    if (!row || !q || !out || (n % Q36_QK_K) != 0 || !q36_tensor_type_supports_q8k_dot(type)) return false;
#if defined(__AVX2__) && defined(__FMA__)
    switch (type) {
    case Q36_TENSOR_Q4_K: *out=q36_q45k_avx2(packed,q,n,false); return true;
    case Q36_TENSOR_Q5_K: *out=q36_q45k_avx2(packed,q,n,true); return true;
    case Q36_TENSOR_IQ2_S: *out=q36_iqs_avx2(Q36_TENSOR_IQ2_S,row,q,n); return true;
    case Q36_TENSOR_IQ3_S: *out=q36_iqs_avx2(Q36_TENSOR_IQ3_S,row,q,n); return true;
    case Q36_TENSOR_IQ3_XXS: *out=q36_iqs_avx2(Q36_TENSOR_IQ3_XXS,row,q,n); return true;
    }
#endif
    if (type == Q36_TENSOR_IQ3_XXS) {
        *out = q36_dot_iq3_xxs(packed,activation,n);
        return true;
    }
    if (type == Q36_TENSOR_IQ1_S || type == Q36_TENSOR_IQ1_M) {
        *out = q36_dot_iq1(type,packed,activation,n);
        return true;
    }
    if (type == Q36_TENSOR_Q2_K) {
        *out = q36_dot_q2_q6(true,packed,activation,n);
        return true;
    }
    if (type == Q36_TENSOR_Q6_K) {
        *out = q36_dot_q2_q6(false,packed,activation,n);
        return true;
    }
    if (type >= sizeof(gguf_types) / sizeof(gguf_types[0]) || !gguf_types[type].block_bytes) return false;
    block_bytes = gguf_types[type].block_bytes * (Q36_QK_K / gguf_types[type].block_elems);
    for (uint32_t block = 0; block < n / Q36_QK_K; block++) {
        const uint8_t *src = row + (uint64_t)block * block_bytes;
        float d = 0.0f, dmin = 0.0f;
        int min_dot = 0;
        union { q36_block_q4_k q4; q36_block_q5_k q5; } copy;
        if (type == Q36_TENSOR_Q4_K || type == Q36_TENSOR_Q5_K) {
            const uint8_t *scales;
            if (type == Q36_TENSOR_Q4_K) {
                memcpy(&copy.q4, src, sizeof(copy.q4));
                d = q36_f16_to_f32(copy.q4.d);
                dmin = q36_f16_to_f32(copy.q4.dmin);
                copy.q4.dmin = 0;
                scales = copy.q4.scales;
                src = (const uint8_t *)&copy.q4;
            } else {
                memcpy(&copy.q5, src, sizeof(copy.q5));
                d = q36_f16_to_f32(copy.q5.d);
                dmin = q36_f16_to_f32(copy.q5.dmin);
                copy.q5.dmin = 0;
                scales = copy.q5.scales;
                src = (const uint8_t *)&copy.q5;
            }
            for (uint32_t i = 0; i < 8; i++) {
                uint8_t scale, min;
                q36_get_scale_min_k4(i, scales, &scale, &min);
                min_dot += min * (q[block].bsums[i * 2] + q[block].bsums[i * 2 + 1]);
            }
            for (uint32_t i = 0; type == Q36_TENSOR_Q4_K && i < 4; i++) {
                uint8_t scale, min0, min1;
                q36_get_scale_min_k4(2 * i,scales,&scale,&min0);
                q36_get_scale_min_k4(2 * i + 1,scales,&scale,&min1);
                int sum = min0 * (q[block].bsums[4 * i] + q[block].bsums[4 * i + 1]) +
                          min1 * (q[block].bsums[4 * i + 2] + q[block].bsums[4 * i + 3]);
                minimum[i] = fmaf(-dmin * q[block].d,(float)sum,minimum[i]);
            }
            if (type == Q36_TENSOR_Q5_K)
                minimum[0] = fmaf(-dmin * q[block].d,(float)min_dot,minimum[0]);
        } else if (type == Q36_TENSOR_Q3_K) {
            d = q36_f16_to_f32(((const q36_block_q3_k *)src)->d);
        } else if (type != Q36_TENSOR_IQ4_NL) {
            uint16_t h;
            memcpy(&h, src, sizeof(h));
            d = q36_f16_to_f32(h);
            if (type == Q36_TENSOR_IQ2_XXS || type == Q36_TENSOR_IQ2_XS ||
                type == Q36_TENSOR_IQ2_S) d *= 0.125f;
        }
        if (!q36_dequantize_row_from_ptr(type, src, weights, Q36_QK_K)) return false;
        if (type == Q36_TENSOR_IQ4_NL) {
            const q36_block_iq4_nl *w = (const q36_block_iq4_nl *)src;
            for (uint32_t group = 0; group < 8; group++) {
                d = q36_f16_to_f32(w[group].d);
                float inverse = d ? (float)(1.0 / (double)d) : 0.0f;
                int dot = 0;
                for (uint32_t i = group * 32; i < (group + 1) * 32; i++) {
                    float coefficient = weights[i] * inverse;
                    dot += (int)(coefficient + copysignf(0.5f, coefficient)) * q[block].qs[i];
                }
                acc += (d * q[block].d) * (float)dot;
            }
        } else {
            /* Fold the block scales after the integer dot, like the GGUF
             * reference kernels. Per-value float dequantization rounds twice. */
            float inverse = d ? (float)(1.0 / (double)d) : 0.0f;
            int sums[8] = {0}, columns[32] = {0};
            for (uint32_t i = 0; i < Q36_QK_K; i += 32) {
                for (uint32_t j = 0; j < 32; j++) {
                    float coefficient = weights[i + j] * inverse;
                    int value = (int)(coefficient + copysignf(0.5f,coefficient));
                    columns[j] += value * q[block].qs[i + j];
                }
            }
            for (uint32_t j = 0; j < 8; j++)
                sums[j] = (columns[4 * j] + columns[4 * j + 1]) +
                          (columns[4 * j + 2] + columns[4 * j + 3]);
            float scale = d * q[block].d;
            for (uint32_t j = 0; j < 8; j++) partial[j] = fmaf(scale,(float)sums[j],partial[j]);
        }
    }
    if (type != Q36_TENSOR_IQ4_NL) {
        for (uint32_t j = 0; j < 4; j++) partial[j] += partial[j + 4];
        acc = ((partial[0] + partial[2]) + (partial[1] + partial[3])) +
              ((minimum[0] + minimum[2]) + (minimum[1] + minimum[3]));
    }
    *out = acc;
    return true;
}

static bool q36_tensor_row_dot_q8k_pair(uint32_t type,
                                        const uint8_t *row0,
                                        const uint8_t *row1,
                                        const uint8_t *xq,
                                        uint32_t n,
                                        float *out0,
                                        float *out1) {
    if (!row0 || !row1 || !xq || !out0 || !out1 || (n % Q36_QK_K) != 0) return false;
    return q36_quant_dot_q8_k(type, row0, xq, n, out0) &&
           q36_quant_dot_q8_k(type, row1, xq, n, out1);
}

static bool q36_tensor_row_dot_prequant(uint32_t type, const uint8_t *row, const uint8_t *xq, uint32_t n, float *out) {
    if (q36_tensor_type_supports_q8_0_dot(type))
        return q36_quant_dot_q8_0_type(type,row,xq,n,out);
    return q36_quant_dot_q8_k(type, row, xq, n, out);
}

static bool q36_tensor_row_dot_prequant_pair(uint32_t type,
                                             const uint8_t *row0,
                                             const uint8_t *row1,
                                             const uint8_t *xq,
                                             uint32_t n,
                                             float *out0,
                                             float *out1) {
    if (q36_tensor_type_supports_q8_0_dot(type)) {
        if (!row0 || !row1 || !xq || !out0 || !out1 || (n % Q36_QK8_0) != 0) return false;
        return q36_quant_dot_q8_0_type(type,row0,xq,n,out0) &&
               q36_quant_dot_q8_0_type(type,row1,xq,n,out1);
    }
    return q36_tensor_row_dot_q8k_pair(type, row0, row1, xq, n, out0, out1);
}

typedef enum {
    Q36_ACTIVATION_QUANT_NONE,
    Q36_ACTIVATION_QUANT_Q8_K,
    Q36_ACTIVATION_QUANT_Q8_0,
} q36_activation_quant_kind;

static q36_activation_quant_kind q36_activation_quant_kind_for_type(uint32_t type) {
    if (q36_tensor_type_supports_q8_0_dot(type)) return Q36_ACTIVATION_QUANT_Q8_0;
    if (q36_tensor_type_supports_q8k_dot(type)) return Q36_ACTIVATION_QUANT_Q8_K;
    return Q36_ACTIVATION_QUANT_NONE;
}

static bool q36_activation_quant_valid_dim(q36_activation_quant_kind kind, uint32_t n) {
    switch (kind) {
    case Q36_ACTIVATION_QUANT_NONE:
        return true;
    case Q36_ACTIVATION_QUANT_Q8_K:
        return (n % Q36_QK_K) == 0;
    case Q36_ACTIVATION_QUANT_Q8_0:
        return (n % Q36_QK8_0) == 0;
    default:
        return false;
    }
}

static uint32_t q36_activation_quant_row_bytes(q36_activation_quant_kind kind, uint32_t n) {
    switch (kind) {
    case Q36_ACTIVATION_QUANT_Q8_K:
        return q36_q8k_row_bytes(n);
    case Q36_ACTIVATION_QUANT_Q8_0:
        return q36_q8_0_row_bytes(n);
    default:
        return 0;
    }
}

static bool q36_quantize_activation_row(q36_activation_quant_kind kind, const float *x, uint8_t *xq, uint32_t n) {
    if (kind == Q36_ACTIVATION_QUANT_NONE) return true;
    if (!x || !xq || !q36_activation_quant_valid_dim(kind, n)) return false;
    if (kind == Q36_ACTIVATION_QUANT_Q8_0) q36_quant_q8_0_activation(x, xq, (int64_t)n);
    else q36_quant_q8_k(x, xq, (int64_t)n);
    return true;
}

typedef struct {
    const float *x;
    uint8_t *xq;
    q36_activation_quant_kind kind;
    uint32_t in_dim;
    uint32_t row_bytes;
} q36_quantize_activation_batch_ctx;

typedef struct {
    float *out;
    const q36_engine *e;
    const q36_tensor *t;
    const float *x;
    const uint8_t *xq;
    uint32_t n_tok;
    uint32_t in_dim;
    uint32_t out_dim;
    uint32_t xq_row_bytes;
    float scale;
} q36_matmul_batch_ctx;

typedef struct {
    float *out0;
    float *out1;
    const q36_engine *e;
    const q36_tensor *t0;
    const q36_tensor *t1;
    const float *x;
    const uint8_t *xq;
    uint32_t n_tok;
    uint32_t in_dim;
    uint32_t out_dim;
    uint32_t xq_row_bytes;
    float scale0;
    float scale1;
} q36_matmul_pair_batch_ctx;

typedef struct {
    float *out;
    const q36_engine *e;
    const q36_tensor *t;
    uint32_t expert;
    const float *x;
    const uint8_t *xq;
    uint32_t n_tok;
    uint32_t in_dim;
    uint32_t out_dim;
    uint32_t xq_row_bytes;
    float scale;
} q36_expert_matmul_batch_ctx;

typedef struct {
    float *out0;
    float *out1;
    const q36_engine *e;
    const q36_tensor *t0;
    const q36_tensor *t1;
    uint32_t expert;
    const float *x;
    const uint8_t *xq;
    uint32_t n_tok;
    uint32_t in_dim;
    uint32_t out_dim;
    uint32_t xq_row_bytes;
    float scale0;
    float scale1;
} q36_expert_matmul_pair_batch_ctx;

typedef struct {
    float *out;
    const float *w;
    const float *x;
    uint32_t n_tok;
    uint32_t n;
} q36_vector_dot_batch_ctx;

typedef struct {
    float *x;
    uint32_t rows;
    uint32_t cols;
    float scale;
} q36_scale_rows_ctx;

typedef struct {
    float *dst;
    const float *a;
    const float *b;
    uint32_t rows;
    uint32_t cols;
} q36_add_rows_ctx;

typedef struct {
    float *dst;
    const float *src;
    const float *weight;
    uint32_t rows;
    uint32_t cols;
    float eps;
} q36_rms_norm_rows_ctx;

typedef struct {
    float *out;
    const float *gate;
    const float *up;
    uint32_t rows;
    uint32_t cols;
} q36_swiglu_rows_ctx;

static void q36_quantize_activation_batch_worker(void *opaque, uint64_t row0, uint64_t row1) {
    q36_quantize_activation_batch_ctx *ctx = (q36_quantize_activation_batch_ctx *)opaque;
    for (uint64_t t = row0; t < row1; t++) {
        q36_quantize_activation_row(ctx->kind,
                                    ctx->x + t * ctx->in_dim,
                                    ctx->xq + t * ctx->row_bytes,
                                    ctx->in_dim);
    }
}

static bool q36_quantize_activation_batch(q36_activation_quant_kind kind,
                                          const float *x,
                                          uint8_t *xq,
                                          uint32_t n_tok,
                                          uint32_t in_dim,
                                          uint32_t n_threads) {
    q36_quantize_activation_batch_ctx ctx;
    if (kind == Q36_ACTIVATION_QUANT_NONE) return true;
    if (!x || !xq || n_tok == 0 || !q36_activation_quant_valid_dim(kind, in_dim)) return false;
    ctx.x = x;
    ctx.xq = xq;
    ctx.kind = kind;
    ctx.in_dim = in_dim;
    ctx.row_bytes = q36_activation_quant_row_bytes(kind, in_dim);
    q36_parallel_for_rows(n_tok, 2, n_threads, q36_quantize_activation_batch_worker, &ctx);
    return true;
}

static bool q36_quantize_activation_batch_for_type(uint32_t type,
                                                   const float *x,
                                                   uint8_t *xq,
                                                   uint32_t n_tok,
                                                   uint32_t in_dim,
                                                   uint32_t n_threads) {
    return q36_quantize_activation_batch(q36_activation_quant_kind_for_type(type), x, xq, n_tok, in_dim, n_threads);
}

static void q36_matmul_batch_worker(void *opaque, uint64_t row0, uint64_t row1) {
    q36_matmul_batch_ctx *ctx = (q36_matmul_batch_ctx *)opaque;
    const q36_model *m = &ctx->e->model;
    for (uint64_t row = row0; row < row1; row++) {
        switch (ctx->t->type) {
        case Q36_TENSOR_F32: {
            const float *wr = (const float *)(m->map + ctx->t->abs_offset) + row * ctx->in_dim;
            for (uint32_t t = 0; t < ctx->n_tok; t++) {
                const float *xr = ctx->x + (uint64_t)t * ctx->in_dim;
                ctx->out[(uint64_t)t * ctx->out_dim + row] =
                    q36_dot_f32_strided(wr,1,xr,ctx->in_dim) * ctx->scale;
            }
            break;
        }
        case Q36_TENSOR_BF16: {
            const uint16_t *wr = (const uint16_t *)(m->map + ctx->t->abs_offset) + row * ctx->in_dim;
            for (uint32_t t = 0; t < ctx->n_tok; t++)
                ctx->out[(uint64_t)t * ctx->out_dim + row] = q36_quant_dot_bf16(
                    wr,ctx->x + (uint64_t)t * ctx->in_dim,ctx->in_dim) * ctx->scale;
            break;
        }
        case Q36_TENSOR_F16: {
            const uint16_t *wr = (const uint16_t *)(m->map + ctx->t->abs_offset) + row * ctx->in_dim;
            for (uint32_t t = 0; t < ctx->n_tok; t++) {
                const float *xr = ctx->x + (uint64_t)t * ctx->in_dim;
                double acc = 0.0;
                for (uint32_t i = 0; i < ctx->in_dim; i++) {
                    acc += (double)q36_f16_to_f32(wr[i]) * (double)xr[i];
                }
                ctx->out[(uint64_t)t * ctx->out_dim + row] = (float)acc * ctx->scale;
            }
            break;
        }
        default: {
            const uint8_t *src;
            if (!ctx->xq || !q36_tensor_row_ptr(m, ctx->t, row, &src, NULL)) continue;
            for (uint32_t t = 0; t < ctx->n_tok; t++) {
                float v = 0.0f;
                if (!q36_tensor_row_dot_prequant(ctx->t->type, src,
                                                 ctx->xq + (uint64_t)t * ctx->xq_row_bytes,
                                                 ctx->in_dim, &v)) continue;
                ctx->out[(uint64_t)t * ctx->out_dim + row] = v * ctx->scale;
            }
            break;
        }
        }
    }
}

static void q36_matmul_pair_batch_worker(void *opaque, uint64_t row0, uint64_t row1) {
    q36_matmul_pair_batch_ctx *ctx = (q36_matmul_pair_batch_ctx *)opaque;
    const q36_model *m = &ctx->e->model;
    for (uint64_t row = row0; row < row1; row++) {
        const uint8_t *src0;
        const uint8_t *src1;
        if (!ctx->xq ||
            !q36_tensor_row_ptr(m, ctx->t0, row, &src0, NULL) ||
            !q36_tensor_row_ptr(m, ctx->t1, row, &src1, NULL)) {
            continue;
        }
        for (uint32_t t = 0; t < ctx->n_tok; t++) {
            float v0 = 0.0f;
            float v1 = 0.0f;
            if (!q36_tensor_row_dot_prequant_pair(ctx->t0->type, src0, src1,
                                                  ctx->xq + (uint64_t)t * ctx->xq_row_bytes,
                                                  ctx->in_dim, &v0, &v1)) {
                continue;
            }
            ctx->out0[(uint64_t)t * ctx->out_dim + row] = v0 * ctx->scale0;
            ctx->out1[(uint64_t)t * ctx->out_dim + row] = v1 * ctx->scale1;
        }
    }
}

static void q36_expert_matmul_batch_worker(void *opaque, uint64_t row0, uint64_t row1) {
    q36_expert_matmul_batch_ctx *ctx = (q36_expert_matmul_batch_ctx *)opaque;
    const q36_model *m = &ctx->e->model;
    for (uint64_t row = row0; row < row1; row++) {
        switch (ctx->t->type) {
        case Q36_TENSOR_F32: {
            uint64_t flat = (uint64_t)ctx->expert * ctx->out_dim + row;
            const float *wr = (const float *)(m->map + ctx->t->abs_offset) + flat * ctx->in_dim;
            for (uint32_t t = 0; t < ctx->n_tok; t++) {
                const float *xr = ctx->x + (uint64_t)t * ctx->in_dim;
                double acc = 0.0;
                for (uint32_t i = 0; i < ctx->in_dim; i++) acc += (double)wr[i] * (double)xr[i];
                ctx->out[(uint64_t)t * ctx->out_dim + row] = (float)acc * ctx->scale;
            }
            break;
        }
        case Q36_TENSOR_F16: {
            uint64_t flat = (uint64_t)ctx->expert * ctx->out_dim + row;
            const uint16_t *wr = (const uint16_t *)(m->map + ctx->t->abs_offset) + flat * ctx->in_dim;
            for (uint32_t t = 0; t < ctx->n_tok; t++) {
                const float *xr = ctx->x + (uint64_t)t * ctx->in_dim;
                double acc = 0.0;
                for (uint32_t i = 0; i < ctx->in_dim; i++) acc += (double)q36_f16_to_f32(wr[i]) * (double)xr[i];
                ctx->out[(uint64_t)t * ctx->out_dim + row] = (float)acc * ctx->scale;
            }
            break;
        }
        default: {
            const uint8_t *src;
            if (!ctx->xq || !q36_tensor_expert_row_ptr(m, ctx->t, ctx->expert, (uint32_t)row, &src, NULL)) continue;
            for (uint32_t t = 0; t < ctx->n_tok; t++) {
                float v = 0.0f;
                if (!q36_tensor_row_dot_prequant(ctx->t->type, src,
                                                 ctx->xq + (uint64_t)t * ctx->xq_row_bytes,
                                                 ctx->in_dim, &v)) continue;
                ctx->out[(uint64_t)t * ctx->out_dim + row] = v * ctx->scale;
            }
            break;
        }
        }
    }
}

static void q36_expert_matmul_pair_batch_worker(void *opaque, uint64_t row0, uint64_t row1) {
    q36_expert_matmul_pair_batch_ctx *ctx = (q36_expert_matmul_pair_batch_ctx *)opaque;
    const q36_model *m = &ctx->e->model;
    for (uint64_t row = row0; row < row1; row++) {
        const uint8_t *src0;
        const uint8_t *src1;
        if (!ctx->xq ||
            !q36_tensor_expert_row_ptr(m, ctx->t0, ctx->expert, (uint32_t)row, &src0, NULL) ||
            !q36_tensor_expert_row_ptr(m, ctx->t1, ctx->expert, (uint32_t)row, &src1, NULL)) {
            continue;
        }
        for (uint32_t t = 0; t < ctx->n_tok; t++) {
            float v0 = 0.0f;
            float v1 = 0.0f;
            if (!q36_tensor_row_dot_prequant_pair(ctx->t0->type, src0, src1,
                                                  ctx->xq + (uint64_t)t * ctx->xq_row_bytes,
                                                  ctx->in_dim, &v0, &v1)) {
                continue;
            }
            ctx->out0[(uint64_t)t * ctx->out_dim + row] = v0 * ctx->scale0;
            ctx->out1[(uint64_t)t * ctx->out_dim + row] = v1 * ctx->scale1;
        }
    }
}

static void q36_vector_dot_batch_worker(void *opaque, uint64_t row0, uint64_t row1) {
    q36_vector_dot_batch_ctx *ctx = (q36_vector_dot_batch_ctx *)opaque;
    for (uint64_t row = row0; row < row1; row++) {
        const float *xr = ctx->x + row * ctx->n;
        ctx->out[row] = q36_dot_f32_strided(ctx->w,1,xr,ctx->n);
    }
}

static void q36_scale_rows_worker(void *opaque, uint64_t row0, uint64_t row1) {
    q36_scale_rows_ctx *ctx = (q36_scale_rows_ctx *)opaque;
    for (uint64_t row = row0; row < row1; row++) {
        float *xr = ctx->x + row * ctx->cols;
        for (uint32_t i = 0; i < ctx->cols; i++) xr[i] *= ctx->scale;
    }
}

static void q36_add_rows_worker(void *opaque, uint64_t row0, uint64_t row1) {
    q36_add_rows_ctx *ctx = (q36_add_rows_ctx *)opaque;
    for (uint64_t row = row0; row < row1; row++) {
        float *dr = ctx->dst + row * ctx->cols;
        const float *ar = ctx->a + row * ctx->cols;
        const float *br = ctx->b + row * ctx->cols;
        for (uint32_t i = 0; i < ctx->cols; i++) dr[i] = ar[i] + br[i];
    }
}

static void q36_rms_norm_rows_worker(void *opaque, uint64_t row0, uint64_t row1) {
    q36_rms_norm_rows_ctx *ctx = (q36_rms_norm_rows_ctx *)opaque;
    for (uint64_t row = row0; row < row1; row++) {
        q36_ref_rms_norm(ctx->dst + row * ctx->cols,
                         ctx->src + row * ctx->cols,
                         ctx->weight,
                         ctx->cols,
                         ctx->eps);
    }
}

static void q36_swiglu_rows_worker(void *opaque, uint64_t row0, uint64_t row1) {
    q36_swiglu_rows_ctx *ctx = (q36_swiglu_rows_ctx *)opaque;
    for (uint64_t row = row0; row < row1; row++) {
        float *orow = ctx->out + row * ctx->cols;
        const float *grow = ctx->gate + row * ctx->cols;
        const float *urow = ctx->up + row * ctx->cols;
        for (uint32_t i = 0; i < ctx->cols; i++)
            orow[i] = q36_siluf(grow[i]) * urow[i];
    }
}

static bool q36_tensor_matmul_batch_prequant(const q36_engine *e,
                                             const q36_tensor *t,
                                             const float *x,
                                             const uint8_t *xq,
                                             float *out,
                                             uint32_t n_tok,
                                             uint32_t in_dim,
                                             uint32_t out_dim,
                                             float scale) {
    q36_matmul_batch_ctx ctx;
    q36_activation_quant_kind kind;
    uint64_t ops;
    uint64_t min_rows;
    if (!e || !t || !x || !out || t->ndim != 2 || t->dim[0] != in_dim || t->dim[1] != out_dim) return false;
    kind = q36_activation_quant_kind_for_type(t->type);
    if (kind != Q36_ACTIVATION_QUANT_NONE && (!xq || !q36_activation_quant_valid_dim(kind, in_dim))) return false;
    ctx.out = out;
    ctx.e = e;
    ctx.t = t;
    ctx.x = x;
    ctx.xq = xq;
    ctx.n_tok = n_tok;
    ctx.in_dim = in_dim;
    ctx.out_dim = out_dim;
    ctx.xq_row_bytes = q36_activation_quant_row_bytes(kind, in_dim);
    ctx.scale = scale;
    ops = (uint64_t)n_tok * in_dim * out_dim;
    min_rows = ops >= 262144u ? 1u : 64u;
    q36_parallel_for_rows(out_dim, min_rows, e->n_threads, q36_matmul_batch_worker, &ctx);
    return true;
}

static bool q36_tensor_matmul_pair_batch_prequant(const q36_engine *e,
                                                  const q36_tensor *t0,
                                                  const q36_tensor *t1,
                                                  const float *x,
                                                  const uint8_t *xq,
                                                  float *out0,
                                                  float *out1,
                                                  uint32_t n_tok,
                                                  uint32_t in_dim,
                                                  uint32_t out_dim,
                                                  float scale0,
                                                  float scale1) {
    q36_matmul_pair_batch_ctx ctx;
    q36_activation_quant_kind kind;
    uint64_t ops;
    uint64_t min_rows;
    if (!e || !t0 || !t1 || !x || !out0 || !out1) return false;
    if (!q36_tensor_pair_can_fuse(t0, t1, 2, in_dim, out_dim)) return false;
    kind = q36_activation_quant_kind_for_type(t0->type);
    if (kind != Q36_ACTIVATION_QUANT_NONE && (!xq || !q36_activation_quant_valid_dim(kind, in_dim))) return false;
    ctx.out0 = out0;
    ctx.out1 = out1;
    ctx.e = e;
    ctx.t0 = t0;
    ctx.t1 = t1;
    ctx.x = x;
    ctx.xq = xq;
    ctx.n_tok = n_tok;
    ctx.in_dim = in_dim;
    ctx.out_dim = out_dim;
    ctx.xq_row_bytes = q36_activation_quant_row_bytes(kind, in_dim);
    ctx.scale0 = scale0;
    ctx.scale1 = scale1;
    ops = (uint64_t)n_tok * in_dim * out_dim * 2u;
    min_rows = ops >= 262144u ? 1u : 64u;
    q36_parallel_for_rows(out_dim, min_rows, e->n_threads, q36_matmul_pair_batch_worker, &ctx);
    return true;
}

static bool q36_tensor_expert_matmul_batch_prequant(const q36_engine *e,
                                                    const q36_tensor *t,
                                                    uint32_t expert,
                                                    const float *x,
                                                    const uint8_t *xq,
                                                    float *out,
                                                    uint32_t n_tok,
                                                    uint32_t in_dim,
                                                    uint32_t out_dim,
                                                    float scale) {
    q36_expert_matmul_batch_ctx ctx;
    q36_activation_quant_kind kind;
    uint64_t ops;
    uint64_t min_rows;
    if (!e || !t || !x || !out || t->ndim != 3 || t->dim[0] != in_dim || t->dim[1] != out_dim) return false;
    kind = q36_activation_quant_kind_for_type(t->type);
    if (kind != Q36_ACTIVATION_QUANT_NONE && (!xq || !q36_activation_quant_valid_dim(kind, in_dim))) return false;
    ctx.out = out;
    ctx.e = e;
    ctx.t = t;
    ctx.expert = expert;
    ctx.x = x;
    ctx.xq = xq;
    ctx.n_tok = n_tok;
    ctx.in_dim = in_dim;
    ctx.out_dim = out_dim;
    ctx.xq_row_bytes = q36_activation_quant_row_bytes(kind, in_dim);
    ctx.scale = scale;
    ops = (uint64_t)n_tok * in_dim * out_dim;
    min_rows = ops >= 262144u ? 1u : 64u;
    q36_parallel_for_rows(out_dim, min_rows, e->n_threads, q36_expert_matmul_batch_worker, &ctx);
    return true;
}

static bool q36_tensor_expert_matmul_pair_batch_prequant(const q36_engine *e,
                                                         const q36_tensor *t0,
                                                         const q36_tensor *t1,
                                                         uint32_t expert,
                                                         const float *x,
                                                         const uint8_t *xq,
                                                         float *out0,
                                                         float *out1,
                                                         uint32_t n_tok,
                                                         uint32_t in_dim,
                                                         uint32_t out_dim,
                                                         float scale0,
                                                         float scale1) {
    q36_expert_matmul_pair_batch_ctx ctx;
    q36_activation_quant_kind kind;
    uint64_t ops;
    uint64_t min_rows;
    if (!e || !t0 || !t1 || !x || !out0 || !out1) return false;
    if (!q36_tensor_pair_can_fuse(t0, t1, 3, in_dim, out_dim)) return false;
    kind = q36_activation_quant_kind_for_type(t0->type);
    if (kind != Q36_ACTIVATION_QUANT_NONE && (!xq || !q36_activation_quant_valid_dim(kind, in_dim))) return false;
    ctx.out0 = out0;
    ctx.out1 = out1;
    ctx.e = e;
    ctx.t0 = t0;
    ctx.t1 = t1;
    ctx.expert = expert;
    ctx.x = x;
    ctx.xq = xq;
    ctx.n_tok = n_tok;
    ctx.in_dim = in_dim;
    ctx.out_dim = out_dim;
    ctx.xq_row_bytes = q36_activation_quant_row_bytes(kind, in_dim);
    ctx.scale0 = scale0;
    ctx.scale1 = scale1;
    ops = (uint64_t)n_tok * in_dim * out_dim * 2u;
    min_rows = ops >= 262144u ? 1u : 64u;
    q36_parallel_for_rows(out_dim, min_rows, e->n_threads, q36_expert_matmul_pair_batch_worker, &ctx);
    return true;
}

static void q36_tensor_vector_dot_batch(float *out,
                                        const float *w,
                                        const float *x,
                                        uint32_t n_tok,
                                        uint32_t n,
                                        uint32_t n_threads) {
    q36_vector_dot_batch_ctx ctx;
    if (!out || !w || !x || n_tok == 0) return;
    ctx.out = out;
    ctx.w = w;
    ctx.x = x;
    ctx.n_tok = n_tok;
    ctx.n = n;
    q36_parallel_for_rows(n_tok, 2, n_threads, q36_vector_dot_batch_worker, &ctx);
}

static Q36_MAYBE_UNUSED void q36_scale_rows(float *x, uint32_t rows, uint32_t cols, float scale, uint32_t n_threads) {
    q36_scale_rows_ctx ctx;
    if (!x || scale == 1.0f || rows == 0) return;
    ctx.x = x;
    ctx.rows = rows;
    ctx.cols = cols;
    ctx.scale = scale;
    q36_parallel_for_rows(rows, (uint64_t)rows * cols >= 4096u ? 1u : 64u,
                          n_threads, q36_scale_rows_worker, &ctx);
}

static void q36_add_rows(float *dst,
                         const float *a,
                         const float *b,
                         uint32_t rows,
                         uint32_t cols,
                         uint32_t n_threads) {
    q36_add_rows_ctx ctx;
    if (!dst || !a || !b || rows == 0) return;
    ctx.dst = dst;
    ctx.a = a;
    ctx.b = b;
    ctx.rows = rows;
    ctx.cols = cols;
    q36_parallel_for_rows(rows, (uint64_t)rows * cols >= 4096u ? 1u : 64u,
                          n_threads, q36_add_rows_worker, &ctx);
}

static uint32_t q36_activation_layers(const q36_engine *e) {
    return e->variant == Q36_VARIANT_INKLING ? INK_SLOTS : Q36_N_LAYER;
}

static void q36_directional_steering_project_rows(float *x,
                                                   const float *dirs,
                                                   uint32_t layer,
                                                   uint32_t rows,
                                                   float scale) {
    if (!x || !dirs || rows == 0 || scale == 0.0f) return;
    const float *dir = dirs + (uint64_t)layer * Q36_N_EMBD;
    for (uint32_t row = 0; row < rows; row++) {
        float *xr = x + (uint64_t)row * Q36_N_EMBD;
        float dot = 0.0f;
        for (uint32_t i = 0; i < Q36_N_EMBD; i++) dot += xr[i] * dir[i];
        float coeff = scale * dot;
        for (uint32_t i = 0; i < Q36_N_EMBD; i++) xr[i] -= coeff * dir[i];
    }
}

static void q36_dump_select(q36_session *s, uint32_t pos, uint32_t rows,
                              bool last_prompt) {
    q36_engine *e = s->engine;
    s->dump_active = false;
    if (!e->activation_dump_prefix || !rows) return;
    if (e->activation_dump_pos == -1) {
        if (!last_prompt) return;
        s->dump_first = rows - 1u;
        s->dump_count = 1;
    } else if (e->activation_dump_pos == -2) {
        s->dump_first = 0;
        s->dump_count = rows;
    } else {
        uint32_t target = (uint32_t)e->activation_dump_pos;
        if (target < pos || target - pos >= rows) return;
        s->dump_first = target - pos;
        s->dump_count = 1;
    }
    s->dump_pos = pos + s->dump_first;
    s->dump_active = true;
}

static bool q36_dump_wants(q36_session *s, uint32_t kind, uint32_t layer) {
    q36_engine *e = s->engine;
    return s->dump_active && (e->activation_dump_mask & (1u << kind)) &&
           (e->activation_dump_layer < 0 || (uint32_t)e->activation_dump_layer == layer) &&
           (kind != Q36_DUMP_OUTPUT_NORM || layer + 1u == q36_activation_layers(e));
}

static bool q36_dump_write(q36_session *s, uint32_t kind, uint32_t layer,
                            uint32_t pos, const float *row) {
    q36_engine *e = s->engine;
    size_t size = strlen(e->activation_dump_prefix) + 96;
    char *path = xmalloc(size);
    /* Keep the extractor's pos0 naming for its default final-prompt capture. */
    if (e->activation_dump_pos == -1) pos = 0;
    snprintf(path, size, "%s_%s-%u_pos%u.bin", e->activation_dump_prefix,
             q36_dump_names[kind], layer, pos);
    FILE *fp = fopen(path, "wb");
    bool ok = fp && q36_all_finite(row, Q36_N_EMBD);
    if (ok) ok = fwrite(row, sizeof(float), Q36_N_EMBD, fp) == Q36_N_EMBD;
    if (fp && fclose(fp) != 0) ok = false;
    if (!ok) fprintf(stderr, "q36: failed to capture activation row: %s\n", path);
    free(path);
    return ok;
}

static bool q36_dump_activation_cpu(q36_session *s, uint32_t kind,
                                     uint32_t layer, const float *x) {
    if (!q36_dump_wants(s, kind, layer)) return true;
    for (uint32_t i = 0; i < s->dump_count; i++) {
        if (!q36_dump_write(s, kind, layer, s->dump_pos + i,
                x + (uint64_t)(s->dump_first + i) * Q36_N_EMBD)) return false;
    }
    return true;
}

#ifndef Q36_NO_GPU
static bool q36_dump_activation_gpu(q36_session *s, uint32_t kind,
                                     uint32_t layer, q36_gpu_tensor *x) {
    if (!q36_dump_wants(s, kind, layer)) return true;
    uint64_t bytes = (uint64_t)Q36_N_EMBD * sizeof(float);
    if (s->dump_count == 1) {
        /* Queue one selected row per stream and layer, then read after the
         * graph finishes. All-position diagnostics use bounded host scratch. */
        uint64_t slot = (uint64_t)s->engine->activation_dump_slot[kind] *
                        q36_activation_layers(s->engine) + layer;
        return q36_gpu_tensor_copy(s->engine->activation_dump_gpu, slot * bytes,
                                   x, s->dump_first * bytes, bytes) != 0;
    }
    float *rows = xmalloc((size_t)(s->dump_count * bytes));
    bool ok = q36_gpu_tensor_read(x, s->dump_first * bytes, rows, s->dump_count * bytes) != 0;
    for (uint32_t i = 0; ok && i < s->dump_count; i++)
        ok = q36_dump_write(s, kind, layer, s->dump_pos + i,
                             rows + (uint64_t)i * Q36_N_EMBD);
    free(rows);
    return ok;
}

static bool q36_dump_activations_gpu(q36_session *s) {
    if (s->dump_count != 1) return true;
    uint32_t layers = q36_activation_layers(s->engine);
    uint64_t bytes = (uint64_t)s->engine->activation_dump_slots * layers * Q36_N_EMBD * sizeof(float);
    float *rows = xmalloc((size_t)bytes);
    bool ok = q36_gpu_tensor_read(s->engine->activation_dump_gpu, 0, rows, bytes) != 0;
    for (uint32_t kind = 0; ok && kind < Q36_DUMP_COUNT; kind++) {
        for (uint32_t il = 0; ok && il < layers; il++) {
            if (!q36_dump_wants(s, kind, il)) continue;
            uint64_t slot = (uint64_t)s->engine->activation_dump_slot[kind] * layers + il;
            ok = q36_dump_write(s, kind, il, s->dump_pos, rows + slot * Q36_N_EMBD);
        }
    }
    free(rows);
    return ok;
}
#endif

static void q36_rms_norm_rows(float *dst,
                              const float *src,
                              const float *weight,
                              uint32_t rows,
                              uint32_t cols,
                              float eps,
                              uint32_t n_threads) {
    q36_rms_norm_rows_ctx ctx;
    if (!dst || !src || rows == 0) return;
    ctx.dst = dst;
    ctx.src = src;
    ctx.weight = weight;
    ctx.rows = rows;
    ctx.cols = cols;
    ctx.eps = eps;
    q36_parallel_for_rows(rows, (uint64_t)rows * cols >= 4096u ? 1u : 64u,
                          n_threads, q36_rms_norm_rows_worker, &ctx);
}

static void q36_swiglu_rows(float *out,
                            const float *gate,
                            const float *up,
                            uint32_t rows,
                            uint32_t cols,
                            uint32_t n_threads) {
    q36_swiglu_rows_ctx ctx;
    if (!out || !gate || !up || rows == 0) return;
    ctx.out = out;
    ctx.gate = gate;
    ctx.up = up;
    ctx.rows = rows;
    ctx.cols = cols;
    q36_parallel_for_rows(rows, (uint64_t)rows * cols >= 4096u ? 1u : 64u,
                          n_threads, q36_swiglu_rows_worker, &ctx);
}

static bool q36_tensor_matvec_prequant(const q36_engine *e,
                                       const q36_tensor *t,
                                       const float *x,
                                       const uint8_t *xq,
                                       float *out,
                                       float *rowbuf,
                                       uint32_t in_dim,
                                       uint32_t out_dim) {
    (void)rowbuf;
    return q36_tensor_matmul_batch_prequant(e, t, x, xq, out, 1, in_dim, out_dim, 1.0f);
}

static bool q36_tensor_matvec_pair_prequant(const q36_engine *e,
                                            const q36_tensor *t0,
                                            const q36_tensor *t1,
                                            const float *x,
                                            const uint8_t *xq,
                                            float *out0,
                                            float *out1,
                                            float *rowbuf,
                                            uint32_t in_dim,
                                            uint32_t out_dim,
                                            float scale0,
                                            float scale1) {
    (void)rowbuf;
    return q36_tensor_matmul_pair_batch_prequant(e, t0, t1, x, xq, out0, out1, 1, in_dim, out_dim, scale0, scale1);
}

static bool q36_tensor_matvec(const q36_engine *e, const q36_tensor *t, const float *x, float *out,
                              float *rowbuf, uint32_t in_dim, uint32_t out_dim) {
    uint8_t xq[Q36_MAX_Q8_K_BYTES];
    const uint8_t *xq_src = NULL;
    q36_activation_quant_kind kind;
    if (!e || !t || !x || !out) return false;
    kind = q36_activation_quant_kind_for_type(t->type);
    if (kind != Q36_ACTIVATION_QUANT_NONE &&
        q36_activation_quant_valid_dim(kind, in_dim) &&
        q36_activation_quant_row_bytes(kind, in_dim) <= Q36_MAX_Q8_K_BYTES &&
        q36_quantize_activation_row(kind, x, xq, in_dim)) {
        xq_src = xq;
    }
    return q36_tensor_matvec_prequant(e, t, x, xq_src, out, rowbuf, in_dim, out_dim);
}

static bool q36_tensor_expert_matvec_prequant(const q36_engine *e,
                                              const q36_tensor *t,
                                              uint32_t expert,
                                              const float *x,
                                              const uint8_t *xq,
                                              float *out,
                                              float *rowbuf,
                                              uint32_t in_dim,
                                              uint32_t out_dim) {
    (void)rowbuf;
    return q36_tensor_expert_matmul_batch_prequant(e, t, expert, x, xq, out, 1, in_dim, out_dim, 1.0f);
}

static bool q36_tensor_expert_matvec_pair_prequant(const q36_engine *e,
                                                   const q36_tensor *t0,
                                                   const q36_tensor *t1,
                                                   uint32_t expert,
                                                   const float *x,
                                                   const uint8_t *xq,
                                                   float *out0,
                                                   float *out1,
                                                   float *rowbuf,
                                                   uint32_t in_dim,
                                                   uint32_t out_dim,
                                                   float scale0,
                                                   float scale1) {
    (void)rowbuf;
    return q36_tensor_expert_matmul_pair_batch_prequant(e, t0, t1, expert,
                                                         x, xq, out0, out1,
                                                         1, in_dim, out_dim,
                                                         scale0, scale1);
}

static bool q36_tensor_expert_matvec(const q36_engine *e, const q36_tensor *t, uint32_t expert,
                                     const float *x, float *out, float *rowbuf,
                                     uint32_t in_dim, uint32_t out_dim) {
    uint8_t xq[Q36_MAX_Q8_K_BYTES];
    const uint8_t *xq_src = NULL;
    q36_activation_quant_kind kind;
    if (!e || !t || !x || !out) return false;
    kind = q36_activation_quant_kind_for_type(t->type);
    if (kind != Q36_ACTIVATION_QUANT_NONE &&
        q36_activation_quant_valid_dim(kind, in_dim) &&
        q36_activation_quant_row_bytes(kind, in_dim) <= Q36_MAX_Q8_K_BYTES &&
        q36_quantize_activation_row(kind, x, xq, in_dim)) {
        xq_src = xq;
    }
    return q36_tensor_expert_matvec_prequant(e, t, expert, x, xq_src, out, rowbuf, in_dim, out_dim);
}

static void cursor_error(q36_cursor *c, const char *msg) {
    if (c->error[0] == '\0') {
        snprintf(c->error, sizeof(c->error), "%s at byte %" PRIu64, msg, c->pos);
    }
}

static bool cursor_has(q36_cursor *c, uint64_t n) {
    if (n > c->size || c->pos > c->size - n) {
        cursor_error(c, "truncated GGUF file");
        return false;
    }
    return true;
}

static bool cursor_read(q36_cursor *c, void *dst, uint64_t n) {
    if (!cursor_has(c, n)) return false;
    memcpy(dst, c->base + c->pos, (size_t)n);
    c->pos += n;
    return true;
}

static bool cursor_skip(q36_cursor *c, uint64_t n) {
    if (!cursor_has(c, n)) return false;
    c->pos += n;
    return true;
}

static bool cursor_u32(q36_cursor *c, uint32_t *v) {
    return cursor_read(c, v, sizeof(*v));
}

static bool cursor_u64(q36_cursor *c, uint64_t *v) {
    return cursor_read(c, v, sizeof(*v));
}

static bool cursor_string(q36_cursor *c, q36_str *s) {
    uint64_t len = 0;
    if (!cursor_u64(c, &len)) return false;
    if (!cursor_has(c, len)) return false;
    s->ptr = (const char *)(c->base + c->pos);
    s->len = len;
    c->pos += len;
    return true;
}

static uint64_t align_up(uint64_t value, uint64_t alignment) {
    uint64_t rem = value % alignment;
    if (rem == 0) return value;
    if (value > UINT64_MAX - (alignment - rem)) q36_die("GGUF alignment overflow");
    return value + alignment - rem;
}

static uint64_t scalar_value_size(uint32_t type) {
    switch (type) {
    case GGUF_VALUE_UINT8:
    case GGUF_VALUE_INT8:
    case GGUF_VALUE_BOOL:
        return 1;
    case GGUF_VALUE_UINT16:
    case GGUF_VALUE_INT16:
        return 2;
    case GGUF_VALUE_UINT32:
    case GGUF_VALUE_INT32:
    case GGUF_VALUE_FLOAT32:
        return 4;
    case GGUF_VALUE_UINT64:
    case GGUF_VALUE_INT64:
    case GGUF_VALUE_FLOAT64:
        return 8;
    default:
        return 0;
    }
}

static bool skip_value(q36_cursor *c, uint32_t type, int depth) {
    if (depth > 8) {
        cursor_error(c, "metadata array nesting is too deep");
        return false;
    }

    {
        uint64_t scalar = scalar_value_size(type);
        if (scalar != 0) return cursor_skip(c, scalar);
    }

    if (type == GGUF_VALUE_STRING) {
        q36_str ignored;
        return cursor_string(c, &ignored);
    }

    if (type == GGUF_VALUE_ARRAY) {
        uint32_t item_type = 0;
        uint64_t len = 0;
        uint64_t item_size = 0;
        if (!cursor_u32(c, &item_type)) return false;
        if (!cursor_u64(c, &len)) return false;
        item_size = scalar_value_size(item_type);
        if (item_size != 0) {
            if (len > UINT64_MAX / item_size) {
                cursor_error(c, "metadata array is too large");
                return false;
            }
            return cursor_skip(c, len * item_size);
        }
        for (uint64_t i = 0; i < len; i++) {
            if (!skip_value(c, item_type, depth + 1)) return false;
        }
        return true;
    }

    cursor_error(c, "unknown GGUF metadata type");
    return false;
}

static const gguf_type_info *tensor_type(uint32_t type) {
    uint32_t n = (uint32_t)(sizeof(gguf_types) / sizeof(gguf_types[0]));
    if (type >= n || gguf_types[type].name == NULL) return NULL;
    return &gguf_types[type];
}

static const char *tensor_type_name(uint32_t type) {
    const gguf_type_info *info = tensor_type(type);
    return info ? info->name : "unknown";
}

static bool tensor_nbytes(uint32_t type, uint64_t elements, uint64_t *bytes) {
    const gguf_type_info *info = tensor_type(type);
    uint64_t blocks = 0;
    if (!info || info->block_elems == 0) return false;
    blocks = (elements + info->block_elems - 1) / info->block_elems;
    if (blocks > UINT64_MAX / info->block_bytes) return false;
    *bytes = blocks * info->block_bytes;
    return true;
}

static q36_cursor cursor_at(const q36_model *m, uint64_t pos) {
    q36_cursor c;
    c.base = m->map;
    c.size = m->size;
    c.pos = pos;
    c.error[0] = '\0';
    return c;
}

static q36_kv *model_find_kv(const q36_model *m, const char *key) {
    for (uint64_t i = 0; i < m->n_kv; i++) {
        if (q36_streq(m->kv[i].key, key)) return &m->kv[i];
    }
    return NULL;
}

static bool model_get_string(const q36_model *m, const char *key, q36_str *out) {
    q36_kv *kv = model_find_kv(m, key);
    q36_cursor c;
    if (!kv || kv->type != GGUF_VALUE_STRING) return false;
    c = cursor_at(m, kv->value_pos);
    return cursor_string(&c, out);
}

static bool model_get_u32(const q36_model *m, const char *key, uint32_t *out) {
    q36_kv *kv = model_find_kv(m, key);
    q36_cursor c;
    if (!kv || kv->type != GGUF_VALUE_UINT32) return false;
    c = cursor_at(m, kv->value_pos);
    return cursor_u32(&c, out);
}

static bool model_get_u64_compat(const q36_model *m, const char *key, uint64_t *out) {
    q36_kv *kv = model_find_kv(m, key);
    q36_cursor c;
    if (!kv) return false;
    c = cursor_at(m, kv->value_pos);
    if (kv->type == GGUF_VALUE_UINT64) return cursor_u64(&c, out);
    if (kv->type == GGUF_VALUE_UINT32) {
        uint32_t v = 0;
        if (!cursor_u32(&c, &v)) return false;
        *out = v;
        return true;
    }
    return false;
}

static bool model_get_f32_compat(const q36_model *m, const char *key, float *out) {
    q36_kv *kv = model_find_kv(m, key);
    q36_cursor c;
    if (!kv) return false;
    c = cursor_at(m, kv->value_pos);
    if (kv->type == GGUF_VALUE_FLOAT32) return cursor_read(&c, out, sizeof(*out));
    if (kv->type == GGUF_VALUE_FLOAT64) {
        double v = 0.0;
        if (!cursor_read(&c, &v, sizeof(v))) return false;
        *out = (float)v;
        return true;
    }
    if (kv->type == GGUF_VALUE_UINT32) {
        uint32_t v = 0;
        if (!cursor_u32(&c, &v)) return false;
        *out = (float)v;
        return true;
    }
    if (kv->type == GGUF_VALUE_INT32) {
        int32_t v = 0;
        if (!cursor_read(&c, &v, sizeof(v))) return false;
        *out = (float)v;
        return true;
    }
    return false;
}

static bool model_get_bool(const q36_model *m, const char *key, bool *out) {
    q36_kv *kv = model_find_kv(m, key);
    q36_cursor c;
    uint8_t v = 0;
    if (!kv || kv->type != GGUF_VALUE_BOOL) return false;
    c = cursor_at(m, kv->value_pos);
    if (!cursor_read(&c, &v, sizeof(v))) return false;
    *out = v != 0;
    return true;
}

static bool model_get_array(const q36_model *m, const char *key, q36_array_ref *out) {
    q36_kv *kv = model_find_kv(m, key);
    q36_cursor c;
    if (!kv || kv->type != GGUF_VALUE_ARRAY) return false;
    c = cursor_at(m, kv->value_pos);
    if (!cursor_u32(&c, &out->type)) return false;
    if (!cursor_u64(&c, &out->len)) return false;
    out->data_pos = c.pos;
    return true;
}

static void model_close(q36_model *m) {
    if (!m) return;
    free(m->ngram_path);
    free(m->projection_views);
    free(m->kv);
    free(m->tensors);
    if (m->map) munmap((void *)m->map, (size_t)m->size);
    if (m->fd >= 0) close(m->fd);
    if (m->ngram_fd > 0) close(m->ngram_fd);
    memset(m, 0, sizeof(*m));
    m->fd = -1;
}

static void parse_metadata(q36_model *m, q36_cursor *c) {
    uint64_t remaining = c->size - c->pos;
    if (m->n_kv > remaining / 12 ||
        m->n_kv > SIZE_MAX / sizeof(m->kv[0]))
        q36_die("GGUF metadata count exceeds file size");
    m->kv = xcalloc((size_t)m->n_kv, sizeof(m->kv[0]));
    m->alignment = 32;
    for (uint64_t i = 0; i < m->n_kv; i++) {
        q36_kv *kv = &m->kv[i];
        if (!cursor_string(c, &kv->key)) q36_die(c->error);
        if (!cursor_u32(c, &kv->type)) q36_die(c->error);
        kv->value_pos = c->pos;
        if (q36_streq(kv->key, "general.alignment") && kv->type == GGUF_VALUE_UINT32) {
            q36_cursor tmp = cursor_at(m, kv->value_pos);
            uint32_t align = 0;
            if (cursor_u32(&tmp, &align) && align != 0) m->alignment = align;
        }
        if (!skip_value(c, kv->type, 0)) q36_die(c->error);
    }
}

static void parse_tensors(q36_model *m, q36_cursor *c) {
    uint64_t remaining = c->size - c->pos;
    if (m->n_tensors > remaining / 32 ||
        m->n_tensors > SIZE_MAX / sizeof(m->tensors[0]))
        q36_die("GGUF tensor count exceeds file size");
    m->tensors = xcalloc((size_t)m->n_tensors, sizeof(m->tensors[0]));
    for (uint64_t i = 0; i < m->n_tensors; i++) {
        q36_tensor *t = &m->tensors[i];
        if (!cursor_string(c, &t->name)) q36_die(c->error);
        if (!cursor_u32(c, &t->ndim)) q36_die(c->error);
        if (t->ndim == 0 || t->ndim > Q36_MAX_DIMS) q36_die("tensor has an unsupported number of dimensions");
        t->elements = 1;
        for (uint32_t d = 0; d < t->ndim; d++) {
            if (!cursor_u64(c, &t->dim[d])) q36_die(c->error);
            if (t->dim[d] != 0 && t->elements > UINT64_MAX / t->dim[d]) q36_die("tensor element count overflow");
            t->elements *= t->dim[d];
        }
        if (!cursor_u32(c, &t->type)) q36_die(c->error);
        if (!cursor_u64(c, &t->rel_offset)) q36_die(c->error);
        if (!tensor_nbytes(t->type, t->elements, &t->bytes)) {
            fprintf(stderr, "q36: unsupported tensor type %u for %.*s\n", t->type, (int)t->name.len, t->name.ptr);
            exit(1);
        }
    }
    m->tensor_data_pos = align_up(c->pos, m->alignment);
    for (uint64_t i = 0; i < m->n_tensors; i++) {
        q36_tensor *t = &m->tensors[i];
        if (t->rel_offset > UINT64_MAX - m->tensor_data_pos) q36_die("tensor offset overflow");
        t->abs_offset = m->tensor_data_pos + t->rel_offset;
        if (t->bytes != 0 && (t->abs_offset > m->size || t->bytes > m->size - t->abs_offset)) {
            q36_die("tensor points outside GGUF file");
        }
        if (t->bytes > m->max_tensor_bytes) m->max_tensor_bytes = t->bytes;
    }
}

static void model_open(q36_model *m, const char *path, bool graph_mapping) {
    struct stat st;
    int fd;
    void *map;
    q36_cursor c;
    uint32_t magic = 0;
    memset(m, 0, sizeof(*m));
    m->fd = -1;
    m->ngram_fd = -1;
    fd = open(path, O_RDONLY);
    if (fd == -1) q36_die_errno("cannot open model", path);
    if (fstat(fd, &st) == -1) q36_die_errno("cannot stat model", path);
    if (st.st_size < 32) q36_die("model file is too small to be GGUF");
    if ((uintmax_t)st.st_size > SIZE_MAX) q36_die("model file is too large to map");
    map = mmap(NULL, (size_t)st.st_size, PROT_READ, graph_mapping ? MAP_SHARED : MAP_PRIVATE, fd, 0);
    if (map == MAP_FAILED) q36_die_errno("cannot mmap model", path);
    m->fd = fd;
    m->map = map;
    m->size = (uint64_t)st.st_size;
    c = cursor_at(m, 0);
    if (!cursor_u32(&c, &magic)) q36_die(c.error);
    if (magic != Q36_GGUF_MAGIC) q36_die("model is not a GGUF file");
    if (!cursor_u32(&c, &m->version)) q36_die(c.error);
    if (!cursor_u64(&c, &m->n_tensors)) q36_die(c.error);
    if (!cursor_u64(&c, &m->n_kv)) q36_die(c.error);
    if (m->version != 3) q36_die("only GGUF v3 is supported");
    parse_metadata(m, &c);
    parse_tensors(m, &c);
}

static q36_tensor *model_find_tensor(const q36_model *m, const char *name) {
    size_t len = strlen(name);
    for (uint64_t i = 0; i < m->n_tensors; i++) {
        if (m->tensors[i].name.len == len && memcmp(m->tensors[i].name.ptr, name, len) == 0) {
            return &m->tensors[i];
        }
    }
    return NULL;
}

static uint32_t required_u32(const q36_model *m, const char *key) {
    uint32_t v = 0;
    if (!model_get_u32(m, key, &v)) {
        fprintf(stderr, "q36: required metadata key is missing: %s\n", key);
        exit(1);
    }
    return v;
}

static float required_f32(const q36_model *m, const char *key) {
    float v = 0.0f;
    if (!model_get_f32_compat(m, key, &v)) {
        fprintf(stderr, "q36: required metadata key is missing: %s\n", key);
        exit(1);
    }
    return v;
}

static q36_str required_string(const q36_model *m, const char *key) {
    q36_str s = {0};
    if (!model_get_string(m, key, &s)) {
        fprintf(stderr, "q36: required metadata key is missing: %s\n", key);
        exit(1);
    }
    return s;
}

static q36_tensor *required_tensor(const q36_model *m, const char *name) {
    q36_tensor *t = model_find_tensor(m, name);
    if (!t) {
        fprintf(stderr, "q36: required tensor is missing: %s\n", name);
        exit(1);
    }
    return t;
}

static q36_tensor *tensor_by_namef(const q36_model *m, const char *fmt, uint32_t layer) {
    char name[128];
    int n = snprintf(name, sizeof(name), fmt, layer);
    if (n < 0 || (size_t)n >= sizeof(name)) q36_die("tensor name is too long");
    return model_find_tensor(m, name);
}

static q36_tensor *required_tensorf(const q36_model *m, const char *fmt, uint32_t layer) {
    char name[128];
    int n = snprintf(name, sizeof(name), fmt, layer);
    if (n < 0 || (size_t)n >= sizeof(name)) q36_die("tensor name is too long");
    return required_tensor(m, name);
}

typedef struct {
    const q36_model *model;
    const q36_tensor *weight;
    const float *input;
    float *output;
    uint32_t rows;
    uint32_t in_dim;
    uint32_t out_dim;
    bool add;
} q36_vision_mm_ctx;

static void q36_vision_mm_worker(void *opaque, uint64_t row0, uint64_t row1) {
    q36_vision_mm_ctx *c = opaque;
    const uint16_t *weight = (const uint16_t *)(c->model->map + c->weight->abs_offset);
    for (uint64_t o = row0; o < row1; o++) {
        const uint16_t *wr = weight + o * c->in_dim;
        for (uint32_t r = 0; r < c->rows; r++) {
            const float *x = c->input + (uint64_t)r * c->in_dim;
            double sum = 0.0;
            for (uint32_t i = 0; i < c->in_dim; i++)
                sum += (double)q36_f16_to_f32(wr[i]) * x[i];
            float *dst = c->output + (uint64_t)r * c->out_dim + o;
            if (c->add) *dst += (float)sum;
            else *dst = (float)sum;
        }
    }
}

static bool q36_vision_mm(q36_engine *e, const q36_tensor *weight,
                          const float *input, float *output,
                          uint32_t rows, uint32_t in_dim, uint32_t out_dim,
                          bool add) {
    q36_model *m = &e->vision_model;
    if (!weight || weight->type != Q36_TENSOR_F16 ||
        weight->elements != (uint64_t)in_dim * out_dim ||
        (weight->ndim == 2 &&
         (weight->dim[0] != in_dim || weight->dim[1] != out_dim)))
        return false;
    if (e->backend == Q36_BACKEND_VULKAN) {
#if !defined(Q36_NO_GPU) && !defined(Q36_METAL)
        uint64_t in_bytes = (uint64_t)rows * in_dim * sizeof(float);
        uint64_t out_bytes = (uint64_t)rows * out_dim * sizeof(float);
        q36_gpu_tensor *gx = q36_gpu_tensor_alloc_uninitialized(in_bytes);
        q36_gpu_tensor *gy = q36_gpu_tensor_alloc_uninitialized(out_bytes);
        float *tmp = add ? malloc((size_t)out_bytes) : output;
        int ok = gx && gy && tmp && q36_gpu_tensor_write(gx, 0, input, in_bytes) &&
            q36_gpu_vision_matmul_f16_disk(gy, m->fd, weight->abs_offset,
                                           in_dim, out_dim, gx, rows) &&
            q36_gpu_tensor_read(gy, 0, tmp, out_bytes);
        if (ok && add)
            for (uint64_t i = 0, n = (uint64_t)rows * out_dim; i < n; i++)
                output[i] += tmp[i];
        if (add) free(tmp);
        q36_gpu_tensor_free(gx);
        q36_gpu_tensor_free(gy);
#ifdef POSIX_FADV_DONTNEED
        posix_fadvise(m->fd, (off_t)weight->abs_offset, (off_t)weight->bytes,
                      POSIX_FADV_DONTNEED);
#endif
        if (ok) return true;
        return false;
#endif
    }
    q36_vision_mm_ctx c = {m, weight, input, output, rows, in_dim, out_dim, add};
    q36_parallel_for_rows(out_dim, 4, e->n_threads, q36_vision_mm_worker, &c);
#ifdef POSIX_FADV_DONTNEED
    posix_fadvise(m->fd, (off_t)weight->abs_offset, (off_t)weight->bytes,
                  POSIX_FADV_DONTNEED);
#endif
    return true;
}

static const float *q36_vision_f32(const q36_model *m, const q36_tensor *t,
                                   uint32_t n) {
    if (!t || t->type != Q36_TENSOR_F32 || t->elements != n) return NULL;
    return (const float *)(m->map + t->abs_offset);
}

static void q36_vision_layer_norm(float *out, const float *x,
                                  const float *weight, const float *bias,
                                  uint32_t rows, uint32_t width, float eps) {
    for (uint32_t r = 0; r < rows; r++) {
        const float *xr = x + (uint64_t)r * width;
        float *yr = out + (uint64_t)r * width;
        double mean = 0.0, variance = 0.0;
        for (uint32_t i = 0; i < width; i++) mean += xr[i];
        mean /= width;
        for (uint32_t i = 0; i < width; i++) {
            double d = xr[i] - mean;
            variance += d * d;
        }
        float inv = 1.0f / sqrtf((float)(variance / width) + eps);
        for (uint32_t i = 0; i < width; i++)
            yr[i] = (xr[i] - (float)mean) * inv * weight[i] + bias[i];
    }
}

static void q36_vision_bias_residual(float *x, const float *bias,
                                     const float *residual,
                                     uint32_t rows, uint32_t width) {
    for (uint64_t i = 0, n = (uint64_t)rows * width; i < n; i++)
        x[i] += bias[i % width] + (residual ? residual[i] : 0.0f);
}

static void q36_vision_gelu_bias(float *x, const float *bias,
                                 uint32_t rows, uint32_t width) {
    const float k = 0.7071067811865475f;
    for (uint64_t i = 0, n = (uint64_t)rows * width; i < n; i++) {
        float v = bias ? x[i] + bias[i % width] : x[i];
        x[i] = 0.5f * v * (1.0f + erff(v * k));
    }
}

typedef struct {
    const float *qkv;
    float *out;
    uint32_t rows;
    uint32_t head_dim;
} q36_vision_attn_ctx;

static void q36_vision_attention_worker(void *opaque, uint64_t row0, uint64_t row1) {
    q36_vision_attn_ctx *c = opaque;
    const uint32_t dim = c->head_dim, width = 16u * dim;
    const float scale = 1.0f / sqrtf((float)dim);
    for (uint64_t job = row0; job < row1; job++) {
        uint32_t row = (uint32_t)(job / 16u), head = (uint32_t)(job % 16u);
        const float *q = c->qkv + (uint64_t)row * 3u * width + head * dim;
        float *dst = c->out + (uint64_t)row * width + head * dim;
        float max_score = -INFINITY, denom = 0.0f;
        memset(dst, 0, dim * sizeof(*dst));
        for (uint32_t kr = 0; kr < c->rows; kr++) {
            const float *k = c->qkv + (uint64_t)kr * 3u * width + width + head * dim;
            const float *v = k + width;
            float score = 0.0f;
            for (uint32_t d = 0; d < dim; d++) score += q[d] * k[d];
            score *= scale;
            float next = fmaxf(max_score, score);
            float old_scale = isfinite(max_score) ? expf(max_score - next) : 0.0f;
            float new_scale = expf(score - next);
            denom = denom * old_scale + new_scale;
            for (uint32_t d = 0; d < dim; d++)
                dst[d] = dst[d] * old_scale + new_scale * v[d];
            max_score = next;
        }
        for (uint32_t d = 0; d < dim; d++) dst[d] /= denom;
    }
}

static bool q36_vision_attention(q36_engine *e, const float *qkv,
                                 float *out, uint32_t rows, uint32_t head_dim) {
#if !defined(Q36_NO_GPU) && !defined(Q36_METAL)
    if (e->backend == Q36_BACKEND_VULKAN) {
        uint64_t out_bytes = (uint64_t)rows * 16u * head_dim * sizeof(float);
        uint64_t qkv_bytes = 3u * out_bytes;
        q36_gpu_tensor *gqkv = q36_gpu_tensor_alloc_uninitialized(qkv_bytes);
        q36_gpu_tensor *gout = q36_gpu_tensor_alloc_uninitialized(out_bytes);
        int ok = gqkv && gout && q36_gpu_tensor_write(gqkv, 0, qkv, qkv_bytes) &&
            q36_gpu_vision_attention(gout, gqkv, rows, head_dim) &&
            q36_gpu_tensor_read(gout, 0, out, out_bytes);
        q36_gpu_tensor_free(gqkv);
        q36_gpu_tensor_free(gout);
        return ok != 0;
    }
#endif
    q36_vision_attn_ctx ac = {qkv, out, rows, head_dim};
    q36_parallel_for_rows((uint64_t)rows * 16u, 8, e->n_threads,
                          q36_vision_attention_worker, &ac);
    return true;
}

static void q36_vision_rope(float *qkv, uint32_t rows, uint32_t grid_width) {
    for (uint32_t r = 0; r < rows; r++) {
        uint32_t group = r / 4u, within = r & 3u;
        uint32_t y = (group / (grid_width / 2u)) * 2u + within / 2u;
        uint32_t x = (group % (grid_width / 2u)) * 2u + within % 2u;
        for (uint32_t part = 0; part < 2u; part++) {
            for (uint32_t h = 0; h < 16u; h++) {
                float *v = qkv + (uint64_t)r * 3456u + part * 1152u + h * 72u;
                for (uint32_t p = 0; p < 36u; p++) {
                    uint32_t pos = p < 18u ? y : x;
                    uint32_t freq = p % 18u;
                    float angle = pos * powf(10000.0f, -(float)freq / 18.0f);
                    float cs = cosf(angle), sn = sinf(angle);
                    float a = v[p], b = v[p + 36u];
                    v[p] = a * cs - b * sn;
                    v[p + 36u] = b * cs + a * sn;
                }
            }
        }
    }
}

static q36_tensor *q36_vision_tensorf(const q36_model *m, uint32_t layer,
                                      const char *suffix) {
    char name[96];
    int n = snprintf(name, sizeof(name), "v.blk.%u.%s", layer, suffix);
    if (n < 0 || (size_t)n >= sizeof(name)) return NULL;
    return model_find_tensor(m, name);
}

static void q36_model_drop_pages(const q36_model *m) {
#ifdef MADV_DONTNEED
    madvise((void *)m->map, (size_t)m->size, MADV_DONTNEED);
#endif
#ifdef POSIX_FADV_DONTNEED
    posix_fadvise(m->fd, 0, (off_t)m->size, POSIX_FADV_DONTNEED);
#endif
}

#include "q36_vision_stream.inc"
#include "q36_muse_vision.inc"

enum { INK_V_WIDTH = 1024, INK_V_FF = 4096, INK_V_LAYERS = 23, INK_V_POS = 32 };

static void ink_vision_position(float *x, const float *position, uint32_t w, uint32_t h) {
    for (uint32_t y = 0; y < h; y++) {
        float iy = fminf(INK_V_POS - 1, fmaxf(0, (y + 0.5f) * INK_V_POS / h - 0.5f));
        uint32_t y0 = (uint32_t)iy, y1 = y0 + (y0 + 1 < INK_V_POS);
        float dy = iy - y0;
        for (uint32_t z = 0; z < w; z++) {
            float ix = fminf(INK_V_POS - 1, fmaxf(0, (z + 0.5f) * INK_V_POS / w - 0.5f));
            uint32_t x0 = (uint32_t)ix, x1 = x0 + (x0 + 1 < INK_V_POS);
            float dx = ix - x0;
            const float *a = position + (y0 * INK_V_POS + x0) * INK_V_WIDTH;
            const float *b = position + (y0 * INK_V_POS + x1) * INK_V_WIDTH;
            const float *c = position + (y1 * INK_V_POS + x0) * INK_V_WIDTH;
            const float *d = position + (y1 * INK_V_POS + x1) * INK_V_WIDTH;
            for (uint32_t i = 0; i < INK_V_WIDTH; i++)
                x[i] += a[i] * (1-dx) * (1-dy) + b[i] * dx * (1-dy) +
                        c[i] * (1-dx) * dy + d[i] * dx * dy;
            x += INK_V_WIDTH;
        }
    }
}

static void ink_vision_rope(float *qkv, uint32_t rows, uint32_t w) {
    float freq[16];
    for (unsigned i = 0; i < 16; i++) freq[i] = powf(10000.0f, -(float)i / 16);
    // Leave CLS at (0, 0). Each patch starts at (1, 1) plus its grid offset.
    for (uint32_t r = 1; r < rows; r++) {
        uint32_t pos[2] = {(r-1) % w + 1, (r-1) / w + 1};
        for (unsigned axis = 0; axis < 2; axis++) for (unsigned i = 0; i < 16; i++) {
            float angle = pos[axis] * freq[i], cs = cosf(angle), sn = sinf(angle);
            float *v = qkv + (size_t)r * 3 * INK_V_WIDTH + axis * 32 + i * 2;
            for (unsigned h = 0; h < 32; h++, v += 64) {
                float a = v[0], b = v[1];
                v[0] = a * cs - b * sn;
                v[1] = b * cs + a * sn;
            }
        }
    }
}

static bool ink_vision_layer(q36_engine *e, uint32_t il, uint32_t rows, uint32_t w,
                             float *x, float *norm, float *qkv, float *work, float *wide) {
    const q36_model *m = &e->vision_model;
    const char *norm_names[] = {"ln1.weight", "ln1.bias", "ln2.weight", "ln2.bias"};
    const float *ln[4];
    for (unsigned i = 0; i < 4; i++)
        if (!(ln[i] = q36_vision_f32(m, q36_vision_tensorf(m, il, norm_names[i]), INK_V_WIDTH))) return false;
    const float *ls1 = q36_vision_f32(m, q36_vision_tensorf(m, il, "ls1.weight"), INK_V_WIDTH);
    const float *ls2 = q36_vision_f32(m, q36_vision_tensorf(m, il, "ls2.weight"), INK_V_WIDTH);
    const float *ab = q36_vision_f32(m, q36_vision_tensorf(m, il, "attn_out.bias"), INK_V_WIDTH);
    const float *ub = q36_vision_f32(m, q36_vision_tensorf(m, il, "ffn_up.bias"), INK_V_FF);
    const float *db = q36_vision_f32(m, q36_vision_tensorf(m, il, "ffn_down.bias"), INK_V_WIDTH);
    if (!ls1 || !ls2 || !ab || !ub || !db) return false;

    q36_vision_layer_norm(norm, x, ln[0], ln[1], rows, INK_V_WIDTH, 1e-5f);
    const char *weights[] = {"attn_q.weight", "attn_k.weight", "attn_v.weight"};
    const char *biases[] = {"attn_q.bias", "attn_k.bias", "attn_v.bias"};
    for (unsigned p = 0; p < 3; p++) {
        const float *bias = q36_vision_f32(m, q36_vision_tensorf(m, il, biases[p]), INK_V_WIDTH);
        if (!bias || !q36_vision_mm(e, q36_vision_tensorf(m, il, weights[p]), norm, work,
                                   rows, INK_V_WIDTH, INK_V_WIDTH, false)) return false;
        for (uint32_t r = 0; r < rows; r++) for (uint32_t i = 0; i < INK_V_WIDTH; i++)
            qkv[((size_t)r * 3 + p) * INK_V_WIDTH + i] = work[(size_t)r * INK_V_WIDTH + i] + bias[i];
    }
    ink_vision_rope(qkv, rows, w);
    if (!q36_vision_attention(e, qkv, work, rows, 64u) ||
        !q36_vision_mm(e, q36_vision_tensorf(m, il, "attn_out.weight"), work, norm,
                       rows, INK_V_WIDTH, INK_V_WIDTH, false)) return false;
    for (size_t i = 0; i < (size_t)rows * INK_V_WIDTH; i++)
        x[i] += (norm[i] + ab[i % INK_V_WIDTH]) * ls1[i % INK_V_WIDTH];
    q36_vision_layer_norm(norm, x, ln[2], ln[3], rows, INK_V_WIDTH, 1e-5f);
    if (!q36_vision_mm(e, q36_vision_tensorf(m, il, "ffn_up.weight"), norm, wide,
                       rows, INK_V_WIDTH, INK_V_FF, false)) return false;
    q36_vision_gelu_bias(wide, ub, rows, INK_V_FF);
    if (!q36_vision_mm(e, q36_vision_tensorf(m, il, "ffn_down.weight"), wide, norm,
                       rows, INK_V_FF, INK_V_WIDTH, false)) return false;
    for (size_t i = 0; i < (size_t)rows * INK_V_WIDTH; i++)
        x[i] += (norm[i] + db[i % INK_V_WIDTH]) * ls2[i % INK_V_WIDTH];
    return true;
}

static int ink_vision_encode(q36_engine *e, const q36_image *image,
                             q36_vision_embedding *out, char *err, size_t errlen) {
    const q36_model *m = &e->vision_model;
    q36_image_patches patches;
    if (!q36_image_preprocess_inkling(&patches, image, err, errlen)) return 0;
    const uint32_t rows = patches.patch_count + 1, w = patches.grid_width, h = patches.grid_height;
    const uint32_t merged = patches.image_token_count;
    size_t base = (size_t)rows * INK_V_WIDTH;
    float *x = malloc(base * sizeof(float)), *norm = malloc(base * sizeof(float));
    float *work = malloc(base * sizeof(float)), *qkv = malloc(3 * base * sizeof(float));
    float *wide = malloc((size_t)rows * INK_V_FF * sizeof(float));
    const char *failure = "unable to allocate Inkling vision workspace";
    if (!x || !norm || !work || !qkv || !wide) goto done;

    const float *cls = q36_vision_f32(m, model_find_tensor(m, "v.class_embd"), INK_V_WIDTH);
    const float *cls_pos = q36_vision_f32(m, model_find_tensor(m, "v.class_position_embd.weight"), INK_V_WIDTH);
    const float *pos = q36_vision_f32(m, model_find_tensor(m, "v.position_embd.weight"), INK_V_WIDTH * INK_V_POS * INK_V_POS);
    const float *pre_w = q36_vision_f32(m, model_find_tensor(m, "v.pre_ln.weight"), INK_V_WIDTH);
    const float *pre_b = q36_vision_f32(m, model_find_tensor(m, "v.pre_ln.bias"), INK_V_WIDTH);
    q36_tensor *patch = model_find_tensor(m, "v.patch_embd.weight");
    failure = "invalid Inkling vision input tensors";
    if (!cls || !cls_pos || !pos || !pre_w || !pre_b || !patch || patch->ndim != 4 ||
        patch->dim[0] != 20 || patch->dim[1] != 20 || patch->dim[2] != 3 || patch->dim[3] != INK_V_WIDTH ||
        !q36_vision_mm(e, patch, patches.patches, x + INK_V_WIDTH,
                       rows - 1, 20 * 20 * 3, INK_V_WIDTH, false)) goto done;
    for (unsigned i = 0; i < INK_V_WIDTH; i++) x[i] = cls[i] + cls_pos[i];
    ink_vision_position(x + INK_V_WIDTH, pos, w, h);
    q36_vision_layer_norm(x, x, pre_w, pre_b, rows, INK_V_WIDTH, 1e-5f);
    failure = "Inkling vision encoder layer failed";
    for (unsigned il = 0; il < INK_V_LAYERS; il++)
        if (!ink_vision_layer(e, il, rows, w, x, norm, qkv, work, wide)) goto done;

    // Merge 2x2 tiles in raster order after discarding CLS.
    float *tiles = qkv;
    for (uint32_t y = 0; y < h; y += 2) for (uint32_t z = 0; z < w; z += 2)
        for (uint32_t dy = 0; dy < 2; dy++) {
            memcpy(tiles, x + (size_t)(1 + (y + dy) * w + z) * INK_V_WIDTH, 2u * INK_V_WIDTH * sizeof(float));
            tiles += 2u * INK_V_WIDTH;
        }
    failure = "Inkling vision projector failed";
    if (!q36_vision_mm(e, model_find_tensor(m, "mm.1.weight"), qkv, wide,
                       merged, INK_V_FF, INK_V_FF, false)) goto done;
    q36_vision_gelu_bias(wide, NULL, merged, INK_V_FF);
    out->data = malloc((size_t)merged * Q36_N_EMBD * sizeof(float));
    if (!out->data || !q36_vision_mm(e, model_find_tensor(m, "mm.2.weight"), wide, out->data,
                                     merged, INK_V_FF, Q36_N_EMBD, false)) {
        free(out->data);
        out->data = NULL;
        goto done;
    }
    out->token_count = merged;
    out->grid_width = w / 2;
    out->grid_height = h / 2;
    out->width = image->width;
    out->height = image->height;
    memcpy(out->fingerprint, image->fingerprint, sizeof(out->fingerprint));
    failure = NULL;
done:
    free(x); free(norm); free(work); free(qkv); free(wide);
    q36_image_patches_free(&patches);
    q36_model_drop_pages(m);
    if (failure && err && errlen) snprintf(err, errlen, "%s", failure);
    return !failure;
}

static int q36_vision_encode_image(q36_engine *e, const q36_image *image,
                                   q36_vision_embedding *out,
                                   char *err, size_t errlen) {
    q36_model *m = &e->vision_model;
    q36_image_patches patches = {0};
    float *x = NULL, *norm = NULL, *qkv = NULL, *work = NULL, *wide = NULL;
    int ok = 0;
    if (!e->vision_ready || !q36_image_preprocess_qwen3vl(
            &patches, image, 1024u, err, errlen)) return 0;
    uint32_t rows = patches.patch_count;
    uint32_t merged = rows / 4u;
    uint64_t base_values = (uint64_t)rows * 1152u;
    x = malloc(base_values * sizeof(*x));
    norm = malloc(base_values * sizeof(*norm));
    work = malloc(base_values * sizeof(*work));
    qkv = malloc((uint64_t)rows * 3456u * sizeof(*qkv));
    wide = malloc((uint64_t)rows * 4304u * sizeof(*wide));
    if (!x || !norm || !work || !qkv || !wide) {
        if (err && errlen) snprintf(err, errlen, "unable to allocate vision workspace");
        goto done;
    }

    q36_tensor *patch0 = model_find_tensor(m, "v.patch_embd.weight");
    q36_tensor *patch1 = model_find_tensor(m, "v.patch_embd.weight.1");
    q36_tensor *patch_bias_t = model_find_tensor(m, "v.patch_embd.bias");
    q36_tensor *position_t = model_find_tensor(m, "v.position_embd.weight");
    const float *patch_bias = q36_vision_f32(m, patch_bias_t, 1152u);
    const float *position = q36_vision_f32(m, position_t, 1152u * 2304u);
    if (!patch_bias || !position ||
        !q36_vision_mm(e, patch0, patches.patches, x, rows, 768u, 1152u, false) ||
        !q36_vision_mm(e, patch1, patches.patches, x, rows, 768u, 1152u, true)) {
        if (err && errlen) snprintf(err, errlen, "invalid Qwen3-VL patch tensors");
        goto done;
    }
    for (uint32_t r = 0; r < rows; r++) {
        uint32_t group = r / 4u, within = r & 3u;
        uint32_t gy = (group / (patches.grid_width / 2u)) * 2u + within / 2u;
        uint32_t gx = (group % (patches.grid_width / 2u)) * 2u + within % 2u;
        float sy = patches.grid_height == 1 ? 0.0f : gy * 47.0f / (patches.grid_height - 1u);
        float sx = patches.grid_width == 1 ? 0.0f : gx * 47.0f / (patches.grid_width - 1u);
        uint32_t y0 = (uint32_t)floorf(sy), x0 = (uint32_t)floorf(sx);
        uint32_t y1 = y0 < 47u ? y0 + 1u : y0, x1 = x0 < 47u ? x0 + 1u : x0;
        float fy = sy - y0, fx = sx - x0;
        for (uint32_t d = 0; d < 1152u; d++) {
            float a = position[((uint64_t)y0 * 48u + x0) * 1152u + d];
            float b = position[((uint64_t)y0 * 48u + x1) * 1152u + d];
            float c = position[((uint64_t)y1 * 48u + x0) * 1152u + d];
            float z = position[((uint64_t)y1 * 48u + x1) * 1152u + d];
            x[(uint64_t)r * 1152u + d] += patch_bias[d] +
                (a + (b - a) * fx) * (1.0f - fy) + (c + (z - c) * fx) * fy;
        }
    }

    for (uint32_t il = 0; il < 27u; il++) {
        q36_tensor *ln1w = q36_vision_tensorf(m, il, "ln1.weight");
        q36_tensor *ln1b = q36_vision_tensorf(m, il, "ln1.bias");
        q36_tensor *qkvw = q36_vision_tensorf(m, il, "attn_qkv.weight");
        q36_tensor *qkvb = q36_vision_tensorf(m, il, "attn_qkv.bias");
        q36_tensor *outw = q36_vision_tensorf(m, il, "attn_out.weight");
        q36_tensor *outb = q36_vision_tensorf(m, il, "attn_out.bias");
        q36_tensor *ln2w = q36_vision_tensorf(m, il, "ln2.weight");
        q36_tensor *ln2b = q36_vision_tensorf(m, il, "ln2.bias");
        q36_tensor *upw = q36_vision_tensorf(m, il, "ffn_up.weight");
        q36_tensor *upb = q36_vision_tensorf(m, il, "ffn_up.bias");
        q36_tensor *downw = q36_vision_tensorf(m, il, "ffn_down.weight");
        q36_tensor *downb = q36_vision_tensorf(m, il, "ffn_down.bias");
        const float *ln1wp = q36_vision_f32(m, ln1w, 1152u);
        const float *ln1bp = q36_vision_f32(m, ln1b, 1152u);
        const float *qkvbp = q36_vision_f32(m, qkvb, 3456u);
        const float *outbp = q36_vision_f32(m, outb, 1152u);
        const float *ln2wp = q36_vision_f32(m, ln2w, 1152u);
        const float *ln2bp = q36_vision_f32(m, ln2b, 1152u);
        const float *upbp = q36_vision_f32(m, upb, 4304u);
        const float *downbp = q36_vision_f32(m, downb, 1152u);
        if (!ln1wp || !ln1bp || !qkvbp || !outbp || !ln2wp || !ln2bp ||
            !upbp || !downbp) {
            if (err && errlen) snprintf(err, errlen, "invalid vision block %u", il);
            goto done;
        }
        q36_vision_layer_norm(norm, x, ln1wp, ln1bp, rows, 1152u, 1.0e-6f);
        if (!q36_vision_mm(e, qkvw, norm, qkv, rows, 1152u, 3456u, false)) goto bad_mm;
        q36_vision_bias_residual(qkv, qkvbp, NULL, rows, 3456u);
        q36_vision_rope(qkv, rows, patches.grid_width);
        if (!q36_vision_attention(e, qkv, work, rows, 72u)) goto bad_mm;
        if (!q36_vision_mm(e, outw, work, norm, rows, 1152u, 1152u, false)) goto bad_mm;
        q36_vision_bias_residual(norm, outbp, x, rows, 1152u);
        memcpy(x, norm, base_values * sizeof(*x));
        q36_vision_layer_norm(norm, x, ln2wp, ln2bp, rows, 1152u, 1.0e-6f);
        if (!q36_vision_mm(e, upw, norm, wide, rows, 1152u, 4304u, false)) goto bad_mm;
        q36_vision_gelu_bias(wide, upbp, rows, 4304u);
        if (!q36_vision_mm(e, downw, wide, norm, rows, 4304u, 1152u, false)) goto bad_mm;
        q36_vision_bias_residual(norm, downbp, x, rows, 1152u);
        memcpy(x, norm, base_values * sizeof(*x));
        continue;
bad_mm:
        if (err && errlen) snprintf(err, errlen, "invalid vision matmul in block %u", il);
        goto done;
    }

    {
        const float *postw = q36_vision_f32(m, model_find_tensor(m, "v.post_ln.weight"), 1152u);
        const float *postb = q36_vision_f32(m, model_find_tensor(m, "v.post_ln.bias"), 1152u);
        q36_tensor *mm0 = model_find_tensor(m, "mm.0.weight");
        const float *mm0b = q36_vision_f32(m, model_find_tensor(m, "mm.0.bias"), 4608u);
        q36_tensor *mm2 = model_find_tensor(m, "mm.2.weight");
        const float *mm2b = q36_vision_f32(m, model_find_tensor(m, "mm.2.bias"), Q36_N_EMBD);
        float *merged_in = qkv;
        if (!postw || !postb || !mm0b || !mm2b) {
            if (err && errlen) snprintf(err, errlen, "invalid vision merger tensors");
            goto done;
        }
        q36_vision_layer_norm(norm, x, postw, postb, rows, 1152u, 1.0e-6f);
        memcpy(merged_in, norm, base_values * sizeof(*norm));
        if (!q36_vision_mm(e, mm0, merged_in, wide, merged, 4608u, 4608u, false)) goto merger_bad;
        q36_vision_gelu_bias(wide, mm0b, merged, 4608u);
        out->data = malloc((uint64_t)merged * Q36_N_EMBD * sizeof(*out->data));
        if (!out->data) {
            if (err && errlen) snprintf(err, errlen, "unable to allocate vision embedding");
            goto done;
        }
        if (!q36_vision_mm(e, mm2, wide, out->data, merged, 4608u, Q36_N_EMBD, false)) goto merger_bad;
        q36_vision_bias_residual(out->data, mm2b, NULL, merged, Q36_N_EMBD);
        out->token_count = merged;
        out->grid_width = patches.grid_width / 2u;
        out->grid_height = patches.grid_height / 2u;
        out->width = image->width;
        out->height = image->height;
        memcpy(out->fingerprint, image->fingerprint, sizeof(out->fingerprint));
        ok = 1;
        goto done;
merger_bad:
        free(out->data);
        memset(out, 0, sizeof(*out));
        if (err && errlen) snprintf(err, errlen, "invalid vision merger matmul");
    }
done:
    free(x); free(norm); free(qkv); free(work); free(wide);
    q36_image_patches_free(&patches);
    q36_model_drop_pages(m);
    return ok;
}

static void config_expect_u32(const char *name, uint32_t got, uint32_t expected) {
    if (got == expected) return;
    fprintf(stderr, "q36: expected %s=%u, got %u\n", name, expected, got);
    exit(1);
}

static void config_expect_f32(const char *name, float got, float expected) {
    float scale = fabsf(expected) > 1.0f ? fabsf(expected) : 1.0f;
    if (fabsf(got - expected) <= scale * 1.0e-6f) return;
    fprintf(stderr, "q36: expected %s=%.9g, got %.9g\n", name, (double)expected, (double)got);
    exit(1);
}

static void config_expect_string(const char *name, q36_str got, const char *expected) {
    if (q36_streq(got, expected)) return;
    fprintf(stderr, "q36: expected %s=%s\n", name, expected);
    exit(1);
}

static void config_expect_u32_array(const q36_model *m, const char *key, const uint32_t *expected, uint64_t n) {
    q36_array_ref arr;
    q36_cursor c;
    if (!model_get_array(m, key, &arr) || (arr.type != GGUF_VALUE_UINT32 && arr.type != GGUF_VALUE_INT32)) {
        fprintf(stderr, "q36: required metadata array is missing: %s\n", key);
        exit(1);
    }
    if (arr.len != n) {
        fprintf(stderr, "q36: expected %s length=%" PRIu64 ", got %" PRIu64 "\n", key, n, arr.len);
        exit(1);
    }
    c = cursor_at(m, arr.data_pos);
    for (uint64_t i = 0; i < n; i++) {
        uint32_t got = 0;
        if (arr.type == GGUF_VALUE_UINT32) {
            if (!cursor_u32(&c, &got)) q36_die(c.error);
        } else {
            int32_t v = 0;
            if (!cursor_read(&c, &v, sizeof(v))) q36_die(c.error);
            if (v < 0) q36_die("metadata array contains a negative value");
            got = (uint32_t)v;
        }
        if (got != expected[i]) {
            fprintf(stderr, "q36: unexpected %s[%" PRIu64 "]=%u, expected %u\n", key, i, got, expected[i]);
            exit(1);
        }
    }
}

static bool q36_layer_is_full_attention(uint32_t il) {
    return ((il + 1u) % Q36_FULL_ATTENTION_INTERVAL) == 0;
}

static bool tensor_type_is_routed_gate_up(uint32_t type) {
    return type == Q36_TENSOR_Q2_K || type == Q36_TENSOR_Q4_K || type == Q36_TENSOR_IQ2_XXS ||
           type == Q36_TENSOR_IQ2_S || type == Q36_TENSOR_IQ3_S ||
           type == Q36_TENSOR_IQ4_XS || type == Q36_TENSOR_Q8_0;
}

static bool tensor_type_is_routed_down(uint32_t type) {
    return type == Q36_TENSOR_Q2_K || type == Q36_TENSOR_Q4_K ||
           type == Q36_TENSOR_Q5_K || type == Q36_TENSOR_Q6_K ||
           type == Q36_TENSOR_IQ2_S || type == Q36_TENSOR_IQ3_S ||
           type == Q36_TENSOR_Q8_0;
}

static void tensor_expect_layout(const q36_tensor *t, uint32_t type, uint32_t ndim, uint64_t d0, uint64_t d1, uint64_t d2) {
    uint64_t want[3];
    if (!t) q36_die("internal error: missing tensor while validating layout");
    if (t->type != type) {
        fprintf(stderr, "q36: tensor %.*s has type %s, expected %s\n",
                (int)t->name.len, t->name.ptr, tensor_type_name(t->type), tensor_type_name(type));
        exit(1);
    }
    if (t->ndim != ndim) {
        fprintf(stderr, "q36: tensor %.*s has %u dimensions, expected %u\n",
                (int)t->name.len, t->name.ptr, t->ndim, ndim);
        exit(1);
    }
    want[0] = d0;
    want[1] = d1;
    want[2] = d2;
    for (uint32_t i = 0; i < ndim; i++) {
        if (t->dim[i] == want[i]) continue;
        fprintf(stderr, "q36: tensor %.*s has dim[%u]=%" PRIu64 ", expected %" PRIu64 "\n",
                (int)t->name.len, t->name.ptr, i, t->dim[i], want[i]);
        exit(1);
    }
}

static void tensor_expect_plain_layout(const q36_tensor *t, uint32_t ndim, uint64_t d0, uint64_t d1, uint64_t d2) {
    if (!t) q36_die("internal error: missing tensor while validating layout");
    if (t->type != Q36_TENSOR_F32 && t->type != Q36_TENSOR_F16) {
        fprintf(stderr, "q36: tensor %.*s has type %s, expected f32 or f16\n",
                (int)t->name.len, t->name.ptr, tensor_type_name(t->type));
        exit(1);
    }
    tensor_expect_layout(t, t->type, ndim, d0, d1, d2);
}

static void tensor_expect_layout_or_q8_0(const q36_tensor *t, uint32_t type,
                                         uint32_t ndim, uint64_t d0, uint64_t d1, uint64_t d2) {
    if (!t) q36_die("internal error: missing tensor while validating layout");
    if (t->type != type && t->type != Q36_TENSOR_Q8_0) {
        fprintf(stderr, "q36: tensor %.*s has type %s, expected %s or q8_0\n",
                (int)t->name.len, t->name.ptr, tensor_type_name(t->type), tensor_type_name(type));
        exit(1);
    }
    tensor_expect_layout(t, t->type, ndim, d0, d1, d2);
}

static void tensor_expect_layout_or_q6_k_or_q8_0(const q36_tensor *t, uint32_t type,
                                                uint32_t ndim, uint64_t d0, uint64_t d1, uint64_t d2) {
    if (!t) q36_die("internal error: missing tensor while validating layout");
    if (t->type != type && t->type != Q36_TENSOR_Q6_K && t->type != Q36_TENSOR_Q8_0) {
        fprintf(stderr, "q36: tensor %.*s has type %s, expected %s, q6_k, or q8_0\n",
                (int)t->name.len, t->name.ptr, tensor_type_name(t->type), tensor_type_name(type));
        exit(1);
    }
    tensor_expect_layout(t, t->type, ndim, d0, d1, d2);
}

static void tensor_expect_optional_plain(const q36_tensor *t, uint32_t ndim, uint64_t d0, uint64_t d1, uint64_t d2) {
    if (t) tensor_expect_plain_layout(t, ndim, d0, d1, d2);
}

static bool tensor_type_is_cpu_matrix(uint32_t type) {
    switch (type) {
    case Q36_TENSOR_F32:
    case Q36_TENSOR_F16:
    case Q36_TENSOR_BF16:
    case Q36_TENSOR_Q8_0:
    case Q36_TENSOR_Q2_K:
    case Q36_TENSOR_Q3_K:
    case Q36_TENSOR_Q4_K:
    case Q36_TENSOR_Q5_K:
    case Q36_TENSOR_Q6_K:
    case Q36_TENSOR_IQ2_XXS:
    case Q36_TENSOR_IQ2_XS:
    case Q36_TENSOR_IQ3_XXS:
    case Q36_TENSOR_IQ1_S:
    case Q36_TENSOR_IQ4_NL:
    case Q36_TENSOR_IQ2_S:
    case Q36_TENSOR_IQ3_S:
    case Q36_TENSOR_IQ4_XS:
    case Q36_TENSOR_IQ1_M:
        return true;
    default:
        return false;
    }
}

static void tensor_expect_cpu_matrix(const q36_tensor *t,
                                     uint64_t in_dim, uint64_t out_dim) {
    if (!t) q36_die("internal error: missing matrix tensor while validating layout");
    if (!tensor_type_is_cpu_matrix(t->type)) {
        fprintf(stderr, "q36: tensor %.*s has unsupported CPU matrix type %s\n",
                (int)t->name.len, t->name.ptr, tensor_type_name(t->type));
        exit(1);
    }
    tensor_expect_layout(t, t->type, 2, in_dim, out_dim, 0);
}

static void tensor_expect_routed_gate_up(const q36_tensor *t, uint32_t ndim, uint64_t d0, uint64_t d1, uint64_t d2) {
    uint64_t want[3];
    if (!t) q36_die("internal error: missing routed expert tensor while validating layout");
    if (!tensor_type_is_routed_gate_up(t->type)) {
        fprintf(stderr, "q36: tensor %.*s has type %s, expected a routed gate/up expert quant type\n",
                (int)t->name.len, t->name.ptr, tensor_type_name(t->type));
        exit(1);
    }
    if (t->ndim != ndim) {
        fprintf(stderr, "q36: tensor %.*s has %u dimensions, expected %u\n",
                (int)t->name.len, t->name.ptr, t->ndim, ndim);
        exit(1);
    }
    want[0] = d0;
    want[1] = d1;
    want[2] = d2;
    for (uint32_t i = 0; i < ndim; i++) {
        if (t->dim[i] != want[i]) {
            fprintf(stderr, "q36: tensor %.*s has dim[%u]=%" PRIu64 ", expected %" PRIu64 "\n",
                    (int)t->name.len, t->name.ptr, i, t->dim[i], want[i]);
            exit(1);
        }
    }
}

static void tensor_expect_routed_down(const q36_tensor *t, uint32_t ndim, uint64_t d0, uint64_t d1, uint64_t d2) {
    uint64_t want[3];
    if (!t) q36_die("internal error: missing routed expert tensor while validating layout");
    if (!tensor_type_is_routed_down(t->type)) {
        fprintf(stderr, "q36: tensor %.*s has type %s, expected a routed down expert quant type\n",
                (int)t->name.len, t->name.ptr, tensor_type_name(t->type));
        exit(1);
    }
    if (t->ndim != ndim) {
        fprintf(stderr, "q36: tensor %.*s has %u dimensions, expected %u\n",
                (int)t->name.len, t->name.ptr, t->ndim, ndim);
        exit(1);
    }
    want[0] = d0;
    want[1] = d1;
    want[2] = d2;
    for (uint32_t i = 0; i < ndim; i++) {
        if (t->dim[i] != want[i]) {
            fprintf(stderr, "q36: tensor %.*s has dim[%u]=%" PRIu64 ", expected %" PRIu64 "\n",
                    (int)t->name.len, t->name.ptr, i, t->dim[i], want[i]);
            exit(1);
        }
    }
}

static int q36_quant_bits_from_type(uint32_t type) {
    switch (type) {
    case Q36_TENSOR_IQ2_XXS:
    case Q36_TENSOR_IQ2_XS:
    case Q36_TENSOR_IQ2_S:
    case Q36_TENSOR_Q2_K:
        return 2;
    case Q36_TENSOR_IQ3_XXS:
    case Q36_TENSOR_IQ3_S:
    case Q36_TENSOR_Q3_K:
        return 3;
    case Q36_TENSOR_IQ4_XS:
    case Q36_TENSOR_IQ4_NL:
        return 4;
    case Q36_TENSOR_IQ1_S:
    case Q36_TENSOR_IQ1_M:
        return 1;
    case Q36_TENSOR_Q4_K:
        return 4;
    case Q36_TENSOR_Q5_K:
        return 5;
    case Q36_TENSOR_Q6_K:
        return 6;
    case Q36_TENSOR_Q8_0:
        return 8;
    default:
        return 0;
    }
}

static void weights_validate_layout(const q36_weights *w) {
    if (!w) q36_die("internal error: missing weights while validating layout");
    if (Q36_MODEL_DENSE) {
        tensor_expect_cpu_matrix(w->token_embd, Q36_N_EMBD, Q36_N_VOCAB);
        tensor_expect_layout(w->output_norm, Q36_TENSOR_F32, 1, Q36_N_EMBD, 0, 0);
        tensor_expect_cpu_matrix(w->output, Q36_N_EMBD, Q36_N_VOCAB);
        tensor_expect_optional_plain(w->output_scale, 1, 1, 0, 0);
        for (uint32_t il = 0; il < Q36_N_LAYER; il++) {
            const q36_layer_weights *l = &w->layer[il];
            tensor_expect_layout(l->attn_norm, Q36_TENSOR_F32, 1, Q36_N_EMBD, 0, 0);
            tensor_expect_layout(l->post_attention_norm, Q36_TENSOR_F32, 1, Q36_N_EMBD, 0, 0);
            if (l->kind == Q36_LAYER_FULL_ATTN) {
                tensor_expect_cpu_matrix(l->attn_q, Q36_N_EMBD, Q36_N_SSM_INNER * 2u);
                tensor_expect_layout(l->attn_q_norm, Q36_TENSOR_F32, 1, Q36_N_HEAD_DIM, 0, 0);
                tensor_expect_cpu_matrix(l->attn_k, Q36_N_EMBD,
                                         (uint64_t)Q36_N_HEAD_KV * Q36_N_HEAD_DIM);
                tensor_expect_layout(l->attn_k_norm, Q36_TENSOR_F32, 1, Q36_N_HEAD_DIM, 0, 0);
                tensor_expect_cpu_matrix(l->attn_v, Q36_N_EMBD,
                                         (uint64_t)Q36_N_HEAD_KV * Q36_N_VALUE_DIM);
                tensor_expect_cpu_matrix(l->attn_output, Q36_N_SSM_INNER, Q36_N_EMBD);
                tensor_expect_optional_plain(l->attn_sinks, 1, Q36_N_HEAD, 0, 0);
            } else {
                tensor_expect_cpu_matrix(l->attn_gate, Q36_N_EMBD, Q36_N_SSM_INNER);
                tensor_expect_cpu_matrix(l->attn_qkv, Q36_N_EMBD,
                                         Q36_N_SSM_CONV_DIM);
                tensor_expect_layout(l->ssm_a, Q36_TENSOR_F32, 1, Q36_N_SSM_DT_RANK, 0, 0);
                tensor_expect_cpu_matrix(l->ssm_alpha, Q36_N_EMBD, Q36_N_SSM_DT_RANK);
                tensor_expect_cpu_matrix(l->ssm_beta, Q36_N_EMBD, Q36_N_SSM_DT_RANK);
                tensor_expect_layout(l->ssm_conv1d, Q36_TENSOR_F32, 2,
                                     Q36_N_SSM_CONV, Q36_N_SSM_CONV_DIM, 0);
                tensor_expect_layout(l->ssm_dt, Q36_TENSOR_F32, 1, Q36_N_SSM_DT_RANK, 0, 0);
                tensor_expect_layout(l->ssm_norm, Q36_TENSOR_F32, 1, Q36_N_SSM_STATE, 0, 0);
                tensor_expect_cpu_matrix(l->ssm_out, Q36_N_SSM_INNER, Q36_N_EMBD);
            }
            tensor_expect_cpu_matrix(l->ffn_gate_shexp, Q36_N_EMBD, Q36_N_FF_SHARED);
            tensor_expect_cpu_matrix(l->ffn_up_shexp, Q36_N_EMBD, Q36_N_FF_SHARED);
            tensor_expect_cpu_matrix(l->ffn_down_shexp, Q36_N_FF_SHARED, Q36_N_EMBD);
        }
        return;
    }
    tensor_expect_layout_or_q8_0(w->token_embd, Q36_TENSOR_Q4_K, 2, Q36_N_EMBD, Q36_N_VOCAB, 0);
    tensor_expect_layout(w->output_norm, Q36_TENSOR_F32, 1, Q36_N_EMBD, 0, 0);
    tensor_expect_layout_or_q6_k_or_q8_0(w->output, Q36_TENSOR_Q4_K, 2, Q36_N_EMBD, Q36_N_VOCAB, 0);
    tensor_expect_optional_plain(w->output_scale, 1, 1, 0, 0);

    for (uint32_t il = 0; il < Q36_N_LAYER; il++) {
        const q36_layer_weights *l = &w->layer[il];
        tensor_expect_layout(l->attn_norm, Q36_TENSOR_F32, 1, Q36_N_EMBD, 0, 0);
        tensor_expect_layout(l->post_attention_norm, Q36_TENSOR_F32, 1, Q36_N_EMBD, 0, 0);

        if (l->kind == Q36_LAYER_FULL_ATTN) {
            tensor_expect_layout_or_q8_0(l->attn_q, Q36_TENSOR_Q5_K, 2, Q36_N_EMBD, Q36_N_SSM_INNER * 2u, 0);
            tensor_expect_layout(l->attn_q_norm, Q36_TENSOR_F32, 1, Q36_N_HEAD_DIM, 0, 0);
            tensor_expect_layout_or_q8_0(l->attn_k, Q36_TENSOR_Q5_K, 2, Q36_N_EMBD, (uint64_t)Q36_N_HEAD_KV * Q36_N_HEAD_DIM, 0);
            tensor_expect_layout(l->attn_k_norm, Q36_TENSOR_F32, 1, Q36_N_HEAD_DIM, 0, 0);
            tensor_expect_layout_or_q8_0(l->attn_v, Q36_TENSOR_Q5_K, 2, Q36_N_EMBD, (uint64_t)Q36_N_HEAD_KV * Q36_N_VALUE_DIM, 0);
            tensor_expect_layout_or_q8_0(l->attn_output, Q36_TENSOR_Q5_K, 2, Q36_N_SSM_INNER, Q36_N_EMBD, 0);
            tensor_expect_optional_plain(l->attn_sinks, 1, Q36_N_HEAD, 0, 0);
            tensor_expect_optional_plain(l->attn_q_scale, 1, 1, 0, 0);
            tensor_expect_optional_plain(l->attn_k_scale, 1, 1, 0, 0);
            tensor_expect_optional_plain(l->attn_v_scale, 1, 1, 0, 0);
            tensor_expect_optional_plain(l->attn_output_scale, 1, 1, 0, 0);
        } else {
            tensor_expect_layout_or_q8_0(l->attn_gate, Q36_TENSOR_Q5_K, 2, Q36_N_EMBD, Q36_N_SSM_INNER, 0);
            tensor_expect_layout_or_q8_0(l->attn_qkv, Q36_TENSOR_Q5_K, 2, Q36_N_EMBD, Q36_N_SSM_INNER * 2u, 0);
            tensor_expect_layout(l->ssm_a, Q36_TENSOR_F32, 1, Q36_N_SSM_DT_RANK, 0, 0);
            tensor_expect_layout_or_q8_0(l->ssm_alpha, Q36_TENSOR_F32, 2, Q36_N_EMBD, Q36_N_SSM_DT_RANK, 0);
            tensor_expect_layout_or_q8_0(l->ssm_beta, Q36_TENSOR_F32, 2, Q36_N_EMBD, Q36_N_SSM_DT_RANK, 0);
            tensor_expect_layout(l->ssm_conv1d, Q36_TENSOR_F32, 2, Q36_N_SSM_CONV, Q36_N_SSM_INNER * 2u, 0);
            tensor_expect_layout(l->ssm_dt, Q36_TENSOR_F32, 1, Q36_N_SSM_DT_RANK, 0, 0);
            tensor_expect_layout(l->ssm_norm, Q36_TENSOR_F32, 1, Q36_N_SSM_STATE, 0, 0);
            tensor_expect_layout_or_q8_0(l->ssm_out, Q36_TENSOR_Q6_K, 2, Q36_N_SSM_INNER, Q36_N_EMBD, 0);
            tensor_expect_optional_plain(l->attn_gate_scale, 1, 1, 0, 0);
            tensor_expect_optional_plain(l->attn_qkv_scale, 1, 1, 0, 0);
            tensor_expect_optional_plain(l->ssm_alpha_scale, 1, 1, 0, 0);
            tensor_expect_optional_plain(l->ssm_beta_scale, 1, 1, 0, 0);
            tensor_expect_optional_plain(l->ssm_out_scale, 1, 1, 0, 0);
        }

        tensor_expect_layout_or_q8_0(l->ffn_gate_inp, Q36_TENSOR_F32, 2, Q36_N_EMBD, Q36_N_EXPERT, 0);
        tensor_expect_layout(l->ffn_gate_inp_shexp, Q36_TENSOR_F32, 1, Q36_N_EMBD, 0, 0);
        tensor_expect_routed_gate_up(l->ffn_gate_exps, 3, Q36_N_EMBD, Q36_N_FF_EXP, Q36_N_EXPERT);
        tensor_expect_layout_or_q8_0(l->ffn_gate_shexp, Q36_TENSOR_Q5_K, 2, Q36_N_EMBD, Q36_N_FF_SHARED, 0);
        tensor_expect_routed_gate_up(l->ffn_up_exps, 3, Q36_N_EMBD, Q36_N_FF_EXP, Q36_N_EXPERT);
        tensor_expect_layout_or_q8_0(l->ffn_up_shexp, Q36_TENSOR_Q5_K, 2, Q36_N_EMBD, Q36_N_FF_SHARED, 0);
        tensor_expect_routed_down(l->ffn_down_exps, 3, Q36_N_FF_EXP, Q36_N_EMBD, Q36_N_EXPERT);
        tensor_expect_layout_or_q8_0(l->ffn_down_shexp, Q36_TENSOR_Q6_K, 2, Q36_N_FF_SHARED, Q36_N_EMBD, 0);
        tensor_expect_optional_plain(l->ffn_gate_exps_scale, 1, Q36_N_EXPERT, 0, 0);
        tensor_expect_optional_plain(l->ffn_gate_shexp_scale, 1, 1, 0, 0);
        tensor_expect_optional_plain(l->ffn_up_exps_scale, 1, Q36_N_EXPERT, 0, 0);
        tensor_expect_optional_plain(l->ffn_up_shexp_scale, 1, 1, 0, 0);
        tensor_expect_optional_plain(l->ffn_down_exps_scale, 1, Q36_N_EXPERT, 0, 0);
        tensor_expect_optional_plain(l->ffn_down_shexp_scale, 1, 1, 0, 0);
    }
}

static void weights_bind(q36_weights *w, const q36_model *m) {
    memset(w, 0, sizeof(*w));
    w->token_embd = required_tensor(m, "token_embd.weight");
    w->output_norm = required_tensor(m, "output_norm.weight");
    w->output = required_tensor(m, "output.weight");
    w->output_scale = model_find_tensor(m, "output.scale");

    for (uint32_t il = 0; il < Q36_N_LAYER; il++) {
        q36_layer_weights *l = &w->layer[il];
        l->kind = q36_layer_is_full_attention(il) ? Q36_LAYER_FULL_ATTN : Q36_LAYER_RECURRENT;
        l->attn_norm = required_tensorf(m, "blk.%u.attn_norm.weight", il);
        l->post_attention_norm = required_tensorf(m, "blk.%u.post_attention_norm.weight", il);
        if (l->kind == Q36_LAYER_FULL_ATTN) {
            l->attn_q = required_tensorf(m, "blk.%u.attn_q.weight", il);
            l->attn_q_norm = required_tensorf(m, "blk.%u.attn_q_norm.weight", il);
            l->attn_k = required_tensorf(m, "blk.%u.attn_k.weight", il);
            l->attn_k_norm = required_tensorf(m, "blk.%u.attn_k_norm.weight", il);
            l->attn_v = required_tensorf(m, "blk.%u.attn_v.weight", il);
            l->attn_output = required_tensorf(m, "blk.%u.attn_output.weight", il);
            l->attn_sinks = tensor_by_namef(m, "blk.%u.attn_sinks.weight", il);
            l->attn_q_scale = tensor_by_namef(m, "blk.%u.attn_q.scale", il);
            l->attn_k_scale = tensor_by_namef(m, "blk.%u.attn_k.scale", il);
            l->attn_v_scale = tensor_by_namef(m, "blk.%u.attn_v.scale", il);
            l->attn_output_scale = tensor_by_namef(m, "blk.%u.attn_output.scale", il);
        } else {
            l->attn_gate = required_tensorf(m, "blk.%u.attn_gate.weight", il);
            l->attn_qkv = required_tensorf(m, "blk.%u.attn_qkv.weight", il);
            l->ssm_a = required_tensorf(m, "blk.%u.ssm_a", il);
            l->ssm_alpha = required_tensorf(m, "blk.%u.ssm_alpha.weight", il);
            l->ssm_beta = required_tensorf(m, "blk.%u.ssm_beta.weight", il);
            l->ssm_conv1d = required_tensorf(m, "blk.%u.ssm_conv1d.weight", il);
            l->ssm_dt = required_tensorf(m, "blk.%u.ssm_dt.bias", il);
            l->ssm_norm = required_tensorf(m, "blk.%u.ssm_norm.weight", il);
            l->ssm_out = required_tensorf(m, "blk.%u.ssm_out.weight", il);
            l->attn_gate_scale = tensor_by_namef(m, "blk.%u.attn_gate.scale", il);
            l->attn_qkv_scale = tensor_by_namef(m, "blk.%u.attn_qkv.scale", il);
            l->ssm_alpha_scale = tensor_by_namef(m, "blk.%u.ssm_alpha.scale", il);
            l->ssm_beta_scale = tensor_by_namef(m, "blk.%u.ssm_beta.scale", il);
            l->ssm_out_scale = tensor_by_namef(m, "blk.%u.ssm_out.scale", il);
        }
        if (Q36_MODEL_DENSE) {
            l->ffn_gate_shexp = required_tensorf(m, "blk.%u.ffn_gate.weight", il);
            l->ffn_up_shexp = required_tensorf(m, "blk.%u.ffn_up.weight", il);
            l->ffn_down_shexp = required_tensorf(m, "blk.%u.ffn_down.weight", il);
        } else {
            l->ffn_gate_inp = required_tensorf(m, "blk.%u.ffn_gate_inp.weight", il);
            l->ffn_gate_inp_shexp = required_tensorf(m, "blk.%u.ffn_gate_inp_shexp.weight", il);
            l->ffn_gate_exps = required_tensorf(m, "blk.%u.ffn_gate_exps.weight", il);
            l->ffn_gate_shexp = required_tensorf(m, "blk.%u.ffn_gate_shexp.weight", il);
            l->ffn_up_exps = required_tensorf(m, "blk.%u.ffn_up_exps.weight", il);
            l->ffn_up_shexp = required_tensorf(m, "blk.%u.ffn_up_shexp.weight", il);
            l->ffn_down_exps = required_tensorf(m, "blk.%u.ffn_down_exps.weight", il);
            l->ffn_down_shexp = required_tensorf(m, "blk.%u.ffn_down_shexp.weight", il);
            l->ffn_gate_exps_scale = tensor_by_namef(m, "blk.%u.ffn_gate_exps.scale", il);
            l->ffn_gate_shexp_scale = tensor_by_namef(m, "blk.%u.ffn_gate_shexp.scale", il);
            l->ffn_up_exps_scale = tensor_by_namef(m, "blk.%u.ffn_up_exps.scale", il);
            l->ffn_up_shexp_scale = tensor_by_namef(m, "blk.%u.ffn_up_shexp.scale", il);
            l->ffn_down_exps_scale = tensor_by_namef(m, "blk.%u.ffn_down_exps.scale", il);
            l->ffn_down_shexp_scale = tensor_by_namef(m, "blk.%u.ffn_down_shexp.scale", il);
        }
    }
    weights_validate_layout(w);
}

#ifndef Q36_NO_GPU
static void mtp_weights_validate_layout(const q36_mtp_weights *w) {
    const q36_layer_weights *l;
    if (!w) q36_die("internal error: missing MTP weights while validating layout");
    l = &w->block;
    if (Q36_MODEL_DENSE) {
        tensor_expect_cpu_matrix(w->token_embd, Q36_N_EMBD, Q36_N_VOCAB);
        tensor_expect_cpu_matrix(w->output, Q36_N_EMBD, Q36_N_VOCAB);
        tensor_expect_cpu_matrix(w->eh_proj, Q36_N_EMBD * 2u, Q36_N_EMBD);
        tensor_expect_layout(w->enorm, Q36_TENSOR_F32, 1, Q36_N_EMBD, 0, 0);
        tensor_expect_layout(w->hnorm, Q36_TENSOR_F32, 1, Q36_N_EMBD, 0, 0);
        tensor_expect_layout(w->shared_head_norm, Q36_TENSOR_F32, 1, Q36_N_EMBD, 0, 0);
        tensor_expect_layout(l->attn_norm, Q36_TENSOR_F32, 1, Q36_N_EMBD, 0, 0);
        tensor_expect_layout(l->post_attention_norm, Q36_TENSOR_F32, 1, Q36_N_EMBD, 0, 0);
        tensor_expect_cpu_matrix(l->attn_q, Q36_N_EMBD, Q36_N_SSM_INNER * 2u);
        tensor_expect_layout(l->attn_q_norm, Q36_TENSOR_F32, 1, Q36_N_HEAD_DIM, 0, 0);
        tensor_expect_cpu_matrix(l->attn_k, Q36_N_EMBD, Q36_N_HEAD_KV * Q36_N_HEAD_DIM);
        tensor_expect_layout(l->attn_k_norm, Q36_TENSOR_F32, 1, Q36_N_HEAD_DIM, 0, 0);
        tensor_expect_cpu_matrix(l->attn_v, Q36_N_EMBD, Q36_N_HEAD_KV * Q36_N_VALUE_DIM);
        tensor_expect_cpu_matrix(l->attn_output, Q36_N_SSM_INNER, Q36_N_EMBD);
        tensor_expect_cpu_matrix(l->ffn_gate_shexp, Q36_N_EMBD, Q36_N_FF_SHARED);
        tensor_expect_cpu_matrix(l->ffn_up_shexp, Q36_N_EMBD, Q36_N_FF_SHARED);
        tensor_expect_cpu_matrix(l->ffn_down_shexp, Q36_N_FF_SHARED, Q36_N_EMBD);
        return;
    }
    tensor_expect_layout(w->token_embd, Q36_TENSOR_Q8_0, 2, Q36_N_EMBD, Q36_N_VOCAB, 0);
    tensor_expect_layout(w->output_norm, Q36_TENSOR_F32, 1, Q36_N_EMBD, 0, 0);
    tensor_expect_layout(w->output, Q36_TENSOR_Q8_0, 2, Q36_N_EMBD, Q36_N_VOCAB, 0);
    tensor_expect_optional_plain(w->output_scale, 1, 1, 0, 0);
    tensor_expect_layout(w->eh_proj, Q36_TENSOR_Q8_0, 2, Q36_N_EMBD * 2u, Q36_N_EMBD, 0);
    tensor_expect_layout(w->enorm, Q36_TENSOR_F32, 1, Q36_N_EMBD, 0, 0);
    tensor_expect_layout(w->hnorm, Q36_TENSOR_F32, 1, Q36_N_EMBD, 0, 0);
    tensor_expect_layout(w->shared_head_norm, Q36_TENSOR_F32, 1, Q36_N_EMBD, 0, 0);

    tensor_expect_layout(l->attn_norm, Q36_TENSOR_F32, 1, Q36_N_EMBD, 0, 0);
    tensor_expect_layout(l->post_attention_norm, Q36_TENSOR_F32, 1, Q36_N_EMBD, 0, 0);
    tensor_expect_layout(l->attn_q, Q36_TENSOR_Q8_0, 2, Q36_N_EMBD, Q36_N_SSM_INNER * 2u, 0);
    tensor_expect_layout(l->attn_q_norm, Q36_TENSOR_F32, 1, Q36_N_HEAD_DIM, 0, 0);
    tensor_expect_layout(l->attn_k, Q36_TENSOR_Q8_0, 2, Q36_N_EMBD, (uint64_t)Q36_N_HEAD_KV * Q36_N_HEAD_DIM, 0);
    tensor_expect_layout(l->attn_k_norm, Q36_TENSOR_F32, 1, Q36_N_HEAD_DIM, 0, 0);
    tensor_expect_layout(l->attn_v, Q36_TENSOR_Q8_0, 2, Q36_N_EMBD, (uint64_t)Q36_N_HEAD_KV * Q36_N_VALUE_DIM, 0);
    tensor_expect_layout(l->attn_output, Q36_TENSOR_Q8_0, 2, Q36_N_SSM_INNER, Q36_N_EMBD, 0);
    tensor_expect_optional_plain(l->attn_sinks, 1, Q36_N_HEAD, 0, 0);
    tensor_expect_optional_plain(l->attn_q_scale, 1, 1, 0, 0);
    tensor_expect_optional_plain(l->attn_k_scale, 1, 1, 0, 0);
    tensor_expect_optional_plain(l->attn_v_scale, 1, 1, 0, 0);
    tensor_expect_optional_plain(l->attn_output_scale, 1, 1, 0, 0);

    tensor_expect_layout_or_q8_0(l->ffn_gate_inp, Q36_TENSOR_F32, 2, Q36_N_EMBD, Q36_N_EXPERT, 0);
    tensor_expect_layout(l->ffn_gate_inp_shexp, Q36_TENSOR_F32, 1, Q36_N_EMBD, 0, 0);
    tensor_expect_routed_gate_up(l->ffn_gate_exps, 3, Q36_N_EMBD, Q36_N_FF_EXP, Q36_N_EXPERT);
    tensor_expect_layout_or_q8_0(l->ffn_gate_shexp, Q36_TENSOR_Q5_K, 2, Q36_N_EMBD, Q36_N_FF_SHARED, 0);
    tensor_expect_routed_gate_up(l->ffn_up_exps, 3, Q36_N_EMBD, Q36_N_FF_EXP, Q36_N_EXPERT);
    tensor_expect_layout_or_q8_0(l->ffn_up_shexp, Q36_TENSOR_Q5_K, 2, Q36_N_EMBD, Q36_N_FF_SHARED, 0);
    tensor_expect_routed_down(l->ffn_down_exps, 3, Q36_N_FF_EXP, Q36_N_EMBD, Q36_N_EXPERT);
    tensor_expect_layout_or_q8_0(l->ffn_down_shexp, Q36_TENSOR_Q6_K, 2, Q36_N_FF_SHARED, Q36_N_EMBD, 0);
    tensor_expect_optional_plain(l->ffn_gate_exps_scale, 1, Q36_N_EXPERT, 0, 0);
    tensor_expect_optional_plain(l->ffn_gate_shexp_scale, 1, 1, 0, 0);
    tensor_expect_optional_plain(l->ffn_up_exps_scale, 1, Q36_N_EXPERT, 0, 0);
    tensor_expect_optional_plain(l->ffn_up_shexp_scale, 1, 1, 0, 0);
    tensor_expect_optional_plain(l->ffn_down_exps_scale, 1, Q36_N_EXPERT, 0, 0);
    tensor_expect_optional_plain(l->ffn_down_shexp_scale, 1, 1, 0, 0);
}

static void mtp_weights_bind(q36_mtp_weights *w, const q36_model *m) {
    const uint32_t il = Q36_N_LAYER;
    q36_layer_weights *l;
    memset(w, 0, sizeof(*w));
    w->token_embd = required_tensor(m, "token_embd.weight");
    w->output_norm = required_tensor(m, "output_norm.weight");
    w->output = required_tensor(m, "output.weight");
    w->output_scale = model_find_tensor(m, "output.scale");
    w->eh_proj = required_tensorf(m, "blk.%u.nextn.eh_proj.weight", il);
    w->enorm = required_tensorf(m, "blk.%u.nextn.enorm.weight", il);
    w->hnorm = required_tensorf(m, "blk.%u.nextn.hnorm.weight", il);
    w->shared_head_norm = required_tensorf(m, "blk.%u.nextn.shared_head_norm.weight", il);

    l = &w->block;
    l->kind = Q36_LAYER_FULL_ATTN;
    l->attn_norm = required_tensorf(m, "blk.%u.attn_norm.weight", il);
    l->post_attention_norm = required_tensorf(m, "blk.%u.post_attention_norm.weight", il);
    l->attn_q = required_tensorf(m, "blk.%u.attn_q.weight", il);
    l->attn_q_norm = required_tensorf(m, "blk.%u.attn_q_norm.weight", il);
    l->attn_k = required_tensorf(m, "blk.%u.attn_k.weight", il);
    l->attn_k_norm = required_tensorf(m, "blk.%u.attn_k_norm.weight", il);
    l->attn_v = required_tensorf(m, "blk.%u.attn_v.weight", il);
    l->attn_output = required_tensorf(m, "blk.%u.attn_output.weight", il);
    if (Q36_MODEL_DENSE) {
        l->ffn_gate_shexp = required_tensorf(m, "blk.%u.ffn_gate.weight", il);
        l->ffn_up_shexp = required_tensorf(m, "blk.%u.ffn_up.weight", il);
        l->ffn_down_shexp = required_tensorf(m, "blk.%u.ffn_down.weight", il);
        mtp_weights_validate_layout(w);
        return;
    }
    l->attn_sinks = tensor_by_namef(m, "blk.%u.attn_sinks.weight", il);
    l->attn_q_scale = tensor_by_namef(m, "blk.%u.attn_q.scale", il);
    l->attn_k_scale = tensor_by_namef(m, "blk.%u.attn_k.scale", il);
    l->attn_v_scale = tensor_by_namef(m, "blk.%u.attn_v.scale", il);
    l->attn_output_scale = tensor_by_namef(m, "blk.%u.attn_output.scale", il);
    l->ffn_gate_inp = required_tensorf(m, "blk.%u.ffn_gate_inp.weight", il);
    l->ffn_gate_inp_shexp = required_tensorf(m, "blk.%u.ffn_gate_inp_shexp.weight", il);
    l->ffn_gate_exps = required_tensorf(m, "blk.%u.ffn_gate_exps.weight", il);
    l->ffn_gate_shexp = required_tensorf(m, "blk.%u.ffn_gate_shexp.weight", il);
    l->ffn_up_exps = required_tensorf(m, "blk.%u.ffn_up_exps.weight", il);
    l->ffn_up_shexp = required_tensorf(m, "blk.%u.ffn_up_shexp.weight", il);
    l->ffn_down_exps = required_tensorf(m, "blk.%u.ffn_down_exps.weight", il);
    l->ffn_down_shexp = required_tensorf(m, "blk.%u.ffn_down_shexp.weight", il);
    l->ffn_gate_exps_scale = tensor_by_namef(m, "blk.%u.ffn_gate_exps.scale", il);
    l->ffn_gate_shexp_scale = tensor_by_namef(m, "blk.%u.ffn_gate_shexp.scale", il);
    l->ffn_up_exps_scale = tensor_by_namef(m, "blk.%u.ffn_up_exps.scale", il);
    l->ffn_up_shexp_scale = tensor_by_namef(m, "blk.%u.ffn_up_shexp.scale", il);
    l->ffn_down_exps_scale = tensor_by_namef(m, "blk.%u.ffn_down_exps.scale", il);
    l->ffn_down_shexp_scale = tensor_by_namef(m, "blk.%u.ffn_down_shexp.scale", il);
    mtp_weights_validate_layout(w);
}
#endif

#ifndef Q36_NO_GPU
static bool q36_streaming_tensor_expert_bytes(const q36_tensor *t, uint64_t *bytes_out) {
    uint64_t row_bytes = 0;
    uint64_t expert_bytes = 0;
    if (bytes_out) *bytes_out = 0;
    if (!t || !bytes_out || t->ndim < 3 || t->dim[2] == 0) return false;
    if (!tensor_nbytes(t->type, t->dim[0], &row_bytes) || row_bytes == 0) return false;
    if (t->dim[1] > UINT64_MAX / row_bytes) return false;
    expert_bytes = t->dim[1] * row_bytes;
    if (expert_bytes == 0) return false;
    *bytes_out = expert_bytes;
    return true;
}

static bool q36_streaming_layer_routed_expert_bytes(const q36_layer_weights *layer,
                                                    uint64_t *gate_bytes,
                                                    uint64_t *up_bytes,
                                                    uint64_t *down_bytes,
                                                    uint64_t *total_bytes) {
    uint64_t gate = 0, up = 0, down = 0, total = 0;
    if (gate_bytes) *gate_bytes = 0;
    if (up_bytes) *up_bytes = 0;
    if (down_bytes) *down_bytes = 0;
    if (total_bytes) *total_bytes = 0;
    if (!layer ||
        !q36_streaming_tensor_expert_bytes(layer->ffn_gate_exps, &gate) ||
        !q36_streaming_tensor_expert_bytes(layer->ffn_up_exps, &up) ||
        !q36_streaming_tensor_expert_bytes(layer->ffn_down_exps, &down)) {
        return false;
    }
    if (gate > UINT64_MAX - up) return false;
    total = gate + up;
    if (total > UINT64_MAX - down) return false;
    total += down;
    if (gate_bytes) *gate_bytes = gate;
    if (up_bytes) *up_bytes = up;
    if (down_bytes) *down_bytes = down;
    if (total_bytes) *total_bytes = total;
    return total != 0;
}

static bool q36_streaming_routed_expert_layout(
        const q36_weights *weights,
        uint64_t *gate_bytes_out, uint64_t *up_bytes_out,
        uint64_t *down_bytes_out, uint64_t *per_expert_bytes_out) {
    uint64_t max_gate = 0, max_up = 0, max_down = 0, total = 0;
    if (gate_bytes_out) *gate_bytes_out = 0;
    if (up_bytes_out) *up_bytes_out = 0;
    if (down_bytes_out) *down_bytes_out = 0;
    if (per_expert_bytes_out) *per_expert_bytes_out = 0;
    if (!weights || !per_expert_bytes_out) return false;
    for (uint32_t il = 0; il < Q36_N_LAYER; il++) {
        uint64_t gate = 0, up = 0, down = 0;
        if (q36_streaming_layer_routed_expert_bytes(
                &weights->layer[il], &gate, &up, &down, NULL)) {
            if (gate > max_gate) max_gate = gate;
            if (up > max_up) max_up = up;
            if (down > max_down) max_down = down;
#ifndef Q36_METAL
            if (g_q36_shape.variant != Q36_VARIANT_QWEN4_35B) break;
#endif
        }
    }
    if (max_gate > UINT64_MAX - max_up) return false;
    total = max_gate + max_up;
    if (total > UINT64_MAX - max_down) return false;
    total += max_down;
    if (gate_bytes_out) *gate_bytes_out = max_gate;
    if (up_bytes_out) *up_bytes_out = max_up;
    if (down_bytes_out) *down_bytes_out = max_down;
    *per_expert_bytes_out = total;
    return total != 0;
}

static bool q36_streaming_routed_expert_bytes(const q36_weights *weights,
                                              uint64_t *per_expert_bytes_out) {
    return q36_streaming_routed_expert_layout(
        weights, NULL, NULL, NULL, per_expert_bytes_out);
}

static bool q36_weights_streaming_layer_experts_uniform(
        const q36_weights *weights, uint32_t il) {
#ifdef Q36_METAL
    (void)weights;
    (void)il;
    /* Metal uses component-wise padded expert slots, so every routed
     * precision class is cache-compatible. */
    return true;
#else
    if (g_q36_shape.variant == Q36_VARIANT_QWEN4_35B) return true;
    uint64_t base = 0;
    uint64_t bytes = 0;
    if (!weights || il >= Q36_N_LAYER) return true;
    for (uint32_t base_il = 0; base_il < Q36_N_LAYER; base_il++) {
        if (q36_streaming_layer_routed_expert_bytes(
                &weights->layer[base_il], NULL, NULL, NULL, &base))
            break;
    }
    if (base == 0 ||
        !q36_streaming_layer_routed_expert_bytes(
            &weights->layer[il], NULL, NULL, NULL, &bytes))
        return true;
    return bytes == base;
#endif
}

static bool q36_streaming_full_layer_budget(const q36_weights *weights,
                                            uint32_t layers,
                                            uint32_t *slots_out,
                                            uint64_t *bytes_out) {
    uint64_t base = 0, bytes = 0;
    if (slots_out) *slots_out = 0;
    if (bytes_out) *bytes_out = 0;
    if (!weights || !slots_out || !bytes_out || layers > Q36_N_LAYER ||
        !q36_streaming_routed_expert_bytes(weights, &base) || base == 0) {
        return false;
    }
    for (uint32_t il = 0; il < layers; il++) {
        uint64_t per_expert = 0;
        if (!q36_streaming_layer_routed_expert_bytes(&weights->layer[il],
                                                      NULL, NULL, NULL,
                                                      &per_expert) ||
            per_expert > UINT64_MAX / Q36_N_EXPERT) {
            return false;
        }
        uint64_t layer_bytes = per_expert * Q36_N_EXPERT;
        if (bytes > UINT64_MAX - layer_bytes) return false;
        bytes += layer_bytes;
    }
    uint64_t slots = bytes / base + (bytes % base != 0);
    if (slots > UINT32_MAX) return false;
    *slots_out = (uint32_t)slots;
    *bytes_out = bytes;
    return true;
}
#endif


static bool q36_tensor_in_draft_layer(const q36_tensor *t) {
    char prefix[32];
    int n=snprintf(prefix,sizeof(prefix),"blk.%u.",Q36_N_LAYER);
    return n>0 && (uint64_t)n<=t->name.len && !memcmp(t->name.ptr,prefix,(size_t)n);
}

static uint64_t q36_model_fingerprint(const q36_model *m, bool skip_draft) {
    uint64_t hash = hash_bytes(m->map, m->tensor_data_pos);
    /* Sample the weights as well as the metadata without paging in the full model. */
    for (uint64_t i = 0; i < m->n_tensors; i++) {
        const q36_tensor *t = &m->tensors[i];
        if (t->bytes < 32 || (skip_draft && q36_tensor_in_draft_layer(t))) continue;
        hash ^= hash_bytes(m->map + t->abs_offset, 32);
        hash *= UINT64_C(1099511628211);
        hash ^= hash_bytes(m->map + t->abs_offset + t->bytes - 32, 32);
    }
    return hash;
}

static Q36_MAYBE_UNUSED bool q36_engine_owns_tensor(const q36_engine *e, const q36_tensor *t) {
    if (!q36_dist_enabled(&e->distributed)) return true;
    if (t->name.len > 4 && !memcmp(t->name.ptr, "blk.", 4)) {
        uint32_t layer = 0;
        uint64_t i = 4;
        while (i < t->name.len && t->name.ptr[i] >= '0' && t->name.ptr[i] <= '9')
            layer = layer * 10u + (uint32_t)(t->name.ptr[i++] - '0');
        if (i == 4 || i >= t->name.len || t->name.ptr[i] != '.') return false;
        return (layer == Q36_N_LAYER && e->mtp_ready) ||
               (layer >= e->layer_start && layer <= e->layer_end) ||
               (!e->nc && e->layer_end + 1u < Q36_N_LAYER &&
                t == e->weights.layer[e->layer_end + 1u].attn_norm);
    }
    if (t == e->weights.token_embd) return e->layer_start == 0;
    /* Keep the vocabulary projection beside sampling, so the return link
     * carries one hidden row instead of the much larger logits vector. */
    if (t == e->weights.output || t == e->weights.output_scale)
        return e->distributed.role == Q36_DISTRIBUTED_COORDINATOR;
    if (e->q4_mtp && (t == e->weights.output_hc_norm ||
                     t == e->weights.output_hc_down || t == e->weights.output_hc_up))
        return true;
    return e->distributed.layers.has_output;
}

#ifndef Q36_NO_GPU
static int q36_weights_tensor_routed_layer(const q36_weights *w, const q36_tensor *t);

static bool q36_weights_streaming_non_routed_bytes(const q36_engine *e,
                                                   uint64_t *bytes_out) {
    const q36_weights *weights = &e->weights;
    uint64_t bytes = 0;
    if (bytes_out) *bytes_out = 0;
    if (!weights || !bytes_out) return false;
    if (e->variant == Q36_VARIANT_QWEN4_35B) {
        for (uint64_t i=0; i<e->model.n_tensors; i++) {
            const q36_tensor *t=e->model.tensors+i;
            if (q36_engine_owns_tensor(e,t) && !q36_tensor_in_draft_layer(t) &&
                !q36_streq(t->name,"per_layer_token_embd.weight") &&
                q36_weights_tensor_routed_layer(weights,t)<0) bytes+=t->bytes;
        }
        *bytes_out=bytes;
        return true;
    }
    const q36_tensor *skip[Q36_N_LAYER * 3u];
    uint32_t n_skip = 0;
    for (uint32_t il = 0; il < Q36_N_LAYER; il++) {
        const q36_layer_weights *l = &weights->layer[il];
        skip[n_skip++] = l->ffn_gate_exps;
        skip[n_skip++] = l->ffn_up_exps;
        skip[n_skip++] = l->ffn_down_exps;
    }
    const q36_tensor *all[4 + Q36_N_LAYER * 40u];
    uint32_t n = 0;
    all[n++] = weights->token_embd;
    all[n++] = weights->output_norm;
    all[n++] = weights->output;
    all[n++] = weights->output_scale;
    for (uint32_t il = 0; il < Q36_N_LAYER; il++) {
        const q36_layer_weights *l = &weights->layer[il];
        all[n++] = l->attn_norm;
        all[n++] = l->post_attention_norm;
        all[n++] = l->attn_q;
        all[n++] = l->attn_q_norm;
        all[n++] = l->attn_k;
        all[n++] = l->attn_k_norm;
        all[n++] = l->attn_v;
        all[n++] = l->attn_output;
        all[n++] = l->attn_sinks;
        all[n++] = l->attn_q_scale;
        all[n++] = l->attn_k_scale;
        all[n++] = l->attn_v_scale;
        all[n++] = l->attn_output_scale;
        all[n++] = l->attn_gate;
        all[n++] = l->attn_qkv;
        all[n++] = l->ssm_a;
        all[n++] = l->ssm_alpha;
        all[n++] = l->ssm_beta;
        all[n++] = l->ssm_conv1d;
        all[n++] = l->ssm_dt;
        all[n++] = l->ssm_norm;
        all[n++] = l->ssm_out;
        all[n++] = l->attn_gate_scale;
        all[n++] = l->attn_qkv_scale;
        all[n++] = l->ssm_alpha_scale;
        all[n++] = l->ssm_beta_scale;
        all[n++] = l->ssm_out_scale;
        all[n++] = l->ffn_gate_inp;
        all[n++] = l->ffn_gate_inp_shexp;
        all[n++] = l->ffn_gate_shexp;
        all[n++] = l->ffn_up_shexp;
        all[n++] = l->ffn_down_shexp;
        all[n++] = l->ffn_gate_exps_scale;
        all[n++] = l->ffn_gate_shexp_scale;
        all[n++] = l->ffn_up_exps_scale;
        all[n++] = l->ffn_up_shexp_scale;
        all[n++] = l->ffn_down_exps_scale;
        all[n++] = l->ffn_down_shexp_scale;
    }
    for (uint32_t i = 0; i < n; i++) {
        const q36_tensor *t = all[i];
        bool routed = false;
        if (!t || !q36_engine_owns_tensor(e, t)) continue;
        for (uint32_t j = 0; j < n_skip; j++) {
            if (t == skip[j]) {
                routed = true;
                break;
            }
        }
        if (routed) continue;
        if (bytes > UINT64_MAX - t->bytes) return false;
        bytes += t->bytes;
    }
    *bytes_out = bytes;
    return true;
}
#endif

#ifndef Q36_NO_GPU
static q36_gpu_stream_expert_table q36_stream_expert_table_make(const q36_model *model,
                                                                const q36_layer_weights *layer,
                                                                uint32_t il) {
    q36_gpu_stream_expert_table table;
    uint64_t gate = 0, up = 0, down = 0;
    memset(&table, 0, sizeof(table));
    if (!model || !layer ||
        !q36_streaming_layer_routed_expert_bytes(layer, &gate, &up, &down, NULL)) {
        return table;
    }
    table.model_map = model->map;
    table.model_size = model->size;
    table.layer = il;
    table.n_total_expert = Q36_N_EXPERT;
    table.gate_offset = layer->ffn_gate_exps->abs_offset;
    table.up_offset = layer->ffn_up_exps->abs_offset;
    table.down_offset = layer->ffn_down_exps->abs_offset;
    table.gate_scales_offset = layer->ffn_gate_exps_scale ? layer->ffn_gate_exps_scale->abs_offset : 0;
    table.up_scales_offset = layer->ffn_up_exps_scale ? layer->ffn_up_exps_scale->abs_offset : 0;
    table.down_scales_offset = layer->ffn_down_exps_scale ? layer->ffn_down_exps_scale->abs_offset : 0;
    table.gate_expert_bytes = gate;
    table.up_expert_bytes = up;
    table.down_expert_bytes = down;
    table.gate_type = layer->ffn_gate_exps->type;
    table.up_type = layer->ffn_up_exps->type;
    table.down_type = layer->ffn_down_exps->type;
    table.has_gate_scales = layer->ffn_gate_exps_scale != NULL;
    table.has_up_scales = layer->ffn_up_exps_scale != NULL;
    table.has_down_scales = layer->ffn_down_exps_scale != NULL;
    return table;
}
#endif

#ifndef Q36_NO_GPU
static bool q36_autotomy_experts(const q36_engine *e) {
    return e->autotomy && (e->variant==Q36_VARIANT_35B_A3B || e->variant==Q36_VARIANT_QWEN4_35B ||
                         e->variant==Q36_VARIANT_INKLING);
}

enum { Q36_AUTOTOMY_INITIAL = 1024, Q36_AUTOTOMY_STEP = 4096 };

static unsigned q36_autotomy_initial(unsigned ctx) {
    return ctx<Q36_AUTOTOMY_INITIAL ? ctx : Q36_AUTOTOMY_INITIAL;
}

static uint64_t q36_streaming_model_limit(q36_engine *e, uint64_t contexts) {
    uint64_t recommended = q36_gpu_recommended_working_set_size();
    /* Leave room for the OS and driver before reserving context and staging.
     * NemoChonk's bounded host queue fits with 2.38 GiB free on the BC-250. */
    uint64_t budget = recommended / 5 * 4;
    if (e->variant==Q36_VARIANT_NEMOCHONK && recommended>=(14ull<<30))
        budget=recommended/100*84;
    uint64_t reserve = 256ull * 1024 * 1024;
    if (e->mtp_ready) reserve += e->mtp_embedded ? e->mtp_embedded_bytes : e->mtp_model.size;
    if (contexts >= budget || reserve >= budget - contexts) return 0;
    return budget - contexts - reserve;
}

static uint64_t q36_streaming_context_bytes(q36_engine *e, int ctx) {
    uint32_t cap=e->variant==Q36_VARIANT_QWEN4_35B ? 1 : q36_engine_gpu_prefill_cap(e);
    q36_context_memory m = q36_engine_context_memory(e,ctx,cap);
    return m.total_bytes;
}
#endif

#ifndef Q36_NO_GPU
static bool q36_engine_configure_streaming_auto_cache(q36_engine *e) {
    if (!e || !e->ssd_streaming || Q36_MODEL_DENSE) return true;
    uint64_t recommended = q36_gpu_recommended_working_set_size();
    uint64_t fixed = 0, per_expert = 0;
    if (!recommended || !q36_weights_streaming_non_routed_bytes(e, &fixed) ||
        !q36_streaming_routed_expert_bytes(&e->weights, &per_expert)) return false;
    e->context_hint_bytes = q36_streaming_context_bytes(e, e->context_size);
    if (e->context_hint_bytes > UINT64_MAX / e->planned_sessions) return false;
    uint64_t contexts = e->context_hint_bytes * e->planned_sessions;
    e->streaming_model_limit = q36_streaming_model_limit(e, contexts);
    if (fixed >= e->streaming_model_limit ||
        per_expert > (e->streaming_model_limit - fixed) / Q36_N_EXPERT_USED) {
        fprintf(stderr, "q36: SSD streaming context and static weights leave no expert-cache room\n");
        return false;
    }
    uint64_t requested = e->ssd_streaming_cache_bytes ?
        e->ssd_streaming_cache_bytes / per_expert : e->ssd_streaming_cache_experts;
    uint64_t slots=(uint64_t)(e->layer_end-e->layer_start+1u)*Q36_N_EXPERT;
    if (e->variant==Q36_VARIANT_QWEN4_35B && !e->ssd_streaming_cache_bytes && !requested) {
        /* Auto-sized slots fit every layer's largest quant block. Bound their
         * total allocation by the routed weights' actual compressed size. */
        uint64_t banks=0;
        for (uint32_t layer=e->layer_start;layer<=e->layer_end;layer++) {
            const q36_layer_weights *l=e->weights.layer+layer;
            banks+=l->ffn_gate_exps->bytes+l->ffn_up_exps->bytes+l->ffn_down_exps->bytes;
        }
        slots=banks/per_expert;
    }
    q36_ssd_cache_plan plan;
    if (!q36_ssd_auto_cache_plan(recommended,80,e->streaming_model_limit,fixed,per_expert,slots,&plan)) return false;
    uint32_t fitted = plan.cache_experts;
    if (requested && requested < fitted) fitted = (uint32_t)requested;
    if (!fitted || (e->ssd_streaming_cache_bytes && !requested)) {
        fprintf(stderr, "q36: SSD streaming cache target is smaller than one expert\n");
        return false;
    }
    e->ssd_streaming_cache_experts = fitted;
    if (e->ssd_streaming_cache_bytes) e->ssd_streaming_cache_bytes = (uint64_t)fitted * per_expert;
    fprintf(stderr, "q36: SSD streaming budget: working set %.2f GiB, contexts %.2f GiB "
                    "(%u x %d), model limit %.2f GiB, static %.2f GiB, cache %u experts (%.2f GiB)\n",
            recommended / 1073741824.0, contexts / 1073741824.0,
            e->planned_sessions, e->context_size, e->streaming_model_limit / 1073741824.0,
            fixed / 1073741824.0, fitted, fitted * per_expert / 1073741824.0);
    if (requested > fitted)
        fprintf(stderr, "q36: SSD cache target reduced from %" PRIu64 " to %u experts for runtime headroom\n", requested, fitted);
    return true;
}
#endif

#ifndef Q36_NO_GPU
static bool q36_streaming_reserve_session(q36_engine *e, int ctx, uint64_t *bytes_out) {
    *bytes_out = 0;
    if (!e->ssd_streaming || Q36_MODEL_DENSE) return true;
    uint64_t bytes = q36_streaming_context_bytes(e, ctx);
    if (bytes > UINT64_MAX - e->session_bytes) return false;
    uint64_t contexts = e->session_bytes + bytes;
    uint32_t remaining = e->planned_sessions > e->live_sessions + 1 ?
        e->planned_sessions - e->live_sessions - 1 : 0;
    if (remaining && e->context_hint_bytes > (UINT64_MAX - contexts) / remaining) return false;
    contexts += e->context_hint_bytes * remaining;
    uint64_t limit = q36_streaming_model_limit(e, contexts);
    uint64_t fixed = 0, resident = 0, per_expert = 0;
    uint32_t slots = 0;
    if (!q36_weights_streaming_non_routed_bytes(e, &fixed) ||
        !q36_streaming_routed_expert_bytes(&e->weights, &per_expert) ||
        (e->ssd_streaming_full_layers && !q36_streaming_full_layer_budget(
            &e->weights, e->ssd_streaming_full_layers, &slots, &resident))) return false;
    if (fixed >= limit || resident >= limit - fixed) return false;
    uint64_t fit = (limit - fixed - resident) / per_expert;
    if (fit < Q36_N_EXPERT_USED) return false;
    if (fit < e->ssd_streaming_cache_experts) {
        fprintf(stderr, "q36: SSD cache reduced %u -> %" PRIu64 " experts for %u live sessions\n",
                e->ssd_streaming_cache_experts, fit, e->live_sessions + 1);
        e->ssd_streaming_cache_experts = (uint32_t)fit;
        q36_gpu_set_streaming_expert_cache_budget((uint32_t)fit);
    }
    *bytes_out = bytes;
    return true;
}
#endif

#ifndef Q36_NO_GPU
static bool q36_streaming_hotlist_add(uint32_t layer,
                                      uint32_t expert,
                                      uint32_t priority,
                                      int32_t experts[Q36_N_LAYER][Q36_N_EXPERT],
                                      uint32_t priorities[Q36_N_LAYER][Q36_N_EXPERT],
                                      uint32_t counts[Q36_N_LAYER],
                                      bool seen[Q36_N_LAYER][Q36_N_EXPERT],
                                      uint32_t *loaded) {
    if (layer >= Q36_N_LAYER || expert >= Q36_N_EXPERT) return true;
    if (seen[layer][expert]) return true;
    if (counts[layer] >= Q36_N_EXPERT) return false;
    seen[layer][expert] = true;
    experts[layer][counts[layer]] = (int32_t)expert;
    priorities[layer][counts[layer]] = priority ? priority : 1u;
    counts[layer]++;
    (*loaded)++;
    return true;
}

static bool q36_streaming_hotlist_load_file(const char *path,
                                            uint32_t max_entries,
                                            int32_t experts[Q36_N_LAYER][Q36_N_EXPERT],
                                            uint32_t priorities[Q36_N_LAYER][Q36_N_EXPERT],
                                            uint32_t counts[Q36_N_LAYER],
                                            bool seen[Q36_N_LAYER][Q36_N_EXPERT],
                                            uint32_t *loaded_out) {
    FILE *fp;
    char line[256];
    uint64_t lineno = 0;
    uint32_t loaded = 0;
    if (!path || !path[0] || max_entries == 0 || !loaded_out) return false;
    fp = fopen(path, "rb");
    if (!fp) {
        fprintf(stderr, "q36: failed to open streaming expert hotlist %s: %s\n",
                path, strerror(errno));
        return false;
    }
    while (loaded < max_entries && fgets(line, sizeof(line), fp)) {
        char *p = line;
        char *end;
        unsigned long layer, expert;
        unsigned long long hits;
        lineno++;
        while (*p && isspace((unsigned char)*p)) p++;
        if (*p == '\0' || *p == '#') continue;

        errno = 0;
        layer = strtoul(p, &end, 10);
        if (end == p || errno != 0) goto bad;
        p = end;
        while (*p && isspace((unsigned char)*p)) p++;

        errno = 0;
        expert = strtoul(p, &end, 10);
        if (end == p || errno != 0) goto bad;
        p = end;
        while (*p && isspace((unsigned char)*p)) p++;

        errno = 0;
        hits = strtoull(p, &end, 10);
        if (end == p || errno != 0) goto bad;
        if (hits == 0) continue;
        if (!q36_streaming_hotlist_add((uint32_t)layer,
                                       (uint32_t)expert,
                                       hits > UINT32_MAX ? UINT32_MAX : (uint32_t)hits,
                                       experts,
                                       priorities,
                                       counts,
                                       seen,
                                       &loaded)) {
            goto bad;
        }
    }
    if (ferror(fp)) {
        fprintf(stderr, "q36: failed to read streaming expert hotlist %s: %s\n",
                path, strerror(errno));
        fclose(fp);
        return false;
    }
    fclose(fp);
    *loaded_out = loaded;
    return true;

bad:
    fprintf(stderr, "q36: invalid streaming expert hotlist line %" PRIu64 " in %s\n",
            lineno, path);
    fclose(fp);
    return false;
}

static bool q36_streaming_hotlist_load_default(uint32_t max_entries,
                                               int32_t experts[Q36_N_LAYER][Q36_N_EXPERT],
                                               uint32_t priorities[Q36_N_LAYER][Q36_N_EXPERT],
                                               uint32_t counts[Q36_N_LAYER],
                                               bool seen[Q36_N_LAYER][Q36_N_EXPERT],
                                               uint32_t *loaded_out) {
    uint32_t loaded = 0;
    if (max_entries == 0 || !loaded_out) return false;
    for (uint32_t i = 0; i < q36_default_streaming_hotlist_count && loaded < max_entries; i++) {
        uint32_t priority = q36_default_streaming_hotlist[i][2];
#ifndef Q36_METAL
        /* A profile is an initial preference, not recent decode traffic. */
        if (!getenv("Q36_VK_STREAM_HOTLIST_RAW"))
            priority = 1u + (uint32_t)(31ull * priority /
                                      q36_default_streaming_hotlist[0][2]);
#endif
        if (!q36_streaming_hotlist_add(q36_default_streaming_hotlist[i][0],
                                       q36_default_streaming_hotlist[i][1],
                                       priority,
                                       experts,
                                       priorities,
                                       counts,
                                       seen,
                                       &loaded)) {
            return false;
        }
    }
    *loaded_out = loaded;
    return true;
}

static bool q36_engine_seed_streaming_expert_cache_blind(q36_engine *e,
                                                         uint32_t preload,
                                                         uint32_t *seeded_out) {
    uint32_t remaining = preload;
    uint32_t seeded = 0;
    for (uint32_t il = 0; il < Q36_N_LAYER && remaining != 0; il++) {
        const q36_layer_weights *layer = &e->weights.layer[il];
        if (il < e->layer_start || il > e->layer_end) continue;
        if (!q36_weights_streaming_layer_experts_uniform(&e->weights, il)) continue;
        q36_gpu_stream_expert_table table = q36_stream_expert_table_make(&e->model, layer, il);
        if (!table.model_map) continue;
        uint32_t n = remaining > Q36_N_EXPERT ? Q36_N_EXPERT : remaining;
        int32_t ids[Q36_N_EXPERT];
        uint32_t prio[Q36_N_EXPERT];
        for (uint32_t i = 0; i < n; i++) {
            ids[i] = (int32_t)i;
            prio[i] = n - i;
        }
        if (!q36_gpu_stream_expert_cache_seed_experts(&table, ids, prio, n)) {
            fprintf(stderr, "q36: SSD streaming failed to preload experts for layer %u\n", il);
            return false;
        }
        seeded += n;
        remaining -= n;
    }
    *seeded_out = seeded;
    return true;
}
#endif

#ifndef Q36_NO_GPU
static bool q36_engine_seed_streaming_expert_cache(q36_engine *e) {
    if (!e || (!e->ssd_streaming && !q36_autotomy_experts(e))) return true;
    if (e->autotomy && !e->ssd_streaming_preload_experts) return true;
    uint32_t budget = q36_gpu_stream_expert_cache_configured_count();
    uint32_t preload = e->ssd_streaming_preload_experts;
    const bool automatic = preload == 0;
    const bool bias_only = automatic || e->ssd_streaming_cold;
    uint32_t seeded = 0;
    uint32_t biased = 0;
    uint32_t loaded = 0;
    int32_t experts[Q36_N_LAYER][Q36_N_EXPERT];
    uint32_t priorities[Q36_N_LAYER][Q36_N_EXPERT];
    uint32_t counts[Q36_N_LAYER];
    bool seen[Q36_N_LAYER][Q36_N_EXPERT];
    const char *path = getenv("Q36_VK_STREAMING_EXPERT_HOTLIST");
    const bool disable_default = e->variant == Q36_VARIANT_QWEN4_35B ||
                                 getenv("Q36_VK_DISABLE_STREAMING_EXPERT_HOTLIST") != NULL;
    double t0 = q36_now_sec();

    if (automatic && (!path || !path[0]) &&
        (disable_default || q36_default_streaming_hotlist_count == 0)) {
        return true;
    }
    if (automatic) preload = budget < 4096u ? budget : 4096u;
    if (preload == 0) return true;
    if (budget != 0 && preload > budget) preload = budget;

    memset(experts, 0, sizeof(experts));
    memset(priorities, 0, sizeof(priorities));
    memset(counts, 0, sizeof(counts));
    memset(seen, 0, sizeof(seen));

    if (path && path[0]) {
        if (!q36_streaming_hotlist_load_file(path, preload, experts, priorities, counts, seen, &loaded)) {
            return false;
        }
    } else if (!disable_default) {
        if (!q36_streaming_hotlist_load_default(preload, experts, priorities, counts, seen, &loaded)) {
            return false;
        }
    }

    if (loaded == 0) {
        if (automatic || e->ssd_streaming_cold) return true;
        if (!q36_engine_seed_streaming_expert_cache_blind(e, preload, &seeded)) return false;
    } else {
        if (bias_only) {
            for (uint32_t il = 0; il < Q36_N_LAYER; il++) {
                const q36_layer_weights *layer = &e->weights.layer[il];
                if (il < e->layer_start || il > e->layer_end) continue;
                if (!layer->ffn_gate_exps || !layer->ffn_up_exps ||
                    !layer->ffn_down_exps) continue;
                if (!q36_weights_streaming_layer_experts_uniform(
                        &e->weights, il)) {
                    fprintf(stderr,
                            "q36: SSD streaming hotlist bias disabled for mixed expert sizes\n");
                    return true;
                }
            }
        }
        for (uint32_t il = 0; il < Q36_N_LAYER; il++) {
            uint32_t n = counts[il];
            if (n == 0) continue;
            const q36_layer_weights *layer = &e->weights.layer[il];
            if (il < e->layer_start || il > e->layer_end) continue;
            if (!q36_weights_streaming_layer_experts_uniform(&e->weights, il)) continue;
            q36_gpu_stream_expert_table table = q36_stream_expert_table_make(&e->model, layer, il);
            if (!table.model_map) continue;
            int ok = bias_only ?
                q36_gpu_stream_expert_cache_bias_experts(
                    &table, experts[il], priorities[il], n) :
                q36_gpu_stream_expert_cache_seed_experts(
                    &table, experts[il], priorities[il], n);
            if (!ok) {
                fprintf(stderr, "q36: SSD streaming failed to apply hotlist experts for layer %u\n", il);
                return false;
            }
            if (bias_only) biased += n;
            else seeded += n;
        }
    }
    if (biased != 0) {
        fprintf(stderr,
                "q36: SSD streaming biased eviction with %u hotlist experts without preload\n",
                biased);
    }
    if (seeded != 0) {
        fprintf(stderr,
                "q36: SSD streaming preloaded %u expert slots%s in %.2fs\n",
                seeded,
                loaded ? " from hotlist" : "",
                q36_now_sec() - t0);
    }
    return true;
}
#endif

#ifndef Q36_NO_GPU
static bool q36_vulkan_prewarm_enabled(void) {
    const char *env = getenv("Q36_VK_PREWARM");
    return !env || !env[0] || env[0] != '0';
}

#ifndef Q36_METAL
static bool q36_q4_resident(const q36_engine *e) {
    return e->backend == Q36_BACKEND_VULKAN && (e->variant == Q36_VARIANT_QWEN4_35B ||
           (!e->ssd_streaming && q36_dist_enabled(&e->distributed)));
}
#endif

static int q36_weights_tensor_routed_layer(const q36_weights *w, const q36_tensor *t) {
    if (!w || !t) return -1;
    for (uint32_t il = 0; il < Q36_N_LAYER; il++) {
        const q36_layer_weights *l = &w->layer[il];
        if (t == l->ffn_gate_exps || t == l->ffn_up_exps || t == l->ffn_down_exps)
            return (int)il;
    }
    return -1;
}

static bool q36_tensor_is_disabled_embedded_mtp(const q36_engine *e,
                                                const q36_tensor *t) {
    if (!e || e->mtp_embedded || !t) return false;
    if (!Q36_MODEL_DENSE && e->variant != Q36_VARIANT_QWEN4_35B &&
        e->model.n_tensors != Q36_TENSOR_COUNT + Q36_MOE_MTP_TENSORS) return false;
    return q36_tensor_in_draft_layer(t);
}

#ifdef Q36_METAL
static bool q36_metal_q5_output_cache_candidate(const q36_engine *e,
                                                const q36_tensor *t) {
    const char *enabled = getenv("Q36_METAL_Q5_OUTPUT_CACHE");
    return e && !e->ssd_streaming &&
           (!enabled || enabled[0] != '0') &&
           Q36_MODEL_DENSE && t && t == e->weights.output &&
           t->type == Q36_TENSOR_Q5_K;
}

#endif

static bool q36_vulkan_prewarm_skip_tensor(const q36_engine *e, const q36_tensor *t) {
    bool host_embed=t==e->weights.token_embd && (e->variant!=Q36_VARIANT_QWEN4_35B ||
        (e->backend==Q36_BACKEND_VULKAN && e->routed_quant_bits==2 &&
         (e->model.ngram.type==Q36_TENSOR_Q8_0 || e->model.ngram.type==Q36_TENSOR_IQ4_NL) &&
         !q36_dist_enabled(&e->distributed)));
    if (t==e->weights.token_embd && t->type==Q36_TENSOR_Q5_K &&
        e->variant==Q36_VARIANT_QWEN4_35B && e->backend==Q36_BACKEND_VULKAN &&
        e->routed_quant_bits==4 && q36_dist_enabled(&e->distributed))
        host_embed=true;
    /* An unused MTP block must not consume the resident model arena. */
    if (!q36_engine_owns_tensor(e, t) || host_embed ||
        (q36_variant_is_qwen4(e->variant) && q36_streq(t->name,"per_layer_token_embd.weight")) || t->bytes == 0 ||
        q36_tensor_is_disabled_embedded_mtp(e, t)) return true;
#ifdef Q36_METAL
    if (q36_metal_q5_output_cache_candidate(e, t)) return true;
#endif
    int il = q36_weights_tensor_routed_layer(&e->weights, t);
    return (e->ssd_streaming || q36_autotomy_experts(e)) && il >= 0 && (uint32_t)il >= e->ssd_streaming_full_layers;
}

#ifdef Q36_METAL
static void q36_streaming_lock_static_weights(q36_engine *e) {
    if (!e->ssd_streaming || getenv("Q36_METAL_DISABLE_STREAMING_STATIC_LOCK")) return;
    uint64_t fixed = 0, per_expert = 0, resident = 0;
    uint32_t slots = 0;
    if (!q36_weights_streaming_non_routed_bytes(e, &fixed) ||
        !q36_streaming_routed_expert_bytes(&e->weights, &per_expert) ||
        (e->ssd_streaming_full_layers && !q36_streaming_full_layer_budget(
            &e->weights, e->ssd_streaming_full_layers, &slots, &resident))) return;
    uint64_t budget = e->streaming_model_limit;
    uint64_t experts = (uint64_t)e->ssd_streaming_cache_experts * per_expert;
    if (fixed > budget || resident > budget - fixed || experts > budget - fixed - resident) return;
    uint64_t pin_budget = budget - resident - experts;
    uint64_t locked = 0;
    size_t page = (size_t)getpagesize();
    bool can_lock = true;
    for (uint64_t i = 0; i < e->model.n_tensors; i++) {
        const q36_tensor *t = &e->model.tensors[i];
        if (!t->bytes || q36_tensor_is_disabled_embedded_mtp(e, t) ||
            q36_weights_tensor_routed_layer(&e->weights, t) >= 0) continue;
        uint64_t off = t->abs_offset / page * page, end = t->abs_offset + t->bytes;
        if (end > e->model.size) continue;
        while (can_lock && off < end) {
            size_t len = end - off > 256ull * 1024 * 1024 ? 256u * 1024 * 1024 : (size_t)(end - off);
            uint64_t charged = ((uint64_t)len + page - 1) / page * page;
            if (charged > pin_budget - locked) break;
            if (mlock(e->model.map + off, len)) can_lock = false;
            else locked += charged;
            off += len;
        }
    }
    fprintf(stderr, "q36: Metal SSD static weights locked %.2f GiB within runtime budget\n", locked / 1073741824.0);
}
#endif

#ifndef Q36_METAL
static bool ink_vk_pack_weight(const q36_engine *e, const q36_tensor *t);

static bool q36_vulkan_pack_weight(const q36_engine *e, const q36_tensor *t) {
    if (e->variant==Q36_VARIANT_NEMOCHONK)
        return t->ndim==2 && t->dim[1]%8==0 && q36_gpu_nc_packed() &&
               (t->type==Q36_TENSOR_Q8_0 || (t->type>=Q36_TENSOR_Q4_K && t->type<=Q36_TENSOR_Q6_K));
    bool pipeline_q4=e->variant==Q36_VARIANT_QWEN4_35B && e->routed_quant_bits==4 &&
        !e->ssd_streaming && q36_dist_enabled(&e->distributed) && q36_gpu_qwen4_native();
    if (e->variant==Q36_VARIANT_QWEN4_35B && !e->ssd_streaming && t->ndim==2 &&
        t->type==Q36_TENSOR_Q8_0 && q36_gpu_qwen4_native() && !q36_tensor_in_draft_layer(t) &&
        q36_gpu_qwen4_q8_pack_supported(t->dim[0])) {
        if (t->dim[0]==512 && t->dim[1]==2048 && q36_str_contains(t->name,".ffn_down_shexp.weight"))
            return true;
        /* The two-pass HC kernel for the FP16 pipeline reads GGUF blocks directly. */
        if ((!pipeline_q4 || e->cache_type_k!=Q36_KV_CACHE_F16 || e->cache_type_v!=Q36_KV_CACHE_F16) &&
            t->dim[0]==256 && t->dim[1]==8192 && q36_str_contains(t->name,".hc_"))
            return true;
    }
    if (pipeline_q4 && !q36_tensor_in_draft_layer(t)) {
        if (t->ndim==2 && t->type==Q36_TENSOR_Q8_0 &&
            (t->dim[0]==2048 || t->dim[0]==4096) && t->dim[1]>=512 && t->dim[1]%8==0 &&
            q36_gpu_qwen4_q8_pack_supported(t->dim[0]) &&
            (q36_str_contains(t->name,".attn_qkv_gate.weight") || q36_str_contains(t->name,".ssm_out.weight") ||
             q36_str_contains(t->name,".attn_output.weight") || q36_str_contains(t->name,".attn_q.weight") ||
             q36_str_contains(t->name,".attn_k.weight") || q36_str_contains(t->name,".attn_v.weight")))
            return true;
        if (t->ndim==3 && t->type>=Q36_TENSOR_Q4_K && t->type<=Q36_TENSOR_Q6_K) {
            const char *enabled=getenv("Q36_VK_FLASH_EXPERTS");
            int il=q36_weights_tensor_routed_layer(&e->weights,t);
            if (il>=0 && (!enabled || strcmp(enabled,"0"))) {
                const q36_layer_weights *l=&e->weights.layer[il];
                return q36_gpu_qwen4_experts_supported(l->ffn_gate_exps->type,
                    l->ffn_up_exps->type,l->ffn_down_exps->type,Q36_N_EMBD);
            }
        }
    }
    if (e->variant==Q36_VARIANT_QWEN4_35B && !q36_dist_enabled(&e->distributed) && q36_gpu_qwen4_native()) {
        if (t->type==Q36_TENSOR_F32 && t->ndim==2 && t->dim[0]==2048 && t->dim[1]==256) return true;
        if (t->type==Q36_TENSOR_BF16 && t->ndim==2 && t->dim[0]==2048 &&
            (t->dim[1]==128 || t->dim[1]==512) && q36_gpu_inkling_tiled(0)) return true;
        if (!e->ssd_streaming && t->ndim==2 && t->dim[1]%8==0 && q36_gpu_qwen4_k_shape(t->type,t->dim[0])>=0)
            return true;
        if (!e->ssd_streaming && t->ndim==3 && (t->type==16 || t->type==17 || t->type==18 || t->type==21 || t->type==22))
            return q36_gpu_inkling_tiled(0);
    }
    return ink_vk_pack_weight(e,t);
}
#endif

static bool q36_vulkan_set_model_spans(const q36_engine *e) {
    uint64_t *offsets = malloc(e->model.n_tensors * sizeof(*offsets));
    uint64_t *sizes = malloc(e->model.n_tensors * sizeof(*sizes));
    uint64_t max_bytes = 0;
    uint32_t count = 0;
    bool ok;

    if (!offsets || !sizes) {
        free(sizes);
        free(offsets);
        return false;
    }
    for (uint64_t i = 0; i < e->model.n_tensors; i++) {
        const q36_tensor *t = &e->model.tensors[i];
        if (q36_vulkan_prewarm_skip_tensor(e, t)) continue;
#ifndef Q36_METAL
        if (e->autotomy && e->mtp_embedded && q36_tensor_in_draft_layer(t)) {
            if (!q36_gpu_draft_range(e->model.map+t->abs_offset,t->bytes)) {
                free(sizes);
                free(offsets);
                return false;
            }
            continue;
        }
#endif
        offsets[count] = t->abs_offset;
        sizes[count] = t->bytes;
#ifndef Q36_METAL
        if (t->type == Q36_TENSOR_F32 && q36_vulkan_pack_weight(e,t))
            sizes[count] = q36_gpu_inkling_f32_weight_bytes(e->model.map + t->abs_offset, t->bytes);
#endif
        if (sizes[count] > max_bytes) max_bytes = sizes[count];
        count++;
    }
    ok = q36_gpu_set_model_map_spans(e->model.map, e->model.size,
                                      offsets, sizes, count, max_bytes) != 0;
    free(sizes);
    free(offsets);
    return ok;
}

/* Prewarm reader: fills the page cache with pread() a bounded distance ahead
 * of the staging memcpy, so SSD reads overlap the copy into GPU memory.  The
 * bound keeps read-ahead pages from being evicted again before staging on
 * unified-memory boxes where the GPU heap and the page cache share RAM. */
typedef struct {
    const q36_engine *e;
    uint64_t staged;            /* written by the stager, read by the reader */
} q36_prewarm_reader;

static void *q36_prewarm_reader_main(void *arg) {
    q36_prewarm_reader *r = arg;
    const q36_engine *e = r->e;
    /* The resident 35B trunk already occupies most of the BC-250's RAM. */
    const uint64_t window = (e->backend == Q36_BACKEND_VULKAN &&
        (e->nc || e->variant == Q36_VARIANT_QWEN4_35B || e->variant == Q36_VARIANT_MUSE) ? 64ull : 512ull) * 1024 * 1024;
    const size_t chunk = 4u * 1024 * 1024;
    char *buf = malloc(chunk);
    uint64_t read_bytes = 0;
    if (!buf) return NULL;
    for (uint64_t i = 0; i < e->model.n_tensors; i++) {
        const q36_tensor *t = &e->model.tensors[i];
        if (q36_vulkan_prewarm_skip_tensor(e, t)) continue;
        for (uint64_t off = 0; off < t->bytes; off += chunk) {
            uint64_t staged;
            while ((staged = __atomic_load_n(&r->staged, __ATOMIC_RELAXED)) < read_bytes &&
                   read_bytes - staged > window) {
                usleep(2000);
            }
            if (staged==UINT64_MAX) {
                free(buf);
                return NULL;
            }
            size_t n = t->bytes - off < chunk ? (size_t)(t->bytes - off) : chunk;
            if (pread(e->model.fd, buf, n, (off_t)(t->abs_offset + off)) < 0) break;
            read_bytes += n;
        }
    }
    free(buf);
    return NULL;
}

#ifndef Q36_METAL
static void q36_autotomy_release_mtp(q36_engine *e);

/* A valid draft can exceed the remaining heap during upload. A broken
 * or incompatible model must still fail to open. */
static bool q36_autotomy_draft_fallback(q36_engine *e) {
    if (!e->autotomy || !q36_gpu_draft_failed()) return false;
    q36_gpu_finish_model_cache();
    q36_autotomy_release_mtp(e);
    return true;
}
#endif

static bool q36_vulkan_prewarm_weights(q36_engine *e) {
    if (!e || !q36_vulkan_prewarm_enabled()) return false;
    bool complete = true;
    uint64_t resident_bytes = 0;
    uint32_t resident_tensors = 0;
    double started = q36_now_sec();
    q36_prewarm_reader reader = { .e = e, .staged = 0 };
    pthread_t reader_thread;
    int input_fd = -1;
#ifndef Q36_METAL
    if (e->distributed.role == Q36_DISTRIBUTED_WORKER && getenv("Q36_RESIDENT_WEIGHT_FD"))
        input_fd = atoi(getenv("Q36_RESIDENT_WEIGHT_FD"));
#endif
    bool threaded = input_fd < 0 && e->model.fd >= 0 &&
                    pthread_create(&reader_thread, NULL, q36_prewarm_reader_main, &reader) == 0;
    for (uint64_t i = 0; i < e->model.n_tensors; i++) {
        const q36_tensor *t = &e->model.tensors[i];
        if (q36_vulkan_prewarm_skip_tensor(e, t)) continue;
        bool cached;
        uint64_t staged_bytes=t->bytes;
#ifndef Q36_METAL
        if (input_fd >= 0) cached = q36_gpu_cache_model_range_from_fd(
            e->model.map,e->model.size,t->abs_offset,t->bytes,input_fd) != 0;
        else if (q36_vulkan_pack_weight(e,t)) {
            cached=q36_gpu_inkling_cache(e->model.map,e->model.size,t->abs_offset,t->bytes,t->type,t->dim[0]);
            if (cached) staged_bytes=q36_gpu_tensor_bytes(q36_gpu_cached_tensor(e->model.map,e->model.size,t->abs_offset,t->bytes));
        } else
#endif
        cached = q36_gpu_cache_model_range(e->model.map,e->model.size,t->abs_offset,t->bytes,NULL) != 0;
        if (cached) {
#ifdef MADV_DONTNEED
            /* Release complete source pages after staging the weights on UMA. */
            if ((e->autotomy || e->nc || e->ink || e->variant == Q36_VARIANT_MUSE || e->variant == Q36_VARIANT_QWEN4_35B) && t->bytes >= (1u<<20)) {
                size_t page = (size_t)getpagesize();
                uint64_t begin = ((t->abs_offset+page-1)/page)*page;
                uint64_t end = (t->abs_offset+t->bytes)/page*page;
                if (end > begin) {
                    madvise((void *)(e->model.map+begin),end-begin,MADV_DONTNEED);
#ifdef POSIX_FADV_DONTNEED
                    posix_fadvise(e->model.fd,begin,end-begin,POSIX_FADV_DONTNEED);
#endif
                }
            }
#endif
            resident_bytes += staged_bytes;
            resident_tensors++;
        } else {
#ifndef Q36_METAL
            if (!e->autotomy || !q36_gpu_draft_failed() || !q36_tensor_in_draft_layer(t))
#endif
                complete = false;
            if (input_fd >= 0 || e->nc) break;
        }
        __atomic_add_fetch(&reader.staged, t->bytes, __ATOMIC_RELAXED);
    }
    if (threaded) {
        __atomic_store_n(&reader.staged, UINT64_MAX, __ATOMIC_RELAXED);
        pthread_join(reader_thread, NULL);
    }
    /* A trailing prefetch can repopulate source pages after their upload. */
    if (complete && e->variant == Q36_VARIANT_QWEN4_35B)
        q36_model_drop_pages(&e->model);
#ifdef Q36_METAL
    if (q36_metal_q5_output_cache_candidate(e, e->weights.output) &&
        !q36_gpu_prepare_q5_k_output_cache(
            e->model.map, e->model.size, e->weights.output->abs_offset,
            Q36_N_EMBD, Q36_N_VOCAB)) {
        fprintf(stderr,
                "q36: Metal Q5_K output cache unavailable; using GGUF weights\n");
    }
#endif
    /* The MTP support model is fetched through the same whole-tensor cache
     * keys at draft time; without a prewarm the first drafts pay its whole
     * upload (~1.2s spread over the first replies). */
    if (e->mtp_ready && !e->mtp_embedded) {
#ifndef Q36_METAL
        if (e->autotomy && !q36_gpu_draft_range(e->mtp_model.map,e->mtp_model.size)) return false;
#endif
        for (uint64_t i = 0; i < e->mtp_model.n_tensors; i++) {
            const q36_tensor *t = &e->mtp_model.tensors[i];
            if (t == e->mtp_weights.token_embd || t->bytes == 0) continue;
            (void)q36_gpu_cache_model_range(e->mtp_model.map, e->mtp_model.size, t->abs_offset, t->bytes, NULL);
        }
    }
#ifndef Q36_METAL
    if (e->mtp_ready) q36_autotomy_draft_fallback(e);
#endif
    if ((q36_dist_enabled(&e->distributed) || e->variant == Q36_VARIANT_QWEN4_35B) && !e->ssd_streaming) {
        fprintf(stderr, "q36: resident %sweights: %.3f GiB, %u tensors, %.2f s, %s\n",
                q36_dist_enabled(&e->distributed) ? "pipeline " : "", resident_bytes / 1073741824.0, resident_tensors,
                q36_now_sec() - started, complete ? "ready" : "incomplete");
    }
    return complete;
}
#endif

#include "q36_qwen4_model.inc"
#include "q36_inkling_model.inc"
#include "q36_muse_model.inc"
#include "q36_nemochonk_model.inc"

static void config_validate_model(const q36_model *m) {
    char key[128];
    const char *prefix;
    uint64_t ctx_train = 0;
    uint32_t block_count;
    uint32_t nextn_layers = 0;
    q36_str arch = required_string(m, "general.architecture");
    q36_str tok_model = required_string(m, "tokenizer.ggml.model");
    q36_str tok_pre = required_string(m, "tokenizer.ggml.pre");
    if (q36_streq(arch,"nemochonk")) {
        nc_config(m);
        return;
    }
    if (q36_streq(arch, "muse-glimmer")) {
        muse_config(m);
        return;
    }
    if (q36_streq(arch, "inkling2_loop")) {
        ink_config(m);
        return;
    }
    if (q36_streq(arch, "qwen4exp")) {
        q36_q4_config(m);
        return;
    }
    if (q36_streq(arch, Q36_SHAPE_35B_A3B.arch)) {
        g_q36_shape = Q36_SHAPE_35B_A3B;
    } else if (q36_streq(arch, Q36_SHAPE_27B.arch)) {
        g_q36_shape = Q36_SHAPE_27B;
    } else {
        fprintf(stderr, "q36: unsupported architecture: %.*s\n",
                (int)arch.len, arch.ptr);
        exit(1);
    }
    prefix = g_q36_shape.arch;
    config_expect_string("general.architecture", arch, prefix);
    config_expect_string("tokenizer.ggml.model", tok_model, "gpt2");
    config_expect_string("tokenizer.ggml.pre", tok_pre, "qwen35");
#define Q36_META_KEY(suffix) snprintf(key, sizeof(key), "%s.%s", prefix, suffix)
#define Q36_EXPECT_U32(suffix, expected) do { \
    Q36_META_KEY(suffix); \
    config_expect_u32(key, required_u32(m, key), expected); \
} while (0)
#define Q36_EXPECT_F32(suffix, expected) do { \
    Q36_META_KEY(suffix); \
    config_expect_f32(key, required_f32(m, key), expected); \
} while (0)
    Q36_META_KEY("block_count");
    block_count = required_u32(m, key);
    Q36_META_KEY("nextn_predict_layers");
    model_get_u32(m, key, &nextn_layers);
    if (block_count != Q36_N_LAYER &&
        !(nextn_layers == 1 && block_count == Q36_N_LAYER + 1)) {
        Q36_META_KEY("block_count");
        config_expect_u32(key, block_count, Q36_N_LAYER);
    }
    Q36_META_KEY("context_length");
    if (!model_get_u64_compat(m, key, &ctx_train)) {
        fprintf(stderr, "q36: required metadata key is missing: %s\n", key);
        exit(1);
    }
    if (ctx_train != Q36_QWEN3_CONTEXT) {
        fprintf(stderr, "q36: expected %s=%u, got %" PRIu64 "\n",
                key, Q36_QWEN3_CONTEXT, ctx_train);
        exit(1);
    }
    Q36_EXPECT_U32("embedding_length", Q36_N_EMBD);
    Q36_EXPECT_U32("attention.head_count", Q36_N_HEAD);
    Q36_EXPECT_U32("attention.head_count_kv", Q36_N_HEAD_KV);
    Q36_EXPECT_U32("attention.key_length", Q36_N_HEAD_DIM);
    Q36_EXPECT_U32("attention.value_length", Q36_N_VALUE_DIM);
    Q36_EXPECT_U32("rope.dimension_count", Q36_N_ROT);
    Q36_EXPECT_F32("rope.freq_base", 10000000.0f);
    Q36_META_KEY("rope.dimension_sections");
    config_expect_u32_array(m, key, Q36_ROPE_SECTIONS, 4);
    Q36_EXPECT_F32("attention.layer_norm_rms_epsilon", Q36_RMS_EPS);
    if (Q36_MODEL_DENSE) {
        Q36_EXPECT_U32("feed_forward_length", Q36_N_FF_SHARED);
    } else {
        Q36_EXPECT_U32("expert_count", Q36_N_EXPERT);
        Q36_EXPECT_U32("expert_used_count", Q36_N_EXPERT_USED);
        Q36_EXPECT_U32("expert_feed_forward_length", Q36_N_FF_EXP);
        Q36_EXPECT_U32("expert_shared_feed_forward_length", Q36_N_FF_SHARED);
    }
    Q36_EXPECT_U32("ssm.conv_kernel", Q36_N_SSM_CONV);
    Q36_EXPECT_U32("ssm.state_size", Q36_N_SSM_STATE);
    Q36_EXPECT_U32("ssm.group_count", Q36_N_SSM_GROUP);
    Q36_EXPECT_U32("ssm.time_step_rank", Q36_N_SSM_DT_RANK);
    Q36_EXPECT_U32("ssm.inner_size", Q36_N_SSM_INNER);
    Q36_EXPECT_U32("full_attention_interval", Q36_FULL_ATTENTION_INTERVAL);
#undef Q36_EXPECT_F32
#undef Q36_EXPECT_U32
#undef Q36_META_KEY
    if (m->n_tensors != Q36_TENSOR_COUNT &&
        !(nextn_layers == 1 && block_count == Q36_N_LAYER + 1 &&
          m->n_tensors == Q36_TENSOR_COUNT +
                          (Q36_MODEL_DENSE ? Q36_DENSE_MTP_TENSORS : Q36_MOE_MTP_TENSORS))) {
        fprintf(stderr, "q36: expected %u tensors, got %" PRIu64 "\n", Q36_TENSOR_COUNT, m->n_tensors);
        exit(1);
    }
}

static void print_size(uint64_t bytes) {
    printf("%.2f GiB", (double)bytes / (1024.0 * 1024.0 * 1024.0));
}

static uint64_t model_context_length(const q36_model *m) {
    char key[128];
    uint64_t ctx = 0;
    snprintf(key, sizeof(key), "%s.context_length", g_q36_shape.arch);
    model_get_u64_compat(m, key, &ctx);
    return ctx;
}

/* Flash Next and Qwen4 share an architecture but have different windows.
 * Keep the old ceiling for files that omit the training length. */
static int model_context_limit(const q36_model *m) {
    uint64_t native = model_context_length(m);
    if (!native) return Q36_QWEN3_CONTEXT;
    return native < Q36_CONTEXT_MAX ? (int)native : Q36_CONTEXT_MAX;
}

static void model_summary(const q36_model *m) {
    q36_str name = {0};
    q36_str arch = {0};
    uint64_t tensor_bytes = 0;
    uint64_t params = 0;
    model_get_string(m, "general.name", &name);
    model_get_string(m, "general.architecture", &arch);
    for (uint64_t i = 0; i < m->n_tensors; i++) {
        tensor_bytes += m->tensors[i].bytes;
        params += m->tensors[i].elements;
    }
    printf("model: %.*s\n", (int)name.len, name.ptr);
    printf("arch:  %.*s\n", (int)arch.len, arch.ptr);
    printf("gguf:  v%u, %" PRIu64 " metadata keys, %" PRIu64 " tensors\n", m->version, m->n_kv, m->n_tensors);
    printf("layers: %u\n", Q36_N_LAYER);
    printf("train context: %" PRIu64 "\n", model_context_length(m));
    if (g_q36_shape.variant==Q36_VARIANT_NEMOCHONK)
        printf("attention: %d recurrent, %d sparse MQA, top_k=%d\n",NC_L-NC_SPARSE,NC_SPARSE,NC_TOP);
    else printf("attention: heads=%u kv_heads=%u head_dim=%u full_interval=%u\n",
           Q36_N_HEAD, Q36_N_HEAD_KV, Q36_N_HEAD_DIM, Q36_FULL_ATTENTION_INTERVAL);
    if (Q36_MODEL_DENSE) printf("ffn: dense, width=%u\n", Q36_N_FF_SHARED);
    else printf("experts: count=%u used=%u ff=%u shared_ff=%u\n",
                Q36_N_EXPERT, Q36_N_EXPERT_USED, Q36_N_FF_EXP, Q36_N_FF_SHARED);
    printf("file size: ");
    print_size(m->size);
    printf("\n");
    printf("tensor bytes described by GGUF: ");
    print_size(tensor_bytes);
    printf("\n");
    printf("logical parameters: %.2f B\n", (double)params / 1000000000.0);
}

enum { Q36_KV_INITIAL_CAP = 32768 };

static uint32_t q36_kv_initial_cap(int ctx_size) {
    return (uint32_t)(ctx_size < Q36_KV_INITIAL_CAP ? ctx_size : Q36_KV_INITIAL_CAP);
}

static uint32_t q36_kv_next_cap(uint32_t cap, uint32_t need, uint32_t limit) {
    uint32_t next = cap;
    while (next < need) {
        if (next >= limit) return 0;
        uint32_t step = next / 4u;
        uint32_t grown = step <= limit - next ? next + step : limit;
        if (grown <= next) return 0;
        next = grown;
    }
    return next;
}

static q36_cpu_runtime *q36_cpu_runtime_create(int ctx_size,
                                               uint32_t layer_start, uint32_t layer_end,
                                               uint32_t prefill_cap,
                                               q36_kv_cache_type cache_type_k,
                                               q36_kv_cache_type cache_type_v) {
    q36_cpu_runtime *rt;
    uint32_t full_cap;
    uint64_t state_dim;
    size_t scratch_bytes;
    if (ctx_size <= 0) return NULL;
    if (prefill_cap < 1) prefill_cap = 1;
    uint32_t k_row_bytes = q36_kv_cache_row_bytes(cache_type_k, Q36_N_HEAD_KV * Q36_N_HEAD_DIM);
    uint32_t v_row_bytes = q36_kv_cache_row_bytes(cache_type_v, Q36_N_HEAD_KV * Q36_N_VALUE_DIM);
    if (!k_row_bytes || !v_row_bytes) return NULL;
    rt = xcalloc(1, sizeof(*rt));
    full_cap = q36_kv_initial_cap(ctx_size);
    state_dim = (uint64_t)Q36_N_SSM_STATE * Q36_N_SSM_STATE * Q36_N_SSM_DT_RANK;
    scratch_bytes = (size_t)Q36_CPU_SCRATCH_FLOATS * sizeof(float);
    rt->prefill_cap = prefill_cap;
    rt->hidden = xmalloc((size_t)Q36_N_EMBD * sizeof(float));
    rt->next_hidden = xmalloc((size_t)Q36_N_EMBD * sizeof(float));
    rt->work0 = xmalloc(scratch_bytes);
    rt->work1 = xmalloc(scratch_bytes);
    rt->work2 = xmalloc(scratch_bytes);
    rt->work3 = xmalloc(scratch_bytes);
    rt->work4 = xmalloc(scratch_bytes);
    rt->work5 = xmalloc(scratch_bytes);
    rt->scores = xmalloc((size_t)full_cap * sizeof(float));
    rt->batch_hidden = xmalloc((size_t)prefill_cap * Q36_N_EMBD * sizeof(float));
    rt->batch_next_hidden = xmalloc((size_t)prefill_cap * Q36_N_EMBD * sizeof(float));
    rt->batch_norm = xmalloc((size_t)prefill_cap * Q36_N_EMBD * sizeof(float));
    rt->batch_qg = xmalloc((size_t)prefill_cap * Q36_N_HEAD * Q36_N_HEAD_DIM * 2u * sizeof(float));
    rt->batch_q = xmalloc((size_t)prefill_cap * Q36_N_SSM_INNER * sizeof(float));
    rt->batch_k = xmalloc((size_t)prefill_cap * Q36_N_HEAD_KV * Q36_N_HEAD_DIM * sizeof(float));
    rt->batch_v = xmalloc((size_t)prefill_cap * Q36_N_HEAD_KV * Q36_N_VALUE_DIM * sizeof(float));
    rt->batch_attn_out = xmalloc((size_t)prefill_cap * Q36_N_SSM_INNER * sizeof(float));
    rt->batch_recur_qkv = xmalloc((size_t)prefill_cap * Q36_N_SSM_CONV_DIM * sizeof(float));
    rt->batch_recur_z = xmalloc((size_t)prefill_cap * Q36_N_SSM_INNER * sizeof(float));
    rt->batch_recur_alpha = xmalloc((size_t)prefill_cap * Q36_N_SSM_DT_RANK * sizeof(float));
    rt->batch_recur_beta = xmalloc((size_t)prefill_cap * Q36_N_SSM_DT_RANK * sizeof(float));
    rt->batch_recur_proj = xmalloc((size_t)prefill_cap * Q36_N_SSM_INNER * sizeof(float));
    rt->batch_ffn_gate_logits = xmalloc((size_t)prefill_cap * Q36_N_EXPERT * sizeof(float));
    rt->batch_ffn_shared_gate = xmalloc((size_t)prefill_cap * Q36_N_FF_SHARED * sizeof(float));
    rt->batch_ffn_shared_up = xmalloc((size_t)prefill_cap * Q36_N_FF_SHARED * sizeof(float));
    rt->batch_ffn_shared_mid = xmalloc((size_t)prefill_cap * Q36_N_FF_SHARED * sizeof(float));
    rt->batch_ffn_shared_out = xmalloc((size_t)prefill_cap * Q36_N_EMBD * sizeof(float));
    rt->batch_ffn_scalar = xmalloc((size_t)prefill_cap * sizeof(float));
    rt->batch_xq = xmalloc((size_t)prefill_cap * Q36_MAX_Q8_K_BYTES);
    for (uint32_t il = layer_start; il <= layer_end; il++) {
        if (q36_layer_is_full_attention(il)) {
            rt->full[il].cap = full_cap;
            rt->full[il].type_k = cache_type_k;
            rt->full[il].type_v = cache_type_v;
            rt->full[il].k_row_bytes = k_row_bytes;
            rt->full[il].v_row_bytes = v_row_bytes;
            rt->full[il].k = xmalloc((size_t)full_cap * k_row_bytes);
            rt->full[il].v = xmalloc((size_t)full_cap * v_row_bytes);
        } else {
            rt->recurrent[il].conv = xmalloc_zeroed((size_t)(Q36_N_SSM_CONV - 1u) * Q36_N_SSM_CONV_DIM, sizeof(float));
            rt->recurrent[il].state = xmalloc_zeroed((size_t)state_dim, sizeof(float));
        }
    }
    return rt;
}

static bool q36_cpu_runtime_reserve_kv(q36_cpu_runtime *rt, uint32_t need,
                                       uint32_t limit) {
    if (!rt || need > limit) return false;
    for (uint32_t il = 0; il < Q36_N_LAYER; il++) {
        q36_full_attn_cache *c;
        uint32_t cap;
        uint8_t *k, *v;
        if (!q36_layer_is_full_attention(il)) continue;
        c = &rt->full[il];
        if (!c->cap) continue;
        if (need <= c->cap) continue;
        cap = q36_kv_next_cap(c->cap, need, limit);
        if (!cap) return false;
        k = xmalloc((size_t)cap * c->k_row_bytes);
        v = xmalloc((size_t)cap * c->v_row_bytes);
        memcpy(k, c->k, (size_t)c->len * c->k_row_bytes);
        memcpy(v, c->v, (size_t)c->len * c->v_row_bytes);
        free(c->k);
        free(c->v);
        c->k = k;
        c->v = v;
        c->cap = cap;
    }
    return true;
}

static void q36_cpu_runtime_reset(q36_cpu_runtime *rt) {
    uint64_t state_dim = (uint64_t)Q36_N_SSM_STATE * Q36_N_SSM_STATE * Q36_N_SSM_DT_RANK;
    if (!rt) return;
    memset(rt->hidden, 0, (size_t)Q36_N_EMBD * sizeof(float));
    memset(rt->next_hidden, 0, (size_t)Q36_N_EMBD * sizeof(float));
    for (uint32_t il = 0; il < Q36_N_LAYER; il++) {
        rt->full[il].len = 0;
        if (rt->recurrent[il].conv) {
            memset(rt->recurrent[il].conv, 0, (size_t)(Q36_N_SSM_CONV - 1u) * Q36_N_SSM_CONV_DIM * sizeof(float));
        }
        if (rt->recurrent[il].state) {
            memset(rt->recurrent[il].state, 0, (size_t)state_dim * sizeof(float));
        }
    }
}

static void q36_cpu_runtime_free(q36_cpu_runtime *rt) {
    if (!rt) return;
    for (uint32_t il = 0; il < Q36_N_LAYER; il++) {
        free(rt->full[il].k);
        free(rt->full[il].v);
        free(rt->recurrent[il].conv);
        free(rt->recurrent[il].state);
    }
    free(rt->hidden);
    free(rt->next_hidden);
    free(rt->work0);
    free(rt->work1);
    free(rt->work2);
    free(rt->work3);
    free(rt->work4);
    free(rt->work5);
    free(rt->scores);
    free(rt->batch_hidden);
    free(rt->batch_next_hidden);
    free(rt->batch_norm);
    free(rt->batch_qg);
    free(rt->batch_q);
    free(rt->batch_k);
    free(rt->batch_v);
    free(rt->batch_attn_out);
    free(rt->batch_recur_qkv);
    free(rt->batch_recur_z);
    free(rt->batch_recur_alpha);
    free(rt->batch_recur_beta);
    free(rt->batch_recur_proj);
    free(rt->batch_ffn_gate_logits);
    free(rt->batch_ffn_shared_gate);
    free(rt->batch_ffn_shared_up);
    free(rt->batch_ffn_shared_mid);
    free(rt->batch_ffn_shared_out);
    free(rt->batch_ffn_scalar);
    free(rt->batch_xq);
    free(rt);
}

#ifndef Q36_NO_GPU
static bool q36_gpu_tensor_zero(q36_gpu_tensor *tensor) {
    void *p;
    if (!tensor) return false;
    p = q36_gpu_tensor_contents_named(tensor, "submit_wait_tensor_zero");
    if (!p) return false;
    memset(p, 0, (size_t)q36_gpu_tensor_bytes(tensor));
    return true;
}

static bool q36_gpu_tensor_scale_host(q36_gpu_tensor *tensor, uint32_t n, float scale) {
    float *p = q36_gpu_tensor_contents_named(tensor, "submit_wait_scale_host");
    if (!p) return false;
    q36_scale_inplace(p, n, scale);
    return true;
}

static bool q36_gpu_embed_tokens(const q36_model *m, const q36_tensor *t,
                                 const int *tokens, uint32_t n_tok, q36_gpu_tensor *dst) {
    float *p = q36_gpu_tensor_contents_named(dst, "submit_wait_embed_tokens");
    if (!p) return false;
    for (uint32_t i = 0; i < n_tok; i++) {
        if (tokens[i] < 0 || tokens[i] >= (int)Q36_N_VOCAB) return false;
        if (!q36_tensor_row_to_float(m, t, (uint64_t)tokens[i],
                                     p + (uint64_t)i * Q36_N_EMBD, Q36_N_EMBD)) {
            return false;
        }
    }
    return true;
}

/* Build the n_tok conv windows in token order while sliding the persistent
 * conv history, exactly n_tok runs of q36_recurrent_conv_step(). */
static Q36_MAYBE_UNUSED bool q36_gpu_recurrent_conv_step(q36_gpu_tensor *cache_conv,
                                        const q36_gpu_tensor *cur,
                                        q36_gpu_tensor *window,
                                        uint32_t n_tok) {
    const uint32_t hist = Q36_N_SSM_CONV - 1u;
    const size_t row_bytes = (size_t)Q36_N_SSM_CONV_DIM * sizeof(float);
    float *cachep = q36_gpu_tensor_contents_named(cache_conv, "submit_wait_conv_cache");
    float *windowp = q36_gpu_tensor_contents_named(window, "submit_wait_conv_window");
    float *curp = q36_gpu_tensor_contents_named((q36_gpu_tensor *)cur, "submit_wait_conv_cur");
    if (!cachep || !windowp || !curp) return false;
    for (uint32_t t = 0; t < n_tok; t++) {
        float *wt = windowp + (uint64_t)t * Q36_N_SSM_CONV * Q36_N_SSM_CONV_DIM;
        const float *ct = curp + (uint64_t)t * Q36_N_SSM_CONV_DIM;
        for (uint32_t i = 0; i < hist; i++) {
            memcpy(wt + (uint64_t)i * Q36_N_SSM_CONV_DIM,
                   cachep + (uint64_t)i * Q36_N_SSM_CONV_DIM,
                   row_bytes);
        }
        memcpy(wt + (uint64_t)hist * Q36_N_SSM_CONV_DIM, ct, row_bytes);
        if (hist > 1u) {
            memmove(cachep,
                    cachep + Q36_N_SSM_CONV_DIM,
                    (size_t)(hist - 1u) * row_bytes);
        }
        memcpy(cachep + (uint64_t)(hist - 1u) * Q36_N_SSM_CONV_DIM, ct, row_bytes);
    }
    return true;
}

static Q36_MAYBE_UNUSED bool q36_gpu_extract_full_attn_q(q36_gpu_tensor *dst, const q36_gpu_tensor *qg, uint32_t n_tok) {
    const float *src = q36_gpu_tensor_contents_named((q36_gpu_tensor *)qg, "submit_wait_extract_q_src");
    float *out = q36_gpu_tensor_contents_named(dst, "submit_wait_extract_q_dst");
    if (!src || !out) return false;
    for (uint32_t t = 0; t < n_tok; t++) {
        for (uint32_t h = 0; h < Q36_N_HEAD; h++) {
            memcpy(out + ((uint64_t)t * Q36_N_HEAD + h) * Q36_N_HEAD_DIM,
                   src + (uint64_t)t * Q36_N_HEAD * Q36_N_HEAD_DIM * 2u + (uint64_t)h * Q36_N_HEAD_DIM * 2u,
                   (size_t)Q36_N_HEAD_DIM * sizeof(float));
        }
    }
    return true;
}

static Q36_MAYBE_UNUSED bool q36_gpu_extract_recurrent_v(q36_gpu_tensor *dst, const q36_gpu_tensor *conv, uint32_t n_tok) {
    const float *src = q36_gpu_tensor_contents_named((q36_gpu_tensor *)conv, "submit_wait_extract_v_src");
    float *out = q36_gpu_tensor_contents_named(dst, "submit_wait_extract_v_dst");
    if (!src || !out) return false;
    for (uint32_t t = 0; t < n_tok; t++) {
        memcpy(out + (uint64_t)t * Q36_N_SSM_INNER,
               src + (uint64_t)t * Q36_N_SSM_CONV_DIM + (uint64_t)Q36_N_SSM_QK * 2u,
               (size_t)Q36_N_SSM_INNER * sizeof(float));
    }
    return true;
}

static bool q36_gpu_tensor_matmul_scaled(const q36_model *m,
                                         const q36_tensor *t,
                                         const q36_gpu_tensor *x,
                                         q36_gpu_tensor *out,
                                         uint32_t in_dim,
                                         uint32_t out_dim,
                                         uint32_t n_tok,
                                         float scale) {
    bool ok = false;
    if (!m || !t || !x || !out || n_tok == 0) return false;
    if (t->ndim == 1) {
        if (out_dim != 1 || t->dim[0] != in_dim) return false;
    } else if (t->ndim == 2) {
        if (t->dim[0] != in_dim || t->dim[1] != out_dim) return false;
    } else {
        return false;
    }
    switch (t->type) {
    case Q36_TENSOR_F32:
        ok = q36_gpu_matmul_f32_scaled_tensor(out, m->map, m->size, t->abs_offset,
                                              in_dim, out_dim, x, n_tok, scale) != 0;
        break;
    case Q36_TENSOR_F16:
        ok = q36_gpu_matmul_f16_tensor(out, m->map, m->size, t->abs_offset,
                                       in_dim, out_dim, x, n_tok) != 0;
        if (ok && scale != 1.0f) ok = q36_gpu_tensor_scale_host(out, n_tok * out_dim, scale);
        break;
    case Q36_TENSOR_BF16:
        ok = q36_gpu_matmul_bf16_scaled_tensor(out, m->map, m->size, t->abs_offset,
                                               in_dim, out_dim, x, n_tok, scale) != 0;
        break;
    case Q36_TENSOR_Q8_0:
        ok = q36_gpu_matmul_q8_0_scaled_tensor(out, m->map, m->size, t->abs_offset,
                                               in_dim, out_dim, x, n_tok, scale) != 0;
        break;
    case Q36_TENSOR_Q2_K:
    case Q36_TENSOR_Q3_K:
    case Q36_TENSOR_Q4_K:
    case Q36_TENSOR_Q5_K:
    case Q36_TENSOR_Q6_K:
        ok = q36_gpu_matmul_k_quant_scaled_tensor(out, m->map, m->size, t->abs_offset,
                                                  t->type, in_dim, out_dim, x, n_tok, scale) != 0;
        break;
    case Q36_TENSOR_IQ3_XXS:
    case Q36_TENSOR_IQ3_S:
    case Q36_TENSOR_IQ2_XXS:
    case Q36_TENSOR_IQ2_XS:
    case Q36_TENSOR_IQ2_S:
    case Q36_TENSOR_IQ1_S:
    case Q36_TENSOR_IQ4_NL:
    case Q36_TENSOR_IQ4_XS:
    case Q36_TENSOR_IQ1_M:
        ok = q36_gpu_matmul_iq_quant_scaled_tensor(out, m->map, m->size, t->abs_offset,
                                                   t->type, in_dim, out_dim, x, n_tok, scale) != 0;
        break;
    default:
        return false;
    }
    return ok;
}

static bool q36_gpu_tensor_matmul_q8_scaled(const q36_model *m,
                                            const q36_tensor *t,
                                            const q36_gpu_tensor *xq,
                                            q36_gpu_tensor *out,
                                            uint32_t in_dim,
                                            uint32_t out_dim,
                                            uint32_t n_tok,
                                            float scale) {
    if (!m || !t || !xq || !out || n_tok == 0) return false;
    if (t->ndim == 1) {
        if (out_dim != 1 || t->dim[0] != in_dim) return false;
    } else if (t->ndim == 2) {
        if (t->dim[0] != in_dim || t->dim[1] != out_dim) return false;
    } else {
        return false;
    }
    switch (t->type) {
    case Q36_TENSOR_Q2_K:
    case Q36_TENSOR_Q3_K:
    case Q36_TENSOR_Q4_K:
    case Q36_TENSOR_Q5_K:
    case Q36_TENSOR_Q6_K:
        return q36_gpu_matmul_k_quant_q8_scaled_tensor(out, m->map, m->size, t->abs_offset,
                                                        t->type, in_dim, out_dim, xq, n_tok, scale) != 0;
    case Q36_TENSOR_IQ3_XXS:
    case Q36_TENSOR_IQ3_S:
    case Q36_TENSOR_IQ2_XXS:
    case Q36_TENSOR_IQ2_XS:
    case Q36_TENSOR_IQ2_S:
    case Q36_TENSOR_IQ1_S:
    case Q36_TENSOR_IQ4_NL:
    case Q36_TENSOR_IQ4_XS:
    case Q36_TENSOR_IQ1_M:
        return q36_gpu_matmul_iq_quant_q8_scaled_tensor(out, m->map, m->size, t->abs_offset,
                                                        t->type, in_dim, out_dim, xq, n_tok, scale) != 0;
    default:
        return false;
    }
}

static bool q36_gpu_tensor_matmul_q8_or_float_scaled(const q36_model *m,
                                                     const q36_tensor *t,
                                                     const q36_gpu_tensor *x,
                                                     const q36_gpu_tensor *xq,
                                                     q36_gpu_tensor *out,
                                                     uint32_t in_dim,
                                                     uint32_t out_dim,
                                                     uint32_t n_tok,
                                                     float scale) {
    if (!t) return false;
#if defined(Q36_METAL)
    /* Dense Metal has native float-RHS IQ3/K-quant kernels.  Keep the original
     * activation instead of forcing a host-synchronized q8_K staging pass.
     * Vulkan retains its tuned q8_K dense path unchanged. */
    if (Q36_MODEL_DENSE) {
        return q36_gpu_tensor_matmul_scaled(m, t, x, out,
                                             in_dim, out_dim, n_tok, scale);
    }
#endif
    if (t->type == Q36_TENSOR_F32 || t->type == Q36_TENSOR_F16 || t->type == Q36_TENSOR_BF16 ||
        t->type == Q36_TENSOR_Q8_0) {
        return q36_gpu_tensor_matmul_scaled(m, t, x, out, in_dim, out_dim, n_tok, scale);
    }
    return q36_gpu_tensor_matmul_q8_scaled(m, t, xq, out, in_dim, out_dim, n_tok, scale);
}

static bool q36_gpu_tensor_matmul_dense_q8_scaled(const q36_model *m,
                                                   const q36_tensor *t,
                                                   const q36_gpu_tensor *x,
                                                   const q36_gpu_tensor *xq,
                                                   q36_gpu_tensor *out,
                                                   uint32_t in_dim,
                                                   uint32_t out_dim,
                                                   uint32_t n_tok,
                                                   float scale) {
    if (!Q36_MODEL_DENSE)
        return q36_gpu_tensor_matmul_scaled(m, t, x, out,
                                            in_dim, out_dim, n_tok, scale);
    return q36_gpu_tensor_matmul_q8_or_float_scaled(m, t, x, xq, out,
                                                     in_dim, out_dim, n_tok, scale);
}

static bool q36_vulkan_runtime_reset(q36_vulkan_runtime *rt) {
    uint64_t state_dim = (uint64_t)Q36_N_SSM_STATE * Q36_N_SSM_STATE * Q36_N_SSM_DT_RANK;
    uint64_t state_bytes;
    if (!rt) return false;
    state_bytes = state_dim * (rt->recur_state_f16 ? sizeof(uint16_t) : sizeof(float));
    if (!q36_gpu_tensor_zero(rt->hidden) || !q36_gpu_tensor_zero(rt->next_hidden)) return false;
    if (rt->last_h && !q36_gpu_tensor_zero(rt->last_h)) return false;
    for (uint32_t il = 0; il < Q36_N_LAYER; il++) {
        if (rt->recurrent[il].conv && !q36_gpu_tensor_zero(rt->recurrent[il].conv)) return false;
        if (rt->recurrent[il].state && !q36_gpu_tensor_zero(rt->recurrent[il].state)) return false;
        if (rt->recurrent[il].state && q36_gpu_tensor_bytes(rt->recurrent[il].state) != state_bytes) return false;
    }
    return true;
}

static void q36_vulkan_release_mtp(q36_vulkan_runtime *rt) {
    for (unsigned il=0;il<Q36_N_LAYER;il++) {
        q36_gpu_tensor_free(rt->spec_inputs[il]);
        q36_gpu_tensor_free(rt->spec_recurrent[il].conv);
        q36_gpu_tensor_free(rt->spec_recurrent[il].state);
        rt->spec_inputs[il]=NULL;
        rt->spec_recurrent[il]=(q36_vulkan_recurrent_cache){0};
    }
    q36_gpu_tensor_free(rt->mtp_full.k);
    q36_gpu_tensor_free(rt->mtp_full.v);
    q36_gpu_tensor_free(rt->spec_logits);
    q36_gpu_tensor_free(rt->mtp_concat);
    q36_gpu_tensor_free(rt->mtp_cur);
    q36_gpu_tensor_free(rt->mtp_logits);
    q36_gpu_tensor_free(rt->mtp_target_h);
    rt->mtp_full=(q36_vulkan_full_attn_cache){0};
    rt->mtp_concat=rt->mtp_cur=rt->mtp_logits=rt->mtp_target_h=rt->spec_logits=NULL;
    rt->mtp_enabled=false;
}

static void q36_vulkan_runtime_free(q36_vulkan_runtime *rt) {
    if (!rt) return;
    for (uint32_t il = 0; il < Q36_N_LAYER; il++) {
        q36_gpu_tensor_free(rt->full[il].k);
        q36_gpu_tensor_free(rt->full[il].v);
        q36_gpu_tensor_free(rt->recurrent[il].conv);
        q36_gpu_tensor_free(rt->recurrent[il].state);
    }
    q36_gpu_tensor_free(rt->hidden);
    q36_gpu_tensor_free(rt->next_hidden);
    q36_gpu_tensor_free(rt->embed_stage[0]);
    q36_gpu_tensor_free(rt->embed_stage[1]);
    q36_gpu_tensor_free(rt->norm);
    q36_gpu_tensor_free(rt->last_h);
    q36_gpu_tensor_free(rt->inp_q8);
    q36_gpu_tensor_free(rt->attn_qg);
    q36_gpu_tensor_free(rt->attn_q);
    q36_gpu_tensor_free(rt->attn_k);
    q36_gpu_tensor_free(rt->attn_v);
    q36_gpu_tensor_free(rt->attn_out);
    q36_gpu_tensor_free(rt->recur_qkv);
    q36_gpu_tensor_free(rt->recur_window);
    q36_gpu_tensor_free(rt->recur_conv);
    q36_gpu_tensor_free(rt->recur_z);
    q36_gpu_tensor_free(rt->recur_alpha);
    q36_gpu_tensor_free(rt->recur_beta);
    q36_gpu_tensor_free(rt->recur_gb);
    q36_gpu_tensor_free(rt->recur_q);
    q36_gpu_tensor_free(rt->recur_k);
    q36_gpu_tensor_free(rt->recur_v);
    q36_gpu_tensor_free(rt->recur_proj);
    q36_gpu_tensor_free(rt->ffn_gate_logits);
    q36_gpu_tensor_free(rt->ffn_selected);
    q36_gpu_tensor_free(rt->ffn_weights);
    q36_gpu_tensor_free(rt->ffn_shared_gate);
    q36_gpu_tensor_free(rt->ffn_shared_up);
    q36_gpu_tensor_free(rt->ffn_shared_mid);
    q36_gpu_tensor_free(rt->ffn_shared_out);
    q36_gpu_tensor_free(rt->ffn_scalar);
    q36_gpu_tensor_free(rt->logits);
    q36_gpu_tensor_free(rt->top2);
    q36_gpu_tensor_free(rt->scores);
    q36_vulkan_release_mtp(rt);
    free(rt);
}

#ifndef Q36_METAL
/* Sparse devices append pages. On flat buffers replace one projection
 * at a time. A failed growth leaves the old prefix valid for a retry. */
static bool q36_autotomy_grow(q36_gpu_tensor **slot,uint64_t bytes,uint64_t limit) {
    q36_gpu_tensor *old=*slot;
    if (!old) return (*slot=q36_gpu_kv_alloc(bytes,limit))!=NULL;
    uint64_t n=q36_gpu_tensor_bytes(old);
    if (n>=bytes) return true;
    if (q36_gpu_kv_paged(old)) return q36_gpu_kv_extend(old,bytes);
    q36_gpu_tensor *next=q36_gpu_tensor_alloc_uninitialized(bytes);
    if (!next || !q36_gpu_tensor_copy(next,0,old,0,n) || !q36_gpu_synchronize()) {
        q36_gpu_tensor_free(next);
        return false;
    }
    q36_gpu_tensor_free(old);
    *slot=next;
    return true;
}
#endif

static bool q36_vulkan_alloc_kv(q36_vulkan_full_attn_cache *c,uint32_t cap,uint32_t limit) {
#ifndef Q36_METAL
    if (limit) {
        if (!q36_autotomy_grow(&c->k,(uint64_t)cap*c->k_row_bytes,(uint64_t)limit*c->k_row_bytes) ||
            !q36_autotomy_grow(&c->v,(uint64_t)cap*c->v_row_bytes,(uint64_t)limit*c->v_row_bytes)) return false;
        c->cap=cap;
        return true;
    }
#else
    (void)limit;
#endif
    c->k=q36_gpu_tensor_alloc_uninitialized((uint64_t)cap*c->k_row_bytes);
    c->v=q36_gpu_tensor_alloc_uninitialized((uint64_t)cap*c->v_row_bytes);
    return c->k && c->v;
}

static q36_vulkan_runtime *q36_vulkan_runtime_create(int ctx_size,
                                               uint32_t layer_start, uint32_t layer_end,
                                                     uint32_t prefill_cap,
                                                     bool enable_mtp,
                                                     bool ssd_streaming, bool autotomy,
                                                     q36_kv_cache_type cache_type_k,
                                                     q36_kv_cache_type cache_type_v) {
    q36_vulkan_runtime *rt;
    uint64_t state_dim;
    uint64_t hist_rows;
    uint32_t kv_cap;
    if (ctx_size <= 0 || !q36_gpu_init()) return NULL;
    uint32_t k_row_bytes = q36_kv_cache_row_bytes(cache_type_k, Q36_N_HEAD_KV * Q36_N_HEAD_DIM);
    uint32_t v_row_bytes = q36_kv_cache_row_bytes(cache_type_v, Q36_N_HEAD_KV * Q36_N_VALUE_DIM);
    if (!k_row_bytes || !v_row_bytes) return NULL;
    rt = xcalloc(1, sizeof(*rt));
    rt->autotomy=autotomy;
    kv_cap = autotomy ? q36_autotomy_initial(ctx_size) : q36_kv_initial_cap(ctx_size);
    if (prefill_cap < 1) prefill_cap = 1;
    rt->prefill_cap = prefill_cap;
    rt->mtp_enabled = enable_mtp;
    {
        const char *env = getenv("Q36_VK_RECURRENT_CONV_DECODE");
        rt->recur_conv_fused = !ssd_streaming &&
                               (!env || !env[0] || env[0] != '0');
    }
#ifndef Q36_METAL
    {
        const char *env = getenv("Q36_VK_RECURRENT_STATE_F16");
        rt->recur_state_f16 = !ssd_streaming &&
                              (!env || !env[0] || env[0] != '0');
    }
#endif
    state_dim = (uint64_t)Q36_N_SSM_STATE * Q36_N_SSM_STATE * Q36_N_SSM_DT_RANK;
    hist_rows = Q36_N_SSM_CONV - 1u;
    /* Activation scratch carries prefill_cap token rows for batched prefill;
     * single-token decode just uses row 0. */
#define Q36_GPU_ALLOC_F32(field, n) do { \
        rt->field = q36_gpu_tensor_alloc((uint64_t)(n) * prefill_cap * sizeof(float)); \
        if (!rt->field) goto fail; \
    } while (0)
#define Q36_GPU_ALLOC_SCRATCH_F32(field, n) do { \
        rt->field = q36_gpu_tensor_alloc_scratch((uint64_t)(n) * prefill_cap * sizeof(float)); \
        if (!rt->field) goto fail; \
    } while (0)
#define Q36_GPU_ALLOC_U32(field, n) do { \
        rt->field = q36_gpu_tensor_alloc((uint64_t)(n) * prefill_cap * sizeof(uint32_t)); \
        if (!rt->field) goto fail; \
    } while (0)
#define Q36_GPU_ALLOC_MTP_F32(field, n) do { \
        rt->field = q36_gpu_tensor_alloc((uint64_t)(n) * sizeof(float)); \
        if (!rt->field) goto fail; \
    } while (0)
    Q36_GPU_ALLOC_F32(hidden, Q36_N_EMBD);
    Q36_GPU_ALLOC_F32(next_hidden, Q36_N_EMBD);
    Q36_GPU_ALLOC_F32(embed_stage[0], Q36_N_EMBD);
    Q36_GPU_ALLOC_F32(embed_stage[1], Q36_N_EMBD);
    Q36_GPU_ALLOC_SCRATCH_F32(norm, Q36_N_EMBD);
    rt->last_h = q36_gpu_tensor_alloc((uint64_t)Q36_N_EMBD * sizeof(float));
    if (!rt->last_h) goto fail;
#ifdef Q36_METAL
    Q36_GPU_ALLOC_F32(recur_v, Q36_N_SSM_INNER);
    {
        const uint64_t attn_kv_bytes =
            (uint64_t)Q36_N_HEAD_KV *
            (Q36_N_HEAD_DIM + Q36_N_VALUE_DIM) *
            prefill_cap * sizeof(float);
        const uint64_t inp_q8_bytes =
            (uint64_t)((Q36_N_EMBD + Q36_QK_K - 1u) / Q36_QK_K) *
            Q36_VK_Q8_K_BYTES * prefill_cap;
        rt->inp_q8 = q36_gpu_tensor_view(
            rt->recur_v, attn_kv_bytes, inp_q8_bytes);
        if (!rt->inp_q8) goto fail;
    }
    /* Allocate attention partials before recurrent scratch: on Metal, large
     * contexts can reuse this owner on layers where attention is inactive. */
    if (!q36_gpu_attn_fused_enabled()) {
        uint64_t score_bytes = q36_metal_attention_scratch_bytes(
            (uint32_t)ctx_size, prefill_cap, cache_type_k, cache_type_v);
        rt->scores = q36_gpu_tensor_alloc(score_bytes);
        if (!rt->scores) goto fail;
    }
    Q36_GPU_ALLOC_F32(attn_qg, Q36_N_HEAD * Q36_N_HEAD_DIM * 2u);
    Q36_GPU_ALLOC_F32(attn_q, Q36_N_HEAD * Q36_N_HEAD_DIM);
    rt->attn_k = q36_gpu_tensor_view(rt->recur_v, 0,
        (uint64_t)Q36_N_HEAD_KV * Q36_N_HEAD_DIM *
            prefill_cap * sizeof(float));
    rt->attn_v = q36_gpu_tensor_view(rt->recur_v,
        (uint64_t)Q36_N_HEAD_KV * Q36_N_HEAD_DIM *
            prefill_cap * sizeof(float),
        (uint64_t)Q36_N_HEAD_KV * Q36_N_VALUE_DIM *
            prefill_cap * sizeof(float));
    if (!rt->attn_k || !rt->attn_v) goto fail;
    Q36_GPU_ALLOC_F32(attn_out, Q36_N_SSM_INNER);
#else
    uint32_t q8_width = Q36_MODEL_DENSE && Q36_N_FF_SHARED > Q36_N_EMBD ?
        Q36_N_FF_SHARED : Q36_N_EMBD;
    rt->inp_q8 = q36_gpu_tensor_alloc_scratch((uint64_t)((q8_width + Q36_QK_K - 1u) / Q36_QK_K) * Q36_VK_Q8_K_BYTES * prefill_cap);
    if (!rt->inp_q8) goto fail;
    Q36_GPU_ALLOC_SCRATCH_F32(attn_qg, Q36_N_HEAD * Q36_N_HEAD_DIM * 2u);
    Q36_GPU_ALLOC_SCRATCH_F32(attn_q, Q36_N_HEAD * Q36_N_HEAD_DIM);
    Q36_GPU_ALLOC_SCRATCH_F32(attn_k, Q36_N_HEAD_KV * Q36_N_HEAD_DIM);
    Q36_GPU_ALLOC_SCRATCH_F32(attn_v, Q36_N_HEAD_KV * Q36_N_VALUE_DIM);
    Q36_GPU_ALLOC_SCRATCH_F32(attn_out, Q36_N_SSM_INNER);
#endif
    /* A layer is attention or recurrent, never both. These equal-sized
     * views remove 64 MiB of mutually exclusive 1024-row scratch. */
    rt->recur_qkv = q36_gpu_tensor_view(rt->attn_qg, 0,
        (uint64_t)Q36_N_SSM_CONV_DIM * prefill_cap * sizeof(float));
    if (!rt->recur_qkv) goto fail;
    if (!rt->recur_conv_fused)
        Q36_GPU_ALLOC_F32(recur_window, (uint64_t)Q36_N_SSM_CONV * Q36_N_SSM_CONV_DIM);
#ifdef Q36_METAL
    {
        const uint64_t conv_bytes =
            (uint64_t)Q36_N_SSM_CONV_DIM * prefill_cap * sizeof(float);
        const uint64_t alpha_bytes =
            (uint64_t)Q36_N_SSM_DT_RANK * prefill_cap * sizeof(float);
        const uint64_t gb_bytes = alpha_bytes * 2u;
        const uint64_t aux_bytes = conv_bytes + alpha_bytes * 2u + gb_bytes;
        if (rt->scores && q36_gpu_tensor_bytes(rt->scores) >= aux_bytes) {
            uint64_t offset = 0;
            rt->recur_conv = q36_gpu_tensor_view(
                rt->scores, offset, conv_bytes);
            offset += conv_bytes;
            rt->recur_alpha = q36_gpu_tensor_view(
                rt->scores, offset, alpha_bytes);
            offset += alpha_bytes;
            rt->recur_beta = q36_gpu_tensor_view(
                rt->scores, offset, alpha_bytes);
            offset += alpha_bytes;
            rt->recur_gb = q36_gpu_tensor_view(
                rt->scores, offset, gb_bytes);
            if (!rt->recur_conv || !rt->recur_alpha ||
                !rt->recur_beta || !rt->recur_gb) goto fail;
        } else {
            Q36_GPU_ALLOC_F32(recur_conv, Q36_N_SSM_CONV_DIM);
            Q36_GPU_ALLOC_F32(recur_alpha, Q36_N_SSM_DT_RANK);
            Q36_GPU_ALLOC_F32(recur_beta, Q36_N_SSM_DT_RANK);
            Q36_GPU_ALLOC_F32(recur_gb, Q36_N_SSM_DT_RANK * 2u);
        }
    }
#else
    if (!Q36_MODEL_DENSE)
        Q36_GPU_ALLOC_F32(recur_conv, Q36_N_SSM_CONV_DIM);
#endif
    rt->recur_z = q36_gpu_tensor_view(rt->attn_q, 0,
        (uint64_t)Q36_N_SSM_INNER * prefill_cap * sizeof(float));
    if (!rt->recur_z) goto fail;
#ifndef Q36_METAL
    if (!Q36_MODEL_DENSE) {
        Q36_GPU_ALLOC_F32(recur_alpha, Q36_N_SSM_DT_RANK);
        Q36_GPU_ALLOC_F32(recur_beta, Q36_N_SSM_DT_RANK);
        Q36_GPU_ALLOC_F32(recur_gb, Q36_N_SSM_DT_RANK * 2u);
    }
#endif
#ifdef Q36_METAL
    /* Recurrent QKV is dead once convolution has produced recur_conv.  The
     * following delta-net stage needs Q and K simultaneously, so split that
     * dead row into two views. Command ordering preserves the dependency. */
    rt->recur_q = q36_gpu_tensor_view(rt->attn_qg, 0,
        (uint64_t)Q36_N_SSM_INNER * prefill_cap * sizeof(float));
    rt->recur_k = q36_gpu_tensor_view(rt->attn_qg,
        (uint64_t)Q36_N_SSM_INNER * prefill_cap * sizeof(float),
        (uint64_t)Q36_N_SSM_INNER * prefill_cap * sizeof(float));
    if (!rt->recur_q || !rt->recur_k) goto fail;
#else
    if (Q36_MODEL_DENSE) {
        rt->recur_q = q36_gpu_tensor_view(rt->attn_qg, 0,
            (uint64_t)Q36_N_SSM_INNER * prefill_cap * sizeof(float));
        rt->recur_k = q36_gpu_tensor_view(rt->attn_qg,
            (uint64_t)Q36_N_SSM_INNER * prefill_cap * sizeof(float),
            (uint64_t)Q36_N_SSM_INNER * prefill_cap * sizeof(float));
        if (!rt->recur_q || !rt->recur_k) goto fail;
    } else {
        Q36_GPU_ALLOC_F32(recur_q, Q36_N_SSM_INNER);
        Q36_GPU_ALLOC_F32(recur_k, Q36_N_SSM_INNER);
    }
#endif
#ifndef Q36_METAL
    if (!Q36_MODEL_DENSE)
        Q36_GPU_ALLOC_F32(recur_v, Q36_N_SSM_INNER);
#endif
    rt->recur_proj = q36_gpu_tensor_view(rt->attn_out, 0,
        (uint64_t)Q36_N_SSM_INNER * prefill_cap * sizeof(float));
    if (!rt->recur_proj) goto fail;
#ifdef Q36_METAL
    /* FFN starts after attention/recurrent output and the residual norm, so
     * their QGV storage is dead for the rest of the layer. Pack all FFN
     * control/shared tensors into non-overlapping views of that 32 MiB owner. */
    if (Q36_MODEL_DENSE) {
        /* Dense gate/up need two full-width owners. Mid overwrites gate;
         * the routed controls, shared tail and scalar are never used.  Large
         * attention scratch is dead by this point in every layer, so reuse it
         * for one or both panels when large enough. */
        const uint64_t ffn_panel_bytes =
            (uint64_t)Q36_N_FF_SHARED * prefill_cap * sizeof(float);
        if (rt->scores &&
            q36_gpu_tensor_bytes(rt->scores) >= 2u * ffn_panel_bytes) {
            rt->ffn_shared_gate = q36_gpu_tensor_view(
                rt->scores, 0, ffn_panel_bytes);
            rt->ffn_shared_up = q36_gpu_tensor_view(
                rt->scores, ffn_panel_bytes, ffn_panel_bytes);
            if (!rt->ffn_shared_gate || !rt->ffn_shared_up) goto fail;
        } else if (rt->scores &&
                   q36_gpu_tensor_bytes(rt->scores) >= ffn_panel_bytes) {
            rt->ffn_shared_gate = q36_gpu_tensor_view(
                rt->scores, 0, ffn_panel_bytes);
            Q36_GPU_ALLOC_F32(ffn_shared_up, Q36_N_FF_SHARED);
        } else {
            Q36_GPU_ALLOC_F32(ffn_shared_gate, Q36_N_FF_SHARED);
            Q36_GPU_ALLOC_F32(ffn_shared_up, Q36_N_FF_SHARED);
        }
        rt->ffn_shared_mid = q36_gpu_tensor_view(
            rt->ffn_shared_gate, 0,
            (uint64_t)Q36_N_FF_SHARED * prefill_cap * sizeof(float));
        if (!rt->ffn_shared_mid) goto fail;
    } else {
        uint64_t ffn_alias_offset = 0;
#define Q36_GPU_ALIAS_FFN(field, n, type) do { \
        uint64_t alias_bytes = (uint64_t)(n) * prefill_cap * sizeof(type); \
        rt->field = q36_gpu_tensor_view( \
            rt->attn_qg, ffn_alias_offset, alias_bytes); \
        if (!rt->field) goto fail; \
        ffn_alias_offset += alias_bytes; \
    } while (0)
    Q36_GPU_ALIAS_FFN(ffn_gate_logits, Q36_N_EXPERT, float);
    Q36_GPU_ALIAS_FFN(ffn_selected, Q36_N_EXPERT_USED, uint32_t);
    Q36_GPU_ALIAS_FFN(ffn_weights, Q36_N_EXPERT_USED, float);
    Q36_GPU_ALIAS_FFN(ffn_shared_gate, Q36_N_FF_SHARED, float);
    Q36_GPU_ALIAS_FFN(ffn_shared_up, Q36_N_FF_SHARED, float);
    rt->ffn_shared_mid = q36_gpu_tensor_view(rt->ffn_shared_gate, 0,
        (uint64_t)Q36_N_FF_SHARED * prefill_cap * sizeof(float));
    if (!rt->ffn_shared_mid) goto fail;
    Q36_GPU_ALIAS_FFN(ffn_shared_out, Q36_N_EMBD, float);
    Q36_GPU_ALIAS_FFN(ffn_scalar, 1, float);
#undef Q36_GPU_ALIAS_FFN
    }
#else
    if (Q36_MODEL_DENSE) {
        Q36_GPU_ALLOC_SCRATCH_F32(ffn_shared_gate, Q36_N_FF_SHARED);
        Q36_GPU_ALLOC_SCRATCH_F32(ffn_shared_up, Q36_N_FF_SHARED);
        {
            uint64_t offset = 0;
#define Q36_GPU_ALIAS_DENSE_RECUR(field, n) do { \
            uint64_t alias_bytes = (uint64_t)(n) * prefill_cap * sizeof(float); \
            rt->field = q36_gpu_tensor_view(rt->ffn_shared_gate, offset, alias_bytes); \
            if (!rt->field) goto fail; \
            offset += alias_bytes; \
        } while (0)
            Q36_GPU_ALIAS_DENSE_RECUR(recur_conv, Q36_N_SSM_CONV_DIM);
            Q36_GPU_ALIAS_DENSE_RECUR(recur_alpha, Q36_N_SSM_DT_RANK);
            Q36_GPU_ALIAS_DENSE_RECUR(recur_beta, Q36_N_SSM_DT_RANK);
            Q36_GPU_ALIAS_DENSE_RECUR(recur_gb, Q36_N_SSM_DT_RANK * 2u);
            Q36_GPU_ALIAS_DENSE_RECUR(recur_v, Q36_N_SSM_INNER);
#undef Q36_GPU_ALIAS_DENSE_RECUR
        }
        rt->ffn_shared_mid = q36_gpu_tensor_view(
            rt->ffn_shared_gate, 0,
            (uint64_t)Q36_N_FF_SHARED * prefill_cap * sizeof(float));
        if (!rt->ffn_shared_mid) goto fail;
    } else {
        Q36_GPU_ALLOC_F32(ffn_gate_logits, Q36_N_EXPERT);
        Q36_GPU_ALLOC_U32(ffn_selected, Q36_N_EXPERT_USED);
        Q36_GPU_ALLOC_F32(ffn_weights, Q36_N_EXPERT_USED);
        Q36_GPU_ALLOC_SCRATCH_F32(ffn_shared_gate, Q36_N_FF_SHARED);
        Q36_GPU_ALLOC_SCRATCH_F32(ffn_shared_up, Q36_N_FF_SHARED);
        Q36_GPU_ALLOC_SCRATCH_F32(ffn_shared_mid, Q36_N_FF_SHARED);
        Q36_GPU_ALLOC_SCRATCH_F32(ffn_shared_out, Q36_N_EMBD);
        Q36_GPU_ALLOC_SCRATCH_F32(ffn_scalar, 1);
    }
    /* The fused attention path never touches the scores scratch; skipping it
     * saves ctx_size * n_head * prefill_cap floats (128 MiB at ctx 32k). */
    if (!q36_gpu_attn_fused_enabled())
        Q36_GPU_ALLOC_SCRATCH_F32(scores, (uint64_t)ctx_size * Q36_N_HEAD);
#endif
    rt->logits = q36_gpu_tensor_alloc((uint64_t)Q36_N_VOCAB * sizeof(float));
    rt->top2 = q36_gpu_tensor_alloc(2u * Q36_MTP_VERIFY_MAX * sizeof(int32_t));
    if (!rt->logits || !rt->top2) goto fail;
    if (enable_mtp) {
        rt->mtp_full.cap = kv_cap;
        rt->mtp_full.type_k = cache_type_k;
        rt->mtp_full.type_v = cache_type_v;
        rt->mtp_full.k_row_bytes = k_row_bytes;
        rt->mtp_full.v_row_bytes = v_row_bytes;
        if (!q36_vulkan_alloc_kv(&rt->mtp_full,kv_cap,autotomy ? ctx_size : 0)) goto fail;
        rt->spec_logits = q36_gpu_tensor_alloc((uint64_t)Q36_MTP_VERIFY_MAX * Q36_N_VOCAB * sizeof(float));
        if (!rt->spec_logits) goto fail;
        /* The dense FFN panel is dead until the MTP FFN replaces it. */
        rt->mtp_concat = Q36_MODEL_DENSE ?
            q36_gpu_tensor_view(rt->ffn_shared_gate, 0,
                (uint64_t)prefill_cap * Q36_N_EMBD * 2u * sizeof(float)) :
            q36_gpu_tensor_alloc((uint64_t)prefill_cap * Q36_N_EMBD * 2u * sizeof(float));
        if (!rt->mtp_concat) goto fail;
        uint64_t target_bytes = (uint64_t)(prefill_cap + 1u) * Q36_N_EMBD * sizeof(float);
        /* KV-only catchup leaves the dense up panel dead. Scalar verification
         * needs separate storage because each row overwrites that panel. */
        rt->mtp_target_h = Q36_MODEL_DENSE && !ssd_streaming &&
            target_bytes <= q36_gpu_tensor_bytes(rt->ffn_shared_up) &&
            q36_gpu_gdn_front_supported(Q36_N_EMBD, Q36_N_SSM_GROUP, Q36_N_SSM_DT_RANK) ?
            q36_gpu_tensor_view(rt->ffn_shared_up, 0, target_bytes) :
            q36_gpu_tensor_alloc(target_bytes);
        if (!rt->mtp_target_h) goto fail;
        Q36_GPU_ALLOC_MTP_F32(mtp_cur, Q36_N_EMBD);
        Q36_GPU_ALLOC_MTP_F32(mtp_logits, Q36_N_VOCAB);
    }
    for (uint32_t il = layer_start; il <= layer_end; il++) {
        if (q36_layer_is_full_attention(il)) {
            rt->full[il].cap = kv_cap;
            rt->full[il].type_k = cache_type_k;
            rt->full[il].type_v = cache_type_v;
            rt->full[il].k_row_bytes = k_row_bytes;
            rt->full[il].v_row_bytes = v_row_bytes;
            if (!q36_vulkan_alloc_kv(&rt->full[il],kv_cap,autotomy ? ctx_size : 0)) goto fail;
        } else {
            rt->recurrent[il].conv = q36_gpu_tensor_alloc(hist_rows * Q36_N_SSM_CONV_DIM * sizeof(float));
            rt->recurrent[il].state = q36_gpu_tensor_alloc(
                state_dim * (rt->recur_state_f16 ? sizeof(uint16_t) : sizeof(float)));
            if (!rt->recurrent[il].conv || !rt->recurrent[il].state) goto fail;
            if (enable_mtp) {
                rt->spec_recurrent[il].conv = q36_gpu_tensor_alloc(hist_rows * Q36_N_SSM_CONV_DIM * sizeof(float));
                rt->spec_recurrent[il].state = q36_gpu_tensor_alloc(
                    state_dim * (rt->recur_state_f16 ? sizeof(uint16_t) : sizeof(float)));
                rt->spec_inputs[il] = q36_gpu_tensor_alloc((uint64_t)Q36_MTP_VERIFY_MAX *
                    (Q36_N_SSM_CONV_DIM + 3u * Q36_N_SSM_INNER + 2u * Q36_N_SSM_DT_RANK) * sizeof(float));
                if (!rt->spec_recurrent[il].conv || !rt->spec_recurrent[il].state ||
                    !rt->spec_inputs[il]) goto fail;
            }
        }
    }
    if (!q36_vulkan_runtime_reset(rt)) goto fail;
#undef Q36_GPU_ALLOC_F32
#undef Q36_GPU_ALLOC_SCRATCH_F32
#undef Q36_GPU_ALLOC_U32
#undef Q36_GPU_ALLOC_MTP_F32
    return rt;
fail:
#undef Q36_GPU_ALLOC_F32
#undef Q36_GPU_ALLOC_SCRATCH_F32
#undef Q36_GPU_ALLOC_U32
#undef Q36_GPU_ALLOC_MTP_F32
    q36_vulkan_runtime_free(rt);
    return NULL;
}

static bool q36_vulkan_cache_reserve(q36_vulkan_full_attn_cache *c,
                                     uint32_t cap, uint32_t rows) {
    q36_gpu_tensor *k, *v;
    if (!c || rows > c->cap || cap <= c->cap) return false;
    k = q36_gpu_tensor_alloc_uninitialized((uint64_t)cap * c->k_row_bytes);
    v = q36_gpu_tensor_alloc_uninitialized((uint64_t)cap * c->v_row_bytes);
    if (!k || !v) goto fail;
    if (rows &&
        (!q36_gpu_tensor_copy(k, 0, c->k, 0, (uint64_t)rows * c->k_row_bytes) ||
         !q36_gpu_tensor_copy(v, 0, c->v, 0, (uint64_t)rows * c->v_row_bytes))) goto fail;
    if (!q36_gpu_synchronize()) goto fail;
    q36_gpu_tensor_free(c->k);
    q36_gpu_tensor_free(c->v);
    c->k = k;
    c->v = v;
    c->cap = cap;
    return true;
fail:
    q36_gpu_tensor_free(k);
    q36_gpu_tensor_free(v);
    return false;
}

static bool q36_vulkan_runtime_reserve_kv(q36_vulkan_runtime *rt,
                                          uint32_t need, uint32_t limit,
                                          uint32_t rows) {
    if (!rt || need > limit || rows > need) return false;
    for (uint32_t il = 0; il < Q36_N_LAYER; il++) {
        q36_vulkan_full_attn_cache *c;
        uint32_t cap;
        if (!q36_layer_is_full_attention(il)) continue;
        c = &rt->full[il];
        if (!c->cap) continue;
        if (need <= c->cap) continue;
        cap = q36_kv_next_cap(c->cap, need, limit);
        if (!cap || !q36_vulkan_cache_reserve(c, cap, rows)) return false;
    }
    if (rt->mtp_enabled && need > rt->mtp_full.cap) {
        uint32_t cap = q36_kv_next_cap(rt->mtp_full.cap, need, limit);
        if (!cap || !q36_vulkan_cache_reserve(&rt->mtp_full, cap, rows)) return false;
    }
    return true;
}
#endif

static bool q36_embed_token(const q36_engine *e, int token, float *out) {
    if (!e || !out || token < 0 || token >= (int)Q36_N_VOCAB) return false;
    return q36_tensor_row_to_float(&e->model, e->weights.token_embd, (uint64_t)token, out, Q36_N_EMBD);
}

/* Multi-section M-RoPE rotation, shared by the CPU reference and the Vulkan
 * scheduler (q36_vulkan_rope_heads): both engines must go through this one
 * compiled body, because a second copy of the rotation fuses differently
 * under -ffast-math and drifts by ulps. */
static void q36_apply_rope_axes(float *x, uint32_t head_dim,
                                uint32_t t, uint32_t h, uint32_t w) {
    const uint32_t n_rot = Q36_N_ROT;
    const uint32_t half = n_rot / 2u;
    const float base = 10000000.0f;
    const uint32_t sect_dims = Q36_ROPE_SECTIONS[0] + Q36_ROPE_SECTIONS[1] + Q36_ROPE_SECTIONS[2] + Q36_ROPE_SECTIONS[3];
    const float theta_scale = powf(base, -2.0f / (float)n_rot);
    float theta[4] = {(float)t, (float)h, (float)w, 0.0f};
    if (head_dim < n_rot) return;
    if (sect_dims == 0 || sect_dims > half) return;
    for (uint32_t pair = 0; pair < half; pair++) {
        uint32_t axis = 3;
        uint32_t sector = pair % sect_dims;
        if (sector % 3u == 1u && sector < 3u * Q36_ROPE_SECTIONS[1]) axis = 1;
        else if (sector % 3u == 2u && sector < 3u * Q36_ROPE_SECTIONS[2]) axis = 2;
        else if (sector % 3u == 0u && sector < 3u * Q36_ROPE_SECTIONS[0]) axis = 0;
        {
            float c = cosf(theta[axis]);
            float s = sinf(theta[axis]);
            float x0 = x[pair];
            float x1 = x[pair + half];
            x[pair] = fmaf(x0,c,-x1 * s);
            x[pair + half] = fmaf(x0,s,x1 * c);
        }
        for (uint32_t i = 0; i < 4; i++) theta[i] *= theta_scale;
    }
}

static void q36_apply_rope_one(float *x, uint32_t head_dim, uint32_t pos) {
    q36_apply_rope_axes(x, head_dim, pos, pos, pos);
}

static void q36_full_attn_cache_store(q36_full_attn_cache *cache, uint32_t pos, const float *k, const float *v) {
    uint8_t *dstk;
    uint8_t *dstv;
    if (!cache || pos >= cache->cap) return;
    dstk = cache->k + (uint64_t)pos * cache->k_row_bytes;
    dstv = cache->v + (uint64_t)pos * cache->v_row_bytes;
    if (cache->type_k == Q36_KV_CACHE_Q4_0)
        q36_quant_q4_0_key(k, dstk, Q36_N_HEAD_KV * Q36_N_HEAD_DIM);
    else
        q36_kv_cache_store_row(dstk, cache->type_k, k, Q36_N_HEAD_KV * Q36_N_HEAD_DIM);
    unsigned n = Q36_N_HEAD_KV * Q36_N_VALUE_DIM;
    if (cache->type_v != Q36_KV_CACHE_Q4_0)
        q36_kv_cache_store_row(dstv, cache->type_v, v, n);
    else if ((g_q36_shape.variant == Q36_VARIANT_MUSE && cache->type_k == Q36_KV_CACHE_Q8_0) ||
             (g_q36_shape.variant == Q36_VARIANT_27B && cache->type_k == Q36_KV_CACHE_Q4_0))
        q36_quant_q4_0_search(v, dstv, n);
    else if (g_q36_shape.variant == Q36_VARIANT_MUSE)
        q36_quant_q4_0_value(v, dstv, n);
    else if (g_q36_shape.variant == Q36_VARIANT_35B_A3B)
        q36_quant_q4_0_key(v, dstv, n);
    else
        q36_quant_q4_0_kv(v, dstv, n);
    if (cache->len <= pos) cache->len = pos + 1u;
}

static void q36_recurrent_conv_step(q36_recurrent_cache *cache, const float *cur, float *window) {
    uint32_t hist = Q36_N_SSM_CONV - 1u;
    for (uint32_t i = 0; i < hist; i++) {
        memcpy(window + (uint64_t)i * Q36_N_SSM_CONV_DIM,
               cache->conv + (uint64_t)i * Q36_N_SSM_CONV_DIM,
               (size_t)Q36_N_SSM_CONV_DIM * sizeof(float));
    }
    memcpy(window + (uint64_t)hist * Q36_N_SSM_CONV_DIM, cur, (size_t)Q36_N_SSM_CONV_DIM * sizeof(float));
    if (hist > 1u) {
        memmove(cache->conv,
                cache->conv + Q36_N_SSM_CONV_DIM,
                (size_t)(hist - 1u) * Q36_N_SSM_CONV_DIM * sizeof(float));
    }
    memcpy(cache->conv + (uint64_t)(hist - 1u) * Q36_N_SSM_CONV_DIM, cur, (size_t)Q36_N_SSM_CONV_DIM * sizeof(float));
}

static void q36_ssm_conv_apply(const float *window, const float *kernel, float *out) {
    for (uint32_t c = 0; c < Q36_N_SSM_CONV_DIM; c++) {
        float acc = 0.0f;
        for (uint32_t t = 0; t < Q36_N_SSM_CONV; t++) {
            acc += window[(uint64_t)t * Q36_N_SSM_CONV_DIM + c] * kernel[(uint64_t)c * Q36_N_SSM_CONV + t];
        }
        out[c] = acc;
    }
}


static void q36_delta_net_decode(float *state, const float *q, const float *k, const float *v,
                                 const float *g, const float *b, float *out) {
    for (uint32_t h = 0; h < Q36_N_SSM_DT_RANK; h++) {
        float *s = state + (uint64_t)h * Q36_N_SSM_STATE * Q36_N_SSM_STATE;
        const float *qh = q + (uint64_t)h * Q36_N_SSM_STATE;
        const float *kh = k + (uint64_t)h * Q36_N_SSM_STATE;
        const float *vh = v + (uint64_t)h * Q36_N_SSM_STATE;
        float decay = expf(g[h]);
        float beta = b[h];
        float sk[Q36_N_SSM_STATE];
        float d[Q36_N_SSM_STATE];
        for (uint32_t i = 0; i < Q36_N_SSM_STATE; i++) {
            for (uint32_t j = 0; j < Q36_N_SSM_STATE; j++) s[(uint64_t)i * Q36_N_SSM_STATE + j] *= decay;
        }
        for (uint32_t j = 0; j < Q36_N_SSM_STATE; j++) {
            sk[j] = q36_dot_f32_strided(s+j,Q36_N_SSM_STATE,kh,Q36_N_SSM_STATE);
            d[j] = (vh[j] - sk[j]) * beta;
        }
        for (uint32_t i = 0; i < Q36_N_SSM_STATE; i++) {
            float ki = kh[i];
            for (uint32_t j = 0; j < Q36_N_SSM_STATE; j++) {
                float *value = s + (uint64_t)i * Q36_N_SSM_STATE + j;
                *value = fmaf(ki,d[j],*value);
            }
        }
        float scale = 1.0f / sqrtf((float)Q36_N_SSM_STATE);
        for (uint32_t j = 0; j < Q36_N_SSM_STATE; j++) {
            float acc = q36_dot_f32_strided(s+j,Q36_N_SSM_STATE,qh,Q36_N_SSM_STATE);
            out[(uint64_t)h * Q36_N_SSM_STATE + j] = acc * scale;
        }
    }
}

static bool q36_forward_ffn(const q36_engine *e, const q36_layer_weights *l, const float *inp, float *out,
                            q36_cpu_runtime *rt) {
    float gate_logits[Q36_N_EXPERT];
    uint32_t top_idx[Q36_N_EXPERT_USED];
    float top_val[Q36_N_EXPERT_USED];
    float top_w[Q36_N_EXPERT_USED];
    uint8_t inpq[Q36_MAX_Q8_K_BYTES];
    const uint8_t *xq;
    q36_activation_quant_kind inpq_kind;
    float *gate = rt->work2;
    float *up = rt->work3;
    float *mid = rt->work4;
    float *rowbuf = rt->work5;
    float shared_gate;
    if (Q36_MODEL_DENSE) {
        inpq_kind = q36_activation_quant_kind_for_type(l->ffn_gate_shexp->type);
        if (!q36_quantize_activation_row(inpq_kind, inp, inpq, Q36_N_EMBD)) return false;
        xq = inpq_kind == Q36_ACTIVATION_QUANT_NONE ? NULL : inpq;
        if (!q36_tensor_matvec_pair_prequant(e,
                                             l->ffn_gate_shexp,
                                             l->ffn_up_shexp,
                                             inp, xq, gate, up, rowbuf,
                                             Q36_N_EMBD, Q36_N_FF_SHARED,
                                             1.0f, 1.0f)) {
            if (!q36_tensor_matvec_prequant(
                    e, l->ffn_gate_shexp, inp, xq, gate, rowbuf,
                    Q36_N_EMBD, Q36_N_FF_SHARED)) return false;
            /* Dynamic quants can give gate and up different activation formats. */
            if (q36_activation_quant_kind_for_type(l->ffn_up_shexp->type) != inpq_kind) {
                if (!q36_tensor_matvec(e, l->ffn_up_shexp, inp, up, rowbuf,
                                       Q36_N_EMBD, Q36_N_FF_SHARED)) return false;
            } else if (!q36_tensor_matvec_prequant(
                    e, l->ffn_up_shexp, inp, xq, up, rowbuf,
                    Q36_N_EMBD, Q36_N_FF_SHARED)) return false;
        }
        for (uint32_t j = 0; j < Q36_N_FF_SHARED; j++)
            mid[j] = q36_siluf(gate[j]) * up[j];
        return q36_tensor_matvec(e, l->ffn_down_shexp, mid, out, rowbuf,
                                 Q36_N_FF_SHARED, Q36_N_EMBD);
    }
    if (!q36_tensor_matvec(e, l->ffn_gate_inp, inp, gate_logits, rowbuf, Q36_N_EMBD, Q36_N_EXPERT)) return false;
    inpq_kind = q36_activation_quant_kind_for_type(l->ffn_gate_exps->type);
    if (!q36_quantize_activation_row(inpq_kind, inp, inpq, Q36_N_EMBD)) return false;
    xq = inpq_kind == Q36_ACTIVATION_QUANT_NONE ? NULL : inpq;
    q36_softmax_inplace(gate_logits, Q36_N_EXPERT);
    q36_topk_indices(gate_logits, Q36_N_EXPERT, Q36_N_EXPERT_USED, top_idx, top_val);
    {
        double sum = 0.0;
        for (uint32_t i = 0; i < Q36_N_EXPERT_USED; i++) sum += top_val[i];
        float denom = fmaxf((float)sum,6.103515625e-5f);
        for (uint32_t i = 0; i < Q36_N_EXPERT_USED; i++) top_w[i] = (top_val[i] / denom) * e->expert_weights_scale;
    }
    memset(out, 0, (size_t)Q36_N_EMBD * sizeof(float));
    for (uint32_t i = 0; i < Q36_N_EXPERT_USED; i++) {
        float gate_scale = q36_tensor_index_or(&e->model, l->ffn_gate_exps_scale, top_idx[i], 1.0f);
        float up_scale = q36_tensor_index_or(&e->model, l->ffn_up_exps_scale, top_idx[i], 1.0f);
        if (!q36_tensor_expert_matvec_pair_prequant(e,
                                                    l->ffn_gate_exps,
                                                    l->ffn_up_exps,
                                                    top_idx[i],
                                                    inp,
                                                    xq,
                                                    gate,
                                                    up,
                                                    rowbuf,
                                                    Q36_N_EMBD,
                                                    Q36_N_FF_EXP,
                                                    gate_scale,
                                                    up_scale)) {
            if (!q36_tensor_expert_matvec_prequant(e, l->ffn_gate_exps, top_idx[i], inp, xq,
                                                   gate, rowbuf, Q36_N_EMBD, Q36_N_FF_EXP)) {
                return false;
            }
            q36_scale_inplace(gate, Q36_N_FF_EXP, gate_scale);
            if (!q36_tensor_expert_matvec_prequant(e, l->ffn_up_exps, top_idx[i], inp, xq,
                                                   up, rowbuf, Q36_N_EMBD, Q36_N_FF_EXP)) {
                return false;
            }
            q36_scale_inplace(up, Q36_N_FF_EXP, up_scale);
        }
        for (uint32_t j = 0; j < Q36_N_FF_EXP; j++) mid[j] = q36_siluf(gate[j]) * up[j];
        if (!q36_tensor_expert_matvec(e, l->ffn_down_exps, top_idx[i], mid, gate, rowbuf, Q36_N_FF_EXP, Q36_N_EMBD)) return false;
        q36_scale_inplace(gate, Q36_N_EMBD,
                          q36_tensor_index_or(&e->model, l->ffn_down_exps_scale, top_idx[i], 1.0f));
        for (uint32_t j = 0; j < Q36_N_EMBD; j++) out[j] += gate[j] * top_w[i];
    }
    {
        float gate_scale = q36_tensor_scalar_or(&e->model, l->ffn_gate_shexp_scale, 1.0f);
        float up_scale = q36_tensor_scalar_or(&e->model, l->ffn_up_shexp_scale, 1.0f);
        q36_activation_quant_kind shared_kind = q36_activation_quant_kind_for_type(l->ffn_gate_shexp->type);
        if (shared_kind != inpq_kind) {
            if (!q36_quantize_activation_row(shared_kind, inp, inpq, Q36_N_EMBD)) return false;
            xq = shared_kind == Q36_ACTIVATION_QUANT_NONE ? NULL : inpq;
            inpq_kind = shared_kind;
        }
        if (!q36_tensor_matvec_pair_prequant(e,
                                             l->ffn_gate_shexp,
                                             l->ffn_up_shexp,
                                             inp,
                                             xq,
                                             gate,
                                             up,
                                             rowbuf,
                                             Q36_N_EMBD,
                                             Q36_N_FF_SHARED,
                                             gate_scale,
                                             up_scale)) {
            if (!q36_tensor_matvec_prequant(e, l->ffn_gate_shexp, inp, xq,
                                            gate, rowbuf, Q36_N_EMBD, Q36_N_FF_SHARED)) {
                return false;
            }
            q36_scale_inplace(gate, Q36_N_FF_SHARED, gate_scale);
            if (!q36_tensor_matvec_prequant(e, l->ffn_up_shexp, inp, xq,
                                            up, rowbuf, Q36_N_EMBD, Q36_N_FF_SHARED)) {
                return false;
            }
            q36_scale_inplace(up, Q36_N_FF_SHARED, up_scale);
        }
    }
    for (uint32_t j = 0; j < Q36_N_FF_SHARED; j++)
        mid[j] = q36_siluf(gate[j]) * up[j];
    if (!q36_tensor_matvec(e, l->ffn_down_shexp, mid, gate, rowbuf, Q36_N_FF_SHARED, Q36_N_EMBD)) return false;
    q36_scale_inplace(gate, Q36_N_EMBD,
                      q36_tensor_scalar_or(&e->model, l->ffn_down_shexp_scale, 1.0f));
    if (!q36_tensor_get_plain(&e->model, l->ffn_gate_inp_shexp, rowbuf, Q36_N_EMBD)) return false;
    up[0] = q36_dot_f32_strided(rowbuf,1,inp,Q36_N_EMBD);
    shared_gate = q36_sigmoidf(up[0]);
    for (uint32_t j = 0; j < Q36_N_EMBD; j++) out[j] += gate[j] * shared_gate;
    return true;
}

static float q36_kv_dot(const uint8_t *row, q36_kv_cache_type type,
                           const float *x, uint32_t n) {
    float sums[32] = {0}, lanes[8];
    for (uint32_t i = 0; i < n; i++)
        sums[i % 32] = fmaf(q36_kv_cache_at(row,type,i),x[i],sums[i % 32]);
    for (uint32_t i = 0; i < 8; i++)
        lanes[i] = (sums[i] + sums[i + 8]) + (sums[i + 16] + sums[i + 24]);
    return q36_sum8(lanes);
}

/* Normalize the probabilities before the V product. Scaling the final
 * weighted sum instead changes rounding at the next activation quantizer. */
/* H/sqrt(n) is its own inverse. Rotate Q with K, then undo the
 * value transform before applying a channel-dependent gate. */
static void q36_kv_wht(float *x, unsigned n, unsigned width) {
    float norm = 1.0f / sqrtf(width);
    for (unsigned base = 0; base < n; base += width) {
        for (unsigned step = 1; step < width; step *= 2) {
            for (unsigned off = base; off < base + width; off += 2*step) {
                for (unsigned i = off; i < off + step; i++) {
                    float a = x[i], b = x[i + step];
                    x[i] = a + b;
                    x[i + step] = a - b;
                }
            }
        }
        for (unsigned i = base; i < base + width; i++) x[i] *= norm;
    }
}

static void q36_full_attn_head(float *out, float *scores,
                                const q36_full_attn_cache *cache,
                                const float *q, const float *gate,
                                uint32_t h, uint32_t pos, const float *sinks, const int32_t *selected) {
    uint32_t kvh = h / (Q36_N_HEAD / Q36_N_HEAD_KV);
    uint32_t count = pos + 1 < cache->len ? pos + 1 : cache->len;
    uint32_t kbytes = q36_kv_cache_row_bytes(cache->type_k,Q36_N_HEAD_DIM);
    uint32_t vbytes = q36_kv_cache_row_bytes(cache->type_v,Q36_N_VALUE_DIM);
    float scale = 1.0f / sqrtf((float)Q36_N_HEAD_DIM);
    float max = sinks ? sinks[h] : -INFINITY;
    for (uint32_t t = 0; t < count; t++) {
        uint32_t row = selected ? (uint32_t)selected[t] : t;
        const uint8_t *k = cache->k + (uint64_t)row * cache->k_row_bytes + (uint64_t)kvh * kbytes;
        scores[t] = q36_kv_dot(k,cache->type_k,q,Q36_N_HEAD_DIM) * scale;
        if (scores[t] > max) max = scores[t];
    }
    double sum = 0;
    for (uint32_t t = 0; t < count; t += 8) {
        float lanes[8] = {0};
        for (uint32_t j = 0; j < 8 && t + j < count; j++)
            lanes[j] = scores[t + j] = q36_vector_expf(scores[t + j] - max);
        sum += q36_sum8(lanes);
    }
    if (sinks) sum += expf(sinks[h] - max);
    float inv = sum > 0 ? (float)(1.0 / sum) : 0;
    for (uint32_t t = 0; t < count; t++) scores[t] *= inv;
    for (uint32_t j = 0; j < Q36_N_VALUE_DIM; j++) {
        float sums[32] = {0}, lanes[8];
        for (uint32_t t = 0; t < count; t++) {
            uint32_t row = selected ? (uint32_t)selected[t] : t;
            const uint8_t *v = cache->v + (uint64_t)row * cache->v_row_bytes + (uint64_t)kvh * vbytes;
            sums[row % 32] = fmaf(q36_kv_cache_at(v,cache->type_v,j),scores[t],sums[row % 32]);
        }
        for (uint32_t i = 0; i < 8; i++)
            lanes[i] = (sums[i] + sums[i + 8]) + (sums[i + 16] + sums[i + 24]);
        out[j] = q36_sum8(lanes);
        if (gate) out[j] *= q36_sigmoidf(gate[j]);
    }
}

static bool q36_forward_full_attn(const q36_engine *e, const q36_layer_weights *l, uint32_t il, uint32_t pos,
                                  const float *inp, float *out, q36_cpu_runtime *rt) {
    float *qg = rt->work5;
    float *q = rt->work0;
    float *k = rt->work1;
    float *v = rt->work2;
    float *acc = rt->work3;
    float sinks[Q36_N_HEAD];
    q36_full_attn_cache *cache = &rt->full[il];
    bool have_sinks = false;
    if (!q36_tensor_matvec(e, l->attn_q, inp, qg, rt->work4, Q36_N_EMBD, Q36_N_HEAD * Q36_N_HEAD_DIM * 2u)) {
        fprintf(stderr, "q36: full_attn attn_q failed at layer=%u pos=%u\n", il, pos);
        return false;
    }
    q36_scale_inplace(qg, Q36_N_HEAD * Q36_N_HEAD_DIM * 2u,
                      q36_tensor_scalar_or(&e->model, l->attn_q_scale, 1.0f));
    if (!q36_tensor_matvec(e, l->attn_k, inp, k, rt->work4, Q36_N_EMBD, Q36_N_HEAD_KV * Q36_N_HEAD_DIM)) {
        fprintf(stderr, "q36: full_attn attn_k failed at layer=%u pos=%u\n", il, pos);
        return false;
    }
    q36_scale_inplace(k, Q36_N_HEAD_KV * Q36_N_HEAD_DIM,
                      q36_tensor_scalar_or(&e->model, l->attn_k_scale, 1.0f));
    if (!q36_tensor_matvec(e, l->attn_v, inp, v, rt->work4, Q36_N_EMBD, Q36_N_HEAD_KV * Q36_N_VALUE_DIM)) {
        fprintf(stderr, "q36: full_attn attn_v failed at layer=%u pos=%u\n", il, pos);
        return false;
    }
    q36_scale_inplace(v, Q36_N_HEAD_KV * Q36_N_VALUE_DIM,
                      q36_tensor_scalar_or(&e->model, l->attn_v_scale, 1.0f));
    for (uint32_t h = 0; h < Q36_N_HEAD; h++) {
        q36_ref_rms_norm(q + (uint64_t)h * Q36_N_HEAD_DIM,
                         qg + (uint64_t)h * Q36_N_HEAD_DIM * 2u,
                         (const float *)(e->model.map + l->attn_q_norm->abs_offset),
                         Q36_N_HEAD_DIM,
                         Q36_RMS_EPS);
        q36_apply_rope_one(q + (uint64_t)h * Q36_N_HEAD_DIM, Q36_N_HEAD_DIM, pos);
    }
    for (uint32_t h = 0; h < Q36_N_HEAD_KV; h++) {
        q36_ref_rms_norm(k + (uint64_t)h * Q36_N_HEAD_DIM,
                         k + (uint64_t)h * Q36_N_HEAD_DIM,
                         (const float *)(e->model.map + l->attn_k_norm->abs_offset),
                         Q36_N_HEAD_DIM,
                         Q36_RMS_EPS);
        q36_apply_rope_one(k + (uint64_t)h * Q36_N_HEAD_DIM, Q36_N_HEAD_DIM, pos);
    }
    if (l->attn_sinks) have_sinks = q36_tensor_get_plain(&e->model, l->attn_sinks, sinks, Q36_N_HEAD);
    q36_full_attn_cache_store(cache, pos, k, v);
    for (uint32_t h = 0; h < Q36_N_HEAD; h++)
        q36_full_attn_head(acc + (uint64_t)h * Q36_N_VALUE_DIM,rt->scores,cache,
                           q + (uint64_t)h * Q36_N_HEAD_DIM,
                           qg + (uint64_t)h * Q36_N_HEAD_DIM * 2u + Q36_N_HEAD_DIM,
                           h,pos,have_sinks ? sinks : NULL,NULL);
    if (!q36_tensor_matvec(e, l->attn_output, acc, out, rt->work4, Q36_N_SSM_INNER, Q36_N_EMBD)) {
        fprintf(stderr, "q36: full_attn attn_output failed at layer=%u pos=%u\n", il, pos);
        return false;
    }
    q36_scale_inplace(out, Q36_N_EMBD,
                      q36_tensor_scalar_or(&e->model, l->attn_output_scale, 1.0f));
    return true;
}

static bool q36_forward_recurrent(const q36_engine *e, const q36_layer_weights *l, uint32_t il,
                                  const float *inp, float *out, q36_cpu_runtime *rt) {
    q36_recurrent_cache *cache = &rt->recurrent[il];
    float *qkv = rt->work5;
    float *window = rt->work4;
    float *conv = rt->work3;
    float *z = rt->work2;
    float *beta = rt->work1;
    float *q = rt->work5;
    float *k = rt->work4;
    float *v = rt->work0;
    float *proj = rt->work3;
    float *gate = rt->work1 + Q36_N_SSM_DT_RANK;
    const float *kernel = (const float *)(e->model.map + l->ssm_conv1d->abs_offset);
    if (!q36_tensor_matvec(e, l->attn_qkv, inp, qkv, z, Q36_N_EMBD, Q36_N_SSM_CONV_DIM)) {
        fprintf(stderr, "q36: recurrent attn_qkv failed at layer=%u\n", il);
        return false;
    }
    q36_scale_inplace(qkv, Q36_N_SSM_CONV_DIM,
                      q36_tensor_scalar_or(&e->model, l->attn_qkv_scale, 1.0f));
    q36_recurrent_conv_step(cache, qkv, window);
    q36_ssm_conv_apply(window, kernel, conv);
    for (uint32_t i = 0; i < Q36_N_SSM_CONV_DIM; i++) conv[i] = q36_siluf(conv[i]);
    if (!q36_all_finite(conv, Q36_N_SSM_CONV_DIM)) {
        fprintf(stderr, "q36: recurrent conv non-finite at layer=%u\n", il);
        return false;
    }
    if (!q36_tensor_matvec(e, l->ssm_beta, inp, beta, z, Q36_N_EMBD, Q36_N_SSM_DT_RANK)) {
        fprintf(stderr, "q36: recurrent ssm_beta failed at layer=%u\n", il);
        return false;
    }
    q36_scale_inplace(beta, Q36_N_SSM_DT_RANK,
                      q36_tensor_scalar_or(&e->model, l->ssm_beta_scale, 1.0f));
    if (!q36_tensor_matvec(e, l->ssm_alpha, inp, gate, z, Q36_N_EMBD, Q36_N_SSM_DT_RANK)) {
        fprintf(stderr, "q36: recurrent ssm_alpha failed at layer=%u\n", il);
        return false;
    }
    q36_scale_inplace(gate, Q36_N_SSM_DT_RANK,
                      q36_tensor_scalar_or(&e->model, l->ssm_alpha_scale, 1.0f));
    if (!q36_tensor_matvec(e, l->attn_gate, inp, z, window, Q36_N_EMBD, Q36_N_SSM_INNER)) {
        fprintf(stderr, "q36: recurrent attn_gate failed at layer=%u\n", il);
        return false;
    }
    q36_scale_inplace(z, Q36_N_SSM_INNER,
                      q36_tensor_scalar_or(&e->model, l->attn_gate_scale, 1.0f));
    for (uint32_t h = 0; h < Q36_N_SSM_DT_RANK; h++) {
        uint32_t gh = h % Q36_N_SSM_GROUP;
        memcpy(q + (uint64_t)h * Q36_N_SSM_STATE,
               conv + (uint64_t)gh * Q36_N_SSM_STATE,
               (size_t)Q36_N_SSM_STATE * sizeof(float));
        memcpy(k + (uint64_t)h * Q36_N_SSM_STATE,
               conv + (uint64_t)Q36_N_SSM_QK + (uint64_t)gh * Q36_N_SSM_STATE,
               (size_t)Q36_N_SSM_STATE * sizeof(float));
    }
    memcpy(v, conv + (uint64_t)Q36_N_SSM_QK * 2u,
           (size_t)Q36_N_SSM_DT_RANK * Q36_N_SSM_STATE * sizeof(float));
    for (uint32_t h = 0; h < Q36_N_SSM_DT_RANK; h++) {
        q36_l2_norm(q + (uint64_t)h * Q36_N_SSM_STATE, Q36_N_SSM_STATE, Q36_RMS_EPS);
        q36_l2_norm(k + (uint64_t)h * Q36_N_SSM_STATE, Q36_N_SSM_STATE, Q36_RMS_EPS);
        beta[h] = q36_sigmoidf(beta[h]);
        gate[h] = q36_softplusf(gate[h] + ((const float *)(e->model.map + l->ssm_dt->abs_offset))[h]) * ((const float *)(e->model.map + l->ssm_a->abs_offset))[h];
    }
    if (!q36_all_finite(beta, Q36_N_SSM_DT_RANK)) {
        fprintf(stderr, "q36: recurrent beta non-finite at layer=%u\n", il);
        return false;
    }
    if (!q36_all_finite(gate, Q36_N_SSM_DT_RANK)) {
        fprintf(stderr, "q36: recurrent gate non-finite at layer=%u\n", il);
        return false;
    }
    q36_delta_net_decode(cache->state, q, k, v, gate, beta, proj);
    if (!q36_all_finite(proj, Q36_N_SSM_INNER)) {
        fprintf(stderr, "q36: recurrent delta decode non-finite at layer=%u\n", il);
        return false;
    }
    for (uint32_t h = 0; h < Q36_N_SSM_DT_RANK; h++) {
        q36_ref_rms_norm(proj + (uint64_t)h * Q36_N_SSM_STATE,
                         proj + (uint64_t)h * Q36_N_SSM_STATE,
                         (const float *)(e->model.map + l->ssm_norm->abs_offset),
                         Q36_N_SSM_STATE,
                         Q36_RMS_EPS);
    }
    for (uint32_t i = 0; i < Q36_N_SSM_INNER; i++) proj[i] *= q36_siluf(z[i]);
    if (!q36_all_finite(proj, Q36_N_SSM_INNER)) {
        fprintf(stderr, "q36: recurrent gated proj non-finite at layer=%u\n", il);
        return false;
    }
    if (!q36_tensor_matvec(e, l->ssm_out, proj, out, q, Q36_N_SSM_INNER, Q36_N_EMBD)) {
        fprintf(stderr, "q36: recurrent ssm_out failed at layer=%u\n", il);
        return false;
    }
    q36_scale_inplace(out, Q36_N_EMBD,
                      q36_tensor_scalar_or(&e->model, l->ssm_out_scale, 1.0f));
    return true;
}

typedef struct {
    float *q;
    const float *qg;
    const float *weight;
    uint32_t pos0;
} q36_full_attn_q_rows_ctx;

typedef struct {
    float *k;
    const float *weight;
    uint32_t pos0;
} q36_full_attn_k_rows_ctx;

typedef struct {
    float *out;
    const float *q;
    const float *qg;
    const q36_full_attn_cache *cache;
    const float *sinks;
    const int32_t *selected;
    uint32_t pos0;
} q36_full_attn_scores_ctx;

typedef struct {
    float *out;
    const q36_engine *e;
    const q36_layer_weights *l;
    const float *inp;
    float *gate_logits;
    const uint8_t *xq;
    uint32_t xq_row_bytes;
} q36_ffn_routed_batch_ctx;

typedef struct {
    float *out;
    const float *shared;
    const float *scalar;
} q36_ffn_combine_batch_ctx;

static void q36_full_attn_q_rows_worker(void *opaque, uint64_t row0, uint64_t row1) {
    q36_full_attn_q_rows_ctx *ctx = (q36_full_attn_q_rows_ctx *)opaque;
    for (uint64_t idx = row0; idx < row1; idx++) {
        uint32_t t = (uint32_t)(idx / Q36_N_HEAD);
        uint32_t h = (uint32_t)(idx % Q36_N_HEAD);
        const float *src = ctx->qg + (uint64_t)t * Q36_N_HEAD * Q36_N_HEAD_DIM * 2u + (uint64_t)h * Q36_N_HEAD_DIM * 2u;
        float *dst = ctx->q + (uint64_t)t * Q36_N_HEAD * Q36_N_HEAD_DIM + (uint64_t)h * Q36_N_HEAD_DIM;
        q36_ref_rms_norm(dst, src, ctx->weight, Q36_N_HEAD_DIM, Q36_RMS_EPS);
        q36_apply_rope_one(dst, Q36_N_HEAD_DIM, ctx->pos0 + t);
    }
}

static void q36_full_attn_k_rows_worker(void *opaque, uint64_t row0, uint64_t row1) {
    q36_full_attn_k_rows_ctx *ctx = (q36_full_attn_k_rows_ctx *)opaque;
    for (uint64_t idx = row0; idx < row1; idx++) {
        uint32_t t = (uint32_t)(idx / Q36_N_HEAD_KV);
        uint32_t h = (uint32_t)(idx % Q36_N_HEAD_KV);
        float *dst = ctx->k + (uint64_t)t * Q36_N_HEAD_KV * Q36_N_HEAD_DIM + (uint64_t)h * Q36_N_HEAD_DIM;
        q36_ref_rms_norm(dst, dst, ctx->weight, Q36_N_HEAD_DIM, Q36_RMS_EPS);
        q36_apply_rope_one(dst, Q36_N_HEAD_DIM, ctx->pos0 + t);
    }
}

static void q36_full_attn_scores_worker(void *opaque, uint64_t row0, uint64_t row1) {
    q36_full_attn_scores_ctx *ctx = (q36_full_attn_scores_ctx *)opaque;
    float *scores = xmalloc((size_t)ctx->cache->len * sizeof(float));
    for (uint64_t idx = row0; idx < row1; idx++) {
        uint32_t t = (uint32_t)(idx / Q36_N_HEAD);
        uint32_t h = (uint32_t)(idx % Q36_N_HEAD);
        q36_full_attn_head(ctx->out + idx * Q36_N_VALUE_DIM,scores,ctx->cache,
                           ctx->q + ((uint64_t)t * Q36_N_HEAD + h) * Q36_N_HEAD_DIM,
                           ctx->qg + ((uint64_t)t * Q36_N_HEAD + h) * Q36_N_HEAD_DIM * 2u + Q36_N_HEAD_DIM,
                           h,ctx->pos0 + t,ctx->sinks,ctx->selected);
    }
    free(scores);
}

static void q36_ffn_routed_batch_worker(void *opaque, uint64_t row0, uint64_t row1) {
    q36_ffn_routed_batch_ctx *ctx = (q36_ffn_routed_batch_ctx *)opaque;
    for (uint64_t t = row0; t < row1; t++) {
        float top_val[Q36_N_EXPERT_USED];
        float top_w[Q36_N_EXPERT_USED];
        uint32_t top_idx[Q36_N_EXPERT_USED];
        float gate[Q36_N_FF_EXP];
        float up[Q36_N_FF_EXP];
        float mid[Q36_N_FF_EXP];
        float down[Q36_N_EMBD];
        float rowbuf[Q36_N_SSM_INNER];
        float *logits = ctx->gate_logits + t * Q36_N_EXPERT;
        float *out = ctx->out + t * Q36_N_EMBD;
        const float *inp = ctx->inp + t * Q36_N_EMBD;
        const uint8_t *inpq = ctx->xq ? ctx->xq + (uint64_t)t * ctx->xq_row_bytes : NULL;
        q36_softmax_inplace(logits, Q36_N_EXPERT);
        q36_topk_indices(logits, Q36_N_EXPERT, Q36_N_EXPERT_USED, top_idx, top_val);
        {
            double sum = 0.0;
            for (uint32_t i = 0; i < Q36_N_EXPERT_USED; i++) sum += top_val[i];
            float denom = fmaxf((float)sum,6.103515625e-5f);
            for (uint32_t i = 0; i < Q36_N_EXPERT_USED; i++) top_w[i] = (top_val[i] / denom) * ctx->e->expert_weights_scale;
        }
        memset(out, 0, (size_t)Q36_N_EMBD * sizeof(float));
        for (uint32_t i = 0; i < Q36_N_EXPERT_USED; i++) {
            float gate_scale = q36_tensor_index_or(&ctx->e->model, ctx->l->ffn_gate_exps_scale, top_idx[i], 1.0f);
            float up_scale = q36_tensor_index_or(&ctx->e->model, ctx->l->ffn_up_exps_scale, top_idx[i], 1.0f);
            if (!q36_tensor_expert_matvec_pair_prequant(ctx->e,
                                                        ctx->l->ffn_gate_exps,
                                                        ctx->l->ffn_up_exps,
                                                        top_idx[i],
                                                        inp,
                                                        inpq,
                                                        gate,
                                                        up,
                                                        rowbuf,
                                                        Q36_N_EMBD,
                                                        Q36_N_FF_EXP,
                                                        gate_scale,
                                                        up_scale)) {
                if (!q36_tensor_expert_matvec_prequant(ctx->e, ctx->l->ffn_gate_exps, top_idx[i], inp, inpq,
                                                       gate, rowbuf, Q36_N_EMBD, Q36_N_FF_EXP)) {
                    continue;
                }
                q36_scale_inplace(gate, Q36_N_FF_EXP, gate_scale);
                if (!q36_tensor_expert_matvec_prequant(ctx->e, ctx->l->ffn_up_exps, top_idx[i], inp, inpq,
                                                       up, rowbuf, Q36_N_EMBD, Q36_N_FF_EXP)) {
                    continue;
                }
                q36_scale_inplace(up, Q36_N_FF_EXP, up_scale);
            }
            for (uint32_t j = 0; j < Q36_N_FF_EXP; j++) mid[j] = q36_siluf(gate[j]) * up[j];
            if (!q36_tensor_expert_matvec(ctx->e, ctx->l->ffn_down_exps, top_idx[i], mid, down, rowbuf, Q36_N_FF_EXP, Q36_N_EMBD)) continue;
            q36_scale_inplace(down, Q36_N_EMBD,
                              q36_tensor_index_or(&ctx->e->model, ctx->l->ffn_down_exps_scale, top_idx[i], 1.0f));
            for (uint32_t j = 0; j < Q36_N_EMBD; j++) out[j] += down[j] * top_w[i];
        }
    }
}

static void q36_ffn_combine_batch_worker(void *opaque, uint64_t row0, uint64_t row1) {
    q36_ffn_combine_batch_ctx *ctx = (q36_ffn_combine_batch_ctx *)opaque;
    for (uint64_t t = row0; t < row1; t++) {
        float g = q36_sigmoidf(ctx->scalar[t]);
        float *out = ctx->out + t * Q36_N_EMBD;
        const float *shared = ctx->shared + t * Q36_N_EMBD;
        for (uint32_t j = 0; j < Q36_N_EMBD; j++) out[j] += shared[j] * g;
    }
}

static bool q36_forward_ffn_batch(const q36_engine *e,
                                  const q36_layer_weights *l,
                                  const float *inp,
                                  float *out,
                                  uint32_t n_tok,
                                  q36_cpu_runtime *rt) {
    q36_ffn_routed_batch_ctx routed_ctx;
    q36_ffn_combine_batch_ctx combine_ctx;
    const float *shared_gate_inp;
    const uint8_t *gate_inp_xq = NULL;
    q36_activation_quant_kind inpq_kind;
    if (Q36_MODEL_DENSE) {
        inpq_kind = q36_activation_quant_kind_for_type(l->ffn_gate_shexp->type);
        if (!q36_quantize_activation_batch(inpq_kind, inp, rt->batch_xq,
                                           n_tok, Q36_N_EMBD, e->n_threads)) return false;
        gate_inp_xq = inpq_kind == Q36_ACTIVATION_QUANT_NONE ? NULL : rt->batch_xq;
        if (!q36_tensor_matmul_pair_batch_prequant(
                e, l->ffn_gate_shexp, l->ffn_up_shexp,
                inp, gate_inp_xq,
                rt->batch_ffn_shared_gate, rt->batch_ffn_shared_up,
                n_tok, Q36_N_EMBD, Q36_N_FF_SHARED, 1.0f, 1.0f)) {
            if (!q36_tensor_matmul_batch_prequant(
                    e, l->ffn_gate_shexp, inp, gate_inp_xq,
                    rt->batch_ffn_shared_gate, n_tok,
                    Q36_N_EMBD, Q36_N_FF_SHARED, 1.0f)) return false;
            q36_activation_quant_kind up_kind = q36_activation_quant_kind_for_type(l->ffn_up_shexp->type);
            if (up_kind != inpq_kind && !q36_quantize_activation_batch(
                    up_kind, inp, rt->batch_xq, n_tok, Q36_N_EMBD, e->n_threads)) return false;
            if (!q36_tensor_matmul_batch_prequant(
                    e, l->ffn_up_shexp, inp, up_kind == Q36_ACTIVATION_QUANT_NONE ? NULL : rt->batch_xq,
                    rt->batch_ffn_shared_up, n_tok,
                    Q36_N_EMBD, Q36_N_FF_SHARED, 1.0f)) return false;
        }
        q36_swiglu_rows(rt->batch_ffn_shared_mid,
                        rt->batch_ffn_shared_gate,
                        rt->batch_ffn_shared_up,
                        n_tok, Q36_N_FF_SHARED, e->n_threads);
        if (!q36_quantize_activation_batch_for_type(
                l->ffn_down_shexp->type, rt->batch_ffn_shared_mid,
                rt->batch_xq, n_tok, Q36_N_FF_SHARED, e->n_threads)) {
            return false;
        }
        return q36_tensor_matmul_batch_prequant(
                e, l->ffn_down_shexp, rt->batch_ffn_shared_mid,
                rt->batch_xq, out, n_tok,
                Q36_N_FF_SHARED, Q36_N_EMBD, 1.0f);
    }
    inpq_kind = q36_activation_quant_kind_for_type(l->ffn_gate_inp->type);
    if (inpq_kind != Q36_ACTIVATION_QUANT_NONE) {
        if (!q36_quantize_activation_batch(inpq_kind, inp, rt->batch_xq, n_tok, Q36_N_EMBD, e->n_threads)) return false;
        gate_inp_xq = rt->batch_xq;
    }
    if (!q36_tensor_matmul_batch_prequant(e, l->ffn_gate_inp, inp, gate_inp_xq,
                                          rt->batch_ffn_gate_logits,
                                          n_tok, Q36_N_EMBD, Q36_N_EXPERT, 1.0f)) return false;
    routed_ctx.out = out;
    routed_ctx.e = e;
    routed_ctx.l = l;
    routed_ctx.inp = inp;
    routed_ctx.gate_logits = rt->batch_ffn_gate_logits;
    inpq_kind = q36_activation_quant_kind_for_type(l->ffn_gate_exps->type);
    if (!q36_quantize_activation_batch(inpq_kind, inp, rt->batch_xq, n_tok, Q36_N_EMBD, e->n_threads)) return false;
    routed_ctx.xq = inpq_kind == Q36_ACTIVATION_QUANT_NONE ? NULL : rt->batch_xq;
    routed_ctx.xq_row_bytes = q36_activation_quant_row_bytes(inpq_kind, Q36_N_EMBD);
    q36_parallel_for_rows(n_tok, 2, e->n_threads, q36_ffn_routed_batch_worker, &routed_ctx);

    {
        float gate_scale = q36_tensor_scalar_or(&e->model, l->ffn_gate_shexp_scale, 1.0f);
        float up_scale = q36_tensor_scalar_or(&e->model, l->ffn_up_shexp_scale, 1.0f);
        q36_activation_quant_kind shared_kind = q36_activation_quant_kind_for_type(l->ffn_gate_shexp->type);
        if (shared_kind != inpq_kind) {
            if (!q36_quantize_activation_batch(shared_kind, inp, rt->batch_xq, n_tok, Q36_N_EMBD, e->n_threads)) return false;
            inpq_kind = shared_kind;
        }
        if (!q36_tensor_matmul_pair_batch_prequant(e,
                                                   l->ffn_gate_shexp,
                                                   l->ffn_up_shexp,
                                                   inp,
                                                   rt->batch_xq,
                                                   rt->batch_ffn_shared_gate,
                                                   rt->batch_ffn_shared_up,
                                                   n_tok,
                                                   Q36_N_EMBD,
                                                   Q36_N_FF_SHARED,
                                                   gate_scale,
                                                   up_scale)) {
            if (!q36_tensor_matmul_batch_prequant(e, l->ffn_gate_shexp, inp, rt->batch_xq,
                                                  rt->batch_ffn_shared_gate,
                                                  n_tok, Q36_N_EMBD, Q36_N_FF_SHARED,
                                                  gate_scale)) {
                return false;
            }
            if (!q36_tensor_matmul_batch_prequant(e, l->ffn_up_shexp, inp, rt->batch_xq,
                                                  rt->batch_ffn_shared_up,
                                                  n_tok, Q36_N_EMBD, Q36_N_FF_SHARED,
                                                  up_scale)) {
                return false;
            }
        }
    }
    q36_swiglu_rows(rt->batch_ffn_shared_mid,
                    rt->batch_ffn_shared_gate,
                    rt->batch_ffn_shared_up,
                    n_tok,
                    Q36_N_FF_SHARED,
                    e->n_threads);

    if (!q36_quantize_activation_batch_for_type(l->ffn_down_shexp->type, rt->batch_ffn_shared_mid,
                                               rt->batch_xq, n_tok, Q36_N_FF_SHARED, e->n_threads)) {
        return false;
    }
    if (!q36_tensor_matmul_batch_prequant(e, l->ffn_down_shexp, rt->batch_ffn_shared_mid, rt->batch_xq,
                                          rt->batch_ffn_shared_out,
                                          n_tok, Q36_N_FF_SHARED, Q36_N_EMBD,
                                          q36_tensor_scalar_or(&e->model, l->ffn_down_shexp_scale, 1.0f))) {
        return false;
    }

    shared_gate_inp = (const float *)(e->model.map + l->ffn_gate_inp_shexp->abs_offset);
    q36_tensor_vector_dot_batch(rt->batch_ffn_scalar, shared_gate_inp, inp, n_tok, Q36_N_EMBD, e->n_threads);
    combine_ctx.out = out;
    combine_ctx.shared = rt->batch_ffn_shared_out;
    combine_ctx.scalar = rt->batch_ffn_scalar;
    q36_parallel_for_rows(n_tok, 2, e->n_threads, q36_ffn_combine_batch_worker, &combine_ctx);
    return true;
}

static bool q36_forward_full_attn_batch(const q36_engine *e,
                                        const q36_layer_weights *l,
                                        uint32_t il,
                                        uint32_t pos0,
                                        const float *inp,
                                        float *out,
                                        uint32_t n_tok,
                                        q36_cpu_runtime *rt) {
    q36_full_attn_q_rows_ctx qctx;
    q36_full_attn_k_rows_ctx kctx;
    q36_full_attn_scores_ctx sctx;
    q36_full_attn_cache *cache = &rt->full[il];
    float sinks[Q36_N_HEAD];
    bool have_sinks = false;
    q36_activation_quant_kind xq_kind = q36_activation_quant_kind_for_type(l->attn_q->type);
    if (!q36_quantize_activation_batch(xq_kind, inp, rt->batch_xq, n_tok, Q36_N_EMBD, e->n_threads)) return false;
    if (!q36_tensor_matmul_batch_prequant(e, l->attn_q, inp, rt->batch_xq,
                                          rt->batch_qg,
                                          n_tok, Q36_N_EMBD, Q36_N_HEAD * Q36_N_HEAD_DIM * 2u,
                                          q36_tensor_scalar_or(&e->model, l->attn_q_scale, 1.0f))) {
        return false;
    }
    if (q36_activation_quant_kind_for_type(l->attn_k->type) != xq_kind) {
        xq_kind = q36_activation_quant_kind_for_type(l->attn_k->type);
        if (!q36_quantize_activation_batch(xq_kind, inp, rt->batch_xq, n_tok, Q36_N_EMBD, e->n_threads)) return false;
    }
    if (!q36_tensor_matmul_batch_prequant(e, l->attn_k, inp, rt->batch_xq,
                                          rt->batch_k,
                                          n_tok, Q36_N_EMBD, Q36_N_HEAD_KV * Q36_N_HEAD_DIM,
                                          q36_tensor_scalar_or(&e->model, l->attn_k_scale, 1.0f))) {
        return false;
    }
    if (q36_activation_quant_kind_for_type(l->attn_v->type) != xq_kind) {
        xq_kind = q36_activation_quant_kind_for_type(l->attn_v->type);
        if (!q36_quantize_activation_batch(xq_kind, inp, rt->batch_xq, n_tok, Q36_N_EMBD, e->n_threads)) return false;
    }
    if (!q36_tensor_matmul_batch_prequant(e, l->attn_v, inp, rt->batch_xq,
                                          rt->batch_v,
                                          n_tok, Q36_N_EMBD, Q36_N_HEAD_KV * Q36_N_VALUE_DIM,
                                          q36_tensor_scalar_or(&e->model, l->attn_v_scale, 1.0f))) {
        return false;
    }
    qctx.q = rt->batch_q;
    qctx.qg = rt->batch_qg;
    qctx.weight = (const float *)(e->model.map + l->attn_q_norm->abs_offset);
    qctx.pos0 = pos0;
    q36_parallel_for_rows((uint64_t)n_tok * Q36_N_HEAD, 1, e->n_threads, q36_full_attn_q_rows_worker, &qctx);
    kctx.k = rt->batch_k;
    kctx.weight = (const float *)(e->model.map + l->attn_k_norm->abs_offset);
    kctx.pos0 = pos0;
    q36_parallel_for_rows((uint64_t)n_tok * Q36_N_HEAD_KV, 1, e->n_threads, q36_full_attn_k_rows_worker, &kctx);
    if (l->attn_sinks) have_sinks = q36_tensor_get_plain(&e->model, l->attn_sinks, sinks, Q36_N_HEAD);
    for (uint32_t t = 0; t < n_tok; t++) {
        q36_full_attn_cache_store(cache,
                                  pos0 + t,
                                  rt->batch_k + (uint64_t)t * Q36_N_HEAD_KV * Q36_N_HEAD_DIM,
                                  rt->batch_v + (uint64_t)t * Q36_N_HEAD_KV * Q36_N_VALUE_DIM);
    }
    sctx.out = rt->batch_attn_out;
    sctx.q = rt->batch_q;
    sctx.qg = rt->batch_qg;
    sctx.cache = cache;
    sctx.sinks = have_sinks ? sinks : NULL;
    sctx.selected = NULL;
    sctx.pos0 = pos0;
    q36_parallel_for_rows((uint64_t)n_tok * Q36_N_HEAD, 1, e->n_threads, q36_full_attn_scores_worker, &sctx);
    if (!q36_quantize_activation_batch_for_type(l->attn_output->type, rt->batch_attn_out,
                                               rt->batch_xq, n_tok, Q36_N_SSM_INNER, e->n_threads)) {
        return false;
    }
    if (!q36_tensor_matmul_batch_prequant(e, l->attn_output, rt->batch_attn_out, rt->batch_xq,
                                          out,
                                          n_tok, Q36_N_SSM_INNER, Q36_N_EMBD,
                                          q36_tensor_scalar_or(&e->model, l->attn_output_scale, 1.0f))) {
        return false;
    }
    return true;
}

static bool q36_forward_recurrent_batch(const q36_engine *e,
                                        const q36_layer_weights *l,
                                        uint32_t il,
                                        const float *inp,
                                        float *out,
                                        uint32_t n_tok,
                                        q36_cpu_runtime *rt) {
    q36_recurrent_cache *cache = &rt->recurrent[il];
    const float *kernel = (const float *)(e->model.map + l->ssm_conv1d->abs_offset);
    const float *dt_bias = (const float *)(e->model.map + l->ssm_dt->abs_offset);
    const float *a = (const float *)(e->model.map + l->ssm_a->abs_offset);
    const float *ssm_norm = (const float *)(e->model.map + l->ssm_norm->abs_offset);
    q36_activation_quant_kind xq_kind = q36_activation_quant_kind_for_type(l->attn_qkv->type);
    if (!q36_quantize_activation_batch(xq_kind, inp, rt->batch_xq, n_tok, Q36_N_EMBD, e->n_threads)) return false;
    if (!q36_tensor_matmul_batch_prequant(e, l->attn_qkv, inp, rt->batch_xq,
                                          rt->batch_recur_qkv,
                                          n_tok, Q36_N_EMBD, Q36_N_SSM_CONV_DIM,
                                          q36_tensor_scalar_or(&e->model, l->attn_qkv_scale, 1.0f))) {
        return false;
    }
    if (q36_activation_quant_kind_for_type(l->attn_gate->type) != xq_kind) {
        xq_kind = q36_activation_quant_kind_for_type(l->attn_gate->type);
        if (!q36_quantize_activation_batch(xq_kind, inp, rt->batch_xq, n_tok, Q36_N_EMBD, e->n_threads)) return false;
    }
    if (!q36_tensor_matmul_batch_prequant(e, l->attn_gate, inp, rt->batch_xq,
                                          rt->batch_recur_z,
                                          n_tok, Q36_N_EMBD, Q36_N_SSM_INNER,
                                          q36_tensor_scalar_or(&e->model, l->attn_gate_scale, 1.0f))) {
        return false;
    }
    if (q36_activation_quant_kind_for_type(l->ssm_beta->type) != xq_kind) {
        xq_kind = q36_activation_quant_kind_for_type(l->ssm_beta->type);
        if (!q36_quantize_activation_batch(xq_kind, inp, rt->batch_xq, n_tok, Q36_N_EMBD, e->n_threads)) return false;
    }
    if (!q36_tensor_matmul_batch_prequant(e, l->ssm_beta, inp, rt->batch_xq,
                                          rt->batch_recur_beta,
                                          n_tok, Q36_N_EMBD, Q36_N_SSM_DT_RANK,
                                          q36_tensor_scalar_or(&e->model, l->ssm_beta_scale, 1.0f))) {
        return false;
    }
    if (q36_activation_quant_kind_for_type(l->ssm_alpha->type) != xq_kind) {
        xq_kind = q36_activation_quant_kind_for_type(l->ssm_alpha->type);
        if (!q36_quantize_activation_batch(xq_kind, inp, rt->batch_xq, n_tok, Q36_N_EMBD, e->n_threads)) return false;
    }
    if (!q36_tensor_matmul_batch_prequant(e, l->ssm_alpha, inp, rt->batch_xq,
                                          rt->batch_recur_alpha,
                                          n_tok, Q36_N_EMBD, Q36_N_SSM_DT_RANK,
                                          q36_tensor_scalar_or(&e->model, l->ssm_alpha_scale, 1.0f))) {
        return false;
    }
    for (uint32_t t = 0; t < n_tok; t++) {
        float *qkv = rt->batch_recur_qkv + (uint64_t)t * Q36_N_SSM_CONV_DIM;
        float *z = rt->batch_recur_z + (uint64_t)t * Q36_N_SSM_INNER;
        float *beta = rt->batch_recur_beta + (uint64_t)t * Q36_N_SSM_DT_RANK;
        float *gate = rt->batch_recur_alpha + (uint64_t)t * Q36_N_SSM_DT_RANK;
        float *window = rt->work4;
        float *conv = rt->work3;
        float *q = rt->work5;
        float *k = rt->work4;
        float *v = rt->work0;
        float *proj = rt->batch_recur_proj + (uint64_t)t * Q36_N_SSM_INNER;
        q36_recurrent_conv_step(cache, qkv, window);
        q36_ssm_conv_apply(window, kernel, conv);
        for (uint32_t i = 0; i < Q36_N_SSM_CONV_DIM; i++) conv[i] = q36_siluf(conv[i]);
        if (!q36_all_finite(conv, Q36_N_SSM_CONV_DIM)) return false;
        for (uint32_t h = 0; h < Q36_N_SSM_DT_RANK; h++) {
            uint32_t gh = h % Q36_N_SSM_GROUP;
            memcpy(q + (uint64_t)h * Q36_N_SSM_STATE,
                   conv + (uint64_t)gh * Q36_N_SSM_STATE,
                   (size_t)Q36_N_SSM_STATE * sizeof(float));
            memcpy(k + (uint64_t)h * Q36_N_SSM_STATE,
                   conv + (uint64_t)Q36_N_SSM_QK + (uint64_t)gh * Q36_N_SSM_STATE,
                   (size_t)Q36_N_SSM_STATE * sizeof(float));
        }
        memcpy(v, conv + (uint64_t)Q36_N_SSM_QK * 2u,
               (size_t)Q36_N_SSM_DT_RANK * Q36_N_SSM_STATE * sizeof(float));
        for (uint32_t h = 0; h < Q36_N_SSM_DT_RANK; h++) {
            q36_l2_norm(q + (uint64_t)h * Q36_N_SSM_STATE, Q36_N_SSM_STATE, Q36_RMS_EPS);
            q36_l2_norm(k + (uint64_t)h * Q36_N_SSM_STATE, Q36_N_SSM_STATE, Q36_RMS_EPS);
            beta[h] = q36_sigmoidf(beta[h]);
            gate[h] = q36_softplusf(gate[h] + dt_bias[h]) * a[h];
        }
        if (!q36_all_finite(beta, Q36_N_SSM_DT_RANK)) return false;
        if (!q36_all_finite(gate, Q36_N_SSM_DT_RANK)) return false;
        q36_delta_net_decode(cache->state, q, k, v, gate, beta, proj);
        if (!q36_all_finite(proj, Q36_N_SSM_INNER)) return false;
        for (uint32_t h = 0; h < Q36_N_SSM_DT_RANK; h++) {
            q36_ref_rms_norm(proj + (uint64_t)h * Q36_N_SSM_STATE,
                             proj + (uint64_t)h * Q36_N_SSM_STATE,
                             ssm_norm,
                             Q36_N_SSM_STATE,
                             Q36_RMS_EPS);
        }
        for (uint32_t i = 0; i < Q36_N_SSM_INNER; i++) proj[i] *= q36_siluf(z[i]);
        if (!q36_all_finite(proj, Q36_N_SSM_INNER)) return false;
    }
    if (!q36_quantize_activation_batch_for_type(l->ssm_out->type, rt->batch_recur_proj,
                                               rt->batch_xq, n_tok, Q36_N_SSM_INNER, e->n_threads)) {
        return false;
    }
    if (!q36_tensor_matmul_batch_prequant(e, l->ssm_out, rt->batch_recur_proj, rt->batch_xq,
                                          out,
                                          n_tok, Q36_N_SSM_INNER, Q36_N_EMBD,
                                          q36_tensor_scalar_or(&e->model, l->ssm_out_scale, 1.0f))) {
        return false;
    }
    return true;
}

static bool q36_forward_tokens_cpu(q36_session *s,
                                   const int *tokens,
                                   uint32_t n_tok,
                                   uint32_t pos0,
                                   bool compute_logits,
                                   const float *input_hidden, float *output_hidden) {
    q36_engine *e;
    q36_cpu_runtime *rt;
    if (!s || !s->runtime || !tokens || n_tok == 0) return false;
    e = s->engine;
    rt = (q36_cpu_runtime *)s->runtime;
    if (n_tok > rt->prefill_cap) return false;
    if (input_hidden) {
        memcpy(rt->batch_hidden, input_hidden, (size_t)n_tok * Q36_N_EMBD * sizeof(float));
    } else for (uint32_t t = 0; t < n_tok; t++) {
        if (!q36_embed_token(e, tokens[t], rt->batch_hidden + (uint64_t)t * Q36_N_EMBD)) {
            fprintf(stderr, "q36: embed failed for token=%d pos=%u\n", tokens[t], pos0 + t);
            return false;
        }
    }
    for (uint32_t il = e->layer_start; il <= e->layer_end; il++) {
        const q36_layer_weights *l = &e->weights.layer[il];
        if (!q36_dump_activation_cpu(s, Q36_DUMP_RESIDUAL_PRE, il, rt->batch_hidden)) return false;
        q36_rms_norm_rows(rt->batch_norm,
                          rt->batch_hidden,
                          (const float *)(e->model.map + l->attn_norm->abs_offset),
                          n_tok,
                          Q36_N_EMBD,
                          Q36_RMS_EPS,
                          e->n_threads);
        if (!q36_dump_activation_cpu(s, Q36_DUMP_ATTN_NORM, il, rt->batch_norm)) return false;
        if (l->kind == Q36_LAYER_FULL_ATTN) {
            if (!q36_forward_full_attn_batch(e, l, il, pos0, rt->batch_norm, rt->batch_next_hidden, n_tok, rt)) {
                fprintf(stderr, "q36: full attention block failed at pos=%u layer=%u\n", pos0, il);
                return false;
            }
        } else {
            if (!q36_forward_recurrent_batch(e, l, il, rt->batch_norm, rt->batch_next_hidden, n_tok, rt)) {
                fprintf(stderr, "q36: recurrent block failed at pos=%u layer=%u\n", pos0, il);
                return false;
            }
        }
        q36_directional_steering_project_rows(rt->batch_next_hidden,
                                               e->directional_steering_dirs,
                                               il,
                                               n_tok,
                                               s->directional_steering_attn_scale);
        if (!q36_dump_activation_cpu(s, Q36_DUMP_ATTN_OUT, il, rt->batch_next_hidden)) return false;
        if (!q36_all_finite(rt->batch_next_hidden, n_tok * Q36_N_EMBD)) {
            fprintf(stderr, "q36: non-finite attn output at pos=%u layer=%u kind=%s\n",
                    pos0, il, l->kind == Q36_LAYER_FULL_ATTN ? "full" : "recurrent");
            return false;
        }
        q36_add_rows(rt->batch_next_hidden,
                     rt->batch_next_hidden,
                     rt->batch_hidden,
                     n_tok,
                     Q36_N_EMBD,
                     e->n_threads);
        if (!q36_dump_activation_cpu(s, Q36_DUMP_RESIDUAL_ATTN, il, rt->batch_next_hidden)) return false;
        q36_rms_norm_rows(rt->batch_norm,
                          rt->batch_next_hidden,
                          (const float *)(e->model.map + l->post_attention_norm->abs_offset),
                          n_tok,
                          Q36_N_EMBD,
                          Q36_RMS_EPS,
                          e->n_threads);
        if (!q36_dump_activation_cpu(s, Q36_DUMP_FFN_NORM, il, rt->batch_norm)) return false;
        if (!q36_forward_ffn_batch(e, l, rt->batch_norm, rt->batch_hidden, n_tok, rt)) {
            fprintf(stderr, "q36: ffn block failed at pos=%u layer=%u\n", pos0, il);
            return false;
        }
        q36_directional_steering_project_rows(rt->batch_hidden,
                                               e->directional_steering_dirs,
                                               il,
                                               n_tok,
                                               s->directional_steering_ffn_scale);
        if (!q36_dump_activation_cpu(s, Q36_DUMP_FFN_OUT, il, rt->batch_hidden)) return false;
        if (!q36_all_finite(rt->batch_hidden, n_tok * Q36_N_EMBD)) {
            fprintf(stderr, "q36: non-finite ffn output at pos=%u layer=%u\n", pos0, il);
            return false;
        }
        q36_add_rows(rt->batch_hidden,
                     rt->batch_next_hidden,
                     rt->batch_hidden,
                     n_tok,
                     Q36_N_EMBD,
                     e->n_threads);
        if (!q36_dump_activation_cpu(s, Q36_DUMP_RESIDUAL_POST, il, rt->batch_hidden)) return false;
        if (!q36_all_finite(rt->batch_hidden, n_tok * Q36_N_EMBD)) {
            fprintf(stderr, "q36: non-finite hidden state at pos=%u layer=%u\n", pos0, il);
            return false;
        }
    }
    if (output_hidden) memcpy(output_hidden, rt->batch_hidden,
                              (size_t)n_tok * Q36_N_EMBD * sizeof(float));
    if (!compute_logits) return true;
    q36_rms_norm_rows(rt->batch_norm,
                      rt->batch_hidden,
                      (const float *)(e->model.map + e->weights.output_norm->abs_offset),
                      n_tok,
                      Q36_N_EMBD,
                      Q36_RMS_EPS,
                      e->n_threads);
    if (!q36_dump_activation_cpu(s, Q36_DUMP_OUTPUT_NORM, Q36_N_LAYER - 1u, rt->batch_norm)) return false;
    if (!q36_all_finite(rt->batch_norm, n_tok * Q36_N_EMBD)) {
        fprintf(stderr, "q36: non-finite output norm at pos=%u\n", pos0);
        return false;
    }
    if (compute_logits) {
        const float *last = rt->batch_norm + (uint64_t)(n_tok - 1u) * Q36_N_EMBD;
        if (!q36_tensor_matvec(e, e->weights.output, last, s->logits, rt->work1, Q36_N_EMBD, Q36_N_VOCAB)) {
            fprintf(stderr, "q36: output projection failed at pos=%u\n", pos0);
            return false;
        }
        q36_scale_inplace(s->logits, Q36_N_VOCAB,
                          q36_tensor_scalar_or(&e->model, e->weights.output_scale, 1.0f));
        if (!q36_all_finite(s->logits, Q36_N_VOCAB)) {
            fprintf(stderr, "q36: non-finite logits at pos=%u\n", pos0);
            return false;
        }
        s->logits_host_valid = true;
        s->gpu_top2_valid = false;
    }
    return true;
}

#ifndef Q36_NO_GPU
typedef struct {
    float *out;
    const float *shared;
    const float *scalar;
} q36_vulkan_ffn_tail_ctx;

static Q36_MAYBE_UNUSED void q36_vulkan_ffn_tail_rows(void *opaque, uint64_t row0, uint64_t row1) {
    q36_vulkan_ffn_tail_ctx *ctx = (q36_vulkan_ffn_tail_ctx *)opaque;

    for (uint64_t t = row0; t < row1; t++) {
        float g = q36_sigmoidf(ctx->scalar[t]);
        const float *st = ctx->shared + t * Q36_N_EMBD;
        float *ot = ctx->out + t * Q36_N_EMBD;
        for (uint32_t j = 0; j < Q36_N_EMBD; j++) ot[j] = fmaf(st[j], g, ot[j]);
    }
}

typedef struct {
    float *x;
    uint32_t n_head;
    uint32_t pos0;
    const uint32_t *positions;
} q36_vulkan_rope_ctx;

static void q36_vulkan_rope_rows(void *opaque, uint64_t row0, uint64_t row1) {
    q36_vulkan_rope_ctx *ctx = (q36_vulkan_rope_ctx *)opaque;

    for (uint64_t t = row0; t < row1; t++) {
        uint32_t pt = ctx->pos0 + (uint32_t)t;
        uint32_t ph = pt, pw = pt;
        if (ctx->positions) {
            pt = ctx->positions[t * 3u];
            ph = ctx->positions[t * 3u + 1u];
            pw = ctx->positions[t * 3u + 2u];
        }
        for (uint32_t h = 0; h < ctx->n_head; h++) {
            q36_apply_rope_axes(ctx->x + (t * ctx->n_head + h) * Q36_N_HEAD_DIM,
                                Q36_N_HEAD_DIM, pt, ph, pw);
        }
    }
}

#include "q36_ssd_route.inc"

static bool q36_forward_ffn_vulkan_model(q36_vulkan_runtime *rt,
                                         const q36_model *m,
                                         const q36_layer_weights *l,
                                         float expert_weights_scale,
                                         uint32_t il,
                                         uint32_t n_tok,
                                         const q36_gpu_tensor *inp,
                                         q36_gpu_tensor *out,
                                         bool session_batch,
                                         bool inp_q8_ready,
                                         q36_session *route_session) {
    q36_gpu_moe_weight gate;
    q36_gpu_moe_weight up;
    q36_gpu_moe_weight down;
    const float *shared;
    const float *scalar;
    float *outp;
    if (!rt || !m || !l || !inp || !out) return false;
    if (Q36_MODEL_DENSE) {
        if (!inp_q8_ready && !q36_gpu_quantize_q8_k_tensor(
                rt->inp_q8, inp, Q36_N_EMBD, n_tok)) {
            return false;
        }
        bool pair_projected = false;
#ifdef Q36_METAL
        const char *iq3_pair = getenv("Q36_METAL_IQ3_PAIR");
        if (n_tok == 1u && (!iq3_pair || iq3_pair[0] != '0') &&
            l->ffn_gate_shexp->type == Q36_TENSOR_IQ3_S &&
            l->ffn_up_shexp->type == Q36_TENSOR_IQ3_S) {
            pair_projected = q36_gpu_matmul_iq3_s_pair_tensor(
                rt->ffn_shared_gate, rt->ffn_shared_up,
                m->map, m->size,
                l->ffn_gate_shexp->abs_offset,
                l->ffn_up_shexp->abs_offset,
                Q36_N_EMBD, Q36_N_FF_SHARED, inp) != 0;
        } else if (n_tok == 1u && (!iq3_pair || iq3_pair[0] != '0') &&
                   l->ffn_gate_shexp->type == Q36_TENSOR_IQ3_XXS &&
                   l->ffn_up_shexp->type == Q36_TENSOR_IQ3_XXS) {
            pair_projected = q36_gpu_matmul_iq3_xxs_pair_tensor(
                rt->ffn_shared_gate, rt->ffn_shared_up,
                m->map, m->size,
                l->ffn_gate_shexp->abs_offset,
                l->ffn_up_shexp->abs_offset,
                Q36_N_EMBD, Q36_N_FF_SHARED, inp) != 0;
        }
#endif
        if (!pair_projected &&
            (!q36_gpu_tensor_matmul_q8_or_float_scaled(
                 m, l->ffn_gate_shexp, inp, rt->inp_q8,
                 rt->ffn_shared_gate, Q36_N_EMBD, Q36_N_FF_SHARED,
                 n_tok, 1.0f) ||
             !q36_gpu_tensor_matmul_q8_or_float_scaled(
                 m, l->ffn_up_shexp, inp, rt->inp_q8,
                 rt->ffn_shared_up, Q36_N_EMBD, Q36_N_FF_SHARED,
                 n_tok, 1.0f))) {
            return false;
        }
        bool fused_swiglu_q8 = false;
#ifndef Q36_METAL
        fused_swiglu_q8 = q36_gpu_swiglu_q8_k_tensor(
            rt->ffn_shared_mid, rt->inp_q8, rt->ffn_shared_gate,
            rt->ffn_shared_up, Q36_N_FF_SHARED, n_tok, 0.0f, 1.0f);
#endif
        if ((!fused_swiglu_q8 &&
             (!q36_gpu_swiglu_tensor(
                  rt->ffn_shared_mid, rt->ffn_shared_gate,
                  rt->ffn_shared_up, n_tok * Q36_N_FF_SHARED, 0.0f, 1.0f) ||
              !q36_gpu_quantize_q8_k_tensor(
                  rt->inp_q8, rt->ffn_shared_mid, Q36_N_FF_SHARED, n_tok))) ||
            !q36_gpu_tensor_matmul_q8_or_float_scaled(
                m, l->ffn_down_shexp, rt->ffn_shared_mid, rt->inp_q8,
                out, Q36_N_FF_SHARED, Q36_N_EMBD, n_tok, 1.0f)) {
            return false;
        }
        return true;
    }
    gate.offset = l->ffn_gate_exps->abs_offset;
    gate.type = l->ffn_gate_exps->type;
    gate.scales_offset = l->ffn_gate_exps_scale ? l->ffn_gate_exps_scale->abs_offset : 0;
    gate.has_scales = l->ffn_gate_exps_scale != NULL;
    up.offset = l->ffn_up_exps->abs_offset;
    up.type = l->ffn_up_exps->type;
    up.scales_offset = l->ffn_up_exps_scale ? l->ffn_up_exps_scale->abs_offset : 0;
    up.has_scales = l->ffn_up_exps_scale != NULL;
    down.offset = l->ffn_down_exps->abs_offset;
    down.type = l->ffn_down_exps->type;
    down.scales_offset = l->ffn_down_exps_scale ? l->ffn_down_exps_scale->abs_offset : 0;
    down.has_scales = l->ffn_down_exps_scale != NULL;
    /* The router and the shared-expert gate scalar run on the host from the
     * host-written norm, and the shared-expert gate/up dispatches record
     * before the routed pass so the routed block's one flush completes them
     * too. */
    if (!q36_gpu_tensor_matmul_scaled(
            m, l->ffn_gate_inp, inp, rt->ffn_gate_logits,
            Q36_N_EMBD, Q36_N_EXPERT, n_tok, 1.0f) ||
        !q36_gpu_router_topk_tensor(
            rt->ffn_selected, rt->ffn_weights, rt->ffn_gate_logits,
            Q36_N_EXPERT, Q36_N_EXPERT_USED, n_tok,
            expert_weights_scale) ||
        !q36_gpu_tensor_matmul_scaled(
            m, l->ffn_gate_inp_shexp, inp, rt->ffn_scalar,
            Q36_N_EMBD, 1, n_tok, 1.0f)) {
        return false;
    }
    /* Fast routed pass, decode and prefill: f32 activations straight into
     * the fused IQ2_XXS gate/up and Q2_K down kernels, expert schedule
     * built and consumed on GPU. When it runs, the q8_K input staging is
     * only needed for k-quant shared-expert projections, which this model
     * does not have. */
    if (route_session && n_tok == 1 && !session_batch && q36_route_enabled(route_session)) {
        if (getenv("Q36_SSD_ROUTE_PROFILE")) {
            const uint32_t *ids = q36_route_read(route_session,rt->ffn_selected,Q36_N_EXPERT_USED*4u);
            if (ids) q36_route_observe(route_session,il,ids,Q36_N_EXPERT_USED);
        }
        q36_route_prefetch(route_session,il,inp,rt->next_hidden);
    }
#ifndef Q36_METAL
    if (rt->autotomy && il<Q36_N_LAYER && (!route_session ||
        il>=route_session->engine->ssd_streaming_full_layers)) {
        if (!q36_gpu_autotomy_stage(il,rt->ffn_selected,NULL,n_tok,
                                  Q36_N_EXPERT_USED,Q36_N_EXPERT_USED)) return false;
    }
#endif
    bool routed_done =
        q36_gpu_moe_ffn_f32_tensor(out, m->map, m->size,
                                          &gate, &up, &down,
                                          rt->ffn_selected, rt->ffn_weights,
                                          il, Q36_N_EXPERT_USED, inp, n_tok,
                                          Q36_N_EMBD, Q36_N_FF_EXP, Q36_N_EMBD, Q36_N_EXPERT) != 0;
    if (routed_done && (n_tok == 1 || session_batch) &&
        l->ffn_gate_shexp->type == Q36_TENSOR_Q8_0 &&
        l->ffn_up_shexp->type == Q36_TENSOR_Q8_0 &&
        l->ffn_down_shexp->type == Q36_TENSOR_Q8_0) {
        const char *env = getenv("Q36_VK_SHARED_FFN_DECODE");
        if (!env || !env[0] || env[0] != '0') {
#ifndef Q36_METAL
            if (session_batch && n_tok > 1u && q36_gpu_shared_ffn_rows_tensor(
                    out, rt->ffn_shared_mid, inp, rt->ffn_scalar, m->map, m->size,
                    l->ffn_gate_shexp->abs_offset, l->ffn_up_shexp->abs_offset,
                    l->ffn_down_shexp->abs_offset,
                    Q36_N_EMBD, Q36_N_FF_SHARED, Q36_N_EMBD,
                    q36_tensor_scalar_or(m, l->ffn_gate_shexp_scale, 1.0f),
                    q36_tensor_scalar_or(m, l->ffn_up_shexp_scale, 1.0f),
                    q36_tensor_scalar_or(m, l->ffn_down_shexp_scale, 1.0f), n_tok)) return true;
#endif
            if (n_tok == 1 && q36_gpu_shared_ffn_decode_tensor(
                    out, rt->ffn_shared_mid, inp, rt->ffn_scalar,
                    m->map, m->size,
                    l->ffn_gate_shexp->abs_offset,
                    l->ffn_up_shexp->abs_offset,
                    l->ffn_down_shexp->abs_offset,
                    Q36_N_EMBD, Q36_N_FF_SHARED, Q36_N_EMBD,
                    q36_tensor_scalar_or(m, l->ffn_gate_shexp_scale, 1.0f),
                    q36_tensor_scalar_or(m, l->ffn_up_shexp_scale, 1.0f),
                    q36_tensor_scalar_or(m, l->ffn_down_shexp_scale, 1.0f))) {
                return true;
            }
            bool ok = true;
            for (uint32_t row = 0; session_batch && row < n_tok && ok; row++) {
                q36_gpu_tensor *row_out = q36_gpu_tensor_view(
                    out, (uint64_t)row * Q36_N_EMBD * sizeof(float),
                    (uint64_t)Q36_N_EMBD * sizeof(float));
                q36_gpu_tensor *row_mid = q36_gpu_tensor_view(
                    rt->ffn_shared_mid,
                    (uint64_t)row * Q36_N_FF_SHARED * sizeof(float),
                    (uint64_t)Q36_N_FF_SHARED * sizeof(float));
                q36_gpu_tensor *row_inp = q36_gpu_tensor_view(
                    inp, (uint64_t)row * Q36_N_EMBD * sizeof(float),
                    (uint64_t)Q36_N_EMBD * sizeof(float));
                q36_gpu_tensor *row_scalar = q36_gpu_tensor_view(
                    rt->ffn_scalar, (uint64_t)row * sizeof(float),
                    sizeof(float));
                ok = row_out && row_mid && row_inp && row_scalar &&
                    q36_gpu_shared_ffn_decode_tensor(
                        row_out, row_mid, row_inp, row_scalar,
                        m->map, m->size,
                        l->ffn_gate_shexp->abs_offset,
                        l->ffn_up_shexp->abs_offset,
                        l->ffn_down_shexp->abs_offset,
                        Q36_N_EMBD, Q36_N_FF_SHARED, Q36_N_EMBD,
                        q36_tensor_scalar_or(m, l->ffn_gate_shexp_scale, 1.0f),
                        q36_tensor_scalar_or(m, l->ffn_up_shexp_scale, 1.0f),
                        q36_tensor_scalar_or(m, l->ffn_down_shexp_scale, 1.0f));
                q36_gpu_tensor_free(row_scalar);
                q36_gpu_tensor_free(row_inp);
                q36_gpu_tensor_free(row_mid);
                q36_gpu_tensor_free(row_out);
            }
            if (session_batch && ok) return true;
        }
    }
    if ((!routed_done ||
         l->ffn_gate_shexp->type != Q36_TENSOR_Q8_0 ||
         l->ffn_up_shexp->type != Q36_TENSOR_Q8_0) &&
        !q36_gpu_quantize_q8_k_tensor(rt->inp_q8, inp, Q36_N_EMBD, n_tok)) {
        return false;
    }
    if (!q36_gpu_tensor_matmul_q8_or_float_scaled(m, l->ffn_gate_shexp, inp, rt->inp_q8, rt->ffn_shared_gate,
                                                  Q36_N_EMBD, Q36_N_FF_SHARED, n_tok,
                                                  q36_tensor_scalar_or(m, l->ffn_gate_shexp_scale, 1.0f))) {
        return false;
    }
    if (!q36_gpu_tensor_matmul_q8_or_float_scaled(m, l->ffn_up_shexp, inp, rt->inp_q8, rt->ffn_shared_up,
                                                  Q36_N_EMBD, Q36_N_FF_SHARED, n_tok,
                                                  q36_tensor_scalar_or(m, l->ffn_up_shexp_scale, 1.0f))) {
        return false;
    }
    if (!routed_done &&
        !q36_gpu_moe_ffn_q8_tensor(out, m->map, m->size,
                                   &gate, &up, &down,
                                   rt->ffn_selected, rt->ffn_weights,
                                   il, Q36_N_EXPERT_USED, rt->inp_q8, n_tok,
                                   Q36_N_EMBD, Q36_N_FF_EXP, Q36_N_EMBD, Q36_N_EXPERT)) {
        return false;
    }
    if (!q36_gpu_swiglu_tensor(rt->ffn_shared_mid, rt->ffn_shared_gate, rt->ffn_shared_up,
                               n_tok * Q36_N_FF_SHARED, 0.0f, 1.0f)) {
        return false;
    }
    if (!q36_gpu_tensor_matmul_scaled(m, l->ffn_down_shexp, rt->ffn_shared_mid, rt->ffn_shared_out,
                                      Q36_N_FF_SHARED, Q36_N_EMBD, n_tok,
                                      q36_tensor_scalar_or(m, l->ffn_down_shexp_scale, 1.0f))) {
        return false;
    }
    /* Shared-expert tail on the host: the CPU compiles "out += shared * g"
     * to one fma after the down projection's scale, so the fused rounding
     * must be reproduced with fmaf() on the unscaled-by-g down output. */
    (void)shared;
    (void)scalar;
    (void)outp;
    return q36_gpu_ffn_tail_tensor(out, rt->ffn_shared_out, rt->ffn_scalar, Q36_N_EMBD, n_tok) != 0;
}

static bool q36_forward_ffn_vulkan(q36_session *s,
                                   const q36_layer_weights *l,
                                   uint32_t il,
                                   uint32_t n_tok,
                                   const q36_gpu_tensor *inp,
                                   q36_gpu_tensor *out,
                                   bool inp_q8_ready) {
    q36_engine *e;
    if (!s) return false;
    e = s->engine;
    return q36_forward_ffn_vulkan_model((q36_vulkan_runtime *)s->runtime,
                                        &e->model,
                                        l,
                                        e->expert_weights_scale,
                                        il,
                                        n_tok,
                                        inp,
                                        out,
                                        ((q36_vulkan_runtime *)s->runtime)->spec_verifying,
                                        inp_q8_ready,s);
}

/* Token row t rotates at absolute position pos0 + t. Explicit positions
 * carry the vision layout; the host implementation remains a diagnostic. */
static bool q36_vulkan_rope_heads(q36_gpu_tensor *x, uint32_t n_head,
                                  uint32_t pos0, uint32_t n_tok,
                                  const uint32_t *positions) {
    const char *env = getenv("Q36_VK_GPU_ROPE");
    bool use_gpu = !env || !env[0] || env[0] != '0';
    if (positions)
        return q36_gpu_rope_qwen_mrope_rows_tensor(x, n_head,
                                                    positions, n_tok) != 0;
    if (!positions && use_gpu)
        return q36_gpu_rope_qwen_rows_tensor(x, n_head, pos0, n_tok) != 0;
    q36_vulkan_rope_ctx ctx;
    float *xp;
    uint64_t bytes = (uint64_t)n_tok * n_head * Q36_N_HEAD_DIM * sizeof(float);
    if (q36_gpu_tensor_bytes(x) < bytes) return false;
    xp = q36_gpu_tensor_contents_named(x, "submit_wait_host_rope");
    if (!xp) return false;
    ctx.x = xp;
    ctx.n_head = n_head;
    ctx.pos0 = pos0;
    ctx.positions = positions;
    if ((uint64_t)n_tok * n_head * Q36_N_HEAD_DIM >= 4096u) q36_gpu_parallel_for_rows(n_tok, 2, q36_vulkan_rope_rows, &ctx);
    else q36_vulkan_rope_rows(&ctx, 0, n_tok);
    return true;
}

static bool q36_vulkan_prepare_attn_heads(q36_gpu_tensor *dst,
                                          const q36_gpu_tensor *src,
                                          const q36_model *m,
                                          const q36_tensor *norm,
                                          uint32_t src_stride,
                                          uint32_t n_head,
                                          uint32_t pos0,
                                          uint32_t n_tok,
                                          const uint32_t *positions) {
    const char *env = getenv("Q36_VK_NORM_ROPE");
    bool fused = !env || !env[0] || env[0] != '0';
    if (!positions && fused) {
        return q36_gpu_rms_norm_rope_qwen_rows_tensor(dst, src,
                                                       m->map, m->size,
                                                       norm->abs_offset,
                                                       src_stride, n_head,
                                                       pos0, n_tok,
                                                       Q36_RMS_EPS) != 0;
    }
    if (dst != src && !q36_gpu_extract_full_attn_q_tensor(
            dst, src, n_head, Q36_N_HEAD_DIM, n_tok)) return false;
    if (!q36_gpu_rms_norm_weight_rows_tensor(dst, dst,
                                             m->map, m->size, norm->abs_offset,
                                             Q36_N_HEAD_DIM, n_tok * n_head,
                                             Q36_RMS_EPS)) {
        return false;
    }
    return q36_vulkan_rope_heads(dst, n_head, pos0, n_tok, positions);
}

static bool q36_forward_full_attn_vulkan_model(q36_vulkan_runtime *rt,
                                               const q36_model *m,
                                               const q36_layer_weights *l,
                                               q36_vulkan_full_attn_cache *cache,
                                               uint32_t il,
                                               uint32_t pos0,
                                               uint32_t rope_pos0,
                                               const uint32_t *positions,
                                               uint32_t n_tok,
                                               const q36_gpu_tensor *inp,
                                               q36_gpu_tensor *out,
                                               bool inp_q8_ready, bool cache_only) {
    if (!rt || !m || !l || !cache || !inp || !out) return false;
    if (!inp_q8_ready && ((!cache_only && l->attn_q->type != Q36_TENSOR_Q8_0) || l->attn_k->type != Q36_TENSOR_Q8_0 ||
         l->attn_v->type != Q36_TENSOR_Q8_0) &&
        !q36_gpu_quantize_q8_k_tensor(rt->inp_q8, inp, Q36_N_EMBD, n_tok)) {
        return false;
    }
    if (!cache_only && !q36_gpu_tensor_matmul_q8_or_float_scaled(m, l->attn_q, inp, rt->inp_q8, rt->attn_qg,
                                                  Q36_N_EMBD, Q36_N_HEAD * Q36_N_HEAD_DIM * 2u, n_tok,
                                                  q36_tensor_scalar_or(m, l->attn_q_scale, 1.0f))) {
        fprintf(stderr, "q36: full_attn attn_q failed at layer=%u pos=%u\n", il, pos0);
        return false;
    }
    if (!q36_gpu_tensor_matmul_q8_or_float_scaled(m, l->attn_k, inp, rt->inp_q8, rt->attn_k,
                                                  Q36_N_EMBD, Q36_N_HEAD_KV * Q36_N_HEAD_DIM, n_tok,
                                                  q36_tensor_scalar_or(m, l->attn_k_scale, 1.0f))) {
        fprintf(stderr, "q36: full_attn attn_k failed at layer=%u pos=%u\n", il, pos0);
        return false;
    }
    if (!q36_gpu_tensor_matmul_q8_or_float_scaled(m, l->attn_v, inp, rt->inp_q8, rt->attn_v,
                                                  Q36_N_EMBD, Q36_N_HEAD_KV * Q36_N_VALUE_DIM, n_tok,
                                                  q36_tensor_scalar_or(m, l->attn_v_scale, 1.0f))) {
        fprintf(stderr, "q36: full_attn attn_v failed at layer=%u pos=%u\n", il, pos0);
        return false;
    }
    if (!cache_only && !q36_vulkan_prepare_attn_heads(rt->attn_q, rt->attn_qg, m, l->attn_q_norm,
                                       Q36_N_HEAD_DIM * 2u, Q36_N_HEAD,
                                       rope_pos0, n_tok, positions)) return false;
    {
        const char *env = getenv("Q36_VK_NORM_ROPE_KV");
        bool fused_kv = !positions && rope_pos0 == pos0 &&
                        (!env || !env[0] || env[0] != '0') &&
                        cache->type_k == 0u && cache->type_v == 0u &&
                        cache->k_row_bytes == Q36_N_HEAD_KV * Q36_N_HEAD_DIM * sizeof(uint16_t) &&
                        cache->v_row_bytes == Q36_N_HEAD_KV * Q36_N_VALUE_DIM * sizeof(uint16_t);
        if (fused_kv) {
            if (!q36_gpu_rms_norm_rope_qwen_kv_store_tensor(
                    cache->k, cache->v, rt->attn_k, rt->attn_v,
                    m->map, m->size, l->attn_k_norm->abs_offset,
                    Q36_N_HEAD_DIM, Q36_N_HEAD_KV,
                    pos0, n_tok, cache->cap, Q36_RMS_EPS)) {
                return false;
            }
        } else if (!positions && rope_pos0 == pos0 &&
                   (!env || !env[0] || env[0] != '0') &&
                   cache->type_k == Q36_KV_CACHE_Q8_0 &&
                   cache->type_v == Q36_KV_CACHE_Q4_0 &&
                   (Q36_N_HEAD_DIM % 32u) == 0u &&
                   (Q36_N_VALUE_DIM % 32u) == 0u &&
                   q36_gpu_rms_norm_rope_qwen_kv_store_quant_tensor(
                       cache->k, cache->v, rt->attn_k, rt->attn_v,
                       m->map, m->size, l->attn_k_norm->abs_offset,
                       Q36_N_HEAD_DIM, Q36_N_HEAD_KV,
                       pos0, n_tok, cache->cap, Q36_RMS_EPS,
                       cache->k_row_bytes, cache->v_row_bytes)) {
            /* Fused quantized KV store succeeded */
        } else {
            if (!q36_vulkan_prepare_attn_heads(rt->attn_k, rt->attn_k, m, l->attn_k_norm,
                                               Q36_N_HEAD_DIM, Q36_N_HEAD_KV,
                                               rope_pos0, n_tok, positions)) return false;
            if (!q36_gpu_attn_kv_store_tensor(cache->k, cache->v,
                                              rt->attn_k, rt->attn_v,
                                              pos0, n_tok, cache->cap,
                                              Q36_N_HEAD_KV * Q36_N_HEAD_DIM,
                                              Q36_N_HEAD_KV * Q36_N_VALUE_DIM,
                                              cache->type_k,
                                              cache->type_v,
                                              cache->k_row_bytes,
                                              cache->v_row_bytes)) return false;
        }
    }
    /* Priming this single-layer draft cache needs only its input K/V. */
    if (cache_only) return true;
    if (!q36_gpu_attn_decode_tensor(rt->attn_out,
                                    rt->attn_q,
                                    rt->attn_qg,
                                     cache->k,
                                     cache->v,
                                     rt->scores,
                                     m->map,
                                     m->size,
                                     l->attn_sinks ? l->attn_sinks->abs_offset : 0,
                                    l->attn_sinks != NULL,
                                    pos0,
                                    n_tok,
                                    Q36_N_HEAD,
                                    Q36_N_HEAD_KV,
                                    Q36_N_HEAD_DIM,
                                    cache->type_k,
                                    cache->type_v,
                                    cache->k_row_bytes,
                                    cache->v_row_bytes)) {
        return false;
    }
    if (!q36_gpu_tensor_matmul_scaled(m, l->attn_output, rt->attn_out, out,
                                      Q36_N_SSM_INNER, Q36_N_EMBD, n_tok,
                                      q36_tensor_scalar_or(m, l->attn_output_scale, 1.0f))) {
        fprintf(stderr, "q36: full_attn attn_output failed at layer=%u pos=%u\n", il, pos0);
        return false;
    }
    return true;
}

static bool q36_forward_full_attn_vulkan(q36_session *s,
                                         const q36_layer_weights *l,
                                         uint32_t il,
                                         uint32_t pos0,
                                         const uint32_t *positions,
                                         uint32_t n_tok,
                                         const q36_gpu_tensor *inp,
                                         q36_gpu_tensor *out,
                                         bool inp_q8_ready) {
    q36_engine *e;
    q36_vulkan_runtime *rt;
    if (!s) return false;
    e = s->engine;
    rt = (q36_vulkan_runtime *)s->runtime;
    return q36_forward_full_attn_vulkan_model(rt,
                                              &e->model,
                                              l,
                                              &rt->full[il],
                                              il,
                                              pos0,
                                              (uint32_t)((int32_t)pos0 + s->rope_delta),
                                              positions,
                                              n_tok,
                                              inp,
                                              out, inp_q8_ready, false);
}

static q36_gpu_tensor *q36_vulkan_row(q36_gpu_tensor *t, uint32_t row,
                                      uint64_t width);

static bool q36_forward_recurrent_vulkan_into(q36_session *s,
                                         const q36_layer_weights *l,
                                         uint32_t il,
                                         uint32_t n_tok,
                                         const q36_gpu_tensor *inp,
                                         q36_gpu_tensor *out,
                                         bool inp_q8_ready,
                                         bool saved_inputs) {
    q36_engine *e;
    q36_vulkan_runtime *rt;
    q36_vulkan_recurrent_cache *cache;
    if (!s || !l || !inp || !out) return false;
    e = s->engine;
    rt = (q36_vulkan_runtime *)s->runtime;
    cache = &rt->recurrent[il];
    if (!inp_q8_ready && (l->attn_qkv->type != Q36_TENSOR_Q8_0 || l->attn_gate->type != Q36_TENSOR_Q8_0) &&
        !q36_gpu_quantize_q8_k_tensor(rt->inp_q8, inp, Q36_N_EMBD, n_tok)) {
        return false;
    }
    bool pair_projected = n_tok == 1u &&
                          l->attn_qkv->type == Q36_TENSOR_Q8_0 &&
                          l->attn_gate->type == Q36_TENSOR_Q8_0 &&
                          q36_gpu_matmul_q8_0_pair_scaled_tensor(
                              rt->recur_qkv, rt->recur_z,
                              e->model.map, e->model.size,
                              l->attn_qkv->abs_offset, l->attn_gate->abs_offset,
                              Q36_N_EMBD, Q36_N_SSM_CONV_DIM, Q36_N_SSM_INNER, inp,
                              q36_tensor_scalar_or(&e->model, l->attn_qkv_scale, 1.0f),
                              q36_tensor_scalar_or(&e->model, l->attn_gate_scale, 1.0f));
    if (!pair_projected) {
        if (!q36_gpu_tensor_matmul_q8_or_float_scaled(&e->model, l->attn_qkv, inp, rt->inp_q8, rt->recur_qkv,
                                                      Q36_N_EMBD, Q36_N_SSM_CONV_DIM, n_tok,
                                                      q36_tensor_scalar_or(&e->model, l->attn_qkv_scale, 1.0f))) {
            fprintf(stderr, "q36: recurrent attn_qkv failed at layer=%u\n", il);
            return false;
        }
        /* The z gate dispatch records before the host conv step so the flush
         * the conv's qkv read triggers completes both projections. */
        if (!q36_gpu_tensor_matmul_q8_or_float_scaled(&e->model, l->attn_gate, inp, rt->inp_q8, rt->recur_z,
                                                      Q36_N_EMBD, Q36_N_SSM_INNER, n_tok,
                                                      q36_tensor_scalar_or(&e->model, l->attn_gate_scale, 1.0f))) {
            fprintf(stderr, "q36: recurrent attn_gate failed at layer=%u\n", il);
            return false;
        }
    }
    /* The fused front expands Q into the raw QKV owner. Save before that reuse. */
    if (rt->spec_verifying &&
        !q36_gpu_tensor_copy(rt->spec_inputs[il], (uint64_t)rt->spec_row * Q36_N_SSM_CONV_DIM * sizeof(float), rt->recur_qkv, 0,
            (uint64_t)n_tok * Q36_N_SSM_CONV_DIM * sizeof(float))) return false;
    bool front=false;
#ifndef Q36_METAL
    if (!e->ssd_streaming && n_tok==1u && rt->recur_conv_fused &&
        Q36_N_SSM_STATE==128u && Q36_N_SSM_CONV==4u &&
        l->ssm_alpha->type == l->ssm_beta->type &&
        (l->ssm_alpha->type == Q36_TENSOR_Q8_0 || l->ssm_alpha->type == Q36_TENSOR_BF16)) {
        const uint64_t offsets[5]={l->ssm_conv1d->abs_offset,l->ssm_alpha->abs_offset,
            l->ssm_beta->abs_offset,l->ssm_dt->abs_offset,l->ssm_a->abs_offset};
        front=q36_gpu_gdn_front_tensor(cache->conv,rt->recur_qkv,inp,
            rt->recur_q,rt->recur_k,rt->recur_v,rt->recur_gb,
            e->model.map,e->model.size,offsets,Q36_N_EMBD,Q36_N_SSM_GROUP,Q36_N_SSM_DT_RANK,l->ssm_alpha->type,
            q36_tensor_scalar_or(&e->model,l->ssm_alpha_scale,1.0f),
            q36_tensor_scalar_or(&e->model,l->ssm_beta_scale,1.0f),Q36_RMS_EPS)!=0;
    }
#endif
#ifndef Q36_METAL
    if (!e->ssd_streaming && (rt->spec_verifying || e->precise_prefill) && n_tok > 1u &&
        rt->recur_conv_fused && Q36_N_SSM_STATE == 128u && Q36_N_SSM_CONV == 4u &&
        l->ssm_alpha->type == l->ssm_beta->type &&
        (l->ssm_alpha->type == Q36_TENSOR_Q8_0 || l->ssm_alpha->type == Q36_TENSOR_BF16) &&
        q36_gpu_gdn_front_supported(Q36_N_EMBD, Q36_N_SSM_GROUP, Q36_N_SSM_DT_RANK)) {
        const uint64_t offsets[5] = {l->ssm_conv1d->abs_offset, l->ssm_alpha->abs_offset,
            l->ssm_beta->abs_offset, l->ssm_dt->abs_offset, l->ssm_a->abs_offset};
        if (!rt->spec_verifying) {
            /* Q/K recycle the QKV owner. The ordered front needs future raw
             * rows intact, so stage them in the existing convolution panel. */
            if (!q36_gpu_tensor_copy(rt->recur_conv,0,rt->recur_qkv,0,
                    (uint64_t)n_tok*Q36_N_SSM_CONV_DIM*sizeof(float))) return false;
            front = q36_gpu_gdn_front_rows_tensor(cache->conv,rt->recur_conv,inp,
                rt->recur_q,rt->recur_k,rt->recur_v,rt->recur_gb,
                e->model.map,e->model.size,offsets,Q36_N_EMBD,Q36_N_SSM_GROUP,Q36_N_SSM_DT_RANK,
                l->ssm_alpha->type,q36_tensor_scalar_or(&e->model,l->ssm_alpha_scale,1.0f),
                q36_tensor_scalar_or(&e->model,l->ssm_beta_scale,1.0f),Q36_RMS_EPS,n_tok) != 0;
            if (!front) return false;
        } else {
            front = true;
            for (uint32_t t = 0; t < n_tok; t++) {
                q36_gpu_tensor *rows[6];
                q36_gpu_tensor *src[6] = {rt->recur_qkv, (q36_gpu_tensor *)inp,
                    rt->recur_q, rt->recur_k, rt->recur_v, rt->recur_gb};
                uint32_t widths[6] = {Q36_N_SSM_CONV_DIM, Q36_N_EMBD,
                    Q36_N_SSM_INNER, Q36_N_SSM_INNER, Q36_N_SSM_INNER, 2u * Q36_N_SSM_DT_RANK};
                bool ok = true;
                for (unsigned i = 0; i < 6; i++) {
                    rows[i] = q36_vulkan_row(src[i], t, widths[i]);
                    if (!rows[i]) ok = false;
                }
                if (ok) ok = q36_gpu_gdn_front_tensor(cache->conv, rows[0], rows[1],
                    rows[2], rows[3], rows[4], rows[5], e->model.map, e->model.size, offsets,
                    Q36_N_EMBD, Q36_N_SSM_GROUP, Q36_N_SSM_DT_RANK, l->ssm_alpha->type,
                    q36_tensor_scalar_or(&e->model, l->ssm_alpha_scale, 1.0f),
                    q36_tensor_scalar_or(&e->model, l->ssm_beta_scale, 1.0f), Q36_RMS_EPS) != 0;
                for (unsigned i = 0; i < 6; i++) q36_gpu_tensor_free(rows[i]);
                if (!ok) return false;
            }
        }
    }
#endif
    if (front) goto recurrent_update;
    {
        if (!rt->recur_conv_fused) {
            if (!q36_gpu_recurrent_conv_step_tensor(cache->conv, rt->recur_qkv,
                                                    rt->recur_window, Q36_N_SSM_CONV_DIM, n_tok)) return false;
            if (!q36_gpu_ssm_conv_silu_tensor(rt->recur_conv,
                                              rt->recur_window,
                                              e->model.map,
                                              e->model.size,
                                              l->ssm_conv1d->abs_offset,
                                              Q36_N_SSM_CONV_DIM,
                                              Q36_N_SSM_CONV,
                                              n_tok)) return false;
        } else if (!q36_gpu_recurrent_conv_silu_tensor(
                       cache->conv, rt->recur_qkv, rt->recur_conv,
                       e->model.map, e->model.size, l->ssm_conv1d->abs_offset,
                       Q36_N_SSM_CONV_DIM, Q36_N_SSM_CONV, n_tok)) {
            return false;
        }
    }
    pair_projected = n_tok == 1u &&
                     l->ssm_beta->type == Q36_TENSOR_Q8_0 &&
                     l->ssm_alpha->type == Q36_TENSOR_Q8_0 &&
                     q36_gpu_matmul_q8_0_pair_scaled_tensor(
                         rt->recur_beta, rt->recur_alpha,
                         e->model.map, e->model.size,
                         l->ssm_beta->abs_offset, l->ssm_alpha->abs_offset,
                         Q36_N_EMBD, Q36_N_SSM_DT_RANK, Q36_N_SSM_DT_RANK, inp,
                         q36_tensor_scalar_or(&e->model, l->ssm_beta_scale, 1.0f),
                         q36_tensor_scalar_or(&e->model, l->ssm_alpha_scale, 1.0f));
    if (!pair_projected) {
        if (!q36_gpu_tensor_matmul_dense_q8_scaled(
                &e->model, l->ssm_beta, inp, rt->inp_q8, rt->recur_beta,
                Q36_N_EMBD, Q36_N_SSM_DT_RANK, n_tok,
                q36_tensor_scalar_or(&e->model, l->ssm_beta_scale, 1.0f))) {
            fprintf(stderr, "q36: recurrent ssm_beta failed at layer=%u\n", il);
            return false;
        }
        if (!q36_gpu_tensor_matmul_dense_q8_scaled(
                &e->model, l->ssm_alpha, inp, rt->inp_q8, rt->recur_alpha,
                Q36_N_EMBD, Q36_N_SSM_DT_RANK, n_tok,
                q36_tensor_scalar_or(&e->model, l->ssm_alpha_scale, 1.0f))) {
            fprintf(stderr, "q36: recurrent ssm_alpha failed at layer=%u\n", il);
            return false;
        }
    }
    {
        const char *env = getenv("Q36_VK_DELTA_QKV");
        bool fused = !e->ssd_streaming &&
                     (!env || !env[0] || env[0] != '0') &&
                     q36_gpu_delta_qkv_l2_norm_tensor(
                         rt->recur_q, rt->recur_k, rt->recur_v,
                         rt->recur_conv, Q36_N_SSM_DT_RANK,
                         Q36_N_SSM_GROUP, Q36_N_SSM_STATE,
                         Q36_N_SSM_CONV_DIM, n_tok, Q36_RMS_EPS);
        if (!fused) {
            if (!q36_gpu_delta_qk_l2_norm_tensor(rt->recur_q,
                                                 rt->recur_k,
                                                 rt->recur_conv,
                                                 Q36_N_SSM_DT_RANK,
                                                 Q36_N_SSM_GROUP,
                                                 Q36_N_SSM_STATE,
                                                 Q36_N_SSM_CONV_DIM,
                                                 n_tok,
                                                 Q36_RMS_EPS)) {
                return false;
            }
            if (!q36_gpu_extract_recurrent_v_tensor(rt->recur_v, rt->recur_conv,
                    Q36_N_SSM_CONV_DIM, Q36_N_SSM_INNER, n_tok)) return false;
        }
    }
    if (!q36_gpu_delta_net_gates_tensor(
            rt->recur_gb, rt->recur_alpha, rt->recur_beta,
            e->model.map, e->model.size, l->ssm_dt->abs_offset,
            l->ssm_a->abs_offset, Q36_N_SSM_DT_RANK, n_tok)) {
        return false;
    }
recurrent_update:
    if (rt->spec_verifying && !saved_inputs) {
        const q36_gpu_tensor *src[4] = {rt->recur_q, rt->recur_k, rt->recur_v, rt->recur_gb};
        uint32_t widths[4] = {Q36_N_SSM_INNER, Q36_N_SSM_INNER,
            Q36_N_SSM_INNER, 2u * Q36_N_SSM_DT_RANK};
        uint64_t offset = (uint64_t)Q36_MTP_VERIFY_MAX * Q36_N_SSM_CONV_DIM * sizeof(float);
        for (unsigned i = 0; i < 4; i++) {
            if (!q36_gpu_tensor_copy(rt->spec_inputs[il], offset + (uint64_t)rt->spec_row * widths[i] * sizeof(float), src[i], 0,
                    (uint64_t)n_tok * widths[i] * sizeof(float))) return false;
            offset += (uint64_t)Q36_MTP_VERIFY_MAX * widths[i] * sizeof(float);
        }
    }
    bool updated;
#ifndef Q36_METAL
    if (rt->spec_verifying && rt->spec_row == 0)
        updated = q36_gpu_delta_net_decode_from_tensor(cache->state,
            rt->spec_recurrent[il].state, rt->recur_q, rt->recur_k,
            rt->recur_v, rt->recur_gb, rt->recur_proj,
            Q36_N_SSM_DT_RANK, Q36_N_SSM_STATE, n_tok, true);
    else
#endif
    updated = q36_gpu_delta_net_decode_tensor(cache->state,
                                         rt->recur_q,
                                         rt->recur_k,
                                         rt->recur_v,
                                         rt->recur_gb,
                                         rt->recur_proj,
                                         Q36_N_SSM_DT_RANK,
                                         Q36_N_SSM_STATE,
                                         n_tok);
    if (!updated) {
        return false;
    }
    bool norm_gate_q8 = false;
#ifndef Q36_METAL
    norm_gate_q8 = q36_gpu_recurrent_norm_gate_q8_k_tensor(
            rt->recur_proj, rt->inp_q8, rt->recur_z,
            e->model.map, e->model.size, l->ssm_norm->abs_offset,
            n_tok * Q36_N_SSM_DT_RANK, Q36_RMS_EPS);
#endif
    bool norm_gate_fused = norm_gate_q8 || q36_gpu_recurrent_norm_gate_tensor(
            rt->recur_proj, rt->recur_z, e->model.map, e->model.size,
            l->ssm_norm->abs_offset, Q36_N_SSM_STATE,
            n_tok * Q36_N_SSM_DT_RANK, Q36_RMS_EPS);
    if (!norm_gate_fused &&
        (!q36_gpu_rms_norm_weight_rows_tensor(
             rt->recur_proj, rt->recur_proj,
             e->model.map, e->model.size, l->ssm_norm->abs_offset,
             Q36_N_SSM_STATE, n_tok * Q36_N_SSM_DT_RANK, Q36_RMS_EPS) ||
         !q36_gpu_swiglu_tensor(
             rt->recur_proj, rt->recur_z, rt->recur_proj,
             n_tok * Q36_N_SSM_INNER, 0.0f, 1.0f))) {
        return false;
    }
    float out_scale = q36_tensor_scalar_or(&e->model, l->ssm_out_scale, 1.0f);
    bool out_ok = norm_gate_q8 ?
        q36_gpu_tensor_matmul_q8_or_float_scaled(
            &e->model, l->ssm_out, rt->recur_proj, rt->inp_q8, out,
            Q36_N_SSM_INNER, Q36_N_EMBD, n_tok, out_scale) :
        q36_gpu_tensor_matmul_scaled(
            &e->model, l->ssm_out, rt->recur_proj, out,
            Q36_N_SSM_INNER, Q36_N_EMBD, n_tok, out_scale);
    if (!out_ok) {
        fprintf(stderr, "q36: recurrent ssm_out failed at layer=%u\n", il);
        return false;
    }
    return true;
}

static bool q36_forward_recurrent_vulkan(q36_session *s,
                                         const q36_layer_weights *l,
                                         uint32_t il, uint32_t n_tok,
                                         const q36_gpu_tensor *inp,
                                         q36_gpu_tensor *out,
                                         bool inp_q8_ready) {
    if (!s || !s->runtime) return false;
#ifndef Q36_METAL
    q36_vulkan_runtime *rt = s->runtime;
    if (rt->spec_verifying) {
        q36_gpu_tensor **slots[] = {&rt->recur_q, &rt->recur_k, &rt->recur_v, &rt->recur_gb};
        q36_gpu_tensor *saved[4], *rows[4];
        uint32_t widths[] = {Q36_N_SSM_INNER, Q36_N_SSM_INNER,
            Q36_N_SSM_INNER, 2u * Q36_N_SSM_DT_RANK};
        uint64_t offset = (uint64_t)Q36_MTP_VERIFY_MAX * Q36_N_SSM_CONV_DIM * sizeof(float);
        bool ok = true;
        /* Produce replay inputs in their final storage, avoiding four copies
         * per layer. Restore scratch views even when a dispatch fails. */
        for (unsigned i = 0; i < 4; i++) {
            uint64_t bytes = widths[i] * sizeof(float);
            saved[i] = *slots[i];
            rows[i] = q36_gpu_tensor_view(rt->spec_inputs[il],
                offset + rt->spec_row * bytes, n_tok * bytes);
            if (!rows[i]) ok = false;
            offset += Q36_MTP_VERIFY_MAX * bytes;
            *slots[i] = rows[i];
        }
        if (ok) ok = q36_forward_recurrent_vulkan_into(s, l, il, n_tok, inp,
                                                        out, inp_q8_ready, true);
        for (unsigned i = 0; i < 4; i++) {
            *slots[i] = saved[i];
            q36_gpu_tensor_free(rows[i]);
        }
        return ok;
    }
#endif
    return q36_forward_recurrent_vulkan_into(s, l, il, n_tok, inp, out, inp_q8_ready, false);
}

/* Forward n_tok prompt tokens at positions pos0..pos0+n_tok-1 through the
 * Vulkan runtime, optionally leaving the last token's logits in s->logits.
 * Each token runs the exact arithmetic of the single-token path; batching
 * only widens the matmul dispatches and lets the host parity ops process
 * the whole chunk per GPU round-trip, which is where prefill time went. */
static bool q36_forward_tokens_vulkan_into(q36_session *s,
                                           const int *tokens,
                                           const float *embeddings,
                                           const uint32_t *positions,
                                           uint32_t n_tok,
                                           uint32_t pos0,
                                           q36_gpu_tensor *logits_out,
                                           bool logits_all_rows) {
    q36_engine *e;
    q36_vulkan_runtime *rt;
    if (!s || !s->runtime || !tokens || n_tok == 0) return false;
    e = s->engine;
    rt = (q36_vulkan_runtime *)s->runtime;
    if (n_tok > rt->prefill_cap) return false;
    q36_gpu_stream_expert_cache_note_tokens(n_tok);
    /* Embed into the host-only stage, then a queued device copy into the
     * GPU-written hidden tensor: mapping hidden here would wait out the
     * previous chunk's whole in-flight batch. */
    {
        q36_gpu_tensor *stage = rt->embed_stage[rt->embed_flip & 1u];
        rt->embed_flip ^= 1u;
        if (embeddings) {
            if (!q36_gpu_tensor_write(stage, 0, embeddings,
                    (uint64_t)n_tok * Q36_N_EMBD * sizeof(*embeddings))) return false;
        } else if (!q36_gpu_embed_tokens(&e->model, e->weights.token_embd, tokens, n_tok, stage)) {
            fprintf(stderr, "q36: embed failed for %u tokens at pos=%u\n", n_tok, pos0);
            return false;
        }
        if (!q36_gpu_copy_f32_tensor(rt->hidden, stage, n_tok * Q36_N_EMBD)) return false;
    }
    /* Every residual add feeds the next RMS norm (post-attention norm, the
     * next layer's attn norm, or the final output norm), so both adds fuse
     * with their norm; only layer 0's input norm stands alone. */
    if (!q36_gpu_rms_norm_weight_rows_tensor(rt->norm, rt->hidden,
                                             e->model.map, e->model.size,
                                             e->weights.layer[e->layer_start].attn_norm->abs_offset,
                                             Q36_N_EMBD, n_tok, Q36_RMS_EPS)) {
        return false;
    }
    bool attn_q8 = false;
    for (uint32_t il = e->layer_start; il <= e->layer_end; il++) {
        const q36_layer_weights *l = &e->weights.layer[il];
        if (!q36_dump_activation_gpu(s, Q36_DUMP_RESIDUAL_PRE, il, rt->hidden)) return false;
        if (!q36_dump_activation_gpu(s, Q36_DUMP_ATTN_NORM, il, rt->norm)) return false;
        if (l->kind == Q36_LAYER_FULL_ATTN) {
            if (!q36_forward_full_attn_vulkan(s, l, il, pos0, positions,
                                               n_tok, rt->norm, rt->next_hidden, attn_q8)) {
                fprintf(stderr, "q36: full attention block failed at pos=%u layer=%u\n", pos0, il);
                return false;
            }
        } else {
            if (!q36_forward_recurrent_vulkan(s, l, il, n_tok, rt->norm, rt->next_hidden, attn_q8)) {
                fprintf(stderr, "q36: recurrent block failed at pos=%u layer=%u\n", pos0, il);
                return false;
            }
        }
        if (s->directional_steering_attn_scale != 0.0f &&
            !q36_gpu_directional_steering_project_tensor(
                rt->next_hidden,
                e->directional_steering_gpu,
                il,
                Q36_N_EMBD,
                n_tok,
                s->directional_steering_attn_scale)) {
            return false;
        }
        if (!q36_dump_activation_gpu(s, Q36_DUMP_ATTN_OUT, il, rt->next_hidden)) return false;
        bool norm_q8 = false;
#ifndef Q36_METAL
        if (Q36_MODEL_DENSE && n_tok == 1u) {
            norm_q8 = q36_gpu_add_rms_norm_q8_k_tensor(
                rt->norm, rt->next_hidden, rt->next_hidden, rt->hidden,
                e->model.map, e->model.size, l->post_attention_norm->abs_offset,
                Q36_N_EMBD, n_tok, Q36_RMS_EPS, rt->inp_q8) != 0;
        }
#endif
        if (!norm_q8 && !q36_gpu_add_rms_norm_tensor(rt->norm, rt->next_hidden, rt->next_hidden, rt->hidden,
                                         e->model.map, e->model.size, l->post_attention_norm->abs_offset,
                                         Q36_N_EMBD, n_tok, Q36_RMS_EPS)) {
            return false;
        }
        if (!q36_dump_activation_gpu(s, Q36_DUMP_RESIDUAL_ATTN, il, rt->next_hidden)) return false;
        if (!q36_dump_activation_gpu(s, Q36_DUMP_FFN_NORM, il, rt->norm)) return false;
        if (!q36_forward_ffn_vulkan(s, l, il, n_tok, rt->norm, rt->hidden, norm_q8)) {
            fprintf(stderr, "q36: ffn block failed at pos=%u layer=%u\n", pos0, il);
            return false;
        }
        if (s->directional_steering_ffn_scale != 0.0f &&
            !q36_gpu_directional_steering_project_tensor(
                rt->hidden,
                e->directional_steering_gpu,
                il,
                Q36_N_EMBD,
                n_tok,
                s->directional_steering_ffn_scale)) {
            return false;
        }
        if (!q36_dump_activation_gpu(s, Q36_DUMP_FFN_OUT, il, rt->hidden)) return false;
        {
            const q36_tensor *next_norm = il + 1u < Q36_N_LAYER ?
                e->weights.layer[il + 1u].attn_norm : e->weights.output_norm;
            attn_q8 = false;
#ifndef Q36_METAL
            if (Q36_MODEL_DENSE && n_tok == 1u && il + 1u < Q36_N_LAYER) {
                const q36_layer_weights *next = &e->weights.layer[il + 1u];
                bool needs_q8 = next->kind == Q36_LAYER_FULL_ATTN ?
                    (next->attn_q->type != Q36_TENSOR_Q8_0 ||
                     next->attn_k->type != Q36_TENSOR_Q8_0 ||
                     next->attn_v->type != Q36_TENSOR_Q8_0) :
                    (next->attn_qkv->type != Q36_TENSOR_Q8_0 ||
                     next->attn_gate->type != Q36_TENSOR_Q8_0);
                if (needs_q8) {
                    attn_q8 = q36_gpu_add_rms_norm_q8_k_tensor(
                        rt->norm, rt->hidden, rt->next_hidden, rt->hidden,
                        e->model.map, e->model.size, next_norm->abs_offset,
                        Q36_N_EMBD, n_tok, Q36_RMS_EPS, rt->inp_q8) != 0;
                }
            }
#endif
            if (!attn_q8 && !q36_gpu_add_rms_norm_tensor(rt->norm, rt->hidden, rt->next_hidden, rt->hidden,
                                             e->model.map, e->model.size, next_norm->abs_offset,
                                             Q36_N_EMBD, n_tok, Q36_RMS_EPS)) {
                return false;
            }
        }
        if (!q36_dump_activation_gpu(s, Q36_DUMP_RESIDUAL_POST, il, rt->hidden)) return false;
        if (il + 1u == Q36_N_LAYER &&
            !q36_dump_activation_gpu(s, Q36_DUMP_OUTPUT_NORM, il, rt->norm)) return false;
    }
    if (logits_out) {
        bool ok;
        if (logits_all_rows) {
            ok = q36_gpu_tensor_matmul_scaled(&e->model,
                                              e->weights.output,
                                              rt->norm,
                                              logits_out,
                                              Q36_N_EMBD,
                                              Q36_N_VOCAB,
                                              n_tok,
                                              q36_tensor_scalar_or(&e->model, e->weights.output_scale, 1.0f));
        } else {
            q36_gpu_tensor *last = q36_gpu_tensor_view(rt->norm,
                                                       (uint64_t)(n_tok - 1u) * Q36_N_EMBD * sizeof(float),
                                                       (uint64_t)Q36_N_EMBD * sizeof(float));
            ok = last &&
                 q36_gpu_tensor_matmul_scaled(&e->model, e->weights.output, last, logits_out,
                                              Q36_N_EMBD, Q36_N_VOCAB, 1,
                                              q36_tensor_scalar_or(&e->model, e->weights.output_scale, 1.0f));
            q36_gpu_tensor_free(last);
        }
        if (!ok) {
            fprintf(stderr, "q36: output projection failed at pos=%u\n", pos0);
            return false;
        }
    }
    return true;
}

static bool q36_vulkan_update_last_h(q36_vulkan_runtime *rt, uint32_t row) {
    if (!rt || !rt->last_h) return false;
    return q36_gpu_tensor_copy(rt->last_h,
                               0,
                               rt->norm,
                               (uint64_t)row * Q36_N_EMBD * sizeof(float),
                               (uint64_t)Q36_N_EMBD * sizeof(float)) != 0;
}

static q36_gpu_tensor *q36_vulkan_row(q36_gpu_tensor *t, uint32_t row,
                                      uint64_t width) {
    uint64_t bytes = width * sizeof(float);
    return q36_gpu_tensor_view(t, (uint64_t)row * bytes, bytes);
}

static bool q36_sessions_full_attn_vulkan(q36_decode_item *items, int count,
                                          const q36_layer_weights *l,
                                          uint32_t il,
                                          q36_gpu_tensor *inp,
                                          q36_gpu_tensor *out) {
    q36_session *first = items[0].session;
    q36_engine *e = first->engine;
    q36_vulkan_runtime *batch = first->runtime;
    uint32_t rows = (uint32_t)count;

    if ((l->attn_q->type != Q36_TENSOR_Q8_0 ||
         l->attn_k->type != Q36_TENSOR_Q8_0 ||
         l->attn_v->type != Q36_TENSOR_Q8_0) &&
        !q36_gpu_quantize_q8_k_tensor(batch->inp_q8, inp, Q36_N_EMBD, rows)) {
        return false;
    }
    if (!q36_gpu_tensor_matmul_q8_or_float_scaled(
            &e->model, l->attn_q, inp, batch->inp_q8, batch->attn_qg,
            Q36_N_EMBD, Q36_N_HEAD * Q36_N_HEAD_DIM * 2u, rows,
            q36_tensor_scalar_or(&e->model, l->attn_q_scale, 1.0f)) ||
        !q36_gpu_tensor_matmul_q8_or_float_scaled(
            &e->model, l->attn_k, inp, batch->inp_q8, batch->attn_k,
            Q36_N_EMBD, Q36_N_HEAD_KV * Q36_N_HEAD_DIM, rows,
            q36_tensor_scalar_or(&e->model, l->attn_k_scale, 1.0f)) ||
        !q36_gpu_tensor_matmul_q8_or_float_scaled(
            &e->model, l->attn_v, inp, batch->inp_q8, batch->attn_v,
            Q36_N_EMBD, Q36_N_HEAD_KV * Q36_N_VALUE_DIM, rows,
            q36_tensor_scalar_or(&e->model, l->attn_v_scale, 1.0f))) {
        return false;
    }

    for (int i = 0; i < count; i++) {
        q36_session *s = items[i].session;
        q36_vulkan_runtime *rt = s->runtime;
        q36_vulkan_full_attn_cache *cache = &rt->full[il];
        uint32_t pos = (uint32_t)s->checkpoint.len;
        q36_gpu_tensor *qg = q36_vulkan_row(batch->attn_qg, (uint32_t)i,
                Q36_N_HEAD * Q36_N_HEAD_DIM * 2u);
        q36_gpu_tensor *q = q36_vulkan_row(batch->attn_q, (uint32_t)i,
                Q36_N_HEAD * Q36_N_HEAD_DIM);
        q36_gpu_tensor *k = q36_vulkan_row(batch->attn_k, (uint32_t)i,
                Q36_N_HEAD_KV * Q36_N_HEAD_DIM);
        q36_gpu_tensor *v = q36_vulkan_row(batch->attn_v, (uint32_t)i,
                Q36_N_HEAD_KV * Q36_N_VALUE_DIM);
        q36_gpu_tensor *attn = q36_vulkan_row(batch->attn_out, (uint32_t)i,
                Q36_N_SSM_INNER);
        bool ok = qg && q && k && v && attn &&
            q36_vulkan_prepare_attn_heads(q, qg, &e->model, l->attn_q_norm,
                    Q36_N_HEAD_DIM * 2u, Q36_N_HEAD, pos, 1, NULL);
        bool fused_kv = cache->type_k == Q36_KV_CACHE_F16 &&
                        cache->type_v == Q36_KV_CACHE_F16 &&
                        cache->k_row_bytes == Q36_N_HEAD_KV * Q36_N_HEAD_DIM * sizeof(uint16_t) &&
                        cache->v_row_bytes == Q36_N_HEAD_KV * Q36_N_VALUE_DIM * sizeof(uint16_t);
        const char *fused_env = getenv("Q36_VK_NORM_ROPE_KV");
        fused_kv = fused_kv && (!fused_env || !fused_env[0] || fused_env[0] != '0');
        if (ok && fused_kv) {
            ok = q36_gpu_rms_norm_rope_qwen_kv_store_tensor(
                    cache->k, cache->v, k, v, e->model.map, e->model.size,
                    l->attn_k_norm->abs_offset, Q36_N_HEAD_DIM,
                    Q36_N_HEAD_KV, pos, 1, cache->cap, Q36_RMS_EPS) != 0;
        } else if (ok) {
            ok = q36_vulkan_prepare_attn_heads(k, k, &e->model,
                    l->attn_k_norm, Q36_N_HEAD_DIM, Q36_N_HEAD_KV,
                    pos, 1, NULL) &&
                 q36_gpu_attn_kv_store_tensor(
                    cache->k, cache->v, k, v, pos, 1, cache->cap,
                    Q36_N_HEAD_KV * Q36_N_HEAD_DIM,
                    Q36_N_HEAD_KV * Q36_N_VALUE_DIM,
                    cache->type_k, cache->type_v,
                    cache->k_row_bytes, cache->v_row_bytes) != 0;
        }
        if (ok) {
            ok = q36_gpu_attn_decode_tensor(
                    attn, q, qg, cache->k, cache->v, rt->scores,
                    e->model.map, e->model.size,
                    l->attn_sinks ? l->attn_sinks->abs_offset : 0,
                    l->attn_sinks != NULL, pos, 1,
                    Q36_N_HEAD, Q36_N_HEAD_KV, Q36_N_HEAD_DIM,
                    cache->type_k, cache->type_v,
                    cache->k_row_bytes, cache->v_row_bytes) != 0;
        }
        q36_gpu_tensor_free(attn);
        q36_gpu_tensor_free(v);
        q36_gpu_tensor_free(k);
        q36_gpu_tensor_free(q);
        q36_gpu_tensor_free(qg);
        if (!ok) return false;
    }

    return q36_gpu_tensor_matmul_scaled(
            &e->model, l->attn_output, batch->attn_out, out,
            Q36_N_SSM_INNER, Q36_N_EMBD, rows,
            q36_tensor_scalar_or(&e->model, l->attn_output_scale, 1.0f));
}

static bool q36_sessions_recurrent_vulkan(q36_decode_item *items, int count,
                                          const q36_layer_weights *l,
                                          uint32_t il,
                                          q36_gpu_tensor *inp,
                                          q36_gpu_tensor *out) {
    q36_session *first = items[0].session;
    q36_engine *e = first->engine;
    q36_vulkan_runtime *batch = first->runtime;
    uint32_t rows = (uint32_t)count;

    if ((l->attn_qkv->type != Q36_TENSOR_Q8_0 ||
         l->attn_gate->type != Q36_TENSOR_Q8_0) &&
        !q36_gpu_quantize_q8_k_tensor(batch->inp_q8, inp, Q36_N_EMBD, rows)) {
        return false;
    }
    if (!q36_gpu_tensor_matmul_q8_or_float_scaled(
            &e->model, l->attn_qkv, inp, batch->inp_q8, batch->recur_qkv,
            Q36_N_EMBD, Q36_N_SSM_CONV_DIM, rows,
            q36_tensor_scalar_or(&e->model, l->attn_qkv_scale, 1.0f)) ||
        !q36_gpu_tensor_matmul_q8_or_float_scaled(
            &e->model, l->attn_gate, inp, batch->inp_q8, batch->recur_z,
            Q36_N_EMBD, Q36_N_SSM_INNER, rows,
            q36_tensor_scalar_or(&e->model, l->attn_gate_scale, 1.0f))) {
        return false;
    }
    bool front = false;
#ifndef Q36_METAL
    front = !e->ssd_streaming && batch->recur_conv_fused &&
        Q36_N_SSM_STATE == 128u && Q36_N_SSM_CONV == 4u &&
        l->ssm_alpha->type == l->ssm_beta->type &&
        (l->ssm_alpha->type == Q36_TENSOR_Q8_0 || l->ssm_alpha->type == Q36_TENSOR_BF16) &&
        q36_gpu_gdn_front_supported(Q36_N_EMBD, Q36_N_SSM_GROUP, Q36_N_SSM_DT_RANK);
#endif
    if (!front && (!q36_gpu_tensor_matmul_dense_q8_scaled(
            &e->model, l->ssm_beta, inp, batch->inp_q8, batch->recur_beta,
            Q36_N_EMBD, Q36_N_SSM_DT_RANK, rows,
            q36_tensor_scalar_or(&e->model, l->ssm_beta_scale, 1.0f)) ||
        !q36_gpu_tensor_matmul_dense_q8_scaled(
            &e->model, l->ssm_alpha, inp, batch->inp_q8, batch->recur_alpha,
            Q36_N_EMBD, Q36_N_SSM_DT_RANK, rows,
            q36_tensor_scalar_or(&e->model, l->ssm_alpha_scale, 1.0f)))) {
        return false;
    }

    /* Expanded Q/K share the raw QKV owner. Preserve later input rows before
     * an earlier row writes its expanded heads; reuse dead convolution scratch. */
    if (Q36_MODEL_DENSE && !q36_gpu_tensor_copy(batch->recur_conv, 0,
            batch->recur_qkv, 0, (uint64_t)rows * Q36_N_SSM_CONV_DIM * sizeof(float)))
        return false;
    for (int i = 0; i < count; i++) {
        q36_vulkan_runtime *rt = items[i].session->runtime;
        q36_vulkan_recurrent_cache *cache = &rt->recurrent[il];
        q36_gpu_tensor *x = q36_vulkan_row(inp, (uint32_t)i, Q36_N_EMBD);
        q36_gpu_tensor *qkv = q36_vulkan_row(Q36_MODEL_DENSE ? batch->recur_conv : batch->recur_qkv, (uint32_t)i,
                Q36_N_SSM_CONV_DIM);
        q36_gpu_tensor *conv = q36_vulkan_row(batch->recur_conv, (uint32_t)i,
                Q36_N_SSM_CONV_DIM);
        q36_gpu_tensor *q = q36_vulkan_row(batch->recur_q, (uint32_t)i,
                Q36_N_SSM_INNER);
        q36_gpu_tensor *k = q36_vulkan_row(batch->recur_k, (uint32_t)i,
                Q36_N_SSM_INNER);
        q36_gpu_tensor *v = q36_vulkan_row(batch->recur_v, (uint32_t)i,
                Q36_N_SSM_INNER);
        q36_gpu_tensor *gb = q36_vulkan_row(batch->recur_gb, (uint32_t)i,
                Q36_N_SSM_DT_RANK * 2u);
        q36_gpu_tensor *alpha = q36_vulkan_row(batch->recur_alpha, (uint32_t)i,
                Q36_N_SSM_DT_RANK);
        q36_gpu_tensor *beta = q36_vulkan_row(batch->recur_beta, (uint32_t)i,
                Q36_N_SSM_DT_RANK);
        q36_gpu_tensor *proj = q36_vulkan_row(batch->recur_proj, (uint32_t)i,
                Q36_N_SSM_INNER);
        bool ok = x && qkv && conv && q && k && v && gb && alpha && beta && proj;
#ifndef Q36_METAL
        if (ok && front) {
            const uint64_t offsets[5] = {l->ssm_conv1d->abs_offset, l->ssm_alpha->abs_offset,
                l->ssm_beta->abs_offset, l->ssm_dt->abs_offset, l->ssm_a->abs_offset};
            ok = q36_gpu_gdn_front_tensor(cache->conv, qkv, x, q, k, v, gb,
                e->model.map, e->model.size, offsets, Q36_N_EMBD, Q36_N_SSM_GROUP,
                Q36_N_SSM_DT_RANK, l->ssm_alpha->type,
                q36_tensor_scalar_or(&e->model, l->ssm_alpha_scale, 1.0f),
                q36_tensor_scalar_or(&e->model, l->ssm_beta_scale, 1.0f), Q36_RMS_EPS) != 0;
        }
#endif
        if (ok && !front) {
            if (rt->recur_conv_fused) {
                ok = q36_gpu_recurrent_conv_silu_tensor(
                        cache->conv, qkv, conv, e->model.map, e->model.size,
                        l->ssm_conv1d->abs_offset, Q36_N_SSM_CONV_DIM,
                        Q36_N_SSM_CONV, 1) != 0;
            } else {
                ok = q36_gpu_recurrent_conv_step_tensor(
                        cache->conv, qkv, rt->recur_window, Q36_N_SSM_CONV_DIM, 1) != 0 &&
                     q36_gpu_ssm_conv_silu_tensor(
                        conv, rt->recur_window, e->model.map, e->model.size,
                        l->ssm_conv1d->abs_offset, Q36_N_SSM_CONV_DIM,
                        Q36_N_SSM_CONV, 1) != 0;
            }
        }
        if (ok && !front && !q36_gpu_delta_qkv_l2_norm_tensor(
                    q, k, v, conv, Q36_N_SSM_DT_RANK, Q36_N_SSM_GROUP,
                    Q36_N_SSM_STATE, Q36_N_SSM_CONV_DIM, 1, Q36_RMS_EPS)) {
            ok = q36_gpu_delta_qk_l2_norm_tensor(
                    q, k, conv, Q36_N_SSM_DT_RANK, Q36_N_SSM_GROUP,
                    Q36_N_SSM_STATE, Q36_N_SSM_CONV_DIM, 1,
                    Q36_RMS_EPS) != 0 &&
                 q36_gpu_extract_recurrent_v_tensor(v, conv,
                    Q36_N_SSM_CONV_DIM, Q36_N_SSM_INNER, 1) != 0;
        }
        if (ok && !front) {
            ok = q36_gpu_delta_net_gates_tensor(
                    gb, alpha, beta, e->model.map, e->model.size,
                    l->ssm_dt->abs_offset, l->ssm_a->abs_offset,
                    Q36_N_SSM_DT_RANK, 1) != 0;
        }
        if (ok) {
            ok = q36_gpu_delta_net_decode_tensor(
                    cache->state, q, k, v, gb, proj,
                    Q36_N_SSM_DT_RANK, Q36_N_SSM_STATE, 1) != 0;
        }
        q36_gpu_tensor_free(proj);
        q36_gpu_tensor_free(beta);
        q36_gpu_tensor_free(alpha);
        q36_gpu_tensor_free(gb);
        q36_gpu_tensor_free(v);
        q36_gpu_tensor_free(k);
        q36_gpu_tensor_free(q);
        q36_gpu_tensor_free(conv);
        q36_gpu_tensor_free(qkv);
        q36_gpu_tensor_free(x);
        if (!ok) return false;
    }

    /* Match ordinary decode's fused normalization and Q8_K rounding. */
    bool norm_q8 = false;
#ifndef Q36_METAL
    norm_q8 = q36_gpu_recurrent_norm_gate_q8_k_tensor(
        batch->recur_proj, batch->inp_q8, batch->recur_z,
        e->model.map, e->model.size, l->ssm_norm->abs_offset,
        rows * Q36_N_SSM_DT_RANK, Q36_RMS_EPS);
#endif
    bool norm_gate = norm_q8 || q36_gpu_recurrent_norm_gate_tensor(
        batch->recur_proj, batch->recur_z, e->model.map, e->model.size,
        l->ssm_norm->abs_offset, Q36_N_SSM_STATE,
        rows * Q36_N_SSM_DT_RANK, Q36_RMS_EPS);
    if (!norm_gate && (!q36_gpu_rms_norm_weight_rows_tensor(
            batch->recur_proj, batch->recur_proj,
            e->model.map, e->model.size, l->ssm_norm->abs_offset,
            Q36_N_SSM_STATE, rows * Q36_N_SSM_DT_RANK, Q36_RMS_EPS) ||
        !q36_gpu_swiglu_tensor(batch->recur_proj, batch->recur_z,
                               batch->recur_proj,
                               rows * Q36_N_SSM_INNER, 0.0f, 1.0f))) {
        return false;
    }
    if (norm_q8)
        return q36_gpu_tensor_matmul_q8_or_float_scaled(
            &e->model, l->ssm_out, batch->recur_proj, batch->inp_q8, out,
            Q36_N_SSM_INNER, Q36_N_EMBD, rows,
            q36_tensor_scalar_or(&e->model, l->ssm_out_scale, 1.0f));
    return q36_gpu_tensor_matmul_scaled(
            &e->model, l->ssm_out, batch->recur_proj, out,
            Q36_N_SSM_INNER, Q36_N_EMBD, rows,
            q36_tensor_scalar_or(&e->model, l->ssm_out_scale, 1.0f));
}

static bool q36_sessions_steering_vulkan(q36_decode_item *items, int count,
                                         q36_gpu_tensor *x, uint32_t layer, bool attn) {
    q36_session *first = items[0].session;
    float scale = attn ? first->directional_steering_attn_scale
                       : first->directional_steering_ffn_scale;
    bool same = true;
    for (int i = 1; i < count; i++) {
        q36_session *s = items[i].session;
        float other = attn ? s->directional_steering_attn_scale
                           : s->directional_steering_ffn_scale;
        if (other != scale) same = false;
    }
    if (same) {
        return scale == 0.0f || q36_gpu_directional_steering_project_tensor(
                x, first->engine->directional_steering_gpu, layer,
                Q36_N_EMBD, (uint32_t)count, scale);
    }
    /* Batched sessions share weights, but each row keeps its own intervention. */
    for (int i = 0; i < count; i++) {
        q36_session *s = items[i].session;
        scale = attn ? s->directional_steering_attn_scale
                     : s->directional_steering_ffn_scale;
        if (scale == 0.0f) continue;
        q36_gpu_tensor *row = q36_vulkan_row(x, (uint32_t)i, Q36_N_EMBD);
        bool ok = row && q36_gpu_directional_steering_project_tensor(
                row, s->engine->directional_steering_gpu, layer, Q36_N_EMBD, 1, scale);
        q36_gpu_tensor_free(row);
        if (!ok) return false;
    }
    return true;
}

static bool q36_sessions_eval_batch_vulkan(q36_decode_item *items, int count) {
    q36_session *first = items[0].session;
    q36_engine *e = first->engine;
    q36_vulkan_runtime *rt = first->runtime;
    uint32_t rows = (uint32_t)count;
    int tokens[8];

    for (int i = 0; i < count; i++) tokens[i] = items[i].token;
    q36_gpu_stream_expert_cache_note_tokens(rows);
    if (!q36_gpu_embed_tokens(&e->model, e->weights.token_embd,
                              tokens, rows, rt->embed_stage[0]) ||
        !q36_gpu_copy_f32_tensor(rt->hidden, rt->embed_stage[0],
                                 rows * Q36_N_EMBD) ||
        !q36_gpu_rms_norm_weight_rows_tensor(
                rt->norm, rt->hidden, e->model.map, e->model.size,
                e->weights.layer[0].attn_norm->abs_offset,
                Q36_N_EMBD, rows, Q36_RMS_EPS)) {
        return false;
    }

    q36_gpu_set_micro_batch(true);
    for (uint32_t il = 0; il < Q36_N_LAYER; il++) {
        const q36_layer_weights *l = &e->weights.layer[il];
        bool ok = l->kind == Q36_LAYER_FULL_ATTN
            ? q36_sessions_full_attn_vulkan(items, count, l, il,
                                            rt->norm, rt->next_hidden)
            : q36_sessions_recurrent_vulkan(items, count, l, il,
                                             rt->norm, rt->next_hidden);
        if (ok) ok = q36_sessions_steering_vulkan(items, count, rt->next_hidden, il, true);
        if (ok) {
            ok = q36_gpu_add_rms_norm_tensor(
                    rt->norm, rt->next_hidden, rt->next_hidden, rt->hidden,
                    e->model.map, e->model.size,
                    l->post_attention_norm->abs_offset,
                    Q36_N_EMBD, rows, Q36_RMS_EPS) != 0;
        }
        if (ok) {
            ok = q36_forward_ffn_vulkan_model(
                    rt, &e->model, l, e->expert_weights_scale, il,
                    rows, rt->norm, rt->hidden, true, false, items[0].session);
        }
        if (ok) ok = q36_sessions_steering_vulkan(items, count, rt->hidden, il, false);
        if (ok) {
            const q36_tensor *next_norm = il + 1u < Q36_N_LAYER
                ? e->weights.layer[il + 1u].attn_norm : e->weights.output_norm;
            ok = q36_gpu_add_rms_norm_tensor(
                    rt->norm, rt->hidden, rt->next_hidden, rt->hidden,
                    e->model.map, e->model.size, next_norm->abs_offset,
                    Q36_N_EMBD, rows, Q36_RMS_EPS) != 0;
        }
        if (!ok) {
            q36_gpu_set_micro_batch(false);
            return false;
        }
    }
    q36_gpu_set_micro_batch(false);

    if (e->session_batch_logits_cap < rows) {
        q36_gpu_tensor *logits = q36_gpu_tensor_alloc(
                (uint64_t)rows * Q36_N_VOCAB * sizeof(float));
        if (!logits) return false;
        q36_gpu_tensor_free(e->session_batch_logits);
        e->session_batch_logits = logits;
        e->session_batch_logits_cap = rows;
    }
    /* The output head is decode too; prefill kernels accumulate differently. */
    q36_gpu_set_micro_batch(true);
    bool head_ok = q36_gpu_tensor_matmul_scaled(
            &e->model, e->weights.output, rt->norm,
            e->session_batch_logits, Q36_N_EMBD, Q36_N_VOCAB, rows,
            q36_tensor_scalar_or(&e->model, e->weights.output_scale, 1.0f));
    q36_gpu_set_micro_batch(false);
    if (!head_ok) return false;
    for (int i = 0; i < count; i++) {
        q36_vulkan_runtime *dst = items[i].session->runtime;
        if (!q36_gpu_tensor_copy(
                dst->last_h, 0, rt->norm,
                (uint64_t)i * Q36_N_EMBD * sizeof(float),
                (uint64_t)Q36_N_EMBD * sizeof(float)) ||
            !q36_gpu_tensor_read(
                e->session_batch_logits,
                (uint64_t)i * Q36_N_VOCAB * sizeof(float),
                items[i].session->logits,
                (uint64_t)Q36_N_VOCAB * sizeof(float))) {
            return false;
        }
        items[i].session->logits_host_valid = true;
        items[i].session->gpu_top2_valid = false;
    }
    return true;
}

static bool q36_mtp_catchup(q36_session *s, const int *tokens,
                             uint32_t n_tok, uint32_t pos, bool target_saved);

static bool q36_forward_tokens_vulkan(q36_session *s, const int *tokens, uint32_t n_tok,
                                      uint32_t pos0, bool compute_logits) {
    q36_vulkan_runtime *rt;
    if (!s) return false;
    rt = (q36_vulkan_runtime *)s->runtime;
    if (!q36_forward_tokens_vulkan_into(s,
                                        tokens,
                                        NULL,
                                        NULL,
                                        n_tok,
                                        pos0,
                                        compute_logits ? rt->logits : NULL,
                                        false)) {
        return false;
    }
    if (rt->mtp_enabled) {
        if (!q36_mtp_catchup(s, tokens, n_tok, pos0, false)) return false;
    } else if (!q36_vulkan_update_last_h(rt, n_tok - 1u)) return false;
    if (compute_logits) {
        s->gpu_top2_valid = false;
        s->logits_host_valid = false;
        if (q36_gpu_top2_tensor(rt->top2, rt->logits, Q36_N_VOCAB)) {
            int32_t ids[2] = {-1, -1};
            if (!q36_gpu_tensor_read(rt->top2, 0, ids, sizeof(ids)))
                return false;
            s->gpu_top2[0] = ids[0];
            s->gpu_top2[1] = ids[1];
            s->gpu_top2_valid = ids[0] >= 0 && ids[1] >= 0;
        } else {
            if (!q36_gpu_tensor_read(
                    rt->logits, 0, s->logits,
                    (uint64_t)Q36_N_VOCAB * sizeof(*s->logits))) {
                return false;
            }
            s->logits_host_valid = true;
        }
    }
    return true;
}

static bool q36_forward_embeddings_vulkan(q36_session *s, const int *tokens,
                                           const float *embeddings,
                                           const uint32_t *positions,
                                           uint32_t n_tok, uint32_t pos0,
                                           bool compute_logits) {
    q36_vulkan_runtime *rt = s ? s->runtime : NULL;
    if (!rt || !q36_forward_tokens_vulkan_into(
            s, tokens, embeddings, positions, n_tok, pos0,
            compute_logits ? rt->logits : NULL, false) ||
        !q36_vulkan_update_last_h(rt, n_tok - 1u)) return false;
    if (compute_logits) {
        s->gpu_top2_valid = false;
        s->logits_host_valid = false;
    }
    return true;
}

static bool q36_forward_token_vulkan(q36_session *s, int token, uint32_t pos, bool compute_logits) {
    return q36_forward_tokens_vulkan(s, &token, 1, pos, compute_logits);
}

static uint64_t q36_vulkan_recurrent_conv_bytes(void) {
    return (uint64_t)(Q36_N_SSM_CONV - 1u) * Q36_N_SSM_CONV_DIM * sizeof(float);
}

static bool q36_vulkan_spec_frontier_copy(q36_vulkan_recurrent_cache *dst,
                                          const q36_vulkan_recurrent_cache *src) {
    if (!dst || !src || !dst->conv || !src->conv || !dst->state || !src->state) return false;
    if (!q36_gpu_tensor_copy(dst->conv, 0, src->conv, 0, q36_vulkan_recurrent_conv_bytes())) return false;
#ifdef Q36_METAL
    if (q36_gpu_tensor_bytes(dst->state) != q36_gpu_tensor_bytes(src->state) ||
        !q36_gpu_tensor_copy(dst->state, 0, src->state, 0,
                             q36_gpu_tensor_bytes(src->state))) return false;
#endif
    return true;
}

#ifndef Q36_METAL
/* Keep the frontier untouched; verification and rejection replay read it
 * directly while writing the other already allocated state buffer. */
static void q36_vulkan_spec_swap_states(q36_vulkan_runtime *rt) {
    for (uint32_t il = 0; il < Q36_N_LAYER; il++) {
        if (q36_layer_is_full_attention(il)) continue;
        q36_gpu_tensor *state = rt->recurrent[il].state;
        rt->recurrent[il].state = rt->spec_recurrent[il].state;
        rt->spec_recurrent[il].state = state;
    }
}
#endif

static bool q36_vulkan_spec_frontier_snapshot(q36_vulkan_runtime *rt) {
    if (!rt) return false;
    for (uint32_t il = 0; il < Q36_N_LAYER; il++) {
        if (q36_layer_is_full_attention(il) || !rt->recurrent[il].state) continue;
        if (!q36_vulkan_spec_frontier_copy(&rt->spec_recurrent[il], &rt->recurrent[il])) return false;
    }
#ifndef Q36_METAL
    q36_vulkan_spec_swap_states(rt);
#endif
    return true;
}

static bool q36_vulkan_spec_frontier_restore(q36_vulkan_runtime *rt) {
    if (!rt) return false;
    for (uint32_t il = 0; il < Q36_N_LAYER; il++) {
        if (q36_layer_is_full_attention(il) || !rt->recurrent[il].state) continue;
        if (!q36_vulkan_spec_frontier_copy(&rt->recurrent[il], &rt->spec_recurrent[il])) return false;
    }
#ifndef Q36_METAL
    q36_vulkan_spec_swap_states(rt);
#endif
    return true;
}

/* Rejection only invalidates recurrent state. The verifier already wrote
 * the accepted attention KV and logits. Replaying saved recurrent inputs
 * avoids reading the model weights a second time. */
static bool q36_vulkan_replay_recurrent(q36_session *s, uint32_t n_tok) {
    q36_vulkan_runtime *rt = s->runtime;
#ifdef Q36_METAL
    if (!q36_vulkan_spec_frontier_restore(rt)) return false;
#endif
    bool ok = true;
    q36_gpu_set_micro_batch(true);
    for (uint32_t il = 0; ok && il < Q36_N_LAYER; il++) {
        if (q36_layer_is_full_attention(il) || !rt->recurrent[il].state) continue;
        q36_gpu_tensor *rows[5];
        uint32_t widths[5] = {Q36_N_SSM_CONV_DIM, Q36_N_SSM_INNER,
            Q36_N_SSM_INNER, Q36_N_SSM_INNER, 2u * Q36_N_SSM_DT_RANK};
        uint64_t offset = 0;
        for (unsigned i = 0; i < 5; i++) {
            rows[i] = q36_gpu_tensor_view(rt->spec_inputs[il], offset,
                (uint64_t)n_tok * widths[i] * sizeof(float));
            if (!rows[i]) ok = false;
            offset += (uint64_t)Q36_MTP_VERIFY_MAX * widths[i] * sizeof(float);
        }
        uint32_t hist = Q36_N_SSM_CONV - 1u;
        uint64_t row_bytes = (uint64_t)Q36_N_SSM_CONV_DIM * sizeof(float);
        uint32_t tail = n_tok < hist ? n_tok : hist;
        if (ok && n_tok < hist)
            ok = q36_gpu_tensor_copy(rt->recurrent[il].conv, 0,
                    rt->spec_recurrent[il].conv, n_tok * row_bytes,
                    (hist - n_tok) * row_bytes);
        if (ok) ok = q36_gpu_tensor_copy(rt->recurrent[il].conv,
                          (hist - tail) * row_bytes, rows[0],
                          (n_tok - tail) * row_bytes, tail * row_bytes);
        if (ok) {
#ifndef Q36_METAL
            ok = q36_gpu_delta_net_decode_from_tensor(rt->recurrent[il].state,
                          rt->spec_recurrent[il].state,
                          rows[1], rows[2], rows[3], rows[4], rt->recur_proj,
                          Q36_N_SSM_DT_RANK, Q36_N_SSM_STATE, n_tok, false);
#else
            ok = q36_gpu_delta_net_decode_tensor(rt->recurrent[il].state,
                          rows[1], rows[2], rows[3], rows[4], rt->recur_proj,
                          Q36_N_SSM_DT_RANK, Q36_N_SSM_STATE, n_tok);
#endif
        }
        for (unsigned i = 0; i < 5; i++) q36_gpu_tensor_free(rows[i]);
    }
    q36_gpu_set_micro_batch(false);
    return ok;
}

static bool q36_vulkan_verify_suffix_tops(q36_session *s,
                                          const int *tokens,
                                          uint32_t n_tok,
                                          uint32_t pos0,
                                          int *row_tops, bool *target_saved) {
    q36_engine *e;
    q36_vulkan_runtime *rt;
    if (!s || !tokens || !target_saved || n_tok == 0 || n_tok > Q36_MTP_VERIFY_MAX) return false;
    e = s->engine;
    rt = (q36_vulkan_runtime *)s->runtime;
    if (!rt || !rt->spec_logits) return false;
    /* Other recurrent paths have different batch rounding. Verify their
     * rows with ordinary decode kernels and keep each normalized hidden. */
    bool serial = e->ssd_streaming || (Q36_MODEL_DENSE &&
                  !q36_gpu_gdn_front_supported(Q36_N_EMBD, Q36_N_SSM_GROUP, Q36_N_SSM_DT_RANK));
    if (!Q36_MODEL_DENSE) {
        const char *env = getenv("Q36_MOE_MTP_BATCH");
        if (env && env[0] == '0') serial = true;
        for (uint32_t il = 0; il < Q36_N_LAYER; il++) {
            const q36_layer_weights *l = &e->weights.layer[il];
            if (l->ffn_gate_exps->type != Q36_TENSOR_IQ2_XXS ||
                l->ffn_up_exps->type != Q36_TENSOR_IQ2_XXS ||
                l->ffn_down_exps->type != Q36_TENSOR_Q2_K ||
                l->ffn_gate_shexp->type != Q36_TENSOR_Q8_0 ||
                l->ffn_up_shexp->type != Q36_TENSOR_Q8_0 ||
                l->ffn_down_shexp->type != Q36_TENSOR_Q8_0) serial = true;
        }
    }
    *target_saved = serial;
    rt->spec_verifying = true;
    q36_gpu_set_micro_batch(!serial);
    {
        bool fwd = true;
        if (serial) {
            uint64_t row = (uint64_t)Q36_N_EMBD * sizeof(float);
            for (uint32_t i = 0; fwd && i < n_tok; i++) {
                rt->spec_row = i;
                q36_gpu_tensor *out = q36_vulkan_row(rt->spec_logits, i, Q36_N_VOCAB);
                fwd = out && q36_forward_tokens_vulkan_into(s, tokens + i, NULL, NULL,
                            1u, pos0 + i, out, false) &&
                       q36_gpu_tensor_copy(rt->mtp_target_h, (i + 1u) * row, rt->norm, 0, row);
                q36_gpu_tensor_free(out);
            }
        } else fwd = q36_forward_tokens_vulkan_into(s, tokens, NULL, NULL,
                                                  n_tok, pos0, NULL, false) &&
                   q36_gpu_tensor_matmul_scaled(&e->model,
                                                e->weights.output,
                                                rt->norm,
                                                rt->spec_logits,
                                                Q36_N_EMBD,
                                                Q36_N_VOCAB,
                                                n_tok,
                                                q36_tensor_scalar_or(&e->model, e->weights.output_scale, 1.0f));
        q36_gpu_set_micro_batch(false);
        rt->spec_verifying = false;
        rt->spec_row = 0;
        if (!fwd) return false;
    }
    if (q36_gpu_top2_rows_tensor(rt->top2, rt->spec_logits, Q36_N_VOCAB,
                                  n_tok, -1)) {
        return q36_gpu_tensor_read(rt->top2, 0, row_tops,
                                    2u * n_tok * sizeof(int32_t)) != 0;
    }
    for (uint32_t i = 0; i < n_tok; i++) {
        if (!q36_gpu_tensor_read(rt->spec_logits,
                                 (uint64_t)i * Q36_N_VOCAB * sizeof(*s->logits),
                                 s->logits,
                                 (uint64_t)Q36_N_VOCAB * sizeof(*s->logits))) return false;
        row_tops[2u * i] = sample_argmax_margin(s->logits, Q36_N_VOCAB, -1, NULL);
        row_tops[2u * i + 1u] = sample_argmax_margin(s->logits, Q36_N_VOCAB, row_tops[2u * i], NULL);
    }
    return true;
}

static bool q36_mtp_forward(q36_session *s, const int *tokens,
                             uint32_t n_tok, uint32_t pos,
                             const q36_gpu_tensor *h_in, bool logits) {
    q36_engine *e;
    q36_vulkan_runtime *rt;
    q36_mtp_weights *mw;
    q36_layer_weights *l;
    if (!s || !h_in) return false;
    e = s->engine;
    rt = (q36_vulkan_runtime *)s->runtime;
    if (!e || !e->mtp_ready || !rt || !rt->mtp_enabled || !s->mtp_logits) return false;
    mw = &e->mtp_weights;
    l = &mw->block;

    q36_gpu_tensor *stage = rt->embed_stage[rt->embed_flip++ & 1u];
    if (!q36_gpu_embed_tokens(&e->mtp_model, mw->token_embd, tokens, n_tok, stage)) return false;
    if (!q36_gpu_rms_norm_weight_rows_tensor(rt->next_hidden,
                                             stage,
                                             e->mtp_model.map,
                                             e->mtp_model.size,
                                             mw->enorm->abs_offset,
                                             Q36_N_EMBD,
                                             n_tok,
                                             Q36_RMS_EPS)) return false;
    if (!q36_gpu_rms_norm_weight_rows_tensor(rt->hidden,
                                             h_in,
                                             e->mtp_model.map,
                                             e->mtp_model.size,
                                             mw->hnorm->abs_offset,
                                             Q36_N_EMBD,
                                             n_tok,
                                             Q36_RMS_EPS)) return false;
    for (uint32_t t = 0; t < n_tok; t++) {
        uint64_t row = (uint64_t)Q36_N_EMBD * sizeof(float);
        if (!q36_gpu_tensor_copy(rt->mtp_concat, 2u * t * row, rt->next_hidden, t * row, row) ||
            !q36_gpu_tensor_copy(rt->mtp_concat, (2u * t + 1u) * row, rt->hidden, t * row, row)) return false;
    }
    if (!q36_gpu_tensor_matmul_scaled(&e->mtp_model,
                                      mw->eh_proj,
                                      rt->mtp_concat,
                                      rt->next_hidden,
                                      Q36_N_EMBD * 2u,
                                      Q36_N_EMBD,
                                      n_tok,
                                      1.0f)) return false;

    if (!q36_gpu_rms_norm_weight_rows_tensor(rt->norm,
                                             rt->next_hidden,
                                             e->mtp_model.map,
                                             e->mtp_model.size,
                                             l->attn_norm->abs_offset,
                                             Q36_N_EMBD,
                                             n_tok,
                                             Q36_RMS_EPS)) return false;
    if (!q36_forward_full_attn_vulkan_model(rt,
                                            &e->mtp_model,
                                            l,
                                            &rt->mtp_full,
                                            Q36_N_LAYER,
                                            pos,
                                            (uint32_t)((int32_t)pos + s->rope_delta),
                                            NULL,
                                            n_tok,
                                            rt->norm,
                                            rt->hidden, false, !logits)) return false;
    if (!logits) return true;
    if (!q36_gpu_add_tensor(rt->hidden, rt->hidden, rt->next_hidden, n_tok * Q36_N_EMBD)) return false;
    if (!q36_gpu_rms_norm_weight_rows_tensor(rt->norm,
                                             rt->hidden,
                                             e->mtp_model.map,
                                             e->mtp_model.size,
                                             l->post_attention_norm->abs_offset,
                                             Q36_N_EMBD,
                                             n_tok,
                                             Q36_RMS_EPS)) return false;
    if (!q36_forward_ffn_vulkan_model(rt,
                                      &e->mtp_model,
                                      l,
                                      e->mtp_expert_weights_scale,
                                      Q36_N_LAYER,
                                      n_tok,
                                      rt->norm,
                                      rt->next_hidden,
                                      false, false, NULL)) return false;
    if (!q36_gpu_add_tensor(rt->next_hidden, rt->hidden, rt->next_hidden, n_tok * Q36_N_EMBD)) return false;
    if (!q36_gpu_rms_norm_weight_rows_tensor(rt->norm,
                                             rt->next_hidden,
                                             e->mtp_model.map,
                                             e->mtp_model.size,
                                             mw->shared_head_norm->abs_offset,
                                             Q36_N_EMBD,
                                             n_tok,
                                             Q36_RMS_EPS)) return false;
    if (!q36_gpu_tensor_copy(rt->mtp_cur, 0, rt->norm, 0,
                             (uint64_t)Q36_N_EMBD * sizeof(float))) return false;
    return q36_gpu_tensor_matmul_scaled(&e->model, e->weights.output, rt->norm, rt->mtp_logits,
                                       Q36_N_EMBD, Q36_N_VOCAB, 1,
                                       q36_tensor_scalar_or(&e->model, e->weights.output_scale, 1.0f));
}

/* MTP pairs x[p] with the target's normalized h[p-1]. Rebuild its cache
 * from accepted target rows, replacing speculative KV after a rejection. */
static bool q36_mtp_catchup(q36_session *s, const int *tokens,
                             uint32_t n_tok, uint32_t pos, bool target_saved) {
    q36_vulkan_runtime *rt = s->runtime;
    uint64_t row = (uint64_t)Q36_N_EMBD * sizeof(float);
    if (!q36_gpu_tensor_copy(rt->mtp_target_h, 0, rt->last_h, 0, row) ||
        (!target_saved && !q36_gpu_tensor_copy(rt->mtp_target_h, row, rt->norm, 0, n_tok * row))) return false;
    /* Accepted blocks use the draft's decode arithmetic, including Q6_K. */
    q36_gpu_set_micro_batch(n_tok <= Q36_MTP_VERIFY_MAX);
    bool ok = q36_mtp_forward(s, tokens, n_tok, pos, rt->mtp_target_h, false);
    q36_gpu_set_micro_batch(false);
    return ok && q36_gpu_tensor_copy(rt->last_h, 0, rt->mtp_target_h, n_tok * row, row);
}

static bool q36_mtp_eval_vulkan(q36_session *s, int token, uint32_t pos,
                                const q36_gpu_tensor *h_in) {
    return q36_mtp_forward(s, &token, 1, pos, h_in, true);
}

static bool q36_mtp_pick(q36_session *s, int excluded_id, int *token, float *margin) {
    q36_vulkan_runtime *rt = s->runtime;
    if (q36_gpu_top2_rows_tensor(rt->top2, rt->mtp_logits, Q36_N_VOCAB, 1u, excluded_id)) {
        int32_t ids[2];
        float values[2];
        if (!q36_gpu_tensor_read(rt->top2, 0, ids, sizeof(ids)) || ids[0] < 0 || ids[1] < 0)
            return false;
        *token = ids[0];
        if (margin) {
            for (unsigned i = 0; i < 2; i++)
                if (!q36_gpu_tensor_read(rt->mtp_logits, (uint64_t)ids[i] * sizeof(float),
                                          values + i, sizeof(float))) return false;
            *margin = values[0] - values[1];
        }
        return true;
    }
    if (!q36_gpu_tensor_read(rt->mtp_logits, 0, s->mtp_logits,
                              (uint64_t)Q36_N_VOCAB * sizeof(float))) return false;
    *token = sample_argmax_margin(s->mtp_logits, Q36_N_VOCAB, excluded_id, margin);
    return true;
}

#endif

#include "q36_qwen4.inc"
enum { INK_DSPARK_MAX_PAUSE=12 };
#include "q36_muse.inc"
#include "q36_nemochonk.inc"
#include "q36_nemochonk_vision.inc"
#include "q36_muse_gpu.inc"
#include "q36_nemochonk_gpu.inc"
#include "q36_inkling.inc"
#include "q36_inkling_gpu.inc"

static bool q36_forward_token_cpu(q36_session *s, int token, uint32_t pos, bool compute_logits) {
#if !defined(Q36_NO_GPU) && !defined(Q36_METAL)
    if (s->engine->variant==Q36_VARIANT_MUSE && s->engine->backend==Q36_BACKEND_VULKAN)
        return muse_gpu_forward(s,&token,1,pos,compute_logits);
    if (s->engine->nc && s->engine->backend==Q36_BACKEND_VULKAN)
        return nc_gpu_forward(s,&token,1,pos,NULL,NULL,compute_logits ? s->logits : NULL);
    if (s->engine->ink && s->engine->backend==Q36_BACKEND_VULKAN)
        return ink_vk_forward(s,&token,NULL,1,pos,compute_logits);
#endif
    if (s->engine->nc) return nc_forward(s,token,pos,compute_logits);
    if (s->engine->variant==Q36_VARIANT_MUSE) return muse_forward(s,token,pos,compute_logits);
    if (s->engine->ink) return ink_forward(s, token, pos, compute_logits);
    if (q36_variant_is_qwen4(s->engine->variant)) return q36_q4_forward(s, token, pos, compute_logits);
    q36_engine *e;
    q36_cpu_runtime *rt;
    if (!s || !s->runtime) return false;
    e = s->engine;
    rt = (q36_cpu_runtime *)s->runtime;
    if (!q36_embed_token(e, token, rt->hidden)) {
        fprintf(stderr, "q36: embed failed for token=%d pos=%u\n", token, pos);
        return false;
    }
    for (uint32_t il = 0; il < Q36_N_LAYER; il++) {
        const q36_layer_weights *l = &e->weights.layer[il];
        if (!q36_dump_activation_cpu(s, Q36_DUMP_RESIDUAL_PRE, il, rt->hidden)) return false;
        q36_ref_rms_norm(rt->work0, rt->hidden, (const float *)(e->model.map + l->attn_norm->abs_offset), Q36_N_EMBD, Q36_RMS_EPS);
        if (!q36_dump_activation_cpu(s, Q36_DUMP_ATTN_NORM, il, rt->work0)) return false;
        if (l->kind == Q36_LAYER_FULL_ATTN) {
            if (!q36_forward_full_attn(e, l, il, pos, rt->work0, rt->next_hidden, rt)) {
                fprintf(stderr, "q36: full attention block failed for token=%d pos=%u layer=%u\n", token, pos, il);
                return false;
            }
        } else {
            if (!q36_forward_recurrent(e, l, il, rt->work0, rt->next_hidden, rt)) {
                fprintf(stderr, "q36: recurrent block failed for token=%d pos=%u layer=%u\n", token, pos, il);
                return false;
            }
        }
        q36_directional_steering_project_rows(rt->next_hidden,
                                               e->directional_steering_dirs,
                                               il,
                                               1,
                                               s->directional_steering_attn_scale);
        if (!q36_dump_activation_cpu(s, Q36_DUMP_ATTN_OUT, il, rt->next_hidden)) return false;
        if (!q36_all_finite(rt->next_hidden, Q36_N_EMBD)) {
            fprintf(stderr, "q36: non-finite attn output at token=%d pos=%u layer=%u kind=%s\n",
                    token, pos, il, l->kind == Q36_LAYER_FULL_ATTN ? "full" : "recurrent");
            return false;
        }
        for (uint32_t i = 0; i < Q36_N_EMBD; i++) rt->next_hidden[i] += rt->hidden[i];
        if (!q36_dump_activation_cpu(s, Q36_DUMP_RESIDUAL_ATTN, il, rt->next_hidden)) return false;
        q36_ref_rms_norm(rt->work0, rt->next_hidden, (const float *)(e->model.map + l->post_attention_norm->abs_offset), Q36_N_EMBD, Q36_RMS_EPS);
        if (!q36_dump_activation_cpu(s, Q36_DUMP_FFN_NORM, il, rt->work0)) return false;
        if (!q36_forward_ffn(e, l, rt->work0, rt->work1, rt)) {
            fprintf(stderr, "q36: ffn block failed for token=%d pos=%u layer=%u\n", token, pos, il);
            return false;
        }
        q36_directional_steering_project_rows(rt->work1,
                                               e->directional_steering_dirs,
                                               il,
                                               1,
                                               s->directional_steering_ffn_scale);
        if (!q36_dump_activation_cpu(s, Q36_DUMP_FFN_OUT, il, rt->work1)) return false;
        if (!q36_all_finite(rt->work1, Q36_N_EMBD)) {
            fprintf(stderr, "q36: non-finite ffn output at token=%d pos=%u layer=%u\n", token, pos, il);
            return false;
        }
        for (uint32_t i = 0; i < Q36_N_EMBD; i++) rt->hidden[i] = rt->next_hidden[i] + rt->work1[i];
        if (!q36_dump_activation_cpu(s, Q36_DUMP_RESIDUAL_POST, il, rt->hidden)) return false;
        if (!q36_all_finite(rt->hidden, Q36_N_EMBD)) {
            fprintf(stderr, "q36: non-finite hidden state at token=%d pos=%u layer=%u\n", token, pos, il);
            return false;
        }
    }
    q36_ref_rms_norm(rt->work0, rt->hidden, (const float *)(e->model.map + e->weights.output_norm->abs_offset), Q36_N_EMBD, Q36_RMS_EPS);
    if (!q36_dump_activation_cpu(s, Q36_DUMP_OUTPUT_NORM, Q36_N_LAYER - 1u, rt->work0)) return false;
    if (!q36_all_finite(rt->work0, Q36_N_EMBD)) {
        fprintf(stderr, "q36: non-finite output norm at token=%d pos=%u\n", token, pos);
        return false;
    }
    if (compute_logits) {
        if (!q36_tensor_matvec(e, e->weights.output, rt->work0, s->logits, rt->work1, Q36_N_EMBD, Q36_N_VOCAB)) {
            fprintf(stderr, "q36: output projection failed for token=%d pos=%u\n", token, pos);
            return false;
        }
        q36_scale_inplace(s->logits, Q36_N_VOCAB,
                          q36_tensor_scalar_or(&e->model, e->weights.output_scale, 1.0f));
        if (!q36_all_finite(s->logits, Q36_N_VOCAB)) {
            fprintf(stderr, "q36: non-finite logits at token=%d pos=%u\n", token, pos);
            return false;
        }
        s->logits_host_valid = true;
        s->gpu_top2_valid = false;
    }
    return true;
}

static uint64_t next_pow2(uint64_t n) {
    uint64_t p = 1;
    while (p < n) p <<= 1;
    return p;
}

static void table_init(str_i32_table *t, uint64_t expected) {
    t->cap = next_pow2(expected * 2 + 16);
    t->entry = xcalloc((size_t)t->cap, sizeof(t->entry[0]));
}

static void table_free(str_i32_table *t) {
    free(t->entry);
    memset(t, 0, sizeof(*t));
}

static void table_put(str_i32_table *t, q36_str key, int value) {
    uint64_t mask = t->cap - 1;
    uint64_t i = hash_bytes(key.ptr, key.len) & mask;
    while (t->entry[i].used) {
        if (q36_str_eq(t->entry[i].key, key)) {
            t->entry[i].value = value;
            return;
        }
        i = (i + 1) & mask;
    }
    t->entry[i].used = true;
    t->entry[i].key = key;
    t->entry[i].value = value;
}

static bool table_get(const str_i32_table *t, const char *ptr, uint64_t len, int *value) {
    uint64_t mask;
    uint64_t i;
    if (t->cap == 0) return false;
    mask = t->cap - 1;
    i = hash_bytes(ptr, len) & mask;
    while (t->entry[i].used) {
        q36_str key = t->entry[i].key;
        if (key.len == len && memcmp(key.ptr, ptr, len) == 0) {
            *value = t->entry[i].value;
            return true;
        }
        i = (i + 1) & mask;
    }
    return false;
}

static void utf8_put(char **p, uint32_t cp) {
    if (cp <= 0x7f) {
        *(*p)++ = (char)cp;
    } else if (cp <= 0x7ff) {
        *(*p)++ = (char)(0xc0 | (cp >> 6));
        *(*p)++ = (char)(0x80 | (cp & 0x3f));
    } else if (cp <= 0xffff) {
        *(*p)++ = (char)(0xe0 | (cp >> 12));
        *(*p)++ = (char)(0x80 | ((cp >> 6) & 0x3f));
        *(*p)++ = (char)(0x80 | (cp & 0x3f));
    } else {
        *(*p)++ = (char)(0xf0 | (cp >> 18));
        *(*p)++ = (char)(0x80 | ((cp >> 12) & 0x3f));
        *(*p)++ = (char)(0x80 | ((cp >> 6) & 0x3f));
        *(*p)++ = (char)(0x80 | (cp & 0x3f));
    }
}

static uint32_t gpt2_byte_to_codepoint(uint8_t b) {
    if ((b >= 33 && b <= 126) || (b >= 161 && b <= 172) || b >= 174) return b;
    {
        uint32_t n = 0;
        for (uint32_t x = 0; x < 256; x++) {
            if ((x >= 33 && x <= 126) || (x >= 161 && x <= 172) || x >= 174) continue;
            if (x == b) return 256 + n;
            n++;
        }
    }
    return b;
}

static char *byte_encode(q36_str in, uint64_t *out_len) {
    char *out = xmalloc((size_t)in.len * 4 + 1);
    char *p = out;
    for (uint64_t i = 0; i < in.len; i++) utf8_put(&p, gpt2_byte_to_codepoint((uint8_t)in.ptr[i]));
    *p = '\0';
    *out_len = (uint64_t)(p - out);
    return out;
}

static int utf8_len_from_first_byte(uint8_t c) {
    if (c < 0x80) return 1;
    if ((c & 0xe0) == 0xc0) return 2;
    if ((c & 0xf0) == 0xe0) return 3;
    if ((c & 0xf8) == 0xf0) return 4;
    return 1;
}

typedef struct {
    char *ptr;
    uint64_t len;
} owned_str;

static owned_str owned_copy(const char *ptr, uint64_t len) {
    owned_str s;
    s.ptr = xmalloc((size_t)len);
    memcpy(s.ptr, ptr, (size_t)len);
    s.len = len;
    return s;
}

static int bpe_rank(const q36_vocab *vocab, const owned_str *a, const owned_str *b) {
    uint64_t len = a->len + 1 + b->len;
    char stack[512];
    char *buf = len <= sizeof(stack) ? stack : xmalloc((size_t)len);
    int rank = -1;
    memcpy(buf, a->ptr, (size_t)a->len);
    buf[a->len] = ' ';
    memcpy(buf + a->len + 1, b->ptr, (size_t)b->len);
    table_get(&vocab->merge_rank, buf, len, &rank);
    if (buf != stack) free(buf);
    return rank;
}

static void bpe_emit_piece(const q36_vocab *vocab, q36_str raw_piece, token_vec *out) {
    uint64_t encoded_len = 0;
    char *encoded = byte_encode(raw_piece, &encoded_len);
    int whole;
    if ((vocab->inkling_tokenizer || vocab->qwen4_tokenizer) && table_get(&vocab->token_to_id, encoded, encoded_len, &whole)) {
        q36_tokens_push(out, whole);
        free(encoded);
        return;
    }
    int n_sym = 0;
    int cap_sym = 32;
    owned_str *sym = xcalloc((size_t)cap_sym, sizeof(sym[0]));

    for (uint64_t off = 0; off < encoded_len;) {
        int n = utf8_len_from_first_byte((uint8_t)encoded[off]);
        if (off + (uint64_t)n > encoded_len) n = 1;
        if (n_sym == cap_sym) {
            cap_sym *= 2;
            sym = xrealloc(sym, (size_t)cap_sym * sizeof(sym[0]));
        }
        sym[n_sym++] = owned_copy(encoded + off, (uint64_t)n);
        off += (uint64_t)n;
    }

    for (;;) {
        int best_i = -1;
        int best_rank = INT32_MAX;
        for (int i = 0; i + 1 < n_sym; i++) {
            int rank = bpe_rank(vocab, &sym[i], &sym[i + 1]);
            if (rank >= 0 && rank < best_rank) {
                best_rank = rank;
                best_i = i;
            }
        }
        if (best_i < 0) break;
        {
            owned_str merged;
            merged.len = sym[best_i].len + sym[best_i + 1].len;
            merged.ptr = xmalloc((size_t)merged.len);
            memcpy(merged.ptr, sym[best_i].ptr, (size_t)sym[best_i].len);
            memcpy(merged.ptr + sym[best_i].len, sym[best_i + 1].ptr, (size_t)sym[best_i + 1].len);
            free(sym[best_i].ptr);
            free(sym[best_i + 1].ptr);
            sym[best_i] = merged;
            for (int j = best_i + 1; j + 1 < n_sym; j++) sym[j] = sym[j + 1];
            n_sym--;
        }
    }

    for (int i = 0; i < n_sym; i++) {
        int token = -1;
        if (table_get(&vocab->token_to_id, sym[i].ptr, sym[i].len, &token)) {
            q36_tokens_push(out, token);
        } else {
            for (uint64_t j = 0; j < sym[i].len; j++) {
                if (table_get(&vocab->token_to_id, sym[i].ptr + j, 1, &token)) {
                    q36_tokens_push(out, token);
                }
            }
        }
        free(sym[i].ptr);
    }
    free(sym);
    free(encoded);
}

static uint64_t next_utf8_char(const char *s, uint64_t len, uint64_t pos) {
    int n = utf8_len_from_first_byte((uint8_t)s[pos]);
    if (pos + (uint64_t)n > len) n = 1;
    return pos + (uint64_t)n;
}

static bool ascii_newline(uint8_t c) {
    return c == '\n' || c == '\r';
}

static bool qwen_match_suffix(const char *s, uint64_t len, uint64_t pos, uint64_t *out_pos) {
    static const char *suffixes[] = {"'s", "'t", "'re", "'ve", "'m", "'ll", "'d"};
    if (pos >= len || s[pos] != '\'') return false;
    for (size_t i = 0; i < sizeof(suffixes) / sizeof(suffixes[0]); i++) {
        size_t n = strlen(suffixes[i]);
        if (pos + n > len) continue;
        if (strncasecmp(s + pos, suffixes[i], n) == 0) {
            *out_pos = pos + n;
            return true;
        }
    }
    return false;
}

#include "q36_bpe_unicode.inc"

static int vocab_lookup(const q36_vocab *vocab, const char *text) {
    int token = -1;
    if (!table_get(&vocab->token_to_id, text, strlen(text), &token)) {
        fprintf(stderr, "q36: required tokenizer token is missing: %s\n", text);
        exit(1);
    }
    return token;
}

static void vocab_load(q36_vocab *vocab, const q36_model *model) {
    q36_array_ref tokens;
    q36_array_ref token_types;
    q36_array_ref merges;
    q36_cursor c;
    q36_cursor types;
    int special_cap = 0;
    memset(vocab, 0, sizeof(*vocab));
    if (!model_get_array(model, "tokenizer.ggml.tokens", &tokens) || tokens.type != GGUF_VALUE_STRING || tokens.len > INT32_MAX) {
        q36_die("GGUF tokenizer token table is missing or invalid");
    }
    if (!model_get_array(model, "tokenizer.ggml.token_type", &token_types) ||
        token_types.type != GGUF_VALUE_INT32 || token_types.len != tokens.len) {
        q36_die("GGUF tokenizer token types are missing or invalid");
    }
    if (!model_get_array(model, "tokenizer.ggml.merges", &merges) || merges.type != GGUF_VALUE_STRING) {
        q36_die("GGUF tokenizer merge table is missing or invalid");
    }
    vocab->n_vocab = (int)tokens.len;
    vocab->token = xcalloc((size_t)vocab->n_vocab, sizeof(vocab->token[0]));
    table_init(&vocab->token_to_id, tokens.len);
    c = cursor_at(model, tokens.data_pos);
    types = cursor_at(model, token_types.data_pos);
    for (int i = 0; i < vocab->n_vocab; i++) {
        uint32_t type;
        if (!cursor_string(&c, &vocab->token[i])) q36_die(c.error);
        if (!cursor_u32(&types, &type)) q36_die(types.error);
        table_put(&vocab->token_to_id, vocab->token[i], i);
        if (type == 3 || type == 4) {
            if (vocab->n_special == special_cap) {
                special_cap = special_cap ? special_cap * 2 : 32;
                vocab->special = xrealloc(vocab->special,
                    (size_t)special_cap * sizeof(vocab->special[0]));
            }
            vocab->special[vocab->n_special++] =
                (q36_special_token){.text = vocab->token[i], .id = i};
        }
    }
    table_init(&vocab->merge_rank, merges.len);
    c = cursor_at(model, merges.data_pos);
    for (uint64_t i = 0; i < merges.len; i++) {
        q36_str merge;
        if (!cursor_string(&c, &merge)) q36_die(c.error);
        table_put(&vocab->merge_rank, merge, (int)i);
    }
    if (g_q36_shape.variant==Q36_VARIANT_NEMOCHONK) {
        if (vocab->n_vocab!=NC_VOCAB) q36_die("invalid NemoChonk vocabulary");
        vocab->tekken=vocab->inkling_tokenizer=true;
        vocab->add_bos=true;
        vocab->bos_id=vocab_lookup(vocab,"<s>");
        vocab->eos_id=vocab_lookup(vocab,"</s>");
        vocab->im_start_id=vocab_lookup(vocab,"[INST]");
        vocab->im_end_id=vocab_lookup(vocab,"[/INST]");
        vocab->think_start_id=vocab_lookup(vocab,"[THINK]");
        vocab->think_end_id=vocab_lookup(vocab,"[/THINK]");
        vocab->vision_start_id=vocab_lookup(vocab,"[IMG_BREAK]");
        vocab->vision_end_id=vocab_lookup(vocab,"[IMG_END]");
        vocab->image_pad_id=vocab_lookup(vocab,"[IMG]");
        vocab->video_pad_id=-1;
        config_expect_u32("tokenizer.ggml.bos_token_id",required_u32(model,"tokenizer.ggml.bos_token_id"),vocab->bos_id);
        config_expect_u32("tokenizer.ggml.eos_token_id",required_u32(model,"tokenizer.ggml.eos_token_id"),vocab->eos_id);
        return;
    }
    if (g_q36_shape.variant==Q36_VARIANT_MUSE) {
        if (vocab->n_vocab!=MUSE_VOCAB) q36_die("invalid Muse vocabulary");
        vocab->inkling_tokenizer=true;
        vocab->add_bos=true;
        vocab->bos_id=vocab_lookup(vocab,"<|begin_of_text|>");
        vocab->eos_id=vocab_lookup(vocab,"<|eot|>");
        vocab->im_start_id=vocab_lookup(vocab,"<|start|>");
        vocab->im_end_id=vocab_lookup(vocab,"<|eom|>");
        vocab->content_text_id=vocab_lookup(vocab,"<|message|>");
        vocab->think_start_id=vocab->think_end_id=-1;
        vocab->vision_start_id=vocab_lookup(vocab,"<|image_start|>");
        vocab->vision_end_id=vocab_lookup(vocab,"<|image_end|>");
        vocab->image_pad_id=vocab_lookup(vocab,"<|image|>");
        vocab->video_pad_id=-1;
        return;
    }
    if (g_q36_shape.variant == Q36_VARIANT_INKLING) {
        if ((uint32_t)vocab->n_vocab != Q36_N_VOCAB) q36_die("invalid Inkling vocabulary");
        vocab->inkling_tokenizer = true;
        vocab->bos_id = -1;
        vocab->eos_id = vocab_lookup(vocab, "<|content_model_end_sampling|>");
        config_expect_u32("tokenizer.ggml.eos_token_id",
            required_u32(model, "tokenizer.ggml.eos_token_id"), vocab->eos_id);
        vocab->im_start_id = vocab_lookup(vocab, "<|message_model|>");
        vocab->im_end_id = vocab_lookup(vocab, "<|end_message|>");
        vocab->content_text_id = vocab_lookup(vocab, "<|content_text|>");
        vocab->think_start_id = vocab_lookup(vocab, "<|content_thinking|>");
        vocab->think_end_id = vocab->im_end_id;
        vocab->vision_start_id = vocab_lookup(vocab, "<|content_image|>");
        vocab->vision_end_id = vocab->im_end_id;
        vocab->image_pad_id = vocab_lookup(vocab, "<|unused_200054|>");
        vocab->video_pad_id = -1;
        return;
    }
    vocab->qwen4_tokenizer = g_q36_shape.variant == Q36_VARIANT_QWEN4_35B;
    if (vocab->qwen4_tokenizer && (uint32_t)vocab->n_vocab != Q36_N_VOCAB)
        q36_die("invalid Qwen4 vocabulary");
    vocab->bos_id = vocab->qwen4_tokenizer ? -1 : (int)required_u32(model, "tokenizer.ggml.bos_token_id");
    vocab->eos_id = (int)required_u32(model, "tokenizer.ggml.eos_token_id");
    vocab->add_bos = model_get_bool(model, "tokenizer.ggml.add_bos_token", &vocab->add_bos) ? vocab->add_bos : false;
    vocab->im_start_id = vocab_lookup(vocab, "<|im_start|>");
    vocab->im_end_id = vocab_lookup(vocab, "<|im_end|>");
    vocab->think_start_id = vocab_lookup(vocab, "<think>");
    vocab->think_end_id = vocab_lookup(vocab, "</think>");
    vocab->vision_start_id = vocab_lookup(vocab, "<|vision_start|>");
    vocab->vision_end_id = vocab_lookup(vocab, "<|vision_end|>");
    vocab->image_pad_id = vocab_lookup(vocab, "<|image_pad|>");
    vocab->video_pad_id = vocab_lookup(vocab, "<|video_pad|>");
}

static void vocab_free(q36_vocab *vocab) {
    free(vocab->token);
    free(vocab->special);
    table_free(&vocab->token_to_id);
    table_free(&vocab->merge_rank);
    memset(vocab, 0, sizeof(*vocab));
}

void q36_tokenize_text(q36_engine *e, const char *text, q36_tokens *out) {
    bpe_tokenize_text(&e->vocab, text ? text : "", out);
}

static bool special_token_at(const q36_vocab *vocab, const char *p,
                             size_t remain, int *token, size_t *len) {
    for (int i = 0; i < vocab->n_special; i++) {
        const q36_special_token *special = &vocab->special[i];
        if (special->text.len <= remain &&
            !memcmp(p, special->text.ptr, special->text.len)) {
            *token = special->id;
            *len = (size_t)special->text.len;
            return true;
        }
    }
    return false;
}

static void tokenize_span(const q36_vocab *vocab, const char *p, size_t n, token_vec *out) {
    char *tmp;
    if (!n) return;
    tmp = xmalloc(n + 1);
    memcpy(tmp, p, n);
    tmp[n] = '\0';
    bpe_tokenize_text(vocab, tmp, out);
    free(tmp);
}

static void tokenize_rendered_chat_vocab(const q36_vocab *vocab, const char *text, token_vec *out) {
    const char *span;
    const char *p;
    const char *end;
    if (!text) text = "";
    span = text;
    p = text;
    end = text + strlen(text);
    while (p < end) {
        int token = -1;
        size_t len = 0;
        if (special_token_at(vocab, p, (size_t)(end - p), &token, &len)) {
            tokenize_span(vocab, span, (size_t)(p - span), out);
            q36_tokens_push(out, token);
            p += len;
            span = p;
            continue;
        }
        p++;
    }
    tokenize_span(vocab, span, (size_t)(end - span), out);
}

void q36_tokenize_rendered_chat(q36_engine *e, const char *text, q36_tokens *out) {
    tokenize_rendered_chat_vocab(&e->vocab, text, out);
}

void q36_chat_apply_thinking_control(const char *content, bool *thinking) {
    if (!content || !thinking) return;
    if (strstr(content, "<|think_off|>")) *thinking = false;
    else if (strstr(content, "<|think_on|>")) *thinking = true;
}

static char *q36_chat_content_text(const char *text, bool controls) {
    static const char think_off[] = "<|think_off|>";
    static const char think_on[] = "<|think_on|>";
    const char *remove = NULL;
    size_t remove_len = 0;
    const char *start = text ? text : "";
    const char *end = start + strlen(start);

    if (controls && strstr(start, think_off)) {
        remove = think_off;
        remove_len = sizeof(think_off) - 1;
    } else if (controls && strstr(start, think_on)) {
        remove = think_on;
        remove_len = sizeof(think_on) - 1;
    }

    char *plain = xmalloc((size_t)(end - start) + 1);
    size_t used = 0;
    while (remove) {
        const char *p = strstr(start, remove);
        if (!p) break;
        size_t n = (size_t)(p - start);
        memcpy(plain + used, start, n);
        used += n;
        start = p + remove_len;
    }
    size_t tail = (size_t)(end - start);
    memcpy(plain + used, start, tail + 1);
    start = plain;
    end = plain + used + tail;
    while (start < end && isspace((unsigned char)*start)) start++;
    while (end > start && isspace((unsigned char)end[-1])) end--;
    char *trimmed = xmalloc((size_t)(end - start) + 1);
    memcpy(trimmed, start, (size_t)(end - start));
    trimmed[end - start] = '\0';
    free(plain);
    return trimmed;
}

const char *q36_qwen4_effort(q36_think_mode mode) {
    switch (mode) {
    case Q36_THINK_NONE: return "off";
    case Q36_THINK_MINIMAL: case Q36_THINK_LOW: return "low";
    case Q36_THINK_MAX: case Q36_THINK_XHIGH: return "xhigh";
    default: return "high";
    }
}

/* The model takes its effort in a leading system message, including when
 * the caller supplied another system message. */
static void qwen4_effort_message(q36_engine *e, q36_tokens *tokens, const char *effort) {
    char text[96];
    snprintf(text,sizeof(text),"<|im_start|>system\nReasoning effort is set to %s.<|im_end|>\n",effort);
    q36_tokenize_rendered_chat(e,text,tokens);
}

#include "q36_muse_chat.inc"

void q36_chat_begin_mode(q36_engine *e, q36_tokens *tokens, q36_think_mode think_mode) {
    if (e->vocab.qwen4_tokenizer)
        qwen4_effort_message(e,tokens,q36_qwen4_effort(think_mode));
    if (e->vocab.add_bos && e->vocab.bos_id >= 0)
        q36_tokens_push(tokens, e->vocab.bos_id);
}

void q36_chat_begin(q36_engine *e, q36_tokens *tokens) {
    q36_chat_begin_mode(e, tokens, Q36_THINK_HIGH);
}

static void chat_append_open_role(q36_engine *e, token_vec *tokens, const char *role) {
    q36_tokenize_rendered_chat(e, "<|im_start|>", tokens);
    bpe_tokenize_text(&e->vocab, role, tokens);
    bpe_tokenize_text(&e->vocab, "\n", tokens);
}

static void chat_append_close_role(q36_engine *e, token_vec *tokens) {
    q36_tokenize_rendered_chat(e, "<|im_end|>", tokens);
    bpe_tokenize_text(&e->vocab, "\n", tokens);
}

static const char *ink_chat_role(const char *role) {
    return !strcmp(role, "system") ? "<|message_system|>" :
           !strcmp(role, "assistant") ? "<|message_model|>" :
           !strcmp(role, "user") ? "<|message_user|>" : "<|message_tool|>";
}

void q36_chat_append_max_effort_prefix(q36_engine *e, q36_tokens *tokens) {
    if (!e->vocab.inkling_tokenizer && !e->vocab.qwen4_tokenizer) bpe_tokenize_text(&e->vocab, Q36_REASONING_EFFORT_MAX_PREFIX, tokens);
}

void q36_chat_append_message(q36_engine *e, q36_tokens *tokens, const char *role, const char *content) {
    if (!role) role = "user";
    if (!content) content = "";
    if (!strcmp(role, "developer")) role = "system";
    if (e->nc) {
        bool user=!strcmp(role,"user"), system=!strcmp(role,"system");
        bool assistant=!strcmp(role,"assistant");
        if (!assistant)
            q36_tokens_push(tokens,vocab_lookup(&e->vocab,user ? "[INST]" :
                                system ? "[SYSTEM_PROMPT]" : "[TOOL_RESULTS]"));
        bpe_tokenize_text(&e->vocab,content,tokens);
        q36_tokens_push(tokens,assistant ? e->vocab.eos_id : vocab_lookup(&e->vocab,
                        user ? "[/INST]" : system ? "[/SYSTEM_PROMPT]" : "[/TOOL_RESULTS]"));
        return;
    }
    if (e->variant==Q36_VARIANT_MUSE) {
        muse_message(e,tokens,role,content);
        return;
    }
    if (e->vocab.qwen4_tokenizer) {
        bool tool = !strcmp(role,"tool") || !strcmp(role,"function");
        chat_append_open_role(e,tokens,tool ? "tool" : role);
        if (!strcmp(role,"assistant")) {
            q36_tokens_push(tokens,e->vocab.think_start_id);
            q36_tokens_push(tokens,e->vocab.think_end_id);
        }
        bpe_tokenize_text(&e->vocab,content,tokens);
        if (tool) bpe_tokenize_text(&e->vocab,"\n",tokens);
        chat_append_close_role(e,tokens);
        return;
    }
    if (e->ink) {
        q36_tokenize_rendered_chat(e,ink_chat_role(role),tokens);
        q36_tokenize_rendered_chat(e,"<|content_text|>",tokens);
        q36_tokenize_text(e,content,tokens);
        q36_tokens_push(tokens,e->vocab.im_end_id);
        if (!strcmp(role,"assistant")) q36_tokens_push(tokens,e->vocab.eos_id);
        return;
    }
    if (!strcmp(role, "tool") || !strcmp(role, "function")) {
        char *text = q36_chat_content_text(content, false);
        chat_append_open_role(e, tokens, "user");
        q36_tokenize_rendered_chat(e, "<tool_response>\n", tokens);
        q36_tokenize_text(e, text, tokens);
        q36_tokenize_rendered_chat(e, "\n</tool_response>", tokens);
        chat_append_close_role(e, tokens);
        free(text);
        return;
    }
    bool controls = !strcmp(role, "system") || !strcmp(role, "user");
    char *text = q36_chat_content_text(content, controls);
    if (!strcmp(role, "system") && !text[0]) {
        free(text);
        return;
    }
    chat_append_open_role(e, tokens, role);
    q36_tokenize_text(e, text, tokens);
    chat_append_close_role(e, tokens);
    free(text);
}

int q36_chat_append_multimodal_message(q36_engine *e, q36_tokens *tokens,
                                       const char *role, const char **parts,
                                       q36_vision_embedding *images, size_t image_count,
                                       q36_vision_span *spans, char *err, size_t errlen) {
    if (!e || !tokens || !role || !parts || (image_count && (!images || !spans)))
        goto invalid;
    for (size_t i = 0; i < image_count; i++) {
        if (!images[i].data || !images[i].token_count ||
            (uint64_t)images[i].grid_width * images[i].grid_height != images[i].token_count ||
            e->vocab.vision_start_id < 0 || e->vocab.vision_end_id < 0 || e->vocab.image_pad_id < 0)
            goto invalid;
    }
    if (!image_count) {
        q36_chat_append_message(e, tokens, role, parts[0]);
        return 1;
    }
    bool qwen4 = e->vocab.qwen4_tokenizer;
    bool tool = !strcmp(role, "tool") || (qwen4 && !strcmp(role, "function"));
    if (e->nc) {
        if (!tool && strcmp(role,"user")) goto invalid;
        q36_tokens_push(tokens,tool ? vocab_lookup(&e->vocab,"[TOOL_RESULTS]") : e->vocab.im_start_id);
        for (size_t i=0;i<=image_count;i++) {
            if (parts[i]) bpe_tokenize_text(&e->vocab,parts[i],tokens);
            if (i<image_count && !q36_prompt_append_vision(e,tokens,spans+i,images+i,err,errlen))
                return 0;
        }
        q36_tokens_push(tokens,tool ? vocab_lookup(&e->vocab,"[/TOOL_RESULTS]") : e->vocab.im_end_id);
        return 1;
    }
    if (e->variant == Q36_VARIANT_MUSE) {
        if (strcmp(role, "user")) goto invalid;
        muse_message_begin(e,tokens,role);
        for (size_t i=0;i<=image_count;i++) {
            if (parts[i]) muse_text(e,tokens,parts[i]);
            if (i<image_count && !q36_prompt_append_vision(e,tokens,spans+i,images+i,err,errlen))
                return 0;
        }
        q36_tokens_push(tokens,e->vocab.eos_id);
        return 1;
    }
    if (e->ink) {
        if (!tool && strcmp(role, "user")) goto invalid;
        for (size_t i = 0; i <= image_count; i++) {
            if (parts[i] && parts[i][0]) q36_chat_append_message(e, tokens, role, parts[i]);
            if (i == image_count) break;
            q36_tokenize_rendered_chat(e, ink_chat_role(role), tokens);
            if (!q36_prompt_append_vision(e, tokens, &spans[i], &images[i], err, errlen)) return 0;
        }
        return 1;
    }
    if (qwen4 && !strcmp(role, "developer")) role = "system";
    chat_append_open_role(e, tokens, tool ? (qwen4 ? "tool" : "user") : role);
    if (tool && !qwen4) q36_tokenize_rendered_chat(e, "<tool_response>\n", tokens);
    for (size_t i = 0; i <= image_count; i++) {
        if (parts[i]) q36_tokenize_text(e, parts[i], tokens);
        if (i < image_count && !q36_prompt_append_vision(e, tokens, &spans[i], &images[i], err, errlen))
            return 0;
    }
    if (tool) {
        if (qwen4) bpe_tokenize_text(&e->vocab, "\n", tokens);
        else q36_tokenize_rendered_chat(e, "\n</tool_response>", tokens);
    }
    chat_append_close_role(e, tokens);
    return 1;
invalid:
    if (err && errlen) snprintf(err, errlen, "invalid image observation");
    return 0;
}

int q36_chat_append_vision_message(q36_engine *e, q36_tokens *tokens,
                                    const char *role, const char *content,
                                    q36_vision_span *span,
                                    q36_vision_embedding *embedding,
                                    char *err, size_t errlen) {
    if (!e || !tokens || !span || !embedding) return 0;
    if (e->nc || e->variant == Q36_VARIANT_MUSE) {
        const char *parts[] = {NULL,content};
        return q36_chat_append_multimodal_message(e,tokens,role ? role : "user",
                                                  parts,embedding,1,span,err,errlen);
    }
    char *text = q36_chat_content_text(content, true);
    if (e->ink || e->vocab.qwen4_tokenizer) {
        const char *parts[] = {e->ink ? NULL : text, e->ink ? text : NULL};
        int ok = q36_chat_append_multimodal_message(e, tokens, role ? role : "user",
                                                   parts, embedding, 1, span, err, errlen);
        free(text);
        return ok;
    }
    chat_append_open_role(e, tokens, role ? role : "user");
    if (text[0]) q36_tokenize_text(e, text, tokens);
    free(text);
    if (!q36_prompt_append_vision(e, tokens, span, embedding, err, errlen))
        return 0;
    chat_append_close_role(e, tokens);
    return 1;
}

/* Keep the effort header intact. Supply a default only for plain text
 * reasoning chats without instructions from the caller. */
static int qwen4_default_instruction(q36_engine *e, const q36_tokens *chat,
                                     int old, q36_tokens *prefix, bool thinking) {
    if (chat->len <= old+1 || chat->v[old] != e->vocab.im_start_id) return old;
    if (thinking) {
        int user = vocab_lookup(&e->vocab,"user");
        int assistant = vocab_lookup(&e->vocab,"assistant");
        if (chat->v[old+1] != user) return old;
        for (int i = old+2; i < chat->len; i++) {
            if (chat->v[i] == e->vocab.vision_start_id) return old;
            if (chat->v[i] == e->vocab.im_start_id && i+1 < chat->len &&
                chat->v[i+1] != user && chat->v[i+1] != assistant) return old;
        }
    } else if (chat->v[old+1] != vocab_lookup(&e->vocab,"system")) return old;
    int start = prefix->len;
    q36_chat_append_message(e, prefix, "system",
        "You are a helpful assistant. Prefer the simplest interpretation supported by the user’s message.");
    if (!thinking) {
        /* Changing back to direct answers also drops the implicit message. */
        int n = prefix->len-start;
        if (old+n <= chat->len && !memcmp(chat->v+old,prefix->v+start,n*sizeof(int))) old += n;
        prefix->len = start;
    }
    return old;
}

int q36_chat_append_assistant_prefix(q36_engine *e, q36_tokens *tokens, q36_think_mode think_mode) {
    if (e->nc) {
        /* One settings block governs the whole conversation. A Tab change
         * must update it before the session checks the cached prefix. */
        int at=0;
        while (at<tokens->len && tokens->v[at]!=e->vocab.im_start_id) at++;
        if (at==tokens->len) return 0;
        int start=at;
        if (at && tokens->v[at-1]==vocab_lookup(&e->vocab,"[/MODEL_SETTINGS]")) {
            int open=vocab_lookup(&e->vocab,"[MODEL_SETTINGS]");
            while (start && tokens->v[start-1]!=open) start--;
            if (!start) return 0;
            start--;
        }
        q36_think_mode mode=q36_model_think_mode(e,think_mode);
        const char *level=mode==Q36_THINK_NONE ? "low" : q36_think_mode_name(mode);
        char text[96];
        snprintf(text,sizeof(text),"[MODEL_SETTINGS]{\"reasoning_effort\": \"%s\"}[/MODEL_SETTINGS]",level);
        q36_tokens prefix={0};
        q36_tokenize_rendered_chat(e,text,&prefix);
        int n=tokens->len, shift=prefix.len-(at-start);
        if (shift) {
            for (int j=0;j<shift;j++) q36_tokens_push(tokens,0);
            memmove(tokens->v+at+shift,tokens->v+at,(n-at)*sizeof(int));
            tokens->len=n+shift;
        }
        memcpy(tokens->v+start,prefix.v,prefix.len*sizeof(int));
        q36_tokens_free(&prefix);
        return shift;
    }
    if (e->variant==Q36_VARIANT_MUSE) {
        int shift=q36_muse_prepare_system(e,tokens,think_mode,NULL);
        q36_tokenize_rendered_chat(e,"<|start|>assistant",tokens);
        return shift;
    }
    if (e->vocab.qwen4_tokenizer) {
        static const char *efforts[] = {"high","off","low","xhigh"};
        const char *effort = q36_qwen4_effort(think_mode);
        int shift = 0;
        q36_tokens prefix = {0};
        for (size_t i = 0; i < sizeof(efforts)/sizeof(*efforts); i++) {
            prefix.len = 0;
            qwen4_effort_message(e,&prefix,efforts[i]);
            int old = prefix.len;
            if (tokens->len < old || memcmp(tokens->v,prefix.v,old*sizeof(int))) continue;
            bool same = !strcmp(efforts[i],effort);
            if (same && think_mode == Q36_THINK_NONE) break;
            if (!same) {
                prefix.len = 0;
                qwen4_effort_message(e,&prefix,effort);
            }
            old = qwen4_default_instruction(e,tokens,old,&prefix,think_mode != Q36_THINK_NONE);
            if (same && old == prefix.len) break;
            shift = prefix.len-old;
            int len = tokens->len;
            for (int j = old; j < prefix.len; j++) q36_tokens_push(tokens,0);
            memmove(tokens->v+prefix.len,tokens->v+old,(len-old)*sizeof(int));
            memcpy(tokens->v,prefix.v,prefix.len*sizeof(int));
            tokens->len = len+shift;
            break;
        }
        q36_tokens_free(&prefix);
        chat_append_open_role(e,tokens,"assistant");
        q36_tokens_push(tokens,e->vocab.think_start_id);
        if (think_mode == Q36_THINK_NONE) q36_tokens_push(tokens,e->vocab.think_end_id);
        return shift;
    }
    if (e->ink) {
        /* Emit the effort message between leading system messages and the
         * first user turn, as specified by the embedded chat template. */
        int system = vocab_lookup(&e->vocab,"<|message_system|>");
        int at = 0, prev = -1;
        while (at < tokens->len && tokens->v[at] == system) {
            prev = at++;
            while (at < tokens->len && tokens->v[at++] != e->vocab.im_end_id) {}
        }

        static const char *levels[] = {
            [Q36_THINK_NONE] = "0", [Q36_THINK_MINIMAL] = "0.1", [Q36_THINK_LOW] = "0.2",
            [Q36_THINK_MEDIUM] = "0.7", [Q36_THINK_HIGH] = "0.9", [Q36_THINK_XHIGH] = "0.99"
        };
        int level = q36_model_think_mode(e, think_mode);
        char effort[64];
        q36_tokens prefix = {0};
        int replace = 0;
        /* Later turns can change effort. Replace the previous template
         * message only if it exactly matches a native level. */
        for (int i = 0; prev >= 0 && i <= Q36_THINK_MINIMAL; i++) {
            if (!levels[i]) continue;
            prefix.len = 0;
            snprintf(effort,sizeof(effort),"Thinking effort level: %s",levels[i]);
            q36_chat_append_message(e,&prefix,"system",effort);
            if (at-prev != prefix.len || memcmp(tokens->v+prev,prefix.v,prefix.len*sizeof(int))) continue;
            if (i == level) { q36_tokens_free(&prefix); return 0; }
            replace = prefix.len;
            break;
        }
        prefix.len = 0;
        snprintf(effort,sizeof(effort),"Thinking effort level: %s",levels[level]);
        q36_chat_append_message(e,&prefix,"system",effort);
        int n = tokens->len;
        for (int i = replace; i < prefix.len; i++) q36_tokens_push(tokens,0);
        memmove(tokens->v+at-replace+prefix.len,tokens->v+at,(n-at)*sizeof(int));
        tokens->len = n-replace+prefix.len;
        at -= replace;
        memcpy(tokens->v+at,prefix.v,prefix.len*sizeof(int));
        q36_tokens_free(&prefix);
        return tokens->len - n;
    }
    chat_append_open_role(e, tokens, "assistant");
    if (think_mode == Q36_THINK_NONE) {
        q36_tokenize_rendered_chat(e, "<think>\n\n</think>\n\n", tokens);
        return 0;
    }
    q36_tokenize_rendered_chat(e, "<think>\n", tokens);
    if (think_mode == Q36_THINK_MAX) q36_chat_append_max_effort_prefix(e, tokens);
    return 0;
}

void q36_encode_chat_prompt(q36_engine *e, const char *system, const char *prompt, q36_think_mode think_mode, q36_tokens *out) {
    bool thinking = q36_think_mode_enabled(think_mode);
    q36_chat_apply_thinking_control(system, &thinking);
    q36_chat_apply_thinking_control(prompt, &thinking);
    if (!thinking) think_mode = Q36_THINK_NONE;
    else if (think_mode == Q36_THINK_NONE) think_mode = Q36_THINK_HIGH;
    q36_chat_begin_mode(e, out, think_mode);
    if (system && system[0]) q36_chat_append_message(e, out, "system", system);
    q36_chat_append_message(e, out, "user", prompt ? prompt : "");
    q36_chat_append_assistant_prefix(e, out, think_mode);
}

static void dump_tokens_fp(FILE *fp, const q36_vocab *vocab, const token_vec *tokens) {
    fprintf(fp, "[");
    for (int i = 0; i < tokens->len; i++) {
        if (i) fprintf(fp, ", ");
        fprintf(fp, "%d", tokens->v[i]);
    }
    fprintf(fp, "]\n");
    for (int i = 0; i < tokens->len; i++) {
        int id = tokens->v[i];
        if (id >= 0 && id < vocab->n_vocab) {
            fprintf(fp, "%6d  %.*s\n", id, (int)vocab->token[id].len, vocab->token[id].ptr);
        }
    }
}

static uint32_t utf8_decode_one(const char *s, uint64_t len, uint64_t *pos) {
    uint8_t c = (uint8_t)s[*pos];
    if (c < 0x80 || *pos + 1 >= len) {
        (*pos)++;
        return c;
    }
    if ((c & 0xe0) == 0xc0 && *pos + 1 < len) {
        uint32_t cp = ((uint32_t)(c & 0x1f) << 6) | ((uint8_t)s[*pos + 1] & 0x3f);
        *pos += 2;
        return cp;
    }
    if ((c & 0xf0) == 0xe0 && *pos + 2 < len) {
        uint32_t cp = ((uint32_t)(c & 0x0f) << 12) |
                      ((uint32_t)((uint8_t)s[*pos + 1] & 0x3f) << 6) |
                      ((uint8_t)s[*pos + 2] & 0x3f);
        *pos += 3;
        return cp;
    }
    if ((c & 0xf8) == 0xf0 && *pos + 3 < len) {
        uint32_t cp = ((uint32_t)(c & 0x07) << 18) |
                      ((uint32_t)((uint8_t)s[*pos + 1] & 0x3f) << 12) |
                      ((uint32_t)((uint8_t)s[*pos + 2] & 0x3f) << 6) |
                      ((uint8_t)s[*pos + 3] & 0x3f);
        *pos += 4;
        return cp;
    }
    (*pos)++;
    return c;
}

static int gpt2_codepoint_to_byte(uint32_t cp) {
    if ((cp >= 33 && cp <= 126) || (cp >= 161 && cp <= 172) || (cp >= 174 && cp <= 255)) return (int)cp;
    {
        uint32_t n = 0;
        for (uint32_t b = 0; b < 256; b++) {
            if ((b >= 33 && b <= 126) || (b >= 161 && b <= 172) || b >= 174) continue;
            if (cp == 256 + n) return (int)b;
            n++;
        }
    }
    return -1;
}

static bool vocab_token_is_literal_special(q36_str s) {
    return (s.len >= 2 && s.ptr[0] == '<' && s.ptr[1] == '|') ||
           q36_streq(s, "<think>") ||
           q36_streq(s, "</think>");
}

static char *token_piece_text(q36_str s, size_t *len) {
    size_t n = 0;
    uint64_t pos = 0;
    char *out = xmalloc((size_t)s.len + 1);
    if (vocab_token_is_literal_special(s)) {
        memcpy(out, s.ptr, (size_t)s.len);
        out[s.len] = '\0';
        if (len) *len = (size_t)s.len;
        return out;
    }
    while (pos < s.len) {
        uint32_t cp = utf8_decode_one(s.ptr, s.len, &pos);
        int b = gpt2_codepoint_to_byte(cp);
        if (b >= 0) out[n++] = (char)b;
    }
    out[n] = '\0';
    if (len) *len = n;
    return out;
}

char *q36_token_text(q36_engine *e, int token, size_t *len) {
    q36_str s = {0};
    if (e && token >= 0 && token < e->vocab.n_vocab) s = e->vocab.token[token];
    return token_piece_text(s, len);
}

static bool ordinary_piece(const q36_vocab *v, int id, q36_str *piece) {
    if (id < 0 || id >= v->n_vocab) return false;
    for (int i = 0; i < v->n_special && v->special[i].id <= id; i++)
        if (v->special[i].id == id) return false;
    *piece = v->token[id];
    return piece->len != 0;
}

/* Sampled text and a freshly encoded prompt can have different BPE splits.
 * Compare ordinary pieces in the vocabulary's byte alphabet. A control token
 * must match by ID at the same boundary, even when its spelling is identical
 * to literal user text. Only a token straddling the cut needs re-encoding. */
bool q36_tokens_join_prefix(q36_engine *e, const q36_tokens *prefix,
                            const q36_tokens *prompt, q36_tokens *out) {
    q36_str a = {0}, b = {0};
    int i = 0, j = 0;
    while (i < prefix->len || a.len) {
        if (!a.len && !b.len && j < prompt->len && prefix->v[i] == prompt->v[j]) {
            i++;
            j++;
            continue;
        }
        if (!a.len && !ordinary_piece(&e->vocab, prefix->v[i++], &a)) return false;
        if (!b.len && (j == prompt->len || !ordinary_piece(&e->vocab, prompt->v[j++], &b))) return false;
        size_t n = a.len < b.len ? a.len : b.len;
        if (memcmp(a.ptr, b.ptr, n)) return false;
        a.ptr += n;
        a.len -= n;
        b.ptr += n;
        b.len -= n;
    }
    if (!out) return true;
    q36_tokens_copy(out, prefix);
    if (b.len) {
        size_t len;
        char *tail = token_piece_text(b, &len);
        if (strlen(tail) != len) {
            free(tail);
            out->len = 0;
            return false;
        }
        q36_tokenize_text(e, tail, out);
        free(tail);
    }
    while (j < prompt->len) q36_tokens_push(out, prompt->v[j++]);
    return true;
}

/* Convert native chat framing only for display. Transcripts, logprobs and
 * checkpoint replay keep the model's original tokens. */
char *q36_chat_token_text(q36_engine *e, int token, bool show_thinking, bool *thinking, size_t *len) {
    if (!e || (!e->ink && !e->nc) || !thinking) return q36_token_text(e,token,len);
    const q36_vocab *v = &e->vocab;
    const char *piece = "";
    if (token == v->think_start_id) {
        if (show_thinking) piece = "<think>";
        *thinking = true;
    } else if (token == v->think_end_id || (e->ink && token == v->content_text_id)) {
        if (show_thinking && *thinking) piece = "</think>";
        *thinking = false;
    } else if (token != v->im_start_id && (show_thinking || !*thinking)) {
        return q36_token_text(e,token,len);
    }
    if (len) *len = strlen(piece);
    return q36_strdup(piece);
}

bool q36_engine_is_muse(q36_engine *e) { return e && e->variant==Q36_VARIANT_MUSE; }
bool q36_engine_is_inkling(q36_engine *e) { return e && e->ink; }
bool q36_engine_is_nemochonk(q36_engine *e) { return e && e->nc; }
int q36_token_think_start(q36_engine *e) { return e ? e->vocab.think_start_id : -1; }
int q36_token_think_end(q36_engine *e) { return e ? e->vocab.think_end_id : -1; }

int q36_token_eos(q36_engine *e) {
    return e ? e->vocab.eos_id : -1;
}

static int sample_argmax(const float *logits, uint32_t n_vocab) {
    int best = 0;
    float best_v = Q36_NEG_INF;
    for (uint32_t i = 0; i < n_vocab; i++) {
        float v = logits[i];
        if (v > best_v) {
            best_v = v;
            best = (int)i;
        }
    }
    return best;
}

#ifndef Q36_NO_GPU
static int sample_argmax_margin(const float *logits, uint32_t n_vocab, int excluded_id, float *margin) {
    int best = 0;
    float best_v = Q36_NEG_INF;
    float second_v = Q36_NEG_INF;
    for (uint32_t i = 0; i < n_vocab; i++) {
        if ((int)i == excluded_id) continue;
        float v = logits[i];
        if (v > best_v) {
            second_v = best_v;
            best_v = v;
            best = (int)i;
        } else if (v > second_v) {
            second_v = v;
        }
    }
    if (margin) *margin = best_v - second_v;
    return best;
}
#endif

typedef struct {
    int id;
    float logit;
    float prob;
} q36_sample_candidate;

static uint64_t q36_sample_rng_next(uint64_t *state) {
    uint64_t x = *state;
    if (x == 0) x = 0x9e3779b97f4a7c15ull;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *state = x;
    return x * 0x2545f4914f6cdd1dull;
}

static float q36_sample_rng_f32(uint64_t *state) {
    const uint64_t x = q36_sample_rng_next(state);
    return (float)((x >> 40) & 0xffffffu) / 16777216.0f;
}

static int q36_sample_candidate_cmp_desc(const void *a, const void *b) {
    const q36_sample_candidate *ca = (const q36_sample_candidate *)a;
    const q36_sample_candidate *cb = (const q36_sample_candidate *)b;
    return (cb->logit > ca->logit) - (cb->logit < ca->logit);
}

static int q36_sample_full_vocab(const float *logits, uint32_t n_vocab,
                                 float temperature, float top_p, float min_p,
                                 uint64_t *rng, float *prob_scratch) {
    float max_logit = Q36_NEG_INF;
    int best = 0;
    uint32_t finite = 0;
    for (uint32_t i = 0; i < n_vocab; i++) {
        const float v = logits[i];
        if (!isfinite(v)) continue;
        finite++;
        if (v > max_logit) {
            max_logit = v;
            best = (int)i;
        }
    }
    if (finite == 0) return sample_argmax(logits, n_vocab);

    if (top_p >= 1.0f) {
        float sum = 0.0f;
        const float min_rel = min_p > 0.0f ? min_p : 0.0f;
        if (min_rel > 1.0f) return best;

        /* Reject only values proven to fail the ordinary expf comparison.
         * The small retreat covers logf/expf boundary rounding. */
        float reject_scaled = Q36_NEG_INF;
        bool have_reject_scaled = false;
        if (min_rel > 0.0f && isfinite(min_rel)) {
            float cutoff = logf(min_rel);
            for (int i = 0; i < 8 && isfinite(cutoff); i++) {
                cutoff = nextafterf(cutoff, -FLT_MAX);
                if (expf(cutoff) < min_rel) {
                    reject_scaled = cutoff;
                    have_reject_scaled = true;
                    break;
                }
            }
        }

        for (uint32_t i = 0; i < n_vocab; i++) {
            const float v = logits[i];
            prob_scratch[i] = -1.0f;
            if (!isfinite(v)) continue;
            const float scaled = (v - max_logit) / temperature;
            if (have_reject_scaled && scaled <= reject_scaled) continue;
            const float p = expf(scaled);
            if (p < min_rel) continue;
            prob_scratch[i] = p;
            sum += p;
        }
        if (sum <= 0.0f || !isfinite(sum)) return best;
        float r = q36_sample_rng_f32(rng) * sum;
        for (uint32_t i = 0; i < n_vocab; i++) {
            const float p = prob_scratch[i];
            if (p < 0.0f) continue;
            r -= p;
            if (r <= 0.0f) return (int)i;
        }
        return best;
    }

    {
        uint32_t n = 0;
        float sum = 0.0f;
        q36_sample_candidate *cand = NULL;
        if (min_p > 0.0f && min_p <= 1.0f) {
            /* Normalization cancels in the min-p comparison. Keep the full
             * softmax sum, but sort only candidates that can survive. */
            for (uint32_t i = 0; i < n_vocab; i++) {
                const float v = logits[i];
                prob_scratch[i] = -1.0f;
                if (!isfinite(v)) continue;
                const float p = expf((v - max_logit) / temperature);
                prob_scratch[i] = p;
                sum += p;
            }
            if (sum <= 0.0f || !isfinite(sum)) return best;

            const float min_prob = (1.0f / sum) * min_p;
            for (uint32_t i = 0; i < n_vocab; i++) {
                const float p = prob_scratch[i];
                if (p < 0.0f || p / sum < min_prob) continue;
                n++;
            }
            if (n == 0) return best;
            cand = xmalloc((size_t)n * sizeof(cand[0]));
            uint32_t out = 0;
            for (uint32_t i = 0; i < n_vocab; i++) {
                const float p = prob_scratch[i];
                if (p < 0.0f || p / sum < min_prob) continue;
                cand[out++] = (q36_sample_candidate){
                    .id = (int)i, .logit = logits[i], .prob = p
                };
            }
        } else {
            cand = xmalloc((size_t)finite * sizeof(cand[0]));
            for (uint32_t i = 0; i < n_vocab; i++) {
                const float v = logits[i];
                if (!isfinite(v)) continue;
                const float p = expf((v - max_logit) / temperature);
                cand[n++] = (q36_sample_candidate){
                    .id = (int)i, .logit = v, .prob = p
                };
                sum += p;
            }
        }
        if (sum <= 0.0f || !isfinite(sum)) {
            free(cand);
            return best;
        }

        qsort(cand, (size_t)n, sizeof(cand[0]), q36_sample_candidate_cmp_desc);
        {
            const float min_prob = (cand[0].prob / sum) * (min_p > 0.0f ? min_p : 0.0f);
            float filtered_sum = 0.0f;
            uint32_t filtered = 0;
            for (uint32_t i = 0; i < n; i++) {
                const float p = cand[i].prob / sum;
                if (i > 0 && p < min_prob) break;
                filtered_sum += cand[i].prob;
                filtered++;
                if (filtered_sum / sum >= top_p) break;
            }
            if (filtered == 0) {
                free(cand);
                return best;
            }
            {
                float r = q36_sample_rng_f32(rng) * filtered_sum;
                for (uint32_t i = 0; i < filtered; i++) {
                    r -= cand[i].prob;
                    if (r <= 0.0f) {
                        const int id = cand[i].id;
                        free(cand);
                        return id;
                    }
                }
                {
                    const int id = cand[filtered - 1].id;
                    free(cand);
                    return id;
                }
            }
        }
    }
}

static int q36_sample_top_p_min_p(const float *logits, uint32_t n_vocab,
                                  float temperature, int top_k,
                                  float top_p, float min_p,
                                  uint64_t *rng, float *prob_scratch) {
    if (temperature <= 0.0f) return sample_argmax(logits, n_vocab);
    if (top_p <= 0.0f || top_p > 1.0f) top_p = 1.0f;
    if (min_p < 0.0f) min_p = 0.0f;
    if (top_k <= 0) {
        const bool owned_scratch = prob_scratch == NULL;
        if (owned_scratch) {
            prob_scratch = xmalloc((size_t)n_vocab * sizeof(prob_scratch[0]));
        }
        const int token = q36_sample_full_vocab(logits, n_vocab, temperature,
                                                top_p, min_p, rng, prob_scratch);
        if (owned_scratch) free(prob_scratch);
        return token;
    }
    if (top_k > 1024) top_k = 1024;
    if ((uint32_t)top_k > n_vocab) top_k = (int)n_vocab;

    {
        int ids[1024];
        float vals[1024];
        float probs[1024];
        int n = 0;
        for (uint32_t i = 0; i < n_vocab; i++) {
            float v = logits[i];
            if (!isfinite(v)) continue;
            if (n == top_k && v <= vals[n - 1]) continue;
            {
                int j = n < top_k ? n++ : n - 1;
                while (j > 0 && vals[j - 1] < v) {
                    vals[j] = vals[j - 1];
                    ids[j] = ids[j - 1];
                    j--;
                }
                vals[j] = v;
                ids[j] = (int)i;
            }
        }
        if (n == 0) return sample_argmax(logits, n_vocab);

        {
            const float max_logit = vals[0];
            float sum = 0.0f;
            for (int i = 0; i < n; i++) {
                probs[i] = expf((vals[i] - max_logit) / temperature);
                sum += probs[i];
            }
            if (sum <= 0.0f || !isfinite(sum)) return ids[0];

            {
                const float min_prob = (probs[0] / sum) * min_p;
                float filtered_sum = 0.0f;
                int filtered = 0;
                for (int i = 0; i < n; i++) {
                    float p = probs[i] / sum;
                    if (i > 0 && p < min_prob) break;
                    filtered_sum += probs[i];
                    filtered++;
                    if (filtered_sum / sum >= top_p) break;
                }
                if (filtered <= 0) return ids[0];

                {
                    float r = q36_sample_rng_f32(rng) * filtered_sum;
                    for (int i = 0; i < filtered; i++) {
                        r -= probs[i];
                        if (r <= 0.0f) return ids[i];
                    }
                }
                return ids[filtered - 1];
            }
        }
    }
}

static int q36_sample_logits_penalized(float *logits, uint32_t n_vocab,
                                       float temperature, int top_k,
                                       float top_p, float min_p,
                                       const int *tokens, int n_tokens,
                                       float presence_penalty,
                                       float frequency_penalty,
                                       uint64_t *rng, float *scratch) {
    if (!tokens || n_tokens <= 0 ||
        (presence_penalty == 0.0f && frequency_penalty == 0.0f)) {
        return q36_sample_top_p_min_p(logits, n_vocab, temperature, top_k,
                                      top_p, min_p, rng, scratch);
    }

    memset(scratch, 0, (size_t)n_vocab * sizeof(scratch[0]));
    for (int i = 0; i < n_tokens; i++) {
        int token = tokens[i];
        if (token < 0 || (uint32_t)token >= n_vocab) continue;
        if (scratch[token] == 0.0f) logits[token] -= presence_penalty;
        scratch[token] += 1.0f;
        logits[token] -= frequency_penalty;
    }
    int sampled = q36_sample_top_p_min_p(logits, n_vocab, temperature, top_k,
                                         top_p, min_p, rng, scratch);
    memset(scratch, 0, (size_t)n_vocab * sizeof(scratch[0]));
    for (int i = 0; i < n_tokens; i++) {
        int token = tokens[i];
        if (token < 0 || (uint32_t)token >= n_vocab) continue;
        if (scratch[token] == 0.0f) logits[token] += presence_penalty;
        scratch[token] += 1.0f;
        logits[token] += frequency_penalty;
    }
    return sampled;
}

#ifdef Q36_TEST_HOOKS
int q36_test_sample_logits(const float *logits, uint32_t n_vocab,
                           float temperature, int top_k,
                           float top_p, float min_p, uint64_t *rng,
                           float *prob_scratch) {
    if (!logits || !rng || n_vocab == 0) return -1;
    return q36_sample_top_p_min_p(logits, n_vocab, temperature, top_k,
                                  top_p, min_p, rng, prob_scratch);
}

int q36_test_sample_logits_penalized(float *logits, uint32_t n_vocab,
                                     float temperature, int top_k,
                                     float top_p, float min_p,
                                     const int *tokens, int n_tokens,
                                     float presence_penalty,
                                     float frequency_penalty,
                                     uint64_t *rng, float *prob_scratch) {
    if (!logits || !rng || !prob_scratch || n_vocab == 0) return -1;
    return q36_sample_logits_penalized(
        logits, n_vocab, temperature, top_k, top_p, min_p,
        tokens, n_tokens, presence_penalty, frequency_penalty,
        rng, prob_scratch);
}

uint32_t q36_test_kv_next_cap(uint32_t cap, uint32_t need, uint32_t limit) {
    return q36_kv_next_cap(cap, need, limit);
}
#endif

/* Install before creating sessions. A coordinator keeps its host copy for
 * new connections. The worker releases the bank when the route closes. */
bool q36_engine_set_steering_bank(q36_engine *e, float *dirs) {
#ifndef Q36_NO_GPU
    q36_gpu_tensor_free(e->directional_steering_gpu);
    e->directional_steering_gpu = NULL;
#endif
    free(e->directional_steering_dirs);
    e->directional_steering_dirs = dirs;
    e->directional_steering_hash = e->directional_steering_layers = 0;
    if (!dirs) return true;
    uint32_t layers = q36_activation_layers(e);
    size_t count = (size_t)layers * Q36_N_EMBD;
    size_t bytes = count * sizeof(float);
    if (!q36_all_finite(dirs, count)) return false;
    /* A sparse bank should only dispatch work on the selected layers. */
    for (uint32_t il = 0; il < layers; il++) {
        const float *row = e->directional_steering_dirs + il * Q36_N_EMBD;
        for (uint32_t i = 0; i < Q36_N_EMBD; i++) {
            if (row[i] == 0) continue;
            e->directional_steering_layers |= UINT64_C(1) << il;
            break;
        }
    }
    e->directional_steering_hash = hash_bytes(e->directional_steering_dirs, bytes);
#ifndef Q36_NO_GPU
    if (q36_backend_uses_graph(e->backend)) {
        e->directional_steering_gpu = q36_gpu_tensor_alloc(bytes);
        if (!e->directional_steering_gpu ||
            !q36_gpu_tensor_write(e->directional_steering_gpu, 0,
                                  e->directional_steering_dirs, bytes)) {
            fprintf(stderr, "q36: failed to upload directional steering vectors\n");
            return false;
        }
        if (e->distributed.role != Q36_DISTRIBUTED_COORDINATOR) {
            free(e->directional_steering_dirs);
            e->directional_steering_dirs = NULL;
        }
    }
#endif
    return true;
}

static bool q36_load_directional_steering(q36_engine *e) {
    uint64_t count;
    uint64_t bytes;
    struct stat st;
    FILE *fp;
    if (!e) return false;
    if (!isfinite(e->directional_steering_attn_scale) ||
        !isfinite(e->directional_steering_ffn_scale) ||
        fabsf(e->directional_steering_attn_scale) > 100.0f ||
        fabsf(e->directional_steering_ffn_scale) > 100.0f) {
        fprintf(stderr, "q36: steering scales must be between -100 and 100\n");
        return false;
    }
    if (!e->directional_steering_file || !e->directional_steering_file[0]) {
        if (e->directional_steering_attn_scale == 0.0f &&
            e->directional_steering_ffn_scale == 0.0f) return true;
        fprintf(stderr, "q36: directional steering needs --dir-steering-file\n");
        return false;
    }
    uint32_t layers = q36_activation_layers(e);
    count = (uint64_t)layers * Q36_N_EMBD;
    bytes = count * sizeof(float);
    fp = fopen(e->directional_steering_file, "rb");
    if (!fp) {
        fprintf(stderr, "q36: failed to open directional steering file %s: %s\n",
                e->directional_steering_file, strerror(errno));
        return false;
    }
    if (fstat(fileno(fp), &st) != 0 || st.st_size < 0 || (uint64_t)st.st_size != bytes) {
        fprintf(stderr,
                "q36: directional steering file must contain exactly %u x %u f32 values (%" PRIu64 " bytes)\n",
                layers, Q36_N_EMBD, bytes);
        fclose(fp);
        return false;
    }
    float *dirs = xmalloc((size_t)bytes);
    bool ok = fread(dirs, sizeof(float), (size_t)count, fp) == count;
    if (fclose(fp) != 0) ok = false;
    if (!ok) free(dirs);
    if (!ok || !q36_engine_set_steering_bank(e, dirs)) {
        fprintf(stderr, "q36: failed to load directional steering vectors from %s\n",
                e->directional_steering_file);
        return false;
    }
    fprintf(stderr, "q36: directional steering enabled: %s attn=%g ffn=%g\n",
            e->directional_steering_file,
            (double)e->directional_steering_attn_scale,
            (double)e->directional_steering_ffn_scale);
    return true;
}

static bool q36_load_activation_dump(q36_engine *e) {
    const char *prefix = getenv("Q36_GRAPH_DUMP_PREFIX");
    if (!prefix || !prefix[0]) return true;
    e->activation_dump_prefix = q36_strdup(prefix);
    e->activation_dump_layer = -1;
    e->activation_dump_pos = -1;
    const char *name = getenv("Q36_GRAPH_DUMP_NAME");
    char *names = q36_strdup(name && name[0] ? name : "ffn_out");
    char *save = NULL;
    bool ok = true;
    for (char *part = strtok_r(names, ",", &save); part; part = strtok_r(NULL, ",", &save)) {
        uint32_t mask = 0;
        if (!strcmp(part, "all")) mask = (1u << Q36_DUMP_COUNT) - 1u;
        for (uint32_t k = 0; k < Q36_DUMP_COUNT; k++)
            if (!strcmp(part, q36_dump_names[k])) mask |= 1u << k;
        if (!mask) ok = false;
        e->activation_dump_mask |= mask;
    }
    free(names);
    if (!ok || !e->activation_dump_mask) {
        fprintf(stderr, "q36: unknown Q36_GRAPH_DUMP_NAME; use all or comma-separated residual_pre,attn_norm,attn_out,residual_attn,ffn_norm,ffn_out,residual_post,output_norm\n");
        return false;
    }
    const char *vars[] = {"Q36_GRAPH_DUMP_LAYER", "Q36_GRAPH_DUMP_POS"};
    int *values[] = {&e->activation_dump_layer, &e->activation_dump_pos};
    for (int i = 0; i < 2; i++) {
        const char *text = getenv(vars[i]);
        if (!text || !text[0]) continue;
        if (!strcmp(text, "all")) { *values[i] = i ? -2 : -1; continue; }
        if (i && !strcmp(text, "last")) continue;
        char *end = NULL;
        errno = 0;
        long n = strtol(text, &end, 10);
        long limit = i ? INT32_MAX : (long)q36_activation_layers(e) - 1;
        if (errno || *end || n < 0 || n > limit) {
            fprintf(stderr, "q36: invalid %s: %s\n", vars[i], text);
            return false;
        }
        *values[i] = (int)n;
    }
    for (uint32_t k = 0; k < Q36_DUMP_COUNT; k++) {
        if (e->activation_dump_mask & (1u << k))
            e->activation_dump_slot[k] = (int)e->activation_dump_slots++;
    }
#ifndef Q36_NO_GPU
    if (q36_backend_uses_graph(e->backend) && !q36_variant_is_qwen4(e->variant)) {
        e->activation_dump_gpu = q36_gpu_tensor_alloc(
                (uint64_t)e->activation_dump_slots * q36_activation_layers(e) *
                Q36_N_EMBD * sizeof(float));
        if (!e->activation_dump_gpu) return false;
    }
#endif
    return true;
}

static bool q36_load_vision(q36_engine *e, const char *path) {
    if (!path || !path[0]) return true;
    bool qwen4 = e->variant == Q36_VARIANT_QWEN4_35B;
    if (q36_variant_is_qwen4(e->variant) && (!qwen4 || e->backend != Q36_BACKEND_VULKAN)) {
        fprintf(stderr, "q36: vision on this model requires Qwen4-35B-A3B with Vulkan\n");
        return false;
    }
    q36_model *m = &e->vision_model;
    model_open(m, path, false);
    if (e->nc) {
        if (!nc_vision_open(e)) {
            fprintf(stderr,"q36: expected NemoChonk Nano Pixtral F16 vision projector\n");
            return false;
        }
        e->vision_ready=true;
        fprintf(stderr,"q36: streaming NemoChonk vision weights from %s\n",path);
        return true;
    }
    if (e->variant == Q36_VARIANT_MUSE) {
        if (!muse_vision_open(e)) {
            fprintf(stderr, "q36: expected Muse Glimmer 1.5 Q4_K_M vision projector\n");
            return false;
        }
        e->vision_ready = true;
        fprintf(stderr, "q36: streaming Muse vision weights from %s\n", path);
        return true;
    }
    q36_str arch, projector;
    q36_tensor *projection = model_find_tensor(m, "mm.2.weight");
    if (!model_get_string(m, "general.architecture", &arch) || !q36_streq(arch, "clip") ||
        !model_get_string(m, e->ink ? "clip.vision.projector_type" : "clip.projector_type", &projector) ||
        !q36_streq(projector, e->ink ? "inkling2v" : "qwen3vl_merger") ||
        !projection || projection->type != Q36_TENSOR_F16 || projection->ndim != 2 ||
        projection->dim[0] != (e->ink ? INK_V_FF : 4608u) || projection->dim[1] != Q36_N_EMBD) {
        fprintf(stderr, "q36: vision sidecar does not match the language model\n");
        return false;
    }
#ifdef MADV_RANDOM
    madvise((void *)m->map, (size_t)m->size, MADV_RANDOM);
#endif
    q36_model_drop_pages(m);
    if (qwen4) {
        model_get_u32(&e->model, "qwen4exp.ple.image_token_id", &e->vision_ple_token);
        if (!e->vision_ple_token)
            e->vision_ple_token = required_u32(&e->model, "qwen4exp.ple.eos_token_id");
        if (e->vision_ple_token >= Q36_N_VOCAB) {
            fprintf(stderr, "q36: invalid Qwen4 vision n-gram token\n");
            return false;
        }
    }
#if !defined(Q36_NO_GPU) && !defined(Q36_METAL)
    if (!qwen4 && !q36_dist_enabled(&e->distributed) && e->backend == Q36_BACKEND_VULKAN &&
        !q36_gpu_vision_stream_init(m->max_tensor_bytes)) {
        fprintf(stderr, "q36: unable to allocate streamed vision weight buffer\n");
        return false;
    }
#endif
    e->vision_ready = true;
    fprintf(stderr, "q36: vision sidecar mapped from disk: %s\n", path);
    return true;
}

bool q36_engine_check_context(const q36_engine *e,int ctx) {
    if (!e || ctx<=0 || ctx>e->context_limit+1) return false;
    if (!e->autotomy || !Q36_MODEL_DENSE) return true;
    q36_context_memory mem=context_memory(e,e->backend,ctx,e->prefill_cap_override,
            e->hybrid_kv ? Q36_KV_CACHE_AUTO : e->cache_type_k,
            e->hybrid_kv ? Q36_KV_CACHE_AUTO : e->cache_type_v,0);
    if (mem.total_bytes<=e->dense_session_limit) return true;
    fprintf(stderr,"q36: requested context of %d tokens is too large for %s "
                   "(%.1f MiB per session without MTP, %.1f MiB available). Reduce --ctx.\n",
            ctx,g_q36_shape.name,mem.total_bytes/1048576.,e->dense_session_limit/1048576.);
    return false;
}

#ifndef Q36_NO_GPU
#ifndef Q36_METAL
/* Use the same target tensors and alignment as the Vulkan arena. Save the
 * budget before binding the draft so /ctx can reuse it without counting MTP. */
static uint64_t q36_autotomy_dense_budget(const q36_engine *e,uint64_t room) {
    for (uint64_t i=0;i<e->model.n_tensors;i++) {
        const q36_tensor *t=e->model.tensors+i;
        if (q36_vulkan_prewarm_skip_tensor(e,t)) continue;
        uint64_t bytes=(t->bytes+255)&~255ull;
        if (bytes>room) return 0;
        room-=bytes;
    }
    return room/e->planned_sessions;
}

static bool q36_autotomy_prepare_dense(q36_engine *e) {
    if (!e->autotomy || !Q36_MODEL_DENSE) return true;
    e->dense_session_limit=q36_autotomy_dense_budget(e,q36_gpu_autotomy_available());
    return q36_engine_check_context(e,e->context_size);
}

/* Size from the live heap after the fixed weights are in place. If the
 * entire model fits, the scratch layer is itself the last resident bank.
 * With a partial fit, leave space for the frequency-based cache. */
static bool q36_autotomy_prepare_experts(q36_engine *e) {
    bool q4=e->variant==Q36_VARIANT_QWEN4_35B;
    unsigned first=e->ssd_streaming_full_layers;
    if (first>=Q36_N_LAYER) return first==Q36_N_LAYER;
    q36_gpu_stream_expert_table table[Q36_MAX_LAYER]={0};
    uint64_t max[3]={0},full=0;
    for (unsigned il=0;il<Q36_N_LAYER;il++) {
        q36_layer_weights *l=e->weights.layer+il;
        q36_gpu_stream_expert_table *t=table+il;
        if (e->ink) {
            /* Inkling stores gate and up together in one expert row. */
            *t=(q36_gpu_stream_expert_table){.model_map=e->model.map,.model_size=e->model.size,
                .layer=il,.n_total_expert=Q36_N_EXPERT,.gate_offset=l->ffn_gate_exps->abs_offset,
                .down_offset=l->ffn_down_exps->abs_offset,.gate_type=l->ffn_gate_exps->type,
                .down_type=l->ffn_down_exps->type,.gate_expert_bytes=l->ffn_gate_exps->bytes/Q36_N_EXPERT,
                .down_expert_bytes=l->ffn_down_exps->bytes/Q36_N_EXPERT};
        } else *t=q36_stream_expert_table_make(&e->model,l,il);
        const q36_tensor *w[]={l->ffn_gate_exps,l->ffn_up_exps,l->ffn_down_exps};
        for (unsigned i=0;i<3;i++) if (w[i]) {
            uint64_t bytes=w[i]->bytes/Q36_N_EXPERT;
            if (max[i]<bytes) max[i]=bytes;
            if (il+1<Q36_N_LAYER) full+=w[i]->bytes;
            if (q36_gpu_inkling_packed() && q36_vulkan_pack_weight(e,w[i])) {
                unsigned type=w[i]->type;
                unsigned block=type==8 || type==20 ? 32 : type==40 ? 64 : 256;
                t->packed_blocks[i]=w[i]->dim[0]/block;
            }
        }
    }
    uint64_t stride=max[0]+max[1]+max[2];
    if (!stride) return false;
    q36_gpu_qwen4_stream_cache_layout(max[0],max[1],max[2]);
    unsigned slots=(Q36_N_LAYER-first)*Q36_N_EXPERT;
    uint64_t limit=e->ssd_streaming_cache_bytes ? e->ssd_streaming_cache_bytes/stride :
                   e->ssd_streaming_cache_experts;
    bool manual=e->ssd_streaming_cache_bytes || e->ssd_streaming_cache_experts ||
        e->ssd_streaming_preload_experts || e->ssd_streaming_full_layers_set;
    if (manual && (limit || e->ssd_streaming_cache_bytes)) {
        if (limit<Q36_N_EXPERT_USED) {
            fprintf(stderr,"q36: --autotomy requires at least %u expert slots\n",Q36_N_EXPERT_USED);
            return false;
        }
        if (limit<slots) slots=limit;
    }
    q36_gpu_set_streaming_expert_cache_budget(slots);
    q36_gpu_set_streaming_full_layers(first);
    if (!q36_gpu_autotomy_init(table,Q36_N_LAYER)) return false;
    if (manual) return true;
    unsigned ctx=q36_autotomy_initial(e->context_size);
    if (q4 && ctx>256) ctx=256;
    unsigned batch=q4 ? q36_q4_gpu_prefill_cap(e) : e->ink ? ink_vk_batch(e->prefill_cap_override) : q36_engine_gpu_prefill_cap(e);
    q36_context_memory mem=q36_engine_context_memory(e,ctx,batch);
    uint64_t reserve=mem.total_bytes;
    if (e->mtp_ready) reserve+=mem.compressed_bytes+(32ull<<20);
    if (reserve>UINT64_MAX/e->planned_sessions) return false;
    reserve*=e->planned_sessions;
    uint64_t room=q36_gpu_autotomy_available();
    if (room<=reserve) return true;
    room-=reserve;
    /* Every streamed layer shares the remaining slots. Keep at least a
     * quarter of its experts hot when the model exceeds the live heap. */
    unsigned pinned=0;
    while (pinned<Q36_N_LAYER) {
        q36_gpu_stream_expert_table t=table[pinned];
        uint64_t bytes=(t.gate_expert_bytes+t.up_expert_bytes+t.down_expert_bytes)*Q36_N_EXPERT;
        bool last=pinned+1==Q36_N_LAYER;
        uint64_t spare=room>=full ? 0 : (Q36_N_LAYER-pinned-1)*Q36_N_EXPERT*stride/4;
        if ((!last && (bytes+spare>room || bytes+reserve>q36_gpu_autotomy_available())) ||
            !q36_gpu_autotomy_pin(pinned,last)) break;
        if (!last) { room-=bytes; full-=bytes; }
        pinned++;
    }
    fprintf(stderr,"q36: autotomy %u/%u routed layers fully resident, KV grows from %u rows\n",
            pinned,Q36_N_LAYER,ctx);
    return true;
}
#endif

static bool q36_gpu_prepare_model_weights(q36_engine *e) {
    q36_gpu_set_ssd_streaming(e->ssd_streaming);
    if (!q36_engine_configure_streaming_auto_cache(e)) {
        return false;
    }
    if (e->ssd_streaming_full_layers > Q36_N_LAYER) {
        fprintf(stderr, "q36: --ssd-streaming-full-layers must be between 0 and %u\n",
                Q36_N_LAYER);
        return false;
    }
    if (e->ssd_streaming && e->ssd_streaming_full_layers != 0) {
        uint32_t reserve = 0;
        uint64_t resident_bytes = 0;
        if (!q36_streaming_full_layer_budget(&e->weights,
                                              e->ssd_streaming_full_layers,
                                              &reserve,
                                              &resident_bytes)) {
            fprintf(stderr, "q36: SSD streaming full-layer byte accounting failed\n");
            return false;
        }
        if ((uint64_t)reserve + Q36_N_EXPERT > e->ssd_streaming_cache_experts) {
            uint32_t old = e->ssd_streaming_full_layers;
            e->ssd_streaming_full_layers = e->ssd_streaming_cache_experts > Q36_N_EXPERT ?
                (e->ssd_streaming_cache_experts - Q36_N_EXPERT) / Q36_N_EXPERT : 0;
            if (!q36_streaming_full_layer_budget(&e->weights, e->ssd_streaming_full_layers,
                                                  &reserve, &resident_bytes)) {
                return false;
            }
            fprintf(stderr, "q36: SSD full layers reduced %u -> %u for runtime headroom\n",
                    old, e->ssd_streaming_full_layers);
        }
        e->ssd_streaming_cache_experts -= (uint32_t)reserve;
        fprintf(stderr,
                "q36: SSD streaming keeps %u full routed layers resident "
                "(%.2f GiB); dynamic cache %u experts\n",
                e->ssd_streaming_full_layers,
                (double)resident_bytes / 1073741824.0,
                e->ssd_streaming_cache_experts);
    } else if (e->ssd_streaming && e->ssd_streaming_full_layers_set) {
        fprintf(stderr, "q36: SSD streaming full resident layers disabled\n");
    }
    q36_gpu_set_streaming_full_layers(e->ssd_streaming ?
                                      e->ssd_streaming_full_layers : 0);
    q36_gpu_set_streaming_expert_cache_budget(e->ssd_streaming_cache_experts);
#ifdef Q36_METAL
    q36_streaming_lock_static_weights(e);
#endif
    if (e->ssd_streaming) {
        uint64_t slab_gate_bytes = 0, slab_up_bytes = 0;
        uint64_t slab_down_bytes = 0, slab_expert_bytes = 0;
        if (q36_streaming_routed_expert_layout(
                &e->weights, &slab_gate_bytes, &slab_up_bytes,
                &slab_down_bytes, &slab_expert_bytes)) {
#ifndef Q36_METAL
            if (e->variant==Q36_VARIANT_QWEN4_35B)
                q36_gpu_qwen4_stream_cache_layout(slab_gate_bytes,slab_up_bytes,slab_down_bytes);
            else
#endif
                q36_gpu_set_streaming_expert_cache_layout(slab_gate_bytes,slab_up_bytes,slab_down_bytes);
            uint32_t routed = 0;
            for (uint32_t il = 0; il < Q36_N_LAYER; il++) {
                const q36_layer_weights *l = &e->weights.layer[il];
                if (!l->ffn_gate_exps || !l->ffn_up_exps || !l->ffn_down_exps) continue;
                routed++;
            }
            uint32_t cache_floor = 2u * routed * Q36_N_EXPERT_USED;
            if (e->ssd_streaming_cache_experts < cache_floor) {
                fprintf(stderr,
                        "q36: WARNING: SSD streaming cache has %u experts; %u are recommended to retain two decode routes per cacheable layer\n",
                        e->ssd_streaming_cache_experts, cache_floor);
            }
        }
    }
    if (!q36_vulkan_set_model_spans(e) ||
        !q36_gpu_set_model_fd(e->model.fd)) {
        return false;
    }
#ifdef Q36_METAL
    if (e->ssd_streaming && e->ssd_streaming_full_layers != 0) {
        for (uint32_t il = 0;
             il < e->ssd_streaming_full_layers; il++) {
            q36_gpu_stream_expert_table table =
                q36_stream_expert_table_make(
                    &e->model, &e->weights.layer[il], il);
            if (!q36_gpu_stream_expert_cache_load_layer(&table)) {
                fprintf(stderr,
                        "q36: Metal failed to load full resident routed layer %u\n",
                        il);
                return false;
            }
        }
    }
#endif
    bool cached = q36_vulkan_prewarm_weights(e);
    if ((!cached && (e->autotomy || e->variant == Q36_VARIANT_QWEN4_35B || e->variant == Q36_VARIANT_MUSE ||
                    (q36_dist_enabled(&e->distributed) && !e->ssd_streaming))) ||
        !q36_gpu_finish_model_cache()) {
        fprintf(stderr, "q36: unable to make assigned model weights resident\n");
        return false;
    }
#ifndef Q36_METAL
    if (q36_autotomy_experts(e) && !q36_autotomy_prepare_experts(e)) return false;
#endif
    if (!q36_engine_seed_streaming_expert_cache(e)) {
        return false;
    }
    return true;
}
#endif

int q36_engine_open(q36_engine **out, const q36_engine_options *opt) {
    q36_engine *e;
    if (!out || !opt || !opt->model_path || !opt->model_path[0]) return 1;
    *out = NULL;
    char dist_err[256] = {0};
    if (q36_dist_prepare_engine_options(&opt->distributed, NULL, dist_err, sizeof(dist_err))) {
        fprintf(stderr, "q36: %s\n", dist_err);
        return 1;
    }
#ifdef Q36_NO_GPU
    if (q36_backend_uses_graph(opt->backend)) return 1;
#else
#if defined(Q36_METAL) && !defined(Q36_METAL_TEST_COMPAT)
    if (opt->backend == Q36_BACKEND_VULKAN) {
        fprintf(stderr, "q36: Vulkan was requested from a Metal binary; use --metal or rebuild with 'make gpu'\n");
        return 1;
    }
#elif !defined(Q36_METAL)
    if (opt->backend == Q36_BACKEND_METAL) {
        fprintf(stderr, "q36: Metal was requested from a Vulkan binary; use --vulkan or build with 'make metal'\n");
        return 1;
    }
#endif
    if (q36_backend_uses_graph(opt->backend) && !q36_gpu_init()) return 1;
#endif
    e = xcalloc(1, sizeof(*e));
    e->distributed = opt->distributed;
    e->model.fd = -1;
    e->mtp_model.fd = -1;
    e->vision_model.fd = -1;
#if defined(Q36_METAL) && defined(Q36_METAL_TEST_COMPAT)
    /* The GPU ABI is shared by both native runtimes.  Normalize legacy
     * Vulkan-named test callers to the backend linked into this binary. */
    e->backend = q36_backend_uses_graph(opt->backend)
        ? Q36_BACKEND_METAL : opt->backend;
#else
    e->backend = opt->backend;
#endif
    e->n_threads = q36_resolve_thread_count(opt->n_threads);
    e->cpu_prefill_cap = opt->prefill_chunk ? opt->prefill_chunk : q36_default_cpu_prefill_cap();
    e->prefill_cap_override = opt->prefill_chunk;
    e->context_size = opt->context_size > 0 ? opt->context_size : 4096;
    e->planned_sessions = opt->session_count > 0 ? (uint32_t)opt->session_count : 1;
    e->cache_type_k = opt->cache_type_k;
    e->cache_type_v = opt->cache_type_v;
    e->power_percent = opt->power_percent > 0 ? opt->power_percent : 100;
    e->autotomy = opt->autotomy;
    e->ssd_streaming = opt->ssd_streaming;
    e->ssd_streaming_cold = opt->ssd_streaming_cold;
    e->ssd_streaming_full_layers_set = opt->ssd_streaming_full_layers_set;
    e->ssd_streaming_cache_experts = opt->ssd_streaming_cache_experts;
    e->ssd_streaming_full_layers = opt->ssd_streaming_full_layers;
    e->ssd_streaming_cache_bytes = opt->ssd_streaming_cache_bytes;
    e->ssd_streaming_preload_experts = opt->ssd_streaming_preload_experts;
    e->mtp_draft_tokens = opt->mtp_draft_tokens > 0 ? opt->mtp_draft_tokens : 1;
    if (e->mtp_draft_tokens > Q36_MTP_MAX_DRAFT) e->mtp_draft_tokens = Q36_MTP_MAX_DRAFT;
    e->mtp_margin = opt->mtp_margin >= 0.0f ? opt->mtp_margin : 0.0f;
    if (opt->directional_steering_file && opt->directional_steering_file[0]) {
        e->directional_steering_file = q36_strdup(opt->directional_steering_file);
    }
    e->directional_steering_attn_scale = opt->directional_steering_attn;
    e->directional_steering_ffn_scale = opt->directional_steering_ffn;
    if (opt->simulate_used_memory_bytes != 0 &&
        !q36_ssd_memory_lock_acquire(&e->simulated_memory,
                                     opt->simulate_used_memory_bytes)) {
        q36_engine_close(e);
        return 1;
    }
    model_open(&e->model, opt->model_path, q36_backend_uses_graph(opt->backend));
    {
        q36_str name = {0};
        if (model_get_string(&e->model, "general.name", &name)) {
            e->gsq_rco = q36_str_contains(name, "GSQ-RCO");
        }
    }
    config_validate_model(&e->model);
    e->context_limit = model_context_limit(&e->model);
    if (opt->context_size > e->context_limit) {
        fprintf(stderr, "q36: requested context %d exceeds the %s limit of %d tokens\n",
                opt->context_size, g_q36_shape.name, e->context_limit);
        q36_engine_close(e);
        return 1;
    }
    bool use_mtp=opt->mtp_path && (g_q36_shape.variant!=Q36_VARIANT_NEMOCHONK ||
                                  (e->mtp_draft_tokens>1 && !getenv("Q36_MTP_SPEC_DISABLE")));
    e->layer_start = 0;
    e->layer_end = Q36_N_LAYER - 1u;
    if (q36_dist_enabled(&e->distributed)) {
        if (opt->directional_steering_file &&
            (g_q36_shape.variant != Q36_VARIANT_QWEN4_35B ||
             e->distributed.role != Q36_DISTRIBUTED_COORDINATOR)) {
            fprintf(stderr, "q36: pipeline steering requires --dir-steering-file on the Qwen4 coordinator only\n");
            q36_engine_close(e);
            return 1;
        }
        e->layer_start = e->distributed.layers.start;
        e->layer_end = e->distributed.layers.has_output ? Q36_N_LAYER - 1u : e->distributed.layers.end;
        if (e->layer_start > e->layer_end || e->layer_end >= Q36_N_LAYER ||
            (e->distributed.role == Q36_DISTRIBUTED_COORDINATOR &&
             (e->layer_start != 0 || e->distributed.layers.has_output || e->layer_end + 1u >= Q36_N_LAYER)) ||
            (e->distributed.role == Q36_DISTRIBUTED_WORKER &&
             (e->layer_start == 0 || !e->distributed.layers.has_output)) ||
            (use_mtp && (opt->distributed.role != Q36_DISTRIBUTED_COORDINATOR ||
                opt->backend != Q36_BACKEND_VULKAN || opt->ssd_streaming)) ||
            (opt->vision_path && (opt->distributed.role != Q36_DISTRIBUTED_COORDINATOR ||
                opt->backend != Q36_BACKEND_VULKAN)) ||
            opt->ssd_streaming_full_layers) {
            fprintf(stderr, "q36: pipeline requires a prefix coordinator and suffix/output worker; MTP requires a resident Vulkan coordinator, vision requires a Vulkan coordinator, and full-layer streaming is unavailable\n");
            q36_engine_close(e);
            return 1;
        }
    }
    e->variant = g_q36_shape.variant;
    if (e->autotomy) {
        if (e->backend!=Q36_BACKEND_VULKAN || q36_dist_enabled(&e->distributed)) {
            fprintf(stderr,"q36: --autotomy requires single-device Vulkan\n");
            q36_engine_close(e);
            return 1;
        }
#if !defined(Q36_NO_GPU) && !defined(Q36_METAL)
        q36_gpu_set_uma_reserve(256ull<<20);
        if (e->variant==Q36_VARIANT_NEMOCHONK || e->variant==Q36_VARIANT_FLASH_NEXT) e->ssd_streaming=true;
        /* Keep the resident graph and its selected precision. Only routed
         * weight fetches use the SSD cache. */
        if (q36_autotomy_experts(e)) e->ssd_streaming=false;
#endif
    }
    e->display_name = g_q36_shape.name;
    e->hybrid_kv = q36_resolve_kv(e->backend, &e->cache_type_k, &e->cache_type_v);
    if (q36_variant_is_qwen4(e->variant) && e->backend == Q36_BACKEND_CPU &&
        (e->cache_type_k != Q36_KV_CACHE_F16 || e->cache_type_v != Q36_KV_CACHE_F16)) {
        fprintf(stderr,"q36: qwen4exp CPU requires f16 K and V caches\n");
        q36_engine_close(e);
        return 1;
    }
    if (!q36_load_directional_steering(e) || !q36_load_activation_dump(e)) {
        q36_engine_close(e);
        return 1;
    }
    if (e->variant==Q36_VARIANT_NEMOCHONK) {
        bool vk=e->backend==Q36_BACKEND_VULKAN;
        if (q36_dist_enabled(&e->distributed) && e->ssd_streaming) {
            fprintf(stderr,"q36: NemoChonk pipelines require two resident stages. Remove --ssd-streaming on both boards.\n");
            q36_engine_close(e);
            return 1;
        }
        if (e->distributed.mtp_worker || (use_mtp && (!vk || e->activation_dump_prefix ||
            e->distributed.role==Q36_DISTRIBUTED_WORKER || !strcmp(opt->mtp_path,opt->model_path)))) {
            fprintf(stderr,"q36: NemoChonk MTP needs a separate head on the Vulkan coordinator or SSD engine without activation dumps\n");
            q36_engine_close(e);
            return 1;
        }
        if (e->backend==Q36_BACKEND_METAL || (opt->vision_path && !vk) ||
            (e->ssd_streaming || q36_dist_enabled(&e->distributed))!=vk || opt->directional_steering_file ||
            e->ssd_streaming_full_layers || e->ssd_streaming_preload_experts ||
            (!vk && (e->cache_type_k!=Q36_KV_CACHE_F16 || e->cache_type_v!=Q36_KV_CACHE_F16))) {
            fprintf(stderr,"q36: NemoChonk requires CPU text inference, streamed Vulkan or a Vulkan pipeline\n");
            q36_engine_close(e);
            return 1;
        }
        nc_bind(e);
        if (!q36_load_vision(e,opt->vision_path)) {
            q36_engine_close(e);
            return 1;
        }
#if !defined(Q36_NO_GPU) && !defined(Q36_METAL)
        if (vk) {
            if (use_mtp) {
                model_open(&e->mtp_model,opt->mtp_path,true);
                q36_engine *draft=e->nc_draft=xcalloc(1,sizeof(*draft));
                draft->autotomy=e->autotomy;
                if (!nc_head_bind(draft,&e->mtp_model) || draft->model.n_tensors!=27) {
                    fprintf(stderr,"q36: expected a shared-table Nano IQ2_XXS MTP head\n");
                    q36_engine_close(e);
                    return 1;
                }
                if (e->ssd_streaming) {
                    e->mtp_draft_tokens=2;
                    if (!e->mtp_margin) e->mtp_margin=3;
                }
                fprintf(stderr,"q36: NemoChonk MTP %s, one-token lookahead\n",opt->mtp_path);
            }
            /* A resident pair can start the suffix while the prefix board
             * works on the next chunk. SSD batches favor expert reuse. */
            if (!e->ssd_streaming && !e->prefill_cap_override)
                e->prefill_cap_override=q36_parse_env_u32("Q36_VK_PREFILL_CHUNK",64);
            if (e->distributed.role==Q36_DISTRIBUTED_COORDINATOR && !e->distributed.prefill_window)
                e->distributed.prefill_window=3;
            e->cache_type_k=e->cache_type_v=Q36_KV_CACHE_E4M3;
            if (!nc_gpu_open(e)) {
                fprintf(stderr,"q36: unable to allocate NemoChonk weights or expert cache\n");
                q36_engine_close(e);
                return 1;
            }
        }
#endif
        vocab_load(&e->vocab,&e->model);
        e->routed_quant_bits=2;
        e->cpu_prefill_cap=1;
        q36_cpu_threads_reserve(e->n_threads);
        if (q36_dist_enabled(&e->distributed)) {
            q36_dist_model_info info;
            q36_engine_distributed_info(e,&info);
            if (q36_dist_engine_open(&e->dist,e,&e->distributed,&info)) {
                q36_engine_close(e);
                return 1;
            }
        }
        *out=e;
        return 0;
    }
    if (e->variant == Q36_VARIANT_MUSE) {
        if (e->backend==Q36_BACKEND_METAL || ((opt->mtp_path || opt->vision_path) && e->backend!=Q36_BACKEND_VULKAN) ||
            e->ssd_streaming || q36_dist_enabled(&e->distributed) ||
            !q36_kv_cache_row_bytes(e->cache_type_k,MUSE_K) ||
            !q36_kv_cache_row_bytes(e->cache_type_v,MUSE_K)) {
            fprintf(stderr,"q36: unsupported Muse engine options\n");
            q36_engine_close(e);
            return 1;
        }
        vocab_load(&e->vocab,&e->model);
        muse_bind(e);
        if (!q36_load_vision(e,opt->vision_path)) {
            q36_engine_close(e);
            return 1;
        }
        e->routed_quant_bits=3;
#if !defined(Q36_NO_GPU) && !defined(Q36_METAL)
        if (e->backend==Q36_BACKEND_VULKAN) {
            q36_gpu_set_dense_model(true);
            q36_gpu_set_dense_prefill_exact(false);
            if (!q36_autotomy_prepare_dense(e) || !q36_gpu_prepare_model_weights(e)) {
                q36_engine_close(e);
                return 1;
            }
            if (opt->mtp_path) {
                if (!muse_dflash_bind(e,opt->mtp_path) && !q36_autotomy_draft_fallback(e)) {
                    fprintf(stderr,"q36: cannot load Muse DFlash2 head %s\n",opt->mtp_path);
                    q36_engine_close(e);
                    return 1;
                }
            }
            if (e->dflash) {
                int limit=e->mtp_margin>0 ? DF_MAX : 4;
                if (e->mtp_draft_tokens>limit) e->mtp_draft_tokens=limit;
                g_q36_shape.dflash_width=e->mtp_draft_tokens;
                e->mtp_ready=true;
                fprintf(stderr,"q36: Muse DFlash2 head loaded: %s (draft=%d)\n",opt->mtp_path,e->mtp_draft_tokens);
            }
        }
#endif
        e->cpu_prefill_cap=1;
        q36_cpu_threads_reserve(e->n_threads);
        *out=e;
        return 0;
    }
    if (e->variant == Q36_VARIANT_INKLING) {
        if (e->backend == Q36_BACKEND_METAL ||
            ((opt->vision_path || opt->mtp_path) && e->backend != Q36_BACKEND_VULKAN) ||
            e->ssd_streaming ||
            q36_dist_enabled(&e->distributed) || !q36_kv_cache_row_bytes(e->cache_type_k,32) ||
            !q36_kv_cache_row_bytes(e->cache_type_v,32)) {
            fprintf(stderr, "q36: unsupported Inkling engine options\n");
            q36_engine_close(e);
            return 1;
        }
        vocab_load(&e->vocab, &e->model);
        e->ink = ink_bind(&e->model);
        e->routed_quant_bits = q36_quant_bits_from_type(e->ink->layer[0].gate_up->type);
        if (!q36_load_vision(e, opt->vision_path)) {
            q36_engine_close(e);
            return 1;
        }

#if !defined(Q36_NO_GPU) && !defined(Q36_METAL)
        if (e->backend == Q36_BACKEND_VULKAN) {
            if (opt->mtp_path && !ink_dspark_bind(e,opt->mtp_path)) {
                fprintf(stderr,"q36: Inkling requires a separate 333 MB DSpark head and a compatible single-board Vulkan device\n");
                q36_engine_close(e);
                return 1;
            }
            e->weights.token_embd = (q36_tensor *)e->ink->embd;
            e->weights.output = (q36_tensor *)e->ink->output;
            if (e->autotomy) for (unsigned i=0;i<INK_LAYERS;i++) {
                e->weights.layer[i].ffn_gate_exps=(q36_tensor *)e->ink->layer[i].gate_up;
                e->weights.layer[i].ffn_down_exps=(q36_tensor *)e->ink->layer[i].down;
            }
            if (!q36_vulkan_set_model_spans(e) || !q36_vulkan_prewarm_weights(e) || !q36_gpu_finish_model_cache()) {
                fprintf(stderr,"q36: unable to make Inkling weights resident on one device\n");
                q36_engine_close(e);
                return 1;
            }
            if (e->dspark && !ink_dspark_upload(e) && !q36_autotomy_draft_fallback(e)) {
                fprintf(stderr,"q36: unable to upload Inkling DSpark weights\n");
                q36_engine_close(e);
                return 1;
            }
            e->mtp_ready=e->dspark!=NULL;
            if (e->autotomy && (!q36_gpu_set_model_fd(e->model.fd) || !q36_autotomy_prepare_experts(e))) {
                q36_engine_close(e);
                return 1;
            }
            if (e->mtp_ready && e->mtp_draft_tokens>8) e->mtp_draft_tokens=8;
            if (e->mtp_ready) fprintf(stderr,"q36: Inkling DSpark head loaded: %s (draft=%d)\n",
                                      opt->mtp_path,e->mtp_draft_tokens);
        }
#endif
        e->cpu_prefill_cap = 1;
        q36_cpu_threads_reserve(e->n_threads);
        *out = e;
        return 0;
    }
    uint32_t file_type = 0;
    model_get_u32(&e->model,"general.file_type",&file_type);
    e->precise_prefill = Q36_MODEL_DENSE && file_type == Q36_GGUF_FTYPE_Q6_K;
    const char *weight_fd = getenv("Q36_RESIDENT_WEIGHT_FD");
    if (weight_fd) {
        char *end;
        long fd = strtol(weight_fd,&end,10);
        if (!weight_fd[0] || *end || fd < 0 || fd > INT32_MAX ||
            e->backend != Q36_BACKEND_VULKAN || e->ssd_streaming ||
            e->distributed.role != Q36_DISTRIBUTED_WORKER) {
            fprintf(stderr,"q36: resident weight input requires a resident Vulkan worker and a valid fd\n");
            q36_engine_close(e);
            return 1;
        }
    } else if (strstr(opt->model_path,".q36-resident")) {
        fprintf(stderr,"q36: worker metadata requires its resident weight stream\n");
        q36_engine_close(e);
        return 1;
    }
    if (!q36_load_vision(e, opt->vision_path)) {
        q36_engine_close(e);
        return 1;
    }
    if (e->distributed.mtp_worker &&
        (e->variant!=Q36_VARIANT_QWEN4_35B || e->backend!=Q36_BACKEND_VULKAN ||
         e->ssd_streaming || getenv("Q36_RESIDENT_WEIGHT_FD") ||
         (e->distributed.role==Q36_DISTRIBUTED_COORDINATOR &&
          (!opt->mtp_path || e->mtp_draft_tokens<2)))) {
        fprintf(stderr,"q36: --mtp-worker requires resident Qwen4 Vulkan, both model slices, and --mtp on the coordinator\n");
        q36_engine_close(e);
        return 1;
    }
    if (q36_variant_is_qwen4(e->variant)) {
        if (e->backend == Q36_BACKEND_METAL) {
            fprintf(stderr, "q36: %s requires CPU or Vulkan\n",g_q36_shape.name);
            q36_engine_close(e);
            return 1;
        }
        if (opt->mtp_path || e->distributed.mtp_worker) {
            uint32_t layers = 0;
            model_get_u32(&e->model,"qwen4exp.nextn_predict_layers",&layers);
            if (e->variant != Q36_VARIANT_QWEN4_35B || layers != 1 ||
                (opt->mtp_path && strcmp(opt->mtp_path,opt->model_path)) || e->backend != Q36_BACKEND_VULKAN ||
                e->ssd_streaming) {
                fprintf(stderr,"q36: Qwen4 MTP requires its embedded head and resident Vulkan\n");
                q36_engine_close(e);
                return 1;
            }
            if (e->mtp_draft_tokens>Q36_MTP_VERIFY_MAX) e->mtp_draft_tokens=Q36_MTP_VERIFY_MAX;
            if (e->mtp_draft_tokens > 1 || e->distributed.mtp_worker) {
                e->mtp_ready=true;
                if (!e->distributed.mtp_worker || e->distributed.role==Q36_DISTRIBUTED_WORKER) {
                    e->q4_mtp=xcalloc(1,sizeof(*e->q4_mtp));
                    e->mtp_embedded=true;
                    for (uint64_t i=0; i<e->model.n_tensors; i++)
                        if (q36_tensor_in_draft_layer(e->model.tensors+i))
                            e->mtp_embedded_bytes+=e->model.tensors[i].bytes;
                }
            }
        }
        if (q36_dist_enabled(&e->distributed) &&
            ((e->layer_start == 0 && e->layer_end < 1) ||
             (e->layer_start > 0 && e->layer_start <= 1))) {
            fprintf(stderr,"q36: qwen4exp PLE layer 1 must belong to the coordinator\n");
            q36_engine_close(e);
            return 1;
        }
        e->cpu_prefill_cap = 1;
        vocab_load(&e->vocab, &e->model);
        q36_q4_bind(&e->weights, &e->model, e->q4_mtp);
        if (e->layer_start == 0) q36_q4_open_ngrams(&e->model, opt->model_path);
        e->routed_quant_bits = q36_quant_bits_from_type(e->weights.layer[0].ffn_gate_exps->type);
        e->expert_weights_scale = 1.0f;
        g_q36_q4_threads = e->n_threads;
        g_q36_q4_streaming = e->ssd_streaming;
        q36_cpu_threads_reserve(e->n_threads);
#if !defined(Q36_NO_GPU) && !defined(Q36_METAL)
        if (q36_q4_resident(e) && !q36_gpu_prepare_model_weights(e)) {
            fprintf(stderr,"q36: unable to make %s weights resident\n",g_q36_shape.name);
            q36_engine_close(e);
            return 1;
        }
#endif
        if (q36_dist_enabled(&e->distributed)) {
            q36_dist_model_info info;
            q36_engine_distributed_info(e,&info);
            if (q36_dist_engine_open(&e->dist,e,&e->distributed,&info)) {
                q36_engine_close(e);
                return 1;
            }
        }
        *out = e;
        return 0;
    }
    if (Q36_MODEL_DENSE && e->ssd_streaming) {
        fprintf(stderr, "q36: Qwen3.8 27B dense does not use expert SSD streaming\n");
        q36_engine_close(e);
        return 1;
    }
    vocab_load(&e->vocab, &e->model);
    weights_bind(&e->weights, &e->model);
    if (Q36_MODEL_DENSE && getenv("Q36_DUMP_DENSE_TYPES")) {
        uint64_t iq4_xs_tensors = 0;
        uint64_t iq4_xs_bytes = 0;
        uint64_t iq4_xs_blocks = 0;
        for (uint32_t il = 0; il < Q36_N_LAYER; ++il) {
            const q36_layer_weights *l = &e->weights.layer[il];
            if (l->kind == Q36_LAYER_FULL_ATTN) {
                fprintf(stderr,
                        "q36: dense layer %u kind=attention q=%s k=%s v=%s o=%s ffn_gate=%s ffn_up=%s ffn_down=%s\n",
                        il, tensor_type_name(l->attn_q->type),
                        tensor_type_name(l->attn_k->type),
                        tensor_type_name(l->attn_v->type),
                        tensor_type_name(l->attn_output->type),
                        tensor_type_name(l->ffn_gate_shexp->type),
                        tensor_type_name(l->ffn_up_shexp->type),
                        tensor_type_name(l->ffn_down_shexp->type));
            } else {
                fprintf(stderr,
                        "q36: dense layer %u kind=recurrent qkv=%s z=%s beta=%s alpha=%s o=%s ffn_gate=%s ffn_up=%s ffn_down=%s\n",
                        il, tensor_type_name(l->attn_qkv->type),
                        tensor_type_name(l->attn_gate->type),
                        tensor_type_name(l->ssm_beta->type),
                        tensor_type_name(l->ssm_alpha->type),
                        tensor_type_name(l->ssm_out->type),
                        tensor_type_name(l->ffn_gate_shexp->type),
                        tensor_type_name(l->ffn_up_shexp->type),
                        tensor_type_name(l->ffn_down_shexp->type));
            }
        }
        for (uint64_t it = 0; it < e->model.n_tensors; ++it) {
            const q36_tensor *t = &e->model.tensors[it];
            if (t->type != Q36_TENSOR_IQ4_XS) continue;
            iq4_xs_tensors++;
            iq4_xs_bytes += t->bytes;
            iq4_xs_blocks += t->elements / Q36_QK_K;
        }
        fprintf(stderr,
                "q36: dense IQ4_XS tensors=%" PRIu64 " bytes=%" PRIu64
                " blocks=%" PRIu64 " exact-scale-expanded-bytes=%" PRIu64
                " delta=%" PRIu64 "\n",
                iq4_xs_tensors, iq4_xs_bytes, iq4_xs_blocks,
                iq4_xs_bytes + iq4_xs_blocks * 2u,
                iq4_xs_blocks * 2u);
    }
    if (e->ssd_streaming && !q36_backend_supports_ssd_streaming(e->backend)) {
        fprintf(stderr,
                "q36: --ssd-streaming requires a Metal or Vulkan GPU graph backend\n");
        q36_engine_close(e);
        return 1;
    }
    e->routed_quant_bits = q36_quant_bits_from_type(
        Q36_MODEL_DENSE ? e->weights.layer[0].ffn_gate_shexp->type :
                          e->weights.layer[0].ffn_gate_exps->type);
    e->expert_weights_scale = 1.0f;
    model_get_f32_compat(&e->model, "qwen35moe.expert_weights_scale", &e->expert_weights_scale);
    e->mtp_expert_weights_scale = e->expert_weights_scale;
#if !defined(Q36_NO_GPU) && !defined(Q36_METAL)
    if (!q36_autotomy_prepare_dense(e)) {
        q36_engine_close(e);
        return 1;
    }
#endif
    if (opt->mtp_path && opt->mtp_path[0]) {
        if (!q36_backend_uses_graph(opt->backend)) {
            fprintf(stderr, "q36: --mtp requires a GPU graph backend\n");
            q36_engine_close(e);
            return 1;
        }
#ifdef Q36_NO_GPU
        fprintf(stderr, "q36: --mtp is not available in CPU-only builds\n");
        q36_engine_close(e);
        return 1;
#else
        if (!strcmp(opt->mtp_path, opt->model_path)) {
            if (e->model.n_tensors != Q36_TENSOR_COUNT +
                (Q36_MODEL_DENSE ? Q36_DENSE_MTP_TENSORS : Q36_MOE_MTP_TENSORS)) {
                fprintf(stderr, "q36: --mtp model has no embedded MTP block\n");
                q36_engine_close(e);
                return 1;
            }
            e->mtp_model = e->model;
            e->mtp_embedded = true;
            for (uint64_t i = 0; i < e->model.n_tensors; i++) {
                const q36_tensor *t = &e->model.tensors[i];
                char prefix[32];
                int len = snprintf(prefix, sizeof(prefix), "blk.%u.", Q36_N_LAYER);
                if (t->name.len >= (uint64_t)len && !memcmp(t->name.ptr, prefix, (size_t)len))
                    e->mtp_embedded_bytes += t->bytes;
            }
        } else {
            model_open(&e->mtp_model, opt->mtp_path, true);
        }
        mtp_weights_bind(&e->mtp_weights, &e->mtp_model);
        model_get_f32_compat(&e->mtp_model, "qwen35moe.expert_weights_scale", &e->mtp_expert_weights_scale);
        e->mtp_ready = true;
        fprintf(stderr, "q36: MTP support model loaded: %s (draft=%d)\n",
                opt->mtp_path,
                e->mtp_draft_tokens);
#endif
    }
#ifndef Q36_NO_GPU
    if (q36_backend_uses_graph(opt->backend)) {
        q36_gpu_set_dense_model(Q36_MODEL_DENSE);
        q36_gpu_set_dense_prefill_exact(e->precise_prefill);
        if (e->mtp_ready) {
            q36_gpu_set_micro_batch(true);
            q36_gpu_set_micro_batch(false);
        }
        if (!q36_gpu_prepare_model_weights(e)) {
            q36_engine_close(e);
            return 1;
        }
    }
#endif
    if (q36_dist_enabled(&e->distributed)) {
        q36_dist_model_info info;
        q36_engine_distributed_info(e, &info);
        if (q36_dist_engine_open(&e->dist, e, &e->distributed, &info)) {
            q36_engine_close(e);
            return 1;
        }
    }
    *out = e;
    return 0;
}

void q36_engine_close(q36_engine *e) {
    if (!e) return;
    q36_ssd_prefetch_free(e->route_reader);
    e->route_reader = NULL;
    q36_dist_engine_close(e->dist);
    q36_engine_set_steering_bank(e,NULL);
#ifndef Q36_NO_GPU
    q36_gpu_tensor_free(e->activation_dump_gpu);
    q36_gpu_tensor_free(e->session_batch_logits);
#ifndef Q36_METAL
    if (e->nc) nc_cache_free(e->nc->cache);
#endif
    if (q36_backend_uses_graph(e->backend)) q36_gpu_cleanup();
#endif
    free(e->dspark);
    free(e->dflash);
    if (e->nc_draft) {
        free(e->nc_draft->nc);
        free(e->nc_draft);
    }
    free(e->nc);
    free(e->ink);
    free(e->q4_mtp);
    vocab_free(&e->vocab);
    free(e->nc_vision);
    free(e->muse_vision);
    model_close(&e->vision_model);
    if (!e->mtp_embedded) model_close(&e->mtp_model);
    model_close(&e->model);
    free(e->directional_steering_file);
    free(e->activation_dump_prefix);
    q36_ssd_memory_lock_release(&e->simulated_memory);
    free(e);
}

void q36_engine_summary(q36_engine *e) {
    if (!e) return;
    model_summary(&e->model);
}

int q36_engine_context_limit(const q36_engine *e) {
    return e ? e->context_limit : 0;
}

bool q36_engine_has_vision(q36_engine *e) {
    return e && e->vision_ready;
}

void q36_vision_embedding_free(q36_vision_embedding *embedding) {
    if (!embedding) return;
    free(embedding->data);
    memset(embedding, 0, sizeof(*embedding));
}

static int q36_engine_vision_encode(q36_engine *e, q36_image *image,
                                    q36_vision_embedding *out,
                                    char *err, size_t errlen) {
    if (!out) return 0;
    memset(out, 0, sizeof(*out));
    if (!e || !e->vision_ready) {
        if (err && errlen) snprintf(err, errlen, "vision is not enabled; pass --vision FILE");
        return 0;
    }
    bool qwen4 = e->variant == Q36_VARIANT_QWEN4_35B;
    if ((e->nc || e->ink || qwen4 || e->variant==Q36_VARIANT_MUSE) ? e->backend != Q36_BACKEND_VULKAN : !q36_engine_uses_vulkan_runtime(e)) {
        if (err && errlen) snprintf(err, errlen, "vision requires the Vulkan backend");
        return 0;
    }
#if !defined(Q36_NO_GPU) && !defined(Q36_METAL)
    if (e->nc) return nc_vision_encode(e,image,out,err,errlen);
    if (e->variant==Q36_VARIANT_MUSE) return muse_vision_encode(e,image,out,err,errlen);
    if (qwen4 || q36_dist_enabled(&e->distributed)) {
        if (!q36_gpu_vision_stream_init(e->vision_model.max_tensor_bytes)) {
            if (err && errlen) snprintf(err, errlen, "unable to allocate streamed vision weight buffer");
            return 0;
        }
        int ok = q36_vision_encode_image(e, image, out, err, errlen);
        q36_gpu_vision_stream_release();
        return ok;
    }
#endif
    return e->ink ? ink_vision_encode(e, image, out, err, errlen) :
                    q36_vision_encode_image(e, image, out, err, errlen);
}

int q36_engine_vision_encode_file(q36_engine *e, const char *path,
                                  q36_vision_embedding *out,
                                  char *err, size_t errlen) {
    q36_image image = {0};
    if (!q36_image_decode_file(&image, path, err, errlen)) return 0;
    int ok = q36_engine_vision_encode(e, &image, out, err, errlen);
    q36_image_free(&image);
    return ok;
}

int q36_engine_vision_encode_memory(q36_engine *e,
                                    const uint8_t *data, size_t len,
                                    q36_vision_embedding *out,
                                    char *err, size_t errlen) {
    q36_image image = {0};
    if (!q36_image_decode_memory(&image, data, len, err, errlen)) return 0;
    int ok = q36_engine_vision_encode(e, &image, out, err, errlen);
    q36_image_free(&image);
    return ok;
}

static int nc_image_token(const q36_vocab *v,const q36_vision_embedding *img,uint32_t i) {
    if (i+1==img->token_count) return v->vision_end_id;
    return (i+1)%img->grid_width ? v->image_pad_id : v->vision_start_id;
}

int q36_prompt_append_vision(q36_engine *e, q36_tokens *prompt,
                             q36_vision_span *span,
                             q36_vision_embedding *embedding,
                             char *err, size_t errlen) {
    if (!e || !prompt || !span || !embedding || !embedding->data ||
        !embedding->token_count || e->vocab.vision_start_id < 0 ||
        e->vocab.vision_end_id < 0 || e->vocab.image_pad_id < 0) {
        if (err && errlen) snprintf(err, errlen, "invalid vision prompt");
        return 0;
    }
    if (e->nc && (embedding->grid_width<2 || (uint64_t)embedding->grid_width*
                  embedding->grid_height!=embedding->token_count)) {
        if (err && errlen) snprintf(err,errlen,"invalid NemoChonk image grid");
        return 0;
    }
    if (!e->nc) q36_tokens_push(prompt, e->vocab.vision_start_id);
    span->token_start = (uint32_t)prompt->len;
    for (uint32_t i = 0; i < embedding->token_count; i++)
        q36_tokens_push(prompt, e->nc ? nc_image_token(&e->vocab,embedding,i) : e->vocab.image_pad_id);
    if (!e->nc) q36_tokens_push(prompt, e->vocab.vision_end_id);
    span->embedding = *embedding;
    memset(embedding, 0, sizeof(*embedding));
    return 1;
}

int q36_engine_embd_dim(q36_engine *e) {
    return e ? (int)Q36_N_EMBD : 0;
}

int q36_engine_vocab_size(q36_engine *e) {
    return e ? e->vocab.n_vocab : 0;
}

int q36_engine_power(q36_engine *e) {
    return e && e->power_percent > 0 ? e->power_percent : 100;
}

int q36_engine_set_power(q36_engine *e, int power_percent) {
    if (!e || power_percent < 1 || power_percent > 100) return 1;
    e->power_percent = power_percent;
    return 0;
}

const char *q36_engine_model_name(q36_engine *e) {
    if (e && e->nc) return "nemochonk-nano-95b-a7b";
    if (e && e->variant==Q36_VARIANT_MUSE) return "muse-glimmer-1.5";
    if (e && e->ink) return "inkling-2-mini";
    if (e && e->variant == Q36_VARIANT_QWEN4_35B) return "qwen4-35b-a3b";
    if (e && e->variant == Q36_VARIANT_FLASH_NEXT) return "qwen3.8-flash-next";
    if (e && e->variant == Q36_VARIANT_27B) return "qwen3.8-27b";
    return "qwen3.6-35b-a3b";
}

const char *q36_engine_model_display_name(const q36_engine *e) {
    return e ? e->display_name : Q36_SHAPE_35B_A3B.name;
}

const char *q36_engine_external_ngram_path(const q36_engine *e) {
    return e ? e->model.ngram_path : NULL;
}

int q36_engine_model_id(q36_engine *e) {
    if (e && e->nc) return 9;
    /* Different dense weights must never restore each other's KV state. */
    if (e && e->variant == Q36_VARIANT_QWEN4_35B) return 7;
    if (e && e->variant==Q36_VARIANT_MUSE) return 8;
    if (e && e->ink) return 6;
    if (e && e->variant == Q36_VARIANT_FLASH_NEXT) return 5;
    if (e && e->variant == Q36_VARIANT_27B && e->gsq_rco) return 4;
    return e && e->variant == Q36_VARIANT_27B ? 3 : 1;
}

bool q36_engine_is_qwen38(q36_engine *e) {
    return e && (e->variant == Q36_VARIANT_27B || e->variant == Q36_VARIANT_FLASH_NEXT);
}

bool q36_engine_is_qwen4(q36_engine *e) {
    return e && e->variant == Q36_VARIANT_QWEN4_35B;
}

/* Resolve after chat controls. A mode switch only changes omitted fields. */
void q36_apply_sampling_defaults(q36_engine *e, q36_think_mode mode, q36_sampling_options *o) {
    q36_variant model = e ? e->variant : Q36_VARIANT_35B_A3B;
    bool thinking = q36_think_mode_enabled(mode);
    float temperature = 1, top_p = 0.95f, min_p = 0, presence = 0;
    int top_k = 20;

    if (model==Q36_VARIANT_NEMOCHONK) {
        top_k=0;
        top_p=1;
        min_p=0.005f;
    } else if (model == Q36_VARIANT_MUSE) {
        top_k = 64;
    } else if (model == Q36_VARIANT_INKLING) {
        top_k = 0;
        top_p = 1;
    } else if (!thinking) {
        temperature = 0.7f;
        top_p = 0.8f;
        presence = 1.5f;
    } else if (model == Q36_VARIANT_35B_A3B) {
        presence = 1.5f;
    } else if (model == Q36_VARIANT_FLASH_NEXT) {
        top_k = 0;
        top_p = 1;
        min_p = 0.05f;
    }
    if (!o->temperature_set) o->temperature = temperature;
    if (!o->top_k_set) o->top_k = top_k;
    if (!o->top_p_set) o->top_p = top_p;
    if (!o->min_p_set) o->min_p = min_p;
    if (!o->presence_penalty_set) o->presence_penalty = presence;
}

int q36_inspect_model(const char *model_path) {
    q36_engine *e = NULL;
    q36_engine_options opt;
    memset(&opt, 0, sizeof(opt));
    opt.model_path = model_path;
    opt.backend = Q36_BACKEND_CPU;
    if (q36_engine_open(&e, &opt) != 0) return 1;
    q36_engine_summary(e);
    q36_engine_close(e);
    return 0;
}

void q36_engine_dump_tokens(q36_engine *e, const q36_tokens *tokens) {
    if (!e || !tokens) return;
    dump_tokens_fp(stdout, &e->vocab, tokens);
}

int q36_dump_text_tokenization(const char *model_path, const char *text, FILE *fp) {
    q36_engine *e = NULL;
    q36_engine_options opt;
    q36_tokens tokens = {0};
    memset(&opt, 0, sizeof(opt));
    opt.model_path = model_path;
    opt.backend = Q36_BACKEND_CPU;
    if (!fp) fp = stdout;
    if (q36_engine_open(&e, &opt) != 0) return 1;
    q36_tokenize_text(e, text ? text : "", &tokens);
    dump_tokens_fp(fp, &e->vocab, &tokens);
    q36_tokens_free(&tokens);
    q36_engine_close(e);
    return 0;
}

static int q36_unsupported_runtime(char *err, size_t errlen) {
    if (err && errlen) snprintf(err, errlen, "Qwen inference/session path is not wired on the new baseline yet");
    return 1;
}

int q36_engine_generate_argmax(q36_engine *e, const q36_tokens *prompt,
                               int n_predict, int ctx_size,
                               q36_token_emit_fn emit,
                               q36_generation_done_fn done,
                               void *emit_ud,
                               q36_session_progress_fn progress,
                               void *progress_ud) {
    q36_session *s = NULL;
    char err[160] = {0};
    int eos;
    int generated = 0;
    double t_prefill0;
    double t_prefill1;
    double t_decode0;
    double t_decode1;
    int rc = 1;
    if (!e || !prompt || n_predict < 0 || ctx_size <= 0) return 1;
    if (q36_session_create(&s, e, ctx_size) != 0 || !s) return 1;
    q36_session_set_progress(s, progress, progress_ud);
    t_prefill0 = q36_now_sec();
    if (q36_session_sync(s, prompt, err, sizeof(err)) != 0) goto done;
    t_prefill1 = q36_now_sec();
    eos = q36_token_eos(e);
    t_decode0 = q36_now_sec();
    int room = q36_session_ctx(s) - q36_session_pos(s);
    int max_tokens = room <= 1 ? 0 : n_predict;
    if (max_tokens > room - 1) max_tokens = room - 1;
    for (int i = 0; i < max_tokens; i++) {
        int token = q36_session_argmax(s);
        if (token < 0) goto done;
        token = q36_session_eos_to_think_close(s, token);
        if (token == eos) break;
        if (emit) emit(emit_ud, token);
        if (q36_session_eval(s, token, err, sizeof(err)) != 0) goto done;
        generated++;
    }
    t_decode1 = q36_now_sec();
    if (done) done(emit_ud);
    q36_log(stderr,
            Q36_LOG_TIMING,
            "q36: prefill: %.2f t/s, generation: %.2f t/s\n",
            t_prefill1 > t_prefill0 ? (double)prompt->len / (t_prefill1 - t_prefill0) : 0.0,
            t_decode1 > t_decode0 ? (double)generated / (t_decode1 - t_decode0) : 0.0);
    rc = 0;
done:
    q36_session_free(s);
    return rc;
}

int q36_engine_head_test(q36_engine *e, const q36_tokens *prompt) {
    (void)e;
    (void)prompt;
    return 1;
}

int q36_engine_first_token_test(q36_engine *e, const q36_tokens *prompt) {
    (void)e;
    (void)prompt;
    return 1;
}

int q36_engine_vulkan_graph_test(q36_engine *e, const q36_tokens *prompt) {
    (void)e;
    (void)prompt;
    return 1;
}

int q36_engine_vulkan_graph_full_test(q36_engine *e, const q36_tokens *prompt) {
    (void)e;
    (void)prompt;
    return 1;
}

int q36_engine_vulkan_graph_prompt_test(q36_engine *e, const q36_tokens *prompt, int ctx_size) {
    (void)e;
    (void)prompt;
    (void)ctx_size;
    return 1;
}

int q36_engine_debug_tensor_row(q36_engine *e, const char *tensor_name, uint64_t row, float *dst, uint32_t n) {
    q36_tensor *t;
    if (!e || !tensor_name || !dst) return 1;
    t = model_find_tensor(&e->model, tensor_name);
    if (!t) return 1;
    return q36_tensor_row_to_float(&e->model, t, row, dst, n) ? 0 : 1;
}

int q36_engine_debug_first_tensor_of_type(q36_engine *e, uint32_t type, char *name, size_t name_cap, uint32_t *n) {
    if (!e || !name || name_cap == 0) return 1;
    for (uint64_t i = 0; i < e->model.n_tensors; i++) {
        q36_tensor *t = &e->model.tensors[i];
        if (t->type != type || t->ndim == 0 || t->dim[0] == 0) continue;
        if (t->name.len + 1 > name_cap) return 1;
        memcpy(name, t->name.ptr, t->name.len);
        name[t->name.len] = '\0';
        if (n) *n = (uint32_t)t->dim[0];
        return 0;
    }
    return 1;
}

int q36_engine_debug_tensor_row_packed(q36_engine *e, const char *tensor_name, uint64_t row,
                                       void *dst, uint64_t dst_cap,
                                       uint64_t *row_bytes, uint32_t *type, uint32_t *n) {
    q36_tensor *t;
    uint64_t got_row_bytes;
    uint64_t row_count;
    const uint8_t *src;
    if (!e || !tensor_name) return 1;
    t = model_find_tensor(&e->model, tensor_name);
    if (!t || t->ndim == 0) return 1;
    row_count = t->elements / t->dim[0];
    if (row >= row_count || !tensor_nbytes(t->type, t->dim[0], &got_row_bytes)) return 1;
    if (row_bytes) *row_bytes = got_row_bytes;
    if (type) *type = t->type;
    if (n) *n = (uint32_t)t->dim[0];
    if (!dst) return 0;
    if (dst_cap < got_row_bytes) return 1;
    src = e->model.map + t->abs_offset + row * got_row_bytes;
    memcpy(dst, src, (size_t)got_row_bytes);
    return 0;
}

#include "q36_autotomy.inc"

int q36_session_create(q36_session **out, q36_engine *e, int ctx_size) {
    q36_session *s;
    if (!out || !q36_engine_check_context(e,ctx_size)) return 1;
    uint64_t reserved = 0;
#ifndef Q36_NO_GPU
#ifndef Q36_METAL
    if (e->nc && e->backend==Q36_BACKEND_VULKAN && !e->ssd_streaming &&
        !nc_memory_fits("session",nc_session_memory(e,ctx_size),q36_gpu_uma_available())) return 1;
    if (e->autotomy) {
        unsigned initial=q36_autotomy_initial(ctx_size);
        if (q36_variant_is_qwen4(e->variant) && initial>256) initial=256;
        uint64_t bytes=e->nc ? nc_session_memory(e,ctx_size) :
            q36_engine_context_memory(e,initial,e->prefill_cap_override).total_bytes;
        if (!q36_autotomy_room(e,bytes)) {
            fprintf(stderr,"q36: autotomy cannot fit the initial session\n");
            return 1;
        }
    }
    if (e->nc && e->ssd_streaming && !e->autotomy && !nc_reserve_session(e,ctx_size,&reserved)) {
        fprintf(stderr,"q36: insufficient memory for NemoChonk context and expert cache\n");
        return 1;
    }
#endif
    if (!e->nc && !e->ink && e->variant != Q36_VARIANT_MUSE && e->variant != Q36_VARIANT_FLASH_NEXT && e->backend != Q36_BACKEND_CPU &&
        !e->autotomy && !q36_streaming_reserve_session(e, ctx_size, &reserved)) {
        fprintf(stderr, "q36: requested context leaves insufficient SSD streaming memory\n");
        return 1;
    }
#endif
    s = xcalloc(1, sizeof(*s));
    s->reserved_context_bytes = reserved;
    s->engine = e;
    s->directional_steering_attn_scale = e->directional_steering_attn_scale;
    s->directional_steering_ffn_scale = e->directional_steering_ffn_scale;
    s->ctx_size = ctx_size;
    s->logits = xmalloc((size_t)Q36_N_VOCAB * sizeof(*s->logits));
    s->sample_probs = xmalloc((size_t)Q36_N_VOCAB * sizeof(*s->sample_probs));
    memset(s->logits, 0, (size_t)Q36_N_VOCAB * sizeof(*s->logits));
    s->logits_host_valid = true;
    s->gpu_top2_valid = false;
    if (e->nc) {
#if !defined(Q36_NO_GPU) && !defined(Q36_METAL)
        if (s->engine->backend==Q36_BACKEND_VULKAN) {
            s->runtime=nc_gpu_create(e,ctx_size);
            if (s->runtime && reserved && e->nc->auto_batch)
                s->reserved_context_bytes=reserved=nc_session_memory(e,ctx_size);
        } else
#endif
        s->runtime=xcalloc(1,sizeof(nc_state));
    } else if (e->variant==Q36_VARIANT_MUSE) {
#if !defined(Q36_NO_GPU) && !defined(Q36_METAL)
        if (e->backend==Q36_BACKEND_VULKAN) s->runtime=muse_gpu_create(e,ctx_size);
        else
#endif
        s->runtime=xcalloc(1,sizeof(muse_state));
    } else if (e->ink) {
#if !defined(Q36_NO_GPU) && !defined(Q36_METAL)
        if (e->backend==Q36_BACKEND_VULKAN) s->runtime=ink_vk_create(e,ctx_size);
        else
#endif
        s->runtime = xcalloc(1, sizeof(ink_state));
    } else if (q36_variant_is_qwen4(e->variant)) {
        q36_q4_state *rt = xcalloc(1, sizeof(*rt));
        q36_q4_state_init(rt, ctx_size < 256 ? (uint32_t)ctx_size : 256,e);
        s->runtime = rt;
#if !defined(Q36_NO_GPU) && !defined(Q36_METAL)
        if (e->backend == Q36_BACKEND_VULKAN && !q36_q4_gpu_init(rt,e)) {
            q36_q4_state_free(rt);
            free(rt);
            s->runtime=NULL;
        }
#endif
    } else if (q36_engine_uses_vulkan_runtime(e)) {
#ifdef Q36_NO_GPU
        s->runtime = NULL;
#else
        s->runtime = q36_vulkan_runtime_create(ctx_size, e->layer_start, e->layer_end,
                                               q36_engine_gpu_prefill_cap(e),
                                               e->mtp_ready,
                                               e->ssd_streaming,e->autotomy,
                                               e->cache_type_k,
                                               e->cache_type_v);
#endif
    } else {
        s->runtime = q36_cpu_runtime_create(ctx_size, e->layer_start, e->layer_end,
                                            e->cpu_prefill_cap,
                                            e->cache_type_k,
                                            e->cache_type_v);
    }
    if (!s->runtime) {
        free(s->logits);
        free(s->sample_probs);
        free(s->mtp_logits);
        free(s->vision_spans);
        free(s);
#if !defined(Q36_NO_GPU) && !defined(Q36_METAL)
        if (e->autotomy && e->mtp_ready && q36_gpu_synchronize()) {
            q36_autotomy_release_mtp(e);
            return q36_session_create(out,e,ctx_size);
        }
#endif
        return 1;
    }
    if (e->mtp_ready && !e->dspark && !e->dflash && !e->q4_mtp && !e->distributed.mtp_worker) {
        s->mtp_logits = xmalloc((size_t)Q36_N_VOCAB * sizeof(*s->mtp_logits));
        memset(s->mtp_logits, 0, (size_t)Q36_N_VOCAB * sizeof(*s->mtp_logits));

    }
    if (e->autotomy) {
        s->next=e->sessions;
        e->sessions=s;
    }
    e->session_bytes += reserved;
    e->live_sessions++;
    if (e->distributed.role == Q36_DISTRIBUTED_COORDINATOR &&
        q36_dist_session_create(&s->dist, e->dist, ctx_size)) {
        q36_session_free(s);
        return 1;
    }
    q36_session_reset_runtime(s);
    *out = s;
    return 0;
}

void q36_session_free(q36_session *s) {
    if (!s) return;
    if (s->route_total && getenv("Q36_SSD_ROUTE_PROFILE"))
        fprintf(stderr,"q36: SSD route prediction total=%" PRIu64 " top4_hits=%" PRIu64
                " active_hits=%" PRIu64 " hint_bytes=%" PRIu64 "\n",
                s->route_total,s->route_top4_hits,s->route_active_hits,s->route_hint_bytes);
    q36_dist_session_free(s->dist);
#ifndef Q36_NO_GPU
    q36_gpu_tensor_free(s->route_stage);
    q36_gpu_tensor_free(s->route_input);
    if (s->engine->distributed.role == Q36_DISTRIBUTED_WORKER &&
        getenv("Q36_VK_MEMORY_REPORT")) q36_gpu_print_memory_report("pipeline worker");
#endif
    if (s->engine->autotomy) {
        q36_session **link=&s->engine->sessions;
        while (*link!=s) link=&(*link)->next;
        *link=s->next;
    }
    s->engine->session_bytes -= s->reserved_context_bytes;
    s->engine->live_sessions--;
    q36_tokens_free(&s->ink_batches);
    q36_tokens_free(&s->checkpoint);
    if (s->engine->nc) {
#if !defined(Q36_NO_GPU) && !defined(Q36_METAL)
        if (s->engine->backend==Q36_BACKEND_VULKAN) nc_gpu_free(s->runtime);
        else
#endif
        nc_free(s->runtime);
    } else if (s->engine->variant==Q36_VARIANT_MUSE) {
#if !defined(Q36_NO_GPU) && !defined(Q36_METAL)
        if (s->engine->backend==Q36_BACKEND_VULKAN) muse_gpu_free(s->runtime);
        else
#endif
        muse_free(s->runtime);
    } else if (s->engine->ink) {
#if !defined(Q36_NO_GPU) && !defined(Q36_METAL)
        if (s->engine->backend==Q36_BACKEND_VULKAN) ink_vk_free(s->runtime);
        else
#endif
        ink_free(s->runtime);
    } else if (q36_variant_is_qwen4(s->engine->variant)) {
        q36_q4_state_free(s->runtime);
        free(s->runtime);
    } else if (q36_engine_uses_vulkan_runtime(s->engine)) {
#ifndef Q36_NO_GPU
        q36_vulkan_runtime_free((q36_vulkan_runtime *)s->runtime);
#endif
    } else {
        q36_cpu_runtime_free((q36_cpu_runtime *)s->runtime);
    }
    free(s->logits);
    free(s->prompt_logits);
    free(s->sample_probs);
    free(s->presence_bias);
    free(s->penalized_logits);
    free(s->mtp_logits);
    free(s->vision_spans);
    free(s);
}

void q36_session_set_progress(q36_session *s, q36_session_progress_fn fn, void *ud) {
    if (!s) return;
    s->progress = fn;
    s->progress_ud = ud;
}

int q36_session_power(q36_session *s) {
    return s ? q36_engine_power(s->engine) : 100;
}

static bool q36_session_reserve_kv(q36_session *s, uint32_t need,
                                   uint32_t rows) {
    if (!s || need > (uint32_t)s->ctx_size) return false;
#if !defined(Q36_NO_GPU) && !defined(Q36_METAL)
    if (s->engine->autotomy) return q36_autotomy_reserve(s,need,rows);
    if (s->engine->variant==Q36_VARIANT_MUSE && s->engine->backend==Q36_BACKEND_VULKAN)
        return muse_gpu_reserve(s,need,rows);
    if (s->engine->ink && s->engine->backend==Q36_BACKEND_VULKAN) return ink_vk_reserve(s,need);
#endif
    if (s->engine->nc) return s->engine->backend==Q36_BACKEND_VULKAN || nc_reserve(s,need);
    if (s->engine->variant==Q36_VARIANT_MUSE) return muse_reserve(s,need);
    if (s->engine->ink) return ink_reserve(s, need);
    if (q36_variant_is_qwen4(s->engine->variant)) return q36_q4_reserve(s->runtime, need,s->ctx_size);
#ifdef Q36_NO_GPU
    (void)rows;
#endif
    if (q36_engine_uses_vulkan_runtime(s->engine)) {
#ifdef Q36_NO_GPU
        return false;
#else
        return q36_vulkan_runtime_reserve_kv(
            (q36_vulkan_runtime *)s->runtime, need,
            (uint32_t)s->ctx_size, rows);
#endif
    }
    return q36_cpu_runtime_reserve_kv(
        (q36_cpu_runtime *)s->runtime, need, (uint32_t)s->ctx_size);
}

static void q36_session_trim_inkling_kv(q36_session *s, unsigned rows) {
#if !defined(Q36_NO_GPU) && !defined(Q36_METAL)
    if (s->engine->ink && s->engine->backend == Q36_BACKEND_VULKAN)
        ink_vk_trim_kv(s->runtime, rows);
#else
    (void)s;
    (void)rows;
#endif
}

int q36_session_set_power(q36_session *s, int power_percent) {
    return s ? q36_engine_set_power(s->engine, power_percent) : 1;
}

float q36_session_directional_steering_attn(q36_session *s) {
    return s ? s->directional_steering_attn_scale : 0.0f;
}

float q36_session_directional_steering_ffn(q36_session *s) {
    return s ? s->directional_steering_ffn_scale : 0.0f;
}

uint64_t q36_session_directional_steering_key(q36_session *s) {
    if (!s || (s->directional_steering_attn_scale == 0 &&
               s->directional_steering_ffn_scale == 0)) return 0;
    float scales[2] = {s->directional_steering_attn_scale,
                       s->directional_steering_ffn_scale};
    uint32_t bits[2];
    memcpy(bits, scales, sizeof(bits));
    for (int i = 0; i < 2; i++) if (!(bits[i] & 0x7fffffffU)) bits[i] = 0;
    uint64_t key[2] = {s->engine->directional_steering_hash, 0};
    memcpy(&key[1], bits, sizeof(bits));
    uint64_t hash = hash_bytes(key, sizeof(key));
    return hash ? hash : 1;
}

int q36_session_set_directional_steering(q36_session *s, float attn, float ffn) {
    if (!s || !s->engine || !isfinite(attn) || !isfinite(ffn) ||
        fabsf(attn) > 100.0f || fabsf(ffn) > 100.0f)
        return 1;
    bool loaded = s->engine->directional_steering_dirs != NULL;
#ifndef Q36_NO_GPU
    loaded = loaded || s->engine->directional_steering_gpu != NULL;
#endif
    if ((attn != 0.0f || ffn != 0.0f) && !loaded) {
        fprintf(stderr, "q36: live steering needs a vector loaded at startup\n");
        return 1;
    }
    s->directional_steering_attn_scale = attn;
    s->directional_steering_ffn_scale = ffn;

    return 0;
}

int q36_session_set_directional_steering_ffn(q36_session *s, float scale) {
    return s ? q36_session_set_directional_steering(
            s, s->directional_steering_attn_scale, scale) : 1;
}

void q36_session_set_display_progress(q36_session *s, q36_session_progress_fn fn, void *ud) {
    if (!s) return;
    s->display_progress = fn;
    s->display_progress_ud = ud;
}

void q36_session_set_cancel(q36_session *s, q36_session_cancel_fn fn, void *ud) {
    if (!s) return;
    s->cancel = fn;
    s->cancel_ud = ud;
}

/* Evaluate prompt tokens [start, len) on top of the current checkpoint
 * (start must equal s->checkpoint.len), leaving the last token's logits in
 * s->logits.  The Vulkan runtime walks the range in prefill-sized batches;
 * the CPU path uses smaller layer-major chunks that keep recurrent state
 * updates ordered while batching projections and FFN work. */
static int q36_session_prefill_range(q36_session *s, const q36_tokens *prompt, int start,
                                     char *err, size_t errlen) {
    if (s->dist) {
        int rc = q36_dist_session_sync(s->dist, s, &s->checkpoint, prompt,
                                       s->logits, err, errlen);
        if (rc) {
            s->checkpoint_valid = false;
            return rc;
        }
        if (prompt != &s->checkpoint) q36_tokens_copy(&s->checkpoint, prompt);
        s->checkpoint_valid = true;
        return 0;
    }
    int i = start;
#ifndef Q36_NO_GPU
    if (start == 0 && q36_engine_uses_vulkan_runtime(s->engine)) {
        q36_gpu_stream_expert_cache_reset_route_hotness();
    }
#endif
#if !defined(Q36_NO_GPU) && !defined(Q36_METAL)
    muse_gpu *muse=s->engine->variant==Q36_VARIANT_MUSE &&
        s->engine->backend==Q36_BACKEND_VULKAN ? s->runtime : NULL;
    if (muse) muse_forget_prompt(muse);
    q36_q4_gpu *ple=s->engine->variant==Q36_VARIANT_QWEN4_35B &&
        s->engine->backend==Q36_BACKEND_VULKAN && !s->engine->ssd_streaming ?
        ((q36_q4_state *)s->runtime)->gpu : NULL;
    if (ple && ple->mtp && i<prompt->len) ple->mtp->misses=ple->mtp->pause=0;
#endif
    while (i < prompt->len) {
        if (s->cancel && s->cancel(s->cancel_ud)) {
#if !defined(Q36_NO_GPU) && !defined(Q36_METAL)
            q36_q4_gpu_ple_discard(ple);
#endif
            if (err && errlen) snprintf(err, errlen, "interrupted");
            return Q36_SESSION_SYNC_INTERRUPTED;
        }
        if (!q36_engine_uses_qwen3_runtime(s->engine)) {
            unsigned n=1;
            bool ok;
#if !defined(Q36_NO_GPU) && !defined(Q36_METAL)
            bool vk=s->engine->backend==Q36_BACKEND_VULKAN;
            if (vk) {
                n=s->engine->nc ? ((nc_gpu *)s->runtime)->cap :
                  s->engine->variant==Q36_VARIANT_MUSE ? ((muse_gpu *)s->runtime)->batch :
                  s->engine->ink ? ink_vk_batch(s->engine->prefill_cap_override) : q36_q4_gpu_prefill_cap(s->engine);
                uint32_t remaining=prompt->len-i;
                if (ple) {
                    uint32_t cap=n;
                    n=q36_q4_gpu_prefill_chunk(remaining,cap);
                    uint32_t next=q36_q4_gpu_prefill_chunk(remaining-n,cap);
                    q36_q4_gpu_ple_schedule(ple,&s->engine->model,prompt->v+i+n,next);
                } else if (n>remaining) {
                    n=remaining;
                }
            }
#endif
            bool logits=i+n==(unsigned)prompt->len;
            q36_dump_select(s,i,n,logits);
#if !defined(Q36_NO_GPU) && !defined(Q36_METAL)
            if (vk) {
                uint32_t reserve=s->engine->autotomy ? i+n : (unsigned)prompt->len;
                if (!s->engine->autotomy && s->engine->variant==Q36_VARIANT_QWEN4_35B &&
                    reserve>((q36_q4_state *)s->runtime)->cap && reserve<(uint32_t)s->ctx_size) {
                    // Leave room to decode when the prompt already needs a larger cache.
                    uint32_t room=(uint32_t)s->ctx_size-reserve;
                    reserve+=room<Q36_GPU_QWEN4_BATCH_DEFAULT ? room : Q36_GPU_QWEN4_BATCH_DEFAULT;
                }
                ok=q36_session_reserve_kv(s,reserve,i) && (s->engine->nc ?
                   nc_gpu_forward(s,prompt->v+i,n,i,NULL,NULL,logits ? s->logits : NULL) :
                   s->engine->ink ?
                   ink_vk_forward(s,prompt->v+i,NULL,n,i,logits) :
                   s->engine->variant==Q36_VARIANT_MUSE ? muse_gpu_forward(s,prompt->v+i,n,i,logits) :
                   q36_q4_gpu_forward_batch(s,prompt->v+i,n,i,logits,0,Q36_N_LAYER-1,NULL,NULL,NULL,NULL));
            } else
#endif
            ok=q36_session_reserve_kv(s,i+1,i) &&
               q36_forward_token_cpu(s,prompt->v[i],i,logits);
            s->dump_active=false;
            if (!ok) {
#if !defined(Q36_NO_GPU) && !defined(Q36_METAL)
                q36_q4_gpu_ple_discard(ple);
#endif
                if (err && errlen) snprintf(err, errlen, "prefill failed at token %d", i);
                s->checkpoint_valid = false;
                return 1;
            }
            if (!logits) s->logits_host_valid = s->gpu_top2_valid = false;
            if (s->engine->dspark && n>1) {
                q36_tokens_push(&s->ink_batches,i);
                q36_tokens_push(&s->ink_batches,n);
            }
            for (unsigned j=0;j<n;j++) q36_tokens_push(&s->checkpoint,prompt->v[i++]);
            s->checkpoint_valid = true;
            if (s->progress) s->progress(s->progress_ud, "prefill_chunk", i, prompt->len);
            if (s->display_progress) s->display_progress(s->display_progress_ud, "prefill_chunk", i, prompt->len);
            continue;
        }
        int n = prompt->len - i;
        bool compute_logits;
        bool ok;
#ifndef Q36_NO_GPU
        if (q36_engine_uses_vulkan_runtime(s->engine)) {
            q36_vulkan_runtime *rt = (q36_vulkan_runtime *)s->runtime;
            if (rt && n > (int)rt->prefill_cap) n = (int)rt->prefill_cap;
        } else
#endif
        {
            q36_cpu_runtime *rt = (q36_cpu_runtime *)s->runtime;
            if (rt && n > (int)rt->prefill_cap) n = (int)rt->prefill_cap;
        }
        if (!q36_session_reserve_kv(s, (uint32_t)(i + n),
                                    (uint32_t)s->checkpoint.len)) {
            if (err && errlen) snprintf(err, errlen, "failed to grow KV cache");
            return 1;
        }
        compute_logits = (i + n) == prompt->len;
        /* The default captures the final prompt row across chunk boundaries.
         * Explicit positions can capture earlier prompt rows and ordinary decode. */
        q36_dump_select(s, (uint32_t)i, (uint32_t)n, compute_logits);
#ifndef Q36_NO_GPU
        if (q36_engine_uses_vulkan_runtime(s->engine)) {
            ok = q36_forward_tokens_vulkan(s, prompt->v + i, (uint32_t)n,
                                           (uint32_t)i, compute_logits);
            if (ok && s->dump_active) ok = q36_dump_activations_gpu(s);
        } else
#endif
        {
            q36_cpu_runtime *rt = (q36_cpu_runtime *)s->runtime;
            ok = !q36_engine_uses_vulkan_runtime(s->engine) &&
                 (n == 1 && rt && rt->prefill_cap == 1
                  ? q36_forward_token_cpu(s, prompt->v[i], (uint32_t)i, compute_logits)
                  : q36_forward_tokens_cpu(s, prompt->v + i, (uint32_t)n, (uint32_t)i, compute_logits, NULL, NULL));
        }
        s->dump_active = false;
        if (!ok) {
            if (err && errlen) snprintf(err, errlen, "%s prefill failed at token %d",
                                         q36_backend_name(s->engine->backend), i);
            s->checkpoint_valid = false;
            return 1;
        }
        for (int j = 0; j < n; j++) q36_tokens_push(&s->checkpoint, prompt->v[i + j]);
        s->checkpoint_valid = true;
        i += n;
        if (s->progress) s->progress(s->progress_ud, "prefill_chunk", i, prompt->len);
        if (s->display_progress) s->display_progress(s->display_progress_ud, "prefill_chunk", i, prompt->len);
    }
#if !defined(Q36_NO_GPU) && !defined(Q36_METAL)
    q36_q4_gpu_ple_discard(ple);
    if (muse && !s->vision_state) muse->prompt=i;
#endif
    return 0;
}

/* Image pads alone cannot identify the image that conditioned the live state. */
const q36_vision_span *q36_session_vision_spans(const q36_session *s, size_t *count) {
    if (count) *count = s && s->checkpoint_valid ? s->vision_count : 0;
    return s && s->checkpoint_valid ? s->vision_spans : NULL;
}

/* Stop before the opening marker of the first incompatible image. A moved
 * image can start earlier in either history, even with identical pad tokens. */
static int vision_prefix_limit(const q36_session *s, const q36_vision_span *images,
                               size_t count, const char **reason) {
    if ((count && !images) || (s->vision_state && !s->vision_count)) {
        *reason = "missing-image-state";
        return 0;
    }
    for (size_t i = 0; i < s->vision_count || i < count; i++) {
        const q36_vision_span *a = i < s->vision_count ? s->vision_spans+i : NULL;
        const q36_vision_span *b = i < count ? images+i : NULL;
        if (!a) *reason = "image-added";
        else if (!b) *reason = "image-removed";
        else if (a->token_start != b->token_start) *reason = "image-position";
        else if (a->embedding.token_count != b->embedding.token_count ||
                 a->embedding.grid_width != b->embedding.grid_width ||
                 a->embedding.grid_height != b->embedding.grid_height) *reason = "image-grid";
        else if (memcmp(a->embedding.fingerprint, b->embedding.fingerprint,
                        sizeof(a->embedding.fingerprint)))
            *reason = "image-identity";
        else continue;
        uint32_t start = a ? a->token_start : b->token_start;
        if (b && b->token_start < start) start = b->token_start;
        if (start > (uint32_t)s->checkpoint.len) break;
        return start ? (int)start-1 : 0;
    }
    return s->checkpoint.len;
}

static bool q36_session_live(const q36_session *s) {
    return s && s->checkpoint_valid && (!s->dist || q36_dist_session_live(s->dist));
}

bool q36_session_vision_prefix_matches(const q36_session *s,
                                       const q36_vision_span *images, size_t count) {
    const char *reason;
    return q36_session_live(s) &&
           vision_prefix_limit(s, images, count, &reason) == s->checkpoint.len;
}

#if !defined(Q36_NO_GPU) && !defined(Q36_METAL)
static int session_saved_prompt(const q36_session *s) {
    if (!s->runtime || s->engine->backend!=Q36_BACKEND_VULKAN) return 0;
    if (s->engine->ink && !s->dist) return ((ink_vk *)s->runtime)->saved.pos;
    if (q36_engine_is_qwen4(s->engine)) {
        const q36_q4_gpu *g=((q36_q4_state *)s->runtime)->gpu;
        return g ? g->prompt_pos : 0;
    }
    return 0;
}
#endif

void q36_session_preserve_prompt(q36_session *s) {
#if !defined(Q36_NO_GPU) && !defined(Q36_METAL)
    if (!s || s->engine->backend!=Q36_BACKEND_VULKAN) return;
    q36_q4_gpu *q4=NULL;
    if (s->engine->ink && !s->dist) ink_forget_prompt(s->runtime);
    else if (q36_engine_is_qwen4(s->engine)) {
        q4=((q36_q4_state *)s->runtime)->gpu;
        q4->prompt_pos=0;
    } else return;
    if (!s->checkpoint_valid || !s->checkpoint.len) return;

    /* A retry of exactly the same prompt has no suffix to regenerate logits. */
    const float *logits=q36_session_logits(s,NULL);
    if (!logits) return;
    size_t bytes=Q36_N_VOCAB*sizeof(float);
    if (!s->prompt_logits) s->prompt_logits=malloc(bytes);
    if (!s->prompt_logits) return;
    memcpy(s->prompt_logits,logits,bytes);
    if (s->dist) {
        if (!q36_dist_session_prompt(s->dist,s,s->checkpoint.len,false)) q4->prompt_pos=0;
    } else if (q4) {
        if (q36_q4_gpu_prompt_state(s,s->checkpoint.len,false)) q4->prompt_pos=s->checkpoint.len;
        else q36_q4_free_checkpoint(&q4->prompt);
    } else if (!ink_prompt_state(s,false)) ink_forget_prompt(s->runtime);
#else
    (void)s;
#endif
}

q36_prefix_match q36_session_prefix(q36_session *s, const q36_tokens *prompt,
                                    const q36_vision_span *images, size_t count) {
    int common = q36_session_common_prefix(s, prompt);
    q36_prefix_match m = {.common=common, .reason="no-live-checkpoint", .window="none"};
    if (!s || !s->checkpoint_valid) return m;
    if (!common) {
        m.reason = "no-common-prefix";
        return m;
    }
    int live = s->checkpoint.len;
    m.reason = "match";
    int limit = vision_prefix_limit(s, images, count, &m.reason);
    if (common < limit) m.reason = common == prompt->len ? "prompt-shorter" : "token-mismatch";
    int keep = common < limit ? common : limit;
    if (!keep) return m;

    /* A disk frontier saved mid-prefill may have no final logits. */
    if (keep == live && (keep < prompt->len || s->logits_host_valid || s->gpu_top2_valid ||
        s->engine->backend != Q36_BACKEND_VULKAN ||
        (!s->engine->ink && s->engine->variant != Q36_VARIANT_MUSE &&
         !q36_variant_is_qwen4(s->engine->variant)))) {
        m.reusable = keep;
        m.window = "live";
        return m;
    }
#if !defined(Q36_NO_GPU) && !defined(Q36_METAL)
    if (nc_can_rewind(s,keep)) {
        m.reusable=keep;
        m.window="mtp";
        return m;
    }
    int saved=session_saved_prompt(s);
    if (saved && saved<=keep) {
        m.reusable=saved;
        m.window="saved";
        return m;
    }
#endif
    if (s->dist || s->engine->variant != Q36_VARIANT_MUSE) return m;
    if (keep == prompt->len) keep--; /* Recover the last token's logits. */
    m.window = "expired";
#if !defined(Q36_NO_GPU) && !defined(Q36_METAL)
    if (s->engine->backend == Q36_BACKEND_VULKAN) {
        const muse_gpu *g = s->runtime;
        if ((unsigned)keep < muse_ring_start(g,g->written)) {
            if (!g->saved_written || (unsigned)keep < muse_ring_start(g,g->saved_written))
                return m;
            if ((unsigned)keep > g->prompt) keep = g->prompt;
            m.window = "saved";
        } else m.window = "live";
    } else
#endif
    {
        if (live > MUSE_WINDOW) return m;
        m.window = "live";
    }
    m.reusable = keep;
    return m;
}

int q36_session_reusable_prefix(q36_session *s, const q36_tokens *prompt) {
    return q36_session_prefix(s, prompt, NULL, 0).reusable;
}

/* The probe has already checked the target and draft windows. Restore both
 * before changing the token frontier or discarding any image identities. */
static int session_begin_sync(q36_session *s, int keep, int len, char *err, size_t errlen) {
    if (!keep) {
        q36_session_invalidate(s);
        q36_session_trim_inkling_kv(s, len);
        return 0;
    }
#if !defined(Q36_NO_GPU) && !defined(Q36_METAL)
    if (nc_can_rewind(s,keep)) {
        if (nc_rewind_one(s,keep)) return 0;
        q36_session_invalidate(s);
        if (s->dist) return 0; /* The pipeline restarts from the empty checkpoint. */
        if (err && errlen) snprintf(err,errlen,"could not rewind NemoChonk MTP");
        return 1;
    }
    if (session_saved_prompt(s)) {
        bool rewind=keep!=s->checkpoint.len;
        if (rewind && s->dist) {
            /* A new worker or a lost checkpoint needs the full prompt.
             * The first pipeline chunk resets both slices at position zero. */
            if (!q36_dist_session_prompt(s->dist,s,keep,true)) keep=0;
        } else if (rewind && !(s->engine->ink ? ink_restore_prompt(s) : q36_q4_gpu_prompt_state(s,keep,true))) {
            q36_session_invalidate(s);
            if (err && errlen) snprintf(err,errlen,"failed to restore chat prompt");
            return 1;
        }
        if (s->engine->ink) ink_forget_prompt(s->runtime);
        else {
            q36_q4_gpu *g=((q36_q4_state *)s->runtime)->gpu;
            g->prompt_pos=0;
        }
        if (rewind && keep==len) {
            memcpy(s->logits,s->prompt_logits,Q36_N_VOCAB*sizeof(float));
            s->checkpoint.len=keep;
            s->logits_host_valid=true;
            s->gpu_top2_valid=false;
            return 0;
        }
    }
#endif
    if (keep == s->checkpoint.len) return 0;
#if !defined(Q36_NO_GPU) && !defined(Q36_METAL)
    if (s->engine->backend == Q36_BACKEND_VULKAN && s->engine->variant == Q36_VARIANT_MUSE) {
        muse_gpu *g = s->runtime;
        if ((unsigned)keep < muse_ring_start(g,g->written)) {
            if (!muse_restore_prompt(g)) {
                q36_session_invalidate(s);
                if (err && errlen) snprintf(err,errlen,"failed to restore Muse prompt window");
                return 1;
            }
            g->written = g->saved_written;
        }
    }
#else
    (void)err;
    (void)errlen;
#endif
    s->checkpoint.len = keep;
    s->logits_host_valid = s->gpu_top2_valid = false;
    return 0;
}

int q36_session_sync(q36_session *s, const q36_tokens *prompt, char *err, size_t errlen) {
    if (!s || !prompt) {
        if (err && errlen) snprintf(err, errlen, "invalid sync arguments");
        return 1;
    }
    if (prompt->len <= 0) {
        if (err && errlen) snprintf(err, errlen, "empty prompt");
        return 1;
    }
    if (prompt->len >= s->ctx_size) {
        if (err && errlen) snprintf(err, errlen, "prompt exceeds context");
        return 1;
    }
    int keep = q36_session_reusable_prefix(s, prompt);
    if (session_begin_sync(s, keep, prompt->len, err, errlen)) return 1;
    if (s->vision_state) {
        free(s->vision_spans);
        s->vision_spans = NULL;
        s->vision_count = 0;
        s->vision_state = false;
    }
    return q36_session_prefill_range(s, prompt, keep, err, errlen);
}

int q36_session_sync_vision(q36_session *s, const q36_tokens *prompt,
                            const q36_vision_span *images, size_t image_count,
                            char *err, size_t errlen) {
    if (!s || !prompt || !images || image_count == 0 ||
        !q36_engine_has_vision(s->engine)) {
        if (err && errlen) snprintf(err, errlen, "invalid vision sync arguments");
        return 1;
    }
    bool ink = s->engine->ink != NULL;
    bool qwen4 = s->engine->variant == Q36_VARIANT_QWEN4_35B;
    bool muse = s->engine->variant == Q36_VARIANT_MUSE;
    bool nano = s->engine->nc != NULL;
    unsigned wrapper = nano ? 0 : 1;
    if ((nano || ink || qwen4 || muse) ? s->engine->backend != Q36_BACKEND_VULKAN : !q36_engine_uses_vulkan_runtime(s->engine)) {
        if (err && errlen) snprintf(err, errlen, "vision prompts require the Vulkan backend");
        return 1;
    }
    if (prompt->len <= 0 || prompt->len >= s->ctx_size) {
        if (err && errlen) snprintf(err, errlen, "vision prompt exceeds context");
        return 1;
    }
    int pos = q36_session_prefix(s, prompt, images, image_count).reusable;
    size_t first_image = 0;
    uint64_t previous_end = 0;
    for (size_t k = 0; k < image_count; k++) {
        const q36_vision_span *span = &images[k];
        uint64_t end = (uint64_t)span->token_start + span->embedding.token_count;
        if ((!span->embedding.data && end > (uint64_t)pos) ||
            !span->embedding.token_count ||
            !span->embedding.grid_width || !span->embedding.grid_height ||
            (uint64_t)span->embedding.grid_width * span->embedding.grid_height !=
                span->embedding.token_count ||
            span->token_start < previous_end + wrapper || end + wrapper > (uint64_t)prompt->len ||
            (nano ? span->embedding.grid_width<2 :
             (prompt->v[span->token_start-1] != s->engine->vocab.vision_start_id ||
              prompt->v[end] != s->engine->vocab.vision_end_id))) {
            if (err && errlen) snprintf(err, errlen, "malformed vision span");
            return 1;
        }
        for (uint64_t i = span->token_start; i < end; i++) {
            int id=nano ? nc_image_token(&s->engine->vocab,&span->embedding,i-span->token_start) :
                           s->engine->vocab.image_pad_id;
            if (prompt->v[i] != id) {
                if (err && errlen) snprintf(err, errlen, "vision span does not cover image tokens");
                return 1;
            }
        }
        if (end <= (uint64_t)pos) first_image++;
        previous_end = end + wrapper;
    }

    if (session_begin_sync(s, pos, prompt->len, err, errlen)) return 1;
    q36_vision_span *identities = realloc(s->vision_spans, image_count * sizeof(*identities));
    if (!identities) {
        if (err && errlen) snprintf(err, errlen, "unable to allocate image identities");
        q36_session_invalidate(s);
        return 1;
    }
    s->vision_spans = identities;
    s->vision_state = true;
    s->vision_count = first_image;

    /* Nano uses ordinary 1D positions. Only the coordinator needs pixels,
     * and both the base and draft consume the same rows during prefill. */
    if (nano) {
        memcpy(identities,images,image_count*sizeof(*images));
        s->vision_count=image_count;
        int rc=q36_session_prefill_range(s,prompt,pos,err,errlen);
        for (size_t k=0;k<image_count;k++) identities[k].embedding.data=NULL;
        if (rc) q36_session_invalidate(s);
        return rc;
    }

    if (s->dist) {
        int rc = q36_dist_session_set_vision(s->dist, images, image_count, err, errlen);
        if (!rc) rc = q36_session_prefill_range(s, prompt, pos, err, errlen);
        if (rc) {
            q36_session_invalidate(s);
            return rc;
        }
        for (size_t k = first_image; k < image_count; k++) {
            identities[k] = images[k];
            identities[k].embedding.data = NULL;
        }
        s->vision_count = image_count;
        return 0;
    }

#ifndef Q36_NO_GPU
    uint32_t cap;
#ifndef Q36_METAL
    if (ink) cap = ink_vk_batch(s->engine->prefill_cap_override);
    else if (qwen4) cap = q36_q4_gpu_prefill_cap(s->engine);
    else if (muse) cap = ((muse_gpu *)s->runtime)->batch;
    else
#endif
        cap = ((q36_vulkan_runtime *)s->runtime)->prefill_cap;
    if (!pos) q36_gpu_stream_expert_cache_reset_route_hotness();
    for (size_t k = first_image; k < image_count; k++) {
        const q36_vision_span *span = &images[k];
        q36_tokens prefix = *prompt;
        prefix.len = (int)span->token_start;
        int rc = q36_session_prefill_range(s, &prefix, pos, err, errlen);
        if (rc != 0) return rc;
        pos = prefix.len;
        uint32_t base = (uint32_t)((int32_t)pos + s->rope_delta);
        uint32_t *positions = NULL;
        if (!ink && !muse) {
            positions = malloc((uint64_t)span->embedding.token_count * 3u * sizeof(*positions));
            if (!positions) {
                if (err && errlen) snprintf(err, errlen, "unable to allocate vision positions");
                return 1;
            }
            for (uint32_t i = 0; i < span->embedding.token_count; i++) {
                positions[i * 3u] = base;
                positions[i * 3u + 1u] = base + i / span->embedding.grid_width;
                positions[i * 3u + 2u] = base + i % span->embedding.grid_width;
            }
        }
        uint32_t done = 0;
        while (done < span->embedding.token_count) {
            if (s->cancel && s->cancel(s->cancel_ud)) {
                if (err && errlen) snprintf(err, errlen, "interrupted");
                free(positions);
                s->checkpoint_valid = false;
                return Q36_SESSION_SYNC_INTERRUPTED;
            }
            uint32_t n = span->embedding.token_count - done;
            if (n > cap) n = cap;
            const float *embedding = span->embedding.data + (uint64_t)done * Q36_N_EMBD;
            bool logits = pos + (int)n == prompt->len;
            bool ok = q36_session_reserve_kv(s, (uint32_t)pos + n, (uint32_t)s->checkpoint.len);
            if (ok) {
#ifndef Q36_METAL
                if (ink) {
                    q36_dump_select(s, pos, n, logits);
                    ok = ink_vk_forward(s, NULL, embedding, n, pos, logits);
                    s->dump_active = false;
                } else if (muse) {
                    q36_dump_select(s, pos, n, logits);
                    ok = muse_gpu_forward_input(s, NULL, embedding, n, pos, logits);
                    s->dump_active = false;
                } else if (qwen4) {
                    q36_dump_select(s, pos, n, logits);
                    int tokens[Q36_GPU_QWEN4_BATCH_MAX];
                    for (uint32_t t = 0; t < n; t++) tokens[t] = s->engine->vision_ple_token;
                    ok = q36_q4_gpu_forward_batch(s, tokens, n, pos, logits,
                                                   0, Q36_N_LAYER-1, NULL, NULL, embedding,
                                                   positions + 3u*done);
                    s->dump_active = false;
                }
                else
#endif
                    ok = q36_forward_embeddings_vulkan(s, prompt->v + pos, embedding,
                            positions + (uint64_t)done * 3u, n, (uint32_t)pos, logits);
            }
            if (!ok) {
                if (err && errlen) snprintf(err, errlen,
                                             "vision prefill failed at token %d", pos);
                s->checkpoint_valid = false;
                free(positions);
                return 1;
            }
            for (uint32_t i = 0; i < n; i++)
                q36_tokens_push(&s->checkpoint, prompt->v[pos + (int)i]);
            s->checkpoint_valid = true;
            pos += (int)n;
            done += n;
            if (s->progress) s->progress(s->progress_ud, "prefill_chunk", pos, prompt->len);
            if (s->display_progress) s->display_progress(s->display_progress_ud, "prefill_chunk", pos, prompt->len);
        }
        free(positions);
        if (!ink && !muse) {
            uint32_t extent = span->embedding.grid_width > span->embedding.grid_height ?
                              span->embedding.grid_width : span->embedding.grid_height;
            s->rope_delta = (int32_t)(base + extent) - pos;
        }
        s->vision_spans[k] = *span;
        s->vision_spans[k].embedding.data = NULL;
        s->vision_count = k + 1;
    }
    int rc = q36_session_prefill_range(s, prompt, pos, err, errlen);
#ifndef Q36_METAL
    /* Protect only the complete prompt, never a text run between images. */
    if (!rc && muse) ((muse_gpu *)s->runtime)->prompt = prompt->len;
#endif
    return rc;
#else
    (void)previous_end;
    (void)pos;
    (void)first_image;
    return 1;
#endif
}

bool q36_session_has_vision_state(const q36_session *s) {
    return s && s->vision_state;
}

bool q36_session_rewrite_requires_rebuild(int live_len, int canonical_len, int common) {
    if (live_len < 0 || canonical_len < 0 || common < 0) return true;
    if (common > live_len || common > canonical_len) return true;
    return common < live_len;
}

q36_session_rewrite_result q36_session_rewrite_from_common(q36_session *s, const q36_tokens *prompt, int common,
                                                           char *err, size_t errlen) {
    if (!s || !prompt || common < 0 || common > prompt->len) {
        if (err && errlen) snprintf(err, errlen, "invalid rewrite arguments");
        return Q36_SESSION_REWRITE_ERROR;
    }
#if !defined(Q36_NO_GPU) && !defined(Q36_METAL)
    if (nc_can_rewind(s,common) && !nc_rewind_one(s,common)) {
        q36_session_invalidate(s);
        return Q36_SESSION_REWRITE_REBUILD_NEEDED;
    }
#endif
    if (q36_session_rewrite_requires_rebuild(s->checkpoint.len, prompt->len, common)) {
        if (err && errlen) snprintf(err, errlen, "checkpoint suffix cannot be rewound");
        return Q36_SESSION_REWRITE_REBUILD_NEEDED;
    }
    if (common == s->checkpoint.len && common == prompt->len) return Q36_SESSION_REWRITE_OK;
    s->checkpoint.len = common;
    s->checkpoint_valid = true;
    if (q36_session_prefill_range(s, prompt, common, err, errlen) != 0) {
        return Q36_SESSION_REWRITE_ERROR;
    }
    return Q36_SESSION_REWRITE_OK;
}

int q36_session_common_prefix(q36_session *s, const q36_tokens *prompt) {
    int n;
    int i;
    if (!prompt || !q36_session_live(s)) return 0;
    n = s->checkpoint.len < prompt->len ? s->checkpoint.len : prompt->len;
    i = 0;
    while (i < n && s->checkpoint.v[i] == prompt->v[i]) i++;
    return i;
}

static bool q36_session_ensure_logits_host(q36_session *s) {
    if (!s || !s->logits) return false;
    if (s->logits_host_valid) return true;
#ifndef Q36_NO_GPU
#if !defined(Q36_METAL)
    if (s->engine->nc && s->gpu_top2_valid) {
        nc_gpu *g=s->runtime;
        s->logits_host_valid=q36_gpu_tensor_read(g->logits,0,s->logits,NC_VOCAB*4) &&
                             q36_all_finite(s->logits,NC_VOCAB);
        return s->logits_host_valid;
    }
    if (s->engine->ink && s->engine->backend==Q36_BACKEND_VULKAN) {
        ink_vk *g=s->runtime;
        if (!s->gpu_top2_valid || !g || !q36_gpu_tensor_read(g->buf[IV_LOGITS],0,s->logits,INK_VOCAB*4)) return false;
        s->logits_host_valid=true;
        return true;
    }
    if (q36_variant_is_qwen4(s->engine->variant) && s->engine->backend==Q36_BACKEND_VULKAN) {
        q36_q4_state *st=s->runtime;
        q36_q4_gpu *g=st ? st->gpu : NULL;
        if (!s->gpu_top2_valid || !g || !q36_gpu_tensor_read(g->v[Q4_LOGITS],0,s->logits,Q36_N_VOCAB*sizeof(float))) return false;
        s->logits_host_valid=q36_all_finite(s->logits,Q36_N_VOCAB);
        return s->logits_host_valid;
    }
#endif
    if (q36_engine_uses_vulkan_runtime(s->engine)) {
        q36_vulkan_runtime *rt = (q36_vulkan_runtime *)s->runtime;
        if (rt && q36_gpu_tensor_read(
                rt->logits, 0, s->logits,
                (uint64_t)Q36_N_VOCAB * sizeof(*s->logits))) {
            s->logits_host_valid = true;
            return true;
        }
    }
#endif
    return false;
}

int q36_session_argmax(q36_session *s) {
    if (!s || !s->logits) return -1;
    if (s->gpu_top2_valid) return s->gpu_top2[0];
    if (!q36_session_ensure_logits_host(s)) return -1;
    return sample_argmax(s->logits, Q36_N_VOCAB);
}

int q36_session_argmax_excluding(q36_session *s, int excluded_id) {
    int best = -1;
    float best_logit = Q36_NEG_INF;
    if (!s || !s->logits) return -1;
    if (s->gpu_top2_valid) {
        return s->gpu_top2[0] == excluded_id
            ? s->gpu_top2[1] : s->gpu_top2[0];
    }
    if (!q36_session_ensure_logits_host(s)) return -1;
    for (uint32_t i = 0; i < Q36_N_VOCAB; i++) {
        float v;
        if ((int)i == excluded_id) continue;
        v = s->logits[i];
        if (best < 0 || v > best_logit) {
            best = (int)i;
            best_logit = v;
        }
    }
    return best;
}

void q36_session_begin_sampling(q36_session *s, float presence_penalty) {
    s->presence_penalty = presence_penalty;
    if (presence_penalty == 0) return;
    size_t bytes = Q36_N_VOCAB * sizeof(float);
    if (!s->presence_bias) {
        s->presence_bias = xmalloc(bytes);
        s->penalized_logits = xmalloc(bytes);
    }
    memset(s->presence_bias, 0, bytes);
}

void q36_session_note_output(q36_session *s, int token) {
    if (s->presence_penalty != 0 && (uint32_t)token < Q36_N_VOCAB)
        s->presence_bias[token] = s->presence_penalty;
}

/* Keep raw logits for checkpoints and logprobs. A draft row sees the
 * preceding tokens in its block, but they are not yet committed. */
static float *session_sampling_logits(q36_session *s, float *raw,
                                      const int *pending, int n) {
    if (s->presence_penalty == 0) return raw;
    float *out = s->penalized_logits;
    for (uint32_t i = 0; i < Q36_N_VOCAB; i++) out[i] = raw[i] - s->presence_bias[i];
    for (int i = 0; i < n; i++) {
        int id = pending[i];
        out[id] = raw[id] - s->presence_penalty;
    }
    return out;
}

#ifndef Q36_NO_GPU
/* A positive penalty cannot dislodge a winner that hasn't appeared yet.
 * Only read back rows where the winner could change. Keep the cached top
 * two raw so a rejected draft never changes the next sampling frontier. */
static int session_verify_prefix(q36_session *s, const int *tokens, const int *tops,
                                 int count, int eos, int excluded,
                                 const q36_gpu_tensor *rows, uint32_t stride) {
    if (s->presence_penalty == 0)
        return q36_mtp_accepted_prefix(tokens, tops, count, eos, excluded);
    int n = 1;
    while (n < count && tokens[n-1] != eos) {
        int top = tops[2*(n-1)];
        if (top == excluded) top = tops[2*(n-1)+1];
        bool check = s->presence_penalty < 0 || (uint32_t)top >= Q36_N_VOCAB ||
                     s->presence_bias[top] != 0;
        for (int i = 0; i < n && !check; i++) check = tokens[i] == top;
        if (check) {
            uint64_t offset = (uint64_t)(n-1) * stride * sizeof(float);
            if (!q36_gpu_tensor_read(rows, offset, s->sample_probs, Q36_N_VOCAB * sizeof(float)))
                break;
            float *row = session_sampling_logits(s, s->sample_probs, tokens, n);
            top = sample_argmax_margin(row, Q36_N_VOCAB, excluded, NULL);
        }
        if (tokens[n] != top) break;
        n++;
    }
    return n;
}
#endif

int q36_session_sample_excluding(q36_session *s, int excluded_id,
                                  float temperature, int top_k, float top_p,
                                  float min_p, uint64_t *rng) {
    if (!s || !s->logits || excluded_id >= (int)Q36_N_VOCAB) return -1;
    if (!rng) temperature = 0;
    if (temperature <= 0 && s->presence_penalty == 0)
        return q36_session_argmax_excluding(s, excluded_id);
    if (!q36_session_ensure_logits_host(s)) return -1;
    float *logits = session_sampling_logits(s, s->logits, NULL, 0);
    float saved = 0;
    if (excluded_id >= 0) {
        saved = logits[excluded_id];
        logits[excluded_id] = -INFINITY;
    }
    int token = q36_sample_top_p_min_p(logits, Q36_N_VOCAB, temperature,
                                       top_k, top_p, min_p, rng, s->sample_probs);
    if (excluded_id >= 0) logits[excluded_id] = saved;
    return token;
}

int q36_session_sample(q36_session *s, float temperature, int top_k, float top_p, float min_p, uint64_t *rng) {
    return q36_session_sample_excluding(s, -1, temperature, top_k, top_p, min_p, rng);
}

int q36_session_sample_penalized(q36_session *s,
                                 float temperature, int top_k,
                                 float top_p, float min_p,
                                 const int *tokens, int n_tokens,
                                 float presence_penalty,
                                 float frequency_penalty,
                                 uint64_t *rng) {
    if (!s || !s->logits || !rng) return -1;
    if (!tokens || n_tokens <= 0 ||
        (presence_penalty == 0.0f && frequency_penalty == 0.0f)) {
        return q36_session_sample(s, temperature, top_k, top_p, min_p, rng);
    }
    if (!q36_session_ensure_logits_host(s)) return -1;

    return q36_sample_logits_penalized(
        s->logits, Q36_N_VOCAB, temperature, top_k, top_p, min_p,
        tokens, n_tokens, presence_penalty, frequency_penalty,
        rng, s->sample_probs);
}

int q36_session_sample_penalized_excluding(q36_session *s, int excluded_id,
                                           float temperature, int top_k, float top_p, float min_p,
                                           const int *tokens, int n_tokens,
                                           float presence, float frequency, uint64_t *rng) {
    if (excluded_id < 0)
        return q36_session_sample_penalized(s, temperature, top_k, top_p, min_p,
                                             tokens, n_tokens, presence, frequency, rng);
    if (!s || excluded_id >= (int)Q36_N_VOCAB || !rng) return -1;
    if (!tokens || n_tokens <= 0 || (presence == 0.0f && frequency == 0.0f))
        return q36_session_sample_excluding(s, excluded_id, temperature, top_k, top_p, min_p, rng);
    if (!q36_session_ensure_logits_host(s)) return -1;
    float saved = s->logits[excluded_id];
    s->logits[excluded_id] = -INFINITY;
    int token = q36_sample_logits_penalized(s->logits, Q36_N_VOCAB,
        temperature, top_k, top_p, min_p, tokens, n_tokens, presence, frequency, rng, s->sample_probs);
    s->logits[excluded_id] = saved;
    return token;
}

int q36_session_argmax_penalized_excluding(q36_session *s, int excluded_id,
                                           const int *tokens, int n_tokens,
                                           float presence, float frequency) {
    if (excluded_id < 0) return -1;
    uint64_t rng = 1;
    return q36_session_sample_penalized_excluding(s, excluded_id, 0, 0, 1, 0,
                                                  tokens, n_tokens, presence, frequency, &rng);
}

bool q36_session_in_think(q36_session *s) {
    if (!s || !s->checkpoint_valid) return false;
    const q36_vocab *vocab = &s->engine->vocab;
    for (int i = s->checkpoint.len - 1; i >= 0; i--) {
        int t = s->checkpoint.v[i];
        if (t == vocab->think_end_id) return false;
        if (t == vocab->think_start_id) return true;
    }
    return false;
}

/* Native recipients are parsed by the chat stream, even with display off.
 * Qwen uses control IDs, so quoted tag spellings cannot start a block. */
void q36_loop_note(q36_loop_guard *g, q36_engine *e, int token, const q36_chat_stream *chat) {
    bool thinking = g->thinking;
    if (e->ink || q36_engine_is_muse(e)) thinking = chat->thinking;
    else if (token == e->vocab.think_start_id) thinking = true;
    else if (token == e->vocab.think_end_id) thinking = false;
    if (!thinking || !g->thinking || token == e->vocab.think_start_id) {
        *g = (q36_loop_guard){.thinking = thinking};
    } else {
        g->count++;
    }
}

/* Require three copies within this thinking block, even when the check
 * falls partway through a copy. Short cycles must persist for 384 tokens. */
static int loop_period(const int *tokens, int len, q36_loop_guard *g) {
    int n = g->count;
    if (!g->thinking || n < Q36_LOOP_MIN_TOKENS || n > len || n < g->next_check) return 0;
    g->next_check = n + 32;
    const int *v = tokens + len - n;
    for (int p = 1; p <= 2048 && 3*p <= n; p++) {
        if (v[n-1] != v[n-1-p] || v[n-1] != v[n-1-2*p]) continue;
        int span = 3*p > Q36_LOOP_MIN_TOKENS ? 3*p : Q36_LOOP_MIN_TOKENS;
        if (!memcmp(v+n-span, v+n-span+p, (size_t)(span-p)*sizeof(*v))) return p;
    }
    return 0;
}

bool q36_session_inkling_reasoning_loop(q36_session *s, int start) {
    if (!s || !s->engine->ink || !s->checkpoint_valid || start < 0 || start >= s->checkpoint.len)
        return false;
    q36_loop_guard g = {.thinking = true, .count = s->checkpoint.len - start};
    return loop_period(s->checkpoint.v, s->checkpoint.len, &g) != 0;
}

/* Check raw bytes only on a match. Hidden native reasoning may never
 * reach the terminal's UTF-8 buffer. */
static bool loop_at_character_boundary(q36_session *s) {
    int continuation = 0;
    for (int i = s->checkpoint.len-1; i >= 0; i--) {
        size_t len;
        char *piece = q36_token_text(s->engine, s->checkpoint.v[i], &len);
        while (len) {
            unsigned char c = piece[--len];
            if ((c & 0xc0) != 0x80) {
                free(piece);
                return continuation >= (c < 0xc0 ? 0 : c < 0xe0 ? 1 : c < 0xf0 ? 2 : 3);
            }
            if (++continuation == 3) break;
        }
        free(piece);
        if (continuation == 3) break;
    }
    return true;
}

int q36_session_loop_period(q36_session *s, q36_loop_guard *g, int *close_token) {
    if (!s || !s->checkpoint_valid) return 0;
    q36_engine *e = s->engine;
    int period = loop_period(s->checkpoint.v, s->checkpoint.len, g);
    if (!period) return 0;
    if (!loop_at_character_boundary(s)) {
        /* A fixed stride could keep landing in the same split character. */
        g->next_check = 0;
        return 0;
    }
    *close_token = q36_engine_is_muse(e) ? e->vocab.im_end_id : e->vocab.think_end_id;
    return *close_token >= 0 ? period : 0;
}

#ifdef Q36_TEST_HOOKS
int q36_test_loop_period(const int *tokens, int len, q36_loop_guard *g) {
    return loop_period(tokens, len, g);
}
#endif

/* An EOS while the transcript's <think> block is still unclosed would end the
 * reply with no visible text at all: quantized models near-tie </think> and
 * EOS right after the forced-open <think>.  Callers map that EOS to </think>
 * and keep decoding; at most one substitution per think block, since the
 * close itself ends the in-think state. */
int q36_session_eos_to_think_close(q36_session *s, int token) {
    if (!s || token != s->engine->vocab.eos_id) return token;
    int close = s->engine->vocab.think_end_id;
    if (close < 0 || !q36_session_in_think(s)) return token;
    return close;
}

int q36_session_token_rank(q36_session *s, int token, int max_rank) {
    if (!s || !s->logits || token < 0 || token >= (int)Q36_N_VOCAB ||
        max_rank <= 0) return 0;
    if (s->gpu_top2_valid) {
        if (s->gpu_top2[0] == token) return 1;
        if (s->gpu_top2[1] == token) return max_rank >= 2 ? 2 : 0;
        if (max_rank <= 2) return 0;
    }
    if (!q36_session_ensure_logits_host(s)) return 0;
    float target = s->logits[token];
    if (!isfinite(target)) return 0;
    int rank = 1;
    for (uint32_t i = 0; i < Q36_N_VOCAB; i++) {
        if ((int)i == token || !isfinite(s->logits[i])) continue;
        if (s->logits[i] > target ||
            (s->logits[i] == target && (int)i < token)) {
            if (++rank > max_rank) return 0;
        }
    }
    return rank;
}

static double q36_logits_exp_sum(const float *logits, float max_logit) {
    double sum = 0.0;
    for (uint32_t i = 0; i < Q36_N_VOCAB; i++) {
        float v = logits[i];
        if (isfinite(v)) sum += exp((double)v - (double)max_logit);
    }
    return sum;
}

bool q36_session_token_logprob(q36_session *s, int token, double *logprob) {
    if (!s || !s->checkpoint_valid || !s->checkpoint.len || !logprob ||
        token < 0 || token >= (int)Q36_N_VOCAB) return false;
    const float *logits = q36_session_logits(s, NULL);
    if (!logits) return false;
    float max_logit = -INFINITY;
    for (uint32_t i = 0; i < Q36_N_VOCAB; i++) {
        float v = logits[i];
        if (!isfinite(v)) return false;
        if (v > max_logit) max_logit = v;
    }
    *logprob = (double)logits[token] - max_logit - log(q36_logits_exp_sum(logits, max_logit));
    return true;
}

int q36_session_top_logprobs(q36_session *s, q36_token_score *out, int k) {
    float max_logit = Q36_NEG_INF;
    if (!s || !out || !s->logits || k <= 0 ||
        !q36_session_ensure_logits_host(s)) return 0;
    if (k > (int)Q36_N_VOCAB) k = (int)Q36_N_VOCAB;
    for (int i = 0; i < k; i++) {
        out[i].id = -1;
        out[i].logit = Q36_NEG_INF;
        out[i].logprob = Q36_NEG_INF;
    }
    for (uint32_t i = 0; i < Q36_N_VOCAB; i++) {
        float v = s->logits[i];
        if (!isfinite(v)) continue;
        if (v > max_logit) max_logit = v;
        for (int j = 0; j < k; j++) {
            if (out[j].id < 0 || v > out[j].logit) {
                for (int l = k - 1; l > j; l--) out[l] = out[l - 1];
                out[j].id = (int)i;
                out[j].logit = v;
                break;
            }
        }
    }
    if (!isfinite(max_logit)) return 0;
    {
        double logsum = (double)max_logit + log(q36_logits_exp_sum(s->logits, max_logit));
        for (int i = 0; i < k && out[i].id >= 0; i++) {
            out[i].logprob = (float)((double)out[i].logit - logsum);
        }
    }
    return k;
}

static int q36_session_eval_internal(q36_session *s, int token,
                                     char *err, size_t errlen) {
    uint32_t pos;
    if (!s) {
        if (err && errlen) snprintf(err, errlen, "missing session");
        return 1;
    }
    if (s->checkpoint.len >= s->ctx_size) {
        if (err && errlen) snprintf(err, errlen, "context exhausted");
        return 1;
    }
    if (s->dist) {
        int rc = q36_dist_session_eval(s->dist, s, &s->checkpoint, token,
                                       s->logits, err, errlen);
        if (rc) {
            s->checkpoint_valid = false;
            return rc;
        }
        q36_tokens_push(&s->checkpoint, token);
        s->checkpoint_valid = true;
        return 0;
    }
    if (!q36_session_reserve_kv(s, (uint32_t)s->checkpoint.len + 1u,
                                (uint32_t)s->checkpoint.len)) {
        if (err && errlen) snprintf(err, errlen, "failed to grow KV cache");
        return 1;
    }

    pos = (uint32_t)s->checkpoint.len;
    q36_dump_select(s, pos, 1, false);
    bool ok = (q36_engine_uses_vulkan_runtime(s->engine)
#ifndef Q36_NO_GPU
          ? q36_forward_token_vulkan(s, token, pos, true)
#else
          ? false
#endif
          : q36_forward_token_cpu(s, token, pos, true));
#ifndef Q36_NO_GPU
    if (ok && s->dump_active && q36_engine_uses_vulkan_runtime(s->engine))
        ok = q36_dump_activations_gpu(s);
#endif
    s->dump_active = false;
    if (!ok) {
        if (err && errlen) snprintf(err, errlen, "%s decode failed at pos %d",
                                     q36_backend_name(s->engine->backend),
                                     s->checkpoint.len);
        s->checkpoint_valid = false;
        return 1;
    }

    q36_tokens_push(&s->checkpoint, token);
    s->checkpoint_valid = true;
    return 0;
}

int q36_session_eval(q36_session *s, int token, char *err, size_t errlen) {
    return q36_session_eval_internal(s, token, err, errlen);
}

#ifndef Q36_NO_GPU
static bool q36_sessions_eval_batch_vulkan_supported(q36_decode_item *items,
                                                      int count,
                                                      q36_engine *e) {
    const char *enabled = getenv("Q36_VK_SESSION_BATCH");
    if ((enabled && enabled[0] && !strcmp(enabled, "0")) ||
        !items || count < 2 || count > 8 || !e ||
        !q36_engine_uses_vulkan_runtime(e) || e->ssd_streaming || e->activation_dump_prefix) {
        return false;
    }
    for (int i = 0; i < count; i++) {
        q36_session *s = items[i].session;
        if (s && s->vision_state) return false;
        q36_vulkan_runtime *rt = s ? s->runtime : NULL;
        if (!s || s->engine != e || !s->checkpoint_valid || !rt ||
            rt->prefill_cap < (uint32_t)count) {
            return false;
        }
        for (uint32_t il = 0; il < Q36_N_LAYER; il++) {
            if (!q36_layer_is_full_attention(il)) continue;
            q36_vulkan_full_attn_cache *cache = &rt->full[il];
            bool f16 = cache->type_k == Q36_KV_CACHE_F16 &&
                       cache->type_v == Q36_KV_CACHE_F16;
            bool resident = cache->type_k == Q36_KV_CACHE_Q8_0 &&
                            cache->type_v == Q36_KV_CACHE_Q4_0;
            if (!f16 && !resident) return false;
        }
    }
    return true;
}
#endif

int q36_sessions_eval_batch(q36_decode_item *items, int count,
                            char *err, size_t errlen) {
    if (!items || count <= 0) {
        if (err && errlen) snprintf(err, errlen, "empty decode batch");
        return 1;
    }
    if (count == 1) {
        return q36_session_eval(items[0].session, items[0].token, err, errlen);
    }

    q36_session *first = items[0].session;
    if (!first || !first->engine) {
        if (err && errlen) snprintf(err, errlen, "decode batch has no session");
        return 1;
    }
    q36_engine *e = first->engine;
    for (int i = 0; i < count; i++) {
        q36_session *s = items[i].session;
        if (!s || s->engine != e) {
            if (err && errlen) {
                snprintf(err, errlen,
                         "decode batch item %d belongs to a different engine", i);
            }
            return 1;
        }
        if (items[i].token < 0 || items[i].token >= (int)Q36_N_VOCAB) {
            if (err && errlen) {
                snprintf(err, errlen,
                         "decode batch item %d has an invalid token", i);
            }
            return 1;
        }
        if (s->checkpoint.len >= s->ctx_size) {
            if (err && errlen) {
                snprintf(err, errlen,
                         "decode batch item %d reached its context limit", i);
            }
            return 1;
        }
        if (!q36_session_reserve_kv(s, (uint32_t)s->checkpoint.len + 1u,
                                    (uint32_t)s->checkpoint.len)) {
            if (err && errlen) snprintf(err, errlen,
                                        "decode batch item %d failed to grow KV cache", i);
            return 1;
        }
        for (int j = 0; j < i; j++) {
            if (items[j].session == s) {
                if (err && errlen) {
                    snprintf(err, errlen,
                             "decode batch repeats session at items %d and %d",
                             j, i);
                }
                return 1;
            }
        }
    }

#ifndef Q36_NO_GPU
    if (!e->dist && q36_sessions_eval_batch_vulkan_supported(items, count, e)) {
        bool ok = q36_sessions_eval_batch_vulkan(items, count);
        if (!ok) {
            for (int i = 0; i < count; i++) q36_session_invalidate(items[i].session);
            if (err && errlen) {
                snprintf(err, errlen, "%s batched decode failed",
                         q36_backend_name(e->backend));
            }
            return 1;
        }
        for (int i = 0; i < count; i++) {
            q36_session *s = items[i].session;
            q36_tokens_push(&s->checkpoint, items[i].token);
            s->checkpoint_valid = true;

        }
        if (getenv("Q36_VK_SESSION_BATCH_LOG")) {
            fprintf(stderr, "q36: %s session batch rows=%d native=1\n",
                    q36_backend_name(e->backend), count);
        }
        return 0;
    }
#endif

    for (int i = 0; i < count; i++) {
        if (q36_session_eval(items[i].session, items[i].token,
                             err, errlen) != 0) {
            for (int j = 0; j < count; j++) q36_session_invalidate(items[j].session);
            return 1;
        }
    }
    if (getenv("Q36_VK_SESSION_BATCH_LOG")) {
        fprintf(stderr, "q36: session batch rows=%d native=0 ordered=1\n", count);
    }
    return 0;
}

int q36_sessions_eval_batch_with_prefill(
        q36_decode_item *items, int count,
        q36_session *prefill_session, const q36_tokens *prefill_prompt,
        char *err, size_t errlen) {
    if (!items || count <= 0 || !prefill_session || !prefill_prompt ||
        !prefill_session->engine) {
        if (err && errlen) snprintf(err, errlen, "invalid mixed model batch");
        return 1;
    }
    if (!prefill_session->checkpoint_valid ||
        prefill_prompt->len <= prefill_session->checkpoint.len ||
        prefill_prompt->len >= prefill_session->ctx_size ||
        !q36_tokens_starts_with(prefill_prompt, &prefill_session->checkpoint)) {
        if (err && errlen) {
            snprintf(err, errlen,
                     "mixed prefill must extend a valid session checkpoint");
        }
        return 1;
    }
    for (int i = 0; i < count; i++) {
        q36_session *s = items[i].session;
        if (!s || s == prefill_session ||
            s->engine != prefill_session->engine ||
            !s->checkpoint_valid || s->checkpoint.len >= s->ctx_size ||
            items[i].token < 0 || items[i].token >= (int)Q36_N_VOCAB) {
            if (err && errlen) snprintf(err, errlen, "invalid mixed decode item %d", i);
            return 1;
        }
        for (int j = 0; j < i; j++) {
            if (items[j].session == s) {
                if (err && errlen) {
                    snprintf(err, errlen,
                             "mixed decode repeats session at items %d and %d",
                             j, i);
                }
                return 1;
            }
        }
    }

    int rc = q36_session_sync(prefill_session, prefill_prompt, err, errlen);
    if (rc != 0) return rc;
    rc = q36_sessions_eval_batch(items, count, err, errlen);
    if (rc != 0) q36_session_invalidate(prefill_session);
    return rc;
}

#ifndef Q36_NO_GPU
static void q36_mtp_commit_tokens(q36_session *s,const int *tokens,int count,int *accepted) {
    for (int i=0;i<count;i++) {
        if (accepted) accepted[i]=tokens[i];
        q36_tokens_push(&s->checkpoint,tokens[i]);
    }
    s->checkpoint_valid=true;
}
#endif

#if !defined(Q36_NO_GPU) && !defined(Q36_METAL)
static int q36_q4_mtp_step(q36_session *s, int first, int budget, int eos, int excluded,
                           int *accepted, int capacity, q36_token_boundary_fn boundary,
                           void *ud, char *err, size_t errlen) {
    uint32_t pos=s->checkpoint.len;
    q36_q4_gpu *g=((q36_q4_state *)s->runtime)->gpu;
    uint32_t out_type=s->engine->weights.output->type;
    /* The pipeline negotiates its own verifier, including Q8_0 output heads. */
    bool batched=s->dist || (g->batch_cap>=2 && q36_gpu_inkling_tiled(0) &&
        out_type>=Q36_TENSOR_Q4_K && out_type<=Q36_TENSOR_Q6_K);
    int tokens[Q36_MTP_VERIFY_MAX]={first};
    int count=s->engine->mtp_draft_tokens;
    if (count>budget) count=budget;
    if (count>capacity) count=capacity;
    if (count>s->ctx_size-s->checkpoint.len) count=s->ctx_size-s->checkpoint.len;
    if (count<2 || !s->checkpoint_valid || !pos || (uint32_t)first>=Q36_N_VOCAB ||
        first==eos || (boundary && boundary(ud,first))) goto single;

    /* Matching passages supply their shared continuation. On fresh text the
     * embedded predictor proposes just one token for the pair verifier. */
    int copied=0;
    if (batched && count>2 && s->engine->mtp_margin<=0 && !getenv("Q36_MTP_LOOKUP_OFF")) {
        int cap=s->dist ? q36_dist_session_verify_cap(s->dist) : (int)g->batch_cap;
        if (count>cap) count=cap;
        if (count>2) copied=q36_q4_mtp_lookup(s->checkpoint.v,pos,first,tokens,count);
        if (copied) count=copied;
    }
    /* A rejected pair costs more than a target step. After six misses
     * probe every fourth token, but always verify a matching passage. */
    bool adaptive=!s->dist && batched && s->engine->mtp_draft_tokens>2 && s->engine->mtp_margin<=0;
    q36_q4_mtp_gpu *d=adaptive ? g->mtp : NULL;
    if (!copied && d && d->pause) {
        d->pause--;
        goto single;
    }
    if (!copied) {
        q36_q4_gpu_row(g,0);
        bool ok;
        if (s->engine->distributed.mtp_worker) {
            float hidden[Q36_N_EMBD];
            ok=q36_dist_session_draft(s->dist,s,&s->checkpoint,first,hidden,err,errlen)==0 &&
               q36_gpu_tensor_write(g->v[Q4_X],0,hidden,Q36_N_EMBD*sizeof(float));
        } else {
            ok=q36_q4_gpu_mtp_row(s,g->mtp->hidden,first,pos-1,true);
        }
        ok=ok && q36_q4_gpu_mtp_proposal(s,excluded,&tokens[1]);
        if (!ok) {
            if (err && errlen) snprintf(err,errlen,"Qwen4 MTP draft failed at pos %u",pos);
            q36_session_invalidate(s);
            return -1;
        }
        if (tokens[1]<0) goto single;
        count=2;
    }
    for (int i=1;i<count;i++) {
        if (tokens[i]==excluded || (boundary && boundary(ud,tokens[i]))) count=i;
        else if (tokens[i]==eos) count=i+1;
    }
    if (count==1) goto single;
    if (s->dist) {
        int keep=q36_session_verify_pipeline(s,tokens,count,eos,excluded,err,errlen);
        if (keep<1) return -1;
        memcpy(accepted,tokens,(size_t)keep*sizeof(*accepted));
        q36_mtp_stats_add(count-1,keep-1,keep==count,count,copied ? 1 : 0);
        return keep;
    }
    if (batched) {
        int keep=0;
        if (q36_session_reserve_kv(s,pos+count,pos))
            keep=q36_q4_gpu_mtp_verify(s,tokens,count,pos,eos,excluded);
        if (!keep) {
            if (err && errlen) snprintf(err,errlen,"Qwen4 MTP verification failed at pos %u",pos);
            q36_session_invalidate(s);
            return -1;
        }
        q36_mtp_commit_tokens(s,tokens,keep,accepted);
        if (d && keep>1) d->misses=d->pause=0;
        else if (d && !copied && ++d->misses>=6) d->pause=3;
        q36_mtp_stats_add(count-1,keep-1,keep==count,count,copied ? 1 : 0);
        return keep;
    }
    if (q36_session_eval_internal(s,first,err,errlen)) return -1;
    accepted[0]=first;
    int top;
    if (s->presence_penalty != 0) {
        if (!q36_session_ensure_logits_host(s)) return -1;
        float *row = session_sampling_logits(s, s->logits, tokens, 1);
        top = sample_argmax_margin(row, Q36_N_VOCAB, excluded, NULL);
    } else {
        top = q36_session_argmax_excluding(s, excluded);
    }
    bool match = tokens[1] == top;
    if (match) {
        if (q36_session_eval_internal(s,tokens[1],err,errlen)) return -1;
        accepted[1]=tokens[1];
    }
    q36_mtp_stats_add(1,match,match,2,0);
    return 1+match;
single:
    if (q36_session_eval_internal(s,first,err,errlen)) return -1;
    accepted[0]=first;
    return 1;
}

static int muse_dflash_step(q36_session *s,int first,int budget,int eos,int excluded,
        int *accepted,int capacity,q36_token_boundary_fn boundary,void *ud,char *err,size_t errlen) {
    muse_gpu *g=s->runtime;
    muse_draft *d=g->draft;
    int pos=s->checkpoint.len,n=s->engine->mtp_draft_tokens;
    /* A second wave of draft projections costs more than the extra
     * acceptances on this device. Probe with a pair after a rejection. */
    bool adaptive=s->engine->mtp_margin<=0;
    if (adaptive && d && d->depth && n>d->depth) n=d->depth;
    if (n>budget) n=budget;
    if (n>capacity) n=capacity;
    if (n>s->ctx_size-pos) n=s->ctx_size-pos;
    if (n>(int)g->batch) n=g->batch;
    if (!d || n<2 || !s->checkpoint_valid || !pos || (unsigned)first>=MUSE_VOCAB ||
        first==eos || (boundary && boundary(ud,first))) goto single;
    int ids[DF_MAX]={first},top[2*DF_MAX];
    float margins[DF_MAX]={0};
    if (!muse_gpu_reserve(s,pos+n,pos)) goto fail;
    uint32_t previous=q36_gpu_submit_limit(128);
    q36_gpu_set_micro_batch(true);
    muse_protect_prompt(g,pos,n);
    bool ok=df_propose(s,ids,n,excluded,margins);
    /* Once whole blocks regularly match, a narrow score gap is a poor
     * reason to discard the last row. Otherwise always try the first
     * proposal, then trim rows that depend on uncertain predictions. */
    bool steady=d->full_blocks>=2;
    if (ok && adaptive && d->depth && !steady && n>2) {
        if (margins[1]<1.5f) n=2;
        else if (n>3 && (margins[2]<1.5f || margins[3]<2.f)) n=3;
    }
    for (int i=1;ok && i<n;i++) {
        if (ids[i]==excluded || (boundary && boundary(ud,ids[i])) ||
            margins[i]<s->engine->mtp_margin) n=i;
        else if (ids[i]==eos) n=i+1;
    }
    int keep=0;
    if (ok && n>1) {
        d->verify=true;
        ok=muse_gpu_forward(s,ids,n,pos,true);
        d->verify=false;
        if (ok && q36_gpu_top2_rows_tensor(g->tmp,g->logits,MUSE_VOCAB,n,-1)) {
            ok=q36_gpu_tensor_read(g->tmp,0,top,n*2*sizeof(int));
        } else if (ok) {
            const float *rows=q36_gpu_tensor_contents(g->logits);
            ok=rows!=NULL;
            for (int i=0;ok && i<n;i++)
                top[2*i]=top[2*i+1]=sample_argmax_margin(rows+i*MUSE_VOCAB,MUSE_VOCAB,excluded,NULL);
        }
        if (ok) {
            keep=session_verify_prefix(s,ids,top,n,eos,excluded,g->logits,MUSE_VOCAB);
            /* The target ring reserves an entire batch beyond the window.
             * Rejected rows are unreachable and overwritten on the next step. */
            ok=df_inject(s,pos,keep) && q36_gpu_tensor_read(g->logits,
                    (uint64_t)(keep-1)*MUSE_VOCAB*4,s->logits,MUSE_VOCAB*4);
        }
    }
    q36_gpu_set_micro_batch(false);
    q36_gpu_submit_limit(previous);
    if (!ok) goto fail;
    if (!keep) goto single;
    if (adaptive) {
        if (keep==1) d->depth=2;
        else if (steady) d->depth=keep==2 && n>2 ? 3 : 4;
        else d->depth=n==2 ? 3 : 4;
        if (keep==4) {
            if (d->full_blocks<4) d->full_blocks++;
        } else if (d->full_blocks) d->full_blocks--;
    }
    s->logits_host_valid=true;
    q36_mtp_commit_tokens(s,ids,keep,accepted);
    q36_mtp_stats_add(n-1,keep-1,n==keep,n,0);
    return keep;
single:
    if (q36_session_eval_internal(s,first,err,errlen)) return -1;
    accepted[0]=first;
    return 1;
fail:
    q36_session_invalidate(s);
    if (err && errlen) snprintf(err,errlen,"Muse DFlash2 evaluation failed at %d",pos);
    return -1;
}

static void ink_dspark_miss(ink_dspark *d) {
    if (d->retry) d->pause=d->pause_tokens;
    d->retry=!d->retry;
}

static int ink_dspark_step(q36_session *s,int first,int budget,int eos,int excluded,int *accepted,
                           int capacity,q36_token_boundary_fn boundary,void *ud,char *err,size_t errlen) {
    ink_vk *g=s->runtime;
    ink_dspark *d=g->draft;
    int pos=s->checkpoint.len, count=s->engine->mtp_draft_tokens;
    if (count>8) count=8;
    if (count>budget) count=budget;
    if (count>capacity) count=capacity;
    if (count>s->ctx_size-pos) count=s->ctx_size-pos;
    if (count>(int)g->batch) count=g->batch;
    int lookup[8];
    int copied=count<2 || !pos || s->engine->mtp_margin>0 || getenv("Q36_MTP_LOOKUP_OFF") ? 0 :
        q36_dspark_lookup(s->checkpoint.v,pos,first,lookup,count,&d->lookup_skip);
    if (d->pause && copied<3) {
        if (count>1 && first!=eos) d->paused_tokens++;
        d->pause--;
        count=1;
    }
    if (count<2 || !pos || first==eos || (boundary && boundary(ud,first))) {
        if (q36_session_eval_internal(s,first,err,errlen)) return -1;
        accepted[0]=first;
        return 1;
    }
    if ((unsigned)first>=INK_VOCAB || !ink_vk_reserve(s,pos+count)) {
        if (err && errlen) snprintf(err,errlen,"invalid Inkling token or insufficient KV memory");
        return -1;
    }
    int ids[8]={first};
    float margins[8]={0};
    float threshold=s->engine->mtp_margin;
    /* A miss or a shortened block calls for a cheap probe. Full-width
     * successes keep the stricter filter on predictable continuations. */
    bool probe=!d->pause_tokens && threshold<=0 &&
               (d->retry || (d->depth && d->depth<=3));
    if (threshold<=0) threshold=probe ? Q36_MTP_PROBE_MARGIN : 2.0f;
    if (!d->depth) d->depth=4;
    if (copied<3 && (unsigned)count>d->depth) count=d->depth;
    uint32_t previous=q36_gpu_submit_limit(128);
    q36_gpu_set_micro_batch(true);
    /* An unambiguous continuation can save a draft head pass.
     * The same target verifier checks it; the trained head handles fresh text. */
    bool ok=ink_dspark_flush(d,true);
    if (copied>=3) {
        memcpy(ids,lookup,copied*sizeof(int));
        count=copied;
    } else if (ok) ok=ink_dspark_propose(s,ids,&count,excluded,threshold,probe,margins);
    bool low_confidence=copied<3 && count==1;
    for (int i=1;ok && i<count;i++) {
        if (ids[i]==excluded || (boundary && boundary(ud,ids[i])) ||
            (copied<=2 && i>=2 && margins[i]<threshold)) count=i;
        else if (ids[i]==eos) count=i+1;
    }

    int keep=0;
    q36_gpu_tensor *history=g->history;
    uint64_t bytes=q36_gpu_tensor_bytes(history);
    if (ok && count>=2) {
        g->verify=true;
        g->history=d->buf[DS_HISTORY];
        ok=ink_vk_forward(s,ids,NULL,count,pos,true);
        g->history=history;
        g->verify=false;
        if (ok) {
            keep=session_verify_prefix(s,ids,&d->top[0][0],count,eos,excluded,
                                       d->buf[DS_VOCAB],INK_PADDED);
            unsigned channels=bytes/(3*sizeof(float));
            ok=q36_gpu_dspark_op(DS_RESTORE_HISTORY,history,d->buf[DS_HISTORY],NULL,NULL,channels,0,keep,0,0,1,
                                 (channels+63)/64,1,1);
            ok=ok && ink_dspark_inject(d,pos,keep) &&
                q36_gpu_tensor_copy(g->buf[IV_LOGITS],0,d->buf[DS_VOCAB],4ull*(keep-1)*INK_PADDED,4ull*INK_VOCAB);
            if (ok) q36_tokens_push(&d->flushes,pos+keep-1);
        }
    }
    q36_gpu_set_micro_batch(false);
    q36_gpu_submit_limit(previous);
    if (!ok) {
        q36_session_invalidate(s);
        if (err && errlen) snprintf(err,errlen,"Inkling DSpark evaluation failed at position %d",pos);
        return -1;
    }
    if (!keep) {
        if (low_confidence) {
            d->low_confidence_tokens++;
            ink_dspark_miss(d);
        }
        if (q36_session_eval_internal(s,first,err,errlen)) return -1;
        accepted[0]=first;
        return 1;
    }
    memcpy(s->gpu_top2,d->top[keep-1],sizeof(s->gpu_top2));
    s->gpu_top2_valid=true;
    s->logits_host_valid=false;
    q36_mtp_commit_tokens(s,ids,keep,accepted);
    /* Match the next mask block to the continuation the head can predict. */
    if (copied<3) {
        if (probe && keep==1) d->depth=2;
        else if (keep==count && d->depth<8 && (keep>=3 || (probe && keep==2 && d->depth==2)))
            d->depth=d->depth>6 ? 8 : d->depth+2;
        else if (keep<count) d->depth=keep<3 ? 3 : keep+1;
        /* A matching pair can widen the next draft, but it takes a longer
         * accepted prefix to leave the probe's confidence rule. */
        if (keep==1) ink_dspark_miss(d);
        else d->retry=probe && keep==2;
    } else if (keep==1) {
        /* Require stronger evidence after boilerplate diverges. */
        d->lookup_skip=4;
    }
    q36_mtp_stats_add(count-1,keep-1,keep==count,count,copied>=3 ? 1 : 0);
    return keep;
}
#endif

static int q36_session_eval_speculative_body(q36_session *s, int first_token,
                                        int max_tokens, int eos_token, int excluded_id,
                                        int *accepted, int accepted_cap,
                                        q36_token_boundary_fn boundary, void *ud,
                                        char *err, size_t errlen) {
    q36_engine *e;
    if (!s || !accepted || accepted_cap <= 0 || max_tokens <= 0) return 0;
    e = s->engine;
#if !defined(Q36_NO_GPU) && !defined(Q36_METAL)
    /* Reserve before taking any draft pointers or starting verification.
     * Growth can permanently switch the whole engine to ordinary decode. */
    if (e && e->autotomy && e->mtp_ready) {
        int count=e->mtp_draft_tokens;
        if (count>max_tokens) count=max_tokens;
        if (count>accepted_cap) count=accepted_cap;
        if (count>s->ctx_size-s->checkpoint.len) count=s->ctx_size-s->checkpoint.len;
        if (count>1 && !q36_session_reserve_kv(s,s->checkpoint.len+count,s->checkpoint.len)) {
            accepted[0]=first_token;
            return q36_session_eval_internal(s,first_token,err,errlen) ? -1 : 1;
        }
    }
    if (e && e->nc && e->mtp_ready) {
        nc_gpu *g=s->runtime;
        accepted[0]=first_token;
        int cap=e->mtp_draft_tokens;
        if (cap>accepted_cap) cap=accepted_cap;
        if (cap>max_tokens) cap=max_tokens;
        if (cap>s->ctx_size-s->checkpoint.len) cap=s->ctx_size-s->checkpoint.len;
        if (cap<2 || !s->checkpoint_valid || !s->checkpoint.len || g->frontier!=(unsigned)s->checkpoint.len ||
            first_token==eos_token || (!s->dist && (g->cap<2 || (boundary && boundary(ud,first_token)))))
            return q36_session_eval_internal(s,first_token,err,errlen) ? -1 : 1;
        unsigned before=g->proposed;
        bool carry=max_tokens>cap && s->ctx_size-s->checkpoint.len>cap;
        int keep=s->dist ? nc_verify_dual(s,accepted,cap,eos_token,excluded_id,carry,boundary,ud,err,errlen)
                         : nc_verify_ssd(s,accepted,excluded_id);
        if (!keep) return q36_session_eval_internal(s,first_token,err,errlen) ? -1 : 1;
        if (keep<1) {
            if (err && errlen) snprintf(err,errlen,"NemoChonk MTP verification failed at %d",s->checkpoint.len);
            s->checkpoint_valid=false;
            return -1;
        }
        int tried=g->proposed-before;
        if (tried) q36_mtp_stats_add(tried,keep-1,keep==tried+1,tried+1,0);
        for (int i=0;i<keep;i++) q36_tokens_push(&s->checkpoint,accepted[i]);
        s->checkpoint_valid=true;
        return keep;
    }
    if (e && (e->q4_mtp || e->distributed.mtp_worker) && !s->vision_state) {
        uint32_t previous=q36_gpu_submit_limit(128);
        int n=q36_q4_mtp_step(s,first_token,max_tokens,eos_token,excluded_id,
                             accepted,accepted_cap,boundary,ud,err,errlen);
        q36_gpu_submit_limit(previous);
        return n;
    }
    if (e && e->dflash)
        return muse_dflash_step(s,first_token,max_tokens,eos_token,excluded_id,accepted,accepted_cap,boundary,ud,err,errlen);
    if (e && e->dspark && !s->vision_state)
        return ink_dspark_step(s,first_token,max_tokens,eos_token,excluded_id,accepted,accepted_cap,boundary,ud,err,errlen);
#endif
    if (!e || !q36_engine_has_mtp(e) || e->mtp_draft_tokens <= 1 ||
        !q36_engine_uses_vulkan_runtime(e) || s->vision_state) {
        if (q36_session_eval_internal(s, first_token, err, errlen) != 0) return -1;
        accepted[0] = first_token;
        return 1;
    }
#ifndef Q36_NO_GPU
    {
        q36_vulkan_runtime *rt = (q36_vulkan_runtime *)s->runtime;
        int verify[Q36_MTP_MAX_DRAFT];
        int lookup[Q36_MTP_MAX_DRAFT];
        int row_tops[2 * Q36_MTP_MAX_DRAFT];
        int draft_cap;
        int mtp_cap;
        int verify_n;
        int commit_n;
        uint32_t start_pos;
        int prev_token;
        bool target_saved = false;
        if (!rt || !rt->last_h || !rt->logits) return 0;

        if (s->checkpoint.len >= s->ctx_size) {
            if (err && errlen) snprintf(err, errlen, "context exhausted");
            return -1;
        }
        draft_cap = e->mtp_draft_tokens;
        if (draft_cap > Q36_MTP_VERIFY_MAX) draft_cap = Q36_MTP_VERIFY_MAX;
        if (draft_cap > accepted_cap) draft_cap = accepted_cap;
        if (draft_cap > max_tokens) draft_cap = max_tokens;
        if (draft_cap > s->ctx_size - s->checkpoint.len) draft_cap = s->ctx_size - s->checkpoint.len;
        if (draft_cap > (int)rt->prefill_cap) draft_cap = (int)rt->prefill_cap;
        if (draft_cap <= 1 || (s->dist && !s->checkpoint.len) || first_token == eos_token ||
            (boundary && boundary(ud, first_token))) {
            if (q36_session_eval_internal(s, first_token, err, errlen)) return -1;
            accepted[0] = first_token;
            return 1;
        }
        /* Long copied tails amortize verification; recursive drafting stops
         * before low-acceptance rows widen the target work. */
        mtp_cap = e->backend == Q36_BACKEND_VULKAN && draft_cap > 4 ? 4 : draft_cap;
        const char *depth_env = getenv("Q36_MTP_DEPTH");
        if (e->backend == Q36_BACKEND_VULKAN && depth_env) {
            int depth = atoi(depth_env);
            if (depth >= 2 && depth < mtp_cap) mtp_cap = depth;
        }
        /* Follow this prefix's MTP confidence; timing estimates can go stale
         * when the continuation changes. */
        bool confident = !depth_env &&
            e->backend == Q36_BACKEND_VULKAN && !e->ssd_streaming &&
            e->mtp_margin <= 0.0f && mtp_cap > 2 &&
            (!Q36_MODEL_DENSE ||
             q36_gpu_gdn_front_supported(Q36_N_EMBD, Q36_N_SSM_GROUP, Q36_N_SSM_DT_RANK));
        /* After an unlikely sampled seed, probe before paying for deep
         * recursion. Sampling already made these target logits available. */
        if (confident && s->gpu_top2_valid && s->logits_host_valid &&
            (uint32_t)first_token < Q36_N_VOCAB) {
            int top = s->gpu_top2[0];
            if (top == excluded_id) top = s->gpu_top2[1];
            if (s->logits[top] - s->logits[first_token] > 1.0f) mtp_cap = 2;
        }
        start_pos = (uint32_t)s->checkpoint.len;
        if (!q36_session_reserve_kv(s, start_pos + (uint32_t)draft_cap, start_pos)) {
            if (err && errlen) snprintf(err, errlen, "failed to grow MTP KV cache");
            return -1;
        }
        verify[0] = first_token;
        verify_n = 1;
        prev_token = first_token;
        int lookup_n = draft_cap <= 2 || e->mtp_margin > 0.0f || getenv("Q36_MTP_LOOKUP_OFF") ? 0 :
            q36_mtp_lookup(s->checkpoint.v, s->checkpoint.len, first_token, lookup, draft_cap);
        bool used_lookup = false;
        while (verify_n < mtp_cap && prev_token != eos_token) {
            float margin = 0.0f;
            const q36_gpu_tensor *h = verify_n == 1 ? rt->last_h : rt->mtp_cur;
            if (!q36_mtp_eval_vulkan(s, prev_token, start_pos + (uint32_t)verify_n - 1u, h)) {
                if (err && errlen) snprintf(err, errlen, "MTP draft failed at pos %u", start_pos);
                q36_session_invalidate(s);
                return -1;
            }
            int token;
            if (!q36_mtp_pick(s, excluded_id, &token,
                                confident || e->mtp_margin > 0.0f ? &margin : NULL)) {
                if (err && errlen) snprintf(err, errlen, "MTP sampling failed at pos %u", start_pos);
                q36_session_invalidate(s);
                return -1;
            }
            if (token < 0 || (e->mtp_margin > 0.0f && margin < e->mtp_margin)) break;
            if (boundary && boundary(ud, token)) break;
            /* Keep one proposal as a cheap probe of an uncertain prefix. */
            if (confident && margin < Q36_MTP_PROBE_MARGIN) {
                if (verify_n > 1) break;
                mtp_cap = 2;
            }
            verify[verify_n++] = token;
            prev_token = token;
            /* Let MTP confirm the first continuation before reusing its tail. */
            if (verify_n == 2 && lookup_n > 2 && token == lookup[1] && token != eos_token) {
                for (int i = 2; i < lookup_n; i++) {
                    if (lookup[i] == excluded_id ||
                        (boundary && boundary(ud, lookup[i]))) break;
                    verify[verify_n++] = lookup[i];
                    if (lookup[i] == eos_token) break;
                }
                used_lookup = verify_n > 2;
                if (used_lookup) break;
            }
        }

        if (s->dist) {
            if (verify_n == 1) {
                if (q36_session_eval_internal(s, first_token, err, errlen)) return -1;
                accepted[0] = first_token;
                return 1;
            }
            commit_n = q36_session_verify_pipeline(s, verify, (uint32_t)verify_n,
                eos_token, excluded_id, err, errlen);
            if (commit_n < 1) return -1;
            for (int i = 0; i < commit_n; i++) accepted[i] = verify[i];
            q36_mtp_stats_add(verify_n - 1, commit_n - 1, commit_n == verify_n, mtp_cap, 0);
            return commit_n;
        }

        if (!q36_vulkan_spec_frontier_snapshot(rt)) {
            if (err && errlen) snprintf(err, errlen, "MTP state snapshot failed");
            return -1;
        }
        if (!q36_vulkan_verify_suffix_tops(s, verify, (uint32_t)verify_n, start_pos, row_tops, &target_saved)) {
            if (!q36_vulkan_spec_frontier_restore(rt)) q36_session_invalidate(s);
            s->logits_host_valid = false;
            s->gpu_top2_valid = false;
            if (err && errlen) snprintf(err, errlen, "MTP target verifier failed at pos %u", start_pos);
            return -1;
        }

        commit_n = session_verify_prefix(s, verify, row_tops, verify_n, eos_token,
                                         excluded_id, rt->spec_logits, Q36_N_VOCAB);

        if (commit_n < verify_n && !q36_vulkan_replay_recurrent(s, (uint32_t)commit_n)) {
            if (err && errlen) snprintf(err, errlen, "MTP recurrent rollback failed at pos %u", start_pos);
            q36_session_invalidate(s);
            return -1;
        }
        /* The seed's draft KV already used the true preceding target hidden. */
        bool seed_only = commit_n == 1 && !target_saved;
        uint64_t logits_bytes = (uint64_t)Q36_N_VOCAB * sizeof(float);
        if (!q36_gpu_tensor_copy(rt->logits, 0, rt->spec_logits,
                                  (uint64_t)(commit_n - 1) * logits_bytes, logits_bytes) ||
            !(seed_only ? q36_vulkan_update_last_h(rt, 0) :
                q36_mtp_catchup(s, verify, (uint32_t)commit_n, start_pos, target_saved))) {
            if (err && errlen) snprintf(err, errlen, "MTP frontier adopt failed at pos %u", start_pos);
            q36_session_invalidate(s);
            return -1;
        }
        s->gpu_top2[0] = row_tops[2 * (commit_n - 1)];
        s->gpu_top2[1] = row_tops[2 * (commit_n - 1) + 1];
        s->gpu_top2_valid = s->gpu_top2[1] >= 0;
        s->logits_host_valid = false;
        if (!s->gpu_top2_valid) {
            if (!q36_gpu_tensor_read(rt->logits, 0, s->logits, logits_bytes)) return -1;
            s->logits_host_valid = true;
        }

        q36_mtp_commit_tokens(s,verify,commit_n,accepted);
        q36_mtp_stats_add(verify_n - 1, commit_n - 1, commit_n == verify_n,
                            confident ? verify_n : mtp_cap, used_lookup ? 2 : 0);
        return commit_n;
    }
#else
    (void)eos_token;
    (void)excluded_id;
    (void)boundary;
    (void)ud;
    if (q36_session_eval_internal(s, first_token, err, errlen) != 0) return -1;
    accepted[0] = first_token;
    return 1;
#endif
}

/* Drafting uses the coordinator's GPU too, so serialize it with its route. */
static int q36_session_eval_speculative(q36_session *s, int first_token,
        int max_tokens, int eos_token, int excluded_id, int *accepted, int accepted_cap,
        q36_token_boundary_fn boundary, void *ud, char *err, size_t errlen) {
    if (s && s->dist) q36_dist_session_lock(s->dist);
    int n = q36_session_eval_speculative_body(s, first_token, max_tokens, eos_token,
        excluded_id, accepted, accepted_cap, boundary, ud, err, errlen);
    if (s && s->dist) q36_dist_session_unlock(s->dist);
    return n;
}

int q36_session_eval_speculative_argmax(q36_session *s, int first_token,
                                        int max_tokens, int eos_token,
                                        int *accepted, int accepted_cap,
                                        char *err, size_t errlen) {
    return q36_session_eval_speculative(s, first_token, max_tokens, eos_token, -1,
                                        accepted, accepted_cap, NULL, NULL, err, errlen);
}

int q36_session_eval_speculative_argmax_with_boundary(q36_session *s, int first_token,
                                        int max_tokens, int eos_token,
                                        int *accepted, int accepted_cap,
                                        q36_token_boundary_fn boundary, void *ud,
                                        char *err, size_t errlen) {
    return q36_session_eval_speculative(s, first_token, max_tokens, eos_token, -1,
                                        accepted, accepted_cap, boundary, ud, err, errlen);
}

int q36_session_eval_speculative_argmax_excluding(q36_session *s, int first_token,
                                        int max_tokens, int excluded_id,
                                        int *accepted, int accepted_cap,
                                        char *err, size_t errlen) {
    return q36_session_eval_speculative(s, first_token, max_tokens, -1, excluded_id,
                                        accepted, accepted_cap, NULL, NULL, err, errlen);
}

const float *q36_session_logits(q36_session *s, int *n_vocab) {
    if (n_vocab) *n_vocab = Q36_N_VOCAB;
    return q36_session_ensure_logits_host(s) ? s->logits : NULL;
}

static void q36_session_reset_runtime(q36_session *s) {
    if (!s) return;
    q36_ssd_prefetch_submit(s->engine->route_reader,NULL,0);
    s->route_pending = false;
    s->slice_pos = 0;
    s->slice_spec_active = false;
    s->slice_spec_n = 0;
    s->logits_host_valid = false;
    s->gpu_top2_valid = false;
    if (s->engine->nc) {
#if !defined(Q36_NO_GPU) && !defined(Q36_METAL)
        if (s->engine->backend==Q36_BACKEND_VULKAN) {
            nc_gpu *g=s->runtime;
            g->reset=true;
            g->frontier=g->trial=g->pending=g->undo=0;
        }
        else
#endif
        nc_reset(s->runtime);
        return;
    }
    if (s->engine->variant==Q36_VARIANT_MUSE) {
#if !defined(Q36_NO_GPU) && !defined(Q36_METAL)
        if (s->engine->backend==Q36_BACKEND_VULKAN) {
            muse_gpu *g=s->runtime;
            muse_forget_prompt(g);
        }
#endif
        return;
    }
    if (s->engine->ink) {
        s->ink_batches.len=0;
#if !defined(Q36_NO_GPU) && !defined(Q36_METAL)
        if (s->engine->backend==Q36_BACKEND_VULKAN) ink_forget_prompt(s->runtime);
        if (s->engine->dspark) {
            ink_dspark *d=((ink_vk *)s->runtime)->draft;
            d->pending=d->pause=d->depth=d->lookup_skip=0;
            d->retry=false;
            d->flushes.len=0;
        }
#endif
        if (s->engine->backend==Q36_BACKEND_CPU) ink_reset(s->runtime);
        return;
    }
    if (q36_variant_is_qwen4(s->engine->variant)) {
        q36_q4_state *rt = s->runtime;
#if !defined(Q36_NO_GPU) && !defined(Q36_METAL)
        const char *reuse=getenv("Q36_VK_FLASH_RESET_REUSE");
        if (s->engine->backend==Q36_BACKEND_VULKAN && (!reuse || strcmp(reuse,"0"))) {
            if (!q36_q4_gpu_reset(rt)) q36_die("cannot reset qwen4exp Vulkan state");
            return;
        }
#endif
        uint32_t cap = rt->cap;
        q36_q4_state_free(rt);
        q36_q4_state_init(rt,cap,s->engine);
#if !defined(Q36_NO_GPU) && !defined(Q36_METAL)
        if (s->engine->backend == Q36_BACKEND_VULKAN && !q36_q4_gpu_init(rt,s->engine))
            q36_die("cannot reset qwen4exp Vulkan state");
#endif
    } else if (q36_engine_uses_vulkan_runtime(s->engine)) {
#ifndef Q36_NO_GPU
        (void)q36_vulkan_runtime_reset((q36_vulkan_runtime *)s->runtime);
#endif
    } else {
        q36_cpu_runtime_reset((q36_cpu_runtime *)s->runtime);
    }
}

void q36_session_invalidate(q36_session *s) {
    if (!s) return;
    q36_session_reset_runtime(s);


    s->checkpoint_valid = false;
    s->checkpoint.len = 0;
    s->vision_state = false;
    q36_dist_session_clear_vision(s->dist);
    free(s->vision_spans);
    s->vision_spans = NULL;
    s->vision_count = 0;
    s->rope_delta = 0;
}

static int ink_restore_batches(q36_session *s,const int *encoded,unsigned n,char *err,size_t errlen);

enum { INK_TOKEN_BITS=18, INK_TOKEN_MASK=(1<<INK_TOKEN_BITS)-1, INK_FEATURE_END=1<<27 };

static int ink_encoded_policy(const int *ids, unsigned n) {
    return n ? ((ids[0]<0 ? ~ids[0] : ids[0]) & ~INK_FEATURE_END)>>INK_TOKEN_BITS : 0;
}

static bool ink_decode_prefix(const int *ids, unsigned n, q36_tokens *prompt) {
    int policy=ink_encoded_policy(ids,n);
    if ((n && ids[n-1]<0) || (policy&15)>8 || ((policy>>4)&15)>INK_DSPARK_MAX_PAUSE || (policy>>10)>4) return false;
    for (unsigned i=0;i<n;i++) {
        int id=(ids[i]<0 ? ~ids[i] : ids[i]) & ~INK_FEATURE_END;
        if (!i) id&=INK_TOKEN_MASK;
        if ((unsigned)id>=INK_VOCAB) return false;
        q36_tokens_push(prompt,id);
    }
    return true;
}

#if !defined(Q36_NO_GPU) && !defined(Q36_METAL)
static void ink_restore_draft_policy(ink_dspark *d, int policy) {
    d->depth=policy&15;
    d->pause=(policy>>4)&15;
    if (d->pause>d->pause_tokens) d->pause=d->pause_tokens;
    d->retry=(policy>>8)&1;
    d->lookup_skip=policy>>10;
}
#endif

static void ink_encode_prefix(const q36_session *s,int *ids,int n) {
    if (n) memcpy(ids,s->checkpoint.v,(size_t)n*sizeof(*ids));
    for (int i=0;i<s->ink_batches.len;i+=2) {
        int start=s->ink_batches.v[i], end=start+s->ink_batches.v[i+1];
        if (start>=n) break;
        if (end>n) end=n;
        for (int j=start;j<end-1;j++) ids[j]=~ids[j];
    }
#if !defined(Q36_NO_GPU) && !defined(Q36_METAL)
    /* Reproduce the feature projection batches as well as the target prefill.
     * Their reduction order can change the next sampled block boundary. */
    if (n && s->engine->dspark) {
        const ink_dspark *d=((ink_vk *)s->runtime)->draft;
        for (int j=0;j<d->flushes.len && d->flushes.v[j]<n;j++) {
            int i=d->flushes.v[j];
            ids[i]=ids[i]<0 ? ~(~ids[i]|INK_FEATURE_END) : ids[i]|INK_FEATURE_END;
        }
        if (n==s->checkpoint.len) {
            int state=(d->depth|(d->pause<<4)|(d->retry<<8)|(d->lookup_skip<<10))<<INK_TOKEN_BITS;
            ids[0]=ids[0]<0 ? ~(~ids[0]|state) : ids[0]|state;
        }
    }
#endif
}

void q36_session_rewind(q36_session *s, int pos) {
    q36_tokens prefix = {0};
    if (!s) return;
#if !defined(Q36_NO_GPU) && !defined(Q36_METAL)
    if (pos>0 && nc_can_rewind(s,pos) && nc_rewind_one(s,pos)) return;
#endif
    if (s->vision_state) {
        q36_session_invalidate(s);
        return;
    }
    if (pos < 0) pos = 0;
    if (pos > s->checkpoint.len) pos = s->checkpoint.len;
    if (pos == s->checkpoint.len) return;
    if (s->engine->dspark) {
        int *ids=pos ? xmalloc((size_t)pos*sizeof(*ids)) : NULL;
        ink_encode_prefix(s,ids,pos);
        if (ink_restore_batches(s,ids,pos,NULL,0)) q36_session_invalidate(s);
        free(ids);
        return;
    }
    for (int i = 0; i < pos; i++) q36_tokens_push(&prefix, s->checkpoint.v[i]);
    q36_session_reset_runtime(s);


    s->checkpoint.len = 0;
    s->checkpoint_valid = false;
    if (pos > 0) {
        if (q36_session_sync(s, &prefix, NULL, 0) != 0) {
            q36_session_invalidate(s);
        }
    }
    q36_tokens_free(&prefix);
}

int q36_session_pos(q36_session *s) {
    return s ? s->checkpoint.len : 0;
}

uint64_t q36_session_vision_kv_bytes(const q36_session *s) {
#if !defined(Q36_NO_GPU) && !defined(Q36_METAL)
    if (s && s->checkpoint_valid && s->engine->nc && s->engine->backend==Q36_BACKEND_VULKAN) {
        uint64_t tokens=0;
        unsigned layers=0;
        for (size_t i=0;i<s->vision_count;i++) tokens+=s->vision_spans[i].embedding.token_count;
        for (unsigned i=s->engine->layer_start;i<=s->engine->layer_end;i++)
            if (s->engine->weights.layer[i].kind!=Q36_LAYER_RECURRENT) layers++;
        return tokens*layers*NC_FP8_ROW;
    }
    if (s && s->checkpoint_valid && s->engine->variant == Q36_VARIANT_MUSE &&
        s->engine->backend == Q36_BACKEND_VULKAN && !s->dist) {
        const muse_gpu *g = s->runtime;
        unsigned oldest = g->written > g->ring ? g->written - g->ring : 0;
        unsigned all = 0, sliding = 0;
        for (size_t i = 0; i < s->vision_count; i++) {
            const q36_vision_span *span = s->vision_spans+i;
            unsigned start = span->token_start, end = start + span->embedding.token_count;
            all += end - start;
            if (end > oldest) sliding += end - (start > oldest ? start : oldest);
        }
        uint64_t row = g->kb + g->vb;
        uint64_t global = g->hybrid ? 2*q36_muse_global_bytes(all) : all*row;
        return (MUSE_LAYERS/4) * (global + 3*sliding*row);
    }
#else
    (void)s;
#endif
    return 0;
}

uint64_t q36_session_kv_bytes(const q36_session *s) {
    if (!s || !s->runtime) return 0;
    if (s->engine->nc) {
#if !defined(Q36_NO_GPU) && !defined(Q36_METAL)
        if (s->engine->backend==Q36_BACKEND_VULKAN) return ((nc_gpu *)s->runtime)->bytes;
#endif
        const nc_state *st=s->runtime;
        return sizeof(st->rec)+(uint64_t)st->cap*NC_SPARSE*NC_ROW*sizeof(uint16_t);
    }
    uint64_t bytes = 0;
    if (s->engine->variant==Q36_VARIANT_MUSE) {
#if !defined(Q36_NO_GPU) && !defined(Q36_METAL)
        if (s->engine->backend==Q36_BACKEND_VULKAN) {
            const muse_gpu *g=s->runtime;
            for (int i=0;i<MUSE_LAYERS;i++)
                bytes+=q36_gpu_tensor_bytes(g->k[i])+q36_gpu_tensor_bytes(g->v[i]);
            if (g->draft) for (int i=0;i<DF_L;i++)
                bytes+=q36_gpu_tensor_bytes(g->draft->kv[i]);
            bytes+=g->saved_bytes;
            return bytes;
        }
#endif
        const muse_state *st=s->runtime;
        for (int i=0;i<MUSE_LAYERS;i++) {
            const q36_full_attn_cache *c=&st->kv[i];
            bytes+=(uint64_t)c->cap*(c->k_row_bytes+c->v_row_bytes);
        }
        return bytes;
    }
    if (s->engine->ink) {
#if !defined(Q36_NO_GPU) && !defined(Q36_METAL)
        if (s->engine->backend==Q36_BACKEND_VULKAN) {
            const ink_vk *g = s->runtime;
            if (s->prompt_logits) bytes += Q36_N_VOCAB*sizeof(float);
            bytes += g->saved.bytes;
            for (int i=0;i<INK_SLOTS;i++) bytes += q36_gpu_tensor_bytes(g->kv[i]);
            if (g->draft) for (int i=0;i<3;i++) bytes+=q36_gpu_tensor_bytes(g->draft->kv[i]);
            return bytes;
        }
#endif
        const ink_state *st = s->runtime;
        uint32_t sliding = st->cap < INK_WINDOW ? st->cap : INK_WINDOW;
        return (8ull*st->cap + 40ull*sliding) *
               ink_kv_row_bytes(s->engine->cache_type_k,s->engine->cache_type_v);
    }
    if (q36_variant_is_qwen4(s->engine->variant)) {
        const q36_q4_state *st = s->runtime;
#if !defined(Q36_NO_GPU) && !defined(Q36_METAL)
        if (st->gpu) {
            const q36_q4_gpu *g = st->gpu;
            if (s->prompt_logits) bytes += Q36_N_VOCAB*sizeof(float);
            bytes += q36_gpu_tensor_bytes(g->prompt_draft) +
                     q36_gpu_tensor_bytes(g->prompt.ple_hist) + q36_gpu_tensor_bytes(g->prompt.index);
            for (uint32_t i=g->first;i<=g->last;i++)
                bytes += q36_gpu_tensor_bytes(g->prompt.state[i]) + q36_gpu_tensor_bytes(g->prompt.hist[i]);
            for (uint32_t il=3;il<Q36_N_LAYER;il+=4)
                bytes += q36_gpu_tensor_bytes(g->k[il]) + q36_gpu_tensor_bytes(g->value[il]);
            if (g->mtp)
                bytes += q36_gpu_tensor_bytes(g->k[Q36_N_LAYER]) + q36_gpu_tensor_bytes(g->value[Q36_N_LAYER]);
            return bytes;
        }
#endif
        return (uint64_t)(Q36_N_LAYER/4)*st->cap*(2 * Q36_N_HEAD_KV * Q36_N_HEAD_DIM * sizeof(uint16_t));
    }
#ifndef Q36_NO_GPU
    if (q36_engine_uses_vulkan_runtime(s->engine)) {
        const q36_vulkan_runtime *rt = s->runtime;
        for (uint32_t il=0;il<Q36_N_LAYER;il++)
            bytes += q36_gpu_tensor_bytes(rt->full[il].k) + q36_gpu_tensor_bytes(rt->full[il].v);
        return bytes + q36_gpu_tensor_bytes(rt->mtp_full.k) + q36_gpu_tensor_bytes(rt->mtp_full.v);
    }
#endif
    const q36_cpu_runtime *rt = s->runtime;
    for (uint32_t il=0;il<Q36_N_LAYER;il++) {
        const q36_full_attn_cache *c = &rt->full[il];
        bytes += (uint64_t)c->cap*(c->k_row_bytes+c->v_row_bytes);
    }
    return bytes;
}

int q36_session_ctx(q36_session *s) {
    return s ? s->ctx_size : 0;
}

int q36_engine_routed_quant_bits(q36_engine *e) {
    return e ? e->routed_quant_bits : 0;
}

bool q36_engine_has_mtp(q36_engine *e) {
    return e && q36_backend_uses_graph(e->backend) && e->mtp_ready;
}

int q36_engine_mtp_draft_tokens(q36_engine *e) {
    return q36_engine_has_mtp(e) ? e->mtp_draft_tokens : 1;
}

const q36_tokens *q36_session_tokens(q36_session *s) {
    return s ? &s->checkpoint : NULL;
}

static void q36_payload_set_err(char *err, size_t errlen, const char *msg) {
    if (err && errlen) snprintf(err, errlen, "%s", msg ? msg : "session payload error");
}

static int q36_payload_copy_file_bytes(FILE *src, FILE *dst, uint64_t bytes,
                                       char *err, size_t errlen) {
    unsigned char buf[64 * 1024];
    while (bytes) {
        size_t n = bytes < sizeof(buf) ? (size_t)bytes : sizeof(buf);
        if (fread(buf, 1, n, src) != n) {
            q36_payload_set_err(err, errlen, "failed to read staged session payload");
            return 1;
        }
        if (fwrite(buf, 1, n, dst) != n) {
            q36_payload_set_err(err, errlen, "failed to write staged session payload");
            return 1;
        }
        bytes -= n;
    }
    return 0;
}

static uint64_t q36_full_k_bytes(uint32_t rows, q36_kv_cache_type type) {
    return (uint64_t)rows * q36_kv_cache_row_bytes(type, Q36_N_HEAD_KV * Q36_N_HEAD_DIM);
}

static uint64_t q36_full_v_bytes(uint32_t rows, q36_kv_cache_type type) {
    return (uint64_t)rows * q36_kv_cache_row_bytes(type, Q36_N_HEAD_KV * Q36_N_VALUE_DIM);
}

static uint64_t q36_recurrent_conv_bytes(void) {
    return (uint64_t)(Q36_N_SSM_CONV - 1u) * Q36_N_SSM_CONV_DIM * sizeof(float);
}

static uint64_t q36_recurrent_state_bytes(void) {
    return (uint64_t)Q36_N_SSM_STATE * Q36_N_SSM_STATE * Q36_N_SSM_DT_RANK * sizeof(float);
}

static int q36_payload_write_bytes(FILE *fp, const void *ptr, uint64_t bytes,
                                   char *err, size_t errlen) {
    if (bytes == 0) return 0;
    if (!ptr || fwrite(ptr, 1, (size_t)bytes, fp) != bytes) {
        q36_payload_set_err(err, errlen, "failed to write session payload");
        return 1;
    }
    return 0;
}

static int q36_payload_read_bytes(FILE *fp, void *ptr, uint64_t bytes,
                                  uint64_t *remaining, char *err, size_t errlen) {
    if (bytes == 0) return 0;
    if (!remaining || *remaining < bytes || !ptr ||
        fread(ptr, 1, (size_t)bytes, fp) != bytes)
    {
        q36_payload_set_err(err, errlen, "failed to read session payload");
        return 1;
    }
    *remaining -= bytes;
    return 0;
}

static int q36_payload_write_u32(FILE *fp, uint32_t v, char *err, size_t errlen) {
    return q36_payload_write_bytes(fp, &v, sizeof(v), err, errlen);
}

static int q36_payload_read_u32(FILE *fp, uint32_t *v, uint64_t *remaining,
                                char *err, size_t errlen) {
    return q36_payload_read_bytes(fp, v, sizeof(*v), remaining, err, errlen);
}

#ifndef Q36_NO_GPU
/* Version 4 reserves one word per 64 vocabulary rows for its old output
 * mask. Preserve the format and mark every row eligible for older readers. */
static int q36_payload_mtp_legacy_mask(FILE *fp, uint64_t *remaining, char *err, size_t errlen) {
    uint32_t mask[(Q36_N_VOCAB + 63u) / 64u];
    if (remaining) return q36_payload_read_bytes(fp, mask, sizeof(mask), remaining, err, errlen);
    memset(mask, 0xff, sizeof(mask));
    return q36_payload_write_bytes(fp, mask, sizeof(mask), err, errlen);
}

static int q36_payload_write_tensor(FILE *fp, const q36_gpu_tensor *tensor,
                                    uint64_t bytes, char *err, size_t errlen) {
    unsigned char buf[64 * 1024];
    uint64_t off = 0;
    while (off < bytes) {
        uint64_t n = bytes - off;
        if (n > sizeof(buf)) n = sizeof(buf);
        if (!q36_gpu_tensor_read(tensor, off, buf, n) ||
            fwrite(buf, 1, (size_t)n, fp) != n)
        {
            q36_payload_set_err(err, errlen, "failed to write GPU session payload");
            return 1;
        }
        off += n;
    }
    return 0;
}

static int q36_payload_read_tensor(q36_gpu_tensor *tensor, FILE *fp,
                                   uint64_t bytes, uint64_t *remaining,
                                   char *err, size_t errlen) {
    unsigned char buf[64 * 1024];
    uint64_t off = 0;
    if (!remaining || *remaining < bytes) {
        q36_payload_set_err(err, errlen, "truncated GPU session payload");
        return 1;
    }
    while (off < bytes) {
        uint64_t n = bytes - off;
        if (n > sizeof(buf)) n = sizeof(buf);
        if (fread(buf, 1, (size_t)n, fp) != n ||
            !q36_gpu_tensor_write(tensor, off, buf, n))
        {
            q36_payload_set_err(err, errlen, "failed to read GPU session payload");
            return 1;
        }
        off += n;
    }
    *remaining -= bytes;
    return 0;
}

static int q36_payload_write_recurrent_state(FILE *fp,
                                              const q36_gpu_tensor *tensor,
                                              bool f16,
                                              char *err, size_t errlen) {
    if (!f16)
        return q36_payload_write_tensor(fp, tensor,
                                        q36_recurrent_state_bytes(), err, errlen);
    uint16_t half[8192];
    float full[8192];
    uint64_t elems = q36_recurrent_state_bytes() / sizeof(float);
    for (uint64_t off = 0; off < elems; off += 8192u) {
        uint64_t n = elems - off;
        if (n > 8192u) n = 8192u;
        if (!q36_gpu_tensor_read(tensor, off * sizeof(uint16_t), half,
                                  n * sizeof(uint16_t))) {
            q36_payload_set_err(err, errlen, "failed to read FP16 recurrent state");
            return 1;
        }
        for (uint64_t i = 0; i < n; i++) full[i] = q36_f16_to_f32(half[i]);
        if (fwrite(full, sizeof(float), (size_t)n, fp) != n) {
            q36_payload_set_err(err, errlen, "failed to write recurrent state");
            return 1;
        }
    }
    return 0;
}

static int q36_payload_read_recurrent_state(q36_gpu_tensor *tensor, FILE *fp,
                                             bool f16, uint64_t *remaining,
                                             char *err, size_t errlen) {
    uint64_t bytes = q36_recurrent_state_bytes();
    if (!f16)
        return q36_payload_read_tensor(tensor, fp, bytes, remaining, err, errlen);
    if (!remaining || *remaining < bytes) {
        q36_payload_set_err(err, errlen, "truncated recurrent state");
        return 1;
    }
    uint16_t half[8192];
    float full[8192];
    uint64_t elems = bytes / sizeof(float);
    for (uint64_t off = 0; off < elems; off += 8192u) {
        uint64_t n = elems - off;
        if (n > 8192u) n = 8192u;
        if (fread(full, sizeof(float), (size_t)n, fp) != n) {
            q36_payload_set_err(err, errlen, "failed to read recurrent state");
            return 1;
        }
        for (uint64_t i = 0; i < n; i++) half[i] = q36_f32_to_f16(full[i]);
        if (!q36_gpu_tensor_write(tensor, off * sizeof(uint16_t), half,
                                   n * sizeof(uint16_t))) {
            q36_payload_set_err(err, errlen, "failed to upload FP16 recurrent state");
            return 1;
        }
    }
    *remaining -= bytes;
    return 0;
}
#endif

static int q36_payload_read_tokens(q36_session *s, FILE *fp, uint32_t count,
                                   uint64_t remaining, q36_tokens *out, char *err, size_t errlen) {
    if (count >= (uint32_t)s->ctx_size) {
        q36_payload_set_err(err, errlen, "token-only checkpoint does not fit current context");
        return 1;
    }
    if (remaining != (uint64_t)count * sizeof(int32_t)) {
        q36_payload_set_err(err, errlen, "mismatched token-only payload size");
        return 1;
    }
    out->len = 0;
    for (uint32_t i = 0; i < count; i++) {
        int32_t tok = 0;
        if (q36_payload_read_bytes(fp, &tok, sizeof(tok), &remaining, err, errlen)) return 1;
        if (tok < 0 || (uint32_t)tok >= Q36_N_VOCAB) {
            q36_payload_set_err(err, errlen, "invalid token in token-only checkpoint");
            return 1;
        }
        q36_tokens_push(out, tok);
    }
    return 0;
}

/* Native files carry a token tape before the tensors. A changed draft
 * cannot consume the old tensors, but the tape still defines the prompt. */
static int q36_payload_defer(q36_session *s, FILE *fp, unsigned rows, uint64_t remaining,
                             q36_tokens *replay, char *err, size_t errlen) {
    uint64_t bytes = (uint64_t)rows * sizeof(int32_t);
    if (!rows || remaining <= bytes || remaining - bytes > INT64_MAX ||
        q36_payload_read_tokens(s, fp, rows, bytes, replay, err, errlen) ||
        fseeko(fp, (off_t)(remaining - bytes - 1), SEEK_CUR) || fgetc(fp) == EOF) {
        q36_payload_set_err(err, errlen, "invalid checkpoint for replay");
        return 1;
    }
    return 0;
}

enum {
    INK_DISK_FMT, INK_DISK_RING, INK_DISK_LOGITS, INK_DISK_DRAFT_WINDOW,
    INK_DISK_PENDING, INK_DISK_KEY_INTERLEAVED, INK_DISK_FIELDS
};

#if !defined(Q36_NO_GPU) && !defined(Q36_METAL)
static bool ink_payload_has_logits(const q36_session *s) {
    return s->logits_host_valid || s->gpu_top2_valid;
}

static uint64_t ink_payload_kv_bytes(const ink_vk *g, unsigned slot, unsigned rows) {
    /* Keys, values and scales occupy separate planes within each 32-row page. */
    return ink_vk_bytes(g,slot,rows);
}

static uint64_t ink_payload_target_bytes(const ink_vk *g, unsigned rows, bool logits) {
    uint64_t bytes = q36_gpu_tensor_bytes(g->history);
    if (logits) bytes += INK_VOCAB * sizeof(float);
    for (unsigned i = 0; i < INK_SLOTS; i++) bytes += ink_payload_kv_bytes(g, i, rows);
    return bytes;
}

static ink_dspark *ink_payload_draft(const q36_session *s) {
    ink_vk *g = s->runtime;
    return s->engine->mtp_draft_tokens > 1 ? g->draft : NULL;
}

static uint64_t ink_payload_draft_bytes(const ink_dspark *d, unsigned rows, unsigned pending) {
    if (!d) return 0;
    unsigned injected = rows - pending;
    uint64_t words = (injected < 8 ? injected : 8) * INK_D + 4ull * pending * INK_D;
    for (unsigned i = 0; i < 3; i++) words += (uint64_t)ink_dspark_ring(d, i, injected) * INK_K;
    return words * sizeof(float);
}

static int q36_payload_tensor_io(FILE *fp, q36_gpu_tensor *t, uint64_t bytes,
                              uint64_t *remaining, char *err, size_t errlen) {
    if (!bytes) return 0;
    return remaining ? q36_payload_read_tensor(t, fp, bytes, remaining, err, errlen) :
                       q36_payload_write_tensor(fp, t, bytes, err, errlen);
}

/* Muse has full-attention layers and physical sliding rings. Keep the write
 * frontier too: a retry can leave the ring ahead of the visible transcript. */
typedef struct {
    uint64_t model, steering;
    uint32_t key_type, value_type, aligned, ring, written, logits;
} muse_disk_header;

typedef struct {
    uint64_t model;
    uint32_t depth, full_blocks;
} dflash_disk_header;

/* DFlash wraps later than the sliding target. Its taps are scratch, only
 * committed rows in the physical draft rings survive verification. */
static uint64_t dflash_disk_bytes(const muse_gpu *g, unsigned rows) {
    unsigned ring = g->ring + DF_MAX;
    return 4ull * DF_K * (rows < ring ? rows : ring);
}

static unsigned muse_disk_rows(const muse_gpu *g, unsigned layer, unsigned rows) {
    return muse_sliding(layer) && rows > g->ring ? g->ring : rows;
}

static uint64_t muse_disk_bytes(const muse_gpu *g, unsigned rows, bool logits) {
    uint64_t bytes = sizeof(muse_disk_header) + (uint64_t)rows * sizeof(int32_t);
    if (logits) bytes += MUSE_VOCAB * sizeof(float);
    if (g->draft) bytes += sizeof(dflash_disk_header) + DF_L * dflash_disk_bytes(g, rows);
    for (unsigned i = 0; i < MUSE_LAYERS; i++) {
        unsigned n = muse_disk_rows(g, i, rows);
        bytes += muse_kv_bytes(g,i,n,g->kb) + muse_kv_bytes(g,i,n,g->vb);
    }
    return bytes;
}

static int muse_disk_kv(muse_gpu *g, FILE *fp, unsigned rows, uint64_t *remaining,
                        char *err, size_t errlen) {
    for (unsigned i = 0; i < MUSE_LAYERS; i++) {
        unsigned n = muse_disk_rows(g, i, rows);
        if (q36_payload_tensor_io(fp, g->k[i], muse_kv_bytes(g,i,n,g->kb), remaining, err, errlen) ||
            q36_payload_tensor_io(fp, g->v[i], muse_kv_bytes(g,i,n,g->vb), remaining, err, errlen)) return 1;
    }
    if (g->draft) {
        for (unsigned i = 0; i < DF_L; i++)
            if (q36_payload_tensor_io(fp, g->draft->kv[i], dflash_disk_bytes(g, rows),
                                      remaining, err, errlen)) return 1;
    }
    return 0;
}

static unsigned muse_disk_layout(q36_session *s) {
    /* Old hybrid checkpoints stored a half-precision prefix and used a
     * different rotation. Never interpret those rows as packed Q4_1. */
    if (s->engine->hybrid_kv) return 6u;
    bool wht = muse_wht_width(s->engine->cache_type_k, s->engine->cache_type_v) != 0;
    return (unsigned)q36_gpu_muse_aligned() | (wht ? 2u : 0u);
}

static int muse_disk_save(q36_session *s, FILE *fp, unsigned rows, char *err, size_t errlen) {
    muse_gpu *g = s->runtime;
    muse_draft *d = g->draft;
    q36_payload_header h = {Q36_PAYLOAD_MAGIC, d ? Q36_PAYLOAD_VERSION_DFLASH : Q36_PAYLOAD_VERSION_MUSE, rows};
    dflash_disk_header draft = {s->dflash_disk_key, d ? d->depth : 0, d ? d->full_blocks : 0};
    muse_disk_header m = {s->muse_disk_key, q36_session_directional_steering_key(s),
        s->engine->cache_type_k, s->engine->cache_type_v, muse_disk_layout(s),
        g->ring, g->written, s->logits_host_valid};
    return q36_payload_write_bytes(fp, &h, sizeof(h), err, errlen) ||
           q36_payload_write_bytes(fp, &m, sizeof(m), err, errlen) ||
           q36_payload_write_bytes(fp, s->checkpoint.v, rows*sizeof(int32_t), err, errlen) ||
           (d && q36_payload_write_bytes(fp, &draft, sizeof(draft), err, errlen)) ||
           (m.logits && q36_payload_write_bytes(fp, s->logits, MUSE_VOCAB*sizeof(float), err, errlen)) ||
           muse_disk_kv(g, fp, rows, NULL, err, errlen);
}

static int muse_disk_load(q36_session *s, FILE *fp, unsigned rows, uint64_t remaining,
                          bool dflash, q36_tokens *replay, char *err, size_t errlen) {
    muse_gpu *g = s->runtime;
    muse_disk_header m;
    uint64_t bytes = remaining;
    if (q36_payload_read_bytes(fp, &m, sizeof(m), &remaining, err, errlen)) return 1;
    if (replay && s->muse_disk_key && m.model == s->muse_disk_key && dflash != !!g->draft)
        return q36_payload_defer(s, fp, rows, remaining, replay, err, errlen);
    if (!s->muse_disk_key || !rows || rows >= (unsigned)s->ctx_size ||
        m.model != s->muse_disk_key || m.steering != q36_session_directional_steering_key(s) ||
        m.key_type != s->engine->cache_type_k || m.value_type != s->engine->cache_type_v ||
        m.aligned != muse_disk_layout(s) || m.ring != g->ring || dflash != !!g->draft ||
        m.written < rows || m.written > (unsigned)s->ctx_size ||
        (m.written > g->ring && m.written - rows > g->batch) ||
        m.logits > 1 || bytes != muse_disk_bytes(g, rows, m.logits)) {
        q36_payload_set_err(err, errlen, "incompatible Muse checkpoint");
        return 1;
    }
    q36_session_invalidate(s);
    if (!q36_session_reserve_kv(s, rows, 0) || dflash != !!g->draft) {
        q36_payload_set_err(err, errlen, "failed to reserve Muse checkpoint");
        return 1;
    }
    q36_tokens *t = &s->checkpoint;
    if ((unsigned)t->cap < rows) {
        t->v = xrealloc(t->v, rows*sizeof(*t->v));
        t->cap = rows;
    }
    if (q36_payload_read_bytes(fp, t->v, rows*sizeof(int32_t), &remaining, err, errlen)) return 1;
    for (unsigned i = 0; i < rows; i++) {
        if ((unsigned)t->v[i] >= MUSE_VOCAB) {
            q36_payload_set_err(err, errlen, "invalid Muse checkpoint token");
            return 1;
        }
    }
    dflash_disk_header draft;
    if (dflash && (q36_payload_read_bytes(fp, &draft, sizeof(draft), &remaining, err, errlen) ||
                   draft.model != s->dflash_disk_key || draft.depth > DF_MAX || draft.full_blocks > 4)) {
        q36_payload_set_err(err, errlen, "incompatible DFlash checkpoint");
        return 1;
    }
    if ((m.logits && q36_payload_read_bytes(fp, s->logits, MUSE_VOCAB*sizeof(float),
                                             &remaining, err, errlen)) ||
        muse_disk_kv(g, fp, rows, &remaining, err, errlen)) return 1;
    if (dflash) {
        g->draft->depth = draft.depth;
        g->draft->full_blocks = draft.full_blocks;
    }
    g->written = m.written;
    s->logits_host_valid = m.logits;
    t->len = rows;
    s->checkpoint_valid = true;
    return 0;
}

/* Qwen4 keeps recurrent state, PLE history and QSA rows. Saving them avoids
 * replaying the whole prefix when a conversation comes back. */
typedef struct {
    uint64_t model, steering;
    uint32_t key_type, value_type, layout, logits;
    int32_t ple_prev[3];
    uint32_t draft_rows, misses, pause;
} qwen4_disk_header;

enum { QWEN4_DISK_TENSORS = 3 * Q36_MAX_LAYER + 5 };

static uint32_t qwen4_disk_layout(const q36_q4_gpu *g) {
    return (g->qwen4 ? 1u : 0u) | (g->cache.nvfp4 ? 2u : 0u) |
           (g->cache.aligned ? 4u : 0u) | (g->cache_index ? 8u : 0u) | (g->mtp ? 16u : 0u);
}

static uint64_t qwen4_disk_row_bytes(const q36_q4_gpu *g, unsigned part, unsigned rows) {
    if (part == 0) return (uint64_t)rows * q36_kv_cache_row_bytes(g->cache.k, 512);
    if (part == 1) return (uint64_t)rows * q36_kv_cache_row_bytes(g->cache.v, 512);
    return g->qwen4 && g->cache_index ? q36_q4_index_bytes(rows, g->cache.nvfp4) : (uint64_t)rows * 128 * sizeof(float);
}

/* Lists the live part of every tensor, always in the same order. */
static unsigned qwen4_disk_tensors(const q36_q4_gpu *g, unsigned rows, unsigned draft_rows, q36_gpu_tensor **t, uint64_t *bytes) {
    unsigned n = 0;
    for (uint32_t il = g->first; il <= g->last; il++) {
        if (g->state[il]) {
            t[n] = g->state[il]; bytes[n++] = q36_gpu_tensor_bytes(g->state[il]);
            t[n] = g->hist[il]; bytes[n++] = q36_gpu_tensor_bytes(g->hist[il]);
        } else if (g->k[il]) {
            t[n] = g->k[il]; bytes[n++] = qwen4_disk_row_bytes(g, 0, rows);
            t[n] = g->value[il]; bytes[n++] = qwen4_disk_row_bytes(g, 1, rows);
            t[n] = g->index[il]; bytes[n++] = qwen4_disk_row_bytes(g, 2, rows);
        }
    }
    if (g->ple_hist) { t[n] = g->ple_hist; bytes[n++] = q36_gpu_tensor_bytes(g->ple_hist); }
    /* The MTP layer trails the target by one row and starts from its last residual. */
    if (g->mtp && g->mtp->hidden) {
        t[n] = g->k[Q36_N_LAYER]; bytes[n++] = qwen4_disk_row_bytes(g, 0, draft_rows);
        t[n] = g->value[Q36_N_LAYER]; bytes[n++] = qwen4_disk_row_bytes(g, 1, draft_rows);
        t[n] = g->index[Q36_N_LAYER]; bytes[n++] = qwen4_disk_row_bytes(g, 2, draft_rows);
        t[n] = g->mtp->hidden; bytes[n++] = q36_gpu_tensor_bytes(g->mtp->hidden);
    }
    return n;
}

static uint64_t qwen4_disk_bytes(const q36_q4_gpu *g, unsigned rows, unsigned draft_rows, bool logits) {
    q36_gpu_tensor *t[QWEN4_DISK_TENSORS];
    uint64_t bytes[QWEN4_DISK_TENSORS], total = sizeof(qwen4_disk_header) + (uint64_t)rows * sizeof(int32_t);
    unsigned n = qwen4_disk_tensors(g, rows, draft_rows, t, bytes);
    for (unsigned i = 0; i < n; i++) total += bytes[i];
    return total + (logits ? (uint64_t)Q36_N_VOCAB * sizeof(float) : 0);
}

static int qwen4_disk_io(q36_q4_gpu *g, FILE *fp, unsigned rows, unsigned draft_rows, uint64_t *remaining, char *err, size_t errlen) {
    q36_gpu_tensor *t[QWEN4_DISK_TENSORS];
    uint64_t bytes[QWEN4_DISK_TENSORS];
    unsigned n = qwen4_disk_tensors(g, rows, draft_rows, t, bytes);
    for (unsigned i = 0; i < n; i++) {
        if (!t[i] || q36_gpu_tensor_bytes(t[i]) < bytes[i]) {
            q36_payload_set_err(err, errlen, "Qwen4 checkpoint does not fit its tensors");
            return 1;
        }
        if (q36_payload_tensor_io(fp, t[i], bytes[i], remaining, err, errlen)) return 1;
    }
    return 0;
}

static int qwen4_disk_save(q36_session *s, FILE *fp, unsigned rows, char *err, size_t errlen) {
    q36_q4_state *st = s->runtime;
    q36_q4_gpu *g = st->gpu;
    q36_payload_header h = {Q36_PAYLOAD_MAGIC, Q36_PAYLOAD_VERSION_QWEN4, rows};
    qwen4_disk_header m = {s->qwen4_disk_key, q36_session_directional_steering_key(s),
        g->cache.k, g->cache.v, qwen4_disk_layout(g), s->logits_host_valid || s->gpu_top2_valid,
        {st->ple_prev[0], st->ple_prev[1], st->ple_prev[2]}, g->mtp ? g->mtp->cached : 0,
        g->mtp ? g->mtp->misses : 0, g->mtp ? g->mtp->pause : 0};
    if (m.logits && !q36_session_ensure_logits_host(s)) {
        q36_payload_set_err(err, errlen, "failed to read Qwen4 logits");
        return 1;
    }
    return q36_payload_write_bytes(fp, &h, sizeof(h), err, errlen) ||
           q36_payload_write_bytes(fp, &m, sizeof(m), err, errlen) ||
           q36_payload_write_bytes(fp, s->checkpoint.v, rows*sizeof(int32_t), err, errlen) ||
           (m.logits && q36_payload_write_bytes(fp, s->logits, (uint64_t)Q36_N_VOCAB*sizeof(float), err, errlen)) ||
           qwen4_disk_io(g, fp, rows, m.draft_rows, NULL, err, errlen);
}

static int qwen4_disk_load(q36_session *s, FILE *fp, unsigned rows, uint64_t remaining,
                           q36_tokens *replay, char *err, size_t errlen) {
    qwen4_disk_header m;
    uint64_t bytes = remaining;
    if (s->dist || !s->qwen4_disk_key || !rows || rows >= (unsigned)s->ctx_size) {
        q36_payload_set_err(err, errlen, "Qwen4 checkpoint does not fit current context");
        return 1;
    }
    q36_q4_state *st = s->runtime;
    q36_q4_gpu *g = st->gpu;
    if (q36_payload_read_bytes(fp, &m, sizeof(m), &remaining, err, errlen)) return 1;
    if (replay && m.model == s->qwen4_disk_key && !!(m.layout & 16u) != !!g->mtp)
        return q36_payload_defer(s, fp, rows, remaining, replay, err, errlen);
    if (m.model != s->qwen4_disk_key || m.steering != q36_session_directional_steering_key(s) ||
        m.key_type != (uint32_t)g->cache.k || m.value_type != (uint32_t)g->cache.v ||
        m.layout != qwen4_disk_layout(g) || m.logits > 1 || m.draft_rows != (g->mtp ? rows - 1 : 0) ||
        bytes != qwen4_disk_bytes(g, rows, m.draft_rows, m.logits)) {
        q36_payload_set_err(err, errlen, "incompatible Qwen4 checkpoint");
        return 1;
    }
    q36_q4_gpu_ple_discard(g);
    q36_session_invalidate(s);
    if (!q36_session_reserve_kv(s, rows, 0) || !(g = st->gpu) ||
        m.layout != qwen4_disk_layout(g) || !q36_q4_gpu_reserve(g, st->cap, 0)) {
        q36_payload_set_err(err, errlen, "failed to reserve Qwen4 checkpoint");
        return 1;
    }
    q36_tokens *t = &s->checkpoint;
    if ((unsigned)t->cap < rows) {
        t->v = xrealloc(t->v, rows*sizeof(*t->v));
        t->cap = rows;
    }
    if (q36_payload_read_bytes(fp, t->v, rows*sizeof(int32_t), &remaining, err, errlen)) return 1;
    for (unsigned i = 0; i < rows; i++) if ((unsigned)t->v[i] >= Q36_N_VOCAB) {
        q36_payload_set_err(err, errlen, "invalid Qwen4 checkpoint token");
        return 1;
    }
    for (unsigned i = 0; i < 3; i++) if ((unsigned)m.ple_prev[i] >= Q36_N_VOCAB) {
        q36_payload_set_err(err, errlen, "invalid Qwen4 checkpoint history");
        return 1;
    }
    if (m.logits && (q36_payload_read_bytes(fp, s->logits, (uint64_t)Q36_N_VOCAB*sizeof(float),
                                             &remaining, err, errlen) ||
                     !q36_all_finite(s->logits, Q36_N_VOCAB))) {
        q36_payload_set_err(err, errlen, "invalid Qwen4 checkpoint logits");
        return 1;
    }
    if (qwen4_disk_io(g, fp, rows, m.draft_rows, &remaining, err, errlen)) return 1;
    for (unsigned i = 0; i < 3; i++) st->ple_prev[i] = m.ple_prev[i];
    if (g->mtp) {
        g->mtp->cached = m.draft_rows;
        g->mtp->misses = m.misses;
        g->mtp->pause = m.pause;
    }
    s->logits_host_valid = m.logits;
    s->gpu_top2_valid = false;
    t->len = rows;
    s->checkpoint_valid = true;
    return 0;
}

static int ink_payload_target(q36_session *s, FILE *fp, unsigned rows, bool logits,
                              uint64_t *remaining, char *err, size_t errlen) {
    ink_vk *g = s->runtime;
    if (logits) {
        uint64_t bytes = INK_VOCAB * sizeof(float);
        int rc = remaining ? q36_payload_read_bytes(fp, s->logits, bytes, remaining, err, errlen) :
                             q36_payload_write_bytes(fp, s->logits, bytes, err, errlen);
        if (rc) return 1;
    }
    if (q36_payload_tensor_io(fp, g->history, q36_gpu_tensor_bytes(g->history), remaining, err, errlen)) return 1;
    for (unsigned i = 0; i < INK_SLOTS; i++)
        if (q36_payload_tensor_io(fp, g->kv[i], ink_payload_kv_bytes(g, i, rows), remaining, err, errlen)) return 1;
    return 0;
}

static int ink_payload_draft_io(ink_dspark *d, FILE *fp, unsigned rows, unsigned pending,
                                uint64_t *remaining, char *err, size_t errlen) {
    if (!d) return 0;
    unsigned injected = rows - pending;
    if (remaining && ((injected && !ink_dspark_reserve(d, injected)) ||
                      (pending && !ink_dspark_panels(d, 16)))) {
        q36_payload_set_err(err, errlen, "failed to allocate Inkling draft cache for checkpoint");
        return 1;
    }
    unsigned samples = injected < 8 ? injected : 8;
    if (q36_payload_tensor_io(fp, d->buf[DS_CONTEXT], 4ull * samples * INK_D, remaining, err, errlen)) return 1;
    for (unsigned i = 0; i < 3; i++) {
        uint64_t bytes = 4ull * ink_dspark_ring(d, i, injected) * INK_K;
        if (q36_payload_tensor_io(fp, d->kv[i], bytes, remaining, err, errlen)) return 1;
    }
    /* A save can land during a draft pause. Keep the unprojected taps so a
     * reload resumes with the same projection batch and rounding. */
    for (unsigned i = 0; pending && i < 4; i++) {
        uint64_t bytes = 4ull * pending * INK_D;
        q36_gpu_tensor *tap = q36_gpu_tensor_view(d->taps, 4ull * i * d->panel_rows * INK_D, bytes);
        if (!tap) {
            q36_payload_set_err(err, errlen, "invalid Inkling draft tap panel");
            return 1;
        }
        int rc = q36_payload_tensor_io(fp, tap, bytes, remaining, err, errlen);
        q36_gpu_tensor_free(tap);
        if (rc) return 1;
    }
    if (remaining) {
        d->pending = pending;
        d->pending_pos = injected;
    }
    return 0;
}

static void ink_payload_keys(q36_session *s, uint64_t keys[3]) {
    ink_vk *g = s->runtime;
    ink_dspark *d = ink_payload_draft(s);
    if (!g->model_key) g->model_key = q36_model_fingerprint(g->model, false);
    if (d && !g->draft_key) g->draft_key = q36_model_fingerprint(&s->engine->mtp_model, false);
    keys[0] = g->model_key;
    keys[1] = d ? g->draft_key : 0;
    keys[2] = q36_session_directional_steering_key(s);
}

static unsigned ink_disk_format(const ink_vk *g) {
    return g->kv_format | (ink_rotated(g->kv_format) ? 0x100 : 0) |
           (g->local_row_bytes ? 0x200 : 0);
}

static int ink_save_vk_payload(q36_session *s, FILE *fp, char *err, size_t errlen) {
    ink_vk *g = s->runtime;
    uint32_t rows = (uint32_t)s->checkpoint.len;
    bool logits = ink_payload_has_logits(s);
    ink_dspark *d = ink_payload_draft(s);
    uint32_t h[INK_DISK_FIELDS] = {ink_disk_format(g), ink_vk_ring(g, UINT32_MAX, false), logits,
                                  d ? ink_dspark_window(d, 1) : 0, d ? d->pending : 0,
                                  q36_gpu_inkling_tiled(g->kv_format)};
    if (logits && !q36_session_ensure_logits_host(s)) {
        q36_payload_set_err(err, errlen, "failed to read Inkling checkpoint logits");
        return 1;
    }
    uint64_t keys[3];
    ink_payload_keys(s, keys);
    int *encoded = xmalloc((size_t)rows * sizeof(*encoded));
    ink_encode_prefix(s, encoded, rows);
    q36_payload_header header = {Q36_PAYLOAD_MAGIC, Q36_PAYLOAD_VERSION_INK_STATE, rows};
    int rc = q36_payload_write_bytes(fp, &header, sizeof(header), err, errlen) ||
             q36_payload_write_bytes(fp, h, sizeof(h), err, errlen) ||
             q36_payload_write_bytes(fp, keys, sizeof(keys), err, errlen) ||
             q36_payload_write_bytes(fp, encoded, (uint64_t)rows * sizeof(*encoded), err, errlen);
    free(encoded);
    return rc || ink_payload_target(s, fp, rows, logits, NULL, err, errlen) ||
                 ink_payload_draft_io(d, fp, rows, h[INK_DISK_PENDING], NULL, err, errlen);
}

static int ink_load_vk_payload(q36_session *s, FILE *fp, unsigned rows,
                               uint64_t remaining, q36_tokens *replay, char *err, size_t errlen) {
    uint32_t h[3];
    if (!s->engine->ink || s->engine->backend != Q36_BACKEND_VULKAN ||
        !rows || rows >= (unsigned)s->ctx_size) {
        q36_payload_set_err(err, errlen, "incompatible Inkling Vulkan checkpoint");
        return 1;
    }
    ink_vk *g = s->runtime;
    if (q36_payload_read_bytes(fp, h, sizeof(h), &remaining, err, errlen)) return 1;
    unsigned ring = ink_vk_ring(g, rows, false);
    uint64_t legacy_bytes = (uint64_t)rows * sizeof(int32_t) + q36_gpu_tensor_bytes(g->history) +
                            (8ull * rows + 40ull * ring) * g->kv_row_bytes +
                            (h[2] ? INK_VOCAB * sizeof(float) : 0);
    if (h[0] != g->kv_format || h[1] != ink_vk_ring(g, UINT32_MAX, false) || h[2] > 1 ||
        remaining != legacy_bytes) {
        q36_payload_set_err(err, errlen, "incompatible Inkling Vulkan KV layout");
        return 1;
    }
    if (s->engine->dspark || rows % 32 || ring % 32 || h[0] != ink_disk_format(g)) {
        /* Legacy pages may be truncated or in the unrotated basis. */
        if (replay) return q36_payload_defer(s, fp, rows, remaining, replay, err, errlen);
        q36_tokens prompt = {0};
        int rc = q36_payload_defer(s, fp, rows, remaining, &prompt, err, errlen);
        if (!rc) rc = q36_session_sync(s, &prompt, err, errlen);
        q36_tokens_free(&prompt);
        return rc;
    }
    q36_session_invalidate(s);
    q36_session_trim_inkling_kv(s, rows);
    if (!q36_session_reserve_kv(s, rows, 0)) {
        q36_payload_set_err(err, errlen, "failed to grow Inkling KV cache for checkpoint");
        return 1;
    }
    for (unsigned i = 0; i < rows; i++) {
        uint32_t tok;
        if (q36_payload_read_u32(fp, &tok, &remaining, err, errlen)) return 1;
        if (tok >= INK_VOCAB) {
            q36_payload_set_err(err, errlen, "invalid token in Inkling checkpoint");
            return 1;
        }
        q36_tokens_push(&s->checkpoint, (int)tok);
    }
    if (ink_payload_target(s, fp, rows, h[2], &remaining, err, errlen))
        return 1;
    s->logits_host_valid = h[2];
    s->checkpoint_valid = true;
    return 0;
}

static void ink_payload_restore_batches(q36_session *s, const int *encoded, unsigned rows) {
    ink_vk *g = s->runtime;
    if (!g->draft) return;
    unsigned start = 0;
    for (unsigned i = 0; i < rows; i++) {
        int token = encoded[i];
        if ((token < 0 ? ~token : token) & INK_FEATURE_END) q36_tokens_push(&g->draft->flushes, i);
        if (token < 0) continue;
        if (i > start) {
            q36_tokens_push(&s->ink_batches, start);
            q36_tokens_push(&s->ink_batches, i + 1 - start);
        }
        start = i + 1;
    }
    ink_restore_draft_policy(g->draft, ink_encoded_policy(encoded, rows));
}

static bool ink_payload_layout_matches(q36_session *s, unsigned rows, const uint32_t *h, const uint64_t *keys) {
    ink_vk *g = s->runtime;
    ink_dspark *d = ink_payload_draft(s);
    unsigned window = h[INK_DISK_DRAFT_WINDOW], injected = rows - h[INK_DISK_PENDING];
    if (h[INK_DISK_FMT] != ink_disk_format(g) || h[INK_DISK_RING] != ink_vk_ring(g, UINT32_MAX, false) ||
        h[INK_DISK_KEY_INTERLEAVED] != (unsigned)q36_gpu_inkling_tiled(g->kv_format) ||
        !!window != !!d || (d && ink_dspark_ring(d, 1, injected) != (injected < window + 16 ? injected : window + 16)))
        return false;
    uint64_t live[3];
    ink_payload_keys(s, live);
    return !memcmp(live, keys, sizeof(live));
}

static int ink_load_vk_state(q36_session *s, FILE *fp, unsigned rows, const uint32_t *h,
                             const int *encoded, uint64_t remaining, char *err, size_t errlen) {
    ink_vk *g = s->runtime;
    ink_dspark *d = ink_payload_draft(s);
    unsigned pending = h[INK_DISK_PENDING];
    bool logits = h[INK_DISK_LOGITS];
    if (remaining != ink_payload_target_bytes(g, rows, logits) + ink_payload_draft_bytes(d, rows, pending)) {
        q36_payload_set_err(err, errlen, "incompatible Inkling checkpoint size");
        return 1;
    }
    q36_tokens prompt = {0};
    if (!ink_decode_prefix(encoded, rows, &prompt)) {
        q36_tokens_free(&prompt);
        q36_payload_set_err(err, errlen, "invalid token in Inkling checkpoint");
        return 1;
    }
    q36_session_invalidate(s);
    q36_session_trim_inkling_kv(s, rows);
    if (d) ink_dspark_trim_kv(d, rows);
    if (!ink_vk_reserve(s, rows)) {
        q36_tokens_free(&prompt);
        q36_payload_set_err(err, errlen, "failed to grow Inkling KV cache for checkpoint");
        return 1;
    }
    if (ink_payload_target(s, fp, rows, logits, &remaining, err, errlen) ||
        ink_payload_draft_io(d, fp, rows, pending, &remaining, err, errlen)) {
        q36_tokens_free(&prompt);
        return 1;
    }
    q36_tokens_free(&s->checkpoint);
    s->checkpoint = prompt;
    ink_payload_restore_batches(s, encoded, rows);
    s->logits_host_valid = logits;
    s->checkpoint_valid = true;
    return 0;
}
#endif

static int ink_replay_tokens(q36_tokens *out, const int *encoded, unsigned rows,
                             char *err, size_t errlen) {
    if (ink_decode_prefix(encoded, rows, out)) return 0;
    q36_payload_set_err(err, errlen, "invalid token in Inkling checkpoint");
    return 1;
}

static int ink_load_state(q36_session *s, FILE *fp, unsigned rows, uint64_t remaining,
                          q36_tokens *replay, char *err, size_t errlen) {
    uint32_t h[INK_DISK_FIELDS];
    uint64_t keys[3];
    if (!s->engine->ink || !rows || rows >= (unsigned)s->ctx_size) {
        q36_payload_set_err(err, errlen, "incompatible Inkling checkpoint context");
        return 1;
    }
    if (q36_payload_read_bytes(fp, h, sizeof(h), &remaining, err, errlen) ||
        q36_payload_read_bytes(fp, keys, sizeof(keys), &remaining, err, errlen)) return 1;
    uint64_t bytes = (uint64_t)rows * sizeof(int32_t);
    if (h[INK_DISK_LOGITS] > 1 || h[INK_DISK_KEY_INTERLEAVED] > 1 || h[INK_DISK_DRAFT_WINDOW] > INT_MAX ||
        h[INK_DISK_PENDING] > 16 || h[INK_DISK_PENDING] > rows ||
        (h[INK_DISK_PENDING] && !h[INK_DISK_DRAFT_WINDOW]) || remaining < bytes) {
        q36_payload_set_err(err, errlen, "invalid Inkling checkpoint header");
        return 1;
    }
    int *encoded = xmalloc((size_t)bytes);
    int rc = q36_payload_read_bytes(fp, encoded, bytes, &remaining, err, errlen);
    if (!rc) {
#if !defined(Q36_NO_GPU) && !defined(Q36_METAL)
        if (s->engine->autotomy && !q36_session_reserve_kv(s,rows,0)) {
            q36_payload_set_err(err,errlen,"failed to reserve Inkling checkpoint");
            rc=1;
        } else if (s->engine->backend == Q36_BACKEND_VULKAN && ink_payload_layout_matches(s, rows, h, keys))
            rc = ink_load_vk_state(s, fp, rows, h, encoded, remaining, err, errlen);
        else
#endif
        {
            /* The token tape also keeps sessions usable after changing the
             * backend, KV format, steering, or draft settings. */
            if (remaining > INT64_MAX || fseeko(fp, (off_t)remaining, SEEK_CUR)) {
                q36_payload_set_err(err, errlen, "failed to skip incompatible Inkling cache state");
                rc = 1;
            } else if (replay) {
                rc = ink_replay_tokens(replay, encoded, rows, err, errlen);
            } else if (h[INK_DISK_DRAFT_WINDOW]) {
                rc = ink_restore_batches(s, encoded, rows, err, errlen);
            } else {
                q36_tokens prompt = {0};
                rc = ink_replay_tokens(&prompt, encoded, rows, err, errlen);
                if (!rc) rc = q36_session_sync(s, &prompt, err, errlen);
                q36_tokens_free(&prompt);
            }
        }
    }
    free(encoded);
    return rc;
}

bool q36_session_enable_inkling_disk_cache(q36_session *s) {
#if !defined(Q36_NO_GPU) && !defined(Q36_METAL)
    if (s && !s->dist && s->engine->ink && s->engine->backend == Q36_BACKEND_VULKAN) {
        s->ink_disk_cache = true;
        return true;
    }
#else
    (void)s;
#endif
    return false;
}

bool q36_session_enable_muse_disk_cache(q36_session *s) {
#if !defined(Q36_NO_GPU) && !defined(Q36_METAL)
    if (s && !s->dist && q36_engine_is_muse(s->engine) &&
        s->engine->backend == Q36_BACKEND_VULKAN) {
        if (((muse_gpu *)s->runtime)->draft)
            s->dflash_disk_key = q36_model_fingerprint(&s->engine->mtp_model, false);
        s->muse_disk_key = q36_model_fingerprint(&s->engine->model, false);
        return s->muse_disk_key != 0;
    }
#else
    (void)s;
#endif
    return false;
}

bool q36_session_enable_qwen4_disk_cache(q36_session *s) {
#if !defined(Q36_NO_GPU) && !defined(Q36_METAL)
    if (s && q36_variant_is_qwen4(s->engine->variant) &&
        s->engine->backend == Q36_BACKEND_VULKAN && !s->engine->layer_start) {
        /* Include the separate engram. Sampling mapped weights can touch
         * protected draft pages or fault in streamed experts. */
        const q36_model *m = &s->engine->model;
        struct stat model, ngram;
        if (fstat(m->fd,&model) || fstat(m->ngram_fd,&ngram)) return false;
        uint64_t key[] = {hash_bytes(m->map,m->tensor_data_pos),
            model.st_ino, model.st_size, model.st_mtime,
            ngram.st_ino, ngram.st_size, ngram.st_mtime, m->ngram.abs_offset,
#ifdef __linux__
            model.st_mtim.tv_nsec, ngram.st_mtim.tv_nsec,
#endif
        };
        s->qwen4_disk_key = hash_bytes(key,sizeof(key));
        return s->qwen4_disk_key != 0;
    }
#else
    (void)s;
#endif
    return false;
}

typedef struct {
    FILE *fp;
    unsigned char *ptr;
    uint64_t left;
    bool load;
} q36_state_stream;

static int q36_state_transfer(void *ud,void *data,size_t bytes) {
    q36_state_stream *st=ud;
    if (!data || bytes>st->left) return 1;
    if (st->fp) {
        size_t n=st->load ? fread(data,1,bytes,st->fp) : fwrite(data,1,bytes,st->fp);
        if (n!=bytes) return 1;
    } else {
        if (st->load) memcpy(data,st->ptr,bytes);
        else memcpy(st->ptr,data,bytes);
        st->ptr+=bytes;
    }
    st->left-=bytes;
    return 0;
}

#include "q36_nemochonk_state.inc"
#include "q36_pipeline_state.inc"

uint64_t q36_session_payload_bytes(q36_session *s) {
    if (!s || s->vision_state) return 0;
    uint64_t nano=nc_save_size(s);
    if (nano) return nano;
    uint32_t rows = (uint32_t)s->checkpoint.len;
#if !defined(Q36_NO_GPU) && !defined(Q36_METAL)
    if (rows && pipeline_native(s) && q36_dist_state_ready(s->dist)) {
        pipeline_header h;
        return pipeline_info(s,rows,false,&h);
    }
    if (rows && s->muse_disk_key)
        return sizeof(q36_payload_header) + muse_disk_bytes(s->runtime, rows, s->logits_host_valid);
    if (!s->dist && rows && s->qwen4_disk_key) {
        const q36_q4_gpu *g = ((q36_q4_state *)s->runtime)->gpu;
        return sizeof(q36_payload_header) + qwen4_disk_bytes(g, rows, g->mtp ? g->mtp->cached : 0,
                                                            s->logits_host_valid || s->gpu_top2_valid);
    }
    if (rows && s->ink_disk_cache) {
        ink_dspark *d = ink_payload_draft(s);
        return sizeof(q36_payload_header) + INK_DISK_FIELDS * sizeof(uint32_t) + 3 * sizeof(uint64_t) +
               (uint64_t)rows * sizeof(int32_t) + ink_payload_target_bytes(s->runtime, rows, ink_payload_has_logits(s)) +
               ink_payload_draft_bytes(d, rows, d ? d->pending : 0);
    }
#endif
    if (s->dist || !q36_engine_uses_qwen3_runtime(s->engine))
        return sizeof(q36_payload_header) + (uint64_t)rows * sizeof(int32_t);
    bool typed = s->engine &&
        (s->engine->cache_type_k != Q36_KV_CACHE_F16 ||
         s->engine->cache_type_v != Q36_KV_CACHE_F16);
    bool mtp = q36_engine_has_mtp(s->engine);
    uint64_t bytes = (uint64_t)((typed || mtp) ? Q36_PAYLOAD_U32_FIELDS_TYPED_KV : Q36_PAYLOAD_U32_FIELDS) * sizeof(uint32_t);
    bytes += (uint64_t)rows * sizeof(int32_t);
    bytes += (uint64_t)Q36_N_VOCAB * sizeof(float);
    for (uint32_t il = 0; il < Q36_N_LAYER; il++) {
        if (q36_layer_is_full_attention(il)) {
            bytes += sizeof(uint32_t) +
                     q36_full_k_bytes(rows, s->engine->cache_type_k) +
                     q36_full_v_bytes(rows, s->engine->cache_type_v);
        } else {
            bytes += q36_recurrent_conv_bytes() + q36_recurrent_state_bytes();
        }
    }
    if (mtp) bytes += q36_full_k_bytes(rows, s->engine->cache_type_k) +
                      q36_full_v_bytes(rows, s->engine->cache_type_v) +
                      (uint64_t)Q36_N_EMBD * sizeof(float) +
                      ((uint64_t)Q36_N_VOCAB + 63u) / 64u * sizeof(uint32_t);
    return bytes;
}

int q36_session_write_staged_payload(const q36_session_payload_file *payload,
                                     FILE *fp, char *err, size_t errlen) {
    if (!payload || !payload->path || !fp) {
        q36_payload_set_err(err, errlen, "invalid staged session payload");
        return 1;
    }
    FILE *src = fopen(payload->path, "rb");
    if (!src) {
        q36_payload_set_err(err, errlen, "failed to open staged session payload");
        return 1;
    }
    int rc = q36_payload_copy_file_bytes(src, fp, payload->bytes, err, errlen);
    if (fclose(src) != 0 && rc == 0) {
        q36_payload_set_err(err, errlen, "failed to close staged session payload");
        return 1;
    }
    return rc;
}

void q36_session_payload_file_free(q36_session_payload_file *payload) {
    if (!payload) return;
    if (payload->path) {
        unlink(payload->path);
        free(payload->path);
    }
    memset(payload, 0, sizeof(*payload));
}

int q36_session_stage_payload(q36_session *s, q36_session_payload_file *out,
                              char *err, size_t errlen) {
    if (!out) {
        q36_payload_set_err(err, errlen, "invalid session payload staging request");
        return 1;
    }
    memset(out, 0, sizeof(*out));
    if (!s || !s->checkpoint_valid || s->vision_state) {
        q36_payload_set_err(err, errlen, "session has no valid checkpoint to stage");
        return 1;
    }

    const char *tmpdir = getenv("TMPDIR");
    if (!tmpdir || !tmpdir[0]) tmpdir = "/tmp";
    size_t tmpl_len = strlen(tmpdir) + sizeof("/q36-session-payload.XXXXXX");
    char *tmpl = xmalloc(tmpl_len);
    snprintf(tmpl, tmpl_len, "%s/q36-session-payload.XXXXXX", tmpdir);
    int fd = mkstemp(tmpl);
    if (fd < 0) {
        free(tmpl);
        q36_payload_set_err(err, errlen, "failed to create staged session payload");
        return 1;
    }
    FILE *fp = fdopen(fd, "wb");
    if (!fp) {
        int saved = errno;
        close(fd);
        unlink(tmpl);
        free(tmpl);
        if (err && errlen)
            snprintf(err, errlen, "failed to open staged session payload: %s",
                     strerror(saved));
        return 1;
    }

    int rc = q36_session_save_payload(s, fp, err, errlen);
    if (rc == 0 && fflush(fp) != 0) {
        q36_payload_set_err(err, errlen, "failed to flush staged session payload");
        rc = 1;
    }
    off_t pos = -1;
    if (rc == 0) {
        pos = ftello(fp);
        if (pos < 0) {
            q36_payload_set_err(err, errlen, "failed to measure staged session payload");
            rc = 1;
        }
    }
    if (fclose(fp) != 0 && rc == 0) {
        q36_payload_set_err(err, errlen, "failed to close staged session payload");
        rc = 1;
    }
    if (rc != 0) {
        unlink(tmpl);
        free(tmpl);
        return 1;
    }
    out->path = q36_strdup(tmpl);
    out->bytes = (uint64_t)pos;
    free(tmpl);
    return 0;
}

int q36_session_save_payload(q36_session *s, FILE *fp, char *err, size_t errlen) {
    if (!s || !fp) {
        if (err && errlen) snprintf(err, errlen, "invalid payload save arguments");
        return 1;
    }
    if (!s->checkpoint_valid) {
        q36_payload_set_err(err, errlen, "session has no valid checkpoint to save");
        return 1;
    }
    if (s->vision_state) {
        q36_payload_set_err(err, errlen, "image-conditioned checkpoints are not persistent");
        return 1;
    }
    uint64_t nano=nc_save_size(s);
    if (nano) return nc_snapshot_save(s,(q36_state_stream){.fp=fp,.left=nano},err,errlen);
    uint32_t rows = (uint32_t)s->checkpoint.len;
#if !defined(Q36_NO_GPU) && !defined(Q36_METAL)
    if (rows && pipeline_native(s) && q36_dist_state_ready(s->dist))
        return pipeline_save(s,fp,rows,err,errlen);
    if (rows && s->muse_disk_key)
        return muse_disk_save(s, fp, rows, err, errlen);
    if (!s->dist && rows && s->qwen4_disk_key)
        return qwen4_disk_save(s, fp, rows, err, errlen);
    if (rows && s->ink_disk_cache)
        return ink_save_vk_payload(s, fp, err, errlen);
#endif
    if (s->engine->dspark) {
        q36_session_snapshot snap={0};
        int rc=q36_session_save_snapshot(s,&snap,err,errlen) ||
               q36_payload_write_bytes(fp,snap.ptr,snap.len,err,errlen);
        q36_session_snapshot_free(&snap);
        return rc;
    }
    /* Replay restores PLE history as well as recurrent and attention state. */
    if (s->dist || !q36_engine_uses_qwen3_runtime(s->engine)) {
        q36_payload_header h = {Q36_PAYLOAD_MAGIC, Q36_PAYLOAD_VERSION_TOKEN_ONLY, rows};
        return q36_payload_write_bytes(fp, &h, sizeof(h), err, errlen) ||
               q36_payload_write_bytes(fp, s->checkpoint.v,
                   (uint64_t)rows * sizeof(int32_t), err, errlen);
    }
    bool typed = s->engine &&
        (s->engine->cache_type_k != Q36_KV_CACHE_F16 ||
         s->engine->cache_type_v != Q36_KV_CACHE_F16);
    bool mtp = q36_engine_has_mtp(s->engine);
    uint32_t h[Q36_PAYLOAD_U32_FIELDS_TYPED_KV] = {
        Q36_PAYLOAD_MAGIC,
        mtp ? Q36_PAYLOAD_VERSION_MTP : (typed ? Q36_PAYLOAD_VERSION_TYPED_KV : Q36_PAYLOAD_VERSION),
        (uint32_t)s->ctx_size,
        s->engine && s->engine->backend == Q36_BACKEND_CPU ?
            ((q36_cpu_runtime *)s->runtime)->prefill_cap :
#ifndef Q36_NO_GPU
            ((q36_vulkan_runtime *)s->runtime)->prefill_cap,
#else
            0,
#endif
        rows,
        Q36_N_VOCAB,
        Q36_N_LAYER,
        Q36_N_HEAD_KV,
        Q36_N_HEAD_DIM,
        Q36_N_VALUE_DIM,
        Q36_N_SSM_CONV,
        Q36_N_SSM_CONV_DIM,
        Q36_N_SSM_STATE,
        Q36_N_SSM_DT_RANK,
        s->engine ? (uint32_t)s->engine->cache_type_k : 0,
        s->engine ? (uint32_t)s->engine->cache_type_v : 0,
    };
    uint32_t nfields = (typed || mtp) ? Q36_PAYLOAD_U32_FIELDS_TYPED_KV : Q36_PAYLOAD_U32_FIELDS;
    for (uint32_t i = 0; i < nfields; i++) {
        if (q36_payload_write_u32(fp, h[i], err, errlen) != 0) return 1;
    }
    if (q36_payload_write_bytes(fp, s->checkpoint.v,
                                (uint64_t)rows * sizeof(int32_t),
                                err, errlen) != 0) return 1;
    if (s->engine->backend == Q36_BACKEND_CPU) {
        q36_cpu_runtime *rt = (q36_cpu_runtime *)s->runtime;
        if (!rt) return q36_unsupported_runtime(err, errlen);
        if (q36_payload_write_bytes(fp, s->logits,
                                    (uint64_t)Q36_N_VOCAB * sizeof(float),
                                    err, errlen) != 0) return 1;
        for (uint32_t il = 0; il < Q36_N_LAYER; il++) {
            if (q36_layer_is_full_attention(il)) {
                q36_full_attn_cache *c = &rt->full[il];
                if (!c->k || !c->v || c->len < rows) {
                    q36_payload_set_err(err, errlen, "CPU KV cache is shorter than checkpoint");
                    return 1;
                }
                if (q36_payload_write_u32(fp, rows, err, errlen) != 0 ||
                    q36_payload_write_bytes(fp, c->k, q36_full_k_bytes(rows, c->type_k), err, errlen) != 0 ||
                    q36_payload_write_bytes(fp, c->v, q36_full_v_bytes(rows, c->type_v), err, errlen) != 0)
                    return 1;
            } else {
                q36_recurrent_cache *c = &rt->recurrent[il];
                if (q36_payload_write_bytes(fp, c->conv, q36_recurrent_conv_bytes(), err, errlen) != 0 ||
                    q36_payload_write_bytes(fp, c->state, q36_recurrent_state_bytes(), err, errlen) != 0)
                    return 1;
            }
        }
        return 0;
    }
#ifdef Q36_NO_GPU
    return q36_unsupported_runtime(err, errlen);
#else
    q36_vulkan_runtime *rt = (q36_vulkan_runtime *)s->runtime;
    if (!rt) return q36_unsupported_runtime(err, errlen);
    if (s->logits_host_valid) {
        if (q36_payload_write_bytes(fp, s->logits,
                                    (uint64_t)Q36_N_VOCAB * sizeof(float),
                                    err, errlen) != 0) return 1;
    } else if (q36_payload_write_tensor(fp, rt->logits,
                                        (uint64_t)Q36_N_VOCAB * sizeof(float),
                                        err, errlen) != 0) {
        return 1;
    }
    for (uint32_t il = 0; il < Q36_N_LAYER; il++) {
        if (q36_layer_is_full_attention(il)) {
            q36_vulkan_full_attn_cache *c = &rt->full[il];
            if (!c->k || !c->v || c->cap < rows) {
                q36_payload_set_err(err, errlen, "Vulkan KV cache is shorter than checkpoint");
                return 1;
            }
            if (q36_payload_write_u32(fp, rows, err, errlen) != 0 ||
                q36_payload_write_tensor(fp, c->k, q36_full_k_bytes(rows, c->type_k), err, errlen) != 0 ||
                q36_payload_write_tensor(fp, c->v, q36_full_v_bytes(rows, c->type_v), err, errlen) != 0)
                return 1;
        } else {
            q36_vulkan_recurrent_cache *c = &rt->recurrent[il];
            if (q36_payload_write_tensor(fp, c->conv, q36_recurrent_conv_bytes(), err, errlen) != 0 ||
                q36_payload_write_recurrent_state(fp, c->state,
                                                  rt->recur_state_f16,
                                                  err, errlen) != 0)
                return 1;
        }
    }
    if (mtp && (q36_payload_write_tensor(fp, rt->mtp_full.k, q36_full_k_bytes(rows, rt->mtp_full.type_k), err, errlen) ||
                q36_payload_write_tensor(fp, rt->mtp_full.v, q36_full_v_bytes(rows, rt->mtp_full.type_v), err, errlen) ||
                q36_payload_write_tensor(fp, rt->last_h, (uint64_t)Q36_N_EMBD * sizeof(float), err, errlen) ||
                q36_payload_mtp_legacy_mask(fp, NULL, err, errlen))) return 1;
    return 0;
#endif
}

/* A marked token continues the same prefill batch. Single-token decode and
 * batched prefill have different reduction orders; replay the original groups
 * to restore the same target logits and the drafter's context features. */
static int ink_restore_batches(q36_session *s,const int *encoded,unsigned n,char *err,size_t errlen) {
    if (!s->engine->ink || n>(unsigned)s->ctx_size) {
        q36_payload_set_err(err,errlen,"incompatible Inkling checkpoint");
        return 1;
    }
    q36_tokens prompt={0};
    if (!ink_decode_prefix(encoded,n,&prompt)) {
        q36_tokens_free(&prompt);
        q36_payload_set_err(err,errlen,"invalid token in Inkling checkpoint");
        return 1;
    }
    q36_session_invalidate(s);
#if !defined(Q36_NO_GPU) && !defined(Q36_METAL)
    if (s->engine->backend==Q36_BACKEND_VULKAN) {
        ink_vk_trim_kv(s->runtime,n);
        if (n && !q36_session_reserve_kv(s,n,0)) {
            q36_tokens_free(&prompt);
            q36_payload_set_err(err,errlen,"failed to grow Inkling KV cache for replay");
            return 1;
        }
    }
#endif
    for (unsigned i=0;i<n;) {
        unsigned end=i+1;
        while (encoded[end-1]<0) end++;
        prompt.len=end;
        int rc=end==i+1 ? q36_session_eval_internal(s,prompt.v[i],err,errlen) :
                          q36_session_prefill_range(s,&prompt,i,err,errlen);
#if !defined(Q36_NO_GPU) && !defined(Q36_METAL)
        if (!rc && s->engine->dspark && (encoded[end-1]&INK_FEATURE_END) &&
            !ink_dspark_flush(((ink_vk *)s->runtime)->draft,false)) {
            q36_payload_set_err(err,errlen,"failed to restore Inkling draft features");
            rc=1;
        }
#endif
        if (rc) {
            q36_tokens_free(&prompt);
            q36_session_invalidate(s);
            return rc;
        }
        i=end;
    }
    q36_tokens_free(&prompt);
#if !defined(Q36_NO_GPU) && !defined(Q36_METAL)
    if (s->engine->dspark) ink_restore_draft_policy(((ink_vk *)s->runtime)->draft,ink_encoded_policy(encoded,n));
#endif
    s->checkpoint_valid=true;
    return 0;
}

/* Replaying a long token-only checkpoint takes minutes. Callers that schedule
 * or report prefill need the tokens, not a load that blocks until it is done. */
int q36_session_payload_replay_tokens(q36_session *s, FILE *fp, uint64_t payload_bytes,
                                      q36_tokens *out, char *err, size_t errlen) {
    if (!s || !fp || !out) {
        q36_payload_set_err(err, errlen, "invalid payload load arguments");
        return -1;
    }
    const off_t start = ftello(fp);
    uint64_t remaining = payload_bytes;
    q36_payload_header h;
    if (start < 0 || q36_payload_read_bytes(fp, &h, sizeof(h), &remaining, err, errlen)) {
        q36_payload_set_err(err, errlen, "failed to read session payload header");
        return -1;
    }
    if (h.magic != Q36_PAYLOAD_MAGIC) {
        q36_payload_set_err(err, errlen, "unsupported session payload format");
        return -1;
    }
    if (h.version != Q36_PAYLOAD_VERSION_TOKEN_ONLY) {
        if (fseeko(fp, start, SEEK_SET) == 0) return 0;
        q36_payload_set_err(err, errlen, "failed to rewind session payload");
        return -1;
    }
    if (!h.n_tokens) {
        q36_payload_set_err(err, errlen, "empty token-only checkpoint");
        return -1;
    }
    return q36_payload_read_tokens(s, fp, h.n_tokens, remaining, out, err, errlen) ? -1 : 1;
}

int q36_session_load_payload(q36_session *s, FILE *fp, uint64_t payload_bytes, char *err, size_t errlen) {
    return q36_session_restore_payload(s, fp, payload_bytes, NULL, err, errlen);
}

int q36_session_restore_payload(q36_session *s, FILE *fp, uint64_t payload_bytes,
                                q36_tokens *replay, char *err, size_t errlen) {
    if (replay) replay->len = 0;
    if (!s || !fp) {
        if (err && errlen) snprintf(err, errlen, "invalid payload load arguments");
        return 1;
    }
    uint64_t remaining = payload_bytes;
    uint32_t magic = 0, version = 0, third = 0;
    if (q36_payload_read_u32(fp, &magic, &remaining, err, errlen) != 0 ||
        q36_payload_read_u32(fp, &version, &remaining, err, errlen) != 0 ||
        q36_payload_read_u32(fp, &third, &remaining, err, errlen) != 0)
    {
        if (err && errlen) snprintf(err, errlen, "failed to read session payload header");
        return 1;
    }
    if (magic != Q36_PAYLOAD_MAGIC) {
        if (err && errlen) snprintf(err, errlen, "unsupported session payload format");
        return 1;
    }
    if (version==Q36_PAYLOAD_VERSION_NANO)
        return nc_snapshot_load(s,third,(q36_state_stream){.fp=fp,.left=remaining,.load=true},replay,err,errlen);
#if !defined(Q36_NO_GPU) && !defined(Q36_METAL)
    if (version == Q36_PAYLOAD_VERSION_PIPELINE)
        return pipeline_load(s,fp,third,remaining,replay,err,errlen);
    if (version == Q36_PAYLOAD_VERSION_MUSE || version == Q36_PAYLOAD_VERSION_DFLASH)
        return muse_disk_load(s, fp, third, remaining, version == Q36_PAYLOAD_VERSION_DFLASH,
                              replay, err, errlen);
    if (version == Q36_PAYLOAD_VERSION_QWEN4)
        return qwen4_disk_load(s, fp, third, remaining, replay, err, errlen);
    if (version == Q36_PAYLOAD_VERSION_INK_VULKAN)
        return ink_load_vk_payload(s, fp, third, remaining, replay, err, errlen);
#endif
    if (version == Q36_PAYLOAD_VERSION_INK_STATE)
        return ink_load_state(s, fp, third, remaining, replay, err, errlen);
    if (version==Q36_PAYLOAD_VERSION_INK_BATCHES) {
        if (!s->engine->ink || !third || third>=(unsigned)s->ctx_size || remaining!=sizeof(int32_t)*(uint64_t)third) {
            q36_payload_set_err(err,errlen,"invalid Inkling checkpoint size");
            return 1;
        }
        int *encoded=xcalloc(third ? third : 1,sizeof(*encoded));
        int rc=q36_payload_read_bytes(fp,encoded,remaining,&remaining,err,errlen) ||
               (replay ? ink_replay_tokens(replay,encoded,third,err,errlen) :
                         ink_restore_batches(s,encoded,third,err,errlen));
        free(encoded);
        return rc;
    }
    if (version == Q36_PAYLOAD_VERSION_TOKEN_ONLY) {
        if (replay) {
            if (third) return q36_payload_read_tokens(s, fp, third, remaining, replay, err, errlen);
            q36_payload_set_err(err, errlen, "empty token-only checkpoint");
            return 1;
        }
        q36_tokens prompt = {0};
        if (q36_payload_read_tokens(s, fp, third, remaining, &prompt, err, errlen)) {
            q36_tokens_free(&prompt);
            return 1;
        }
        s->checkpoint.len = 0;
        s->checkpoint_valid = false;
        int rc = prompt.len ? q36_session_sync(s, &prompt, err, errlen) : 0;
        if (!prompt.len) q36_session_reset_runtime(s);
        q36_tokens_free(&prompt);
        if (rc != 0) return 1;
        s->checkpoint_valid = true;
        return 0;
    }
    if (s->dist) {
        q36_payload_set_err(err, errlen, "incompatible pipeline checkpoint");
        return 1;
    }
    if (!q36_engine_uses_qwen3_runtime(s->engine)) {
        q36_payload_set_err(err,errlen,"this model requires a token replay checkpoint");
        return 1;
    }
    if (version != Q36_PAYLOAD_VERSION && version != Q36_PAYLOAD_VERSION_TYPED_KV && version != Q36_PAYLOAD_VERSION_MTP) {
        if (err && errlen) snprintf(err, errlen, "unsupported session payload version");
        return 1;
    }

    uint32_t nfields = version != Q36_PAYLOAD_VERSION ?
        Q36_PAYLOAD_U32_FIELDS_TYPED_KV : Q36_PAYLOAD_U32_FIELDS;
    uint32_t h[Q36_PAYLOAD_U32_FIELDS_TYPED_KV] = {0};
    h[0] = magic;
    h[1] = version;
    h[2] = third;
    for (uint32_t i = 3; i < nfields; i++) {
        if (q36_payload_read_u32(fp, &h[i], &remaining, err, errlen) != 0) return 1;
    }
    uint32_t saved_ctx = h[2];
    uint32_t n_tokens = h[4];
    if (saved_ctx > (uint32_t)s->ctx_size || n_tokens >= (uint32_t)s->ctx_size) {
        q36_payload_set_err(err, errlen, "KV checkpoint does not fit current context");
        return 1;
    }
    if (h[5] != Q36_N_VOCAB || h[6] != Q36_N_LAYER ||
        h[7] != Q36_N_HEAD_KV || h[8] != Q36_N_HEAD_DIM ||
        h[9] != Q36_N_VALUE_DIM || h[10] != Q36_N_SSM_CONV ||
        h[11] != Q36_N_SSM_CONV_DIM || h[12] != Q36_N_SSM_STATE ||
        h[13] != Q36_N_SSM_DT_RANK)
    {
        q36_payload_set_err(err, errlen, "KV checkpoint was written for a different q36 layout");
        return 1;
    }
    q36_kv_cache_type payload_type_k = version != Q36_PAYLOAD_VERSION ?
        (q36_kv_cache_type)h[14] : Q36_KV_CACHE_F16;
    q36_kv_cache_type payload_type_v = version != Q36_PAYLOAD_VERSION ?
        (q36_kv_cache_type)h[15] : Q36_KV_CACHE_F16;
    if (payload_type_k > Q36_KV_CACHE_Q4_0 || payload_type_v > Q36_KV_CACHE_Q4_0 ||
        !s->engine ||
        s->engine->cache_type_k != payload_type_k ||
        s->engine->cache_type_v != payload_type_v)
    {
        q36_payload_set_err(err, errlen, "KV checkpoint was written with a different cache type");
        return 1;
    }

    if (version == Q36_PAYLOAD_VERSION_MTP && !q36_engine_has_mtp(s->engine) && !s->engine->autotomy) {
        if (replay) return q36_payload_defer(s, fp, n_tokens, remaining, replay, err, errlen);
        q36_payload_set_err(err, errlen, "MTP checkpoint requires MTP support");
        return 1;
    }
    if (replay && q36_engine_has_mtp(s->engine) && version != Q36_PAYLOAD_VERSION_MTP)
        return q36_payload_defer(s, fp, n_tokens, remaining, replay, err, errlen);
    q36_session_reset_runtime(s);
    s->checkpoint.len = 0;
    s->checkpoint_valid = false;
    if (!q36_session_reserve_kv(s, n_tokens, 0)) {
        q36_payload_set_err(err, errlen, "failed to grow KV cache for checkpoint");
        return 1;
    }
    for (uint32_t i = 0; i < n_tokens; i++) {
        int32_t tok = 0;
        if (q36_payload_read_bytes(fp, &tok, sizeof(tok), &remaining, err, errlen) != 0) return 1;
        q36_tokens_push(&s->checkpoint, tok);
    }
    if (s->engine->backend == Q36_BACKEND_CPU) {
        q36_cpu_runtime *rt = (q36_cpu_runtime *)s->runtime;
        if (!rt) return q36_unsupported_runtime(err, errlen);
        if (q36_payload_read_bytes(fp, s->logits,
                                   (uint64_t)Q36_N_VOCAB * sizeof(float),
                                   &remaining, err, errlen) != 0) return 1;
        s->logits_host_valid = true;
        s->gpu_top2_valid = false;
        for (uint32_t il = 0; il < Q36_N_LAYER; il++) {
            if (q36_layer_is_full_attention(il)) {
                uint32_t rows = 0;
                q36_full_attn_cache *c = &rt->full[il];
                if (q36_payload_read_u32(fp, &rows, &remaining, err, errlen) != 0) return 1;
                if (rows != n_tokens || rows > c->cap) {
                    q36_payload_set_err(err, errlen, "KV checkpoint full-attention length mismatch");
                    return 1;
                }
                c->len = rows;
                if (q36_payload_read_bytes(fp, c->k, q36_full_k_bytes(rows, c->type_k), &remaining, err, errlen) != 0 ||
                    q36_payload_read_bytes(fp, c->v, q36_full_v_bytes(rows, c->type_v), &remaining, err, errlen) != 0)
                    return 1;
            } else {
                q36_recurrent_cache *c = &rt->recurrent[il];
                if (q36_payload_read_bytes(fp, c->conv, q36_recurrent_conv_bytes(), &remaining, err, errlen) != 0 ||
                    q36_payload_read_bytes(fp, c->state, q36_recurrent_state_bytes(), &remaining, err, errlen) != 0)
                    return 1;
            }
        }
    } else {
#ifdef Q36_NO_GPU
        return q36_unsupported_runtime(err, errlen);
#else
        q36_vulkan_runtime *rt = (q36_vulkan_runtime *)s->runtime;
        if (!rt) return q36_unsupported_runtime(err, errlen);
        if (q36_payload_read_tensor(rt->logits, fp,
                                    (uint64_t)Q36_N_VOCAB * sizeof(float),
                                    &remaining, err, errlen) != 0) return 1;
        s->logits_host_valid = false;
        s->gpu_top2_valid = false;
        for (uint32_t il = 0; il < Q36_N_LAYER; il++) {
            if (q36_layer_is_full_attention(il)) {
                uint32_t rows = 0;
                q36_vulkan_full_attn_cache *c = &rt->full[il];
                if (q36_payload_read_u32(fp, &rows, &remaining, err, errlen) != 0) return 1;
                if (rows != n_tokens || rows > c->cap) {
                    q36_payload_set_err(err, errlen, "KV checkpoint full-attention length mismatch");
                    return 1;
                }
                if (q36_payload_read_tensor(c->k, fp, q36_full_k_bytes(rows, c->type_k), &remaining, err, errlen) != 0 ||
                    q36_payload_read_tensor(c->v, fp, q36_full_v_bytes(rows, c->type_v), &remaining, err, errlen) != 0)
                    return 1;
            } else {
                q36_vulkan_recurrent_cache *c = &rt->recurrent[il];
                if (q36_payload_read_tensor(c->conv, fp, q36_recurrent_conv_bytes(), &remaining, err, errlen) != 0 ||
                    q36_payload_read_recurrent_state(c->state, fp,
                                                     rt->recur_state_f16,
                                                     &remaining, err, errlen) != 0)
                    return 1;
            }
        }
        if (version==Q36_PAYLOAD_VERSION_MTP && !rt->mtp_enabled) {
            uint64_t tail=q36_full_k_bytes(n_tokens,payload_type_k)+q36_full_v_bytes(n_tokens,payload_type_v)+
                (uint64_t)Q36_N_EMBD*sizeof(float);
            unsigned char buf[65536];
            while (tail) {
                uint64_t n=tail<sizeof(buf) ? tail : sizeof(buf);
                if (q36_payload_read_bytes(fp,buf,n,&remaining,err,errlen)) return 1;
                tail-=n;
            }
            if (q36_payload_mtp_legacy_mask(fp,&remaining,err,errlen)) return 1;
        } else if (version == Q36_PAYLOAD_VERSION_MTP &&
            (q36_payload_read_tensor(rt->mtp_full.k, fp, q36_full_k_bytes(n_tokens, rt->mtp_full.type_k), &remaining, err, errlen) ||
             q36_payload_read_tensor(rt->mtp_full.v, fp, q36_full_v_bytes(n_tokens, rt->mtp_full.type_v), &remaining, err, errlen) ||
             q36_payload_read_tensor(rt->last_h, fp, (uint64_t)Q36_N_EMBD * sizeof(float), &remaining, err, errlen) ||
             q36_payload_mtp_legacy_mask(fp, &remaining, err, errlen))) return 1;
#endif
    }
    if (remaining != 0) {
        q36_payload_set_err(err, errlen, "trailing bytes in session payload");
        q36_session_invalidate(s);
        return 1;
    }
    if (q36_engine_has_mtp(s->engine) && version != Q36_PAYLOAD_VERSION_MTP) {
        q36_tokens prompt = {0};
        q36_tokens_copy(&prompt, &s->checkpoint);
        s->checkpoint.len = 0;
        s->checkpoint_valid = false;
        int rc = prompt.len ? q36_session_sync(s, &prompt, err, errlen) : 0;
        if (!prompt.len) q36_session_reset_runtime(s);
        q36_tokens_free(&prompt);
        if (rc) return rc;
    }
    s->checkpoint_valid = true;
    return 0;
}

int q36_session_save_snapshot(q36_session *s, q36_session_snapshot *snap, char *err, size_t errlen) {
    q36_payload_header hdr;
    uint64_t bytes;
    uint8_t *p;
    if (!s || !snap) {
        if (err && errlen) snprintf(err, errlen, "invalid snapshot save arguments");
        return 1;
    }
    /* RAM snapshots are optional. Keep the token fallback when copying a
     * long cache would crowd out inference. Disk payloads stream directly. */
    uint64_t native=nc_save_size(s);
#if !defined(Q36_NO_GPU) && !defined(Q36_METAL)
    if (native>snap->cap && s->engine->backend==Q36_BACKEND_VULKAN &&
        native>q36_gpu_uma_available()) native=0;
#endif
    if (native && native<=(128ull<<20)) {
        if (snap->cap<native) {
            snap->ptr=xrealloc(snap->ptr,native);
            snap->cap=native;
        }
        snap->len=0;
        if (nc_snapshot_save(s,(q36_state_stream){.ptr=snap->ptr,.left=native},err,errlen)) return 1;
        snap->len=native;
        return 0;
    }
    bytes = sizeof(hdr) + (uint64_t)s->checkpoint.len * sizeof(int32_t);
    if (snap->cap < bytes) {
        snap->ptr = xrealloc(snap->ptr, (size_t)bytes);
        snap->cap = bytes;
    }
    hdr.magic = Q36_PAYLOAD_MAGIC;
    hdr.version = s->engine->dspark ? Q36_PAYLOAD_VERSION_INK_BATCHES : Q36_PAYLOAD_VERSION_TOKEN_ONLY;
    hdr.n_tokens = (uint32_t)s->checkpoint.len;
    memcpy(snap->ptr, &hdr, sizeof(hdr));
    p = snap->ptr + sizeof(hdr);
    if (s->engine->dspark) ink_encode_prefix(s,(int32_t *)p,hdr.n_tokens);
    else if (hdr.n_tokens) memcpy(p, s->checkpoint.v, (size_t)hdr.n_tokens * sizeof(int32_t));
    snap->len = bytes;
    (void)err;
    (void)errlen;
    return 0;
}

int q36_session_load_snapshot(q36_session *s, const q36_session_snapshot *snap, char *err, size_t errlen) {
    const q36_payload_header *hdr;
    const int32_t *tok;
    if (!s || !snap || !snap->ptr || snap->len < sizeof(q36_payload_header)) {
        if (err && errlen) snprintf(err, errlen, "invalid snapshot payload");
        return 1;
    }
    hdr = (const q36_payload_header *)snap->ptr;
    if (hdr->magic==Q36_PAYLOAD_MAGIC && hdr->version==Q36_PAYLOAD_VERSION_NANO)
        return nc_snapshot_load(s,hdr->n_tokens,(q36_state_stream){.ptr=snap->ptr+sizeof(*hdr),
            .left=snap->len-sizeof(*hdr),.load=true},NULL,err,errlen);
    if (hdr->magic != Q36_PAYLOAD_MAGIC ||
        (hdr->version != Q36_PAYLOAD_VERSION_TOKEN_ONLY && hdr->version != Q36_PAYLOAD_VERSION_INK_BATCHES))
    {
        if (err && errlen) snprintf(err, errlen, "unsupported snapshot format");
        return 1;
    }
    if (snap->len != sizeof(*hdr) + (uint64_t)hdr->n_tokens * sizeof(int32_t)) {
        if (err && errlen) snprintf(err, errlen, "mismatched snapshot size");
        return 1;
    }
    tok = (const int32_t *)(snap->ptr + sizeof(*hdr));
    if (hdr->version==Q36_PAYLOAD_VERSION_INK_BATCHES)
        return ink_restore_batches(s,tok,hdr->n_tokens,err,errlen);


    s->checkpoint.len = 0;
    s->checkpoint_valid = false;
    for (uint32_t i = 0; i < hdr->n_tokens; i++) q36_tokens_push(&s->checkpoint, tok[i]);
    if (s->checkpoint.len > 0) {
        q36_tokens prompt = {0};
        q36_tokens_copy(&prompt, &s->checkpoint);
        s->checkpoint.len = 0;
        s->checkpoint_valid = false;
        if (q36_session_sync(s, &prompt, err, errlen) != 0) {
            q36_tokens_free(&prompt);
            return 1;
        }
        q36_tokens_free(&prompt);
    } else {
        q36_session_reset_runtime(s);
    }
    s->checkpoint_valid = true;
    return 0;
}

void q36_session_snapshot_free(q36_session_snapshot *snap) {
    if (!snap) return;
    free(snap->ptr);
    memset(snap, 0, sizeof(*snap));
}

int q36_qwen35_n_layer(void) {
    return Q36_N_LAYER;
}

int q36_qwen35_n_embd(void) {
    return Q36_N_EMBD;
}

int q36_qwen35_n_vocab(void) {
    return Q36_N_VOCAB;
}

int q36_engine_prefill_layers(q36_engine *e,
                              const q36_tokens *prompt,
                              int ctx_size,
                              float *layer_out,
                              float *logits,
                              char *err,
                              size_t errlen) {
    (void)e;
    (void)prompt;
    (void)ctx_size;
    (void)layer_out;
    (void)logits;
    return q36_unsupported_runtime(err, errlen);
}

int q36_compare_prefill_layers(q36_engine *q36_e,
                               q36_engine *other_e,
                               const q36_tokens *prompt,
                               int ctx_size,
                               float *q36_layer_out,
                               float *other_layer_out,
                               float *q36_logits,
                               float *other_logits,
                               char *err,
                               size_t errlen) {
    (void)q36_e;
    (void)other_e;
    (void)prompt;
    (void)ctx_size;
    (void)q36_layer_out;
    (void)other_layer_out;
    (void)q36_logits;
    (void)other_logits;
    return q36_unsupported_runtime(err, errlen);
}

void q36_engine_distributed_info(q36_engine *e, q36_dist_model_info *info) {
    memset(info, 0, sizeof(*info));
    info->n_layers = Q36_N_LAYER;
    info->n_embd = Q36_N_EMBD;
    info->n_hidden = Q36_N_EMBD * (e->nc ? 3u : q36_variant_is_qwen4(e->variant) ? 4u : 1u);
    info->n_vocab = Q36_N_VOCAB;
    info->layer_start = e->layer_start;
    info->layer_end = e->layer_end;
    info->prefill_cap = e->backend == Q36_BACKEND_CPU ? e->cpu_prefill_cap : 1;
#ifndef Q36_NO_GPU
    if (q36_engine_uses_vulkan_runtime(e)) info->prefill_cap = q36_engine_gpu_prefill_cap(e);
#endif
    if (e->nc && e->backend==Q36_BACKEND_VULKAN)
        info->prefill_cap=e->activation_dump_prefix ? 1 : nc_batch(e->prefill_cap_override,e->context_size);
    if (e->ink && e->backend==Q36_BACKEND_VULKAN) info->prefill_cap=ink_vk_batch(e->prefill_cap_override);
    if (e->variant==Q36_VARIANT_MUSE && e->backend==Q36_BACKEND_VULKAN)
        info->prefill_cap=muse_batch(e->prefill_cap_override,e->context_size);
    info->context_size = e->context_size;
    /* A full-length benchmark needs its spare slot on both stages. */
    if (e->distributed.role == Q36_DISTRIBUTED_WORKER && e->context_size == e->context_limit)
        info->context_size++;
    info->directions = e->directional_steering_dirs;
    info->steering = e->variant == Q36_VARIANT_QWEN4_35B &&
        (e->distributed.role == Q36_DISTRIBUTED_WORKER || info->directions);
    info->mtp = e->mtp_ready && e->distributed.role!=Q36_DISTRIBUTED_WORKER;
    info->mtp_worker = e->distributed.mtp_worker;
    info->vision = !e->nc && e->backend == Q36_BACKEND_VULKAN &&
        (e->distributed.role == Q36_DISTRIBUTED_WORKER ?
            e->variant != Q36_VARIANT_FLASH_NEXT : e->vision_ready);
    info->nano = e->nc != NULL;
    info->qwen_state = e->backend==Q36_BACKEND_VULKAN &&
        (q36_engine_uses_qwen3_runtime(e) || q36_variant_is_qwen4(e->variant));
    if (info->nano) info->prompt=true;
    info->speculation = (info->nano || q36_engine_uses_vulkan_runtime(e)) &&
                        e->backend == Q36_BACKEND_VULKAN && !e->ssd_streaming;
    if (q36_variant_is_qwen4(e->variant)) {
        info->prefill_cap=1;
#if !defined(Q36_NO_GPU) && !defined(Q36_METAL)
        info->prefill_cap=q36_q4_gpu_prefill_cap(e);
        info->prompt=q36_engine_is_qwen4(e) && e->backend==Q36_BACKEND_VULKAN && !e->ssd_streaming;
        info->short_prefill=e->variant==Q36_VARIANT_QWEN4_35B && e->routed_quant_bits==4 &&
            e->cache_type_k==Q36_KV_CACHE_F16 && e->cache_type_v==Q36_KV_CACHE_F16;
        info->speculation=e->variant==Q36_VARIANT_QWEN4_35B &&
            info->prefill_cap>=2 && q36_gpu_inkling_tiled(0);
        info->lookup=info->speculation && info->prefill_cap>2 &&
            (e->distributed.role==Q36_DISTRIBUTED_WORKER || (info->mtp && e->mtp_draft_tokens>2));
#endif
    }
    info->fingerprint = e->nc ? nc_model_key(e) :
        q36_model_fingerprint(&e->model, e->variant == Q36_VARIANT_QWEN4_35B);
}

q36_dist_engine *q36_engine_distributed(q36_engine *e) { return e ? e->dist : NULL; }

bool q36_session_distributed_cancelled(q36_session *s) {
    return s->cancel && s->cancel(s->cancel_ud);
}

void q36_session_distributed_progress(q36_session *s, int current, int total) {
    if (s->progress) s->progress(s->progress_ud, "prefill_chunk", current, total);
    if (s->display_progress) s->display_progress(s->display_progress_ud, "prefill_chunk", current, total);
}

int q36_session_layer_slice_reset(q36_session *s, char *err, size_t errlen) {
    if (!s || !s->runtime) {
        if (err && errlen) snprintf(err, errlen, "missing layer-slice session");
        return 1;
    }
    q36_session_reset_runtime(s);
    return 0;
}

bool q36_session_layer_slice_prompt(q36_session *s, uint32_t pos, bool restore) {
#if !defined(Q36_NO_GPU) && !defined(Q36_METAL)
    if (s->engine->nc && s->engine->backend==Q36_BACKEND_VULKAN)
        return restore && nc_restore_one(s,pos);
    if (!q36_engine_is_qwen4(s->engine) || s->engine->backend!=Q36_BACKEND_VULKAN ||
        s->slice_spec_active || !pos || pos>s->slice_pos) return false;
    q36_q4_gpu *g=((q36_q4_state *)s->runtime)->gpu;
    if (pos!=(restore ? g->prompt_pos : s->slice_pos)) return false;
    g->prompt_pos=0;
    if (!q36_q4_gpu_prompt_state(s,pos,restore)) {
        if (!restore) q36_q4_free_checkpoint(&g->prompt);
        return false;
    }
    if (restore) s->slice_pos=pos;
    else g->prompt_pos=pos;
    return true;
#else
    (void)s; (void)pos; (void)restore;
    return false;
#endif
}

int q36_session_eval_layer_slice(q36_session *s, const int *tokens,
        uint32_t n_tokens, uint32_t pos0, uint32_t layer_start, uint32_t layer_end,
        const float *input_hidden, float *output_hidden, bool output_logits,
        float *logits, const q36_dist_vision *vision, char *err, size_t errlen) {
    uint32_t *positions = NULL;
    if (!s || s->engine->ink || !tokens || !n_tokens || layer_start != s->engine->layer_start ||
        layer_end != s->engine->layer_end || pos0 != s->slice_pos ||
        pos0 > (uint32_t)s->ctx_size || n_tokens > (uint32_t)s->ctx_size - pos0 ||
        (layer_start != 0 && !input_hidden) ||
        (output_logits && (layer_end + 1u != Q36_N_LAYER || !logits))) goto fail;
    for (uint32_t i = 0; i < n_tokens; i++)
        if (tokens[i] < 0 || tokens[i] >= (int)Q36_N_VOCAB) goto fail;
    if (!q36_session_reserve_kv(s, pos0 + n_tokens, pos0)) goto fail;
    s->vision_state = vision != NULL || (s->engine->nc && s->vision_count);
    s->rope_delta = vision ? vision->rope_delta : 0;
#ifndef Q36_NO_GPU
    const float *embeddings = NULL;
    if (vision && vision->grid_width) {
        uint32_t base = (uint32_t)((int32_t)vision->image_start + vision->rope_delta);
        uint32_t offset = pos0 - vision->image_start;
        positions = malloc((size_t)n_tokens * 3u * sizeof(*positions));
        if (!positions) goto fail;
        for (uint32_t i = 0; i < n_tokens; i++) {
            positions[3u*i] = base;
            positions[3u*i + 1u] = base + (offset + i) / vision->grid_width;
            positions[3u*i + 2u] = base + (offset + i) % vision->grid_width;
        }
        if (vision->embeddings) embeddings = vision->embeddings + (uint64_t)offset * Q36_N_EMBD;
    }
#endif
#if !defined(Q36_NO_GPU) && !defined(Q36_METAL)
    if (s->engine->nc) {
        if (vision || s->engine->backend!=Q36_BACKEND_VULKAN ||
            !nc_gpu_forward(s,tokens,n_tokens,pos0,input_hidden,output_hidden,output_logits ? logits : NULL)) goto fail;
        s->slice_pos+=n_tokens;
        return 0;
    }
#endif
    if (q36_variant_is_qwen4(s->engine->variant)) {
        if (s->slice_spec_active && (n_tokens<2 || n_tokens>Q36_MTP_VERIFY_MAX || s->slice_spec_n)) goto fail;
        q36_q4_state *st = s->runtime;
        bool ok;
#if !defined(Q36_NO_GPU) && !defined(Q36_METAL)
        q36_engine *e = s->engine;
        if (e->backend == Q36_BACKEND_VULKAN) {
            if (n_tokens > q36_q4_gpu_prefill_cap(e)) goto fail;
            int ple_tokens[Q36_GPU_QWEN4_BATCH_MAX];
            if (embeddings)
                for (uint32_t i = 0; i < n_tokens; i++) ple_tokens[i] = e->vision_ple_token;
            q36_q4_gpu *g=st->gpu;
            if (s->slice_spec_active && !q36_q4_gpu_verify_begin(st,n_tokens,pos0,input_hidden)) goto fail;
            const char *setting=getenv("Q36_VK_FLASH_SUBMIT");
            uint32_t limit=g && g->resident ? (setting ? (uint32_t)atoi(setting) : n_tokens>1 ? 128u : 32u) : 32;
            uint32_t previous=q36_gpu_submit_limit(limit);
            ok = q36_q4_gpu_forward_batch(s,embeddings ? ple_tokens : tokens,n_tokens,pos0,output_logits,
                                          layer_start,layer_end,input_hidden,output_hidden,
                                          embeddings,positions);
            q36_gpu_submit_limit(previous);
            if (ok && output_logits) {
                ok=q36_session_ensure_logits_host(s);
                if (ok) memcpy(logits,s->logits,Q36_N_VOCAB*sizeof(float));
            }
        } else
#endif
        {
            if (n_tokens != 1) goto fail;
            ok = q36_q4_forward_slice_token(s,tokens[0],pos0,
                layer_start,layer_end,input_hidden,output_logits ? logits : NULL,output_hidden,
                layer_end+1 == Q36_N_LAYER ? st->last_h : NULL);
        }
        if (!ok) goto fail;
        s->slice_pos+=n_tokens;
        if (s->slice_spec_active) {
            s->slice_spec_n=n_tokens;
            memcpy(s->slice_spec_tokens,tokens,n_tokens*sizeof(int));
        }
        free(positions);
        return 0;
    }
    bool ok = false;
#ifndef Q36_NO_GPU
    if (q36_engine_uses_vulkan_runtime(s->engine)) {
        q36_vulkan_runtime *rt = s->runtime;
        if (n_tokens > rt->prefill_cap) goto fail;
        if (s->slice_spec_active && (n_tokens != 1u || s->slice_spec_n >= Q36_MTP_VERIFY_MAX)) goto fail;
        rt->spec_verifying = s->slice_spec_active;
        rt->spec_row = s->slice_spec_n;
        ok = q36_forward_tokens_vulkan_into(s, tokens, embeddings ? embeddings : input_hidden, positions,
                n_tokens, pos0, output_logits ? rt->logits : NULL, false);
        rt->spec_verifying = false;
        rt->spec_row = 0;
        if (ok && output_hidden) ok = q36_gpu_tensor_read(rt->hidden, 0, output_hidden,
                (uint64_t)n_tokens * Q36_N_EMBD * sizeof(float));
        if (ok && output_logits) ok = q36_gpu_tensor_read(rt->logits, 0, logits,
                (uint64_t)Q36_N_VOCAB * sizeof(float));
    } else
#endif
    {
        ok = q36_forward_tokens_cpu(s, tokens, n_tokens, pos0, output_logits,
                                    input_hidden, output_hidden);
        if (ok && output_logits) memcpy(logits, s->logits, (size_t)Q36_N_VOCAB * sizeof(float));
    }
    if (!ok) goto fail;
    s->slice_pos += n_tokens;
    if (s->slice_spec_active) s->slice_spec_n += n_tokens;
    free(positions);
    return 0;
fail:
    free(positions);
    if (err && errlen) snprintf(err, errlen, "layer slice failed at position %u", pos0);
    return 1;
}

/* The terminal layer already computes this normalization in its fused GPU
 * tail. Transfer that exact row, rather than normalizing it again elsewhere. */
int q36_session_read_final_hidden(q36_session *s, uint32_t n_tokens,
        float *hidden, char *err, size_t errlen) {
    if (!s || s->engine->ink || !s->runtime || !hidden || !n_tokens ||
        s->engine->layer_end + 1u != Q36_N_LAYER) goto fail;
#if !defined(Q36_NO_GPU) && !defined(Q36_METAL)
    if (s->engine->nc) {
        nc_gpu *g=s->runtime;
        if (s->engine->backend!=Q36_BACKEND_VULKAN || n_tokens>g->cap || !nc_gpu_final(s) ||
            !q36_gpu_tensor_read(g->x,0,hidden,NC_D*4)) goto fail;
        return 0;
    }
#endif
    if (q36_variant_is_qwen4(s->engine->variant)) {
        q36_q4_state *st = s->runtime;
#if !defined(Q36_NO_GPU) && !defined(Q36_METAL)
        if (s->engine->backend == Q36_BACKEND_VULKAN) {
            q36_q4_gpu *g = st->gpu;
            if (!q36_gpu_tensor_read(g->v[Q4_X],0,hidden,Q36_N_EMBD*sizeof(float))) goto fail;
        } else
#endif
        {
            if (n_tokens != 1) goto fail;
            memcpy(hidden,st->last_h,Q36_N_EMBD*sizeof(float));
        }
        return 0;
    }
#ifndef Q36_NO_GPU
    if (q36_engine_uses_vulkan_runtime(s->engine)) {
        q36_vulkan_runtime *rt = s->runtime;
        if (n_tokens > rt->prefill_cap ||
            !q36_vulkan_update_last_h(rt, n_tokens - 1u) ||
            !q36_gpu_tensor_read(rt->last_h, 0, hidden,
                (uint64_t)Q36_N_EMBD * sizeof(float))) goto fail;
    } else
#endif
    {
        q36_cpu_runtime *rt = s->runtime;
        if (n_tokens > rt->prefill_cap) goto fail;
        q36_ref_rms_norm(hidden, rt->batch_hidden + (uint64_t)(n_tokens - 1u) * Q36_N_EMBD,
                (const float *)(s->engine->model.map + s->engine->weights.output_norm->abs_offset),
                Q36_N_EMBD, Q36_RMS_EPS);
        if (!q36_all_finite(hidden, Q36_N_EMBD)) goto fail;
    }
    return 0;
fail:
    if (err && errlen) snprintf(err, errlen, "pipeline output normalization failed");
    return 1;
}

int q36_session_project_logits(q36_session *s, const float *hidden,
        float *logits, char *err, size_t errlen) {
    if (!s || s->engine->ink || !s->runtime || !hidden || (!logits && !s->slice_spec_active)) goto fail;
    q36_engine *e = s->engine;
#if !defined(Q36_NO_GPU) && !defined(Q36_METAL)
    if (e->nc) {
        nc_gpu *g=s->runtime;
        if (!logits || e->backend!=Q36_BACKEND_VULKAN ||
            !q36_gpu_tensor_write(g->x,0,hidden,NC_D*4) || !nc_gpu_project(s,logits)) goto fail;
        return 0;
    }
#endif
    if (q36_variant_is_qwen4(e->variant)) {
        if (!logits) goto fail;
#if !defined(Q36_NO_GPU) && !defined(Q36_METAL)
        if (e->backend == Q36_BACKEND_VULKAN) {
            const q36_model *m = &e->model;
            q36_q4_gpu *g = ((q36_q4_state *)s->runtime)->gpu;
            s->logits_host_valid=false;
            s->gpu_top2_valid=false;
            g->batch=false;
            q36_q4_gpu_row(g,0);
            if (e->q4_mtp && !s->vision_state) {
                const q36_weights *w=&e->weights;
                if (!q36_gpu_tensor_write(g->v[Q4_R],0,hidden,4u*Q36_N_EMBD*sizeof(float)) ||
                    !q36_q4_gpu_hc(g,m,w->output_hc_norm,w->output_hc_down,w->output_hc_up,NULL)) goto fail;
            } else if (!q36_gpu_tensor_write(g->v[Q4_X],0,hidden,Q36_N_EMBD*sizeof(float))) goto fail;
            if (!q36_q4_gpu_mm(g,m,e->weights.output,0,Q36_N_VOCAB,g->v[Q4_LOGITS],g->v[Q4_X])) goto fail;
            if (logits==s->logits && q36_gpu_top2_tensor(g->v[Q4_GATE],g->v[Q4_LOGITS],Q36_N_VOCAB)) {
                int32_t ids[2];
                if (!q36_gpu_tensor_read(g->v[Q4_GATE],0,ids,sizeof(ids))) goto fail;
                s->gpu_top2[0]=ids[0]; s->gpu_top2[1]=ids[1];
                s->gpu_top2_valid=ids[0]>=0 && ids[1]>=0;
                if (s->gpu_top2_valid) return 0;
            }
            if (!q36_gpu_tensor_read(g->v[Q4_LOGITS],0,logits,Q36_N_VOCAB*sizeof(float))) goto fail;
        } else
#endif
        q36_q4_output(&e->model,&e->weights,hidden,logits);
        memcpy(s->logits,logits,Q36_N_VOCAB*sizeof(float));
        s->logits_host_valid = q36_all_finite(logits,Q36_N_VOCAB);
        s->gpu_top2_valid = false;
        if (!s->logits_host_valid) goto fail;
        return 0;
    }
#ifndef Q36_NO_GPU
    if (q36_engine_uses_vulkan_runtime(e)) {
        q36_vulkan_runtime *rt = s->runtime;
        q36_gpu_tensor *input = e->mtp_ready ? rt->embed_stage[rt->embed_flip & 1u] : rt->last_h;
        if (!q36_gpu_tensor_write(input, 0, hidden, (uint64_t)Q36_N_EMBD * sizeof(float)) ||
            !q36_gpu_tensor_matmul_scaled(&e->model, e->weights.output, input, rt->logits,
                Q36_N_EMBD, Q36_N_VOCAB, 1,
                q36_tensor_scalar_or(&e->model, e->weights.output_scale, 1.0f))) goto fail;
        if (logits && q36_session_pipeline_read_logits(s, logits, err, errlen)) goto fail;
    } else
#endif
    {
        q36_cpu_runtime *rt = s->runtime;
        if (!logits || !q36_tensor_matvec(e, e->weights.output, hidden, logits, rt->work1,
                Q36_N_EMBD, Q36_N_VOCAB)) goto fail;
        q36_scale_inplace(logits, Q36_N_VOCAB,
                q36_tensor_scalar_or(&e->model, e->weights.output_scale, 1.0f));
        if (!q36_all_finite(logits, Q36_N_VOCAB)) goto fail;
        s->logits_host_valid = true;
        s->gpu_top2_valid = false;
    }
    return 0;
fail:
    if (err && errlen) snprintf(err, errlen, "pipeline output projection failed");
    return 1;
}

int q36_session_read_final_rows(q36_session *s, uint32_t count,
        float *hidden, char *err, size_t errlen) {
#if !defined(Q36_NO_GPU) && !defined(Q36_METAL)
    if (s && s->engine->nc) return nc_final_rows(s,count,hidden) ? 0 : 1;
    if (s && s->engine->distributed.mtp_worker && s->slice_spec_active &&
        count && count==s->slice_spec_n && hidden) {
        q36_q4_gpu *g=((q36_q4_state *)s->runtime)->gpu;
        const q36_weights *w=&s->engine->weights;
        const q36_model *m=&s->engine->model;
        g->batch=false;
        for (uint32_t t=0; t<count; t++) {
            q36_q4_gpu_row(g,t);
            if (!q36_q4_gpu_hc(g,m,w->output_hc_norm,w->output_hc_down,w->output_hc_up,NULL)) return 1;
        }
        for (uint32_t t=0; t<count; t++)
            if (!q36_gpu_tensor_read(g->row[t][Q4_X],0,hidden+(uint64_t)t*Q36_N_EMBD,
                                     Q36_N_EMBD*sizeof(float))) return 1;
        return 0;
    }
#endif
    if (s && q36_variant_is_qwen4(s->engine->variant) && count == 1)
        return q36_session_read_final_hidden(s,1,hidden,err,errlen);
#ifndef Q36_NO_GPU
    if (s && !q36_variant_is_qwen4(s->engine->variant) && hidden && count &&
        q36_engine_uses_vulkan_runtime(s->engine) &&
        s->engine->layer_end + 1u == Q36_N_LAYER) {
        q36_vulkan_runtime *rt = s->runtime;
        uint64_t bytes = (uint64_t)count * Q36_N_EMBD * sizeof(float);
        q36_gpu_tensor *stage = rt->embed_stage[rt->embed_flip & 1u];
        if (count <= rt->prefill_cap && q36_gpu_tensor_copy(stage, 0, rt->norm, 0, bytes) &&
            q36_gpu_tensor_read(stage, 0, hidden, bytes)) return 0;
    }
#else
    (void)s; (void)count; (void)hidden;
#endif
    if (err && errlen) snprintf(err, errlen, "pipeline hidden-row read failed");
    return 1;
}

int q36_session_pipeline_mtp_catchup(q36_session *s, const int *tokens,
        uint32_t count, uint32_t pos, const float *hidden, char *err, size_t errlen) {
#if !defined(Q36_NO_GPU) && !defined(Q36_METAL)
    if (s && s->engine->nc) return nc_catchup(s,tokens,count,pos,hidden) ? 0 : 1;
    if (s && s->engine->q4_mtp && tokens && count) {
        q36_q4_gpu *g=((q36_q4_state *)s->runtime)->gpu;
        if (count>g->batch_cap) goto fail;
        if (hidden) {
            uint32_t bytes=4u*Q36_N_EMBD*sizeof(float);
            if (!q36_q4_gpu_rows(g,count)) goto fail;
            for (uint32_t t=0; t<count; t++)
                if (!q36_gpu_tensor_write(g->row[t][Q4_R],0,hidden+(uint64_t)t*4u*Q36_N_EMBD,bytes))
                    goto fail;
        } else if (count>g->row_cap) goto fail;
        g->batch=false;
        g->tokens=count;
        g->input_q8=false;
        if (q36_q4_gpu_mtp_prefill(s,tokens,count,pos)) return 0;
        goto fail;
    }
#endif
#ifndef Q36_NO_GPU
    if (s && s->engine->mtp_ready && hidden && tokens && count) {
        q36_vulkan_runtime *rt = s->runtime;
        uint64_t bytes = (uint64_t)count * Q36_N_EMBD * sizeof(float);
        q36_gpu_tensor *stage = rt->embed_stage[rt->embed_flip & 1u];
        if (count <= rt->prefill_cap && q36_gpu_tensor_write(stage, 0, hidden, bytes) &&
            q36_gpu_tensor_copy(rt->norm, 0, stage, 0, bytes) &&
            q36_mtp_catchup(s, tokens, count, pos, false)) return 0;
    }
#else
    (void)s; (void)tokens; (void)count; (void)pos; (void)hidden;
#endif
#if !defined(Q36_NO_GPU) && !defined(Q36_METAL)
fail:
#endif
    if (err && errlen) snprintf(err, errlen, "pipeline MTP catchup failed");
    return 1;
}

int q36_session_pipeline_spec_begin(q36_session *s, char *err, size_t errlen) {
#ifndef Q36_NO_GPU
    if (!s || s->slice_spec_active || s->engine->backend != Q36_BACKEND_VULKAN ||
        s->engine->ssd_streaming) goto fail;
#ifndef Q36_METAL
    if (s->engine->variant==Q36_VARIANT_QWEN4_35B) {
        q36_q4_gpu *g=((q36_q4_state *)s->runtime)->gpu;
        if (g->batch_cap<2) goto fail;
        s->slice_spec_pos=s->slice_pos;
        s->slice_spec_n=0;
        s->slice_spec_active=true;
        return 0;
    }
#endif
    if (!q36_engine_uses_vulkan_runtime(s->engine)) goto fail;
    q36_vulkan_runtime *rt = s->runtime;
    for (uint32_t il = s->engine->layer_start; il <= s->engine->layer_end; il++) {
        if (q36_layer_is_full_attention(il)) continue;
        if (!rt->spec_recurrent[il].conv)
            rt->spec_recurrent[il].conv = q36_gpu_tensor_alloc(q36_vulkan_recurrent_conv_bytes());
        if (!rt->spec_recurrent[il].state)
            rt->spec_recurrent[il].state = q36_gpu_tensor_alloc(q36_gpu_tensor_bytes(rt->recurrent[il].state));
        if (!rt->spec_inputs[il])
            rt->spec_inputs[il] = q36_gpu_tensor_alloc((uint64_t)Q36_MTP_VERIFY_MAX *
                (Q36_N_SSM_CONV_DIM + 3u * Q36_N_SSM_INNER + 2u * Q36_N_SSM_DT_RANK) * sizeof(float));
        if (!rt->spec_recurrent[il].conv || !rt->spec_recurrent[il].state || !rt->spec_inputs[il]) goto fail;
    }
    if (!q36_vulkan_spec_frontier_snapshot(rt)) goto fail;
    s->slice_spec_pos = s->slice_pos;
    s->slice_spec_n = 0;
    s->slice_spec_active = true;
    return 0;
fail:
#else
    (void)s;
#endif
    if (err && errlen) snprintf(err, errlen, "pipeline speculation requires resident Vulkan stages");
    return 1;
}

int q36_session_pipeline_spec_draft_history(q36_session *s, char *err, size_t errlen) {
#if !defined(Q36_NO_GPU) && !defined(Q36_METAL)
    q36_q4_gpu *g=((q36_q4_state *)s->runtime)->gpu;
    uint32_t pos=s->slice_spec_pos;
    if (s->slice_spec_n==2 && g->mtp->cached==pos+1u) {
        /* Fill the proposal's draft cache while the coordinator checks the
         * target logits. A rejection leaves the extra slot beyond the frontier. */
        q36_q4_gpu_row(g,0);
        if (!q36_q4_gpu_mtp_row(s,g->v[Q4_R],s->slice_spec_tokens[1],pos,false) ||
            !q36_gpu_synchronize()) {
            if (err && errlen) snprintf(err,errlen,"worker speculative draft cache update failed");
            return 1;
        }
    }
#else
    (void)s; (void)err; (void)errlen;
#endif
    return 0;
}

int q36_session_pipeline_spec_commit(q36_session *s, uint32_t count,
        char *err, size_t errlen) {
#ifndef Q36_NO_GPU
    if (!s || !s->slice_spec_active || !count || count > s->slice_spec_n) goto fail;
    if (q36_variant_is_qwen4(s->engine->variant)) {
#ifndef Q36_METAL
        q36_q4_gpu *g=((q36_q4_state *)s->runtime)->gpu;
        bool replay=s->slice_spec_n>2 && count<s->slice_spec_n;
        if (s->slice_spec_n==2) q36_q4_gpu_verify_commit(s->runtime,count);
        else if (replay && !q36_q4_gpu_lookup_replay(s,s->slice_spec_tokens,count,s->slice_spec_pos)) goto fail;
        g->verify.mode=Q4_VERIFY_OFF;
        if (!replay && s->engine->distributed.mtp_worker && s->engine->q4_mtp) {
            uint32_t end=s->slice_spec_pos+count;
            if (g->mtp->cached>end) g->mtp->cached=end;
            if (!q36_q4_gpu_mtp_prefill(s,s->slice_spec_tokens,count,s->slice_spec_pos)) goto fail;
        }
#else
        goto fail;
#endif
    } else if (count < s->slice_spec_n && !q36_vulkan_replay_recurrent(s, count)) goto fail;
    s->slice_pos = s->slice_spec_pos + count;
    s->slice_spec_active = false;
    s->slice_spec_n = 0;
    return 0;
fail:
#else
    (void)s; (void)count;
#endif
    if (err && errlen) snprintf(err, errlen, "pipeline speculative commit failed");
    return 1;
}

int q36_session_pipeline_draft(q36_session *s, uint32_t pos, int token,
        float *hidden, char *err, size_t errlen) {
#if !defined(Q36_NO_GPU) && !defined(Q36_METAL)
    if (s && s->engine->distributed.mtp_worker && s->engine->q4_mtp && hidden &&
        pos && pos==s->slice_pos && (uint32_t)token<Q36_N_VOCAB) {
        q36_q4_gpu *g=((q36_q4_state *)s->runtime)->gpu;
        q36_q4_gpu_row(g,0);
        if (q36_q4_gpu_mtp_row(s,g->mtp->hidden,token,pos-1,true) &&
            q36_gpu_tensor_read(g->v[Q4_X],0,hidden,Q36_N_EMBD*sizeof(float))) return 0;
    }
#else
    (void)s; (void)pos; (void)token; (void)hidden;
#endif
    if (err && errlen) snprintf(err,errlen,"worker Qwen4 draft failed at position %u",pos);
    return 1;
}

int q36_session_pipeline_verify_block(q36_session *s, const int *tokens, uint32_t count,
        const float *hidden, int eos, int excluded, char *err, size_t errlen) {
#if !defined(Q36_NO_GPU) && !defined(Q36_METAL)
    if (s && (s->engine->q4_mtp || s->engine->distributed.mtp_worker) &&
        s->slice_spec_active && count>=2 && count==s->slice_spec_n &&
        count<=(uint32_t)s->engine->mtp_draft_tokens && hidden && tokens) {
        q36_q4_gpu *g=((q36_q4_state *)s->runtime)->gpu;
        bool normalized=s->engine->distributed.mtp_worker;
        uint32_t width=(normalized ? 1u : 4u)*Q36_N_EMBD;
        uint32_t slot=normalized ? Q4_X : Q4_R;
        int top[2*Q36_MTP_VERIFY_MAX];
        for (uint32_t t=0;t<count;t++)
            if (!q36_gpu_tensor_write(g->row[t][slot],0,hidden+t*width,width*sizeof(float))) return -1;
        if (q36_q4_gpu_mtp_project(s,g,count,top,normalized)) {
            int keep=session_verify_prefix(s,tokens,top,count,eos,excluded,g->mtp->logits,Q36_N_VOCAB);
            if (s->engine->distributed.debug && keep==1)
                fprintf(stderr,"q36: pipeline target at %u token=%d\n",s->slice_spec_pos,top[0]==excluded ? top[1] : top[0]);
            if (q36_q4_gpu_mtp_select(s,g,top,keep)) return keep;
        }
    }
#else
    (void)s; (void)tokens; (void)count; (void)hidden; (void)eos; (void)excluded;
#endif
    if (err && errlen) snprintf(err,errlen,"Qwen4 pipeline candidate projection failed");
    return -1;
}

/* Once a continuation fails, the transport drains its tail without projecting
 * it. The last projected row is therefore already the committed row. */
int q36_session_pipeline_project(q36_session *s, const float *hidden,
        const int *pending, uint32_t count,
        int excluded, int *top, char *err, size_t errlen) {
#ifndef Q36_NO_GPU
    if (s && !q36_variant_is_qwen4(s->engine->variant) && s->slice_spec_active && top &&
        !q36_session_project_logits(s, hidden, NULL, err, errlen)) {
        q36_vulkan_runtime *rt = s->runtime;
        uint64_t bytes = (uint64_t)Q36_N_VOCAB * sizeof(float);
        int32_t ids[2];
        if (s->presence_penalty == 0 &&
            q36_gpu_top2_rows_tensor(rt->top2, rt->logits, Q36_N_VOCAB, 1u, excluded)) {
            if (!q36_gpu_tensor_read(rt->top2, 0, ids, sizeof(ids)) || ids[0] < 0) goto fail;
            *top = ids[0];
        } else {
            if (!q36_gpu_tensor_read(rt->logits, 0, s->mtp_logits, bytes)) goto fail;
            float *row = session_sampling_logits(s, s->mtp_logits, pending, count);
            *top = sample_argmax_margin(row, Q36_N_VOCAB, excluded, NULL);
        }
        if (*top >= 0) return 0;
    }
fail:
#else
    (void)pending; (void)count;
    (void)s; (void)hidden; (void)excluded; (void)top;
#endif
    if (err && errlen) snprintf(err, errlen, "pipeline candidate projection failed");
    return 1;
}

int q36_session_pipeline_read_logits(q36_session *s, float *logits,
        char *err, size_t errlen) {
#if !defined(Q36_NO_GPU) && !defined(Q36_METAL)
    if (s && logits && q36_variant_is_qwen4(s->engine->variant) && s->engine->backend==Q36_BACKEND_VULKAN) {
        if (logits==s->logits && s->gpu_top2_valid) return 0;
        if (!q36_session_ensure_logits_host(s)) goto fail;
    }
#endif
    if (s && q36_variant_is_qwen4(s->engine->variant) && logits && s->logits_host_valid) {
        if (logits != s->logits) memcpy(logits,s->logits,Q36_N_VOCAB*sizeof(float));
        return 0;
    }
#ifndef Q36_NO_GPU
    if (s && !q36_variant_is_qwen4(s->engine->variant) &&
        q36_engine_uses_vulkan_runtime(s->engine) && logits) {
        q36_vulkan_runtime *rt = s->runtime;
        uint64_t bytes = (uint64_t)Q36_N_VOCAB * sizeof(float);
        bool gpu_top = q36_gpu_top2_tensor(rt->top2, rt->logits, Q36_N_VOCAB);
        if (gpu_top) {
            if (!q36_gpu_tensor_read(rt->top2, 0, s->gpu_top2, sizeof(s->gpu_top2))) goto fail;
            if (logits != s->logits && !q36_gpu_tensor_read(rt->logits, 0, logits, bytes)) goto fail;
            s->logits_host_valid = false;
        } else {
            if (!q36_gpu_tensor_read(rt->logits, 0, logits, bytes)) goto fail;
            s->gpu_top2[0] = sample_argmax_margin(logits, Q36_N_VOCAB, -1, NULL);
            s->gpu_top2[1] = sample_argmax_margin(logits, Q36_N_VOCAB, s->gpu_top2[0], NULL);
            s->logits_host_valid = true;
        }
        s->gpu_top2_valid = s->gpu_top2[0] >= 0 && s->gpu_top2[1] >= 0;
        return 0;
    }
fail:
#else
    (void)s; (void)logits;
#endif
    if (err && errlen) snprintf(err, errlen, "pipeline committed logits read failed");
    return 1;
}

int q36_session_verify_pipeline(q36_session *s, const int *tokens, uint32_t count,
        int eos, int excluded, char *err, size_t errlen) {
    if (!s || !s->dist || !s->checkpoint_valid) {
        if (err && errlen) snprintf(err, errlen, "invalid pipeline session");
        return -1;
    }
    int n = q36_dist_session_speculate(s->dist, s, &s->checkpoint,
        tokens, count, eos, excluded, s->logits, err, errlen);
    if (n < 1) { q36_session_invalidate(s); return -1; }
    for (int i = 0; i < n; i++) q36_tokens_push(&s->checkpoint, tokens[i]);
    s->checkpoint_valid = true;
    return n;
}
