#include "q36_gpu.h"
#include "q36_quant.h"
#include "q36_iq2_tables_vulkan.inc"
#include "q36_ssd.h"

#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <limits.h>
#include <math.h>
#include <pthread.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>

#include <vulkan/vulkan.h>

enum {
    Q36_VK_QK8_0 = 32,
    Q36_VK_INK_OPS = 44,
    Q36_VK_INK_MAT_TYPES = 43,
    Q36_VK_INK_Q8_Q4 = 7,
    Q36_VK_INK_Q4_Q4 = 8,
    Q36_VK_INK_KEY_INTERLEAVED = 64*9,
    Q36_VK_INK_ALT_WEIGHT = 64*8192,
    Q36_VK_QWEN4_IQ_PATHS = 16*Q36_VK_INK_ALT_WEIGHT,
    Q36_VK_TENSOR_F32     = 0,
    Q36_VK_TENSOR_F16     = 1,
    Q36_VK_TENSOR_Q8_0    = 8,
    Q36_VK_TENSOR_Q2_K    = 10,
    Q36_VK_TENSOR_Q3_K    = 11,
    Q36_VK_TENSOR_Q4_K    = 12,
    Q36_VK_TENSOR_Q5_K    = 13,
    Q36_VK_TENSOR_Q6_K    = 14,
    Q36_VK_TENSOR_IQ2_XXS = 16,
    Q36_VK_TENSOR_IQ2_XS  = 17,
    Q36_VK_TENSOR_IQ3_XXS = 18,
    Q36_VK_TENSOR_IQ1_S   = 19,
    Q36_VK_TENSOR_IQ4_NL  = 20,
    Q36_VK_TENSOR_IQ3_S   = 21,
    Q36_VK_TENSOR_IQ2_S   = 22,
    Q36_VK_TENSOR_IQ4_XS  = 23,
    Q36_VK_TENSOR_IQ1_M   = 29,
    Q36_VK_TENSOR_BF16    = 30,
};

typedef struct q36_vk_page {
    VkDeviceMemory memory;
    unsigned char *data;
    uint64_t start,end;
    struct q36_vk_page *next;
} q36_vk_page;

typedef struct q36_gpu_tensor {
    q36_vk_page *pages;
    VkBuffer buffer;
    VkDeviceMemory memory;
    unsigned char *data;
    uint64_t bytes;
    uint64_t alloc_bytes;
    uint64_t private_charge;
    uint64_t offset;
    struct q36_gpu_tensor *owner;
    bool device_local;
    bool private_scratch;
    bool interleaved_rows, qwen4_q8_packed;
    bool weight_only;           /* arena-backed weights: uploaded once, never
                                 * written by dispatches, skipped by the
                                 * batch hazard tracker */
    uint64_t last_use_seq;      /* submit seq of the last recorded GPU use
                                 * of this root; 0 = never referenced */
    uint64_t write_gen;         /* bumped per recorded write dispatch, so
                                 * derived caches can tell reuses of the
                                 * same buffer apart */
} q36_gpu_tensor;

static const struct {
    uint32_t type, rows;
    const char *path;
} q36_vk_iq_decode_tiles[] = {
    {Q36_VK_TENSOR_IQ2_XXS, 2, "vulkan/dense_iq2_xxs_packed_decode.spv"},
    {Q36_VK_TENSOR_IQ2_XS,  2, "vulkan/dense_iq2_xs_packed_decode.spv"},
    {Q36_VK_TENSOR_IQ1_S,   8, "vulkan/dense_iq1_s_packed_decode.spv"},
    {Q36_VK_TENSOR_IQ2_S,   4, "vulkan/dense_iq2_s_packed_decode.spv"},
};
enum { Q36_VK_IQ_DECODE_TILES = sizeof(q36_vk_iq_decode_tiles) / sizeof(q36_vk_iq_decode_tiles[0]) };

static const unsigned nc_mtp_width[]={1024,1280,1536,2048,3584};
enum { NC_MTP_WIDTHS=sizeof(nc_mtp_width)/sizeof(nc_mtp_width[0]) };

typedef struct q36_vk_kernel {
    const char *path;
    uint32_t bindings;
    uint32_t push_bytes;
    uint32_t write_mask;        /* bit per binding the shader writes */
    VkShaderModule shader;
    VkDescriptorSetLayout set_layout;
    VkPipelineLayout layout;
    VkPipeline pipeline;
    uint32_t tokens;
    bool ready;
} q36_vk_kernel;

#define Q36_VK_KERNEL(path_, bindings_, push_bytes_, write_mask_) \
    ((q36_vk_kernel){ \
        .path = (path_), \
        .bindings = (bindings_), \
        .push_bytes = (push_bytes_), \
        .write_mask = (write_mask_), \
    })

typedef struct {
    unsigned width,blocks,n,dst[10];
} q36_vk_nc_act_push;

typedef struct {
    unsigned rows,blocks,stride,type;
    float scale;
    unsigned src[10],dst[10];
} q36_vk_nc_expert_push;

typedef struct q36_vk_weight {
    const void *source;
    uint64_t bytes;
    q36_gpu_tensor *tensor;
    struct q36_vk_weight *next;
    struct q36_vk_weight *hash_next;
} q36_vk_weight;

enum { Q36_VK_WEIGHT_BUCKETS = 1024 };

/* Exact token counts let the driver remove inactive rows and uniform
 * branches, without changing each token's accumulation or reduction. */
static void q36_vk_verify_kernels(q36_vk_kernel *kernels, const char *path,
                                   uint32_t bindings, uint32_t push_bytes) {
    for (unsigned i = 0; i < 7; i++) {
        kernels[i] = Q36_VK_KERNEL(path, bindings, push_bytes, 1u << 2);
        kernels[i].tokens = i + 2;
    }
}

static q36_vk_kernel q36_gdn_front;
static q36_vk_kernel q36_gdn_front_bf16;
static q36_vk_kernel q36_gdn_front_batch, q36_gdn_front_batch_bf16;

typedef struct q36_vk_packed_weight {
    const void *source;
    uint64_t src_bytes;
    uint32_t type;
    uint32_t in_dim;
    uint32_t out_dim;
    q36_gpu_tensor *tensor;
    struct q36_vk_packed_weight *next;
} q36_vk_packed_weight;

/* Weight arena: cached weights suballocate from large blocks instead of
 * one VkDeviceMemory each.  Every device memory is an amdgpu buffer object
 * the kernel validates on EVERY queue submit, and with ~700 per-weight
 * allocations that validation cost ~2 ms per submit -- the single largest
 * share of a forward pass on this stack.  A handful of arena blocks makes
 * submits cheap again.  Weights live until the model map changes, so a bump
 * allocator with whole-arena teardown is enough. */
typedef struct q36_vk_arena_block {
    q36_gpu_tensor *base;
    uint64_t used;
    struct q36_vk_arena_block *next;
} q36_vk_arena_block;

typedef struct {
    VkInstance instance;
    VkPhysicalDevice physical;
    VkDevice device;
    VkQueue queue;
    VkCommandPool command_pool;
    VkCommandBuffer command_buffer;
    VkFence fence;
    VkQueryPool query_pool;
    VkDescriptorPool descriptor_pool;
    VkPhysicalDeviceProperties props;
    VkPhysicalDeviceMemoryProperties mem_props;
    uint32_t queue_family;
    uint32_t queue_count;
    uint32_t timestamp_valid_bits;
    uint32_t api_version;
    bool ready;
    bool prof_ops;
    bool prof_kernel;
    bool sparse_kv;
    bool have_f16;
    bool have_storage8;
    bool have_storage16;
    bool have_int_dot;
    bool have_int16;
    bool ink_tiled;
    bool push_descriptors;
    PFN_vkCmdPushDescriptorSetKHR push_descriptor_set;
    bool mtp_prepared;
    bool subgroup_size_control;
    bool subgroup_arithmetic;
    bool subgroup_clustered;
    bool subgroup_shuffle;
    bool bc250;
    bool ace_queue;
    uint32_t subgroup_size;
    char shader_root[PATH_MAX];

    q36_vk_kernel q8_residual_quant, qwen4_hc_q8_decode[2];
    q36_vk_kernel qwen4_q8_packed[7], qwen4_q8_packed_decode[5], qwen4_q8_packed_wide, qwen4_hc_q8_batch;
    q36_vk_kernel matmul_f16;
    q36_vk_kernel matmul_bf16;
    q36_vk_kernel matmul_bf16_fast;
    q36_vk_kernel vision_matmul_f16;
    q36_vk_kernel vision_attention;
    q36_vk_kernel muse_vision_mm, muse_vision_attn;
    q36_vk_kernel flash_bf16_pair, flash_hc_down_pair, qwen4_router, qwen4_qsa_coarse;
    q36_vk_kernel flash_iq4_nl_tile, stream_q8_tile[2];
    q36_vk_kernel qwen4_k_pair_i16[3], qwen4_k_tile_pair[3], qwen4_k_tile_q6[2], qwen4_k_verify[5], qwen4_mtp_down;
    q36_vk_kernel qwen4_hc_precise_quant, qwen4_hc_precise_up, hc_batch_quant, hc_batch_projection;
    q36_vk_kernel qwen4_hc_q8_quant, qwen4_hc_q8_up[4];
    q36_vk_kernel qwen4_iq_raw[2][5], qwen4_iq_tile[2][5][3], qwen4_expert_raw[7], qwen4_routed_pair[2][5], qwen4_k_routed_tile[2][5], qwen4_routed_quant, qwen4_norm64, qwen4_kv_span[2], qwen4_nvfp4_short, qwen4_delta_verify;
    q36_vk_kernel flash_bf16_rows, flash_k_large[5][24], qwen4_small[3], qwen4_k[2][5], qwen4_k_tile[2][5], qwen4_iq[2][5], qwen4_expert_pack, qwen4_hc_quant, qwen4_hc_up, flash_delta, qwen4_delta, flash_hc_down, flash_silu_q8, flash_copy, flash_quantize_compact, flash_bf16_batch[32], flash_matvec_batch[43], flash_q8_batch[2], flash_quantize, flash_iq2[2], qwen4_down[2], qwen4_gate_up[3], qwen4_q8[7], qwen4_q8_wide, qwen4_q8_direct[2][2], qwen4_shared_q8[2], qwen4_shared_q8_pair[2], qwen4_q8_decode[5], flash_q2, flash_iq4_nl, stream_matvec[43], stream_bf16, stream_bf16_split, stream_q2_0, stream_q8_dot[2], qwen4_ops[35], qwen4_35b_ops[35], qwen4_router_proj[3][4], qwen4_attention[3][10];
    q36_gpu_tensor *stream_weight, *stream_input, *flash_batch_input, *flash_batch_output;
    uint64_t stream_weight_used;
    uint64_t stream_bank_seq[2];
    uint32_t stream_bank;
    q36_vk_kernel matmul_f32;
    q36_vk_kernel matmul_f32_fast;
    q36_vk_kernel matmul_f32_batch,matmul_f32_pair;
    q36_vk_kernel add;
    q36_vk_kernel directional_steering;
    q36_vk_kernel rms_norm;
    q36_vk_kernel add_rms_norm;
    q36_vk_kernel rms_norm_partial;
    q36_vk_kernel add_rms_norm_partial;
    q36_vk_kernel rms_norm_finish;
    q36_vk_kernel rms_norm_finish_q8_k;
    q36_vk_kernel add_rms_norm_q8_k;
    q36_vk_kernel swiglu;
    q36_vk_kernel swiglu_q8_k;
    q36_vk_kernel rope;
    q36_vk_kernel rope_mrope;
    q36_vk_kernel rms_norm_rope;
    q36_vk_kernel rms_norm_rope_kv;
    q36_vk_kernel copy_rows;
    q36_vk_kernel recur_window;
    q36_vk_kernel conv_silu;
    q36_vk_kernel recur_conv_silu_decode;
    q36_vk_kernel recur_norm_gate;
    q36_vk_kernel recur_norm_gate_q8_k;
    q36_vk_kernel delta_qk;
    q36_vk_kernel delta_qkv;
    q36_vk_kernel delta_gates;
    q36_vk_kernel quantize_q8_0;
    q36_vk_kernel quantize_q8_k, nc_act_q8;
    q36_vk_kernel matmul_q8_0;
    q36_vk_kernel matmul_q8_0_q36;
    q36_vk_kernel matmul_q8_0_f32b;
    q36_vk_kernel matmul_q8_0_f32b_pair;
    q36_vk_kernel shared_gate_up_decode;
    q36_vk_kernel shared_down_tail_decode;
    q36_vk_kernel shared_gate_up_verify[7];
    q36_vk_kernel shared_down_verify[7];
    q36_vk_kernel matmul_q8_0_mm;
    q36_vk_kernel matmul_q8_0_mm_small;
    q36_vk_kernel matmul_q8_0_mm_f16;
    q36_vk_kernel matmul_q8_0_mm_f16_wide;
    q36_vk_kernel matmul_q8_0_mm_f16_wide128;
    q36_vk_kernel matmul_q8_0_mm_f16_out32;
    q36_vk_kernel matmul_q8_0_f32b_nx;
    q36_vk_kernel matmul_q8_0_prefill_exact;
    q36_vk_kernel matmul_q8_0_verify[7];
    q36_vk_kernel matmul_q8_0_decode;
    q36_vk_kernel matmul_q8_0_decode_q36;
    q36_vk_kernel matmul_q8_0_decode_b64;
    q36_vk_kernel matmul_kquant;
    q36_vk_kernel matmul_q5k_mmq;
    q36_vk_kernel matmul_q6k_mmq;
    q36_vk_kernel matmul_q5k_mmq_fast;
    q36_vk_kernel matmul_q6k_mmq_fast;
    q36_vk_kernel delta_net;
    q36_vk_kernel delta_net_fast;
    q36_vk_kernel delta_net_cols;
    q36_vk_kernel delta_net_cols_f16;
    q36_vk_kernel delta_net_decode;
    q36_vk_kernel delta_net_decode_reg;
    q36_vk_kernel delta_net_decode_reg_f16;
    q36_vk_kernel delta_net_verify_reg_f16;
    q36_vk_kernel delta_net_verify_from;
    q36_vk_kernel delta_net_verify_from_f16;
    q36_vk_kernel delta_net_replay_from;
    q36_vk_kernel delta_net_replay_from_f16;
    q36_vk_kernel attn_scores;
    q36_vk_kernel attn_post;
    q36_vk_kernel attn_reduce;
    q36_vk_kernel attn_decode_fused;
    q36_vk_kernel attn_decode_split;
    q36_vk_kernel attn_decode_gqa6;
    q36_vk_kernel attn_decode_gqa6_q4;
    q36_vk_kernel attn_decode_gqa8;
    q36_vk_kernel attn_decode_gqa8_q4;
    q36_vk_kernel attn_prefill_qtile;
    q36_vk_kernel attn_prefill_qtile2;
    q36_vk_kernel attn_prefill_qtile1_gqa6;
    q36_vk_kernel attn_prefill_qtile1_gqa8;
    q36_vk_kernel attn_prefill_qtile1_gqa6_q4;
    q36_vk_kernel attn_prefill_qtile2_gqa6;
    q36_vk_kernel attn_combine;
    q36_vk_kernel moe_gate_up;
    q36_vk_kernel moe_gate_up_iq4_xs;
    q36_vk_kernel router_topk;
    q36_vk_kernel router_topk_fast;
    q36_vk_kernel moe_tiles, qwen4_moe_tiles;
    q36_vk_kernel kv_store, kv_store_qwen4_half;
    q36_vk_kernel kv_store_quant;
    q36_vk_kernel kv_store_q4_key, nvfp4;
    q36_vk_kernel muse_q4_1;
    q36_vk_kernel kv_store_qwen4;
    q36_vk_kernel rms_norm_rope_kv_quant;
    q36_vk_kernel top2;
    q36_vk_kernel mtp_head_mask;
    q36_vk_kernel mtp_head_q8;
    q36_vk_kernel mtp_head_q5k;
    q36_vk_kernel mtp_head_iq4_xs;
    q36_vk_kernel moe_gate_up_f32b;
    q36_vk_kernel moe_gate_up_decode;
    q36_vk_kernel moe_down_q2k_f32b;
    q36_vk_kernel moe_down_q2k_sum_decode;
    q36_vk_kernel moe_down_q2k_decode_rows;
    q36_vk_kernel moe_gate_up_q4k_f32b;
    q36_vk_kernel moe_down_q4k_sum_decode;
    q36_vk_kernel moe_gate_up_gemm;
    q36_vk_kernel moe_down_gemm;
    q36_vk_kernel moe_matvec;
    q36_vk_kernel moe_iq4_xs_single;
    q36_vk_kernel moe_q4_k_single;
    q36_vk_kernel muse[2], muse_gqa[24], muse_decode[11], muse_verify[2];
    q36_vk_kernel nc[NC_OPS],nc_radix[4],nc_k[3][4][5],nc_pair[2][5],nc_pair32,nc_narrow,nc_read_pair;
    q36_vk_kernel nc_expert[NC_STREAM_GROUP+1][2][4];
    q36_vk_kernel nc_mtp[NC_MTP_WIDTHS][2];
    q36_vk_kernel dflash[3], dspark, inkling_q8_verify[7], inkling_draft_vocab[3][7];
    q36_vk_kernel tensor_ops[Q36_GPU_INK_FORMATS][Q36_VK_INK_OPS];
    q36_vk_kernel inkling_matvec[Q36_VK_INK_MAT_TYPES][5], inkling_tile[Q36_VK_INK_MAT_TYPES][5];
    q36_vk_kernel inkling_float_tile[3][5];
    q36_vk_kernel inkling_k_matvec[4][5], inkling_k_tile[4][5];
    q36_vk_kernel inkling_iq2_tile, inkling_iq_tile_i16[7], inkling_down_i16[2], inkling_nv_tile, inkling_min_tile[2][5];
    q36_vk_kernel inkling_situ_i16;
    q36_vk_kernel inkling_expert_verify[3];
    q36_vk_kernel moe_matvec_fast;
    q36_vk_kernel dense_iq3_xxs_decode;
    q36_vk_kernel dense_iq3_xxs_decode_batch[7];
    q36_vk_kernel dense_iq3_xxs_decode_r4;
    q36_vk_kernel dense_iq3_xxs_mmq;
    q36_vk_kernel dense_iq3_xxs_bm96_mmq;
    q36_vk_kernel dense_iq3_xxs_small[3];
    q36_vk_kernel dense_iq3_xxs_bm64_mmq;
    q36_vk_kernel dense_iq3_s_decode;
    q36_vk_kernel dense_iq3_s_decode_batch[7];
    q36_vk_kernel dense_iq3_s_verify_tail[3];
    q36_vk_kernel dense_iq3_s_decode_full;
    q36_vk_kernel dense_iq3_s_decode_r4;
    q36_vk_kernel dense_iq3_s_decode_r8;
    q36_vk_kernel dense_iq3_s_decode_r1;
    q36_vk_kernel dense_iq3_s_mmq;
    q36_vk_kernel dense_iq3_s_bm96_mmq;
    q36_vk_kernel dense_iq3_s_small[3];
    q36_vk_kernel dense_iq3_s_bm64_mmq;
    q36_vk_kernel dense_iq3_s_mmq_r4;
    q36_vk_kernel dense_iq4_xs;
    q36_vk_kernel dense_iq4_xs_decode;
    q36_vk_kernel dense_iq4_xs_decode_batch[7];
    q36_vk_kernel dense_iq4_xs_verify_i16[4];
    q36_vk_kernel dense_iq4_xs_decode_r2;
    q36_vk_kernel dense_iq4_xs_mmq;
    q36_vk_kernel dense_iq4_xs_bm64_mmq;
    q36_vk_kernel dense_iq4_xs_bm96_mmq;
    q36_vk_kernel dense_iq4_xs_small[3];
    q36_vk_kernel dense_iq1_m;
    q36_vk_kernel dense_iq2_s_verify[7];
    q36_vk_kernel dense_iq2_xs_verify[7];
    q36_vk_kernel dense_iq2_xxs_verify[7];
    q36_vk_kernel dense_iq_packed_decode[Q36_VK_IQ_DECODE_TILES];
    q36_vk_kernel dense_extra_decode;
    q36_vk_kernel dense_extra_decode_batch[7];
    q36_vk_kernel dense_iq4_nl_decode;
    q36_vk_kernel dense_iq2_s_decode;
    q36_vk_kernel dense_extra_mmq;
    q36_vk_kernel dense_iq1_m_mmq;
    q36_vk_kernel dense_iq1_m_bm64_mmq;
    q36_vk_kernel dense_extra_bm64_mmq;
    q36_vk_kernel dense_extra_bm96_mmq;
    q36_vk_kernel dense_extra_small[3];
    q36_vk_kernel dense_kquant_mmq;
    q36_vk_kernel dense_kquant_bm64_mmq;
    q36_vk_kernel dense_kquant_small[3];
    q36_vk_kernel predequant_pairs;
    q36_vk_kernel dense_q4k_decode_r2;
    q36_vk_kernel dense_iq3_s_decode_packed;
    q36_vk_kernel dense_pack_iq3_s_bm64_mmq;
    q36_vk_kernel dense_pack_iq3_s_bm96_mmq;
    q36_vk_kernel dense_pack_iq2_s_bm96_mmq;
    q36_vk_kernel dense_pack_q4k_bm64_mmq;
    q36_vk_kernel dense_pack_q4k_bm96_mmq;
    q36_vk_kernel dense_pack_q4k_kv_mmq;
    q36_vk_kernel dense_pack_iq3_xxs_bm64_mmq;
    q36_vk_kernel predequant_b16;
    q36_vk_kernel preexpand_i16;
    q36_vk_kernel dense_kquant_verify[5][7];
    q36_vk_kernel muse_q4k_verify[7], muse_iq2_s_verify[7], muse_iq3_s_verify[7];
    q36_vk_kernel dense_quant_prefill[4];
    q36_vk_kernel dense_kquant_decode;
    q36_vk_kernel dense_q2k_decode;
    q36_vk_kernel dense_kquant_decode_r2;
    q36_vk_kernel dense_q5k_decode_r1;
    q36_vk_kernel dense_q4k_decode_r1;
    q36_vk_kernel dense_q3k_decode;
    q36_vk_kernel dense_q4k_decode;
    q36_vk_kernel dense_q5k_decode;
    q36_vk_kernel moe_reduce;
    q36_vk_kernel ffn_tail;
    q36_vk_weight *weights, *weight_buckets[Q36_VK_WEIGHT_BUCKETS];
    q36_vk_packed_weight *packed_weights;
    q36_ssd_range draft[64];
    unsigned n_draft;
    q36_vk_arena_block *arena;
    q36_vk_arena_block *arena_plan;
    uint64_t *arena_plan_sizes;
    uint64_t uma_reserve;
    bool check_uma, memory_budget, draft_failed;
    uint32_t arena_plan_count;
    uint32_t arena_plan_next;
    q36_gpu_tensor *iq_tables, *ink_tables;
    q36_gpu_tensor *attn_part;
    q36_gpu_tensor *norm_part;
    uint64_t attn_part_bytes;
    q36_gpu_tensor *top2_part;
    uint64_t top2_part_bytes;
} q36_vulkan_runtime;

enum {
    Q36_VK_QK_K = 256,
    Q36_VK_MATMUL_TOK_TILE = 4,
    Q36_VK_MOE_PAIR_TILE = 8,
    Q36_VK_MOE_TILE_WORDS = 1 + Q36_VK_MOE_PAIR_TILE,
    Q36_VK_MOE_GEMM_TILE = 32,
    Q36_VK_N_HEAD_DIM = 256,
    Q36_VK_N_SSM_CONV = 4,
};

typedef struct {
    uint16_t d;
    int8_t qs[Q36_VK_QK8_0];
} q36_vk_block_q8_0;

typedef char q36_vk_block_q8_0_size[(sizeof(q36_vk_block_q8_0) == 34) ? 1 : -1];

typedef struct {
    float d;
    float dmin;
    int8_t qs[Q36_VK_QK_K];
    int16_t bsums[Q36_VK_QK_K / 16];
} q36_vk_block_q8_K;

typedef char q36_vk_block_q8_k_size[(sizeof(q36_vk_block_q8_K) == 296) ? 1 : -1];

typedef struct {
    uint16_t d;
    uint16_t dmin;
    uint8_t scales[12];
    uint8_t qh[Q36_VK_QK_K / 8];
    uint8_t qs[Q36_VK_QK_K / 2];
} q36_vk_block_q5_K_src;

typedef struct {
    uint8_t ql[Q36_VK_QK_K / 2];
    uint8_t qh[Q36_VK_QK_K / 4];
    int8_t scales[Q36_VK_QK_K / 16];
    uint16_t d;
} q36_vk_block_q6_K_src;

typedef struct {
    uint16_t d[8];
    uint16_t dmin[8];
    uint8_t scales[64];
    uint8_t mins[64];
    uint8_t qh[(Q36_VK_QK_K / 8) * 8];
    uint8_t qs[(Q36_VK_QK_K / 2) * 8];
} q36_vk_block_q5_Kx8;

typedef char q36_vk_block_q5_kx8_size[(sizeof(q36_vk_block_q5_Kx8) == 1440) ? 1 : -1];

typedef struct {
    uint16_t d[8];
    int8_t scales[(Q36_VK_QK_K / 16) * 8];
    uint8_t ql[(Q36_VK_QK_K / 2) * 8];
    uint8_t qh[(Q36_VK_QK_K / 4) * 8];
} q36_vk_block_q6_Kx8;

typedef char q36_vk_block_q6_kx8_size[(sizeof(q36_vk_block_q6_Kx8) == 1680) ? 1 : -1];

static q36_vulkan_runtime q36_vk;
static pthread_mutex_t q36_vk_mu = PTHREAD_MUTEX_INITIALIZER;
static const void *q36_gpu_model_map;
static uint64_t q36_gpu_model_size;
static int q36_gpu_model_fd = -1;
static bool q36_gpu_dense_model;
static bool q36_gpu_dense_prefill_exact;
static bool q36_gpu_commands_open;
static uint64_t q36_gpu_live_bytes;
static uint64_t q36_gpu_peak_bytes;

/* Routed-expert banks are cached on device like any other weight, which
 * removes the per-token expert staging memcpy.  If the heaps cannot hold
 * them the runtime falls back to per-call packing (same numerics, slower)
 * and never retries, so a full memory cannot turn into a per-call
 * vkAllocateMemory failure loop. */
static bool q36_vk_moe_bank_cache = true;

enum {
    Q36_VK_STREAM_MAX_LAYERS = 40,
    Q36_VK_STREAM_MAX_EXPERTS = 256,
    Q36_VK_STREAM_CHUNK_SLOTS = 32,
};

typedef struct {
    bool valid;
    uint32_t layer;
    uint32_t expert;
    uint64_t gate_offset;
    uint64_t up_offset;
    uint64_t down_offset;
    uint64_t last_used;
    bool loading;               /* reserved this prepare pass, data in flight */
} q36_vk_stream_entry;

typedef struct {
    bool enabled;
    uint32_t budget;
    uint32_t full_layers;
    uint32_t runtime_cap;
    uint32_t nc_used;
    uint32_t allocation_failures;
    bool indexed;
    bool has_route_bias;
    uint64_t configured_expert_bytes, padded[3];
    q36_gpu_tensor **chunks;
    q36_vk_weight stage[3];
    q36_gpu_tensor *scratch[3], *bank[Q36_VK_STREAM_MAX_LAYERS][3];
    q36_gpu_stream_expert_table table[Q36_VK_STREAM_MAX_LAYERS];
    q36_gpu_tensor *trace;
    unsigned samples[Q36_VK_STREAM_MAX_LAYERS];
    unsigned resident,borrowed;
    uint32_t cap;
    uint32_t phase;
    uint64_t clock;
    uint64_t hits;
    uint64_t misses;
    uint64_t loads;
    uint64_t evictions;
    uint64_t lookup_steps;
    uint64_t gate_expert_bytes;
    uint64_t up_expert_bytes;
    uint64_t down_expert_bytes;
    uint32_t gate_type;
    uint32_t up_type;
    uint32_t down_type;
    bool has_gate_scales;
    bool has_up_scales;
    bool has_down_scales;
    q36_gpu_tensor *gate;
    q36_gpu_tensor *up;
    q36_gpu_tensor *down;
    q36_gpu_tensor *gate_scales;
    q36_gpu_tensor *up_scales;
    q36_gpu_tensor *down_scales;
    q36_vk_stream_entry *entry;
    uint32_t slot_of[Q36_VK_STREAM_MAX_LAYERS][Q36_VK_STREAM_MAX_EXPERTS];
    uint32_t route_hotness[Q36_VK_STREAM_MAX_LAYERS][Q36_VK_STREAM_MAX_EXPERTS];
    uint32_t route_bias[Q36_VK_STREAM_MAX_LAYERS][Q36_VK_STREAM_MAX_EXPERTS];
    uint64_t route_tokens;
    uint64_t hotness_decay_token;
} q36_vk_stream_cache;

static q36_vk_stream_cache q36_vk_stream;

/* Decode allocates the same output-only buffers every layer. Reusing them
 * avoids a vkAllocateMemory/vkFreeMemory round-trip without CPU mapping. */
enum {
    Q36_VK_POOL_CAP = 256,
    Q36_VK_POOL_MAX_BYTES = 1u << 20,
    Q36_VK_PRIVATE_POOL_CAP = 64,
    Q36_VK_PRIVATE_LIMIT = 512u << 20,
    Q36_VK_MAX_THREADS = 32,
};
static q36_gpu_tensor *q36_vk_pool[Q36_VK_POOL_CAP];
static q36_gpu_tensor *q36_vk_vision_weight;
static uint32_t q36_vk_pool_n;
static q36_gpu_tensor *q36_vk_private_pool[Q36_VK_PRIVATE_POOL_CAP];
static uint32_t q36_vk_private_pool_n;
static uint64_t q36_vk_private_bytes;
static uint64_t q36_vk_private_peak;

typedef struct {
    pthread_mutex_t mu;
    pthread_mutex_t submit_mu;
    pthread_cond_t work_cv;
    pthread_cond_t done_cv;
    pthread_t threads[Q36_VK_MAX_THREADS];
    uint32_t n_threads;
    uint32_t n_workers;
    uint32_t generation;
    uint32_t done;
    bool initialized;
    bool shutdown;
    q36_gpu_parallel_fn fn;
    void *ctx;
    uint64_t n_rows;
} q36_vk_host_pool;

static q36_vk_host_pool q36_vk_host;
static pthread_mutex_t q36_vk_host_init_mu = PTHREAD_MUTEX_INITIALIZER;
static __thread int q36_vk_parallel_depth;

/* Lazy submission, the scheme ds4's Metal runtime uses: dispatches are
 * recorded into one open command buffer with full compute barriers between
 * them, and the batch is submitted and fence-waited only when the host
 * actually reads a tensor.  Every host-side op fetches its pointers through
 * q36_gpu_tensor_contents(), so the flush point is automatic and the
 * host-exact parity ops keep working unchanged.  Tensors freed while a
 * batch is open are parked on the retire list until the fence signals,
 * since recorded commands still reference their memory. */
enum {
    Q36_VK_BATCH_FLUSH_AT = 32,
    Q36_VK_RETIRE_CAP = 1024,
};
static bool q36_vk_batch_recording;
static uint32_t q36_vk_batch_count;
static __thread uint32_t q36_vk_batch_limit=Q36_VK_BATCH_FLUSH_AT;
static q36_gpu_tensor *q36_vk_retired[Q36_VK_RETIRE_CAP];
static uint32_t q36_vk_retired_n;

/* Submission sequence: every vkQueueSubmit gets the next seq, roots are
 * stamped with the seq of the batch that last references them, and a
 * fence wait advances completed_seq (one queue, so fences signal in
 * submission order).  A root whose last_use_seq is <= completed_seq has
 * no pending GPU references and can retire without draining anything. */
static uint64_t q36_vk_submit_seq;
static uint64_t q36_vk_completed_seq;

/* Q36_VK_PROF=1 wall-clock accounting: where a forward pass actually waits.
 * submit_ns covers vkQueueSubmit to fence signal (GPU batch execution as
 * seen by the host), record_ns the per-dispatch descriptor + command
 * recording.  Printed by q36_gpu_print_memory_report(). */
static uint64_t q36_vk_prof_dispatches;
static uint64_t q36_vk_prof_flushes;
static uint64_t q36_vk_prof_submit_ns;
static uint64_t q36_vk_prof_record_ns;

enum {
    Q36_VK_PROF_QUERY_CAP = 2048,
    Q36_VK_PROF_KERNEL_CAP = 64,
    Q36_VK_PROF_OP_CAP = 128,
    Q36_VK_PROF_SHAPE_CAP = 64,
};

typedef struct {
    const char *path;
    uint64_t dispatches;
    uint64_t groups;
    uint64_t gpu_ns;
} q36_vk_prof_kernel_row;

typedef struct {
    const char *name;
    uint64_t dispatches;
    uint64_t flushes;
    uint64_t groups;
    uint64_t record_ns;
    uint64_t submit_ns;
    uint64_t gpu_ns;
    uint64_t wall_ns;
} q36_vk_prof_op_row;

typedef struct {
    const char *name;
    uint64_t t0;
    bool active;
} q36_vk_prof_scope;

static const char *q36_vk_prof_query_path[Q36_VK_PROF_QUERY_CAP / 2];
static const char *q36_vk_prof_query_op[Q36_VK_PROF_QUERY_CAP / 2];
static uint64_t q36_vk_prof_query_groups[Q36_VK_PROF_QUERY_CAP / 2];
static uint32_t q36_vk_prof_query_count;
static q36_vk_prof_kernel_row q36_vk_prof_kernel_rows[Q36_VK_PROF_KERNEL_CAP];
static uint32_t q36_vk_prof_kernel_n;
static q36_vk_prof_op_row q36_vk_prof_op_rows[Q36_VK_PROF_OP_CAP];
static uint32_t q36_vk_prof_op_n;

typedef struct {
    uint32_t type;
    uint32_t n_tok;
    uint32_t in_dim;
    uint32_t out_dim;
    uint32_t expert_mode;
    char name[80];
} q36_vk_prof_shape;

static q36_vk_prof_shape q36_vk_prof_shapes[Q36_VK_PROF_SHAPE_CAP];
static uint32_t q36_vk_prof_shape_n;

enum {
    Q36_VK_STREAM_PROFILE_LAYERS = 40,
    Q36_VK_STREAM_PROFILE_EXPERTS = 256,
};

typedef struct {
    bool active;
    bool reported;
    const char *path;
    uint64_t hist[Q36_VK_STREAM_PROFILE_LAYERS][Q36_VK_STREAM_PROFILE_EXPERTS];
    uint64_t total;
} q36_vk_stream_profile;

typedef struct {
    uint32_t layer;
    uint32_t expert;
    uint64_t count;
} q36_vk_stream_profile_entry;

static q36_vk_stream_profile q36_vk_stream_prof;

static uint64_t q36_vk_now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ull + (uint64_t)ts.tv_nsec;
}

static void q36_vk_prof_report(void);
static void q36_vk_stream_profile_report(void);

static uint64_t q36_vk_weight_upload_bytes;

static void q36_vk_prof_reset(void) {
    q36_vk_weight_upload_bytes = 0;
    q36_vk_prof_dispatches = 0;
    q36_vk_prof_flushes = 0;
    q36_vk_prof_submit_ns = 0;
    q36_vk_prof_record_ns = 0;
    q36_vk_prof_query_count = 0;
    q36_vk_prof_kernel_n = 0;
    q36_vk_prof_op_n = 0;
    q36_vk_prof_shape_n = 0;
}

static int q36_vk_stream_profile_cmp(const void *a, const void *b) {
    const q36_vk_stream_profile_entry *ea = a;
    const q36_vk_stream_profile_entry *eb = b;
    if (ea->count < eb->count) return 1;
    if (ea->count > eb->count) return -1;
    if (ea->layer != eb->layer) return ea->layer < eb->layer ? -1 : 1;
    if (ea->expert != eb->expert) return ea->expert < eb->expert ? -1 : 1;
    return 0;
}

static void q36_vk_stream_profile_init(void) {
    const char *path = getenv("Q36_VK_STREAMING_EXPERT_PROFILE");
    const char *hotlist = getenv("Q36_VK_STREAMING_EXPERT_HOTLIST_OUT");
    if (hotlist && hotlist[0]) path = hotlist;
    if (!path || !path[0] || q36_vk_stream_prof.active) return;
    memset(&q36_vk_stream_prof, 0, sizeof(q36_vk_stream_prof));
    q36_vk_stream_prof.active = true;
    q36_vk_stream_prof.path = path;
    atexit(q36_vk_stream_profile_report);
    fprintf(stderr, "q36: Vulkan streaming expert profiler active: %s\n", path);
}

static void q36_vk_stream_profile_record_unlocked(const q36_gpu_stream_expert_table *t,
                                                  const uint32_t *selected,
                                                  uint64_t n_selected) {
    if (!q36_vk_stream_prof.active || !t || !selected) return;
    if (t->layer >= Q36_VK_STREAM_PROFILE_LAYERS) return;
    for (uint64_t i = 0; i < n_selected; i++) {
        uint32_t expert = selected[i];
        if (expert >= Q36_VK_STREAM_PROFILE_EXPERTS) continue;
        q36_vk_stream_prof.hist[t->layer][expert]++;
        q36_vk_stream_prof.total++;
    }
}

static void q36_vk_stream_profile_report(void) {
    q36_vk_stream_profile *p = &q36_vk_stream_prof;
    q36_vk_stream_profile_entry entries[Q36_VK_STREAM_PROFILE_LAYERS *
                                        Q36_VK_STREAM_PROFILE_EXPERTS];
    FILE *fp;
    uint32_t n = 0;
    if (!p->active || p->reported || !p->path || !p->path[0]) return;
    p->reported = true;
    for (uint32_t il = 0; il < Q36_VK_STREAM_PROFILE_LAYERS; il++) {
        for (uint32_t expert = 0; expert < Q36_VK_STREAM_PROFILE_EXPERTS; expert++) {
            entries[n++] = (q36_vk_stream_profile_entry) {
                .layer = il,
                .expert = expert,
                .count = p->hist[il][expert],
            };
        }
    }
    qsort(entries, n, sizeof(entries[0]), q36_vk_stream_profile_cmp);
    fp = fopen(p->path, "wb");
    if (!fp) {
        fprintf(stderr, "q36: failed to write streaming expert profile %s: %s\n",
                p->path, strerror(errno));
        return;
    }
    fprintf(fp,
            "# q36 expert hotlist v1\n"
            "# layers %u\n"
            "# experts %u\n"
            "# selections %" PRIu64 "\n"
            "# columns: layer expert hits weight\n",
            Q36_VK_STREAM_PROFILE_LAYERS,
            Q36_VK_STREAM_PROFILE_EXPERTS,
            p->total);
    for (uint32_t i = 0; i < n; i++) {
        fprintf(fp, "%u %u %" PRIu64 " 0\n",
                entries[i].layer,
                entries[i].expert,
                entries[i].count);
    }
    if (fclose(fp) != 0) {
        fprintf(stderr, "q36: failed to close streaming expert profile %s: %s\n",
                p->path, strerror(errno));
    } else {
        fprintf(stderr, "q36: wrote Vulkan streaming expert profile %s (%" PRIu64 " selections)\n",
                p->path, p->total);
    }
}

static const char *q36_vk_prof_op_name(const char *name) {
    return (name && name[0]) ? name : "other";
}

static const char *q36_vk_prof_matmul_shape(uint32_t type, uint32_t n_tok,
                                         uint32_t in_dim, uint32_t out_dim,
                                         const char *fallback, uint32_t expert_mode) {
    static int enabled = -1;
    if (enabled < 0) enabled = getenv("Q36_VK_PROF_SHAPE") != NULL;
    if (!enabled) return fallback;
    for (uint32_t i = 0; i < q36_vk_prof_shape_n; i++) {
        q36_vk_prof_shape *s = &q36_vk_prof_shapes[i];
        if (s->type == type && s->n_tok == n_tok &&
            s->in_dim == in_dim && s->out_dim == out_dim && s->expert_mode == expert_mode) return s->name;
    }
    if (q36_vk_prof_shape_n == Q36_VK_PROF_SHAPE_CAP) return fallback;
    q36_vk_prof_shape *s = &q36_vk_prof_shapes[q36_vk_prof_shape_n++];
    s->type = type;
    s->expert_mode = expert_mode;
    s->n_tok = n_tok;
    s->in_dim = in_dim;
    s->out_dim = out_dim;
    const char *role = expert_mode == 1 ? "ink_gate_up" : expert_mode == 2 ? "ink_down" : "dense";
    const char *kind = type == 40 ? "nvfp4" : type == 0 ? "f32" :
                       type == Q36_VK_TENSOR_Q8_0 ? "q8_0" : type == Q36_VK_TENSOR_BF16 ? "bf16" :
                       type == Q36_VK_TENSOR_IQ3_S ? "iq3_s" :
                       type == Q36_VK_TENSOR_IQ3_XXS ? "iq3_xxs" :
                       type == Q36_VK_TENSOR_IQ2_XXS ? "iq2_xxs" :
                       type == Q36_VK_TENSOR_IQ2_XS ? "iq2_xs" :
                       type == Q36_VK_TENSOR_IQ2_S ? "iq2_s" :
                       type == Q36_VK_TENSOR_IQ1_S ? "iq1_s" :
                       type == Q36_VK_TENSOR_IQ4_NL ? "iq4_nl" : type == 42 ? "q2_0" :
                       type == Q36_VK_TENSOR_IQ4_XS ? "iq4_xs" :
                       type == Q36_VK_TENSOR_Q2_K ? "q2k" :
                       type == Q36_VK_TENSOR_Q3_K ? "q3k" :
                       type == Q36_VK_TENSOR_Q4_K ? "q4k" :
                       type == Q36_VK_TENSOR_Q5_K ? "q5k" :
                       type == Q36_VK_TENSOR_Q6_K ? "q6k" : "iq";
    snprintf(s->name, sizeof(s->name), "%s_%s_%s_%ux%u_n%u",
             role,kind,
             n_tok == 1 ? "decode" : "mmq", in_dim, out_dim, n_tok);
    return s->name;
}

static q36_vk_prof_op_row *q36_vk_prof_op_get(const char *name) {
    name = q36_vk_prof_op_name(name);
    for (uint32_t i = 0; i < q36_vk_prof_op_n; i++) {
        if (q36_vk_prof_op_rows[i].name == name || !strcmp(q36_vk_prof_op_rows[i].name, name)) {
            return &q36_vk_prof_op_rows[i];
        }
    }
    if (q36_vk_prof_op_n == Q36_VK_PROF_OP_CAP) return NULL;
    memset(&q36_vk_prof_op_rows[q36_vk_prof_op_n], 0, sizeof(q36_vk_prof_op_rows[q36_vk_prof_op_n]));
    q36_vk_prof_op_rows[q36_vk_prof_op_n].name = name;
    return &q36_vk_prof_op_rows[q36_vk_prof_op_n++];
}

static void q36_vk_prof_op_add(const char *name,
                               uint64_t dispatches,
                               uint64_t flushes,
                               uint64_t groups,
                               uint64_t record_ns,
                               uint64_t submit_ns,
                               uint64_t gpu_ns,
                               uint64_t wall_ns) {
    if (!q36_vk.prof_ops) return;
    q36_vk_prof_op_row *r = q36_vk_prof_op_get(name);
    if (!r) return;
    r->dispatches += dispatches;
    r->flushes += flushes;
    r->groups += groups;
    r->record_ns += record_ns;
    r->submit_ns += submit_ns;
    r->gpu_ns += gpu_ns;
    r->wall_ns += wall_ns;
}

static void q36_vk_prof_scope_begin(q36_vk_prof_scope *s, const char *name) {
    if (!s) return;
    s->active = q36_vk.prof_ops;
    s->name = q36_vk_prof_op_name(name);
    s->t0 = s->active ? q36_vk_now_ns() : 0;
}

static void q36_vk_prof_scope_end(q36_vk_prof_scope *s) {
    if (!s || !s->active) return;
    q36_vk_prof_op_add(s->name, 0, 0, 0, 0, 0, 0, q36_vk_now_ns() - s->t0);
    s->active = false;
}

static void q36_vk_prof_kernel_add(const char *path, uint64_t groups, uint64_t gpu_ns) {
    for (uint32_t i = 0; i < q36_vk_prof_kernel_n; i++) {
        if (q36_vk_prof_kernel_rows[i].path == path || !strcmp(q36_vk_prof_kernel_rows[i].path, path)) {
            q36_vk_prof_kernel_rows[i].dispatches++;
            q36_vk_prof_kernel_rows[i].groups += groups;
            q36_vk_prof_kernel_rows[i].gpu_ns += gpu_ns;
            return;
        }
    }
    if (q36_vk_prof_kernel_n == Q36_VK_PROF_KERNEL_CAP) return;
    q36_vk_prof_kernel_rows[q36_vk_prof_kernel_n++] = (q36_vk_prof_kernel_row){
        .path = path,
        .dispatches = 1,
        .groups = groups,
        .gpu_ns = gpu_ns,
    };
}

static void q36_vk_prof_kernel_collect_unlocked(void) {
    if (!q36_vk.prof_kernel || !q36_vk.query_pool || q36_vk_prof_query_count == 0) return;

    uint64_t ticks[Q36_VK_PROF_QUERY_CAP];
    VkResult rc = vkGetQueryPoolResults(q36_vk.device,
                                        q36_vk.query_pool,
                                        0,
                                        q36_vk_prof_query_count,
                                        sizeof(ticks[0]) * q36_vk_prof_query_count,
                                        ticks,
                                        sizeof(ticks[0]),
                                        VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
    if (rc != VK_SUCCESS) {
        q36_vk_prof_query_count = 0;
        return;
    }

    uint64_t mask = UINT64_MAX;
    if (q36_vk.timestamp_valid_bits > 0 && q36_vk.timestamp_valid_bits < 64) {
        mask = (1ull << q36_vk.timestamp_valid_bits) - 1ull;
    }
    for (uint32_t q = 0; q + 1 < q36_vk_prof_query_count; q += 2) {
        uint64_t a = ticks[q] & mask;
        uint64_t b = ticks[q + 1u] & mask;
        uint64_t dt = (b >= a) ? (b - a) : ((mask - a) + b + 1u);
        uint64_t ns = (uint64_t)((double)dt * (double)q36_vk.props.limits.timestampPeriod);
        q36_vk_prof_kernel_add(q36_vk_prof_query_path[q / 2u], q36_vk_prof_query_groups[q / 2u], ns);
        q36_vk_prof_op_add(q36_vk_prof_query_op[q / 2u], 0, 0, 0, 0, 0, ns, 0);
    }
    q36_vk_prof_query_count = 0;
}

static void *q36_vk_host_worker_main(void *arg) {
    const uint32_t tid = (uint32_t)(uintptr_t)arg;
    uint32_t seen_generation = 0;

    for (;;) {
        pthread_mutex_lock(&q36_vk_host.mu);
        while (seen_generation == q36_vk_host.generation && !q36_vk_host.shutdown) {
            pthread_cond_wait(&q36_vk_host.work_cv, &q36_vk_host.mu);
        }
        if (q36_vk_host.shutdown) {
            pthread_mutex_unlock(&q36_vk_host.mu);
            return NULL;
        }

        seen_generation = q36_vk_host.generation;
        q36_gpu_parallel_fn fn = q36_vk_host.fn;
        void *ctx = q36_vk_host.ctx;
        uint64_t n_rows = q36_vk_host.n_rows;
        uint32_t n_threads = q36_vk_host.n_threads;
        pthread_mutex_unlock(&q36_vk_host.mu);

        {
            uint64_t rows_per_thread = (n_rows + n_threads - 1u) / n_threads;
            uint64_t row0 = (uint64_t)tid * rows_per_thread;
            uint64_t row1 = row0 + rows_per_thread;
            if (row1 > n_rows) row1 = n_rows;
            if (row0 < row1) {
                q36_vk_parallel_depth++;
                fn(ctx, row0, row1);
                q36_vk_parallel_depth--;
            }
        }

        pthread_mutex_lock(&q36_vk_host.mu);
        q36_vk_host.done++;
        if (q36_vk_host.done == q36_vk_host.n_workers) pthread_cond_signal(&q36_vk_host.done_cv);
        pthread_mutex_unlock(&q36_vk_host.mu);
    }
}

static void q36_vk_host_threads_init(void) {
    pthread_mutex_lock(&q36_vk_host_init_mu);
    if (q36_vk_host.initialized) {
        pthread_mutex_unlock(&q36_vk_host_init_mu);
        return;
    }

    uint32_t n_threads = 12;
    long online_cpus = sysconf(_SC_NPROCESSORS_ONLN);
    const char *env = getenv("Q36_THREADS");
    if (online_cpus > 0) n_threads = online_cpus < 12 ? (uint32_t)online_cpus : 12;
    if (env && env[0]) {
        long v = strtol(env, NULL, 10);
        if (v > 0) n_threads = (uint32_t)v;
    }
    if (n_threads > Q36_VK_MAX_THREADS) n_threads = Q36_VK_MAX_THREADS;
    if (n_threads == 0) n_threads = 1;

    pthread_mutex_init(&q36_vk_host.mu, NULL);
    pthread_mutex_init(&q36_vk_host.submit_mu, NULL);
    pthread_cond_init(&q36_vk_host.work_cv, NULL);
    pthread_cond_init(&q36_vk_host.done_cv, NULL);
    q36_vk_host.n_threads = 1;
    q36_vk_host.n_workers = 0;
    q36_vk_host.generation = 0;
    q36_vk_host.done = 0;
    q36_vk_host.shutdown = false;
    q36_vk_host.initialized = true;

    for (uint32_t i = 1; i < n_threads; i++) {
        if (pthread_create(&q36_vk_host.threads[i], NULL,
                           q36_vk_host_worker_main, (void *)(uintptr_t)i) != 0) {
            fprintf(stderr, "q36: Vulkan host pool started %u/%u threads\n", i, n_threads);
            break;
        }
        q36_vk_host.n_threads = i + 1u;
        q36_vk_host.n_workers = i;
    }
    pthread_mutex_unlock(&q36_vk_host_init_mu);
}

static void q36_vk_host_threads_shutdown(void) {
    pthread_mutex_lock(&q36_vk_host_init_mu);
    if (!q36_vk_host.initialized) {
        pthread_mutex_unlock(&q36_vk_host_init_mu);
        return;
    }

    pthread_mutex_lock(&q36_vk_host.submit_mu);
    pthread_mutex_lock(&q36_vk_host.mu);
    q36_vk_host.shutdown = true;
    q36_vk_host.generation++;
    pthread_cond_broadcast(&q36_vk_host.work_cv);
    pthread_mutex_unlock(&q36_vk_host.mu);
    for (uint32_t i = 1; i < q36_vk_host.n_threads; i++) pthread_join(q36_vk_host.threads[i], NULL);
    pthread_mutex_unlock(&q36_vk_host.submit_mu);

    pthread_cond_destroy(&q36_vk_host.done_cv);
    pthread_cond_destroy(&q36_vk_host.work_cv);
    pthread_mutex_destroy(&q36_vk_host.submit_mu);
    pthread_mutex_destroy(&q36_vk_host.mu);
    memset(&q36_vk_host, 0, sizeof(q36_vk_host));
    pthread_mutex_unlock(&q36_vk_host_init_mu);
}

void q36_gpu_parallel_for_rows(uint64_t n_rows,
                               uint64_t min_parallel_rows,
                               q36_gpu_parallel_fn fn,
                               void *ctx) {
    uint64_t rows_per_thread;
    uint64_t main_row1;

    if (!fn || n_rows == 0) return;
    q36_vk_host_threads_init();
    if (q36_vk_parallel_depth > 0 || q36_vk_host.n_threads <= 1 || n_rows < min_parallel_rows) {
        fn(ctx, 0, n_rows);
        return;
    }

    pthread_mutex_lock(&q36_vk_host.submit_mu);
    pthread_mutex_lock(&q36_vk_host.mu);
    q36_vk_host.fn = fn;
    q36_vk_host.ctx = ctx;
    q36_vk_host.n_rows = n_rows;
    q36_vk_host.done = 0;
    q36_vk_host.generation++;
    pthread_cond_broadcast(&q36_vk_host.work_cv);
    rows_per_thread = (n_rows + q36_vk_host.n_threads - 1u) / q36_vk_host.n_threads;
    main_row1 = rows_per_thread > n_rows ? n_rows : rows_per_thread;
    pthread_mutex_unlock(&q36_vk_host.mu);

    if (main_row1 > 0) {
        q36_vk_parallel_depth++;
        fn(ctx, 0, main_row1);
        q36_vk_parallel_depth--;
    }

    pthread_mutex_lock(&q36_vk_host.mu);
    while (q36_vk_host.done < q36_vk_host.n_workers) {
        pthread_cond_wait(&q36_vk_host.done_cv, &q36_vk_host.mu);
    }
    pthread_mutex_unlock(&q36_vk_host.mu);
    pthread_mutex_unlock(&q36_vk_host.submit_mu);
}

/* Hazard sets since the last pipeline barrier in the open batch.  A barrier
 * is emitted only when a dispatch touches a tensor written since then, or
 * writes one that was read (RAW/WAW/WAR); independent dispatches overlap on
 * the GPU instead of draining the pipeline ~1300 times per decoded token.
 * Weight-arena roots never enter the sets: they are uploaded from the host
 * before use and no shader writes them. */
enum { Q36_VK_HAZARD_CAP = 48 };
typedef struct {
    q36_gpu_tensor *root;
    VkDeviceSize begin, end;
} q36_vk_access;

static q36_vk_access q36_vk_hazard_written[Q36_VK_HAZARD_CAP];
static q36_vk_access q36_vk_hazard_read[Q36_VK_HAZARD_CAP];
static uint32_t q36_vk_hazard_written_n, q36_vk_hazard_read_n;
static bool q36_vk_hazard_all;

static bool q36_vk_hazard_in(const q36_vk_access *set, uint32_t n, q36_vk_access access) {
    for (uint32_t i=0;i<n;i++)
        if (set[i].root==access.root && set[i].begin<access.end && access.begin<set[i].end) return true;
    return false;
}

static void q36_vk_hazard_add(q36_vk_access *set, uint32_t *n, q36_vk_access access) {
    if (access.root->weight_only) return;
    for (uint32_t i=0;i<*n;i++) {
        if (set[i].root!=access.root || set[i].end<access.begin || access.end<set[i].begin) continue;
        if (access.begin<set[i].begin) set[i].begin=access.begin;
        if (access.end>set[i].end) set[i].end=access.end;
        return;
    }
    if (*n==Q36_VK_HAZARD_CAP) q36_vk_hazard_all=true;
    else set[(*n)++]=access;
}

static void q36_vk_hazard_reset(void) {
    q36_vk_hazard_written_n = 0;
    q36_vk_hazard_read_n = 0;
    q36_vk_hazard_all = false;
}

static void q36_vk_hazard_barrier(VkCommandBuffer cmd) {
    /* Clearing both sets releases prior writes to both kinds of consumer. */
    VkPipelineStageFlags stages = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT;
    VkMemoryBarrier barrier = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
        .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
        .dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT |
                         VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
    };
    vkCmdPipelineBarrier(cmd,stages,stages,0,1,&barrier,0,NULL,0,NULL);
    q36_vk_hazard_reset();
}

static const char *q36_vk_flush_reason = "submit_wait_other";
static __thread const char *q36_vk_tensor_contents_reason = "submit_wait_tensor_contents";

static int q36_vk_flush_reason_unlocked(const char *reason);
static void *q36_vk_tensor_contents_labeled(q36_gpu_tensor *tensor, const char *reason);
static int q36_vk_begin_batch_unlocked(VkCommandBuffer *cmd_out);

static uint64_t q36_round_up_u64(uint64_t n, uint64_t align) {
    return (n + align - 1u) & ~(align - 1u);
}

static bool q36_u64_mul_ok(uint64_t a, uint64_t b, uint64_t *out) {
    if (a != 0 && b > UINT64_MAX / a) return false;
    *out = a * b;
    return true;
}

static bool q36_gpu_tensor_range_ok(const q36_gpu_tensor *tensor, uint64_t offset, uint64_t bytes);
static const unsigned char *q36_gpu_weight_bytes(const void *model_map,
                                                  uint64_t model_size,
                                                  uint64_t weight_offset,
                                                  uint64_t bytes);
static q36_gpu_tensor *q36_vk_quantize_q8_k_alloc_tensor(const q36_gpu_tensor *x,
                                                         uint64_t in_dim,
                                                         uint64_t n_tok);
static int q36_vk_run_unlocked(
        const char                 *op,
        q36_vk_kernel              *kernel,
        const q36_gpu_tensor *const *bindings,
        const void                 *push,
        uint32_t                    push_bytes,
        uint32_t                    groups_x,
        uint32_t                    groups_y,
        uint32_t                    groups_z);

typedef struct {
    float d;
    int8_t qs[Q36_VK_QK_K];
    int16_t bsums[Q36_VK_QK_K / 16];
} q36_vk_block_q8_K_packed;

/* The dense FFN down projection consumes 17408 activations. */
enum { Q36_MAX_VK_Q8_BLOCKS = 17408 / Q36_VK_QK_K };

typedef struct {
    q36_vk_block_q8_K *dst;
    const float *x;
    uint64_t in_dim;
    uint64_t blocks;
} q36_vk_quantize_q8_k_ctx;

static void q36_vk_quantize_q8_k_rows(void *opaque, uint64_t row0, uint64_t row1) {
    q36_vk_quantize_q8_k_ctx *ctx = (q36_vk_quantize_q8_k_ctx *)opaque;
    q36_vk_block_q8_K_packed tmp[Q36_MAX_VK_Q8_BLOCKS];

    for (uint64_t t = row0; t < row1; t++) {
        q36_vk_block_q8_K *qt = ctx->dst + t * ctx->blocks;
        q36_quant_q8_k(ctx->x + t * ctx->in_dim, tmp, (int64_t)ctx->in_dim);
        for (uint64_t b = 0; b < ctx->blocks; b++) {
            qt[b].d = tmp[b].d;
            qt[b].dmin = 0.0f;
            memcpy(qt[b].qs, tmp[b].qs, sizeof(qt[b].qs));
            memcpy(qt[b].bsums, tmp[b].bsums, sizeof(qt[b].bsums));
        }
    }
}

static void q36_vk_quantize_q8_k_host(q36_vk_block_q8_K *dst,
                                      const float *x,
                                      uint64_t n_tok,
                                      uint64_t in_dim) {
    const uint64_t blocks = in_dim / Q36_VK_QK_K;
    q36_vk_quantize_q8_k_ctx ctx;

    if (blocks > Q36_MAX_VK_Q8_BLOCKS) abort();
    ctx.dst = dst;
    ctx.x = x;
    ctx.in_dim = in_dim;
    ctx.blocks = blocks;
    if (n_tok * in_dim >= 8192u) q36_gpu_parallel_for_rows(n_tok, 4, q36_vk_quantize_q8_k_rows, &ctx);
    else q36_vk_quantize_q8_k_rows(&ctx, 0, n_tok);
}

static void q36_vk_q5_scale_min(const uint8_t *src, uint32_t j, uint8_t *scale, uint8_t *mn) {
    const uint32_t s0 = src[j];
    if (j < 4u) {
        *scale = (uint8_t)(s0 & 63u);
        *mn = (uint8_t)(src[4u + j] & 63u);
    } else {
        const uint32_t sj4 = src[j + 4u];
        const uint32_t sjm4 = src[j - 4u];
        *scale = (uint8_t)((sj4 & 15u) | ((sjm4 >> 6) << 4));
        *mn = (uint8_t)((sj4 >> 4) | ((s0 >> 6) << 4));
    }
}

static uint64_t q36_vk_kquant_mmq_block_bytes(uint32_t type) {
    switch (type) {
    case Q36_VK_TENSOR_Q5_K: return sizeof(q36_vk_block_q5_Kx8);
    case Q36_VK_TENSOR_Q6_K: return sizeof(q36_vk_block_q6_Kx8);
    default: return 0;
    }
}

static bool q36_vk_use_mmq(void) {
    const char *env = getenv("Q36_VK_MMQ");
    return env && env[0] && env[0] != '0';
}

static bool q36_vk_use_mmq_fast(void) {
    const char *env = getenv("Q36_VK_MMQ_FAST");
    return env && env[0] && env[0] != '0';
}

static bool q36_vk_env_default_on(const char *name) {
    const char *env = getenv(name);
    return !env || !env[0] || env[0] != '0';
}

static bool q36_vk_have_subgroups(bool clustered) {
    return q36_vk.subgroup_size >= 32u && q36_vk.subgroup_arithmetic &&
           (!clustered || q36_vk.subgroup_clustered);
}

static bool q36_vk_use_gpu_attn_post(void) {
    return q36_vk_env_default_on("Q36_VK_GPU_ATTN_POST");
}

/* Prefill batches at or above this token count route routed-MoE work
 * through the GEMM kernels; below it the matvec path keeps
 * decode-identical numerics for chunk tails and speculative windows. */
static uint32_t q36_vk_moe_gemm_min(void) {
    const char *env = getenv("Q36_VK_MOE_GEMM_MIN");
    long v = env ? strtol(env, NULL, 10) : 0;
    return v > 0 ? (uint32_t)v : 128u;
}

static bool q36_vk_use_moe_down_sum_decode(void) {
    return q36_vk.have_storage16 && q36_vk_have_subgroups(false) &&
           q36_vk_env_default_on("Q36_VK_MOE_DOWN_SUM_DECODE");
}

/* Sampled once: the runtime skips the scores scratch allocation when the
 * fused attention path is on, so the choice must not change mid-process. */
static bool q36_vk_use_attn_qtile(void) {
    static int cached = -1;
    if (cached < 0) cached = q36_vk_env_default_on("Q36_VK_ATTN_QTILE") ? 1 : 0;
    return cached != 0 && q36_vk_have_subgroups(true);
}

static bool q36_vk_use_attn_qtile2(void) {
    return q36_vk_have_subgroups(true) && q36_vk_env_default_on("Q36_VK_ATTN_QTILE2");
}

static bool q36_vk_use_attn_fused(void) {
    static int cached = -1;
    if (cached < 0) cached = q36_vk_env_default_on("Q36_VK_ATTN_FUSED") ? 1 : 0;
    return cached != 0 && q36_vk_have_subgroups(true);
}

bool q36_gpu_attn_fused_enabled(void) {
    return q36_vk_use_attn_fused();
}

static bool q36_vk_use_gpu_rms(void) {
    return q36_vk_env_default_on("Q36_VK_GPU_RMS");
}

static bool q36_vk_use_add_rms(void) {
    return q36_vk_env_default_on("Q36_VK_ADD_RMS");
}

static bool q36_vk_use_gpu_recurrent(void) {
    return q36_vk_env_default_on("Q36_VK_GPU_RECURRENT");
}

static bool q36_vk_use_delta_fast_prefill(void) {
    return q36_vk_env_default_on("Q36_VK_DELTA_FAST_PREFILL");
}

static bool q36_vk_use_delta_col_prefill(void) {
    const char *env = getenv("Q36_VK_DELTA_COL_PREFILL");
    bool enabled = env && env[0] ? env[0] != '0' : !q36_vk.bc250;
    return q36_vk_have_subgroups(false) && q36_vk.subgroup_size_control &&
           enabled;
}

static bool q36_vk_use_delta_decode(void) {
    return q36_vk_env_default_on("Q36_VK_DELTA_DECODE");
}

static bool q36_vk_use_delta_reg(void) {
    return q36_vk.subgroup_clustered &&
           q36_vk_env_default_on("Q36_VK_DELTA_REG");
}

static bool q36_vk_use_attn_splitk(void) {
    return q36_vk_have_subgroups(true) && q36_vk_env_default_on("Q36_VK_ATTN_SPLITK");
}

static uint32_t q36_vk_kv_cache_row_bytes(uint32_t type, uint32_t n) {
    if (type == 0u) return n * (uint32_t)sizeof(uint16_t);
    if (type == 1u) return ((n + Q36_VK_QK8_0 - 1u) / Q36_VK_QK8_0) * 34u;
    if (type == 2u) return ((n + Q36_VK_QK8_0 - 1u) / Q36_VK_QK8_0) * 18u;
    return 0;
}

static bool q36_vk_use_f32_fast(void) {
    return q36_vk_have_subgroups(false) && q36_vk_env_default_on("Q36_VK_F32_FAST");
}

static bool q36_vk_use_gpu_ffn_tail(void) {
    return q36_vk_env_default_on("Q36_VK_GPU_FFN_TAIL");
}

static bool q36_vk_use_gpu_swiglu(void) {
    return q36_vk_env_default_on("Q36_VK_GPU_SWIGLU");
}

static bool q36_vk_use_moe_fast(void) {
    return q36_vk_have_subgroups(true) && q36_vk_env_default_on("Q36_VK_MOE_FAST");
}

static bool q36_vk_use_dense_iq3_fast(void) {
    return q36_vk.have_storage8 && q36_vk.have_int_dot &&
           q36_vk.subgroup_size == 64u &&
           q36_vk_have_subgroups(false) &&
           q36_vk_env_default_on("Q36_VK_DENSE_IQ3_FAST");
}

static bool q36_vk_use_moe_gate_up(void) {
    return q36_vk_env_default_on("Q36_VK_MOE_GATE_UP");
}

static bool q36_vk_use_router_fast_prefill(void) {
    const char *env = getenv("Q36_VK_ROUTER_FAST_PREFILL");
    return env && env[0] && env[0] != '0';
}

static bool q36_vk_use_q8_0_gpu(void) {
    return q36_vk_env_default_on("Q36_VK_Q8_0_GPU");
}

static bool q36_vk_use_q8_0_f32b(void) {
    return q36_vk.have_storage16 && q36_vk_have_subgroups(false) &&
           q36_vk_env_default_on("Q36_VK_Q8_0_F32B");
}

static int q36_vk_quantize_q8_k_dispatch(q36_vk_kernel *kernel,q36_gpu_tensor *q8,
                                         const q36_gpu_tensor *x,
                                         uint64_t in_dim,
                                         uint64_t n_tok) {
    uint64_t x_bytes = 0;
    uint64_t q8_bytes = 0;
    const uint64_t blocks = in_dim / Q36_VK_QK_K;

    if (in_dim == 0 || (in_dim % Q36_VK_QK_K) != 0) return 0;
    if (in_dim > UINT32_MAX || n_tok > UINT32_MAX || blocks > UINT32_MAX) return 0;
    if (!q36_u64_mul_ok(n_tok, in_dim, &x_bytes) ||
        !q36_u64_mul_ok(x_bytes, sizeof(float), &x_bytes)) {
        return 0;
    }
    if (!q36_u64_mul_ok(n_tok, blocks, &q8_bytes) ||
        !q36_u64_mul_ok(q8_bytes, sizeof(q36_vk_block_q8_K), &q8_bytes)) {
        return 0;
    }
    if (!q36_gpu_tensor_range_ok(x, 0, x_bytes) ||
        !q36_gpu_tensor_range_ok(q8, 0, q8_bytes)) {
        return 0;
    }

    struct {
        uint32_t in_dim;
        uint32_t blocks;
        uint32_t n_tok;
    } push = { (uint32_t)in_dim, (uint32_t)blocks, (uint32_t)n_tok };
    const q36_gpu_tensor *bindings[2] = { x, q8 };

    pthread_mutex_lock(&q36_vk_mu);
    int ok = q36_vk_run_unlocked("q8_k_quant",kernel,
                                 bindings,
                                 &push,
                                 sizeof(push),
                                 (uint32_t)blocks,
                                 (uint32_t)n_tok,
                                 1);
    pthread_mutex_unlock(&q36_vk_mu);
    return ok;
}

int q36_gpu_quantize_q8_k_tensor(q36_gpu_tensor *out,
                                 const q36_gpu_tensor *x,
                                 uint64_t in_dim,
                                 uint64_t n_tok) {
    uint64_t blocks = in_dim / Q36_VK_QK_K;
    uint64_t x_bytes = 0;
    uint64_t q8_count = 0;
    uint64_t q8_bytes = 0;

    if (in_dim == 0 || (in_dim % Q36_VK_QK_K) != 0 || n_tok == 0) return 0;
    if (!q36_u64_mul_ok(n_tok, in_dim, &x_bytes) ||
        !q36_u64_mul_ok(x_bytes, sizeof(float), &x_bytes) ||
        !q36_u64_mul_ok(n_tok, blocks, &q8_count) ||
        !q36_u64_mul_ok(q8_count, sizeof(q36_vk_block_q8_K), &q8_bytes)) {
        return 0;
    }
    if (!q36_gpu_tensor_range_ok(x, 0, x_bytes) || !q36_gpu_tensor_range_ok(out, 0, q8_bytes)) return 0;

    if (in_dim == 512u && n_tok == 8u && q36_vk_env_default_on("Q36_VK_Q8_K_MOE_GPU") &&
        q36_vk_quantize_q8_k_dispatch(&q36_vk.quantize_q8_k, out, x, in_dim, n_tok)) {
        return 1;
    }
    /* Decode/MTP-verify activations quantize on GPU too: the host quantizer
     * here was the largest remaining decode flush cause after GPU RMS. */
    if (n_tok <= 8u && q36_vk_env_default_on("Q36_VK_Q8_K_MOE_GPU") &&
        q36_vk_quantize_q8_k_dispatch(&q36_vk.quantize_q8_k, out, x, in_dim, n_tok)) {
        return 1;
    }
    if (n_tok > 8u && q36_vk_env_default_on("Q36_VK_Q8_GPU") &&
        q36_vk_quantize_q8_k_dispatch(&q36_vk.quantize_q8_k, out, x, in_dim, n_tok)) {
        return 1;
    }

    const float *x_host = q36_vk_tensor_contents_labeled((q36_gpu_tensor *)x, "submit_wait_q8k_quant_x");
    q36_vk_block_q8_K *q8_host = q36_vk_tensor_contents_labeled(out, "submit_wait_q8k_quant_out");
    if (!x_host || !q8_host) return 0;
    q36_vk_quantize_q8_k_host(q8_host, x_host, n_tok, in_dim);
    return 1;
}


static float q36_vk_sigmoid_stable(float x) {
    return 1.0f / (1.0f + expf(-x));
}




static q36_gpu_tensor *q36_gpu_tensor_root(const q36_gpu_tensor *tensor, uint64_t *offset) {
    if (!tensor) return NULL;
    if (!tensor->owner) {
        if (offset) *offset = tensor->offset;
        return (q36_gpu_tensor *)tensor;
    }
    uint64_t root_offset = 0;
    q36_gpu_tensor *root = q36_gpu_tensor_root(tensor->owner, &root_offset);
    if (offset) *offset = root_offset + tensor->offset;
    return root;
}

static bool q36_gpu_tensor_range_ok(const q36_gpu_tensor *tensor, uint64_t offset, uint64_t bytes) {
    return tensor && offset <= tensor->bytes && bytes <= tensor->bytes - offset;
}

static const unsigned char *q36_gpu_weight_bytes(const void *model_map,
                                                  uint64_t model_size,
                                                  uint64_t weight_offset,
                                                  uint64_t bytes) {
    const unsigned char *map = model_map ? (const unsigned char *)model_map :
                                           (const unsigned char *)q36_gpu_model_map;
    const uint64_t size = model_map ? model_size : q36_gpu_model_size;
    if (!map) return NULL;
    if (weight_offset > size || bytes > size - weight_offset) return NULL;
    return map + weight_offset;
}

static uint32_t q36_vk_find_memory_type(uint32_t bits, VkMemoryPropertyFlags want) {
    for (uint32_t i = 0; i < q36_vk.mem_props.memoryTypeCount; i++) {
        if ((bits & (1u << i)) == 0) continue;
        if ((q36_vk.mem_props.memoryTypes[i].propertyFlags & want) == want) return i;
    }
    return UINT32_MAX;
}

static uint32_t q36_vk_find_memory_type_avoiding(uint32_t bits,
                                                 VkMemoryPropertyFlags want,
                                                 VkMemoryPropertyFlags avoid) {
    for (uint32_t i = 0; i < q36_vk.mem_props.memoryTypeCount; i++) {
        if ((bits & (1u << i)) == 0) continue;
        VkMemoryPropertyFlags flags = q36_vk.mem_props.memoryTypes[i].propertyFlags;
        if ((flags & want) == want && (flags & avoid) == 0) return i;
    }
    return UINT32_MAX;
}

static uint64_t q36_vk_memory_total(void) {
    uint64_t total = 0;
    const bool uma = q36_vk.props.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU;

    for (uint32_t i = 0; i < q36_vk.mem_props.memoryHeapCount; i++) {
        VkMemoryHeap heap = q36_vk.mem_props.memoryHeaps[i];
        if (uma || (heap.flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT)) total += heap.size;
    }
    return total;
}

static void q36_vk_kernel_destroy(q36_vk_kernel *k) {
    if (!q36_vk.device || !k) return;
    if (k->pipeline) vkDestroyPipeline(q36_vk.device, k->pipeline, NULL);
    if (k->layout) vkDestroyPipelineLayout(q36_vk.device, k->layout, NULL);
    if (k->set_layout) vkDestroyDescriptorSetLayout(q36_vk.device, k->set_layout, NULL);
    if (k->shader) vkDestroyShaderModule(q36_vk.device, k->shader, NULL);
    k->pipeline = VK_NULL_HANDLE;
    k->layout = VK_NULL_HANDLE;
    k->set_layout = VK_NULL_HANDLE;
    k->shader = VK_NULL_HANDLE;
    k->ready = false;
}

static void *q36_read_file(const char *path, size_t *len_out) {
    char rooted[PATH_MAX];
    FILE *fp = NULL;
    if (path && path[0] != '/' && q36_vk.shader_root[0] &&
        snprintf(rooted, sizeof(rooted), "%s/%s",
                 q36_vk.shader_root, path) < (int)sizeof(rooted)) {
        fp = fopen(rooted, "rb");
    }
    if (!fp) fp = fopen(path, "rb");
    if (!fp) return NULL;
    if (fseek(fp, 0, SEEK_END) != 0) {
        fclose(fp);
        return NULL;
    }
    long len = ftell(fp);
    if (len <= 0 || (len & 3) != 0) {
        fclose(fp);
        return NULL;
    }
    rewind(fp);
    void *buf = malloc((size_t)len);
    if (!buf) {
        fclose(fp);
        return NULL;
    }
    if (fread(buf, 1, (size_t)len, fp) != (size_t)len) {
        free(buf);
        fclose(fp);
        return NULL;
    }
    fclose(fp);
    *len_out = (size_t)len;
    return buf;
}

static bool q36_vk_shader_has_capability(const char *path,uint32_t capability) {
    size_t size;
    uint32_t *code=q36_read_file(path,&size);
    if (!code) return false;
    bool found=false;
    /* Optional shader builds can substitute a portable SPIR-V module. */
    const uint32_t op_capability=(2u<<16)|17u;
    for (size_t i=5;i+1<size/4 && code[i]==op_capability;i+=2)
        if (code[i+1]==capability) { found=true; break; }
    free(code);
    return found;
}

static int q36_vk_kernel_init(q36_vk_kernel *k) {
    if (k->ready) return 1;
    if (k->bindings > 16 ||
        k->bindings > q36_vk.props.limits.maxPerStageDescriptorStorageBuffers ||
        k->bindings > q36_vk.props.limits.maxDescriptorSetStorageBuffers) return 0;

    size_t code_size = 0;
    void *code = q36_read_file(k->path, &code_size);
    if (!code) {
        fprintf(stderr, "q36: failed to read Vulkan shader %s\n", k->path);
        return 0;
    }

    VkShaderModuleCreateInfo smci = {
        .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
        .codeSize = code_size,
        .pCode = code,
    };
    VkResult rc = vkCreateShaderModule(q36_vk.device, &smci, NULL, &k->shader);
    free(code);
    if (rc != VK_SUCCESS) {
        fprintf(stderr, "q36: vkCreateShaderModule failed for %s (%d)\n", k->path, rc);
        return 0;
    }

    VkDescriptorSetLayoutBinding bindings[16];
    for (uint32_t i = 0; i < k->bindings; i++) {
        bindings[i] = (VkDescriptorSetLayoutBinding){
            .binding = i,
            .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
            .descriptorCount = 1,
            .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
        };
    }
    VkDescriptorSetLayoutCreateInfo dsci = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
        .flags = q36_vk.push_descriptors ? VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR : 0,
        .bindingCount = k->bindings,
        .pBindings = bindings,
    };
    rc = vkCreateDescriptorSetLayout(q36_vk.device, &dsci, NULL, &k->set_layout);
    if (rc != VK_SUCCESS) {
        fprintf(stderr, "q36: vkCreateDescriptorSetLayout failed for %s (%d)\n", k->path, rc);
        q36_vk_kernel_destroy(k);
        return 0;
    }

    VkPushConstantRange push = {
        .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
        .offset = 0,
        .size = k->push_bytes,
    };
    VkPipelineLayoutCreateInfo plci = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        .setLayoutCount = 1,
        .pSetLayouts = &k->set_layout,
        .pushConstantRangeCount = k->push_bytes ? 1u : 0u,
        .pPushConstantRanges = k->push_bytes ? &push : NULL,
    };
    rc = vkCreatePipelineLayout(q36_vk.device, &plci, NULL, &k->layout);
    if (rc != VK_SUCCESS) {
        fprintf(stderr, "q36: vkCreatePipelineLayout failed for %s (%d)\n", k->path, rc);
        q36_vk_kernel_destroy(k);
        return 0;
    }

    VkPipelineShaderStageCreateInfo stage = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
        .stage = VK_SHADER_STAGE_COMPUTE_BIT,
        .module = k->shader,
        .pName = "main",
    };
    bool ink_flash=k==&q36_vk.tensor_ops[Q36_VK_INK_Q8_Q4][42] ||
                   k==&q36_vk.tensor_ops[Q36_VK_INK_Q4_Q4][42];
    bool ink_wave64=ink_flash || k==&q36_vk.tensor_ops[Q36_VK_INK_Q8_Q4][43];
    VkPipelineShaderStageRequiredSubgroupSizeCreateInfo subgroup_size = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO,
        .requiredSubgroupSize = ink_wave64 ? 64u : 32u,
    };
    if (q36_vk.subgroup_size_control &&
        (ink_wave64 || (q36_vk.bc250 && (k==&q36_vk.qwen4_hc_up || k==&q36_vk.qwen4_hc_precise_up ||
                           strstr(k->path,"qwen4_hc_q8_up") || k==&q36_vk.qwen4_kv_span[0] || k==&q36_vk.qwen4_kv_span[1] ||
                           k==&q36_vk.qwen4_norm64 || k==&q36_vk.qwen4_shared_q8_pair[0] ||
                           k==&q36_vk.qwen4_shared_q8_pair[1] || k==&q36_vk.qwen4_q8_direct[1][1] ||
                           (k->tokens%64==14 && strstr(k->path,"qwen4_k_pair")) ||
                           (k->tokens>16 && strstr(k->path,"qwen4_router_proj")) || strstr(k->path,"quant_matvec") || strstr(k->path,"tensor_ops") ||
                           (k->tokens>=Q36_VK_QWEN4_IQ_PATHS && strstr(k->path,"qwen4_iq_tile")) ||
                           (k->tokens%64==40 && strstr(k->path,"quant_matmul_tile_half")) ||
                           (k->tokens%64==8 && strstr(k->path,"quant_matmul_tile_fma")) ||
                           k==&q36_vk.inkling_iq2_tile ||
                           (k->tokens%64>=12 && k->tokens%64<=14 &&
                            (strstr(k->path,"quant_matmul_tile") || strstr(k->path,"qwen4_k_tile_"))))) ||
         (strstr(k->path, "dense_") && strstr(k->path, "_mmq.spv")) ||
         strstr(k->path, "delta_net_cols.spv") ||
         strstr(k->path, "matmul_q8_0_mm_f16_wide.spv") ||
         strstr(k->path, "matmul_q8_0_mm_f16_wide128.spv") ||
         strstr(k->path, "moe_gate_up_gemm_bm128.spv") ||
         strstr(k->path, "moe_down_gemm_bm128.spv") ||
         strstr(k->path, "attn_prefill_qtile1_gqa8.spv") ||
         strstr(k->path, "add_rms_norm_q8_k.spv") ||
         strstr(k->path, "rms_norm_finish_q8_k.spv"))) {
        stage.pNext = &subgroup_size;
        stage.flags = VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT;
    }
    VkSpecializationMapEntry token_entry = {
        .constantID = 0, .offset = 0, .size = sizeof(k->tokens),
    };
    VkSpecializationInfo token_info = {
        .mapEntryCount = 1, .pMapEntries = &token_entry,
        .dataSize = sizeof(k->tokens), .pData = &k->tokens,
    };
    bool nc_select=k==&q36_vk.nc[NC_SELECT] &&
        q36_vk.props.limits.maxComputeWorkGroupInvocations>=1024 &&
        q36_vk.props.limits.maxComputeWorkGroupSize[0]>=1024;
    bool nc_heads=q36_vk.subgroup_size==64 &&
        (k==&q36_vk.nc[NC_INDEX] || k==&q36_vk.nc[NC_INDEX2] || k==&q36_vk.nc[NC_INDEX4] ||
         k==&q36_vk.nc[NC_INDEX8] || k==&q36_vk.nc[NC_SCORE]);
    uint32_t spec[2]={k->tokens,nc_select ? 1024u : ink_flash || nc_heads ? 64u : 256u};
    VkSpecializationMapEntry entries[2]={token_entry,{.constantID=1,.offset=4,.size=4}};
    if (q36_vk.bc250 && (nc_select || nc_heads || ink_flash || k==&q36_vk.tensor_ops[0][0] || k==&q36_vk.tensor_ops[0][7] ||
                        k==&q36_vk.tensor_ops[7][32] || k==&q36_vk.tensor_ops[0][28])) {
        token_info.mapEntryCount=2;
        token_info.pMapEntries=entries;
        token_info.dataSize=sizeof(spec);
        token_info.pData=spec;
        stage.pSpecializationInfo=&token_info;
    } else if (k->tokens) stage.pSpecializationInfo=&token_info;
    VkComputePipelineCreateInfo cpci = {
        .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
        .stage = stage,
        .layout = k->layout,
    };
    rc = vkCreateComputePipelines(q36_vk.device, VK_NULL_HANDLE, 1, &cpci, NULL, &k->pipeline);
    if (rc != VK_SUCCESS) {
        fprintf(stderr, "q36: vkCreateComputePipelines failed for %s (%d)\n", k->path, rc);
        q36_vk_kernel_destroy(k);
        return 0;
    }

    k->ready = true;
    return 1;
}

static q36_gpu_tensor *q36_vk_tensor_alloc_dl_unlocked(uint64_t bytes) {
    q36_gpu_tensor *tensor = calloc(1, sizeof(*tensor));
    if (!tensor) return NULL;
    tensor->bytes = bytes;
    tensor->alloc_bytes = bytes ? q36_round_up_u64(bytes, 4) : 4;

    VkBufferCreateInfo bci = {
        .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        .size = tensor->alloc_bytes,
        .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                 VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                 VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
    };
    if (vkCreateBuffer(q36_vk.device, &bci, NULL, &tensor->buffer) != VK_SUCCESS) {
        free(tensor);
        return NULL;
    }

    VkMemoryRequirements req;
    vkGetBufferMemoryRequirements(q36_vk.device, tensor->buffer, &req);
    tensor->private_charge = req.size;
    uint32_t mt = q36_vk_find_memory_type_avoiding(
            req.memoryTypeBits,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT);
    if (mt == UINT32_MAX) {
        vkDestroyBuffer(q36_vk.device, tensor->buffer, NULL);
        free(tensor);
        return NULL;
    }

    VkMemoryAllocateInfo mai = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .allocationSize = req.size,
        .memoryTypeIndex = mt,
    };
    if (vkAllocateMemory(q36_vk.device, &mai, NULL, &tensor->memory) != VK_SUCCESS) {
        vkDestroyBuffer(q36_vk.device, tensor->buffer, NULL);
        free(tensor);
        return NULL;
    }
    if (vkBindBufferMemory(q36_vk.device, tensor->buffer, tensor->memory, 0) != VK_SUCCESS) {
        vkFreeMemory(q36_vk.device, tensor->memory, NULL);
        vkDestroyBuffer(q36_vk.device, tensor->buffer, NULL);
        free(tensor);
        return NULL;
    }

    tensor->device_local = true;
    q36_gpu_live_bytes += bytes;
    if (q36_gpu_live_bytes > q36_gpu_peak_bytes) q36_gpu_peak_bytes = q36_gpu_live_bytes;
    return tensor;
}

/* UMA drivers may split the same RAM into host and device heaps. Keep
 * both the driver and the OS below their limits, counting free RAM once. */
static uint64_t q36_vk_available(void) {
    uint64_t room=q36_gpu_uma_available();
    if (q36_vk.memory_budget) {
        VkPhysicalDeviceMemoryBudgetPropertiesEXT budget={
            .sType=VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT};
        VkPhysicalDeviceMemoryProperties2 props={
            .sType=VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2,.pNext=&budget};
        vkGetPhysicalDeviceMemoryProperties2(q36_vk.physical,&props);
        uint64_t available=0;
        for (unsigned i=0;i<q36_vk.mem_props.memoryHeapCount;i++) {
            if (room==UINT64_MAX && !(q36_vk.mem_props.memoryHeaps[i].flags&VK_MEMORY_HEAP_DEVICE_LOCAL_BIT))
                continue;
            /* RADV can exceed a logical heap's share of the UMA budget.
             * The other heap already reflects that physical usage. */
            if (budget.heapBudget[i]>budget.heapUsage[i])
                available+=budget.heapBudget[i]-budget.heapUsage[i];
        }
        if (room>available) room=available;
    }
    if (room==UINT64_MAX) {
        uint64_t total=q36_vk_memory_total();
        room=total>q36_gpu_live_bytes ? total-q36_gpu_live_bytes : 0;
    }
    return room;
}

uint64_t q36_gpu_autotomy_available(void) {
    uint64_t room=q36_vk_available();
    return room>q36_vk.uma_reserve ? room-q36_vk.uma_reserve : 0;
}

uint64_t q36_gpu_autotomy_shortfall(uint64_t bytes) {
    uint64_t room=q36_vk_available();
    if (room<q36_vk.uma_reserve) return bytes+(q36_vk.uma_reserve-room);
    room-=q36_vk.uma_reserve;
    return bytes>room ? bytes-room : 0;
}

static bool q36_vk_have_room(uint64_t bytes) {
    /* A large upload can take tens of seconds. Another process may have
     * used the space we measured before the first block was staged. */
    if (q36_vk.check_uma && bytes>=(1u<<20)) {
        uint64_t room=q36_vk.uma_reserve ? q36_vk_available() : q36_gpu_uma_available();
        if (room<bytes || room-bytes<q36_vk.uma_reserve) {
            fprintf(stderr,"q36: Vulkan refusing %.1f MiB allocation, %.1f MiB available, "
                           "%.0f MiB reserved\n",bytes/1048576.,room/1048576.,q36_vk.uma_reserve/1048576.);
            return false;
        }
    }
    return true;
}

static q36_gpu_tensor *q36_vk_tensor_alloc_kind_unlocked(uint64_t bytes, bool device_pref,
                                                         bool clear) {
    if (!q36_vk_have_room(bytes)) return NULL;
    q36_gpu_tensor *tensor = calloc(1, sizeof(*tensor));
    if (!tensor) return NULL;
    tensor->bytes = bytes;
    tensor->alloc_bytes = bytes ? q36_round_up_u64(bytes, 4) : 4;

    VkBufferCreateInfo bci = {
        .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        .size = tensor->alloc_bytes,
        .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
    };
    if (vkCreateBuffer(q36_vk.device, &bci, NULL, &tensor->buffer) != VK_SUCCESS) {
        free(tensor);
        return NULL;
    }

    VkMemoryRequirements req;
    vkGetBufferMemoryRequirements(q36_vk.device, tensor->buffer, &req);
    /* Prefer cached (snooped) host-visible memory: on the BC-250 the
     * write-combined GTT type is not reliably coherent for device writes
     * followed by host reads, and every host op reads GPU output.
     * Weights are the exception (device_pref): written once by memcpy and
     * only ever read by shaders, so they go to the device-local heap, which
     * is several times larger than the host-cached one and must hold the
     * routed expert banks. */
    uint32_t mt = UINT32_MAX;
    /* On the BC-250 the display and the driver need the small VRAM
     * carveout. Keep elastic allocations in host-cached unified RAM. */
    if (device_pref && !(q36_vk.bc250 && q36_vk.uma_reserve)) {
        mt = q36_vk_find_memory_type(req.memoryTypeBits,
                                     VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT |
                                     VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                     VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        tensor->device_local = mt != UINT32_MAX;
    }
    if (mt == UINT32_MAX) {
        mt = q36_vk_find_memory_type(req.memoryTypeBits,
                                     VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                     VK_MEMORY_PROPERTY_HOST_COHERENT_BIT |
                                     VK_MEMORY_PROPERTY_HOST_CACHED_BIT);
    }
    if (mt == UINT32_MAX) {
        mt = q36_vk_find_memory_type(req.memoryTypeBits,
                                     VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                     VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    }
    if (mt == UINT32_MAX) {
        vkDestroyBuffer(q36_vk.device, tensor->buffer, NULL);
        free(tensor);
        return NULL;
    }
    VkMemoryAllocateInfo mai = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .allocationSize = req.size,
        .memoryTypeIndex = mt,
    };
    if (vkAllocateMemory(q36_vk.device, &mai, NULL, &tensor->memory) != VK_SUCCESS) {
        vkDestroyBuffer(q36_vk.device, tensor->buffer, NULL);
        free(tensor);
        return NULL;
    }
    if (vkBindBufferMemory(q36_vk.device, tensor->buffer, tensor->memory, 0) != VK_SUCCESS ||
        vkMapMemory(q36_vk.device, tensor->memory, 0, req.size, 0, (void **)&tensor->data) != VK_SUCCESS)
    {
        vkFreeMemory(q36_vk.device, tensor->memory, NULL);
        vkDestroyBuffer(q36_vk.device, tensor->buffer, NULL);
        free(tensor);
        return NULL;
    }
    if (clear) memset(tensor->data, 0, (size_t)tensor->alloc_bytes);

    q36_gpu_live_bytes += bytes;
    if (q36_gpu_live_bytes > q36_gpu_peak_bytes) q36_gpu_peak_bytes = q36_gpu_live_bytes;
    return tensor;
}

static void q36_vk_tensor_free_unlocked(q36_gpu_tensor *tensor);
static void q36_vk_b16_ring_destroy_unlocked(void);

static q36_gpu_tensor *q36_vk_tensor_alloc_scratch_unlocked(uint64_t bytes) {
    const uint64_t alloc_bytes = bytes ? q36_round_up_u64(bytes, 4) : 4;
    for (uint32_t i = 0; i < q36_vk_private_pool_n; i++) {
        q36_gpu_tensor *tensor = q36_vk_private_pool[i];
        if (tensor->alloc_bytes != alloc_bytes) continue;
        q36_vk_private_pool[i] = q36_vk_private_pool[--q36_vk_private_pool_n];
        tensor->bytes = bytes;
        q36_gpu_live_bytes += bytes;
        if (q36_gpu_live_bytes > q36_gpu_peak_bytes) q36_gpu_peak_bytes = q36_gpu_live_bytes;
        return tensor;
    }
    if (q36_vk.uma_reserve && !q36_vk_have_room(bytes)) return NULL;
    if (q36_vk_private_bytes <= Q36_VK_PRIVATE_LIMIT &&
        alloc_bytes <= Q36_VK_PRIVATE_LIMIT - q36_vk_private_bytes) {
        q36_gpu_tensor *tensor = q36_vk_tensor_alloc_dl_unlocked(bytes);
        if (tensor && tensor->private_charge <=
                      Q36_VK_PRIVATE_LIMIT - q36_vk_private_bytes) {
            tensor->private_scratch = true;
            q36_vk_private_bytes += tensor->private_charge;
            if (q36_vk_private_bytes > q36_vk_private_peak)
                q36_vk_private_peak = q36_vk_private_bytes;
            return tensor;
        }
        q36_vk_tensor_free_unlocked(tensor);
    }
    return q36_vk_tensor_alloc_kind_unlocked(bytes, false, true);
}

static void q36_vk_tensor_free_unlocked(q36_gpu_tensor *tensor) {
    if (!tensor) return;
    if (!tensor->owner) {
        q36_gpu_live_bytes -= tensor->bytes;
        if (tensor->private_scratch) q36_vk_private_bytes -= tensor->private_charge;
        if (tensor->data) vkUnmapMemory(q36_vk.device, tensor->memory);
        if (tensor->memory) vkFreeMemory(q36_vk.device, tensor->memory, NULL);
        if (tensor->buffer) vkDestroyBuffer(q36_vk.device, tensor->buffer, NULL);
        while (tensor->pages) {
            q36_vk_page *p=tensor->pages;
            tensor->pages=p->next;
            vkUnmapMemory(q36_vk.device,p->memory);
            vkFreeMemory(q36_vk.device,p->memory,NULL);
            free(p);
        }
    }
    free(tensor);
}

/* Pool-or-free for a tensor with no pending GPU references. A full pool
 * evicts round-robin instead of rejecting: otherwise a prefill chunk fills
 * every slot with chunk-sized scratch and decode-sized buffers can never
 * enter, turning each decode step into fresh vkAllocateMemory calls. */
static uint32_t q36_vk_pool_rr;
static uint32_t q36_vk_private_pool_rr;
static void q36_vk_tensor_retire_unlocked(q36_gpu_tensor *tensor) {
    if (!tensor->owner && tensor->private_scratch) {
        q36_gpu_live_bytes -= tensor->bytes;
        tensor->bytes = 0;
        if (q36_vk_private_pool_n < Q36_VK_PRIVATE_POOL_CAP) {
            q36_vk_private_pool[q36_vk_private_pool_n++] = tensor;
        } else {
            uint32_t i;
            for (i = 0; i < Q36_VK_PRIVATE_POOL_CAP; i++) {
                uint32_t slot = (q36_vk_private_pool_rr + i) % Q36_VK_PRIVATE_POOL_CAP;
                if (q36_vk_private_pool[slot]->last_use_seq > q36_vk_completed_seq) continue;
                q36_vk_tensor_free_unlocked(q36_vk_private_pool[slot]);
                q36_vk_private_pool[slot] = tensor;
                q36_vk_private_pool_rr = (slot + 1u) % Q36_VK_PRIVATE_POOL_CAP;
                break;
            }
            if (i == Q36_VK_PRIVATE_POOL_CAP) q36_vk_tensor_free_unlocked(tensor);
        }
    } else if (!tensor->owner && !tensor->device_local && tensor->data &&
        tensor->alloc_bytes <= Q36_VK_POOL_MAX_BYTES) {
        q36_gpu_live_bytes -= tensor->bytes;
        if (q36_vk_pool_n < Q36_VK_POOL_CAP) {
            q36_vk_pool[q36_vk_pool_n++] = tensor;
        } else {
            /* Pooled entries already left the live-byte count at retire. */
            q36_vk_pool[q36_vk_pool_rr]->bytes = 0;
            q36_vk_tensor_free_unlocked(q36_vk_pool[q36_vk_pool_rr]);
            q36_vk_pool[q36_vk_pool_rr] = tensor;
            q36_vk_pool_rr = (q36_vk_pool_rr + 1u) % Q36_VK_POOL_CAP;
        }
    } else {
        q36_vk_tensor_free_unlocked(tensor);
    }
}

/* Retire now if the tensor's last GPU reference has completed, else park
 * it on the retired queue for the next sweep. */
static void q36_vk_tensor_release_unlocked(q36_gpu_tensor *tensor) {
    if (!tensor) return;
    /* MoE scratch can be reused by later commands on this
     * queue. Keep its root and last-use sequence: hazard tracking orders the
     * next write, and a pending allocation must never be evicted or freed.
     * Dense panels retain separate allocations so projections can overlap. */
    if (!q36_gpu_dense_model && !tensor->owner && tensor->private_scratch &&
        q36_vk_private_pool_n < Q36_VK_PRIVATE_POOL_CAP) {
        q36_gpu_live_bytes -= tensor->bytes;
        tensor->bytes = 0;
        q36_vk_private_pool[q36_vk_private_pool_n++] = tensor;
        return;
    }
    if (tensor->last_use_seq > q36_vk_completed_seq) {
        if (q36_vk_retired_n == Q36_VK_RETIRE_CAP) q36_vk_flush_reason_unlocked("submit_wait_retire_cap");
        if (tensor->last_use_seq > q36_vk_completed_seq) {
            q36_vk_retired[q36_vk_retired_n++] = tensor;
            return;
        }
    }
    q36_vk_tensor_retire_unlocked(tensor);
}

static void q36_vk_stream_cache_release_unlocked(bool keep_config) {
    bool enabled = q36_vk_stream.enabled;
    uint32_t budget = q36_vk_stream.budget;
    uint32_t full_layers = q36_vk_stream.full_layers;
    uint32_t runtime_cap = q36_vk_stream.runtime_cap;
    uint32_t allocation_failures = q36_vk_stream.allocation_failures;
    uint64_t expert_bytes = q36_vk_stream.configured_expert_bytes;
    uint64_t padded[3];
    memcpy(padded,q36_vk_stream.padded,sizeof(padded));

    for (unsigned i=0;i<3;i++) {
        q36_vk_tensor_free_unlocked(q36_vk_stream.scratch[i]);
        for (unsigned j=0;j<Q36_VK_STREAM_MAX_LAYERS;j++)
            q36_vk_tensor_free_unlocked(q36_vk_stream.bank[j][i]);
    }
    q36_vk_tensor_free_unlocked(q36_vk_stream.trace);
    q36_vk_tensor_free_unlocked(q36_vk_stream.gate);
    q36_vk_tensor_free_unlocked(q36_vk_stream.up);
    q36_vk_tensor_free_unlocked(q36_vk_stream.down);
    q36_vk_tensor_free_unlocked(q36_vk_stream.gate_scales);
    q36_vk_tensor_free_unlocked(q36_vk_stream.up_scales);
    q36_vk_tensor_free_unlocked(q36_vk_stream.down_scales);
    if (q36_vk_stream.chunks) {
        for (uint32_t slot=0;slot<q36_vk_stream.cap;slot+=Q36_VK_STREAM_CHUNK_SLOTS)
            q36_vk_tensor_free_unlocked(q36_vk_stream.chunks[slot/Q36_VK_STREAM_CHUNK_SLOTS]);
        free(q36_vk_stream.chunks);
    }
    free(q36_vk_stream.entry);
    memset(&q36_vk_stream, 0, sizeof(q36_vk_stream));
    if (keep_config) {
        q36_vk_stream.enabled = enabled;
        q36_vk_stream.budget = budget;
        q36_vk_stream.full_layers = full_layers;
        q36_vk_stream.runtime_cap = runtime_cap;
        q36_vk_stream.allocation_failures = allocation_failures;
        q36_vk_stream.configured_expert_bytes = expert_bytes;
        memcpy(q36_vk_stream.padded,padded,sizeof(padded));
    }
}

static bool q36_vk_stream_copy_model_range(const void *model_map,
                                           uint64_t model_size,
                                           uint64_t offset,
                                           void *dst,
                                           uint64_t bytes) {
    if (bytes == 0) return true;
    if (!dst || bytes > (uint64_t)SIZE_MAX) return false;
    if (q36_gpu_model_fd >= 0) {
        uint64_t done = 0;
        while (done < bytes) {
            size_t n = (size_t)(bytes - done);
            if (n > (size_t)(256u << 20)) n = (size_t)(256u << 20);
            ssize_t got = pread(q36_gpu_model_fd,
                                (unsigned char *)dst + done,
                                n,
                                (off_t)(offset + done));
            if (got < 0 && errno == EINTR) continue;
            if (got <= 0) break;
            done += (uint64_t)got;
        }
        if (done == bytes) return true;
    }

    const unsigned char *src = q36_gpu_weight_bytes(model_map, model_size, offset, bytes);
    if (!src) return false;
    memcpy(dst, src, (size_t)bytes);
    return true;
}

/* Submit the open batch, wait for it, then settle everything that was
 * deferred while it was recording: retired tensors and the descriptor
 * pool (all its sets belong to the finished batch). */
/* Command-buffer ring: the batch cap submits eagerly WITHOUT waiting, so
 * the GPU chews on earlier work while the host records ahead; only a host
 * read waits for everything. Hazard sets survive eager submits because the
 * pending work still executes in submission order. */
enum { Q36_VK_CB_RING = 4 };
typedef struct {
    VkCommandBuffer cb;
    VkFence fence;
    VkDescriptorPool pool;
    bool pending;
    uint64_t seq;
} q36_vk_cb_slot;
static q36_vk_cb_slot q36_vk_ring[Q36_VK_CB_RING];
static uint32_t q36_vk_ring_cur;

static int q36_vk_slot_wait_unlocked(q36_vk_cb_slot *s) {
    VkResult rc = VK_SUCCESS;
    if (!s->pending) return 1;
    /* Decode batches finish in tens of microseconds; spinning on the fence
     * status dodges the syscall + thread wakeup of a blocking wait. */
    for (uint32_t spin = 0; spin < 4096; spin++) {
        rc = vkGetFenceStatus(q36_vk.device, s->fence);
        if (rc != VK_NOT_READY) break;
    }
    if (rc == VK_NOT_READY) rc = vkWaitForFences(q36_vk.device, 1, &s->fence, VK_TRUE, UINT64_MAX);
    vkResetFences(q36_vk.device, 1, &s->fence);
    if (s->pool) vkResetDescriptorPool(q36_vk.device, s->pool, 0);
    s->pending = false;
    if (rc == VK_SUCCESS && s->seq > q36_vk_completed_seq) q36_vk_completed_seq = s->seq;
    return rc == VK_SUCCESS;
}

static int q36_vk_submit_current_unlocked(bool host_read) {
    q36_vk_cb_slot *s = &q36_vk_ring[q36_vk_ring_cur];
    if (!q36_vk_batch_recording) return 1;
    if (host_read) {
        /* Host ops read these buffers right after the fence.  The fence's
         * implicit host visibility is not reliable on the BC-250's RADV
         * (intermittent stale reads), so flush shader writes to host
         * explicitly. */
        VkMemoryBarrier host_barrier = {
            .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
            .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
            .dstAccessMask = VK_ACCESS_HOST_READ_BIT,
        };
        vkCmdPipelineBarrier(q36_vk.command_buffer,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                             VK_PIPELINE_STAGE_HOST_BIT,
                             0, 1, &host_barrier, 0, NULL, 0, NULL);
    }
    if (vkEndCommandBuffer(q36_vk.command_buffer) != VK_SUCCESS) return 0;
    {
        VkSubmitInfo si = {
            .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
            .commandBufferCount = 1,
            .pCommandBuffers = &q36_vk.command_buffer,
        };
        if (vkQueueSubmit(q36_vk.queue, 1, &si, s->fence) != VK_SUCCESS) return 0;
    }
    s->pending = true;
    s->seq = ++q36_vk_submit_seq;
    q36_vk_batch_recording = false;
    q36_vk_batch_count = 0;
    return 1;
}

static void q36_vk_ring_activate_unlocked(uint32_t idx) {
    q36_vk_ring_cur = idx;
    q36_vk.command_buffer = q36_vk_ring[idx].cb;
    q36_vk.fence = q36_vk_ring[idx].fence;
    q36_vk.descriptor_pool = q36_vk_ring[idx].pool;
}

/* Retire every parked tensor whose last GPU reference has completed.
 * Runs on each eager-submit fence wait so scratch memory drains as the
 * ring advances instead of piling up until the next full flush. */
static void q36_vk_retired_sweep_unlocked(void) {
    uint32_t kept = 0;
    for (uint32_t i = 0; i < q36_vk_retired_n; i++) {
        q36_gpu_tensor *t = q36_vk_retired[i];
        if (t->last_use_seq > q36_vk_completed_seq) q36_vk_retired[kept++] = t;
        else q36_vk_tensor_retire_unlocked(t);
    }
    q36_vk_retired_n = kept;
}

static int q36_vk_submit_eager_unlocked(bool host_read) {
    uint64_t t0 = q36_vk_now_ns();
    int ok = q36_vk_submit_current_unlocked(host_read);
    if (ok) {
        uint32_t next = (q36_vk_ring_cur + 1u) % Q36_VK_CB_RING;
        ok = q36_vk_slot_wait_unlocked(&q36_vk_ring[next]);
        q36_vk_ring_activate_unlocked(next);
        q36_vk_retired_sweep_unlocked();
    }
    q36_vk_prof_op_add("submit_eager", 0, 1, 0, 0, q36_vk_now_ns() - t0, 0, 0);
    return ok;
}

static int q36_vk_flush_unlocked(void) {
    bool had_work = q36_vk_batch_recording;
    int ok = q36_vk_submit_current_unlocked(true);
    uint64_t t0 = q36_vk_now_ns();
    for (uint32_t i = 0; i < Q36_VK_CB_RING; i++) {
        had_work = had_work || q36_vk_ring[i].pending;
        if (!q36_vk_slot_wait_unlocked(&q36_vk_ring[i])) ok = 0;
    }
    if (had_work) {
        q36_vk_prof_flushes++;
        {
            uint64_t submit_ns = q36_vk_now_ns() - t0;
            q36_vk_prof_submit_ns += submit_ns;
            q36_vk_prof_op_add(q36_vk_flush_reason, 0, 1, 0, 0, submit_ns, 0, 0);
        }
        if (ok) q36_vk_prof_kernel_collect_unlocked();
        q36_vk_prof_query_count = 0;
        q36_vk_hazard_reset();
    }
    q36_vk_retired_sweep_unlocked();
    return ok;
}

static int q36_vk_begin_batch_unlocked(VkCommandBuffer *cmd_out) {
    q36_vk_cb_slot *slot = &q36_vk_ring[q36_vk_ring_cur];
    if (!slot->cb) {
        VkCommandBufferAllocateInfo cai = {
            .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
            .commandPool = q36_vk.command_pool,
            .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
            .commandBufferCount = 1,
        };
        if (vkAllocateCommandBuffers(q36_vk.device, &cai, &slot->cb) != VK_SUCCESS) return 0;
    }
    if (!slot->fence) {
        VkFenceCreateInfo fci = { .sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO };
        if (vkCreateFence(q36_vk.device, &fci, NULL, &slot->fence) != VK_SUCCESS) return 0;
    }
    q36_vk.command_buffer = slot->cb;
    q36_vk.fence = slot->fence;
    if (!q36_vk_batch_recording) {
        VkCommandBufferBeginInfo bi = {
            .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
            .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
        };
        if (vkBeginCommandBuffer(q36_vk.command_buffer, &bi) != VK_SUCCESS) return 0;
        q36_vk_batch_recording = true;
    }
    if (cmd_out) *cmd_out = q36_vk.command_buffer;
    return 1;
}

static int q36_vk_flush_reason_unlocked(const char *reason) {
    const char *prev = q36_vk_flush_reason;
    q36_vk_flush_reason = reason ? reason : "submit_wait_other";
    int ok = q36_vk_flush_unlocked();
    q36_vk_flush_reason = prev;
    return ok;
}

/* Keep ownership in the list, without scanning it on every projection. */
static uint32_t q36_vk_weight_bucket(const void *source, uint64_t bytes) {
    uint64_t h=(uint64_t)(uintptr_t)source ^ bytes*0x9e3779b97f4a7c15ull;
    h^=h>>33; h*=0xff51afd7ed558ccdull; h^=h>>33;
    return (uint32_t)h&(Q36_VK_WEIGHT_BUCKETS-1);
}

static q36_vk_weight *q36_vk_weight_find_unlocked(const void *source, uint64_t bytes) {
    if (q36_vk_stream.scratch[0]) {
        for (unsigned i=0;i<3;i++) {
            q36_vk_weight *w=q36_vk_stream.stage+i;
            if (w->source==source && w->bytes==bytes) return w;
        }
    }
    for (q36_vk_weight *w=q36_vk.weight_buckets[q36_vk_weight_bucket(source,bytes)]; w; w=w->hash_next)
        if (w->source==source && w->bytes==bytes) return w;
    return NULL;
}

static void q36_vk_weight_insert_unlocked(q36_vk_weight *w) {
    uint32_t bucket=q36_vk_weight_bucket(w->source,w->bytes);
    w->hash_next=q36_vk.weight_buckets[bucket];
    q36_vk.weight_buckets[bucket]=w;
    w->next=q36_vk.weights;
    q36_vk.weights=w;
}

static void q36_vk_weight_cache_free_unlocked(void) {
    q36_vk_weight *w = q36_vk.weights;
    q36_vk_packed_weight *pw = q36_vk.packed_weights;
    q36_vk_arena_block *b = q36_vk.arena;
    q36_vk_stream_cache_release_unlocked(true);
    while (w) {
        q36_vk_weight *next = w->next;
        q36_vk_tensor_free_unlocked(w->tensor);
        free(w);
        w = next;
    }
    q36_vk.weights = NULL;
    memset(q36_vk.weight_buckets,0,sizeof(q36_vk.weight_buckets));
    while (pw) {
        q36_vk_packed_weight *next = pw->next;
        q36_vk_tensor_free_unlocked(pw->tensor);
        free(pw);
        pw = next;
    }
    q36_vk.packed_weights = NULL;
    while (b) {
        q36_vk_arena_block *next = b->next;
        q36_vk_tensor_free_unlocked(b->base);
        free(b);
        b = next;
    }
    q36_vk.arena = NULL;
    q36_vk.arena_plan = NULL;
    free(q36_vk.arena_plan_sizes);
    q36_vk.arena_plan_sizes = NULL;
    q36_vk.arena_plan_count = 0;
    q36_vk.arena_plan_next = 0;
}

/* Suballocate weight bytes from the arena; new blocks prefer the
 * device-local heap and fall back to host-cached memory when it is full,
 * like the old per-weight allocations did.  256-byte alignment satisfies
 * any minStorageBufferOffsetAlignment the spec allows. */
enum { Q36_VK_ARENA_BLOCK_BYTES = 512u << 20 };

static bool q36_vk_arena_plan_unlocked(const uint64_t *sizes, uint32_t count) {
    /* The BC-250 shares its heap with the host. Smaller allocations
     * spread reclaim over the upload. A large tensor stays contiguous. */
    const uint64_t cap = q36_vk.bc250 ? 64ull << 20 : 2ull << 30;
    uint64_t *blocks = calloc(count ? count : 1u, sizeof(*blocks));
    uint32_t nblocks = 0;
    uint64_t used = 0;

    if (!blocks) return false;
    for (uint32_t i = 0; i < count; i++) {
        uint64_t need = q36_round_up_u64(sizes[i] ? sizes[i] : 4u, 256u);
        if (used && (need > cap || used > cap - need)) {
            blocks[nblocks++] = used;
            used = 0;
        }
        if (need > cap) blocks[nblocks++] = need;
        else used += need;
    }
    if (used) blocks[nblocks++] = used;

    q36_vk.arena_plan_sizes = blocks;
    q36_vk.arena_plan_count = nblocks;
    q36_vk.arena_plan_next = 0;
    return true;
}

static q36_gpu_tensor *q36_vk_arena_alloc_unlocked(uint64_t bytes) {
    const uint64_t need = q36_round_up_u64(bytes ? bytes : 4, 256);
    q36_vk_arena_block *block = NULL;
    uint64_t best_left = UINT64_MAX;
    while (q36_vk.arena_plan &&
           q36_vk.arena_plan->base->alloc_bytes - q36_vk.arena_plan->used < need) {
        q36_vk.arena_plan = NULL;
    }
    if (!q36_vk.arena_plan && q36_vk.arena_plan_next < q36_vk.arena_plan_count) {
        uint64_t block_bytes = q36_vk.arena_plan_sizes[q36_vk.arena_plan_next++];
        q36_gpu_tensor *base = q36_vk_tensor_alloc_kind_unlocked(block_bytes, true, false);
        q36_vk_arena_block *planned = base ? calloc(1, sizeof(*planned)) : NULL;
        if (planned) {
            base->weight_only = true;
            planned->base = base;
            planned->next = q36_vk.arena;
            q36_vk.arena = planned;
            q36_vk.arena_plan = planned;
        } else {
            q36_vk_tensor_free_unlocked(base);
            if (q36_vk.check_uma) return NULL;
            free(q36_vk.arena_plan_sizes);
            q36_vk.arena_plan_sizes = NULL;
            q36_vk.arena_plan_count = 0;
            q36_vk.arena_plan_next = 0;
        }
    }
    if (q36_vk.arena_plan) block = q36_vk.arena_plan;
    if (!block) {
        for (q36_vk_arena_block *b = q36_vk.arena; b; b = b->next) {
            uint64_t free_bytes = b->base->alloc_bytes - b->used;
            if (free_bytes >= need && free_bytes - need < best_left) {
                block = b;
                best_left = free_bytes - need;
            }
        }
    }
    if (!block) {
        uint64_t block_bytes = need > Q36_VK_ARENA_BLOCK_BYTES ? need : Q36_VK_ARENA_BLOCK_BYTES;
        q36_gpu_tensor *base = q36_vk_tensor_alloc_kind_unlocked(block_bytes, true, false);
        if (!base && block_bytes > need) base = q36_vk_tensor_alloc_kind_unlocked(need, true, false);
        if (!base) base = q36_vk_tensor_alloc_kind_unlocked(need, false, false);
        if (!base) return NULL;
        block = calloc(1, sizeof(*block));
        if (!block) {
            q36_vk_tensor_free_unlocked(base);
            return NULL;
        }
        base->weight_only = true;
        block->base = base;
        block->next = q36_vk.arena;
        q36_vk.arena = block;
    }
    {
        q36_gpu_tensor *view = q36_gpu_tensor_view(block->base, block->used, bytes);
        if (view) block->used += need;
        return view;
    }
}

/* Writes into the host-visible weight arena go to write-combined memory and
 * top out well below the SSD on a single thread, so bulk staging (prewarm)
 * splits the copy across the host pool.  Inference-time lazy staging keeps
 * the plain memcpy: it runs under q36_vk_mu in paths where the pool may be
 * busy with host compute. */
static bool q36_vk_weight_copy_parallel = false;

typedef struct {
    unsigned char *dst;
    const unsigned char *src;
    uint64_t bytes;
} q36_vk_weight_copy_ctx;

static void q36_vk_weight_copy_rows(void *ctx, uint64_t row0, uint64_t row1) {
    const q36_vk_weight_copy_ctx *c = ctx;
    uint64_t off0 = row0 << 20, off1 = row1 << 20;
    if (off1 > c->bytes) off1 = c->bytes;
    if (off0 < off1) memcpy(c->dst + off0, c->src + off0, (size_t)(off1 - off0));
}

typedef struct {
    uint32_t *dst;
    const uint8_t *src;
    uint32_t blocks, type;
    bool compact;
} q36_vk_ink_pack;

static uint32_t q36_vk_read32(const uint8_t *p) {
    uint32_t v;
    memcpy(&v,p,4);
    return v;
}

static unsigned q36_vk_ink_block_bytes(unsigned type) {
    switch (type) {
    case 0: return 256;
    case 8: return 34;
    case 12: return 144;
    case 13: return 176;
    case 14: return 210;
    case 16: return 66;
    case 17: return 74;
    case 18: return 98;
    case 19: return 50;
    case 20: return 18;
    case 21: return 110;
    case 22: return 82;
    case 23: return 136;
    case 40: return 36;
    default: return 0;
    }
}

static uint32_t q36_vk_ink_nibbles(uint32_t v) {
    v&=0x0f0f0f0fu;
    return (v&15)|((v>>4)&240)|((v>>8)&3840)|((v>>12)&61440);
}

static void q36_vk_ink_pack_iq(uint32_t *dst,const uint8_t *w,unsigned r,unsigned type,unsigned bytes) {
    memcpy((uint8_t *)(dst+2*bytes-4)+2*r,w,2);
    if (type==19 || type==21) {
        for (unsigned g=0;g<8;g++) {
            if (type==19) {
                uint32_t *q=dst+12*g;
                q[r]=q36_vk_read32(w+2+4*g);
                memcpy((uint8_t *)(q+8)+2*r,w+34+2*g,2);
            } else {
                uint32_t *q=dst+27*g;
                memcpy(q+2*r,w+2+8*g,8);
                q[16+r]=q36_vk_read32(w+74+4*g);
                ((uint8_t *)(q+24))[r]=w[66+g];
                uint32_t sc=((w[106+g/2]>>(4*(g%2)))&15u)<<(4*r);
                q[26]=r ? q[26]|sc : sc;
            }
        }
        return;
    }
    /* Pack the eight groups of a lane together. A decode wave reads one
     * plane at a time and exchanges the shared sign and scale words. */
    if (type==18 || type==22) {
        uint32_t lo[8]={0}, hi[8]={0}, ctl[8]={0};
        for (unsigned g=0;g<8;g++) {
            unsigned shift=8*(g%4);
            if (type==18) {
                uint32_t control=q36_vk_read32(w+66+4*g);
                for (unsigned j=0;j<8;j++)
                    (g<4 ? lo : hi)[j]|=(uint32_t)w[2+8*g+j]<<shift;
                for (unsigned j=0;j<4;j++)
                    ctl[2*j+g/4]|=((control>>(7*j))&127u)<<(7*(g%4));
                ctl[g]|=control&0xf0000000u;
            } else {
                for (unsigned j=0;j<4;j++) {
                    lo[2*j+g/4]|=(uint32_t)w[2+4*g+j]<<shift;
                    hi[2*j+g/4]|=(uint32_t)w[34+4*g+j]<<shift;
                }
                ctl[g/2]|=((uint32_t)w[66+g]|((uint32_t)w[74+g]<<8))<<(16*(g%2));
            }
        }
        memcpy(dst+8*r,lo,32);
        memcpy(dst+64+8*r,hi,32);
        unsigned n=type==18 ? 8 : 4;
        memcpy(dst+128+n*r,ctl,4*n);
        return;
    }
    for (unsigned g=0;g<8;g++) {
        unsigned gw=(bytes-2)/4;
        uint32_t *q=dst+g*gw;
        if (type==16) {
            q[r]=q36_vk_read32(w+2+8*g);
            q[8+r]=q36_vk_read32(w+6+8*g);
        } else {
            memcpy(q+2*r,w+2+8*g,8);
            ((uint8_t *)(q+16))[r]=w[66+g];
        }
    }
}

/* One wave reads eight adjacent weight rows. Keep all 64 dot operands
 * contiguous and put their scales at the end, with no expansion of GGUF. */
static void q36_vk_ink_pack_rows(void *arg, uint64_t first, uint64_t end) {
    const q36_vk_ink_pack *p=arg;
    if (p->type==0) {
        const uint32_t *src=(const uint32_t *)p->src;
        uint16_t *dst=(uint16_t *)p->dst;
        if (p->blocks!=1) {
            uint64_t n=(uint64_t)p->blocks*64;
            for (uint64_t i=first*n;i<end*n;i++) dst[i]=src[i]>>16;
        } else for (uint64_t tile=first;tile<end;tile++) for (unsigned k=0;k<64;k++) {
            for (unsigned r=0;r<64;r++) {
                uint32_t v=src[tile*4096+r*64+k];
                if (p->compact) dst[tile*4096+2*((k%32)*64+r)+k/32]=v>>16;
                else p->dst[tile*4096+k*64+r]=v;
            }
        }
        return;
    }
    unsigned bytes=q36_vk_ink_block_bytes(p->type), words=2*bytes;
    for (uint64_t tile=first;tile<end;tile++) {
        const uint8_t *src=p->src+tile*8*p->blocks*bytes;
        for (unsigned b=0;b<p->blocks;b++) {
            uint32_t *dst=p->dst+(tile*p->blocks+b)*words;
            for (unsigned r=0;r<8;r++) {
                const uint8_t *w=src+(r*p->blocks+b)*bytes;
                if (p->type==8) {
                    memcpy(dst+8*r,w+2,32);
                    memcpy((uint8_t *)(dst+64)+2*r,w,2);
                } else if ((p->type>=12 && p->type<=14) || p->type==23) {
                    /* Keep each code plane aligned, including the Q6_K tail. */
                    unsigned n=bytes/4;
                    for (unsigned j=0;j<n;j++) dst[8*j+r]=q36_vk_read32(w+4*j);
                    if (p->type==14) memcpy((uint8_t *)(dst+8*n)+2*r,w+4*n,2);
                } else if (p->type==20) {
                    for (unsigned j=0;j<4;j++) {
                        uint32_t v=q36_vk_read32(w+2+4*j);
                        dst[4*r+j]=q36_vk_ink_nibbles(v)|(q36_vk_ink_nibbles(v>>4)<<16);
                    }
                    memcpy((uint8_t *)(dst+32)+2*r,w,2);
                } else if (p->type==40) {
                    dst[64+r]=q36_vk_read32(w);
                    for (unsigned j=0;j<8;j++) {
                        const uint8_t *n=w+4+(j/4)*8+(j%2)*4;
                        unsigned shift=(j&2)*2;
                        dst[8*r+j]=q36_vk_ink_nibbles(q36_vk_read32(n)>>shift) |
                                  (q36_vk_ink_nibbles(q36_vk_read32(n+16)>>shift)<<16);
                    }
                } else q36_vk_ink_pack_iq(dst,w,r,p->type,bytes);
            }
        }
    }
}

/* Some GGUFs store BF16 controller and router matrices in F32 tensors. */
static bool q36_vk_inkling_f32_is_bf16(const void *data, uint64_t bytes) {
    const uint32_t *weights = data;
    uint32_t low = 0;
    for (uint64_t i = 0; i < bytes/sizeof(*weights); i++) low |= weights[i];
    return (low & 65535u) == 0;
}

uint64_t q36_gpu_inkling_f32_weight_bytes(const void *data, uint64_t bytes) {
    return q36_vk.have_int_dot && q36_vk_inkling_f32_is_bf16(data, bytes) ? bytes/2 : bytes;
}

/* Store the two BF16 coefficients consumed by a router lane in one word.
 * A workgroup can read every 32-column panel with coalesced loads. */
static void q36_vk_pack_projection_rows(void *arg,uint64_t first,uint64_t end) {
    const q36_vk_ink_pack *p=arg;
    const uint32_t *src=(const uint32_t *)p->src;
    const uint16_t *bf=(const uint16_t *)p->src;
    for (uint64_t t=first;t<end;t++) for (unsigned b=0;b<32;b++) {
        for (unsigned r=0;r<8;r++) for (unsigned j=0;j<32;j++) {
            uint64_t row=t*8+r, i=row*2048+b*64+j;
            uint64_t v=((row/4*8+b/4)*4+row%4)*32+j;
            p->dst[v*4+b%4]=p->compact ? (src[i]>>16)|(src[i+32]&0xffff0000u) : bf[i]|((uint32_t)bf[i+32]<<16);
        }
    }
}

static void q36_vk_release_pools_unlocked(void) {
    while (q36_vk_pool_n) {
        q36_gpu_tensor *t=q36_vk_pool[--q36_vk_pool_n];
        t->bytes=0;
        q36_vk_tensor_free_unlocked(t);
    }
    while (q36_vk_private_pool_n)
        q36_vk_tensor_free_unlocked(q36_vk_private_pool[--q36_vk_private_pool_n]);
}

void q36_gpu_release_pools(void) {
    pthread_mutex_lock(&q36_vk_mu);
    q36_vk_release_pools_unlocked();
    pthread_mutex_unlock(&q36_vk_mu);
}

/* A draft may share its GGUF with the target. Give its tensors independent
 * allocations so releasing them cannot leave holes pinned in the arena. */
bool q36_gpu_draft_range(const void *src,uint64_t bytes) {
    if (q36_vk.n_draft==sizeof(q36_vk.draft)/sizeof(*q36_vk.draft)) return false;
    q36_vk.draft[q36_vk.n_draft++]=(q36_ssd_range){(uintptr_t)src,bytes};
    return true;
}

static bool q36_vk_draft_weight(const void *src) {
    for (unsigned i=0;i<q36_vk.n_draft;i++)
        if ((uintptr_t)src-q36_vk.draft[i].offset<q36_vk.draft[i].bytes) return true;
    return false;
}

static q36_gpu_tensor *q36_vk_weight_alloc(const void *src,uint64_t bytes) {
    if (!q36_vk_draft_weight(src)) return q36_vk_arena_alloc_unlocked(bytes);
    q36_gpu_tensor *t=q36_vk_tensor_alloc_kind_unlocked(bytes,true,false);
    if (t) t->weight_only=true;
    else q36_vk.draft_failed=true;
    return t;
}

bool q36_gpu_draft_failed(void) {
    return q36_vk.draft_failed;
}

void q36_gpu_release_draft(void) {
    pthread_mutex_lock(&q36_vk_mu);
    memset(q36_vk.weight_buckets,0,sizeof(q36_vk.weight_buckets));
    q36_vk_weight **link=&q36_vk.weights;
    while (*link) {
        q36_vk_weight *w=*link;
        if (q36_vk_draft_weight(w->source)) {
            *link=w->next;
            q36_vk_tensor_free_unlocked(w->tensor);
            free(w);
        } else {
            unsigned b=q36_vk_weight_bucket(w->source,w->bytes);
            w->hash_next=q36_vk.weight_buckets[b];
            q36_vk.weight_buckets[b]=w;
            link=&w->next;
        }
    }
    q36_vk_packed_weight **packed=&q36_vk.packed_weights;
    while (*packed) {
        q36_vk_packed_weight *w=*packed;
        if (q36_vk_draft_weight(w->source)) {
            *packed=w->next;
            q36_vk_tensor_free_unlocked(w->tensor);
            free(w);
        } else packed=&w->next;
    }
    q36_vk.n_draft=0;
    q36_vk.draft_failed=false;
    pthread_mutex_unlock(&q36_vk_mu);
}

static q36_gpu_tensor *q36_vk_weight_load_unlocked(const void *source,uint64_t bytes,
                                                    unsigned type,unsigned blocks) {
    q36_vk_weight *found=q36_vk_weight_find_unlocked(source,bytes);
    if (found) return found->tensor;

    bool compact=type==0 && blocks && q36_vk_inkling_f32_is_bf16(source,bytes);
    bool panel=q36_vk.ink_tiled && blocks==32 && ((compact && bytes==256u*2048*4) ||
               (type==30 && bytes%(8u*2048*2)==0));
    q36_gpu_tensor *tensor=q36_vk_weight_alloc(source,compact ? bytes/2 : bytes);
    if (!tensor) return NULL;
    {
        uint64_t offset=0;
        q36_gpu_tensor *root=q36_gpu_tensor_root(tensor,&offset);
        if (panel) {
            q36_vk_ink_pack p={(uint32_t *)(root->data+offset),source,blocks,type,compact};
            q36_gpu_parallel_for_rows(tensor->bytes/(8*2048*2),1,q36_vk_pack_projection_rows,&p);
        } else if (blocks && (type!=0 || blocks==1 || compact)) {
            unsigned row_bytes=blocks*q36_vk_ink_block_bytes(type);
            q36_vk_ink_pack p={(uint32_t *)(root->data+offset),source,blocks,type,compact};
            q36_gpu_parallel_for_rows(bytes/((type==0 ? (blocks==1 ? 64 : 1) : 8)*row_bytes),8,q36_vk_ink_pack_rows,&p);
        } else if (q36_vk_weight_copy_parallel) {
            q36_vk_weight_copy_ctx c = { root->data + offset, source, bytes };
            q36_gpu_parallel_for_rows((bytes + ((1u << 20) - 1)) >> 20, 8, q36_vk_weight_copy_rows, &c);
        } else {
            memcpy(root->data + offset, source, (size_t)bytes);
        }
    }

    q36_vk_weight *w = calloc(1, sizeof(*w));
    if (!w) {
        q36_vk_tensor_free_unlocked(tensor);
        return NULL;
    }
    tensor->interleaved_rows=panel || (blocks && ((type>=12 && type<=14) || type==16 || type==17 || type==18 || type==21 || type==22));
    tensor->qwen4_q8_packed=blocks && type==8;
    q36_vk_weight_upload_bytes += tensor->bytes;
    w->source = source;
    w->bytes = bytes;
    w->tensor = tensor;
    q36_vk_weight_insert_unlocked(w);
    return tensor;
}

static q36_gpu_tensor *q36_vk_weight_get_unlocked(const void *source,uint64_t bytes) {
    return q36_vk_weight_load_unlocked(source,bytes,0,0);
}

int q36_gpu_inkling_packed(void) { return q36_vk.have_int_dot; }
bool q36_gpu_inkling_int16(void) { return q36_vk.inkling_down_i16[0].path!=NULL; }
bool q36_gpu_inkling_situ_i16(void) { return q36_vk.inkling_situ_i16.path!=NULL; }
int q36_gpu_inkling_tiled(unsigned kv_format) { return kv_format<Q36_GPU_INK_FORMATS && q36_vk.ink_tiled; }

int q36_gpu_inkling_cache(const void *map,uint64_t size,uint64_t offset,uint64_t bytes,
                          unsigned type,unsigned width) {
    if (!q36_vk.have_int_dot) return q36_gpu_cache_model_range(map,size,offset,bytes,NULL);
    const void *src=q36_gpu_weight_bytes(map,size,offset,bytes);
    bool panel=type==30 && width==2048 && q36_vk.ink_tiled && bytes%(8u*2048*2)==0;
    if (!src || (!panel && !q36_vk_ink_block_bytes(type))) return 0;
    unsigned block=type==8 || type==20 ? 32 : type==40 || type==0 || panel ? 64 : 256;
    pthread_mutex_lock(&q36_vk_mu);
    int ok=q36_vk_weight_load_unlocked(src,bytes,type,width/block)!=NULL;
    pthread_mutex_unlock(&q36_vk_mu);
    return ok;
}


typedef enum {
    Q36_VK_STREAM_PART_NONE = 0,
    Q36_VK_STREAM_PART_GATE,
    Q36_VK_STREAM_PART_UP,
    Q36_VK_STREAM_PART_DOWN,
} q36_vk_stream_part;

static bool q36_vk_stream_table_valid(const q36_gpu_stream_expert_table *t) {
    return t && t->model_map && t->model_size != 0 &&
           t->n_total_expert != 0 && t->n_total_expert <= 256 &&
           t->gate_expert_bytes != 0 &&
           (t->up_expert_bytes != 0 || q36_vk_stream.scratch[0]) &&
           t->down_expert_bytes != 0;
}

static uint64_t q36_vk_stream_table_expert_bytes(const q36_gpu_stream_expert_table *t) {
    if (!t) return 0;
    if (t->gate_expert_bytes > UINT64_MAX - t->up_expert_bytes) return 0;
    uint64_t sum = t->gate_expert_bytes + t->up_expert_bytes;
    if (sum > UINT64_MAX - t->down_expert_bytes) return 0;
    return sum + t->down_expert_bytes;
}

static bool q36_vk_stream_layout_matches_unlocked(const q36_gpu_stream_expert_table *t) {
    if (q36_vk_stream.cap == 0) return true;
    return q36_vk_stream.gate_expert_bytes == t->gate_expert_bytes &&
           q36_vk_stream.up_expert_bytes == t->up_expert_bytes &&
           q36_vk_stream.down_expert_bytes == t->down_expert_bytes &&
           q36_vk_stream.gate_type == t->gate_type &&
           q36_vk_stream.up_type == t->up_type &&
           q36_vk_stream.down_type == t->down_type &&
           q36_vk_stream.has_gate_scales == t->has_gate_scales &&
           q36_vk_stream.has_up_scales == t->has_up_scales &&
           q36_vk_stream.has_down_scales == t->has_down_scales;
}

static bool q36_vk_stream_cache_init_unlocked(const q36_gpu_stream_expert_table *t) {
    if ((!q36_vk_stream.enabled && !q36_vk_stream.scratch[0]) || q36_vk_stream.budget == 0 || !q36_vk_stream_table_valid(t)) return false;
    /* The Qwen4 quant mix varies by layer. Allocate one slot stride per
     * projection; reads still use each layer's actual GGUF byte counts. */
    q36_gpu_stream_expert_table layout;
    if (q36_vk_stream.scratch[0]) {
        /* Scale vectors remain resident and are indexed by the original ID. */
        layout=*t;
        layout.has_gate_scales=layout.has_up_scales=layout.has_down_scales=false;
        t=&layout;
    }
    if (q36_vk_stream.padded[0]) {
        if (t->has_gate_scales || t->has_up_scales || t->has_down_scales) return false;
        layout=*t;
        if (t->gate_expert_bytes>q36_vk_stream.padded[0] || t->up_expert_bytes>q36_vk_stream.padded[1] ||
            t->down_expert_bytes>q36_vk_stream.padded[2]) return false;
        layout.gate_expert_bytes=q36_vk_stream.padded[0];
        layout.up_expert_bytes=q36_vk_stream.padded[1];
        layout.down_expert_bytes=q36_vk_stream.padded[2];
        layout.gate_type=layout.up_type=layout.down_type=0;
        t=&layout;
    }
    uint64_t expert_bytes = q36_vk_stream_table_expert_bytes(t);
    if (expert_bytes == 0) return false;
    if (q36_vk_stream.configured_expert_bytes != 0 &&
        q36_vk_stream.configured_expert_bytes != expert_bytes) {
        return false;
    }
    if (q36_vk_stream.cap != 0) return q36_vk_stream_layout_matches_unlocked(t);

    uint32_t cap = q36_vk_stream.runtime_cap ? q36_vk_stream.runtime_cap : q36_vk_stream.budget;
    if (q36_vk_stream.padded[0]) {
        q36_vk_stream.chunks=calloc((cap+Q36_VK_STREAM_CHUNK_SLOTS-1)/Q36_VK_STREAM_CHUNK_SLOTS,
                                    sizeof(*q36_vk_stream.chunks));
        q36_vk_stream.entry=calloc(cap,sizeof(*q36_vk_stream.entry));
        if (!q36_vk_stream.chunks || !q36_vk_stream.entry) {
            q36_vk_stream_cache_release_unlocked(true);
            return false;
        }
    } else while (cap != 0) {
        uint64_t gate_bytes = 0, up_bytes = 0, down_bytes = 0, scale_bytes = 0;
        bool sizes_ok = q36_u64_mul_ok(cap, t->gate_expert_bytes, &gate_bytes) &&
                        q36_u64_mul_ok(cap, t->up_expert_bytes, &up_bytes) &&
                        q36_u64_mul_ok(cap, t->down_expert_bytes, &down_bytes) &&
                        q36_u64_mul_ok(cap, sizeof(float), &scale_bytes);
        if (sizes_ok) {
            q36_vk_stream.entry = calloc(cap, sizeof(q36_vk_stream.entry[0]));
            if (q36_vk_stream.entry)
                q36_vk_stream.gate = q36_vk_tensor_alloc_kind_unlocked(gate_bytes, true, true);
            if (q36_vk_stream.gate)
                q36_vk_stream.up = q36_vk_tensor_alloc_kind_unlocked(up_bytes, true, true);
            if (q36_vk_stream.up)
                q36_vk_stream.down = q36_vk_tensor_alloc_kind_unlocked(down_bytes, true, true);
            if (q36_vk_stream.down && t->has_gate_scales)
                q36_vk_stream.gate_scales = q36_vk_tensor_alloc_kind_unlocked(scale_bytes, true, true);
            if (q36_vk_stream.down && (!t->has_gate_scales || q36_vk_stream.gate_scales) && t->has_up_scales)
                q36_vk_stream.up_scales = q36_vk_tensor_alloc_kind_unlocked(scale_bytes, true, true);
            if (q36_vk_stream.down && (!t->has_gate_scales || q36_vk_stream.gate_scales) &&
                (!t->has_up_scales || q36_vk_stream.up_scales) && t->has_down_scales)
                q36_vk_stream.down_scales = q36_vk_tensor_alloc_kind_unlocked(scale_bytes, true, true);
        }
        if (sizes_ok && q36_vk_stream.entry && q36_vk_stream.gate &&
            q36_vk_stream.up && q36_vk_stream.down &&
            (!t->has_gate_scales || q36_vk_stream.gate_scales) &&
            (!t->has_up_scales || q36_vk_stream.up_scales) &&
            (!t->has_down_scales || q36_vk_stream.down_scales)) {
            break;
        }

        q36_vk_stream_cache_release_unlocked(true);
        uint32_t next = q36_ssd_shrink_cache_experts(cap);
        q36_vk_stream.runtime_cap = next;
        q36_vk_stream.allocation_failures++;
        fprintf(stderr,
                "q36: Vulkan streaming expert cache allocation failed at %u experts / %.2f GiB\n",
                cap, (double)cap * (double)expert_bytes / 1073741824.0);
        if (next != 0) {
            fprintf(stderr,
                    "q36:   shrinking resident cache margin by %u experts / %.2f GiB; runtime cache cap now %u experts\n",
                    cap - next,
                    (double)(cap - next) * (double)expert_bytes / 1073741824.0,
                    next);
        }
        cap = next;
    }
    if (cap == 0) return false;

    q36_vk_stream.cap = cap;
    q36_vk_stream.gate_expert_bytes = t->gate_expert_bytes;
    q36_vk_stream.up_expert_bytes = t->up_expert_bytes;
    q36_vk_stream.down_expert_bytes = t->down_expert_bytes;
    q36_vk_stream.gate_type = t->gate_type;
    q36_vk_stream.up_type = t->up_type;
    q36_vk_stream.down_type = t->down_type;
    q36_vk_stream.has_gate_scales = t->has_gate_scales;
    q36_vk_stream.has_up_scales = t->has_up_scales;
    q36_vk_stream.has_down_scales = t->has_down_scales;
    {
        const char *env = getenv("Q36_VK_STREAM_CACHE_INDEX");
        q36_vk_stream.indexed = !env || !env[0] || env[0] != '0';
    }
    return true;
}

static bool q36_vk_stream_cache_entry_matches(const q36_vk_stream_entry *e,
                                               const q36_gpu_stream_expert_table *t,
                                               uint32_t expert) {
    return e && e->valid && e->layer == t->layer && e->expert == expert &&
           e->gate_offset == t->gate_offset &&
           e->up_offset == t->up_offset &&
           e->down_offset == t->down_offset;
}

static int q36_vk_stream_cache_find_unlocked(const q36_gpu_stream_expert_table *t, uint32_t expert) {
    if (q36_vk_stream.indexed && t->layer < Q36_VK_STREAM_MAX_LAYERS &&
        expert < Q36_VK_STREAM_MAX_EXPERTS) {
        uint32_t mapped = q36_vk_stream.slot_of[t->layer][expert];
        q36_vk_stream.lookup_steps++;
        if (mapped == 0) return -1;
        uint32_t slot = mapped - 1u;
        if (slot < q36_vk_stream.cap &&
            q36_vk_stream_cache_entry_matches(&q36_vk_stream.entry[slot], t, expert)) {
            return (int)slot;
        }
        q36_vk_stream.slot_of[t->layer][expert] = 0;
        return -1;
    }
    for (uint32_t i = 0; i < q36_vk_stream.cap; i++) {
        q36_vk_stream_entry *e = &q36_vk_stream.entry[i];
        q36_vk_stream.lookup_steps++;
        if (q36_vk_stream_cache_entry_matches(e, t, expert)) return (int)i;
    }
    return -1;
}

uint64_t q36_gpu_stream_hint_experts(const q36_gpu_stream_expert_table *t,
                                    q36_ssd_prefetch *reader, const uint32_t *ids, uint32_t count) {
#ifdef POSIX_FADV_WILLNEED
    if (!t || !reader || !ids || count > 4) return 0;
    q36_ssd_range ranges[12];
    uint32_t n = 0;
    for (uint32_t i = 0; i < count; i++) {
        if (ids[i] >= t->n_total_expert) continue;
        pthread_mutex_lock(&q36_vk_mu);
        bool cache = q36_vk_stream.enabled && t->model_map == q36_gpu_model_map &&
                     t->model_size == q36_gpu_model_size;
        bool resident = cache && (t->layer < q36_vk_stream.full_layers ||
                         q36_vk_stream_cache_find_unlocked(t,ids[i]) >= 0);
        pthread_mutex_unlock(&q36_vk_mu);
        if (resident) continue;
        uint64_t offsets[] = {t->gate_offset,t->up_offset,t->down_offset};
        uint64_t sizes[] = {t->gate_expert_bytes,t->up_expert_bytes,t->down_expert_bytes};
        for (uint32_t j = 0; j < 3; j++) {
            if (!sizes[j] || offsets[j] > t->model_size ||
                sizes[j] > (t->model_size-offsets[j]) / ((uint64_t)ids[i]+1)) continue;
            uint64_t offset = offsets[j] + (uint64_t)ids[i] * sizes[j];
            ranges[n++] = (q36_ssd_range){offset,sizes[j]};
        }
    }
    return q36_ssd_prefetch_submit(reader,ranges,n);
#else
    (void)t; (void)reader; (void)ids; (void)count;
    return 0;
#endif
}

static void q36_vk_stream_cache_unmap_slot_unlocked(uint32_t slot) {
    if (!q36_vk_stream.indexed || slot >= q36_vk_stream.cap) return;
    q36_vk_stream_entry *e = &q36_vk_stream.entry[slot];
    if (!e->valid || e->layer >= Q36_VK_STREAM_MAX_LAYERS ||
        e->expert >= Q36_VK_STREAM_MAX_EXPERTS) return;
    uint32_t *mapped = &q36_vk_stream.slot_of[e->layer][e->expert];
    if (*mapped == slot + 1u) *mapped = 0;
}

static uint32_t q36_vk_stream_route_hotness_unlocked(uint32_t layer, uint32_t expert) {
    if (layer >= Q36_VK_STREAM_MAX_LAYERS || expert >= Q36_VK_STREAM_MAX_EXPERTS) return 0;
    uint32_t hotness = q36_vk_stream.route_hotness[layer][expert];
    uint32_t bias = q36_vk_stream.route_bias[layer][expert];
    return hotness > UINT32_MAX - bias ? UINT32_MAX : hotness + bias;
}

static void q36_vk_stream_note_hotness_unlocked(uint32_t layer, uint32_t expert,
                                                uint32_t amount) {
    if (layer >= Q36_VK_STREAM_MAX_LAYERS || expert >= Q36_VK_STREAM_MAX_EXPERTS || amount == 0) return;
    uint32_t *hotness = &q36_vk_stream.route_hotness[layer][expert];
    *hotness = *hotness > UINT32_MAX - amount ? UINT32_MAX : *hotness + amount;
}

static void q36_vk_stream_decay_hotness_unlocked(void) {
    while (q36_vk_stream.route_tokens - q36_vk_stream.hotness_decay_token >= 16u) {
        for (uint32_t layer = 0; layer < Q36_VK_STREAM_MAX_LAYERS; layer++) {
            for (uint32_t expert = 0; expert < Q36_VK_STREAM_MAX_EXPERTS; expert++) {
                q36_vk_stream.route_hotness[layer][expert] >>= 1;
            }
        }
        q36_vk_stream.hotness_decay_token += 16u;
    }
}

static bool q36_vk_stream_protect_selected(void) {
    return q36_vk_env_default_on("Q36_VK_STREAM_PROTECT_SELECTED");
}

static bool q36_vk_stream_evict_past_layers_first(void) {
    const char *env = getenv("Q36_VK_STREAM_EVICT_PAST_LAYERS_FIRST");
    if (env) return !env[0] || env[0] != '0';
    return q36_vk_stream.has_route_bias;
}

static bool q36_vk_stream_victim_better(uint32_t slot, uint32_t best) {
    uint32_t hotness = q36_vk_stream_route_hotness_unlocked(
        q36_vk_stream.entry[slot].layer, q36_vk_stream.entry[slot].expert);
    uint32_t best_hotness = best == UINT32_MAX ? UINT32_MAX :
        q36_vk_stream_route_hotness_unlocked(
            q36_vk_stream.entry[best].layer, q36_vk_stream.entry[best].expert);
    return best == UINT32_MAX || hotness < best_hotness ||
           (hotness == best_hotness &&
            q36_vk_stream.entry[slot].last_used <
            q36_vk_stream.entry[best].last_used);
}

static bool q36_vk_stream_allocate_slot_unlocked(uint32_t slot) {
    if (!q36_vk_stream.chunks) return true;
    unsigned chunk=slot/Q36_VK_STREAM_CHUNK_SLOTS;
    if (q36_vk_stream.chunks[chunk]) return true;
    uint32_t n=q36_vk_stream.cap-chunk*Q36_VK_STREAM_CHUNK_SLOTS;
    if (n>Q36_VK_STREAM_CHUNK_SLOTS) n=Q36_VK_STREAM_CHUNK_SLOTS;
    uint64_t bytes=n*q36_vk_stream.configured_expert_bytes;
    if (q36_vk_stream.scratch[0] && chunk && q36_gpu_autotomy_available()<bytes+(16ull<<20)) {
        q36_vk_stream.runtime_cap=q36_vk_stream.cap=chunk*Q36_VK_STREAM_CHUNK_SLOTS;
        return false;
    }
    q36_vk_stream.chunks[chunk]=q36_vk_tensor_alloc_kind_unlocked(bytes,true,true);
    if (q36_vk_stream.chunks[chunk]) return true;
    q36_vk_stream.allocation_failures++;
    if (!chunk) return false;
    q36_vk_stream.runtime_cap=q36_vk_stream.cap=chunk*Q36_VK_STREAM_CHUNK_SLOTS;
    return false;
}

static uint64_t q36_vk_stream_chunk_offset(uint32_t slot, unsigned part) {
    uint64_t base=(slot%Q36_VK_STREAM_CHUNK_SLOTS)*q36_vk_stream.configured_expert_bytes;
    if (part>0) base+=q36_vk_stream.padded[0];
    if (part>1) base+=q36_vk_stream.padded[1];
    return base;
}

static uint32_t q36_vk_stream_cache_pick_slot_unlocked(uint32_t protect_layer,
                                                       const bool *protect) {
    uint32_t best = UINT32_MAX;
    /* Prefill will not revisit past layers. Decode will, so it keeps the
     * global frequency/LRU policy. */
    bool prefer_past = q36_vk_stream.phase == 0 &&
                       q36_vk_stream_evict_past_layers_first();
    for (uint32_t i = 0; i < q36_vk_stream.cap; i++) {
        q36_vk_stream_entry *entry = &q36_vk_stream.entry[i];
        if (entry->loading) continue;
        if (!entry->valid) {
            if (q36_vk_stream_allocate_slot_unlocked(i)) return i;
            break;
        }
        if (protect && entry->layer == protect_layer &&
            entry->expert < Q36_VK_STREAM_MAX_EXPERTS &&
            protect[entry->expert]) {
            continue;
        }
        if (prefer_past && entry->layer > protect_layer) continue;
        if (q36_vk_stream_victim_better(i, best)) best = i;
    }
    if (best == UINT32_MAX && prefer_past) {
        for (uint32_t i = 0; i < q36_vk_stream.cap; i++) {
            q36_vk_stream_entry *entry = &q36_vk_stream.entry[i];
            if (entry->loading || !entry->valid) continue;
            if (protect && entry->layer == protect_layer &&
                entry->expert < Q36_VK_STREAM_MAX_EXPERTS &&
                protect[entry->expert]) {
                continue;
            }
            if (q36_vk_stream_victim_better(i, best)) best = i;
        }
    }
    if (best != UINT32_MAX) q36_vk_stream.evictions++;
    return best;
}

static bool q36_vk_stream_cache_copy_scale_unlocked(q36_gpu_tensor *dst,
                                                    uint32_t slot,
                                                    const q36_gpu_stream_expert_table *t,
                                                    uint64_t scale_offset,
                                                    uint32_t expert) {
    if (!dst) return true;
    float value = 1.0f;
    if (!q36_vk_stream_copy_model_range(t->model_map,
                                        t->model_size,
                                        scale_offset + (uint64_t)expert * sizeof(float),
                                        &value,
                                        sizeof(value))) {
        return false;
    }
    memcpy(dst->data + (uint64_t)slot * sizeof(float), &value, sizeof(value));
    return true;
}

static bool q36_vk_stream_fetch_part(const q36_gpu_stream_expert_table *t,
        uint64_t offset,uint64_t bytes,unsigned type,unsigned part,void *dst) {
    if (!bytes) return true;
    unsigned blocks=q36_vk_stream.scratch[0] ? q36_vk_stream.table[t->layer].packed_blocks[part] : 0;
    if (!blocks) return q36_vk_stream_copy_model_range(t->model_map,t->model_size,offset,dst,bytes);
    unsigned char *raw=malloc(bytes);
    if (!raw) return false;
    bool ok=q36_vk_stream_copy_model_range(t->model_map,t->model_size,offset,raw,bytes);
    if (ok) {
        q36_vk_ink_pack p={dst,raw,blocks,type,false};
        q36_vk_ink_pack_rows(&p,0,bytes/(8*p.blocks*q36_vk_ink_block_bytes(type)));
    }
    free(raw);
    return ok;
}

/* Copy one expert's gate/up/down (+scales) into its cache slot.  Pure data
 * movement into disjoint slot ranges, so the miss batch fans out across the
 * host pool while the prepare pass holds q36_vk_mu: parallel preads keep the
 * SSD queue full where one blocking read per expert leaves it idle. */
static bool q36_vk_stream_slot_fetch(uint32_t slot,
                                     const q36_gpu_stream_expert_table *t,
                                     uint32_t expert) {
    unsigned char *gate_dst, *up_dst, *down_dst;
    if (q36_vk_stream.chunks) {
        unsigned char *base=q36_vk_stream.chunks[slot/Q36_VK_STREAM_CHUNK_SLOTS]->data;
        gate_dst=base+q36_vk_stream_chunk_offset(slot,0);
        up_dst=base+q36_vk_stream_chunk_offset(slot,1);
        down_dst=base+q36_vk_stream_chunk_offset(slot,2);
    } else {
        gate_dst=q36_vk_stream.gate->data+(uint64_t)slot*q36_vk_stream.gate_expert_bytes;
        up_dst=q36_vk_stream.up->data+(uint64_t)slot*q36_vk_stream.up_expert_bytes;
        down_dst=q36_vk_stream.down->data+(uint64_t)slot*q36_vk_stream.down_expert_bytes;
    }
    if (!q36_vk_stream_fetch_part(t,t->gate_offset+expert*t->gate_expert_bytes,
            t->gate_expert_bytes,t->gate_type,0,gate_dst) ||
        !q36_vk_stream_fetch_part(t,t->up_offset+expert*t->up_expert_bytes,
            t->up_expert_bytes,t->up_type,1,up_dst) ||
        !q36_vk_stream_fetch_part(t,t->down_offset+expert*t->down_expert_bytes,
            t->down_expert_bytes,t->down_type,2,down_dst)) return false;
    if (q36_vk_stream.scratch[0]) return true;
    return (!t->has_gate_scales || q36_vk_stream_cache_copy_scale_unlocked(q36_vk_stream.gate_scales, slot, t, t->gate_scales_offset, expert)) &&
           (!t->has_up_scales || q36_vk_stream_cache_copy_scale_unlocked(q36_vk_stream.up_scales, slot, t, t->up_scales_offset, expert)) &&
           (!t->has_down_scales || q36_vk_stream_cache_copy_scale_unlocked(q36_vk_stream.down_scales, slot, t, t->down_scales_offset, expert));
}

typedef struct {
    uint32_t slot;
    uint32_t expert;
    bool ok;
} q36_vk_stream_miss;

typedef struct {
    const q36_gpu_stream_expert_table *t;
    q36_vk_stream_miss *miss;
} q36_vk_stream_fetch_ctx;

static void q36_vk_stream_fetch_rows(void *ctx, uint64_t row0, uint64_t row1) {
    q36_vk_stream_fetch_ctx *c = ctx;
    for (uint64_t i = row0; i < row1; i++) {
        c->miss[i].ok = q36_vk_stream_slot_fetch(c->miss[i].slot, c->t, c->miss[i].expert);
    }
}

/* Hit-or-reserve: hits bump recency, misses claim a slot and record the
 * pending fetch.  The reserved entry carries its final identity immediately
 * so duplicate selections in the same list hit it. */
static bool q36_vk_stream_cache_prepare_one_unlocked(const q36_gpu_stream_expert_table *t,
                                                     uint32_t expert,
                                                     uint32_t priority,
                                                     const bool *protect,
                                                     uint32_t *slot_map,
                                                     q36_vk_stream_miss *miss,
                                                     uint32_t *n_miss,
                                                     bool *need_flush) {
    if (expert >= t->n_total_expert) return false;
    q36_vk_stream_note_hotness_unlocked(t->layer, expert, priority ? priority : 1u);
    int slot = q36_vk_stream_cache_find_unlocked(t, expert);
    if (slot >= 0) {
        q36_vk_stream.hits++;
    } else {
        if (*n_miss >= 256u) return false;
        q36_vk_stream.misses++;
        uint32_t pick = q36_vk_stream_cache_pick_slot_unlocked(t->layer, protect);
        if (pick == UINT32_MAX) return false;
        q36_vk_stream_entry *entry = &q36_vk_stream.entry[pick];
        if (entry->valid) *need_flush = true;
        q36_vk_stream_cache_unmap_slot_unlocked(pick);
        entry->valid = true;
        entry->loading = true;
        entry->layer = t->layer;
        entry->expert = expert;
        entry->gate_offset = t->gate_offset;
        entry->up_offset = t->up_offset;
        entry->down_offset = t->down_offset;
        if (q36_vk_stream.indexed && t->layer < Q36_VK_STREAM_MAX_LAYERS &&
            expert < Q36_VK_STREAM_MAX_EXPERTS) {
            q36_vk_stream.slot_of[t->layer][expert] = pick + 1u;
        }
        miss[*n_miss] = (q36_vk_stream_miss) { pick, expert, false };
        (*n_miss)++;
        slot = (int)pick;
    }

    q36_vk_stream_entry *entry = &q36_vk_stream.entry[slot];
    entry->last_used = ++q36_vk_stream.clock;
    if (slot_map) slot_map[expert] = (uint32_t)slot;
    return true;
}

/* Flush once if any reserved slot evicts live data, then fetch the whole
 * miss batch in parallel and finalize the entries. */
static bool q36_vk_stream_cache_finish_unlocked(const q36_gpu_stream_expert_table *t,
                                                q36_vk_stream_miss *miss,
                                                uint32_t n_miss,
                                                bool need_flush,
                                                bool prepared) {
    bool ok = prepared;
    if (n_miss == 0) return ok;
    if (ok && need_flush && !q36_vk_flush_reason_unlocked("submit_wait_stream_cache_evict")) ok = false;
    if (ok) {
        q36_vk_stream_fetch_ctx ctx = { t, miss };
        q36_gpu_parallel_for_rows(n_miss, 2, q36_vk_stream_fetch_rows, &ctx);
    }
    for (uint32_t i = 0; i < n_miss; i++) {
        q36_vk_stream_entry *entry = &q36_vk_stream.entry[miss[i].slot];
        entry->loading = false;
        if (ok && miss[i].ok) {
            q36_vk_stream.loads++;
        } else {
            q36_vk_stream_cache_unmap_slot_unlocked(miss[i].slot);
            entry->valid = false;
            ok = false;
        }
    }
    return ok;
}

bool q36_gpu_stream_cache_slots(const q36_gpu_stream_expert_table *t,
                                            const uint32_t *selected,
                                            uint64_t n_selected,
                                            uint32_t *slot_map) {
    if (!selected || !slot_map || n_selected == 0) return false;
    for (uint32_t i = 0; i < 256; i++) slot_map[i] = UINT32_MAX;

    bool seen[256] = {0};
    uint32_t unique = 0;
    for (uint64_t i = 0; i < n_selected; i++) {
        uint32_t expert = selected[i];
        if (expert >= 256) return false;
        if (!seen[expert]) {
            seen[expert] = true;
            unique++;
        }
    }
    pthread_mutex_lock(&q36_vk_mu);
    bool ok = q36_vk_stream_cache_init_unlocked(t);
    if (ok && unique > q36_vk_stream.cap) ok = false;
    if (ok) q36_vk_stream_profile_record_unlocked(t, selected, n_selected);
    q36_vk_stream_miss miss[256];
    uint32_t n_miss = 0;
    bool need_flush = false;
    const bool *protect = q36_vk_stream.scratch[0] || q36_vk_stream_protect_selected() ? seen : NULL;
    for (uint64_t i = 0; ok && i < n_selected; i++) {
        uint32_t expert = selected[i];
        if (expert >= t->n_total_expert) {
            ok = false;
            break;
        }
        ok = q36_vk_stream_cache_prepare_one_unlocked(t, expert, 1, protect, slot_map,
                                                      miss, &n_miss, &need_flush);
    }
    ok = q36_vk_stream_cache_finish_unlocked(t, miss, n_miss, need_flush, ok);
    pthread_mutex_unlock(&q36_vk_mu);
    return ok;
}

/* One layer of address space keeps the resident kernels' expert offsets,
 * scales and reduction order intact. Only the exact router's rows are read.
 * Cache slots can be recycled as soon as we have staged their three rows. */
enum { Q36_ROUTE_SAMPLES=16, Q36_ROUTE_WIDTH=8 };

bool q36_gpu_autotomy_init(const q36_gpu_stream_expert_table *tables,unsigned layers) {
    if (!layers || layers>Q36_VK_STREAM_MAX_LAYERS) return false;
    unsigned experts=tables->n_total_expert;
    memcpy(q36_vk_stream.table,tables,layers*sizeof(*tables));
    q36_vk_stream.trace=q36_gpu_tensor_alloc(Q36_VK_STREAM_MAX_LAYERS*Q36_ROUTE_SAMPLES*Q36_ROUTE_WIDTH*4);
    if (!q36_vk_stream.trace) return false;
    for (unsigned i=0;i<3;i++) {
        uint64_t bytes=q36_vk_stream.padded[i]*experts;
        q36_vk_stream.scratch[i]=q36_gpu_tensor_alloc_uninitialized(bytes);
        if (!q36_vk_stream.scratch[i]) return false;
    }
    return true;
}

/* Each resident layer can dispatch without a router readback. The last
 * layer lives in the staging buffers themselves until the first eviction. */
static bool q36_vk_autotomy_select(const q36_gpu_stream_expert_table *t,q36_gpu_tensor **bank) {
    uint64_t offsets[]={t->gate_offset,t->up_offset,t->down_offset};
    uint64_t strides[]={t->gate_expert_bytes,t->up_expert_bytes,t->down_expert_bytes};
    for (unsigned i=0;i<3;i++) {
        q36_vk_weight *w=q36_vk_stream.stage+i;
        if (!strides[i]) continue;
        w->bytes=strides[i]*t->n_total_expert;
        w->tensor=bank[i];
        if (!w->tensor || w->bytes>w->tensor->bytes) return false;
        w->source=q36_gpu_weight_bytes(t->model_map,t->model_size,offsets[i],w->bytes);
        w->tensor->interleaved_rows=t->packed_blocks[i]!=0;
        if (!w->source) return false;
    }
    return true;
}

bool q36_gpu_autotomy_pin(unsigned layer,bool last) {
    if (layer>=Q36_VK_STREAM_MAX_LAYERS) return false;
    q36_gpu_stream_expert_table t=q36_vk_stream.table[layer];
    q36_vk_stream_cache *c=&q36_vk_stream;
    if (!q36_vk_stream_table_valid(&t)) return false;
    q36_gpu_tensor **bank=last ? c->scratch : c->bank[t.layer];
    uint64_t sizes[]={t.gate_expert_bytes,t.up_expert_bytes,t.down_expert_bytes};
    unsigned types[]={t.gate_type,t.up_type,t.down_type};
    if (!last) for (unsigned i=0;i<3;i++) {
        bank[i]=q36_vk_tensor_alloc_kind_unlocked(sizes[i]*t.n_total_expert,true,false);
        if (bank[i]) bank[i]->weight_only=true;
        if (!bank[i]) {
            while (i) {
                i--;
                q36_gpu_tensor_free(bank[i]);
                bank[i]=NULL;
            }
            return false;
        }
    }
    if (!q36_vk_autotomy_select(&t,bank)) return false;
    for (unsigned i=0;i<3;i++) {
        q36_vk_weight *w=c->stage+i;
        if (!sizes[i]) continue;
        if (bank[i]->interleaved_rows) {
            q36_vk_ink_pack p={(uint32_t *)bank[i]->data,w->source,t.packed_blocks[i],types[i],false};
            q36_gpu_parallel_for_rows(w->bytes/(8*p.blocks*q36_vk_ink_block_bytes(types[i])),8,q36_vk_ink_pack_rows,&p);
        } else {
            q36_vk_weight_copy_ctx copy={bank[i]->data,w->source,w->bytes};
            q36_gpu_parallel_for_rows((w->bytes+1048575)>>20,8,q36_vk_weight_copy_rows,&copy);
        }
#ifdef MADV_DONTNEED
        uintptr_t start=(uintptr_t)w->source,end=start+w->bytes,page=getpagesize();
        start=(start+page-1)/page*page;
        end=end/page*page;
        if (end>start) {
            madvise((void *)start,end-start,MADV_DONTNEED);
#ifdef POSIX_FADV_DONTNEED
            if (q36_gpu_model_fd>=0)
                posix_fadvise(q36_gpu_model_fd,start-(uintptr_t)t.model_map,end-start,POSIX_FADV_DONTNEED);
#endif
        }
#endif
    }
    if (last) c->borrowed=t.layer+1;
    c->resident++;
    return true;
}

static unsigned char *q36_vk_stream_slot(unsigned slot) {
    return q36_vk_stream.chunks[slot/Q36_VK_STREAM_CHUNK_SLOTS]->data+
           q36_vk_stream_chunk_offset(slot,0);
}

bool q36_gpu_autotomy_stage(unsigned layer,q36_gpu_tensor *selected,const uint32_t *ids,
                          unsigned rows,unsigned stride,unsigned used) {
    q36_vk_stream_cache *c=&q36_vk_stream;
    if (!rows || layer>=Q36_VK_STREAM_MAX_LAYERS) return false;
    q36_gpu_stream_expert_table t=c->table[layer];
    if (!q36_vk_stream_table_valid(&t)) return false;
    if (c->bank[t.layer][0] || c->borrowed==t.layer+1) {
        /* Sample recent routes without a CPU round trip. Read the ring
         * only when a whole layer has to join the shared cache. */
        if (selected && (rows>1 || (c->route_tokens+t.layer)%4==0)) {
            unsigned count=stride==used && rows>=Q36_ROUTE_SAMPLES ? Q36_ROUTE_SAMPLES : 1;
            unsigned off=t.layer*Q36_ROUTE_SAMPLES;
            if (count==1) off+=c->samples[t.layer]++%Q36_ROUTE_SAMPLES;
            else c->samples[t.layer]=count;
            if (used!=Q36_ROUTE_WIDTH ||
                !q36_gpu_tensor_copy(c->trace,off*used*4,selected,(rows-count)*stride*4,count*used*4))
                return false;
        } else if (!selected && ids) {
            for (unsigned j=0;j<used;j++) q36_vk_stream_note_hotness_unlocked(t.layer,ids[j],1);
        }
        return q36_vk_autotomy_select(&t,c->bank[t.layer][0] ? c->bank[t.layer] : c->scratch);
    }
    if (selected) ids=q36_gpu_tensor_contents(selected);
    if (!ids || !q36_vk_autotomy_select(&t,c->scratch)) return false;
    uint32_t freq[256]={0},unique[256],n=0;
    for (unsigned r=0;r<rows;r++) for (unsigned j=0;j<used;j++) {
        unsigned id=ids[r*stride+j];
        if (id>=t.n_total_expert) return false;
        if (!freq[id]++) unique[n++]=id;
    }
    uint64_t bytes[]={t.gate_expert_bytes,t.up_expert_bytes,t.down_expert_bytes};
    for (unsigned first=0;first<n;) {
        uint32_t slots[256],count=n-first;
        uint32_t cap=q36_gpu_stream_expert_cache_configured_count();
        if (count>cap) count=cap;
        if (!count) return false;
        if (!q36_gpu_stream_cache_slots(&t,unique+first,count,slots)) {
            if (q36_gpu_stream_expert_cache_configured_count()<cap) continue;
            return false;
        }
        for (unsigned j=0;j<count;j++) {
            unsigned id=unique[first+j];
            q36_vk_stream_note_hotness_unlocked(t.layer,id,freq[id]-1);
            unsigned char *src=q36_vk_stream_slot(slots[id]);
            for (unsigned i=0;i<3;i++) {
                memcpy(c->scratch[i]->data+id*bytes[i],src,bytes[i]);
                src+=q36_vk_stream.padded[i];
            }
        }
        first+=count;
    }
    return true;
}

static int q36_vk_stream_coldest(const void *a,const void *b) {
    uint32_t i=*(const uint32_t *)a,j=*(const uint32_t *)b;
    if (q36_vk_stream_victim_better(i,j)) return -1;
    if (q36_vk_stream_victim_better(j,i)) return 1;
    return 0;
}

/* Evict by frequency, then recency. Move only survivors in the suffix
 * into vacated slots before returning whole allocations to the driver. */
static uint64_t q36_vk_autotomy_trim_slots(uint64_t bytes) {
    q36_vk_stream_cache *c=&q36_vk_stream;
    if (!c->chunks || !bytes) return 0;
    unsigned cap=c->cap,step=Q36_VK_STREAM_CHUNK_SLOTS;
    uint64_t freed=0;
    while (cap>step && freed<bytes) {
        cap=(cap-1)/step*step;
        freed+=q36_gpu_tensor_bytes(c->chunks[cap/step]);
    }
    if (!freed) return 0;
    uint32_t *order=malloc(c->cap*sizeof(*order));
    if (!order) return 0;
    unsigned n=0;
    for (unsigned i=0;i<c->cap;i++) if (c->entry[i].valid) order[n++]=i;
    if (n>cap) {
        qsort(order,n,sizeof(*order),q36_vk_stream_coldest);
        for (unsigned i=0;i<n-cap;i++) {
            unsigned slot=order[i];
            q36_vk_stream_cache_unmap_slot_unlocked(slot);
            c->entry[slot].valid=false;
            c->evictions++;
        }
    }
    free(order);
    unsigned dst=0;
    for (unsigned i=cap;i<c->cap;i++) {
        q36_vk_stream_entry *e=c->entry+i;
        if (!e->valid) continue;
        while (c->entry[dst].valid) dst++;
        memcpy(q36_vk_stream_slot(dst),q36_vk_stream_slot(i),c->configured_expert_bytes);
        c->entry[dst]=*e;
        if (c->indexed) c->slot_of[e->layer][e->expert]=dst+1;
    }
    for (unsigned i=cap;i<c->cap;i+=step) {
        q36_gpu_tensor_free(c->chunks[i/step]);
        c->chunks[i/step]=NULL;
    }
    memset(c->entry+cap,0,(c->cap-cap)*sizeof(*c->entry));
    c->runtime_cap=c->cap=cap;
    return freed;
}

/* Demote the layer with the smallest recent working set. Its hot rows
 * and those in the borrowed staging layer can stay in the shared cache. */
static unsigned q36_vk_autotomy_cold_layer(q36_vk_stream_cache *c) {
    unsigned best=UINT32_MAX,min=UINT32_MAX;
    uint32_t *ids=(uint32_t *)c->trace->data;
    for (unsigned l=0;l<Q36_VK_STREAM_MAX_LAYERS;l++) {
        if (!c->bank[l][0] && c->borrowed!=l+1) continue;
        unsigned n=c->samples[l];
        if (n>Q36_ROUTE_SAMPLES) n=Q36_ROUTE_SAMPLES;
        for (unsigned i=0;i<n*Q36_ROUTE_WIDTH;i++)
            q36_vk_stream_note_hotness_unlocked(l,ids[l*Q36_ROUTE_SAMPLES*Q36_ROUTE_WIDTH+i],1);
        c->samples[l]=0;
        if (!c->bank[l][0]) continue;
        unsigned used=0;
        for (unsigned i=0;i<c->table[l].n_total_expert;i++) used+=c->route_hotness[l][i]!=0;
        if (used<=min) { best=l; min=used; }
    }
    return best;
}

static int q36_vk_autotomy_hottest(const void *a,const void *b) {
    const q36_vk_stream_entry *x=a,*y=b;
    unsigned i=q36_vk_stream_route_hotness_unlocked(x->layer,x->expert);
    unsigned j=q36_vk_stream_route_hotness_unlocked(y->layer,y->expert);
    return (i<j)-(i>j);
}

static uint64_t q36_vk_autotomy_demote(q36_vk_stream_cache *c,unsigned layer,uint64_t need) {
    unsigned step=Q36_VK_STREAM_CHUNK_SLOTS;
    uint64_t size=0,chunk=step*c->configured_expert_bytes;
    for (unsigned i=0;i<3;i++) size+=c->bank[layer][i]->bytes;
    unsigned n=0;
    q36_vk_stream_entry hot[2*Q36_VK_STREAM_MAX_EXPERTS];
    for (unsigned j=0;j<1+!!c->borrowed;j++) {
        unsigned l=j ? c->borrowed-1 : layer;
        q36_gpu_stream_expert_table *t=c->table+l;
        for (unsigned id=0;id<t->n_total_expert;id++)
            hot[n++]=(q36_vk_stream_entry){.valid=true,.layer=l,.expert=id,
                .gate_offset=t->gate_offset,.up_offset=t->up_offset,.down_offset=t->down_offset};
    }
    qsort(hot,n,sizeof(*hot),q36_vk_autotomy_hottest);
    unsigned keep=size>need ? (size-need)/chunk*step : 0;
    if (n>keep) n=keep;
    if (n>c->table[layer].n_total_expert) n=c->table[layer].n_total_expert;
    /* Compact in place, borrowed rows first in increasing source order.
     * This needs no extra allocation while the heap is under pressure. */
    unsigned rows=0;
    uint64_t offset[3]={0};
    for (unsigned j=0;j<1+!!c->borrowed;j++) {
        unsigned l=c->borrowed && !j ? c->borrowed-1 : layer;
        q36_gpu_stream_expert_table *t=c->table+l;
        uint64_t bytes[]={t->gate_expert_bytes,t->up_expert_bytes,t->down_expert_bytes};
        for (unsigned id=0;id<t->n_total_expert;id++) {
            unsigned k=rows;
            while (k<n && (hot[k].layer!=l || hot[k].expert!=id)) k++;
            if (k==n) continue;
            q36_vk_stream_entry tmp=hot[rows]; hot[rows]=hot[k]; hot[k]=tmp;
            for (unsigned i=0;i<3;i++) {
                q36_gpu_tensor *src=l==layer ? c->bank[l][i] : c->scratch[i];
                memmove(c->scratch[i]->data+offset[i],src->data+id*bytes[i],bytes[i]);
                offset[i]+=bytes[i];
            }
            rows++;
        }
    }
    for (unsigned i=0;i<3;i++) {
        q36_gpu_tensor_free(c->bank[layer][i]);
        c->bank[layer][i]=NULL;
    }
    c->resident-=1+!!c->borrowed;
    c->borrowed=0;
    memset(c->stage,0,sizeof(c->stage));
    if (!q36_vk_stream_cache_init_unlocked(c->table+layer)) return size;
    unsigned start=0;
    while (start<c->cap && c->chunks[start/step]) start+=step;
    memset(offset,0,sizeof(offset));
    c->cap=c->runtime_cap=c->budget;
    unsigned max=start+(n+step-1)/step*step;
    if (max && max<c->cap) c->cap=c->runtime_cap=max;
    for (unsigned i=0;i<n && start+i<c->cap;i++) {
        unsigned slot=start+i;
        if (i%step==0) {
            if (!q36_vk_stream_allocate_slot_unlocked(slot)) break;
            size-=chunk;
        }
        q36_vk_stream_entry *e=c->entry+slot;
        *e=hot[i];
        e->last_used=++c->clock;
        if (c->indexed) c->slot_of[e->layer][e->expert]=slot+1;
        q36_gpu_stream_expert_table *t=c->table+e->layer;
        uint64_t bytes[]={t->gate_expert_bytes,t->up_expert_bytes,t->down_expert_bytes};
        unsigned char *dst=q36_vk_stream_slot(slot);
        for (unsigned j=0;j<3;j++) {
            memcpy(dst,c->scratch[j]->data+offset[j],bytes[j]);
            offset[j]+=bytes[j];
            dst+=c->padded[j];
        }
    }
    return size;
}

uint64_t q36_gpu_autotomy_trim(uint64_t bytes) {
    q36_vk_stream_cache *c=&q36_vk_stream;
    uint64_t freed=q36_vk_autotomy_trim_slots(bytes);
    while (freed<bytes && c->resident) {
        unsigned layer=q36_vk_autotomy_cold_layer(c);
        if (layer==UINT32_MAX) break;
        freed+=q36_vk_autotomy_demote(c,layer,bytes-freed);
    }
    return freed;
}

static uint32_t q36_vk_stream_cache_cap(const q36_gpu_stream_expert_table *t) {
    pthread_mutex_lock(&q36_vk_mu);
    uint32_t cap = q36_vk_stream_cache_init_unlocked(t) ? q36_vk_stream.cap : 0;
    pthread_mutex_unlock(&q36_vk_mu);
    return cap;
}

static void q36_vk_stream_note_routes(const q36_gpu_stream_expert_table *t,
                                      const uint32_t *selected,
                                      uint64_t n_selected) {
    pthread_mutex_lock(&q36_vk_mu);
    q36_vk_stream_profile_record_unlocked(t, selected, n_selected);
    for (uint64_t i = 0; i < n_selected; i++) {
        if (selected[i] < t->n_total_expert) {
            q36_vk_stream_note_hotness_unlocked(t->layer, selected[i], 1u);
        }
    }
    pthread_mutex_unlock(&q36_vk_mu);
}

static bool q36_vk_stream_cache_prepare_i32(const q36_gpu_stream_expert_table *t,
                                            const int32_t *selected,
                                            const uint32_t *priorities,
                                            uint32_t n_selected,
                                            uint32_t *slot_map) {
    if (!selected || n_selected == 0) return false;
    if (slot_map) for (uint32_t i = 0; i < 256; i++) slot_map[i] = UINT32_MAX;
    bool selected_set[256] = {0};
    for (uint32_t i = 0; i < n_selected; i++) {
        if (selected[i] < 0 || (uint32_t)selected[i] >= t->n_total_expert)
            return false;
        selected_set[(uint32_t)selected[i]] = true;
    }

    pthread_mutex_lock(&q36_vk_mu);
    bool ok = q36_vk_stream_cache_init_unlocked(t);
    q36_vk_stream_miss miss[256];
    uint32_t n_miss = 0;
    bool need_flush = false;
    const bool *protect = q36_vk_stream_protect_selected() ? selected_set : NULL;
    for (uint32_t i = 0; ok && i < n_selected; i++) {
        uint32_t priority = priorities ? priorities[i] : 1u;
        ok = q36_vk_stream_cache_prepare_one_unlocked(t, (uint32_t)selected[i], priority,
                                                      protect, slot_map,
                                                      miss, &n_miss, &need_flush);
    }
    ok = q36_vk_stream_cache_finish_unlocked(t, miss, n_miss, need_flush, ok);
    pthread_mutex_unlock(&q36_vk_mu);
    return ok;
}

static const q36_gpu_tensor *q36_vk_stream_weight_tensor_unlocked(q36_vk_stream_part part) {
    if (q36_vk_stream.cap == 0) return NULL;
    if (part == Q36_VK_STREAM_PART_GATE) return q36_vk_stream.gate;
    if (part == Q36_VK_STREAM_PART_UP) return q36_vk_stream.up;
    if (part == Q36_VK_STREAM_PART_DOWN) return q36_vk_stream.down;
    return NULL;
}

static const q36_gpu_tensor *q36_vk_stream_scale_tensor_unlocked(q36_vk_stream_part part) {
    if (q36_vk_stream.cap == 0) return NULL;
    if (part == Q36_VK_STREAM_PART_GATE) return q36_vk_stream.gate_scales;
    if (part == Q36_VK_STREAM_PART_UP) return q36_vk_stream.up_scales;
    if (part == Q36_VK_STREAM_PART_DOWN) return q36_vk_stream.down_scales;
    return NULL;
}

static int q36_vk_descriptor_for_tensor(const q36_gpu_tensor *tensor, VkDescriptorBufferInfo *info) {
    uint64_t root_offset = 0;
    q36_gpu_tensor *root = q36_gpu_tensor_root(tensor, &root_offset);
    if (!root || !root->buffer) return 0;
    uint64_t range = tensor->bytes ? q36_round_up_u64(tensor->bytes, 4) : 1;
    if (root_offset > root->alloc_bytes) return 0;
    if (range > root->alloc_bytes - root_offset) range = root->alloc_bytes - root_offset;
    if (range == 0) range = 1;
    if (range > q36_vk.props.limits.maxStorageBufferRange) {
        fprintf(stderr,"q36: Vulkan buffer of %" PRIu64 " bytes exceeds device limit of %u\n",
                range,q36_vk.props.limits.maxStorageBufferRange);
        return 0;
    }
    *info = (VkDescriptorBufferInfo){
        .buffer = root->buffer,
        .offset = root_offset,
        .range = range,
    };
    return 1;
}

static int q36_vk_alloc_descriptor_unlocked(q36_vk_kernel *k, VkDescriptorSet *set) {
    VkDescriptorSetAllocateInfo ai = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
        .descriptorPool = q36_vk.descriptor_pool,
        .descriptorSetCount = 1,
        .pSetLayouts = &k->set_layout,
    };
    VkResult rc = vkAllocateDescriptorSets(q36_vk.device, &ai, set);
    if (rc == VK_SUCCESS) return 1;
    /* The pool's live sets belong to the open batch; rotate to the next
     * ring slot (its pool was reset when its fence completed). */
    if (!q36_vk_submit_eager_unlocked(false)) return 0;
    ai.descriptorPool = q36_vk.descriptor_pool;
    rc = vkAllocateDescriptorSets(q36_vk.device, &ai, set);
    return rc == VK_SUCCESS;
}

static int q36_vk_run_unlocked(
        const char                 *op,
        q36_vk_kernel              *kernel,
        const q36_gpu_tensor *const *bindings,
        const void                 *push,
        uint32_t                    push_bytes,
        uint32_t                    groups_x,
        uint32_t                    groups_y,
        uint32_t                    groups_z) {
    const char *prof_op = q36_vk_prof_op_name(op);
    uint64_t prof_t0 = q36_vk_now_ns();
    uint64_t groups_total = (uint64_t)groups_x * groups_y * groups_z;
    if (!q36_vk_kernel_init(kernel)) return 0;
    if (push_bytes != kernel->push_bytes) return 0;
    if (q36_vk.prof_kernel && q36_vk.query_pool && q36_vk_prof_query_count + 2u > Q36_VK_PROF_QUERY_CAP) {
        if (!q36_vk_flush_reason_unlocked("submit_wait_query_pool")) return 0;
    }

    VkDescriptorBufferInfo infos[16];
    VkWriteDescriptorSet writes[16];
    for (uint32_t i = 0; i < kernel->bindings; i++) {
        if (!q36_vk_descriptor_for_tensor(bindings[i], &infos[i])) return 0;
    }

    VkDescriptorSet set = VK_NULL_HANDLE;
    if (!q36_vk.push_descriptors && !q36_vk_alloc_descriptor_unlocked(kernel, &set)) return 0;
    for (uint32_t i = 0; i < kernel->bindings; i++) {
        writes[i] = (VkWriteDescriptorSet){
            .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
            .dstSet = set,
            .dstBinding = i,
            .descriptorCount = 1,
            .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
            .pBufferInfo = &infos[i],
        };
    }
    if (!q36_vk.push_descriptors) vkUpdateDescriptorSets(q36_vk.device, kernel->bindings, writes, 0, NULL);

    /* Record into the open batch; submission happens at the next host read
     * (q36_vk_flush_unlocked).  One reusable command buffer and fence are
     * enough because the flush always waits before recording resumes. */
    VkCommandBuffer cmd;
    if (!q36_vk_begin_batch_unlocked(&cmd)) return 0;
    q36_vk_access access[16];
    for (uint32_t i = 0; i < kernel->bindings; i++) {
        access[i]=(q36_vk_access){q36_gpu_tensor_root(bindings[i],NULL),
            infos[i].offset,infos[i].offset+infos[i].range};
    }
    {
        /* Barrier only on a real hazard against work recorded since the
         * last barrier - including work in earlier eager-submitted buffers,
         * which executes in submission order and is still covered by a
         * barrier recorded here. Independent dispatches overlap. */
        bool need_barrier = q36_vk_hazard_all;
        for (uint32_t i = 0; !need_barrier && i < kernel->bindings; i++) {
            if (access[i].root->weight_only) continue;
            if (q36_vk_hazard_in(q36_vk_hazard_written, q36_vk_hazard_written_n, access[i])) need_barrier = true;
            else if (((kernel->write_mask >> i) & 1u) &&
                     q36_vk_hazard_in(q36_vk_hazard_read, q36_vk_hazard_read_n, access[i])) need_barrier = true;
        }
        if (need_barrier) q36_vk_hazard_barrier(cmd);
    }
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, kernel->pipeline);
    if (q36_vk.push_descriptors)
        q36_vk.push_descriptor_set(cmd,VK_PIPELINE_BIND_POINT_COMPUTE,kernel->layout,0,kernel->bindings,writes);
    else vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, kernel->layout, 0, 1, &set, 0, NULL);
    if (push_bytes) vkCmdPushConstants(cmd, kernel->layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, push_bytes, push);
    uint32_t query0 = UINT32_MAX;
    if (q36_vk.prof_kernel && q36_vk.query_pool && q36_vk_prof_query_count + 2u <= Q36_VK_PROF_QUERY_CAP) {
        query0 = q36_vk_prof_query_count;
        q36_vk_prof_query_count += 2u;
        q36_vk_prof_query_path[query0 / 2u] = kernel->path;
        q36_vk_prof_query_op[query0 / 2u] = prof_op;
        q36_vk_prof_query_groups[query0 / 2u] = groups_total;
        vkCmdResetQueryPool(cmd, q36_vk.query_pool, query0, 2);
        vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, q36_vk.query_pool, query0);
    }
    vkCmdDispatch(cmd, groups_x, groups_y, groups_z);
    if (query0 != UINT32_MAX) {
        vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, q36_vk.query_pool, query0 + 1u);
    }
    for (uint32_t i = 0; i < kernel->bindings; i++) {
        access[i].root->last_use_seq = q36_vk_submit_seq + 1;
        if ((kernel->write_mask >> i) & 1u) {
            access[i].root->write_gen++;
            q36_vk_hazard_add(q36_vk_hazard_written, &q36_vk_hazard_written_n, access[i]);
        } else {
            q36_vk_hazard_add(q36_vk_hazard_read, &q36_vk_hazard_read_n, access[i]);
        }
    }
    q36_vk_prof_dispatches++;
    {
        uint64_t record_ns = q36_vk_now_ns() - prof_t0;
        q36_vk_prof_record_ns += record_ns;
        q36_vk_prof_op_add(prof_op, 1, 0, groups_total, record_ns, 0, 0, 0);
    }
    if (++q36_vk_batch_count >= q36_vk_batch_limit) return q36_vk_submit_eager_unlocked(false);
    return 1;
}

static bool q36_vk_has_extension(VkPhysicalDevice device, const char *name) {
    uint32_t count=0;
    if (vkEnumerateDeviceExtensionProperties(device,NULL,&count,NULL)!=VK_SUCCESS) return false;
    VkExtensionProperties *extensions=calloc(count,sizeof(*extensions));
    if (!extensions) return false;
    bool found=false;
    if (vkEnumerateDeviceExtensionProperties(device,NULL,&count,extensions)==VK_SUCCESS)
        for (uint32_t i=0; i<count; i++) if (!strcmp(extensions[i].extensionName,name)) found=true;
    free(extensions);
    return found;
}

int q36_gpu_init(void) {
    pthread_mutex_lock(&q36_vk_mu);
    if (q36_vk.ready) {
        pthread_mutex_unlock(&q36_vk_mu);
        return 1;
    }

    memset(&q36_vk, 0, sizeof(q36_vk));
    if (!getcwd(q36_vk.shader_root, sizeof(q36_vk.shader_root)))
        q36_vk.shader_root[0] = '\0';
    q36_vk.prof_ops = getenv("Q36_VK_PROF_OP") || getenv("Q36_VK_PROF") || getenv("Q36_VK_PROF_KERNEL");
    /* write_mask marks the bindings each shader writes; the lazy-flush
     * tracker uses it so host reads of input-only tensors do not submit
     * the open batch. */
    q36_vk.matmul_f16 = Q36_VK_KERNEL("vulkan/matmul_f16.spv", 3, 16, 1u << 2);
    q36_vk.matmul_bf16 = Q36_VK_KERNEL("vulkan/matmul_bf16.spv", 3, 16, 1u << 2);
    q36_vk.matmul_bf16_fast = Q36_VK_KERNEL("vulkan/matmul_bf16_fast.spv", 3, 16, 1u << 2);
    q36_gdn_front = Q36_VK_KERNEL("vulkan/gdn_front.spv", 12, 24, 1u | (15u << 8));
    q36_gdn_front_bf16 = Q36_VK_KERNEL("vulkan/gdn_front_bf16.spv", 12, 24, 1u | (15u << 8));
    q36_gdn_front_batch = Q36_VK_KERNEL("vulkan/gdn_front_batch.spv",12,28,1u | (15u << 8));
    q36_gdn_front_batch_bf16 = Q36_VK_KERNEL("vulkan/gdn_front_batch_bf16.spv",12,28,1u | (15u << 8));
    q36_vk.vision_matmul_f16 = Q36_VK_KERNEL("vulkan/vision_matmul_f16.spv", 3, 16, 1u << 2);
    q36_vk.muse_vision_mm = Q36_VK_KERNEL("vulkan/muse_vision_mm.spv", 3, 32, 1u << 2);
    q36_vk.muse_vision_attn = Q36_VK_KERNEL("vulkan/muse_vision_attn.spv", 2, 12, 1u << 1);
    q36_vk.vision_attention = Q36_VK_KERNEL("vulkan/vision_attention.spv", 2, 8, 1u << 1);
    for (uint32_t i = 0; i < 43; i++) {
        q36_vk.stream_matvec[i] = Q36_VK_KERNEL("vulkan/stream_matvec.spv", 4, 20, 1u << 2);
        q36_vk.stream_matvec[i].tokens = i;
    }
    q36_vk.flash_bf16_rows=Q36_VK_KERNEL("vulkan/flash_bf16_r4.spv",3,20,4);
    q36_vk.flash_bf16_pair=Q36_VK_KERNEL("vulkan/flash_bf16_pair.spv",3,20,4);
    q36_vk.flash_hc_down_pair=Q36_VK_KERNEL("vulkan/flash_hc_down_pair.spv",5,20,20);
    q36_vk.qwen4_router=Q36_VK_KERNEL("vulkan/qwen4_router.spv",6,32,1);
    q36_vk.qwen4_router.tokens=24;
    q36_vk.flash_iq4_nl_tile=Q36_VK_KERNEL("vulkan/flash_iq4_nl_tile.spv",4,20,4);
    for (uint32_t i=0; i<2; i++) {
        q36_vk.stream_q8_tile[i]=Q36_VK_KERNEL("vulkan/stream_q8_dot_tile.spv",3,20,4);
        q36_vk.stream_q8_tile[i].tokens=i ? 8 : 20;
    }
    const uint32_t small_ops[3]={1,2,13};
    for (uint32_t i=0; i<3; i++) {
        q36_vk.qwen4_small[i]=Q36_VK_KERNEL("vulkan/qwen4_ops64.spv",6,32,1);
        q36_vk.qwen4_small[i].tokens=small_ops[i]+1;
    }
    q36_vk.qwen4_delta=Q36_VK_KERNEL("vulkan/qwen4_delta.spv",6,12,33);
    q36_vk.qwen4_delta_verify=Q36_VK_KERNEL("vulkan/qwen4_delta_verify.spv",7,12,97);
    q36_vk.flash_delta=Q36_VK_KERNEL("vulkan/flash_delta.spv",6,12,33);
    q36_vk.flash_hc_down = Q36_VK_KERNEL("vulkan/flash_hc_down.spv",5,20,(1u<<2)|(1u<<4));
    q36_vk.flash_silu_q8 = Q36_VK_KERNEL("vulkan/flash_silu_q8.spv",3,4,1u<<2);
    q36_vk.qwen4_hc_quant=Q36_VK_KERNEL("vulkan/qwen4_hc_quant.spv",3,12,6);
    q36_vk.qwen4_routed_quant=Q36_VK_KERNEL("vulkan/qwen4_hc_quant.spv",3,12,2);
    q36_vk.qwen4_routed_quant.tokens=1;
    q36_vk.qwen4_hc_up=Q36_VK_KERNEL("vulkan/qwen4_hc_up.spv",5,16,4);
    q36_vk.qwen4_hc_up.tokens=Q36_VK_INK_ALT_WEIGHT+64*256+12;
    q36_vk.qwen4_hc_precise_quant=Q36_VK_KERNEL("vulkan/qwen4_hc_precise_quant.spv",3,12,6);
    q36_vk.qwen4_hc_precise_up=Q36_VK_KERNEL("vulkan/qwen4_hc_precise_up.spv",5,16,4);
    q36_vk.qwen4_hc_precise_up.tokens=q36_vk.qwen4_hc_up.tokens;
    q36_vk.qwen4_hc_q8_quant=Q36_VK_KERNEL("vulkan/qwen4_hc_q8_quant.spv",3,12,6);
    for (unsigned i=0;i<4;i++) {
        q36_vk.qwen4_hc_q8_up[i]=Q36_VK_KERNEL("vulkan/qwen4_hc_q8_up.spv",5,16,4);
        q36_vk.qwen4_hc_q8_up[i].tokens=1u<<i;
    }
    q36_vk.hc_batch_quant=Q36_VK_KERNEL("vulkan/hc_batch_quant.spv",2,0,2);
    q36_vk.hc_batch_projection=Q36_VK_KERNEL("vulkan/hc_batch_projection.spv",3,8,4);
    q36_vk.qwen4_expert_pack=Q36_VK_KERNEL("vulkan/qwen4_expert_pack.spv",3,12,1u<<2);
    q36_vk.flash_copy = Q36_VK_KERNEL("vulkan/flash_copy.spv",2,12,1u<<1);
    q36_vk.flash_quantize_compact = Q36_VK_KERNEL("vulkan/flash_quantize_compact.spv",2,12,1u<<1);
    for (uint32_t i = 0; i < 32; i++) {
        q36_vk.flash_bf16_batch[i] = Q36_VK_KERNEL("vulkan/flash_bf16_batch.spv",3,20,1u<<2);
        q36_vk.flash_bf16_batch[i].tokens = i+1;
    }
    for (uint32_t i = 0; i < 43; i++) {
        q36_vk.flash_matvec_batch[i] = Q36_VK_KERNEL("vulkan/flash_matvec_batch.spv",4,20,1u<<2);
        q36_vk.flash_matvec_batch[i].tokens = i;
    }
    for (uint32_t i = 0; i < 2; i++) {
        q36_vk.flash_q8_batch[i] = Q36_VK_KERNEL("vulkan/flash_q8_batch.spv",3,20,1u<<2);
        q36_vk.flash_q8_batch[i].tokens = i == 0 ? 20 : 8;
    }
    for (unsigned i=0;i<2;i++) {
        q36_vk.qwen4_shared_q8[i]=Q36_VK_KERNEL("vulkan/qwen4_shared_q8.spv",4,16,4);
        q36_vk.qwen4_shared_q8[i].tokens=i ? 8 : 1;
        q36_vk.qwen4_shared_q8_pair[i]=Q36_VK_KERNEL("vulkan/qwen4_shared_q8_pair.spv",4,16,4);
        q36_vk.qwen4_shared_q8_pair[i].tokens=i+1;
    }
    for (unsigned i=0;i<7;i++) {
        q36_vk.qwen4_q8[i]=Q36_VK_KERNEL("vulkan/qwen4_q8.spv",3,16,4);
        q36_vk.qwen4_q8[i].tokens=i+2;
    }
    q36_vk.qwen4_q8_wide=Q36_VK_KERNEL("vulkan/qwen4_q8_wide.spv",3,16,4);
    q36_vk.qwen4_q8_wide.tokens=8;
    q36_vk.qwen4_q8_packed_wide=q36_vk.qwen4_q8_wide;
    q36_vk.qwen4_q8_packed_wide.path="vulkan/qwen4_q8_packed_wide.spv";
    q36_vk.qwen4_hc_q8_batch=q36_vk.qwen4_q8_packed_wide;
    q36_vk.qwen4_hc_q8_batch.tokens=16;
    for (unsigned i=0;i<7;i++) {
        q36_vk.qwen4_q8_packed[i]=q36_vk.qwen4_q8[i];
        q36_vk.qwen4_q8_packed[i].path="vulkan/qwen4_q8_packed_batch.spv";
    }
    for (unsigned packed=0;packed<2;packed++) for (unsigned n=1;n<=2;n++) {
        q36_vk_kernel *k=&q36_vk.qwen4_q8_direct[packed][n-1];
        *k=Q36_VK_KERNEL(packed ? "vulkan/qwen4_q8_packed_pair.spv" : "vulkan/qwen4_q8_pair.spv",3,16,4);
        k->tokens=n;
    }
    const unsigned q8_blocks[]={8,16,64,128,256};
    for (unsigned i=0;i<5;i++) {
        q36_vk.qwen4_q8_decode[i]=Q36_VK_KERNEL(i>=2 ? "vulkan/qwen4_q8_decode256.spv" : "vulkan/qwen4_q8_decode64.spv",3,16,4);
        q36_vk.qwen4_q8_decode[i].tokens=q8_blocks[i];
        q36_vk.qwen4_q8_packed_decode[i]=q36_vk.qwen4_q8_decode[i];
        q36_vk.qwen4_q8_packed_decode[i].path=i>=2 ? "vulkan/qwen4_q8_packed_decode256.spv" : "vulkan/qwen4_q8_packed_decode64.spv";
    }
    q36_vk.qwen4_hc_q8_decode[0]=q36_vk.qwen4_q8_decode[0];
    q36_vk.qwen4_hc_q8_decode[0].path="vulkan/qwen4_hc_q8_decode64.spv";
    q36_vk.qwen4_hc_q8_decode[1]=q36_vk.qwen4_q8_decode[4];
    q36_vk.qwen4_hc_q8_decode[1].path="vulkan/qwen4_hc_q8_decode256.spv";
    for (unsigned span=0;span<2;span++) for (unsigned fmt=0;fmt<10;fmt++) {
        q36_vk_kernel *k=&q36_vk.qwen4_attention[span][fmt];
        *k=Q36_VK_KERNEL("vulkan/qwen4_ops.spv",6,32,1);
        k->tokens=1+(span ? 32 : 12)+64*(fmt+1);
    }
    q36_vk.flash_quantize = Q36_VK_KERNEL("vulkan/flash_quantize.spv",2,12,1u<<1);
    for (unsigned i=0;i<3;i++) {
        q36_vk.qwen4_gate_up[i]=Q36_VK_KERNEL("vulkan/qwen4_gate_up.spv",7,20,(1u<<2)|(1u<<6));
        q36_vk.qwen4_gate_up[i].tokens=i==2 ? 22 : 16+i;
    }
    q36_vk.qwen4_down[0]=Q36_VK_KERNEL("vulkan/qwen4_iq2_down.spv",5,20,1u<<2);
    q36_vk.qwen4_down[1]=Q36_VK_KERNEL("vulkan/qwen4_iq3_down.spv",5,16,1u<<2);
    q36_vk.flash_iq2[0] = Q36_VK_KERNEL("vulkan/flash_iq2.spv",5,20,1u<<2);
    q36_vk.flash_iq2[1] = Q36_VK_KERNEL("vulkan/flash_iq2_s.spv",5,20,1u<<2);
    q36_vk.flash_iq4_nl = Q36_VK_KERNEL("vulkan/flash_iq4_nl.spv",4,20,1u<<2);
    q36_vk.flash_q2 = Q36_VK_KERNEL("vulkan/flash_q2.spv",4,20,1u<<2);
    for (uint32_t i=0; i<35; i++) {
        q36_vk.qwen4_ops[i]=Q36_VK_KERNEL("vulkan/qwen4_ops.spv",6,32,63);
        q36_vk.qwen4_ops[i].tokens=i;
    }
    q36_vk.stream_bf16 = Q36_VK_KERNEL("vulkan/stream_bf16.spv", 3, 20, 1u << 2);
    q36_vk.stream_bf16_split = Q36_VK_KERNEL("vulkan/stream_bf16_split.spv", 3, 20, 1u << 2);
    q36_vk.stream_q2_0 = Q36_VK_KERNEL("vulkan/stream_q2_0.spv", 3, 20, 1u << 2);
    for (uint32_t i = 0; i < 2; i++) {
        q36_vk.stream_q8_dot[i] = Q36_VK_KERNEL("vulkan/stream_q8_dot.spv",3,20,1u << 2);
        q36_vk.stream_q8_dot[i].tokens = i == 0 ? 20 : 8;
    }
    q36_vk.matmul_f32 = Q36_VK_KERNEL("vulkan/matmul_f32.spv", 3, 16, 1u << 2);
    q36_vk.matmul_f32_fast = Q36_VK_KERNEL("vulkan/matmul_f32_fast.spv", 3, 16, 1u << 2);
    q36_vk.matmul_f32_batch = Q36_VK_KERNEL("vulkan/matmul_f32_batch.spv", 3, 16, 1u << 2);
    q36_vk.matmul_f32_pair=q36_vk.matmul_f32_batch;
    q36_vk.matmul_f32_pair.tokens=2;
    q36_vk.add = Q36_VK_KERNEL("vulkan/add.spv", 3, 4, 1u << 2);
    q36_vk.directional_steering = Q36_VK_KERNEL("vulkan/directional_steering.spv", 2, 16, 1u << 0);
    q36_vk.rms_norm = Q36_VK_KERNEL("vulkan/rms_norm.spv", 3, 12, 1u << 2);
    q36_vk.add_rms_norm = Q36_VK_KERNEL("vulkan/add_rms_norm.spv", 5, 8, (1u << 3) | (1u << 4));
    q36_vk.rms_norm_partial = Q36_VK_KERNEL("vulkan/rms_norm_partial.spv", 4, 12, 1u << 3);
    q36_vk.add_rms_norm_partial = Q36_VK_KERNEL("vulkan/add_rms_norm_partial.spv", 4, 12,
                                               (1u << 2) | (1u << 3));
    q36_vk.rms_norm_finish = Q36_VK_KERNEL("vulkan/rms_norm_finish.spv", 4, 12, 1u << 3);
    q36_vk.rms_norm_finish_q8_k = Q36_VK_KERNEL("vulkan/rms_norm_finish_q8_k.spv", 5, 12,
                                               (1u << 3) | (1u << 4));
    q36_vk.add_rms_norm_q8_k = Q36_VK_KERNEL("vulkan/add_rms_norm_q8_k.spv", 6, 8,
                                            (1u << 3) | (1u << 4) | (1u << 5));
    q36_vk.swiglu = Q36_VK_KERNEL("vulkan/swiglu.spv", 3, 12, 1u << 2);
    q36_vk.swiglu_q8_k = Q36_VK_KERNEL("vulkan/swiglu_q8_k.spv", 4, 20,
                                        (1u << 2) | (1u << 3));
    q36_vk.rope = Q36_VK_KERNEL("vulkan/rope_qwen.spv", 1, 16, 1u << 0);
    q36_vk.rope_mrope = Q36_VK_KERNEL("vulkan/rope_qwen_mrope.spv", 2, 12, 1u << 0);
    q36_vk.rms_norm_rope = Q36_VK_KERNEL("vulkan/rms_norm_rope_qwen.spv", 3, 24, 1u << 2);
    q36_vk.rms_norm_rope_kv = Q36_VK_KERNEL("vulkan/rms_norm_rope_kv_qwen.spv", 5, 24,
                                            (1u << 2) | (1u << 4));
    q36_vk.top2 = Q36_VK_KERNEL("vulkan/top2.spv", 3, 16, (1u << 1) | (1u << 2));
    q36_vk.mtp_head_mask = Q36_VK_KERNEL("vulkan/mtp_head_mask.spv", 3, 8, 1u << 0);
    q36_vk.mtp_head_q8 = Q36_VK_KERNEL("vulkan/mtp_head_q8.spv", 4, 20, 1u << 2);
    q36_vk.mtp_head_q5k = Q36_VK_KERNEL("vulkan/mtp_head_q5k.spv", 4, 28, 1u << 2);
    q36_vk.mtp_head_iq4_xs = Q36_VK_KERNEL("vulkan/mtp_head_iq4_xs.spv", 4, 16, 1u << 2);
    q36_vk.copy_rows = Q36_VK_KERNEL("vulkan/copy_rows.spv", 2, 20, 1u << 1);
    q36_vk.recur_window = Q36_VK_KERNEL("vulkan/recur_window.spv", 3, 12, (1u << 0) | (1u << 2));
    q36_vk.conv_silu = Q36_VK_KERNEL("vulkan/conv_silu.spv", 3, 12, 1u << 2);
    q36_vk.recur_conv_silu_decode = Q36_VK_KERNEL("vulkan/recur_conv_silu_decode.spv", 4, 12,
                                                   (1u << 0) | (1u << 3));
    q36_vk.recur_norm_gate = Q36_VK_KERNEL("vulkan/recur_norm_gate.spv", 3, 12, 1u << 0);
    q36_vk.recur_norm_gate_q8_k = Q36_VK_KERNEL(
        "vulkan/recur_norm_gate_q8_k.spv", 4, 8, (1u << 0) | (1u << 3));
    q36_vk.delta_qk = Q36_VK_KERNEL("vulkan/delta_qk.spv", 3, 24, (1u << 1) | (1u << 2));
    q36_vk.delta_qkv = Q36_VK_KERNEL("vulkan/delta_qkv.spv", 4, 24,
                                     (1u << 1) | (1u << 2) | (1u << 3));
    q36_vk.delta_gates = Q36_VK_KERNEL("vulkan/delta_gates.spv", 5, 8, 1u << 4);
    q36_vk.quantize_q8_0 = Q36_VK_KERNEL("vulkan/quantize_q8_0.spv", 2, 12, 1u << 1);
    q36_vk.q8_residual_quant=Q36_VK_KERNEL("vulkan/q8_residual_quant.spv",2,12,2);
    q36_vk.nc_act_q8 = Q36_VK_KERNEL("vulkan/nemochonk_act_q8.spv", 2, sizeof(q36_vk_nc_act_push), 1u << 1);
    q36_vk.quantize_q8_k = Q36_VK_KERNEL("vulkan/quantize_q8_k.spv", 2, 12, 1u << 1);
    q36_vk.matmul_q8_0 = Q36_VK_KERNEL("vulkan/matmul_q8_0.spv", 3, 20, 1u << 2);
    q36_vk.matmul_q8_0_q36 = Q36_VK_KERNEL("vulkan/matmul_q8_0_q36.spv", 3, 20, 1u << 2);
    q36_vk.matmul_q8_0_f32b = Q36_VK_KERNEL("vulkan/matmul_q8_0_f32b.spv", 3, 20, 1u << 2);
    q36_vk.matmul_q8_0_f32b_pair = Q36_VK_KERNEL("vulkan/matmul_q8_0_f32b_pair.spv", 5, 20,
                                                 (1u << 3) | (1u << 4));
    q36_vk.shared_gate_up_decode = Q36_VK_KERNEL("vulkan/shared_gate_up_decode.spv", 4, 16, 1u << 3);
    for (unsigned i = 0; i < 7; i++) {
        q36_vk.shared_gate_up_verify[i] = Q36_VK_KERNEL("vulkan/shared_gate_up_verify.spv", 4, 16, 1u << 3);
        q36_vk.shared_down_verify[i] = Q36_VK_KERNEL("vulkan/shared_down_verify.spv", 4, 12, 1u << 3);
        q36_vk.shared_gate_up_verify[i].tokens = i + 2u;
        q36_vk.shared_down_verify[i].tokens = i + 2u;
    }
    q36_vk.shared_down_tail_decode = Q36_VK_KERNEL("vulkan/shared_down_tail_decode.spv", 4, 12, 1u << 3);
    q36_vk.matmul_q8_0_mm = Q36_VK_KERNEL("vulkan/matmul_q8_0_mm.spv", 3, 20, 1u << 2);
    q36_vk.matmul_q8_0_mm_small = Q36_VK_KERNEL("vulkan/matmul_q8_0_mm_small.spv", 3, 20, 1u << 2);
    q36_vk.matmul_q8_0_mm_f16 = Q36_VK_KERNEL("vulkan/matmul_q8_0_mm_f16.spv", 3, 20, 1u << 2);
    q36_vk.matmul_q8_0_mm_f16_wide = Q36_VK_KERNEL("vulkan/matmul_q8_0_mm_f16_wide.spv", 3, 20, 1u << 2);
    q36_vk.matmul_q8_0_mm_f16_wide128 = Q36_VK_KERNEL("vulkan/matmul_q8_0_mm_f16_wide128.spv", 3, 20, 1u << 2);
    q36_vk.matmul_q8_0_mm_f16_out32 = Q36_VK_KERNEL("vulkan/matmul_q8_0_mm_f16_out32.spv", 3, 20, 1u << 2);
    q36_vk.matmul_q8_0_f32b_nx = Q36_VK_KERNEL("vulkan/matmul_q8_0_f32b_nx.spv", 3, 20, 1u << 2);
    q36_vk.matmul_q8_0_prefill_exact = Q36_VK_KERNEL("vulkan/matmul_q8_0_prefill_exact.spv", 3, 20, 1u << 2);
    q36_vk_verify_kernels(q36_vk.matmul_q8_0_verify, "vulkan/matmul_q8_0_verify.spv", 3, 20);
    q36_vk.matmul_q8_0_decode = Q36_VK_KERNEL("vulkan/matmul_q8_0_decode.spv", 3, 20, 1u << 2);
    q36_vk.matmul_q8_0_decode_q36 = Q36_VK_KERNEL("vulkan/matmul_q8_0_decode_q36.spv", 3, 20, 1u << 2);
    q36_vk.matmul_q8_0_decode_b64 = Q36_VK_KERNEL("vulkan/matmul_q8_0_decode_b64.spv", 3, 20, 1u << 2);
    q36_vk.matmul_kquant = Q36_VK_KERNEL("vulkan/matmul_kquant.spv", 3, 28, 1u << 2);
    q36_vk.matmul_q5k_mmq = Q36_VK_KERNEL("vulkan/matmul_q5k_mmq.spv", 3, 16, 1u << 2);
    q36_vk.matmul_q6k_mmq = Q36_VK_KERNEL("vulkan/matmul_q6k_mmq.spv", 3, 16, 1u << 2);
    q36_vk.matmul_q5k_mmq_fast = Q36_VK_KERNEL("vulkan/matmul_q5k_mmq_fast.spv", 3, 16, 1u << 2);
    q36_vk.matmul_q6k_mmq_fast = Q36_VK_KERNEL("vulkan/matmul_q6k_mmq_fast.spv", 3, 16, 1u << 2);
    q36_vk.delta_net = Q36_VK_KERNEL("vulkan/delta_net.spv", 6, 12, (1u << 0) | (1u << 5));
    q36_vk.delta_net_fast = Q36_VK_KERNEL("vulkan/delta_net_fast.spv", 6, 12, (1u << 0) | (1u << 5));
    q36_vk.delta_net_cols = Q36_VK_KERNEL("vulkan/delta_net_cols.spv", 6, 16, (1u << 0) | (1u << 5));
    q36_vk.delta_net_cols_f16 = Q36_VK_KERNEL("vulkan/delta_net_cols_f16.spv", 6, 16, (1u << 0) | (1u << 5));
    q36_vk.delta_net_decode = Q36_VK_KERNEL("vulkan/delta_net_decode.spv", 6, 12, (1u << 0) | (1u << 5));
    q36_vk.delta_net_decode_reg = Q36_VK_KERNEL("vulkan/delta_net_decode_reg.spv", 6, 12, (1u << 0) | (1u << 5));
    q36_vk.delta_net_decode_reg_f16 = Q36_VK_KERNEL("vulkan/delta_net_decode_reg_f16.spv", 6, 12, (1u << 0) | (1u << 5));
    q36_vk.delta_net_verify_reg_f16 = Q36_VK_KERNEL("vulkan/delta_net_verify_reg_f16.spv", 6, 12, (1u << 0) | (1u << 5));
    q36_vk.delta_net_verify_from = Q36_VK_KERNEL("vulkan/delta_net_verify_from.spv", 7, 12, (1u << 0) | (1u << 5));
    q36_vk.delta_net_verify_from_f16 = Q36_VK_KERNEL("vulkan/delta_net_verify_from_f16.spv", 7, 12, (1u << 0) | (1u << 5));
    q36_vk.delta_net_replay_from = Q36_VK_KERNEL("vulkan/delta_net_verify_from.spv", 7, 12, 1u << 0);
    q36_vk.delta_net_replay_from_f16 = Q36_VK_KERNEL("vulkan/delta_net_verify_from_f16.spv", 7, 12, 1u << 0);
    /* Specialize constant 0 for rollback, which only needs the final state. */
    q36_vk.delta_net_replay_from.tokens = 1;
    q36_vk.delta_net_replay_from_f16.tokens = 1;
    q36_vk.attn_scores = Q36_VK_KERNEL("vulkan/attn_scores.spv", 3, 28, 1u << 2);
    q36_vk.attn_post = Q36_VK_KERNEL("vulkan/attn_post.spv", 4, 28, (1u << 0) | (1u << 3));
    q36_vk.attn_reduce = Q36_VK_KERNEL("vulkan/attn_reduce.spv", 4, 28, 1u << 3);
    q36_vk.attn_decode_fused = Q36_VK_KERNEL("vulkan/attn_decode_fused.spv", 6, 40, 1u << 5);
    q36_vk.attn_decode_split = Q36_VK_KERNEL("vulkan/attn_decode_split.spv", 5, 40, 1u << 4);
    q36_vk.attn_decode_gqa6 = Q36_VK_KERNEL("vulkan/attn_decode_gqa6.spv", 5, 40, 1u << 4);
    q36_vk.attn_decode_gqa8 = Q36_VK_KERNEL("vulkan/attn_decode_gqa8.spv", 5, 40, 1u << 4);
    q36_vk.attn_decode_gqa8_q4 = Q36_VK_KERNEL("vulkan/attn_decode_gqa8_q4.spv", 5, 40, 1u << 4);
    q36_vk.attn_decode_gqa6_q4 = Q36_VK_KERNEL("vulkan/attn_decode_gqa6_q4.spv", 5, 40, 1u << 4);
    q36_vk.attn_prefill_qtile = Q36_VK_KERNEL("vulkan/attn_prefill_qtile.spv", 5, 48, 1u << 4);
    q36_vk.attn_prefill_qtile2 = Q36_VK_KERNEL("vulkan/attn_prefill_qtile2.spv", 5, 48, 1u << 4);
    q36_vk.attn_prefill_qtile1_gqa6 = Q36_VK_KERNEL("vulkan/attn_prefill_qtile1_gqa6.spv", 5, 48, 1u << 4);
    q36_vk.attn_prefill_qtile1_gqa8 = Q36_VK_KERNEL("vulkan/attn_prefill_qtile1_gqa8.spv", 5, 48, 1u << 4);
    q36_vk.attn_prefill_qtile1_gqa6_q4 = Q36_VK_KERNEL("vulkan/attn_prefill_qtile1_gqa6_q4.spv", 5, 48, 1u << 4);
    q36_vk.attn_prefill_qtile2_gqa6 = Q36_VK_KERNEL("vulkan/attn_prefill_qtile2_gqa6.spv", 5, 48, 1u << 4);
    q36_vk.attn_combine = Q36_VK_KERNEL("vulkan/attn_combine.spv", 4, 32, 1u << 3);
    q36_vk.moe_gate_up_iq4_xs = Q36_VK_KERNEL("vulkan/moe_gate_up_iq4_xs.spv", 8, 28, 1u << 6);
    q36_vk.moe_gate_up = Q36_VK_KERNEL("vulkan/moe_gate_up.spv", 8, 28, 1u << 6);
    q36_vk.router_topk = Q36_VK_KERNEL("vulkan/router_topk.spv", 3, 16, (1u << 1) | (1u << 2));
    q36_vk.router_topk_fast = Q36_VK_KERNEL("vulkan/router_topk_fast.spv", 3, 16, (1u << 1) | (1u << 2));
    q36_vk.moe_tiles = Q36_VK_KERNEL("vulkan/moe_tiles.spv", 3, 20, 1u << 1);
    q36_vk.qwen4_moe_tiles=q36_vk.moe_tiles;
    q36_vk.qwen4_moe_tiles.tokens=16384;
    q36_vk.kv_store = Q36_VK_KERNEL("vulkan/kv_store.spv", 4, 16, (1u << 0) | (1u << 1));
    q36_vk.kv_store_qwen4_half = q36_vk.kv_store;
    q36_vk.kv_store_qwen4_half.tokens = 1;
    q36_vk.kv_store_quant = Q36_VK_KERNEL("vulkan/kv_store_quant.spv", 2, 20, 1u << 0);
    q36_vk.nvfp4 = Q36_VK_KERNEL("vulkan/qwen4_nvfp4.spv", 2, 12, 1u << 0);
    q36_vk.kv_store_q4_key = Q36_VK_KERNEL("vulkan/kv_store_q4_key.spv", 2, 20, 1u << 0);
    q36_vk.muse_q4_1 = Q36_VK_KERNEL("vulkan/muse_q4_1.spv", 3, 8, 1u << 0);
    q36_vk.kv_store_qwen4 = Q36_VK_KERNEL("vulkan/kv_store_qwen4.spv", 2, 20, 1u << 0);
    q36_vk.rms_norm_rope_kv_quant = Q36_VK_KERNEL("vulkan/rms_norm_rope_kv_qwen_quant.spv", 5, 32, (1u << 2) | (1u << 4));
    q36_vk.moe_gate_up_f32b = Q36_VK_KERNEL("vulkan/moe_gate_up_f32b.spv", 8, 24, 1u << 6);
    q36_vk.moe_gate_up_decode = Q36_VK_KERNEL("vulkan/moe_gate_up_decode.spv", 8, 24, 1u << 6);
    q36_vk.moe_down_q2k_f32b = Q36_VK_KERNEL("vulkan/moe_down_q2k_f32b.spv", 5, 24, 1u << 4);
    q36_vk.moe_down_q2k_decode_rows = Q36_VK_KERNEL("vulkan/moe_down_q2k_decode_rows.spv", 5, 24, 1u << 4);
    q36_vk.moe_down_q2k_sum_decode = Q36_VK_KERNEL("vulkan/moe_down_q2k_sum_decode.spv", 6, 24, 1u << 5);
    q36_vk.moe_gate_up_q4k_f32b = Q36_VK_KERNEL("vulkan/moe_gate_up_q4k_f32b.spv", 7, 24, 1u << 6);
    q36_vk.moe_down_q4k_sum_decode = Q36_VK_KERNEL("vulkan/moe_down_q4k_sum_decode.spv", 6, 24, 1u << 5);
    q36_vk.moe_gate_up_gemm = Q36_VK_KERNEL("vulkan/moe_gate_up_gemm.spv", 8, 24, 1u << 6);
    q36_vk.moe_down_gemm = Q36_VK_KERNEL("vulkan/moe_down_gemm.spv", 5, 24, 1u << 4);
    q36_vk.moe_iq4_xs_single = Q36_VK_KERNEL("vulkan/moe_iq4_xs_single.spv", 6, 36, 1u << 4);
    q36_vk.moe_q4_k_single = Q36_VK_KERNEL("vulkan/moe_q4_k_single.spv", 6, 36, 1u << 4);
    q36_vk.moe_matvec = Q36_VK_KERNEL("vulkan/moe_matvec.spv", 6, 36, 1u << 4);
    q36_vk.moe_matvec_fast = Q36_VK_KERNEL("vulkan/moe_matvec_fast.spv", 6, 36, 1u << 4);
    q36_vk_verify_kernels(q36_vk.dense_iq3_xxs_decode_batch, "vulkan/dense_iq3_xxs_verify.spv", 4, 20);
    for (unsigned fmt=0;fmt<Q36_GPU_INK_FORMATS;fmt++) for (unsigned i=0;i<Q36_VK_INK_OPS;i++) {
        q36_vk.tensor_ops[fmt][i]=Q36_VK_KERNEL("vulkan/tensor_ops.spv",6,32,i==32 ? 5 : i==4 ? 21 : i==11 || i==20 || i==23 || i==36 || i==41 ? 17 : i==3 || i==18 || i==21 || i==22 || i==29 || (i>=37 && i<=40) ? 5 : 1);
        /* Nine K/V pairs form one bank. Bank 1 interleaves keys, bank
         * 2 selects the sliding Q8 pair with 64-channel value rotation. */
        unsigned layout=fmt==Q36_GPU_INK_LOCAL ? 2*9+4 : fmt;
        q36_vk.tensor_ops[fmt][i].tokens=i+64*layout;
    }
    q36_vk.dense_iq3_xxs_decode = Q36_VK_KERNEL("vulkan/dense_iq3_xxs_decode.spv", 4, 16, 1u << 2);
    q36_vk.dense_iq3_xxs_decode_r4 = Q36_VK_KERNEL("vulkan/dense_iq3_xxs_decode_r4.spv", 4, 16, 1u << 2);
    q36_vk.dense_iq3_xxs_mmq = Q36_VK_KERNEL("vulkan/dense_iq3_xxs_mmq.spv", 5, 20, 1u << 2);
    q36_vk.dense_iq3_xxs_bm96_mmq = Q36_VK_KERNEL("vulkan/dense_iq3_xxs_bm96_mmq.spv", 5, 20, 1u << 2);
    q36_vk.dense_iq3_xxs_small[0] = Q36_VK_KERNEL("vulkan/dense_iq3_xxs_mmq_n2.spv", 5, 20, 1u << 2);
    q36_vk.dense_iq3_xxs_small[1] = Q36_VK_KERNEL("vulkan/dense_iq3_xxs_mmq_n4.spv", 5, 20, 1u << 2);
    q36_vk.dense_iq3_xxs_small[2] = Q36_VK_KERNEL("vulkan/dense_iq3_xxs_mmq_n8.spv", 5, 20, 1u << 2);
    q36_vk.dense_iq3_xxs_bm64_mmq = Q36_VK_KERNEL("vulkan/dense_iq3_xxs_bm64_mmq.spv", 5, 20, 1u << 2);
    q36_vk_verify_kernels(q36_vk.dense_iq3_s_decode_batch, "vulkan/dense_iq3_s_verify.spv", 4, 20);
    q36_vk.dense_iq3_s_decode = Q36_VK_KERNEL("vulkan/dense_iq3_s_decode.spv", 4, 16, 1u << 2);
    q36_vk.dense_iq3_s_decode_full = Q36_VK_KERNEL("vulkan/dense_iq3_s_decode_full.spv", 4, 16, 1u << 2);
    q36_vk.dense_iq3_s_decode_r4 = Q36_VK_KERNEL("vulkan/dense_iq3_s_decode_r4.spv", 4, 16, 1u << 2);
    q36_vk.dense_iq3_s_decode_r8 = Q36_VK_KERNEL("vulkan/dense_iq3_s_decode_r8.spv", 4, 16, 1u << 2);
    q36_vk.dense_iq3_s_decode_r1 = Q36_VK_KERNEL("vulkan/dense_iq3_s_decode_r1.spv", 4, 16, 1u << 2);
    q36_vk.dense_iq3_s_mmq = Q36_VK_KERNEL("vulkan/dense_iq3_s_mmq.spv", 5, 20, 1u << 2);
    q36_vk.dense_iq3_s_bm96_mmq = Q36_VK_KERNEL("vulkan/dense_iq3_s_bm96_mmq.spv", 5, 20, 1u << 2);
    q36_vk.dense_iq3_s_small[0] = Q36_VK_KERNEL("vulkan/dense_iq3_s_mmq_n2.spv", 5, 20, 1u << 2);
    q36_vk.dense_iq3_s_small[1] = Q36_VK_KERNEL("vulkan/dense_iq3_s_mmq_n4.spv", 5, 20, 1u << 2);
    q36_vk.dense_iq3_s_small[2] = Q36_VK_KERNEL("vulkan/dense_iq3_s_mmq_n8.spv", 5, 20, 1u << 2);
    q36_vk.dense_iq3_s_bm64_mmq = Q36_VK_KERNEL("vulkan/dense_iq3_s_bm64_mmq.spv", 5, 20, 1u << 2);
    q36_vk.dense_iq3_s_mmq_r4 = Q36_VK_KERNEL("vulkan/dense_iq3_s_mmq_r4.spv", 5, 20, 1u << 2);
    q36_vk.dense_iq4_xs = Q36_VK_KERNEL("vulkan/dense_iq4_xs.spv", 3, 20, 1u << 2);
    q36_vk_verify_kernels(q36_vk.dense_iq4_xs_decode_batch, "vulkan/dense_iq4_xs_verify.spv", 3, 20);
    q36_vk.dense_iq4_xs_decode = Q36_VK_KERNEL("vulkan/dense_iq4_xs_decode.spv", 3, 16, 1u << 2);
    q36_vk.dense_iq4_xs_decode_r2 = Q36_VK_KERNEL("vulkan/dense_iq4_xs_decode_r2.spv", 3, 16, 1u << 2);
    q36_vk.dense_iq4_xs_mmq = Q36_VK_KERNEL("vulkan/dense_iq4_xs_mmq.spv", 3, 20, 1u << 2);
    q36_vk.dense_iq4_xs_bm64_mmq = Q36_VK_KERNEL("vulkan/dense_iq4_xs_bm64_mmq.spv", 3, 20, 1u << 2);
    q36_vk.dense_iq4_xs_bm96_mmq = Q36_VK_KERNEL("vulkan/dense_iq4_xs_bm96_mmq.spv", 3, 20, 1u << 2);
    q36_vk.dense_iq4_xs_small[0] = Q36_VK_KERNEL("vulkan/dense_iq4_xs_mmq_n2.spv", 3, 20, 1u << 2);
    q36_vk.dense_iq4_xs_small[1] = Q36_VK_KERNEL("vulkan/dense_iq4_xs_mmq_n4.spv", 3, 20, 1u << 2);
    q36_vk.dense_iq4_xs_small[2] = Q36_VK_KERNEL("vulkan/dense_iq4_xs_mmq_n8.spv", 3, 20, 1u << 2);
    q36_vk.dense_iq1_m = Q36_VK_KERNEL("vulkan/dense_iq1_m.spv", 4, 20, 1u << 2);
    q36_vk_verify_kernels(q36_vk.dense_extra_decode_batch, "vulkan/dense_extra_verify.spv", 4, 24);
    q36_vk_verify_kernels(q36_vk.dense_iq2_s_verify, "vulkan/dense_iq2_s_verify.spv", 4, 24);
    q36_vk_verify_kernels(q36_vk.dense_iq2_xs_verify, "vulkan/dense_iq2_xs_verify.spv", 4, 24);
    q36_vk_verify_kernels(q36_vk.dense_iq2_xxs_verify, "vulkan/dense_iq2_xxs_verify.spv", 4, 24);
    for (unsigned i = 0; i < Q36_VK_IQ_DECODE_TILES; i++)
        q36_vk.dense_iq_packed_decode[i] = Q36_VK_KERNEL(q36_vk_iq_decode_tiles[i].path, 4, 20, 1u << 2);
    q36_vk.dense_extra_decode = Q36_VK_KERNEL("vulkan/dense_extra_decode.spv", 4, 20, 1u << 2);
    q36_vk.dense_iq4_nl_decode = Q36_VK_KERNEL("vulkan/dense_iq4_nl_decode.spv", 4, 20, 1u << 2);
    q36_vk.dense_iq2_s_decode = Q36_VK_KERNEL("vulkan/dense_iq2_s_decode.spv", 4, 20, 1u << 2);
    q36_vk.dense_iq1_m_mmq = Q36_VK_KERNEL("vulkan/dense_iq1_m_mmq.spv", 4, 24, 1u << 2);
    q36_vk.dense_iq1_m_bm64_mmq = Q36_VK_KERNEL("vulkan/dense_iq1_m_bm64_mmq.spv", 4, 24, 1u << 2);
    q36_vk.dense_extra_mmq = Q36_VK_KERNEL("vulkan/dense_extra_mmq.spv", 4, 24, 1u << 2);
    q36_vk.dense_extra_bm64_mmq = Q36_VK_KERNEL("vulkan/dense_extra_bm64_mmq.spv", 4, 24, 1u << 2);
    q36_vk.dense_extra_bm96_mmq = Q36_VK_KERNEL("vulkan/dense_extra_bm96_mmq.spv", 4, 24, 1u << 2);
    q36_vk.dense_extra_small[0] = Q36_VK_KERNEL("vulkan/dense_extra_mmq_n2.spv", 4, 24, 1u << 2);
    q36_vk.dense_extra_small[1] = Q36_VK_KERNEL("vulkan/dense_extra_mmq_n4.spv", 4, 24, 1u << 2);
    q36_vk.dense_extra_small[2] = Q36_VK_KERNEL("vulkan/dense_extra_mmq_n8.spv", 4, 24, 1u << 2);
    q36_vk.dense_kquant_mmq = Q36_VK_KERNEL("vulkan/dense_kquant_mmq.spv", 4, 28, 1u << 2);
    q36_vk.dense_kquant_bm64_mmq = Q36_VK_KERNEL("vulkan/dense_kquant_bm64_mmq.spv", 4, 28, 1u << 2);
    q36_vk.dense_kquant_small[0] = Q36_VK_KERNEL("vulkan/dense_kquant_mmq_n2.spv", 4, 28, 1u << 2);
    q36_vk.dense_kquant_small[1] = Q36_VK_KERNEL("vulkan/dense_kquant_mmq_n4.spv", 4, 28, 1u << 2);
    q36_vk.dense_kquant_small[2] = Q36_VK_KERNEL("vulkan/dense_kquant_mmq_n8.spv", 4, 28, 1u << 2);
    q36_vk.preexpand_i16 = Q36_VK_KERNEL("vulkan/preexpand_i16.spv", 2, 4, 1u << 1);
    q36_vk.predequant_pairs = Q36_VK_KERNEL("vulkan/predequant_pairs.spv", 2, 4, 1u << 1);
    q36_vk.dense_q4k_decode_r2 = Q36_VK_KERNEL("vulkan/dense_q4k_decode_r2.spv", 3, 28, 1u << 2);
    q36_vk.dense_iq3_s_decode_packed = Q36_VK_KERNEL("vulkan/dense_iq3_s_decode_packed.spv", 4, 16, 1u << 2);
    q36_vk.dense_pack_iq3_s_bm64_mmq = Q36_VK_KERNEL("vulkan/dense_pack_iq3_s_bm64_mmq.spv", 5, 20, 1u << 2);
    q36_vk.dense_pack_iq3_s_bm96_mmq = Q36_VK_KERNEL("vulkan/dense_pack_iq3_s_bm96_mmq.spv", 5, 20, 1u << 2);
    q36_vk.dense_pack_iq2_s_bm96_mmq = Q36_VK_KERNEL("vulkan/dense_pack_iq2_s_bm96_mmq.spv", 4, 24, 1u << 2);
    q36_vk.dense_pack_q4k_bm64_mmq = Q36_VK_KERNEL("vulkan/dense_pack_q4k_bm64_mmq.spv", 4, 28, 1u << 2);
    q36_vk.dense_pack_q4k_bm96_mmq = Q36_VK_KERNEL("vulkan/dense_pack_q4k_bm96_mmq.spv", 4, 28, 1u << 2);
    q36_vk.dense_pack_q4k_kv_mmq = Q36_VK_KERNEL("vulkan/dense_pack_q4k_kv_mmq.spv", 4, 28, 1u << 2);
    q36_vk.dense_pack_iq3_xxs_bm64_mmq = Q36_VK_KERNEL("vulkan/dense_pack_iq3_xxs_bm64_mmq.spv", 5, 20, 1u << 2);
    q36_vk.predequant_b16 = Q36_VK_KERNEL("vulkan/predequant_b16.spv", 2, 4, 1u << 1);
    const char *verify_paths[] = {
        "vulkan/dense_q2k_verify.spv", "vulkan/dense_q3k_verify.spv",
        "vulkan/dense_q4k_verify.spv", "vulkan/dense_q5k_verify.spv",
        "vulkan/dense_q6k_verify.spv",
    };
    for (unsigned i = 0; i < 5; i++)
        q36_vk_verify_kernels(q36_vk.dense_kquant_verify[i], verify_paths[i], 3, 28);
    for (uint32_t i=0; i<5; i++) for (uint32_t t=9; t<=32; t++) {
        q36_vk.flash_k_large[i][t-9]=Q36_VK_KERNEL(verify_paths[i],3,28,4);
        q36_vk.flash_k_large[i][t-9].tokens=t;
    }
    q36_vk.dense_kquant_decode = Q36_VK_KERNEL("vulkan/dense_kquant_decode.spv", 3, 28, 1u << 2);
    q36_vk.dense_quant_prefill[0] = Q36_VK_KERNEL("vulkan/dense_q5k_prefill.spv", 4, 28, 1u << 2);
    q36_vk.dense_quant_prefill[1] = Q36_VK_KERNEL("vulkan/dense_q6k_prefill.spv", 4, 28, 1u << 2);
    q36_vk.dense_quant_prefill[2] = Q36_VK_KERNEL("vulkan/dense_iq4_nl_prefill.spv", 4, 20, 1u << 2);
    q36_vk.dense_quant_prefill[3] = Q36_VK_KERNEL("vulkan/dense_q4k_prefill.spv", 4, 28, 1u << 2);
    q36_vk.dense_q2k_decode = Q36_VK_KERNEL("vulkan/dense_q2k_decode.spv", 3, 28, 1u << 2);
    q36_vk.dense_kquant_decode_r2 = Q36_VK_KERNEL("vulkan/dense_kquant_decode_r2.spv", 3, 28, 1u << 2);
    q36_vk.dense_q5k_decode_r1 = Q36_VK_KERNEL("vulkan/dense_q5k_decode_r1.spv", 3, 28, 1u << 2);
    q36_vk.dense_q4k_decode_r1 = Q36_VK_KERNEL("vulkan/dense_q4k_decode_r1.spv", 3, 28, 1u << 2);
    q36_vk.dense_q3k_decode = Q36_VK_KERNEL("vulkan/dense_q3k_decode.spv", 3, 28, 1u << 2);
    q36_vk.dense_q4k_decode = Q36_VK_KERNEL("vulkan/dense_q4k_decode.spv", 3, 28, 1u << 2);
    q36_vk.dense_q5k_decode = Q36_VK_KERNEL("vulkan/dense_q5k_decode.spv", 3, 28, 1u << 2);
    q36_vk.moe_reduce = Q36_VK_KERNEL("vulkan/moe_reduce.spv", 3, 8, 1u << 2);
    q36_vk.ffn_tail = Q36_VK_KERNEL("vulkan/ffn_tail.spv", 3, 8, 1u << 0);

    q36_vk.api_version = VK_API_VERSION_1_0;
    PFN_vkEnumerateInstanceVersion enumerate_instance_version =
        (PFN_vkEnumerateInstanceVersion)vkGetInstanceProcAddr(VK_NULL_HANDLE, "vkEnumerateInstanceVersion");
    if (enumerate_instance_version) (void)enumerate_instance_version(&q36_vk.api_version);

    VkApplicationInfo app = {
        .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
        .pApplicationName = "q36",
        .applicationVersion = 1,
        .pEngineName = "q36_vulkan",
        .engineVersion = 1,
        .apiVersion = q36_vk.api_version,
    };
    VkInstanceCreateInfo ici = {
        .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
        .pApplicationInfo = &app,
    };
    if (vkCreateInstance(&ici, NULL, &q36_vk.instance) != VK_SUCCESS) goto fail;

    uint32_t ndev = 0;
    if (vkEnumeratePhysicalDevices(q36_vk.instance, &ndev, NULL) != VK_SUCCESS || ndev == 0) goto fail;
    VkPhysicalDevice *devs = calloc(ndev, sizeof(devs[0]));
    if (!devs) goto fail;
    if (vkEnumeratePhysicalDevices(q36_vk.instance, &ndev, devs) != VK_SUCCESS) {
        free(devs);
        goto fail;
    }

    for (uint32_t di = 0; di < ndev && !q36_vk.physical; di++) {
        VkPhysicalDeviceProperties candidate_props;
        VkPhysicalDeviceFeatures candidate_features;
        vkGetPhysicalDeviceProperties(devs[di], &candidate_props);
        vkGetPhysicalDeviceFeatures(devs[di], &candidate_features);
        if (candidate_props.apiVersion < VK_API_VERSION_1_1 ||
            !candidate_features.shaderFloat64 || !candidate_features.shaderInt64) continue;
#ifdef Q36_VULKAN_REQUIRE_BC250
        if (candidate_props.vendorID != 0x1002u || candidate_props.deviceID != 0x13feu) continue;
#endif
        uint32_t nq = 0;
        vkGetPhysicalDeviceQueueFamilyProperties(devs[di], &nq, NULL);
        VkQueueFamilyProperties *qprops = calloc(nq, sizeof(qprops[0]));
        if (!qprops) continue;
        vkGetPhysicalDeviceQueueFamilyProperties(devs[di], &nq, qprops);
        uint32_t compute = UINT32_MAX;
        uint32_t ace = UINT32_MAX;
        for (uint32_t qi = 0; qi < nq; qi++) {
            if ((qprops[qi].queueFlags & VK_QUEUE_COMPUTE_BIT) == 0) continue;
            if (compute == UINT32_MAX) compute = qi;
            if ((qprops[qi].queueFlags & VK_QUEUE_GRAPHICS_BIT) == 0 &&
                ace == UINT32_MAX) ace = qi;
        }
        if (compute != UINT32_MAX) {
            const char *ace_env = getenv("Q36_VK_ACE");
            bool bc250 = candidate_props.vendorID == 0x1002u &&
                         candidate_props.deviceID == 0x13feu;
            bool use_ace = bc250 && ace != UINT32_MAX &&
                           (!ace_env || !ace_env[0] || ace_env[0] != '0');
            uint32_t qi = use_ace ? ace : compute;
            q36_vk.physical = devs[di];
            q36_vk.queue_family = qi;
            q36_vk.sparse_kv=bc250 && candidate_features.sparseBinding &&
                candidate_features.sparseResidencyBuffer && (qprops[qi].queueFlags & VK_QUEUE_SPARSE_BINDING_BIT);
            q36_vk.queue_count = qprops[qi].queueCount;
            q36_vk.timestamp_valid_bits = qprops[qi].timestampValidBits;
            q36_vk.ace_queue = use_ace;
        }
        free(qprops);
    }
    free(devs);
    if (!q36_vk.physical) {
        fprintf(stderr, "q36: no compatible Vulkan compute device found\n");
        goto fail;
    }

    vkGetPhysicalDeviceProperties(q36_vk.physical, &q36_vk.props);
    if (q36_vk.api_version < VK_API_VERSION_1_1 ||
        q36_vk.props.apiVersion < VK_API_VERSION_1_1) {
        fprintf(stderr, "q36: Vulkan 1.1 or newer is required\n");
        goto fail;
    }
    VkPhysicalDeviceSubgroupProperties subgroup = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES,
    };
    VkPhysicalDeviceSubgroupSizeControlProperties subgroup_size_props = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_PROPERTIES,
    };
    if (q36_vk.api_version >= VK_API_VERSION_1_3 &&
        q36_vk.props.apiVersion >= VK_API_VERSION_1_3)
        subgroup.pNext = &subgroup_size_props;
    VkPhysicalDeviceProperties2 props2 = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2,
        .pNext = &subgroup,
    };
    vkGetPhysicalDeviceProperties2(q36_vk.physical, &props2);
    q36_vk.props = props2.properties;
    q36_vk.subgroup_size = subgroup.subgroupSize;
    q36_vk.subgroup_arithmetic =
        (subgroup.supportedOperations & VK_SUBGROUP_FEATURE_ARITHMETIC_BIT) != 0;
    q36_vk.subgroup_clustered =
        (subgroup.supportedOperations & VK_SUBGROUP_FEATURE_CLUSTERED_BIT) != 0;
    q36_vk.subgroup_shuffle =
        (subgroup.supportedOperations & VK_SUBGROUP_FEATURE_SHUFFLE_BIT) != 0;
    if (q36_vk.subgroup_shuffle && q36_vk.subgroup_size>=32)
        q36_vk.rms_norm_rope_kv_quant.path="vulkan/rms_norm_rope_kv_qwen_shuffle.spv";
    q36_vk.bc250 = q36_vk.props.vendorID == 0x1002u && q36_vk.props.deviceID == 0x13feu;
    if (q36_vk_env_default_on("Q36_VK_PUSH_DESCRIPTORS") &&
        q36_vk_has_extension(q36_vk.physical,VK_KHR_PUSH_DESCRIPTOR_EXTENSION_NAME)) {
        VkPhysicalDevicePushDescriptorPropertiesKHR push = {
            .sType=VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PUSH_DESCRIPTOR_PROPERTIES_KHR,
        };
        VkPhysicalDeviceProperties2 properties = {
            .sType=VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, .pNext=&push,
        };
        vkGetPhysicalDeviceProperties2(q36_vk.physical,&properties);
        q36_vk.push_descriptors=push.maxPushDescriptors>=16;
    }
#ifdef Q36_VULKAN_REQUIRE_BC250
    if (!q36_vk.bc250) {
        fprintf(stderr, "q36: this vulkan-bc250 build requires an AMD BC-250 (1002:13fe)\n");
        goto fail;
    }
#endif
    vkGetPhysicalDeviceMemoryProperties(q36_vk.physical, &q36_vk.mem_props);

    uint64_t device_bytes = q36_vk_memory_total();
    if (device_bytes) {
        fprintf(stderr, "q36: Vulkan device %s, %.2f GiB%s\n",
                q36_vk.props.deviceName, (double)device_bytes / 1073741824.0,
                q36_vk.props.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU ? " UMA" : " memory");
    } else {
        fprintf(stderr, "q36: Vulkan device %s\n", q36_vk.props.deviceName);
    }
    fprintf(stderr, "q36: Vulkan generic backend%s, subgroup %u\n",
            q36_vk.bc250 ? ", BC-250 fast path" : "", q36_vk.subgroup_size);
    if (q36_vk.bc250) {
        fprintf(stderr, "q36: Vulkan queue family %u: %s (%u queue%s exposed)\n",
                q36_vk.queue_family,
                q36_vk.ace_queue ? "ACE compute" : "graphics fallback",
                q36_vk.queue_count, q36_vk.queue_count == 1 ? "" : "s");
    }

    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci = {
        .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
        .queueFamilyIndex = q36_vk.queue_family,
        .queueCount = 1,
        .pQueuePriorities = &prio,
    };
    /* The matmul / attention / delta-net kernels accumulate in fp64 and
     * emulate correctly rounded f32 fma via int64 bit ops to stay bit-exact
     * against the CPU reference engine, so shaderFloat64 and shaderInt64 are
     * hard requirements (RADV exposes both on the BC-250 target). */
    VkPhysicalDevice16BitStorageFeatures storage16_query = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES,
    };
    VkPhysicalDevice8BitStorageFeatures storage8_query = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_8BIT_STORAGE_FEATURES,
    };
    VkPhysicalDeviceShaderFloat16Int8Features f16_query = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES,
    };
    VkPhysicalDeviceShaderIntegerDotProductFeatures int_dot_query = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_FEATURES,
    };
    VkPhysicalDeviceSubgroupSizeControlFeatures subgroup_size_query = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_FEATURES,
    };
    if (q36_vk.api_version >= VK_API_VERSION_1_2 &&
        q36_vk.props.apiVersion >= VK_API_VERSION_1_2) {
        storage16_query.pNext = &storage8_query;
        storage8_query.pNext = &f16_query;
        if (q36_vk.api_version >= VK_API_VERSION_1_3 &&
            q36_vk.props.apiVersion >= VK_API_VERSION_1_3)
            f16_query.pNext = &int_dot_query;
        if (q36_vk.api_version >= VK_API_VERSION_1_3 &&
            q36_vk.props.apiVersion >= VK_API_VERSION_1_3)
            int_dot_query.pNext = &subgroup_size_query;
    }
    VkPhysicalDeviceFeatures2 feat2 = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,
        .pNext = &storage16_query,
    };
    vkGetPhysicalDeviceFeatures2(q36_vk.physical, &feat2);
    if (!feat2.features.shaderFloat64 || !feat2.features.shaderInt64) {
        fprintf(stderr, "q36: Vulkan shaderFloat64 and shaderInt64 are required\n");
        goto fail;
    }
    q36_vk.have_int16 = feat2.features.shaderInt16;
    q36_vk.have_storage16 = storage16_query.storageBuffer16BitAccess != 0;
    q36_vk.have_storage8 = storage8_query.storageBuffer8BitAccess != 0;
    q36_vk.have_f16 = q36_vk.have_storage16 && f16_query.shaderFloat16;
    q36_vk.have_int_dot = int_dot_query.shaderIntegerDotProduct != 0;
    if (!q36_vk.have_int_dot || !q36_vk.have_f16) {
        q36_vk.dense_extra_decode.path = "vulkan/dense_extra_decode_float.spv";
        q36_vk.dense_iq2_s_decode.path = "vulkan/dense_iq2_s_decode_float.spv";
    }
    if (q36_vk.bc250 && q36_vk.have_int_dot && q36_vk.have_f16) {
        for (unsigned i = 0; i < 7; i++) {
            q36_vk.dense_iq2_xxs_verify[i].path = "vulkan/dense_iq2_xxs_packed_verify.spv";
            q36_vk.dense_iq2_xs_verify[i].path = "vulkan/dense_iq2_xs_packed_verify.spv";
            q36_vk.dense_iq3_xxs_decode_batch[i].path = "vulkan/dense_iq3_xxs_verify_signs.spv";
        }
        /* Wider IQ2_S batches benefit from the original token loop. */
        q36_vk.dense_iq2_s_verify[0].path = "vulkan/dense_iq2_s_packed_verify.spv";
        q36_vk.dense_q3k_decode.path = "vulkan/dense_q3k_decode_dot.spv";
        q36_vk.dense_q4k_decode.path = "vulkan/dense_q4k_decode_dot.spv";
        q36_vk.dense_q5k_decode.path = "vulkan/dense_q5k_decode_dot.spv";
        q36_vk.dense_kquant_decode_r2.path = "vulkan/dense_q6k_decode_dot.spv";
        q36_vk.mtp_head_q5k.path = "vulkan/mtp_head_q5k_dot.spv";
    }
    if (q36_vk.bc250 && q36_vk.subgroup_size == 64u) {
        for (unsigned i = 1; i < 7; i++)
            q36_vk.matmul_q8_0_verify[i].path = "vulkan/matmul_q8_0_verify_wave64.spv";
    }
    if (q36_vk.bc250) {
        /* Three/four-token panels amortize native i16 multiply-adds here;
         * emulated byte dots still win for two tokens. Keep bounded kernels
         * lazy for smaller projections and partial output groups. */
        for (unsigned i = 0; i < 3; i++) {
            q36_vk.dense_iq3_s_verify_tail[i] = q36_vk.dense_iq3_s_decode_batch[i];
            q36_vk.dense_iq3_s_decode_batch[i].path = "vulkan/dense_iq3_s_verify_full.spv";
            if (i > 0 && feat2.features.shaderInt16) {
                q36_vk.dense_iq3_s_decode_batch[i].path = "vulkan/dense_iq3_s_verify_i16.spv";
                q36_vk.dense_iq3_s_decode_batch[i].bindings = 5;
            }
        }
    }
    if (q36_vk.bc250) {
        q36_vk.moe_gate_up_gemm.path = "vulkan/moe_gate_up_gemm_bm128.spv";
        q36_vk.moe_down_gemm.path = "vulkan/moe_down_gemm_bm128.spv";
        q36_vk.dense_iq3_s_mmq.path = "vulkan/dense_iq3_s_pair_mmq.spv";
        q36_vk.dense_iq3_s_bm64_mmq.path = "vulkan/dense_iq3_s_bm64_pair_mmq.spv";
        q36_vk.dense_iq3_s_bm96_mmq.path = "vulkan/dense_iq3_s_bm96_pair_mmq.spv";
        q36_vk.dense_iq3_xxs_mmq.path = "vulkan/dense_iq3_xxs_pair_mmq.spv";
        q36_vk.dense_iq3_xxs_bm64_mmq.path = "vulkan/dense_iq3_xxs_bm64_pair_mmq.spv";
        q36_vk.dense_iq3_xxs_bm96_mmq.path = "vulkan/dense_iq3_xxs_bm96_pair_mmq.spv";
        q36_vk.dense_iq4_xs_bm96_mmq.path = "vulkan/dense_iq4_xs_bm96_k2_mmq.spv";
    }
    if (q36_vk.bc250 && feat2.features.shaderInt16) {
        for (unsigned i = 0; i < 4; i++) {
            q36_vk.dense_iq4_xs_verify_i16[i] = q36_vk.dense_iq4_xs_decode_batch[i + 1];
            q36_vk.dense_iq4_xs_verify_i16[i].path = "vulkan/dense_iq4_xs_verify_i16.spv";
            q36_vk.dense_iq4_xs_verify_i16[i].bindings = 4;
        }
    }
    q36_vk.subgroup_size_control = subgroup_size_query.subgroupSizeControl &&
        subgroup_size_query.computeFullSubgroups &&
        subgroup_size_props.minSubgroupSize <= 32u &&
        subgroup_size_props.maxSubgroupSize >= 32u;
    VkPhysicalDeviceFeatures enabled = {
        .sparseBinding=q36_vk.sparse_kv, .sparseResidencyBuffer=q36_vk.sparse_kv,
        .shaderFloat64 = VK_TRUE, .shaderInt64 = VK_TRUE,
        .shaderInt16 = feat2.features.shaderInt16,
    };
    VkPhysicalDevice16BitStorageFeatures storage16_enable = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES,
        .storageBuffer16BitAccess = VK_TRUE,
    };
    VkPhysicalDevice8BitStorageFeatures storage8_enable = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_8BIT_STORAGE_FEATURES,
        .storageBuffer8BitAccess = VK_TRUE,
    };
    VkPhysicalDeviceShaderFloat16Int8Features f16_enable = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES,
        .shaderFloat16 = VK_TRUE,
        .shaderInt8 = f16_query.shaderInt8,
    };
    VkPhysicalDeviceShaderIntegerDotProductFeatures int_dot_enable = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_FEATURES,
        .shaderIntegerDotProduct = VK_TRUE,
    };
    VkPhysicalDeviceSubgroupSizeControlFeatures subgroup_size_enable = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_FEATURES,
        .subgroupSizeControl = VK_TRUE,
        .computeFullSubgroups = VK_TRUE,
    };
    const char *extensions[3];
    unsigned extension_count=0;
    q36_vk.memory_budget=q36_vk_has_extension(q36_vk.physical,VK_EXT_MEMORY_BUDGET_EXTENSION_NAME);
    if (q36_vk.memory_budget) extensions[extension_count++]=VK_EXT_MEMORY_BUDGET_EXTENSION_NAME;
    if (q36_vk.push_descriptors) extensions[extension_count++]=VK_KHR_PUSH_DESCRIPTOR_EXTENSION_NAME;
    bool ink_fma=false;
#ifdef VK_KHR_shader_fma
    VkPhysicalDeviceShaderFmaFeaturesKHR fused={.sType=VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FMA_FEATURES_KHR};
    if (q36_vk_has_extension(q36_vk.physical,VK_KHR_SHADER_FMA_EXTENSION_NAME)) {
        VkPhysicalDeviceFeatures2 query={.sType=VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,.pNext=&fused};
        vkGetPhysicalDeviceFeatures2(q36_vk.physical,&query);
        ink_fma=fused.shaderFmaFloat32 && q36_vk.have_int_dot &&
            (q36_vk.subgroup_size==32 || q36_vk.subgroup_size==64) &&
            q36_vk.subgroup_shuffle && q36_vk_shader_has_capability("vulkan/tensor_ops_fma.spv",6030);
        if (ink_fma) extensions[extension_count++]=VK_KHR_SHADER_FMA_EXTENSION_NAME;
    }
#endif
    VkDeviceCreateInfo dci = {
        .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
        .queueCreateInfoCount = 1,
        .pQueueCreateInfos = &qci,
        .pEnabledFeatures = &enabled,
        .enabledExtensionCount=extension_count,
        .ppEnabledExtensionNames=extensions,
    };
    if (q36_vk.have_storage16) {
        dci.pNext = &storage16_enable;
        void **storage_tail = &storage16_enable.pNext;
        if (q36_vk.have_storage8) {
            storage16_enable.pNext = &storage8_enable;
            storage_tail = &storage8_enable.pNext;
        }
        if (q36_vk.have_f16) {
            *storage_tail = &f16_enable;
            if (q36_vk.have_int_dot) {
                f16_enable.pNext = &int_dot_enable;
                if (q36_vk.subgroup_size_control)
                    int_dot_enable.pNext = &subgroup_size_enable;
            } else if (q36_vk.subgroup_size_control) {
                f16_enable.pNext = &subgroup_size_enable;
            }
        } else if (q36_vk.have_int_dot) {
            *storage_tail = &int_dot_enable;
            if (q36_vk.subgroup_size_control)
                int_dot_enable.pNext = &subgroup_size_enable;
        } else if (q36_vk.subgroup_size_control) {
            *storage_tail = &subgroup_size_enable;
        }
    } else if (q36_vk.have_int_dot) {
        dci.pNext = &int_dot_enable;
        if (q36_vk.subgroup_size_control)
            int_dot_enable.pNext = &subgroup_size_enable;
    } else if (q36_vk.subgroup_size_control) {
        dci.pNext = &subgroup_size_enable;
    }
#ifdef VK_KHR_shader_fma
    if (ink_fma) {
        fused.pNext=(void *)dci.pNext;
        fused.shaderFmaFloat16=fused.shaderFmaFloat64=VK_FALSE;
        dci.pNext=&fused;
    }
#endif
    if (vkCreateDevice(q36_vk.physical, &dci, NULL, &q36_vk.device) != VK_SUCCESS) goto fail;
    if (q36_vk.push_descriptors) {
        q36_vk.push_descriptor_set=(PFN_vkCmdPushDescriptorSetKHR)vkGetDeviceProcAddr(q36_vk.device,"vkCmdPushDescriptorSetKHR");
        q36_vk.push_descriptors=q36_vk.push_descriptor_set!=NULL;
        if (q36_vk.push_descriptors) fprintf(stderr,"q36: Vulkan push descriptors enabled\n");
    }
    vkGetDeviceQueue(q36_vk.device, q36_vk.queue_family, 0, &q36_vk.queue);

    VkCommandPoolCreateInfo cpci = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
        .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
        .queueFamilyIndex = q36_vk.queue_family,
    };
    if (vkCreateCommandPool(q36_vk.device, &cpci, NULL, &q36_vk.command_pool) != VK_SUCCESS) goto fail;

    VkDescriptorPoolSize ps = {
        .type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
        .descriptorCount = 16384,
    };
    VkDescriptorPoolCreateInfo dpci = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
        .maxSets = 4096,
        .poolSizeCount = 1,
        .pPoolSizes = &ps,
    };
    for (uint32_t i = 0; !q36_vk.push_descriptors && i < Q36_VK_CB_RING; i++) {
        if (vkCreateDescriptorPool(q36_vk.device, &dpci, NULL, &q36_vk_ring[i].pool) != VK_SUCCESS) goto fail;
    }
    q36_vk_ring_activate_unlocked(0);

    if (getenv("Q36_VK_PROF_KERNEL") && q36_vk.timestamp_valid_bits != 0) {
        VkQueryPoolCreateInfo qpci = {
            .sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
            .queryType = VK_QUERY_TYPE_TIMESTAMP,
            .queryCount = Q36_VK_PROF_QUERY_CAP,
        };
        if (vkCreateQueryPool(q36_vk.device, &qpci, NULL, &q36_vk.query_pool) == VK_SUCCESS) {
            q36_vk.prof_kernel = true;
        }
    }

    q36_vk.muse[0]=Q36_VK_KERNEL("vulkan/muse.spv",5,32,1);
    q36_vk.muse[1]=Q36_VK_KERNEL("vulkan/muse.spv",5,32,3);
    for (unsigned i=0;i<24;i++) {
        q36_vk.muse_gqa[i]=Q36_VK_KERNEL("vulkan/muse_gqa.spv",5,32,1);
        q36_vk.muse_gqa[i].tokens=i;
    }
    for (unsigned i=0;i<11;i++) {
        q36_vk.muse_decode[i]=Q36_VK_KERNEL("vulkan/muse_decode.spv",5,32,1);
        q36_vk.muse_decode[i].tokens=i==10 ? 22 : i==9 ? 18 : i;
    }
    for (unsigned i=0;i<2;i++) {
        q36_vk.muse_verify[i]=Q36_VK_KERNEL("vulkan/muse_verify.spv",5,32,1);
        q36_vk.muse_verify[i].tokens=i ? 18 : 5;
    }
    for (unsigned i=0;i<4;i++) {
        q36_vk.nc_radix[i]=Q36_VK_KERNEL("vulkan/nemochonk_select.spv",3,16,i==3 ? 1 : 4);
        q36_vk.nc_radix[i].tokens=i+1;
    }
    q36_vk.nc_read_pair=Q36_VK_KERNEL("vulkan/nemochonk_read_pair.spv",7,4,3);
    for (unsigned i=1;i<NC_OPS;i++) {
        if (i==NC_ROUTE) {
            q36_vk.nc[i]=Q36_VK_KERNEL("vulkan/nemochonk_route.spv",3,8,3);
            continue;
        }
        unsigned writes=i==NC_CONVOLVE || i==NC_DELTA || i==NC_CONVOLVE4 || i==NC_DELTA2 ||
                        i==NC_WRITE_READ || i==NC_ADD_WRITE ? 3 : 1;
        q36_vk.nc[i]=Q36_VK_KERNEL("vulkan/nemochonk.spv",5,8,writes);
        q36_vk.nc[i].tokens=i;
    }
    for (unsigned i=0;i<3;i++) {
        q36_vk.dflash[i]=Q36_VK_KERNEL("vulkan/muse_dflash.spv",4,32,1);
        q36_vk.dflash[i].tokens=1u<<i;
    }
    q36_vk_verify_kernels(q36_vk.muse_q4k_verify,"vulkan/muse_q4k_verify.spv",4,28);
    q36_vk_verify_kernels(q36_vk.muse_iq2_s_verify,"vulkan/muse_iq2_s_verify.spv",4,24);
    q36_vk_verify_kernels(q36_vk.muse_iq3_s_verify,"vulkan/muse_iq3_s_verify.spv",4,20);
    q36_vk.dspark=Q36_VK_KERNEL("vulkan/inkling_dspark.spv",4,32,1);
    const char *draft_vocab[]={"vulkan/inkling_draft_q4k.spv","vulkan/inkling_draft_q5k.spv","vulkan/inkling_draft_q6k.spv"};
    for (unsigned type=0;type<3;type++) for (unsigned n=0;n<7;n++) {
        q36_vk_kernel *k=&q36_vk.inkling_draft_vocab[type][n];
        *k=Q36_VK_KERNEL(draft_vocab[type],4,28,4);
        k->tokens=n+1;
    }
    q36_vk_verify_kernels(q36_vk.inkling_q8_verify,"vulkan/q8_matmul_verify.spv",3,16);
    q36_vk.ink_tiled=ink_fma && q36_vk.bc250;
    if (q36_vk.ink_tiled) {
        for (unsigned packed=0;packed<3;packed++) for (unsigned i=0;i<4;i++) {
            q36_vk_kernel *k=&q36_vk.qwen4_router_proj[packed][i];
            *k=Q36_VK_KERNEL("vulkan/qwen4_router_proj.spv",3,20,4);
            k->tokens=16*packed+(1u<<i);
        }
        for (unsigned i=1;i<35;i++) {
            q36_vk.qwen4_35b_ops[i]=q36_vk.qwen4_ops[i];
            q36_vk.qwen4_35b_ops[i].path="vulkan/qwen4_ops_fma.spv";
        }
        if (q36_vk.subgroup_arithmetic && (q36_vk.subgroup_size==32 || q36_vk.subgroup_size==64) &&
            q36_vk_env_default_on("Q36_VK_FLASH_ROUTER_SUBGROUP"))
            q36_vk.qwen4_35b_ops[24].path="vulkan/qwen4_router_fma.spv";
        if (q36_vk.subgroup_arithmetic) {
            q36_vk.qwen4_35b_ops[29].path="vulkan/qwen4_router_fma.spv";
            if (q36_vk.subgroup_size==32 || q36_vk.subgroup_size==64) {
                q36_vk.qwen4_qsa_coarse=q36_vk.qwen4_35b_ops[29];
                q36_vk.qwen4_qsa_coarse.tokens=29+64;
            }
        }
        for (unsigned span=0;span<2;span++) for (unsigned fmt=0;fmt<10;fmt++) {
            q36_vk.qwen4_attention[span][fmt].path="vulkan/qwen4_ops_fma.spv";
            q36_vk.qwen4_attention[span][fmt].tokens+=1024*span+(span && fmt ? 4096 : 0);
        }
        for (unsigned fmt=0;fmt<10;fmt++) {
            q36_vk.qwen4_attention[2][fmt]=q36_vk.qwen4_attention[1][fmt];
            q36_vk.qwen4_attention[2][fmt].path="vulkan/qwen4_span128.spv";
        }
        q36_vk.qwen4_nvfp4_short=q36_vk.qwen4_attention[1][9];
        q36_vk.qwen4_nvfp4_short.tokens-=4096;
        for (unsigned batch=0;batch<2;batch++) {
            q36_vk.qwen4_kv_span[batch]=q36_vk.qwen4_attention[1+batch][7];
            q36_vk.qwen4_kv_span[batch].tokens+=8192;
        }
        if (q36_vk.subgroup_shuffle && (q36_vk.subgroup_size==32 || q36_vk.subgroup_size==64))
            q36_vk.qwen4_norm64=Q36_VK_KERNEL("vulkan/qwen4_norm64.spv",6,32,1);
        const unsigned iq_types[]={16,17,18,22,21};
        for (unsigned down=0;down<2;down++) for (unsigned fmt=0;fmt<5;fmt++) {
            q36_vk_kernel *k=&q36_vk.qwen4_iq[down][fmt];
            *k=Q36_VK_KERNEL("vulkan/quant_matvec_iq.spv",5,16,4);
            k->tokens=2*Q36_VK_INK_ALT_WEIGHT+64*(down ? 512 : 2048)+iq_types[fmt];
            for (unsigned i=0;i<3;i++) {
                q36_vk_kernel *tile=&q36_vk.qwen4_iq_tile[down][fmt][i];
                *tile=*k;
                tile->path="vulkan/qwen4_iq_tile.spv";
                tile->tokens+=i*Q36_VK_QWEN4_IQ_PATHS;
            }
            q36_vk_kernel *raw=&q36_vk.qwen4_iq_raw[down][fmt];
            *raw=*k;
            raw->path="vulkan/quant_matvec_fma.spv";
            raw->tokens+=6*Q36_VK_INK_ALT_WEIGHT;
        }
        const unsigned width[]={256,2048,2048,2048,4096}, type[]={12,12,13,14,14};
        for (unsigned packed=0;packed<2;packed++) for (unsigned i=0;i<5;i++) {
            q36_vk_kernel *mv=&q36_vk.qwen4_k[packed][i], *mm=&q36_vk.qwen4_k_tile[packed][i];
            *mv=Q36_VK_KERNEL(packed ? "vulkan/qwen4_k_pair.spv" : "vulkan/quant_matvec_fma.spv",5,16,4);
            mv->tokens=packed*Q36_VK_INK_ALT_WEIGHT+64*width[i]+type[i];
            *mm=Q36_VK_KERNEL(type[i]==14 ? "vulkan/quant_matmul_tile_fma.spv" : "vulkan/quant_matmul_tile_min.spv",5,16,4);
            mm->tokens=2*Q36_VK_INK_ALT_WEIGHT+mv->tokens;
        }
        const char *k_pairs="vulkan/qwen4_k_pair_i16.spv";
        if (feat2.features.shaderInt16 && q36_vk_shader_has_capability(k_pairs,22)) {
            for (unsigned i=0;i<3;i++) {
                q36_vk.qwen4_k_pair_i16[i]=q36_vk.qwen4_k[1][i];
                q36_vk.qwen4_k_pair_i16[i].path=k_pairs;
            }
        }
        for (unsigned i=0;i<5;i++) {
            q36_vk.qwen4_k_verify[i]=i<3 && q36_vk.qwen4_k_pair_i16[i].path ?
                q36_vk.qwen4_k_pair_i16[i] : q36_vk.qwen4_k[1][i];
            q36_vk.qwen4_k_verify[i].tokens+=4*Q36_VK_INK_ALT_WEIGHT;
        }
        q36_vk.qwen4_mtp_down=q36_vk.qwen4_k[0][1];
        q36_vk.qwen4_mtp_down.tokens=64*512+12;
        const unsigned pair_type[]={12,13,23,13,14};
        for (unsigned packed=0;packed<2;packed++) for (unsigned i=0;i<5;i++) {
            q36_vk.qwen4_routed_pair[packed][i]=Q36_VK_KERNEL("vulkan/quant_matvec_qwen4_routed_pair.spv",5,16,4);
            q36_vk.qwen4_routed_pair[packed][i].tokens=64*(i<3 ? 2048 : 512)+pair_type[i]+packed*Q36_VK_INK_ALT_WEIGHT;
            q36_vk.qwen4_k_routed_tile[packed][i]=Q36_VK_KERNEL("vulkan/qwen4_k_routed_tile.spv",5,16,4);
            q36_vk.qwen4_k_routed_tile[packed][i].tokens=q36_vk.qwen4_routed_pair[packed][i].tokens;
        }
        const unsigned raw_width[]={2048,512,512}, raw_type[]={23,13,14};
        for (unsigned i=0;i<3;i++) {
            q36_vk_kernel *k=&q36_vk.qwen4_expert_raw[i];
            *k=q36_vk.qwen4_k[0][0];
            k->tokens=64*raw_width[i]+raw_type[i];
        }
        for (unsigned i=1;i<3;i++) {
            q36_vk.qwen4_expert_raw[i+2]=q36_vk.qwen4_expert_raw[i];
            q36_vk.qwen4_expert_raw[i+2].tokens+=Q36_VK_INK_ALT_WEIGHT;
        }
        for (unsigned i=0;i<2;i++) {
            q36_vk.qwen4_expert_raw[5+i]=q36_vk.qwen4_k[0][1+i];
            q36_vk.qwen4_expert_raw[5+i].tokens+=Q36_VK_INK_ALT_WEIGHT;
        }
    }
    if (ink_fma) for (unsigned fmt=0;fmt<Q36_GPU_INK_FORMATS;fmt++) for (unsigned i=0;i<Q36_VK_INK_OPS;i++) {
        q36_vk.tensor_ops[fmt][i].path="vulkan/tensor_ops_fma.spv";
        if (q36_vk.ink_tiled && (i==5 || i==6 || i==21 || i==25 || i==29 || i==30 || i==31 || i==34 || i==37 || i==39 || i==42))
            q36_vk.tensor_ops[fmt][i].tokens+=Q36_VK_INK_KEY_INTERLEAVED;
    }
    const char *expert_verify="vulkan/inkling_expert_verify.spv";
    /* One wave covers all eight top-8 routes in a speculative block. */
    bool pair_experts=q36_vk.ink_tiled && q36_vk.subgroup_size==64 &&
        (subgroup.supportedOperations & VK_SUBGROUP_FEATURE_BALLOT_BIT) &&
        q36_vk_shader_has_capability(expert_verify,64);
    bool wide_float_tile=q36_vk.ink_tiled && q36_vk_shader_has_capability("vulkan/quant_matmul_tile_fma.spv",6030);
    for (unsigned i=0;i<Q36_VK_INK_MAT_TYPES;i++) for (unsigned j=0;j<5;j++) {
        const unsigned widths[]={64,1152,2304,3072,4608};
        q36_vk.inkling_matvec[i][j]=Q36_VK_KERNEL(ink_fma ? "vulkan/quant_matvec_fma.spv" : q36_vk.have_int_dot ?
            "vulkan/quant_matvec_dot.spv" : "vulkan/quant_matvec.spv",5,16,4);
        if (ink_fma && widths[j]==2304 && (i==16 || i==17 || i==18 || i==22))
            q36_vk.inkling_matvec[i][j].path="vulkan/quant_matvec_iq.spv";
        q36_vk.inkling_matvec[i][j].tokens=i+64*widths[j];
        if (ink_fma && q36_vk.bc250 && i==20 && widths[j]==1152)
            q36_vk.inkling_matvec[i][j].tokens+=Q36_VK_INK_ALT_WEIGHT;
        q36_vk.inkling_tile[i][j]=Q36_VK_KERNEL(ink_fma ? "vulkan/quant_matmul_tile_fma.spv" : "vulkan/quant_matmul_tile.spv",5,16,4);
        /* The compact IQ3_XXS grid is faster over a full routed batch. */
        if (ink_fma && q36_vk.have_f16 && (i==16 || i==17 || i==22 || i==40))
            q36_vk.inkling_tile[i][j].path="vulkan/quant_matmul_tile_half.spv";
        q36_vk.inkling_tile[i][j].tokens=i+64*widths[j];
        if (wide_float_tile && (i==0 || i==30 || i==41)) {
            q36_vk_kernel *k=&q36_vk.inkling_float_tile[i==0 ? 0 : i==30 ? 1 : 2][j];
            *k=q36_vk.inkling_tile[i][j];
            k->tokens+=Q36_VK_INK_ALT_WEIGHT;
        }
        if (ink_fma && q36_vk.bc250 && q36_vk.have_f16 && i==22 && widths[j]==2304)
            q36_vk.inkling_iq2_tile=q36_vk.inkling_tile[i][j];
        if (pair_experts && (((i==18 || i==22) && widths[j]==2304) || (i==40 && widths[j]==1152))) {
            q36_vk_kernel *k=&q36_vk.inkling_expert_verify[i==18 ? 0 : i==22 ? 1 : 2];
            *k=q36_vk.inkling_matvec[i][j];
            k->path=expert_verify;
        }
        if (q36_vk.ink_tiled && q36_vk.have_f16 && i==40 && widths[j]==1152 &&
            q36_vk_shader_has_capability(q36_vk.inkling_tile[i][j].path,9)) {
            q36_vk.inkling_nv_tile=q36_vk.inkling_tile[i][j];
            q36_vk.inkling_nv_tile.tokens+=Q36_VK_INK_ALT_WEIGHT;
        }
        if (((i>=12 && i<=14) || i==23) && q36_vk.have_int_dot) {
            unsigned ki=i==23 ? 3 : i-12;
            q36_vk.inkling_k_matvec[ki][j]=q36_vk.inkling_matvec[i][j];
            q36_vk.inkling_k_tile[ki][j]=q36_vk.inkling_tile[i][j];
            q36_vk.inkling_k_matvec[ki][j].tokens+=Q36_VK_INK_ALT_WEIGHT;
            q36_vk.inkling_k_tile[ki][j].tokens+=Q36_VK_INK_ALT_WEIGHT;
            if (ink_fma && q36_vk.bc250 && i<=13)
                q36_vk.inkling_k_tile[ki][j].path="vulkan/quant_matmul_tile_min.spv";
        }
        if (ink_fma && q36_vk.bc250 && (i==12 || i==13)) {
            q36_vk.inkling_min_tile[i-12][j]=q36_vk.inkling_tile[i][j];
            q36_vk.inkling_min_tile[i-12][j].path="vulkan/quant_matmul_tile_min.spv";
        }
    }
    if (q36_vk.bc250 && q36_vk.subgroup_size==64 && q36_vk.subgroup_clustered &&
        q36_vk.have_int_dot && q36_vk.have_f16) {
        const unsigned types[]={16,17,19,22};
        for (unsigned i=0;i<=NC_STREAM_GROUP;i++) for (unsigned down=0;down<2;down++)
        for (unsigned j=0;j<4;j++) {
            q36_vk_kernel *k=&q36_vk.nc_expert[i][down][j];
            *k=Q36_VK_KERNEL("vulkan/nemochonk_expert.spv",5,sizeof(q36_vk_nc_expert_push),4);
            /* Keep enough waves for a lone streamed expert. Batches can
             * reuse activation loads across more rows in each wave. */
            unsigned group=i ? i : 1;
            unsigned rows=down ? (i==1 && types[j]==19 ? 3 : 4) : (group==1 ? 1 : 2);
            if (!i) rows=1;
            if (i>NC_GROUP) rows=down ? 2 : 1;
            k->tokens=types[j]+64*down+128*rows+1024*(group-1);
        }
        /* The compact IQ2 heads specialize bits 13+ with the number
         * of hidden blocks. A zero field keeps the trunk's 4096. */
        for (unsigned i=0;i<NC_MTP_WIDTHS;i++) for (unsigned d=0;d<2;d++) {
            q36_vk.nc_mtp[i][d]=q36_vk.nc_expert[1][d][0];
            q36_vk.nc_mtp[i][d].tokens|=(nc_mtp_width[i]/256)<<13;
        }
    }
    if (ink_fma && q36_vk_shader_has_capability("vulkan/nemochonk_mm.spv",6030)) {
        const unsigned widths[]={768,1536,3072,4096,12288};
        for (unsigned i=0;i<4;i++) for (unsigned j=0;j<5;j++) {
            q36_vk_kernel *k=&q36_vk.nc_k[0][i][j];
            *k=Q36_VK_KERNEL("vulkan/nemochonk_mm.spv",3,4,4);
            k->tokens=(i ? 11+i : 8)+64*widths[j];
            q36_vk.nc_k[1][i][j]=*k;
            q36_vk.nc_k[1][i][j].tokens|=1u<<(i ? 20 : 21);
            q36_vk.nc_k[2][i][j]=*k;
            q36_vk.nc_k[2][i][j].tokens|=1u<<22;
        }
        if (q36_vk.bc250 && q36_vk.subgroup_size==64) {
            q36_vk.nc_narrow=q36_vk.nc_k[0][0][2];
            q36_vk.nc_narrow.tokens|=1u<<20;
            const char *path="vulkan/nemochonk_pair.spv";
            if (q36_vk.have_int16 && q36_vk_shader_has_capability(path,22)) {
                for (unsigned i=0;i<2;i++) for (unsigned j=0;j<5;j++) {
                    q36_vk.nc_pair[i][j]=q36_vk.nc_k[0][1+i][j];
                    q36_vk.nc_pair[i][j].path=path;
                }
                q36_vk.nc_pair32=q36_vk.nc_pair[0][2];
                q36_vk.nc_pair32.tokens|=1u<<20;
            }
        }
    }
    const char *iq3_tile_i16="vulkan/quant_matvec_i16_tile.spv";
    if (q36_vk.ink_tiled && feat2.features.shaderInt16 && q36_vk_shader_has_capability(iq3_tile_i16,22)) {
        for (unsigned i=16;i<=22;i++) if (i!=20) {
            q36_vk.inkling_iq_tile_i16[i-16]=q36_vk.inkling_tile[i][2];
            q36_vk.inkling_iq_tile_i16[i-16].path=iq3_tile_i16;
        }
        q36_vk.inkling_down_i16[0]=q36_vk.inkling_tile[20][1];
        q36_vk.inkling_down_i16[1]=q36_vk.inkling_tile[42][1];
        /* Compile Qwen4 K-quant tiles separately from the routed IQ tiles. */
        const char *k_tile_i16="vulkan/qwen4_k_tile_i16.spv";
        if (q36_vk_shader_has_capability(k_tile_i16,22)) for (unsigned i=0;i<2;i++) {
            q36_vk.qwen4_k_tile[1][i].path=k_tile_i16;
            q36_vk.qwen4_k_tile_pair[i]=q36_vk.qwen4_k_tile[1][i];
            q36_vk.qwen4_k_tile_pair[i].tokens+=4*Q36_VK_INK_ALT_WEIGHT;
        }
        const char *q6_tile="vulkan/qwen4_k_tile_q6.spv";
        if (q36_vk_shader_has_capability(q6_tile,22)) for (unsigned i=0;i<2;i++) {
            q36_vk.qwen4_k_tile_q6[i]=q36_vk.qwen4_k_tile[1][3+i];
            q36_vk.qwen4_k_tile_q6[i].path=q6_tile;
        }
        const char *q4_tile="vulkan/qwen4_k_tile_q4.spv";
        if (q36_vk.qwen4_k_tile_pair[1].path && q36_vk_shader_has_capability(q4_tile,22)) {
            q36_vk.qwen4_k_tile_pair[2]=q36_vk.qwen4_k_tile_pair[1];
            q36_vk.qwen4_k_tile_pair[2].path=q4_tile;
        }
        for (unsigned i=0;i<2;i++) q36_vk.inkling_down_i16[i].path=iq3_tile_i16;
        const char *situ="vulkan/inkling_situ_i16.spv";
        if (q36_vk.have_storage16 && q36_vk_shader_has_capability(situ,4433)) {
            q36_vk.inkling_situ_i16=q36_vk.tensor_ops[0][10];
            q36_vk.inkling_situ_i16.path=situ;
        }
    }
    q36_vk.ready = true;
    q36_vk_stream_profile_init();
    if (getenv("Q36_VK_PROF") || getenv("Q36_VK_PROF_KERNEL") || getenv("Q36_VK_PROF_OP")) atexit(q36_vk_prof_report);
    pthread_mutex_unlock(&q36_vk_mu);
    return 1;

fail:
    if (q36_vk.device) vkDeviceWaitIdle(q36_vk.device);
    if (q36_vk.query_pool) vkDestroyQueryPool(q36_vk.device, q36_vk.query_pool, NULL);
    for (uint32_t i = 0; i < Q36_VK_CB_RING; i++) {
        if (q36_vk_ring[i].pool) vkDestroyDescriptorPool(q36_vk.device, q36_vk_ring[i].pool, NULL);
        if (q36_vk_ring[i].fence) vkDestroyFence(q36_vk.device, q36_vk_ring[i].fence, NULL);
    }
    memset(q36_vk_ring, 0, sizeof(q36_vk_ring));
    q36_vk_ring_cur = 0;
    if (q36_vk.command_pool) vkDestroyCommandPool(q36_vk.device, q36_vk.command_pool, NULL);
    if (q36_vk.device) vkDestroyDevice(q36_vk.device, NULL);
    if (q36_vk.instance) vkDestroyInstance(q36_vk.instance, NULL);
    memset(&q36_vk, 0, sizeof(q36_vk));
    pthread_mutex_unlock(&q36_vk_mu);
    return 0;
}

static void q36_vk_prof_report(void) {
    fprintf(stderr,
            "q36: Vulkan prof dispatches=%" PRIu64 " record_ms=%.1f flushes=%" PRIu64 " submit_wait_ms=%.1f weight_upload_bytes=%" PRIu64 "\n",
            q36_vk_prof_dispatches,
            (double)q36_vk_prof_record_ns / 1e6,
            q36_vk_prof_flushes,
            (double)q36_vk_prof_submit_ns / 1e6, q36_vk_weight_upload_bytes);
    if (q36_vk_prof_op_n != 0) {
        fprintf(stderr, "q36: Vulkan op profile\n");
        for (uint32_t i = 0; i < q36_vk_prof_op_n; i++) {
            const q36_vk_prof_op_row *r = &q36_vk_prof_op_rows[i];
            fprintf(stderr,
                    "q36:   op %-28s dispatches=%" PRIu64 " flushes=%" PRIu64 " groups=%" PRIu64
                    " record_ms=%.3f submit_wait_ms=%.3f gpu_ms=%.3f wall_ms=%.3f\n",
                    r->name,
                    r->dispatches,
                    r->flushes,
                    r->groups,
                    (double)r->record_ns / 1e6,
                    (double)r->submit_ns / 1e6,
                    (double)r->gpu_ns / 1e6,
                    (double)r->wall_ns / 1e6);
        }
    }
    if (q36_vk_prof_kernel_n != 0) {
        uint64_t total_ns = 0;
        for (uint32_t i = 0; i < q36_vk_prof_kernel_n; i++) total_ns += q36_vk_prof_kernel_rows[i].gpu_ns;
        fprintf(stderr, "q36: Vulkan kernel GPU time total_ms=%.3f\n", (double)total_ns / 1e6);
        for (uint32_t i = 0; i < q36_vk_prof_kernel_n; i++) {
            const q36_vk_prof_kernel_row *r = &q36_vk_prof_kernel_rows[i];
            const double pct = total_ns ? 100.0 * (double)r->gpu_ns / (double)total_ns : 0.0;
            fprintf(stderr,
                    "q36:   %-32s dispatches=%" PRIu64 " groups=%" PRIu64 " gpu_ms=%.3f pct=%.1f\n",
                    r->path,
                    r->dispatches,
                    r->groups,
                    (double)r->gpu_ns / 1e6,
                    pct);
        }
    }
}

void q36_gpu_cleanup(void) {
    pthread_mutex_lock(&q36_vk_mu);
    if (q36_vk.device) vkDeviceWaitIdle(q36_vk.device);
    q36_vk_stream_profile_report();
    q36_vk_batch_recording = false;
    q36_vk_batch_count = 0;
    q36_vk_prof_query_count = 0;
    q36_vk_submit_seq = 0;
    q36_vk_completed_seq = 0;
    q36_vk_hazard_reset();
    q36_vk_b16_ring_destroy_unlocked();
    q36_vk_tensor_free_unlocked(q36_vk_vision_weight);
    q36_vk_vision_weight = NULL;
    while (q36_vk_retired_n) q36_vk_tensor_free_unlocked(q36_vk_retired[--q36_vk_retired_n]);
    q36_vk_release_pools_unlocked();
    q36_vk_weight_cache_free_unlocked();
    q36_vk_tensor_free_unlocked(q36_vk.stream_weight);
    q36_vk_tensor_free_unlocked(q36_vk.flash_batch_input);
    q36_vk_tensor_free_unlocked(q36_vk.flash_batch_output);
    q36_vk.flash_batch_input = q36_vk.flash_batch_output = NULL;
    q36_vk_tensor_free_unlocked(q36_vk.stream_input);
    q36_vk.stream_weight = q36_vk.stream_input = NULL;
    q36_vk.stream_weight_used = 0;
    q36_vk.stream_bank_seq[0] = q36_vk.stream_bank_seq[1] = 0;
    q36_vk.stream_bank = 0;
    q36_vk_tensor_free_unlocked(q36_vk.iq_tables);
    q36_vk.iq_tables = NULL;
    q36_vk_tensor_free_unlocked(q36_vk.ink_tables);
    q36_vk.ink_tables=NULL;
    q36_vk_tensor_free_unlocked(q36_vk.attn_part);
    q36_vk_tensor_free_unlocked(q36_vk.norm_part);
    q36_vk.norm_part = NULL;
    q36_vk.attn_part = NULL;
    q36_vk.attn_part_bytes = 0;
    q36_vk_tensor_free_unlocked(q36_vk.top2_part);
    q36_vk.top2_part = NULL;
    q36_vk.top2_part_bytes = 0;
    q36_vk_kernel_destroy(&q36_vk.ffn_tail);
    q36_vk_kernel_destroy(&q36_vk.top2);
    q36_vk_kernel_destroy(&q36_vk.mtp_head_mask);
    q36_vk_kernel_destroy(&q36_vk.mtp_head_q8);
    q36_vk_kernel_destroy(&q36_vk.mtp_head_q5k);
    q36_vk_kernel_destroy(&q36_vk.mtp_head_iq4_xs);
    q36_vk_kernel_destroy(&q36_gdn_front);
    q36_vk_kernel_destroy(&q36_gdn_front_bf16);
    q36_vk_kernel_destroy(&q36_gdn_front_batch);
    q36_vk_kernel_destroy(&q36_gdn_front_batch_bf16);
    q36_vk_kernel_destroy(&q36_vk.recur_norm_gate);
    q36_vk_kernel_destroy(&q36_vk.recur_norm_gate_q8_k);
    q36_vk_kernel_destroy(&q36_vk.moe_reduce);
    q36_vk_kernel_destroy(&q36_vk.dense_iq3_s_mmq);
    q36_vk_kernel_destroy(&q36_vk.dense_iq3_s_bm96_mmq);
    for (unsigned i = 0; i < 3; i++)
        q36_vk_kernel_destroy(&q36_vk.dense_iq3_s_small[i]);
    q36_vk_kernel_destroy(&q36_vk.dense_iq3_s_bm64_mmq);
    q36_vk_kernel_destroy(&q36_vk.dense_iq1_m);
    q36_vk_kernel_destroy(&q36_vk.dense_extra_mmq);
    q36_vk_kernel_destroy(&q36_vk.dense_iq1_m_mmq);
    q36_vk_kernel_destroy(&q36_vk.dense_iq1_m_bm64_mmq);
    q36_vk_kernel_destroy(&q36_vk.dense_extra_bm64_mmq);
    q36_vk_kernel_destroy(&q36_vk.dense_extra_bm96_mmq);
    for (unsigned i = 0; i < 3; i++)
        q36_vk_kernel_destroy(&q36_vk.dense_extra_small[i]);
    for (unsigned i = 0; i < 7; i++) q36_vk_kernel_destroy(&q36_vk.dense_iq2_s_verify[i]);
    for (unsigned i = 0; i < 7; i++) q36_vk_kernel_destroy(&q36_vk.dense_iq2_xs_verify[i]);
    for (unsigned i = 0; i < 7; i++) q36_vk_kernel_destroy(&q36_vk.dense_iq2_xxs_verify[i]);
    for (unsigned i = 0; i < Q36_VK_IQ_DECODE_TILES; i++)
        q36_vk_kernel_destroy(&q36_vk.dense_iq_packed_decode[i]);
    q36_vk_kernel_destroy(&q36_vk.dense_extra_decode);
    for (unsigned i = 0; i < 7; i++)
        q36_vk_kernel_destroy(&q36_vk.dense_extra_decode_batch[i]);
    q36_vk_kernel_destroy(&q36_vk.dense_iq4_nl_decode);
    q36_vk_kernel_destroy(&q36_vk.dense_iq2_s_decode);
    q36_vk_kernel_destroy(&q36_vk.dense_iq4_xs_mmq);
    q36_vk_kernel_destroy(&q36_vk.dense_iq4_xs_bm64_mmq);
    q36_vk_kernel_destroy(&q36_vk.dense_iq4_xs_bm96_mmq);
    for (unsigned i = 0; i < 3; i++)
        q36_vk_kernel_destroy(&q36_vk.dense_iq4_xs_small[i]);
    q36_vk_kernel_destroy(&q36_vk.dense_iq4_xs_decode);
    for (unsigned i = 0; i < 7; i++)
        q36_vk_kernel_destroy(&q36_vk.dense_iq4_xs_decode_batch[i]);
    for (unsigned i = 0; i < 4; i++)
        q36_vk_kernel_destroy(&q36_vk.dense_iq4_xs_verify_i16[i]);
    q36_vk_kernel_destroy(&q36_vk.dense_iq4_xs_decode_r2);
    q36_vk_kernel_destroy(&q36_vk.dense_iq4_xs);
    q36_vk_kernel_destroy(&q36_vk.dense_kquant_mmq);
    q36_vk_kernel_destroy(&q36_vk.dense_kquant_bm64_mmq);
    for (unsigned i = 0; i < 3; i++)
        q36_vk_kernel_destroy(&q36_vk.dense_kquant_small[i]);
    q36_vk_kernel_destroy(&q36_vk.predequant_pairs);
    q36_vk_kernel_destroy(&q36_vk.dense_q4k_decode_r2);
    q36_vk_kernel_destroy(&q36_vk.dense_iq3_s_decode_packed);
    q36_vk_kernel_destroy(&q36_vk.dense_pack_iq3_s_bm64_mmq);
    q36_vk_kernel_destroy(&q36_vk.dense_pack_iq3_s_bm96_mmq);
    q36_vk_kernel_destroy(&q36_vk.dense_pack_iq2_s_bm96_mmq);
    q36_vk_kernel_destroy(&q36_vk.dense_pack_q4k_bm64_mmq);
    q36_vk_kernel_destroy(&q36_vk.dense_pack_q4k_bm96_mmq);
    q36_vk_kernel_destroy(&q36_vk.dense_pack_q4k_kv_mmq);
    q36_vk_kernel_destroy(&q36_vk.dense_pack_iq3_xxs_bm64_mmq);
    q36_vk_kernel_destroy(&q36_vk.predequant_b16);
    q36_vk_kernel_destroy(&q36_vk.preexpand_i16);
    for (unsigned i = 0; i < 5; i++)
        for (unsigned j = 0; j < 7; j++)
            q36_vk_kernel_destroy(&q36_vk.dense_kquant_verify[i][j]);
    q36_vk_kernel_destroy(&q36_vk.dense_kquant_decode);
    for (unsigned i = 0; i < 4; i++) q36_vk_kernel_destroy(&q36_vk.dense_quant_prefill[i]);
    q36_vk_kernel_destroy(&q36_vk.dense_q2k_decode);
    q36_vk_kernel_destroy(&q36_vk.dense_kquant_decode_r2);
    q36_vk_kernel_destroy(&q36_vk.dense_q5k_decode_r1);
    q36_vk_kernel_destroy(&q36_vk.dense_q4k_decode_r1);
    q36_vk_kernel_destroy(&q36_vk.dense_q3k_decode);
    q36_vk_kernel_destroy(&q36_vk.dense_q4k_decode);
    q36_vk_kernel_destroy(&q36_vk.dense_q5k_decode);
    q36_vk_kernel_destroy(&q36_vk.dense_iq3_s_decode_r4);
    q36_vk_kernel_destroy(&q36_vk.dense_iq3_s_decode_r8);
    q36_vk_kernel_destroy(&q36_vk.dense_iq3_s_decode_r1);
    q36_vk_kernel_destroy(&q36_vk.dense_iq3_s_decode_full);
    q36_vk_kernel_destroy(&q36_vk.dense_iq3_s_decode);
    for (unsigned i = 0; i < 7; i++)
        q36_vk_kernel_destroy(&q36_vk.dense_iq3_s_decode_batch[i]);
    for (unsigned i = 0; i < 3; i++)
        q36_vk_kernel_destroy(&q36_vk.dense_iq3_s_verify_tail[i]);
    q36_vk_kernel_destroy(&q36_vk.dense_iq3_s_mmq_r4);
    q36_vk_kernel_destroy(&q36_vk.dense_iq3_xxs_mmq);
    q36_vk_kernel_destroy(&q36_vk.dense_iq3_xxs_bm96_mmq);
    for (unsigned i = 0; i < 3; i++)
        q36_vk_kernel_destroy(&q36_vk.dense_iq3_xxs_small[i]);
    q36_vk_kernel_destroy(&q36_vk.dense_iq3_xxs_bm64_mmq);
    q36_vk_kernel_destroy(&q36_vk.dense_iq3_xxs_decode_r4);
    q36_vk_kernel_destroy(&q36_vk.muse[0]);
    q36_vk_kernel_destroy(&q36_vk.muse[1]);
    for (unsigned i=0;i<11;i++) q36_vk_kernel_destroy(&q36_vk.muse_decode[i]);
    for (unsigned i=0;i<2;i++) q36_vk_kernel_destroy(&q36_vk.muse_verify[i]);
    for (unsigned i=0;i<24;i++) q36_vk_kernel_destroy(&q36_vk.muse_gqa[i]);
    q36_vk_kernel_destroy(&q36_vk.nc_read_pair);
    for (unsigned i=1;i<NC_OPS;i++) q36_vk_kernel_destroy(&q36_vk.nc[i]);
    for (unsigned i=0;i<4;i++) q36_vk_kernel_destroy(&q36_vk.nc_radix[i]);
    q36_vk_kernel_destroy(&q36_vk.nc_narrow);
    for (unsigned i=0;i<2;i++) for (unsigned j=0;j<5;j++) q36_vk_kernel_destroy(&q36_vk.nc_pair[i][j]);
    q36_vk_kernel_destroy(&q36_vk.nc_pair32);
    for (unsigned i=0;i<=NC_STREAM_GROUP;i++) for (unsigned d=0;d<2;d++)
        for (unsigned j=0;j<4;j++) q36_vk_kernel_destroy(&q36_vk.nc_expert[i][d][j]);
    for (unsigned i=0;i<NC_MTP_WIDTHS;i++) for (unsigned d=0;d<2;d++)
        q36_vk_kernel_destroy(&q36_vk.nc_mtp[i][d]);
    for (unsigned b=0;b<3;b++) for (unsigned i=0;i<4;i++) for (unsigned j=0;j<5;j++)
        q36_vk_kernel_destroy(&q36_vk.nc_k[b][i][j]);
    for (unsigned i=0;i<3;i++) q36_vk_kernel_destroy(&q36_vk.dflash[i]);
    for (unsigned i=0;i<7;i++) {
        q36_vk_kernel_destroy(&q36_vk.muse_q4k_verify[i]);
        q36_vk_kernel_destroy(&q36_vk.muse_iq2_s_verify[i]);
        q36_vk_kernel_destroy(&q36_vk.muse_iq3_s_verify[i]);
    }
    q36_vk_kernel_destroy(&q36_vk.dspark);
    for (unsigned type=0;type<3;type++) for (unsigned n=0;n<7;n++)
        q36_vk_kernel_destroy(&q36_vk.inkling_draft_vocab[type][n]);
    for (unsigned i=0;i<7;i++) q36_vk_kernel_destroy(&q36_vk.inkling_q8_verify[i]);
    q36_vk_kernel_destroy(&q36_vk.inkling_iq2_tile);
    for (unsigned i=0;i<7;i++) q36_vk_kernel_destroy(&q36_vk.inkling_iq_tile_i16[i]);
    for (unsigned i=0;i<2;i++) q36_vk_kernel_destroy(&q36_vk.inkling_down_i16[i]);
    q36_vk_kernel_destroy(&q36_vk.inkling_situ_i16);
    q36_vk_kernel_destroy(&q36_vk.inkling_nv_tile);
    for (unsigned i=0;i<3;i++) q36_vk_kernel_destroy(&q36_vk.inkling_expert_verify[i]);
    for (unsigned t=0;t<2;t++) for (unsigned i=0;i<5;i++) q36_vk_kernel_destroy(&q36_vk.inkling_min_tile[t][i]);
    for (unsigned fmt=0;fmt<Q36_GPU_INK_FORMATS;fmt++) for (unsigned i=0;i<Q36_VK_INK_OPS;i++) q36_vk_kernel_destroy(&q36_vk.tensor_ops[fmt][i]);
    for (unsigned i=0;i<3;i++) for (unsigned j=0;j<5;j++) q36_vk_kernel_destroy(&q36_vk.inkling_float_tile[i][j]);
    for (unsigned i=0;i<4;i++) for (unsigned j=0;j<5;j++) {
        q36_vk_kernel_destroy(&q36_vk.inkling_k_matvec[i][j]);
        q36_vk_kernel_destroy(&q36_vk.inkling_k_tile[i][j]);
    }
    for (unsigned i=0;i<Q36_VK_INK_MAT_TYPES;i++) for (unsigned j=0;j<5;j++) {
        q36_vk_kernel_destroy(&q36_vk.inkling_matvec[i][j]);
        q36_vk_kernel_destroy(&q36_vk.inkling_tile[i][j]);
    }
    q36_vk_kernel_destroy(&q36_vk.dense_iq3_xxs_decode);
    for (unsigned i = 0; i < 7; i++)
        q36_vk_kernel_destroy(&q36_vk.dense_iq3_xxs_decode_batch[i]);
    q36_vk_kernel_destroy(&q36_vk.moe_matvec_fast);
    q36_vk_kernel_destroy(&q36_vk.moe_matvec);
    q36_vk_kernel_destroy(&q36_vk.moe_iq4_xs_single);
    q36_vk_kernel_destroy(&q36_vk.moe_q4_k_single);
    q36_vk_kernel_destroy(&q36_vk.moe_gate_up);
    q36_vk_kernel_destroy(&q36_vk.moe_gate_up_iq4_xs);
    q36_vk_kernel_destroy(&q36_vk.router_topk);
    q36_vk_kernel_destroy(&q36_vk.router_topk_fast);
    q36_vk_kernel_destroy(&q36_vk.moe_tiles);
    q36_vk_kernel_destroy(&q36_vk.qwen4_moe_tiles);
    q36_vk_kernel_destroy(&q36_vk.kv_store);
    q36_vk_kernel_destroy(&q36_vk.kv_store_qwen4_half);
    q36_vk_kernel_destroy(&q36_vk.kv_store_quant);
    q36_vk_kernel_destroy(&q36_vk.nvfp4);
    q36_vk_kernel_destroy(&q36_vk.kv_store_q4_key);
    q36_vk_kernel_destroy(&q36_vk.muse_q4_1);
    q36_vk_kernel_destroy(&q36_vk.kv_store_qwen4);
    q36_vk_kernel_destroy(&q36_vk.rms_norm_rope_kv_quant);
    q36_vk_kernel_destroy(&q36_vk.moe_gate_up_f32b);
    q36_vk_kernel_destroy(&q36_vk.moe_gate_up_decode);
    q36_vk_kernel_destroy(&q36_vk.moe_down_q2k_f32b);
    q36_vk_kernel_destroy(&q36_vk.moe_down_q2k_sum_decode);
    q36_vk_kernel_destroy(&q36_vk.moe_down_q2k_decode_rows);
    q36_vk_kernel_destroy(&q36_vk.moe_gate_up_q4k_f32b);
    q36_vk_kernel_destroy(&q36_vk.moe_down_q4k_sum_decode);
    q36_vk_kernel_destroy(&q36_vk.moe_gate_up_gemm);
    q36_vk_kernel_destroy(&q36_vk.moe_down_gemm);
    q36_vk_kernel_destroy(&q36_vk.attn_decode_fused);
    q36_vk_kernel_destroy(&q36_vk.attn_decode_split);
    q36_vk_kernel_destroy(&q36_vk.attn_decode_gqa6);
    q36_vk_kernel_destroy(&q36_vk.attn_decode_gqa8);
    q36_vk_kernel_destroy(&q36_vk.attn_decode_gqa8_q4);
    q36_vk_kernel_destroy(&q36_vk.attn_decode_gqa6_q4);
    q36_vk_kernel_destroy(&q36_vk.attn_prefill_qtile);
    q36_vk_kernel_destroy(&q36_vk.attn_prefill_qtile2);
    q36_vk_kernel_destroy(&q36_vk.attn_prefill_qtile1_gqa6);
    q36_vk_kernel_destroy(&q36_vk.attn_prefill_qtile1_gqa8);
    q36_vk_kernel_destroy(&q36_vk.attn_prefill_qtile1_gqa6_q4);
    q36_vk_kernel_destroy(&q36_vk.attn_prefill_qtile2_gqa6);
    q36_vk_kernel_destroy(&q36_vk.attn_combine);
    q36_vk_kernel_destroy(&q36_vk.attn_reduce);
    q36_vk_kernel_destroy(&q36_vk.attn_post);
    q36_vk_kernel_destroy(&q36_vk.attn_scores);
    q36_vk_kernel_destroy(&q36_vk.delta_net_cols);
    q36_vk_kernel_destroy(&q36_vk.delta_net_cols_f16);
    q36_vk_kernel_destroy(&q36_vk.delta_net_decode);
    q36_vk_kernel_destroy(&q36_vk.delta_net_decode_reg);
    q36_vk_kernel_destroy(&q36_vk.delta_net_decode_reg_f16);
    q36_vk_kernel_destroy(&q36_vk.delta_net_verify_reg_f16);
    q36_vk_kernel_destroy(&q36_vk.delta_net_verify_from);
    q36_vk_kernel_destroy(&q36_vk.delta_net_verify_from_f16);
    q36_vk_kernel_destroy(&q36_vk.delta_net_replay_from);
    q36_vk_kernel_destroy(&q36_vk.delta_net_replay_from_f16);
    q36_vk_kernel_destroy(&q36_vk.delta_net_fast);
    q36_vk_kernel_destroy(&q36_vk.delta_net);
    q36_vk_kernel_destroy(&q36_vk.delta_gates);
    q36_vk_kernel_destroy(&q36_vk.delta_qk);
    q36_vk_kernel_destroy(&q36_vk.delta_qkv);
    q36_vk_kernel_destroy(&q36_vk.recur_conv_silu_decode);
    q36_vk_kernel_destroy(&q36_vk.conv_silu);
    q36_vk_kernel_destroy(&q36_vk.recur_window);
    q36_vk_kernel_destroy(&q36_vk.copy_rows);
    q36_vk_kernel_destroy(&q36_vk.rms_norm_rope_kv);
    q36_vk_kernel_destroy(&q36_vk.rms_norm_rope);
    q36_vk_kernel_destroy(&q36_vk.rope_mrope);
    q36_vk_kernel_destroy(&q36_vk.rope);
    q36_vk_kernel_destroy(&q36_vk.swiglu);
    q36_vk_kernel_destroy(&q36_vk.swiglu_q8_k);
    q36_vk_kernel_destroy(&q36_vk.rms_norm);
    q36_vk_kernel_destroy(&q36_vk.add_rms_norm);
    q36_vk_kernel_destroy(&q36_vk.rms_norm_partial);
    q36_vk_kernel_destroy(&q36_vk.add_rms_norm_partial);
    q36_vk_kernel_destroy(&q36_vk.rms_norm_finish);
    q36_vk_kernel_destroy(&q36_vk.rms_norm_finish_q8_k);
    q36_vk_kernel_destroy(&q36_vk.add_rms_norm_q8_k);
    q36_vk_kernel_destroy(&q36_vk.quantize_q8_0);
    q36_vk_kernel_destroy(&q36_vk.matmul_q6k_mmq_fast);
    q36_vk_kernel_destroy(&q36_vk.matmul_q5k_mmq_fast);
    q36_vk_kernel_destroy(&q36_vk.matmul_q6k_mmq);
    q36_vk_kernel_destroy(&q36_vk.matmul_q5k_mmq);
    q36_vk_kernel_destroy(&q36_vk.matmul_q8_0_decode_b64);
    q36_vk_kernel_destroy(&q36_vk.matmul_q8_0_decode_q36);
    q36_vk_kernel_destroy(&q36_vk.matmul_q8_0_decode);
    q36_vk_kernel_destroy(&q36_vk.matmul_q8_0_f32b);
    q36_vk_kernel_destroy(&q36_vk.matmul_q8_0_f32b_pair);
    q36_vk_kernel_destroy(&q36_vk.shared_down_tail_decode);
    q36_vk_kernel_destroy(&q36_vk.shared_gate_up_decode);
    for (unsigned i = 0; i < 7; i++) {
        q36_vk_kernel_destroy(&q36_vk.shared_gate_up_verify[i]);
        q36_vk_kernel_destroy(&q36_vk.shared_down_verify[i]);
    }
    q36_vk_kernel_destroy(&q36_vk.matmul_q8_0_mm);
    q36_vk_kernel_destroy(&q36_vk.matmul_q8_0_mm_small);
    q36_vk_kernel_destroy(&q36_vk.matmul_q8_0_mm_f16);
    q36_vk_kernel_destroy(&q36_vk.matmul_q8_0_mm_f16_wide);
    q36_vk_kernel_destroy(&q36_vk.matmul_q8_0_mm_f16_wide128);
    q36_vk_kernel_destroy(&q36_vk.matmul_q8_0_mm_f16_out32);
    q36_vk_kernel_destroy(&q36_vk.matmul_q8_0_f32b_nx);
    q36_vk_kernel_destroy(&q36_vk.matmul_q8_0_prefill_exact);
    for (unsigned i = 0; i < 7; i++)
        q36_vk_kernel_destroy(&q36_vk.matmul_q8_0_verify[i]);
    q36_vk_kernel_destroy(&q36_vk.matmul_q8_0_q36);
    q36_vk_kernel_destroy(&q36_vk.matmul_q8_0);
    q36_vk_kernel_destroy(&q36_vk.matmul_kquant);
    q36_vk_kernel_destroy(&q36_vk.q8_residual_quant);
    for (unsigned i=0;i<2;i++) q36_vk_kernel_destroy(&q36_vk.qwen4_hc_q8_decode[i]);
    q36_vk_kernel_destroy(&q36_vk.nc_act_q8);
    q36_vk_kernel_destroy(&q36_vk.quantize_q8_k);
    q36_vk_kernel_destroy(&q36_vk.directional_steering);
    q36_vk_kernel_destroy(&q36_vk.add);
    q36_vk_kernel_destroy(&q36_vk.matmul_f32);
    q36_vk_kernel_destroy(&q36_vk.matmul_f32_fast);
    q36_vk_kernel_destroy(&q36_vk.matmul_f32_batch);
    q36_vk_kernel_destroy(&q36_vk.matmul_f32_pair);
    q36_vk_kernel_destroy(&q36_vk.matmul_f16);
    q36_vk_kernel_destroy(&q36_vk.matmul_bf16);
    q36_vk_kernel_destroy(&q36_vk.matmul_bf16_fast);
    q36_vk_kernel_destroy(&q36_vk.vision_matmul_f16);
    q36_vk_kernel_destroy(&q36_vk.vision_attention);
    q36_vk_kernel_destroy(&q36_vk.muse_vision_mm);
    q36_vk_kernel_destroy(&q36_vk.muse_vision_attn);
    for (uint32_t i = 0; i < 43; i++) q36_vk_kernel_destroy(&q36_vk.stream_matvec[i]);
    q36_vk_kernel_destroy(&q36_vk.flash_bf16_rows);
    q36_vk_kernel_destroy(&q36_vk.flash_bf16_pair);
    q36_vk_kernel_destroy(&q36_vk.flash_hc_down_pair);
    q36_vk_kernel_destroy(&q36_vk.qwen4_router);
    q36_vk_kernel_destroy(&q36_vk.qwen4_qsa_coarse);
    q36_vk_kernel_destroy(&q36_vk.flash_iq4_nl_tile);
    for (uint32_t i=0; i<2; i++) q36_vk_kernel_destroy(&q36_vk.stream_q8_tile[i]);
    for (uint32_t i=0; i<5; i++) for (uint32_t t=0; t<24; t++) q36_vk_kernel_destroy(&q36_vk.flash_k_large[i][t]);
    for (uint32_t i=0; i<3; i++) q36_vk_kernel_destroy(&q36_vk.qwen4_small[i]);
    q36_vk_kernel_destroy(&q36_vk.flash_delta);
    q36_vk_kernel_destroy(&q36_vk.qwen4_delta);
    q36_vk_kernel_destroy(&q36_vk.qwen4_delta_verify);
    for (unsigned packed=0;packed<2;packed++) for (unsigned i=0;i<5;i++) q36_vk_kernel_destroy(&q36_vk.qwen4_k_routed_tile[packed][i]);
    for (unsigned packed=0;packed<2;packed++) for (unsigned i=0;i<5;i++) q36_vk_kernel_destroy(&q36_vk.qwen4_routed_pair[packed][i]);
    for (uint32_t i=0;i<5;i++) q36_vk_kernel_destroy(&q36_vk.qwen4_k_verify[i]);
    q36_vk_kernel_destroy(&q36_vk.qwen4_mtp_down);
    q36_vk_kernel_destroy(&q36_vk.flash_hc_down);
    q36_vk_kernel_destroy(&q36_vk.flash_silu_q8);
    q36_vk_kernel_destroy(&q36_vk.flash_copy);
    q36_vk_kernel_destroy(&q36_vk.qwen4_hc_quant);
    for (unsigned i=0;i<7;i++) q36_vk_kernel_destroy(&q36_vk.qwen4_expert_raw[i]);
    q36_vk_kernel_destroy(&q36_vk.qwen4_routed_quant);
    q36_vk_kernel_destroy(&q36_vk.qwen4_norm64);
    q36_vk_kernel_destroy(&q36_vk.qwen4_hc_up);
    q36_vk_kernel_destroy(&q36_vk.qwen4_hc_precise_up);
    q36_vk_kernel_destroy(&q36_vk.qwen4_hc_precise_quant);
    q36_vk_kernel_destroy(&q36_vk.qwen4_hc_q8_quant);
    for (unsigned i=0;i<4;i++) q36_vk_kernel_destroy(&q36_vk.qwen4_hc_q8_up[i]);
    q36_vk_kernel_destroy(&q36_vk.hc_batch_quant);
    q36_vk_kernel_destroy(&q36_vk.hc_batch_projection);
    q36_vk_kernel_destroy(&q36_vk.qwen4_expert_pack);
    q36_vk_kernel_destroy(&q36_vk.flash_quantize_compact);
    for (uint32_t i = 0; i < 32; i++) q36_vk_kernel_destroy(&q36_vk.flash_bf16_batch[i]);
    for (uint32_t i = 0; i < 43; i++) q36_vk_kernel_destroy(&q36_vk.flash_matvec_batch[i]);
    for (uint32_t i = 0; i < 2; i++) q36_vk_kernel_destroy(&q36_vk.flash_q8_batch[i]);
    for (unsigned p=0;p<3;p++) for (unsigned i=0;i<4;i++) q36_vk_kernel_destroy(&q36_vk.qwen4_router_proj[p][i]);
    for (unsigned i=0;i<3;i++) q36_vk_kernel_destroy(&q36_vk.qwen4_gate_up[i]);
    for (unsigned i=0;i<2;i++) for (unsigned j=0;j<5;j++) {
        q36_vk_kernel_destroy(&q36_vk.qwen4_iq[i][j]);
        for (unsigned t=0;t<3;t++) q36_vk_kernel_destroy(&q36_vk.qwen4_iq_tile[i][j][t]);
        q36_vk_kernel_destroy(&q36_vk.qwen4_iq_raw[i][j]);
    }
    for (unsigned packed=0;packed<2;packed++) for (unsigned i=0;i<5;i++) {
        q36_vk_kernel_destroy(&q36_vk.qwen4_k[packed][i]);
        q36_vk_kernel_destroy(&q36_vk.qwen4_k_tile[packed][i]);
    }
    for (unsigned i=0;i<3;i++)
        q36_vk_kernel_destroy(&q36_vk.qwen4_k_pair_i16[i]);
    for (unsigned i=0;i<3;i++) q36_vk_kernel_destroy(&q36_vk.qwen4_k_tile_pair[i]);
    for (unsigned i=0;i<2;i++) q36_vk_kernel_destroy(&q36_vk.qwen4_k_tile_q6[i]);
    q36_vk_kernel_destroy(&q36_vk.qwen4_nvfp4_short);
    for (unsigned i=0;i<2;i++) q36_vk_kernel_destroy(&q36_vk.qwen4_kv_span[i]);
    for (unsigned i=0;i<7;i++) q36_vk_kernel_destroy(&q36_vk.qwen4_q8[i]);
    q36_vk_kernel_destroy(&q36_vk.qwen4_q8_packed_wide);
    q36_vk_kernel_destroy(&q36_vk.qwen4_hc_q8_batch);
    for (unsigned i=0;i<7;i++) q36_vk_kernel_destroy(&q36_vk.qwen4_q8_packed[i]);
    for (unsigned i=0;i<5;i++) q36_vk_kernel_destroy(&q36_vk.qwen4_q8_packed_decode[i]);
    q36_vk_kernel_destroy(&q36_vk.qwen4_q8_wide);
    for (unsigned packed=0;packed<2;packed++) for (unsigned n=0;n<2;n++)
        q36_vk_kernel_destroy(&q36_vk.qwen4_q8_direct[packed][n]);
    for (unsigned i=0;i<2;i++) q36_vk_kernel_destroy(&q36_vk.qwen4_shared_q8_pair[i]);
    for (unsigned i=0;i<2;i++) q36_vk_kernel_destroy(&q36_vk.qwen4_shared_q8[i]);
    for (unsigned i=0;i<5;i++) q36_vk_kernel_destroy(&q36_vk.qwen4_q8_decode[i]);
    q36_vk_kernel_destroy(&q36_vk.flash_quantize);
    q36_vk_kernel_destroy(&q36_vk.qwen4_down[0]);
    q36_vk_kernel_destroy(&q36_vk.qwen4_down[1]);
    q36_vk_kernel_destroy(&q36_vk.flash_iq2[0]);
    q36_vk_kernel_destroy(&q36_vk.flash_iq2[1]);
    q36_vk_kernel_destroy(&q36_vk.flash_q2);
    q36_vk_kernel_destroy(&q36_vk.flash_iq4_nl);
    q36_vk_kernel_destroy(&q36_vk.stream_bf16);
    q36_vk_kernel_destroy(&q36_vk.stream_bf16_split);
    q36_vk_kernel_destroy(&q36_vk.stream_q2_0);
    for (uint32_t i = 0; i < 2; i++) q36_vk_kernel_destroy(&q36_vk.stream_q8_dot[i]);
    for (unsigned span=0;span<3;span++) for (unsigned fmt=0;fmt<10;fmt++)
        q36_vk_kernel_destroy(&q36_vk.qwen4_attention[span][fmt]);
    for (uint32_t i=0;i<35;i++) {
        q36_vk_kernel_destroy(&q36_vk.qwen4_ops[i]);
        q36_vk_kernel_destroy(&q36_vk.qwen4_35b_ops[i]);
    }
    for (uint32_t i = 0; i < Q36_VK_CB_RING; i++) {
        if (q36_vk_ring[i].pool) vkDestroyDescriptorPool(q36_vk.device, q36_vk_ring[i].pool, NULL);
        if (q36_vk_ring[i].fence) vkDestroyFence(q36_vk.device, q36_vk_ring[i].fence, NULL);
    }
    memset(q36_vk_ring, 0, sizeof(q36_vk_ring));
    q36_vk_ring_cur = 0;
    if (q36_vk.query_pool) vkDestroyQueryPool(q36_vk.device, q36_vk.query_pool, NULL);
    if (q36_vk.command_pool) vkDestroyCommandPool(q36_vk.device, q36_vk.command_pool, NULL);
    if (q36_vk.device) vkDestroyDevice(q36_vk.device, NULL);
    if (q36_vk.instance) vkDestroyInstance(q36_vk.instance, NULL);
    memset(&q36_vk, 0, sizeof(q36_vk));
    q36_gpu_model_map = NULL;
    q36_gpu_model_size = 0;
    q36_gpu_model_fd = -1;
    q36_gpu_commands_open = false;
    q36_vk_private_bytes = 0;
    q36_vk_private_peak = 0;
    q36_vk_moe_bank_cache = true;
    pthread_mutex_unlock(&q36_vk_mu);
    q36_vk_host_threads_shutdown();
}

static q36_gpu_tensor *q36_gpu_tensor_alloc_persistent(uint64_t bytes, bool clear) {
    if (!q36_gpu_init()) return NULL;
    pthread_mutex_lock(&q36_vk_mu);
    q36_gpu_tensor *tensor = NULL;
    const uint64_t alloc_bytes = bytes ? q36_round_up_u64(bytes, 4) : 4;
    for (uint32_t i = 0; i < q36_vk_pool_n; i++) {
        if (q36_vk_pool[i]->alloc_bytes != alloc_bytes) continue;
        tensor = q36_vk_pool[i];
        q36_vk_pool[i] = q36_vk_pool[--q36_vk_pool_n];
        tensor->bytes = bytes;
        tensor->last_use_seq = 0;
        if (clear) memset(tensor->data, 0, (size_t)alloc_bytes);
        q36_gpu_live_bytes += bytes;
        if (q36_gpu_live_bytes > q36_gpu_peak_bytes) q36_gpu_peak_bytes = q36_gpu_live_bytes;
        break;
    }
    if (!tensor) tensor = q36_vk_tensor_alloc_kind_unlocked(bytes, false, clear);
    pthread_mutex_unlock(&q36_vk_mu);
    return tensor;
}

q36_gpu_tensor *q36_gpu_tensor_alloc(uint64_t bytes) {
    return q36_gpu_tensor_alloc_persistent(bytes, true);
}

q36_gpu_tensor *q36_gpu_tensor_alloc_uninitialized(uint64_t bytes) {
    return q36_gpu_tensor_alloc_persistent(bytes, false);
}

/* Reserve one continuous shader address range. Bind only the new suffix
 * when a resident KV grows, so the old prefix is never allocated twice. */
static bool q36_vk_kv_extend(q36_gpu_tensor *t,uint64_t bytes) {
    if (bytes>t->alloc_bytes) return false;
    if (bytes<=t->bytes) return true;
    VkMemoryRequirements req;
    vkGetBufferMemoryRequirements(q36_vk.device,t->buffer,&req);
    uint64_t start=t->pages ? t->pages->end : 0;
    uint64_t end=q36_round_up_u64(bytes,req.alignment);
    if (end>start) {
        uint64_t size=end-start;
        if (!q36_vk_have_room(size)) return false;
        uint32_t type=q36_vk_find_memory_type(req.memoryTypeBits,VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                        VK_MEMORY_PROPERTY_HOST_COHERENT_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT);
        if (type==UINT32_MAX) return false;
        q36_vk_page *p=calloc(1,sizeof(*p));
        if (!p) return false;
        VkMemoryAllocateInfo ai={.sType=VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
            .allocationSize=size,.memoryTypeIndex=type};
        if (vkAllocateMemory(q36_vk.device,&ai,NULL,&p->memory)!=VK_SUCCESS ||
            vkMapMemory(q36_vk.device,p->memory,0,size,0,(void **)&p->data)!=VK_SUCCESS) {
            if (p->memory) vkFreeMemory(q36_vk.device,p->memory,NULL);
            free(p);
            return false;
        }
        VkSparseMemoryBind range={.resourceOffset=start,.size=size,.memory=p->memory};
        VkSparseBufferMemoryBindInfo buffer={.buffer=t->buffer,.bindCount=1,.pBinds=&range};
        VkBindSparseInfo bind={.sType=VK_STRUCTURE_TYPE_BIND_SPARSE_INFO,
            .bufferBindCount=1,.pBufferBinds=&buffer};
        if (vkQueueBindSparse(q36_vk.queue,1,&bind,VK_NULL_HANDLE)!=VK_SUCCESS) {
            vkUnmapMemory(q36_vk.device,p->memory);
            vkFreeMemory(q36_vk.device,p->memory,NULL);
            free(p);
            return false;
        }
        p->start=start;
        p->end=end;
        p->next=t->pages;
        t->pages=p;
        if (vkQueueWaitIdle(q36_vk.queue)!=VK_SUCCESS) return false;
    }
    q36_gpu_live_bytes+=bytes-t->bytes;
    if (q36_gpu_live_bytes>q36_gpu_peak_bytes) q36_gpu_peak_bytes=q36_gpu_live_bytes;
    t->bytes=bytes;
    return true;
}

q36_gpu_tensor *q36_gpu_kv_alloc(uint64_t bytes,uint64_t limit) {
    if (!q36_vk.sparse_kv || bytes>=limit) return q36_gpu_tensor_alloc(bytes);
    q36_gpu_tensor *t=calloc(1,sizeof(*t));
    if (!t) return NULL;
    t->alloc_bytes=q36_round_up_u64(limit,65536);
    VkBufferCreateInfo info={.sType=VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        .flags=VK_BUFFER_CREATE_SPARSE_BINDING_BIT | VK_BUFFER_CREATE_SPARSE_RESIDENCY_BIT,
        .size=t->alloc_bytes,.usage=VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
               VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT};
    pthread_mutex_lock(&q36_vk_mu);
    if (vkCreateBuffer(q36_vk.device,&info,NULL,&t->buffer)!=VK_SUCCESS || !q36_vk_kv_extend(t,bytes)) {
        q36_vk_tensor_free_unlocked(t);
        t=NULL;
    }
    pthread_mutex_unlock(&q36_vk_mu);
    return t ? t : q36_gpu_tensor_alloc(bytes);
}

bool q36_gpu_kv_paged(const q36_gpu_tensor *t) {
    return t && t->pages;
}

bool q36_gpu_kv_extend(q36_gpu_tensor *t,uint64_t bytes) {
    pthread_mutex_lock(&q36_vk_mu);
    bool ok=t->pages && q36_vk_kv_extend(t,bytes);
    pthread_mutex_unlock(&q36_vk_mu);
    return ok;
}

/* Vulkan sees contiguous addresses. Host checkpoints visit one mapped
 * allocation at a time, in the same byte order as a flat buffer. */
void *q36_gpu_kv_span(q36_gpu_tensor *t,uint64_t off,uint64_t *len) {
    if (!t || off>=t->bytes) return NULL;
    if (*len>t->bytes-off) *len=t->bytes-off;
    if (!t->pages) {
        unsigned char *ptr=q36_gpu_tensor_contents(t);
        return ptr ? ptr+off : NULL;
    }
    pthread_mutex_lock(&q36_vk_mu);
    bool ok=t->last_use_seq<=q36_vk_completed_seq || q36_vk_flush_reason_unlocked("submit_wait_kv");
    pthread_mutex_unlock(&q36_vk_mu);
    if (!ok) return NULL;
    for (q36_vk_page *p=t->pages;p;p=p->next) if (off>=p->start) {
        if (*len>p->end-off) *len=p->end-off;
        return p->data+(off-p->start);
    }
    return NULL;
}

q36_gpu_tensor *q36_gpu_tensor_alloc_scratch(uint64_t bytes) {
    if (!q36_gpu_init()) return NULL;
    pthread_mutex_lock(&q36_vk_mu);
    q36_gpu_tensor *tensor = q36_vk_tensor_alloc_scratch_unlocked(bytes);
    pthread_mutex_unlock(&q36_vk_mu);
    return tensor;
}

q36_gpu_tensor *q36_gpu_tensor_view(const q36_gpu_tensor *base, uint64_t offset, uint64_t bytes) {
    if (!q36_gpu_tensor_range_ok(base, offset, bytes)) return NULL;
    q36_gpu_tensor *view = calloc(1, sizeof(*view));
    if (!view) return NULL;
    view->bytes = bytes;
    view->offset = offset;
    view->owner = (q36_gpu_tensor *)base;
    return view;
}

void q36_gpu_tensor_free(q36_gpu_tensor *tensor) {
    if (!tensor) return;
    pthread_mutex_lock(&q36_vk_mu);
    if (tensor->owner) {
        q36_vk_tensor_free_unlocked(tensor);
    } else {
        q36_vk_tensor_release_unlocked(tensor);
    }
    pthread_mutex_unlock(&q36_vk_mu);
}

uint64_t q36_gpu_tensor_bytes(const q36_gpu_tensor *tensor) {
    return tensor ? tensor->bytes : 0;
}

/* The lazy-submission sync point: any host access to tensor bytes lands
 * here first, so flushing the open batch makes every host-side op see
 * completed GPU results without explicit synchronization at call sites. */
void *q36_gpu_tensor_contents(q36_gpu_tensor *tensor) {
    uint64_t offset = 0;
    q36_gpu_tensor *root = q36_gpu_tensor_root(tensor, &offset);
    if (!root || !root->data || offset > root->bytes) return NULL;
    /* A returned pointer permits host writes too. Wait for pending GPU
     * readers even when the last GPU write finished in an earlier batch. */
    pthread_mutex_lock(&q36_vk_mu);
    int ok = 1;
    if (root->last_use_seq > q36_vk_completed_seq)
        ok = q36_vk_flush_reason_unlocked(q36_vk_tensor_contents_reason);
    pthread_mutex_unlock(&q36_vk_mu);
    if (!ok) return NULL;
    return root->data + offset;
}

static void *q36_vk_tensor_contents_labeled(q36_gpu_tensor *tensor, const char *reason) {
    const char *prev = q36_vk_tensor_contents_reason;
    q36_vk_tensor_contents_reason = reason ? reason : "submit_wait_tensor_contents";
    void *p = q36_gpu_tensor_contents(tensor);
    q36_vk_tensor_contents_reason = prev;
    return p;
}

void *q36_gpu_tensor_contents_named(q36_gpu_tensor *tensor, const char *reason) {
    return q36_vk_tensor_contents_labeled(tensor, reason);
}

static int q36_vk_paged_transfer(q36_gpu_tensor *t,uint64_t off,void *data,uint64_t bytes,bool write) {
    if (!data || !q36_gpu_tensor_range_ok(t,off,bytes)) return 0;
    while (bytes) {
        uint64_t n=bytes;
        void *ptr=q36_gpu_kv_span(t,off,&n);
        if (!ptr || !n) return 0;
        if (write) memcpy(ptr,data,n);
        else memcpy(data,ptr,n);
        off+=n;
        data=(unsigned char *)data+n;
        bytes-=n;
    }
    return 1;
}

int q36_gpu_tensor_write(q36_gpu_tensor *tensor, uint64_t offset, const void *data, uint64_t bytes) {
    if (q36_gpu_kv_paged(tensor)) return q36_vk_paged_transfer(tensor,offset,(void *)data,bytes,true);
    unsigned char *dst = q36_vk_tensor_contents_labeled(tensor, "submit_wait_tensor_write");
    if (!dst || !data || !q36_gpu_tensor_range_ok(tensor, offset, bytes)) return 0;
    memcpy(dst + offset, data, (size_t)bytes);
    return 1;
}

int q36_gpu_tensor_read(const q36_gpu_tensor *tensor, uint64_t offset, void *data, uint64_t bytes) {
    if (q36_gpu_kv_paged(tensor)) return q36_vk_paged_transfer((q36_gpu_tensor *)tensor,offset,data,bytes,false);
    unsigned char *src = q36_vk_tensor_contents_labeled((q36_gpu_tensor *)tensor, "submit_wait_tensor_read");
    if (!src || !data || !q36_gpu_tensor_range_ok(tensor, offset, bytes)) return 0;
    memcpy(data, src + offset, (size_t)bytes);
    return 1;
}

int q36_gpu_tensor_copy(q36_gpu_tensor *dst, uint64_t dst_offset,
                        const q36_gpu_tensor *src, uint64_t src_offset,
                        uint64_t bytes) {
    if (!bytes) return 1;
    if (!q36_gpu_tensor_range_ok(dst, dst_offset, bytes) ||
        !q36_gpu_tensor_range_ok(src, src_offset, bytes)) return 0;
    if (q36_vk.ready && dst && src) {
        uint64_t root_dst_offset = 0;
        uint64_t root_src_offset = 0;
        q36_gpu_tensor *dst_root = q36_gpu_tensor_root(dst, &root_dst_offset);
        q36_gpu_tensor *src_root = q36_gpu_tensor_root(src, &root_src_offset);
        root_dst_offset += dst_offset;
        root_src_offset += src_offset;
        bool overlap = dst_root == src_root &&
                       root_dst_offset < root_src_offset + bytes &&
                       root_src_offset < root_dst_offset + bytes;
        if (dst_root && src_root && dst_root->buffer && src_root->buffer && !overlap) {
            pthread_mutex_lock(&q36_vk_mu);
            VkCommandBuffer cmd;
            int ok = q36_vk_begin_batch_unlocked(&cmd);
            q36_vk_access read={src_root,root_src_offset,root_src_offset+bytes};
            q36_vk_access write={dst_root,root_dst_offset,root_dst_offset+bytes};
            if (ok) {
                bool need_barrier = q36_vk_hazard_all ||
                    q36_vk_hazard_in(q36_vk_hazard_written, q36_vk_hazard_written_n, read) ||
                    q36_vk_hazard_in(q36_vk_hazard_written, q36_vk_hazard_written_n, write) ||
                    q36_vk_hazard_in(q36_vk_hazard_read, q36_vk_hazard_read_n, write);
                if (need_barrier) q36_vk_hazard_barrier(cmd);
            }
            if (ok) {
                VkBufferCopy copy = {
                    .srcOffset = root_src_offset,
                    .dstOffset = root_dst_offset,
                    .size = bytes,
                };
                vkCmdCopyBuffer(cmd, src_root->buffer, dst_root->buffer, 1, &copy);
                src_root->last_use_seq = q36_vk_submit_seq + 1;
                dst_root->last_use_seq = q36_vk_submit_seq + 1;
                q36_vk_hazard_add(q36_vk_hazard_read, &q36_vk_hazard_read_n, read);
                q36_vk_hazard_add(q36_vk_hazard_written, &q36_vk_hazard_written_n, write);
                q36_vk_prof_dispatches++;
                q36_vk_prof_op_add("tensor_copy", 1, 0, 1, 0, 0, 0, 0);
                if (++q36_vk_batch_count >= q36_vk_batch_limit) ok = q36_vk_submit_eager_unlocked(false);
            }
            pthread_mutex_unlock(&q36_vk_mu);
            return ok;
        }
    }
    unsigned char *dstp = q36_vk_tensor_contents_labeled(dst, "submit_wait_tensor_copy_dst");
    unsigned char *srcp = q36_vk_tensor_contents_labeled((q36_gpu_tensor *)src, "submit_wait_tensor_copy_src");
    if (!dstp || !srcp) return 0;
    memmove(dstp + dst_offset, srcp + src_offset, (size_t)bytes);
    return 1;
}

int q36_gpu_begin_commands(void) {
    q36_gpu_commands_open = true;
    return 1;
}

int q36_gpu_flush_commands(void) {
    return q36_gpu_commands_open ? 1 : 0;
}

int q36_gpu_end_commands(void) {
    if (!q36_gpu_commands_open) return 0;
    q36_gpu_commands_open = false;
    return 1;
}

int q36_gpu_synchronize(void) {
    if (!q36_vk.ready) return 1;
    pthread_mutex_lock(&q36_vk_mu);
    int ok = q36_vk_flush_reason_unlocked("submit_wait_explicit");
    pthread_mutex_unlock(&q36_vk_mu);
    return ok && vkDeviceWaitIdle(q36_vk.device) == VK_SUCCESS;
}

int q36_gpu_set_model_map(const void *model_map, uint64_t model_size) {
    if (!model_map || model_size == 0) return 0;
    pthread_mutex_lock(&q36_vk_mu);
    q36_vk_weight_cache_free_unlocked();
    q36_gpu_model_map = model_map;
    q36_gpu_model_size = model_size;
    pthread_mutex_unlock(&q36_vk_mu);
    return 1;
}

int q36_gpu_set_model_fd(int fd) {
    q36_gpu_model_fd = fd;
#if defined(POSIX_FADV_RANDOM)
    if (fd >= 0 && q36_vk_stream.enabled &&
        getenv("Q36_VK_STREAM_READAHEAD") == NULL) {
        (void)posix_fadvise(fd, 0, 0, POSIX_FADV_RANDOM);
    }
#endif
    return fd >= 0;
}

int q36_gpu_set_model_map_range(const void *model_map, uint64_t model_size, uint64_t map_offset, uint64_t map_size) {
    if (!model_map || map_offset > model_size || map_size > model_size - map_offset) return 0;
    pthread_mutex_lock(&q36_vk_mu);
    q36_vk_weight_cache_free_unlocked();
    q36_gpu_model_map = (const unsigned char *)model_map + map_offset;
    q36_gpu_model_size = map_size;
    pthread_mutex_unlock(&q36_vk_mu);
    return 1;
}

int q36_gpu_set_model_map_spans(const void *model_map, uint64_t model_size, const uint64_t *offsets, const uint64_t *sizes, uint32_t count, uint64_t max_tensor_bytes) {
    (void)max_tensor_bytes;
    if (!model_map || (!offsets && count) || (!sizes && count)) return 0;
    for (uint32_t i = 0; i < count; i++) {
        if (offsets[i] > model_size || sizes[i] > model_size - offsets[i]) return 0;
    }
    if (!q36_vk_env_default_on("Q36_VK_PLAN_ARENA"))
        return q36_gpu_set_model_map(model_map, model_size);
    pthread_mutex_lock(&q36_vk_mu);
    q36_vk_weight_cache_free_unlocked();
    q36_gpu_model_map = model_map;
    q36_gpu_model_size = model_size;
    (void)q36_vk_arena_plan_unlocked(sizes, count);
    pthread_mutex_unlock(&q36_vk_mu);
    return 1;
}

int q36_gpu_cache_model_range(const void *model_map, uint64_t model_size, uint64_t offset, uint64_t bytes, const char *label) {
    (void)label;
    const unsigned char *source = q36_gpu_weight_bytes(model_map, model_size, offset, bytes);
    int ok;
    if (!source) return 0;
    pthread_mutex_lock(&q36_vk_mu);
    q36_vk_weight_copy_parallel = true;
    ok = q36_vk_weight_get_unlocked(source, bytes) != NULL;
    q36_vk_weight_copy_parallel = false;
    pthread_mutex_unlock(&q36_vk_mu);
    return ok;
}

int q36_gpu_finish_model_cache(void) {
    pthread_mutex_lock(&q36_vk_mu);
    q36_vk.arena_plan = NULL;
    free(q36_vk.arena_plan_sizes);
    q36_vk.arena_plan_sizes = NULL;
    q36_vk.arena_plan_count = 0;
    q36_vk.arena_plan_next = 0;
    pthread_mutex_unlock(&q36_vk_mu);
    return 1;
}

/* The encrypted deployment stream carries (offset, size) in network byte
 * order, followed by that tensor. Stage directly into the same weight arena
 * used by mmap prewarm; no second model copy or inference-time I/O is needed. */
int q36_gpu_cache_model_range_from_fd(const void *map, uint64_t size,
    uint64_t offset, uint64_t bytes, int fd) {
    const void *source = q36_gpu_weight_bytes(map,size,offset,bytes);
    uint8_t header[16];
    uint64_t have = 0;
    while (have < sizeof(header)) {
        ssize_t n = read(fd,header+have,sizeof(header)-have);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) return 0;
        have += n;
    }
    uint64_t got_offset = 0, got_bytes = 0;
    for (uint32_t i = 0; i < 8; i++) {
        got_offset = (got_offset<<8) | header[i];
        got_bytes = (got_bytes<<8) | header[8+i];
    }
    if (!source || got_offset != offset || got_bytes != bytes) return 0;
    pthread_mutex_lock(&q36_vk_mu);
    q36_gpu_tensor *tensor = q36_vk_arena_alloc_unlocked(bytes);
    uint64_t base = 0;
    q36_gpu_tensor *root = q36_gpu_tensor_root(tensor,&base);
    have = 0;
    while (root && have < bytes) {
        uint64_t count = bytes-have;
        if (count > (4u<<20)) count = 4u<<20;
        ssize_t n = read(fd,root->data+base+have,count);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) break;
        have += n;
    }
    q36_vk_weight *w = have == bytes ? calloc(1,sizeof(*w)) : NULL;
    if (w) {
        w->source = source;
        w->bytes = bytes;
        w->tensor = tensor;
        q36_vk_weight_insert_unlocked(w);
        q36_vk_weight_upload_bytes += bytes;
    } else q36_vk_tensor_free_unlocked(tensor);
    pthread_mutex_unlock(&q36_vk_mu);
    return w != NULL;
}

int q36_gpu_cache_q8_f16_range(const void *model_map, uint64_t model_size, uint64_t offset, uint64_t bytes, uint64_t in_dim, uint64_t out_dim, const char *label) {
    (void)in_dim;
    (void)out_dim;
    return q36_gpu_cache_model_range(model_map, model_size, offset, bytes, label);
}

static void q36_vk_prepare_dense_kernels(void) {
    /* RADV pipeline creation can take seconds.  Do it while the dense model
     * opens instead of charging the first prompt that reaches each shape. */
    q36_vk_kernel *kernels[] = {
        &q36_vk.attn_prefill_qtile1_gqa6,
        &q36_vk.dense_iq3_xxs_bm96_mmq,
        &q36_vk.dense_iq3_s_bm96_mmq,
        &q36_vk.dense_iq4_xs_bm96_mmq,
        &q36_vk.dense_extra_bm96_mmq,
        &q36_vk.dense_iq1_m_mmq,
        &q36_vk.dense_iq1_m_bm64_mmq,
        &q36_vk.rms_norm_partial,
        &q36_vk.add_rms_norm_partial,
        &q36_vk.rms_norm_finish,
        &q36_vk.rms_norm_finish_q8_k,
        &q36_vk.dense_kquant_decode_r2,
        &q36_vk.dense_q5k_decode_r1,
        &q36_vk.dense_q4k_decode_r1,
        &q36_vk.dense_q3k_decode,
        &q36_vk.dense_iq4_nl_decode,
        &q36_vk.dense_iq2_s_decode,
        &q36_vk.dense_iq3_s_mmq,
        &q36_vk.dense_iq3_s_bm64_mmq,
        &q36_vk.dense_iq3_s_small[0],
        &q36_vk.dense_iq3_s_small[1],
        &q36_vk.dense_iq3_s_small[2],
        &q36_vk.dense_iq3_s_mmq_r4,
        &q36_vk.dense_iq3_xxs_mmq,
        &q36_vk.dense_iq3_xxs_small[0],
        &q36_vk.dense_iq3_xxs_small[1],
        &q36_vk.dense_iq3_xxs_small[2],
        &q36_vk.dense_iq3_xxs_bm64_mmq,
        &q36_vk.add_rms_norm_q8_k,
        &q36_vk.dense_iq4_xs_decode_r2,
        &q36_vk.dense_iq4_xs_mmq,
        &q36_vk.dense_iq4_xs_bm64_mmq,
        &q36_vk.dense_iq4_xs_small[0],
        &q36_vk.dense_iq4_xs_small[1],
        &q36_vk.dense_iq4_xs_small[2],
        &q36_vk.matmul_q8_0_mm_small,
        &q36_vk.dense_kquant_mmq,
        &q36_vk.dense_kquant_bm64_mmq,
        &q36_vk.dense_extra_bm64_mmq,
        &q36_vk.dense_kquant_small[0],
        &q36_vk.dense_kquant_small[1],
        &q36_vk.dense_kquant_small[2],
        &q36_vk.dense_extra_small[0],
        &q36_vk.dense_extra_small[1],
        &q36_vk.dense_extra_small[2],
        &q36_vk.predequant_b16,
        &q36_vk.dense_iq3_s_decode,
        &q36_vk.dense_iq3_s_decode_full,
        &q36_vk.dense_iq3_s_decode_r1,
        &q36_vk.dense_iq3_s_decode_r4,
        &q36_vk.dense_iq3_s_decode_r8,
        &q36_vk.dense_iq3_xxs_decode_r4,
        &q36_vk.dense_q4k_decode,
        &q36_vk.dense_kquant_decode,
    };
    if (!q36_vk_env_default_on("Q36_VK_PREPARE_DENSE")) return;
    pthread_mutex_lock(&q36_vk_mu);
    for (uint32_t i = 0; i < sizeof(kernels) / sizeof(kernels[0]); i++) {
        if (!q36_vk_kernel_init(kernels[i])) break;
    }
    pthread_mutex_unlock(&q36_vk_mu);
}

void q36_gpu_set_dense_model(bool dense) {
    q36_gpu_dense_model = dense;
    q36_gpu_dense_prefill_exact = false;
    if (dense) q36_vk_prepare_dense_kernels();
}

void q36_gpu_set_dense_prefill_exact(bool enabled) {
    q36_gpu_dense_prefill_exact = enabled;
}

void q36_gpu_set_ssd_streaming(bool enabled) {
    pthread_mutex_lock(&q36_vk_mu);
    if (q36_vk_stream.enabled != enabled) {
        q36_vk_stream.runtime_cap = 0;
        q36_vk_stream.allocation_failures = 0;
        q36_vk_stream_cache_release_unlocked(true);
        q36_vk_stream.enabled = enabled;
    }
    q36_vk_moe_bank_cache = !enabled;
    pthread_mutex_unlock(&q36_vk_mu);
}

void q36_gpu_set_streaming_full_layers(uint32_t layers) {
    pthread_mutex_lock(&q36_vk_mu);
    q36_vk_stream.full_layers = layers;
    q36_vk_moe_bank_cache = !q36_vk_stream.enabled || layers != 0;
    pthread_mutex_unlock(&q36_vk_mu);
}

void q36_gpu_set_streaming_expert_cache_budget(uint32_t experts) {
    pthread_mutex_lock(&q36_vk_mu);
    if (q36_vk_stream.budget != experts) {
        q36_vk_stream.runtime_cap = 0;
        q36_vk_stream.allocation_failures = 0;
        q36_vk_stream_cache_release_unlocked(true);
        q36_vk_stream.budget = experts;
    }
    pthread_mutex_unlock(&q36_vk_mu);
}

void q36_gpu_set_streaming_expert_cache_expert_bytes(uint64_t bytes) {
    pthread_mutex_lock(&q36_vk_mu);
    if (q36_vk_stream.configured_expert_bytes != bytes || q36_vk_stream.padded[0]) {
        q36_vk_stream.runtime_cap = 0;
        q36_vk_stream.allocation_failures = 0;
        q36_vk_stream_cache_release_unlocked(true);
        q36_vk_stream.configured_expert_bytes = bytes;
        memset(q36_vk_stream.padded,0,sizeof(q36_vk_stream.padded));
    }
    pthread_mutex_unlock(&q36_vk_mu);
}
static void q36_vk_stream_cache_layout(
        uint64_t gate_bytes, uint64_t up_bytes, uint64_t down_bytes, bool padded) {
    uint64_t total = 0;
    if (gate_bytes <= UINT64_MAX - up_bytes &&
        gate_bytes + up_bytes <= UINT64_MAX - down_bytes)
        total = gate_bytes + up_bytes + down_bytes;
    uint64_t strides[3]={padded ? gate_bytes : 0,padded ? up_bytes : 0,padded ? down_bytes : 0};
    pthread_mutex_lock(&q36_vk_mu);
    if (total!=q36_vk_stream.configured_expert_bytes || memcmp(strides,q36_vk_stream.padded,sizeof(strides))) {
        q36_vk_stream_cache_release_unlocked(true);
        q36_vk_stream.runtime_cap=q36_vk_stream.allocation_failures=0;
        q36_vk_stream.configured_expert_bytes=total;
        memcpy(q36_vk_stream.padded,strides,sizeof(strides));
    }
    pthread_mutex_unlock(&q36_vk_mu);
}

void q36_gpu_set_streaming_expert_cache_layout(uint64_t gate, uint64_t up, uint64_t down) {
    q36_vk_stream_cache_layout(gate,up,down,false);
}

void q36_gpu_qwen4_stream_cache_layout(uint64_t gate, uint64_t up, uint64_t down) {
    q36_vk_stream_cache_layout(gate,up,down,true);
}

void q36_gpu_set_uma_reserve(uint64_t bytes) {
    pthread_mutex_lock(&q36_vk_mu);
    q36_vk.check_uma=true;
    q36_vk.uma_reserve=bytes;
    pthread_mutex_unlock(&q36_vk_mu);
}

/* UMA device memory competes with the desktop. Swap and reclaimable
 * kernel slabs cannot be relied on to back a pinned Vulkan allocation. */
uint64_t q36_gpu_uma_available(void) {
#ifdef __linux__
    if (q36_vk.bc250 || q36_vk.props.deviceType==VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU) {
        FILE *fp=fopen("/proc/meminfo","r");
        if (!fp) return 0;
        unsigned long long avail=0,unused=0,cached=0,shared=0,dirty=0,writeback=0;
        char line[128];
        while (fgets(line,sizeof(line),fp)) {
            if (sscanf(line,"MemAvailable: %llu",&avail)==1 ||
                sscanf(line,"MemFree: %llu",&unused)==1 ||
                sscanf(line,"Cached: %llu",&cached)==1 ||
                sscanf(line,"Dirty: %llu",&dirty)==1 ||
                sscanf(line,"Writeback: %llu",&writeback)==1) continue;
            if (sscanf(line,"Shmem: %llu",&shared)==1) break;
        }
        fclose(fp);
        shared+=dirty+writeback;
        uint64_t pages=unused+(cached>shared ? cached-shared : 0);
        return (avail<pages ? avail : pages)*1024;
    }
#endif
    return UINT64_MAX;
}

uint64_t q36_gpu_recommended_working_set_size(void) {
    if (!q36_vk.ready) return 0;
    return q36_vk_memory_total();
}

uint32_t q36_gpu_stream_expert_cache_configured_count(void) {
    return q36_vk_stream.runtime_cap ? q36_vk_stream.runtime_cap : q36_vk_stream.budget;
}

uint32_t q36_gpu_stream_expert_cache_current_count(void) {
    pthread_mutex_lock(&q36_vk_mu);
    uint32_t count = q36_vk_stream.nc_used;
    for (unsigned i=0;i<Q36_VK_STREAM_MAX_LAYERS;i++)
        if (q36_vk_stream.bank[i][0] || q36_vk_stream.borrowed==i+1)
            count+=q36_vk_stream.table[i].n_total_expert;
    for (uint32_t i = 0; i < q36_vk_stream.cap; i++) count += q36_vk_stream.entry[i].valid ? 1u : 0u;
    pthread_mutex_unlock(&q36_vk_mu);
    return count;
}

/* NemoChonk's mixed-stride banks live in the model runtime. Keep the
 * common memory report in sync without inventing Qwen cache entries. */
void q36_gpu_nc_cache_stats(unsigned used,unsigned size,uint64_t hits,uint64_t misses,
                            uint64_t loads,uint64_t evictions) {
    pthread_mutex_lock(&q36_vk_mu);
    q36_vk_stream.nc_used=used;
    q36_vk_stream.budget=q36_vk_stream.runtime_cap=size;
    q36_vk_stream.indexed=true;
    q36_vk_stream.hits=hits;
    q36_vk_stream.misses=misses;
    q36_vk_stream.loads=loads;
    q36_vk_stream.evictions=evictions;
    pthread_mutex_unlock(&q36_vk_mu);
}

void q36_gpu_stream_expert_cache_reset_route_hotness(void) {
    pthread_mutex_lock(&q36_vk_mu);
    memset(q36_vk_stream.route_hotness, 0, sizeof(q36_vk_stream.route_hotness));
    q36_vk_stream.hotness_decay_token = q36_vk_stream.route_tokens;
    pthread_mutex_unlock(&q36_vk_mu);
}

void q36_gpu_stream_expert_cache_note_tokens(uint32_t n_tokens) {
    if ((!q36_vk_stream.enabled && !q36_vk_stream.scratch[0]) || n_tokens == 0) return;
    pthread_mutex_lock(&q36_vk_mu);
    q36_vk_stream.phase = n_tokens == 1u ? 1u : 0u;
    if (q36_vk_stream.route_tokens <= UINT64_MAX - n_tokens) {
        q36_vk_stream.route_tokens += n_tokens;
    } else {
        q36_vk_stream.route_tokens = UINT64_MAX;
    }
    q36_vk_stream_decay_hotness_unlocked();
    pthread_mutex_unlock(&q36_vk_mu);
}

void q36_gpu_stream_expert_cache_release_resident(void) {
    pthread_mutex_lock(&q36_vk_mu);
    q36_vk_stream_cache_release_unlocked(true);
    pthread_mutex_unlock(&q36_vk_mu);
}

uint32_t q36_gpu_stream_expert_cache_budget_for_expert_size(uint64_t gate_expert_bytes, uint64_t up_expert_bytes, uint64_t down_expert_bytes) {
    if (gate_expert_bytes == 0 || up_expert_bytes == 0 || down_expert_bytes == 0) return 0;
    uint64_t total = gate_expert_bytes + up_expert_bytes;
    if (total < gate_expert_bytes || total > UINT64_MAX - down_expert_bytes) return 0;
    total += down_expert_bytes;
    if (q36_vk_stream.configured_expert_bytes != 0 && q36_vk_stream.configured_expert_bytes != total) return 0;
    return q36_vk_stream.runtime_cap ? q36_vk_stream.runtime_cap : q36_vk_stream.budget;
}

int q36_gpu_stream_expert_cache_seed_selected(const q36_gpu_stream_expert_table *table, const int32_t *selected_ids, uint32_t n_selected) {
    return q36_vk_stream_cache_prepare_i32(table, selected_ids, NULL, n_selected, NULL) ? 1 : 0;
}

int q36_gpu_stream_expert_cache_begin_selected_load(const q36_gpu_stream_expert_table *table, const int32_t *selected_ids, uint32_t n_selected) {
    return q36_gpu_stream_expert_cache_seed_selected(table, selected_ids, n_selected);
}

int q36_gpu_stream_expert_cache_prepare_selected_batch(const q36_gpu_stream_expert_table *table, const int32_t *selected_ids, uint32_t n_tokens, uint32_t n_selected) {
    uint64_t n = (uint64_t)n_tokens * n_selected;
    if (n > UINT32_MAX) return 0;
    return q36_vk_stream_cache_prepare_i32(table, selected_ids, NULL, (uint32_t)n, NULL) ? 1 : 0;
}

int q36_gpu_stream_expert_cache_load_layer(const q36_gpu_stream_expert_table *table) {
    if (!table || table->n_total_expert == 0) return 0;
    uint32_t n = table->n_total_expert;
    uint32_t budget = q36_gpu_stream_expert_cache_configured_count();
    if (budget != 0 && n > budget) n = budget;
    int32_t *ids = malloc((size_t)n * sizeof(ids[0]));
    if (!ids) return 0;
    for (uint32_t i = 0; i < n; i++) ids[i] = (int32_t)i;
    int ok = q36_vk_stream_cache_prepare_i32(table, ids, NULL, n, NULL) ? 1 : 0;
    free(ids);
    return ok;
}

int q36_gpu_stream_expert_cache_seed_from_layer_selected(const q36_gpu_stream_expert_table *table, const q36_gpu_tensor *selected, uint32_t n_tokens, uint32_t n_seed_tokens, uint32_t n_selected) {
    if (!selected || n_selected == 0) return 0;
    if (n_seed_tokens > n_tokens) n_seed_tokens = n_tokens;
    uint64_t n = (uint64_t)n_seed_tokens * n_selected;
    if (n > UINT32_MAX || !q36_gpu_tensor_range_ok(selected, 0, n * sizeof(int32_t))) return 0;
    const int32_t *ids = q36_vk_tensor_contents_labeled((q36_gpu_tensor *)selected, "submit_wait_stream_seed_selected");
    if (!ids) return 0;
    return q36_vk_stream_cache_prepare_i32(table, ids, NULL, (uint32_t)n, NULL) ? 1 : 0;
}

int q36_gpu_stream_expert_cache_release_layer_cache(void) {
    return 1;
}

int q36_gpu_stream_expert_cache_seed_experts(const q36_gpu_stream_expert_table *table, const int32_t *expert_ids, const uint32_t *expert_priorities, uint32_t n_experts) {
    return q36_vk_stream_cache_prepare_i32(table, expert_ids, expert_priorities, n_experts, NULL) ? 1 : 0;
}

int q36_gpu_stream_expert_cache_bias_experts(const q36_gpu_stream_expert_table *table, const int32_t *expert_ids, const uint32_t *expert_priorities, uint32_t n_experts) {
    if (!table || !expert_ids || table->layer >= Q36_VK_STREAM_MAX_LAYERS) return 0;
    pthread_mutex_lock(&q36_vk_mu);
    for (uint32_t i = 0; i < n_experts; i++) {
        int32_t expert = expert_ids[i];
        if (expert < 0 || (uint32_t)expert >= table->n_total_expert ||
            (uint32_t)expert >= Q36_VK_STREAM_MAX_EXPERTS) {
            pthread_mutex_unlock(&q36_vk_mu);
            return 0;
        }
        uint32_t priority = expert_priorities ? expert_priorities[i] : 1u;
        uint32_t *bias = &q36_vk_stream.route_bias[table->layer][expert];
        if (priority > *bias) {
            *bias = priority;
            q36_vk_stream.has_route_bias = true;
        }
    }
    pthread_mutex_unlock(&q36_vk_mu);
    return 1;
}

void q36_gpu_print_memory_report(const char *label) {
    uint64_t arena_reserved = 0, arena_used = 0, arena_max_slack = 0;
    uint32_t arena_blocks = 0;
    for (q36_vk_arena_block *b = q36_vk.arena; b; b = b->next) {
        arena_reserved += b->base->alloc_bytes;
        arena_used += b->used;
        if (b->base->alloc_bytes - b->used > arena_max_slack)
            arena_max_slack = b->base->alloc_bytes - b->used;
        arena_blocks++;
    }
    fprintf(stderr,
            "q36: Vulkan memory%s%s live=%" PRIu64 " peak=%" PRIu64
            " arena=%" PRIu64 "/%" PRIu64 " arena_blocks=%u arena_max_slack=%" PRIu64
            " scratch_private=%" PRIu64 " scratch_private_peak=%" PRIu64
            " scratch_private_limit=%" PRIu64
            " weight_upload_bytes=%" PRIu64 " fd=%d ssd_streaming=%s cache=%u/%u requested=%u allocation_failures=%u lookup=%s lookup_steps=%" PRIu64 " hits=%" PRIu64 " misses=%" PRIu64 " loads=%" PRIu64 " evictions=%" PRIu64 " device=%s api=%u.%u.%u\n",
            label ? " " : "",
            label ? label : "",
            q36_gpu_live_bytes,
            q36_gpu_peak_bytes,
            arena_used,
            arena_reserved,
            arena_blocks,
            arena_max_slack,
            q36_vk_private_bytes,
            q36_vk_private_peak,
            (uint64_t)Q36_VK_PRIVATE_LIMIT,
            q36_vk_weight_upload_bytes,
            q36_gpu_model_fd,
            q36_vk_stream.scratch[0] ? "autotomy" : q36_vk_stream.enabled ? "on" : "off",
            q36_gpu_stream_expert_cache_current_count(),
            q36_vk_stream.cap ? q36_vk_stream.cap : q36_gpu_stream_expert_cache_configured_count(),
            q36_vk_stream.budget,
            q36_vk_stream.allocation_failures,
            q36_vk_stream.indexed ? "index" : "scan",
            q36_vk_stream.lookup_steps,
            q36_vk_stream.hits,
            q36_vk_stream.misses,
            q36_vk_stream.loads,
            q36_vk_stream.evictions,
            q36_vk.props.deviceName[0] ? q36_vk.props.deviceName : "uninitialized",
            VK_VERSION_MAJOR(q36_vk.api_version),
            VK_VERSION_MINOR(q36_vk.api_version),
            VK_VERSION_PATCH(q36_vk.api_version));
}

void q36_gpu_prof_reset(void) {
    pthread_mutex_lock(&q36_vk_mu);
    (void)q36_vk_flush_reason_unlocked("submit_wait_prof_reset");
    q36_vk_prof_reset();
    pthread_mutex_unlock(&q36_vk_mu);
}

void q36_gpu_prof_report(const char *label) {
    pthread_mutex_lock(&q36_vk_mu);
    (void)q36_vk_flush_reason_unlocked("submit_wait_prof_report");
    pthread_mutex_unlock(&q36_vk_mu);
    if (label && label[0]) fprintf(stderr, "q36: Vulkan prof label=%s\n", label);
    q36_vk_prof_report();
}

static int q36_vk_matmul_dense(q36_vk_kernel *kernel,
                               q36_gpu_tensor *out,
                               const void *model_map,
                               uint64_t model_size,
                               uint64_t weight_offset,
                               uint64_t weight_bytes,
                               uint64_t in_dim,
                               uint64_t out_dim,
                               const q36_gpu_tensor *x,
                               uint64_t n_tok,
                               float scale) {
    uint64_t out_bytes = 0;
    uint64_t in_bytes = 0;
    if (!q36_u64_mul_ok(n_tok, out_dim, &out_bytes) || !q36_u64_mul_ok(out_bytes, sizeof(float), &out_bytes)) return 0;
    if (!q36_u64_mul_ok(n_tok, in_dim, &in_bytes) || !q36_u64_mul_ok(in_bytes, sizeof(float), &in_bytes)) return 0;
    if (!q36_gpu_tensor_range_ok(out, 0, out_bytes) || !q36_gpu_tensor_range_ok(x, 0, in_bytes)) return 0;
    if (in_dim > UINT32_MAX || out_dim > UINT32_MAX || n_tok > UINT32_MAX) return 0;

    const unsigned char *source = q36_gpu_weight_bytes(model_map, model_size, weight_offset, weight_bytes);
    if (!source) return 0;

    pthread_mutex_lock(&q36_vk_mu);
    q36_gpu_tensor *weights = q36_vk_weight_get_unlocked(source, weight_bytes);
    if (!weights) {
        pthread_mutex_unlock(&q36_vk_mu);
        return 0;
    }

    struct {
        uint32_t in_dim;
        uint32_t out_dim;
        uint32_t n_tok;
        float scale;
    } push = { (uint32_t)in_dim, (uint32_t)out_dim, (uint32_t)n_tok, scale };
    const q36_gpu_tensor *bindings[3] = { weights, x, out };
    const char *op = kernel == &q36_vk.matmul_f16 ? "dense_f16" :
        kernel == &q36_vk.matmul_bf16 || kernel == &q36_vk.matmul_bf16_fast ? "dense_bf16" : "dense_f32";
    int ok = q36_vk_run_unlocked(op,
                                 kernel, bindings, &push, sizeof(push),
                                 (uint32_t)out_dim,
                                 kernel == &q36_vk.matmul_f32_batch ? (uint32_t)((n_tok + 15u) / 16u) :
                                 kernel == &q36_vk.matmul_f32_pair ? (uint32_t)(n_tok/2) : (uint32_t)n_tok, 1);
    pthread_mutex_unlock(&q36_vk_mu);
    return ok;
}


int q36_gpu_matmul_f16_tensor(q36_gpu_tensor *out,
                              const void *model_map,
                              uint64_t model_size,
                              uint64_t weight_offset,
                              uint64_t in_dim,
                              uint64_t out_dim,
                              const q36_gpu_tensor *x,
                              uint64_t n_tok) {
    uint64_t elems = 0;
    if (!q36_u64_mul_ok(in_dim, out_dim, &elems)) return 0;
    return q36_vk_matmul_dense(&q36_vk.matmul_f16, out, model_map, model_size, weight_offset,
                               elems * sizeof(uint16_t), in_dim, out_dim, x, n_tok, 1.0f);
}

int q36_gpu_matmul_bf16_scaled_tensor(q36_gpu_tensor *out,
                                      const void *model_map, uint64_t model_size,
                                      uint64_t weight_offset, uint64_t in_dim,
                                      uint64_t out_dim, const q36_gpu_tensor *x,
                                      uint64_t n_tok, float scale) {
    uint64_t elems, bytes;
    if (!q36_u64_mul_ok(in_dim, out_dim, &elems) ||
        !q36_u64_mul_ok(elems, sizeof(uint16_t), &bytes)) return 0;
    q36_vk_kernel *kernel = q36_vk_use_f32_fast() && (in_dim & 3u) == 0u ?
        &q36_vk.matmul_bf16_fast : &q36_vk.matmul_bf16;
    return q36_vk_matmul_dense(kernel, out, model_map, model_size, weight_offset,
                               bytes, in_dim, out_dim, x, n_tok, scale);
}

int q36_gpu_muse_vision_mm(q36_gpu_tensor *out, const q36_gpu_tensor *x,
                           const q36_gpu_tensor *weight, const uint32_t params[8]) {
    const q36_gpu_tensor *bindings[] = {weight,x,out};
    pthread_mutex_lock(&q36_vk_mu);
    int ok = q36_vk_run_unlocked("muse_vision_mm",&q36_vk.muse_vision_mm,
                                 bindings,params,32,(params[4]+63)/64,(params[2]+63)/64,1);
    pthread_mutex_unlock(&q36_vk_mu);
    return ok;
}

int q36_gpu_muse_vision_attn(q36_gpu_tensor *out, const q36_gpu_tensor *qkv,
                             unsigned w, unsigned h, unsigned mode) {
    const q36_gpu_tensor *bindings[] = {qkv,out};
    uint32_t push[] = {w,h,mode};
    pthread_mutex_lock(&q36_vk_mu);
    int ok = q36_vk_run_unlocked("muse_vision_attn",&q36_vk.muse_vision_attn,
                                 bindings,push,sizeof(push),(w+15)/16,h,16);
    pthread_mutex_unlock(&q36_vk_mu);
    return ok;
}

int q36_gpu_vision_stream_init(uint64_t max_weight_bytes) {
    if (q36_vk_vision_weight && q36_vk_vision_weight->bytes >= max_weight_bytes)
        return 1;
    q36_gpu_tensor_free(q36_vk_vision_weight);
    q36_vk_vision_weight = q36_gpu_tensor_alloc_uninitialized(max_weight_bytes);
    return q36_vk_vision_weight != NULL;
}

void q36_gpu_vision_stream_release(void) {
    q36_gpu_tensor_free(q36_vk_vision_weight);
    q36_vk_vision_weight = NULL;
}

int q36_gpu_vision_matmul_f16_disk(q36_gpu_tensor *out, int fd,
                                   uint64_t offset, uint64_t in_dim,
                                   uint64_t out_dim,
                                   const q36_gpu_tensor *x,
                                   uint64_t n_tok) {
    uint64_t weight_bytes = in_dim * out_dim * sizeof(uint16_t);
    if (!q36_vk_vision_weight || weight_bytes > q36_vk_vision_weight->bytes ||
        in_dim > UINT32_MAX || out_dim > UINT32_MAX || n_tok > UINT32_MAX)
        return 0;
    unsigned char *dst = q36_gpu_tensor_contents_named(
        q36_vk_vision_weight, "submit_wait_vision_weight_reuse");
    if (!dst) return 0;
    uint64_t done = 0;
    while (done < weight_bytes) {
        ssize_t n = pread(fd, dst + done, (size_t)(weight_bytes - done),
                          (off_t)(offset + done));
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) return 0;
        done += (uint64_t)n;
    }
    pthread_mutex_lock(&q36_vk_mu);
    struct {
        uint32_t in_dim;
        uint32_t out_dim;
        uint32_t n_tok;
        float scale;
    } push = {(uint32_t)in_dim, (uint32_t)out_dim, (uint32_t)n_tok, 1.0f};
    const q36_gpu_tensor *bindings[3] = {q36_vk_vision_weight, x, out};
    int ok = q36_vk_run_unlocked("vision_f16", &q36_vk.vision_matmul_f16,
                                 bindings, &push, sizeof(push),
                                 ((uint32_t)out_dim + 15u) / 16u,
                                 ((uint32_t)n_tok + 15u) / 16u, 1);
    pthread_mutex_unlock(&q36_vk_mu);
    return ok;
}

int q36_gpu_vision_attention(q36_gpu_tensor *out,
                             const q36_gpu_tensor *qkv,
                             uint32_t rows, uint32_t head_dim) {
    if (!out || !qkv || !rows || (head_dim != 64u && head_dim != 72u)) return 0;
    uint32_t push[2] = {rows, head_dim};
    const q36_gpu_tensor *bindings[2] = {qkv, out};
    pthread_mutex_lock(&q36_vk_mu);
    int ok = q36_vk_run_unlocked("vision_attention", &q36_vk.vision_attention,
                                 bindings, &push, sizeof(push), rows, 16u, 1u);
    pthread_mutex_unlock(&q36_vk_mu);
    return ok;
}

/* The f32 tensors in this model are the small control projections (expert
 * router logits, delta-net alpha/beta, the shared-expert gate scalar):
 * out_dim is 1..256, far too little parallelism to feed the GPU, and the
 * CPU-exact serial fp64 chain is latency-bound there.  Running the same
 * loop as q36_tensor_matvec() on the host is faster than a dispatch and,
 * because the inputs are host-produced norms, costs no batch flush at
 * all -- the whole router stays off the GPU timeline. */
typedef struct {
    const float *w;
    const float *x;
    float *out;
    uint64_t in_dim;
    uint64_t out_dim;
    float scale;
} q36_vk_matmul_f32_ctx;

static void q36_vk_matmul_f32_rows(void *opaque, uint64_t row0, uint64_t row1) {
    q36_vk_matmul_f32_ctx *ctx = (q36_vk_matmul_f32_ctx *)opaque;

    for (uint64_t tok = row0; tok < row1; tok++) {
        const float *xt = ctx->x + tok * ctx->in_dim;
        float *ot = ctx->out + tok * ctx->out_dim;
        uint64_t row = 0;
        /* Four independent row chains per pass: each keeps the exact
         * sequential rounding of q36_tensor_matvec(), the interleave only
         * hides the fp64 add latency. */
        for (; row + 4 <= ctx->out_dim; row += 4) {
            const float *w0 = ctx->w + row * ctx->in_dim;
            const float *w1 = w0 + ctx->in_dim;
            const float *w2 = w1 + ctx->in_dim;
            const float *w3 = w2 + ctx->in_dim;
            double a0 = 0.0, a1 = 0.0, a2 = 0.0, a3 = 0.0;
            for (uint64_t i = 0; i < ctx->in_dim; i++) {
                double xv = (double)xt[i];
                a0 += (double)w0[i] * xv;
                a1 += (double)w1[i] * xv;
                a2 += (double)w2[i] * xv;
                a3 += (double)w3[i] * xv;
            }
            ot[row] = (float)a0 * ctx->scale;
            ot[row + 1] = (float)a1 * ctx->scale;
            ot[row + 2] = (float)a2 * ctx->scale;
            ot[row + 3] = (float)a3 * ctx->scale;
        }
        for (; row < ctx->out_dim; row++) {
            const float *wr = ctx->w + row * ctx->in_dim;
            double acc = 0.0;
            for (uint64_t i = 0; i < ctx->in_dim; i++) acc += (double)wr[i] * (double)xt[i];
            ot[row] = (float)acc * ctx->scale;
        }
    }
}

int q36_gpu_matmul_f32_scaled_tensor(q36_gpu_tensor *out,
                                     const void *model_map,
                                     uint64_t model_size,
                                     uint64_t weight_offset,
                                     uint64_t in_dim,
                                     uint64_t out_dim,
                                     const q36_gpu_tensor *x,
                                     uint64_t n_tok,
                                     float scale) {
    uint64_t elems = 0;
    uint64_t out_bytes = 0;
    uint64_t in_bytes = 0;
    if (!q36_u64_mul_ok(in_dim, out_dim, &elems)) return 0;
    if (!q36_u64_mul_ok(n_tok, out_dim, &out_bytes) || !q36_u64_mul_ok(out_bytes, sizeof(float), &out_bytes)) return 0;
    if (!q36_u64_mul_ok(n_tok, in_dim, &in_bytes) || !q36_u64_mul_ok(in_bytes, sizeof(float), &in_bytes)) return 0;
    if (!q36_gpu_tensor_range_ok(out, 0, out_bytes) || !q36_gpu_tensor_range_ok(x, 0, in_bytes)) return 0;

    /* Keep these small control matvecs on GPU: a host fallback
     * here would force a flush now that nothing else reads activations back
     * during decode. The vec4 f32 kernel is the normal path;
     * Q36_VK_F32_FAST=0 retains the fp64 accumulation for exact routing. */
    q36_vk_kernel *kernel=&q36_vk.matmul_f32;
    if (q36_vk_use_f32_fast() && (in_dim&3u)==0) {
        kernel=&q36_vk.matmul_f32_fast;
        if (!q36_gpu_dense_model && q36_vk.bc250 && q36_vk.subgroup_size==64) {
            if (n_tok>=32 && out_dim>=64) kernel=&q36_vk.matmul_f32_batch;
            else if (in_dim==3072 && out_dim==512 && !(n_tok%2) && !getenv("Q36_NC_SINGLE_ROUTER"))
                kernel=&q36_vk.matmul_f32_pair;
        }
    }
    if (q36_vk_matmul_dense(kernel,
                            out, model_map, model_size, weight_offset,
                            elems * sizeof(float), in_dim, out_dim, x, n_tok, scale)) {
        return 1;
    }

    const float *w = (const float *)q36_gpu_weight_bytes(model_map, model_size, weight_offset,
                                                         elems * sizeof(float));
    const float *x_host = q36_vk_tensor_contents_labeled((q36_gpu_tensor *)x, "submit_wait_matmul_f32_x");
    float *out_host = q36_vk_tensor_contents_labeled(out, "submit_wait_matmul_f32_out");
    q36_vk_matmul_f32_ctx ctx;
    if (!w || !x_host || !out_host) return 0;

    ctx.w = w;
    ctx.x = x_host;
    ctx.out = out_host;
    ctx.in_dim = in_dim;
    ctx.out_dim = out_dim;
    ctx.scale = scale;
    if (n_tok > 1) q36_gpu_parallel_for_rows(n_tok, 2, q36_vk_matmul_f32_rows, &ctx);
    else q36_vk_matmul_f32_rows(&ctx, 0, n_tok);
    return 1;
}

int q36_gpu_matmul_f32_tensor(q36_gpu_tensor *out,
                              const void *model_map,
                              uint64_t model_size,
                              uint64_t weight_offset,
                              uint64_t in_dim,
                              uint64_t out_dim,
                              const q36_gpu_tensor *x,
                              uint64_t n_tok) {
    return q36_gpu_matmul_f32_scaled_tensor(out, model_map, model_size, weight_offset,
                                            in_dim, out_dim, x, n_tok, 1.0f);
}

typedef struct {
    unsigned char *xq;
    const float *x;
    uint64_t in_dim;
    uint64_t row_bytes;
} q36_vk_quantize_q8_0_ctx;

static void q36_vk_quantize_q8_0_rows(void *opaque, uint64_t row0, uint64_t row1) {
    q36_vk_quantize_q8_0_ctx *ctx = (q36_vk_quantize_q8_0_ctx *)opaque;

    for (uint64_t t = row0; t < row1; t++) {
        q36_quant_q8_0(ctx->x + t * ctx->in_dim,
                       ctx->xq + t * ctx->row_bytes,
                       (int64_t)ctx->in_dim);
    }
}

typedef struct {
    const unsigned char *w;
    const unsigned char *xq;
    float *out;
    uint64_t in_dim;
    uint64_t out_dim;
    uint64_t n_tok;
    uint64_t row_bytes;
    float scale;
} q36_vk_matmul_q8_0_ctx;

static void q36_vk_matmul_q8_0_rows(void *opaque, uint64_t row0, uint64_t row1) {
    q36_vk_matmul_q8_0_ctx *ctx = (q36_vk_matmul_q8_0_ctx *)opaque;

    for (uint64_t row = row0; row < row1; row++) {
        const void *wr = ctx->w + row * ctx->row_bytes;
        for (uint64_t tok = 0; tok < ctx->n_tok; tok++) {
            float acc = q36_quant_dot_q8_0(wr,
                                           ctx->xq + tok * ctx->row_bytes,
                                           (int)ctx->in_dim);
            ctx->out[tok * ctx->out_dim + row] = acc * ctx->scale;
        }
    }
}

static const char *q36_vk_q8_0_op_name(uint64_t out_dim, uint64_t blocks, uint64_t n_tok) {
    uint64_t in_dim = blocks * Q36_VK_QK8_0;
    if (n_tok == 1) {
        if (out_dim == 2048 && in_dim == 4096) return "dense_q8_0_d_2048x4096";
        if (out_dim == 2048 && in_dim == 512) return "dense_q8_0_d_2048x512";
        if (out_dim == 32 && in_dim == 2048) return "dense_q8_0_d_32x2048";
        if (out_dim == 4096 && in_dim == 2048) return "dense_q8_0_d_4096x2048";
        if (out_dim == 512 && in_dim == 2048) return "dense_q8_0_d_512x2048";
        if (out_dim == 8192 && in_dim == 2048) return "dense_q8_0_d_8192x2048";
        if (in_dim == 2048 && out_dim > 100000) return "dense_q8_0_d_vocabx2048";
        return "dense_q8_0_d_other";
    }
    if (out_dim == 2048 && in_dim == 4096) return "dense_q8_0_p_2048x4096";
    if (out_dim == 2048 && in_dim == 512) return "dense_q8_0_p_2048x512";
    if (out_dim == 32 && in_dim == 2048) return "dense_q8_0_p_32x2048";
    if (out_dim == 4096 && in_dim == 2048) return "dense_q8_0_p_4096x2048";
    if (out_dim == 512 && in_dim == 2048) return "dense_q8_0_p_512x2048";
    if (out_dim == 8192 && in_dim == 2048) return "dense_q8_0_p_8192x2048";
    if (in_dim == 2048 && out_dim > 100000) return "dense_q8_0_p_vocabx2048";
    return "dense_q8_0_p_other";
}

static const char *q36_vk_q8_0_quant_wait_name(uint64_t out_dim, uint64_t blocks, uint64_t n_tok) {
    uint64_t in_dim = blocks * Q36_VK_QK8_0;
    if (n_tok == 1) {
        if (out_dim == 2048 && in_dim == 4096) return "submit_wait_q8_0_q_2048x4096";
        if (out_dim == 2048 && in_dim == 512) return "submit_wait_q8_0_q_2048x512";
        if (out_dim == 32 && in_dim == 2048) return "submit_wait_q8_0_q_32x2048";
        if (out_dim == 4096 && in_dim == 2048) return "submit_wait_q8_0_q_4096x2048";
        if (out_dim == 512 && in_dim == 2048) return "submit_wait_q8_0_q_512x2048";
        if (out_dim == 8192 && in_dim == 2048) return "submit_wait_q8_0_q_8192x2048";
        if (in_dim == 2048 && out_dim > 100000) return "submit_wait_q8_0_q_vocabx2048";
        return "submit_wait_q8_0_q_other";
    }
    return "submit_wait_q8_0_quant_x";
}

static int q36_vk_matmul_q8_0_gpu(q36_gpu_tensor *out,
                                  const unsigned char *w,
                                  uint64_t weight_bytes,
                                  const unsigned char *xq,
                                  uint64_t xq_bytes,
                                  uint64_t row_bytes,
                                  uint64_t out_dim,
                                  uint64_t n_tok,
                                  uint64_t blocks,
                                  float scale) {
    if (n_tok > 1u && !q36_vk_have_subgroups(true)) return 0;
    q36_gpu_tensor *xq_tensor = q36_gpu_tensor_alloc(xq_bytes);
    if (!xq_tensor) return 0;
    unsigned char *xq_host = q36_vk_tensor_contents_labeled(xq_tensor, "submit_wait_q8_0_stage_xq");
    if (!xq_host) {
        q36_gpu_tensor_free(xq_tensor);
        return 0;
    }
    memcpy(xq_host, xq, (size_t)xq_bytes);

    struct {
        uint32_t out_dim;
        uint32_t n_tok;
        uint32_t blocks;
        uint32_t row_bytes;
        float scale;
    } push = { (uint32_t)out_dim, (uint32_t)n_tok, (uint32_t)blocks, (uint32_t)row_bytes, scale };

    pthread_mutex_lock(&q36_vk_mu);
    q36_gpu_tensor *weights = q36_vk_weight_get_unlocked(w, weight_bytes);
    int ok = weights != NULL;
    if (ok) {
        const q36_gpu_tensor *bindings[3] = { weights, xq_tensor, out };
        const char *op = q36_vk.prof_ops ? q36_vk_q8_0_op_name(out_dim, blocks, n_tok) : "dense_q8_0";
        if (n_tok == 1) {
            q36_vk_kernel *kernel = &q36_vk.matmul_q8_0_decode;
            if (blocks == 64u && row_bytes == 64u * 34u) kernel = &q36_vk.matmul_q8_0_decode_b64;
            ok = q36_vk_run_unlocked(op, kernel, bindings, &push, sizeof(push),
                                     (uint32_t)((out_dim + 15u) / 16u), 1, 1);
        } else {
            ok = q36_vk_run_unlocked(op, &q36_vk.matmul_q8_0, bindings, &push, sizeof(push),
                                     (uint32_t)((out_dim + 7u) / 8u),
                                     (uint32_t)((n_tok + 3u) / 4u),
                                     1);
        }
    }
    pthread_mutex_unlock(&q36_vk_mu);
    q36_gpu_tensor_free(xq_tensor);
    return ok;
}

static bool q36_vk_use_q8_mm_f16(void) {
    return q36_vk.have_f16 && q36_vk.have_storage16 &&
           q36_vk_env_default_on("Q36_VK_Q8_MM_F16");
}

static bool q36_vk_use_q8_mm_f16_out32(void) {
    return q36_vk_env_default_on("Q36_VK_Q8_MM_F16_OUT32");
}

/* MTP verify/replay window: micro batches there must be bit-identical to
 * the decode matvec, not to the prefill GEMM, so speculative rows equal
 * plain greedy decode. Session-sync small extends must keep the GEMM or
 * warm resume would stop matching the chunked cold rebuild. */
static __thread bool q36_vk_micro_batch;

void q36_gpu_set_micro_batch(bool enabled) {
    q36_vk_micro_batch = enabled;
    if (!enabled || q36_vk.subgroup_size != 64u || !q36_vk.have_int_dot) return;
    pthread_mutex_lock(&q36_vk_mu);
    if (q36_vk.mtp_prepared) { pthread_mutex_unlock(&q36_vk_mu); return; }
    q36_vk_kernel_init(&q36_vk.matmul_q8_0_f32b_nx);
    if (q36_vk.bc250 && q36_vk_env_default_on("Q36_VK_Q8_VERIFY"))
        for (unsigned i = 0; i < 7; i++)
            q36_vk_kernel_init(&q36_vk.matmul_q8_0_verify[i]);
    q36_vk_kernel_init(&q36_vk.mtp_head_mask);
    if (!q36_gpu_dense_model) {
        q36_vk_kernel_init(&q36_vk.mtp_head_q8);
        if (q36_vk.bc250 && q36_vk_env_default_on("Q36_VK_SHARED_FFN_VERIFY"))
            for (unsigned i = 0; i < 7; i++) {
                q36_vk_kernel_init(&q36_vk.shared_gate_up_verify[i]);
                q36_vk_kernel_init(&q36_vk.shared_down_verify[i]);
            }
        q36_vk.mtp_prepared = true;
        pthread_mutex_unlock(&q36_vk_mu);
        return;
    }
    struct { q36_vk_kernel *kernels; unsigned count; } groups[] = {
        {q36_vk.dense_iq3_s_decode_batch, 7}, {q36_vk.dense_iq3_xxs_decode_batch, 7},
        {q36_vk.dense_iq4_xs_decode_batch, 7}, {q36_vk.dense_extra_decode_batch, 7},
        {q36_vk.dense_iq2_s_verify, 7}, {q36_vk.dense_iq2_xs_verify, 7},
        {q36_vk.dense_iq2_xxs_verify, 7},
    };
    for (unsigned i = 0; i < sizeof(groups) / sizeof(groups[0]); i++) {
        if (i < 3 && !q36_vk_use_dense_iq3_fast()) continue;
        for (unsigned j = 0; j < groups[i].count; j++)
            q36_vk_kernel_init(&groups[i].kernels[j]);
    }
    for (unsigned i = 0; i < 5; i++)
        for (unsigned j = 0; j < 7; j++)
            q36_vk_kernel_init(&q36_vk.dense_kquant_verify[i][j]);
    if (q36_vk.bc250 && q36_vk.dense_iq3_s_decode_batch[1].bindings == 5u)
        q36_vk_kernel_init(&q36_vk.preexpand_i16);
    if (q36_vk.dense_iq4_xs_verify_i16[0].path)
        for (unsigned i = 0; i < 4; i++)
            q36_vk_kernel_init(&q36_vk.dense_iq4_xs_verify_i16[i]);
    q36_vk_kernel_init(&q36_vk.mtp_head_q5k);
    if (q36_vk_use_delta_decode() && q36_vk_use_delta_reg()) {
        q36_vk_kernel_init(&q36_vk.delta_net_verify_from);
        q36_vk_kernel_init(&q36_vk.delta_net_replay_from);
    }
    if (q36_vk_use_delta_decode() && q36_vk.bc250 && q36_vk.have_f16) {
        q36_vk_kernel_init(&q36_vk.delta_net_verify_from_f16);
        q36_vk_kernel_init(&q36_vk.delta_net_replay_from_f16);
    }
    q36_vk.mtp_prepared = true;
    pthread_mutex_unlock(&q36_vk_mu);
}

/* Reuse native verification kernels for rare formats and incomplete tiles. */
static int q36_vk_prefill_quant_slices(q36_gpu_tensor *out,
        const void *map, uint64_t size, uint64_t offset, uint32_t type,
        uint64_t in_dim, uint64_t out_dim, const q36_gpu_tensor *q8,
        uint64_t n_tok, float scale,
        int (*matmul)(q36_gpu_tensor *, const void *, uint64_t, uint64_t,
            uint32_t, uint64_t, uint64_t, const q36_gpu_tensor *, uint64_t, float)) {
    uint64_t qb = in_dim / 256u * sizeof(q36_vk_block_q8_K);
    uint64_t ob = out_dim * sizeof(float);
    bool previous = q36_vk_micro_batch;
    int ok = 1;
    q36_vk_micro_batch = true;
    for (uint64_t t = 0; ok && t < n_tok; t += 8u) {
        uint64_t n = n_tok-t < 8u ? n_tok-t : 8u;
        q36_gpu_tensor *qi = q36_gpu_tensor_view((q36_gpu_tensor *)q8,t*qb,n*qb);
        q36_gpu_tensor *oi = q36_gpu_tensor_view(out,t*ob,n*ob);
        ok = qi && oi && matmul(oi,map,size,offset,type,in_dim,out_dim,qi,n,scale);
        q36_gpu_tensor_free(qi);
        q36_gpu_tensor_free(oi);
    }
    q36_vk_micro_batch = previous;
    return ok;
}

/* Prefill GEMM against raw f32 activations: 64x64 shared-memory tiles,
 * weights dequantized once per k-block for all tokens. Default is the
 * packed-f16 kernel; Q36_VK_Q8_MM_F16=0 keeps the f32 tiles. */
static int q36_vk_matmul_q8_0_mm(q36_gpu_tensor *out,
                                 const unsigned char *w,
                                 uint64_t weight_bytes,
                                 const q36_gpu_tensor *x,
                                 uint64_t row_bytes,
                                 uint64_t out_dim,
                                 uint64_t n_tok,
                                 uint64_t blocks,
                                 float scale) {
    struct {
        uint32_t out_dim;
        uint32_t n_tok;
        uint32_t blocks;
        uint32_t row_bytes;
        float scale;
    } push = { (uint32_t)out_dim, (uint32_t)n_tok, (uint32_t)blocks, (uint32_t)row_bytes, scale };

    pthread_mutex_lock(&q36_vk_mu);
    q36_gpu_tensor *weights = q36_vk_weight_get_unlocked(w, weight_bytes);
    int ok = weights != NULL;
    if (ok) {
        const q36_gpu_tensor *bindings[3] = { weights, x, out };
        const char *op = q36_vk.prof_ops ? q36_vk_q8_0_op_name(out_dim, blocks, n_tok) : "dense_q8_0";
        int f16 = n_tok >= 32u && out_dim >= 64u && q36_vk_use_q8_mm_f16();
        int out32 = f16 && out_dim == 32u && q36_vk_use_q8_mm_f16_out32();
        int wide = f16 && !q36_gpu_dense_model && q36_vk.bc250 && q36_vk.subgroup_size_control &&
                   n_tok >= 128u && out_dim >= 512u;
        uint32_t wide_rows = out_dim < 1024u ? 128u : 192u;
        /* Narrow tiles win until the wide kernel has enough token groups. */
        int small = out_dim < 64u && n_tok <= 1024u;
        q36_vk_kernel *kernel = small ? &q36_vk.matmul_q8_0_mm_small :
                                out32 ? &q36_vk.matmul_q8_0_mm_f16_out32 :
                                wide ? (wide_rows == 128u ? &q36_vk.matmul_q8_0_mm_f16_wide128 :
                                                           &q36_vk.matmul_q8_0_mm_f16_wide) :
                                f16 ? &q36_vk.matmul_q8_0_mm_f16 :
                                      &q36_vk.matmul_q8_0_mm;
        uint32_t gx = small ? (uint32_t)((out_dim + 7u) / 8u) :
                      out32 ? 1u :
                      wide ? (uint32_t)((out_dim + wide_rows - 1u) / wide_rows) :
                      f16 ? (uint32_t)((out_dim + 127u) / 128u) :
                            (uint32_t)((out_dim + 63u) / 64u);
        uint32_t gy = small ? (uint32_t)((n_tok + 7u) / 8u) :
                              (uint32_t)((n_tok + 63u) / 64u);
        ok = q36_vk_run_unlocked(op, kernel, bindings, &push, sizeof(push),
                                 gx, gy, 1);
    }
    pthread_mutex_unlock(&q36_vk_mu);
    return ok;
}

/* Dense decode matvec against raw f32 activations avoids activation
 * quantization, a host read of x, and a q8 staging upload. */
static int q36_vk_matmul_q8_0_f32b(q36_gpu_tensor *out,
                                   const unsigned char *w,
                                   uint64_t weight_bytes,
                                   const q36_gpu_tensor *x,
                                   uint64_t row_bytes,
                                   uint64_t out_dim,
                                   uint64_t blocks,
                                   float scale) {
    struct {
        uint32_t out_dim;
        uint32_t n_tok;
        uint32_t blocks;
        uint32_t row_bytes;
        float scale;
    } push = { (uint32_t)out_dim, 1u, (uint32_t)blocks, (uint32_t)row_bytes, scale };
    uint32_t gx = out_dim > 16384u ? 16384u : (uint32_t)out_dim;
    uint32_t gy = (uint32_t)((out_dim + 16383u) / 16384u);

    pthread_mutex_lock(&q36_vk_mu);
    q36_gpu_tensor *weights = q36_vk_weight_get_unlocked(w, weight_bytes);
    int ok = weights != NULL;
    if (ok) {
        const q36_gpu_tensor *bindings[3] = { weights, x, out };
        const char *op = q36_vk.prof_ops ? q36_vk_q8_0_op_name(out_dim, blocks, 1) : "dense_q8_0";
        ok = q36_vk_run_unlocked(op, &q36_vk.matmul_q8_0_f32b, bindings, &push, sizeof(push),
                                 gx, gy, 1);
    }
    pthread_mutex_unlock(&q36_vk_mu);
    return ok;
}

int q36_gpu_matmul_q8_0_pair_scaled_tensor(q36_gpu_tensor *out_a,
                                           q36_gpu_tensor *out_b,
                                           const void *model_map,
                                           uint64_t model_size,
                                           uint64_t weight_a_offset,
                                           uint64_t weight_b_offset,
                                           uint64_t in_dim,
                                           uint64_t out_a_dim,
                                           uint64_t out_b_dim,
                                           const q36_gpu_tensor *x,
                                           float scale_a,
                                           float scale_b) {
    uint64_t blocks, row_bytes, weight_a_bytes, weight_b_bytes;
    uint64_t in_bytes, out_a_bytes, out_b_bytes;
    if (!q36_vk_use_q8_0_f32b() || !q36_vk_use_q8_0_gpu() ||
        in_dim == 0 || (in_dim % Q36_VK_QK8_0) != 0 ||
        out_b_dim == 0 || out_b_dim > out_a_dim ||
        in_dim > UINT32_MAX || out_a_dim > UINT32_MAX || out_b_dim > UINT32_MAX) return 0;
    blocks = in_dim / Q36_VK_QK8_0;
    if (!q36_u64_mul_ok(blocks, sizeof(q36_vk_block_q8_0), &row_bytes) ||
        !q36_u64_mul_ok(row_bytes, out_a_dim, &weight_a_bytes) ||
        !q36_u64_mul_ok(row_bytes, out_b_dim, &weight_b_bytes) ||
        !q36_u64_mul_ok(in_dim, sizeof(float), &in_bytes) ||
        !q36_u64_mul_ok(out_a_dim, sizeof(float), &out_a_bytes) ||
        !q36_u64_mul_ok(out_b_dim, sizeof(float), &out_b_bytes)) return 0;
    if (!q36_gpu_tensor_range_ok(x, 0, in_bytes) ||
        !q36_gpu_tensor_range_ok(out_a, 0, out_a_bytes) ||
        !q36_gpu_tensor_range_ok(out_b, 0, out_b_bytes)) return 0;
    const unsigned char *wa = q36_gpu_weight_bytes(model_map, model_size,
                                                   weight_a_offset, weight_a_bytes);
    const unsigned char *wb = q36_gpu_weight_bytes(model_map, model_size,
                                                   weight_b_offset, weight_b_bytes);
    if (!wa || !wb) return 0;

    struct {
        uint32_t out_a;
        uint32_t out_b;
        uint32_t blocks;
        float scale_a;
        float scale_b;
    } push = { (uint32_t)out_a_dim, (uint32_t)out_b_dim, (uint32_t)blocks,
               scale_a, scale_b };

    pthread_mutex_lock(&q36_vk_mu);
    q36_gpu_tensor *weights_a = q36_vk_weight_get_unlocked(wa, weight_a_bytes);
    q36_gpu_tensor *weights_b = weights_a ?
        q36_vk_weight_get_unlocked(wb, weight_b_bytes) : NULL;
    int ok = weights_a != NULL && weights_b != NULL;
    if (ok) {
        const q36_gpu_tensor *bindings[5] = { weights_a, weights_b, x, out_a, out_b };
        ok = q36_vk_run_unlocked("dense_q8_0_d_pair", &q36_vk.matmul_q8_0_f32b_pair,
                                 bindings, &push, sizeof(push),
                                 (uint32_t)out_a_dim, 1, 1);
    }
    pthread_mutex_unlock(&q36_vk_mu);
    return ok;
}

/* Micro-batch decode matvec: 2..8 tokens accumulated in registers per
 * weight load. Weight traffic equals one matvec and each token's
 * accumulation order equals the single-token kernel, so MTP verify rows
 * are bit-identical to plain decode of the same tokens. */
static int q36_vk_matmul_q8_0_f32b_nx(q36_gpu_tensor *out,
                                      const unsigned char *w,
                                      uint64_t weight_bytes,
                                      const q36_gpu_tensor *x,
                                      uint64_t row_bytes,
                                      uint64_t out_dim,
                                      uint64_t n_tok,
                                      uint64_t blocks,
                                      float scale) {
    if (n_tok > 8u && (n_tok % 8u || out_dim % 4u)) {
        uint64_t full = out_dim % 4u ? 0u : n_tok / 8u * 8u, xb = blocks * 32u * sizeof(float), ob = out_dim * sizeof(float);
        int ok = !full || q36_vk_matmul_q8_0_f32b_nx(out,w,weight_bytes,x,row_bytes,out_dim,full,blocks,scale);
        for (uint64_t t = full; ok && t < n_tok; t += 8u) {
            uint64_t n = n_tok-t < 8u ? n_tok-t : 8u;
            q36_gpu_tensor *xi = q36_gpu_tensor_view((q36_gpu_tensor *)x,t*xb,n*xb);
            q36_gpu_tensor *yi = q36_gpu_tensor_view(out,t*ob,n*ob);
            ok = xi && yi && (n == 1u ?
                q36_vk_matmul_q8_0_f32b(yi,w,weight_bytes,xi,row_bytes,out_dim,blocks,scale) :
                q36_vk_matmul_q8_0_f32b_nx(yi,w,weight_bytes,xi,row_bytes,out_dim,n,blocks,scale));
            q36_gpu_tensor_free(xi); q36_gpu_tensor_free(yi);
        }
        return ok;
    }
    struct {
        uint32_t out_dim;
        uint32_t n_tok;
        uint32_t blocks;
        uint32_t row_bytes;
        float scale;
    } push = { (uint32_t)out_dim, (uint32_t)n_tok, (uint32_t)blocks, (uint32_t)row_bytes, scale };
    uint32_t gx = out_dim > 16384u ? 16384u : (uint32_t)out_dim;
    uint32_t gy = (uint32_t)((out_dim + 16383u) / 16384u);

    pthread_mutex_lock(&q36_vk_mu);
    q36_gpu_tensor *weights = q36_vk_weight_get_unlocked(w, weight_bytes);
    int ok = weights != NULL;
    if (ok) {
        const q36_gpu_tensor *bindings[3] = { weights, x, out };
        const char *op = q36_vk.prof_ops ? q36_vk_q8_0_op_name(out_dim, blocks, n_tok) : "dense_q8_0";
        q36_vk_kernel *kernel = n_tok > 8u ? &q36_vk.matmul_q8_0_prefill_exact : &q36_vk.matmul_q8_0_f32b_nx;
        if (n_tok > 8u) {
            uint32_t tiles = (uint32_t)out_dim / 4u;
            gx = tiles > 16384u ? 16384u : tiles;
            gy = (tiles + 16383u) / 16384u;
        } else if (q36_vk.bc250 && q36_vk.subgroup_size == 64u &&
            blocks >= 32u && out_dim >= 1024u && out_dim % 4u == 0u &&
            q36_vk_env_default_on("Q36_VK_Q8_VERIFY")) {
            uint32_t rows = n_tok == 2u ? 2u : 4u;
            uint32_t tiles = ((uint32_t)out_dim + rows - 1u) / rows;
            gx = tiles > 16384u ? 16384u : tiles;
            gy = (tiles + 16383u) / 16384u;
            kernel = &q36_vk.matmul_q8_0_verify[n_tok - 2u];
        }
        ok = q36_vk_run_unlocked(op, kernel, bindings, &push, sizeof(push), gx, gy,
                                 n_tok > 8u ? (uint32_t)n_tok / 8u : 1u);
    }
    pthread_mutex_unlock(&q36_vk_mu);
    return ok;
}

static int q36_vk_matmul_q8_0_gpu_quant(q36_gpu_tensor *out,
                                        const unsigned char *w,
                                        uint64_t weight_bytes,
                                        const q36_gpu_tensor *x,
                                        uint64_t row_bytes,
                                        uint64_t out_dim,
                                        uint64_t n_tok,
                                        uint64_t blocks,
                                        float scale) {
    uint64_t xq_bytes;
    if (!q36_u64_mul_ok(n_tok, blocks, &xq_bytes) ||
        !q36_u64_mul_ok(xq_bytes, 36u, &xq_bytes)) return 0;
    q36_gpu_tensor *xq_tensor = q36_gpu_tensor_alloc(xq_bytes);
    if (!xq_tensor) return 0;

    struct {
        uint32_t in_dim;
        uint32_t blocks;
        uint32_t n_tok;
    } qpush = { (uint32_t)(blocks * Q36_VK_QK8_0), (uint32_t)blocks, (uint32_t)n_tok };

    struct {
        uint32_t out_dim;
        uint32_t n_tok;
        uint32_t blocks;
        uint32_t row_bytes;
        float scale;
    } mpush = { (uint32_t)out_dim, (uint32_t)n_tok, (uint32_t)blocks, (uint32_t)row_bytes, scale };

    pthread_mutex_lock(&q36_vk_mu);
    q36_gpu_tensor *weights = q36_vk_weight_get_unlocked(w, weight_bytes);
    int ok = weights != NULL;
    if (ok) {
        const q36_gpu_tensor *qbindings[2] = { x, xq_tensor };
        ok = q36_vk_run_unlocked("q8_0_quant", &q36_vk.quantize_q8_0, qbindings, &qpush, sizeof(qpush),
                                 (uint32_t)blocks, (uint32_t)n_tok, 1);
    }
    if (ok) {
        const q36_gpu_tensor *mbindings[3] = { weights, xq_tensor, out };
        const char *op = q36_vk.prof_ops ? q36_vk_q8_0_op_name(out_dim, blocks, n_tok) : "dense_q8_0";
        if (n_tok == 1) {
            ok = q36_vk_run_unlocked(op, &q36_vk.matmul_q8_0_decode_q36, mbindings, &mpush, sizeof(mpush),
                                     (uint32_t)((out_dim + 15u) / 16u), 1, 1);
        } else {
            ok = q36_vk_run_unlocked(op, &q36_vk.matmul_q8_0_q36, mbindings, &mpush, sizeof(mpush),
                                     (uint32_t)((out_dim + 7u) / 8u),
                                     (uint32_t)((n_tok + 3u) / 4u),
                                     1);
        }
    }
    pthread_mutex_unlock(&q36_vk_mu);
    q36_gpu_tensor_free(xq_tensor);
    return ok;
}

int q36_gpu_matmul_q8_0_scaled_tensor(q36_gpu_tensor *out,
                                      const void *model_map,
                                      uint64_t model_size,
                                      uint64_t weight_offset,
                                      uint64_t in_dim,
                                      uint64_t out_dim,
                                      const q36_gpu_tensor *x,
                                      uint64_t n_tok,
                                      float scale) {
    uint64_t blocks;
    uint64_t row_bytes = 0;
    uint64_t out_bytes = 0;
    uint64_t in_bytes = 0;
    uint64_t weight_bytes = 0;
    uint64_t xq_bytes = 0;
    unsigned char *xq;

    if (in_dim == 0 || n_tok == 0 || (in_dim % Q36_VK_QK8_0) != 0 || in_dim > INT32_MAX) return 0;
    blocks = in_dim / Q36_VK_QK8_0;
    if (!q36_u64_mul_ok(blocks, sizeof(q36_vk_block_q8_0), &row_bytes)) return 0;
    if (!q36_u64_mul_ok(n_tok, out_dim, &out_bytes) || !q36_u64_mul_ok(out_bytes, sizeof(float), &out_bytes)) return 0;
    if (!q36_u64_mul_ok(n_tok, in_dim, &in_bytes) || !q36_u64_mul_ok(in_bytes, sizeof(float), &in_bytes)) return 0;
    if (!q36_u64_mul_ok(row_bytes, out_dim, &weight_bytes)) return 0;
    if (!q36_u64_mul_ok(row_bytes, n_tok, &xq_bytes) || xq_bytes > SIZE_MAX) return 0;
    if (!q36_gpu_tensor_range_ok(out, 0, out_bytes) || !q36_gpu_tensor_range_ok(x, 0, in_bytes)) return 0;

    const unsigned char *w = q36_gpu_weight_bytes(model_map, model_size, weight_offset, weight_bytes);
    if (!w) return 0;

    if (n_tok == 1 && q36_vk_use_q8_0_f32b() && q36_vk_use_q8_0_gpu() &&
        out_dim <= UINT32_MAX && blocks <= UINT32_MAX && row_bytes <= UINT32_MAX &&
        q36_vk_matmul_q8_0_f32b(out, w, weight_bytes, x, row_bytes, out_dim, blocks, scale)) {
        return 1;
    }

    if (q36_vk_micro_batch && n_tok >= 2 && n_tok <= 8 &&
        q36_vk_use_q8_0_f32b() && q36_vk_use_q8_0_gpu() &&
        out_dim <= UINT32_MAX && blocks <= UINT32_MAX && row_bytes <= UINT32_MAX &&
        q36_vk_matmul_q8_0_f32b_nx(out, w, weight_bytes, x, row_bytes, out_dim, n_tok, blocks, scale)) {
        return 1;
    }

    if (n_tok >= 2 && q36_vk_use_q8_0_f32b() && q36_vk_use_q8_0_gpu() &&
        out_dim <= UINT32_MAX && n_tok <= UINT32_MAX && blocks <= UINT32_MAX && row_bytes <= UINT32_MAX &&
        q36_gpu_dense_prefill_exact && n_tok > 1u &&
        q36_vk_matmul_q8_0_f32b_nx(out, w, weight_bytes, x, row_bytes, out_dim, n_tok, blocks, scale)) {
        return 1;
    }

    if (n_tok >= 2 && q36_vk_use_q8_0_f32b() && q36_vk_use_q8_0_gpu() &&
        out_dim <= UINT32_MAX && n_tok <= UINT32_MAX && blocks <= UINT32_MAX && row_bytes <= UINT32_MAX &&
        q36_vk_matmul_q8_0_mm(out, w, weight_bytes, x, row_bytes, out_dim, n_tok, blocks, scale)) {
        return 1;
    }

    if (n_tok > 1u && q36_vk_env_default_on("Q36_VK_Q8_0_GPU_QUANT") && q36_vk_use_q8_0_gpu() &&
        out_dim <= UINT32_MAX && n_tok <= UINT32_MAX && blocks <= UINT32_MAX && row_bytes <= UINT32_MAX &&
        q36_vk_matmul_q8_0_gpu_quant(out, w, weight_bytes, x, row_bytes, out_dim, n_tok, blocks, scale)) {
        return 1;
    }

    const float *x_host = q36_vk_tensor_contents_labeled((q36_gpu_tensor *)x,
                                                         q36_vk.prof_ops ? q36_vk_q8_0_quant_wait_name(out_dim, blocks, n_tok) :
                                                                          "submit_wait_q8_0_quant_x");
    if (!x_host) return 0;

    xq = malloc((size_t)xq_bytes);
    if (!xq) return 0;

    q36_vk_quantize_q8_0_ctx qctx = { xq, x_host, in_dim, row_bytes };
    if (n_tok * in_dim >= 8192u) q36_gpu_parallel_for_rows(n_tok, 4, q36_vk_quantize_q8_0_rows, &qctx);
    else q36_vk_quantize_q8_0_rows(&qctx, 0, n_tok);

    if (q36_vk_use_q8_0_gpu() &&
        out_dim <= UINT32_MAX && n_tok <= UINT32_MAX && blocks <= UINT32_MAX && row_bytes <= UINT32_MAX &&
        q36_vk_matmul_q8_0_gpu(out, w, weight_bytes, xq, xq_bytes, row_bytes, out_dim, n_tok, blocks, scale)) {
        free(xq);
        return 1;
    }

    float *out_host = q36_vk_tensor_contents_labeled(out, "submit_wait_q8_0_host_out");
    if (!out_host) {
        free(xq);
        return 0;
    }
    q36_vk_matmul_q8_0_ctx mctx = { w, xq, out_host, in_dim, out_dim, n_tok, row_bytes, scale };
    if (out_dim >= 64u) q36_gpu_parallel_for_rows(out_dim, 64, q36_vk_matmul_q8_0_rows, &mctx);
    else q36_vk_matmul_q8_0_rows(&mctx, 0, out_dim);
    free(xq);
    return 1;
}

int q36_gpu_shared_ffn_rows_tensor(q36_gpu_tensor *out,
                                      q36_gpu_tensor *mid,
                                      const q36_gpu_tensor *x,
                                      const q36_gpu_tensor *scalar,
                                      const void *model_map,
                                      uint64_t model_size,
                                      uint64_t gate_offset,
                                      uint64_t up_offset,
                                      uint64_t down_offset,
                                      uint32_t in_dim,
                                      uint32_t mid_dim,
                                      uint32_t out_dim,
                                      float gate_scale,
                                      float up_scale,
                                      float down_scale, uint32_t n_tok) {
    uint64_t in_blocks, mid_blocks, gate_bytes, down_bytes;
    if (n_tok == 0u || n_tok > 8u) return 0;
    if (n_tok > 1u && (!q36_vk.bc250 || q36_vk.subgroup_size != 64u ||
                      !q36_vk_env_default_on("Q36_VK_SHARED_FFN_VERIFY"))) return 0;
    if (!q36_vk_use_q8_0_f32b() || !q36_vk_use_q8_0_gpu() ||
        !out || !mid || !x || !scalar || in_dim == 0 || mid_dim == 0 || out_dim == 0 ||
        in_dim % Q36_VK_QK8_0 != 0 || mid_dim % Q36_VK_QK8_0 != 0) {
        return 0;
    }
    in_blocks = in_dim / Q36_VK_QK8_0;
    mid_blocks = mid_dim / Q36_VK_QK8_0;
    if (!q36_u64_mul_ok(in_blocks * sizeof(q36_vk_block_q8_0), mid_dim, &gate_bytes) ||
        !q36_u64_mul_ok(mid_blocks * sizeof(q36_vk_block_q8_0), out_dim, &down_bytes) ||
        !q36_gpu_tensor_range_ok(x, 0, (uint64_t)n_tok * in_dim * sizeof(float)) ||
        !q36_gpu_tensor_range_ok(mid, 0, (uint64_t)n_tok * mid_dim * sizeof(float)) ||
        !q36_gpu_tensor_range_ok(scalar, 0, n_tok * sizeof(float)) ||
        !q36_gpu_tensor_range_ok(out, 0, (uint64_t)n_tok * out_dim * sizeof(float))) {
        return 0;
    }
    const unsigned char *gate = q36_gpu_weight_bytes(model_map, model_size, gate_offset, gate_bytes);
    const unsigned char *up = q36_gpu_weight_bytes(model_map, model_size, up_offset, gate_bytes);
    const unsigned char *down = q36_gpu_weight_bytes(model_map, model_size, down_offset, down_bytes);
    if (!gate || !up || !down) return 0;

    pthread_mutex_lock(&q36_vk_mu);
    q36_gpu_tensor *gate_tensor = q36_vk_weight_get_unlocked(gate, gate_bytes);
    q36_gpu_tensor *up_tensor = q36_vk_weight_get_unlocked(up, gate_bytes);
    q36_gpu_tensor *down_tensor = q36_vk_weight_get_unlocked(down, down_bytes);
    int ok = gate_tensor && up_tensor && down_tensor;
    if (ok) {
        struct {
            uint32_t mid_dim;
            uint32_t blocks;
            float gate_scale;
            float up_scale;
        } push = { mid_dim, (uint32_t)in_blocks, gate_scale, up_scale };
        const q36_gpu_tensor *bindings[4] = { gate_tensor, up_tensor, x, mid };
        q36_vk_kernel *kernel = n_tok == 1u ? &q36_vk.shared_gate_up_decode :
            &q36_vk.shared_gate_up_verify[n_tok - 2u];
        ok = q36_vk_run_unlocked("shared_gate_up_decode", kernel,
                                 bindings, &push, sizeof(push), mid_dim, 1, 1);
    }
    if (ok) {
        struct {
            uint32_t out_dim;
            uint32_t blocks;
            float scale;
        } push = { out_dim, (uint32_t)mid_blocks, down_scale };
        const q36_gpu_tensor *bindings[4] = { down_tensor, mid, scalar, out };
        q36_vk_kernel *kernel = n_tok == 1u ? &q36_vk.shared_down_tail_decode :
            &q36_vk.shared_down_verify[n_tok - 2u];
        ok = q36_vk_run_unlocked("shared_down_tail_decode", kernel,
                                 bindings, &push, sizeof(push), out_dim, 1, 1);
    }
    pthread_mutex_unlock(&q36_vk_mu);
    return ok;
}

int q36_gpu_shared_ffn_decode_tensor(q36_gpu_tensor *out, q36_gpu_tensor *mid,
    const q36_gpu_tensor *x, const q36_gpu_tensor *scalar,
    const void *model_map, uint64_t model_size,
    uint64_t gate_offset, uint64_t up_offset, uint64_t down_offset,
    uint32_t in_dim, uint32_t mid_dim, uint32_t out_dim,
    float gate_scale, float up_scale, float down_scale) {
    return q36_gpu_shared_ffn_rows_tensor(out, mid, x, scalar, model_map, model_size,
        gate_offset, up_offset, down_offset, in_dim, mid_dim, out_dim,
        gate_scale, up_scale, down_scale, 1u);
}

static uint64_t q36_vk_kquant_row_bytes(uint32_t type) {
    switch (type) {
    case Q36_VK_TENSOR_Q2_K: return 84;
    case Q36_VK_TENSOR_Q3_K: return 110;
    case Q36_VK_TENSOR_Q4_K: return 144;
    case Q36_VK_TENSOR_Q5_K: return 176;
    case Q36_VK_TENSOR_Q6_K: return 210;
    default: return 0;
    }
}

static void q36_vk_pack_q5_kx8_matrix(unsigned char *dst,
                                      const unsigned char *src,
                                      uint32_t out_dim,
                                      uint32_t blocks,
                                      uint32_t src_row_bytes) {
    const uint32_t row_tiles = (out_dim + 7u) / 8u;
    for (uint32_t tile = 0; tile < row_tiles; tile++) {
        for (uint32_t b = 0; b < blocks; b++) {
            q36_vk_block_q5_Kx8 packed;
            memset(&packed, 0, sizeof(packed));
            for (uint32_t r = 0; r < 8u; r++) {
                uint32_t row = tile * 8u + r;
                uint8_t sc = 0;
                uint8_t mn = 0;
                if (row >= out_dim) continue;
                const q36_vk_block_q5_K_src *blk = (const q36_vk_block_q5_K_src *)(src + (uint64_t)row * src_row_bytes + (uint64_t)b * sizeof(*blk));
                packed.d[r] = blk->d;
                packed.dmin[r] = blk->dmin;
                for (uint32_t g = 0; g < 8u; g++) {
                    q36_vk_q5_scale_min(blk->scales, g, &sc, &mn);
                    packed.scales[g * 8u + r] = sc;
                    packed.mins[g * 8u + r] = mn;
                }
                for (uint32_t i = 0; i < Q36_VK_QK_K / 8u; i++) packed.qh[i * 8u + r] = blk->qh[i];
                for (uint32_t i = 0; i < Q36_VK_QK_K / 2u; i++) packed.qs[i * 8u + r] = blk->qs[i];
            }
            memcpy(dst + ((uint64_t)tile * blocks + b) * sizeof(packed), &packed, sizeof(packed));
        }
    }
}

static void q36_vk_pack_q6_kx8_matrix(unsigned char *dst,
                                      const unsigned char *src,
                                      uint32_t out_dim,
                                      uint32_t blocks,
                                      uint32_t src_row_bytes) {
    const uint32_t row_tiles = (out_dim + 7u) / 8u;
    for (uint32_t tile = 0; tile < row_tiles; tile++) {
        for (uint32_t b = 0; b < blocks; b++) {
            q36_vk_block_q6_Kx8 packed;
            memset(&packed, 0, sizeof(packed));
            for (uint32_t r = 0; r < 8u; r++) {
                uint32_t row = tile * 8u + r;
                if (row >= out_dim) continue;
                const q36_vk_block_q6_K_src *blk = (const q36_vk_block_q6_K_src *)(src + (uint64_t)row * src_row_bytes + (uint64_t)b * sizeof(*blk));
                packed.d[r] = blk->d;
                for (uint32_t i = 0; i < Q36_VK_QK_K / 16u; i++) packed.scales[i * 8u + r] = blk->scales[i];
                for (uint32_t i = 0; i < Q36_VK_QK_K / 2u; i++) packed.ql[i * 8u + r] = blk->ql[i];
                for (uint32_t i = 0; i < Q36_VK_QK_K / 4u; i++) packed.qh[i * 8u + r] = blk->qh[i];
            }
            memcpy(dst + ((uint64_t)tile * blocks + b) * sizeof(packed), &packed, sizeof(packed));
        }
    }
}

static q36_gpu_tensor *q36_vk_packed_weight_get_unlocked(const unsigned char *source,
                                                         uint64_t src_bytes,
                                                         uint32_t type,
                                                         uint32_t in_dim,
                                                         uint32_t out_dim) {
    for (q36_vk_packed_weight *w = q36_vk.packed_weights; w; w = w->next) {
        if (w->source == source && w->src_bytes == src_bytes && w->type == type &&
            w->in_dim == in_dim && w->out_dim == out_dim) {
            return w->tensor;
        }
    }

    const uint32_t blocks = in_dim / Q36_VK_QK_K;
    const uint32_t row_tiles = (out_dim + 7u) / 8u;
    const uint64_t pack_block_bytes = q36_vk_kquant_mmq_block_bytes(type);
    const uint64_t src_row_bytes = q36_vk_kquant_row_bytes(type) * (uint64_t)blocks;
    const uint64_t packed_bytes = (uint64_t)row_tiles * blocks * pack_block_bytes;
    if (pack_block_bytes == 0 || blocks == 0 || row_tiles == 0) return NULL;

    q36_gpu_tensor *tensor = q36_vk_weight_alloc(source,packed_bytes);
    if (!tensor) return NULL;
    uint64_t offset = 0;
    q36_gpu_tensor *root = q36_gpu_tensor_root(tensor, &offset);
    if (!root) {
        q36_vk_tensor_free_unlocked(tensor);
        return NULL;
    }

    if (type == Q36_VK_TENSOR_Q5_K) {
        q36_vk_pack_q5_kx8_matrix(root->data + offset, source, out_dim, blocks, (uint32_t)src_row_bytes);
    } else if (type == Q36_VK_TENSOR_Q6_K) {
        q36_vk_pack_q6_kx8_matrix(root->data + offset, source, out_dim, blocks, (uint32_t)src_row_bytes);
    } else {
        q36_vk_tensor_free_unlocked(tensor);
        return NULL;
    }

    q36_vk_packed_weight *entry = calloc(1, sizeof(*entry));
    if (!entry) {
        q36_vk_tensor_free_unlocked(tensor);
        return NULL;
    }
    entry->source = source;
    entry->src_bytes = src_bytes;
    entry->type = type;
    entry->in_dim = in_dim;
    entry->out_dim = out_dim;
    entry->tensor = tensor;
    entry->next = q36_vk.packed_weights;
    q36_vk.packed_weights = entry;
    return tensor;
}

/* Expand a Q8_K activation panel once into packed f16 pairs (natural k
 * order, value = f16(d * q), the exact rounding the MMQ tile staging
 * applied).  Every 32-row output tile of a dense MMQ dispatch used to
 * re-dequantize the same panel; with the panel shared they stage the
 * token tile with plain vector copies.
 *
 * Two persistent slots grow to fit larger panels and reuse their capacity
 * for shorter tails. Panels stay out of the scratch pool:
 * a fresh scratch panel per matmul call sat on the retire list across
 * the whole command-buffer ring and pushed the 2k/4k peak up by half a
 * gigabyte.  Reusing a ring slot while an old batch still reads it is
 * safe because the write-after-read hazard inserts a barrier.  The
 * one-entry cache lets gate/up (same activation, same q8 write_gen)
 * share one panel and one expansion dispatch. Raw i16 verification shares
 * this ring with scaled f16 prefill panels; the cache key includes the mode. */
enum { Q36_VK_B16_RING = 2 };
typedef enum { Q36_PANEL_F16, Q36_PANEL_I16, Q36_PANEL_PAIRS } q36_panel_mode;
static struct { q36_gpu_tensor *t; uint64_t bytes; } q36_vk_b16_ring[Q36_VK_B16_RING];
static uint32_t q36_vk_b16_next;
static struct {
    const q36_gpu_tensor *root;
    uint64_t root_off;
    uint64_t write_gen;
    uint32_t n_tok;
    uint32_t blocks;
    q36_gpu_tensor *b16;
    q36_panel_mode mode;
} q36_vk_b16_last;

static void q36_vk_b16_ring_destroy_unlocked(void) {
    for (uint32_t i = 0; i < Q36_VK_B16_RING; i++) {
        if (q36_vk_b16_ring[i].t) q36_vk_tensor_release_unlocked(q36_vk_b16_ring[i].t);
        q36_vk_b16_ring[i].t = NULL;
        q36_vk_b16_ring[i].bytes = 0;
    }
    memset(&q36_vk_b16_last, 0, sizeof(q36_vk_b16_last));
    q36_vk_b16_next = 0;
}

static q36_gpu_tensor *q36_vk_predequant_b16_unlocked(const q36_gpu_tensor *q8,
                                                      uint32_t n_tok,
                                                      uint32_t blocks, q36_panel_mode mode) {
    const uint64_t total = (uint64_t)n_tok * blocks;
    const uint64_t bytes = total * 512u;
    uint64_t root_off = 0;
    q36_gpu_tensor *root = q36_gpu_tensor_root((q36_gpu_tensor *)q8, &root_off);
    if (root && q36_vk_b16_last.b16 &&
        q36_vk_b16_last.root == root && q36_vk_b16_last.root_off == root_off &&
        q36_vk_b16_last.write_gen == root->write_gen &&
        q36_vk_b16_last.n_tok == n_tok && q36_vk_b16_last.blocks == blocks &&
        q36_vk_b16_last.mode == mode) {
        return q36_vk_b16_last.b16;
    }
    q36_gpu_tensor *b16 = NULL;
    for (uint32_t k = 0; k < Q36_VK_B16_RING; k++) {
        uint32_t i = (q36_vk_b16_next + 1u + k) % Q36_VK_B16_RING;
        if (q36_vk_b16_ring[i].t && q36_vk_b16_ring[i].bytes >= bytes &&
            q36_vk_b16_ring[i].t != q36_vk_b16_last.b16) {
            b16 = q36_vk_b16_ring[i].t;
            q36_vk_b16_next = i;
            break;
        }
    }
    if (!b16) {
        uint32_t i = (q36_vk_b16_next + 1u) % Q36_VK_B16_RING;
        if (q36_vk_b16_ring[i].t == q36_vk_b16_last.b16 && q36_vk_b16_ring[i].t)
            i = (i + 1u) % Q36_VK_B16_RING;
        if (q36_vk_b16_ring[i].t) q36_vk_tensor_release_unlocked(q36_vk_b16_ring[i].t);
        q36_vk_b16_ring[i].t = q36_vk_tensor_alloc_scratch_unlocked(bytes);
        q36_vk_b16_ring[i].bytes = q36_vk_b16_ring[i].t ? bytes : 0;
        b16 = q36_vk_b16_ring[i].t;
        q36_vk_b16_next = i;
        if (!b16) return NULL;
    }
    const q36_gpu_tensor *bindings[2] = { q8, b16 };
    bool pairs = mode == Q36_PANEL_PAIRS;
    uint32_t push = pairs ? blocks : (uint32_t)total;
    uint32_t groups = pairs ? total / 16u : (total + 3u) / 4u;
    q36_vk_kernel *kernel = pairs ? &q36_vk.predequant_pairs :
        mode == Q36_PANEL_I16 ? &q36_vk.preexpand_i16 : &q36_vk.predequant_b16;
    const char *op = pairs ? "predequant_pairs" :
        mode == Q36_PANEL_I16 ? "preexpand_i16" : "predequant_b16";
    if (!q36_vk_run_unlocked(op, kernel, bindings, &push, sizeof(push), groups, 1, 1)) {
        return NULL;
    }
    q36_vk_b16_last.root = root;
    q36_vk_b16_last.root_off = root_off;
    q36_vk_b16_last.write_gen = root ? root->write_gen : 0;
    q36_vk_b16_last.n_tok = n_tok;
    q36_vk_b16_last.blocks = blocks;
    q36_vk_b16_last.b16 = b16;
    q36_vk_b16_last.mode = mode;
    return b16;
}

static bool q36_vk_muse_matrix(uint64_t in_dim, uint64_t out_dim) {
    return q36_vk.bc250 && (in_dim == 6656u || out_dim == 6656u);
}

/* Transpose full panels once for all output rows. The narrow KV projections
 * share the query panel, but need smaller workgroups to fill the device. */
static q36_panel_mode q36_vk_dense_panel(uint32_t type, uint64_t in_dim, uint64_t out_dim,
                                         uint64_t n_tok, q36_vk_kernel **kernel, uint32_t *rows) {
    if (!q36_vk_muse_matrix(in_dim, out_dim) || !q36_vk.subgroup_size_control || n_tok % 128u)
        return Q36_PANEL_F16;
    if (type == Q36_VK_TENSOR_Q4_K && out_dim == 256u) {
        *rows = 16u;
        *kernel = &q36_vk.dense_pack_q4k_kv_mmq;
        return Q36_PANEL_PAIRS;
    }
    if (out_dim < 4096u) return Q36_PANEL_F16;
    bool wide = in_dim >= 8192u || out_dim >= 8192u;
    if (type == Q36_VK_TENSOR_IQ3_S)
        *kernel = wide ? &q36_vk.dense_pack_iq3_s_bm96_mmq : &q36_vk.dense_pack_iq3_s_bm64_mmq;
    else if (type == Q36_VK_TENSOR_Q4_K)
        *kernel = wide ? &q36_vk.dense_pack_q4k_bm96_mmq : &q36_vk.dense_pack_q4k_bm64_mmq;
    else if (type == Q36_VK_TENSOR_IQ3_XXS && !wide)
        *kernel = &q36_vk.dense_pack_iq3_xxs_bm64_mmq;
    else return Q36_PANEL_F16;
    *rows = wide ? 96u : 64u;
    return Q36_PANEL_PAIRS;
}

static int q36_vk_matmul_kquant_mmq_unlocked(q36_gpu_tensor *out,
                                             const q36_gpu_tensor *weights,
                                             const q36_gpu_tensor *q8,
                                             uint32_t type,
                                             uint32_t out_dim,
                                             uint32_t n_tok,
                                             uint32_t blocks,
                                             float scale) {
    q36_vk_kernel *kernel = NULL;
    bool fast = q36_vk_use_mmq_fast();
    if (type == Q36_VK_TENSOR_Q5_K) kernel = fast ? &q36_vk.matmul_q5k_mmq_fast : &q36_vk.matmul_q5k_mmq;
    else if (type == Q36_VK_TENSOR_Q6_K) kernel = fast ? &q36_vk.matmul_q6k_mmq_fast : &q36_vk.matmul_q6k_mmq;
    else return 0;
    struct {
        uint32_t out_dim;
        uint32_t n_tok;
        uint32_t blocks;
        float scale;
    } push = { out_dim, n_tok, blocks, scale };
    const q36_gpu_tensor *bindings[3] = { weights, q8, out };
    return q36_vk_run_unlocked("dense_kquant_mmq",
                               kernel,
                               bindings,
                               &push,
                               sizeof(push),
                               (out_dim + 7u) / 8u,
                               (n_tok + 3u) / 4u,
                               1);
}

static int q36_vk_prefill_quant(q36_gpu_tensor *out,
        const void *map, uint64_t size, uint64_t offset, uint32_t type,
        uint64_t in_dim, uint64_t out_dim, const q36_gpu_tensor *q8,
        uint64_t n_tok, float scale, const unsigned char *source,
        uint64_t row_bytes, uint64_t weight_bytes,
        int (*matmul)(q36_gpu_tensor *, const void *, uint64_t, uint64_t,
            uint32_t, uint64_t, uint64_t, const q36_gpu_tensor *, uint64_t, float)) {
    uint32_t tile = type == Q36_VK_TENSOR_Q5_K ? 16u : 8u;
    bool supported = type == Q36_VK_TENSOR_Q5_K || type == Q36_VK_TENSOR_Q6_K || type == Q36_VK_TENSOR_IQ4_NL;
    if (!supported || n_tok < tile || out_dim % 4u || !q36_vk.bc250 || !q36_vk.have_int_dot)
        return q36_vk_prefill_quant_slices(out,map,size,offset,type,in_dim,out_dim,q8,n_tok,scale,matmul);
    /* Full tiles omit hot bounds checks; the tail keeps bounded verification. */
    uint32_t full = (uint32_t)n_tok / tile * tile, blocks = (uint32_t)in_dim / 256u;
    struct {uint32_t in_dim,out_dim,n_tok,blocks,row_bytes,type;float scale;}
        pk={in_dim,out_dim,full,blocks,row_bytes,type,scale};
    struct {uint32_t out_dim,blocks,row_bytes;float scale;uint32_t n_tok;}
        pi={out_dim,blocks,row_bytes,scale,full};
    bool iq4 = type == Q36_VK_TENSOR_IQ4_NL;
    uint32_t paired = iq4 ? 1u : 2u;
    pthread_mutex_lock(&q36_vk_mu);
    q36_gpu_tensor *weights = q36_vk_weight_get_unlocked(source,weight_bytes);
    q36_gpu_tensor *raw = q36_vk_predequant_b16_unlocked(q8,full,blocks,Q36_PANEL_I16);
    const q36_gpu_tensor *bindings[4]={weights,q8,out,raw};
    int ok = weights && raw && q36_vk_run_unlocked("dense_quant_prefill",
        &q36_vk.dense_quant_prefill[iq4 ? 2 : type == Q36_VK_TENSOR_Q6_K],bindings,
        iq4 ? (void *)&pi : (void *)&pk,iq4 ? sizeof(pi) : sizeof(pk),
        out_dim/4u*paired,(full/tile+paired-1u)/paired,1);
    pthread_mutex_unlock(&q36_vk_mu);
    if (ok && full < n_tok) {
        uint64_t qb = blocks*sizeof(q36_vk_block_q8_K), ob = out_dim*sizeof(float), n = n_tok-full;
        q36_gpu_tensor *qi = q36_gpu_tensor_view((q36_gpu_tensor *)q8,full*qb,n*qb);
        q36_gpu_tensor *oi = q36_gpu_tensor_view(out,full*ob,n*ob);
        ok = qi && oi && q36_vk_prefill_quant_slices(oi,map,size,offset,type,in_dim,out_dim,qi,n,scale,matmul);
        q36_gpu_tensor_free(qi);
        q36_gpu_tensor_free(oi);
    }
    return ok;
}

int q36_gpu_matmul_k_quant_q8_scaled_tensor(q36_gpu_tensor *out,
                                            const void *model_map,
                                            uint64_t model_size,
                                            uint64_t weight_offset,
                                            uint32_t weight_type,
                                            uint64_t in_dim,
                                            uint64_t out_dim,
                                            const q36_gpu_tensor *q8,
                                            uint64_t n_tok,
                                            float scale) {
    if (in_dim == 0 || (in_dim % 256u) != 0) return 0;
    if (in_dim > UINT32_MAX || out_dim > UINT32_MAX || n_tok > UINT32_MAX) return 0;
    const uint64_t block_bytes = q36_vk_kquant_row_bytes(weight_type);
    if (block_bytes == 0) return 0;
    const uint64_t blocks = in_dim / Q36_VK_QK_K;
    const uint64_t row_bytes = blocks * block_bytes;
    if (row_bytes == 0 || row_bytes > UINT32_MAX) return 0;

    uint64_t out_bytes = 0;
    uint64_t q8_bytes = 0;
    uint64_t weight_bytes = 0;
    if (!q36_u64_mul_ok(n_tok, out_dim, &out_bytes) || !q36_u64_mul_ok(out_bytes, sizeof(float), &out_bytes)) return 0;
    if (!q36_u64_mul_ok(n_tok, blocks, &q8_bytes) || !q36_u64_mul_ok(q8_bytes, sizeof(q36_vk_block_q8_K), &q8_bytes)) return 0;
    if (!q36_u64_mul_ok(row_bytes, out_dim, &weight_bytes)) return 0;
    if (!q36_gpu_tensor_range_ok(out, 0, out_bytes) || !q36_gpu_tensor_range_ok(q8, 0, q8_bytes)) return 0;

    const unsigned char *source = q36_gpu_weight_bytes(model_map, model_size, weight_offset, weight_bytes);
    if (!source) return 0;

    if (q36_gpu_dense_prefill_exact && !q36_vk_micro_batch && n_tok > 1u)
        return q36_vk_prefill_quant(out,model_map,model_size,weight_offset,weight_type,
            in_dim,out_dim,q8,n_tok,scale,source,row_bytes,weight_bytes,q36_gpu_matmul_k_quant_q8_scaled_tensor);

    if (q36_vk_micro_batch && n_tok > 1u &&
        (n_tok > 8u || out_dim % 4u || q36_vk.subgroup_size != 64u || !q36_vk.have_int_dot)) {
        uint64_t qb = in_dim / 256u * sizeof(q36_vk_block_q8_K);
        uint64_t ob = out_dim * sizeof(float);
        int ok = 1;
        for (uint64_t t = 0; ok && t < n_tok; t++) {
            q36_gpu_tensor *qi = q36_gpu_tensor_view((q36_gpu_tensor *)q8, t * qb, qb);
            q36_gpu_tensor *oi = q36_gpu_tensor_view(out, t * ob, ob);
            ok = qi && oi && q36_gpu_matmul_k_quant_q8_scaled_tensor(oi, model_map, model_size, weight_offset,
                    weight_type, in_dim, out_dim, qi, 1, scale);
            q36_gpu_tensor_free(qi);
            q36_gpu_tensor_free(oi);
        }
        return ok;
    }

    if (q36_gpu_dense_model && (n_tok == 1u || (q36_vk_micro_batch && n_tok <= 8u)) &&
        q36_vk_env_default_on("Q36_VK_DENSE_KQUANT_DECODE")) {
        pthread_mutex_lock(&q36_vk_mu);
        q36_gpu_tensor *weights = q36_vk_weight_get_unlocked(source, weight_bytes);
        int ok = weights != NULL;
        if (ok) {
            struct {
                uint32_t in_dim;
                uint32_t out_dim;
                uint32_t n_tok;
                uint32_t blocks;
                uint32_t row_bytes;
                uint32_t type;
                float scale;
            } push = {
                (uint32_t)in_dim, (uint32_t)out_dim, (uint32_t)n_tok,
                (uint32_t)blocks, (uint32_t)row_bytes, weight_type, scale,
            };
            const q36_gpu_tensor *bindings[4] = { weights, q8, out };
            const char *op = weight_type == Q36_VK_TENSOR_Q2_K ? "dense_q2k_decode" :
                             (weight_type == Q36_VK_TENSOR_Q3_K ? "dense_q3k_decode" :
                             (weight_type == Q36_VK_TENSOR_Q4_K ? "dense_q4k_decode" :
                             (weight_type == Q36_VK_TENSOR_Q5_K ? "dense_q5k_decode" :
                                                                 "dense_q6k_decode")));
            op = q36_vk_prof_matmul_shape(
                weight_type, 1u, (uint32_t)in_dim, (uint32_t)out_dim, op, 0);
            bool q4_full = weight_type == Q36_VK_TENSOR_Q4_K &&
                           out_dim % 4u == 0u;
            bool q5_full = weight_type == Q36_VK_TENSOR_Q5_K &&
                           out_dim % 4u == 0u;
            bool dot_decode = q36_vk.bc250 && q36_vk.have_int_dot && q36_vk.have_f16;
            q36_vk_kernel *kernel = q4_full ? &q36_vk.dense_q4k_decode :
                                   q5_full ? &q36_vk.dense_q5k_decode :
                                   weight_type == Q36_VK_TENSOR_Q2_K ? &q36_vk.dense_q2k_decode :
                                             &q36_vk.dense_kquant_decode;
            uint32_t rows = 4u;
            if (weight_type == Q36_VK_TENSOR_Q3_K && out_dim % 4u == 0u) {
                kernel = &q36_vk.dense_q3k_decode;
                if (dot_decode) rows = 2u;
            } else if (q4_full && dot_decode && q36_vk.have_int16 && q36_vk_muse_matrix(in_dim, out_dim) &&
                       out_dim / 2u <= q36_vk.props.limits.maxComputeWorkGroupCount[0]) {
                kernel = &q36_vk.dense_q4k_decode_r2;
                rows = 2u;
            } else if ((q4_full || q5_full) && in_dim <= 5120u && out_dim <= 1024u) {
                kernel = q4_full ? &q36_vk.dense_q4k_decode_r1 : &q36_vk.dense_q5k_decode_r1;
                rows = 1u;
            } else if (weight_type == Q36_VK_TENSOR_Q6_K && out_dim % 2u == 0u &&
                       (in_dim <= 5120u || dot_decode)) {
                kernel = &q36_vk.dense_kquant_decode_r2;
                rows = 2u;
            }
            if (n_tok > 1u) {
                kernel = &q36_vk.dense_kquant_verify[weight_type - Q36_VK_TENSOR_Q2_K][n_tok - 2u];
                rows = 4u;
                if (q4_full && dot_decode && q36_vk.have_int16 && q36_vk_muse_matrix(in_dim,out_dim)) {
                    kernel = &q36_vk.muse_q4k_verify[n_tok-2u];
                    bindings[3] = q36_vk_predequant_b16_unlocked(q8,n_tok,blocks,Q36_PANEL_I16);
                    ok = bindings[3] != NULL;
                }
            }
            ok = ok && q36_vk_run_unlocked(op, kernel,
                                     bindings, &push, sizeof(push),
                                     ((uint32_t)out_dim + rows - 1u) / rows, 1, 1);
        }
        pthread_mutex_unlock(&q36_vk_mu);
        return ok;
    }

    if (q36_gpu_dense_model && n_tok > 1u &&
        q36_vk.have_f16 && q36_vk.subgroup_size_control &&
        q36_vk_env_default_on("Q36_VK_DENSE_KQUANT_MMQ")) {
        pthread_mutex_lock(&q36_vk_mu);
        q36_gpu_tensor *weights = q36_vk_weight_get_unlocked(source, weight_bytes);
        int ok = weights != NULL;
        if (ok) {
            struct {
                uint32_t in_dim;
                uint32_t out_dim;
                uint32_t n_tok;
                uint32_t blocks;
                uint32_t row_bytes;
                uint32_t type;
                float scale;
            } push = {
                (uint32_t)in_dim, (uint32_t)out_dim, (uint32_t)n_tok,
                (uint32_t)blocks, (uint32_t)row_bytes, weight_type, scale,
            };
            const char *op = q36_vk_prof_matmul_shape(
                weight_type, (uint32_t)n_tok, (uint32_t)in_dim,
                (uint32_t)out_dim, "dense_kquant_mmq", 0);
            bool wide = n_tok > 128u && out_dim >= 4096u &&
                        weight_type != Q36_VK_TENSOR_Q6_K;
            unsigned i = n_tok <= 2u ? 0 : n_tok <= 4u ? 1 : 2;
            uint32_t rows = n_tok <= 8u ? 128u >> i : wide ? 64u : 32u;
            q36_vk_kernel *kernel = n_tok <= 8u ?
                &q36_vk.dense_kquant_small[i] : wide ?
                &q36_vk.dense_kquant_bm64_mmq : &q36_vk.dense_kquant_mmq;
            q36_panel_mode mode = q36_vk_dense_panel(weight_type, in_dim, out_dim, n_tok, &kernel, &rows);
            q36_gpu_tensor *b16 = q36_vk_predequant_b16_unlocked(q8, n_tok, blocks, mode);
            const q36_gpu_tensor *bindings[4] = { weights, q8, out, b16 };
            uint32_t tile = kernel == &q36_vk.dense_pack_q4k_kv_mmq ? 32u : 128u;
            ok = b16 != NULL &&
                 q36_vk_run_unlocked(op, kernel, bindings, &push, sizeof(push),
                                     ((uint32_t)out_dim + rows - 1u) / rows,
                                     ((uint32_t)n_tok + tile - 1u) / tile, 1);
        }
        pthread_mutex_unlock(&q36_vk_mu);
        return ok;
    }

    if (q36_vk_use_mmq() &&
        (weight_type == Q36_VK_TENSOR_Q5_K || weight_type == Q36_VK_TENSOR_Q6_K) &&
        (n_tok % 4u) == 0u && n_tok >= 4u) {
        pthread_mutex_lock(&q36_vk_mu);
        q36_gpu_tensor *packed = q36_vk_packed_weight_get_unlocked(source, weight_bytes, weight_type,
                                                                   (uint32_t)in_dim, (uint32_t)out_dim);
        int ok = packed && q36_vk_matmul_kquant_mmq_unlocked(out, packed, q8, (uint32_t)weight_type,
                                                             (uint32_t)out_dim, (uint32_t)n_tok,
                                                             (uint32_t)blocks, scale);
        pthread_mutex_unlock(&q36_vk_mu);
        return ok;
    }

    pthread_mutex_lock(&q36_vk_mu);
    q36_gpu_tensor *weights = q36_vk_weight_get_unlocked(source, weight_bytes);
    int ok = weights != NULL;

    if (ok) {
        struct {
            uint32_t in_dim;
            uint32_t out_dim;
            uint32_t n_tok;
            uint32_t blocks;
            uint32_t row_bytes;
            uint32_t type;
            float scale;
        } mpush = {
            (uint32_t)in_dim,
            (uint32_t)out_dim,
            (uint32_t)n_tok,
            (uint32_t)blocks,
            (uint32_t)row_bytes,
            weight_type,
            scale,
        };
        const q36_gpu_tensor *mbindings[3] = { weights, q8, out };
        /* 8 rows x 8 AVX2 lanes per workgroup. */
        ok = q36_vk_run_unlocked("dense_kquant",
                                 &q36_vk.matmul_kquant,
                                 mbindings,
                                 &mpush,
                                 sizeof(mpush),
                                 ((uint32_t)out_dim + 7u) / 8u,
                                 ((uint32_t)n_tok + Q36_VK_MATMUL_TOK_TILE - 1u) / Q36_VK_MATMUL_TOK_TILE,
                                 1);
    }

    pthread_mutex_unlock(&q36_vk_mu);
    return ok;
}

int q36_gpu_matmul_k_quant_scaled_tensor(q36_gpu_tensor *out,
                                         const void *model_map,
                                         uint64_t model_size,
                                         uint64_t weight_offset,
                                         uint32_t weight_type,
                                         uint64_t in_dim,
                                         uint64_t out_dim,
                                         const q36_gpu_tensor *x,
                                         uint64_t n_tok,
                                         float scale) {
    q36_gpu_tensor *q8 = q36_vk_quantize_q8_k_alloc_tensor(x, in_dim, n_tok);
    if (!q8) return 0;
    int ok = q36_gpu_matmul_k_quant_q8_scaled_tensor(out, model_map, model_size, weight_offset,
                                                     weight_type, in_dim, out_dim, q8, n_tok, scale);
    q36_gpu_tensor_free(q8);
    return ok;
}

int q36_gpu_matmul_k_quant_tensor(q36_gpu_tensor *out,
                                  const void *model_map,
                                  uint64_t model_size,
                                  uint64_t weight_offset,
                                  uint32_t weight_type,
                                  uint64_t in_dim,
                                  uint64_t out_dim,
                                  const q36_gpu_tensor *x,
                                  uint64_t n_tok) {
    return q36_gpu_matmul_k_quant_scaled_tensor(out, model_map, model_size, weight_offset,
                                                weight_type, in_dim, out_dim, x, n_tok, 1.0f);
}

typedef struct {
    float *out;
    const float *x;
    const float *weight;
    uint32_t n;
    float eps;
} q36_vk_rms_norm_ctx;

static void q36_vk_rms_norm_rows(void *opaque, uint64_t row0, uint64_t row1) {
    q36_vk_rms_norm_ctx *ctx = (q36_vk_rms_norm_ctx *)opaque;

    for (uint64_t r = row0; r < row1; r++) {
        q36_gpu_host_rms_norm(ctx->out + r * ctx->n, ctx->x + r * ctx->n,
                               ctx->weight,ctx->n,ctx->eps);
    }
}

static bool q36_vk_use_split_norm_unlocked(uint32_t n, uint32_t rows) {
    if (!q36_vk.bc250 || q36_vk.subgroup_size != 64u ||
        n < (q36_gpu_dense_model ? 4096u : 2048u) || rows > 8u ||
        !q36_vk_env_default_on("Q36_VK_SPLIT_NORM")) return false;
    if (!q36_vk.norm_part)
        q36_vk.norm_part = q36_vk_tensor_alloc_scratch_unlocked(8u * 256u * sizeof(double));
    return q36_vk.norm_part != NULL;
}

static int q36_vk_split_norm_unlocked(q36_gpu_tensor *out,
                                       q36_gpu_tensor *sum,
                                       const q36_gpu_tensor *a,
                                       const q36_gpu_tensor *b,
                                       const q36_gpu_tensor *weight,
                                       uint32_t n, uint32_t rows,
                                       bool has_weight, float eps,
                                       q36_gpu_tensor *q8) {
    struct { uint32_t n, has_weight; float eps; } push = {n, has_weight, eps};
    const q36_gpu_tensor *parts[] = {a, b ? b : a, sum ? sum : a, q36_vk.norm_part};
    const q36_gpu_tensor *finish[] = {sum ? sum : a, weight, q36_vk.norm_part, out, q8};
    uint32_t tile = q8 ? 256u : 128u;
    return q36_vk_run_unlocked("norm_partial", sum ? &q36_vk.add_rms_norm_partial :
                               &q36_vk.rms_norm_partial, parts, &push, sizeof(push), 8, rows, 1) &&
           q36_vk_run_unlocked(q8 ? "norm_finish_q8_k" : "norm_finish",
                               q8 ? &q36_vk.rms_norm_finish_q8_k : &q36_vk.rms_norm_finish,
                               finish, &push, sizeof(push), (n - 1u) / tile + 1u, rows, 1);
}

static int q36_vk_rms_norm_tensor(q36_gpu_tensor *out,
                                  const q36_gpu_tensor *x,
                                  const float *weight,
                                  uint32_t n,
                                  uint32_t rows,
                                  float eps) {
    if (n == 0 || rows == 0) return 0;
    uint64_t elems = 0;
    uint64_t bytes = 0;
    if (!q36_u64_mul_ok(n, rows, &elems) || !q36_u64_mul_ok(elems, sizeof(float), &bytes)) return 0;
    if (!q36_gpu_tensor_range_ok(out, 0, bytes) || !q36_gpu_tensor_range_ok(x, 0, bytes)) return 0;

    /* Normalize on GPU: with f32-B dense matvecs the host no
     * longer reads activations afterwards, so a host norm here would be the
     * only remaining decode flush cause. */
    if (q36_vk_use_gpu_rms()) {
        struct {
            uint32_t n;
            uint32_t has_weight;
            float eps;
        } push = { n, weight ? 1u : 0u, eps };
        pthread_mutex_lock(&q36_vk_mu);
        q36_gpu_tensor *wt = weight ? q36_vk_weight_get_unlocked(weight, (uint64_t)n * sizeof(float)) : (q36_gpu_tensor *)x;
        int ok = wt != NULL;
        if (ok) {
            const q36_gpu_tensor *bindings[3] = { x, wt, out };
            ok = q36_vk_use_split_norm_unlocked(n, rows) ?
                q36_vk_split_norm_unlocked(out, NULL, x, NULL, wt, n, rows, weight != NULL, eps, NULL) :
                q36_vk_run_unlocked("norm", &q36_vk.rms_norm, bindings, &push, sizeof(push), rows, 1, 1);
        }
        pthread_mutex_unlock(&q36_vk_mu);
        return ok;
    }

    q36_vk_rms_norm_ctx ctx;
    const float *xp = q36_vk_tensor_contents_labeled((q36_gpu_tensor *)x, "submit_wait_rms_norm_x");
    float *op = q36_vk_tensor_contents_labeled(out, "submit_wait_rms_norm_out");
    if (!xp || !op) return 0;
    ctx.out = op;
    ctx.x = xp;
    ctx.weight = weight;
    ctx.n = n;
    ctx.eps = eps;
    if (elems >= 8192u) q36_gpu_parallel_for_rows(rows, 2, q36_vk_rms_norm_rows, &ctx);
    else q36_vk_rms_norm_rows(&ctx, 0, rows);
    return 1;
}

int q36_gpu_rms_norm_plain_rows_tensor(q36_gpu_tensor *out,
                                       const q36_gpu_tensor *x,
                                       uint32_t n,
                                       uint32_t rows,
                                       float eps) {
    return q36_vk_rms_norm_tensor(out, x, NULL, n, rows, eps);
}

int q36_gpu_rms_norm_weight_rows_tensor(q36_gpu_tensor *out,
                                         const q36_gpu_tensor *x,
                                         const void *model_map,
                                        uint64_t model_size,
                                        uint64_t weight_offset,
                                        uint32_t n,
                                        uint32_t rows,
                                        float eps) {
    const float *weight = (const float *)q36_gpu_weight_bytes(model_map, model_size, weight_offset,
                                                              (uint64_t)n * sizeof(float));
    if (!weight) return 0;
    return q36_vk_rms_norm_tensor(out, x, weight, n, rows, eps);
}

/* SwiGLU on the host: q36_siluf()'s exact x / (1 + expf(-x)) with the same
 * scalar libm expf the CPU engine calls. */
typedef struct {
    float *out;
    const float *gate;
    const float *up;
    float clamp;
    float weight;
} q36_vk_swiglu_ctx;

static void q36_vk_swiglu_rows(void *opaque, uint64_t row0, uint64_t row1) {
    q36_vk_swiglu_ctx *ctx = (q36_vk_swiglu_ctx *)opaque;

    for (uint64_t i = row0; i < row1; i++) {
        float g = ctx->gate[i];
        float u = ctx->up[i];
        if (ctx->clamp > 1.0e-6f) {
            if (g > ctx->clamp) g = ctx->clamp;
            if (u > ctx->clamp) u = ctx->clamp;
            if (u < -ctx->clamp) u = -ctx->clamp;
        }
        ctx->out[i] = g / (1.0f + expf(-g)) * u * ctx->weight;
    }
}

int q36_gpu_swiglu_tensor(q36_gpu_tensor *out,
                          const q36_gpu_tensor *gate,
                          const q36_gpu_tensor *up,
                          uint32_t n,
                          float clamp,
                          float weight) {
    const uint64_t bytes = (uint64_t)n * sizeof(float);
    if (n == 0) return 0;
    if (!q36_gpu_tensor_range_ok(out, 0, bytes) ||
        !q36_gpu_tensor_range_ok(gate, 0, bytes) ||
        !q36_gpu_tensor_range_ok(up, 0, bytes)) {
        return 0;
    }

    if (q36_vk_use_gpu_swiglu()) {
        struct {
            uint32_t n;
            float clamp;
            float weight;
        } push = { n, clamp, weight };
        const q36_gpu_tensor *bindings[3] = { gate, up, out };
        pthread_mutex_lock(&q36_vk_mu);
        int ok = q36_vk_run_unlocked("swiglu", &q36_vk.swiglu, bindings, &push, sizeof(push), (n + 255u) / 256u, 1, 1);
        pthread_mutex_unlock(&q36_vk_mu);
        return ok;
    }

    q36_vk_swiglu_ctx ctx;
    const float *gp = q36_vk_tensor_contents_labeled((q36_gpu_tensor *)gate, "submit_wait_swiglu_gate");
    const float *upp = q36_vk_tensor_contents_labeled((q36_gpu_tensor *)up, "submit_wait_swiglu_up");
    float *op = q36_vk_tensor_contents_labeled(out, "submit_wait_swiglu_out");
    if (!gp || !upp || !op) return 0;

    ctx.out = op;
    ctx.gate = gp;
    ctx.up = upp;
    ctx.clamp = clamp;
    ctx.weight = weight;
    if (n >= 16384u) q36_gpu_parallel_for_rows(n, 1024, q36_vk_swiglu_rows, &ctx);
    else q36_vk_swiglu_rows(&ctx, 0, n);
    return 1;
}

int q36_gpu_swiglu_q8_k_tensor(q36_gpu_tensor *out,
                                q36_gpu_tensor *q8,
                                const q36_gpu_tensor *gate,
                                const q36_gpu_tensor *up,
                                uint32_t in_dim,
                                uint32_t n_tok,
                                float clamp,
                                float weight) {
    if (!q36_vk_env_default_on("Q36_VK_SWIGLU_Q8") ||
        !in_dim || (in_dim & 255u) || !n_tok) return 0;
    uint64_t elems = (uint64_t)in_dim * n_tok;
    uint64_t bytes = elems * sizeof(float);
    uint32_t blocks = in_dim / 256u;
    uint64_t q8_bytes = (uint64_t)n_tok * blocks * sizeof(q36_vk_block_q8_K);
    if (!q36_gpu_tensor_range_ok(out, 0, bytes) ||
        !q36_gpu_tensor_range_ok(gate, 0, bytes) ||
        !q36_gpu_tensor_range_ok(up, 0, bytes) ||
        !q36_gpu_tensor_range_ok(q8, 0, q8_bytes)) return 0;
    struct {
        uint32_t in_dim;
        uint32_t blocks;
        uint32_t n_tok;
        float clamp;
        float weight;
    } push = { in_dim, blocks, n_tok, clamp, weight };
    const q36_gpu_tensor *bindings[4] = { gate, up, out, q8 };
    pthread_mutex_lock(&q36_vk_mu);
    int ok = q36_vk_run_unlocked("swiglu_q8_k", &q36_vk.swiglu_q8_k,
                                 bindings, &push, sizeof(push),
                                 blocks, n_tok, 1);
    pthread_mutex_unlock(&q36_vk_mu);
    return ok;
}

int q36_gpu_ffn_tail_tensor(q36_gpu_tensor *out,
                            const q36_gpu_tensor *shared,
                            const q36_gpu_tensor *scalar,
                            uint32_t out_dim,
                            uint32_t n_tok) {
    if (out_dim == 0 || n_tok == 0) return 0;
    if (!q36_gpu_tensor_range_ok(out, 0, (uint64_t)out_dim * n_tok * sizeof(float)) ||
        !q36_gpu_tensor_range_ok(shared, 0, (uint64_t)out_dim * n_tok * sizeof(float)) ||
        !q36_gpu_tensor_range_ok(scalar, 0, (uint64_t)n_tok * sizeof(float))) {
        return 0;
    }
    if (!q36_vk_use_gpu_ffn_tail()) {
        const float *sp = q36_vk_tensor_contents_labeled((q36_gpu_tensor *)shared, "submit_wait_ffn_tail_shared");
        const float *gp = q36_vk_tensor_contents_labeled((q36_gpu_tensor *)scalar, "submit_wait_ffn_tail_scalar");
        float *op = q36_vk_tensor_contents_labeled(out, "submit_wait_ffn_tail_out");
        if (!sp || !gp || !op) return 0;
        for (uint32_t t = 0; t < n_tok; t++) {
            float g = q36_vk_sigmoid_stable(gp[t]);
            if (!isfinite(g)) return 0;
            for (uint32_t j = 0; j < out_dim; j++) {
                uint64_t idx = (uint64_t)t * out_dim + j;
                op[idx] = fmaf(sp[idx], g, op[idx]);
            }
        }
        return 1;
    }
    struct {
        uint32_t out_dim;
        uint32_t n_tok;
    } push = { out_dim, n_tok };
    const q36_gpu_tensor *bindings[3] = { out, shared, scalar };
    pthread_mutex_lock(&q36_vk_mu);
    int ok = q36_vk_run_unlocked("moe_tail", &q36_vk.ffn_tail, bindings, &push, sizeof(push), (out_dim + 255u) / 256u, n_tok, 1);
    pthread_mutex_unlock(&q36_vk_mu);
    return ok;
}

int q36_gpu_add_tensor(q36_gpu_tensor *out,
                       const q36_gpu_tensor *a,
                       const q36_gpu_tensor *b,
                       uint32_t n) {
    const uint64_t bytes = (uint64_t)n * sizeof(float);
    if (n == 0) return 0;
    if (!q36_gpu_tensor_range_ok(out, 0, bytes) ||
        !q36_gpu_tensor_range_ok(a, 0, bytes) ||
        !q36_gpu_tensor_range_ok(b, 0, bytes)) {
        return 0;
    }

    struct {
        uint32_t n;
    } push = { n };

    const q36_gpu_tensor *bindings[3] = { a, b, out };
    pthread_mutex_lock(&q36_vk_mu);
    int ok = q36_vk_run_unlocked("residual_add",
                                 &q36_vk.add,
                                 bindings,
                                 &push,
                                 sizeof(push),
                                 (n + 255u) / 256u,
                                 1,
                                 1);
    pthread_mutex_unlock(&q36_vk_mu);
    return ok;
}

int q36_gpu_steer_strided(q36_gpu_tensor *x, const q36_gpu_tensor *directions,
                          uint32_t layer, uint32_t width, uint32_t branches,
                          uint32_t tokens, uint32_t stride, float scale) {
    if (!x || !directions || !width || !branches || !tokens || !scale) return 0;
    uint64_t row = (uint64_t)branches * width;
    uint64_t end = (uint64_t)(tokens - 1) * stride + row;
    uint64_t dirs = ((uint64_t)layer + 1) * width;
    if ((tokens > 1 && stride < row) || end > UINT32_MAX || dirs > UINT32_MAX ||
        !q36_gpu_tensor_range_ok(x, 0, end * sizeof(float)) ||
        !q36_gpu_tensor_range_ok(directions, 0, dirs * sizeof(float))) return 0;
    struct {
        uint32_t layer, width, stride;
        float scale;
    } push = { layer, width, stride, scale };
    const q36_gpu_tensor *bindings[2] = { x, directions };
    pthread_mutex_lock(&q36_vk_mu);
    int ok = q36_vk_run_unlocked("directional_steering", &q36_vk.directional_steering,
                                 bindings, &push, sizeof(push), branches, tokens, 1);
    pthread_mutex_unlock(&q36_vk_mu);
    return ok;
}

int q36_gpu_directional_steering_project_tensor(
        q36_gpu_tensor *x, const q36_gpu_tensor *directions,
        uint32_t layer, uint32_t width, uint32_t rows, float scale) {
    return q36_gpu_steer_strided(x, directions, layer, width, rows, 1, 0, scale);
}

/* Fused residual add + weighted RMS norm: out_sum = a + b (the new residual)
 * and out_norm = rmsnorm(out_sum) * w in one dispatch.  Bit-identical to
 * q36_gpu_add_tensor() + q36_gpu_rms_norm_weight_rows_tensor(), which stays
 * the fallback for Q36_VK_ADD_RMS=0.  out_sum may alias a
 * or b. */
static int q36_vk_add_rms_norm_tensor(q36_gpu_tensor *out_norm,
                                q36_gpu_tensor *out_sum,
                                const q36_gpu_tensor *a,
                                const q36_gpu_tensor *b,
                                const void *model_map,
                                uint64_t model_size,
                                uint64_t weight_offset,
                                uint32_t n,
                                uint32_t rows,
                                float eps,
                                q36_gpu_tensor *out_q8) {
    if (n == 0 || rows == 0) return 0;
    bool muse = n == 6656u && (rows == 1u || (out_q8 && rows <= 4u));
    bool fuse = (n <= 5120u || muse) && q36_vk_use_add_rms() && q36_vk_use_gpu_rms();
    if (out_q8) {
        if ((rows != 1u && !muse) || n % 256u ||
            !q36_gpu_tensor_range_ok(out_q8, 0, (uint64_t)rows * (n / 256u) * sizeof(q36_vk_block_q8_K))) return 0;
        if (!fuse || !q36_vk.subgroup_size_control || !q36_vk_env_default_on("Q36_VK_Q8_K_MOE_GPU")) {
            if (!muse) return 0;
            return q36_gpu_add_rms_norm_tensor(out_norm, out_sum, a, b, model_map,
                       model_size, weight_offset, n, rows, eps) &&
                   q36_gpu_quantize_q8_k_tensor(out_q8, out_norm, n, rows);
        }
    }
    if (!fuse) {
        return q36_gpu_add_tensor(out_sum, a, b, n * rows) &&
               q36_gpu_rms_norm_weight_rows_tensor(out_norm, out_sum,
                                                   model_map, model_size, weight_offset,
                                                   n, rows, eps);
    }
    uint64_t elems = 0;
    uint64_t bytes = 0;
    if (!q36_u64_mul_ok(n, rows, &elems) || !q36_u64_mul_ok(elems, sizeof(float), &bytes)) return 0;
    if (!q36_gpu_tensor_range_ok(out_norm, 0, bytes) || !q36_gpu_tensor_range_ok(out_sum, 0, bytes) ||
        !q36_gpu_tensor_range_ok(a, 0, bytes) || !q36_gpu_tensor_range_ok(b, 0, bytes)) {
        return 0;
    }
    const float *weight = (const float *)q36_gpu_weight_bytes(model_map, model_size, weight_offset,
                                                              (uint64_t)n * sizeof(float));
    if (!weight) return 0;

    struct {
        uint32_t n;
        float eps;
    } push = { n, eps };
    pthread_mutex_lock(&q36_vk_mu);
    q36_gpu_tensor *wt = q36_vk_weight_get_unlocked(weight, (uint64_t)n * sizeof(float));
    int ok = wt != NULL;
    if (ok) {
        const q36_gpu_tensor *bindings[6] = { a, b, wt, out_sum, out_norm, out_q8 };
        q36_vk_kernel *kernel = out_q8 ? &q36_vk.add_rms_norm_q8_k : &q36_vk.add_rms_norm;
        ok = q36_vk_use_split_norm_unlocked(n, rows) ?
            q36_vk_split_norm_unlocked(out_norm, out_sum, a, b, wt, n, rows, true, eps, out_q8) :
            q36_vk_run_unlocked(out_q8 ? "add_rms_norm_q8_k" : "add_rms_norm",
                                 kernel, bindings, &push, sizeof(push), rows, 1, 1);
    }
    pthread_mutex_unlock(&q36_vk_mu);
    return ok;
}

int q36_gpu_add_rms_norm_tensor(q36_gpu_tensor *out_norm,
                                q36_gpu_tensor *out_sum,
                                const q36_gpu_tensor *a,
                                const q36_gpu_tensor *b,
                                const void *model_map,
                                uint64_t model_size,
                                uint64_t weight_offset,
                                uint32_t n,
                                uint32_t rows,
                                float eps) {
    return q36_vk_add_rms_norm_tensor(out_norm, out_sum, a, b, model_map,
                                      model_size, weight_offset, n, rows, eps, NULL);
}

int q36_gpu_add_rms_norm_q8_k_tensor(q36_gpu_tensor *out_norm,
                                q36_gpu_tensor *out_sum,
                                const q36_gpu_tensor *a,
                                const q36_gpu_tensor *b,
                                const void *model_map,
                                uint64_t model_size,
                                uint64_t weight_offset,
                                uint32_t n,
                                uint32_t rows,
                                float eps,
                                q36_gpu_tensor *out_q8) {
    if (!out_q8) return 0;
    return q36_vk_add_rms_norm_tensor(out_norm, out_sum, a, b, model_map,
                                      model_size, weight_offset, n, rows, eps, out_q8);
}







/* ===========================================================================
 * Qwen3.6 decode kernels.
 * ===========================================================================
 *
 * Faithful GPU ports of the CPU reference path in q36.c.  Each wrapper mirrors
 * one step of q36_forward_token_cpu(): the multi-section RoPE, the full
 * attention score/softmax/weighted-sum with sinks and output gating, the
 * delta-net recurrent decode, the SSM conv window, and the routed MoE with the
 * model's per-tensor/per-expert .scale factors.
 */

/* Codebook grids for the IQ expert quants, uploaded once and bound to the
 * moe_matvec kernel.  Layout must match the TAB_* offsets in the shader. */
static q36_gpu_tensor *q36_vk_iq_tables_unlocked(void) {
    if (q36_vk.iq_tables) return q36_vk.iq_tables;
    q36_gpu_tensor *t = q36_vk_tensor_alloc_kind_unlocked(Q36_VK_TAB_TOTAL_BYTES, true, true);
    if (!t) return NULL;
    q36_vk_pack_iq_tables(t->data);
    q36_vk.iq_tables = t;
    return t;
}

/* Keep the four magnitude codebooks contiguous. Decoders apply the sign
 * nibble in registers, so even the largest codebook fits in 8 KiB. */
static q36_gpu_tensor *q36_vk_ink_tables_unlocked(void) {
    if (!q36_vk.have_int_dot) return q36_vk_iq_tables_unlocked();
    if (q36_vk.ink_tables) return q36_vk.ink_tables;
    const void *grids[]={q36_iq2xxs_grid,q36_iq2xs_grid,q36_iq3xxs_grid,q36_iq2s_grid};
    const unsigned words[]={512,1024,256,2048};
    q36_gpu_tensor *t=q36_vk_tensor_alloc_kind_unlocked(4*(4352+7680+256+256+4096+256),true,false);
    if (!t) return NULL;
    uint32_t *dst=(uint32_t *)t->data;
    for (unsigned i=0;i<4;i++) {
        memcpy(dst,grids[i],4*words[i]);
        dst+=words[i];
    }
    const int8_t fp4[]={0,1,2,3,4,6,8,12,0,-1,-2,-3,-4,-6,-8,-12};
    const int8_t iq4[]={-127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113};
    for (int i=0;i<2;i++) for (int j=0;j<256;j++) {
        const int8_t *table=i ? iq4 : fp4;
        *dst++=(uint8_t)table[j&15]|((uint32_t)(uint8_t)table[j>>4]<<8);
    }
    uint16_t *half=(uint16_t *)dst;
    for (unsigned i=0;i<4;i++) {
        const uint8_t *values=grids[i];
        for (unsigned j=0;j<4*words[i];j++) *half++=q36_quant_f32_to_f16(values[j]);
    }
    for (unsigned code=0;code<256;code++) {
        *half++=q36_quant_f32_to_f16(fp4[code&15]);
        *half++=q36_quant_f32_to_f16(fp4[code>>4]);
    }
    /* IQ3 magnitudes have eight values. A pair, its signs and its four-bit
     * subscale index a 16 KiB table of exact binary16 integers. */
    dst=(uint32_t *)half;
    for (unsigned i=0;i<256;i++) {
        uint32_t grid=q36_iq3xxs_grid[i], pair=0;
        for (unsigned k=0;k<4;k++) pair|=((grid>>(8*k+3))&7)<<(3*k);
        *dst++=pair;
    }
    const int mag[]={4,12,20,28,36,44,52,62};
    for (unsigned sc=0;sc<16;sc++) for (unsigned sign=0;sign<4;sign++) {
        for (unsigned i=0;i<64;i++) {
            int lo=mag[i%8]*(int)(2*sc+1), hi=mag[i/8]*(int)(2*sc+1);
            *dst++=q36_quant_f32_to_f16(sign&1 ? -lo : lo) |
                   ((uint32_t)q36_quant_f32_to_f16(sign&2 ? -hi : hi)<<16);
        }
    }
    for (unsigned i=0;i<256;i++)
        *dst++=(uint16_t)iq4[i&15] | ((uint32_t)(uint16_t)iq4[i>>4]<<16);
    q36_vk.ink_tables=t;
    return t;
}

uint32_t q36_gpu_submit_limit(uint32_t count) {
    pthread_mutex_lock(&q36_vk_mu);
    uint32_t previous=q36_vk_batch_limit;
    if (count>=16 && count<=1024) q36_vk_batch_limit=count;
    pthread_mutex_unlock(&q36_vk_mu);
    return previous;
}

static int q36_vk_qwen4_delta(q36_gpu_tensor *const t[6], uint32_t heads, uint32_t tokens,
                             q36_gpu_tensor *candidate) {
    if (!tokens || tokens>Q36_GPU_QWEN4_BATCH_MAX || !q36_gpu_qwen4_native() ||
        (heads!=32 && heads!=48) || !q36_gpu_tensor_range_ok(t[0],0,heads*128*128*4)) return 0;
    uint32_t inner=heads*128;
    const uint32_t words[5]={inner,inner,4096+inner,2*heads,inner};
    for (uint32_t i=1; i<6; i++)
        if (!q36_gpu_tensor_range_ok(t[i],(tokens-1u)*65536u,words[i-1]*4u)) return 0;
    pthread_mutex_lock(&q36_vk_mu);
    const q36_gpu_tensor *b[7]={t[0],t[1],t[2],t[3],t[4],t[5],candidate};
    uint32_t p[3]={heads,128,tokens};
    bool exact=heads==32 && q36_vk.ink_tiled;
    /* Each workgroup emits eight of the 128 state columns. */
    q36_vk_kernel *kernel=candidate ? &q36_vk.qwen4_delta_verify :
        exact ? &q36_vk.qwen4_delta : &q36_vk.flash_delta;
    int ok=q36_vk_run_unlocked(candidate ? "qwen4_delta_verify" : "flash_delta",kernel,
                               b,p,12,heads,16,1);
    pthread_mutex_unlock(&q36_vk_mu);
    return ok;
}

int q36_gpu_qwen4_delta(q36_gpu_tensor *const t[6], uint32_t heads, uint32_t tokens) {
    return q36_vk_qwen4_delta(t,heads,tokens,NULL);
}

int q36_gpu_qwen4_delta_verify(q36_gpu_tensor *const t[6], q36_gpu_tensor *candidate) {
    if (!q36_gpu_tensor_range_ok(candidate,0,32u*128*128*sizeof(float))) return 0;
    return q36_vk_qwen4_delta(t,32,2,candidate);
}

static q36_vk_kernel *q36_vk_qwen4_kernel(uint32_t op) {
    const char *setting=getenv("Q36_VK_FLASH_OPS");
    if (op>=34 || (setting && !strcmp(setting,"0"))) return &q36_vk.qwen4_ops[0];
    const char *small=getenv("Q36_VK_FLASH_SMALL");
    if (small && !strcmp(small,"1") && (op==1 || op==2 || op==13))
        return &q36_vk.qwen4_small[op==1 ? 0 : op==2 ? 1 : 2];
    return &q36_vk.qwen4_ops[op+1];
}

int q36_gpu_qwen4_op_rows(q36_gpu_tensor *const tensors[6], const uint32_t params[8], uint32_t groups, uint32_t rows, unsigned variant) {
    bool qwen4=variant==Q36_GPU_QWEN4;
    const q36_gpu_tensor *bindings[6];
    for (uint32_t i = 0; i < 6; i++) bindings[i] = tensors[i] ? tensors[i] : tensors[0];
    pthread_mutex_lock(&q36_vk_mu);
    q36_vk_kernel *kernel=q36_vk_qwen4_kernel(params[0]);
    /* F16 Flash shares the rounded math but uses its own index layout.
     * Quantized Flash keeps its original Hadamard and projection path. */
    if (q36_vk.ink_tiled && (qwen4 || (variant==Q36_GPU_FLASH_F16 && params[0]!=16)) &&
        params[0]<34 && kernel==&q36_vk.qwen4_ops[params[0]+1])
        kernel=&q36_vk.qwen4_35b_ops[params[0]+1];
    if (kernel==&q36_vk.qwen4_35b_ops[1] && params[1]==2048 && q36_vk.qwen4_norm64.path)
        kernel=&q36_vk.qwen4_norm64;
    uint32_t local_params[8];
    if (kernel==&q36_vk.qwen4_35b_ops[17] && params[7]!=0) {
        /* Each of the 32 lane groups checks 32 scores during refinement. */
        groups=(params[7]&7u)==4 ? (groups+1023)/1024 : (groups+31)/32;
        if ((params[7]&7u)==3) {
            memcpy(local_params,params,sizeof(local_params));
            local_params[5]=rows;
            params=local_params;
            rows=(rows+3)/4;
        }
    }
    bool select_batch=rows>1 && (params[4]&(1u|(1u<<8)|(1u<<16)))==1u;
    if (kernel==&q36_vk.qwen4_35b_ops[29] && q36_vk.qwen4_qsa_coarse.path &&
        (select_batch || (rows==1 && params[4]==0)) && groups==1 && params[7]==1 && (params[3]+1)/4>=4096 &&
        q36_gpu_tensor_range_ok(bindings[0],(uint64_t)(rows-1)*65536,6168u*sizeof(float))) {
        memcpy(local_params,params,sizeof(local_params));
        local_params[7]=5;
        kernel=&q36_vk.qwen4_qsa_coarse;
        if (!q36_vk_run_unlocked("q4_qsa_histogram",kernel,bindings,local_params,32,8,rows,1)) {
            pthread_mutex_unlock(&q36_vk_mu);
            return 0;
        }
        local_params[7]=9;
        params=local_params;
    }
    if ((params[0]==12 || params[0]==32) && params[3]>=1 && params[3]<=10 && kernel!=&q36_vk.qwen4_ops[0]) {
        bool grouped=params[0]==32 && q36_vk.ink_tiled;
        unsigned span=params[0]==32;
        kernel=&q36_vk.qwen4_attention[span][params[3]-1];
        if (grouped && (params[7]&255u)==8 && groups%8==0) {
            /* A short NVFP4 span leaves most CUs idle. Split the eight
             * queries into two groups without changing any head's sums. */
            bool narrow=params[3]==10 && rows<=2 && groups<=64;
            groups/=params[3]==1 || narrow ? 4 : 8;
            bool batch=qwen4 && rows>(params[3]==10 ? 2 : 1);
            if (narrow) kernel=&q36_vk.qwen4_nvfp4_short;
            if ((params[7]&Q36_GPU_QWEN4_KV_ALIGNED) && params[3]==8)
                kernel=&q36_vk.qwen4_kv_span[batch];
            else if (batch) kernel=&q36_vk.qwen4_attention[2][params[3]-1];
        }
        else if (grouped) kernel=&q36_vk.qwen4_35b_ops[33];
    }
    if (params[0]==23 && params[1]==256 && !(qwen4 && q36_vk.ink_tiled) && kernel!=&q36_vk.qwen4_ops[0] && q36_vk.bc250 && q36_vk.subgroup_arithmetic &&
        (q36_vk.subgroup_size==32 || q36_vk.subgroup_size==64) &&
        q36_vk_env_default_on("Q36_VK_FLASH_ROUTER_SUBGROUP")) kernel=&q36_vk.qwen4_router;
    if (kernel==&q36_vk.qwen4_small[0] || kernel==&q36_vk.qwen4_small[1] || kernel==&q36_vk.qwen4_small[2])
        groups=(params[1]+63)/64;
    kernel->write_mask=params[0]==7 && params[4]!=0 ? 49u :
        params[0]==6 && params[5]!=0 ? 41u :
        params[0]==7 && params[5]!=0 ? 25u :
        params[0]==6 || params[0]==7 || params[0]==31 ? 9u :
        params[0]==8 || (params[0]==1 && params[2]) ? 3u : 1u;
    static const char *names[]={"q4_norm","q4_hc_silu","q4_hc_mix","q4_inject","q4_residual","q4_ple_gate","q4_ple_conv","q4_gdn_conv","q4_qk_norm","q4_gdn_controls","q4_gdn_norm","q4_rope","q4_attention","q4_silu_mul","q4_expert_sum","q4_shared_gate","q4_qsa_scores","q4_kv_store","q4_zero","q4_embedding","q4_quantize","q4_bf16_reduce","q4_experts_sum","q4_router","q4_qsa_pool","q4_k_store","q4_k_resize","q4_dense_select","q4_qsa_select","q4_hc_inject","q4_hadamard","q4_hc_norm","q4_attention_span","q4_attention_combine","q4_mtp_concat"};
    const char *name=params[0]<sizeof(names)/sizeof(*names) ? names[params[0]] : "qwen4";
    uint32_t slices=(groups+65534)/65535;
    int ok = q36_vk_run_unlocked(name,kernel, bindings, params, 32,
        groups>65535 ? 65535 : groups,rows>1 ? rows : slices,rows>1 ? slices : 1);
    pthread_mutex_unlock(&q36_vk_mu);
    return ok;
}

int q36_gpu_qwen4_op(q36_gpu_tensor *const tensors[6], const uint32_t params[8], uint32_t groups) {
    return q36_gpu_qwen4_op_rows(tensors,params,groups,1,false);
}

int q36_gpu_qwen4_native(void) {
    return q36_vk.bc250 && q36_vk.have_int_dot && q36_vk.have_storage8 && q36_vk.have_storage16 &&
        q36_vk.subgroup_shuffle && q36_vk.subgroup_clustered;
}

int q36_gpu_qwen4_quantize(q36_gpu_tensor *out, const q36_gpu_tensor *x, uint32_t width, uint32_t tokens) {
    if (!width || width>16384 || width%256 || !tokens || tokens > Q36_GPU_QWEN4_BATCH_MAX || !q36_gpu_tensor_range_ok(out,(uint64_t)(tokens-1)*65536,width/256*296) ||
        !q36_gpu_tensor_range_ok(x,(uint64_t)(tokens-1)*65536,width*4)) return 0;
    pthread_mutex_lock(&q36_vk_mu);
    const q36_gpu_tensor *b[2] = {x,out};
    uint32_t p[3] = {width,width/256,tokens};
    int ok = q36_vk_run_unlocked("flash_quantize",&q36_vk.flash_quantize,b,p,12,width/256,tokens,1);
    pthread_mutex_unlock(&q36_vk_mu);
    return ok;
}

typedef struct {
    int fd;
    uint64_t offset, bytes;
    uint8_t *dst;
    bool ok[64];
} q36_vk_stream_read_ctx;

static void q36_vk_stream_read_rows(void *opaque, uint64_t begin, uint64_t end) {
    q36_vk_stream_read_ctx *c = opaque;
    for (uint64_t i = begin; i < end; i++) {
        uint64_t start = i * (128u << 10), bytes = c->bytes - start, done = 0;
        if (bytes > (128u << 10)) bytes = 128u << 10;
        while (done < bytes) {
            ssize_t n = pread(c->fd,c->dst+start+done,bytes-done,c->offset+start+done);
            if (n < 0 && errno == EINTR) continue;
            if (n <= 0) break;
            done += n;
        }
        c->ok[i] = done == bytes;
    }
}

static int q36_vk_qwen4_q8_shape(uint32_t type,uint32_t width) {
    if (type!=8 || !q36_vk.ink_tiled || !q36_vk.subgroup_shuffle || q36_vk.subgroup_size!=64) return -1;
    for (unsigned i=0;i<5;i++)
        if (width==32*q36_vk.qwen4_q8_decode[i].tokens) return i;
    return -1;
}

bool q36_gpu_qwen4_q8_pack_supported(unsigned width) {
    return q36_vk_qwen4_q8_shape(8,width)>=0 && q36_vk_env_default_on("Q36_VK_FLASH_Q8_DOT");
}

/* Shapes shared by the resident GGUF loader and K-quant dispatch. */
int q36_gpu_qwen4_k_shape(unsigned type,unsigned width) {
    if (!q36_vk.ink_tiled || q36_vk.subgroup_size!=64) return -1;
    if (type==12 && width==256) return 0;
    if (type==12 && width==2048) return 1;
    if (type==13 && width==2048) return 2;
    if (type==14 && width==2048) return 3;
    if (type==14 && width==4096) return 4;
    return -1;
}

static int q36_vk_qwen4_expert_panel(const q36_gpu_tensor *out,const q36_gpu_tensor *in,
        const q36_gpu_tensor *schedule,unsigned blocks,unsigned tiles,unsigned paths,bool routed) {
    const q36_gpu_tensor *b[3]={in,schedule,out};
    uint32_t p[3]={blocks,routed,paths};
    return q36_vk_run_unlocked("qwen4_expert_pack",&q36_vk.qwen4_expert_pack,b,p,sizeof(p),blocks,tiles,1);
}

static unsigned q36_vk_qwen4_expert_paths(unsigned tokens) {
    return tokens>=384 ? 16 : tokens>=96 ? 8 : 4;
}

static int q36_vk_qwen4_raw_expert_shape(unsigned type,unsigned width) {
    if (type==23 && width==2048) return 0;
    if (width==512 && (type==13 || type==14)) return type-12;
    return -1;
}

static unsigned q36_vk_qwen4_iq_format(unsigned type) {
    return type==21 ? 4 : type==22 ? 3 : type-16;
}

static int q36_vk_qwen4_packed_expert(const q36_gpu_tensor *w,const q36_gpu_tensor *x,
        const q36_gpu_tensor *out,const q36_gpu_tensor *ids,unsigned type,unsigned width,
        unsigned rows,unsigned stride,unsigned route,unsigned tokens,unsigned tiles) {
    const q36_gpu_tensor *tables=type==21 ? q36_vk_iq_tables_unlocked() : q36_vk_ink_tables_unlocked();
    const q36_gpu_tensor *b[5]={w,x,out,tables,ids};
    unsigned paths=tiles ? q36_vk_qwen4_expert_paths(tokens) : 0;
    uint32_t p[4]={paths ? paths : width,rows,stride,route};
    unsigned fmt=q36_vk_qwen4_iq_format(type);
    q36_vk_kernel *kernel=tiles ? &q36_vk.qwen4_iq_tile[width==512][fmt][paths<16 ? paths/4 : 0] :
                                 &q36_vk.qwen4_iq[width==512][fmt];
    return b[3] && q36_vk_run_unlocked(tiles ? "qwen4_expert_tile" : "qwen4_packed_expert",kernel,
                                       b,p,16,rows/(tiles ? 16 : 8),tiles ? tiles : route ? 8 : 1,tiles ? 1 : tokens);
}

static int q36_vk_flash_matvec(q36_gpu_tensor *out, const q36_gpu_tensor *x,
    int fd, uint64_t offset, uint32_t type, uint32_t width,
    uint32_t rows, uint32_t row_bytes, const q36_gpu_tensor *resident, uint64_t resident_offset,
    const q36_gpu_tensor *prepared_q8, bool qwen4, bool hc_residual) {
    /* Alternate halves of one slab. File reads fill one half while the GPU
     * consumes the other; its last submission must finish before reuse. */
    const uint64_t slab_bytes = 16u << 20;
    const uint64_t bank_bytes = slab_bytes/2;
    if (!width || !rows || !row_bytes || row_bytes > bank_bytes || type >= 43) return 0;
    if (!resident && !q36_vk.stream_weight) {
        pthread_mutex_lock(&q36_vk_mu);
        q36_vk.stream_weight = q36_vk_tensor_alloc_kind_unlocked(slab_bytes,true,false);
        pthread_mutex_unlock(&q36_vk_mu);
    }
    if (!q36_vk.stream_input) q36_vk.stream_input = q36_gpu_tensor_alloc_uninitialized(131072);
    if ((!resident && !q36_vk.stream_weight) || !q36_vk.stream_input || width > 16384) return 0;
    if (resident && !q36_gpu_tensor_range_ok(resident,resident_offset,(uint64_t)rows*row_bytes)) return 0;
    uint32_t row_align = q36_vk.props.limits.minStorageBufferOffsetAlignment/4;
    if (row_align < 4) row_align = 4;
    bool interleaved=qwen4 && resident && resident->interleaved_rows;
    if (interleaved && row_align<8) row_align=8;
    bool native_head = type == Q36_VK_TENSOR_Q6_K && rows >= 65536 && width % 256 == 0 &&
        q36_vk.bc250 && q36_vk.have_int_dot && q36_vk.have_storage16 &&
        row_bytes <= bank_bytes/row_align && q36_vk_env_default_on("Q36_VK_FLASH_NATIVE_HEAD");
    bool native_iq = (type == 16 || type == 17 || (type == 18 && rows%4 == 0) ||
        type == 21 || type == 22 || (type == 23 && rows%2 == 0)) &&
        width%256 == 0 && q36_vk.bc250 && q36_vk.have_int_dot && q36_vk.have_storage8 &&
        q36_vk.have_storage16 && row_bytes <= bank_bytes/row_align &&
        q36_vk_env_default_on("Q36_VK_FLASH_IQ_DECODE");
    bool native_k = native_head || (type >= 10 && type <= 14 && width%256 == 0 &&
        q36_vk.bc250 && q36_vk.have_int_dot && q36_vk.have_storage16 &&
        row_bytes <= bank_bytes/row_align && (interleaved || q36_vk_env_default_on("Q36_VK_FLASH_K_DECODE")));
    bool packed_k = native_k || native_iq;
    bool q2 = type == 42 && width % 64 == 0 && width <= 1024 && q36_vk.have_int_dot &&
              q36_vk_env_default_on("Q36_VK_FLASH_Q2");
    int q8_shape=qwen4 ? q36_vk_qwen4_q8_shape(type,width) : -1;
    bool q8_tile=q8_shape>=0;
    int k_shape=qwen4 && native_k ? q36_gpu_qwen4_k_shape(type,width) : -1;
    int exact_expert=qwen4 && packed_k && !interleaved && q36_vk.ink_tiled && q36_vk.subgroup_size==64 ?
        q36_vk_qwen4_raw_expert_shape(type,width) : -1;
    uint32_t resident_rows=65535u;
    if (interleaved && k_shape==2 && !(rows%16) && q36_vk.qwen4_k_pair_i16[2].path &&
        rows/16<=q36_vk.props.limits.maxComputeWorkGroupCount[0] &&
        (uint64_t)rows*row_bytes<=q36_vk.props.limits.maxStorageBufferRange)
        resident_rows=rows;
    bool q8_dot = (type == 8 || type == 20) && width % 32 == 0 && (width <= 3072 || q8_tile) &&
                  q36_vk.have_int_dot && q36_vk_env_default_on("Q36_VK_FLASH_Q8_DOT");
    /* A second int8 block recovers the rounding residual in the HC projections. */
    bool packed_residual=q8_dot && q8_tile && resident && hc_residual;
    q36_gpu_tensor *round[6] = {q36_vk.stream_input, (q36_gpu_tensor *)x};
    uint32_t params[8] = {20, width, 0, 0, 0, 0, type, q8_dot && q8_tile ? 2u : (q2 || q8_dot) ? 1u : 0u};
    uint32_t block = params[7]!=2 && (type == 42 || type == 20 || type == 8) ? 32 : 256;
    const q36_gpu_tensor *input = type == 0 ? x : packed_k && prepared_q8 ? prepared_q8 : q36_vk.stream_input;
    if (packed_k && prepared_q8) {
        if (!q36_gpu_tensor_range_ok(input,0,(uint64_t)(width/256)*296)) return 0;
    } else if (packed_residual) {
        const q36_gpu_tensor *b[2]={x,q36_vk.stream_input};
        uint32_t q[3]={width,width/32,1};
        pthread_mutex_lock(&q36_vk_mu);
        int ok=q36_vk_run_unlocked("hc_residual_quant",&q36_vk.q8_residual_quant,b,q,12,q[1],1,1);
        pthread_mutex_unlock(&q36_vk_mu);
        if (!ok) return 0;
    } else if (packed_k) {
        if (!q36_gpu_quantize_q8_k_tensor(q36_vk.stream_input,x,width,1)) return 0;
    } else if (type != 0 && !q36_gpu_qwen4_op_rows(round,params,(width+block-1)/block,1,qwen4)) return 0;
    for (uint32_t first = 0; first < rows;) {
        pthread_mutex_lock(&q36_vk_mu);
        uint64_t align = q36_vk.props.limits.minStorageBufferOffsetAlignment;
        if (align < 4) align = 4;
        uint64_t start = resident ? 0 : q36_round_up_u64(q36_vk.stream_weight_used,align);
        uint32_t min_rows = packed_k ? (rows-first < row_align ? rows-first : row_align) : 1;
        if (!resident && start + (uint64_t)min_rows*row_bytes > bank_bytes) {
            if (!q36_vk_submit_eager_unlocked(true)) {
                pthread_mutex_unlock(&q36_vk_mu);
                return 0;
            }
            q36_vk.stream_bank ^= 1u;
            uint64_t seq = q36_vk.stream_bank_seq[q36_vk.stream_bank];
            for (uint32_t i = 0; i < Q36_VK_CB_RING && seq > q36_vk_completed_seq; i++) {
                if (q36_vk_ring[i].pending && q36_vk_ring[i].seq == seq &&
                    !q36_vk_slot_wait_unlocked(&q36_vk_ring[i])) {
                    pthread_mutex_unlock(&q36_vk_mu);
                    return 0;
                }
            }
            if (seq > q36_vk_completed_seq) { pthread_mutex_unlock(&q36_vk_mu); return 0; }
            q36_vk_retired_sweep_unlocked();
            start = 0;
        }
        uint32_t count = resident ? resident_rows : (bank_bytes - start) / row_bytes;
        if (count > rows - first) count = rows - first;
        if ((packed_k || resident) && count < rows-first) count -= count % row_align;
        uint64_t bytes = (uint64_t)count * row_bytes;
        /* Earlier dispatches can still read the slab. This range has never
         * been submitted since the last wrap, so coherent host writes are safe. */
        if (!resident) {
            q36_vk_prof_scope io;
            q36_vk_prof_scope_begin(&io,"stream_read");
            q36_vk_stream_read_ctx io_ctx = {.fd=fd,.offset=offset+(uint64_t)first*row_bytes,
                .bytes=bytes,.dst=q36_vk.stream_weight->data+q36_vk.stream_bank*bank_bytes+start};
            uint64_t parts = (bytes + (128u << 10) - 1) / (128u << 10);
            q36_gpu_parallel_for_rows(parts,2,q36_vk_stream_read_rows,&io_ctx);
            q36_vk_prof_scope_end(&io);
            for (uint64_t i = 0; i < parts; i++) if (!io_ctx.ok[i]) {
                pthread_mutex_unlock(&q36_vk_mu);
                return 0;
            }
        }
        q36_gpu_tensor weights = {.owner=resident ? (q36_gpu_tensor *)resident : q36_vk.stream_weight,
            .offset=resident ? resident_offset+(uint64_t)first*row_bytes : q36_vk.stream_bank*bank_bytes+start,
            .bytes=bytes};
        const q36_gpu_tensor *bindings[4] = {&weights, input, out, q36_vk_iq_tables_unlocked()};
        uint32_t push[5] = {width, count, row_bytes, type, first};
        if (q2 && q36_vk_env_default_on("Q36_VK_FLASH_Q2_PACKED")) push[3]=1;
        bool bf16 = type == 30 && width % 32 == 0 && q36_vk.subgroup_shuffle &&
                    (q36_vk.subgroup_size == 32 || q36_vk.subgroup_size == 64) &&
                    q36_vk_env_default_on("Q36_VK_FLASH_BF16");
        uint32_t split_rows=16;
        const char *split_env=getenv("Q36_VK_FLASH_BF16_SPLIT_ROWS");
        if (split_env) split_rows=(uint32_t)atoi(split_env);
        bool split = bf16 && width >= 4096 && width % 1024 == 0 && rows <= split_rows &&
                     q36_round_up_u64((uint64_t)width*4,align) + (uint64_t)rows*128 <= 131072 &&
                     q36_vk_env_default_on("Q36_VK_FLASH_BF16_SPLIT");
        bool wide = bf16 && !split && width >= 4096 && width % 64 == 0 && q36_vk.subgroup_size == 64 &&
                    q36_vk_env_default_on("Q36_VK_FLASH_BF16_WIDE");
        if (bf16) {
            bool unroll=q36_vk_env_default_on("Q36_VK_FLASH_BF16_UNROLL");
            push[3]=split ? 128 : wide && width%512==0 && unroll ? 80 : wide ? 64 : unroll ? 48 : 32;
        }
        int ok;
        if (interleaved && type>=16) {
            q36_gpu_tensor y={.owner=out,.offset=(uint64_t)first*4,.bytes=(uint64_t)count*4};
            ok=count%8==0 && q36_vk_qwen4_packed_expert(&weights,input,&y,input,type,width,count,row_bytes,0,1,0);
        } else if ((k_shape>=0 || exact_expert>=0) && count%8==0) {
            q36_gpu_tensor y={.owner=out,.offset=(uint64_t)first*4,.bytes=(uint64_t)count*4};
            const q36_gpu_tensor *tables=type==23 ? q36_vk_ink_tables_unlocked() : input;
            const q36_gpu_tensor *b[5]={&weights,input,&y,tables,input};
            uint32_t p[4]={width,count,row_bytes,0};
            q36_vk_kernel *kernel=exact_expert>=0 ? &q36_vk.qwen4_expert_raw[exact_expert] :
                &q36_vk.qwen4_k[interleaved][k_shape];
            unsigned group_rows=interleaved ? 16 : 8;
            if (interleaved && k_shape>=0 && k_shape<3 && count%16==0 && q36_vk.qwen4_k_pair_i16[k_shape].path) {
                kernel=&q36_vk.qwen4_k_pair_i16[k_shape];
                if (type==12) group_rows=8;
            }
            ok=tables && q36_vk_run_unlocked("qwen4_k_decode",kernel,b,p,16,(count+group_rows-1)/group_rows,1,1);
        } else if (q8_dot && q8_tile) {
            uint32_t p[4]={width,count,row_bytes,count};
            q36_gpu_tensor y={.owner=out,.offset=(uint64_t)first*4,.bytes=(uint64_t)count*4};
            const q36_gpu_tensor *b[3]={&weights,input,&y};
            /* Eight lanes per row hide memory latency only with enough output rows. */
            bool direct=resident && !packed_residual && width<=4096 && rows>=2048;
            if (direct && !resident_offset && width==2048 && rows<=131072 && resident->bytes/row_bytes>=196608)
                direct=q36_vk_env_default_on("Q36_VK_QWEN4_SHORTLIST");
            q36_vk_kernel *kernel=resident && resident->qwen4_q8_packed ?
                &q36_vk.qwen4_q8_packed_decode[q8_shape] : &q36_vk.qwen4_q8_decode[q8_shape];
            if (packed_residual) kernel=&q36_vk.qwen4_hc_q8_decode[width==8192];
            ok=direct ? q36_vk_run_unlocked("qwen4_q8_direct",&q36_vk.qwen4_q8_direct[resident->qwen4_q8_packed][0],b,p,16,(count+7)/8,1,1) :
                q36_vk_run_unlocked("qwen4_q8",kernel,b,p,16,count,1,1);
        } else if (q8_dot) {
            bool tiled=q36_vk.bc250 && width==640 && count%16==0 && q36_vk_env_default_on("Q36_VK_FLASH_Q8_TILED");
            ok = q36_vk_run_unlocked(type == 20 ? "stream_iq4_nl" : "stream_q8_0",
                tiled ? &q36_vk.stream_q8_tile[type == 8 ? 1 : 0] : &q36_vk.stream_q8_dot[type == 8 ? 1 : 0],
                bindings,push,20,tiled ? count/16 : (count+1)/2,1,1);
        } else if (q2) {
            ok=q36_vk_run_unlocked("stream_q2_0",&q36_vk.stream_q2_0,bindings,push,20,(count+3)/4,1,1);
        } else if (qwen4 && native_iq && q36_vk.ink_tiled && count%8==0 &&
                   (width==2048 || width==512) && type!=Q36_VK_TENSOR_IQ4_XS) {
            unsigned fmt=q36_vk_qwen4_iq_format(type);
            q36_gpu_tensor y={.owner=out,.offset=(uint64_t)first*4,.bytes=(uint64_t)count*4};
            const q36_gpu_tensor *b[5]={&weights,input,&y,bindings[3],input};
            uint32_t p[4]={width,count,row_bytes,0};
            ok=bindings[3] && q36_vk_run_unlocked("qwen4_raw_expert",&q36_vk.qwen4_iq_raw[width==512][fmt],
                                                b,p,16,count/8,1,1);
        } else if (packed_k) {
            /* Reuse the packed activation and existing decode kernels. Align
             * chunk boundaries so output views meet descriptor alignment. */
            q36_gpu_tensor output = {.owner=out,.offset=(uint64_t)first*4,.bytes=(uint64_t)count*4};
            const q36_gpu_tensor *dense[4] = {&weights,input,&output,bindings[3]};
            if (type == 23) {
                struct { uint32_t rows, blocks, stride; float scale; } p = {count,width/256,row_bytes,1.0f};
                ok = q36_vk_run_unlocked("stream_iq4_xs",&q36_vk.dense_iq4_xs_decode_r2,dense,&p,sizeof(p),(count+1)/2,1,1);
            } else if (type == 21) {
                struct { uint32_t rows, blocks, stride; float scale; } p = {count,width/256,row_bytes,1.0f};
                ok = bindings[3] && q36_vk_run_unlocked("stream_iq3_s",&q36_vk.dense_iq3_s_decode,
                    dense,&p,sizeof(p),(count+4)/5,1,1);
            } else if (type == 18) {
                struct { uint32_t rows, blocks, stride; float scale; } p = {count,width/256,row_bytes,1.0f};
                ok = bindings[3] && q36_vk_run_unlocked("stream_iq3_xxs",&q36_vk.dense_iq3_xxs_decode_r4,
                    dense,&p,sizeof(p),count/4,1,1);
            } else if (native_iq) {
                struct { uint32_t rows, blocks, stride, type; float scale; } p = {count,width/256,row_bytes,type,1.0f};
                q36_vk_kernel *kernel = type == 22 ? &q36_vk.dense_iq2_s_decode : &q36_vk.dense_extra_decode;
                const char *name = type == 22 ? "stream_iq2_s" : type == 17 ? "stream_iq2_xs" : "stream_iq2_xxs";
                ok = bindings[3] && q36_vk_run_unlocked(name,
                    kernel,dense,&p,sizeof(p),(count+3)/4,1,1);
            } else {
                struct { uint32_t width, rows, tokens, blocks, stride, type; float scale; }
                    p = {width,count,1,width/256,row_bytes,type,1.0f};
                q36_vk_kernel *kernel = &q36_vk.dense_kquant_decode;
                uint32_t tile = 4;
                const char *name = "stream_kquant";
                if (type == 14 && count%2 == 0) { kernel=&q36_vk.dense_kquant_decode_r2; tile=2; }
                else if (type == 12 && count%4 == 0) kernel = &q36_vk.dense_q4k_decode;
                else if (type == 13 && count%4 == 0) kernel = &q36_vk.dense_q5k_decode;
                else if (type == 11 && count%4 == 0) { kernel = &q36_vk.dense_q3k_decode; tile = 2; }
                else if (type == 10) kernel = &q36_vk.dense_q2k_decode;
                ok = q36_vk_run_unlocked(name,kernel,dense,&p,sizeof(p),(count+tile-1)/tile,1,1);
            }
        } else if (split) {
            /* Tiny HC projections otherwise occupy only two waves. Split the
             * columns into 32 independent tiles, using the unused input tail. */
            uint64_t scratch_offset = q36_round_up_u64((uint64_t)width*4,align);
            q36_gpu_tensor scratch = {.owner=q36_vk.stream_input,.offset=scratch_offset,.bytes=(uint64_t)count*32*4};
            const q36_gpu_tensor *tiles[3] = {&weights,input,&scratch};
            ok = q36_gpu_tensor_range_ok(q36_vk.stream_input,scratch_offset,scratch.bytes) &&
                q36_vk_run_unlocked("stream_bf16_split",&q36_vk.stream_bf16_split,tiles,push,20,(count+1)/2,32,1);
            if (ok) {
                uint32_t reduce[8] = {21,count,0,first};
                const q36_gpu_tensor *sum[6] = {out,&scratch,out,out,out,out};
                q36_vk_kernel *kernel=q36_vk_qwen4_kernel(21);
                kernel->write_mask=1;
                ok = q36_vk_run_unlocked("stream_bf16_reduce",kernel,sum,reduce,32,count,1,1);
            }
        } else {
            uint32_t tile=bf16 && !wide && width==320 && rows>=1024 ? 4 : 2;
            const char *setting=getenv("Q36_VK_FLASH_BF16_ROWS");
            if (bf16 && !wide && rows>=128 && setting) tile=atoi(setting)==4 ? 4 : 2;
            q36_vk_kernel *kernel=bf16 ? (tile==2 ? &q36_vk.stream_bf16 : &q36_vk.flash_bf16_rows) : &q36_vk.stream_matvec[type];
            bool pair=q36_vk.bc250 && wide && push[3]==80 && count%2==0 && count>=128 &&
                q36_vk_env_default_on("Q36_VK_FLASH_BF16_PAIR");
            if (pair) { kernel=&q36_vk.flash_bf16_pair; tile=2; }
            ok=bindings[3] && q36_vk_run_unlocked(bf16 ? "stream_bf16" : "stream_matvec",
                kernel,bindings,push,20,bf16 && (!wide || pair) ? (count+tile-1)/tile : count,1,1);
        }
        if (!resident) {
            q36_vk.stream_weight_used = start + bytes;
            q36_vk.stream_bank_seq[q36_vk.stream_bank] = q36_vk.stream_weight->last_use_seq;
        }
        pthread_mutex_unlock(&q36_vk_mu);
        if (!ok) return 0;
        first += count;
    }
    return 1;
}


int q36_gpu_stream_slot_matvec(q36_gpu_tensor *out, const q36_gpu_tensor *x,
        uint32_t slot, unsigned part, uint32_t type, uint32_t width, uint32_t rows,
        uint32_t row_bytes, const q36_gpu_tensor *prepared_q8) {
    if (slot>=q36_vk_stream.cap || part>=3 || !q36_vk_stream.chunks) return 0;
    const q36_gpu_tensor *bank=q36_vk_stream.chunks[slot/Q36_VK_STREAM_CHUNK_SLOTS];
    uint64_t offset=q36_vk_stream_chunk_offset(slot,part);
    return bank && q36_vk_flash_matvec(out,x,-1,0,type,width,rows,row_bytes,bank,offset,prepared_q8,true,false);
}

int q36_gpu_stream_matvec(q36_gpu_tensor *out, const q36_gpu_tensor *x,
    int fd, uint64_t offset, uint32_t type, uint32_t width,
    uint32_t rows, uint32_t row_bytes) {
    return q36_vk_flash_matvec(out,x,fd,offset,type,width,rows,row_bytes,NULL,0,NULL,false,false);
}

static q36_gpu_tensor *q36_vk_cached_range(const void *map, uint64_t size,
    uint64_t offset, uint64_t bytes) {
    const void *source = q36_gpu_weight_bytes(map,size,offset,bytes);
    q36_gpu_tensor *tensor = NULL;
    if (!source) return NULL;
    pthread_mutex_lock(&q36_vk_mu);
    q36_vk_weight *w=q36_vk_weight_find_unlocked(source,bytes);
    if (w) tensor=w->tensor;
    pthread_mutex_unlock(&q36_vk_mu);
    return tensor;
}

/* Router weights may be stored as F32 in GGUF with exactly BF16 precision.
 * Both layouts consume the same unrounded activation and use the F32 sum. */
static int q36_vk_qwen4_projection(q36_gpu_tensor *out, const q36_gpu_tensor *x,
        q36_gpu_tensor *weights, uint64_t bytes, uint64_t offset, uint32_t rows,
        uint32_t tokens, uint32_t out_stride,bool qwen4,bool bf16) {
    bool compact=weights->bytes==bytes/2;
    uint32_t row_bytes=compact || bf16 ? 4096 : 8192;
    if (compact) offset/=2;
    uint64_t len=(uint64_t)rows*row_bytes;
    if (!q36_gpu_tensor_range_ok(weights,offset,len)) return 0;
    uint32_t format=compact ? 41u : 0u;
    if (weights->interleaved_rows) {
        if (offset%row_bytes) return 0;
        format=42u+((uint32_t)(offset/row_bytes)<<8);
        offset=0;
        len=weights->bytes;
    }
    q36_gpu_tensor w={.owner=weights,.offset=offset,.bytes=len};
    const q36_gpu_tensor *buf[3]={&w,x,out};
    uint32_t nt=tokens%8==0 ? 8 : tokens%4==0 ? 4 : tokens%2==0 ? 2 : 1;
    uint32_t p[5]={2048,rows,row_bytes,format,out_stride/4};
    pthread_mutex_lock(&q36_vk_mu);
    q36_vk_kernel *kernel=(qwen4 || weights->interleaved_rows) && q36_vk.ink_tiled ? &q36_vk.qwen4_router_proj[bf16 ? 2 : weights->interleaved_rows][nt==8 ? 3 : nt==4 ? 2 : nt==2 ? 1 : 0] :
                                           &q36_vk.flash_bf16_batch[nt-1];
    int ok=q36_vk_run_unlocked(bf16 ? "qwen4_bf16_proj" : "qwen4_router_proj",kernel,
                               buf,p,sizeof(p),(rows+1)/2,tokens/nt,1);
    pthread_mutex_unlock(&q36_vk_mu);
    return ok;
}

/* A resident slice must never fall back to a demand upload. */
int q36_gpu_cached_matvec(q36_gpu_tensor *out, const q36_gpu_tensor *x,
    const void *map, uint64_t size, uint64_t offset, uint64_t bytes,
    uint64_t row_offset, uint32_t type, uint32_t width, uint32_t rows, uint32_t row_bytes,
    const q36_gpu_tensor *prepared_q8) {
    q36_gpu_tensor *weights = q36_vk_cached_range(map,size,offset,bytes);
    if (weights && width==2048 && q36_vk.bc250 && q36_vk.subgroup_shuffle &&
        (type==0 || (type==30 && weights->interleaved_rows)))
        return q36_vk_qwen4_projection(out,x,weights,bytes,row_offset,rows,1,rows*4,false,type==30);
    return weights && q36_vk_flash_matvec(out,x,-1,0,type,width,rows,row_bytes,weights,row_offset,prepared_q8,false,false);
}

/* Borrowed immutable weights: the model cache owns their lifetime. */
q36_gpu_tensor *q36_gpu_cached_tensor(const void *map, uint64_t size,
    uint64_t offset, uint64_t bytes) {
    return q36_vk_cached_range(map,size,offset,bytes);
}

int q36_gpu_inkling_op(q36_gpu_tensor *const tensors[6], const uint32_t p[8], unsigned kv_format) {
    unsigned op=p[0];
    if (op==35 && !q36_gpu_inkling_int16()) op=26;
    if (op>=Q36_VK_INK_OPS || kv_format>=Q36_GPU_INK_FORMATS) return 0;
    if (op>=31 && !q36_gpu_inkling_tiled(kv_format)) return 0;
    if (!(op>=31 || op==4 || op==5 || op==6 || op==8 || op==21 || op==22 || op==24 || op==25 || op==29 || op==30))
        kv_format=0;
    if (op==32 || op==43) kv_format=Q36_VK_INK_Q8_Q4; /* Both layouts share the softmax and merge. */
    if (op==35 || op==36 || op==40 || op==41) kv_format=0;
    const q36_gpu_tensor *b[6];
    for (int i=0;i<6;i++) b[i]=tensors[i] ? tensors[i] : tensors[0];
    pthread_mutex_lock(&q36_vk_mu);
    unsigned groups=p[7];
    static const char *names[]={"ink_rms","ink_mix_score","ink_mix","ink_conv","ink_clip","ink_store",
        "ink_score","ink_softmax","ink_value","ink_message_norm","ink_situ","ink_routed_conv","ink_control","ink_logits",
        "ink_route","ink_copy","ink_q8","ink_group","ink_messages","ink_gates","ink_expert_residual","ink_k_store","ink_v_store","ink_norm_mix_score","ink_value_decode","ink_score_decode","ink_expert_pack","ink_gates_bf16","ink_qkv_norm","ink_kv_store","ink_score_long","ink_score_tile","ink_softmax_tile","ink_value_tile","ink_score_decode_pair","ink_expert_pack_i16","ink_depth_mix","ink_verify_k_store","ink_verify_v_store","ink_verify_kv_store","ink_verify_conv","ink_verify_routed_conv","ink_flash_tile","ink_flash_merge"};
    unsigned z=p[6];
    if (op==3 || op==11 || op==40 || op==41) {
        unsigned channels=z>=8 ? 16 : z>=4 ? 32 : 128;
        groups=(groups+channels-1)/channels;
        z=1;
    }
    if (p[0]==17) z=1;
    if (op==26 || op==35) z=p[4];
    if (p[0]==6) z=(z+7)/8;
    if (op==30 || op==31) z=(z+15)/16;
    if (op==8 || op==33) z=(z+1)/2;
    bool situ_i16=op==10 && p[5];
    q36_vk_kernel *kernel=situ_i16 ? &q36_vk.inkling_situ_i16 : &q36_vk.tensor_ops[kv_format][op];
    int ok=q36_vk_run_unlocked(situ_i16 ? "ink_situ_i16" : names[op],kernel,b,p,32,
        groups<65535 ? groups : 65535,(groups+65534)/65535,z);
    pthread_mutex_unlock(&q36_vk_mu);
    return ok;
}

bool q36_gpu_inkling_flash_supported(unsigned kv_format) {
    return (kv_format==Q36_VK_INK_Q8_Q4 || kv_format==Q36_VK_INK_Q4_Q4) &&
           q36_gpu_inkling_tiled(kv_format) &&
           q36_vk.subgroup_size==64 && q36_vk_use_attn_fused();
}

int q36_gpu_dspark_supported(void) {
    return q36_vk.ink_tiled && q36_vk.subgroup_size==64;
}

int q36_gpu_plan_extra_weights(const uint64_t *sizes,unsigned count) {
    pthread_mutex_lock(&q36_vk_mu);
    int ok=q36_vk_arena_plan_unlocked(sizes,count);
    pthread_mutex_unlock(&q36_vk_mu);
    return ok;
}

bool q36_gpu_muse_aligned(void) {
    return q36_vk.bc250 && q36_vk.subgroup_size==64 &&
           q36_vk.subgroup_shuffle && q36_vk.subgroup_arithmetic;
}

int q36_gpu_muse_op(q36_gpu_tensor *out,q36_gpu_tensor *q,
        q36_gpu_tensor *k,q36_gpu_tensor *v,q36_gpu_tensor *gate,
        const uint32_t params[8],uint32_t gx,uint32_t gy,uint32_t gz) {
    const char *names[]={"muse_rope","muse_attn","muse_combine","muse_softcap"};
    if (params[0]>=4) return 0;
    bool aligned=params[0]==1 && (params[7]&1u);
    if (aligned && (!q36_gpu_muse_aligned() || gx!=32 || params[3]!=1 || params[4]!=2)) return 0;
    const q36_gpu_tensor *buf[]={out,q ? q : out,k ? k : out,v ? v : out,gate ? gate : out};
    pthread_mutex_lock(&q36_vk_mu);
    q36_vk_kernel *kernel=&q36_vk.muse[params[0]==0];
    if (params[0]==1 && gx==32 && params[3]<3 && params[4]<3 &&
        q36_vk.subgroup_size==64 && q36_vk.subgroup_shuffle && q36_vk.subgroup_arithmetic) {
        /* A full GQA group shares the KV loads. For short decode, split
         * each group four ways to keep more compute units busy. */
        unsigned pairs=gy*gz;
        bool verify=q36_vk.bc250 && q36_vk_micro_batch && gy>=2 && gy<=4;
        bool split=pairs<24 || (aligned && ((gy==1 && gz<=33) || (verify && pairs<=36)));
        unsigned fmt=3*params[3]+params[4];
        bool window=params[2] && fmt==0 && (params[7]&Q36_GPU_MUSE_F16_WINDOW);
        /* More independent token/span pairs need fewer waves per tile.
         * The four-wave kernel specializes only Q8 keys and Q4 values. */
        if (q36_vk.bc250 && ((gy==1 && gz<=8) || (verify && pairs<=(fmt==5 ? 9u : 6u))))
            kernel=&q36_vk.muse_decode[window ? 10 : aligned ? 9 : fmt];
        else if (verify && fmt==5 && pairs<=16)
            kernel=&q36_vk.muse_verify[aligned];
        else {
            bool affine=(params[7]&Q36_GPU_MUSE_AFFINE)!=0;
            unsigned layout=window ? 22u+split : affine ? 20u+split : aligned ? 18u+split : 9u*split+fmt;
            kernel=&q36_vk.muse_gqa[layout];
        }
        gx=split ? 8 : 2;
    }
    int ok=q36_vk_run_unlocked(names[params[0]],kernel,buf,params,32,gx,gy,gz);
    pthread_mutex_unlock(&q36_vk_mu);
    return ok;
}

int q36_gpu_dflash_op(q36_gpu_tensor *out,const q36_gpu_tensor *b,
        const q36_gpu_tensor *c,const q36_gpu_tensor *d,const uint32_t p[8],
        unsigned gx,unsigned gy,unsigned gz) {
    const char *names[]={"df_tap","df_rope","df_store","df_attn","df_merge","df_conv","df_project","df_selector"};
    if (!p || p[0]>=sizeof(names)/sizeof(*names) || !out || !b || !gx || !gy || !gz ||
        (!c && p[0]!=0 && p[0]!=4) || (!d && (p[0]==2 || p[0]==5))) return 0;
    unsigned i=p[0]!=6 || p[6]>2 ? 2 : p[6]==2;
    const q36_gpu_tensor *buf[]={out,b,c ? c : out,d ? d : out};
    pthread_mutex_lock(&q36_vk_mu);
    int ok=q36_vk_run_unlocked(names[p[0]],&q36_vk.dflash[i],buf,p,32,gx,gy,gz);
    pthread_mutex_unlock(&q36_vk_mu);
    return ok;
}

int q36_gpu_dspark_op(unsigned op,q36_gpu_tensor *out,const q36_gpu_tensor *b,
        const q36_gpu_tensor *c,const q36_gpu_tensor *d,unsigned n,unsigned k,
        unsigned pos,unsigned cap,unsigned window,unsigned nt,unsigned gx,unsigned gy,unsigned gz) {
    const q36_gpu_tensor *buf[]={out,b ? b : out,c ? c : out,d ? d : out};
    uint32_t p[]={op,n,k,pos,cap,window,nt,0};
    pthread_mutex_lock(&q36_vk_mu);
    int ok=q36_vk_run_unlocked("ink_dspark",&q36_vk.dspark,buf,p,sizeof(p),gx,gy,gz);
    pthread_mutex_unlock(&q36_vk_mu);
    return ok;
}

int q36_gpu_inkling_draft_vocab(q36_gpu_tensor *out,const q36_gpu_tensor *x,
        const q36_gpu_tensor *weights,const q36_gpu_tensor *ids,
        unsigned type,unsigned width,unsigned stride,unsigned rows,unsigned tokens) {
    if (type<Q36_VK_TENSOR_Q4_K || type>Q36_VK_TENSOR_Q6_K ||
        !width || width%Q36_VK_QK_K || !rows || rows%4 || rows>stride ||
        tokens<1 || tokens>7 || !weights ||
        !q36_gpu_tensor_range_ok(ids,0,4ull*rows) ||
        !q36_gpu_tensor_range_ok(out,0,4ull*((uint64_t)(tokens-1)*stride+rows))) return 0;
    unsigned blocks=width/Q36_VK_QK_K, row_bytes=blocks*q36_vk_kquant_row_bytes(type);
    struct { uint32_t width,rows,nt,blocks,row_bytes,type; float scale; } p={width,stride,tokens,blocks,row_bytes,type,1};
    const q36_gpu_tensor *buf[]={weights,x,out,ids};
    pthread_mutex_lock(&q36_vk_mu);
    int ok=q36_vk_run_unlocked("ink_draft_vocab",&q36_vk.inkling_draft_vocab[type-Q36_VK_TENSOR_Q4_K][tokens-1],
                               buf,&p,sizeof(p),rows/4,1,1);
    pthread_mutex_unlock(&q36_vk_mu);
    return ok;
}
int q36_gpu_inkling_verify_matmul(q36_gpu_tensor *out,const q36_gpu_tensor *x,
        const q36_gpu_tensor *w,unsigned type,unsigned width,unsigned rows,unsigned tokens) {
    if (!w || tokens<2 || tokens>8) return 0;
    const q36_gpu_tensor *buf[]={w,x,out};
    if (type==Q36_VK_TENSOR_Q8_0) {
        if (rows%8 || width%32) return 0;
        uint32_t p[]={width,rows,0,0};
        pthread_mutex_lock(&q36_vk_mu);
        int ok=q36_vk_run_unlocked("ink_verify_q8",&q36_vk.inkling_q8_verify[tokens-2],
                                   buf,p,sizeof(p),rows/8,1,1);
        pthread_mutex_unlock(&q36_vk_mu);
        return ok;
    }
    if (type<12 || type>14 || rows%4 || width%256) return 0;
    unsigned blocks=width/256, stride=blocks*(type==12 ? 144 : type==13 ? 176 : 210);
    struct { uint32_t width,rows,nt,blocks,stride,type; float scale; } p={width,rows,tokens,blocks,stride,type,1};
    pthread_mutex_lock(&q36_vk_mu);
    int ok=q36_vk_run_unlocked("ink_verify_dense",&q36_vk.dense_kquant_verify[type-10][tokens-2],
                               buf,&p,sizeof(p),rows/4,1,1);
    pthread_mutex_unlock(&q36_vk_mu);
    return ok;
}

int q36_gpu_inkling_matvec(q36_gpu_tensor *out, const q36_gpu_tensor *x,
        q36_gpu_tensor *weights, q36_gpu_tensor *routes, uint32_t type, uint32_t width,
        uint32_t rows, uint32_t stride, uint32_t mode, uint32_t tokens, bool verify, bool exact_k) {
    if (type>=Q36_VK_INK_MAT_TYPES || type==41) return 0;
    bool paired=(mode&16)!=0;
    mode&=15;
    uint32_t p[4]={width,rows,stride,mode};
    pthread_mutex_lock(&q36_vk_mu);
    bool iq13=type==Q36_VK_TENSOR_IQ1_S || type==Q36_VK_TENSOR_IQ3_S;
    q36_gpu_tensor *tables=iq13 ? q36_vk_iq_tables_unlocked() : q36_vk_ink_tables_unlocked();
    const q36_gpu_tensor *b[5]={weights,x,out,tables,routes ? routes : x};
    const char *name=q36_vk_prof_matmul_shape(type,tokens,width,rows,"inkling_matvec",mode);
    bool serial=verify && (mode || ((type==0 || type==30) && width>=1024 && rows<=128));
    bool k=type==12 || type==13 || type==14 || type==Q36_VK_TENSOR_IQ4_XS;
    bool packed_k=exact_k && k && rows%8==0 && q36_vk.have_int_dot;
    /* Share packed weights across short verifier blocks without padding dot products. */
    bool short_k_verify=verify && !mode && packed_k && !paired && tokens>=2 && tokens<=4;
    bool wide=rows%16==0 && (type==8 || type==20 || type==40 || type==16 || type==17 || type==18 || type==22 || iq13);
    bool tile=!serial && q36_vk.have_int_dot && (tokens>=4 || short_k_verify) && rows%8==0 &&
        (type==0 || type==30 || type==8 || (type==20 && width==1152 && wide) || type==40 || type==42 ||
         k || type==16 || type==17 || type==18 || type==22 || (iq13 && wide));
    unsigned wi=width==64 ? 0 : width==1152 ? 1 : width==2304 ? 2 : width==3072 ? 3 : 4;
    bool dense_q8=paired && !mode && q36_vk.ink_tiled && type==8 && rows%32==0 &&
                  tokens>=256 && tokens%16==0;
    bool paired16=dense_q8 || (paired && rows%24==0 && (mode ? tokens>=128 : tokens%16==0));
    bool nv_tile=paired && mode==2 && type==40 && width==1152 && rows%48==0 &&
                 tokens>=256 && q36_vk.inkling_nv_tile.path;
    bool iq_native=type==18 || type==21 || (exact_k && (type==16 || type==17 || type==19 || type==22));
    bool iq_i16=paired && mode==1 && iq_native && width==2304 && rows%32==0 &&
                 tokens>=256 && q36_gpu_inkling_int16();
    bool down_i16=paired && mode==2 && (type==20 || type==42);
    unsigned tile_rows=down_i16 || (iq_i16 && type==19) ? 16 : nv_tile ? 48 :
                       iq_i16 ? 32 : paired16 && !dense_q8 ? 24 : paired ? 32 : wide ? 16 : 8;
    unsigned paths=paired16 && !mode ? 16 : wide || type==20 || type==42 ? 8 : 4;
    if (!mode && k) {
        paths=short_k_verify ? tokens : (paired ? tokens%16==0 : type==14) ? 16 : 8;
        tile_rows=type==14 && packed_k && paired && rows%16==0 ? 16 : 8;
    }
    bool wide_float=exact_k && !verify && !mode && q36_vk.inkling_float_tile[0][wi].path && tokens>=128 &&
        ((type==30 && width==2304 && rows==384) || (type==0 &&
        ((width==64 && rows==2304) || (width==2304 && rows==128) || (width==4608 && rows==64))));
    if (wide_float) paths=width==64 ? 8 : 16;
    unsigned groups=tokens;
    if (tile) {
        p[3]=mode+16*paired+32*paired16+64*dense_q8+128*short_k_verify+(tokens<<8);
        groups=mode ? tokens+112 : (tokens+paths-1)/paths;
        if (mode && groups>8*tokens) groups=8*tokens;
        if (mode && paths==4) groups*=2;
    }
    bool narrow=type==0 || type==30;
    unsigned nr=narrow && width>=1024 &&
        (rows<=128 || (type==Q36_VK_TENSOR_BF16 && width==2304 && rows==384)) ? 2 : 8;
    /* The IQ4_XS layout needs the same K-quant reduction in prefill and decode
     * to keep subsequent activation quantizers on the same side of ties. */
    if (!exact_k && !mode && tokens==1 && type>=12 && type<=14 && rows%4==0 && q36_vk.bc250 &&
        q36_vk.have_int_dot && q36_vk.have_f16) {
        struct { uint32_t width,rows,tokens,blocks,stride,type; float scale; } k={width,rows,1,width/256,stride,type,1};
        q36_vk_kernel *kernel=type==12 ? &q36_vk.dense_q4k_decode : type==13 ?
            &q36_vk.dense_q5k_decode : &q36_vk.dense_kquant_decode_r2;
        int ok=q36_vk_run_unlocked(name,kernel,b,&k,sizeof(k),rows/(type==14 ? 2 : 4),1,1);
        pthread_mutex_unlock(&q36_vk_mu);
        return ok;
    }
    unsigned storage=type==0 && weights->bytes==(uint64_t)width*rows*2 ? 41 : type;
    q36_vk_kernel *kernel=tile ? &q36_vk.inkling_tile[storage][wi] : &q36_vk.inkling_matvec[storage][wi];
    if (wide_float) kernel=&q36_vk.inkling_float_tile[storage==0 ? 0 : storage==30 ? 1 : 2][wi];
    if (packed_k) {
        unsigned ki=type==23 ? 3 : type-12;
        kernel=tile ? &q36_vk.inkling_k_tile[ki][wi] : &q36_vk.inkling_k_matvec[ki][wi];
    }
    if (tile && paired && tokens>=256) {
        if (type==22 && width==2304 && q36_vk.inkling_iq2_tile.path)
            kernel=&q36_vk.inkling_iq2_tile;
        if (!packed_k && (type==12 || type==13) && q36_vk.inkling_min_tile[type-12][wi].path)
            kernel=&q36_vk.inkling_min_tile[type-12][wi];
    }
    if (nv_tile) kernel=&q36_vk.inkling_nv_tile;
    if (verify && tokens<=8 && rows%8==0 &&
        ((mode==1 && width==2304 && (type==18 || type==22)) || (mode==2 && width==1152 && type==40))) {
        q36_vk_kernel *expert=&q36_vk.inkling_expert_verify[type==18 ? 0 : type==22 ? 1 : 2];
        if (expert->path) kernel=expert;
    }
    if (iq_i16) kernel=&q36_vk.inkling_iq_tile_i16[type-16];
    if (down_i16) kernel=&q36_vk.inkling_down_i16[type==42];
    int ok=b[3] && q36_vk_run_unlocked(name,kernel,
        b,p,sizeof(p),tile ? 8*groups : (rows+nr-1)/nr,tile ? (rows+8*tile_rows-1)/(8*tile_rows) : mode ? 8 : 1,tile ? 1 : groups);
    pthread_mutex_unlock(&q36_vk_mu);
    return ok;
}

/* The packed down projection leaves four injection values after the
 * rank-256 input. Reuse Q scratch until the residual streams are mixed. */
int q36_gpu_qwen4_hc_up(q36_gpu_tensor *out,q36_gpu_tensor *inject,
        const q36_gpu_tensor *normalized,const q36_gpu_tensor *low,q36_gpu_tensor *packed,
        const void *map,uint64_t size,uint64_t up,uint32_t type,bool refine,uint32_t tokens) {
    bool q8=type==Q36_VK_TENSOR_Q8_0;
    if (!q8 && type!=Q36_VK_TENSOR_Q4_K) return 0;
    uint32_t stride=q8 ? 272 : 144, scratch=q8 ? 288 : refine ? 576 : 296;
    if (!tokens || tokens>Q36_GPU_QWEN4_BATCH_MAX) return 0;
    uint64_t last=(uint64_t)(tokens-1)*65536;
    if (!q36_vk.ink_tiled || !q36_vk.subgroup_arithmetic || !q36_vk.subgroup_shuffle || q36_vk.subgroup_size!=64 ||
        !q36_gpu_tensor_range_ok(low,last,(inject ? 260u : 256u)*4) ||
        !q36_gpu_tensor_range_ok(packed,last,scratch) || !q36_gpu_tensor_range_ok(normalized,last,8192*4) ||
        !q36_gpu_tensor_range_ok(out,last,2048*4) || (inject && !q36_gpu_tensor_range_ok(inject,last,16))) return 0;
    const q36_gpu_tensor *w=q36_vk_cached_range(map,size,up,8192*stride);
    if (!w || !(q8 ? w->qwen4_q8_packed : w->interleaved_rows)) return 0;
    const q36_gpu_tensor *quant[3]={low,packed,inject ? inject : out}, *mix[5]={w,packed,out,normalized,packed};
    uint32_t q[3]={256,1,inject!=NULL}, p[4]={256,8192,stride,0};
    /* Use the widest Q8 tile that divides the block, including partial replays. */
    unsigned tile=0;
    while (q8 && tile<3 && !(tokens&(1u<<tile))) tile++;
    pthread_mutex_lock(&q36_vk_mu);
    q36_vk_kernel *qk=q8 ? &q36_vk.qwen4_hc_q8_quant :
        refine ? &q36_vk.qwen4_hc_precise_quant : &q36_vk.qwen4_hc_quant;
    q36_vk_kernel *uk=q8 ? &q36_vk.qwen4_hc_q8_up[tile] :
        refine ? &q36_vk.qwen4_hc_precise_up : &q36_vk.qwen4_hc_up;
    int ok=q36_vk_run_unlocked("qwen4_hc_quant",qk,quant,q,12,1,tokens,1) &&
           q36_vk_run_unlocked("qwen4_hc_up",uk,mix,p,16,256,tokens>>tile,1);
    pthread_mutex_unlock(&q36_vk_mu);
    return ok;
}

int q36_gpu_qwen4_hc_batch_up(q36_gpu_tensor *out,const q36_gpu_tensor *x,
        const void *map,uint64_t size,uint64_t up,uint32_t tokens) {
    if (!q36_gpu_qwen4_native() || q36_vk.subgroup_size!=64 || !tokens ||
        tokens>Q36_GPU_QWEN4_BATCH_MAX ||
        !q36_gpu_tensor_range_ok(x,(uint64_t)(tokens-1)*65536,256*4) ||
        !q36_gpu_tensor_range_ok(out,(uint64_t)(tokens-1)*65536,8192*4)) return 0;
    const q36_gpu_tensor *w=q36_vk_cached_range(map,size,up,8192*144);
    if (!w || !w->interleaved_rows) return 0;
    pthread_mutex_lock(&q36_vk_mu);
    if (!q36_vk.flash_batch_input) q36_vk.flash_batch_input=q36_vk_tensor_alloc_kind_unlocked(2304u<<10,false,false);
    const q36_gpu_tensor *scratch=q36_vk.flash_batch_input;
    const q36_gpu_tensor *quant[]={x,scratch}, *project[]={w,scratch,out};
    uint32_t p[]={tokens,16384};
    int ok=q36_gpu_tensor_range_ok(scratch,0,576*tokens) &&
           q36_vk_run_unlocked("hc_batch_quant",&q36_vk.hc_batch_quant,quant,NULL,0,1,tokens,1) &&
           q36_vk_run_unlocked("hc_batch_projection",&q36_vk.hc_batch_projection,project,p,8,1024,(tokens+7)/8,1);
    pthread_mutex_unlock(&q36_vk_mu);
    return ok;
}

int q36_gpu_qwen4_hc_down(q36_gpu_tensor *out, q36_gpu_tensor *inject,
    const q36_gpu_tensor *x, const void *map, uint64_t size,
    uint64_t down_offset, uint64_t down_bytes, uint64_t inject_offset, uint64_t inject_bytes) {
    q36_gpu_tensor *down=q36_vk_cached_range(map,size,down_offset,down_bytes);
    q36_gpu_tensor *weight=q36_vk_cached_range(map,size,inject_offset,inject_bytes);
    if (!q36_gpu_qwen4_native() || !down || !weight || down_bytes!=320u*20480 || inject_bytes!=4u*20480 ||
        !q36_gpu_tensor_range_ok(out,0,320*4) || !q36_gpu_tensor_range_ok(inject,0,384*4) ||
        !q36_gpu_tensor_range_ok(x,0,10240*4)) return 0;
    pthread_mutex_lock(&q36_vk_mu);
    const q36_gpu_tensor *b[5]={down,x,out,weight,inject};
    uint32_t push[5]={10240,320,20480,80,0};
    bool pair=q36_vk.subgroup_size==64 && q36_vk_env_default_on("Q36_VK_FLASH_BF16_PAIR");
    int ok=q36_vk_run_unlocked("flash_hc_down",pair ? &q36_vk.flash_hc_down_pair : &q36_vk.flash_hc_down,
        b,push,20,pair ? 224 : 384,1,1);
    pthread_mutex_unlock(&q36_vk_mu);
    return ok;
}

int q36_gpu_cached_matmul(q36_gpu_tensor *out, const q36_gpu_tensor *x,
    const void *map, uint64_t size, uint64_t offset, uint64_t bytes,
    uint64_t row_offset, uint32_t type, uint32_t width, uint32_t rows,
    uint32_t row_bytes, uint32_t tokens, uint32_t out_stride, const q36_gpu_tensor *prepared_q8, uint32_t mode) {
    bool qwen4=(mode & Q36_GPU_MATMUL_QWEN4)!=0;
    bool wide_q8_pair=qwen4 && tokens==2 && width==2048 && rows<=262140 &&
        q36_vk_qwen4_q8_shape(type,width)>=0;
    bool wide_pair=wide_q8_pair || (qwen4 && tokens==2 && width==2048 && rows<=262140 && type>=12 && type<=14);
    if (!tokens || tokens > Q36_GPU_QWEN4_BATCH_MAX || type >= 43 || !width || width > 16384 || !rows ||
        (rows > 16384 && tokens!=1 && !wide_pair) ||
        !q36_gpu_tensor_range_ok(x,(uint64_t)(tokens-1)*65536,(uint64_t)width*4) ||
        !q36_gpu_tensor_range_ok(out,(uint64_t)(tokens-1)*out_stride,(uint64_t)rows*4)) return 0;
    if (type==30 && width==2048) {
        q36_gpu_tensor *w=q36_vk_cached_range(map,size,offset,bytes);
        if (w && w->interleaved_rows)
            return q36_vk_qwen4_projection(out,x,w,bytes,row_offset,rows,tokens,out_stride,qwen4,true);
    }
    bool hc_residual=(mode & Q36_GPU_MATMUL_HC_RESIDUAL) && type==8 &&
        ((width==256 && rows==8192) || (width==8192 && (rows==256 || rows==260)));
    if (tokens==1 && (!qwen4 || type!=0)) {
        if (!qwen4)
            return q36_gpu_cached_matvec(out,x,map,size,offset,bytes,row_offset,type,width,rows,row_bytes,prepared_q8);
        q36_gpu_tensor *w=q36_vk_cached_range(map,size,offset,bytes);
        return w && q36_vk_flash_matvec(out,x,-1,0,type,width,rows,row_bytes,w,row_offset,prepared_q8,true,hc_residual);
    }
    /* Verify each proposed row with the same HC arithmetic as ordinary decode. */
    if (hc_residual && (mode & Q36_GPU_MATMUL_VERIFY_HC) &&
        q36_gpu_qwen4_q8_pack_supported(width)) {
        q36_gpu_tensor *w=q36_vk_cached_range(map,size,offset,bytes);
        if (!w) return 0;
        for (uint32_t t=0;t<tokens;t++) {
            q36_gpu_tensor *a=q36_gpu_tensor_view(out,(uint64_t)t*out_stride,(uint64_t)rows*4);
            q36_gpu_tensor *b=q36_gpu_tensor_view(x,(uint64_t)t*65536,(uint64_t)width*4);
            int ok=a && b && q36_vk_flash_matvec(a,b,-1,0,type,width,rows,row_bytes,w,row_offset,NULL,true,true);
            q36_gpu_tensor_free(a);
            q36_gpu_tensor_free(b);
            if (!ok) return 0;
        }
        return 1;
    }
    if (type == 0) {
        q36_gpu_tensor *cached=q36_vk_cached_range(map,size,offset,bytes);
        if (cached && width==2048 && q36_vk.bc250 && q36_vk.subgroup_shuffle)
            return q36_vk_qwen4_projection(out,x,cached,bytes,row_offset,rows,tokens,out_stride,qwen4,false);
        if (tokens==1) return q36_gpu_cached_matvec(out,x,map,size,offset,bytes,row_offset,type,width,rows,row_bytes,NULL);
        uint64_t len=(uint64_t)rows*row_bytes;
        if (!cached || !q36_gpu_tensor_range_ok(cached,row_offset,len)) return 0;
        q36_gpu_tensor w={.owner=cached,.offset=row_offset,.bytes=len};
        const q36_gpu_tensor *b[4]={&w,x,out,x};
        uint32_t p[5]={width,rows,row_bytes,0,out_stride/4};
        pthread_mutex_lock(&q36_vk_mu);
        int ok=q36_vk_run_unlocked("flash_router_batch",&q36_vk.flash_matvec_batch[0],b,p,20,rows,tokens,1);
        pthread_mutex_unlock(&q36_vk_mu);
        return ok;
    }
    bool packed_prefill=qwen4 && (type==12 || type==14) && (width==256 || width==2048 || width==4096);
    int k_shape=qwen4 ? q36_gpu_qwen4_k_shape(type,width) : -1;
    bool k_tile=k_shape>=0 && rows%8==0;
    bool q8_tile=qwen4 && q36_vk_qwen4_q8_shape(type,width)>=0;
    uint32_t tile=q8_tile && tokens%8==0 ? tokens : 8;
    if (type>=10 && type<=14 && q36_vk.bc250 && q36_vk.have_int_dot && width%256==0 && rows%4==0) {
        const char *batch=getenv("Q36_VK_FLASH_K_BATCH");
        tile=batch ? (uint32_t)atoi(batch) : packed_prefill ? 32 : 16;
        if (tile<2 || tile>32) tile=8;
        if (!batch && (k_tile || (packed_prefill && tokens%8==0 && (uint64_t)tokens*rows*4<=2097152))) tile=tokens;
    }
    if (type==30) {
        const char *batch=getenv("Q36_VK_FLASH_BF16_BATCH");
        tile=batch ? (uint32_t)atoi(batch) : 32;
        if (tile<2 || tile>32) tile=32;
    }
    /* A 2.25 MiB panel holds 512 K-quant inputs at width 2048. */
    uint64_t batch_bytes=qwen4 ? 2304u<<10 : 2u<<20;
    bool wide_panels=qwen4 && (!q36_vk.flash_batch_input || q36_vk.flash_batch_input->bytes>=batch_bytes) &&
        (!q36_vk.flash_batch_output || q36_vk.flash_batch_output->bytes>=batch_bytes);
    uint32_t wide_limit=wide_panels ? 256 : 128;
    bool wide_q8=q8_tile && width==8192, wide_k=k_tile && width==4096;
    if ((wide_q8 || wide_k) && tile>wide_limit) {
        /* Grow the wide projection panels only when a large prompt uses them. */
        uint64_t need[2]={tile*(wide_q8 ? width/32*36 : width/256*296),
                         wide_q8 ? batch_bytes : (uint64_t)(tile/8)*(width/256)*1096*4};
        q36_gpu_tensor **panel[2]={&q36_vk.flash_batch_input,&q36_vk.flash_batch_output};
        bool fit=tile%16==0 && (wide_q8 || (rows%16==0 && q36_vk.qwen4_k_tile_q6[1].path));
        for (unsigned i=0;fit && i<2;i++) {
            if (q36_gpu_tensor_bytes(*panel[i])>=need[i]) continue;
            q36_gpu_tensor *larger=q36_gpu_tensor_alloc_uninitialized(need[i]>batch_bytes ? need[i] : batch_bytes);
            if (!larger) fit=false;
            else {
                q36_gpu_tensor_free(*panel[i]);
                *panel[i]=larger;
            }
        }
        if (!fit) tile=wide_limit;
    }
    if (k_tile && width==2048 && tile>256 && (!wide_panels || type==13)) tile=256;
    if (tokens>tile) {
        int ok=1;
        for (uint32_t first=0; ok && first<tokens; first+=tile) {
            uint32_t n=tokens-first<tile ? tokens-first : tile;
            q36_gpu_tensor *a=q36_gpu_tensor_view(out,(uint64_t)first*out_stride,(uint64_t)(n-1)*out_stride+rows*4);
            q36_gpu_tensor *b=q36_gpu_tensor_view(x,(uint64_t)first*65536,(uint64_t)(n-1)*65536+width*4);
            q36_gpu_tensor *q=prepared_q8 ? q36_gpu_tensor_view(prepared_q8,(uint64_t)first*65536,(uint64_t)n*65536) : NULL;
            ok=a && b && (!prepared_q8 || q) && q36_gpu_cached_matmul(a,b,map,size,offset,bytes,row_offset,
                    type,width,rows,row_bytes,n,out_stride,q,mode);
            q36_gpu_tensor_free(a); q36_gpu_tensor_free(b); q36_gpu_tensor_free(q);
        }
        return ok;
    }
    q36_gpu_tensor *cached = q36_vk_cached_range(map,size,offset,bytes);
    if (!cached || !q36_gpu_tensor_range_ok(cached,row_offset,(uint64_t)rows*row_bytes)) return 0;
    bool native = q36_vk.bc250 && q36_vk.have_int_dot && q36_vk.have_storage16;
    bool kquant = native && width%256 == 0 && type >= 10 && type <= 14 && rows%4 == 0;
    bool iq = native && q36_vk.have_storage8 && width%256 == 0 && rows%4 == 0 &&
              (type == 16 || type == 22 || type == 23);
    bool bf16 = type == 30 && width%32 == 0 && q36_vk.subgroup_shuffle;
    bool q8 = (type == 8 || type == 20) && width%32 == 0 && (width <= 3072 || q8_tile) && q36_vk.have_int_dot;
    /* Keep rare shapes on their exact single-row kernels. */
    if (type == 42 ||
        (((type >= 10 && type <= 14) || type == 16 || type == 22 || type == 23) && !kquant && !iq)) {
        int ok = 1;
        for (uint32_t t = 0; ok && t < tokens; t++) {
            q36_gpu_tensor *a = q36_gpu_tensor_view(out,(uint64_t)t*out_stride,(uint64_t)rows*4);
            q36_gpu_tensor *b = q36_gpu_tensor_view(x,(uint64_t)t*65536,(uint64_t)width*4);
            q36_gpu_tensor *q = prepared_q8 ? q36_gpu_tensor_view(prepared_q8,(uint64_t)t*65536,65536) : NULL;
            ok = a && b && (!prepared_q8 || q) && q36_vk_flash_matvec(a,b,-1,0,type,width,rows,row_bytes,cached,row_offset,q,qwen4,false);
            q36_gpu_tensor_free(a); q36_gpu_tensor_free(b); q36_gpu_tensor_free(q);
        }
        return ok;
    }
    if (!q36_vk.flash_batch_input) q36_vk.flash_batch_input = q36_gpu_tensor_alloc_uninitialized(batch_bytes);
    if (!q36_vk.flash_batch_output) q36_vk.flash_batch_output = q36_gpu_tensor_alloc_uninitialized(batch_bytes);
    if (!q36_vk.stream_input) q36_vk.stream_input = q36_gpu_tensor_alloc_uninitialized(131072);
    if (!q36_vk.flash_batch_input || !q36_vk.flash_batch_output || !q36_vk.stream_input) return 0;
    bool paired=kquant && k_tile && cached->interleaved_rows && tokens%8==0 &&
        (type==12 || type==14) && (uint64_t)(tokens/8)*(width/256)*1096*4<=q36_vk.flash_batch_output->bytes;
    bool direct_pack=paired && prepared_q8;
    uint32_t input_bytes = kquant || iq ? width/256*296 : q8 ? width/32*36 : width*4;
    int packed;
    if (direct_pack) {
        packed=q36_gpu_tensor_range_ok(prepared_q8,(uint64_t)(tokens-1)*65536,input_bytes);
    } else if (kquant || iq) {
        pthread_mutex_lock(&q36_vk_mu);
        const q36_gpu_tensor *b[2]={prepared_q8 ? prepared_q8 : x,q36_vk.flash_batch_input};
        uint32_t p[3]={prepared_q8 ? input_bytes/4 : width,prepared_q8 ? 16384u : width/256,
                       prepared_q8 ? input_bytes/4 : tokens};
        packed=q36_vk_run_unlocked(prepared_q8 ? "flash_pack" : "flash_quantize_compact",
            prepared_q8 ? &q36_vk.flash_copy : &q36_vk.flash_quantize_compact,b,p,12,
            prepared_q8 ? (input_bytes/4+255)/256 : width/256,tokens,1);
        pthread_mutex_unlock(&q36_vk_mu);
    } else {
        q36_gpu_tensor *round[6]={q36_vk.flash_batch_input,(q36_gpu_tensor *)x};
        uint32_t p[8]={20,width,0,0,3,input_bytes/4,type,q8_tile ? 2u : q8};
        uint32_t block=!q8_tile && (type==8 || type==20) ? 32 : 256;
        packed=q36_gpu_qwen4_op_rows(round,p,(width+block-1)/block,tokens,qwen4);
    }
    if (!packed) return 0;
    pthread_mutex_lock(&q36_vk_mu);
    q36_gpu_tensor weights = {.owner=cached,.offset=row_offset,.bytes=(uint64_t)rows*row_bytes};
    const q36_gpu_tensor *b[4] = {&weights,direct_pack ? prepared_q8 : q36_vk.flash_batch_input,
        q36_vk.flash_batch_output,q36_vk_iq_tables_unlocked()};
    uint32_t push[5] = {width,rows,row_bytes,type,0};
    int ok;
    if (bf16) {
        uint32_t tile=rows<=64 && tokens>4 && tokens%4==0 ? 4 : tokens;
        ok=q36_vk_run_unlocked("flash_bf16_batch",&q36_vk.flash_bf16_batch[tile-1],b,push,20,
            width>=4096 && width%64==0 && q36_vk.subgroup_size==64 ? rows : (rows+1)/2,tokens/tile,1);
    }
    else if (q8_tile && tokens==2 && width<=4096 && rows>=2048) {
        /* Read each weight once for both tokens, including packed projections. */
        ok=1;
        const uint32_t tile_rows=32768;
        for (uint32_t first=0;ok && first<rows;first+=tile_rows) {
            uint32_t n=rows-first<tile_rows ? rows-first : tile_rows;
            q36_gpu_tensor wt={.owner=cached,.offset=row_offset+(uint64_t)first*row_bytes,
                               .bytes=(uint64_t)n*row_bytes};
            q36_gpu_tensor y={.owner=out,.offset=(uint64_t)first*4,.bytes=(uint64_t)out_stride+n*4u};
            const q36_gpu_tensor *matrix[3]={&wt,q36_vk.flash_batch_input,&y};
            uint32_t p[4]={width,n,row_bytes,out_stride/4};
            ok=q36_vk_run_unlocked("qwen4_q8_pair",&q36_vk.qwen4_q8_direct[cached->qwen4_q8_packed][1],matrix,p,16,(n+7)/8,1,1);
        }
    } else if (q8_tile) {
        const q36_gpu_tensor *tile_buf[3]={&weights,q36_vk.flash_batch_input,out};
        uint32_t p[4]={width,rows,row_bytes,out_stride/4};
        uint32_t nt=tokens>8 ? 8 : tokens;
        bool wider=rows>64 && width<8192 && tokens%32==0 && (width==512 || (mode & Q36_GPU_MATMUL_WIDE_Q8));
        q36_vk_kernel *wide=cached->qwen4_q8_packed ? &q36_vk.qwen4_q8_packed_wide : &q36_vk.qwen4_q8_wide;
        q36_vk_kernel *ordinary=cached->qwen4_q8_packed ? &q36_vk.qwen4_q8_packed[nt-2] : &q36_vk.qwen4_q8[nt-2];
        if (cached->qwen4_q8_packed && width==256 && rows%16==0 && tokens%32==0)
            ok=q36_vk_run_unlocked("qwen4_hc_q8_batch",&q36_vk.qwen4_hc_q8_batch,tile_buf,p,16,rows/16,tokens/32,1);
        else if (wider)
            ok=q36_vk_run_unlocked("qwen4_q8_batch32",wide,tile_buf,p,16,(rows+7)/8,tokens/32,1);
        else
            ok=q36_vk_run_unlocked("qwen4_q8_batch",ordinary,tile_buf,p,16,nt==8 && rows>64 ? (rows+7)/8 : rows,tokens/nt,1);
    }
    else if (q8) ok = q36_vk_run_unlocked("flash_q8_batch",&q36_vk.flash_q8_batch[type == 8],b,push,20,(rows+1)/2,tokens,1);
    else if (kquant) {
        struct { uint32_t width,rows,tokens,blocks,stride,type; float scale; } p = {width,rows,tokens,width/256,row_bytes,type,1};
        if (k_tile && tokens==2 && !(rows%16) && cached->interleaved_rows) {
            const q36_gpu_tensor *matrix[5]={&weights,b[1],out,b[1],b[1]};
            uint32_t params[4]={width,rows,row_bytes,out_stride/4};
            unsigned group_rows=type==14 && width==4096 ? 8 : 16;
            ok=q36_vk_run_unlocked("qwen4_k_verify",&q36_vk.qwen4_k_verify[k_shape],matrix,params,16,rows/group_rows,1,1);
        } else if (k_tile) {
            const q36_gpu_tensor *matrix[5]={&weights,b[1],out,b[1],b[1]};
            uint32_t params[4]={out_stride/4,rows,row_bytes,tokens<<8};
            uint32_t paths=type==14 ? 16 : 8;
            uint32_t block_rows=64;
            q36_vk_kernel *kernel=&q36_vk.qwen4_k_tile[cached->interleaved_rows][k_shape];
            ok=1;
            if (paired) {
                const q36_gpu_tensor *pack[6]={q36_vk.flash_batch_output,b[1],b[1],b[1],b[1],b[1]};
                bool paired_rows=type==12 && tokens>=64 && rows%16==0 && q36_vk.qwen4_k_tile_pair[k_shape].path;
                bool wide_q4=paired_rows && width==2048 && tokens%16==0 && q36_vk.qwen4_k_tile_pair[2].path;
                q36_vk_kernel *q6_tile=&q36_vk.qwen4_k_tile_q6[width==4096];
                bool wide_q6=type==14 && tokens>=64 && tokens%16==0 && rows%16==0 && q6_tile->path;
                uint32_t op=(type==12 && q36_vk.qwen4_k_tile_pair[0].path) || wide_q6 ? 35 : 26;
                uint32_t layout=wide_q4 ? 2 : wide_q6 || (paired_rows && width==2048);
                uint32_t pp[8]={op,width,2,0,tokens/8,layout,tokens,direct_pack ? 16384u : width/32};
                ok=q36_vk_run_unlocked("qwen4_k_pack",&q36_vk.tensor_ops[0][op],pack,pp,32,width/32,1,tokens/8);
                matrix[1]=pack[0];
                params[3]|=16;
                paths=tokens%16==0 ? 16 : 8;
                if (type==14 && rows%16==0) block_rows=128;
                if (paired_rows) {
                    kernel=&q36_vk.qwen4_k_tile_pair[wide_q4 ? 2 : k_shape];
                    paths=wide_q4 ? 16 : 8;
                    block_rows=128;
                } else if (wide_q6) kernel=q6_tile;
            }
            uint32_t gx=8*((tokens+paths-1)/paths), gy=(rows+block_rows-1)/block_rows;
            ok=ok && q36_vk_run_unlocked("qwen4_k_tile",kernel,matrix,params,16,gx,gy,1);
        } else if (packed_prefill && tokens%8==0) {
            b[3]=q36_vk_predequant_b16_unlocked(b[1],tokens,width/256,Q36_PANEL_I16);
            ok=b[3] && q36_vk_run_unlocked("qwen4_k_prefill",&q36_vk.dense_quant_prefill[type==12 ? 3 : 1],
                                          b,&p,28,rows/2,(tokens+15)/16,1);
        } else {
            q36_vk_kernel *kernel=tokens<=8 ? &q36_vk.dense_kquant_verify[type-10][tokens-2] : &q36_vk.flash_k_large[type-10][tokens-9];
            ok=q36_vk_run_unlocked("flash_k_batch",kernel,b,&p,28,(rows+3)/4,1,1);
        }
    } else if (iq && type == 23) {
        struct { uint32_t rows,blocks,stride; float scale; uint32_t tokens; } p = {rows,width/256,row_bytes,1,tokens};
        ok = q36_vk_run_unlocked("flash_iq4_batch",&q36_vk.dense_iq4_xs_decode_batch[tokens-2],b,&p,20,(rows+3)/4,1,1);
    } else if (iq) {
        struct { uint32_t rows,blocks,stride,type; float scale; uint32_t tokens; } p = {rows,width/256,row_bytes,type,1,tokens};
        ok = b[3] && q36_vk_run_unlocked("flash_iq2_batch",type == 22 ? &q36_vk.dense_iq2_s_verify[tokens-2] : &q36_vk.dense_extra_decode_batch[tokens-2],
                b,&p,24,(rows+3)/4,1,1);
    } else ok = b[3] && q36_vk_run_unlocked("flash_matvec_batch",&q36_vk.flash_matvec_batch[type],b,push,20,rows,tokens,1);
    if (ok && !q8_tile && !k_tile) {
        const q36_gpu_tensor *copy[2]={q36_vk.flash_batch_output,out};
        uint32_t p[3]={rows,rows,out_stride/4};
        ok=q36_vk_run_unlocked("flash_scatter",&q36_vk.flash_copy,copy,p,12,(rows+255)/256,tokens,1);
    }
    pthread_mutex_unlock(&q36_vk_mu);
    return ok;
}

static uint32_t q36_vk_moe_tile_bound(uint32_t n_slot,uint32_t n_expert,uint32_t pair_tile);

/* The two shared expert projections consume one Q8_0 row. Quantize once,
 * then combine the paired outputs before writing the 512 SiLU products. */
int q36_gpu_qwen4_shared_q8(q36_gpu_tensor *out,q36_gpu_tensor *in,q36_gpu_tensor *packed,
        const void *map,uint64_t size,uint64_t gate,uint64_t up,uint32_t tokens) {
    const uint32_t width=2048, rows=512, blocks=width/32, stride=blocks*34;
    if (!tokens || q36_vk_qwen4_q8_shape(8,width)<0 ||
        !q36_gpu_tensor_range_ok(in,(uint64_t)(tokens-1)*65536,width*4) ||
        !q36_gpu_tensor_range_ok(out,(uint64_t)(tokens-1)*65536,rows*4) ||
        !q36_gpu_tensor_range_ok(packed,0,(uint64_t)tokens*blocks*36)) return 0;
    const q36_gpu_tensor *b[4]={q36_vk_cached_range(map,size,gate,rows*stride),packed,out,
                                q36_vk_cached_range(map,size,up,rows*stride)};
    if (!b[0] || !b[3]) return 0;
    q36_gpu_tensor *q[6]={packed,in};
    uint32_t quant[8]={20,width,0,0,tokens>1 ? 3u : 0u,blocks*9,8,2};
    if (!q36_gpu_qwen4_op_rows(q,quant,width/256,tokens,true)) return 0;
    unsigned tile=tokens%8==0 ? 8 : 1;
    uint32_t p[4]={width,rows,stride,16384};
    pthread_mutex_lock(&q36_vk_mu);
    int ok=tokens<=2 ? q36_vk_run_unlocked("qwen4_shared_q8_pair",&q36_vk.qwen4_shared_q8_pair[tokens-1],b,p,16,rows/4,1,1) :
        q36_vk_run_unlocked("qwen4_shared_q8",&q36_vk.qwen4_shared_q8[tile==8],b,p,16,
                               tile==8 ? rows/4 : rows,tokens/tile,1);
    pthread_mutex_unlock(&q36_vk_mu);
    return ok;
}

static bool q36_vk_qwen4_k_experts(uint32_t gate, uint32_t up, uint32_t down, uint32_t width) {
    return width==2048 && q36_vk.ink_tiled && q36_vk.subgroup_size==64 && gate==up &&
        (gate==12 || gate==13 || gate==23) && (down==13 || down==14);
}

bool q36_gpu_qwen4_experts_supported(uint32_t gate, uint32_t up, uint32_t down, uint32_t width) {
    if (q36_vk_qwen4_k_experts(gate,up,down,width)) return true;
    bool qwen4=width==2048;
    if (qwen4 && q36_vk.ink_tiled && gate==22 && up==21 && down==18) return true;
    const uint32_t inputs[]={gate,up};
    for (unsigned i=0;i<2;i++)
        if (inputs[i]!=16 && inputs[i]!=22 && !(qwen4 && inputs[i]==17)) return false;
    return qwen4 ? (down==17 || down==22 || down==18) : (width==2560 && (down==42 || down==20));
}

int q36_gpu_qwen4_experts(q36_gpu_tensor *const t[7], const void *map,
    uint64_t size, const uint64_t offsets[3], const uint64_t bytes[3],
    const uint32_t types[3], uint32_t tokens, uint32_t width) {
    bool qwen4=width==2048;
    uint32_t hidden=width/4, routes=qwen4 ? 8 : 10;
    if (!tokens || tokens>Q36_GPU_QWEN4_BATCH_MAX || !q36_gpu_qwen4_native()) return 0;
    bool draft=qwen4 && tokens==1 && q36_vk.qwen4_mtp_down.path &&
        types[0]==12 && types[1]==12 && types[2]==12;
    if (!draft && !q36_gpu_qwen4_experts_supported(types[0],types[1],types[2],width)) return 0;
    q36_gpu_tensor *weights[3];
    for (uint32_t i = 0; i < 3; i++) {
        weights[i] = q36_vk_cached_range(map,size,offsets[i],bytes[i]);
        if (!weights[i]) return 0;
    }
    pthread_mutex_lock(&q36_vk_mu);
    int ok = 1;
    if (q36_vk_qwen4_k_experts(types[0],types[1],types[2],width)) {
        q36_gpu_tensor *tables=q36_vk_ink_tables_unlocked();
        unsigned gate=types[0];
        bool gate_packed=weights[0]->interleaved_rows, down_packed=weights[2]->interleaved_rows;
        q36_vk_kernel *project=gate==23 ? &q36_vk.qwen4_expert_raw[0] :
            gate_packed ? &q36_vk.qwen4_expert_raw[5+gate-12] :
            &q36_vk.qwen4_k[0][q36_gpu_qwen4_k_shape(gate,width)];
        q36_vk_kernel *down=&q36_vk.qwen4_expert_raw[types[2]-12+2*down_packed];
        if (tokens==2 && q36_vk_env_default_on("Q36_VK_QWEN4_ROUTED_PAIR")) {
            project=&q36_vk.qwen4_routed_pair[gate_packed][gate==23 ? 2 : gate-12];
            down=&q36_vk.qwen4_routed_pair[down_packed][types[2]-10];
        }
        const q36_gpu_tensor *up[5]={weights[1],t[6],t[2],tables,t[5]};
        const q36_gpu_tensor *gu[5]={weights[0],t[6],t[1],tables,t[5]};
        const q36_gpu_tensor *act[3]={t[1],t[4],t[2]};
        const q36_gpu_tensor *dw[5]={weights[2],t[4],t[0],tables,t[5]};
        uint32_t in[4]={width,hidden,width/256*q36_vk_ink_block_bytes(gate),5};
        uint32_t p[4]={hidden,width,hidden/256*q36_vk_ink_block_bytes(types[2]),6};
        uint32_t q[3]={routes*hidden,routes*hidden/256,tokens};
        uint32_t paths=4;
        uint32_t ntiles=q36_vk_moe_tile_bound(routes*tokens,256,paths);
        uint64_t schedule_bytes=(uint64_t)ntiles*(paths+1)*4;
        /* The last output row has room for the schedule after its routed values. */
        if (tokens>=16 && t[0]->bytes>=65536 && schedule_bytes<=65536 && down_packed) {
            q36_gpu_tensor schedule={.owner=t[0],.offset=t[0]->bytes-65536,.bytes=schedule_bytes};
            const q36_gpu_tensor *plan[3]={t[5],&schedule,&schedule};
            uint32_t pre[5]={routes*tokens,256,0,paths,ntiles};
            const q36_gpu_tensor *gate_buf[5]={weights[0],t[6],t[1],tables,&schedule};
            const q36_gpu_tensor *up_buf[5]={weights[1],t[6],t[2],tables,&schedule};
            const q36_gpu_tensor *down_buf[5]={weights[2],t[4],t[0],tables,&schedule};
            q36_vk_kernel *g=&q36_vk.qwen4_k_routed_tile[gate_packed][gate==23 ? 2 : gate-12];
            q36_vk_kernel *d=&q36_vk.qwen4_k_routed_tile[down_packed][types[2]-10];
            in[0]=p[0]=paths;
            ok=tables && q36_vk_run_unlocked("moe_tiles",&q36_vk.qwen4_moe_tiles,plan,pre,20,1,1,1) &&
                q36_vk_run_unlocked("qwen4_k_gate_tile",g,gate_buf,in,16,hidden/16,ntiles,1) &&
                q36_vk_run_unlocked("qwen4_k_up_tile",g,up_buf,in,16,hidden/16,ntiles,1) &&
                q36_vk_run_unlocked("qwen4_routed_quant",&q36_vk.qwen4_routed_quant,act,q,12,q[1],tokens,1) &&
                q36_vk_run_unlocked("qwen4_k_down_tile",d,down_buf,p,16,width/16,ntiles,1);
            pthread_mutex_unlock(&q36_vk_mu);
            return ok;
        }
        ok=tables && q36_vk_run_unlocked("qwen4_k_gate",project,gu,in,16,hidden/8,routes,tokens) &&
            q36_vk_run_unlocked("qwen4_k_up",project,up,in,16,hidden/8,routes,tokens) &&
            q36_vk_run_unlocked("qwen4_routed_quant",&q36_vk.qwen4_routed_quant,act,q,12,q[1],tokens,1) &&
            q36_vk_run_unlocked("qwen4_k_down",down,dw,p,16,width/8,routes,tokens);
        pthread_mutex_unlock(&q36_vk_mu);
        return ok;
    }
    if (draft) {
        uint32_t gate[4]={width,hidden,width/256*144,1};
        for (unsigned i=0;ok && i<2;i++) {
            const q36_gpu_tensor *b[5]={weights[i],t[6],t[1+i],t[6],t[5]};
            ok=q36_vk_run_unlocked("qwen4_mtp_gate",&q36_vk.qwen4_k[0][1],b,gate,16,hidden/8,routes,1);
        }
        const q36_gpu_tensor *a[3]={t[1],t[4],t[2]}, *down[5]={weights[2],t[4],t[0],t[4],t[5]};
        uint32_t q[3]={routes*hidden,routes*hidden/256,1}, p[4]={hidden,width,hidden/256*144,2};
        ok=ok && q36_vk_run_unlocked("qwen4_routed_quant",&q36_vk.qwen4_routed_quant,a,q,12,q[1],1,1) &&
            q36_vk_run_unlocked("qwen4_mtp_down",&q36_vk.qwen4_mtp_down,down,p,16,width/8,routes,1);
        pthread_mutex_unlock(&q36_vk_mu);
        return ok;
    }
    bool packed=qwen4 && weights[0]->interleaved_rows;
    unsigned paths=q36_vk_qwen4_expert_paths(tokens);
    uint32_t tile_count=packed && tokens>=16 && q36_gpu_inkling_int16() ? q36_vk_moe_tile_bound(8*tokens,256,paths) : 0;
    /* The gate/up panel borrows the future down output. The down panel
     * borrows the consumed SiLU output. Leave the schedule past the down
     * outputs in the last row, clear of the compact router IDs. */
    uint64_t panel_bytes=(uint64_t)tile_count*paths*129*sizeof(uint32_t);
    uint64_t tile_offset=t[0]->bytes>=65536 ? t[0]->bytes-65536 : 0;
    if (panel_bytes*(width/256)>tile_offset || panel_bytes*(hidden/256)>t[3]->bytes) tile_count=0;
    q36_gpu_tensor tiles={.owner=t[0],.offset=tile_offset,.bytes=(uint64_t)tile_count*(paths+1)*4};
    const q36_gpu_tensor *schedule=tile_count ? &tiles : t[5];
    if (tile_count) {
        const q36_gpu_tensor *plan[3]={t[5],&tiles,&tiles};
        uint32_t p[5]={8*tokens,256,0,paths,tile_count};
        ok=q36_vk_run_unlocked("moe_tiles",&q36_vk.qwen4_moe_tiles,plan,p,20,1,1,1) &&
           q36_vk_qwen4_expert_panel(t[0],t[6],schedule,width/256,tile_count,paths,false);
    }
    if (packed) {
        for (unsigned i=0;ok && i<2;i++) {
            unsigned stride=width/256*q36_vk_ink_block_bytes(types[i]);
            ok=weights[i]->interleaved_rows && q36_vk_qwen4_packed_expert(weights[i],tile_count ? t[0] : t[6],t[1+i],schedule,
                                                     types[i],width,hidden,stride,1,tokens,tile_count);
        }
    }
    bool paired=!packed && qwen4 && types[0]==types[1] && q36_vk.subgroup_size==64;
    if (paired) {
        uint32_t type=types[0], blocks=width/256, stride=blocks*(type==16 ? 66 : type==17 ? 74 : 82);
        struct { uint32_t rows,blocks,stride,type; float scale; } p={hidden,blocks,stride,type,1};
        const q36_gpu_tensor *b[7]={weights[0],t[6],t[1],q36_vk_iq_tables_unlocked(),t[5],weights[1],t[2]};
        ok=b[3] && q36_vk_run_unlocked("qwen4_gate_up",&q36_vk.qwen4_gate_up[type==22 ? 2 : type-16],
                                       b,&p,sizeof(p),hidden/4,routes,tokens);
    }
    for (uint32_t i = 0; !packed && !paired && ok && i < 2; i++) {
        const q36_gpu_tensor *b[5] = {weights[i],t[6],t[1+i],q36_vk_iq_tables_unlocked(),t[5]};
        if (types[i]==21) {
            uint32_t p[4]={width,hidden,width/256*110,5};
            ok=b[3] && q36_vk_run_unlocked("qwen4_raw_expert",&q36_vk.qwen4_iq_raw[0][q36_vk_qwen4_iq_format(21)],
                                          b,p,16,hidden/8,routes,tokens);
            continue;
        }
        struct { uint32_t rows,blocks,stride,type; float scale; } p = {hidden,width/256,(types[i]==16 ? 66 : types[i]==17 ? 74 : 82)*(width/256),types[i],1};
        ok=b[3] && q36_vk_run_unlocked("flash_gate_up",&q36_vk.flash_iq2[types[i]==22],b,&p,20,hidden/4,routes,tokens);
    }
    pthread_mutex_unlock(&q36_vk_mu);
    if (!ok) return 0;
    if (qwen4) {
        uint32_t elements=routes*hidden;
        bool activated=q36_vk.ink_tiled && q36_vk.subgroup_arithmetic;
        if (!activated) {
            uint32_t params[8]={13,elements,0,0,tokens>1 ? 7u : 0u,0,0,0};
            q36_gpu_tensor *activation[6]={t[3],t[1],t[2]};
            if (!q36_gpu_qwen4_op_rows(activation,params,elements/256,tokens,true) ||
                !q36_gpu_qwen4_quantize(t[4],t[3],elements,tokens)) return 0;
        }
        bool iq3=types[2]==18;
        uint32_t blocks=hidden/256;
        uint32_t p[5]={width,blocks,blocks*(iq3 ? 98 : types[2]==17 ? 74 : 82),types[2],0x3f800000};
        if (iq3) p[3]=0x3f800000;
        pthread_mutex_lock(&q36_vk_mu);
        if (activated) {
            const q36_gpu_tensor *b[3]={t[1],t[4],t[2]};
            uint32_t q[3]={elements,elements/256,tokens};
            if (!q36_vk_run_unlocked("qwen4_routed_quant",&q36_vk.qwen4_routed_quant,b,q,12,elements/256,tokens,1)) {
                pthread_mutex_unlock(&q36_vk_mu);
                return 0;
            }
        }
        if (packed) {
            ok=weights[2]->interleaved_rows &&
               (!tile_count || q36_vk_qwen4_expert_panel(t[3],t[4],schedule,blocks,tile_count,paths,true)) &&
               q36_vk_qwen4_packed_expert(weights[2],tile_count ? t[3] : t[4],t[0],schedule,types[2],
                                  hidden,width,blocks*q36_vk_ink_block_bytes(types[2]),2,tokens,tile_count);
            pthread_mutex_unlock(&q36_vk_mu);
            return ok;
        }
        const q36_gpu_tensor *down[5]={weights[2],t[4],t[0],q36_vk_iq_tables_unlocked(),t[5]};
        ok=down[3] && q36_vk_run_unlocked("qwen4_down",&q36_vk.qwen4_down[iq3],
                                         down,p,iq3 ? 16 : 20,width/16,routes,tokens);
        pthread_mutex_unlock(&q36_vk_mu);
        return ok;
    }
    pthread_mutex_lock(&q36_vk_mu);
    const q36_gpu_tensor *activation[3]={t[1],t[2],t[4]};
    uint32_t elements=6400;
    ok=q36_vk_run_unlocked("flash_silu_q8",&q36_vk.flash_silu_q8,activation,&elements,4,100,tokens,1);
    if (!ok) { pthread_mutex_unlock(&q36_vk_mu); return 0; }
    const q36_gpu_tensor *down[4] = {weights[2],t[4],t[0],t[5]};
    uint32_t p[5] = {640,2560,types[2] == 42 ? 180 : 360,types[2],0};
    if (types[2]==42 && q36_vk_env_default_on("Q36_VK_FLASH_Q2_PACKED")) p[3]=1;
    bool tiled=types[2]==20 && q36_vk_env_default_on("Q36_VK_FLASH_Q8_TILED");
    ok = q36_vk_run_unlocked("flash_down",types[2] == 42 ? &q36_vk.flash_q2 :
                              tiled ? &q36_vk.flash_iq4_nl_tile : &q36_vk.flash_iq4_nl,
                              down,p,20,types[2] == 42 ? 640 : tiled ? 160 : 1280,10,tokens);
    pthread_mutex_unlock(&q36_vk_mu);
    return ok;
}

int q36_gpu_cached_copy(q36_gpu_tensor *out, uint64_t out_offset,
    const void *map, uint64_t size, uint64_t offset, uint64_t bytes) {
    q36_gpu_tensor *weights = q36_vk_cached_range(map,size,offset,bytes);
    return weights && q36_gpu_tensor_copy(out,out_offset,weights,0,bytes);
}

int q36_gpu_l2_norm_rows_tensor(q36_gpu_tensor *x, uint32_t n, uint32_t rows, float eps) {
    uint64_t elems = 0;
    uint64_t bytes = 0;
    float *xp;
    if (n == 0 || rows == 0) return 0;
    if (!q36_u64_mul_ok(n, rows, &elems) || !q36_u64_mul_ok(elems, sizeof(float), &bytes)) return 0;
    if (!q36_gpu_tensor_range_ok(x, 0, bytes)) return 0;
    xp = q36_vk_tensor_contents_labeled(x, "submit_wait_l2_norm_x");
    if (!xp) return 0;
    for (uint32_t r = 0; r < rows; r++) {
        q36_gpu_host_l2_norm(xp + (uint64_t)r * n,n,eps);
    }
    return 1;
}

int q36_gpu_recurrent_conv_step_tensor(q36_gpu_tensor *cache_conv,
                                       const q36_gpu_tensor *cur,
                                       q36_gpu_tensor *window,
                                       uint32_t conv_dim,
                                       uint32_t n_tok) {
    const uint32_t hist = Q36_VK_N_SSM_CONV - 1u;
    uint64_t row_bytes = (uint64_t)conv_dim * sizeof(float);
    if (conv_dim == 0 || n_tok == 0) return 0;
    if (!q36_gpu_tensor_range_ok(cache_conv, 0, hist * row_bytes) ||
        !q36_gpu_tensor_range_ok(cur, 0, (uint64_t)n_tok * row_bytes) ||
        !q36_gpu_tensor_range_ok(window, 0, (uint64_t)n_tok * Q36_VK_N_SSM_CONV * row_bytes)) {
        return 0;
    }
    if (!q36_vk_use_gpu_recurrent()) {
        float *cachep = q36_vk_tensor_contents_labeled(cache_conv, "submit_wait_recur_window_cache");
        float *windowp = q36_vk_tensor_contents_labeled(window, "submit_wait_recur_window_out");
        float *curp = q36_vk_tensor_contents_labeled((q36_gpu_tensor *)cur, "submit_wait_recur_window_cur");
        if (!cachep || !windowp || !curp) return 0;
        for (uint32_t t = 0; t < n_tok; t++) {
            float *wt = windowp + (uint64_t)t * Q36_VK_N_SSM_CONV * conv_dim;
            const float *ct = curp + (uint64_t)t * conv_dim;
            for (uint32_t i = 0; i < hist; i++) memcpy(wt + (uint64_t)i * conv_dim, cachep + (uint64_t)i * conv_dim, (size_t)row_bytes);
            memcpy(wt + (uint64_t)hist * conv_dim, ct, (size_t)row_bytes);
            if (hist > 1u) memmove(cachep, cachep + conv_dim, (size_t)(hist - 1u) * (size_t)row_bytes);
            memcpy(cachep + (uint64_t)(hist - 1u) * conv_dim, ct, (size_t)row_bytes);
        }
        return 1;
    }
    struct {
        uint32_t conv_dim;
        uint32_t hist;
        uint32_t n_tok;
    } push = { conv_dim, hist, n_tok };
    const q36_gpu_tensor *bindings[3] = { cache_conv, cur, window };
    pthread_mutex_lock(&q36_vk_mu);
    int ok = q36_vk_run_unlocked("recurrent_window", &q36_vk.recur_window, bindings, &push, sizeof(push),
                                 (conv_dim + 255u) / 256u, 1, 1);
    pthread_mutex_unlock(&q36_vk_mu);
    return ok;
}

int q36_gpu_gdn_front_supported(uint32_t width, uint32_t groups, uint32_t heads) {
    if (!q36_gpu_dense_model || !q36_vk_env_default_on("Q36_VK_GDN_FRONT") ||
        !q36_vk_use_gpu_recurrent() ||
        !q36_vk_use_q8_0_f32b() || !q36_vk_use_q8_0_gpu() ||
        q36_vk.props.limits.maxPerStageDescriptorStorageBuffers<12 ||
        q36_vk.props.limits.maxDescriptorSetStorageBuffers<12 ||
        q36_vk.props.limits.maxComputeWorkGroupInvocations<384 ||
        q36_vk.props.limits.maxComputeWorkGroupSize[0]<384 ||
        groups!=16 || heads!=48 || q36_vk.subgroup_size!=64 || !width || width%32) return 0;
    return 1;
}

int q36_gpu_gdn_front_rows_tensor(q36_gpu_tensor *history,
    const q36_gpu_tensor *cur, const q36_gpu_tensor *x,
    q36_gpu_tensor *q, q36_gpu_tensor *k, q36_gpu_tensor *v, q36_gpu_tensor *gb,
    const void *map, uint64_t size, const uint64_t offsets[5],
    uint32_t width, uint32_t groups, uint32_t heads, uint32_t weight_type,
    float alpha_scale, float beta_scale, float eps, uint32_t n_tok) {
    if (!n_tok || !q36_gpu_gdn_front_supported(width, groups, heads)) return 0;
    if (weight_type != Q36_VK_TENSOR_Q8_0 && weight_type != Q36_VK_TENSOR_BF16) return 0;
    uint64_t channels=(2u*(uint64_t)groups+heads)*128u;
    uint64_t projection_bytes = weight_type == Q36_VK_TENSOR_BF16 ? (uint64_t)width * 2u * heads :
        (uint64_t)width / 32u * 34u * heads;
    uint64_t bytes[5]={channels*16, projection_bytes, projection_bytes, heads*4u, heads*4u};
    if (!q36_gpu_tensor_range_ok(history,0,channels*12) ||
        !q36_gpu_tensor_range_ok(cur,0,channels*4*n_tok) ||
        !q36_gpu_tensor_range_ok(x,0,(uint64_t)width*4*n_tok) ||
        !q36_gpu_tensor_range_ok(q,0,(uint64_t)heads*512*n_tok) ||
        !q36_gpu_tensor_range_ok(k,0,(uint64_t)heads*512*n_tok) ||
        !q36_gpu_tensor_range_ok(v,0,(uint64_t)heads*512*n_tok) ||
        !q36_gpu_tensor_range_ok(gb,0,(uint64_t)heads*8*n_tok)) return 0;
    const void *w[5];
    for (unsigned i=0;i<5;i++) {
        w[i]=q36_gpu_weight_bytes(map,size,offsets[i],bytes[i]);
        if (!w[i]) return 0;
    }
    struct { uint32_t groups,heads,blocks; float alpha_scale,beta_scale,eps; uint32_t n_tok; }
        push={groups,heads,width/32,alpha_scale,beta_scale,eps,n_tok};
    pthread_mutex_lock(&q36_vk_mu);
    const q36_gpu_tensor *b[12]={history,cur,NULL,x,NULL,NULL,NULL,NULL,q,k,v,gb};
    const unsigned slots[5]={2,4,5,6,7};
    int ok=1;
    for (unsigned i=0;i<5;i++) {
        b[slots[i]]=q36_vk_weight_get_unlocked(w[i],bytes[i]);
        if (!b[slots[i]]) { ok=0; break; }
    }
    q36_vk_kernel *kernel = weight_type == Q36_VK_TENSOR_BF16 ? &q36_gdn_front_bf16 : &q36_gdn_front;
    if (n_tok > 1u) kernel = weight_type == Q36_VK_TENSOR_BF16 ? &q36_gdn_front_batch_bf16 : &q36_gdn_front_batch;
    if (ok) ok=q36_vk_run_unlocked("gdn_front",kernel,b,&push,n_tok > 1u ? sizeof(push) : 24u,groups,1,1);
    pthread_mutex_unlock(&q36_vk_mu);
    return ok;
}
int q36_gpu_gdn_front_tensor(q36_gpu_tensor *history,
    const q36_gpu_tensor *cur, const q36_gpu_tensor *x,
    q36_gpu_tensor *q, q36_gpu_tensor *k, q36_gpu_tensor *v, q36_gpu_tensor *gb,
    const void *map, uint64_t size, const uint64_t offsets[5],
    uint32_t width, uint32_t groups, uint32_t heads, uint32_t weight_type,
    float alpha_scale, float beta_scale, float eps) {
    return q36_gpu_gdn_front_rows_tensor(history,cur,x,q,k,v,gb,map,size,offsets,
        width,groups,heads,weight_type,alpha_scale,beta_scale,eps,1);
}

int q36_gpu_recurrent_conv_silu_tensor(q36_gpu_tensor *cache_conv,
                                       const q36_gpu_tensor *cur,
                                       q36_gpu_tensor *out,
                                       const void *model_map,
                                       uint64_t model_size,
                                       uint64_t kernel_offset,
                                       uint32_t conv_dim,
                                       uint32_t n_taps,
                                       uint32_t n_tok) {
    uint64_t row_bytes = (uint64_t)conv_dim * sizeof(float);
    uint64_t kernel_bytes;
    if (!q36_vk_use_gpu_recurrent() || conv_dim == 0 || n_taps != 4u || n_tok == 0 ||
        !q36_u64_mul_ok(row_bytes, n_taps, &kernel_bytes) ||
        !q36_gpu_tensor_range_ok(cache_conv, 0, (uint64_t)(n_taps - 1u) * row_bytes) ||
        !q36_gpu_tensor_range_ok(cur, 0, (uint64_t)n_tok * row_bytes) ||
        !q36_gpu_tensor_range_ok(out, 0, (uint64_t)n_tok * row_bytes)) {
        return 0;
    }
    const float *kernel = (const float *)q36_gpu_weight_bytes(model_map, model_size,
                                                              kernel_offset, kernel_bytes);
    if (!kernel) return 0;

    pthread_mutex_lock(&q36_vk_mu);
    q36_gpu_tensor *kt = q36_vk_weight_get_unlocked(kernel, kernel_bytes);
    int ok = kt != NULL;
    if (ok) {
        struct {
            uint32_t conv_dim;
            uint32_t n_taps;
            uint32_t n_tok;
        } push = { conv_dim, n_taps, n_tok };
        const q36_gpu_tensor *bindings[4] = { cache_conv, cur, kt, out };
        ok = q36_vk_run_unlocked("recurrent_conv_silu_decode", &q36_vk.recur_conv_silu_decode,
                                 bindings, &push, sizeof(push),
                                 (conv_dim + 255u) / 256u, 1, 1);
    }
    pthread_mutex_unlock(&q36_vk_mu);
    return ok;
}

int q36_gpu_copy_f32_tensor(q36_gpu_tensor *dst,
                            const q36_gpu_tensor *src,
                            uint32_t n_floats) {
    if (n_floats == 0) return 0;
    struct {
        uint32_t src_stride;
        uint32_t dst_stride;
        uint32_t src_offset;
        uint32_t n;
        uint32_t rows;
    } push = { n_floats, n_floats, 0u, n_floats, 1u };
    const q36_gpu_tensor *bindings[2] = { src, dst };
    pthread_mutex_lock(&q36_vk_mu);
    int ok = q36_vk_run_unlocked("embed_stage_copy", &q36_vk.copy_rows, bindings, &push, sizeof(push),
                                 (n_floats + 255u) / 256u, 1, 1);
    pthread_mutex_unlock(&q36_vk_mu);
    return ok;
}

int q36_gpu_extract_full_attn_q_tensor(q36_gpu_tensor *dst,
                                       const q36_gpu_tensor *qg,
                                       uint32_t n_head,
                                       uint32_t head_dim,
                                       uint32_t n_tok) {
    uint64_t rows = (uint64_t)n_tok * n_head;
    if (!rows || rows > UINT32_MAX || !head_dim || head_dim > UINT32_MAX / 2u ||
        rows * head_dim > q36_gpu_tensor_bytes(dst) / sizeof(float) ||
        rows * head_dim > q36_gpu_tensor_bytes(qg) / (2u * sizeof(float))) return 0;
    struct {
        uint32_t src_stride;
        uint32_t dst_stride;
        uint32_t src_offset;
        uint32_t n;
        uint32_t rows;
    } push = { head_dim * 2u, head_dim, 0u, head_dim, (uint32_t)rows };
    const q36_gpu_tensor *bindings[2] = { qg, dst };
    pthread_mutex_lock(&q36_vk_mu);
    int ok = q36_vk_run_unlocked("attn_extract_q", &q36_vk.copy_rows, bindings, &push, sizeof(push),
                                 (head_dim + 255u) / 256u, (uint32_t)rows, 1);
    pthread_mutex_unlock(&q36_vk_mu);
    return ok;
}

int q36_gpu_extract_recurrent_v_tensor(q36_gpu_tensor *dst,
                                       const q36_gpu_tensor *conv,
                                       uint32_t conv_dim,
                                       uint32_t v_dim,
                                       uint32_t n_tok) {
    if (!n_tok || !v_dim || v_dim > conv_dim ||
        (uint64_t)n_tok * v_dim > q36_gpu_tensor_bytes(dst) / sizeof(float) ||
        (uint64_t)n_tok * conv_dim > q36_gpu_tensor_bytes(conv) / sizeof(float)) return 0;
    if (!q36_vk_use_gpu_recurrent()) {
        const float *src = q36_vk_tensor_contents_labeled((q36_gpu_tensor *)conv, "submit_wait_recur_extract_v_src");
        float *out = q36_vk_tensor_contents_labeled(dst, "submit_wait_recur_extract_v_out");
        if (!src || !out) return 0;
        for (uint32_t t = 0; t < n_tok; t++) {
            memcpy(out + (uint64_t)t * v_dim,
                   src + (uint64_t)t * conv_dim + conv_dim - v_dim,
                   (size_t)v_dim * sizeof(float));
        }
        return 1;
    }
    struct {
        uint32_t src_stride;
        uint32_t dst_stride;
        uint32_t src_offset;
        uint32_t n;
        uint32_t rows;
    } push = { conv_dim, v_dim, conv_dim - v_dim, v_dim, n_tok };
    const q36_gpu_tensor *bindings[2] = { conv, dst };
    pthread_mutex_lock(&q36_vk_mu);
    int ok = q36_vk_run_unlocked("recurrent_extract_v", &q36_vk.copy_rows, bindings, &push, sizeof(push),
                                 (v_dim + 255u) / 256u, n_tok, 1);
    pthread_mutex_unlock(&q36_vk_mu);
    return ok;
}

int q36_gpu_rope_qwen_rows_tensor(q36_gpu_tensor *x,
                                  uint32_t n_head,
                                  uint32_t pos0,
                                  uint32_t n_tok) {
    if (n_head == 0 || n_tok == 0) return 0;
    struct {
        uint32_t n_head;
        uint32_t head_dim;
        uint32_t pos0;
        uint32_t n_tok;
    } push = { n_head, Q36_VK_N_HEAD_DIM, pos0, n_tok };
    const q36_gpu_tensor *bindings[1] = { x };
    pthread_mutex_lock(&q36_vk_mu);
    int ok = q36_vk_run_unlocked("attn_rope", &q36_vk.rope, bindings, &push, sizeof(push), n_head, n_tok, 1);
    pthread_mutex_unlock(&q36_vk_mu);
    return ok;
}

int q36_gpu_rope_qwen_mrope_rows_tensor(q36_gpu_tensor *x,
                                        uint32_t n_head,
                                        const uint32_t *positions,
                                        uint32_t n_tok) {
    if (n_head == 0 || n_tok == 0 || !positions) return 0;
    q36_gpu_tensor *gpos = q36_gpu_tensor_alloc((uint64_t)n_tok * 3u * sizeof(*positions));
    if (!gpos || !q36_gpu_tensor_write(gpos, 0, positions,
                                        (uint64_t)n_tok * 3u * sizeof(*positions))) {
        q36_gpu_tensor_free(gpos);
        return 0;
    }
    struct {
        uint32_t n_head;
        uint32_t head_dim;
        uint32_t n_tok;
    } push = { n_head, Q36_VK_N_HEAD_DIM, n_tok };
    const q36_gpu_tensor *bindings[2] = { x, gpos };
    pthread_mutex_lock(&q36_vk_mu);
    int ok = q36_vk_run_unlocked("attn_mrope", &q36_vk.rope_mrope,
                                 bindings, &push, sizeof(push), n_head, n_tok, 1);
    pthread_mutex_unlock(&q36_vk_mu);
    q36_gpu_tensor_free(gpos);
    return ok;
}

int q36_gpu_rms_norm_rope_qwen_rows_tensor(q36_gpu_tensor *dst,
                                           const q36_gpu_tensor *src,
                                           const void *model_map,
                                           uint64_t model_size,
                                           uint64_t weight_offset,
                                           uint32_t src_stride,
                                           uint32_t n_head,
                                           uint32_t pos0,
                                           uint32_t n_tok,
                                           float eps) {
    const uint32_t head_dim = Q36_VK_N_HEAD_DIM;
    uint64_t rows = (uint64_t)n_head * n_tok;
    uint64_t src_floats;
    uint64_t dst_floats;
    if (src_stride < head_dim || rows == 0) return 0;
    src_floats = (rows - 1u) * src_stride + head_dim;
    dst_floats = rows * head_dim;
    if (!q36_gpu_tensor_range_ok(src, 0, src_floats * sizeof(float)) ||
        !q36_gpu_tensor_range_ok(dst, 0, dst_floats * sizeof(float))) {
        return 0;
    }
    const float *weight = (const float *)q36_gpu_weight_bytes(model_map, model_size,
                                                              weight_offset,
                                                              head_dim * sizeof(float));
    if (!weight) return 0;
    struct {
        uint32_t src_stride;
        uint32_t n_head;
        uint32_t pos0;
        uint32_t n_tok;
        float eps;
        uint32_t pad;
    } push = { src_stride, n_head, pos0, n_tok, eps, 0u };
    pthread_mutex_lock(&q36_vk_mu);
    q36_gpu_tensor *wt = q36_vk_weight_get_unlocked(weight, head_dim * sizeof(float));
    int ok = wt != NULL;
    if (ok) {
        const q36_gpu_tensor *bindings[3] = { src, wt, dst };
        ok = q36_vk_run_unlocked("norm_rope", &q36_vk.rms_norm_rope,
                                 bindings, &push, sizeof(push),
                                 n_head, n_tok, 1);
    }
    pthread_mutex_unlock(&q36_vk_mu);
    return ok;
}

int q36_gpu_rms_norm_rope_qwen_kv_store_tensor(q36_gpu_tensor *k_cache,
                                                q36_gpu_tensor *v_cache,
                                                const q36_gpu_tensor *k,
                                                const q36_gpu_tensor *v,
                                                const void *model_map,
                                                uint64_t model_size,
                                                uint64_t weight_offset,
                                                uint32_t src_stride,
                                                uint32_t n_head,
                                                uint32_t pos0,
                                                uint32_t n_tok,
                                                uint32_t cap,
                                                float eps) {
    const uint32_t head_dim = Q36_VK_N_HEAD_DIM;
    uint64_t rows = (uint64_t)n_head * n_tok;
    uint64_t cache_values = (uint64_t)cap * n_head * head_dim;
    uint64_t src_floats;
    if (src_stride < head_dim || rows == 0 || cap == 0 ||
        pos0 >= cap || n_tok > cap - pos0) {
        return 0;
    }
    src_floats = (rows - 1u) * src_stride + head_dim;
    if (!q36_gpu_tensor_range_ok(k, 0, src_floats * sizeof(float)) ||
        !q36_gpu_tensor_range_ok(v, 0, rows * head_dim * sizeof(float)) ||
        !q36_gpu_tensor_range_ok(k_cache, 0, cache_values * sizeof(uint16_t)) ||
        !q36_gpu_tensor_range_ok(v_cache, 0, cache_values * sizeof(uint16_t))) {
        return 0;
    }
    const float *weight = (const float *)q36_gpu_weight_bytes(model_map, model_size,
                                                              weight_offset,
                                                              head_dim * sizeof(float));
    if (!weight) return 0;
    struct {
        uint32_t src_stride;
        uint32_t n_head;
        uint32_t pos0;
        uint32_t n_tok;
        uint32_t cap;
        float eps;
    } push = { src_stride, n_head, pos0, n_tok, cap, eps };
    pthread_mutex_lock(&q36_vk_mu);
    q36_gpu_tensor *wt = q36_vk_weight_get_unlocked(weight, head_dim * sizeof(float));
    int ok = wt != NULL;
    if (ok) {
        const q36_gpu_tensor *bindings[5] = { k, wt, k_cache, v, v_cache };
        ok = q36_vk_run_unlocked("norm_rope_kv", &q36_vk.rms_norm_rope_kv,
                                 bindings, &push, sizeof(push),
                                 n_head, n_tok, 1);
    }
    pthread_mutex_unlock(&q36_vk_mu);
    return ok;
}

/* Fused RMS norm + Qwen RoPE + quantized KV store (Q8_0 K / Q4_0 V).
 * Same semantics as q36_gpu_rms_norm_rope_qwen_kv_store_tensor but writes
 * quantized blocks directly on the GPU, eliminating the host round-trip. */
int q36_gpu_rms_norm_rope_qwen_kv_store_quant_tensor(q36_gpu_tensor *k_cache,
                                                q36_gpu_tensor *v_cache,
                                                const q36_gpu_tensor *k,
                                                const q36_gpu_tensor *v,
                                                const void *model_map,
                                                uint64_t model_size,
                                                uint64_t weight_offset,
                                                uint32_t src_stride,
                                                uint32_t n_head,
                                                uint32_t pos0,
                                                uint32_t n_tok,
                                                uint32_t cap,
                                                float eps,
                                                uint32_t k_row_bytes,
                                                uint32_t v_row_bytes) {
    const uint32_t head_dim = Q36_VK_N_HEAD_DIM;
    uint64_t rows = (uint64_t)n_head * n_tok;
    uint64_t src_floats;
    if (src_stride < head_dim || rows == 0 || cap == 0 ||
        pos0 >= cap || n_tok > cap - pos0) return 0;
    /* The kernel writes fixed Q8_0 K rows and Q4_0 V rows; reject any
     * other cache layout. */
    if (k_row_bytes != n_head * (head_dim / 32u) * 34u ||
        v_row_bytes != n_head * (head_dim / 32u) * 18u) return 0;
    src_floats = (rows - 1u) * src_stride + head_dim;
    if (!q36_gpu_tensor_range_ok(k, 0, src_floats * sizeof(float)) ||
        !q36_gpu_tensor_range_ok(v, 0, rows * head_dim * sizeof(float)) ||
        !q36_gpu_tensor_range_ok(k_cache, 0, (uint64_t)cap * k_row_bytes) ||
        !q36_gpu_tensor_range_ok(v_cache, 0, (uint64_t)cap * v_row_bytes)) {
        return 0;
    }
    const float *weight = (const float *)q36_gpu_weight_bytes(model_map, model_size,
                                                              weight_offset,
                                                              head_dim * sizeof(float));
    if (!weight) return 0;
    struct {
        uint32_t src_stride;
        uint32_t n_head;
        uint32_t pos0;
        uint32_t n_tok;
        uint32_t cap;
        float eps;
        uint32_t k_row_bytes;
        uint32_t v_row_bytes;
    } push = { src_stride, n_head, pos0, n_tok, cap, eps, k_row_bytes, v_row_bytes };
    pthread_mutex_lock(&q36_vk_mu);
    q36_gpu_tensor *wt = q36_vk_weight_get_unlocked(weight, head_dim * sizeof(float));
    int ok = wt != NULL;
    if (ok) {
        const q36_gpu_tensor *bindings[5] = { k, wt, k_cache, v, v_cache };
        ok = q36_vk_run_unlocked("norm_rope_kv_quant", &q36_vk.rms_norm_rope_kv_quant,
                                 bindings, &push, sizeof(push),
                                 n_head, n_tok, 1);
    }
    pthread_mutex_unlock(&q36_vk_mu);
    return ok;
}

/* Batched host convolution follows the CPU tap and SiLU arithmetic. */
typedef struct {
    float *out;
    const float *window;
    const float *kernel;
    uint32_t conv_dim;
    uint32_t n_taps;
} q36_vk_conv_silu_ctx;

static void q36_vk_conv_silu_rows(void *opaque, uint64_t row0, uint64_t row1) {
    q36_vk_conv_silu_ctx *ctx = (q36_vk_conv_silu_ctx *)opaque;

    for (uint64_t tok = row0; tok < row1; tok++) {
        const float *wt = ctx->window + tok * ctx->n_taps * ctx->conv_dim;
        float *ot = ctx->out + tok * ctx->conv_dim;
        for (uint32_t c = 0; c < ctx->conv_dim; c++) {
            float acc = 0.0f;
            for (uint32_t t = 0; t < ctx->n_taps; t++)
                acc = fmaf(wt[(uint64_t)t * ctx->conv_dim + c],ctx->kernel[(uint64_t)c * ctx->n_taps + t],acc);
            ot[c] = q36_gpu_host_silu(acc);
        }
    }
}

int q36_gpu_ssm_conv_silu_tensor(q36_gpu_tensor *out,
                                 const q36_gpu_tensor *window,
                                 const void *model_map,
                                 uint64_t model_size,
                                 uint64_t kernel_offset,
                                 uint32_t conv_dim,
                                 uint32_t n_taps,
                                 uint32_t n_tok) {
    uint64_t dim_bytes = (uint64_t)conv_dim * sizeof(float);
    uint64_t kernel_bytes = dim_bytes * n_taps;
    if (conv_dim == 0 || n_taps == 0 || n_tok == 0) return 0;
    if (!q36_gpu_tensor_range_ok(out, 0, dim_bytes * n_tok) ||
        !q36_gpu_tensor_range_ok(window, 0, kernel_bytes * n_tok)) {
        return 0;
    }

    if (q36_vk_use_gpu_recurrent()) {
        const float *kernel = (const float *)q36_gpu_weight_bytes(model_map, model_size, kernel_offset, kernel_bytes);
        if (!kernel) return 0;
        struct {
            uint32_t conv_dim;
            uint32_t n_taps;
            uint32_t n_tok;
        } push = { conv_dim, n_taps, n_tok };
        pthread_mutex_lock(&q36_vk_mu);
        q36_gpu_tensor *kt = q36_vk_weight_get_unlocked(kernel, kernel_bytes);
        int ok = kt != NULL;
        if (ok) {
            const q36_gpu_tensor *bindings[3] = { window, kt, out };
            ok = q36_vk_run_unlocked("recurrent_conv_silu", &q36_vk.conv_silu, bindings, &push, sizeof(push),
                                     (conv_dim + 255u) / 256u, n_tok, 1);
        }
        pthread_mutex_unlock(&q36_vk_mu);
        return ok;
    }

    q36_vk_conv_silu_ctx ctx;
    const float *kernel;
    const float *win;
    float *op;
    kernel = (const float *)q36_gpu_weight_bytes(model_map, model_size, kernel_offset, kernel_bytes);
    win = q36_vk_tensor_contents_labeled((q36_gpu_tensor *)window, "submit_wait_recur_conv_window");
    op = q36_vk_tensor_contents_labeled(out, "submit_wait_recur_conv_out");
    if (!kernel || !win || !op) return 0;

    ctx.out = op;
    ctx.window = win;
    ctx.kernel = kernel;
    ctx.conv_dim = conv_dim;
    ctx.n_taps = n_taps;
    if ((uint64_t)n_tok * conv_dim >= 8192u) q36_gpu_parallel_for_rows(n_tok, 2, q36_vk_conv_silu_rows, &ctx);
    else q36_vk_conv_silu_rows(&ctx, 0, n_tok);
    return 1;
}

/* Delta-net q/k head assembly on the host: group gather plus the
 * q36_l2_norm() float accumulation, like the loop in q36_forward_recurrent().
 * conv_stride is the per-token float stride of the conv tensor (its rows
 * carry the v part after the q/k groups). */
typedef struct {
    float *q;
    float *k;
    const float *conv;
    uint32_t n_heads;
    uint32_t n_groups;
    uint32_t state_dim;
    uint32_t conv_stride;
    uint64_t head_floats;
    float eps;
} q36_vk_delta_qk_ctx;

static void q36_vk_delta_qk_rows(void *opaque, uint64_t row0, uint64_t row1) {
    q36_vk_delta_qk_ctx *ctx = (q36_vk_delta_qk_ctx *)opaque;

    for (uint64_t tok = row0; tok < row1; tok++) {
        const float *ct = ctx->conv + tok * ctx->conv_stride;
        float *qt = ctx->q + tok * ctx->head_floats;
        float *kt = ctx->k + tok * ctx->head_floats;
        for (uint32_t h = 0; h < ctx->n_heads; h++) {
            uint32_t g = h % ctx->n_groups;
            memcpy(qt + (uint64_t)h * ctx->state_dim, ct + (uint64_t)g * ctx->state_dim,
                   (size_t)ctx->state_dim * sizeof(float));
            memcpy(kt + (uint64_t)h * ctx->state_dim, ct + ((uint64_t)ctx->n_groups + g) * ctx->state_dim,
                   (size_t)ctx->state_dim * sizeof(float));
            q36_gpu_host_l2_norm(qt + (uint64_t)h * ctx->state_dim,ctx->state_dim,ctx->eps);
            q36_gpu_host_l2_norm(kt + (uint64_t)h * ctx->state_dim,ctx->state_dim,ctx->eps);
        }
    }
}

int q36_gpu_delta_qk_l2_norm_tensor(q36_gpu_tensor *q_out,
                                    q36_gpu_tensor *k_out,
                                    const q36_gpu_tensor *conv,
                                    uint32_t n_heads,
                                    uint32_t n_groups,
                                    uint32_t state_dim,
                                    uint32_t conv_stride,
                                    uint32_t n_tok,
                                    float eps) {
    uint64_t head_floats = (uint64_t)n_heads * state_dim;
    uint64_t head_bytes = head_floats * n_tok * sizeof(float);
    uint64_t conv_bytes;
    if (n_heads == 0 || n_groups == 0 || state_dim == 0 || n_tok == 0) return 0;
    if (conv_stride < 2u * n_groups * state_dim) return 0;
    conv_bytes = ((uint64_t)conv_stride * (n_tok - 1u) + 2u * (uint64_t)n_groups * state_dim) * sizeof(float);
    if (!q36_gpu_tensor_range_ok(q_out, 0, head_bytes) ||
        !q36_gpu_tensor_range_ok(k_out, 0, head_bytes) ||
        !q36_gpu_tensor_range_ok(conv, 0, conv_bytes)) {
        return 0;
    }

    if (q36_vk_use_gpu_recurrent()) {
        struct {
            uint32_t n_heads;
            uint32_t n_groups;
            uint32_t state_dim;
            uint32_t conv_stride;
            uint32_t n_tok;
            float eps;
        } push = { n_heads, n_groups, state_dim, conv_stride, n_tok, eps };
        const q36_gpu_tensor *bindings[3] = { conv, q_out, k_out };
        pthread_mutex_lock(&q36_vk_mu);
        int ok = q36_vk_run_unlocked("delta_qk_l2", &q36_vk.delta_qk, bindings, &push, sizeof(push), n_heads, n_tok, 1);
        pthread_mutex_unlock(&q36_vk_mu);
        return ok;
    }

    q36_vk_delta_qk_ctx ctx;
    const float *cp;
    float *qp;
    float *kp;
    cp = q36_vk_tensor_contents_labeled((q36_gpu_tensor *)conv, "submit_wait_delta_qk_conv");
    qp = q36_vk_tensor_contents_labeled(q_out, "submit_wait_delta_qk_q");
    kp = q36_vk_tensor_contents_labeled(k_out, "submit_wait_delta_qk_k");
    if (!cp || !qp || !kp) return 0;

    ctx.q = qp;
    ctx.k = kp;
    ctx.conv = cp;
    ctx.n_heads = n_heads;
    ctx.n_groups = n_groups;
    ctx.state_dim = state_dim;
    ctx.conv_stride = conv_stride;
    ctx.head_floats = head_floats;
    ctx.eps = eps;
    if ((uint64_t)n_tok * n_heads * state_dim >= 16384u) q36_gpu_parallel_for_rows(n_tok, 2, q36_vk_delta_qk_rows, &ctx);
    else q36_vk_delta_qk_rows(&ctx, 0, n_tok);
    return 1;
}

int q36_gpu_delta_qkv_l2_norm_tensor(q36_gpu_tensor *q_out,
                                     q36_gpu_tensor *k_out,
                                     q36_gpu_tensor *v_out,
                                     const q36_gpu_tensor *conv,
                                     uint32_t n_heads,
                                     uint32_t n_groups,
                                     uint32_t state_dim,
                                     uint32_t conv_stride,
                                     uint32_t n_tok,
                                     float eps) {
    uint64_t head_floats = (uint64_t)n_heads * state_dim;
    uint64_t head_bytes = head_floats * n_tok * sizeof(float);
    uint64_t conv_floats;
    if (!q36_vk_use_gpu_recurrent() ||
        n_heads == 0 || n_groups == 0 || state_dim == 0 || n_tok == 0) return 0;
    if (conv_stride < 2u * n_groups * state_dim + head_floats) return 0;
    conv_floats = (uint64_t)conv_stride * (n_tok - 1u) +
                  2u * (uint64_t)n_groups * state_dim + head_floats;
    if (!q36_gpu_tensor_range_ok(q_out, 0, head_bytes) ||
        !q36_gpu_tensor_range_ok(k_out, 0, head_bytes) ||
        !q36_gpu_tensor_range_ok(v_out, 0, head_bytes) ||
        !q36_gpu_tensor_range_ok(conv, 0, conv_floats * sizeof(float))) {
        return 0;
    }
    struct {
        uint32_t n_heads;
        uint32_t n_groups;
        uint32_t state_dim;
        uint32_t conv_stride;
        uint32_t n_tok;
        float eps;
    } push = { n_heads, n_groups, state_dim, conv_stride, n_tok, eps };
    const q36_gpu_tensor *bindings[4] = { conv, q_out, k_out, v_out };
    pthread_mutex_lock(&q36_vk_mu);
    int ok = q36_vk_run_unlocked("delta_qkv_l2", &q36_vk.delta_qkv, bindings,
                                 &push, sizeof(push), n_heads, n_tok, 1);
    pthread_mutex_unlock(&q36_vk_mu);
    return ok;
}

/* Host-side per-head gate prep (64 scalars): decay = expf(softplus(alpha +
 * dt_bias) * a) and beta = sigmoid(beta_raw), exactly the elementwise loop
 * before q36_delta_net_decode() plus its expf, so the shader never needs a
 * GPU exp that would round differently from libm. */
typedef struct {
    float *gb;
    const float *alpha;
    const float *beta;
    const float *dt;
    const float *a;
    uint32_t n_heads;
} q36_vk_delta_gates_ctx;

static void q36_vk_delta_gates_rows(void *opaque, uint64_t row0, uint64_t row1) {
    q36_vk_delta_gates_ctx *ctx = (q36_vk_delta_gates_ctx *)opaque;

    for (uint64_t tok = row0; tok < row1; tok++) {
        const float *at = ctx->alpha + tok * ctx->n_heads;
        const float *bt = ctx->beta + tok * ctx->n_heads;
        float *gt = ctx->gb + tok * 2u * ctx->n_heads;
        for (uint32_t h = 0; h < ctx->n_heads; h++) {
            gt[h] = expf(q36_gpu_host_softplus(at[h] + ctx->dt[h]) * ctx->a[h]);
            gt[ctx->n_heads + h] = q36_vk_sigmoid_stable(bt[h]);
        }
    }
}

int q36_gpu_delta_net_gates_tensor(q36_gpu_tensor *gb,
                                   const q36_gpu_tensor *alpha,
                                   const q36_gpu_tensor *beta,
                                   const void *model_map,
                                   uint64_t model_size,
                                   uint64_t dt_bias_offset,
                                   uint64_t a_offset,
                                   uint32_t n_heads,
                                   uint32_t n_tok) {
    uint64_t bytes = (uint64_t)n_heads * sizeof(float);
    if (n_heads == 0 || n_tok == 0) return 0;
    if (!q36_gpu_tensor_range_ok(gb, 0, 2u * bytes * n_tok) ||
        !q36_gpu_tensor_range_ok(alpha, 0, bytes * n_tok) ||
        !q36_gpu_tensor_range_ok(beta, 0, bytes * n_tok)) {
        return 0;
    }

    if (q36_vk_use_gpu_recurrent()) {
        const float *dt = (const float *)q36_gpu_weight_bytes(model_map, model_size, dt_bias_offset, bytes);
        const float *a = (const float *)q36_gpu_weight_bytes(model_map, model_size, a_offset, bytes);
        if (!dt || !a) return 0;
        struct {
            uint32_t n_heads;
            uint32_t n_tok;
        } push = { n_heads, n_tok };
        pthread_mutex_lock(&q36_vk_mu);
        q36_gpu_tensor *dt_t = q36_vk_weight_get_unlocked(dt, bytes);
        q36_gpu_tensor *a_t = dt_t ? q36_vk_weight_get_unlocked(a, bytes) : NULL;
        int ok = dt_t != NULL && a_t != NULL;
        if (ok) {
            const q36_gpu_tensor *bindings[5] = { alpha, beta, dt_t, a_t, gb };
            ok = q36_vk_run_unlocked("delta_gates", &q36_vk.delta_gates, bindings, &push, sizeof(push),
                                     (n_heads + 63u) / 64u, n_tok, 1);
        }
        pthread_mutex_unlock(&q36_vk_mu);
        return ok;
    }

    q36_vk_delta_gates_ctx ctx;
    const float *dt;
    const float *a;
    const float *alpha_host;
    const float *beta_host;
    float *gb_host;
    dt = (const float *)q36_gpu_weight_bytes(model_map, model_size, dt_bias_offset, bytes);
    a = (const float *)q36_gpu_weight_bytes(model_map, model_size, a_offset, bytes);
    alpha_host = q36_vk_tensor_contents_labeled((q36_gpu_tensor *)alpha, "submit_wait_delta_gates_alpha");
    beta_host = q36_vk_tensor_contents_labeled((q36_gpu_tensor *)beta, "submit_wait_delta_gates_beta");
    gb_host = q36_vk_tensor_contents_labeled(gb, "submit_wait_delta_gates_out");
    if (!dt || !a || !alpha_host || !beta_host || !gb_host) return 0;

    ctx.gb = gb_host;
    ctx.alpha = alpha_host;
    ctx.beta = beta_host;
    ctx.dt = dt;
    ctx.a = a;
    ctx.n_heads = n_heads;
    if ((uint64_t)n_tok * n_heads >= 128u) q36_gpu_parallel_for_rows(n_tok, 2, q36_vk_delta_gates_rows, &ctx);
    else q36_vk_delta_gates_rows(&ctx, 0, n_tok);
    return 1;
}

/* n_tok sequential state updates in one dispatch: the kernel loops tokens
 * inside the workgroup, preserving the exact per-head chain order, so a
 * prefill batch costs one dispatch instead of n_tok barrier-separated
 * ones (per-dispatch overhead is what bounds this stack). */
int q36_gpu_delta_net_decode_from_tensor(q36_gpu_tensor *state,
                                    const q36_gpu_tensor *initial,
                                    const q36_gpu_tensor *q,
                                    const q36_gpu_tensor *k,
                                    const q36_gpu_tensor *v,
                                    const q36_gpu_tensor *gb,
                                    q36_gpu_tensor *out,
                                    uint32_t n_heads,
                                    uint32_t state_dim,
                                    uint32_t n_tok,
                                    bool readout) {
    uint64_t vec_bytes = (uint64_t)n_heads * state_dim * sizeof(float);
    uint64_t gb_bytes = 2u * (uint64_t)n_heads * sizeof(float);
    uint64_t state_bytes = vec_bytes * state_dim;
    bool state_f16 = state && state->bytes == state_bytes / 2u;
    if (n_heads == 0 || state_dim == 0 || state_dim > 128 || n_tok == 0) return 0;
    if (!q36_gpu_tensor_range_ok(state, 0, state_f16 ? state_bytes / 2u : state_bytes) ||
        (initial && q36_gpu_tensor_bytes(initial) != q36_gpu_tensor_bytes(state)) ||
        !q36_gpu_tensor_range_ok(q, 0, vec_bytes * n_tok) ||
        !q36_gpu_tensor_range_ok(k, 0, vec_bytes * n_tok) ||
        !q36_gpu_tensor_range_ok(v, 0, vec_bytes * n_tok) ||
        !q36_gpu_tensor_range_ok(gb, 0, gb_bytes * n_tok) ||
        !q36_gpu_tensor_range_ok(out, 0, vec_bytes * n_tok)) {
        return 0;
    }

    /* Wider matrix batches retain the established half-state boundaries. */
    if (state_f16 && !q36_vk_micro_batch && !q36_gpu_dense_prefill_exact && n_tok > 1024u) {
        int ok = 1;
        for (uint32_t t = 0; ok && t < n_tok; t += 1024u) {
            uint32_t count = n_tok - t < 1024u ? n_tok - t : 1024u;
            q36_gpu_tensor *rows[5] = {0};
            const q36_gpu_tensor *src[5] = {q, k, v, gb, out};
            for (unsigned i = 0; i < 5; i++) {
                uint64_t bytes = i == 3 ? gb_bytes : vec_bytes;
                rows[i] = q36_gpu_tensor_view((q36_gpu_tensor *)src[i], t * bytes, count * bytes);
                if (!rows[i]) ok = 0;
            }
            if (ok) ok = q36_gpu_delta_net_decode_from_tensor(state, t ? NULL : initial,
                rows[0], rows[1], rows[2], rows[3], rows[4], n_heads, state_dim, count, readout);
            for (unsigned i = 0; i < 5; i++) q36_gpu_tensor_free(rows[i]);
        }
        return ok;
    }

    bool reg_supported = q36_vk_micro_batch && n_tok <= 8u &&
        state_dim == 128u && q36_vk_use_delta_decode() &&
        (state_f16 ? q36_vk.bc250 : q36_vk_use_delta_reg());
    bool verify_reg = reg_supported && n_tok > 1u;
    if (initial && !reg_supported) {
        if (!q36_gpu_tensor_copy(state, 0, initial, 0, q36_gpu_tensor_bytes(state))) return 0;
        initial = NULL;
    }
    /* Other kernels need separate dispatches to preserve decode rounding. */
    if (q36_vk_micro_batch && n_tok > 1u && !verify_reg) {
        int ok = 1;
        for (uint32_t t = 0; ok && t < n_tok; t++) {
            q36_gpu_tensor *rows[5];
            const q36_gpu_tensor *src[5] = {q, k, v, gb, out};
            for (unsigned i = 0; i < 5; i++) {
                uint64_t bytes = i == 3 ? gb_bytes : vec_bytes;
                rows[i] = q36_gpu_tensor_view((q36_gpu_tensor *)src[i], t * bytes, bytes);
                if (!rows[i]) ok = 0;
            }
            if (ok) ok = q36_gpu_delta_net_decode_tensor(state, rows[0], rows[1], rows[2],
                                                         rows[3], rows[4], n_heads, state_dim, 1);
            for (unsigned i = 0; i < 5; i++) q36_gpu_tensor_free(rows[i]);
        }
        return ok;
    }

    struct {
        uint32_t n_heads;
        uint32_t state_dim;
        uint32_t n_tok;
    } push = { n_heads, state_dim, n_tok };
    const q36_gpu_tensor *bindings[7] = { state, q, k, v, gb, out, initial };
    q36_vk_kernel *kernel = &q36_vk.delta_net;
    const char *name = "delta_net";
    uint32_t groups_y = 1;
    if (n_tok >= 32u && state_dim == 128u && q36_vk_use_delta_col_prefill() &&
        !(state_f16 && q36_gpu_dense_prefill_exact)) {
        /* Four columns share each q/k vector, so a 128-token window stays
         * cache-friendly while avoiding an intermediate state round-trip. */
        int ok = 1;
        pthread_mutex_lock(&q36_vk_mu);
        for (uint32_t t0 = 0; ok && t0 < n_tok; t0 += 128u) {
            struct {
                uint32_t n_heads;
                uint32_t state_dim;
                uint32_t tok0;
                uint32_t tok_end;
            } cpush = { n_heads, state_dim, t0,
                        t0 + 128u < n_tok ? t0 + 128u : n_tok };
            ok = q36_vk_run_unlocked("delta_net_cols",
                                     state_f16 ? &q36_vk.delta_net_cols_f16 :
                                                 &q36_vk.delta_net_cols,
                                     bindings, &cpush, sizeof(cpush),
                                     n_heads, (state_dim + 3u) / 4u, 1);
        }
        pthread_mutex_unlock(&q36_vk_mu);
        return ok;
    } else if (state_dim == 128u && q36_vk_use_delta_decode()) {
        bool reg = state_f16 || q36_vk_use_delta_reg();
        kernel = state_f16 ? ((verify_reg || (q36_gpu_dense_prefill_exact && n_tok > 1u)) ?
                                           &q36_vk.delta_net_verify_reg_f16 :
                                           &q36_vk.delta_net_decode_reg_f16) :
                 reg ? &q36_vk.delta_net_decode_reg :
                       &q36_vk.delta_net_decode;
        if (initial) {
            if (state_f16) kernel = readout ? &q36_vk.delta_net_verify_from_f16 :
                                             &q36_vk.delta_net_replay_from_f16;
            else kernel = readout ? &q36_vk.delta_net_verify_from :
                                    &q36_vk.delta_net_replay_from;
        }
        name = "delta_net_decode";
        groups_y = state_dim / (reg ? 8u : 32u);
    } else if (q36_vk_use_delta_fast_prefill()) {
        kernel = &q36_vk.delta_net_fast;
        name = "delta_net_fast";
    }
    pthread_mutex_lock(&q36_vk_mu);
    int ok = q36_vk_run_unlocked(name, kernel, bindings, &push, sizeof(push),
                                 n_heads, groups_y, 1);
    pthread_mutex_unlock(&q36_vk_mu);
    return ok;
}

int q36_gpu_delta_net_decode_tensor(q36_gpu_tensor *state,
                                    const q36_gpu_tensor *q,
                                    const q36_gpu_tensor *k,
                                    const q36_gpu_tensor *v,
                                    const q36_gpu_tensor *gb,
                                    q36_gpu_tensor *out,
                                    uint32_t n_heads,
                                    uint32_t state_dim,
                                    uint32_t n_tok) {
    return q36_gpu_delta_net_decode_from_tensor(state, NULL, q, k, v, gb, out,
                                                n_heads, state_dim, n_tok, true);
}

/* KV cache append, the GPU twin of q36_full_attn_cache_store(): row t of
 * k/v lands at position pos0 + t.  Rows are host-converted when the fast
 * f16 GPU append path is not applicable. */
typedef enum {
    Q36_VK_KV_DEFAULT, Q36_VK_KV_PROJECT, Q36_VK_KV_SEARCH, Q36_VK_KV_Q8_FIT
} q36_vk_kv_fit;

static int q36_vk_kv_store(q36_gpu_tensor *k_cache,
                                 q36_gpu_tensor *v_cache,
                                 const q36_gpu_tensor *k,
                                 const q36_gpu_tensor *v,
                                 uint32_t pos0,
                                 uint32_t n_tok,
                                 uint32_t cap,
                                 uint32_t k_row,
                                 uint32_t v_row,
                                 uint32_t k_cache_type,
                                 uint32_t v_cache_type,
                                 uint32_t k_cache_row_bytes,
                                 uint32_t v_cache_row_bytes, uint32_t src_stride,
                                 q36_vk_kv_fit fit, bool aligned) {
    bool fit_values = fit != Q36_VK_KV_DEFAULT;
    bool search = fit == Q36_VK_KV_SEARCH;
    bool refit = fit == Q36_VK_KV_Q8_FIT;
    const float *k_host;
    const float *v_host;
    unsigned char *kc;
    unsigned char *vc;
    q36_vk_prof_scope prof;
    int ok = 0;
    uint32_t k_expect;
    uint32_t v_expect;
    if (cap == 0 || n_tok == 0 || pos0 >= cap || n_tok > cap - pos0 || k_row == 0 || v_row == 0) return 0;
    if (k_cache_type > 2u || v_cache_type > 2u || k_cache_row_bytes == 0 || v_cache_row_bytes == 0) return 0;
    k_expect = q36_vk_kv_cache_row_bytes(k_cache_type, k_row);
    v_expect = q36_vk_kv_cache_row_bytes(v_cache_type, v_row);
    if (k_cache_row_bytes != k_expect || v_cache_row_bytes != v_expect) return 0;
    if (aligned && (k_cache_type!=1 || v_cache_type!=2 || k_row!=v_row ||
                    k_row>512 || k_row%64)) return 0;
    if (src_stride && (src_stride<k_row || src_stride<v_row)) return 0;
    uint32_t ks=src_stride ? src_stride : k_row, vs=src_stride ? src_stride : v_row;
    if (!q36_gpu_tensor_range_ok(k, 0, ((uint64_t)(n_tok-1)*ks+k_row)*sizeof(float)) ||
        !q36_gpu_tensor_range_ok(v, 0, ((uint64_t)(n_tok-1)*vs+v_row)*sizeof(float)) ||
        !q36_gpu_tensor_range_ok(k_cache, 0, (uint64_t)cap * k_cache_row_bytes) ||
        !q36_gpu_tensor_range_ok(v_cache, 0, (uint64_t)cap * v_cache_row_bytes)) {
        return 0;
    }
    if (k_cache_type == 0u && v_cache_type == 0u &&
        k_cache_row_bytes == k_row * sizeof(uint16_t) &&
        v_cache_row_bytes == v_row * sizeof(uint16_t) &&
        (k_row % 2u) == 0u && (v_row % 2u) == 0u &&
        q36_vk_env_default_on("Q36_VK_GPU_KV_STORE")) {
        struct {
            uint32_t k_row;
            uint32_t v_row;
            uint32_t pos0;
            uint32_t src_stride;
        } push = { k_row, v_row, pos0, src_stride };
        const q36_gpu_tensor *bindings[4] = { k_cache, v_cache, k, v };
        uint32_t row_max = k_row > v_row ? k_row : v_row;
        pthread_mutex_lock(&q36_vk_mu);
        q36_vk_kernel *kernel = fit_values ? &q36_vk.kv_store_qwen4_half : &q36_vk.kv_store;
        ok = q36_vk_run_unlocked("attn_kv_store", kernel, bindings, &push, sizeof(push),
                                 (row_max / 2u + 255u) / 256u, n_tok, 1);
        pthread_mutex_unlock(&q36_vk_mu);
        if (ok) return 1;
        ok = 0;
    }

    /* Qwen3.6 MoE has two 256-wide KV heads. */
    bool fit_moe = !fit_values && v_row == 2*256 && v_cache_type == 2u;
    /* GPU quantized KV store: writes Q8_0/Q4_0 blocks directly on the GPU,
     * avoiding the host round-trip that costs ~200 pipeline flushes per run. */
    if ((k_row % 32u) == 0u && (v_row % 32u) == 0u &&
        k_row <= 1024u && v_row <= 1024u &&
        (k_cache_type != 2u || k_row % 64u == 0u) &&
        (!fit_values || (k_row%64u==0 && v_row%64u==0)) &&
        k_cache_type >= 1u && k_cache_type <= 2u &&
        v_cache_type >= 1u && v_cache_type <= 2u &&
        q36_vk_env_default_on("Q36_VK_GPU_KV_STORE")) {
        uint32_t layout=(aligned ? 4u : 0u) | (refit ? 16u : 0u);
        uint32_t vtype=fit_values && v_cache_type==2u ? 3u : v_cache_type;
        if (search) vtype|=8u;
        struct { uint32_t row_elems; uint32_t cache_row_bytes; uint32_t pos0; uint32_t src_stride; uint32_t qtype; } kpush =
            { k_row, k_cache_row_bytes, pos0, ks, k_cache_type|layout };
        struct { uint32_t row_elems; uint32_t cache_row_bytes; uint32_t pos0; uint32_t src_stride; uint32_t qtype; } vpush =
            { v_row, v_cache_row_bytes, pos0, vs, vtype|layout };
        const q36_gpu_tensor *kbind[2] = { k_cache, k };
        const q36_gpu_tensor *vbind[2] = { v_cache, v };
        pthread_mutex_lock(&q36_vk_mu);
        bool striped_key=fit_values || k_cache_type==2u;
        bool striped_value=fit_values || fit_moe;
        q36_vk_kernel *stripes=q36_vk.subgroup_shuffle && q36_vk.subgroup_size>=32 ?
            &q36_vk.kv_store_qwen4 : &q36_vk.kv_store_q4_key;
        ok = q36_vk_run_unlocked("kv_store_quant_k", striped_key ?
                                 stripes : &q36_vk.kv_store_quant,
                                 kbind, &kpush, sizeof(kpush),
                                 striped_key ? k_row / 64u : 1u, n_tok, 1);
        if (ok) {
            ok=q36_vk_run_unlocked("kv_store_quant_v",striped_value ? stripes : &q36_vk.kv_store_quant,
                                    vbind,&vpush,sizeof(vpush),striped_value ? v_row/64u : 1u,n_tok,1);
        }
        pthread_mutex_unlock(&q36_vk_mu);
        if (ok) return 1;
        ok = 0;
    }

    q36_vk_prof_scope_begin(&prof, "attn_kv_store_host");
    k_host = q36_vk_tensor_contents_labeled((q36_gpu_tensor *)k, "submit_wait_attn_kv_k");
    v_host = q36_vk_tensor_contents_labeled((q36_gpu_tensor *)v, "submit_wait_attn_kv_v");
    kc = q36_vk_tensor_contents_labeled(k_cache, "submit_wait_attn_kv_k_cache");
    vc = q36_vk_tensor_contents_labeled(v_cache, "submit_wait_attn_kv_v_cache");
    if (!k_host || !v_host || !kc || !vc) goto done;

    for (uint32_t t = 0; t < n_tok; t++) {
        uint64_t pos = pos0 + t;
        const float *kt = k_host + (uint64_t)t * ks;
        const float *vt = v_host + (uint64_t)t * vs;
        unsigned char *kdst = kc + pos * k_cache_row_bytes;
        unsigned char *vdst = vc + pos * v_cache_row_bytes;
        if (aligned) {
            unsigned char key[544], value[288];
            unsigned blocks=k_row/32, header=2*blocks;
            q36_quant_q8_0(kt,key,k_row);
            if (search) q36_quant_q4_0_search(vt,value,v_row);
            else q36_quant_q4_0_value(vt,value,v_row);
            for (unsigned block=0;block<blocks;block++) {
                memcpy(kdst+2*block,key+34*block,2);
                memcpy(vdst+2*block,value+18*block,2);
                memcpy(vdst+header+16*block,value+18*block+2,16);
                for (unsigned i=0;i<8;i++) for (unsigned j=0;j<4;j++)
                    kdst[header+32*block+4*i+j]=key[34*block+2+i+8*j];
            }
            continue;
        }
        if (k_cache_type == 0u) {
            uint16_t *h = (uint16_t *)kdst;
            for (uint32_t i = 0; i < k_row; i++) h[i] = q36_quant_f32_to_f16(kt[i]);
        } else if (k_cache_type == 1u) {
            if (refit) q36_quant_q8_0_fit(kt, kdst, k_row);
            else q36_quant_q8_0(kt, kdst, k_row);
        } else {
            q36_quant_q4_0_key(kt,kdst,k_row);
        }
        if (v_cache_type == 0u) {
            uint16_t *h = (uint16_t *)vdst;
            for (uint32_t i = 0; i < v_row; i++) h[i] = q36_quant_f32_to_f16(vt[i]);
        } else if (v_cache_type == 1u) {
            if (refit) q36_quant_q8_0_fit(vt, vdst, v_row);
            else q36_quant_q8_0(vt, vdst, v_row);
        } else {
            if (search) q36_quant_q4_0_search(vt,vdst,v_row);
            else if (fit_values) q36_quant_q4_0_value(vt,vdst,v_row);
            else if (fit_moe) q36_quant_q4_0_key(vt,vdst,v_row);
            else q36_quant_q4_0_kv(vt,vdst,v_row);
        }
    }
    ok = 1;
done:
    q36_vk_prof_scope_end(&prof);
    return ok;
}

int q36_gpu_attn_kv_store_tensor(q36_gpu_tensor *kc, q36_gpu_tensor *vc,
        const q36_gpu_tensor *k, const q36_gpu_tensor *v, uint32_t pos, uint32_t n,
        uint32_t cap, uint32_t kw, uint32_t vw, uint32_t kt, uint32_t vt, uint32_t kb, uint32_t vb) {
    /* The 27B model has four 256-wide KV heads. */
    q36_vk_kv_fit fit = vw==4*256 && kt==2 && vt==2 ? Q36_VK_KV_SEARCH : Q36_VK_KV_DEFAULT;
    return q36_vk_kv_store(kc,vc,k,v,pos,n,cap,kw,vw,kt,vt,kb,vb,0,fit,false);
}

int q36_gpu_muse_q4_1_store(q36_gpu_tensor *kc,q36_gpu_tensor *vc,
        const q36_gpu_tensor *k,const q36_gpu_tensor *v,
        const q36_gpu_tensor *q,uint32_t pos,uint32_t n) {
    if (!kc || !vc || !k || !v || !q || !n || n>UINT32_MAX-pos) return 0;
    uint64_t bytes=q36_muse_global_bytes(pos+n);
    if (q36_gpu_tensor_bytes(q)<16384ull*n || q36_gpu_tensor_bytes(kc)<bytes || q36_gpu_tensor_bytes(vc)<bytes ||
        q36_gpu_tensor_bytes(k)<1024ull*n || q36_gpu_tensor_bytes(v)<1024ull*n) return 0;
    const q36_gpu_tensor *keys[]={kc,k,q}, *values[]={vc,v,q};
    uint32_t pk[]={pos,1}, pv[]={pos,0};
    pthread_mutex_lock(&q36_vk_mu);
    int ok=q36_vk_run_unlocked("muse_key",&q36_vk.muse_q4_1,keys,pk,sizeof pk,8,n,1) &&
           q36_vk_run_unlocked("muse_value",&q36_vk.muse_q4_1,values,pv,sizeof pv,8,n,1);
    pthread_mutex_unlock(&q36_vk_mu);
    return ok;
}

int q36_gpu_muse_kv_store(q36_gpu_tensor *kc,q36_gpu_tensor *vc,
        const q36_gpu_tensor *k,const q36_gpu_tensor *v,uint32_t pos,uint32_t n,
        uint32_t cap,uint32_t width,uint32_t kt,uint32_t vt,bool aligned) {
    if (aligned && (!q36_gpu_muse_aligned() || width!=256)) return 0;
    q36_vk_kv_fit fit = kt==1 && vt==2 ? Q36_VK_KV_SEARCH : Q36_VK_KV_PROJECT;
    return q36_vk_kv_store(kc,vc,k,v,pos,n,cap,width,width,kt,vt,
        q36_vk_kv_cache_row_bytes(kt,width),q36_vk_kv_cache_row_bytes(vt,width),0,fit,aligned);
}

int q36_gpu_qwen4_nvfp4(q36_gpu_tensor *kc, q36_gpu_tensor *vc,
        const q36_gpu_tensor *k, const q36_gpu_tensor *v, uint32_t pos, uint32_t cap,
        uint32_t n, uint32_t stride) {
    if (!n || n>65535 || pos>cap || n>cap-pos || stride<512) return 0;
    uint64_t bytes=((uint64_t)(n-1)*stride+512)*sizeof(float);
    if (!q36_gpu_tensor_range_ok(k,0,bytes) || !q36_gpu_tensor_range_ok(v,0,bytes) ||
        !q36_gpu_tensor_range_ok(kc,0,288ull*cap) ||
        !q36_gpu_tensor_range_ok(vc,0,288ull*cap)) return 0;
    const q36_gpu_tensor *keys[]={kc,k}, *values[]={vc,v};
    uint32_t kp[]={pos,stride,1}, vp[]={pos,stride,0};
    pthread_mutex_lock(&q36_vk_mu);
    int ok=q36_vk_run_unlocked("nvfp4_k",&q36_vk.nvfp4,keys,kp,sizeof kp,8,n,1) &&
           q36_vk_run_unlocked("nvfp4_v",&q36_vk.nvfp4,values,vp,sizeof vp,8,n,1);
    pthread_mutex_unlock(&q36_vk_mu);
    return ok;
}

int q36_gpu_qwen4_kv_store(q36_gpu_tensor *kc, q36_gpu_tensor *vc,
        const q36_gpu_tensor *k, const q36_gpu_tensor *v, uint32_t pos, uint32_t cap,
        uint32_t kt, uint32_t vt, uint32_t n, uint32_t src_stride, bool aligned, bool qwen4) {
    q36_vk_kv_fit fit = Q36_VK_KV_PROJECT;
    if (vt==2 && (kt==2 || (qwen4 && kt==1))) fit = Q36_VK_KV_SEARCH;
    if (!qwen4 && kt==1 && vt==1) fit = Q36_VK_KV_Q8_FIT;
    if (aligned && (kt!=1u || vt!=2u)) return 0;
    return q36_vk_kv_store(kc,vc,k,v,pos,n,cap,512,512,kt,vt,
        q36_vk_kv_cache_row_bytes(kt,512),q36_vk_kv_cache_row_bytes(vt,512),src_stride,fit,aligned);
}

/* Full-attention decode: score pass then softmax/weighted-sum/gating pass,
 * mirroring the per-head loop in q36_forward_full_attn().  Causal batch:
 * query row t (absolute position pos0 + t) attends keys 0..pos0+t.  One
 * score dispatch covers the whole chunk (token on workgroup z), the softmax
 * runs on the host for every token after one flush, then one reduce
 * dispatch finishes it, so the cost is one GPU round-trip and two
 * dispatches per batch instead of per token.  scores is caller scratch of
 * n_tok * n_head * (pos0 + n_tok) floats and is clobbered. */
typedef struct {
    float *aux;
    float *scores;
    const float *qg;
    const float *sinks;
    uint64_t score_stride;
    uint64_t qg_stride;
    uint64_t aux_floats;
    uint32_t pos0;
    uint32_t n_head;
    uint32_t head_dim;
    bool has_sinks;
} q36_vk_attn_host_ctx;

static void q36_vk_attn_host_rows(void *opaque, uint64_t row0, uint64_t row1) {
    q36_vk_attn_host_ctx *ctx = (q36_vk_attn_host_ctx *)opaque;

    for (uint64_t tok = row0; tok < row1; tok++) {
        uint32_t n_kv = ctx->pos0 + (uint32_t)tok + 1u;
        float *stok = ctx->scores + tok * ctx->score_stride;
        float *atok = ctx->aux + tok * ctx->aux_floats;
        const float *gtok = ctx->qg + tok * ctx->qg_stride;
        for (uint32_t h = 0; h < ctx->n_head; h++) {
            float *sh = stok + (uint64_t)h * n_kv;
            float max_score = ctx->has_sinks ? ctx->sinks[h] : -INFINITY;
            double denom = 0.0;
            for (uint32_t t = 0; t < n_kv; t++) {
                if (sh[t] > max_score) max_score = sh[t];
            }
            if (ctx->has_sinks) denom = exp((double)ctx->sinks[h] - (double)max_score);
            for (uint32_t t = 0; t < n_kv; t++) {
                float w = expf(sh[t] - max_score);
                denom += w;
                sh[t] = w;
            }
            atok[h] = denom > 0.0 ? (float)(1.0 / denom) : 1.0f;
            for (uint32_t j = 0; j < ctx->head_dim; j++) {
                float g = gtok[(uint64_t)h * 2u * ctx->head_dim + ctx->head_dim + j];
                atok[ctx->n_head + (uint64_t)h * ctx->head_dim + j] = 1.0f / (1.0f + expf(-g));
            }
        }
    }
}

int q36_gpu_attn_decode_tensor(q36_gpu_tensor *out,
                               const q36_gpu_tensor *q,
                               const q36_gpu_tensor *qg,
                               const q36_gpu_tensor *k_cache,
                               const q36_gpu_tensor *v_cache,
                               q36_gpu_tensor *scores,
                               const void *model_map,
                               uint64_t model_size,
                               uint64_t sinks_offset,
                               bool has_sinks,
                               uint32_t pos0,
                               uint32_t n_tok,
                               uint32_t n_head,
                               uint32_t n_head_kv,
                               uint32_t head_dim,
                               uint32_t k_cache_type,
                               uint32_t v_cache_type,
                               uint32_t k_cache_row_bytes,
                               uint32_t v_cache_row_bytes) {
    uint32_t kv_max = pos0 + n_tok;
    uint64_t q_bytes = (uint64_t)n_head * head_dim * sizeof(float);
    uint64_t qg_stride = 2u * (uint64_t)n_head * head_dim;
    uint64_t k_cache_bytes = (uint64_t)kv_max * k_cache_row_bytes;
    uint64_t v_cache_bytes = (uint64_t)kv_max * v_cache_row_bytes;
    uint64_t score_stride = (uint64_t)n_head * kv_max * sizeof(float);
    uint64_t aux_floats = (uint64_t)n_head + (uint64_t)n_head * head_dim;
    const float *sinks = NULL;
    q36_gpu_tensor *aux;
    int ok = 1;
    uint32_t k_expect;
    uint32_t v_expect;
    if (n_tok == 0 || n_head == 0 || n_head_kv == 0 || head_dim == 0) return 0;
    if (n_head % n_head_kv != 0 || kv_max < n_tok ||
        k_cache_type > 2u || v_cache_type > 2u ||
        k_cache_row_bytes == 0 || v_cache_row_bytes == 0) return 0;
    k_expect = q36_vk_kv_cache_row_bytes(k_cache_type, n_head_kv * head_dim);
    v_expect = q36_vk_kv_cache_row_bytes(v_cache_type, n_head_kv * head_dim);
    if (k_cache_row_bytes != k_expect || v_cache_row_bytes != v_expect) return 0;
    if (!q36_gpu_tensor_range_ok(out, 0, q_bytes * n_tok) ||
        !q36_gpu_tensor_range_ok(q, 0, q_bytes * n_tok) ||
        !q36_gpu_tensor_range_ok(qg, 0, 2u * q_bytes * n_tok) ||
        !q36_gpu_tensor_range_ok(k_cache, 0, k_cache_bytes) ||
        !q36_gpu_tensor_range_ok(v_cache, 0, v_cache_bytes)) {
        return 0;
    }
    if (has_sinks) {
        sinks = (const float *)q36_gpu_weight_bytes(model_map, model_size, sinks_offset,
                                                    (uint64_t)n_head * sizeof(float));
        if (!sinks) return 0;
    }

    /* Fused fast path: scores, online softmax, V sum, and gating in one
     * dispatch, f32 with a per-token order that depends only on n_kv (so
     * warm==cold holds).  scores may be NULL here; the runtime skips that
     * scratch when this path is on. Devices without this kernel use the fp64
     * chain below. */
    if (q36_gpu_attn_fused_enabled() &&
        head_dim <= 256 && (head_dim & 1u) == 0u) {
        /* GQA-tiled prefill: one workgroup reuses K/V across the query heads
         * sharing a KV head and folds eight spans into each partial. */
        /* A few verifier queries need the decode kernel's 512-key spans
         * to fill the GPU as context grows. Prefill has enough query tiles. */
        if (n_tok >= 2u && !q36_vk_micro_batch && n_head / n_head_kv <= 8u &&
            q36_vk_use_attn_qtile()) {
            uint32_t n_spans = (kv_max + 511u) / 512u;
            uint32_t n_groups = (n_spans + 7u) / 8u;
            uint32_t attn_chunk = n_tok;
            /* Eager submits bound command buffers, not a dispatch itself. */
            if (n_groups > 1u) {
                attn_chunk = (5u * 512u) / n_groups;
                if (attn_chunk > 512u) attn_chunk = 512u;
                if (attn_chunk == 0u) attn_chunk = 1u;
            }
            uint64_t part_bytes = (uint64_t)attn_chunk * n_head * n_groups *
                                  (head_dim + 2u) * sizeof(float);
            struct {
                uint32_t pos0;
                uint32_t n_head;
                uint32_t n_head_kv;
                uint32_t head_dim;
                uint32_t n_spans;
                uint32_t n_tok;
                uint32_t has_sinks;
                uint32_t k_type;
                uint32_t v_type;
                uint32_t k_row_bytes;
                uint32_t v_row_bytes;
                uint32_t tok0;
            } qpush = { pos0, n_head, n_head_kv, head_dim, n_groups, 0, has_sinks ? 1u : 0u,
                        k_cache_type, v_cache_type, k_cache_row_bytes, v_cache_row_bytes, 0 };
            struct {
                uint32_t pos0;
                uint32_t n_head;
                uint32_t head_dim;
                uint32_t n_spans;
                uint32_t qg_stride;
                uint32_t has_sinks;
                uint32_t span_keys;
                uint32_t tok0;
            } cpush = { pos0, n_head, head_dim, n_groups,
                        (uint32_t)qg_stride, has_sinks ? 1u : 0u, 4096u, 0 };
            pthread_mutex_lock(&q36_vk_mu);
            q36_gpu_tensor *part = q36_vk.attn_part;
            if (!part || q36_vk.attn_part_bytes < part_bytes) {
                q36_vk_tensor_release_unlocked(q36_vk.attn_part);
                part = q36_vk_tensor_alloc_scratch_unlocked(part_bytes);
                q36_vk.attn_part = part;
                q36_vk.attn_part_bytes = part ? part_bytes : 0;
            }
            q36_gpu_tensor *sinks_t = sinks ?
                q36_vk_weight_get_unlocked(sinks, (uint64_t)n_head * sizeof(float)) :
                (q36_gpu_tensor *)qg;
            ok = part != NULL && sinks_t != NULL;
            /* Long attention makes a dispatch-count batch exceed AMDGPU's
             * scheduler timeout.  Keep each heavy slice in its own queued
             * command buffer; the ring still records ahead of the GPU. */
            bool submit_slices = n_groups >= 5u;
            if (ok && submit_slices) ok = q36_vk_submit_eager_unlocked(false);
            for (uint32_t tok0 = 0; ok && tok0 < n_tok; tok0 += attn_chunk) {
                uint32_t chunk = n_tok - tok0;
                if (chunk > attn_chunk) chunk = attn_chunk;
                qpush.n_tok = chunk;
                qpush.tok0 = tok0;
                cpush.tok0 = tok0;
                const q36_gpu_tensor *qbind[5] = { q, k_cache, v_cache, sinks_t, part };
                bool qt2 = q36_vk_use_attn_qtile2() &&
                           head_dim == 256u &&
                           (n_head / n_head_kv == 6u || n_head / n_head_kv == 8u) &&
                           k_cache_type == 1u && v_cache_type == 2u;
                bool qt1_q4 = q36_vk.bc250 && q36_vk_use_attn_qtile2() &&
                              head_dim == 256u && n_head / n_head_kv == 6u &&
                              k_cache_type == 2u && v_cache_type == 2u;
                bool qt1 = qt1_q4 || (qt2 && q36_vk.bc250 && (n_head / n_head_kv == 6u ||
                    (n_tok >= 256u && q36_vk_env_default_on("Q36_VK_ATTN_QTILE1_GQA8"))));
                q36_vk_kernel *kernel = qt1_q4 ? &q36_vk.attn_prefill_qtile1_gqa6_q4 :
                    qt1 ? (n_head / n_head_kv == 8u ? &q36_vk.attn_prefill_qtile1_gqa8 :
                                                                    &q36_vk.attn_prefill_qtile1_gqa6) :
                    qt2 ? (n_head / n_head_kv == 6u ? &q36_vk.attn_prefill_qtile2_gqa6 :
                                                     &q36_vk.attn_prefill_qtile2) :
                          &q36_vk.attn_prefill_qtile;
                ok = q36_vk_run_unlocked(qt1 ? "attn_prefill_qtile1" :
                                         qt2 ? "attn_prefill_qtile2" : "attn_prefill_qtile",
                                         kernel, qbind, &qpush, sizeof(qpush),
                                         n_head_kv * (qt1 && n_head / n_head_kv == 8u ? 2u : 1u),
                                         qt2 && !qt1 ? (chunk + 1u) / 2u : chunk, n_groups);
                if (!ok) break;
                const q36_gpu_tensor *cbind[4] = { part, qg, sinks_t, out };
                ok = q36_vk_run_unlocked("attn_combine", &q36_vk.attn_combine,
                                         cbind, &cpush, sizeof(cpush),
                                         n_head, chunk, 1);
                if (ok && submit_slices) ok = q36_vk_submit_eager_unlocked(false);
            }
            pthread_mutex_unlock(&q36_vk_mu);
            return ok;
        }

        /* Split-K when the causal range spans multiple 512-key windows:
         * per-span partials then an ordered combine.  Decode occupancy goes
         * from n_head workgroups to n_head * spans.  A single-span split is
         * bit-identical to the fused kernel (span 0 seeds its max with the
         * sink), so gating on kv_max keeps per-token n_tok-invariance. */
        uint32_t n_spans = (kv_max + 511u) / 512u;
        if (n_spans > 1u && head_dim <= 256u && q36_vk_use_attn_splitk()) {
            uint64_t part_bytes = (uint64_t)n_tok * n_head * n_spans * (head_dim + 2u) * sizeof(float);
            struct {
                uint32_t pos0;
                uint32_t n_head;
                uint32_t n_head_kv;
                uint32_t head_dim;
                uint32_t n_spans;
                uint32_t has_sinks;
                uint32_t k_type;
                uint32_t v_type;
                uint32_t k_row_bytes;
                uint32_t v_row_bytes;
            } spush = { pos0, n_head, n_head_kv, head_dim, n_spans, has_sinks ? 1u : 0u,
                        k_cache_type, v_cache_type, k_cache_row_bytes, v_cache_row_bytes };
            struct {
                uint32_t pos0;
                uint32_t n_head;
                uint32_t head_dim;
                uint32_t n_spans;
                uint32_t qg_stride;
                uint32_t has_sinks;
                uint32_t span_keys;
                uint32_t tok0;
            } cpush = { pos0, n_head, head_dim, n_spans,
                        (uint32_t)qg_stride, has_sinks ? 1u : 0u, 512u, 0 };
            pthread_mutex_lock(&q36_vk_mu);
            /* The partials scratch lives on the runtime and only grows: an
             * alloc/free per attention call showed up as ~0.2ms of host
             * record time per dispatch. */
            q36_gpu_tensor *part = q36_vk.attn_part;
            if (!part || q36_vk.attn_part_bytes < part_bytes) {
                q36_vk_tensor_release_unlocked(q36_vk.attn_part);
                part = q36_vk_tensor_alloc_scratch_unlocked(part_bytes);
                q36_vk.attn_part = part;
                q36_vk.attn_part_bytes = part ? part_bytes : 0;
            }
            q36_gpu_tensor *sinks_t = sinks ?
                q36_vk_weight_get_unlocked(sinks, (uint64_t)n_head * sizeof(float)) :
                (q36_gpu_tensor *)qg;
            ok = part != NULL && sinks_t != NULL;
            if (ok) {
                const q36_gpu_tensor *sbind[5] = { q, k_cache, v_cache, sinks_t, part };
                /* Short decode keeps enough independent head/span groups. */
                bool gqa6 = q36_vk.bc250 && n_spans >= 4u &&
                            head_dim == 256u && n_head / n_head_kv == 6u &&
                            (k_cache_type == 1u || k_cache_type == 2u) && v_cache_type == 2u;
                bool gqa8 = q36_vk.bc250 && n_spans >= 4u &&
                            (n_spans >= 8u || n_tok > 1u) &&
                            head_dim == 256u && n_head / n_head_kv == 8u &&
                            (k_cache_type == 1u || k_cache_type == 2u) && v_cache_type == 2u &&
                            q36_vk_env_default_on("Q36_VK_ATTN_GQA8");
                ok = q36_vk_run_unlocked("attn_decode_split", gqa8 ?
                                         (k_cache_type == 2u ? &q36_vk.attn_decode_gqa8_q4 :
                                                              &q36_vk.attn_decode_gqa8) : gqa6 ?
                                         (k_cache_type == 2u ? &q36_vk.attn_decode_gqa6_q4 :
                                                              &q36_vk.attn_decode_gqa6) :
                                         &q36_vk.attn_decode_split,
                                         sbind, &spush, sizeof(spush),
                                         gqa8 ? n_head / 4u : gqa6 ? n_head / 3u : n_head, n_tok, n_spans);
            }
            if (ok) {
                const q36_gpu_tensor *cbind[4] = { part, qg, sinks_t, out };
                ok = q36_vk_run_unlocked("attn_combine", &q36_vk.attn_combine,
                                         cbind, &cpush, sizeof(cpush),
                                         n_head, n_tok, 1);
            }
            pthread_mutex_unlock(&q36_vk_mu);
            return ok;
        }
        struct {
            uint32_t pos0;
            uint32_t n_head;
            uint32_t n_head_kv;
            uint32_t head_dim;
            uint32_t qg_stride;
            uint32_t has_sinks;
            uint32_t k_type;
            uint32_t v_type;
            uint32_t k_row_bytes;
            uint32_t v_row_bytes;
        } fpush = {
            pos0, n_head, n_head_kv, head_dim,
            (uint32_t)qg_stride, has_sinks ? 1u : 0u,
            k_cache_type, v_cache_type, k_cache_row_bytes, v_cache_row_bytes,
        };
        pthread_mutex_lock(&q36_vk_mu);
        q36_gpu_tensor *sinks_t = sinks ?
            q36_vk_weight_get_unlocked(sinks, (uint64_t)n_head * sizeof(float)) :
            (q36_gpu_tensor *)qg;
        ok = sinks_t != NULL;
        if (ok) {
            const q36_gpu_tensor *fbindings[6] = { q, qg, k_cache, v_cache, sinks_t, out };
            ok = q36_vk_run_unlocked("attn_decode_fused", &q36_vk.attn_decode_fused,
                                     fbindings, &fpush, sizeof(fpush),
                                     n_head, n_tok, 1);
        }
        pthread_mutex_unlock(&q36_vk_mu);
        return ok;
    }

    if (!q36_gpu_tensor_range_ok(scores, 0, score_stride * n_tok)) return 0;

    {
        struct {
            uint32_t pos0;
            uint32_t n_head;
            uint32_t n_head_kv;
            uint32_t head_dim;
            uint32_t score_stride;
            uint32_t k_type;
            uint32_t k_row_bytes;
        } spush = { pos0, n_head, n_head_kv, head_dim, (uint32_t)(score_stride / sizeof(float)),
                    k_cache_type, k_cache_row_bytes };
        const q36_gpu_tensor *sbindings[3] = { q, k_cache, scores };
        pthread_mutex_lock(&q36_vk_mu);
        ok = q36_vk_run_unlocked("attn_scores", &q36_vk.attn_scores, sbindings, &spush, sizeof(spush),
                                 (kv_max + 63u) / 64u, n_head, n_tok);
        pthread_mutex_unlock(&q36_vk_mu);
    }
    if (!ok) return 0;
    aux = q36_gpu_tensor_alloc_scratch(aux_floats * n_tok * sizeof(float));
    if (!aux) return 0;

    if (q36_vk_use_gpu_attn_post()) {
        struct {
            uint32_t pos0;
            uint32_t n_head;
            uint32_t head_dim;
            uint32_t score_stride;
            uint32_t qg_stride;
            uint32_t aux_stride;
            uint32_t has_sinks;
        } ppush = {
            pos0,
            n_head,
            head_dim,
            (uint32_t)(score_stride / sizeof(float)),
            (uint32_t)qg_stride,
            (uint32_t)aux_floats,
            has_sinks ? 1u : 0u,
        };
        pthread_mutex_lock(&q36_vk_mu);
        q36_gpu_tensor *sinks_t = sinks ? q36_vk_weight_get_unlocked(sinks, (uint64_t)n_head * sizeof(float)) : (q36_gpu_tensor *)qg;
        ok = sinks_t != NULL;
        if (ok) {
            const q36_gpu_tensor *pbindings[4] = { scores, qg, sinks_t, aux };
            ok = q36_vk_run_unlocked("attn_post", &q36_vk.attn_post, pbindings, &ppush, sizeof(ppush), n_head, n_tok, 1);
        }
        pthread_mutex_unlock(&q36_vk_mu);
    } else {
        q36_vk_prof_scope prof;
        q36_vk_prof_scope_begin(&prof, "attn_softmax_host");
        float *aux_host = q36_vk_tensor_contents_labeled(aux, "submit_wait_attn_softmax_aux");
        float *scores_host = q36_vk_tensor_contents_labeled(scores, "submit_wait_attn_softmax_scores");
        const float *qg_host = q36_vk_tensor_contents_labeled((q36_gpu_tensor *)qg, "submit_wait_attn_softmax_qg");
        q36_vk_attn_host_ctx hctx;
        if (!aux_host || !scores_host || !qg_host) {
            q36_vk_prof_scope_end(&prof);
            q36_gpu_tensor_free(aux);
            return 0;
        }
        hctx.aux = aux_host;
        hctx.scores = scores_host;
        hctx.qg = qg_host;
        hctx.sinks = sinks;
        hctx.score_stride = score_stride / sizeof(float);
        hctx.qg_stride = qg_stride;
        hctx.aux_floats = aux_floats;
        hctx.pos0 = pos0;
        hctx.n_head = n_head;
        hctx.head_dim = head_dim;
        hctx.has_sinks = has_sinks;
        if (n_tok > 1) q36_gpu_parallel_for_rows(n_tok, 2, q36_vk_attn_host_rows, &hctx);
        else q36_vk_attn_host_rows(&hctx, 0, n_tok);
        q36_vk_prof_scope_end(&prof);
    }
    if (!ok) {
        q36_gpu_tensor_free(aux);
        return 0;
    }

    {
        struct {
            uint32_t pos0;
            uint32_t n_head;
            uint32_t n_head_kv;
            uint32_t head_dim;
            uint32_t score_stride;
            uint32_t v_type;
            uint32_t v_row_bytes;
        } rpush = { pos0, n_head, n_head_kv, head_dim, (uint32_t)(score_stride / sizeof(float)),
                    v_cache_type, v_cache_row_bytes };
        const q36_gpu_tensor *rbindings[4] = { scores, v_cache, aux, out };
        pthread_mutex_lock(&q36_vk_mu);
        ok = q36_vk_run_unlocked("attn_reduce", &q36_vk.attn_reduce, rbindings, &rpush, sizeof(rpush),
                                 (head_dim + 63u) / 64u, n_head, n_tok);
        pthread_mutex_unlock(&q36_vk_mu);
    }
    q36_gpu_tensor_free(aux);
    return ok;
}

/* Expert router on the host: softmax, top-k, and routing-weight
 * normalization replicate q36_softmax_inplace() + q36_topk_indices() and the
 * weight loop in q36_forward_ffn() operation for operation.  256 scalars per
 * call; doing it on the host makes expert selection bit-equal to the CPU
 * engine, so a near-tie can never route to a different expert. */
typedef struct {
    uint32_t *selected;
    float *weights;
    const float *logits;
    uint32_t n_expert;
    uint32_t n_used;
    float route_scale;
} q36_vk_router_ctx;

static void q36_vk_router_rows(void *opaque, uint64_t row0, uint64_t row1) {
    q36_vk_router_ctx *ctx = (q36_vk_router_ctx *)opaque;
    float prob[256];
    uint32_t idx[8];
    float val[8];

    for (uint64_t tok = row0; tok < row1; tok++) {
        const float *lt = ctx->logits + tok * ctx->n_expert;
        uint32_t *st = ctx->selected + tok * ctx->n_used;
        float *wt = ctx->weights + tok * ctx->n_used;
        {
            float maxv = -INFINITY;
            double sum = 0.0;
            for (uint32_t i = 0; i < ctx->n_expert; i++) if (lt[i] > maxv) maxv = lt[i];
            for (uint32_t i = 0; i < ctx->n_expert; i++) {
                prob[i] = expf(lt[i] - maxv);
                sum += prob[i];
            }
            if (sum != 0.0) {
                float inv = (float)(1.0 / sum);
                for (uint32_t i = 0; i < ctx->n_expert; i++) prob[i] *= inv;
            }
        }
        for (uint32_t i = 0; i < ctx->n_used; i++) {
            idx[i] = 0;
            val[i] = -INFINITY;
        }
        for (uint32_t i = 0; i < ctx->n_expert; i++) {
            float v = prob[i];
            for (uint32_t j = 0; j < ctx->n_used; j++) {
                if (v > val[j]) {
                    for (uint32_t t = ctx->n_used - 1; t > j; t--) {
                        idx[t] = idx[t - 1];
                        val[t] = val[t - 1];
                    }
                    idx[j] = i;
                    val[j] = v;
                    break;
                }
            }
        }
        {
            double sum = 0.0;
            for (uint32_t i = 0; i < ctx->n_used; i++) sum += val[i];
            if (sum < 6.103515625e-5) sum = 6.103515625e-5;
            for (uint32_t i = 0; i < ctx->n_used; i++) {
                st[i] = idx[i];
                wt[i] = (float)((double)val[i] / sum) * ctx->route_scale;
            }
        }
    }
}

static void q36_vk_router_fast_rows(void *opaque, uint64_t row0, uint64_t row1) {
    q36_vk_router_ctx *ctx = (q36_vk_router_ctx *)opaque;
    uint32_t idx[8];
    float val[8];
    float top_exp[8];

    for (uint64_t tok = row0; tok < row1; tok++) {
        const float *lt = ctx->logits + tok * ctx->n_expert;
        uint32_t *st = ctx->selected + tok * ctx->n_used;
        float *wt = ctx->weights + tok * ctx->n_used;

        for (uint32_t i = 0; i < ctx->n_used; i++) {
            idx[i] = 0;
            val[i] = -INFINITY;
        }
        for (uint32_t i = 0; i < ctx->n_expert; i++) {
            float v = lt[i];
            for (uint32_t j = 0; j < ctx->n_used; j++) {
                if (v > val[j]) {
                    for (uint32_t t = ctx->n_used - 1; t > j; t--) {
                        idx[t] = idx[t - 1];
                        val[t] = val[t - 1];
                    }
                    idx[j] = i;
                    val[j] = v;
                    break;
                }
            }
        }

        double sum = 0.0;
        float maxv = val[0];
        for (uint32_t i = 0; i < ctx->n_used; i++) {
            top_exp[i] = expf(val[i] - maxv);
            sum += top_exp[i];
        }
        if (sum < 6.103515625e-5) sum = 6.103515625e-5;
        for (uint32_t i = 0; i < ctx->n_used; i++) {
            st[i] = idx[i];
            wt[i] = (float)((double)top_exp[i] / sum) * ctx->route_scale;
        }
    }
}

int q36_gpu_router_topk_tensor(q36_gpu_tensor *selected,
                               q36_gpu_tensor *weights,
                               const q36_gpu_tensor *logits,
                               uint32_t n_expert,
                               uint32_t n_used,
                               uint32_t n_tok,
                               float route_scale) {
    const float *logits_host;
    uint32_t *selected_host;
    float *weights_host;
    q36_vk_router_ctx ctx;
    q36_vk_prof_scope prof;
    int ok = 0;
    if (n_expert == 0 || n_expert > 256 || n_used == 0 || n_used > 8 || n_used > n_expert || n_tok == 0) return 0;
    if (!q36_gpu_tensor_range_ok(logits, 0, (uint64_t)n_tok * n_expert * sizeof(float)) ||
        !q36_gpu_tensor_range_ok(selected, 0, (uint64_t)n_tok * n_used * sizeof(uint32_t)) ||
        !q36_gpu_tensor_range_ok(weights, 0, (uint64_t)n_tok * n_used * sizeof(float))) {
        return 0;
    }
    /* Fast-mode routing runs on GPU for every batch size so the expert
     * selection never crosses the host and a token gets identical routing
     * numerics whether it arrives in a prefill chunk, a chunk tail, or a
     * single decode step (warm/cold session equality depends on that). */
    if (q36_vk_env_default_on("Q36_VK_ROUTER_GPU")) {
        struct {
            uint32_t n_expert;
            uint32_t n_used;
            uint32_t n_tok;
            float route_scale;
        } push = { n_expert, n_used, n_tok, route_scale };
        const q36_gpu_tensor *bindings[3] = { logits, selected, weights };
        pthread_mutex_lock(&q36_vk_mu);
        q36_vk_kernel *kernel = q36_vk_have_subgroups(false) &&
            q36_vk_env_default_on("Q36_VK_ROUTER_SUBGROUPS") ?
            &q36_vk.router_topk_fast : &q36_vk.router_topk;
        ok = q36_vk_run_unlocked("router_topk", kernel, bindings, &push, sizeof(push),
                                 n_tok, 1, 1);
        pthread_mutex_unlock(&q36_vk_mu);
        if (ok) return 1;
    }

    q36_vk_prof_scope_begin(&prof, "router_topk_host");
    logits_host = q36_vk_tensor_contents_labeled((q36_gpu_tensor *)logits, "submit_wait_router_logits");
    selected_host = q36_vk_tensor_contents_labeled(selected, "submit_wait_router_selected");
    weights_host = q36_vk_tensor_contents_labeled(weights, "submit_wait_router_weights");
    if (!logits_host || !selected_host || !weights_host) goto done;

    ctx.selected = selected_host;
    ctx.weights = weights_host;
    ctx.logits = logits_host;
    ctx.n_expert = n_expert;
    ctx.n_used = n_used;
    ctx.route_scale = route_scale;
    q36_gpu_parallel_fn fn = (n_tok >= 32u && q36_vk_use_router_fast_prefill()) ? q36_vk_router_fast_rows : q36_vk_router_rows;
    if ((uint64_t)n_tok * n_expert >= 1024u) q36_gpu_parallel_for_rows(n_tok, 2, fn, &ctx);
    else fn(&ctx, 0, n_tok);
    ok = 1;
done:
    q36_vk_prof_scope_end(&prof);
    return ok;
}

int q36_gpu_mtp_head_mask_tensor(q36_gpu_tensor *mask,
                                const q36_gpu_tensor *logits,
                                const q36_gpu_tensor *top_ids,
                                uint32_t count, uint32_t rows) {
    uint32_t blocks = count / 64u + (count % 64u != 0u);
    if (q36_vk.subgroup_size != 64u || !count || !rows || rows > 8u ||
        !q36_vk_env_default_on("Q36_VK_ARGMAX") || (uint64_t)count * rows > UINT32_MAX ||
        !q36_gpu_tensor_range_ok(mask, 0, (uint64_t)blocks * sizeof(uint32_t)) ||
        !q36_gpu_tensor_range_ok(logits, 0, (uint64_t)count * rows * sizeof(float)) ||
        !q36_gpu_tensor_range_ok(top_ids, 0, (uint64_t)rows * 2u * sizeof(int32_t))) return 0;
    const q36_gpu_tensor *bindings[] = { mask, logits, top_ids };
    struct { uint32_t count, rows; } push = { count, rows };
    pthread_mutex_lock(&q36_vk_mu);
    int ok = q36_vk_run_unlocked("mtp_head_mask", &q36_vk.mtp_head_mask, bindings,
                                  &push, sizeof(push), blocks, 1, 1);
    pthread_mutex_unlock(&q36_vk_mu);
    return ok;
}

int q36_gpu_mtp_head_tensor(q36_gpu_tensor *out,
                           const void *model_map, uint64_t model_size,
                           uint64_t weight_offset, uint32_t weight_type,
                           uint32_t in_dim, uint32_t out_dim,
                           const q36_gpu_tensor *x, const q36_gpu_tensor *mask,
                           float scale) {
    if (q36_vk.subgroup_size != 64u ||
        (weight_type != Q36_VK_TENSOR_Q8_0 &&
         weight_type != Q36_VK_TENSOR_Q5_K && weight_type != Q36_VK_TENSOR_IQ4_XS) ||
        !in_dim || in_dim % (weight_type == Q36_VK_TENSOR_Q8_0 ? 32u : 256u) || !out_dim ||
        !q36_vk_env_default_on("Q36_MTP_HEAD_MASK") || !q36_vk_env_default_on("Q36_VK_ARGMAX")) return 0;
    if (weight_type == Q36_VK_TENSOR_Q8_0) {
        uint64_t row_bytes = (uint64_t)in_dim / 32u * 34u;
        uint64_t bytes = row_bytes * out_dim;
        const void *source = q36_gpu_weight_bytes(model_map, model_size, weight_offset, bytes);
        if (!source || !q36_gpu_tensor_range_ok(out, 0, (uint64_t)out_dim * sizeof(float)) ||
            !q36_gpu_tensor_range_ok(x, 0, (uint64_t)in_dim * sizeof(float)) ||
            !q36_gpu_tensor_range_ok(mask, 0, ((uint64_t)out_dim + 63u) / 64u * sizeof(uint32_t))) return 0;
        struct { uint32_t out_dim, n_tok, blocks, row_bytes; float scale; }
            push = { out_dim, 1u, in_dim / 32u, (uint32_t)row_bytes, scale };
        pthread_mutex_lock(&q36_vk_mu);
        q36_gpu_tensor *weights = q36_vk_weight_get_unlocked(source, bytes);
        const q36_gpu_tensor *bindings[] = { weights, x, out, mask };
        int ok = weights && q36_vk_run_unlocked("mtp_head", &q36_vk.mtp_head_q8,
            bindings, &push, sizeof(push), out_dim < 16384u ? out_dim : 16384u,
            (out_dim + 16383u) / 16384u, 1);
        pthread_mutex_unlock(&q36_vk_mu);
        return ok;
    }
    uint64_t row_bytes = (uint64_t)(in_dim / 256u) *
        (weight_type == Q36_VK_TENSOR_IQ4_XS ? 136u : 176u);
    uint64_t weight_bytes = row_bytes * out_dim;
    const unsigned char *source = q36_gpu_weight_bytes(model_map, model_size, weight_offset, weight_bytes);
    if (!source || weight_bytes > UINT32_MAX ||
        !q36_gpu_tensor_range_ok(out, 0, (uint64_t)out_dim * sizeof(float)) ||
        !q36_gpu_tensor_range_ok(mask, 0, ((uint64_t)out_dim + 63u) / 64u * sizeof(uint32_t))) return 0;
    q36_gpu_tensor *q8 = q36_vk_quantize_q8_k_alloc_tensor(x, in_dim, 1u);
    if (!q8) return 0;
    struct {
        uint32_t in_dim, out_dim, n_tok, blocks, row_bytes, type;
        float scale;
    } push = { in_dim, out_dim, 1u, in_dim / 256u, (uint32_t)row_bytes, weight_type, scale };
    pthread_mutex_lock(&q36_vk_mu);
    q36_gpu_tensor *weights = q36_vk_weight_get_unlocked(source, weight_bytes);
    const q36_gpu_tensor *bindings[] = { weights, q8, out, mask };
    int ok;
    if (weight_type == Q36_VK_TENSOR_IQ4_XS) {
        struct { uint32_t out_dim, blocks, row_bytes; float scale; }
            iq_push = { out_dim, in_dim / 256u, (uint32_t)row_bytes, scale };
        ok = weights && q36_vk_run_unlocked("mtp_head", &q36_vk.mtp_head_iq4_xs,
            bindings, &iq_push, sizeof(iq_push), (out_dim + 1u) / 2u, 1, 1);
    } else {
        ok = weights && q36_vk_run_unlocked("mtp_head", &q36_vk.mtp_head_q5k,
            bindings, &push, sizeof(push), (out_dim + 3u) / 4u, 1, 1);
    }
    pthread_mutex_unlock(&q36_vk_mu);
    q36_gpu_tensor_free(q8);
    return ok;
}

int q36_gpu_top2_tensor(q36_gpu_tensor *out_ids,
                        const q36_gpu_tensor *logits,
                        uint32_t count) {
    return q36_gpu_top2_rows_tensor(out_ids, logits, count, 1u, -1);
}

int q36_gpu_top2_rows_tensor(q36_gpu_tensor *out_ids,
                            const q36_gpu_tensor *logits,
                            uint32_t count, uint32_t rows, int excluded_id) {
    if (!q36_vk_env_default_on("Q36_VK_ARGMAX")) return 0;
    const uint32_t groups = count < 32768u ?
        (count + 255u) / 256u : 128u;
    const uint64_t bytes = (uint64_t)groups * rows * 16u;
    int ok = count != 0u && rows != 0u && rows <= 8u && groups <= 256u &&
             (uint64_t)count * rows <= UINT32_MAX &&
             q36_gpu_tensor_range_ok(logits, 0, (uint64_t)count * rows * sizeof(float)) &&
             q36_gpu_tensor_range_ok(out_ids, 0, (uint64_t)rows * 2u * sizeof(int32_t));
    if (!ok) return 0;

    pthread_mutex_lock(&q36_vk_mu);
    if (!q36_vk.top2_part || q36_vk.top2_part_bytes < bytes) {
        q36_vk_tensor_release_unlocked(q36_vk.top2_part);
        q36_vk.top2_part = q36_vk_tensor_alloc_scratch_unlocked(bytes);
        q36_vk.top2_part_bytes = q36_vk.top2_part ? bytes : 0;
    }
    if (q36_vk.top2_part) {
        const q36_gpu_tensor *bindings[3] = {
            logits, q36_vk.top2_part, out_ids,
        };
        struct {
            uint32_t count;
            uint32_t groups;
            uint32_t pass;
            int32_t excluded;
        } push = { count, groups, 0u, excluded_id };
        ok = q36_vk_run_unlocked("top2_stage1", &q36_vk.top2,
                                 bindings, &push, sizeof(push), groups, rows, 1);
        if (ok) {
            push.pass = 1u;
            ok = q36_vk_run_unlocked("top2_stage2", &q36_vk.top2,
                                     bindings, &push, sizeof(push), 1, rows, 1);
        }
    } else {
        ok = 0;
    }
    pthread_mutex_unlock(&q36_vk_mu);
    return ok;
}

int q36_gpu_recurrent_norm_gate_tensor(
        q36_gpu_tensor *state, const q36_gpu_tensor *gate,
        const void *model_map, uint64_t model_size,
        uint64_t weight_offset, uint32_t width,
        uint32_t rows, float eps) {
    if (!q36_vk_env_default_on("Q36_VK_RECURRENT_NORM_GATE") ||
        width == 0u || rows == 0u) return 0;
    uint64_t elems;
    uint64_t bytes;
    if (!q36_u64_mul_ok(width, rows, &elems) ||
        !q36_u64_mul_ok(elems, sizeof(float), &bytes) ||
        !q36_gpu_tensor_range_ok(state, 0, bytes) ||
        !q36_gpu_tensor_range_ok(gate, 0, bytes)) return 0;
    const float *w = (const float *)q36_gpu_weight_bytes(
        model_map, model_size, weight_offset, (uint64_t)width * sizeof(float));
    if (!w) return 0;

    struct {
        uint32_t width;
        uint32_t rows;
        float eps;
    } push = { width, rows, eps };
    pthread_mutex_lock(&q36_vk_mu);
    q36_gpu_tensor *wt = q36_vk_weight_get_unlocked(
        w, (uint64_t)width * sizeof(float));
    int ok = wt != NULL;
    if (ok) {
        const q36_gpu_tensor *bindings[3] = { state, gate, wt };
        ok = q36_vk_run_unlocked("recurrent_norm_gate", &q36_vk.recur_norm_gate,
                                 bindings, &push, sizeof(push), rows, 1, 1);
    }
    pthread_mutex_unlock(&q36_vk_mu);
    return ok;
}

int q36_gpu_recurrent_norm_gate_q8_k_tensor(
        q36_gpu_tensor *state, q36_gpu_tensor *q8,
        const q36_gpu_tensor *gate,
        const void *model_map, uint64_t model_size,
        uint64_t weight_offset, uint32_t rows, float eps) {
    if (!q36_vk_env_default_on("Q36_VK_RECURRENT_NORM_GATE_Q8") ||
        !rows || (rows & 1u)) return 0;
    uint64_t bytes = (uint64_t)rows * 128u * sizeof(float);
    uint64_t q8_bytes = (uint64_t)(rows / 2u) * sizeof(q36_vk_block_q8_K);
    if (!q36_gpu_tensor_range_ok(state, 0, bytes) ||
        !q36_gpu_tensor_range_ok(gate, 0, bytes) ||
        !q36_gpu_tensor_range_ok(q8, 0, q8_bytes)) return 0;
    const float *w = (const float *)q36_gpu_weight_bytes(
        model_map, model_size, weight_offset, 128u * sizeof(float));
    if (!w) return 0;
    struct {
        uint32_t rows;
        float eps;
    } push = { rows, eps };
    pthread_mutex_lock(&q36_vk_mu);
    q36_gpu_tensor *wt = q36_vk_weight_get_unlocked(w, 128u * sizeof(float));
    int ok = wt != NULL;
    if (ok) {
        const q36_gpu_tensor *bindings[4] = { state, gate, wt, q8 };
        ok = q36_vk_run_unlocked(
            "recurrent_norm_gate_q8_k", &q36_vk.recur_norm_gate_q8_k,
            bindings, &push, sizeof(push), rows / 2u, 1, 1);
    }
    pthread_mutex_unlock(&q36_vk_mu);
    return ok;
}

static uint64_t q36_vk_iq_block_bytes(uint32_t type) {
    switch (type) {
    case Q36_VK_TENSOR_Q2_K: return 84;
    case Q36_VK_TENSOR_Q4_K: return 144;
    case Q36_VK_TENSOR_Q5_K: return 176;
    case Q36_VK_TENSOR_Q6_K: return 210;
    case Q36_VK_TENSOR_IQ2_XXS: return 66;
    case Q36_VK_TENSOR_IQ2_XS: return 74;
    case Q36_VK_TENSOR_IQ3_XXS: return 98;
    case Q36_VK_TENSOR_IQ1_S: return 50;
    case Q36_VK_TENSOR_IQ4_NL: return 144;
    case Q36_VK_TENSOR_IQ3_S: return 110;
    case Q36_VK_TENSOR_IQ2_S: return 82;
    case Q36_VK_TENSOR_IQ4_XS: return 136;
    case Q36_VK_TENSOR_IQ1_M: return 56;
    default: return 0;
    }
}

int q36_gpu_submit(void) {
    pthread_mutex_lock(&q36_vk_mu);
    int ok=q36_vk_submit_eager_unlocked(false);
    pthread_mutex_unlock(&q36_vk_mu);
    return ok;
}

int q36_gpu_nc_read_pair(q36_gpu_tensor *shortcut,q36_gpu_tensor *mixer,q36_gpu_tensor *streams,
                         q36_gpu_tensor *a,q36_gpu_tensor *b,q36_gpu_tensor *wa,q36_gpu_tensor *wb,
                         float eps) {
    const q36_gpu_tensor *buf[]={shortcut,mixer,streams,a,b,wa,wb};
    enum { ROW=3072*4 };
    const unsigned size[]={ROW,ROW,3*ROW,12,12,ROW,ROW};
    if (!q36_vk_use_gpu_rms()) return 0;
    for (unsigned i=0;i<7;i++) if (q36_gpu_tensor_bytes(buf[i])<size[i]) return 0;
    pthread_mutex_lock(&q36_vk_mu);
    int ok=q36_vk_run_unlocked("nc_read_pair",&q36_vk.nc_read_pair,buf,&eps,4,1,1,1);
    pthread_mutex_unlock(&q36_vk_mu);
    return ok;
}

int q36_gpu_nc_op(unsigned op,unsigned gx,unsigned gy,unsigned n,float weight,
                  q36_gpu_tensor *a,q36_gpu_tensor *b,q36_gpu_tensor *c,
                  q36_gpu_tensor *d,q36_gpu_tensor *e) {
    static const unsigned inputs[NC_OPS]={0,2,3,4,3,1,5,4,4,4,1,4,2,4,1,4,1,2,2,3,3,4,3,5,4,4,4,4,5,5};
    if (!op || op>=NC_OPS || !gx || !gy || !a) return 0;
    if (op==NC_ROUTE && (gx>4096 || gy!=1 || q36_gpu_tensor_bytes(a)<gx*512*4 ||
        q36_gpu_tensor_bytes(b)<gx*10*4 || q36_gpu_tensor_bytes(c)<512*4)) return 0;
    bool wave64=q36_vk.bc250 && q36_vk.subgroup_size==64;
    /* Reuse the projection buffer until NC_VALUE needs it again. Each
     * row has 32 histograms of 256 bins, a cutoff and a remaining rank. */
    if (op==NC_SELECT && wave64 && b && c && n>=16384 &&
        q36_gpu_tensor_bytes(c)>=(uint64_t)gx*8194*4 && !getenv("Q36_NC_SERIAL_SELECT")) {
        const q36_gpu_tensor *buf[]={a,b,c};
        struct { unsigned n,rows,offset,shift; } p={n,gx,(unsigned)weight,0};
        int ok=1;
        pthread_mutex_lock(&q36_vk_mu);
        for (int shift=24;ok && shift>=0;shift-=8) {
            p.shift=shift;
            ok=q36_vk_run_unlocked("nc_hist",&q36_vk.nc_radix[0],buf,&p,sizeof(p),32,gx,1) &&
               q36_vk_run_unlocked("nc_cut",&q36_vk.nc_radix[1],buf,&p,sizeof(p),1,gx,1);
        }
        if (ok) ok=q36_vk_run_unlocked("nc_count",&q36_vk.nc_radix[2],buf,&p,sizeof(p),32,gx,1) &&
                   q36_vk_run_unlocked("nc_scatter",&q36_vk.nc_radix[3],buf,&p,sizeof(p),32,gx,1);
        pthread_mutex_unlock(&q36_vk_mu);
        return ok;
    }
    unsigned gz=1;
    if (op==NC_INDEX) {
        if (wave64 && !(gy%2) && !getenv("Q36_NC_SINGLE_INDEX")) {
            unsigned tile=gy%4 ? 2 : gy%8 ? 4 : 8;
            op=tile==8 ? NC_INDEX8 : tile==4 ? NC_INDEX4 : NC_INDEX2;
            gy/=tile;
        }
        gz=(gx+65534)/65535;
        gx=(gx+gz-1)/gz;
    }
    if (op==NC_VALUE && wave64 && gy>=4 && gx==32 && !getenv("Q36_NC_SINGLE_VALUE")) {
        op=NC_VALUE4;
        gx/=4;
    }
    if (op==NC_SCORE) {
        if (gy%4) return 0;
        gy/=4;
    }
    const q36_gpu_tensor *buf[]={a,b,c,d,e};
    for (unsigned i=1;i<5;i++) {
        if (i>=inputs[op]) buf[i]=a;
        else if (!buf[i]) return 0;
    }
    struct { unsigned n; float weight; } p={n,weight};
    pthread_mutex_lock(&q36_vk_mu);
    int ok=q36_vk_run_unlocked("nemochonk",&q36_vk.nc[op],buf,&p,sizeof(p),gx,gy,gz);
    if (ok && op==NC_ROUTE && gx>NC_DIRECT_ROWS) {
        /* Make the route list host-visible before submitting the independent
         * mixer, even if the router just filled an eager command buffer. */
        ok=q36_vk_begin_batch_unlocked(NULL) && q36_vk_submit_eager_unlocked(true);
        if (ok) q36_gpu_tensor_root(b,NULL)->last_use_seq=q36_vk_submit_seq;
    }
    pthread_mutex_unlock(&q36_vk_mu);
    return ok;
}

/* Row views share one arena. Send offsets in words to gather and scatter
 * the active rows without copying the activations. */
static bool nc_offsets(unsigned *off,q36_gpu_tensor *const *rows,unsigned n,unsigned bytes) {
    for (unsigned i=0;i<n;i++) {
        q36_gpu_tensor *t=rows[i];
        if (!t || !t->owner || t->owner!=rows[0]->owner || t->bytes<bytes ||
            t->offset%4 || t->offset/4>UINT32_MAX) return false;
        off[i]=t->offset/4;
    }
    return true;
}

int q36_gpu_nc_latent_q8(q36_gpu_tensor *out,q36_gpu_tensor *x,unsigned n,unsigned stride) {
    if (!n || stride%4 || stride<3*sizeof(q36_vk_block_q8_K) ||
        q36_gpu_tensor_bytes(x)<(uint64_t)n*768*4 ||
        q36_gpu_tensor_bytes(out)<(uint64_t)n*stride) return 0;
    q36_vk_nc_act_push p={768,3,n,{stride/4}};
    const q36_gpu_tensor *buf[]={x,out};
    pthread_mutex_lock(&q36_vk_mu);
    int ok=q36_vk_run_unlocked("nc_latent",&q36_vk.nc_act_q8,buf,&p,sizeof(p),3,n,1);
    pthread_mutex_unlock(&q36_vk_mu);
    return ok;
}

int q36_gpu_nc_act_q8(q36_gpu_tensor *out,q36_gpu_tensor *x,unsigned width,const q36_gpu_nc_batch *batch) {
    unsigned n=batch ? batch->n : 1,blocks=width/256,bytes=blocks*sizeof(q36_vk_block_q8_K);
    q36_vk_nc_act_push p={width,blocks,n,{0}};
    if (!n || n>10 || width%256 || q36_gpu_tensor_bytes(x)<width*4*n ||
        q36_gpu_tensor_bytes(out)<bytes) return 0;
    if (n>1) {
        if (!nc_offsets(p.dst,batch->act,n,bytes)) return 0;
        out=batch->act[0]->owner;
    }
    const q36_gpu_tensor *buf[]={x,out};
    pthread_mutex_lock(&q36_vk_mu);
    int ok=q36_vk_run_unlocked("nc_act",&q36_vk.nc_act_q8,buf,&p,sizeof(p),blocks,n,1);
    pthread_mutex_unlock(&q36_vk_mu);
    return ok;
}

bool q36_gpu_nc_packed(void) {
    return q36_vk.nc_k[0][0][0].path!=NULL;
}

/* Q4_K and Q5_K share a panel of eight Q8_K rows. Pack two adjacent
 * 32-code sums per word for the minimum correction in both formats. */
static bool nc_pairs(unsigned tokens) {
    return tokens==8 && q36_vk.nc_pair[0][0].path;
}

q36_gpu_tensor *q36_gpu_nc_panel(q36_gpu_tensor *out,q36_gpu_tensor *x,unsigned width,unsigned tokens) {
    if (!nc_pairs(tokens)) return x;
    unsigned blocks=width/256;
    if (!blocks || width%256 || q36_gpu_tensor_bytes(out)<(uint64_t)blocks*1096*4 ||
        q36_gpu_tensor_bytes(x)<(uint64_t)blocks*8*sizeof(q36_vk_block_q8_K)) return NULL;
    const q36_gpu_tensor *buf[]={out,x,x,x,x,x};
    uint32_t p[]={35,width,2,0,1,2,8,0};
    pthread_mutex_lock(&q36_vk_mu);
    int ok=q36_vk_run_unlocked("nc_panel",&q36_vk.tensor_ops[0][35],buf,p,sizeof(p),width/32,1,1);
    pthread_mutex_unlock(&q36_vk_mu);
    return ok ? out : NULL;
}

int q36_gpu_nc_k(q36_gpu_tensor *out,q36_gpu_tensor *x,q36_gpu_tensor *weight,
                 unsigned type,unsigned width,unsigned rows,unsigned tokens,unsigned out_stride) {
    unsigned wi=width==768 ? 0 : width==1536 ? 1 : width==3072 ? 2 : width==4096 ? 3 : width==12288 ? 4 : 5;
    bool q8=type==Q36_VK_TENSOR_Q8_0;
    unsigned blocks=width/(q8 ? 32 : 256);
    bool iq4=type==Q36_VK_TENSOR_IQ4_XS && (tokens==8 || tokens==2) && out_stride==rows;
    bool paired=(type==12 || type==13) && nc_pairs(tokens);
    unsigned stride=blocks*(iq4 ? 136 : q36_vk_ink_block_bytes(type));
    if (wi>=5 || (!q8 && !iq4 && (type<12 || type>14)) || !weight || rows%(paired ? 16 : 8) ||
        q36_gpu_tensor_bytes(weight)!=(uint64_t)rows*stride ||
        !tokens || out_stride<rows || (tokens!=1 && tokens!=2 && !q8 && tokens%4) ||
        q36_gpu_tensor_bytes(x)<(paired ? blocks*1096*4 : tokens*blocks*(q8 ? 36 : sizeof(q36_vk_block_q8_K))) ||
        q36_gpu_tensor_bytes(out)<((uint64_t)(tokens-1)*out_stride+rows)*4) return 0;
    const q36_gpu_tensor *b[]={weight,x,out};
    pthread_mutex_lock(&q36_vk_mu);
    int ok;
    if (iq4) {
        struct { unsigned rows,blocks,stride; float scale; unsigned n; } p={rows,blocks,stride,1,tokens};
        ok=q36_vk_run_unlocked("nc_iq4",&q36_vk.dense_iq4_xs_decode_batch[tokens-2],b,&p,sizeof(p),rows/4,1,1);
    } else if (paired && weight->interleaved_rows) {
        bool wide=type==12 && width==3072 && rows%32==0;
        q36_vk_kernel *k=wide ? &q36_vk.nc_pair32 : &q36_vk.nc_pair[type-12][wi];
        ok=q36_vk_run_unlocked("nc_pair",k,b,&out_stride,4,rows/(wide ? 32 : 16),1,1);
    } else if (q8 ? weight->qwen4_q8_packed : weight->interleaved_rows) {
        bool two=tokens==2 && !(q8 && width==3072 && rows<=72);
        unsigned batch=two ? 2 : q8 ? q36_vk.bc250 && rows>=768 && tokens>=16 && tokens%4==0 : tokens!=1;
        unsigned tile=two ? 2 : batch ? 4 : 1;
        q36_vk_kernel *k=&q36_vk.nc_k[batch][q8 ? 0 : type-11][wi];
        bool narrow=q8 && width==3072 && q36_vk.nc_narrow.path &&
                    (rows<=72 || (tokens==1 && rows<=768));
        if (narrow) k=&q36_vk.nc_narrow;
        const char *op=q36_vk_prof_matmul_shape(type,tokens,width,rows,"nc_mm",0);
        ok=k->path && q36_vk_run_unlocked(op,k,b,&out_stride,4,rows/(narrow ? 2 : 8),1,tokens/tile);
    } else if (tokens!=1) ok=0;
    else if (q8) {
        struct { unsigned rows,tokens,blocks,stride; float scale; } p={rows,1,blocks,stride,1};
        ok=q36_vk_run_unlocked("nc_q8",&q36_vk.matmul_q8_0_decode_q36,b,&p,sizeof(p),(rows+15)/16,1,1);
    } else {
        struct { unsigned width,rows,tokens,blocks,stride,type; float scale; } p={width,rows,1,blocks,stride,type,1};
        ok=q36_vk_run_unlocked("nc_k",&q36_vk.matmul_kquant,b,&p,sizeof(p),rows/8,1,1);
    }
    pthread_mutex_unlock(&q36_vk_mu);
    return ok;
}

bool q36_gpu_nc_grouped(void) {
    return q36_vk.nc_expert[0][0][0].path!=NULL;
}

int q36_gpu_nc_expert(q36_gpu_tensor *out,q36_gpu_tensor *q8,q36_gpu_tensor *bank,
                       uint64_t offset,unsigned type,unsigned width,unsigned rows,
                       q36_gpu_tensor *routes,unsigned tokens,const q36_gpu_nc_batch *batch) {
    if (!batch || !tokens || tokens>4096 || (!routes && tokens!=1)) return 0;
    bool up=width==768,fast=q36_gpu_nc_grouped();
    unsigned idx=type==16 ? 0 : type==17 ? 1 : type==19 ? 2 : type==22 ? 3 : 4;
    unsigned n=batch->n,group=routes ? batch->group : NC_STREAM_GROUP;
    unsigned hidden=up ? rows : width;
    unsigned mtp=0;
    if (hidden!=4096) {
        if (!routes || tokens!=1 || n!=10 || group!=1 || type!=16) return 0;
        while (mtp<NC_MTP_WIDTHS && hidden!=nc_mtp_width[mtp]) mtp++;
        if (mtp==NC_MTP_WIDTHS) return 0;
    }
    /* Seven streamed rows would otherwise read the same weights in
     * seven separate groups. Resident batches keep their six-row tiles. */
    if (!routes) while (n%group) group--;
    unsigned blocks=width/256,stride=blocks*q36_vk_iq_block_bytes(type);
    uint64_t bytes=(uint64_t)rows*stride*(routes ? 512 : 1);
    unsigned act=blocks*sizeof(q36_vk_block_q8_K);
    if (!n || (!routes && n>10) || ((n>1 || routes) && !fast) || idx==4 || !stride ||
        (!up && rows!=768) ||
        !group || group>(routes ? NC_GROUP : NC_STREAM_GROUP) || n%group ||
        (routes && (batch->first>tokens*10 || n>tokens*10-batch->first ||
                    q36_gpu_tensor_bytes(routes)<(batch->first+n)*4 ||
                    q36_gpu_tensor_bytes(q8)<(up ? tokens*1024 : n*act) ||
                    q36_gpu_tensor_bytes(out)<rows*4*(up ? n : tokens*10))) ||
        !q36_gpu_tensor_range_ok(bank,offset,bytes) || q36_gpu_tensor_bytes(out)<rows*4 ||
        q36_gpu_tensor_bytes(q8)<act) return 0;
    q36_vk_nc_expert_push p={rows,blocks,stride,routes ? 0 : type,1,{0},{0}};
    if (routes) p.src[0]=batch->first;
    else if (n>1) {
        if (up) {
            if (q36_gpu_tensor_bytes(out)<rows*4*n) return 0;
            for (unsigned i=0;i<n;i++) p.dst[i]=i*rows;
        } else {
            if (!nc_offsets(p.dst,batch->out,n,rows*4)) return 0;
            out=batch->out[0]->owner;
        }
        q36_gpu_tensor *const *src=up ? batch->latent : batch->act;
        if (!nc_offsets(p.src,src,n,act)) return 0;
        q8=src[0]->owner;
    }
    q36_gpu_tensor weights={.owner=bank,.offset=offset,.bytes=bytes};
    pthread_mutex_lock(&q36_vk_mu);
    const q36_gpu_tensor *buf[]={&weights,q8,out,q36_vk_iq_tables_unlocked(),routes ? routes : q8};
    q36_vk_kernel *kernel=fast ? &q36_vk.nc_expert[n==1 ? 0 : group][!up][idx] :
        type==Q36_VK_TENSOR_IQ2_S ? &q36_vk.dense_iq2_s_decode : &q36_vk.dense_extra_decode;
    if (hidden!=4096) kernel=&q36_vk.nc_mtp[mtp][!up];
    unsigned tile=fast ? kernel->tokens%1024/128*(up ? 8 : 1) : 4;
    unsigned push=fast ? sizeof(p) : offsetof(q36_vk_nc_expert_push,src);
    int ok=buf[3] && q36_vk_run_unlocked("nc_expert",kernel,buf,&p,push,rows/tile,n/group,1);
    pthread_mutex_unlock(&q36_vk_mu);
    return ok;
}

static q36_gpu_tensor *q36_vk_quantize_q8_k_alloc_tensor(const q36_gpu_tensor *x,
                                                         uint64_t in_dim,
                                                         uint64_t n_tok) {
    uint64_t blocks = in_dim / Q36_VK_QK_K;
    uint64_t q8_count = 0;
    uint64_t q8_bytes = 0;
    q36_gpu_tensor *q8;

    if (!q36_u64_mul_ok(n_tok, blocks, &q8_count) ||
        !q36_u64_mul_ok(q8_count, sizeof(q36_vk_block_q8_K), &q8_bytes)) {
        return NULL;
    }
    q8 = q36_gpu_tensor_alloc_scratch(q8_bytes);
    if (!q8) return NULL;
    if (!q36_gpu_quantize_q8_k_tensor(q8, x, in_dim, n_tok)) {
        q36_gpu_tensor_free(q8);
        return NULL;
    }
    return q8;
}

/* Expert-major routed-pair tiles for moe_matvec: workgroup y owns one expert
 * and up to Q36_VK_MOE_PAIR_TILE pair ids, so the shader can load each expert
 * row block once and update that many accumulators before advancing. */
/* Give each live expert one tile. Every extra tile needs pair_tile more
 * pairs for that expert. The schedule is packed from tile zero. */
static uint32_t q36_vk_moe_tile_bound(uint32_t n_slot, uint32_t n_expert, uint32_t pair_tile) {
    uint32_t live = n_expert < n_slot ? n_expert : n_slot;
    return live + (n_slot - live) / pair_tile;
}

/* GPU tile schedule straight from the router selection, no host read.
 * Unused trailing tiles keep the invalid marker and the kernels exit early.
 * With slot_map (SSD streaming) the tile expert fields carry cache slot ids
 * so the consumers index the stream cache buffers directly. */
static q36_gpu_tensor *q36_vk_moe_tiles_gpu(const q36_gpu_tensor *selected, uint32_t n_slot, uint32_t n_expert,
                                            const uint32_t *slot_map, uint32_t pair_tile) {
    uint32_t tile_bound;
    uint64_t tile_words;
    uint64_t words;
    if (n_slot == 0 || n_slot > 16384u || n_expert == 0 || n_expert > 256u) return NULL;
    tile_bound = q36_vk_moe_tile_bound(n_slot, n_expert, pair_tile);
    tile_words = 1u + pair_tile;
    if (!q36_u64_mul_ok(tile_bound, tile_words, &words)) return NULL;
    q36_gpu_tensor *tiles = q36_gpu_tensor_alloc_scratch(words * sizeof(uint32_t));
    q36_gpu_tensor *map = NULL;
    if (!tiles) return NULL;
    if (slot_map) {
        map = q36_gpu_tensor_alloc(256u * sizeof(uint32_t));
        if (!map || !q36_gpu_tensor_write(map, 0, slot_map, 256u * sizeof(uint32_t))) {
            q36_gpu_tensor_free(map);
            q36_gpu_tensor_free(tiles);
            return NULL;
        }
    }
    struct {
        uint32_t n_slot;
        uint32_t n_expert;
        uint32_t streamed;
        uint32_t pair_tile;
        uint32_t tile_bound;
    } push = { n_slot, n_expert, slot_map ? 1u : 0u, pair_tile, tile_bound };
    const q36_gpu_tensor *bindings[3] = { selected, tiles, map ? map : tiles };
    pthread_mutex_lock(&q36_vk_mu);
    int ok = q36_vk_run_unlocked("moe_tiles", &q36_vk.moe_tiles, bindings, &push, sizeof(push), 1, 1, 1);
    pthread_mutex_unlock(&q36_vk_mu);
    q36_gpu_tensor_free(map);
    if (!ok) {
        q36_gpu_tensor_free(tiles);
        return NULL;
    }
    return tiles;
}

static q36_gpu_tensor *q36_vk_moe_build_tiles_ex(const uint32_t *selected_host,
                                                  uint64_t n_slot,
                                                  uint32_t n_expert,
                                                  const uint32_t *expert_slot_map,
                                                  uint32_t pair_tile,
                                                  bool skip_unmapped,
                                                  uint32_t *tile_count_out) {
    uint32_t counts[256] = {0};
    uint32_t offsets[257];
    uint32_t next[256];
    uint32_t *grouped_pairs = NULL;
    q36_gpu_tensor *tiles = NULL;
    uint32_t *tiles_host;
    uint64_t words = 0;
    uint64_t bytes = 0;
    uint32_t tile = 0;

    if (!selected_host || !tile_count_out || n_expert == 0 || n_expert > 256 || n_slot == 0 || n_slot > UINT32_MAX) {
        return NULL;
    }
    for (uint64_t pair = 0; pair < n_slot; pair++) {
        uint32_t expert = selected_host[pair];
        if (skip_unmapped && expert_slot_map && expert_slot_map[expert] == UINT32_MAX) continue;
        counts[expert]++;
    }
    offsets[0] = 0;
    *tile_count_out = 0;
    for (uint32_t expert = 0; expert < n_expert; expert++) {
        offsets[expert + 1u] = offsets[expert] + counts[expert];
        *tile_count_out += (counts[expert] + pair_tile - 1u) / pair_tile;
    }
    if (*tile_count_out == 0) return NULL;

    memcpy(next, offsets, (size_t)n_expert * sizeof(next[0]));
    grouped_pairs = malloc((size_t)n_slot * sizeof(grouped_pairs[0]));
    if (!grouped_pairs) return NULL;
    for (uint32_t pair = 0; pair < (uint32_t)n_slot; pair++) {
        uint32_t expert = selected_host[pair];
        if (skip_unmapped && expert_slot_map && expert_slot_map[expert] == UINT32_MAX) continue;
        grouped_pairs[next[expert]++] = pair;
    }
    if (!q36_u64_mul_ok(*tile_count_out, 1u + pair_tile, &words) ||
        !q36_u64_mul_ok(words, sizeof(uint32_t), &bytes)) {
        free(grouped_pairs);
        return NULL;
    }

    tiles = q36_gpu_tensor_alloc(bytes);
    tiles_host = tiles ? q36_vk_tensor_contents_labeled(tiles, "submit_wait_moe_tiles_build") : NULL;
    if (!tiles || !tiles_host) {
        q36_gpu_tensor_free(tiles);
        free(grouped_pairs);
        return NULL;
    }
    memset(tiles_host, 0xff, (size_t)bytes);
    for (uint32_t expert = 0; expert < n_expert; expert++) {
        if (counts[expert] != 0 && expert_slot_map && expert_slot_map[expert] == UINT32_MAX) {
            free(grouped_pairs);
            q36_gpu_tensor_free(tiles);
            return NULL;
        }
        for (uint32_t i = offsets[expert]; i < offsets[expert + 1u]; i += pair_tile) {
            uint32_t base = tile * (1u + pair_tile);
            tiles_host[base] = expert_slot_map ? expert_slot_map[expert] : expert;
            for (uint32_t u = 0; u < pair_tile && i + u < offsets[expert + 1u]; u++) {
                tiles_host[base + 1u + u] = grouped_pairs[i + u];
            }
            tile++;
        }
    }
    free(grouped_pairs);
    return tiles;
}

static q36_gpu_tensor *q36_vk_moe_build_tiles(const uint32_t *selected_host,
                                               uint64_t n_slot,
                                               uint32_t n_expert,
                                               const uint32_t *expert_slot_map,
                                               uint32_t *tile_count_out) {
    return q36_vk_moe_build_tiles_ex(selected_host, n_slot, n_expert,
                                     expert_slot_map, Q36_VK_MOE_PAIR_TILE,
                                     false, tile_count_out);
}

/* One routed expert matvec batch over n_tok tokens.  Pairs are grouped by
 * expert on the host so workgroup y can own one expert and up to
 * Q36_VK_MOE_PAIR_TILE pair ids, loading each expert row block once and
 * updating that many q8 accumulation chains before advancing.
 *
 * The whole expert bank and its .scale tensor are cached on device through
 * the weight cache and the router's expert ids index them directly, so a
 * decode step moves no expert bytes at all.  If the bank does not fit the
 * heaps the runtime falls back to packing one copy per selected expert. */
static int q36_vk_moe_matvec(q36_gpu_tensor *out,
                              const void *model_map,
                              uint64_t model_size,
                              const q36_gpu_moe_weight *w,
                              const q36_gpu_tensor *qx,
                              bool x_per_expert,
                              bool fast_allowed,
                              q36_vk_stream_part stream_part,
                              const uint32_t *stream_slot_map,
                              bool resident_bank,
                              const q36_gpu_tensor *selected,
                              uint32_t n_used,
                              uint32_t n_tok,
                             uint32_t in_dim,
                             uint32_t out_dim,
                             uint32_t n_expert) {
    uint64_t block_bytes = q36_vk_iq_block_bytes(w->type);
    uint64_t blocks;
    uint64_t row_bytes;
    uint64_t expert_stride;
    uint64_t weight_bytes;
    uint64_t scale_bytes = (uint64_t)n_expert * sizeof(float);
    uint64_t n_slot = (uint64_t)n_tok * n_used;
    uint64_t packed_weight_bytes = 0;
    uint64_t packed_scale_bytes = 0;
    const unsigned char *source;
    const unsigned char *scales_source = NULL;
    const uint32_t *selected_host;
    q36_gpu_tensor *tiles = NULL;
    q36_gpu_tensor *packed_weights = NULL;
    q36_gpu_tensor *packed_scales = NULL;
    const uint32_t *tiles_host;
    uint32_t tile_count = 0;
    uint32_t packed_count = 0;
    uint32_t packed_expert[256];
    uint32_t packed_slot[256];
    unsigned char *packed_weight_host;
    float *packed_scales_host = NULL;

    if (block_bytes == 0 || in_dim == 0 || (in_dim % Q36_VK_QK_K) != 0 || out_dim == 0 || n_tok == 0) return 0;
    blocks = in_dim / Q36_VK_QK_K;
    row_bytes = blocks * block_bytes;
    expert_stride = row_bytes * out_dim;
    if (expert_stride > UINT32_MAX ||
        !q36_u64_mul_ok(expert_stride, n_expert, &weight_bytes)) {
        return 0;
    }
    source = q36_gpu_weight_bytes(model_map, model_size, w->offset, weight_bytes);
    if (!source) return 0;
    if (w->has_scales) {
        scales_source = q36_gpu_weight_bytes(model_map, model_size, w->scales_offset, scale_bytes);
        if (!scales_source) return 0;
    }
    if (!q36_gpu_tensor_range_ok(out, 0, n_slot * out_dim * sizeof(float)) ||
        !q36_gpu_tensor_range_ok(selected, 0, n_slot * sizeof(uint32_t)) ||
        !q36_gpu_tensor_range_ok(qx, 0, (x_per_expert ? n_slot : n_tok) * blocks * sizeof(q36_vk_block_q8_K))) {
        return 0;
    }

    /* Sparse routes waste the eight-pair tile; index selections directly. */
    bool direct = n_slot <= n_expert && n_tok <= 32u && stream_part == Q36_VK_STREAM_PART_NONE &&
                  (!q36_vk_stream.enabled || resident_bank) && q36_vk_moe_bank_cache &&
                  (w->type == Q36_VK_TENSOR_IQ4_XS || w->type == Q36_VK_TENSOR_Q4_K);
    tiles_host = NULL;
    if (direct) {
        tile_count = (uint32_t)n_slot;
    } else if (n_slot <= 4096u && stream_part == Q36_VK_STREAM_PART_NONE &&
        (!q36_vk_stream.enabled || resident_bank) && q36_vk_moe_bank_cache) {
        tiles = q36_vk_moe_tiles_gpu(selected, (uint32_t)n_slot, n_expert, NULL, Q36_VK_MOE_PAIR_TILE);
        tile_count = q36_vk_moe_tile_bound((uint32_t)n_slot, n_expert, Q36_VK_MOE_PAIR_TILE);
    }
    if (!tiles && !direct) {
        selected_host = q36_vk_tensor_contents_labeled((q36_gpu_tensor *)selected, "submit_wait_moe_selected");
        if (!selected_host) return 0;
        for (uint64_t slot = 0; slot < n_slot; slot++) {
            if (selected_host[slot] >= n_expert) return 0;
        }
        tiles = q36_vk_moe_build_tiles(selected_host,
                                       n_slot,
                                       n_expert,
                                       stream_part != Q36_VK_STREAM_PART_NONE ? stream_slot_map : NULL,
                                       &tile_count);
        tiles_host = tiles ? q36_vk_tensor_contents_labeled(tiles, "submit_wait_moe_tiles_read") : NULL;
        if (!tiles || !tiles_host || tile_count == 0) {
            q36_gpu_tensor_free(tiles);
            return 0;
        }
    }

    struct {
        uint32_t out_dim;
        uint32_t blocks;
        uint32_t row_bytes;
        uint32_t expert_stride;
        uint32_t type;
        uint32_t n_used;
        uint32_t has_scales;
        uint32_t x_per_expert;
        uint32_t packed_weights;
    } push = {
        out_dim, (uint32_t)blocks, (uint32_t)row_bytes, (uint32_t)expert_stride,
        w->type, n_used, w->has_scales ? 1u : 0u, x_per_expert ? 1u : 0u, 0u,
    };

    if (stream_part != Q36_VK_STREAM_PART_NONE && stream_slot_map) {
        pthread_mutex_lock(&q36_vk_mu);
        q36_gpu_tensor *tables = q36_vk_iq_tables_unlocked();
        const q36_gpu_tensor *bank = q36_vk_stream_weight_tensor_unlocked(stream_part);
        const q36_gpu_tensor *bank_scales = q36_vk_stream_scale_tensor_unlocked(stream_part);
        int ok = tables && bank && (!w->has_scales || bank_scales);
        if (ok) {
            const q36_gpu_tensor *bindings[6] = {
                bank, qx, tiles, w->has_scales ? bank_scales : bank, out, tables,
            };
            q36_vk_kernel *kernel = (q36_vk_use_moe_fast() && fast_allowed && w->type != Q36_VK_TENSOR_IQ4_XS) ? &q36_vk.moe_matvec_fast : &q36_vk.moe_matvec;
            ok = q36_vk_run_unlocked(w->type == Q36_VK_TENSOR_Q2_K && x_per_expert ? "moe_q2k_down_stream" :
                                     (w->type == Q36_VK_TENSOR_IQ2_XXS ? "moe_iq2_matvec_stream" : "moe_matvec_stream"),
                                     kernel, bindings, &push, sizeof(push),
                                     (out_dim + 7u) / 8u, tile_count, 1);
        }
        pthread_mutex_unlock(&q36_vk_mu);
        if (ok) {
            q36_gpu_tensor_free(tiles);
            return 1;
        }
    }

    if ((!q36_vk_stream.enabled || resident_bank) && q36_vk_moe_bank_cache) {
        pthread_mutex_lock(&q36_vk_mu);
        q36_gpu_tensor *tables = q36_vk_iq_tables_unlocked();
        q36_gpu_tensor *bank = tables ? q36_vk_weight_get_unlocked(source, weight_bytes) : NULL;
        q36_gpu_tensor *bank_scales = NULL;
        if (bank && w->has_scales) {
            bank_scales = q36_vk_weight_get_unlocked(scales_source, scale_bytes);
            if (!bank_scales) bank = NULL;
        }
        if (bank) {
            const q36_gpu_tensor *bindings[6] = {
                bank, qx, direct ? selected : tiles, bank_scales ? bank_scales : bank, out, tables,
            };
            q36_vk_kernel *kernel = (q36_vk_use_moe_fast() && fast_allowed && w->type != Q36_VK_TENSOR_IQ4_XS) ? &q36_vk.moe_matvec_fast : &q36_vk.moe_matvec;
            if (direct) kernel = w->type == Q36_VK_TENSOR_IQ4_XS ?
                &q36_vk.moe_iq4_xs_single : &q36_vk.moe_q4_k_single;
            int ok = q36_vk_run_unlocked(w->type == Q36_VK_TENSOR_Q2_K && x_per_expert ? "moe_q2k_down" :
                                         (w->type == Q36_VK_TENSOR_IQ2_XXS ? "moe_iq2_matvec" : "moe_matvec"),
                                         kernel, bindings, &push, sizeof(push),
                                         (out_dim + 7u) / 8u, tile_count, 1);
            pthread_mutex_unlock(&q36_vk_mu);
            q36_gpu_tensor_free(tiles);
            return ok;
        }
        q36_vk_moe_bank_cache = false;
        pthread_mutex_unlock(&q36_vk_mu);
        fprintf(stderr, "q36: Vulkan expert bank cache exhausted device memory, "
                        "falling back to per-call expert staging\n");
    }

    /* Packed per-call staging needs expert ids on the host; GPU-built tiles
     * only serve the resident-bank dispatch above. */
    if (!tiles_host) {
        q36_gpu_tensor_free(tiles);
        return 0;
    }
    memset(packed_slot, 0xff, sizeof(packed_slot));
    for (uint64_t slot = 0; slot < n_slot; slot++) {
        uint32_t expert = selected_host[slot];
        if (packed_slot[expert] != UINT32_MAX) continue;
        packed_slot[expert] = packed_count;
        packed_expert[packed_count++] = expert;
    }
    q36_gpu_tensor_free(tiles);
    tiles = q36_vk_moe_build_tiles(selected_host, n_slot, n_expert,
                                   packed_slot, &tile_count);
    if (!tiles || tile_count == 0 ||
        !q36_u64_mul_ok(packed_count, expert_stride, &packed_weight_bytes)) {
        q36_gpu_tensor_free(tiles);
        return 0;
    }
    packed_weights = q36_gpu_tensor_alloc(packed_weight_bytes);
    if (w->has_scales) {
        packed_scale_bytes = (uint64_t)packed_count * sizeof(float);
        packed_scales = q36_gpu_tensor_alloc(packed_scale_bytes);
    }
    packed_weight_host = packed_weights ? q36_vk_tensor_contents_labeled(packed_weights, "submit_wait_moe_pack_weights") : NULL;
    packed_scales_host = packed_scales ? q36_vk_tensor_contents_labeled(packed_scales, "submit_wait_moe_pack_scales") : NULL;
    if (!packed_weights || !packed_weight_host ||
        (w->has_scales && (!packed_scales || !packed_scales_host))) {
        q36_gpu_tensor_free(packed_scales);
        q36_gpu_tensor_free(packed_weights);
        q36_gpu_tensor_free(tiles);
        return 0;
    }
    for (uint32_t slot = 0; slot < packed_count; slot++) {
        const uint32_t expert = packed_expert[slot];
        memcpy(packed_weight_host + (uint64_t)slot * expert_stride,
               source + (uint64_t)expert * expert_stride,
               (size_t)expert_stride);
        if (packed_scales_host) packed_scales_host[slot] = ((const float *)scales_source)[expert];
    }
    push.packed_weights = 0u;

    pthread_mutex_lock(&q36_vk_mu);
    q36_gpu_tensor *tables = q36_vk_iq_tables_unlocked();
    int ok = tables != NULL;
    if (ok) {
        const q36_gpu_tensor *bindings[6] = {
            packed_weights,
            qx,
            tiles,
            w->has_scales ? packed_scales : packed_weights,
            out,
            tables,
        };
        q36_vk_kernel *kernel = (q36_vk_use_moe_fast() && fast_allowed && w->type != Q36_VK_TENSOR_IQ4_XS) ? &q36_vk.moe_matvec_fast : &q36_vk.moe_matvec;
        ok = q36_vk_run_unlocked(w->type == Q36_VK_TENSOR_Q2_K && x_per_expert ? "moe_q2k_down" :
                                 (w->type == Q36_VK_TENSOR_IQ2_XXS ? "moe_iq2_matvec" : "moe_matvec"),
                                 kernel, bindings, &push, sizeof(push),
                                 (out_dim + 7u) / 8u, tile_count, 1);
    }
    pthread_mutex_unlock(&q36_vk_mu);
    q36_gpu_tensor_free(packed_scales);
    q36_gpu_tensor_free(packed_weights);
    q36_gpu_tensor_free(tiles);
    return ok;
}

int q36_gpu_matmul_iq_quant_q8_scaled_tensor(q36_gpu_tensor *out,
                                              const void *model_map,
                                              uint64_t model_size,
                                              uint64_t weight_offset,
                                              uint32_t weight_type,
                                              uint64_t in_dim,
                                              uint64_t out_dim,
                                              const q36_gpu_tensor *q8,
                                              uint64_t n_tok,
                                              float scale) {
    uint64_t block_bytes = q36_vk_iq_block_bytes(weight_type);
    uint64_t blocks, row_bytes, weight_bytes, out_bytes, q8_bytes;
    uint32_t tile_count;
    q36_gpu_tensor *tiles;
    uint32_t *tp;
    const unsigned char *source;
    int ok;

    bool extra_type = weight_type == Q36_VK_TENSOR_IQ2_XXS ||
                      weight_type == Q36_VK_TENSOR_IQ2_XS ||
                      weight_type == Q36_VK_TENSOR_IQ2_S ||
                      weight_type == Q36_VK_TENSOR_IQ1_S ||
                      weight_type == Q36_VK_TENSOR_IQ4_NL ||
                      (weight_type == Q36_VK_TENSOR_IQ1_M && n_tok > 8u &&
                       !q36_vk_micro_batch && q36_vk.have_f16 &&
                       q36_vk_use_dense_iq3_fast() && q36_vk_env_default_on("Q36_VK_IQ1_M_MMQ"));
    if ((weight_type != Q36_VK_TENSOR_IQ3_XXS &&
         weight_type != Q36_VK_TENSOR_IQ3_S &&
         weight_type != Q36_VK_TENSOR_IQ4_XS &&
         weight_type != Q36_VK_TENSOR_IQ1_M && !extra_type) ||
        in_dim == 0 || (in_dim % Q36_VK_QK_K) != 0 ||
        out_dim == 0 || n_tok == 0 || in_dim > UINT32_MAX ||
        out_dim > UINT32_MAX || n_tok > UINT32_MAX) return 0;
    blocks = in_dim / Q36_VK_QK_K;
    row_bytes = blocks * block_bytes;
    if (row_bytes == 0 || row_bytes > UINT32_MAX ||
        !q36_u64_mul_ok(row_bytes, out_dim, &weight_bytes) ||
        weight_bytes > UINT32_MAX ||
        !q36_u64_mul_ok(n_tok, out_dim, &out_bytes) ||
        !q36_u64_mul_ok(out_bytes, sizeof(float), &out_bytes) ||
        !q36_u64_mul_ok(n_tok, blocks, &q8_bytes) ||
        !q36_u64_mul_ok(q8_bytes, sizeof(q36_vk_block_q8_K), &q8_bytes)) return 0;
    if (!q36_gpu_tensor_range_ok(out, 0, out_bytes) ||
        !q36_gpu_tensor_range_ok(q8, 0, q8_bytes)) return 0;
    source = q36_gpu_weight_bytes(model_map, model_size, weight_offset, weight_bytes);
    if (!source) return 0;
    if (q36_gpu_dense_prefill_exact && !q36_vk_micro_batch && n_tok > 1u)
        return q36_vk_prefill_quant(out,model_map,model_size,weight_offset,weight_type,
            in_dim,out_dim,q8,n_tok,scale,source,row_bytes,weight_bytes,q36_gpu_matmul_iq_quant_q8_scaled_tensor);


    /* These specialized verifiers own four complete output rows. */
    bool verify_tail = ((q36_vk.bc250 && weight_type == Q36_VK_TENSOR_IQ2_XXS) ||
                        weight_type == Q36_VK_TENSOR_IQ2_S ||
                        weight_type == Q36_VK_TENSOR_IQ2_XS ||
                        weight_type == Q36_VK_TENSOR_IQ3_XXS) && out_dim % 4u;
    if (q36_vk_micro_batch && n_tok > 1u &&
        (n_tok > 8u || verify_tail || q36_vk.subgroup_size != 64u || !q36_vk_use_dense_iq3_fast())) {
        uint64_t qb = in_dim / 256u * sizeof(q36_vk_block_q8_K);
        uint64_t ob = out_dim * sizeof(float);
        int ok = 1;
        for (uint64_t t = 0; ok && t < n_tok; t++) {
            q36_gpu_tensor *qi = q36_gpu_tensor_view((q36_gpu_tensor *)q8, t * qb, qb);
            q36_gpu_tensor *oi = q36_gpu_tensor_view(out, t * ob, ob);
            ok = qi && oi && q36_gpu_matmul_iq_quant_q8_scaled_tensor(oi, model_map, model_size, weight_offset,
                    weight_type, in_dim, out_dim, qi, 1, scale);
            q36_gpu_tensor_free(qi);
            q36_gpu_tensor_free(oi);
        }
        return ok;
    }

    if (extra_type) {
        pthread_mutex_lock(&q36_vk_mu);
        q36_gpu_tensor *tables = q36_vk_iq_tables_unlocked();
        q36_gpu_tensor *weights = tables ?
            q36_vk_weight_get_unlocked(source, weight_bytes) : NULL;
        ok = weights != NULL;
        if (ok) {
            const q36_gpu_tensor *bindings[4] = { weights, q8, out, tables };
            const char *op = q36_vk_prof_matmul_shape(
                weight_type, (uint32_t)n_tok, (uint32_t)in_dim,
                (uint32_t)out_dim, n_tok == 1u ?
                    "dense_extra_decode" : "dense_extra_mmq", 0);
            if (q36_vk_micro_batch && n_tok > 1u && n_tok <= 8u) {
                struct { uint32_t out_dim, blocks, row_bytes, type; float scale; uint32_t n_tok; }
                    push = { out_dim, blocks, row_bytes, weight_type, scale, n_tok };
                unsigned exact = (unsigned)n_tok - 2u;
                bool muse = weight_type == Q36_VK_TENSOR_IQ2_S && n_tok >= 3 && n_tok <= 4 &&
                            out_dim%4u == 0 && q36_vk.have_int16 && q36_vk_muse_matrix(in_dim,out_dim);
                ok = q36_vk_run_unlocked("dense_extra_verify", muse ? &q36_vk.muse_iq2_s_verify[exact] :
                    weight_type == Q36_VK_TENSOR_IQ2_S ?
                    &q36_vk.dense_iq2_s_verify[exact] : weight_type == Q36_VK_TENSOR_IQ2_XS ?
                    &q36_vk.dense_iq2_xs_verify[exact] : weight_type == Q36_VK_TENSOR_IQ2_XXS ?
                    &q36_vk.dense_iq2_xxs_verify[exact] : &q36_vk.dense_extra_decode_batch[exact],
                    bindings, &push, sizeof(push), ((uint32_t)out_dim + 3u) / 4u, 1, 1);
            } else if (n_tok == 1u) {
                struct {
                    uint32_t out_dim;
                    uint32_t blocks;
                    uint32_t row_bytes;
                    uint32_t type;
                    float scale;
                } push = {
                    (uint32_t)out_dim, (uint32_t)blocks,
                    (uint32_t)row_bytes, weight_type, scale,
                };
                uint32_t rows = 4u;
                q36_vk_kernel *kernel = &q36_vk.dense_extra_decode;
                if (weight_type == Q36_VK_TENSOR_IQ2_S && out_dim % 4u == 0u) {
                    kernel = &q36_vk.dense_iq2_s_decode;
                } else if (weight_type == Q36_VK_TENSOR_IQ4_NL && in_dim <= 5120u && out_dim <= 1024u) {
                    kernel = &q36_vk.dense_iq4_nl_decode;
                    rows = 1u;
                }
                if (q36_vk.bc250 && q36_vk.have_storage16 && q36_vk_use_dense_iq3_fast()) {
                    for (unsigned i = 0; i < Q36_VK_IQ_DECODE_TILES; i++) {
                        if (weight_type == q36_vk_iq_decode_tiles[i].type &&
                            out_dim % q36_vk_iq_decode_tiles[i].rows == 0) {
                            kernel = &q36_vk.dense_iq_packed_decode[i];
                            rows = q36_vk_iq_decode_tiles[i].rows;
                            break;
                        }
                    }
                }
                ok = q36_vk_run_unlocked(
                    op, kernel, bindings, &push, sizeof(push),
                    ((uint32_t)out_dim + rows - 1u) / rows, 1, 1);
            } else {
                struct {
                    uint32_t out_dim;
                    uint32_t n_tok;
                    uint32_t blocks;
                    uint32_t row_bytes;
                    uint32_t type;
                    float scale;
                } push = {
                    (uint32_t)out_dim, (uint32_t)n_tok,
                    (uint32_t)blocks, (uint32_t)row_bytes,
                    weight_type, scale,
                };
                bool wide = n_tok > 128u;
                unsigned i = n_tok <= 2u ? 0 : n_tok <= 4u ? 1 : 2;
                uint32_t rows = n_tok <= 8u ? 128u >> i : wide ? 64u : 32u;
                q36_vk_kernel *kernel = n_tok <= 8u ?
                    &q36_vk.dense_extra_small[i] : wide ?
                    &q36_vk.dense_extra_bm64_mmq : &q36_vk.dense_extra_mmq;
                if (weight_type == Q36_VK_TENSOR_IQ1_M)
                    kernel = wide ? &q36_vk.dense_iq1_m_bm64_mmq : &q36_vk.dense_iq1_m_mmq;
                if (in_dim >= 4096u && out_dim >= 4096u &&
                    (n_tok >= 1024u || (n_tok >= 512u && out_dim >= 8192u)) &&
                    (weight_type == Q36_VK_TENSOR_IQ2_XXS ||
                     weight_type == Q36_VK_TENSOR_IQ2_XS ||
                     weight_type == Q36_VK_TENSOR_IQ2_S)) {
                    kernel = &q36_vk.dense_extra_bm96_mmq;
                    rows = 96u;
                }
                if (weight_type == Q36_VK_TENSOR_IQ2_S && n_tok % 128u == 0u &&
                    in_dim == 6656u && out_dim == 19968u && q36_vk.bc250 &&
                    q36_vk.have_f16 && q36_vk.subgroup_size_control) {
                    kernel = &q36_vk.dense_pack_iq2_s_bm96_mmq;
                    rows = 96u;
                }
                ok = q36_vk_run_unlocked(
                    op, kernel, bindings, &push, sizeof(push),
                    ((uint32_t)out_dim + rows - 1u) / rows,
                    n_tok <= 8u ? 1u : ((uint32_t)n_tok + 127u) / 128u, 1);
            }
        }
        pthread_mutex_unlock(&q36_vk_mu);
        return ok;
    }

    if (weight_type == Q36_VK_TENSOR_IQ4_XS &&
        q36_vk_use_dense_iq3_fast() &&
        (out_dim % 4u == 0u || (n_tok != 1u && !q36_vk_micro_batch))) {
        pthread_mutex_lock(&q36_vk_mu);
        q36_gpu_tensor *weights = q36_vk_weight_get_unlocked(source, weight_bytes);
        ok = weights != NULL;
        if (ok) {
            const q36_gpu_tensor *bindings[4] = { weights, q8, out, NULL };
            if (q36_vk_micro_batch && n_tok > 1u && n_tok <= 8u) {
                struct { uint32_t out_dim, blocks, row_bytes; float scale; uint32_t n_tok; }
                    push = { out_dim, blocks, row_bytes, scale, n_tok };
                unsigned i = (unsigned)n_tok - 2u;
                q36_vk_kernel *kernel = &q36_vk.dense_iq4_xs_decode_batch[i];
                /* Native i16 wins at three through six tokens; reuse the IQ3 raw ring. */
                if (n_tok >= 3u && n_tok <= 6u && in_dim >= 4096u && out_dim >= 1024u &&
                    q36_vk.dense_iq4_xs_verify_i16[0].path) {
                    kernel = &q36_vk.dense_iq4_xs_verify_i16[i - 1u];
                    bindings[3] = q36_vk_predequant_b16_unlocked(q8, n_tok, blocks, Q36_PANEL_I16);
                    if (!bindings[3]) { pthread_mutex_unlock(&q36_vk_mu); return 0; }
                }
                ok = q36_vk_run_unlocked("dense_iq4_verify", kernel,
                    bindings, &push, sizeof(push), ((uint32_t)out_dim + 3u) / 4u, 1, 1);
            } else if (n_tok == 1u) {
                struct {
                    uint32_t out_dim;
                    uint32_t blocks;
                    uint32_t row_bytes;
                    float scale;
                } push = {
                    (uint32_t)out_dim, (uint32_t)blocks,
                    (uint32_t)row_bytes, scale,
                };
                const char *op = q36_vk_prof_matmul_shape(
                    weight_type, (uint32_t)n_tok, (uint32_t)in_dim,
                    (uint32_t)out_dim, "dense_iq4_xs_decode", 0);
                uint32_t rows = in_dim <= 6144u ? 2u : 4u;
                q36_vk_kernel *kernel = rows == 2u ?
                    &q36_vk.dense_iq4_xs_decode_r2 : &q36_vk.dense_iq4_xs_decode;
                ok = q36_vk_run_unlocked(
                    op, kernel, bindings, &push, sizeof(push),
                    ((uint32_t)out_dim + rows - 1u) / rows, 1, 1);
            } else {
                struct {
                    uint32_t out_dim;
                    uint32_t n_tok;
                    uint32_t blocks;
                    uint32_t row_bytes;
                    float scale;
                } push = {
                    (uint32_t)out_dim, (uint32_t)n_tok,
                    (uint32_t)blocks, (uint32_t)row_bytes, scale,
                };
                unsigned i = n_tok <= 2u ? 0 : n_tok <= 4u ? 1 : 2;
                uint32_t rows = n_tok <= 8u ? 128u >> i : n_tok > 128u ? 64u : 32u;
                q36_vk_kernel *kernel = n_tok <= 8u ?
                    &q36_vk.dense_iq4_xs_small[i] :
                    n_tok > 128u ? &q36_vk.dense_iq4_xs_bm64_mmq :
                    &q36_vk.dense_iq4_xs_mmq;
                if (in_dim >= 4096u && out_dim >= 4096u &&
                    (n_tok >= 1024u || (n_tok >= 512u && out_dim >= 8192u))) {
                    kernel = &q36_vk.dense_iq4_xs_bm96_mmq;
                    rows = 96u;
                }
                ok = q36_vk_run_unlocked(
                    "dense_iq4_xs_mmq", kernel, bindings, &push, sizeof(push),
                    ((uint32_t)out_dim + rows - 1u) / rows,
                    n_tok <= 8u ? 1u : ((uint32_t)n_tok + 127u) / 128u, 1);
            }
        }
        pthread_mutex_unlock(&q36_vk_mu);
        return ok;
    }

    if (weight_type == Q36_VK_TENSOR_IQ4_XS ||
        weight_type == Q36_VK_TENSOR_IQ1_M) {
        struct {
            uint32_t out_dim;
            uint32_t n_tok;
            uint32_t blocks;
            uint32_t row_bytes;
            float scale;
        } push = {
            (uint32_t)out_dim, (uint32_t)n_tok,
            (uint32_t)blocks, (uint32_t)row_bytes, scale,
        };
        pthread_mutex_lock(&q36_vk_mu);
        q36_gpu_tensor *tables = weight_type == Q36_VK_TENSOR_IQ1_M ?
            q36_vk_iq_tables_unlocked() : NULL;
        q36_gpu_tensor *weights = q36_vk_weight_get_unlocked(source, weight_bytes);
        ok = weights != NULL &&
             (weight_type != Q36_VK_TENSOR_IQ1_M || tables != NULL);
        if (ok) {
            const q36_gpu_tensor *bindings[4] = { weights, q8, out, tables };
            q36_vk_kernel *kernel = weight_type == Q36_VK_TENSOR_IQ4_XS ?
                &q36_vk.dense_iq4_xs : &q36_vk.dense_iq1_m;
            ok = q36_vk_run_unlocked(
                weight_type == Q36_VK_TENSOR_IQ4_XS ? "dense_iq4_xs" : "dense_iq1_m",
                kernel, bindings, &push, sizeof(push),
                (uint32_t)out_dim, (uint32_t)n_tok, 1);
        }
        pthread_mutex_unlock(&q36_vk_mu);
        return ok;
    }

    if ((weight_type == Q36_VK_TENSOR_IQ3_XXS ||
         weight_type == Q36_VK_TENSOR_IQ3_S) &&
        q36_vk_use_dense_iq3_fast()) {
        pthread_mutex_lock(&q36_vk_mu);
        q36_gpu_tensor *tables = q36_vk_iq_tables_unlocked();
        q36_gpu_tensor *weights = tables ?
            q36_vk_weight_get_unlocked(source, weight_bytes) : NULL;
        ok = weights != NULL;
        if (ok) {
            const q36_gpu_tensor *bindings[4] = { weights, q8, out, tables };
            if (q36_vk_micro_batch && n_tok > 1u && n_tok <= 8u &&
                (weight_type == Q36_VK_TENSOR_IQ3_S || weight_type == Q36_VK_TENSOR_IQ3_XXS)) {
                struct { uint32_t out_dim, blocks, row_bytes; float scale; uint32_t n_tok; }
                    push = { out_dim, blocks, row_bytes, scale, n_tok };
                unsigned i = (unsigned)n_tok - 2u;
                q36_vk_kernel *kernel = weight_type == Q36_VK_TENSOR_IQ3_S ?
                    &q36_vk.dense_iq3_s_decode_batch[i] : &q36_vk.dense_iq3_xxs_decode_batch[i];
                if (weight_type == Q36_VK_TENSOR_IQ3_S && q36_vk_muse_matrix(in_dim,out_dim) &&
                    q36_vk.have_int16 && out_dim%4u == 0u && n_tok <= 4u)
                    kernel = &q36_vk.muse_iq3_s_verify[i];
                bool raw = kernel->bindings == 5 && in_dim >= 4096u &&
                           out_dim >= 4096u && out_dim % 8u == 0u;
                if (q36_vk.bc250 && weight_type == Q36_VK_TENSOR_IQ3_S &&
                    n_tok <= 4u && !raw && (out_dim % 4u != 0u || kernel->bindings == 5))
                    kernel = &q36_vk.dense_iq3_s_verify_tail[i];
                if (raw) {
                    q36_gpu_tensor *expanded = q36_vk_predequant_b16_unlocked(q8, n_tok, blocks, Q36_PANEL_I16);
                    const q36_gpu_tensor *raw_bindings[5] = { weights, q8, out, tables, expanded };
                    ok = expanded && q36_vk_run_unlocked("dense_iq3_verify", kernel,
                        raw_bindings, &push, sizeof(push), (uint32_t)out_dim / 8u, 1, 1);
                } else {
                    ok = q36_vk_run_unlocked("dense_iq3_verify", kernel,
                        bindings, &push, sizeof(push), ((uint32_t)out_dim + 3u) / 4u, 1, 1);
                }
            } else if (n_tok == 1u) {
                struct {
                    uint32_t out_dim;
                    uint32_t blocks;
                    uint32_t row_bytes;
                    float scale;
                } push = {
                    (uint32_t)out_dim, (uint32_t)blocks,
                    (uint32_t)row_bytes, scale,
                };
                bool rows1 = weight_type == Q36_VK_TENSOR_IQ3_S &&
                             out_dim == 48u;
                /* Eight outputs amortize the grid and wider Q8 input loads. */
                bool rows8 = q36_vk.bc250 && weight_type == Q36_VK_TENSOR_IQ3_S &&
                             out_dim == 5120u && in_dim >= 5120u;
                bool packed = q36_vk.have_int16 && weight_type == Q36_VK_TENSOR_IQ3_S &&
                              out_dim % 4u == 0u &&
                              q36_vk_muse_matrix(in_dim, out_dim);
                bool rows4 = weight_type == Q36_VK_TENSOR_IQ3_S &&
                             (packed || (out_dim == 5120 && in_dim >= 6144) ||
                              out_dim == 6144 ||
                              out_dim == 10240 || out_dim == 17408);
                bool xxs_rows4 = weight_type == Q36_VK_TENSOR_IQ3_XXS &&
                                 out_dim % 4u == 0u;
                bool full_rows5 = weight_type == Q36_VK_TENSOR_IQ3_S &&
                                  !rows1 && !rows4 && out_dim % 5u == 0u;
                q36_vk_kernel *kernel = weight_type == Q36_VK_TENSOR_IQ3_XXS ?
                    (xxs_rows4 ? &q36_vk.dense_iq3_xxs_decode_r4 :
                                 &q36_vk.dense_iq3_xxs_decode) :
                    (rows1 ? &q36_vk.dense_iq3_s_decode_r1 :
                     rows8 ? &q36_vk.dense_iq3_s_decode_r8 :
                     packed ? &q36_vk.dense_iq3_s_decode_packed :
                     rows4 ? &q36_vk.dense_iq3_s_decode_r4 :
                     full_rows5 ? &q36_vk.dense_iq3_s_decode_full :
                                  &q36_vk.dense_iq3_s_decode);
                const char *op = q36_vk_prof_matmul_shape(
                    weight_type, (uint32_t)n_tok, (uint32_t)in_dim,
                    (uint32_t)out_dim,
                    weight_type == Q36_VK_TENSOR_IQ3_XXS ?
                        "dense_iq3_xxs_decode" : "dense_iq3_s_decode", 0);
                ok = q36_vk_run_unlocked(
                    op,
                    kernel, bindings, &push, sizeof(push),
                    rows1 ? (uint32_t)out_dim :
                    rows8 ? ((uint32_t)out_dim + 7u) / 8u :
                    rows4 || xxs_rows4 ?
                        ((uint32_t)out_dim + 3u) / 4u :
                        ((uint32_t)out_dim + 4u) / 5u,
                    1, 1);
            } else {
                struct {
                    uint32_t out_dim;
                    uint32_t n_tok;
                    uint32_t blocks;
                    uint32_t row_bytes;
                    float scale;
                } push = {
                    (uint32_t)out_dim, (uint32_t)n_tok,
                    (uint32_t)blocks, (uint32_t)row_bytes, scale,
                };
                bool small_rows = weight_type == Q36_VK_TENSOR_IQ3_S &&
                                  out_dim == 48u && n_tok <= 128u;
                bool wide_rows = !small_rows && n_tok > 128u;
                q36_vk_kernel *kernel = weight_type == Q36_VK_TENSOR_IQ3_XXS ?
                    (wide_rows ? &q36_vk.dense_iq3_xxs_bm64_mmq :
                                 &q36_vk.dense_iq3_xxs_mmq) :
                    small_rows ? &q36_vk.dense_iq3_s_mmq_r4 :
                    wide_rows ? &q36_vk.dense_iq3_s_bm64_mmq :
                                 &q36_vk.dense_iq3_s_mmq;
                uint32_t rows = small_rows ? 4u : wide_rows ? 64u : 32u;
                if (in_dim >= 4096u && out_dim >= 4096u &&
                    (n_tok >= 1024u || (n_tok >= 512u && out_dim >= 8192u))) {
                    kernel = weight_type == Q36_VK_TENSOR_IQ3_XXS ?
                        &q36_vk.dense_iq3_xxs_bm96_mmq : &q36_vk.dense_iq3_s_bm96_mmq;
                    rows = 96u;
                }
                if (n_tok <= 8u) {
                    unsigned i = n_tok <= 2u ? 0 : n_tok <= 4u ? 1 : 2;
                    rows = 128u >> i;
                    kernel = weight_type == Q36_VK_TENSOR_IQ3_XXS ?
                        &q36_vk.dense_iq3_xxs_small[i] : &q36_vk.dense_iq3_s_small[i];
                }
                const char *op = q36_vk_prof_matmul_shape(
                    weight_type, (uint32_t)n_tok, (uint32_t)in_dim,
                    (uint32_t)out_dim, "dense_iq3_mmq", 0);
                q36_panel_mode mode = q36_vk_dense_panel(weight_type, in_dim, out_dim, n_tok, &kernel, &rows);
                q36_gpu_tensor *b16 = q36_vk_predequant_b16_unlocked(q8, n_tok, blocks, mode);
                const q36_gpu_tensor *mmq_bindings[5] = {
                    weights, q8, out, tables, b16,
                };
                ok = b16 != NULL &&
                     q36_vk_run_unlocked(
                    op, kernel,
                    mmq_bindings, &push, sizeof(push),
                    ((uint32_t)out_dim + rows - 1u) / rows,
                    n_tok <= 8u ? 1u : ((uint32_t)n_tok + 127u) / 128u, 1);
            }
        }
        pthread_mutex_unlock(&q36_vk_mu);
        return ok;
    }

    tile_count = ((uint32_t)n_tok + Q36_VK_MOE_PAIR_TILE - 1u) /
                 Q36_VK_MOE_PAIR_TILE;
    tiles = q36_gpu_tensor_alloc((uint64_t)tile_count *
                                 (1u + Q36_VK_MOE_PAIR_TILE) * sizeof(uint32_t));
    tp = tiles ? q36_vk_tensor_contents_labeled(tiles, "submit_wait_dense_iq_tiles") : NULL;
    if (!tiles || !tp) {
        q36_gpu_tensor_free(tiles);
        return 0;
    }
    memset(tp, 0xff, (size_t)q36_gpu_tensor_bytes(tiles));
    for (uint32_t tile = 0; tile < tile_count; tile++) {
        uint32_t base = tile * (1u + Q36_VK_MOE_PAIR_TILE);
        tp[base] = 0;
        for (uint32_t u = 0; u < Q36_VK_MOE_PAIR_TILE; u++) {
            uint32_t tok = tile * Q36_VK_MOE_PAIR_TILE + u;
            if (tok < n_tok) tp[base + 1u + u] = tok;
        }
    }

    struct {
        uint32_t out_dim;
        uint32_t blocks;
        uint32_t row_bytes;
        uint32_t expert_stride;
        uint32_t type;
        uint32_t n_used;
        uint32_t has_scales;
        uint32_t x_per_expert;
        uint32_t packed_weights;
    } push = {
        (uint32_t)out_dim, (uint32_t)blocks, (uint32_t)row_bytes,
        (uint32_t)weight_bytes, weight_type, 1u, 0u, 0u, 0u,
    };

    pthread_mutex_lock(&q36_vk_mu);
    q36_gpu_tensor *tables = q36_vk_iq_tables_unlocked();
    q36_gpu_tensor *weights = tables ?
        q36_vk_weight_get_unlocked(source, weight_bytes) : NULL;
    ok = weights != NULL;
    if (ok) {
        const q36_gpu_tensor *bindings[6] = {
            weights, q8, tiles, weights, out, tables,
        };
        q36_vk_kernel *kernel = (q36_vk_use_moe_fast()) ?
            &q36_vk.moe_matvec_fast : &q36_vk.moe_matvec;
        ok = q36_vk_run_unlocked("dense_iq_matmul", kernel, bindings,
                                 &push, sizeof(push),
                                 ((uint32_t)out_dim + 7u) / 8u,
                                 tile_count, 1);
    }
    pthread_mutex_unlock(&q36_vk_mu);
    q36_gpu_tensor_free(tiles);
    if (ok && scale != 1.0f) {
        float *p = q36_vk_tensor_contents_labeled(out, "submit_wait_dense_iq_scale");
        if (!p) return 0;
        for (uint64_t i = 0; i < n_tok * out_dim; i++) p[i] *= scale;
    }
    return ok;
}

int q36_gpu_matmul_iq_quant_scaled_tensor(q36_gpu_tensor *out,
                                           const void *model_map,
                                           uint64_t model_size,
                                           uint64_t weight_offset,
                                           uint32_t weight_type,
                                           uint64_t in_dim,
                                           uint64_t out_dim,
                                           const q36_gpu_tensor *x,
                                           uint64_t n_tok,
                                           float scale) {
    q36_gpu_tensor *q8 = q36_vk_quantize_q8_k_alloc_tensor(x, in_dim, n_tok);
    if (!q8) return 0;
    int ok = q36_gpu_matmul_iq_quant_q8_scaled_tensor(
        out, model_map, model_size, weight_offset, weight_type,
        in_dim, out_dim, q8, n_tok, scale);
    q36_gpu_tensor_free(q8);
    return ok;
}

static int q36_vk_moe_gate_up_swiglu(q36_gpu_tensor *out,
                                          const void *model_map,
                                          uint64_t model_size,
                                          const q36_gpu_moe_weight *gate,
                                          const q36_gpu_moe_weight *up,
                                          const q36_gpu_tensor *selected,
                                          const q36_gpu_tensor *qx,
                                          const uint32_t *stream_slot_map,
                                          bool resident_bank,
                                          uint32_t n_used,
                                          uint32_t n_tok,
                                          uint32_t in_dim,
                                         uint32_t mid_dim,
                                         uint32_t n_expert) {
    bool iq4 = gate && up && gate->type == Q36_VK_TENSOR_IQ4_XS && up->type == Q36_VK_TENSOR_IQ4_XS;
    const uint64_t block_bytes = iq4 ? 136u : 66u;
    uint64_t blocks;
    uint64_t row_bytes;
    uint64_t expert_stride;
    uint64_t weight_bytes;
    uint64_t scale_bytes = (uint64_t)n_expert * sizeof(float);
    uint64_t n_slot = (uint64_t)n_tok * n_used;
    const unsigned char *gate_source;
    const unsigned char *up_source;
    const unsigned char *gate_scales_source = NULL;
    const unsigned char *up_scales_source = NULL;
    const uint32_t *selected_host;
    q36_gpu_tensor *tiles = NULL;
    uint32_t tile_count = 0;
    int ok = 0;

    if (!q36_vk_use_moe_gate_up() || (!iq4 && n_tok > 1u && n_tok < 32u) ||
        (!q36_vk_moe_bank_cache && !stream_slot_map)) return 0;
    if (!gate || !up || !selected || !qx || !out || n_used == 0 || n_tok == 0 || n_expert == 0) return 0;
    if (!iq4 && (gate->type != Q36_VK_TENSOR_IQ2_XXS || up->type != Q36_VK_TENSOR_IQ2_XXS)) return 0;
    if (iq4 && (stream_slot_map || (q36_vk_stream.enabled && !resident_bank) ||
                n_tok > 32u || n_slot > n_expert)) return 0;
    if (in_dim == 0 || (in_dim % Q36_VK_QK_K) != 0 || mid_dim == 0) return 0;
    blocks = in_dim / Q36_VK_QK_K;
    row_bytes = blocks * block_bytes;
    expert_stride = row_bytes * mid_dim;
    if (expert_stride > UINT32_MAX || row_bytes > UINT32_MAX || blocks > UINT32_MAX ||
        !q36_u64_mul_ok(expert_stride, n_expert, &weight_bytes)) {
        return 0;
    }
    gate_source = q36_gpu_weight_bytes(model_map, model_size, gate->offset, weight_bytes);
    up_source = q36_gpu_weight_bytes(model_map, model_size, up->offset, weight_bytes);
    if (!gate_source || !up_source) return 0;
    if (gate->has_scales) {
        gate_scales_source = q36_gpu_weight_bytes(model_map, model_size, gate->scales_offset, scale_bytes);
        if (!gate_scales_source) return 0;
    }
    if (up->has_scales) {
        up_scales_source = q36_gpu_weight_bytes(model_map, model_size, up->scales_offset, scale_bytes);
        if (!up_scales_source) return 0;
    }
    if (!q36_gpu_tensor_range_ok(out, 0, n_slot * mid_dim * sizeof(float)) ||
        !q36_gpu_tensor_range_ok(selected, 0, n_slot * sizeof(uint32_t)) ||
        !q36_gpu_tensor_range_ok(qx, 0, (uint64_t)n_tok * blocks * sizeof(q36_vk_block_q8_K))) {
        return 0;
    }

    if (iq4) tile_count = (uint32_t)n_slot;
    if (!iq4 && n_slot <= 4096u && !stream_slot_map &&
        (!q36_vk_stream.enabled || resident_bank)) {
        tiles = q36_vk_moe_tiles_gpu(selected, (uint32_t)n_slot, n_expert, NULL, Q36_VK_MOE_PAIR_TILE);
        tile_count = q36_vk_moe_tile_bound((uint32_t)n_slot, n_expert, Q36_VK_MOE_PAIR_TILE);
    }
    if (!tiles && !iq4) {
        selected_host = q36_vk_tensor_contents_labeled((q36_gpu_tensor *)selected, "submit_wait_moe_gate_up_selected");
        if (!selected_host) return 0;
        for (uint64_t slot = 0; slot < n_slot; slot++) {
            if (selected_host[slot] >= n_expert) return 0;
        }
        tiles = q36_vk_moe_build_tiles(selected_host,
                                       n_slot,
                                       n_expert,
                                       stream_slot_map,
                                       &tile_count);
        if (!tiles || tile_count == 0) {
            q36_gpu_tensor_free(tiles);
            return 0;
        }
    }

    struct {
        uint32_t out_dim;
        uint32_t blocks;
        uint32_t row_bytes;
        uint32_t expert_stride;
        uint32_t n_used;
        uint32_t has_gate_scales;
        uint32_t has_up_scales;
    } push = {
        mid_dim, (uint32_t)blocks, (uint32_t)row_bytes, (uint32_t)expert_stride,
        n_used, gate->has_scales ? 1u : 0u, up->has_scales ? 1u : 0u,
    };

    pthread_mutex_lock(&q36_vk_mu);
    q36_gpu_tensor *tables = q36_vk_iq_tables_unlocked();
    const q36_gpu_tensor *gate_bank = NULL;
    const q36_gpu_tensor *up_bank = NULL;
    const q36_gpu_tensor *gate_scales = NULL;
    const q36_gpu_tensor *up_scales = NULL;
    if (stream_slot_map) {
        gate_bank = q36_vk_stream_weight_tensor_unlocked(Q36_VK_STREAM_PART_GATE);
        up_bank = q36_vk_stream_weight_tensor_unlocked(Q36_VK_STREAM_PART_UP);
        gate_scales = q36_vk_stream_scale_tensor_unlocked(Q36_VK_STREAM_PART_GATE);
        up_scales = q36_vk_stream_scale_tensor_unlocked(Q36_VK_STREAM_PART_UP);
    } else {
        gate_bank = tables ? q36_vk_weight_get_unlocked(gate_source, weight_bytes) : NULL;
        up_bank = gate_bank ? q36_vk_weight_get_unlocked(up_source, weight_bytes) : NULL;
        if (up_bank && gate->has_scales) gate_scales = q36_vk_weight_get_unlocked(gate_scales_source, scale_bytes);
        if (up_bank && (!gate->has_scales || gate_scales) && up->has_scales) up_scales = q36_vk_weight_get_unlocked(up_scales_source, scale_bytes);
    }
    if (tables && up_bank && (!gate->has_scales || gate_scales) && (!up->has_scales || up_scales)) {
        const q36_gpu_tensor *bindings[8] = {
            gate_bank,
            up_bank,
            qx,
            iq4 ? selected : tiles,
            gate->has_scales ? gate_scales : gate_bank,
            up->has_scales ? up_scales : up_bank,
            out,
            tables,
        };
        ok = q36_vk_run_unlocked(iq4 ? "moe_iq4_gate_up" : "moe_iq2_gate_up",
                                 iq4 ? &q36_vk.moe_gate_up_iq4_xs : &q36_vk.moe_gate_up,
                                 bindings, &push, sizeof(push),
                                 (mid_dim + 7u) / 8u, tile_count, 1);
    }
    pthread_mutex_unlock(&q36_vk_mu);
    q36_gpu_tensor_free(tiles);
    return ok;
}

/* Routed expert FFN, the routed half of q36_forward_ffn() including all
 * .scale applications, batched over n_tok rows of x with per-token expert
 * selections.  The fast IQ2_XXS path fuses gate/up/SwiGLU into one dispatch;
 * sparse resident IQ4_XS routes do the same with exact Q8_K dots. */
int q36_gpu_moe_ffn_q8_tensor(q36_gpu_tensor *out,
                              const void *model_map,
                              uint64_t model_size,
                              const q36_gpu_moe_weight *gate,
                              const q36_gpu_moe_weight *up,
                              const q36_gpu_moe_weight *down,
                              const q36_gpu_tensor *selected,
                              const q36_gpu_tensor *weights,
                              uint32_t layer,
                              uint32_t n_used,
                              const q36_gpu_tensor *qx,
                              uint32_t n_tok,
                              uint32_t in_dim,
                              uint32_t mid_dim,
                              uint32_t out_dim,
                              uint32_t n_expert) {
    uint64_t mid_bytes = (uint64_t)n_used * mid_dim * sizeof(float);
    uint64_t down_bytes = (uint64_t)n_used * out_dim * sizeof(float);
    q36_gpu_tensor *gate8 = NULL;
    q36_gpu_tensor *up8 = NULL;
    q36_gpu_tensor *mid8 = NULL;
    q36_gpu_tensor *qmid = NULL;
    q36_gpu_tensor *down8 = NULL;
    uint32_t stream_slot_map[256];
    const uint32_t *stream_slots = NULL;
    bool resident_bank = q36_vk_stream.enabled && layer < q36_vk_stream.full_layers;
    int ok = 0;

    if (!gate || !up || !down || !qx || n_used == 0 || n_expert == 0 || n_tok == 0) return 0;
    if (in_dim == 0 || (in_dim % Q36_VK_QK_K) != 0 ||
        mid_dim == 0 || (mid_dim % Q36_VK_QK_K) != 0 || out_dim == 0) {
        return 0;
    }
    if (!q36_gpu_tensor_range_ok(out, 0, (uint64_t)n_tok * out_dim * sizeof(float)) ||
        !q36_gpu_tensor_range_ok(qx, 0, (uint64_t)n_tok * (in_dim / Q36_VK_QK_K) * sizeof(q36_vk_block_q8_K)) ||
        !q36_gpu_tensor_range_ok(selected, 0, (uint64_t)n_tok * n_used * sizeof(uint32_t)) ||
        !q36_gpu_tensor_range_ok(weights, 0, (uint64_t)n_tok * n_used * sizeof(float))) {
        return 0;
    }

    if (q36_vk_stream.enabled && !resident_bank && n_expert <= 256) {
        uint64_t gate_block = q36_vk_iq_block_bytes(gate->type);
        uint64_t up_block = q36_vk_iq_block_bytes(up->type);
        uint64_t down_block = q36_vk_iq_block_bytes(down->type);
        uint64_t gate_row = gate_block * (in_dim / Q36_VK_QK_K);
        uint64_t up_row = up_block * (in_dim / Q36_VK_QK_K);
        uint64_t down_row = down_block * (mid_dim / Q36_VK_QK_K);
        const uint32_t *selected_host = q36_vk_tensor_contents_labeled((q36_gpu_tensor *)selected,
                                                                       "submit_wait_moe_stream_selected");
        q36_gpu_stream_expert_table table;
        memset(&table, 0, sizeof(table));
        table.model_map = model_map;
        table.model_size = model_size;
        table.layer = layer;
        table.n_total_expert = n_expert;
        table.gate_offset = gate->offset;
        table.up_offset = up->offset;
        table.down_offset = down->offset;
        table.gate_scales_offset = gate->scales_offset;
        table.up_scales_offset = up->scales_offset;
        table.down_scales_offset = down->scales_offset;
        table.gate_type = gate->type;
        table.up_type = up->type;
        table.down_type = down->type;
        table.has_gate_scales = gate->has_scales;
        table.has_up_scales = up->has_scales;
        table.has_down_scales = down->has_scales;
        if (gate_block && up_block && down_block && selected_host &&
            !q36_u64_mul_ok(gate_row, mid_dim, &table.gate_expert_bytes)) {
            selected_host = NULL;
        }
        if (selected_host && !q36_u64_mul_ok(up_row, mid_dim, &table.up_expert_bytes)) selected_host = NULL;
        if (selected_host && !q36_u64_mul_ok(down_row, out_dim, &table.down_expert_bytes)) selected_host = NULL;
        if (selected_host && q36_gpu_stream_cache_slots(&table,
                                                             selected_host,
                                                             (uint64_t)n_tok * n_used,
                                                             stream_slot_map)) {
            stream_slots = stream_slot_map;
        }
    }

    mid8 = q36_gpu_tensor_alloc_scratch(mid_bytes * n_tok);
    down8 = q36_gpu_tensor_alloc_scratch(down_bytes * n_tok);
    ok = qx && mid8 && down8 &&
          q36_vk_moe_gate_up_swiglu(mid8, model_map, model_size, gate, up,
                                         selected, qx, stream_slots, resident_bank,
                                         n_used, n_tok, in_dim, mid_dim, n_expert);
    if (!ok && mid8 && down8) {
        gate8 = q36_gpu_tensor_alloc_scratch(mid_bytes * n_tok);
        up8 = q36_gpu_tensor_alloc_scratch(mid_bytes * n_tok);
        ok = gate8 && up8 &&
             q36_vk_moe_matvec(gate8, model_map, model_size, gate, qx, false, false,
                                stream_slots ? Q36_VK_STREAM_PART_GATE : Q36_VK_STREAM_PART_NONE,
                                stream_slots, resident_bank,
                                selected, n_used, n_tok, in_dim, mid_dim, n_expert) &&
             q36_vk_moe_matvec(up8, model_map, model_size, up, qx, false, true,
                                stream_slots ? Q36_VK_STREAM_PART_UP : Q36_VK_STREAM_PART_NONE,
                                stream_slots, resident_bank,
                                selected, n_used, n_tok, in_dim, mid_dim, n_expert) &&
             q36_gpu_swiglu_tensor(mid8, gate8, up8, n_tok * n_used * mid_dim, 0.0f, 1.0f);
    }
    if (ok) {
        qmid = q36_vk_quantize_q8_k_alloc_tensor(mid8, mid_dim, (uint64_t)n_tok * n_used);
        ok = qmid &&
               q36_vk_moe_matvec(down8, model_map, model_size, down, qmid, true,
                                  down->type == Q36_VK_TENSOR_Q2_K,
                                  stream_slots ? Q36_VK_STREAM_PART_DOWN : Q36_VK_STREAM_PART_NONE,
                                  stream_slots, resident_bank,
                                  selected, n_used, n_tok, mid_dim, out_dim, n_expert);
    }
    if (ok) {
        struct {
            uint32_t n;
            uint32_t n_used;
        } push = { out_dim, n_used };
        const q36_gpu_tensor *bindings[3] = { down8, weights, out };
        pthread_mutex_lock(&q36_vk_mu);
        ok = q36_vk_run_unlocked("moe_reduce", &q36_vk.moe_reduce, bindings, &push, sizeof(push),
                                 (out_dim + 255u) / 256u, n_tok, 1);
        pthread_mutex_unlock(&q36_vk_mu);
    }

    q36_gpu_tensor_free(down8);
    q36_gpu_tensor_free(qmid);
    q36_gpu_tensor_free(mid8);
    q36_gpu_tensor_free(up8);
    q36_gpu_tensor_free(gate8);
    return ok;
}

/* Whole routed FFN against f32 activations for decode and prefill chunks:
 * GPU tile schedule, fused IQ2_XXS gate/up/SwiGLU, Q2_K down, weighted
 * reduce. No q8_K stage anywhere, no host read of the selection. */
int q36_gpu_moe_ffn_f32_tensor(q36_gpu_tensor *out,
                                      const void *model_map,
                                      uint64_t model_size,
                                      const q36_gpu_moe_weight *gate,
                                      const q36_gpu_moe_weight *up,
                                      const q36_gpu_moe_weight *down,
                                      const q36_gpu_tensor *selected,
                                      const q36_gpu_tensor *weights,
                                      uint32_t layer,
                                      uint32_t n_used,
                                      const q36_gpu_tensor *x,
                                      uint32_t n_tok,
                                      uint32_t in_dim,
                                      uint32_t mid_dim,
                                      uint32_t out_dim,
                                      uint32_t n_expert) {
    bool q4k = gate->type == Q36_VK_TENSOR_Q4_K && up->type == Q36_VK_TENSOR_Q4_K &&
               down->type == Q36_VK_TENSOR_Q4_K;
    bool down_q4k = down->type == Q36_VK_TENSOR_Q4_K;
    uint64_t gu_stride = (uint64_t)(in_dim / Q36_VK_QK_K) * (q4k ? 144u : 66u) * mid_dim;
    uint64_t down_stride = (uint64_t)(mid_dim / Q36_VK_QK_K) * (down_q4k ? 144u : 84u) * out_dim;
    uint64_t scale_bytes = (uint64_t)n_expert * sizeof(float);
    uint64_t n_slot = (uint64_t)n_tok * n_used;
    q36_gpu_tensor *tiles = NULL;
    q36_gpu_tensor *sel_slots = NULL;
    q36_gpu_tensor *mid8 = NULL;
    q36_gpu_tensor *down8 = NULL;
    const uint32_t *selected_host = NULL;
    q36_gpu_stream_expert_table stream_table = {0};
    uint32_t selected_unique[256];
    uint32_t unique = 0;
    uint32_t stream_cap = 0;
    bool overflow = false;
    bool streamed = q36_vk_stream.enabled && layer >= q36_vk_stream.full_layers;
    int ok = 0;

    if (!q36_vk.have_storage16 || !q36_vk_have_subgroups(false) ||
        n_tok == 0 || n_used == 0 || n_used > 8u || n_slot > 16384u) return 0;
    if (!q36_vk_env_default_on("Q36_VK_MOE_F32B")) return 0;
    if (!streamed && !q36_vk_moe_bank_cache) return 0;
    if (!q4k &&
        (gate->type != Q36_VK_TENSOR_IQ2_XXS || up->type != Q36_VK_TENSOR_IQ2_XXS ||
         (down->type != Q36_VK_TENSOR_Q2_K && !down_q4k))) return 0;
    if (down_q4k && !q4k && (n_tok != 1u || streamed || !q36_vk_use_moe_down_sum_decode())) return 0;
    /* Q4_K rides the same identity-schedule decode kernels; batches and
     * streaming keep the q8_K fallback. */
    if (q4k && (streamed || n_tok != 1u || !q36_vk_use_moe_down_sum_decode() ||
                !q36_vk_env_default_on("Q36_VK_MOE_Q4K_F32B"))) return 0;
    if (in_dim == 0 || (in_dim % Q36_VK_QK_K) != 0 || (in_dim % 4u) != 0 ||
        mid_dim == 0 || (mid_dim % Q36_VK_QK_K) != 0 || out_dim == 0) return 0;
    if (gu_stride * n_expert > UINT32_MAX || down_stride * n_expert > UINT32_MAX) return 0;

    const unsigned char *gate_src = q36_gpu_weight_bytes(model_map, model_size, gate->offset, gu_stride * n_expert);
    const unsigned char *up_src = q36_gpu_weight_bytes(model_map, model_size, up->offset, gu_stride * n_expert);
    const unsigned char *down_src = q36_gpu_weight_bytes(model_map, model_size, down->offset, down_stride * n_expert);
    if (!gate_src || !up_src || !down_src) return 0;
    const unsigned char *gate_sc = gate->has_scales ? q36_gpu_weight_bytes(model_map, model_size, gate->scales_offset, scale_bytes) : NULL;
    const unsigned char *up_sc = up->has_scales ? q36_gpu_weight_bytes(model_map, model_size, up->scales_offset, scale_bytes) : NULL;
    const unsigned char *down_sc = down->has_scales ? q36_gpu_weight_bytes(model_map, model_size, down->scales_offset, scale_bytes) : NULL;
    if ((gate->has_scales && !gate_sc) || (up->has_scales && !up_sc) || (down->has_scales && !down_sc)) return 0;
    if (!q36_gpu_tensor_range_ok(out, 0, (uint64_t)n_tok * out_dim * sizeof(float)) ||
        !q36_gpu_tensor_range_ok(x, 0, (uint64_t)n_tok * in_dim * sizeof(float)) ||
        !q36_gpu_tensor_range_ok(selected, 0, n_slot * sizeof(uint32_t)) ||
        !q36_gpu_tensor_range_ok(weights, 0, n_slot * sizeof(float))) {
        return 0;
    }

    /* SSD streaming: the selected experts stream into the cache and the
     * tile schedule carries cache slot ids, so the same fused kernels read
     * the stream buffers at slot * stride — identical bytes, identical
     * math, no q8_K staging.  The selection read is a host sync, but the
     * cache prepare needs it on the host anyway. */
    uint32_t stream_slot_map[256];
    if (streamed) {
        if (n_expert > 256u) return 0;
        selected_host = q36_vk_tensor_contents_labeled((q36_gpu_tensor *)selected,
                                                       "submit_wait_moe_stream_selected");
        if (!selected_host) return 0;
        stream_table.model_map = model_map;
        stream_table.model_size = model_size;
        stream_table.layer = layer;
        stream_table.n_total_expert = n_expert;
        stream_table.gate_offset = gate->offset;
        stream_table.up_offset = up->offset;
        stream_table.down_offset = down->offset;
        stream_table.gate_scales_offset = gate->scales_offset;
        stream_table.up_scales_offset = up->scales_offset;
        stream_table.down_scales_offset = down->scales_offset;
        stream_table.gate_type = gate->type;
        stream_table.up_type = up->type;
        stream_table.down_type = down->type;
        stream_table.has_gate_scales = gate->has_scales;
        stream_table.has_up_scales = up->has_scales;
        stream_table.has_down_scales = down->has_scales;
        stream_table.gate_expert_bytes = gu_stride;
        stream_table.up_expert_bytes = gu_stride;
        stream_table.down_expert_bytes = down_stride;
        stream_cap = q36_vk_stream_cache_cap(&stream_table);
        if (stream_cap == 0) return 0;
        bool seen[256] = {0};
        for (uint64_t i = 0; i < n_slot; i++) {
            uint32_t expert = selected_host[i];
            if (expert >= n_expert) return 0;
            if (!seen[expert]) {
                seen[expert] = true;
                selected_unique[unique++] = expert;
            }
        }
        overflow = unique > stream_cap;
        if (overflow) q36_vk_stream_note_routes(&stream_table, selected_host, n_slot);
        if (!overflow && !q36_gpu_stream_cache_slots(
                &stream_table, selected_host, n_slot, stream_slot_map)) return 0;
        /* The kernels compute weight offsets in 32-bit halfword units, so
         * the whole slot arena must stay indexable. */
        if (gu_stride * q36_vk_stream.cap > (uint64_t)UINT32_MAX * 2u ||
            down_stride * q36_vk_stream.cap > (uint64_t)UINT32_MAX * 2u) return 0;
        if (!overflow && n_tok == 1u) {
            /* Decode identity schedule with slot ids instead of expert ids. */
            uint32_t mapped[8];
            for (uint32_t i = 0; i < (uint32_t)n_slot; i++) mapped[i] = stream_slot_map[selected_host[i]];
            sel_slots = q36_gpu_tensor_alloc(n_slot * sizeof(uint32_t));
            if (!sel_slots || !q36_gpu_tensor_write(sel_slots, 0, mapped, n_slot * sizeof(uint32_t))) goto done;
        }
    }

    /* Decode: one distinct expert per slot, so the selection itself is the
     * schedule and the tile build dispatch is skipped. */
    bool identity = (n_tok == 1u || (q36_vk_micro_batch && n_tok <= 8u && !streamed)) && !overflow;
    bool decode = identity && q36_vk_use_moe_down_sum_decode();
    bool down_rows = decode && q36_vk.bc250 && !streamed && !down_q4k &&
                     mid_dim == 512u && n_used == 8u && out_dim % 2u == 0u;
    bool down_sum_decode = decode && !down_rows;
    /* Prefill batches route to the register-tiled GEMM kernels: wider
     * expert token tiles amortize the dequant and weight reads that bound
     * the matvec path. Small batches (chunk tails, MTP verify windows)
     * keep the matvec kernels, whose per-slot arithmetic order matches
     * decode bit for bit; the GEMM's k order is fixed but differs from
     * decode, which the relaxed warm==cold session gate absorbs. */
    bool gemm = !identity && !q36_vk_micro_batch &&
                n_tok >= q36_vk_moe_gemm_min() &&
                q36_vk_env_default_on("Q36_VK_MOE_GEMM");
    uint32_t gemm_rows = q36_vk.bc250 ? 128u : 64u;
    uint32_t pair_tile = gemm ? Q36_VK_MOE_GEMM_TILE : Q36_VK_MOE_PAIR_TILE;
    uint32_t tile_count = (uint32_t)n_slot;
    if (!identity && !overflow) {
        tiles = q36_vk_moe_tiles_gpu(selected, (uint32_t)n_slot, n_expert,
                                     streamed ? stream_slot_map : NULL, pair_tile);
        if (!tiles) goto done;
        tile_count = q36_vk_moe_tile_bound((uint32_t)n_slot, n_expert, pair_tile);
    }
    mid8 = q36_gpu_tensor_alloc_scratch(n_slot * mid_dim * sizeof(float));
    if (!down_sum_decode) down8 = q36_gpu_tensor_alloc_scratch(n_slot * out_dim * sizeof(float));
    if (!mid8 || (!down_sum_decode && !down8)) goto done;

    uint32_t wave = 0;
    ok = 1;
    /* Overflow runs the original full-batch expert tiles in cache-sized
     * waves and reduces once. Pair arithmetic is unchanged, while a small
     * resident cache never selects the Q8 fallback. */
    do {
        q36_gpu_tensor *wave_tiles = tiles;
        uint32_t wave_tile_count = tile_count;
        uint32_t wave_experts = unique - wave;
        if (overflow) {
            if (wave_experts > stream_cap) wave_experts = stream_cap;
            if (!q36_gpu_stream_cache_slots(&stream_table,
                                                  selected_unique + wave,
                                                  wave_experts,
                                                  stream_slot_map)) {
                ok = 0;
                break;
            }
            wave_tiles = q36_vk_moe_build_tiles_ex(selected_host, n_slot,
                                                    n_expert, stream_slot_map,
                                                    pair_tile, true,
                                                    &wave_tile_count);
            if (!wave_tiles || wave_tile_count == 0) {
                q36_gpu_tensor_free(wave_tiles);
                ok = 0;
                break;
            }
        }

        pthread_mutex_lock(&q36_vk_mu);
        q36_gpu_tensor *tables = q36_vk_iq_tables_unlocked();
        q36_gpu_tensor *gate_bank, *up_bank, *down_bank;
        q36_gpu_tensor *gate_scales, *up_scales, *down_scales;
        if (streamed) {
            gate_bank = q36_vk_stream.gate;
            up_bank = q36_vk_stream.up;
            down_bank = q36_vk_stream.down;
            gate_scales = gate->has_scales ? q36_vk_stream.gate_scales : NULL;
            up_scales = up->has_scales ? q36_vk_stream.up_scales : NULL;
            down_scales = down->has_scales ? q36_vk_stream.down_scales : NULL;
            ok = tables && gate_bank && up_bank && down_bank;
        } else {
            gate_bank = tables ? q36_vk_weight_get_unlocked(gate_src, gu_stride * n_expert) : NULL;
            up_bank = gate_bank ? q36_vk_weight_get_unlocked(up_src, gu_stride * n_expert) : NULL;
            down_bank = up_bank ? q36_vk_weight_get_unlocked(down_src, down_stride * n_expert) : NULL;
            gate_scales = gate_sc && down_bank ? q36_vk_weight_get_unlocked(gate_sc, scale_bytes) : NULL;
            up_scales = up_sc && down_bank ? q36_vk_weight_get_unlocked(up_sc, scale_bytes) : NULL;
            down_scales = down_sc && down_bank ? q36_vk_weight_get_unlocked(down_sc, scale_bytes) : NULL;
            ok = tables && down_bank;
        }
        ok = ok &&
             (!gate->has_scales || gate_scales) && (!up->has_scales || up_scales) && (!down->has_scales || down_scales);
        if (ok) {
            struct {
                uint32_t mid_dim;
                uint32_t blocks;
                uint32_t n_used;
                uint32_t has_gate_scales;
                uint32_t has_up_scales;
                uint32_t identity;
            } gpush = { mid_dim, in_dim / Q36_VK_QK_K, n_used,
                        gate->has_scales ? 1u : 0u, up->has_scales ? 1u : 0u,
                        identity ? 1u : 0u };
            const q36_gpu_tensor *gb[8] = {
                gate_bank, up_bank, x, identity ? (sel_slots ? sel_slots : selected) : wave_tiles,
                gate_scales ? gate_scales : gate_bank,
                up_scales ? up_scales : up_bank,
                mid8, tables,
            };
            if (q4k) {
                const q36_gpu_tensor *qgb[7] = {
                    gate_bank, up_bank, x, sel_slots ? sel_slots : selected,
                    gate_scales ? gate_scales : gate_bank,
                    up_scales ? up_scales : up_bank,
                    mid8,
                };
                ok = q36_vk_run_unlocked("moe_q4k_gate_up", &q36_vk.moe_gate_up_q4k_f32b, qgb, &gpush, sizeof(gpush),
                                         mid_dim, wave_tile_count, 1);
            } else {
                ok = gemm ? q36_vk_run_unlocked("moe_iq2_gate_up_gemm", &q36_vk.moe_gate_up_gemm, gb, &gpush, sizeof(gpush),
                                                (mid_dim + gemm_rows - 1u) / gemm_rows, wave_tile_count, 1)
                          : q36_vk_run_unlocked(identity ? "moe_iq2_gate_up_decode" : "moe_iq2_gate_up",
                                                identity ? &q36_vk.moe_gate_up_decode : &q36_vk.moe_gate_up_f32b,
                                                gb, &gpush, sizeof(gpush), mid_dim, wave_tile_count, 1);
            }
        }
        if (ok) {
            struct {
                uint32_t out_dim;
                uint32_t in_dim;
                uint32_t blocks;
                uint32_t n_used;
                uint32_t has_scales;
                uint32_t identity;
            } dpush = { out_dim, mid_dim, mid_dim / Q36_VK_QK_K, n_used, down->has_scales ? 1u : 0u,
                        identity ? 1u : 0u };
            const q36_gpu_tensor *schedule = identity ? (sel_slots ? sel_slots : selected) : wave_tiles;
            if (down_sum_decode) {
                const q36_gpu_tensor *db[6] = {
                    down_bank, mid8, schedule,
                    down_scales ? down_scales : down_bank,
                    weights, out,
                };
                ok = q36_vk_run_unlocked(down_q4k ? "moe_q4k_down_sum_decode" : "moe_q2k_down_sum_decode",
                                         down_q4k ? &q36_vk.moe_down_q4k_sum_decode : &q36_vk.moe_down_q2k_sum_decode,
                                         db, &dpush, sizeof(dpush),
                                         out_dim, n_tok, 1);
            } else {
                const q36_gpu_tensor *db[5] = {
                    down_bank, mid8, schedule,
                    down_scales ? down_scales : down_bank,
                    down8,
                };
                if (down_rows) {
                    ok = q36_vk_run_unlocked("moe_q2k_down_decode_rows", &q36_vk.moe_down_q2k_decode_rows,
                                             db, &dpush, sizeof(dpush), out_dim / 2u, wave_tile_count, 1);
                } else if (gemm) {
                    ok = q36_vk_run_unlocked("moe_q2k_down_gemm", &q36_vk.moe_down_gemm,
                                             db, &dpush, sizeof(dpush), (out_dim + gemm_rows - 1u) / gemm_rows,
                                             wave_tile_count, 1);
                } else {
                    ok = q36_vk_run_unlocked("moe_q2k_down", &q36_vk.moe_down_q2k_f32b,
                                             db, &dpush, sizeof(dpush), out_dim, wave_tile_count, 1);
                }
            }
        }
        pthread_mutex_unlock(&q36_vk_mu);
        if (overflow) q36_gpu_tensor_free(wave_tiles);
        wave += wave_experts;
    } while (ok && overflow && wave < unique);

    if (ok && !down_sum_decode) {
        struct {
            uint32_t n;
            uint32_t n_used;
        } rpush = { out_dim, n_used };
        const q36_gpu_tensor *rb[3] = { down8, weights, out };
        pthread_mutex_lock(&q36_vk_mu);
        ok = q36_vk_run_unlocked("moe_reduce", &q36_vk.moe_reduce, rb, &rpush, sizeof(rpush),
                                 (out_dim + 255u) / 256u, n_tok, 1);
        pthread_mutex_unlock(&q36_vk_mu);
    }

done:
    q36_gpu_tensor_free(down8);
    q36_gpu_tensor_free(mid8);
    q36_gpu_tensor_free(tiles);
    q36_gpu_tensor_free(sel_slots);
    return ok;
}

int q36_gpu_moe_ffn_tensor(q36_gpu_tensor *out,
                           const void *model_map,
                           uint64_t model_size,
                           const q36_gpu_moe_weight *gate,
                           const q36_gpu_moe_weight *up,
                           const q36_gpu_moe_weight *down,
                           const q36_gpu_tensor *selected,
                           const q36_gpu_tensor *weights,
                           uint32_t layer,
                           uint32_t n_used,
                           const q36_gpu_tensor *x,
                           uint32_t n_tok,
                           uint32_t in_dim,
                           uint32_t mid_dim,
                           uint32_t out_dim,
                           uint32_t n_expert) {
    q36_gpu_tensor *qx = q36_vk_quantize_q8_k_alloc_tensor(x, in_dim, n_tok);
    if (!qx) return 0;
    int ok = q36_gpu_moe_ffn_q8_tensor(out, model_map, model_size,
                                       gate, up, down,
                                       selected, weights, layer, n_used,
                                       qx, n_tok, in_dim, mid_dim, out_dim, n_expert);
    q36_gpu_tensor_free(qx);
    return ok;
}
