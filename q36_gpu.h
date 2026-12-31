#ifndef Q36_GPU_H
#define Q36_GPU_H

#include <stdbool.h>
#include <stdint.h>

/* =========================================================================
 * GPU Tensor and Command Lifetime.
 * =========================================================================
 *
 * Opaque device tensor used by the Q36-specific GPU executor.
 *
 * The public GPU API is tensor-resident: activations, KV/SSM state, and
 * scratch buffers stay device-owned across the whole prefill/decode command
 * sequence.
 */
typedef struct q36_gpu_tensor q36_gpu_tensor;

int q36_gpu_init(void);
void q36_gpu_cleanup(void);

/* Bounded disk-backed matrix multiplication; activations stay on device. */
int q36_gpu_stream_matvec(q36_gpu_tensor *out, const q36_gpu_tensor *x,
    int fd, uint64_t offset, uint32_t type, uint32_t width,
    uint32_t rows, uint32_t row_bytes);
/* Optional prepared_q8 holds this same input in Q8_K form. Other paths
 * ignore it; it must remain unchanged until the matrix dispatches finish. */
int q36_gpu_cached_matvec(q36_gpu_tensor *out, const q36_gpu_tensor *x,
    const void *model_map, uint64_t model_size, uint64_t offset, uint64_t bytes,
    uint64_t row_offset, uint32_t type, uint32_t width, uint32_t rows, uint32_t row_bytes,
    const q36_gpu_tensor *prepared_q8);
/* Borrowed immutable cache entry; never free or write through this pointer. */
q36_gpu_tensor *q36_gpu_cached_tensor(const void *model_map, uint64_t model_size,
    uint64_t offset, uint64_t bytes);
/* Resident Flash Next experts, using the existing query/gate scratch buffers. */
int q36_gpu_qwen4_shared_q8(q36_gpu_tensor *out, q36_gpu_tensor *in, q36_gpu_tensor *packed,
    const void *map, uint64_t size, uint64_t gate, uint64_t up, uint32_t tokens);
bool q36_gpu_qwen4_experts_supported(uint32_t gate, uint32_t up, uint32_t down, uint32_t width);
int q36_gpu_qwen4_experts(q36_gpu_tensor *const tensors[7], const void *model_map,
    uint64_t model_size, const uint64_t offsets[3], const uint64_t bytes[3],
    const uint32_t types[3], uint32_t tokens, uint32_t width);
int q36_gpu_cached_copy(q36_gpu_tensor *out, uint64_t out_offset,
    const void *model_map, uint64_t model_size, uint64_t offset, uint64_t bytes);
int q36_gpu_cache_model_range_from_fd(const void *model_map, uint64_t model_size,
    uint64_t offset, uint64_t bytes, int fd);
enum { Q36_GPU_FLASH, Q36_GPU_QWEN4, Q36_GPU_FLASH_F16 };
int q36_gpu_qwen4_op_rows(q36_gpu_tensor *const tensors[6],
    const uint32_t params[8], uint32_t groups, uint32_t rows, unsigned variant);
enum {
    Q36_GPU_MATMUL_QWEN4 = 1u,
    Q36_GPU_MATMUL_WIDE_Q8 = 2u,
    Q36_GPU_MATMUL_HC_RESIDUAL = 4u,
    Q36_GPU_MATMUL_VERIFY_HC = 8u,
};
int q36_gpu_cached_matmul(q36_gpu_tensor *out, const q36_gpu_tensor *x,
    const void *model_map, uint64_t model_size, uint64_t offset, uint64_t bytes,
    uint64_t row_offset, uint32_t type, uint32_t width, uint32_t rows,
    uint32_t row_bytes, uint32_t tokens, uint32_t out_stride, const q36_gpu_tensor *prepared_q8, uint32_t mode);
/* LoRA halves for one projection: weights holds F16 A, then B. Strides and
 * lo_first count floats; lo keeps rank values per token. */
int q36_gpu_qwen4_lora_down(q36_gpu_tensor *lo, uint32_t lo_first, const q36_gpu_tensor *x,
    const q36_gpu_tensor *weights, uint32_t width, uint32_t rank, uint32_t tokens, uint32_t in_stride);
int q36_gpu_qwen4_lora_up(q36_gpu_tensor *out, const q36_gpu_tensor *lo, uint32_t lo_first,
    const q36_gpu_tensor *weights, uint32_t width, uint32_t rows, uint32_t rank,
    uint32_t tokens, uint32_t out_stride, float scale);
/* Store B*(lo) without adding, then the loop bridge's vector steps:
 * 0 copies, 1 normalizes, 2 builds a pass input, 3 mixes in the last pass. */
int q36_gpu_qwen4_loop_up(q36_gpu_tensor *out, const q36_gpu_tensor *lo,
    const q36_gpu_tensor *weights, uint32_t width, uint32_t rows, uint32_t rank,
    uint32_t tokens, uint32_t out_stride);
int q36_gpu_qwen4_loop(uint32_t mode, const q36_gpu_tensor *const t[5], const uint32_t gate[2],
    const uint32_t stride[4], uint32_t width, uint32_t tokens);
int q36_gpu_muse_op(q36_gpu_tensor *out, q36_gpu_tensor *q,
    q36_gpu_tensor *k, q36_gpu_tensor *v, q36_gpu_tensor *gate,
    const uint32_t params[8], uint32_t gx, uint32_t gy, uint32_t gz);
int q36_gpu_dspark_supported(void);
enum {
    NC_EXPAND=1,NC_READ,NC_WRITE,NC_CONVOLVE,NC_L2,NC_DELTA,NC_GATE,NC_NORM,
    NC_PACK,NC_ROUND,NC_INDEX,NC_SELECT,NC_SCORE,NC_SOFTMAX,NC_VALUE,NC_ACT,NC_ADD,
    NC_Q8,NC_SUM,NC_ROUTE,NC_MXFP4,NC_CONVOLVE4,NC_DELTA2,NC_INDEX2,NC_INDEX4,NC_INDEX8,NC_VALUE4,NC_OPS
};
int q36_gpu_nc_op(unsigned op,unsigned gx,unsigned gy,unsigned n,float weight,
                  q36_gpu_tensor *a,q36_gpu_tensor *b,q36_gpu_tensor *c,
                  q36_gpu_tensor *d,q36_gpu_tensor *e);
enum { NC_GROUP=6,NC_STREAM_GROUP=7 };
typedef struct {
    unsigned n,first,group;
    q36_gpu_tensor *latent[10],*act[10],*out[10];
} q36_gpu_nc_batch;
bool q36_gpu_nc_grouped(void);
int q36_gpu_nc_expert(q36_gpu_tensor *out,q36_gpu_tensor *q8,q36_gpu_tensor *bank,
                       uint64_t offset,unsigned type,unsigned width,unsigned rows,
                       q36_gpu_tensor *routes,unsigned tokens,const q36_gpu_nc_batch *batch);
void q36_gpu_nc_cache_stats(unsigned used,unsigned size,uint64_t hits,uint64_t misses,
                            uint64_t loads,uint64_t evictions);
bool q36_gpu_nc_packed(void);
int q36_gpu_nc_latent_q8(q36_gpu_tensor *out,q36_gpu_tensor *x,unsigned n,unsigned stride);
int q36_gpu_nc_act_q8(q36_gpu_tensor *out,q36_gpu_tensor *x,unsigned width,const q36_gpu_nc_batch *batch);
q36_gpu_tensor *q36_gpu_nc_panel(q36_gpu_tensor *out,q36_gpu_tensor *x,unsigned width,unsigned tokens);
int q36_gpu_nc_k(q36_gpu_tensor *out,q36_gpu_tensor *x,q36_gpu_tensor *weight,
                 unsigned type,unsigned width,unsigned rows,unsigned tokens,unsigned out_stride);
int q36_gpu_submit(void);
int q36_gpu_dflash_op(q36_gpu_tensor *out, const q36_gpu_tensor *b,
    const q36_gpu_tensor *c, const q36_gpu_tensor *d, const uint32_t params[8],
    unsigned gx, unsigned gy, unsigned gz);
int q36_gpu_plan_extra_weights(const uint64_t *sizes, unsigned count);
int q36_gpu_dspark_op(unsigned op, q36_gpu_tensor *out, const q36_gpu_tensor *b,
    const q36_gpu_tensor *c, const q36_gpu_tensor *d, unsigned n, unsigned k,
    unsigned pos, unsigned cap, unsigned window, unsigned nt, unsigned gx, unsigned gy, unsigned gz);
int q36_gpu_inkling_draft_vocab(q36_gpu_tensor *out,const q36_gpu_tensor *x,
        const q36_gpu_tensor *weights,const q36_gpu_tensor *ids,
        unsigned type,unsigned width,unsigned stride,unsigned rows,unsigned tokens);
int q36_gpu_inkling_verify_matmul(q36_gpu_tensor *out, const q36_gpu_tensor *x,
    const q36_gpu_tensor *w, unsigned type, unsigned width, unsigned rows, unsigned tokens);
int q36_gpu_inkling_packed(void);
bool q36_gpu_inkling_int16(void);
bool q36_gpu_inkling_situ_i16(void);
uint64_t q36_gpu_inkling_f32_weight_bytes(const void *data, uint64_t bytes);
enum { Q36_GPU_INK_LOCAL = 9, Q36_GPU_INK_FORMATS };
int q36_gpu_inkling_tiled(unsigned kv_format);
bool q36_gpu_inkling_flash_supported(unsigned kv_format);
int q36_gpu_inkling_cache(const void *map,uint64_t size,uint64_t offset,uint64_t bytes,
    unsigned type,unsigned width);
int q36_gpu_inkling_op(q36_gpu_tensor *const tensors[6], const uint32_t params[8], unsigned kv_format);
int q36_gpu_inkling_matvec(q36_gpu_tensor *out, const q36_gpu_tensor *x,
    q36_gpu_tensor *weights, q36_gpu_tensor *routes, uint32_t type, uint32_t width,
    uint32_t rows, uint32_t stride, uint32_t mode, uint32_t tokens, bool verify, bool exact_k);
enum { Q36_GPU_QWEN4_BATCH_DEFAULT = 128, Q36_GPU_QWEN4_BATCH_MAX = 512 };
enum { Q36_GPU_QWEN4_KV_ALIGNED = 1024 };
int q36_gpu_qwen4_native(void);
int q36_gpu_qwen4_k_shape(unsigned type,unsigned width);
bool q36_gpu_qwen4_q8_pack_supported(unsigned width);
uint32_t q36_gpu_submit_limit(uint32_t count);
int q36_gpu_qwen4_nvfp4(q36_gpu_tensor *kc, q36_gpu_tensor *vc,
        const q36_gpu_tensor *k, const q36_gpu_tensor *v, uint32_t pos, uint32_t cap,
        uint32_t n, uint32_t stride);
int q36_gpu_qwen4_kv_store(q36_gpu_tensor *kc, q36_gpu_tensor *vc,
        const q36_gpu_tensor *k, const q36_gpu_tensor *v, uint32_t pos, uint32_t cap,
        uint32_t kt, uint32_t vt, uint32_t n, uint32_t src_stride, bool aligned, bool qwen4);
bool q36_gpu_muse_aligned(void);
enum { Q36_GPU_MUSE_AFFINE = 4, Q36_GPU_MUSE_F16_WINDOW = 8 };
static inline uint64_t q36_muse_global_bytes(uint32_t rows) {
    return 160ull*rows;
}
int q36_gpu_muse_q4_1_store(q36_gpu_tensor *kc, q36_gpu_tensor *vc,
        const q36_gpu_tensor *k, const q36_gpu_tensor *v,
        const q36_gpu_tensor *q, uint32_t pos, uint32_t n);
int q36_gpu_muse_kv_store(q36_gpu_tensor *kc,q36_gpu_tensor *vc,
        const q36_gpu_tensor *k,const q36_gpu_tensor *v,uint32_t pos,uint32_t n,
        uint32_t cap,uint32_t width,uint32_t kt,uint32_t vt,bool aligned);
int q36_gpu_qwen4_delta(q36_gpu_tensor *const tensors[6], uint32_t heads, uint32_t tokens);
int q36_gpu_qwen4_delta_verify(q36_gpu_tensor *const tensors[6], q36_gpu_tensor *candidate);
int q36_gpu_qwen4_hc_up(q36_gpu_tensor *out,q36_gpu_tensor *inject,
    const q36_gpu_tensor *normalized,const q36_gpu_tensor *low,q36_gpu_tensor *packed,
    const void *map,uint64_t size,uint64_t up,uint32_t type,bool refine,uint32_t tokens);
int q36_gpu_qwen4_hc_batch_up(q36_gpu_tensor *out,const q36_gpu_tensor *x,
    const void *map,uint64_t size,uint64_t up,uint32_t tokens);
int q36_gpu_qwen4_hc_down(q36_gpu_tensor *out, q36_gpu_tensor *inject,
    const q36_gpu_tensor *x, const void *model_map, uint64_t model_size,
    uint64_t down_offset, uint64_t down_bytes, uint64_t inject_offset, uint64_t inject_bytes);
int q36_gpu_qwen4_quantize(q36_gpu_tensor *out, const q36_gpu_tensor *x, uint32_t width, uint32_t tokens);
int q36_gpu_qwen4_op(q36_gpu_tensor *const tensors[6],
    const uint32_t params[8], uint32_t groups);

/* Host-side row splitter for Vulkan parity ops. Each callback must preserve
 * the serial arithmetic order inside every row/token it handles. */
typedef void (*q36_gpu_parallel_fn)(void *ctx, uint64_t row0, uint64_t row1);
void q36_gpu_parallel_for_rows(uint64_t n_rows,
                               uint64_t min_parallel_rows,
                               q36_gpu_parallel_fn fn,
                               void *ctx);

/* Host fallbacks share the CPU core's arithmetic and compiler settings. */
void q36_gpu_host_rms_norm(float *dst, const float *src, const float *weight,
                            uint32_t n, float eps);
void q36_gpu_host_l2_norm(float *x, uint32_t n, float eps);
float q36_gpu_host_silu(float x);
float q36_gpu_host_softplus(float x);

q36_gpu_tensor *q36_gpu_tensor_alloc(uint64_t bytes);
/* Persistent storage whose rows are written before use. */
q36_gpu_tensor *q36_gpu_tensor_alloc_uninitialized(uint64_t bytes);
q36_gpu_tensor *q36_gpu_kv_alloc(uint64_t bytes, uint64_t limit);
bool q36_gpu_kv_paged(const q36_gpu_tensor *t);
bool q36_gpu_kv_extend(q36_gpu_tensor *t, uint64_t bytes);
void *q36_gpu_kv_span(q36_gpu_tensor *t, uint64_t off, uint64_t *len);
/* Output-only scratch. Contents are undefined until a GPU command writes it. */
q36_gpu_tensor *q36_gpu_tensor_alloc_scratch(uint64_t bytes);
q36_gpu_tensor *q36_gpu_tensor_view(const q36_gpu_tensor *base, uint64_t offset, uint64_t bytes);
void q36_gpu_tensor_free(q36_gpu_tensor *tensor);
uint64_t q36_gpu_tensor_bytes(const q36_gpu_tensor *tensor);
void *q36_gpu_tensor_contents(q36_gpu_tensor *tensor);
/* Same, but the flush this mapping may force shows up in the op profile
 * under `reason` instead of the generic submit_wait_tensor_contents. */
void *q36_gpu_tensor_contents_named(q36_gpu_tensor *tensor, const char *reason);
int q36_gpu_tensor_write(q36_gpu_tensor *tensor, uint64_t offset, const void *data, uint64_t bytes);
int q36_gpu_tensor_read(const q36_gpu_tensor *tensor, uint64_t offset, void *data, uint64_t bytes);
int q36_gpu_tensor_copy(q36_gpu_tensor *dst, uint64_t dst_offset,
                          const q36_gpu_tensor *src, uint64_t src_offset,
                          uint64_t bytes);
int q36_gpu_muse_vision_mm(q36_gpu_tensor *out, const q36_gpu_tensor *x,
                           const q36_gpu_tensor *weight, const uint32_t params[8]);
int q36_gpu_muse_vision_attn(q36_gpu_tensor *out, const q36_gpu_tensor *qkv,
                             unsigned w, unsigned h, unsigned mode);
int q36_gpu_vision_stream_init(uint64_t max_weight_bytes);
void q36_gpu_vision_stream_release(void);
int q36_gpu_vision_matmul_f16_disk(q36_gpu_tensor *out, int fd,
                                   uint64_t offset, uint64_t in_dim,
                                   uint64_t out_dim,
                                   const q36_gpu_tensor *x,
                                   uint64_t n_tok);
int q36_gpu_vision_attention(q36_gpu_tensor *out,
                             const q36_gpu_tensor *qkv,
                             uint32_t rows, uint32_t head_dim);

int q36_gpu_begin_commands(void);
int q36_gpu_flush_commands(void);
int q36_gpu_end_commands(void);
int q36_gpu_synchronize(void);

int q36_gpu_set_model_map(const void *model_map, uint64_t model_size);
int q36_gpu_set_model_fd(int fd);
int q36_gpu_set_model_map_range(const void *model_map, uint64_t model_size, uint64_t map_offset, uint64_t map_size);
int q36_gpu_set_model_map_spans(const void *model_map, uint64_t model_size, const uint64_t *offsets, const uint64_t *sizes, uint32_t count, uint64_t max_tensor_bytes);
int q36_gpu_finish_model_cache(void);
int q36_gpu_cache_model_range(const void *model_map, uint64_t model_size, uint64_t offset, uint64_t bytes, const char *label);
int q36_gpu_cache_q8_f16_range(const void *model_map, uint64_t model_size, uint64_t offset, uint64_t bytes, uint64_t in_dim, uint64_t out_dim, const char *label);
#ifdef Q36_METAL
int q36_gpu_prepare_q5_k_output_cache(const void *model_map,
                                      uint64_t model_size,
                                      uint64_t weight_offset,
                                      uint64_t in_dim,
                                      uint64_t out_dim);
#endif
void q36_gpu_set_dense_model(bool dense);
void q36_gpu_set_dense_prefill_exact(bool enabled);
void q36_gpu_set_micro_batch(bool enabled);
/* True when the fused attention path will serve q36_gpu_attn_decode_tensor;
 * the runtime then skips the per-context scores scratch. Sampled once. */
bool q36_gpu_attn_fused_enabled(void);
void q36_gpu_set_ssd_streaming(bool enabled);
void q36_gpu_set_streaming_full_layers(uint32_t layers);
void q36_gpu_set_streaming_expert_cache_budget(uint32_t experts);
void q36_gpu_set_streaming_expert_cache_expert_bytes(uint64_t bytes);
void q36_gpu_set_streaming_expert_cache_layout(uint64_t gate_bytes,
                                               uint64_t up_bytes,
                                               uint64_t down_bytes);
#ifndef Q36_METAL
void q36_gpu_qwen4_stream_cache_layout(uint64_t gate, uint64_t up, uint64_t down);
uint64_t q36_gpu_uma_available(void);
/* Enable live allocation checks even when the requested reserve is zero. */
void q36_gpu_set_uma_reserve(uint64_t bytes);
#endif
uint64_t q36_gpu_recommended_working_set_size(void);
uint32_t q36_gpu_stream_expert_cache_configured_count(void);
uint32_t q36_gpu_stream_expert_cache_current_count(void);

typedef struct q36_gpu_stream_expert_table {
    const void *model_map;
    uint64_t model_size;
    uint32_t layer;
    uint32_t n_total_expert;
    uint64_t gate_offset;
    uint64_t up_offset;
    uint64_t down_offset;
    uint64_t gate_scales_offset;
    uint64_t up_scales_offset;
    uint64_t down_scales_offset;
    uint64_t gate_expert_bytes;
    uint64_t up_expert_bytes;
    uint64_t down_expert_bytes;
    uint32_t gate_type;
    uint32_t up_type;
    uint32_t down_type;
    bool has_gate_scales;
    bool has_up_scales;
    bool has_down_scales;
} q36_gpu_stream_expert_table;

struct q36_ssd_prefetch;
uint64_t q36_gpu_stream_hint_experts(const q36_gpu_stream_expert_table *table,
                                    struct q36_ssd_prefetch *reader,
                                    const uint32_t *ids, uint32_t count);

void q36_gpu_stream_expert_cache_reset_route_hotness(void);
void q36_gpu_stream_expert_cache_note_tokens(uint32_t n_tokens);
void q36_gpu_stream_expert_cache_release_resident(void);
uint32_t q36_gpu_stream_expert_cache_budget_for_expert_size(uint64_t gate_expert_bytes, uint64_t up_expert_bytes, uint64_t down_expert_bytes);
bool q36_gpu_stream_cache_slots(const q36_gpu_stream_expert_table *table,
        const uint32_t *ids, uint64_t count, uint32_t *slot_map);
int q36_gpu_stream_slot_matvec(q36_gpu_tensor *out, const q36_gpu_tensor *x,
        uint32_t slot, unsigned part, uint32_t type, uint32_t width, uint32_t rows,
        uint32_t row_bytes, const q36_gpu_tensor *prepared_q8);
int q36_gpu_stream_expert_cache_seed_selected(const q36_gpu_stream_expert_table *table, const int32_t *selected_ids, uint32_t n_selected);
int q36_gpu_stream_expert_cache_begin_selected_load(const q36_gpu_stream_expert_table *table, const int32_t *selected_ids, uint32_t n_selected);
int q36_gpu_stream_expert_cache_prepare_selected_batch(const q36_gpu_stream_expert_table *table, const int32_t *selected_ids, uint32_t n_tokens, uint32_t n_selected);
int q36_gpu_stream_expert_cache_load_layer(const q36_gpu_stream_expert_table *table);
int q36_gpu_stream_expert_cache_seed_from_layer_selected(const q36_gpu_stream_expert_table *table, const q36_gpu_tensor *selected, uint32_t n_tokens, uint32_t n_seed_tokens, uint32_t n_selected);
int q36_gpu_stream_expert_cache_release_layer_cache(void);
int q36_gpu_stream_expert_cache_seed_experts(const q36_gpu_stream_expert_table *table, const int32_t *expert_ids, const uint32_t *expert_priorities, uint32_t n_experts);
int q36_gpu_stream_expert_cache_bias_experts(const q36_gpu_stream_expert_table *table, const int32_t *expert_ids, const uint32_t *expert_priorities, uint32_t n_experts);
void q36_gpu_print_memory_report(const char *label);
void q36_gpu_prof_reset(void);
void q36_gpu_prof_report(const char *label);

/* =========================================================================
 * Dense Projections and Norms.
 * =========================================================================
 *
 * Matvec weights are read straight from the mmapped GGUF at weight_offset and
 * cached on device on first use.  The *_scaled variants apply the scalar from
 * the matching ".scale" model tensor to the output, like q36_scale_inplace()
 * after each CPU matvec.  The k-quant path quantizes activations to q8_K and
 * uses the same integer dot ggml's CPU kernels use.
 */

int q36_gpu_quantize_q8_k_tensor(
        q36_gpu_tensor       *out,
        const q36_gpu_tensor *x,
        uint64_t                in_dim,
        uint64_t                n_tok);

int q36_gpu_swiglu_q8_k_tensor(
        q36_gpu_tensor       *out,
        q36_gpu_tensor       *q8,
        const q36_gpu_tensor *gate,
        const q36_gpu_tensor *up,
        uint32_t                in_dim,
        uint32_t                n_tok,
        float                   clamp,
        float                   weight);

int q36_gpu_matmul_f16_tensor(
        q36_gpu_tensor       *out,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                weight_offset,
        uint64_t                in_dim,
        uint64_t                out_dim,
        const q36_gpu_tensor *x,
        uint64_t                n_tok);

int q36_gpu_matmul_bf16_scaled_tensor(
        q36_gpu_tensor       *out,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                weight_offset,
        uint64_t                in_dim,
        uint64_t                out_dim,
        const q36_gpu_tensor *x,
        uint64_t                n_tok,
        float                   scale);

int q36_gpu_matmul_f32_tensor(
        q36_gpu_tensor       *out,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                weight_offset,
        uint64_t                in_dim,
        uint64_t                out_dim,
        const q36_gpu_tensor *x,
        uint64_t                n_tok);

int q36_gpu_matmul_f32_scaled_tensor(
        q36_gpu_tensor       *out,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                weight_offset,
        uint64_t                in_dim,
        uint64_t                out_dim,
        const q36_gpu_tensor *x,
        uint64_t                n_tok,
        float                   scale);

int q36_gpu_matmul_q8_0_scaled_tensor(
        q36_gpu_tensor       *out,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                weight_offset,
        uint64_t                in_dim,
        uint64_t                out_dim,
        const q36_gpu_tensor *x,
        uint64_t                n_tok,
        float                   scale);

int q36_gpu_matmul_q8_0_pair_scaled_tensor(
        q36_gpu_tensor       *out_a,
        q36_gpu_tensor       *out_b,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                weight_a_offset,
        uint64_t                weight_b_offset,
        uint64_t                in_dim,
        uint64_t                out_a_dim,
        uint64_t                out_b_dim,
        const q36_gpu_tensor *x,
        float                   scale_a,
        float                   scale_b);

int q36_gpu_matmul_iq3_s_pair_tensor(
        q36_gpu_tensor       *out_a,
        q36_gpu_tensor       *out_b,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                weight_a_offset,
        uint64_t                weight_b_offset,
        uint64_t                in_dim,
        uint64_t                out_dim,
        const q36_gpu_tensor *x);

int q36_gpu_matmul_iq3_xxs_pair_tensor(
        q36_gpu_tensor       *out_a,
        q36_gpu_tensor       *out_b,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                weight_a_offset,
        uint64_t                weight_b_offset,
        uint64_t                in_dim,
        uint64_t                out_dim,
        const q36_gpu_tensor *x);

int q36_gpu_matmul_k_quant_tensor(
        q36_gpu_tensor       *out,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                weight_offset,
        uint32_t                weight_type,
        uint64_t                in_dim,
        uint64_t                out_dim,
        const q36_gpu_tensor *x,
        uint64_t                n_tok);

int q36_gpu_matmul_k_quant_scaled_tensor(
        q36_gpu_tensor       *out,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                weight_offset,
        uint32_t                weight_type,
        uint64_t                in_dim,
        uint64_t                out_dim,
        const q36_gpu_tensor *x,
        uint64_t                n_tok,
        float                   scale);

int q36_gpu_matmul_k_quant_q8_scaled_tensor(
        q36_gpu_tensor       *out,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                weight_offset,
        uint32_t                weight_type,
        uint64_t                in_dim,
        uint64_t                out_dim,
        const q36_gpu_tensor *q8,
        uint64_t                n_tok,
        float                   scale);

int q36_gpu_matmul_iq_quant_q8_scaled_tensor(
        q36_gpu_tensor       *out,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                weight_offset,
        uint32_t                weight_type,
        uint64_t                in_dim,
        uint64_t                out_dim,
        const q36_gpu_tensor *q8,
        uint64_t                n_tok,
        float                   scale);

int q36_gpu_matmul_iq_quant_scaled_tensor(
        q36_gpu_tensor       *out,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                weight_offset,
        uint32_t                weight_type,
        uint64_t                in_dim,
        uint64_t                out_dim,
        const q36_gpu_tensor *x,
        uint64_t                n_tok,
        float                   scale);

int q36_gpu_rms_norm_plain_rows_tensor(
        q36_gpu_tensor       *out,
        const q36_gpu_tensor *x,
        uint32_t                n,
        uint32_t                rows,
        float                   eps);

int q36_gpu_rms_norm_weight_rows_tensor(
        q36_gpu_tensor       *out,
        const q36_gpu_tensor *x,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                weight_offset,
        uint32_t                n,
        uint32_t                rows,
        float                   eps);

int q36_gpu_recurrent_norm_gate_tensor(
        q36_gpu_tensor       *state,
        const q36_gpu_tensor *gate,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                weight_offset,
        uint32_t                width,
        uint32_t                rows,
        float                   eps);

int q36_gpu_recurrent_norm_gate_q8_k_tensor(
        q36_gpu_tensor       *state,
        q36_gpu_tensor       *q8,
        const q36_gpu_tensor *gate,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                weight_offset,
        uint32_t                rows,
        float                   eps);

int q36_gpu_swiglu_tensor(
        q36_gpu_tensor       *out,
        const q36_gpu_tensor *gate,
        const q36_gpu_tensor *up,
        uint32_t                n,
        float                   clamp,
        float                   weight);

int q36_gpu_ffn_tail_tensor(
        q36_gpu_tensor       *out,
        const q36_gpu_tensor *shared,
        const q36_gpu_tensor *scalar,
        uint32_t                out_dim,
        uint32_t                n_tok);

int q36_gpu_add_tensor(
        q36_gpu_tensor       *out,
        const q36_gpu_tensor *a,
        const q36_gpu_tensor *b,
        uint32_t                n);

#ifndef Q36_METAL
/* Vulkan token panels contain contiguous branches followed by scratch space.
 * Stride is measured in floats. */
int q36_gpu_steer_strided(q36_gpu_tensor *x, const q36_gpu_tensor *directions,
                          uint32_t layer, uint32_t width, uint32_t branches,
                          uint32_t tokens, uint32_t stride, float scale);
#endif

int q36_gpu_directional_steering_project_tensor(
        q36_gpu_tensor       *x,
        const q36_gpu_tensor *directions,
        uint32_t                layer,
        uint32_t                width,
        uint32_t                rows,
        float                   scale);

/* out_sum = a + b, out_norm = rmsnorm(out_sum) * weight, fused per row.
 * out_sum may alias a or b. */
int q36_gpu_add_rms_norm_tensor(
        q36_gpu_tensor       *out_norm,
        q36_gpu_tensor       *out_sum,
        const q36_gpu_tensor *a,
        const q36_gpu_tensor *b,
        const void            *model_map,
        uint64_t                model_size,
        uint64_t                weight_offset,
        uint32_t                n,
        uint32_t                rows,
        float                   eps);

/* Vulkan decode fusion; returns zero when unsupported, before writing outputs. */
int q36_gpu_add_rms_norm_q8_k_tensor(
        q36_gpu_tensor       *out_norm,
        q36_gpu_tensor       *out_sum,
        const q36_gpu_tensor *a,
        const q36_gpu_tensor *b,
        const void            *model_map,
        uint64_t                model_size,
        uint64_t                weight_offset,
        uint32_t                n,
        uint32_t                rows,
        float                   eps,
        q36_gpu_tensor       *out_q8);

/* =========================================================================
 * Qwen3.6 Decode Kernels.
 * =========================================================================
 *
 * Faithful GPU ports of the CPU reference path in q36.c, one entry per step
 * of q36_forward_token_cpu().
 */

/* q36_l2_norm() over rows, in place. */
int q36_gpu_l2_norm_rows_tensor(
        q36_gpu_tensor *x,
        uint32_t          n,
        uint32_t          rows,
        float             eps);

int q36_gpu_recurrent_conv_step_tensor(
        q36_gpu_tensor       *cache_conv,
        const q36_gpu_tensor *cur,
        q36_gpu_tensor       *window,
        uint32_t                conv_dim,
        uint32_t                n_tok);

int q36_gpu_gdn_front_supported(uint32_t width, uint32_t groups, uint32_t heads);
int q36_gpu_gdn_front_tensor(q36_gpu_tensor *history,
    const q36_gpu_tensor *cur, const q36_gpu_tensor *x,
    q36_gpu_tensor *q, q36_gpu_tensor *k, q36_gpu_tensor *v, q36_gpu_tensor *gb,
    const void *map, uint64_t size, const uint64_t offsets[5],
    uint32_t width, uint32_t groups, uint32_t heads, uint32_t weight_type,
    float alpha_scale, float beta_scale, float eps);
int q36_gpu_gdn_front_rows_tensor(q36_gpu_tensor *history,
    const q36_gpu_tensor *cur, const q36_gpu_tensor *x,
    q36_gpu_tensor *q, q36_gpu_tensor *k, q36_gpu_tensor *v, q36_gpu_tensor *gb,
    const void *map, uint64_t size, const uint64_t offsets[5],
    uint32_t width, uint32_t groups, uint32_t heads, uint32_t weight_type,
    float alpha_scale, float beta_scale, float eps, uint32_t n_tok);

int q36_gpu_recurrent_conv_silu_tensor(
        q36_gpu_tensor       *cache_conv,
        const q36_gpu_tensor *cur,
        q36_gpu_tensor       *out,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              kernel_offset,
        uint32_t              conv_dim,
        uint32_t              n_taps,
        uint32_t              n_tok);

int q36_gpu_extract_full_attn_q_tensor(
        q36_gpu_tensor       *dst,
        const q36_gpu_tensor *qg,
        uint32_t                n_head,
        uint32_t                head_dim,
        uint32_t                n_tok);

/* Device-side contiguous f32 copy (dst[0..n) = src[0..n)), so host-staged
 * data reaches a GPU-written tensor without mapping it. */
int q36_gpu_copy_f32_tensor(
        q36_gpu_tensor       *dst,
        const q36_gpu_tensor *src,
        uint32_t                n_floats);

int q36_gpu_extract_recurrent_v_tensor(
        q36_gpu_tensor       *dst,
        const q36_gpu_tensor *conv,
        uint32_t                conv_dim,
        uint32_t                v_dim,
        uint32_t                n_tok);

int q36_gpu_rope_qwen_rows_tensor(
        q36_gpu_tensor *x,
        uint32_t          n_head,
        uint32_t          pos0,
        uint32_t          n_tok);

int q36_gpu_rope_qwen_mrope_rows_tensor(
        q36_gpu_tensor *x,
        uint32_t          n_head,
        const uint32_t   *positions,
        uint32_t          n_tok);

int q36_gpu_rms_norm_rope_qwen_rows_tensor(
        q36_gpu_tensor       *dst,
        const q36_gpu_tensor *src,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              weight_offset,
        uint32_t              src_stride,
        uint32_t              n_head,
        uint32_t              pos0,
        uint32_t              n_tok,
        float                 eps);

int q36_gpu_rms_norm_rope_qwen_kv_store_tensor(
        q36_gpu_tensor       *k_cache,
        q36_gpu_tensor       *v_cache,
        const q36_gpu_tensor *k,
        const q36_gpu_tensor *v,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              weight_offset,
        uint32_t              src_stride,
        uint32_t              n_head,
        uint32_t              pos0,
        uint32_t              n_tok,
        uint32_t              cap,
        float                 eps);

int q36_gpu_rms_norm_rope_qwen_kv_store_quant_tensor(
        q36_gpu_tensor       *k_cache,
        q36_gpu_tensor       *v_cache,
        const q36_gpu_tensor *k,
        const q36_gpu_tensor *v,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              weight_offset,
        uint32_t              src_stride,
        uint32_t              n_head,
        uint32_t              pos0,
        uint32_t              n_tok,
        uint32_t              cap,
        float                 eps,
        uint32_t              k_row_bytes,
        uint32_t              v_row_bytes);

int q36_gpu_shared_ffn_decode_tensor(
        q36_gpu_tensor       *out,
        q36_gpu_tensor       *mid,
        const q36_gpu_tensor *x,
        const q36_gpu_tensor *scalar,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              gate_offset,
        uint64_t              up_offset,
        uint64_t              down_offset,
        uint32_t              in_dim,
        uint32_t              mid_dim,
        uint32_t              out_dim,
        float                 gate_scale,
        float                 up_scale,
        float                 down_scale);

int q36_gpu_shared_ffn_rows_tensor(
        q36_gpu_tensor *out, q36_gpu_tensor *mid,
        const q36_gpu_tensor *x, const q36_gpu_tensor *scalar,
        const void *model_map, uint64_t model_size,
        uint64_t gate_offset, uint64_t up_offset, uint64_t down_offset,
        uint32_t in_dim, uint32_t mid_dim, uint32_t out_dim,
        float gate_scale, float up_scale, float down_scale, uint32_t n_tok);


/* q36_ssm_conv_apply() + SiLU over n_tok windows: each window holds n_taps
 * rows of conv_dim, oldest first; the kernel weight is the model ssm_conv1d
 * tensor. */
int q36_gpu_ssm_conv_silu_tensor(
        q36_gpu_tensor       *out,
        const q36_gpu_tensor *window,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                kernel_offset,
        uint32_t                conv_dim,
        uint32_t                n_taps,
        uint32_t                n_tok);

/* Broadcast the conv output groups into per-head q/k and L2-normalize each
 * head (the gather + q36_l2_norm() loop in q36_forward_recurrent()), for
 * n_tok conv rows of conv_stride floats each. */
int q36_gpu_delta_qk_l2_norm_tensor(
        q36_gpu_tensor       *q_out,
        q36_gpu_tensor       *k_out,
        const q36_gpu_tensor *conv,
        uint32_t                n_heads,
        uint32_t                n_groups,
        uint32_t                state_dim,
        uint32_t                conv_stride,
        uint32_t                n_tok,
        float                   eps);

int q36_gpu_delta_qkv_l2_norm_tensor(
        q36_gpu_tensor       *q_out,
        q36_gpu_tensor       *k_out,
        q36_gpu_tensor       *v_out,
        const q36_gpu_tensor *conv,
        uint32_t              n_heads,
        uint32_t              n_groups,
        uint32_t              state_dim,
        uint32_t              conv_stride,
        uint32_t              n_tok,
        float                 eps);

/* Per-head decay/beta prep over n_tok rows: gb[h] = softplus(alpha+dt_bias)*a
 * and gb[n_heads+h] = sigmoid(beta). */
int q36_gpu_delta_net_gates_tensor(
        q36_gpu_tensor       *gb,
        const q36_gpu_tensor *alpha,
        const q36_gpu_tensor *beta,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                dt_bias_offset,
        uint64_t                a_offset,
        uint32_t                n_heads,
        uint32_t                n_tok);

/* q36_delta_net_decode(): n_tok recurrent state updates + readouts, applied
 * strictly in token order. */
#ifndef Q36_METAL
/* Preserve initial state; readout=false permits omitting unused outputs. */
int q36_gpu_delta_net_decode_from_tensor(
    q36_gpu_tensor *state,
    const q36_gpu_tensor *initial,
    const q36_gpu_tensor *q,
    const q36_gpu_tensor *k,
    const q36_gpu_tensor *v,
    const q36_gpu_tensor *gb,
    q36_gpu_tensor *out,
    uint32_t n_heads,
    uint32_t state_dim,
    uint32_t n_tok,
    bool readout);
#endif
int q36_gpu_delta_net_decode_tensor(
        q36_gpu_tensor       *state,
        const q36_gpu_tensor *q,
        const q36_gpu_tensor *k,
        const q36_gpu_tensor *v,
        const q36_gpu_tensor *gb,
        q36_gpu_tensor       *out,
        uint32_t                n_heads,
        uint32_t                state_dim,
        uint32_t                n_tok);

/* q36_full_attn_cache_store(): append n_tok K/V row pairs starting at pos0. */
int q36_gpu_attn_kv_store_tensor(
        q36_gpu_tensor       *k_cache,
        q36_gpu_tensor       *v_cache,
        const q36_gpu_tensor *k,
        const q36_gpu_tensor *v,
        uint32_t                pos0,
        uint32_t                n_tok,
        uint32_t                cap,
        uint32_t                k_row,
        uint32_t                v_row,
        uint32_t                k_cache_type,
        uint32_t                v_cache_type,
        uint32_t                k_cache_row_bytes,
        uint32_t                v_cache_row_bytes);

/* Full-attention decode over the typed KV cache: scores, softmax with optional
 * attention sinks, weighted V sum, and sigmoid output gating from the gate
 * half of the fused q projection (qg rows are [head][2*head_dim]).  Causal
 * batch: query row t sits at position pos0 + t and attends keys 0..pos0+t.
 * scores is caller scratch of n_tok*n_head*(pos0+n_tok) floats, clobbered. */
int q36_gpu_attn_decode_tensor(
        q36_gpu_tensor       *out,
        const q36_gpu_tensor *q,
        const q36_gpu_tensor *qg,
        const q36_gpu_tensor *k_cache,
        const q36_gpu_tensor *v_cache,
        q36_gpu_tensor       *scores,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                sinks_offset,
        bool                    has_sinks,
        uint32_t                pos0,
        uint32_t                n_tok,
        uint32_t                n_head,
        uint32_t                n_head_kv,
        uint32_t                head_dim,
        uint32_t                k_cache_type,
        uint32_t                v_cache_type,
        uint32_t                k_cache_row_bytes,
        uint32_t                v_cache_row_bytes);

/* Router softmax + top-k + weight normalization over n_tok logit rows;
 * route_scale is the model expert_weights_scale. */
int q36_gpu_router_topk_tensor(
        q36_gpu_tensor       *selected,
        q36_gpu_tensor       *weights,
        const q36_gpu_tensor *logits,
        uint32_t                n_expert,
        uint32_t                n_used,
        uint32_t                n_tok,
        float                   route_scale);

/* Find the highest and second-highest F32 entries on the GPU.  The result is
 * two int32 token ids in descending logit order.  Unsupported backends return
 * zero so their existing host-logit path remains unchanged. */
int q36_gpu_top2_tensor(
        q36_gpu_tensor       *out_ids,
        const q36_gpu_tensor *logits,
        uint32_t              count);

/* Two ids per row, with one optional token excluded from the search. */
int q36_gpu_top2_rows_tensor(q36_gpu_tensor *out_ids,
                            const q36_gpu_tensor *logits,
                            uint32_t count, uint32_t rows, int excluded_id);

/* Speculative head pruning affects proposals only; target logits stay full. */
int q36_gpu_mtp_head_mask_tensor(q36_gpu_tensor *mask,
                                const q36_gpu_tensor *logits,
                                const q36_gpu_tensor *top_ids,
                                uint32_t count, uint32_t rows);
int q36_gpu_mtp_head_tensor(q36_gpu_tensor *out,
                           const void *model_map, uint64_t model_size,
                           uint64_t weight_offset, uint32_t weight_type,
                           uint32_t in_dim, uint32_t out_dim,
                           const q36_gpu_tensor *x, const q36_gpu_tensor *mask,
                           float scale);

/* One routed expert weight: GGUF offset/type of the 3D expert tensor plus the
 * optional per-expert ".scale" tensor (n_expert f32). */
typedef struct {
    uint64_t offset;
    uint32_t type;
    uint64_t scales_offset;
    bool has_scales;
} q36_gpu_moe_weight;

/* Routed expert FFN over n_tok rows of x with per-token expert selections,
 * mirroring the routed half of q36_forward_ffn() including all .scale
 * applications.  Supports Q2_K / Q4_K / Q5_K / Q6_K / IQ2_XXS / IQ3_XXS / IQ2_S / IQ3_S expert quants. */
int q36_gpu_moe_ffn_tensor(
        q36_gpu_tensor       *out,
        const void             *model_map,
        uint64_t                model_size,
        const q36_gpu_moe_weight *gate,
        const q36_gpu_moe_weight *up,
        const q36_gpu_moe_weight *down,
        const q36_gpu_tensor *selected,
        const q36_gpu_tensor *weights,
        uint32_t                layer,
        uint32_t                n_used,
        const q36_gpu_tensor *x,
        uint32_t                n_tok,
        uint32_t                in_dim,
        uint32_t                mid_dim,
        uint32_t                out_dim,
        uint32_t                n_expert);

int q36_gpu_moe_ffn_q8_tensor(
        q36_gpu_tensor       *out,
        const void             *model_map,
        uint64_t                model_size,
        const q36_gpu_moe_weight *gate,
        const q36_gpu_moe_weight *up,
        const q36_gpu_moe_weight *down,
        const q36_gpu_tensor *selected,
        const q36_gpu_tensor *weights,
        uint32_t                layer,
        uint32_t                n_used,
        const q36_gpu_tensor *qx,
        uint32_t                n_tok,
        uint32_t                in_dim,
        uint32_t                mid_dim,
        uint32_t                out_dim,
        uint32_t                n_expert);

int q36_gpu_moe_ffn_f32_tensor(
        q36_gpu_tensor       *out,
        const void             *model_map,
        uint64_t                model_size,
        const q36_gpu_moe_weight *gate,
        const q36_gpu_moe_weight *up,
        const q36_gpu_moe_weight *down,
        const q36_gpu_tensor *selected,
        const q36_gpu_tensor *weights,
        uint32_t                layer,
        uint32_t                n_used,
        const q36_gpu_tensor *x,
        uint32_t                n_tok,
        uint32_t                in_dim,
        uint32_t                mid_dim,
        uint32_t                out_dim,
        uint32_t                n_expert);

#endif
