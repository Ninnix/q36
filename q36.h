#ifndef Q36_H
#define Q36_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>

#include "q36_ssd.h"

/* Qwen4 runs on Vulkan and CPU. Metal still needs the Qwen3.6 kernels. */
#if defined(__APPLE__) && !defined(Q36_NO_GPU)
#define Q36_DEFAULT_MODEL_FILE "Qwen3.6-35B-A3B-IQ2XXS-Q2K-Q8.gguf"
#define Q36_DEFAULT_VISION_PATH "gguf/Qwen3.6-35B-A3B-mmproj-F16.gguf"
#else
#define Q36_DEFAULT_MODEL_FILE "Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf"
#define Q36_DEFAULT_VISION_PATH "gguf/Qwen4-35B-A3B-mmproj-F16.gguf"
#endif
#define Q36_DEFAULT_MODEL_PATH "gguf/" Q36_DEFAULT_MODEL_FILE
#define Q36_DENSE_VISION_PATH "gguf/Qwen3.8-27B-mmproj-F16.gguf"
#define Q36_CONTEXT_MAX 262144
#define Q36_CONTEXT_ALLOC_MAX (Q36_CONTEXT_MAX + 1)

typedef enum {
    Q36_BACKEND_VULKAN,
    Q36_BACKEND_METAL,
    Q36_BACKEND_CPU,
} q36_backend;

typedef enum {
    Q36_KV_CACHE_F16,
    Q36_KV_CACHE_Q8_0,
    Q36_KV_CACHE_Q4_0,
    Q36_KV_CACHE_AUTO, /* Resolve the Vulkan layout after reading the model. */
    Q36_KV_CACHE_E4M3,
} q36_kv_cache_type;

typedef enum {
    Q36_THINK_NONE,
    Q36_THINK_HIGH,
    Q36_THINK_MAX,
    Q36_THINK_LOW,
    Q36_THINK_MEDIUM,
    Q36_THINK_XHIGH,
    Q36_THINK_MINIMAL,
    Q36_THINK_NATIVE_MAX, /* Model setting without Qwen's long-context prefix. */
} q36_think_mode;

typedef enum {
    Q36_LOG_DEFAULT,
    Q36_LOG_PREFILL,
    Q36_LOG_GENERATION,
    Q36_LOG_KVCACHE,
    Q36_LOG_TOOL,
    Q36_LOG_WARNING,
    Q36_LOG_TIMING,
    Q36_LOG_OK,
    Q36_LOG_ERROR,
} q36_log_type;

typedef struct {
    int *v;
    int len;
    int cap;
} q36_tokens;

typedef struct {
    int id;
    float logit;
    float logprob;
} q36_token_score;

/* q36-eval keeps the same sampling baseline across models. */
#define Q36_DEFAULT_TEMPERATURE 1.0f
#define Q36_DEFAULT_TOP_P 1.0f
#define Q36_DEFAULT_MIN_P 0.05f
#define Q36_DEFAULT_MTP_DRAFT 8

typedef struct q36_engine q36_engine;
typedef struct q36_session q36_session;

typedef struct {
    float temperature, top_p, min_p, presence_penalty;
    int top_k;
    bool temperature_set, top_p_set, min_p_set, presence_penalty_set, top_k_set;
} q36_sampling_options;

void q36_apply_sampling_defaults(q36_engine *e, q36_think_mode mode, q36_sampling_options *o);
/* Only emitted tokens in the current assistant message count toward presence. */
void q36_session_begin_sampling(q36_session *s, float presence_penalty);
void q36_session_note_output(q36_session *s, int token);
/* Exact mode: sample each drafted row like plain decoding, and accept the
 * draft only on a match. The sample that rejects a draft is the next token. */
void q36_session_set_mtp_sampling(q36_session *s, float temperature, int top_k, float top_p, float min_p, uint64_t *rng);
int q36_session_take_mtp_sample(q36_session *s);
void q36_session_put_mtp_sample(q36_session *s, int token);

typedef struct {
    q36_session *session;
    int token;
} q36_decode_item;

typedef void (*q36_session_progress_fn)(void *ud, const char *event, int current, int total);
typedef bool (*q36_session_cancel_fn)(void *ud);
typedef bool (*q36_token_boundary_fn)(void *ud, int token);

#define Q36_SESSION_SYNC_INTERRUPTED 2

typedef enum {
    Q36_DISTRIBUTED_NONE = 0,
    Q36_DISTRIBUTED_COORDINATOR,
    Q36_DISTRIBUTED_WORKER,
} q36_distributed_role;

typedef struct {
    uint32_t start, end;
    bool has_output, set;
} q36_distributed_layers;

typedef struct {
    q36_distributed_role role;
    q36_distributed_layers layers;
    const char *listen_host;
    int listen_port;
    const char *coordinator_host;
    int coordinator_port;
    uint32_t prefill_chunk, prefill_window;
    bool debug, mtp_worker;
    const char *worker_host;
    int worker_port;
} q36_distributed_options;

typedef struct {
    q36_distributed_options distributed;
    const char *model_path;
    const char *mtp_path;
    const char *vision_path;
    const char *lora_path;  /* Qwen4 attention adapter; fixed while the engine is open. */
    const char *loop_path;  /* Qwen4 recurrent-depth weights; sessions choose their passes. */
    float lora_scale;       /* Multiplies alpha/rank. Set 1 for the trained strength. */
    q36_backend backend;
    int n_threads;
    int context_size;   /* Planned context per session; zero uses 4096. */
    int session_count;  /* Planned simultaneous sessions; zero uses one. */
    uint32_t prefill_chunk;
    int mtp_draft_tokens;
    float mtp_margin;
    const char *directional_steering_file;
    float directional_steering_attn;
    float directional_steering_ffn;
    int power_percent;
    uint32_t ssd_streaming_cache_experts;
    uint32_t ssd_streaming_full_layers;
    uint64_t ssd_streaming_cache_bytes;
    uint32_t ssd_streaming_preload_experts;
    uint64_t simulate_used_memory_bytes;
    q36_kv_cache_type cache_type_k;
    q36_kv_cache_type cache_type_v;
    bool warm_weights;
    bool ssd_streaming;
    bool ssd_streaming_cold;
    bool ssd_streaming_full_layers_set;
    /* Sessions decode through q36_sessions_eval_batch(). The engine then
     * drops MTP unless the model runs those sessions one after another. */
    bool batched_sessions;
} q36_engine_options;

typedef struct {
    float *data;
    uint32_t token_count;
    uint32_t grid_width;
    uint32_t grid_height;
    uint32_t width;
    uint32_t height;
    uint8_t fingerprint[32];
} q36_vision_embedding;

typedef struct {
    uint32_t token_start;
    q36_vision_embedding embedding;
} q36_vision_span;

typedef void (*q36_token_emit_fn)(void *ud, int token);
typedef void (*q36_generation_done_fn)(void *ud);

typedef struct {
    uint64_t total_bytes;
    uint64_t raw_bytes;
    uint64_t compressed_bytes;
    uint64_t scratch_bytes;
    uint32_t prefill_cap;
    uint32_t raw_cap;
    uint32_t comp_cap;
} q36_context_memory;

typedef struct {
    uint8_t *ptr;
    uint64_t len;
    uint64_t cap;
} q36_session_snapshot;

typedef struct {
    char *path;
    uint64_t bytes;
} q36_session_payload_file;

int q36_engine_open(q36_engine **out, const q36_engine_options *opt);
void q36_engine_close(q36_engine *e);
void q36_engine_summary(q36_engine *e);
int q36_inspect_model(const char *model_path);
int q36_engine_embd_dim(q36_engine *e);
int q36_chat_append_multimodal_message(q36_engine *e, q36_tokens *tokens,
                                       const char *role, const char **parts,
                                       q36_vision_embedding *images, size_t image_count,
                                       q36_vision_span *spans, char *err, size_t errlen);
int q36_engine_vocab_size(q36_engine *e);
int q36_engine_power(q36_engine *e);
int q36_engine_set_power(q36_engine *e, int power_percent);
const char *q36_engine_model_name(q36_engine *e);
const char *q36_engine_model_display_name(const q36_engine *e);
const char *q36_engine_external_ngram_path(const q36_engine *e);
int q36_engine_model_id(q36_engine *e);
bool q36_engine_is_qwen38(q36_engine *e);
bool q36_engine_is_qwen4(q36_engine *e);
const char *q36_qwen4_effort(q36_think_mode mode);
const char *q36_qwen38_effort_instruction(q36_think_mode mode);
q36_think_mode q36_qwen38_mode_for_budget(int budget);
int q36_think_close_rank_limit(int think_tokens, int start_tokens);
bool q36_engine_has_vision(q36_engine *e);
int q36_engine_vision_encode_file(q36_engine *e, const char *path,
                                  q36_vision_embedding *out,
                                  char *err, size_t errlen);
int q36_engine_vision_encode_memory(q36_engine *e,
                                    const uint8_t *data, size_t len,
                                    q36_vision_embedding *out,
                                    char *err, size_t errlen);
void q36_vision_embedding_free(q36_vision_embedding *embedding);
int q36_prompt_append_vision(q36_engine *e, q36_tokens *prompt,
                             q36_vision_span *span,
                             q36_vision_embedding *embedding,
                             char *err, size_t errlen);
const char *q36_backend_name(q36_backend backend);
const char *q36_kv_cache_type_name(q36_kv_cache_type type);
bool q36_parse_kv_cache_type(const char *s, q36_kv_cache_type *out);
q36_kv_cache_type q36_default_kv_cache_type_k(q36_backend backend, bool ssd_streaming);
q36_kv_cache_type q36_default_kv_cache_type_v(q36_backend backend, bool ssd_streaming);
bool q36_parse_think_option(const char *name, q36_think_mode *mode);
q36_think_mode q36_model_think_mode(q36_engine *e, q36_think_mode mode);
bool q36_think_mode_enabled(q36_think_mode mode);
const char *q36_think_mode_name(q36_think_mode mode);
const char *q36_think_max_prefix(void);
uint32_t q36_think_max_min_context(void);
q36_think_mode q36_think_mode_for_context(q36_think_mode mode, int ctx_size);
q36_context_memory q36_engine_context_memory(const q36_engine *e, int ctx_size, uint32_t prefill_chunk);
q36_context_memory q36_context_memory_estimate(q36_backend backend, int ctx_size);
q36_context_memory q36_context_memory_estimate_with_prefill(
        q36_backend backend,
        int ctx_size,
        uint32_t prefill_chunk);
q36_context_memory q36_context_memory_estimate_configured(
        q36_backend backend,
        int ctx_size,
        uint32_t prefill_chunk,
        q36_kv_cache_type cache_type_k,
        q36_kv_cache_type cache_type_v);
bool q36_log_is_tty(FILE *fp);
void q36_log(FILE *fp, q36_log_type type, const char *fmt, ...);
int q36_engine_generate_argmax(q36_engine *e, const q36_tokens *prompt,
                               int n_predict, int ctx_size,
                               q36_token_emit_fn emit,
                               q36_generation_done_fn done,
                               void *emit_ud,
                               q36_session_progress_fn progress,
                               void *progress_ud);
void q36_engine_dump_tokens(q36_engine *e, const q36_tokens *tokens);
int q36_dump_text_tokenization(const char *model_path, const char *text, FILE *fp);
int q36_engine_head_test(q36_engine *e, const q36_tokens *prompt);
int q36_engine_first_token_test(q36_engine *e, const q36_tokens *prompt);
int q36_engine_vulkan_graph_test(q36_engine *e, const q36_tokens *prompt);
int q36_engine_vulkan_graph_full_test(q36_engine *e, const q36_tokens *prompt);
int q36_engine_vulkan_graph_prompt_test(q36_engine *e, const q36_tokens *prompt, int ctx_size);

void q36_tokens_push(q36_tokens *tv, int token);
void q36_tokens_free(q36_tokens *tv);
void q36_tokens_copy(q36_tokens *dst, const q36_tokens *src);
bool q36_tokens_starts_with(const q36_tokens *tokens, const q36_tokens *prefix);

void q36_tokenize_text(q36_engine *e, const char *text, q36_tokens *out);
void q36_tokenize_rendered_chat(q36_engine *e, const char *text, q36_tokens *out);
void q36_chat_apply_thinking_control(const char *content, bool *thinking);
void q36_chat_begin(q36_engine *e, q36_tokens *tokens);
void q36_chat_begin_mode(q36_engine *e, q36_tokens *tokens, q36_think_mode think_mode);
void q36_encode_chat_prompt(
        q36_engine *e,
        const char *system,
        const char *prompt,
        q36_think_mode think_mode,
        q36_tokens *out);
void q36_chat_append_max_effort_prefix(q36_engine *e, q36_tokens *tokens);
void q36_chat_append_message(q36_engine *e, q36_tokens *tokens, const char *role, const char *content);
int q36_chat_append_vision_message(q36_engine *e, q36_tokens *tokens,
                                    const char *role, const char *content,
                                    q36_vision_span *span,
                                    q36_vision_embedding *embedding,
                                    char *err, size_t errlen);
/* Returns the shift of existing turns if the leading effort message changed. */
int q36_chat_append_assistant_prefix(q36_engine *e, q36_tokens *tokens, q36_think_mode think_mode);
/* Install the Muse header before caching a system prompt with tool schemas. */
int q36_muse_prepare_system(q36_engine *e, q36_tokens *tokens,
                            q36_think_mode mode, const char *first_tool);
bool q36_muse_message_boundary(void *engine, int token);

char *q36_token_text(q36_engine *e, int token, size_t *len);
char *q36_chat_token_text(q36_engine *e, int token, bool show_thinking, bool *thinking, size_t *len);
/* Zero-initialize once per response. A recipient can span several tokens. */
typedef struct {
    bool thinking, body;
    unsigned self_prefix;
} q36_chat_stream;
#define Q36_LOOP_MIN_TOKENS 384
/* Start at the generation boundary, excluding the prompt. Note every
 * committed token, but check for a loop only between decode batches. */
typedef struct {
    bool thinking;
    int count, next_check;
} q36_loop_guard;
char *q36_chat_stream_text(q36_engine *e,int token,bool show_thinking,q36_chat_stream *s,size_t *len);
bool q36_engine_is_muse(q36_engine *e);
bool q36_engine_is_inkling(q36_engine *e);
bool q36_engine_is_nemochonk(q36_engine *e);
int q36_token_think_start(q36_engine *e);
int q36_token_think_end(q36_engine *e);

int q36_token_eos(q36_engine *e);

int q36_session_create(q36_session **out, q36_engine *e, int ctx_size);
void q36_session_free(q36_session *s);
int q36_session_power(q36_session *s);
int q36_session_set_power(q36_session *s, int power_percent);
float q36_session_directional_steering_attn(q36_session *s);
float q36_session_directional_steering_ffn(q36_session *s);
/* Changes this session's subsequent tokens without rebuilding its live KV.
 * The direction bank is shared; each session owns its steering strengths. */
int q36_session_set_directional_steering_ffn(q36_session *s, float scale);
int q36_session_set_directional_steering(q36_session *s, float attn, float ffn);
/* Cache identity for the loaded directions and current strengths; zero when disabled. */
uint64_t q36_session_directional_steering_key(q36_session *s);
void q36_session_set_progress(q36_session *s, q36_session_progress_fn fn, void *ud);
void q36_session_set_display_progress(q36_session *s, q36_session_progress_fn fn, void *ud);
void q36_session_set_cancel(q36_session *s, q36_session_cancel_fn fn, void *ud);

typedef enum {
    Q36_SESSION_REWRITE_ERROR = -1,
    Q36_SESSION_REWRITE_OK = 0,
    Q36_SESSION_REWRITE_REBUILD_NEEDED = 1,
} q36_session_rewrite_result;

int q36_session_sync(q36_session *s, const q36_tokens *prompt, char *err, size_t errlen);
int q36_session_sync_vision(q36_session *s, const q36_tokens *prompt,
                            const q36_vision_span *images, size_t image_count,
                            char *err, size_t errlen);
bool q36_session_vision_prefix_matches(const q36_session *s,
                                       const q36_vision_span *images, size_t count);
int q36_session_argmax_penalized_excluding(q36_session *s, int excluded_id,
                                           const int *tokens, int n_tokens,
                                           float presence, float frequency);
int q36_session_sample_penalized_excluding(q36_session *s, int excluded_id,
                                           float temperature, int top_k, float top_p, float min_p,
                                           const int *tokens, int n_tokens,
                                           float presence, float frequency, uint64_t *rng);
bool q36_session_has_vision_state(const q36_session *s);
/* Identity metadata only; embedding data is NULL. Valid until the next sync. */
const q36_vision_span *q36_session_vision_spans(const q36_session *s, size_t *count);
bool q36_session_rewrite_requires_rebuild(int live_len, int canonical_len, int common);
q36_session_rewrite_result q36_session_rewrite_from_common(
        q36_session *s, const q36_tokens *prompt, int common,
        char *err, size_t errlen);
int q36_session_common_prefix(q36_session *s, const q36_tokens *prompt);
/* Keep a recoverable prompt boundary for clients that edit the generated
 * reply before sending it back. Optional, on supported backends only. */
void q36_session_preserve_prompt(q36_session *s);
/* Token agreement alone cannot establish that the same images and attention
 * window are still resident. This probe does not modify the session. */
typedef struct {
    int common, reusable;
    const char *reason, *window;
} q36_prefix_match;
q36_prefix_match q36_session_prefix(q36_session *s, const q36_tokens *prompt,
                                    const q36_vision_span *images, size_t count);
/* Token prefix that text sync can actually reuse, including safe rewinds. */
int q36_session_reusable_prefix(q36_session *s, const q36_tokens *prompt);
int q36_session_argmax(q36_session *s);
int q36_session_argmax_excluding(q36_session *s, int excluded_id);
int q36_session_sample(q36_session *s, float temperature, int top_k, float top_p, float min_p, uint64_t *rng);
int q36_session_sample_excluding(q36_session *s, int excluded_id,
                                  float temperature, int top_k, float top_p,
                                  float min_p, uint64_t *rng);
int q36_session_sample_penalized(q36_session *s,
                                 float temperature, int top_k,
                                 float top_p, float min_p,
                                 const int *tokens, int n_tokens,
                                 float presence_penalty,
                                 float frequency_penalty,
                                 uint64_t *rng);
#ifdef Q36_TEST_HOOKS
int q36_test_sample_logits(const float *logits, uint32_t n_vocab,
                           float temperature, int top_k,
                           float top_p, float min_p, uint64_t *rng,
                           float *prob_scratch);
int q36_test_sample_logits_penalized(float *logits, uint32_t n_vocab,
                                     float temperature, int top_k,
                                     float top_p, float min_p,
                                     const int *tokens, int n_tokens,
                                     float presence_penalty,
                                     float frequency_penalty,
                                     uint64_t *rng, float *prob_scratch);
uint32_t q36_test_kv_next_cap(uint32_t cap, uint32_t need, uint32_t limit);
int q36_test_loop_period(const int *tokens, int len, q36_loop_guard *g);
#endif
bool q36_session_in_think(q36_session *s);
bool q36_session_inkling_reasoning_loop(q36_session *s, int start);
void q36_loop_note(q36_loop_guard *g, q36_engine *e, int token, const q36_chat_stream *chat);
int q36_session_loop_period(q36_session *s, q36_loop_guard *g, int *close_token);
int q36_session_eos_to_think_close(q36_session *s, int token);
int q36_session_token_rank(q36_session *s, int token, int max_rank);
bool q36_session_token_logprob(q36_session *s, int token, double *logprob);
int q36_session_top_logprobs(q36_session *s, q36_token_score *out, int k);
/* Recurrent depth for Qwen4 with a loop file. A session runs its middle layers
 * 1-3 times. Changing the count drops the session's tokens: each count has its
 * own caches. Fails without side effects on the count when memory is short. */
enum { Q36_LOOP_AUTO = 0, Q36_LOOP_MAX = 3, Q36_LOOP_AUTO_PASSES = 3, Q36_LOOP_SWITCH_MAX = 16000 };
bool q36_engine_has_loop(const q36_engine *e);
uint64_t q36_session_loop_bytes(const q36_session *s, int passes);
int q36_session_loop(const q36_session *s);
int q36_session_set_loop(q36_session *s, int passes, char *err, size_t errlen);

/* How a frontend syncs a prompt. lock, when set, guards direct model access
 * against other sessions; sync takes that lock itself. */
typedef struct {
    int (*sync)(void *ud, const q36_tokens *prompt, char *err, size_t errlen);
    void (*lock)(void *ud, bool on);
    void *ud;
} q36_loop_host;

typedef struct {
    int requested;          /* Q36_LOOP_AUTO or an explicit pass count. */
    int switch_max;         /* Longest prompt auto reads again to change passes. */
    bool thinking;          /* Looping only shortens thinking. */
    bool new_message;       /* False when the turn only adds tool results. */
    const char *task;       /* Latest user text, or NULL when auto cannot judge. */
} q36_loop_request;

typedef struct {
    int passes;
    const char *reason;     /* NULL without a loop file. */
    bool assessed, switched;
    bool pending;           /* q36_session_finish_loop() must ask after prefill. */
    float score;            /* Positive scores favour looping. */
    double seconds;         /* Spent asking, and reading a prompt again. */
} q36_loop_choice;

/* Choose the passes for one turn. Call start before prefill with the tokens
 * the session can reuse, and finish once the whole prompt is synced. Either may
 * drop the session's tokens to change its passes; finish then syncs again. */
int q36_session_start_loop(q36_session *s, const q36_loop_host *host, const q36_loop_request *r,
                           int cached, q36_loop_choice *c, char *err, size_t errlen);
int q36_session_finish_loop(q36_session *s, const q36_loop_host *host, const q36_loop_request *r,
                            const q36_tokens *prompt, q36_loop_choice *c, char *err, size_t errlen);
/* Ask the model whether a task is of the kinds that looping shortens: planning,
 * multi-step tool work and bug fixing. With a synced prompt the question
 * follows it and the session is restored afterwards. Without one the model
 * reads only the task, and the session ends up empty. */
int q36_session_assess_loop(q36_session *s, const q36_loop_host *host, const char *task,
                            const q36_tokens *prompt, float *score, char *err, size_t errlen);
/* Parse auto, 1, 2 or 3. */
bool q36_parse_loop(const char *text, int *passes);

int q36_session_eval(q36_session *s, int token, char *err, size_t errlen);
int q36_sessions_eval_batch(q36_decode_item *items, int count,
                            char *err, size_t errlen);
int q36_sessions_eval_batch_with_prefill(
        q36_decode_item *items, int count,
        q36_session *prefill_session, const q36_tokens *prefill_prompt,
        char *err, size_t errlen);
/* first_token may already be sampled. Later accepted tokens follow target
 * argmax; using this at positive temperature changes the distribution. */
int q36_session_eval_speculative_argmax(q36_session *s, int first_token,
                                        int max_tokens, int eos_token,
                                        int *accepted, int accepted_cap,
                                        char *err, size_t errlen);
/* Boundary tokens are evaluated alone so streaming callers can change policy
 * before the next token. The callback must not change the session. */
int q36_session_eval_speculative_argmax_with_boundary(q36_session *s, int first_token,
                                        int max_tokens, int eos_token,
                                        int *accepted, int accepted_cap,
                                        q36_token_boundary_fn boundary, void *ud,
                                        char *err, size_t errlen);
int q36_session_eval_speculative_argmax_excluding(q36_session *s, int first_token,
                                        int max_tokens, int excluded_id,
                                        int *accepted, int accepted_cap,
                                        char *err, size_t errlen);
const float *q36_session_logits(q36_session *s, int *n_vocab);
void q36_session_invalidate(q36_session *s);
void q36_session_rewind(q36_session *s, int pos);
int q36_session_pos(q36_session *s);
int q36_session_ctx(q36_session *s);
/* Allocated attention K and V rows on the active backend. */
uint64_t q36_session_kv_bytes(const q36_session *s);
/* Live Muse Vulkan target rows occupied by image pads, included in the above. */
uint64_t q36_session_vision_kv_bytes(const q36_session *s);
int q36_engine_routed_quant_bits(q36_engine *e);
bool q36_engine_has_mtp(q36_engine *e);
int q36_engine_mtp_draft_tokens(q36_engine *e);
const q36_tokens *q36_session_tokens(q36_session *s);
int q36_engine_debug_tensor_row(q36_engine *e, const char *tensor_name, uint64_t row, float *dst, uint32_t n);
int q36_engine_debug_first_tensor_of_type(q36_engine *e, uint32_t type, char *name, size_t name_cap, uint32_t *n);
int q36_engine_debug_tensor_row_packed(q36_engine *e, const char *tensor_name, uint64_t row,
                                       void *dst, uint64_t dst_cap,
                                       uint64_t *row_bytes, uint32_t *type, uint32_t *n);

bool q36_session_enable_inkling_disk_cache(q36_session *s);
bool q36_session_enable_muse_disk_cache(q36_session *s);
bool q36_session_enable_qwen4_disk_cache(q36_session *s);
uint64_t q36_session_payload_bytes(q36_session *s);
int q36_session_stage_payload(q36_session *s, q36_session_payload_file *out,
                              char *err, size_t errlen);
int q36_session_write_staged_payload(const q36_session_payload_file *payload,
                                     FILE *fp, char *err, size_t errlen);
void q36_session_payload_file_free(q36_session_payload_file *payload);
int q36_session_save_payload(q36_session *s, FILE *fp, char *err, size_t errlen);
int q36_session_load_payload(q36_session *s, FILE *fp, uint64_t payload_bytes, char *err, size_t errlen);
/* Read a token-only checkpoint without running the model. Returns 1 with the
 * tokens in out, 0 if the payload holds runtime state (fp is rewound for
 * q36_session_load_payload), or -1 on error. The session is not changed. */
int q36_session_payload_replay_tokens(q36_session *s, FILE *fp, uint64_t payload_bytes,
                                      q36_tokens *out, char *err, size_t errlen);
int q36_session_save_snapshot(q36_session *s, q36_session_snapshot *snap, char *err, size_t errlen);
int q36_session_load_snapshot(q36_session *s, const q36_session_snapshot *snap, char *err, size_t errlen);
void q36_session_snapshot_free(q36_session_snapshot *snap);

int q36_qwen35_n_layer(void);
int q36_qwen35_n_embd(void);
int q36_qwen35_n_vocab(void);
int q36_engine_prefill_layers(q36_engine *e,
                              const q36_tokens *prompt,
                              int ctx_size,
                              float *layer_out,
                              float *logits,
                              char *err,
                              size_t errlen);
int q36_compare_prefill_layers(q36_engine *q36_e,
                               q36_engine *other_e,
                               const q36_tokens *prompt,
                               int ctx_size,
                               float *q36_layer_out,
                               float *other_layer_out,
                               float *q36_logits,
                               float *other_logits,
                               char *err,
                               size_t errlen);

#endif
