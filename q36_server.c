#include "q36.h"
#include "q36_distributed.h"
#include "q36_tool_text.h"
#include "rax.h"

/* OpenAI/Anthropic compatible local server.
 *
 * HTTP is intentionally simple: each client connection is handled by a small
 * blocking thread that parses one request, then queues a job to the single
 * Vulkan worker.  The worker owns the q36_session and therefore owns all live KV
 * cache state.  That keeps session reuse, disk checkpointing, and future
 * batching decisions in one place instead of spreading graph mutations across
 * client threads. */

#include <arpa/inet.h>
#include <ctype.h>
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <math.h>
#include <netinet/in.h>
#include <poll.h>
#include <pthread.h>
#include <signal.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/time.h>
#include <sys/types.h>
#ifdef Q36_SERVER_TEST
#include <sys/wait.h>
#endif
#include <time.h>
#include <unistd.h>

static volatile sig_atomic_t g_stop_requested = 0;
static volatile sig_atomic_t g_listen_fd = -1;
static bool g_enable_cors = false;

#define Q36_SERVER_RECV_TIMEOUT_SEC 60
#define Q36_SERVER_SEND_TIMEOUT_SEC 10
#define Q36_SERVER_SEND_STALL_TIMEOUT_MS 2000
#define Q36_SERVER_PING_SEC 10
/* Connections beyond the running and waiting requests, for uploads, health
 * checks and metrics. */
#define Q36_SERVER_SPARE_CLIENTS 64
/* Every waiting request also holds a connection and its parsed prompt. */
enum { Q36_SERVER_QUEUE_DEFAULT = 20, Q36_SERVER_QUEUE_MAX = 512 };
/* All request bodies being received or parsed. */
#define Q36_SERVER_UPLOAD_BYTES (128u * 1024 * 1024)
/* Slower uploads than this are cut off. */
#define Q36_SERVER_UPLOAD_MIN_RATE (64 * 1024)

#define Q36_TOOL_CALLS_START "<tool_call>"
#define Q36_TOOL_CALLS_END "</tool_call>"
#define Q36_INVOKE_START "<function="
#define Q36_INVOKE_END "</function>"
#define Q36_PARAM_START "<parameter="
#define Q36_PARAM_END "</parameter>"

static void stop_signal_handler(int sig) {
    (void)sig;
    if (g_stop_requested) _exit(130);
    g_stop_requested = 1;
    if (g_listen_fd >= 0) {
        int fd = (int)g_listen_fd;
        g_listen_fd = -1;
        close(fd);
    }
}

static void die(const char *msg) {
    fprintf(stderr, "q36-server: %s\n", msg);
    exit(1);
}

static void *xmalloc(size_t n) {
    void *p = malloc(n ? n : 1);
    if (!p) die("out of memory");
    return p;
}

static void *xrealloc(void *p, size_t n) {
    p = realloc(p, n ? n : 1);
    if (!p) die("out of memory");
    return p;
}

static char *xstrdup(const char *s) {
    size_t n = strlen(s);
    char *p = xmalloc(n + 1);
    memcpy(p, s, n + 1);
    return p;
}

static bool random_bytes(void *dst, size_t len) {
    unsigned char *p = dst;
    int fd = open("/dev/urandom", O_RDONLY);
    if (fd < 0) return false;
    while (len) {
        ssize_t n = read(fd, p, len);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) {
            close(fd);
            return false;
        }
        p += (size_t)n;
        len -= (size_t)n;
    }
    close(fd);
    return true;
}

static void responses_random_id(char *dst, size_t dstlen, const char *prefix) {
    unsigned char bytes[12];
    size_t pos = snprintf(dst, dstlen, "%s", prefix);
    static uint64_t fallback_ctr;
    if (pos >= dstlen) return;
    if (!random_bytes(bytes, sizeof(bytes))) {
        uint64_t a = ((uint64_t)time(NULL) << 32) ^ (uint64_t)getpid();
        uint32_t b = (uint32_t)(++fallback_ctr ^ (uint64_t)(uintptr_t)dst);
        memcpy(bytes, &a, sizeof(a));
        memcpy(bytes + sizeof(a), &b, sizeof(b));
    }
    static const char hex[] = "0123456789abcdef";
    for (size_t i = 0; i < sizeof(bytes) && pos + 1 < dstlen; i++) {
        dst[pos++] = hex[bytes[i] >> 4];
        if (pos + 1 < dstlen) dst[pos++] = hex[bytes[i] & 15];
    }
    dst[pos] = '\0';
}

static char *xstrndup(const char *s, size_t n) {
    char *p = xmalloc(n + 1);
    memcpy(p, s, n);
    p[n] = '\0';
    return p;
}

#include "q36_tool_json.h"

static bool json_int(const char **p, int *out) {
    double v = 0.0;
    if (!json_number(p, &v)) return false;
    if (!isfinite(v)) return false;
    if (v < 0) v = 0;
    if (v > INT_MAX) v = INT_MAX;
    *out = (int)v;
    return true;
}

static bool json_bool(const char **p, bool *out) {
    json_ws(p);
    if (json_lit(p, "true")) {
        *out = true;
        return true;
    }
    if (json_lit(p, "false")) {
        *out = false;
        return true;
    }
    return false;
}

#define SERVER_IMAGE_MARKER_BYTES 64

typedef struct {
    char marker[SERVER_IMAGE_MARKER_BYTES];
    uint8_t *encoded;
    size_t encoded_len;
} server_image_input;

typedef struct {
    server_image_input *v;
    size_t len;
    size_t cap;
} server_image_inputs;

static void server_image_inputs_free(server_image_inputs *images) {
    if (!images) return;
    for (size_t i = 0; i < images->len; i++) free(images->v[i].encoded);
    free(images->v);
    memset(images, 0, sizeof(*images));
}

static int base64_value(unsigned char c) {
    if (c >= 'A' && c <= 'Z') return c - 'A';
    if (c >= 'a' && c <= 'z') return 26 + c - 'a';
    if (c >= '0' && c <= '9') return 52 + c - '0';
    if (c == '+') return 62;
    if (c == '/') return 63;
    return -1;
}

static bool server_decode_base64(const char *src, uint8_t **out, size_t *out_len) {
    const size_t n = src ? strlen(src) : 0;
    if (n == 0 || (n & 3u) != 0 || n > 64u * 1024u * 1024u)
        return false;
    size_t cap = (n / 4u) * 3u;
    uint8_t *decoded = xmalloc(cap ? cap : 1);
    size_t used = 0;
    for (size_t i = 0; i < n; i += 4) {
        int a = base64_value((unsigned char)src[i]);
        int b = base64_value((unsigned char)src[i + 1]);
        bool pad2 = src[i + 2] == '=';
        bool pad3 = src[i + 3] == '=';
        int c = pad2 ? 0 : base64_value((unsigned char)src[i + 2]);
        int d = pad3 ? 0 : base64_value((unsigned char)src[i + 3]);
        if (a < 0 || b < 0 || c < 0 || d < 0 ||
            (pad2 && !pad3) || ((pad2 || pad3) && i + 4 != n)) {
            free(decoded);
            return false;
        }
        uint32_t bits = ((uint32_t)a << 18) | ((uint32_t)b << 12) |
                        ((uint32_t)c << 6) | (uint32_t)d;
        decoded[used++] = (uint8_t)(bits >> 16);
        if (!pad2) decoded[used++] = (uint8_t)(bits >> 8);
        if (!pad3) decoded[used++] = (uint8_t)bits;
    }
    *out = decoded;
    *out_len = used;
    return true;
}

static bool server_image_media_type(const char *media_type) {
    return media_type &&
           (!strcasecmp(media_type, "image/png") ||
            !strcasecmp(media_type, "image/jpeg") ||
            !strcasecmp(media_type, "image/jpg"));
}

static bool server_image_inputs_push_base64(server_image_inputs *images,
                                            const char *media_type,
                                            const char *base64,
                                            char marker[SERVER_IMAGE_MARKER_BYTES]) {
    if (!images || images->len >= 16 || !server_image_media_type(media_type)) return false;
    server_image_input image = {0};
    if (!server_decode_base64(base64, &image.encoded, &image.encoded_len))
        return false;
    unsigned char nonce[12];
    if (!random_bytes(nonce, sizeof(nonce))) {
        uint64_t fallback = (uint64_t)time(NULL) ^
                            ((uint64_t)getpid() << 32) ^
                            (uint64_t)(uintptr_t)images;
        memcpy(nonce, &fallback, sizeof(fallback));
        memset(nonce + sizeof(fallback), 0, sizeof(nonce) - sizeof(fallback));
    }
    static const char hex[] = "0123456789abcdef";
    size_t pos = (size_t)snprintf(image.marker, sizeof(image.marker),
                                  "\036" "Q36_IMAGE_");
    for (size_t i = 0; i < sizeof(nonce) && pos + 2 < sizeof(image.marker); i++) {
        image.marker[pos++] = hex[nonce[i] >> 4];
        image.marker[pos++] = hex[nonce[i] & 15];
    }
    image.marker[pos++] = '\x1f';
    image.marker[pos] = '\0';
    if (images->len == images->cap) {
        size_t cap = images->cap ? images->cap * 2 : 2;
        images->v = xrealloc(images->v, cap * sizeof(images->v[0]));
        images->cap = cap;
    }
    images->v[images->len++] = image;
    snprintf(marker, SERVER_IMAGE_MARKER_BYTES, "%s", image.marker);
    return true;
}

static bool server_image_inputs_push_data_uri(
        server_image_inputs *images, const char *uri,
        char marker[SERVER_IMAGE_MARKER_BYTES]) {
    static const char png[] = "data:image/png;base64,";
    static const char jpeg[] = "data:image/jpeg;base64,";
    static const char jpg[] = "data:image/jpg;base64,";
    if (!uri) return false;
    if (!strncmp(uri, png, sizeof(png) - 1))
        return server_image_inputs_push_base64(
            images, "image/png", uri + sizeof(png) - 1, marker);
    if (!strncmp(uri, jpeg, sizeof(jpeg) - 1))
        return server_image_inputs_push_base64(
            images, "image/jpeg", uri + sizeof(jpeg) - 1, marker);
    if (!strncmp(uri, jpg, sizeof(jpg) - 1))
        return server_image_inputs_push_base64(
            images, "image/jpg", uri + sizeof(jpg) - 1, marker);
    return false;
}

static void append_owned_text(char **dst, const char *text) {
    buf b = {0};
    buf_puts(&b, *dst ? *dst : "");
    buf_puts(&b, text ? text : "");
    free(*dst);
    *dst = buf_take(&b);
}

static bool json_content(const char **p, char **out) {
    json_ws(p);
    if (**p == '"') return json_string(p, out);
    if (json_lit(p, "null")) {
        *out = xstrdup("");
        return true;
    }
    if (**p != '[') {
        if (!json_skip_value(p)) return false;
        *out = xstrdup("");
        return true;
    }

    (*p)++;
    buf b = {0};
    json_ws(p);
    while (**p && **p != ']') {
        if (**p == '"') {
            char *s = NULL;
            if (!json_string(p, &s)) goto fail;
            buf_puts(&b, s);
            free(s);
        } else if (**p == '{') {
            (*p)++;
            json_ws(p);
            while (**p && **p != '}') {
                char *key = NULL;
                if (!json_string(p, &key)) goto fail;
                json_ws(p);
                if (**p != ':') {
                    free(key);
                    goto fail;
                }
                (*p)++;
                if (!strcmp(key, "text")) {
                    char *s = NULL;
                    if (!json_string(p, &s)) {
                        free(key);
                        goto fail;
                    }
                    buf_puts(&b, s);
                    free(s);
                } else if (!json_skip_value(p)) {
                    free(key);
                    goto fail;
                }
                free(key);
                json_ws(p);
                if (**p == ',') (*p)++;
                json_ws(p);
            }
            if (**p != '}') goto fail;
            (*p)++;
        } else if (!json_skip_value(p)) {
            goto fail;
        }
        json_ws(p);
        if (**p == ',') (*p)++;
        json_ws(p);
    }
    if (**p != ']') goto fail;
    (*p)++;
    *out = buf_take(&b);
    return true;
fail:
    buf_free(&b);
    return false;
}

static bool json_string_replace(const char **p, char **dst) {
    char *tmp = NULL;
    if (!json_string(p, &tmp)) return false;
    free(*dst);
    *dst = tmp;
    return true;
}

static bool json_raw_value_replace(const char **p, char **dst) {
    char *tmp = NULL;
    if (!json_raw_value(p, &tmp)) return false;
    free(*dst);
    *dst = tmp;
    return true;
}

static bool json_content_replace(const char **p, char **dst) {
    char *tmp = NULL;
    if (!json_content(p, &tmp)) return false;
    free(*dst);
    *dst = tmp;
    return true;
}

typedef enum {
    REQ_CHAT,
    REQ_COMPLETION,
} req_kind;

typedef enum {
    API_OPENAI,
    API_ANTHROPIC,
    API_RESPONSES,
} api_style;

static void random_tool_id(char *dst, size_t dstlen, api_style api) {
    static uint64_t fallback_ctr;
    unsigned char bytes[16];
    /* OpenClaw removes punctuation from Chat Completions IDs on replay. */
    const char *prefix = api == API_OPENAI ? "call" :
                         api == API_ANTHROPIC ? "toolu_" : "call_";
    size_t pos = snprintf(dst, dstlen, "%s", prefix);
    if (pos >= dstlen) return;

    if (!random_bytes(bytes, sizeof(bytes))) {
        uint64_t a = ((uint64_t)time(NULL) << 32) ^ (uint64_t)getpid();
        uint64_t b = ++fallback_ctr ^ (uint64_t)(uintptr_t)dst;
        memcpy(bytes, &a, sizeof(a));
        memcpy(bytes + sizeof(a), &b, sizeof(b));
    }

    static const char hex[] = "0123456789abcdef";
    for (size_t i = 0; i < sizeof(bytes) && pos + 2 < dstlen; i++) {
        dst[pos++] = hex[bytes[i] >> 4];
        dst[pos++] = hex[bytes[i] & 15];
    }
    dst[pos] = '\0';
}

typedef struct server server;
static void server_inference_lock(server *s);
static void server_inference_unlock(server *s);
typedef struct server_slot server_slot;

typedef struct {
    char *id;
    char *name;
    char *arguments;
} tool_call;

typedef struct {
    tool_call *v;
    int len;
    int cap;
    char *raw_tool_text;
    bool replay_empty_think;
} tool_calls;

typedef struct {
    int mem;
    int disk;
    int canonical;
    int missing_ids;
} tool_replay_stats;

typedef struct {
    char *name;
    bool is_string;
    bool is_boolean;
} tool_schema_property;

typedef struct {
    char *name;
    tool_schema_property *prop;
    int len;
    int cap;
} tool_schema_order;

typedef struct {
    tool_schema_order *v;
    int len;
    int cap;
} tool_schema_orders;

typedef struct {
    char *id, *text;
    size_t start, end;
} tool_result_span;

typedef struct {
    char *role;
    char *content;
    server_image_inputs images;
    char *reasoning;
    char *tool_call_id;
    tool_result_span *results;
    size_t result_count;
    int tool_errors; /* Consecutive failures at the end of this result group. */
    bool other_content;
    tool_calls calls;
} chat_msg;

typedef struct {
    chat_msg *v;
    int len;
    int cap;
} chat_msgs;

static void tool_memory_attach_to_messages(server *s, chat_msgs *msgs,
                                           tool_replay_stats *stats);
static bool tool_memory_has_id(server *s, const char *id);
static void kv_cache_restore_tool_memory_for_messages(server *s, const chat_msgs *msgs);

typedef struct {
    char **v;
    int len;
    int cap;
    size_t max_len;
} stop_list;

/* One request's measurements. Times come from now_sec(); zero means the
 * request ended before reaching that point. */
typedef struct {
    double queued, started;     /* Accepted, then taken by a session. */
    double prefill_start, prefill_end;
    double first_token, decode_end;
    int prompt, output, reasoning;
    int steps;                  /* Model steps. MTP can emit several tokens in one. */
    q36_loop_choice loop;
    const char *outcome;        /* Final finish reason, or a server_outcome name. */
} request_metrics;

typedef struct {
    size_t start, end;
    bool allow_empty_think;
} qwen_turn;

typedef struct {
    req_kind kind;
    api_style api;
    q36_tokens prompt;
    q36_vision_span *images;
    size_t image_count;
    server *image_owner;
    size_t embedding_count, embedding_bytes;
    unsigned image_hits;
    char *model;
    stop_list stops;
    char *raw_body;
    char *prompt_text;
    qwen_turn *qwen_turns;
    int qwen_turn_count;
    char **continuation_ids;
    size_t continuation_count;
    int native_tool_suffix;
    char *tool_schema_key;
    char *repeated_inkling_call;
    int reminder_tokens;
    tool_schema_orders tool_orders;
    int max_tokens;
    int cached_tokens;
    request_metrics metrics;
    q36_sampling_options sampling;
    float frequency_penalty;
    uint64_t seed;
    bool stream;
    bool stream_include_usage;
    bool ignore_eos;
    q36_think_mode think_mode;
    int thinking_budget;
    bool return_progress;       /* Send llama.cpp's prompt_progress chunks. */
    int loop_passes;            /* -1 follows the server's --loop. */
    char *loop_task;            /* Latest user text, for the automatic choice. */
    bool loop_new_message;
    bool has_tools;
    bool qwen38;
    bool preserve_thinking;
    bool prompt_preserves_reasoning;
    tool_replay_stats tool_replay;
} request;

static bool server_encode_image(server *s, request *r, const server_image_input *input,
                                q36_vision_embedding *out, char *err, size_t errlen);
static void server_release_images(request *r);

static void tool_call_free(tool_call *tc) {
    free(tc->id);
    free(tc->name);
    free(tc->arguments);
    memset(tc, 0, sizeof(*tc));
}

static void tool_calls_free(tool_calls *calls) {
    for (int i = 0; i < calls->len; i++) tool_call_free(&calls->v[i]);
    free(calls->raw_tool_text);
    free(calls->v);
    memset(calls, 0, sizeof(*calls));
}

static void tool_calls_push(tool_calls *calls, tool_call tc) {
    if (calls->len == calls->cap) {
        calls->cap = calls->cap ? calls->cap * 2 : 4;
        calls->v = xrealloc(calls->v, (size_t)calls->cap * sizeof(calls->v[0]));
    }
    calls->v[calls->len++] = tc;
}

static void chat_results_free(chat_msg *m) {
    for (size_t i = 0; i < m->result_count; i++) {
        free(m->results[i].id);
        free(m->results[i].text);
    }
    free(m->results);
}

static void chat_msg_free(chat_msg *m) {
    server_image_inputs_free(&m->images);
    free(m->role);
    free(m->content);
    free(m->reasoning);
    free(m->tool_call_id);
    chat_results_free(m);
    tool_calls_free(&m->calls);
    memset(m, 0, sizeof(*m));
}

static void chat_msgs_free(chat_msgs *msgs) {
    for (int i = 0; i < msgs->len; i++) chat_msg_free(&msgs->v[i]);
    free(msgs->v);
    memset(msgs, 0, sizeof(*msgs));
}

static void chat_msgs_push(chat_msgs *msgs, chat_msg msg) {
    if (msgs->len == msgs->cap) {
        msgs->cap = msgs->cap ? msgs->cap * 2 : 8;
        msgs->v = xrealloc(msgs->v, (size_t)msgs->cap * sizeof(msgs->v[0]));
    }
    msgs->v[msgs->len++] = msg;
}

static void tool_schema_order_free(tool_schema_order *o) {
    free(o->name);
    for (int i = 0; i < o->len; i++) free(o->prop[i].name);
    free(o->prop);
    memset(o, 0, sizeof(*o));
}

static void tool_schema_orders_free(tool_schema_orders *orders) {
    for (int i = 0; i < orders->len; i++) tool_schema_order_free(&orders->v[i]);
    free(orders->v);
    memset(orders, 0, sizeof(*orders));
}

static void tool_schema_order_prop_push(tool_schema_order *o, tool_schema_property prop) {
    if (o->len == o->cap) {
        o->cap = o->cap ? o->cap * 2 : 8;
        o->prop = xrealloc(o->prop, (size_t)o->cap * sizeof(o->prop[0]));
    }
    o->prop[o->len++] = prop;
}

static int tool_schema_orders_find_index(const tool_schema_orders *orders, const char *name) {
    if (!orders || !name) return -1;
    for (int i = 0; i < orders->len; i++) {
        if (orders->v[i].name && !strcmp(orders->v[i].name, name)) return i;
    }
    return -1;
}

static void tool_schema_orders_push(tool_schema_orders *orders, tool_schema_order order) {
    int idx = tool_schema_orders_find_index(orders, order.name);
    if (idx >= 0) {
        tool_schema_order_free(&orders->v[idx]);
        orders->v[idx] = order;
        return;
    }
    if (orders->len == orders->cap) {
        orders->cap = orders->cap ? orders->cap * 2 : 8;
        orders->v = xrealloc(orders->v, (size_t)orders->cap * sizeof(orders->v[0]));
    }
    orders->v[orders->len++] = order;
}

static const tool_schema_order *tool_schema_orders_find(const tool_schema_orders *orders, const char *name) {
    int idx = tool_schema_orders_find_index(orders, name);
    return idx >= 0 ? &orders->v[idx] : NULL;
}

static bool tool_schema_property_is_string(const tool_schema_order *order, const char *name) {
    for (int i = 0; order && i < order->len; i++) {
        if (!strcmp(order->prop[i].name, name)) return order->prop[i].is_string;
    }
    return false;
}

/* The model sometimes writes a Python literal for a boolean argument.
 * Clients reject the string "True", so use the JSON literal instead. */
static void tool_schema_fix_boolean(const tool_schema_order *order, const char *name, char *value) {
    bool boolean = false;
    for (int i = 0; order && name && i < order->len; i++)
        if (!strcmp(order->prop[i].name, name)) boolean = order->prop[i].is_boolean;
    if (!boolean || !value) return;
    while (isspace((unsigned char)*value)) value++;
    size_t n = strlen(value);
    while (n && isspace((unsigned char)value[n-1])) n--;
    if ((n == 4 && !memcmp(value, "True", 4)) || (n == 5 && !memcmp(value, "False", 5)))
        *value = (char)tolower((unsigned char)*value);
}

static void request_init(request *r, req_kind kind, int max_tokens) {
    memset(r, 0, sizeof(*r));
    r->kind = kind;
    r->api = API_OPENAI;
    r->model = xstrdup("qwen3.6-35b-a3b");
    r->max_tokens = max_tokens;
    r->think_mode = Q36_THINK_HIGH;
    r->preserve_thinking = true;
    r->loop_passes = -1;
}

static void request_set_model_profile(request *r, q36_engine *e) {
    free(r->model);
    r->model = xstrdup(q36_engine_model_name(e));
    r->qwen38 = q36_engine_is_qwen38(e);
    if (q36_engine_is_muse(e)) r->think_mode = Q36_THINK_XHIGH;
}

static bool request_validate_ignore_eos(const request *r, char *err, size_t errlen) {
    if (!r->ignore_eos || (r->sampling.temperature_set && r->sampling.temperature == 0.0f)) return true;
    snprintf(err, errlen, "ignore_eos requires an explicit temperature of 0");
    return false;
}

static void request_free(request *r) {
    q36_tokens_free(&r->prompt);
    server_release_images(r);
    free(r->images);
    free(r->model);
    for (int i = 0; i < r->stops.len; i++) free(r->stops.v[i]);
    free(r->stops.v);
    free(r->raw_body);
    free(r->prompt_text);
    free(r->qwen_turns);
    for (size_t i = 0; i < r->continuation_count; i++) free(r->continuation_ids[i]);
    free(r->continuation_ids);
    free(r->tool_schema_key);
    free(r->loop_task);
    free(r->repeated_inkling_call);
    tool_schema_orders_free(&r->tool_orders);
    memset(r, 0, sizeof(*r));
}

static q36_think_mode think_mode_from_enabled(bool enabled, q36_think_mode effort) {
    if (!enabled || effort == Q36_THINK_NONE) return Q36_THINK_NONE;
    return effort;
}

static q36_think_mode think_mode_from_budget(const request *r, q36_think_mode effort) {
    if (r->qwen38 && r->thinking_budget > 0 &&
        effort != Q36_THINK_NONE && effort != Q36_THINK_MAX)
        return q36_qwen38_mode_for_budget(r->thinking_budget);
    return effort;
}

static bool parse_reasoning_effort_name(const char *s, q36_think_mode *out) {
    if (!s || !*s) return false;
    if (!strcmp(s, "none") || !strcmp(s, "off")) {
        *out = Q36_THINK_NONE;
        return true;
    }
    if (!strcmp(s, "max")) {
        *out = Q36_THINK_MAX;
        return true;
    }
    if (!strcmp(s, "minimal")) *out = Q36_THINK_MINIMAL;
    else if (!strcmp(s, "low")) *out = Q36_THINK_LOW;
    else if (!strcmp(s, "medium")) *out = Q36_THINK_MEDIUM;
    else if (!strcmp(s, "high")) *out = Q36_THINK_HIGH;
    else if (!strcmp(s, "xhigh")) *out = Q36_THINK_XHIGH;
    else {
        unsigned level = 0;
        for (const char *p = s; *p; p++) {
            if (*p < '0' || *p > '9') return false;
            level = level * 10u + (unsigned)(*p - '0');
            if (level > 100) return false;
        }
        *out = !level ? Q36_THINK_NONE : level <= 33 ? Q36_THINK_LOW :
               level <= 66 ? Q36_THINK_MEDIUM : Q36_THINK_XHIGH;
    }
    return true;
}

static bool parse_reasoning_effort_value(const char **p, q36_think_mode *out) {
    json_ws(p);
    if (json_lit(p, "null")) return true;
    char *effort = NULL;
    if (!json_string(p, &effort)) return false;
    bool ok = parse_reasoning_effort_name(effort, out);
    free(effort);
    return ok;
}

typedef struct {
    bool specified;
    bool enabled;
} thinking_switch;

static bool parse_thinking_switch(const char **p, thinking_switch *sw) {
    if (!json_bool(p, &sw->enabled)) return false;
    sw->specified = true;
    return true;
}

/* All four request formats share the same sampling controls. */
static bool parse_sampling_option(const char **p, const char *name, request *r) {
    q36_sampling_options *o = &r->sampling;
    double v;
    if (!strcmp(name, "temperature")) {
        if (!json_number(p, &v)) return false;
        o->temperature = (float)v;
        o->temperature_set = true;
    } else if (!strcmp(name, "top_p")) {
        if (!json_number(p, &v)) return false;
        o->top_p = (float)v;
        o->top_p_set = true;
    } else if (!strcmp(name, "min_p")) {
        if (!json_number(p, &v)) return false;
        o->min_p = (float)v;
        o->min_p_set = true;
    } else if (!strcmp(name, "top_k")) {
        if (!json_int(p, &o->top_k)) return false;
        o->top_k_set = true;
    } else if (!strcmp(name, "presence_penalty")) {
        if (!json_number(p, &v) || v < -2 || v > 2) return false;
        o->presence_penalty = (float)v;
        o->presence_penalty_set = true;
    } else if (!strcmp(name, "frequency_penalty")) {
        if (!json_number(p, &v)) return false;
        r->frequency_penalty = (float)v;
    } else if (!strcmp(name, "return_progress")) {
        json_ws(p);
        return json_lit(p, "null") || json_bool(p, &r->return_progress);
    } else if (!strcmp(name, "loop_passes")) {
        json_ws(p);
        if (json_lit(p, "null")) return true;
        if (**p != '"') return json_int(p, &r->loop_passes) && r->loop_passes >= 1 && r->loop_passes <= Q36_LOOP_MAX;
        char *text = NULL;
        bool ok = json_string(p, &text) && q36_parse_loop(text, &r->loop_passes);
        free(text);
        return ok;
    } else {
        return json_skip_value(p);
    }
    return true;
}

/* Clients can send a switch and an effort in either order. Keep them
 * separate until we have the model, budget and complete message history. */
static bool parse_generation_option(const char **p, const char *name, request *r,
                                  thinking_switch *sw) {
    if (!strcmp(name, "reasoning_effort"))
        return parse_reasoning_effort_value(p, &r->think_mode);
    if (!strcmp(name, "think") || !strcmp(name, "enable_thinking"))
        return parse_thinking_switch(p, sw);

    bool thinking = !strcmp(name, "thinking");
    bool reasoning = !strcmp(name, "reasoning");
    bool kwargs = !strcmp(name, "chat_template_kwargs");
    bool output = r->api == API_ANTHROPIC && !strcmp(name, "output_config");
    if (!thinking && !reasoning && !kwargs && !output) return parse_sampling_option(p, name, r);

    json_ws(p);
    if (json_lit(p, "null")) return true;
    if (thinking && (**p == 't' || **p == 'f')) return parse_thinking_switch(p, sw);
    if (**p != '{') return (thinking || output) && json_skip_value(p);
    (*p)++;
    json_ws(p);
    while (**p && **p != '}') {
        char *key = NULL;
        if (!json_string(p, &key)) return false;
        json_ws(p);
        if (**p != ':') {
            free(key);
            return false;
        }
        (*p)++;
        bool ok;
        if ((kwargs && !strcmp(key, "enable_thinking")) ||
            (reasoning && !strcmp(key, "enabled"))) {
            ok = parse_thinking_switch(p, sw);
        } else if (kwargs && !strcmp(key, "preserve_thinking")) {
            ok = json_bool(p, &r->preserve_thinking);
        } else if ((kwargs && !strcmp(key, "reasoning_effort")) ||
                   ((reasoning || output) && !strcmp(key, "effort"))) {
            ok = parse_reasoning_effort_value(p, &r->think_mode);
        } else if (thinking && !strcmp(key, "type")) {
            char *type = NULL;
            ok = json_string(p, &type);
            if (ok && (!strcmp(type, "enabled") || !strcmp(type, "disabled"))) {
                sw->specified = true;
                sw->enabled = !strcmp(type, "enabled");
            }
            free(type);
        } else if (thinking && !strcmp(key, "budget_tokens")) {
            double value;
            ok = json_number(p, &value) && value >= 0 && value <= INT_MAX && value == (int)value;
            if (ok) r->thinking_budget = (int)value;
        } else {
            ok = json_skip_value(p);
        }
        free(key);
        if (!ok) return false;
        json_ws(p);
        if (**p == ',') (*p)++;
        json_ws(p);
    }
    if (**p != '}') return false;
    (*p)++;
    return true;
}

static void stop_list_clear(stop_list *stops) {
    for (int i = 0; i < stops->len; i++) free(stops->v[i]);
    stops->len = 0;
    stops->max_len = 0;
}

static void stop_list_push(stop_list *stops, char *s) {
    if (!s || !s[0]) {
        free(s);
        return;
    }
    if (stops->len == stops->cap) {
        stops->cap = stops->cap ? stops->cap * 2 : 4;
        stops->v = xrealloc(stops->v, (size_t)stops->cap * sizeof(stops->v[0]));
    }
    size_t n = strlen(s);
    if (n > stops->max_len) stops->max_len = n;
    stops->v[stops->len++] = s;
}

static bool parse_stop(const char **p, stop_list *out) {
    json_ws(p);
    stop_list_clear(out);
    if (**p == '"') {
        char *s = NULL;
        if (!json_string(p, &s)) return false;
        stop_list_push(out, s);
        return true;
    }
    if (**p != '[') return json_skip_value(p);
    (*p)++;
    json_ws(p);
    while (**p && **p != ']') {
        if (**p == '"') {
            char *s = NULL;
            if (!json_string(p, &s)) return false;
            stop_list_push(out, s);
        } else if (!json_skip_value(p)) {
            return false;
        }
        json_ws(p);
        if (**p == ',') (*p)++;
        json_ws(p);
    }
    if (**p != ']') return false;
    (*p)++;
    return true;
}

static bool stop_list_find_from(const stop_list *stops, const char *text,
                                size_t from, size_t *pos, size_t *len) {
    if (!stops->len || !text) return false;
    bool found = false;
    size_t best_pos = 0, best_len = 0;
    for (int i = 0; i < stops->len; i++) {
        const char *p = strstr(text + from, stops->v[i]);
        if (!p) continue;
        size_t ppos = (size_t)(p - text);
        size_t plen = strlen(stops->v[i]);
        if (!found || ppos < best_pos) {
            found = true;
            best_pos = ppos;
            best_len = plen;
        }
    }
    if (!found) return false;
    *pos = best_pos;
    *len = best_len;
    return true;
}

static size_t stop_list_stream_safe_len(const stop_list *stops, size_t text_len) {
    /* Streaming cannot emit the last max_stop_len-1 bytes yet: a stop sequence
     * may start there and finish in the next token.  The final flush releases
     * this small tail once generation ends without a stop hit. */
    if (!stops->len || stops->max_len <= 1) return text_len;
    const size_t hold = stops->max_len - 1;
    return text_len > hold ? text_len - hold : 0;
}

static int utf8_expected_len(unsigned char c) {
    if (c < 0x80) return 1;
    if (c >= 0xc2 && c <= 0xdf) return 2;
    if (c >= 0xe0 && c <= 0xef) return 3;
    if (c >= 0xf0 && c <= 0xf4) return 4;
    return 1;
}

/* Tokenizers can split a multi-byte UTF-8 character across two tokens.  If an
 * SSE delta ends at that boundary, some clients replace the incomplete byte
 * sequence with U+FFFD and later send the corrupted text back, destroying KV
 * cache prefix matches.  Hold only the trailing incomplete character; the next
 * generated token will complete it. */
static size_t utf8_stream_safe_len(const char *s, size_t start,
                                   size_t limit, bool final) {
    if (final || !s || limit <= start) return limit;

    size_t p = limit;
    int cont = 0;
    while (p > start && cont < 4 &&
           (((unsigned char)s[p - 1] & 0xc0) == 0x80))
    {
        p--;
        cont++;
    }

    if (p == limit) {
        return utf8_expected_len((unsigned char)s[limit - 1]) > 1 ?
               limit - 1 : limit;
    }
    if (p == start && (((unsigned char)s[p] & 0xc0) == 0x80)) return start;

    size_t lead = p - 1;
    int need = utf8_expected_len((unsigned char)s[lead]);
    return (limit - lead) < (size_t)need ? lead : limit;
}

static bool parse_stream_options(const char **p, bool *include_usage) {
    json_ws(p);
    if (**p != '{') return json_skip_value(p);
    (*p)++;
    json_ws(p);
    while (**p && **p != '}') {
        char *key = NULL;
        if (!json_string(p, &key)) return false;
        json_ws(p);
        if (**p != ':') {
            free(key);
            return false;
        }
        (*p)++;
        if (!strcmp(key, "include_usage")) {
            if (!json_bool(p, include_usage)) {
                free(key);
                return false;
            }
        } else if (!json_skip_value(p)) {
            free(key);
            return false;
        }
        free(key);
        json_ws(p);
        if (**p == ',') (*p)++;
        json_ws(p);
    }
    if (**p != '}') return false;
    (*p)++;
    return true;
}

static bool parse_function_call(const char **p, tool_call *tc) {
    json_ws(p);
    if (**p != '{') return false;
    (*p)++;
    json_ws(p);
    while (**p && **p != '}') {
        char *key = NULL;
        if (!json_string(p, &key)) goto bad;
        json_ws(p);
        if (**p != ':') {
            free(key);
            goto bad;
        }
        (*p)++;
        if (!strcmp(key, "name")) {
            if (!json_string_replace(p, &tc->name)) {
                free(key);
                goto bad;
            }
        } else if (!strcmp(key, "arguments")) {
            json_ws(p);
            if (**p == '"') {
                if (!json_string_replace(p, &tc->arguments)) {
                    free(key);
                    goto bad;
                }
            } else if (!json_raw_value_replace(p, &tc->arguments)) {
                free(key);
                goto bad;
            }
        } else if (!json_skip_value(p)) {
            free(key);
            goto bad;
        }
        free(key);
        json_ws(p);
        if (**p == ',') (*p)++;
        json_ws(p);
    }
    if (**p != '}') goto bad;
    (*p)++;
    return true;
bad:
    return false;
}

static bool parse_tool_calls_value(const char **p, tool_calls *calls) {
    json_ws(p);
    if (json_lit(p, "null")) return true;
    if (**p != '[') return false;
    (*p)++;
    json_ws(p);
    while (**p && **p != ']') {
        if (**p != '{') return false;
        (*p)++;
        tool_call tc = {0};
        json_ws(p);
        while (**p && **p != '}') {
            char *key = NULL;
            if (!json_string(p, &key)) goto bad;
            json_ws(p);
            if (**p != ':') {
                free(key);
                goto bad;
            }
            (*p)++;
            if (!strcmp(key, "id")) {
                if (!json_string_replace(p, &tc.id)) {
                    free(key);
                    goto bad;
                }
            } else if (!strcmp(key, "function")) {
                if (!parse_function_call(p, &tc)) {
                    free(key);
                    goto bad;
                }
            } else if (!json_skip_value(p)) {
                free(key);
                goto bad;
            }
            free(key);
            json_ws(p);
            if (**p == ',') (*p)++;
            json_ws(p);
        }
        if (**p != '}') goto bad;
        (*p)++;
        if (tc.name && tc.arguments) {
            tool_calls_push(calls, tc);
            memset(&tc, 0, sizeof(tc));
        }
        tool_call_free(&tc);
        json_ws(p);
        if (**p == ',') (*p)++;
        json_ws(p);
        continue;
bad:
        tool_call_free(&tc);
        return false;
    }
    if (**p != ']') return false;
    (*p)++;
    return true;
}

static char *openai_function_schema_from_tool(const char *raw) {
    const char *p = raw;
    json_ws(&p);
    if (*p != '{') return NULL;
    p++;
    json_ws(&p);
    while (*p && *p != '}') {
        char *key = NULL;
        char *value = NULL;
        if (!json_string(&p, &key)) return NULL;
        json_ws(&p);
        if (*p != ':') {
            free(key);
            return NULL;
        }
        p++;
        if (!strcmp(key, "function")) {
            free(key);
            if (!json_raw_value(&p, &value)) return NULL;
            return value;
        }
        free(key);
        if (!json_skip_value(&p)) return NULL;
        json_ws(&p);
        if (*p == ',') p++;
        json_ws(&p);
    }
    return NULL;
}

static char *qwen_tool_parameters(const char *schema);

static char *flat_function_schema_from_tool(const char *raw, bool qwen4) {
    const char *p = raw;
    json_ws(&p);
    if (*p != '{') return NULL;
    p++;
    char *name = NULL, *description = NULL, *parameters = NULL;
    json_ws(&p);
    while (*p && *p != '}') {
        char *key = NULL;
        if (!json_string(&p, &key)) goto done;
        json_ws(&p);
        if (*p != ':') {
            free(key);
            goto done;
        }
        p++;
        char **field = !strcmp(key, "name") ? &name :
                       !strcmp(key, "description") ? &description :
                       (!strcmp(key, "input_schema") || (qwen4 && !strcmp(key, "parameters"))) ?
                       &parameters : NULL;
        free(key);
        if (field ? !json_raw_value_replace(&p, field) : !json_skip_value(&p)) goto done;
        json_ws(&p);
        if (*p == ',') p++;
        json_ws(&p);
    }
    if (*p == '}' && name && parameters) {
        buf b = {0};
        buf_puts(&b, "{\"name\":");
        buf_puts(&b, name);
        if (description) {
            buf_puts(&b, ",\"description\":");
            buf_puts(&b, description);
        }
        buf_puts(&b, ",\"parameters\":");
        char *schema = qwen_tool_parameters(parameters);
        buf_puts(&b, schema);
        free(schema);
        buf_putc(&b, '}');
        free(name);
        free(description);
        free(parameters);
        return buf_take(&b);
    }
done:
    free(name);
    free(description);
    free(parameters);
    return NULL;
}

static bool tool_schema_type_is(const char *json, const char *expected) {
    const char *p = json;
    json_ws(&p);
    if (*p++ != '{') return false;
    json_ws(&p);
    while (*p && *p != '}') {
        char *key = NULL;
        if (!json_string(&p, &key)) return false;
        json_ws(&p);
        if (*p != ':') {
            free(key);
            return false;
        }
        p++;
        bool type = !strcmp(key, "type");
        free(key);
        json_ws(&p);
        if (type && *p == '"') {
            char *value = NULL;
            if (!json_string(&p, &value)) return false;
            bool match = !strcmp(value, expected);
            free(value);
            return match;
        }
        if (!json_skip_value(&p)) return false;
        json_ws(&p);
        if (*p == ',') p++;
        json_ws(&p);
    }
    return false;
}

static bool parse_schema_properties(const char *json, tool_schema_order *order) {
    const char *p = json;
    json_ws(&p);
    if (*p != '{') return false;
    p++;
    json_ws(&p);
    while (*p && *p != '}') {
        char *key = NULL;
        if (!json_string(&p, &key)) return false;
        json_ws(&p);
        if (*p != ':') {
            free(key);
            return false;
        }
        p++;
        if (!strcmp(key, "properties")) {
            free(key);
            json_ws(&p);
            if (*p != '{') return false;
            p++;
            json_ws(&p);
            while (*p && *p != '}') {
                char *prop = NULL;
                if (!json_string(&p, &prop)) return false;
                json_ws(&p);
                if (*p != ':') {
                    free(prop);
                    return false;
                }
                p++;
                char *schema = NULL;
                if (!json_raw_value(&p, &schema)) {
                    free(prop);
                    return false;
                }
                tool_schema_property property = {prop, tool_schema_type_is(schema, "string"),
                                                 tool_schema_type_is(schema, "boolean")};
                tool_schema_order_prop_push(order, property);
                free(schema);
                json_ws(&p);
                if (*p == ',') p++;
                json_ws(&p);
            }
            if (*p != '}') return false;
            p++;
        } else {
            free(key);
            if (!json_skip_value(&p)) return false;
        }
        json_ws(&p);
        if (*p == ',') p++;
        json_ws(&p);
    }
    return *p == '}';
}

static void tool_schema_orders_add_json(tool_schema_orders *orders, const char *json) {
    if (!orders || !json) return;
    const char *p = json;
    json_ws(&p);
    if (*p != '{') return;
    p++;
    tool_schema_order order = {0};
    json_ws(&p);
    while (*p && *p != '}') {
        char *key = NULL;
        if (!json_string(&p, &key)) goto done;
        json_ws(&p);
        if (*p != ':') {
            free(key);
            goto done;
        }
        p++;
        if (!strcmp(key, "name")) {
            if (!json_string_replace(&p, &order.name)) {
                free(key);
                goto done;
            }
        } else if (!strcmp(key, "input_schema") || !strcmp(key, "parameters")) {
            char *schema = NULL;
            if (!json_raw_value(&p, &schema)) {
                free(key);
                goto done;
            }
            parse_schema_properties(schema, &order);
            free(schema);
        } else if (!json_skip_value(&p)) {
            free(key);
            goto done;
        }
        free(key);
        json_ws(&p);
        if (*p == ',') p++;
        json_ws(&p);
    }
    if (order.name && order.len > 0) {
        tool_schema_orders_push(orders, order);
        memset(&order, 0, sizeof(order));
    }
done:
    tool_schema_order_free(&order);
}

/* Qwen expects name/description/parameters. API transport controls must not
 * change the function definition presented to the model. */
static bool parse_tools_value(const char **p, char **out, tool_schema_orders *orders, bool qwen4) {
    json_ws(p);
    if (json_lit(p, "null")) {
        *out = xstrdup("");
        return true;
    }
    if (**p != '[') return false;
    (*p)++;
    buf schemas = {0};

    json_ws(p);
    while (**p && **p != ']') {
        char *raw = NULL;
        if (!json_raw_value(p, &raw)) goto bad;
        char *function = openai_function_schema_from_tool(raw);
        if (!function) function = flat_function_schema_from_tool(raw, qwen4);
        const char *schema = function ? function : raw;
        if (schemas.len) buf_putc(&schemas, '\n');
        if (qwen4) buf_printf(&schemas, "{\"type\": \"function\", \"function\": %s}", schema);
        else buf_puts(&schemas, schema);
        tool_schema_orders_add_json(orders, schema);
        free(function);
        free(raw);
        json_ws(p);
        if (**p == ',') (*p)++;
        json_ws(p);
    }
    if (**p != ']') goto bad;
    (*p)++;
    *out = buf_take(&schemas);
    return true;
bad:
    buf_free(&schemas);
    return false;
}

static bool parse_image_url_value(const char **p, char **url) {
    json_ws(p);
    if (**p == '"') return json_string(p, url);
    if (**p != '{') return false;
    (*p)++;
    json_ws(p);
    while (**p && **p != '}') {
        char *key = NULL;
        if (!json_string(p, &key)) return false;
        json_ws(p);
        if (**p != ':') {
            free(key);
            return false;
        }
        (*p)++;
        bool ok = true;
        if (!strcmp(key, "url")) {
            char *next = NULL;
            ok = json_string(p, &next);
            if (ok) {
                free(*url);
                *url = next;
            }
        } else {
            ok = json_skip_value(p);
        }
        free(key);
        if (!ok) return false;
        json_ws(p);
        if (**p == ',') (*p)++;
        json_ws(p);
    }
    if (**p != '}') return false;
    (*p)++;
    return *url != NULL;
}

static bool parse_openai_content_object(const char **p, chat_msg *msg) {
    if (**p != '{') return false;
    (*p)++;
    char *type = NULL;
    char *text = NULL;
    char *image_url = NULL;
    json_ws(p);
    while (**p && **p != '}') {
        char *key = NULL;
        if (!json_string(p, &key)) goto bad;
        json_ws(p);
        if (**p != ':') {
            free(key);
            goto bad;
        }
        (*p)++;
        bool ok = true;
        if (!strcmp(key, "type"))
            ok = json_string_replace(p, &type);
        else if (!strcmp(key, "text"))
            ok = json_content_replace(p, &text);
        else if (!strcmp(key, "image_url")) {
            free(image_url);
            image_url = NULL;
            ok = parse_image_url_value(p, &image_url);
        } else
            ok = json_skip_value(p);
        free(key);
        if (!ok) goto bad;
        json_ws(p);
        if (**p == ',') (*p)++;
        json_ws(p);
    }
    if (**p != '}') goto bad;
    (*p)++;

    if (type && (!strcmp(type, "image_url") || !strcmp(type, "input_image"))) {
        char marker[SERVER_IMAGE_MARKER_BYTES];
        if (!server_image_inputs_push_data_uri(&msg->images, image_url, marker))
            goto bad;
        append_owned_text(&msg->content, marker);
    } else if (text) {
        append_owned_text(&msg->content, text);
    }
    free(type);
    free(text);
    free(image_url);
    return true;
bad:
    free(type);
    free(text);
    free(image_url);
    return false;
}

static bool parse_openai_content(const char **p, chat_msg *msg) {
    json_ws(p);
    if (**p == '"') {
        char *text = NULL;
        if (!json_string(p, &text)) return false;
        append_owned_text(&msg->content, text);
        free(text);
        return true;
    }
    if (json_lit(p, "null")) return true;
    if (**p != '[') return false;
    (*p)++;
    json_ws(p);
    while (**p && **p != ']') {
        if (**p == '"') {
            char *text = NULL;
            if (!json_string(p, &text)) return false;
            append_owned_text(&msg->content, text);
            free(text);
        } else if (**p == '{') {
            if (!parse_openai_content_object(p, msg)) return false;
        } else if (!json_skip_value(p)) {
            return false;
        }
        json_ws(p);
        if (**p == ',') (*p)++;
        json_ws(p);
    }
    if (**p != ']') return false;
    (*p)++;
    return true;
}

static bool parse_messages(const char **p, chat_msgs *msgs) {
    json_ws(p);
    if (**p != '[') return false;
    (*p)++;

    json_ws(p);
    while (**p && **p != ']') {
        if (**p != '{') return false;
        (*p)++;
        chat_msg msg = {0};
        int reasoning_rank = 0;
        json_ws(p);
        while (**p && **p != '}') {
            char *key = NULL;
            if (!json_string(p, &key)) goto fail;
            json_ws(p);
            if (**p != ':') {
                free(key);
                goto fail;
            }
            (*p)++;
            if (!strcmp(key, "role")) {
                if (!json_string_replace(p, &msg.role)) {
                    free(key);
                    goto fail;
                }
            } else if (!strcmp(key, "content")) {
                free(msg.content);
                msg.content = NULL;
                server_image_inputs_free(&msg.images);
                if (!parse_openai_content(p, &msg)) {
                    free(key);
                    goto fail;
                }
            } else if (!strcmp(key, "reasoning_content") ||
                       !strcmp(key, "thinking") ||
                       !strcmp(key, "reasoning")) {
                char *reasoning = NULL;
                int rank = !strcmp(key, "reasoning_content") ? 3 :
                           !strcmp(key, "thinking") ? 2 : 1;
                if (!json_content_replace(p, &reasoning)) {
                    free(key);
                    goto fail;
                }
                if (rank > reasoning_rank) {
                    free(msg.reasoning);
                    msg.reasoning = reasoning;
                    reasoning_rank = rank;
                } else {
                    free(reasoning);
                }
            } else if (!strcmp(key, "tool_call_id")) {
                if (!json_string_replace(p, &msg.tool_call_id)) {
                    free(key);
                    goto fail;
                }
            } else if (!strcmp(key, "tool_calls")) {
                tool_calls_free(&msg.calls);
                if (!parse_tool_calls_value(p, &msg.calls)) {
                    free(key);
                    goto fail;
                }
            } else if (!json_skip_value(p)) {
                free(key);
                goto fail;
            }
            free(key);
            json_ws(p);
            if (**p == ',') (*p)++;
            json_ws(p);
        }
        if (**p != '}') goto fail;
        (*p)++;
        if (!msg.role) msg.role = xstrdup("user");
        if (!msg.content) msg.content = xstrdup("");
        if (msg.images.len && strcmp(msg.role, "user") && strcmp(msg.role, "tool")) goto fail;
        chat_msgs_push(msgs, msg);
        memset(&msg, 0, sizeof(msg));
        json_ws(p);
        if (**p == ',') (*p)++;
        json_ws(p);
        continue;
fail:
        chat_msg_free(&msg);
        return false;
    }
    if (**p != ']') return false;
    (*p)++;
    return true;
}

static void append_xml_text_escaped(buf *b, const char *s) {
    for (s = s ? s : ""; *s; s++) {
        if (*s == '&') buf_puts(b, "&amp;");
        else if (*s == '<') buf_puts(b, "&lt;");
        else if (*s == '>') buf_puts(b, "&gt;");
        else buf_putc(b, *s);
    }
}

static bool append_anthropic_block_content(buf *dst, const char *text) {
    if (!text || !text[0]) return true;
    buf_puts(dst, text);
    return true;
}

static bool parse_anthropic_image_source(const char **p,
                                         char **source_type,
                                         char **media_type,
                                         char **data) {
    json_ws(p);
    if (**p != '{') return false;
    (*p)++;
    json_ws(p);
    while (**p && **p != '}') {
        char *key = NULL;
        if (!json_string(p, &key)) return false;
        json_ws(p);
        if (**p != ':') {
            free(key);
            return false;
        }
        (*p)++;
        bool ok;
        if (!strcmp(key, "type"))
            ok = json_string_replace(p, source_type);
        else if (!strcmp(key, "media_type"))
            ok = json_string_replace(p, media_type);
        else if (!strcmp(key, "data"))
            ok = json_string_replace(p, data);
        else
            ok = json_skip_value(p);
        free(key);
        if (!ok) return false;
        json_ws(p);
        if (**p == ',') (*p)++;
        json_ws(p);
    }
    if (**p != '}') return false;
    (*p)++;
    return true;
}

/* Anthropic content is block-structured, while the engine consumes one compact
 * chat_msg per role.  Parsing collapses text/thinking into strings, converts
 * assistant tool_use blocks to tool_calls, and keeps tool_result blocks as
 * escaped text because Q36 sees tool results in its chat template. */
static bool parse_anthropic_content_mode(const char **p, chat_msg *msg, bool allow_tools);
static char *chat_content_text(const char *s, bool *thinking);

static bool parse_anthropic_content_block(const char **p, chat_msg *msg, bool allow_tools) {
    if (**p != '{') return false;
    (*p)++;
    char *type = NULL;
    char *text = NULL;
    char *thinking = NULL;
    char *id = NULL;
    char *name = NULL;
    char *input = NULL;
    char *tool_result = NULL;
    bool is_error = false;
    chat_msg result = {0};
    char *source_type = NULL;
    char *media_type = NULL;
    char *image_data = NULL;

    json_ws(p);
    while (**p && **p != '}') {
        char *key = NULL;
        if (!json_string(p, &key)) goto bad;
        json_ws(p);
        if (**p != ':') {
            free(key);
            goto bad;
        }
        (*p)++;
        if (!strcmp(key, "type")) {
            if (!json_string_replace(p, &type)) {
                free(key);
                goto bad;
            }
        } else if (!strcmp(key, "text")) {
            if (!json_content_replace(p, &text)) {
                free(key);
                goto bad;
            }
        } else if (!strcmp(key, "thinking")) {
            if (!json_content_replace(p, &thinking)) {
                free(key);
                goto bad;
            }
        } else if (!strcmp(key, "id") || !strcmp(key, "tool_use_id")) {
            if (!json_string_replace(p, &id)) {
                free(key);
                goto bad;
            }
        } else if (!strcmp(key, "name")) {
            if (!json_string_replace(p, &name)) {
                free(key);
                goto bad;
            }
        } else if (!strcmp(key, "input")) {
            if (!json_raw_value_replace(p, &input)) {
                free(key);
                goto bad;
            }
        } else if (!strcmp(key, "content")) {
            if (!json_raw_value_replace(p, &tool_result)) {
                free(key);
                goto bad;
            }
        } else if (!strcmp(key, "is_error")) {
            if (!json_bool(p, &is_error)) {
                free(key);
                goto bad;
            }
        } else if (!strcmp(key, "source")) {
            if (!parse_anthropic_image_source(p, &source_type, &media_type, &image_data)) {
                free(key);
                goto bad;
            }
        } else if (!json_skip_value(p)) {
            free(key);
            goto bad;
        }
        free(key);
        json_ws(p);
        if (**p == ',') (*p)++;
        json_ws(p);
    }
    if (**p != '}') goto bad;
    (*p)++;

    if (!allow_tools && (!type || (strcmp(type, "text") && strcmp(type, "image")))) goto bad;
    if (!type || strcmp(type, "tool_result")) msg->other_content = true;
    if (type && !strcmp(type, "tool_use")) {
        tool_call tc = {0};
        tc.id = id ? xstrdup(id) : NULL;
        tc.name = name ? xstrdup(name) : xstrdup("");
        tc.arguments = input ? xstrdup(input) : xstrdup("{}");
        tool_calls_push(&msg->calls, tc);
    } else if (type && !strcmp(type, "tool_result")) {
        msg->tool_errors = is_error ? msg->tool_errors + 1 : 0;
        if (!id || !id[0]) msg->other_content = true;
        const char *nested = tool_result ? tool_result : "\"\"";
        if (!parse_anthropic_content_mode(&nested, &result, false)) goto bad;
        buf b = {0};
        buf_puts(&b, msg->content ? msg->content : "");
        size_t start = b.len;
        buf_puts(&b, "<tool_response>\n");
        char *trimmed = chat_content_text(result.content, NULL);
        append_xml_text_escaped(&b, trimmed);
        free(trimmed);
        for (size_t i = 0; i < result.images.len; i++) {
            if (msg->images.len == msg->images.cap) {
                msg->images.cap = msg->images.cap ? msg->images.cap * 2 : 2;
                msg->images.v = xrealloc(msg->images.v, msg->images.cap * sizeof(msg->images.v[0]));
            }
            msg->images.v[msg->images.len++] = result.images.v[i];
            memset(&result.images.v[i], 0, sizeof(result.images.v[i]));
        }
        buf_puts(&b, "\n</tool_response>");
        if (id && *id) {
            msg->results = xrealloc(msg->results, (msg->result_count + 1) * sizeof(*msg->results));
            msg->results[msg->result_count++] = (tool_result_span){
                .id = xstrdup(id), .text = xstrdup(result.content ? result.content : ""), .start = start, .end = b.len
            };
        }
        free(msg->content);
        msg->content = buf_take(&b);
    } else if (type && !strcmp(type, "image")) {
        char marker[SERVER_IMAGE_MARKER_BYTES];
        if (!source_type || strcmp(source_type, "base64") ||
            !server_image_inputs_push_base64(&msg->images, media_type, image_data, marker)) goto bad;
        append_owned_text(&msg->content, marker);
    } else {
        if (text) {
            buf b = {0};
            buf_puts(&b, msg->content ? msg->content : "");
            append_anthropic_block_content(&b, text);
            free(msg->content);
            msg->content = buf_take(&b);
        }
        if (thinking) {
            buf b = {0};
            buf_puts(&b, msg->reasoning ? msg->reasoning : "");
            append_anthropic_block_content(&b, thinking);
            free(msg->reasoning);
            msg->reasoning = buf_take(&b);
        }
    }

    free(type);
    free(text);
    free(thinking);
    free(id);
    free(name);
    free(input);
    free(tool_result);
    chat_msg_free(&result);
    free(source_type);
    free(media_type);
    free(image_data);
    return true;
bad:
    free(type);
    free(text);
    free(thinking);
    free(id);
    free(name);
    free(input);
    free(tool_result);
    chat_msg_free(&result);
    free(source_type);
    free(media_type);
    free(image_data);
    return false;
}

static bool parse_anthropic_content_mode(const char **p, chat_msg *msg, bool allow_tools) {
    json_ws(p);
    if (**p == '"') {
        msg->other_content = true;
        return json_string(p, &msg->content);
    }
    if (json_lit(p, "null")) {
        msg->content = xstrdup("");
        return true;
    }
    if (**p != '[') return json_skip_value(p);
    (*p)++;
    json_ws(p);
    while (**p && **p != ']') {
        if (**p == '"') {
            msg->other_content = true;
            char *s = NULL;
            if (!json_string(p, &s)) return false;
            buf b = {0};
            buf_puts(&b, msg->content ? msg->content : "");
            buf_puts(&b, s);
            free(msg->content);
            msg->content = buf_take(&b);
            free(s);
        } else if (**p == '{') {
            if (!parse_anthropic_content_block(p, msg, allow_tools)) return false;
        } else if (!json_skip_value(p)) {
            return false;
        }
        json_ws(p);
        if (**p == ',') (*p)++;
        json_ws(p);
    }
    if (**p != ']') return false;
    (*p)++;
    if (!msg->content) msg->content = xstrdup("");
    return true;
}

static bool parse_anthropic_content(const char **p, chat_msg *msg) {
    return parse_anthropic_content_mode(p, msg, true);
}

static bool parse_anthropic_messages(const char **p, chat_msgs *msgs) {
    json_ws(p);
    if (**p != '[') return false;
    (*p)++;

    json_ws(p);
    while (**p && **p != ']') {
        if (**p != '{') return false;
        (*p)++;
        chat_msg msg = {0};
        json_ws(p);
        while (**p && **p != '}') {
            char *key = NULL;
            if (!json_string(p, &key)) goto fail;
            json_ws(p);
            if (**p != ':') {
                free(key);
                goto fail;
            }
            (*p)++;
            if (!strcmp(key, "role")) {
                if (!json_string_replace(p, &msg.role)) {
                    free(key);
                    goto fail;
                }
            } else if (!strcmp(key, "content")) {
                chat_msg parsed = {0};
                parsed.role = msg.role ? xstrdup(msg.role) : NULL;
                if (!parse_anthropic_content(p, &parsed)) {
                    chat_msg_free(&parsed);
                    free(key);
                    goto fail;
                }
                free(msg.content);
                free(msg.reasoning);
                tool_calls_free(&msg.calls);
                server_image_inputs_free(&msg.images);
                chat_results_free(&msg);
                msg.results = parsed.results;
                msg.result_count = parsed.result_count;
                msg.tool_errors = parsed.tool_errors;
                msg.other_content = parsed.other_content;
                parsed.results = NULL;
                parsed.result_count = 0;
                msg.images = parsed.images;
                memset(&parsed.images, 0, sizeof(parsed.images));
                msg.content = parsed.content;
                msg.reasoning = parsed.reasoning;
                msg.calls = parsed.calls;
                parsed.content = NULL;
                parsed.reasoning = NULL;
                memset(&parsed.calls, 0, sizeof(parsed.calls));
                chat_msg_free(&parsed);
            } else if (!json_skip_value(p)) {
                free(key);
                goto fail;
            }
            free(key);
            json_ws(p);
            if (**p == ',') (*p)++;
            json_ws(p);
        }
        if (**p != '}') goto fail;
        (*p)++;
        if (!msg.role) msg.role = xstrdup("user");
        if (!msg.content) msg.content = xstrdup("");
        if ((msg.images.len && strcmp(msg.role, "user")) ||
            (msg.calls.len && strcmp(msg.role, "assistant"))) goto fail;
        chat_msgs_push(msgs, msg);
        memset(&msg, 0, sizeof(msg));
        json_ws(p);
        if (**p == ',') (*p)++;
        json_ws(p);
        continue;
fail:
        chat_msg_free(&msg);
        return false;
    }
    if (**p != ']') return false;
    (*p)++;
    return true;
}

static bool anthropic_system_part_is_private(const char *s) {
    return s && !strncmp(s, "x-anthropic-", 12);
}

static void append_anthropic_system_part(buf *b, const char *s) {
    if (!s || !s[0] || anthropic_system_part_is_private(s)) return;
    if (b->len && b->ptr[b->len - 1] != '\n') buf_putc(b, '\n');
    buf_puts(b, s);
}

static bool parse_anthropic_system_object(const char **p, buf *out) {
    if (**p != '{') return false;
    (*p)++;
    json_ws(p);
    while (**p && **p != '}') {
        char *key = NULL;
        if (!json_string(p, &key)) return false;
        json_ws(p);
        if (**p != ':') {
            free(key);
            return false;
        }
        (*p)++;
        if (!strcmp(key, "text")) {
            char *text = NULL;
            if (!json_string(p, &text)) {
                free(key);
                return false;
            }
            append_anthropic_system_part(out, text);
            free(text);
        } else if (!json_skip_value(p)) {
            free(key);
            return false;
        }
        free(key);
        json_ws(p);
        if (**p == ',') (*p)++;
        json_ws(p);
    }
    if (**p != '}') return false;
    (*p)++;
    return true;
}

static bool parse_anthropic_system(const char **p, char **out) {
    json_ws(p);
    buf b = {0};
    if (**p == '"') {
        char *text = NULL;
        if (!json_string(p, &text)) return false;
        append_anthropic_system_part(&b, text);
        free(text);
        *out = buf_take(&b);
        return true;
    }
    if (json_lit(p, "null")) {
        *out = xstrdup("");
        return true;
    }
    if (**p != '[') {
        if (!json_skip_value(p)) return false;
        *out = xstrdup("");
        return true;
    }
    (*p)++;
    json_ws(p);
    while (**p && **p != ']') {
        if (**p == '"') {
            char *text = NULL;
            if (!json_string(p, &text)) goto bad;
            append_anthropic_system_part(&b, text);
            free(text);
        } else if (**p == '{') {
            if (!parse_anthropic_system_object(p, &b)) goto bad;
        } else if (!json_skip_value(p)) {
            goto bad;
        }
        json_ws(p);
        if (**p == ',') (*p)++;
        json_ws(p);
    }
    if (**p != ']') goto bad;
    (*p)++;
    *out = buf_take(&b);
    return true;
bad:
    buf_free(&b);
    return false;
}

static void append_tools_prompt_text(buf *b, const char *tool_schemas) {
    if (!tool_schemas || !tool_schemas[0]) return;
    buf_puts(b,
        "# Tools\n\nYou have access to the following functions:\n\n<tools>\n");
    buf_puts(b, tool_schemas);
    buf_puts(b,
        "\n</tools>\n\n"
        "If you choose to call a function ONLY reply in the following format with NO suffix:\n\n"
        "<tool_call>\n"
        "<function=example_function_name>\n"
        "<parameter=example_parameter_1>\nvalue_1\n</parameter>\n"
        "<parameter=example_parameter_2>\n"
        "This is the value for the second parameter\nthat can span\nmultiple lines\n"
        "</parameter>\n"
        "</function>\n"
        "</tool_call>\n\n"
        "<IMPORTANT>\n"
        "Reminder:\n"
        "- You can use the <think></think> block to plan your next tool call OR to synthesize data and formulate your final response to the user.\n"
        "- ALL explanation and reasoning MUST be placed strictly inside the <think></think> block.\n"
        "- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags.\n"
        "- If you choose to call a tool, you MUST output the <tool_call> block IMMEDIATELY after thinking, with NO conversational text before it.\n"
        "- The <tool_call> and <function> tags MUST be at the very beginning of a new line, with NO spaces or indentation before them.\n"
        "- To call multiple functions, output a separate, completely closed <tool_call></tool_call> block for EACH function. Do NOT nest <tool_call> blocks.\n"
        "- If you have all necessary data, provide your final answer directly to the user without any tool call.\n"
        "</IMPORTANT>");
}


static void append_json_arg_pair(buf *b, const json_arg *arg) {
    json_escape(b, arg->key);
    buf_puts(b, ":");
    if (arg->is_string) json_escape(b, arg->value);
    else buf_puts(b, arg->value);
}

static char *qwen_tool_parameters(const char *schema) {
    /* Use the same native schema layout as OpenAI function definitions. */
    static const char *keys[] = {"type", "required", "properties"};
    json_args args = {0};
    if (!json_args_parse(schema, &args)) return xstrdup(schema);
    buf b = {0};
    buf_putc(&b, '{');
    bool wrote = false;
    for (size_t i = 0; i < sizeof(keys) / sizeof(*keys); i++) {
        int idx = json_args_find_unused(&args, keys[i]);
        if (idx < 0) continue;
        if (wrote) buf_putc(&b, ',');
        append_json_arg_pair(&b, &args.v[idx]);
        args.v[idx].used = true;
        wrote = true;
    }
    for (int i = 0; i < args.len; i++) {
        if (args.v[i].used) continue;
        if (wrote) buf_putc(&b, ',');
        append_json_arg_pair(&b, &args.v[i]);
        wrote = true;
    }
    buf_putc(&b, '}');
    json_args_free(&args);
    return buf_take(&b);
}

static void append_json_object_or_empty(buf *b, const char *json) {
    json_args args = {0};
    if (!json_args_parse(json, &args)) {
        buf_puts(b, "{}");
        return;
    }
    buf_putc(b, '{');
    bool wrote = false;
    for (int i = 0; i < args.len; i++) {
        if (wrote) buf_putc(b, ',');
        append_json_arg_pair(b, &args.v[i]);
        wrote = true;
    }
    buf_putc(b, '}');
    json_args_free(&args);
}

static void append_qwen_arguments(buf *b, const char *json,
                                  const tool_schema_order *order) {
    json_args args = {0};
    if (!json_args_parse(json, &args)) {
        if (json && json[0]) buf_puts(b, json);
        return;
    }
    if (order) {
        for (int i = 0; i < order->len; i++) {
            int idx = json_args_find_unused(&args, order->prop[i].name);
            if (idx < 0) continue;
            append_qwen_parameter(b, &args.v[idx]);
            args.v[idx].used = true;
        }
    }
    for (int i = 0; i < args.len; i++) {
        if (!args.v[i].used) append_qwen_parameter(b, &args.v[i]);
    }
    json_args_free(&args);
}

static void append_qwen_tool_calls_text(buf *b, const tool_calls *calls,
                                        const tool_schema_orders *orders,
                                        bool content_nonempty) {
    if (!calls || calls->len == 0) return;
    if (calls->raw_tool_text && calls->raw_tool_text[0]) {
        if (content_nonempty) buf_puts(b, "\n\n");
        buf_puts(b, calls->raw_tool_text);
        return;
    }
    for (int i = 0; i < calls->len; i++) {
        const tool_call *tc = &calls->v[i];
        const tool_schema_order *order = tool_schema_orders_find(orders, tc->name);
        if (i) buf_putc(b, '\n');
        else if (content_nonempty) buf_puts(b, "\n\n");
        buf_puts(b, "<tool_call>\n<function=");
        buf_puts(b, tc->name ? tc->name : "");
        buf_puts(b, ">\n");
        append_qwen_arguments(b, tc->arguments, order);
        buf_puts(b, "</function>\n</tool_call>");
    }
}

static bool role_is_system(const char *role) {
    return !strcmp(role, "system") || !strcmp(role, "developer");
}

static void buf_puts_trimmed(buf *b, const char *s) {
    const char *start = s ? s : "";
    const char *end = start + strlen(start);
    while (start < end && isspace((unsigned char)*start)) start++;
    while (end > start && isspace((unsigned char)end[-1])) end--;
    buf_append(b, start, (size_t)(end - start));
}

static bool text_has_trimmed_content(const char *s) {
    for (s = s ? s : ""; *s; s++) {
        if (!isspace((unsigned char)*s)) return true;
    }
    return false;
}

static char *chat_content_text(const char *s, bool *thinking) {
    static const char think_off[] = "<|think_off|>";
    static const char think_on[] = "<|think_on|>";
    const char *remove = NULL;
    size_t remove_len = 0;

    s = s ? s : "";
    if (thinking && strstr(s, think_off)) {
        *thinking = false;
        remove = think_off;
        remove_len = sizeof(think_off) - 1;
    } else if (thinking && strstr(s, think_on)) {
        *thinking = true;
        remove = think_on;
        remove_len = sizeof(think_on) - 1;
    }

    buf out = {0};
    while (remove) {
        const char *p = strstr(s, remove);
        if (!p) break;
        buf_append(&out, s, (size_t)(p - s));
        s = p + remove_len;
    }
    buf_puts(&out, s);

    char *raw = buf_take(&out);
    const char *start = raw;
    const char *end = raw + strlen(raw);
    while (start < end && isspace((unsigned char)*start)) start++;
    while (end > start && isspace((unsigned char)end[-1])) end--;
    char *trimmed = xstrndup(start, (size_t)(end - start));
    free(raw);
    return trimmed;
}

static bool ascii_contains_ci(const char *s, const char *needle) {
    size_t n = strlen(needle);
    if (!n) return true;
    for (; *s; s++) {
        size_t i = 0;
        while (i < n && s[i] &&
               tolower((unsigned char)s[i]) == tolower((unsigned char)needle[i])) i++;
        if (i == n) return true;
    }
    return false;
}

static bool tool_response_is_error(const char *content) {
    char head[121];
    content = content ? content : "";
    size_t len = strlen(content);
    size_t head_len = len < sizeof(head) - 1 ? len : sizeof(head) - 1;
    for (size_t i = 0; i < head_len; i++)
        head[i] = (char)tolower((unsigned char)content[i]);
    head[head_len] = '\0';

    bool code = ascii_contains_ci(content, "throw new ") ||
                ascii_contains_ci(content, "throw error") ||
                ascii_contains_ci(content, "console.error") ||
                ascii_contains_ci(content, "logger.error") ||
                ascii_contains_ci(content, "logging.error") ||
                strstr(head, "import ") || strstr(head, "def ") ||
                strstr(head, "function ");
    if (code) return false;

    bool exit_zero = strstr(head, "exit code: 0") ||
                     strstr(head, "process exited with code 0");
    bool error_ok = strstr(head, "\"error\": null") ||
                    strstr(head, "\"error\":null") ||
                    strstr(head, "\"error\": false") ||
                    strstr(head, "\"error\":false") ||
                    strstr(head, "\"error\": \"\"") ||
                    strstr(head, "\"error\":\"\"");
    bool strong = (strstr(head, "\"error\":") && !error_ok) ||
                  strstr(head, "\"status\": \"error\"") ||
                  strstr(head, "\"status\":\"error\"") ||
                  strstr(head, "traceback (most recent call last):") ||
                  strstr(head, "command not found") ||
                  strstr(head, "invalid syntax") || strstr(head, "fatal:") ||
                  ((strstr(head, "exit code: ") ||
                    strstr(head, "process exited with code")) && !exit_zero) ||
                  !strncmp(head, "exception:", 10) ||
                  !strncmp(head, "failed to ", 10);
    bool weak = strstr(head, "error:") || strstr(head, "err!");
    bool weak_suppressed = strstr(head, "$ ") || strstr(head, "took ") || len >= 600;
    return strong || (weak && !weak_suppressed);
}

static void append_tool_error_warning(buf *out, int failures) {
    if (failures >= 2) {
        buf_printf(out,
            "\n\n⚠️ SYSTEM WARNING: %d consecutive tool errors detected. "
            "Your previous approach is incorrect. You MUST use a fundamentally "
            "different approach or corrected arguments. "
            "Do not repeat the failed call with unchanged arguments. "
            "Check the original request and successful earlier results before retrying.", failures);
    } else if (failures == 1) {
        buf_puts(out,
            "\n\n⚠️ SYSTEM WARNING: The previous tool call returned an error. "
            "Diagnose the failure and retry with completely corrected arguments.");
    }
}

static int last_chat_query(const chat_msgs *msgs) {
    static const char open[] = "<tool_response>";
    static const char close[] = "</tool_response>";
    for (int i = msgs->len - 1; i >= 0; i--) {
        const chat_msg *m = &msgs->v[i];
        if (strcmp(m->role, "user")) continue;
        const char *start = m->content ? m->content : "";
        const char *end = start + strlen(start);
        while (start < end && isspace((unsigned char)*start)) start++;
        while (end > start && isspace((unsigned char)end[-1])) end--;
        bool tool_result = (size_t)(end - start) >= sizeof(open) + sizeof(close) - 2 &&
                           !memcmp(start, open, sizeof(open) - 1) &&
                           !memcmp(end - (sizeof(close) - 1), close, sizeof(close) - 1);
        if (!tool_result) return i;
    }
    return -1;
}

static void resolve_request_thinking(q36_engine *e, request *r, chat_msgs *msgs,
                                     thinking_switch sw, int ctx_size) {
    bool enabled = sw.specified ? sw.enabled : strcmp(r->model, "qwen3.6-35b-a3b-nothink") != 0;
    /* Resolve and remove inline switches before model-specific rendering.
     * Tool results can quote these strings and have offsets into content. */
    for (int i = 0; i < msgs->len; i++) {
        chat_msg *m = &msgs->v[i];
        if (!role_is_system(m->role) && strcmp(m->role, "user")) continue;
        if (m->result_count || !m->content || !strstr(m->content, "<|think_")) continue;
        char *plain = chat_content_text(m->content, &enabled);
        free(m->content);
        m->content = plain;
    }
    q36_think_mode effort = think_mode_from_budget(r, r->think_mode);
    effort = q36_model_think_mode(e, effort);
    r->think_mode = q36_think_mode_for_context(think_mode_from_enabled(enabled, effort), ctx_size);
    q36_apply_sampling_defaults(e, r->think_mode, &r->sampling);
}

static char *leading_system_content(const chat_msgs *msgs, int *count) {
    buf out = {0};
    *count = 0;
    while (*count < msgs->len && role_is_system(msgs->v[*count].role)) {
        char *part = chat_content_text(msgs->v[*count].content, NULL);
        if (text_has_trimmed_content(part)) {
            if (out.len) buf_puts(&out, "\n\n");
            buf_puts(&out, part);
        }
        free(part);
        (*count)++;
    }
    return buf_take(&out);
}

static char *assistant_message_parts(const chat_msg *m, char **reasoning_out) {
    static const char *ends[] = {
        "\n</think>", "\n</thinking>", "\n</ think>", "\n</think >",
    };
    const char *content = m->content ? m->content : "";
    if (text_has_trimmed_content(m->reasoning)) {
        *reasoning_out = chat_content_text(m->reasoning, NULL);
        const char *end = NULL;
        size_t end_len = 0;
        if (!strncmp(content, "<think>", 7)) {
            end = strstr(content, "</think>");
            end_len = 8;
        } else if (!strncmp(content, "<thinking>", 10)) {
            end = strstr(content, "</thinking>");
            end_len = 11;
        } else if (!strncmp(content, "</think>", 8)) {
            end = content;
            end_len = 8;
        } else if (!strncmp(content, "</thinking>", 11)) {
            end = content;
            end_len = 11;
        }
        if (end) content = end + end_len;
        return chat_content_text(content, NULL);
    }

    const char *end = NULL;
    const char *tag = NULL;
    if (!strncmp(content, "</think>", 8)) {
        end = content;
        tag = "</think>";
    } else if (!strncmp(content, "</thinking>", 11)) {
        end = content;
        tag = "</thinking>";
    } else if (!strncmp(content, "<think>", 7) && strstr(content, "</think>")) {
        end = strstr(content, "</think>");
        tag = "</think>";
    } else if (!strncmp(content, "<thinking>", 10) && strstr(content, "</thinking>")) {
        end = strstr(content, "</thinking>");
        tag = "</thinking>";
    }
    for (size_t i = 0; i < sizeof(ends) / sizeof(ends[0]); i++) {
        const char *p = strstr(content, ends[i]);
        if (p && (!end || p < end)) {
            end = p;
            tag = ends[i];
        }
    }
    if (!end) {
        *reasoning_out = xstrdup("");
        return chat_content_text(content, NULL);
    }

    const char *start = content;
    const char *open = strstr(content, strstr(tag, "thinking") ? "<thinking>" : "<think>");
    if (open && open < end) start = open + (strstr(tag, "thinking") ? 10 : 7);
    *reasoning_out = xstrndup(start, (size_t)(end - start));
    char *trimmed_reasoning = chat_content_text(*reasoning_out, NULL);
    free(*reasoning_out);
    *reasoning_out = trimmed_reasoning;
    return chat_content_text(end + strlen(tag), NULL);
}

static const char qwen_empty_think[] = "<think>\n\n</think>\n\n";

static char *render_qwen_chat_prompt_text(request *r, const chat_msgs *msgs,
                                          const char *tool_schemas) {
    q36_think_mode think_mode = r->think_mode;
    const char *reasoning_instruction = r->qwen38 ? q36_qwen38_effort_instruction(think_mode) : NULL;
    bool thinking = q36_think_mode_enabled(think_mode);
    int last_query = last_chat_query(msgs);
    int failures = 0;

    buf out = {0};
    if (think_mode == Q36_THINK_MAX) buf_puts(&out, q36_think_max_prefix());
    int system_head = 0;
    char *first_content = leading_system_content(msgs, &system_head);
    bool has_tools = tool_schemas && tool_schemas[0];
    bool has_content = text_has_trimmed_content(first_content);
    if (has_tools || has_content || reasoning_instruction) {
        buf_puts(&out, "<|im_start|>system\n");
        if (reasoning_instruction) {
            buf_puts(&out, reasoning_instruction);
            if (has_tools || has_content) buf_puts(&out, "\n\n");
        }
        if (has_tools) {
            append_tools_prompt_text(&out, tool_schemas);
            if (has_content) buf_puts(&out, "\n\n");
        }
        if (has_content) buf_puts(&out, first_content);
        buf_puts(&out, "<|im_end|>\n");
    }
    free(first_content);

    for (int i = 0; i < msgs->len; i++) {
        const chat_msg *m = &msgs->v[i];
        if (role_is_system(m->role)) {
            if (i < system_head) continue;
            char *content = chat_content_text(m->content, NULL);
            buf_puts(&out, "<|im_start|>system\n");
            buf_puts(&out, content);
            buf_puts(&out, "<|im_end|>\n");
            free(content);
        } else if (!strcmp(m->role, "user")) {
            char *content = chat_content_text(m->content, NULL);
            buf_puts(&out, "<|im_start|>user\n");
            buf_puts(&out, content);
            if (m->result_count && !m->other_content) {
                failures = m->tool_errors == (int)m->result_count ?
                           failures + m->tool_errors : m->tool_errors;
                append_tool_error_warning(&out, failures);
            } else {
                failures = 0;
            }
            buf_puts(&out, "<|im_end|>\n");
            free(content);
        } else if (!strcmp(m->role, "tool") || !strcmp(m->role, "function")) {
            bool first = i == 0 || (strcmp(msgs->v[i - 1].role, "tool") &&
                                    strcmp(msgs->v[i - 1].role, "function"));
            bool last = i + 1 == msgs->len ||
                        (strcmp(msgs->v[i + 1].role, "tool") &&
                         strcmp(msgs->v[i + 1].role, "function"));
            char *content = chat_content_text(m->content, NULL);
            failures = tool_response_is_error(content) ? failures + 1 : 0;
            if (first) buf_puts(&out, "<|im_start|>user");
            buf_puts(&out, "\n<tool_response>\n");
            buf_puts(&out, content);
            append_tool_error_warning(&out, failures);
            buf_puts(&out, "\n</tool_response>");
            if (last) buf_puts(&out, "<|im_end|>\n");
            free(content);
        } else if (!strcmp(m->role, "assistant")) {
            char *reasoning = NULL;
            char *content = assistant_message_parts(m, &reasoning);
            bool keep_reasoning = (r->preserve_thinking || i > last_query) &&
                                  text_has_trimmed_content(reasoning);
            bool content_nonempty = text_has_trimmed_content(content);
            buf_puts(&out, "<|im_start|>assistant\n");
            size_t start = out.len;
            if (keep_reasoning) {
                buf_puts(&out, "<think>\n");
                buf_puts(&out, reasoning);
                buf_puts(&out, "\n</think>\n\n");
            }
            if (!keep_reasoning && m->calls.replay_empty_think)
                buf_puts(&out, qwen_empty_think);
            buf_puts(&out, content);
            append_qwen_tool_calls_text(&out, &m->calls, &r->tool_orders,
                                        content_nonempty);
            if (r->qwen_turns) {
                r->qwen_turns[r->qwen_turn_count++] = (qwen_turn){
                    start, out.len, !keep_reasoning && !m->calls.len && content_nonempty
                };
            } else if (r->preserve_thinking && m->calls.raw_tool_text && !r->images &&
                       i + 1 < msgs->len) {
                /* Only turns following an exact tool replay can use this fallback. */
                r->qwen_turns = xmalloc((size_t)(msgs->len - i - 1) * sizeof(qwen_turn));
            }
            buf_puts(&out, "<|im_end|>\n");
            free(reasoning);
            free(content);
        } else {
            char *content = chat_content_text(m->content, NULL);
            buf_puts(&out, "<|im_start|>user\n[");
            buf_puts(&out, m->role);
            buf_puts(&out, "]: ");
            buf_puts(&out, content);
            buf_puts(&out, "<|im_end|>\n");
            free(content);
        }
    }

    buf_puts(&out, "<|im_start|>assistant\n");
    if (!thinking) buf_puts(&out, qwen_empty_think);
    else buf_puts(&out, "<think>\n");
    return buf_take(&out);
}

#ifdef Q36_SERVER_TEST
static char *render_chat_prompt_text_model(const chat_msgs *msgs,
                                           const char *tool_schemas,
                                           const tool_schema_orders *tool_orders,
                                           q36_think_mode think_mode,
                                           bool qwen38,
                                           bool preserve_thinking) {
    request r = {.think_mode=think_mode, .qwen38=qwen38, .preserve_thinking=preserve_thinking};
    if (tool_orders) r.tool_orders = *tool_orders;
    char *text = render_qwen_chat_prompt_text(&r, msgs, tool_schemas);
    free(r.qwen_turns);
    return text;
}

static char *render_chat_prompt_text(const chat_msgs *msgs, const char *tool_schemas,
                                     const tool_schema_orders *tool_orders,
                                     q36_think_mode think_mode) {
    return render_chat_prompt_text_model(msgs, tool_schemas, tool_orders, think_mode, false, true);
}
#endif

static bool chat_prompt_preserves_reasoning(const chat_msgs *msgs,
                                            bool preserve_thinking) {
    if (preserve_thinking) return true;
    int last_query = last_chat_query(msgs);
    for (int i = last_query + 1; i < msgs->len; i++) {
        if (!strcmp(msgs->v[i].role, "assistant")) return true;
    }
    return false;
}

/* The API parsers are intentionally selective JSON parsers: they keep only
 * fields that affect model semantics, rendering, streaming, or cache keys, and
 * skip extension fields.  The output is always a rendered Q36 chat/completion
 * prompt plus the small amount of protocol state needed to translate the reply. */
static char *render_tokens_text(q36_engine *engine, const q36_tokens *tokens, size_t *out_len);

static void request_note_tool_continuation(request *r, const chat_msgs *msgs,
                                           const char *schemas) {
    r->tool_schema_key = xstrdup(schemas ? schemas : "");
    size_t count = 0;
    for (int i = 0; i < msgs->len; i++) {
        const chat_msg *m = &msgs->v[i];
        if (!strcmp(m->role, "tool") && m->tool_call_id && m->tool_call_id[0]) count++;
        else if (r->api == API_ANTHROPIC && !strcmp(m->role, "user") &&
                 m->result_count && !m->other_content) count += m->result_count;
        else return;
    }
    if (!count || count > 16) return;
    r->continuation_ids = xmalloc(count * sizeof(char *));
    for (int i = 0; i < msgs->len; i++) {
        const chat_msg *m = &msgs->v[i];
        if (!strcmp(m->role, "tool"))
            r->continuation_ids[r->continuation_count++] = xstrdup(m->tool_call_id);
        else for (size_t k = 0; k < m->result_count; k++)
            r->continuation_ids[r->continuation_count++] = xstrdup(m->results[k].id);
    }
}

static void append_inkling_call_json(buf *out, const tool_call *tc) {
    buf_puts(out, "{\"name\":");
    json_escape(out, tc->name ? tc->name : "");
    buf_puts(out, ",\"args\":");
    append_json_object_or_empty(out, tc->arguments);
    buf_putc(out, '}');
}

static const char *inkling_single_result(const chat_msg *m, const char *id) {
    if (!id || !*id || m->images.len) return NULL;
    if (!strcmp(m->role, "tool") && m->tool_call_id && !strcmp(m->tool_call_id, id))
        return m->content;
    if (!strcmp(m->role, "user") && !m->other_content && m->result_count == 1 &&
        m->results[0].id && !strcmp(m->results[0].id, id)) return m->results[0].text;
    return NULL;
}

static char *inkling_repeated_tool(const chat_msgs *msgs) {
    if (msgs->len < 4) return NULL;
    const chat_msg *m = msgs->v + msgs->len - 4;
    if (strcmp(m[0].role, "assistant") || strcmp(m[2].role, "assistant") ||
        m[0].calls.len != 1 || m[2].calls.len != 1) return NULL;
    const tool_call *a = &m[0].calls.v[0], *b = &m[2].calls.v[0];
    if (!a->name || !b->name || strcmp(a->name, b->name)) return NULL;
    const char *first = inkling_single_result(&m[1], a->id);
    const char *last = inkling_single_result(&m[3], b->id);
    if (!first || !last || strcmp(first, last)) return NULL;
    buf aj = {0}, bj = {0};
    append_inkling_call_json(&aj, a);
    append_inkling_call_json(&bj, b);
    char *call = !strcmp(aj.ptr, bj.ptr) ? inkling_call_xml(b->name, bj.ptr) : NULL;
    buf_free(&aj);
    buf_free(&bj);
    return call;
}

static bool inkling_tool_frame(const char *text) {
    return text && !strncmp(text, "<|message_model|>", strlen("<|message_model|>"));
}

static void append_inkling_assistant(buf *out, const char *content, const char *reasoning,
                                     const tool_calls *calls, bool preserve_thinking) {
    if (preserve_thinking && !text_has_trimmed_content(content) &&
        !text_has_trimmed_content(reasoning) && inkling_tool_frame(calls->raw_tool_text)) {
        buf_puts(out, calls->raw_tool_text);
        buf_puts(out, "<|content_model_end_sampling|>");
        return;
    }
    if (!preserve_thinking) reasoning = NULL;
    if (reasoning && *reasoning)
        buf_printf(out, "<|message_model|><|content_thinking|>%s<|end_message|>", reasoning);
    if ((content && *content) || (!calls->len && (!reasoning || !*reasoning)))
        buf_printf(out, "<|message_model|><|content_text|>%s<|end_message|>", content ? content : "");
    for (int i = 0; i < calls->len; i++) {
        const tool_call *tc = &calls->v[i];
        const char *name = tc->name ? tc->name : "";
        buf_printf(out, "<|message_model|>%s<|content_invoke_tool_json|>", name);
        append_inkling_call_json(out, tc);
        buf_puts(out, "<|end_message|>");
    }
    buf_puts(out, "<|content_model_end_sampling|>");
}

static const char *chat_tool_name(const chat_msgs *msgs, int before, const char *id) {
    if (id) for (int i = before - 1; i >= 0; i--)
        for (int j = 0; j < msgs->v[i].calls.len; j++) {
            const tool_call *tc = &msgs->v[i].calls.v[j];
            if (tc->id && !strcmp(tc->id, id)) return tc->name;
        }
    return "";
}

static void render_inkling_image_parts(q36_engine *e, q36_tokens *tokens,
                                       const chat_msg *m, const char *text,
                                       size_t len, const char *tool_name) {
    const char *end = text + len;
    for (size_t i = 0; i <= m->images.len; i++) {
        const char *part_end = end;
        const char *marker = i < m->images.len ? m->images.v[i].marker : NULL;
        if (marker) {
            part_end = strstr(text, marker);
            if (!part_end || part_end >= end) continue;
        }
        if (part_end > text) {
            char *part = xstrndup(text, (size_t)(part_end - text));
            if (tool_name) inkling_append_result(e, tokens, tool_name, part);
            else q36_chat_append_message(e, tokens, "user", part);
            free(part);
        }
        if (!marker) break;
        // The multimodal tokenizer replaces this marker with the image content and end tokens.
        if (tool_name) inkling_append_tool_header(e, tokens, tool_name);
        else q36_tokenize_rendered_chat(e, "<|message_user|>", tokens);
        q36_tokenize_text(e, marker, tokens);
        text = part_end + strlen(marker);
    }
}

enum { SERVER_MAX_PROMPT_IMAGES = 16 };

typedef struct {
    server_image_input **inputs;
    q36_vision_embedding *embeddings;
    size_t count;
    char *err;
    size_t errlen;
} chat_images;

static bool append_chat_content(q36_engine *e, request *r, const char *role,
                                const char *text, chat_images *images) {
    if (!text) text = "";
    size_t first = r->image_count, n = 0;
    const char *parts[SERVER_MAX_PROMPT_IMAGES+1];
    while (images && first+n < images->count) {
        const char *marker = images->inputs[first+n]->marker;
        const char *end = strstr(text, marker);
        if (!end) break;
        parts[n++] = xstrndup(text, (size_t)(end-text));
        text = end+strlen(marker);
    }
    if (!n) {
        if (role) q36_chat_append_message(e, &r->prompt, role, text);
        else q36_tokenize_text(e, text, &r->prompt);
        return true;
    }
    parts[n] = text;
    bool ok = true;
    if (role) {
        ok = q36_chat_append_multimodal_message(e, &r->prompt, role, parts,
                images->embeddings+first, n, r->images+first, images->err, images->errlen);
    } else {
        for (size_t i = 0; i <= n; i++) {
            q36_tokenize_text(e, parts[i], &r->prompt);
            if (i < n && !q36_prompt_append_vision(e, &r->prompt, r->images+first+i,
                    images->embeddings+first+i, images->err, images->errlen)) {
                ok = false;
                break;
            }
        }
    }
    for (size_t i = 0; i < n; i++) {
        free((void *)parts[i]);
        if (r->images[first+i].embedding.data) r->image_count++;
    }
    return ok;
}

static void qwen4_chat_header(q36_engine *e,request *r,const char *tools) {
    buf header = {0};
    buf_printf(&header,"Reasoning effort is set to %s.",q36_qwen4_effort(r->think_mode));
    if (tools && *tools) {
        buf_puts(&header,"\n\n# Tools\n\nYou may call one or more functions to assist with the user query."
                         "\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n");
        buf_puts(&header,tools);
        buf_puts(&header,"\n</tools>\n\nIf you choose to call a function, use exactly this format:\n");
    }
    q36_tokenize_rendered_chat(e,"<|im_start|>system\n",&r->prompt);
    q36_tokenize_text(e,header.ptr,&r->prompt);
    buf_free(&header);
    /* Teach the same delimiters used by assistant turns. Tool descriptions
     * come from the client and must stay ordinary text. */
    if (tools && *tools)
        q36_tokenize_rendered_chat(e,"<tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n"
                                    "{parameter-value}\n</parameter>\n</function>\n</tool_call>",&r->prompt);
    q36_tokenize_rendered_chat(e,"<|im_end|>\n",&r->prompt);
}

static char *render_token_chat(q36_engine *e, request *r, const chat_msgs *msgs,
                               const char *tools, chat_images *images) {
    bool nano=q36_engine_is_nemochonk(e);
    if (nano) {
        q36_chat_begin_mode(e,&r->prompt,r->think_mode);
        for (int i=0;i<msgs->len;i++) {
            const chat_msg *m=msgs->v+i;
            if (!strcmp(m->role,"system") || !strcmp(m->role,"developer"))
                q36_chat_append_message(e,&r->prompt,"system",m->content);
        }
        nano_append_tools(e,&r->prompt,tools);
    } else qwen4_chat_header(e,r,tools);
    if (r->continuation_count) r->native_tool_suffix = r->prompt.len;
    int last_query = last_chat_query(msgs);
    for (int i = 0; i < msgs->len; i++) {
        const chat_msg *m = msgs->v+i;
        if (nano && (!strcmp(m->role,"system") || !strcmp(m->role,"developer"))) continue;
        if (!strcmp(m->role,"assistant")) {
            char *reasoning = NULL, *content = assistant_message_parts(m,&reasoning);
            bool keep=r->preserve_thinking || i>last_query;
            if (!nano || (keep && reasoning && *reasoning)) {
                q36_tokenize_rendered_chat(e,nano ? "[THINK]" : "<|im_start|>assistant\n<think>",&r->prompt);
                if (keep) q36_tokenize_text(e,reasoning,&r->prompt);
                q36_tokenize_rendered_chat(e,nano ? "[/THINK]" : "</think>",&r->prompt);
            }
            bool ok = append_chat_content(e, r, NULL, content, images);
            free(content);
            free(reasoning);
            if (!ok) return NULL;
            /* Clients reserialize structured arguments. Keep the sampled
             * whitespace for known calls so the image prefix stays usable. */
            if (nano) {
                for (int j=0;j<m->calls.len;j++) {
                    const tool_call *tc=m->calls.v+j;
                    q36_tokenize_rendered_chat(e,"[TOOL_CALLS]",&r->prompt);
                    q36_tokenize_text(e,tc->name,&r->prompt);
                    q36_tokenize_rendered_chat(e,"[ARGS]",&r->prompt);
                    q36_tokenize_text(e,tc->arguments ? tc->arguments : "{}",&r->prompt);
                }
            } else if (m->calls.raw_tool_text) {
                q36_tokenize_rendered_chat(e,m->calls.raw_tool_text,&r->prompt);
            } else for (int j = 0; j < m->calls.len; j++) {
                const tool_call *tc = m->calls.v+j;
                buf body = {0};
                buf_printf(&body,"\n<function=%s>\n",tc->name ? tc->name : "");
                append_qwen_arguments(&body,tc->arguments,NULL);
                buf_puts(&body,"</function>\n");
                q36_tokenize_rendered_chat(e,"<tool_call>",&r->prompt);
                q36_tokenize_text(e,body.ptr,&r->prompt);
                q36_tokenize_rendered_chat(e,"</tool_call>",&r->prompt);
                buf_free(&body);
            }
            q36_tokenize_rendered_chat(e,nano ? "</s>" : "<|im_end|>\n",&r->prompt);
        } else if (m->result_count) {
            size_t pos = 0;
            for (size_t j = 0; j < m->result_count; j++) {
                const tool_result_span *span = m->results+j;
                if (pos < span->start) {
                    char *part = xstrndup(m->content+pos,span->start-pos);
                    bool ok = !text_has_trimmed_content(part) ||
                              append_chat_content(e,r,"user",part,images);
                    free(part);
                    if (!ok) return NULL;
                }
                if (!append_chat_content(e,r,"tool",span->text,images)) return NULL;
                pos = span->end;
            }
            if (text_has_trimmed_content(m->content+pos) &&
                !append_chat_content(e,r,"user",m->content+pos,images)) return NULL;
        } else if (!append_chat_content(e,r,m->role,m->content,images)) return NULL;
    }
    int shift=q36_chat_append_assistant_prefix(e,&r->prompt,r->think_mode);
    for (size_t j=0;j<r->image_count;j++) r->images[j].token_start+=shift;
    return render_tokens_text(e,&r->prompt,NULL);
}

static bool muse_append_call(q36_engine *e,q36_tokens *t,const tool_call *tc,bool last) {
    json_args args={0};
    if (!muse_tool_name(tc->name) || !json_args_parse(tc->arguments,&args)) return false;
    buf body={0};
    buf_printf(&body,"<atem:function_calls>\n<atem:invoke name=\"%s\">\n",tc->name);
    for (int j=0;j<args.len;j++) {
        if (!muse_tool_name(args.v[j].key)) {
            json_args_free(&args);
            buf_free(&body);
            return false;
        }
        buf_printf(&body,"<atem:parameter name=\"%s\">%s</atem:parameter>\n",
                   args.v[j].key,args.v[j].value);
    }
    buf_puts(&body,"</atem:invoke>\n</atem:function_calls>");
    q36_tokenize_rendered_chat(e,"<|start|>assistant to=",t);
    q36_tokenize_text(e,tc->name,t);
    q36_tokenize_rendered_chat(e,"<|message|>",t);
    q36_tokenize_text(e,body.ptr,t);
    q36_tokenize_rendered_chat(e,last ? "<|eot|>" : "<|eom|>",t);
    json_args_free(&args);
    buf_free(&body);
    return true;
}

static bool muse_append_result(q36_engine *e,request *r,const char *name,const char *text,
                               chat_images *images) {
    muse_result_begin(e,&r->prompt,name);
    if (!append_chat_content(e,r,NULL,text,images)) return false;
    muse_result_end(e,&r->prompt);
    return true;
}

static char *render_muse_chat(q36_engine *e,request *r,const chat_msgs *msgs,
                              const char *tools,chat_images *images) {
    q36_tokens *t=&r->prompt;
    q36_chat_begin_mode(e,t,r->think_mode);
    int i=0;
    if (tools && *tools) {
        buf sys={0};
        while (i<msgs->len && role_is_system(msgs->v[i].role)) {
            buf_puts(&sys,msgs->v[i++].content);
            buf_puts(&sys,"\n\n");
        }
        muse_tool_prompt(&sys,tools);
        q36_chat_append_message(e,t,"system",sys.ptr);
        buf_free(&sys);
        const char *first=r->tool_orders.len ? r->tool_orders.v[0].name : "tool";
        q36_muse_prepare_system(e,t,r->think_mode,first);
    }
    if (r->continuation_count) r->native_tool_suffix=t->len;
    for (;i<msgs->len;i++) {
        const chat_msg *m=msgs->v+i;
        if (!strcmp(m->role,"assistant")) {
            const char *raw=m->calls.raw_tool_text;
            if (r->preserve_thinking && m->calls.len==1 && raw && !strncmp(raw," to=",4)) {
                q36_tokenize_rendered_chat(e,"<|start|>assistant",t);
                q36_tokenize_rendered_chat(e,raw,t);
                q36_tokens_push(t,q36_token_eos(e));
                continue;
            }
            if (r->preserve_thinking && m->reasoning && *m->reasoning) {
                q36_tokenize_rendered_chat(e,"<|start|>assistant to=self<|message|>",t);
                q36_tokenize_text(e,m->reasoning,t);
                q36_tokenize_rendered_chat(e,"<|eom|>",t);
            }
            if (!m->calls.len) {
                if (!append_chat_content(e,r,m->role,m->content,images)) return NULL;
                continue;
            }
            if (m->content && *m->content) {
                q36_tokenize_rendered_chat(e,"<|start|>assistant to=commentary<|message|>",t);
                q36_tokenize_text(e,m->content,t);
                q36_tokenize_rendered_chat(e,"<|eom|>",t);
            }
            for (int k=0;k<m->calls.len;k++)
                if (!muse_append_call(e,t,m->calls.v+k,k+1==m->calls.len)) return NULL;
        } else if (!strcmp(m->role,"tool") || !strcmp(m->role,"function")) {
            const char *name=chat_tool_name(msgs,i,m->tool_call_id);
            if (!muse_append_result(e,r,name,m->content,images)) return NULL;
        } else if (m->result_count && !strcmp(m->role,"user")) {
            size_t pos=0;
            for (size_t j=0;j<m->result_count;j++) {
                const tool_result_span *span=m->results+j;
                if (pos<span->start) {
                    char *part=xstrndup(m->content+pos,span->start-pos);
                    bool ok=!text_has_trimmed_content(part) || append_chat_content(e,r,"user",part,images);
                    free(part);
                    if (!ok) return NULL;
                }
                if (!muse_append_result(e,r,chat_tool_name(msgs,i,span->id),span->text,images))
                    return NULL;
                pos=span->end;
            }
            if (text_has_trimmed_content(m->content+pos) &&
                !append_chat_content(e,r,"user",m->content+pos,images)) return NULL;
        } else if (!append_chat_content(e,r,m->role,m->content,images)) return NULL;
    }
    int shift=q36_chat_append_assistant_prefix(e,t,r->think_mode);
    if (r->native_tool_suffix) r->native_tool_suffix+=shift;
    for (size_t j=0;j<r->image_count;j++) r->images[j].token_start+=shift;
    return render_tokens_text(e,t,NULL);
}

static char *render_request_chat(q36_engine *e, request *r,
                                 const chat_msgs *msgs, const char *tools, chat_images *images) {
    if (q36_engine_is_qwen4(e) || q36_engine_is_nemochonk(e)) return render_token_chat(e,r,msgs,tools,images);
    if (q36_engine_is_muse(e)) return render_muse_chat(e,r,msgs,tools,images);
    if (!q36_engine_is_inkling(e)) return render_qwen_chat_prompt_text(r,msgs,tools);
    q36_tokens tokens = {0};
    inkling_append_tools(e, &tokens, tools);
    for (int i = 0; i < msgs->len; i++) {
        const chat_msg *m = &msgs->v[i];
        if (!strcmp(m->role, "assistant")) {
            buf frame = {0};
            append_inkling_assistant(&frame, m->content, m->reasoning, &m->calls, r->preserve_thinking);
            q36_tokenize_rendered_chat(e, frame.ptr, &tokens);
            buf_free(&frame);
        } else if (!strcmp(m->role, "tool") || !strcmp(m->role, "function")) {
            const char *name = chat_tool_name(msgs, i, m->tool_call_id);
            if (m->images.len)
                render_inkling_image_parts(e, &tokens, m, m->content, strlen(m->content), name);
            else inkling_append_result(e, &tokens, name, m->content);
        } else if (m->result_count && !strcmp(m->role, "user")) {
            size_t pos = 0;
            for (size_t k = 0; k < m->result_count; k++) {
                const tool_result_span *result = &m->results[k];
                if (result->start > pos) {
                    if (m->images.len) render_inkling_image_parts(e, &tokens, m, m->content + pos,
                                                                  result->start - pos, NULL);
                    else {
                        char *part = xstrndup(m->content + pos, result->start - pos);
                        if (text_has_trimmed_content(part)) q36_chat_append_message(e, &tokens, "user", part);
                        free(part);
                    }
                }
                const char *name = chat_tool_name(msgs, i, result->id);
                if (m->images.len)
                    render_inkling_image_parts(e, &tokens, m, result->text, strlen(result->text), name);
                else inkling_append_result(e, &tokens, name, result->text);
                pos = result->end;
            }
            if (m->images.len)
                render_inkling_image_parts(e, &tokens, m, m->content + pos, strlen(m->content + pos), NULL);
            else if (text_has_trimmed_content(m->content + pos))
                q36_chat_append_message(e, &tokens, "user", m->content + pos);
        } else if (m->images.len && !strcmp(m->role, "user")) {
            render_inkling_image_parts(e, &tokens, m, m->content, strlen(m->content), NULL);
        } else {
            q36_chat_append_message(e, &tokens, m->role, m->content);
        }
    }
    if (r->has_tools) r->repeated_inkling_call = inkling_repeated_tool(msgs);
    if (r->repeated_inkling_call) {
        int before = tokens.len;
        q36_chat_append_message(e, &tokens, "system",
            "The last two identical tool calls returned the same result. "
            "Repeating that call is blocked for this reply. "
            "Use a different call if it can make progress, or report the result.");
        r->reminder_tokens = tokens.len - before;
    }
    q36_chat_append_assistant_prefix(e,&tokens,r->think_mode);
    char *text = render_tokens_text(e,&tokens,NULL);
    q36_tokens_free(&tokens);
    return text;
}

/* Find the task the model is working on. Tool results do not start a new one. */
static void request_note_loop_task(request *r, const chat_msgs *msgs) {
    int user = last_chat_query(msgs);
    while (user >= 0 && (strcmp(msgs->v[user].role, "user") ||
           (msgs->v[user].result_count && !msgs->v[user].other_content))) user--;
    if (user < 0 || msgs->v[user].images.len || !msgs->v[user].content) return;
    r->loop_task = xstrdup(msgs->v[user].content);
    r->loop_new_message = user == msgs->len - 1;
}

static bool request_render_chat(q36_engine *e, server *s, request *r,
                                const chat_msgs *msgs, const char *tools,
                                char *err, size_t errlen) {
    size_t count = 0;
    for (int i = 0; msgs && i < msgs->len; i++) {
        const chat_msg *m = &msgs->v[i];
        if (m->images.len && (q36_engine_is_inkling(e) || q36_engine_is_muse(e) || q36_engine_is_nemochonk(e)) &&
            strcmp(m->role, "user") &&
            strcmp(m->role, "tool") && strcmp(m->role, "function")) {
            snprintf(err, errlen, "Images are supported in user and tool messages");
            return false;
        }
        count += m->images.len;
    }
    if (count == 0) {
        if (msgs && q36_engine_has_loop(e)) request_note_loop_task(r, msgs);
        r->prompt_text = render_request_chat(e,r,msgs,tools,NULL);
        if (!r->prompt_text) {
            snprintf(err,errlen,"invalid tool call in message history");
            return false;
        }
        if (!r->prompt.len) q36_tokenize_rendered_chat(e, r->prompt_text, &r->prompt);
        return true;
    }
    if (count > SERVER_MAX_PROMPT_IMAGES) {
        snprintf(err, errlen, "too many images; at most 16 are allowed");
        return false;
    }
    if (!e || !s || !q36_engine_has_vision(e)) {
        snprintf(err, errlen, "image input requires starting q36-server with --vision FILE");
        return false;
    }

    server_image_input **inputs = xmalloc(count * sizeof(inputs[0]));
    q36_vision_embedding *embeddings = xmalloc(count * sizeof(embeddings[0]));
    memset(embeddings, 0, count * sizeof(embeddings[0]));
    size_t next = 0;
    for (int i = 0; i < msgs->len; i++) {
        for (size_t j = 0; j < msgs->v[i].images.len; j++)
            inputs[next++] = &msgs->v[i].images.v[j];
    }

    bool ok = true;
    server_inference_lock(s);
    for (size_t i = 0; i < count; i++) {
        if (!server_encode_image(s, r, inputs[i], &embeddings[i], err, errlen)) {
            ok = false;
            break;
        }
    }
    server_inference_unlock(s);
    if (!ok) goto done;

    r->images = xmalloc(count * sizeof(r->images[0]));
    memset(r->images, 0, count * sizeof(r->images[0]));
    if (q36_engine_is_qwen4(e) || q36_engine_is_muse(e) || q36_engine_is_nemochonk(e)) {
        chat_images images = {inputs, embeddings, count, err, errlen};
        r->prompt_text = render_request_chat(e,r,msgs,tools,&images);
        ok = r->prompt_text != NULL && r->image_count == count;
        if (r->prompt_text && !ok)
            snprintf(err, errlen, "image marker was lost while rendering the request");
        if (!r->prompt_text && !err[0])
            snprintf(err, errlen, "invalid tool call in message history");
        goto done;
    }
    r->prompt_text = render_request_chat(e,r,msgs,tools,NULL);
    const char *cursor = r->prompt_text;
    for (size_t i = 0; i < count; i++) {
        const char *marker = strstr(cursor, inputs[i]->marker);
        if (!marker) {
            snprintf(err, errlen, "image marker was lost while rendering the request");
            ok = false;
            break;
        }
        char *prefix = xstrndup(cursor, (size_t)(marker - cursor));
        q36_tokenize_rendered_chat(e, prefix, &r->prompt);
        free(prefix);
        if (!q36_prompt_append_vision(e, &r->prompt, &r->images[i],
                                      &embeddings[i], err, errlen)) {
            ok = false;
            break;
        }
        r->image_count++;
        cursor = marker + strlen(inputs[i]->marker);
    }
    if (ok) {
        q36_tokenize_rendered_chat(e, cursor, &r->prompt);
        char *rendered = render_tokens_text(e, &r->prompt, NULL);
        free(r->prompt_text);
        r->prompt_text = rendered;
    }

done:
    for (size_t i = 0; i < count; i++)
        q36_vision_embedding_free(&embeddings[i]);
    free(embeddings);
    free(inputs);
    if (!ok) {
        q36_tokens_free(&r->prompt);
        for (size_t i = 0; i < r->image_count; i++)
            q36_vision_embedding_free(&r->images[i].embedding);
        free(r->images);
        r->images = NULL;
        r->image_count = 0;
    }
    return ok;
}

static bool parse_chat_request(q36_engine *e, server *s, const char *body, int def_tokens,
                               int ctx_size, request *r, char *err, size_t errlen) {
    request_init(r, REQ_CHAT, def_tokens);
    request_set_model_profile(r, e);
    const char *p = body;
    bool got_messages = false;
    bool tool_choice_none = false;
    thinking_switch thinking = {0};
    chat_msgs msgs = {0};
    char *tool_schemas = NULL;

    json_ws(&p);
    if (*p != '{') goto bad;
    p++;
    json_ws(&p);
    while (*p && *p != '}') {
        char *key = NULL;
        if (!json_string(&p, &key)) goto bad;
        json_ws(&p);
        if (*p != ':') {
            free(key);
            goto bad;
        }
        p++;
        if (!strcmp(key, "messages")) {
            chat_msgs_free(&msgs);
            if (!parse_messages(&p, &msgs)) {
                free(key);
                goto bad;
            }
            got_messages = true;
        } else if (!strcmp(key, "tools")) {
            free(tool_schemas);
            tool_schemas = NULL;
            if (!parse_tools_value(&p, &tool_schemas, &r->tool_orders, q36_engine_is_qwen4(e))) {
                free(key);
                goto bad;
            }
        } else if (!strcmp(key, "tool_choice")) {
            json_ws(&p);
            if (*p == '"') {
                char *choice = NULL;
                if (!json_string(&p, &choice)) {
                    free(key);
                    goto bad;
                }
                tool_choice_none = !strcmp(choice, "none");
                free(choice);
            } else if (!json_skip_value(&p)) {
                free(key);
                goto bad;
            }
        } else if (!strcmp(key, "model")) {
            if (!json_string_replace(&p, &r->model)) {
                free(key);
                goto bad;
            }
        } else if (!strcmp(key, "max_tokens") || !strcmp(key, "max_completion_tokens")) {
            if (!json_int(&p, &r->max_tokens)) {
                free(key);
                goto bad;
            }
        } else if (!strcmp(key, "seed")) {
            double v = 0.0;
            if (!json_number(&p, &v)) {
                free(key);
                goto bad;
            }
            r->seed = v > 0.0 ? (uint64_t)v : 0;
        } else if (!strcmp(key, "ignore_eos")) {
            if (!json_bool(&p, &r->ignore_eos)) {
                free(key);
                goto bad;
            }
        } else if (!strcmp(key, "stream")) {
            if (!json_bool(&p, &r->stream)) {
                free(key);
                goto bad;
            }
        } else if (!strcmp(key, "stream_options")) {
            if (!parse_stream_options(&p, &r->stream_include_usage)) {
                free(key);
                goto bad;
            }
        } else if (!strcmp(key, "stop")) {
            if (!parse_stop(&p, &r->stops)) {
                free(key);
                goto bad;
            }
        } else if (!parse_generation_option(&p, key, r, &thinking)) {
            free(key);
            goto bad;
        }
        free(key);
        json_ws(&p);
        if (*p == ',') p++;
        json_ws(&p);
    }
    if (*p != '}') goto bad;
    if (!got_messages) {
        snprintf(err, errlen, "missing messages");
        chat_msgs_free(&msgs);
        free(tool_schemas);
        request_free(r);
        return false;
    }
    if (!request_validate_ignore_eos(r, err, errlen)) {
        chat_msgs_free(&msgs);
        free(tool_schemas);
        request_free(r);
        return false;
    }
    r->has_tools = tool_schemas && tool_schemas[0] && !tool_choice_none;
    resolve_request_thinking(e, r, &msgs, thinking, ctx_size);
    kv_cache_restore_tool_memory_for_messages(s, &msgs);
    tool_memory_attach_to_messages(s, &msgs, &r->tool_replay);
    const char *active_tool_schemas = r->has_tools ? tool_schemas : NULL;
    r->prompt_preserves_reasoning =
        chat_prompt_preserves_reasoning(&msgs, r->preserve_thinking);
    request_note_tool_continuation(r, &msgs, active_tool_schemas);
    if (!request_render_chat(e, s, r, &msgs, active_tool_schemas, err, errlen)) goto image_error;
    chat_msgs_free(&msgs);
    free(tool_schemas);
    return true;
bad:
    chat_msgs_free(&msgs);
    free(tool_schemas);
    snprintf(err, errlen, "invalid JSON request");
    request_free(r);
    return false;
image_error:
    chat_msgs_free(&msgs);
    free(tool_schemas);
    request_free(r);
    return false;
}

static bool parse_responses_string_or_json(const char **p, char **out) {
    json_ws(p);
    if (**p == '"') return json_string(p, out);
    return json_raw_value(p, out);
}

static bool parse_responses_string_or_json_replace(const char **p, char **out) {
    char *value = NULL;
    if (!parse_responses_string_or_json(p, &value)) return false;
    free(*out);
    *out = value;
    return true;
}

static bool parse_responses_input_item(const char **p, chat_msgs *msgs) {
    chat_msg msg = {0};
    tool_call call = {0};
    char *type = NULL;
    chat_msg output = {0};
    if (**p != '{') return false;
    (*p)++;
    json_ws(p);
    while (**p && **p != '}') {
        char *key = NULL;
        if (!json_string(p, &key)) goto bad;
        json_ws(p);
        if (**p != ':') {
            free(key);
            goto bad;
        }
        (*p)++;
        if (!strcmp(key, "type")) {
            if (!json_string_replace(p, &type)) {
                free(key);
                goto bad;
            }
        } else if (!strcmp(key, "role")) {
            if (!json_string_replace(p, &msg.role)) {
                free(key);
                goto bad;
            }
        } else if (!strcmp(key, "content")) {
            free(msg.content);
            msg.content = NULL;
            server_image_inputs_free(&msg.images);
            if (!parse_openai_content(p, &msg)) {
                free(key);
                goto bad;
            }
        } else if (!strcmp(key, "output")) {
            chat_msg_free(&output);
            if (!parse_openai_content(p, &output)) {
                free(key);
                goto bad;
            }
        } else if (!strcmp(key, "call_id")) {
            if (!json_string_replace(p, &call.id)) {
                free(key);
                goto bad;
            }
        } else if (!strcmp(key, "name")) {
            if (!json_string_replace(p, &call.name)) {
                free(key);
                goto bad;
            }
        } else if (!strcmp(key, "arguments")) {
            if (!parse_responses_string_or_json_replace(p, &call.arguments)) {
                free(key);
                goto bad;
            }
        } else if (!json_skip_value(p)) {
            free(key);
            goto bad;
        }
        free(key);
        json_ws(p);
        if (**p == ',') (*p)++;
        json_ws(p);
    }
    if (**p != '}') goto bad;
    (*p)++;

    if (type && !strcmp(type, "reasoning")) {
        if (msg.images.len || output.images.len) goto bad;
        goto done;
    }
    if (type && !strcmp(type, "function_call")) {
        if (msg.images.len) goto bad;
        free(msg.role);
        free(msg.content);
        msg.role = xstrdup("assistant");
        msg.content = xstrdup("");
        if (!call.name) call.name = xstrdup("");
        if (!call.arguments) call.arguments = xstrdup("{}");
        tool_calls *target = &msg.calls;
        if (msgs->len && !strcmp(msgs->v[msgs->len - 1].role, "assistant"))
            target = &msgs->v[msgs->len - 1].calls;
        tool_calls_push(target, call);
        memset(&call, 0, sizeof(call));
        if (target != &msg.calls) goto done;
    } else if (type && (!strcmp(type, "function_call_output") || !strcmp(type, "custom_tool_call_output"))) {
        free(msg.role);
        msg.role = xstrdup("tool");
        msg.tool_call_id = call.id ? xstrdup(call.id) : NULL;
        free(msg.content);
        server_image_inputs_free(&msg.images);
        msg.content = output.content;
        msg.images = output.images;
        memset(&output, 0, sizeof(output));
        if (!msg.content) msg.content = xstrdup("");
    } else {
        if (!msg.role) msg.role = xstrdup("user");
        if (!msg.content) msg.content = xstrdup("");
    }
    if (msg.images.len && strcmp(msg.role, "user") && strcmp(msg.role, "tool")) goto bad;
    chat_msgs_push(msgs, msg);
    memset(&msg, 0, sizeof(msg));

done:
    free(type);
    chat_msg_free(&output);
    tool_call_free(&call);
    chat_msg_free(&msg);
    return true;
bad:
    free(type);
    chat_msg_free(&output);
    tool_call_free(&call);
    chat_msg_free(&msg);
    return false;
}

static bool parse_responses_input(const char **p, chat_msgs *msgs) {
    json_ws(p);
    if (**p == '"') {
        chat_msg msg = {.role = xstrdup("user")};
        if (!json_string(p, &msg.content)) {
            chat_msg_free(&msg);
            return false;
        }
        chat_msgs_push(msgs, msg);
        return true;
    }
    if (**p != '[') return false;
    (*p)++;
    json_ws(p);
    while (**p && **p != ']') {
        if (**p == '"') {
            chat_msg msg = {.role = xstrdup("user")};
            if (!json_string(p, &msg.content)) {
                chat_msg_free(&msg);
                return false;
            }
            chat_msgs_push(msgs, msg);
        } else if (!parse_responses_input_item(p, msgs)) {
            return false;
        }
        json_ws(p);
        if (**p == ',') (*p)++;
        json_ws(p);
    }
    if (**p != ']') return false;
    (*p)++;
    return true;
}

static bool parse_responses_request(q36_engine *e, server *s, const char *body,
                                    int def_tokens, int ctx_size, request *r,
                                    char *err, size_t errlen) {
    request_init(r, REQ_CHAT, def_tokens);
    request_set_model_profile(r, e);
    r->api = API_RESPONSES;
    const char *p = body;
    bool got_input = false;
    bool tool_choice_none = false;
    thinking_switch thinking = {0};
    chat_msgs msgs = {0};
    char *instructions = NULL;
    char *tool_schemas = NULL;

    json_ws(&p);
    if (*p != '{') goto bad;
    p++;
    json_ws(&p);
    while (*p && *p != '}') {
        char *key = NULL;
        if (!json_string(&p, &key)) goto bad;
        json_ws(&p);
        if (*p != ':') {
            free(key);
            goto bad;
        }
        p++;
        if (!strcmp(key, "input")) {
            chat_msgs_free(&msgs);
            if (!parse_responses_input(&p, &msgs)) {
                free(key);
                goto bad;
            }
            got_input = true;
        } else if (!strcmp(key, "instructions")) {
            if (!json_content_replace(&p, &instructions)) {
                free(key);
                goto bad;
            }
        } else if (!strcmp(key, "tools")) {
            free(tool_schemas);
            tool_schemas = NULL;
            if (!parse_tools_value(&p, &tool_schemas, &r->tool_orders, q36_engine_is_qwen4(e))) {
                free(key);
                goto bad;
            }
        } else if (!strcmp(key, "tool_choice")) {
            json_ws(&p);
            if (*p == '"') {
                char *choice = NULL;
                if (!json_string(&p, &choice)) {
                    free(key);
                    goto bad;
                }
                tool_choice_none = !strcmp(choice, "none");
                free(choice);
            } else if (!json_skip_value(&p)) {
                free(key);
                goto bad;
            }
        } else if (!strcmp(key, "model")) {
            if (!json_string_replace(&p, &r->model)) {
                free(key);
                goto bad;
            }
        } else if (!strcmp(key, "max_output_tokens")) {
            if (!json_int(&p, &r->max_tokens)) {
                free(key);
                goto bad;
            }
        } else if (!strcmp(key, "ignore_eos")) {
            if (!json_bool(&p, &r->ignore_eos)) {
                free(key);
                goto bad;
            }
        } else if (!strcmp(key, "stream")) {
            if (!json_bool(&p, &r->stream)) {
                free(key);
                goto bad;
            }
        } else if (!parse_generation_option(&p, key, r, &thinking)) {
            free(key);
            goto bad;
        }
        free(key);
        json_ws(&p);
        if (*p == ',') p++;
        json_ws(&p);
    }
    if (*p != '}' || !got_input) goto bad;

    if (instructions && instructions[0]) {
        chat_msg system = {.role = xstrdup("system"), .content = instructions};
        instructions = NULL;
        if (msgs.len == msgs.cap) {
            msgs.cap = msgs.cap ? msgs.cap * 2 : 8;
            msgs.v = xrealloc(msgs.v, (size_t)msgs.cap * sizeof(msgs.v[0]));
        }
        memmove(msgs.v + 1, msgs.v, (size_t)msgs.len * sizeof(msgs.v[0]));
        msgs.v[0] = system;
        msgs.len++;
    }
    if (!request_validate_ignore_eos(r, err, errlen)) {
        chat_msgs_free(&msgs);
        free(instructions);
        free(tool_schemas);
        request_free(r);
        return false;
    }
    r->has_tools = tool_schemas && tool_schemas[0] && !tool_choice_none;
    resolve_request_thinking(e, r, &msgs, thinking, ctx_size);
    kv_cache_restore_tool_memory_for_messages(s, &msgs);
    tool_memory_attach_to_messages(s, &msgs, &r->tool_replay);
    const char *active_tools = r->has_tools ? tool_schemas : NULL;
    r->prompt_preserves_reasoning =
        chat_prompt_preserves_reasoning(&msgs, r->preserve_thinking);
    request_note_tool_continuation(r, &msgs, active_tools);
    if (!request_render_chat(e, s, r, &msgs, active_tools, err, errlen)) goto image_error;
    chat_msgs_free(&msgs);
    free(instructions);
    free(tool_schemas);
    return true;
bad:
    chat_msgs_free(&msgs);
    free(instructions);
    free(tool_schemas);
    snprintf(err, errlen, got_input ? "invalid JSON request" : "missing input");
    request_free(r);
    return false;
image_error:
    chat_msgs_free(&msgs);
    free(instructions);
    free(tool_schemas);
    request_free(r);
    return false;
}

static bool parse_anthropic_request(q36_engine *e, server *s, const char *body, int def_tokens,
                                    int ctx_size, request *r, char *err, size_t errlen) {
    request_init(r, REQ_CHAT, def_tokens);
    request_set_model_profile(r, e);
    r->api = API_ANTHROPIC;
    const char *p = body;
    bool got_messages = false;
    bool tool_choice_none = false;
    thinking_switch thinking = {0};
    chat_msgs msgs = {0};
    char *system = NULL;
    char *tool_schemas = NULL;

    json_ws(&p);
    if (*p != '{') goto bad;
    p++;
    json_ws(&p);
    while (*p && *p != '}') {
        char *key = NULL;
        if (!json_string(&p, &key)) goto bad;
        json_ws(&p);
        if (*p != ':') {
            free(key);
            goto bad;
        }
        p++;
        if (!strcmp(key, "messages")) {
            chat_msgs_free(&msgs);
            if (!parse_anthropic_messages(&p, &msgs)) {
                free(key);
                goto bad;
            }
            got_messages = true;
        } else if (!strcmp(key, "system")) {
            char *value = NULL;
            if (!parse_anthropic_system(&p, &value)) {
                free(key);
                goto bad;
            }
            free(system);
            system = value;
        } else if (!strcmp(key, "tools")) {
            free(tool_schemas);
            tool_schemas = NULL;
            if (!parse_tools_value(&p, &tool_schemas, &r->tool_orders, q36_engine_is_qwen4(e))) {
                free(key);
                goto bad;
            }
        } else if (!strcmp(key, "tool_choice")) {
            json_ws(&p);
            if (*p == '{') {
                p++;
                json_ws(&p);
                while (*p && *p != '}') {
                    char *ckey = NULL;
                    if (!json_string(&p, &ckey)) {
                        free(key);
                        goto bad;
                    }
                    json_ws(&p);
                    if (*p != ':') {
                        free(ckey);
                        free(key);
                        goto bad;
                    }
                    p++;
                    if (!strcmp(ckey, "type")) {
                        char *choice = NULL;
                        if (!json_string(&p, &choice)) {
                            free(ckey);
                            free(key);
                            goto bad;
                        }
                        tool_choice_none = !strcmp(choice, "none");
                        free(choice);
                    } else if (!json_skip_value(&p)) {
                        free(ckey);
                        free(key);
                        goto bad;
                    }
                    free(ckey);
                    json_ws(&p);
                    if (*p == ',') p++;
                    json_ws(&p);
                }
                if (*p != '}') {
                    free(key);
                    goto bad;
                }
                p++;
            } else if (!json_skip_value(&p)) {
                free(key);
                goto bad;
            }
        } else if (!strcmp(key, "model")) {
            if (!json_string_replace(&p, &r->model)) {
                free(key);
                goto bad;
            }
        } else if (!strcmp(key, "max_tokens")) {
            if (!json_int(&p, &r->max_tokens)) {
                free(key);
                goto bad;
            }
        } else if (!strcmp(key, "ignore_eos")) {
            if (!json_bool(&p, &r->ignore_eos)) {
                free(key);
                goto bad;
            }
        } else if (!strcmp(key, "stream")) {
            if (!json_bool(&p, &r->stream)) {
                free(key);
                goto bad;
            }
        } else if (!strcmp(key, "stop_sequences")) {
            if (!parse_stop(&p, &r->stops)) {
                free(key);
                goto bad;
            }
        } else if (!parse_generation_option(&p, key, r, &thinking)) {
            free(key);
            goto bad;
        }
        free(key);
        json_ws(&p);
        if (*p == ',') p++;
        json_ws(&p);
    }
    if (*p != '}') goto bad;
    if (!got_messages) {
        snprintf(err, errlen, "missing messages");
        chat_msgs_free(&msgs);
        free(system);
        free(tool_schemas);
        request_free(r);
        return false;
    }
    if (system && system[0]) {
        chat_msg msg = {0};
        msg.role = xstrdup("system");
        msg.content = system;
        system = NULL;
        if (msgs.len == msgs.cap) {
            msgs.cap = msgs.cap ? msgs.cap * 2 : 8;
            msgs.v = xrealloc(msgs.v, (size_t)msgs.cap * sizeof(msgs.v[0]));
        }
        memmove(msgs.v + 1, msgs.v, (size_t)msgs.len * sizeof(msgs.v[0]));
        msgs.v[0] = msg;
        msgs.len++;
    }
    if (!request_validate_ignore_eos(r, err, errlen)) {
        chat_msgs_free(&msgs);
        free(system);
        free(tool_schemas);
        request_free(r);
        return false;
    }
    r->has_tools = tool_schemas && tool_schemas[0] && !tool_choice_none;
    resolve_request_thinking(e, r, &msgs, thinking, ctx_size);
    kv_cache_restore_tool_memory_for_messages(s, &msgs);
    tool_memory_attach_to_messages(s, &msgs, &r->tool_replay);
    const char *active_tool_schemas = r->has_tools ? tool_schemas : NULL;
    r->prompt_preserves_reasoning =
        chat_prompt_preserves_reasoning(&msgs, r->preserve_thinking);
    request_note_tool_continuation(r, &msgs, active_tool_schemas);
    if (!request_render_chat(e, s, r, &msgs, active_tool_schemas, err, errlen)) goto image_error;
    chat_msgs_free(&msgs);
    free(system);
    free(tool_schemas);
    return true;
bad:
    chat_msgs_free(&msgs);
    free(system);
    free(tool_schemas);
    snprintf(err, errlen, "invalid JSON request");
    request_free(r);
    return false;
image_error:
    chat_msgs_free(&msgs);
    free(system);
    free(tool_schemas);
    request_free(r);
    return false;
}

static bool parse_prompt(const char **p, char **out) {
    json_ws(p);
    if (**p == '"') return json_string(p, out);
    if (**p != '[') {
        if (!json_skip_value(p)) return false;
        *out = xstrdup("");
        return true;
    }
    (*p)++;
    json_ws(p);
    if (**p == '"') {
        if (!json_string(p, out)) return false;
    } else {
        *out = xstrdup("");
        if (**p && **p != ']' && !json_skip_value(p)) return false;
    }
    while (**p && **p != ']') {
        json_ws(p);
        if (**p == ',') {
            (*p)++;
            if (!json_skip_value(p)) return false;
        } else {
            break;
        }
    }
    if (**p != ']') return false;
    (*p)++;
    return true;
}

static bool parse_completion_request(q36_engine *e, const char *body, int def_tokens,
                                     int ctx_size, request *r, char *err, size_t errlen) {
    request_init(r, REQ_COMPLETION, def_tokens);
    request_set_model_profile(r, e);
    const char *p = body;
    char *prompt = NULL;
    thinking_switch thinking = {0};

    json_ws(&p);
    if (*p != '{') goto bad;
    p++;
    json_ws(&p);
    while (*p && *p != '}') {
        char *key = NULL;
        if (!json_string(&p, &key)) goto bad;
        json_ws(&p);
        if (*p != ':') {
            free(key);
            goto bad;
        }
        p++;
        if (!strcmp(key, "prompt")) {
            char *value = NULL;
            if (!parse_prompt(&p, &value)) {
                free(key);
                goto bad;
            }
            free(prompt);
            prompt = value;
        } else if (!strcmp(key, "model")) {
            if (!json_string_replace(&p, &r->model)) {
                free(key);
                goto bad;
            }
        } else if (!strcmp(key, "max_tokens")) {
            if (!json_int(&p, &r->max_tokens)) {
                free(key);
                goto bad;
            }
        } else if (!strcmp(key, "seed")) {
            double v = 0.0;
            if (!json_number(&p, &v)) {
                free(key);
                goto bad;
            }
            r->seed = v > 0.0 ? (uint64_t)v : 0;
        } else if (!strcmp(key, "ignore_eos")) {
            if (!json_bool(&p, &r->ignore_eos)) {
                free(key);
                goto bad;
            }
        } else if (!strcmp(key, "stream")) {
            if (!json_bool(&p, &r->stream)) {
                free(key);
                goto bad;
            }
        } else if (!strcmp(key, "stream_options")) {
            if (!parse_stream_options(&p, &r->stream_include_usage)) {
                free(key);
                goto bad;
            }
        } else if (!strcmp(key, "stop")) {
            if (!parse_stop(&p, &r->stops)) {
                free(key);
                goto bad;
            }
        } else if (!parse_generation_option(&p, key, r, &thinking)) {
            free(key);
            goto bad;
        }
        free(key);
        json_ws(&p);
        if (*p == ',') p++;
        json_ws(&p);
    }
    if (*p != '}') goto bad;
    if (!prompt) {
        snprintf(err, errlen, "missing prompt");
        request_free(r);
        return false;
    }
    if (!request_validate_ignore_eos(r, err, errlen)) {
        free(prompt);
        request_free(r);
        return false;
    }

    chat_msgs msgs = {0};
    chat_msg system = {
        .role = xstrdup("system"),
        .content = xstrdup("You are a helpful assistant"),
    };
    chat_msg user = {.role = xstrdup("user"), .content = prompt};
    prompt = NULL;
    chat_msgs_push(&msgs, system);
    chat_msgs_push(&msgs, user);
    resolve_request_thinking(e, r, &msgs, thinking, ctx_size);
    r->prompt_text = render_request_chat(e,r,&msgs,NULL,NULL);
    if (!r->prompt.len) q36_tokenize_rendered_chat(e, r->prompt_text, &r->prompt);
    chat_msgs_free(&msgs);
    return true;
bad:
    free(prompt);
    snprintf(err, errlen, "invalid JSON request");
    request_free(r);
    return false;
}

static long long wall_ms(void) {
    struct timeval tv;
    gettimeofday(&tv, NULL);
    return (long long)tv.tv_sec * 1000 + tv.tv_usec / 1000;
}

static bool send_all(int fd, const void *p, size_t n) {
    const char *s = p;
    long long deadline = wall_ms() + Q36_SERVER_SEND_STALL_TIMEOUT_MS;
    while (n) {
        if (g_stop_requested) return false;
#ifdef Q36_SERVER_TEST
        ssize_t w = write(fd, s, n);
#else
        ssize_t w = send(fd, s, n, 0);
#endif
        if (w < 0 && errno == EINTR) continue;
        if (w < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) {
            long long remaining = deadline - wall_ms();
            if (remaining <= 0) return false;
            struct pollfd pfd = {.fd = fd, .events = POLLOUT};
            int timeout = remaining > 50 ? 50 : (int)remaining;
            int rc;
            do {
                rc = poll(&pfd, 1, timeout);
            } while (rc < 0 && errno == EINTR);
            if (rc < 0 || (pfd.revents & (POLLERR | POLLHUP | POLLNVAL))) return false;
            continue;
        }
        if (w <= 0) return false;
        s += w;
        n -= (size_t)w;
        deadline = wall_ms() + Q36_SERVER_SEND_STALL_TIMEOUT_MS;
    }
    return true;
}

static void json_escape_n(buf *b, const char *s, size_t n) {
    char *tmp = xstrndup(s ? s : "", n);
    json_escape(b, tmp);
    free(tmp);
}

static void json_escape_fragment_n(buf *b, const char *s, size_t n) {
    for (size_t i = 0; i < n; i++) {
        unsigned char c = (unsigned char)s[i];
        if (c == '"' || c == '\\') {
            buf_putc(b, '\\');
            buf_putc(b, (char)c);
        } else if (c == '\n') {
            buf_puts(b, "\\n");
        } else if (c == '\r') {
            buf_puts(b, "\\r");
        } else if (c == '\t') {
            buf_puts(b, "\\t");
        } else if (c < 0x20) {
            buf_printf(b, "\\u%04x", (unsigned)c);
        } else {
            buf_putc(b, (char)c);
        }
    }
}

static const char *find_any_tool_start(const char *s) {
    return s ? strstr(s, Q36_TOOL_CALLS_START) : NULL;
}

static const char *find_any_tool_end(const char *s) {
    return s ? strstr(s, Q36_TOOL_CALLS_END) : NULL;
}


static size_t trim_tool_separator_ws(const char *raw, size_t start, size_t limit) {
    while (limit > start && isspace((unsigned char)raw[limit - 1])) limit--;
    return limit;
}

static char *qwen_tool_tag_value(const char *tag, const char *prefix) {
    size_t prefix_len = strlen(prefix);
    size_t tag_len = strlen(tag);
    if (tag_len <= prefix_len || strncmp(tag, prefix, prefix_len) != 0 ||
        tag[tag_len - 1] != '>') return NULL;
    size_t len = tag_len - prefix_len - 1;
    while (len && isspace((unsigned char)tag[prefix_len + len - 1])) len--;
    return len ? xstrndup(tag + prefix_len, len) : NULL;
}

typedef struct qwen_tool_syntax {
    const char *tool_calls_start;
    const char *tool_calls_end;
    const char *invoke_start;
    const char *invoke_end;
    const char *param_start;
    const char *param_end;
} qwen_tool_syntax;

static bool raw_full_lit(const char *raw, size_t raw_len, size_t pos, const char *lit);
static const char *find_lit_bounded(const char *s, size_t n, const char *lit);
static bool qwen_tool_find_tool_start(const char *raw, size_t raw_len,
                                 size_t *pos_out,
                                 const qwen_tool_syntax **syn_out);

static const char *find_tool_structural_text(const char *s, const char *needle, bool last);

static void split_reasoning_content(const char *text, size_t n, char **content_out, char **reasoning_out) {
    char *s = xstrndup(text ? text : "", n);
    char *body = s;
    if (!strncmp(body, "<think>", 7)) body += 7;

    char *think_end = (char *)find_tool_structural_text(body, "</think>", false);
    if (think_end) {
        *think_end = '\0';
        *reasoning_out = xstrdup(body);
        *content_out = xstrdup(think_end + 8);
    } else {
        *reasoning_out = NULL;
        *content_out = xstrdup(s);
    }
    free(s);
}

static void unterminated_reasoning(const char *text,
                                   char **content_out,
                                   char **reasoning_out) {
    const char *body = text ? text : "";
    if (!strncmp(body, "<think>", 7)) body += 7;
    *reasoning_out = xstrdup(body);
    *content_out = xstrdup("");
}

static void unterminated_reasoning_before_tool(const char *text,
                                               size_t prefix_len,
                                               char **content_out,
                                               char **reasoning_out) {
    const char *body = text ? text : "";
    size_t body_len = strlen(body);
    if (prefix_len > body_len) prefix_len = body_len;
    if (prefix_len >= 7 && !strncmp(body, "<think>", 7)) {
        body += 7;
        prefix_len -= 7;
    }
    *reasoning_out = xstrndup(body, prefix_len);
    *content_out = xstrdup("");
}

static size_t raw_skip_ascii_ws(const char *raw, size_t raw_len, size_t pos) {
    while (pos < raw_len && isspace((unsigned char)raw[pos])) pos++;
    return pos;
}

/* Parameter bodies are literal data, even when they contain thinking or tool tags. */
static const char *find_tool_structural_text(const char *s, const char *needle,
                                            bool last) {
    const char *found = NULL;
    if (!s) return NULL;
    while (*s) {
        if (!strncmp(s, needle, strlen(needle))) {
            found = s;
            if (!last) return found;
        }
        if (!strncmp(s, Q36_PARAM_START, strlen(Q36_PARAM_START))) {
            const char *tag = strchr(s, '>');
            const char *end = tag ? strstr(tag + 1, Q36_PARAM_END) : NULL;
            if (!end) return found;
            s = end + strlen(Q36_PARAM_END);
        } else s++;
    }
    return found;
}


static bool qwen_tool_read_tag(const char *raw, size_t raw_len, size_t pos,
                          char **tag_out, size_t *after_out) {
    if (!raw || pos >= raw_len) return false;
    const char *tag_end = memchr(raw + pos, '>', raw_len - pos);
    if (!tag_end) return false;
    *tag_out = xstrndup(raw + pos, (size_t)(tag_end - (raw + pos) + 1));
    *after_out = (size_t)(tag_end - raw) + 1;
    return true;
}

static void qwen_tool_append_json_value(buf *out, const char *value, size_t len,
                                       bool is_string) {
    if (len && value[0] == '\n') {
        value++;
        len--;
    }
    if (len && value[len - 1] == '\n') len--;
    char *raw = xstrndup(value, len);
    q36_tool_text_unescape(raw, Q36_PARAM_END);
    /* Native string parameters are raw text, including JSON file contents. */
    if (!is_string && json_raw_value_is_complete(raw)) {
        char *minified = json_minify_raw_value(raw);
        buf_puts(out, minified);
        free(minified);
    } else {
        json_escape(out, raw);
    }
    free(raw);
}

static bool parse_generated_message_ex(const char *text, bool thinking,
                                       const tool_schema_orders *orders,
                                       char **content_out,
                                       char **reasoning_out, tool_calls *calls) {
    text = text ? text : "";
    size_t raw_len = strlen(text);
    const char *tool_search = text;
    bool recovered_unclosed_tool = false;
    if (thinking) {
        const char *think_end = find_tool_structural_text(text, "</think>", true);
        if (!think_end) {
            const char *candidate = find_any_tool_start(text);
            if (!candidate || !find_any_tool_end(candidate)) {
                unterminated_reasoning(text, content_out, reasoning_out);
                return true;
            }
            tool_search = candidate;
            recovered_unclosed_tool = true;
        } else {
            tool_search = think_end + strlen("</think>");
        }
    }
    const char *start = strstr(tool_search, Q36_TOOL_CALLS_START);
    if (!start) {
        split_reasoning_content(text, raw_len, content_out, reasoning_out);
        return true;
    }

    size_t content_len = trim_tool_separator_ws(text, 0, (size_t)(start - text));
    size_t pos = (size_t)(start - text);
    size_t raw_end = pos;
    while (pos < raw_len && raw_full_lit(text, raw_len, pos, Q36_TOOL_CALLS_START)) {
        pos += strlen(Q36_TOOL_CALLS_START);
        pos = raw_skip_ascii_ws(text, raw_len, pos);
        if (!raw_full_lit(text, raw_len, pos, Q36_INVOKE_START)) return false;

        char *tag = NULL;
        size_t after = 0;
        if (!qwen_tool_read_tag(text, raw_len, pos, &tag, &after)) return false;
        tool_call tc = {0};
        tc.name = qwen_tool_tag_value(tag, Q36_INVOKE_START);
        free(tag);
        if (!tc.name) return false;
        const tool_schema_order *order = tool_schema_orders_find(orders, tc.name);
        pos = after;

        buf args = {0};
        buf_putc(&args, '{');
        bool wrote = false;
        for (;;) {
            pos = raw_skip_ascii_ws(text, raw_len, pos);
            if (raw_full_lit(text, raw_len, pos, Q36_INVOKE_END)) break;
            if (!raw_full_lit(text, raw_len, pos, Q36_PARAM_START)) goto bad_call;
            tag = NULL;
            if (!qwen_tool_read_tag(text, raw_len, pos, &tag, &after)) goto bad_call;
            char *name = qwen_tool_tag_value(tag, Q36_PARAM_START);
            free(tag);
            if (!name) goto bad_call;
            const char *end = find_lit_bounded(text + after, raw_len - after,
                                               Q36_PARAM_END);
            if (!end) {
                free(name);
                goto bad_call;
            }
            if (wrote) buf_putc(&args, ',');
            json_escape(&args, name);
            buf_putc(&args, ':');
            char *value = xstrndup(text + after, (size_t)(end - (text + after)));
            tool_schema_fix_boolean(order, name, value);
            qwen_tool_append_json_value(&args, value, strlen(value),
                                        tool_schema_property_is_string(order, name));
            free(value);
            free(name);
            wrote = true;
            pos = (size_t)(end - text) + strlen(Q36_PARAM_END);
        }
        buf_putc(&args, '}');
        tc.arguments = buf_take(&args);
        pos += strlen(Q36_INVOKE_END);
        pos = raw_skip_ascii_ws(text, raw_len, pos);
        if (!raw_full_lit(text, raw_len, pos, Q36_TOOL_CALLS_END)) goto bad_call;
        pos += strlen(Q36_TOOL_CALLS_END);
        raw_end = pos;
        tool_calls_push(calls, tc);
        pos = raw_skip_ascii_ws(text, raw_len, pos);
        continue;

bad_call:
        buf_free(&args);
        tool_call_free(&tc);
        return false;
    }

    if (calls->len == 0) return false;
    if (pos < raw_len) return false;
    calls->raw_tool_text = xstrndup(start, raw_end - (size_t)(start - text));
    if (recovered_unclosed_tool) {
        unterminated_reasoning_before_tool(text, content_len,
                                           content_out, reasoning_out);
    } else {
        split_reasoning_content(text, content_len, content_out, reasoning_out);
    }
    return true;
}

static bool parse_generated_message(const char *text, char **content_out,
                                    char **reasoning_out, tool_calls *calls) {
    return parse_generated_message_ex(text, false, NULL, content_out, reasoning_out, calls);
}

static const char *tool_parse_failure_recovery_finish(const char *finish) {
    /* Once Qwen parsing failed there is no executable tool call to report.
     * Preserve a true length stop, because callers can distinguish truncation
     * from a completed turn.  Every other non-error tool-parse failure becomes
     * a normal assistant stop with the raw model text returned as content. */
    if (finish && !strcmp(finish, "length")) return "length";
    return "stop";
}

static bool parse_generated_message_for_response(const char *text,
                                                 bool thinking,
                                                 const tool_schema_orders *orders,
                                                 bool has_tools,
                                                 bool saw_tool_start,
                                                 const char **finish_io,
                                                 char *err,
                                                 size_t errlen,
                                                 char **content_out,
                                                 char **reasoning_out,
                                                 tool_calls *calls,
                                                 bool *recovered_out) {
    if (recovered_out) *recovered_out = false;

    bool parsed_ok = parse_generated_message_ex(text ? text : "", thinking, orders,
                                                content_out, reasoning_out, calls);
    if (parsed_ok) return true;

    free(*content_out);
    free(*reasoning_out);
    *content_out = xstrdup(text ? text : "");
    *reasoning_out = NULL;
    tool_calls_free(calls);

    /* A malformed tool block is model output, not a server failure.  Returning
     * the sampled text as a regular assistant message keeps the API response
     * valid and gives the caller enough transcript context to retry or recover
     * on a later turn, instead of terminating the whole session on
     * finish_reason="error". */
    const char *finish = finish_io && *finish_io ? *finish_io : "stop";
    if (has_tools && saw_tool_start && strcmp(finish, "error") != 0) {
        if (finish_io) *finish_io = tool_parse_failure_recovery_finish(finish);
        if (err && errlen) snprintf(err, errlen, "invalid tool call");
        if (recovered_out) *recovered_out = true;
    }
    return false;
}

static void append_json_object_string(buf *b, const char *json) {
    buf tmp = {0};
    append_json_object_or_empty(&tmp, json);
    json_escape(b, tmp.ptr ? tmp.ptr : "{}");
    buf_free(&tmp);
}

static void append_tool_calls_json(buf *b, const tool_calls *calls, const char *id_prefix,
                                   const tool_schema_orders *orders) {
    (void)orders;
    buf_putc(b, '[');
    for (int i = 0; i < calls->len; i++) {
        const tool_call *tc = &calls->v[i];
        if (i) buf_putc(b, ',');
        char idbuf[128];
        snprintf(idbuf, sizeof(idbuf), "%s_tool_%d", id_prefix, i);
        buf_puts(b, "{\"id\":");
        json_escape(b, tc->id ? tc->id : idbuf);
        buf_puts(b, ",\"type\":\"function\",\"function\":{\"name\":");
        json_escape(b, tc->name ? tc->name : "");
        buf_puts(b, ",\"arguments\":");
        append_json_object_string(b, tc->arguments);
        buf_puts(b, "}}");
    }
    buf_putc(b, ']');
}

static void append_tool_call_deltas_json(buf *b, const tool_calls *calls, const char *id_prefix,
                                         const tool_schema_orders *orders) {
    (void)orders;
    buf_putc(b, '[');
    for (int i = 0; i < calls->len; i++) {
        const tool_call *tc = &calls->v[i];
        if (i) buf_putc(b, ',');
        char idbuf[128];
        snprintf(idbuf, sizeof(idbuf), "%s_tool_%d", id_prefix, i);
        buf_puts(b, "{\"index\":");
        buf_printf(b, "%d", i);
        buf_puts(b, ",\"id\":");
        json_escape(b, tc->id ? tc->id : idbuf);
        buf_puts(b, ",\"type\":\"function\",\"function\":{\"name\":");
        json_escape(b, tc->name ? tc->name : "");
        buf_puts(b, ",\"arguments\":");
        append_json_object_string(b, tc->arguments);
        buf_puts(b, "}}");
    }
    buf_putc(b, ']');
}

/* extra holds complete header lines, or is empty. */
static bool http_response_with(int fd, int code, const char *type, const char *extra, const char *body) {
    const char *reason = code == 200 ? "OK" :
                         code == 400 ? "Bad Request" :
                         code == 401 ? "Unauthorized" :
                         code == 408 ? "Request Timeout" :
                         code == 404 ? "Not Found" :
                         code == 500 ? "Internal Server Error" :
                         code == 503 ? "Service Unavailable" :
                         code == 529 ? "Overloaded" : "Error";
    buf h = {0};
    buf_printf(&h,
        "HTTP/1.1 %d %s\r\n"
        "Content-Type: %s\r\n"
        "Content-Length: %zu\r\n%s",
        code, reason, type, strlen(body), extra);
    if (g_enable_cors) {
        buf_puts(&h,
            "Access-Control-Allow-Origin: *\r\n"
            "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
            "Access-Control-Allow-Headers: *, Authorization\r\n");
    }
    buf_puts(&h, "Connection: close\r\n\r\n");
    bool ok = send_all(fd, h.ptr, h.len) && send_all(fd, body, strlen(body));
    buf_free(&h);
    return ok;
}

static bool http_response(int fd, int code, const char *type, const char *body) {
    return http_response_with(fd, code, type, "", body);
}

static bool http_error(int fd, int code, const char *msg) {
    buf b = {0};
    buf_puts(&b, "{\"error\":{\"message\":");
    json_escape(&b, msg);
    buf_printf(&b, ",\"type\":\"%s\"}}\n", code == 408 ? "request_timeout" : "invalid_request_error");
    bool ok = http_response(fd, code, "application/json", b.ptr);
    buf_free(&b);
    return ok;
}

static const char *context_length_error_param(const request *r) {
    if (!r) return "prompt";
    if (r->api == API_RESPONSES) return "input";
    return r->kind == REQ_COMPLETION ? "prompt" : "messages";
}

static bool request_exceeds_context(const request *r, int ctx_size) {
    /* Session sync needs one free slot for generation. */
    return r && r->prompt.len >= ctx_size;
}

static bool http_error_context_length_exceeded(int fd, const request *r,
                                               int n_prompt_tokens,
                                               int ctx_size) {
    buf b = {0};
    char msg[160];
    snprintf(msg, sizeof(msg),
             "Prompt has %d tokens, but the configured context size is %d tokens",
             n_prompt_tokens, ctx_size);

    if (r && r->api == API_ANTHROPIC) {
        buf_puts(&b, "{\"type\":\"error\",\"error\":{\"type\":\"invalid_request_error\",\"message\":");
        json_escape(&b, msg);
        buf_printf(&b, ",\"n_prompt_tokens\":%d,\"n_ctx\":%d}}\n",
                   n_prompt_tokens, ctx_size);
    } else {
        buf_puts(&b, "{\"error\":{\"message\":");
        json_escape(&b, msg);
        buf_puts(&b, ",\"type\":\"invalid_request_error\",\"param\":");
        json_escape(&b, context_length_error_param(r));
        buf_printf(&b,
                   ",\"code\":\"context_length_exceeded\",\"n_prompt_tokens\":%d,\"n_ctx\":%d}}\n",
                   n_prompt_tokens, ctx_size);
    }
    bool ok = http_response(fd, 400, "application/json", b.ptr);
    buf_free(&b);
    return ok;
}

/* Streaming is a translation state machine over the raw Q36 text.  The model
 * may produce <think> and QWEN_TOOL tool blocks; clients should receive those as
 * protocol-native reasoning/tool deltas, never as visible assistant text. */
static bool sse_headers(int fd) {
    buf h = {0};
    buf_puts(&h,
        "HTTP/1.1 200 OK\r\n"
        "Content-Type: text/event-stream\r\n"
        "Cache-Control: no-cache\r\n");
    if (g_enable_cors) {
        buf_puts(&h,
            "Access-Control-Allow-Origin: *\r\n"
            "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
            "Access-Control-Allow-Headers: *, Authorization\r\n");
    }
    buf_puts(&h, "Connection: close\r\n\r\n");
    bool ok = send_all(fd, h.ptr, h.len);
    buf_free(&h);
    return ok;
}

static bool sse_error(int fd, const request *r, const char *msg) {
    buf b = {0};
    if (r->api == API_ANTHROPIC)
        buf_puts(&b, "event: error\ndata: {\"type\":\"error\",\"error\":{\"type\":\"api_error\",\"message\":");
    else if (r->api == API_RESPONSES)
        buf_puts(&b, "event: error\ndata: {\"type\":\"error\",\"code\":\"server_error\",\"message\":");
    else
        buf_puts(&b, "data: {\"error\":{\"type\":\"server_error\",\"message\":");
    json_escape(&b, msg);
    buf_puts(&b, r->api == API_RESPONSES ? "}\n\n" : "}}\n\n");
    bool ok = send_all(fd, b.ptr, b.len);
    buf_free(&b);
    return ok;
}

static bool sse_chunk(int fd, const request *r, const char *id, const char *text, const char *finish) {
    buf b = {0};
    long now = (long)time(NULL);
    if (r->kind == REQ_CHAT) {
        buf_printf(&b, "data: {\"id\":\"%s\",\"object\":\"chat.completion.chunk\",\"created\":%ld,\"model\":", id, now);
        json_escape(&b, r->model);
        buf_puts(&b, ",\"choices\":[{\"index\":0,\"delta\":");
        if (text) {
            buf_puts(&b, "{\"content\":");
            json_escape(&b, text);
            buf_putc(&b, '}');
        } else {
            buf_puts(&b, finish ? "{}" : "{\"role\":\"assistant\"}");
        }
        buf_puts(&b, ",\"finish_reason\":");
        if (finish) json_escape(&b, finish); else buf_puts(&b, "null");
        buf_puts(&b, "}]}\n\n");
    } else {
        buf_printf(&b, "data: {\"id\":\"%s\",\"object\":\"text_completion\",\"created\":%ld,\"model\":", id, now);
        json_escape(&b, r->model);
        buf_puts(&b, ",\"choices\":[{\"text\":");
        json_escape(&b, text ? text : "");
        buf_puts(&b, ",\"index\":0,\"finish_reason\":");
        if (finish) json_escape(&b, finish); else buf_puts(&b, "null");
        buf_puts(&b, "}]}\n\n");
    }
    bool ok = send_all(fd, b.ptr, b.len);
    buf_free(&b);
    return ok;
}

/* Chat and Completions share this pair. OpenAI defines usage; timings uses
 * llama.cpp's names and covers only the prompt tokens evaluated this time. */
static void append_openai_usage(buf *b, const request *r, int prompt_tokens, int completion_tokens) {
    const request_metrics *m = &r->metrics;
    buf_printf(b,
        "\"usage\":{\"prompt_tokens\":%d,\"completion_tokens\":%d,\"total_tokens\":%d,"
        "\"prompt_tokens_details\":{\"cached_tokens\":%d},"
        "\"completion_tokens_details\":{\"reasoning_tokens\":%d}}",
        prompt_tokens, completion_tokens, prompt_tokens + completion_tokens,
        r->cached_tokens, m->reasoning);
    if (!m->decode_end) return;
    const int evaluated = prompt_tokens - r->cached_tokens;
    const double prompt_s = m->prefill_end - m->prefill_start;
    const double decode_s = m->decode_end - m->prefill_end;
    buf_printf(b,
        ",\"timings\":{\"cache_n\":%d,\"prompt_n\":%d,\"prompt_ms\":%.3f,\"prompt_per_second\":%.3f,"
        "\"predicted_n\":%d,\"predicted_ms\":%.3f,\"predicted_per_second\":%.3f",
        r->cached_tokens, evaluated, prompt_s * 1000.0, prompt_s > 0 ? evaluated / prompt_s : 0.0,
        completion_tokens, decode_s * 1000.0, decode_s > 0 ? completion_tokens / decode_s : 0.0);
    if (m->loop.reason) {
        buf_printf(b, ",\"loop_passes\":%d,\"loop_reason\":\"%s\"", m->loop.passes, m->loop.reason);
        if (m->loop.assessed)
            buf_printf(b, ",\"loop_score\":%.2f,\"loop_ms\":%.1f", m->loop.score, m->loop.seconds * 1000.0);
    }
    buf_putc(b, '}');
}

static bool sse_usage_chunk(int fd, const request *r, const char *id,
                            int prompt_tokens, int completion_tokens) {
    if (!r->stream_include_usage) return true;

    buf b = {0};
    long now = (long)time(NULL);
    if (r->kind == REQ_CHAT) {
        buf_printf(&b, "data: {\"id\":\"%s\",\"object\":\"chat.completion.chunk\",\"created\":%ld,\"model\":", id, now);
        json_escape(&b, r->model);
        buf_puts(&b, ",\"choices\":[],");
    } else {
        buf_printf(&b, "data: {\"id\":\"%s\",\"object\":\"text_completion\",\"created\":%ld,\"model\":", id, now);
        json_escape(&b, r->model);
        buf_puts(&b, ",\"choices\":[],");
    }
    append_openai_usage(&b, r, prompt_tokens, completion_tokens);
    buf_puts(&b, "}\n\n");

    bool ok = send_all(fd, b.ptr, b.len);
    buf_free(&b);
    return ok;
}

static bool sse_done(int fd, const request *r, const char *id,
                     int prompt_tokens, int completion_tokens) {
    return sse_usage_chunk(fd, r, id, prompt_tokens, completion_tokens) &&
           send_all(fd, "data: [DONE]\n\n", 14);
}

static bool sse_chat_finish(int fd, const request *r, const char *id, const char *content,
                            const char *reasoning, const tool_calls *calls, const char *finish,
                            int prompt_tokens, int completion_tokens) {
    if (!sse_chunk(fd, r, id, NULL, NULL)) return false;

    buf b = {0};
    long now = (long)time(NULL);
    if (reasoning && reasoning[0]) {
        buf_printf(&b, "data: {\"id\":\"%s\",\"object\":\"chat.completion.chunk\",\"created\":%ld,\"model\":", id, now);
        json_escape(&b, r->model);
        buf_puts(&b, ",\"choices\":[{\"index\":0,\"delta\":{\"reasoning_content\":");
        json_escape(&b, reasoning);
        buf_puts(&b, "},\"finish_reason\":null}]}\n\n");
    }
    if (content && content[0]) {
        buf_printf(&b, "data: {\"id\":\"%s\",\"object\":\"chat.completion.chunk\",\"created\":%ld,\"model\":", id, now);
        json_escape(&b, r->model);
        buf_puts(&b, ",\"choices\":[{\"index\":0,\"delta\":{\"content\":");
        json_escape(&b, content);
        buf_puts(&b, "},\"finish_reason\":null}]}\n\n");
    }
    if (calls && calls->len) {
        buf_printf(&b, "data: {\"id\":\"%s\",\"object\":\"chat.completion.chunk\",\"created\":%ld,\"model\":", id, now);
        json_escape(&b, r->model);
        buf_puts(&b, ",\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":");
        append_tool_call_deltas_json(&b, calls, id, &r->tool_orders);
        buf_puts(&b, "},\"finish_reason\":null}]}\n\n");
    }
    buf_printf(&b, "data: {\"id\":\"%s\",\"object\":\"chat.completion.chunk\",\"created\":%ld,\"model\":", id, now);
    json_escape(&b, r->model);
    buf_puts(&b, ",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":");
    json_escape(&b, finish);
    buf_puts(&b, "}]}\n\n");

    bool ok = send_all(fd, b.ptr, b.len) &&
              sse_done(fd, r, id, prompt_tokens, completion_tokens);
    buf_free(&b);
    return ok;
}

typedef enum {
    OPENAI_STREAM_THINKING,
    OPENAI_STREAM_TEXT,
    OPENAI_STREAM_TOOL,
    OPENAI_STREAM_SUPPRESS,
} openai_stream_mode;

typedef enum {
    OPENAI_TOOL_BETWEEN_INVOKES,
    OPENAI_TOOL_BETWEEN_PARAMS,
    OPENAI_TOOL_PARAM_VALUE,
    OPENAI_TOOL_BETWEEN_CALLS,
    OPENAI_TOOL_DONE,
    OPENAI_TOOL_ERROR,
} openai_tool_stream_state;

enum { RESP_NONE, RESP_REASONING, RESP_MESSAGE, RESP_TOOL };

typedef struct {
    long created_at;
    int index, sequence;
    int open;
    bool tool_started, native_prefix;
    buf reasoning;
    buf text;
    tool_calls previews;
    buf arguments;
} responses_stream;

static bool responses_text_delta(int fd, const char *id, responses_stream *st,
                                 int kind, const char *piece, size_t len);
static bool responses_tool_start(int fd, const char *id, responses_stream *st,
                                 const char *call_id, const char *name);
static bool responses_arguments_delta(int fd, responses_stream *st, const char *id, int index, int call,
                                      const char *piece, size_t len);

typedef struct {
    openai_tool_stream_state state;
    const tool_schema_order *order;
    const char *tool_calls_end;
    const char *invoke_start;
    const char *invoke_end;
    const char *param_start;
    const char *param_end;
    size_t parse_pos;
    int index;
    bool active;
    bool emitted_any;
    bool args_open;
    bool first_param;
    bool streaming_string;
    responses_stream *responses;
    char *param_name;
    char **ids;
    int ids_cap;
} openai_tool_stream;

typedef struct {
    openai_stream_mode mode;
    size_t emit_pos;
    bool active;
    bool checked_think_prefix;
    bool sent_reasoning;
    bool sent_content;
    responses_stream responses;
    openai_tool_stream tool;
} openai_stream;

static void openai_stream_start(const request *r, openai_stream *st) {
    memset(st, 0, sizeof(*st));
    st->active = true;
    st->mode = q36_think_mode_enabled(r->think_mode) ? OPENAI_STREAM_THINKING : OPENAI_STREAM_TEXT;
}

static void openai_tool_stream_free(openai_tool_stream *ts) {
    if (!ts) return;
    for (int i = 0; i < ts->ids_cap; i++) free(ts->ids[i]);
    free(ts->ids);
    free(ts->param_name);
    ts->ids = NULL;
    ts->param_name = NULL;
    ts->ids_cap = 0;
}

static void openai_stream_free(openai_stream *st) {
    if (!st) return;
    buf_free(&st->responses.reasoning);
    buf_free(&st->responses.text);
    buf_free(&st->responses.arguments);
    tool_calls_free(&st->responses.previews);
    openai_tool_stream_free(&st->tool);
}

static bool openai_tool_stream_has_id(const openai_tool_stream *ts,
                                      const char *id, int upto) {
    if (!ts || !id || !id[0]) return false;
    if (upto > ts->ids_cap) upto = ts->ids_cap;
    for (int i = 0; i < upto; i++) {
        if (ts->ids[i] && !strcmp(ts->ids[i], id)) return true;
    }
    return false;
}

static const char *openai_tool_stream_id(server *s, openai_tool_stream *ts,
                                         int index) {
    if (!ts || index < 0) return "";
    if (index >= ts->ids_cap) {
        int old = ts->ids_cap;
        int cap = old ? old : 4;
        while (cap <= index) cap *= 2;
        ts->ids = xrealloc(ts->ids, (size_t)cap * sizeof(ts->ids[0]));
        memset(ts->ids + old, 0, (size_t)(cap - old) * sizeof(ts->ids[0]));
        ts->ids_cap = cap;
    }
    if (!ts->ids[index]) {
        char id[64];
        for (;;) {
            random_tool_id(id, sizeof(id), ts->responses ? API_RESPONSES : API_OPENAI);
            if (!openai_tool_stream_has_id(ts, id, index) &&
                !tool_memory_has_id(s, id)) break;
        }
        ts->ids[index] = xstrdup(id);
    }
    return ts->ids[index];
}

static size_t text_stream_safe_limit(const char *raw, size_t start,
                                     size_t raw_len, bool has_tools,
                                     bool final);

static bool sse_chat_delta_n(int fd, const request *r, const char *id,
                             const char *field, const char *text, size_t len) {
    if (len == 0) return true;
    buf b = {0};
    long now = (long)time(NULL);
    buf_printf(&b, "data: {\"id\":\"%s\",\"object\":\"chat.completion.chunk\",\"created\":%ld,\"model\":", id, now);
    json_escape(&b, r->model);
    buf_puts(&b, ",\"choices\":[{\"index\":0,\"delta\":{");
    json_escape(&b, field);
    buf_putc(&b, ':');
    json_escape_n(&b, text, len);
    buf_puts(&b, "},\"finish_reason\":null}]}\n\n");
    bool ok = send_all(fd, b.ptr, b.len);
    buf_free(&b);
    return ok;
}

/* OpenAI clients can consume function.arguments as a stream of JSON text
 * fragments.  Q36 generates XML-ish QWEN_TOOL instead, so this parser switches to a
 * hidden tool mode at <...tool_calls>, emits the tool header once the invoke tag
 * is complete, then translates each parameter body into argument deltas while
 * holding only tiny tails for partial closing tags, UTF-8, and QWEN_TOOL entities. */
static bool sse_chat_tool_call_start_delta(int fd, const request *r, const char *id,
                                           int index, const char *tool_id,
                                           const char *name) {
    buf b = {0};
    long now = (long)time(NULL);
    buf_printf(&b, "data: {\"id\":\"%s\",\"object\":\"chat.completion.chunk\",\"created\":%ld,\"model\":", id, now);
    json_escape(&b, r->model);
    buf_puts(&b, ",\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":");
    buf_printf(&b, "%d", index);
    buf_puts(&b, ",\"id\":");
    json_escape(&b, tool_id ? tool_id : "");
    buf_puts(&b, ",\"type\":\"function\",\"function\":{\"name\":");
    json_escape(&b, name ? name : "");
    buf_puts(&b, ",\"arguments\":\"\"}}]},\"finish_reason\":null}]}\n\n");
    bool ok = send_all(fd, b.ptr, b.len);
    buf_free(&b);
    return ok;
}

static bool sse_chat_tool_call_args_delta_n(int fd, const request *r, const char *id,
                                            int index, const char *text, size_t len) {
    if (len == 0) return true;
    buf b = {0};
    long now = (long)time(NULL);
    buf_printf(&b, "data: {\"id\":\"%s\",\"object\":\"chat.completion.chunk\",\"created\":%ld,\"model\":", id, now);
    json_escape(&b, r->model);
    buf_puts(&b, ",\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":");
    buf_printf(&b, "%d", index);
    buf_puts(&b, ",\"function\":{\"arguments\":");
    json_escape_n(&b, text, len);
    buf_puts(&b, "}}]},\"finish_reason\":null}]}\n\n");
    bool ok = send_all(fd, b.ptr, b.len);
    buf_free(&b);
    return ok;
}

static bool raw_full_lit(const char *raw, size_t raw_len, size_t pos, const char *lit) {
    size_t n = strlen(lit);
    return pos <= raw_len && raw_len - pos >= n && !memcmp(raw + pos, lit, n);
}

static bool raw_partial_lit(const char *raw, size_t raw_len, size_t pos, const char *lit) {
    size_t n = strlen(lit);
    if (pos > raw_len || raw_len - pos >= n) return false;
    return !memcmp(raw + pos, lit, raw_len - pos);
}

static bool raw_partial_any(const char *raw, size_t raw_len, size_t pos,
                            const char *a, const char *b) {
    return raw_partial_lit(raw, raw_len, pos, a) || raw_partial_lit(raw, raw_len, pos, b);
}

static const char *find_lit_bounded(const char *s, size_t n, const char *lit) {
    size_t m = strlen(lit);
    if (m == 0) return s;
    if (n < m) return NULL;
    for (size_t i = 0; i <= n - m; i++) {
        if (!memcmp(s + i, lit, m)) return s + i;
    }
    return NULL;
}

typedef enum {
    QWEN_TOOL_DECODE_OUTSIDE,
    QWEN_TOOL_DECODE_STRUCTURAL,
    QWEN_TOOL_DECODE_PAYLOAD,
} qwen_tool_decode_state;

typedef enum {
    QWEN_TOOL_TRACK_SEARCH,
    QWEN_TOOL_TRACK_STRUCTURAL,
    QWEN_TOOL_TRACK_PAYLOAD,
    QWEN_TOOL_TRACK_DONE,
} qwen_tool_track_mode;

static const qwen_tool_syntax qwen_tool_syntaxes[] = {
    {
        Q36_TOOL_CALLS_START, Q36_TOOL_CALLS_END,
        Q36_INVOKE_START, Q36_INVOKE_END,
        Q36_PARAM_START, Q36_PARAM_END,
    },
};

typedef struct {
    qwen_tool_track_mode mode;
    qwen_tool_decode_state decode;
    const qwen_tool_syntax *syn;
    size_t start, pos;
} qwen_tool_decode_tracker;


static size_t qwen_tool_max_tool_start_len(void) {
    size_t max = 0;
    for (size_t i = 0; i < sizeof(qwen_tool_syntaxes) / sizeof(qwen_tool_syntaxes[0]); i++) {
        size_t n = strlen(qwen_tool_syntaxes[i].tool_calls_start);
        if (n > max) max = n;
    }
    return max;
}

static bool qwen_tool_find_tool_start(const char *raw, size_t raw_len,
                                 size_t *pos_out,
                                 const qwen_tool_syntax **syn_out) {
    const char *best = NULL;
    const qwen_tool_syntax *best_syn = NULL;
    for (size_t i = 0; i < sizeof(qwen_tool_syntaxes) / sizeof(qwen_tool_syntaxes[0]); i++) {
        const char *p = find_lit_bounded(raw, raw_len, qwen_tool_syntaxes[i].tool_calls_start);
        if (p && (!best || p < best)) {
            best = p;
            best_syn = &qwen_tool_syntaxes[i];
        }
    }
    if (!best) return false;
    *pos_out = (size_t)(best - raw) + strlen(best_syn->tool_calls_start);
    *syn_out = best_syn;
    return true;
}

static bool qwen_tool_find_tool_start_from(const char *raw, size_t raw_len,
                                      size_t start,
                                      size_t *pos_out,
                                      const qwen_tool_syntax **syn_out) {
    if (start > raw_len) return false;
    size_t rel = 0;
    if (!qwen_tool_find_tool_start(raw + start, raw_len - start, &rel, syn_out)) {
        return false;
    }
    *pos_out = start + rel;
    return true;
}

static bool raw_suffix_partial_lit(const char *raw, size_t raw_len,
                                   const char *lit, size_t min_len) {
    size_t lit_len = strlen(lit);
    if (!raw || raw_len == 0 || lit_len == 0) return false;
    size_t max = raw_len < lit_len ? raw_len : lit_len - 1;
    for (size_t n = min_len; n <= max; n++) {
        if (!memcmp(raw + raw_len - n, lit, n)) return true;
    }
    return false;
}

#ifdef Q36_SERVER_TEST
/* Slow reference recognizer used by tests. */
static qwen_tool_decode_state qwen_tool_decode_state_for_text(const char *raw, size_t raw_len) {
    if (!raw || raw_len == 0) return QWEN_TOOL_DECODE_OUTSIDE;

    size_t pos = 0;
    const qwen_tool_syntax *syn = NULL;
    if (!qwen_tool_find_tool_start(raw, raw_len, &pos, &syn)) {
        return QWEN_TOOL_DECODE_OUTSIDE;
    }

    for (;;) {
        while (pos < raw_len && isspace((unsigned char)raw[pos])) pos++;
        if (pos >= raw_len) return QWEN_TOOL_DECODE_STRUCTURAL;

        if (raw_full_lit(raw, raw_len, pos, syn->tool_calls_end)) {
            return QWEN_TOOL_DECODE_OUTSIDE;
        }
        if (raw_full_lit(raw, raw_len, pos, syn->invoke_end)) {
            pos += strlen(syn->invoke_end);
            continue;
        }
        if (raw_full_lit(raw, raw_len, pos, syn->invoke_start)) {
            const char *tag_end = memchr(raw + pos, '>', raw_len - pos);
            if (!tag_end) return QWEN_TOOL_DECODE_STRUCTURAL;
            pos = (size_t)(tag_end - raw) + 1;
            continue;
        }
        if (raw_full_lit(raw, raw_len, pos, syn->param_start)) {
            const char *tag_end_ptr = memchr(raw + pos, '>', raw_len - pos);
            if (!tag_end_ptr) return QWEN_TOOL_DECODE_STRUCTURAL;
            size_t tag_end = (size_t)(tag_end_ptr - raw) + 1;
            pos = tag_end;
            const char *end = find_lit_bounded(raw + pos, raw_len - pos, syn->param_end);
            if (!end) {
                if (raw_suffix_partial_lit(raw, raw_len, syn->param_end, 2))
                    return QWEN_TOOL_DECODE_STRUCTURAL;
                return QWEN_TOOL_DECODE_PAYLOAD;
            }
            pos = (size_t)(end - raw) + strlen(syn->param_end);
            continue;
        }

        for (size_t i = 0; i < sizeof(qwen_tool_syntaxes) / sizeof(qwen_tool_syntaxes[0]); i++) {
            if (raw_partial_lit(raw, raw_len, pos, qwen_tool_syntaxes[i].tool_calls_end) ||
                raw_partial_lit(raw, raw_len, pos, qwen_tool_syntaxes[i].invoke_start) ||
                raw_partial_lit(raw, raw_len, pos, qwen_tool_syntaxes[i].invoke_end) ||
                raw_partial_lit(raw, raw_len, pos, qwen_tool_syntaxes[i].param_start) ||
                raw_partial_lit(raw, raw_len, pos, qwen_tool_syntaxes[i].param_end))
            {
                return QWEN_TOOL_DECODE_STRUCTURAL;
            }
        }
        return QWEN_TOOL_DECODE_STRUCTURAL;
    }
}
#endif

static bool qwen_tool_decode_state_is_tool(qwen_tool_decode_state state) {
    return state != QWEN_TOOL_DECODE_OUTSIDE;
}

static bool qwen_tool_decode_state_uses_payload_sampling(qwen_tool_decode_state state) {
    return state == QWEN_TOOL_DECODE_PAYLOAD;
}

static void qwen_tool_decode_tracker_init(qwen_tool_decode_tracker *dt) {
    memset(dt, 0, sizeof(*dt));
    dt->mode = QWEN_TOOL_TRACK_SEARCH;
    dt->decode = QWEN_TOOL_DECODE_OUTSIDE;
}

/* Names and split tags belong to the protocol: the next token can change
 * sampling without containing an angle bracket. Draft only in plain text,
 * reasoning and argument values. */
static bool qwen_tool_allows_draft(const qwen_tool_decode_tracker *dt,
                                   const char *text, size_t len) {
    if (qwen_tool_decode_state_is_tool(dt->decode))
        return qwen_tool_decode_state_uses_payload_sampling(dt->decode) &&
               !raw_suffix_partial_lit(text, len, dt->syn->param_end, 1);
    for (size_t i = 0; i < sizeof(qwen_tool_syntaxes) / sizeof(qwen_tool_syntaxes[0]); i++)
        if (raw_suffix_partial_lit(text, len, qwen_tool_syntaxes[i].tool_calls_start, 1)) return false;
    return !raw_suffix_partial_lit(text, len, "<think>", 1) &&
           !raw_suffix_partial_lit(text, len, "</think>", 1);
}

/* Track where generation is inside a QWEN_TOOL tool call.  This is intentionally a
 * forgiving recognizer, not a validator: malformed QWEN_TOOL still gets parsed later
 * by the normal tool-call parser.  Here we only need enough state to decide
 * whether the next token belongs to protocol syntax or arbitrary payload. */
static void qwen_tool_decode_tracker_update(qwen_tool_decode_tracker *dt,
                                       const char *raw, size_t raw_len) {
    if (!dt || !raw) return;

    for (;;) {
        if (dt->mode == QWEN_TOOL_TRACK_SEARCH || dt->mode == QWEN_TOOL_TRACK_DONE) {
            size_t pos = 0;
            const qwen_tool_syntax *syn = NULL;
            if (!qwen_tool_find_tool_start_from(raw, raw_len, dt->pos, &pos, &syn)) {
                size_t hold = qwen_tool_max_tool_start_len();
                if (raw_len > hold && raw_len - hold > dt->pos) dt->pos = raw_len - hold;
                dt->decode = QWEN_TOOL_DECODE_OUTSIDE;
                return;
            }
            dt->syn = syn;
            dt->start = pos - strlen(syn->tool_calls_start);
            dt->pos = pos;
            dt->mode = QWEN_TOOL_TRACK_STRUCTURAL;
            dt->decode = QWEN_TOOL_DECODE_STRUCTURAL;
        }

        if (dt->mode == QWEN_TOOL_TRACK_PAYLOAD) {
            while (dt->pos < raw_len) {
                if (raw_full_lit(raw, raw_len, dt->pos, dt->syn->param_end)) {
                    dt->pos += strlen(dt->syn->param_end);
                    dt->mode = QWEN_TOOL_TRACK_STRUCTURAL;
                    dt->decode = QWEN_TOOL_DECODE_STRUCTURAL;
                    goto structural;
                }
                if (raw_partial_lit(raw, raw_len, dt->pos, dt->syn->param_end)) {
                    dt->decode = raw_len - dt->pos >= 2 ?
                        QWEN_TOOL_DECODE_STRUCTURAL : QWEN_TOOL_DECODE_PAYLOAD;
                    return;
                }
                dt->pos++;
            }
            dt->decode = QWEN_TOOL_DECODE_PAYLOAD;
            return;
        }

structural:
        while (dt->mode == QWEN_TOOL_TRACK_STRUCTURAL) {
            while (dt->pos < raw_len && isspace((unsigned char)raw[dt->pos])) dt->pos++;
            if (dt->pos >= raw_len) {
                dt->decode = QWEN_TOOL_DECODE_STRUCTURAL;
                return;
            }

            if (raw_full_lit(raw, raw_len, dt->pos, dt->syn->tool_calls_end)) {
                dt->mode = QWEN_TOOL_TRACK_DONE;
                dt->pos += strlen(dt->syn->tool_calls_end);
                dt->decode = QWEN_TOOL_DECODE_OUTSIDE;
                return;
            }
            if (raw_full_lit(raw, raw_len, dt->pos, dt->syn->invoke_end)) {
                dt->pos += strlen(dt->syn->invoke_end);
                continue;
            }
            if (raw_full_lit(raw, raw_len, dt->pos, dt->syn->invoke_start)) {
                const char *tag_end = memchr(raw + dt->pos, '>', raw_len - dt->pos);
                if (!tag_end) {
                    dt->decode = QWEN_TOOL_DECODE_STRUCTURAL;
                    return;
                }
                dt->pos = (size_t)(tag_end - raw) + 1;
                continue;
            }
            if (raw_full_lit(raw, raw_len, dt->pos, dt->syn->param_start)) {
                const char *tag_end = memchr(raw + dt->pos, '>', raw_len - dt->pos);
                if (!tag_end) {
                    dt->decode = QWEN_TOOL_DECODE_STRUCTURAL;
                    return;
                }
                size_t tag_after = (size_t)(tag_end - raw) + 1;
                dt->pos = tag_after;
                dt->mode = QWEN_TOOL_TRACK_PAYLOAD;
                dt->decode = QWEN_TOOL_DECODE_PAYLOAD;
                break;
            }

            if (raw_partial_lit(raw, raw_len, dt->pos, dt->syn->tool_calls_end) ||
                raw_partial_lit(raw, raw_len, dt->pos, dt->syn->invoke_start) ||
                raw_partial_lit(raw, raw_len, dt->pos, dt->syn->invoke_end) ||
                raw_partial_lit(raw, raw_len, dt->pos, dt->syn->param_start) ||
                raw_partial_lit(raw, raw_len, dt->pos, dt->syn->param_end))
            {
                dt->decode = QWEN_TOOL_DECODE_STRUCTURAL;
                return;
            }

            dt->decode = QWEN_TOOL_DECODE_STRUCTURAL;
            return;
        }
    }
}

static void observe_tool_markers(const qwen_tool_decode_tracker *tracker,
                                 const char *scan, bool *saw_start,
                                 bool *saw_end, bool *orphan_end) {
    if (tracker->syn) *saw_start = true;
    if (tracker->mode == QWEN_TOOL_TRACK_DONE) *saw_end = true;
    else if (!*saw_start && scan && find_any_tool_end(scan) && orphan_end)
        *orphan_end = true;
}

static bool complete_tool_text(const char *text) {
    if (!text || !find_any_tool_end(text)) return false;
    char *content = NULL, *reasoning = NULL;
    tool_calls calls = {0};
    bool complete = parse_generated_message_ex(text, false, NULL,
        &content, &reasoning, &calls) && calls.len > 0;
    free(content);
    free(reasoning);
    tool_calls_free(&calls);
    return complete;
}

static bool openai_tool_emit_args_fragment(int fd, const request *r, const char *id,
                                           openai_tool_stream *ts,
                                           const char *text, size_t len) {
    if (ts->responses) {
        responses_stream *st = ts->responses;
        buf_append(&st->arguments, text, len);
        return responses_arguments_delta(fd, st, id, st->index + ts->index, ts->index, text, len);
    }
    return sse_chat_tool_call_args_delta_n(fd, r, id, ts->index, text, len);
}

static bool openai_tool_emit_string_value(int fd, const request *r, const char *id,
                                          openai_tool_stream *ts,
                                          const char *text, size_t len) {
    if (len == 0) return true;
    buf frag = {0};
    json_escape_fragment_n(&frag, text, len);
    bool ok = openai_tool_emit_args_fragment(fd, r, id, ts, frag.ptr ? frag.ptr : "", frag.len);
    buf_free(&frag);
    return ok;
}

static bool openai_tool_emit_param_prefix(int fd, const request *r, const char *id,
                                          openai_tool_stream *ts,
                                          const char *name, bool is_string) {
    buf frag = {0};
    if (ts->first_param) ts->first_param = false;
    else buf_putc(&frag, ',');
    json_escape(&frag, name ? name : "");
    buf_putc(&frag, ':');
    if (is_string) buf_putc(&frag, '"');
    bool ok = openai_tool_emit_args_fragment(fd, r, id, ts, frag.ptr ? frag.ptr : "", frag.len);
    buf_free(&frag);
    return ok;
}

static bool openai_tool_stream_init(openai_tool_stream *ts, const char *raw,
                                    size_t raw_len, size_t pos) {
    openai_tool_stream_free(ts);
    memset(ts, 0, sizeof(*ts));
    ts->active = true;
    ts->state = OPENAI_TOOL_BETWEEN_INVOKES;
    ts->parse_pos = pos;
    if (raw_full_lit(raw, raw_len, pos, Q36_TOOL_CALLS_START)) {
        ts->parse_pos += strlen(Q36_TOOL_CALLS_START);
        ts->tool_calls_end = Q36_TOOL_CALLS_END;
        ts->invoke_start = Q36_INVOKE_START;
        ts->invoke_end = Q36_INVOKE_END;
        ts->param_start = Q36_PARAM_START;
        ts->param_end = Q36_PARAM_END;
    } else {
        ts->active = false;
        ts->state = OPENAI_TOOL_ERROR;
        return false;
    }
    return true;
}

static bool openai_tool_stream_fail(openai_tool_stream *ts) {
    ts->active = false;
    ts->state = OPENAI_TOOL_ERROR;
    return true;
}

static bool openai_tool_start_invoke(int fd, server *s, const request *r, const char *id,
                                     openai_tool_stream *ts,
                                     const char *raw, size_t raw_len) {
    const char *tag_end = memchr(raw + ts->parse_pos, '>', raw_len - ts->parse_pos);
    if (!tag_end) return true;
    char *tag = xstrndup(raw + ts->parse_pos, (size_t)(tag_end - (raw + ts->parse_pos) + 1));
    char *name = qwen_tool_tag_value(tag, ts->invoke_start);
    free(tag);
    if (!name) return openai_tool_stream_fail(ts);
    ts->order = tool_schema_orders_find(&r->tool_orders, name);

    const char *tool_id = openai_tool_stream_id(s, ts, ts->index);
    bool ok = ts->responses ? responses_tool_start(fd, id, ts->responses, tool_id, name) :
                               sse_chat_tool_call_start_delta(fd, r, id, ts->index, tool_id, name);
    if (ok) ok = openai_tool_emit_args_fragment(fd, r, id, ts, "{", 1);
    free(name);
    if (!ok) return false;

    ts->emitted_any = true;
    ts->args_open = true;
    ts->first_param = true;
    ts->parse_pos = (size_t)(tag_end - raw) + 1;
    ts->state = OPENAI_TOOL_BETWEEN_PARAMS;
    return true;
}

static bool openai_tool_start_param(int fd, const request *r, const char *id,
                                    openai_tool_stream *ts,
                                    const char *raw, size_t raw_len) {
    (void)fd;
    (void)r;
    (void)id;
    const char *tag_end = memchr(raw + ts->parse_pos, '>', raw_len - ts->parse_pos);
    if (!tag_end) return true;
    char *tag = xstrndup(raw + ts->parse_pos, (size_t)(tag_end - (raw + ts->parse_pos) + 1));
    char *name = qwen_tool_tag_value(tag, ts->param_start);
    free(tag);
    if (!name) {
        free(name);
        return openai_tool_stream_fail(ts);
    }
    free(ts->param_name);
    ts->param_name = name;
    ts->parse_pos = (size_t)(tag_end - raw) + 1;
    ts->state = OPENAI_TOOL_PARAM_VALUE;
    return true;
}

/* A declared string has a known JSON representation before the closing
 * tag arrives. Hold a possible final newline, split UTF-8 and delimiter
 * escapes until their meaning is unambiguous. Other types need a full value. */
static bool responses_string_update(int fd, const request *r, const char *id,
                                    openai_tool_stream *ts, const char *raw,
                                    size_t end, bool closed) {
    if (!ts->streaming_string) {
        if (!openai_tool_emit_param_prefix(fd, r, id, ts, ts->param_name, true)) return false;
        ts->streaming_string = true;
        if (ts->parse_pos < end && raw[ts->parse_pos] == '\n') ts->parse_pos++;
    }
    size_t start = ts->parse_pos, limit = end;
    if (!closed) {
        for (size_t i = start; i < end; i++) {
            if ((raw[i] == '<' && raw_partial_lit(raw, end, i, ts->param_end)) ||
                (raw[i] == '&' && q36_tool_text_partial_escape(raw+i, end-i, ts->param_end))) {
                limit = i;
                break;
            }
        }
        limit = utf8_stream_safe_len(raw, start, limit, false);
    }
    if (limit > start && raw[limit-1] == '\n') limit--;
    if (limit > start) {
        char *plain = xstrndup(raw + start, limit - start);
        q36_tool_text_unescape(plain, ts->param_end);
        bool ok = openai_tool_emit_string_value(fd, r, id, ts, plain, strlen(plain));
        free(plain);
        if (!ok) return false;
        ts->parse_pos = limit;
    }
    if (closed) {
        if (!openai_tool_emit_args_fragment(fd, r, id, ts, "\"", 1)) return false;
        ts->streaming_string = false;
    }
    return true;
}

static bool openai_tool_finish_param(int fd, const request *r, const char *id,
                                     openai_tool_stream *ts,
                                     const char *raw, size_t value_end) {
    const char *value = raw + ts->parse_pos;
    size_t len = value_end - ts->parse_pos;
    if (len && value[0] == '\n') {
        value++;
        len--;
    }
    if (len && value[len - 1] == '\n') len--;
    char *plain = xstrndup(value, len);
    q36_tool_text_unescape(plain, Q36_PARAM_END);
    tool_schema_fix_boolean(ts->order, ts->param_name, plain);
    bool json_value = !tool_schema_property_is_string(ts->order, ts->param_name) &&
                      json_raw_value_is_complete(plain);
    if (!openai_tool_emit_param_prefix(fd, r, id, ts, ts->param_name,
                                       !json_value)) {
        free(plain);
        return false;
    }
    bool ok;
    if (json_value) {
        char *minified = json_minify_raw_value(plain);
        ok = openai_tool_emit_args_fragment(fd, r, id, ts,
                                            minified, strlen(minified));
        free(minified);
    } else {
        ok = openai_tool_emit_string_value(fd, r, id, ts, plain, strlen(plain)) &&
             openai_tool_emit_args_fragment(fd, r, id, ts, "\"", 1);
    }
    free(plain);
    if (!ok) return false;
    return true;
}

static bool openai_tool_stream_update(int fd, server *s, const request *r, const char *id,
                                      openai_tool_stream *ts,
                                      const char *raw, size_t raw_len) {
    while (ts->active && ts->parse_pos < raw_len) {
        if (ts->state == OPENAI_TOOL_BETWEEN_CALLS) {
            while (ts->parse_pos < raw_len && isspace((unsigned char)raw[ts->parse_pos]))
                ts->parse_pos++;
            if (ts->parse_pos >= raw_len) return true;
            if (raw_partial_lit(raw, raw_len, ts->parse_pos, Q36_TOOL_CALLS_START))
                return true;
            if (!raw_full_lit(raw, raw_len, ts->parse_pos, Q36_TOOL_CALLS_START))
                return openai_tool_stream_fail(ts);
            ts->parse_pos += strlen(Q36_TOOL_CALLS_START);
            ts->state = OPENAI_TOOL_BETWEEN_INVOKES;
            continue;
        }

        if (ts->state == OPENAI_TOOL_BETWEEN_INVOKES) {
            while (ts->parse_pos < raw_len && isspace((unsigned char)raw[ts->parse_pos])) ts->parse_pos++;
            if (ts->parse_pos >= raw_len) return true;
            if (raw_full_lit(raw, raw_len, ts->parse_pos, ts->tool_calls_end)) {
                ts->parse_pos += strlen(ts->tool_calls_end);
                ts->state = OPENAI_TOOL_BETWEEN_CALLS;
                continue;
            }
            if (raw_partial_any(raw, raw_len, ts->parse_pos, ts->tool_calls_end, ts->invoke_start)) return true;
            if (raw_full_lit(raw, raw_len, ts->parse_pos, ts->invoke_start)) {
                size_t before_pos = ts->parse_pos;
                openai_tool_stream_state before_state = ts->state;
                if (!openai_tool_start_invoke(fd, s, r, id, ts, raw, raw_len)) return false;
                if (ts->parse_pos == before_pos && ts->state == before_state) return true;
                continue;
            }
            return openai_tool_stream_fail(ts);
        }

        if (ts->state == OPENAI_TOOL_BETWEEN_PARAMS) {
            while (ts->parse_pos < raw_len && isspace((unsigned char)raw[ts->parse_pos])) ts->parse_pos++;
            if (ts->parse_pos >= raw_len) return true;
            if (raw_full_lit(raw, raw_len, ts->parse_pos, ts->invoke_end)) {
                if (ts->args_open &&
                    !openai_tool_emit_args_fragment(fd, r, id, ts, "}", 1)) return false;
                if (ts->responses) {
                    responses_stream *st = ts->responses;
                    st->previews.v[ts->index].arguments = buf_take(&st->arguments);
                }
                ts->args_open = false;
                ts->parse_pos += strlen(ts->invoke_end);
                ts->index++;
                ts->state = OPENAI_TOOL_BETWEEN_INVOKES;
                continue;
            }
            if (raw_partial_any(raw, raw_len, ts->parse_pos, ts->invoke_end, ts->param_start)) return true;
            if (raw_full_lit(raw, raw_len, ts->parse_pos, ts->param_start)) {
                size_t before_pos = ts->parse_pos;
                openai_tool_stream_state before_state = ts->state;
                if (!openai_tool_start_param(fd, r, id, ts, raw, raw_len)) return false;
                if (ts->parse_pos == before_pos && ts->state == before_state) return true;
                continue;
            }
            return openai_tool_stream_fail(ts);
        }

        if (ts->state == OPENAI_TOOL_PARAM_VALUE) {
            const char *end = find_lit_bounded(raw + ts->parse_pos,
                                               raw_len - ts->parse_pos,
                                               ts->param_end);
            size_t limit = end ? (size_t)(end - raw) : raw_len;
            if (ts->responses && tool_schema_property_is_string(ts->order, ts->param_name)) {
                if (!responses_string_update(fd, r, id, ts, raw, limit, end != NULL)) return false;
            } else if (end && !openai_tool_finish_param(fd, r, id, ts, raw, limit)) return false;
            if (!end) return true;
            free(ts->param_name);
            ts->param_name = NULL;
            ts->parse_pos = limit + strlen(ts->param_end);
            ts->state = OPENAI_TOOL_BETWEEN_PARAMS;
            continue;
        }

        return true;
    }
    return true;
}

static bool openai_text_delta(int fd, const request *r, const char *id, openai_stream *st,
                              int kind, const char *piece, size_t len) {
    if (r->api == API_RESPONSES)
        return responses_text_delta(fd, id, &st->responses, kind, piece, len);
    return sse_chat_delta_n(fd, r, id, kind == RESP_REASONING ? "reasoning_content" : "content",
                            piece, len);
}

static bool openai_sse_stream_update(int fd, server *s, const request *r, const char *id,
                                     openai_stream *st,
                                     const char *raw, size_t raw_len,
                                     bool final) {
    if (!st->active || !raw) return true;

    if (st->mode == OPENAI_STREAM_THINKING) {
        if (!st->checked_think_prefix) {
            const char *open = "<think>";
            const size_t open_len = strlen(open);
            if (raw_len < open_len && !strncmp(raw, open, raw_len) && !final) {
                return true;
            }
            if (raw_len >= open_len && !strncmp(raw, open, open_len)) {
                st->emit_pos = open_len;
            }
            st->checked_think_prefix = true;
        }

        const char *close = strstr(raw + st->emit_pos, "</think>");
        const char *tool = r->has_tools ?
            find_any_tool_start(raw + st->emit_pos) : NULL;
        const bool tool_before_close = tool && (!close || tool < close);
        const bool complete_tool =
            tool_before_close && complete_tool_text(tool);
        size_t limit;
        if (tool_before_close) {
            limit = trim_tool_separator_ws(raw, st->emit_pos,
                                           (size_t)(tool - raw));
        } else if (close) {
            limit = (size_t)(close - raw);
        } else if (final) {
            limit = raw_len;
        } else {
            size_t hold = strlen("</think>") - 1;
            if (r->has_tools && strlen(Q36_TOOL_CALLS_START) - 1 > hold)
                hold = strlen(Q36_TOOL_CALLS_START) - 1;
            limit = raw_len > hold ? raw_len - hold : st->emit_pos;
            limit = utf8_stream_safe_len(raw, st->emit_pos, limit, false);
        }

        if (limit > st->emit_pos) {
            if (!openai_text_delta(fd, r, id, st, RESP_REASONING,
                                   raw + st->emit_pos,
                                   limit - st->emit_pos)) return false;
            st->sent_reasoning = true;
            st->emit_pos = limit;
        }

        if (tool_before_close) {
            if (complete_tool) {
                st->emit_pos = (size_t)(tool - raw);
                st->mode = OPENAI_STREAM_SUPPRESS;
            }
            return true;
        }

        if (close) {
            st->emit_pos = (size_t)(close - raw) + strlen("</think>");
            st->mode = OPENAI_STREAM_TEXT;
        } else if (final) {
            st->mode = OPENAI_STREAM_SUPPRESS;
            return true;
        } else {
            return true;
        }
    }

    if (st->mode == OPENAI_STREAM_TEXT) {
        const char *tool = r->has_tools ? find_any_tool_start(raw + st->emit_pos) : NULL;
        size_t limit = text_stream_safe_limit(raw, st->emit_pos, raw_len,
                                              r->has_tools, final);

        if (limit > st->emit_pos) {
            if (!openai_text_delta(fd, r, id, st, RESP_MESSAGE,
                                   raw + st->emit_pos,
                                   limit - st->emit_pos)) return false;
            st->sent_content = true;
            st->emit_pos = limit;
        }

        if (tool) {
            st->emit_pos = (size_t)(tool - raw);
            if (openai_tool_stream_init(&st->tool, raw, raw_len, st->emit_pos)) {
                if (r->api == API_RESPONSES) {
                    st->tool.responses = &st->responses;
                    st->responses.tool_started = true;
                }
                st->mode = OPENAI_STREAM_TOOL;
            } else {
                st->mode = OPENAI_STREAM_SUPPRESS;
            }
        } else if (final) {
            st->mode = OPENAI_STREAM_SUPPRESS;
        }
    }

    if (st->mode == OPENAI_STREAM_TOOL) {
        if (!openai_tool_stream_update(fd, s, r, id, &st->tool, raw, raw_len)) return false;
        if (final && st->tool.state == OPENAI_TOOL_BETWEEN_CALLS) {
            st->tool.active = false;
            st->tool.state = OPENAI_TOOL_DONE;
        }
        if (!st->tool.active) st->mode = OPENAI_STREAM_SUPPRESS;
    }
    return true;
}

/* Native calls reach the shared XML parser only once closed. Preview the
 * leading string fields while their body is still growing. Stop at any
 * ambiguous value and let the validated call supply the remaining bytes. */
static char *responses_native_name(const native_tool_stream *native, bool muse,
                                   const char **p) {
    const char *header = native->header.ptr;
    if (!header || !*header) return NULL;
    if (muse) {
        const char *to = strstr(header, " to=");
        if (!to || !muse_tag(p, "<atem:function_calls>")) return NULL;
        char *name = muse_attr(p, "<atem:invoke name=\"");
        if (name && (!strcmp(to+4, name) || !strcmp(to+4, "tool"))) return name;
        free(name);
        return NULL;
    }
    if (strpbrk(header, "<>= \t\r\n")) return NULL;
    json_ws(p);
    if (**p != '{') return NULL;
    (*p)++;
    for (int i = 0; i < 2; i++) {
        char *key = NULL, *value = NULL;
        if (!json_string(p, &key)) break;
        bool args = !strcmp(key, "args");
        free(key);
        json_ws(p);
        if (**p != ':') break;
        (*p)++;
        json_ws(p);
        if (args && **p == '{') {
            (*p)++;
            return xstrdup(header);
        }
        if (!json_string(p, &value)) break;
        free(value);
        json_ws(p);
        if (**p != ',') break;
        (*p)++;
    }
    return NULL;
}

static bool responses_native_update(int fd, server *s, const request *r, const char *id,
                                     openai_stream *st, const native_tool_stream *native,
                                     bool muse, const buf *text) {
    openai_tool_stream *ts = &st->tool;
    responses_stream *rs = &st->responses;
    /* A stop suffix or a repeated call may replace the whole native frame. */
    if (r->stops.max_len || r->repeated_inkling_call) return true;
    if (!native->in_body) {
        if (rs->native_prefix) ts->active = false;
        return true;
    }
    if (!native->body.len) return true;
    const char *body = native->body.ptr, *p = body;
    if (!rs->native_prefix) {
        if (st->mode != OPENAI_STREAM_TEXT) return true;
        char *name = responses_native_name(native, muse, &p);
        if (!name) return true;
        size_t end = text->len ? trim_tool_separator_ws(text->ptr, st->emit_pos, text->len) : 0;
        ts->responses = rs;
        ts->order = tool_schema_orders_find(&r->tool_orders, name);
        const char *call_id = openai_tool_stream_id(s, ts, 0);
        bool ok = (end <= st->emit_pos ||
                   responses_text_delta(fd, id, rs, RESP_MESSAGE, text->ptr + st->emit_pos,
                                        end - st->emit_pos)) &&
                  responses_tool_start(fd, id, rs, call_id, name) &&
                  openai_tool_emit_args_fragment(fd, r, id, ts, "{", 1);
        free(name);
        if (!ok) return false;
        st->mode = OPENAI_STREAM_SUPPRESS;
        rs->native_prefix = true;
        ts->active = ts->first_param = true;
        ts->parse_pos = p - body;
    }
    const char *end = body + native->body.len;
    const char *close = muse ? "</atem:parameter>" : "\"";
    while (ts->active && ts->parse_pos < native->body.len) {
        p = body + ts->parse_pos;
        if (!ts->streaming_string) {
            char *key = NULL;
            if (muse) {
                key = muse_attr(&p, "<atem:parameter name=\"");
                if (!key) break;
            } else {
                json_ws(&p);
                if (!ts->first_param && *p == ',') p++;
                if (!json_string(&p, &key)) break;
                json_ws(&p);
                if (*p != ':') { free(key); break; }
                p++;
                json_ws(&p);
                if (*p != '"') { free(key); break; }
                p++;
            }
            if (!tool_schema_property_is_string(ts->order, key)) {
                free(key);
                ts->active = false;
                break;
            }
            bool ok = openai_tool_emit_param_prefix(fd, r, id, ts, key, true);
            free(key);
            if (!ok) return false;
            ts->streaming_string = true;
            ts->parse_pos = p - body;
        }
        const char *start = p;
        while (p < end && *p != *close && (muse || *p != '\\')) p++;
        size_t len = utf8_stream_safe_len(start, 0, p - start, false);
        if (!openai_tool_emit_string_value(fd, r, id, ts, start, len)) return false;
        ts->parse_pos += len;
        if (start + len != p || p == end) break;
        if (!muse && *p == '\\') {
            char *value = NULL;
            size_t n = json_decode_escape(p, end - p, &value);
            if (!n) break;
            bool ok = openai_tool_emit_string_value(fd, r, id, ts, value, strlen(value));
            free(value);
            if (!ok) return false;
            ts->parse_pos += n;
        } else if (!strncmp(p, close, strlen(close))) {
            if (!openai_tool_emit_args_fragment(fd, r, id, ts, "\"", 1)) return false;
            ts->streaming_string = false;
            ts->parse_pos += strlen(close);
        } else {
            if (raw_partial_lit(body, native->body.len, ts->parse_pos, close)) break;
            if (!openai_tool_emit_string_value(fd, r, id, ts, p, 1)) return false;
            ts->parse_pos++;
        }
    }
    return true;
}

static bool openai_sse_finish_live(int fd, server *s, const request *r, const char *id,
                                   openai_stream *st, const char *raw,
                                   size_t raw_len, const tool_calls *calls,
                                   const char *finish, int prompt_tokens,
                                   int completion_tokens) {
    if (!openai_sse_stream_update(fd, s, r, id, st, raw, raw_len, true)) return false;

    buf b = {0};
    long now = (long)time(NULL);
    if (calls && calls->len && !st->tool.emitted_any) {
        buf_printf(&b, "data: {\"id\":\"%s\",\"object\":\"chat.completion.chunk\",\"created\":%ld,\"model\":", id, now);
        json_escape(&b, r->model);
        buf_puts(&b, ",\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":");
        append_tool_call_deltas_json(&b, calls, id, &r->tool_orders);
        buf_puts(&b, "},\"finish_reason\":null}]}\n\n");
    }
    buf_printf(&b, "data: {\"id\":\"%s\",\"object\":\"chat.completion.chunk\",\"created\":%ld,\"model\":", id, now);
    json_escape(&b, r->model);
    buf_puts(&b, ",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":");
    json_escape(&b, finish);
    buf_puts(&b, "}]}\n\n");

    bool ok = send_all(fd, b.ptr, b.len) &&
              sse_done(fd, r, id, prompt_tokens, completion_tokens);
    buf_free(&b);
    return ok;
}

static bool request_uses_openai_live_stream(const request *r) {
    return r->stream && r->api == API_OPENAI && r->kind == REQ_CHAT;
}

static bool request_uses_structured_stream(const request *r) {
    return r->stream && (r->api == API_ANTHROPIC ||
                         r->api == API_RESPONSES ||
                         request_uses_openai_live_stream(r));
}

static bool final_response(int fd, const request *r, const char *id, const char *text,
                           const char *reasoning, const tool_calls *calls, const char *finish,
                           int prompt_tokens, int completion_tokens) {
    buf b = {0};
    long now = (long)time(NULL);
    if (r->kind == REQ_CHAT) {
        buf_printf(&b, "{\"id\":\"%s\",\"object\":\"chat.completion\",\"created\":%ld,\"model\":", id, now);
        json_escape(&b, r->model);
        buf_puts(&b, ",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":");
        json_escape(&b, text ? text : "");
        if (reasoning && reasoning[0]) {
            buf_puts(&b, ",\"reasoning_content\":");
            json_escape(&b, reasoning);
        }
        if (calls && calls->len) {
            buf_puts(&b, ",\"tool_calls\":");
            append_tool_calls_json(&b, calls, id, &r->tool_orders);
        }
        buf_puts(&b, "},\"finish_reason\":");
        json_escape(&b, finish);
        buf_puts(&b, "}],");
    } else {
        buf_printf(&b, "{\"id\":\"%s\",\"object\":\"text_completion\",\"created\":%ld,\"model\":", id, now);
        json_escape(&b, r->model);
        buf_puts(&b, ",\"choices\":[{\"text\":");
        json_escape(&b, text);
        buf_puts(&b, ",\"index\":0,\"finish_reason\":");
        json_escape(&b, finish);
        buf_puts(&b, "}],");
    }
    append_openai_usage(&b, r, prompt_tokens, completion_tokens);
    buf_puts(&b, "}\n");
    bool ok = http_response(fd, 200, "application/json", b.ptr);
    buf_free(&b);
    return ok;
}

static const char *responses_status(const char *finish) {
    if (finish && !strcmp(finish, "in_progress")) return "in_progress";
    if (finish && !strcmp(finish, "error")) return "failed";
    if (finish && !strcmp(finish, "length")) return "incomplete";
    return "completed";
}

static void append_responses_item(buf *b, const char *id, int kind, int call_index,
                                  const char *text, const tool_call *call,
                                  const char *finish) {
    const char *status = responses_status(finish);
    if (kind == RESP_TOOL) {
        buf_printf(b, "{\"id\":\"fc_%s_%d\",\"type\":\"function_call\",\"status\":", id, call_index);
        json_escape(b, status);
        buf_puts(b, ",\"call_id\":");
        json_escape(b, call->id ? call->id : "");
        buf_puts(b, ",\"name\":");
        json_escape(b, call->name ? call->name : "");
        buf_puts(b, ",\"arguments\":");
        json_escape(b, text ? text : "");
    } else {
        bool reasoning = kind == RESP_REASONING;
        buf_printf(b, "{\"id\":\"%s_%s\",\"type\":\"%s\",\"status\":",
                   reasoning ? "rs" : "msg", id, reasoning ? "reasoning" : "message");
        json_escape(b, status);
        if (!reasoning) buf_puts(b, ",\"role\":\"assistant\"");
        buf_printf(b, ",\"%s\":[", reasoning ? "summary" : "content");
        if (text) {
            buf_printf(b, "{\"type\":\"%s\",\"text\":", reasoning ? "summary_text" : "output_text");
            json_escape(b, text);
            if (!reasoning) buf_puts(b, ",\"annotations\":[]");
            buf_putc(b, '}');
        }
        buf_putc(b, ']');
    }
    buf_putc(b, '}');
}

static void append_responses_output(buf *b, const char *id, const char *text,
                                    const char *reasoning, const tool_calls *calls,
                                    const char *finish) {
    int output_index = 0;
    buf_putc(b, '[');
    if (reasoning && reasoning[0]) {
        append_responses_item(b, id, RESP_REASONING, 0, reasoning, NULL, finish);
        output_index++;
    }
    if (text && text[0]) {
        if (output_index++) buf_putc(b, ',');
        append_responses_item(b, id, RESP_MESSAGE, 0, text, NULL, finish);
    }
    for (int i = 0; calls && i < calls->len; i++) {
        if (output_index++) buf_putc(b, ',');
        append_responses_item(b, id, RESP_TOOL, i,
            calls->v[i].arguments ? calls->v[i].arguments : "{}", &calls->v[i], finish);
    }
    buf_putc(b, ']');
}

static void append_responses_object(buf *b, const request *r, const char *id, long created_at,
                                    const char *text, const char *reasoning,
                                    const tool_calls *calls, const char *finish,
                                    int prompt_tokens, int completion_tokens) {
    const char *status = responses_status(finish);
    buf_puts(b, "{\"id\":");
    json_escape(b, id);
    buf_printf(b, ",\"object\":\"response\",\"created_at\":%ld", created_at);
    buf_puts(b, ",\"status\":");
    json_escape(b, status);
    buf_puts(b, ",\"model\":");
    json_escape(b, r->model);
    buf_puts(b, ",\"output\":");
    append_responses_output(b, id, text, reasoning, calls, finish);
    if (!strcmp(status, "failed"))
        buf_puts(b, ",\"error\":{\"code\":\"server_error\",\"message\":\"generation failed\"}");
    if (!strcmp(status, "incomplete")) {
        buf_puts(b, ",\"incomplete_details\":{\"reason\":\"max_output_tokens\"}");
    } else {
        buf_puts(b, ",\"incomplete_details\":null");
    }
    buf_printf(b,
        ",\"usage\":{\"input_tokens\":%d,\"output_tokens\":%d,\"total_tokens\":%d,\"input_tokens_details\":{\"cached_tokens\":%d},"
        "\"output_tokens_details\":{\"reasoning_tokens\":%d}}}",
        prompt_tokens, completion_tokens, prompt_tokens + completion_tokens, r->cached_tokens,
        r->metrics.reasoning);
}

static bool responses_final_response(int fd, const request *r, const char *id,
                                     const char *text, const char *reasoning,
                                     const tool_calls *calls, const char *finish,
                                     int prompt_tokens, int completion_tokens) {
    buf b = {0};
    append_responses_object(&b, r, id, (long)time(NULL), text, reasoning, calls, finish,
                            prompt_tokens, completion_tokens);
    buf_putc(&b, '\n');
    bool ok = http_response(fd, 200, "application/json", b.ptr);
    buf_free(&b);
    return ok;
}

static bool responses_sse_event(int fd, responses_stream *st, const char *type, const char *json) {
    buf b = {0};
    buf_puts(&b, "event: ");
    buf_puts(&b, type);
    buf_puts(&b, "\ndata: ");
    buf_append(&b, json, strlen(json) - 1);
    buf_printf(&b, ",\"sequence_number\":%d}\n\n", st->sequence++);
    bool ok = send_all(fd, b.ptr, b.len);
    buf_free(&b);
    return ok;
}

static bool responses_sse_item(int fd, responses_stream *st, const char *id, int output_index,
                                int kind, int call_index, const char *text,
                                const tool_call *call, const char *finish, bool done) {
    buf b = {0};
    const char *event = done ? "response.output_item.done" : "response.output_item.added";
    buf_printf(&b, "{\"type\":\"%s\",\"output_index\":%d,\"item\":", event, output_index);
    append_responses_item(&b, id, kind, call_index, done ? text : NULL,
                           call, done ? finish : "in_progress");
    buf_putc(&b, '}');
    bool ok = responses_sse_event(fd, st, event, b.ptr);
    buf_free(&b);
    return ok;
}

static bool responses_text_events(int fd, responses_stream *st, const char *id, int index, int kind,
                                  const char *text, size_t len, int first, int last) {
    bool reasoning = kind == RESP_REASONING;
    const char *prefix = reasoning ? "rs" : "msg";
    const char *part = reasoning ? "reasoning_summary_part" : "content_part";
    const char *field = reasoning ? "summary_index" : "content_index";
    const char *type = reasoning ? "summary_text" : "output_text";
    const char *delta = reasoning ? "reasoning_summary_text" : "output_text";
    for (int stage = first; stage <= last; stage++) {
        bool part_event = stage == 0 || stage == 3;
        char event[80];
        snprintf(event, sizeof(event), "response.%s.%s", part_event ? part : delta,
                 stage == 0 ? "added" : stage == 1 ? "delta" : "done");
        buf b = {0};
        buf_printf(&b, "{\"type\":\"%s\",\"item_id\":\"%s_%s\",\"output_index\":%d,\"%s\":0,",
                   event, prefix, id, index, field);
        if (part_event) buf_printf(&b, "\"part\":{\"type\":\"%s\",\"text\":", type);
        else buf_printf(&b, "\"%s\":", stage == 1 ? "delta" : "text");
        json_escape_n(&b, text, stage == 0 ? 0 : len);
        if (part_event) {
            if (!reasoning) buf_puts(&b, ",\"annotations\":[]");
            buf_putc(&b, '}');
        }
        buf_putc(&b, '}');
        bool ok = responses_sse_event(fd, st, event, b.ptr);
        buf_free(&b);
        if (!ok) return false;
    }
    return true;
}

static bool responses_text_close(int fd, const char *id, responses_stream *st, const char *finish) {
    int kind = st->open;
    if (!kind) return true;
    buf *text = kind == RESP_REASONING ? &st->reasoning : &st->text;
    if (!responses_text_events(fd, st, id, st->index, kind, text->ptr, text->len, 2, 3) ||
        !responses_sse_item(fd, st, id, st->index, kind, 0, text->ptr, NULL, finish, true)) return false;
    st->index++;
    st->open = RESP_NONE;
    return true;
}

static bool responses_text_delta(int fd, const char *id, responses_stream *st,
                                 int kind, const char *piece, size_t len) {
    if (!len) return true;
    bool first = st->open != kind;
    if (first) {
        if (!responses_text_close(fd, id, st, "stop") ||
            !responses_sse_item(fd, st, id, st->index, kind, 0, NULL, NULL, NULL, false)) return false;
        st->open = kind;
    }
    buf_append(kind == RESP_REASONING ? &st->reasoning : &st->text, piece, len);
    return responses_text_events(fd, st, id, st->index, kind, piece, len, first ? 0 : 1, 1);
}

static bool responses_tool_start(int fd, const char *id, responses_stream *st,
                                 const char *call_id, const char *name) {
    if (!responses_text_close(fd, id, st, "stop")) return false;
    int i = st->previews.len;
    tool_call tc = {.name = xstrdup(name), .id = xstrdup(call_id)};
    tool_calls_push(&st->previews, tc);
    return responses_sse_item(fd, st, id, st->index + i, RESP_TOOL, i, NULL, &tc, NULL, false);
}

static bool responses_arguments_delta(int fd, responses_stream *st, const char *id, int index, int call,
                                      const char *piece, size_t len) {
    buf b = {0};
    buf_printf(&b, "{\"type\":\"response.function_call_arguments.delta\","
               "\"item_id\":\"fc_%s_%d\",\"output_index\":%d,\"delta\":", id, call, index);
    json_escape_n(&b, piece, len);
    buf_putc(&b, '}');
    bool ok = responses_sse_event(fd, st, "response.function_call_arguments.delta", b.ptr);
    buf_free(&b);
    return ok;
}

static bool responses_sse_start(int fd, responses_stream *st, const request *r, const char *id) {
    buf b = {0};
    buf_puts(&b, "{\"type\":\"response.created\",\"response\":");
    st->created_at = (long)time(NULL);
    append_responses_object(&b, r, id, st->created_at, "", NULL, NULL, "in_progress", 0, 0);
    buf_putc(&b, '}');
    bool ok = responses_sse_event(fd, st, "response.created", b.ptr);
    buf_free(&b);
    return ok;
}

/* Deltas are previews. Never authorize a tool that failed the final parse,
 * was truncated, or differs from the name, id or arguments already sent. */
static bool responses_previews_match(const responses_stream *st, const tool_calls *calls) {
    if (!st->previews.len) return !st->tool_started;
    if (!calls || st->previews.len > calls->len) return false;
    if (!st->native_prefix && st->previews.len != calls->len) return false;
    for (int i = 0; i < st->previews.len; i++) {
        const tool_call *a = &st->previews.v[i], *b = &calls->v[i];
        if (!b->arguments || !b->id || !b->name ||
            strcmp(a->id, b->id) || strcmp(a->name, b->name)) return false;
        if (st->native_prefix) {
            if (strncmp(st->arguments.ptr, b->arguments, st->arguments.len)) return false;
        } else if (!a->arguments || strcmp(a->arguments, b->arguments)) return false;
    }
    return true;
}

static bool responses_sse_finish(int fd, const request *r, const char *id, responses_stream *st,
                                 const char *text, const char *reasoning,
                                 const tool_calls *calls, const char *finish,
                                 int prompt_tokens, int completion_tokens) {
    buf b = {0};
    bool ok = true;
    if (!responses_previews_match(st, calls) ||
        (st->previews.len && strcmp(finish, "tool_calls"))) {
        if (strcmp(finish, "length")) finish = "error";
        calls = NULL;
        text = st->text.ptr;
        reasoning = st->reasoning.ptr;
    }
    if (reasoning && !st->reasoning.len && !st->previews.len)
        ok = responses_text_delta(fd, id, st, RESP_REASONING, reasoning, strlen(reasoning));
    if (ok && text && !st->text.len && !st->previews.len)
        ok = responses_text_delta(fd, id, st, RESP_MESSAGE, text, strlen(text));
    if (ok) ok = responses_text_close(fd, id, st, finish);
    /* Terminal output must agree with the deltas already delivered. */
    text = st->text.ptr;
    reasoning = st->reasoning.ptr;
    int output_index = st->index;
    for (int i = 0; ok && calls && i < calls->len; i++, output_index++) {
        const tool_call *tc = &calls->v[i];
        if (i >= st->previews.len) {
            const char *args = tc->arguments ? tc->arguments : "{}";
            ok = responses_sse_item(fd, st, id, output_index, RESP_TOOL, i, NULL, tc, finish, false) &&
                 responses_arguments_delta(fd, st, id, output_index, i, args, strlen(args));
        } else if (st->native_prefix) {
            const char *rest = tc->arguments + st->arguments.len;
            if (*rest) ok = responses_arguments_delta(fd, st, id, output_index, i, rest, strlen(rest));
        }
        if (!ok) break;
        buf_printf(&b,
            "{\"type\":\"response.function_call_arguments.done\",\"item_id\":\"fc_%s_%d\",\"output_index\":%d,\"arguments\":",
            id, i, output_index);
        json_escape(&b, tc->arguments ? tc->arguments : "{}");
        buf_putc(&b, '}');
        ok = responses_sse_event(fd, st, "response.function_call_arguments.done", b.ptr);
        buf_free(&b);
        if (ok) ok = responses_sse_item(fd, st, id, output_index, RESP_TOOL, i,
            tc->arguments ? tc->arguments : "{}", tc, finish, true);
    }
    if (ok) {
        char event[32];
        snprintf(event, sizeof(event), "response.%s", responses_status(finish));
        buf_printf(&b, "{\"type\":\"%s\",\"response\":", event);
        append_responses_object(&b, r, id, st->created_at, text, reasoning, calls, finish,
                                prompt_tokens, completion_tokens);
        buf_putc(&b, '}');
        ok = responses_sse_event(fd, st, event, b.ptr);
        buf_free(&b);
    }
    return ok;
}

static const char *anthropic_stop_reason(const char *finish) {
    if (finish && !strcmp(finish, "tool_calls")) return "tool_use";
    if (finish && !strcmp(finish, "length")) return "max_tokens";
    return "end_turn";
}

static void append_anthropic_tool_use(buf *b, const tool_call *tc, const char *id_prefix, int i,
                                      const tool_schema_orders *orders) {
    (void)orders;
    char idbuf[128];
    snprintf(idbuf, sizeof(idbuf), "toolu_%s_%d", id_prefix, i);
    buf_puts(b, "{\"type\":\"tool_use\",\"id\":");
    json_escape(b, tc->id && tc->id[0] ? tc->id : idbuf);
    buf_puts(b, ",\"name\":");
    json_escape(b, tc->name ? tc->name : "");
    buf_puts(b, ",\"input\":");
    append_json_object_or_empty(b, tc->arguments);
    buf_putc(b, '}');
}

static void append_anthropic_thinking(buf *b, const char *reasoning, const char *signature) {
    buf_puts(b, "{\"type\":\"thinking\",\"thinking\":");
    json_escape(b, reasoning ? reasoning : "");
    buf_puts(b, ",\"signature\":");
    json_escape(b, signature ? signature : "");
    buf_putc(b, '}');
}

static void append_anthropic_content(buf *b, const char *text, const char *reasoning,
                                     const tool_calls *calls, const char *id_prefix,
                                     const tool_schema_orders *orders) {
    buf_putc(b, '[');
    bool wrote = false;
    bool wrote_after_thinking = false;
    if (reasoning && reasoning[0]) {
        append_anthropic_thinking(b, reasoning, id_prefix);
        wrote = true;
    }
    if (text && text[0]) {
        if (wrote) buf_putc(b, ',');
        buf_puts(b, "{\"type\":\"text\",\"text\":");
        json_escape(b, text);
        buf_putc(b, '}');
        wrote = true;
        wrote_after_thinking = true;
    }
    if (calls) {
        for (int i = 0; i < calls->len; i++) {
            if (wrote) buf_putc(b, ',');
            append_anthropic_tool_use(b, &calls->v[i], id_prefix, i, orders);
            wrote = true;
            wrote_after_thinking = true;
        }
    }
    if (!wrote || ((reasoning && reasoning[0]) && !wrote_after_thinking)) {
        if (wrote) buf_putc(b, ',');
        buf_puts(b, "{\"type\":\"text\",\"text\":\"\"}");
    }
    buf_putc(b, ']');
}

static bool anthropic_final_response(int fd, const request *r, const char *id, const char *text,
                                     const char *reasoning, const tool_calls *calls, const char *finish,
                                     int prompt_tokens, int completion_tokens) {
    buf b = {0};
    buf_printf(&b, "{\"id\":\"%s\",\"type\":\"message\",\"role\":\"assistant\",\"model\":", id);
    json_escape(&b, r->model);
    buf_puts(&b, ",\"content\":");
    append_anthropic_content(&b, text, reasoning, calls, id, &r->tool_orders);
    buf_puts(&b, ",\"stop_reason\":");
    json_escape(&b, anthropic_stop_reason(finish));
    buf_puts(&b, ",\"stop_sequence\":null,\"usage\":");
    buf_printf(&b, "{\"input_tokens\":%d,\"output_tokens\":%d,\"cache_read_input_tokens\":%d}}\n",
               prompt_tokens - r->cached_tokens, completion_tokens, r->cached_tokens);
    bool ok = http_response(fd, 200, "application/json", b.ptr);
    buf_free(&b);
    return ok;
}

static bool sse_event(int fd, const char *event, const char *data) {
    buf b = {0};
    buf_puts(&b, "event: ");
    buf_puts(&b, event);
    buf_puts(&b, "\ndata: ");
    buf_puts(&b, data);
    buf_puts(&b, "\n\n");
    bool ok = send_all(fd, b.ptr, b.len);
    buf_free(&b);
    return ok;
}

typedef enum {
    ANTH_STREAM_THINKING,
    ANTH_STREAM_TEXT,
    ANTH_STREAM_SUPPRESS,
} anthropic_stream_mode;

typedef enum {
    ANTH_BLOCK_NONE,
    ANTH_BLOCK_THINKING,
    ANTH_BLOCK_TEXT,
} anthropic_block_type;

typedef struct {
    anthropic_stream_mode mode;
    anthropic_block_type open_block;
    int next_index;
    size_t emit_pos;
    bool active;
    bool checked_think_prefix;
    bool sent_thinking;
    bool sent_text;
} anthropic_stream;

static bool anthropic_sse_start_live(int fd, const request *r, const char *id,
                                     int prompt_tokens, anthropic_stream *st) {
    buf b = {0};
    json_escape(&b, r->model);
    char *model_json = buf_take(&b);

    buf_printf(&b,
        "{\"type\":\"message_start\",\"message\":{\"id\":\"%s\",\"type\":\"message\","
        "\"role\":\"assistant\",\"model\":%s,\"content\":[],\"stop_reason\":null,"
        "\"stop_sequence\":null,\"usage\":{\"input_tokens\":%d,\"output_tokens\":0,\"cache_read_input_tokens\":%d}}}",
        id, model_json, prompt_tokens - r->cached_tokens, r->cached_tokens);
    bool ok = sse_event(fd, "message_start", b.ptr);
    buf_free(&b);
    free(model_json);

    memset(st, 0, sizeof(*st));
    st->active = ok;
    st->mode = q36_think_mode_enabled(r->think_mode) ? ANTH_STREAM_THINKING : ANTH_STREAM_TEXT;
    return ok;
}

static bool anthropic_sse_open_block(int fd, anthropic_stream *st,
                                     anthropic_block_type type) {
    if (st->open_block == type) return true;
    if (st->open_block != ANTH_BLOCK_NONE) return false;

    buf b = {0};
    if (type == ANTH_BLOCK_THINKING) {
        buf_printf(&b,
                   "{\"type\":\"content_block_start\",\"index\":%d,"
                   "\"content_block\":{\"type\":\"thinking\",\"thinking\":\"\","
                   "\"signature\":\"\"}}",
                   st->next_index);
    } else {
        buf_printf(&b,
                   "{\"type\":\"content_block_start\",\"index\":%d,"
                   "\"content_block\":{\"type\":\"text\",\"text\":\"\"}}",
                   st->next_index);
    }
    bool ok = sse_event(fd, "content_block_start", b.ptr);
    buf_free(&b);
    if (ok) st->open_block = type;
    return ok;
}

static bool anthropic_sse_delta_live(int fd, const anthropic_stream *st,
                                     anthropic_block_type type,
                                     const char *text, size_t len) {
    if (len == 0) return true;
    buf b = {0};
    if (type == ANTH_BLOCK_THINKING) {
        buf_printf(&b,
                   "{\"type\":\"content_block_delta\",\"index\":%d,"
                   "\"delta\":{\"type\":\"thinking_delta\",\"thinking\":",
                   st->next_index);
        json_escape_n(&b, text, len);
        buf_puts(&b, "}}");
    } else {
        buf_printf(&b,
                   "{\"type\":\"content_block_delta\",\"index\":%d,"
                   "\"delta\":{\"type\":\"text_delta\",\"text\":",
                   st->next_index);
        json_escape_n(&b, text, len);
        buf_puts(&b, "}}");
    }
    bool ok = sse_event(fd, "content_block_delta", b.ptr);
    buf_free(&b);
    return ok;
}

static bool anthropic_sse_close_block_live(int fd, const char *id,
                                           anthropic_stream *st) {
    if (st->open_block == ANTH_BLOCK_NONE) return true;

    buf b = {0};
    bool ok = true;
    if (st->open_block == ANTH_BLOCK_THINKING) {
        buf_printf(&b,
                   "{\"type\":\"content_block_delta\",\"index\":%d,"
                   "\"delta\":{\"type\":\"signature_delta\",\"signature\":",
                   st->next_index);
        json_escape(&b, id);
        buf_puts(&b, "}}");
        ok = sse_event(fd, "content_block_delta", b.ptr);
        buf_free(&b);
    }
    if (ok) {
        buf_printf(&b, "{\"type\":\"content_block_stop\",\"index\":%d}",
                   st->next_index);
        ok = sse_event(fd, "content_block_stop", b.ptr);
        buf_free(&b);
    }
    if (ok) {
        st->open_block = ANTH_BLOCK_NONE;
        st->next_index++;
    }
    return ok;
}

static size_t text_stream_safe_limit(const char *raw, size_t start,
                                     size_t raw_len, bool has_tools,
                                     bool final) {
    if (raw_len <= start) return raw_len;

    size_t limit = raw_len;
    if (has_tools) {
        const char *tool = find_any_tool_start(raw + start);
        if (tool) {
            limit = trim_tool_separator_ws(raw, start, (size_t)(tool - raw));
            return utf8_stream_safe_len(raw, start, limit, true);
        }

        if (!final) {
            /* Tool calls are hidden from the API client and returned as
             * structured tool_use/tool_calls blocks.  The whitespace just
             * before the QWEN_TOOL marker is syntax too: if we stream it as
             * assistant text, the next client request sends it back and our
             * renderer adds the canonical "\n\n" separator again.  Hold
             * trailing whitespace until a following non-whitespace byte proves
             * it is ordinary text, or until a tool marker proves it should be
             * dropped. */
            while (limit > start && isspace((unsigned char)raw[limit - 1])) limit--;

            /* Also hold a partial '<...tool_calls...' marker that may be split
             * across generated tokens. */
            const size_t max_marker = 80;
            size_t scan = raw_len - start > max_marker ? raw_len - max_marker : start;
            for (size_t i = raw_len; i > scan; i--) {
                if (raw[i - 1] == '<') {
                    size_t marker = i - 1;
                    if (marker < limit) limit = marker;
                    break;
                }
            }
            limit = trim_tool_separator_ws(raw, start, limit);
        }
    }
    return utf8_stream_safe_len(raw, start, limit, final);
}

static bool anthropic_sse_stream_update(int fd, const request *r, const char *id,
                                        anthropic_stream *st,
                                        const char *raw, size_t raw_len,
                                        bool final) {
    if (!st->active || !raw) return true;

    if (st->mode == ANTH_STREAM_THINKING) {
        if (!st->checked_think_prefix) {
            const char *open = "<think>";
            const size_t open_len = strlen(open);
            if (raw_len < open_len && !strncmp(raw, open, raw_len) && !final) {
                return true;
            }
            if (raw_len >= open_len && !strncmp(raw, open, open_len)) {
                st->emit_pos = open_len;
            }
            st->checked_think_prefix = true;
        }

        const char *close = strstr(raw + st->emit_pos, "</think>");
        const char *tool = r->has_tools ?
            find_any_tool_start(raw + st->emit_pos) : NULL;
        const bool tool_before_close = tool && (!close || tool < close);
        const bool complete_tool =
            tool_before_close && complete_tool_text(tool);
        size_t limit;
        if (tool_before_close) {
            limit = trim_tool_separator_ws(raw, st->emit_pos,
                                           (size_t)(tool - raw));
        } else if (close) {
            limit = (size_t)(close - raw);
        } else if (final) {
            limit = raw_len;
        } else {
            const size_t hold = strlen("</think>") - 1;
            limit = raw_len > hold ? raw_len - hold : st->emit_pos;
            limit = utf8_stream_safe_len(raw, st->emit_pos, limit, false);
        }

        if (limit > st->emit_pos) {
            if (!anthropic_sse_open_block(fd, st, ANTH_BLOCK_THINKING)) return false;
            if (!anthropic_sse_delta_live(fd, st, ANTH_BLOCK_THINKING,
                                          raw + st->emit_pos,
                                          limit - st->emit_pos)) return false;
            st->sent_thinking = true;
            st->emit_pos = limit;
        }

        if (tool_before_close) {
            if (complete_tool) {
                if (!anthropic_sse_close_block_live(fd, id, st)) return false;
                st->emit_pos = (size_t)(tool - raw);
                st->mode = ANTH_STREAM_SUPPRESS;
            }
            return true;
        }

        if (close || final) {
            if (!anthropic_sse_close_block_live(fd, id, st)) return false;
            if (close) {
                st->emit_pos = (size_t)(close - raw) + strlen("</think>");
                st->mode = ANTH_STREAM_TEXT;
            } else {
                st->mode = ANTH_STREAM_SUPPRESS;
                return true;
            }
        } else {
            return true;
        }
    }

    if (st->mode == ANTH_STREAM_TEXT) {
        const char *tool = r->has_tools ? find_any_tool_start(raw + st->emit_pos) : NULL;
        size_t limit = text_stream_safe_limit(raw, st->emit_pos, raw_len,
                                              r->has_tools, final);

        if (limit > st->emit_pos) {
            if (!anthropic_sse_open_block(fd, st, ANTH_BLOCK_TEXT)) return false;
            if (!anthropic_sse_delta_live(fd, st, ANTH_BLOCK_TEXT,
                                          raw + st->emit_pos,
                                          limit - st->emit_pos)) return false;
            st->sent_text = true;
            st->emit_pos = limit;
        }

        if (tool) {
            if (!anthropic_sse_close_block_live(fd, id, st)) return false;
            st->emit_pos = (size_t)(tool - raw);
            st->mode = ANTH_STREAM_SUPPRESS;
        } else if (final) {
            if (!anthropic_sse_close_block_live(fd, id, st)) return false;
            st->mode = ANTH_STREAM_SUPPRESS;
        }
    }
    return true;
}

static bool anthropic_sse_tool_blocks_live(int fd, const request *r, const char *id,
                                           anthropic_stream *st,
                                           const tool_calls *calls) {
    (void)r;
    if (!calls) return true;

    buf b = {0};
    for (int i = 0; i < calls->len; i++, st->next_index++) {
        const tool_call *tc = &calls->v[i];
        char idbuf[128];
        snprintf(idbuf, sizeof(idbuf), "toolu_%s_%d", id, i);
        buf_printf(&b,
                   "{\"type\":\"content_block_start\",\"index\":%d,"
                   "\"content_block\":{\"type\":\"tool_use\",\"id\":",
                   st->next_index);
        json_escape(&b, tc->id && tc->id[0] ? tc->id : idbuf);
        buf_puts(&b, ",\"name\":");
        json_escape(&b, tc->name ? tc->name : "");
        buf_puts(&b, ",\"input\":{}}}");
        bool ok = sse_event(fd, "content_block_start", b.ptr);
        buf_free(&b);
        if (!ok) return false;

        buf_printf(&b,
                   "{\"type\":\"content_block_delta\",\"index\":%d,"
                   "\"delta\":{\"type\":\"input_json_delta\",\"partial_json\":",
                   st->next_index);
        append_json_object_string(&b, tc->arguments);
        buf_puts(&b, "}}");
        ok = sse_event(fd, "content_block_delta", b.ptr);
        buf_free(&b);
        if (!ok) return false;

        buf_printf(&b, "{\"type\":\"content_block_stop\",\"index\":%d}",
                   st->next_index);
        ok = sse_event(fd, "content_block_stop", b.ptr);
        buf_free(&b);
        if (!ok) return false;
    }
    return true;
}

static bool anthropic_sse_stop_live(int fd, const char *finish,
                                    int completion_tokens) {
    buf b = {0};
    buf_puts(&b, "{\"type\":\"message_delta\",\"delta\":{\"stop_reason\":");
    json_escape(&b, anthropic_stop_reason(finish));
    buf_puts(&b, ",\"stop_sequence\":null},\"usage\":{\"output_tokens\":");
    buf_printf(&b, "%d}}", completion_tokens);
    bool ok = sse_event(fd, "message_delta", b.ptr);
    buf_free(&b);
    if (ok) ok = sse_event(fd, "message_stop", "{\"type\":\"message_stop\"}");
    return ok;
}

static bool anthropic_sse_finish_live(int fd, const request *r, const char *id,
                                      anthropic_stream *st, const char *raw,
                                      size_t raw_len, const tool_calls *calls,
                                      const char *finish, int completion_tokens) {
    if (!anthropic_sse_stream_update(fd, r, id, st, raw, raw_len, true)) return false;

    if (st->sent_thinking && !st->sent_text && (!calls || calls->len == 0)) {
        if (!anthropic_sse_open_block(fd, st, ANTH_BLOCK_TEXT)) return false;
        if (!anthropic_sse_close_block_live(fd, id, st)) return false;
    }

    if (!anthropic_sse_tool_blocks_live(fd, r, id, st, calls)) return false;
    return anthropic_sse_stop_live(fd, finish, completion_tokens);
}

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static void server_log(q36_log_type type, const char *fmt, ...) {
    time_t now = time(NULL);
    struct tm tm;
    localtime_r(&now, &tm);
    char ts[16];
    strftime(ts, sizeof(ts), "%m%d %H:%M:%S", &tm);

    va_list ap;
    va_start(ap, fmt);
    va_list copy;
    va_copy(copy, ap);
    int n = vsnprintf(NULL, 0, fmt, copy);
    va_end(copy);

    fprintf(stderr, "%s ", ts);
    if (n < 0) {
        q36_log(stderr, type, "%s", fmt);
    } else {
        char *line = xmalloc((size_t)n + 1);
        vsnprintf(line, (size_t)n + 1, fmt, ap);
        q36_log(stderr, type, "%s", line);
        free(line);
    }
    va_end(ap);
    fputc('\n', stderr);
}

typedef struct job job;

typedef struct {
    /* The file name is the rendered byte prefix, not the token sequence.  The
     * payload still carries the exact tokens and graph state; the hash only
     * answers "does this checkpoint represent the bytes at the front of the
     * incoming prompt?" */
    char sha[41];
    char *path;
    uint8_t quant_bits;
    uint8_t reason;
    uint32_t tokens;
    uint32_t hits;
    uint32_t ctx_size;
    uint8_t ext_flags;
    uint64_t created_at;
    uint64_t last_used;
    uint64_t payload_bytes;
    uint64_t text_bytes;
    uint64_t file_size;
} kv_entry;

typedef struct {
    int min_tokens;
    int cold_max_tokens;
    int continued_interval_tokens;
    int boundary_trim_tokens;
    int boundary_align_tokens;
} kv_cache_options;

typedef struct {
    bool enabled;
    char *dir;
    uint64_t budget_bytes;
    bool reject_different_quant;
    kv_cache_options opt;
    int continued_last_store_tokens;
    kv_entry *entry;
    int len;
    int cap;
} kv_disk_cache;

typedef enum {
    TOOL_MEMORY_RAM = 0,
    TOOL_MEMORY_DISK = 1,
} tool_memory_source;

typedef struct tool_memory_entry tool_memory_entry;

typedef struct {
    char *qwen_tool;
    size_t len;
    size_t bytes;
    int refs;
    uint64_t seen;
    tool_memory_entry *entries;
} tool_memory_block;

struct tool_memory_entry {
    char *id;
    char *native_key;
    tool_memory_block *block;
    size_t bytes;
    uint64_t stamp;
    tool_memory_source source;
    bool empty_think;
    tool_memory_entry *prev;
    tool_memory_entry *next;
    tool_memory_entry *block_next;
};

typedef struct {
    rax *by_id;
    rax *by_block;
    tool_memory_entry *head;
    tool_memory_entry *tail;
    int entries;
    int max_entries;
    size_t bytes;
    size_t max_bytes;
    uint64_t clock;
    uint64_t scan_clock;
} tool_memory;

#define SERVER_IMAGE_CACHE_ENTRIES 32
#define SERVER_IMAGE_CACHE_BYTES (32u * 1024u * 1024u)

typedef struct {
    uint8_t *encoded;
    size_t encoded_len;
    q36_vision_embedding embedding;
    size_t data_bytes;
    uint64_t used;
} server_image_cache_entry;

typedef struct {
    server_image_cache_entry entries[SERVER_IMAGE_CACHE_ENTRIES];
    size_t bytes, encoded_bytes;
    size_t active_count, active_bytes;
    size_t hits, misses, evictions;
    uint64_t clock;
} server_image_cache;

static void server_image_cache_remove(server_image_cache *cache,
                                      server_image_cache_entry *entry) {
    cache->bytes -= entry->encoded_len + entry->data_bytes;
    cache->encoded_bytes -= entry->encoded_len;
    free(entry->encoded);
    q36_vision_embedding_free(&entry->embedding);
    memset(entry, 0, sizeof(*entry));
}

static void server_image_cache_clear(server_image_cache *cache) {
    for (size_t i = 0; i < SERVER_IMAGE_CACHE_ENTRIES; i++)
        server_image_cache_remove(cache, &cache->entries[i]);
    cache->clock = 0;
}

static bool server_image_cache_get(server_image_cache *cache,
                                   const server_image_input *input,
                                   q36_vision_embedding *out) {
    for (size_t i = 0; i < SERVER_IMAGE_CACHE_ENTRIES; i++) {
        server_image_cache_entry *entry = &cache->entries[i];
        if (!entry->encoded || entry->encoded_len != input->encoded_len ||
            memcmp(entry->encoded, input->encoded, input->encoded_len)) continue;
        float *data = malloc(entry->data_bytes);
        if (!data) break;
        memcpy(data, entry->embedding.data, entry->data_bytes);
        *out = entry->embedding;
        out->data = data;
        entry->used = ++cache->clock;
        cache->hits++;
        return true;
    }
    cache->misses++;
    return false;
}

/* Cache only successful encodes. Exact byte keys avoid trusting a client hash;
 * callers own a copy, so each request owns its image data. */
static void server_image_cache_put(server_image_cache *cache,
                                   const server_image_input *input,
                                   const q36_vision_embedding *embedding,
                                   uint32_t dim, size_t budget) {
    if (!embedding->data || !dim || !embedding->token_count ||
        !input->encoded_len ||
        embedding->token_count > budget / sizeof(float) / dim) return;
    size_t bytes = (size_t)embedding->token_count * dim * sizeof(float);
    if (input->encoded_len > budget - bytes) return;
    size_t total = input->encoded_len + bytes;
    server_image_cache_entry *dest;
    for (;;) {
        dest = &cache->entries[0];
        for (size_t i = 1; i < SERVER_IMAGE_CACHE_ENTRIES; i++) {
            if (cache->entries[i].used < dest->used) dest = &cache->entries[i];
        }
        if (!dest->encoded && cache->bytes <= budget - total) break;
        if (!dest->encoded) {
            for (size_t i = 0; i < SERVER_IMAGE_CACHE_ENTRIES; i++) {
                server_image_cache_entry *entry = &cache->entries[i];
                if (entry->encoded && (!dest->encoded || entry->used < dest->used))
                    dest = entry;
            }
        }
        server_image_cache_remove(cache, dest);
        cache->evictions++;
    }
    uint8_t *encoded = malloc(input->encoded_len);
    float *data = malloc((size_t)bytes);
    if (!encoded || !data) {
        free(encoded);
        free(data);
        return;
    }
    memcpy(encoded, input->encoded, input->encoded_len);
    memcpy(data, embedding->data, (size_t)bytes);
    *dest = (server_image_cache_entry) {
        .encoded = encoded, .encoded_len = input->encoded_len,
        .embedding = *embedding, .data_bytes = (size_t)bytes,
        .used = ++cache->clock,
    };
    dest->embedding.data = data;
    cache->bytes += total;
    cache->encoded_bytes += input->encoded_len;
}


/* =========================================================================
 * Server Metrics.
 * =========================================================================
 *
 * Requests are added once, when they end, so token totals match the usage
 * clients received. Scrapes take only this mutex and never wait for the GPU.
 */

typedef enum {
    ENDPOINT_CHAT, ENDPOINT_COMPLETIONS, ENDPOINT_RESPONSES, ENDPOINT_MESSAGES, ENDPOINT_COUNT
} server_endpoint;

typedef enum {
    OUTCOME_STOP, OUTCOME_LENGTH, OUTCOME_TOOL_CALLS,
    OUTCOME_ERROR,      /* The server failed after accepting the request. */
    OUTCOME_CANCELLED,  /* The client left first. */
    OUTCOME_REJECTED,   /* Invalid, too long, or refused during shutdown. */
    OUTCOME_COUNT
} server_outcome;

static const char *const endpoint_paths[ENDPOINT_COUNT] = {
    "/v1/chat/completions", "/v1/completions", "/v1/responses", "/v1/messages"
};
static const char *const outcome_names[OUTCOME_COUNT] = {
    "stop", "length", "tool_calls", "error", "cancelled", "rejected"
};

enum { METRIC_BUCKETS = 14 };
static const double latency_buckets[METRIC_BUCKETS] = {
    0.01, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 30, 60, 120, 300, 600
};
static const double token_buckets[METRIC_BUCKETS] = {
    0.0025, 0.005, 0.0075, 0.01, 0.0125, 0.015, 0.02, 0.025, 0.03, 0.04, 0.05, 0.1, 0.25, 1
};

typedef struct {
    uint64_t bucket[METRIC_BUCKETS], count;
    double sum;
} metric_histogram;

typedef struct {
    pthread_mutex_t mu;
    uint64_t requests[ENDPOINT_COUNT][OUTCOME_COUNT];
    uint64_t prompt, cached, output, reasoning, steps;
    uint64_t unauthorized, queue_full;
    int waiting, running, queue_limit;
    metric_histogram queue, first_token, per_token, total;
    bool has_loop;
    struct {
        uint64_t requests, assessed, evaluated, output, reasoning;
        double prefill, decode, choosing;
    } loop[Q36_LOOP_MAX + 1];   /* By pass count. */
} server_metrics;

static void metric_observe(metric_histogram *h, const double *bounds, double seconds) {
    if (seconds < 0) seconds = 0;
    for (int i = 0; i < METRIC_BUCKETS; i++) if (seconds <= bounds[i]) {
        h->bucket[i]++;
        break;
    }
    h->count++;
    h->sum += seconds;
}

static server_endpoint request_endpoint(const request *r) {
    return r->api == API_RESPONSES ? ENDPOINT_RESPONSES :
           r->api == API_ANTHROPIC ? ENDPOINT_MESSAGES :
           r->kind == REQ_CHAT ? ENDPOINT_CHAT : ENDPOINT_COMPLETIONS;
}

static void metrics_reject(server_metrics *m, server_endpoint endpoint) {
    pthread_mutex_lock(&m->mu);
    m->requests[endpoint][OUTCOME_REJECTED]++;
    pthread_mutex_unlock(&m->mu);
}

static void metrics_waiting(server_metrics *m, int change) {
    pthread_mutex_lock(&m->mu);
    m->waiting += change;
    pthread_mutex_unlock(&m->mu);
}

static void metrics_start(server_metrics *m) {
    pthread_mutex_lock(&m->mu);
    m->waiting--;
    m->running++;
    pthread_mutex_unlock(&m->mu);
}

static void metrics_finish(server_metrics *m, const request *r, double now) {
    const request_metrics *q = &r->metrics;
    int outcome = OUTCOME_ERROR;
    for (int i = 0; q->outcome && i < OUTCOME_COUNT; i++)
        if (!strcmp(q->outcome, outcome_names[i])) outcome = i;
    pthread_mutex_lock(&m->mu);
    m->running--;
    m->requests[request_endpoint(r)][outcome]++;
    metric_observe(&m->queue, latency_buckets, q->started - q->queued);
    metric_observe(&m->total, latency_buckets, now - q->queued);
    /* An interrupted prefill has no reliable count of evaluated tokens. */
    if (q->prefill_end) {
        m->prompt += (uint64_t)q->prompt;
        m->cached += (uint64_t)r->cached_tokens;
    }
    m->output += (uint64_t)q->output;
    m->reasoning += (uint64_t)q->reasoning;
    m->steps += (uint64_t)q->steps;
    if (q->first_token) metric_observe(&m->first_token, latency_buckets, q->first_token - q->queued);
    if (q->output && q->decode_end)
        metric_observe(&m->per_token, token_buckets, (q->decode_end - q->prefill_end) / q->output);
    if (q->loop.reason && q->prefill_end) {
        const int p = q->loop.passes;
        m->loop[p].requests++;
        m->loop[p].assessed += q->loop.assessed;
        m->loop[p].evaluated += (uint64_t)(q->prompt - r->cached_tokens);
        m->loop[p].output += (uint64_t)q->output;
        m->loop[p].reasoning += (uint64_t)q->reasoning;
        m->loop[p].prefill += q->prefill_end - q->prefill_start;
        m->loop[p].choosing += q->loop.seconds;
        if (q->decode_end) m->loop[p].decode += q->decode_end - q->prefill_end;
    }
    pthread_mutex_unlock(&m->mu);
}

/* The client left before a session took its request. */
static void metrics_abandon(server_metrics *m, request *r) {
    r->metrics.started = now_sec();
    r->metrics.outcome = "cancelled";
    metrics_start(m);
    metrics_finish(m, r, r->metrics.started);
}

static void append_metric_head(buf *b, const char *name, const char *type, const char *help) {
    buf_printf(b, "# HELP %s %s\n# TYPE %s %s\n", name, help, name, type);
}

static void append_metric(buf *b, const char *name, const char *type, const char *help, uint64_t value) {
    append_metric_head(b, name, type, help);
    buf_printf(b, "%s %llu\n", name, (unsigned long long)value);
}

static void append_histogram(buf *b, const char *name, const char *help,
                             const metric_histogram *h, const double *bounds) {
    append_metric_head(b, name, "histogram", help);
    uint64_t total = 0;
    for (int i = 0; i < METRIC_BUCKETS; i++) {
        total += h->bucket[i];
        buf_printf(b, "%s_bucket{le=\"%g\"} %llu\n", name, bounds[i], (unsigned long long)total);
    }
    buf_printf(b, "%s_bucket{le=\"+Inf\"} %llu\n%s_sum %.6f\n%s_count %llu\n",
               name, (unsigned long long)h->count, name, h->sum, name, (unsigned long long)h->count);
}

static void append_loop_metrics(buf *b, const server_metrics *m) {
    static const char *const name[] = {"requests_total", "assessed_total", "prompt_tokens_evaluated_total",
        "output_tokens_total", "reasoning_tokens_total", "prefill_seconds_total", "decode_seconds_total",
        "choosing_seconds_total"};
    static const char *const help[] = {"Requests that finished prefill, by loop passes.",
        "Requests whose passes the model chose.", "Prompt tokens evaluated.",
        "Generated tokens, including reasoning.", "Generated reasoning tokens.",
        "Prefill time, including the choice.", "Decode time.",
        "Time spent choosing passes and reading prompts again."};
    for (int i = 0; i < 8; i++) {
        char metric[64];
        snprintf(metric, sizeof(metric), "q36_loop_%s", name[i]);
        append_metric_head(b, metric, "counter", help[i]);
        for (int p = 1; p <= Q36_LOOP_MAX; p++) {
            const double value[] = {(double)m->loop[p].requests, (double)m->loop[p].assessed,
                (double)m->loop[p].evaluated, (double)m->loop[p].output, (double)m->loop[p].reasoning,
                m->loop[p].prefill, m->loop[p].decode, m->loop[p].choosing};
            buf_printf(b, "%s{passes=\"%d\"} %.*f\n", metric, p, i < 5 ? 0 : 6, value[i]);
        }
    }
}

static void append_metrics(buf *b, server_metrics *live, const char *model, int slots, int ctx) {
    pthread_mutex_lock(&live->mu);
    server_metrics m = *live;
    pthread_mutex_unlock(&live->mu);

    append_metric_head(b, "q36_info", "gauge", "Loaded model.");
    buf_puts(b, "q36_info{model=\"");
    for (const char *p = model; *p; p++) {
        if (*p == '\n') { buf_puts(b, "\\n"); continue; }
        if (*p == '"' || *p == '\\') buf_putc(b, '\\');
        buf_putc(b, *p);
    }
    buf_puts(b, "\"} 1\n");
    append_metric_head(b, "q36_requests_total", "counter", "Finished requests by endpoint and outcome.");
    for (int e = 0; e < ENDPOINT_COUNT; e++) for (int o = 0; o < OUTCOME_COUNT; o++)
        buf_printf(b, "q36_requests_total{endpoint=\"%s\",outcome=\"%s\"} %llu\n",
                   endpoint_paths[e], outcome_names[o], (unsigned long long)m.requests[e][o]);
    append_metric(b, "q36_unauthorized_total", "counter", "Connections refused for a missing or wrong API key.",
                  m.unauthorized);
    append_metric(b, "q36_requests_running", "gauge", "Requests using a session.", (uint64_t)m.running);
    append_metric(b, "q36_requests_waiting", "gauge", "Requests waiting for a session.", (uint64_t)m.waiting);
    append_metric(b, "q36_queue_limit", "gauge", "Most requests that may wait.", (uint64_t)m.queue_limit);
    append_metric(b, "q36_queue_full_total", "counter", "Requests refused because too many were waiting.", m.queue_full);
    append_metric(b, "q36_sessions", "gauge", "Resident sessions.", (uint64_t)slots);
    append_metric(b, "q36_context_tokens", "gauge", "Context size of each session.", (uint64_t)ctx);
    append_metric(b, "q36_prompt_tokens_total", "counter", "Prompt tokens, including cached ones.", m.prompt);
    append_metric(b, "q36_prompt_tokens_cached_total", "counter", "Prompt tokens reused from a session.", m.cached);
    append_metric(b, "q36_output_tokens_total", "counter", "Generated tokens, including reasoning.", m.output);
    append_metric(b, "q36_reasoning_tokens_total", "counter", "Generated reasoning tokens.", m.reasoning);
    append_metric(b, "q36_decode_steps_total", "counter",
                  "Decode steps. Output tokens per step rise with MTP.", m.steps);
    append_histogram(b, "q36_request_queue_seconds", "Time waiting for a session.", &m.queue, latency_buckets);
    append_histogram(b, "q36_time_to_first_token_seconds", "Time from queueing to the first token.",
                     &m.first_token, latency_buckets);
    append_histogram(b, "q36_time_per_output_token_seconds", "Mean decode time per token in each request.",
                     &m.per_token, token_buckets);
    append_histogram(b, "q36_request_duration_seconds", "Time from queueing to the end of the request.",
                     &m.total, latency_buckets);
    if (m.has_loop) append_loop_metrics(b, &m);
}

/* Fixed after startup. No keys means that every client is accepted. */
typedef struct {
    char **v;
    int len;
} api_keys;

struct server {
    server_metrics metrics;
    api_keys keys;
    server_image_cache image_cache;
    q36_engine *engine;
    /* slots[0] remains the legacy session when batching is disabled. */
    q36_session *session;
    server_slot *slots;
    int slot_count;
    bool batched_mode;
    int mixed_prefill_quantum;
    pthread_t *slot_threads;
    pthread_t decode_thread;
    int default_tokens;
    kv_disk_cache kv;
    tool_memory tool_mem;
    bool disable_loop_escaping;
    bool disable_exact_tool_replay;
    bool mtp_exact;
    bool mtp_opportunistic;
    int loop_passes, loop_switch_max;
    pthread_mutex_t tool_mu;
    pthread_mutex_t kv_mu;
    pthread_mutex_t inference_mu;
    pthread_mutex_t model_mu;
    pthread_cond_t model_cv;
    bool model_busy;
    bool model_stopping;
    int decode_pending;
    int inference_waiting;
    int active_generations;
    int last_prefill_slot;
    pthread_mutex_t mu;
    pthread_cond_t cv;
    pthread_cond_t clients_cv;
    job *head;
    job *tail;
    bool stopping;
    int clients;
    int max_clients;
    int queue_max;
    int admitted;       /* Requests being prepared, waiting or running. */
    size_t upload_bytes;
    double unauthorized_logged, busy_logged;
    FILE *trace;
    pthread_mutex_t trace_mu;
    uint64_t trace_seq;
};

/* A prefilling slot drops this mutex between chunks but retakes it at once.
 * Announce the wait so server_prefill_enter() lets this thread go first. */
static void server_inference_lock(server *s) {
    pthread_mutex_lock(&s->model_mu);
    s->inference_waiting++;
    pthread_mutex_unlock(&s->model_mu);
    pthread_mutex_lock(&s->inference_mu);
    pthread_mutex_lock(&s->model_mu);
    s->inference_waiting--;
    pthread_cond_broadcast(&s->model_cv);
    pthread_mutex_unlock(&s->model_mu);
}

static void server_inference_unlock(server *s) {
    pthread_mutex_unlock(&s->inference_mu);
}

/* Count each allocation once, from encoding through prompt construction,
 * queueing and request cleanup. The LRU owns a separate copy. */
static bool server_encode_image(server *s, request *r, const server_image_input *input,
                                q36_vision_embedding *out,
                                char *err, size_t errlen) {
    server_image_cache *c = &s->image_cache;
    uint32_t dim = q36_engine_embd_dim(s->engine);
    bool hit = server_image_cache_get(c, input, out);
    if (hit) {
        r->image_hits |= 1u << r->embedding_count;
    } else {
        if (!q36_engine_vision_encode_memory(s->engine, input->encoded,
                                             input->encoded_len, out, err, errlen))
            return false;
        server_image_cache_put(c, input, out, dim, SERVER_IMAGE_CACHE_BYTES);
    }
    size_t bytes = (size_t)out->token_count * dim * sizeof(float);
    r->image_owner = s;
    r->embedding_count++;
    r->embedding_bytes += bytes;
    c->active_count++;
    c->active_bytes += bytes;
    server_log(Q36_LOG_KVCACHE, "q36-server: vision embedding %s cache_encoded_bytes=%zu "
               "cache_embedding_bytes=%zu hits=%zu misses=%zu evictions=%zu "
               "active_embeddings=%zu active_bytes=%zu",
               hit ? "cache hit" : "encoded", c->encoded_bytes, c->bytes-c->encoded_bytes,
               c->hits, c->misses, c->evictions, c->active_count, c->active_bytes);
    return true;
}

static void server_release_images(request *r) {
    for (size_t i = 0; i < r->image_count; i++) {
        free(r->images[i].embedding.data);
        r->images[i].embedding.data = NULL;
    }
    server *s = r->image_owner;
    if (!s) return;
    r->image_owner = NULL;
    server_image_cache *c = &s->image_cache;
    server_inference_lock(s);
    c->active_count -= r->embedding_count;
    c->active_bytes -= r->embedding_bytes;
    server_log(Q36_LOG_KVCACHE, "q36-server: vision released active_embeddings=%zu active_bytes=%zu",
               c->active_count, c->active_bytes);
    server_inference_unlock(s);
}

/* The longest MTP block is 16 tokens; keep room for one more. */
enum { Q36_SERVER_BLOCK = 17 };

struct server_slot {
    server *srv;
    int id;
    q36_session *session;
    char **pending_ids;
    size_t pending_count;
    int pending_pos;
    api_style pending_api;
    char *pending_tools;
    int continued_last_store_tokens;
    bool partial_prefill;
    job *assigned;
    bool busy;
    bool prefill_waiting;
    bool decode_pending;
    bool decode_in_flight;
    bool decode_done;
    int decode_token;
    int decode_max;     /* One for plain decode; more lets MTP run. */
    bool decode_tools;
    int decode_count;
    int decode_out[Q36_SERVER_BLOCK];
    uint64_t mtp_rng;
    int decode_rc;
    char decode_err[160];
};

static void slot_pending_clear(server_slot *slot) {
    for (size_t i = 0; i < slot->pending_count; i++) free(slot->pending_ids[i]);
    free(slot->pending_ids);
    free(slot->pending_tools);
    slot->pending_ids = NULL;
    slot->pending_tools = NULL;
    slot->pending_count = 0;
    slot->pending_pos = 0;
}

static bool slot_pending_matches(const server_slot *slot, const request *r) {
    if (!slot->pending_count || slot->pending_count != r->continuation_count ||
        slot->pending_api != r->api || slot->pending_pos != q36_session_pos(slot->session) ||
        strcmp(slot->pending_tools, r->tool_schema_key ? r->tool_schema_key : "")) return false;
    for (size_t i = 0; i < r->continuation_count; i++) {
        bool found = false;
        for (size_t k = 0; k < i; k++)
            if (!strcmp(r->continuation_ids[i], r->continuation_ids[k])) return false;
        for (size_t k = 0; k < slot->pending_count; k++)
            if (!strcmp(r->continuation_ids[i], slot->pending_ids[k])) found = true;
        if (!found) return false;
    }
    return true;
}

/* Jobs are stack-owned by the client thread.  The worker signals completion
 * after the response has been written, so request data and the socket remain
 * valid without heap-allocating per-request job objects. */
struct job {
    int fd;
    request req;
    bool responding;
    bool disconnected;
    double next_ping;
    char id[96];                /* Chunks sent before and after prefill share it. */
    struct { int total, cache, processed; double start, sent; } progress;
    bool done;
    pthread_mutex_t mu;
    pthread_cond_t cv;
    job *next;
};

/* TCP reports a client that closed as end of input until something is sent.
 * Half-closed clients count as gone too, as in llama.cpp. */
static bool job_disconnected_locked(job *j) {
    if (j->disconnected) return true;
    struct pollfd p = {.fd = j->fd, .events = POLLIN};
    if (poll(&p, 1, 0) <= 0) return false;
    char c;
    j->disconnected = (p.revents & (POLLHUP | POLLERR | POLLNVAL)) ||
        ((p.revents & POLLIN) && recv(j->fd, &c, 1, MSG_PEEK | MSG_DONTWAIT) == 0);
    return j->disconnected;
}

/* Clients count these empty chunks as signs of life and can show them. They
 * ignore SSE comments. While queued, nothing has been processed yet. */
static bool job_reports_progress(const job *j) {
    return j->req.return_progress && j->req.stream && j->req.kind == REQ_CHAT &&
           j->req.api == API_OPENAI && !j->responding;
}

static bool job_send_progress_locked(job *j) {
    const double now = now_sec();
    if (!j->id[0]) responses_random_id(j->id, sizeof(j->id), "chatcmpl-");
    buf b = {0};
    buf_printf(&b, "data: {\"id\":\"%s\",\"object\":\"chat.completion.chunk\",\"created\":%ld,\"model\":",
               j->id, (long)time(NULL));
    json_escape(&b, j->req.model);
    buf_printf(&b, ",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":null}],"
               "\"prompt_progress\":{\"total\":%d,\"cache\":%d,\"processed\":%d,\"time_ms\":%.0f}}\n\n",
               j->progress.total ? j->progress.total : j->req.prompt.len, j->progress.cache, j->progress.processed,
               j->progress.start ? (now - j->progress.start) * 1000.0 : 0.0);
    bool ok = send_all(j->fd, b.ptr, b.len);
    buf_free(&b);
    j->progress.sent = now;
    j->next_ping = now + Q36_SERVER_PING_SEC;
    j->disconnected = !ok;
    return ok;
}

/* Called by the session as it reads the prompt, at most one chunk a second. */
static void job_note_progress(job *j, int processed) {
    pthread_mutex_lock(&j->mu);
    if (processed > j->progress.total) processed = j->progress.total;
    j->progress.processed = processed;
    /* Until the headers are out, the request can still fail with a plain error. */
    if (job_reports_progress(j) && j->next_ping && !j->disconnected &&
        (processed == j->progress.total || now_sec() - j->progress.sent >= 1))
        job_send_progress_locked(j);
    pthread_mutex_unlock(&j->mu);
}

/* The client thread can ping even during a single slow GPU submission.
 * Serialize with the worker's cancellation checks until it takes the socket. */
static bool job_cancelled_locked(job *j) {
    if (g_stop_requested || job_disconnected_locked(j)) return true;
    if (!j->req.stream) return false;
    double now = now_sec();
    if (now < j->next_ping) return false;
    static const char ping[] = ": keep-alive\n\n";
    const bool progress = job_reports_progress(j);
    bool ok = !j->next_ping ? sse_headers(j->fd) : progress || send_all(j->fd, ping, sizeof(ping)-1);
    if (ok && progress) return !job_send_progress_locked(j);
    j->next_ping = now + Q36_SERVER_PING_SEC;
    j->disconnected = !ok;
    return !ok;
}

static bool job_cancelled(void *ud) {
    job *j = ud;
    pthread_mutex_lock(&j->mu);
    bool cancelled = job_cancelled_locked(j);
    pthread_mutex_unlock(&j->mu);
    return cancelled;
}

/* =========================================================================
 * Tool Call Text Memory.
 * =========================================================================
 *
 * The model speaks native Qwen tool-call text, while OpenAI and Anthropic clients round-trip tool
 * calls as JSON.  Re-rendering that JSON is not always the same byte sequence:
 * clients may preserve, sort, or rebuild object keys differently.  Tool call
 * ids are the bridge between both worlds.  For every generated tool call we
 * remember the exact <tool_call> block sampled by the model under a random id.  When
 * the client later sends the same id back in conversation history, we replay
 * the sampled tool text verbatim and keep the KV cache aligned with the live model
 * state.
 */

#define Q36_TOOL_MEMORY_DEFAULT_MAX_IDS 100000
#define Q36_TOOL_MEMORY_MAX_BYTES (512u * 1024u * 1024u)

static int tool_memory_max_entries(const tool_memory *m) {
    return m && m->max_entries > 0 ? m->max_entries : Q36_TOOL_MEMORY_DEFAULT_MAX_IDS;
}

static size_t tool_memory_max_bytes(const tool_memory *m) {
    return m && m->max_bytes > 0 ? m->max_bytes : Q36_TOOL_MEMORY_MAX_BYTES;
}

static void tool_memory_init_locked(tool_memory *m) {
    if (m->by_id && m->by_block) return;
    m->by_id = raxNew();
    m->by_block = raxNew();
    if (!m->by_id || !m->by_block) die("out of memory");
}

static void tool_memory_link_head(tool_memory *m, tool_memory_entry *e) {
    e->prev = NULL;
    e->next = m->head;
    if (m->head) m->head->prev = e;
    else m->tail = e;
    m->head = e;
}

static void tool_memory_unlink(tool_memory *m, tool_memory_entry *e) {
    if (e->prev) e->prev->next = e->next;
    else m->head = e->next;
    if (e->next) e->next->prev = e->prev;
    else m->tail = e->prev;
    e->prev = e->next = NULL;
}

static void tool_memory_touch(tool_memory *m, tool_memory_entry *e) {
    e->stamp = ++m->clock;
    if (m->head == e) return;
    tool_memory_unlink(m, e);
    tool_memory_link_head(m, e);
}

static void tool_block_unlink_entry(tool_memory_block *b, tool_memory_entry *e) {
    tool_memory_entry **p = &b->entries;
    while (*p) {
        if (*p == e) {
            *p = e->block_next;
            e->block_next = NULL;
            return;
        }
        p = &(*p)->block_next;
    }
}

static tool_memory_block *tool_memory_find_block_locked(tool_memory *m,
                                                        const char *qwen_tool,
                                                        size_t len) {
    if (!m->by_block || !qwen_tool || len == 0) return NULL;
    void *v = raxFind(m->by_block, (unsigned char *)qwen_tool, len);
    return v == raxNotFound ? NULL : v;
}

static tool_memory_block *tool_memory_get_block_locked(tool_memory *m,
                                                       const char *qwen_tool,
                                                       size_t len) {
    tool_memory_block *b = tool_memory_find_block_locked(m, qwen_tool, len);
    if (b) return b;

    b = xmalloc(sizeof(*b));
    memset(b, 0, sizeof(*b));
    b->qwen_tool = xstrndup(qwen_tool, len);
    b->len = len;
    b->bytes = len + 1 + sizeof(*b);
    if (!raxInsert(m->by_block, (unsigned char *)b->qwen_tool, b->len, b, NULL)) {
        free(b->qwen_tool);
        free(b);
        die("out of memory");
    }
    m->bytes += b->bytes;
    return b;
}

static void tool_memory_release_block_locked(tool_memory *m, tool_memory_block *b) {
    if (!b) return;
    if (--b->refs > 0) return;
    if (m->by_block) {
        void *old = NULL;
        (void)raxRemove(m->by_block, (unsigned char *)b->qwen_tool, b->len, &old);
    }
    if (m->bytes >= b->bytes) m->bytes -= b->bytes;
    else m->bytes = 0;
    free(b->qwen_tool);
    free(b);
}

static void tool_memory_remove_entry_locked(tool_memory *m, tool_memory_entry *e) {
    if (!e) return;
    if (m->by_id && e->id) {
        void *old = NULL;
        (void)raxRemove(m->by_id, (unsigned char *)e->id, strlen(e->id), &old);
    }
    tool_memory_unlink(m, e);
    if (e->block) tool_block_unlink_entry(e->block, e);
    if (m->bytes >= e->bytes) m->bytes -= e->bytes;
    else m->bytes = 0;
    if (m->entries > 0) m->entries--;
    free(e->id);
    free(e->native_key);
    tool_memory_release_block_locked(m, e->block);
    free(e);
}

static void tool_memory_prune_locked(tool_memory *m) {
    while ((m->entries > tool_memory_max_entries(m) ||
            m->bytes > tool_memory_max_bytes(m)) && m->tail)
    {
        tool_memory_remove_entry_locked(m, m->tail);
    }
}

static tool_memory_entry *tool_memory_find_entry_locked(tool_memory *m,
                                                        const char *id) {
    if (!m->by_id || !id || !id[0]) return NULL;
    void *v = raxFind(m->by_id, (unsigned char *)id, strlen(id));
    return v == raxNotFound ? NULL : v;
}

static void tool_memory_put_locked(tool_memory *m, const char *id,
                                   const char *qwen_tool, tool_memory_source source,
                                   const char *native_key) {
    if (!id || !id[0] || !qwen_tool || !qwen_tool[0]) return;
    tool_memory_init_locked(m);

    size_t qwen_tool_len = strlen(qwen_tool);
    tool_memory_entry *old = tool_memory_find_entry_locked(m, id);
    if (old && !native_key && !old->native_key && old->block && old->block->len == qwen_tool_len &&
        !memcmp(old->block->qwen_tool, qwen_tool, qwen_tool_len))
    {
        if (source == TOOL_MEMORY_RAM) old->source = TOOL_MEMORY_RAM;
        tool_memory_touch(m, old);
        tool_memory_prune_locked(m);
        return;
    }
    if (old) tool_memory_remove_entry_locked(m, old);

    tool_memory_block *b = tool_memory_get_block_locked(m, qwen_tool, qwen_tool_len);
    tool_memory_entry *e = xmalloc(sizeof(*e));
    memset(e, 0, sizeof(*e));
    e->id = xstrdup(id);
    e->block = b;
    e->bytes = strlen(id) + 1 + sizeof(*e);
    if (native_key) {
        e->native_key = xstrdup(native_key);
        e->bytes += strlen(native_key) + 1;
    }
    e->stamp = ++m->clock;
    e->source = source;
    e->block_next = b->entries;
    b->entries = e;
    b->refs++;

    if (!raxInsert(m->by_id, (unsigned char *)e->id, strlen(e->id), e, NULL)) {
        tool_block_unlink_entry(b, e);
        free(e->id);
        free(e->native_key);
        free(e);
        tool_memory_release_block_locked(m, b);
        die("out of memory");
    }
    tool_memory_link_head(m, e);
    m->entries++;
    m->bytes += e->bytes;
    tool_memory_prune_locked(m);
}

static void tool_memory_free(tool_memory *m) {
    while (m->tail) tool_memory_remove_entry_locked(m, m->tail);
    if (m->by_id) raxFree(m->by_id);
    if (m->by_block) raxFree(m->by_block);
    memset(m, 0, sizeof(*m));
}

static bool tool_memory_has_id(server *s, const char *id) {
    if (!s || s->disable_exact_tool_replay || !id || !id[0]) return false;
    pthread_mutex_lock(&s->tool_mu);
    bool found = tool_memory_find_entry_locked(&s->tool_mem, id) != NULL;
    pthread_mutex_unlock(&s->tool_mu);
    return found;
}

static int native_arg_order(const void *a, const void *b) {
    return strcmp(((const json_arg *)a)->key, ((const json_arg *)b)->key);
}

/* A native replay replaces the whole assistant turn. Clients may edit a call
 * in place, or just reserialize its arguments in a different order. */
static char *native_call_key(const tool_call *tc) {
    json_args args = {0};
    if (!muse_tool_name(tc->name) || !json_args_parse(tc->arguments, &args)) return NULL;
    if (args.len > 1) qsort(args.v, args.len, sizeof(*args.v), native_arg_order);
    buf key = {0};
    json_escape(&key, tc->name);
    buf_putc(&key, '{');
    for (int i = 0; i < args.len; i++) {
        if (i) buf_putc(&key, ',');
        append_json_arg_pair(&key, &args.v[i]);
    }
    buf_putc(&key, '}');
    json_args_free(&args);
    return buf_take(&key);
}

static void tool_memory_remember(server *s, const tool_calls *calls) {
    if (!s || s->disable_exact_tool_replay ||
        !calls || !calls->raw_tool_text || !calls->raw_tool_text[0]) return;
    char *key = NULL;
    if (!strncmp(calls->raw_tool_text, " to=", 4) || inkling_tool_frame(calls->raw_tool_text)) {
        if (calls->len != 1) return;
        key = native_call_key(calls->v);
        if (!key) return;
    }
    pthread_mutex_lock(&s->tool_mu);
    for (int i = 0; i < calls->len; i++) {
        tool_memory_put_locked(&s->tool_mem, calls->v[i].id, calls->raw_tool_text,
                               TOOL_MEMORY_RAM, key);
        tool_memory_entry *entry = tool_memory_find_entry_locked(&s->tool_mem, calls->v[i].id);
        if (entry) entry->empty_think = calls->replay_empty_think;
    }
    pthread_mutex_unlock(&s->tool_mu);
    free(key);
}

static bool qwen_tool_text_valid(const char *text) {
    char *content = NULL;
    char *reasoning = NULL;
    tool_calls calls = {0};
    bool ok = parse_generated_message(text, &content, &reasoning, &calls) &&
              calls.len > 0;
    free(content);
    free(reasoning);
    tool_calls_free(&calls);
    return ok;
}

static void tool_memory_put_source(server *s, const char *id, const char *tool_text,
                                   tool_memory_source source) {
    if (!s || s->disable_exact_tool_replay ||
        !id || !id[0] || !tool_text || !tool_text[0] ||
        !qwen_tool_text_valid(tool_text)) return;
    pthread_mutex_lock(&s->tool_mu);
    tool_memory_put_locked(&s->tool_mem, id, tool_text, source, NULL);
    pthread_mutex_unlock(&s->tool_mu);
}

#ifdef Q36_SERVER_TEST
static void tool_memory_put(server *s, const char *id, const char *tool_text) {
    tool_memory_put_source(s, id, tool_text, TOOL_MEMORY_RAM);
}
#endif

static void tool_memory_attach_to_messages(server *s, chat_msgs *msgs,
                                           tool_replay_stats *stats) {
    if (!msgs) return;
    if (!s || s->disable_exact_tool_replay) {
        if (stats) {
            for (int i = 0; i < msgs->len; i++) {
                tool_calls *calls = &msgs->v[i].calls;
                if (calls->len == 0 || calls->raw_tool_text) continue;
                stats->canonical++;
                stats->missing_ids += calls->len;
            }
        }
        return;
    }
    pthread_mutex_lock(&s->tool_mu);
    for (int i = 0; i < msgs->len; i++) {
        tool_calls *calls = &msgs->v[i].calls;
        if (calls->len == 0 || calls->raw_tool_text) continue;
        tool_memory_block *matched = NULL;
        tool_memory_source matched_source = TOOL_MEMORY_DISK;
        bool exact = true, empty_think = true;
        int missing = 0;
        for (int j = 0; j < calls->len; j++) {
            tool_memory_entry *entry = tool_memory_find_entry_locked(&s->tool_mem, calls->v[j].id);
            if (!entry || !entry->block) {
                exact = false;
                missing++;
                continue;
            }
            if (entry->native_key) {
                char *key = calls->len == 1 ? native_call_key(calls->v) : NULL;
                bool same = key && !strcmp(key, entry->native_key);
                free(key);
                if (!same) {
                    exact = false;
                    continue;
                }
            }
            tool_memory_touch(&s->tool_mem, entry);
            if (!entry->empty_think) empty_think = false;
            if (!matched) matched = entry->block;
            else if (matched != entry->block) exact = false;
            if (entry->source == TOOL_MEMORY_RAM) matched_source = TOOL_MEMORY_RAM;
        }
        if (exact && matched) {
            calls->raw_tool_text = xstrdup(matched->qwen_tool);
            calls->replay_empty_think = empty_think;
            if (stats) {
                if (matched_source == TOOL_MEMORY_RAM) stats->mem++;
                else stats->disk++;
            }
        } else if (stats) {
            stats->canonical++;
            stats->missing_ids += missing;
        }
    }
    pthread_mutex_unlock(&s->tool_mu);
}

static bool tool_calls_contains_id(const tool_calls *calls, const char *id, int upto) {
    if (!calls || !id || !id[0]) return false;
    if (upto > calls->len) upto = calls->len;
    for (int i = 0; i < upto; i++) {
        if (calls->v[i].id && !strcmp(calls->v[i].id, id)) return true;
    }
    return false;
}

static void assign_tool_call_ids(server *s, tool_calls *calls, api_style api) {
    if (!calls) return;
    for (int i = 0; i < calls->len; i++) {
        if (calls->v[i].id && calls->v[i].id[0]) continue;
        char id[64];
        for (;;) {
            random_tool_id(id, sizeof(id), api);
            if (!tool_calls_contains_id(calls, id, i) && !tool_memory_has_id(s, id)) break;
        }
        calls->v[i].id = xstrdup(id);
    }
}

static void apply_openai_stream_tool_ids(tool_calls *calls,
                                         const openai_stream *st) {
    if (!calls || !st) return;
    int n = calls->len < st->tool.ids_cap ? calls->len : st->tool.ids_cap;
    for (int i = 0; i < n; i++) {
        if (calls->v[i].id && calls->v[i].id[0]) continue;
        if (st->tool.ids[i] && st->tool.ids[i][0]) calls->v[i].id = xstrdup(st->tool.ids[i]);
    }
}

/* =========================================================================
 * Disk KV Cache.
 * =========================================================================
 *
 * The legacy server has one live session; batched mode has one per resident
 * slot. We persist reusable snapshots when a cold prompt reaches a useful
 * prefix, when a long conversation grows, and before an idle slot is reused.
 * The cache key is the SHA1 of the rendered byte prefix.  The payload still
 * stores exact token IDs and graph state; the filename only selects a checkpoint
 * whose decoded transcript bytes are a prefix of the next rendered request.
 *
 * Files are loaded with plain read/write I/O into the existing graph tensors;
 * mmap is deliberately avoided here so cache restore cannot add more VM
 * mappings to a process that already maps a very large GGUF.
 *
 * Stores are created only when the live graph is already at the checkpoint we
 * want to persist.  For long cold prompts this means prefill reaches the stable
 * boundary first, writes that prefix, and then continues with the suffix.  We
 * never roll the session backward just to build a disk cache entry: that would
 * turn cache population into a second hidden prefill.
 *
 * File layout:
 *
 *   "KVC" version
 *   quant bits, save reason, token count, hit count, context size
 *   creation time, last-used time, payload byte count
 *   rendered text byte count + rendered text for human inspection
 *   Q36 engine payload written by q36_session_save_payload()
 *   optional tool-id map section
 *
 * The filename is SHA1(rendered text bytes), not SHA1(token ids).  The optional
 * tool-id map is not part of model state, but it is needed to render future
 * client JSON back to the exact tool block sampled by the model.  We persist only
 * mappings whose QWEN_TOOL block appears in the saved rendered text.
 */

#define KV_CACHE_MAGIC0 'K'
#define KV_CACHE_MAGIC1 'V'
#define KV_CACHE_MAGIC2 'C'
#define KV_CACHE_VERSION 1u
#define KV_CACHE_FIXED_HEADER 48u
#define KV_CACHE_DEFAULT_MIN_TOKENS 512
#define KV_CACHE_DEFAULT_COLD_MAX_TOKENS 30000
/* Tokenizers may merge text across the prompt boundary.  Trimming a small tail
 * still improves the cheap token-prefix path, while text-prefix lookup handles
 * the cases where canonical prompt tokenization spells the same bytes
 * differently.  The 2048 alignment also matches the Metal prefill chunk
 * schedule, which keeps compressor row finalization identical to a cold full
 * prompt. */
#define KV_CACHE_DEFAULT_BOUNDARY_TRIM_TOKENS 32
#define KV_CACHE_DEFAULT_BOUNDARY_ALIGN_TOKENS 2048
#define KV_CACHE_DEFAULT_CONTINUED_INTERVAL_TOKENS 10000
#define KV_CACHE_DEFAULT_MB 4096
#define KV_EXT_TOOL_MAP (1u << 0)
#define KV_TOOL_MAP_MAGIC0 'K'
#define KV_TOOL_MAP_MAGIC1 'T'
#define KV_TOOL_MAP_MAGIC2 'M'
#define KV_TOOL_MAP_VERSION 1u
#define KV_TOOL_MAP_HEADER 8u

typedef enum {
    KV_REASON_UNKNOWN   = 0,
    KV_REASON_COLD      = 1,
    KV_REASON_CONTINUED = 2,
    KV_REASON_EVICT     = 3,
    KV_REASON_SHUTDOWN  = 4,
} kv_cache_reason;

static uint8_t kv_reason_code(const char *reason) {
    if (!reason) return KV_REASON_UNKNOWN;
    if (!strcmp(reason, "cold")) return KV_REASON_COLD;
    if (!strcmp(reason, "continued")) return KV_REASON_CONTINUED;
    if (!strcmp(reason, "evict")) return KV_REASON_EVICT;
    if (!strcmp(reason, "shutdown")) return KV_REASON_SHUTDOWN;
    return KV_REASON_UNKNOWN;
}

static kv_cache_options kv_cache_default_options(void) {
    return (kv_cache_options){
        .min_tokens = KV_CACHE_DEFAULT_MIN_TOKENS,
        .cold_max_tokens = KV_CACHE_DEFAULT_COLD_MAX_TOKENS,
        .continued_interval_tokens = KV_CACHE_DEFAULT_CONTINUED_INTERVAL_TOKENS,
        .boundary_trim_tokens = KV_CACHE_DEFAULT_BOUNDARY_TRIM_TOKENS,
        .boundary_align_tokens = KV_CACHE_DEFAULT_BOUNDARY_ALIGN_TOKENS,
    };
}

static void le_put32(uint8_t *p, uint32_t v) {
    p[0] = (uint8_t)v;
    p[1] = (uint8_t)(v >> 8);
    p[2] = (uint8_t)(v >> 16);
    p[3] = (uint8_t)(v >> 24);
}

static void le_put64(uint8_t *p, uint64_t v) {
    for (int i = 0; i < 8; i++) p[i] = (uint8_t)(v >> (8 * i));
}

static uint32_t le_get32(const uint8_t *p) {
    return (uint32_t)p[0] |
           ((uint32_t)p[1] << 8) |
           ((uint32_t)p[2] << 16) |
           ((uint32_t)p[3] << 24);
}

static uint64_t le_get64(const uint8_t *p) {
    uint64_t v = 0;
    for (int i = 7; i >= 0; i--) v = (v << 8) | p[i];
    return v;
}

typedef struct {
    uint32_t h[5];
    uint64_t bytes;
    uint8_t block[64];
    size_t used;
} sha1_ctx;

static uint32_t rol32(uint32_t v, int n) {
    return (v << n) | (v >> (32 - n));
}

static void sha1_transform(sha1_ctx *c, const uint8_t block[64]) {
    uint32_t w[80];
    for (int i = 0; i < 16; i++) {
        w[i] = ((uint32_t)block[i * 4] << 24) |
               ((uint32_t)block[i * 4 + 1] << 16) |
               ((uint32_t)block[i * 4 + 2] << 8) |
               (uint32_t)block[i * 4 + 3];
    }
    for (int i = 16; i < 80; i++) w[i] = rol32(w[i - 3] ^ w[i - 8] ^ w[i - 14] ^ w[i - 16], 1);

    uint32_t a = c->h[0], b = c->h[1], d = c->h[3], e = c->h[4];
    uint32_t cc = c->h[2];
    for (int i = 0; i < 80; i++) {
        uint32_t f, k;
        if (i < 20) {
            f = (b & cc) | ((~b) & d);
            k = 0x5a827999u;
        } else if (i < 40) {
            f = b ^ cc ^ d;
            k = 0x6ed9eba1u;
        } else if (i < 60) {
            f = (b & cc) | (b & d) | (cc & d);
            k = 0x8f1bbcdcu;
        } else {
            f = b ^ cc ^ d;
            k = 0xca62c1d6u;
        }
        uint32_t tmp = rol32(a, 5) + f + e + k + w[i];
        e = d;
        d = cc;
        cc = rol32(b, 30);
        b = a;
        a = tmp;
    }
    c->h[0] += a;
    c->h[1] += b;
    c->h[2] += cc;
    c->h[3] += d;
    c->h[4] += e;
}

static void sha1_init(sha1_ctx *c) {
    c->h[0] = 0x67452301u;
    c->h[1] = 0xefcdab89u;
    c->h[2] = 0x98badcfeu;
    c->h[3] = 0x10325476u;
    c->h[4] = 0xc3d2e1f0u;
    c->bytes = 0;
    c->used = 0;
}

static void sha1_update(sha1_ctx *c, const void *ptr, size_t len) {
    const uint8_t *p = ptr;
    c->bytes += len;
    while (len != 0) {
        size_t n = 64 - c->used;
        if (n > len) n = len;
        memcpy(c->block + c->used, p, n);
        c->used += n;
        p += n;
        len -= n;
        if (c->used == 64) {
            sha1_transform(c, c->block);
            c->used = 0;
        }
    }
}

static void sha1_final(sha1_ctx *c, uint8_t out[20]) {
    uint64_t bits = c->bytes * 8;
    uint8_t one = 0x80;
    uint8_t zero = 0;
    sha1_update(c, &one, 1);
    while (c->used != 56) sha1_update(c, &zero, 1);
    uint8_t len[8];
    for (int i = 0; i < 8; i++) len[7 - i] = (uint8_t)(bits >> (8 * i));
    sha1_update(c, len, sizeof(len));
    for (int i = 0; i < 5; i++) {
        out[i * 4] = (uint8_t)(c->h[i] >> 24);
        out[i * 4 + 1] = (uint8_t)(c->h[i] >> 16);
        out[i * 4 + 2] = (uint8_t)(c->h[i] >> 8);
        out[i * 4 + 3] = (uint8_t)c->h[i];
    }
}

static void hex20(const uint8_t in[20], char out[41]) {
    static const char hex[] = "0123456789abcdef";
    for (int i = 0; i < 20; i++) {
        out[i * 2] = hex[in[i] >> 4];
        out[i * 2 + 1] = hex[in[i] & 15];
    }
    out[40] = '\0';
}

static void sha1_bytes_hex(const void *ptr, size_t len, char out[41]) {
    sha1_ctx c;
    sha1_init(&c);
    sha1_update(&c, ptr, len);
    uint8_t digest[20];
    sha1_final(&c, digest);
    hex20(digest, out);
}

typedef struct {
    rax *ids;
} id_set;

static void id_set_init(id_set *set) {
    set->ids = raxNew();
    if (!set->ids) die("out of memory");
}

static bool id_set_contains(const id_set *set, const char *id) {
    if (!set || !set->ids || !id || !id[0]) return false;
    return raxFind(set->ids, (unsigned char *)id, strlen(id)) != raxNotFound;
}

static void id_set_add(id_set *set, const char *id) {
    if (!set || !set->ids || !id || !id[0] || id_set_contains(set, id)) return;
    if (!raxInsert(set->ids, (unsigned char *)id, strlen(id), (void *)1, NULL))
        die("out of memory");
}

static void id_set_free(id_set *set) {
    if (set && set->ids) raxFree(set->ids);
    if (set) memset(set, 0, sizeof(*set));
}

static void collect_tool_call_ids(const chat_msgs *msgs, id_set *ids) {
    if (!msgs || !ids) return;
    for (int i = 0; i < msgs->len; i++) {
        const tool_calls *calls = &msgs->v[i].calls;
        for (int j = 0; j < calls->len; j++) {
            id_set_add(ids, calls->v[j].id);
        }
    }
}

static bool sha_hex_name(const char *name, char sha[41]) {
    if (strlen(name) != 43 || strcmp(name + 40, ".kv")) return false;
    for (int i = 0; i < 40; i++) {
        if (!isxdigit((unsigned char)name[i])) return false;
        sha[i] = (char)tolower((unsigned char)name[i]);
    }
    sha[40] = '\0';
    return true;
}

static char *path_join(const char *dir, const char *name) {
    buf b = {0};
    buf_puts(&b, dir);
    if (b.len == 0 || b.ptr[b.len - 1] != '/') buf_putc(&b, '/');
    buf_puts(&b, name);
    return buf_take(&b);
}

static char *kv_path_for_sha(kv_disk_cache *kc, const char sha[41]) {
    char name[44];
    memcpy(name, sha, 40);
    memcpy(name + 40, ".kv", 4);
    return path_join(kc->dir, name);
}

static bool mkdir_p(const char *path) {
    if (!path || !path[0]) return false;
    char *tmp = xstrdup(path);
    for (char *p = tmp + 1; *p; p++) {
        if (*p != '/') continue;
        *p = '\0';
        if (mkdir(tmp, 0700) != 0 && errno != EEXIST) {
            free(tmp);
            return false;
        }
        *p = '/';
    }
    bool ok = mkdir(tmp, 0700) == 0 || errno == EEXIST;
    free(tmp);
    return ok;
}

static void kv_entry_free(kv_entry *e) {
    free(e->path);
    memset(e, 0, sizeof(*e));
}

static void kv_cache_clear(kv_disk_cache *kc) {
    for (int i = 0; i < kc->len; i++) kv_entry_free(&kc->entry[i]);
    free(kc->entry);
    kc->entry = NULL;
    kc->len = 0;
    kc->cap = 0;
}

static void kv_cache_push(kv_disk_cache *kc, kv_entry e) {
    if (kc->len == kc->cap) {
        kc->cap = kc->cap ? kc->cap * 2 : 16;
        kc->entry = xrealloc(kc->entry, (size_t)kc->cap * sizeof(kc->entry[0]));
    }
    kc->entry[kc->len++] = e;
}

static const char *find_next_tool_block(const char *p, const char **end_out) {
    if (end_out) *end_out = NULL;
    if (!p) return NULL;

    const char *best = NULL;
    const char *best_end = NULL;

    const struct {
        const char *start;
        const char *end;
    } syntaxes[] = {
        {Q36_TOOL_CALLS_START, Q36_TOOL_CALLS_END},
    };

    for (size_t i = 0; i < sizeof(syntaxes) / sizeof(syntaxes[0]); i++) {
        const char *start = strstr(p, syntaxes[i].start);
        if (!start) continue;
        const char *block_start = start;
        while (block_start > p && (block_start[-1] == '\n' || block_start[-1] == '\r')) {
            block_start--;
        }
        const char *end = strstr(start, syntaxes[i].end);
        if (!end) continue;
        if (!best || block_start < best) {
            best = block_start;
            best_end = end + strlen(syntaxes[i].end);
        }
    }

    if (end_out) *end_out = best_end;
    return best;
}

static int tool_memory_count_blocks_in_text(server *s, const char *text) {
    if (!s || s->disable_exact_tool_replay || !text || !text[0]) return 0;
    int count = 0;
    pthread_mutex_lock(&s->tool_mu);
    const char *p = text;
    for (;;) {
        const char *end = NULL;
        const char *start = find_next_tool_block(p, &end);
        if (!start || !end) break;
        tool_memory_block *b =
            tool_memory_find_block_locked(&s->tool_mem, start, (size_t)(end - start));
        if (b) count += b->refs;
        p = end;
    }
    pthread_mutex_unlock(&s->tool_mu);
    return count;
}

static int tool_memory_count_qwen_tool_in_text(server *s, const char *text) {
    return tool_memory_count_blocks_in_text(s, text);
}

static bool kv_tool_map_write(server *s, FILE *fp, const char *text,
                              uint64_t *written_bytes) {
    if (written_bytes) *written_bytes = 0;
    if (!s || s->disable_exact_tool_replay || !fp || !text || !text[0]) return true;

    pthread_mutex_lock(&s->tool_mu);
    uint32_t count = 0;
    uint64_t bytes = KV_TOOL_MAP_HEADER;
    uint64_t scan = ++s->tool_mem.scan_clock;
    const char *p = text;
    for (;;) {
        const char *end = NULL;
        const char *start = find_next_tool_block(p, &end);
        if (!start || !end) break;
        tool_memory_block *b =
            tool_memory_find_block_locked(&s->tool_mem, start, (size_t)(end - start));
        if (b && b->seen != scan) {
            b->seen = scan;
            for (tool_memory_entry *e = b->entries; e; e = e->block_next) {
                size_t id_len = strlen(e->id);
                size_t qwen_tool_len = b->len;
                if (id_len > UINT32_MAX || qwen_tool_len > UINT32_MAX) continue;
                count++;
                bytes += 8u + (uint64_t)id_len + (uint64_t)qwen_tool_len;
            }
        }
        p = end;
    }
    if (count == 0) {
        pthread_mutex_unlock(&s->tool_mu);
        return true;
    }

    uint8_t h[KV_TOOL_MAP_HEADER];
    h[0] = KV_TOOL_MAP_MAGIC0;
    h[1] = KV_TOOL_MAP_MAGIC1;
    h[2] = KV_TOOL_MAP_MAGIC2;
    h[3] = KV_TOOL_MAP_VERSION;
    le_put32(h + 4, count);
    bool ok = fwrite(h, 1, sizeof(h), fp) == sizeof(h);

    scan = ++s->tool_mem.scan_clock;
    p = text;
    for (;;) {
        const char *end = NULL;
        const char *start = find_next_tool_block(p, &end);
        if (!start || !end || !ok) break;
        tool_memory_block *b =
            tool_memory_find_block_locked(&s->tool_mem, start, (size_t)(end - start));
        if (b && b->seen != scan) {
            b->seen = scan;
            for (tool_memory_entry *e = b->entries; ok && e; e = e->block_next) {
                size_t id_len = strlen(e->id);
                size_t qwen_tool_len = b->len;
                if (id_len > UINT32_MAX || qwen_tool_len > UINT32_MAX) continue;
                uint8_t lens[8];
                le_put32(lens, (uint32_t)id_len);
                le_put32(lens + 4, (uint32_t)qwen_tool_len);
                ok = fwrite(lens, 1, sizeof(lens), fp) == sizeof(lens) &&
                     fwrite(e->id, 1, id_len, fp) == id_len &&
                     fwrite(b->qwen_tool, 1, qwen_tool_len, fp) == qwen_tool_len;
            }
        }
        p = end;
    }
    pthread_mutex_unlock(&s->tool_mu);

    if (ok && written_bytes) *written_bytes = bytes;
    return ok;
}

static int kv_tool_map_load_from_pos(server *s, FILE *fp, const id_set *wanted) {
    if (!s || s->disable_exact_tool_replay || !fp) return 0;
    uint8_t h[KV_TOOL_MAP_HEADER];
    size_t n = fread(h, 1, sizeof(h), fp);
    if (n == 0 && feof(fp)) return 0;
    if (n != sizeof(h)) return 0;
    if (h[0] != KV_TOOL_MAP_MAGIC0 || h[1] != KV_TOOL_MAP_MAGIC1 ||
        h[2] != KV_TOOL_MAP_MAGIC2 || h[3] != KV_TOOL_MAP_VERSION) return 0;

    uint32_t count = le_get32(h + 4);
    if ((uint64_t)count > (uint64_t)tool_memory_max_entries(&s->tool_mem) * 4u) return 0;
    int loaded = 0;
    for (uint32_t i = 0; i < count; i++) {
        uint8_t lens[8];
        if (fread(lens, 1, sizeof(lens), fp) != sizeof(lens)) return loaded;
        uint32_t id_len = le_get32(lens);
        uint32_t qwen_tool_len = le_get32(lens + 4);
        if (id_len == 0 || id_len > 256 || qwen_tool_len == 0 ||
            qwen_tool_len > Q36_TOOL_MEMORY_MAX_BYTES) return loaded;
        char *id = xmalloc((size_t)id_len + 1);
        char *qwen_tool = xmalloc((size_t)qwen_tool_len + 1);
        bool ok = fread(id, 1, id_len, fp) == id_len &&
                  fread(qwen_tool, 1, qwen_tool_len, fp) == qwen_tool_len;
        id[id_len] = '\0';
        qwen_tool[qwen_tool_len] = '\0';
        if (ok && (!wanted || id_set_contains(wanted, id))) {
            tool_memory_put_source(s, id, qwen_tool, TOOL_MEMORY_DISK);
            loaded++;
        }
        free(id);
        free(qwen_tool);
        if (!ok) return loaded;
    }
    return loaded;
}

static void kv_fill_header(uint8_t h[KV_CACHE_FIXED_HEADER], uint8_t quant_bits,
                           uint8_t reason, uint8_t ext_flags,
                           uint32_t tokens, uint32_t hits, uint32_t ctx_size,
                           uint64_t created_at, uint64_t last_used,
                           uint64_t payload_bytes) {
    memset(h, 0, KV_CACHE_FIXED_HEADER);
    h[0] = KV_CACHE_MAGIC0;
    h[1] = KV_CACHE_MAGIC1;
    h[2] = KV_CACHE_MAGIC2;
    h[3] = KV_CACHE_VERSION;
    h[4] = quant_bits;
    h[5] = reason;
    h[6] = ext_flags;
    le_put32(h + 8, tokens);
    le_put32(h + 12, hits);
    le_put32(h + 16, ctx_size);
    le_put64(h + 24, created_at);
    le_put64(h + 32, last_used);
    le_put64(h + 40, payload_bytes);
}

static bool kv_quant_bits_valid(int quant_bits) {
    switch (quant_bits) {
    case 1: case 2: case 3: case 4: case 5: case 6: case 8:
        return true;
    default:
        return false;
    }
}

static bool kv_read_header(FILE *fp, kv_entry *e, uint32_t *text_bytes) {
    uint8_t h[KV_CACHE_FIXED_HEADER];
    if (fread(h, 1, sizeof(h), fp) != sizeof(h)) return false;
    if (h[0] != KV_CACHE_MAGIC0 || h[1] != KV_CACHE_MAGIC1 ||
        h[2] != KV_CACHE_MAGIC2 || h[3] != KV_CACHE_VERSION) return false;
    e->quant_bits = h[4];
    e->reason = h[5] <= KV_REASON_SHUTDOWN ? h[5] : KV_REASON_UNKNOWN;
    e->ext_flags = h[6];
    e->tokens = le_get32(h + 8);
    e->hits = le_get32(h + 12);
    e->ctx_size = le_get32(h + 16);
    e->created_at = le_get64(h + 24);
    e->last_used = le_get64(h + 32);
    e->payload_bytes = le_get64(h + 40);
    uint8_t tb[4];
    if (fread(tb, 1, sizeof(tb), fp) != sizeof(tb)) return false;
    *text_bytes = le_get32(tb);
    e->text_bytes = *text_bytes;
    return e->tokens != 0 && kv_quant_bits_valid(e->quant_bits);
}

static bool kv_read_entry_file(const char *path, const char sha[41], kv_entry *out) {
    struct stat st;
    if (stat(path, &st) != 0 || st.st_size < (off_t)(KV_CACHE_FIXED_HEADER + 4)) return false;
    FILE *fp = fopen(path, "rb");
    if (!fp) return false;
    kv_entry e = {0};
    uint32_t text_bytes = 0;
    bool ok = kv_read_header(fp, &e, &text_bytes);
    fclose(fp);
    if (!ok) return false;
    const uint64_t fixed = KV_CACHE_FIXED_HEADER + 4ull;
    if (UINT64_MAX - fixed < (uint64_t)text_bytes ||
        UINT64_MAX - fixed - (uint64_t)text_bytes < e.payload_bytes) return false;
    const uint64_t expected = fixed + (uint64_t)text_bytes + e.payload_bytes;
    if ((uint64_t)st.st_size < expected) return false;
    memcpy(e.sha, sha, 41);
    e.path = xstrdup(path);
    e.file_size = (uint64_t)st.st_size;
    *out = e;
    return true;
}

static void kv_cache_refresh(kv_disk_cache *kc) {
    if (!kc->enabled) return;
    kv_cache_clear(kc);
    DIR *d = opendir(kc->dir);
    if (!d) return;
    struct dirent *de;
    while ((de = readdir(d)) != NULL) {
        char sha[41];
        if (!sha_hex_name(de->d_name, sha)) continue;
        char *path = path_join(kc->dir, de->d_name);
        kv_entry e = {0};
        if (kv_read_entry_file(path, sha, &e)) kv_cache_push(kc, e);
        free(path);
    }
    closedir(d);
}

static bool kv_cache_touch_file(const char *path, uint32_t hits) {
    FILE *fp = fopen(path, "r+b");
    if (!fp) return false;
    kv_entry e = {0};
    uint32_t text_bytes = 0;
    bool ok = kv_read_header(fp, &e, &text_bytes);
    if (ok) {
        uint8_t h[KV_CACHE_FIXED_HEADER];
        uint64_t now = (uint64_t)time(NULL);
        kv_fill_header(h, e.quant_bits, e.reason, e.ext_flags, e.tokens, hits, e.ctx_size,
                       e.created_at, now, e.payload_bytes);
        ok = fseek(fp, 0, SEEK_SET) == 0 &&
             fwrite(h, 1, sizeof(h), fp) == sizeof(h);
    }
    fclose(fp);
    return ok;
}

static void kv_cache_restore_tool_memory_for_messages(server *s, const chat_msgs *msgs) {
    if (!s || s->disable_exact_tool_replay || !s->kv.enabled || !msgs) return;
    id_set wanted = {0};
    id_set_init(&wanted);
    collect_tool_call_ids(msgs, &wanted);
    if (raxSize(wanted.ids) == 0) {
        id_set_free(&wanted);
        return;
    }

    DIR *d = opendir(s->kv.dir);
    if (!d) {
        id_set_free(&wanted);
        return;
    }
    struct dirent *de;
    while ((de = readdir(d)) != NULL) {
        char sha[41];
        if (!sha_hex_name(de->d_name, sha)) continue;
        (void)sha;
        char *path = path_join(s->kv.dir, de->d_name);
        FILE *fp = fopen(path, "rb");
        free(path);
        if (!fp) continue;

        kv_entry hdr = {0};
        uint32_t text_bytes = 0;
        bool ok = kv_read_header(fp, &hdr, &text_bytes);
        uint64_t skip = (uint64_t)text_bytes + hdr.payload_bytes;
        if (ok && (hdr.ext_flags & KV_EXT_TOOL_MAP) &&
            skip <= (uint64_t)INT64_MAX &&
            fseeko(fp, (off_t)skip, SEEK_CUR) == 0)
        {
            kv_tool_map_load_from_pos(s, fp, &wanted);
        }
        fclose(fp);
    }
    closedir(d);
    id_set_free(&wanted);
}

static double kv_entry_eviction_score(const kv_entry *e) {
    /* Rank unused snapshots by age. Ranking them by tokens per byte
     * would evict a compacted prompt as soon as its reply is saved. */
    if (!e->hits || !e->file_size) return 0.0;
    return ((double)e->hits + 1.0) * (double)e->tokens / (double)e->file_size;
}

/* A checkpoint has no hits until its conversation comes back. While old hits
 * never expire, a full cache would drop each new conversation at the next
 * store. Spend everything idle for this long first. */
#define KV_CACHE_IDLE_SECONDS (2ull * 60ull * 60ull)

static void kv_cache_evict(kv_disk_cache *kc, const char *saved_sha) {
    if (!kc->enabled || kc->budget_bytes == 0) return;
    kv_cache_refresh(kc);
    uint64_t total = 0;
    for (int i = 0; i < kc->len; i++) total += kc->entry[i].file_size;
    const uint64_t now = (uint64_t)time(NULL);
    while (total > kc->budget_bytes && kc->len > 0) {
        int victim = -1;
        bool victim_idle = false;
        double victim_score = 0;
        for (int i = 0; i < kc->len; i++) {
            const kv_entry *e = &kc->entry[i];
            if (e->file_size > kc->budget_bytes) {
                victim = i;
                break;
            }
            /* Give the new checkpoint a chance even if every other entry has hits. */
            if (saved_sha && !strcmp(e->sha, saved_sha)) continue;
            const bool idle = now > e->last_used + KV_CACHE_IDLE_SECONDS;
            double score = kv_entry_eviction_score(e);
            if (victim < 0 || (idle && !victim_idle) || (idle == victim_idle &&
                (score < victim_score ||
                 (score == victim_score && e->last_used < kc->entry[victim].last_used))))
            {
                victim = i;
                victim_idle = idle;
                victim_score = score;
            }
        }
        if (victim < 0) break;
        kv_entry e = kc->entry[victim];
        if (unlink(e.path) == 0) {
            server_log(Q36_LOG_KVCACHE,
                       "q36-server: kv cache evicted tokens=%u hits=%u size=%.2f MiB",
                       e.tokens, e.hits, (double)e.file_size / (1024.0 * 1024.0));
            if (total >= e.file_size) total -= e.file_size;
            else total = 0;
        } else {
            total = 0;
        }
        kv_entry_free(&e);
        memmove(kc->entry + victim, kc->entry + victim + 1,
                (size_t)(kc->len - victim - 1) * sizeof(kc->entry[0]));
        kc->len--;
    }
}

static bool kv_cache_open(kv_disk_cache *kc, const char *dir, uint64_t budget_mb,
                          bool reject_different_quant, kv_cache_options opt) {
    memset(kc, 0, sizeof(*kc));
    if (!dir) return false;
    if (!mkdir_p(dir)) {
        server_log(Q36_LOG_DEFAULT, "q36-server: failed to create KV cache directory %s: %s", dir, strerror(errno));
        return false;
    }
    kc->enabled = true;
    kc->dir = xstrdup(dir);
    if (budget_mb == 0) budget_mb = KV_CACHE_DEFAULT_MB;
    kc->budget_bytes = budget_mb * 1024ull * 1024ull;
    kc->reject_different_quant = reject_different_quant;
    kc->opt = opt;
    kv_cache_evict(kc, NULL);
    server_log(Q36_LOG_KVCACHE,
               "q36-server: KV disk cache %s (budget=%llu MiB, cross-quant=%s, min=%d, cold_max=%d, continued=%d, trim=%d, align=%d)",
               kc->dir,
               (unsigned long long)(kc->budget_bytes / (1024ull * 1024ull)),
               reject_different_quant ? "reject" : "accept",
               kc->opt.min_tokens,
               kc->opt.cold_max_tokens,
               kc->opt.continued_interval_tokens,
               kc->opt.boundary_trim_tokens,
               kc->opt.boundary_align_tokens);
    return true;
}

static void kv_cache_close(kv_disk_cache *kc) {
    kv_cache_clear(kc);
    free(kc->dir);
    memset(kc, 0, sizeof(*kc));
}

static char *render_tokens_text(q36_engine *engine, const q36_tokens *tokens, size_t *out_len) {
    buf b = {0};
    for (int i = 0; i < tokens->len; i++) {
        size_t len = 0;
        char *piece = q36_token_text(engine, tokens->v[i], &len);
        buf_append(&b, piece, len);
        free(piece);
    }
    if (out_len) *out_len = b.len;
    return buf_take(&b);
}

static bool byte_prefix_match(const char *text, size_t text_len,
                              const char *prefix, size_t prefix_len) {
    return prefix_len <= text_len &&
           (prefix_len == 0 || memcmp(text, prefix, prefix_len) == 0);
}

static void tokens_copy_prefix(q36_tokens *dst, const q36_tokens *src, int n) {
    dst->len = 0;
    if (n > src->len) n = src->len;
    for (int i = 0; i < n; i++) q36_tokens_push(dst, src->v[i]);
}

static void tokens_append(q36_tokens *dst, const q36_tokens *src) {
    if (!dst || !src) return;
    for (int i = 0; i < src->len; i++) q36_tokens_push(dst, src->v[i]);
}

/* Continue `exact_prefix` with the last `strlen(suffix_text)` bytes of the
 * request, whose own tokens are `prompt`. A user may write </tool_call> or
 * <|im_end|> as plain text, and only those tokens still tell it apart from the
 * real marker, so take them from the end of the prompt. Bytes that share a
 * token with the prefix are ordinary text. */
static void build_prompt_from_exact_prefix_and_text_suffix(
        q36_engine *engine,
        const q36_tokens *exact_prefix,
        const q36_tokens *prompt,
        const char *suffix_text,
        q36_tokens *out)
{
    q36_tokens_copy(out, exact_prefix);

    if (!suffix_text) suffix_text = "";
    size_t left = strlen(suffix_text);
    int first = prompt->len;
    bool merged = false;
    while (left > 0 && first > 0) {
        size_t len = 0;
        char *piece = q36_token_text(engine, prompt->v[first - 1], &len);
        bool same = len <= left && !memcmp(suffix_text + left - len, piece, len);
        merged = len > left && !memcmp(suffix_text, piece + len - left, left);
        free(piece);
        if (!same) break;
        left -= len;
        first--;
    }
    if (left > 0) {
        char *head = xstrndup(suffix_text, left);
        if (merged) q36_tokenize_text(engine, head, out);
        else q36_tokenize_rendered_chat(engine, head, out);
        free(head);
    }
    q36_tokens suffix = {.v = prompt->v + first, .len = prompt->len - first};
    tokens_append(out, &suffix);
}

static int kv_cache_store_len(const kv_disk_cache *kc, int tokens) {
    const int trim = kc->opt.boundary_trim_tokens;
    const int align = kc->opt.boundary_align_tokens;
    if (tokens > kc->opt.min_tokens + trim) {
        int stable = tokens - trim;
        if (align > 0) stable -= stable % align;
        if (stable >= kc->opt.min_tokens) return stable;
    }
    return tokens;
}

static int kv_cache_continued_step(const kv_disk_cache *kc) {
    if (!kc->enabled || kc->opt.continued_interval_tokens <= 0) return 0;
    int step = kc->opt.continued_interval_tokens;
    const int align = kc->opt.boundary_align_tokens;
    if (align > 0) {
        step = ((step + align - 1) / align) * align;
        if (step <= 0) step = align;
    }
    return step;
}

static int kv_cache_continued_store_target_for(const kv_disk_cache *kc,
                                               int last_store_tokens,
                                               int live_tokens) {
    const int step = kv_cache_continued_step(kc);
    if (step <= 0) return 0;
    if (live_tokens < kc->opt.min_tokens) return 0;

    /* Continued checkpoints cannot roll the live graph backward.  Save only
     * at absolute aligned frontiers, not relative to the last cold/evict file.
     * Otherwise an early cold checkpoint can shift the whole schedule and leave
     * long generations with no recent durable restart point. */
    if (live_tokens % step != 0) return 0;
    if (live_tokens <= last_store_tokens) return 0;
    return live_tokens;
}

#ifdef Q36_SERVER_TEST
static int kv_cache_continued_store_target(const kv_disk_cache *kc,
                                           int live_tokens) {
    return kv_cache_continued_store_target_for(
            kc, kc ? kc->continued_last_store_tokens : 0, live_tokens);
}
#endif

/* A same-text-prefix file can be reused by a larger context, but not by a
 * smaller one: the payload was validated against the context capacity recorded
 * in the file.  If the existing file cannot be used by this server, replace it
 * so this context can still populate its own cache. */
static bool kv_cache_file_text_matches(const char *path, const char sha[41],
                                       const char *text, size_t text_len) {
    if (text_len > UINT32_MAX) return false;
    FILE *fp = fopen(path, "rb");
    if (!fp) return false;

    kv_entry hdr = {0};
    uint32_t text_bytes = 0;
    bool ok = kv_read_header(fp, &hdr, &text_bytes) &&
              text_bytes == (uint32_t)text_len;
    char *stored = NULL;
    if (ok) {
        stored = xmalloc((size_t)text_bytes + 1);
        ok = fread(stored, 1, text_bytes, fp) == text_bytes;
    }
    fclose(fp);
    if (!ok) {
        free(stored);
        return false;
    }

    char stored_sha[41];
    sha1_bytes_hex(stored, text_bytes, stored_sha);
    ok = !strcmp(stored_sha, sha) &&
         (text_len == 0 || memcmp(stored, text, text_len) == 0);
    free(stored);
    return ok;
}

static bool kv_cache_existing_compatible(kv_disk_cache *kc, const char *path,
                                         const char sha[41],
                                         const char *text, size_t text_len,
                                         int quant_bits, int ctx_size, uint64_t payload_bytes) {
    if (access(path, F_OK) != 0) return false;
    kv_entry e = {0};
    if (!kv_read_entry_file(path, sha, &e)) return false;
    bool compatible = (!kc->reject_different_quant || e.quant_bits == (uint8_t)quant_bits) &&
                      e.ctx_size <= (uint32_t)ctx_size &&
                      e.payload_bytes == payload_bytes &&
                      kv_cache_file_text_matches(path, sha, text, text_len);
    kv_entry_free(&e);
    if (!compatible) {
        if (unlink(path) == 0) {
            server_log(Q36_LOG_KVCACHE, "q36-server: kv cache replaced incompatible file %s", path);
        }
        return false;
    }
    return true;
}

static void kv_cache_rewrite_tool_map(server *s, const char *path, const char *text) {
    if (!s || !path || !text || tool_memory_count_qwen_tool_in_text(s, text) == 0) return;
    FILE *fp = fopen(path, "r+b");
    if (!fp) return;
    kv_entry hdr = {0};
    uint32_t text_bytes = 0;
    bool ok = kv_read_header(fp, &hdr, &text_bytes);
    uint64_t end = KV_CACHE_FIXED_HEADER + 4ull + (uint64_t)text_bytes + hdr.payload_bytes;
    if (ok && end <= (uint64_t)INT64_MAX &&
        fseeko(fp, (off_t)end, SEEK_SET) == 0 &&
        ftruncate(fileno(fp), (off_t)end) == 0)
    {
        uint64_t ignored = 0;
        ok = kv_tool_map_write(s, fp, text, &ignored) && fflush(fp) == 0;
        if (ok && ignored > 0) {
            uint8_t h[KV_CACHE_FIXED_HEADER];
            uint64_t now = (uint64_t)time(NULL);
            kv_fill_header(h, hdr.quant_bits, hdr.reason,
                           (uint8_t)(hdr.ext_flags | KV_EXT_TOOL_MAP),
                           hdr.tokens, hdr.hits, hdr.ctx_size,
                           hdr.created_at, now, hdr.payload_bytes);
            ok = fseeko(fp, 0, SEEK_SET) == 0 &&
                 fwrite(h, 1, sizeof(h), fp) == sizeof(h) &&
                 fflush(fp) == 0;
        }
    }
    fclose(fp);
    (void)ok;
}

static bool kv_cache_store_live_prefix(server *s, server_slot *slot,
                                       const q36_tokens *tokens,
                                       int store_len, const char *reason) {
    kv_disk_cache *kc = &s->kv;
    if (!kc->enabled || slot->partial_prefill || q36_session_has_vision_state(slot->session)) return false;
    if (!tokens || store_len < kc->opt.min_tokens) return false;
    const int original_len = tokens->len;

    q36_tokens store_tokens = {0};
    tokens_copy_prefix(&store_tokens, tokens, store_len);

    const int quant_bits = q36_engine_routed_quant_bits(s->engine);
    if (!kv_quant_bits_valid(quant_bits)) {
        q36_tokens_free(&store_tokens);
        return false;
    }
    char err[160] = {0};
    /* Disk cache persistence must observe the graph exactly as-is.  If callers
     * want a shorter prefix, they first prefill to that prefix and only then call
     * this function.  This keeps cache population from doing hidden inference. */
    const q36_tokens *live_tokens = q36_session_tokens(slot->session);
    if (!live_tokens ||
        live_tokens->len != store_tokens.len ||
        !q36_tokens_starts_with(live_tokens, &store_tokens))
    {
        server_log(Q36_LOG_KVCACHE,
                   "q36-server: kv cache skipped tokens=%d reason=%s because live checkpoint is at %d",
                   store_tokens.len,
                   reason,
                   live_tokens ? live_tokens->len : -1);
        q36_tokens_free(&store_tokens);
        return false;
    }

    uint64_t payload_bytes = q36_session_payload_bytes(slot->session);
    if (payload_bytes == 0) {
        q36_tokens_free(&store_tokens);
        return false;
    }

    size_t text_len = 0;
    char *text = render_tokens_text(s->engine, &store_tokens, &text_len);
    if (text_len > UINT32_MAX) {
        server_log(Q36_LOG_KVCACHE, "q36-server: kv cache skipped tokens=%d because rendered text is too large", store_tokens.len);
        free(text);
        q36_tokens_free(&store_tokens);
        return false;
    }

    char sha[41];
    sha1_bytes_hex(text, text_len, sha);
    char *path = kv_path_for_sha(kc, sha);

    if (kv_cache_existing_compatible(kc, path, sha, text, text_len,
                                     quant_bits, q36_session_ctx(slot->session), payload_bytes)) {
        kv_cache_rewrite_tool_map(s, path, text);
        free(text);
        free(path);
        q36_tokens_free(&store_tokens);
        return true;
    }

    buf tmpb = {0};
    buf_printf(&tmpb, "%s.tmp.%ld", path, (long)getpid());
    char *tmp = buf_take(&tmpb);
    const double save_t0 = now_sec();
    FILE *fp = fopen(tmp, "wb");
    if (!fp) {
        server_log(Q36_LOG_KVCACHE, "q36-server: kv cache failed to create %s: %s save=%.1f ms",
                   tmp, strerror(errno), (now_sec() - save_t0) * 1000.0);
        free(tmp);
        free(text);
        free(path);
        q36_tokens_free(&store_tokens);
        return false;
    }

    const uint64_t now = (uint64_t)time(NULL);
    uint8_t h[KV_CACHE_FIXED_HEADER];
    uint8_t ext_flags = tool_memory_count_qwen_tool_in_text(s, text) > 0 ? KV_EXT_TOOL_MAP : 0;
    kv_fill_header(h, (uint8_t)quant_bits, kv_reason_code(reason), ext_flags,
                   (uint32_t)store_tokens.len, 0,
                   (uint32_t)q36_session_ctx(slot->session), now, now, payload_bytes);
    uint8_t tb[4];
    le_put32(tb, (uint32_t)text_len);
    uint64_t tool_map_bytes = 0;
    errno = 0;
    bool ok = fwrite(h, 1, sizeof(h), fp) == sizeof(h) &&
              fwrite(tb, 1, sizeof(tb), fp) == sizeof(tb) &&
              fwrite(text, 1, text_len, fp) == text_len &&
              q36_session_save_payload(slot->session, fp, err, sizeof(err)) == 0 &&
              kv_tool_map_write(s, fp, text, &tool_map_bytes) &&
              fflush(fp) == 0;
    int saved_errno = errno;
    if (fclose(fp) != 0) {
        if (!saved_errno) saved_errno = errno;
        ok = false;
    }
    if (ok && rename(tmp, path) != 0) {
        saved_errno = errno;
        ok = false;
    }
    const double save_ms = (now_sec() - save_t0) * 1000.0;
    if (!ok) {
        server_log(Q36_LOG_KVCACHE, "q36-server: kv cache store failed (%s): %s save=%.1f ms",
                   reason,
                   saved_errno ? strerror(saved_errno) : (err[0] ? err : "unknown error"),
                   save_ms);
        unlink(tmp);
    } else {
        server_log(Q36_LOG_KVCACHE,
                   "q36-server: kv cache stored tokens=%d trimmed=%d reason=%s size=%.2f MiB save=%.1f ms",
                   store_tokens.len,
                   original_len - store_tokens.len,
                   reason,
                   (double)(KV_CACHE_FIXED_HEADER + 4ull + text_len + payload_bytes + tool_map_bytes) / (1024.0 * 1024.0),
                   save_ms);
        kv_cache_evict(kc, sha);
    }
    free(tmp);
    free(text);
    free(path);
    q36_tokens_free(&store_tokens);
    return ok;
}

static void kv_cache_store_current(server *s, server_slot *slot,
                                   const char *reason) {
    const q36_tokens *tokens = q36_session_tokens(slot->session);
    if (tokens) kv_cache_store_live_prefix(s, slot, tokens, tokens->len, reason);
}

static void kv_cache_note_store(server_slot *slot, int tokens) {
    if (tokens > slot->continued_last_store_tokens) {
        slot->continued_last_store_tokens = tokens;
    }
}

static void kv_cache_maybe_store_continued(server *s, server_slot *slot) {
    kv_disk_cache *kc = &s->kv;
    /* This runs before every generated token. The slot's worker owns its token
     * list, so wait for the other slots only when a checkpoint is due. */
    const q36_tokens *tokens = q36_session_tokens(slot->session);
    if (!tokens || !kv_cache_continued_store_target_for(
            kc, slot->continued_last_store_tokens, tokens->len)) return;
    server_inference_lock(s);
    pthread_mutex_lock(&s->kv_mu);
    const int target = kv_cache_continued_store_target_for(
            kc, slot->continued_last_store_tokens, tokens->len);
    if (kv_cache_store_live_prefix(s, slot, tokens, target, "continued")) {
        kv_cache_note_store(slot, target);
    }
    pthread_mutex_unlock(&s->kv_mu);
    pthread_mutex_unlock(&s->inference_mu);
}

static int kv_cache_find_text_prefix(kv_disk_cache *kc, const char *prompt_text,
                                     int quant_bits, int ctx_size) {
    if (!prompt_text) return -1;
    const size_t prompt_bytes = strlen(prompt_text);
    kv_cache_refresh(kc);
    int best = -1;
    for (int i = 0; i < kc->len; i++) {
        kv_entry *e = &kc->entry[i];
        if (e->text_bytes > prompt_bytes || e->text_bytes > SIZE_MAX) continue;
        if ((int)e->tokens < kc->opt.min_tokens) continue;
        if ((uint32_t)ctx_size < e->ctx_size) continue;
        if (kc->reject_different_quant && e->quant_bits != (uint8_t)quant_bits) continue;
        if (best >= 0) {
            kv_entry *b = &kc->entry[best];
            if (e->text_bytes < b->text_bytes) continue;
            if (e->text_bytes == b->text_bytes && e->tokens <= b->tokens) continue;
        }
        char sha[41];
        sha1_bytes_hex(prompt_text, (size_t)e->text_bytes, sha);
        if (!strcmp(sha, e->sha)) best = i;
    }
    return best;
}

static int kv_cache_try_load_text(server *s, server_slot *slot,
                                  const char *prompt_text,
                                  const q36_tokens *prompt, int live_prefix,
                                  q36_tokens *effective_prompt,
                                  char **loaded_path_out, bool *replay_out) {
    if (loaded_path_out) *loaded_path_out = NULL;
    *replay_out = false;
    if (effective_prompt) effective_prompt->len = 0;
    kv_disk_cache *kc = &s->kv;
    if (!kc->enabled || !prompt_text) return 0;
    const int quant_bits = q36_engine_routed_quant_bits(s->engine);
    if (!kv_quant_bits_valid(quant_bits)) return 0;
    const size_t prompt_bytes = strlen(prompt_text);
    int idx = kv_cache_find_text_prefix(kc, prompt_text, quant_bits,
                                        q36_session_ctx(slot->session));
    if (idx < 0 || kc->entry[idx].tokens <= (unsigned)live_prefix) return 0;

    kv_entry e = kc->entry[idx];
    char *path = xstrdup(e.path);
    const double load_t0 = now_sec();
    FILE *fp = fopen(path, "rb");
    if (!fp) {
        free(path);
        return 0;
    }
    uint32_t text_bytes = 0;
    kv_entry hdr = {0};
    const char *fail_reason = "invalid header";
    bool header_ok = kv_read_header(fp, &hdr, &text_bytes);
    char *cached_text = NULL;
    if (header_ok) {
        if ((uint64_t)text_bytes > prompt_bytes) {
            header_ok = false;
            fail_reason = "cached text is longer than prompt";
        } else {
            cached_text = xmalloc((size_t)text_bytes + 1);
            if (fread(cached_text, 1, text_bytes, fp) != text_bytes) {
                header_ok = false;
                fail_reason = "truncated cached text";
            } else {
                cached_text[text_bytes] = '\0';
                char text_sha[41];
                sha1_bytes_hex(cached_text, text_bytes, text_sha);
                if (strcmp(text_sha, e.sha)) {
                    header_ok = false;
                    fail_reason = "cached text hash mismatch";
                } else if (!byte_prefix_match(prompt_text, prompt_bytes,
                                              cached_text, text_bytes)) {
                    header_ok = false;
                    fail_reason = "cached text prefix mismatch";
                }
            }
        }
    }
    char err[160] = {0};
    int loaded = 0;
    /* This function holds the inference lock. A token-only checkpoint needs a
     * full prefill, so hand its exact tokens to the caller's normal prefill,
     * which reports progress, yields to other slots and can be resumed. */
    q36_tokens saved = {0};
    int replay = header_ok ? q36_session_payload_replay_tokens(slot->session, fp, hdr.payload_bytes,
                                                               &saved, err, sizeof(err)) : 0;
    if (replay > 0 && saved.len != (int)hdr.tokens) {
        snprintf(err, sizeof(err), "checkpoint token count mismatch");
        replay = -1;
    }
    if (replay > 0) {
        loaded = saved.len;
        *replay_out = true;
        if (effective_prompt)
            build_prompt_from_exact_prefix_and_text_suffix(
                s->engine, &saved, prompt, prompt_text + text_bytes, effective_prompt);
        if (hdr.ext_flags & KV_EXT_TOOL_MAP) kv_tool_map_load_from_pos(s, fp, NULL);
    } else if (header_ok && replay == 0 &&
               q36_session_load_payload(slot->session, fp, hdr.payload_bytes, err, sizeof(err)) == 0) {
        const q36_tokens *loaded_tokens = q36_session_tokens(slot->session);
        if (loaded_tokens && loaded_tokens->len == (int)hdr.tokens) {
            loaded = (int)hdr.tokens;
            if (effective_prompt) {
                /* The cache lookup was by bytes, but the graph state is still
                 * the exact token history stored in the payload.  Build the
                 * prompt we give q36_session_sync() from that exact history and
                 * add only the text suffix after the byte prefix. */
                build_prompt_from_exact_prefix_and_text_suffix(
                    s->engine, loaded_tokens, prompt, prompt_text + text_bytes,
                    effective_prompt);
            }
            if (hdr.ext_flags & KV_EXT_TOOL_MAP) kv_tool_map_load_from_pos(s, fp, NULL);
        } else {
            q36_session_invalidate(slot->session);
            unlink(path);
            server_log(Q36_LOG_KVCACHE, "q36-server: kv cache discarded corrupt text-prefix payload %s", path);
        }
    } else {
        if (header_ok && replay == 0) q36_session_invalidate(slot->session);
        server_log(Q36_LOG_KVCACHE,
                   "q36-server: kv cache load failed %s: %s load=%.1f ms",
                   path,
                   header_ok ? err : fail_reason,
                   (now_sec() - load_t0) * 1000.0);
    }
    fclose(fp);
    q36_tokens_free(&saved);

    if (loaded > 0) {
        const double load_ms = (now_sec() - load_t0) * 1000.0;
        if (loaded_path_out) *loaded_path_out = xstrdup(path);
        slot->continued_last_store_tokens = loaded;
        kv_cache_touch_file(path, hdr.hits + 1);
        server_log(Q36_LOG_KVCACHE,
                   "q36-server: kv cache hit text tokens=%d text=%u quant=%u load=%.1f ms%s file=%s",
                   loaded, text_bytes, hdr.quant_bits, load_ms,
                   replay > 0 ? " state=none (prefill follows)" : "", path);
    }
    free(cached_text);
    free(path);
    return loaded;
}

/* Clients echo the visible answer after a tool result. Qwen's recurrent
 * state also contains the empty thinking block used to start that answer.
 * Match at rendered assistant boundaries only, never inside message text. */
static size_t qwen_reply_prefix(const request *r, const char *live, size_t len) {
    const size_t tag = sizeof(qwen_empty_think) - 1;
    const char end[] = "<|im_end|>\n";
    size_t pos = 0, used = 0;
    for (int i = 0; i < r->qwen_turn_count; i++) {
        const qwen_turn *t = &r->qwen_turns[i];
        size_t n = t->start - pos;
        if (!byte_prefix_match(live + used, len - used, r->prompt_text + pos, n)) return 0;
        used += n;
        if (t->allow_empty_think &&
            byte_prefix_match(live + used, len - used, qwen_empty_think, tag))
            used += tag;

        n = t->end - t->start;
        if (!byte_prefix_match(live + used, len - used, r->prompt_text + t->start, n)) return 0;
        used += n;
        pos = t->end;
        /* A sampled stop is absent from KV. A tool checkpoint can include it. */
        if (used == len) return pos;
        if (len - used == sizeof(end) - 1 && !memcmp(live + used, end, sizeof(end) - 1))
            return pos + sizeof(end) - 1;
    }
    return 0;
}

static int live_text_prefix_prompt(server *s, server_slot *slot,
                                   request *req,
                                   q36_tokens *effective_prompt) {
    if (!s || !req || !req->prompt_text || !effective_prompt) return 0;
    const q36_tokens *live_tokens = q36_session_tokens(slot->session);
    if (!live_tokens || live_tokens->len <= 0) return 0;

    size_t live_text_len = 0;
    char *live_text = render_tokens_text(s->engine, live_tokens, &live_text_len);
    const size_t prompt_text_len = strlen(req->prompt_text);
    size_t matched = live_text_len;
    if (!byte_prefix_match(req->prompt_text, prompt_text_len, live_text, live_text_len)) {
        matched = qwen_reply_prefix(req, live_text, live_text_len);
        if (!matched) {
            free(live_text);
            return 0;
        }
    }

    /* This is the core text-prefix case.  The live graph is authoritative, so
     * keep its sampled tokenization and add only the request bytes that come
     * after it.  Full prompt BPE may have merged across this byte boundary, so
     * the helper tokenizes the rest of such a token on its own. */
    build_prompt_from_exact_prefix_and_text_suffix(
        s->engine, live_tokens, &req->prompt, req->prompt_text + matched,
        effective_prompt);
    if (matched != live_text_len) {
        int room = q36_session_ctx(slot->session) - effective_prompt->len;
        if (room <= 0 || (room < req->max_tokens && effective_prompt->len > req->prompt.len)) {
            q36_tokens_free(effective_prompt);
            free(live_text);
            return 0;
        }
        /* Subsequent tool checkpoints must extend the same bytes. */
        size_t tail = prompt_text_len - matched + 1;
        live_text = xrealloc(live_text, live_text_len + tail);
        memcpy(live_text + live_text_len, req->prompt_text + matched, tail);
        free(req->prompt_text);
        req->prompt_text = live_text;
    } else free(live_text);
    return live_tokens->len;
}

static bool server_kv_store_live_prefix(server *s, server_slot *slot,
                                        const q36_tokens *tokens,
                                        int store_len, const char *reason) {
    server_inference_lock(s);
    pthread_mutex_lock(&s->kv_mu);
    bool ok = kv_cache_store_live_prefix(s, slot, tokens, store_len, reason);
    pthread_mutex_unlock(&s->kv_mu);
    pthread_mutex_unlock(&s->inference_mu);
    return ok;
}

static void server_kv_store_current(server *s, server_slot *slot,
                                    const char *reason) {
    server_inference_lock(s);
    pthread_mutex_lock(&s->kv_mu);
    kv_cache_store_current(s, slot, reason);
    pthread_mutex_unlock(&s->kv_mu);
    pthread_mutex_unlock(&s->inference_mu);
}

static int server_kv_try_load(server *s, server_slot *slot,
                              const request *req, int live_prefix,
                              q36_tokens *effective_prompt,
                              char **loaded_path_out, bool *replay) {
    server_inference_lock(s);
    pthread_mutex_lock(&s->kv_mu);
    int loaded = kv_cache_try_load_text(s, slot, req->prompt_text, &req->prompt, live_prefix,
                                        effective_prompt, loaded_path_out, replay);
    pthread_mutex_unlock(&s->kv_mu);
    pthread_mutex_unlock(&s->inference_mu);
    return loaded;
}

/* =========================================================================
 * Trace Diagnostics.
 * =========================================================================
 *
 * The human transcript is not enough to debug prompt-cache misses.  The model
 * may generate text that is semantically accepted as a tool call, while the
 * next OpenAI request re-renders a slightly different canonical QWEN_TOOL block.
 * That creates a token mismatch even if the conversation "looks" continuous.
 *
 * When --trace is enabled we therefore record the exact cache decision and a
 * small token window around the first mismatch between the live KV checkpoint
 * and the incoming prompt.  Normal server logs stay compact; trace files get
 * enough data to diagnose tokenizer-boundary and canonicalization problems.
 */

#define TRACE_CACHE_BEFORE 8
#define TRACE_CACHE_AFTER  8
#define TRACE_CACHE_WINDOW (TRACE_CACHE_BEFORE + 1 + TRACE_CACHE_AFTER)

typedef struct {
    bool valid;
    q36_prefix_match match;
    int old_pos;
    int prompt_len;
    int start;
    int count;
    int live_id[TRACE_CACHE_WINDOW];
    int prompt_id[TRACE_CACHE_WINDOW];
} trace_cache_diag;

static void trace_cache_capture(
        trace_cache_diag *d,
        const q36_tokens *live,
        const q36_tokens *prompt,
        int old_pos,
        q36_prefix_match match)
{
    int common = match.common;
    memset(d, 0, sizeof(*d));
    d->valid = true;
    d->match = match;
    d->old_pos = old_pos;
    d->prompt_len = prompt ? prompt->len : 0;

    const int live_len = live ? live->len : 0;
    const int prompt_len = prompt ? prompt->len : 0;
    int max_len = live_len > prompt_len ? live_len : prompt_len;
    int start = common - TRACE_CACHE_BEFORE;
    if (start < 0) start = 0;
    int end = common + TRACE_CACHE_AFTER + 1;
    if (end > max_len) end = max_len;
    if (end < start) end = start;

    d->start = start;
    d->count = end - start;
    if (d->count > TRACE_CACHE_WINDOW) d->count = TRACE_CACHE_WINDOW;
    for (int i = 0; i < d->count; i++) {
        int pos = start + i;
        d->live_id[i] = live && pos < live->len ? live->v[pos] : -1;
        d->prompt_id[i] = prompt && pos < prompt->len ? prompt->v[pos] : -1;
    }
}

static void trace_write_escaped_bytes(FILE *fp, const char *p, size_t len) {
    static const char hex[] = "0123456789abcdef";
    fputc('"', fp);
    for (size_t i = 0; i < len; i++) {
        unsigned char c = (unsigned char)p[i];
        if (c == '"' || c == '\\') {
            fputc('\\', fp);
            fputc((char)c, fp);
        } else if (c == '\n') {
            fputs("\\n", fp);
        } else if (c == '\r') {
            fputs("\\r", fp);
        } else if (c == '\t') {
            fputs("\\t", fp);
        } else if (c < 0x20 || c == 0x7f) {
            fputs("\\x", fp);
            fputc(hex[c >> 4], fp);
            fputc(hex[c & 15], fp);
        } else {
            fputc((char)c, fp);
        }
    }
    fputc('"', fp);
}

static void trace_write_token(FILE *fp, q36_engine *engine, int token) {
    if (token < 0) {
        fputs("- <none>", fp);
        return;
    }
    size_t len = 0;
    char *piece = q36_token_text(engine, token, &len);
    fprintf(fp, "%d ", token);
    trace_write_escaped_bytes(fp, piece, len);
    free(piece);
}

static void trace_write_cache_diag(
        server *s,
        const trace_cache_diag *d,
        const tool_replay_stats *tool_replay,
        int cached,
        const char *cache_source,
        int disk_cached,
        const char *disk_path)
{
    fprintf(s->trace,
            "\n--- cache decision ---\n"
            "live_tokens_before: %d\n"
            "prompt_tokens: %d\n"
            "live_prompt_common: %d\n"
            "memory_token_reusable: %d\n"
            "memory_miss_reason: %s\n"
            "memory_reusable_tokens: %d\n"
            "memory_window: %s\n"
            "tool_replay: mem=%d disk=%d canonical=%d missing_ids=%d\n"
            "cache_source: %s\n"
            "cached_tokens: %d\n"
            "disk_cached_tokens: %d\n",
            d && d->valid ? d->old_pos : 0,
            d && d->valid ? d->prompt_len : 0,
            d && d->valid ? d->match.common : 0,
            d && d->valid && d->old_pos > 0 && d->match.reusable == d->old_pos,
            d && d->valid ? d->match.reason : "unknown",
            d && d->valid ? d->match.reusable : 0,
            d && d->valid ? d->match.window : "none",
            tool_replay ? tool_replay->mem : 0,
            tool_replay ? tool_replay->disk : 0,
            tool_replay ? tool_replay->canonical : 0,
            tool_replay ? tool_replay->missing_ids : 0,
            cache_source ? cache_source : "none",
            cached,
            disk_cached);
    if (disk_path && disk_path[0]) fprintf(s->trace, "disk_cache_file: %s\n", disk_path);

    if (!d || !d->valid || d->old_pos == 0 ||
        (d->match.common == d->old_pos && d->prompt_len >= d->old_pos))
    {
        return;
    }

    fprintf(s->trace,
            "\nfirst_mismatch_token: %d\n"
            "token_window: [%d..%d)\n",
            d->match.common,
            d->start,
            d->start + d->count);
    for (int i = 0; i < d->count; i++) {
        int pos = d->start + i;
        int live = d->live_id[i];
        int prompt = d->prompt_id[i];
        const char *mark;
        if (live < 0) mark = "prompt-only";
        else if (prompt < 0) mark = "live-only";
        else mark = live == prompt ? "==" : "!=";

        fprintf(s->trace, "%7d %-11s live ", pos, mark);
        trace_write_token(s->trace, s->engine, live);
        fputs(" | prompt ", s->trace);
        trace_write_token(s->trace, s->engine, prompt);
        fputc('\n', s->trace);
    }
}

static void trace_time(FILE *fp) {
    time_t now = time(NULL);
    struct tm tm;
    localtime_r(&now, &tm);
    char buf[32];
    strftime(buf, sizeof(buf), "%Y-%m-%d %H:%M:%S", &tm);
    fputs(buf, fp);
}

static uint64_t trace_begin(
        server *s,
        const job *j,
        int cached,
        int effective_prompt_tokens,
        const trace_cache_diag *cache_diag,
        const char *cache_source,
        int disk_cached,
        const char *disk_path) {
    if (!s->trace) return 0;

    pthread_mutex_lock(&s->trace_mu);
    uint64_t id = ++s->trace_seq;
    fprintf(s->trace, "\n===== request %llu ", (unsigned long long)id);
    trace_time(s->trace);
    fprintf(s->trace,
            " =====\nkind: %s\nmodel: %s\nstream: %d\ntools: %d\nthink_mode: %s\nthinking_budget: %d\npreserve_thinking: %d\nprompt_tokens: %d\neffective_prompt_tokens: %d\ncached_tokens: %d\nmax_tokens: %d\ntemperature: %.3f\ntop_k: %d\ntop_p: %.3f\nmin_p: %.3f\npresence_penalty: %.3f\nfrequency_penalty: %.3f\nseed: %llu\n",
            j->req.kind == REQ_CHAT ? "chat" : "completion",
            j->req.model ? j->req.model : "",
            j->req.stream ? 1 : 0,
            j->req.has_tools ? 1 : 0,
            q36_think_mode_name(j->req.think_mode),
            j->req.thinking_budget,
            j->req.preserve_thinking ? 1 : 0,
            j->req.prompt.len,
            effective_prompt_tokens,
            cached,
            j->req.max_tokens,
            j->req.sampling.temperature,
            j->req.sampling.top_k,
            j->req.sampling.top_p,
            j->req.sampling.min_p,
            j->req.sampling.presence_penalty,
            j->req.frequency_penalty,
            (unsigned long long)j->req.seed);
    fprintf(s->trace, "stream_include_usage: %d\n",
            j->req.stream_include_usage ? 1 : 0);
    trace_write_cache_diag(s, cache_diag, &j->req.tool_replay, cached,
                           cache_source, disk_cached, disk_path);
    if (j->req.raw_body) {
        fputs("\n--- raw request json ---\n", s->trace);
        fputs(j->req.raw_body, s->trace);
        if (!j->req.raw_body[0] || j->req.raw_body[strlen(j->req.raw_body) - 1] != '\n') {
            fputc('\n', s->trace);
        }
    }
    if (j->req.prompt_text) {
        fputs("\n--- rendered prompt ---\n", s->trace);
        fputs(j->req.prompt_text, s->trace);
        if (!j->req.prompt_text[0] || j->req.prompt_text[strlen(j->req.prompt_text) - 1] != '\n') {
            fputc('\n', s->trace);
        }
    }
    fputs("\n--- generated text ---\n", s->trace);
    fflush(s->trace);
    pthread_mutex_unlock(&s->trace_mu);
    return id;
}

static void trace_piece(server *s, uint64_t id, const char *piece, size_t len) {
    if (!s->trace || !id || !piece || !len) return;
    pthread_mutex_lock(&s->trace_mu);
    fwrite(piece, 1, len, s->trace);
    fflush(s->trace);
    pthread_mutex_unlock(&s->trace_mu);
}

static void trace_event(server *s, uint64_t id, const char *fmt, ...) {
    if (!s->trace || !id) return;
    pthread_mutex_lock(&s->trace_mu);
    fputs("\n\n--- trace: ", s->trace);
    va_list ap;
    va_start(ap, fmt);
    vfprintf(s->trace, fmt, ap);
    va_end(ap);
    fputs(" ---\n\n", s->trace);
    fflush(s->trace);
    pthread_mutex_unlock(&s->trace_mu);
}

static void trace_finish(
        server *s,
        uint64_t id,
        const request *r,
        const char *final_finish,
        int completion,
        bool saw_tool_start,
        bool saw_tool_end,
        const char *parsed_content,
        const char *parsed_reasoning,
        const tool_calls *parsed_calls,
        double elapsed) {
    if (!s->trace || !id) return;

    pthread_mutex_lock(&s->trace_mu);
    fprintf(s->trace,
            "\n\n--- parsed message ---\nfinish: %s\ngenerated_tokens: %d\nqwen_tool_start: %d\nqwen_tool_end: %d\nelapsed_sec: %.3f\n",
            final_finish,
            completion,
            saw_tool_start ? 1 : 0,
            saw_tool_end ? 1 : 0,
            elapsed);
    if (r->kind == REQ_CHAT) {
        if (parsed_reasoning && parsed_reasoning[0]) {
            fputs("\nreasoning:\n", s->trace);
            fputs(parsed_reasoning, s->trace);
            fputc('\n', s->trace);
        }
        if (parsed_content && parsed_content[0]) {
            fputs("\ncontent:\n", s->trace);
            fputs(parsed_content, s->trace);
            fputc('\n', s->trace);
        }
        for (int i = 0; i < parsed_calls->len; i++) {
            const tool_call *tc = &parsed_calls->v[i];
            fprintf(s->trace, "\ntool_call[%d]:\nid: %s\nname: %s\narguments:\n%s\n",
                    i,
                    tc->id ? tc->id : "",
                    tc->name ? tc->name : "",
                    tc->arguments ? tc->arguments : "");
        }
    }
    fprintf(s->trace, "\n===== end request %llu =====\n", (unsigned long long)id);
    fflush(s->trace);
    pthread_mutex_unlock(&s->trace_mu);
}

typedef struct {
    server *srv;
    server_slot *slot;
    req_kind kind;
    int prompt_tokens;
    int cached_tokens;
    char ctx[48];
    bool has_tools;
    double t0;
    double last_t;
    int last_current;
    bool seen;
    job *job;
} server_prefill_progress;

static void request_ctx_span(char *buf, size_t len, int cached, int prompt) {
    int suffix = prompt - cached;
    if (suffix < 0) suffix = 0;
    snprintf(buf, len, "%d..%d:%d", cached, prompt, suffix);
}

static void log_flags(char *buf, size_t len, bool tools, bool thinking,
                      bool qwen_tool_start, bool qwen_tool_end) {
    size_t used = 0;
    buf[0] = '\0';
#define ADD_FLAG(name) do { \
    int n = snprintf(buf + used, used < len ? len - used : 0, "%s%s", used ? " " : "", name); \
    if (n > 0) used += (size_t)n; \
} while (0)
    if (tools) ADD_FLAG("TOOLS");
    if (thinking) ADD_FLAG("THINKING");
    if (qwen_tool_start) ADD_FLAG("QWEN_TOOL_START");
    if (qwen_tool_end) ADD_FLAG("QWEN_TOOL_END");
#undef ADD_FLAG
}

static void log_decode_progress(req_kind kind, const char *ctx, int completion,
                                bool tools, bool thinking,
                                bool qwen_tool_start, bool qwen_tool_end,
                                double decode_t0,
                                double *last_t, int *last_completion) {
    const double now = now_sec();
    const double elapsed = now - decode_t0;
    const double interval_s = now - *last_t;
    const int interval_tokens = completion - *last_completion;
    const double chunk_tps = interval_s > 0.0 ? (double)interval_tokens / interval_s : 0.0;
    const double avg_tps = elapsed > 0.0 ? (double)completion / elapsed : 0.0;
    char flags[80];
    log_flags(flags, sizeof(flags), tools, thinking, qwen_tool_start, qwen_tool_end);
    server_log(Q36_LOG_GENERATION,
               "q36-server: %s ctx=%s gen=%d%s%s decoding chunk=%.2f t/s avg=%.2f t/s %.3fs",
               kind == REQ_CHAT ? "chat" : "completion",
               ctx,
               completion,
               flags[0] ? " " : "",
               flags,
               chunk_tps,
               avg_tps,
               elapsed);
    *last_t = now;
    *last_completion = completion;
}

typedef struct {
    bool inside;
    char tail[8]; /* Long enough for "</think>". */
    int tail_len;
} thinking_state;

static bool thinking_tail_ends_with(const thinking_state *st, const char *s) {
    int n = (int)strlen(s);
    return st->tail_len >= n && !memcmp(st->tail + st->tail_len - n, s, (size_t)n);
}

static void thinking_state_feed(thinking_state *st, const char *p, size_t len) {
    if (!st || !p) return;
    for (size_t i = 0; i < len; i++) {
        if (st->tail_len == (int)sizeof(st->tail)) {
            memmove(st->tail, st->tail + 1, sizeof(st->tail) - 1);
            st->tail_len--;
        }
        st->tail[st->tail_len++] = p[i];
        if (thinking_tail_ends_with(st, "<think>")) st->inside = true;
        else if (thinking_tail_ends_with(st, "</think>")) st->inside = false;
    }
}

static thinking_state thinking_state_from_prompt(const request *r) {
    thinking_state st = {0};
    if (r && r->prompt_text) {
        thinking_state_feed(&st, r->prompt_text, strlen(r->prompt_text));
    } else if (r && q36_think_mode_enabled(r->think_mode)) {
        st.inside = true;
    }
    return st;
}

static bool complete_tool_call_inside_thinking(const char *text, size_t len,
                                               size_t *scan_from) {
    if (!text || !scan_from) return false;
    if (*scan_from > len) *scan_from = len;
    const char *start = find_any_tool_start(text + *scan_from);
    if (!start) {
        const size_t hold = 80;
        *scan_from = len > hold ? len - hold : 0;
        return false;
    }
    *scan_from = (size_t)(start - text);
    return complete_tool_text(start);
}

/* The recovery scanner leaves its cursor at the start of an unfinished
 * tool call. Don't insert a closing token there or inside a split tag. */
static bool thinking_loop_boundary(const char *text, size_t len, bool tools, size_t scan_from) {
    if (tools && (raw_full_lit(text, len, scan_from, Q36_TOOL_CALLS_START) ||
                  raw_suffix_partial_lit(text, len, Q36_TOOL_CALLS_START, 1))) return false;
    return !raw_suffix_partial_lit(text, len, "<think>", 1) &&
           !raw_suffix_partial_lit(text, len, "</think>", 1);
}

static bool should_canonicalize_thinking_checkpoint(const request *r,
                                                    const thinking_state *thinking,
                                                    const char *finish) {
    if (!r || r->kind != REQ_CHAT) return false;
    if (!q36_think_mode_enabled(r->think_mode))
        return !finish || (!strcmp(finish, "stop") &&
                           (!thinking || !thinking->inside));
    if (r->has_tools) return false;
    if (r->prompt_preserves_reasoning) return false;
    if (finish && (!strcmp(finish, "error") || !strcmp(finish, "length"))) return false;
    if (thinking && thinking->inside) return false;
    return true;
}

static void log_tool_calls_summary(const char *ctx, const tool_calls *calls) {
    if (!calls || calls->len == 0) return;
    buf names = {0};
    for (int i = 0; i < calls->len; i++) {
        if (i) buf_putc(&names, ',');
        buf_puts(&names, calls->v[i].name ? calls->v[i].name : "?");
    }
    server_log(Q36_LOG_TOOL,
               "q36-server: tool calls ctx=%s n=%d names=[%s]",
               ctx,
               calls->len,
               names.ptr ? names.ptr : "");
    buf_free(&names);
}

static int server_next_prefill_slot_locked(const server *s) {
    if (!s || s->slot_count <= 0) return -1;
    for (int n = 1; n <= s->slot_count; n++) {
        int id = (s->last_prefill_slot + n) % s->slot_count;
        if (s->slots[id].prefill_waiting) return id;
    }
    return -1;
}

static bool server_prefill_enter(server *s, server_slot *slot) {
    if (!s || !slot) return false;
    if (!s->batched_mode) {
        pthread_mutex_lock(&s->inference_mu);
        return true;
    }
    pthread_mutex_lock(&s->model_mu);
    slot->prefill_waiting = true;
    pthread_cond_broadcast(&s->model_cv);
    while (!g_stop_requested &&
           (s->model_busy || s->decode_pending > 0 || s->inference_waiting > 0 ||
            server_next_prefill_slot_locked(s) != slot->id)) {
        pthread_cond_wait(&s->model_cv, &s->model_mu);
    }
    if (g_stop_requested) {
        slot->prefill_waiting = false;
        pthread_mutex_unlock(&s->model_mu);
        return false;
    }
    slot->prefill_waiting = false;
    s->last_prefill_slot = slot->id;
    s->model_busy = true;
    pthread_mutex_unlock(&s->model_mu);
    pthread_mutex_lock(&s->inference_mu);
    return true;
}

static void server_prefill_leave(server *s) {
    pthread_mutex_unlock(&s->inference_mu);
    if (!s->batched_mode) return;
    pthread_mutex_lock(&s->model_mu);
    s->model_busy = false;
    pthread_cond_broadcast(&s->model_cv);
    pthread_mutex_unlock(&s->model_mu);
}

static int server_prefill_quantum_default(bool generation_active) {
    int quantum = generation_active ? 128 : 2048;
    const char *env = getenv(generation_active
            ? "Q36_SERVER_MIXED_PREFILL_QUANTUM"
            : "Q36_SERVER_PREFILL_QUANTUM");
    if (env && env[0]) {
        char *end = NULL;
        long v = strtol(env, &end, 10);
        if (end != env && *end == '\0' && v > 0 && v <= INT_MAX) quantum = (int)v;
    }
    return quantum;
}

static int server_prefill_quantum_for(const server *s, bool generation_active) {
    if (generation_active && s && s->mixed_prefill_quantum > 0)
        return s->mixed_prefill_quantum;
    return server_prefill_quantum_default(generation_active);
}

static int server_prefill_quantum(server *s) {
    pthread_mutex_lock(&s->model_mu);
    bool generation_active = s->active_generations > 0;
    pthread_mutex_unlock(&s->model_mu);
    return server_prefill_quantum_for(s, generation_active);
}

static int server_session_sync(server *s, server_slot *slot,
                               const q36_tokens *prompt,
                               char *err, size_t errlen) {
    if (!s || !slot || !prompt) return 1;
    if (!s->batched_mode) {
        if (!server_prefill_enter(s, slot)) return Q36_SESSION_SYNC_INTERRUPTED;
        int rc = q36_session_sync(slot->session, prompt, err, errlen);
        server_prefill_leave(s);
        return rc;
    }

    server_inference_lock(s);
    int done = q36_session_reusable_prefix(slot->session, prompt);
    pthread_mutex_unlock(&s->inference_mu);
    bool called = false;
    while (!g_stop_requested && (!called || done < prompt->len)) {
        int target = done + server_prefill_quantum(s);
        if (target > prompt->len || target < done) target = prompt->len;
        q36_tokens prefix = *prompt;
        prefix.len = target;
        if (!server_prefill_enter(s, slot)) return Q36_SESSION_SYNC_INTERRUPTED;
        int rc = q36_session_sync(slot->session, &prefix, err, errlen);
        if (rc == 0) done = q36_session_pos(slot->session);
        server_prefill_leave(s);
        called = true;
        if (rc != 0) return rc;
        if (done >= prompt->len) return 0;
        if (done < target) {
            if (err && errlen) snprintf(err, errlen, "prefill made no progress");
            return 1;
        }
    }
    return g_stop_requested ? Q36_SESSION_SYNC_INTERRUPTED : 0;
}

/* Yield between text chunks, but never cut a visual token block in half. */
static int server_session_sync_multimodal(server *s, server_slot *slot,
                                          const q36_tokens *prompt,
                                          const q36_vision_span *images, size_t count,
                                          char *err, size_t errlen) {
    if (!count) return server_session_sync(s, slot, prompt, err, errlen);
    int done = q36_session_prefix(slot->session, prompt, images, count).reusable;
    bool called = false;
    while (!g_stop_requested && (!called || done < prompt->len)) {
        int quantum = s->batched_mode ? server_prefill_quantum(s) : prompt->len;
        int target = done > prompt->len - quantum ? prompt->len : done + quantum;
        for (size_t i = 0; i < count; i++) {
            int start = (int)images[i].token_start - 1;
            int end = (int)(images[i].token_start + images[i].embedding.token_count + 1);
            if (target > start && target < end) target = end;
        }
        size_t n = 0;
        while (n < count && (uint64_t)images[n].token_start +
               images[n].embedding.token_count < (uint64_t)target) n++;
        q36_tokens prefix = *prompt;
        prefix.len = target;
        if (!server_prefill_enter(s, slot)) return Q36_SESSION_SYNC_INTERRUPTED;
        int rc = n ? q36_session_sync_vision(slot->session, &prefix, images, n, err, errlen) :
                     q36_session_sync(slot->session, &prefix, err, errlen);
        if (!rc) done = q36_session_pos(slot->session);
        server_prefill_leave(s);
        called = true;
        if (rc) return rc;
        if (done < target) {
            if (err && errlen) snprintf(err, errlen, "multimodal prefill made no progress");
            return 1;
        }
    }
    return g_stop_requested ? Q36_SESSION_SYNC_INTERRUPTED : 0;
}

static void server_generation_enter(server *s) {
    if (!s || !s->batched_mode) return;
    pthread_mutex_lock(&s->model_mu);
    s->active_generations++;
    pthread_cond_broadcast(&s->model_cv);
    pthread_mutex_unlock(&s->model_mu);
}

static void server_generation_leave(server *s) {
    if (!s || !s->batched_mode) return;
    pthread_mutex_lock(&s->model_mu);
    if (s->active_generations > 0) s->active_generations--;
    pthread_cond_broadcast(&s->model_cv);
    pthread_mutex_unlock(&s->model_mu);
}

/* Evaluate token plus up to max-1 drafted tokens in batched mode. Returns the
 * number of tokens stored in out, or -1. The worker writes to the slot, not to
 * out: a shutdown can end this wait while the step still runs. */
static int server_eval_tokens(server *s, server_slot *slot, int token, int max,
                              bool tools, int *out, char *err, size_t errlen) {
    if (!s || !slot) return -1;
    if (!s->batched_mode) {
        server_inference_lock(s);
        int rc = q36_session_eval(slot->session, token, err, errlen);
        pthread_mutex_unlock(&s->inference_mu);
        out[0] = token;
        return rc ? -1 : 1;
    }
    pthread_mutex_lock(&s->model_mu);
    if (slot->decode_pending || slot->decode_in_flight) {
        pthread_mutex_unlock(&s->model_mu);
        if (err && errlen) snprintf(err, errlen, "session already has a decode in flight");
        return -1;
    }
    slot->decode_token = token;
    slot->decode_max = max;
    slot->decode_tools = tools;
    slot->decode_count = 0;
    slot->decode_rc = 1;
    slot->decode_err[0] = '\0';
    slot->decode_done = false;
    slot->decode_pending = true;
    s->decode_pending++;
    pthread_cond_broadcast(&s->model_cv);
    while (!slot->decode_done && !g_stop_requested) {
        pthread_cond_wait(&s->model_cv, &s->model_mu);
    }
    int rc = slot->decode_done ? slot->decode_rc : 1;
    if (rc != 0 && err && errlen) {
        snprintf(err, errlen, "%s",
                 slot->decode_err[0] ? slot->decode_err : "decode interrupted");
    }
    int count = rc == 0 ? slot->decode_count : -1;
    if (count > 0) memcpy(out, slot->decode_out, (size_t)count * sizeof(*out));
    slot->decode_done = false;
    pthread_mutex_unlock(&s->model_mu);
    return count;
}

/* Keep EOS out of a drafted block. The slot then ends in the same state as
 * plain decode, and no rewind can replay its context while others wait. */
static bool server_mtp_boundary(void *ud, int token) {
    return token == q36_token_eos(ud);
}

/* Run one turn for every member: an MTP block for each slot that allows it,
 * then one shared step for the rest. Called with the inference lock held. */
static void server_decode_turn(server *s, server_slot **members, int count,
                               q36_decode_item *items) {
    int plain = 0;
    for (int i = 0; i < count; i++) {
        server_slot *slot = members[i];
        if (slot->decode_max <= 1) {
            items[plain].session = slot->session;
            items[plain++].token = slot->decode_token;
            continue;
        }
        int n = q36_session_eval_speculative_argmax_with_boundary(
            slot->session, slot->decode_token, slot->decode_max, q36_token_eos(s->engine),
            slot->decode_out, Q36_SERVER_BLOCK,
            slot->decode_tools ? tool_mtp_boundary : server_mtp_boundary, s->engine,
            slot->decode_err, sizeof(slot->decode_err));
        slot->decode_count = n > 0 ? n : 0;
        slot->decode_rc = n > 0 ? 0 : 1;
    }
    if (!plain) return;
    char err[160] = {0};
    int rc = q36_sessions_eval_batch(items, plain, err, sizeof(err));
    for (int i = 0; i < count; i++) {
        server_slot *slot = members[i];
        if (slot->decode_max > 1) continue;
        slot->decode_out[0] = slot->decode_token;
        slot->decode_count = 1;
        slot->decode_rc = rc;
        if (rc) snprintf(slot->decode_err, sizeof(slot->decode_err), "%s",
                         err[0] ? err : "batched decode failed");
    }
}

static long server_decode_coalesce_us(void) {
    long us = 2000;
    const char *env = getenv("Q36_SERVER_DECODE_COALESCE_US");
    if (env && env[0]) {
        char *end = NULL;
        long v = strtol(env, &end, 10);
        if (end != env && *end == '\0' && v >= 0 && v <= 100000) us = v;
    }
    return us;
}

static void server_cancel_decode_waiters_locked(server *s) {
    if (!s) return;
    for (int i = 0; i < s->slot_count; i++) {
        server_slot *slot = &s->slots[i];
        if (!slot->decode_pending) continue;
        slot->decode_pending = false;
        slot->decode_done = true;
        slot->decode_rc = 1;
        snprintf(slot->decode_err, sizeof(slot->decode_err),
                 "decode cancelled");
        if (s->decode_pending > 0) s->decode_pending--;
    }
    pthread_cond_broadcast(&s->model_cv);
}

static void timespec_add_us(struct timespec *ts, long us) {
    if (!ts || us <= 0) return;
    ts->tv_nsec += (us % 1000000L) * 1000L;
    ts->tv_sec += us / 1000000L + ts->tv_nsec / 1000000000L;
    ts->tv_nsec %= 1000000000L;
}

static void *decode_worker_main(void *arg) {
    server *s = arg;
    q36_decode_item *items = xmalloc((size_t)s->slot_count * sizeof(*items));
    server_slot **members = xmalloc((size_t)s->slot_count * sizeof(*members));
    const long coalesce_us = server_decode_coalesce_us();
    pthread_mutex_lock(&s->model_mu);
    for (;;) {
        while (s->decode_pending == 0 && !s->model_stopping)
            pthread_cond_wait(&s->model_cv, &s->model_mu);
        if (s->decode_pending == 0 && s->model_stopping) break;
        if (coalesce_us > 0 && s->decode_pending < s->slot_count) {
            struct timespec deadline;
            clock_gettime(CLOCK_REALTIME, &deadline);
            timespec_add_us(&deadline, coalesce_us);
            while (!s->model_stopping && s->decode_pending < s->slot_count &&
                   s->decode_pending < s->active_generations) {
                if (pthread_cond_timedwait(&s->model_cv, &s->model_mu,
                                           &deadline) == ETIMEDOUT) break;
            }
        }
        while (s->model_busy) pthread_cond_wait(&s->model_cv, &s->model_mu);
        int count = 0;
        for (int i = 0; i < s->slot_count; i++) {
            server_slot *slot = &s->slots[i];
            if (!slot->decode_pending) continue;
            slot->decode_pending = false;
            slot->decode_in_flight = true;
            s->decode_pending--;
            members[count++] = slot;
        }
        if (count == 0) continue;
        s->model_busy = true;
        pthread_mutex_unlock(&s->model_mu);
        double t0 = now_sec();
        pthread_mutex_lock(&s->inference_mu);
        server_decode_turn(s, members, count, items);
        pthread_mutex_unlock(&s->inference_mu);
        if (getenv("Q36_SERVER_BATCH_LOG")) {
            int tokens = 0, failed = 0;
            for (int i = 0; i < count; i++) {
                tokens += members[i]->decode_count;
                failed += members[i]->decode_rc != 0;
            }
            server_log(Q36_LOG_DEFAULT,
                       "q36-server: decode batch count=%d tokens=%d elapsed=%.3f ms status=%s",
                       count, tokens, (now_sec() - t0) * 1000.0, failed ? "error" : "ok");
        }
        pthread_mutex_lock(&s->model_mu);
        s->model_busy = false;
        for (int i = 0; i < count; i++) {
            server_slot *slot = members[i];
            slot->decode_in_flight = false;
            slot->decode_done = true;
        }
        pthread_cond_broadcast(&s->model_cv);
    }
    pthread_mutex_unlock(&s->model_mu);
    free(members);
    free(items);
    return NULL;
}

static void server_progress_cb(void *ud, const char *event, int current, int total) {
    server_prefill_progress *p = ud;
    if (!p || !event || strcmp(event, "prefill_chunk")) return;
    if (p->job) job_note_progress(p->job, current);

    double now = now_sec();
    double elapsed = now - p->t0;
    if (p->seen && current == p->last_current) {
        if (p->srv && p->slot && current > p->cached_tokens)
            kv_cache_maybe_store_continued(p->srv, p->slot);
        return;
    }
    int display_start = p->cached_tokens;
    if (display_start < 0 || display_start > p->prompt_tokens) display_start = 0;
    int display_total = p->prompt_tokens - display_start;
    if (display_total <= 0) {
        display_start = 0;
        display_total = p->prompt_tokens > total ? p->prompt_tokens : total;
    }
    int display_current = current - display_start;
    if (display_current < 0) display_current = 0;
    if (display_current > display_total) display_current = display_total;
    double pct = display_total > 0 ? 100.0 * (double)display_current / (double)display_total : 100.0;
    double avg_tps = elapsed > 0.0 ? (double)display_current / elapsed : 0.0;
    int interval_tokens = p->seen ? current - p->last_current : 0;
    if (interval_tokens < 0) interval_tokens = 0;
    double interval_s = p->seen ? now - p->last_t : 0.0;
    double chunk_tps = interval_s > 0.0 ? (double)interval_tokens / interval_s : 0.0;
    p->last_current = current;
    p->last_t = now;
    p->seen = true;
    char flags[64];
    log_flags(flags, sizeof(flags), p->has_tools, false, false, false);
    server_log(Q36_LOG_PREFILL,
               "q36-server: %s ctx=%s%s%s prefill chunk %d/%d (%.1f%%) chunk=%.2f t/s avg=%.2f t/s %.3fs",
               p->kind == REQ_CHAT ? "chat" : "completion",
               p->ctx,
               flags[0] ? " " : "",
               flags,
               display_current,
               display_total,
               pct,
               chunk_tps,
               avg_tps,
               elapsed);
    if (p->srv && p->slot && current > p->cached_tokens)
        kv_cache_maybe_store_continued(p->srv, p->slot);
}

static char *build_tool_checkpoint_suffix(const request *r, const char *content,
                                          const char *reasoning, const tool_calls *calls) {
    buf suffix = {0};
    if (r && q36_think_mode_enabled(r->think_mode)) {
        buf_puts_trimmed(&suffix, reasoning);
        buf_puts(&suffix, "\n</think>\n\n");
    }
    buf_puts_trimmed(&suffix, content);
    append_qwen_tool_calls_text(&suffix, calls, r ? &r->tool_orders : NULL,
                                text_has_trimmed_content(content));
    buf_puts(&suffix, "<|im_end|>\n");
    return buf_take(&suffix);
}

/* Only extend text checkpoints here. Rebuilding before sending the final
 * event can cost a full prefill, and the next request may render a different
 * history. Let normal cache selection handle that request when it arrives.
 * Vision still needs the embeddings while this request owns them. */
static void canonicalize_thinking_checkpoint(server *s, server_slot *slot,
                                             const job *j, const char *ctx,
                                             uint64_t trace_id, const char *content) {
    for (size_t i = 0; i < j->req.image_count; i++)
        if (!j->req.images[i].embedding.data) return;

    if (!j->req.prompt_text) return;

    size_t pt_len = strlen(j->req.prompt_text);
    const char *think_tag = q36_think_mode_enabled(j->req.think_mode) ?
        "<think>\n" : qwen_empty_think;
    size_t tag_len = strlen(think_tag);
    if (pt_len < tag_len ||
        memcmp(j->req.prompt_text + pt_len - tag_len, think_tag, tag_len) != 0) {
        return;
    }

    buf stable_prefix = {0};
    buf_append(&stable_prefix, j->req.prompt_text, pt_len - tag_len);

    buf rendered = {0};
    buf_puts(&rendered, stable_prefix.ptr ? stable_prefix.ptr : "");
    buf_puts_trimmed(&rendered, content);
    buf_puts(&rendered, "<|im_end|>\n");

    q36_tokens stable = {0};
    q36_tokens canonical = {0};
    q36_tokenize_rendered_chat(s->engine, stable_prefix.ptr ? stable_prefix.ptr : "", &stable);
    q36_tokenize_rendered_chat(s->engine, rendered.ptr ? rendered.ptr : "", &canonical);
    const int live_len = q36_session_pos(slot->session);
    const int common = q36_session_common_prefix(slot->session, &canonical);
    if (common == live_len && canonical.len == live_len) goto done;

    if (common < stable.len) {
        trace_event(s, trace_id,
                    "thinking checkpoint canonicalization skipped: common=%d stable=%d live=%d canonical=%d",
                    common, stable.len, live_len, canonical.len);
        goto done;
    }

    char err[160] = {0};
    if (j->req.image_count) {
        if (server_session_sync_multimodal(s, slot, &canonical, j->req.images,
                                            j->req.image_count, err, sizeof(err)) != 0)
            trace_event(s, trace_id, "vision checkpoint rebuild failed: %s", err);
        goto done;
    }
    q36_session_rewrite_result rr =
        q36_session_rewrite_from_common(slot->session, &canonical, common,
                                        err, sizeof(err));
    if (rr == Q36_SESSION_REWRITE_OK) {
        server_log(Q36_LOG_KVCACHE,
                   "q36-server: thinking checkpoint canonicalized ctx=%s common=%d live=%d canonical=%d",
                   ctx, common, live_len, canonical.len);
        trace_event(s, trace_id,
                    "thinking checkpoint canonicalized: common=%d live=%d canonical=%d",
                    common, live_len, canonical.len);
    } else if (rr == Q36_SESSION_REWRITE_REBUILD_NEEDED) {
        trace_event(s, trace_id,
                    "thinking checkpoint rebuild deferred: common=%d live=%d canonical=%d",
                    common, live_len, canonical.len);
    } else {
        server_log(Q36_LOG_KVCACHE,
                   "q36-server: thinking checkpoint canonicalization failed ctx=%s common=%d live=%d canonical=%d error=\"%s\"",
                   ctx, common, live_len, canonical.len, err);
        trace_event(s, trace_id, "thinking checkpoint canonicalization failed: %s", err);
    }

done:
    q36_tokens_free(&stable);
    q36_tokens_free(&canonical);
    buf_free(&stable_prefix);
    buf_free(&rendered);
}

/* Append any missing tool-turn delimiters when the sampled tokens are
 * already a prefix of the replayed transcript. */
static void canonicalize_tool_checkpoint(server *s, server_slot *slot,
                                         const job *j, const char *ctx,
                                         uint64_t trace_id, const char *content,
                                         const char *reasoning, const tool_calls *calls) {
    for (size_t i = 0; i < j->req.image_count; i++)
        if (!j->req.images[i].embedding.data) return;

    if (!calls || calls->len == 0 || !j->req.prompt_text) return;

    char *suffix_text;
    if (q36_engine_is_inkling(s->engine)) {
        buf frame = {0};
        append_inkling_assistant(&frame, content, reasoning, calls, j->req.preserve_thinking);
        suffix_text = buf_take(&frame);
    } else {
        suffix_text = build_tool_checkpoint_suffix(&j->req, content, reasoning, calls);
    }

    buf rendered = {0};
    size_t prefix_len = strlen(j->req.prompt_text);
    size_t empty_len = sizeof(qwen_empty_think) - 1;
    bool strip_empty = !calls->replay_empty_think &&
                       !q36_think_mode_enabled(j->req.think_mode) &&
                       prefix_len >= empty_len &&
                       !memcmp(j->req.prompt_text + prefix_len - empty_len,
                               qwen_empty_think, empty_len);
    if (strip_empty) prefix_len -= empty_len;
    buf_append(&rendered, j->req.prompt_text, prefix_len);
    buf_puts(&rendered, suffix_text);

    q36_tokens canonical = {0};
    q36_tokenize_rendered_chat(s->engine, rendered.ptr ? rendered.ptr : "", &canonical);
    const int live_len = q36_session_pos(slot->session);
    const int common = q36_session_common_prefix(slot->session, &canonical);
    if (common == live_len && canonical.len == live_len) goto done;

    size_t live_text_len = 0;
    char *live_text = render_tokens_text(s->engine, q36_session_tokens(slot->session), &live_text_len);
    if (live_text_len == rendered.len &&
        (live_text_len == 0 || memcmp(live_text, rendered.ptr, live_text_len) == 0))
    {
        /* The graph already represents the bytes the next request will render.
         * Token-level canonicalization would only replace a valid sampled
         * history with a different BPE spelling of the same transcript. */
        free(live_text);
        goto done;
    }
    free(live_text);

    int stable_len = j->req.prompt.len;
    if (strip_empty) {
        q36_tokens stable = {0};
        char *prefix = xstrndup(j->req.prompt_text, prefix_len);
        q36_tokenize_rendered_chat(s->engine, prefix, &stable);
        stable_len = stable.len;
        free(prefix);
        q36_tokens_free(&stable);
    }
    if (common < stable_len) {
        trace_event(s, trace_id,
                    "tool checkpoint canonicalization skipped: common=%d prompt=%d live=%d canonical=%d",
                    common, j->req.prompt.len, live_len, canonical.len);
        goto done;
    }

    char err[160] = {0};
    if (j->req.image_count) {
        if (server_session_sync_multimodal(s, slot, &canonical, j->req.images,
                                            j->req.image_count, err, sizeof(err)) != 0)
            trace_event(s, trace_id, "vision checkpoint rebuild failed: %s", err);
        goto done;
    }
    q36_session_rewrite_result rr =
        q36_session_rewrite_from_common(slot->session, &canonical, common,
                                        err, sizeof(err));
    if (rr == Q36_SESSION_REWRITE_OK) {
        server_log(Q36_LOG_KVCACHE,
                   "q36-server: tool checkpoint canonicalized ctx=%s common=%d live=%d canonical=%d",
                   ctx, common, live_len, canonical.len);
        trace_event(s, trace_id,
                    "tool checkpoint canonicalized: common=%d live=%d canonical=%d",
                    common, live_len, canonical.len);
    } else if (rr == Q36_SESSION_REWRITE_REBUILD_NEEDED) {
        trace_event(s, trace_id,
                    "tool checkpoint rebuild deferred: common=%d live=%d canonical=%d",
                    common, live_len, canonical.len);
    } else {
        server_log(Q36_LOG_KVCACHE,
                   "q36-server: tool checkpoint canonicalization failed ctx=%s common=%d live=%d canonical=%d error=\"%s\"",
                   ctx, common, live_len, canonical.len, err);
        trace_event(s, trace_id, "tool checkpoint canonicalization failed: %s", err);
    }

done:
    q36_tokens_free(&canonical);
    buf_free(&rendered);
    free(suffix_text);
}

/* Exact pending call IDs bind a tool-only request to one live image context.
 * Historical spans carry identities only; they cannot rebuild a cold graph. */
static bool request_continue_vision(server *s, server_slot *slot, request *r) {
    if (!slot_pending_matches(slot, r)) return false;
    size_t old_count = 0;
    const q36_vision_span *old = q36_session_vision_spans(slot->session, &old_count);
    if (!old_count || old_count + r->image_count > SERVER_MAX_PROMPT_IMAGES) return false;
    const q36_tokens *live = q36_session_tokens(slot->session);
    q36_tokens next = {0};
    q36_tokens_copy(&next, live);
    if (r->native_tool_suffix) {
        q36_tokens suffix = {.v = r->prompt.v + r->native_tool_suffix,
                             .len = r->prompt.len - r->native_tool_suffix};
        tokens_append(&next, &suffix);
    } else {
        const char *suffix = strstr(r->prompt_text, q36_engine_is_inkling(s->engine) ?
                                    "<|message_tool|>" : "<|im_start|>user\n<tool_response>\n");
        if (!suffix) {
            q36_tokens_free(&next);
            return false;
        }
        q36_tokenize_rendered_chat(s->engine, suffix, &next);
    }
    int delta = next.len - r->prompt.len;
    size_t count = old_count + r->image_count;
    q36_vision_span *images = xmalloc(count * sizeof(*images));
    memcpy(images, old, old_count * sizeof(*images));
    for (size_t i = 0; i < r->image_count; i++) {
        images[old_count + i] = r->images[i];
        images[old_count + i].token_start = (uint32_t)((int)r->images[i].token_start + delta);
    }
    if (!q36_session_vision_prefix_matches(slot->session, images, count)) {
        free(images);
        q36_tokens_free(&next);
        return false;
    }
    free(r->images);
    r->images = images;
    r->image_hits <<= old_count;
    r->image_count = count;
    free(r->prompt_text);
    r->prompt_text = render_tokens_text(s->engine, &next, NULL);
    q36_tokens_free(&r->prompt);
    r->prompt = next;
    return true;
}

static void slot_remember_vision_tools(server *s, server_slot *slot,
                                       const request *r, const tool_calls *calls) {
    if (!r->image_count || !calls->len || calls->len > 16) return;
    q36_tokens closed = {0};
    const q36_tokens *live = q36_session_tokens(slot->session);
    if (!live || !q36_session_vision_prefix_matches(slot->session, r->images, r->image_count)) return;
    bool ink = q36_engine_is_inkling(s->engine);
    int eos = q36_token_eos(s->engine), closing;
    char err[160] = {0};
    if (q36_engine_is_muse(s->engine) || q36_engine_is_nemochonk(s->engine)) {
        /* This closes the generated reply. Starting a new prefill here
         * would discard the saved prompt window before the client replies. */
        if ((!live->len || live->v[live->len-1]!=eos) &&
            server_eval_tokens(s, slot, eos, 1, false, &closing, err, sizeof(err)) < 0) return;
    } else {
        q36_tokens_copy(&closed, live);
        if (!ink || !live->len || live->v[live->len - 1] != eos) {
            const char *end = ink ? "<|end_message|>" : "<|im_end|>\n";
            char *text = render_tokens_text(s->engine, live, NULL);
            size_t len = strlen(text), end_len = strlen(end);
            if (len < end_len || strcmp(text + len - end_len, end))
                q36_tokenize_rendered_chat(s->engine, end, &closed);
            free(text);
            if (ink) q36_tokens_push(&closed, eos);
        }
        int rc = server_session_sync_multimodal(s, slot, &closed, r->images,
                                               r->image_count, err, sizeof(err));
        q36_tokens_free(&closed);
        if (rc) return;
    }
    slot->pending_ids = xmalloc((size_t)calls->len * sizeof(char *));
    for (int i = 0; i < calls->len; i++)
        slot->pending_ids[slot->pending_count++] = xstrdup(calls->v[i].id);
    slot->pending_pos = q36_session_pos(slot->session);
    slot->pending_api = r->api;
    slot->pending_tools = xstrdup(r->tool_schema_key ? r->tool_schema_key : "");
}

static q36_token_boundary_fn server_tool_mtp_boundary(q36_engine *e,
        const native_tool_stream *stream, bool tool_active, const buf *text, size_t scan_from) {
    if (q36_engine_is_nemochonk(e)) return tool_mtp_boundary;
    if (tool_active || stream->in_header || stream->in_body) return NULL;
    /* Muse chooses the recipient in the header. It cannot change until
     * the next message. Text tags, in contrast, can span several tokens. */
    if (q36_engine_is_muse(e)) return stream->chat.body ? q36_muse_message_boundary : NULL;
    if (!thinking_loop_boundary(text->ptr, text->len, true, scan_from)) return NULL;
    return tool_mtp_boundary;
}

/* Execute one request on the worker-owned session.
 *
 * Clients resend full prompts as text.  The worker first tries the old exact
 * token-prefix hit, then a rendered-text prefix hit for the live checkpoint,
 * then a safe rewind before consulting the disk index. On text-prefix hits we
 * build a fresh effective prompt from the checkpoint's exact token history plus
 * a newly tokenized string suffix; the canonical full-prompt tokens are not
 * sliced because BPE may merge across the byte boundary.  Cold prompt caching is
 * handled before generation: if the stable checkpoint is shorter than the full
 * prompt, we prefill to that boundary, store it, and immediately continue to the
 * real prompt. */
typedef struct {
    server *s;
    server_slot *slot;
    const q36_tokens *prompt;
    server_prefill_progress *progress;
} loop_sync_context;

static int loop_sync(void *ud, const q36_tokens *prompt, char *err, size_t errlen) {
    loop_sync_context *c = ud;
    /* Progress also saves disk checkpoints. The question must never reach them. */
    const bool real = prompt == c->prompt;
    q36_session_set_progress(c->slot->session, real ? server_progress_cb : NULL, real ? c->progress : NULL);
    return server_session_sync(c->s, c->slot, prompt, err, errlen);
}

static void loop_lock(void *ud, bool on) {
    loop_sync_context *c = ud;
    if (on) server_inference_lock(c->s);
    else server_inference_unlock(c->s);
}

static void generate_job(server *s, server_slot *slot, job *j) {
    char err[160];
    err[0] = '\0';
    bool continued_vision = request_continue_vision(s, slot, &j->req);
    slot_pending_clear(slot);
    if (continued_vision && request_exceeds_context(&j->req, q36_session_ctx(slot->session))) {
        http_error_context_length_exceeded(j->fd, &j->req, j->req.prompt.len,
                                           q36_session_ctx(slot->session));
        j->req.metrics.outcome = "rejected";
        return;
    }
    if (job_cancelled(j)) return;
    const bool multimodal = j->req.image_count != 0;
    const bool inkling = q36_engine_is_inkling(s->engine);
    const bool muse = q36_engine_is_muse(s->engine);
    const bool nano = q36_engine_is_nemochonk(s->engine);
    const bool image_in_prompt = multimodal && (muse || nano);
    /* Muse prefill and decode round differently. A seed must start from
     * the same prompt batches regardless of the previous conversation. */
    const bool replay = muse && j->req.seed != 0;
    /* A cancelled chunk has KV but may lack final logits or complete image
     * identities. Only a strict text extension can safely resume it. */
    bool vision = multimodal || q36_session_has_vision_state(slot->session);
    size_t old_images = 0;
    q36_session_vision_spans(slot->session, &old_images);
    const int old_pos = q36_session_pos(slot->session);
    q36_prefix_match match = q36_session_prefix(slot->session, &j->req.prompt,
                                               j->req.images, j->req.image_count);
    const int common = match.common;
    bool discard = slot->partial_prefill &&
        (vision || j->req.prompt.len <= old_pos || common != old_pos);
    slot->partial_prefill = false;
    /* A retry can tokenize differently from the disk checkpoint whose replay
     * was interrupted. Compare with that checkpoint before dropping the work. */
    const bool try_resume = discard && !replay && !vision && s->kv.enabled;
    if (discard || replay) {
        match = (q36_prefix_match){.common=common, .reason=discard ? "interrupted" : "seed",
                                   .window="none"};
    }
    trace_cache_diag cache_diag = {0};
    if (s->trace) {
        trace_cache_capture(&cache_diag, q36_session_tokens(slot->session),
                            &j->req.prompt, old_pos, match);
    }
    if (replay && !discard && !vision && s->kv.enabled &&
        old_pos >= s->kv.opt.min_tokens)
        server_kv_store_current(s, slot, "evict");
    if ((discard && !try_resume) || replay || (vision && !multimodal && !match.reusable)) {
        server_inference_lock(s);
        q36_session_invalidate(slot->session);
        pthread_mutex_unlock(&s->inference_mu);
    }
    q36_tokens effective_prompt = {0};
    const q36_tokens *prompt_for_sync = &j->req.prompt;
    int cached = match.reusable == old_pos ? old_pos : 0;
    const char *cache_source = cached > 0 ? "memory-token" : "none";
    int disk_cached = 0;
    bool disk_replay = false;
    char *disk_cache_path = NULL;
    if (!replay && !discard && cached == 0 &&
        q36_session_vision_prefix_matches(slot->session, j->req.images, j->req.image_count)) {
        int text_cached = live_text_prefix_prompt(s, slot, &j->req, &effective_prompt);
        if (text_cached > 0) {
            cached = text_cached;
            cache_source = "memory-text";
            int delta = effective_prompt.len - j->req.prompt.len;
            for (size_t i = 0; i < j->req.image_count; i++) {
                if (j->req.images[i].token_start >= (uint32_t)cached)
                    j->req.images[i].token_start = (uint32_t)((int)j->req.images[i].token_start + delta);
            }
            prompt_for_sync = &effective_prompt;
        }
    }
    /* A short shared template can coexist with a much longer disk hit. */
    int rewind = cached ? 0 : match.reusable;
    if (!multimodal && !discard && s->kv.enabled && cached == 0 &&
        rewind < s->kv.opt.min_tokens && old_pos >= s->kv.opt.min_tokens) {
        /* Loading a disk snapshot replaces the resident slot. Persist the
         * current checkpoint first, otherwise a cache hit for an older prefix
         * would silently discard the newer conversation state. */
        server_kv_store_current(s, slot, "evict");
    }
    if (!replay && !multimodal && cached == 0) {
        disk_cached = server_kv_try_load(s, slot, &j->req, rewind, &effective_prompt,
                                        &disk_cache_path, &disk_replay);
        if (disk_cached > 0) {
            cached = disk_cached;
            cache_source = "disk-text";
            prompt_for_sync = &effective_prompt;
        }
        if (disk_replay) {
            /* Count only state already in memory as cached. */
            cached = q36_session_reusable_prefix(slot->session, &effective_prompt);
            cache_source = "disk-replay";
        }
        /* An interrupted prefill is only safe to extend from its end. */
        if (try_resume && (!disk_cached || (disk_replay &&
            (cached != old_pos || effective_prompt.len <= old_pos)))) {
            server_inference_lock(s);
            q36_session_invalidate(slot->session);
            pthread_mutex_unlock(&s->inference_mu);
            cached = 0;
        }
    }
    if (!cached && !disk_cached && rewind && q36_session_pos(slot->session) == old_pos) {
        cached = rewind;
        cache_source = "memory-rewind";
    }
    const double t0 = now_sec();
    loop_sync_context loop_context = {.s = s, .slot = slot};
    const q36_loop_host loop_host = {loop_sync, loop_lock, &loop_context};
    const q36_loop_request loop_request = {
        .requested = j->req.loop_passes < 0 ? s->loop_passes : j->req.loop_passes,
        .switch_max = s->loop_switch_max,
        .thinking = q36_think_mode_enabled(j->req.think_mode),
        .new_message = j->req.loop_new_message,
        .task = j->req.loop_task,
    };
    q36_loop_choice *passes = &j->req.metrics.loop;
    int rc = q36_session_start_loop(slot->session, &loop_host, &loop_request, cached, passes, err, sizeof(err));
    /* Each pass count has its own caches, so a change starts from nothing. */
    if (cached && passes->switched) {
        cached = 0;
        cache_source = "none";
    }
    /* The replayed prefix is already on disk; do not store it again. */
    const int stored = disk_replay ? disk_cached : cached;
    if (slot->continued_last_store_tokens > stored) slot->continued_last_store_tokens = stored;
    const int prompt_tokens = prompt_for_sync->len;
    j->req.cached_tokens = cached;
    request_metrics *metrics = &j->req.metrics;
    metrics->prompt = prompt_tokens;
    metrics->prefill_start = t0;
    uint64_t trace_id = trace_begin(s, j, cached, prompt_tokens, &cache_diag,
                                    cache_source, disk_cached, disk_cache_path);
    free(disk_cache_path);
    char ctx_span[48];
    request_ctx_span(ctx_span, sizeof(ctx_span), cached, prompt_tokens);
    server_prefill_progress progress = {
        .srv = s,
        .slot = slot,
        .kind = j->req.kind,
        .prompt_tokens = prompt_tokens,
        .cached_tokens = cached,
        .has_tools = j->req.has_tools,
        .t0 = t0,
        .job = j,
    };
    pthread_mutex_lock(&j->mu);
    j->progress.total = prompt_tokens;
    j->progress.cache = cached;
    j->progress.start = t0;
    j->progress.sent = 0;
    pthread_mutex_unlock(&j->mu);
    job_note_progress(j, cached);
    snprintf(progress.ctx, sizeof(progress.ctx), "%s", ctx_span);
    char req_flags[64];
    log_flags(req_flags, sizeof(req_flags), j->req.has_tools, false, false, false);
    server_log(Q36_LOG_PREFILL,
               "q36-server: %s ctx=%s%s%s prompt start cache=%s live=%d common=%d "
               "reusable=%d reason=%s window=%s",
               j->req.kind == REQ_CHAT ? "chat" : "completion",
               ctx_span,
               req_flags[0] ? " " : "",
               req_flags, cache_source, old_pos, common, match.reusable, match.reason, match.window);
    q36_session_set_progress(slot->session, server_progress_cb, &progress);

    int cold_store_len = 0;
    if (!replay && !multimodal && !disk_replay && cached < s->kv.opt.min_tokens &&
        s->kv.enabled &&
        prompt_for_sync->len >= s->kv.opt.min_tokens &&
        s->kv.opt.cold_max_tokens > 0 &&
        prompt_for_sync->len <= s->kv.opt.cold_max_tokens)
    {
        cold_store_len = kv_cache_store_len(&s->kv, prompt_for_sync->len);
    }

    if (!rc && s->kv.enabled &&
        cold_store_len >= s->kv.opt.min_tokens &&
        cold_store_len < prompt_for_sync->len)
    {
        q36_tokens prefix = {0};
        tokens_copy_prefix(&prefix, prompt_for_sync, cold_store_len);
        rc = server_session_sync(s, slot, &prefix, err, sizeof(err));
        if (!rc && server_kv_store_live_prefix(s, slot, prompt_for_sync, cold_store_len, "cold")) {
            kv_cache_note_store(slot, cold_store_len);
        }
        q36_tokens_free(&prefix);
    }

    /* A repeated-call warning belongs to this reply only. The client will
     * send back the tool result followed directly by the assistant. */
    q36_tokens stable = *prompt_for_sync;
    stable.len -= j->req.reminder_tokens;
    if (!rc) rc = server_session_sync_multimodal(s, slot, &stable,
                                                 j->req.images, j->req.image_count, err, sizeof(err));
    if (!rc && j->req.kind == REQ_CHAT && (inkling || q36_engine_is_qwen4(s->engine))) {
        server_inference_lock(s);
        q36_session_preserve_prompt(slot->session);
        pthread_mutex_unlock(&s->inference_mu);
        loop_context.prompt = &stable;
        loop_context.progress = &progress;
        rc = q36_session_finish_loop(slot->session, &loop_host, &loop_request, &stable, passes, err, sizeof(err));
        if (passes->switched && cached) j->req.cached_tokens = 0;
        server_inference_lock(s);
        if (!rc && j->req.reminder_tokens)
            rc = q36_session_rewrite_from_common(slot->session, prompt_for_sync, stable.len,
                                                 err, sizeof(err)) != Q36_SESSION_REWRITE_OK;
        pthread_mutex_unlock(&s->inference_mu);
    }
    q36_session_set_progress(slot->session, NULL, NULL);
    pthread_mutex_lock(&j->mu);
    j->responding = true;
    pthread_mutex_unlock(&j->mu);
    if (rc || job_cancelled(j)) {
        q36_tokens_free(&effective_prompt);
        if (j->disconnected || g_stop_requested) {
            slot->partial_prefill = rc != 0;
            trace_event(s, trace_id, "prefill interrupted");
            server_log(Q36_LOG_PREFILL, "q36-server: %s ctx=%s prefill interrupted at %d",
                       j->req.kind == REQ_CHAT ? "chat" : "completion",
                       ctx_span, q36_session_pos(slot->session));
            return;
        }
        trace_event(s, trace_id, "prefill failed: %s", err);
        if (j->req.stream) sse_error(j->fd, &j->req, err);
        else http_error(j->fd, loop_request.requested > 1 && !q36_engine_has_loop(s->engine) ? 400 : 500, err);
        return;
    }
    server_log(Q36_LOG_PREFILL,
               "q36-server: %s ctx=%s%s%s prompt done %.3fs",
               j->req.kind == REQ_CHAT ? "chat" : "completion",
               ctx_span,
               req_flags[0] ? " " : "",
               req_flags,
               now_sec() - t0);
    if (passes->reason) {
        char score[48] = "";
        if (passes->assessed) snprintf(score, sizeof(score), " score=%.2f assess=%.3fs", passes->score, passes->seconds);
        server_log(Q36_LOG_PREFILL, "q36-server: chat ctx=%s loop passes=%d reason=\"%s\"%s",
                   ctx_span, passes->passes, passes->reason, score);
    }
    if (vision) {
        const request *r = &j->req;
        server_log(Q36_LOG_KVCACHE, "q36-server: vision previous_images=%zu images=%zu "
                   "request_embedding_bytes=%zu session_kv_bytes=%llu image_target_kv_bytes=%llu",
                   old_images, r->image_count, r->embedding_bytes,
                   (unsigned long long)q36_session_kv_bytes(slot->session),
                   (unsigned long long)q36_session_vision_kv_bytes(slot->session));
        for (size_t i = 0; i < r->image_count; i++) {
            const q36_vision_span *span = r->images+i;
            const char *source = !span->embedding.data ? "history" :
                                 r->image_hits & (1u << i) ? "hit" : "encoded";
            bool reused = span->token_start + span->embedding.token_count <= (unsigned)cached;
            server_log(Q36_LOG_KVCACHE, "q36-server: vision image=%zu start=%u tokens=%u "
                       "embedding=%s kv=%s", i, span->token_start, span->embedding.token_count,
                       source, reused ? "reused" : "prefilled");
        }
        /* Muse keeps the sampled turn. Only identities are needed to bind a
         * later tool result, even if generation takes thousands of tokens. */
        if (image_in_prompt) server_release_images(&j->req);
    }
    if (cold_store_len == prompt_for_sync->len) {
        if (server_kv_store_live_prefix(s, slot, prompt_for_sync, cold_store_len, "cold")) {
            kv_cache_note_store(slot, cold_store_len);
        }
    }
    char id[96];
    if (j->id[0]) {
        snprintf(id, sizeof(id), "%s", j->id);
    } else if (j->req.api == API_RESPONSES) {
        responses_random_id(id, sizeof(id), "resp_");
    } else {
        responses_random_id(id, sizeof(id),
                            j->req.kind == REQ_CHAT ? "chatcmpl-" : "cmpl-");
    }

    bool structured_stream = request_uses_structured_stream(&j->req);
    anthropic_stream anthropic_live = {0};
    openai_stream openai_live = {0};
    const bool openai_live_chat = request_uses_openai_live_stream(&j->req);
    const bool responses_live = j->req.stream && j->req.api == API_RESPONSES;
    if (j->req.stream) {
        if (j->req.api == API_ANTHROPIC &&
            !anthropic_sse_start_live(j->fd, &j->req, id,
                                      prompt_tokens, &anthropic_live)) {
            server_log(Q36_LOG_GENERATION, "q36-server: chat ctx=%s anthropic stream start failed", ctx_span);
            q36_tokens_free(&effective_prompt);
            return;
        }
        if (j->req.api == API_OPENAI && j->req.kind == REQ_CHAT &&
            !sse_chunk(j->fd, &j->req, id, NULL, NULL)) {
            server_log(Q36_LOG_GENERATION, "q36-server: chat ctx=%s openai role chunk failed", ctx_span);
            q36_tokens_free(&effective_prompt);
            return;
        }
        if (openai_live_chat || responses_live) openai_stream_start(&j->req, &openai_live);
        if (responses_live && !responses_sse_start(j->fd, &openai_live.responses, &j->req, id)) {
            q36_tokens_free(&effective_prompt);
            return;
        }
    }

    buf text = {0};
    q36_tokens generated_tokens = {0};
    const q36_sampling_options *sampling = &j->req.sampling;
    /* The frequency sampler already counts distinct tokens in its history pass. */
    float frequency = j->req.frequency_penalty;
    float presence = frequency != 0 ? sampling->presence_penalty : 0;
    q36_session_begin_sampling(slot->session, frequency != 0 ? 0 : sampling->presence_penalty);
    size_t plain_stream_pos = 0;
    size_t stop_scan_from = 0;
    const char *finish = "length";
    int completion = 0;
    int max_tokens = j->req.max_tokens;
    int room = q36_session_ctx(slot->session) - q36_session_pos(slot->session);
    bool saw_tool_start = false;
    bool saw_tool_end = false;
    bool saw_orphan_tool_end = false;
    size_t tool_scan_from = 0;
    int next_tool_progress = 128;
    int next_decode_log = 50;
    uint64_t rng = j->req.seed;
    if (!rng && !random_bytes(&rng, sizeof(rng)))
        rng = ((uint64_t)time(NULL) << 32) ^ (uint64_t)(uintptr_t)j;
    if (!rng) rng = UINT64_C(0x9e3779b97f4a7c15);
    if (max_tokens < 0) max_tokens = 0;
    if (max_tokens > room) max_tokens = room;
    trace_event(s, trace_id, "prefill done; decode_max=%d ctx_room=%d", max_tokens, room);
    const double decode_t0 = now_sec();
    metrics->prefill_end = decode_t0;
    double last_decode_log_t = decode_t0;
    int last_decode_log_completion = 0;
    thinking_state thinking = thinking_state_from_prompt(&j->req);
    const bool show_thinking = q36_think_mode_enabled(j->req.think_mode);
    native_tool_stream native_tools = {0};
    bool guard_reasoning = j->req.kind == REQ_CHAT && !j->req.ignore_eos &&
                           !s->disable_loop_escaping;
    q36_loop_guard loop = {.thinking = !muse && q36_session_in_think(slot->session)};
    if (inkling) native_tools.chat.thinking = loop.thinking;
    int excluded_token = -1;
    int think_close_id = q36_token_think_end(s->engine);
    const bool thinking_gates_tool_markers = q36_think_mode_enabled(j->req.think_mode);
    bool tool_scan_waiting_for_think_close =
        thinking_gates_tool_markers && thinking.inside;
    size_t think_recovery_scan_from = 0;
    qwen_tool_decode_tracker qwen_tool_tracker;
    qwen_tool_decode_tracker_init(&qwen_tool_tracker);

    /* A failed decode can leave the previous request's sampling state set. */
    q36_session_set_mtp_sampling(slot->session, 0, 0, 0, 0, NULL);
    const bool tools = j->req.has_tools, qwen4 = q36_engine_is_qwen4(s->engine);
    const bool exact = s->mtp_exact && sampling->temperature > 0.0f;
    const bool may_speculate = (!s->batched_mode || qwen4) && frequency == 0 &&
        (!multimodal || (image_in_prompt && j->req.kind == REQ_CHAT && !j->req.ignore_eos)) &&
        (!tools || !j->req.ignore_eos) &&
        (sampling->temperature <= 0.0f || s->mtp_opportunistic) &&
        q36_engine_mtp_draft_tokens(s->engine) > 1 && !getenv("Q36_MTP_SPEC_DISABLE");
    server_generation_enter(s);
    while (!g_stop_requested && completion < max_tokens &&
           q36_session_pos(slot->session) < q36_session_ctx(slot->session)) {
        if (job_cancelled(j)) {
            finish = "error";
            snprintf(err, sizeof(err), "client disconnected");
            break;
        }
        qwen_tool_decode_state qwen_tool_state = j->req.kind == REQ_CHAT && j->req.has_tools ?
            qwen_tool_tracker.decode : QWEN_TOOL_DECODE_OUTSIDE;
        const bool in_tool_call = qwen_tool_decode_state_is_tool(qwen_tool_state);
        if (!(j->req.kind == REQ_CHAT && j->req.has_tools && (saw_tool_start || in_tool_call))) {
            kv_cache_maybe_store_continued(s, slot);
        }
        const bool greedy_tool_syntax = in_tool_call &&
            !qwen_tool_decode_state_uses_payload_sampling(qwen_tool_state);
        bool in_think = loop.thinking && !in_tool_call && !native_tools.in_body;
        int close = think_close_id;
        int period = 0;
        if (guard_reasoning && in_think && completion + 1 < max_tokens) {
            if (native_tools.chat.thinking ||
                (thinking.inside && thinking_loop_boundary(text.ptr, text.len, j->req.has_tools,
                                                           think_recovery_scan_from)))
                period = q36_session_loop_period(slot->session, &loop, &close);
        }
        int close_rank = 0;
        if (!period && in_think && think_close_id >= 0 && j->req.thinking_budget > 0) {
            int limit = q36_think_close_rank_limit(completion, j->req.thinking_budget);
            if (limit > 0 && completion == j->req.thinking_budget)
                trace_event(s, trace_id, "thinking closure ranking starts at token=%d",
                            completion);
            if (limit > 0)
                close_rank = q36_session_token_rank(slot->session, think_close_id, limit);
        }
        if (period)
            trace_event(s, trace_id, "closing thinking loop period=%d token=%d", period, completion);
        if (inkling && close_rank && !j->req.ignore_eos)
            excluded_token = q36_token_think_start(s->engine);
        int drafted = q36_session_take_mtp_sample(slot->session);
        int framing = greedy_tool_syntax ? q36_qwen4_function_token(s->engine,
            text.ptr + qwen_tool_tracker.start, text.len - qwen_tool_tracker.start) : -1;
        int token = period || close_rank ? close : framing >= 0 ? framing :
            drafted >= 0 && !greedy_tool_syntax ? drafted :
            greedy_tool_syntax ? q36_session_argmax_excluding(slot->session, excluded_token) :
            q36_session_sample_penalized_excluding(slot->session, excluded_token,
                sampling->temperature, sampling->top_k, sampling->top_p, sampling->min_p,
                generated_tokens.v, generated_tokens.len, presence, frequency, &rng);
        if (close_rank > 0)
            trace_event(s, trace_id, "closing thinking at token=%d rank=%d",
                        completion, close_rank);
        if (j->req.ignore_eos && token == q36_token_eos(s->engine))
            token = greedy_tool_syntax ? q36_session_argmax_excluding(slot->session, token) :
                q36_session_argmax_penalized_excluding(slot->session, token,
                    generated_tokens.v, generated_tokens.len, presence, frequency);
        else token = q36_session_eos_to_think_close(slot->session, token);
        if (token < 0) {
            finish = "error";
            snprintf(err, sizeof(err), "failed to select a token");
            break;
        }
        if (token == q36_token_eos(s->engine)) {
            finish = "stop";
            break;
        }

        int toks[Q36_SERVER_BLOCK];
        int ntok = 0;
        const int block_start = q36_session_pos(slot->session);
        /* Tool parsing can stop or change sampling inside a draft block.
         * Rewinding that block otherwise rebuilds the entire recurrent state,
         * so a block stops before any token that can cause it. Qwen4 also
         * drafts argument values, where the tracker knows the sampling. */
        q36_token_boundary_fn tool_boundary = !may_speculate || !tools ? NULL :
            qwen4 ? (qwen_tool_allows_draft(&qwen_tool_tracker, text.ptr, text.len) ? tool_mtp_boundary : NULL) :
            server_tool_mtp_boundary(s->engine, &native_tools, saw_tool_start || in_tool_call,
                                     &text, think_recovery_scan_from);
        const bool speculate = may_speculate && !period && excluded_token < 0 &&
            (!tools || tool_boundary) && !(exact && (greedy_tool_syntax || nano));
        int block_max = speculate ? max_tokens - completion : 1;
        /* Thinking closure is ranked at every token once the budget is spent. */
        if (speculate && (s->mtp_exact || tool_boundary) && in_think && j->req.thinking_budget > 0) {
            int left = j->req.thinking_budget - completion;
            if (left < block_max) block_max = left > 0 ? left : 1;
        }
        if (speculate && tool_boundary && !nano && guard_reasoning && in_think) {
            int left = (loop.next_check ? loop.next_check : Q36_LOOP_MIN_TOKENS) - loop.count;
            if (left < block_max) block_max = left > 0 ? left : 1;
        }
        /* The decode worker can outlive this wait at shutdown, so the random
         * state it advances lives in the slot. */
        if (speculate && exact) {
            slot->mtp_rng = rng;
            q36_session_set_mtp_sampling(slot->session, sampling->temperature, sampling->top_k,
                                         sampling->top_p, sampling->min_p, &slot->mtp_rng);
        }
        if (speculate && !s->batched_mode) {
            ntok = q36_session_eval_speculative_argmax_with_boundary(
                slot->session, token, block_max, q36_token_eos(s->engine),
                toks, Q36_SERVER_BLOCK, tool_boundary, s->engine, err, sizeof(err));
            if (tool_boundary && ntok > 1)
                trace_event(s,trace_id,"native tool MTP block=%d",ntok);
            if (ntok < 0) {
                finish = "error";
                break;
            }
        } else {
            ntok = server_eval_tokens(s, slot, token, block_max, tools, toks, err, sizeof(err));
            if (ntok < 0) {
                finish = "error";
                break;
            }
        }

        if (!ntok) {
            finish = "error";
            snprintf(err, sizeof(err), "decode returned no tokens");
            break;
        }
        metrics->steps++;
        if (!metrics->first_token) metrics->first_token = now_sec();
        bool stop_decode = false, text_stop = false;
        int kept = 0;
        for (int ti = 0; ti < ntok && completion < max_tokens; ti++) {
            token = toks[ti];
            if (token == q36_token_eos(s->engine)) {
                if (j->req.ignore_eos) break;
                /* The next chat turn includes the closing marker. Removing
                 * a verified EOS here would replay the whole conversation. */
                if (j->req.kind == REQ_CHAT && (muse || nano || q36_engine_is_qwen4(s->engine)))
                    kept++;
                finish = "stop";
                stop_decode = true;
                break;
            }

            size_t piece_len = 0;
            char *piece;
            if (j->req.has_tools && nano)
                piece = nano_tool_piece(&native_tools,s->engine,token,show_thinking,&piece_len);
            else if (j->req.has_tools && muse)
                piece = muse_tool_piece(&native_tools, s->engine, token, show_thinking, &piece_len);
            else if (j->req.has_tools && inkling)
                piece = inkling_tool_piece(&native_tools, s->engine, token, show_thinking, &piece_len);
            else
                piece = q36_chat_stream_text(s->engine, token, show_thinking, &native_tools.chat, &piece_len);
            bool repeated_tool = j->req.repeated_inkling_call &&
                !strcmp(piece, j->req.repeated_inkling_call);
            if (repeated_tool) {
                free(piece);
                piece = xstrdup("\nStopped because the same tool call kept returning unchanged results.");
                piece_len = strlen(piece);
                trace_event(s, trace_id, "blocked repeated Inkling tool call");
            }
            completion++;
            kept++;
            q36_tokens_push(&generated_tokens, token);
            q36_session_note_output(slot->session, token);
            /* Both think markers count: they belong to the reasoning block. */
            bool reasoning = loop.thinking;
            q36_loop_note(&loop, s->engine, token, &native_tools.chat);
            metrics->reasoning += reasoning || loop.thinking;

            trace_piece(s, trace_id, piece, piece_len);
            buf_append(&text, piece, piece_len);
            bool was_thinking = thinking.inside;
            if (!qwen_tool_decode_state_is_tool(qwen_tool_tracker.decode))
                thinking_state_feed(&thinking, piece, piece_len);
            if (j->req.kind == REQ_CHAT && j->req.has_tools) {
                if (thinking.inside) {
                    qwen_tool_decode_tracker_init(&qwen_tool_tracker);
                    qwen_tool_tracker.pos = text.len;
                } else {
                    if (was_thinking) {
                        const char *end = find_tool_structural_text(text.ptr, "</think>", true);
                        qwen_tool_tracker.pos = end ? (size_t)(end + 8 - text.ptr) : text.len;
                    }
                    qwen_tool_decode_tracker_update(&qwen_tool_tracker, text.ptr, text.len);
                }
            }

            size_t stop_pos = 0, stop_len = 0;
            bool hit_stop = stop_list_find_from(&j->req.stops, text.ptr,
                                                stop_scan_from,
                                                &stop_pos, &stop_len);
            size_t stream_len = hit_stop ?
                stop_pos : stop_list_stream_safe_len(&j->req.stops, text.len);
            if (stream_len > text.len) stream_len = text.len;
            stream_len = utf8_stream_safe_len(text.ptr, plain_stream_pos,
                                              stream_len, hit_stop);
            if (!hit_stop && j->req.stops.max_len > 1) {
                const size_t hold = j->req.stops.max_len - 1;
                stop_scan_from = text.len > hold ? text.len - hold : 0;
            }

            if (j->req.stream && !structured_stream && stream_len > plain_stream_pos) {
                char *delta = xstrndup(text.ptr + plain_stream_pos, stream_len - plain_stream_pos);
                bool ok = sse_chunk(j->fd, &j->req, id, delta, NULL);
                free(delta);
                if (!ok) {
                    finish = "error";
                    snprintf(err, sizeof(err), "client stream write failed");
                    free(piece);
                    stop_decode = true;
                    break;
                }
                plain_stream_pos = stream_len;
            }
            if (j->req.stream && j->req.api == API_ANTHROPIC &&
                !anthropic_sse_stream_update(j->fd, &j->req, id,
                                             &anthropic_live, text.ptr, stream_len,
                                             false)) {
                finish = "error";
                snprintf(err, sizeof(err), "client stream write failed");
                free(piece);
                stop_decode = true;
                break;
            }
            bool stream_ok = true;
            if ((openai_live_chat || responses_live) && text.ptr) {
                /* The marker scanner must not see a possible stop suffix. */
                char saved = text.ptr[stream_len];
                text.ptr[stream_len] = 0;
                stream_ok = openai_sse_stream_update(j->fd, s, &j->req, id, &openai_live,
                                                     text.ptr, stream_len, false);
                text.ptr[stream_len] = saved;
            }
            if (stream_ok && responses_live && j->req.has_tools && (muse || inkling))
                stream_ok = responses_native_update(j->fd, s, &j->req, id, &openai_live,
                                                     &native_tools, muse, &text);
            if (!stream_ok) {
                finish = "error";
                snprintf(err, sizeof(err), "client stream write failed");
                free(piece);
                stop_decode = true;
                break;
            }
            free(piece);

            if (hit_stop) {
                (void)stop_len;
                finish = "stop";
                text.len = stop_pos;
                text.ptr[text.len] = '\0';
                q36_session_invalidate(slot->session);
                text_stop = true;
                stop_decode = true;
                break;
            }
            if (repeated_tool) {
                finish = "stop";
                q36_session_invalidate(slot->session);
                text_stop = true;
                stop_decode = true;
                break;
            }

            if (j->req.kind == REQ_CHAT && j->req.has_tools) {
                if (thinking_gates_tool_markers && thinking.inside) {
                    if (complete_tool_call_inside_thinking(
                            text.ptr, text.len, &think_recovery_scan_from)) {
                        saw_tool_start = true;
                        saw_tool_end = true;
                        finish = "tool_calls";
                        stop_decode = true;
                        server_log(Q36_LOG_WARNING,
                                   "q36-server: chat ctx=%s recovered a complete tool call "
                                   "from unclosed reasoning after %d generated tokens",
                                   ctx_span, completion);
                        trace_event(s, trace_id,
                                    "recovered complete tool call from unclosed reasoning "
                                    "after %d generated tokens",
                                    completion);
                        break;
                    }
                    tool_scan_waiting_for_think_close = true;
                    tool_scan_from = text.len;
                } else {
                    if (tool_scan_waiting_for_think_close) {
                        const char *think_end = find_tool_structural_text(text.ptr, "</think>", true);
                        tool_scan_from = think_end ?
                            (size_t)((think_end + strlen("</think>")) - text.ptr) : text.len;
                        if (tool_scan_from > text.len) tool_scan_from = text.len;
                        tool_scan_waiting_for_think_close = false;
                    }
                    if (tool_scan_from > text.len) tool_scan_from = text.len;
                    const char *tool_scan = text.ptr ? text.ptr + tool_scan_from : "";
                    bool orphan_end = false;
                    bool old_start = saw_tool_start;
                    bool old_end = saw_tool_end;
                    observe_tool_markers(&qwen_tool_tracker, tool_scan, &saw_tool_start, &saw_tool_end, &orphan_end);
                    if (orphan_end && !saw_orphan_tool_end) {
                        saw_orphan_tool_end = true;
                        server_log(Q36_LOG_WARNING,
                                   "q36-server: chat ctx=%s ignored orphan tool-call end marker after %d generated tokens",
                                   ctx_span,
                                   completion);
                        trace_event(s, trace_id,
                                    "ignored orphan tool-call end marker after %d generated tokens",
                                    completion);
                    }
                    if (saw_tool_start && !old_start) {
                        trace_event(s, trace_id, "entered tool-call block after %d generated tokens", completion);
                    }
                    if (saw_tool_end && !old_end) {
                        trace_event(s, trace_id, "closed tool-call block after %d generated tokens", completion);
                    }
                    const size_t marker_hold = 80;
                    tool_scan_from = text.len > marker_hold ? text.len - marker_hold : 0;
                }
                if (s->trace && completion >= next_tool_progress) {
                    trace_event(s, trace_id,
                                "progress gen=%d qwen_tool_start=%d qwen_tool_end=%d",
                                completion, saw_tool_start ? 1 : 0, saw_tool_end ? 1 : 0);
                    next_tool_progress += 128;
                }
            }

            if (completion >= next_decode_log) {
                log_decode_progress(j->req.kind, ctx_span, completion,
                                    j->req.has_tools,
                                    thinking.inside,
                                    saw_tool_start,
                                    saw_tool_end,
                                    decode_t0,
                                    &last_decode_log_t,
                                    &last_decode_log_completion);
                next_decode_log += 50;
            }



            bool next_greedy = qwen_tool_decode_state_is_tool(qwen_tool_tracker.decode) &&
                !qwen_tool_decode_state_uses_payload_sampling(qwen_tool_tracker.decode);
            if (ti + 1 < ntok && sampling->temperature > 0.0f &&
                next_greedy != greedy_tool_syntax) break;
        }
        if (speculate && exact) {
            rng = slot->mtp_rng;
            int next = q36_session_take_mtp_sample(slot->session);
            q36_session_set_mtp_sampling(slot->session, 0, 0, 0, 0, NULL);
            if (next >= 0 && kept == ntok) q36_session_put_mtp_sample(slot->session, next);
        }
        if (kept < ntok && !text_stop && strcmp(finish, "error")) {
            server_inference_lock(s);
            q36_session_rewind(slot->session, block_start + kept);
            bool ok = q36_session_pos(slot->session) == block_start + kept;
            pthread_mutex_unlock(&s->inference_mu);
            if (!ok) {
                finish = "error";
                snprintf(err, sizeof(err), "failed to restore speculative boundary");
                stop_decode = true;
            }
        }
        if (stop_decode) break;
    }

    server_generation_leave(s);
    metrics->decode_end = now_sec();
    metrics->output = completion;
    if (g_stop_requested && strcmp(finish, "error") != 0) {
        finish = "error";
        snprintf(err, sizeof(err), "shutdown requested");
    }

    if (saw_tool_start && !saw_tool_end && strcmp(finish, "error"))
        trace_event(s, trace_id, "incomplete tool: finish=%s generated=%d limit=%d context_room=%d",
                    finish, completion, j->req.max_tokens, room);

    if (completion > last_decode_log_completion) {
        log_decode_progress(j->req.kind, ctx_span, completion,
                            j->req.has_tools,
                            thinking.inside,
                            saw_tool_start,
                            saw_tool_end,
                            decode_t0,
                            &last_decode_log_t,
                            &last_decode_log_completion);
    }

    if (j->req.stream && !structured_stream && text.len > plain_stream_pos) {
        char *tail = xstrndup(text.ptr + plain_stream_pos, text.len - plain_stream_pos);
        if (!sse_chunk(j->fd, &j->req, id, tail, NULL)) finish = "error";
        free(tail);
    }

    if (responses_live && !openai_sse_stream_update(j->fd, s, &j->req, id, &openai_live,
                                                    text.ptr, text.len, true))
        finish = "error";

    tool_calls parsed_calls = {0};
    char *parsed_content = NULL;
    char *parsed_reasoning = NULL;
    const char *final_finish = finish;
    bool recovered_tool_parse_failure = false;
    if (j->req.kind == REQ_CHAT) {
        bool parsed_ok = parse_generated_message_for_response(
            text.ptr ? text.ptr : "",
            q36_think_mode_enabled(j->req.think_mode),
            &j->req.tool_orders,
            j->req.has_tools,
            saw_tool_start,
            &final_finish,
            err,
            sizeof(err),
            &parsed_content,
            &parsed_reasoning,
            &parsed_calls,
            &recovered_tool_parse_failure);
        if (!parsed_ok && recovered_tool_parse_failure) {
            server_log(Q36_LOG_WARNING,
                       "q36-server: chat ctx=%s invalid tool call returned as assistant text finish=%s",
                       ctx_span,
                       final_finish);
            trace_event(s, trace_id,
                        "invalid tool call returned as assistant text finish=%s",
                        final_finish);
        }
        if (parsed_calls.len) {
            if (openai_live_chat || responses_live) apply_openai_stream_tool_ids(&parsed_calls, &openai_live);
            assign_tool_call_ids(s, &parsed_calls, j->req.api);
            /* Known tool IDs can replay Qwen's empty thinking prelude exactly,
             * preserving recurrent and vision state without a full rebuild. */
            parsed_calls.replay_empty_think = !s->disable_exact_tool_replay &&
                !q36_think_mode_enabled(j->req.think_mode);
            /* The parser sees synthetic XML. Inkling can also generate a
             * hidden thinking frame even when reasoning output is off. */
            bool hidden_inkling = inkling && !show_thinking && parsed_calls.len == 1 &&
                                  !text_has_trimmed_content(parsed_content);
            if ((muse || hidden_inkling) && !s->disable_exact_tool_replay && j->req.preserve_thinking) {
                free(parsed_calls.raw_tool_text);
                parsed_calls.raw_tool_text=render_tokens_text(s->engine,&generated_tokens,NULL);
            }
            if (j->req.api == API_RESPONSES &&
                (!strcmp(finish, "error") ||
                 (responses_live && !responses_previews_match(&openai_live.responses, &parsed_calls)))) {
                tool_calls_free(&parsed_calls);
                final_finish = "error";
            } else {
                tool_memory_remember(s, &parsed_calls);
                final_finish = "tool_calls";
            }
        }
    }
    log_tool_calls_summary(ctx_span, &parsed_calls);
    metrics->outcome = final_finish;

    trace_finish(s, trace_id, &j->req, final_finish, completion,
                 saw_tool_start, saw_tool_end,
                 parsed_content ? parsed_content : (text.ptr ? text.ptr : ""),
                 parsed_reasoning, &parsed_calls, now_sec() - t0);

    if (!muse && j->req.kind == REQ_CHAT && parsed_calls.len) {
        canonicalize_tool_checkpoint(s, slot, j, ctx_span, trace_id,
                                     parsed_content ? parsed_content : "",
                                     parsed_reasoning, &parsed_calls);
    } else if (!muse && !parsed_calls.len &&
               should_canonicalize_thinking_checkpoint(&j->req, &thinking, final_finish)) {
        canonicalize_thinking_checkpoint(s, slot, j, ctx_span, trace_id,
                                         parsed_content ? parsed_content : "");
    }

    slot_remember_vision_tools(s, slot, &j->req, &parsed_calls);

    if (j->req.stream) {
        bool response_ok = true;
        if (j->req.api == API_RESPONSES) {
            response_ok = responses_sse_finish(
                j->fd, &j->req, id, &openai_live.responses,
                parsed_content ? parsed_content : (text.ptr ? text.ptr : ""),
                parsed_reasoning, &parsed_calls, final_finish,
                prompt_tokens, completion);
        } else if (j->req.api == API_ANTHROPIC) {
            response_ok = anthropic_sse_finish_live(j->fd, &j->req, id, &anthropic_live,
                                                    text.ptr ? text.ptr : "", text.len,
                                                    &parsed_calls, final_finish, completion);
        } else if (openai_live_chat) {
            response_ok = openai_sse_finish_live(j->fd, s, &j->req, id, &openai_live,
                                                 text.ptr ? text.ptr : "", text.len,
                                                 &parsed_calls, final_finish,
                                                 prompt_tokens, completion);
        } else if (structured_stream) {
            response_ok = sse_chat_finish(j->fd, &j->req, id,
                                          parsed_content ? parsed_content : (text.ptr ? text.ptr : ""),
                                          parsed_reasoning,
                                          &parsed_calls, final_finish,
                                          prompt_tokens, completion);
        } else {
            response_ok = sse_chunk(j->fd, &j->req, id, NULL, final_finish) &&
                          sse_done(j->fd, &j->req, id, prompt_tokens, completion);
        }
        if (!response_ok) {
            server_log(Q36_LOG_DEFAULT,
                       "q36-server: %s ctx=%s final stream failed",
                       j->req.kind == REQ_CHAT ? "chat" : "completion",
                       ctx_span);
        }
    } else if (j->req.api == API_RESPONSES) {
        responses_final_response(
            j->fd, &j->req, id,
            parsed_content ? parsed_content : (text.ptr ? text.ptr : ""),
            parsed_reasoning, &parsed_calls, final_finish,
            prompt_tokens, completion);
    } else if (j->req.api == API_ANTHROPIC) {
        anthropic_final_response(j->fd, &j->req, id,
                                 parsed_content ? parsed_content : (text.ptr ? text.ptr : ""),
                                 parsed_reasoning,
                                 &parsed_calls, final_finish,
                                 prompt_tokens, completion);
    } else {
        final_response(j->fd, &j->req, id,
                       parsed_content ? parsed_content : (text.ptr ? text.ptr : ""),
                       parsed_reasoning,
                       &parsed_calls, final_finish,
                       prompt_tokens, completion);
    }
    if (j->req.kind == REQ_CHAT && j->req.has_tools) {
        char flags[80];
        log_flags(flags, sizeof(flags),
                  true,
                  thinking.inside,
                  saw_tool_start,
                  saw_tool_end);
        if (!strcmp(final_finish, "error") && err[0]) {
            server_log(Q36_LOG_GENERATION,
                       "q36-server: chat ctx=%s gen=%d%s%s finish=%s error=\"%s\" %.3fs",
                       ctx_span,
                       completion,
                       flags[0] ? " " : "",
                       flags,
                       final_finish,
                       err,
                       now_sec() - t0);
        } else {
            server_log(Q36_LOG_GENERATION,
                       "q36-server: chat ctx=%s gen=%d%s%s finish=%s %.3fs",
                       ctx_span,
                       completion,
                       flags[0] ? " " : "",
                       flags,
                       final_finish,
                       now_sec() - t0);
        }
    } else {
        char flags[80];
        log_flags(flags, sizeof(flags),
                  j->req.has_tools,
                  thinking.inside,
                  false,
                  false);
        if (!strcmp(final_finish, "error") && err[0]) {
            server_log(Q36_LOG_GENERATION,
                       "q36-server: %s ctx=%s gen=%d%s%s finish=%s error=\"%s\" %.3fs",
                       j->req.kind == REQ_CHAT ? "chat" : "completion",
                       ctx_span,
                       completion,
                       flags[0] ? " " : "",
                       flags,
                       final_finish,
                       err,
                       now_sec() - t0);
        } else {
            server_log(Q36_LOG_GENERATION,
                       "q36-server: %s ctx=%s gen=%d%s%s finish=%s %.3fs",
                       j->req.kind == REQ_CHAT ? "chat" : "completion",
                       ctx_span,
                       completion,
                       flags[0] ? " " : "",
                       flags,
                       final_finish,
                       now_sec() - t0);
        }
    }
    free(parsed_content);
    free(parsed_reasoning);
    tool_calls_free(&parsed_calls);
    openai_stream_free(&openai_live);
    buf_free(&text);
    native_tool_reset(&native_tools);
    q36_tokens_free(&generated_tokens);
    q36_tokens_free(&effective_prompt);
}

static int job_slot_score_values(bool busy, bool assigned,
                                 int common, int live) {
    if (busy || assigned) return INT_MIN;
    if (common == live && live > 0) return INT_MAX / 2 + live;
    return common;
}

/* With equal reuse, replace the session that is cheapest to rebuild. */
static bool job_slot_better(int score, int live, int best_score, int best_live) {
    return score > best_score || (score != INT_MIN && score == best_score && live < best_live);
}

/* Clients can resend sampled text with different token boundaries. The request
 * will still extend this session, as in live_text_prefix_prompt(). */
static bool slot_live_text_matches(server_slot *slot, const request *r) {
    const q36_tokens *live = q36_session_tokens(slot->session);
    if (!r->prompt_text || !live || live->len <= 0 ||
        !q36_session_vision_prefix_matches(slot->session, r->images, r->image_count)) return false;
    size_t len = 0;
    char *text = render_tokens_text(slot->srv->engine, live, &len);
    bool match = byte_prefix_match(r->prompt_text, strlen(r->prompt_text), text, len);
    free(text);
    return match;
}

static int job_slot_score(server_slot *slot, const job *j) {
    if (!slot || !j) return INT_MIN;
    if (slot->busy || slot->assigned) return INT_MIN;
    if (slot_pending_matches(slot, &j->req)) return INT_MAX;
    const request *r = &j->req;
    int common;
    if (q36_engine_is_muse(slot->srv->engine) || q36_engine_is_inkling(slot->srv->engine) ||
        q36_engine_is_qwen4(slot->srv->engine) || q36_engine_is_nemochonk(slot->srv->engine))
        common = q36_session_prefix(slot->session, &r->prompt, r->images, r->image_count).reusable;
    else
        common = q36_session_vision_prefix_matches(slot->session, r->images, r->image_count) ?
                 q36_session_common_prefix(slot->session, &r->prompt) : 0;
    const int live = q36_session_pos(slot->session);
    if (common < live && slot_live_text_matches(slot, r)) common = live;
    return job_slot_score_values(false, false, common, live);
}

static void dispatch_jobs_locked(server *s) {
    if (!s || !s->batched_mode) return;
    for (;;) {
        job *chosen = NULL, *chosen_prev = NULL;
        server_slot *chosen_slot = NULL;
        job *prev = NULL;
        for (job *j = s->head; j; prev = j, j = j->next) {
            int best_score = INT_MIN, best_live = 0;
            server_slot *best = NULL;
            for (int i = 0; i < s->slot_count; i++) {
                int score = job_slot_score(&s->slots[i], j);
                /* A busy slot's session belongs to its worker. */
                int live = score == INT_MIN ? 0 : q36_session_pos(s->slots[i].session);
                if (job_slot_better(score, live, best_score, best_live)) {
                    best_score = score;
                    best_live = live;
                    best = &s->slots[i];
                }
            }
            if (best) {
                chosen = j;
                chosen_prev = prev;
                chosen_slot = best;
                break;
            }
        }
        if (!chosen) break;
        if (chosen_prev) chosen_prev->next = chosen->next;
        else s->head = chosen->next;
        if (s->tail == chosen) s->tail = chosen_prev;
        chosen->next = NULL;
        chosen_slot->assigned = chosen;
        chosen_slot->busy = true;
        pthread_cond_broadcast(&s->cv);
    }
}

static bool enqueue(server *s, job *j) {
    pthread_mutex_lock(&s->mu);
    if (s->stopping) {
        pthread_mutex_unlock(&s->mu);
        return false;
    }
    j->req.metrics.queued = now_sec();
    metrics_waiting(&s->metrics, 1);
    if (s->tail) s->tail->next = j; else s->head = j;
    s->tail = j;
    if (s->batched_mode) {
        dispatch_jobs_locked(s);
        pthread_cond_broadcast(&s->cv);
    } else {
        pthread_cond_signal(&s->cv);
    }
    pthread_mutex_unlock(&s->mu);
    return true;
}

/* Drop a request whose client left. False once a session has taken it. */
static bool queue_remove(server *s, job *j) {
    pthread_mutex_lock(&s->mu);
    job *prev = NULL, *at = s->head;
    while (at && at != j) { prev = at; at = at->next; }
    if (at) {
        if (prev) prev->next = j->next; else s->head = j->next;
        if (s->tail == j) s->tail = prev;
        j->next = NULL;
    }
    pthread_mutex_unlock(&s->mu);
    if (at) metrics_abandon(&s->metrics, &j->req);
    return at != NULL;
}

/* A request takes its place before it is parsed: encoding its images already
 * uses the GPU. The place covers the wait and the run. */
static bool server_queue_full_locked(const server *s) {
    return s->admitted >= s->slot_count + s->queue_max;
}

static bool server_queue_enter(server *s) {
    pthread_mutex_lock(&s->mu);
    bool ok = !server_queue_full_locked(s);
    if (ok) s->admitted++;
    pthread_mutex_unlock(&s->mu);
    return ok;
}

static void server_queue_leave(server *s) {
    pthread_mutex_lock(&s->mu);
    s->admitted--;
    pthread_mutex_unlock(&s->mu);
}

static job *dequeue(server *s) {
    pthread_mutex_lock(&s->mu);
    while (!s->head && !s->stopping) pthread_cond_wait(&s->cv, &s->mu);
    if (!s->head) {
        pthread_mutex_unlock(&s->mu);
        return NULL;
    }
    job *j = s->head;
    s->head = j->next;
    if (!s->head) s->tail = NULL;
    pthread_mutex_unlock(&s->mu);
    j->next = NULL;
    return j;
}

static void run_job(server *s, server_slot *slot, job *j) {
    request_metrics *m = &j->req.metrics;
    m->started = now_sec();
    metrics_start(&s->metrics);
    q36_session_set_cancel(slot->session, job_cancelled, j);
    generate_job(s, slot, j);
    q36_session_set_cancel(slot->session, NULL, NULL);
    if (!m->outcome || !strcmp(m->outcome, "error")) {
        /* A failed write can notice a closed socket before the cancel poll. */
        pthread_mutex_lock(&j->mu);
        bool gone = job_disconnected_locked(j);
        pthread_mutex_unlock(&j->mu);
        m->outcome = gone && !g_stop_requested ? "cancelled" : "error";
    }
    metrics_finish(&s->metrics, &j->req, now_sec());
    pthread_mutex_lock(&j->mu);
    j->done = true;
    pthread_cond_signal(&j->cv);
    pthread_mutex_unlock(&j->mu);
}

static void *worker_main(void *arg) {
    server *s = arg;
    for (;;) {
        job *j = dequeue(s);
        if (!j) break;
        run_job(s, &s->slots[0], j);
    }
    return NULL;
}

static void *slot_worker_main(void *arg) {
    server_slot *slot = arg;
    server *s = slot->srv;
    for (;;) {
        pthread_mutex_lock(&s->mu);
        while (!slot->assigned && (!s->stopping || s->head))
            pthread_cond_wait(&s->cv, &s->mu);
        if (!slot->assigned && s->stopping && !s->head) {
            pthread_mutex_unlock(&s->mu);
            break;
        }
        job *j = slot->assigned;
        slot->assigned = NULL;
        pthread_mutex_unlock(&s->mu);

        run_job(s, slot, j);

        pthread_mutex_lock(&s->mu);
        slot->busy = false;
        dispatch_jobs_locked(s);
        pthread_mutex_unlock(&s->mu);
    }
    return NULL;
}

typedef struct {
    char method[8];
    char path[256];
    buf raw;            /* Headers, and any body bytes that came with them. */
    size_t header_len;
    char *body;
    size_t body_len;    /* Declared by the client; body is set once it is read. */
    double deadline;    /* Sending a byte now and then must not hold a thread. */
} http_request;

static void http_request_free(http_request *r) {
    buf_free(&r->raw);
    free(r->body);
    memset(r, 0, sizeof(*r));
}

static ssize_t header_end(const char *p, size_t n) {
    for (size_t i = 3; i < n; i++) {
        if (p[i - 3] == '\r' && p[i - 2] == '\n' && p[i - 1] == '\r' && p[i] == '\n') return (ssize_t)(i + 1);
    }
    for (size_t i = 1; i < n; i++) {
        if (p[i - 1] == '\n' && p[i] == '\n') return (ssize_t)(i + 1);
    }
    return -1;
}

/* Return the trimmed value of the first header with this name, or NULL. */
static const char *header_value(const char *h, size_t n, const char *name, size_t *len_out) {
    const size_t name_len = strlen(name);
    const char *p = h, *end = h + n;
    while (p < end) {
        const char *line = p;
        while (p < end && *p != '\n') p++;
        const char *stop = p;
        if (p < end) p++;
        if ((size_t)(stop - line) <= name_len || line[name_len] != ':' ||
            strncasecmp(line, name, name_len)) continue;
        const char *v = line + name_len + 1;
        while (v < stop && isspace((unsigned char)*v)) v++;
        while (stop > v && isspace((unsigned char)stop[-1])) stop--;
        *len_out = (size_t)(stop - v);
        return v;
    }
    *len_out = 0;
    return NULL;
}

static long content_length(const char *h, size_t n) {
    size_t len;
    const char *v = header_value(h, n, "Content-Length", &len);
    return v ? strtol(v, NULL, 10) : 0;
}

/* The socket is still blocking. An idle upload can be retried safely, while a
 * malformed request or an early EOF remains a client error. */
static int http_read_error(ssize_t n, size_t received) {
    if (n >= 0 || (errno != EAGAIN && errno != EWOULDBLOCK && errno != ETIMEDOUT)) return 400;
    if (received) server_log(Q36_LOG_DEFAULT,
                             "q36-server: request timed out after %zu bytes", received);
    return 408;
}

static ssize_t http_recv(int fd, const http_request *r, void *dst, size_t len) {
    if (now_sec() > r->deadline) {
        errno = ETIMEDOUT;
        return -1;
    }
    return recv(fd, dst, len, 0);
}

/* Both readers return zero on success or the HTTP error to send. The caller
 * can refuse a request between them, before its body takes any memory. */
static int read_http_headers(int fd, http_request *r) {
    const size_t max_header = 64 * 1024;
    const size_t max_body = 64 * 1024 * 1024;
    buf *b = &r->raw;
    ssize_t hend = -1;

    r->deadline = now_sec() + Q36_SERVER_RECV_TIMEOUT_SEC;
    while (hend < 0 && b->len < max_header) {
        char tmp[4096];
        ssize_t n = http_recv(fd, r, tmp, sizeof(tmp));
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) return http_read_error(n, b->len);
        buf_append(b, tmp, (size_t)n);
        hend = header_end(b->ptr, b->len);
    }
    if (hend < 0) return 400;
    r->header_len = (size_t)hend;

    char line[512];
    size_t i = 0;
    while (i < b->len && b->ptr[i] != '\n' && i + 1 < sizeof(line)) {
        line[i] = b->ptr[i];
        i++;
    }
    line[i] = '\0';
    if (sscanf(line, "%7s %255s", r->method, r->path) != 2) return 400;
    char *q = strchr(r->path, '?');
    if (q) *q = '\0';

    long clen = content_length(b->ptr, r->header_len);
    if (clen < 0 || (size_t)clen > max_body) return 400;
    r->body_len = (size_t)clen;
    r->deadline = now_sec() + Q36_SERVER_RECV_TIMEOUT_SEC + (double)clen / Q36_SERVER_UPLOAD_MIN_RATE;
    return 0;
}

static int read_http_body(int fd, http_request *r) {
    size_t got = r->raw.len - r->header_len;
    if (got > r->body_len) got = r->body_len;
    r->body = xmalloc(r->body_len + 1);
    memcpy(r->body, r->raw.ptr + r->header_len, got);
    while (got < r->body_len) {
        ssize_t n = http_recv(fd, r, r->body + got, r->body_len - got);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) return http_read_error(n, r->header_len + got);
        got += (size_t)n;
    }
    r->body[r->body_len] = '\0';
    buf_free(&r->raw);
    return 0;
}

/* =========================================================================
 * API Keys.
 * =========================================================================
 *
 * Same options, headers and error as llama.cpp's server.
 */

static void api_keys_add(api_keys *k, const char *s, size_t n) {
    while (n && isspace((unsigned char)*s)) { s++; n--; }
    while (n && isspace((unsigned char)s[n - 1])) n--;
    if (!n) return;
    k->v = xrealloc(k->v, (size_t)(k->len + 1) * sizeof(*k->v));
    k->v[k->len++] = xstrndup(s, n);
}

static void api_keys_add_list(api_keys *k, const char *list) {
    for (;;) {
        size_t n = strcspn(list, ",");
        api_keys_add(k, list, n);
        if (!list[n]) return;
        list += n + 1;
    }
}

/* One key per line; # starts a comment line. */
static bool api_keys_add_file(api_keys *k, const char *path, char *err, size_t errlen) {
    FILE *fp = fopen(path, "r");
    if (!fp) {
        snprintf(err, errlen, "cannot open API key file %s: %s", path, strerror(errno));
        return false;
    }
    struct stat st;
    if (fstat(fileno(fp), &st) == 0 && (st.st_mode & (S_IRWXG | S_IRWXO)))
        server_log(Q36_LOG_DEFAULT, "q36-server: warning: other users may be able to read %s; run chmod 600 on it", path);
    char *line = NULL;
    size_t cap = 0;
    ssize_t n;
    bool ok = true;
    errno = 0;
    while (ok && (n = getline(&line, &cap, fp)) >= 0) {
        /* A UTF-16 file would otherwise yield one-letter keys. */
        ok = !memchr(line, '\0', (size_t)n);
        if (ok && line[0] != '#') api_keys_add(k, line, (size_t)n);
    }
    if (!ok) snprintf(err, errlen, "API key file %s is not plain text", path);
    else if (ferror(fp)) {
        snprintf(err, errlen, "cannot read API key file %s: %s", path, strerror(errno));
        ok = false;
    }
    free(line);
    fclose(fp);
    return ok;
}

static void api_keys_free(api_keys *k) {
    for (int i = 0; i < k->len; i++) free(k->v[i]);
    free(k->v);
    memset(k, 0, sizeof(*k));
}

/* The time taken depends on what the client sent, not on how much matches. */
static bool api_keys_match(const api_keys *k, const char *given, size_t n) {
    bool match = false;
    for (int i = 0; i < k->len; i++) {
        const char *key = k->v[i];
        const size_t len = strlen(key);
        volatile unsigned diff = len != n;
        for (size_t j = 0; j < n; j++) diff |= (unsigned char)(given[j] ^ key[j < len ? j : 0]);
        match |= diff == 0;
    }
    return match;
}

static bool http_request_authorized(const api_keys *k, const http_request *r) {
    if (!k->len) return true;
    size_t n;
    const char *v = header_value(r->raw.ptr, r->header_len, "Authorization", &n);
    if (!n) v = header_value(r->raw.ptr, r->header_len, "X-Api-Key", &n);
    if (n > 7 && !strncasecmp(v, "Bearer ", 7)) {
        v += 7;
        n -= 7;
        while (n && *v == ' ') { v++; n--; }
    }
    return n && api_keys_match(k, v, n);
}

/* Refuse a request whose body may still be unread, in the API's own error format.
 * Closing at once would reset the connection and could lose the reply, so
 * discard what the client is still sending for a few seconds. */
static void http_refuse(int fd, const http_request *r, int code, const char *type,
                        const char *msg, const char *extra) {
    buf b = {0};
    const bool anthropic = !strcmp(r->path, "/v1/messages");
    buf_puts(&b, anthropic ? "{\"type\":\"error\",\"error\":{\"message\":" : "{\"error\":{\"message\":");
    json_escape(&b, msg);
    buf_printf(&b, ",\"type\":\"%s\"", type);
    if (!anthropic) buf_printf(&b, ",\"code\":%d", code);
    buf_puts(&b, "}}\n");
    bool ok = http_response_with(fd, code, "application/json", extra, b.ptr);
    buf_free(&b);
    size_t got = r->body ? r->body_len : r->raw.len - r->header_len;
    if (!ok || shutdown(fd, SHUT_WR)) return;
    const double deadline = now_sec() + 5;
    while (got < r->body_len && !g_stop_requested) {
        char tmp[8192];
        struct pollfd p = {.fd = fd, .events = POLLIN};
        double left = deadline - now_sec();
        if (left <= 0 || poll(&p, 1, (int)(left * 1000) + 1) <= 0) return;
        ssize_t n = recv(fd, tmp, sizeof(tmp), 0);
        if (n <= 0) return;
        got += (size_t)n;
    }
}

typedef struct {
    server *srv;
    int fd;
} client_arg;

static void append_model_json_values(buf *b, int ctx, int default_tokens, q36_engine *engine) {
    const int max_completion = default_tokens < ctx ? default_tokens : ctx;
    buf_puts(b, "{\"id\":");
    json_escape(b, q36_engine_model_name(engine));
    buf_puts(b, ",\"object\":\"model\",\"created\":1767225600,"
                "\"owned_by\":\"q36.c\",\"name\":");
    json_escape(b, q36_engine_model_display_name(engine));
    buf_printf(b,
        ","
        "\"context_length\":%d,"
        "\"top_provider\":{"
            "\"context_length\":%d,"
            "\"max_completion_tokens\":%d,"
            "\"is_moderated\":false},"
        "\"supported_parameters\":["
            "\"tools\",\"tool_choice\","
            "\"max_tokens\","
            "\"temperature\","
            "\"top_p\","
            "\"top_k\","
            "\"min_p\","
            "\"ignore_eos\","
            "\"presence_penalty\","
            "\"frequency_penalty\","
            "\"stop\","
            "\"seed\","
            "\"stream\","
            "\"think\",\"thinking\",\"enable_thinking\","
            "\"chat_template_kwargs\",\"reasoning\","
            "\"reasoning_effort\"]}",
        ctx,
        ctx,
        max_completion);
}

static void append_model_json(buf *b, const server *s) {
    append_model_json_values(b, q36_session_ctx(s->session), s->default_tokens, s->engine);
}

static bool send_model(server *s, int fd) {
    buf b = {0};
    append_model_json(&b, s);
    buf_putc(&b, '\n');
    bool ok = http_response(fd, 200, "application/json", b.ptr);
    buf_free(&b);
    return ok;
}

static bool send_metrics(server *s, int fd) {
    buf b = {0};
    append_metrics(&b, &s->metrics, q36_engine_model_name(s->engine), s->slot_count,
                   q36_session_ctx(s->session));
    bool ok = http_response(fd, 200, "text/plain; version=0.0.4; charset=utf-8", b.ptr);
    buf_free(&b);
    return ok;
}

static bool send_models(server *s, int fd) {
    buf b = {0};
    buf_puts(&b, "{\"object\":\"list\",\"data\":[");
    append_model_json(&b, s);
    buf_puts(&b, "]}\n");
    bool ok = http_response(fd, 200, "application/json", b.ptr);
    buf_free(&b);
    return ok;
}

static void client_done(server *s) {
    pthread_mutex_lock(&s->mu);
    if (s->clients > 0) s->clients--;
    pthread_cond_broadcast(&s->clients_cv);
    pthread_mutex_unlock(&s->mu);
}

static void set_client_socket_nonblocking(int fd);

/* Something a stranger can trigger at will must not fill the log. */
static bool log_due(double *last) {
    const double now = now_sec();
    if (*last && now - *last < 10) return false;
    *last = now;
    return true;
}

static void server_unauthorized(server *s) {
    pthread_mutex_lock(&s->metrics.mu);
    unsigned long long total = ++s->metrics.unauthorized;
    bool due = log_due(&s->unauthorized_logged);
    pthread_mutex_unlock(&s->metrics.mu);
    if (due) server_log(Q36_LOG_DEFAULT, "q36-server: unauthorized: invalid API key (%llu so far)", total);
}

/* Reserve memory for a body before reading it. */
static bool server_upload_begin(server *s, size_t bytes) {
    pthread_mutex_lock(&s->mu);
    bool ok = bytes <= Q36_SERVER_UPLOAD_BYTES - s->upload_bytes;
    if (ok) s->upload_bytes += bytes;
    pthread_mutex_unlock(&s->mu);
    return ok;
}

static void server_upload_end(server *s, size_t *bytes) {
    pthread_mutex_lock(&s->mu);
    s->upload_bytes -= *bytes;
    pthread_mutex_unlock(&s->mu);
    *bytes = 0;
}

/* 503 means that the server is busy; clients read 429 as a limit on their key
 * and may give up on it. Anthropic uses 529. */
static void server_refuse_busy(server *s, int fd, const http_request *r, const char *why) {
    char msg[128];
    snprintf(msg, sizeof(msg), "Server is overloaded: %s", why);
    pthread_mutex_lock(&s->mu);
    bool due = log_due(&s->busy_logged);
    pthread_mutex_unlock(&s->mu);
    if (due) server_log(Q36_LOG_DEFAULT, "q36-server: request refused: %s", why);
    http_refuse(fd, r, strcmp(r->path, "/v1/messages") ? 503 : 529, "overloaded_error", msg,
                "Retry-After: 5\r\n");
}

static void server_refuse_queue(server *s, int fd, const http_request *r) {
    char why[64] = "all sessions are busy";
    if (s->queue_max) snprintf(why, sizeof(why), "%d requests are already waiting", s->queue_max);
    pthread_mutex_lock(&s->metrics.mu);
    s->metrics.queue_full++;
    pthread_mutex_unlock(&s->metrics.mu);
    server_refuse_busy(s, fd, r, why);
}

/* Leave new connections in the kernel's queue while too many are open. */
static void server_client_enter(server *s) {
    pthread_mutex_lock(&s->mu);
    while (s->clients >= s->max_clients && !g_stop_requested) {
        struct timespec until;
        clock_gettime(CLOCK_REALTIME, &until);
        until.tv_sec++;     /* The stop signal cannot wake this wait. */
        pthread_cond_timedwait(&s->clients_cv, &s->mu, &until);
    }
    s->clients++;
    pthread_mutex_unlock(&s->mu);
}

static void server_wait_job_locked(server *s, job *j) {
    while (!j->done) {
        /* A tool-only vision continuation needs the slot's context check before
         * committing a 200 response. Other streams have passed validation and
         * get headers and pings from here until a session answers. */
        if (!j->responding) {
            if (j->req.stream && !j->req.continuation_count) job_cancelled_locked(j);
            else job_disconnected_locked(j);
            if (j->disconnected && queue_remove(s, j)) break;
        }
        struct timespec until;
        clock_gettime(CLOCK_REALTIME, &until);
        until.tv_sec++;
        pthread_cond_timedwait(&j->cv, &j->mu, &until);
    }
}

static void *client_main(void *arg) {
    client_arg *ca = arg;
    server *s = ca->srv;
    int fd = ca->fd;
    free(ca);

    http_request hr = {0};
    size_t upload = 0;
    bool admitted = false;
    int status = read_http_headers(fd, &hr);
    if (status) goto unreadable;

    if (!strcmp(hr.method, "OPTIONS")) {
        http_response(fd, 200, "text/plain", "");
        http_request_free(&hr);
        goto done;
    }
    if (!strcmp(hr.method, "GET") && (!strcmp(hr.path, "/health") || !strcmp(hr.path, "/v1/health"))) {
        http_response(fd, 200, "application/json", "{\"status\":\"ok\"}\n");
        http_request_free(&hr);
        goto done;
    }
    if (!http_request_authorized(&s->keys, &hr)) {
        server_unauthorized(s);
        http_refuse(fd, &hr, 401, "authentication_error", "Invalid API Key",
                    "WWW-Authenticate: Bearer\r\n");
        http_request_free(&hr);
        goto done;
    }

    if (!strcmp(hr.method, "GET") && !strcmp(hr.path, "/v1/models")) {
        send_models(s, fd);
        http_request_free(&hr);
        goto done;
    }
    if (!strcmp(hr.method, "GET") && !strcmp(hr.path, "/metrics")) {
        send_metrics(s, fd);
        http_request_free(&hr);
        goto done;
    }
    char model_path[320];
    snprintf(model_path, sizeof(model_path), "/v1/models/%s",
             q36_engine_model_name(s->engine));
    if (!strcmp(hr.method, "GET") && !strcmp(hr.path, model_path)) {
        send_model(s, fd);
        http_request_free(&hr);
        goto done;
    }

    int endpoint = 0;
    while (endpoint < ENDPOINT_COUNT && strcmp(hr.path, endpoint_paths[endpoint])) endpoint++;
    if (strcmp(hr.method, "POST") || endpoint == ENDPOINT_COUNT) {
        http_refuse(fd, &hr, 404, "invalid_request_error", "unknown endpoint", "");
        http_request_free(&hr);
        goto done;
    }
    pthread_mutex_lock(&s->mu);
    bool full = server_queue_full_locked(s);
    pthread_mutex_unlock(&s->mu);
    if (full) {
        server_refuse_queue(s, fd, &hr);
        http_request_free(&hr);
        goto done;
    }
    if (!server_upload_begin(s, hr.body_len)) {
        server_refuse_busy(s, fd, &hr, "too many uploads at once");
        http_request_free(&hr);
        goto done;
    }
    upload = hr.body_len;
    status = read_http_body(fd, &hr);
    if (status) goto unreadable;
    admitted = server_queue_enter(s);
    if (!admitted) {
        server_refuse_queue(s, fd, &hr);
        http_request_free(&hr);
        goto done;
    }

    request req;
    char err[160];
    bool ok = false;
    const int ctx_size = q36_session_ctx(s->session);
    if (endpoint == ENDPOINT_MESSAGES) {
        ok = parse_anthropic_request(s->engine, s, hr.body, s->default_tokens,
                                     ctx_size, &req, err, sizeof(err));
    } else if (endpoint == ENDPOINT_RESPONSES) {
        ok = parse_responses_request(s->engine, s, hr.body, s->default_tokens,
                                     ctx_size, &req, err, sizeof(err));
    } else if (endpoint == ENDPOINT_CHAT) {
        ok = parse_chat_request(s->engine, s, hr.body, s->default_tokens,
                                ctx_size, &req, err, sizeof(err));
    } else {
        ok = parse_completion_request(s->engine, hr.body, s->default_tokens,
                                      ctx_size, &req, err, sizeof(err));
    }
    if (ok && s->trace) req.raw_body = xstrndup(hr.body, hr.body_len);
    http_request_free(&hr);
    server_upload_end(s, &upload);
    if (!ok) {
        metrics_reject(&s->metrics, endpoint);
        http_error(fd, 400, err);
        goto done;
    }
    if (request_exceeds_context(&req, ctx_size)) {
        metrics_reject(&s->metrics, endpoint);
        http_error_context_length_exceeded(fd, &req, req.prompt.len, ctx_size);
        request_free(&req);
        goto done;
    }

    set_client_socket_nonblocking(fd);
    job j;
    memset(&j, 0, sizeof(j));
    j.fd = fd;
    j.req = req;
    pthread_mutex_init(&j.mu, NULL);
    pthread_cond_init(&j.cv, NULL);

    pthread_mutex_lock(&j.mu);
    if (!enqueue(s, &j)) {
        pthread_mutex_unlock(&j.mu);
        metrics_reject(&s->metrics, endpoint);
        http_error(fd, 503, "server shutting down");
        pthread_cond_destroy(&j.cv);
        pthread_mutex_destroy(&j.mu);
        request_free(&j.req);
        goto done;
    }
    server_wait_job_locked(s, &j);
    pthread_mutex_unlock(&j.mu);

    pthread_cond_destroy(&j.cv);
    pthread_mutex_destroy(&j.mu);
    request_free(&j.req);
    goto done;
unreadable:
    http_error(fd, status, status == 408 ? "request timed out" : "bad HTTP request");
    http_request_free(&hr);
done:
    server_upload_end(s, &upload);
    if (admitted) server_queue_leave(s);
    close(fd);
    client_done(s);
    return NULL;
}

static int listen_on(const char *host, int port) {
    int fd = socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) return -1;
    int yes = 1;
    setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &yes, sizeof(yes));

    struct sockaddr_in sa;
    memset(&sa, 0, sizeof(sa));
    sa.sin_family = AF_INET;
    sa.sin_port = htons((uint16_t)port);
    if (!strcmp(host, "localhost")) host = "127.0.0.1";
    if (inet_pton(AF_INET, host, &sa.sin_addr) != 1) {
        close(fd);
        errno = EINVAL;
        return -1;
    }
    if (bind(fd, (struct sockaddr *)&sa, sizeof(sa)) != 0) {
        close(fd);
        return -1;
    }
    if (listen(fd, 128) != 0) {
        close(fd);
        return -1;
    }
    return fd;
}

static void configure_client_socket(int fd) {
    /* Allow a brief network outage during transcript upload. */
    struct timeval tv = {.tv_sec = Q36_SERVER_RECV_TIMEOUT_SEC};
    setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    tv.tv_sec = Q36_SERVER_SEND_TIMEOUT_SEC;
    setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
}

static void set_client_socket_nonblocking(int fd) {
    /* The inference worker writes streaming responses itself.  Once a request is
     * queued, a blocked socket would block every other request too, so slow
     * clients are failed instead of back-pressuring the model session. */
    int flags = fcntl(fd, F_GETFL, 0);
    if (flags >= 0) (void)fcntl(fd, F_SETFL, flags | O_NONBLOCK);
}

typedef struct {
    q36_engine_options engine;
    const char *host;
    int port;
    api_keys keys;
    int ctx_size;
    int default_tokens;
    const char *trace_path;
    const char *kv_disk_dir;
    uint64_t kv_disk_space_mb;
    kv_cache_options kv_cache;
    bool kv_cache_reject_different_quant;
    bool disable_loop_escaping;
    bool disable_exact_tool_replay;
    bool mtp_opportunistic;
    int tool_memory_max_ids;
    bool enable_cors;
    int batched_sessions;
    int queue_max;
    int mixed_prefill_quantum;
    int loop_passes, loop_switch_max;
} server_config;

static int parse_int_arg(const char *s, const char *opt) {
    char *end = NULL;
    long v = strtol(s, &end, 10);
    if (!s[0] || *end || v <= 0 || v > INT_MAX) {
        server_log(Q36_LOG_DEFAULT, "q36-server: invalid value for %s: %s", opt, s);
        exit(2);
    }
    return (int)v;
}

static int parse_nonneg_int_arg(const char *s, const char *opt) {
    char *end = NULL;
    long v = strtol(s, &end, 10);
    if (!s[0] || *end || v < 0 || v > INT_MAX) {
        server_log(Q36_LOG_DEFAULT, "q36-server: invalid value for %s: %s", opt, s);
        exit(2);
    }
    return (int)v;
}

static float parse_float_arg(const char *s, const char *opt, float minv, float maxv) {
    char *end = NULL;
    float v = strtof(s, &end);
    if (!s[0] || *end || v < minv || v > maxv) {
        server_log(Q36_LOG_DEFAULT, "q36-server: invalid value for %s: %s", opt, s);
        exit(2);
    }
    return v;
}

static const char *need_arg(int *i, int argc, char **argv, const char *opt) {
    if (*i + 1 >= argc) {
        server_log(Q36_LOG_DEFAULT, "q36-server: missing value for %s", opt);
        exit(2);
    }
    return argv[++(*i)];
}

static void log_context_memory(q36_engine *engine, q36_backend backend,
                               int ctx_size, uint32_t prefill_chunk, int session_count) {
    q36_context_memory m = q36_engine_context_memory(engine, ctx_size, prefill_chunk);
    server_log(Q36_LOG_DEFAULT,
               "q36-server: context buffers %.2f MiB (ctx=%d, backend=%s, prefill_chunk=%u, raw_kv_rows=%u, compressed_kv_rows=%u)",
               (double)m.total_bytes / (1024.0 * 1024.0),
               ctx_size,
               q36_backend_name(backend),
               m.prefill_cap,
               m.raw_cap,
               m.comp_cap);
    if (session_count > 1) {
        server_log(Q36_LOG_DEFAULT,
                   "q36-server: %d resident sessions request about %.2f GiB of context buffers",
                   session_count,
                   (double)m.total_bytes * (double)session_count /
                       (1024.0 * 1024.0 * 1024.0));
    }
}

static void server_close_resources(server *s) {
    if (s->trace) {
        fclose(s->trace);
        s->trace = NULL;
    }
    server_image_cache_clear(&s->image_cache);
    kv_cache_close(&s->kv);
    tool_memory_free(&s->tool_mem);
    for (int i = 0; i < s->slot_count; i++) {
        slot_pending_clear(&s->slots[i]);
        q36_session_free(s->slots[i].session);
    }
    free(s->slot_threads);
    free(s->slots);
    api_keys_free(&s->keys);
    pthread_mutex_destroy(&s->metrics.mu);
    pthread_mutex_destroy(&s->tool_mu);
    pthread_mutex_destroy(&s->kv_mu);
    pthread_mutex_destroy(&s->inference_mu);
    pthread_mutex_destroy(&s->model_mu);
    pthread_mutex_destroy(&s->trace_mu);
    pthread_cond_destroy(&s->model_cv);
    pthread_cond_destroy(&s->clients_cv);
    pthread_cond_destroy(&s->cv);
    pthread_mutex_destroy(&s->mu);
    q36_engine_close(s->engine);
    memset(s, 0, sizeof(*s));
}

static void usage(FILE *fp) {
    fprintf(fp,
        "Usage: q36-server [options]\n"
        "\n"
        "Model and runtime:\n"
        "  -m, --model FILE\n"
        "      GGUF model path. Default: " Q36_DEFAULT_MODEL_PATH "\n"
        "  --mtp [FILE]\n"
        "      Use a Nano MTP, Muse DFlash2, Inkling DSpark or Qwen MTP head. Omit FILE for embedded Qwen MTP.\n"
        "  --mtp-draft N\n"
        "      MTP block limit (default 8). Nano on SSD uses pairs. Qwen4 uses pairs or a matching passage.\n"
        "  --mtp-opportunistic\n"
        "      Sample block boundaries and accept greedy tails. Default with --mtp.\n"
        "      This changes the sampling distribution at positive temperature.\n"
        "  --no-mtp-opportunistic\n"
        "      Sample every token at positive temperature; keep greedy MTP.\n"
        "  --mtp-margin F\n"
        "      Draft confidence margin. The default 0 selects adaptive depth or a gap of 3 for Nano on SSD.\n"
        "  -c, --ctx N\n"
        "      Context size allocated at startup. Default: 32768\n"
        "  -ctk, --cache-type-k TYPE\n"
        "      Use f16, q8_0 or q4_0 keys across all layers.\n"
        "  -ctv, --cache-type-v TYPE\n"
        "      Use f16, q8_0 or q4_0 values across all layers.\n"
        "      Omit both flags for Vulkan defaults. NemoChonk always uses FP8 on Vulkan.\n"
        "      Resident Metal defaults to q8_0/q4_0. CPU and non-Nano SSD streaming default to f16/f16.\n"
        "  --no-loop-escaping\n"
        "      Disable automatic recovery from repeated reasoning.\n"
        "  -n, --tokens N\n"
        "      Default max output tokens when the client omits a limit. Default: 262144 (256K)\n"
        "  -t, --threads N\n"
        "      CPU helper threads for lightweight host-side work.\n"
        "  --prefill-chunk N\n"
        "      GPU graph prefill chunk size. Default: auto (128 for resident Qwen4).\n"
        "  --lora FILE\n"
        "      Apply a Qwen4-35B-A3B attention LoRA GGUF.\n"
        "  --lora-scale F\n"
        "      Multiply the adapter's own strength. Default: 1\n"
        "  --dir-steering-file FILE\n"
        "      Load one hidden-width f32 direction per model layer.\n"
        "  --dir-steering-ffn F\n"
        "      Apply steering after FFN outputs: y -= F*v*dot(v,y). Default with file: 1\n"
        "  --dir-steering-attn F\n"
        "      Apply steering after attention outputs. Default: 0\n"
        "  --warm-weights\n"
        "      Touch mapped tensor pages before serving. Slower startup, fewer first-use stalls.\n"
        "  --ssd-streaming\n"
        "      Keep non-routed weights resident and stream selected routed experts from SSD.\n"
        "  --ssd-streaming-cold\n"
        "      Start SSD streaming with an empty dynamic expert cache.\n"
        "  --ssd-streaming-cache-experts N|NGB\n"
        "      Dynamic expert cache as an expert count or GiB budget.\n"
        "  --ssd-streaming-full-layers N\n"
        "      Keep the first N routed layers resident. Use 0 to disable.\n"
        "  --ssd-streaming-preload-experts N\n"
        "      Override the number of dynamic expert slots preloaded at startup.\n"
        "  --simulate-used-memory NGB\n"
        "      Reserve memory before auto-sizing the streaming cache.\n"
        "  --metal | --vulkan | --cpu | --backend NAME\n"
        "      Select Metal on Apple Silicon, Vulkan on Linux, or CPU.\n"
        "\n"
        "HTTP API:\n"
        "  --vision FILE\n"
        "      Accept PNG/JPEG images using a disk-streamed Vulkan vision sidecar.\n"
        "  --host HOST\n"
        "      Bind address. Default: 127.0.0.1\n"
        "  --port N\n"
        "      Bind port. Default: 8000\n"
        "  --trace FILE\n"
        "      Write a human-readable session trace: prompts, cache decisions, output, tool calls.\n"
        "  --batched-session N\n"
        "      Keep N resident sessions and batch decode-ready GPU requests.\n"
        "  --mixed-prefill-quantum N\n"
        "      Prefill tokens per scheduling turn while generation is active. Default: 128\n"
        "  --api-key KEY[,KEY...]\n"
        "      Require one of these keys. Other users can see it in the process list; prefer a file.\n"
        "      Also read from Q36_API_KEY.\n"
        "  --api-key-file FILE\n"
        "      Require a key from FILE: one per line, # starts a comment. Also read from Q36_API_KEY_FILE.\n"
        "  --queue-max N\n"
        "      Requests that may wait for a session before new ones get HTTP 503. Default: 20\n"
        "  --cors\n"
        "      Add Access-Control-Allow-* headers and answer browser preflight requests.\n"
        "\n"
        "Thinking and sampling:\n"
        "  ignore_eos=true requires explicit temperature=0; stop strings and context limits still apply.\n"
        "  Set reasoning_effort or reasoning.effort. Qwen4 supports none, low, high (default) and xhigh.\n"
        "  NemoChonk supports low, high (default) and max. Off hides reasoning at low effort.\n"
        "  Qwen3.8 defaults to xhigh. Inkling also supports minimal and medium.\n"
        "  Numeric reasoning_effort strings: 0 off; 1..33 low; 34..66 medium; 67..100 xhigh.\n"
        "  thinking.budget_tokens starts adaptive thinking closure and selects dense effort at 8k/16k/24k.\n"
        "  On Qwen4 and Inkling, max selects xhigh. Qwen3.x Think Max requires --ctx >= 98304.\n"
        "  Disable with reasoning_effort=none, enable_thinking=false, think=false, thinking.type=disabled\n"
        "  or chat_template_kwargs.enable_thinking=false.\n"
        "  Qwen models preserve prior thinking by default; chat_template_kwargs.preserve_thinking=false strips it.\n"
        "  Sampling defaults follow the loaded model and thinking mode.\n"
        "  Model defaults apply only to omitted sampling knobs; explicit client values win.\n"
        "\n"
        "Disk KV cache:\n"
        "  --kv-disk-dir DIR\n"
        "      Enable disk KV checkpoints in DIR. The directory is created if needed.\n"
        "  --kv-disk-space-mb N\n"
        "      Disk budget for checkpoint files. Default when enabled: 4096\n"
        "  --kv-cache-min-tokens N\n"
        "      Do not save or load checkpoints shorter than N tokens. Default: 512\n"
        "  --kv-cache-cold-max-tokens N\n"
        "      Cold first prompts in [min,N] are saved automatically. 0 disables cold saves. Default: 30000\n"
        "  --kv-cache-continued-interval-tokens N\n"
        "      Save at absolute aligned frontiers spaced about N tokens apart. 0 disables. Default: 10000\n"
        "  --kv-cache-boundary-trim-tokens N\n"
        "      Trim this many tail tokens before cold boundary saves to avoid tokenizer boundary merges. Default: 32\n"
        "  --kv-cache-boundary-align-tokens N\n"
        "      Align cold boundary saves down to this token multiple. 0 disables alignment. Default: 2048\n"
        "  --kv-cache-reject-different-quant\n"
        "      Refuse checkpoints written by the same model with a different routed-expert quantization.\n"
        "  --disable-exact-tool-replay\n"
        "      Disable the tool-id -> exact sampled <tool_call> map. Tool history falls back to canonical JSON rendering.\n"
        "  --tool-memory-max-ids N\n"
        "      Maximum exact tool-call IDs kept in RAM for replay. Default: 100000\n"
        "\n"
        "  Cache triggers:\n"
        "      cold       save a stable prefix of a long first prompt before generation starts\n"
        "      continued  save absolute aligned restart frontiers during long prefill or generation\n"
        "      evict      save the live conversation before another request replaces it\n"
        "      shutdown   save the live conversation when the server exits cleanly\n"
        "\n"
        "Normal server command:\n"
        "  ./q36-server --ctx 100000 --kv-disk-dir /tmp/q36-kv --kv-disk-space-mb 8192\n"
        "\n"
        "Notes:\n"
        "  Use /v1/chat/completions, /v1/responses, /v1/completions, or /v1/messages.\n"
        "  Larger --ctx values allocate more KV memory at startup; the startup log prints the estimate.\n"
        "  Disk KV caching is best for agents that resend long prompts with stable prefixes.\n"
        "\n"
        "  -h, --help\n"
        "      Show this help.\n");
}

static q36_backend parse_backend_arg(const char *s, const char *arg) {
    if (!strcmp(s, "metal")) return Q36_BACKEND_METAL;
    if (!strcmp(s, "vulkan")) return Q36_BACKEND_VULKAN;
    if (!strcmp(s, "cpu")) return Q36_BACKEND_CPU;
    server_log(Q36_LOG_DEFAULT, "q36-server: invalid %s value: %s", arg, s);
    server_log(Q36_LOG_DEFAULT, "q36-server: valid server backends are: metal, vulkan, cpu");
    exit(2);
}

static q36_backend default_server_backend(void) {
#ifdef Q36_NO_GPU
    return Q36_BACKEND_CPU;
#elif defined(__APPLE__)
    return Q36_BACKEND_METAL;
#else
    return Q36_BACKEND_VULKAN;
#endif
}

static void load_api_key_file(api_keys *k, const char *path) {
    char err[512];
    if (api_keys_add_file(k, path, err, sizeof(err))) return;
    server_log(Q36_LOG_DEFAULT, "q36-server: %s", err);
    exit(2);
}

static server_config parse_options(int argc, char **argv) {
    server_config c = {
        .engine = {
            .model_path = Q36_DEFAULT_MODEL_PATH,
            .backend = default_server_backend(),
            .mtp_draft_tokens = Q36_DEFAULT_MTP_DRAFT,
            .lora_scale = 1.0f,
        },
        .host = "127.0.0.1",
        .port = 8000,
        .ctx_size = 32768,
        .default_tokens = Q36_CONTEXT_MAX,
        .tool_memory_max_ids = Q36_TOOL_MEMORY_DEFAULT_MAX_IDS,
        .mixed_prefill_quantum = server_prefill_quantum_default(true),
        .loop_passes = 1,
        .loop_switch_max = Q36_LOOP_SWITCH_MAX,
        .queue_max = Q36_SERVER_QUEUE_DEFAULT,
    };
    c.kv_cache = kv_cache_default_options();

    bool directional_steering_scale_set = false;
    bool cache_type_k_set = false;
    bool cache_type_v_set = false;
    bool mtp_embedded = false;
    int mtp_opportunistic = -1;
    bool keys_expected = false;
    for (int i = 1; i < argc; i++) {
        const char *arg = argv[i];
        char dist_err[256] = {0};
        int dist_parse = q36_dist_parse_cli_arg(arg, &i, argc, argv,
                &c.engine.distributed, dist_err, sizeof(dist_err));
        if (dist_parse < 0) { fprintf(stderr, "q36: %s\n", dist_err); exit(2); }
        if (dist_parse > 0) continue;
        if (!strcmp(arg, "-h") || !strcmp(arg, "--help")) {
            usage(stdout);
            q36_dist_usage(stdout);
            exit(0);
        } else if (!strcmp(arg, "-m") || !strcmp(arg, "--model")) {
            c.engine.model_path = need_arg(&i, argc, argv, arg);
        } else if (!strcmp(arg, "--vision")) {
            c.engine.vision_path = need_arg(&i, argc, argv, arg);
        } else if (!strcmp(arg, "--mtp")) {
            mtp_embedded = i + 1 >= argc || argv[i + 1][0] == '-';
            c.engine.mtp_path = mtp_embedded ? NULL : argv[++i];
        } else if (!strcmp(arg, "--mtp-draft")) {
            c.engine.mtp_draft_tokens = parse_int_arg(need_arg(&i, argc, argv, arg), arg);
        } else if (!strcmp(arg, "--mtp-opportunistic")) {
            mtp_opportunistic = 1;
        } else if (!strcmp(arg, "--no-mtp-opportunistic")) {
            mtp_opportunistic = 0;
        } else if (!strcmp(arg, "--mtp-margin")) {
            c.engine.mtp_margin = parse_float_arg(need_arg(&i, argc, argv, arg), arg, 0.0f, 1000.0f);
        } else if (!strcmp(arg, "-c") || !strcmp(arg, "--ctx")) {
            c.ctx_size = parse_int_arg(need_arg(&i, argc, argv, arg), arg);
        } else if (!strcmp(arg, "-ctk") || !strcmp(arg, "--cache-type-k")) {
            if (!q36_parse_kv_cache_type(need_arg(&i, argc, argv, arg), &c.engine.cache_type_k)) {
                server_log(Q36_LOG_DEFAULT, "q36-server: invalid cache type for %s", arg);
                exit(2);
            }
            cache_type_k_set = true;
        } else if (!strcmp(arg, "-ctv") || !strcmp(arg, "--cache-type-v")) {
            if (!q36_parse_kv_cache_type(need_arg(&i, argc, argv, arg), &c.engine.cache_type_v)) {
                server_log(Q36_LOG_DEFAULT, "q36-server: invalid cache type for %s", arg);
                exit(2);
            }
            cache_type_v_set = true;
        } else if (!strcmp(arg, "--no-loop-escaping")) {
            c.disable_loop_escaping = true;
        } else if (!strcmp(arg, "-n") || !strcmp(arg, "--tokens")) {
            c.default_tokens = parse_int_arg(need_arg(&i, argc, argv, arg), arg);
        } else if (!strcmp(arg, "-t") || !strcmp(arg, "--threads")) {
            c.engine.n_threads = parse_int_arg(need_arg(&i, argc, argv, arg), arg);
        } else if (!strcmp(arg, "--prefill-chunk")) {
            c.engine.prefill_chunk = (uint32_t)parse_int_arg(
                    need_arg(&i, argc, argv, arg), arg);
        } else if (!strcmp(arg, "--host")) {
            c.host = need_arg(&i, argc, argv, arg);
        } else if (!strcmp(arg, "--api-key")) {
            keys_expected = true;
            api_keys_add_list(&c.keys, need_arg(&i, argc, argv, arg));
        } else if (!strcmp(arg, "--api-key-file")) {
            keys_expected = true;
            load_api_key_file(&c.keys, need_arg(&i, argc, argv, arg));
        } else if (!strcmp(arg, "--port")) {
            c.port = parse_int_arg(need_arg(&i, argc, argv, arg), arg);
        } else if (!strcmp(arg, "--trace")) {
            c.trace_path = need_arg(&i, argc, argv, arg);
        } else if (!strcmp(arg, "--batched-session")) {
            c.batched_sessions = parse_int_arg(need_arg(&i, argc, argv, arg), arg);
        } else if (!strcmp(arg, "--mixed-prefill-quantum")) {
            c.mixed_prefill_quantum = parse_int_arg(need_arg(&i, argc, argv, arg), arg);
        } else if (!strcmp(arg, "--queue-max")) {
            c.queue_max = parse_nonneg_int_arg(need_arg(&i, argc, argv, arg), arg);
            if (c.queue_max > Q36_SERVER_QUEUE_MAX) {
                server_log(Q36_LOG_DEFAULT, "q36-server: --queue-max must not exceed %d", Q36_SERVER_QUEUE_MAX);
                exit(2);
            }
        } else if (!strcmp(arg, "--cors")) {
            c.enable_cors = true;
        } else if (!strcmp(arg, "--kv-disk-dir")) {
            c.kv_disk_dir = need_arg(&i, argc, argv, arg);
        } else if (!strcmp(arg, "--kv-disk-space-mb")) {
            c.kv_disk_space_mb = (uint64_t)parse_int_arg(need_arg(&i, argc, argv, arg), arg);
        } else if (!strcmp(arg, "--kv-cache-min-tokens")) {
            c.kv_cache.min_tokens = parse_int_arg(need_arg(&i, argc, argv, arg), arg);
        } else if (!strcmp(arg, "--kv-cache-cold-max-tokens")) {
            c.kv_cache.cold_max_tokens = parse_nonneg_int_arg(need_arg(&i, argc, argv, arg), arg);
        } else if (!strcmp(arg, "--kv-cache-continued-interval-tokens")) {
            c.kv_cache.continued_interval_tokens = parse_nonneg_int_arg(need_arg(&i, argc, argv, arg), arg);
        } else if (!strcmp(arg, "--kv-cache-boundary-trim-tokens")) {
            c.kv_cache.boundary_trim_tokens = parse_nonneg_int_arg(need_arg(&i, argc, argv, arg), arg);
        } else if (!strcmp(arg, "--kv-cache-boundary-align-tokens")) {
            c.kv_cache.boundary_align_tokens = parse_nonneg_int_arg(need_arg(&i, argc, argv, arg), arg);
        } else if (!strcmp(arg, "--kv-cache-reject-different-quant")) {
            c.kv_cache_reject_different_quant = true;
        } else if (!strcmp(arg, "--disable-exact-tool-replay")) {
            c.disable_exact_tool_replay = true;
        } else if (!strcmp(arg, "--tool-memory-max-ids")) {
            c.tool_memory_max_ids = parse_int_arg(need_arg(&i, argc, argv, arg), arg);
        } else if (!strcmp(arg, "--ssd-streaming")) {
            c.engine.ssd_streaming = true;
        } else if (!strcmp(arg, "--ssd-streaming-cold")) {
            c.engine.ssd_streaming_cold = true;
        } else if (!strcmp(arg, "--ssd-streaming-cache-experts")) {
            uint32_t experts = 0;
            uint64_t bytes = 0;
            if (!q36_parse_streaming_cache_experts_arg(
                    need_arg(&i, argc, argv, arg), &experts, &bytes)) {
                server_log(Q36_LOG_DEFAULT,
                           "q36-server: --ssd-streaming-cache-experts must be a positive count or <number>GB");
                exit(2);
            }
            c.engine.ssd_streaming_cache_experts = experts;
            c.engine.ssd_streaming_cache_bytes = bytes;
        } else if (!strcmp(arg, "--ssd-streaming-full-layers")) {
            c.engine.ssd_streaming = true;
            c.engine.ssd_streaming_full_layers = (uint32_t)
                parse_nonneg_int_arg(need_arg(&i, argc, argv, arg), arg);
            c.engine.ssd_streaming_full_layers_set = true;
        } else if (!strcmp(arg, "--ssd-streaming-preload-experts")) {
            c.engine.ssd_streaming_preload_experts = (uint32_t)
                parse_int_arg(need_arg(&i, argc, argv, arg), arg);
        } else if (!strcmp(arg, "--simulate-used-memory")) {
            if (!q36_parse_gib_arg(need_arg(&i, argc, argv, arg),
                                   &c.engine.simulate_used_memory_bytes)) {
                server_log(Q36_LOG_DEFAULT,
                           "q36-server: --simulate-used-memory must be a positive GiB value, e.g. 8GB");
                exit(2);
            }
        } else if (!strcmp(arg, "--loop-file")) {
            c.engine.loop_path = need_arg(&i, argc, argv, arg);
        } else if (!strcmp(arg, "--loop")) {
            if (!q36_parse_loop(need_arg(&i, argc, argv, arg), &c.loop_passes)) {
                server_log(Q36_LOG_DEFAULT, "q36-server: --loop must be auto, 1, 2 or 3");
                exit(2);
            }
        } else if (!strcmp(arg, "--loop-switch-max")) {
            c.loop_switch_max = parse_int_arg(need_arg(&i, argc, argv, arg), arg);
        } else if (!strcmp(arg, "--lora")) {
            c.engine.lora_path = need_arg(&i, argc, argv, arg);
        } else if (!strcmp(arg, "--lora-scale")) {
            c.engine.lora_scale = parse_float_arg(need_arg(&i, argc, argv, arg), arg, -100.0f, 100.0f);
        } else if (!strcmp(arg, "--dir-steering-file")) {
            c.engine.directional_steering_file = need_arg(&i, argc, argv, arg);
        } else if (!strcmp(arg, "--dir-steering-ffn")) {
            c.engine.directional_steering_ffn = parse_float_arg(need_arg(&i, argc, argv, arg), arg, -100.0f, 100.0f);
            directional_steering_scale_set = true;
        } else if (!strcmp(arg, "--dir-steering-attn")) {
            c.engine.directional_steering_attn = parse_float_arg(need_arg(&i, argc, argv, arg), arg, -100.0f, 100.0f);
            directional_steering_scale_set = true;
        } else if (!strcmp(arg, "--warm-weights")) {
            c.engine.warm_weights = true;
        } else if (!strcmp(arg, "--vulkan")) {
            c.engine.backend = Q36_BACKEND_VULKAN;
        } else if (!strcmp(arg, "--metal")) {
            c.engine.backend = Q36_BACKEND_METAL;
        } else if (!strcmp(arg, "--backend")) {
            c.engine.backend = parse_backend_arg(need_arg(&i, argc, argv, arg), arg);
        } else if (!strcmp(arg, "--cpu")) {
            c.engine.backend = Q36_BACKEND_CPU;
        } else if (!strcmp(arg, "--cuda")) {
            server_log(Q36_LOG_DEFAULT, "q36-server: %s is not supported; use --metal, --vulkan, or --cpu", arg);
            exit(2);
        } else {
            server_log(Q36_LOG_DEFAULT, "q36-server: unknown option: %s", arg);
            usage(stderr);
            exit(2);
        }
    }
    const char *env_keys = getenv("Q36_API_KEY"), *env_file = getenv("Q36_API_KEY_FILE");
    if (env_keys) api_keys_add_list(&c.keys, env_keys);
    if (env_file) load_api_key_file(&c.keys, env_file);
    /* A typo here must not leave the server open to everyone. */
    if ((keys_expected || env_keys || env_file) && !c.keys.len) {
        server_log(Q36_LOG_DEFAULT, "q36-server: an API key option is set but holds no key");
        exit(2);
    }
    if (mtp_embedded) c.engine.mtp_path = c.engine.model_path;
    c.mtp_opportunistic = mtp_opportunistic < 0 ?
        c.engine.mtp_path && c.engine.mtp_draft_tokens > 1 : mtp_opportunistic;
    if (c.mtp_opportunistic && (!c.engine.mtp_path || c.engine.mtp_draft_tokens <= 1)) {
        server_log(Q36_LOG_DEFAULT,
                   "q36-server: --mtp-opportunistic requires --mtp [FILE] and --mtp-draft > 1");
        exit(2);
    }
    if (c.kv_cache.cold_max_tokens > 0 &&
        c.kv_cache.cold_max_tokens < c.kv_cache.min_tokens)
    {
        server_log(Q36_LOG_DEFAULT,
                   "q36-server: --kv-cache-cold-max-tokens must be 0 or >= --kv-cache-min-tokens");
        exit(2);
    }
    if (c.engine.directional_steering_file && !directional_steering_scale_set) {
        c.engine.directional_steering_ffn = 1.0f;
    }
    if (c.ctx_size > Q36_CONTEXT_MAX) {
        server_log(Q36_LOG_DEFAULT,
                   "q36-server: --ctx must not exceed %d", Q36_CONTEXT_MAX);
        exit(2);
    }
    if (!cache_type_k_set)
        c.engine.cache_type_k = q36_default_kv_cache_type_k(c.engine.backend, c.engine.ssd_streaming);
    if (!cache_type_v_set)
        c.engine.cache_type_v = q36_default_kv_cache_type_v(c.engine.backend, c.engine.ssd_streaming);
    char dist_err[256] = {0};
    if (q36_dist_prepare_engine_options(&c.engine.distributed, NULL, dist_err, sizeof(dist_err)) ||
        c.engine.distributed.role == Q36_DISTRIBUTED_WORKER) {
        fprintf(stderr, "q36: %s\n", dist_err[0] ? dist_err : "run workers with q36");
        exit(2);
    }
    return c;
}

#ifndef Q36_SERVER_TEST
int main(int argc, char **argv) {
    signal(SIGPIPE, SIG_IGN);
    struct sigaction sa;
    memset(&sa, 0, sizeof(sa));
    sa.sa_handler = stop_signal_handler;
    sigemptyset(&sa.sa_mask);
    sigaction(SIGINT, &sa, NULL);
    sigaction(SIGTERM, &sa, NULL);

    server_config cfg = parse_options(argc, argv);
    g_enable_cors = cfg.enable_cors;
    bool mtp_requested = cfg.engine.mtp_path != NULL;
    cfg.engine.batched_sessions = cfg.batched_sessions > 0;

    q36_engine *engine = NULL;
    cfg.engine.context_size = cfg.ctx_size;
    cfg.engine.session_count = cfg.batched_sessions > 0 ? cfg.batched_sessions : 1;
    if (q36_engine_open(&engine, &cfg.engine) != 0) return 1;

    const int slot_count = cfg.batched_sessions > 0 ? cfg.batched_sessions : 1;
    log_context_memory(engine, cfg.engine.backend, cfg.ctx_size,
                       cfg.engine.prefill_chunk, slot_count);

    server s;
    memset(&s, 0, sizeof(s));
    s.engine = engine;
    s.slot_count = slot_count;
    s.batched_mode = cfg.batched_sessions > 0;
    s.mixed_prefill_quantum = cfg.mixed_prefill_quantum;
    s.last_prefill_slot = slot_count - 1;
    s.slots = xmalloc((size_t)slot_count * sizeof(*s.slots));
    memset(s.slots, 0, (size_t)slot_count * sizeof(*s.slots));
    if (s.batched_mode) {
        s.slot_threads = xmalloc((size_t)slot_count * sizeof(*s.slot_threads));
        memset(s.slot_threads, 0, (size_t)slot_count * sizeof(*s.slot_threads));
    }
    s.keys = cfg.keys;
    s.queue_max = s.metrics.queue_limit = cfg.queue_max;
    s.max_clients = slot_count + cfg.queue_max + Q36_SERVER_SPARE_CLIENTS;
    s.default_tokens = cfg.default_tokens;
    s.disable_loop_escaping = cfg.disable_loop_escaping;
    s.disable_exact_tool_replay = cfg.disable_exact_tool_replay;
    s.mtp_opportunistic = cfg.mtp_opportunistic;
    s.loop_passes = cfg.loop_passes;
    s.loop_switch_max = cfg.loop_switch_max;
    s.metrics.has_loop = q36_engine_has_loop(engine);
    if (cfg.loop_passes > 1 && !s.metrics.has_loop) {
        server_log(Q36_LOG_DEFAULT, "q36-server: --loop needs --loop-file");
        return 2;
    }
    s.mtp_exact = getenv("Q36_MTP_EXACT") != NULL;
    s.tool_mem.max_entries = cfg.tool_memory_max_ids;
    if (s.disable_exact_tool_replay) {
        server_log(Q36_LOG_DEFAULT,
                   "q36-server: exact tool replay disabled; tool history uses canonical JSON rendering");
    }
    pthread_mutex_init(&s.metrics.mu, NULL);
    pthread_mutex_init(&s.mu, NULL);
    pthread_cond_init(&s.cv, NULL);
    pthread_cond_init(&s.clients_cv, NULL);
    pthread_mutex_init(&s.tool_mu, NULL);
    pthread_mutexattr_t recursive_attr;
    pthread_mutexattr_init(&recursive_attr);
    pthread_mutexattr_settype(&recursive_attr, PTHREAD_MUTEX_RECURSIVE);
    pthread_mutex_init(&s.kv_mu, &recursive_attr);
    pthread_mutex_init(&s.inference_mu, &recursive_attr);
    pthread_mutexattr_destroy(&recursive_attr);
    pthread_mutex_init(&s.model_mu, NULL);
    pthread_cond_init(&s.model_cv, NULL);
    pthread_mutex_init(&s.trace_mu, NULL);
    for (int i = 0; i < slot_count; i++) {
        server_slot *slot = &s.slots[i];
        slot->srv = &s;
        slot->id = i;
        if (q36_session_create(&slot->session, engine, cfg.ctx_size) != 0) {
            server_log(Q36_LOG_DEFAULT,
                       "q36-server: failed to create %s session %d/%d",
                       q36_backend_name(cfg.engine.backend), i + 1, slot_count);
            server_close_resources(&s);
            return 1;
        }
    }
    s.session = s.slots[0].session;
    if (s.metrics.has_loop)
        server_log(Q36_LOG_DEFAULT, "q36-server: looping %s; a session at %d passes uses up to %.0f MiB more",
                   cfg.loop_passes ? "fixed" : "auto", Q36_LOOP_AUTO_PASSES,
                   q36_session_loop_bytes(s.session, Q36_LOOP_AUTO_PASSES) / 1048576.0);
    if (cfg.kv_disk_dir) {
        char name[40];
        uint64_t key = q36_session_directional_steering_key(s.session);
        snprintf(name, sizeof(name), "steering-%016llx", (unsigned long long)key);
        const char *subdir = NULL;
        char layout_dir[64];
        if (q36_session_enable_muse_disk_cache(s.session)) {
            for (int i = 1; i < slot_count; i++)
                q36_session_enable_muse_disk_cache(s.slots[i].session);
            snprintf(layout_dir, sizeof(layout_dir), "muse-vulkan-k%u-v%u",
                     (unsigned)cfg.engine.cache_type_k, (unsigned)cfg.engine.cache_type_v);
            subdir = layout_dir;
        } else if (q36_session_enable_qwen4_disk_cache(s.session)) {
            for (int i = 1; i < slot_count; i++)
                q36_session_enable_qwen4_disk_cache(s.slots[i].session);
            snprintf(layout_dir, sizeof(layout_dir), "qwen4-vulkan-k%u-v%u%s",
                     (unsigned)cfg.engine.cache_type_k, (unsigned)cfg.engine.cache_type_v,
                     q36_engine_has_mtp(engine) ? "-mtp" : "");
            subdir = layout_dir;
        } else if (!q36_engine_has_mtp(engine) && q36_session_enable_inkling_disk_cache(s.session)) {
            for (int i = 1; i < slot_count; i++)
                q36_session_enable_inkling_disk_cache(s.slots[i].session);
            /* Keep token-only files out of the fast restore lookup. */
            snprintf(layout_dir, sizeof(layout_dir), "inkling-vulkan-k%u-v%u",
                     (unsigned)cfg.engine.cache_type_k, (unsigned)cfg.engine.cache_type_v);
            subdir = layout_dir;
        } else if (q36_engine_model_id(engine) == 4) {
            subdir = "qwen38-gsq-rco";
        }
        char *base = subdir ? path_join(cfg.kv_disk_dir, subdir) : xstrdup(cfg.kv_disk_dir);
        char *dir = key ? path_join(base, name) : xstrdup(base);
        kv_cache_open(&s.kv, dir, cfg.kv_disk_space_mb,
                      cfg.kv_cache_reject_different_quant, cfg.kv_cache);
        free(base);
        free(dir);
    }
    if (s.batched_mode) {
        server_log(Q36_LOG_DEFAULT,
                   "q36-server: batched mode resident_sessions=%d prefill_quantum=%d mixed_prefill_quantum=%d decode_coalesce_us=%ld",
                   slot_count, server_prefill_quantum_for(&s, false),
                   server_prefill_quantum_for(&s, true), server_decode_coalesce_us());
        if (mtp_requested && !q36_engine_has_mtp(engine)) {
            server_log(Q36_LOG_DEFAULT,
                       "q36-server: MTP is disabled: batched sessions support it only with resident Qwen4");
        }
    }
    if (cfg.trace_path) {
        s.trace = fopen(cfg.trace_path, "w");
        if (!s.trace) {
            server_log(Q36_LOG_DEFAULT, "q36-server: failed to open trace file %s: %s",
                       cfg.trace_path, strerror(errno));
            server_close_resources(&s);
            return 1;
        }
        setvbuf(s.trace, NULL, _IONBF, 0);
        server_log(Q36_LOG_DEFAULT, "q36-server: tracing session to %s", cfg.trace_path);
    }

    pthread_t worker = (pthread_t){0};
    int slot_threads_started = 0;
    bool decode_thread_started = false;
    if (s.batched_mode) {
        if (pthread_create(&s.decode_thread, NULL, decode_worker_main, &s) != 0)
            die("failed to start decode coordinator");
        decode_thread_started = true;
        for (int i = 0; i < slot_count; i++) {
            if (pthread_create(&s.slot_threads[i], NULL, slot_worker_main,
                               &s.slots[i]) != 0)
                die("failed to start session worker");
            slot_threads_started++;
        }
    } else if (pthread_create(&worker, NULL, worker_main, &s) != 0) {
        die("failed to start worker");
    }

    int lfd = listen_on(cfg.host, cfg.port);
    if (lfd < 0) {
        server_log(Q36_LOG_DEFAULT, "q36-server: failed to listen on %s:%d: %s", cfg.host, cfg.port, strerror(errno));
        pthread_mutex_lock(&s.mu);
        s.stopping = true;
        pthread_cond_broadcast(&s.cv);
        pthread_mutex_unlock(&s.mu);
        if (s.batched_mode) {
            for (int i = 0; i < slot_threads_started; i++) pthread_join(s.slot_threads[i], NULL);
            pthread_mutex_lock(&s.model_mu);
            s.model_stopping = true;
            pthread_cond_broadcast(&s.model_cv);
            pthread_mutex_unlock(&s.model_mu);
            if (decode_thread_started) pthread_join(s.decode_thread, NULL);
        } else {
            pthread_join(worker, NULL);
        }
        server_close_resources(&s);
        return 1;
    }
    g_listen_fd = lfd;
    server_log(Q36_LOG_DEFAULT, "q36-server: listening on http://%s:%d", cfg.host, cfg.port);
    if (s.keys.len) server_log(Q36_LOG_DEFAULT, "q36-server: API key required (%d loaded)", s.keys.len);
    else if (strncmp(cfg.host, "127.", 4) && strcmp(cfg.host, "localhost"))
        server_log(Q36_LOG_DEFAULT, "q36-server: warning: anyone who can reach this address can use the server; "
                   "set --api-key-file");

    double accept_logged = 0;
    while (!g_stop_requested) {
        server_client_enter(&s);
        int fd = accept(lfd, NULL, NULL);
        if (fd < 0 || g_stop_requested) {
            int error = errno;
            if (fd >= 0) close(fd);
            client_done(&s);
            if (g_stop_requested) break;
            if (error == EINTR) continue;
            if (log_due(&accept_logged))
                server_log(Q36_LOG_DEFAULT, "q36-server: accept failed: %s", strerror(error));
            /* Running out of descriptors fails at once, again and again. */
            poll(NULL, 0, 100);
            continue;
        }

        configure_client_socket(fd);
        client_arg *ca = xmalloc(sizeof(*ca));
        ca->srv = &s;
        ca->fd = fd;
        pthread_t th;
        if (pthread_create(&th, NULL, client_main, ca) != 0) {
            free(ca);
            close(fd);
            client_done(&s);
            continue;
        }
        pthread_detach(th);
    }
    if (g_listen_fd >= 0) {
        close(lfd);
        g_listen_fd = -1;
    }

    server_log(Q36_LOG_DEFAULT, "q36-server: shutdown requested, draining requests");
    pthread_mutex_lock(&s.mu);
    s.stopping = true;
    pthread_cond_broadcast(&s.cv);
    pthread_mutex_unlock(&s.mu);
    pthread_mutex_lock(&s.model_mu);
    server_cancel_decode_waiters_locked(&s);
    pthread_cond_broadcast(&s.model_cv);
    pthread_mutex_unlock(&s.model_mu);
    if (s.batched_mode) {
        for (int i = 0; i < slot_threads_started; i++) pthread_join(s.slot_threads[i], NULL);
        pthread_mutex_lock(&s.model_mu);
        s.model_stopping = true;
        pthread_cond_broadcast(&s.model_cv);
        pthread_mutex_unlock(&s.model_mu);
        if (decode_thread_started) pthread_join(s.decode_thread, NULL);
    } else {
        pthread_join(worker, NULL);
    }
    pthread_mutex_lock(&s.mu);
    while (s.clients > 0) pthread_cond_wait(&s.clients_cv, &s.mu);
    pthread_mutex_unlock(&s.mu);

    for (int i = 0; s.kv.enabled && i < s.slot_count; i++) {
        server_slot *slot = &s.slots[i];
        const q36_tokens *tokens = q36_session_tokens(slot->session);
        if (!tokens || tokens->len < s.kv.opt.min_tokens) continue;
        server_log(Q36_LOG_KVCACHE,
                   "q36-server: persisting resident KV cache slot=%d tokens=%d",
                   i, tokens->len);
        server_kv_store_current(&s, slot, "shutdown");
    }
    server_close_resources(&s);
    return 0;
}
#else

static int test_failures = 0;

static void test_assert(bool cond, const char *file, int line, const char *expr) {
    if (cond) return;
    fprintf(stderr, "%s:%d: assertion failed: %s\n", file, line, expr);
    test_failures++;
}

#define TEST_ASSERT(expr) test_assert((expr), __FILE__, __LINE__, #expr)

static void test_tool_schema_order_from_anthropic_schema(void) {
    tool_schema_orders orders = {0};
    tool_schema_orders_add_json(&orders,
        "{\"name\":\"bash\",\"input_schema\":{\"type\":\"object\",\"properties\":{"
        "\"command\":{\"type\":\"string\"},"
        "\"description\":{\"type\":\"string\"}}}}");
    const tool_schema_order *order = tool_schema_orders_find(&orders, "bash");
    TEST_ASSERT(order != NULL);
    TEST_ASSERT(order && order->len == 2);
    TEST_ASSERT(order && !strcmp(order->prop[0].name, "command"));
    TEST_ASSERT(order && !strcmp(order->prop[1].name, "description"));
    tool_schema_orders_free(&orders);
}

static void test_tool_schema_order_from_openai_tools(void) {
    const char *json =
        "[{\"type\":\"function\",\"function\":{\"name\":\"edit\",\"parameters\":{"
        "\"type\":\"object\",\"properties\":{"
        "\"filePath\":{\"type\":\"string\"},"
        "\"oldString\":{\"type\":\"string\"},"
        "\"newString\":{\"type\":\"string\"}}}}}]";
    const char *p = json;
    char *schemas = NULL;
    tool_schema_orders orders = {0};
    TEST_ASSERT(parse_tools_value(&p, &schemas, &orders, false));
    TEST_ASSERT(schemas && strstr(schemas, "\"name\":\"edit\""));
    const tool_schema_order *order = tool_schema_orders_find(&orders, "edit");
    TEST_ASSERT(order != NULL);
    TEST_ASSERT(order && order->len == 3);
    TEST_ASSERT(order && !strcmp(order->prop[0].name, "filePath"));
    TEST_ASSERT(order && !strcmp(order->prop[1].name, "oldString"));
    TEST_ASSERT(order && !strcmp(order->prop[2].name, "newString"));
    free(schemas);
    tool_schema_orders_free(&orders);
}

static void test_anthropic_tool_schema_uses_qwen_fields(void) {
    const char *p =
        "[{\"name\":\"write\",\"eager_input_streaming\":true,"
        "\"description\":\"Write input_schema text\","
        "\"cache_control\":{\"type\":\"ephemeral\"},"
        "\"input_schema\":{\"type\":\"object\",\"properties\":{"
        "\"content\":{\"type\":\"string\"},"
        "\"cache_control\":{\"type\":\"boolean\"}}}}]";
    char *schemas = NULL;
    tool_schema_orders orders = {0};
    TEST_ASSERT(parse_tools_value(&p, &schemas, &orders, false));
    TEST_ASSERT(schemas && !strcmp(schemas,
        "{\"name\":\"write\",\"description\":\"Write input_schema text\","
        "\"parameters\":{\"type\":\"object\",\"properties\":{"
        "\"content\":{\"type\":\"string\"},\"cache_control\":{\"type\":\"boolean\"}}}}"));
    const tool_schema_order *order = tool_schema_orders_find(&orders, "write");
    TEST_ASSERT(tool_schema_property_is_string(order, "content"));
    TEST_ASSERT(!tool_schema_property_is_string(order, "cache_control"));
    free(schemas);
    tool_schema_orders_free(&orders);
}

static void test_qwen4_tool_signatures(void) {
    const char *tools[] = {
        "[{\"type\":\"function\",\"function\":{\"name\":\"read\",\"parameters\":{}}},\n"
        " {\"type\":\"function\",\"function\":{\"name\":\"write\",\"parameters\":{}}}]",
        "[{\"type\":\"function\",\"name\":\"read\",\"parameters\":{}},"
        "{\"type\":\"function\",\"name\":\"write\",\"parameters\":{}}]",
        "[{\"name\":\"read\",\"input_schema\":{}},{\"name\":\"write\",\"input_schema\":{}}]"
    };
    for (size_t i = 0; i < sizeof(tools) / sizeof(*tools); i++) {
        const char *p = tools[i];
        char *schemas = NULL;
        TEST_ASSERT(parse_tools_value(&p, &schemas, NULL, true));
        TEST_ASSERT(!strcmp(schemas,
            "{\"type\": \"function\", \"function\": {\"name\":\"read\",\"parameters\":{}}}\n"
            "{\"type\": \"function\", \"function\": {\"name\":\"write\",\"parameters\":{}}}"));
        free(schemas);
    }
}

static void test_anthropic_prompt_matches_openai_tool_result(void) {
    const char *openai =
        "[{\"type\":\"function\",\"function\":{\"name\":\"write\","
        "\"description\":\"Write a file\",\"parameters\":{\"type\":\"object\","
        "\"required\":[\"content\"],\"properties\":{\"content\":{\"type\":\"string\"}},"
        "\"additionalProperties\":false}}}]";
    const char *anthropic =
        "[{\"input_schema\":{\"properties\":{\"content\":{\"type\":\"string\"}},"
        "\"additionalProperties\":false,\"required\":[\"content\"],\"type\":\"object\"},"
        "\"name\":\"write\",\"description\":\"Write a file\","
        "\"eager_input_streaming\":true,\"cache_control\":{\"type\":\"ephemeral\"}}]";
    tool_schema_orders a = {0}, b = {0};
    char *schema_a = NULL, *schema_b = NULL;
    TEST_ASSERT(parse_tools_value(&openai, &schema_a, &a, false));
    TEST_ASSERT(parse_tools_value(&anthropic, &schema_b, &b, false));
    TEST_ASSERT(schema_a && schema_b && !strcmp(schema_a, schema_b));

    const char *messages_a =
        "[{\"role\":\"user\",\"content\":\"Add the numbers\"},"
        "{\"role\":\"tool\",\"tool_call_id\":\"read_1\",\"content\":\" 7\\n11\\n47\\n\"}]";
    const char *messages_b =
        "[{\"role\":\"user\",\"content\":\"Add the numbers\"},"
        "{\"role\":\"user\",\"content\":[{\"type\":\"tool_result\",\"tool_use_id\":\"read_1\","
        "\"content\":\" 7\\n11\\n47\\n\",\"is_error\":false}]}]";
    chat_msgs msgs_a = {0}, msgs_b = {0};
    TEST_ASSERT(parse_messages(&messages_a, &msgs_a));
    TEST_ASSERT(parse_anthropic_messages(&messages_b, &msgs_b));
    char *prompt_a = render_chat_prompt_text(&msgs_a, schema_a, &a, Q36_THINK_NONE);
    char *prompt_b = render_chat_prompt_text(&msgs_b, schema_b, &b, Q36_THINK_NONE);
    TEST_ASSERT(!strcmp(prompt_a, prompt_b));
    free(prompt_a);
    free(prompt_b);
    free(schema_a);
    free(schema_b);
    tool_schema_orders_free(&a);
    tool_schema_orders_free(&b);
    chat_msgs_free(&msgs_a);
    chat_msgs_free(&msgs_b);
}

static tool_calls make_swapped_bash_call(void) {
    tool_calls calls = {0};
    tool_call tc = {0};
    tc.name = xstrdup("bash");
    tc.arguments = xstrdup("{\"description\":\"list files\",\"command\":\"ls -la\",\"timeout\":10}");
    tool_calls_push(&calls, tc);
    return calls;
}

static tool_schema_orders make_bash_order(void) {
    tool_schema_orders orders = {0};
    tool_schema_orders_add_json(&orders,
        "{\"name\":\"bash\",\"input_schema\":{\"type\":\"object\",\"properties\":{"
        "\"command\":{\"type\":\"string\"},"
        "\"description\":{\"type\":\"string\"}}}}");
    return orders;
}

static char *read_socket_text(int fd) {
    buf b = {0};
    char tmp[1024];
    int flags = fcntl(fd, F_GETFL, 0);
    if (flags >= 0) fcntl(fd, F_SETFL, flags | O_NONBLOCK);
    for (;;) {
        ssize_t n = read(fd, tmp, sizeof(tmp));
        if (n > 0) {
            buf_append(&b, tmp, (size_t)n);
        } else if (n < 0 && errno == EINTR) {
            continue;
        } else {
            break;
        }
    }
    return buf_take(&b);
}

static void test_prefill_stream(void) {
    api_style apis[] = {API_OPENAI, API_RESPONSES, API_ANTHROPIC};
    for (size_t i = 0; i < sizeof(apis)/sizeof(*apis); i++) {
        int sv[2];
        if (socketpair(AF_UNIX, SOCK_STREAM, 0, sv)) {
            TEST_ASSERT(false);
            return;
        }
        job j = {.fd = sv[0], .req = {.api = apis[i]}, .mu = PTHREAD_MUTEX_INITIALIZER};
        TEST_ASSERT(!job_cancelled(&j));
        char *out = read_socket_text(sv[1]);
        TEST_ASSERT(!out[0]);
        free(out);

        j.req.stream = true;
        TEST_ASSERT(!job_cancelled(&j));
        TEST_ASSERT(!job_cancelled(&j));
        out = read_socket_text(sv[1]);
        TEST_ASSERT(strstr(out, "HTTP/1.1 200 OK") == out);
        TEST_ASSERT(strstr(out, "Content-Type: text/event-stream"));
        const char *end = strstr(out, "\r\n\r\n");
        TEST_ASSERT(end && !end[4]);
        free(out);

        j.next_ping = now_sec() - 1;
        TEST_ASSERT(!job_cancelled(&j));
        TEST_ASSERT(sse_error(j.fd, &j.req, "prefill \"failed\""));
        out = read_socket_text(sv[1]);
        TEST_ASSERT(strstr(out, ": keep-alive\n\n") == out);
        TEST_ASSERT(!strstr(out, "HTTP/"));
        TEST_ASSERT((strstr(out, "event: error\n") != NULL) == (apis[i] != API_OPENAI));
        const char *json = strstr(out, "data: ");
        TEST_ASSERT(json != NULL);
        if (json) {
            json += 6;
            TEST_ASSERT(json_skip_value(&json));
            TEST_ASSERT(!strcmp(json, "\n\n"));
        }
        free(out);
        close(sv[1]);
        TEST_ASSERT(job_cancelled(&j));
        pthread_mutex_destroy(&j.mu);
        close(sv[0]);
    }
}

static void test_context_length_error_uses_protocol_standard_shape(void) {
    request r;
    request_init(&r, REQ_CHAT, 128);
    r.api = API_OPENAI;
    r.prompt.len = 16;
    TEST_ASSERT(request_exceeds_context(&r, 16));
    TEST_ASSERT(!request_exceeds_context(&r, 17));

    int sv[2] = {-1, -1};
    TEST_ASSERT(socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0);
    if (sv[0] >= 0 && sv[1] >= 0) {
        TEST_ASSERT(http_error_context_length_exceeded(sv[0], &r, 16, 16));
        shutdown(sv[0], SHUT_WR);
        char *out = read_socket_text(sv[1]);
        TEST_ASSERT(strstr(out, "HTTP/1.1 400") != NULL);
        TEST_ASSERT(strstr(out, "\"type\":\"invalid_request_error\"") != NULL);
        TEST_ASSERT(strstr(out, "\"code\":\"context_length_exceeded\"") != NULL);
        TEST_ASSERT(strstr(out, "\"param\":\"messages\"") != NULL);
        TEST_ASSERT(strstr(out, "\"n_prompt_tokens\":16") != NULL);
        TEST_ASSERT(strstr(out, "\"n_ctx\":16") != NULL);
        free(out);
        close(sv[0]);
        close(sv[1]);
    }
    request_free(&r);

    request a;
    request_init(&a, REQ_CHAT, 128);
    a.api = API_ANTHROPIC;

    sv[0] = sv[1] = -1;
    TEST_ASSERT(socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0);
    if (sv[0] >= 0 && sv[1] >= 0) {
        TEST_ASSERT(http_error_context_length_exceeded(sv[0], &a, 20, 20));
        shutdown(sv[0], SHUT_WR);
        char *out = read_socket_text(sv[1]);
        TEST_ASSERT(strstr(out, "{\"type\":\"error\",\"error\"") != NULL);
        TEST_ASSERT(strstr(out, "\"type\":\"invalid_request_error\"") != NULL);
        TEST_ASSERT(strstr(out, "\"n_prompt_tokens\":20") != NULL);
        free(out);
        close(sv[0]);
        close(sv[1]);
    }
    request_free(&a);
}

static void test_anthropic_live_stream_sends_incremental_blocks(void) {
    int sv[2];
    TEST_ASSERT(socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0);
    if (sv[0] < 0 || sv[1] < 0) return;

    request r;
    request_init(&r, REQ_CHAT, 128);
    r.api = API_ANTHROPIC;
    r.stream = true;
    r.think_mode = Q36_THINK_HIGH;
    r.has_tools = true;
    r.tool_orders = make_bash_order();

    anthropic_stream st;
    TEST_ASSERT(anthropic_sse_start_live(sv[0], &r, "msg_test", 10, &st));
    const char *raw1 = "need a tool</think>Hello.\n\n";
    TEST_ASSERT(anthropic_sse_stream_update(sv[0], &r, "msg_test", &st,
                                            raw1, strlen(raw1), false));

    const char *raw =
        "need a tool</think>Hello.\n\n"
        Q36_TOOL_CALLS_START "\n";
    TEST_ASSERT(anthropic_sse_stream_update(sv[0], &r, "msg_test", &st,
                                            raw, strlen(raw), false));

    tool_calls calls = make_swapped_bash_call();
    TEST_ASSERT(anthropic_sse_finish_live(sv[0], &r, "msg_test", &st,
                                          raw, strlen(raw), &calls,
                                          "tool_calls", 8));
    shutdown(sv[0], SHUT_WR);
    char *out = read_socket_text(sv[1]);

    const char *msg_start = strstr(out, "event: message_start");
    const char *thinking = strstr(out, "\"thinking\":\"need a tool\"");
    const char *signature = strstr(out, "\"type\":\"signature_delta\"");
    const char *text = strstr(out, "\"text\":\"Hello.\"");
    const char *tool = strstr(out, "\"type\":\"tool_use\"");
    const char *stop = strstr(out, "event: message_stop");
    TEST_ASSERT(msg_start != NULL);
    TEST_ASSERT(thinking != NULL);
    TEST_ASSERT(signature != NULL);
    TEST_ASSERT(text != NULL);
    TEST_ASSERT(tool != NULL);
    TEST_ASSERT(stop != NULL);
    TEST_ASSERT(msg_start < thinking);
    TEST_ASSERT(thinking < signature);
    TEST_ASSERT(signature < text);
    TEST_ASSERT(text < tool);
    TEST_ASSERT(tool < stop);
    TEST_ASSERT(strstr(out, Q36_TOOL_CALLS_START) == NULL);

    free(out);
    tool_calls_free(&calls);
    request_free(&r);
    close(sv[0]);
    close(sv[1]);
}

static void test_openai_tool_stream_sends_incremental_text(void) {
    int sv[2];
    TEST_ASSERT(socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0);
    if (sv[0] < 0 || sv[1] < 0) return;

    request r;
    request_init(&r, REQ_CHAT, 128);
    r.api = API_OPENAI;
    r.stream = true;
    r.think_mode = Q36_THINK_HIGH;
    r.has_tools = true;
    r.tool_orders = make_bash_order();

    TEST_ASSERT(sse_chunk(sv[0], &r, "chatcmpl_test", NULL, NULL));

    openai_stream st;
    openai_stream_start(&r, &st);
    const char *raw1 = "<think>need a tool</think>Hello.\n\n";
    TEST_ASSERT(openai_sse_stream_update(sv[0], NULL, &r, "chatcmpl_test", &st,
                                         raw1, strlen(raw1), false));

    const char *raw =
        "<think>need a tool</think>Hello.\n\n"
        Q36_TOOL_CALLS_START "\n";
    TEST_ASSERT(openai_sse_stream_update(sv[0], NULL, &r, "chatcmpl_test", &st,
                                         raw, strlen(raw), false));

    tool_calls calls = make_swapped_bash_call();
    TEST_ASSERT(openai_sse_finish_live(sv[0], NULL, &r, "chatcmpl_test", &st,
                                       raw, strlen(raw), &calls,
                                       "tool_calls", 10, 8));
    shutdown(sv[0], SHUT_WR);
    char *out = read_socket_text(sv[1]);

    const char *role = strstr(out, "\"role\":\"assistant\"");
    const char *thinking = strstr(out, "\"reasoning_content\":\"need a tool\"");
    const char *text = strstr(out, "\"content\":\"Hello.\"");
    const char *tool = strstr(out, "\"tool_calls\"");
    const char *done = strstr(out, "data: [DONE]");
    TEST_ASSERT(role != NULL);
    TEST_ASSERT(thinking != NULL);
    TEST_ASSERT(text != NULL);
    TEST_ASSERT(tool != NULL);
    TEST_ASSERT(done != NULL);
    TEST_ASSERT(role < thinking);
    TEST_ASSERT(thinking < text);
    TEST_ASSERT(text < tool);
    TEST_ASSERT(tool < done);
    TEST_ASSERT(strstr(out, Q36_TOOL_CALLS_START) == NULL);
    TEST_ASSERT(strstr(out, "<think>") == NULL);

    free(out);
    tool_calls_free(&calls);
    request_free(&r);
    close(sv[0]);
    close(sv[1]);
}

static void test_openai_chat_stream_splits_reasoning_without_tools(void) {
    int sv[2];
    TEST_ASSERT(socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0);
    if (sv[0] < 0 || sv[1] < 0) return;

    request r;
    request_init(&r, REQ_CHAT, 128);
    r.api = API_OPENAI;
    r.stream = true;
    r.think_mode = Q36_THINK_HIGH;
    r.has_tools = false;

    TEST_ASSERT(request_uses_structured_stream(&r));
    TEST_ASSERT(request_uses_openai_live_stream(&r));
    TEST_ASSERT(sse_chunk(sv[0], &r, "chatcmpl_title", NULL, NULL));

    openai_stream st;
    openai_stream_start(&r, &st);
    const char *raw1 = "We need to generate a title";
    TEST_ASSERT(openai_sse_stream_update(sv[0], NULL, &r, "chatcmpl_title", &st,
                                         raw1, strlen(raw1), false));

    const char *raw2 =
        "We need to generate a title</think>Free disk space check";
    TEST_ASSERT(openai_sse_finish_live(sv[0], NULL, &r, "chatcmpl_title", &st,
                                       raw2, strlen(raw2), NULL,
                                       "stop", 12, 8));
    shutdown(sv[0], SHUT_WR);
    char *out = read_socket_text(sv[1]);

    const char *role = strstr(out, "\"role\":\"assistant\"");
    const char *reasoning1 = strstr(out, "\"reasoning_content\":\"We need to generate \"");
    const char *reasoning2 = strstr(out, "\"reasoning_content\":\"a title\"");
    const char *content = strstr(out, "\"content\":\"Free disk space check\"");
    const char *done = strstr(out, "data: [DONE]");
    TEST_ASSERT(role != NULL);
    TEST_ASSERT(reasoning1 != NULL);
    TEST_ASSERT(reasoning2 != NULL);
    TEST_ASSERT(content != NULL);
    TEST_ASSERT(done != NULL);
    TEST_ASSERT(role < reasoning1);
    TEST_ASSERT(reasoning1 < reasoning2);
    TEST_ASSERT(reasoning2 < content);
    TEST_ASSERT(content < done);
    TEST_ASSERT(strstr(out, "\"content\":\"We need to generate a title") == NULL);
    TEST_ASSERT(strstr(out, "</think>") == NULL);

    free(out);
    openai_stream_free(&st);
    request_free(&r);
    close(sv[0]);
    close(sv[1]);
}

static void test_openai_qwen_tool_stream_sends_answer_before_finish(void) {
    int sv[2];
    TEST_ASSERT(socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0);
    if (sv[0] < 0 || sv[1] < 0) return;

    request r;
    request_init(&r, REQ_CHAT, 128);
    r.api = API_OPENAI;
    r.stream = true;
    r.think_mode = Q36_THINK_HIGH;
    r.has_tools = true;

    openai_stream st;
    openai_stream_start(&r, &st);
    const char *partial = "<think>first pass</thi";
    TEST_ASSERT(openai_sse_stream_update(sv[0], NULL, &r, "chatcmpl_second_think",
                                         &st, partial, strlen(partial), false));
    const char *complete = "<think>first pass</think>first answer chunk";
    TEST_ASSERT(openai_sse_stream_update(sv[0], NULL, &r, "chatcmpl_second_think",
                                         &st, complete, strlen(complete), false));
    shutdown(sv[0], SHUT_WR);
    char *out = read_socket_text(sv[1]);
    TEST_ASSERT(strstr(out, "\"reasoning_content\":") != NULL);
    TEST_ASSERT(strstr(out, "\"content\":\"first answer chunk\"") != NULL);
    TEST_ASSERT(strstr(out, "</thi") == NULL);
    TEST_ASSERT(strstr(out, "[DONE]") == NULL);
    free(out);
    openai_stream_free(&st);
    request_free(&r);
    close(sv[0]);
    close(sv[1]);
}

static void test_anthropic_qwen_tool_stream_sends_answer_before_finish(void) {
    int sv[2];
    TEST_ASSERT(socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0);
    if (sv[0] < 0 || sv[1] < 0) return;

    request r;
    request_init(&r, REQ_CHAT, 128);
    r.api = API_ANTHROPIC;
    r.stream = true;
    r.think_mode = Q36_THINK_HIGH;
    r.has_tools = true;

    anthropic_stream st;
    TEST_ASSERT(anthropic_sse_start_live(sv[0], &r, "msg_second_think", 5, &st));
    const char *partial = "first pass</thi";
    TEST_ASSERT(anthropic_sse_stream_update(sv[0], &r, "msg_second_think",
                                            &st, partial, strlen(partial), false));
    const char *complete = "first pass</think>first answer chunk";
    TEST_ASSERT(anthropic_sse_stream_update(sv[0], &r, "msg_second_think",
                                            &st, complete, strlen(complete), false));
    shutdown(sv[0], SHUT_WR);
    char *out = read_socket_text(sv[1]);
    TEST_ASSERT(strstr(out, "\"thinking\":") != NULL);
    TEST_ASSERT(strstr(out, "\"text\":\"first answer chunk\"") != NULL);
    TEST_ASSERT(strstr(out, "</thi") == NULL);
    TEST_ASSERT(strstr(out, "message_stop") == NULL);
    free(out);
    request_free(&r);
    close(sv[0]);
    close(sv[1]);
}

static void test_openai_tool_stream_sends_partial_arguments(void) {
    int sv[2];
    TEST_ASSERT(socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0);
    if (sv[0] < 0 || sv[1] < 0) return;

    request r;
    request_init(&r, REQ_CHAT, 128);
    r.api = API_OPENAI;
    r.stream = true;
    r.think_mode = Q36_THINK_NONE;
    r.has_tools = true;
    r.tool_orders = make_bash_order();

    TEST_ASSERT(sse_chunk(sv[0], &r, "chatcmpl_partial_tool", NULL, NULL));

    openai_stream st;
    openai_stream_start(&r, &st);
    const char *raw =
        "Before.\n\n"
        Q36_TOOL_CALLS_START "\n"
        Q36_INVOKE_START "bash>\n"
        Q36_PARAM_START "command>\necho partial";
    TEST_ASSERT(openai_sse_stream_update(sv[0], NULL, &r, "chatcmpl_partial_tool", &st,
                                         raw, strlen(raw), false));

    const char *raw_complete =
        "Before.\n\n"
        Q36_TOOL_CALLS_START "\n"
        Q36_INVOKE_START "bash>\n"
        Q36_PARAM_START "command>\necho partial done" Q36_PARAM_END "\n"
        Q36_INVOKE_END "\n"
        Q36_TOOL_CALLS_END;
    TEST_ASSERT(openai_sse_stream_update(sv[0], NULL, &r, "chatcmpl_partial_tool", &st,
                                         raw_complete, strlen(raw_complete), false));

    char *parsed_content = NULL;
    char *parsed_reasoning = NULL;
    tool_calls calls = {0};
    TEST_ASSERT(parse_generated_message(raw_complete, &parsed_content, &parsed_reasoning, &calls));
    TEST_ASSERT(calls.len == 1);
    apply_openai_stream_tool_ids(&calls, &st);
    TEST_ASSERT(calls.v[0].id != NULL);
    TEST_ASSERT(!strncmp(calls.v[0].id, "call", 4));
    TEST_ASSERT(openai_sse_finish_live(sv[0], NULL, &r, "chatcmpl_partial_tool", &st,
                                       raw_complete, strlen(raw_complete), &calls,
                                       "tool_calls", 10, 4));

    shutdown(sv[0], SHUT_WR);
    char *out = read_socket_text(sv[1]);

    const char *text = strstr(out, "\"content\":\"Before.\"");
    const char *tool = strstr(out, "\"tool_calls\"");
    const char *key = strstr(out, "\\\"command\\\":\\\"");
    const char *arguments = strstr(out, "\"arguments\":\"echo partial done\"");
    int tool_id_count = 0;
    for (const char *p = out; (p = strstr(p, "\"id\":\"call")) != NULL; p++) tool_id_count++;
    TEST_ASSERT(text != NULL);
    TEST_ASSERT(tool != NULL);
    TEST_ASSERT(key != NULL);
    TEST_ASSERT(arguments != NULL);
    TEST_ASSERT(strstr(out, calls.v[0].id) != NULL);
    TEST_ASSERT(text < tool);
    TEST_ASSERT(tool < arguments);
    TEST_ASSERT(tool_id_count == 1);
    TEST_ASSERT(strstr(out, Q36_TOOL_CALLS_START) == NULL);
    TEST_ASSERT(strstr(out, Q36_PARAM_START) == NULL);

    free(out);
    free(parsed_content);
    free(parsed_reasoning);
    tool_calls_free(&calls);
    openai_stream_free(&st);
    request_free(&r);
    close(sv[0]);
    close(sv[1]);
}

static void test_openai_tool_stream_waits_for_incomplete_tool_tags(void) {
    int sv[2];
    TEST_ASSERT(socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0);
    if (sv[0] < 0 || sv[1] < 0) return;

    request r;
    request_init(&r, REQ_CHAT, 128);
    r.api = API_OPENAI;
    r.stream = true;
    r.think_mode = Q36_THINK_NONE;
    r.has_tools = true;

    openai_stream st;
    openai_stream_start(&r, &st);
    const char *raw_invoke = Q36_TOOL_CALLS_START "\n" Q36_INVOKE_START;
    TEST_ASSERT(openai_sse_stream_update(sv[0], NULL, &r, "chatcmpl_incomplete_tool", &st,
                                         raw_invoke, strlen(raw_invoke), false));
    TEST_ASSERT(st.mode == OPENAI_STREAM_TOOL);
    TEST_ASSERT(st.tool.state == OPENAI_TOOL_BETWEEN_INVOKES);

    const char *raw_param =
        Q36_TOOL_CALLS_START "\n"
        Q36_INVOKE_START "bash>\n"
        Q36_PARAM_START;
    TEST_ASSERT(openai_sse_stream_update(sv[0], NULL, &r, "chatcmpl_incomplete_tool", &st,
                                         raw_param, strlen(raw_param), false));
    TEST_ASSERT(st.mode == OPENAI_STREAM_TOOL);
    TEST_ASSERT(st.tool.state == OPENAI_TOOL_BETWEEN_PARAMS);

    shutdown(sv[0], SHUT_WR);
    char *out = read_socket_text(sv[1]);
    TEST_ASSERT(strstr(out, "\"name\":\"bash\"") != NULL);
    TEST_ASSERT(strstr(out, Q36_PARAM_START) == NULL);

    free(out);
    openai_stream_free(&st);
    request_free(&r);
    close(sv[0]);
    close(sv[1]);
}

static void test_openai_tool_stream_sends_partial_raw_arguments(void) {
    int sv[2];
    TEST_ASSERT(socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0);
    if (sv[0] < 0 || sv[1] < 0) return;

    request r;
    request_init(&r, REQ_CHAT, 128);
    r.api = API_OPENAI;
    r.stream = true;
    r.think_mode = Q36_THINK_NONE;
    r.has_tools = true;

    openai_stream st;
    openai_stream_start(&r, &st);
    const char *raw =
        Q36_TOOL_CALLS_START "\n"
        Q36_INVOKE_START "edit>\n"
        Q36_PARAM_START "edits>\n[1,2,3]\n" Q36_PARAM_END "\n"
        Q36_INVOKE_END "\n"
        Q36_TOOL_CALLS_END;
    TEST_ASSERT(openai_sse_stream_update(sv[0], NULL, &r, "chatcmpl_raw_tool", &st,
                                         raw, strlen(raw), false));

    shutdown(sv[0], SHUT_WR);
    char *out = read_socket_text(sv[1]);

    TEST_ASSERT(strstr(out, "\"name\":\"edit\"") != NULL);
    TEST_ASSERT(strstr(out, "\\\"edits\\\":") != NULL);
    TEST_ASSERT(strstr(out, "\"arguments\":\"[1,2,3]\"") != NULL);
    TEST_ASSERT(strstr(out, Q36_TOOL_CALLS_START) == NULL);

    free(out);
    openai_stream_free(&st);
    request_free(&r);
    close(sv[0]);
    close(sv[1]);
}

static void test_openai_tool_stream_preserves_ampersands(void) {
    int sv[2];
    TEST_ASSERT(socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0);
    if (sv[0] < 0 || sv[1] < 0) return;

    request r;
    request_init(&r, REQ_CHAT, 128);
    r.api = API_OPENAI;
    r.stream = true;
    r.think_mode = Q36_THINK_NONE;
    r.has_tools = true;

    openai_stream st;
    openai_stream_start(&r, &st);
    const char *raw_partial =
        Q36_TOOL_CALLS_START "\n"
        Q36_INVOKE_START "bash>\n"
        Q36_PARAM_START "command>\necho &";
    TEST_ASSERT(openai_sse_stream_update(sv[0], NULL, &r, "chatcmpl_entity_tool", &st,
                                         raw_partial, strlen(raw_partial), false));

    const char *raw_complete =
        Q36_TOOL_CALLS_START "\n"
        Q36_INVOKE_START "bash>\n"
        Q36_PARAM_START "command>\necho & done\n" Q36_PARAM_END "\n"
        Q36_INVOKE_END "\n"
        Q36_TOOL_CALLS_END;
    TEST_ASSERT(openai_sse_stream_update(sv[0], NULL, &r, "chatcmpl_entity_tool", &st,
                                         raw_complete, strlen(raw_complete), false));

    shutdown(sv[0], SHUT_WR);
    char *out = read_socket_text(sv[1]);

    TEST_ASSERT(strstr(out, "\"arguments\":\"echo & done\"") != NULL);

    free(out);
    openai_stream_free(&st);
    request_free(&r);
    close(sv[0]);
    close(sv[1]);
}

static void test_openai_tool_stream_holds_partial_utf8_arguments(void) {
    int sv[2];
    TEST_ASSERT(socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0);
    if (sv[0] < 0 || sv[1] < 0) return;

    request r;
    request_init(&r, REQ_CHAT, 128);
    r.api = API_OPENAI;
    r.stream = true;
    r.think_mode = Q36_THINK_NONE;
    r.has_tools = true;

    openai_stream st;
    openai_stream_start(&r, &st);
    const char prefix[] =
        Q36_TOOL_CALLS_START "\n"
        Q36_INVOKE_START "write>\n"
        Q36_PARAM_START "content>\nflag ";
    const char suffix[] =
        " done" Q36_PARAM_END "\n"
        Q36_INVOKE_END "\n"
        Q36_TOOL_CALLS_END;
    const char flag_utf8[] = {(char)0xf0, (char)0x9f, (char)0x9a, (char)0xa9, 0};
    const char replacement[] = {(char)0xef, (char)0xbf, (char)0xbd, 0};

    buf partial = {0};
    buf_append(&partial, prefix, strlen(prefix));
    buf_putc(&partial, (char)0xf0);
    buf_putc(&partial, (char)0x9f);
    TEST_ASSERT(openai_sse_stream_update(sv[0], NULL, &r, "chatcmpl_utf8_tool", &st,
                                         partial.ptr, partial.len, false));

    buf complete = {0};
    buf_append(&complete, prefix, strlen(prefix));
    buf_append(&complete, flag_utf8, 4);
    buf_append(&complete, suffix, strlen(suffix));
    TEST_ASSERT(openai_sse_stream_update(sv[0], NULL, &r, "chatcmpl_utf8_tool", &st,
                                         complete.ptr, complete.len, false));

    shutdown(sv[0], SHUT_WR);
    char *out = read_socket_text(sv[1]);

    TEST_ASSERT(strstr(out, flag_utf8) != NULL);
    TEST_ASSERT(strstr(out, replacement) == NULL);

    free(out);
    buf_free(&partial);
    buf_free(&complete);
    openai_stream_free(&st);
    request_free(&r);
    close(sv[0]);
    close(sv[1]);
}

static void test_openai_tool_stream_handles_multiple_calls(void) {
    int sv[2];
    TEST_ASSERT(socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0);
    if (sv[0] < 0 || sv[1] < 0) return;

    request r;
    request_init(&r, REQ_CHAT, 128);
    r.api = API_OPENAI;
    r.stream = true;
    r.think_mode = Q36_THINK_NONE;
    r.has_tools = true;

    openai_stream st;
    openai_stream_start(&r, &st);
    const char *raw =
        Q36_TOOL_CALLS_START "\n"
        Q36_INVOKE_START "read>\n"
        Q36_PARAM_START "path>\na.c\n" Q36_PARAM_END "\n"
        Q36_INVOKE_END "\n"
        Q36_TOOL_CALLS_END "\n"
        Q36_TOOL_CALLS_START "\n"
        Q36_INVOKE_START "bash>\n"
        Q36_PARAM_START "command>\nwc -l a.c\n" Q36_PARAM_END "\n"
        Q36_INVOKE_END "\n"
        Q36_TOOL_CALLS_END;
    TEST_ASSERT(openai_sse_stream_update(sv[0], NULL, &r, "chatcmpl_multi_tool", &st,
                                         raw, strlen(raw), false));

    shutdown(sv[0], SHUT_WR);
    char *out = read_socket_text(sv[1]);

    int tool_id_count = 0;
    for (const char *p = out; (p = strstr(p, "\"id\":\"call")) != NULL; p++) tool_id_count++;
    TEST_ASSERT(tool_id_count == 2);
    TEST_ASSERT(strstr(out, "\"name\":\"read\"") != NULL);
    TEST_ASSERT(strstr(out, "\"name\":\"bash\"") != NULL);
    TEST_ASSERT(strstr(out, "\\\"path\\\":") != NULL);
    TEST_ASSERT(strstr(out, "\\\"command\\\":") != NULL);

    free(out);
    openai_stream_free(&st);
    request_free(&r);
    close(sv[0]);
    close(sv[1]);
}

static void test_streaming_holds_partial_utf8(void) {
    const char partial[] = {'A', ' ', (char)0xf0, (char)0x9f, 0};
    const char complete[] = {'A', ' ', (char)0xf0, (char)0x9f,
                             (char)0x9a, (char)0xa9, ' ', 'd', 'o', 'n', 'e', 0};
    const char flag_done[] = {(char)0xf0, (char)0x9f,
                              (char)0x9a, (char)0xa9, ' ', 'd', 'o', 'n', 'e', 0};
    const char replacement[] = {(char)0xef, (char)0xbf, (char)0xbd, 0};

    TEST_ASSERT(utf8_stream_safe_len(partial, 0, strlen(partial), false) == 2);
    TEST_ASSERT(utf8_stream_safe_len(complete, 0, strlen(complete), false) == strlen(complete));

    int sv[2];
    TEST_ASSERT(socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0);
    if (sv[0] < 0 || sv[1] < 0) return;

    request r;
    request_init(&r, REQ_CHAT, 128);
    r.api = API_OPENAI;
    r.stream = true;
    r.think_mode = Q36_THINK_NONE;

    openai_stream st;
    openai_stream_start(&r, &st);
    TEST_ASSERT(openai_sse_stream_update(sv[0], NULL, &r, "chatcmpl_utf8", &st,
                                         partial, strlen(partial), false));
    TEST_ASSERT(openai_sse_stream_update(sv[0], NULL, &r, "chatcmpl_utf8", &st,
                                         complete, strlen(complete), false));
    shutdown(sv[0], SHUT_WR);
    char *out = read_socket_text(sv[1]);

    TEST_ASSERT(strstr(out, "\"content\":\"A \"") != NULL);
    TEST_ASSERT(strstr(out, flag_done) != NULL);
    TEST_ASSERT(strstr(out, replacement) == NULL);

    free(out);
    openai_stream_free(&st);
    request_free(&r);
    close(sv[0]);
    close(sv[1]);
}

static void test_request_defaults_match_qwen_api(void) {
    request r;
    chat_msgs msgs = {0};
    request_init(&r, REQ_CHAT, 128);
    resolve_request_thinking(NULL, &r, &msgs, (thinking_switch){0}, 4096);
    TEST_ASSERT(r.think_mode == Q36_THINK_HIGH);
    TEST_ASSERT(r.preserve_thinking);
    TEST_ASSERT(r.sampling.temperature == 1 && r.sampling.top_p == 0.95f);
    TEST_ASSERT(r.sampling.top_k == 20 && r.sampling.min_p == 0);
    TEST_ASSERT(r.sampling.presence_penalty == 1.5f);
    request_free(&r);
}

static void test_explicit_sampling_wins(void) {
    request r;
    request_init(&r, REQ_CHAT, 128);
    const char *keys[] = {"temperature", "top_p", "top_k", "min_p", "presence_penalty", "frequency_penalty"};
    const char *values[] = {"0", "0.75", "0", "0.01", "0", "0.25"};
    thinking_switch sw = {0};
    for (size_t i = 0; i < sizeof(keys)/sizeof(*keys); i++) {
        const char *p = values[i];
        TEST_ASSERT(parse_generation_option(&p, keys[i], &r, &sw) && !*p);
    }
    q36_apply_sampling_defaults(NULL, Q36_THINK_HIGH, &r.sampling);
    q36_apply_sampling_defaults(NULL, Q36_THINK_NONE, &r.sampling);
    TEST_ASSERT(r.sampling.temperature == 0 && r.sampling.top_p == 0.75f);
    TEST_ASSERT(r.sampling.top_k == 0 && r.sampling.min_p == 0.01f);
    TEST_ASSERT(r.sampling.presence_penalty == 0 && r.frequency_penalty == 0.25f);
    request_free(&r);
}

static void test_reasoning_effort_mapping(void) {
    q36_think_mode mode = Q36_THINK_NONE;
    TEST_ASSERT(parse_reasoning_effort_name("none", &mode) && mode == Q36_THINK_NONE);
    TEST_ASSERT(think_mode_from_enabled(true, mode) == Q36_THINK_NONE);
    TEST_ASSERT(parse_reasoning_effort_name("low", &mode) && mode == Q36_THINK_LOW);
    TEST_ASSERT(parse_reasoning_effort_name("minimal", &mode) && mode == Q36_THINK_MINIMAL);
    TEST_ASSERT(q36_model_think_mode(NULL, mode) == Q36_THINK_LOW);
    TEST_ASSERT(parse_reasoning_effort_name("medium", &mode) && mode == Q36_THINK_MEDIUM);
    TEST_ASSERT(parse_reasoning_effort_name("high", &mode) && mode == Q36_THINK_HIGH);
    TEST_ASSERT(parse_reasoning_effort_name("xhigh", &mode) && mode == Q36_THINK_XHIGH);
    TEST_ASSERT(parse_reasoning_effort_name("max", &mode) && mode == Q36_THINK_MAX);
    TEST_ASSERT(parse_reasoning_effort_name("0", &mode) && mode == Q36_THINK_NONE);
    TEST_ASSERT(parse_reasoning_effort_name("1", &mode) && mode == Q36_THINK_LOW);
    TEST_ASSERT(parse_reasoning_effort_name("33", &mode) && mode == Q36_THINK_LOW);
    TEST_ASSERT(parse_reasoning_effort_name("34", &mode) && mode == Q36_THINK_MEDIUM);
    TEST_ASSERT(parse_reasoning_effort_name("50", &mode) && mode == Q36_THINK_MEDIUM);
    TEST_ASSERT(parse_reasoning_effort_name("66", &mode) && mode == Q36_THINK_MEDIUM);
    TEST_ASSERT(parse_reasoning_effort_name("67", &mode) && mode == Q36_THINK_XHIGH);
    TEST_ASSERT(parse_reasoning_effort_name("100", &mode) && mode == Q36_THINK_XHIGH);
    TEST_ASSERT(parse_reasoning_effort_name("001", &mode) && mode == Q36_THINK_LOW);
    TEST_ASSERT(think_mode_from_enabled(false, mode) == Q36_THINK_NONE);
    TEST_ASSERT(!parse_reasoning_effort_name("banana", &mode));
    TEST_ASSERT(!parse_reasoning_effort_name("", &mode));
    TEST_ASSERT(!parse_reasoning_effort_name("101", &mode));
    TEST_ASSERT(!parse_reasoning_effort_name("-1", &mode));
    TEST_ASSERT(!parse_reasoning_effort_name("1.5", &mode));
    TEST_ASSERT(!parse_reasoning_effort_name("99999999999999999999", &mode));
    uint32_t min_ctx = q36_think_max_min_context();
    TEST_ASSERT(min_ctx == 98304);
    TEST_ASSERT(q36_think_mode_for_context(Q36_THINK_MAX, (int)min_ctx - 1) == Q36_THINK_HIGH);
    TEST_ASSERT(q36_think_mode_for_context(Q36_THINK_MAX, (int)min_ctx) == Q36_THINK_MAX);
}

static void test_api_thinking_controls_parse(void) {
    static const struct {
        const char *key, *value;
        q36_think_mode expected;
    } cases[] = {
        {"enable_thinking", "false", Q36_THINK_NONE},
        {"think", "false", Q36_THINK_NONE},
        {"thinking", "true", Q36_THINK_HIGH},
        {"thinking", "{\"type\":\"disabled\"}", Q36_THINK_NONE},
        {"reasoning_effort", "\"off\"", Q36_THINK_NONE},
        {"reasoning_effort", "\"none\"", Q36_THINK_NONE},
        {"reasoning_effort", "\"low\"", Q36_THINK_LOW},
        {"reasoning_effort", "\"max\"", Q36_THINK_MAX},
        {"reasoning_effort", "\"xhigh\"", Q36_THINK_XHIGH},
        {"reasoning_effort", "\"50\"", Q36_THINK_MEDIUM},
        {"reasoning_effort", "\"0\"", Q36_THINK_NONE},
        {"reasoning", "{\"effort\":\"none\"}", Q36_THINK_NONE},
        {"reasoning", "{\"effort\":\"max\"}", Q36_THINK_MAX},
        {"reasoning", "{\"effort\":\"100\"}", Q36_THINK_XHIGH},
        {"reasoning", "{\"enabled\":false,\"effort\":\"high\"}", Q36_THINK_NONE},
        {"chat_template_kwargs", "{\"reasoning_effort\":\"low\"}", Q36_THINK_LOW},
        {"output_config", "{\"effort\":\"max\",\"other\":true}", Q36_THINK_MAX},
    };
    chat_msgs msgs = {0};
    for (size_t i = 0; i < sizeof(cases)/sizeof(*cases); i++) {
        request r;
        request_init(&r, REQ_CHAT, 128);
        if (!strcmp(cases[i].key,"output_config")) r.api = API_ANTHROPIC;
        thinking_switch sw = {0};
        const char *p = cases[i].value;
        TEST_ASSERT(parse_generation_option(&p, cases[i].key, &r, &sw) && !*p);
        resolve_request_thinking(NULL, &r, &msgs, sw, 100000);
        TEST_ASSERT(r.think_mode == cases[i].expected);
        bool think = cases[i].expected != Q36_THINK_NONE;
        TEST_ASSERT(r.sampling.temperature == (think ? 1 : 0.7f));
        TEST_ASSERT(r.sampling.top_p == (think ? 0.95f : 0.8f));
        request_free(&r);
    }

    request opt = {0};
    thinking_switch sw = {0};
    const char *p = "{\"type\":\"disabled\",\"budget_tokens\":1024}";
    TEST_ASSERT(parse_generation_option(&p, "thinking", &opt, &sw));
    TEST_ASSERT(sw.specified && !sw.enabled && opt.thinking_budget == 1024);
    p = "{\"budget_tokens\":8000.5}";
    TEST_ASSERT(!parse_generation_option(&p, "thinking", &opt, &sw));
    p = "{\"budget_tokens\":-1}";
    TEST_ASSERT(!parse_generation_option(&p, "thinking", &opt, &sw));
    p = "\"false\"";
    TEST_ASSERT(!parse_generation_option(&p, "enable_thinking", &opt, &sw));
    p = "{\"effort\":\"bad\"}";
    TEST_ASSERT(!parse_generation_option(&p, "reasoning", &opt, &sw));

    request r = {.qwen38 = true, .thinking_budget = 8000};
    TEST_ASSERT(think_mode_from_budget(&r, Q36_THINK_HIGH) == Q36_THINK_LOW);
    r.thinking_budget = 16000;
    TEST_ASSERT(think_mode_from_budget(&r, Q36_THINK_HIGH) == Q36_THINK_MEDIUM);
    r.thinking_budget = 24000;
    TEST_ASSERT(think_mode_from_budget(&r, Q36_THINK_HIGH) == Q36_THINK_HIGH);
    r.thinking_budget = 24001;
    TEST_ASSERT(think_mode_from_budget(&r, Q36_THINK_HIGH) == Q36_THINK_XHIGH);
    TEST_ASSERT(think_mode_from_budget(&r, Q36_THINK_NONE) == Q36_THINK_NONE);
    r.qwen38 = false;
    TEST_ASSERT(think_mode_from_budget(&r, Q36_THINK_HIGH) == Q36_THINK_HIGH);
}

static void test_qwen38_effort_prompt(void) {
    chat_msgs msgs = {0};
    chat_msgs_push(&msgs, (chat_msg){.role = xstrdup("system"),
                                     .content = xstrdup("Be precise.")});
    chat_msgs_push(&msgs, (chat_msg){.role = xstrdup("user"),
                                     .content = xstrdup("Hello")});
    char *low = render_chat_prompt_text_model(&msgs, NULL, NULL,
        Q36_THINK_LOW, true, true);
    char *medium = render_chat_prompt_text_model(&msgs, NULL, NULL,
        Q36_THINK_MEDIUM, true, true);
    char *xhigh = render_chat_prompt_text_model(&msgs, NULL, NULL,
        Q36_THINK_XHIGH, true, true);
    char *off = render_chat_prompt_text_model(&msgs, NULL, NULL,
        Q36_THINK_NONE, true, true);
    char *moe = render_chat_prompt_text_model(&msgs, NULL, NULL,
        Q36_THINK_LOW, false, true);
    TEST_ASSERT(strstr(low, "<|im_start|>system\nReasoning effort is set to low.") == low);
    TEST_ASSERT(strstr(low, "\n\nBe precise.<|im_end|>") != NULL);
    TEST_ASSERT(strstr(medium, "Reasoning effort is set to") == NULL);
    TEST_ASSERT(strstr(xhigh, "<|im_start|>system\nReasoning effort is set to xhigh.") == xhigh);
    TEST_ASSERT(strstr(off, "Reasoning effort is set to") == NULL);
    TEST_ASSERT(strstr(off, "<think>\n\n</think>\n\n") != NULL);
    TEST_ASSERT(strstr(moe, "Reasoning effort is set to") == NULL);
    free(low);
    free(medium);
    free(xhigh);
    free(off);
    free(moe);
    chat_msgs_free(&msgs);
}

static void test_render_think_max_prompt_prefix(void) {
    chat_msgs msgs = {0};
    chat_msg sys = {0};
    sys.role = xstrdup("system");
    sys.content = xstrdup("You are terse.");
    chat_msgs_push(&msgs, sys);
    chat_msg user = {0};
    user.role = xstrdup("user");
    user.content = xstrdup("Hello");
    chat_msgs_push(&msgs, user);

    char *prompt = render_chat_prompt_text(&msgs, NULL, NULL, Q36_THINK_MAX);
    TEST_ASSERT(prompt != NULL);
    TEST_ASSERT(strstr(prompt, q36_think_max_prefix()) != NULL);
    TEST_ASSERT(strstr(prompt, "<|im_start|>system\nYou are terse.<|im_end|>\n") != NULL);
    TEST_ASSERT(strstr(prompt, "<|im_start|>user\nHello<|im_end|>\n<|im_start|>assistant\n<think>") != NULL);
    TEST_ASSERT(strstr(prompt, "</think>") == NULL);

    free(prompt);
    chat_msgs_free(&msgs);
}

static void test_render_non_thinking_prompt_closes_think(void) {
    chat_msgs msgs = {0};
    chat_msg user = {0};
    user.role = xstrdup("user");
    user.content = xstrdup("Hello");
    chat_msgs_push(&msgs, user);

    char *prompt = render_chat_prompt_text(&msgs, NULL, NULL, Q36_THINK_NONE);
    TEST_ASSERT(prompt != NULL);
    TEST_ASSERT(strstr(prompt, q36_think_max_prefix()) == NULL);
    TEST_ASSERT(strstr(prompt, "<|im_start|>user\nHello<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n") != NULL);
    free(prompt);
    chat_msgs_free(&msgs);
}

static void test_inkling_repeated_tool(void) {
    tool_call first = {.id = "first", .name = "read", .arguments = "{\"path\": \"x\"}"};
    tool_call second = {.id = "second", .name = "read", .arguments = "{\"path\":\"x\"}"};
    chat_msg history[] = {
        {.role = "assistant", .calls = {.v = &first, .len = 1}},
        {.role = "tool", .content = "access denied", .tool_call_id = "first"},
        {.role = "assistant", .calls = {.v = &second, .len = 1}},
        {.role = "tool", .content = "access denied", .tool_call_id = "second"},
    };
    chat_msgs msgs = {.v = history, .len = 4};
    char *call = inkling_repeated_tool(&msgs);
    TEST_ASSERT(call && strstr(call, "<function=read>"));
    free(call);
    history[3].content = "file now available";
    TEST_ASSERT(!inkling_repeated_tool(&msgs));
    history[3].content = "access denied";
    second.arguments = "{\"path\":\"y\"}";
    TEST_ASSERT(!inkling_repeated_tool(&msgs));
}

static void test_native_tool_frames(void) {
    char *call=native_call_xml("view_image","{\"path\":\"a}b.png\"}");
    TEST_ASSERT(call && strstr(call,"<function=view_image>") && strstr(call,"a}b.png"));
    free(call);
    TEST_ASSERT(!native_call_xml("view_image","{\"path\":"));
    TEST_ASSERT(!native_call_xml("view_image","{\"path\":1}{}"));
    TEST_ASSERT(!native_call_xml("bad>","{}"));
    TEST_ASSERT(!native_call_xml("read","{\"bad>\":0}"));
    const char *json = "{\"args\":{\"path\":\"a/b\",\"whole\":true},\"name\":\"read\"}";
    char *xml = inkling_call_xml("read", json);
    TEST_ASSERT(xml && strstr(xml, "<function=read>") &&
                strstr(xml, "<parameter=path>\na/b\n</parameter>") &&
                strstr(xml, "<parameter=whole>\ntrue\n</parameter>"));
    free(xml);
    TEST_ASSERT(!inkling_call_xml("write", json));
    TEST_ASSERT(!inkling_call_xml("read", "{\"name\":\"read\",\"args\":{"));
    TEST_ASSERT(!inkling_call_xml("read", "{\"name\":\"read\",\"args\":42}"));
}

static void test_render_drops_old_reasoning_without_tools(void) {
    chat_msgs msgs = {0};
    chat_msg user1 = {0};
    user1.role = xstrdup("user");
    user1.content = xstrdup("first");
    chat_msgs_push(&msgs, user1);
    chat_msg assistant = {0};
    assistant.role = xstrdup("assistant");
    assistant.reasoning = xstrdup("old hidden reasoning");
    assistant.content = xstrdup("first answer");
    chat_msgs_push(&msgs, assistant);
    chat_msg user2 = {0};
    user2.role = xstrdup("user");
    user2.content = xstrdup("second");
    chat_msgs_push(&msgs, user2);

    char *prompt = render_chat_prompt_text_model(
        &msgs, NULL, NULL, Q36_THINK_HIGH, false, false);
    TEST_ASSERT(prompt != NULL);
    TEST_ASSERT(strstr(prompt, "old hidden reasoning") == NULL);
    TEST_ASSERT(strstr(prompt, "<|im_start|>assistant\nfirst answer<|im_end|>\n") != NULL);
    TEST_ASSERT(strstr(prompt, "<|im_start|>user\nsecond<|im_end|>\n<|im_start|>assistant\n<think>") != NULL);

    free(prompt);
    chat_msgs_free(&msgs);
}

static void test_render_preserves_reasoning_with_tools(void) {
    chat_msgs msgs = {0};
    chat_msg user1 = {0};
    user1.role = xstrdup("user");
    user1.content = xstrdup("first");
    chat_msgs_push(&msgs, user1);
    chat_msg assistant = {0};
    assistant.role = xstrdup("assistant");
    assistant.reasoning = xstrdup("tool reasoning");
    assistant.content = xstrdup("");
    tool_call tc = {0};
    tc.name = xstrdup("bash");
    tc.arguments = xstrdup("{\"command\":\"pwd\"}");
    tool_calls_push(&assistant.calls, tc);
    chat_msgs_push(&msgs, assistant);
    chat_msg tool = {0};
    tool.role = xstrdup("tool");
    tool.content = xstrdup("/tmp");
    chat_msgs_push(&msgs, tool);

    char *prompt = render_chat_prompt_text(&msgs, "{}", NULL, Q36_THINK_HIGH);
    TEST_ASSERT(prompt != NULL);
    TEST_ASSERT(strstr(prompt, "<think>\ntool reasoning\n</think>") != NULL);
    TEST_ASSERT(strstr(prompt, "<tool_response>\n/tmp\n</tool_response>") != NULL);
    free(prompt);

    prompt = render_chat_prompt_text(&msgs, NULL, NULL, Q36_THINK_HIGH);
    TEST_ASSERT(prompt != NULL);
    TEST_ASSERT(strstr(prompt, "<think>\ntool reasoning\n</think>") != NULL);
    TEST_ASSERT(strstr(prompt, "<tool_response>\n/tmp\n</tool_response>") != NULL);

    free(prompt);
    chat_msgs_free(&msgs);
}

static void test_tool_prompt_args_preserve_call_order(void) {
    tool_calls calls = make_swapped_bash_call();
    buf b = {0};
    append_qwen_tool_calls_text(&b, &calls, NULL, false);
    const char *command = strstr(b.ptr, "<parameter=command>");
    const char *description = strstr(b.ptr, "<parameter=description>");
    const char *timeout = strstr(b.ptr, "<parameter=timeout>");
    TEST_ASSERT(command != NULL);
    TEST_ASSERT(description != NULL);
    TEST_ASSERT(timeout != NULL);
    TEST_ASSERT(description < command);
    TEST_ASSERT(command < timeout);
    buf_free(&b);
    tool_calls_free(&calls);
}

static void test_openai_tool_args_preserve_call_order(void) {
    request r;
    request_init(&r, REQ_CHAT, 128);
    r.tool_orders = make_bash_order();
    tool_calls calls = make_swapped_bash_call();
    buf b = {0};
    append_tool_calls_json(&b, &calls, "test", &r.tool_orders);
    const char *command = strstr(b.ptr, "\\\"command\\\"");
    const char *description = strstr(b.ptr, "\\\"description\\\"");
    const char *timeout = strstr(b.ptr, "\\\"timeout\\\"");
    TEST_ASSERT(command != NULL);
    TEST_ASSERT(description != NULL);
    TEST_ASSERT(timeout != NULL);
    TEST_ASSERT(description < command);
    TEST_ASSERT(command < timeout);
    buf_free(&b);
    tool_calls_free(&calls);
    request_free(&r);
}

static void test_anthropic_thinking_and_tool_args_preserve_call_order(void) {
    request r;
    request_init(&r, REQ_CHAT, 128);
    r.tool_orders = make_bash_order();
    tool_calls calls = make_swapped_bash_call();
    buf b = {0};
    append_anthropic_content(&b, "done", "thinking text", &calls, "msg_1", &r.tool_orders);
    const char *thinking = strstr(b.ptr, "\"type\":\"thinking\"");
    const char *text = strstr(b.ptr, "\"type\":\"text\"");
    const char *tool = strstr(b.ptr, "\"type\":\"tool_use\"");
    const char *command = strstr(b.ptr, "\"command\"");
    const char *description = strstr(b.ptr, "\"description\"");
    TEST_ASSERT(thinking != NULL);
    TEST_ASSERT(text != NULL);
    TEST_ASSERT(tool != NULL);
    TEST_ASSERT(thinking < text);
    TEST_ASSERT(text < tool);
    TEST_ASSERT(command != NULL);
    TEST_ASSERT(description != NULL);
    TEST_ASSERT(description < command);
    buf_free(&b);
    tool_calls_free(&calls);
    request_free(&r);
}

static void test_parse_short_qwen_tool_and_canonical_suffix(void) {
    const char *generated =
        "<think>need a tool</think>"
        "<tool_call>\n"
        "<function=bash>\n"
        "<parameter=description>\nlist files\n</parameter>\n"
        "<parameter=command>\nls -la\n</parameter>\n"
        "</function>\n"
        "</tool_call>";
    char *content = NULL;
    char *reasoning = NULL;
    tool_calls calls = {0};
    TEST_ASSERT(parse_generated_message(generated, &content, &reasoning, &calls));
    TEST_ASSERT(reasoning && !strcmp(reasoning, "need a tool"));
    TEST_ASSERT(content && content[0] == '\0');
    TEST_ASSERT(calls.len == 1);

    request r;
    request_init(&r, REQ_CHAT, 128);
    r.think_mode = Q36_THINK_HIGH;
    r.tool_orders = make_bash_order();
    char *suffix = build_tool_checkpoint_suffix(&r, content, reasoning, &calls);
    const char *command = strstr(suffix, "<parameter=command>");
    const char *description = strstr(suffix, "<parameter=description>");
    TEST_ASSERT(command != NULL);
    TEST_ASSERT(description != NULL);
    TEST_ASSERT(description < command);
    TEST_ASSERT(strstr(suffix, "</think>") != NULL);
    TEST_ASSERT(strstr(suffix, "<|im_end|>\n") != NULL);

    free(suffix);
    free(content);
    free(reasoning);
    tool_calls_free(&calls);
    request_free(&r);
}

static void test_qwen_tool_parser_preserves_multiline_parameters(void) {
    const char *generated =
        "review done\n\n"
        Q36_TOOL_CALLS_START "\n"
        Q36_INVOKE_START "edit>\n"
        Q36_PARAM_START "path>\n/private/tmp/tetris.c\n" Q36_PARAM_END "\n"
        Q36_PARAM_START "oldText>\nold <text>\nsecond line\n" Q36_PARAM_END "\n"
        Q36_PARAM_START "newText>\nnew text\n" Q36_PARAM_END "\n"
        Q36_INVOKE_END "\n"
        Q36_TOOL_CALLS_END;

    char *content = NULL;
    char *reasoning = NULL;
    tool_calls calls = {0};
    TEST_ASSERT(parse_generated_message(generated, &content, &reasoning, &calls));
    TEST_ASSERT(content && !strcmp(content, "review done"));
    TEST_ASSERT(calls.len == 1);
    TEST_ASSERT(calls.v[0].name && !strcmp(calls.v[0].name, "edit"));
    TEST_ASSERT(strstr(calls.v[0].arguments, "\"path\":\"/private/tmp/tetris.c\"") != NULL);
    TEST_ASSERT(strstr(calls.v[0].arguments, "\"oldText\":\"old <text>\\nsecond line\"") != NULL);
    TEST_ASSERT(strstr(calls.v[0].arguments, "\"newText\":\"new text\"") != NULL);

    free(content);
    free(reasoning);
    tool_calls_free(&calls);
}

static void test_tool_boolean_python_literals(void) {
    request r;
    request_init(&r, REQ_CHAT, 128);
    r.stream = true;
    r.think_mode = Q36_THINK_NONE;
    r.has_tools = true;
    const char *schemas = "[{\"type\":\"function\",\"function\":{\"name\":\"edit\",\"parameters\":{"
        "\"type\":\"object\",\"properties\":{\"all\":{\"type\":\"boolean\"},\"dry\":{\"type\":\"boolean\"},"
        "\"text\":{\"type\":\"string\"},\"any\":{}}}}}]";
    char *prompt = NULL;
    TEST_ASSERT(parse_tools_value(&schemas, &prompt, &r.tool_orders, true));
    free(prompt);
    const char *raw = Q36_TOOL_CALLS_START "\n<function=edit>\n<parameter=all>\nTrue\n</parameter>\n"
        "<parameter=dry>\nFalse\n</parameter>\n<parameter=text>\nTrue\n</parameter>\n"
        "<parameter=any>\nTrue\n</parameter>\n</function>\n" Q36_TOOL_CALLS_END;
    const char *want = "{\"all\":true,\"dry\":false,\"text\":\"True\",\"any\":\"True\"}";
    char *content = NULL, *reasoning = NULL, err[128] = {0};
    const char *finish = "tool_calls";
    tool_calls calls = {0};
    TEST_ASSERT(parse_generated_message_for_response(raw, false, &r.tool_orders,
                true, true, &finish, err, sizeof(err), &content, &reasoning, &calls, NULL));
    TEST_ASSERT(calls.len == 1 && !strcmp(calls.v[0].arguments, want));
    int sv[2] = {-1, -1};
    TEST_ASSERT(socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0);
    openai_stream st;
    openai_stream_start(&r, &st);
    for (size_t n = 1; n <= strlen(raw); n++)
        TEST_ASSERT(openai_sse_stream_update(sv[0], NULL, &r, "booleans", &st, raw, n, false));
    TEST_ASSERT(openai_sse_finish_live(sv[0], NULL, &r, "booleans", &st,
                raw, strlen(raw), &calls, finish, 10, 10));
    shutdown(sv[0], SHUT_WR);
    char *wire = read_socket_text(sv[1]);
    buf streamed = {0};
    const char *p = wire;
    while ((p = strstr(p, "\"arguments\":")) != NULL) {
        char *fragment = NULL;
        p += strlen("\"arguments\":");
        if (!json_string(&p, &fragment)) break;
        buf_puts(&streamed, fragment);
        free(fragment);
    }
    TEST_ASSERT(streamed.ptr && !strcmp(streamed.ptr, want));
    if (streamed.ptr && strcmp(streamed.ptr, want)) fprintf(stderr, "streamed: %s\n", streamed.ptr);
    buf_free(&streamed);
    free(wire); free(content); free(reasoning);
    close(sv[0]); close(sv[1]);
    openai_stream_free(&st);
    tool_calls_free(&calls);
    request_free(&r);
}

static void test_tool_arguments_preserve_schema_strings(void) {
    request r;
    request_init(&r, REQ_CHAT, 128);
    r.stream = true;
    r.think_mode = Q36_THINK_NONE;
    r.has_tools = true;
    const char *schemas =
        "[{\"type\":\"function\",\"function\":{\"name\":\"write\",\"parameters\":{"
        "\"type\":\"object\",\"properties\":{\"content\":{\"type\":\"string\"},"
        "\"count\":{\"type\":\"integer\"},\"enabled\":{\"type\":\"boolean\"},"
        "\"options\":{\"type\":\"object\"},\"items\":{\"type\":\"array\"}}}}},"
        "{\"name\":\"typed\",\"input_schema\":{\"properties\":{"
        "\"content\":{\"type\":\"integer\"}}}}]";
    char *prompt_schemas = NULL;
    TEST_ASSERT(parse_tools_value(&schemas, &prompt_schemas, &r.tool_orders, false));
    free(prompt_schemas);
    const char *values[] = {
        "119", "119\n", "true", "false", "null", "{}", "[1, 2]",
        "\"119\"", " 119 \n", "\n119\n", "é </parameter> &lt;\n",
    };
    size_t count = sizeof(values) / sizeof(*values);
    for (size_t i = 0; i <= count; i++) {
        buf args = {0}, raw = {0};
        buf_puts(&args, "{\"content\":");
        if (i < count) json_escape(&args, values[i]);
        else buf_puts(&args, "119");
        buf_puts(&args, ",\"count\":119,\"enabled\":true,\"options\":{\"n\":1},\"items\":[1,2]}");
        tool_call tc = {0};
        tc.name = xstrdup(i < count ? "write" : "typed");
        tc.arguments = buf_take(&args);
        tool_calls expected = {0};
        tool_calls_push(&expected, tc);
        append_qwen_tool_calls_text(&raw, &expected, &r.tool_orders, false);

        char *content = NULL, *reasoning = NULL;
        char err[128] = {0};
        const char *finish = "tool_calls";
        tool_calls calls = {0};
        TEST_ASSERT(parse_generated_message_for_response(raw.ptr, false, &r.tool_orders,
                    true, true, &finish, err, sizeof(err), &content, &reasoning, &calls, NULL));
        TEST_ASSERT(calls.len == 1);
        TEST_ASSERT(calls.len && !strcmp(calls.v[0].arguments, tc.arguments));

        int sv[2] = {-1, -1};
        TEST_ASSERT(socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0);
        if (sv[0] >= 0 && sv[1] >= 0) {
            openai_stream st;
            openai_stream_start(&r, &st);
            for (size_t n = 1; n <= raw.len; n++) {
                TEST_ASSERT(openai_sse_stream_update(sv[0], NULL, &r, "schema_strings",
                            &st, raw.ptr, n, false));
            }
            TEST_ASSERT(openai_sse_finish_live(sv[0], NULL, &r, "schema_strings", &st,
                        raw.ptr, raw.len, &calls, finish, 10, 10));
            shutdown(sv[0], SHUT_WR);
            char *wire = read_socket_text(sv[1]);
            buf streamed = {0};
            const char *p = wire;
            while ((p = strstr(p, "\"arguments\":")) != NULL) {
                p += strlen("\"arguments\":");
                char *fragment = NULL;
                if (!json_string(&p, &fragment)) {
                    TEST_ASSERT(false);
                    break;
                }
                buf_puts(&streamed, fragment);
                free(fragment);
            }
            TEST_ASSERT(streamed.ptr && !strcmp(streamed.ptr, tc.arguments));
            buf_free(&streamed);
            free(wire);
            openai_stream_free(&st);
            close(sv[0]);
            close(sv[1]);
        }
        free(content);
        free(reasoning);
        tool_calls_free(&calls);
        tool_calls_free(&expected);
        buf_free(&raw);
    }
    request_free(&r);
}

static void test_tool_parse_failure_returns_recoverable_finish(void) {
    const char *generated =
        "trying a tool\n\n"
        Q36_TOOL_CALLS_START "\n"
        Q36_INVOKE_START ">\n"
        Q36_TOOL_CALLS_END;

    char err[128] = {0};
    char *content = NULL;
    char *reasoning = NULL;
    tool_calls calls = {0};
    const char *finish = "tool_calls";
    bool recovered = false;

    TEST_ASSERT(!parse_generated_message_for_response(generated,
                                                       false,
                                                       NULL,
                                                       true,
                                                       true,
                                                       &finish,
                                                       err,
                                                       sizeof(err),
                                                       &content,
                                                       &reasoning,
                                                       &calls,
                                                       &recovered));
    TEST_ASSERT(recovered);
    TEST_ASSERT(!strcmp(finish, "stop"));
    TEST_ASSERT(!strcmp(err, "invalid tool call"));
    TEST_ASSERT(content && strstr(content, Q36_TOOL_CALLS_START) != NULL);
    TEST_ASSERT(reasoning == NULL);
    TEST_ASSERT(calls.len == 0);

    free(content);
    free(reasoning);
    tool_calls_free(&calls);
}

static void test_thinking_tool_markers_are_not_executable(void) {
    const char *valid =
        "<think>reasoning " Q36_TOOL_CALLS_START "</think>\n\n"
        Q36_TOOL_CALLS_START "\n"
        Q36_INVOKE_START "bash>\n"
        Q36_PARAM_START "command>pwd" Q36_PARAM_END "\n"
        Q36_INVOKE_END "\n"
        Q36_TOOL_CALLS_END;
    char *content = NULL;
    char *reasoning = NULL;
    tool_calls calls = {0};

    TEST_ASSERT(parse_generated_message_ex(valid, true, NULL, &content, &reasoning, &calls));
    TEST_ASSERT(reasoning && strstr(reasoning, Q36_TOOL_CALLS_START) != NULL);
    TEST_ASSERT(calls.len == 1 && !strcmp(calls.v[0].name, "bash"));
    free(content);
    free(reasoning);
    tool_calls_free(&calls);

    const char *unclosed = "reasoning " Q36_TOOL_CALLS_START;
    content = reasoning = NULL;
    memset(&calls, 0, sizeof(calls));
    TEST_ASSERT(parse_generated_message_ex(unclosed, true, NULL, &content, &reasoning, &calls));
    TEST_ASSERT(calls.len == 0);
    TEST_ASSERT(content && !strcmp(content, ""));
    TEST_ASSERT(reasoning && !strcmp(reasoning, unclosed));
    free(content);
    free(reasoning);
    tool_calls_free(&calls);

    const char *recovered =
        "<think>reasoning\n\n"
        Q36_TOOL_CALLS_START "\n"
        Q36_INVOKE_START "bash>\n"
        Q36_PARAM_START "command>pwd" Q36_PARAM_END "\n"
        Q36_INVOKE_END "\n"
        Q36_TOOL_CALLS_END;
    content = reasoning = NULL;
    memset(&calls, 0, sizeof(calls));
    TEST_ASSERT(parse_generated_message_ex(recovered, true, NULL,
                                           &content, &reasoning, &calls));
    TEST_ASSERT(content && !strcmp(content, ""));
    TEST_ASSERT(reasoning && !strcmp(reasoning, "reasoning"));
    TEST_ASSERT(calls.len == 1 && !strcmp(calls.v[0].name, "bash"));
    free(content);
    free(reasoning);
    tool_calls_free(&calls);
}

static void test_tool_checkpoint_suffix_is_future_prompt_canonical(void) {
    tool_schema_orders orders = make_bash_order();
    const char *tool_schemas =
        "{\"name\":\"bash\",\"parameters\":{\"type\":\"object\",\"properties\":{"
        "\"command\":{},\"description\":{},\"timeout\":{}}}}";

    chat_msgs prefix_msgs = {0};
    chat_msg user = {0};
    user.role = xstrdup("user");
    user.content = xstrdup("inspect");
    chat_msgs_push(&prefix_msgs, user);
    char *prompt_text = render_chat_prompt_text(&prefix_msgs, tool_schemas,
                                                &orders, Q36_THINK_HIGH);

    const char *generated =
        "need a tool</think>\n\n"
        Q36_TOOL_CALLS_START "\n"
        Q36_INVOKE_START "bash>\n"
        Q36_PARAM_START "command>\ncd /tmp && git diff 2>/dev/null\n" Q36_PARAM_END "\n"
        Q36_PARAM_START "timeout>\n10\n" Q36_PARAM_END "\n"
        Q36_INVOKE_END "\n"
        Q36_TOOL_CALLS_END;
    char *content = NULL;
    char *reasoning = NULL;
    tool_calls calls = {0};
    TEST_ASSERT(parse_generated_message(generated, &content, &reasoning, &calls));
    TEST_ASSERT(calls.len == 1);
    TEST_ASSERT(strstr(calls.v[0].arguments, "cd /tmp && git diff 2>/dev/null") != NULL);
    TEST_ASSERT(strstr(calls.v[0].arguments, "&amp;&amp;") == NULL);

    request r;
    request_init(&r, REQ_CHAT, 128);
    r.think_mode = Q36_THINK_HIGH;
    r.tool_orders = orders;
    memset(&orders, 0, sizeof(orders));
    char *suffix = build_tool_checkpoint_suffix(&r, content, reasoning, &calls);
    TEST_ASSERT(strstr(suffix, "cd /tmp && git diff 2>/dev/null") != NULL);
    TEST_ASSERT(strstr(suffix, "&amp;&amp;") == NULL);
    TEST_ASSERT(strstr(suffix, "2&gt;/dev/null") == NULL);
    buf canonical = {0};
    buf_puts(&canonical, prompt_text);
    buf_puts(&canonical, suffix);

    chat_msgs history_msgs = {0};
    chat_msg user2 = {0};
    user2.role = xstrdup("user");
    user2.content = xstrdup("inspect");
    chat_msgs_push(&history_msgs, user2);
    chat_msg assistant = {0};
    assistant.role = xstrdup("assistant");
    assistant.reasoning = xstrdup(reasoning ? reasoning : "");
    assistant.content = xstrdup(content ? content : "");
    assistant.calls = calls;
    memset(&calls, 0, sizeof(calls));
    chat_msgs_push(&history_msgs, assistant);
    char *future_prompt = render_chat_prompt_text(&history_msgs, tool_schemas,
                                                  &r.tool_orders, Q36_THINK_HIGH);

    TEST_ASSERT(!memcmp(future_prompt, canonical.ptr, canonical.len));

    free(future_prompt);
    buf_free(&canonical);
    free(suffix);
    free(prompt_text);
    free(content);
    free(reasoning);
    chat_msgs_free(&history_msgs);
    chat_msgs_free(&prefix_msgs);
    tool_calls_free(&calls);
    request_free(&r);
    tool_schema_orders_free(&orders);
}

static void test_tool_checkpoint_minifies_json_parameters(void) {
    tool_schema_orders orders = {0};
    tool_schema_orders_add_json(&orders,
        "{\"name\":\"edit\",\"parameters\":{\"type\":\"object\",\"properties\":{"
        "\"path\":{},\"edits\":{}}}}");
    const char *tool_schemas =
        "{\"name\":\"edit\",\"parameters\":{\"type\":\"object\",\"properties\":{"
        "\"path\":{},\"edits\":{}}}}";

    chat_msgs prefix_msgs = {0};
    chat_msg user = {0};
    user.role = xstrdup("user");
    user.content = xstrdup("edit");
    chat_msgs_push(&prefix_msgs, user);
    char *prompt_text = render_chat_prompt_text(&prefix_msgs, tool_schemas,
                                                &orders, Q36_THINK_HIGH);

    const char *generated =
        "need edit</think>\n\n"
        Q36_TOOL_CALLS_START "\n"
        Q36_INVOKE_START "edit>\n"
        Q36_PARAM_START "path>\n/tmp/file\n" Q36_PARAM_END "\n"
        Q36_PARAM_START "edits>\n"
        "[{\"oldText\": \"status=created\", \"newText\": \"status=created\\nstatus2=resumed\"}]"
        "\n" Q36_PARAM_END "\n"
        Q36_INVOKE_END "\n"
        Q36_TOOL_CALLS_END;

    char *content = NULL;
    char *reasoning = NULL;
    tool_calls calls = {0};
    TEST_ASSERT(parse_generated_message(generated, &content, &reasoning, &calls));
    TEST_ASSERT(calls.len == 1);

    request r;
    request_init(&r, REQ_CHAT, 128);
    r.think_mode = Q36_THINK_HIGH;
    r.tool_orders = orders;
    memset(&orders, 0, sizeof(orders));
    char *suffix = build_tool_checkpoint_suffix(&r, content, reasoning, &calls);
    buf canonical = {0};
    buf_puts(&canonical, prompt_text);
    buf_puts(&canonical, suffix);

    chat_msgs history_msgs = {0};
    chat_msg user2 = {0};
    user2.role = xstrdup("user");
    user2.content = xstrdup("edit");
    chat_msgs_push(&history_msgs, user2);
    chat_msg assistant = {0};
    assistant.role = xstrdup("assistant");
    assistant.reasoning = xstrdup(reasoning ? reasoning : "");
    assistant.content = xstrdup(content ? content : "");
    assistant.calls = calls;
    memset(&calls, 0, sizeof(calls));
    chat_msgs_push(&history_msgs, assistant);
    char *future_prompt = render_chat_prompt_text(&history_msgs, tool_schemas,
                                                  &r.tool_orders, Q36_THINK_HIGH);

    TEST_ASSERT(!memcmp(future_prompt, canonical.ptr, canonical.len));

    free(future_prompt);
    buf_free(&canonical);
    free(suffix);
    free(prompt_text);
    free(content);
    free(reasoning);
    chat_msgs_free(&history_msgs);
    chat_msgs_free(&prefix_msgs);
    tool_calls_free(&calls);
    request_free(&r);
    tool_schema_orders_free(&orders);
}

static void test_tool_memory_replays_sampled_qwen_tool(void) {
    const char *generated =
        "<think>need shell</think>\n\n"
        Q36_TOOL_CALLS_START "\n"
        Q36_INVOKE_START "bash>\n"
        Q36_PARAM_START "command>\nls -la\n" Q36_PARAM_END "\n"
        Q36_PARAM_START "timeout>\n10\n" Q36_PARAM_END "\n"
        Q36_PARAM_START "description>\nlist files\n" Q36_PARAM_END "\n"
        Q36_INVOKE_END "\n"
        Q36_TOOL_CALLS_END;

    char *content = NULL;
    char *reasoning = NULL;
    tool_calls sampled = {0};
    TEST_ASSERT(parse_generated_message(generated, &content, &reasoning, &sampled));
    TEST_ASSERT(sampled.len == 1);

    server s;
    memset(&s, 0, sizeof(s));
    pthread_mutex_init(&s.tool_mu, NULL);
    assign_tool_call_ids(&s, &sampled, API_OPENAI);
    TEST_ASSERT(sampled.v[0].id != NULL);
    TEST_ASSERT(!strncmp(sampled.v[0].id, "call", 4));
    TEST_ASSERT(strlen(sampled.v[0].id) == 36);
    TEST_ASSERT(strspn(sampled.v[0].id + 4, "0123456789abcdef") == 32);
    tool_memory_remember(&s, &sampled);

    chat_msgs msgs = {0};
    chat_msg assistant = {0};
    assistant.role = xstrdup("assistant");
    assistant.reasoning = xstrdup(reasoning ? reasoning : "");
    assistant.content = xstrdup(content ? content : "");
    tool_call tc = {0};
    tc.id = xstrdup(sampled.v[0].id);
    tc.name = xstrdup("bash");
    tc.arguments = xstrdup("{\"description\":\"list files\",\"command\":\"ls -la\",\"timeout\":10}");
    tool_calls_push(&assistant.calls, tc);
    chat_msgs_push(&msgs, assistant);

    tool_replay_stats stats = {0};
    tool_memory_attach_to_messages(&s, &msgs, &stats);
    TEST_ASSERT(msgs.v[0].calls.raw_tool_text != NULL);
    TEST_ASSERT(stats.mem == 1);
    TEST_ASSERT(stats.disk == 0);
    TEST_ASSERT(stats.canonical == 0);
    TEST_ASSERT(stats.missing_ids == 0);
    char *prompt = render_chat_prompt_text(&msgs, NULL, NULL, Q36_THINK_HIGH);
    const char *command = strstr(prompt, "<parameter=command>");
    const char *timeout = strstr(prompt, "<parameter=timeout>");
    const char *description = strstr(prompt, "<parameter=description>");
    TEST_ASSERT(command != NULL);
    TEST_ASSERT(timeout != NULL);
    TEST_ASSERT(description != NULL);
    TEST_ASSERT(command < timeout);
    TEST_ASSERT(timeout < description);

    free(prompt);
    chat_msgs_free(&msgs);
    free(content);
    free(reasoning);
    tool_calls_free(&sampled);
    tool_memory_free(&s.tool_mem);
    pthread_mutex_destroy(&s.tool_mu);
}

static void test_tool_memory_preserves_empty_think_per_id(void) {
    const char *generated =
        "<tool_call>\n<function=bash>\n<parameter=command>pwd</parameter>\n"
        "</function>\n</tool_call>";
    server s = {0};
    pthread_mutex_init(&s.tool_mu, NULL);
    tool_calls sampled = {0};
    char *content = NULL, *reasoning = NULL;
    TEST_ASSERT(parse_generated_message(generated, &content, &reasoning, &sampled));
    TEST_ASSERT(sampled.len == 1);
    for (int i = 0; i < 2; i++) {
        free(sampled.v[0].id);
        sampled.v[0].id = xstrdup(i ? "call_thinking" : "call_empty");
        sampled.replay_empty_think = i == 0;
        tool_memory_remember(&s, &sampled);
    }
    /* Identical tool text shares a block, but each ID retains its own prelude. */
    const char *ids[] = {"call_empty", "call_thinking", "call_unknown"};
    for (int i = 0; i < 3; i++) {
        chat_msgs msgs = {0};
        chat_msg assistant = {.role = xstrdup("assistant")};
        tool_call call = {.id = xstrdup(ids[i]), .name = xstrdup("bash"),
                          .arguments = xstrdup("{\"command\":\"pwd\"}")};
        tool_calls_push(&assistant.calls, call);
        chat_msgs_push(&msgs, assistant);
        tool_memory_attach_to_messages(&s, &msgs, NULL);
        TEST_ASSERT(msgs.v[0].calls.replay_empty_think == (i == 0));
        char *prompt = render_chat_prompt_text(&msgs, NULL, NULL, Q36_THINK_HIGH);
        const char *start = strstr(prompt, "<|im_start|>assistant\n");
        TEST_ASSERT(start != NULL);
        if (start) {
            start += strlen("<|im_start|>assistant\n");
            TEST_ASSERT((strncmp(start, "<think>\n\n</think>\n\n", 19) == 0) == (i == 0));
        }
        free(prompt);
        chat_msgs_free(&msgs);
    }
    free(content);
    free(reasoning);
    tool_calls_free(&sampled);
    tool_memory_free(&s.tool_mem);
    pthread_mutex_destroy(&s.tool_mu);
}

static void test_qwen_reply_prefix(void) {
    tool_call call = {.name="ticket", .arguments="{}"};
    chat_msg history[] = {
        {.role="assistant", .calls={.v=&call, .len=1, .replay_empty_think=true,
            .raw_tool_text="<tool_call>\n<function=ticket>\n</function>\n</tool_call>"}},
        {.role="tool", .content="Rome 123"},
        {.role="assistant", .content="Code 123"},
        {.role="user", .content="Repeat it"},
        {.role="assistant", .content="123"},
        {.role="user", .content="Thanks"},
    };
    chat_msgs msgs = {.v=history, .len=2};
    request r = {.think_mode=Q36_THINK_NONE, .preserve_thinking=true};
    r.prompt_text = render_qwen_chat_prompt_text(&r, &msgs, NULL);
    buf live = {0};
    buf_puts(&live, r.prompt_text);
    buf_puts(&live, "Code 123");
    request_free(&r);

    msgs.len = sizeof(history) / sizeof(*history);
    request_init(&r, REQ_CHAT, 128);
    r.prompt_text = render_qwen_chat_prompt_text(&r, &msgs, NULL);
    size_t n = qwen_reply_prefix(&r, live.ptr, live.len);
    TEST_ASSERT(n && !strncmp(r.prompt_text + n, "<|im_end|>\n", strlen("<|im_end|>\n")));
    TEST_ASSERT(!qwen_reply_prefix(&r, live.ptr, live.len - 1));
    live.ptr[live.len - 1] = '4';
    TEST_ASSERT(!qwen_reply_prefix(&r, live.ptr, live.len));
    live.ptr[live.len - 1] = '3';
    char *result = strstr(live.ptr, "Rome");
    TEST_ASSERT(result != NULL);
    if (result) {
        result[0] = 'X';
        TEST_ASSERT(!qwen_reply_prefix(&r, live.ptr, live.len));
        result[0] = 'R';
    }

    buf_puts(&live, "<|im_end|>\n<|im_start|>user\nRepeat it<|im_end|>\n<|im_start|>assistant\n");
    size_t start = live.len;
    buf_puts(&live, "<think>\n\n</think>\n\n123");
    n = qwen_reply_prefix(&r, live.ptr, live.len);
    TEST_ASSERT(n && !strcmp(r.prompt_text + n, "<|im_end|>\n<|im_start|>user\nThanks<|im_end|>\n"
                                               "<|im_start|>assistant\n<think>\n"));
    buf_puts(&live, "<|im_end|>\n");
    TEST_ASSERT(qwen_reply_prefix(&r, live.ptr, live.len) == n + strlen("<|im_end|>\n"));
    live.len = start;
    buf_puts(&live, "<think>\nprivate\n</think>\n\n123");
    TEST_ASSERT(!qwen_reply_prefix(&r, live.ptr, live.len));
    buf_free(&live);
    request_free(&r);

    request_init(&r, REQ_CHAT, 128);
    r.preserve_thinking = false;
    r.prompt_text = render_qwen_chat_prompt_text(&r, &msgs, NULL);
    TEST_ASSERT(!r.qwen_turn_count);
    request_free(&r);
    history[0].calls.raw_tool_text = NULL;
    history[0].calls.replay_empty_think = false;
    request_init(&r, REQ_CHAT, 128);
    r.prompt_text = render_qwen_chat_prompt_text(&r, &msgs, NULL);
    TEST_ASSERT(!r.qwen_turn_count);
    request_free(&r);
}

static void test_exact_tool_replay_can_be_disabled(void) {
    const char *tool_text =
        "\n\n<tool_call>\n"
        "<function=bash>\n<parameter=command>\npwd\n</parameter>\n</function>\n"
        "</tool_call>";

    server s = {0};
    pthread_mutex_init(&s.tool_mu, NULL);
    tool_memory_put(&s, "call_disabled", tool_text);
    s.disable_exact_tool_replay = true;

    chat_msgs msgs = {0};
    chat_msg assistant = {0};
    assistant.role = xstrdup("assistant");
    tool_call tc = {0};
    tc.id = xstrdup("call_disabled");
    tc.name = xstrdup("bash");
    tc.arguments = xstrdup("{\"command\":\"canonical\"}");
    tool_calls_push(&assistant.calls, tc);
    chat_msgs_push(&msgs, assistant);

    tool_replay_stats stats = {0};
    tool_memory_attach_to_messages(&s, &msgs, &stats);
    TEST_ASSERT(msgs.v[0].calls.raw_tool_text == NULL);
    TEST_ASSERT(stats.canonical == 1);
    TEST_ASSERT(stats.missing_ids == 1);

    FILE *fp = tmpfile();
    TEST_ASSERT(fp != NULL);
    uint64_t bytes = 123;
    TEST_ASSERT(kv_tool_map_write(&s, fp, tool_text, &bytes));
    TEST_ASSERT(bytes == 0);

    if (fp) fclose(fp);
    chat_msgs_free(&msgs);
    tool_memory_free(&s.tool_mem);
    pthread_mutex_destroy(&s.tool_mu);
}

static void test_qwen_tool_decode_state_separates_structure_and_payload(void) {
    qwen_tool_decode_tracker tracker;
    qwen_tool_decode_tracker_init(&tracker);

    const char *prefix =
        Q36_TOOL_CALLS_START "\n"
        Q36_INVOKE_START "edit>\n";
    TEST_ASSERT(qwen_tool_decode_state_for_text(prefix, strlen(prefix)) ==
                QWEN_TOOL_DECODE_STRUCTURAL);
    qwen_tool_decode_tracker_update(&tracker, prefix, strlen(prefix));
    TEST_ASSERT(tracker.decode == QWEN_TOOL_DECODE_STRUCTURAL);

    const char *path_param =
        Q36_TOOL_CALLS_START "\n"
        Q36_INVOKE_START "edit>\n"
        Q36_PARAM_START "path>\n/tmp/a.py";
    TEST_ASSERT(qwen_tool_decode_state_for_text(path_param, strlen(path_param)) ==
                QWEN_TOOL_DECODE_PAYLOAD);
    qwen_tool_decode_tracker_update(&tracker, path_param, strlen(path_param));
    TEST_ASSERT(tracker.decode == QWEN_TOOL_DECODE_PAYLOAD);

    const char *path_closing =
        Q36_TOOL_CALLS_START "\n"
        Q36_INVOKE_START "edit>\n"
        Q36_PARAM_START "path>\n/tmp/a.py</";
    TEST_ASSERT(qwen_tool_decode_state_for_text(path_closing, strlen(path_closing)) ==
                QWEN_TOOL_DECODE_STRUCTURAL);
    qwen_tool_decode_tracker_update(&tracker, path_closing, strlen(path_closing));
    TEST_ASSERT(tracker.decode == QWEN_TOOL_DECODE_STRUCTURAL);

    const char *json_struct =
        Q36_TOOL_CALLS_START "\n"
        Q36_INVOKE_START "edit>\n"
        Q36_PARAM_START "edits>\n[{";
    TEST_ASSERT(qwen_tool_decode_state_for_text(json_struct, strlen(json_struct)) ==
                QWEN_TOOL_DECODE_PAYLOAD);
    qwen_tool_decode_tracker_init(&tracker);
    qwen_tool_decode_tracker_update(&tracker, json_struct, strlen(json_struct));
    TEST_ASSERT(tracker.decode == QWEN_TOOL_DECODE_PAYLOAD);

    const char *json_string =
        Q36_TOOL_CALLS_START "\n"
        Q36_INVOKE_START "edit>\n"
        Q36_PARAM_START "edits>\n[{\"newText\":\"for i in";
    TEST_ASSERT(qwen_tool_decode_state_for_text(json_string, strlen(json_string)) ==
                QWEN_TOOL_DECODE_PAYLOAD);
    qwen_tool_decode_tracker_init(&tracker);
    qwen_tool_decode_tracker_update(&tracker, json_string, strlen(json_string));
    TEST_ASSERT(tracker.decode == QWEN_TOOL_DECODE_PAYLOAD);

    const char *done =
        Q36_TOOL_CALLS_START "\n"
        Q36_INVOKE_START "edit>\n"
        Q36_PARAM_START "edits>\n[]"
        Q36_PARAM_END "\n"
        Q36_INVOKE_END "\n"
        Q36_TOOL_CALLS_END;
    TEST_ASSERT(qwen_tool_decode_state_for_text(done, strlen(done)) ==
                QWEN_TOOL_DECODE_OUTSIDE);
    qwen_tool_decode_tracker_init(&tracker);
    qwen_tool_decode_tracker_update(&tracker, done, strlen(done));
    TEST_ASSERT(tracker.decode == QWEN_TOOL_DECODE_OUTSIDE);

    char second[256];
    snprintf(second, sizeof(second), "%s\n" Q36_TOOL_CALLS_START, done);
    for (size_t i = strlen(done)+1; i <= strlen(second); i++)
        qwen_tool_decode_tracker_update(&tracker, second, i);
    TEST_ASSERT(tracker.decode == QWEN_TOOL_DECODE_STRUCTURAL);
    TEST_ASSERT(tracker.start == strlen(done)+1);
}

static void test_tool_memory_max_ids_prunes_oldest(void) {
    const char *a_tool = "\n\n<tool_call>\n<function=bash>\n<parameter=command>\na\n</parameter>\n</function>\n</tool_call>";
    const char *b_tool = "\n\n<tool_call>\n<function=bash>\n<parameter=command>\nb\n</parameter>\n</function>\n</tool_call>";
    const char *c_tool = "\n\n<tool_call>\n<function=bash>\n<parameter=command>\nc\n</parameter>\n</function>\n</tool_call>";

    server s = {0};
    pthread_mutex_init(&s.tool_mu, NULL);
    s.tool_mem.max_entries = 2;
    tool_memory_put(&s, "call_a", a_tool);
    tool_memory_put(&s, "call_b", b_tool);
    tool_memory_put(&s, "call_c", c_tool);

    chat_msgs msgs = {0};
    chat_msg a = {0};
    a.role = xstrdup("assistant");
    tool_call tc = {.id = xstrdup("call_a"), .name = xstrdup("bash"), .arguments = xstrdup("{}")};
    tool_calls_push(&a.calls, tc);
    chat_msgs_push(&msgs, a);

    tool_replay_stats stats = {0};
    tool_memory_attach_to_messages(&s, &msgs, &stats);
    TEST_ASSERT(msgs.v[0].calls.raw_tool_text == NULL);
    TEST_ASSERT(stats.canonical == 1);
    TEST_ASSERT(stats.missing_ids == 1);

    chat_msgs_free(&msgs);
    tool_memory_free(&s.tool_mem);
    pthread_mutex_destroy(&s.tool_mu);
}

static void check_native_tool_replay(char *raw) {
    server s = {0};
    pthread_mutex_init(&s.tool_mu, NULL);
    tool_call call = {.id="call_1", .name="read", .arguments="{\"path\":\"old.txt\",\"limit\":1}"};
    tool_calls sampled = {.v=&call, .len=1, .raw_tool_text=raw};
    tool_memory_remember(&s, &sampled);
    struct { char *name, *args; bool replay; } cases[] = {
        {"read", "{\"path\":\"new.txt\",\"limit\":1}", false},
        {"read", "{\"path\":\"old.txt\",\"limit\":\"1\"}", false},
        {"edit", call.arguments, false},
        {"read", "{ \"limit\": 1, \"path\": \"old.txt\" }", true},
    };
    for (size_t i = 0; i < sizeof(cases)/sizeof(*cases); i++) {
        tool_call tc = {.id=call.id, .name=cases[i].name, .arguments=cases[i].args};
        chat_msg msg = {.role="assistant", .calls={.v=&tc, .len=1}};
        chat_msgs msgs = {.v=&msg, .len=1};
        tool_replay_stats stats = {0};
        tool_memory_attach_to_messages(&s, &msgs, &stats);
        TEST_ASSERT(stats.mem == cases[i].replay && stats.canonical == !cases[i].replay);
        TEST_ASSERT((msg.calls.raw_tool_text != NULL) == cases[i].replay);
        if (inkling_tool_frame(raw)) {
            buf frame = {0};
            append_inkling_assistant(&frame, "", NULL, &msg.calls, true);
            TEST_ASSERT((strstr(frame.ptr, raw) != NULL) == cases[i].replay);
            buf_free(&frame);
            append_inkling_assistant(&frame, "", NULL, &msg.calls, false);
            TEST_ASSERT(!strstr(frame.ptr, "<|content_thinking|>"));
            buf_free(&frame);
        }
        free(msg.calls.raw_tool_text);
    }
    tool_memory_remove_entry_locked(&s.tool_mem, s.tool_mem.tail);
    TEST_ASSERT(s.tool_mem.bytes == 0);
    tool_memory_free(&s.tool_mem);
    pthread_mutex_destroy(&s.tool_mu);
}

static void test_native_tool_replay(void) {
    check_native_tool_replay(
        " to=read<|message|><atem:function_calls><atem:invoke name=\"read\">"
        "<atem:parameter name=\"path\">old.txt</atem:parameter>"
        "<atem:parameter name=\"limit\">1</atem:parameter>"
        "</atem:invoke></atem:function_calls>");
    check_native_tool_replay(
        "<|message_model|><|content_thinking|>plan<|end_message|>"
        "<|message_model|>read<|content_invoke_tool_json|>"
        "{\"name\":\"read\",\"args\":{\"path\":\"old.txt\",\"limit\":1}}<|end_message|>");
}

static void test_muse_tool_calls(void) {
    const char *call="<atem:function_calls>\n<atem:invoke name=\"edit\">\n"
        "<atem:parameter name=\"path\">a b.txt</atem:parameter>\n"
        "<atem:parameter name=\"new\">  A\nB</atem:parameter>\n"
        "</atem:invoke>\n</atem:function_calls>";
    char *xml=muse_call_xml("edit",call);
    TEST_ASSERT(xml && !strcmp(xml,"<tool_call>\n<function=edit>\n"
        "<parameter=path>\na b.txt\n</parameter>\n"
        "<parameter=new>\n  A\nB\n</parameter>\n</function>\n</tool_call>"));
    free(xml);
    TEST_ASSERT(!muse_call_xml("read",call));
    TEST_ASSERT(!muse_call_xml("edit","<atem:function_calls><atem:invoke name=\"edit\">"));
    TEST_ASSERT(!muse_call_xml("tool","<atem:function_calls><atem:invoke name=\"read\">"
        "<atem:parameter name=\"path\">a</atem:parameter>"
        "<atem:parameter name=\"path\">b</atem:parameter></atem:invoke></atem:function_calls>"));
    TEST_ASSERT(!muse_call_xml("tool","<atem:function_calls><atem:invoke name=\"a b\">"
        "</atem:invoke></atem:function_calls>"));
    xml=muse_call_xml("tool","<atem:function_calls><atem:invoke name=\"clock\">"
                      "</atem:invoke></atem:function_calls>");
    TEST_ASSERT(xml && strstr(xml,"<function=clock>"));
    free(xml);
    native_tool_stream s={0};
    size_t n=6;
    char *text=muse_literal(&s,xstrdup("<tool_"),&n);
    TEST_ASSERT(!strcmp(text,"<tool_"));
    free(text);
    n=8;
    text=muse_literal(&s,xstrdup("call>1<2"),&n);
    TEST_ASSERT(!strcmp(text,"call&gt;1<2") && n==strlen(text));
    free(text);
}

static void test_qwen_tool_call_rendering(void) {
    tool_calls calls = {0};
    tool_call tc = {0};
    tc.name = xstrdup("get_weather");
    tc.arguments = xstrdup("{\"location\":\"Rome\",\"units\":\"celsius\"}");
    tool_calls_push(&calls, tc);

    buf b = {0};
    append_qwen_tool_calls_text(&b, &calls, NULL, false);
    TEST_ASSERT(strstr(b.ptr, "<tool_call>") != NULL);
    TEST_ASSERT(strstr(b.ptr, "</tool_call>") != NULL);
    TEST_ASSERT(strstr(b.ptr, "<function=get_weather>") != NULL);
    TEST_ASSERT(strstr(b.ptr, "<parameter=location>\nRome\n</parameter>") != NULL);
    TEST_ASSERT(strstr(b.ptr, "<parameter=units>\ncelsius\n</parameter>") != NULL);

    char *content = NULL;
    char *reasoning = NULL;
    tool_calls parsed = {0};
    char *cp = xstrdup(b.ptr);
    TEST_ASSERT(parse_generated_message(cp, &content, &reasoning, &parsed));
    TEST_ASSERT(parsed.len == 1);
    TEST_ASSERT(parsed.v[0].name && !strcmp(parsed.v[0].name, "get_weather"));
    TEST_ASSERT(strstr(parsed.v[0].arguments, "\"location\":\"Rome\"") != NULL);

    free(cp);
    free(content);
    free(reasoning);
    tool_calls_free(&parsed);
    buf_free(&b);
    tool_calls_free(&calls);

    tool_calls multi = {0};
    tc.name = xstrdup("bash");
    tc.arguments = xstrdup("{\"command\":\"ls\"}");
    tool_calls_push(&multi, tc);
    tc.name = xstrdup("edit");
    tc.arguments = xstrdup("{\"filePath\":\"/tmp/a\"}");
    tool_calls_push(&multi, tc);

    b = (buf){0};
    append_qwen_tool_calls_text(&b, &multi, NULL, false);
    const char *rendered_multi = b.ptr ? b.ptr : "";
    TEST_ASSERT(strstr(rendered_multi, "<tool_call>") != NULL);
    TEST_ASSERT(strstr(rendered_multi, "</tool_call>\n<tool_call>") != NULL);
    TEST_ASSERT(strstr(rendered_multi, "</tool_call>\n\n<tool_call>") == NULL);
    int count = 0;
    for (const char *p = rendered_multi; (p = strstr(p, "<tool_call>")) != NULL; p++) count++;
    TEST_ASSERT(count == 2);

    buf_free(&b);
    tool_calls_free(&multi);

    tool_calls scalar = {0};
    tc = (tool_call){
        .name = xstrdup("odd_tool"),
        .arguments = xstrdup("[1,true,null]"),
    };
    tool_calls_push(&scalar, tc);
    append_qwen_tool_calls_text(&b, &scalar, NULL, false);
    TEST_ASSERT(strstr(b.ptr, "<function=odd_tool>\n[1,true,null]</function>") != NULL);
    buf_free(&b);
    tool_calls_free(&scalar);
}

static void test_tool_separator_whitespace_is_not_content(void) {
    const char *generated =
        "<think>need a tool</think>"
        "I will inspect the files.\n\n\n\n"
        Q36_TOOL_CALLS_START "\n"
        Q36_INVOKE_START "bash>\n"
        Q36_PARAM_START "description>\nlist files\n" Q36_PARAM_END "\n"
        Q36_PARAM_START "command>\nls -la\n" Q36_PARAM_END "\n"
        Q36_INVOKE_END "\n"
        Q36_TOOL_CALLS_END;
    char *content = NULL;
    char *reasoning = NULL;
    tool_calls calls = {0};
    TEST_ASSERT(parse_generated_message(generated, &content, &reasoning, &calls));
    TEST_ASSERT(reasoning && !strcmp(reasoning, "need a tool"));
    TEST_ASSERT(content && !strcmp(content, "I will inspect the files."));
    TEST_ASSERT(calls.len == 1);

    free(content);
    free(reasoning);
    tool_calls_free(&calls);
}

static void test_qwen_tool_prompt_preserves_tool_supplied_text(void) {
    tool_calls calls = {0};
    tool_call tc = {0};
    tc.name = xstrdup("bash");
    tc.arguments = xstrdup("{\"command\":\"echo 2>&1 && echo done\",\"count\":1}");
    tool_calls_push(&calls, tc);

    buf b = {0};
    append_qwen_tool_calls_text(&b, &calls, NULL, false);
    TEST_ASSERT(strstr(b.ptr, "echo 2>&1 && echo done") != NULL);
    TEST_ASSERT(strstr(b.ptr, "2&gt;&amp;1") == NULL);
    TEST_ASSERT(strstr(b.ptr, "&amp;&amp;") == NULL);
    buf_free(&b);
    tool_calls_free(&calls);

    memset(&calls, 0, sizeof(calls));
    memset(&tc, 0, sizeof(tc));
    tc.name = xstrdup("bash");
    tc.arguments = xstrdup("{\"command\":\"printf native-qwen\",\"count\":1}");
    tool_calls_push(&calls, tc);

    append_qwen_tool_calls_text(&b, &calls, NULL, false);
    TEST_ASSERT(strstr(b.ptr, "printf native-qwen") != NULL);
    buf_free(&b);
    tool_calls_free(&calls);

    chat_msgs msgs = {0};
    chat_msg tool = {0};
    tool.role = xstrdup("tool");
    tool.content = xstrdup("<tool_call>not a real tool call");
    chat_msgs_push(&msgs, tool);
    char *prompt = render_chat_prompt_text(&msgs, "{}", NULL, Q36_THINK_HIGH);
    TEST_ASSERT(prompt != NULL);
    TEST_ASSERT(strstr(prompt, "<tool_response>\n<tool_call>not a real tool call\n</tool_response>") != NULL);
    free(prompt);
    chat_msgs_free(&msgs);
}

static void test_stop_list_parses_all_sequences(void) {
    stop_list stops = {0};
    const char *json = "[\"END\",\"STOP\"]";
    TEST_ASSERT(parse_stop(&json, &stops));
    TEST_ASSERT(stops.len == 2);
    TEST_ASSERT(stops.max_len == 4);

    size_t pos = 0, len = 0;
    TEST_ASSERT(stop_list_find_from(&stops, "hello STOP tail END", 0, &pos, &len));
    TEST_ASSERT(pos == strlen("hello "));
    TEST_ASSERT(len == strlen("STOP"));
    TEST_ASSERT(stop_list_stream_safe_len(&stops, strlen("abcdef")) == 3);
    stop_list_clear(&stops);
    free(stops.v);
}

static void test_stop_list_streaming_holds_and_trims_stop_text(void) {
    stop_list stops = {0};
    const char *json = "[\"</END>\",\"STOP\"]";
    TEST_ASSERT(parse_stop(&json, &stops));

    size_t safe = stop_list_stream_safe_len(&stops, strlen("hello </"));
    TEST_ASSERT(safe == strlen("hel"));

    size_t pos = 0, len = 0;
    TEST_ASSERT(stop_list_find_from(&stops, "answer STOP hidden", 0, &pos, &len));
    TEST_ASSERT(pos == strlen("answer "));
    TEST_ASSERT(len == strlen("STOP"));

    stop_list_clear(&stops);
    free(stops.v);
}

static char *test_nested_json_array(int depth) {
    buf b = {0};
    for (int i = 0; i < depth; i++) buf_putc(&b, '[');
    buf_putc(&b, '0');
    for (int i = 0; i < depth; i++) buf_putc(&b, ']');
    return buf_take(&b);
}

static void test_json_skip_has_nesting_limit(void) {
    char *ok = test_nested_json_array(JSON_MAX_NESTING);
    const char *p = ok;
    TEST_ASSERT(json_skip_value(&p));
    TEST_ASSERT(*p == '\0');
    free(ok);

    char *bad = test_nested_json_array(JSON_MAX_NESTING + 1);
    p = bad;
    TEST_ASSERT(!json_skip_value(&p));
    free(bad);
}

static void test_json_string_handles_surrogates(void) {
    const char *p = "\"paired \\ud83d\\ude80 lone \\ud83d text badlow \\ud83d\\u0041 low \\ude80\"";
    char *s = NULL;
    TEST_ASSERT(json_string(&p, &s));
    TEST_ASSERT(s != NULL);
    TEST_ASSERT(strstr(s, "paired \xf0\x9f\x9a\x80") != NULL);
    TEST_ASSERT(strstr(s, "lone \xef\xbf\xbd text") != NULL);
    TEST_ASSERT(strstr(s, "badlow \xef\xbf\xbd" "A") != NULL);
    TEST_ASSERT(strstr(s, "low \xef\xbf\xbd") != NULL);
    TEST_ASSERT(*p == '\0');
    free(s);
}

static void test_json_owned_replacement_is_atomic(void) {
    char *value = xstrdup("old");
    const char *p = "\"new\"";
    TEST_ASSERT(json_string_replace(&p, &value));
    TEST_ASSERT(!strcmp(value, "new"));

    p = "\"unterminated";
    TEST_ASSERT(!json_string_replace(&p, &value));
    TEST_ASSERT(!strcmp(value, "new"));
    free(value);

    int integer = 0;
    p = "NaN";
    TEST_ASSERT(!json_int(&p, &integer));
    p = "Infinity";
    TEST_ASSERT(!json_int(&p, &integer));

    double number = 0.0;
    p = "NaN";
    TEST_ASSERT(!json_number(&p, &number));
    p = "-Infinity";
    TEST_ASSERT(!json_number(&p, &number));
    p = "1e9999";
    TEST_ASSERT(!json_number(&p, &number));
}

static void test_api_parsers_reject_nonfinite_numbers(void) {
    request r;
    char err[160];

    TEST_ASSERT(!parse_chat_request(NULL, NULL,
        "{\"messages\":[],\"temperature\":NaN}", 128, 4096,
        &r, err, sizeof(err)));
    TEST_ASSERT(!parse_responses_request(NULL, NULL,
        "{\"input\":[],\"top_p\":Infinity}", 128, 4096,
        &r, err, sizeof(err)));
    TEST_ASSERT(!parse_anthropic_request(NULL, NULL,
        "{\"messages\":[],\"presence_penalty\":-Infinity}", 128, 4096,
        &r, err, sizeof(err)));
    TEST_ASSERT(!parse_completion_request(NULL,
        "{\"prompt\":\"hello\",\"frequency_penalty\":1e9999}", 128, 4096,
        &r, err, sizeof(err)));
}

static void test_api_parsers_reject_malformed_duplicate_strings(void) {
    request r;
    char err[160];

    TEST_ASSERT(!parse_chat_request(NULL, NULL,
        "{\"messages\":[],\"model\":\"first\",\"model\":\"unterminated}",
        128, 4096, &r, err, sizeof(err)));
    TEST_ASSERT(!parse_responses_request(NULL, NULL,
        "{\"input\":[],\"instructions\":\"first\",\"instructions\":\"unterminated}",
        128, 4096, &r, err, sizeof(err)));
    TEST_ASSERT(!parse_anthropic_request(NULL, NULL,
        "{\"messages\":[],\"system\":\"first\",\"system\":\"unterminated}",
        128, 4096, &r, err, sizeof(err)));
    TEST_ASSERT(!parse_completion_request(NULL,
        "{\"prompt\":\"hello\",\"model\":\"first\",\"model\":\"unterminated}",
        128, 4096, &r, err, sizeof(err)));
}

static void test_model_metadata_clamps_completion_to_context(void) {
    buf b = {0};
    append_model_json_values(&b, 32768, 262144, NULL);
    TEST_ASSERT(strstr(b.ptr, "\"context_length\":32768") != NULL);
    TEST_ASSERT(strstr(b.ptr, "\"max_completion_tokens\":32768") != NULL);
    buf_free(&b);

    append_model_json_values(&b, 100000, 4096, NULL);
    TEST_ASSERT(strstr(b.ptr, "\"context_length\":100000") != NULL);
    TEST_ASSERT(strstr(b.ptr, "\"max_completion_tokens\":4096") != NULL);
    buf_free(&b);
}

static void test_gguf_counts_are_rejected_before_allocation(void) {
    char path[] = "/tmp/q36-bad-counts.XXXXXX";
    int fd = mkstemp(path);
    TEST_ASSERT(fd >= 0);
    if (fd < 0) return;
    uint8_t header[32] = {0};
    memcpy(header, "GGUF", 4);
    header[4] = 3;
    memset(header + 16, 0xff, 8);
    TEST_ASSERT(write(fd, header, sizeof(header)) == (ssize_t)sizeof(header));
    close(fd);

    pid_t pid = fork();
    TEST_ASSERT(pid >= 0);
    if (pid == 0) {
        q36_engine *engine = NULL;
        q36_engine_options opt = {
            .model_path = path,
            .backend = Q36_BACKEND_CPU,
        };
        int rc = q36_engine_open(&engine, &opt);
        q36_engine_close(engine);
        _exit(rc == 0 ? 0 : 1);
    }
    if (pid > 0) {
        int status = 0;
        TEST_ASSERT(waitpid(pid, &status, 0) == pid);
        TEST_ASSERT(WIFEXITED(status));
        TEST_ASSERT(WEXITSTATUS(status) != 0);
    }
    if (access("./gguf-tools/qwen36-quantize", X_OK) == 0) {
        pid = fork();
        TEST_ASSERT(pid >= 0);
        if (pid == 0) {
            execl("./gguf-tools/qwen36-quantize", "qwen36-quantize",
                  "--in", path, "--allow-synthetic-imatrix", "--dry-run",
                  (char *)NULL);
            _exit(127);
        }
        if (pid > 0) {
            int status = 0;
            TEST_ASSERT(waitpid(pid, &status, 0) == pid);
            TEST_ASSERT(WIFEXITED(status));
            TEST_ASSERT(WEXITSTATUS(status) != 0);
        }
    }
    unlink(path);
}

static void test_http_request_read_errors(void) {
    /* Exercise the wire response before any request can reach inference. */
    const char *body = "POST /v1/responses HTTP/1.1\r\nContent-Length: 2\r\n\r\n{";
    const struct {
        const char *input;
        int status;
    } cases[] = {
        {"POST /v1/responses HTTP/1.1\r\n", 408},
        {body, 408},
        {"bad\r\n\r\n", 400},
        {"POST / HTTP/1.1\r\nContent-Length: 67108865\r\n\r\n", 400},
        {"OPTIONS /v1/responses HTTP/1.1\r\nContent-Length: 2\r\n\r\n{}", 200},
    };
    server s = {0};
    pthread_mutex_init(&s.mu, NULL);
    s.slot_count = 1;
    pthread_cond_init(&s.clients_cv, NULL);
    for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); i++) {
        int sv[2] = {-1, -1};
        TEST_ASSERT(socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0);
        if (sv[0] < 0 || sv[1] < 0) break;
        struct timeval tv = {.tv_usec = 20000};
        /* A nonblocking read of the same partial request returns EAGAIN
         * immediately, including in sandboxes that disallow SO_RCVTIMEO. */
        int rc = setsockopt(sv[0], SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
        if (rc && (errno == EPERM || errno == EACCES))
            rc = fcntl(sv[0], F_SETFL, O_NONBLOCK);
        if (rc) {
            TEST_ASSERT(false);
            close(sv[0]);
            close(sv[1]);
            break;
        }
        TEST_ASSERT(send_all(sv[1], cases[i].input, strlen(cases[i].input)));

        client_arg *ca = xmalloc(sizeof(*ca));
        *ca = (client_arg){.srv = &s, .fd = sv[0]};
        client_main(ca);
        char *out = read_socket_text(sv[1]);
        int status = 0;
        TEST_ASSERT(sscanf(out, "HTTP/1.1 %d", &status) == 1 && status == cases[i].status);
        if (cases[i].status == 408) {
            TEST_ASSERT(strstr(out, "408 Request Timeout") != NULL);
            TEST_ASSERT(strstr(out, "request timed out") != NULL);
            TEST_ASSERT(strstr(out, "\"type\":\"request_timeout\"") != NULL);
        }
        free(out);
        close(sv[1]);
    }
    int sv[2];
    if (socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0) {
        http_request hr = {0};
        TEST_ASSERT(send_all(sv[1], body, strlen(body)));
        close(sv[1]);
        TEST_ASSERT(read_http_headers(sv[0], &hr) == 0 && read_http_body(sv[0], &hr) == 400);
        http_request_free(&hr);
        close(sv[0]);
    } else TEST_ASSERT(false);
    pthread_cond_destroy(&s.clients_cv);
    pthread_mutex_destroy(&s.mu);
}

/* Send one request through client_main() and return the reply. */
static char *test_client_reply(server *s, const char *request) {
    int sv[2];
    if (socketpair(AF_UNIX, SOCK_STREAM, 0, sv)) { TEST_ASSERT(false); return xstrdup(""); }
    TEST_ASSERT(send_all(sv[1], request, strlen(request)));
    TEST_ASSERT(shutdown(sv[1], SHUT_WR) == 0);
    client_arg *ca = xmalloc(sizeof(*ca));
    *ca = (client_arg){.srv = s, .fd = sv[0]};
    client_main(ca);
    char *out = read_socket_text(sv[1]);
    close(sv[1]);
    return out;
}

static void test_api_keys(void) {
    api_keys k = {0};
    char err[600];
    api_keys_add_list(&k, " one ,,two,");
    TEST_ASSERT(k.len == 2 && !strcmp(k.v[0], "one") && !strcmp(k.v[1], "two"));
    char path[] = "/tmp/q36-keys-XXXXXX";
    int fd = mkstemp(path);
    static const char file[] = "# comment\n\nthree\r\n  four  \nfive";
    TEST_ASSERT(fd >= 0 && write(fd, file, sizeof(file) - 1) == (ssize_t)sizeof(file) - 1);
    TEST_ASSERT(api_keys_add_file(&k, path, err, sizeof(err)) && k.len == 5);
    TEST_ASSERT(!strcmp(k.v[2], "three") && !strcmp(k.v[3], "four") && !strcmp(k.v[4], "five"));
    static const char utf16[] = "s\0i\0x\0\n\0";
    TEST_ASSERT(ftruncate(fd, 0) == 0 && pwrite(fd, utf16, sizeof(utf16) - 1, 0) == (ssize_t)sizeof(utf16) - 1);
    TEST_ASSERT(!api_keys_add_file(&k, path, err, sizeof(err)) && k.len == 5);
    close(fd);
    unlink(path);
    TEST_ASSERT(!api_keys_add_file(&k, path, err, sizeof(err)) && strstr(err, "cannot open"));

    server s;
    memset(&s, 0, sizeof(s));
    pthread_mutex_init(&s.mu, NULL);
    pthread_mutex_init(&s.metrics.mu, NULL);
    pthread_cond_init(&s.clients_cv, NULL);
    s.keys = k;
    /* An unknown path answers 404 once the key is accepted, without a model. */
    static const struct { const char *head; int status; } cases[] = {
        {"GET /nope HTTP/1.1\r\nAuthorization: Bearer one\r\n", 404},
        {"GET /nope HTTP/1.1\r\nauthorization:bearer two\r\n", 404},
        {"GET /nope HTTP/1.1\r\nAuthorization: three\r\n", 404},
        {"GET /nope HTTP/1.1\r\nX-Api-Key: four\r\n", 404},
        {"GET /nope HTTP/1.1\r\nAuthorization:\r\nX-API-KEY: five \r\n", 404},
        {"GET /nope HTTP/1.1\r\nAuthorization: Bearer bad\r\nX-Api-Key: one\r\n", 401},
        {"GET /nope HTTP/1.1\r\n", 401},
        {"GET /nope HTTP/1.1\r\nAuthorization: Bearer \r\n", 401},
        {"GET /nope HTTP/1.1\r\nAuthorization: Bearer on\r\n", 401},
        {"GET /nope HTTP/1.1\r\nAuthorization: Bearer onee\r\n", 401},
        {"GET /nope HTTP/1.1\r\nAuthorization: Bearer one,two\r\n", 401},
        {"GET /nope HTTP/1.1\r\nX-Authorization: Bearer one\r\n", 401},
        {"GET /nope?key=one HTTP/1.1\r\n", 401},
        {"GET /v1/models HTTP/1.1\r\n", 401},
        {"GET /metrics HTTP/1.1\r\n", 401},
        {"POST /v1/chat/completions HTTP/1.1\r\nContent-Length: 60000000\r\n", 401},
        {"POST /v1/messages HTTP/1.1\r\n", 401},
        {"GET /health HTTP/1.1\r\n", 200},
        {"GET /v1/health HTTP/1.1\r\n", 200},
        {"OPTIONS /v1/chat/completions HTTP/1.1\r\n", 200},
    };
    unsigned refused = 0;
    for (size_t i = 0; i < sizeof(cases)/sizeof(*cases); i++) {
        char req[256];
        snprintf(req, sizeof(req), "%s\r\n", cases[i].head);
        char *out = test_client_reply(&s, req);
        int status = 0;
        bool ok = sscanf(out, "HTTP/1.1 %d", &status) == 1 && status == cases[i].status;
        if (status == 401) {
            refused++;
            ok = ok && strstr(out, "401 Unauthorized\r\n") && strstr(out, "\r\nWWW-Authenticate: Bearer\r\n") &&
                 strstr(out, "\"Invalid API Key\"") && strstr(out, "\"authentication_error\"") &&
                 !strstr(out, "{\"type\":\"error\",") == !strstr(cases[i].head, "/v1/messages");
        }
        if (!ok) fprintf(stderr, "API key case %zu: %s\n", i, out);
        TEST_ASSERT(ok);
        free(out);
    }
    TEST_ASSERT(s.metrics.unauthorized == refused && s.clients == 0);
    api_keys_free(&s.keys);
    TEST_ASSERT(s.keys.len == 0);
    char *open = test_client_reply(&s, "GET /nope HTTP/1.1\r\n\r\n");
    TEST_ASSERT(strstr(open, "HTTP/1.1 404 "));
    free(open);
    pthread_cond_destroy(&s.clients_cv);
    pthread_mutex_destroy(&s.metrics.mu);
    pthread_mutex_destroy(&s.mu);
}

static void *test_client_enter(void *arg) {
    server_client_enter(arg);
    return NULL;
}

static void test_connection_limits(void) {
    server s;
    memset(&s, 0, sizeof(s));
    pthread_mutex_init(&s.mu, NULL);
    pthread_mutex_init(&s.metrics.mu, NULL);
    pthread_cond_init(&s.clients_cv, NULL);
    s.slot_count = 1;
    /* Refused before any body arrives. The other uploads keep their share. */
    s.upload_bytes = Q36_SERVER_UPLOAD_BYTES - 100;
    static const struct { const char *path; const char *status; } cases[] = {
        {"/v1/chat/completions", "HTTP/1.1 503 Service Unavailable\r\n"},
        {"/v1/messages", "HTTP/1.1 529 Overloaded\r\n"},
    };
    for (int i = 0; i < 2; i++) {
        char req[128];
        snprintf(req, sizeof(req), "POST %s HTTP/1.1\r\nContent-Length: 101\r\n\r\n", cases[i].path);
        char *out = test_client_reply(&s, req);
        TEST_ASSERT(!strncmp(out, cases[i].status, strlen(cases[i].status)));
        TEST_ASSERT(strstr(out, "\r\nRetry-After: 5\r\n") && strstr(out, "\"overloaded_error\""));
        TEST_ASSERT(s.upload_bytes == Q36_SERVER_UPLOAD_BYTES - 100);
        free(out);
    }
    /* A body that ends early gives its share back. */
    char *out = test_client_reply(&s, "POST /v1/completions HTTP/1.1\r\nContent-Length: 100\r\n\r\n{");
    TEST_ASSERT(strstr(out, "HTTP/1.1 400 ") && s.upload_bytes == Q36_SERVER_UPLOAD_BYTES - 100);
    free(out);

    s.clients = s.max_clients = 2;
    pthread_t th;
    TEST_ASSERT(pthread_create(&th, NULL, test_client_enter, &s) == 0);
    usleep(20000);
    pthread_mutex_lock(&s.mu);
    TEST_ASSERT(s.clients == 2);
    pthread_mutex_unlock(&s.mu);
    client_done(&s);
    pthread_join(th, NULL);
    TEST_ASSERT(s.clients == 2);

    http_request r = {.deadline = now_sec() - 1};
    char c;
    TEST_ASSERT(http_recv(-1, &r, &c, 1) < 0 && http_read_error(-1, 0) == 408);
    double last = 0;
    TEST_ASSERT(log_due(&last) && !log_due(&last));
    pthread_cond_destroy(&s.clients_cv);
    pthread_mutex_destroy(&s.metrics.mu);
    pthread_mutex_destroy(&s.mu);
}

/* Run one stand-in session: it answers each request with its token limit. */
typedef struct { server *s; bool hold; int order[64], count; } test_worker;

static void *test_worker_main(void *arg) {
    test_worker *w = arg;
    for (;;) {
        job *j = dequeue(w->s);
        if (!j) return NULL;
        metrics_start(&w->s->metrics);
        pthread_mutex_lock(&w->s->mu);
        w->order[w->count++] = j->req.max_tokens;
        while (w->hold) pthread_cond_wait(&w->s->cv, &w->s->mu);
        pthread_mutex_unlock(&w->s->mu);
        pthread_mutex_lock(&j->mu);
        j->responding = true;
        pthread_mutex_unlock(&j->mu);
        j->req.metrics.outcome = "stop";
        http_response(j->fd, 200, "application/json", "{}");
        metrics_finish(&w->s->metrics, &j->req, now_sec());
        pthread_mutex_lock(&j->mu);
        j->done = true;
        pthread_cond_signal(&j->cv);
        pthread_mutex_unlock(&j->mu);
    }
}

typedef struct { server *s; job j; int fd; } test_client;

/* The part of client_main() after parsing, which needs a model. */
static bool test_queue_add(server *s, test_client *c, int id) {
    int sv[2];
    if (!server_queue_enter(s)) return false;
    TEST_ASSERT(socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0);
    memset(c, 0, sizeof(*c));
    c->s = s;
    c->fd = sv[1];
    c->j.fd = sv[0];
    request_init(&c->j.req, REQ_COMPLETION, id);
    pthread_mutex_init(&c->j.mu, NULL);
    pthread_cond_init(&c->j.cv, NULL);
    TEST_ASSERT(enqueue(s, &c->j));
    return true;
}

static void test_queue_end(test_client *c) {
    pthread_mutex_lock(&c->j.mu);
    server_wait_job_locked(c->s, &c->j);
    pthread_mutex_unlock(&c->j.mu);
    server_queue_leave(c->s);
    request_free(&c->j.req);
    pthread_cond_destroy(&c->j.cv);
    pthread_mutex_destroy(&c->j.mu);
    close(c->j.fd);
    close(c->fd);
}

static int test_queue_waiting(server *s) {
    pthread_mutex_lock(&s->metrics.mu);
    int n = s->metrics.waiting;
    pthread_mutex_unlock(&s->metrics.mu);
    return n;
}

static void test_request_queue(void) {
    server s;
    memset(&s, 0, sizeof(s));
    pthread_mutex_init(&s.mu, NULL);
    pthread_mutex_init(&s.metrics.mu, NULL);
    pthread_cond_init(&s.cv, NULL);
    pthread_cond_init(&s.clients_cv, NULL);
    s.slot_count = 1;
    s.queue_max = Q36_SERVER_QUEUE_DEFAULT;
    test_worker w = {.s = &s, .hold = true};
    pthread_t th;
    TEST_ASSERT(pthread_create(&th, NULL, test_worker_main, &w) == 0);
    enum { N = Q36_SERVER_QUEUE_DEFAULT + 1 };
    test_client *c = xmalloc((N + 1) * sizeof(*c));
    for (int i = 0; i < N; i++) TEST_ASSERT(test_queue_add(&s, &c[i], i));
    while (test_queue_waiting(&s) != N - 1) usleep(1000);
    TEST_ASSERT(!test_queue_add(&s, &c[N], N));
    /* Refused before the body, and other endpoints still answer. */
    char *out = test_client_reply(&s, "POST /v1/chat/completions HTTP/1.1\r\nContent-Length: 9\r\n\r\n");
    TEST_ASSERT(strstr(out, "HTTP/1.1 503 ") && strstr(out, "Server is overloaded: 20 requests are already waiting"));
    free(out);
    out = test_client_reply(&s, "GET /health HTTP/1.1\r\n\r\n");
    TEST_ASSERT(strstr(out, "HTTP/1.1 200 "));
    free(out);
    TEST_ASSERT(s.metrics.queue_full == 1 && s.admitted == N);

    /* Clients that leave free the first, a middle and the last place. */
    static const int gone[] = {1, 7, N - 1};
    for (int i = 0; i < 3; i++) {
        close(c[gone[i]].fd);
        c[gone[i]].fd = -1;
        test_queue_end(&c[gone[i]]);
    }
    TEST_ASSERT(s.admitted == N - 3 && test_queue_waiting(&s) == N - 4);
    TEST_ASSERT(s.metrics.requests[ENDPOINT_COMPLETIONS][OUTCOME_CANCELLED] == 3);
    TEST_ASSERT(test_queue_add(&s, &c[N], N));

    pthread_mutex_lock(&s.mu);
    w.hold = false;
    pthread_cond_broadcast(&s.cv);
    pthread_mutex_unlock(&s.mu);
    for (int i = 0; i <= N; i++) if (i != gone[0] && i != gone[1] && i != gone[2]) test_queue_end(&c[i]);
    pthread_mutex_lock(&s.mu);
    s.stopping = true;
    pthread_cond_broadcast(&s.cv);
    pthread_mutex_unlock(&s.mu);
    pthread_join(th, NULL);
    TEST_ASSERT(s.admitted == 0 && !s.head && !s.tail && w.count == N + 1 - 3);
    for (int i = 1; i < w.count; i++) TEST_ASSERT(w.order[i] > w.order[i - 1]);
    TEST_ASSERT(s.metrics.waiting == 0 && s.metrics.running == 0);

    /* Bad requests give their place back. */
    out = test_client_reply(&s, "POST /v1/completions HTTP/1.1\r\nContent-Length: 2\r\n\r\n[]");
    TEST_ASSERT(strstr(out, "HTTP/1.1 400 ") && s.admitted == 0 && s.upload_bytes == 0);
    free(out);
    free(c);
    pthread_cond_destroy(&s.clients_cv);
    pthread_cond_destroy(&s.cv);
    pthread_mutex_destroy(&s.metrics.mu);
    pthread_mutex_destroy(&s.mu);
}

static void test_prompt_progress(void) {
    int sv[2];
    if (socketpair(AF_UNIX, SOCK_STREAM, 0, sv)) { TEST_ASSERT(false); return; }
    job j;
    memset(&j, 0, sizeof(j));
    j.fd = sv[0];
    pthread_mutex_init(&j.mu, NULL);
    request_init(&j.req, REQ_CHAT, 8);
    thinking_switch sw = {0};
    const char *p = "true", *bad = "3";
    TEST_ASSERT(parse_generation_option(&p, "return_progress", &j.req, &sw) && j.req.return_progress);
    TEST_ASSERT(!parse_generation_option(&bad, "return_progress", &j.req, &sw));
    j.req.stream = true;
    for (int i = 0; i < 200; i++) q36_tokens_push(&j.req.prompt, 1);

    TEST_ASSERT(!job_cancelled(&j));            /* Queued. */
    j.progress.total = 200;
    j.progress.cache = 50;
    j.progress.start = now_sec();
    j.progress.sent = 0;
    job_note_progress(&j, 50);
    job_note_progress(&j, 100);                 /* Too soon. */
    job_note_progress(&j, 200);                 /* The last one always goes out. */
    j.responding = true;
    j.next_ping = 1;
    TEST_ASSERT(!job_cancelled(&j));            /* A plain ping once the answer has started. */
    job_note_progress(&j, 200);
    shutdown(sv[0], SHUT_WR);
    char *out = read_socket_text(sv[1]);
    static const char *const want[] = {
        "text/event-stream", "{\"total\":200,\"cache\":0,\"processed\":0,\"time_ms\":0}",
        "{\"total\":200,\"cache\":50,\"processed\":50,", "{\"total\":200,\"cache\":50,\"processed\":200,",
        ": keep-alive\n\n"};
    const char *at = out;
    for (size_t i = 0; i < sizeof(want)/sizeof(*want); i++) {
        at = at ? strstr(at, want[i]) : NULL;
        TEST_ASSERT(at);
    }
    int chunks = 0;
    for (const char *q = out; (q = strstr(q, "\"prompt_progress\"")); q++) chunks++;
    TEST_ASSERT(chunks == 3 && at && at[strlen(want[4])] == 0);
    free(out);
    request_free(&j.req);
    pthread_mutex_destroy(&j.mu);
    close(sv[0]);
    close(sv[1]);
}

static void test_client_socket_nonblocking_flag(void) {
    int sv[2];
    TEST_ASSERT(socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0);
    if (sv[0] < 0 || sv[1] < 0) return;
    set_client_socket_nonblocking(sv[0]);
    int flags = fcntl(sv[0], F_GETFL, 0);
    TEST_ASSERT(flags >= 0);
    TEST_ASSERT((flags & O_NONBLOCK) != 0);
    close(sv[0]);
    close(sv[1]);
}

static void test_thinking_state_tracks_prompt_and_generated_tags(void) {
    request r;
    request_init(&r, REQ_CHAT, 128);
    r.think_mode = Q36_THINK_HIGH;
    r.prompt_text = xstrdup("<|im_start|>assistant\n<think>");
    thinking_state st = thinking_state_from_prompt(&r);
    TEST_ASSERT(st.inside == true);
    TEST_ASSERT(thinking_loop_boundary("word", 4, true, 0));
    TEST_ASSERT(!thinking_loop_boundary("x</thi", 6, false, 0));
    TEST_ASSERT(!thinking_loop_boundary("x<tool_c", 8, true, 0));
    TEST_ASSERT(!thinking_loop_boundary("x<tool_call>args", 16, true, 1));
    thinking_state_feed(&st, "reasoning body", strlen("reasoning body"));
    TEST_ASSERT(st.inside == true);
    thinking_state_feed(&st, "</thi", strlen("</thi"));
    TEST_ASSERT(st.inside == true);
    thinking_state_feed(&st, "nk>answer", strlen("nk>answer"));
    TEST_ASSERT(st.inside == false);
    thinking_state_feed(&st, "<thi", strlen("<thi"));
    TEST_ASSERT(st.inside == false);
    thinking_state_feed(&st, "nk>more", strlen("nk>more"));
    TEST_ASSERT(st.inside == true);
    request_free(&r);

    request_init(&r, REQ_CHAT, 128);
    r.think_mode = Q36_THINK_NONE;
    r.prompt_text = xstrdup("<|im_start|>assistant\n</think>");
    st = thinking_state_from_prompt(&r);
    TEST_ASSERT(st.inside == false);
    request_free(&r);
}

static void test_thinking_checkpoint_canonicalization_gate(void) {
    request r;
    request_init(&r, REQ_CHAT, 128);
    r.think_mode = Q36_THINK_HIGH;
    thinking_state st = {.inside = true};

    TEST_ASSERT(!should_canonicalize_thinking_checkpoint(&r, &st, "length"));
    TEST_ASSERT(!should_canonicalize_thinking_checkpoint(&r, &st, "stop"));

    st.inside = false;
    TEST_ASSERT(!should_canonicalize_thinking_checkpoint(&r, &st, "length"));
    TEST_ASSERT(should_canonicalize_thinking_checkpoint(&r, &st, "stop"));

    r.prompt_preserves_reasoning = true;
    TEST_ASSERT(!should_canonicalize_thinking_checkpoint(&r, &st, "stop"));
    r.prompt_preserves_reasoning = false;
    r.has_tools = true;
    TEST_ASSERT(!should_canonicalize_thinking_checkpoint(&r, &st, "stop"));
    r.has_tools = false;
    r.think_mode = Q36_THINK_NONE;
    TEST_ASSERT(should_canonicalize_thinking_checkpoint(&r, &st, "stop"));
    TEST_ASSERT(!should_canonicalize_thinking_checkpoint(&r, &st, "length"));

    request_free(&r);
}

static void test_tool_marker_state_ignores_orphan_end(void) {
    bool start = false, end = false, orphan = false;
    qwen_tool_decode_tracker tracker;
    qwen_tool_decode_tracker_init(&tracker);
    observe_tool_markers(&tracker, "reasoning </tool_call>", &start, &end, &orphan);
    TEST_ASSERT(!start && !end && orphan);
    const char *raw = "<tool_call><function=bash></function></tool_call>";
    for (size_t n = 1; n <= strlen(raw); n++)
        qwen_tool_decode_tracker_update(&tracker, raw, n);
    orphan = false;
    observe_tool_markers(&tracker, raw, &start, &end, &orphan);
    TEST_ASSERT(start && end && !orphan);
}
static void test_canonical_rewrite_rebuilds_when_live_tail_changes(void) {
    /* Regression for the first canonical-KV rewrite attempt: replacing a small
     * live suffix looks tempting because the raw SWA ring may still contain the
     * needed rows, but compressed KV counters and compressor/indexer frontiers
     * are already past the shared prefix.  Until those graph frontiers can be
     * restored exactly, every rewrite behind the live end must rebuild or load a
     * disk checkpoint. */
    TEST_ASSERT(q36_session_rewrite_requires_rebuild(19296, 19290, 19081));
    TEST_ASSERT(q36_session_rewrite_requires_rebuild(1024, 1030, 1000));
    TEST_ASSERT(q36_session_rewrite_requires_rebuild(1024, 900, 900));

    TEST_ASSERT(!q36_session_rewrite_requires_rebuild(1024, 1024, 1024));
    TEST_ASSERT(!q36_session_rewrite_requires_rebuild(1024, 1100, 1024));
}

static void test_kv_cache_store_len_uses_configured_boundary(void) {
    kv_disk_cache kc = {0};
    kc.opt = kv_cache_default_options();
    TEST_ASSERT(kv_cache_store_len(&kc, 11011) == 10240);
    TEST_ASSERT(kv_cache_store_len(&kc, 1695) == 1695);

    kc.opt.boundary_trim_tokens = 0;
    kc.opt.boundary_align_tokens = 1000;
    TEST_ASSERT(kv_cache_store_len(&kc, 3500) == 3000);

    kc.opt.boundary_align_tokens = 0;
    TEST_ASSERT(kv_cache_store_len(&kc, 3500) == 3500);
}

static void test_kv_quant_bits(void) {
    TEST_ASSERT(kv_quant_bits_valid(1));
    TEST_ASSERT(kv_quant_bits_valid(3));
    TEST_ASSERT(kv_quant_bits_valid(8));
    TEST_ASSERT(!kv_quant_bits_valid(0));
    TEST_ASSERT(!kv_quant_bits_valid(7));
}

static void test_kv_cache_continued_uses_aligned_frontiers(void) {
    kv_disk_cache kc = {0};
    kc.enabled = true;
    kc.opt = kv_cache_default_options();

    TEST_ASSERT(kv_cache_continued_store_target(&kc, 10239) == 0);
    TEST_ASSERT(kv_cache_continued_store_target(&kc, 10240) == 10240);

    kc.continued_last_store_tokens = 4096;
    TEST_ASSERT(kv_cache_continued_store_target(&kc, 10240) == 10240);

    kc.continued_last_store_tokens = 24576;
    TEST_ASSERT(kv_cache_continued_store_target(&kc, 30720) == 30720);

    kc.continued_last_store_tokens = 10240;
    TEST_ASSERT(kv_cache_continued_store_target(&kc, 18432) == 0);
    TEST_ASSERT(kv_cache_continued_store_target(&kc, 20480) == 20480);

    kc.opt.boundary_align_tokens = 0;
    kc.continued_last_store_tokens = 20480;
    TEST_ASSERT(kv_cache_continued_store_target(&kc, 29999) == 0);
    TEST_ASSERT(kv_cache_continued_store_target(&kc, 30000) == 30000);
}

static void test_sha1_bytes_hex_matches_known_vector(void) {
    char sha[41];
    sha1_bytes_hex("abc", 3, sha);
    TEST_ASSERT(!strcmp(sha, "a9993e364706816aba3e25717850c26c9cd0d89d"));
}

static void test_kv_stub_file(const char *dir, const char *sha,
                              uint8_t reason, uint32_t tokens, uint32_t hits,
                              uint64_t last_used, uint64_t payload_bytes) {
    char name[44];
    snprintf(name, sizeof(name), "%.40s.kv", sha);
    char *path = path_join(dir, name);
    FILE *fp = fopen(path, "wb");
    TEST_ASSERT(fp != NULL);
    if (!fp) {
        free(path);
        return;
    }

    uint8_t h[KV_CACHE_FIXED_HEADER];
    kv_fill_header(h, 2, reason, 0, tokens, hits, 32768, 100, last_used, payload_bytes);
    uint8_t text_len[4] = {0};
    TEST_ASSERT(fwrite(h, 1, sizeof(h), fp) == sizeof(h));
    TEST_ASSERT(fwrite(text_len, 1, sizeof(text_len), fp) == sizeof(text_len));
    for (uint64_t i = 0; i < payload_bytes; i++) {
        TEST_ASSERT(fputc(0, fp) != EOF);
    }
    TEST_ASSERT(fclose(fp) == 0);
    free(path);
}

static void test_kv_cache_entry_can_be_touched_twice(void) {
    char tmpl[] = "/tmp/q36-kv-retain-test.XXXXXX";
    char *dir = mkdtemp(tmpl);
    TEST_ASSERT(dir != NULL);
    if (!dir) return;

    const char *sha = "1111111111111111111111111111111111111111";
    test_kv_stub_file(dir, sha, KV_REASON_COLD, 512, 0, 100, 0);
    char name[44];
    snprintf(name, sizeof(name), "%.40s.kv", sha);
    char *path = path_join(dir, name);

    TEST_ASSERT(kv_cache_touch_file(path, 1));
    TEST_ASSERT(access(path, F_OK) == 0);
    TEST_ASSERT(kv_cache_touch_file(path, 2));
    TEST_ASSERT(access(path, F_OK) == 0);

    FILE *fp = fopen(path, "rb");
    TEST_ASSERT(fp != NULL);
    if (fp) {
        kv_entry e = {0};
        uint32_t text_bytes = 0;
        TEST_ASSERT(kv_read_header(fp, &e, &text_bytes));
        TEST_ASSERT(e.hits == 2);
        fclose(fp);
    }

    unlink(path);
    free(path);
    rmdir(dir);
}

static void test_kv_text_stub_file(const char *dir, const char *text,
                                   uint32_t tokens, uint64_t payload_bytes) {
    char sha[41];
    sha1_bytes_hex(text, strlen(text), sha);
    char name[44];
    snprintf(name, sizeof(name), "%.40s.kv", sha);
    char *path = path_join(dir, name);
    FILE *fp = fopen(path, "wb");
    TEST_ASSERT(fp != NULL);
    if (!fp) {
        free(path);
        return;
    }

    uint8_t h[KV_CACHE_FIXED_HEADER];
    kv_fill_header(h, 2, KV_REASON_COLD, 0, tokens, 0, 32768, 100, 100, payload_bytes);
    uint8_t text_len[4];
    le_put32(text_len, (uint32_t)strlen(text));
    TEST_ASSERT(fwrite(h, 1, sizeof(h), fp) == sizeof(h));
    TEST_ASSERT(fwrite(text_len, 1, sizeof(text_len), fp) == sizeof(text_len));
    TEST_ASSERT(fwrite(text, 1, strlen(text), fp) == strlen(text));
    for (uint64_t i = 0; i < payload_bytes; i++) {
        TEST_ASSERT(fputc(0, fp) != EOF);
    }
    TEST_ASSERT(fclose(fp) == 0);
    free(path);
}

static void test_kv_cache_lookup_uses_longest_text_prefix(void) {
    char tmpl[] = "/tmp/q36-kv-text-prefix-test.XXXXXX";
    char *dir = mkdtemp(tmpl);
    TEST_ASSERT(dir != NULL);
    if (!dir) return;

    const char *short_text = "transcript prefix";
    const char *long_text = "transcript prefix with sampled token bytes";
    test_kv_text_stub_file(dir, short_text, 512, 0);
    test_kv_text_stub_file(dir, long_text, 768, 0);

    kv_disk_cache kc = {0};
    kc.enabled = true;
    kc.dir = xstrdup(dir);
    kc.opt = kv_cache_default_options();

    int idx = kv_cache_find_text_prefix(&kc,
        "transcript prefix with sampled token bytes and suffix",
        2, 32768);
    TEST_ASSERT(idx >= 0);
    TEST_ASSERT(idx >= 0 && kc.entry[idx].tokens == 768);
    TEST_ASSERT(idx >= 0 && kc.entry[idx].text_bytes == strlen(long_text));
    TEST_ASSERT(kv_cache_find_text_prefix(&kc, "transcript prefiX", 2, 32768) < 0);

    kv_cache_close(&kc);
    char short_sha[41], long_sha[41];
    sha1_bytes_hex(short_text, strlen(short_text), short_sha);
    sha1_bytes_hex(long_text, strlen(long_text), long_sha);
    char short_name[44], long_name[44];
    snprintf(short_name, sizeof(short_name), "%.40s.kv", short_sha);
    snprintf(long_name, sizeof(long_name), "%.40s.kv", long_sha);
    char *short_path = path_join(dir, short_name);
    char *long_path = path_join(dir, long_name);
    unlink(short_path);
    unlink(long_path);
    free(short_path);
    free(long_path);
    rmdir(dir);
}

static void test_kv_tool_map_filters_by_qwen_tool_text(void) {
    const char *qwen_tool_keep =
        "\n\n<tool_call>\n<function=bash>\n"
        "<parameter=command>\npwd\n</parameter>\n"
        "</function>\n</tool_call>";
    const char *qwen_tool_drop =
        "\n\n<tool_call>\n<function=bash>\n"
        "<parameter=command>\nzzzz\n</parameter>\n"
        "</function>\n</tool_call>";

    server src = {0}, dst = {0};
    pthread_mutex_init(&src.tool_mu, NULL);
    pthread_mutex_init(&dst.tool_mu, NULL);
    tool_memory_put(&src, "call_invalid", "<tool_call>{}</tool_call>");
    TEST_ASSERT(!tool_memory_has_id(&src, "call_invalid"));
    tool_memory_put(&src, "call_keep", qwen_tool_keep);
    tool_memory_put(&src, "call_drop", qwen_tool_drop);

    FILE *fp = tmpfile();
    TEST_ASSERT(fp != NULL);
    uint64_t bytes = 0;
    TEST_ASSERT(kv_tool_map_write(&src, fp, qwen_tool_keep, &bytes));
    TEST_ASSERT(bytes > 0);
    rewind(fp);
    TEST_ASSERT(kv_tool_map_load_from_pos(&dst, fp, NULL) == 1);

    chat_msgs msgs = {0};
    chat_msg a = {0};
    a.role = xstrdup("assistant");
    tool_call keep = {.id = xstrdup("call_keep"), .name = xstrdup("bash"), .arguments = xstrdup("{}")};
    tool_calls_push(&a.calls, keep);
    chat_msgs_push(&msgs, a);
    chat_msg b = {0};
    b.role = xstrdup("assistant");
    tool_call drop = {.id = xstrdup("call_drop"), .name = xstrdup("bash"), .arguments = xstrdup("{}")};
    tool_calls_push(&b.calls, drop);
    chat_msgs_push(&msgs, b);
    tool_replay_stats stats = {0};
    tool_memory_attach_to_messages(&dst, &msgs, &stats);
    TEST_ASSERT(msgs.v[0].calls.raw_tool_text != NULL);
    TEST_ASSERT(msgs.v[1].calls.raw_tool_text == NULL);
    TEST_ASSERT(stats.disk == 1);
    TEST_ASSERT(stats.canonical == 1);
    TEST_ASSERT(stats.missing_ids == 1);
    TEST_ASSERT(strstr(msgs.v[0].calls.raw_tool_text, "pwd") != NULL);
    TEST_ASSERT(strstr(msgs.v[0].calls.raw_tool_text, "zzzz") == NULL);

    chat_msgs_free(&msgs);
    if (fp) fclose(fp);
    tool_memory_free(&src.tool_mem);
    tool_memory_free(&dst.tool_mem);
    pthread_mutex_destroy(&src.tool_mu);
    pthread_mutex_destroy(&dst.tool_mu);
}

static void test_tool_id_set_handles_large_history(void) {
    enum { CALLS = 4096 };
    chat_msgs msgs = {0};
    chat_msg msg = {.role = xstrdup("assistant")};
    char id[64];

    for (int i = 0; i < CALLS; i++) {
        snprintf(id, sizeof(id), "call_%d", i);
        tool_call call = {
            .id = xstrdup(id),
            .name = xstrdup("tool"),
            .arguments = xstrdup("{}"),
        };
        tool_calls_push(&msg.calls, call);
    }
    chat_msgs_push(&msgs, msg);

    id_set ids = {0};
    id_set_init(&ids);
    collect_tool_call_ids(&msgs, &ids);
    TEST_ASSERT(raxSize(ids.ids) == CALLS);
    for (int i = 0; i < CALLS; i++) {
        snprintf(id, sizeof(id), "call_%d", i);
        TEST_ASSERT(id_set_contains(&ids, id));
    }
    id_set_add(&ids, "call_0");
    TEST_ASSERT(raxSize(ids.ids) == CALLS);

    id_set_free(&ids);
    chat_msgs_free(&msgs);
}

static void test_kv_tool_map_restores_before_prompt_render(void) {
    char tmpl[] = "/tmp/q36-kv-tool-map-test.XXXXXX";
    char *dir = mkdtemp(tmpl);
    TEST_ASSERT(dir != NULL);
    if (!dir) return;

    const char *sha = "3333333333333333333333333333333333333333";
    char name[44];
    snprintf(name, sizeof(name), "%.40s.kv", sha);
    char *path = path_join(dir, name);
    const char *qwen_tool =
        "\n\n<tool_call>\n<function=bash>\n"
        "<parameter=command>\necho exact\n</parameter>\n"
        "</function>\n</tool_call>";
    const char *text = qwen_tool;

    server src = {0};
    pthread_mutex_init(&src.tool_mu, NULL);
    tool_memory_put(&src, "call_disk", qwen_tool);

    FILE *fp = fopen(path, "wb");
    TEST_ASSERT(fp != NULL);
    if (fp) {
        uint8_t h[KV_CACHE_FIXED_HEADER];
        kv_fill_header(h, 2, KV_REASON_CONTINUED, KV_EXT_TOOL_MAP, 512, 0, 32768, 100, 100, 0);
        uint8_t text_len[4];
        le_put32(text_len, (uint32_t)strlen(text));
        TEST_ASSERT(fwrite(h, 1, sizeof(h), fp) == sizeof(h));
        TEST_ASSERT(fwrite(text_len, 1, sizeof(text_len), fp) == sizeof(text_len));
        TEST_ASSERT(fwrite(text, 1, strlen(text), fp) == strlen(text));
        uint64_t ignored = 0;
        TEST_ASSERT(kv_tool_map_write(&src, fp, qwen_tool, &ignored));
        TEST_ASSERT(fclose(fp) == 0);
    }

    server dst = {0};
    pthread_mutex_init(&dst.tool_mu, NULL);
    dst.kv.enabled = true;
    dst.kv.dir = xstrdup(dir);
    dst.kv.opt = kv_cache_default_options();

    chat_msgs msgs = {0};
    chat_msg a = {0};
    a.role = xstrdup("assistant");
    tool_call tc = {0};
    tc.id = xstrdup("call_disk");
    tc.name = xstrdup("bash");
    tc.arguments = xstrdup("{\"command\":\"echo canonical\"}");
    tool_calls_push(&a.calls, tc);
    chat_msgs_push(&msgs, a);

    kv_cache_restore_tool_memory_for_messages(&dst, &msgs);
    TEST_ASSERT(access(path, F_OK) == 0);
    kv_cache_restore_tool_memory_for_messages(&dst, &msgs);
    TEST_ASSERT(access(path, F_OK) == 0);
    tool_replay_stats stats = {0};
    tool_memory_attach_to_messages(&dst, &msgs, &stats);
    TEST_ASSERT(msgs.v[0].calls.raw_tool_text != NULL);
    TEST_ASSERT(stats.disk == 1);
    TEST_ASSERT(stats.canonical == 0);
    char *prompt = render_chat_prompt_text(&msgs, NULL, NULL, Q36_THINK_HIGH);
    TEST_ASSERT(strstr(prompt, "echo exact") != NULL);
    TEST_ASSERT(strstr(prompt, "echo canonical") == NULL);

    free(prompt);
    chat_msgs_free(&msgs);
    kv_cache_close(&dst.kv);
    tool_memory_free(&src.tool_mem);
    tool_memory_free(&dst.tool_mem);
    pthread_mutex_destroy(&src.tool_mu);
    pthread_mutex_destroy(&dst.tool_mu);
    unlink(path);
    free(path);
    rmdir(dir);
}

static void test_kv_cache_eviction_values_fresh_snapshots(void) {
    char tmpl[] = "/tmp/q36-kv-evict-test.XXXXXX";
    char *dir = mkdtemp(tmpl);
    TEST_ASSERT(dir != NULL);
    if (!dir) return;

    const char *old_sha = "1111111111111111111111111111111111111111";
    const char *new_sha = "2222222222222222222222222222222222222222";
    test_kv_stub_file(dir, old_sha, KV_REASON_UNKNOWN, 512, 0, 100, 4096);
    test_kv_stub_file(dir, new_sha, KV_REASON_UNKNOWN, 2048, 0, 200, 2048);

    char old_name[44], new_name[44];
    snprintf(old_name, sizeof(old_name), "%.40s.kv", old_sha);
    snprintf(new_name, sizeof(new_name), "%.40s.kv", new_sha);
    char *old_path = path_join(dir, old_name);
    char *new_path = path_join(dir, new_name);

    kv_disk_cache kc = {0};
    kc.enabled = true;
    kc.dir = xstrdup(dir);
    kc.opt = kv_cache_default_options();
    kc.budget_bytes = (KV_CACHE_FIXED_HEADER + 4u + 2048u) + 16u;
    kv_cache_evict(&kc, NULL);

    TEST_ASSERT(access(old_path, F_OK) != 0);
    TEST_ASSERT(access(new_path, F_OK) == 0);

    /* A full cache must admit a shorter session, even when the previous
     * session fits more tokens in the same number of bytes. */
    test_kv_stub_file(dir, old_sha, KV_REASON_CONTINUED, 8192, 1, 200, 2048);
    test_kv_stub_file(dir, new_sha, KV_REASON_SHUTDOWN, 512, 0, 300, 2048);
    kv_cache_evict(&kc, new_sha);
    TEST_ASSERT(access(old_path, F_OK) != 0);
    TEST_ASSERT(access(new_path, F_OK) == 0);

    test_kv_stub_file(dir, old_sha, KV_REASON_CONTINUED, 8192, 0, 400, 4096);
    kv_cache_evict(&kc, old_sha);
    TEST_ASSERT(access(old_path, F_OK) != 0);
    TEST_ASSERT(access(new_path, F_OK) == 0);

    /* A reply saved at shutdown must not immediately displace the shorter
     * cold prompt needed to replay a tool request after restart. */
    const char *reply_sha = "3333333333333333333333333333333333333333";
    test_kv_stub_file(dir, old_sha, KV_REASON_CONTINUED, 8192, 0, 100, 2048);
    test_kv_stub_file(dir, new_sha, KV_REASON_COLD, 512, 0, 200, 2048);
    test_kv_stub_file(dir, reply_sha, KV_REASON_SHUTDOWN, 544, 0, 300, 2048);
    kc.budget_bytes *= 2;
    kv_cache_evict(&kc, reply_sha);
    TEST_ASSERT(access(old_path, F_OK) != 0);
    TEST_ASSERT(access(new_path, F_OK) == 0);
    TEST_ASSERT(kc.len == 2);
    char *reply_path = kv_path_for_sha(&kc, reply_sha);
    unlink(reply_path);

    /* A conversation saved minutes ago outlives one with hits from yesterday,
     * also when a third one is stored right after it. */
    const uint64_t now = (uint64_t)time(NULL);
    test_kv_stub_file(dir, old_sha, KV_REASON_COLD, 8192, 3, now - 86400, 2048);
    test_kv_stub_file(dir, new_sha, KV_REASON_COLD, 512, 0, now - 60, 2048);
    test_kv_stub_file(dir, reply_sha, KV_REASON_EVICT, 544, 0, now, 2048);
    kv_cache_evict(&kc, reply_sha);
    TEST_ASSERT(access(old_path, F_OK) != 0);
    TEST_ASSERT(access(new_path, F_OK) == 0);
    TEST_ASSERT(access(reply_path, F_OK) == 0);
    unlink(reply_path);
    free(reply_path);

    kv_cache_close(&kc);
    unlink(old_path);
    unlink(new_path);
    free(old_path);
    free(new_path);
    rmdir(dir);
}

static void test_kv_cache_eviction_keeps_aligned_continued_frontiers(void) {
    char tmpl[] = "/tmp/q36-kv-live-prefix-test.XXXXXX";
    char *dir = mkdtemp(tmpl);
    TEST_ASSERT(dir != NULL);
    if (!dir) return;

    const char *cold_sha = "1111111111111111111111111111111111111111";
    const char *continued_sha = "2222222222222222222222222222222222222222";
    test_kv_stub_file(dir, cold_sha, KV_REASON_COLD, 512, 0, 200, 2048);
    test_kv_stub_file(dir, continued_sha, KV_REASON_CONTINUED, 2048, 0, 300, 2048);

    char cold_name[44], continued_name[44];
    snprintf(cold_name, sizeof(cold_name), "%.40s.kv", cold_sha);
    snprintf(continued_name, sizeof(continued_name), "%.40s.kv", continued_sha);
    char *cold_path = path_join(dir, cold_name);
    char *continued_path = path_join(dir, continued_name);

    kv_disk_cache kc = {0};
    kc.enabled = true;
    kc.dir = xstrdup(dir);
    kc.opt = kv_cache_default_options();
    kc.budget_bytes = (KV_CACHE_FIXED_HEADER + 4u + 2048u) + 16u;
    kv_cache_evict(&kc, NULL);

    TEST_ASSERT(access(cold_path, F_OK) != 0);
    TEST_ASSERT(access(continued_path, F_OK) == 0);

    kv_cache_close(&kc);
    unlink(cold_path);
    unlink(continued_path);
    free(cold_path);
    free(continued_path);
    rmdir(dir);
}

static void test_thinking_checkpoint_canonical_matches_future_prompt(void) {
    /* Simulate: user sends a single message, thinking mode on, no tools.
     * Model generates reasoning + content.  The next request will drop the
     * reasoning from this turn.  Verify that:
     *   prompt_text[:-len("<think>")] + "</think>" + content + "<|im_end|>\n"
     * equals what render_chat_prompt_text produces for the history. */

    chat_msgs prefix_msgs = {0};
    chat_msg user1 = {0};
    user1.role = xstrdup("user");
    user1.content = xstrdup("What is 2+2?");
    chat_msgs_push(&prefix_msgs, user1);

    /* This is what prompt_text looks like for the first generation */
    char *prompt_text = render_chat_prompt_text_model(
        &prefix_msgs, NULL, NULL, Q36_THINK_HIGH, false, false);
    /* prompt_text should end with <think> and its canonical newline. */
    size_t pt_len = strlen(prompt_text);
    TEST_ASSERT(pt_len >= 8);
    TEST_ASSERT(!memcmp(prompt_text + pt_len - 8, "<think>\n", 8));

    /* The model generates: reasoning + </think> + content */
    const char *reasoning = "Let me think... 2+2 = 4";
    const char *content = "The answer is 4.";

    /* Build the canonical checkpoint text (what we'd produce after canonicalization) */
    buf canonical = {0};
    buf_append(&canonical, prompt_text, pt_len - 8);
    buf_puts(&canonical, content);
    buf_puts(&canonical, "<|im_end|>\n");

    /* Now build what the NEXT request would render: history includes this
     * assistant message, plus a new user message.  Extract just the prefix
     * up to and including the eos of the assistant turn. */
    chat_msgs history_msgs = {0};
    chat_msg h_user1 = {0};
    h_user1.role = xstrdup("user");
    h_user1.content = xstrdup("What is 2+2?");
    chat_msgs_push(&history_msgs, h_user1);
    chat_msg h_asst = {0};
    h_asst.role = xstrdup("assistant");
    h_asst.reasoning = xstrdup(reasoning);
    h_asst.content = xstrdup(content);
    chat_msgs_push(&history_msgs, h_asst);
    chat_msg h_user2 = {0};
    h_user2.role = xstrdup("user");
    h_user2.content = xstrdup("Thanks!");
    chat_msgs_push(&history_msgs, h_user2);

    char *future_prompt = render_chat_prompt_text_model(
        &history_msgs, NULL, NULL, Q36_THINK_HIGH, false, false);

    /* The future prompt should START with our canonical text */
    size_t clen = canonical.len;
    TEST_ASSERT(strlen(future_prompt) > clen);
    TEST_ASSERT(!memcmp(future_prompt, canonical.ptr, clen));

    /* And what comes after is the new user turn + assistant prefix */
    const char *rest = future_prompt + clen;
    TEST_ASSERT(strstr(rest, "Thanks!") != NULL);
    TEST_ASSERT(strstr(rest, "<think>") != NULL);  /* new turn starts thinking */

    /* Verify reasoning is NOT in the future prompt for this turn */
    const char *asst_turn = strstr(future_prompt, "<|im_start|>assistant\n");
    TEST_ASSERT(asst_turn != NULL);
    TEST_ASSERT(strstr(future_prompt, reasoning) == NULL);  /* reasoning dropped */

    free(future_prompt);
    buf_free(&canonical);
    free(prompt_text);
    chat_msgs_free(&prefix_msgs);
    chat_msgs_free(&history_msgs);
}

static void test_thinking_canonical_empty_content(void) {
    /* Edge case: model thinks but produces empty content (e.g. tool-less
     * thinking where answer is entirely in reasoning).  Canonical should
     * still be valid: prompt_text[:-7] + "</think><|im_end|>\n" */
    chat_msgs msgs = {0};
    chat_msg user = {0};
    user.role = xstrdup("user");
    user.content = xstrdup("Think about life");
    chat_msgs_push(&msgs, user);

    char *prompt_text = render_chat_prompt_text_model(
        &msgs, NULL, NULL, Q36_THINK_HIGH, false, false);
    size_t pt_len = strlen(prompt_text);

    /* Build canonical with empty content */
    buf canonical = {0};
    buf_append(&canonical, prompt_text, pt_len - 8);
    /* empty content */
    buf_puts(&canonical, "<|im_end|>\n");

    /* Future prompt with empty content assistant message */
    chat_msgs history = {0};
    chat_msg h_u = {0};
    h_u.role = xstrdup("user");
    h_u.content = xstrdup("Think about life");
    chat_msgs_push(&history, h_u);
    chat_msg h_a = {0};
    h_a.role = xstrdup("assistant");
    h_a.reasoning = xstrdup("Deep thoughts about existence...");
    h_a.content = xstrdup("");
    chat_msgs_push(&history, h_a);
    chat_msg h_u2 = {0};
    h_u2.role = xstrdup("user");
    h_u2.content = xstrdup("Continue");
    chat_msgs_push(&history, h_u2);

    char *future = render_chat_prompt_text_model(
        &history, NULL, NULL, Q36_THINK_HIGH, false, false);
    TEST_ASSERT(strlen(future) > canonical.len);
    TEST_ASSERT(!memcmp(future, canonical.ptr, canonical.len));
    /* reasoning dropped */
    TEST_ASSERT(strstr(future, "Deep thoughts") == NULL);

    free(future);
    buf_free(&canonical);
    free(prompt_text);
    chat_msgs_free(&msgs);
    chat_msgs_free(&history);
}

static void test_thinking_canonical_multi_turn(void) {
    /* Multi-turn: 3 user messages, 2 assistant responses with reasoning.
     * Both prior assistant turns should have reasoning dropped.
     * The canonical after the SECOND generation should produce text that
     * matches the start of a 3rd-turn future prompt. */
    chat_msgs turn2_prefix = {0};
    chat_msg u1 = {0};
    u1.role = xstrdup("user");
    u1.content = xstrdup("Hello");
    chat_msgs_push(&turn2_prefix, u1);
    chat_msg a1 = {0};
    a1.role = xstrdup("assistant");
    a1.reasoning = xstrdup("first reasoning");
    a1.content = xstrdup("Hi there");
    chat_msgs_push(&turn2_prefix, a1);
    chat_msg u2 = {0};
    u2.role = xstrdup("user");
    u2.content = xstrdup("How are you?");
    chat_msgs_push(&turn2_prefix, u2);

    /* prompt_text for the 2nd generation (includes 1st assistant turn) */
    char *prompt_text = render_chat_prompt_text_model(
        &turn2_prefix, NULL, NULL, Q36_THINK_HIGH, false, false);
    size_t pt_len = strlen(prompt_text);
    TEST_ASSERT(!memcmp(prompt_text + pt_len - 8, "<think>\n", 8));

    /* 1st turn reasoning is already dropped in this prompt_text */
    TEST_ASSERT(strstr(prompt_text, "first reasoning") == NULL);
    TEST_ASSERT(strstr(prompt_text, "Hi there") != NULL);

    /* After 2nd generation: canonical drops 2nd reasoning too */
    const char *content2 = "I'm doing well";
    buf canonical = {0};
    buf_append(&canonical, prompt_text, pt_len - 8);
    buf_puts(&canonical, content2);
    buf_puts(&canonical, "<|im_end|>\n");

    /* Future: 3rd user message arrives */
    chat_msgs future_msgs = {0};
    chat_msg fu1 = {0}; fu1.role = xstrdup("user"); fu1.content = xstrdup("Hello");
    chat_msgs_push(&future_msgs, fu1);
    chat_msg fa1 = {0}; fa1.role = xstrdup("assistant");
    fa1.reasoning = xstrdup("first reasoning");
    fa1.content = xstrdup("Hi there");
    chat_msgs_push(&future_msgs, fa1);
    chat_msg fu2 = {0}; fu2.role = xstrdup("user"); fu2.content = xstrdup("How are you?");
    chat_msgs_push(&future_msgs, fu2);
    chat_msg fa2 = {0}; fa2.role = xstrdup("assistant");
    fa2.reasoning = xstrdup("second reasoning");
    fa2.content = xstrdup(content2);
    chat_msgs_push(&future_msgs, fa2);
    chat_msg fu3 = {0}; fu3.role = xstrdup("user"); fu3.content = xstrdup("Great");
    chat_msgs_push(&future_msgs, fu3);

    char *future = render_chat_prompt_text_model(
        &future_msgs, NULL, NULL, Q36_THINK_HIGH, false, false);
    /* Both reasonings dropped */
    TEST_ASSERT(strstr(future, "first reasoning") == NULL);
    TEST_ASSERT(strstr(future, "second reasoning") == NULL);
    /* Canonical is a prefix of future */
    TEST_ASSERT(strlen(future) > canonical.len);
    TEST_ASSERT(!memcmp(future, canonical.ptr, canonical.len));

    free(future);
    buf_free(&canonical);
    free(prompt_text);
    chat_msgs_free(&turn2_prefix);
    chat_msgs_free(&future_msgs);
}

static void test_thinking_canonical_with_tools_preserves_reasoning(void) {
    /* When tools ARE present, reasoning is preserved in re-render.
     * The thinking canonicalization should NOT fire (has_tools gate),
     * and the tool canonicalization handles it.  Verify the template
     * preserves reasoning when tool_context is true. */
    const char *tool_schemas = "{\"name\":\"bash\"}";

    chat_msgs msgs = {0};
    chat_msg u = {0};
    u.role = xstrdup("user");
    u.content = xstrdup("run ls");
    chat_msgs_push(&msgs, u);

    char *prompt_text = render_chat_prompt_text(&msgs, tool_schemas, NULL, Q36_THINK_HIGH);
    size_t pt_len = strlen(prompt_text);
    TEST_ASSERT(!memcmp(prompt_text + pt_len - 8, "<think>\n", 8));

    /* With tools, next render KEEPS reasoning */
    chat_msgs history = {0};
    chat_msg hu = {0}; hu.role = xstrdup("user"); hu.content = xstrdup("run ls");
    chat_msgs_push(&history, hu);
    chat_msg ha = {0}; ha.role = xstrdup("assistant");
    ha.reasoning = xstrdup("I should run bash");
    ha.content = xstrdup("Here you go");
    chat_msgs_push(&history, ha);
    chat_msg hu2 = {0}; hu2.role = xstrdup("user"); hu2.content = xstrdup("thanks");
    chat_msgs_push(&history, hu2);

    char *future = render_chat_prompt_text(&history, tool_schemas, NULL, Q36_THINK_HIGH);
    /* Reasoning IS preserved when tools present */
    TEST_ASSERT(strstr(future, "I should run bash") != NULL);
    TEST_ASSERT(strstr(future, "<think>\nI should run bash\n</think>") != NULL);

    free(future);
    free(prompt_text);
    chat_msgs_free(&msgs);
    chat_msgs_free(&history);
}

static void test_thinking_canonical_non_thinking_mode_noop(void) {
    /* When thinking is disabled via the explicit non-thinking alias, prompt_text ends with
     * </think> not <think>.  The canonicalization should be a no-op
     * (early return on memcmp check). */
    chat_msgs msgs = {0};
    chat_msg u = {0};
    u.role = xstrdup("user");
    u.content = xstrdup("Hello");
    chat_msgs_push(&msgs, u);

    char *prompt_text = render_chat_prompt_text(&msgs, NULL, NULL, Q36_THINK_NONE);
    size_t pt_len = strlen(prompt_text);
    TEST_ASSERT(pt_len >= strlen("<think>\n\n</think>\n\n"));
    TEST_ASSERT(!memcmp(prompt_text + pt_len - strlen("<think>\n\n</think>\n\n"),
                        "<think>\n\n</think>\n\n",
                        strlen("<think>\n\n</think>\n\n")));

    free(prompt_text);
    chat_msgs_free(&msgs);
}

static void test_fixed_template_inline_controls(void) {
    chat_msgs msgs = {0};
    chat_msg system = {
        .role = xstrdup("system"),
        .content = xstrdup("sys <|think_off|>"),
    };
    chat_msg user = {
        .role = xstrdup("user"),
        .content = xstrdup("hello"),
    };
    chat_msgs_push(&msgs, system);
    chat_msgs_push(&msgs, user);

    request r;
    request_init(&r, REQ_CHAT, 128);
    resolve_request_thinking(NULL, &r, &msgs, (thinking_switch){0}, 4096);
    TEST_ASSERT(r.think_mode == Q36_THINK_NONE);
    TEST_ASSERT(!strcmp(msgs.v[0].content, "sys"));
    char *prompt = render_chat_prompt_text_model(
        &msgs, NULL, NULL, r.think_mode, false, true);
    TEST_ASSERT(strstr(prompt, "think_off") == NULL);
    TEST_ASSERT(strstr(prompt, "system\nsys<|im_end|>") != NULL);
    TEST_ASSERT(strstr(prompt, "<|im_start|>assistant\n<think>\n\n</think>\n\n") != NULL);
    free(prompt);
    chat_msgs_free(&msgs);

    msgs = (chat_msgs){0};
    system = (chat_msg){
        .role = xstrdup("system"),
        .content = xstrdup("  <|think_off|>  "),
    };
    user = (chat_msg){
        .role = xstrdup("user"),
        .content = xstrdup("hello"),
    };
    chat_msgs_push(&msgs, system);
    chat_msgs_push(&msgs, user);
    r.think_mode = Q36_THINK_HIGH;
    resolve_request_thinking(NULL, &r, &msgs, (thinking_switch){0}, 4096);
    prompt = render_chat_prompt_text_model(
        &msgs, NULL, NULL, r.think_mode, false, true);
    TEST_ASSERT(!strncmp(prompt, "<|im_start|>user\nhello",
                         strlen("<|im_start|>user\nhello")));
    TEST_ASSERT(strstr(prompt, "<|im_start|>system") == NULL);
    free(prompt);
    chat_msgs_free(&msgs);
    request_free(&r);
}

static void test_fixed_template_chronological_system_messages(void) {
    chat_msgs msgs = {0};
    chat_msg user1 = {.role = xstrdup("user"), .content = xstrdup("first")};
    chat_msg developer = {.role = xstrdup("developer"), .content = xstrdup("middle")};
    chat_msg user2 = {.role = xstrdup("user"), .content = xstrdup("last")};
    chat_msgs_push(&msgs, user1);
    chat_msgs_push(&msgs, developer);
    chat_msgs_push(&msgs, user2);

    char *prompt = render_chat_prompt_text(&msgs, NULL, NULL, Q36_THINK_HIGH);
    const char *first = strstr(prompt, "<|im_start|>user\nfirst");
    const char *middle = strstr(prompt, "<|im_start|>system\nmiddle");
    const char *last = strstr(prompt, "<|im_start|>user\nlast");
    TEST_ASSERT(first && middle && last && first < middle && middle < last);
    TEST_ASSERT(!strncmp(prompt, "<|im_start|>user\n", strlen("<|im_start|>user\n")));
    free(prompt);

    chat_msg_free(&msgs.v[1]);
    msgs.v[1].role = xstrdup("system");
    msgs.v[1].content = xstrdup("CLIENT_SYSTEM");
    prompt = render_chat_prompt_text(&msgs, "TOOL_SCHEMA", NULL, Q36_THINK_HIGH);
    const char *tools = strstr(prompt, "TOOL_SCHEMA");
    const char *client = strstr(prompt, "CLIENT_SYSTEM");
    first = strstr(prompt, "<|im_start|>user\nfirst");
    TEST_ASSERT(tools && client && first && tools < first && first < client);
    free(prompt);
    chat_msgs_free(&msgs);

    msgs = (chat_msgs){0};
    chat_msg system = {.role = xstrdup("system"), .content = xstrdup("first system")};
    developer = (chat_msg){
        .role = xstrdup("developer"),
        .content = xstrdup("second system"),
    };
    user1 = (chat_msg){.role = xstrdup("user"), .content = xstrdup("question")};
    chat_msgs_push(&msgs, system);
    chat_msgs_push(&msgs, developer);
    chat_msgs_push(&msgs, user1);
    prompt = render_chat_prompt_text(&msgs, "TOOL_SCHEMA", NULL, Q36_THINK_HIGH);
    TEST_ASSERT(strstr(prompt,
        "</IMPORTANT>\n\nfirst system\n\nsecond system<|im_end|>") != NULL);
    TEST_ASSERT(strstr(prompt, "<|im_start|>system\nsecond system") == NULL);
    free(prompt);
    chat_msgs_free(&msgs);
}

static void test_fixed_template_tool_error_recovery(void) {
    chat_msgs msgs = {0};
    chat_msg user = {.role = xstrdup("user"), .content = xstrdup("run")};
    chat_msg tool1 = {.role = xstrdup("tool"), .content = xstrdup("Error: bad argument")};
    chat_msg tool2 = {.role = xstrdup("tool"), .content = xstrdup("failed to open")};
    chat_msgs_push(&msgs, user);
    chat_msgs_push(&msgs, tool1);
    chat_msgs_push(&msgs, tool2);

    char *prompt = render_chat_prompt_text_model(
        &msgs, NULL, NULL, Q36_THINK_HIGH, false, true);
    TEST_ASSERT(strstr(prompt,
        "⚠️ SYSTEM WARNING: The previous tool call returned an error. "
        "Diagnose the failure and retry with completely corrected arguments.") != NULL);
    TEST_ASSERT(strstr(prompt,
        "⚠️ SYSTEM WARNING: 2 consecutive tool errors detected. "
        "Your previous approach is incorrect. You MUST use a fundamentally "
        "different approach or corrected arguments.") != NULL);
    TEST_ASSERT(strstr(prompt,
        "<|im_start|>assistant\n<think>\n") != NULL);
    TEST_ASSERT(strstr(prompt,
        "<|im_start|>assistant\n<think>\n\n</think>\n\n") == NULL);
    TEST_ASSERT(strstr(prompt,
        "</tool_response>\n<tool_response>") != NULL);
    free(prompt);
    chat_msgs_free(&msgs);

    TEST_ASSERT(!tool_response_is_error("{\"error_count\": 0, \"result\": \"ok\"}"));
    TEST_ASSERT(!tool_response_is_error("{\"error\": null, \"result\": \"ok\"}"));
    TEST_ASSERT(!tool_response_is_error("Process exited with code 0"));
    TEST_ASSERT(!tool_response_is_error("throw new Error('example')"));
    TEST_ASSERT(!tool_response_is_error("$ printf 'error: example'"));
    TEST_ASSERT(!tool_response_is_error("error: appears in output; command took 1.2s"));
    char traceback[900];
    memset(traceback, 'x', sizeof(traceback));
    memcpy(traceback, "Traceback (most recent call last):", 34);
    traceback[sizeof(traceback) - 1] = '\0';
    TEST_ASSERT(tool_response_is_error(traceback));
}

static void test_anthropic_tool_error_recovery(void) {
    const char *p =
        "[{\"role\":\"user\",\"content\":\"Write numeric.txt\"},"
        "{\"role\":\"user\",\"content\":[{\"type\":\"tool_result\","
        "\"tool_use_id\":\"one\",\"content\":\"EACCES: /numbers.txt\",\"is_error\":true}]},"
        "{\"role\":\"user\",\"content\":[{\"type\":\"tool_result\","
        "\"tool_use_id\":\"two\",\"content\":\"ENOENT: /numbers.txt\",\"is_error\":true}]},"
        "{\"role\":\"user\",\"content\":[{\"type\":\"tool_result\","
        "\"tool_use_id\":\"three\",\"content\":\"Error: example text\",\"is_error\":false},"
        "{\"type\":\"tool_result\",\"tool_use_id\":\"four\",\"content\":\"Not found\",\"is_error\":true}]}]";
    chat_msgs msgs = {0};
    TEST_ASSERT(parse_anthropic_messages(&p, &msgs));
    TEST_ASSERT(msgs.len == 4);
    TEST_ASSERT(msgs.v[1].tool_errors == 1 && !msgs.v[1].other_content);
    TEST_ASSERT(msgs.v[3].tool_errors == 1 && msgs.v[3].result_count == 2);
    char *prompt = render_chat_prompt_text(&msgs, NULL, NULL, Q36_THINK_NONE);
    TEST_ASSERT(strstr(prompt, "EACCES: /numbers.txt\n</tool_response>\n\n⚠️ SYSTEM WARNING:") != NULL);
    TEST_ASSERT(strstr(prompt, "ENOENT: /numbers.txt\n</tool_response>\n\n⚠️ SYSTEM WARNING: 2 consecutive tool errors") != NULL);
    TEST_ASSERT(strstr(prompt, "Not found\n</tool_response>\n\n⚠️ SYSTEM WARNING: The previous tool call") != NULL);
    TEST_ASSERT(strstr(prompt, "3 consecutive tool errors") == NULL);
    free(prompt);

    msgs.v[3].tool_errors = 2;
    prompt = render_chat_prompt_text(&msgs, NULL, NULL, Q36_THINK_NONE);
    TEST_ASSERT(strstr(prompt, "4 consecutive tool errors") != NULL);
    free(prompt);
    msgs.v[3].tool_errors = 0;
    prompt = render_chat_prompt_text(&msgs, NULL, NULL, Q36_THINK_NONE);
    TEST_ASSERT(strstr(prompt, "Not found\n</tool_response>") != NULL);
    free(prompt);
    chat_msgs_free(&msgs);

    p = "[{\"role\":\"user\",\"content\":[{\"type\":\"tool_result\","
        "\"tool_use_id\":\"one\",\"content\":\"Not found\",\"is_error\":true}]},"
        "{\"role\":\"user\",\"content\":\"A new request\"},"
        "{\"role\":\"user\",\"content\":[{\"type\":\"tool_result\","
        "\"tool_use_id\":\"two\",\"content\":\"Not found\",\"is_error\":true}]}]";
    TEST_ASSERT(parse_anthropic_messages(&p, &msgs));
    prompt = render_chat_prompt_text(&msgs, NULL, NULL, Q36_THINK_NONE);
    TEST_ASSERT(strstr(prompt, "consecutive tool errors") == NULL);
    free(prompt);
    chat_msgs_free(&msgs);
}

static void test_fixed_template_reasoning_extraction(void) {
    chat_msgs msgs = {0};
    chat_msg user = {.role = xstrdup("user"), .content = xstrdup("question")};
    chat_msg assistant = {
        .role = xstrdup("assistant"),
        .content = xstrdup("<think>\nold thought\n</ think>\nanswer"),
    };
    chat_msg user2 = {.role = xstrdup("user"), .content = xstrdup("next")};
    chat_msgs_push(&msgs, user);
    chat_msgs_push(&msgs, assistant);
    chat_msgs_push(&msgs, user2);

    char *prompt = render_chat_prompt_text(&msgs, NULL, NULL, Q36_THINK_HIGH);
    TEST_ASSERT(strstr(prompt, "<think>\nold thought\n</think>\n\nanswer") != NULL);
    free(prompt);

    free(msgs.v[1].content);
    msgs.v[1].content = xstrdup("The literal string </think> is documentation.");
    prompt = render_chat_prompt_text(&msgs, NULL, NULL, Q36_THINK_HIGH);
    TEST_ASSERT(strstr(prompt, "The literal string </think> is documentation.") != NULL);
    free(prompt);

    free(msgs.v[1].content);
    msgs.v[1].content = xstrdup("<think>single line thought</think>answer");
    prompt = render_chat_prompt_text(&msgs, NULL, NULL, Q36_THINK_HIGH);
    TEST_ASSERT(strstr(prompt,
        "<think>\nsingle line thought\n</think>\n\nanswer") != NULL);
    free(prompt);

    msgs.v[1].reasoning = xstrdup("explicit thought");
    prompt = render_chat_prompt_text(&msgs, NULL, NULL, Q36_THINK_HIGH);
    TEST_ASSERT(strstr(prompt,
        "<think>\nexplicit thought\n</think>\n\nanswer") != NULL);
    TEST_ASSERT(strstr(prompt, "single line thought") == NULL);
    free(prompt);
    chat_msgs_free(&msgs);
}

static void test_reasoning_message_aliases(void) {
    const char *p =
        "[{\"role\":\"assistant\",\"reasoning_content\":\"openai\","
        "\"thinking\":\"anthropic\",\"reasoning\":\"responses\","
        "\"content\":\"answer\"}]";
    chat_msgs msgs = {0};
    TEST_ASSERT(parse_messages(&p, &msgs));
    TEST_ASSERT(msgs.len == 1);
    TEST_ASSERT(msgs.v[0].reasoning && !strcmp(msgs.v[0].reasoning, "openai"));
    chat_msgs_free(&msgs);

    p = "[{\"role\":\"assistant\",\"reasoning\":\"vllm\",\"content\":\"answer\"}]";
    TEST_ASSERT(parse_messages(&p, &msgs));
    TEST_ASSERT(msgs.len == 1);
    TEST_ASSERT(msgs.v[0].reasoning && !strcmp(msgs.v[0].reasoning, "vllm"));
    chat_msgs_free(&msgs);
}

static void test_chat_template_kwargs_parse(void) {
    const char *p = "{\"enable_thinking\":false,\"preserve_thinking\":true,\"future\":1}";
    request r = {0};
    thinking_switch sw = {0};
    TEST_ASSERT(parse_generation_option(&p, "chat_template_kwargs", &r, &sw));
    TEST_ASSERT(sw.specified && !sw.enabled);
    TEST_ASSERT(r.preserve_thinking);
}

static void test_responses_input_parses_qwen_tool_continuation(void) {
    const char *json =
        "[{\"type\":\"message\",\"role\":\"user\","
        "\"content\":[{\"type\":\"input_text\",\"text\":\"inspect\"}]},"
        "{\"type\":\"function_call\",\"call_id\":\"call_1\","
        "\"name\":\"read\",\"arguments\":\"{\\\"path\\\":\\\"a.c\\\"}\"},"
        "{\"type\":\"function_call_output\",\"call_id\":\"call_1\","
        "\"output\":\"contents\"}]";
    const char *p = json;
    chat_msgs msgs = {0};
    TEST_ASSERT(parse_responses_input(&p, &msgs));
    TEST_ASSERT(msgs.len == 3);
    TEST_ASSERT(msgs.len > 0 && !strcmp(msgs.v[0].role, "user"));
    TEST_ASSERT(msgs.len > 0 && !strcmp(msgs.v[0].content, "inspect"));
    TEST_ASSERT(msgs.len > 1 && msgs.v[1].calls.len == 1);
    TEST_ASSERT(msgs.len > 1 && !strcmp(msgs.v[1].calls.v[0].name, "read"));
    TEST_ASSERT(msgs.len > 2 && !strcmp(msgs.v[2].role, "tool"));
    TEST_ASSERT(msgs.len > 2 && !strcmp(msgs.v[2].tool_call_id, "call_1"));
    TEST_ASSERT(msgs.len > 2 && !strcmp(msgs.v[2].content, "contents"));
    chat_msgs_free(&msgs);

    p = "[{\"role\":\"assistant\",\"content\":\"Reading both files.\"},"
        "{\"type\":\"function_call\",\"call_id\":\"call_a\",\"name\":\"read\",\"arguments\":\"{}\"},"
        "{\"type\":\"function_call\",\"call_id\":\"call_b\",\"name\":\"read\",\"arguments\":\"{}\"},"
        "{\"type\":\"function_call_output\",\"call_id\":\"call_a\",\"output\":\"a\"},"
        "{\"type\":\"function_call_output\",\"call_id\":\"call_b\",\"output\":\"b\"}]";
    TEST_ASSERT(parse_responses_input(&p, &msgs));
    TEST_ASSERT(msgs.len == 3);
    TEST_ASSERT(msgs.v[0].calls.len == 2);
    TEST_ASSERT(!strcmp(msgs.v[0].content, "Reading both files."));
    TEST_ASSERT(!strcmp(msgs.v[0].calls.v[0].id, "call_a"));
    TEST_ASSERT(!strcmp(msgs.v[0].calls.v[1].id, "call_b"));
    chat_msgs_free(&msgs);
}

static void test_responses_output_is_protocol_native(void) {
    int sv[2] = {-1, -1};
    TEST_ASSERT(socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0);
    if (sv[0] < 0 || sv[1] < 0) return;
    request r;
    request_init(&r, REQ_CHAT, 128);
    r.api = API_RESPONSES;
    tool_calls calls = {0};
    tool_call tc = {
        .id = xstrdup("call_native"),
        .name = xstrdup("read"),
        .arguments = xstrdup("{\"path\":\"a.c\"}"),
    };
    tool_calls_push(&calls, tc);
    TEST_ASSERT(responses_final_response(sv[0], &r, "resp_test", "done", "why",
                                         &calls, "tool_calls", 12, 3));
    shutdown(sv[0], SHUT_WR);
    char *out = read_socket_text(sv[1]);
    TEST_ASSERT(strstr(out, "\"object\":\"response\"") != NULL);
    TEST_ASSERT(strstr(out, "\"type\":\"reasoning\"") != NULL);
    TEST_ASSERT(strstr(out, "\"type\":\"message\"") != NULL);
    TEST_ASSERT(strstr(out, "\"type\":\"function_call\"") != NULL);
    TEST_ASSERT(strstr(out, "\"call_id\":\"call_native\"") != NULL);
    TEST_ASSERT(strstr(out, "chat.completion") == NULL);
    free(out);
    tool_calls_free(&calls);
    request_free(&r);
    close(sv[0]);
    close(sv[1]);
}

static char *metrics_response(request *r, bool stream) {
    int sv[2];
    if (socketpair(AF_UNIX, SOCK_STREAM, 0, sv)) return xstrdup("");
    r->stream = stream;
    if (r->api == API_RESPONSES) {
        if (stream) {
            responses_stream st = {0};
            TEST_ASSERT(responses_sse_start(sv[0], &st, r, "id"));
            TEST_ASSERT(responses_sse_finish(sv[0], r, "id", &st, "hi", NULL, NULL, "stop", 100, 20));
            buf_free(&st.text);
            buf_free(&st.reasoning);
        } else TEST_ASSERT(responses_final_response(sv[0], r, "id", "hi", NULL, NULL, "stop", 100, 20));
    } else if (r->api == API_ANTHROPIC) {
        TEST_ASSERT(anthropic_final_response(sv[0], r, "id", "hi", NULL, NULL, "stop", 100, 20));
    } else if (stream) {
        TEST_ASSERT(sse_done(sv[0], r, "id", 100, 20));
    } else TEST_ASSERT(final_response(sv[0], r, "id", "hi", NULL, NULL, "stop", 100, 20));
    char *out = read_socket_text(sv[1]);
    close(sv[0]);
    close(sv[1]);
    return out;
}

static void test_usage_reports_reasoning_and_timings(void) {
    static const char usage[] =
        "\"usage\":{\"prompt_tokens\":100,\"completion_tokens\":20,\"total_tokens\":120,"
        "\"prompt_tokens_details\":{\"cached_tokens\":60},"
        "\"completion_tokens_details\":{\"reasoning_tokens\":7}}";
    static const char timings[] =
        ",\"timings\":{\"cache_n\":60,\"prompt_n\":40,\"prompt_ms\":500.000,\"prompt_per_second\":80.000,"
        "\"predicted_n\":20,\"predicted_ms\":250.000,\"predicted_per_second\":80.000}}\n";
    for (int kind = 0; kind < 2; kind++) {
        request r;
        request_init(&r, kind ? REQ_CHAT : REQ_COMPLETION, 128);
        r.cached_tokens = 60;
        r.metrics = (request_metrics){.prefill_start=1, .prefill_end=1.5, .decode_end=1.75, .reasoning=7};
        char want[512];
        snprintf(want, sizeof(want), "%s%s", usage, timings);
        char *out = metrics_response(&r, false);
        TEST_ASSERT(strstr(out, want) != NULL);
        free(out);
        out = metrics_response(&r, true);
        TEST_ASSERT(!strcmp(out, "data: [DONE]\n\n"));
        free(out);
        r.stream_include_usage = true;
        out = metrics_response(&r, true);
        TEST_ASSERT(strstr(out, want) != NULL && strstr(out, "\"choices\":[],\"usage\"") != NULL);
        free(out);
        /* No timing data must not produce infinities or NaN. */
        r.metrics = (request_metrics){.prefill_start=1, .prefill_end=1, .decode_end=1};
        out = metrics_response(&r, false);
        TEST_ASSERT(strstr(out, "\"prompt_per_second\":0.000") && strstr(out, "\"predicted_per_second\":0.000"));
        free(out);
        request_free(&r);
    }
    request r;
    request_init(&r, REQ_CHAT, 128);
    r.cached_tokens = 60;
    r.metrics.reasoning = 7;
    r.api = API_RESPONSES;
    for (int stream = 0; stream < 2; stream++) {
        char *out = metrics_response(&r, stream);
        TEST_ASSERT(strstr(out, "\"usage\":{\"input_tokens\":100,\"output_tokens\":20,\"total_tokens\":120,"
                                "\"input_tokens_details\":{\"cached_tokens\":60},"
                                "\"output_tokens_details\":{\"reasoning_tokens\":7}}}") != NULL);
        TEST_ASSERT(strstr(out, "timings") == NULL);
        free(out);
    }
    r.api = API_ANTHROPIC;
    char *out = metrics_response(&r, false);
    TEST_ASSERT(strstr(out, "\"usage\":{\"input_tokens\":40,\"output_tokens\":20,"
                            "\"cache_read_input_tokens\":60}}\n") != NULL);
    free(out);
    request_free(&r);
}

static void test_loop_request(void) {
    request r;
    thinking_switch sw = {0};
    request_init(&r, REQ_CHAT, 128);
    TEST_ASSERT(r.loop_passes == -1);
    static const struct { const char *json; bool ok; int passes; } cases[] = {
        {"\"auto\"", true, Q36_LOOP_AUTO}, {"3", true, 3}, {"\"2\"", true, 2}, {"1", true, 1},
        {"0", false, 0}, {"4", false, 0}, {"\"always\"", false, 0}, {"true", false, 0},
    };
    for (size_t i = 0; i < sizeof(cases)/sizeof(*cases); i++) {
        const char *p = cases[i].json;
        TEST_ASSERT(parse_generation_option(&p, "loop_passes", &r, &sw) == cases[i].ok);
        TEST_ASSERT(!cases[i].ok || (r.loop_passes == cases[i].passes && !*p));
    }
    const char *p = "null";
    r.loop_passes = -1;
    TEST_ASSERT(parse_generation_option(&p, "loop_passes", &r, &sw) && r.loop_passes == -1);

    /* Tool results continue the task of the last real user message. */
    chat_msg v[4] = {{.role="system", .content="s"}, {.role="user", .content="fix it"},
                     {.role="assistant", .content=""}, {.role="tool", .content="done"}};
    chat_msgs msgs = {.v = v, .len = 2};
    request_note_loop_task(&r, &msgs);
    TEST_ASSERT(r.loop_task && !strcmp(r.loop_task, "fix it") && r.loop_new_message);
    free(r.loop_task); r.loop_task = NULL;
    msgs.len = 4;
    request_note_loop_task(&r, &msgs);
    TEST_ASSERT(r.loop_task && !strcmp(r.loop_task, "fix it") && !r.loop_new_message);
    free(r.loop_task); r.loop_task = NULL;
    /* Anthropic sends tool results inside user messages. */
    v[3] = (chat_msg){.role="user", .content="output", .result_count=1};
    request_note_loop_task(&r, &msgs);
    TEST_ASSERT(r.loop_task && !strcmp(r.loop_task, "fix it") && !r.loop_new_message);
    free(r.loop_task); r.loop_task = NULL;
    msgs.len = 1;
    request_note_loop_task(&r, &msgs);
    TEST_ASSERT(!r.loop_task);

    r.metrics = (request_metrics){.queued=1, .started=1, .prefill_start=1, .prefill_end=3, .decode_end=7,
        .prompt=100, .output=20, .reasoning=8, .steps=20, .outcome="stop",
        .loop={.passes=3, .reason="suits looping", .assessed=true, .score=2.5f, .seconds=.5}};
    r.cached_tokens = 40;
    buf b = {0};
    append_openai_usage(&b, &r, 100, 20);
    TEST_ASSERT(strstr(b.ptr, "\"loop_passes\":3,\"loop_reason\":\"suits looping\",\"loop_score\":2.50,\"loop_ms\":500.0}"));
    buf_free(&b);
    server_metrics m = {.has_loop = true};
    pthread_mutex_init(&m.mu, NULL);
    metrics_finish(&m, &r, 7);
    append_metrics(&b, &m, "q", 1, 4096);
    static const char *const want[] = {
        "q36_loop_requests_total{passes=\"3\"} 1\n", "q36_loop_requests_total{passes=\"1\"} 0\n",
        "q36_loop_assessed_total{passes=\"3\"} 1\n", "q36_loop_prompt_tokens_evaluated_total{passes=\"3\"} 60\n",
        "q36_loop_reasoning_tokens_total{passes=\"3\"} 8\n", "q36_loop_decode_seconds_total{passes=\"3\"} 4.000000\n",
        "q36_loop_choosing_seconds_total{passes=\"3\"} 0.500000\n",
    };
    for (size_t i = 0; i < sizeof(want)/sizeof(*want); i++) TEST_ASSERT(strstr(b.ptr, want[i]));
    buf_free(&b);
    pthread_mutex_destroy(&m.mu);
    request_free(&r);
}

static void test_server_metrics_totals(void) {
    server_metrics m = {0};
    pthread_mutex_init(&m.mu, NULL);
    request r;
    request_init(&r, REQ_CHAT, 128);
    metrics_waiting(&m, 1);
    metrics_waiting(&m, 1);
    metrics_waiting(&m, 1);
    metrics_start(&m);
    r.cached_tokens = 60;
    r.metrics = (request_metrics){.queued=10, .started=10.2, .prefill_start=10.2, .prefill_end=11,
        .first_token=11.1, .decode_end=11.4, .prompt=100, .output=20, .reasoning=7, .steps=12,
        .outcome="tool_calls"};
    metrics_finish(&m, &r, 11.5);
    /* A client that leaves during prefill adds a request but no tokens. */
    metrics_start(&m);
    r.api = API_RESPONSES;
    r.metrics = (request_metrics){.queued=20, .started=20, .prefill_start=20, .prompt=500, .outcome="cancelled"};
    metrics_finish(&m, &r, 720);
    metrics_reject(&m, ENDPOINT_MESSAGES);
    buf b = {0};
    append_metrics(&b, &m, "a\"b\\c", 2, 4096);
    static const char *const want[] = {
        "q36_info{model=\"a\\\"b\\\\c\"} 1\n",
        "q36_requests_total{endpoint=\"/v1/chat/completions\",outcome=\"tool_calls\"} 1\n",
        "q36_requests_total{endpoint=\"/v1/responses\",outcome=\"cancelled\"} 1\n",
        "q36_requests_total{endpoint=\"/v1/messages\",outcome=\"rejected\"} 1\n",
        "\nq36_requests_running 0\n", "\nq36_requests_waiting 1\n", "\nq36_sessions 2\n",
        "\nq36_context_tokens 4096\n", "\nq36_prompt_tokens_total 100\n",
        "\nq36_prompt_tokens_cached_total 60\n", "\nq36_output_tokens_total 20\n",
        "\nq36_reasoning_tokens_total 7\n", "\nq36_decode_steps_total 12\n",
        "q36_time_to_first_token_seconds_bucket{le=\"1\"} 0\n",
        "q36_time_to_first_token_seconds_bucket{le=\"2.5\"} 1\n",
        "q36_time_per_output_token_seconds_bucket{le=\"0.015\"} 0\n",
        "q36_time_per_output_token_seconds_bucket{le=\"0.025\"} 1\n",
        "q36_request_duration_seconds_bucket{le=\"600\"} 1\n",
        "q36_request_duration_seconds_bucket{le=\"+Inf\"} 2\n",
        "q36_request_duration_seconds_sum 701.500000\nq36_request_duration_seconds_count 2\n",
    };
    for (size_t i = 0; i < sizeof(want)/sizeof(*want); i++) {
        bool found = strstr(b.ptr, want[i]) != NULL;
        if (!found) fprintf(stderr, "missing metric: %s", want[i]);
        TEST_ASSERT(found);
    }
    buf_free(&b);
    request_free(&r);
    pthread_mutex_destroy(&m.mu);
}

static void test_responses_terminal_status(void) {
    request r;
    request_init(&r, REQ_CHAT, 128);
    r.api = API_RESPONSES;
    const char *finish[] = {"stop", "length", "error"};
    const char *status[] = {"completed", "incomplete", "failed"};
    for (int i = 0; i < 3; i++) {
        for (int stream = 0; stream < 2; stream++) {
            int sv[2];
            if (socketpair(AF_UNIX, SOCK_STREAM, 0, sv)) {
                TEST_ASSERT(false);
                return;
            }
            r.stream = stream;
            if (stream) {
                responses_stream st = {0};
                TEST_ASSERT(responses_sse_start(sv[0], &st, &r, "resp"));
                TEST_ASSERT(responses_sse_finish(sv[0], &r, "resp", &st, "text", NULL,
                                                  NULL, finish[i], 4, 1));
                buf_free(&st.text);
                buf_free(&st.reasoning);
            } else {
                TEST_ASSERT(responses_final_response(sv[0], &r, "resp", "text", NULL,
                                                      NULL, finish[i], 4, 1));
            }
            char *out = read_socket_text(sv[1]);
            char expected[128];
            if (stream) {
                snprintf(expected, sizeof(expected), "event: response.%s\ndata: {\"type\":\"response.%s\",",
                         status[i], status[i]);
                TEST_ASSERT(strstr(out, expected));
                TEST_ASSERT((strstr(out, "event: response.completed\n") != NULL) == (i == 0));
            }
            snprintf(expected, sizeof(expected), "\"status\":\"%s\"", status[i]);
            TEST_ASSERT(strstr(out, expected));
            TEST_ASSERT((strstr(out, "\"reason\":\"max_output_tokens\"") != NULL) == (i == 1));
            TEST_ASSERT((strstr(out, "\"code\":\"server_error\"") != NULL) == (i == 2));
            free(out);
            close(sv[0]);
            close(sv[1]);
        }
    }
    request_free(&r);
}

static void test_responses_stream_uses_responses_events(void) {
    int sv[2] = {-1, -1};
    TEST_ASSERT(socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0);
    if (sv[0] < 0 || sv[1] < 0) return;
    request r;
    request_init(&r, REQ_CHAT, 128);
    r.api = API_RESPONSES;
    r.stream = true;
    TEST_ASSERT(request_uses_structured_stream(&r));
    responses_stream st = {0};
    TEST_ASSERT(responses_sse_start(sv[0], &st, &r, "resp_stream"));
    TEST_ASSERT(responses_sse_finish(sv[0], &r, "resp_stream", &st, "hello", NULL,
                                     NULL, "stop", 4, 1));
    buf_free(&st.text);
    buf_free(&st.reasoning);
    shutdown(sv[0], SHUT_WR);
    char *out = read_socket_text(sv[1]);
    TEST_ASSERT(strstr(out, "event: response.created") != NULL);
    TEST_ASSERT(strstr(out, "event: response.output_text.delta") != NULL);
    TEST_ASSERT(strstr(out, "event: response.completed") != NULL);
    TEST_ASSERT(strstr(out, "chat.completion") == NULL);
    free(out);
    request_free(&r);
    close(sv[0]);
    close(sv[1]);
}

static void test_responses_live_deltas(void) {
    request r;
    request_init(&r, REQ_CHAT, 128);
    r.api = API_RESPONSES;
    r.stream = r.has_tools = true;
    r.think_mode = Q36_THINK_HIGH;
    tool_schema_orders_add_json(&r.tool_orders,
        "{\"name\":\"write\",\"parameters\":{\"type\":\"object\",\"properties\":{"
        "\"content\":{\"type\":\"string\"},\"count\":{\"type\":\"integer\"}}}}");
    const char *prefix = "<think>why</think>Before.\n\n<tool_call>\n<function=write>\n"
                         "<parameter=content>\nhello ";
    const char *rest = "中\n&lt;/parameter> &amp;lt;/parameter> \"ok\"\n\n</parameter>\n"
                       "<parameter=count>\n3\n</parameter>\n</function>\n</tool_call>\n"
                       "<tool_call><function=empty></function></tool_call>";
    for (int pass = 0; pass < 4; pass++) {
        int sv[2];
        if (socketpair(AF_UNIX, SOCK_STREAM, 0, sv)) {
            TEST_ASSERT(false);
            break;
        }
        bool truncated = pass == 1 || pass == 3;
        openai_stream st;
        openai_stream_start(&r, &st);
        responses_stream *live = &st.responses;
        TEST_ASSERT(responses_sse_start(sv[0], live, &r, "resp"));
        buf raw = {0}, wire = {0};
        buf_puts(&raw, pass == 3 ? "<think>why</think>Before.<tool_call><func" : prefix);
        TEST_ASSERT(openai_sse_stream_update(sv[0], NULL, &r, "resp", &st, raw.ptr, raw.len, false));
        char *out = read_socket_text(sv[1]);
        TEST_ASSERT(strstr(out, "event: response.created\n"));
        TEST_ASSERT(strstr(out, "\"delta\":\"why\""));
        TEST_ASSERT(strstr(out, "\"delta\":\"Before.\""));
        if (pass != 3) TEST_ASSERT(strstr(out, "\"delta\":\"hello \""));
        TEST_ASSERT(!strstr(out, "arguments.done"));
        buf_puts(&wire, out);
        free(out);
        if (!truncated) {
            for (const char *p = rest; *p; p++) {
                buf_putc(&raw, *p);
                TEST_ASSERT(openai_sse_stream_update(sv[0], NULL, &r, "resp", &st,
                                                     raw.ptr, raw.len, false));
            }
        }
        TEST_ASSERT(openai_sse_stream_update(sv[0], NULL, &r, "resp", &st, raw.ptr, raw.len, true));
        char *content = NULL, *reasoning = NULL;
        tool_calls calls = {0};
        bool valid = parse_generated_message_ex(raw.ptr, true, &r.tool_orders, &content, &reasoning, &calls);
        TEST_ASSERT(valid == !truncated);
        apply_openai_stream_tool_ids(&calls, &st);
        TEST_ASSERT(responses_previews_match(live, &calls) == valid);
        if (pass == 2 && calls.len) calls.v[0].arguments[1] = 'x';
        TEST_ASSERT(responses_sse_finish(sv[0], &r, "resp", live, content, reasoning,
                                         &calls, valid ? "tool_calls" : "length", 8, 24));
        out = read_socket_text(sv[1]);
        buf_puts(&wire, out);
        free(out);
        TEST_ASSERT(!strstr(wire.ptr, "chat.completion") && !strstr(wire.ptr, "<tool_call>"));
        TEST_ASSERT(strstr(wire.ptr, pass == 0 ? "event: response.completed\n" :
                                    truncated ? "event: response.incomplete\n" : "event: response.failed\n"));
        TEST_ASSERT((strstr(wire.ptr, "arguments.done") != NULL) == (pass == 0));
        buf args[2] = {0};
        int seq = 0;
        for (const char *p = wire.ptr; (p = strstr(p, "\ndata: ")); ) {
            p += 7;
            const char *event = p;
            if (!json_skip_value(&p)) {
                TEST_ASSERT(false);
                break;
            }
            const char *sn = strstr(event, "\"sequence_number\":");
            TEST_ASSERT(sn && sn < p && atoi(sn + strlen("\"sequence_number\":")) == seq);
            seq++;
            const char *arg_event = "{\"type\":\"response.function_call_arguments.delta\"";
            if (strncmp(event, arg_event, strlen(arg_event))) continue;
            const char *delta = strstr(event, "\"delta\":");
            int i = -1;
            const char *item = strstr(event, "\"item_id\":\"fc_resp_");
            TEST_ASSERT(item && sscanf(item, "\"item_id\":\"fc_resp_%d", &i) == 1);
            if (!delta || i < 0 || i > 1) {
                TEST_ASSERT(false);
                break;
            }
            const char *index = strstr(item, i ? "\"output_index\":3" : "\"output_index\":2");
            TEST_ASSERT(index && index < p);
            delta += strlen("\"delta\":");
            char *part = NULL;
            TEST_ASSERT(json_string(&delta, &part));
            if (part) {
                TEST_ASSERT(utf8_stream_safe_len(part, 0, strlen(part), false) == strlen(part));
                buf_puts(&args[i], part);
                free(part);
            }
        }
        TEST_ASSERT(seq == live->sequence);
        if (!pass) {
            TEST_ASSERT(calls.len == 2);
            for (int i = 0; i < calls.len && i < 2; i++) {
                TEST_ASSERT(args[i].ptr && !strcmp(args[i].ptr, calls.v[i].arguments));
                TEST_ASSERT(calls.v[i].id && strstr(wire.ptr, calls.v[i].id));
            }
        }
        for (int i = 0; i < 2; i++) buf_free(&args[i]);
        free(content);
        free(reasoning);
        tool_calls_free(&calls);
        buf_free(&wire);
        buf_free(&raw);
        openai_stream_free(&st);
        close(sv[0]);
        close(sv[1]);
    }
    request_free(&r);
}

static void test_responses_native_arguments(void) {
    request r;
    request_init(&r, REQ_CHAT, 128);
    r.api = API_RESPONSES;
    r.stream = r.has_tools = true;
    r.think_mode = Q36_THINK_NONE;
    tool_schema_orders_add_json(&r.tool_orders,
        "{\"name\":\"write\",\"parameters\":{\"type\":\"object\",\"properties\":{"
        "\"path\":{\"type\":\"string\"},\"content\":{\"type\":\"string\"},"
        "\"count\":{\"type\":\"integer\"}}}}");
    const char *bodies[] = {
        "{\"name\":\"write\",\"args\":{\"path\":\"a\",\"content\":\"中\\n\\ud83c\\udf31<abc>\",\"count\":3}}",
        "{\"args\":{\"path\":\"a\",\"content\":\"中\\n🌱<abc>\",\"count\":3},\"name\":\"write\"}",
        "<atem:function_calls>\n<atem:invoke name=\"write\"><atem:parameter name=\"path\">a</atem:parameter>"
        "<atem:parameter name=\"content\">中\n🌱<abc></atem:parameter>"
        "<atem:parameter name=\"count\">3</atem:parameter></atem:invoke></atem:function_calls>"
    };
    for (int i = 0; i < 3; i++) {
        int sv[2];
        if (socketpair(AF_UNIX, SOCK_STREAM, 0, sv)) {
            TEST_ASSERT(false);
            break;
        }
        bool muse = i == 2;
        native_tool_stream native = {.in_body = true};
        buf_puts(&native.header, muse ? "assistant to=write" : "write");
        openai_stream st;
        openai_stream_start(&r, &st);
        responses_stream *rs = &st.responses;
        TEST_ASSERT(responses_sse_start(sv[0], rs, &r, "resp"));
        buf raw = {0};
        buf_puts(&raw, "Before.\n\n");
        TEST_ASSERT(openai_sse_stream_update(sv[0], NULL, &r, "resp", &st, raw.ptr, raw.len, false));
        for (const char *p = bodies[i]; *p; p++) {
            buf_putc(&native.body, *p);
            TEST_ASSERT(responses_native_update(sv[0], NULL, &r, "resp", &st, &native, muse, &raw));
        }
        char *out = read_socket_text(sv[1]);
        TEST_ASSERT(strstr(out, "response.function_call_arguments.delta"));
        TEST_ASSERT(!strstr(out, "arguments.done"));
        free(out);
        TEST_ASSERT(rs->arguments.ptr && !strcmp(rs->arguments.ptr, "{\"path\":\"a\",\"content\":\"中\\n🌱<abc>\""));
        char *xml = muse ? muse_call_xml("write", native.body.ptr) :
                           inkling_call_xml("write", native.body.ptr);
        TEST_ASSERT(xml);
        if (xml) buf_puts(&raw, xml);
        free(xml);
        native_tool_reset(&native);
        TEST_ASSERT(openai_sse_stream_update(sv[0], NULL, &r, "resp", &st, raw.ptr, raw.len, true));
        char *content = NULL, *reasoning = NULL;
        tool_calls calls = {0};
        TEST_ASSERT(parse_generated_message_ex(raw.ptr, false, &r.tool_orders, &content, &reasoning, &calls));
        apply_openai_stream_tool_ids(&calls, &st);
        TEST_ASSERT(responses_previews_match(rs, &calls));
        TEST_ASSERT(responses_sse_finish(sv[0], &r, "resp", rs, content, reasoning,
                                         &calls, "tool_calls", 8, 24));
        out = read_socket_text(sv[1]);
        TEST_ASSERT(!strstr(out, "output_item.added"));
        TEST_ASSERT(strstr(out, "\"delta\":\",\\\"count\\\":3}\""));
        TEST_ASSERT(strstr(out, "event: response.completed\n"));
        free(out);
        free(content);
        free(reasoning);
        tool_calls_free(&calls);
        buf_free(&raw);
        openai_stream_free(&st);
        close(sv[0]);
        close(sv[1]);
    }
    request_free(&r);
}

static void test_responses_stream_item_lifecycle(void) {
    int sv[2] = {-1, -1};
    TEST_ASSERT(socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0);
    if (sv[0] < 0 || sv[1] < 0) return;
    request r;
    request_init(&r, REQ_CHAT, 128);
    tool_calls calls = {0};
    for (int i = 0; i < 2; i++) {
        tool_call call = {.id = xstrdup(i ? "call_second" : "call_first"),
                          .name = xstrdup("read"),
                          .arguments = xstrdup("{\"path\":\"text.png\"}")};
        tool_calls_push(&calls, call);
    }
    responses_stream st = {0};
    TEST_ASSERT(responses_sse_start(sv[0], &st, &r, "resp_items"));
    TEST_ASSERT(responses_sse_finish(sv[0], &r, "resp_items", &st, "hello", "why",
                                     &calls, "tool_calls", 4, 1));
    buf_free(&st.text);
    buf_free(&st.reasoning);
    shutdown(sv[0], SHUT_WR);
    char *out = read_socket_text(sv[1]);
    const char *cursor = out;
    for (int i = 0; i < 4; i++) {
        const char *added = strstr(cursor, "event: response.output_item.added\n");
        TEST_ASSERT(added != NULL);
        if (!added) break;
        const char *done = strstr(added, "event: response.output_item.done\n");
        TEST_ASSERT(done != NULL);
        if (!done) break;
        const char *payload = strstr(added, i < 2 ? "text.delta\"" : "arguments.done\"");
        TEST_ASSERT(payload && payload < done);
        char index[40];
        snprintf(index, sizeof(index), "\"output_index\":%d,", i);
        const char *position = strstr(added, index);
        TEST_ASSERT(position && position < done);
        cursor = done + 1;
    }
    TEST_ASSERT(strstr(cursor, "event: response.completed\n") != NULL);
    TEST_ASSERT(strstr(out, "\"call_id\":\"call_first\"") != NULL);
    TEST_ASSERT(strstr(out, "\"call_id\":\"call_second\"") != NULL);
    for (const char *p = out; (p = strstr(p, "\ndata: ")); ) {
        p += 7;
        TEST_ASSERT(json_skip_value(&p));
    }
    free(out);
    tool_calls_free(&calls);
    request_free(&r);
    close(sv[0]);
    close(sv[1]);
}

static void test_cors_headers_are_opt_in(void) {
    int sv[2] = {-1, -1};
    TEST_ASSERT(socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0);
    if (sv[0] < 0 || sv[1] < 0) return;
    bool old = g_enable_cors;
    g_enable_cors = true;
    TEST_ASSERT(http_response(sv[0], 200, "text/plain", ""));
    shutdown(sv[0], SHUT_WR);
    char *out = read_socket_text(sv[1]);
    TEST_ASSERT(strstr(out, "Access-Control-Allow-Origin: *") != NULL);
    TEST_ASSERT(strstr(out, "Access-Control-Allow-Methods: GET, POST, OPTIONS") != NULL);
    TEST_ASSERT(strstr(out, "Access-Control-Allow-Headers: *") != NULL);
    g_enable_cors = old;
    free(out);
    close(sv[0]);
    close(sv[1]);
}

static void test_server_streaming_options(void) {
    char *argv[] = {
        "q36-server",
        "--ssd-streaming-full-layers", "0",
        "--ssd-streaming-cache-experts", "512",
        "--ssd-streaming-cold",
    };
    server_config c = parse_options((int)(sizeof(argv) / sizeof(argv[0])), argv);
    TEST_ASSERT(c.engine.ssd_streaming);
    char *loopv[] = {"q36-server", "--no-loop-escaping"};
    TEST_ASSERT(!c.disable_loop_escaping && parse_options(2, loopv).disable_loop_escaping);
    TEST_ASSERT(c.engine.ssd_streaming_cold);
    TEST_ASSERT(c.engine.ssd_streaming_full_layers == 0);
    TEST_ASSERT(c.engine.ssd_streaming_full_layers_set);
    TEST_ASSERT(c.engine.ssd_streaming_cache_experts == 512);
    TEST_ASSERT(c.engine.cache_type_k == Q36_KV_CACHE_F16);
    TEST_ASSERT(c.engine.cache_type_v == Q36_KV_CACHE_F16);

    char *resident_argv[] = {"q36-server", "--vulkan"};
    c = parse_options(2, resident_argv);
    TEST_ASSERT(c.engine.cache_type_k == Q36_KV_CACHE_AUTO);
    TEST_ASSERT(c.engine.cache_type_v == Q36_KV_CACHE_AUTO);

    char *uniform_argv[] = {"q36-server", "--vulkan", "-ctk", "q4_0", "-ctv", "q4_0"};
    c = parse_options(6, uniform_argv);
    TEST_ASSERT(c.engine.cache_type_k == Q36_KV_CACHE_Q4_0);
    TEST_ASSERT(c.engine.cache_type_v == Q36_KV_CACHE_Q4_0);

    char *cpu_argv[] = {"q36-server", "--cpu"};
    c = parse_options(2, cpu_argv);
    TEST_ASSERT(c.engine.cache_type_k == Q36_KV_CACHE_F16);
    TEST_ASSERT(c.engine.cache_type_v == Q36_KV_CACHE_F16);

    char *explicit_argv[] = {
        "q36-server", "--ssd-streaming", "-ctk", "q8_0", "-ctv", "q4_0",
    };
    c = parse_options(6, explicit_argv);
    TEST_ASSERT(c.engine.cache_type_k == Q36_KV_CACHE_Q8_0);
    TEST_ASSERT(c.engine.cache_type_v == Q36_KV_CACHE_Q4_0);

    char *batched_argv[] = {
        "q36-server", "--batched-session", "4",
        "--mixed-prefill-quantum", "64",
    };
    c = parse_options(5, batched_argv);
    TEST_ASSERT(c.batched_sessions == 4);
    TEST_ASSERT(c.mixed_prefill_quantum == 64);
    server s = {.mixed_prefill_quantum = c.mixed_prefill_quantum};
    TEST_ASSERT(server_prefill_quantum_for(&s, true) == 64);
}

static void test_server_mtp_options(void) {
    struct {
        int argc;
        char *argv[14];
        const char *path;
        int draft;
        float margin;
        bool opportunistic;
    } cases[] = {
        {1, {"q36-server"}, NULL, 8, 0, false},
        {4, {"q36-server", "--mtp", "-m", "embedded.gguf"}, "embedded.gguf", 8, 0, true},
        {5, {"q36-server", "-m", "main.gguf", "--mtp", "head.gguf"}, "head.gguf", 8, 0, true},
        {9, {"q36-server", "--mtp-draft", "3", "--mtp-margin", "2", "--no-mtp-opportunistic",
             "--mtp", "-m", "main.gguf"}, "main.gguf", 3, 2, false},
        {6, {"q36-server", "--mtp", "--mtp-draft", "1", "-m", "main.gguf"}, "main.gguf", 1, 0, false},
        {6, {"q36-server", "--mtp", "--batched-session", "4", "-m", "main.gguf"}, "main.gguf", 8, 0, true},
    };
    for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); i++) {
        server_config c = parse_options(cases[i].argc, cases[i].argv);
        TEST_ASSERT(c.engine.mtp_path == NULL ? cases[i].path == NULL :
            cases[i].path && !strcmp(c.engine.mtp_path, cases[i].path));
        TEST_ASSERT(c.engine.mtp_draft_tokens == cases[i].draft);
        TEST_ASSERT(c.engine.mtp_margin == cases[i].margin);
        TEST_ASSERT(c.mtp_opportunistic == cases[i].opportunistic);
    }
}

static void test_batched_prefill_round_robin(void) {
    server s = {0};
    server_slot slots[4] = {0};
    s.slots = slots;
    s.slot_count = 4;
    s.last_prefill_slot = 0;
    slots[0].prefill_waiting = true;
    slots[2].prefill_waiting = true;
    slots[3].prefill_waiting = true;
    TEST_ASSERT(server_next_prefill_slot_locked(&s) == 2);
    s.last_prefill_slot = 2;
    TEST_ASSERT(server_next_prefill_slot_locked(&s) == 3);
    slots[3].prefill_waiting = false;
    TEST_ASSERT(server_next_prefill_slot_locked(&s) == 0);
    slots[0].prefill_waiting = false;
    slots[2].prefill_waiting = false;
    TEST_ASSERT(server_next_prefill_slot_locked(&s) == -1);
}

static void test_batched_slot_scoring(void) {
    TEST_ASSERT(job_slot_score_values(false, false, 80, 80) >
                job_slot_score_values(false, false, 79, 80));
    TEST_ASSERT(job_slot_score_values(false, false, 80, 80) >
                job_slot_score_values(false, false, 40, 40));
    TEST_ASSERT(job_slot_score_values(false, false, 40, 80) >
                job_slot_score_values(false, false, 10, 80));
    TEST_ASSERT(job_slot_score_values(true, false, 80, 80) == INT_MIN);
    TEST_ASSERT(job_slot_score_values(false, true, 80, 80) == INT_MIN);
    TEST_ASSERT(job_slot_score_values(false, false, 0, 0) == 0);

    /* A title request must not replace the long conversation in slot 0. */
    TEST_ASSERT(job_slot_better(0, 86623, INT_MIN, 0));
    TEST_ASSERT(job_slot_better(0, 506, 0, 86623));
    TEST_ASSERT(!job_slot_better(0, 86623, 0, 506));
    TEST_ASSERT(!job_slot_better(0, 506, 0, 506));
    TEST_ASSERT(!job_slot_better(10, 0, 40, 86623));
    TEST_ASSERT(!job_slot_better(INT_MIN, 0, INT_MIN, 10));
}

static void test_tool_draft_limits(void) {
    static const struct { const char *text; bool draft; } cases[] = {
        {"", true},
        {"Let me look at the file", true},
        {"a <", false},
        {"done</thi", false},
        {"<tool_c", false},
        {"<tool_call>", false},
        {"<tool_call>\n<function=write", false},
        {"<tool_call>\n<function=write>\n<parameter=path", false},
        {"<tool_call>\n<function=write>\n<parameter=path>", true},
        {"<tool_call>\n<function=write>\n<parameter=path>\nif a < b", true},
        {"<tool_call>\n<function=write>\n<parameter=path>\nx<", false},
        {"<tool_call>\n<function=write>\n<parameter=path>\nx</par", false},
        {"<tool_call>\n<function=write>\n<parameter=path>\nx</parent", true},
        {"<tool_call>\n<function=write>\n<parameter=path>\nx</parameter>", false},
        {"<tool_call>\n<function=write>\n</function>\n</tool_call>", true},
    };
    for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); i++) {
        qwen_tool_decode_tracker dt;
        qwen_tool_decode_tracker_init(&dt);
        size_t len = strlen(cases[i].text);
        qwen_tool_decode_tracker_update(&dt, cases[i].text, len);
        TEST_ASSERT(qwen_tool_allows_draft(&dt, cases[i].text, len) == cases[i].draft);
    }
}

static void test_batched_decode_cancellation(void) {
    server s = {0};
    server_slot slots[2] = {0};
    s.slots = slots;
    s.slot_count = 2;
    s.decode_pending = 2;
    slots[0].decode_pending = true;
    slots[1].decode_pending = true;
    pthread_cond_init(&s.model_cv, NULL);
    server_cancel_decode_waiters_locked(&s);
    TEST_ASSERT(s.decode_pending == 0);
    TEST_ASSERT(!slots[0].decode_pending && slots[0].decode_done);
    TEST_ASSERT(!slots[1].decode_pending && slots[1].decode_done);
    TEST_ASSERT(slots[0].decode_rc != 0 && slots[1].decode_rc != 0);
    pthread_cond_destroy(&s.model_cv);
}

static const char test_inline_png_base64[] =
    "iVBORw0KGgoAAAANSUhEUgAAAAIAAAACCAYAAABytg0kAAAAFUlEQVR4nGP8z8DQwMDAwMAEIkAYABglAYOd/VRoAAAAAElFTkSuQmCC";

static void test_openai_inline_image_content(void) {
    buf json = {0};
    buf_puts(&json,
        "[{\"role\":\"user\",\"content\":[{\"type\":\"input_text\","
        "\"text\":\"describe \"},{\"type\":\"image_url\","
        "\"image_url\":{\"url\":\"data:image/png;base64,");
    buf_puts(&json, test_inline_png_base64);
    buf_puts(&json, "\"}},{\"type\":\"text\",\"text\":\" please\"}]}]");
    const char *p = json.ptr;
    chat_msgs msgs = {0};
    TEST_ASSERT(parse_messages(&p, &msgs));
    TEST_ASSERT(msgs.len == 1);
    TEST_ASSERT(msgs.v[0].images.len == 1);
    TEST_ASSERT(strstr(msgs.v[0].content, "describe ") == msgs.v[0].content);
    TEST_ASSERT(strstr(msgs.v[0].content, " please") != NULL);
    TEST_ASSERT(msgs.v[0].images.v[0].encoded_len >= 8);
    TEST_ASSERT(!memcmp(msgs.v[0].images.v[0].encoded, "\x89PNG\r\n\x1a\n", 8));
    chat_msgs_free(&msgs);
    buf_free(&json);
}

static void test_http_image_paths_and_urls_are_rejected(void) {
    const char *cases[] = {
        "[{\"role\":\"user\",\"content\":[{\"type\":\"image_url\","
        "\"image_url\":{\"url\":\"https://example.com/a.png\"}}]}]",
        "[{\"role\":\"user\",\"content\":[{\"type\":\"image_url\","
        "\"image_url\":{\"url\":\"/tmp/a.png\"}}]}]",
    };
    for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); i++) {
        const char *p = cases[i];
        chat_msgs msgs = {0};
        TEST_ASSERT(!parse_messages(&p, &msgs));
        chat_msgs_free(&msgs);
    }
}

static void test_anthropic_inline_image_content(void) {
    buf json = {0};
    buf_puts(&json,
        "[{\"role\":\"user\",\"content\":[{\"type\":\"image\","
        "\"source\":{\"type\":\"base64\",\"media_type\":\"image/png\","
        "\"data\":\"");
    buf_puts(&json, test_inline_png_base64);
    buf_puts(&json, "\"}},{\"type\":\"text\",\"text\":\"describe\"}]}]");
    const char *p = json.ptr;
    chat_msgs msgs = {0};
    TEST_ASSERT(parse_anthropic_messages(&p, &msgs));
    TEST_ASSERT(msgs.len == 1);
    TEST_ASSERT(msgs.v[0].images.len == 1);
    TEST_ASSERT(strstr(msgs.v[0].content, "describe") != NULL);
    chat_msgs_free(&msgs);
    buf_free(&json);
}

static void test_responses_inline_image_content(void) {
    buf json = {0};
    buf_puts(&json, "[{\"type\":\"input_text\",\"text\":\"describe \"},"
                   "{\"type\":\"input_image\",\"image_url\":\"data:image/png;base64,");
    buf_puts(&json, test_inline_png_base64);
    buf_puts(&json, "\"}]");
    const char *p = json.ptr;
    chat_msg msg = {0};
    TEST_ASSERT(parse_openai_content(&p, &msg));
    TEST_ASSERT(msg.images.len == 1);
    TEST_ASSERT(strstr(msg.content, "describe ") == msg.content);
    chat_msg_free(&msg);
    buf_free(&json);
}

static void test_anthropic_tool_image_output(void) {
    buf json = {0};
    buf_puts(&json, "[{\"content\":[{\"type\":\"tool_result\","
                    "\"tool_use_id\":\"tool_test\",\"content\":["
                    "{\"type\":\"text\",\"text\":\"read image\"},"
                    "{\"type\":\"image\",\"source\":{\"type\":\"base64\","
                    "\"media_type\":\"image/png\",\"data\":\"");
    buf_puts(&json, test_inline_png_base64);
    buf_puts(&json, "\"}}]}],\"role\":\"user\"}]");
    const char *p = json.ptr;
    chat_msgs msgs = {0};
    TEST_ASSERT(parse_anthropic_messages(&p, &msgs));
    TEST_ASSERT(msgs.len == 1 && msgs.v[0].images.len == 1);
    TEST_ASSERT(strstr(msgs.v[0].content, "<tool_response>\nread image") != NULL);
    TEST_ASSERT(strstr(msgs.v[0].content, msgs.v[0].images.v[0].marker) != NULL);
    chat_msgs_free(&msgs);
    buf_free(&json);
    const char *invalid[] = {
        "[{\"role\":\"user\",\"content\":[{\"type\":\"tool_result\",\"content\":["
        "{\"type\":\"tool_use\",\"name\":\"bash\",\"input\":{}}]}]}]",
        "[{\"role\":\"user\",\"content\":[{\"type\":\"tool_result\",\"content\":["
        "{\"type\":\"tool_result\",\"content\":\"nested\"}]}]}]",
    };
    for (size_t i = 0; i < 2; i++) {
        p = invalid[i];
        TEST_ASSERT(!parse_anthropic_messages(&p, &msgs));
        chat_msgs_free(&msgs);
    }
}

static void test_responses_tool_image_output(void) {
    const char *types[] = {"function_call_output", "custom_tool_call_output", "reasoning"};
    for (size_t i = 0; i < 3; i++) {
        buf json = {0};
        buf_puts(&json, "[{\"type\":\"");
        buf_puts(&json, types[i]);
        buf_puts(&json, "\",\"call_id\":\"call_test\",\"output\":["
                       "{\"type\":\"input_text\",\"text\":\"read image\"},"
                       "{\"type\":\"input_image\",\"image_url\":\"data:image/png;base64,");
        buf_puts(&json, test_inline_png_base64);
        buf_puts(&json, "\"}]}]");
        const char *p = json.ptr;
        chat_msgs msgs = {0};
        bool ok = parse_responses_input(&p, &msgs);
        TEST_ASSERT(ok == (i < 2));
        if (ok) {
            TEST_ASSERT(msgs.len == 1 && !strcmp(msgs.v[0].role, "tool"));
            TEST_ASSERT(msgs.v[0].images.len == 1);
            TEST_ASSERT(strstr(msgs.v[0].content, msgs.v[0].images.v[0].marker) != NULL);
        }
        chat_msgs_free(&msgs);
        buf_free(&json);
    }
}

static void test_tool_only_continuation_binding(void) {
    const char *p = "[{\"role\":\"user\",\"content\":[{\"type\":\"tool_result\",\"tool_use_id\":\"call-secret\",\"content\":\"done\"}]}]";
    chat_msgs msgs = {0};
    TEST_ASSERT(parse_anthropic_messages(&p, &msgs));
    request r = {.api = API_ANTHROPIC};
    request_note_tool_continuation(&r, &msgs, "tools");
    TEST_ASSERT(r.continuation_count == 1);
    TEST_ASSERT(!strcmp(r.continuation_ids[0], "call-secret"));
    char *ids[] = {"call-secret"};
    server_slot slot = {.pending_ids = ids, .pending_count = 1,
                        .pending_api = API_ANTHROPIC, .pending_tools = "tools"};
    TEST_ASSERT(slot_pending_matches(&slot, &r));
    slot.pending_pos = 1;
    TEST_ASSERT(!slot_pending_matches(&slot, &r));
    slot.pending_pos = 0;
    slot.pending_tools = "different tools";
    TEST_ASSERT(!slot_pending_matches(&slot, &r));
    slot.pending_tools = "tools";
    ids[0] = "other-call";
    TEST_ASSERT(!slot_pending_matches(&slot, &r));
    request_free(&r);
    chat_msgs_free(&msgs);

    p = "[{\"role\":\"user\",\"content\":[{\"type\":\"tool_result\",\"tool_use_id\":\"call-secret\",\"content\":\"done\"},\"new user instruction\"]}]";
    TEST_ASSERT(parse_anthropic_messages(&p, &msgs));
    r.api = API_ANTHROPIC;
    request_note_tool_continuation(&r, &msgs, "tools");
    TEST_ASSERT(r.continuation_count == 0);
    request_free(&r);
    chat_msgs_free(&msgs);

    p = "[{\"role\":\"user\",\"content\":\"<tool_response>call-secret</tool_response>\"}]";
    TEST_ASSERT(parse_anthropic_messages(&p, &msgs));
    r.api = API_ANTHROPIC;
    request_note_tool_continuation(&r, &msgs, "tools");
    TEST_ASSERT(r.continuation_count == 0);
    request_free(&r);
    chat_msgs_free(&msgs);
}

static void test_server_image_embedding_cache(void) {
    server_image_cache cache = {0};
    uint8_t key = 1;
    float data[2] = {1.25f, -2.5f};
    server_image_input input = {.encoded = &key, .encoded_len = 1};
    q36_vision_embedding src = {.data = data, .token_count = 1,
                               .width = 42, .fingerprint = {7}};
    q36_vision_embedding out = {0};
    const size_t budget = 2 * (sizeof(data) + 1);
    TEST_ASSERT(!server_image_cache_get(&cache, &input, &out));
    server_image_cache_put(&cache, &input, &src, 2, budget);
    TEST_ASSERT(server_image_cache_get(&cache, &input, &out));
    TEST_ASSERT(out.data != data && !memcmp(out.data, data, sizeof(data)));
    TEST_ASSERT(out.width == 42 && out.fingerprint[0] == 7);
    out.data[0] = 99;
    q36_vision_embedding_free(&out);
    key = 2;
    TEST_ASSERT(!server_image_cache_get(&cache, &input, &out));
    server_image_cache_put(&cache, &input, &src, 2, budget);
    key = 1;
    TEST_ASSERT(server_image_cache_get(&cache, &input, &out));
    TEST_ASSERT(out.data[0] == data[0]);
    q36_vision_embedding_free(&out);
    key = 3;
    server_image_cache_put(&cache, &input, &src, 2, budget);
    TEST_ASSERT(cache.bytes == budget && cache.encoded_bytes == 2 && cache.evictions == 1);
    key = 2;
    TEST_ASSERT(!server_image_cache_get(&cache, &input, &out));
    key = 1;
    TEST_ASSERT(server_image_cache_get(&cache, &input, &out));
    q36_vision_embedding_free(&out);
    TEST_ASSERT(cache.hits == 3 && cache.misses == 3);
    server_image_cache_clear(&cache);
    TEST_ASSERT(cache.bytes == 0 && cache.encoded_bytes == 0 && cache.clock == 0);
    for (key = 1; key <= SERVER_IMAGE_CACHE_ENTRIES + 1; key++)
        server_image_cache_put(&cache, &input, &src, 2, 4096);
    TEST_ASSERT(cache.bytes == SERVER_IMAGE_CACHE_ENTRIES * (sizeof(data) + 1));
    key = 1;
    TEST_ASSERT(!server_image_cache_get(&cache, &input, &out));
    server_image_cache_clear(&cache);
    src.token_count = UINT32_MAX;
    server_image_cache_put(&cache, &input, &src, UINT32_MAX, SIZE_MAX);
    TEST_ASSERT(cache.bytes == 0);
    src.token_count = 1;
    server_image_cache_put(&cache, &input, &src, 2, sizeof(data));
    TEST_ASSERT(cache.bytes == 0);
}

static void q36_server_unit_tests_run(void) {
    test_api_keys();
    test_connection_limits();
    test_request_queue();
    test_prompt_progress();
    test_prefill_stream();
    test_openai_inline_image_content();
    test_http_image_paths_and_urls_are_rejected();
    test_anthropic_inline_image_content();
    test_responses_inline_image_content();
    test_anthropic_tool_image_output();
    test_responses_tool_image_output();
    test_server_image_embedding_cache();
    test_tool_only_continuation_binding();
    test_batched_prefill_round_robin();
    test_batched_slot_scoring();
    test_batched_decode_cancellation();
    test_tool_draft_limits();
    test_request_defaults_match_qwen_api();
    test_explicit_sampling_wins();
    test_reasoning_effort_mapping();
    test_qwen38_effort_prompt();
    test_api_thinking_controls_parse();
    test_render_think_max_prompt_prefix();
    test_render_non_thinking_prompt_closes_think();
    test_native_tool_frames();
    test_inkling_repeated_tool();
    test_render_drops_old_reasoning_without_tools();
    test_render_preserves_reasoning_with_tools();
    test_tool_schema_order_from_anthropic_schema();
    test_tool_schema_order_from_openai_tools();
    test_anthropic_tool_schema_uses_qwen_fields();
    test_qwen4_tool_signatures();
    test_anthropic_prompt_matches_openai_tool_result();
    test_responses_input_parses_qwen_tool_continuation();
    test_responses_output_is_protocol_native();
    test_responses_terminal_status();
    test_usage_reports_reasoning_and_timings();
    test_server_metrics_totals();
    test_loop_request();
    test_responses_stream_uses_responses_events();
    test_responses_live_deltas();
    test_responses_native_arguments();
    test_responses_stream_item_lifecycle();
    test_context_length_error_uses_protocol_standard_shape();
    test_cors_headers_are_opt_in();
    test_server_streaming_options();
    test_server_mtp_options();
    test_tool_prompt_args_preserve_call_order();
    test_openai_tool_args_preserve_call_order();
    test_anthropic_thinking_and_tool_args_preserve_call_order();
    test_anthropic_live_stream_sends_incremental_blocks();
    test_anthropic_qwen_tool_stream_sends_answer_before_finish();
    test_openai_tool_stream_sends_incremental_text();
    test_openai_chat_stream_splits_reasoning_without_tools();
    test_openai_qwen_tool_stream_sends_answer_before_finish();
    test_openai_tool_stream_sends_partial_arguments();
    test_openai_tool_stream_waits_for_incomplete_tool_tags();
    test_openai_tool_stream_sends_partial_raw_arguments();
    test_openai_tool_stream_preserves_ampersands();
    test_openai_tool_stream_holds_partial_utf8_arguments();
    test_openai_tool_stream_handles_multiple_calls();
    test_streaming_holds_partial_utf8();
    test_parse_short_qwen_tool_and_canonical_suffix();
    test_qwen_tool_parser_preserves_multiline_parameters();
    test_tool_boolean_python_literals();
    test_tool_arguments_preserve_schema_strings();
    test_tool_parse_failure_returns_recoverable_finish();
    test_thinking_tool_markers_are_not_executable();
    test_tool_checkpoint_suffix_is_future_prompt_canonical();
    test_tool_checkpoint_minifies_json_parameters();
    test_tool_memory_replays_sampled_qwen_tool();
    test_tool_memory_preserves_empty_think_per_id();
    test_qwen_reply_prefix();
    test_exact_tool_replay_can_be_disabled();
    test_qwen_tool_decode_state_separates_structure_and_payload();
    test_tool_memory_max_ids_prunes_oldest();
    test_kv_quant_bits();
    test_kv_tool_map_filters_by_qwen_tool_text();
    test_kv_tool_map_restores_before_prompt_render();
    test_thinking_checkpoint_canonical_matches_future_prompt();
    test_thinking_canonical_empty_content();
    test_thinking_canonical_multi_turn();
    test_thinking_canonical_with_tools_preserves_reasoning();
    test_thinking_canonical_non_thinking_mode_noop();
    test_fixed_template_inline_controls();
    test_fixed_template_chronological_system_messages();
    test_fixed_template_tool_error_recovery();
    test_anthropic_tool_error_recovery();
    test_fixed_template_reasoning_extraction();
    test_reasoning_message_aliases();
    test_chat_template_kwargs_parse();
    test_qwen_tool_call_rendering();
    test_muse_tool_calls();
    test_native_tool_replay();
    test_tool_separator_whitespace_is_not_content();
    test_qwen_tool_prompt_preserves_tool_supplied_text();
    test_stop_list_parses_all_sequences();
    test_stop_list_streaming_holds_and_trims_stop_text();
    test_json_skip_has_nesting_limit();
    test_json_string_handles_surrogates();
    test_json_owned_replacement_is_atomic();
    test_api_parsers_reject_nonfinite_numbers();
    test_api_parsers_reject_malformed_duplicate_strings();
    test_model_metadata_clamps_completion_to_context();
    test_gguf_counts_are_rejected_before_allocation();
    test_http_request_read_errors();
    test_client_socket_nonblocking_flag();
    test_thinking_state_tracks_prompt_and_generated_tags();
    test_thinking_checkpoint_canonicalization_gate();
    test_tool_marker_state_ignores_orphan_end();
    test_canonical_rewrite_rebuilds_when_live_tail_changes();
    test_kv_cache_store_len_uses_configured_boundary();
    test_kv_cache_continued_uses_aligned_frontiers();
    test_sha1_bytes_hex_matches_known_vector();
    test_tool_id_set_handles_large_history();
    test_kv_cache_lookup_uses_longest_text_prefix();
    test_kv_cache_entry_can_be_touched_twice();
    test_kv_cache_eviction_values_fresh_snapshots();
    test_kv_cache_eviction_keeps_aligned_continued_frontiers();
}

#ifndef Q36_SERVER_TEST_NO_MAIN
int main(void) {
    q36_server_unit_tests_run();
    if (test_failures) {
        fprintf(stderr, "q36-server tests: %d failure(s)\n", test_failures);
        return 1;
    }
    puts("q36-server tests: ok");
    return 0;
}
#endif

#endif
