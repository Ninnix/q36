#include "q36.h"
#include "q36_image.h"
#include "q36_distributed.h"
#include "q36_tool_text.h"
#include "q36_prompt_prefix.h"
#include "q36_help.h"
#include "q36_kvstore.h"
#include "q36_web.h"
#include "linenoise.h"

#include <errno.h>
#include <ctype.h>
#include <dirent.h>
#include <fnmatch.h>
#include <fcntl.h>
#include <limits.h>
#include <math.h>
#include <poll.h>
#include <pthread.h>
#include <regex.h>
#include <signal.h>
#include <stdarg.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <sys/ioctl.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <termios.h>
#include <time.h>
#include <unistd.h>
#ifdef __APPLE__
#include <copyfile.h>
#elif defined(__linux__)
#include <sys/xattr.h>
#endif

static void *xmalloc(size_t n);
static void *xrealloc(void *p, size_t n);
static char *xstrdup(const char *s);
#include "q36_tool_json.h"

/* This is intentionally not in linenoise.h, but it is part of the existing
 * multiplexed editor implementation.  The agent uses it only to restore text
 * after Enter is pressed while the model is still busy. */
int linenoiseEditInsert(struct linenoiseState *l, const char *c, size_t clen);

#define AGENT_RESIDENT_CTX 100000
#define AGENT_STREAMING_CTX 100000
#define AGENT_THINKING_BUDGET_DEFAULT 50000

static int set_nonblock(int fd, bool on, int *old_flags);
static int agent_replace_file(const char *path, const char *data, size_t len,
                              const char *expected, size_t expected_len,
                              char *err, size_t errlen);
static bool agent_parse_bool_default(const char *s, bool def);

/* ============================================================================
 * Configuration, Worker State, And Streaming Types
 * ============================================================================
 *
 * The agent is intentionally a single process: the UI thread owns terminal
 * input/output, while the worker thread owns the live Q36 session and KV state.
 * These types define the shared state and the small streaming state machines
 * used to render sampled assistant text and Qwen tool calls as they arrive.
 */

typedef struct {
    const char *prompt;
    const char *system;
    q36_prompt_prefix prefix;
    const char *trace_path;
    int n_predict;
    int thinking_budget;
    int ctx_size;
    q36_sampling_options sampling;
    uint64_t seed;
    q36_think_mode think_mode;
    bool think_mode_set;
    bool mtp_opportunistic;
} agent_generation_options;

typedef struct {
    q36_engine_options engine;
    agent_generation_options gen;
    const char *chdir_path;
    const char *api_base;
    bool tokens_set,seed_set;
    bool non_interactive;
    bool edit_upto;
    bool loop_escaping;
    int loop_passes, loop_switch_max;
} agent_config;

typedef struct {
    uint8_t *data;
    size_t len;
} agent_image_file;

typedef enum {
    AGENT_WORKER_IDLE,
    AGENT_WORKER_PREFILL,
    AGENT_WORKER_GENERATING,
    AGENT_WORKER_COMPACTING,
    AGENT_WORKER_SAVING,
    AGENT_WORKER_ERROR,
    AGENT_WORKER_STOPPED,
} agent_worker_state;

typedef enum {
    AGENT_THINK_TOGGLE,
    AGENT_THINK_FOUR_LEVELS,
    AGENT_THINK_QWEN4,
    AGENT_THINK_INKLING,
    AGENT_THINK_NEMOCHONK,
} agent_think_profile;

typedef struct {
    agent_worker_state state;
    bool api;
    int prefill_done;
    int prefill_total;
    unsigned prefill_label;
    double prefill_tps;
    int generated;
    int compact_hidden;
    double gen_tps;
    bool greedy_sampling;
    int ctx_used;
    int ctx_size;
    int power_percent;
    q36_think_mode think_mode;
    int thinking_budget;
    agent_think_profile think_profile;
    char error[256];
} agent_status;

typedef struct agent_bash_job agent_bash_job;

/* Runtime preference only; never part of saved session metadata. */
typedef struct {
    bool enabled;
    bool instructed;
    enum {
        AGENT_HINTS_UNSET,
        AGENT_HINTS_OFF,
        AGENT_HINTS_ON,
        AGENT_HINTS_UNKNOWN,
    } applied;
} agent_hints;

typedef struct {
    int fd;
    int job_id;
    double deadline;
    char prompt[512];
} agent_password_request;

typedef struct {
    FILE *fp;
    char *path;
    unsigned turn;
    bool midline;
} agent_chatlog;

static void chatlog_byte(agent_chatlog *log, const char *role, unsigned char c);

typedef struct {
    q36_engine *engine;
    agent_config *cfg;
    q36_session *session;
    struct agent_api *api, *connection;
    char *local_path;
    q36_tokens transcript;
    q36_vision_span *images;
    agent_image_file *files;
    size_t image_count;
    size_t image_cap;
    agent_chatlog chatlog;
    bool chatlog_needs_prompt;
    char *cache_dir;
    char *sysprompt_path;
    char session_sha[41];
    char *loop_task;        /* Latest user message, for the automatic pass choice. */
    char *session_title;
    uint64_t session_created_at;
    char *legacy_session_path_to_delete;
    bool user_activity;
    bool session_dirty;
    int compact_reserve;
    pthread_t thread;
    pthread_mutex_t mu;
    pthread_cond_t cond;
    int wake_fd[2];
    FILE *trace;
    bool wake_pending;
    bool stop;
    bool interrupt;
    bool initialized;
    bool active;
    bool paused;
    bool save_requested;
    bool compact_requested;
    bool power_requested;
    int requested_power;
    int progress_base;
    double progress_started_at;
    bool refresh_tools;
    char *cmd_text;
    agent_status status;
    char *out;
    size_t out_len;
    size_t out_cap;
    q36_web *web;
    bool web_approval_pending;
    bool web_approval_answered;
    bool web_approval_result;
    char web_approval_message[256];
    char web_approval_error[160];
    bool password_pending;
    bool password_answered;
    bool password_result;
    agent_password_request password_request;
    bool queued_user_drain_pending;
    bool queued_user_drain_answered;
    char *queued_user_drain_text;
    bool datetime_context_injected;
    bool input_rejected;
    agent_hints hints;
    bool thinking_enabled;
    char more_path[PATH_MAX];
    int more_next_line;
    off_t more_byte_offset;
    bool more_mid_line;
    bool more_bare;
    bool more_valid;
    agent_bash_job *bash_jobs;
    int next_bash_job_id;
    bool raw_mode_needs_restore;
} agent_worker;

static unsigned agent_next_prefill_label(void);

typedef struct agent_tail_capture {
    char *buf;
    size_t cap;
    size_t start;
    size_t len;
    size_t total;
} agent_tail_capture;

typedef enum {
    AGENT_MD_PENDING_NONE,
    AGENT_MD_PENDING_BACKTICK,
} agent_markdown_pending;

typedef struct agent_syntax agent_syntax;

typedef struct {
    q36_engine *engine;
    agent_worker *worker;
    agent_chatlog *chatlog;
    bool log_only;
    bool format_thinking;
    bool format_markdown;
    bool in_think;
    bool color_open;
    bool use_color;
    bool last_output_newline;
    bool wrote_visible_output;
    bool md_bold;
    bool md_italic;
    bool md_inline_code;
    bool md_hint;
    bool md_line_started;
    char md_hint_prefix[sizeof("> **Hint:**") - 1];
    size_t md_hint_prefix_len;
    char md_inline[4096];
    size_t md_inline_len;
    bool md_escape;
    bool md_code_block;
    bool md_fence_info;
    bool md_code_line_start;
    bool md_code_in_ml_comment;
    bool md_syntax_silent;
    bool md_syntax_has_highlight;
    agent_markdown_pending md_pending;
    size_t md_pending_len;
    const agent_syntax *md_syntax;
    char md_fence_lang[32];
    size_t md_fence_lang_len;
    const char *md_code_line_prefix;
    const char *md_code_line_prefix_color;
    bool md_code_highlight_upto;
    char *md_code_line;
    size_t md_code_line_len;
    size_t md_code_line_cap;
    char pending[16];
    size_t pending_len;
    char utf8_pending[4];
    size_t utf8_pending_len;
    size_t utf8_pending_need;
    agent_tail_capture *capture;
} agent_token_renderer;

typedef struct {
    char *name;
    char *value;
} agent_tool_arg;

typedef struct {
    char *name;
    agent_tool_arg *args;
    int argc;
    int argcap;
} agent_tool_call;

typedef struct {
    agent_tool_call *v;
    int len;
    int cap;
} agent_tool_calls;

typedef struct {
    char *text;
    size_t len;
    size_t cap;
} agent_tool_text_part;

typedef struct {
    const char *name; /* Borrowed from the parsed call until the result is appended. */
    agent_tool_text_part *parts;
    size_t part_count;
    size_t part_cap;
    q36_vision_embedding *images;
    agent_image_file *files;
    size_t image_count;
    size_t image_cap;
} agent_tool_observation;

typedef enum {
    AGENT_QWEN_TOOL_SEARCH,
    AGENT_QWEN_TOOL_STRUCTURAL,
    AGENT_QWEN_TOOL_PARAM_VALUE,
    AGENT_QWEN_TOOL_DONE,
    AGENT_QWEN_TOOL_ERROR,
} agent_qwen_tool_state;

typedef struct {
    native_tool_stream native;
    agent_qwen_tool_state state;
    char search_tail[64];
    size_t search_len;
    char *raw;
    size_t raw_len;
    size_t raw_cap;
    size_t parse_pos;
    agent_tool_call current;
    char *param_name;
    size_t param_value_start;
    bool param_close_prefix;
    agent_tool_calls calls;
    char error[160];
} agent_qwen_tool_parser;

typedef enum {
    AGENT_TOOL_PARAM_NORMAL,
    AGENT_TOOL_PARAM_PATH,
    AGENT_TOOL_PARAM_OFFSET,
    AGENT_TOOL_PARAM_CONTENT,
    AGENT_TOOL_PARAM_DIFF_OLD,
    AGENT_TOOL_PARAM_DIFF_NEW,
    AGENT_TOOL_PARAM_BASH_COMMAND,
} agent_tool_param_kind;

typedef struct {
    bool active;
    bool tool_announced;
    bool param_active;
    bool at_line_start;
    bool last_output_newline;
    agent_tool_param_kind param_kind;
    char tool_name[64];
    char param_name[64];
    char param_end_tail[64];
    size_t param_end_len;
    bool read_style;
    bool read_prefix_rendered;
    bool read_line_rendered;
    char read_path[512];
    char read_start[32];
    char read_max[32];
    char read_whole[8];
    char tool_path[512];
    bool code_param_active;
} agent_tool_visualizer;

typedef enum {
    AGENT_INKLING_PREVIEW_OPEN,
    AGENT_INKLING_PREVIEW_KEY,
    AGENT_INKLING_PREVIEW_STRING,
    AGENT_INKLING_PREVIEW_SEPARATOR,
    AGENT_INKLING_PREVIEW_DONE,
} agent_inkling_preview_state;

typedef struct {
    agent_token_renderer *renderer;
    agent_qwen_tool_parser *parser;
    agent_tool_visualizer viz;
    q36_loop_guard loop;
    agent_inkling_preview_state native_preview;
    size_t native_preview_offset;
    bool native_preview_args;
    bool native_preview_active;
    bool in_think;
    bool qwen_tool_active;
    bool qwen_tool_ignored;
    bool replay;
    char pending[16];
    size_t pending_len;
    char qwen_tool_start_tail[64];
    size_t qwen_tool_start_len;
    bool qwen_tool_in_think;
    bool qwen_tool_in_think_reported;
    bool post_think_gap;
    bool tool_preflight_error;
    char tool_preflight_error_msg[256];
    int unsteered_tool_tokens;
} agent_stream_renderer;

typedef struct {
    bool active;
    bool done;
} agent_edit_upto_forcer;

static volatile sig_atomic_t agent_sigint;
static agent_worker *agent_completion_worker;

static void worker_apply_pending_power(agent_worker *w);
static void agent_trace(agent_worker *w, const char *fmt, ...);
static void agent_trace_text(agent_worker *w, const char *label,
                             const char *text, size_t len);
static void agent_publish_system_status(agent_worker *w, const char *msg);
static int agent_web_confirm(void *privdata, const char *message,
                             char *err, size_t err_len);
static void agent_web_log(void *privdata, const char *message);
static bool agent_preflight_edit_old(agent_worker *w, const agent_tool_call *call,
                                     char *err, size_t err_len);
static int agent_worker_sync_tokens(agent_worker *w, const q36_tokens *tokens,
                                    bool publish_progress,
                                    char *err, size_t err_len);
static int agent_compact_reserve_tokens(agent_worker *w);
static void agent_format_welcome_banner(const agent_config *cfg,
                                        char *buf, size_t len);
static const char *agent_memmem(const char *hay, size_t hay_len,
                                const char *needle, size_t needle_len);

/* ============================================================================
 * Small Utilities And Command-Line Parsing
 * ============================================================================
 */

static void agent_sigint_handler(int sig) {
    (void)sig;
    agent_sigint = 1;
}

static void *xmalloc(size_t n) {
    void *p = malloc(n ? n : 1);
    if (!p) {
        perror("q36-agent: malloc");
        exit(1);
    }
    return p;
}

static char *xstrdup(const char *s) {
    if (!s) s = "";
    size_t n = strlen(s);
    char *p = xmalloc(n + 1);
    memcpy(p, s, n + 1);
    return p;
}

static bool agent_expand_home_path(const char *path, char *out, size_t out_len) {
    if (!path || !out || out_len == 0) return false;
    const char *home = getenv("HOME");
    if (path[0] != '~' || (path[1] != '/' && path[1] != '\0') ||
        !home || !home[0]) {
        return snprintf(out, out_len, "%s", path) < (int)out_len;
    }
    return snprintf(out, out_len, "%s%s", home, path + 1) < (int)out_len;
}

static char *xstrndup(const char *s, size_t n) {
    char *p = xmalloc(n + 1);
    memcpy(p, s, n);
    p[n] = '\0';
    return p;
}

static void *xrealloc(void *ptr, size_t n) {
    void *p = realloc(ptr, n ? n : 1);
    if (!p) {
        perror("q36-agent: realloc");
        exit(1);
    }
    return p;
}

static void agent_images_free(q36_vision_span *images, agent_image_file *files, size_t count) {
    for (size_t i = 0; i < count; i++) {
        q36_vision_embedding_free(&images[i].embedding);
        free(files[i].data);
    }
    free(images);
    free(files);
}

static void agent_worker_images_clear(agent_worker *w) {
    if (!w) return;
    agent_images_free(w->images,w->files,w->image_count);
    w->files = NULL;
    w->images = NULL;
    w->image_count = 0;
    w->image_cap = 0;
}

static void agent_worker_images_append(agent_worker *w,
                                       q36_vision_span *spans,
                                       agent_image_file *files, size_t count) {
    if (!count) return;
    if (w->image_count + count > w->image_cap) {
        size_t cap = w->image_cap ? w->image_cap : 4;
        while (cap < w->image_count + count) cap *= 2;
        w->images = xrealloc(w->images, cap * sizeof(w->images[0]));
        w->files = xrealloc(w->files, cap * sizeof(*w->files));
        w->image_cap = cap;
    }
    memcpy(w->images + w->image_count, spans, count * sizeof(spans[0]));
    memcpy(w->files + w->image_count, files, count * sizeof(*files));
    memset(files, 0, count * sizeof(*files));
    w->image_count += count;
    memset(spans, 0, count * sizeof(spans[0]));
}


static void write_all(int fd, const char *p, size_t n) {
    if (fd == STDOUT_FILENO) {
        linenoiseWrite(fd, p, n);
        return;
    }
    while (n) {
        ssize_t wr = write(fd, p, n);
        if (wr <= 0) {
            if (wr < 0 && errno == EINTR) continue;
            return;
        }
        p += wr;
        n -= (size_t)wr;
    }
}

typedef struct {
    char *ptr;
    size_t len;
    size_t cap;
} agent_input_buf;

static void agent_input_buf_append(agent_input_buf *b, const char *s, size_t n) {
    if (!n) return;
    if (b->len + n + 1 > b->cap) {
        size_t cap = b->cap ? b->cap * 2 : 4096;
        while (cap < b->len + n + 1) cap *= 2;
        b->ptr = xrealloc(b->ptr, cap);
        b->cap = cap;
    }
    memcpy(b->ptr + b->len, s, n);
    b->len += n;
    b->ptr[b->len] = '\0';
}

static char *agent_input_buf_take(agent_input_buf *b) {
    if (!b->ptr) return xstrdup("");
    char *p = b->ptr;
    memset(b, 0, sizeof(*b));
    return p;
}

static void agent_input_buf_free(agent_input_buf *b) {
    free(b->ptr);
    memset(b, 0, sizeof(*b));
}

static int parse_int(const char *s, const char *opt) {
    char *end = NULL;
    long v = strtol(s, &end, 10);
    if (s[0] == '\0' || *end != '\0' || v <= 0 || v > INT32_MAX) {
        fprintf(stderr, "q36-agent: invalid value for %s: %s\n", opt, s);
        exit(2);
    }
    return (int)v;
}

static int parse_nonnegative_int(const char *s, const char *opt) {
    char *end = NULL;
    long v = strtol(s, &end, 10);
    if (s[0] == '\0' || *end != '\0' || v < 0 || v > INT32_MAX) {
        fprintf(stderr, "q36-agent: invalid value for %s: %s\n", opt, s);
        exit(2);
    }
    return (int)v;
}

static bool parse_power_percent(const char *arg, int *out) {
    char *end = NULL;
    long v = strtol(arg, &end, 10);
    if (!arg[0] || *end != '\0' || v < 1 || v > 100) return false;
    *out = (int)v;
    return true;
}

static bool parse_steering_level(const char *arg, float *out) {
    char *end = NULL;
    errno = 0;
    float v = strtof(arg, &end);
    if (!arg[0] || *end || errno == ERANGE || !isfinite(v) ||
        v < -100.0f || v > 100.0f) return false;
    *out = v;
    return true;
}

static bool agent_slash_command_with_args(const char *cmd, const char *name) {
    size_t len = strlen(name);
    return !strncmp(cmd, name, len) &&
           (cmd[len] == '\0' || isspace((unsigned char)cmd[len]));
}

static bool agent_slash_command_known(const char *cmd) {
    return !strcmp(cmd, "/help") ||
           !strcmp(cmd, "/save") ||
           !strcmp(cmd, "/compact") ||
           !strcmp(cmd, "/list") ||
           !strcmp(cmd, "/quit") ||
           !strcmp(cmd, "/exit") ||
           !strcmp(cmd, "/new") ||
           agent_slash_command_with_args(cmd, "/connect") ||
           agent_slash_command_with_args(cmd, "/local") ||
           agent_slash_command_with_args(cmd, "/power") ||
           agent_slash_command_with_args(cmd, "/steer") ||
           agent_slash_command_with_args(cmd, "/loop") ||
           agent_slash_command_with_args(cmd, "/loop-escaping") ||
           agent_slash_command_with_args(cmd, "/hints") ||
           agent_slash_command_with_args(cmd, "/switch") ||
           agent_slash_command_with_args(cmd, "/del") ||
           agent_slash_command_with_args(cmd, "/strip") ||
           agent_slash_command_with_args(cmd, "/history");
}

static uint64_t parse_u64(const char *s, const char *opt) {
    char *end = NULL;
    unsigned long long v = strtoull(s, &end, 10);
    if (s[0] == '\0' || *end != '\0' || v == 0) {
        fprintf(stderr, "q36-agent: invalid value for %s: %s\n", opt, s);
        exit(2);
    }
    return (uint64_t)v;
}

static float parse_float_range(const char *s, const char *opt, float min, float max) {
    char *end = NULL;
    float v = strtof(s, &end);
    if (s[0] == '\0' || *end != '\0' || !isfinite(v) || v < min || v > max) {
        fprintf(stderr, "q36-agent: invalid value for %s: %s\n", opt, s);
        exit(2);
    }
    return v;
}

static q36_backend parse_backend(const char *s) {
    if (!strcmp(s, "metal")) return Q36_BACKEND_METAL;
    if (!strcmp(s, "vulkan")) return Q36_BACKEND_VULKAN;
    if (!strcmp(s, "cpu")) return Q36_BACKEND_CPU;
    fprintf(stderr, "q36-agent: invalid backend: %s\n", s);
    fprintf(stderr, "q36-agent: valid backends are: metal, vulkan, cpu\n");
    exit(2);
}

static q36_backend default_backend(void) {
#ifdef Q36_NO_GPU
    return Q36_BACKEND_CPU;
#elif defined(__APPLE__)
    return Q36_BACKEND_METAL;
#else
    return Q36_BACKEND_VULKAN;
#endif
}

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1.0e-9;
}

static void usage(FILE *fp, const char *topic) {
    q36_help_print(fp, Q36_HELP_AGENT, topic);
}

static const char *need_arg(int *i, int argc, char **argv, const char *opt) {
    if (*i + 1 >= argc) {
        fprintf(stderr, "q36-agent: missing value for %s\n", opt);
        exit(2);
    }
    return argv[++(*i)];
}

static agent_config parse_options(int argc, char **argv) {
    agent_config c = {
        .loop_escaping = true,
        .loop_passes = 1,
        .loop_switch_max = Q36_LOOP_SWITCH_MAX,
        .engine = {
            .model_path = Q36_DEFAULT_MODEL_PATH,
            .backend = default_backend(),
            .mtp_draft_tokens = Q36_DEFAULT_MTP_DRAFT,
            .lora_scale = 1.0f,
        },
        .gen = {
            .system = "You are a helpful coding assistant running inside q36-agent.",
            .n_predict = 100000,
            .thinking_budget = AGENT_THINKING_BUDGET_DEFAULT,
            .ctx_size = AGENT_RESIDENT_CTX,
            .think_mode = Q36_THINK_HIGH,
        },
    };

    bool steering_scale_set = false;
    bool ctx_set = false, model_set = false;
    bool cache_type_k_set = false;
    bool cache_type_v_set = false;
    bool mtp_embedded = false;
    int mtp_opportunistic = -1;
    for (int i = 1; i < argc; i++) {
        const char *arg = argv[i];
        char dist_err[256] = {0};
        int dist_parse = q36_dist_parse_cli_arg(arg, &i, argc, argv,
                &c.engine.distributed, dist_err, sizeof(dist_err));
        if (dist_parse < 0) { fprintf(stderr, "q36: %s\n", dist_err); exit(2); }
        if (dist_parse > 0) continue;
        if (!strcmp(arg, "-h") || !strcmp(arg, "--help")) {
            const char *topic = (i + 1 < argc && argv[i + 1][0] != '-') ?
                argv[i + 1] : NULL;
            usage(stdout, topic);
            q36_dist_usage(stdout);
            exit(0);
        }
        if (!strcmp(arg, "-p") || !strcmp(arg, "--prompt")) {
            c.gen.prompt = need_arg(&i, argc, argv, arg);
        } else if (!strcmp(arg, "--non-interactive")) {
            c.non_interactive = true;
        } else if (!strcmp(arg, "--no-loop-escaping")) {
            c.loop_escaping = false;
        } else if (!strcmp(arg, "--edit-upto")) {
            c.edit_upto = true;
        } else if (!strcmp(arg, "--prefix-file")) {
            if (c.gen.prefix.count) {
                fprintf(stderr, "specify --prefix-file only once\n");
                exit(2);
            }
            char err[256] = {0};
            if (q36_prompt_prefix_load(&c.gen.prefix,
                    need_arg(&i, argc, argv, arg), err, sizeof(err)) != 0) {
                fprintf(stderr, "%s\n", err);
                exit(2);
            }
        } else if (!strcmp(arg, "-sys") || !strcmp(arg, "--system")) {
            c.gen.system = need_arg(&i, argc, argv, arg);
        } else if (!strcmp(arg, "--trace")) {
            c.gen.trace_path = need_arg(&i, argc, argv, arg);
        } else if (!strcmp(arg, "-m") || !strcmp(arg, "--model")) {
            c.engine.model_path = need_arg(&i, argc, argv, arg);
            model_set = true;
        } else if (!strcmp(arg, "--api")) {
            c.api_base = need_arg(&i, argc, argv, arg);
        } else if (!strcmp(arg, "--vision")) {
            c.engine.vision_path = need_arg(&i, argc, argv, arg);
        } else if (!strcmp(arg, "--mtp")) {
            mtp_embedded = i + 1 >= argc || argv[i + 1][0] == '-';
            c.engine.mtp_path = mtp_embedded ? NULL : argv[++i];
        } else if (!strcmp(arg, "--mtp-draft")) {
            c.engine.mtp_draft_tokens = parse_int(need_arg(&i, argc, argv, arg), arg);
        } else if (!strcmp(arg, "--mtp-margin")) {
            c.engine.mtp_margin = parse_float_range(need_arg(&i, argc, argv, arg), arg, 0.0f, 1000.0f);
        } else if (!strcmp(arg, "--mtp-opportunistic")) {
            mtp_opportunistic = 1;
        } else if (!strcmp(arg, "--no-mtp-opportunistic")) {
            mtp_opportunistic = 0;
        } else if (!strcmp(arg, "-c") || !strcmp(arg, "--ctx")) {
            c.gen.ctx_size = parse_int(need_arg(&i, argc, argv, arg), arg);
            ctx_set = true;
        } else if (!strcmp(arg, "-ctk") || !strcmp(arg, "--cache-type-k")) {
            if (!q36_parse_kv_cache_type(need_arg(&i, argc, argv, arg), &c.engine.cache_type_k)) {
                fprintf(stderr, "q36-agent: invalid KV cache K type\n");
                exit(2);
            }
            cache_type_k_set = true;
        } else if (!strcmp(arg, "-ctv") || !strcmp(arg, "--cache-type-v")) {
            if (!q36_parse_kv_cache_type(need_arg(&i, argc, argv, arg), &c.engine.cache_type_v)) {
                fprintf(stderr, "q36-agent: invalid KV cache V type\n");
                exit(2);
            }
            cache_type_v_set = true;
        } else if (!strcmp(arg, "-n") || !strcmp(arg, "--tokens")) {
            c.tokens_set = true;
            c.gen.n_predict = parse_int(need_arg(&i, argc, argv, arg), arg);
        } else if (!strcmp(arg, "--thinking-budget")) {
            c.gen.thinking_budget = parse_int(need_arg(&i, argc, argv, arg), arg);
        } else if (!strcmp(arg, "--temp")) {
            c.gen.sampling.temperature = parse_float_range(need_arg(&i, argc, argv, arg), arg, 0.0f, 100.0f);
            c.gen.sampling.temperature_set = true;
        } else if (!strcmp(arg, "--top-k")) {
            c.gen.sampling.top_k = parse_nonnegative_int(need_arg(&i, argc, argv, arg), arg);
            c.gen.sampling.top_k_set = true;
        } else if (!strcmp(arg, "--top-p")) {
            c.gen.sampling.top_p = parse_float_range(need_arg(&i, argc, argv, arg), arg, 0.0f, 1.0f);
            c.gen.sampling.top_p_set = true;
        } else if (!strcmp(arg, "--min-p")) {
            c.gen.sampling.min_p = parse_float_range(need_arg(&i, argc, argv, arg), arg, 0.0f, 1.0f);
            c.gen.sampling.min_p_set = true;
        } else if (!strcmp(arg, "--presence-penalty")) {
            c.gen.sampling.presence_penalty = parse_float_range(need_arg(&i, argc, argv, arg), arg, -2.0f, 2.0f);
            c.gen.sampling.presence_penalty_set = true;
        } else if (!strcmp(arg, "--seed")) {
            c.seed_set = true;
            c.gen.seed = parse_u64(need_arg(&i, argc, argv, arg), arg);
        } else if (!strncmp(arg, "--", 2) && q36_parse_think_option(arg + 2, &c.gen.think_mode)) {
            c.gen.think_mode_set = true;
        } else if (!strcmp(arg, "--backend")) {
            c.engine.backend = parse_backend(need_arg(&i, argc, argv, arg));
        } else if (!strcmp(arg, "--vulkan")) {
            c.engine.backend = Q36_BACKEND_VULKAN;
        } else if (!strcmp(arg, "--metal")) {
            c.engine.backend = Q36_BACKEND_METAL;
        } else if (!strcmp(arg, "--cpu")) {
            c.engine.backend = Q36_BACKEND_CPU;
        } else if (!strcmp(arg, "--cuda")) {
            fprintf(stderr, "q36-agent: %s is not supported in this q36 port\n", arg);
            exit(2);
        } else if (!strcmp(arg, "-t") || !strcmp(arg, "--threads")) {
            c.engine.n_threads = parse_int(need_arg(&i, argc, argv, arg), arg);
        } else if (!strcmp(arg, "--chdir")) {
            c.chdir_path = need_arg(&i, argc, argv, arg);
        } else if (!strcmp(arg, "--ssd-streaming")) {
            c.engine.ssd_streaming = true;
        } else if (!strcmp(arg, "--ssd-streaming-cold")) {
            c.engine.ssd_streaming_cold = true;
        } else if (!strcmp(arg, "--ssd-streaming-cache-experts")) {
            uint32_t experts = 0;
            uint64_t bytes = 0;
            if (!q36_parse_streaming_cache_experts_arg(
                    need_arg(&i, argc, argv, arg), &experts, &bytes)) {
                fprintf(stderr,
                        "q36-agent: --ssd-streaming-cache-experts must be a positive count or <number>GB\n");
                exit(2);
            }
            c.engine.ssd_streaming_cache_experts = experts;
            c.engine.ssd_streaming_cache_bytes = bytes;
        } else if (!strcmp(arg, "--ssd-streaming-full-layers")) {
            c.engine.ssd_streaming = true;
            c.engine.ssd_streaming_full_layers =
                (uint32_t)parse_nonnegative_int(need_arg(&i, argc, argv, arg), arg);
            c.engine.ssd_streaming_full_layers_set = true;
        } else if (!strcmp(arg, "--ssd-streaming-preload-experts")) {
            int v = parse_int(need_arg(&i, argc, argv, arg), arg);
            if (v <= 0) {
                fprintf(stderr, "q36-agent: --ssd-streaming-preload-experts must be positive\n");
                exit(2);
            }
            c.engine.ssd_streaming_preload_experts = (uint32_t)v;
        } else if (!strcmp(arg, "--simulate-used-memory")) {
            if (!q36_parse_gib_arg(need_arg(&i, argc, argv, arg),
                                   &c.engine.simulate_used_memory_bytes)) {
                fprintf(stderr,
                        "q36-agent: --simulate-used-memory must be a positive GiB value, e.g. 64GB\n");
                exit(2);
            }
        } else if (!strcmp(arg, "--prefill-chunk")) {
            int v = parse_int(need_arg(&i, argc, argv, arg), arg);
            if (v <= 0) {
                fprintf(stderr, "q36-agent: --prefill-chunk must be positive\n");
                exit(2);
            }
            c.engine.prefill_chunk = (uint32_t)v;
        } else if (!strcmp(arg, "--power")) {
            c.engine.power_percent = parse_int(need_arg(&i, argc, argv, arg), arg);
            if (c.engine.power_percent < 1 || c.engine.power_percent > 100) {
                fprintf(stderr, "q36-agent: --power must be between 1 and 100\n");
                exit(2);
            }
        } else if (!strcmp(arg, "--warm-weights")) {
            c.engine.warm_weights = true;
        } else if (!strcmp(arg, "--loop-file")) {
            c.engine.loop_path = need_arg(&i, argc, argv, arg);
        } else if (!strcmp(arg, "--loop")) {
            if (!q36_parse_loop(need_arg(&i, argc, argv, arg), &c.loop_passes)) {
                fprintf(stderr, "q36-agent: --loop must be auto, 1, 2 or 3\n");
                exit(2);
            }
        } else if (!strcmp(arg, "--loop-switch-max")) {
            c.loop_switch_max = parse_int(need_arg(&i, argc, argv, arg), arg);
        } else if (!strcmp(arg, "--lora")) {
            c.engine.lora_path = need_arg(&i, argc, argv, arg);
        } else if (!strcmp(arg, "--lora-scale")) {
            c.engine.lora_scale = parse_float_range(need_arg(&i, argc, argv, arg), arg, -100.0f, 100.0f);
        } else if (!strcmp(arg, "--dir-steering-file")) {
            c.engine.directional_steering_file = need_arg(&i, argc, argv, arg);
        } else if (!strcmp(arg, "--dir-steering-ffn")) {
            c.engine.directional_steering_ffn = parse_float_range(need_arg(&i, argc, argv, arg), arg, -100.0f, 100.0f);
            steering_scale_set = true;
        } else if (!strcmp(arg, "--dir-steering-attn")) {
            c.engine.directional_steering_attn = parse_float_range(need_arg(&i, argc, argv, arg), arg, -100.0f, 100.0f);
            steering_scale_set = true;
        } else {
            fprintf(stderr, "q36-agent: unknown option: %s\n", arg);
            usage(stderr, NULL);
            exit(2);
        }
    }

    if (c.api_base && (!model_set || !*c.api_base || !*c.engine.model_path || mtp_embedded)) {
        fprintf(stderr, "q36-agent: --api BASE_URL requires --model MODEL_ID and excludes embedded --mtp\n");
        exit(2);
    }
    if (mtp_embedded) c.engine.mtp_path = c.engine.model_path;
    c.gen.mtp_opportunistic = mtp_opportunistic < 0 ?
        c.engine.mtp_path && c.engine.mtp_draft_tokens > 1 : mtp_opportunistic;
    if (c.gen.mtp_opportunistic && (!c.engine.mtp_path || c.engine.mtp_draft_tokens <= 1)) {
        fprintf(stderr, "q36-agent: --mtp-opportunistic requires --mtp [FILE] and --mtp-draft > 1\n");
        exit(2);
    }
    if (c.engine.directional_steering_file && !steering_scale_set)
        c.engine.directional_steering_ffn = 1.0f;
    if (!ctx_set) {
        c.gen.ctx_size = c.engine.ssd_streaming ?
            AGENT_STREAMING_CTX : AGENT_RESIDENT_CTX;
    }
    if (c.gen.ctx_size > Q36_CONTEXT_MAX) {
        fprintf(stderr, "q36-agent: --ctx must not exceed %d\n", Q36_CONTEXT_MAX);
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

static void log_context_memory(q36_engine *engine, q36_backend backend,
                               int ctx_size, uint32_t prefill_chunk) {
    q36_context_memory m = q36_engine_context_memory(engine, ctx_size, prefill_chunk);
    const uint64_t kv_bytes = m.raw_bytes + m.compressed_bytes;
    const bool color = q36_log_is_tty(stderr);
    const char *green = color ? "\x1b[32m" : "";
    const char *bright_green = color ? "\x1b[1;32m" : "";
    const char *reset = color ? "\x1b[0m" : "";
    fprintf(stderr,
            "%sq36: memory: KV %.2f GiB (raw %.2f + compressed %.2f) "
            "+ buffers %.2f GiB = %s%.2f GiB context%s\n",
            green,
            (double)kv_bytes / 1073741824.0,
            (double)m.raw_bytes / 1073741824.0,
            (double)m.compressed_bytes / 1073741824.0,
            (double)m.scratch_bytes / 1073741824.0,
            bright_green,
            (double)m.total_bytes / 1073741824.0,
            reset);
    fprintf(stderr,
            "%sq36: memory detail: ctx=%d prefill_cap=%u raw_kv_rows=%u "
            "compressed_kv_rows=%u backend=%s%s\n",
            green,
            ctx_size,
            m.prefill_cap,
            m.raw_cap,
            m.comp_cap,
            q36_backend_name(backend),
            reset);
}

static void agent_resolve_thinking_config(agent_config *cfg, bool qwen38) {
    if (qwen38 && !cfg->gen.think_mode_set)
        cfg->gen.think_mode = q36_qwen38_mode_for_budget(cfg->gen.thinking_budget);
}

static q36_think_mode agent_next_think_mode(q36_think_mode mode, agent_think_profile profile) {
    if (profile == AGENT_THINK_TOGGLE)
        return mode == Q36_THINK_NONE ? Q36_THINK_HIGH : Q36_THINK_NONE;
    if (profile == AGENT_THINK_NEMOCHONK) {
        if (mode == Q36_THINK_LOW) return Q36_THINK_HIGH;
        if (mode == Q36_THINK_HIGH) return Q36_THINK_NATIVE_MAX;
        return Q36_THINK_LOW;
    }
    switch (mode) {
    case Q36_THINK_NONE: return profile == AGENT_THINK_INKLING ? Q36_THINK_MINIMAL : Q36_THINK_LOW;
    case Q36_THINK_XHIGH: return profile == AGENT_THINK_FOUR_LEVELS ? Q36_THINK_LOW : Q36_THINK_NONE;
    case Q36_THINK_LOW: return profile == AGENT_THINK_QWEN4 ? Q36_THINK_HIGH : Q36_THINK_MEDIUM;
    case Q36_THINK_MEDIUM: return Q36_THINK_HIGH;
    case Q36_THINK_HIGH: return Q36_THINK_XHIGH;
    default: return Q36_THINK_LOW;
    }
}

static q36_think_mode effective_think_mode(const agent_config *cfg) {
    return q36_think_mode_for_context(cfg->gen.think_mode, cfg->gen.ctx_size);
}

static q36_think_mode enabled_think_mode(const agent_config *cfg) {
    q36_think_mode mode = cfg->gen.think_mode;
    if (mode == Q36_THINK_NONE) mode = Q36_THINK_HIGH;
    return q36_think_mode_for_context(mode, cfg->gen.ctx_size);
}

static q36_think_mode agent_worker_think_mode(const agent_worker *w) {
    return w->thinking_enabled ? enabled_think_mode(w->cfg) : Q36_THINK_NONE;
}

static void agent_cycle_think_mode(agent_worker *w) {
    q36_think_mode mode = agent_next_think_mode(agent_worker_think_mode(w), w->status.think_profile);
    w->cfg->gen.think_mode = mode;
    w->cfg->gen.think_mode_set = true;
    w->thinking_enabled = mode != Q36_THINK_NONE;
    w->status.think_mode = mode;
}

static char *agent_chat_control_text(const char *text, bool *thinking) {
    static const char think_off[] = "<|think_off|>";
    static const char think_on[] = "<|think_on|>";
    const char *remove = NULL;
    size_t remove_len = 0;

    text = text ? text : "";
    if (strstr(text, think_off)) {
        if (thinking) *thinking = false;
        remove = think_off;
        remove_len = sizeof(think_off) - 1;
    } else if (strstr(text, think_on)) {
        if (thinking) *thinking = true;
        remove = think_on;
        remove_len = sizeof(think_on) - 1;
    }

    size_t len = strlen(text);
    char *out = xmalloc(len + 1);
    size_t used = 0;
    while (remove) {
        const char *p = strstr(text, remove);
        if (!p) break;
        size_t n = (size_t)(p - text);
        memcpy(out + used, text, n);
        used += n;
        text = p + remove_len;
    }
    strcpy(out + used, text);
    used += strlen(text);

    char *start = out;
    char *end = out + used;
    while (start < end && isspace((unsigned char)*start)) start++;
    while (end > start && isspace((unsigned char)end[-1])) end--;
    char *trimmed = xstrndup(start, (size_t)(end - start));
    free(out);
    return trimmed;
}

static bool agent_initial_thinking_enabled(const agent_config *cfg) {
    bool thinking = q36_think_mode_enabled(effective_think_mode(cfg));
    q36_chat_apply_thinking_control(cfg->gen.system, &thinking);
    return thinking;
}

static bool agent_ascii_contains_ci(const char *s, const char *needle) {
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

static bool agent_tool_response_is_error(const char *content) {
    char head[121];
    content = content ? content : "";
    size_t len = strlen(content);
    size_t head_len = len < sizeof(head) - 1 ? len : sizeof(head) - 1;
    for (size_t i = 0; i < head_len; i++)
        head[i] = (char)tolower((unsigned char)content[i]);
    head[head_len] = '\0';

    bool code = agent_ascii_contains_ci(content, "throw new ") ||
                agent_ascii_contains_ci(content, "throw error") ||
                agent_ascii_contains_ci(content, "console.error") ||
                agent_ascii_contains_ci(content, "logger.error") ||
                agent_ascii_contains_ci(content, "logging.error") ||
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

/* ============================================================================
 * System Prompt Rendering And Worker Output Queues
 * ============================================================================
 */

#define AGENT_CHATLOG_INSTRUCTION \
    "Use grep -nF or tail on \"$Q36_CHAT_LOG\" in bash to recall earlier turns after compaction. " \
    "Lines include the turn number and <user>, <agent>, <tool> or <event>. Tool output is omitted.\n"

#define AGENT_TOOL_CONTRACTS \
    "Read output is limited to 128 KiB. Use more to continue, including within an oversized line; " \
    "whole=true fails rather than returning an excerpt. raw=true omits line numbers but still reports truncation.\n" \
    "Search mode is literal (default) or regex (POSIX extended). Defaults: path=., case_sensitive=true, context=0, max_results=50. " \
    "context is 0-5, max_results is 1-500. The search skips .git and nested symlinks, and reports incomplete coverage.\n" \
    "bash timeout_sec defaults to 3600; refresh_sec defaults to 60 and waits up to that many seconds. " \
    "bash_status returns immediately unless refresh_sec is given. Jobs keep running and timeouts remain active between calls.\n" \
    "Write and edit replace complete files atomically, follow existing symlink targets, and reject hard-linked files.\n\n"

static const char agent_tools_prompt_intro[] =
    "You are a coding agent running in a local workspace. Use tools for local file and system work. "
    "Avoid printing large file contents or large code blocks as answers; create or edit files with tools, "
    "then summarize results briefly.\n\n"
    "# Tools\n\n"
    "You have access to the following functions. If you choose to call a function ONLY reply "
    "in the following format with NO suffix:\n\n"
    "<think>\n"
    "Brief explanation of tool call\n"
    "</think>\n"
    "<tool_call>\n"
    "<function=example_function_name>\n"
    "<parameter=example_parameter_name>\n"
    "value\n"
    "</parameter>\n"
    "</function>\n"
    "</tool_call>\n\n"
    "<IMPORTANT>\n"
    "Reminder:\n"
    "- You can use the <think></think> block to plan your next tool call OR to synthesize data "
    "and formulate your final response to the user.\n"
    "- ALL explanation and reasoning MUST be placed strictly inside the <think></think> block.\n"
    "- Function calls MUST use an inner <function=...></function> block nested within "
    "<tool_call></tool_call> XML tags. Required parameters MUST be specified.\n"
    "- If you choose to call a tool, you MUST output the <tool_call> block IMMEDIATELY after "
    "thinking, with NO conversational text before it.\n"
    "- The <tool_call> and <function> tags MUST be at the very beginning of a new line, with "
    "NO spaces or indentation before them.\n"
    "- To call multiple functions, output a separate, completely closed "
    "<tool_call></tool_call> block for EACH function. Do NOT nest <tool_call> blocks.\n"
    "- If you have all necessary data, provide your final answer directly to the user without "
    "any tool call.\n"
    "</IMPORTANT>\n\n"
    "Read defaults to a bounded chunk: path alone returns the first 500 lines, not the whole file. "
    "If read says more lines are available, call more with count=<lines> to read the next chunk; "
    "more defaults to the next 500 lines. "
    "Use more for exact continuation; a byte-limited chunk can end within a line. "
    "If the user explicitly asks you to read a complete file into context, call read with whole=true. "
    "A whole-file read may fail if the result would not fit the current context; then explain that and use chunks.\n\n"
    AGENT_TOOL_CONTRACTS
    AGENT_CHATLOG_INSTRUCTION;

static const char agent_tools_prompt_edit_exact[] =
    "## Editing files\n\n"
    "Use edit with path, old, and new for changes. Always put the edited file path first. "
    "The old text must match exactly once in the current file; otherwise edit fails for safety. "
    "Read enough of the file to provide the exact old text being replaced.\n"
    "To insert text, use edit with old set to an exact unique anchor and new set to that anchor plus the added text.\n"
    "Use read raw=true only when you need plain file text without line numbers.\n\n";

static const char agent_tools_prompt_edit_upto[] =
    "## Editing files\n\n"
    "Use write for new files or deliberate whole-file replacement. Use edit with path, old, and new for changes. "
    "For edit, always put the edited file path as the first parameter. "
    "The old text must match exactly once in the current file; otherwise edit fails for safety.\n"
    "For large replacements, prefer anchored old text: write the first lines, then [upto], then the final lines. "
    "The tool replaces everything from the head through the tail. If the head or tail is ambiguous, the edit fails.\n"
    "After [upto], always write unique final lines before closing old; never close old immediately after [upto].\n"
    "Do not use a generic tail anchor like:\n"
    "- BigNum bignum_add(BigNum *a, BigNum *b) {\n"
    "- [upto]\n"
    "- }\n"
    "because the closing brace may match many functions. Instead include final lines that are unique near that function, "
    "for example its last calculation and return line before the brace.\n"
    "Example anchored edit:\n"
    "<tool_call>\n"
    "<function=edit>\n"
    "<parameter=path>\n/tmp/example.c\n</parameter>\n"
    "<parameter=old>\nstatic int parse(void) {\n"
    "    int ok = 0;\n"
    "[upto]\n"
    "    return ok;\n"
    "}\n</parameter>\n"
    "<parameter=new>\nstatic int parse(void) {\n"
    "    return parse_impl();\n"
    "}\n</parameter>\n"
    "</function>\n"
    "</tool_call>\n"
    "To insert text, use edit with old set to an exact unique anchor and new set to that anchor plus the added text.\n"
    "Use read raw=true only when you need plain file text without line numbers.\n\n";

static const char agent_tools_prompt_after_edit[] =
    "For long-running bash commands, pass refresh_sec. If a bash job is still running, use "
    "bash_status to check it early or bash_stop to terminate it.\n\n"
    "Run sudo normally when needed. In interactive mode, terminal password requests open a private "
    "password prompt for the user. Never ask for passwords in chat or put them in tool arguments.\n\n"
    "Use google_search to find web pages. Use visit_page to read a known URL with a visible browser. "
    "The first web call may ask the user for permission to start a visible browser.\n\n"
    "<tools>\n"
    "{\n"
    "  \"type\": \"function\",\n"
    "  \"function\": {\n"
    "    \"name\": \"google_search\",\n"
    "    \"description\": \"Search Google in a visible browser and return compact Markdown links.\",\n"
    "    \"parameters\": {\n"
    "      \"type\": \"object\",\n"
    "      \"properties\": {\n"
    "        \"query\": {\"type\": \"string\"}\n"
    "      },\n"
    "      \"required\": [\"query\"]\n"
    "    }\n"
    "  }\n"
    "}\n\n"
    "{\n"
    "  \"type\": \"function\",\n"
    "  \"function\": {\n"
    "    \"name\": \"visit_page\",\n"
    "    \"description\": \"Open a URL in a visible browser and return rendered page Markdown.\",\n"
    "    \"parameters\": {\n"
    "      \"type\": \"object\",\n"
    "      \"properties\": {\n"
    "        \"url\": {\"type\": \"string\"}\n"
    "      },\n"
    "      \"required\": [\"url\"]\n"
    "    }\n"
    "  }\n"
    "}\n\n"
    "{\n"
    "  \"type\": \"function\",\n"
    "  \"function\": {\n"
    "    \"name\": \"bash\",\n"
    "    \"description\": \"Run a shell command.\",\n"
    "    \"parameters\": {\n"
    "      \"type\": \"object\",\n"
    "      \"properties\": {\n"
    "        \"command\": {\"type\": \"string\"},\n"
    "        \"timeout_sec\": {\"type\": \"integer\"},\n"
    "        \"refresh_sec\": {\"type\": \"integer\"}\n"
    "      },\n"
    "      \"required\": [\"command\"]\n"
    "    }\n"
    "  }\n"
    "}\n\n"
    "{\n"
    "  \"type\": \"function\",\n"
    "  \"function\": {\n"
    "    \"name\": \"bash_status\",\n"
    "    \"description\": \"Report current status and recent output for a bash job.\",\n"
    "    \"parameters\": {\n"
    "      \"type\": \"object\",\n"
    "      \"properties\": {\n"
    "        \"job\": {\"type\": \"integer\"},\n"
    "        \"pid\": {\"type\": \"integer\"},\n"
    "        \"refresh_sec\": {\"type\": \"integer\"}\n"
    "      },\n"
    "      \"required\": [\"job\"]\n"
    "    }\n"
    "  }\n"
    "}\n\n"
    "{\n"
    "  \"type\": \"function\",\n"
    "  \"function\": {\n"
    "    \"name\": \"bash_stop\",\n"
    "    \"description\": \"Terminate a running bash job and report its final output.\",\n"
    "    \"parameters\": {\n"
    "      \"type\": \"object\",\n"
    "      \"properties\": {\n"
    "        \"job\": {\"type\": \"integer\"},\n"
    "        \"pid\": {\"type\": \"integer\"},\n"
    "        \"refresh_sec\": {\"type\": \"integer\"}\n"
    "      },\n"
    "      \"required\": [\"job\"]\n"
    "    }\n"
    "  }\n"
    "}\n\n"
    "{\n"
    "  \"type\": \"function\",\n"
    "  \"function\": {\n"
    "    \"name\": \"read\",\n"
    "    \"description\": \"Read a text file or a range of lines.\",\n"
    "    \"parameters\": {\n"
    "      \"type\": \"object\",\n"
    "      \"properties\": {\n"
    "        \"path\": {\"type\": \"string\"},\n"
    "        \"start_line\": {\"type\": \"integer\"},\n"
    "        \"max_lines\": {\"type\": \"integer\"},\n"
    "        \"whole\": {\"type\": \"boolean\"},\n"
    "        \"raw\": {\"type\": \"boolean\"}\n"
    "      },\n"
    "      \"required\": [\"path\"]\n"
    "    }\n"
    "  }\n"
    "}\n\n"
    "{\n"
    "  \"type\": \"function\",\n"
    "  \"function\": {\n"
    "    \"name\": \"more\",\n"
    "    \"description\": \"Continue the previous read-like output.\",\n"
    "    \"parameters\": {\n"
    "      \"type\": \"object\",\n"
    "      \"properties\": {\n"
    "        \"count\": {\"type\": \"number\"}\n"
    "      }\n"
    "    }\n"
    "  }\n"
    "}\n\n"
    "{\n"
    "  \"type\": \"function\",\n"
    "  \"function\": {\n"
    "    \"name\": \"write\",\n"
    "    \"description\": \"Create or overwrite a text file.\",\n"
    "    \"parameters\": {\n"
    "      \"type\": \"object\",\n"
    "      \"properties\": {\n"
    "        \"path\": {\"type\": \"string\"},\n"
    "        \"final_newline\": {\"type\": \"boolean\", \"description\": \"If true, append a newline if missing.\"},\n"
    "        \"content\": {\"type\": \"string\"}\n"
    "      },\n"
    "      \"required\": [\"path\", \"content\"]\n"
    "    }\n"
    "  }\n"
    "}\n\n"
    "{\n"
    "  \"type\": \"function\",\n"
    "  \"function\": {\n"
    "    \"name\": \"edit\",\n"
    "    \"description\": \"Replace exactly one old text match.\",\n"
    "    \"parameters\": {\n"
    "      \"type\": \"object\",\n"
    "      \"properties\": {\n"
    "        \"path\": {\"type\": \"string\"},\n"
    "        \"old\": {\"type\": \"string\"},\n"
    "        \"new\": {\"type\": \"string\"}\n"
    "      },\n"
    "      \"required\": [\"path\", \"old\", \"new\"]\n"
    "    }\n"
    "  }\n"
    "}\n\n"
    "{\n"
    "  \"type\": \"function\",\n"
    "  \"function\": {\n"
    "    \"name\": \"search\",\n"
    "    \"description\": \"Search files and return compact edit-friendly matches.\",\n"
    "    \"parameters\": {\n"
    "      \"type\": \"object\",\n"
    "      \"properties\": {\n"
    "        \"query\": {\"type\": \"string\"},\n"
    "        \"path\": {\"type\": \"string\"},\n"
    "        \"mode\": {\"type\": \"string\", \"enum\": [\"literal\", \"regex\"]},\n"
    "        \"glob\": {\"type\": \"string\"},\n"
    "        \"context\": {\"type\": \"integer\"},\n"
    "        \"max_results\": {\"type\": \"integer\"},\n"
    "        \"case_sensitive\": {\"type\": \"boolean\"}\n"
    "      },\n"
    "      \"required\": [\"query\"]\n"
    "    }\n"
    "  }\n"
    "}\n\n"
    "{\n"
    "  \"type\": \"function\",\n"
    "  \"function\": {\n"
    "    \"name\": \"list\",\n"
    "    \"description\": \"List one directory compactly.\",\n"
    "    \"parameters\": {\n"
    "      \"type\": \"object\",\n"
    "      \"properties\": {\n"
    "        \"path\": {\"type\": \"string\"}\n"
    "      },\n"
    "      \"required\": [\"path\"]\n"
    "    }\n"
    "  }\n"
    "}\n"
    "</tools>\n\n"
    "# Rules\n\n"
    "- Always use the exact Qwen3.6 tool-call syntax above.\n"
    "- This system runs on local inference of a few hundred tokens/s of prefill, "
    "and a few tens of tokens/s decoding speed. Use read/search to get the exact "
    "text you need, then use edit instead of rewriting whole files.\n"
    "- Write code that is reliable and works well; always have a mental model of "
    "what is going on in complex parts of the code.\n"
    "- Work in a way that preserves the current system configuration integrity, "
    "unless explicitly asked otherwise by the user.\n";

static const char agent_tools_prompt_vision[] =
    "{\n"
    "  \"type\": \"function\",\n"
    "  \"function\": {\n"
    "    \"name\": \"view_image\",\n"
    "    \"description\": \"Open a local PNG or JPEG as a visual observation.\",\n"
    "    \"parameters\": {\n"
    "      \"type\": \"object\",\n"
    "      \"properties\": {\n"
    "        \"path\": {\"type\": \"string\"}\n"
    "      },\n"
    "      \"required\": [\"path\"]\n"
    "    }\n"
    "  }\n"
    "}\n\n";

static const char agent_vision_unavailable[] =
    "The view_image tool is unavailable in this run because vision is disabled.";

static char *agent_build_tools_prompt(bool edit_upto, bool vision) {
    const char *edit = edit_upto ? agent_tools_prompt_edit_upto : agent_tools_prompt_edit_exact;
    const char *tail = strstr(agent_tools_prompt_after_edit, "</tools>");
    size_t a = strlen(agent_tools_prompt_intro), b = strlen(edit);
    size_t c = (size_t)(tail - agent_tools_prompt_after_edit);
    size_t d = vision ? strlen(agent_tools_prompt_vision) : 0;
    char *out = xmalloc(a + b + c + d + strlen(tail) + 1);
    memcpy(out, agent_tools_prompt_intro, a);
    memcpy(out + a, edit, b);
    memcpy(out + a + b, agent_tools_prompt_after_edit, c);
    if (vision) memcpy(out + a + b + c, agent_tools_prompt_vision, d);
    strcpy(out + a + b + c + d, tail);
    return out;
}

static char *agent_build_system_prompt(const char *extra, bool *thinking,
                                       bool edit_upto, bool vision) {
    char *tools = agent_build_tools_prompt(edit_upto, vision);
    char *plain = agent_chat_control_text(extra, thinking);
    if (!plain[0]) {
        free(plain);
        return tools;
    }

    size_t a = strlen(tools);
    size_t b = strlen(plain);
    char *out = xmalloc(a + b + 3);
    memcpy(out, tools, a);
    memcpy(out + a, "\n\n", 2);
    memcpy(out + a + 2, plain, b + 1);
    free(tools);
    free(plain);
    return out;
}

static const char agent_qwen_tool_syntax_reminder[] =
    "Qwen3.6 tool syntax reminder:\n"
    "<tool_call>\n"
    "<function=$TOOL_NAME>\n"
    "<parameter=$PARAMETER_NAME>\n"
    "$PARAMETER_VALUE\n"
    "</parameter>\n"
    "</function>\n"
    "</tool_call>\n";

static const char agent_hints_prompt[] =
    "The user enabled programming hints. Occasionally explain a useful concept "
    "behind the current work: a design choice, failure mechanism, trade-off, "
    "or way to verify correctness. Base each hint on code or results you have "
    "actually examined. Write one or two sentences as a normal Markdown "
    "blockquote starting with > **Hint:**. Hints are prose, not tool calls. "
    "Put them after the relevant discovery, including between tool calls. "
    "Prefer no hint to routine narration, repetition, or generic advice. "
    "Do not invent personal experience or a learner profile. Keep working "
    "without waiting for an answer. Later system notes may enable or disable "
    "hints; follow the latest setting.\n";

static bool agent_parse_on_off(const char *arg, bool *enabled) {
    if (!strcmp(arg, "on")) *enabled = true;
    else if (!strcmp(arg, "off")) *enabled = false;
    else return false;
    return true;
}

/* The full instructions are sent once per live context, not on each enable. */
static const char *agent_hints_note(agent_hints *h) {
    const char *note;
    if (h->enabled && !h->instructed) {
        note = agent_hints_prompt;
        h->instructed = true;
    } else if (h->applied != AGENT_HINTS_UNSET &&
               h->applied != (h->enabled ? AGENT_HINTS_ON : AGENT_HINTS_OFF)) {
        note = h->enabled ?
            "The user enabled programming hints. Produce them from now on.\n" :
            "Programming hints are disabled. Do not produce teaching asides; "
            "continue the task normally.\n";
    } else {
        return NULL;
    }
    h->applied = h->enabled ? AGENT_HINTS_ON : AGENT_HINTS_OFF;
    return note;
}

static void agent_hints_compacted(agent_hints *h) {
    /* The retained tail may still contain an old on/off note. */
    if (h->applied != AGENT_HINTS_UNSET) h->applied = AGENT_HINTS_UNKNOWN;
    h->instructed = false;
}

static void agent_worker_append_hints_context(agent_worker *w) {
    pthread_mutex_lock(&w->mu);
    const char *note = agent_hints_note(&w->hints);
    pthread_mutex_unlock(&w->mu);
    if (!note) return;
    q36_chat_append_message(w->engine, &w->transcript, "system", note);
    agent_trace_text(w, "hints-context", note, strlen(note));
    pthread_mutex_lock(&w->mu);
    w->session_dirty = true;
    pthread_mutex_unlock(&w->mu);
}

static void agent_append_system_prompt(q36_engine *engine, q36_tokens *tokens,
                                       const char *extra, bool *thinking,
                                       bool edit_upto) {
    if (q36_engine_is_muse(engine)) {
        char *tools=agent_build_tools_prompt(edit_upto,q36_engine_has_vision(engine));
        char *schemas=strstr(tools,"<tools>");
        buf list=native_tool_list(schemas ? schemas+strlen("<tools>") : NULL,true), sys={0};
        if (schemas) *schemas=0;
        buf_puts(&sys,"You are a coding agent in a local workspace. Use the declared tools for file and system work.\n\n");
        const char *instructions=strstr(tools,"Read defaults to a bounded chunk:");
        if (instructions) buf_puts(&sys,instructions);
        char *plain=agent_chat_control_text(extra,thinking);
        if (*plain) buf_printf(&sys,"%s\n\n",plain);
        if (list.len) muse_tool_prompt(&sys,list.ptr);
        q36_chat_append_message(engine,tokens,"system",sys.ptr);
        buf_free(&list);
        buf_free(&sys);
        free(plain);
        free(tools);
        return;
    }
    if (q36_engine_is_nemochonk(engine)) {
        char *tools=agent_build_tools_prompt(edit_upto,q36_engine_has_vision(engine));
        char *schemas=strstr(tools,"<tools>");
        if (schemas) *schemas=0;
        char *extra_text=agent_chat_control_text(extra,thinking);
        buf sys={0};
        buf_puts(&sys,"You are a coding agent in a local workspace. Use the declared tools for file and system work.");
        const char *instructions=strstr(tools,"Read defaults to a bounded chunk:");
        if (instructions) buf_printf(&sys,"\n\n%s",instructions);
        if (*extra_text) buf_printf(&sys,"\n\n%s",extra_text);
        q36_chat_append_message(engine,tokens,"system",sys.ptr);
        buf_free(&sys);
        free(extra_text);
        free(tools);
        return;
    }
    if (q36_engine_is_inkling(engine)) {
        char *tools = agent_build_tools_prompt(edit_upto, q36_engine_has_vision(engine));
        char *schemas = strstr(tools, "<tools>");
        if (schemas) {
            inkling_append_tools(engine, tokens, schemas + strlen("<tools>"));
            *schemas = '\0';
        }
        char *instructions = strstr(tools, "Read defaults to a bounded chunk:");
        q36_chat_append_message(engine, tokens, "system",
            "You are a coding agent in a local workspace. Use the declared tools for file and system work.");
        if (instructions) q36_chat_append_message(engine, tokens, "system", instructions);
        char *plain = agent_chat_control_text(extra, thinking);
        if (*plain) q36_chat_append_message(engine, tokens, "system", plain);
        free(plain);
        free(tools);
        return;
    }
    /* The built-in prompt is trusted Q36 control text.  User supplied system
     * text remains ordinary chat content. */
    char *prompt = agent_build_system_prompt(extra, thinking, edit_upto,
                                             q36_engine_has_vision(engine));
    q36_chat_append_message(engine, tokens, "system", prompt);
    free(prompt);
    /* Only the built-in example contains trusted control tokens. */
    if (q36_engine_is_qwen4(engine))
        q36_tokenize_rendered_chat(engine,
            "<|im_start|>system\nPerform requested actions with tools before reporting success. "
            "Check the tool result first. For example, to write a file ending in a newline, use\n"
            "<tool_call>\n<function=write>\n<parameter=path>\nexample.txt\n</parameter>\n"
            "<parameter=final_newline>\ntrue\n</parameter>\n"
            "<parameter=content>\nHello\n</parameter>\n</function>\n</tool_call><|im_end|>\n", tokens);
}

static void agent_worker_note_system_prompt_seen(agent_worker *w) {
    w->refresh_tools = false;
    w->input_rejected = false;
}

static int agent_special_token_id(q36_engine *engine, const char *rendered) {
    q36_tokens t = {0};
    q36_tokenize_rendered_chat(engine, rendered, &t);
    int id = t.len == 1 ? t.v[0] : -1;
    q36_tokens_free(&t);
    return id;
}

static void agent_nano_tools(agent_worker *w,q36_tokens *out) {
    char *tools=agent_build_tools_prompt(w->cfg->edit_upto,q36_engine_has_vision(w->engine));
    char *schemas=strstr(tools,"<tools>");
    if (schemas) nano_append_tools(w->engine,out,schemas+strlen("<tools>"));
    free(tools);
}

/* Nano declares tools once, before settings. Switching a text session to
 * vision therefore changes the prefix and all following image positions. */
static void agent_nano_refresh_tools(agent_worker *w) {
    q36_tokens *t=&w->transcript, next={0};
    int open=agent_special_token_id(w->engine,"[AVAILABLE_TOOLS]");
    int close=agent_special_token_id(w->engine,"[/AVAILABLE_TOOLS]");
    int start=0,end;
    while (start<t->len && t->v[start]!=open) start++;
    for (end=start;end<t->len && t->v[end]!=close;end++);
    if (end==t->len) return;
    for (int i=0;i<start;i++) q36_tokens_push(&next,t->v[i]);
    agent_nano_tools(w,&next);
    int shift=next.len-end-1;
    for (int i=end+1;i<t->len;i++) q36_tokens_push(&next,t->v[i]);
    for (size_t i=0;i<w->image_count;i++)
        if (w->images[i].token_start>(unsigned)end) w->images[i].token_start+=shift;
    q36_tokens_free(t);
    *t=next;
}

/* A tool update extends the restored KV prefix. Replacing the leading system
 * prompt would require prefilling the entire saved conversation again. */
static void agent_worker_refresh_tools(agent_worker *w) {
    bool vision = q36_engine_has_vision(w->engine);
    if (q36_engine_is_nemochonk(w->engine)) {
        agent_nano_refresh_tools(w);
    } else if (q36_engine_is_muse(w->engine)) {
        agent_append_system_prompt(w->engine,&w->transcript,w->cfg->gen.system,
                                   &w->thinking_enabled,w->cfg->edit_upto);
    } else if (q36_engine_is_inkling(w->engine)) {
        char *tools = agent_build_tools_prompt(w->cfg->edit_upto, vision);
        inkling_append_tools(w->engine, &w->transcript,
                             strstr(tools, "<tools>") + strlen("<tools>"));
        free(tools);
    } else if (vision) {
        buf note = {0};
        buf_puts(&note, "Vision is enabled. To inspect a local image, call view_image "
                        "with the file path in the path parameter. This tool is available "
                        "in addition to the tools already declared.\n\n<tools>\n");
        buf_puts(&note, agent_tools_prompt_vision);
        buf_puts(&note, "</tools>");
        q36_chat_append_message(w->engine, &w->transcript, "system", note.ptr);
        buf_free(&note);
    } else {
        q36_chat_append_message(w->engine, &w->transcript, "system", agent_vision_unavailable);
    }
    agent_worker_note_system_prompt_seen(w);
}

static void agent_local_time(time_t t, char *out, size_t cap) {
    struct tm tm;
    if (!localtime_r(&t, &tm) || !strftime(out, cap, "%Y-%m-%d %H:%M:%S %Z", &tm))
        snprintf(out, cap, "%lld", (long long)t);
}

/* Nano's clock is a system message. It must precede the tool list and the
 * one settings block, including after a compaction or a warm cache hit. */
static void agent_session_context(agent_worker *w, q36_tokens *out) {
    /* A changing timestamp changes Qwen4's summaries even in greedy mode. */
    const char *msg = "Use bash to check local time when it matters. Run `date` for the current "
                      "local time, or `echo \"$Q36_SESSION_START\"` for the local date and time at "
                      "session start.";
    char context[256];
    if (!q36_engine_is_qwen4(w->engine)) {
        char when[128];
        agent_local_time(w->session_created_at ? (time_t)w->session_created_at : time(NULL), when, sizeof(when));
        snprintf(context, sizeof(context),
                 "Current local date and time at session start: %s. "
                 "Use this only when date or time matters.", when);
        msg = context;
    }
    q36_chat_append_message(w->engine, out, "system", msg);
    if (out == &w->transcript) agent_trace_text(w, "datetime-context", msg, strlen(msg));
    if (q36_engine_is_nemochonk(w->engine)) {
        agent_nano_tools(w,out);
        q36_prompt_prefix_append(w->engine, out, &w->cfg->gen.prefix);
    }
}

static void agent_worker_maybe_append_datetime_context(agent_worker *w) {
    if (w->datetime_context_injected) return;
    if (!w->session_created_at) w->session_created_at = (uint64_t)time(NULL);
    agent_session_context(w, &w->transcript);
    w->datetime_context_injected = true;
}

/* Wake the UI thread after changing worker-visible state.  The byte in
 * wake_fd is level-triggered with wake_pending so bursts of sampled tokens do
 * not flood the pipe. */
static void agent_wake_locked(agent_worker *w) {
    if (w->wake_pending) return;
    w->wake_pending = true;
    char c = 'x';
    ssize_t wr = write(w->wake_fd[1], &c, 1);
    (void)wr;
}

/* Queue rendered output for the UI thread.  The worker never writes directly
 * to the terminal, which keeps linenoise redraws serialized in one place. */
static void agent_publish(agent_worker *w, const char *s, size_t n) {
    if (!n) return;
    pthread_mutex_lock(&w->mu);
    if (w->out_len + n + 1 > w->out_cap) {
        size_t cap = w->out_cap ? w->out_cap * 2 : 4096;
        while (cap < w->out_len + n + 1) cap *= 2;
        char *p = realloc(w->out, cap);
        if (!p) {
            pthread_mutex_unlock(&w->mu);
            return;
        }
        w->out = p;
        w->out_cap = cap;
    }
    memcpy(w->out + w->out_len, s, n);
    w->out_len += n;
    w->out[w->out_len] = '\0';
    agent_wake_locked(w);
    pthread_mutex_unlock(&w->mu);
}

static void agent_publishf(agent_worker *w, const char *fmt, ...) {
    char stack[1024];
    va_list ap;
    va_start(ap, fmt);
    int n = vsnprintf(stack, sizeof(stack), fmt, ap);
    va_end(ap);
    if (n <= 0) return;
    if ((size_t)n < sizeof(stack)) {
        agent_publish(w, stack, (size_t)n);
        return;
    }

    char *heap = xmalloc((size_t)n + 1);
    va_start(ap, fmt);
    vsnprintf(heap, (size_t)n + 1, fmt, ap);
    va_end(ap);
    agent_publish(w, heap, (size_t)n);
    free(heap);
}

static bool worker_is_idle(agent_worker *w);

static void agent_set_status(agent_worker *w, agent_worker_state state) {
    pthread_mutex_lock(&w->mu);
    w->status.state = state;
    if (state != AGENT_WORKER_PREFILL)
        w->status.prefill_tps = 0.0;
    if (state != AGENT_WORKER_GENERATING)
        w->status.greedy_sampling = false;
    agent_wake_locked(w);
    pthread_mutex_unlock(&w->mu);
}

static void agent_set_error(agent_worker *w, const char *msg) {
    pthread_mutex_lock(&w->mu);
    w->status.state = AGENT_WORKER_ERROR;
    w->status.prefill_tps = 0.0;
    w->status.greedy_sampling = false;
    snprintf(w->status.error, sizeof(w->status.error), "%s", msg ? msg : "unknown error");
    agent_wake_locked(w);
    pthread_mutex_unlock(&w->mu);
}

/* ============================================================================
 * Trace Logging
 * ============================================================================
 */

static void agent_trace_time(FILE *fp) {
    struct timespec ts;
    clock_gettime(CLOCK_REALTIME, &ts);
    struct tm tm;
    localtime_r(&ts.tv_sec, &tm);
    fprintf(fp, "%04d-%02d-%02d %02d:%02d:%02d.%03ld",
            tm.tm_year + 1900, tm.tm_mon + 1, tm.tm_mday,
            tm.tm_hour, tm.tm_min, tm.tm_sec, ts.tv_nsec / 1000000);
}

static void agent_trace(agent_worker *w, const char *fmt, ...) {
    if (!w || !w->trace) return;
    pthread_mutex_lock(&w->mu);
    agent_trace_time(w->trace);
    fputs(" ", w->trace);
    va_list ap;
    va_start(ap, fmt);
    vfprintf(w->trace, fmt, ap);
    va_end(ap);
    fputc('\n', w->trace);
    fflush(w->trace);
    pthread_mutex_unlock(&w->mu);
}

static void agent_trace_escaped(FILE *fp, const char *s, size_t n) {
    for (size_t i = 0; i < n; i++) {
        unsigned char c = (unsigned char)s[i];
        switch (c) {
        case '\\': fputs("\\\\", fp); break;
        case '\n': fputs("\\n", fp); break;
        case '\r': fputs("\\r", fp); break;
        case '\t': fputs("\\t", fp); break;
        case '"': fputs("\\\"", fp); break;
        default:
            if (c < 32 || c == 127) fprintf(fp, "\\x%02x", c);
            else fputc(c, fp);
            break;
        }
    }
}

static void agent_trace_token(agent_worker *w, int token, const char *text,
                              size_t text_len, int index) {
    if (!w || !w->trace) return;
    pthread_mutex_lock(&w->mu);
    agent_trace_time(w->trace);
    fprintf(w->trace, " token index=%d id=%d bytes=%zu text=\"",
            index, token, text_len);
    agent_trace_escaped(w->trace, text ? text : "", text_len);
    fputs("\" hex=", w->trace);
    for (size_t i = 0; i < text_len; i++)
        fprintf(w->trace, "%02x", (unsigned char)text[i]);
    fputc('\n', w->trace);
    fflush(w->trace);
    pthread_mutex_unlock(&w->mu);
}

static void agent_trace_tokens(agent_worker *w, const char *label,
                               const q36_tokens *tokens, int start) {
    if (!w || !w->trace || !tokens) return;
    if (start < 0) start = 0;
    if (start > tokens->len) start = tokens->len;
    agent_trace(w, "tokens label=%s start=%d len=%d", label ? label : "",
                start, tokens->len);
    for (int i = start; i < tokens->len; i++) {
        size_t text_len = 0;
        char *text = q36_token_text(w->engine, tokens->v[i], &text_len);
        agent_trace_token(w, tokens->v[i], text, text_len, i);
        free(text);
    }
}

static void agent_trace_text(agent_worker *w, const char *label,
                             const char *text, size_t len) {
    if (!w || !w->trace) return;
    pthread_mutex_lock(&w->mu);
    agent_trace_time(w->trace);
    fprintf(w->trace, " %s=\"", label ? label : "text");
    agent_trace_escaped(w->trace, text ? text : "", len);
    fputs("\"\n", w->trace);
    fflush(w->trace);
    pthread_mutex_unlock(&w->mu);
}

/* ============================================================================
 * Qwen3.6 Tool-Call Parser
 * ============================================================================
 *
 * The model streams the format embedded in its chat template:
 * <tool_call><function=name><parameter=key>value...</parameter>...</function>
 * </tool_call>.  The parser stays strict once the opening marker is complete.
 */

static bool bytes_has_prefix(const char *p, size_t n, const char *prefix) {
    size_t plen = strlen(prefix);
    return n >= plen && memcmp(p, prefix, plen) == 0;
}

static bool bytes_is_partial_prefix(const char *p, size_t n, const char *prefix) {
    size_t plen = strlen(prefix);
    return n < plen && memcmp(prefix, p, n) == 0;
}

static void agent_tool_call_free(agent_tool_call *c) {
    if (!c) return;
    free(c->name);
    for (int i = 0; i < c->argc; i++) {
        free(c->args[i].name);
        free(c->args[i].value);
    }
    free(c->args);
    memset(c, 0, sizeof(*c));
}

static void agent_tool_calls_free(agent_tool_calls *calls) {
    if (!calls) return;
    for (int i = 0; i < calls->len; i++) agent_tool_call_free(&calls->v[i]);
    free(calls->v);
    memset(calls, 0, sizeof(*calls));
}

static void agent_tool_call_add_arg(agent_tool_call *c, const char *name,
                                    const char *value, size_t value_len) {
    if (c->argc == c->argcap) {
        c->argcap = c->argcap ? c->argcap * 2 : 4;
        c->args = xrealloc(c->args, (size_t)c->argcap * sizeof(c->args[0]));
    }
    c->args[c->argc++] = (agent_tool_arg){
        .name = xstrdup(name),
        .value = xstrndup(value, value_len),
    };
}

static void agent_tool_calls_push(agent_tool_calls *calls, agent_tool_call *call) {
    if (!call->name) return;
    if (calls->len == calls->cap) {
        calls->cap = calls->cap ? calls->cap * 2 : 2;
        calls->v = xrealloc(calls->v, (size_t)calls->cap * sizeof(calls->v[0]));
    }
    calls->v[calls->len++] = *call;
    memset(call, 0, sizeof(*call));
}

static const char *agent_tool_arg_value(const agent_tool_call *call, const char *name) {
    for (int i = 0; i < call->argc; i++) {
        if (call->args[i].name && !strcmp(call->args[i].name, name))
            return call->args[i].value ? call->args[i].value : "";
    }
    return NULL;
}

static void agent_qwen_tool_parser_free(agent_qwen_tool_parser *p) {
    if (!p) return;
    native_tool_reset(&p->native);
    free(p->raw);
    agent_tool_call_free(&p->current);
    free(p->param_name);
    agent_tool_calls_free(&p->calls);
    memset(p, 0, sizeof(*p));
}

static void agent_qwen_tool_parser_reset(agent_qwen_tool_parser *p) {
    agent_qwen_tool_parser_free(p);
    p->state = AGENT_QWEN_TOOL_SEARCH;
}

static void agent_qwen_tool_raw_append(agent_qwen_tool_parser *p, const char *s, size_t n) {
    if (!n) return;
    if (p->raw_len + n + 1 > p->raw_cap) {
        size_t cap = p->raw_cap ? p->raw_cap * 2 : 512;
        while (cap < p->raw_len + n + 1) cap *= 2;
        p->raw = xrealloc(p->raw, cap);
        p->raw_cap = cap;
    }
    memcpy(p->raw + p->raw_len, s, n);
    p->raw_len += n;
    p->raw[p->raw_len] = '\0';
}

static void agent_qwen_tool_set_error(agent_qwen_tool_parser *p, const char *msg) {
    p->state = AGENT_QWEN_TOOL_ERROR;
    snprintf(p->error, sizeof(p->error), "%s", msg);
}

static bool agent_qwen_tool_close_tag_at(const char *s, const char *name, size_t *tag_len) {
    char prefix[64];
    snprintf(prefix, sizeof(prefix), "</%s", name);
    size_t prefix_len = strlen(prefix);
    if (strncmp(s, prefix, prefix_len) != 0) return false;
    const char *p = s + prefix_len;
    while (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n') p++;
    if (*p != '>') return false;
    if (tag_len) *tag_len = (size_t)(p - s) + 1;
    return true;
}

/* Recognize a streamed parameter close tag prefix.  Full close detection is
 * handled by agent_qwen_tool_close_tag_at(); this helper exists for online behavior:
 * terminal rendering must hide partial close tags without waiting for the whole
 * parameter to finish. */
static bool agent_qwen_tool_parameter_close_tail(const char *tail, size_t len,
                                            bool *complete) {
    static const char prefix[] = "</parameter";
    const size_t prefix_len = sizeof(prefix) - 1;
    *complete = false;
    if (len <= prefix_len) return memcmp(prefix, tail, len) == 0;
    if (memcmp(prefix, tail, prefix_len) != 0) return false;
    size_t i = prefix_len;
    while (i < len && (tail[i] == ' ' || tail[i] == '\t' ||
                       tail[i] == '\r' || tail[i] == '\n')) i++;
    for (; i < len; i++) {
        if (tail[i] == '>') {
            *complete = i == len - 1;
            return *complete;
        }
        if (tail[i] != ' ' && tail[i] != '\t' && tail[i] != '\r' && tail[i] != '\n')
            return false;
    }
    return true;
}

static void agent_qwen_tool_update_param_close_prefix(agent_qwen_tool_parser *p) {
    p->param_close_prefix = false;
    if (p->state != AGENT_QWEN_TOOL_PARAM_VALUE || p->raw_len <= p->param_value_start)
        return;

    const char *value = p->raw + p->param_value_start;
    const char *end = p->raw + p->raw_len;
    const char *lt = end;
    while (lt > value) {
        lt--;
        if (*lt == '<') break;
    }
    if (lt < value || *lt != '<') return;

    size_t tail_len = (size_t)(end - lt);
    if (tail_len > 64) return;
    bool complete = false;
    static const char qwen_tool_marker[] = "</parameter";
    p->param_close_prefix =
        tail_len >= sizeof(qwen_tool_marker) - 1 &&
        memcmp(lt, qwen_tool_marker, sizeof(qwen_tool_marker) - 1) == 0 &&
        agent_qwen_tool_parameter_close_tail(lt, tail_len, &complete) &&
        !complete;
}

/* Find a Qwen tool closing tag while accepting the few harmless closing-tag variants
 * the model has been observed to emit.  Opening tags stay strict so accidental
 * prose does not become a tool call. */
static char *agent_qwen_tool_find_close_tag(const char *s, const char *name, size_t *tag_len) {
    const char *p = s;
    while ((p = strstr(p, "</")) != NULL) {
        if (agent_qwen_tool_close_tag_at(p, name, tag_len)) return (char *)p;
        p++;
    }
    return NULL;
}

/* Parse as much of the accumulated Qwen tool buffer as possible.  The parser can be
 * called after every streamed byte: incomplete input leaves state unchanged
 * until enough bytes arrive, while malformed completed input switches to
 * AGENT_QWEN_TOOL_ERROR so the model gets a retryable tool error. */
static void agent_qwen_tool_parse(agent_qwen_tool_parser *p) {
    while (p->state == AGENT_QWEN_TOOL_STRUCTURAL || p->state == AGENT_QWEN_TOOL_PARAM_VALUE) {
        if (p->state == AGENT_QWEN_TOOL_PARAM_VALUE) {
            size_t end_tag_len = 0;
            char *end = agent_qwen_tool_find_close_tag(p->raw + p->param_value_start,
                                                  "parameter", &end_tag_len);
            if (!end) return;
            const char *value = p->raw + p->param_value_start;
            size_t value_len = (size_t)(end - value);
            if (value_len && value[0] == '\n') {
                value++;
                value_len--;
            }
            if (value_len && value[value_len - 1] == '\n') value_len--;
            agent_tool_call_add_arg(&p->current, p->param_name ? p->param_name : "",
                                    value, value_len);
            q36_tool_text_unescape(p->current.args[p->current.argc - 1].value, "</parameter>");
            p->param_close_prefix = false;
            free(p->param_name);
            p->param_name = NULL;
            p->parse_pos = (size_t)(end - p->raw) + end_tag_len;
            p->state = AGENT_QWEN_TOOL_STRUCTURAL;
            continue;
        }

        while (p->parse_pos < p->raw_len &&
               (p->raw[p->parse_pos] == ' ' || p->raw[p->parse_pos] == '\t' ||
                p->raw[p->parse_pos] == '\r' || p->raw[p->parse_pos] == '\n'))
            p->parse_pos++;
        if (p->parse_pos >= p->raw_len) return;

        size_t close_len = 0;
        if (agent_qwen_tool_close_tag_at(p->raw + p->parse_pos, "tool_call", &close_len)) {
            if (p->current.name) {
                agent_qwen_tool_set_error(p, "tool call closed before function");
                return;
            }
            if (p->calls.len == 0) {
                agent_qwen_tool_set_error(p, "tool call has no function");
                return;
            }
            p->parse_pos += close_len;
            p->state = AGENT_QWEN_TOOL_DONE;
            return;
        }
        if (agent_qwen_tool_close_tag_at(p->raw + p->parse_pos, "function", &close_len)) {
            if (!p->current.name) {
                agent_qwen_tool_set_error(p, "function close without function");
                return;
            }
            agent_tool_calls_push(&p->calls, &p->current);
            p->parse_pos += close_len;
            continue;
        }

        char *tag_end = strchr(p->raw + p->parse_pos, '>');
        if (!tag_end) return;
        size_t tag_len = (size_t)(tag_end - (p->raw + p->parse_pos)) + 1;
        char *tag = xstrndup(p->raw + p->parse_pos, tag_len);

        if (!strncmp(tag, "<function=", strlen("<function="))) {
            agent_tool_call_free(&p->current);
            const char *name = tag + strlen("<function=");
            size_t name_len = tag_len - strlen("<function=") - 1;
            while (name_len && isspace((unsigned char)name[name_len - 1])) name_len--;
            p->current.name = xstrndup(name, name_len);
            if (!p->current.name[0]) {
                free(tag);
                agent_qwen_tool_set_error(p, "function without name");
                return;
            }
            p->parse_pos += tag_len;
        } else if (!strncmp(tag, "<parameter=", strlen("<parameter="))) {
            if (!p->current.name) {
                free(tag);
                agent_qwen_tool_set_error(p, "parameter outside function");
                return;
            }
            free(p->param_name);
            const char *name = tag + strlen("<parameter=");
            size_t name_len = tag_len - strlen("<parameter=") - 1;
            while (name_len && isspace((unsigned char)name[name_len - 1])) name_len--;
            p->param_name = xstrndup(name, name_len);
            if (!p->param_name[0]) {
                free(tag);
                agent_qwen_tool_set_error(p, "parameter without name");
                return;
            }
            p->parse_pos += tag_len;
            p->param_value_start = p->parse_pos;
            p->param_close_prefix = false;
            p->state = AGENT_QWEN_TOOL_PARAM_VALUE;
        } else {
            snprintf(p->error, sizeof(p->error), "unexpected Qwen tool tag: %.*s",
                     (int)(tag_len > 80 ? 80 : tag_len), tag);
            free(tag);
            p->state = AGENT_QWEN_TOOL_ERROR;
            return;
        }
        free(tag);
    }
}

static void agent_qwen_tool_start(agent_qwen_tool_parser *p) {
    static const char start[] = "<tool_call>";
    p->state = AGENT_QWEN_TOOL_STRUCTURAL;
    p->search_len = 0;
    agent_qwen_tool_raw_append(p, start, strlen(start));
    p->parse_pos = strlen(start);
}

/* Qwen4 sometimes jumps straight from the last parameter to </tool_call>.
 * A partial tag or an unfinished argument must still fail strict parsing. */
static bool agent_qwen_missing_function_end(const agent_qwen_tool_parser *p,
                                             const char *text, size_t len) {
    static const char end[] = "</tool_call>";
    return p->state == AGENT_QWEN_TOOL_STRUCTURAL && p->current.name &&
           p->current.argc && p->parse_pos == p->raw_len &&
           len == sizeof(end)-1 && !memcmp(text, end, len);
}

static void agent_qwen_tool_feed(agent_qwen_tool_parser *p, const char *s, size_t n) {
    static const char start[] = "<tool_call>";
    const size_t start_len = sizeof(start) - 1;
    if (p->state == AGENT_QWEN_TOOL_DONE || p->state == AGENT_QWEN_TOOL_ERROR) return;

    for (size_t i = 0; i < n; i++) {
        char c = s[i];
        if (p->state == AGENT_QWEN_TOOL_SEARCH) {
            if (p->search_len == sizeof(p->search_tail)) {
                memmove(p->search_tail, p->search_tail + 1, --p->search_len);
            }
            p->search_tail[p->search_len++] = c;
            if (p->search_len >= start_len &&
                memcmp(p->search_tail + p->search_len - start_len, start, start_len) == 0)
                agent_qwen_tool_start(p);
            continue;
        }

        agent_qwen_tool_raw_append(p, &c, 1);
        agent_qwen_tool_parse(p);
        if (p->state == AGENT_QWEN_TOOL_PARAM_VALUE)
            agent_qwen_tool_update_param_close_prefix(p);
        else
            p->param_close_prefix = false;
    }
}

/* ============================================================================
 * Assistant Markdown Rendering
 * ============================================================================
 *
 * This renderer handles only the cheap markdown cues that make terminal output
 * readable: **bold**, *italic*, inline code, hint asides, and fenced code blocks.
 * It is a streaming parser with a bounded buffer for ambiguous inline spans.
 */

static void agent_tail_capture_append(agent_tail_capture *t,
                                      const char *s, size_t n) {
    if (!t || !n) return;
    if (!t->cap) return;
    if (!t->buf) t->buf = xmalloc(t->cap);
    t->total += n;

    if (n >= t->cap) {
        memcpy(t->buf, s + n - t->cap, t->cap);
        t->start = 0;
        t->len = t->cap;
        return;
    }

    if (t->len < t->cap) {
        size_t free_tail = t->cap - t->len;
        size_t first = n < free_tail ? n : free_tail;
        size_t pos = (t->start + t->len) % t->cap;
        size_t right = t->cap - pos;
        size_t chunk = first < right ? first : right;
        memcpy(t->buf + pos, s, chunk);
        if (first > chunk) memcpy(t->buf, s + chunk, first - chunk);
        t->len += first;
        s += first;
        n -= first;
    }

    while (n) {
        size_t pos = (t->start + t->len) % t->cap;
        size_t right = t->cap - pos;
        size_t chunk = n < right ? n : right;
        memcpy(t->buf + pos, s, chunk);
        t->start = (t->start + chunk) % t->cap;
        s += chunk;
        n -= chunk;
    }
}

static char *agent_tail_capture_take(agent_tail_capture *t, size_t *len) {
    size_t n = t ? t->len : 0;
    char *out = xmalloc(n + 1);
    if (n) {
        size_t right = t->cap - t->start;
        size_t first = n < right ? n : right;
        memcpy(out, t->buf + t->start, first);
        if (n > first) memcpy(out + first, t->buf, n - first);
    }
    out[n] = '\0';
    if (len) *len = n;
    free(t->buf);
    memset(t, 0, sizeof(*t));
    return out;
}

static void renderer_write(agent_token_renderer *r, const char *s, size_t n) {
    if (r->log_only) return;
    if (r->capture) agent_tail_capture_append(r->capture, s, n);
    else agent_publish(r->worker, s, n);
}

static void renderer_set_grey(agent_token_renderer *r) {
    if (r->use_color) renderer_write(r, "\x1b[38;5;245m", 11);
}

static void renderer_reset_color(agent_token_renderer *r) {
    if (r->use_color) renderer_write(r, "\x1b[0m", 4);
    r->color_open = false;
}

static size_t renderer_utf8_need(unsigned char c) {
    if (c < 0x80) return 1;
    if (c >= 0xc2 && c <= 0xdf) return 2;
    if (c >= 0xe0 && c <= 0xef) return 3;
    if (c >= 0xf0 && c <= 0xf4) return 4;
    return 1;
}

static bool renderer_has_text_attrs(agent_token_renderer *r) {
    return r->in_think || r->md_bold || r->md_italic ||
           r->md_inline_code || r->md_code_block;
}

static void renderer_set_text_attrs(agent_token_renderer *r) {
    if (!r->use_color) return;
    if (r->in_think) {
        renderer_set_grey(r);
        return;
    }
    if (r->md_code_block) {
        renderer_write(r, "\x1b[38;5;75m", 10);
        return;
    } else if (r->md_inline_code) {
        renderer_write(r, "\x1b[36m", 5);
    }
    if (r->md_bold) renderer_write(r, "\x1b[1m", 4);
    if (r->md_italic) renderer_write(r, "\x1b[3m", 4);
}

static void renderer_restore_text_attrs(agent_token_renderer *r) {
    if (!r->use_color || !r->color_open || !renderer_has_text_attrs(r)) return;
    renderer_set_text_attrs(r);
}

static void renderer_write_complete_char_raw(agent_token_renderer *r, const char *s, size_t n) {
    bool styled = r->use_color && renderer_has_text_attrs(r);
    if (styled && !r->color_open) {
        renderer_set_text_attrs(r);
        r->color_open = true;
    } else if (!styled && r->color_open) {
        renderer_reset_color(r);
    }
    renderer_write(r, s, n);
    if (n) r->wrote_visible_output = true;
    r->last_output_newline = n == 1 && s[0] == '\n';
}

static void renderer_flush_utf8(agent_token_renderer *r) {
    if (!r->utf8_pending_len) return;
    renderer_write_complete_char_raw(r, r->utf8_pending, r->utf8_pending_len);
    r->utf8_pending_len = 0;
    r->utf8_pending_need = 0;
}

static void renderer_write_char_raw(agent_token_renderer *r, char c) {
    unsigned char uc = (unsigned char)c;

    if (r->utf8_pending_len) {
        if ((uc & 0xc0) == 0x80 && r->utf8_pending_len < sizeof(r->utf8_pending)) {
            r->utf8_pending[r->utf8_pending_len++] = c;
            if (r->utf8_pending_len == r->utf8_pending_need) renderer_flush_utf8(r);
            return;
        }
        renderer_flush_utf8(r);
    }

    size_t need = renderer_utf8_need(uc);
    if (need == 1) {
        renderer_write_complete_char_raw(r, &c, 1);
        return;
    }
    r->utf8_pending[0] = c;
    r->utf8_pending_len = 1;
    r->utf8_pending_need = need;
}

static void renderer_write_plain_byte(agent_token_renderer *r, char c) {
    bool old_bold = r->md_bold;
    bool old_italic = r->md_italic;
    bool old_inline_code = r->md_inline_code;
    bool old_code_block = r->md_code_block;

    /* Code blocks are streamed immediately in plain text, then repainted with
     * syntax colors when a complete terminal-safe line is available.  Disable
     * markdown attributes only for this byte; renderer_write_char_raw() will
     * reset any tracked manual color once if needed. */
    r->md_bold = false;
    r->md_italic = false;
    r->md_inline_code = false;
    r->md_code_block = false;
    renderer_write_char_raw(r, c);
    r->md_bold = old_bold;
    r->md_italic = old_italic;
    r->md_inline_code = old_inline_code;
    r->md_code_block = old_code_block;
}

/* Poor man's code highlighter inspired by antirez/kilo: a tiny language table
 * plus one line-oriented tokenizer for comments, strings, numbers, and
 * separator-bounded keywords.  This is deliberately not a full parser; it is
 * only for making fenced Markdown code readable in the terminal. */
#define AGENT_HL_NORMAL 0
#define AGENT_HL_COMMENT 1
#define AGENT_HL_KEYWORD1 2
#define AGENT_HL_KEYWORD2 3
#define AGENT_HL_STRING 4
#define AGENT_HL_NUMBER 5

#define AGENT_SYNTAX_NUMBERS (1u<<0)
#define AGENT_SYNTAX_STRINGS (1u<<1)
#define AGENT_SYNTAX_BACKTICK_STRINGS (1u<<2)
#define AGENT_SYNTAX_CASE_INSENSITIVE (1u<<3)

struct agent_syntax {
    const char *name;
    const char *aliases;
    const char **keywords;
    const char *singleline_comments[3];
    const char *multiline_start;
    const char *multiline_end;
    unsigned flags;
};

static const char *agent_kw_generic[] = {
    "if","else","for","while","do","switch","case","default","break",
    "continue","return","try","catch","finally","throw","throws","class",
    "struct","enum","interface","trait","impl","fn","func","function",
    "def","lambda","let","var","const","static","public","private",
    "protected","import","include","from","export","package","module",
    "namespace","new","delete","async","await","yield","match","type",
    "true|","false|","null|","nil|","none|","None|","NULL|","void|",
    "int|","long|","float|","double|","char|","bool|","string|",
    "String|","usize|","isize|","u8|","u16|","u32|","u64|","i8|",
    "i16|","i32|","i64|",NULL
};

static const char *agent_kw_c[] = {
    "auto","break","case","continue","default","do","else","enum",
    "extern","for","goto","if","register","return","sizeof","static",
    "struct","switch","typedef","union","volatile","while",
    "alignas","alignof","and","and_eq","asm","bitand","bitor","class",
    "compl","constexpr","const_cast","decltype","delete","dynamic_cast",
    "explicit","export","false","friend","inline","mutable","namespace",
    "new","noexcept","not","not_eq","nullptr","operator","or","or_eq",
    "private","protected","public","reinterpret_cast","static_assert",
    "static_cast","template","this","thread_local","throw","true","try",
    "typeid","typename","virtual","xor","xor_eq",
    "NULL|","bool|","char|","const|","double|","float|","int|","long|",
    "short|","signed|","size_t|","ssize_t|","uint8_t|","uint16_t|",
    "uint32_t|","uint64_t|","unsigned|","void|",NULL
};

static const char *agent_kw_python[] = {
    "and","as","assert","async","await","break","case","class","continue",
    "def","del","elif","else","except","finally","for","from","global",
    "if","import","in","is","lambda","match","nonlocal","not","or","pass",
    "raise","return","try","while","with","yield",
    "False|","None|","True|","bool|","bytes|","dict|","float|","int|",
    "list|","object|","set|","str|","tuple|",NULL
};

static const char *agent_kw_js[] = {
    "async","await","break","case","catch","class","const","continue",
    "debugger","default","delete","do","else","export","extends",
    "finally","for","from","function","get","if","import","in",
    "instanceof","let","new","of","return","set","static","super",
    "switch","this","throw","try","typeof","var","void","while","with",
    "yield","abstract","as","declare","enum","implements","interface",
    "keyof","namespace","private","protected","public","readonly","type",
    "any|","boolean|","false|","never|","null|","number|","string|",
    "symbol|","true|","undefined|","unknown|","void|",NULL
};

static const char *agent_kw_java[] = {
    "abstract","assert","break","case","catch","class","const","continue",
    "default","do","else","enum","extends","final","finally","for","goto",
    "if","implements","import","instanceof","interface","native","new",
    "package","private","protected","public","return","static","strictfp",
    "super","switch","synchronized","this","throw","throws","transient",
    "try","volatile","while",
    "boolean|","byte|","char|","double|","false|","float|","int|","long|",
    "null|","short|","true|","void|",NULL
};

static const char *agent_kw_csharp[] = {
    "abstract","as","base","break","case","catch","checked","class","const",
    "continue","default","delegate","do","else","enum","event","explicit",
    "extern","finally","fixed","for","foreach","goto","if","implicit","in",
    "interface","internal","is","lock","namespace","new","operator","out",
    "override","params","private","protected","public","readonly","ref",
    "return","sealed","sizeof","stackalloc","static","struct","switch",
    "this","throw","try","typeof","unchecked","unsafe","using","virtual",
    "volatile","while","async","await","get","init","record","set","var",
    "bool|","byte|","char|","decimal|","double|","false|","float|","int|",
    "long|","null|","object|","sbyte|","short|","string|","true|","uint|",
    "ulong|","ushort|","void|",NULL
};

static const char *agent_kw_go[] = {
    "break","case","chan","const","continue","default","defer","else",
    "fallthrough","for","func","go","goto","if","import","interface",
    "map","package","range","return","select","struct","switch","type",
    "var","bool|","byte|","complex64|","complex128|","error|","false|",
    "float32|","float64|","int|","int8|","int16|","int32|","int64|",
    "nil|","rune|","string|","true|","uint|","uint8|","uint16|",
    "uint32|","uint64|","uintptr|",NULL
};

static const char *agent_kw_rust[] = {
    "as","async","await","break","const","continue","crate","dyn","else",
    "enum","extern","fn","for","if","impl","in","let","loop","match",
    "mod","move","mut","pub","ref","return","self","Self","static",
    "struct","super","trait","type","unsafe","use","where","while",
    "bool|","char|","false|","f32|","f64|","i8|","i16|","i32|","i64|",
    "i128|","isize|","str|","String|","true|","u8|","u16|","u32|",
    "u64|","u128|","usize|",NULL
};

static const char *agent_kw_shell[] = {
    "case","do","done","elif","else","esac","fi","for","function","if",
    "in","select","then","time","until","while","break","continue",
    "return","export","local","readonly","source","test","true|","false|",
    "echo|","printf|","cd|","pwd|","read|","set|","unset|","shift|",NULL
};

static const char *agent_kw_sql[] = {
    "add","alter","and","as","asc","between","by","case","check","column",
    "constraint","create","delete","desc","distinct","drop","else","end",
    "exists","foreign","from","group","having","in","index","insert",
    "into","is","join","key","left","like","limit","not","null","on",
    "or","order","outer","primary","references","right","select","set",
    "table","then","union","unique","update","values","view","where",
    "bigint|","boolean|","date|","decimal|","false|","int|","integer|",
    "numeric|","real|","text|","timestamp|","true|","varchar|",NULL
};

static const char *agent_kw_ruby[] = {
    "BEGIN","END","alias","and","begin","break","case","class","def",
    "defined?","do","else","elsif","end","ensure","for","if","in",
    "module","next","not","or","redo","rescue","retry","return","self",
    "super","then","undef","unless","until","when","while","yield",
    "false|","nil|","true|",NULL
};

static const char *agent_kw_php[] = {
    "abstract","and","array","as","break","callable","case","catch","class",
    "clone","const","continue","declare","default","die","do","echo","else",
    "elseif","empty","enddeclare","endfor","endforeach","endif","endswitch",
    "endwhile","eval","exit","extends","final","finally","fn","for",
    "foreach","function","global","goto","if","implements","include",
    "include_once","instanceof","insteadof","interface","isset","list",
    "match","namespace","new","or","print","private","protected","public",
    "readonly","require","require_once","return","static","switch","throw",
    "trait","try","unset","use","var","while","xor","bool|","false|",
    "float|","int|","null|","string|","true|","void|",NULL
};

static const char *agent_kw_swift[] = {
    "actor","as","associatedtype","async","await","break","case","catch",
    "class","continue","default","defer","do","else","enum","extension",
    "fallthrough","for","func","guard","if","import","in","init","inout",
    "is","let","nonisolated","operator","private","protocol","public",
    "repeat","return","self","Self","static","struct","subscript","super",
    "switch","throw","throws","try","typealias","var","where","while",
    "Any|","Bool|","Double|","false|","Float|","Int|","nil|","String|",
    "true|","Void|",NULL
};

static const char *agent_kw_kotlin[] = {
    "as","break","class","continue","do","else","false","for","fun","if",
    "in","interface","is","null","object","package","return","super",
    "this","throw","true","try","typealias","typeof","val","var","when",
    "while","actual","annotation","by","catch","companion","const",
    "constructor","crossinline","data","enum","expect","external","final",
    "finally","import","infix","init","inline","inner","internal","lateinit",
    "noinline","open","operator","out","override","private","protected",
    "public","reified","sealed","suspend","tailrec","vararg",
    "Any|","Boolean|","Byte|","Char|","Double|","Float|","Int|","Long|",
    "Short|","String|","Unit|",NULL
};

static const char *agent_kw_zig[] = {
    "addrspace","align","allowzero","and","anyframe","anytype","asm",
    "async","await","break","callconv","catch","comptime","const",
    "continue","defer","else","enum","errdefer","error","export","extern",
    "fn","for","if","inline","linksection","noalias","noinline","nosuspend",
    "opaque","or","orelse","packed","pub","resume","return","struct",
    "suspend","switch","test","threadlocal","try","union","unreachable",
    "usingnamespace","var","volatile","while",
    "bool|","false|","f32|","f64|","i32|","i64|","null|","true|","u8|",
    "u16|","u32|","u64|","usize|","void|",NULL
};

static const char *agent_kw_lua[] = {
    "and","break","do","else","elseif","end","false","for","function",
    "goto","if","in","local","nil","not","or","repeat","return","then",
    "true","until","while",NULL
};

static const char *agent_kw_html[] = {
    "a","body","button","div","doctype","form","h1","h2","h3","head",
    "html","input","label","li","link","main","meta","ol","option","p",
    "script","section","select","span","style","table","tbody","td","th",
    "thead","title","tr","ul","class|","href|","id|","name|","rel|",
    "src|","type|","value|",NULL
};

static const char *agent_kw_css[] = {
    "align-items","background","border","bottom","color","display","flex",
    "font","font-size","gap","grid","height","justify-content","left",
    "margin","max-width","min-width","padding","position","right","top",
    "transform","width","z-index","absolute|","auto|","block|","flex|",
    "grid|","hidden|","inline|","none|","relative|","solid|",NULL
};

static const agent_syntax agent_syntaxes[] = {
    {"generic", " text txt", agent_kw_generic, {"//","#",NULL}, "/*", "*/",
        AGENT_SYNTAX_NUMBERS | AGENT_SYNTAX_STRINGS | AGENT_SYNTAX_BACKTICK_STRINGS},
    {"c", " c h cpp c++ cc cxx hpp hxx objc objective-c", agent_kw_c, {"//",NULL,NULL}, "/*", "*/",
        AGENT_SYNTAX_NUMBERS | AGENT_SYNTAX_STRINGS},
    {"python", " py python py3", agent_kw_python, {"#",NULL,NULL}, NULL, NULL,
        AGENT_SYNTAX_NUMBERS | AGENT_SYNTAX_STRINGS},
    {"javascript", " js jsx javascript typescript ts tsx node mjs cjs", agent_kw_js, {"//",NULL,NULL}, "/*", "*/",
        AGENT_SYNTAX_NUMBERS | AGENT_SYNTAX_STRINGS | AGENT_SYNTAX_BACKTICK_STRINGS},
    {"java", " java", agent_kw_java, {"//",NULL,NULL}, "/*", "*/",
        AGENT_SYNTAX_NUMBERS | AGENT_SYNTAX_STRINGS},
    {"csharp", " cs c# csharp dotnet", agent_kw_csharp, {"//",NULL,NULL}, "/*", "*/",
        AGENT_SYNTAX_NUMBERS | AGENT_SYNTAX_STRINGS},
    {"go", " go golang", agent_kw_go, {"//",NULL,NULL}, "/*", "*/",
        AGENT_SYNTAX_NUMBERS | AGENT_SYNTAX_STRINGS | AGENT_SYNTAX_BACKTICK_STRINGS},
    {"rust", " rs rust", agent_kw_rust, {"//",NULL,NULL}, "/*", "*/",
        AGENT_SYNTAX_NUMBERS | AGENT_SYNTAX_STRINGS},
    {"shell", " sh bash zsh shell fish ksh", agent_kw_shell, {"#",NULL,NULL}, NULL, NULL,
        AGENT_SYNTAX_NUMBERS | AGENT_SYNTAX_STRINGS | AGENT_SYNTAX_BACKTICK_STRINGS},
    {"sql", " sql postgres mysql sqlite", agent_kw_sql, {"--",NULL,NULL}, "/*", "*/",
        AGENT_SYNTAX_NUMBERS | AGENT_SYNTAX_STRINGS | AGENT_SYNTAX_CASE_INSENSITIVE},
    {"ruby", " rb ruby", agent_kw_ruby, {"#",NULL,NULL}, NULL, NULL,
        AGENT_SYNTAX_NUMBERS | AGENT_SYNTAX_STRINGS},
    {"php", " php", agent_kw_php, {"//","#",NULL}, "/*", "*/",
        AGENT_SYNTAX_NUMBERS | AGENT_SYNTAX_STRINGS},
    {"swift", " swift", agent_kw_swift, {"//",NULL,NULL}, "/*", "*/",
        AGENT_SYNTAX_NUMBERS | AGENT_SYNTAX_STRINGS},
    {"kotlin", " kt kts kotlin", agent_kw_kotlin, {"//",NULL,NULL}, "/*", "*/",
        AGENT_SYNTAX_NUMBERS | AGENT_SYNTAX_STRINGS},
    {"zig", " zig", agent_kw_zig, {"//",NULL,NULL}, NULL, NULL,
        AGENT_SYNTAX_NUMBERS | AGENT_SYNTAX_STRINGS},
    {"lua", " lua", agent_kw_lua, {"--",NULL,NULL}, NULL, NULL,
        AGENT_SYNTAX_NUMBERS | AGENT_SYNTAX_STRINGS},
    {"html", " html htm xml svg", agent_kw_html, {NULL,NULL,NULL}, "<!--", "-->",
        AGENT_SYNTAX_NUMBERS | AGENT_SYNTAX_STRINGS},
    {"css", " css scss sass", agent_kw_css, {NULL,NULL,NULL}, "/*", "*/",
        AGENT_SYNTAX_NUMBERS | AGENT_SYNTAX_STRINGS},
    {"json", " json jsonc", NULL, {"//",NULL,NULL}, "/*", "*/",
        AGENT_SYNTAX_NUMBERS | AGENT_SYNTAX_STRINGS},
    {"yaml", " yaml yml toml ini", NULL, {"#",NULL,NULL}, NULL, NULL,
        AGENT_SYNTAX_NUMBERS | AGENT_SYNTAX_STRINGS},
    {"markdown", " md markdown", agent_kw_generic, {NULL,NULL,NULL}, "<!--", "-->",
        AGENT_SYNTAX_NUMBERS | AGENT_SYNTAX_STRINGS},
    {NULL, NULL, NULL, {NULL,NULL,NULL}, NULL, NULL, 0}
};

static bool agent_syntax_alias_match(const char *aliases, const char *lang) {
    if (!aliases || !lang || !lang[0]) return false;
    size_t llen = strlen(lang);
    const char *p = aliases;
    while (*p) {
        while (*p == ' ') p++;
        const char *start = p;
        while (*p && *p != ' ') p++;
        if ((size_t)(p - start) == llen && !strncasecmp(start, lang, llen))
            return true;
    }
    return false;
}

static const agent_syntax *agent_syntax_for_lang(const char *lang) {
    if (lang && lang[0]) {
        for (const agent_syntax *s = agent_syntaxes; s->name; s++) {
            if (!strcasecmp(s->name, lang) ||
                agent_syntax_alias_match(s->aliases, lang))
                return s;
        }
    }
    return &agent_syntaxes[0];
}

static const agent_syntax *agent_syntax_for_path(const char *path) {
    if (!path || !path[0]) return agent_syntax_for_lang(NULL);
    const char *base = strrchr(path, '/');
    base = base ? base + 1 : path;
    if (!strcasecmp(base, "Dockerfile")) return agent_syntax_for_lang("sh");
    if (!strcasecmp(base, "Makefile") || !strcasecmp(base, "makefile"))
        return agent_syntax_for_lang("sh");
    const char *dot = strrchr(base, '.');
    if (!dot || !dot[1]) return agent_syntax_for_lang(NULL);
    return agent_syntax_for_lang(dot + 1);
}

static bool agent_syntax_separator(char c) {
    unsigned char uc = (unsigned char)c;
    return c == '\0' || isspace(uc) || strchr(",.()+-/*=~%[]{}<>:;!&|^?", c) != NULL;
}

static const char *agent_syntax_line_comment(const agent_syntax *syn,
                                             const char *p) {
    if (!syn) return NULL;
    for (int i = 0; i < 3 && syn->singleline_comments[i]; i++) {
        const char *m = syn->singleline_comments[i];
        size_t mlen = strlen(m);
        if (mlen && !strncmp(p, m, mlen)) return m;
    }
    return NULL;
}

static int agent_syntax_color(int hl) {
    switch (hl) {
    case AGENT_HL_COMMENT: return 244;
    case AGENT_HL_KEYWORD1: return 214;
    case AGENT_HL_KEYWORD2: return 81;
    case AGENT_HL_STRING: return 150;
    case AGENT_HL_NUMBER: return 203;
    default: return 252;
    }
}

static void renderer_syntax_write(agent_token_renderer *r, int hl,
                                  const char *s, size_t n) {
    if (!n) return;
    if (hl != AGENT_HL_NORMAL) r->md_syntax_has_highlight = true;
    if (r->md_syntax_silent) return;
    if (r->use_color && hl != AGENT_HL_NORMAL) {
        char seq[32];
        snprintf(seq, sizeof(seq), "\x1b[38;5;%dm", agent_syntax_color(hl));
        renderer_write(r, seq, strlen(seq));
    }
    renderer_write(r, s, n);
    if (r->use_color && hl != AGENT_HL_NORMAL) renderer_write(r, "\x1b[0m", 4);
    r->wrote_visible_output = true;
    r->last_output_newline = false;
}

static void renderer_syntax_write_upto_marker(agent_token_renderer *r) {
    static const char marker[] = "[upto]";
    r->md_syntax_has_highlight = true;
    if (r->md_syntax_silent) return;
    if (r->use_color) {
        renderer_write(r, "\x1b[38;5;244m[", strlen("\x1b[38;5;244m["));
        renderer_write(r, "\x1b[1;38;5;177mupto",
                       strlen("\x1b[1;38;5;177mupto"));
        renderer_write(r, "\x1b[38;5;244m]\x1b[0m",
                       strlen("\x1b[38;5;244m]\x1b[0m"));
    } else {
        renderer_write(r, marker, sizeof(marker) - 1);
    }
    r->wrote_visible_output = true;
    r->last_output_newline = false;
}

static size_t agent_syntax_keyword_len(const char *kw, bool *secondary) {
    size_t len = strlen(kw);
    *secondary = len && kw[len - 1] == '|';
    return *secondary ? len - 1 : len;
}

static bool agent_syntax_match_keyword(const agent_syntax *syn,
                                       const char *p,
                                       const char *line_end,
                                       size_t *out_len,
                                       int *out_hl) {
    if (!syn || !syn->keywords) return false;
    for (int i = 0; syn->keywords[i]; i++) {
        bool secondary = false;
        size_t klen = agent_syntax_keyword_len(syn->keywords[i], &secondary);
        if ((size_t)(line_end - p) < klen) continue;
        bool match = (syn->flags & AGENT_SYNTAX_CASE_INSENSITIVE) ?
            !strncasecmp(p, syn->keywords[i], klen) :
            !strncmp(p, syn->keywords[i], klen);
        if (!match) continue;
        if (!agent_syntax_separator(p[klen])) continue;
        *out_len = klen;
        *out_hl = secondary ? AGENT_HL_KEYWORD2 : AGENT_HL_KEYWORD1;
        return true;
    }
    return false;
}

static bool agent_syntax_number_start(const char *p, const char *line,
                                      bool prev_sep, int prev_hl) {
    unsigned char c = (unsigned char)*p;
    if (isdigit(c) && (prev_sep || prev_hl == AGENT_HL_NUMBER)) return true;
    if (*p == '.' && p > line && prev_hl == AGENT_HL_NUMBER) return true;
    return false;
}

static size_t agent_syntax_number_len(const char *p, const char *line_end) {
    const char *q = p;
    while (q < line_end) {
        unsigned char c = (unsigned char)*q;
        if (isalnum(c) || *q == '_' || *q == '.' || *q == '+' || *q == '-') q++;
        else break;
    }
    return (size_t)(q - p);
}

static void renderer_syntax_emit_line(agent_token_renderer *r,
                                      const char *line, size_t len) {
    const agent_syntax *syn = r->md_syntax ? r->md_syntax : agent_syntax_for_lang(NULL);
    const char *p = line;
    const char *end = line + len;
    bool prev_sep = true;
    int prev_hl = AGENT_HL_NORMAL;
    int in_string = 0;

    while (p < end) {
        if (r->md_code_highlight_upto &&
            (size_t)(end - p) >= strlen("[upto]") &&
            !strncmp(p, "[upto]", strlen("[upto]")))
        {
            renderer_syntax_write_upto_marker(r);
            p += strlen("[upto]");
            prev_sep = true;
            prev_hl = AGENT_HL_NORMAL;
            continue;
        }

        if (r->md_code_in_ml_comment) {
            const char *mce = syn->multiline_end;
            if (mce && *mce) {
                size_t mlen = strlen(mce);
                const char *q = p;
                while (q < end && ((size_t)(end - q) < mlen ||
                       strncmp(q, mce, mlen))) q++;
                if (q < end) {
                    q += mlen;
                    renderer_syntax_write(r, AGENT_HL_COMMENT, p, (size_t)(q - p));
                    p = q;
                    r->md_code_in_ml_comment = false;
                    prev_sep = true;
                    prev_hl = AGENT_HL_COMMENT;
                    continue;
                }
            }
            renderer_syntax_write(r, AGENT_HL_COMMENT, p, (size_t)(end - p));
            return;
        }

        const char *scs = agent_syntax_line_comment(syn, p);
        if (!in_string && scs) {
            renderer_syntax_write(r, AGENT_HL_COMMENT, p, (size_t)(end - p));
            return;
        }

        if (!in_string && syn->multiline_start && syn->multiline_end &&
            !strncmp(p, syn->multiline_start, strlen(syn->multiline_start))) {
            size_t mlen = strlen(syn->multiline_start);
            const char *q = p + mlen;
            size_t elen = strlen(syn->multiline_end);
            while (q < end && ((size_t)(end - q) < elen ||
                   strncmp(q, syn->multiline_end, elen))) q++;
            if (q < end) q += elen;
            else r->md_code_in_ml_comment = true;
            renderer_syntax_write(r, AGENT_HL_COMMENT, p, (size_t)(q - p));
            p = q;
            prev_sep = false;
            prev_hl = AGENT_HL_COMMENT;
            continue;
        }

        if ((syn->flags & AGENT_SYNTAX_STRINGS) && in_string) {
            const char *q = p;
            while (q < end) {
                if (*q == '\\' && q + 1 < end) {
                    q += 2;
                    continue;
                }
                q++;
                if (q[-1] == in_string) {
                    in_string = 0;
                    break;
                }
            }
            renderer_syntax_write(r, AGENT_HL_STRING, p, (size_t)(q - p));
            p = q;
            prev_sep = false;
            prev_hl = AGENT_HL_STRING;
            continue;
        }

        if ((syn->flags & AGENT_SYNTAX_STRINGS) &&
            (*p == '"' || *p == '\'' ||
             ((syn->flags & AGENT_SYNTAX_BACKTICK_STRINGS) && *p == '`'))) {
            int quote = *p;
            const char *q = p + 1;
            while (q < end) {
                if (*q == '\\' && q + 1 < end) {
                    q += 2;
                    continue;
                }
                q++;
                if (q[-1] == quote) {
                    break;
                }
            }
            renderer_syntax_write(r, AGENT_HL_STRING, p, (size_t)(q - p));
            p = q;
            prev_sep = false;
            prev_hl = AGENT_HL_STRING;
            continue;
        }

        if ((syn->flags & AGENT_SYNTAX_NUMBERS) &&
            agent_syntax_number_start(p, line, prev_sep, prev_hl)) {
            size_t nlen = agent_syntax_number_len(p, end);
            renderer_syntax_write(r, AGENT_HL_NUMBER, p, nlen);
            p += nlen;
            prev_sep = false;
            prev_hl = AGENT_HL_NUMBER;
            continue;
        }

        if (prev_sep) {
            size_t klen = 0;
            int khl = AGENT_HL_NORMAL;
            if (agent_syntax_match_keyword(syn, p, end, &klen, &khl)) {
                renderer_syntax_write(r, khl, p, klen);
                p += klen;
                prev_sep = false;
                prev_hl = khl;
                continue;
            }
        }

        renderer_syntax_write(r, AGENT_HL_NORMAL, p, 1);
        prev_sep = agent_syntax_separator(*p);
        prev_hl = AGENT_HL_NORMAL;
        p++;
    }
}

static void renderer_code_line_append(agent_token_renderer *r,
                                      const char *s, size_t n) {
    if (!n) return;
    if (r->md_code_line_len + n + 1 > r->md_code_line_cap) {
        size_t cap = r->md_code_line_cap ? r->md_code_line_cap * 2 : 256;
        while (cap < r->md_code_line_len + n + 1) cap *= 2;
        r->md_code_line = xrealloc(r->md_code_line, cap);
        r->md_code_line_cap = cap;
    }
    memcpy(r->md_code_line + r->md_code_line_len, s, n);
    r->md_code_line_len += n;
    r->md_code_line[r->md_code_line_len] = '\0';
}

static int renderer_terminal_cols(void) {
    struct winsize ws;
    if (ioctl(STDOUT_FILENO, TIOCGWINSZ, &ws) == 0 && ws.ws_col > 0)
        return ws.ws_col;
    return 80;
}

static bool renderer_code_line_can_repaint(agent_token_renderer *r) {
    if (!r->use_color || r->capture || r->md_code_line_len == 0) return false;
    int cols = renderer_terminal_cols();
    size_t prefix_len = r->md_code_line_prefix ?
                        strlen(r->md_code_line_prefix) : 0;
    if (cols <= 1 || prefix_len + r->md_code_line_len >= (size_t)cols)
        return false;
    for (size_t i = 0; i < r->md_code_line_len; i++) {
        unsigned char c = (unsigned char)r->md_code_line[i];
        if (c == '\t' || c == 0x1b || c >= 0x80 || (c < 0x20 && c != '\r'))
            return false;
    }
    return true;
}

static void renderer_code_write_line_prefix(agent_token_renderer *r) {
    if (!r->md_code_line_prefix) return;
    if (r->use_color && r->md_code_line_prefix_color)
        renderer_write(r, r->md_code_line_prefix_color,
                       strlen(r->md_code_line_prefix_color));
    renderer_write(r, r->md_code_line_prefix,
                   strlen(r->md_code_line_prefix));
    if (r->use_color && r->md_code_line_prefix_color)
        renderer_write(r, "\x1b[0m", 4);
    r->color_open = false;
}

/* Run the syntax highlighter in silent mode to learn whether the already
 * streamed line would change if repainted, while preserving the multiline
 * comment state until the caller decides whether repaint is safe. */
static bool renderer_code_scan_line(agent_token_renderer *r,
                                    bool *final_ml_comment) {
    bool old_silent = r->md_syntax_silent;
    bool old_highlight = r->md_syntax_has_highlight;
    bool old_ml_comment = r->md_code_in_ml_comment;

    r->md_syntax_silent = true;
    r->md_syntax_has_highlight = false;
    renderer_syntax_emit_line(r, r->md_code_line, r->md_code_line_len);
    bool changed = r->md_syntax_has_highlight;
    *final_ml_comment = r->md_code_in_ml_comment;

    r->md_code_in_ml_comment = old_ml_comment;
    r->md_syntax_silent = old_silent;
    r->md_syntax_has_highlight = old_highlight;
    return changed;
}

/* Code is shown as soon as bytes arrive.  At end-of-line we can cheaply
 * replace only that terminal row with syntax-highlighted text, but only for
 * simple one-row ASCII lines; long, tabbed, escaped, or UTF-8 lines are left
 * as streamed and only advance the highlighter state. */
static void renderer_code_emit_buffered_line(agent_token_renderer *r,
                                             bool with_newline) {
    bool final_ml_comment = r->md_code_in_ml_comment;
    bool changed = renderer_code_scan_line(r, &final_ml_comment);
    bool repaint = changed && renderer_code_line_can_repaint(r);
    if (repaint) {
        agent_tail_capture frame = {
            .cap = 64 * (r->md_code_line_len +
                         (r->md_code_line_prefix ? strlen(r->md_code_line_prefix) : 0) + 1) + 256
        };
        agent_tail_capture *capture = r->capture;
        r->capture = &frame;
        renderer_reset_color(r);
        renderer_write(r, "\r\x1b[0K", 5);
        renderer_code_write_line_prefix(r);
        renderer_syntax_emit_line(r, r->md_code_line, r->md_code_line_len);
        r->capture = capture;
        size_t len;
        char *text = agent_tail_capture_take(&frame, &len);
        renderer_write(r, text, len);
        free(text);
    } else {
        r->md_code_in_ml_comment = final_ml_comment;
    }
    r->md_code_line_len = 0;
    if (with_newline) {
        renderer_write_plain_byte(r, '\n');
        r->wrote_visible_output = true;
        r->last_output_newline = true;
        r->md_code_line_start = true;
    }
}

static void renderer_code_byte(agent_token_renderer *r, char c) {
    if (c == '\n') {
        renderer_code_emit_buffered_line(r, true);
        return;
    }
    renderer_code_line_append(r, &c, 1);
    renderer_write_plain_byte(r, c);
    if (c != ' ' && c != '\t' && c != '\r') r->md_code_line_start = false;
}

static void renderer_code_emit_backtick_literals(agent_token_renderer *r,
                                                 size_t count) {
    for (size_t i = 0; i < count; i++) renderer_code_byte(r, '`');
}

static void renderer_code_begin(agent_token_renderer *r) {
    renderer_reset_color(r);
    r->md_code_block = true;
    r->md_inline_code = false;
    r->md_fence_info = true;
    r->md_code_line_start = true;
    r->md_code_in_ml_comment = false;
    r->md_syntax = agent_syntax_for_lang(NULL);
    r->md_fence_lang_len = 0;
    r->md_fence_lang[0] = '\0';
    r->md_code_line_prefix = NULL;
    r->md_code_line_prefix_color = NULL;
    r->md_code_highlight_upto = false;
    r->md_code_line_len = 0;
}

static void renderer_code_stream_begin(agent_token_renderer *r,
                                       const agent_syntax *syntax) {
    renderer_reset_color(r);
    r->md_code_block = true;
    r->md_inline_code = false;
    r->md_fence_info = false;
    r->md_code_line_start = true;
    r->md_code_in_ml_comment = false;
    r->md_syntax = syntax ? syntax : agent_syntax_for_lang(NULL);
    r->md_fence_lang_len = 0;
    r->md_fence_lang[0] = '\0';
    r->md_code_line_prefix = NULL;
    r->md_code_line_prefix_color = NULL;
    r->md_code_highlight_upto = false;
    r->md_code_line_len = 0;
}

static void renderer_code_stream_set_prefix(agent_token_renderer *r,
                                            const char *prefix,
                                            const char *color) {
    r->md_code_line_prefix = prefix;
    r->md_code_line_prefix_color = color;
}

static void renderer_code_stream_set_upto_marker(agent_token_renderer *r,
                                                 bool enabled) {
    r->md_code_highlight_upto = enabled;
}

static void renderer_code_end(agent_token_renderer *r) {
    bool only_space = true;
    for (size_t i = 0; i < r->md_code_line_len; i++) {
        if (r->md_code_line[i] != ' ' && r->md_code_line[i] != '\t' &&
            r->md_code_line[i] != '\r') {
            only_space = false;
            break;
        }
    }
    if (r->md_code_line_len && !only_space)
        renderer_code_emit_buffered_line(r, false);
    else
        r->md_code_line_len = 0;
    r->md_code_block = false;
    r->md_inline_code = false;
    r->md_fence_info = false;
    r->md_code_line_start = true;
    r->md_code_in_ml_comment = false;
    r->md_syntax = NULL;
    r->md_fence_lang_len = 0;
    r->md_fence_lang[0] = '\0';
    r->md_code_line_prefix = NULL;
    r->md_code_line_prefix_color = NULL;
}

/* Tool visualization and redirected output bypass Markdown formatting. */
static void renderer_markdown_clear_pending(agent_token_renderer *r) {
    r->md_pending = AGENT_MD_PENDING_NONE;
    r->md_pending_len = 0;
}

static bool renderer_markdown_inline_pair(agent_token_renderer *r, size_t *delimiter) {
    size_t n = r->md_inline_len, open = 1, close = 0;
    char ch = r->md_inline[0];
    while (open < n && r->md_inline[open] == ch) open++;
    while (close < n && r->md_inline[n - close - 1] == ch) close++;
    *delimiter = open;
    if (open > 2 || close != open || n <= open + close) return false;
    if (ch == '*') {
        if (isspace((unsigned char)r->md_inline[open]) ||
            isspace((unsigned char)r->md_inline[n - close - 1])) return false;
        size_t escapes = 0, pos = n - close;
        while (pos && r->md_inline[--pos] == '\\') escapes++;
        if (escapes & 1) return false;
    }
    return true;
}

static void renderer_markdown_inline_flush(agent_token_renderer *r, bool format) {
    size_t n = r->md_inline_len, delimiter = 0;
    if (!n) return;
    bool paired = format && renderer_markdown_inline_pair(r, &delimiter);
    bool code = r->md_inline[0] == '`' && paired;
    r->md_inline_code = code;
    r->md_bold = paired && !code && delimiter == 2;
    r->md_italic = paired && !code && delimiter == 1;
    size_t from = paired ? delimiter : 0, to = paired ? n - delimiter : n;
    for (size_t i = from; i < to; i++) {
        if (!code && r->md_inline[i] == '\\' && i + 1 < to &&
            ispunct((unsigned char)r->md_inline[i + 1])) i++;
        renderer_write_char_raw(r, r->md_inline[i]);
    }
    r->md_inline_len = 0;
    r->md_inline_code = r->md_bold = r->md_italic = false;
    renderer_reset_color(r);
}

static void renderer_hint_flush_prefix(agent_token_renderer *r) {
    for (size_t i = 0; i < r->md_hint_prefix_len; i++)
        renderer_write_char_raw(r, r->md_hint_prefix[i]);
    r->md_hint_prefix_len = 0;
}

static void renderer_hint_end(agent_token_renderer *r) {
    renderer_hint_flush_prefix(r);
    if (r->md_hint) renderer_reset_color(r);
    r->md_hint = false;
    r->md_line_started = false;
}

static void renderer_markdown_emit_pending_literals(agent_token_renderer *r) {
    renderer_hint_flush_prefix(r);
    renderer_markdown_inline_flush(r, false);
    if (r->md_escape) {
        renderer_write_char_raw(r, '\\');
        r->md_escape = false;
    }
    size_t count = r->md_pending_len;
    renderer_markdown_clear_pending(r);
    if (r->md_code_block) renderer_code_emit_backtick_literals(r, count);
    else for (size_t i = 0; i < count; i++) renderer_write_char_raw(r, '`');
}

static void renderer_markdown_commit_backticks(agent_token_renderer *r) {
    size_t count = r->md_pending_len;
    renderer_markdown_clear_pending(r);
    if (count >= 3) {
        for (size_t i = 0; i < count; i++) renderer_write_plain_byte(r, '`');
        if (r->md_code_block) renderer_code_end(r);
        else renderer_code_begin(r);
    } else if (r->md_code_block) {
        renderer_code_emit_backtick_literals(r, count);
    }
}

/* Plain text streams immediately. An ambiguous inline span is held until its
 * closing delimiter, a newline, or 4 KiB; without a pair it is printed literally.
 * Code fences keep their existing line-at-a-time streaming highlighter. */
static void renderer_markdown_feed(agent_token_renderer *r, char c) {
    if (r->md_fence_info) {
        if (c == '\n') {
            if (r->md_code_block) {
                r->md_fence_lang[r->md_fence_lang_len] = '\0';
                r->md_syntax = agent_syntax_for_lang(r->md_fence_lang);
            }
            renderer_write_plain_byte(r, '\n');
            r->md_fence_info = false;
        } else if (r->md_code_block) {
            unsigned char uc = (unsigned char)c;
            if (r->md_fence_lang_len + 1 < sizeof(r->md_fence_lang) &&
                (isalnum(uc) || c == '_' || c == '-' || c == '+' || c == '#'))
                r->md_fence_lang[r->md_fence_lang_len++] = c;
            renderer_write_plain_byte(r, c);
        }
        return;
    }
    if (r->md_pending == AGENT_MD_PENDING_BACKTICK) {
        if (c == '`') { r->md_pending_len++; return; }
        renderer_markdown_commit_backticks(r);
        renderer_markdown_feed(r, c);
        return;
    }
    if (r->md_code_block) {
        if (c == '`' && r->md_code_line_start) {
            r->md_pending = AGENT_MD_PENDING_BACKTICK;
            r->md_pending_len = 1;
        } else renderer_code_byte(r, c);
        return;
    }
    if (r->md_inline_len) {
        size_t delimiter;
        if (c != r->md_inline[0] && renderer_markdown_inline_pair(r, &delimiter)) {
            renderer_markdown_inline_flush(r, true);
            renderer_markdown_feed(r, c);
            return;
        }
        size_t n = r->md_inline_len, run = 0;
        while (run < n && r->md_inline[run] == r->md_inline[0]) run++;
        if (run == n && c != r->md_inline[0]) {
            if (r->md_inline[0] == '`' && run >= 3) {
                r->md_inline_len = 0;
                for (size_t i = 0; i < run; i++) renderer_write_plain_byte(r, '`');
                renderer_code_begin(r);
                renderer_markdown_feed(r, c);
                return;
            }
            if (isspace((unsigned char)c) || run > 2) {
                renderer_markdown_inline_flush(r, false);
                renderer_markdown_feed(r, c);
                return;
            }
        }
        if (c == '\n' || r->md_inline_len == sizeof(r->md_inline)) {
            renderer_markdown_inline_flush(r, false);
            renderer_markdown_feed(r, c);
            return;
        }
        r->md_inline[r->md_inline_len++] = c;
        return;
    }
    if (r->md_escape) {
        r->md_escape = false;
        if (ispunct((unsigned char)c)) { renderer_write_char_raw(r, c); return; }
        renderer_write_char_raw(r, '\\');
    }
    if (c == '\\') { r->md_escape = true; return; }
    if (c == '*' || c == '`') {
        r->md_inline[0] = c;
        r->md_inline_len = 1;
        return;
    }
    renderer_write_char_raw(r, c);
}

static void renderer_markdown_finish(agent_token_renderer *r) {
    renderer_hint_flush_prefix(r);
    renderer_markdown_inline_flush(r, true);
    /* A closing code fence can be the final bytes of the assistant reply.  In
     * that case no following character arrives to force the pending backticks
     * through the normal streaming path, so commit a full fence here instead of
     * leaking the literal ``` marker to the terminal. */
    if (r->md_pending == AGENT_MD_PENDING_BACKTICK && r->md_pending_len >= 3)
        renderer_markdown_commit_backticks(r);
    else
        renderer_markdown_emit_pending_literals(r);
    if (r->md_code_block && r->md_code_line_len)
        renderer_code_emit_buffered_line(r, false);
    r->md_bold = false;
    r->md_italic = false;
    r->md_inline_code = false;
    r->md_code_block = false;
    r->md_fence_info = false;
    r->md_code_line_start = false;
    r->md_code_in_ml_comment = false;
    r->md_syntax = NULL;
    r->md_fence_lang_len = 0;
    r->md_fence_lang[0] = '\0';
    r->md_code_line_prefix = NULL;
    r->md_code_line_prefix_color = NULL;
    r->md_code_highlight_upto = false;
    free(r->md_code_line);
    r->md_code_line = NULL;
    r->md_code_line_len = 0;
    r->md_code_line_cap = 0;
    renderer_hint_end(r);
}

static void renderer_write_char(agent_token_renderer *r, char c) {
    if (r->chatlog && !r->in_think) chatlog_byte(r->chatlog, "agent", (unsigned char)c);
    if (r->log_only) return;
    if (!r->format_markdown || r->in_think) {
        renderer_markdown_emit_pending_literals(r);
        renderer_hint_end(r);
        renderer_write_char_raw(r, c);
        return;
    }
    /* Recognize only the advertised hint marker at a prose line boundary.
     * Hold at most that short prefix; ordinary text still streams immediately.
     * Explicit quote lines continue the aside. No width-dependent repainting. */
    if (r->use_color && !r->md_line_started && !r->md_code_block &&
        !r->md_fence_info && !r->md_inline_len && !r->md_escape &&
        r->md_pending == AGENT_MD_PENDING_NONE) {
        const char *prefix = r->md_hint ? "> " : "> **Hint:**";
        if (c == prefix[r->md_hint_prefix_len]) {
            r->md_hint_prefix[r->md_hint_prefix_len++] = c;
            if (prefix[r->md_hint_prefix_len]) return;
            bool continuation = r->md_hint;
            r->md_hint_prefix_len = 0;
            r->md_hint = true;
            r->md_line_started = true;
            renderer_reset_color(r);
            const char rule[] = "\x1b[38;5;30m\xe2\x94\x82 \x1b[0m";
            renderer_write(r, rule, sizeof(rule) - 1);
            r->wrote_visible_output = true;
            r->last_output_newline = false;
            if (!continuation) {
                const char label[] = "\x1b[1;97;48;5;23m Hint ";
                renderer_write(r, label, sizeof(label) - 1);
                renderer_reset_color(r);
            }
            return;
        }
        if (r->md_hint) renderer_reset_color(r);
        r->md_hint = false;
        size_t n = r->md_hint_prefix_len;
        r->md_hint_prefix_len = 0;
        for (size_t i = 0; i < n; i++)
            renderer_markdown_feed(r, r->md_hint_prefix[i]);
    }
    r->md_line_started = c != '\n';
    renderer_markdown_feed(r, c);
}

/* Render assistant text while hiding <think> tags and dimming thinking text.
 * The function is also responsible for not prematurely emitting a partial
 * control tag split across model tokens. */
static void renderer_process(agent_token_renderer *r, const char *text, size_t len, bool finish) {
    const char *think_open = "<think>";
    const char *think_close = "</think>";
    size_t total = r->pending_len + len;
    char *buf = xmalloc(total ? total : 1);
    if (r->pending_len) memcpy(buf, r->pending, r->pending_len);
    if (len) memcpy(buf + r->pending_len, text, len);
    r->pending_len = 0;

    size_t i = 0;
    while (i < total) {
        const char *cur = buf + i;
        size_t rem = total - i;
        if (bytes_has_prefix(cur, rem, think_open)) {
            renderer_hint_end(r);
            r->in_think = true;
            i += strlen(think_open);
            continue;
        }
        if (bytes_has_prefix(cur, rem, think_close)) {
            renderer_hint_end(r);
            r->in_think = false;
            renderer_reset_color(r);
            if (!r->last_output_newline) renderer_write(r, "\n", 1);
            renderer_write(r, "\n", 1);
            r->last_output_newline = true;
            i += strlen(think_close);
            continue;
        }
        if (!finish && cur[0] == '<' &&
            (bytes_is_partial_prefix(cur, rem, think_open) ||
             bytes_is_partial_prefix(cur, rem, think_close)))
        {
            if (rem < sizeof(r->pending)) {
                memcpy(r->pending, cur, rem);
                r->pending_len = rem;
            }
            break;
        }
        renderer_write_char(r, cur[0]);
        i++;
    }
    free(buf);
}

static void renderer_flush(agent_token_renderer *r) {
    if (r->format_thinking) {
        renderer_process(r, NULL, 0, true);
    }
    renderer_markdown_finish(r);
    renderer_flush_utf8(r);
    renderer_reset_color(r);
}

static void renderer_finish(agent_token_renderer *r) {
    renderer_flush(r);
    if (r->wrote_visible_output) {
        if (!r->last_output_newline) renderer_write(r, "\n", 1);
        renderer_write(r, "\n", 1);
        r->last_output_newline = true;
    }
}

static void renderer_color(agent_token_renderer *r, const char *seq) {
    renderer_markdown_emit_pending_literals(r);
    renderer_hint_end(r);
    renderer_flush_utf8(r);
    bool reset = !seq || !seq[0] || !strcmp(seq, "\x1b[0m");
    if (r->use_color && seq && seq[0]) renderer_write(r, seq, strlen(seq));
    r->color_open = r->use_color && !reset;
}

static void renderer_plain(agent_token_renderer *r, const char *s, size_t n) {
    renderer_markdown_emit_pending_literals(r);
    renderer_hint_end(r);
    renderer_flush_utf8(r);
    renderer_write(r, s, n);
    if (n) r->wrote_visible_output = true;
    if (n) r->last_output_newline = s[n - 1] == '\n';
}

/* ============================================================================
 * Streaming Tool Visualization
 * ============================================================================
 *
 * Tool calls are parsed for execution later, but they are also visualized while
 * the model is still sampling.  This state machine suppresses raw Qwen tool and
 * prints compact, tool-specific progress such as "$ command" or
 * "Reading file 1:500...".
 */

static bool streq_any(const char *s, const char *a, const char *b,
                      const char *c, const char *d) {
    return (a && !strcmp(s, a)) || (b && !strcmp(s, b)) ||
           (c && !strcmp(s, c)) || (d && !strcmp(s, d));
}

static agent_tool_param_kind agent_tool_param_kind_for(const char *tool, const char *param) {
    if (!tool) tool = "";
    if (!param) param = "";
    if (!strcmp(tool, "bash") && !strcmp(param, "command"))
        return AGENT_TOOL_PARAM_BASH_COMMAND;
    if (!strcmp(tool, "edit") && !strcmp(param, "old"))
        return AGENT_TOOL_PARAM_DIFF_OLD;
    if (!strcmp(tool, "edit") && !strcmp(param, "new"))
        return AGENT_TOOL_PARAM_DIFF_NEW;
    if (streq_any(param, "path", "file", "filename", NULL))
        return AGENT_TOOL_PARAM_PATH;
    if (streq_any(param, "line", "start_line", "end_line", "offset") ||
        streq_any(param, "start", "end", "count", "max_lines") ||
        streq_any(param, "timeout_sec", "refresh_sec", NULL, NULL))
        return AGENT_TOOL_PARAM_OFFSET;
    if (streq_any(param, "content", "text", NULL, NULL))
        return AGENT_TOOL_PARAM_CONTENT;
    return AGENT_TOOL_PARAM_NORMAL;
}

static const char *agent_tool_param_color(agent_tool_param_kind kind) {
    switch (kind) {
    case AGENT_TOOL_PARAM_PATH: return "\x1b[32m";
    case AGENT_TOOL_PARAM_OFFSET: return "\x1b[33m";
    case AGENT_TOOL_PARAM_CONTENT: return "\x1b[34m";
    case AGENT_TOOL_PARAM_DIFF_OLD: return "\x1b[31m";
    case AGENT_TOOL_PARAM_DIFF_NEW: return "\x1b[32m";
    case AGENT_TOOL_PARAM_BASH_COMMAND: return "\x1b[1;36m";
    default: return "\x1b[37m";
    }
}

static void agent_tool_viz_write(agent_stream_renderer *sr, const char *s, size_t n) {
    renderer_plain(sr->renderer, s, n);
    for (size_t i = 0; i < n; i++) sr->viz.last_output_newline = s[i] == '\n';
}

static void agent_tool_viz_puts(agent_stream_renderer *sr, const char *s) {
    agent_tool_viz_write(sr, s, strlen(s));
}

static void agent_tool_viz_start(agent_stream_renderer *sr) {
    agent_tool_visualizer *v = &sr->viz;
    agent_token_renderer *r = sr->renderer;
    renderer_markdown_finish(r);
    renderer_flush_utf8(r);
    if (r->color_open) renderer_reset_color(r);
    memset(v, 0, sizeof(*v));
    v->active = true;
    v->at_line_start = true;
    v->last_output_newline = true;
    if (!r->last_output_newline) agent_tool_viz_puts(sr, "\n");
}

static void agent_tool_viz_line_prefix(agent_stream_renderer *sr) {
    agent_tool_visualizer *v = &sr->viz;
    if (!v->last_output_newline) agent_tool_viz_puts(sr, "\n");
    agent_tool_viz_puts(sr, "🛠️ ");
    v->at_line_start = false;
}

static const char *agent_tool_viz_prefix(const char *name) {
    if (!strcmp(name, "bash")) return "$ ";
    if (!strcmp(name, "read")) return "read ";
    if (!strcmp(name, "write")) return "write ";
    if (!strcmp(name, "edit")) return "edit ";
    if (!strcmp(name, "search")) return "search ";
    if (!strcmp(name, "google_search")) return "google ";
    if (!strcmp(name, "visit_page")) return "visit ";
    return NULL;
}

static void agent_tool_viz_tool(agent_stream_renderer *sr, const char *name) {
    agent_tool_visualizer *v = &sr->viz;
    if (v->tool_announced && !strcmp(v->tool_name, name)) return;
    if (v->tool_announced && !v->last_output_newline) agent_tool_viz_puts(sr, "\n");
    snprintf(v->tool_name, sizeof(v->tool_name), "%s", name ? name : "tool");
    v->tool_announced = true;
    v->read_style = !strcmp(v->tool_name, "read");
    agent_tool_viz_line_prefix(sr);
    if (v->read_style) {
        renderer_color(sr->renderer, "\x1b[1;37m");
        agent_tool_viz_puts(sr, "Reading ");
        renderer_color(sr->renderer, "\x1b[32m");
        v->read_prefix_rendered = true;
        return;
    }
    renderer_color(sr->renderer, !strcmp(v->tool_name, "bash") ?
                                "\x1b[1;36m" : "\x1b[1;37m");
    const char *prefix = agent_tool_viz_prefix(v->tool_name);
    if (prefix) {
        agent_tool_viz_puts(sr, prefix);
    } else {
        agent_tool_viz_puts(sr, v->tool_name);
        agent_tool_viz_puts(sr, " ");
    }
    renderer_color(sr->renderer, "\x1b[0m");
}

static void agent_tool_viz_append(char *dst, size_t cap, char c) {
    size_t len = strlen(dst);
    if (len + 1 >= cap) return;
    dst[len] = c;
    dst[len + 1] = '\0';
}

static void agent_tool_viz_read_value_byte(agent_stream_renderer *sr, char c) {
    agent_tool_visualizer *v = &sr->viz;
    if (!strcmp(v->param_name, "path")) {
        agent_tool_viz_append(v->read_path, sizeof(v->read_path), c);
        if (v->read_prefix_rendered) agent_tool_viz_write(sr, &c, 1);
    } else if (!strcmp(v->param_name, "start_line")) {
        agent_tool_viz_append(v->read_start, sizeof(v->read_start), c);
    } else if (!strcmp(v->param_name, "max_lines")) {
        agent_tool_viz_append(v->read_max, sizeof(v->read_max), c);
    } else if (!strcmp(v->param_name, "whole")) {
        agent_tool_viz_append(v->read_whole, sizeof(v->read_whole), c);
    }
}

static void agent_tool_viz_render_read(agent_stream_renderer *sr) {
    agent_tool_visualizer *v = &sr->viz;
    if (!v->read_style || v->read_line_rendered) return;

    if (!v->read_prefix_rendered) {
        agent_tool_viz_line_prefix(sr);
        renderer_color(sr->renderer, "\x1b[1;37m");
        agent_tool_viz_puts(sr, "Reading ");
        renderer_color(sr->renderer, "\x1b[32m");
        agent_tool_viz_puts(sr, v->read_path[0] ? v->read_path : "<unknown>");
    } else if (!v->read_path[0]) {
        renderer_color(sr->renderer, "\x1b[32m");
        agent_tool_viz_puts(sr, "<unknown>");
    }
    renderer_color(sr->renderer, "\x1b[33m");
    bool whole = agent_parse_bool_default(v->read_whole, false);
    if (whole && (!v->read_start[0] || !strcmp(v->read_start, "1"))) {
        agent_tool_viz_puts(sr, " (whole file)");
    } else if (whole) {
        agent_tool_viz_puts(sr, " ");
        agent_tool_viz_puts(sr, v->read_start);
        agent_tool_viz_puts(sr, ":EOF");
    } else {
        agent_tool_viz_puts(sr, " ");
        agent_tool_viz_puts(sr, v->read_start[0] ? v->read_start : "1");
        agent_tool_viz_puts(sr, ":");
        agent_tool_viz_puts(sr, v->read_max[0] ? v->read_max : "500");
    }
    renderer_color(sr->renderer, "\x1b[1;37m");
    agent_tool_viz_puts(sr, "...");
    renderer_color(sr->renderer, "\x1b[0m");
    agent_tool_viz_puts(sr, "\n");
    v->read_line_rendered = true;
}

static bool agent_tool_viz_param_is_code_body(agent_tool_visualizer *v) {
    if (!strcmp(v->tool_name, "write") &&
        v->param_kind == AGENT_TOOL_PARAM_CONTENT)
        return true;
    if (!strcmp(v->tool_name, "edit") &&
        (v->param_kind == AGENT_TOOL_PARAM_DIFF_OLD ||
         v->param_kind == AGENT_TOOL_PARAM_DIFF_NEW ||
         v->param_kind == AGENT_TOOL_PARAM_CONTENT))
        return true;
    return false;
}

static const char *agent_tool_viz_diff_prefix(agent_tool_param_kind kind,
                                              const char **color) {
    if (color) *color = NULL;
    const char *prefix = NULL;
    if (kind == AGENT_TOOL_PARAM_DIFF_OLD) {
        prefix = "- ";
        if (color) *color = "\x1b[31m";
    } else if (kind == AGENT_TOOL_PARAM_DIFF_NEW) {
        prefix = "+ ";
        if (color) *color = "\x1b[32m";
    }
    return prefix;
}

static void agent_tool_viz_code_prefix(agent_stream_renderer *sr) {
    agent_tool_visualizer *v = &sr->viz;
    if (!v->at_line_start) return;
    const char *color = NULL;
    const char *prefix = agent_tool_viz_diff_prefix(v->param_kind, &color);
    if (!prefix) return;
    renderer_color(sr->renderer, color);
    renderer_write(sr->renderer, prefix, strlen(prefix));
    renderer_color(sr->renderer, "\x1b[0m");
    sr->renderer->wrote_visible_output = true;
    sr->renderer->last_output_newline = false;
    v->last_output_newline = false;
    v->at_line_start = false;
}

static void agent_tool_viz_code_begin(agent_stream_renderer *sr) {
    agent_tool_visualizer *v = &sr->viz;
    const agent_syntax *syntax = agent_syntax_for_path(v->tool_path);
    renderer_code_stream_begin(sr->renderer, syntax);
    renderer_code_stream_set_upto_marker(sr->renderer,
        !strcmp(v->tool_name, "edit") &&
        v->param_kind == AGENT_TOOL_PARAM_DIFF_OLD);
    v->code_param_active = true;
    if (v->param_kind == AGENT_TOOL_PARAM_DIFF_OLD ||
        v->param_kind == AGENT_TOOL_PARAM_DIFF_NEW)
    {
        const char *color = NULL;
        const char *prefix = agent_tool_viz_diff_prefix(v->param_kind, &color);
        /* Diff prefixes are terminal UI, not code.  Keep them outside the
         * syntax buffer so a later row repaint preserves their red/green color
         * while highlighting only the actual edited line. */
        renderer_code_stream_set_prefix(sr->renderer, prefix, color);
        agent_tool_viz_code_prefix(sr);
    }
}

static void agent_tool_viz_code_end(agent_stream_renderer *sr) {
    agent_tool_visualizer *v = &sr->viz;
    if (!v->code_param_active) return;
    renderer_code_end(sr->renderer);
    v->code_param_active = false;
    v->at_line_start = true;
    v->last_output_newline = sr->renderer->last_output_newline;
}

static void agent_tool_viz_code_byte(agent_stream_renderer *sr, char c) {
    agent_tool_visualizer *v = &sr->viz;
    agent_tool_viz_code_prefix(sr);
    renderer_code_byte(sr->renderer, c);
    v->last_output_newline = c == '\n';
    v->at_line_start = c == '\n';
}

static void agent_tool_viz_param_begin(agent_stream_renderer *sr, const char *name) {
    agent_tool_visualizer *v = &sr->viz;
    if (!v->tool_announced && sr->parser->current.name)
        agent_tool_viz_tool(sr, sr->parser->current.name);
    snprintf(v->param_name, sizeof(v->param_name), "%s", name ? name : "");
    v->param_kind = agent_tool_param_kind_for(v->tool_name, v->param_name);
    v->param_active = true;
    v->param_end_len = 0;

    if (v->read_style) return;

    if (v->param_kind == AGENT_TOOL_PARAM_DIFF_OLD ||
        v->param_kind == AGENT_TOOL_PARAM_DIFF_NEW)
    {
        if (!v->last_output_newline) agent_tool_viz_puts(sr, "\n");
        v->at_line_start = true;
        agent_tool_viz_code_begin(sr);
        return;
    }

    if (v->param_kind == AGENT_TOOL_PARAM_CONTENT) {
        if (!v->last_output_newline) agent_tool_viz_puts(sr, "\n");
        if (strcmp(v->tool_name, "write")) {
            renderer_color(sr->renderer, "\x1b[1;37m");
            agent_tool_viz_puts(sr, v->param_name);
            agent_tool_viz_puts(sr, ":\n");
        }
        v->at_line_start = true;
        if (agent_tool_viz_param_is_code_body(v)) {
            agent_tool_viz_code_begin(sr);
        } else {
            renderer_color(sr->renderer, "\x1b[34m");
        }
        return;
    }

    if (v->param_kind != AGENT_TOOL_PARAM_BASH_COMMAND) {
        if (!v->at_line_start) agent_tool_viz_puts(sr, " ");
        renderer_color(sr->renderer, "\x1b[1;37m");
        agent_tool_viz_puts(sr, v->param_name);
        agent_tool_viz_puts(sr, "=");
    } else {
        renderer_color(sr->renderer, agent_tool_param_color(AGENT_TOOL_PARAM_BASH_COMMAND));
        return;
    }
    renderer_color(sr->renderer, agent_tool_param_color(v->param_kind));
}

static void agent_tool_viz_param_end(agent_stream_renderer *sr) {
    agent_tool_visualizer *v = &sr->viz;
    v->param_end_len = 0;
    if (v->code_param_active) agent_tool_viz_code_end(sr);
    if (!v->read_style) renderer_color(sr->renderer, "\x1b[0m");
    v->param_active = false;
    v->param_name[0] = '\0';
}

static void agent_tool_viz_param_raw_byte(agent_stream_renderer *sr, char c) {
    agent_tool_visualizer *v = &sr->viz;
    if (v->read_style) {
        agent_tool_viz_read_value_byte(sr, c);
        return;
    }
    if (v->param_kind == AGENT_TOOL_PARAM_PATH) {
        agent_tool_viz_append(v->tool_path, sizeof(v->tool_path), c);
    }
    if (v->code_param_active) {
        agent_tool_viz_code_byte(sr, c);
        return;
    }
    if (v->param_kind == AGENT_TOOL_PARAM_BASH_COMMAND) {
        agent_tool_viz_write(sr, &c, 1);
        v->at_line_start = c == '\n';
        return;
    }
    if (v->param_kind == AGENT_TOOL_PARAM_DIFF_OLD ||
        v->param_kind == AGENT_TOOL_PARAM_DIFF_NEW)
    {
        agent_tool_viz_code_begin(sr);
        agent_tool_viz_code_byte(sr, c);
        return;
    }
    agent_tool_viz_write(sr, &c, 1);
    v->at_line_start = c == '\n';
}

static void agent_tool_viz_restore_param_color(agent_stream_renderer *sr) {
    agent_tool_visualizer *v = &sr->viz;
    if (!v->active || !v->param_active || v->read_style) return;
    renderer_color(sr->renderer, agent_tool_param_color(v->param_kind));
}

/* Stream one Qwen tool parameter byte into the visualizer.  The visualizer must not
 * wait for the whole parameter: large write/edit contents should show progress
 * as the model emits them, while still detecting the closing parameter tag. */
static void agent_tool_viz_param_value_byte(agent_stream_renderer *sr, char c) {
    agent_tool_visualizer *v = &sr->viz;

    if (v->param_end_len || c == '<') {
        if (v->param_end_len == sizeof(v->param_end_tail)) {
            size_t keep = v->param_end_len;
            v->param_end_len = 0;
            for (size_t i = 0; i < keep; i++)
                agent_tool_viz_param_raw_byte(sr, v->param_end_tail[i]);
            if (c != '<') {
                agent_tool_viz_param_raw_byte(sr, c);
                return;
            }
        }
        if (v->param_end_len < sizeof(v->param_end_tail))
            v->param_end_tail[v->param_end_len++] = c;
        bool complete = false;
        if (agent_qwen_tool_parameter_close_tail(v->param_end_tail, v->param_end_len, &complete)) {
            if (complete) agent_tool_viz_param_end(sr);
            return;
        }
        size_t keep = v->param_end_len;
        v->param_end_len = 0;
        for (size_t i = 0; i < keep; i++)
            agent_tool_viz_param_raw_byte(sr, v->param_end_tail[i]);
        return;
    }
    agent_tool_viz_param_raw_byte(sr, c);
}

static void agent_tool_viz_finish(agent_stream_renderer *sr, const char *status) {
    agent_tool_visualizer *v = &sr->viz;
    if (!v->active) return;
    if (v->param_active) agent_tool_viz_param_end(sr);
    if (!status || !status[0]) agent_tool_viz_render_read(sr);
    if (status && status[0]) {
        if (!v->last_output_newline) agent_tool_viz_puts(sr, "\n");
        renderer_color(sr->renderer, "\x1b[90m");
        agent_tool_viz_puts(sr, status);
        renderer_color(sr->renderer, "\x1b[0m");
    }
    if (!v->last_output_newline) agent_tool_viz_puts(sr, "\n");
    v->active = false;
}

static void agent_tool_viz_dump_invalid_qwen_tool(agent_stream_renderer *sr) {
    agent_tool_visualizer *v = &sr->viz;
    if (!v->active) return;

    /* The normal path hides Qwen tool and paints a friendly semantic projection.  If
     * parsing fails, show the exact bytes we rejected so the next fix is based
     * on evidence instead of guessing from the projection. */
    if (v->param_active) {
        v->param_active = false;
        v->param_end_len = 0;
        v->param_name[0] = '\0';
    }
    if (!v->last_output_newline) agent_tool_viz_puts(sr, "\n");
    renderer_color(sr->renderer, "\x1b[1;31m");
    if (sr->parser->raw && sr->parser->raw_len) {
        agent_tool_viz_write(sr, sr->parser->raw, sr->parser->raw_len);
    } else {
        agent_tool_viz_puts(sr, "<empty Qwen tool>");
    }
    renderer_color(sr->renderer, "\x1b[0m");
    if (!v->last_output_newline) agent_tool_viz_puts(sr, "\n");
}

static void agent_stream_finish_ignored_qwen_tool(agent_stream_renderer *sr, const char *detail) {
    const char *msg =
        detail && detail[0] ? detail :
        "tool calling is not allowed inside <think></think>";
    sr->qwen_tool_in_think = true;
    sr->qwen_tool_in_think_reported = true;
    agent_trace(sr->renderer->worker, "qwen_tool ignored inside thinking: %s", msg);
    if (!sr->renderer->last_output_newline)
        renderer_plain(sr->renderer, "\n", 1);
    renderer_color(sr->renderer, "\x1b[1;31m");
    renderer_plain(sr->renderer, "[tool call ignored: ", 20);
    renderer_plain(sr->renderer, msg, strlen(msg));
    renderer_plain(sr->renderer, "]\n", 2);
    renderer_color(sr->renderer, "\x1b[0m");
    agent_qwen_tool_parser_reset(sr->parser);
    sr->qwen_tool_active = false;
    sr->qwen_tool_ignored = false;
}

/* Mirror parser progress into the terminal visualizer.  Parser state is the
 * source of truth; this function only decides what the user should see. */
static void agent_stream_tool_events(agent_stream_renderer *sr) {
    agent_qwen_tool_parser *p = sr->parser;
    agent_tool_visualizer *v = &sr->viz;
    if (!v->tool_announced && p->current.name)
        agent_tool_viz_tool(sr, p->current.name);
    if (v->tool_announced && !p->current.name && !v->param_active) {
        agent_tool_viz_render_read(sr);
        if (!v->last_output_newline) agent_tool_viz_puts(sr, "\n");
        v->read_style = false;
        v->read_prefix_rendered = false;
        v->read_line_rendered = false;
        v->read_path[0] = '\0';
        v->read_start[0] = '\0';
        v->read_max[0] = '\0';
        v->read_whole[0] = '\0';
        v->tool_announced = false;
    }
    if (!v->param_active && p->state == AGENT_QWEN_TOOL_PARAM_VALUE && p->param_name)
        agent_tool_viz_param_begin(sr, p->param_name);
}

static void agent_stream_preflight_closed_param(agent_stream_renderer *sr) {
    if (!sr || sr->replay || sr->qwen_tool_ignored || sr->tool_preflight_error)
        return;
    agent_qwen_tool_parser *p = sr->parser;
    agent_tool_visualizer *v = &sr->viz;
    if (!p || !v->param_active || strcmp(v->param_name, "old") != 0)
        return;
    if (!p->current.name || strcmp(p->current.name, "edit") != 0)
        return;

    char err[256] = {0};
    if (agent_preflight_edit_old(sr->renderer->worker, &p->current,
                                 err, sizeof(err)))
        return;

    sr->tool_preflight_error = true;
    snprintf(sr->tool_preflight_error_msg, sizeof(sr->tool_preflight_error_msg),
             "edit old selector failed before new was generated: %.200s",
             err[0] ? err : "old text is not a unique match");
    agent_trace(sr->renderer->worker, "edit old preflight failed: %s",
                sr->tool_preflight_error_msg);
}

static void agent_stream_feed_qwen_tool_byte(agent_stream_renderer *sr, char c) {
    bool was_param = !sr->qwen_tool_ignored && sr->viz.param_active;
    agent_qwen_tool_feed(sr->parser, &c, 1);
    if (!sr->qwen_tool_ignored) {
        agent_stream_tool_events(sr);
        if (was_param) agent_tool_viz_param_value_byte(sr, c);
        if (was_param && sr->parser->state != AGENT_QWEN_TOOL_PARAM_VALUE &&
            sr->viz.param_active)
        {
            agent_stream_preflight_closed_param(sr);
            agent_tool_viz_param_end(sr);
        }
    }
    if (sr->parser->state == AGENT_QWEN_TOOL_DONE) {
        if (sr->qwen_tool_ignored) {
            agent_stream_finish_ignored_qwen_tool(
                sr, "tool calling is not allowed inside <think></think>");
        } else {
            agent_trace(sr->renderer->worker, "qwen_tool done calls=%d",
                        sr->parser->calls.len);
            agent_tool_viz_finish(sr, NULL);
            sr->qwen_tool_active = false;
        }
    } else if (sr->parser->state == AGENT_QWEN_TOOL_ERROR) {
        if (sr->qwen_tool_ignored) {
            agent_stream_finish_ignored_qwen_tool(
                sr, "malformed tool call inside <think></think>");
        } else {
            char status[220];
            snprintf(status, sizeof(status), "[invalid tool call: %s]\n",
                     sr->parser->error[0] ? sr->parser->error : "parse error");
            agent_trace(sr->renderer->worker, "qwen_tool error %s",
                        sr->parser->error[0] ? sr->parser->error : "parse error");
            agent_tool_viz_dump_invalid_qwen_tool(sr);
            agent_tool_viz_finish(sr, status);
            sr->qwen_tool_active = false;
        }
    }
}

/* Start a Qwen3.6 tool block once its complete opening marker is buffered. */
static void agent_stream_start_qwen_tool(agent_stream_renderer *sr, bool ignored) {
    sr->qwen_tool_active = true;
    sr->qwen_tool_ignored = ignored;
    if (ignored) sr->qwen_tool_in_think = true;
    sr->qwen_tool_start_len = 0;
    sr->post_think_gap = false;
    agent_trace(sr->renderer->worker, "qwen_tool start detected%s",
                ignored ? " inside thinking" : "");
    agent_qwen_tool_start(sr->parser);
    if (!ignored) {
        agent_tool_viz_start(sr);
        agent_stream_tool_events(sr);
    }
}

static void agent_stream_flush_start_tail(agent_stream_renderer *sr) {
    if (!sr->qwen_tool_start_len) return;
    sr->post_think_gap = false;
    for (size_t i = 0; i < sr->qwen_tool_start_len; i++) {
        renderer_write_char(sr->renderer, sr->qwen_tool_start_tail[i]);
    }
    sr->qwen_tool_start_len = 0;
}

static bool agent_stream_qwen_tool_start_match(const char *tail, size_t len,
                                          bool *complete) {
    static const char canonical[] = "<tool_call>";
    *complete = false;
    size_t canonical_len = sizeof(canonical) - 1;
    if (len <= canonical_len && memcmp(canonical, tail, len) == 0) {
        *complete = len == canonical_len;
        return true;
    }
    return false;
}

/* Route ordinary assistant bytes either to normal markdown rendering or into
 * the Qwen tool detector. Only <tool_call> opens a tool block; function and
 * parameter tags in prose or thinking are literal text. The opening marker
 * may be split across tokens. */
static void agent_stream_normal_byte(agent_stream_renderer *sr, char c) {
    static const char start[] = "<tool_call>";
    if (sr->parser->state == AGENT_QWEN_TOOL_ERROR) return;

    /* Qwen may emit blank lines after </think> before prose or a tool call. They are
     * visual gap between the hidden thinking phase and the real answer, and
     * printing them makes tool calls appear after odd empty lines.  We only
     * suppress whitespace in this very narrow post-thinking window; once the
     * first non-space byte arrives, normal rendering resumes. */
    if (sr->post_think_gap &&
        (c == ' ' || c == '\t' || c == '\r' || c == '\n'))
    {
        return;
    }

    if (sr->qwen_tool_start_len || c == start[0]) {
        if (sr->qwen_tool_start_len < sizeof(sr->qwen_tool_start_tail))
            sr->qwen_tool_start_tail[sr->qwen_tool_start_len++] = c;
        bool complete = false;
        if (agent_stream_qwen_tool_start_match(sr->qwen_tool_start_tail, sr->qwen_tool_start_len,
                                               &complete))
        {
            if (complete) {
                agent_stream_start_qwen_tool(sr, sr->in_think);
            }
            return;
        }
        if (sr->qwen_tool_start_len > 1 &&
            sr->qwen_tool_start_tail[sr->qwen_tool_start_len - 1] == start[0])
        {
            sr->post_think_gap = false;
            size_t flush = sr->qwen_tool_start_len - 1;
            for (size_t i = 0; i < flush; i++) {
                renderer_write_char(sr->renderer, sr->qwen_tool_start_tail[i]);
            }
            sr->qwen_tool_start_tail[0] = start[0];
            sr->qwen_tool_start_len = 1;
            return;
        }
        agent_stream_flush_start_tail(sr);
        return;
    }

    sr->post_think_gap = false;
    renderer_write_char(sr->renderer, c);
}

/* This is the single streaming display state machine for assistant output.  It
 * hides raw Qwen tool as soon as the tool_calls marker is complete, lets the Qwen tool
 * parser continue building executable calls, and paints semantic tool output
 * from parser state changes.  The sampled transcript remains unchanged: only
 * the terminal projection is rewritten. */
static void agent_stream_text(agent_stream_renderer *sr, const char *text, size_t len, bool finish) {
    const char *think_open = "<think>";
    const char *think_close = "</think>";
    size_t total = sr->pending_len + len;
    char *buf = xmalloc(total ? total : 1);
    if (sr->pending_len) memcpy(buf, sr->pending, sr->pending_len);
    if (len) memcpy(buf + sr->pending_len, text, len);
    sr->pending_len = 0;

    /* The UI may reset terminal attributes while redrawing the editable prompt
     * between generated chunks.  If a Qwen tool parameter is still streaming, make
     * each new token fragment self-contained by restoring the active parameter
     * color before visible bytes are projected.  This keeps the prompt normal
     * without sacrificing long write/edit content coloring. */
    if (len) agent_tool_viz_restore_param_color(sr);
    if (len && !sr->qwen_tool_active) renderer_restore_text_attrs(sr->renderer);

    size_t i = 0;
    while (i < total) {
        char *cur = buf + i;
        size_t rem = total - i;
        if (!sr->qwen_tool_active && bytes_has_prefix(cur, rem, think_open)) {
            agent_stream_flush_start_tail(sr);
            renderer_hint_end(sr->renderer);
            sr->post_think_gap = false;
            sr->in_think = true;
            sr->renderer->in_think = true;
            i += strlen(think_open);
            continue;
        }
        if (!sr->qwen_tool_active && bytes_has_prefix(cur, rem, think_close)) {
            agent_stream_flush_start_tail(sr);
            renderer_hint_end(sr->renderer);
            sr->in_think = false;
            sr->renderer->in_think = false;
            renderer_reset_color(sr->renderer);
            if (!sr->renderer->last_output_newline)
                renderer_write(sr->renderer, "\n", 1);
            renderer_write(sr->renderer, "\n", 1);
            sr->renderer->last_output_newline = true;
            sr->post_think_gap = true;
            i += strlen(think_close);
            continue;
        }
        if (!finish && !sr->qwen_tool_active && cur[0] == '<' &&
            (bytes_is_partial_prefix(cur, rem, think_open) ||
             bytes_is_partial_prefix(cur, rem, think_close)))
        {
            if (rem < sizeof(sr->pending)) {
                memcpy(sr->pending, cur, rem);
                sr->pending_len = rem;
            }
            break;
        }

        if (sr->qwen_tool_active) {
            agent_stream_feed_qwen_tool_byte(sr, cur[0]);
        } else if (sr->in_think) {
            /* Tool calls are executable only after thinking has closed.  Still
             * route thinking bytes through the Qwen tool start detector so an
             * accidental in-think tool stanza can be suppressed cleanly instead
             * of being shown as raw markup or, worse, executed. */
            agent_stream_normal_byte(sr, cur[0]);
        } else {
            agent_stream_normal_byte(sr, cur[0]);
        }
        i++;
    }
    free(buf);

    if (finish) {
        agent_stream_flush_start_tail(sr);
        sr->post_think_gap = false;
        if (sr->native_preview_active)
            agent_tool_viz_finish(sr, "[tool call interrupted]\n");
        if (sr->qwen_tool_active) {
            if (sr->qwen_tool_ignored) {
                agent_stream_finish_ignored_qwen_tool(
                    sr, "tool calling is not allowed inside <think></think>");
            } else {
                agent_tool_viz_finish(sr, sr->tool_preflight_error ?
                                      "[tool call stopped: edit old selector failed]\n" :
                                      "[tool call interrupted]\n");
                sr->qwen_tool_active = false;
            }
        }
        if (sr->qwen_tool_in_think && !sr->qwen_tool_in_think_reported) {
            agent_stream_finish_ignored_qwen_tool(
                sr, "tool calling is not allowed inside <think></think>");
        }
    }
}

static void agent_stream_native_text(agent_stream_renderer *sr, const char *text,
                                      size_t len, bool reasoning) {
    if (!reasoning) {
        agent_stream_text(sr, text, len, false);
        return;
    }
    /* Native channel tokens delimit reasoning. XML quoted inside it is literal. */
    agent_token_renderer *r = sr->renderer;
    if (len) renderer_restore_text_attrs(r);
    agent_chatlog *log = r->chatlog;
    r->chatlog = NULL;
    for (size_t i = 0; i < len; i++) renderer_write_char(r, text[i]);
    r->chatlog = log;
}

static void agent_inkling_preview_value(agent_stream_renderer *sr, const char *value) {
    for (const unsigned char *p = (const unsigned char *)value; *p; p++)
        if ((*p >= ' ' && *p != 0x7f) || *p == '\n' || *p == '\r' || *p == '\t')
            agent_tool_viz_param_raw_byte(sr, (char)*p);
}

/* Project native arguments while they arrive. Execution still requires the
 * validated, closed native call from inkling_tool_piece(). */
static void agent_inkling_preview_feed(agent_stream_renderer *sr, const buf *body) {
    if (!sr->native_preview_active || !body->len) return;
    const char *p = body->ptr + sr->native_preview_offset;
    const char *end = body->ptr + body->len;
    agent_tool_viz_restore_param_color(sr);
    while (p < end && sr->native_preview != AGENT_INKLING_PREVIEW_DONE) {
        if (sr->native_preview == AGENT_INKLING_PREVIEW_STRING) {
            if (*p == '"') {
                agent_tool_viz_param_end(sr);
                sr->native_preview = AGENT_INKLING_PREVIEW_SEPARATOR;
                p++;
            } else if (*p == '\\') {
                char *value = NULL;
                size_t n = json_decode_escape(p, end - p, &value);
                if (!n) break;
                agent_inkling_preview_value(sr, value);
                free(value);
                p += n;
            } else {
                if ((unsigned char)*p >= ' ' && *p != 0x7f)
                    agent_tool_viz_param_raw_byte(sr, *p);
                p++;
            }
            continue;
        }

        json_ws(&p);
        if (p == end) break;
        if (sr->native_preview == AGENT_INKLING_PREVIEW_OPEN) {
            if (*p++ != '{') break;
            sr->native_preview = AGENT_INKLING_PREVIEW_KEY;
        } else if (*p == '}') {
            p++;
            sr->native_preview = sr->native_preview_args ?
                AGENT_INKLING_PREVIEW_SEPARATOR : AGENT_INKLING_PREVIEW_DONE;
            sr->native_preview_args = false;
        } else if (sr->native_preview == AGENT_INKLING_PREVIEW_SEPARATOR) {
            if (*p != ',') break;
            p++;
            sr->native_preview = AGENT_INKLING_PREVIEW_KEY;
        } else {
            const char *value = p;
            char *key = NULL;
            if (!json_string(&value, &key)) break;
            json_ws(&value);
            if (*value == ':') { value++; json_ws(&value); }
            else value = end;
            if (value == end) {
                free(key);
                break;
            }
            const char *next = value;
            if (!sr->native_preview_args && !strcmp(key, "args") && *value == '{') {
                sr->native_preview_args = true;
                p = value + 1;
            } else if (sr->native_preview_args && *value == '"') {
                agent_tool_viz_param_begin(sr, key);
                sr->native_preview = AGENT_INKLING_PREVIEW_STRING;
                p = value + 1;
            } else {
                bool complete = json_skip_value(&next);
                if (complete) json_ws(&next);
                if (!complete || (*next != ',' && *next != '}')) {
                    free(key);
                    break;
                }
                if (sr->native_preview_args) {
                    char *raw = json_minify_raw_value(value);
                    agent_tool_viz_param_begin(sr, key);
                    agent_inkling_preview_value(sr, raw);
                    agent_tool_viz_param_end(sr);
                    free(raw);
                }
                sr->native_preview = AGENT_INKLING_PREVIEW_SEPARATOR;
                p = next;
            }
            free(key);
        }
    }
    sr->native_preview_offset = (size_t)(p - body->ptr);
}

static void agent_inkling_preview_start(agent_stream_renderer *sr, const char *name) {
    agent_stream_flush_start_tail(sr);
    sr->post_think_gap = false;
    sr->native_preview_active = true;
    sr->native_preview = AGENT_INKLING_PREVIEW_OPEN;
    sr->native_preview_offset = 0;
    sr->native_preview_args = false;
    agent_tool_viz_start(sr);
    agent_tool_viz_tool(sr, name);
}

static void agent_inkling_preview_finish(agent_stream_renderer *sr, const char *xml, size_t len) {
    agent_qwen_tool_parser *p = sr->parser;
    if (len) {
        agent_qwen_tool_start(p);
        size_t opening = p->raw_len;
        agent_qwen_tool_raw_append(p, xml + opening, len - opening);
        agent_qwen_tool_parse(p);
    }
    if (p->state != AGENT_QWEN_TOOL_DONE) {
        agent_qwen_tool_set_error(p, "invalid Inkling tool call");
        agent_tool_viz_finish(sr, "[invalid Inkling tool call]\n");
    } else {
        agent_tool_viz_finish(sr, NULL);
    }
    sr->native_preview_active = false;
}

/* ============================================================================
 * Worker Progress And Generic Buffers
 * ============================================================================
 */

static void worker_progress_cb(void *ud, const char *event, int current, int total) {
    (void)total;
    agent_worker *w = ud;
    if (!w || !event) return;
    if (strcmp(event, "prefill_chunk") && strcmp(event, "prefill_display")) return;
    worker_apply_pending_power(w);
    pthread_mutex_lock(&w->mu);
    int done = current - w->progress_base;
    if (done < 0) done = 0;
    if (done > w->status.prefill_total) done = w->status.prefill_total;
    w->status.prefill_done = done;
    double elapsed = now_sec() - w->progress_started_at;
    w->status.prefill_tps =
        done > 0 && elapsed > 0.0 ? (double)done / elapsed : 0.0;
    agent_wake_locked(w);
    pthread_mutex_unlock(&w->mu);
}

static void worker_begin_prefill(agent_worker *w, agent_worker_state state,
                                int cached, int total) {
    pthread_mutex_lock(&w->mu);
    if (w->initialized) w->status.think_mode = agent_worker_think_mode(w);
    if (state == AGENT_WORKER_PREFILL && w->status.state != state)
        w->status.prefill_label = agent_next_prefill_label();
    w->status.state = state;
    w->progress_base = cached;
    w->progress_started_at = now_sec();
    w->status.prefill_done = 0;
    w->status.prefill_total = total - cached;
    w->status.prefill_tps = 0.0;
    w->status.generated = 0;
    w->status.compact_hidden = 0;
    w->status.gen_tps = 0.0;
    w->status.greedy_sampling = false;
    agent_wake_locked(w);
    pthread_mutex_unlock(&w->mu);
}

static bool worker_should_interrupt(agent_worker *w) {
    pthread_mutex_lock(&w->mu);
    bool interrupt = w->interrupt || w->stop;
    pthread_mutex_unlock(&w->mu);
    return interrupt;
}

/* Ctrl+C is a latched request consumed by the worker.  Once an interrupted
 * operation has reached a stable append-only boundary and is about to publish
 * IDLE, the request must be acknowledged; otherwise the editor can observe an
 * idle worker with a stale interrupt still pending. */
static void worker_clear_interrupt(agent_worker *w) {
    pthread_mutex_lock(&w->mu);
    w->interrupt = false;
    pthread_mutex_unlock(&w->mu);
}

static bool agent_err_is_interrupted(const char *err) {
    return err && !strcmp(err, "interrupted");
}

static bool worker_cancel_session_cb(void *ud) {
    return worker_should_interrupt(ud);
}

typedef struct {
    char *ptr;
    size_t len;
    size_t cap;
    size_t limit;
    bool truncated;
} agent_buf;

#define AGENT_TOOL_MAX_BYTES (128 * 1024)

static void agent_buf_append(agent_buf *b, const char *s, size_t n) {
    if (!n || b->truncated) return;
    const size_t max = b->limit ? b->limit : SIZE_MAX - 1;
    if (n > max - b->len) {
        n = max > b->len ? max - b->len : 0;
        while (n && ((unsigned char)s[n] & 0xc0) == 0x80) n--;
        b->truncated = true;
    }
    if (!n) return;
    if (b->len + n + 1 > b->cap) {
        size_t cap = b->cap ? b->cap * 2 : 4096;
        while (cap < b->len + n + 1) cap *= 2;
        b->ptr = xrealloc(b->ptr, cap);
        b->cap = cap;
    }
    memcpy(b->ptr + b->len, s, n);
    b->len += n;
    b->ptr[b->len] = '\0';
}

static void agent_buf_puts(agent_buf *b, const char *s) {
    agent_buf_append(b, s, strlen(s));
}

static char *agent_buf_take(agent_buf *b) {
    if (b->truncated) {
        b->truncated = false;
        b->limit = 0;
        agent_buf_puts(b, "\n[Output truncated at the tool byte limit. Narrow the request.]\n");
    }
    if (!b->ptr) return xstrdup("");
    char *p = b->ptr;
    memset(b, 0, sizeof(*b));
    return p;
}

static char *agent_tool_response_add_warning(char *content, int *failures) {
    if (agent_tool_response_is_error(content)) (*failures)++;
    else *failures = 0;
    if (*failures == 0) return content;

    agent_buf out = {0};
    agent_buf_puts(&out, content);
    if (*failures >= 2) {
        char count[32];
        snprintf(count, sizeof(count), "%d", *failures);
        agent_buf_puts(&out,
            "\n\n⚠️ SYSTEM WARNING: ");
        agent_buf_puts(&out, count);
        agent_buf_puts(&out,
            " consecutive tool errors detected. Your previous approach is "
            "incorrect. You MUST use a fundamentally "
            "different approach or corrected arguments.");
    } else {
        agent_buf_puts(&out,
            "\n\n⚠️ SYSTEM WARNING: The previous tool call returned an error. "
            "Diagnose the failure and retry with completely corrected arguments.");
    }
    free(content);
    return agent_buf_take(&out);
}

static bool agent_tokens_equal(const q36_tokens *a, const q36_tokens *b) {
    if (!a || !b || a->len != b->len) return false;
    for (int i = 0; i < a->len; i++) {
        if (a->v[i] != b->v[i]) return false;
    }
    return true;
}

static bool agent_mkdir_p(const char *path) {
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

/* Each live conversation has its own append-only file, including after a
 * switch. A saved KV records a point in history; a small, separate bookmark
 * identifies its exact log prefix without changing the KV format. */
static void chatlog_close(agent_chatlog *log) {
    if (log->fp) {
        if (log->midline) fputc('\n', log->fp);
        fclose(log->fp);
    }
    free(log->path);
    memset(log, 0, sizeof(*log));
}

static bool chatlog_new(agent_chatlog *log) {
    const char *home = getenv("HOME");
    const char *cache = getenv("Q36_AGENT_CACHE_DIR");
    char *dir = cache && *cache ? q36_kvstore_path_join(cache, "chatlogs") :
        q36_kvstore_path_join(home && *home ? home : ".", ".q36/chatlogs");
    struct stat st;
    bool ok = agent_mkdir_p(dir) && lstat(dir, &st) == 0;
    if (ok && (!S_ISDIR(st.st_mode) || st.st_uid != geteuid() || (st.st_mode & 077))) {
        errno = EACCES;
        ok = false;
    }
    char *absolute = ok ? realpath(dir, NULL) : NULL;
    free(dir);
    if (!absolute) return false;
    char *path = q36_kvstore_path_join(absolute, "chat-XXXXXX");
    free(absolute);
    int fd = mkstemp(path);
    if (fd >= 0) {
        if (fcntl(fd, F_SETFD, FD_CLOEXEC) == 0)
            log->fp = fdopen(fd, "w");
        if (!log->fp) {
            int saved = errno;
            close(fd);
            unlink(path);
            errno = saved;
        }
    }
    if (!log->fp) { free(path); return false; }
    setvbuf(log->fp, NULL, _IOLBF, 0);
    log->path = path;
    return true;
}

static void chatlog_byte(agent_chatlog *log, const char *role, unsigned char c) {
    if (!log->midline) fprintf(log->fp, "%04u <%s> ", log->turn, role);
    if ((c < 32 && c != '\n' && c != '\t') || c == 127)
        fprintf(log->fp, "\\x%02x", c);
    else
        fputc(c, log->fp);
    log->midline = c != '\n';
}

static bool chatlog_finish_line(agent_chatlog *log) {
    if (log->midline) fputc('\n', log->fp);
    log->midline = false;
    return fflush(log->fp) == 0 && !ferror(log->fp);
}

static void chatlog_record(agent_chatlog *log, const char *role, const char *s, size_t n) {
    if (!log->fp) return;
    if (log->midline) chatlog_finish_line(log);
    for (size_t i = 0; i < n; i++) chatlog_byte(log, role, (unsigned char)s[i]);
    if (!n) chatlog_byte(log, role, '\n');
    chatlog_finish_line(log);
}

static char *chatlog_sibling(agent_chatlog *log, const char *name) {
    const char *slash = strrchr(log->path, '/');
    char *dir = xstrndup(log->path, (size_t)(slash - log->path));
    char *path = q36_kvstore_path_join(dir, name);
    free(dir);
    return path;
}

static char *chatlog_bookmark(agent_chatlog *log, const char *id, const char *digest) {
    char name[96];
    snprintf(name, sizeof(name), "%s-%s.ref", id, digest);
    return chatlog_sibling(log, name);
}

static bool chatlog_checkpoint(agent_chatlog *log, const char *id, const char *digest) {
    if (!chatlog_finish_line(log)) return false;
    off_t end = ftello(log->fp);
    if (end < 0) return false;
    char *tmp = chatlog_sibling(log, ".save-XXXXXX");
    int fd = mkstemp(tmp);
    if (fd < 0) { free(tmp); return false; }
    const char *base = strrchr(log->path, '/') + 1;
    bool ok = dprintf(fd, "%s %lld %u\n", base, (long long)end, log->turn) > 0;
    if (close(fd) != 0) ok = false;
    char *ref = chatlog_bookmark(log, id, digest);
    if (ok) ok = rename(tmp, ref) == 0;
    if (!ok) unlink(tmp);
    free(ref);
    free(tmp);
    return ok;
}

/* Return 0 for an old save or a removed log, 1 for a restored prefix, and
 * -1 for an unreadable or damaged checkpoint. Never mix in a later branch. */
static int chatlog_restore(agent_chatlog *log, const char *id, const char *digest) {
    char *ref = chatlog_bookmark(log, id, digest);
    FILE *f = fopen(ref, "r");
    free(ref);
    if (!f) return errno == ENOENT ? 0 : -1;
    char suffix[7], extra;
    long long end;
    unsigned turn;
    int n = fscanf(f, "chat-%6[a-zA-Z0-9] %lld %u %c", suffix, &end, &turn, &extra);
    fclose(f);
    if (n != 3 || strlen(suffix) != 6 || end < 0) { errno = EINVAL; return -1; }
    char base[12];
    snprintf(base, sizeof(base), "chat-%s", suffix);
    char *source = chatlog_sibling(log, base);
    int fd = open(source, O_RDONLY | O_NOFOLLOW | O_CLOEXEC);
    free(source);
    if (fd < 0) return errno == ENOENT ? 0 : -1;
    struct stat st;
    bool ok = fstat(fd, &st) == 0 && S_ISREG(st.st_mode) && st.st_size >= end;
    char buf[16384];
    while (ok && end > 0) {
        size_t want = end > (long long)sizeof(buf) ? sizeof(buf) : (size_t)end;
        ssize_t got = read(fd, buf, want);
        if (got < 0 && errno == EINTR) continue;
        ok = got > 0 && fwrite(buf, 1, (size_t)got, log->fp) == (size_t)got;
        if (ok) end -= got;
    }
    close(fd);
    if (!ok || !chatlog_finish_line(log)) { errno = EIO; return -1; }
    log->turn = turn;
    return 1;
}

static char *agent_default_cache_dir(void) {
    const char *cache = getenv("Q36_AGENT_CACHE_DIR");
    if (cache && cache[0]) return xstrdup(cache);
    const char *home = getenv("HOME");
    if (!home || !home[0]) home = ".";
    agent_buf b = {0};
    agent_buf_puts(&b, home);
    if (b.len == 0 || b.ptr[b.len - 1] != '/') agent_buf_puts(&b, "/");
    agent_buf_puts(&b, ".q36/kvcache");
    return agent_buf_take(&b);
}

static char *agent_kv_path_for_sha(const char *dir, const char sha[41]) {
    char name[44];
    memcpy(name, sha, 40);
    memcpy(name + 40, ".kv", 4);
    return q36_kvstore_path_join(dir, name);
}

static void agent_le_put64(uint8_t *p, uint64_t v) {
    for (int i = 0; i < 8; i++) p[i] = (uint8_t)(v >> (8 * i));
}

/* Agent session IDs are intentionally independent from the rendered transcript:
 * once a session has a title and creation time, resaving it keeps the same file
 * name while the transcript and KV payload evolve. */
static void agent_session_identity_sha(const char *title, uint64_t created_at,
                                       char sha_out[41]) {
    size_t title_len = title ? strlen(title) : 0;
    agent_buf b = {0};
    agent_buf_append(&b, title ? title : "", title_len);
    uint8_t ts[8];
    agent_le_put64(ts, created_at);
    agent_buf_append(&b, (const char *)ts, sizeof(ts));
    q36_kvstore_sha1_bytes_hex(b.ptr ? b.ptr : "", b.len, sha_out);
    free(b.ptr);
}

static void agent_worker_clear_session_identity(agent_worker *w) {
    w->session_sha[0] = '\0';
    free(w->session_title);
    w->session_title = NULL;
    w->session_created_at = 0;
    free(w->legacy_session_path_to_delete);
    w->legacy_session_path_to_delete = NULL;
}

typedef struct {
    bool has_title_trailer;
    bool legacy_identity;
    char text_digest[41];
    bool has_chatlog_prompt;
    bool has_vision_tool;
    char *title;
    uint64_t created_at;
    char sha[41];
    q36_vision_span *images;
    agent_image_file *files;
    size_t count;
} agent_kv_session_meta;

static void agent_kv_session_meta_free(agent_kv_session_meta *m) {
    free(m->title);
    agent_images_free(m->images,m->files,m->count);
    memset(m, 0, sizeof(*m));
}

/* ============================================================================
 * Agent KV Store And Session Persistence
 * ============================================================================
 */

static char *agent_session_title_from_text(const char *text, size_t text_len,
                                           size_t max_bytes);

static bool agent_fp_remaining(FILE *fp, uint64_t *remaining) {
    off_t pos = ftello(fp);
    if (pos < 0 || fseeko(fp, 0, SEEK_END) != 0) return false;
    off_t end = ftello(fp);
    bool ok = end >= pos;
    if (fseeko(fp, pos, SEEK_SET) != 0) ok = false;
    if (ok) *remaining = (uint64_t)(end - pos);
    return ok;
}

/* Agent sessions deliberately use a different policy from q36-server:
 *
 * - sysprompt.kv is the bootstrap checkpoint for the current tool/system
 *   prompt. Steered variants include the bank/strength key in their filename.
 *   The rendered text must also match before loading; a mismatch rebuilds it.
 * - conversation sessions are explicit saves only.  Their stable file name is
 *   SHA1(title || created_at_le64).kv, where title is the first user prompt and
 *   created_at is preserved across future saves.  The title is stored in an
 *   agent-only trailer after the KV payload.
 *
 * The Q36 payload stores the exact token sequence and graph state.  The rendered
 * text is retained for listing, history rendering, and stripped-session rebuilds. */
static bool agent_kv_read_text(FILE *fp, uint32_t text_bytes,
                               char **text_out, char *err, size_t err_len) {
    uint64_t remaining = 0;
    if (!agent_fp_remaining(fp, &remaining) || text_bytes > remaining) {
        if (err && err_len) snprintf(err, err_len, "truncated cached text");
        return false;
    }
    char *text = xmalloc((size_t)text_bytes + 1);
    if (fread(text, 1, text_bytes, fp) != text_bytes) {
        if (err && err_len) snprintf(err, err_len, "truncated cached text");
        free(text);
        return false;
    }
    text[text_bytes] = '\0';
    *text_out = text;
    return true;
}

static bool agent_kv_write_title_trailer(FILE *fp, const char *title,
                                         char *err, size_t err_len) {
    size_t title_len = title ? strlen(title) : 0;
    if (title_len > UINT32_MAX) {
        snprintf(err, err_len, "agent session title is too large");
        return false;
    }
    uint8_t tb[4];
    q36_kvstore_le_put32(tb, (uint32_t)title_len);
    return fwrite(tb, 1, sizeof(tb), fp) == sizeof(tb) &&
           fwrite(title ? title : "", 1, title_len, fp) == title_len;
}

/* Read the optional agent title trailer without disturbing the payload cursor.
 * The caller is positioned just after rendered text, which is also the payload
 * start expected by q36_session_load_payload(). */
static bool agent_kv_read_title_trailer(FILE *fp, const q36_kvstore_entry *hdr,
                                        char **title_out,
                                        char *err, size_t err_len) {
    off_t payload_pos = ftello(fp);
    if (payload_pos < 0) {
        if (err && err_len) snprintf(err, err_len, "%s", strerror(errno));
        return false;
    }
    if (hdr->payload_bytes > (uint64_t)LLONG_MAX ||
        fseeko(fp, (off_t)hdr->payload_bytes, SEEK_CUR) != 0)
    {
        if (err && err_len) snprintf(err, err_len, "%s", strerror(errno));
        return false;
    }

    uint8_t tb[4];
    if (fread(tb, 1, sizeof(tb), fp) != sizeof(tb)) {
        if (err && err_len) snprintf(err, err_len, "missing agent session title trailer");
        fseeko(fp, payload_pos, SEEK_SET);
        return false;
    }
    uint32_t title_bytes = q36_kvstore_le_get32(tb);
    uint64_t remaining = 0;
    if (!agent_fp_remaining(fp, &remaining) || title_bytes > remaining) {
        if (err && err_len) snprintf(err, err_len, "truncated agent session title trailer");
        fseeko(fp, payload_pos, SEEK_SET);
        return false;
    }
    char *title = xmalloc((size_t)title_bytes + 1);
    if (fread(title, 1, title_bytes, fp) != title_bytes) {
        if (err && err_len) snprintf(err, err_len, "truncated agent session title trailer");
        free(title);
        fseeko(fp, payload_pos, SEEK_SET);
        return false;
    }
    title[title_bytes] = '\0';
    if (fseeko(fp, payload_pos, SEEK_SET) != 0) {
        if (err && err_len) snprintf(err, err_len, "%s", strerror(errno));
        free(title);
        return false;
    }
    *title_out = title;
    return true;
}

static void agent_kv_identity_sha(const q36_kvstore_entry *hdr,
                                  const char *text, uint32_t text_bytes,
                                  const char *title,
                                  char sha_out[41]) {
    if (hdr->ext_flags & Q36_KVSTORE_EXT_SESSION_TITLE) {
        agent_session_identity_sha(title ? title : "", hdr->created_at, sha_out);
    } else {
        q36_kvstore_sha1_bytes_hex(text, text_bytes, sha_out);
    }
}

/* The latest system tool declaration is authoritative. A tool name quoted in
 * a user message or an earlier invocation does not declare the tool. */
static bool agent_saved_tools_have_vision(q36_engine *engine, const char *text, size_t len) {
    bool inkling = q36_engine_is_inkling(engine);
    bool muse = q36_engine_is_muse(engine);
    bool nano = q36_engine_is_nemochonk(engine);
    const char *role = nano ? "[AVAILABLE_TOOLS]" : muse ? "<|start|>system<|message|>" :
                       inkling ? "<|message_system|>tool_declare<|content_xml|>" :
                                "<|im_start|>system\n";
    const char *close = nano ? "[/AVAILABLE_TOOLS]" : muse ? "<|eot|>" : inkling ? "<|end_message|>" : "<|im_end|>";
    const char *name = inkling || muse ? "\"name\":\"view_image\"" : "\"name\": \"view_image\"";
    bool vision = false;
    const char *p = text, *limit = text + len;
    while ((p = agent_memmem(p, (size_t)(limit - p), role, strlen(role)))) {
        p += strlen(role);
        const char *end = agent_memmem(p, (size_t)(limit - p), close, strlen(close));
        if (!end) break;
        const char *schemas = p, *schemas_end = end;
        if (muse) {
            const char *tag="// Function schemas\n";
            schemas=agent_memmem(p,(size_t)(end-p),tag,strlen(tag));
            schemas_end=schemas ? end : NULL;
        } else if (!inkling && !nano) {
            if ((size_t)(end - p) == sizeof(agent_vision_unavailable) - 1 &&
                !memcmp(p, agent_vision_unavailable, sizeof(agent_vision_unavailable) - 1))
                vision = false;
            schemas = agent_memmem(p, (size_t)(end - p), "<tools>\n", sizeof("<tools>\n") - 1);
            schemas_end = schemas ? agent_memmem(schemas, (size_t)(end - schemas),
                                                  "</tools>", sizeof("</tools>") - 1) : NULL;
        }
        if (schemas_end)
            vision = agent_memmem(schemas, (size_t)(schemas_end - schemas), name, strlen(name)) != NULL;
        p = end + strlen(close);
    }
    return vision;
}

/* Image sessions carry the exact tokens and original files instead of KV.
 * Re-tokenizing rendered text loses control-token boundaries. Keep the title
 * at the usual offset so listing sessions never needs the vision engine. */
static uint64_t agent_image_payload_size(agent_worker *w, const q36_tokens *t) {
    uint64_t size = 8 + (uint64_t)t->len*4;
    for (size_t i=0;i<w->image_count;i++) {
        if (!w->files[i].data || !w->files[i].len ||
            w->files[i].len > Q36_IMAGE_MAX_ENCODED_BYTES) return 0;
        size += 8 + w->files[i].len;
    }
    return size;
}

static bool agent_image_payload_write(agent_worker *w, FILE *fp, const q36_tokens *t) {
    uint8_t head[8] = {'I','M','G',1};
    q36_kvstore_le_put32(head+4,w->image_count);
    if (fwrite(head,1,8,fp)!=8) return false;
    for (int i=0;i<t->len;i++) {
        q36_kvstore_le_put32(head,t->v[i]);
        if (fwrite(head,1,4,fp)!=4) return false;
    }
    for (size_t i=0;i<w->image_count;i++) {
        agent_image_file file=w->files[i];
        q36_kvstore_le_put32(head,w->images[i].token_start);
        q36_kvstore_le_put32(head+4,file.len);
        if (fwrite(head,1,8,fp)!=8 || fwrite(file.data,1,file.len,fp)!=file.len) return false;
    }
    return true;
}

static bool agent_image_payload_read(agent_worker *w, FILE *fp, const q36_kvstore_entry *hdr,
                                     agent_kv_session_meta *meta, char *err, size_t errlen) {
    if (!meta || !q36_engine_has_vision(w->engine)) {
        snprintf(err,errlen,"reopening an image session requires --vision FILE");
        return false;
    }
    uint8_t head[8];
    uint64_t bytes=hdr->payload_bytes, fixed=8+(uint64_t)hdr->tokens*4;
    q36_tokens t={0};
    bool ok=false;
    if (hdr->tokens > (uint32_t)q36_session_ctx(w->session) || bytes<fixed ||
        fread(head,1,8,fp)!=8 || memcmp(head,"IMG\1",4)) goto done;
    uint32_t count=q36_kvstore_le_get32(head+4);
    bytes-=fixed;
    if (!count || count>hdr->tokens || count>bytes/9) goto done;
    uint32_t vocab=q36_engine_vocab_size(w->engine);
    for (uint32_t i=0;i<hdr->tokens;i++) {
        if (fread(head,1,4,fp)!=4 || q36_kvstore_le_get32(head)>=vocab) goto done;
        q36_tokens_push(&t,q36_kvstore_le_get32(head));
    }
    meta->images=calloc(count,sizeof(*meta->images));
    meta->files=calloc(count,sizeof(*meta->files));
    if (!meta->images || !meta->files) goto done;
    meta->count=count;
    uint64_t end=0;
    for (unsigned i=0;i<count;i++) {
        if (bytes<8 || fread(head,1,8,fp)!=8) goto done;
        q36_vision_span *span=meta->images+i;
        agent_image_file *file=meta->files+i;
        span->token_start=q36_kvstore_le_get32(head);
        file->len=q36_kvstore_le_get32(head+4);
        if (span->token_start<end || span->token_start>=hdr->tokens ||
            !file->len || file->len>Q36_IMAGE_MAX_ENCODED_BYTES || file->len>bytes-8) goto done;
        file->data=malloc(file->len);
        if (!file->data || fread(file->data,1,file->len,fp)!=file->len ||
            !q36_engine_vision_encode_memory(w->engine,file->data,file->len,
                                             &span->embedding,err,errlen)) goto done;
        bytes-=8+file->len;
        end=(uint64_t)span->token_start+span->embedding.token_count;
        if (end>hdr->tokens) goto done;
    }
    if (!bytes) ok=q36_session_sync_vision(w->session,&t,meta->images,count,err,errlen)==0;
done:
    q36_tokens_free(&t);
    if (!ok && err && errlen && !err[0]) snprintf(err,errlen,"invalid image session");
    return ok;
}

/* Load a KV file and optionally verify either its session identity or exact
 * rendered text.  sysprompt.kv uses exact text because the file name is fixed;
 * saved sessions use their filename SHA: modern agent sessions hash the title
 * trailer plus created_at, while legacy sessions still hash rendered text. */
static bool agent_kv_load_path(agent_worker *w, const char *path,
                               const char *expected_sha,
                               const char *expected_text,
                               size_t expected_text_len,
                               q36_tokens *loaded_tokens,
                               agent_kv_session_meta *meta_out,
                               char *err, size_t err_len) {
    FILE *fp = fopen(path, "rb");
    if (!fp) {
        snprintf(err, err_len, "%s", strerror(errno));
        return false;
    }

    q36_kvstore_entry hdr = {0};
    uint32_t text_bytes = 0;
    bool ok = q36_kvstore_read_header(fp, &hdr, &text_bytes);
    if (!ok) snprintf(err, err_len, "invalid KV header");

    char *text = NULL;
    if (ok) ok = agent_kv_read_text(fp, text_bytes, &text, err, err_len);
    char *title = NULL;
    bool has_title = ok && (hdr.ext_flags & Q36_KVSTORE_EXT_SESSION_TITLE);
    if (has_title)
        ok = agent_kv_read_title_trailer(fp, &hdr, &title, err, err_len);
    uint32_t expected_tokens = hdr.tokens;
    if (ok && hdr.payload_bytes != 0 &&
        hdr.model_id != (uint8_t)q36_engine_model_id(w->engine))
    {
        snprintf(err, err_len, "KV checkpoint was written for a different model");
        ok = false;
    }
    if (ok && hdr.payload_bytes != 0 &&
        hdr.quant_bits != (uint8_t)q36_engine_routed_quant_bits(w->engine))
    {
        snprintf(err, err_len, "KV checkpoint was written for a different quantization");
        ok = false;
    }
    if (ok && expected_text) {
        if ((size_t)text_bytes != expected_text_len ||
            memcmp(text, expected_text, expected_text_len) != 0)
        {
            snprintf(err, err_len, "cached text does not match current system prompt");
            ok = false;
        }
    }
    if (ok && expected_sha) {
        char actual_sha[41];
        agent_kv_identity_sha(&hdr, text, text_bytes, title, actual_sha);
        if (strcmp(actual_sha, expected_sha)) {
            snprintf(err, err_len, "cached session identity does not match file name");
            ok = false;
        }
    }

    char load_err[160] = {0};
    if (ok && (hdr.ext_flags & Q36_KVSTORE_EXT_SESSION_IMAGES)) {
        ok=agent_image_payload_read(w,fp,&hdr,meta_out,err,err_len);
        if (!ok) q36_session_invalidate(w->session);
    } else if (ok && hdr.payload_bytes == 0) {
        q36_tokens rebuilt = {0};
        q36_tokenize_rendered_chat(w->engine, text, &rebuilt);
        expected_tokens = (uint32_t)rebuilt.len;
        if (q36_session_sync(w->session, &rebuilt, err, err_len) != 0) {
            q36_session_invalidate(w->session);
            ok = false;
        }
        q36_tokens_free(&rebuilt);
    } else if (ok &&
               q36_session_load_payload(w->session, fp, hdr.payload_bytes,
                                        load_err, sizeof(load_err)) != 0)
    {
        snprintf(err, err_len, "%s", load_err[0] ? load_err : "failed to load KV payload");
        q36_session_invalidate(w->session);
        ok = false;
    }
    fclose(fp);

    if (ok) {
        const q36_tokens *live = q36_session_tokens(w->session);
        if (!live || live->len != (int)expected_tokens) {
            snprintf(err, err_len, "KV payload token count mismatch");
            q36_session_invalidate(w->session);
            ok = false;
        } else if (loaded_tokens) {
            q36_tokens_free(loaded_tokens);
            q36_tokens_copy(loaded_tokens, live);
        }
        if (meta_out) {
            meta_out->has_title_trailer = has_title;
            meta_out->legacy_identity = !has_title;
            q36_kvstore_sha1_bytes_hex(text, text_bytes, meta_out->text_digest);
            meta_out->has_chatlog_prompt = strstr(text, "$Q36_CHAT_LOG") != NULL;
            meta_out->has_vision_tool = agent_saved_tools_have_vision(w->engine, text, text_bytes);
            meta_out->created_at = hdr.created_at;
            agent_kv_identity_sha(&hdr, text, text_bytes, title, meta_out->sha);
            meta_out->title = has_title ?
                xstrdup(title) :
                agent_session_title_from_text(text, text_bytes, 0);
        }
    }
    free(title);
    free(text);
    return ok;
}

/* Save the current live KV under the rendered transcript identity.  The caller
 * decides the policy: fixed sysprompt path or SHA-named session path. */
static bool agent_kv_save_path(agent_worker *w, const char *path,
                               const q36_tokens *tokens,
                               const char *reason,
                               char sha_out[41],
                               const char *session_title,
                               uint64_t session_created_at,
                               char *err, size_t err_len) {
    const q36_tokens *live = q36_session_tokens(w->session);
    if ((!session_title || !w->image_count) && !agent_tokens_equal(live, tokens)) {
        snprintf(err, err_len, "live KV state does not match session transcript");
        return false;
    }
    const int quant_bits = q36_engine_routed_quant_bits(w->engine);
    if (!q36_kvstore_quant_bits_valid(quant_bits)) {
        snprintf(err, err_len, "unsupported model quantization for KV save");
        return false;
    }
    const int model_id = q36_engine_model_id(w->engine);

    size_t text_len = 0;
    char *text = q36_kvstore_render_tokens_text(w->engine, tokens, &text_len);
    if (!text) {
        snprintf(err, err_len, "failed to render KV text key");
        return false;
    }
    if (text_len > UINT32_MAX) {
        snprintf(err, err_len, "rendered KV text key is too large");
        free(text);
        return false;
    }
    const bool session_identity = session_title != NULL;
    uint64_t now = (uint64_t)time(NULL);
    uint64_t created_at = session_identity && session_created_at ?
        session_created_at : now;
    char sha[41];
    if (session_identity)
        agent_session_identity_sha(session_title, created_at, sha);
    else
        q36_kvstore_sha1_bytes_hex(text, text_len, sha);
    if (sha_out) memcpy(sha_out, sha, sizeof(sha));

    char save_err[160] = {0};
    bool images = session_identity && w->image_count;
    uint64_t payload_bytes = images ? agent_image_payload_size(w,tokens) :
                                      q36_session_payload_bytes(w->session);
    if (!payload_bytes) {
        snprintf(err, err_len, "session has no valid KV payload");
        free(text);
        return false;
    }

    agent_buf tmpl = {0};
    agent_buf_puts(&tmpl, path);
    agent_buf_puts(&tmpl, ".tmp.XXXXXX");
    char *tmp = agent_buf_take(&tmpl);
    int fd = mkstemp(tmp);
    if (fd < 0) {
        snprintf(err, err_len, "%s", strerror(errno));
        free(tmp);
        free(text);
        return false;
    }

    FILE *fp = fdopen(fd, "wb");
    if (!fp) {
        snprintf(err, err_len, "%s", strerror(errno));
        close(fd);
        unlink(tmp);
        free(tmp);
        free(text);
        return false;
    }

    uint8_t h[Q36_KVSTORE_FIXED_HEADER];
    q36_kvstore_fill_header(h, (uint8_t)model_id, (uint8_t)quant_bits,
                            q36_kvstore_reason_code(reason),
                            (session_identity ? Q36_KVSTORE_EXT_SESSION_TITLE : 0) |
                            (images ? Q36_KVSTORE_EXT_SESSION_IMAGES : 0),
                            (uint32_t)tokens->len, 0,
                            (uint32_t)q36_session_ctx(w->session),
                            created_at, now, payload_bytes);
    uint8_t tb[4];
    q36_kvstore_le_put32(tb, (uint32_t)text_len);

    errno = 0;
    bool ok = fwrite(h, 1, sizeof(h), fp) == sizeof(h) &&
              fwrite(tb, 1, sizeof(tb), fp) == sizeof(tb) &&
              fwrite(text, 1, text_len, fp) == text_len;
    off_t payload_start = ok ? ftello(fp) : -1;
    ok = payload_start >= 0 &&
         (images ? agent_image_payload_write(w,fp,tokens) :
                   q36_session_save_payload(w->session, fp, save_err, sizeof(save_err)) == 0) &&
         ftello(fp) - payload_start == (off_t)payload_bytes &&
         (!session_identity ||
          agent_kv_write_title_trailer(fp, session_title, save_err, sizeof(save_err))) &&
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
    if (!ok) {
        snprintf(err, err_len, "%s",
                 saved_errno ? strerror(saved_errno) :
                 (save_err[0] ? save_err : "failed to write KV file"));
        unlink(tmp);
    }

    free(tmp);
    free(text);
    return ok;
}

static void agent_worker_build_system_tokens(agent_worker *w, q36_tokens *out, bool thinking) {
    q36_think_mode mode = thinking ? enabled_think_mode(w->cfg) : Q36_THINK_NONE;
    q36_chat_begin_mode(w->engine, out, mode);
    if (mode == Q36_THINK_MAX)
        q36_chat_append_max_effort_prefix(w->engine, out);
    agent_append_system_prompt(w->engine, out, w->cfg->gen.system, &thinking,
                               w->cfg->edit_upto);
    q36_muse_prepare_system(w->engine,out,mode,"google_search");
    if (!q36_engine_is_nemochonk(w->engine))
        q36_prompt_prefix_append(w->engine, out, &w->cfg->gen.prefix);
}

static void agent_publish_system_status(agent_worker *w, const char *msg) {
    if (w->cfg->non_interactive) return;
    if (isatty(STDOUT_FILENO)) {
        static const char marker[] = "\x1b[33m✦ \x1b[38;5;218m";
        agent_publish(w, marker, sizeof(marker) - 1);
        agent_publish(w, msg, strlen(msg));
        agent_publish(w, "\x1b[0m\n", strlen("\x1b[0m\n"));
    } else {
        agent_publish(w, "✦ ", strlen("✦ "));
        agent_publish(w, msg, strlen(msg));
        agent_publish(w, "\n", 1);
    }
}

static void agent_publishf_system_status(agent_worker *w, const char *fmt, ...) {
    char stack[1024];
    va_list ap;
    va_start(ap, fmt);
    int n = vsnprintf(stack, sizeof(stack), fmt, ap);
    va_end(ap);
    if (n <= 0) return;
    if ((size_t)n < sizeof(stack)) {
        agent_publish_system_status(w, stack);
        return;
    }

    char *heap = xmalloc((size_t)n + 1);
    va_start(ap, fmt);
    vsnprintf(heap, (size_t)n + 1, fmt, ap);
    va_end(ap);
    agent_publish_system_status(w, heap);
    free(heap);
}

static int agent_web_confirm(void *privdata, const char *message,
                             char *err, size_t err_len) {
    agent_worker *w = privdata;
    if (!w || w->cfg->non_interactive) {
        snprintf(err, err_len,
                 "visible browser startup requires interactive approval");
        return 0;
    }

    pthread_mutex_lock(&w->mu);
    w->web_approval_pending = true;
    w->web_approval_answered = false;
    w->web_approval_result = false;
    w->web_approval_error[0] = '\0';
    snprintf(w->web_approval_message, sizeof(w->web_approval_message),
             "%s", message ? message : "Start visible browser? (y/n) ");
    agent_wake_locked(w);
    while (!w->stop && !w->interrupt && !w->web_approval_answered)
        pthread_cond_wait(&w->cond, &w->mu);
    bool ok = w->web_approval_result;
    if (!w->web_approval_answered && (w->stop || w->interrupt)) {
        ok = false;
        w->web_approval_pending = false;
        snprintf(w->web_approval_error, sizeof(w->web_approval_error),
                 "interrupted");
    }
    if (!ok) {
        snprintf(err, err_len, "%s",
                 w->web_approval_error[0] ? w->web_approval_error :
                  "user denied browser start");
    }
    pthread_mutex_unlock(&w->mu);
    return ok ? 1 : 0;
}

static void agent_web_log(void *privdata, const char *message) {
    agent_worker *w = privdata;
    if (!w || !message || !message[0]) return;
    agent_trace(w, "web: %s", message);
}

static bool agent_web_cancel(void *privdata) {
    return worker_should_interrupt(privdata);
}

static bool worker_take_web_approval_request(agent_worker *w,
                                             char *message, size_t message_len) {
    pthread_mutex_lock(&w->mu);
    bool pending = w->web_approval_pending;
    if (pending) {
        snprintf(message, message_len, "%s", w->web_approval_message);
        w->web_approval_pending = false;
    }
    pthread_mutex_unlock(&w->mu);
    return pending;
}

static void worker_answer_web_approval(agent_worker *w, bool allow,
                                       const char *deny_error) {
    pthread_mutex_lock(&w->mu);
    w->web_approval_result = allow;
    w->web_approval_answered = true;
    if (!allow)
        snprintf(w->web_approval_error, sizeof(w->web_approval_error),
                 "%s", deny_error && deny_error[0] ? deny_error :
                  "user denied browser start");
    pthread_cond_signal(&w->cond);
    agent_wake_locked(w);
    pthread_mutex_unlock(&w->mu);
}

/* The UI writes the password directly to the job's terminal. Only the request
 * and its completion cross the worker boundary, never the password. */
static bool agent_request_password(agent_worker *w,
                                   const agent_password_request *request) {
    if (!w || !w->cfg || w->cfg->non_interactive) return false;
    pthread_mutex_lock(&w->mu);
    w->password_request = *request;
    w->password_pending = true;
    w->password_answered = false;
    w->password_result = false;
    agent_wake_locked(w);
    while (!w->stop && !w->interrupt && !w->password_answered)
        pthread_cond_wait(&w->cond, &w->mu);
    bool ok = w->password_answered && w->password_result;
    w->password_pending = false;
    pthread_mutex_unlock(&w->mu);
    return ok;
}

static bool worker_take_password_request(agent_worker *w,
                                         agent_password_request *request) {
    pthread_mutex_lock(&w->mu);
    bool pending = w->password_pending;
    if (pending) {
        *request = w->password_request;
        w->password_pending = false;
    }
    pthread_mutex_unlock(&w->mu);
    return pending;
}

static void worker_answer_password(agent_worker *w, bool ok) {
    pthread_mutex_lock(&w->mu);
    w->password_result = ok;
    w->password_answered = true;
    pthread_cond_signal(&w->cond);
    pthread_mutex_unlock(&w->mu);
}

/* When a model turn finishes with a tool call, queued user messages should not
 * preempt that tool.  The worker asks the UI thread for the queue contents only
 * after the tool result is appended, so the next model input can contain both
 * the tool observation and the user's pending correction. */
static char *worker_request_queued_user_drain(agent_worker *w) {
    pthread_mutex_lock(&w->mu);
    w->queued_user_drain_pending = true;
    w->queued_user_drain_answered = false;
    free(w->queued_user_drain_text);
    w->queued_user_drain_text = NULL;
    agent_wake_locked(w);
    pthread_cond_signal(&w->cond);
    while (!w->stop && !w->interrupt && !w->queued_user_drain_answered)
        pthread_cond_wait(&w->cond, &w->mu);
    char *text = w->queued_user_drain_text;
    w->queued_user_drain_text = NULL;
    w->queued_user_drain_pending = false;
    w->queued_user_drain_answered = false;
    pthread_mutex_unlock(&w->mu);
    return text;
}

static bool worker_take_queued_user_drain_request(agent_worker *w) {
    pthread_mutex_lock(&w->mu);
    bool pending = w->queued_user_drain_pending;
    if (pending) w->queued_user_drain_pending = false;
    pthread_mutex_unlock(&w->mu);
    return pending;
}

static void worker_answer_queued_user_drain(agent_worker *w, char *text) {
    pthread_mutex_lock(&w->mu);
    free(w->queued_user_drain_text);
    w->queued_user_drain_text = text;
    w->queued_user_drain_answered = true;
    pthread_cond_signal(&w->cond);
    agent_wake_locked(w);
    pthread_mutex_unlock(&w->mu);
}

/* Read source and observations without steering their stored representations.
 * When starting a reply, steer the final prefix token too: its logits decide
 * the first response token. Tool arguments are decoded separately below. */
static int agent_session_sync(agent_worker *w, const q36_tokens *tokens,
                               const q36_vision_span *images, size_t image_count,
                               bool reply, char *err, size_t err_len) {
    float attn = q36_session_directional_steering_attn(w->session);
    float ffn = q36_session_directional_steering_ffn(w->session);
    bool active = attn != 0 || ffn != 0;
    q36_tokens prefix = *tokens;
    if (active && reply && prefix.len > 1) prefix.len--;
    if (active) q36_session_set_directional_steering(w->session, 0, 0);
    int rc = image_count ?
        q36_session_sync_vision(w->session, &prefix, images, image_count, err, err_len) :
        q36_session_sync(w->session, &prefix, err, err_len);
    if (active) q36_session_set_directional_steering(w->session, attn, ffn);
    if (rc == 0 && prefix.len < tokens->len) {
        rc = image_count ?
            q36_session_sync_vision(w->session, tokens, images, image_count, err, err_len) :
            q36_session_sync(w->session, tokens, err, err_len);
    }
    return rc;
}

static int agent_loop_sync(void *ud, const q36_tokens *tokens, char *err, size_t err_len) {
    agent_worker *w = ud;
    return agent_session_sync(w, tokens, w->images, w->image_count, true, err, err_len);
}

static int agent_session_cached_tokens(agent_worker *w, const q36_tokens *tokens) {
    int common = q36_session_common_prefix(w->session, tokens);
    return common == q36_session_pos(w->session) ? common : 0;
}

/* Synchronize the live Q36 session to a transcript.  This is the agent's main
 * cache-saving operation: if the requested transcript extends the live session,
 * only the suffix is prefetched; otherwise the Q36 session rebuilds from the
 * longest common prefix it can retain. */
static int agent_worker_sync_tokens(agent_worker *w, const q36_tokens *tokens,
                                    bool publish_progress,
                                    char *err, size_t err_len) {
    if (publish_progress)
        worker_begin_prefill(w, AGENT_WORKER_PREFILL,
                             agent_session_cached_tokens(w, tokens), tokens->len);

    q36_session_set_progress(w->session, publish_progress ? worker_progress_cb : NULL,
                             publish_progress ? w : NULL);
    q36_session_set_display_progress(w->session,
                                     publish_progress ? worker_progress_cb : NULL,
                                     publish_progress ? w : NULL);
    q36_session_set_cancel(w->session, worker_cancel_session_cb, w);
    int rc = agent_session_sync(w, tokens, w->images, w->image_count,
                               false, err, err_len);
    q36_session_set_cancel(w->session, NULL, NULL);
    q36_session_set_progress(w->session, NULL, NULL);
    q36_session_set_display_progress(w->session, NULL, NULL);
    return rc;
}

/* Reuse the system checkpoint only for matching text and steering settings.
 * agent_kv_load_path() also checks model identity before restoring its KV. */
static bool agent_worker_reset_to_sysprompt(agent_worker *w, char *err, size_t err_len) {
    agent_worker_images_clear(w);
    /* Do not reuse older checkpoints whose whole prompt was steered. */
    if (w->cache_dir) {
        char name[64] = "sysprompt.kv";
        uint64_t key = q36_session_directional_steering_key(w->session);
        if (key) snprintf(name, sizeof(name), "sysprompt-decode-steering-%016llx.kv",
                          (unsigned long long)key);
        free(w->sysprompt_path);
        w->sysprompt_path = q36_kvstore_path_join(w->cache_dir, name);
    }
    q36_tokens sys = {0};
    bool thinking = agent_initial_thinking_enabled(w->cfg);
    agent_worker_build_system_tokens(w, &sys, thinking);

    size_t text_len = 0;
    char *text = q36_kvstore_render_tokens_text(w->engine, &sys, &text_len);
    if (!text) {
        snprintf(err, err_len, "failed to render system prompt");
        q36_tokens_free(&sys);
        return false;
    }

    bool loaded = false;
    char load_err[160] = {0};
    if (w->sysprompt_path) {
        loaded = agent_kv_load_path(w, w->sysprompt_path, NULL,
                                    text, text_len, &w->transcript,
                                    NULL,
                                    load_err, sizeof(load_err));
        if (loaded) {
            agent_trace(w, "sysprompt kv hit file=%s tokens=%d",
                        w->sysprompt_path, w->transcript.len);
        }
    }

    if (!loaded) {
        if (w->sysprompt_path)
            agent_publish_system_status(w, "Updating system prompt cache...");
        q36_tokens_free(&w->transcript);
        q36_tokens_copy(&w->transcript, &sys);
        if (agent_worker_sync_tokens(w, &w->transcript, true, err, err_len) != 0) {
            free(text);
            q36_tokens_free(&sys);
            return false;
        }
        if (w->sysprompt_path) {
            char save_err[160] = {0};
            char ignored_sha[41];
            if (!agent_kv_save_path(w, w->sysprompt_path, &w->transcript,
                                    "agent-system", ignored_sha,
                                    NULL, 0,
                                    save_err, sizeof(save_err)))
            {
                if (w->cfg->non_interactive) {
                    fprintf(stderr, "q36-agent: failed to save system prompt KV: %s\n",
                            save_err);
                } else {
                    agent_buf b = {0};
                    agent_buf_puts(&b, "\nq36-agent: failed to save system prompt KV: ");
                    agent_buf_puts(&b, save_err);
                    agent_buf_puts(&b, "\n");
                    char *msg = agent_buf_take(&b);
                    agent_publish(w, msg, strlen(msg));
                    free(msg);
                }
            } else {
                agent_trace(w, "sysprompt kv stored file=%s tokens=%d",
                            w->sysprompt_path, w->transcript.len);
            }
        }
    }

    agent_worker_note_system_prompt_seen(w);
    pthread_mutex_lock(&w->mu);
    w->user_activity = false;
    w->session_dirty = false;
    w->status.state = AGENT_WORKER_IDLE;
    w->status.prefill_done = 0;
    w->status.prefill_total = 0;
    w->status.prefill_tps = 0.0;
    w->status.generated = 0;
    w->status.gen_tps = 0.0;
    w->status.greedy_sampling = false;
    w->status.error[0] = '\0';
    if (w->initialized) w->hints = (agent_hints){0};
    agent_wake_locked(w);
    pthread_mutex_unlock(&w->mu);
    w->datetime_context_injected = false;
    w->thinking_enabled = thinking;
    chatlog_close(&w->chatlog);
    w->chatlog_needs_prompt = false;
    agent_worker_clear_session_identity(w);
    free(text);
    q36_tokens_free(&sys);
    return true;
}

static bool agent_worker_has_user_session(agent_worker *w) {
    pthread_mutex_lock(&w->mu);
    bool yes = w->user_activity;
    pthread_mutex_unlock(&w->mu);
    return yes;
}

static bool agent_worker_needs_save(agent_worker *w) {
    pthread_mutex_lock(&w->mu);
    bool yes = w->user_activity && w->session_dirty;
    pthread_mutex_unlock(&w->mu);
    return yes;
}

/* Save the current session under its stable agent identity.  The worker owns
 * the live KV, so busy /save requests are deferred until a stable append-only
 * point and then executed by the worker thread. */
static bool agent_worker_save_session_now(agent_worker *w, char sha_out[41],
                                          int *tokens_out,
                                          char *err, size_t err_len) {
    if (!agent_worker_has_user_session(w)) {
        snprintf(err, err_len, "nothing to save");
        return false;
    }
    if (!w->image_count && agent_worker_sync_tokens(w, &w->transcript, false, err, err_len) != 0)
        return false;
    if (!agent_mkdir_p(w->cache_dir)) {
        snprintf(err, err_len, "failed to create %s", w->cache_dir);
        return false;
    }

    size_t text_len = 0;
    char *text = q36_kvstore_render_tokens_text(w->engine, &w->transcript,
                                                &text_len);
    if (!text) {
        snprintf(err, err_len, "failed to render session text");
        return false;
    }
    if (!w->session_title) {
        w->session_title = agent_session_title_from_text(text, text_len, 0);
    }
    if (w->session_created_at == 0)
        w->session_created_at = (uint64_t)time(NULL);

    char sha[41];
    agent_session_identity_sha(w->session_title, w->session_created_at, sha);
    char *path = agent_kv_path_for_sha(w->cache_dir, sha);

    char digest[41];
    q36_kvstore_sha1_bytes_hex(text, text_len, digest);
    if (w->chatlog.fp && !chatlog_checkpoint(&w->chatlog, sha, digest)) {
        snprintf(err, err_len, "saving chat log: %s", strerror(errno));
        free(path);
        free(text);
        return false;
    }
    bool ok = agent_kv_save_path(w, path, &w->transcript,
                                 "agent-session", sha_out,
                                 w->session_title, w->session_created_at,
                                 err, err_len);
    if (ok) {
        memcpy(w->session_sha, sha, sizeof(w->session_sha));
        if (w->legacy_session_path_to_delete &&
            strcmp(w->legacy_session_path_to_delete, path) != 0)
        {
            unlink(w->legacy_session_path_to_delete);
        }
        free(w->legacy_session_path_to_delete);
        w->legacy_session_path_to_delete = NULL;
        pthread_mutex_lock(&w->mu);
        w->session_dirty = false;
        agent_wake_locked(w);
        pthread_mutex_unlock(&w->mu);
        if (tokens_out) *tokens_out = w->transcript.len;
    }
    free(path);
    free(text);
    return ok;
}

static bool agent_worker_save_session(agent_worker *w, char *err, size_t err_len) {
    if (!worker_is_idle(w)) {
        snprintf(err, err_len, "model is busy");
        return false;
    }
    char sha[41];
    int tokens = 0;
    bool ok = agent_worker_save_session_now(w, sha, &tokens, err, err_len);
    if (ok) printf("saved session %.8s (%d tokens)\n", sha, tokens);
    return ok;
}

/* ============================================================================
 * Session Listing, History Rendering, And Completion
 * ============================================================================
 */

static void agent_format_age(uint64_t when, char *buf, size_t len) {
    uint64_t now = (uint64_t)time(NULL);
    uint64_t age = when && now > when ? now - when : 0;
    if (age < 60) snprintf(buf, len, "%llus ago", (unsigned long long)age);
    else if (age < 3600) snprintf(buf, len, "%llum ago", (unsigned long long)(age / 60));
    else if (age < 86400) snprintf(buf, len, "%lluh ago", (unsigned long long)(age / 3600));
    else snprintf(buf, len, "%llud ago", (unsigned long long)(age / 86400));
}

static char *agent_session_title_from_span(const char *p, const char *end,
                                           size_t max_bytes,
                                           const char *empty_title) {
    bool limited = max_bytes != 0;
    if (limited && max_bytes < 4) max_bytes = 4;
    while (p < end && isspace((unsigned char)*p)) p++;
    while (end > p && isspace((unsigned char)end[-1])) end--;

    agent_buf b = {0};
    bool space = false;
    bool truncated = false;
    for (const char *s = p; s < end; s++) {
        unsigned char c = (unsigned char)*s;
        if (isspace(c)) {
            space = b.len != 0;
            continue;
        }
        if (space && (!limited || b.len + 4 < max_bytes)) {
            agent_buf_puts(&b, " ");
            space = false;
        }
        if (limited && b.len + 4 > max_bytes) {
            truncated = true;
            break;
        }
        agent_buf_append(&b, s, 1);
    }
    if (truncated) agent_buf_puts(&b, "...");
    if (!b.ptr || !b.len) {
        free(b.ptr);
        return xstrdup(empty_title);
    }
    return agent_buf_take(&b);
}

static char *agent_session_title_from_prompt(const char *prompt,
                                             size_t max_bytes) {
    const char *p = prompt ? prompt : "";
    return agent_session_title_from_span(p, p + strlen(p), max_bytes,
                                         "(empty user prompt)");
}

/* Extract a human-readable title from the first user turn stored in the
 * rendered transcript.  max_bytes==0 means "full normalized title"; callers
 * that render to the terminal pass an explicit display budget. */
static char *agent_session_title_from_text(const char *text, size_t text_len,
                                           size_t max_bytes) {
    const char *muse="<|start|>user<|message|>";
    if (text && !strncmp(text,"<|begin_of_text|>",17)) {
        const char *p=strstr(text,muse);
        if (!p) return xstrdup("(no user prompt)");
        p+=strlen(muse);
        const char *end=strstr(p,"<|eot|>");
        return agent_session_title_from_span(p,end ? end : text+text_len,
                                             max_bytes,"(empty user prompt)");
    }
    const char *native = text ? strstr(text, "<|message_user|><|content_text|>") : NULL;
    if (native && !strncmp(text, "<|message_", 10)) {
        native += strlen("<|message_user|><|content_text|>");
        const char *end = strstr(native, "<|end_message|>");
        return agent_session_title_from_span(native, end ? end : text + text_len,
                                             max_bytes, "(empty user prompt)");
    }
    static const char user_mark[] = "<|im_start|>user\n";
    static const char assistant_mark[] = "<|im_start|>assistant\n";
    const char *p = text ? strstr(text, user_mark) : NULL;
    if (!p) return xstrdup("(no user prompt)");
    p += strlen(user_mark);
    const char *end = text + text_len;
    const char *assistant = strstr(p, assistant_mark);
    const char *next_user = strstr(p, user_mark);
    if (assistant && assistant < end) end = assistant;
    if (next_user && next_user < end) end = next_user;
    return agent_session_title_from_span(p, end, max_bytes,
                                         "(empty user prompt)");
}

static char *agent_session_title_clip(const char *title, size_t max_bytes) {
    if (!title) return xstrdup("(no user prompt)");
    size_t len = strlen(title);
    if (max_bytes == 0 || len <= max_bytes) return xstrdup(title);
    if (max_bytes < 4) max_bytes = 4;
    agent_buf b = {0};
    agent_buf_append(&b, title, max_bytes - 3);
    agent_buf_puts(&b, "...");
    return agent_buf_take(&b);
}

static char *agent_session_title_from_file(const char *path, size_t max_bytes) {
    FILE *fp = fopen(path, "rb");
    if (!fp) return xstrdup("(unreadable session)");
    q36_kvstore_entry hdr = {0};
    uint32_t text_bytes = 0;
    char *text = NULL;
    char *trailer_title = NULL;
    bool ok = q36_kvstore_read_header(fp, &hdr, &text_bytes) &&
              agent_kv_read_text(fp, text_bytes, &text, NULL, 0);
    if (ok && (hdr.ext_flags & Q36_KVSTORE_EXT_SESSION_TITLE))
        ok = agent_kv_read_title_trailer(fp, &hdr, &trailer_title, NULL, 0);
    fclose(fp);
    char *title = ok ?
        (trailer_title ?
            agent_session_title_clip(trailer_title, max_bytes) :
            agent_session_title_from_text(text, text_bytes, max_bytes)) :
        xstrdup("(unreadable session)");
    free(trailer_title);
    free(text);
    return title;
}

#define AGENT_HISTORY_DEFAULT_TURNS 3
#define AGENT_HISTORY_MAX_TURNS 200
#define AGENT_HISTORY_ASSISTANT_MAX_LINES 80
#define AGENT_HISTORY_ASSISTANT_MAX_BYTES 12000

typedef enum {
    AGENT_HISTORY_MARK_NONE,
    AGENT_HISTORY_MARK_USER,
    AGENT_HISTORY_MARK_ASSISTANT,
    AGENT_HISTORY_MARK_EOS,
} agent_history_mark;

typedef struct {
    const char **v;
    agent_history_mark *mark;
    int len;
    int cap;
} agent_history_ptrs;

static void agent_history_ptrs_push(agent_history_ptrs *p, const char *s,
                                    agent_history_mark mark) {
    if (p->len == p->cap) {
        p->cap = p->cap ? p->cap * 2 : 16;
        p->v = xrealloc(p->v, (size_t)p->cap * sizeof(p->v[0]));
        p->mark = xrealloc(p->mark, (size_t)p->cap * sizeof(p->mark[0]));
    }
    p->v[p->len] = s;
    p->mark[p->len] = mark;
    p->len++;
}

static const char *agent_memmem(const char *hay, size_t hay_len,
                                const char *needle, size_t needle_len) {
    if (!needle_len) return hay;
    if (needle_len > hay_len) return NULL;
    const char first = needle[0];
    const char *end = hay + hay_len - needle_len + 1;
    for (const char *p = hay; p < end; p++) {
        if (*p == first && memcmp(p, needle, needle_len) == 0) return p;
    }
    return NULL;
}

static const char *agent_history_next_marker(const char *p, const char *end,
                                             agent_history_mark *mark,
                                             size_t *mark_len) {
    static const char user_mark[] = "<|im_start|>user\n";
    static const char assistant_mark[] = "<|im_start|>assistant\n";
    static const char eos_mark[] = "<|im_end|>\n";
    const char *u = agent_memmem(p, (size_t)(end - p),
                                 user_mark, sizeof(user_mark) - 1);
    const char *a = agent_memmem(p, (size_t)(end - p),
                                 assistant_mark, sizeof(assistant_mark) - 1);
    const char *e = agent_memmem(p, (size_t)(end - p),
                                 eos_mark, sizeof(eos_mark) - 1);
    if (!u && !a && !e) return NULL;
    if (u && (!a || u < a) && (!e || u < e)) {
        if (mark) *mark = AGENT_HISTORY_MARK_USER;
        if (mark_len) *mark_len = sizeof(user_mark) - 1;
        return u;
    }
    if (a && (!e || a < e)) {
        if (mark) *mark = AGENT_HISTORY_MARK_ASSISTANT;
        if (mark_len) *mark_len = sizeof(assistant_mark) - 1;
        return a;
    }
    if (mark) *mark = AGENT_HISTORY_MARK_EOS;
    if (mark_len) *mark_len = sizeof(eos_mark) - 1;
    return e;
}

static void agent_history_trim(const char **p, const char **end) {
    while (*p < *end && isspace((unsigned char)**p)) (*p)++;
    while (*end > *p && isspace((unsigned char)(*end)[-1])) (*end)--;
}

static bool agent_history_has_prefix(const char *p, const char *end,
                                     const char *prefix) {
    size_t n = strlen(prefix);
    return (size_t)(end - p) >= n && memcmp(p, prefix, n) == 0;
}

/* Tool messages are rendered as user turns in the transcript.  Return the
 * inner payload for the current <tool_result> wrapper so /history skips these
 * pseudo-user turns and displays their content without leaking the wrapper. */
static bool agent_history_tool_result_payload(const char **p, const char **end) {
    const char *s = *p, *e = *end;
    agent_history_trim(&s, &e);

    const char *open = "<tool_result>";
    const char *close = "</tool_result>";
    const size_t open_len = strlen(open);
    const size_t close_len = strlen(close);
    if (!agent_history_has_prefix(s, e, open)) return false;

    s += open_len;
    if ((size_t)(e - s) >= close_len &&
        memcmp(e - close_len, close, close_len) == 0)
    {
        e -= close_len;
    }
    *p = s;
    *end = e;
    return true;
}

static bool agent_history_is_tool_user(const char *p, const char *end) {
    agent_history_trim(&p, &end);
    return agent_history_tool_result_payload(&p, &end) ||
           agent_history_has_prefix(p, end, "Tool:") ||
           agent_history_has_prefix(p, end, "Tool result");
}

static void agent_history_ptrs_free(agent_history_ptrs *p) {
    free(p->v);
    free(p->mark);
    memset(p, 0, sizeof(*p));
}

/* Find the oldest rendered-chat marker needed to show the last N user turns.
 * Tool-result pseudo-user turns are skipped while human turns exist, so
 * /history stays centered on the human conversation.  Compacted sessions can
 * legitimately have a tail made only of tool result turns; in that case we
 * fall back to recent tool/assistant events instead of showing an empty
 * history. */
static const char *agent_history_start_for_turns(const char *text, size_t len,
                                                 int user_turns,
                                                 bool *tool_only) {
    const char *end = text + len;
    agent_history_ptrs marks = {0};
    agent_history_ptrs users = {0};
    agent_history_ptrs all_users = {0};
    const char *p = text;
    while (p < end) {
        agent_history_mark mark = AGENT_HISTORY_MARK_NONE;
        size_t mark_len = 0;
        const char *m = agent_history_next_marker(p, end, &mark, &mark_len);
        if (!m) break;
        agent_history_ptrs_push(&marks, m, mark);
        const char *content = m + mark_len;
        agent_history_mark next_mark = AGENT_HISTORY_MARK_NONE;
        size_t next_len = 0;
        const char *next = agent_history_next_marker(content, end,
                                                     &next_mark, &next_len);
        const char *content_end = next ? next : end;
        if (mark == AGENT_HISTORY_MARK_USER) {
            agent_history_ptrs_push(&all_users, m, mark);
            if (!agent_history_is_tool_user(content, content_end))
                agent_history_ptrs_push(&users, m, mark);
        }
        p = content_end;
    }

    const char *start = end;
    if (tool_only) *tool_only = false;
    if (users.len > 0) {
        int idx = users.len - user_turns;
        if (idx < 0) idx = 0;
        start = users.v[idx];
    } else if (all_users.len > 0) {
        int idx = all_users.len - user_turns;
        if (idx < 0) idx = 0;
        start = all_users.v[idx];
        if (tool_only) *tool_only = true;

        /* Tool result messages are stored as user-role turns after the
         * assistant Qwen tool stanza that produced them.  Include that preceding
         * assistant marker when it is still in the retained tail, otherwise
         * replay shows the result but hides the call that caused it. */
        for (int i = marks.len - 1; i >= 0; i--) {
            if (marks.v[i] >= start) continue;
            if (marks.mark[i] == AGENT_HISTORY_MARK_USER) break;
            if (marks.mark[i] == AGENT_HISTORY_MARK_ASSISTANT) {
                start = marks.v[i];
                break;
            }
        }
    }
    agent_history_ptrs_free(&marks);
    agent_history_ptrs_free(&users);
    agent_history_ptrs_free(&all_users);
    return start;
}

static bool agent_history_latest_compaction_summary(const char *text,
                                                    size_t len,
                                                    const char **sum_start,
                                                    const char **sum_end) {
    static const char start_mark[] =
        "[q36-agent compacted earlier conversation. Durable task-state summary follows.]";
    static const char end_mark[] =
        "[End compacted summary. Recent conversation continues verbatim below.]";
    const char *end = text + len;
    const char *scan = text;
    const char *best_start = NULL;
    const char *best_end = NULL;
    while (scan < end) {
        const char *s = agent_memmem(scan, (size_t)(end - scan),
                                     start_mark, sizeof(start_mark) - 1);
        if (!s) break;
        const char *content = s + sizeof(start_mark) - 1;
        const char *e = agent_memmem(content, (size_t)(end - content),
                                     end_mark, sizeof(end_mark) - 1);
        if (!e) break;
        best_start = content;
        best_end = e;
        scan = e + sizeof(end_mark) - 1;
    }
    if (!best_start || !best_end) return false;
    agent_history_trim(&best_start, &best_end);
    if (best_start >= best_end) return false;
    if (sum_start) *sum_start = best_start;
    if (sum_end) *sum_end = best_end;
    return true;
}

static void agent_history_publish_limited(agent_worker *w, const char *p,
                                          const char *end, int max_lines,
                                          size_t max_bytes);

static void agent_history_render_compaction_summary(agent_worker *w,
                                                    const char *text,
                                                    size_t len) {
    const char *p = NULL, *end = NULL;
    if (!agent_history_latest_compaction_summary(text, len, &p, &end)) return;
    bool color = isatty(STDOUT_FILENO) != 0;
    if (color) {
        const char *s = "\n\x1b[1;95mCompacted Summary:\x1b[0m\n";
        agent_publish(w, s, strlen(s));
    } else {
        agent_publish(w, "\nCompacted Summary:\n",
                      strlen("\nCompacted Summary:\n"));
    }
    agent_history_publish_limited(w, p, end, 80, 12000);
}

static const char *agent_history_skip_utf8_continuation(const char *p,
                                                        const char *end) {
    while (p < end && (((unsigned char)*p) & 0xc0) == 0x80) p++;
    return p;
}

static const char *agent_history_tail_start(const char *p, const char *end,
                                            int max_lines, size_t max_bytes,
                                            bool *truncated) {
    *truncated = false;
    if (p >= end) return p;

    const char *start = p;
    size_t len = (size_t)(end - p);
    if (max_bytes && len > max_bytes) {
        start = end - max_bytes;
        *truncated = true;
    }

    if (max_lines > 0) {
        const char *scan = end;
        if (scan > p && scan[-1] == '\n') scan--;
        const char *line_start = p;
        int lines = 0;
        while (scan > p) {
            scan--;
            if (*scan == '\n' && ++lines == max_lines) {
                line_start = scan + 1;
                break;
            }
        }
        if (line_start > p) *truncated = true;
        if (line_start > start) start = line_start;
    }

    return agent_history_skip_utf8_continuation(start, end);
}

static void agent_history_publish_limited(agent_worker *w, const char *p,
                                          const char *end, int max_lines,
                                          size_t max_bytes) {
    bool truncated = false;
    const char *start = agent_history_tail_start(p, end, max_lines, max_bytes,
                                                 &truncated);
    if (truncated)
        agent_publish(w, "\n... earlier history truncated; showing tail ...\n",
                      strlen("\n... earlier history truncated; showing tail ...\n"));
    agent_publish(w, start, (size_t)(end - start));
    if (end > start && end[-1] != '\n') agent_publish(w, "\n", 1);
}

static void agent_history_render_assistant(agent_worker *w, agent_chatlog *log,
                                           const char *p, const char *end) {
    agent_history_trim(&p, &end);
    if (p >= end) return;
    bool source_truncated = false;
    if (!log) (void)agent_history_tail_start(p, end,
                                   AGENT_HISTORY_ASSISTANT_MAX_LINES,
                                   AGENT_HISTORY_ASSISTANT_MAX_BYTES,
                                   &source_truncated);
    bool use_color = isatty(STDOUT_FILENO) != 0;
    agent_tail_capture tail = {
        .cap = source_truncated ? AGENT_HISTORY_ASSISTANT_MAX_BYTES : 0,
    };
    agent_token_renderer renderer = {
        .engine = w->engine,
        .worker = w,
        .format_thinking = true,
        /* History replay should look like the original live output: the user is
         * switching back to a session, not reading a different transcript
         * format.  Tool calls are still dry-rendered below, so replay never
         * executes tools or mutates transcript state. */
        .chatlog = log,
        .log_only = log != NULL,
        .format_markdown = !log,
        .use_color = !log && use_color && !source_truncated,
        .last_output_newline = true,
        .capture = source_truncated ? &tail : NULL,
    };
    agent_qwen_tool_parser qwen_tool = {.state = AGENT_QWEN_TOOL_SEARCH};
    agent_stream_renderer stream = {
        .renderer = &renderer,
        .parser = &qwen_tool,
        .replay = true,
    };

    /* Dry-run replay: the same streaming projection hides Qwen tool and renders
     * semantic tool lines, but no tool is executed and no transcript state is
     * changed.  The saved KV payload remains the only authority for resume. */
    agent_stream_text(&stream, p, (size_t)(end - p), true);
    renderer_finish(&renderer);
    agent_qwen_tool_parser_free(&qwen_tool);

    if (source_truncated) {
        size_t tail_len = 0;
        char *tail_text = agent_tail_capture_take(&tail, &tail_len);
        bool rendered_truncated = tail.total > tail_len;
        bool line_truncated = false;
        const char *tail_start =
            agent_history_tail_start(tail_text, tail_text + tail_len,
                                     AGENT_HISTORY_ASSISTANT_MAX_LINES,
                                     AGENT_HISTORY_ASSISTANT_MAX_BYTES,
                                     &line_truncated);
        if (use_color) agent_publish(w, "\x1b[90m", 5);
        agent_publish(w,
                      "\n... earlier assistant history truncated; showing tail ...\n",
                      strlen("\n... earlier assistant history truncated; showing tail ...\n"));
        (void)rendered_truncated;
        agent_publish(w, tail_start, (size_t)(tail_text + tail_len - tail_start));
        if (tail_len && tail_text[tail_len - 1] != '\n') agent_publish(w, "\n", 1);
        if (use_color) agent_publish(w, "\x1b[0m", 4);
        free(tail_text);
    }
}

/* Re-render saved transcript text for /history and /switch.  It intentionally
 * uses the same assistant/token renderer as live output, so restored history
 * looks like the original terminal stream instead of raw rendered-chat text. */
static void agent_history_render_text(agent_worker *w, const char *text,
                                      size_t len, int user_turns) {
    if (user_turns <= 0) return;
    if (user_turns > AGENT_HISTORY_MAX_TURNS)
        user_turns = AGENT_HISTORY_MAX_TURNS;

    const char *end = text + len;
    agent_history_render_compaction_summary(w, text, len);

    bool tool_only = false;
    const char *p = agent_history_start_for_turns(text, len, user_turns,
                                                  &tool_only);
    if (p >= end) {
        agent_publish(w, "\n(no user history)\n", strlen("\n(no user history)\n"));
        return;
    }

    bool color = isatty(STDOUT_FILENO) != 0;
    if (color) agent_publish(w, "\n\x1b[90m", strlen("\n\x1b[90m"));
    else agent_publish(w, "\n", 1);
    if (tool_only) {
        agent_publishf(w, "--- session history: recent tool/assistant events ---\n");
    } else {
        agent_publishf(w, "--- session history: last %d user turn%s ---\n",
                       user_turns, user_turns == 1 ? "" : "s");
    }
    if (color) agent_publish(w, "\x1b[0m", 4);

    while (p < end) {
        agent_history_mark mark = AGENT_HISTORY_MARK_NONE;
        size_t mark_len = 0;
        const char *m = agent_history_next_marker(p, end, &mark, &mark_len);
        if (!m) break;
        const char *content = m + mark_len;
        agent_history_mark next_mark = AGENT_HISTORY_MARK_NONE;
        size_t next_len = 0;
        const char *next = agent_history_next_marker(content, end,
                                                     &next_mark, &next_len);
        const char *content_end = next ? next : end;
        const char *tp = content, *te = content_end;
        agent_history_trim(&tp, &te);

        if (mark == AGENT_HISTORY_MARK_USER) {
            if (agent_history_is_tool_user(tp, te)) {
                const char *payload_start = tp;
                const char *payload_end = te;
                (void)agent_history_tool_result_payload(&payload_start,
                                                        &payload_end);
                if (color) {
                    const char *s = "\x1b[90mTool result:\n";
                    agent_publish(w, s, strlen(s));
                } else {
                    agent_publish(w, "Tool result:\n", strlen("Tool result:\n"));
                }
                agent_history_publish_limited(w, payload_start, payload_end,
                                              12, 3000);
                if (color) agent_publish(w, "\x1b[0m", 4);
            } else {
                if (color) {
                    const char *s = "\x1b[1;32mUser:\x1b[0m\n";
                    agent_publish(w, s, strlen(s));
                } else {
                    agent_publish(w, "User:\n", strlen("User:\n"));
                }
                agent_history_publish_limited(w, tp, te, 24, 6000);
            }
        } else if (mark == AGENT_HISTORY_MARK_ASSISTANT) {
            if (color) {
                const char *s = "\x1b[1;37mAssistant:\x1b[0m\n";
                agent_publish(w, s, strlen(s));
            } else {
                agent_publish(w, "Assistant:\n", strlen("Assistant:\n"));
            }
            agent_history_render_assistant(w, NULL, tp, te);
        }
        p = content_end;
    }

    if (color) {
        const char *s = "\x1b[90m--- end history ---\x1b[0m\n";
        agent_publish(w, s, strlen(s));
    } else {
        agent_publish(w, "--- end history ---\n", strlen("--- end history ---\n"));
    }
}

/* Replay native frames through the same terminal renderer as live output. */
static char *agent_inkling_history(agent_worker *w, const q36_tokens *t, size_t *len) {
    buf history = {0};
    native_tool_stream stream = {0};
    bool assistant = false, user = false, content = false;
    for (int i = 0; i < t->len; i++) {
        int token = t->v[i];
        size_t n;
        char *piece = q36_token_text(w->engine, token, &n);
        if (!strcmp(piece, "<|message_model|>")) {
            if (!assistant) buf_puts(&history, "<|im_start|>assistant\n");
            assistant = true;
        } else if (token == q36_token_eos(w->engine)) {
            buf_puts(&history, "<|im_end|>\n");
            assistant = false;
        } else if (!assistant) {
            if (!strcmp(piece, "<|message_user|>") || !strcmp(piece, "<|message_tool|>")) {
                buf_puts(&history, "<|im_start|>user\n");
                user = true;
            } else if (!strcmp(piece, "<|end_message|>")) {
                if (user) buf_puts(&history, "<|im_end|>\n");
                user = content = false;
            } else if (!strcmp(piece, "<|content_text|>")) content = user;
            else if (content) buf_append(&history, piece, n);
        }
        free(piece);
        if (assistant) {
            piece = inkling_tool_piece(&stream, w->engine, token, true, &n);
            buf_append(&history, piece, n);
            free(piece);
        }
    }
    native_tool_reset(&stream);
    *len = history.len;
    return buf_take(&history);
}

/* Keep private recipients out of /history, including interrupted turns. */
static char *agent_muse_history(const char *text,size_t *len) {
    buf history={0};
    const char *p=text;
    while ((p=strstr(p,"<|start|>"))) {
        p+=strlen("<|start|>");
        const char *body=strstr(p,"<|message|>");
        if (!body) break;
        char *role=xstrndup(p,body-p);
        body+=strlen("<|message|>");
        const char *end=strstr(body,"<|eo");
        if (!end) end=body+strlen(body);
        if (!strcmp(role,"user") || !strncmp(role,"tool ",5)) {
            buf_puts(&history,"<|im_start|>user\n");
            if (*role=='t') buf_puts(&history,"Tool result\n");
            buf_append(&history,body,end-body);
            buf_puts(&history,"<|im_end|>\n");
        } else if (!strncmp(role,"assistant to=",13) && strcmp(role+13,"self")) {
            char *content=xstrndup(body,end-body);
            const char *recipient=role+13;
            bool visible=!strcmp(recipient,"user") || !strcmp(recipient,"commentary");
            char *call=visible ? NULL : muse_call_xml(recipient,content);
            if (visible || call)
                buf_printf(&history,"<|im_start|>assistant\n%s<|im_end|>\n",call ? call : content);
            free(call);
            free(content);
        }
        free(role);
        p=end;
    }
    *len=history.len;
    return buf_take(&history);
}

static char *agent_nano_history(agent_worker *w, const q36_tokens *t, size_t *len) {
    q36_engine *e=w->engine;
    int user=agent_special_token_id(e,"[INST]"), reply=agent_special_token_id(e,"[/INST]");
    int tool=agent_special_token_id(e,"[TOOL_RESULTS]"), result=agent_special_token_id(e,"[/TOOL_RESULTS]");
    int system=agent_special_token_id(e,"[SYSTEM_PROMPT]");
    enum {SKIP,USER,TOOL,ASSISTANT} role=SKIP;
    native_tool_stream stream={0};
    buf history={0};
    for (int i=0;i<t->len;i++) {
        int id=t->v[i];
        if (id==user || id==tool || id==system || id==reply || id==result || id==q36_token_eos(e)) {
            if (role==TOOL) buf_puts(&history,"</tool_result>");
            if (role!=SKIP) buf_puts(&history,"<|im_end|>\n");
            native_tool_reset(&stream);
            stream.chat=(q36_chat_stream){0};
            role=id==user ? USER : id==tool ? TOOL : id==reply || id==result ? ASSISTANT : SKIP;
            if (role==ASSISTANT) buf_puts(&history,"<|im_start|>assistant\n");
            else if (role!=SKIP) buf_puts(&history,"<|im_start|>user\n");
            if (role==TOOL) buf_puts(&history,"<tool_result>");
        } else if (role!=SKIP) {
            size_t n;
            char *piece=role==ASSISTANT ? nano_tool_piece(&stream,e,id,false,&n) : q36_token_text(e,id,&n);
            buf_append(&history,piece,n);
            free(piece);
        }
    }
    native_tool_reset(&stream);
    *len=history.len;
    return buf_take(&history);
}

static char *agent_history_text(agent_worker *w, const q36_tokens *t, size_t *len) {
    if (q36_engine_is_nemochonk(w->engine)) return agent_nano_history(w,t,len);
    if (q36_engine_is_inkling(w->engine)) return agent_inkling_history(w, t, len);
    char *text = q36_kvstore_render_tokens_text(w->engine, t, len);
    if (text && q36_engine_is_muse(w->engine)) {
        char *history = agent_muse_history(text, len);
        free(text);
        text = history;
    }
    return text;
}

/* Old sessions have only the retained transcript. Replay assistant text
 * through the same filter as live output, without running any tools. */
static bool chatlog_recover(agent_worker *w, agent_chatlog *log, const q36_tokens *t) {
    size_t len;
    char *text = agent_history_text(w, t, &len);
    if (!text) return false;
    const char gap[] = "Recovered from saved context. Earlier compacted turns may be missing.";
    chatlog_record(log, "event", gap, sizeof(gap)-1);
    const char *p = text, *end = text + len;
    while (p < end) {
        agent_history_mark role;
        size_t n;
        const char *m = agent_history_next_marker(p, end, &role, &n);
        if (!m) break;
        p = m + n;
        if (role == AGENT_HISTORY_MARK_EOS) continue;
        const char *next = agent_history_next_marker(p, end, NULL, NULL);
        if (!next) next = end;
        if (role == AGENT_HISTORY_MARK_ASSISTANT) {
            agent_history_render_assistant(w, log, p, next);
            chatlog_finish_line(log);
        } else if (!agent_history_is_tool_user(p, next)) {
            const char *body = p;
            agent_history_trim(&body, &next);
            bool summary = agent_history_has_prefix(body, next, "[q36-agent compacted");
            if (!summary) log->turn++;
            chatlog_record(log, summary ? "event" : "user", body, next - body);
        }
        p = next;
    }
    free(text);
    return chatlog_finish_line(log);
}

/* Render recent saved transcript text without mutating the live session. */
static bool agent_worker_show_history(agent_worker *w, int user_turns,
                                      char *err, size_t err_len) {
    if (!worker_is_idle(w)) {
        snprintf(err, err_len, "model is busy");
        return false;
    }
    size_t text_len = 0;
    char *text = agent_history_text(w, &w->transcript, &text_len);
    if (!text) {
        snprintf(err, err_len, "failed to render session text");
        return false;
    }
    agent_history_render_text(w, text, text_len, user_turns);
    free(text);
    return true;
}

typedef struct {
    q36_kvstore_entry entry;
    char *title;
} agent_session_list_item;

static int agent_session_list_cmp_recent(const void *a, const void *b) {
    const agent_session_list_item *sa = a, *sb = b;
    uint64_t ta = sa->entry.last_used ? sa->entry.last_used : sa->entry.created_at;
    uint64_t tb = sb->entry.last_used ? sb->entry.last_used : sb->entry.created_at;
    if (ta < tb) return 1;
    if (ta > tb) return -1;
    return strcmp(sa->entry.sha, sb->entry.sha);
}

static void agent_session_list_free(agent_session_list_item *v, int n) {
    for (int i = 0; i < n; i++) {
        q36_kvstore_entry_free(&v[i].entry);
        free(v[i].title);
    }
    free(v);
}

static void agent_session_list_push(agent_session_list_item **v, int *len,
                                    int *cap, q36_kvstore_entry entry,
                                    char *title) {
    if (*len == *cap) {
        *cap = *cap ? *cap * 2 : 16;
        *v = xrealloc(*v, (size_t)*cap * sizeof((*v)[0]));
    }
    (*v)[(*len)++] = (agent_session_list_item){
        .entry = entry,
        .title = title,
    };
}

/* Print resumable sessions from ~/.q36/kvcache.  sysprompt.kv is intentionally
 * ignored because it is an implementation cache, not a user session. */
static void agent_worker_list_sessions(agent_worker *w) {
    DIR *d = opendir(w->cache_dir);
    if (!d) {
        printf("no sessions: %s\n", strerror(errno));
        return;
    }

    int cols = renderer_terminal_cols();
    size_t title_budget = cols > 16 ? (size_t)(cols - 12) : 20;
    if (title_budget > 160) title_budget = 160;

    agent_session_list_item *sessions = NULL;
    int sessions_len = 0, sessions_cap = 0;
    const uint8_t model_id = (uint8_t)q36_engine_model_id(w->engine);
    struct dirent *de;
    while ((de = readdir(d)) != NULL) {
        char sha[41];
        if (!q36_kvstore_sha_hex_name(de->d_name, sha)) continue;
        char *path = q36_kvstore_path_join(w->cache_dir, de->d_name);
        q36_kvstore_entry e = {0};
        if (q36_kvstore_read_entry_file(path, sha, &e)) {
            if (e.model_id == model_id) {
                char *title = agent_session_title_from_file(path, title_budget);
                agent_session_list_push(&sessions, &sessions_len, &sessions_cap,
                                        e, title);
            } else {
                q36_kvstore_entry_free(&e);
            }
        }
        free(path);
    }
    closedir(d);
    if (!sessions_len) {
        printf("no saved sessions\n");
        return;
    }

    qsort(sessions, (size_t)sessions_len, sizeof(sessions[0]),
          agent_session_list_cmp_recent);

    bool color = isatty(STDOUT_FILENO) != 0;
    const char *sha_on = color ? "\x1b[1;96m" : "";
    const char *title_on = color ? "\x1b[1;97m" : "";
    const char *help_on = color ? "\x1b[97m" : "";
    const char *dim = color ? "\x1b[90m" : "";
    const char *reset = color ? "\x1b[0m" : "";

    for (int i = 0; i < sessions_len; i++) {
        q36_kvstore_entry *e = &sessions[i].entry;
        char age[32];
        agent_format_age(e->last_used ? e->last_used : e->created_at,
                         age, sizeof(age));
        printf("%s%.8s%s %s>%s %s%s%s\n",
               sha_on, e->sha, reset, dim, reset,
               title_on, sessions[i].title, reset);
        printf("         %s> %s, %u tokens, %.2f MB%s%s\n\n",
               dim, age, e->tokens,
               (double)e->file_size / (1024.0 * 1024.0),
               e->payload_bytes == 0 ? ", stripped" : "",
               reset);
    }
    printf("%sUse /switch <id> to select a session, /del <id> to remove, "
           "/strip <id> to strip KV cache.%s\n",
           help_on, reset);
    agent_session_list_free(sessions, sessions_len);
}

typedef struct {
    char sha[41];
    uint64_t last_used;
} agent_completion_session;

typedef struct {
    agent_completion_session *v;
    int len;
    int cap;
} agent_completion_sessions;

static void agent_completion_sessions_push(agent_completion_sessions *s,
                                           const char sha[41],
                                           uint64_t last_used) {
    if (s->len == s->cap) {
        s->cap = s->cap ? s->cap * 2 : 16;
        s->v = xrealloc(s->v, (size_t)s->cap * sizeof(s->v[0]));
    }
    memcpy(s->v[s->len].sha, sha, 41);
    s->v[s->len].last_used = last_used;
    s->len++;
}

static int agent_completion_session_cmp(const void *a, const void *b) {
    const agent_completion_session *sa = a, *sb = b;
    if (sa->last_used < sb->last_used) return 1;
    if (sa->last_used > sb->last_used) return -1;
    return strcmp(sa->sha, sb->sha);
}

/* Tab completion for /switch.  Suggestions are sorted by recent use and accept
 * either an empty prefix or any unambiguous hex prefix. */
static void agent_switch_completion_callback(const char *buf,
                                             linenoiseCompletions *lc) {
    agent_worker *w = agent_completion_worker;
    static const char cmd[] = "/switch";
    const size_t cmd_len = sizeof(cmd) - 1;
    if (!w || !buf || strncmp(buf, cmd, cmd_len) != 0) return;

    const char *p = buf + cmd_len;
    if (*p && *p != ' ' && *p != '\t') return;
    while (*p == ' ' || *p == '\t') p++;

    const char *prefix = p;
    size_t prefix_len = strlen(prefix);
    for (size_t i = 0; i < prefix_len; i++) {
        if (!isxdigit((unsigned char)prefix[i])) return;
    }
    if (prefix_len > 40) return;

    DIR *d = opendir(w->cache_dir);
    if (!d) return;

    agent_completion_sessions sessions = {0};
    const uint8_t model_id = (uint8_t)q36_engine_model_id(w->engine);
    struct dirent *de;
    while ((de = readdir(d)) != NULL) {
        char sha[41];
        if (!q36_kvstore_sha_hex_name(de->d_name, sha)) continue;
        if (prefix_len && strncasecmp(sha, prefix, prefix_len) != 0) continue;

        uint64_t last_used = 0;
        char *path = q36_kvstore_path_join(w->cache_dir, de->d_name);
        q36_kvstore_entry e = {0};
        if (q36_kvstore_read_entry_file(path, sha, &e)) {
            if (e.model_id == model_id) last_used = e.last_used;
            else last_used = UINT64_MAX;
            q36_kvstore_entry_free(&e);
        } else {
            last_used = UINT64_MAX;
        }
        free(path);
        if (last_used == UINT64_MAX) continue;
        agent_completion_sessions_push(&sessions, sha, last_used);
    }
    closedir(d);

    qsort(sessions.v, (size_t)sessions.len, sizeof(sessions.v[0]),
          agent_completion_session_cmp);
    for (int i = 0; i < sessions.len; i++) {
        char line[64];
        int sha_chars = prefix_len > 8 ? 40 : 8;
        snprintf(line, sizeof(line), "/switch %.*s",
                 sha_chars, sessions.v[i].sha);
        linenoiseAddCompletion(lc, line);
    }
    free(sessions.v);
}

/* Resolve a user-provided SHA prefix to exactly one saved session file. */
static bool agent_worker_find_session(agent_worker *w, const char *prefix,
                                      char sha_out[41], char **path_out,
                                      char *err, size_t err_len) {
    size_t plen = strlen(prefix);
    if (plen == 0 || plen > 40) {
        snprintf(err, err_len, "invalid session SHA prefix");
        return false;
    }
    for (size_t i = 0; i < plen; i++) {
        if (!isxdigit((unsigned char)prefix[i])) {
            snprintf(err, err_len, "invalid session SHA prefix");
            return false;
        }
    }

    DIR *d = opendir(w->cache_dir);
    if (!d) {
        snprintf(err, err_len, "%s", strerror(errno));
        return false;
    }
    int matches = 0;
    char match_sha[41] = {0};
    char *match_path = NULL;
    const uint8_t model_id = (uint8_t)q36_engine_model_id(w->engine);
    struct dirent *de;
    while ((de = readdir(d)) != NULL) {
        char sha[41];
        if (!q36_kvstore_sha_hex_name(de->d_name, sha)) continue;
        if (strncasecmp(sha, prefix, plen) != 0) continue;
        char *path = q36_kvstore_path_join(w->cache_dir, de->d_name);
        q36_kvstore_entry e = {0};
        bool same_model = q36_kvstore_read_entry_file(path, sha, &e) &&
                          e.model_id == model_id;
        q36_kvstore_entry_free(&e);
        if (!same_model) {
            free(path);
            continue;
        }
        matches++;
        if (matches == 1) {
            memcpy(match_sha, sha, sizeof(match_sha));
            match_path = path;
        } else {
            free(path);
        }
    }
    closedir(d);
    if (matches == 0) {
        snprintf(err, err_len, "no saved session matches %.40s", prefix);
        return false;
    }
    if (matches > 1) {
        snprintf(err, err_len, "session prefix %.40s is ambiguous", prefix);
        free(match_path);
        return false;
    }
    memcpy(sha_out, match_sha, 41);
    *path_out = match_path;
    return true;
}

static bool agent_worker_delete_session(agent_worker *w, const char *prefix,
                                        char sha_out[41],
                                        char *err, size_t err_len) {
    char sha[41];
    char *path = NULL;
    if (!agent_worker_find_session(w, prefix, sha, &path, err, err_len))
        return false;
    if (unlink(path) != 0) {
        snprintf(err, err_len, "%s", strerror(errno));
        free(path);
        return false;
    }
    if (sha_out) memcpy(sha_out, sha, 41);
    free(path);
    return true;
}

/* Strip the heavy backend payload from a saved session while preserving its
 * rendered transcript. Loading such a file later tokenizes the text and
 * rebuilds the live KV with a full prefill. */
static bool agent_worker_strip_session(agent_worker *w, const char *prefix,
                                       char sha_out[41],
                                       uint32_t *tokens_out,
                                       char *err, size_t err_len) {
    if (err && err_len) err[0] = '\0';
    char sha[41];
    char *path = NULL;
    if (!agent_worker_find_session(w, prefix, sha, &path, err, err_len))
        return false;

    FILE *fp = fopen(path, "rb");
    if (!fp) {
        snprintf(err, err_len, "%s", strerror(errno));
        free(path);
        return false;
    }

    q36_kvstore_entry hdr = {0};
    uint32_t text_bytes = 0;
    char *text = NULL;
    char *title = NULL;
    bool ok = q36_kvstore_read_header(fp, &hdr, &text_bytes) &&
              agent_kv_read_text(fp, text_bytes, &text, err, err_len);
    if (ok && (hdr.ext_flags & Q36_KVSTORE_EXT_SESSION_TITLE))
        ok = agent_kv_read_title_trailer(fp, &hdr, &title, err, err_len);
    fclose(fp);
    if (!ok) {
        if (!err[0]) snprintf(err, err_len, "failed to read session");
        free(title);
        free(text);
        free(path);
        return false;
    }

    char actual_sha[41];
    agent_kv_identity_sha(&hdr, text, text_bytes, title, actual_sha);
    if (strcmp(actual_sha, sha)) {
        snprintf(err, err_len, "cached session identity does not match file name");
        free(title);
        free(text);
        free(path);
        return false;
    }

    if (hdr.ext_flags & Q36_KVSTORE_EXT_SESSION_IMAGES) {
        if (sha_out) memcpy(sha_out,sha,41);
        if (tokens_out) *tokens_out=hdr.tokens;
        free(title);
        free(text);
        free(path);
        return true;
    }

    q36_tokens stripped_tokens = {0};
    q36_tokenize_rendered_chat(w->engine, text, &stripped_tokens);
    uint32_t stripped_token_count = (uint32_t)stripped_tokens.len;
    q36_tokens_free(&stripped_tokens);

    agent_buf tmpl = {0};
    agent_buf_puts(&tmpl, path);
    agent_buf_puts(&tmpl, ".tmp.XXXXXX");
    char *tmp = agent_buf_take(&tmpl);
    int fd = mkstemp(tmp);
    if (fd < 0) {
        snprintf(err, err_len, "%s", strerror(errno));
        free(tmp);
        free(text);
        free(path);
        return false;
    }

    fp = fdopen(fd, "wb");
    if (!fp) {
        snprintf(err, err_len, "%s", strerror(errno));
        close(fd);
        unlink(tmp);
        free(tmp);
        free(text);
        free(path);
        return false;
    }

    uint8_t h[Q36_KVSTORE_FIXED_HEADER];
    uint64_t now = (uint64_t)time(NULL);
    q36_kvstore_fill_header(h, hdr.model_id, hdr.quant_bits, hdr.reason, hdr.ext_flags,
                            stripped_token_count, hdr.hits, hdr.ctx_size,
                            hdr.created_at, now, 0);
    uint8_t tb[4];
    q36_kvstore_le_put32(tb, text_bytes);

    errno = 0;
    ok = fwrite(h, 1, sizeof(h), fp) == sizeof(h) &&
         fwrite(tb, 1, sizeof(tb), fp) == sizeof(tb) &&
         fwrite(text, 1, text_bytes, fp) == text_bytes &&
         (!(hdr.ext_flags & Q36_KVSTORE_EXT_SESSION_TITLE) ||
          agent_kv_write_title_trailer(fp, title, err, err_len)) &&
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
    if (!ok) {
        snprintf(err, err_len, "%s",
                 saved_errno ? strerror(saved_errno) : "failed to write stripped session");
        unlink(tmp);
    } else {
        if (sha_out) memcpy(sha_out, sha, 41);
        if (tokens_out) *tokens_out = stripped_token_count;
    }

    free(tmp);
    free(title);
    free(text);
    free(path);
    return ok;
}

/* Load a saved session KV into the live transcript and optionally replay recent
 * history for the human. */
static bool agent_worker_switch_session(agent_worker *w, const char *prefix,
                                        int history_turns,
                                        char *err, size_t err_len) {
    if (!worker_is_idle(w)) {
        snprintf(err, err_len, "model is busy");
        return false;
    }
    char sha[41];
    char *path = NULL;
    if (!agent_worker_find_session(w, prefix, sha, &path, err, err_len))
        return false;

    bool stripped = false;
    q36_kvstore_entry entry = {0};
    if (q36_kvstore_read_entry_file(path, sha, &entry)) {
        stripped = entry.payload_bytes == 0;
        q36_kvstore_entry_free(&entry);
    }
    if (stripped) {
        printf("rebuilding stripped session %.8s from rendered text...\n", sha);
        fflush(stdout);
    }

    q36_tokens loaded = {0};
    agent_kv_session_meta meta = {0};
    bool ok = agent_kv_load_path(w, path, sha, NULL, 0, &loaded, &meta,
                                 err, err_len);
    agent_chatlog log = {0};
    if (ok) {
        int restored = chatlog_new(&log) ? chatlog_restore(&log, sha, meta.text_digest) : -1;
        if (restored < 0 || (!restored && !chatlog_recover(w, &log, &loaded))) {
            snprintf(err, err_len, "restoring chat log: %s", strerror(errno));
            if (log.path) unlink(log.path);
            chatlog_close(&log);
            q36_session_invalidate(w->session);
            ok = false;
        }
    }
    if (ok) {
        chatlog_close(&w->chatlog);
        w->chatlog = log;
        w->chatlog_needs_prompt = !meta.has_chatlog_prompt;
        agent_worker_images_clear(w);
        w->images=meta.images;
        w->files=meta.files;
        w->image_count=w->image_cap=meta.count;
        meta.images=NULL;
        meta.files=NULL;
        meta.count=0;
        q36_tokens_free(&w->transcript);
        w->transcript = loaded;
        free(w->session_title);
        w->session_title = meta.title ? xstrdup(meta.title) : xstrdup("(no user prompt)");
        w->session_created_at = meta.created_at ? meta.created_at : (uint64_t)time(NULL);
        memcpy(w->session_sha, sha, sizeof(w->session_sha));
        free(w->legacy_session_path_to_delete);
        w->legacy_session_path_to_delete = meta.legacy_identity ? xstrdup(path) : NULL;
        agent_worker_note_system_prompt_seen(w);
        w->refresh_tools = meta.has_vision_tool != q36_engine_has_vision(w->engine);
        w->datetime_context_injected = true;
        w->thinking_enabled = agent_initial_thinking_enabled(w->cfg);
        pthread_mutex_lock(&w->mu);
        w->user_activity = true;
        w->session_dirty = false;
        w->status.state = AGENT_WORKER_IDLE;
        if (!w->api) w->status.ctx_used = w->transcript.len;
        w->status.ctx_size = w->cfg->gen.ctx_size;
        w->status.prefill_tps = 0.0;
        w->status.greedy_sampling = false;
        w->status.error[0] = '\0';
        agent_wake_locked(w);
        pthread_mutex_unlock(&w->mu);
        printf("switched to session %.8s (%d tokens%s)\n",
               sha, w->transcript.len, stripped ? ", rebuilt from text" : "");
        if (history_turns > 0)
            (void)agent_worker_show_history(w, history_turns, err, err_len);
    } else {
        q36_tokens_free(&loaded);
    }
    agent_kv_session_meta_free(&meta);
    free(path);
    return ok;
}

/* ============================================================================
 * Tool Argument Parsing And File Tool Helpers
 * ============================================================================
 */

static int agent_parse_timeout(const char *s) {
    if (!s || !s[0]) return 3600;
    char *end = NULL;
    double v = strtod(s, &end);
    if (end == s || v <= 0.0 || !isfinite(v)) return 3600;
    if (v < 1.0) v = 1.0;
    if (v > 24.0 * 3600.0) v = 24.0 * 3600.0;
    return (int)v;
}

static int agent_parse_int_default(const char *s, int def, int min, int max) {
    if (!s || !s[0]) return def;
    char *end = NULL;
    long v = strtol(s, &end, 10);
    if (end == s) return def;
    while (*end == ' ' || *end == '\t' || *end == '\r' || *end == '\n') end++;
    if (*end) return def;
    if (v < min) v = min;
    if (v > max) v = max;
    return (int)v;
}

static bool agent_parse_bool_default(const char *s, bool def) {
    if (!s || !s[0]) return def;
    if (!strcasecmp(s, "true") || !strcasecmp(s, "yes") || !strcmp(s, "1"))
        return true;
    if (!strcasecmp(s, "false") || !strcasecmp(s, "no") || !strcmp(s, "0"))
        return false;
    return def;
}

#define AGENT_FILE_MAX_BYTES (16*1024*1024)
#define AGENT_READ_DEFAULT_LINES 500
#define AGENT_TOOL_RESULT_RESERVE_TOKENS 1024
#define AGENT_EDIT_UPTO_MIN_PREFIX_BYTES 64
#define AGENT_EDIT_UPTO_MIN_PREFIX_LINES 2
/* Leave room for the private summary without crossing the next KV growth tier. */
#define AGENT_COMPACT_SOFT_PERCENT 70
#define AGENT_COMPACT_MIN_FREE_TOKENS 8192
#define AGENT_COMPACT_TAIL_DIVISOR 10
#define AGENT_COMPACT_TAIL_CAP_TOKENS 50000
#define AGENT_COMPACT_SUMMARY_MAX_TOKENS 4096

static bool agent_context_should_compact(int ctx, int used) {
    if (ctx <= 0 || used <= 0) return false;
    if (used >= (ctx * AGENT_COMPACT_SOFT_PERCENT) / 100) return true;
    int free_threshold = AGENT_COMPACT_MIN_FREE_TOKENS;
    int proportional = ctx / 4;
    if (free_threshold > proportional) free_threshold = proportional;
    return ctx - used <= free_threshold;
}

static int agent_think_close_rank_limit(int think_tokens, int start_tokens) {
    return q36_think_close_rank_limit(think_tokens, start_tokens);
}

typedef struct {
    size_t start;
    size_t content_end;
    size_t end;
} agent_line_span;

typedef struct {
    agent_line_span *v;
    int len;
    int cap;
} agent_line_spans;

static void agent_line_spans_free(agent_line_spans *spans) {
    free(spans->v);
    memset(spans, 0, sizeof(*spans));
}

static void agent_line_spans_push(agent_line_spans *spans, agent_line_span span) {
    if (spans->len == spans->cap) {
        spans->cap = spans->cap ? spans->cap * 2 : 128;
        spans->v = xrealloc(spans->v, (size_t)spans->cap * sizeof(spans->v[0]));
    }
    spans->v[spans->len++] = span;
}

/* Split a text buffer into line spans.  content_end excludes CR/LF so callers
 * can print or compare line content without newline spelling differences. */
static void agent_split_lines(const char *data, size_t len, agent_line_spans *spans) {
    size_t pos = 0;
    while (pos < len) {
        size_t start = pos;
        while (pos < len && data[pos] != '\n' && data[pos] != '\r') pos++;
        size_t content_end = pos;
        if (pos < len) {
            if (data[pos] == '\r' && pos + 1 < len && data[pos + 1] == '\n')
                pos += 2;
            else
                pos++;
        }
        agent_line_spans_push(spans, (agent_line_span){
            .start = start,
            .content_end = content_end,
            .end = pos,
        });
    }
}

static FILE *agent_open_regular_file(const char *path) {
    char expanded[PATH_MAX];
    if (!agent_expand_home_path(path, expanded, sizeof(expanded))) {
        errno = ENAMETOOLONG;
        return NULL;
    }
    int fd = open(expanded, O_RDONLY | O_NONBLOCK | O_CLOEXEC);
    if (fd < 0) return NULL;
    struct stat st;
    int rc = fstat(fd, &st);
    if (rc != 0 || !S_ISREG(st.st_mode)) {
        int saved = rc != 0 ? errno : EINVAL;
        close(fd);
        errno = saved;
        return NULL;
    }
    FILE *fp = fdopen(fd, "rb");
    if (!fp) { int saved = errno; close(fd); errno = saved; }
    return fp;
}

static int agent_read_file_bytes(const char *path, char **data, size_t *len,
                                 char *err, size_t errlen) {
    FILE *fp = agent_open_regular_file(path);
    if (!fp) {
        snprintf(err, errlen, "open %s: %s", path, strerror(errno));
        return -1;
    }
    char *buf = NULL;
    size_t used = 0, cap = 0;
    char tmp[8192];
    while (true) {
        size_t n = fread(tmp, 1, sizeof(tmp), fp);
        if (n) {
            if (used + n > AGENT_FILE_MAX_BYTES) {
                fclose(fp);
                free(buf);
                snprintf(err, errlen, "file too large: %s exceeds %d bytes",
                         path, AGENT_FILE_MAX_BYTES);
                return -1;
            }
            if (used + n + 1 > cap) {
                cap = cap ? cap * 2 : 8192;
                while (cap < used + n + 1) cap *= 2;
                buf = xrealloc(buf, cap);
            }
            memcpy(buf + used, tmp, n);
            used += n;
            buf[used] = '\0';
        }
        if (n < sizeof(tmp)) {
            if (ferror(fp)) {
                snprintf(err, errlen, "read %s: %s", path, strerror(errno));
                fclose(fp);
                free(buf);
                return -1;
            }
            break;
        }
    }
    fclose(fp);
    if (!buf) buf = xstrdup("");
    *data = buf;
    *len = used;
    return 0;
}

static int agent_line_for_offset(const agent_line_spans *spans, size_t offset) {
    if (!spans || spans->len <= 0) return 1;
    for (int i = 0; i < spans->len; i++) {
        if (offset < spans->v[i].end) return i + 1;
    }
    return spans->len;
}

static bool agent_old_new_line_effect(const char *old_data, size_t old_len,
                                      const char *new_data, size_t new_len,
                                      size_t edit_offset, size_t replaced_len,
                                      int *start_line, int *end_line,
                                      int *delta) {
    agent_line_spans old_spans = {0};
    agent_line_spans new_spans = {0};
    agent_split_lines(old_data, old_len, &old_spans);
    agent_split_lines(new_data, new_len, &new_spans);
    bool ok = old_spans.len > 0;
    if (ok) {
        size_t old_last = edit_offset;
        if (replaced_len > 0) old_last = edit_offset + replaced_len - 1;
        if (old_last >= old_len) old_last = old_len ? old_len - 1 : 0;
        if (start_line) *start_line = agent_line_for_offset(&old_spans, edit_offset);
        if (end_line) *end_line = agent_line_for_offset(&old_spans, old_last);
        if (delta) *delta = new_spans.len - old_spans.len;
    }
    agent_line_spans_free(&old_spans);
    agent_line_spans_free(&new_spans);
    return ok;
}

static void agent_edit_result_append_context(agent_buf *b,
                                             const char *path,
                                             const char *data, size_t len,
                                             int anchor_start,
                                             int anchor_end);

static char *agent_edit_result(const char *path,
                                       int start_line, int end_line, int delta,
                                       const char *new_data, size_t new_len,
                                       const char *kind) {
    agent_buf b = {.limit = AGENT_TOOL_MAX_BYTES};
    char msg[PATH_MAX + 180];
    snprintf(msg, sizeof(msg), "Edited %s using %s\n", path, kind);
    agent_buf_puts(&b, msg);
    if (start_line > 0 && end_line >= start_line) {
        snprintf(msg, sizeof(msg),
                 "Touched old lines %d-%d; current post-edit context follows.\n",
                 start_line, end_line);
        agent_buf_puts(&b, msg);
        if (delta != 0) {
            snprintf(msg, sizeof(msg),
                     "Line shift: old lines after %d moved by %+d (old line %d is now line %d). Re-read before relying on old line numbers there.\n",
                     end_line, delta, end_line + 1, end_line + 1 + delta);
            agent_buf_puts(&b, msg);
        }
    }
    if (start_line > 0 && end_line >= start_line) {
        int new_anchor_end = end_line + delta;
        if (new_anchor_end < start_line) new_anchor_end = start_line;
        agent_edit_result_append_context(&b, path, new_data, new_len,
                                         start_line, new_anchor_end);
    }
    return agent_buf_take(&b);
}

static void agent_worker_set_more(agent_worker *w, const char *path,
                                  int next_line, bool bare) {
    if (path != w->more_path)
        snprintf(w->more_path, sizeof(w->more_path), "%s", path ? path : "");
    w->more_next_line = next_line;
    w->more_bare = bare;
    w->more_valid = path && path[0] && next_line > 0;
    w->more_byte_offset = 0;
    w->more_mid_line = false;
}


/* Read file text for the model.  Normal mode shows plain line numbers.  Raw
 * mode is reserved for cases where line decoration would corrupt the payload
 * being inspected. */
static char *agent_read_range_from(agent_worker *w, const char *path, int start_line,
                              int max_lines, bool whole_file, bool bare,
                              bool set_more, off_t offset, bool mid_line) {
    if (!path || !path[0]) return xstrdup("Tool error: read requires path\n");
    agent_buf out = {0}, body = {0};
    FILE *fp = agent_open_regular_file(path);
    if (!fp) goto failed;
    struct stat st;
    if (fstat(fileno(fp), &st) != 0) goto failed;
    if (!S_ISREG(st.st_mode)) { errno = EINVAL; goto failed; }
    if (start_line < 1) start_line = 1;
    if (max_lines <= 0) max_lines = AGENT_READ_DEFAULT_LINES;
    int c, line = 1, lines = 0;
    if (offset > 0) {
        if (fseeko(fp, offset, SEEK_SET) != 0) goto failed;
        line = start_line;
    }
    while (line < start_line && (c = fgetc(fp)) != EOF) {
        if (c == '\r') {
            int next = fgetc(fp);
            if (next != '\n' && next != EOF) ungetc(next, fp);
        }
        if (c == '\n' || c == '\r') line++;
    }
    bool beginning = !mid_line, prefix = true;
    int last_line = 0;
    while ((whole_file || lines < max_lines) && (c = fgetc(fp)) != EOF) {
        if (body.len >= AGENT_TOOL_MAX_BYTES - 4096 &&
            ((c & 0xc0) != 0x80 || body.len >= AGENT_TOOL_MAX_BYTES - 4096 + 3)) {
            ungetc(c, fp);
            break;
        }
        if (!c) {
            agent_buf_puts(&out, "Tool error: read encountered binary data\n");
            goto done;
        }
        last_line = line;
        if (prefix && !bare) {
            char label[80];
            snprintf(label, sizeof(label), "%d%s ", line, beginning ? "" : " (continued)");
            agent_buf_puts(&body, label);
        }
        prefix = false;
        beginning = false;
        char ch = (char)c;
        if (c == '\r') {
            int next = fgetc(fp);
            if (bare) agent_buf_append(&body, &ch, 1);
            if (next == '\n') {
                ch = '\n';
            } else {
                if (next != EOF) ungetc(next, fp);
                if (bare) ch = 0;
                else ch = '\n';
            }
        }
        if (ch) agent_buf_append(&body, &ch, 1);
        if (c == '\n' || c == '\r') {
            if (line == INT_MAX) { errno = EOVERFLOW; goto failed; }
            line++;
            lines++;
            beginning = prefix = true;
        }
    }
    if (ferror(fp)) goto failed;
    off_t next_offset = ftello(fp);
    if (next_offset < 0) goto failed;
    c = fgetc(fp);
    bool more = c != EOF;
    if (ferror(fp)) goto failed;
    if (whole_file && more) {
        agent_buf_puts(&out, "Tool error: whole read exceeds the 128 KiB output limit; use read and more for chunks\n");
        goto done;
    }
    if (!bare) {
        char header[PATH_MAX + 128];
        snprintf(header, sizeof(header), "%s: lines %d-%d%s\n", path,
                 last_line ? start_line : 0, last_line, more ? " (partial read)" : " (end of file)");
        agent_buf_puts(&out, header);
    }
    agent_buf_append(&out, body.ptr, body.len);
    if (more) {
        char note[256];
        snprintf(note, sizeof(note), "\n[Read truncated. continue_offset=%d; continue_byte_offset=%lld%s. Call more to continue.]\n",
                 line, (long long)next_offset, beginning ? "" : " (within line)");
        agent_buf_puts(&out, note);
    }
    if (set_more) {
        agent_worker_set_more(w, more ? path : NULL, more ? line : 0, bare);
        w->more_byte_offset = next_offset;
        w->more_mid_line = !beginning;
    }
    free(body.ptr);
    fclose(fp);
    return agent_buf_take(&out);
failed:
    agent_buf_puts(&out, "Tool error: read failed: ");
    agent_buf_puts(&out, strerror(errno));
    agent_buf_puts(&out, "\n");
done:
    if (fp) fclose(fp);
    free(body.ptr);
    if (set_more) agent_worker_set_more(w, NULL, 0, false);
    return agent_buf_take(&out);
}

static char *agent_read_range(agent_worker *w, const char *path, int start_line,
                              int max_lines, bool whole_file, bool bare,
                              bool set_more) {
    return agent_read_range_from(w, path, start_line, max_lines, whole_file,
                                 bare, set_more, 0, false);
}

static char *agent_tool_read(agent_worker *w, const agent_tool_call *call) {
    const char *path = agent_tool_arg_value(call, "path");
    bool whole = agent_parse_bool_default(agent_tool_arg_value(call, "whole"), false);
    int start = agent_parse_int_default(agent_tool_arg_value(call, "start_line"),
                                        1, 1, INT_MAX);
    int count = agent_parse_int_default(agent_tool_arg_value(call, "max_lines"),
                                        AGENT_READ_DEFAULT_LINES, 1, INT_MAX);
    bool raw = agent_parse_bool_default(agent_tool_arg_value(call, "raw"), false);
    return agent_read_range(w, path, start, count, whole, raw, true);
}

static char *agent_tool_more(agent_worker *w, const agent_tool_call *call) {
    int count = agent_parse_int_default(agent_tool_arg_value(call, "count"),
                                        AGENT_READ_DEFAULT_LINES, 1, INT_MAX);
    if (!w->more_valid) return xstrdup("Tool error: no previous output to continue\n");
    return agent_read_range_from(w, w->more_path, w->more_next_line, count, false,
                                 w->more_bare, true, w->more_byte_offset, w->more_mid_line);
}

static char *agent_tool_write(agent_worker *w, const agent_tool_call *call) {
    (void)w;
    const char *path = agent_tool_arg_value(call, "path");
    const char *content = agent_tool_arg_value(call, "content");
    if (!path || !path[0]) return xstrdup("Tool error: write requires path\n");
    if (!content) return xstrdup("Tool error: write requires content\n");
    size_t len = strlen(content);
    char *terminated = NULL;
    if ((!len || content[len-1] != '\n') &&
        agent_parse_bool_default(agent_tool_arg_value(call, "final_newline"), false)) {
        terminated = xmalloc(len + 2);
        memcpy(terminated, content, len);
        terminated[len++] = '\n';
        terminated[len] = '\0';
        content = terminated;
    }
    char err[256];
    int rc = agent_replace_file(path, content, len, NULL, 0, err, sizeof(err));
    free(terminated);
    if (rc != 0) {
        agent_buf b = {0};
        agent_buf_puts(&b, "Tool error: ");
        agent_buf_puts(&b, err);
        agent_buf_puts(&b, "\n");
        return agent_buf_take(&b);
    }
    char msg[PATH_MAX + 160];
    snprintf(msg, sizeof(msg), "Wrote %zu bytes to %s\n", len, path);
    return xstrdup(msg);
}

static char *agent_tool_list(const agent_tool_call *call) {
    const char *path = agent_tool_arg_value(call, "path");
    if (!path || !path[0]) path = ".";
    char expanded[PATH_MAX];
    if (!agent_expand_home_path(path, expanded, sizeof(expanded)))
        return xstrdup("Tool error: list path is too long\n");
    DIR *dir = opendir(expanded);
    if (!dir) {
        agent_buf b = {0};
        agent_buf_puts(&b, "Tool error: opendir failed: ");
        agent_buf_puts(&b, strerror(errno));
        agent_buf_puts(&b, "\n");
        return agent_buf_take(&b);
    }
    agent_buf out = {.limit = AGENT_TOOL_MAX_BYTES};
    char hdr[PATH_MAX + 64];
    snprintf(hdr, sizeof(hdr), "%s:\n", path);
    agent_buf_puts(&out, hdr);
    struct dirent *de;
    int shown = 0;
    while ((de = readdir(dir)) != NULL && shown < 300) {
        if (!strcmp(de->d_name, ".") || !strcmp(de->d_name, "..")) continue;
        char full[PATH_MAX];
        if (snprintf(full, sizeof(full), "%s/%s", expanded, de->d_name) >=
            (int)sizeof(full)) continue;
        struct stat st;
        if (lstat(full, &st) != 0) continue;
        char type = S_ISDIR(st.st_mode) ? 'd' :
                    S_ISLNK(st.st_mode) ? 'l' :
                    S_ISREG(st.st_mode) ? '-' : '?';
        char line[PATH_MAX + 96];
        snprintf(line, sizeof(line), "%c %10lld %s%s\n", type,
                 (long long)st.st_size, de->d_name, S_ISDIR(st.st_mode) ? "/" : "");
        agent_buf_puts(&out, line);
        shown++;
    }
    if (de) agent_buf_puts(&out, "... more entries omitted ...\n");
    closedir(dir);
    return agent_buf_take(&out);
}

/* ============================================================================
 * Edit And Search Tools
 * ============================================================================
 */

static bool agent_same_file_version(const struct stat *a, const struct stat *b) {
#ifdef __APPLE__
    struct timespec am = a->st_mtimespec, bm = b->st_mtimespec;
    struct timespec ac = a->st_ctimespec, bc = b->st_ctimespec;
#else
    struct timespec am = a->st_mtim, bm = b->st_mtim;
    struct timespec ac = a->st_ctim, bc = b->st_ctim;
#endif
    return a->st_dev == b->st_dev && a->st_ino == b->st_ino &&
           a->st_size == b->st_size && a->st_nlink == b->st_nlink &&
           am.tv_sec == bm.tv_sec && am.tv_nsec == bm.tv_nsec &&
           ac.tv_sec == bc.tv_sec && ac.tv_nsec == bc.tv_nsec;
}

#ifdef __linux__
/* Linux stores ACLs as xattrs too. A metadata copy failure must abort the
 * replacement, not silently remove access rules from the edited file. */
static int agent_copy_file_xattrs(int src, int dst) {
    if (fremovexattr(dst, "system.posix_acl_access") != 0 &&
        errno != ENODATA && errno != ENOTSUP) return -1;
    ssize_t count = flistxattr(src, NULL, 0);
    if (count < 0) return errno == ENOTSUP ? 0 : -1;
    if (!count) return 0;
    char *names = xmalloc((size_t)count);
    count = flistxattr(src, names, (size_t)count);
    int rc = -1, saved_errno;
    if (count < 0) goto done;
    for (ssize_t pos = 0; pos < count;) {
        const char *name = names + pos;
        ssize_t len = fgetxattr(src, name, NULL, 0);
        if (len < 0) goto done;
        void *value = xmalloc(len ? (size_t)len : 1);
        ssize_t readlen = fgetxattr(src, name, value, (size_t)len);
        int copied = readlen < 0 ? -1 : fsetxattr(dst, name, value, (size_t)readlen, 0);
        int saved_errno = errno;
        free(value);
        errno = saved_errno;
        if (copied != 0) goto done;
        pos += (ssize_t)strlen(name) + 1;
    }
    rc = 0;
done:
    saved_errno = errno;
    free(names);
    errno = saved_errno;
    return rc;
}
#endif

/* Commit only complete files. Follow existing symlinks, but refuse hard links:
 * an atomic rename cannot preserve their shared-inode semantics. The version
 * checks catch concurrent edits, though unrelated writers do not take a lock. */
static int agent_replace_file(const char *path, const char *data, size_t len,
                              const char *expected, size_t expected_len,
                              char *err, size_t errlen) {
    char expanded[PATH_MAX];
    if (!agent_expand_home_path(path, expanded, sizeof(expanded))) {
        snprintf(err, errlen, "path is too long");
        return -1;
    }
    path = expanded;
    char target[PATH_MAX], temp[PATH_MAX] = "";
    struct stat before, after;
    int src = -1, fd = -1, rc = -1;
    bool exists = lstat(path, &before) == 0;
    if (!exists && errno != ENOENT) goto failed;
    if (exists) {
        if (!realpath(path, target)) goto failed;
        src = open(target, O_RDWR | O_NONBLOCK | O_NOFOLLOW);
        if (src < 0 || fstat(src, &before) != 0) goto failed;
        if (!S_ISREG(before.st_mode) || before.st_nlink != 1) {
            snprintf(err, errlen, "refusing to replace non-regular or hard-linked file: %.160s", path);
            goto done;
        }
        if (expected) {
            if (before.st_size < 0 || (uintmax_t)before.st_size != expected_len)
                goto changed;
            char buf[8192];
            size_t pos = 0;
            while (pos < expected_len) {
                size_t count = expected_len - pos;
                if (count > sizeof(buf)) count = sizeof(buf);
                ssize_t n = read(src, buf, count);
                if (n < 0 && errno == EINTR) continue;
                if (n < 0) goto failed;
                if (!n || memcmp(buf, expected + pos, (size_t)n)) goto changed;
                pos += (size_t)n;
            }
        }
    } else {
        if (expected) goto changed;
        if (snprintf(target, sizeof(target), "%s", path) >= (int)sizeof(target)) {
            errno = ENAMETOOLONG;
            goto failed;
        }
    }
    if (snprintf(temp, sizeof(temp), "%s.q36-XXXXXX", target) >= (int)sizeof(temp)) {
        temp[0] = 0;
        errno = ENAMETOOLONG;
        goto failed;
    }
    fd = mkstemp(temp);
    if (fd < 0) { temp[0] = 0; goto failed; }
    if (!exists) {
        /* Let open apply the process umask without changing it in this thread. */
        if (unlink(temp) != 0) goto failed;
        close(fd);
        fd = open(temp, O_WRONLY | O_CREAT | O_EXCL, 0666);
        if (fd < 0) { temp[0] = 0; goto failed; }
    }
    for (size_t pos = 0; pos < len;) {
        ssize_t n = write(fd, data + pos, len - pos);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) { if (!n) errno = EIO; goto failed; }
        pos += (size_t)n;
    }
    if (exists) {
        if (fchown(fd, before.st_uid, before.st_gid) != 0) goto failed;
        if (fchmod(fd, before.st_mode & 07777) != 0) goto failed;
#ifdef __APPLE__
        if (fcopyfile(src, fd, NULL, COPYFILE_ACL | COPYFILE_XATTR) != 0) goto failed;
#elif defined(__linux__)
        if (agent_copy_file_xattrs(src, fd) != 0) goto failed;
#endif
    }
    if (fsync(fd) != 0) goto failed;
    if (close(fd) != 0) { fd = -1; goto failed; }
    fd = -1;
    if (exists) {
        char resolved[PATH_MAX];
        if (!realpath(path, resolved) || strcmp(resolved, target) ||
            stat(target, &after) != 0 || !agent_same_file_version(&before, &after))
            goto changed;
        if (rename(temp, target) != 0) goto failed;
    } else {
        /* Unlike rename, link will not overwrite a concurrently created file. */
        if (link(temp, target) != 0) goto failed;
        unlink(temp);
    }
    temp[0] = 0;
    rc = 0;
    goto done;
changed:
    snprintf(err, errlen, "file changed while editing; read it again: %.160s", path);
    goto done;
failed:
    snprintf(err, errlen, "replace %.160s: %.64s", path, strerror(errno));
done:
    if (fd >= 0) close(fd);
    if (src >= 0) close(src);
    if (temp[0]) unlink(temp);
    return rc;
}


static void agent_edit_result_append_line(agent_buf *b, const char *data,
                                          const agent_line_span *sp,
                                          int line) {
    char prefix[64];
    snprintf(prefix, sizeof(prefix), "%d ", line);
    agent_buf_puts(b, prefix);
    agent_buf_append(b, data + sp->start, sp->content_end - sp->start);
    agent_buf_puts(b, "\n");
}

/* Successful edits return the nearby post-edit file shape.  This spends cheap
 * prefill tokens to save expensive model retries: the model immediately sees
 * shifted line numbers, braces, semicolons, and accidental duplication. */
static void agent_edit_result_append_context(agent_buf *b,
                                             const char *path,
                                             const char *data, size_t len,
                                             int anchor_start,
                                             int anchor_end) {
    enum {
        CONTEXT_BEFORE = 5,
        CONTEXT_AFTER = 8,
        EDITED_CONTEXT_HEAD = 18,
        EDITED_CONTEXT_TAIL = 18
    };

    agent_line_spans spans = {0};
    agent_split_lines(data, len, &spans);
    if (spans.len <= 0) {
        agent_line_spans_free(&spans);
        return;
    }

    if (anchor_start < 1) anchor_start = 1;
    if (anchor_start > spans.len) anchor_start = spans.len;
    if (anchor_end < anchor_start) anchor_end = anchor_start;
    if (anchor_end > spans.len) anchor_end = spans.len;

    int ctx_start = anchor_start - CONTEXT_BEFORE;
    if (ctx_start < 1) ctx_start = 1;
    int ctx_end = anchor_end + CONTEXT_AFTER;
    if (ctx_end > spans.len) ctx_end = spans.len;

    char hdr[PATH_MAX + 160];
    snprintf(hdr, sizeof(hdr),
             "Current file around edit: %s lines %d-%d of %d\n",
             path, ctx_start, ctx_end, spans.len);
    agent_buf_puts(b, hdr);

    int edited_lines = anchor_end - anchor_start + 1;
    if (edited_lines <= EDITED_CONTEXT_HEAD + EDITED_CONTEXT_TAIL) {
        for (int line = ctx_start; line <= ctx_end; line++)
            agent_edit_result_append_line(b, data, &spans.v[line - 1], line);
    } else {
        int head_end = anchor_start + EDITED_CONTEXT_HEAD - 1;
        int tail_start = anchor_end - EDITED_CONTEXT_TAIL + 1;
        for (int line = ctx_start; line <= head_end; line++)
            agent_edit_result_append_line(b, data, &spans.v[line - 1], line);
        snprintf(hdr, sizeof(hdr),
                 "... %d edited lines omitted ...\n",
                 tail_start - head_end - 1);
        agent_buf_puts(b, hdr);
        for (int line = tail_start; line <= ctx_end; line++)
            agent_edit_result_append_line(b, data, &spans.v[line - 1], line);
    }

    agent_line_spans_free(&spans);
}

static const char *agent_memmem_simple(const char *hay, size_t hay_len,
                                       const char *needle, size_t needle_len) {
    if (!needle_len) return hay;
    if (needle_len > hay_len) return NULL;
    size_t last = hay_len - needle_len;
    for (size_t i = 0; i <= last; i++) {
        if (hay[i] == needle[0] && !memcmp(hay + i, needle, needle_len))
            return hay + i;
    }
    return NULL;
}

static bool agent_find_unique(const char *data, size_t len,
                              const char *needle, size_t needle_len,
                              const char **match, const char *label,
                              char *err, size_t err_len) {
    if (!needle || needle_len == 0) {
        snprintf(err, err_len, "%s anchor is empty", label);
        return false;
    }
    const char *first = agent_memmem_simple(data, len, needle, needle_len);
    if (!first) {
        snprintf(err, err_len, "%s anchor not found", label);
        return false;
    }
    size_t after_first = (size_t)(first - data) + 1;
    const char *second = after_first <= len ?
        agent_memmem_simple(data + after_first, len - after_first,
                            needle, needle_len) : NULL;
    if (second) {
        snprintf(err, err_len, "%s anchor is not unique", label);
        return false;
    }
    *match = first;
    return true;
}

/* Find an anchor only in the suffix after start.
 *
 * Anchored edits use "head [upto] tail": the head fixes the edit start, and
 * the tail should delimit the first unique end point after that start. A tail
 * may legitimately appear earlier in the file, so checking global uniqueness
 * would reject valid edits.
 */
static bool agent_find_unique_after(const char *data, size_t len,
                                    const char *start,
                                    const char *needle, size_t needle_len,
                                    const char **match, const char *label,
                                    char *err, size_t err_len) {
    if (!needle || needle_len == 0) {
        snprintf(err, err_len, "%s anchor is empty", label);
        return false;
    }
    if (start < data || start > data + len) {
        snprintf(err, err_len, "%s search starts outside file", label);
        return false;
    }
    size_t off = (size_t)(start - data);
    const char *first = agent_memmem_simple(data + off, len - off,
                                            needle, needle_len);
    if (!first) {
        snprintf(err, err_len, "%s anchor not found after old head", label);
        return false;
    }
    size_t after_first = (size_t)(first - data) + 1;
    const char *second = after_first <= len ?
        agent_memmem_simple(data + after_first, len - after_first,
                            needle, needle_len) : NULL;
    if (second) {
        snprintf(err, err_len, "%s anchor is not unique after old head", label);
        return false;
    }
    *match = first;
    return true;
}

static bool agent_edit_old_may_be_closing_tag(const char *text, size_t len) {
    size_t i = 0;
    while (i < len && (text[i] == ' ' || text[i] == '\t' ||
                       text[i] == '\r' || text[i] == '\n'))
        i++;
    return i < len && text[i] == '<';
}

static bool agent_edit_old_is_only_space(const char *text, size_t len) {
    for (size_t i = 0; i < len; i++) {
        if (text[i] != ' ' && text[i] != '\t' &&
            text[i] != '\r' && text[i] != '\n')
            return false;
    }
    return true;
}

static bool agent_span_has_nonspace(const char *s, size_t len) {
    for (size_t i = 0; i < len; i++) {
        if (!isspace((unsigned char)s[i])) return true;
    }
    return false;
}

static bool agent_edit_old_prefix_mature_for_upto(const char *old, size_t old_len) {
    if (old_len < AGENT_EDIT_UPTO_MIN_PREFIX_BYTES) return false;
    int nonempty_lines = 0;
    bool line_has_text = false;
    for (size_t i = 0; i < old_len; i++) {
        if (old[i] == '\n') {
            if (line_has_text) nonempty_lines++;
            line_has_text = false;
        } else if (!isspace((unsigned char)old[i])) {
            line_has_text = true;
        }
    }
    return nonempty_lines >= AGENT_EDIT_UPTO_MIN_PREFIX_LINES;
}

static bool agent_edit_old_ready_for_upto(const char *old, size_t old_len) {
    if (!old_len || strstr(old, "[upto]")) return false;
    if (!agent_edit_old_prefix_mature_for_upto(old, old_len)) return false;
    size_t end = old_len;
    while (end > 0 && (old[end - 1] == ' ' || old[end - 1] == '\t' ||
                       old[end - 1] == '\r'))
        end--;
    return end > 0 && old[end - 1] == '\n';
}

/* While the model streams an edit old=... argument, stop it from retyping a
 * large exact old block once the emitted prefix is already a unique file
 * anchor.  The next sampled token is inspected before eval: if it would keep
 * writing old text rather than close the parameter, the caller evaluates a
 * complete "[upto]" marker line instead. */
static bool agent_edit_upto_forcer_should_replace(agent_edit_upto_forcer *forcer,
                                                  agent_qwen_tool_parser *p,
                                                  const char *next_text,
                                                  size_t next_len) {
    if (!forcer || !p) return false;
    bool in_edit_old = p->state == AGENT_QWEN_TOOL_PARAM_VALUE &&
        p->current.name && strcmp(p->current.name, "edit") == 0 &&
        p->param_name && strcmp(p->param_name, "old") == 0;
    if (!in_edit_old) {
        forcer->active = false;
        forcer->done = false;
        return false;
    }
    if (!forcer->active) {
        forcer->active = true;
        forcer->done = false;
    }
    if (forcer->done)
        return false;
    if (agent_edit_old_may_be_closing_tag(next_text, next_len) ||
        agent_edit_old_is_only_space(next_text, next_len))
        return false;

    const char *path = agent_tool_arg_value(&p->current, "path");
    if (!path || !path[0] || p->param_value_start > p->raw_len) return false;

    const char *old = p->raw + p->param_value_start;
    size_t old_len = p->raw_len - p->param_value_start;
    if (!agent_edit_old_ready_for_upto(old, old_len)) return false;

    char err[256];
    char *data = NULL;
    size_t len = 0;
    if (agent_read_file_bytes(path, &data, &len, err, sizeof(err)) != 0)
        return false;

    const char *match = NULL;
    bool unique = agent_find_unique(data, len, old, old_len, &match,
                                    "old prefix", err, sizeof(err));
    free(data);
    if (unique) {
        forcer->done = true;
        return true;
    }
    return false;
}

/* Diagnose whitespace without accepting a fuzzy edit. Only quote indentation
 * from a file line whose remaining contents are unique. */
static void agent_edit_indent_hint(const char *data, size_t len,
                                   const char *old, size_t old_len,
                                   char *err, size_t err_len) {
    size_t start = 0;
    for (int checked = 0; start < old_len && checked < 16; checked++) {
        size_t end = start;
        while (end < old_len && old[end] != '\n') end++;
        size_t text = start, spaces = 0, tabs = 0;
        while (text < end && (old[text] == ' ' || old[text] == '\t')) {
            if (old[text++] == ' ') spaces++; else tabs++;
        }
        if (text < end) {
            size_t found_spaces = 0, found_tabs = 0;
            int found_line = 0, matches = 0, line = 1;
            for (size_t pos = 0; pos < len; line++) {
                size_t stop = pos;
                while (stop < len && data[stop] != '\n') stop++;
                size_t content = pos, ns = 0, nt = 0;
                while (content < stop && (data[content] == ' ' || data[content] == '\t')) {
                    if (data[content++] == ' ') ns++; else nt++;
                }
                if (stop - content == end - text &&
                    !memcmp(data + content, old + text, end - text)) {
                    found_spaces = ns;
                    found_tabs = nt;
                    found_line = line;
                    if (++matches > 1) break;
                }
                pos = stop < len ? stop + 1 : len;
            }
            if (matches == 1 && (found_spaces != spaces || found_tabs != tabs)) {
                snprintf(err, err_len,
                    "old text anchor not found. File line %d has %zu leading spaces and %zu tabs; "
                    "old has %zu spaces and %zu tabs. Read raw=true and copy the indentation exactly.",
                    found_line, found_spaces, found_tabs, spaces, tabs);
                return;
            }
        }
        start = end < old_len ? end + 1 : old_len;
    }
}

static bool agent_edit_find_old_span(const char *data, size_t len,
                                     const char *old, bool allow_upto,
                                     const char **match,
                                     size_t *match_len, bool *anchored,
                                     char *err, size_t err_len) {
    static const char marker[] = "[upto]";
    size_t old_len = strlen(old);
    const char *upto = strstr(old, marker);
    if (!allow_upto || !upto) {
        *anchored = false;
        if (!agent_find_unique(data, len, old, old_len, match, "old text",
                               err, err_len)) {
            if (old_len && !agent_memmem_simple(data, len, old, old_len))
                agent_edit_indent_hint(data, len, old, old_len, err, err_len);
            return false;
        }
        *match_len = old_len;
        return true;
    }
    if (strstr(upto + strlen(marker), marker)) {
        snprintf(err, err_len, "old text contains more than one [upto] marker");
        return false;
    }
    size_t head_len = (size_t)(upto - old);
    const char *tail = upto + strlen(marker);
    size_t tail_len = old_len - head_len - strlen(marker);
    /* Strip leading newline/CR from tail before searching.  The head already
     * includes the newline at its end, so the extra \n that follows [upto] in
     * the old text (whether injected by the forcer or written by the model)
     * must not be part of the tail needle -- the file after the head has no
     * duplicate newline. */
    while (tail_len > 0 && (*tail == '\n' || *tail == '\r')) {
        tail++;
        tail_len--;
    }
    if (!agent_span_has_nonspace(tail, tail_len)) {
        snprintf(err, err_len,
                 "old text after [upto] must include a unique tail anchor");
        return false;
    }
    const char *head_pos = NULL;
    const char *tail_pos = NULL;
    if (!agent_find_unique(data, len, old, head_len, &head_pos, "old head",
                           err, err_len))
        return false;
    if (!agent_find_unique_after(data, len, head_pos + head_len,
                                 tail, tail_len, &tail_pos, "old tail",
                                 err, err_len))
        return false;
    *anchored = true;
    *match = head_pos;
    *match_len = (size_t)(tail_pos - head_pos) + tail_len;
    return true;
}

#ifdef Q36_AGENT_TEST
static int agent_test_failures;

static void agent_test_assert(bool cond, const char *expr,
                              const char *file, int line) {
    if (cond) return;
    fprintf(stderr, "%s:%d: assertion failed: %s\n", file, line, expr);
    agent_test_failures++;
}

#define AGENT_TEST_ASSERT(expr) \
    agent_test_assert((expr), #expr, __FILE__, __LINE__)

static void test_agent_cache_lengths_are_bounded_by_file(void) {
    FILE *fp = tmpfile();
    AGENT_TEST_ASSERT(fp != NULL);
    if (!fp) return;
    AGENT_TEST_ASSERT(fwrite("abc", 1, 3, fp) == 3);
    rewind(fp);
    char *text = NULL;
    char err[128] = {0};
    AGENT_TEST_ASSERT(!agent_kv_read_text(fp, UINT32_MAX, &text,
                                         err, sizeof(err)));
    AGENT_TEST_ASSERT(text == NULL);
    fclose(fp);

    fp = tmpfile();
    AGENT_TEST_ASSERT(fp != NULL);
    if (!fp) return;
    uint8_t huge[4] = {0xff, 0xff, 0xff, 0xff};
    AGENT_TEST_ASSERT(fwrite(huge, 1, sizeof(huge), fp) == sizeof(huge));
    rewind(fp);
    q36_kvstore_entry hdr = {0};
    char *title = NULL;
    AGENT_TEST_ASSERT(!agent_kv_read_title_trailer(fp, &hdr, &title,
                                                   err, sizeof(err)));
    AGENT_TEST_ASSERT(title == NULL);
    fclose(fp);
}

static void test_agent_edit_upto_tail_newline_is_not_part_of_anchor(void) {
    const char *data =
        "CFLAGS = -Wall -Wextra -g\n"
        "LDFLAGS =\n"
        "\n"
        "all: bc\n"
        "\n"
        "bc: main.c\n"
        "\t$(CC) $(CFLAGS) -o bc main.c $(LDFLAGS)\n"
        "\n"
        "clean:\n"
        "\trm -f bc\n";
    const char *old =
        "CFLAGS = -Wall -Wextra -g\n"
        "LDFLAGS =\n"
        "\n"
        "all: bc\n"
        "\n"
        "bc: main.c\n"
        "\t$(CC) $(CFLAGS) -o bc main.c $(LDFLAGS)\n"
        "\n"
        "[upto]\n"
        "clean:\n";

    const char *match = NULL;
    size_t match_len = 0;
    bool anchored = false;
    char err[128] = {0};
    AGENT_TEST_ASSERT(!agent_edit_find_old_span(data, strlen(data), old, false,
                                                &match, &match_len, &anchored,
                                                err, sizeof(err)));
    AGENT_TEST_ASSERT(strstr(err, "not found") != NULL);
    err[0] = '\0';
    AGENT_TEST_ASSERT(agent_edit_find_old_span(data, strlen(data), old, true,
                                               &match, &match_len, &anchored,
                                               err, sizeof(err)));
    AGENT_TEST_ASSERT(anchored);
    AGENT_TEST_ASSERT(match == data);
    AGENT_TEST_ASSERT(match_len == strlen(data) - strlen("\trm -f bc\n"));
}

static void test_agent_edit_upto_requires_tail_after_newline_strip(void) {
    const char *data = "head\nbody\ntail\n";
    const char *old = "head\n[upto]\n";
    const char *match = NULL;
    size_t match_len = 0;
    bool anchored = false;
    char err[128] = {0};

    AGENT_TEST_ASSERT(!agent_edit_find_old_span(data, strlen(data), old, true,
                                                &match, &match_len, &anchored,
                                                err, sizeof(err)));
    AGENT_TEST_ASSERT(strstr(err, "must include a unique tail anchor") != NULL);
}

static void test_agent_qwen_tool_parser(void) {
    const char *raw =
        "<tool_call>\n"
        "<function=edit>\n"
        "<parameter=path>\n/tmp/a.c\n</parameter>\n"
        "<parameter=old>\nline one\nline two\n</parameter>\n"
        "<parameter=new>\nreplacement\n</parameter>\n"
        "</function>\n"
        "</tool_call>";
    agent_qwen_tool_parser p = {.state = AGENT_QWEN_TOOL_SEARCH};
    for (size_t i = 0; raw[i]; i++) agent_qwen_tool_feed(&p, raw + i, 1);
    AGENT_TEST_ASSERT(p.state == AGENT_QWEN_TOOL_DONE);
    AGENT_TEST_ASSERT(p.calls.len == 1);
    AGENT_TEST_ASSERT(!strcmp(p.calls.v[0].name, "edit"));
    AGENT_TEST_ASSERT(!strcmp(agent_tool_arg_value(&p.calls.v[0], "path"), "/tmp/a.c"));
    AGENT_TEST_ASSERT(!strcmp(agent_tool_arg_value(&p.calls.v[0], "old"),
                              "line one\nline two"));
    AGENT_TEST_ASSERT(!strcmp(agent_tool_arg_value(&p.calls.v[0], "new"),
                              "replacement"));
    agent_qwen_tool_parser_free(&p);
}

static void test_agent_chat_template_controls(void) {
    bool thinking = true;
    char *text = agent_chat_control_text(
        "  inspect this <|think_off|> carefully  ", &thinking);
    AGENT_TEST_ASSERT(!thinking);
    AGENT_TEST_ASSERT(!strcmp(text, "inspect this  carefully"));
    free(text);

    text = agent_chat_control_text("<|think_on|> continue", &thinking);
    AGENT_TEST_ASSERT(thinking);
    AGENT_TEST_ASSERT(!strcmp(text, "continue"));
    free(text);

    char *system = agent_build_system_prompt(
        "<|think_off|> custom system instructions", &thinking, false, false);
    AGENT_TEST_ASSERT(!thinking);
    AGENT_TEST_ASSERT(strstr(system, "# Tools") != NULL);
    AGENT_TEST_ASSERT(strstr(system, "custom system instructions") != NULL);
    AGENT_TEST_ASSERT(strstr(system, "<|think_off|>") == NULL);
    free(system);
}

static void test_agent_edit_upto_prompt_is_opt_in(void) {
    char *exact = agent_build_tools_prompt(false, false);
    char *upto = agent_build_tools_prompt(true, true);
    AGENT_TEST_ASSERT(strstr(exact,
        "To call multiple functions, output a separate, completely closed") != NULL);
    AGENT_TEST_ASSERT(strstr(exact, "Do NOT nest <tool_call> blocks.") != NULL);
    AGENT_TEST_ASSERT(strstr(exact,
        "provide your final answer directly to the user without any tool call") != NULL);
    AGENT_TEST_ASSERT(strstr(exact, "[upto]") == NULL);
    AGENT_TEST_ASSERT(strstr(upto, "[upto]") != NULL);
    AGENT_TEST_ASSERT(strstr(exact, "view_image") == NULL);
    AGENT_TEST_ASSERT(strstr(upto, "view_image") != NULL);
    free(exact);
    free(upto);
}

static void test_agent_tool_error_recovery(void) {
    AGENT_TEST_ASSERT(agent_tool_response_is_error(
        "Tool result 1 (edit):\nTool error: old text did not match\n"));
    AGENT_TEST_ASSERT(!agent_tool_response_is_error(
        "command took 2.0s\nerror: appears in captured output\n"));
    AGENT_TEST_ASSERT(!agent_tool_response_is_error(
        "{\"error\": null, \"result\": \"ok\"}"));
    AGENT_TEST_ASSERT(!agent_tool_response_is_error("throw new Error('example')"));
    char traceback[900];
    memset(traceback, 'x', sizeof(traceback));
    memcpy(traceback, "Traceback (most recent call last):", 34);
    traceback[sizeof(traceback) - 1] = '\0';
    AGENT_TEST_ASSERT(agent_tool_response_is_error(traceback));

    int failures = 0;
    char *text = agent_tool_response_add_warning(
        xstrdup("Tool error: first failure"), &failures);
    AGENT_TEST_ASSERT(failures == 1);
    AGENT_TEST_ASSERT(strstr(text,
        "⚠️ SYSTEM WARNING: The previous tool call returned an error. "
        "Diagnose the failure and retry with completely corrected arguments.") != NULL);
    free(text);

    text = agent_tool_response_add_warning(
        xstrdup("Tool error: second failure"), &failures);
    AGENT_TEST_ASSERT(failures == 2);
    AGENT_TEST_ASSERT(strstr(text,
        "⚠️ SYSTEM WARNING: 2 consecutive tool errors detected. "
        "Your previous approach is incorrect. You MUST use a fundamentally "
        "different approach or corrected arguments.") != NULL);
    free(text);

    text = agent_tool_response_add_warning(xstrdup("Tool result: ok"), &failures);
    AGENT_TEST_ASSERT(failures == 0);
    AGENT_TEST_ASSERT(!strcmp(text, "Tool result: ok"));
    free(text);
}

static void test_agent_streaming_defaults(void) {
    char *defv[] = {"q36-agent"};
    char *streamv[] = {"q36-agent", "--ssd-streaming"};
    char *streamctxv[] = {"q36-agent", "--ctx", "65536", "--ssd-streaming"};
    char *ctxstreamv[] = {"q36-agent", "--ssd-streaming", "--ctx", "49152"};
    char *streamcachev[] = {"q36-agent", "--ssd-streaming", "-ctk", "q8_0", "-ctv", "q4_0"};
    char *cachev[] = {"q36-agent", "-ctk", "q4_0", "-ctv", "f16"};
    char *cpuv[] = {"q36-agent", "--cpu"};
    char *metalv[] = {"q36-agent", "--metal"};
    char *vulkanv[] = {"q36-agent", "--vulkan"};
    char *uniformv[] = {"q36-agent", "--vulkan", "-ctk", "q8_0", "-ctv", "q8_0"};
    char *chunkv[] = {"q36-agent", "--prefill-chunk", "1024"};
    char *samplingv[] = {"q36-agent", "--temp", "0.7", "--top-k", "20",
                         "--top-p", "0.95", "--min-p", "0.05"};
    char *overridev[] = {"q36-agent", "--temp", "0.2", "--top-k", "7",
                         "--top-p", "0.6", "--min-p", "0.01", "--presence-penalty", "0"};
    char *budgetv[] = {"q36-agent", "--thinking-budget", "32000"};
    char *uptov[] = {"q36-agent", "--edit-upto"};
    agent_config def = parse_options(1, defv);
    char *loopv[] = {"q36-agent", "--no-loop-escaping"};
    AGENT_TEST_ASSERT(def.loop_escaping && !parse_options(2, loopv).loop_escaping);
    agent_config stream = parse_options(2, streamv);
    agent_config streamctx = parse_options(4, streamctxv);
    agent_config ctxstream = parse_options(4, ctxstreamv);
    agent_config streamcache = parse_options(6, streamcachev);
    agent_config cache = parse_options(5, cachev);
    agent_config cpu = parse_options(2, cpuv);
    agent_config metal = parse_options(2, metalv);
    agent_config vulkan = parse_options(2, vulkanv);
    agent_config uniform = parse_options(6, uniformv);
    agent_config chunk = parse_options(3, chunkv);
    agent_config sampling = parse_options(9, samplingv);
    agent_config override = parse_options(11, overridev);
    agent_config budget = parse_options(3, budgetv);
    agent_config upto = parse_options(2, uptov);
    q36_apply_sampling_defaults(NULL, Q36_THINK_NONE, &override.gen.sampling);

    AGENT_TEST_ASSERT(!def.engine.ssd_streaming);
    AGENT_TEST_ASSERT(def.gen.n_predict == 100000);
    AGENT_TEST_ASSERT(def.gen.thinking_budget == 50000);
    AGENT_TEST_ASSERT(budget.gen.thinking_budget == 32000);
    AGENT_TEST_ASSERT(!def.edit_upto);
    AGENT_TEST_ASSERT(upto.edit_upto);
    AGENT_TEST_ASSERT(def.gen.ctx_size == AGENT_RESIDENT_CTX);
    AGENT_TEST_ASSERT(metal.gen.ctx_size == AGENT_RESIDENT_CTX);
    AGENT_TEST_ASSERT(vulkan.gen.ctx_size == AGENT_RESIDENT_CTX);
    AGENT_TEST_ASSERT(vulkan.engine.cache_type_k == Q36_KV_CACHE_AUTO);
    AGENT_TEST_ASSERT(vulkan.engine.cache_type_v == Q36_KV_CACHE_AUTO);
    AGENT_TEST_ASSERT(uniform.engine.cache_type_k == Q36_KV_CACHE_Q8_0);
    AGENT_TEST_ASSERT(uniform.engine.cache_type_v == Q36_KV_CACHE_Q8_0);
    AGENT_TEST_ASSERT(def.engine.prefill_chunk == 0);
#ifndef Q36_NO_GPU
    q36_context_memory auto_metal = q36_context_memory_estimate_configured(
        Q36_BACKEND_METAL, 4096, def.engine.prefill_chunk,
        Q36_KV_CACHE_Q8_0, Q36_KV_CACHE_Q4_0);
    AGENT_TEST_ASSERT(auto_metal.prefill_cap == 1024);
#endif
#ifdef Q36_NO_GPU
    AGENT_TEST_ASSERT(def.engine.cache_type_k == Q36_KV_CACHE_F16);
    AGENT_TEST_ASSERT(def.engine.cache_type_v == Q36_KV_CACHE_F16);
#elif defined(Q36_METAL)
    AGENT_TEST_ASSERT(def.engine.cache_type_k == Q36_KV_CACHE_Q8_0);
    AGENT_TEST_ASSERT(def.engine.cache_type_v == Q36_KV_CACHE_Q4_0);
#else
    AGENT_TEST_ASSERT(def.engine.cache_type_k == Q36_KV_CACHE_AUTO);
    AGENT_TEST_ASSERT(def.engine.cache_type_v == Q36_KV_CACHE_AUTO);
#endif
    AGENT_TEST_ASSERT(stream.engine.ssd_streaming);
    AGENT_TEST_ASSERT(stream.gen.ctx_size == AGENT_STREAMING_CTX);
    AGENT_TEST_ASSERT(stream.engine.prefill_chunk == 0);
    AGENT_TEST_ASSERT(chunk.engine.prefill_chunk == 1024);
    AGENT_TEST_ASSERT(stream.engine.cache_type_k == Q36_KV_CACHE_F16);
    AGENT_TEST_ASSERT(stream.engine.cache_type_v == Q36_KV_CACHE_F16);
    AGENT_TEST_ASSERT(streamctx.engine.ssd_streaming);
    AGENT_TEST_ASSERT(streamctx.gen.ctx_size == 65536);
    AGENT_TEST_ASSERT(ctxstream.engine.ssd_streaming);
    AGENT_TEST_ASSERT(ctxstream.gen.ctx_size == 49152);
    AGENT_TEST_ASSERT(streamcache.engine.cache_type_k == Q36_KV_CACHE_Q8_0);
    AGENT_TEST_ASSERT(streamcache.engine.cache_type_v == Q36_KV_CACHE_Q4_0);
    AGENT_TEST_ASSERT(cache.engine.cache_type_k == Q36_KV_CACHE_Q4_0);
    AGENT_TEST_ASSERT(cache.engine.cache_type_v == Q36_KV_CACHE_F16);
    AGENT_TEST_ASSERT(!cpu.engine.ssd_streaming);
    AGENT_TEST_ASSERT(cpu.engine.cache_type_k == Q36_KV_CACHE_F16);
    AGENT_TEST_ASSERT(cpu.engine.cache_type_v == Q36_KV_CACHE_F16);
    AGENT_TEST_ASSERT(sampling.gen.sampling.temperature == 0.7f);
    AGENT_TEST_ASSERT(sampling.gen.sampling.top_k == 20);
    AGENT_TEST_ASSERT(sampling.gen.sampling.top_p == 0.95f);
    AGENT_TEST_ASSERT(sampling.gen.sampling.min_p == 0.05f);
    AGENT_TEST_ASSERT(override.gen.sampling.temperature == 0.2f);
    AGENT_TEST_ASSERT(override.gen.sampling.top_k == 7);
    AGENT_TEST_ASSERT(override.gen.sampling.top_p == 0.6f);
    AGENT_TEST_ASSERT(override.gen.sampling.min_p == 0.01f);
    AGENT_TEST_ASSERT(override.gen.sampling.temperature_set);
    AGENT_TEST_ASSERT(override.gen.sampling.top_k_set);
    AGENT_TEST_ASSERT(override.gen.sampling.top_p_set);
    AGENT_TEST_ASSERT(override.gen.sampling.min_p_set);
    AGENT_TEST_ASSERT(override.gen.sampling.presence_penalty_set);
    AGENT_TEST_ASSERT(override.gen.sampling.presence_penalty == 0);
}

static void test_agent_thinking_budget_modes(void) {
    char *defv[] = {"q36-agent"};
    char *lowv[] = {"q36-agent", "--thinking-budget", "8000"};
    char *mediumv[] = {"q36-agent", "--thinking-budget", "16000"};
    char *highv[] = {"q36-agent", "--thinking-budget", "24000"};
    char *xhighv[] = {"q36-agent", "--thinking-budget", "24001"};
    char *explicitv[] = {"q36-agent", "--think-medium"};
    agent_config cfg = parse_options(1, defv);
    agent_resolve_thinking_config(&cfg, true);
    AGENT_TEST_ASSERT(cfg.gen.think_mode == Q36_THINK_XHIGH);
    AGENT_TEST_ASSERT(cfg.gen.thinking_budget == 50000);

    cfg = parse_options(3, lowv);
    agent_resolve_thinking_config(&cfg, true);
    AGENT_TEST_ASSERT(cfg.gen.think_mode == Q36_THINK_LOW);
    AGENT_TEST_ASSERT(agent_think_close_rank_limit(7999, cfg.gen.thinking_budget) == 0);
    AGENT_TEST_ASSERT(agent_think_close_rank_limit(8000, cfg.gen.thinking_budget) == 1);
    AGENT_TEST_ASSERT(agent_think_close_rank_limit(8000, 50000) == 0);

    cfg = parse_options(3, mediumv);
    agent_resolve_thinking_config(&cfg, true);
    AGENT_TEST_ASSERT(cfg.gen.think_mode == Q36_THINK_MEDIUM);
    cfg = parse_options(3, highv);
    agent_resolve_thinking_config(&cfg, true);
    AGENT_TEST_ASSERT(cfg.gen.think_mode == Q36_THINK_HIGH);
    AGENT_TEST_ASSERT(strstr(q36_qwen38_effort_instruction(cfg.gen.think_mode),
                             "xhigh") != NULL);
    cfg = parse_options(3, xhighv);
    agent_resolve_thinking_config(&cfg, true);
    AGENT_TEST_ASSERT(cfg.gen.think_mode == Q36_THINK_XHIGH);
    cfg = parse_options(2, explicitv);
    agent_resolve_thinking_config(&cfg, true);
    AGENT_TEST_ASSERT(cfg.gen.think_mode == Q36_THINK_MEDIUM);
    AGENT_TEST_ASSERT(cfg.gen.thinking_budget == 50000);

    AGENT_TEST_ASSERT(agent_next_think_mode(Q36_THINK_NONE, AGENT_THINK_TOGGLE) == Q36_THINK_HIGH);
    AGENT_TEST_ASSERT(agent_next_think_mode(Q36_THINK_HIGH, AGENT_THINK_TOGGLE) == Q36_THINK_NONE);
    AGENT_TEST_ASSERT(agent_next_think_mode(Q36_THINK_NONE, AGENT_THINK_INKLING) == Q36_THINK_MINIMAL);
    AGENT_TEST_ASSERT(agent_next_think_mode(Q36_THINK_MINIMAL, AGENT_THINK_INKLING) == Q36_THINK_LOW);
    AGENT_TEST_ASSERT(agent_next_think_mode(Q36_THINK_XHIGH, AGENT_THINK_INKLING) == Q36_THINK_NONE);

    agent_worker w = {.cfg = &cfg, .status.think_profile = AGENT_THINK_FOUR_LEVELS};
    const q36_think_mode dense[] = {Q36_THINK_LOW, Q36_THINK_MEDIUM, Q36_THINK_HIGH,
                                    Q36_THINK_XHIGH, Q36_THINK_LOW};
    for (size_t i = 0; i < sizeof(dense)/sizeof(*dense); i++) {
        agent_cycle_think_mode(&w);
        AGENT_TEST_ASSERT(cfg.gen.think_mode == dense[i]);
        AGENT_TEST_ASSERT(cfg.gen.thinking_budget == 50000);
    }

    cfg = parse_options(3, lowv);
    agent_resolve_thinking_config(&cfg, false);
    AGENT_TEST_ASSERT(cfg.gen.think_mode == Q36_THINK_HIGH);
    w.status.think_profile = AGENT_THINK_QWEN4;
    w.thinking_enabled = agent_initial_thinking_enabled(&cfg);
    const q36_think_mode qwen4[] = {Q36_THINK_XHIGH, Q36_THINK_NONE, Q36_THINK_LOW, Q36_THINK_HIGH};
    for (size_t i = 0; i < sizeof(qwen4)/sizeof(*qwen4); i++) {
        agent_cycle_think_mode(&w);
        AGENT_TEST_ASSERT(agent_worker_think_mode(&w) == qwen4[i]);
        AGENT_TEST_ASSERT(w.status.think_mode == qwen4[i]);
        AGENT_TEST_ASSERT(cfg.gen.thinking_budget == 8000);
    }
    q36_chat_apply_thinking_control("<|think_off|>", &w.thinking_enabled);
    agent_cycle_think_mode(&w);
    AGENT_TEST_ASSERT(cfg.gen.think_mode == Q36_THINK_LOW);

    cfg.gen.ctx_size = 4096;
    cfg.gen.think_mode = Q36_THINK_HIGH;
    w.status.think_profile = AGENT_THINK_NEMOCHONK;
    const char *nano[] = {"max", "low", "high"};
    for (size_t i = 0; i < sizeof(nano)/sizeof(*nano); i++) {
        agent_cycle_think_mode(&w);
        AGENT_TEST_ASSERT(!strcmp(q36_think_mode_name(agent_worker_think_mode(&w)), nano[i]));
        AGENT_TEST_ASSERT(w.status.think_mode == agent_worker_think_mode(&w));
        AGENT_TEST_ASSERT(cfg.gen.thinking_budget == 8000);
    }
}

static void test_agent_mtp_options(void) {
    struct {
        int argc;
        char *argv[14];
        const char *path;
        int draft;
        float margin;
        bool opportunistic;
    } cases[] = {
        {1, {"q36-agent"}, NULL, 8, 0, false},
        {4, {"q36-agent", "--mtp", "-m", "embedded.gguf"}, "embedded.gguf", 8, 0, true},
        {5, {"q36-agent", "-m", "main.gguf", "--mtp", "head.gguf"}, "head.gguf", 8, 0, true},
        {9, {"q36-agent", "--mtp-draft", "3", "--mtp-margin", "2", "--no-mtp-opportunistic",
             "--mtp", "-m", "main.gguf"}, "main.gguf", 3, 2, false},
        {6, {"q36-agent", "--mtp", "--mtp-draft", "1", "-m", "main.gguf"}, "main.gguf", 1, 0, false},
        {7, {"q36-agent", "--no-mtp-opportunistic", "--mtp-opportunistic",
             "--mtp", "head.gguf", "-m", "main.gguf"}, "head.gguf", 8, 0, true},
    };
    for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); i++) {
        agent_config c = parse_options(cases[i].argc, cases[i].argv);
        AGENT_TEST_ASSERT(c.engine.mtp_path == NULL ? cases[i].path == NULL :
            cases[i].path && !strcmp(c.engine.mtp_path, cases[i].path));
        AGENT_TEST_ASSERT(c.engine.mtp_draft_tokens == cases[i].draft);
        AGENT_TEST_ASSERT(c.engine.mtp_margin == cases[i].margin);
        AGENT_TEST_ASSERT(c.gen.mtp_opportunistic == cases[i].opportunistic);
    }
}

static void test_agent_context_pressure_helpers(void) {
    AGENT_TEST_ASSERT(!agent_context_should_compact(100000, 69999));
    AGENT_TEST_ASSERT(agent_context_should_compact(100000, 70000));
    AGENT_TEST_ASSERT(!agent_context_should_compact(64000, 44799));
    AGENT_TEST_ASSERT(agent_context_should_compact(64000, 44800));
    AGENT_TEST_ASSERT(agent_think_close_rank_limit(31999, 32000) == 0);
    AGENT_TEST_ASSERT(agent_think_close_rank_limit(32000, 32000) == 1);
    AGENT_TEST_ASSERT(agent_think_close_rank_limit(32512, 32000) == 2);
    AGENT_TEST_ASSERT(agent_think_close_rank_limit(33024, 32000) == 3);
    AGENT_TEST_ASSERT(agent_think_close_rank_limit(34048, 32000) == 4);
    AGENT_TEST_ASSERT(agent_think_close_rank_limit(36096, 32000) == 5);
    AGENT_TEST_ASSERT(agent_think_close_rank_limit(38144, 32000) == 8);
    AGENT_TEST_ASSERT(agent_think_close_rank_limit(39168, 32000) == 16);
    AGENT_TEST_ASSERT(agent_think_close_rank_limit(39680, 32000) == 32);
    AGENT_TEST_ASSERT(agent_think_close_rank_limit(40192, 32000) == 64);
    AGENT_TEST_ASSERT(agent_think_close_rank_limit(41216, 32000) == 128);
    AGENT_TEST_ASSERT(agent_think_close_rank_limit(42240, 32000) == 256);
    AGENT_TEST_ASSERT(agent_think_close_rank_limit(8000, 8000) == 1);
    AGENT_TEST_ASSERT(agent_think_close_rank_limit(12000, 8000) == 64);
    AGENT_TEST_ASSERT(agent_think_close_rank_limit(512, 512) == 1);
    AGENT_TEST_ASSERT(agent_think_close_rank_limit(1014, 512) == 64);
    AGENT_TEST_ASSERT(q36_kvstore_quant_bits_valid(1));
    AGENT_TEST_ASSERT(q36_kvstore_quant_bits_valid(3));
    AGENT_TEST_ASSERT(q36_kvstore_quant_bits_valid(8));
    AGENT_TEST_ASSERT(!q36_kvstore_quant_bits_valid(0));
    AGENT_TEST_ASSERT(!q36_kvstore_quant_bits_valid(7));
    AGENT_TEST_ASSERT(!q36_kvstore_quant_bits_valid(9));

    char path[PATH_MAX];
    const char *home = getenv("HOME");
    AGENT_TEST_ASSERT(agent_expand_home_path("/tmp/x", path, sizeof(path)));
    AGENT_TEST_ASSERT(!strcmp(path, "/tmp/x"));
    if (home && home[0]) {
        AGENT_TEST_ASSERT(agent_expand_home_path("~/x", path, sizeof(path)));
        char expected[PATH_MAX];
        snprintf(expected, sizeof(expected), "%s/x", home);
        AGENT_TEST_ASSERT(!strcmp(path, expected));
    }
}

static void test_agent_welcome_banner(void) {
    agent_config cfg = {0};
    char banner[256];
    cfg.gen.ctx_size = 100000;
    agent_format_welcome_banner(&cfg, banner, sizeof(banner));
    AGENT_TEST_ASSERT(strstr(banner, "Quark") != NULL);
    AGENT_TEST_ASSERT(strstr(banner, "Star") != NULL);
    AGENT_TEST_ASSERT(strstr(banner, "context 100k tokens") != NULL);
}

static void test_agent_hints_state(void) {
    bool enabled = false;
    AGENT_TEST_ASSERT(agent_parse_on_off("on", &enabled) && enabled);
    AGENT_TEST_ASSERT(agent_parse_on_off("off", &enabled) && !enabled);
    AGENT_TEST_ASSERT(!agent_parse_on_off("", &enabled));
    AGENT_TEST_ASSERT(!agent_parse_on_off("toggle", &enabled));
    AGENT_TEST_ASSERT(!agent_parse_on_off("on off", &enabled));
    AGENT_TEST_ASSERT(agent_slash_command_known("/loop-escaping"));
    AGENT_TEST_ASSERT(agent_slash_command_known("/loop-escaping off"));
    AGENT_TEST_ASSERT(!agent_slash_command_known("/loop-escapingoff"));
    AGENT_TEST_ASSERT(agent_slash_command_known("/hints on"));
    AGENT_TEST_ASSERT(!agent_slash_command_known("/hintson"));

    agent_hints h = {0};
    AGENT_TEST_ASSERT(agent_hints_note(&h) == NULL);
    h.enabled = true;
    AGENT_TEST_ASSERT(agent_hints_note(&h) == agent_hints_prompt);
    AGENT_TEST_ASSERT(agent_hints_note(&h) == NULL);
    h.enabled = false;
    const char *note = agent_hints_note(&h);
    AGENT_TEST_ASSERT(note && strstr(note, "disabled"));
    AGENT_TEST_ASSERT(agent_hints_note(&h) == NULL);
    h.enabled = true;
    note = agent_hints_note(&h);
    AGENT_TEST_ASSERT(note && note != agent_hints_prompt);
    AGENT_TEST_ASSERT(note && strstr(note, "enabled"));

    agent_hints_compacted(&h);
    AGENT_TEST_ASSERT(h.enabled && !h.instructed);
    AGENT_TEST_ASSERT(agent_hints_note(&h) == agent_hints_prompt);
    h.enabled = false;
    agent_hints_compacted(&h);
    note = agent_hints_note(&h);
    AGENT_TEST_ASSERT(note && strstr(note, "disabled"));
    AGENT_TEST_ASSERT(!h.instructed);
    agent_hints_compacted(&h);
    note = agent_hints_note(&h);
    AGENT_TEST_ASSERT(note && strstr(note, "disabled"));

    /* A restored session must override old on notes without restoring a setting. */
    h = (agent_hints){.applied = AGENT_HINTS_UNKNOWN};
    note = agent_hints_note(&h);
    AGENT_TEST_ASSERT(!h.enabled && !h.instructed);
    AGENT_TEST_ASSERT(note && strstr(note, "disabled"));
    h.enabled = true;
    AGENT_TEST_ASSERT(agent_hints_note(&h) == agent_hints_prompt);

    /* Multiple changes before a safe point coalesce to the latest request. */
    h = (agent_hints){0};
    h.enabled = true;
    h.enabled = false;
    AGENT_TEST_ASSERT(agent_hints_note(&h) == NULL);
    agent_hints_compacted(&h);
    AGENT_TEST_ASSERT(agent_hints_note(&h) == NULL);

    char *tools = agent_build_tools_prompt(false, false);
    AGENT_TEST_ASSERT(strstr(tools, "programming hints") == NULL);
    free(tools);
}

static void test_agent_steering_command(void) {
    float scale = 0.0f;
    AGENT_TEST_ASSERT(parse_steering_level("-100", &scale) && scale == -100.0f);
    AGENT_TEST_ASSERT(parse_steering_level("0", &scale) && scale == 0.0f);
    AGENT_TEST_ASSERT(parse_steering_level("1.25", &scale) && scale == 1.25f);
    AGENT_TEST_ASSERT(parse_steering_level("100", &scale) && scale == 100.0f);
    AGENT_TEST_ASSERT(!parse_steering_level("", &scale));
    AGENT_TEST_ASSERT(!parse_steering_level("101", &scale));
    AGENT_TEST_ASSERT(!parse_steering_level("nan", &scale));
    AGENT_TEST_ASSERT(!parse_steering_level("1x", &scale));
    AGENT_TEST_ASSERT(agent_slash_command_known("/steer"));
    AGENT_TEST_ASSERT(agent_slash_command_known("/steer 1"));
    AGENT_TEST_ASSERT(!agent_slash_command_known("/steering"));
}

static void q36_agent_unit_tests_run(void) {
    test_agent_steering_command();
    test_agent_hints_state();
    test_agent_cache_lengths_are_bounded_by_file();
    test_agent_edit_upto_tail_newline_is_not_part_of_anchor();
    test_agent_edit_upto_requires_tail_after_newline_strip();
    test_agent_qwen_tool_parser();
    test_agent_chat_template_controls();
    test_agent_edit_upto_prompt_is_opt_in();
    test_agent_tool_error_recovery();
    test_agent_streaming_defaults();
    test_agent_mtp_options();
    test_agent_thinking_budget_modes();
    test_agent_context_pressure_helpers();
    test_agent_welcome_banner();
}
#endif

static bool agent_preflight_edit_old(agent_worker *w, const agent_tool_call *call,
                                     char *err, size_t err_len) {
    const char *path = agent_tool_arg_value(call, "path");
    if (!path || !path[0]) return true; /* Cannot preflight until path is known. */

    const char *old = agent_tool_arg_value(call, "old");
    if (!old || !old[0]) {
        snprintf(err, err_len, "edit requires non-empty old text");
        return false;
    }

    char *data = NULL;
    size_t len = 0;
    if (agent_read_file_bytes(path, &data, &len, err, err_len) != 0)
        return false;

    const char *match = NULL;
    size_t match_len = 0;
    bool anchored = false;
    bool allow_upto = w && w->cfg && w->cfg->edit_upto;
    bool ok = agent_edit_find_old_span(data, len, old, allow_upto,
                                       &match, &match_len,
                                       &anchored, err, err_len);
    free(data);
    return ok;
}

static char *agent_apply_file_splice(const char *path,
                                     const char *data, size_t len,
                                     size_t offset, size_t remove_len,
                                     const char *insert, const char *kind) {
    char err[256];
    if (!insert) insert = "";
    size_t insert_len = strlen(insert);
    size_t out_len = offset + insert_len + (len - offset - remove_len);
    char *out = xmalloc(out_len + 1);
    memcpy(out, data, offset);
    memcpy(out + offset, insert, insert_len);
    memcpy(out + offset + insert_len, data + offset + remove_len,
           len - offset - remove_len);
    out[out_len] = '\0';

    int rc = agent_replace_file(path, out, out_len, data, len, err, sizeof(err));
    if (rc != 0) {
        free(out);
        agent_buf b = {0};
        agent_buf_puts(&b, "Tool error: ");
        agent_buf_puts(&b, err);
        agent_buf_puts(&b, "\n");
        return agent_buf_take(&b);
    }

    int start_line = 0, end_line = 0, delta = 0;
    agent_old_new_line_effect(data, len, out, out_len, offset, remove_len,
                              &start_line, &end_line, &delta);
    char *result = agent_edit_result(path, start_line, end_line, delta,
                                     out, out_len, kind);
    free(out);
    return result;
}

/* Old/new editing is intentionally conservative: exact old text must be unique.
 * For large replacements, old may contain one [upto] marker: the head must be
 * unique, and the tail must be unique after that head before the whole span is
 * replaced. */
static char *agent_tool_edit(agent_worker *w, const agent_tool_call *call) {
    const char *path = agent_tool_arg_value(call, "path");
    if (!path || !path[0]) return xstrdup("Tool error: edit requires path\n");
    const char *old = agent_tool_arg_value(call, "old");
    const char *new_text = agent_tool_arg_value(call, "new");
    if (!old || !old[0]) return xstrdup("Tool error: edit requires non-empty old text\n");
    if (!new_text) return xstrdup("Tool error: edit requires new text\n");

    char err[256];
    char *data = NULL;
    size_t len = 0;
    if (agent_read_file_bytes(path, &data, &len, err, sizeof(err)) != 0) {
        agent_buf b = {0};
        agent_buf_puts(&b, "Tool error: ");
        agent_buf_puts(&b, err);
        agent_buf_puts(&b, "\n");
        return agent_buf_take(&b);
    }

    const char *match = NULL;
    size_t match_len = 0;
    bool anchored = false;
    bool allow_upto = w && w->cfg && w->cfg->edit_upto;
    if (!agent_edit_find_old_span(data, len, old, allow_upto,
                                  &match, &match_len,
                                  &anchored, err, sizeof(err)))
    {
        free(data);
        agent_buf b = {0};
        agent_buf_puts(&b, "Tool error: ");
        agent_buf_puts(&b, err);
        agent_buf_puts(&b, "\n");
        return agent_buf_take(&b);
    }

    char *result = agent_apply_file_splice(path, data, len,
                                           (size_t)(match - data), match_len,
                                           new_text,
                                           anchored ? "anchored old/new replacement"
                                                    : "old/new replacement");
    free(data);
    return result;
}

typedef struct {
    const char *query;
    const char *glob;
    regex_t regex;
    bool use_regex;
    bool regex_ready;
    bool case_sensitive;
    int context;
    int max_results;
    int results;
    size_t skipped;
    char first_skip[PATH_MAX + 128];
    agent_buf out;
} agent_search_ctx;

static bool agent_literal_match(const char *s, size_t n, const char *q,
                                bool case_sensitive) {
    size_t qn = strlen(q);
    if (!qn) return true;
    if (qn > n) return false;
    for (size_t i = 0; i + qn <= n; i++) {
        bool ok = true;
        for (size_t j = 0; j < qn; j++) {
            unsigned char a = (unsigned char)s[i + j];
            unsigned char b = (unsigned char)q[j];
            if (!case_sensitive) {
                a = (unsigned char)tolower(a);
                b = (unsigned char)tolower(b);
            }
            if (a != b) {
                ok = false;
                break;
            }
        }
        if (ok) return true;
    }
    return false;
}

static bool agent_search_line_matches(agent_search_ctx *ctx, const char *s, size_t n) {
    if (ctx->use_regex) {
        char *line = xstrndup(s, n);
        int rc = regexec(&ctx->regex, line, 0, NULL, 0);
        free(line);
        return rc == 0;
    }
    return agent_literal_match(s, n, ctx->query, ctx->case_sensitive);
}

static void agent_search_emit_line(agent_search_ctx *ctx, const char *data,
                                   int line_no) {
    char prefix[64];
    snprintf(prefix, sizeof(prefix), "  %d ", line_no);
    agent_buf_puts(&ctx->out, prefix);
    agent_buf_puts(&ctx->out, data);
    agent_buf_puts(&ctx->out, "\n");
}

static void agent_search_skip(agent_search_ctx *ctx, const char *path, const char *why) {
    ctx->skipped++;
    if (!ctx->first_skip[0])
        snprintf(ctx->first_skip, sizeof(ctx->first_skip), "%s: %s", path, why);
}

/* A file can be arbitrarily large; only the current line and a small context
 * ring are resident. Oversized or binary lines are reported, never ignored. */
static int agent_search_read_line(FILE *fp, char **text) {
    agent_buf line = {0};
    int c;
    while ((c = fgetc(fp)) != EOF) {
        if (!c || line.len == AGENT_TOOL_MAX_BYTES) {
            free(line.ptr);
            return -2;
        }
        if (c == '\n' || c == '\r') {
            if (c == '\r') {
                int next = fgetc(fp);
                if (next != '\n' && next != EOF) ungetc(next, fp);
            }
            break;
        }
        char ch = (char)c;
        agent_buf_append(&line, &ch, 1);
    }
    if (ferror(fp)) { free(line.ptr); return -1; }
    if (c == EOF && !line.len) { free(line.ptr); return 0; }
    *text = agent_buf_take(&line);
    return 1;
}

/* Search one text file and emit matching lines with plain line numbers. */
static void agent_search_file(agent_search_ctx *ctx, const char *path) {
    if (ctx->results >= ctx->max_results || ctx->out.truncated) return;
    if (ctx->glob && ctx->glob[0]) {
        const char *base = strrchr(path, '/');
        base = base ? base + 1 : path;
        if (fnmatch(ctx->glob, base, 0) != 0 && fnmatch(ctx->glob, path, 0) != 0)
            return;
    }
    FILE *fp = agent_open_regular_file(path);
    if (!fp) { agent_search_skip(ctx, path, strerror(errno)); return; }
    char *ring[6] = {0};
    bool printed_file = false;
    int line = 0, last_emitted = 0, after = 0;
    while ((ctx->results < ctx->max_results || after) && !ctx->out.truncated) {
        char *text = NULL;
        int rc = agent_search_read_line(fp, &text);
        if (!rc) break;
        if (rc < 0) {
            agent_search_skip(ctx, path, rc == -2 ? "binary data or line exceeds 128 KiB" : strerror(errno));
            break;
        }
        if (line == INT_MAX) {
            free(text);
            agent_search_skip(ctx, path, "line number limit reached");
            break;
        }
        line++;
        free(ring[line % 6]);
        ring[line % 6] = text;
        bool match = ctx->results < ctx->max_results &&
                     agent_search_line_matches(ctx, text, strlen(text));
        if (match && !printed_file) {
            agent_buf_puts(&ctx->out, path);
            agent_buf_puts(&ctx->out, "\n");
            printed_file = true;
        }
        if (match) {
            int from = line - ctx->context;
            if (from <= last_emitted) from = last_emitted + 1;
            for (int j = from; j <= line; j++)
                agent_search_emit_line(ctx, ring[j % 6], j);
            last_emitted = line;
            after = ctx->context;
            ctx->results++;
        } else if (after) {
            agent_search_emit_line(ctx, text, line);
            last_emitted = line;
            after--;
        }
    }
    if (printed_file) agent_buf_puts(&ctx->out, "\n");
    for (int i = 0; i < 6; i++) free(ring[i]);
    fclose(fp);
}

/* Recursively search a file or directory, avoiding .git and stopping once the
 * result cap is reached. */
static void agent_search_path(agent_search_ctx *ctx, const char *path, int depth) {
    if (ctx->results >= ctx->max_results || ctx->out.truncated) return;
    if (depth > 24) { agent_search_skip(ctx, path, "directory depth limit reached"); return; }
    struct stat st;
    if ((depth == 0 ? stat(path, &st) : lstat(path, &st)) != 0) {
        agent_search_skip(ctx, path, strerror(errno));
        return;
    }
    if (S_ISREG(st.st_mode)) {
        agent_search_file(ctx, path);
        return;
    }
    if (!S_ISDIR(st.st_mode)) {
        agent_search_skip(ctx, path, "not a regular file or directory (nested symlinks are not followed)");
        return;
    }
    DIR *dir = opendir(path);
    if (!dir) { agent_search_skip(ctx, path, strerror(errno)); return; }
    struct dirent *de;
    while (ctx->results < ctx->max_results && !ctx->out.truncated) {
        errno = 0;
        de = readdir(dir);
        if (!de) {
            if (errno) agent_search_skip(ctx, path, strerror(errno));
            break;
        }
        if (!strcmp(de->d_name, ".") || !strcmp(de->d_name, "..")) continue;
        if (!strcmp(de->d_name, ".git")) continue;
        char child[PATH_MAX];
        if (snprintf(child, sizeof(child), "%s/%s", path, de->d_name) >= (int)sizeof(child)) {
            agent_search_skip(ctx, path, "path exceeds PATH_MAX");
            continue;
        }
        agent_search_path(ctx, child, depth + 1);
    }
    closedir(dir);
}

/* Implement the search tool using either literal matching or POSIX regex. */
static char *agent_tool_search(agent_worker *w, const agent_tool_call *call) {
    (void)w;
    const char *query = agent_tool_arg_value(call, "query");
    if (!query || !query[0]) return xstrdup("Tool error: search requires query\n");
    const char *path = agent_tool_arg_value(call, "path");
    if (!path || !path[0]) path = ".";
    char expanded[PATH_MAX];
    if (!agent_expand_home_path(path, expanded, sizeof(expanded)))
        return xstrdup("Tool error: search path is too long\n");
    const char *mode = agent_tool_arg_value(call, "mode");
    if (mode && strcmp(mode, "literal") && strcmp(mode, "regex"))
        return xstrdup("Tool error: search mode must be literal or regex (POSIX extended)\n");
    struct stat root;
    if (stat(expanded, &root) != 0 || (!S_ISDIR(root.st_mode) && !S_ISREG(root.st_mode)))
        return xstrdup("Tool error: search path is missing, unreadable, or not a regular file/directory\n");
    agent_search_ctx ctx = {
        .query = query,
        .glob = agent_tool_arg_value(call, "glob"),
        .use_regex = mode && !strcmp(mode, "regex"),
        .case_sensitive = agent_parse_bool_default(agent_tool_arg_value(call, "case_sensitive"), true),
        .context = agent_parse_int_default(agent_tool_arg_value(call, "context"), 0, 0, 5),
        .max_results = agent_parse_int_default(agent_tool_arg_value(call, "max_results"), 50, 1, 500),
        .out = {.limit = AGENT_TOOL_MAX_BYTES},
    };
    if (ctx.use_regex) {
        int flags = REG_EXTENDED | REG_NOSUB;
        if (!ctx.case_sensitive) flags |= REG_ICASE;
        int rc = regcomp(&ctx.regex, query, flags);
        if (rc != 0) {
            char msg[256];
            regerror(rc, &ctx.regex, msg, sizeof(msg));
            agent_buf b = {0};
            agent_buf_puts(&b, "Tool error: invalid regex: ");
            agent_buf_puts(&b, msg);
            agent_buf_puts(&b, "\n");
            return agent_buf_take(&b);
        }
        ctx.regex_ready = true;
    }
    agent_search_path(&ctx, expanded, 0);
    if (ctx.regex_ready) regfree(&ctx.regex);
    if (!ctx.out.ptr) agent_buf_puts(&ctx.out, "No matches in searched text\n");
    else {
        char hdr[96];
        snprintf(hdr, sizeof(hdr), "%d match%s shown\n\n",
                 ctx.results, ctx.results == 1 ? "" : "es");
        size_t hdr_len = strlen(hdr);
        if (ctx.out.len + hdr_len + 1 > ctx.out.cap) {
            ctx.out.cap = ctx.out.len + hdr_len + 1;
            ctx.out.ptr = xrealloc(ctx.out.ptr, ctx.out.cap);
        }
        memmove(ctx.out.ptr + hdr_len, ctx.out.ptr, ctx.out.len + 1);
        memcpy(ctx.out.ptr, hdr, hdr_len);
        ctx.out.len += hdr_len;
    }
    ctx.out.limit = 0;
    if (ctx.skipped || ctx.results >= ctx.max_results) {
        bool truncated = ctx.out.truncated;
        ctx.out.truncated = false;
        char note[PATH_MAX + 256];
        snprintf(note, sizeof(note), "\nSearch incomplete: %zu skipped paths%s. %s\n",
                 ctx.skipped, ctx.results >= ctx.max_results ? "; match limit reached" : "", ctx.first_skip);
        agent_buf_puts(&ctx.out, note);
        ctx.out.truncated = truncated;
    }
    return agent_buf_take(&ctx.out);
}

/* ============================================================================
 * Browser Web Tools
 * ============================================================================
 *
 * The browser subsystem lives in q36_web.c: it owns a visible browser and CDP.  The
 * agent side only asks for permission, dispatches tools, and caps visit_page
 * output using the same "head plus temp file" shape as bash.
 */

#define AGENT_WEB_HEAD_BYTES (8*1024)
#define AGENT_WEB_HEAD_LINES 100

static int agent_count_lines(const char *s) {
    if (!s || !s[0]) return 0;
    int lines = 0;
    for (const char *p = s; *p; p++) {
        if (*p == '\n') lines++;
    }
    if (s[strlen(s) - 1] != '\n') lines++;
    return lines;
}

static char *agent_string_head(const char *s, int max_lines, size_t max_bytes,
                               int *lines_read, bool *byte_limited) {
    if (lines_read) *lines_read = 0;
    if (byte_limited) *byte_limited = false;
    if (!s) return xstrdup("");
    size_t used = 0;
    int lines = 0;
    while (s[used] && used < max_bytes && lines < max_lines) {
        if (s[used++] == '\n') lines++;
    }
    if (s[used] && used >= max_bytes && byte_limited) *byte_limited = true;
    if (used && s[used - 1] != '\n' && lines < max_lines) lines++;
    if (lines_read) *lines_read = lines;
    return xstrndup(s, used);
}

static bool agent_write_temp_text(const char *prefix, const char *text,
                                  char *path, size_t path_len,
                                  char *err, size_t err_len) {
    char tmpl[PATH_MAX];
    snprintf(tmpl, sizeof(tmpl), "/tmp/%s_XXXXXX", prefix);
    int fd = mkstemp(tmpl);
    if (fd < 0) {
        snprintf(err, err_len, "failed to create temporary file: %s", strerror(errno));
        return false;
    }
    size_t len = text ? strlen(text) : 0;
    const char *p = text ? text : "";
    size_t left = len;
    while (left) {
        ssize_t n = write(fd, p, left);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) {
            snprintf(err, err_len, "failed to write temporary file: %s", strerror(errno));
            close(fd);
            unlink(tmpl);
            return false;
        }
        p += n;
        left -= (size_t)n;
    }
    if (close(fd) != 0) {
        snprintf(err, err_len, "failed to close temporary file: %s", strerror(errno));
        unlink(tmpl);
        return false;
    }
    snprintf(path, path_len, "%s", tmpl);
    return true;
}

static char *agent_tool_google_search(agent_worker *w, const agent_tool_call *call) {
    const char *query = agent_tool_arg_value(call, "query");
    if (!query || !query[0]) return xstrdup("Tool error: google_search requires query\n");
    char err[256] = {0};
    agent_publishf_system_status(w, "Searching Google for %s...", query);
    char *md = q36_web_google_search(w->web, query, err, sizeof(err));
    if (!md) {
        agent_buf b = {0};
        agent_buf_puts(&b, "Tool error: google_search failed: ");
        agent_buf_puts(&b, err[0] ? err : "unknown error");
        agent_buf_puts(&b, "\n");
        return agent_buf_take(&b);
    }
    return md;
}

static char *agent_tool_visit_page(agent_worker *w, const agent_tool_call *call) {
    const char *url = agent_tool_arg_value(call, "url");
    if (!url || !url[0]) return xstrdup("Tool error: visit_page requires url\n");
    char err[256] = {0};
    agent_publishf_system_status(w, "Opening page %s...", url);
    char *md = q36_web_visit_page(w->web, url, err, sizeof(err));
    if (!md) {
        agent_buf b = {0};
        agent_buf_puts(&b, "Tool error: visit_page failed: ");
        agent_buf_puts(&b, err[0] ? err : "unknown error");
        agent_buf_puts(&b, "\n");
        return agent_buf_take(&b);
    }

    char path[PATH_MAX];
    if (!agent_write_temp_text("q36_agent_web", md, path, sizeof(path),
                               err, sizeof(err)))
    {
        free(md);
        agent_buf b = {0};
        agent_buf_puts(&b, "Tool error: visit_page failed: ");
        agent_buf_puts(&b, err[0] ? err : "could not store rendered page");
        agent_buf_puts(&b, "\n");
        return agent_buf_take(&b);
    }

    int total_lines = agent_count_lines(md);
    int shown_lines = 0;
    bool byte_limited = false;
    char *head = agent_string_head(md, AGENT_WEB_HEAD_LINES, AGENT_WEB_HEAD_BYTES,
                                   &shown_lines, &byte_limited);
    bool truncated = byte_limited || shown_lines < total_lines;
    agent_buf out = {0};
    char line[PATH_MAX + 256];
    snprintf(line, sizeof(line),
             "visit_page url=%s\noutput_path=%s (%zu bytes, %d lines)\n",
             url, path, strlen(md), total_lines);
    agent_buf_puts(&out, line);
    if (truncated) {
        snprintf(line, sizeof(line), "<head -%d %s>\n",
                 AGENT_WEB_HEAD_LINES, path);
        agent_buf_puts(&out, line);
        agent_buf_puts(&out, head);
        if (head[0] && head[strlen(head) - 1] != '\n') agent_buf_puts(&out, "\n");
        agent_buf_puts(&out, "</head>\n");
        agent_buf_puts(&out,
            "Use read path=<output_path> start_line=<line> max_lines=<count> raw=true to inspect more rendered Markdown.\n");
    } else {
        agent_buf_puts(&out, "<markdown>\n");
        agent_buf_puts(&out, head);
        if (head[0] && head[strlen(head) - 1] != '\n') agent_buf_puts(&out, "\n");
        agent_buf_puts(&out, "</markdown>\n");
    }
    free(head);
    free(md);
    return agent_buf_take(&out);
}

/* ============================================================================
 * Asynchronous Bash Jobs
 * ============================================================================
 *
 * Bash commands are tracked jobs, not blocking one-shot calls.  Each job owns a
 * process, a pipe, and a secure /tmp output file.  The first observation is
 * head-biased so headers and early errors are visible; later progress updates
 * are tail-biased and report the total captured output size.
 */

#define AGENT_BASH_HEAD_BYTES (8*1024)
#define AGENT_BASH_HEAD_LINES 100
#define AGENT_BASH_TAIL_BYTES (32*1024)
#define AGENT_BASH_PROGRESS_TAIL_LINES 4
#define AGENT_BASH_FINAL_TAIL_LINES 20

struct agent_bash_job {
    pthread_t thread;
    pthread_mutex_t mu;
    bool thread_started;
    int id;
    pid_t pid;
    int pipe_fd;
    int tty_fd;
    int tmp_fd;
    char path[PATH_MAX];
    double start_time;
    double end_time;
    double stop_deadline;
    double timeout_sec;
    size_t bytes;
    int newline_count;
    char last_byte;
    bool observed_once;
    int exit_status;
    bool running;
    bool timed_out;
    bool reaped, pipe_eof;
    int child_status;
    int output_error;
    struct agent_bash_job *next;
    agent_worker *worker;  /* back-pointer for terminal state restoration */
};

static int agent_bash_display_lines(const agent_bash_job *job) {
    if (!job || job->bytes == 0) return 0;
    return job->newline_count + (job->last_byte != '\n');
}

static void agent_bash_note_output(agent_bash_job *job, const char *s, size_t n) {
    for (size_t i = 0; i < n; i++) {
        if (s[i] == '\n' && job->newline_count < INT_MAX - 1) job->newline_count++;
    }
    if (n) job->last_byte = s[n - 1];
    job->bytes += n;
}

static bool agent_bash_is_running(agent_bash_job *job) {
    pthread_mutex_lock(&job->mu);
    bool running = job->running;
    pthread_mutex_unlock(&job->mu);
    return running;
}

static void agent_bash_signal(agent_bash_job *job, int sig) {
    pthread_mutex_lock(&job->mu);
    if (job->running) {
        if (sig == SIGKILL && !job->stop_deadline) job->stop_deadline = now_sec() + 1;
        kill(-job->pid, sig);
        if (!job->reaped) kill(job->pid, sig);
    }
    pthread_mutex_unlock(&job->mu);
}

static void agent_bash_job_free(agent_bash_job *job) {
    if (!job) return;
    agent_bash_signal(job, SIGKILL);
    if (job->thread_started) pthread_join(job->thread, NULL);
    else if (job->pid > 0)
        while (waitpid(job->pid, NULL, 0) < 0 && errno == EINTR) {}
    if (job->pipe_fd >= 0) close(job->pipe_fd);
    if (job->tty_fd >= 0) close(job->tty_fd);
    if (job->tmp_fd >= 0) close(job->tmp_fd);
    pthread_mutex_destroy(&job->mu);
    free(job);
}

static void agent_bash_jobs_free(agent_worker *w) {
    agent_bash_job *job = w->bash_jobs;
    while (job) {
        agent_bash_job *next = job->next;
        agent_bash_job_free(job);
        job = next;
    }
    w->bash_jobs = NULL;
}

static agent_bash_job *agent_bash_find_job(agent_worker *w, int id, pid_t pid) {
    for (agent_bash_job *job = w->bash_jobs; job; job = job->next) {
        if ((id > 0 && job->id == id) || (id <= 0 && pid > 0 && job->pid == pid))
            return job;
    }
    return NULL;
}

static void agent_bash_remove_job(agent_worker *w, agent_bash_job *target) {
    agent_bash_job **link = &w->bash_jobs;
    while (*link) {
        if (*link == target) {
            *link = target->next;
            target->next = NULL;
            agent_bash_job_free(target);
            return;
        }
        link = &(*link)->next;
    }
}

static void agent_bash_drain(agent_bash_job *job) {
    if (!job || job->pipe_fd < 0) return;
    char tmp[4096];
    /* Yield even for an endless writer, so its deadline is still checked. */
    for (size_t drained = 0; drained < 256 * 1024;) {
        ssize_t n = read(job->pipe_fd, tmp, sizeof(tmp));
        if (n > 0) {
            drained += (size_t)n;
            size_t pos = 0;
            while (pos < (size_t)n) {
                ssize_t wr = write(job->tmp_fd, tmp + pos, (size_t)n - pos);
                if (wr < 0 && errno == EINTR) continue;
                if (wr <= 0) {
                    job->output_error = wr < 0 ? errno : EIO;
                    return;
                }
                agent_bash_note_output(job, tmp + pos, (size_t)wr);
                pos += (size_t)wr;
            }
            continue;
        }
        if (!n) job->pipe_eof = true;
        if (n < 0 && errno == EINTR) continue;
        if (n < 0 && errno != EAGAIN && errno != EWOULDBLOCK)
            job->output_error = errno;
        break;
    }
}

static void agent_worker_note_terminal_mode_may_have_changed(agent_worker *w) {
    if (!w) return;
    pthread_mutex_lock(&w->mu);
    w->raw_mode_needs_restore = true;
    pthread_mutex_unlock(&w->mu);
}

static void agent_bash_finalize(agent_bash_job *job, int status) {
    agent_bash_drain(job);
    if (job->pipe_fd >= 0) {
        close(job->pipe_fd);
        job->pipe_fd = -1;
    }
    if (job->tmp_fd >= 0) {
        close(job->tmp_fd);
        job->tmp_fd = -1;
    }
    if (WIFEXITED(status)) job->exit_status = WEXITSTATUS(status);
    else if (WIFSIGNALED(status)) job->exit_status = 128 + WTERMSIG(status);
    else job->exit_status = -1;
    job->running = false;
    job->end_time = now_sec();
    /* A child can still open /dev/tty directly and alter terminal state even
     * though its stdin is /dev/null.  Ask the UI thread to verify raw mode at
     * a safe point instead of touching linenoise from the worker path. */
    agent_worker_note_terminal_mode_may_have_changed(job->worker);
}

static void agent_bash_drain_terminal(agent_bash_job *job) {
    if (job->tty_fd < 0) return;
    agent_password_request request = {
        .fd = job->tty_fd,
        .job_id = job->id,
        .deadline = job->start_time + job->timeout_sec,
    };
    size_t used = 0;
    char buf[512];
    ssize_t n;
    while ((n = read(job->tty_fd, buf, sizeof(buf))) > 0) {
        /* Terminal prompts are UI-only. Do not copy them to the model's
         * output file; some password readers enable masked terminal echo. */
        for (ssize_t i = 0; i < n; i++) {
            unsigned char c = (unsigned char)buf[i];
            if (used + 1 < sizeof(request.prompt) &&
                ((c >= 32 && c != 127) || c == '\n' || c == '\t'))
                request.prompt[used++] = c;
        }
    }
    request.prompt[used] = '\0';
    struct termios mode;
    if (!used || tcgetattr(job->tty_fd, &mode) != 0) return;
    if (mode.c_lflag & ECHO) {
        agent_publish(job->worker, request.prompt, used);
        return;
    }
    if (!agent_request_password(job->worker, &request)) {
        pthread_mutex_lock(&job->mu);
        job->timed_out = now_sec() >= request.deadline;
        const char *msg = job->timed_out ? "Password entry timed out.\n" :
            "Password entry cancelled or unavailable.\n";
        if (job->running && job->tmp_fd >= 0) {
            agent_bash_note_output(job, msg, strlen(msg));
            if (write(job->tmp_fd, msg, strlen(msg)) < 0) job->output_error = errno;
        }
        pthread_mutex_unlock(&job->mu);
        agent_bash_signal(job, SIGKILL);
    }
}

/* Drain available output, notice process exit, and enforce timeout.  This is
 * called opportunistically by status/wait/compaction instead of a background
 * reaper thread, keeping all bash job state owned by the agent worker. */
static void agent_bash_poll(agent_bash_job *job) {
    if (!job || !job->running) return;
    agent_bash_drain(job);

    int status = 0;
    pid_t rc = job->reaped ? 0 : waitpid(job->pid, &status, WNOHANG);
    if (rc == job->pid) {
        job->reaped = true;
        job->child_status = status;
    }
    if (rc < 0 && errno != EINTR) {
        job->exit_status = -1;
        job->running = false;
        job->end_time = now_sec();
        if (job->pipe_fd >= 0) {
            close(job->pipe_fd);
            job->pipe_fd = -1;
        }
        if (job->tmp_fd >= 0) {
            close(job->tmp_fd);
            job->tmp_fd = -1;
        }
        agent_worker_note_terminal_mode_may_have_changed(job->worker);
        return;
    }
    if (job->reaped && job->pipe_eof) {
        agent_bash_finalize(job, job->child_status);
        return;
    }
    if (!job->timed_out && (job->output_error || now_sec() - job->start_time >= job->timeout_sec)) {
        job->timed_out = !job->output_error;
        kill(-job->pid, SIGKILL);
        if (!job->reaped) {
            kill(job->pid, SIGKILL);
            while (waitpid(job->pid, &status, 0) < 0 && errno == EINTR) {}
            job->reaped = true;
            job->child_status = status;
        }
    }
    if (job->output_error || (job->timed_out && now_sec() - job->start_time > job->timeout_sec + 1) ||
        (job->stop_deadline && now_sec() >= job->stop_deadline)) {
        /* A descendant can deliberately escape the shell process group. Do
         * not let its inherited stdout prevent bounded job cleanup. */
        if (!job->output_error && !job->pipe_eof) job->output_error = EIO;
        agent_bash_finalize(job, job->child_status);
    }
}

static void *agent_bash_monitor(void *arg) {
    agent_bash_job *job = arg;
    for (;;) {
        pthread_mutex_lock(&job->mu);
        agent_bash_poll(job);
        bool running = job->running;
        int fd = job->pipe_fd;
        pthread_mutex_unlock(&job->mu);
        if (!running) break;
        struct pollfd pfd = {.fd = fd, .events = POLLIN};
        int rc = poll(&pfd, 1, 50);
        /* A closed stdout must not turn the deadline monitor into a busy loop. */
        if (rc > 0 && (pfd.revents & POLLHUP) && !(pfd.revents & POLLIN))
            usleep(50000);
    }
    return NULL;
}

/* A separate session prevents /dev/tty readers such as sudo from stealing
 * the editor's input. Interactive jobs get a private controlling terminal. */
static agent_bash_job *agent_bash_start(agent_worker *w, const char *cmd,
                                        int timeout_sec, char *err, size_t err_len) {
    char tmp_path[] = "/tmp/q36_agent_output_XXXXXX";
    int tmpfd = mkstemp(tmp_path);
    if (tmpfd < 0) {
        snprintf(err, err_len, "failed to create temporary output file: %s", strerror(errno));
        return NULL;
    }

    int pipefd[2];
    if (pipe(pipefd) != 0) {
        snprintf(err, err_len, "failed to create pipe: %s", strerror(errno));
        close(tmpfd);
        unlink(tmp_path);
        return NULL;
    }
    int ttyfd = -1, slavefd = -1;
    if (w->cfg && !w->cfg->non_interactive && isatty(STDIN_FILENO)) {
        ttyfd = posix_openpt(O_RDWR | O_NOCTTY | O_CLOEXEC);
        if (ttyfd >= 0 && grantpt(ttyfd) == 0 && unlockpt(ttyfd) == 0) {
            const char *name = ptsname(ttyfd);
            if (name) slavefd = open(name, O_RDWR | O_NOCTTY | O_CLOEXEC);
        }
        if (slavefd < 0) {
            snprintf(err, err_len, "failed to create command terminal: %s", strerror(errno));
            if (ttyfd >= 0) close(ttyfd);
            close(pipefd[0]);
            close(pipefd[1]);
            close(tmpfd);
            unlink(tmp_path);
            return NULL;
        }
    }
    fcntl(tmpfd, F_SETFD, FD_CLOEXEC);
    fcntl(pipefd[0], F_SETFD, FD_CLOEXEC);
    fcntl(pipefd[1], F_SETFD, FD_CLOEXEC);
    /* Build the environment before fork. The child shares no other session's log. */
    extern char **environ;
    const char *log_path = w->chatlog.path;
    size_t nenv = 0;
    while (environ[nenv]) nenv++;
    char **env = xmalloc((nenv + 3) * sizeof(*env));
    char start[160] = "Q36_SESSION_START=";
    size_t keylen = strlen(start);
    size_t n = 0;
    for (size_t i = 0; i < nenv; i++)
        if ((!w->connection || (strncmp(environ[i], "Q36_API_KEY=", 12) &&
                                strncmp(environ[i], "OPENAI_API_KEY=", 15) &&
                                strncmp(environ[i], "OPENROUTER_API_KEY=", 19))) &&
            strncmp(environ[i], "Q36_CHAT_LOG=", 13) &&
            strncmp(environ[i], start, keylen)) env[n++] = environ[i];
    if (w->session_created_at) {
        agent_local_time((time_t)w->session_created_at, start + keylen, sizeof(start) - keylen);
        env[n++] = start;
    }
    agent_buf binding = {0};
    if (log_path) {
        agent_buf_puts(&binding, "Q36_CHAT_LOG=");
        agent_buf_puts(&binding, log_path);
        env[n++] = binding.ptr;
    }
    env[n] = NULL;
    pid_t pid = fork();
    if (pid != 0) {
        free(binding.ptr);
        free(env);
    }
    if (pid < 0) {
        snprintf(err, err_len, "failed to fork: %s", strerror(errno));
        close(pipefd[0]);
        close(pipefd[1]);
        close(tmpfd);
        if (ttyfd >= 0) close(ttyfd);
        if (slavefd >= 0) close(slavefd);
        unlink(tmp_path);
        return NULL;
    }
    if (pid == 0) {
        if (setsid() < 0) _exit(127);
        if (slavefd >= 0) {
            if (ioctl(slavefd, TIOCSCTTY, 0) < 0) _exit(127);
            close(slavefd);
            close(ttyfd);
        }
        close(tmpfd);
        /* Ordinary stdin reads still get EOF. Only explicit /dev/tty password
         * readers use the private terminal. */
        int null_fd = open("/dev/null", O_RDONLY);
        if (null_fd >= 0) {
            if (dup2(null_fd, STDIN_FILENO) < 0)
                close(STDIN_FILENO);
            if (null_fd != STDIN_FILENO)
                close(null_fd);
        } else {
            close(STDIN_FILENO);
        }
        close(pipefd[0]);
        dup2(pipefd[1], STDOUT_FILENO);
        dup2(pipefd[1], STDERR_FILENO);
        close(pipefd[1]);
        execle("/bin/sh", "sh", "-c", cmd ? cmd : "", (char *)NULL, env);
        _exit(127);
    }

    close(pipefd[1]);
    if (slavefd >= 0) close(slavefd);
    int old_flags;
    set_nonblock(pipefd[0], true, &old_flags);
    if (ttyfd >= 0) set_nonblock(ttyfd, true, NULL);

    agent_bash_job *job = xmalloc(sizeof(*job));
    memset(job, 0, sizeof(*job));
    if (w->next_bash_job_id <= 0) w->next_bash_job_id = 1;
    job->id = w->next_bash_job_id++;
    job->pid = pid;
    job->pipe_fd = pipefd[0];
    job->tty_fd = ttyfd;
    job->tmp_fd = tmpfd;
    snprintf(job->path, sizeof(job->path), "%s", tmp_path);
    pthread_mutex_init(&job->mu, NULL);
    job->start_time = now_sec();
    job->timeout_sec = timeout_sec;
    job->exit_status = -1;
    job->running = true;
    job->worker = w;
    int rc = pthread_create(&job->thread, NULL, agent_bash_monitor, job);
    if (rc != 0) {
        snprintf(err, err_len, "failed to start shell monitor: %s", strerror(rc));
        agent_bash_job_free(job);
        unlink(tmp_path);
        return NULL;
    }
    job->thread_started = true;
    job->next = w->bash_jobs;
    w->bash_jobs = job;
    return job;
}


/* Read the first max_lines from the output file, with a byte cap to avoid a
 * pathological single long line flooding the next model turn. */
static char *agent_bash_read_head(const agent_bash_job *job, int max_lines,
                                  size_t max_bytes, int *lines_read,
                                  bool *byte_limited) {
    if (lines_read) *lines_read = 0;
    if (byte_limited) *byte_limited = false;
    if (!job || !job->path[0] || job->bytes == 0) return xstrdup("");
    FILE *fp = fopen(job->path, "rb");
    if (!fp) return xstrdup("<failed to reopen output file>\n");

    agent_buf out = {0};
    int lines = 0;
    size_t available = job->bytes < max_bytes ? job->bytes : max_bytes;
    while (lines < max_lines && out.len < available) {
        int c = fgetc(fp);
        if (c == EOF) {
            if (ferror(fp) && errno == EINTR) {
                clearerr(fp);
                continue;
            }
            break;
        }
        char ch = (char)c;
        agent_buf_append(&out, &ch, 1);
        if (ch == '\n') lines++;
    }
    if (out.len >= max_bytes && out.len < job->bytes && byte_limited) *byte_limited = true;
    fclose(fp);
    if (lines_read) *lines_read = lines + (out.len && out.ptr[out.len - 1] != '\n');
    if (!out.ptr) return xstrdup("");
    return agent_buf_take(&out);
}

/* Read the last max_lines from the full output file.  The model-visible label
 * says "tail -N <file>" so it is clear this is not the complete output. */
static char *agent_bash_read_tail_lines(const agent_bash_job *job, int max_lines) {
    if (!job || !job->path[0] || job->bytes == 0) return xstrdup("");
    FILE *fp = fopen(job->path, "rb");
    if (!fp) return xstrdup("<failed to reopen output file>\n");

    agent_buf tail = {0};
    size_t bytes = job->bytes;
    size_t take = bytes < AGENT_BASH_TAIL_BYTES ? bytes : AGENT_BASH_TAIL_BYTES;
    if (fseeko(fp, (off_t)(bytes - take), SEEK_SET) != 0) {
        fclose(fp);
        return xstrdup("<failed to seek output file>\n");
    }
    char tmp[2048];
    while (take) {
        size_t want = take < sizeof(tmp) ? take : sizeof(tmp);
        size_t n = fread(tmp, 1, want, fp);
        if (n) agent_buf_append(&tail, tmp, n);
        take -= n;
        if (n < want) {
            if (ferror(fp) && errno == EINTR) {
                clearerr(fp);
                continue;
            }
            break;
        }
    }
    fclose(fp);
    if (!tail.ptr) return xstrdup("");

    char *start = tail.ptr;
    int newlines = tail.ptr[tail.len - 1] == '\n' ? 0 : 1;
    for (char *p = tail.ptr + tail.len; p > tail.ptr; p--) {
        if (p[-1] == '\n' && ++newlines > max_lines) {
            start = p;
            break;
        }
    }
    /* A byte-limited tail may begin inside a UTF-8 character. */
    while (((unsigned char)*start & 0xc0) == 0x80) start++;
    char *out = xstrdup(start);
    free(tail.ptr);
    return out;
}

/* The first observation uses the head; subsequent ones use a bounded tail. */
static char *agent_bash_observation(agent_bash_job *job, bool mark_observed, bool *done) {
    pthread_mutex_lock(&job->mu);
    agent_bash_job snapshot = {
        .id = job->id, .pid = job->pid,
        .start_time = job->start_time, .end_time = job->end_time,
        .timeout_sec = job->timeout_sec, .bytes = job->bytes,
        .newline_count = job->newline_count, .last_byte = job->last_byte,
        .observed_once = job->observed_once, .exit_status = job->exit_status,
        .running = job->running, .timed_out = job->timed_out,
        .output_error = job->output_error,
    };
    memcpy(snapshot.path, job->path, sizeof(snapshot.path));
    if (mark_observed) job->observed_once = true;
    pthread_mutex_unlock(&job->mu);
    /* Disk reads must not hold up the monitor's deadline checks. Only the
     * immutable observation fields above are read from this local snapshot. */
    job = &snapshot;
    if (done) *done = !snapshot.running;
    bool first_observation = !job->observed_once;
    int display_lines = agent_bash_display_lines(job);
    double elapsed = (job->running ? now_sec() : job->end_time) - job->start_time;

    agent_buf out = {0};
    char line[PATH_MAX + 256];
    if (job->running) {
        snprintf(line, sizeof(line),
            "bash job=%d pid=%ld status=running elapsed_sec=%.1f timeout_sec=%.0f\n",
            job->id, (long)job->pid, elapsed, job->timeout_sec);
    } else {
        snprintf(line, sizeof(line),
            "bash job=%d pid=%ld status=done elapsed_sec=%.1f timed_out=%d\n",
            job->id, (long)job->pid, elapsed, job->timed_out ? 1 : 0);
    }
    agent_buf_puts(&out, line);
    if (!job->running) {
        snprintf(line, sizeof(line), "exit_status=%d\n", job->exit_status);
        agent_buf_puts(&out, line);
    }
    if (job->output_error) {
        agent_buf_puts(&out, "Tool error: command output could not be captured completely: ");
        agent_buf_puts(&out, strerror(job->output_error));
        agent_buf_puts(&out, "\n");
    }

    if (job->bytes == 0) {
        agent_buf_puts(&out, "<output>\n</output>\n");
    } else if (first_observation) {
        int shown_lines = 0;
        bool byte_limited = false;
        char *head = agent_bash_read_head(job, AGENT_BASH_HEAD_LINES,
                                          AGENT_BASH_HEAD_BYTES,
                                          &shown_lines, &byte_limited);
        bool truncated = byte_limited || display_lines > shown_lines;
        if (!job->running && !truncated) {
            agent_buf_puts(&out, "<output>\n");
            agent_buf_puts(&out, head);
            if (head[0] && head[strlen(head) - 1] != '\n') agent_buf_puts(&out, "\n");
            agent_buf_puts(&out, "</output>\n");
        } else {
            snprintf(line, sizeof(line),
                     "output_path=%s (%zu bytes, %d lines)\n",
                     job->path[0] ? job->path : "<unavailable>",
                     job->bytes, display_lines);
            agent_buf_puts(&out, line);
            snprintf(line, sizeof(line), "<head -%d %s>\n",
                     AGENT_BASH_HEAD_LINES, job->path);
            agent_buf_puts(&out, line);
            agent_buf_puts(&out, head);
            if (head[0] && head[strlen(head) - 1] != '\n') agent_buf_puts(&out, "\n");
            agent_buf_puts(&out, "</head>\n");
        }
        free(head);
    } else {
        int tail_lines = job->running ? AGENT_BASH_PROGRESS_TAIL_LINES :
                                        AGENT_BASH_FINAL_TAIL_LINES;
        char *tail = agent_bash_read_tail_lines(job, tail_lines);
        snprintf(line, sizeof(line),
                 "output_path=%s (%zu bytes, %d lines)\n",
                 job->path[0] ? job->path : "<unavailable>",
                 job->bytes, display_lines);
        agent_buf_puts(&out, line);
        snprintf(line, sizeof(line), "<tail -%d %s>\n", tail_lines, job->path);
        agent_buf_puts(&out, line);
        agent_buf_puts(&out, tail);
        if (tail[0] && tail[strlen(tail) - 1] != '\n') agent_buf_puts(&out, "\n");
        snprintf(line, sizeof(line), "</tail>\n");
        agent_buf_puts(&out, line);
        free(tail);
    }
    if (job->running) {
        snprintf(line, sizeof(line),
            "\nUse bash_status job=%d to get info before refresh time; use bash_stop job=%d to stop execution\n",
            job->id, job->id);
        agent_buf_puts(&out, line);
    }

    return agent_buf_take(&out);
}

/* Shell bytes are data, not instructions to our terminal. Keep only SGR color
 * sequences; OSC, cursor motion, erasure and other controls stay in the log. */
static char *agent_terminal_safe_text(const char *text, size_t len) {
    agent_buf out = {0};
    for (size_t i = 0; i < len;) {
        unsigned char c = (unsigned char)text[i++];
        if (c >= 0x80) {
            uint32_t cp;
            size_t n = linenoiseUtf8Decode(text + i - 1, len - i + 1, &cp);
            if (n > 1 && !(cp >= 0x80 && cp <= 0x9f)) {
                agent_buf_append(&out, text + i - 1, n);
                i += n - 1;
                continue;
            }
            char escaped[5];
            snprintf(escaped, sizeof(escaped), "\\x%02x", c);
            agent_buf_puts(&out, escaped);
            continue;
        }
        if (c == 0x1b) {
            size_t start = i - 1;
            if (i == len) break;
            char kind = text[i++];
            if (kind == '[') {
                bool sgr = true;
                while (i < len && (unsigned char)text[i] < 0x40) {
                    if (!isdigit((unsigned char)text[i]) && text[i] != ';' && text[i] != ':') sgr = false;
                    i++;
                }
                if (i < len) {
                    if (text[i] == 'm' && sgr && i - start < 96)
                        agent_buf_append(&out, text + start, i - start + 1);
                    i++;
                }
            } else if (kind == ']' || kind == 'P' || kind == '_' || kind == '^' || kind == 'X') {
                while (i < len) {
                    if (text[i++] == '\a' && kind == ']') break;
                    if (i >= 2 && text[i - 2] == 0x1b && text[i - 1] == '\\') break;
                }
            } else {
                while (kind >= 0x20 && kind <= 0x2f && i < len) kind = text[i++];
            }
            continue;
        }
        if ((c < 32 && c != '\n' && c != '\r' && c != '\t') || c == 127) {
            char escaped[5];
            snprintf(escaped, sizeof(escaped), "\\x%02x", c);
            agent_buf_puts(&out, escaped);
        } else {
            char ch = (char)c;
            agent_buf_append(&out, &ch, 1);
        }
    }
    return agent_buf_take(&out);
}

static void agent_bash_publish_observation(agent_worker *w, const char *obs) {
    if (!obs || !obs[0]) return;
    const char *body = NULL;
    const char *label = strstr(obs, "\n<head ");
    const char *close = NULL;
    if (label) {
        close = "</head>";
    } else {
        label = strstr(obs, "\n<tail ");
        if (label) close = "</tail>";
    }
    if (label) {
        const char *tag_end = strstr(label, ">\n");
        if (tag_end) {
            agent_publish(w, "\x1b[90m", 5);
            if (strstr(label, "\n<head ") == label)
                agent_publish(w, "[showing first output lines]\n",
                              strlen("[showing first output lines]\n"));
            else
                agent_publish(w, "[showing last output lines]\n",
                              strlen("[showing last output lines]\n"));
            agent_publish(w, "\x1b[0m", 4);
            body = tag_end + 2;
        }
    } else {
        label = strstr(obs, "\n<output>\n");
        if (label) {
            body = label + strlen("\n<output>\n");
            close = "</output>";
        }
    }
    if (!body || !body[0]) return;
    const char *end = close ? strstr(body, close) : NULL;
    size_t n = end ? (size_t)(end - body) : strlen(body);
    if (n) {
        bool failed = strstr(obs, "status=done") && !strstr(obs, "exit_status=0\n");
        if (failed) agent_publish(w, "\x1b[38;5;208m", 11);
        char *safe = agent_terminal_safe_text(body, n);
        agent_publish(w, safe, strlen(safe));
        if (safe[0] && safe[strlen(safe) - 1] != '\n') agent_publish(w, "\n", 1);
        agent_publish(w, "\x1b[0m", 4);
        free(safe);
    }
}

static void agent_bash_refresh_for(agent_worker *w, agent_bash_job *job,
                                   int refresh_sec) {
    double start = now_sec();
    while (agent_bash_is_running(job) && now_sec() - start < refresh_sec) {
        agent_bash_drain_terminal(job);
        if (worker_should_interrupt(w)) break;
        usleep(20000);
    }
}

/* Common implementation for bash, bash_status, and bash_stop. */
static char *agent_bash_job_tool_result(agent_worker *w, agent_bash_job *job,
                                        bool wait, int refresh_sec,
                                        bool stop, bool remove_if_done) {
    if (stop && agent_bash_is_running(job)) {
        agent_bash_signal(job, SIGTERM);
        double start = now_sec();
        while (agent_bash_is_running(job) && now_sec() - start < 1.0) {
            usleep(20000);
        }
        agent_bash_signal(job, SIGKILL);
    }
    if (wait || stop) agent_bash_refresh_for(w, job, refresh_sec);

    bool done = false;
    char *obs = agent_bash_observation(job, true, &done);
    agent_bash_publish_observation(w, obs);
    if (remove_if_done && done) agent_bash_remove_job(w, job);
    return obs;
}

static int agent_tool_job_id(const agent_tool_call *call) {
    return agent_parse_int_default(agent_tool_arg_value(call, "job"), 0, 0, INT_MAX);
}

static pid_t agent_tool_pid(const agent_tool_call *call) {
    return (pid_t)agent_parse_int_default(agent_tool_arg_value(call, "pid"), 0, 0, INT_MAX);
}

/* ============================================================================
 * Tool Dispatch
 * ============================================================================
 */

/* Execute one parsed Qwen tool call and return the text that will be appended as
 * the tool-role result.  UI visualization already happened while streaming; this
 * function is only about side effects and the model-visible observation. */
static void agent_tool_observation_init(agent_tool_observation *obs) {
    memset(obs, 0, sizeof(*obs));
    obs->parts = xmalloc(sizeof(obs->parts[0]));
    memset(obs->parts, 0, sizeof(obs->parts[0]));
    obs->part_count = 1;
    obs->part_cap = 1;
}

static void agent_tool_observation_puts(agent_tool_observation *obs,
                                        const char *text) {
    if (!obs->part_count) agent_tool_observation_init(obs);
    agent_tool_text_part *part = &obs->parts[obs->part_count - 1];
    size_t n = text ? strlen(text) : 0;
    if (part->len + n + 1 > part->cap) {
        size_t cap = part->cap ? part->cap : 128;
        while (cap < part->len + n + 1) cap *= 2;
        part->text = xrealloc(part->text, cap);
        part->cap = cap;
    }
    if (n) memcpy(part->text + part->len, text, n);
    part->len += n;
    part->text[part->len] = '\0';
}

static void agent_tool_observation_add_image(agent_tool_observation *obs,
                                             q36_vision_embedding *embedding) {
    if (obs->image_count == obs->image_cap) {
        size_t cap = obs->image_cap ? obs->image_cap * 2 : 2;
        obs->images = xrealloc(obs->images, cap * sizeof(obs->images[0]));
        obs->files = xrealloc(obs->files, cap * sizeof(*obs->files));
        obs->image_cap = cap;
    }
    obs->files[obs->image_count] = (agent_image_file){0};
    obs->images[obs->image_count++] = *embedding;
    memset(embedding, 0, sizeof(*embedding));
    if (obs->part_count == obs->part_cap) {
        size_t cap = obs->part_cap ? obs->part_cap * 2 : 2;
        obs->parts = xrealloc(obs->parts, cap * sizeof(obs->parts[0]));
        obs->part_cap = cap;
    }
    memset(&obs->parts[obs->part_count++], 0, sizeof(obs->parts[0]));
}

static void agent_tool_observation_free(agent_tool_observation *obs) {
    if (!obs) return;
    for (size_t i = 0; i < obs->part_count; i++) free(obs->parts[i].text);
    for (size_t i = 0; i < obs->image_count; i++)
        q36_vision_embedding_free(&obs->images[i]);
    free(obs->parts);
    for (size_t i=0;i<obs->image_count;i++) free(obs->files[i].data);
    free(obs->files);
    free(obs->images);
    memset(obs, 0, sizeof(*obs));
}

static void agent_tool_view_image(agent_worker *w,
                                  const agent_tool_call *call,
                                  agent_tool_observation *obs) {
    const char *path = agent_tool_arg_value(call, "path");
    if (!path || !path[0]) {
        agent_tool_observation_puts(obs, "Tool error: view_image requires path\n");
        return;
    }
    if (!q36_engine_has_vision(w->engine)) {
        agent_tool_observation_puts(
            obs, "Tool error: view_image requires q36-agent --vision FILE\n");
        return;
    }
    q36_vision_embedding embedding = {0};
    char err[256] = {0};
    char expanded[PATH_MAX];
    agent_image_file file = {0};
    int encoded = agent_expand_home_path(path, expanded, sizeof(expanded)) &&
        q36_image_read_file(expanded, &file.data, &file.len, err, sizeof(err)) &&
        q36_engine_vision_encode_memory(w->engine, file.data, file.len, &embedding, err, sizeof(err));
    if (!encoded) {
        free(file.data);
        agent_tool_observation_puts(obs, "Tool error: view_image failed: ");
        agent_tool_observation_puts(obs, err[0] ? err : "unable to decode image");
        agent_tool_observation_puts(obs, "\n");
        return;
    }

    char shown[PATH_MAX + 80];
    snprintf(shown, sizeof(shown), "\n[tool:view_image] %s\n", path);
    agent_publish(w, shown, strlen(shown));
    agent_tool_observation_add_image(obs, &embedding);
    obs->files[obs->image_count-1] = file;
    char meta[PATH_MAX + 192];
    snprintf(meta, sizeof(meta),
             "\nImage observation attached (%ux%u, %u visual tokens).\n",
             obs->images[obs->image_count - 1].width,
             obs->images[obs->image_count - 1].height,
             obs->images[obs->image_count - 1].token_count);
    agent_tool_observation_puts(obs, meta);
}

static char *agent_execute_tool_call(agent_worker *w, const agent_tool_call *call) {
    agent_buf result = {0};
    if (!call->name) return xstrdup("Tool error: missing tool name\n");

    if (!strcmp(call->name, "read")) return agent_tool_read(w, call);
    if (!strcmp(call->name, "more")) return agent_tool_more(w, call);
    if (!strcmp(call->name, "write")) return agent_tool_write(w, call);
    if (!strcmp(call->name, "list")) return agent_tool_list(call);
    if (!strcmp(call->name, "edit")) return agent_tool_edit(w, call);
    if (!strcmp(call->name, "search")) return agent_tool_search(w, call);
    if (!strcmp(call->name, "google_search")) return agent_tool_google_search(w, call);
    if (!strcmp(call->name, "visit_page")) return agent_tool_visit_page(w, call);

    if (!strcmp(call->name, "bash")) {
        const char *cmd = agent_tool_arg_value(call, "command");
        if (!cmd || !cmd[0]) return xstrdup("Tool error: bash requires command\n");
        int timeout = agent_parse_timeout(agent_tool_arg_value(call, "timeout_sec"));
        int refresh = agent_parse_int_default(agent_tool_arg_value(call, "refresh_sec"),
                                              60, 1, 3600);
        char err[160] = {0};
        agent_bash_job *job = agent_bash_start(w, cmd, timeout, err, sizeof(err));
        if (!job) {
            agent_buf_puts(&result, "Tool error: bash failed to start: ");
            agent_buf_puts(&result, err[0] ? err : "unknown error");
            agent_buf_puts(&result, "\n");
            return agent_buf_take(&result);
        }
        return agent_bash_job_tool_result(w, job, true, refresh, false, true);
    }

    if (!strcmp(call->name, "bash_status") ||
        !strcmp(call->name, "bash_stop"))
    {
        int job_id = agent_tool_job_id(call);
        pid_t pid = agent_tool_pid(call);
        agent_bash_job *job = agent_bash_find_job(w, job_id, pid);
        if (!job) {
            char msg[128];
            snprintf(msg, sizeof(msg), "Tool error: bash job not found: job=%d pid=%ld\n",
                     job_id, (long)pid);
            return xstrdup(msg);
        }
        int refresh = agent_parse_int_default(agent_tool_arg_value(call, "refresh_sec"),
                                              0, 0, 3600);
        bool stop = !strcmp(call->name, "bash_stop");
        bool wait = stop || refresh > 0;
        if (stop && refresh == 0) refresh = 1;
        return agent_bash_job_tool_result(w, job, wait, refresh, stop, true);
    }

    {
        char header[256];
        snprintf(header, sizeof(header), "\n[tool:%s] unknown tool\n", call->name);
        agent_publish(w, header, strlen(header));
        agent_buf_puts(&result, "Tool error: unknown tool: ");
        agent_buf_puts(&result, call->name);
        agent_buf_puts(&result, "\n");
        return agent_buf_take(&result);
    }
}

/* One searchable line per call, even for a long script. Keep the command
 * that introduces a heredoc, never its body. */
static void chatlog_command(agent_buf *msg, const char *cmd) {
    if (!cmd) return;
    while (isspace((unsigned char)*cmd)) cmd++;
    size_t n = strcspn(cmd, "\r\n");
    if (!n) return;
    if (n > 160) {
        n = 160;
        while (n && ((unsigned char)cmd[n] & 0xc0) == 0x80) n--;
    }
    agent_buf_puts(msg, " $ ");
    agent_buf_append(msg, cmd, n);
    cmd += n;
    if (cmd[strspn(cmd, " \t\r\n")]) agent_buf_puts(msg, "...");
}

/* Record the outcome, never the command output (which may itself be log text). */
static void chatlog_tool(agent_chatlog *log, const agent_tool_call *call, const char *result) {
    if (!log->fp) return;
    const char *name = call->name ? call->name : "unknown";
    const char *path = agent_tool_arg_value(call, "path");
    const char *status = !strncmp(result, "Tool error:", 11) ? "error" : "ok";
    char exit_status[48];
    int job = 0;
    if (streq_any(name, "bash", "bash_status", "bash_stop", NULL) &&
        sscanf(result, "bash job=%d", &job) == 1) {
        const char *line = strchr(result, '\n');
        int code;
        if (line && sscanf(line + 1, "exit_status=%d", &code) == 1) {
            snprintf(exit_status, sizeof(exit_status), "exit %d", code);
            status = exit_status;
        } else status = "job started";
    }
    agent_buf msg = {0};
    agent_buf_append(&msg, name, strcspn(name, "\r\n"));
    if (job > 0) {
        char label[32];
        snprintf(label, sizeof(label), " job=%d", job);
        agent_buf_puts(&msg, label);
    }
    if (!strcmp(name, "bash")) {
        chatlog_command(&msg, agent_tool_arg_value(call, "command"));
    } else if (path && *path) {
        agent_buf_puts(&msg, " ");
        agent_buf_append(&msg, path, strcspn(path, "\r\n"));
    }
    agent_buf_puts(&msg, " — ");
    agent_buf_puts(&msg, status);
    chatlog_record(log, "tool", msg.ptr, msg.len);
    free(msg.ptr);
}

/* Execute all tool calls from one Qwen tool block, preserving per-call labels in the
 * combined result so the model can associate observations with calls. */
static agent_tool_observation agent_execute_tool_observation(
        agent_worker *w, const agent_tool_calls *calls) {
    agent_tool_observation obs;
    agent_tool_observation_init(&obs);
    for (int i = 0; i < calls->len; i++) {
        char hdr[128];
        snprintf(hdr, sizeof(hdr), "Tool result %d (%s):\n", i + 1,
                 calls->v[i].name ? calls->v[i].name : "unknown");
        agent_tool_observation_puts(&obs, hdr);
        if (calls->v[i].name && !strcmp(calls->v[i].name, "view_image")) {
            size_t before = obs.image_count;
            agent_tool_view_image(w, &calls->v[i], &obs);
            chatlog_tool(&w->chatlog, &calls->v[i], obs.image_count > before ? "ok" : "Tool error:");
            continue;
        }
        char *res = agent_execute_tool_call(w, &calls->v[i]);
        chatlog_tool(&w->chatlog, &calls->v[i], res);
        agent_tool_observation_puts(&obs, res);
        if (res[0] && res[strlen(res) - 1] != '\n')
            agent_tool_observation_puts(&obs, "\n");
        free(res);
    }
    if (calls->len == 1) obs.name = calls->v[0].name;
    if (calls->len == 0)
        agent_tool_observation_puts(&obs, "Tool error: empty tool call block\n");
    return obs;
}

typedef struct {
    char call[41];
    char result[41];
    char reply[41];
} agent_tool_step;

static void agent_tool_step_key(agent_tool_step *step, const agent_tool_call *call) {
    /* These tools advance a cursor or wait for an existing job. */
    if (!call->name || !strcmp(call->name, "more") || !strcmp(call->name, "bash_status") ||
        !strcmp(call->name, "bash_stop") || !strcmp(call->name, "view_image")) return;
    agent_buf key = {0};
    agent_buf_append(&key, call->name, strlen(call->name) + 1);
    for (int i = 0; i < call->argc; i++) {
        agent_buf_append(&key, call->args[i].name, strlen(call->args[i].name) + 1);
        agent_buf_append(&key, call->args[i].value, strlen(call->args[i].value) + 1);
    }
    q36_kvstore_sha1_bytes_hex(key.ptr, key.len, step->call);
    free(key.ptr);
}

static void agent_tool_step_result(agent_tool_step *step, const char *result) {
    const char *body = "Tool result 1 (bash):\nbash job=";
    if (!strncmp(result,"bash job=",9)) body="bash job=";
    if (!strncmp(result, body, strlen(body))) {
        const char *header_end = strchr(result + strlen(body), '\n');
        const char *done = strstr(result + strlen(body), " status=done ");
        if (!header_end || !done || done > header_end) return;
        /* Job IDs, PIDs and elapsed time change even when a command does not. */
        const char *timeout = strstr(done, " timed_out=");
        if (!timeout || timeout > header_end) return;
        result = timeout;
    }
    q36_kvstore_sha1_bytes_hex(result, strlen(result), step->result);
}

static bool agent_tool_loop(const agent_tool_step recent[6], const agent_tool_step *next) {
    if (!next->call[0]) return false;
    for (int period = 1; period <= 3; period++) {
        const agent_tool_step *cycle = recent + 6 - period * 2;
        if (strcmp(cycle[0].call, next->call) || strcmp(cycle[0].reply, next->reply)) continue;
        int i = 0;
        while (i < period && cycle[i].result[0] &&
               !memcmp(&cycle[i], &cycle[i + period], sizeof(*cycle))) i++;
        if (i == period) return true;
    }
    return false;
}

static void agent_tool_record(agent_tool_step recent[6], const agent_tool_step *step) {
    memmove(recent,recent+1,5*sizeof(*recent));
    recent[5]=*step;
}

static const char agent_tool_loop_warning[] =
    "Tool skipped because these calls keep returning the same results. "
    "Try a different approach or explain what is blocking progress.\n";

static void agent_vision_spans_free(q36_vision_span *spans, size_t count) {
    if (!spans) return;
    for (size_t i = 0; i < count; i++)
        q36_vision_embedding_free(&spans[i].embedding);
    free(spans);
}

static bool agent_tool_observation_build(agent_worker *w,
                                         const agent_tool_observation *obs,
                                         q36_tokens *tokens,
                                         q36_vision_span **spans_out,
                                         char *err, size_t err_len) {
    const char **parts = xmalloc(obs->part_count * sizeof(parts[0]));
    for (size_t i = 0; i < obs->part_count; i++)
        parts[i] = obs->parts[i].text ? obs->parts[i].text : "";
    q36_vision_embedding *images = NULL;
    q36_vision_span *spans = NULL;
    if (obs->image_count) {
        images = xmalloc(obs->image_count * sizeof(images[0]));
        spans = xmalloc(obs->image_count * sizeof(spans[0]));
        memset(images, 0, obs->image_count * sizeof(images[0]));
        memset(spans, 0, obs->image_count * sizeof(spans[0]));
        const int n_embd = q36_engine_embd_dim(w->engine);
        for (size_t i = 0; i < obs->image_count; i++) {
            const q36_vision_embedding *src = &obs->images[i];
            if (!src->data || src->token_count == 0 || n_embd <= 0 ||
                (uint64_t)src->token_count >
                    SIZE_MAX / (uint64_t)n_embd / sizeof(float)) {
                snprintf(err, err_len, "invalid image observation embedding");
                for (size_t j = 0; j < i; j++)
                    q36_vision_embedding_free(&images[j]);
                free(images);
                free(spans);
                free(parts);
                q36_tokens_free(tokens);
                return false;
            }
            const size_t bytes = (size_t)src->token_count *
                                 (size_t)n_embd * sizeof(float);
            images[i] = *src;
            images[i].data = malloc(bytes);
            if (!images[i].data) {
                snprintf(err, err_len, "unable to copy image observation embedding");
                for (size_t j = 0; j <= i; j++)
                    q36_vision_embedding_free(&images[j]);
                free(images);
                free(spans);
                free(parts);
                q36_tokens_free(tokens);
                return false;
            }
            memcpy(images[i].data, src->data, bytes);
        }
    }
    q36_tokens_copy(tokens, &w->transcript);
    bool ok = true;
    if (q36_engine_is_muse(w->engine)) {
        muse_result_begin(w->engine,tokens,obs->name);
        for (size_t i=0;i<=obs->image_count;i++) {
            if (parts[i]) q36_tokenize_text(w->engine,parts[i],tokens);
            if (i<obs->image_count && !q36_prompt_append_vision(w->engine,tokens,
                    spans+i,images+i,err,err_len)) {
                ok=false;
                break;
            }
        }
        muse_result_end(w->engine,tokens);
    } else if (q36_engine_is_inkling(w->engine)) {
        for (size_t i = 0; i <= obs->image_count; i++) {
            if (!obs->image_count || (parts[i] && parts[i][0]))
                inkling_append_result(w->engine, tokens, obs->name, parts[i]);
            if (i == obs->image_count) break;
            inkling_append_tool_header(w->engine, tokens, obs->name);
            if (!q36_prompt_append_vision(w->engine, tokens, &spans[i], &images[i], err, err_len)) {
                ok = false;
                break;
            }
        }
    } else {
        ok = q36_chat_append_multimodal_message(w->engine, tokens, "tool",
            parts, images, obs->image_count, spans, err, err_len) != 0;
    }
    free(parts);
    if (!ok) {
        for (size_t i = 0; i < obs->image_count; i++) {
            q36_vision_embedding_free(&images[i]);
            q36_vision_embedding_free(&spans[i].embedding);
        }
    }
    free(images);
    if (!ok) {
        free(spans);
        q36_tokens_free(tokens);
        return false;
    }
    *spans_out = spans;
    return true;
}

static int agent_tool_observation_fits(agent_worker *w,
                                        const agent_tool_observation *obs,
                                        int reserve_tokens,
                                        int *tokens_out,
                                        char *err, size_t err_len) {
    q36_tokens tmp = {0};
    q36_vision_span *spans = NULL;
    if (err_len) err[0] = '\0';
    if (!agent_tool_observation_build(w, obs, &tmp, &spans,
                                      err, err_len))
        return -1;
    int tokens = tmp.len;
    q36_tokens_free(&tmp);
    agent_vision_spans_free(spans, obs->image_count);
    if (tokens_out) *tokens_out = tokens;
    int ctx = w->cfg->gen.ctx_size;
    int compact = agent_compact_reserve_tokens(w) + 128;
    if (reserve_tokens < compact) reserve_tokens = compact;
    return ctx > 0 && tokens < ctx - reserve_tokens;
}

static bool agent_tool_observation_commit(agent_worker *w,
                                          agent_tool_observation *obs,
                                          char *err, size_t err_len) {
    q36_tokens next = {0};
    q36_vision_span *spans = NULL;
    if (!agent_tool_observation_build(w, obs, &next, &spans, err, err_len))
        return false;
    q36_tokens_free(&w->transcript);
    w->transcript = next;
    agent_worker_images_append(w, spans, obs->files, obs->image_count);
    free(spans);
    return true;
}

/* If compaction happens while a bash process is still alive, inject a small
 * tool-role reminder into the rebuilt transcript.  Otherwise the summary could
 * preserve the user's task but lose the fact that an external process still
 * needs status/wait/stop handling. */
static char *agent_bash_jobs_compaction_observation(agent_worker *w) {
    if (!w->bash_jobs) return NULL;
    agent_buf out = {0};
    agent_buf_puts(&out,
        "Bash job update after context compaction. Running jobs still need explicit bash_status or bash_stop if relevant.\n");
    for (agent_bash_job *job = w->bash_jobs, *next = NULL; job; job = next) {
        next = job->next;
        bool done = false;
        char *obs = agent_bash_observation(job, true, &done);
        char hdr[64];
        snprintf(hdr, sizeof(hdr), "\nJob %d:\n", job->id);
        agent_buf_puts(&out, hdr);
        agent_buf_puts(&out, obs);
        free(obs);
        if (done) agent_bash_remove_job(w, job);
    }
    return agent_buf_take(&out);
}

/* ============================================================================
 * Context Compaction
 * ============================================================================
 *
 * Compaction asks the model for durable task state, then rebuilds the live
 * transcript as: system prompt + summary + recent verbatim tail.  This keeps
 * the active KV usable while avoiding unbounded transcript growth.
 */

/* Decide when to compact before an ordinary turn or before appending a large
 * tool result.  The fixed free-token threshold is capped proportionally for
 * smaller contexts so tests with tiny contexts still compact rather than fail. */
static bool agent_worker_should_compact(agent_worker *w, int extra) {
    int ctx = w->cfg->gen.ctx_size, used = w->transcript.len + extra;
    return agent_context_should_compact(ctx, used) ||
           (used > 0 && ctx - used <= agent_compact_reserve_tokens(w) + 128);
}

static bool agent_header_matches(const q36_tokens *header, const int *at, int left) {
    return header->len && header->len <= left &&
           !memcmp(header->v, at, (size_t)header->len * sizeof(int));
}

/* Prefer a complete exchange near the target. A tool response can have a
 * user header on older Qwen models. Never drop an unsummarized suffix. */
static int agent_compact_tail_boundary(const q36_tokens *t, int sys_len,
                                       int summary_bottom, int budget,
                                       const q36_tokens *user, const q36_tokens *assistant,
                                       const q36_tokens *wrapped) {
    int target = t->len - budget;
    if (target < sys_len) target = sys_len;
    if (target > summary_bottom) target = summary_bottom;
    int first = t->len - 2 * budget;
    if (first < sys_len) first = sys_len;
    int closest = target, distance = INT_MAX;
    bool after_user = false;
    for (int i = first; i <= summary_bottom && i < t->len; i++) {
        const int *at = t->v + i;
        int left = t->len - i;
        if (agent_header_matches(user, at, left)) {
            after_user = !agent_header_matches(wrapped, at + user->len, left - user->len);
            if (!after_user) continue;
        } else if (agent_header_matches(assistant, at, left)) {
            if (after_user) {
                after_user = false;
                continue;
            }
        } else continue;
        if (abs(i - target) < distance) {
            closest = i;
            distance = abs(i - target);
        }
    }
    return closest;
}

static int agent_compact_tail_budget(int ctx) {
    int budget = ctx / AGENT_COMPACT_TAIL_DIVISOR;
    if (budget > AGENT_COMPACT_TAIL_CAP_TOKENS) budget = AGENT_COMPACT_TAIL_CAP_TOKENS;
    return budget > 0 ? budget : 1;
}

static int agent_compact_tail_start(agent_worker *w, const q36_tokens *history,
                                    int sys_len, int summary_bottom) {
    q36_tokens user = {0}, assistant = {0}, wrapped = {0};
    q36_engine *e = w->engine;
    if (q36_engine_is_nemochonk(e)) {
        int budget = agent_compact_tail_budget(w->cfg->gen.ctx_size);
        int target = history->len - budget;
        if (target < sys_len) target = sys_len;
        if (target > summary_bottom) target = summary_bottom;
        int inst = agent_special_token_id(e, "[INST]");
        int after = agent_special_token_id(e, "[/TOOL_RESULTS]");
        int best = -1, result = -1;
        for (int i = sys_len; i < history->len && i <= summary_bottom; i++) {
            if (i < history->len - 2*budget) continue;
            if (history->v[i] == inst && (best < 0 || abs(i-target) < abs(best-target))) best = i;
            if (i < summary_bottom && history->v[i] == after &&
                (result < 0 || abs(i+1-target) < abs(result-target))) result = i+1;
        }
        return best >= 0 ? best : result >= 0 ? result : target;
    } else if (q36_engine_is_muse(e)) {
        q36_tokenize_rendered_chat(e, "<|start|>user<|message|>", &user);
        q36_tokenize_rendered_chat(e, "<|start|>assistant", &assistant);
    } else if (q36_engine_is_inkling(e)) {
        q36_tokenize_rendered_chat(e, "<|message_user|>", &user);
        q36_tokenize_rendered_chat(e, "<|message_model|>", &assistant);
    } else {
        q36_tokenize_rendered_chat(e, "<|im_start|>user\n", &user);
        q36_tokenize_rendered_chat(e, "<|im_start|>assistant\n", &assistant);
        if (!q36_engine_is_qwen4(e)) q36_tokenize_rendered_chat(e, "<tool_response>\n", &wrapped);
    }
    int start = agent_compact_tail_boundary(history, sys_len, summary_bottom,
        agent_compact_tail_budget(w->cfg->gen.ctx_size), &user, &assistant, &wrapped);
    q36_tokens_free(&user);
    q36_tokens_free(&assistant);
    q36_tokens_free(&wrapped);
    return start;
}

static void agent_tokens_append_range(q36_tokens *dst, const q36_tokens *src,
                                      int start, int end) {
    if (start < 0) start = 0;
    if (end > src->len) end = src->len;
    for (int i = start; i < end; i++) q36_tokens_push(dst, src->v[i]);
}

/* Build the private prompt used to ask the model for durable state.  The prompt
 * explicitly forbids tool calls because the result is consumed internally, not
 * delivered as an assistant turn. */
static char *agent_compact_make_prompt(const char *reason) {
    agent_buf b = {0};
    agent_buf_puts(&b,
        "Internal q36-agent context compaction request. This is not a user request.\n"
        "Write a short handoff for continuing this conversation. Start with three short lines in this order:\n"
        "- Current objective and any binding user constraints.\n"
        "- Latest evidence: what the last relevant test or change established, and what remains uncertain.\n"
        "- Next step: the pending action or experiment, any blocker, or 'complete' if the task is done.\n\n"
        "Then preserve only the earlier facts needed to continue: user requirements, decisions, failed approaches, "
        "files changed, and paths or commands to recover important results. Prefer the latest corrections. "
        "Omit the chronological activity log and bulky output. Do not invent facts or plans.\n"
        "Do not solve unfinished tasks, calculate new results, or finish incomplete code in the summary. "
        "Record the user's requirements and what actually happened, leaving unfinished work pending.\n"
        "After the summary, stop. Do not continue the user task, do not call tools, and do not output thinking tags or Qwen tool markup.\n"
        "Output only the compact summary.\n");
    if (reason && reason[0]) {
        agent_buf_puts(&b, "\nCompaction reason: ");
        agent_buf_puts(&b, reason);
        agent_buf_puts(&b, "\n");
    }
    return agent_buf_take(&b);
}

static int agent_compact_summary_budget(int ctx) {
    int budget = ctx / 8;
    if (budget < 256) budget = 256;
    if (budget > AGENT_COMPACT_SUMMARY_MAX_TOKENS)
        budget = AGENT_COMPACT_SUMMARY_MAX_TOKENS;
    return budget;
}

/* A model may reason despite a direct summary request. Feed it to
 * the temporary session, but only copy and charge ordinary summary tokens.
 * Match control IDs so quoted tag spellings in source code remain text. */
typedef struct {
    int think_start, think_end;
    int visible, hidden;
    bool thinking;
} agent_compact_output;

static bool agent_compact_keep_token(agent_compact_output *out, int token) {
    if (token == out->think_start) out->thinking = true;
    if (out->thinking || token == out->think_end) {
        if (token == out->think_end) out->thinking = false;
        out->hidden++;
        return false;
    }
    out->visible++;
    return true;
}

/* Native models can start directly in the public text channel. */
static void agent_summary_prefix(q36_engine *e, q36_tokens *t) {
    if (q36_engine_is_nemochonk(e)) return;
    if (q36_engine_is_inkling(e))
        q36_tokenize_rendered_chat(e, "<|message_model|><|content_text|>", t);
    else if (q36_engine_is_muse(e))
        q36_tokenize_rendered_chat(e, "<|start|>assistant to=user<|message|>", t);
    else
        q36_chat_append_assistant_prefix(e, t, Q36_THINK_NONE);
}

static int agent_compact_reserve_tokens(agent_worker *w) {
    if (w->compact_reserve) return w->compact_reserve;
    char *text = agent_compact_make_prompt("context pressure before continuing the current task");
    q36_tokens tokens = {0};
    q36_chat_append_message(w->engine, &tokens, "user", text);
    agent_summary_prefix(w->engine, &tokens);
    int reserve = tokens.len + 64 +
                  agent_compact_summary_budget(w->cfg->gen.ctx_size);
    free(text);
    q36_tokens_free(&tokens);
    w->compact_reserve = reserve;
    return reserve;
}

static int agent_compact_image_boundary(const q36_vision_span *images, size_t count,
                                        int pos, int wrapper) {
    for (size_t i = 0; i < count; i++) {
        const q36_vision_span *span = &images[i];
        int start = (int)span->token_start - wrapper;
        uint64_t end = (uint64_t)span->token_start +
                       span->embedding.token_count + (unsigned)wrapper;
        if (pos > start && (uint64_t)pos < end) return start;
    }
    return pos;
}

/* Only complete reasoning inside earlier assistant messages is disposable.
 * Source positions refer to the unmodified transcript until the rebuild
 * succeeds. A tool payload or a resumed response is never edited. */
static int agent_nano_clean_tail(q36_engine *e, q36_tokens *t, int start, int end,
                                 q36_vision_span *images, size_t count) {
    int user = agent_special_token_id(e, "[INST]");
    int result = agent_special_token_id(e, "[TOOL_RESULTS]");
    int system = agent_special_token_id(e, "[SYSTEM_PROMPT]");
    int reply = agent_special_token_id(e, "[/INST]");
    int after = agent_special_token_id(e, "[/TOOL_RESULTS]");
    int call = agent_special_token_id(e, "[TOOL_CALLS]");
    int open = -1, write = start;
    bool assistant = false;
    size_t image = 0;
    for (int i = start; i < t->len; i++) {
        int id = t->v[i];
        if (image < count && images[image].token_start == (uint32_t)i) {
            images[image++].token_start = write;
            open = -1;
        }
        if (i < end) {
            if (id == reply || id == after) {
                assistant = true;
                open = -1;
            } else if (id == user || id == system || id == result || id == call || id == q36_token_eos(e)) {
                assistant = false;
                open = -1;
            } else if (assistant && id == q36_token_think_start(e)) {
                open = write;
            } else if (id == q36_token_think_end(e) && open >= 0) {
                write = open;
                open = -1;
                continue;
            }
        }
        t->v[write++] = id;
    }
    int removed = t->len - write;
    t->len = write;
    return removed;
}

/* Perform the full compaction exchange and rebuild the live Q36 session from
 * the compacted transcript.  Any failure invalidates live KV because the model
 * may have just seen private compaction instructions that are not part of the
 * real conversation. */
static bool agent_worker_compact_transcript(agent_worker *w, const char *reason,
                                            int *open_assistant, bool keep_call,
                                            char *err, size_t err_len) {
    const int bottom = w->transcript.len;
    if (bottom <= 0) return true;

    q36_tokens sys = {0};
    agent_worker_build_system_tokens(w, &sys, w->thinking_enabled);
    if (q36_engine_is_nemochonk(w->engine)) agent_session_context(w, &sys);
    if (bottom <= sys.len) {
        q36_tokens_free(&sys);
        return true;
    }

    /* The parser owns the open call. Summarize only completed turns and
     * copy the whole assistant turn unchanged to the rebuilt session. */
    const int ctx = w->cfg->gen.ctx_size;
    int summary_budget = agent_compact_summary_budget(ctx);
    q36_tokens history = w->transcript;
    if (keep_call) {
        history.len = *open_assistant;
        if (history.len <= sys.len + agent_compact_tail_budget(ctx) + 256) {
            q36_tokens_free(&sys);
            return true;
        }
    }

    bool interactive = !keep_call && !w->cfg->non_interactive && isatty(STDOUT_FILENO);
    if (w->cfg->non_interactive) fprintf(stderr, "q36-agent: compacting context\n");
    if (interactive) agent_publishf(w,
        "\n\x1b[1;95mCOMPACTING\x1b[0m %s: summarizing durable task state\n\x1b[38;5;245m",
        reason && reason[0] ? reason : "context");

    char *prompt_text = agent_compact_make_prompt(reason);
    q36_tokens summary_suffix = {0};
    q36_chat_append_message(w->engine, &summary_suffix, "user", prompt_text);
    free(prompt_text);
    bool inkling = q36_engine_is_inkling(w->engine);
    bool muse = q36_engine_is_muse(w->engine);
    bool nano = q36_engine_is_nemochonk(w->engine);
    agent_summary_prefix(w->engine, &summary_suffix);
    int summary_bottom = history.len;
    if (summary_bottom > ctx - summary_suffix.len - summary_budget - 16)
        summary_bottom = ctx - summary_suffix.len - summary_budget - 16;
    summary_bottom = agent_compact_image_boundary(w->images, w->image_count, summary_bottom, !nano);
    if (summary_bottom <= sys.len) {
        snprintf(err, err_len, "context too small to summarize this conversation; use a larger --ctx");
        q36_tokens_free(&summary_suffix);
        q36_tokens_free(&sys);
        if (interactive) agent_publish(w, "\x1b[0m\n", 5);
        return false;
    }
    /* A full restored session may have no summary room. Summarize a bounded
     * prefix and retain EVERY unsummarized token verbatim in the new tail. */
    q36_tokens prompt = {0};
    agent_tokens_append_range(&prompt, &w->transcript, 0, summary_bottom);
    /* A bounded prefix may end inside a user message, thinking, or code.
     * Close it only in the private summary prompt; the real tail is untouched. */
    int im_start = agent_special_token_id(w->engine, nano ? "[INST]" : muse ? "<|start|>" :
                                          inkling ? "<|message_model|>" : "<|im_start|>");
    int im_end = (muse || nano) ? q36_token_eos(w->engine) :
                 agent_special_token_id(w->engine, inkling ? "<|end_message|>" : "<|im_end|>");
    int think_start = q36_token_think_start(w->engine);
    int think_end = q36_token_think_end(w->engine);
    int user = inkling ? agent_special_token_id(w->engine, "<|message_user|>") : im_start;
    int sys_id = nano ? agent_special_token_id(w->engine, "[SYSTEM_PROMPT]") : inkling ? agent_special_token_id(w->engine, "<|message_system|>") : im_start;
    int tool = nano ? agent_special_token_id(w->engine, "[TOOL_RESULTS]") : inkling ? agent_special_token_id(w->engine, "<|message_tool|>") : im_start;
    int user_end = nano ? agent_special_token_id(w->engine, "[/INST]") : -1;
    int tool_end = nano ? agent_special_token_id(w->engine, "[/TOOL_RESULTS]") : -1;
    int system_end = nano ? agent_special_token_id(w->engine, "[/SYSTEM_PROMPT]") : -1;
    bool message_open = false, think_open = false, assistant = false;
    int close = -1;
    for (int i = 0; i < prompt.len; i++) {
        int token = prompt.v[i];
        if (token == im_start || token == user || token == sys_id || token == tool) {
            message_open = true;
            think_open = false;
            assistant = token == im_start;
        }
        if (nano) {
            if (token == user) close = user_end;
            if (token == tool) close = tool_end;
            if (token == sys_id) close = system_end;
            if (token == user_end || token == tool_end) close = im_end;
            if (token == im_end || token == system_end) close = -1;
        }
        if (token == im_end) { message_open = false; think_open = false; }
        if (token == think_start) think_open = true;
        if (token == think_end) think_open = false;
        if (token == q36_token_eos(w->engine)) assistant = false;
    }
    if (nano) {
        if (think_open) q36_tokens_push(&prompt, think_end);
        if (close >= 0) q36_tokens_push(&prompt, close);
    } else if (message_open) {
        if (!inkling && !muse && think_open) q36_tokenize_rendered_chat(w->engine, "</think>\n", &prompt);
        q36_tokenize_rendered_chat(w->engine, muse ? "<|eot|>" :
                                   inkling ? "<|end_message|>" : "<|im_end|>\n", &prompt);
    }
    if (inkling && assistant) q36_tokens_push(&prompt, q36_token_eos(w->engine));
    agent_tokens_append_range(&prompt, &summary_suffix, 0, summary_suffix.len);
    q36_tokens_free(&summary_suffix);
    int cached = agent_session_cached_tokens(w, &prompt);
    agent_trace(w, "compaction summary prefix=%d total=%d retained_unsummarized=%d cached=%d prefill=%d",
                summary_bottom, bottom, bottom - summary_bottom, cached, prompt.len - cached);
    worker_begin_prefill(w, AGENT_WORKER_COMPACTING, cached, prompt.len);

    int summary_room = w->cfg->gen.ctx_size - prompt.len - 1;
    if (summary_room < 256) {
        snprintf(err, err_len, "not enough context left to request compaction summary");
        q36_tokens_free(&prompt);
        q36_tokens_free(&sys);
        if (interactive) agent_publish(w, "\x1b[0m\n", 5);
        return false;
    }
    int think_budget = summary_room - summary_budget;
    if (think_budget > AGENT_COMPACT_SUMMARY_MAX_TOKENS)
        think_budget = AGENT_COMPACT_SUMMARY_MAX_TOKENS;
    agent_compact_output out = {.think_start = q36_token_think_start(w->engine),
                                .think_end = q36_token_think_end(w->engine)};
    int tool_id = agent_special_token_id(w->engine, nano ? "[TOOL_CALLS]" : inkling ? "<|content_invoke_tool_json|>" :
                                         muse ? "<|eom|>" : "<tool_call>");

    q36_session_set_progress(w->session, worker_progress_cb, w);
    q36_session_set_display_progress(w->session, worker_progress_cb, w);
    q36_session_set_cancel(w->session, worker_cancel_session_cb, w);
    size_t summary_images = 0;
    while (summary_images < w->image_count &&
           (uint64_t)w->images[summary_images].token_start +
           w->images[summary_images].embedding.token_count + !nano <= (uint64_t)summary_bottom)
        summary_images++;
    int sync_rc = agent_session_sync(w, &prompt, w->images, summary_images,
                                    true, err, err_len);
    q36_session_set_cancel(w->session, NULL, NULL);
    q36_session_set_progress(w->session, NULL, NULL);
    q36_session_set_display_progress(w->session, NULL, NULL);
    if (sync_rc == Q36_SESSION_SYNC_INTERRUPTED) {
        q36_session_invalidate(w->session);
        snprintf(err, err_len, "interrupted");
        agent_publish_system_status(
            w, "Compaction interrupted; keeping the previous conversation state.");
        q36_tokens_free(&prompt);
        q36_tokens_free(&sys);
        if (interactive) agent_publish(w, "\x1b[0m\n", 5);
        worker_clear_interrupt(w);
        return false;
    }
    if (sync_rc != 0) {
        q36_session_invalidate(w->session);
        q36_tokens_free(&prompt);
        q36_tokens_free(&sys);
        if (interactive) agent_publish(w, "\x1b[0m\n", 5);
        return false;
    }

    /* From here until the final rebuild, the live KV contains the internal
     * compaction prompt/summary, while w->transcript still contains the real
     * conversation.  If anything fails, invalidate live KV so the next turn
     * cannot accidentally continue from the private compaction exchange. */
    agent_buf summary = {0};
    char eval_err[160] = {0};
    double t0 = now_sec();
    while (out.visible < summary_budget && out.visible + out.hidden < summary_room) {
        if (worker_should_interrupt(w)) {
            snprintf(err, err_len, "interrupted");
            q36_session_invalidate(w->session);
            q36_tokens_free(&prompt);
            q36_tokens_free(&sys);
            free(summary.ptr);
            if (interactive) agent_publish(w, "\x1b[0m\n", 5);
            agent_publish_system_status(
                w, "Compaction interrupted; keeping the previous conversation state.");
            worker_clear_interrupt(w);
            return false;
        }
        /* A hidden block must leave space for its closing token. */
        int left = think_budget - out.hidden;
        int token;
        if (out.thinking && left == 1) token = out.think_end;
        else if (inkling || left < 2)
            token = q36_session_argmax_excluding(w->session, out.think_start);
        else token = q36_session_argmax(w->session);
        if (token == q36_token_eos(w->engine) || token == im_end || token == tool_id ||
            token == im_start || (token == out.think_end && !out.thinking)) break;
        if (q36_session_eval(w->session, token, eval_err, sizeof(eval_err)) != 0) {
            snprintf(err, err_len, "%s", eval_err);
            q36_session_invalidate(w->session);
            q36_tokens_free(&prompt);
            q36_tokens_free(&sys);
            free(summary.ptr);
            if (interactive) agent_publish(w, "\x1b[0m\n", 5);
            return false;
        }

        if (agent_compact_keep_token(&out, token)) {
            size_t len;
            char *text = q36_token_text(w->engine, token, &len);
            agent_buf_append(&summary, text, len);
            free(text);
        }
        double dt = now_sec() - t0;
        pthread_mutex_lock(&w->mu);
        w->status.generated = out.visible + out.hidden;
        w->status.compact_hidden = out.hidden;
        w->status.gen_tps = dt > 0.0 ? (double)w->status.generated / dt : 0.0;
        w->status.greedy_sampling = false;
        agent_wake_locked(w);
        pthread_mutex_unlock(&w->mu);
    }
    q36_tokens_free(&prompt);
    agent_trace(w,"compaction tokens summary=%d thinking=%d budget=%d",out.visible,out.hidden,summary_budget);
    if (!summary.len || strspn(summary.ptr, " \t\r\n") == summary.len) {
        if (interactive) agent_publish(w, "\x1b[0m\n", 5);
        snprintf(err, err_len, "empty compaction summary; keeping the previous conversation");
        q36_session_invalidate(w->session);
        q36_tokens_free(&sys);
        free(summary.ptr);
        return false;
    }
    if (interactive) {
        agent_publish(w, summary.ptr, summary.len);
        agent_publish(w, "\x1b[0m\n", 5);
    }
    agent_trace_text(w, "compaction-summary", summary.ptr, summary.len);
    int tail_start = agent_compact_tail_start(w, &history, sys.len, summary_bottom);
    tail_start = agent_compact_image_boundary(w->images, w->image_count, tail_start, !nano);
    q36_tokens compacted = {0};
    q36_tokens_copy(&compacted, &sys);
    if (inkling) q36_chat_append_assistant_prefix(w->engine, &compacted, agent_worker_think_mode(w));

    agent_buf summary_msg = {0};
    agent_buf_puts(&summary_msg,
        "\n\n[q36-agent compacted earlier conversation. Durable task-state summary follows.]\n");
    agent_buf_puts(&summary_msg, summary.ptr);
    if (summary_msg.len && summary_msg.ptr[summary_msg.len - 1] != '\n')
        agent_buf_puts(&summary_msg, "\n");
    agent_buf_puts(&summary_msg, "[End compacted summary. Recent conversation continues verbatim below.]\n\n");
    q36_chat_append_message(w->engine, &compacted, "user", summary_msg.ptr);
    if (nano) q36_chat_append_assistant_prefix(w->engine, &compacted, agent_worker_think_mode(w));
    free(summary_msg.ptr);
    free(summary.ptr);

    int resumed_start = -1;
    /* Generation resumes inside the SAME assistant message, including any
     * partial word or code line. A synthetic user request to "continue" can
     * make the model skip the unfinished fragment or start a different task. */
    if (open_assistant && tail_start > *open_assistant) {
        bool in_think = false;
        for (int i = *open_assistant; i < tail_start; i++) {
            if (w->transcript.v[i] == think_start) in_think = true;
            if (w->transcript.v[i] == think_end) in_think = false;
        }
        resumed_start = compacted.len;
        if (nano) {
            if (in_think) q36_tokens_push(&compacted, think_start);
        } else if (inkling)
            q36_tokenize_rendered_chat(w->engine, in_think ? "<|message_model|><|content_thinking|>" :
                                      "<|message_model|><|content_text|>", &compacted);
        else {
            /* Resume the open frame without rewriting Qwen4's effort header. */
            q36_tokens frame = {0};
            q36_chat_append_assistant_prefix(w->engine, &frame,
                                            in_think ? Q36_THINK_HIGH : Q36_THINK_NONE);
            agent_tokens_append_range(&compacted, &frame, 0, frame.len);
            q36_tokens_free(&frame);
        }
    } else if (tail_start < bottom &&
        w->transcript.v[tail_start] != user && w->transcript.v[tail_start] != im_start &&
        w->transcript.v[tail_start] != sys_id && w->transcript.v[tail_start] != tool) {
        q36_chat_append_message(w->engine, &compacted, "user",
            "[Verbatim tail of the previous conversation; it may begin mid-message.]\n");
    }
    const int tail_dst_start = compacted.len;
    if (open_assistant && resumed_start < 0)
        resumed_start = tail_dst_start + *open_assistant - tail_start;
    agent_tokens_append_range(&compacted, &w->transcript, tail_start, bottom);
    q36_vision_span *old_images = w->images;
    size_t old_image_count = w->image_count;
    size_t old_image_cap = w->image_cap;
    q36_vision_span *new_images = old_image_count ?
        xmalloc(old_image_count * sizeof(new_images[0])) : NULL;
    bool *kept_images = old_image_count ?
        calloc(old_image_count, sizeof(kept_images[0])) : NULL;
    if (old_image_count && !kept_images) {
        free(new_images);
        q36_tokens_free(&compacted);
        q36_tokens_free(&sys);
        q36_session_invalidate(w->session);
        snprintf(err, err_len, "out of memory retaining compacted images");
        return false;
    }
    size_t new_image_count = 0;
    for (size_t i = 0; i < old_image_count; i++) {
        uint64_t image_end = (uint64_t)old_images[i].token_start +
                             old_images[i].embedding.token_count;
        if (old_images[i].token_start >= (uint32_t)tail_start &&
            image_end <= (uint64_t)bottom) {
            new_images[new_image_count] = old_images[i];
            new_images[new_image_count].token_start =
                (uint32_t)(tail_dst_start +
                           (int)old_images[i].token_start - tail_start);
            new_image_count++;
            kept_images[i] = true;
        }
    }

    if (nano) {
        int end = resumed_start >= 0 ? resumed_start : compacted.len;
        int removed = agent_nano_clean_tail(w->engine, &compacted, tail_dst_start, end,
                                             new_images, new_image_count);
        if (resumed_start >= 0) resumed_start -= removed;
        agent_trace(w, "compaction removed_thinking=%d", removed);
    }
    agent_trace_tokens(w, "compacted_transcript", &compacted, 0);
    if (keep_call && compacted.len >= ctx - agent_compact_reserve_tokens(w) - 128) {
        /* Too little completed history. Let the caller retry a smaller edit. */
        free(new_images);
        free(kept_images);
        q36_tokens_free(&compacted);
        q36_tokens_free(&sys);
        q36_session_invalidate(w->session);
        return true;
    }
    if (compacted.len >= ctx - agent_compact_reserve_tokens(w) - 128) {
        snprintf(err, err_len, "compacted conversation leaves no working room; use a larger --ctx");
        free(new_images);
        free(kept_images);
        q36_tokens_free(&compacted);
        q36_tokens_free(&sys);
        q36_session_invalidate(w->session);
        return false;
    }


    if (interactive) agent_publishf(w,
        "\x1b[1;95mCOMPACTING\x1b[0m rebuilding context: old=%d summary+tail=%d tail=%d\n",
        bottom, compacted.len, bottom - tail_start);

    q36_tokens old_transcript = {0};
    q36_tokens_copy(&old_transcript, &w->transcript);
    q36_tokens_free(&w->transcript);
    w->transcript = compacted;
    w->images = new_images;
    w->image_count = new_image_count;
    w->image_cap = old_image_count;
    if (agent_worker_sync_tokens(w, &w->transcript, true, err, err_len) != 0) {
        q36_session_invalidate(w->session);
        q36_tokens_free(&w->transcript);
        w->transcript = old_transcript;
        free(new_images);
        w->images = old_images;
        w->image_count = old_image_count;
        w->image_cap = old_image_cap;
        free(kept_images);
        q36_tokens_free(&sys);
        return false;
    }
    size_t kept = 0;
    for (size_t i = 0; i < old_image_count; i++) {
        if (kept_images[i]) w->files[kept++] = w->files[i];
        else {
            free(w->files[i].data);
            q36_vision_embedding_free(&old_images[i].embedding);
        }
    }
    free(old_images);
    free(kept_images);
    pthread_mutex_lock(&w->mu);
    agent_hints_compacted(&w->hints);
    pthread_mutex_unlock(&w->mu);
    agent_worker_note_system_prompt_seen(w);
    w->chatlog_needs_prompt = false;
    q36_tokens_free(&old_transcript);
    q36_tokens_free(&sys);
    /* Do not insert an observation inside a response we are still emitting. */
    char *bash_update = open_assistant ? NULL : agent_bash_jobs_compaction_observation(w);
    if (bash_update) {
        q36_chat_append_message(w->engine, &w->transcript, "tool", bash_update);
        w->session_dirty = true;
        agent_trace_text(w, "tool-after-compaction", bash_update, strlen(bash_update));
        if (interactive) agent_publish(w, "\x1b[90mCOMPACTING added bash job update after rebuild\x1b[0m\n",
                      strlen("\x1b[90mCOMPACTING added bash job update after rebuild\x1b[0m\n"));
        free(bash_update);
    }
    agent_trace(w, "compacted reason=\"%s\" old=%d new=%d tail_start=%d tail=%d",
                reason ? reason : "", bottom, w->transcript.len,
                tail_start, bottom - tail_start);
    if (open_assistant) *open_assistant = resumed_start;
    return true;
}

static bool agent_worker_compact(agent_worker *w, const char *reason,
                                  char *err, size_t err_len) {
    return agent_worker_compact_transcript(w, reason, NULL, false, err, err_len);
}

static bool agent_worker_user_fits(agent_worker *w, const q36_tokens *message,
                                   char *err, size_t err_len) {
    q36_tokens sys = {0};
    agent_worker_build_system_tokens(w, &sys, w->thinking_enabled);
    if (q36_engine_is_nemochonk(w->engine)) agent_session_context(w, &sys);
    int ctx = w->cfg->gen.ctx_size;
    bool ok = message->len < ctx - sys.len - 4;
    q36_tokens_free(&sys);
    if (!ok) {
        w->input_rejected = true;
        snprintf(err, err_len,
            "user message is too large for --ctx %d; use a larger context or a smaller message", ctx);
    }
    return ok;
}

static bool agent_worker_append_user(agent_worker *w, const char *text,
                                     char *err, size_t err_len) {
    q36_tokens message = {0};
    q36_chat_append_message(w->engine, &message, "user", text);
    bool ok = agent_worker_user_fits(w, &message, err, err_len);
    int ctx = w->cfg->gen.ctx_size;
    if (ok && message.len >= ctx - w->transcript.len - 4) {
        ok = agent_worker_compact(w, "make room for incoming user message", err, err_len);
        if (ok && message.len >= ctx - w->transcript.len - 4) {
            snprintf(err, err_len, "user message does not fit after compaction; use a larger --ctx");
            w->input_rejected = true;
            ok = false;
        }
    }
    if (ok && !w->chatlog.fp && !chatlog_new(&w->chatlog)) {
        snprintf(err, err_len, "opening chat log: %s", strerror(errno));
        ok = false;
    }
    if (ok) {
        w->chatlog.turn++;
        chatlog_record(&w->chatlog, "user", text, strlen(text));
        if (ferror(w->chatlog.fp)) {
            snprintf(err, err_len, "writing chat log: %s", strerror(errno));
            ok = false;
        }
    }
    /* The model never saw the rejected input. Mark the gap once, without
     * forcing another compaction or retaining any of the rejected text. */
    if (ok && w->input_rejected && q36_engine_is_qwen4(w->engine)) {
        q36_tokens note = {0};
        q36_chat_append_message(w->engine, &note, "system",
            "The previous message did not fit in the context. No action was taken for that message. "
            "Use the tools defined above for local file and system work. "
            "To call a tool, emit a <tool_call> block with a <function=...> and its parameters.");
        if (!agent_worker_should_compact(w, note.len + message.len))
            agent_tokens_append_range(&w->transcript, &note, 0, note.len);
        q36_tokens_free(&note);
    }
    if (ok) {
        w->input_rejected = false;
        agent_tokens_append_range(&w->transcript, &message, 0, message.len);
    }
    q36_tokens_free(&message);
    return ok;
}

static bool agent_worker_compact_if_needed(agent_worker *w, const char *reason,
                                           char *err, size_t err_len) {
    if (!agent_worker_should_compact(w, 0)) return true;
    return agent_worker_compact(w, reason, err, err_len);
}

static bool agent_stream_generating_tool(const agent_stream_renderer *sr) {
    return sr && !sr->qwen_tool_ignored &&
           (sr->qwen_tool_active || sr->qwen_tool_start_len > 1 ||
            (sr->parser && sr->parser->native.in_body));
}

static bool agent_mtp_boundary_text(const char *text, size_t len) {
    return memchr(text, '<', len) || memchr(text, '>', len);
}

static bool agent_mtp_boundary(void *ud, int token) {
    q36_engine *engine = ud;
    if (q36_engine_is_nemochonk(engine)) return nano_mtp_boundary(ud,token);
    if (token == q36_token_eos(engine)) return true;
    size_t len = 0;
    char *text = q36_token_text(engine, token, &len);
    bool boundary = agent_mtp_boundary_text(text, len);
    free(text);
    return boundary;
}

static int agent_mtp_block_limit(const agent_config *cfg,
                                 const agent_stream_renderer *stream,
                                 bool in_think, int generated, int remaining,
                                 bool context_limited) {
    const agent_qwen_tool_parser *p = stream->parser;
    /* A partial tag or structural byte may change sampling or steering.
     * Edit-old shortening and thinking closure must inspect every frontier. */
    if (stream->pending_len || stream->qwen_tool_start_len ||
        p->state == AGENT_QWEN_TOOL_STRUCTURAL || p->param_close_prefix ||
        (cfg->edit_upto && p->state == AGENT_QWEN_TOOL_PARAM_VALUE &&
         p->current.name && !strcmp(p->current.name, "edit") &&
         p->param_name && !strcmp(p->param_name, "old")))
        return 1;
    int limit = remaining;
    if (in_think) {
        int to_close = cfg->gen.thinking_budget - generated;
        if (to_close <= 0) return 1;
        if (limit > to_close) limit = to_close;
        if (!context_limited && limit >= remaining) limit = remaining - 1;
    }
    return limit > 0 ? limit : 1;
}

static int worker_eval_generated_tokens(agent_worker *w, int token, int max_tokens,
                                        int *tokens, int cap,
                                        agent_stream_renderer *stream,
                                        char *err, size_t err_len) {
    /* Steering can change exact copies in tool arguments. Keep it for deciding
     * what to do, then decode the tool stanza without steering.
     * Restore even on failure so interrupts and the next turn keep /steer. */
    float attn = q36_session_directional_steering_attn(w->session);
    float ffn = q36_session_directional_steering_ffn(w->session);
    bool suspend = (attn != 0 || ffn != 0) && agent_stream_generating_tool(stream);
    if (suspend) q36_session_set_directional_steering(w->session, 0, 0);
    int n;
    if (max_tokens > 1 &&
        (w->cfg->gen.sampling.temperature <= 0.0f || w->cfg->gen.mtp_opportunistic) &&
        q36_engine_mtp_draft_tokens(w->engine) > 1 &&
        !getenv("Q36_MTP_SPEC_DISABLE")) {
        int start = q36_session_pos(w->session);
        n = q36_session_eval_speculative_argmax_with_boundary(w->session,
            token, max_tokens, q36_token_eos(w->engine), tokens, cap,
            agent_mtp_boundary, w->engine, err, err_len);
        if (n > 0) agent_trace(w, "MTP block start=%d tokens=%d", start, n);
    } else {
        n = q36_session_eval(w->session, token, err, err_len) == 0 ? 1 : -1;
        tokens[0] = token;
    }
    if (suspend) {
        q36_session_set_directional_steering(w->session, attn, ffn);
        if (n > 0) stream->unsteered_tool_tokens += n;
    }
    return n;
}

static void worker_emit_generated_token(agent_worker *w, int token,
                                        int *generated, double t0,
                                        agent_stream_renderer *stream) {
    q36_session_note_output(w->session, token);
    q36_tokens_push(&w->transcript, token);

    size_t text_len = 0;
    char *text = q36_token_text(w->engine, token, &text_len);
    agent_trace_token(w, token, text, text_len, *generated + 1);
    if (q36_engine_is_nemochonk(w->engine)) {
        free(text);
        native_tool_stream *native=&stream->parser->native;
        bool reasoning=native->chat.thinking;
        text=nano_tool_piece(native,w->engine,token,stream->renderer->format_thinking,&text_len);
        agent_stream_native_text(stream,text,text_len,reasoning && native->chat.thinking);
    } else if (q36_engine_is_muse(w->engine)) {
        native_tool_stream *native=&stream->parser->native;
        bool reasoning=native->chat.body && native->chat.thinking;
        free(text);
        text=muse_tool_piece(native,w->engine,token,stream->renderer->format_thinking,&text_len);
        agent_stream_native_text(stream,text,text_len,reasoning && native->chat.thinking);
    } else if (q36_engine_is_inkling(w->engine)) {
        native_tool_stream *native = &stream->parser->native;
        bool was_thinking = native->chat.thinking;
        free(text);
        text = inkling_tool_piece(native, w->engine, token,
                                  stream->renderer->format_thinking, &text_len);
        if (native->in_body && !stream->native_preview_active &&
            !stream->in_think && !stream->qwen_tool_active &&
            stream->parser->state == AGENT_QWEN_TOOL_SEARCH &&
            native->header.len && !strpbrk(native->header.ptr, "<>= \t\r\n"))
            agent_inkling_preview_start(stream, native->header.ptr);
        if (stream->native_preview_active) {
            if (native->in_body) agent_inkling_preview_feed(stream, &native->body);
            else agent_inkling_preview_finish(stream, text, text_len);
        } else {
            bool reasoning = was_thinking && native->chat.thinking &&
                token != q36_token_think_start(w->engine);
            agent_stream_native_text(stream, text, text_len, reasoning);
        }
    } else {
        agent_stream_text(stream, text, text_len, false);
    }
    q36_loop_note(&stream->loop, w->engine, token, &stream->parser->native.chat);
    free(text);
    (*generated)++;

    double dt = now_sec() - t0;
    pthread_mutex_lock(&w->mu);
    w->status.generated = *generated;
    w->status.gen_tps = dt > 0.0 ? (double)*generated / dt : 0.0;
    agent_wake_locked(w);
    pthread_mutex_unlock(&w->mu);
}

static int worker_accept_generated_tokens(agent_worker *w, const q36_tokens *tokens,
                                           int *generated, double t0,
                                           agent_stream_renderer *stream,
                                           char *err, size_t err_len) {
    for (int i = 0; i < tokens->len; i++) {
        int accepted;
        if (worker_eval_generated_tokens(w, tokens->v[i], 1, &accepted, 1,
                                         stream, err, err_len) != 1) return 1;
        worker_emit_generated_token(w, accepted, generated, t0, stream);
    }
    return 0;
}

static int worker_force_generated_text(agent_worker *w,
                                       const char *text,
                                       int max_tokens,
                                       int *generated,
                                       double t0,
                                       agent_stream_renderer *stream,
                                       char *err,
                                       size_t err_len) {
    q36_tokens tokens = {0};
    q36_tokenize_text(w->engine, text, &tokens);
    if (tokens.len > max_tokens - *generated) {
        snprintf(err, err_len, "not enough generation room to force %s", text);
        q36_tokens_free(&tokens);
        return 1;
    }
    int rc = worker_accept_generated_tokens(w, &tokens, generated, t0, stream, err, err_len);
    q36_tokens_free(&tokens);
    return rc;
}

static bool agent_stream_can_escape_loop(const agent_stream_renderer *sr) {
    return sr->loop.thinking && (sr->in_think || sr->parser->native.chat.thinking) &&
           !sr->pending_len && !sr->renderer->utf8_pending_len &&
           !sr->qwen_tool_start_len && !sr->qwen_tool_active && !sr->native_preview_active &&
           sr->parser->state == AGENT_QWEN_TOOL_SEARCH &&
           !sr->parser->native.in_header && !sr->parser->native.in_body;
}

/* Insert a complete correction, including the native control token. Each
 * token must advance the KV, transcript, sampler and renderer together. */
static int worker_break_thinking_loop(agent_worker *w, agent_stream_renderer *stream,
                                      int max_tokens, int *generated, double t0,
                                      char *err, size_t err_len) {
    if (stream->loop.count < Q36_LOOP_MIN_TOKENS || stream->loop.count < stream->loop.next_check ||
        !agent_stream_can_escape_loop(stream)) return 0;
    pthread_mutex_lock(&w->mu);
    bool enabled = w->cfg->loop_escaping;
    pthread_mutex_unlock(&w->mu);
    if (!enabled) return 0;

    int close;
    int period = q36_session_loop_period(w->session, &stream->loop, &close);
    if (!period) return 0;
    q36_tokens forced = {0};
    q36_tokenize_text(w->engine,
        "\n\nWait, I'm stuck in a loop and I need to stop repeating myself immediately.", &forced);
    q36_tokens_push(&forced, close);
    /* Leave at least one sampled token after the closing marker. */
    if (forced.len >= max_tokens - *generated) {
        q36_tokens_free(&forced);
        return 0;
    }
    agent_trace(w, "thinking loop period=%d position=%d injecting=%d",
                period, w->transcript.len, forced.len);
    int rc = worker_accept_generated_tokens(w, &forced, generated, t0, stream, err, err_len);
    q36_tokens_free(&forced);
    return rc ? -1 : 1;
}

/* ============================================================================
 * Model Worker Thread
 * ============================================================================
 */

/* Qwen tool structure is a machine-readable grammar, so once the model has clearly
 * started a tool stanza we decode grammar bytes greedily.  Parameter values are
 * different: they can be shell commands, code, file contents, or edit bodies,
 * and should keep the configured sampling behavior.  The only exception is a
 * parameter closing tag once it is clearly Qwen tool syntax, not ordinary text such
 * as HTML/XML/code containing "</".
 *
 * This helper is intentionally derived only from the current streaming parser
 * state.  The state object is local to one assistant round, so malformed output,
 * EOS, Ctrl+C, or the next turn cannot accidentally leave sampling greedy. */
static bool agent_stream_wants_greedy_sampling(const agent_stream_renderer *sr) {
    if (!sr || !sr->parser) return false;
    if (sr->parser->state == AGENT_QWEN_TOOL_ERROR ||
        sr->parser->state == AGENT_QWEN_TOOL_DONE)
        return false;

    /* A possible opening marker is being held back by the start detector.  A
     * single '<' is too common in prose/code to justify forcing argmax; after
     * the second byte, the buffered prefix still matching here is specifically
     * Qwen tool-shaped ("<tool_call..."). */
    if (sr->qwen_tool_start_len > 1) return true;
    if (!sr->qwen_tool_active) return false;

    if (sr->parser->state == AGENT_QWEN_TOOL_STRUCTURAL)
        return true;
    if (sr->parser->state != AGENT_QWEN_TOOL_PARAM_VALUE)
        return false;

    return sr->parser->param_close_prefix;
}

static bool agent_stream_compaction_needs_lookahead(const agent_stream_renderer *sr) {
    return !sr->qwen_tool_active && sr->parser->state == AGENT_QWEN_TOOL_SEARCH &&
           (sr->pending_len || sr->qwen_tool_start_len || sr->parser->native.in_header);
}

static int worker_sample_with_mode(agent_worker *w, const agent_config *cfg,
                                   bool greedy, int excluded_token, uint64_t *rng) {
    if (greedy) return q36_session_argmax_excluding(w->session, excluded_token);
    const q36_sampling_options *o = &cfg->gen.sampling;
    return q36_session_sample_excluding(w->session, excluded_token, o->temperature,
                                        o->top_k, o->top_p, o->min_p, rng);
}

static void worker_set_greedy_sampling(agent_worker *w, bool greedy) {
    pthread_mutex_lock(&w->mu);
    if (w->status.greedy_sampling != greedy) {
        w->status.greedy_sampling = greedy;
        agent_wake_locked(w);
    }
    pthread_mutex_unlock(&w->mu);
}

/* Run one user turn until the assistant stops or returns a tool call.  Tool
 * results are appended to the transcript and the loop continues, which gives
 * the model-native Qwen tool iteration without a client/server protocol. */
static int worker_run_turn(agent_worker *w, const char *user_text) {
    agent_config *cfg = w->cfg;
    pthread_mutex_lock(&w->mu);
    w->status.error[0] = '\0';
    agent_wake_locked(w);
    pthread_mutex_unlock(&w->mu);

    char compact_err[160] = {0};
    bool next_thinking = w->thinking_enabled;
    char *user_content = agent_chat_control_text(user_text, &next_thinking);
    const char *effort_note = NULL;
    if (q36_engine_is_qwen38(w->engine) && next_thinking) {
        q36_think_mode mode = enabled_think_mode(cfg);
        effort_note = q36_qwen38_effort_instruction(mode);
        if (mode == Q36_THINK_MEDIUM)
            effort_note = "Reasoning effort is set to medium. Use your normal reasoning depth for this turn.";
    }
    q36_tokens incoming = {0};
    if (effort_note)
        q36_chat_append_message(w->engine, &incoming, "system", effort_note);
    q36_chat_append_message(w->engine, &incoming, "user", user_content);
    bool fits = agent_worker_user_fits(w, &incoming, compact_err, sizeof(compact_err));
    q36_tokens_free(&incoming);
    if (!fits) {
        free(user_content);
        agent_set_error(w, compact_err);
        return 1;
    }
    if (w->refresh_tools) agent_worker_refresh_tools(w);
    if (!agent_worker_compact_if_needed(w, "soft limit before user turn",
                                        compact_err, sizeof(compact_err)))
    {
        free(user_content);
        if (agent_err_is_interrupted(compact_err)) {
            worker_clear_interrupt(w);
            agent_set_status(w, AGENT_WORKER_IDLE);
            return 0;
        }
        agent_set_error(w, compact_err[0] ? compact_err : "context compaction failed");
        return 1;
    }
    if (w->chatlog_needs_prompt) {
        q36_chat_append_message(w->engine, &w->transcript, "system", AGENT_CHATLOG_INSTRUCTION);
        w->chatlog_needs_prompt = false;
    }
    agent_worker_maybe_append_datetime_context(w);
    agent_worker_append_hints_context(w);
    w->thinking_enabled = next_thinking;
    if (effort_note) {
        q36_chat_append_message(w->engine, &w->transcript, "system", effort_note);
        agent_trace_text(w, "reasoning-effort", effort_note, strlen(effort_note));
    }
    agent_trace_text(w, "user", user_content, strlen(user_content));
    if (!agent_worker_append_user(w, user_content, compact_err, sizeof(compact_err))) {
        free(user_content);
        if (agent_err_is_interrupted(compact_err)) {
            worker_clear_interrupt(w);
            agent_set_status(w, AGENT_WORKER_IDLE);
            return 0;
        }
        agent_set_error(w, compact_err);
        return 1;
    }
    if (!w->session_title) {
        w->session_title = agent_session_title_from_prompt(user_content, 0);
        if (!w->session_created_at) w->session_created_at = (uint64_t)time(NULL);
        agent_session_identity_sha(w->session_title, w->session_created_at,
                                   w->session_sha);
    }
    free(w->loop_task);
    w->loop_task = user_content;

    uint64_t rng = cfg->gen.seed ? cfg->gen.seed :
        ((uint64_t)time(NULL) ^ ((uint64_t)getpid() << 32) ^ (uint64_t)clock());
    pthread_mutex_lock(&w->mu);
    w->user_activity = true;
    w->session_dirty = true;
    agent_wake_locked(w);
    pthread_mutex_unlock(&w->mu);

    /* A user turn may contain any number of assistant/tool/assistant rounds.
     * Coding agents naturally perform long read/edit/test loops, so there is
     * deliberately no artificial "too many tool calls" ceiling here: context
     * pressure, compaction, user Ctrl+C, and the model's final answer are the
     * real stopping conditions.  The transcript is the single source of truth:
     * after a Qwen tool stanza completes we terminate that assistant message, append
     * the tool result as a tool message, then ask the model to continue. */
    int consecutive_failures = 0;
    int carried_generation = 0;
    bool inkling = q36_engine_is_inkling(w->engine);
    bool nano = q36_engine_is_nemochonk(w->engine);
    int excluded_token = -1;
    agent_tool_step recent_tools[6] = {0};
    bool warned_tool_loop = false;
    bool resume_assistant = false, resume_in_think = false;
    int resume_start = 0;
    for (int tool_round = 0; ; tool_round++) {
        if (!resume_assistant &&
            !agent_worker_compact_if_needed(w, "soft limit before generation",
                                            compact_err, sizeof(compact_err)))
        {
            if (agent_err_is_interrupted(compact_err)) {
                worker_clear_interrupt(w);
                agent_set_status(w, AGENT_WORKER_IDLE);
                return 0;
            }
            agent_set_error(w, compact_err[0] ? compact_err : "context compaction failed");
            return 1;
        }
        if (!resume_assistant) {
            excluded_token = -1;
            agent_worker_append_hints_context(w);
        }
        q36_think_mode think_mode = agent_worker_think_mode(w);
        int assistant_start = resume_assistant ? resume_start : w->transcript.len;
        if (!resume_assistant) {
            q36_apply_sampling_defaults(w->engine, think_mode, &cfg->gen.sampling);
            q36_session_begin_sampling(w->session, cfg->gen.sampling.presence_penalty);
            int shift = q36_chat_append_assistant_prefix(w->engine, &w->transcript, think_mode);
            assistant_start += shift;
            for (size_t i = 0; i < w->image_count; i++)
                w->images[i].token_start += shift;
        }

        const q36_tokens *prompt_for_sync = &w->transcript;
        int cached = agent_session_cached_tokens(w, &w->transcript);

        char err[160] = "";
        pthread_mutex_lock(&w->mu);
        const q36_loop_request loop_request = {
            .requested = cfg->loop_passes, .switch_max = cfg->loop_switch_max,
            .thinking = q36_think_mode_enabled(think_mode), .new_message = tool_round == 0,
            .task = w->image_count ? NULL : w->loop_task,
        };
        pthread_mutex_unlock(&w->mu);
        const q36_loop_host loop_host = {.sync = agent_loop_sync, .ud = w};
        q36_loop_choice loop;
        q36_session_set_cancel(w->session, worker_cancel_session_cb, w);
        int sync_rc = q36_session_start_loop(w->session, &loop_host, &loop_request, cached, &loop, err, sizeof(err));
        q36_session_set_cancel(w->session, NULL, NULL);
        if (loop.switched) cached = 0;

        int suffix = prompt_for_sync->len - cached;
        agent_trace(w, "prefill tool_round=%d transcript=%d prompt=%d cached=%d suffix=%d think=%s",
                    tool_round, w->transcript.len, prompt_for_sync->len,
                    cached, suffix, q36_think_mode_name(think_mode));
        agent_trace_tokens(w, "prefill_suffix", prompt_for_sync, cached);

        worker_begin_prefill(w, AGENT_WORKER_PREFILL, cached, prompt_for_sync->len);

        q36_session_set_progress(w->session, worker_progress_cb, w);
        q36_session_set_display_progress(w->session, worker_progress_cb, w);
        q36_session_set_cancel(w->session, worker_cancel_session_cb, w);
        if (!sync_rc) sync_rc = agent_session_sync(w, prompt_for_sync, w->images, w->image_count,
                                                  true, err, sizeof(err));
        if (!sync_rc) sync_rc = q36_session_finish_loop(w->session, &loop_host, &loop_request,
                                                       prompt_for_sync, &loop, err, sizeof(err));
        if (loop.reason) agent_trace(w, "loop passes=%d reason=\"%s\" score=%.2f assess=%.3fs",
                                     loop.passes, loop.reason, loop.score, loop.seconds);
        q36_session_set_cancel(w->session, NULL, NULL);
        q36_session_set_progress(w->session, NULL, NULL);
        q36_session_set_display_progress(w->session, NULL, NULL);
        if (sync_rc == Q36_SESSION_SYNC_INTERRUPTED) {
            agent_publish_system_status(
                w, "Model reading interrupted; the model may only be aware of the prefix processed so far.");
            q36_tokens_push(&w->transcript, q36_token_eos(w->engine));
            worker_clear_interrupt(w);
            agent_set_status(w, AGENT_WORKER_IDLE);
            return 0;
        }
        if (sync_rc != 0) {
            agent_set_error(w, err);
            return 1;
        }

        int max_tokens = cfg->gen.n_predict - carried_generation;
        agent_trace(w, "prefill sync done tool_round=%d pos=%d", tool_round,
                    q36_session_pos(w->session));
        int room = q36_session_ctx(w->session) - q36_session_pos(w->session);
        int generation_room = room - agent_compact_reserve_tokens(w);
        bool context_limited = generation_room < max_tokens;
        if (context_limited) max_tokens = generation_room;
        if (max_tokens <= 0 && cfg->gen.n_predict > 0) {
            agent_set_error(w, "context has no generation room after compaction; use a larger --ctx");
            return 1;
        }

        bool use_color = isatty(STDOUT_FILENO) != 0;
        bool in_think = resume_assistant ? resume_in_think : !nano && q36_session_in_think(w->session);
        resume_assistant = false;
        agent_token_renderer renderer = {
            .engine = w->engine,
            .worker = w,
            .chatlog = &w->chatlog,
            .format_thinking = q36_think_mode_enabled(think_mode),
            .format_markdown = use_color,
            .in_think = in_think,
            .use_color = use_color,
            .last_output_newline = true,
        };
        agent_qwen_tool_parser qwen_tool = {.state = AGENT_QWEN_TOOL_SEARCH};
        if (inkling || nano || q36_engine_is_muse(w->engine))
            qwen_tool.native.chat.thinking = in_think;
        agent_stream_renderer stream = {
            .renderer = &renderer,
            .parser = &qwen_tool,
            .loop.thinking = in_think,
            .in_think = in_think,
        };
        agent_edit_upto_forcer upto_forcer = {0};
        bool got_tool = false;
        bool malformed_tool = false;
        bool early_tool_error = false;
        bool model_stopped = false;
        bool resumed_call = false;
        int compaction_lookahead = 0;
        int generated = 0;
        double t0 = now_sec();

        pthread_mutex_lock(&w->mu);
        w->status.state = AGENT_WORKER_GENERATING;
        w->status.prefill_tps = 0.0;
        w->status.greedy_sampling = false;
        agent_wake_locked(w);
        pthread_mutex_unlock(&w->mu);

        bool status_greedy_sampling = false;
        int think_close_id = q36_token_think_end(w->engine);
        int think_close_start = cfg->gen.thinking_budget;
        while (generated < max_tokens && !worker_should_interrupt(w)) {
            worker_apply_pending_power(w);
            /* A speculative batch is already in the KV before its first
             * token is rendered. Intervene only at a synchronized frontier. */
            int escaped = worker_break_thinking_loop(w, &stream, max_tokens, &generated,
                                                     t0, err, sizeof(err));
            if (escaped < 0) {
                agent_qwen_tool_parser_free(&qwen_tool);
                agent_set_error(w, err);
                return 1;
            }
            if (escaped) continue;
            bool greedy_sampling = agent_stream_wants_greedy_sampling(&stream);
            if (greedy_sampling != status_greedy_sampling) {
                worker_set_greedy_sampling(w, greedy_sampling);
                status_greedy_sampling = greedy_sampling;
            }
            int close_rank = 0;
            int close_rank_limit = 0;
            bool in_think = think_close_id >= 0 && stream.loop.thinking;
            if (in_think) {
                close_rank_limit = agent_think_close_rank_limit(carried_generation + generated,
                                                                think_close_start);
                if (close_rank_limit > 0 && carried_generation + generated == think_close_start)
                    agent_trace(w, "thinking closure ranking starts at token=%d",
                                think_close_start);
                if (close_rank_limit > 0)
                    close_rank = q36_session_token_rank(
                        w->session, think_close_id, close_rank_limit);
            }
            bool hard_close = in_think && !context_limited && generated + 1 >= max_tokens;
            bool close_thinking = close_rank > 0 || hard_close;
            if (inkling && close_thinking) excluded_token = q36_token_think_start(w->engine);
            int framing = stream.qwen_tool_active && !stream.qwen_tool_ignored &&
                qwen_tool.state == AGENT_QWEN_TOOL_STRUCTURAL ?
                q36_qwen4_function_token(w->engine, qwen_tool.raw, qwen_tool.raw_len) : -1;
            int token = close_thinking ? think_close_id : framing >= 0 ? framing :
                worker_sample_with_mode(w, cfg, greedy_sampling, excluded_token, &rng);
            if (close_rank > 0)
                agent_trace(w,
                    "closing thinking at token=%d rank=%d accepted_rank=%d",
                    generated, close_rank, close_rank_limit);
            else if (hard_close)
                agent_trace(w, "closing thinking at hard token budget=%d",
                            max_tokens);
            token = q36_session_eos_to_think_close(w->session, token);
            if (token == q36_token_eos(w->engine)) {
                model_stopped = true;
                break;
            }

            size_t text_len = 0;
            char *text = q36_token_text(w->engine, token, &text_len);
            if (stream.qwen_tool_active && !stream.qwen_tool_ignored &&
                agent_qwen_missing_function_end(&qwen_tool, text, text_len) &&
                q36_engine_is_qwen4(w->engine)) {
                q36_tokens end = {0};
                q36_tokenize_text(w->engine, "</function>\n", &end);
                /* Reserve the last slot for the sampled tool terminator. */
                int rc = 0;
                if (end.len < max_tokens-generated)
                    rc = worker_accept_generated_tokens(w, &end, &generated, t0, &stream, err, sizeof(err));
                q36_tokens_free(&end);
                if (rc) {
                    free(text);
                    agent_qwen_tool_parser_free(&qwen_tool);
                    agent_set_error(w, err);
                    return 1;
                }
            }
            if (cfg->edit_upto &&
                agent_edit_upto_forcer_should_replace(&upto_forcer, &qwen_tool,
                                                       text, text_len))
            {
                agent_trace(w, "edit old auto-upto replaced token=%d text=%.*s",
                            token, (int)(text_len > 80 ? 80 : text_len), text);
                free(text);
                if (worker_force_generated_text(w, "[upto]\n", max_tokens,
                                                &generated, t0, &stream,
                                                err, sizeof(err)) != 0) {
                    agent_qwen_tool_parser_free(&qwen_tool);
                    agent_set_error(w, err);
                    return 1;
                }
            } else {
                free(text);
                int tokens[17];
                int limit = excluded_token >= 0 ? 1 : agent_mtp_block_limit(cfg, &stream, in_think,
                    carried_generation + generated, max_tokens - generated,
                    context_limited);
                int n = worker_eval_generated_tokens(w, token, limit,
                    tokens, (int)(sizeof(tokens) / sizeof(tokens[0])),
                    &stream, err, sizeof(err));
                if (n <= 0) {
                    agent_qwen_tool_parser_free(&qwen_tool);
                    agent_set_error(w, err);
                    return 1;
                }
                for (int i = 0; i < n; i++)
                    worker_emit_generated_token(w, tokens[i], &generated, t0, &stream);
            }

            greedy_sampling = agent_stream_wants_greedy_sampling(&stream);
            if (greedy_sampling != status_greedy_sampling) {
                worker_set_greedy_sampling(w, greedy_sampling);
                status_greedy_sampling = greedy_sampling;
            }

            if (qwen_tool.state == AGENT_QWEN_TOOL_DONE) {
                got_tool = true;
                break;
            }
            if (stream.tool_preflight_error) {
                early_tool_error = true;
                break;
            }
            if (qwen_tool.state == AGENT_QWEN_TOOL_ERROR) {
                malformed_tool = true;
                break;
            }
            if (stream.qwen_tool_in_think) {
                malformed_tool = true;
                break;
            }
            /* Keep parser, renderer, RNG and sampling penalties alive across
             * one rebuild. Reclaimed context never extends --tokens. */
            if (context_limited && generated == max_tokens && !resumed_call &&
                (stream.qwen_tool_active || qwen_tool.native.in_body) &&
                !worker_should_interrupt(w)) {
                int before = w->transcript.len;
                double start = now_sec();
                if (!agent_worker_compact_transcript(w, "make room for an unfinished tool call",
                                                     &assistant_start, true, err, sizeof(err))) {
                    const char *event = "[Tool call interrupted before execution.]";
                    w->transcript.len = assistant_start;
                    q36_session_invalidate(w->session);
                    q36_chat_append_message(w->engine, &w->transcript, "assistant", event);
                    chatlog_record(&w->chatlog, "event", event, strlen(event));
                    agent_stream_text(&stream, NULL, 0, true);
                    renderer_finish(&renderer);
                    agent_qwen_tool_parser_free(&qwen_tool);
                    worker_set_greedy_sampling(w, false);
                    if (agent_err_is_interrupted(err)) {
                        worker_clear_interrupt(w);
                        agent_set_status(w, AGENT_WORKER_IDLE);
                        return 0;
                    }
                    agent_set_error(w, err);
                    return 1;
                }
                int gained = before - w->transcript.len;
                if (gained > 0) {
                    resumed_call = true;
                    t0 += now_sec() - start;
                    int limit = cfg->gen.n_predict - carried_generation;
                    max_tokens += gained;
                    context_limited = max_tokens < limit;
                    if (!context_limited) max_tokens = limit;
                    agent_set_status(w, AGENT_WORKER_GENERATING);
                    worker_set_greedy_sampling(w, status_greedy_sampling);
                    agent_trace(w, "resumed tool call after %d tokens, freed %d", generated, gained);
                }
            }
            if (context_limited && generated == max_tokens &&
                compaction_lookahead < 32 && agent_stream_compaction_needs_lookahead(&stream)) {
                max_tokens++;
                compaction_lookahead++;
                if (max_tokens == cfg->gen.n_predict - carried_generation)
                    context_limited = false;
            }
        }

        agent_trace(w, "generation finished tool_round=%d generated=%d carried=%d context_limited=%d unsteered_tool_tokens=%d",
                    tool_round, generated, carried_generation, context_limited,
                    stream.unsteered_tool_tokens);
        bool interrupted = worker_should_interrupt(w);
        const bool partial_native_tool = qwen_tool.native.in_body ||
            (qwen_tool.native.in_header && qwen_tool.native.header.len);
        const bool partial_tool = partial_native_tool ||
                                  stream.qwen_tool_active || stream.qwen_tool_start_len > 0 ||
                                  qwen_tool.state != AGENT_QWEN_TOOL_SEARCH;
        bool compact = context_limited && generated == max_tokens && !model_stopped &&
                       !got_tool && !malformed_tool && !early_tool_error && !interrupted;
        agent_stream_text(&stream, NULL, 0, true);
        if (compact && !partial_tool && (cfg->non_interactive || !use_color))
            renderer_flush(&renderer);
        else renderer_finish(&renderer);
        worker_set_greedy_sampling(w, false);
        if (fflush(w->chatlog.fp) || ferror(w->chatlog.fp)) {
            agent_qwen_tool_parser_free(&qwen_tool);
            agent_set_error(w, "failed to flush conversation log");
            return 1;
        }
        if (interrupted) {
            chatlog_record(&w->chatlog, "event", "Interrupted", strlen("Interrupted"));
            q36_tokens_push(&w->transcript, q36_token_eos(w->engine));
            agent_qwen_tool_parser_free(&qwen_tool);
            agent_publish_system_status(w, "Stopped by user");
            worker_clear_interrupt(w);
            agent_set_status(w, AGENT_WORKER_IDLE);
            return 0;
        }
        if (compact) {
            carried_generation += generated;
            if (partial_tool) {
                const char *event = "Tool call interrupted before execution. Retrying after compaction.";
                chatlog_record(&w->chatlog, "event", event, strlen(event));
                /* No tool from this unfinished round has run. Remove the
                 * partial arguments before asking the model to retry. */
                w->transcript.len = assistant_start;
                q36_session_invalidate(w->session);
            }
            bool continued_think = nano ? qwen_tool.native.chat.thinking : stream.in_think;
            agent_qwen_tool_parser_free(&qwen_tool);
            agent_trace(w, "generation context boundary: generated=%d partial_tool=%d",
                        generated, partial_tool);
            int open_assistant = assistant_start;
            if (!agent_worker_compact_transcript(w, "generation reached compaction reserve",
                                       partial_tool ? NULL : &open_assistant, false,
                                       compact_err, sizeof(compact_err))) {
                if (agent_err_is_interrupted(compact_err)) {
                    worker_clear_interrupt(w);
                    agent_set_status(w, AGENT_WORKER_IDLE);
                    return 0;
                }
                agent_set_error(w, compact_err);
                return 1;
            }
            if (partial_tool) {
                q36_chat_append_message(w->engine, &w->transcript, "user",
                "The last tool call was interrupted by context compaction and was NOT executed. "
                "Continue the user's task, respecting its constraints. If a tool is needed, "
                "retry with smaller arguments or smaller edits.\n");
            } else {
                resume_assistant = true;
                resume_start = open_assistant;
                resume_in_think = continued_think;
            }
            continue;
        }
        if (!chatlog_finish_line(&w->chatlog)) {
            agent_qwen_tool_parser_free(&qwen_tool);
            agent_set_error(w, "failed to finish conversation log entry");
            return 1;
        }
        if (stream.qwen_tool_in_think) {
            got_tool = false;
            malformed_tool = true;
            early_tool_error = false;
            snprintf(qwen_tool.error, sizeof(qwen_tool.error),
                     "tool calling is not allowed inside <think></think>");
        } else if (!malformed_tool && qwen_tool.state == AGENT_QWEN_TOOL_ERROR) {
            malformed_tool = true;
        } else if (!got_tool && partial_native_tool) {
            malformed_tool = true;
            snprintf(qwen_tool.error, sizeof(qwen_tool.error),
                     "incomplete native tool call");
        } else if (!got_tool && !malformed_tool && !early_tool_error &&
                   !interrupted &&
                   (qwen_tool.state == AGENT_QWEN_TOOL_STRUCTURAL ||
                    qwen_tool.state == AGENT_QWEN_TOOL_PARAM_VALUE))
        {
            malformed_tool = true;
            snprintf(qwen_tool.error, sizeof(qwen_tool.error),
                     "incomplete Qwen tool call");
        }

        q36_tokens_push(&w->transcript, q36_token_eos(w->engine));

        if (!got_tool && !malformed_tool && !early_tool_error) {
            agent_qwen_tool_parser_free(&qwen_tool);
            agent_set_status(w, AGENT_WORKER_IDLE);
            return 0;
        }

        agent_tool_observation observation;
        agent_tool_observation_init(&observation);
        agent_tool_step step = {0};
        pthread_mutex_lock(&w->mu);
        bool escape = cfg->loop_escaping;
        pthread_mutex_unlock(&w->mu);
        if (!escape) {
            memset(recent_tools, 0, sizeof(recent_tools));
            warned_tool_loop = false;
        }
        if (escape && got_tool && !early_tool_error && qwen_tool.calls.len == 1 &&
            !carried_generation && assistant_start < w->transcript.len) {
            agent_tool_step_key(&step, &qwen_tool.calls.v[0]);
            q36_kvstore_sha1_bytes_hex(w->transcript.v + assistant_start,
                (size_t)(w->transcript.len - assistant_start) * sizeof(int), step.reply);
        }
        bool tool_loop = agent_tool_loop(recent_tools, &step);
        bool stop_tool_loop = tool_loop && warned_tool_loop;
        if (tool_loop || early_tool_error || malformed_tool) {
            const char *event = tool_loop ? "Repeated tool call skipped" :
                early_tool_error ? "Edit rejected before execution" : "Malformed tool call skipped";
            chatlog_record(&w->chatlog, "event", event, strlen(event));
        }
        if (tool_loop) {
            observation.name = qwen_tool.calls.v[0].name;
            agent_tool_observation_puts(&observation,agent_tool_loop_warning);
            agent_trace(w, "skipped repeated tool call name=%s", observation.name);
            warned_tool_loop = true;
        } else if (early_tool_error) {
            agent_tool_observation_puts(&observation, "Tool error: ");
            agent_tool_observation_puts(
                &observation, stream.tool_preflight_error_msg[0] ?
                stream.tool_preflight_error_msg :
                "edit old selector failed before new was generated");
            agent_tool_observation_puts(&observation, "\n");
        } else if (malformed_tool) {
            bool muse = q36_engine_is_muse(w->engine);
            agent_tool_observation_puts(
                &observation, nano ? "Tool error: invalid NemoChonk tool call: " :
                              muse ? "Tool error: invalid Muse tool call: " :
                              inkling ? "Tool error: invalid Inkling tool call: " :
                                        "Tool error: invalid Qwen tool call: ");
            agent_tool_observation_puts(
                &observation, qwen_tool.error[0] ? qwen_tool.error : "parse error");
            agent_tool_observation_puts(&observation, "\n");
            if (stream.qwen_tool_in_think)
                agent_tool_observation_puts(&observation,
                    "Close thinking with </think> before retrying the tool call.\n");
            if (!inkling && !muse && !nano) agent_tool_observation_puts(
                &observation, agent_qwen_tool_syntax_reminder);
        } else {
            agent_tool_observation_free(&observation);
            observation = agent_execute_tool_observation(w, &qwen_tool.calls);
        }
        agent_buf observed_text = {0};
        for (size_t i = 0; i < observation.part_count; i++)
            agent_buf_puts(&observed_text, observation.parts[i].text ? observation.parts[i].text : "");
        if (!tool_loop) {
            if (step.call[0] && !observation.image_count)
                agent_tool_step_result(&step, observed_text.ptr ? observed_text.ptr : "");
            agent_tool_record(recent_tools,&step);
            warned_tool_loop = false;
        }
        char *warning = agent_tool_response_add_warning(agent_buf_take(&observed_text),
                                                       &consecutive_failures);
        if (consecutive_failures > 0) {
            const char *start = strstr(warning, "\n\n⚠️ SYSTEM WARNING:");
            if (start) agent_tool_observation_puts(&observation, start);
        }
        free(warning);
        int projected_tokens = 0;
        int result_reserve = AGENT_TOOL_RESULT_RESERVE_TOKENS;
        char append_err[160] = {0};
        int fits = agent_tool_observation_fits(w, &observation, result_reserve,
                                               &projected_tokens, append_err, sizeof(append_err));
        if (fits < 0) goto observation_error;
        if (!fits)
        {
            if (!agent_worker_compact(w, "tool result would exceed context",
                                      compact_err, sizeof(compact_err)))
            {
                agent_tool_observation_free(&observation);
                agent_qwen_tool_parser_free(&qwen_tool);
                if (agent_err_is_interrupted(compact_err)) {
                    worker_clear_interrupt(w);
                    agent_set_status(w, AGENT_WORKER_IDLE);
                    return 0;
                }
                agent_set_error(w, compact_err[0] ? compact_err : "context compaction failed");
                return 1;
            }
            fits = agent_tool_observation_fits(w, &observation, result_reserve,
                                                &projected_tokens, append_err, sizeof(append_err));
            if (fits < 0) goto observation_error;
            if (!fits)
            {
                agent_tool_observation_free(&observation);
                agent_tool_observation_init(&observation);
                char msg[256];
                snprintf(msg, sizeof(msg),
                         "Tool error: tool result still does not fit after context compaction "
                         "(projected_prompt=%d tokens, ctx=%d, reserve=%d). "
                         "Retry with a smaller read/search/bash output.\n",
                         projected_tokens, w->cfg->gen.ctx_size,
                         result_reserve);
                agent_tool_observation_puts(&observation, msg);
                fits = agent_tool_observation_fits(w, &observation, 16, NULL,
                                                   append_err, sizeof(append_err));
                if (fits < 0) goto observation_error;
                if (!fits) {
                    agent_tool_observation_free(&observation);
                    agent_qwen_tool_parser_free(&qwen_tool);
                    agent_set_error(w, "context full after compaction");
                    return 1;
                }
            }
        }
        if (!agent_tool_observation_commit(w, &observation,
                                           append_err, sizeof(append_err)))
            goto observation_error;
        agent_tool_observation_free(&observation);
        agent_qwen_tool_parser_free(&qwen_tool);
        carried_generation = 0;
        char *queued_user = worker_request_queued_user_drain(w);
        if (queued_user && queued_user[0]) {
            char *content = agent_chat_control_text(queued_user,
                                                    &w->thinking_enabled);
            agent_trace_text(w, "queued_user", content, strlen(content));
            if (!agent_worker_append_user(w, content, compact_err, sizeof(compact_err))) {
                free(content);
                free(queued_user);
                if (agent_err_is_interrupted(compact_err)) {
                    worker_clear_interrupt(w);
                    agent_set_status(w, AGENT_WORKER_IDLE);
                    return 0;
                }
                agent_set_error(w, compact_err);
                return 1;
            }
            free(content);
            consecutive_failures = 0;
            memset(recent_tools, 0, sizeof(recent_tools));
            warned_tool_loop = false;
            stop_tool_loop = false;
            pthread_mutex_lock(&w->mu);
            w->user_activity = true;
            w->session_dirty = true;
            agent_wake_locked(w);
            pthread_mutex_unlock(&w->mu);
        }
        free(queued_user);
        if (stop_tool_loop) {
            agent_publish_system_status(w, "Stopped after repeated tool calls returned unchanged results");
            agent_set_status(w, AGENT_WORKER_IDLE);
            return 0;
        }
        continue;
observation_error:
        agent_tool_observation_free(&observation);
        agent_qwen_tool_parser_free(&qwen_tool);
        agent_set_error(w, append_err[0] ? append_err : "unable to append tool observation");
        return 1;
    }
}

static void worker_request_save(agent_worker *w) {
    pthread_mutex_lock(&w->mu);
    w->save_requested = true;
    pthread_cond_signal(&w->cond);
    agent_wake_locked(w);
    pthread_mutex_unlock(&w->mu);
}

static void worker_request_compact(agent_worker *w) {
    pthread_mutex_lock(&w->mu);
    w->compact_requested = true;
    pthread_cond_signal(&w->cond);
    agent_wake_locked(w);
    pthread_mutex_unlock(&w->mu);
}

static void worker_request_power(agent_worker *w, int power) {
    pthread_mutex_lock(&w->mu);
    w->requested_power = power;
    w->power_requested = true;
    w->status.power_percent = power;
    pthread_cond_signal(&w->cond);
    agent_wake_locked(w);
    pthread_mutex_unlock(&w->mu);
}

static bool worker_take_save_requested(agent_worker *w) {
    pthread_mutex_lock(&w->mu);
    bool requested = w->save_requested && !w->paused;
    if (requested) w->save_requested = false;
    pthread_mutex_unlock(&w->mu);
    return requested;
}

static bool worker_take_compact_requested(agent_worker *w) {
    pthread_mutex_lock(&w->mu);
    bool requested = w->compact_requested && !w->paused;
    if (requested) w->compact_requested = false;
    pthread_mutex_unlock(&w->mu);
    return requested;
}

static bool worker_take_power_requested(agent_worker *w, int *power) {
    pthread_mutex_lock(&w->mu);
    bool requested = w->power_requested;
    if (requested) {
        if (power) *power = w->requested_power;
        w->power_requested = false;
    }
    pthread_mutex_unlock(&w->mu);
    return requested;
}

static void worker_apply_pending_power(agent_worker *w) {
    int power = 0;
    if (!worker_take_power_requested(w, &power)) return;
    if (q36_session_set_power(w->session, power) != 0) {
        agent_publishf(w, "\npower change failed\n");
        return;
    }
    pthread_mutex_lock(&w->mu);
    w->cfg->engine.power_percent = power;
    w->status.power_percent = power;
    agent_wake_locked(w);
    pthread_mutex_unlock(&w->mu);
}

static void worker_run_deferred_save(agent_worker *w) {
    if (!worker_take_save_requested(w)) return;
    agent_set_status(w, AGENT_WORKER_SAVING);
    char err[160] = {0};
    char sha[41];
    int tokens = 0;
    if (agent_worker_save_session_now(w, sha, &tokens, err, sizeof(err)))
        agent_publishf(w, "\nsaved session %.8s (%d tokens)\n", sha, tokens);
    else
        agent_publishf(w, "\nsave failed: %s\n", err[0] ? err : "unknown error");
    agent_set_status(w, AGENT_WORKER_IDLE);
}

static void agent_set_profile(agent_worker *w, q36_engine *engine, agent_config *cfg) {
    w->status.think_profile = q36_engine_is_qwen4(engine) ? AGENT_THINK_QWEN4 :
                              q36_engine_is_nemochonk(engine) ? AGENT_THINK_NEMOCHONK :
                              q36_engine_is_qwen38(engine) || q36_engine_is_muse(engine) ? AGENT_THINK_FOUR_LEVELS :
                              q36_engine_is_inkling(engine) ? AGENT_THINK_INKLING : AGENT_THINK_TOGGLE;
    w->status.think_mode = effective_think_mode(cfg);
    w->status.thinking_budget = cfg->gen.thinking_budget;
    w->thinking_enabled = w->status.think_mode != Q36_THINK_NONE;
}

#include "q36_agent_api.h"

static void worker_run_deferred_compact(agent_worker *w) {
    if (!worker_take_compact_requested(w)) return;
    if (w->api) {
        if (api_compact(w) || worker_should_interrupt(w)) api_idle(w);
        return;
    }
    if (!agent_worker_has_user_session(w)) {
        agent_publishf(w, "\ncompact skipped: nothing to compact\n");
        return;
    }

    int before = w->transcript.len;
    char err[160] = {0};
    if (agent_worker_compact(w, "user requested compaction", err, sizeof(err))) {
        if (w->transcript.len != before) {
            pthread_mutex_lock(&w->mu);
            w->session_dirty = true;
            agent_wake_locked(w);
            pthread_mutex_unlock(&w->mu);
        } else {
            agent_publishf(w, "\ncompact skipped: nothing to compact\n");
        }
        agent_set_status(w, AGENT_WORKER_IDLE);
    } else {
        if (agent_err_is_interrupted(err)) {
            worker_clear_interrupt(w);
            agent_set_status(w, AGENT_WORKER_IDLE);
            return;
        }
        agent_set_error(w, err[0] ? err : "context compaction failed");
    }
}

/* Status can become IDLE before the worker finishes deferred operations.
 * Publish ownership separately so the UI can safely save or switch sessions. */
static bool worker_wait_for_work(agent_worker *w) {
    pthread_mutex_lock(&w->mu);
    w->active = false;
    pthread_cond_broadcast(&w->cond);
    agent_wake_locked(w);
    while (!w->stop && !w->cmd_text &&
           (w->paused || (!w->save_requested && !w->compact_requested &&
                          !w->power_requested)))
        pthread_cond_wait(&w->cond, &w->mu);
    bool run = !w->stop;
    w->active = run;
    pthread_mutex_unlock(&w->mu);
    return run;
}

/* Worker thread entry point.  The UI thread submits plain user text; this
 * thread owns all Q36 session mutation, tool execution, and compaction. */
static void *worker_main(void *arg) {
    agent_worker *w = arg;
    agent_trace(w, "agent worker start ctx=%d backend=%s model=%s trace=%s",
                w->cfg->gen.ctx_size,
                q36_backend_name(w->cfg->engine.backend),
                w->cfg->engine.model_path ? w->cfg->engine.model_path : "",
                w->cfg->gen.trace_path ? w->cfg->gen.trace_path : "");
    char init_err[160] = {0};
    if (!w->api && !agent_worker_reset_to_sysprompt(w, init_err, sizeof(init_err))) {
        agent_set_error(w, init_err[0] ? init_err : "failed to initialize system prompt");
    }
    if (!w->api) agent_trace_tokens(w, "initial_system_prompt", &w->transcript, 0);
    pthread_mutex_lock(&w->mu);
    w->initialized = true;
    agent_wake_locked(w);
    pthread_mutex_unlock(&w->mu);

    agent_trace(w, "agent worker ready");
    while (worker_wait_for_work(w)) {
        pthread_mutex_lock(&w->mu);
        if (w->stop) {
            pthread_mutex_unlock(&w->mu);
            break;
        }
        if (w->power_requested) {
            pthread_mutex_unlock(&w->mu);
            worker_apply_pending_power(w);
            continue;
        }
        if (!w->cmd_text && w->save_requested) {
            pthread_mutex_unlock(&w->mu);
            worker_run_deferred_save(w);
            continue;
        }
        if (!w->cmd_text && w->compact_requested) {
            pthread_mutex_unlock(&w->mu);
            worker_run_deferred_compact(w);
            continue;
        }
        char *cmd = w->cmd_text;
        w->cmd_text = NULL;
        pthread_mutex_unlock(&w->mu);

        if (w->api) api_turn(w, cmd);
        else worker_run_turn(w, cmd);
        free(cmd);
        worker_apply_pending_power(w);
        worker_run_deferred_compact(w);
        worker_run_deferred_save(w);
    }

    agent_set_status(w, AGENT_WORKER_STOPPED);
    return NULL;
}

/* ============================================================================
 * Worker/UI Synchronization Helpers
 * ============================================================================
 */

static int set_nonblock(int fd, bool on, int *old_flags) {
    int flags = fcntl(fd, F_GETFL, 0);
    if (flags < 0) return -1;
    if (old_flags) *old_flags = flags;
    int next = on ? (flags | O_NONBLOCK) : (flags & ~O_NONBLOCK);
    return fcntl(fd, F_SETFL, next);
}

/* Check and clear the raw_mode_needs_restore flag under the worker mutex.
 * Returns true if the UI thread should verify/reapply linenoise raw mode. */
static bool worker_check_raw_mode_restore(agent_worker *w) {
    bool needs = false;
    pthread_mutex_lock(&w->mu);
    if (w->raw_mode_needs_restore) {
        w->raw_mode_needs_restore = false;
        needs = true;
    }
    pthread_mutex_unlock(&w->mu);
    return needs;
}

static void drain_wake_fd(int fd) {
    char buf[128];
    for (;;) {
        ssize_t n = read(fd, buf, sizeof(buf));
        if (n > 0) continue;
        if (n < 0 && errno == EINTR) continue;
        break;
    }
}

/* Submit one user turn if the worker is idle.  Busy submissions are rejected so
 * the UI can keep the typed text editable instead of silently queueing it. */
static bool worker_submit(agent_worker *w, const char *text) {
    pthread_mutex_lock(&w->mu);
    bool ok = w->initialized && !w->active && !w->paused &&
        w->status.state == AGENT_WORKER_IDLE && !w->cmd_text &&
        !w->save_requested && !w->compact_requested && !w->power_requested;
    if (ok) {
        w->interrupt = false;
        w->cmd_text = xstrdup(text);
        /* A submitted turn is no longer idle, even if the worker thread has
         * not yet reached its real prefill accounting.  Non-interactive mode
         * depends on this to avoid exiting in the small handoff window between
         * accepting stdin and starting generation. */
        w->status.state = AGENT_WORKER_PREFILL;
        w->status.prefill_done = 0;
        w->status.prefill_total = 0;
        w->status.prefill_label = agent_next_prefill_label();
        w->status.prefill_tps = 0.0;
        w->status.generated = 0;
        w->status.gen_tps = 0.0;
        w->status.greedy_sampling = false;
        pthread_cond_signal(&w->cond);
    }
    pthread_mutex_unlock(&w->mu);
    return ok;
}

static int worker_status_power_locked(agent_worker *w) {
    if (w->power_requested) return w->requested_power;
    int power = w->cfg->engine.power_percent;
    return power > 0 ? power : 100;
}

/* Request interruption at the next model/tool polling point. */
static void worker_interrupt(agent_worker *w) {
    pthread_mutex_lock(&w->mu);
    w->interrupt = true;
    pthread_cond_broadcast(&w->cond);
    pthread_mutex_unlock(&w->mu);
}

/* Stop the worker thread. */
static void worker_stop(agent_worker *w) {
    pthread_mutex_lock(&w->mu);
    w->stop = true;
    pthread_cond_broadcast(&w->cond);
    pthread_mutex_unlock(&w->mu);
}

/* Finish an interrupted turn, including any accepted prompt, before asking
 * about exit. Condition waits also release workers awaiting UI responses. */
static void worker_pause(agent_worker *w) {
    pthread_mutex_lock(&w->mu);
    w->paused = true;
    if (w->active || w->cmd_text) w->interrupt = true;
    pthread_cond_broadcast(&w->cond);
    while (w->active || w->cmd_text)
        pthread_cond_wait(&w->cond, &w->mu);
    w->interrupt = false;
    pthread_mutex_unlock(&w->mu);
}

static void worker_resume(agent_worker *w) {
    pthread_mutex_lock(&w->mu);
    w->paused = false;
    pthread_cond_broadcast(&w->cond);
    pthread_mutex_unlock(&w->mu);
}

/* The UI thread consumes output in batches.  Taking ownership of w->out under
 * the mutex keeps terminal writes outside the lock while preserving order. */
static void worker_consume(agent_worker *w, char **out, size_t *out_len, agent_status *status) {
    pthread_mutex_lock(&w->mu);
    if (out) {
        *out = w->out;
        *out_len = w->out_len;
        w->out = NULL;
        w->out_len = 0;
        w->out_cap = 0;
    }
    if (!w->api) w->status.ctx_used = w->transcript.len;
    w->status.ctx_size = w->cfg->gen.ctx_size;
    w->status.power_percent = worker_status_power_locked(w);
    if (!w->active) w->status.think_mode = agent_worker_think_mode(w);
    if (status) *status = w->status;
    w->wake_pending = false;
    pthread_mutex_unlock(&w->mu);
}

static void worker_get_status(agent_worker *w, agent_status *status) {
    pthread_mutex_lock(&w->mu);
    if (!w->api) w->status.ctx_used = w->transcript.len;
    w->status.ctx_size = w->cfg->gen.ctx_size;
    w->status.power_percent = worker_status_power_locked(w);
    if (!w->active) w->status.think_mode = agent_worker_think_mode(w);
    *status = w->status;
    pthread_mutex_unlock(&w->mu);
}

static bool worker_is_idle(agent_worker *w) {
    pthread_mutex_lock(&w->mu);
    bool idle = w->initialized && !w->active && !w->cmd_text &&
        (w->paused || (!w->save_requested && !w->compact_requested &&
                       !w->power_requested)) &&
        (w->status.state == AGENT_WORKER_IDLE ||
         w->status.state == AGENT_WORKER_ERROR);
    pthread_mutex_unlock(&w->mu);
    return idle;
}

static bool worker_is_initialized(agent_worker *w, agent_status *status) {
    pthread_mutex_lock(&w->mu);
    if (!w->api) w->status.ctx_used = w->transcript.len;
    w->status.ctx_size = w->cfg->gen.ctx_size;
    w->status.power_percent = worker_status_power_locked(w);
    if (status) *status = w->status;
    bool initialized = w->initialized;
    pthread_mutex_unlock(&w->mu);
    return initialized;
}

static bool stdout_is_tty(void) {
    return isatty(STDOUT_FILENO) != 0;
}

static char *agent_format_user_prompt_echo(const char *text) {
    agent_buf b = {0};
    if (stdout_is_tty()) {
        agent_buf_puts(&b, "\x1b[1;91m*\x1b[1;97m ");
        agent_buf_puts(&b, text);
        agent_buf_puts(&b, "\x1b[0m\n\n");
    } else {
        agent_buf_puts(&b, "* ");
        agent_buf_puts(&b, text);
        agent_buf_puts(&b, "\n\n");
    }
    return agent_buf_take(&b);
}

static void agent_echo_user_prompt(const char *text) {
    char *msg = agent_format_user_prompt_echo(text);
    printf("%s", msg);
    fflush(stdout);
    free(msg);
}

/* ============================================================================
 * Terminal Prompt, Status Footer, And Async Output Rendering
 * ============================================================================
 */

static void agent_format_ctx_size(int ctx_size, char *buf, size_t len);
#define AGENT_INPUT_INITIAL_BUFLEN 4096
#define AGENT_INPUT_MAX_BUFLEN (1024*1024)
#define AGENT_STATUS_STYLE_START "\x1b[48;5;238;38;5;252m"
#define AGENT_STATUS_STYLE_END "\x1b[0m"
#define AGENT_STATUS_BAR_FILL "\x1b[48;5;238;38;5;201;1m"
#define AGENT_QUEUE_STYLE "\x1b[38;5;87;1m"
#define AGENT_STATUS_REDRAW_INTERVAL_SEC 0.20
#define AGENT_PROGRESS_BAR_WIDTH 32
#define AGENT_PROGRESS_BAR_MAX_BYTES 256

static void agent_progress_append(char *buf, size_t len, size_t *pos,
                                  const char *s) {
    if (len == 0 || *pos >= len - 1) return;
    size_t avail = len - *pos;
    int n = snprintf(buf + *pos, avail, "%s", s);
    if (n <= 0) return;
    if ((size_t)n >= avail) *pos = len - 1;
    else *pos += (size_t)n;
}

static void build_prompt_text(const agent_status *st, char *buf, size_t len) {
    snprintf(buf, len, "%s", st && st->api ? "q36-agent [API]> " : "q36-agent> ");
}

static void agent_progress_bar(int done, int total, double tps,
                               char *buf, size_t len, bool color) {
    if (len == 0) return;
    if (total <= 0) total = 1;
    if (done < 0) done = 0;
    if (done > total) done = total;
    int filled = (int)(((long long)done * AGENT_PROGRESS_BAR_WIDTH) / total);
    if (filled < 0) filled = 0;
    if (filled > AGENT_PROGRESS_BAR_WIDTH) filled = AGENT_PROGRESS_BAR_WIDTH;
    if (color && filled == 0 && done < total) filled = 1;
    char rate[32] = {0};
    size_t rate_len = 0;
    if (tps > 0.0 && filled < AGENT_PROGRESS_BAR_WIDTH) {
        snprintf(rate, sizeof(rate), " %.0ft/s", tps);
        rate_len = strlen(rate);
    }
    size_t pos = 0;
    agent_progress_append(buf, len, &pos, "[");
    if (color) agent_progress_append(buf, len, &pos, AGENT_STATUS_BAR_FILL);
    for (int i = 0; i < AGENT_PROGRESS_BAR_WIDTH && pos + 1 < len; i++) {
        if (color && i == filled) {
            agent_progress_append(buf, len, &pos, AGENT_STATUS_STYLE_START);
        }
        if (i >= filled && rate_len > 0 && (size_t)(i - filled) < rate_len) {
            char ch[2] = {rate[i - filled], '\0'};
            agent_progress_append(buf, len, &pos, ch);
        } else {
            agent_progress_append(buf, len, &pos, i < filled ? "▶" : "·");
        }
    }
    if (color) agent_progress_append(buf, len, &pos, AGENT_STATUS_STYLE_START);
    agent_progress_append(buf, len, &pos, "]");
    buf[pos < len ? pos : len - 1] = '\0';
}

static void agent_power_status_suffix(const agent_status *st,
                                      char *buf, size_t len) {
    if (len == 0) return;
    if (st->power_percent > 0 && st->power_percent < 100)
        snprintf(buf, len, " | ⚡ %d%%", st->power_percent);
    else
        buf[0] = '\0';
}

static unsigned agent_next_prefill_label(void) {
    static unsigned next;
    return next++;
}

/* Keep each prefill operation on a single playful label so the footer does not
 * visually churn while progress updates stream in. */
static const char *agent_prefill_label(const agent_status *st) {
    static const char *labels[] = {
        "reading",
        "absorbing",
        "studying",
        "gathering",
        "crunching",
        "scrutinizing",
    };
    size_t n = sizeof(labels) / sizeof(labels[0]);
    return labels[(st ? st->prefill_label : 0u) % n];
}

/* Build the one-line footer shown below the prompt.  It is intentionally compact
 * because linenoise redraws it on every progress update. */
static void build_status_text(const agent_status *st, char *buf, size_t len) {
    char used[32], total_ctx[32];
    char power[32];
    agent_format_ctx_size(st->ctx_used, used, sizeof(used));
    agent_format_ctx_size(st->ctx_size, total_ctx, sizeof(total_ctx));
    if (st->api) {
        const char *phase = st->state == AGENT_WORKER_IDLE ? "ready" :
                            st->state == AGENT_WORKER_ERROR ? st->error :
                            st->state == AGENT_WORKER_COMPACTING ? "compacting" : "requesting";
        snprintf(buf, len, "API | ctx %s/%s | %s", used, total_ctx, phase);
        return;
    }
    agent_power_status_suffix(st, power, sizeof(power));

    switch (st->state) {
    case AGENT_WORKER_PREFILL: {
        int done = st->prefill_done;
        int total = st->prefill_total > 0 ? st->prefill_total : 1;
        if (done > total) done = total;
        double pct = 100.0 * (double)done / (double)total;
        char bar[AGENT_PROGRESS_BAR_MAX_BYTES];
        agent_progress_bar(done, total, st->prefill_tps, bar, sizeof(bar),
                           stdout_is_tty());
        snprintf(buf, len, "ctx %s/%s | %s %s %d/%d %.1f%%%s",
                 used, total_ctx, agent_prefill_label(st), bar,
                 done, total, pct, power);
        break;
    }
    case AGENT_WORKER_GENERATING:
        snprintf(buf, len, "ctx %s/%s | generation %d tokens%s %.1f t/s%s",
                 used, total_ctx, st->generated,
                 st->greedy_sampling ? " ❄️" : "", st->gen_tps, power);
        break;
    case AGENT_WORKER_COMPACTING:
        if (st->prefill_done < st->prefill_total)
            snprintf(buf, len, "ctx %s/%s | COMPACTING prefill %d/%d %.1f t/s%s",
                     used, total_ctx, st->prefill_done, st->prefill_total,
                     st->prefill_tps, power);
        else
            snprintf(buf, len, "ctx %s/%s | COMPACTING thinking %d summary %d tokens %.1f t/s%s",
                     used, total_ctx, st->compact_hidden, st->generated-st->compact_hidden,
                     st->gen_tps, power);
        break;
    case AGENT_WORKER_SAVING:
        snprintf(buf, len, "ctx %s/%s | saving session%s", used, total_ctx, power);
        break;
    case AGENT_WORKER_ERROR:
        snprintf(buf, len, "ctx %s/%s | error: %s%s", used, total_ctx,
                 st->error[0] ? st->error : "unknown error", power);
        break;
    case AGENT_WORKER_STOPPED:
        snprintf(buf, len, "ctx %s/%s | interrupted%s", used, total_ctx, power);
        break;
    default:
        snprintf(buf, len, "ctx %s/%s | idle%s", used, total_ctx, power);
        break;
    }
    size_t n = strlen(buf);
    const char *mode = st->think_mode == Q36_THINK_NONE ? "off" :
                       st->think_profile == AGENT_THINK_TOGGLE ? "on" : q36_think_mode_name(st->think_mode);
    if (n < len) {
        if (st->think_mode == Q36_THINK_NONE)
            snprintf(buf + n, len - n, " | think %s (Tab)", mode);
        else
            snprintf(buf + n, len - n, " | think %s %dk (Tab)", mode,
                     st->thinking_budget / 1000);
    }
}

typedef struct {
    char **v;
    size_t len;
    size_t cap;
} agent_prompt_queue;

static void agent_prompt_queue_push(agent_prompt_queue *q, const char *text) {
    if (q->len == q->cap) {
        q->cap = q->cap ? q->cap * 2 : 4;
        q->v = xrealloc(q->v, q->cap * sizeof(q->v[0]));
    }
    q->v[q->len++] = xstrdup(text ? text : "");
}

static char *agent_prompt_queue_pop(agent_prompt_queue *q) {
    if (!q->len) return NULL;
    char *text = q->v[0];
    memmove(q->v, q->v + 1, (q->len - 1) * sizeof(q->v[0]));
    q->len--;
    return text;
}

static void agent_prompt_queue_push_front(agent_prompt_queue *q, char *text) {
    if (q->len == q->cap) {
        q->cap = q->cap ? q->cap * 2 : 4;
        q->v = xrealloc(q->v, q->cap * sizeof(q->v[0]));
    }
    memmove(q->v + 1, q->v, q->len * sizeof(q->v[0]));
    q->v[0] = text;
    q->len++;
}

static char *agent_prompt_queue_take_all(agent_prompt_queue *q) {
    if (!q->len) return NULL;
    if (q->len == 1) return agent_prompt_queue_pop(q);

    agent_buf b = {0};
    for (size_t i = 0; i < q->len; i++) {
        char hdr[64];
        if (i) agent_buf_puts(&b, "\n\n");
        snprintf(hdr, sizeof(hdr), "Queued user message %zu:\n", i + 1);
        agent_buf_puts(&b, hdr);
        agent_buf_puts(&b, q->v[i]);
        free(q->v[i]);
    }
    q->len = 0;
    return agent_buf_take(&b);
}

static char *agent_prompt_queue_take_all_echo(agent_prompt_queue *q) {
    if (!q->len) return NULL;
    agent_buf b = {0};
    for (size_t i = 0; i < q->len; i++) {
        char *echo = agent_format_user_prompt_echo(q->v[i]);
        agent_buf_puts(&b, echo);
        free(echo);
    }
    return agent_buf_take(&b);
}

static const char *agent_prompt_queue_peek(const agent_prompt_queue *q) {
    return q->len ? q->v[0] : NULL;
}

static void agent_prompt_queue_free(agent_prompt_queue *q) {
    for (size_t i = 0; i < q->len; i++) free(q->v[i]);
    free(q->v);
    memset(q, 0, sizeof(*q));
}

static bool agent_footer_is_multiline(const char *status) {
    return status && strchr(status, '\n');
}

/* Build the editable footer.  With queued prompts, the footer becomes multiple
 * rows: a compact queue preview first, then the normal status row. */
static void build_footer_text(const agent_status *st, const agent_prompt_queue *queue,
                              int cols, char *buf, size_t len) {
    char status[512];
    build_status_text(st, status, sizeof(status));
    if (!queue || !queue->len) {
        snprintf(buf, len, "%s", status);
        return;
    }

    const char *queued = agent_prompt_queue_peek(queue);
    if (cols < 1) cols = 1;
    int max_rows = 3;
    size_t budget = (size_t)cols * (size_t)max_rows;
    const char *plain_suffix = " (ctrl+x to edit, ESC to send ASAP)";
    size_t queued_len = strlen(queued), pos = 0, cells = 8;
    size_t reserve = strlen(plain_suffix) + 4;
    size_t preview_bytes = len > 1024 ? len - 1024 : 0;
    agent_buf msg = {0};
    agent_buf_puts(&msg, "queued: ");
    while (pos < queued_len) {
        int width;
        size_t n = linenoiseNextGrapheme(queued + pos, queued_len - pos, &width);
        if (!n) break;
        bool control = (unsigned char)queued[pos] < 32 || queued[pos] == 127;
        if (control) width = 1;
        if (cells + (size_t)width + reserve > budget || msg.len + n > preview_bytes) break;
        agent_buf_append(&msg, control ? " " : queued + pos, control ? 1 : n);
        cells += (size_t)width;
        pos += n;
    }
    if (pos < queued_len) agent_buf_puts(&msg, "...");
    agent_buf_puts(&msg, plain_suffix);
    char *preview = agent_buf_take(&msg);

    agent_buf out = {0};
    pos = 0;
    size_t preview_len = strlen(preview);
    for (int row = 0; row < max_rows && pos < preview_len; row++) {
        if (row) agent_buf_puts(&out, "\n");
        if (stdout_is_tty()) agent_buf_puts(&out, AGENT_QUEUE_STYLE);
        cells = 0;
        while (pos < preview_len) {
            int width;
            size_t n = linenoiseNextGrapheme(preview + pos, preview_len - pos, &width);
            if (!n || cells + (size_t)width > (size_t)cols) break;
            agent_buf_append(&out, preview + pos, n);
            cells += (size_t)width;
            pos += n;
        }
        if (stdout_is_tty()) agent_buf_puts(&out, "\x1b[0m");
    }
    agent_buf_puts(&out, "\n");
    if (stdout_is_tty()) agent_buf_puts(&out, AGENT_STATUS_STYLE_START);
    agent_buf_puts(&out, status);
    snprintf(buf, len, "%s", out.ptr ? out.ptr : "");
    free(preview);
    free(out.ptr);
}

typedef struct {
    struct linenoiseState edit;
    char *input;
    char prompt[160];
    char status[4096];
    bool prompt_dirty, status_dirty;
    int old_stdin_flags;
    bool active;
    bool hidden;
    bool output_line_open;
    bool output_pending_wrap;
    char output_utf8[4];
    size_t output_utf8_len;
    int output_escape;
    bool output_zwj, output_regional;
    int output_glyph_width;
    bool prompt_below_output;
    int output_col;
    bool scroll_region;
    int term_rows;
    int term_cols;
    int output_bottom;
    int prompt_row;
    int reserved_rows;
    bool output_cursor_saved;
    bool output_at_scroll_boundary;
    agent_input_buf deferred_output;
    double last_prompt_redraw_time;
    char cpr_buf[32];
    size_t cpr_len;
    bool paste_open;
    bool paste_start_pending;
    char paste_tail[6];
    size_t paste_tail_len;
} agent_editor;

static void editor_queue_bytes(agent_editor *ed, const char *buf, size_t len);
static void editor_hide(agent_editor *ed);
static void editor_show(agent_editor *ed);
static bool editor_write_scroll_output_preserve_prompt(agent_editor *ed,
                                                       const char *text,
                                                       size_t len,
                                                       bool settle_boundary);

typedef enum {
    CPR_INVALID,
    CPR_PARTIAL,
    CPR_COMPLETE,
} cpr_state;

/* Classify a possible terminal cursor-position reply (ESC[row;colR).  User
 * keystrokes can arrive interleaved with these replies, so we only swallow bytes
 * when they are definitely part of a complete CPR sequence. */
static cpr_state cpr_candidate_state(const char *buf, size_t len) {
    if (len == 0) return CPR_PARTIAL;
    if ((unsigned char)buf[0] != 0x1b) return CPR_INVALID;
    if (len == 1) return CPR_PARTIAL;
    if (buf[1] != '[') return CPR_INVALID;
    if (len == 2) return CPR_PARTIAL;

    size_t p = 2;
    if (buf[p] < '0' || buf[p] > '9') return CPR_INVALID;
    while (p < len && buf[p] >= '0' && buf[p] <= '9') p++;
    if (p == len) return CPR_PARTIAL;
    if (buf[p++] != ';') return CPR_INVALID;
    if (p == len) return CPR_PARTIAL;
    if (buf[p] < '0' || buf[p] > '9') return CPR_INVALID;
    while (p < len && buf[p] >= '0' && buf[p] <= '9') p++;
    if (p == len) return CPR_PARTIAL;
    return p + 1 == len && buf[p] == 'R' ? CPR_COMPLETE : CPR_INVALID;
}

static void editor_flush_cpr_candidate(agent_editor *ed) {
    if (!ed->cpr_len) return;
    linenoiseEditQueueInput(&ed->edit, ed->cpr_buf, ed->cpr_len);
    ed->cpr_len = 0;
}

static bool agent_tail_ends_with(const char *tail, size_t tail_len,
                                 const char *seq, size_t seq_len) {
    return tail_len >= seq_len &&
           memcmp(tail + tail_len - seq_len, seq, seq_len) == 0;
}

static bool agent_tail_has_seq_prefix(const char *tail, size_t tail_len,
                                      const char *seq, size_t seq_len) {
    size_t max = tail_len < seq_len - 1 ? tail_len : seq_len - 1;
    for (size_t n = max; n > 0; n--) {
        if (memcmp(tail + tail_len - n, seq, n) == 0) return true;
    }
    return false;
}

/* Track bracketed paste markers outside linenoise.  The nonblocking event loop
 * may receive a paste in chunks; pausing linenoiseEditFeed() until ESC[201~
 * arrives prevents pasted newlines from being interpreted as Enter. */
static void editor_track_bracketed_paste(agent_editor *ed, char c) {
    static const char start[] = "\x1b[200~";
    static const char end[] = "\x1b[201~";

    if (ed->paste_tail_len == sizeof(ed->paste_tail)) {
        memmove(ed->paste_tail, ed->paste_tail + 1, sizeof(ed->paste_tail) - 1);
        ed->paste_tail_len--;
    }
    ed->paste_tail[ed->paste_tail_len++] = c;

    /* The blocking linenoise() path waits inside linenoiseEditPaste() until it
     * sees ESC[201~. In the agent the outer event loop reads stdin in
     * non-blocking chunks; if we let linenoise start parsing ESC[200~ before
     * the closing marker has arrived, pasted newlines can be interpreted as
     * Enter. Keep feeding bytes into linenoise's queue, but don't call
     * linenoiseEditFeed() while the terminal paste envelope is still open. */
    if (agent_tail_ends_with(ed->paste_tail, ed->paste_tail_len,
                             start, sizeof(start) - 1))
    {
        ed->paste_open = true;
        ed->paste_start_pending = false;
    } else if (agent_tail_ends_with(ed->paste_tail, ed->paste_tail_len,
                                    end, sizeof(end) - 1))
    {
        ed->paste_open = false;
        ed->paste_start_pending = false;
    } else {
        ed->paste_start_pending =
            !ed->paste_open &&
            agent_tail_has_seq_prefix(ed->paste_tail, ed->paste_tail_len,
                                      start, sizeof(start) - 1);
    }
}

/* Separate late CPR replies from real user input before handing bytes to
 * linenoise. */
static void editor_filter_input_byte(agent_editor *ed, char c) {
    if (ed->cpr_len || (unsigned char)c == 0x1b) {
        if (ed->cpr_len == sizeof(ed->cpr_buf)) {
            editor_flush_cpr_candidate(ed);
        }
        ed->cpr_buf[ed->cpr_len++] = c;
        cpr_state st = cpr_candidate_state(ed->cpr_buf, ed->cpr_len);
        if (st == CPR_COMPLETE) {
            ed->cpr_len = 0; /* Late terminal cursor report: discard it. */
        } else if (st == CPR_INVALID) {
            editor_flush_cpr_candidate(ed);
        }
        return;
    }
    linenoiseEditQueueInput(&ed->edit, &c, 1);
}

/* Queue raw terminal bytes into linenoise while preserving paste envelopes and
 * filtering cursor-position replies. */
static void editor_queue_bytes(agent_editor *ed, const char *buf, size_t len) {
    for (size_t i = 0; i < len; i++) {
        editor_track_bracketed_paste(ed, buf[i]);
        editor_filter_input_byte(ed, buf[i]);
    }
}

/* Drain stdin in nonblocking mode.  The outer event loop decides when queued
 * bytes are fed to linenoiseEditFeed(). */
static void editor_read_stdin(agent_editor *ed) {
    char buf[256];
    for (;;) {
        ssize_t n = read(STDIN_FILENO, buf, sizeof(buf));
        if (n > 0) {
            editor_queue_bytes(ed, buf, (size_t)n);
            continue;
        }
        if (n < 0 && errno == EINTR) continue;
        break;
    }
}

static bool editor_take_queued_byte(agent_editor *ed, unsigned char byte) {
    struct linenoiseState *l = &ed->edit;
    for (size_t i = l->queued_input_pos; i < l->queued_input_len; i++) {
        if ((unsigned char)l->queued_input[i] != byte) continue;
        memmove(l->queued_input + i, l->queued_input + i + 1,
                l->queued_input_len - i - 1);
        l->queued_input_len--;
        if (l->queued_input_pos > l->queued_input_len)
            l->queued_input_pos = l->queued_input_len;
        return true;
    }
    return false;
}

static bool editor_take_bare_escape(agent_editor *ed) {
    if (ed->cpr_len == 1 && (unsigned char)ed->cpr_buf[0] == 0x1b) {
        ed->cpr_len = 0;
        return true;
    }
    return false;
}

static void editor_replace_input(agent_editor *ed, const char *text) {
    if (ed->hidden) editor_show(ed);
    linenoiseEditClear(&ed->edit);
    if (text && text[0]) linenoiseEditInsert(&ed->edit, text, strlen(text));
}

/* Track streamed text with the same widths as linenoise. Partial UTF-8 and
 * escape sequences remain pending across worker-output chunks. */
static void editor_note_output(agent_editor *ed, const char *text, size_t len) {
    int cols = ed->edit.cols > 0 ? (int)ed->edit.cols : 80;
    for (size_t i = 0; i < len; i++) {
        unsigned char c = (unsigned char)text[i];
        if (ed->output_escape) {
            if (ed->output_escape == 1) ed->output_escape = c == '[' ? 2 : 0;
            else if (c >= 0x40 && c <= 0x7e) ed->output_escape = 0;
            continue;
        }
        if (c == 0x1b && !ed->output_utf8_len) { ed->output_escape = 1; continue; }
        uint32_t cp = c;
        if (ed->output_utf8_len || c >= 0x80) {
            if (ed->output_utf8_len && (c & 0xc0) != 0x80) {
                ed->output_utf8_len = 0;
                ed->output_col = (ed->output_col + 1) % cols;
            }
            ed->output_utf8[ed->output_utf8_len++] = (char)c;
            size_t n = linenoiseUtf8Decode(ed->output_utf8, ed->output_utf8_len, &cp);
            if (!n) continue;
            ed->output_utf8_len = 0;
        }
        if (cp == '\n' || cp == '\r') {
            ed->output_col = 0;
            ed->output_pending_wrap = false;
            if (cp == '\n') ed->output_line_open = false;
            ed->output_zwj = ed->output_regional = false;
            ed->output_glyph_width = 0;
            continue;
        }
        if (cp == '\b') {
            if (ed->output_pending_wrap) ed->output_col = cols - 1;
            else if (ed->output_col > 0) ed->output_col--;
            ed->output_pending_wrap = false;
            continue;
        }
        if (cp == '\t') {
            int col = ed->output_pending_wrap ? cols - 1 : ed->output_col;
            ed->output_col = (col | 7) + 1;
            if (ed->output_col >= cols) ed->output_col = cols - 1;
            ed->output_pending_wrap = false;
            ed->output_line_open = true;
            continue;
        }
        int width = linenoiseCharacterWidth(cp);
        bool regional = cp >= 0x1f1e6 && cp <= 0x1f1ff;
        if (cp == 0x200d) {
            ed->output_zwj = true;
            continue;
        }
        if (cp == 0xfe0f && ed->output_glyph_width == 1) {
            width = 1;
            ed->output_glyph_width = 2;
        } else if (width) {
            if (ed->output_zwj || (regional && ed->output_regional)) {
                width = 0;
                ed->output_zwj = false;
                ed->output_regional = false;
            } else {
                ed->output_glyph_width = width;
                ed->output_regional = regional;
            }
        }
        if (width > 0) {
            if (ed->output_col + width > cols) ed->output_col = 0;
            ed->output_col = (ed->output_col + width) % cols;
            ed->output_pending_wrap = ed->output_col == 0;
            ed->output_line_open = true;
        }
    }
}

/* Normalize generated LF to CRLF for terminal output without changing the text
 * stored in the transcript. */
static void editor_write_terminal_text(const char *text, size_t len) {
    size_t start = 0;
    for (size_t i = 0; i < len; i++) {
        if (text[i] != '\n') continue;
        if (i > start) write_all(STDOUT_FILENO, text + start, i - start);
        write_all(STDOUT_FILENO, "\r\n", 2);
        start = i + 1;
    }
    if (start < len) write_all(STDOUT_FILENO, text + start, len - start);
}

/* Locate a CPR reply inside a mixed stdin buffer.  Bytes before/after the reply
 * are user input and must be queued back into linenoise. */
static bool find_cpr_reply(const char *buf, size_t len, size_t *start, size_t *end,
                           int *row, int *col) {
    for (size_t i = 0; i + 5 < len; i++) {
        if ((unsigned char)buf[i] != 0x1b || buf[i + 1] != '[') continue;
        size_t p = i + 2;
        int r = 0, c = 0;
        if (p >= len || buf[p] < '0' || buf[p] > '9') continue;
        while (p < len && buf[p] >= '0' && buf[p] <= '9') {
            r = r * 10 + (buf[p++] - '0');
        }
        if (p >= len || buf[p++] != ';') continue;
        if (p >= len || buf[p] < '0' || buf[p] > '9') continue;
        while (p < len && buf[p] >= '0' && buf[p] <= '9') {
            c = c * 10 + (buf[p++] - '0');
        }
        if (p >= len || buf[p] != 'R') continue;
        *start = i;
        *end = p + 1;
        *row = r;
        *col = c;
        return true;
    }
    return false;
}

/* Ask the terminal for the cursor column after writing model output.  Any user
 * bytes read while waiting for the CPR reply are queued back into linenoise so
 * typing during generation is not lost. */
static bool editor_query_cursor(agent_editor *ed, int *col_out) {
    if (!isatty(STDIN_FILENO) || !isatty(STDOUT_FILENO)) return false;

    char buf[512];
    size_t len = 0, start = 0, end = 0;
    int row = 0, col = 0;
    write_all(STDOUT_FILENO, "\x1b[6n", 4);

    for (int attempt = 0; attempt < 8; attempt++) {
        struct pollfd pfd = {.fd = STDIN_FILENO, .events = POLLIN};
        int rc = poll(&pfd, 1, 5);
        if (rc < 0 && errno == EINTR) continue;
        if (rc <= 0) continue;
        for (;;) {
            ssize_t n = read(STDIN_FILENO, buf + len, sizeof(buf) - len);
            if (n > 0) {
                len += (size_t)n;
                if (find_cpr_reply(buf, len, &start, &end, &row, &col)) {
                    if (start) editor_queue_bytes(ed, buf, start);
                    if (end < len) editor_queue_bytes(ed, buf + end, len - end);
                    (void)row;
                    *col_out = col;
                    return col > 0;
                }
                if (len == sizeof(buf)) break;
                continue;
            }
            if (n < 0 && errno == EINTR) continue;
            break;
        }
    }

    if (len) editor_queue_bytes(ed, buf, len);
    return false;
}

static void editor_move_to_output_cursor(agent_editor *ed) {
    char seq[64];
    write_all(STDOUT_FILENO, "\x1b[1A", 4);
    int n = snprintf(seq, sizeof(seq), "\x1b[%dG", ed->output_col + 1);
    if (n > 0) write_all(STDOUT_FILENO, seq, (size_t)n);
}

static bool editor_get_terminal_size(int *rows, int *cols) {
    struct winsize ws;
    if (ioctl(STDOUT_FILENO, TIOCGWINSZ, &ws) != 0) return false;
    if (ws.ws_row < 1 || ws.ws_col < 1) return false;
    *rows = ws.ws_row;
    *cols = ws.ws_col;
    return true;
}

static void editor_csi_cursor(int row, int col) {
    char seq[64];
    int n = snprintf(seq, sizeof(seq), "\x1b[%d;%dH", row, col);
    if (n > 0) write_all(STDOUT_FILENO, seq, (size_t)n);
}

static void editor_save_output_cursor(agent_editor *ed) {
    if (!ed->scroll_region) return;
    write_all(STDOUT_FILENO, "\0337", 2);
    ed->output_cursor_saved = true;
}

static void editor_restore_output_cursor(agent_editor *ed) {
    if (!ed->scroll_region) return;
    if (ed->output_cursor_saved) {
        write_all(STDOUT_FILENO, "\0338", 2);
    } else {
        editor_csi_cursor(ed->output_bottom, 1);
    }
}

static void editor_move_to_prompt_row(agent_editor *ed) {
    if (!ed->scroll_region) return;
    editor_csi_cursor(ed->prompt_row, 1);
}

static void editor_move_to_prompt_cursor(agent_editor *ed) {
    if (!ed->scroll_region) return;
    if (ed->edit.screen_cursor_row > 0 && ed->edit.screen_cursor_col > 0) {
        editor_csi_cursor(ed->edit.screen_cursor_row, ed->edit.screen_cursor_col);
    } else {
        editor_move_to_prompt_row(ed);
    }
}

static void editor_clear_row(int row) {
    editor_csi_cursor(row, 1);
    write_all(STDOUT_FILENO, "\r\x1b[0K", 5);
}

static void editor_clear_prompt_region(agent_editor *ed) {
    if (!ed->scroll_region) return;
    for (int row = ed->prompt_row; row <= ed->term_rows; row++)
        editor_clear_row(row);

    /* In scroll-region mode q36-agent owns the absolute prompt/status rows.
     * Clearing them directly is more reliable than asking linenoise to clean
     * relative to whatever cursor position the last worker/status transition
     * left behind.  Reset linenoise's render bookkeeping so the next show is a
     * pure write into the reserved rows. */
    ed->edit.oldrows = 0;
    ed->edit.oldstatusrows = 0;
    ed->edit.oldrpos = 1;
    ed->edit.oldpos = ed->edit.pos;
}

static void editor_set_scroll_margin(int bottom) {
    char seq[96];
    int n = snprintf(seq, sizeof(seq), "\x1b[1;%dr", bottom);
    if (n > 0) write_all(STDOUT_FILENO, seq, (size_t)n);
}

static void editor_scroll_output_up(int bottom, int lines) {
    if (lines <= 0) return;
    editor_set_scroll_margin(bottom);
    editor_csi_cursor(bottom, 1);
    for (int i = 0; i < lines; i++)
        write_all(STDOUT_FILENO, "\n", 1);
}

static bool editor_set_scroll_layout(agent_editor *ed, int reserved_rows,
                                     bool allow_shrink,
                                     bool scroll_on_grow) {
    if (!ed->scroll_region) return false;

    int rows = 0, cols = 0;
    if (!editor_get_terminal_size(&rows, &cols)) return false;
    if (rows < 8 || cols < 20) return false;
    if (reserved_rows < 2) reserved_rows = 2;
    if (reserved_rows > rows - 2) reserved_rows = rows - 2;
    if (!allow_shrink && ed->reserved_rows > 0 &&
        ed->term_rows == rows && ed->term_cols == cols &&
        reserved_rows < ed->reserved_rows)
    {
        reserved_rows = ed->reserved_rows;
    }

    int output_bottom = rows - reserved_rows;
    int prompt_row = output_bottom + 1;
    bool changed = ed->term_rows != rows ||
                   ed->term_cols != cols ||
                   ed->output_bottom != output_bottom ||
                   ed->prompt_row != prompt_row ||
                   ed->reserved_rows != reserved_rows;
    if (!changed) return true;

    /* If the prompt grows, rows that were output rows become prompt rows.  Do
     * not simply clear them: first scroll the old output region upward by the
     * number of newly reserved rows, exactly as if the model had printed more
     * lines.  If the prompt shrinks, no output is restored; the output region
     * simply grows downward and the prompt/status block remains bottom
     * anchored. */
    bool scrolled_output = false;
    if (scroll_on_grow &&
        ed->term_rows == rows && ed->term_cols == cols &&
        ed->output_bottom > 0 && output_bottom < ed->output_bottom)
    {
        editor_scroll_output_up(ed->output_bottom,
                                ed->output_bottom - output_bottom);
        scrolled_output = true;
    }

    editor_set_scroll_margin(output_bottom);

    ed->term_rows = rows;
    ed->term_cols = cols;
    ed->output_bottom = output_bottom;
    ed->prompt_row = prompt_row;
    ed->reserved_rows = reserved_rows;
    ed->output_cursor_saved = false;
    ed->output_at_scroll_boundary = scrolled_output;

    for (int row = prompt_row; row <= rows; row++)
        editor_clear_row(row);

    /* If the prompt grew while generated output was in the middle of a line,
     * the scroll above moved that partial line up with its column intact.
     * Preserve that column when saving the new output cursor; otherwise the
     * next token resumes at column 1 and overwrites the line it was extending. */
    int output_col = ed->output_line_open ? ed->output_col + 1 : 1;
    if (output_col < 1) output_col = 1;
    if (output_col > cols) output_col = cols;
    editor_csi_cursor(output_bottom, output_col);
    editor_save_output_cursor(ed);
    editor_move_to_prompt_row(ed);
    return true;
}

static int editor_linenoise_layout_changed(struct linenoiseState *l,
                                           size_t prompt_rows,
                                           size_t status_rows,
                                           void *privdata) {
    (void)l;
    agent_editor *ed = privdata;
    if (!ed || !ed->scroll_region) return 0;
    if (prompt_rows < 1) prompt_rows = 1;
    int reserved = (int)(prompt_rows + status_rows);
    if (!editor_set_scroll_layout(ed, reserved, true, true)) return 0;
    return ed->prompt_row;
}

/* Keep generated output inside a scroll region that excludes the live prompt
 * and status footer.  This lets terminals scroll model/tool output naturally
 * without rewriting the prompt on every streamed token, which is especially
 * important over SSH where full redraws are visibly expensive. */
static bool editor_configure_scroll_region(agent_editor *ed) {
    if (ed->scroll_region) return true;
    if (!isatty(STDIN_FILENO) || !isatty(STDOUT_FILENO)) return false;

    int rows = 0, cols = 0;
    if (!editor_get_terminal_size(&rows, &cols)) return false;
    if (rows < 8 || cols < 20) return false;

    ed->term_rows = 0;
    ed->term_cols = 0;
    ed->output_bottom = 0;
    ed->prompt_row = 0;
    ed->reserved_rows = 0;
    ed->output_cursor_saved = false;
    ed->output_at_scroll_boundary = false;
    ed->scroll_region = true;
    if (!editor_set_scroll_layout(ed, 2, true, false)) return false;

    /* The agent prints backend startup lines before the editor exists.  Once
     * the scroll region is installed, create an append line at the bottom of
     * that region instead of guessing that the old terminal cursor was already
     * there.  Without this first scroll, the first agent/model output can
     * overwrite the last visible startup line. */
    editor_scroll_output_up(ed->output_bottom, 1);
    ed->output_cursor_saved = false;
    editor_csi_cursor(ed->output_bottom, 1);
    editor_save_output_cursor(ed);
    editor_move_to_prompt_row(ed);
    return true;
}

static void editor_restore_terminal_layout(agent_editor *ed) {
    if (!ed->scroll_region) return;
    write_all(STDOUT_FILENO, "\x1b[0m", 4);
    write_all(STDOUT_FILENO, "\x1b[r", 3);
    editor_csi_cursor(ed->term_rows, 1);
    write_all(STDOUT_FILENO, "\r\x1b[0K\r\n", 7);
    ed->scroll_region = false;
    ed->output_cursor_saved = false;
    ed->term_rows = ed->term_cols = 0;
    ed->output_bottom = ed->prompt_row = 0;
    ed->reserved_rows = 0;
    ed->output_at_scroll_boundary = false;
}

/* Start linenoise in nonblocking mode and install the status footer. */
static int editor_start(agent_editor *ed, const char *prompt,
                        const char *status, const char *initial) {
    char *input = xmalloc(AGENT_INPUT_INITIAL_BUFLEN);
    snprintf(ed->prompt, sizeof(ed->prompt), "%s", prompt);
    snprintf(ed->status, sizeof(ed->status), "%s", status ? status : "");
    bool had_scroll_region = ed->scroll_region;
    bool use_scroll_region = editor_configure_scroll_region(ed);
    if (use_scroll_region) {
        if (had_scroll_region)
            editor_set_scroll_layout(ed, 2, true, false);
        editor_move_to_prompt_row(ed);
    }
    if (linenoiseEditStart(&ed->edit, STDIN_FILENO, STDOUT_FILENO,
                           input, AGENT_INPUT_INITIAL_BUFLEN, ed->prompt) != 0)
    {
        editor_restore_terminal_layout(ed);
        free(input);
        return -1;
    }
    bool embedded_status = agent_footer_is_multiline(ed->status);
    const char *status_start = stdout_is_tty() && !embedded_status ?
        AGENT_STATUS_STYLE_START : "";
    const char *status_end = stdout_is_tty() && ed->status[0] ?
        AGENT_STATUS_STYLE_END : "";
    linenoiseEditSetStatus(&ed->edit, ed->status,
                           status_start, status_end);
    linenoiseEditSetLayoutCallback(&ed->edit, editor_linenoise_layout_changed, ed);
    if (isatty(ed->edit.ifd) || getenv("LINENOISE_ASSUME_TTY")) {
        linenoiseHide(&ed->edit);
        linenoiseShow(&ed->edit);
    }
    ed->input = input;
    ed->edit.buflen_max = AGENT_INPUT_MAX_BUFLEN;
    ed->active = true;
    if (set_nonblock(STDIN_FILENO, true, &ed->old_stdin_flags) != 0)
        ed->old_stdin_flags = -1;
    if (initial && initial[0]) linenoiseEditInsert(&ed->edit, initial, strlen(initial));
    ed->hidden = false;
    ed->output_line_open = false;
    ed->prompt_below_output = false;
    ed->output_col = 0;
    ed->output_pending_wrap = false;
    ed->output_utf8_len = 0;
    ed->output_escape = 0;
    ed->output_zwj = ed->output_regional = false;
    ed->output_glyph_width = 0;
    ed->cpr_len = 0;
    ed->paste_open = false;
    ed->paste_start_pending = false;
    ed->paste_tail_len = 0;
    return 0;
}

/* Stop the live editor and restore stdin flags. */
static void editor_stop(agent_editor *ed) {
    if (!ed->active) return;
    if (ed->deferred_output.len)
        editor_write_scroll_output_preserve_prompt(ed, NULL, 0, true);
    /* q36-agent treats linenoise as a live input widget, not as persistent
     * command scrollback.  Clear it before shutdown so submitting a line and
     * immediately reopening the editor does not leave the accepted
     * prompt+input duplicated above the fresh prompt. */
    if (!ed->hidden && (isatty(ed->edit.ifd) || getenv("LINENOISE_ASSUME_TTY")))
        editor_hide(ed);
    linenoiseEditStop(&ed->edit);
    if (ed->old_stdin_flags >= 0) fcntl(STDIN_FILENO, F_SETFL, ed->old_stdin_flags);
    free(ed->edit.buf);
    ed->input = NULL;
    ed->active = false;
    ed->hidden = false;
    ed->output_line_open = false;
    ed->prompt_below_output = false;
    ed->output_col = 0;
    ed->output_pending_wrap = false;
    ed->output_utf8_len = 0;
    ed->output_escape = 0;
    ed->output_zwj = ed->output_regional = false;
    ed->output_glyph_width = 0;
    ed->cpr_len = 0;
    ed->paste_open = false;
    ed->paste_start_pending = false;
    ed->paste_tail_len = 0;
}

/* Hide the live prompt before model output is written.  In scroll-region mode
 * the output cursor was saved before the prompt was drawn, so restoring it is
 * enough to append more model/tool bytes without touching the prompt rows. */
static void editor_hide(agent_editor *ed) {
    if (!ed->active || ed->hidden) return;
    if (ed->scroll_region) {
        editor_clear_prompt_region(ed);
        editor_restore_output_cursor(ed);
        ed->hidden = true;
        return;
    }
    linenoiseHide(&ed->edit);
    if (ed->prompt_below_output) {
        editor_move_to_output_cursor(ed);
        ed->prompt_below_output = false;
    }
    ed->hidden = true;
}

/* Restore the live prompt after output.  The primary path draws it in the
 * reserved bottom rows; the fallback path keeps the older one-row-below-output
 * trick for terminals where scroll regions are unavailable. */
static void editor_show(agent_editor *ed) {
    if (!ed->active || !ed->hidden) return;
    if (ed->scroll_region) {
        editor_save_output_cursor(ed);
        editor_move_to_prompt_row(ed);
        write_all(STDOUT_FILENO, "\x1b[0m", 4);
        linenoiseShow(&ed->edit);
        ed->hidden = false;
        return;
    }
    if (ed->output_line_open) {
        write_all(STDOUT_FILENO, "\r\n", 2);
        ed->prompt_below_output = true;
    } else {
        ed->prompt_below_output = false;
    }
    /* Model/tool output can leave SGR attributes active while it streams.
     * Redrawing linenoise always starts from normal attributes; tool rendering
     * re-emits its own color on the next streamed byte if it is still inside a
     * colored parameter. */
    write_all(STDOUT_FILENO, "\x1b[0m", 4);
    linenoiseShow(&ed->edit);
    ed->prompt_dirty = ed->status_dirty = false;
    ed->last_prompt_redraw_time = now_sec();
    ed->hidden = false;
}

static void editor_update_prompt(agent_editor *ed, const char *prompt) {
    if (strcmp(ed->prompt, prompt)) ed->prompt_dirty = true;
    snprintf(ed->prompt, sizeof(ed->prompt), "%s", prompt);
    ed->edit.prompt = ed->prompt;
    ed->edit.plen = strlen(ed->prompt);
}

static void editor_update_status(agent_editor *ed, const char *status) {
    if (strcmp(ed->status, status ? status : "")) ed->status_dirty = true;
    snprintf(ed->status, sizeof(ed->status), "%s", status ? status : "");
    bool embedded_status = agent_footer_is_multiline(ed->status);
    const char *status_start = stdout_is_tty() && !embedded_status ?
        AGENT_STATUS_STYLE_START : "";
    const char *status_end = stdout_is_tty() && ed->status[0] ?
        AGENT_STATUS_STYLE_END : "";
    linenoiseEditSetStatus(&ed->edit, ed->status,
                           status_start, status_end);
}

static void editor_redraw_visible_prompt(agent_editor *ed) {
    if (!ed->active || !ed->scroll_region) return;
    linenoiseBeginUpdate(STDOUT_FILENO);
    editor_clear_prompt_region(ed);
    editor_move_to_prompt_row(ed);
    write_all(STDOUT_FILENO, "\x1b[0m", 4);
    linenoiseShow(&ed->edit);
    ed->prompt_dirty = ed->status_dirty = false;
    ed->last_prompt_redraw_time = now_sec();
    linenoiseEndUpdate();
}

static bool editor_prompt_redraw_due(agent_editor *ed) {
    double now = now_sec();
    if (ed->last_prompt_redraw_time <= 0.0 ||
        now - ed->last_prompt_redraw_time >= AGENT_STATUS_REDRAW_INTERVAL_SEC)
    {
        return true;
    }
    return false;
}

static void editor_flush_prompt_status(agent_editor *ed, bool force) {
    if (!ed->active || ed->hidden) return;
    int rows, cols;
    if (ed->scroll_region && editor_get_terminal_size(&rows, &cols) &&
        (rows != ed->term_rows || cols != ed->term_cols)) {
        ed->edit.cols = cols;
        ed->prompt_dirty = true;
        force = true;
    }
    if (!ed->prompt_dirty && !ed->status_dirty) return;
    if (!force && !editor_prompt_redraw_due(ed)) return;
    linenoiseBeginUpdate(STDOUT_FILENO);
    if (ed->scroll_region) {
        if (ed->prompt_dirty || !linenoiseRefreshStatus(&ed->edit))
            editor_redraw_visible_prompt(ed);
    } else {
        editor_hide(ed);
        editor_show(ed);
    }
    ed->prompt_dirty = ed->status_dirty = false;
    ed->last_prompt_redraw_time = now_sec();
    linenoiseEndUpdate();
}

static void editor_set_prompt_status(agent_editor *ed, const char *prompt,
                                     const char *status) {
    if (strcmp(ed->prompt, prompt)) editor_update_prompt(ed, prompt);
    if (strcmp(ed->status, status ? status : "")) editor_update_status(ed, status);
    editor_flush_prompt_status(ed, false);
}

static bool editor_write_scroll_output_preserve_prompt(agent_editor *ed,
                                                       const char *text,
                                                       size_t len,
                                                       bool settle_boundary) {
    agent_input_buf_append(&ed->deferred_output, text, len);
    if (!ed->deferred_output.len) return false;

    agent_editor predicted = *ed;
    editor_note_output(&predicted, ed->deferred_output.ptr,
                       ed->deferred_output.len);
    if ((predicted.output_utf8_len || predicted.output_escape) && settle_boundary) {
        if (predicted.output_utf8_len) {
            ed->deferred_output.len -= predicted.output_utf8_len;
            agent_input_buf_append(&ed->deferred_output, "\xef\xbf\xbd", 3);
        } else {
            while (ed->deferred_output.len &&
                   ed->deferred_output.ptr[--ed->deferred_output.len] != 0x1b) {}
        }
        predicted = *ed;
        editor_note_output(&predicted, ed->deferred_output.ptr, ed->deferred_output.len);
    }
    bool at_boundary = predicted.output_pending_wrap;
    if (predicted.output_utf8_len || predicted.output_escape) return false;
    /* DECSC/DECRC does not reliably preserve pending auto-wrap.  Keep a chunk
     * that ends at the margin until the next content can trigger the wrap in
     * the same terminal write. */
    if (at_boundary && !settle_boundary) return false;

    linenoiseBeginUpdate(STDOUT_FILENO);
    editor_restore_output_cursor(ed);
    editor_write_terminal_text(ed->deferred_output.ptr,
                               ed->deferred_output.len);
    editor_note_output(ed, ed->deferred_output.ptr,
                       ed->deferred_output.len);
    if (at_boundary) {
        /* ESC 7/8 does not preserve a terminal's pending auto-wrap flag.  At
         * the end of a turn, settle it explicitly before saving the cursor. */
        write_all(STDOUT_FILENO, "\r\n", 2);
        ed->output_col = 0;
        ed->output_line_open = false;
        ed->output_pending_wrap = false;
    }
    agent_input_buf_free(&ed->deferred_output);
    editor_save_output_cursor(ed);
    write_all(STDOUT_FILENO, "\x1b[0m", 4);
    editor_move_to_prompt_cursor(ed);
    linenoiseEndUpdate();
    ed->output_at_scroll_boundary = true;
    return true;
}

/* Serialize async model/tool output with linenoise.  This is the central
 * terminal contract.  In scroll-region mode the live prompt stays painted:
 * output is appended in the upper scroll area, then the cursor is returned to
 * linenoise's remembered prompt position.  The fallback path still hides and
 * redraws because it has no protected prompt rows. */
static void editor_write_async(agent_editor *ed, const char *text, size_t len,
                               const char *prompt, const char *status,
                               bool force_show) {
    if (ed->scroll_region && ed->active && !ed->hidden &&
        (len || ed->deferred_output.len)) {
        editor_flush_prompt_status(ed, false);
        bool prompt_changed = strcmp(ed->prompt, prompt) != 0;
        bool status_changed = strcmp(ed->status, status ? status : "") != 0;

        linenoiseBeginUpdate(STDOUT_FILENO);
        editor_write_scroll_output_preserve_prompt(ed, text, len, force_show);
        if (prompt_changed) editor_update_prompt(ed, prompt);
        if (status_changed) editor_update_status(ed, status);
        editor_flush_prompt_status(ed, force_show);
        linenoiseEndUpdate();
        return;
    }

    editor_hide(ed);
    if (len) {
        editor_write_terminal_text(text, len);
        if (ed->scroll_region) ed->output_at_scroll_boundary = true;
        if (!ed->scroll_region) {
            if (text[len - 1] == '\n' || text[len - 1] == '\r') {
                ed->output_col = 0;
                ed->output_line_open = false;
            } else {
                int col = 0;
                if (editor_query_cursor(ed, &col)) {
                    int cols = ed->edit.cols > 0 ? (int)ed->edit.cols : 80;
                    ed->output_col = col > 0 ? col - 1 : 0;
                    ed->output_line_open = true;
                    if (ed->output_col + 1 >= cols) {
                        write_all(STDOUT_FILENO, "\r\n", 2);
                        ed->output_col = 0;
                    }
                } else {
                    editor_note_output(ed, text, len);
                }
            }
        }
    }
    if (ed->active) {
        editor_update_prompt(ed, prompt);
        editor_update_status(ed, status);
        /* In scroll-region mode this saves the current output cursor and
         * redraws linenoise in the fixed prompt rows.  In fallback mode it may
         * put the prompt below an unfinished generated line. */
        if (force_show || len) editor_show(ed);
    }
}

/* Ctrl+C while idle is an edit-cancel key, not an exit key.  Clear the real
 * linenoise buffer so stale text cannot be submitted later, then leave a short
 * visible hint about the explicit EOF exit path. */
static void editor_cancel_input_with_hint(agent_editor *ed,
                                          const char *prompt,
                                          const char *status) {
    if (!ed->active) return;
    if (ed->hidden) editor_show(ed);
    linenoiseEditClear(&ed->edit);
    const char *msg = stdout_is_tty() ?
        "\x1b[1;33mpress Ctrl+D to exit\x1b[0m\n" :
        "press Ctrl+D to exit\n";
    editor_write_async(ed, msg, strlen(msg), prompt, status, true);
}

static void runtime_help(void) {
    puts("Commands:");
    puts("  /connect HOST PORT [KEY [MODEL]]  Use a Chat Completions server at /v1.");
    puts("  /connect BASE_URL MODEL [KEY]     Send this chat on the next request.");
    puts("  /connect     Return to the last endpoint. Use - for no key or @Q36_API_KEY.");
    puts("  /local [GGUF]  Return to local inference. Specify a file if started with --api.");
    puts("  /help        Show this help.");
    puts("  /save        Save the current session.");
    puts("  /compact     Compact the current session context now.");
    puts("  /list        List saved sessions.");
    puts("  /switch SHA  Load a saved session and show recent history.");
    puts("  /del SHA     Delete a saved session.");
    puts("  /strip SHA   Strip KV payload; /switch rebuilds it by prefill.");
    puts("  /history [N] Show N recent user turns from the current session.");
    puts("  /power N     Set GPU duty cycle percentage, 1..100.");
    puts("  /loop [auto|1|2|3] Show or choose passes through the looped layers (needs --loop-file).");
    puts("  /loop-escaping [on|off] Show or change automatic thinking loop recovery.");
    puts("  /hints on|off Enable or disable brief programming hints; starts off.");
    puts("  /steer [F]   Show or set FFN steering for subsequent tokens.");
    puts("  /new         Start a fresh session from the system prompt.");
    puts("  /quit, /exit Exit.");
    puts("  Ctrl+C       Interrupt generation; clear edited text.");
    puts("  Tab          Cycle the model's supported thinking levels at an empty idle prompt.");
    puts("  Enter        Queue text while the agent is busy.");
    puts("  Ctrl+X       Edit the first queued prompt.");
    puts("  ESC          Interrupt and send queued prompt immediately.");
    puts("  Ctrl+D       Exit from an empty prompt.");
}

static void agent_format_ctx_size(int ctx_size, char *buf, size_t len) {
    if (ctx_size >= 1000) {
        if (ctx_size % 1000 == 0) snprintf(buf, len, "%dk", ctx_size / 1000);
        else snprintf(buf, len, "%.1fk", (double)ctx_size / 1000.0);
    } else {
        snprintf(buf, len, "%d", ctx_size);
    }
}

static void agent_format_welcome_banner(const agent_config *cfg,
                                        char *buf, size_t len) {
    char ctx[32];
    agent_format_ctx_size(cfg->gen.ctx_size, ctx, sizeof(ctx));
    if (stdout_is_tty()) {
        snprintf(buf, len,
                 "\x1b[1;97mQuark\x1b[1;95mStar\x1b[0m 🔮 Agent, context %s tokens\n\n",
                 ctx);
    } else {
        snprintf(buf, len, "QuarkStar Agent, context %s tokens\n\n", ctx);
    }
}

static void editor_write_welcome_banner(agent_editor *editor,
                                        const agent_config *cfg,
                                        const char *prompt,
                                        const char *statusline) {
    char banner[256];
    agent_format_welcome_banner(cfg, banner, sizeof(banner));
    editor_write_async(editor, banner, strlen(banner), prompt, statusline, true);
}

/* Initialize the worker, cache directory, sysprompt checkpoint path, trace file,
 * and model thread.  After this returns, all Q36 session mutation happens on
 * the worker thread. */
static int agent_worker_init(agent_worker *w, q36_engine *engine, agent_config *cfg) {
    memset(w, 0, sizeof(*w));
    w->engine = engine;
    w->cfg = cfg;
    agent_set_profile(w,engine,cfg);
    w->wake_fd[0] = -1;
    w->wake_fd[1] = -1;
    pthread_mutex_init(&w->mu, NULL);
    pthread_cond_init(&w->cond, NULL);
    w->status.state = AGENT_WORKER_IDLE;
    w->active = true;
    if (pipe(w->wake_fd) != 0) return -1;
    int old_flags;
    set_nonblock(w->wake_fd[0], true, &old_flags);
    set_nonblock(w->wake_fd[1], true, &old_flags);
    if (cfg->api_base) {
        if (!api_open(w, cfg->api_base, cfg->engine.model_path, getenv("Q36_API_KEY"))) return -1;
        w->status.api = true;
        api_usage(w);
    } else if (q36_session_create(&w->session, engine, cfg->gen.ctx_size) != 0) {
        fprintf(stderr, "q36-agent: session backend is required\n");
        return -1;
    }
    if (w->session) q36_session_enable_inkling_disk_cache(w->session);
    w->cache_dir = agent_default_cache_dir();
    if (!agent_mkdir_p(w->cache_dir)) {
        fprintf(stderr, "q36-agent: failed to create %s: %s\n",
                w->cache_dir, strerror(errno));
        return -1;
    }
    q36_web_config web_cfg = {
        .home_dir = getenv("HOME"),
        .port = 9333,
        .confirm = agent_web_confirm,
        .confirm_privdata = w,
        .log = agent_web_log,
        .log_privdata = w,
        .cancel = agent_web_cancel,
        .cancel_privdata = w,
    };
    w->web = q36_web_create(&web_cfg);
    if (cfg->gen.trace_path && cfg->gen.trace_path[0]) {
        w->trace = fopen(cfg->gen.trace_path, "ab");
        if (!w->trace) {
            fprintf(stderr, "q36-agent: failed to open trace %s: %s\n",
                    cfg->gen.trace_path, strerror(errno));
            return -1;
        }
    }
    if (pthread_create(&w->thread, NULL, worker_main, w) != 0) return -1;
    return 0;
}

/* Shut down the worker and release owned resources, including any live bash
 * process groups. */
static void agent_worker_free(agent_worker *w) {
    worker_stop(w);
    if (w->thread) pthread_join(w->thread, NULL);
    agent_bash_jobs_free(w);
    q36_web_free(w->web);
    q36_session_free(w->session);
    api_free(w->connection);
    if (w->local_path) {
        q36_engine_close(w->engine);
        free(w->local_path);
    }
    q36_tokens_free(&w->transcript);
    agent_worker_images_clear(w);
    free(w->cache_dir);
    free(w->sysprompt_path);
    free(w->session_title);
    free(w->loop_task);
    free(w->legacy_session_path_to_delete);
    free(w->queued_user_drain_text);
    if (w->wake_fd[0] >= 0) close(w->wake_fd[0]);
    if (w->wake_fd[1] >= 0) close(w->wake_fd[1]);
    chatlog_close(&w->chatlog);
    if (w->trace) fclose(w->trace);
    free(w->cmd_text);
    free(w->out);
    pthread_cond_destroy(&w->cond);
    pthread_mutex_destroy(&w->mu);
}

typedef enum {
    AGENT_YES_NO_AUTO_NONE,
    AGENT_YES_NO_AUTO_NO,
    AGENT_YES_NO_AUTO_YES,
} agent_yes_no_auto;

typedef struct {
    int timeout_sec;
    agent_yes_no_auto timeout_answer;
} agent_yes_no_options;

static const char *agent_yes_no_auto_name(agent_yes_no_auto answer) {
    switch (answer) {
    case AGENT_YES_NO_AUTO_NO: return "no";
    case AGENT_YES_NO_AUTO_YES: return "yes";
    default: return "";
    }
}

static void agent_clear_password(void *ptr, size_t len) {
    volatile unsigned char *p = ptr;
    while (len--) *p++ = 0;
}

/* This reader deliberately bypasses linenoise, history, and the prompt queue.
 * The only destination for its input is the command's private terminal. */
static bool agent_prompt_password(agent_worker *w,
                                   const agent_password_request *request) {
    struct termios saved, raw, child;
    if (tcgetattr(STDIN_FILENO, &saved) != 0) return false;
    raw = saved;
    cfmakeraw(&raw);
    if (tcsetattr(STDIN_FILENO, TCSAFLUSH, &raw) != 0) return false;

    printf("\r\nPassword for bash job %d (input hidden; Ctrl+C cancels)\r\n",
           request->job_id);
    for (const char *p = request->prompt; *p; p++) {
        if (*p == '\n') putchar('\r');
        putchar(*p);
    }
    fflush(stdout);

    char password[1024] = {0};
    size_t len = 0;
    bool ok = false;
    while (now_sec() < request->deadline && !worker_should_interrupt(w) &&
           !agent_sigint) {
        struct pollfd pfd[2] = {
            {.fd = STDIN_FILENO, .events = POLLIN},
            {.fd = request->fd, .events = 0},
        };
        int rc = poll(pfd, 2, 100);
        if (rc < 0 && errno == EINTR) continue;
        if (rc < 0 || (pfd[0].revents & (POLLHUP | POLLERR | POLLNVAL)) ||
            (pfd[1].revents & (POLLHUP | POLLERR | POLLNVAL))) break;
        if (tcgetattr(request->fd, &child) != 0 || (child.c_lflag & ECHO)) break;
        if (!(pfd[0].revents & POLLIN)) continue;
        unsigned char c;
        if (read(STDIN_FILENO, &c, 1) != 1) break;
        if (c == 3 || c == 4 || c == 27) break;
        if (c == '\r' || c == '\n') {
            password[len++] = '\n';
            size_t sent = 0;
            while (sent < len) {
                ssize_t n = write(request->fd, password + sent, len - sent);
                if (n < 0 && errno == EINTR) continue;
                if (n <= 0) break;
                sent += (size_t)n;
            }
            ok = sent == len;
            break;
        }
        if (c == 127 || c == 8) {
            if (len) {
                do { len--; } while (len && (password[len] & 0xc0) == 0x80);
            }
        } else if (c == 21) {
            len = 0;
        } else if (c >= 32 && len + 1 < sizeof(password)) {
            password[len++] = c;
        }
    }
    agent_clear_password(password, sizeof(password));
    /* Discard input following Enter/cancellation so a pasted secret suffix
     * cannot become a chat message when the editor resumes. */
    tcsetattr(STDIN_FILENO, TCSAFLUSH, &saved);
    printf("\n%s", ok ? "" : "Password entry cancelled.\n");
    fflush(stdout);
    return ok;
}

static int editor_prompt_password(agent_editor *editor, agent_worker *w,
                                   const agent_password_request *request,
                                   const char *prompt, const char *status) {
    char *saved_input = NULL;
    if (editor->active && editor->edit.buf && editor->edit.len)
        saved_input = xstrndup(editor->edit.buf, editor->edit.len);
    editor_stop(editor);
    editor_restore_terminal_layout(editor);
    bool ok = agent_prompt_password(w, request);
    worker_answer_password(w, ok);
    int rc = editor_start(editor, prompt, status, saved_input);
    free(saved_input);
    return rc;
}

/* Shared y/n prompt.  By default it blocks forever like the historical helper;
 * callers that cannot safely stall the agent can request an automatic answer
 * after timeout_sec seconds. */
static bool agent_prompt_yes_no_ex(const char *prompt,
                                   const agent_yes_no_options *opts,
                                   bool *timed_out) {
    char buf[32];
    int timeout_sec = opts ? opts->timeout_sec : 0;
    agent_yes_no_auto auto_answer = opts ?
        opts->timeout_answer : AGENT_YES_NO_AUTO_NONE;
    bool use_timeout = timeout_sec > 0 && auto_answer != AGENT_YES_NO_AUTO_NONE;
    double deadline = use_timeout ? now_sec() + timeout_sec : 0.0;

    if (timed_out) *timed_out = false;
    for (;;) {
        printf("%s", prompt);
        if (use_timeout) {
            int rem = (int)(deadline - now_sec() + 0.999);
            if (rem < 0) rem = 0;
            printf("[auto-%s in %ds] ", agent_yes_no_auto_name(auto_answer), rem);
        }
        fflush(stdout);
        if (use_timeout) {
            double rem_sec = deadline - now_sec();
            if (rem_sec <= 0.0) {
                if (timed_out) *timed_out = true;
                printf("\n");
                return auto_answer == AGENT_YES_NO_AUTO_YES;
            }
            struct pollfd pfd = {.fd = STDIN_FILENO, .events = POLLIN};
            int timeout_ms = (int)(rem_sec * 1000.0) + 1;
            int rc;
            do {
                rc = poll(&pfd, 1, timeout_ms);
            } while (rc < 0 && errno == EINTR);
            if (rc == 0) {
                if (timed_out) *timed_out = true;
                printf("\n");
                return auto_answer == AGENT_YES_NO_AUTO_YES;
            }
            if (rc < 0) return false;
        }
        /* stdin may be in non-blocking mode (set by editor_start).
         * Temporarily switch to blocking so fgets can wait for input. */
        int saved_flags = fcntl(STDIN_FILENO, F_GETFL, 0);
        if (saved_flags >= 0 && (saved_flags & O_NONBLOCK)) {
            fcntl(STDIN_FILENO, F_SETFL, saved_flags & ~O_NONBLOCK);
        }
        bool got_line = fgets(buf, sizeof(buf), stdin) != NULL;
        if (saved_flags >= 0 && (saved_flags & O_NONBLOCK)) {
            fcntl(STDIN_FILENO, F_SETFL, saved_flags);
        }
        if (!got_line) return false;
        char *p = buf;
        while (*p == ' ' || *p == '\t') p++;
        if (*p == 'y' || *p == 'Y') return true;
        if (*p == 'n' || *p == 'N') return false;
    }
}

static bool agent_prompt_yes_no(const char *prompt) {
    return agent_prompt_yes_no_ex(prompt, NULL, NULL);
}

/* A native save needs the API suffix in the local model's format. Keep
 * the API selected so that saving does not change the next turn. */
static bool agent_save_interactive(agent_worker *w, char *err, size_t cap) {
#ifdef Q36_AGENT_CURL
    if (w->api) {
        if (!w->engine || !api_import(w, err, cap)) return false;
        bool ok = agent_worker_save_session(w, err, cap);
        w->api = w->connection;
        w->status.api = true;
        api_usage(w);
        return ok;
    }
#endif
    return agent_worker_save_session(w, err, cap);
}

/* Ask before discarding a dirty user session.  Fresh sessions that contain only
 * the system prompt are deliberately ignored. */
static bool agent_maybe_save_before_leaving_session(agent_worker *w) {
    if (!agent_worker_needs_save(w)) return true;
    if (!agent_prompt_yes_no("Save current session? (y/n) ")) return true;
    char err[160] = {0};
    if (agent_save_interactive(w, err, sizeof(err))) return true;
    printf("save failed: %s\n", err);
    return agent_prompt_yes_no("Continue anyway? (y/n) ");
}

typedef enum {
    AGENT_EXIT_CANCEL,
    AGENT_EXIT_CLEAN,
    AGENT_EXIT_NOW,
} agent_exit_save_result;

/* Process exit is different from /new or /switch: once the terminal is already
 * restored, declining the save can terminate immediately and let the OS reclaim
 * model/runtime resources instead of waiting for orderly teardown. */
static agent_exit_save_result agent_maybe_save_before_exiting(agent_worker *w) {
    worker_pause(w);
    if (w->api && !w->engine) return AGENT_EXIT_CLEAN;
    if (!agent_worker_needs_save(w)) return AGENT_EXIT_CLEAN;
    if (!agent_prompt_yes_no("Save current session? (y/n) ")) return AGENT_EXIT_NOW;
    char err[160] = {0};
    if (agent_save_interactive(w, err, sizeof(err))) return AGENT_EXIT_CLEAN;
    printf("save failed: %s\n", err);
    if (agent_prompt_yes_no("Continue anyway? (y/n) ")) return AGENT_EXIT_NOW;
    worker_resume(w);
    return AGENT_EXIT_CANCEL;
}

/* ============================================================================
 * Interactive Runtime Loop
 * ============================================================================
 */

static void agent_noninteractive_marker(const char *msg) {
    write_all(STDERR_FILENO, msg, strlen(msg));
    write_all(STDERR_FILENO, "\n", 1);
}

static int agent_read_stdin_available(agent_input_buf *in, bool *eof) {
    char buf[4096];
    for (;;) {
        ssize_t n = read(STDIN_FILENO, buf, sizeof(buf));
        if (n > 0) {
            agent_input_buf_append(in, buf, (size_t)n);
            continue;
        }
        if (n == 0) {
            *eof = true;
            return 0;
        }
        if (errno == EINTR) continue;
        if (errno == EAGAIN || errno == EWOULDBLOCK) return 0;
        perror("q36-agent: read stdin");
        return -1;
    }
}

/* Headless mode is intentionally just another front-end for the same worker.
 * With -p/--prompt it is a one-shot execution.  Without -p it becomes a small
 * stdin protocol: announce readiness on stderr, collect bytes until stdin has
 * been quiet for 200 ms, submit that buffer as one prompt, and keep reading so
 * later input can be queued while the model is still working. */
static int run_agent_non_interactive(q36_engine *engine, agent_config *cfg) {
    agent_worker worker;
    if (agent_worker_init(&worker, engine, cfg) != 0) return 1;

    const bool one_shot = cfg->gen.prompt != NULL;
    bool one_shot_submitted = false;
    bool stdin_eof = false;
    bool waiting_announced = false;
    bool stdin_nonblock = false;
    int old_stdin_flags = 0;
    agent_input_buf input = {0};
    agent_prompt_queue queue = {0};
    double quiet_deadline = 0.0;
    int rc = 0;

    if (!one_shot) {
        if (set_nonblock(STDIN_FILENO, true, &old_stdin_flags) != 0) {
            perror("q36-agent: nonblocking stdin");
            agent_worker_free(&worker);
            return 1;
        }
        stdin_nonblock = true;
    }

    while (true) {
        bool initialized = worker_is_initialized(&worker, NULL);
        bool idle = worker_is_idle(&worker);

        if (one_shot && !one_shot_submitted && initialized) {
            if (worker_submit(&worker, cfg->gen.prompt))
                one_shot_submitted = true;
            idle = false;
        }

        if (!one_shot && queue.len && idle) {
            char *queued = agent_prompt_queue_take_all(&queue);
            if (worker_submit(&worker, queued)) {
                idle = false;
            } else {
                agent_prompt_queue_push_front(&queue, queued);
                queued = NULL;
            }
            free(queued);
        }

        if (!one_shot && initialized && idle && !queue.len &&
            input.len == 0 && !stdin_eof && !waiting_announced)
        {
            agent_noninteractive_marker("+QUARKSTAR_WAITING");
            waiting_announced = true;
        }

        int timeout_ms = -1;
        if (!one_shot && input.len > 0) {
            double rem = quiet_deadline - now_sec();
            timeout_ms = rem <= 0.0 ? 0 : (int)(rem * 1000.0) + 1;
        }

        struct pollfd pfd[2];
        int nfds = 0;
        int wake_idx = nfds;
        pfd[nfds++] = (struct pollfd){.fd = worker.wake_fd[0], .events = POLLIN};
        int stdin_idx = -1;
        if (!one_shot && initialized && !stdin_eof) {
            stdin_idx = nfds;
            pfd[nfds++] = (struct pollfd){.fd = STDIN_FILENO, .events = POLLIN};
        }

        int prc = poll(pfd, (nfds_t)nfds, timeout_ms);
        if (prc < 0) {
            if (errno == EINTR) continue;
            perror("q36-agent: poll");
            rc = 1;
            break;
        }
        if (pfd[wake_idx].revents & POLLIN) drain_wake_fd(worker.wake_fd[0]);
        if (stdin_idx >= 0 && (pfd[stdin_idx].revents & (POLLIN | POLLHUP))) {
            size_t old_len = input.len;
            if (agent_read_stdin_available(&input, &stdin_eof) != 0) {
                rc = 1;
                break;
            }
            if (input.len != old_len) {
                quiet_deadline = now_sec() + 0.200;
                waiting_announced = false;
            }
        }

        char *out = NULL;
        size_t out_len = 0;
        agent_status st = {0};
        worker_consume(&worker, &out, &out_len, &st);
        if (out && out_len) {
            write_all(STDOUT_FILENO, out, out_len);
            fflush(stdout);
        }
        free(out);

        if (worker_take_queued_user_drain_request(&worker)) {
            char *queued = agent_prompt_queue_take_all(&queue);
            worker_answer_queued_user_drain(&worker, queued);
        }

        if (st.state == AGENT_WORKER_ERROR) {
            fprintf(stderr, "q36-agent: %s\n",
                    st.error[0] ? st.error : "worker error");
            rc = 1;
            break;
        }

        if (!one_shot && input.len > 0 &&
            (stdin_eof || now_sec() >= quiet_deadline))
        {
            char *prompt = agent_input_buf_take(&input);
            if (worker_is_idle(&worker) && queue.len == 0) {
                if (!worker_submit(&worker, prompt)) {
                    agent_prompt_queue_push(&queue, prompt);
                    agent_noninteractive_marker("+QUARKSTAR_QUEUED");
                }
            } else {
                agent_prompt_queue_push(&queue, prompt);
                agent_noninteractive_marker("+QUARKSTAR_QUEUED");
            }
            free(prompt);
            waiting_announced = false;
        }

        if (one_shot && one_shot_submitted && worker_is_idle(&worker)) break;
        if (!one_shot && stdin_eof && input.len == 0 &&
            queue.len == 0 && worker_is_idle(&worker))
            break;
    }

    /* Drain anything published between the final status transition and the
     * loop exit.  This keeps stdout complete without adding another protocol. */
    char *out = NULL;
    size_t out_len = 0;
    worker_consume(&worker, &out, &out_len, NULL);
    if (out && out_len) {
        write_all(STDOUT_FILENO, out, out_len);
        fflush(stdout);
    }
    free(out);

    if (stdin_nonblock) fcntl(STDIN_FILENO, F_SETFL, old_stdin_flags);
    agent_input_buf_free(&input);
    agent_prompt_queue_free(&queue);
    agent_worker_free(&worker);
    return rc;
}

/* Main UI loop.  poll() multiplexes stdin with the worker wake pipe; all
 * terminal writes go through editor_write_async() so linenoise, status footer,
 * model output, and tool output never race each other. */
static int run_agent(q36_engine *engine, agent_config *cfg) {
    agent_worker worker;
    if (agent_worker_init(&worker, engine, cfg) != 0) return 1;

    char hist[PATH_MAX];
    const char *home = getenv("HOME");
    if (!home || !home[0]) home = ".";
    snprintf(hist, sizeof(hist), "%s/.q36_agent_history", home);
    /* The agent uses ANSI scroll regions when possible: model/tool output
     * scrolls above the live linenoise prompt and status footer, so streaming
     * tokens do not require repainting the bottom rows.  Terminals without
     * scroll-region support fall back to the older prompt-below-output path. */
    linenoiseSetMultiLine(1);
    linenoiseHistorySetMaxLen(512);
    linenoiseHistoryLoad(hist);
    agent_completion_worker = &worker;
    linenoiseSetCompletionCallback(agent_switch_completion_callback);

    agent_status st;
    worker_get_status(&worker, &st);
    char prompt[160];
    char statusline[4096];
    build_prompt_text(&st, prompt, sizeof(prompt));
    build_footer_text(&st, NULL, 80, statusline, sizeof(statusline));

    agent_editor editor = {0};
    agent_prompt_queue queue = {0};
    if (editor_start(&editor, prompt, statusline, NULL) != 0) {
        fprintf(stderr, "q36-agent: failed to start line editor\n");
        agent_worker_free(&worker);
        return 1;
    }
    editor_write_welcome_banner(&editor, cfg, prompt, statusline);

    char *initial_pending = cfg->gen.prompt && cfg->gen.prompt[0] ?
                            xstrdup(cfg->gen.prompt) : NULL;

    bool running = true;
    bool exit_save_handled = false;
    bool show_welcome_after_restart = false;
    bool force_status_redraw_after_restart = false;
    char *restore_line = NULL;
resume_editor:
    while (running) {
        /* If a bash child process changed the terminal mode (e.g., from raw
         * to cooked), restore raw mode so linenoise continues to work. */
        if (worker_check_raw_mode_restore(&worker)) {
            linenoiseRestoreRawMode();
        }
        struct pollfd pfd[2] = {
            {.fd = STDIN_FILENO, .events = POLLIN},
            {.fd = worker.wake_fd[0], .events = POLLIN},
        };
        int timeout = (!editor.paste_open && !editor.paste_start_pending &&
                       linenoiseEditQueuedInput(&editor.edit) > 0) ? 0 : 100;
        int rc = poll(pfd, 2, timeout);
        if (rc < 0 && errno != EINTR) break;

        if (agent_sigint) {
            agent_sigint = 0;
            if (worker_is_idle(&worker)) {
                editor_cancel_input_with_hint(&editor, prompt, statusline);
            } else {
                worker_interrupt(&worker);
            }
        }

        if (rc > 0 && (pfd[0].revents & POLLIN)) editor_read_stdin(&editor);

        /* Linenoise runs the terminal in raw mode, so Ctrl+C normally arrives
         * as byte 3 instead of SIGINT.  Handle it before worker output is
         * drained and repainted; otherwise a busy decoding stream can leave the
         * interrupt waiting behind a large terminal-output backlog. */
        if (editor_take_queued_byte(&editor, 3)) { /* Ctrl+C */
            if (!worker_is_idle(&worker)) {
                worker_interrupt(&worker);
            } else {
                editor_cancel_input_with_hint(&editor, prompt, statusline);
            }
        }

        while (!editor.paste_open && !editor.paste_start_pending &&
            editor.edit.len == 0 &&
            editor.edit.queued_input_pos < editor.edit.queued_input_len &&
            editor.edit.queued_input[editor.edit.queued_input_pos] == '\t' &&
            worker_is_idle(&worker))
        {
            editor_take_queued_byte(&editor, '\t');
            pthread_mutex_lock(&worker.mu);
            if (!worker.api) agent_cycle_think_mode(&worker);
            agent_wake_locked(&worker);
            pthread_mutex_unlock(&worker.mu);
        }

        if (rc > 0 && (pfd[1].revents & POLLIN)) drain_wake_fd(worker.wake_fd[0]);

        char *out = NULL;
        size_t out_len = 0;
        worker_consume(&worker, &out, &out_len, &st);
        build_prompt_text(&st, prompt, sizeof(prompt));
        int footer_cols = editor.edit.cols > 0 ? (int)editor.edit.cols : 80;
        build_footer_text(&st, &queue, footer_cols, statusline, sizeof(statusline));
        if ((out && out_len) || editor.deferred_output.len) {
            bool force_show = st.state == AGENT_WORKER_IDLE ||
                              st.state == AGENT_WORKER_ERROR ||
                              st.state == AGENT_WORKER_STOPPED;
            editor_write_async(&editor, out, out_len, prompt, statusline, force_show);
        } else {
            editor_set_prompt_status(&editor, prompt, statusline);
            editor_flush_prompt_status(&editor, st.state == AGENT_WORKER_IDLE ||
                                       st.state == AGENT_WORKER_ERROR || st.state == AGENT_WORKER_STOPPED);
            if (editor.hidden && (st.state == AGENT_WORKER_IDLE ||
                                  st.state == AGENT_WORKER_ERROR ||
                                  st.state == AGENT_WORKER_STOPPED))
                editor_show(&editor);
        }
        if (st.state == AGENT_WORKER_ERROR && st.error[0]) {
            char msg[320];
            int n = snprintf(msg, sizeof(msg), "\nq36-agent: %s\n", st.error);
            editor_write_async(&editor, msg, n > 0 ? (size_t)n : 0,
                               prompt, statusline, true);
            pthread_mutex_lock(&worker.mu);
            worker.status.state = AGENT_WORKER_IDLE;
            worker.status.prefill_tps = 0.0;
            worker.status.greedy_sampling = false;
            worker.status.error[0] = '\0';
            pthread_mutex_unlock(&worker.mu);
        }
        free(out);

        if (worker_take_queued_user_drain_request(&worker)) {
            char *echo = agent_prompt_queue_take_all_echo(&queue);
            char *queued = agent_prompt_queue_take_all(&queue);
            if (echo) {
                build_footer_text(&st, &queue, footer_cols, statusline, sizeof(statusline));
                editor_write_async(&editor, echo, strlen(echo), prompt, statusline, true);
                free(echo);
            }
            worker_answer_queued_user_drain(&worker, queued);
            continue;
        }

        agent_password_request password_request;
        if (worker_take_password_request(&worker, &password_request)) {
            if (editor_prompt_password(&editor, &worker, &password_request,
                                       prompt, statusline) != 0) break;
            continue;
        }

        char web_approval_msg[256];
        if (worker_take_web_approval_request(&worker, web_approval_msg,
                                             sizeof(web_approval_msg)))
        {
            char *saved_input = NULL;
            if (editor.active && editor.edit.buf && editor.edit.len)
                saved_input = xstrndup(editor.edit.buf, editor.edit.len);
            editor_stop(&editor);
            editor_restore_terminal_layout(&editor);
            agent_yes_no_options approval_opts = {
                .timeout_sec = 30,
                .timeout_answer = AGENT_YES_NO_AUTO_NO,
            };
            bool approval_timed_out = false;
            bool allow = agent_prompt_yes_no_ex(web_approval_msg,
                                                &approval_opts,
                                                &approval_timed_out);
            worker_answer_web_approval(&worker, allow,
                approval_timed_out ? "browser start approval timed out" : NULL);
            worker_get_status(&worker, &st);
            build_prompt_text(&st, prompt, sizeof(prompt));
            int restart_cols = editor.edit.cols > 0 ? (int)editor.edit.cols : 80;
            build_footer_text(&st, &queue, restart_cols, statusline, sizeof(statusline));
            editor_start(&editor, prompt, statusline, saved_input);
            free(saved_input);
            continue;
        }

        if (initial_pending && worker_is_idle(&worker)) {
            if (worker_submit(&worker, initial_pending)) {
                free(initial_pending);
                initial_pending = NULL;
            }
        }

        if (!initial_pending && queue.len && worker_is_idle(&worker)) {
            char *echo = agent_prompt_queue_take_all_echo(&queue);
            char *queued = agent_prompt_queue_take_all(&queue);
            if (worker_submit(&worker, queued)) {
                linenoiseHistoryAdd(queued);
                linenoiseHistorySave(hist);
                build_footer_text(&st, &queue, footer_cols, statusline, sizeof(statusline));
                if (echo)
                    editor_write_async(&editor, echo, strlen(echo), prompt, statusline, true);
            } else {
                agent_prompt_queue_push_front(&queue, queued);
                queued = NULL;
            }
            free(echo);
            free(queued);
        }

        if (queue.len && editor_take_queued_byte(&editor, 24)) { /* Ctrl+X */
            char *queued = agent_prompt_queue_pop(&queue);
            editor_replace_input(&editor, queued);
            worker_get_status(&worker, &st);
            build_prompt_text(&st, prompt, sizeof(prompt));
            footer_cols = editor.edit.cols > 0 ? (int)editor.edit.cols : 80;
            build_footer_text(&st, &queue, footer_cols, statusline, sizeof(statusline));
            editor_set_prompt_status(&editor, prompt, statusline);
            free(queued);
        }
        if (queue.len && !worker_is_idle(&worker) && editor_take_bare_escape(&editor)) {
            worker_interrupt(&worker);
        }

        if (!editor.paste_open && !editor.paste_start_pending &&
            linenoiseEditQueuedInput(&editor.edit) > 0)
        {
            if (editor.hidden) {
                /* A user key while the model is in the middle of a partial
                 * output line means the prompt must become visible again. End
                 * the model line explicitly; otherwise linenoise would redraw
                 * on top of generated text. */
                editor_show(&editor);
            }
            errno = 0;
            char *line = linenoiseEditFeed(&editor.edit);
            if (line == linenoiseEditMore) {
                /* Still editing. */
            } else if (!line) {
                if (errno == EAGAIN) {
                    if (!worker_is_idle(&worker)) {
                        worker_interrupt(&worker);
                    } else {
                        editor_cancel_input_with_hint(&editor, prompt, statusline);
                    }
                } else {
                    running = false;
                }
            } else {
                char *cmd = line;
                while (*cmd == ' ' || *cmd == '\t' || *cmd == '\r' || *cmd == '\n') cmd++;
                char *end = cmd + strlen(cmd);
                while (end > cmd && (end[-1] == ' ' || end[-1] == '\t' || end[-1] == '\r' || end[-1] == '\n')) end--;
                *end = '\0';

                bool was_below_output = editor.prompt_below_output;
                bool had_output_line_open = editor.output_line_open;
                int saved_output_col = editor.output_col;
                editor_stop(&editor);
                bool busy = !worker_is_idle(&worker);
                if (!cmd[0]) {
                    /* Empty input: just reopen the editor. */
                } else if (!strcmp(cmd, "/help")) {
                    runtime_help();
                } else if (agent_slash_command_with_args(cmd, "/connect") ||
                           agent_slash_command_with_args(cmd, "/local")) {
                    bool connect = cmd[1] == 'c';
                    char *arg = cmd + (connect ? 8 : 6);
                    arg += strspn(arg, " \t");
                    if (busy || queue.len || initial_pending) {
                        puts("Wait for the current turn and queued prompts to finish before switching.");
                    } else if (connect) api_connect(&worker, arg);
                    else api_local(&worker, arg);
                } else if (worker.api && !busy && !strcmp(cmd, "/new")) {
                    if (!worker.engine || agent_maybe_save_before_leaving_session(&worker))
                        api_new(&worker);
                } else if (worker.api && agent_slash_command_known(cmd) &&
                           strcmp(cmd, "/compact") && strcmp(cmd, "/quit") && strcmp(cmd, "/exit") &&
                           !agent_slash_command_with_args(cmd, "/loop-escaping") &&
                           (strcmp(cmd, "/save") || busy || !worker.engine)) {
                    puts("This command requires local inference. Use /local to return.");
                } else if (!strcmp(cmd, "/save")) {
                    if (busy) {
                        worker_request_save(&worker);
                        printf("save scheduled at next safe point\n");
                    } else {
                        char err[160] = {0};
                        if (!agent_save_interactive(&worker, err, sizeof(err)))
                            printf("save failed: %s\n", err);
                    }
                } else if (!strcmp(cmd, "/compact")) {
                    worker_request_compact(&worker);
                    if (busy)
                        printf("compaction scheduled at next safe point\n");
                } else if (!strcmp(cmd, "/list")) {
                    agent_worker_list_sessions(&worker);
                } else if (!strncmp(cmd, "/power", 6) &&
                           (cmd[6] == '\0' || cmd[6] == ' ' || cmd[6] == '\t')) {
                    char *arg = cmd + 6;
                    while (*arg == ' ' || *arg == '\t') arg++;
                    if (!arg[0]) {
                        printf("usage: /power <1..100>\n");
                    } else {
                        int power = 0;
                        if (!parse_power_percent(arg, &power)) {
                            printf("usage: /power <1..100>\n");
                        } else {
                            worker_request_power(&worker, power);
                        }
                    }
                } else if (agent_slash_command_with_args(cmd, "/loop")) {
                    char *arg = cmd + strlen("/loop");
                    while (*arg == ' ' || *arg == '\t') arg++;
                    if (busy || had_output_line_open) putchar('\n');
                    int passes = 0;
                    if (!q36_engine_has_loop(worker.engine)) {
                        printf("/loop needs --loop-file\n");
                    } else if (*arg && !q36_parse_loop(arg, &passes)) {
                        printf("usage: /loop [auto|1|2|3]\n");
                    } else {
                        pthread_mutex_lock(&worker.mu);
                        if (*arg) worker.cfg->loop_passes = passes;
                        passes = worker.cfg->loop_passes;
                        pthread_mutex_unlock(&worker.mu);
                        if (passes) printf("loop passes %d from the next reply\n", passes);
                        else printf("loop passes auto\n");
                    }
                    fflush(stdout);
                    editor_save_output_cursor(&editor);
                    was_below_output = false;
                } else if (agent_slash_command_with_args(cmd, "/loop-escaping")) {
                    char *arg = cmd + strlen("/loop-escaping");
                    while (*arg == ' ' || *arg == '\t') arg++;
                    if (busy || had_output_line_open) putchar('\n');
                    bool enabled = false;
                    if (*arg && !agent_parse_on_off(arg, &enabled)) {
                        printf("usage: /loop-escaping [on|off]\n");
                    } else {
                        pthread_mutex_lock(&worker.mu);
                        if (*arg) worker.cfg->loop_escaping = enabled;
                        enabled = worker.cfg->loop_escaping;
                        pthread_mutex_unlock(&worker.mu);
                        printf("loop escaping %s\n", enabled ? "on" : "off");
                    }
                    fflush(stdout);
                    editor_save_output_cursor(&editor);
                    was_below_output = false;
                } else if (agent_slash_command_with_args(cmd, "/hints")) {
                    char *arg = cmd + strlen("/hints");
                    while (*arg == ' ' || *arg == '\t') arg++;
                    bool enabled;
                    if (!agent_parse_on_off(arg, &enabled)) {
                        printf("usage: /hints on|off\n");
                    } else {
                        pthread_mutex_lock(&worker.mu);
                        worker.hints.enabled = enabled;
                        pthread_mutex_unlock(&worker.mu);
                        printf("hints %s (applies at the next conversation boundary)\n",
                               enabled ? "on" : "off");
                    }
                } else if (!strncmp(cmd, "/steer", 6) &&
                           (cmd[6] == '\0' || cmd[6] == ' ' || cmd[6] == '\t')) {
                    if (busy) {
                        printf("command requires the model to be idle: %s\n", cmd);
                    } else {
                        char *arg = cmd + 6;
                        while (*arg == ' ' || *arg == '\t') arg++;
                        if (!arg[0]) {
                            printf("Steering FFN: %g.\n",
                                   (double)q36_session_directional_steering_ffn(
                                       worker.session));
                        } else {
                            float scale = 0.0f;
                            if (!parse_steering_level(arg, &scale)) {
                                printf("usage: /steer <-100..100>\n");
                            } else if (q36_session_set_directional_steering_ffn(
                                           worker.session, scale) == 0) {
                                worker.cfg->engine.directional_steering_ffn = scale;
                                printf("Steering FFN: %g.\n", (double)scale);
                            }
                        }
                    }
                } else if (cmd[0] == '/' && !agent_slash_command_known(cmd)) {
                    ssize_t ignored = write(STDOUT_FILENO, "\a", 1);
                    (void)ignored;
                    restore_line = xstrdup(cmd);
                } else if (cmd[0] == '/' && busy) {
                    printf("command requires the model to be idle: %s\n", cmd);
                } else if (!strcmp(cmd, "/quit") || !strcmp(cmd, "/exit")) {
                    /* Stop the editor so raw mode and non-blocking stdin are
                     * disabled before we prompt the user.  Then restore the
                     * ANSI scroll region too; AGENT_EXIT_NOW exits directly. */
                    editor_stop(&editor);
                    editor_restore_terminal_layout(&editor);
                    agent_exit_save_result exit_save =
                        agent_maybe_save_before_exiting(&worker);
                    if (exit_save == AGENT_EXIT_NOW) {
                        exit(0);
                    } else if (exit_save == AGENT_EXIT_CLEAN) {
                        exit_save_handled = true;
                        running = false;
                    }
                } else if (!strcmp(cmd, "/new")) {
                    editor_restore_terminal_layout(&editor);
                    if (agent_maybe_save_before_leaving_session(&worker)) {
                        char err[160] = {0};
                        if (!agent_worker_reset_to_sysprompt(&worker, err, sizeof(err))) {
                            printf("new session failed: %s\n", err);
                        } else {
                            show_welcome_after_restart = true;
                        }
                    }
                } else if (!strncmp(cmd, "/switch", 7) &&
                           (cmd[7] == '\0' || cmd[7] == ' ' || cmd[7] == '\t')) {
                    char *arg = cmd + 7;
                    while (*arg == ' ' || *arg == '\t') arg++;
                    if (!arg[0]) {
                        printf("usage: /switch <sha-prefix>\n");
                    } else {
                        editor_restore_terminal_layout(&editor);
                        if (agent_maybe_save_before_leaving_session(&worker)) {
                            char *sha = arg;
                            while (*arg && *arg != ' ' && *arg != '\t') arg++;
                            if (*arg) *arg = '\0';
                            char err[160] = {0};
                            if (!agent_worker_switch_session(&worker, sha,
                                                             AGENT_HISTORY_DEFAULT_TURNS,
                                                             err, sizeof(err)))
                                printf("switch failed: %s\n", err);
                            else
                                force_status_redraw_after_restart = true;
                        }
                    }
                } else if (!strncmp(cmd, "/del", 4) &&
                           (cmd[4] == '\0' || cmd[4] == ' ' || cmd[4] == '\t')) {
                    char *arg = cmd + 4;
                    while (*arg == ' ' || *arg == '\t') arg++;
                    if (!arg[0]) {
                        printf("usage: /del <sha-prefix>\n");
                    } else {
                        char *sha_arg = arg;
                        while (*arg && *arg != ' ' && *arg != '\t') arg++;
                        if (*arg) *arg = '\0';
                        char sha[41] = {0};
                        char err[160] = {0};
                        if (agent_worker_delete_session(&worker, sha_arg,
                                                        sha, err, sizeof(err)))
                            printf("deleted session %.8s\n", sha);
                        else
                            printf("delete failed: %s\n", err);
                    }
                } else if (!strncmp(cmd, "/strip", 6) &&
                           (cmd[6] == '\0' || cmd[6] == ' ' || cmd[6] == '\t')) {
                    char *arg = cmd + 6;
                    while (*arg == ' ' || *arg == '\t') arg++;
                    if (!arg[0]) {
                        printf("usage: /strip <sha-prefix>\n");
                    } else {
                        char *sha_arg = arg;
                        while (*arg && *arg != ' ' && *arg != '\t') arg++;
                        if (*arg) *arg = '\0';
                        char sha[41] = {0};
                        uint32_t tokens = 0;
                        char err[160] = {0};
                        if (agent_worker_strip_session(&worker, sha_arg,
                                                       sha, &tokens,
                                                       err, sizeof(err)))
                            printf("stripped session %.8s (%u tokens)\n",
                                   sha, tokens);
                        else
                            printf("strip failed: %s\n", err);
                    }
                } else if (!strncmp(cmd, "/history", 8) &&
                           (cmd[8] == '\0' || cmd[8] == ' ' || cmd[8] == '\t')) {
                    char *arg = cmd + 8;
                    while (*arg == ' ' || *arg == '\t') arg++;
                    int history_turns = arg[0] ?
                        agent_parse_int_default(arg, AGENT_HISTORY_DEFAULT_TURNS,
                                                1, AGENT_HISTORY_MAX_TURNS) :
                        AGENT_HISTORY_DEFAULT_TURNS;
                    char err[160] = {0};
                    if (!agent_worker_show_history(&worker, history_turns,
                                                   err, sizeof(err)))
                        printf("history failed: %s\n", err);
                } else if (busy) {
                    agent_prompt_queue_push(&queue, cmd);
                } else {
                    linenoiseHistoryAdd(cmd);
                    linenoiseHistorySave(hist);
                    if (worker_submit(&worker, cmd)) {
                        agent_echo_user_prompt(cmd);
                    } else {
                        restore_line = xstrdup(cmd);
                    }
                }
                linenoiseFree(line);

                if (running) {
                    worker_get_status(&worker, &st);
                    build_prompt_text(&st, prompt, sizeof(prompt));
                    int restart_cols = editor.edit.cols > 0 ? (int)editor.edit.cols : 80;
                    build_footer_text(&st, &queue, restart_cols, statusline, sizeof(statusline));
                    editor_start(&editor, prompt, statusline, restore_line);
                    if (!editor.scroll_region && was_below_output) {
                        editor.output_line_open = had_output_line_open;
                        editor.prompt_below_output = was_below_output;
                        editor.output_col = saved_output_col;
                    }
                    if (show_welcome_after_restart) {
                        editor_write_welcome_banner(&editor, cfg, prompt, statusline);
                        show_welcome_after_restart = false;
                    }
                    if (force_status_redraw_after_restart) {
                        editor_write_async(&editor, "", 0, prompt, statusline, true);
                        force_status_redraw_after_restart = false;
                    }
                    free(restore_line);
                    restore_line = NULL;
                }
            }
        }
    }

    editor_stop(&editor);
    editor_restore_terminal_layout(&editor);
    if (!exit_save_handled) {
        agent_exit_save_result exit_save =
            agent_maybe_save_before_exiting(&worker);
        if (exit_save == AGENT_EXIT_NOW) exit(0);
        if (exit_save == AGENT_EXIT_CANCEL) {
            running = true;
            editor_start(&editor, prompt, statusline, NULL);
            goto resume_editor;
        }
    }
    free(initial_pending);
    free(restore_line);
    agent_prompt_queue_free(&queue);
    linenoiseSetCompletionCallback(NULL);
    agent_completion_worker = NULL;
    agent_worker_free(&worker);
    return 0;
}

#ifndef Q36_AGENT_TEST_NO_MAIN
int main(int argc, char **argv) {
    agent_config cfg = parse_options(argc, argv);
    char workdir[PATH_MAX] = {0};
    if (cfg.chdir_path) {
        struct stat st;
        if (!agent_expand_home_path(cfg.chdir_path, workdir, sizeof(workdir))) {
            fprintf(stderr, "q36-agent: failed to chdir to %s: path is too long\n",
                    cfg.chdir_path);
            return 1;
        }
        if (stat(workdir, &st) != 0) {
            fprintf(stderr, "q36-agent: failed to chdir to %s: %s\n",
                    cfg.chdir_path, strerror(errno));
            return 1;
        }
        if (!S_ISDIR(st.st_mode)) {
            fprintf(stderr, "q36-agent: failed to chdir to %s: not a directory\n",
                    cfg.chdir_path);
            return 1;
        }
    }
    q36_engine *engine = NULL;
    cfg.engine.context_size = cfg.gen.ctx_size;
    if (!cfg.api_base && q36_engine_open(&engine, &cfg.engine) != 0) return 1;
    if (q36_engine_is_muse(engine) && !cfg.gen.think_mode_set) cfg.gen.think_mode = Q36_THINK_XHIGH;
    cfg.gen.think_mode = q36_model_think_mode(engine, cfg.gen.think_mode);
    agent_resolve_thinking_config(&cfg, q36_engine_is_qwen38(engine));
    if (cfg.chdir_path) {
        if (chdir(workdir) != 0) {
            fprintf(stderr, "q36-agent: failed to chdir to %s: %s\n",
                    cfg.chdir_path, strerror(errno));
            q36_engine_close(engine);
            return 1;
        }
    }
    if (engine) log_context_memory(engine, cfg.engine.backend,
                       cfg.gen.ctx_size,
                       cfg.engine.prefill_chunk);

    struct sigaction old_int;
    struct sigaction sa;
    memset(&sa, 0, sizeof(sa));
    sigemptyset(&sa.sa_mask);
    sa.sa_handler = agent_sigint_handler;
    bool sigint_installed = !cfg.non_interactive &&
        sigaction(SIGINT, &sa, &old_int) == 0;

    int rc = cfg.non_interactive ?
        run_agent_non_interactive(engine, &cfg) :
        run_agent(engine, &cfg);

    if (sigint_installed) sigaction(SIGINT, &old_int, NULL);
    q36_engine_close(engine);
    q36_prompt_prefix_free(&cfg.gen.prefix);
    return rc;
}
#endif
