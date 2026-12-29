#include "q36.h"
#include "q36_distributed.h"
#include "q36_prompt_prefix.h"
#include "linenoise.h"
#include "q36_ssd.h"

/* q36 CLI.
 *
 * One-shot mode builds a single Qwen chat prompt and exits.  Interactive
 * mode keeps a rendered token transcript plus one q36_session, so follow-up
 * turns reuse the live Vulkan KV checkpoint just like the server does.  The CLI
 * deliberately keeps policy here and leaves graph/cache mechanics inside the
 * engine API. */

#include <ctype.h>
#include <errno.h>
#include <limits.h>
#include <math.h>
#include <signal.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdarg.h>
#include <time.h>
#include <unistd.h>

enum { CLI_PERPLEXITY_PREFIX = 32 };

typedef struct {
    const char *prompt;
    const char *system;
    const char *inject;
    int steering_fade;
    int loop_passes, loop_switch_max;
    q36_prompt_prefix prefix;
    int n_predict;
    int ctx_size;
    q36_sampling_options sampling;
    uint64_t seed;
    bool mtp_opportunistic;
    bool dump_tokens;
    const char *dump_logprobs_path;
    int dump_logprobs_top_k;
    const char *perplexity_file;
    bool perplexity_all;
    q36_think_mode think_mode;
    bool think_mode_set;
    bool head_test;
    bool first_token_test;
    bool vulkan_graph_test;
    bool vulkan_graph_full_test;
    bool vulkan_graph_prompt_test;
} cli_generation_options;

typedef struct {
    q36_engine_options engine;
    cli_generation_options gen;
    char *prompt_owned;
    bool disable_loop_escaping;
    bool inspect;
} cli_config;

static volatile sig_atomic_t cli_interrupted;

static void cli_sigint_handler(int sig) {
    (void)sig;
    cli_interrupted = 1;
}

static bool cli_interrupt_requested(void) {
    return cli_interrupted != 0;
}

static void cli_interrupt_clear(void) {
    cli_interrupted = 0;
}

static void usage(FILE *fp) {
    fprintf(fp,
        "Usage: q36 [(-p PROMPT | --prompt-file FILE)] [options]\n"
        "\n"
        "Invocation modes:\n"
        "  q36\n"
        "      Start the interactive chat prompt with a session backend: q36>\n"
        "  q36 -p TEXT\n"
        "      Run one prompt and exit.\n"
        "  q36 --prompt-file FILE\n"
        "      Run one prompt read from FILE and exit. Useful for long prompts.\n"
        "  q36 --perplexity-file FILE\n"
        "      Score raw text and print log perplexity (avg_nll) and perplexity (ppl).\n"
        "      Use the first 32 tokens as context, then score up to -n more within --ctx.\n"
        "  --perplexity-all\n"
        "      Continue across windows with 32 tokens of overlap. An explicit -n caps\n"
        "      the total number of targets. Default: score the rest of the file.\n"
        "\n"
        "Model and runtime:\n"
        "  -m, --model FILE\n"
        "      GGUF model path. Default: " Q36_DEFAULT_MODEL_PATH "\n"
        "  --mtp [FILE]\n"
        "      Use a Muse DFlash2, Inkling DSpark or Qwen MTP head. Omit FILE for embedded Qwen MTP.\n"
        "  --prefix-file FILE\n"
        "      Preload complete USER:/ASSISTANT: conversation pairs.\n"
        "  --vision FILE\n"
        "      Vision projector matching the loaded model (Vulkan).\n"
        "  --mtp-draft N\n"
        "      Maximum MTP block size. Default: 8. Qwen4 uses pairs or a matching passage.\n"
        "  --mtp-opportunistic\n"
        "      Sample block boundaries and accept greedy tails. Default with --mtp.\n"
        "      This changes the sampling distribution at positive temperature.\n"
        "  --no-mtp-opportunistic\n"
        "      Sample every token at positive temperature; keep greedy MTP.\n"
        "  --mtp-margin F\n"
        "      Minimum recursive-draft confidence. Default: 0 (adaptive depth)\n"
        "  -c, --ctx N\n"
        "      Context size allocated for the session. Default: 32768\n"
        "  -ctk, --cache-type-k TYPE\n"
        "      Use f16, q8_0 or q4_0 keys across all layers.\n"
        "  -ctv, --cache-type-v TYPE\n"
        "      Use f16, q8_0 or q4_0 values across all layers.\n"
        "      Omit both flags for model-specific KV on resident Vulkan.\n"
        "      Resident Metal defaults to q8_0/q4_0, CPU and SSD streaming to f16/f16.\n"
        "  --metal | --vulkan\n"
        "      Use Metal on Apple Silicon or Vulkan on Linux/BC-250.\n"
        "  --cpu\n"
        "      Use the CPU reference/debug backend. Not recommended for normal inference.\n"
        "  --backend NAME\n"
        "      Select backend explicitly: metal, vulkan, or cpu.\n"
        "  -t, --threads N\n"
        "      CPU helper threads for host-side or reference work.\n"
        "  --lora FILE\n"
        "      Apply a Qwen4-35B-A3B attention LoRA GGUF.\n"
        "  --lora-scale F\n"
        "      Multiply the adapter's own strength. Default: 1\n"
        "  --loop-file FILE\n"
        "      Load looped-qwen4 weights that repeat Qwen4-35B-A3B's middle layers.\n"
        "  --loop auto|1|2|3\n"
        "      Let the model choose 1 or 3 passes per task, or fix them. Default: 1\n"
        "  --loop-switch-max N\n"
        "      Longest prompt auto may read again to change passes. Default: 16000\n"
        "  --dir-steering-file FILE\n"
        "      Load one hidden-width f32 direction per model layer.\n"
        "  --dir-steering-ffn F\n"
        "      Apply steering after FFN outputs: y -= F*v*dot(v,y). Default with file: 1\n"
        "  --dir-steering-attn F\n"
        "      Apply steering after attention outputs. Default: 0\n"
        "  --dir-steering-fade N\n"
        "      Reduce FFN steering to zero over the first N generated tokens of each reply.\n"
        "  --inject TEXT\n"
        "      Start each reply with TEXT, inside reasoning when thinking is enabled.\n"
        "  --warm-weights\n"
        "      Touch mapped tensor pages before generation. Slower startup, fewer first-use stalls.\n"
        "  --ssd-streaming\n"
        "      Keep routed expert tensors on SSD and stream them into a RAM cache.\n"
        "  --ssd-streaming-cold\n"
        "      Start SSD streaming with an empty expert cache.\n"
        "  --ssd-streaming-cache-experts N|SIZEGB\n"
        "      Expert cache budget as a count or GiB value, e.g. 8 or 20GB.\n"
        "  --ssd-streaming-full-layers N\n"
        "      Keep the first N routed layers fully resident.\n"
        "  --ssd-streaming-preload-experts N\n"
        "      Preload the first N experts into the SSD streaming cache.\n"
        "  --simulate-used-memory SIZEGB\n"
        "      Reduce automatic SSD cache planning by pretending SIZEGB is already used.\n"
        "  --prefill-chunk N\n"
        "      Override prompt prefill chunk size. Default: auto (resident Metal resolves to 1024).\n"
        "\n"
        "Prompt and generation:\n"
        "  -p, --prompt TEXT\n"
        "      Prompt to generate from.\n"
        "  --prompt-file FILE\n"
        "      Read the prompt text from FILE.\n"
        "  -sys, --system TEXT\n"
        "      System prompt. Empty string disables the default. Default: You are a helpful assistant\n"
        "  --no-loop-escaping\n"
        "      Disable automatic recovery from repeated reasoning.\n"
        "  -n, --tokens N\n"
        "      Maximum tokens to generate. Default: 50000\n"
        "  --temp F\n"
        "      Sampling temperature. 0 is greedy/deterministic. Default: loaded model\n"
        "  --top-k N\n"
        "      Keep only the top-k logits before sampling. 0 disables the cap. Default: loaded model\n"
        "  --top-p F\n"
        "      Nucleus sampling probability. 1 disables it. Default: loaded model\n"
        "  --min-p F\n"
        "      Drop tokens below a minimum relative probability floor. Default: loaded model\n"
        "  --presence-penalty F\n"
        "      Subtract F once for each distinct output token. Range: -2 to 2.\n"
        "  --seed N\n"
        "      Sampling seed for reproducible non-greedy runs. Default: time-based\n"
        "  --think-minimal | --think-low | --think-medium | --think | --think-xhigh\n"
        "      Select reasoning effort. The default is high.\n"
        "  --think-max\n"
        "      Use xhigh on Qwen4 and Inkling. Qwen3.x Think Max requires at least 98304 context tokens.\n"
        "  --nothink\n"
        "      Request direct replies and hide native Inkling reasoning.\n"
        "\n"
        "Interactive commands:\n"
        "  /help\n"
        "      Show interactive commands.\n"
        "  /think-minimal, /think-low, /think-medium, /think, /think-xhigh, /think-max, /nothink\n"
        "      Set the reasoning effort for subsequent turns.\n"
        "  /clear\n"
        "      Clear the current chat history and reset the KV cache.\n"
        "  /steer [F]\n"
        "      Show or set FFN steering strength for subsequent replies.\n"
        "  /ctx N\n"
        "      Recreate the interactive session with a new context size.\n"
        "  /read FILE [PROMPT]\n"
        "      Read a prompt from FILE, or submit an image with an optional PROMPT.\n"
        "  /quit, /exit\n"
        "      Leave the interactive prompt.\n"
        "  Ctrl+C\n"
        "      Stop the current generation and return to q36> without exiting.\n"
        "\n"
        "Diagnostics:\n"
        "  --inspect\n"
        "      Load the model and print a summary only.\n"
        "  --dump-tokens\n"
        "      Tokenize -p/--prompt-file exactly as written, then exit without inference.\n"
        "  --dump-logprobs FILE\n"
        "      Write greedy continuation top-logprobs as JSON without printing text.\n"
        "  --logprobs-top-k N\n"
        "      Number of local alternatives stored by --dump-logprobs. Default: 20\n"
        "  --head-test\n"
        "      Run the output HC/logits head after the CPU slice.\n"
        "  --first-token-test\n"
        "      Run an exact CPU whole-model pass for the first prompt token.\n"
#ifdef Q36_METAL
        "  --metal-graph-test\n"
#else
        "  --vulkan-graph-test\n"
#endif
        "      Compare first GPU-resident graph stages with CPU.\n"
#ifdef Q36_METAL
        "  --metal-graph-full-test\n"
#else
        "  --vulkan-graph-full-test\n"
#endif
        "      Run the GPU-resident self-token graph across all layers.\n"
#ifdef Q36_METAL
        "  --metal-graph-prompt-test\n"
#else
        "  --vulkan-graph-prompt-test\n"
#endif
        "      Compare CPU and GPU graph logits for the full prompt.\n"
        "\n"
        "Normal CLI commands:\n"
        "  ./q36\n"
        "  ./q36 -p \"Scrivi una storia su una papera scansafatiche\"\n"
        "  ./q36 --think-max --prompt-file prompt.txt --ctx 98304\n"
        "\n"
        "Notes:\n"
        "  The CLI keeps KV cache state across interactive turns on session backends.\n"
        "  CPU mode supports interactive chat too, but it is a slow reference/debug path.\n"
        "  Long added input is processed with batched prefill; short continuations use decode.\n"
        "  Startup prints the extra context-buffer memory for the selected context size.\n"
        "\n"
        "  -h, --help\n"
        "      Show this help.\n");
}

static int parse_int(const char *s, const char *opt) {
    char *end = NULL;
    long v = strtol(s, &end, 10);
    if (s[0] == '\0' || *end != '\0' || v <= 0 || v > INT32_MAX) {
        fprintf(stderr, "q36: invalid value for %s: %s\n", opt, s);
        exit(2);
    }
    return (int)v;
}

static int parse_nonnegative_int(const char *s, const char *opt) {
    char *end = NULL;
    long v = strtol(s, &end, 10);
    if (s[0] == '\0' || *end != '\0' || v < 0 || v > INT32_MAX) {
        fprintf(stderr, "q36: invalid value for %s: %s\n", opt, s);
        exit(2);
    }
    return (int)v;
}

static uint64_t parse_u64(const char *s, const char *opt) {
    char *end = NULL;
    unsigned long long v = strtoull(s, &end, 10);
    if (s[0] == '\0' || *end != '\0' || v == 0) {
        fprintf(stderr, "q36: invalid value for %s: %s\n", opt, s);
        exit(2);
    }
    return (uint64_t)v;
}

static float parse_float_range(const char *s, const char *opt, float min, float max) {
    char *end = NULL;
    float v = strtof(s, &end);
    if (s[0] == '\0' || *end != '\0' || !isfinite(v) || v < min || v > max) {
        fprintf(stderr, "q36: invalid value for %s: %s\n", opt, s);
        exit(2);
    }
    return v;
}

static q36_backend parse_backend(const char *s) {
    if (!strcmp(s, "metal")) return Q36_BACKEND_METAL;
    if (!strcmp(s, "vulkan")) return Q36_BACKEND_VULKAN;
    if (!strcmp(s, "cpu")) return Q36_BACKEND_CPU;
    fprintf(stderr, "q36: invalid backend: %s\n", s);
    fprintf(stderr, "q36: valid backends are: metal, vulkan, cpu\n");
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

static void log_context_memory(q36_backend backend, int ctx_size,
                               uint32_t prefill_chunk,
                               q36_kv_cache_type cache_type_k,
                               q36_kv_cache_type cache_type_v) {
    q36_context_memory m = q36_context_memory_estimate_configured(
            backend, ctx_size, prefill_chunk, cache_type_k, cache_type_v);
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

static bool is_rendered_chat_prompt(const char *prompt);

static q36_think_mode cli_effective_think_mode(const cli_generation_options *gen) {
    return q36_think_mode_for_context(gen->think_mode, gen->ctx_size);
}

static q36_think_mode cli_prompt_think_mode(const cli_generation_options *gen) {
    q36_think_mode mode = cli_effective_think_mode(gen);
    if (is_rendered_chat_prompt(gen->prompt)) return mode;
    bool thinking = q36_think_mode_enabled(mode);
    q36_chat_apply_thinking_control(gen->system, &thinking);
    q36_chat_apply_thinking_control(gen->prompt, &thinking);
    if (!thinking) return Q36_THINK_NONE;
    return mode == Q36_THINK_NONE ? Q36_THINK_HIGH : mode;
}

static bool cli_think_max_downgraded(const cli_generation_options *gen) {
    return gen->think_mode == Q36_THINK_MAX &&
           cli_effective_think_mode(gen) != Q36_THINK_MAX;
}

static void cli_warn_think_max_downgraded(const cli_generation_options *gen, const char *name) {
    if (!cli_think_max_downgraded(gen)) return;
    q36_log(stderr,
        Q36_LOG_WARNING,
        "q36: warning: %s needs --ctx >= %u; ctx=%d uses normal thinking instead\n",
        name,
        q36_think_max_min_context(),
        gen->ctx_size);
}

static double cli_now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1.0e-9;
}

static char *read_prompt_file(const char *path, bool fatal, size_t *size);

typedef struct {
    int base_tokens;
    int input_tokens;
    bool use_color;
} cli_prefill_progress;

static void cli_prefill_progress_cb(void *ud, const char *event, int current, int total) {
    (void)total;
    cli_prefill_progress *p = ud;
    if (!p || !event || strcmp(event, "prefill_chunk") || p->input_tokens <= 0) return;

    int processed = current - p->base_tokens;
    if (processed < 0) processed = 0;
    if (processed > p->input_tokens) processed = p->input_tokens;
    double pct = 100.0 * (double)processed / (double)p->input_tokens;
    if (pct > 100.0) pct = 100.0;

    if (p->use_color) {
        fputc('\r', stderr);
        q36_log(stderr,
                Q36_LOG_PREFILL,
                "processing %d input tokens: %d/%d (%.1f%%)",
                p->input_tokens,
                processed,
                p->input_tokens,
                pct);
        fputs("\x1b[K", stderr);
        if (processed >= p->input_tokens) fputc('\n', stderr);
    } else {
        fprintf(stderr,
                "processing %d input tokens: %d/%d (%.1f%%)\n",
                p->input_tokens,
                processed,
                p->input_tokens,
                pct);
    }
    fflush(stderr);
}

static bool is_rendered_chat_prompt(const char *prompt) {
    return prompt &&
           (!strncmp(prompt, "<|im_start|>", strlen("<|im_start|>")) ||
            !strncmp(prompt, "<|endoftext|>", strlen("<|endoftext|>")));
}

typedef struct {
    q36_engine *engine;
    FILE *fp;
    bool format_thinking;
    bool in_think;
    q36_chat_stream chat;
    bool color_open;
    bool use_color;
    bool last_output_newline;
    char pending[16];
    size_t pending_len;
} token_printer;

static bool bytes_has_prefix(const char *p, size_t n, const char *prefix) {
    size_t plen = strlen(prefix);
    return n >= plen && memcmp(p, prefix, plen) == 0;
}

static bool bytes_is_partial_prefix(const char *p, size_t n, const char *prefix) {
    size_t plen = strlen(prefix);
    return n < plen && memcmp(prefix, p, n) == 0;
}

static void token_printer_set_grey(token_printer *p) {
    if (p->use_color && !p->color_open) {
        fputs("\x1b[90m", p->fp);
        p->color_open = true;
    }
}

static void token_printer_reset_color(token_printer *p) {
    if (p->use_color && p->color_open) {
        fputs("\x1b[0m", p->fp);
        p->color_open = false;
    }
}

static void token_printer_write_char(token_printer *p, char c) {
    if (p->in_think) token_printer_set_grey(p);
    fputc((unsigned char)c, p->fp);
    p->last_output_newline = c == '\n';
}

static void repl_chat_append_assistant_suffix(q36_engine *engine, q36_tokens *tokens) {
    const int eos = q36_token_eos(engine);
    q36_tokens_push(tokens, eos);

    size_t len = 0;
    char *text = q36_token_text(engine, eos, &len);
    const bool qwen_im_end = text && len == strlen("<|im_end|>") &&
                             memcmp(text, "<|im_end|>", len) == 0;
    free(text);

    if (!qwen_im_end) return;

    q36_tokens newline = {0};
    q36_tokenize_text(engine, "\n", &newline);
    for (int i = 0; i < newline.len; i++) q36_tokens_push(tokens, newline.v[i]);
    q36_tokens_free(&newline);
}

static void token_printer_process(token_printer *p, const char *text, size_t len, bool finish) {
    const char *think_open = "<think>";
    const char *think_close = "</think>";
    size_t total = p->pending_len + len;
    char *buf = malloc(total ? total : 1);
    if (!buf) return;
    if (p->pending_len) memcpy(buf, p->pending, p->pending_len);
    if (len) memcpy(buf + p->pending_len, text, len);
    p->pending_len = 0;

    size_t i = 0;
    while (i < total) {
        const char *cur = buf + i;
        const size_t rem = total - i;
        if (bytes_has_prefix(cur, rem, think_open)) {
            p->in_think = true;
            i += strlen(think_open);
            continue;
        }
        if (bytes_has_prefix(cur, rem, think_close)) {
            p->in_think = false;
            token_printer_reset_color(p);
            if (!p->last_output_newline) {
                fputc('\n', p->fp);
                p->last_output_newline = true;
            }
            i += strlen(think_close);
            continue;
        }
        if (!finish && cur[0] == '<' &&
            (bytes_is_partial_prefix(cur, rem, think_open) ||
             bytes_is_partial_prefix(cur, rem, think_close)))
        {
            if (rem < sizeof(p->pending)) {
                memcpy(p->pending, cur, rem);
                p->pending_len = rem;
            }
            break;
        }
        token_printer_write_char(p, cur[0]);
        i++;
    }

    free(buf);
}

static void token_printer_finish(token_printer *p) {
    if (p->format_thinking) {
        token_printer_process(p, NULL, 0, true);
        token_printer_reset_color(p);
    }
    fflush(p->fp);
}

static void generation_done(void *ud) {
    token_printer *p = ud;
    token_printer_finish(p);
    if (!p->last_output_newline) {
        fputc('\n', p->fp);
        p->last_output_newline = true;
    }
    fflush(p->fp);
}

static void token_printer_write_text(token_printer *p, const char *text, size_t len) {
    if (p->format_thinking) {
        token_printer_process(p, text, len, false);
    } else if (len) {
        fwrite(text, 1, len, p->fp);
        p->last_output_newline = text[len - 1] == '\n';
    }
}

static void print_generated_token(void *ud, int token) {
    token_printer *p = ud;
    size_t len = 0;
    char *text = q36_chat_stream_text(p->engine, token, p->format_thinking, &p->chat, &len);
    token_printer_write_text(p, text, len);
    fflush(p->fp);
    free(text);
}

static void append_injection(q36_engine *engine, q36_tokens *out, q36_think_mode mode, const char *text) {
    if (!text) return;
    if (q36_engine_is_muse(engine))
        q36_tokenize_rendered_chat(engine, mode == Q36_THINK_NONE ?
                " to=user<|message|>" : " to=self<|message|>", out);
    q36_tokenize_rendered_chat(engine, text, out);
}

static void build_prompt(q36_engine *engine, const cli_generation_options *gen, q36_tokens *out) {
    bool inkling = q36_engine_is_inkling(engine);
    const char *prompt = gen->prompt;
    bool rendered = inkling ? prompt && (
        !strncmp(prompt,"<|message_system|>",18) || !strncmp(prompt,"<|message_user|>",16) ||
        !strncmp(prompt,"<|message_model|>",17) || !strncmp(prompt,"<|message_tool|>",16)) :
        q36_engine_is_muse(engine) ? prompt && !strncmp(prompt,"<|begin_of_text|>",17) :
        is_rendered_chat_prompt(prompt);
    if (rendered) {
        if (gen->prefix.count) {
            fprintf(stderr,"q36: --prefix-file cannot accompany an already-rendered prompt\n");
            exit(2);
        }
        q36_tokenize_rendered_chat(engine, gen->prompt, out);
    } else if (gen->prefix.count) {
        q36_think_mode mode = cli_prompt_think_mode(gen);
        q36_chat_begin_mode(engine, out, mode);
        if (mode == Q36_THINK_MAX) q36_chat_append_max_effort_prefix(engine, out);
        if (gen->system && gen->system[0])
            q36_chat_append_message(engine, out, "system", gen->system);
        q36_prompt_prefix_append(engine, out, &gen->prefix);
        q36_chat_append_message(engine, out, "user", gen->prompt ? gen->prompt : "");
        q36_chat_append_assistant_prefix(engine, out, mode);
    } else {
        q36_encode_chat_prompt(engine, gen->system, gen->prompt,
                               cli_prompt_think_mode(gen), out);
    }
    append_injection(engine, out, cli_prompt_think_mode(gen), gen->inject);
}

/* The opening belongs to prefill. The first sampled token uses the
 * original strength, then each evaluation predicts the next token. */
static int eval_generated(q36_session *s, const cli_config *cfg, int token,
                          int generated, char *err, size_t errlen) {
    int fade = cfg->gen.steering_fade;
    if (fade && generated <= fade) {
        float scale = cfg->engine.directional_steering_ffn * (fade - generated) / fade;
        if (q36_session_set_directional_steering_ffn(s, scale)) {
            snprintf(err, errlen, "cannot change FFN steering");
            return 1;
        }
    }
    return q36_session_eval(s, token, err, errlen);
}

static int decode_reply(q36_engine *engine, const cli_config *cfg, q36_session *session,
                        token_printer *printer, q36_tokens *transcript) {
    char err[160];
    if (cfg->gen.inject) {
        if (q36_engine_is_muse(engine)) {
            printer->chat.body = true;
            printer->chat.thinking = printer->format_thinking;
        }
        token_printer_write_text(printer, cfg->gen.inject, strlen(cfg->gen.inject));
        fflush(printer->fp);
    }
    int max_tokens = cfg->gen.n_predict;
    int room = q36_session_ctx(session) - q36_session_pos(session);
    if (room <= 1) max_tokens = 0;
    else if (max_tokens > room - 1) max_tokens = room - 1;

    uint64_t rng = cfg->gen.seed ? cfg->gen.seed :
        ((uint64_t)time(NULL) ^ ((uint64_t)getpid() << 32) ^ (uint64_t)clock());
    int generated = 0;
    q36_loop_guard loop = {.thinking = q36_engine_is_muse(engine) ?
        printer->chat.thinking : q36_session_in_think(session)};
    if (q36_engine_is_inkling(engine)) printer->chat.thinking = loop.thinking;
    const q36_sampling_options *o = &cfg->gen.sampling;
    q36_session_begin_sampling(session, o->presence_penalty);
    while (generated < max_tokens && !cli_interrupt_requested()) {
        int token;
        bool escape = loop.thinking && !cfg->disable_loop_escaping && generated + 1 < max_tokens &&
                      !printer->pending_len && q36_session_loop_period(session, &loop, &token);
        if (!escape) token = q36_session_sample(session, o->temperature, o->top_k, o->top_p, o->min_p, &rng);
        token = q36_session_eos_to_think_close(session, token);
        if (token == q36_token_eos(engine)) break;

        int toks[17];
        int ntok = 0;
        /* One speculative group uses a single strength. */
        if (!escape && generated >= cfg->gen.steering_fade &&
            (cfg->gen.sampling.temperature <= 0.0f || cfg->gen.mtp_opportunistic) &&
            q36_engine_mtp_draft_tokens(engine) > 1 &&
            getenv("Q36_MTP_SPEC_DISABLE") == NULL) {
            ntok = q36_session_eval_speculative_argmax(session,
                                                       token,
                                                       max_tokens - generated,
                                                       q36_token_eos(engine),
                                                       toks,
                                                       (int)(sizeof(toks) / sizeof(toks[0])),
                                                       err,
                                                       sizeof(err));
            if (ntok < 0) {
                fprintf(stderr, "q36: decode failed: %s\n", err);
                return -1;
            }
        } else {
            if (eval_generated(session, cfg, token, generated + 1, err, sizeof(err)) != 0) {
                fprintf(stderr, "q36: decode failed: %s\n", err);
                return -1;
            }
            toks[0] = token;
            ntok = 1;
        }

        bool stop = false;
        for (int j = 0; j < ntok; j++) {
            if (toks[j] == q36_token_eos(engine)) {
                stop = true;
                break;
            }
            q36_session_note_output(session, toks[j]);
            if (transcript) q36_tokens_push(transcript, toks[j]);
            print_generated_token(printer, toks[j]);
            q36_loop_note(&loop, engine, toks[j], &printer->chat);
            generated++;
            if (generated >= max_tokens) break;
        }
        if (stop) break;
    }
    return generated;
}

static int cli_loop_sync(void *session, const q36_tokens *prompt, char *err, size_t errlen) {
    return q36_session_sync(session, prompt, err, errlen);
}

static q36_loop_request cli_loop_request(const cli_generation_options *g, q36_think_mode mode, const char *task) {
    return (q36_loop_request){.requested = g->loop_passes, .switch_max = g->loop_switch_max,
        .thinking = q36_think_mode_enabled(mode), .new_message = true, .task = task};
}

static void cli_log_loop(const q36_loop_choice *c) {
    if (!c->reason) return;
    char score[64] = "";
    if (c->assessed) snprintf(score, sizeof(score), ", score %.2f in %.2fs", c->score, c->seconds);
    q36_log(stderr, Q36_LOG_TIMING, "q36: loop passes: %d (%s%s)\n", c->passes, c->reason, score);
}

static int run_sampled_generation(q36_engine *engine, const cli_config *cfg, const q36_tokens *prompt) {
    q36_session *session = NULL;
    if (q36_session_create(&session, engine, cfg->gen.ctx_size) != 0) {
        fprintf(stderr, "q36: sampled CLI generation requires a session backend\n");
        return 1;
    }

    char err[160];
    q36_think_mode think_mode = cli_prompt_think_mode(&cfg->gen);
    token_printer printer = {
        .engine = engine,
        .fp = stdout,
        .format_thinking = q36_think_mode_enabled(think_mode),
        .in_think = q36_think_mode_enabled(think_mode),
        .use_color = isatty(fileno(stdout)) != 0,
        .last_output_newline = true,
    };
    cli_prefill_progress progress = {
        .base_tokens = 0,
        .input_tokens = prompt->len,
        .use_color = q36_log_is_tty(stderr),
    };

    const double t_prefill0 = cli_now_sec();
    const q36_loop_host host = {.sync = cli_loop_sync, .ud = session};
    const q36_loop_request request = cli_loop_request(&cfg->gen, think_mode, cfg->gen.prompt);
    q36_loop_choice choice;
    int start_rc = q36_session_start_loop(session, &host, &request, 0, &choice, err, sizeof(err));
    q36_session_set_progress(session, cli_prefill_progress_cb, &progress);
    if (start_rc || q36_session_sync(session, prompt, err, sizeof(err)) != 0) {
        q36_session_set_progress(session, NULL, NULL);
        fprintf(stderr, "q36: prompt processing failed: %s\n", err);
        q36_session_free(session);
        return 1;
    }
    cli_log_loop(&choice);
    q36_session_set_progress(session, NULL, NULL);
    const double t_prefill1 = cli_now_sec();

    const double t_decode0 = cli_now_sec();
    int generated = decode_reply(engine, cfg, session, &printer, NULL);
    if (generated < 0) {
        q36_session_free(session);
        return 1;
    }
    const double t_decode1 = cli_now_sec();
    generation_done(&printer);
    if (cli_interrupt_requested()) cli_interrupt_clear();

    const double prefill_s = t_prefill1 - t_prefill0;
    const double decode_s = t_decode1 - t_decode0;
    q36_log(stderr,
            Q36_LOG_TIMING,
            "q36: prefill: %.2f t/s, generation: %.2f t/s\n",
            prefill_s > 0.0 ? (double)prompt->len / prefill_s : 0.0,
            decode_s > 0.0 ? (double)generated / decode_s : 0.0);

    q36_session_free(session);
    return 0;
}

static bool json_utf8_valid(const char *s, size_t n) {
    size_t i = 0;
    while (i < n) {
        unsigned char c = (unsigned char)s[i++];
        if (c < 0x80) continue;
        int need = 0;
        if (c >= 0xc2 && c <= 0xdf) need = 1;
        else if (c >= 0xe0 && c <= 0xef) need = 2;
        else if (c >= 0xf0 && c <= 0xf4) need = 3;
        else return false;
        if (i + (size_t)need > n) return false;
        unsigned char c1 = (unsigned char)s[i];
        if (c == 0xe0 && c1 < 0xa0) return false;
        if (c == 0xed && c1 >= 0xa0) return false;
        if (c == 0xf0 && c1 < 0x90) return false;
        if (c == 0xf4 && c1 >= 0x90) return false;
        for (int j = 0; j < need; j++) {
            unsigned char cc = (unsigned char)s[i + (size_t)j];
            if ((cc & 0xc0) != 0x80) return false;
        }
        i += (size_t)need;
    }
    return true;
}

static void json_write_string(FILE *fp, const char *s, size_t n) {
    bool valid_utf8 = json_utf8_valid(s, n);
    fputc('"', fp);
    for (size_t i = 0; i < n; i++) {
        unsigned char c = (unsigned char)s[i];
        if (c == '"' || c == '\\') {
            fputc('\\', fp);
            fputc((char)c, fp);
        } else if (c == '\n') {
            fputs("\\n", fp);
        } else if (c == '\r') {
            fputs("\\r", fp);
        } else if (c == '\t') {
            fputs("\\t", fp);
        } else if (c < 0x20) {
            fprintf(fp, "\\u%04x", (unsigned)c);
        } else if (!valid_utf8 && c >= 0x80) {
            /* Tokenizer pieces can be arbitrary byte fragments.  The bytes
             * array is authoritative; this escape keeps the JSON valid. */
            fprintf(fp, "\\u%04x", (unsigned)c);
        } else {
            fputc((char)c, fp);
        }
    }
    fputc('"', fp);
}

static void json_write_token(FILE *fp, q36_engine *engine, int token) {
    size_t n = 0;
    char *text = q36_token_text(engine, token, &n);
    fprintf(fp, "{\"id\":%d,\"text\":", token);
    json_write_string(fp, text, n);
    fputs(",\"bytes\":[", fp);
    for (size_t i = 0; i < n; i++) {
        if (i) fputc(',', fp);
        fprintf(fp, "%u", (unsigned)(unsigned char)text[i]);
    }
    fputc(']', fp);
    fputc('}', fp);
    free(text);
}

static int run_logprob_dump(q36_engine *engine, const cli_config *cfg, const q36_tokens *prompt) {
    q36_session *session = NULL;
    if (q36_session_create(&session, engine, cfg->gen.ctx_size) != 0) {
        fprintf(stderr, "q36: --dump-logprobs requires a session backend\n");
        return 1;
    }

    char err[160];
    cli_prefill_progress progress = {
        .base_tokens = 0,
        .input_tokens = prompt->len,
        .use_color = q36_log_is_tty(stderr),
    };
    q36_session_set_progress(session, cli_prefill_progress_cb, &progress);
    if (q36_session_sync(session, prompt, err, sizeof(err)) != 0) {
        q36_session_set_progress(session, NULL, NULL);
        fprintf(stderr, "q36: prompt processing failed: %s\n", err);
        q36_session_free(session);
        return 1;
    }
    q36_session_set_progress(session, NULL, NULL);

    FILE *fp = fopen(cfg->gen.dump_logprobs_path, "wb");
    if (!fp) {
        fprintf(stderr, "q36: failed to open --dump-logprobs file: %s\n", cfg->gen.dump_logprobs_path);
        q36_session_free(session);
        return 1;
    }

    int k = cfg->gen.dump_logprobs_top_k > 0 ? cfg->gen.dump_logprobs_top_k : 20;
    if (k > 128) k = 128;
    q36_token_score *scores = calloc((size_t)k, sizeof(scores[0]));
    if (!scores) {
        fclose(fp);
        q36_session_free(session);
        return 1;
    }

    fprintf(fp, "{\n  \"source\":\"q36\",\n  \"prompt_tokens\":%d,\n  \"ctx\":%d,\n  \"top_k\":%d,\n  \"steps\":[\n",
            prompt->len, cfg->gen.ctx_size, k);
    int generated = 0;
    int max_tokens = cfg->gen.n_predict;
    int room = q36_session_ctx(session) - q36_session_pos(session);
    if (room <= 1) max_tokens = 0;
    else if (max_tokens > room - 1) max_tokens = room - 1;
    for (; generated < max_tokens; generated++) {
        int n = q36_session_top_logprobs(session, scores, k);
        int token = q36_session_argmax(session);
        if (generated) fputs(",\n", fp);
        fprintf(fp, "    {\"step\":%d,\"selected\":", generated);
        json_write_token(fp, engine, token);
        fputs(",\"top_logprobs\":[", fp);
        for (int i = 0; i < n && scores[i].id >= 0; i++) {
            if (i) fputc(',', fp);
            fputs("{\"token\":", fp);
            json_write_token(fp, engine, scores[i].id);
            fprintf(fp, ",\"logit\":%.9g,\"logprob\":%.9g}", scores[i].logit, scores[i].logprob);
        }
        fputs("]}", fp);

        if (token == q36_token_eos(engine)) break;
        if (eval_generated(session, cfg, token, generated + 1, err, sizeof(err)) != 0) {
            fprintf(stderr, "q36: decode failed while dumping logprobs: %s\n", err);
            free(scores);
            fclose(fp);
            q36_session_free(session);
            return 1;
        }
    }
    fputs("\n  ]\n}\n", fp);
    if (fclose(fp) != 0) {
        fprintf(stderr, "q36: failed to close --dump-logprobs file: %s\n", cfg->gen.dump_logprobs_path);
        free(scores);
        q36_session_free(session);
        return 1;
    }
    free(scores);
    q36_session_free(session);
    return 0;
}

static int run_perplexity_file(q36_engine *engine, const cli_config *cfg) {
    size_t size;
    char *text = read_prompt_file(cfg->gen.perplexity_file, false, &size);
    if (!text) return 1;
    if (memchr(text, '\0', size)) {
        fprintf(stderr, "q36: embedded NUL in --perplexity-file\n");
        free(text);
        return 1;
    }
    q36_tokens tokens = {0};
    q36_tokenize_text(engine, text, &tokens);
    free(text);

    q36_session *session = NULL;
    int rc = 1;
    const int prefix_len = CLI_PERPLEXITY_PREFIX;
    if (tokens.len <= prefix_len) {
        fprintf(stderr, "q36: --perplexity-file needs more than %d tokens\n", prefix_len);
        goto done;
    }
    int available = tokens.len - prefix_len;
    int capacity = cfg->gen.ctx_size - prefix_len;
    int scored = available;
    if (scored > cfg->gen.n_predict) scored = cfg->gen.n_predict;
    if (!cfg->gen.perplexity_all && scored > capacity) scored = capacity;
    if (scored < available) {
        fprintf(stderr, "q36: scoring %d of %d tokens after the %d-token prefix "
                        "(limited by %s)\n", scored, available, prefix_len,
                        cfg->gen.perplexity_all ? "-n" : "-n or --ctx");
    }

    if (q36_session_create(&session, engine, cfg->gen.ctx_size) != 0) {
        fprintf(stderr, "q36: failed to create a perplexity scoring session\n");
        goto done;
    }
    double nll = 0.0;
    int windows = 0;
    char err[160] = {0};
    for (int start = 0; start < scored; ) {
        /* Only the prefix overlaps. The last target in a window becomes
         * part of the next prefill and never needs a decode of its own. */
        int count = scored - start;
        if (count > capacity) count = capacity;
        q36_tokens prefix = {.v = tokens.v + start, .len = prefix_len, .cap = prefix_len};
        if (start) {
            q36_session_invalidate(session);
            if (cfg->gen.steering_fade && q36_session_set_directional_steering_ffn(
                    session, cfg->engine.directional_steering_ffn)) {
                fprintf(stderr, "q36: cannot reset FFN steering\n");
                goto done;
            }
        }
        if (q36_session_sync(session, &prefix, err, sizeof(err)) != 0) {
            fprintf(stderr, "q36: perplexity prefill failed at token %d: %s\n", start, err);
            goto done;
        }
        for (int j = 0; j < count; j++) {
            int i = start + prefix_len + j;
            double logprob;
            if (!q36_session_token_logprob(session, tokens.v[i], &logprob) || !isfinite(logprob)) {
                fprintf(stderr, "q36: failed to score token %d\n", i);
                goto done;
            }
            nll -= logprob;
            int done_count = start + j + 1;
            if (done_count % 256 == 0 || done_count == scored)
                fprintf(stderr, "q36: perplexity scored %d/%d\n", done_count, scored);
            if (j + 1 < count && eval_generated(session, cfg, tokens.v[i], j + 1, err, sizeof(err)) != 0) {
                fprintf(stderr, "q36: perplexity decode failed at token %d: %s\n", i, err);
                goto done;
            }
        }
        start += count;
        windows++;
    }
    double avg_nll = nll / scored;
    printf("tokens=%d scored=%d nll=%.9f avg_nll=%.9f ppl=%.9f",
           tokens.len, scored, nll, avg_nll, exp(avg_nll));
    if (cfg->gen.perplexity_all) {
        /* Equal counts alone don't establish that two tokenizers agreed. */
        uint64_t hash = UINT64_C(14695981039346656037);
        for (int i = 0; i < prefix_len + scored; i++)
            hash = (hash ^ (uint32_t)tokens.v[i]) * UINT64_C(1099511628211);
        printf(" ctx=%d windows=%d token_hash=%016llx", cfg->gen.ctx_size, windows,
               (unsigned long long)hash);
    }
    putchar('\n');
    rc = 0;

done:
    q36_session_free(session);
    q36_tokens_free(&tokens);
    return rc;
}

static int run_generation(q36_engine *engine, const cli_config *cfg) {
    q36_tokens prompt = {0};
    build_prompt(engine, &cfg->gen, &prompt);

    int rc = 0;
    if (cfg->gen.vulkan_graph_test) {
        rc = q36_engine_vulkan_graph_test(engine, &prompt);
        q36_tokens_free(&prompt);
        return rc;
    }
    if (cfg->gen.vulkan_graph_full_test) {
        rc = q36_engine_vulkan_graph_full_test(engine, &prompt);
        q36_tokens_free(&prompt);
        return rc;
    }
    if (cfg->gen.vulkan_graph_prompt_test) {
        rc = q36_engine_vulkan_graph_prompt_test(engine, &prompt, cfg->gen.ctx_size);
        q36_tokens_free(&prompt);
        return rc;
    }
    if (cfg->gen.dump_logprobs_path) {
        rc = run_logprob_dump(engine, cfg, &prompt);
        q36_tokens_free(&prompt);
        return rc;
    }

    const bool diagnostic = cfg->gen.dump_tokens ||
                            cfg->gen.head_test ||
                            cfg->gen.first_token_test;
    if (cfg->gen.head_test) {
        rc = q36_engine_head_test(engine, &prompt);
    }
    if (rc == 0 && cfg->gen.first_token_test) {
        rc = q36_engine_first_token_test(engine, &prompt);
    }
    if (cfg->gen.dump_tokens) {
        q36_engine_dump_tokens(engine, &prompt);
    }

    if (diagnostic) {
        if (rc == 0) {
            fprintf(stderr, "q36: diagnostic run completed on the %s path.\n",
                    q36_backend_name(cfg->engine.backend));
        }
    } else {
        rc = run_sampled_generation(engine, cfg, &prompt);
    }

    q36_tokens_free(&prompt);
    return rc;
}

static char *trim_inplace(char *s) {
    while (*s && isspace((unsigned char)*s)) s++;
    char *end = s + strlen(s);
    while (end > s && isspace((unsigned char)end[-1])) end--;
    *end = '\0';
    return s;
}

static void print_repl_help(void) {
    puts("Commands:");
    puts("  /help          Show this help.");
    puts("  /think         Use normal thinking mode.");
    puts("  /think-minimal, /think-low, /think-medium, /think-xhigh   Select reasoning effort.");
    puts("  /think-max     Use xhigh on Qwen4 and Inkling, or Qwen3.x Think Max at 98304 context tokens.");
    puts("  /nothink       Disable thinking mode.");
    puts("  /clear         Clear the current chat history.");
    puts("  /ctx N         Set context size for following prompts.");
    puts("  /loop MODE     Choose loop passes for following prompts: auto, 1, 2 or 3 (needs --loop-file).");
    puts("  /steer F       Set FFN steering for subsequent tokens; no value shows it.");
    puts("  /read FILE [PROMPT]  Run a prompt file, or send an image with --vision.");
    puts("  /quit, /exit   Leave the prompt.");
    puts("  Ctrl+C         Stop generation and return to the prompt.");
}

static void history_file_path(char *buf, size_t len) {
    const char *home = getenv("HOME");
    if (!home || !home[0]) home = ".";
    snprintf(buf, len, "%s/.q36_history", home);
}

typedef struct {
    q36_session *session;
    q36_tokens transcript;
    int ctx_size;
    int max_prefix_tokens;
    q36_think_mode enabled_think_mode;
    bool thinking_enabled;
    q36_vision_span *images;
    size_t image_count;
    size_t image_cap;
} repl_chat;

static void repl_chat_trim_images(repl_chat *chat, size_t count) {
    while (chat->image_count > count) {
        chat->image_count--;
        q36_vision_embedding_free(&chat->images[chat->image_count].embedding);
    }
}

static q36_vision_span *repl_chat_add_image(repl_chat *chat) {
    if (chat->image_count == chat->image_cap) {
        size_t cap = chat->image_cap ? chat->image_cap * 2u : 4u;
        void *p = realloc(chat->images, cap * sizeof(chat->images[0]));
        if (!p) return NULL;
        chat->images = p;
        chat->image_cap = cap;
    }
    q36_vision_span *span = &chat->images[chat->image_count++];
    memset(span, 0, sizeof(*span));
    return span;
}

static q36_think_mode repl_chat_think_mode(const repl_chat *chat) {
    if (!chat->thinking_enabled) return Q36_THINK_NONE;
    return q36_think_mode_for_context(chat->enabled_think_mode, chat->ctx_size);
}

static void tokens_insert(q36_tokens *dst, int pos, const q36_tokens *src) {
    if (!src || src->len <= 0) return;
    if (pos < 0) pos = 0;
    if (pos > dst->len) pos = dst->len;
    while (dst->len + src->len > dst->cap) {
        dst->cap = dst->cap ? dst->cap * 2 : 64;
        int *next = realloc(dst->v, (size_t)dst->cap * sizeof(dst->v[0]));
        if (!next) {
            perror("q36: realloc");
            exit(1);
        }
        dst->v = next;
    }
    memmove(dst->v + pos + src->len, dst->v + pos,
            (size_t)(dst->len - pos) * sizeof(dst->v[0]));
    memcpy(dst->v + pos, src->v, (size_t)src->len * sizeof(src->v[0]));
    dst->len += src->len;
}

static void tokens_remove(q36_tokens *dst, int pos, int n) {
    if (n <= 0 || pos < 0 || pos >= dst->len) return;
    if (pos + n > dst->len) n = dst->len - pos;
    memmove(dst->v + pos, dst->v + pos + n,
            (size_t)(dst->len - pos - n) * sizeof(dst->v[0]));
    dst->len -= n;
}

/* Insert/remove the Think Max prefix inside the existing transcript.  The
 * prefix lives after BOS, before any system/developer text, which mirrors the
 * API rendering path.  Changing it invalidates the session because every later
 * token position would otherwise refer to the wrong prefix. */
static void repl_chat_apply_max_prefix(q36_engine *engine, repl_chat *chat, bool enable) {
    if (enable && chat->max_prefix_tokens == 0) {
        q36_tokens prefix = {0};
        q36_chat_append_max_effort_prefix(engine, &prefix);
        tokens_insert(&chat->transcript, 1, &prefix);
        chat->max_prefix_tokens = prefix.len;
        for (size_t i = 0; i < chat->image_count; i++)
            chat->images[i].token_start += (uint32_t)prefix.len;
        q36_tokens_free(&prefix);
        if (chat->session) q36_session_invalidate(chat->session);
    } else if (!enable && chat->max_prefix_tokens > 0) {
        tokens_remove(&chat->transcript, 1, chat->max_prefix_tokens);
        for (size_t i = 0; i < chat->image_count; i++)
            chat->images[i].token_start -= (uint32_t)chat->max_prefix_tokens;
        chat->max_prefix_tokens = 0;
        if (chat->session) q36_session_invalidate(chat->session);
    }
}

static int repl_chat_create_session(q36_engine *engine, repl_chat *chat, int ctx_size) {
    q36_session *session = NULL;
    if (q36_session_create(&session, engine, ctx_size) != 0) {
        fprintf(stderr, "q36: interactive chat KV cache requires a session backend\n");
        return 1;
    }
    if (chat->session) q36_session_free(chat->session);
    chat->session = session;
    chat->ctx_size = ctx_size;
    return 0;
}

static int repl_chat_prefill_prefix(repl_chat *chat) {
    char err[160] = {0};
    cli_prefill_progress progress = {
        .input_tokens = chat->transcript.len,
        .use_color = q36_log_is_tty(stderr),
    };
    q36_session_set_progress(chat->session, cli_prefill_progress_cb, &progress);
    int rc = q36_session_sync(chat->session, &chat->transcript, err, sizeof(err));
    q36_session_set_progress(chat->session, NULL, NULL);
    if (rc) fprintf(stderr, "q36: prefix prefill failed: %s\n", err);
    return rc;
}

static int repl_chat_init(q36_engine *engine, repl_chat *chat, const cli_config *cfg) {
    memset(chat, 0, sizeof(*chat));
    chat->enabled_think_mode = cfg->gen.think_mode == Q36_THINK_NONE ?
        Q36_THINK_HIGH : cfg->gen.think_mode;
    chat->thinking_enabled = q36_think_mode_enabled(cfg->gen.think_mode);
    q36_chat_apply_thinking_control(cfg->gen.system, &chat->thinking_enabled);
    q36_chat_begin_mode(engine, &chat->transcript, repl_chat_think_mode(chat));
    repl_chat_apply_max_prefix(engine, chat,
                               repl_chat_think_mode(chat) == Q36_THINK_MAX);
    if (cfg->gen.system && cfg->gen.system[0]) {
        q36_chat_append_message(engine, &chat->transcript, "system", cfg->gen.system);
    }
    q36_prompt_prefix_append(engine, &chat->transcript, &cfg->gen.prefix);
    if (repl_chat_create_session(engine, chat, cfg->gen.ctx_size) != 0) {
        q36_tokens_free(&chat->transcript);
        return 1;
    }
    if (cfg->gen.prefix.count && repl_chat_prefill_prefix(chat) != 0) {
        q36_session_free(chat->session);
        q36_tokens_free(&chat->transcript);
        return 1;
    }
    return 0;
}

static void repl_chat_reset(q36_engine *engine, repl_chat *chat, const cli_config *cfg) {
    if (!chat) return;
    q36_session_invalidate(chat->session);
    q36_tokens_free(&chat->transcript);
    repl_chat_trim_images(chat, 0);
    chat->max_prefix_tokens = 0;
    chat->enabled_think_mode = cfg->gen.think_mode == Q36_THINK_NONE ?
        Q36_THINK_HIGH : cfg->gen.think_mode;
    chat->thinking_enabled = q36_think_mode_enabled(cfg->gen.think_mode);
    q36_chat_apply_thinking_control(cfg->gen.system, &chat->thinking_enabled);
    q36_chat_begin_mode(engine, &chat->transcript, repl_chat_think_mode(chat));
    repl_chat_apply_max_prefix(engine, chat,
                               repl_chat_think_mode(chat) == Q36_THINK_MAX);
    if (cfg->gen.system && cfg->gen.system[0]) {
        q36_chat_append_message(engine, &chat->transcript, "system", cfg->gen.system);
    }
    q36_prompt_prefix_append(engine, &chat->transcript, &cfg->gen.prefix);
    if (cfg->gen.prefix.count) (void)repl_chat_prefill_prefix(chat);
}

static void repl_chat_free(repl_chat *chat) {
    if (!chat) return;
    q36_session_free(chat->session);
    q36_tokens_free(&chat->transcript);
    repl_chat_trim_images(chat, 0);
    free(chat->images);
    memset(chat, 0, sizeof(*chat));
}

static int repl_chat_set_ctx(q36_engine *engine, repl_chat *chat, int ctx_size) {
    float steering = q36_session_directional_steering_ffn(chat->session);
    q36_session_free(chat->session);
    chat->session = NULL;
    chat->ctx_size = 0;
    int rc = repl_chat_create_session(engine, chat, ctx_size);
    if (rc == 0) rc = q36_session_set_directional_steering_ffn(chat->session, steering);
    return rc;
}

/* Run one interactive turn.  The transcript is tentatively extended with user
 * and assistant markers, then q36_session_sync() decides whether this is a KV
 * continuation.  If prompt processing fails, the transcript rolls back before
 * returning to the prompt. */
static int run_chat_turn(q36_engine *engine, cli_config *cfg, repl_chat *chat,
                         const char *user_text, q36_vision_embedding *image) {
    if (!chat->session) {
        fprintf(stderr, "q36: no active interactive KV cache\n");
        return 1;
    }

    bool old_thinking = chat->thinking_enabled;
    q36_chat_apply_thinking_control(user_text, &chat->thinking_enabled);
    q36_think_mode think_mode = repl_chat_think_mode(chat);
    repl_chat_apply_max_prefix(engine, chat, think_mode == Q36_THINK_MAX);
    int rollback_len = chat->transcript.len;
    const size_t rollback_images = chat->image_count;
    char err[160] = {0};
    if (image) {
        q36_vision_span *span = repl_chat_add_image(chat);
        if (!span || !q36_chat_append_vision_message(
                engine, &chat->transcript, "user", user_text,
                span, image, err, sizeof(err))) {
            repl_chat_trim_images(chat, rollback_images);
            chat->transcript.len = rollback_len;
            fprintf(stderr, "q36: failed to add image: %s\n",
                    err[0] ? err : "out of memory");
            return 1;
        }
    } else {
        q36_chat_append_message(engine, &chat->transcript, "user", user_text);
    }
    int shift = q36_chat_append_assistant_prefix(engine, &chat->transcript, think_mode);
    append_injection(engine, &chat->transcript, think_mode, cfg->gen.inject);
    rollback_len += shift;
    for (size_t i = 0; i < chat->image_count; i++)
        chat->images[i].token_start += shift;

    const int old_pos = q36_session_pos(chat->session);
    const int common = q36_session_common_prefix(chat->session, &chat->transcript);
    int cached = common == old_pos && chat->transcript.len >= old_pos ? common : 0;
    const double t_prefill0 = cli_now_sec();
    const q36_loop_host host = {.sync = cli_loop_sync, .ud = chat->session};
    const q36_loop_request request = cli_loop_request(&cfg->gen, think_mode, chat->image_count ? NULL : user_text);
    q36_loop_choice choice;
    int sync_rc = q36_session_start_loop(chat->session, &host, &request, cached, &choice, err, sizeof(err));
    if (choice.switched) cached = 0;
    const int suffix = chat->transcript.len - cached;

    cli_prefill_progress progress = {
        .base_tokens = cached,
        .input_tokens = suffix,
        .use_color = q36_log_is_tty(stderr),
    };
    q36_session_set_progress(chat->session, cli_prefill_progress_cb, &progress);
    if (!sync_rc) sync_rc = chat->image_count ? q36_session_sync_vision(
        chat->session, &chat->transcript, chat->images, chat->image_count,
        err, sizeof(err)) : q36_session_sync(
        chat->session, &chat->transcript, err, sizeof(err));
    q36_session_set_progress(chat->session, NULL, NULL);
    if (!sync_rc)
        sync_rc = q36_session_finish_loop(chat->session, &host, &request, &chat->transcript, &choice, err, sizeof(err));
    if (sync_rc != 0) {
        chat->transcript.len = rollback_len;
        repl_chat_trim_images(chat, rollback_images);
        chat->thinking_enabled = old_thinking;
        repl_chat_apply_max_prefix(engine, chat,
                                   repl_chat_think_mode(chat) == Q36_THINK_MAX);
        fprintf(stderr, "q36: prompt processing failed: %s\n", err);
        return 1;
    }
    cli_log_loop(&choice);
    const double t_prefill1 = cli_now_sec();

    token_printer printer = {
        .engine = engine,
        .fp = stdout,
        .format_thinking = q36_think_mode_enabled(think_mode),
        .in_think = q36_think_mode_enabled(think_mode),
        .use_color = isatty(fileno(stdout)) != 0,
        .last_output_newline = true,
    };

    const double t_decode0 = cli_now_sec();
    q36_apply_sampling_defaults(engine, think_mode, &cfg->gen.sampling);
    int generated = decode_reply(engine, cfg, chat->session, &printer, &chat->transcript);
    if (cfg->gen.steering_fade && q36_session_set_directional_steering_ffn(
            chat->session, cfg->engine.directional_steering_ffn)) return 1;
    if (generated < 0) return 1;
    const double t_decode1 = cli_now_sec();
    generation_done(&printer);

    const bool interrupted = cli_interrupt_requested();
    if (interrupted && generated == 0 && !cfg->gen.inject) {
        chat->transcript.len = rollback_len;
        q36_session_invalidate(chat->session);
    } else {
        repl_chat_append_assistant_suffix(engine, &chat->transcript);
    }

    const double prefill_s = t_prefill1 - t_prefill0;
    const double decode_s = t_decode1 - t_decode0;
    if (interrupted) cli_interrupt_clear();
    q36_log(stderr,
            Q36_LOG_TIMING,
            "q36: prefill: %.2f t/s, generation: %.2f t/s\n",
            prefill_s > 0.0 ? (double)suffix / prefill_s : 0.0,
            decode_s > 0.0 ? (double)generated / decode_s : 0.0);
    return 0;
}

static bool cli_file_has_image_magic(const char *path) {
    unsigned char magic[8] = {0};
    FILE *fp = fopen(path, "rb");
    if (!fp) return false;
    size_t n = fread(magic, 1, sizeof(magic), fp);
    fclose(fp);
    return (n >= 8 && !memcmp(magic, "\x89PNG\r\n\x1a\n", 8)) ||
           (n >= 2 && magic[0] == 0xff && magic[1] == 0xd8);
}

static int run_repl(q36_engine *engine, cli_config *cfg) {
    repl_chat chat;
    if (repl_chat_init(engine, &chat, cfg) != 0) return 1;

    struct sigaction old_int;
    struct sigaction sa;
    memset(&sa, 0, sizeof(sa));
    sigemptyset(&sa.sa_mask);
    sa.sa_handler = cli_sigint_handler;
    bool sigint_installed = sigaction(SIGINT, &sa, &old_int) == 0;
    cli_interrupt_clear();

    char hist[PATH_MAX];
    history_file_path(hist, sizeof(hist));
    linenoiseSetMultiLine(1);
    linenoiseHistorySetMaxLen(512);
    if (isatty(STDIN_FILENO)) linenoiseHistoryLoad(hist);
    print_repl_help();

    int rc = 0;
    for (;;) {
        errno = 0;
        char *line = linenoise("q36> ");
        if (!line) {
            if (errno == EAGAIN || cli_interrupt_requested()) {
                cli_interrupt_clear();
                continue;
            }
            break;
        }
        char *cmd = trim_inplace(line);
        if (!cmd[0]) {
            linenoiseFree(line);
            continue;
        }
        if (isatty(STDIN_FILENO)) {
            linenoiseHistoryAdd(cmd);
            linenoiseHistorySave(hist);
        }

        if (!strcmp(cmd, "/help")) {
            print_repl_help();
        } else if (cmd[0] == '/' && q36_parse_think_option(cmd + 1, &cfg->gen.think_mode)) {
            q36_think_mode mode = q36_model_think_mode(engine, cfg->gen.think_mode);
            cfg->gen.think_mode = mode;
            chat.thinking_enabled = mode != Q36_THINK_NONE;
            chat.enabled_think_mode = chat.thinking_enabled ? mode : Q36_THINK_HIGH;
            mode = repl_chat_think_mode(&chat);
            repl_chat_apply_max_prefix(engine, &chat, mode == Q36_THINK_MAX);
            cli_warn_think_max_downgraded(&cfg->gen, cmd);
            printf("Thinking mode: %s.\n", q36_think_mode_name(mode));
        } else if (!strcmp(cmd, "/clear")) {
            repl_chat_reset(engine, &chat, cfg);
            puts("Chat cleared.");
        } else if (!strncmp(cmd, "/steer", 6) &&
                   (cmd[6] == '\0' || isspace((unsigned char)cmd[6]))) {
            char *arg = trim_inplace(cmd + 6);
            if (!arg[0]) {
                printf("Steering FFN: %g.\n",
                       (double)q36_session_directional_steering_ffn(chat.session));
            } else {
                char *end = NULL;
                errno = 0;
                float scale = strtof(arg, &end);
                if (*end || errno == ERANGE || !isfinite(scale) ||
                    scale < -100.0f || scale > 100.0f) {
                    fprintf(stderr, "q36: /steer must be between -100 and 100\n");
                } else if (q36_session_set_directional_steering_ffn(
                               chat.session, scale) == 0) {
                    cfg->engine.directional_steering_ffn = scale;
                    printf("Steering FFN: %g.\n", (double)scale);
                }
            }
        } else if (!strncmp(cmd, "/loop", 5) && (cmd[5] == '\0' || isspace((unsigned char)cmd[5]))) {
            char *arg = trim_inplace(cmd + 5);
            if (!q36_engine_has_loop(engine)) fprintf(stderr, "q36: /loop needs --loop-file\n");
            else if (arg[0] && !q36_parse_loop(arg, &cfg->gen.loop_passes))
                fprintf(stderr, "q36: /loop needs auto, 1, 2 or 3\n");
            else if (cfg->gen.loop_passes) printf("Loop passes: %d.\n", cfg->gen.loop_passes);
            else printf("Loop passes: auto, now %d.\n", q36_session_loop(chat.session));
        } else if (!strncmp(cmd, "/ctx", 4) && (cmd[4] == '\0' || isspace((unsigned char)cmd[4]))) {
            char *arg = trim_inplace(cmd + 4);
            if (!arg[0]) {
                fprintf(stderr, "q36: /ctx needs a positive integer\n");
            } else {
                int ctx_size = parse_int(arg, "/ctx");
                if (ctx_size > Q36_CONTEXT_MAX) {
                    fprintf(stderr, "q36: /ctx must not exceed %d\n", Q36_CONTEXT_MAX);
                } else {
                    cfg->gen.ctx_size = ctx_size;
                    log_context_memory(cfg->engine.backend, cfg->gen.ctx_size,
                                       cfg->engine.prefill_chunk,
                                       cfg->engine.cache_type_k,
                                       cfg->engine.cache_type_v);
                    rc = repl_chat_set_ctx(engine, &chat, cfg->gen.ctx_size);
                    if (rc != 0) {
                        linenoiseFree(line);
                        break;
                    }
                    bool active = repl_chat_think_mode(&chat) == Q36_THINK_MAX;
                    repl_chat_apply_max_prefix(engine, &chat, active);
                    cli_warn_think_max_downgraded(&cfg->gen, "/ctx");
                }
            }
        } else if (!strcmp(cmd, "/quit") || !strcmp(cmd, "/exit")) {
            linenoiseFree(line);
            break;
        } else if (!strncmp(cmd, "/read", 5) && (cmd[5] == '\0' || isspace((unsigned char)cmd[5]))) {
            char *args = trim_inplace(cmd + 5);
            char *path = args;
            char *user_prompt = "";
            if (args[0] == '"' || args[0] == '\'') {
                char quote = args[0];
                path = args + 1;
                char *end = strchr(path, quote);
                if (end) {
                    *end = '\0';
                    user_prompt = trim_inplace(end + 1);
                }
            } else {
                char *sep = strpbrk(args, " \t\r\n\v\f");
                if (sep) {
                    *sep = '\0';
                    user_prompt = trim_inplace(sep + 1);
                }
            }
            char expanded[PATH_MAX];
            const char *home_dir = getenv("HOME");
            if (path[0] == '~' && (path[1] == '/' || path[1] == '\0') &&
                home_dir && home_dir[0]) {
                int len = snprintf(expanded, sizeof(expanded), "%s%s", home_dir, path + 1);
                if (len < 0 || len >= (int)sizeof(expanded)) {
                    fprintf(stderr, "q36: /read path is too long\n");
                    linenoiseFree(line);
                    continue;
                }
                path = expanded;
            }
            if (!path[0]) {
                fprintf(stderr, "q36: /read needs a file path\n");
            } else if (cli_file_has_image_magic(path)) {
                q36_vision_embedding image = {0};
                char image_err[256] = {0};
                if (!q36_engine_vision_encode_file(engine, path, &image,
                                                   image_err, sizeof(image_err))) {
                    fprintf(stderr, "q36: /read image failed: %s\n", image_err);
                } else {
                    fprintf(stderr, "q36: image %ux%u, %u image tokens\n",
                            image.width, image.height, image.token_count);
                    rc = run_chat_turn(engine, cfg, &chat, user_prompt, &image);
                    q36_vision_embedding_free(&image);
                }
            } else {
                char *prompt = read_prompt_file(path, false, NULL);
                if (prompt) {
                    rc = run_chat_turn(engine, cfg, &chat, prompt, NULL);
                    free(prompt);
                }
            }
        } else if (cmd[0] == '/') {
            fprintf(stderr, "q36: unknown command: %s\n", cmd);
            fprintf(stderr, "q36: type /help for commands\n");
        } else {
            rc = run_chat_turn(engine, cfg, &chat, cmd, NULL);
        }
        linenoiseFree(line);
    }
    if (sigint_installed) sigaction(SIGINT, &old_int, NULL);
    repl_chat_free(&chat);
    return rc;
}

static const char *need_arg(int *i, int argc, char **argv, const char *opt) {
    if (*i + 1 >= argc) {
        fprintf(stderr, "q36: missing value for %s\n", opt);
        exit(2);
    }
    return argv[++(*i)];
}

static char *read_prompt_file(const char *path, bool fatal, size_t *size) {
    FILE *fp = fopen(path, "rb");
    if (!fp) {
        fprintf(stderr, "q36: failed to open prompt file: %s\n", path);
        if (fatal) exit(2);
        return NULL;
    }
    if (fseek(fp, 0, SEEK_END) != 0) {
        fprintf(stderr, "q36: failed to seek prompt file: %s\n", path);
        fclose(fp);
        if (fatal) exit(2);
        return NULL;
    }
    long len = ftell(fp);
    if (len < 0) {
        fprintf(stderr, "q36: failed to size prompt file: %s\n", path);
        fclose(fp);
        if (fatal) exit(2);
        return NULL;
    }
    rewind(fp);

    char *buf = malloc((size_t)len + 1);
    if (!buf) {
        fprintf(stderr, "q36: out of memory reading prompt file: %s\n", path);
        fclose(fp);
        if (fatal) exit(2);
        return NULL;
    }
    size_t nread = fread(buf, 1, (size_t)len, fp);
    if (nread != (size_t)len) {
        fprintf(stderr, "q36: failed to read prompt file: %s\n", path);
        free(buf);
        fclose(fp);
        if (fatal) exit(2);
        return NULL;
    }
    if (fclose(fp) != 0) {
        fprintf(stderr, "q36: failed to close prompt file: %s\n", path);
        free(buf);
        if (fatal) exit(2);
        return NULL;
    }
    buf[len] = '\0';
    if (size) *size = nread;
    return buf;
}

static cli_config parse_options(int argc, char **argv) {
    cli_config c = {
        .engine = {
            .model_path = Q36_DEFAULT_MODEL_PATH,
            .backend = default_backend(),
            .mtp_draft_tokens = Q36_DEFAULT_MTP_DRAFT,
            .lora_scale = 1.0f,
        },
        .gen = {
            .prompt = NULL,
            .system = "You are a helpful assistant",
            .ctx_size = 32768,
            .dump_logprobs_top_k = 20,
            .think_mode = Q36_THINK_HIGH,
            .loop_passes = 1,
            .loop_switch_max = Q36_LOOP_SWITCH_MAX,
        },
    };

    bool directional_steering_scale_set = false;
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
            usage(stdout);
            q36_dist_usage(stdout);
            exit(0);
        } else if (!strcmp(arg, "-p") || !strcmp(arg, "--prompt")) {
            if (c.gen.prompt) {
                fprintf(stderr, "q36: specify only one prompt source\n");
                exit(2);
            }
            c.gen.prompt = need_arg(&i, argc, argv, arg);
        } else if (!strcmp(arg, "--prompt-file")) {
            if (c.gen.prompt) {
                fprintf(stderr, "q36: specify only one prompt source\n");
                exit(2);
            }
            c.prompt_owned = read_prompt_file(need_arg(&i, argc, argv, arg), true, NULL);
            c.gen.prompt = c.prompt_owned;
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
        } else if (!strcmp(arg, "-m") || !strcmp(arg, "--model")) {
            c.engine.model_path = need_arg(&i, argc, argv, arg);
        } else if (!strcmp(arg, "--mtp")) {
            mtp_embedded = i + 1 >= argc || argv[i + 1][0] == '-';
            c.engine.mtp_path = mtp_embedded ? NULL : argv[++i];
        } else if (!strcmp(arg, "--vision")) {
            c.engine.vision_path = need_arg(&i, argc, argv, arg);
        } else if (!strcmp(arg, "--mtp-draft")) {
            c.engine.mtp_draft_tokens = parse_int(need_arg(&i, argc, argv, arg), arg);
        } else if (!strcmp(arg, "--mtp-opportunistic")) {
            mtp_opportunistic = 1;
        } else if (!strcmp(arg, "--no-mtp-opportunistic")) {
            mtp_opportunistic = 0;
        } else if (!strcmp(arg, "--mtp-margin")) {
            c.engine.mtp_margin = parse_float_range(need_arg(&i, argc, argv, arg), arg, 0.0f, 1000.0f);
        } else if (!strcmp(arg, "--no-loop-escaping")) {
            c.disable_loop_escaping = true;
        } else if (!strcmp(arg, "-n") || !strcmp(arg, "--tokens")) {
            c.gen.n_predict = parse_int(need_arg(&i, argc, argv, arg), arg);
        } else if (!strcmp(arg, "-c") || !strcmp(arg, "--ctx")) {
            c.gen.ctx_size = parse_int(need_arg(&i, argc, argv, arg), arg);
        } else if (!strcmp(arg, "-ctk") || !strcmp(arg, "--cache-type-k")) {
            if (!q36_parse_kv_cache_type(need_arg(&i, argc, argv, arg), &c.engine.cache_type_k)) {
                fprintf(stderr, "q36: invalid cache type for %s\n", arg);
                exit(2);
            }
            cache_type_k_set = true;
        } else if (!strcmp(arg, "-ctv") || !strcmp(arg, "--cache-type-v")) {
            if (!q36_parse_kv_cache_type(need_arg(&i, argc, argv, arg), &c.engine.cache_type_v)) {
                fprintf(stderr, "q36: invalid cache type for %s\n", arg);
                exit(2);
            }
            cache_type_v_set = true;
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
            c.gen.seed = parse_u64(need_arg(&i, argc, argv, arg), arg);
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
                        "q36: --ssd-streaming-cache-experts must be a positive count or <number>GB\n");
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
                fprintf(stderr, "q36: --ssd-streaming-preload-experts must be positive\n");
                exit(2);
            }
            c.engine.ssd_streaming_preload_experts = (uint32_t)v;
        } else if (!strcmp(arg, "--simulate-used-memory")) {
            if (!q36_parse_gib_arg(need_arg(&i, argc, argv, arg),
                                   &c.engine.simulate_used_memory_bytes)) {
                fprintf(stderr,
                        "q36: --simulate-used-memory must be a positive GiB value, e.g. 64GB\n");
                exit(2);
            }
        } else if (!strcmp(arg, "--prefill-chunk")) {
            int v = parse_int(need_arg(&i, argc, argv, arg), arg);
            if (v <= 0) {
                fprintf(stderr, "q36: --prefill-chunk must be positive\n");
                exit(2);
            }
            c.engine.prefill_chunk = (uint32_t)v;
        } else if (!strcmp(arg, "--inject")) {
            const char *text = need_arg(&i, argc, argv, arg);
            c.gen.inject = *text ? text : NULL;
        } else if (!strcmp(arg, "--dir-steering-fade")) {
            c.gen.steering_fade = parse_int(need_arg(&i, argc, argv, arg), arg);
        } else if (!strcmp(arg, "--loop-file")) {
            c.engine.loop_path = need_arg(&i, argc, argv, arg);
        } else if (!strcmp(arg, "--loop")) {
            if (!q36_parse_loop(need_arg(&i, argc, argv, arg), &c.gen.loop_passes)) {
                fprintf(stderr, "q36: --loop must be auto, 1, 2 or 3\n");
                exit(2);
            }
        } else if (!strcmp(arg, "--loop-switch-max")) {
            c.gen.loop_switch_max = parse_int(need_arg(&i, argc, argv, arg), arg);
        } else if (!strcmp(arg, "--lora")) {
            c.engine.lora_path = need_arg(&i, argc, argv, arg);
        } else if (!strcmp(arg, "--lora-scale")) {
            c.engine.lora_scale = parse_float_range(need_arg(&i, argc, argv, arg), arg, -100.0f, 100.0f);
        } else if (!strcmp(arg, "--dir-steering-file")) {
            c.engine.directional_steering_file = need_arg(&i, argc, argv, arg);
        } else if (!strcmp(arg, "--dir-steering-ffn")) {
            c.engine.directional_steering_ffn = parse_float_range(need_arg(&i, argc, argv, arg), arg, -100.0f, 100.0f);
            directional_steering_scale_set = true;
        } else if (!strcmp(arg, "--dir-steering-attn")) {
            c.engine.directional_steering_attn = parse_float_range(need_arg(&i, argc, argv, arg), arg, -100.0f, 100.0f);
            directional_steering_scale_set = true;
        } else if (!strcmp(arg, "-t") || !strcmp(arg, "--threads")) {
            c.engine.n_threads = parse_int(need_arg(&i, argc, argv, arg), arg);
        } else if (!strcmp(arg, "--backend")) {
            c.engine.backend = parse_backend(need_arg(&i, argc, argv, arg));
        } else if (!strcmp(arg, "--cpu")) {
            c.engine.backend = Q36_BACKEND_CPU;
        } else if (!strcmp(arg, "--vulkan")) {
            c.engine.backend = Q36_BACKEND_VULKAN;
        } else if (!strcmp(arg, "--metal")) {
            c.engine.backend = Q36_BACKEND_METAL;
        } else if (!strcmp(arg, "--dump-tokens")) {
            c.gen.dump_tokens = true;
        } else if (!strcmp(arg, "--dump-logprobs")) {
            c.gen.dump_logprobs_path = need_arg(&i, argc, argv, arg);
        } else if (!strcmp(arg, "--perplexity-file")) {
            c.gen.perplexity_file = need_arg(&i, argc, argv, arg);
        } else if (!strcmp(arg, "--perplexity-all")) {
            c.gen.perplexity_all = true;
        } else if (!strcmp(arg, "--logprobs-top-k")) {
            c.gen.dump_logprobs_top_k = parse_int(need_arg(&i, argc, argv, arg), arg);
        } else if (!strncmp(arg, "--", 2) && q36_parse_think_option(arg + 2, &c.gen.think_mode)) {
            c.gen.think_mode_set = true;
        } else if (!strcmp(arg, "--head-test")) {
            c.gen.head_test = true;
        } else if (!strcmp(arg, "--first-token-test")) {
            c.gen.first_token_test = true;
        } else if (!strcmp(arg, "--vulkan-graph-test")
#ifdef Q36_METAL
                   || !strcmp(arg, "--metal-graph-test")
#endif
        ) {
            c.gen.vulkan_graph_test = true;
#ifdef Q36_METAL
            c.engine.backend = Q36_BACKEND_METAL;
#else
            c.engine.backend = Q36_BACKEND_VULKAN;
#endif
        } else if (!strcmp(arg, "--vulkan-graph-full-test")
#ifdef Q36_METAL
                   || !strcmp(arg, "--metal-graph-full-test")
#endif
        ) {
            c.gen.vulkan_graph_full_test = true;
#ifdef Q36_METAL
            c.engine.backend = Q36_BACKEND_METAL;
#else
            c.engine.backend = Q36_BACKEND_VULKAN;
#endif
        } else if (!strcmp(arg, "--vulkan-graph-prompt-test")
#ifdef Q36_METAL
                   || !strcmp(arg, "--metal-graph-prompt-test")
#endif
        ) {
            c.gen.vulkan_graph_prompt_test = true;
#ifdef Q36_METAL
            c.engine.backend = Q36_BACKEND_METAL;
#else
            c.engine.backend = Q36_BACKEND_VULKAN;
#endif
        } else if (
                   !strcmp(arg, "--cuda")) {
#ifdef Q36_METAL
            fprintf(stderr, "q36: %s is not supported; use --metal or --cpu\n", arg);
#else
            fprintf(stderr, "q36: %s is not supported; use --vulkan or --cpu\n", arg);
#endif
            exit(2);
        } else if (
#ifndef Q36_METAL
                   !strcmp(arg, "--metal-graph-test") ||
                   !strcmp(arg, "--metal-graph-full-test") ||
                   !strcmp(arg, "--metal-graph-prompt-test") ||
#endif
                   !strcmp(arg, "--metal-graph-generate")) {
            fprintf(stderr, "q36: Metal graph flags were renamed to Vulkan graph flags\n");
            exit(2);
        } else if (!strcmp(arg, "--inspect")) {
            c.inspect = true;
        } else if (!strcmp(arg, "--warm-weights")) {
            c.engine.warm_weights = true;
        } else if (!strcmp(arg, "--server")) {
            fprintf(stderr, "q36: use q36-server for the HTTP server\n");
            exit(2);
        } else {
            fprintf(stderr, "q36: unknown option: %s\n", arg);
            usage(stderr);
            exit(2);
        }
    }

    if (mtp_embedded) c.engine.mtp_path = c.engine.model_path;
    c.gen.mtp_opportunistic = mtp_opportunistic < 0 ?
        c.engine.mtp_path && c.engine.mtp_draft_tokens > 1 : mtp_opportunistic;
    if (c.gen.mtp_opportunistic && (!c.engine.mtp_path || c.engine.mtp_draft_tokens <= 1)) {
        fprintf(stderr, "q36: --mtp-opportunistic requires --mtp [FILE] and --mtp-draft > 1\n");
        exit(2);
    }
    if (c.engine.directional_steering_file && !directional_steering_scale_set) {
        c.engine.directional_steering_ffn = 1.0f;
    }
    if (c.gen.steering_fade && (!c.engine.directional_steering_file ||
                                !*c.engine.directional_steering_file)) {
        fprintf(stderr, "q36: --dir-steering-fade requires --dir-steering-file\n");
        exit(2);
    }
    if (c.gen.inject && (c.gen.perplexity_file || c.gen.dump_tokens ||
                         c.engine.distributed.role == Q36_DISTRIBUTED_WORKER)) {
        fprintf(stderr, "q36: --inject requires a generation prompt\n");
        exit(2);
    }
    if (c.gen.ctx_size > Q36_CONTEXT_MAX) {
        fprintf(stderr, "q36: --ctx must not exceed %d\n", Q36_CONTEXT_MAX);
        exit(2);
    }
    if (c.gen.perplexity_all && !c.gen.perplexity_file) {
        fprintf(stderr, "q36: --perplexity-all requires --perplexity-file\n");
        exit(2);
    }
    if (!c.gen.n_predict) c.gen.n_predict = c.gen.perplexity_all ? INT_MAX : 50000;
    if (c.gen.perplexity_file) {
        if (c.gen.prompt || c.gen.prefix.count) {
            fprintf(stderr, "q36: --perplexity-file does not use -p, --prompt-file, or --prefix-file\n");
            exit(2);
        }
        if (c.gen.ctx_size <= CLI_PERPLEXITY_PREFIX) {
            fprintf(stderr, "q36: --perplexity-file requires --ctx greater than %d\n", CLI_PERPLEXITY_PREFIX);
            exit(2);
        }
        if (c.inspect || c.gen.dump_tokens || c.gen.dump_logprobs_path ||
            c.gen.head_test || c.gen.first_token_test || c.gen.vulkan_graph_test ||
            c.gen.vulkan_graph_full_test || c.gen.vulkan_graph_prompt_test) {
            fprintf(stderr, "q36: use --perplexity-file as the only diagnostic mode\n");
            exit(2);
        }
        if (c.engine.distributed.role == Q36_DISTRIBUTED_WORKER) {
            fprintf(stderr, "q36: pass --perplexity-file to the pipeline coordinator\n");
            exit(2);
        }
    }
    if (!cache_type_k_set)
        c.engine.cache_type_k = q36_default_kv_cache_type_k(c.engine.backend, c.engine.ssd_streaming);
    if (!cache_type_v_set)
        c.engine.cache_type_v = q36_default_kv_cache_type_v(c.engine.backend, c.engine.ssd_streaming);

    if (c.gen.prefix.count && is_rendered_chat_prompt(c.gen.prompt)) {
        fprintf(stderr, "q36: --prefix-file cannot accompany an already-rendered prompt\n");
        exit(2);
    }
    char dist_err[256] = {0};
    if (q36_dist_prepare_engine_options(&c.engine.distributed, &c.engine, dist_err, sizeof(dist_err))) {
        fprintf(stderr, "q36: %s\n", dist_err);
        exit(2);
    }
    if (q36_dist_enabled(&c.engine.distributed) &&
        (c.gen.head_test || c.gen.first_token_test || c.gen.vulkan_graph_test ||
         c.gen.vulkan_graph_full_test || c.gen.vulkan_graph_prompt_test)) {
        fprintf(stderr, "q36: whole-model diagnostics are unavailable in pipeline mode\n");
        exit(2);
    }
    return c;
}

int main(int argc, char **argv) {
    cli_config cfg = parse_options(argc, argv);
    if (cfg.gen.dump_tokens) {
        if (cfg.gen.prefix.count) {
            fprintf(stderr, "q36: --dump-tokens cannot be combined with --prefix-file\n");
            q36_prompt_prefix_free(&cfg.gen.prefix);
            free(cfg.prompt_owned);
            return 2;
        }
        if (cfg.gen.prompt == NULL) {
            fprintf(stderr, "q36: --dump-tokens requires -p or --prompt-file\n");
            free(cfg.prompt_owned);
            return 2;
        }
        int rc = q36_dump_text_tokenization(cfg.engine.model_path,
                                            cfg.gen.prompt,
                                            stdout);
        free(cfg.prompt_owned);
        return rc;
    }
    q36_engine *engine = NULL;
    cfg.engine.context_size = cfg.gen.ctx_size;
    if (q36_engine_open(&engine, &cfg.engine) != 0) {
        free(cfg.prompt_owned);
        return 1;
    }
    if (q36_engine_is_muse(engine) && !cfg.gen.think_mode_set) cfg.gen.think_mode = Q36_THINK_XHIGH;
    cfg.gen.think_mode = q36_model_think_mode(engine, cfg.gen.think_mode);
    if (!cfg.inspect && cfg.engine.distributed.role == Q36_DISTRIBUTED_WORKER) {
        int rc = q36_dist_run(engine);
        q36_engine_close(engine);
        free(cfg.prompt_owned);
        return rc;
    }
    if (!cfg.inspect) {
        log_context_memory(cfg.engine.backend, cfg.gen.ctx_size,
                           cfg.engine.prefill_chunk,
                           cfg.engine.cache_type_k,
                           cfg.engine.cache_type_v);
        cli_warn_think_max_downgraded(&cfg.gen, "--think-max");
    }
    int rc = 0;
    if (cfg.inspect) {
        q36_engine_summary(engine);
    } else if (cfg.gen.perplexity_file) {
        rc = run_perplexity_file(engine, &cfg);
    } else if (cfg.gen.prompt == NULL) {
        rc = run_repl(engine, &cfg);
    } else {
        q36_apply_sampling_defaults(engine, cli_prompt_think_mode(&cfg.gen), &cfg.gen.sampling);
        rc = run_generation(engine, &cfg);
    }
    q36_engine_close(engine);
    q36_prompt_prefix_free(&cfg.gen.prefix);
    free(cfg.prompt_owned);
    return rc;
}
