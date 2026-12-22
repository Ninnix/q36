#include "service.h"
#include "loader.h"
#ifdef Q36_PS5_UI
#include "ui.h"
#endif
#include "../q36.h"
#include <fcntl.h>
#include <math.h>
#include <stdlib.h>

typedef struct {
    const ps5_config *cfg;
    q36_engine *engine;
    q36_session *session;
    q36_tokens history;
    int trace;
    bool warming;
} conversation;

/* Handle EOS at the next target step, where a thinking turn can close
 * its reasoning span. Never stream a drafted end marker to the client. */
static bool end_marker(void *state, int token) {
    return token == q36_token_eos(state);
}

static bool trace_step(int fd, q36_session *s, int step, int token) {
    q36_token_score top[2];
    if (q36_session_top_logprobs(s, top, 2) != 2 || top[0].id != token ||
        top[1].id < 0 || !isfinite(top[0].logit) || !isfinite(top[1].logit)) return false;
    char line[160];
    int n = snprintf(line, sizeof(line), "%d %d %.9g %d %.9g\n",
                     step, token, top[0].logit, top[1].id, top[1].logit);
    return n > 0 && (size_t)n < sizeof(line) && ps5_write(fd, line, n);
}

static int turn(void *state, const char *prompt, ps5_reply *reply, bool tool) {
    conversation *c = state;
    q36_engine *e = c->engine;
    q36_session *s = c->session;
    const ps5_config *cfg = c->cfg;
    if (!prompt) {
        q36_tokens_free(&c->history);
        q36_session_invalidate(s);
        return 0;
    }
    char err[192] = "inference failed";
    q36_tokens input = {0};
    q36_chat_stream chat = {0};
    const char *system="You are a helpful assistant";
    bool think=cfg->think;
#ifdef Q36_PS5_UI
    if (ps5_ui_agent()) { system=ps5_agent_system; think=false; }
#endif
    q36_think_mode mode = q36_model_think_mode(e, think ? Q36_THINK_HIGH : Q36_THINK_NONE);
    if (c->history.len) {
        q36_tokens_copy(&input, &c->history);
        q36_chat_append_message(e, &input, tool ? "tool" : "user", prompt);
        q36_chat_append_assistant_prefix(e, &input, mode);
    } else {
        q36_encode_chat_prompt(e, system, prompt, mode, &input);
    }
    int limit = c->warming ? (cfg->mtp ? cfg->mtp : 1) : cfg->tokens;
    int room = cfg->ctx - input.len - 1;
    if (room <= 0) {
        q36_tokens_free(&input);
        return 413;
    }
    if (limit > room) limit = room;
    int prefill = input.len - q36_session_common_prefix(s, &input);
    int generated = 0, groups = 0, eos = q36_token_eos(e);
    uint64_t start = ps5_now_ms();
    if (q36_session_sync(s, &input, err, sizeof(err))) goto fail;
    uint64_t ready = ps5_now_ms();
    while (generated < limit) {
        int token = q36_session_argmax(s);
        if (token < 0) goto fail;
        if (c->trace >= 0 && !trace_step(c->trace, s, generated, token)) {
            q36_ps5_log("q36-ps5: validation readback failed\n");
            goto fail;
        }
        token = q36_session_eos_to_think_close(s, token);
        if (token == eos) break;
        if (!generated) {
            uint64_t now = ps5_now_ms();
            q36_ps5_gpu_status("first token");
            Q36_PS5_LOG("q36-ps5: first token generated, id=%d, prefill=%zu ms, request=%zu ms, since start=%zu ms\n",
                        token, (size_t)(ready-start), (size_t)(now-start), (size_t)(now-cfg->start_ms));
        }
        int ids[9] = {token}, count = 1;
        if (cfg->mtp) {
            count = q36_session_eval_speculative_argmax_with_boundary(
                s, token, limit-generated, eos, ids, 9, end_marker, e, err, sizeof(err));
            if (count < 1 || count > limit-generated || count > 9) goto fail;
        } else if (q36_session_eval(s, token, err, sizeof(err))) goto fail;
        groups++;
        for (int i = 0; i < count; i++) {
            size_t len = 0;
            char *text = q36_chat_stream_text(e, ids[i], false, &chat, &len);
            if (!text || len > PS5_REPLY_MAX-reply->len) {
                free(text);
                goto fail;
            }
            memcpy(reply->text+reply->len, text, len);
            reply->len += len;
            free(text);
            q36_tokens_push(&input, ids[i]);
            generated++;
        }
#ifdef Q36_PS5_UI
        if (cfg->ui && !c->warming) {
            reply->text[reply->len]=0;
            if (!ps5_ui_stream(reply,generated,ps5_now_ms()-ready)) {
                q36_tokens_free(&input);
                q36_tokens_free(&c->history);
                q36_session_invalidate(s);
                return 499;
            }
        }
#endif
    }
    uint64_t end = ps5_now_ms();
    reply->text[reply->len] = 0;
    if ((cfg->port || cfg->ui) && !c->warming) {
        q36_tokens_push(&input, eos);
        if (!q36_engine_is_muse(e)) q36_tokenize_rendered_chat(e, "\n", &input);
        q36_tokens_free(&c->history);
        c->history = input;
    } else q36_tokens_free(&input);
    Q36_PS5_LOG("q36-ps5: %s status=0, tokens=%d, groups=%d, prefill=%d in %zu ms, decode=%zu ms\n",
                c->warming ? "warmup" : "generation", generated, groups, prefill,
                (size_t)(ready-start), (size_t)(end-ready));
    Q36_PS5_LOG("q36: prefill: %.2f t/s, generation: %.2f t/s\n",
                ready > start ? 1000.0*prefill/(ready-start) : 0,
                end > ready ? 1000.0*generated/(end-ready) : 0);
    q36_ps5_gpu_status("generation end");
    q36_ps5_save_pipelines();
    return 0;
fail:
    Q36_PS5_LOG("q36-ps5: generation status=1, tokens=%d, %s\n", generated, err);
    q36_tokens_free(&input);
    q36_session_invalidate(s);
    return 500;
}

static int generate(void *state, const char *prompt, ps5_reply *reply) {
    int rc=turn(state,prompt,reply,false);
#ifdef Q36_PS5_UI
    if (rc || !prompt || !ps5_ui_agent()) return rc;
    conversation *c=state;
    char result[PS5_FILE_MAX+1];
    for (int step=0;step<6;step++) {
        int action=ps5_agent_call(c->cfg->directory,reply->text,result,sizeof(result));
        if (action==PS5_AGENT_TEXT) return 0;
        if (action==PS5_AGENT_DECLINED) {
            turn(state,NULL,NULL,false);
            reply->len=snprintf(reply->text,PS5_REPLY_MAX,"Change declined. Chat cleared.");
            return 0;
        }
        reply->len=0;
        if ((rc=turn(state,result,reply,true))) return rc;
    }
    if (ps5_agent_pending(reply->text)) {
        turn(state,NULL,NULL,false);
        reply->len=snprintf(reply->text,PS5_REPLY_MAX,"Tool limit reached. Chat cleared.");
    }
#endif
    return rc;
}

int ps5_run(const ps5_config *cfg, const char *prompt) {
#ifdef Q36_PS5_UI
    if (cfg->ui && !ps5_ui_start()) return 0;
#endif
    conversation c = {.cfg=cfg, .trace=-1};
    char output[256], trace[256];
    snprintf(output, sizeof(output), "%s/output.txt", cfg->directory);
    snprintf(trace, sizeof(trace), "%s/logits.txt", cfg->directory);
    if (!cfg->port && !cfg->ui) {
        unlink(output);
        unlink(trace);
    }
    q36_ps5_gpu_config(cfg->cache ? cfg->directory : NULL, cfg->tune);
    q36_engine_options opt = {
        .backend=Q36_BACKEND_VULKAN, .model_path=cfg->model,
        .cache_type_k=q36_default_kv_cache_type_k(Q36_BACKEND_VULKAN, false),
        .cache_type_v=q36_default_kv_cache_type_v(Q36_BACKEND_VULKAN, false),
        .n_threads=2, .context_size=cfg->ctx, .mtp_draft_tokens=cfg->mtp,
        .mtp_path=cfg->mtp ? cfg->model : NULL
    };
    if (q36_engine_open(&c.engine, &opt)) {
#ifdef Q36_PS5_UI
        ps5_ui_error("Cannot load model. Check model.gguf or model.txt.");
#endif
        return 1;
    }
    q36_engine_apply_kv_defaults(c.engine, &opt.cache_type_k, &opt.cache_type_v);
    int rc = 1;
    ps5_reply reply = {.text=malloc(PS5_REPLY_MAX+1)};
    if (!reply.text || q36_session_create(&c.session, c.engine, cfg->ctx)) goto done;
    if (cfg->warmup) {
#ifdef Q36_PS5_UI
        ps5_ui_loading("Warming up",0,0);
#endif
        c.warming = true;
        if (generate(&c, "Say hello.", &reply)) goto done;
        generate(&c, NULL, NULL);
        c.warming = false;
        reply.len = 0;
    }
#ifdef Q36_PS5_UI
    if (cfg->ui) {
        rc=ps5_ui_session(prompt,generate,&c,&reply);
        goto done;
    }
#endif
    if (cfg->port) {
        rc = ps5_serve(cfg, generate, &c);
    } else {
        if (cfg->validate) {
            c.trace = open(trace, O_WRONLY | O_CREAT | O_TRUNC, 0600);
            if (c.trace < 0) goto done;
        }
        if (generate(&c, prompt, &reply)) goto done;
        int fd = open(output, O_WRONLY | O_CREAT | O_TRUNC, 0600);
        if (fd < 0) goto done;
        bool ok = ps5_write(fd, reply.text, reply.len);
        if (!close(fd) && ok) rc = 0;
    }
done:
#ifdef Q36_PS5_UI
    if (rc) ps5_ui_error("Cannot start the session.");
#endif
    if (c.trace >= 0 && close(c.trace)) rc = 1;
    if (rc) q36_ps5_log("q36-ps5: request or output failed\n");
    free(reply.text);
    q36_tokens_free(&c.history);
    if (c.session) q36_session_free(c.session);
    q36_engine_close(c.engine);
    return rc;
}
