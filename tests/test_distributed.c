/* Exercise the actual framing, worker session lifecycle and prefill window
 * with a tiny recurrent stage, without loading a GGUF or requiring a GPU. */
#include "../q36_distributed.c"
#include <assert.h>
#include <math.h>
#include <signal.h>
#include <sys/wait.h>

struct q36_engine { q36_dist_engine *dist; float *dirs; };
struct q36_session {
    q36_engine *engine;
    uint32_t pos, ctx, width;
    float state, attn, ffn;
    uint32_t prompt_pos;
    float prompt_state;
    int progress, cancel_after;
    bool cancel, spec;
    uint32_t spec_pos, spec_n, mtp_pos;
    float history[Q36_DIST_VERIFY_MAX], rows[64];
    float candidate_logits[3];
    unsigned projections, batches, largest_batch;
};

q36_dist_engine *q36_engine_distributed(q36_engine *e) { return e->dist; }
bool q36_engine_set_steering_bank(q36_engine *e, float *dirs) {
    free(e->dirs);
    e->dirs = dirs;
    return true;
}
float q36_session_directional_steering_attn(q36_session *s) { return s->attn; }
float q36_session_directional_steering_ffn(q36_session *s) { return s->ffn; }
int q36_session_set_directional_steering(q36_session *s, float attn, float ffn) {
    if (!isfinite(attn) || !isfinite(ffn) || fabsf(attn)>100 || fabsf(ffn)>100) return 1;
    s->attn = attn;
    s->ffn = ffn;
    return 0;
}
bool q36_session_distributed_cancelled(q36_session *s) { return s->cancel; }
void q36_session_distributed_progress(q36_session *s, int current, int total) {
    assert(current <= total);
    s->progress = current;
    if (s->cancel_after && current >= s->cancel_after) s->cancel = true;
}
int q36_session_create(q36_session **out, q36_engine *e, int ctx) {
    *out = calloc(1, sizeof(**out));
    assert(*out);
    (*out)->engine = e;
    (*out)->ctx = (uint32_t)ctx;
    (*out)->width = dist_hidden_width(&e->dist->info);
    return 0;
}
void q36_session_free(q36_session *s) { free(s); }
int q36_session_layer_slice_reset(q36_session *s, char *err, size_t errlen) {
    (void)err; (void)errlen;
    s->pos = 0;
    s->prompt_pos = 0;
    s->state = 0;
    s->spec = false;
    s->mtp_pos = 0;
    return 0;
}
int q36_session_nano_state(q36_session *s,unsigned pos,bool load,q36_state_io io,void *ud) {
    if (!load && pos!=s->pos) return 1;
    /* Exercise a payload that crosses the transfer block boundary. */
    float rows[16391];
    if (!load) for (unsigned i=0;i<16391;i++) rows[i]=s->state+i;
    if (io(ud,rows,sizeof(rows))) return 1;
    if (load) {
        for (unsigned i=0;i<16391;i++) assert(rows[i]==rows[0]+i);
        s->pos=pos;
        s->state=rows[0];
    }
    return 0;
}
int q36_session_qwen_state(q36_session *s,unsigned pos,bool load,q36_slice_info *info,
                           q36_state_io io,void *ud) {
    if (io) return q36_session_nano_state(s,pos,load,io,ud);
    info->bytes=16391*sizeof(float);
    info->layout=UINT64_C(0x1234567887654321);
    return 0;
}
static int copy_state(void *ud,void *data,size_t bytes) {
    unsigned char **p=ud;
    memcpy(*p,data,bytes);
    *p+=bytes;
    return 0;
}
static int read_state(void *ud,void *data,size_t bytes) {
    unsigned char **p=ud;
    memcpy(data,*p,bytes);
    *p+=bytes;
    return 0;
}
static int short_state(void *ud,void *data,size_t bytes) {
    size_t *left=ud;
    if (bytes>*left) return 1;
    memset(data,0,bytes);
    *left-=bytes;
    return 0;
}
bool q36_session_layer_slice_prompt(q36_session *s, uint32_t pos, bool restore) {
    if (s->spec || !pos || pos != (restore ? s->prompt_pos : s->pos)) return false;
    if (restore) {
        s->pos = pos;
        s->state = s->prompt_state;
        s->prompt_pos = 0;
    } else {
        s->prompt_pos = pos;
        s->prompt_state = s->state;
    }
    return true;
}
int q36_session_eval_layer_slice(q36_session *s, const int *tokens,
        uint32_t n, uint32_t pos, uint32_t first, uint32_t last,
        const float *input, float *output, bool output_logits,
        float *logits, const q36_dist_vision *vision, char *err, size_t errlen) {
    (void)last;
    assert(!output_logits);
    if (pos != s->pos || !n || pos + n > s->ctx)
        return dist_error(err, errlen, "fake stage position mismatch");
    s->batches++;
    if (n > s->largest_batch) s->largest_batch = n;
    uint32_t width = s->width ? s->width : 2;
    for (uint32_t i = 0; i < n; i++) {
        if (tokens[i] < 0) return dist_error(err, errlen, "invalid token");
        float value = first ? input[i * width] : (float)tokens[i];
        if (first) for (uint32_t j = 1; j < width; j++)
            assert(input[i*width+j] == -value*j);
        if (vision) {
            if (vision->grid_width) {
                uint32_t offset = pos + i - vision->image_start;
                assert(offset < vision->grid_width * vision->grid_height);
                assert((vision->embeddings == NULL) == (first != 0));
                if (!first) value = vision->embeddings[2u*offset];
                value += offset % vision->grid_width + 2u*(offset / vision->grid_width);
            }
            value += vision->rope_delta;
        }
        if (first) value += s->attn + s->ffn;
        s->state += value;
        s->rows[2u*i] = s->state;
        s->rows[2u*i + 1u] = -s->state;
        if (s->spec) {
            assert(s->spec_n < Q36_DIST_VERIFY_MAX);
            s->history[s->spec_n++] = s->state;
        }
        if (output) {
            output[i*width] = s->state;
            for (uint32_t j = 1; j < width; j++) output[i*width+j] = -s->state*j;
        }
    }
    if (output_logits) {
        logits[0] = s->state;
        logits[1] = -s->state;
        logits[2] = (float)(pos + n);
    }
    s->pos += n;
    return 0;
}

int q36_session_read_final_hidden(q36_session *s, uint32_t n,
        float *hidden, char *err, size_t errlen) {
    (void)n; (void)err; (void)errlen;
    hidden[0] = s->state;
    hidden[1] = -s->state;
    return 0;
}
int q36_session_project_logits(q36_session *s, const float *hidden,
        float *logits, char *err, size_t errlen) {
    (void)s; (void)err; (void)errlen;
    logits[0] = hidden[0];
    logits[1] = hidden[1];
    logits[2] = fabsf(hidden[0]) * .001f;
    return 0;
}

int q36_session_pipeline_project(q36_session *s, const float *hidden,
        const int *pending, uint32_t count,
        int excluded, int *top, char *err, size_t len) {
    (void)pending; (void)count;
    float *logits = s->candidate_logits;
    int rc = q36_session_project_logits(s, hidden, logits, err, len);
    *top = -1;
    for (int i = 0; i < 3; i++)
        if (i != excluded && (*top < 0 || logits[i] > logits[*top])) *top = i;
    s->projections++;
    return rc;
}
int q36_session_pipeline_verify_block(q36_session *s, const int *tokens, uint32_t count,
        const float *hidden, int eos, int excluded, char *err, size_t len) {
    for (uint32_t t = 0; t < count; t++) {
        for (uint32_t j = 1; j < s->width; j++)
            assert(hidden[t * s->width + j] == -hidden[t * s->width] * j);
        int top;
        if (q36_session_pipeline_project(s,hidden+t*s->width,tokens,t+1,excluded,&top,err,len)) return -1;
        if (t+1==count || tokens[t]==eos || tokens[t+1]!=top) return t+1;
    }
    return -1;
}
int q36_session_pipeline_draft(q36_session *s, uint32_t pos, int token,
        float *hidden, char *err, size_t len) {
    (void)s; (void)pos; (void)token; (void)hidden;
    return dist_error(err, len, "fake worker did not load a predictor");
}
int q36_session_pipeline_spec_draft_history(q36_session *s, char *err, size_t len) {
    (void)s; (void)err; (void)len;
    return 0;
}
int q36_session_pipeline_read_logits(q36_session *s, float *logits,
        char *err, size_t len) {
    (void)err; (void)len;
    memcpy(logits, s->candidate_logits, 3 * sizeof(float));
    return 0;
}

int q36_session_read_final_rows(q36_session *s, uint32_t n, float *hidden, char *err, size_t len) {
    (void)err; (void)len;
    assert(n <= 32);
    memcpy(hidden, s->rows, n * 2u * sizeof(float));
    return 0;
}
int q36_session_pipeline_mtp_catchup(q36_session *s, const int *tokens,
        uint32_t n, uint32_t pos, const float *hidden, char *err, size_t len) {
    (void)tokens; (void)hidden;
    if (pos != s->mtp_pos) return dist_error(err, len, "fake MTP history mismatch");
    s->mtp_pos += n;
    return 0;
}
int q36_session_pipeline_spec_begin(q36_session *s, char *err, size_t len) {
    if (s->spec) return dist_error(err, len, "nested fake transaction");
    s->spec = true;
    s->spec_pos = s->pos;
    s->spec_n = 0;
    return 0;
}
int q36_session_pipeline_spec_commit(q36_session *s, uint32_t count, char *err, size_t len) {
    if (!s->spec || !count || count > s->spec_n) return dist_error(err, len, "bad fake commit");
    s->state = s->history[count - 1u];
    s->pos = s->spec_pos + count;
    s->spec = false;
    return 0;
}

static void *worker_main(void *arg) {
    q36_dist_engine *d = arg;
    char err[256];
    dist_worker_loop(d, d->fd, err, sizeof(err));
    close(d->fd);
    return NULL;
}

static int parse(int argc, char **argv, q36_dist_options *opt) {
    char err[256];
    for (int i = 1; i < argc; i++) {
        int rc = q36_dist_parse_cli_arg(argv[i], &i, argc, argv, opt, err, sizeof(err));
        if (rc != Q36_DIST_CLI_MATCHED) return 1;
    }
    return q36_dist_prepare_engine_options(opt, NULL, err, sizeof(err));
}

static void test_options(void) {
    q36_dist_options opt = {0};
    char *good[] = {"q36", "--role", "coordinator", "--layers", "0:19", "--listen", "127.0.0.1", "9911",
                    "--dist-prefill-window", "3", "--dist-prefill-chunk", "8"};
    assert(!parse(12, good, &opt));
    assert(opt.layers.start == 0 && opt.layers.end == 19 && opt.prefill_window == 3);
    char *worker[] = {"q36", "--role", "worker", "--layers", "20:output", "--coordinator", "::1", "9911"};
    memset(&opt, 0, sizeof(opt));
    assert(!parse(8, worker, &opt) && opt.layers.has_output);
    worker[5] = "--listen";
    memset(&opt, 0, sizeof(opt));
    assert(!parse(8, worker, &opt) && opt.listen_port == 9911);
    good[5] = "--worker";
    memset(&opt, 0, sizeof(opt));
    assert(!parse(12, good, &opt) && opt.worker_port == 9911);
    opt.listen_host = "127.0.0.1";
    opt.listen_port = 9911;
    assert(q36_dist_prepare_engine_options(&opt, NULL, NULL, 0));
    worker[5] = "--worker";
    memset(&opt, 0, sizeof(opt));
    assert(parse(8, worker, &opt));
    good[5] = "--coordinator";
    memset(&opt, 0, sizeof(opt));
    assert(parse(12, good, &opt));
    const char *bad[][4] = {
        {"q36", "--layers", "-1:20", NULL}, {"q36", "--layers", "3:2", NULL},
        {"q36", "--layers", "0:", NULL}, {"q36", "--layers", "0:4294967296", NULL},
        {"q36", "--role", "peer", NULL}, {"q36", "--role", NULL, NULL},
        {"q36", "--dist-prefill-window", "65", NULL}, {"q36", "--dist-prefill-chunk", "0", NULL},
        {"q36", "--layers", "0:1", NULL}, {"q36", "--listen", "127.0.0.1", "70000"},
    };
    for (size_t j = 0; j < sizeof(bad)/sizeof(*bad); j++) {
        int argc = 0;
        while (argc < 4 && bad[j][argc]) argc++;
        memset(&opt, 0, sizeof(opt));
        assert(parse(argc, (char **)bad[j], &opt));
    }
}

static bool next_prefix(q36_session *s,float *prefix,void *arg) {
    int *token=arg;
    char err[128];
    return !q36_session_eval_layer_slice(s,token,1,s->pos,0,1,NULL,prefix,false,NULL,NULL,err,sizeof(err));
}

static void test_pipeline(uint32_t window, uint32_t width) {
    int fds[2];
    assert(!socketpair(AF_UNIX, SOCK_STREAM, 0, fds));
    q36_dist_engine coord = {.fd=fds[0], .listener=-1, .next_id=1, .generation=1,
        .info={.n_layers=4, .n_embd=2, .n_hidden=width, .n_vocab=3, .prefill_cap=3, .layer_start=0, .layer_end=1},
        .peer={.prefill_cap=2, .context_size=32}, .opt={.prefill_window=window}};
    assert(!pthread_mutex_init(&coord.mutex, NULL));
    q36_engine engine = {0};
    q36_dist_engine worker = {.fd=fds[1], .engine=&engine,
        .info={.n_embd=2, .n_hidden=width, .n_vocab=3, .prefill_cap=2, .context_size=32, .layer_start=2, .layer_end=3}};
    bool steer = width == 8;
    if (width==6) {
        coord.peer.context_size=worker.info.context_size=Q36_CONTEXT_MAX;
        coord.info.nano=worker.info.nano=true;
        coord.info.mtp=worker.peer.mtp=true;
    }
    coord.info.qwen_state=coord.peer.qwen_state=worker.info.qwen_state=worker.peer.qwen_state=width!=6;
    coord.peer.steering = worker.peer.steering = steer;
    coord.info.prompt = coord.peer.prompt = worker.info.prompt = worker.peer.prompt = steer || width==6;
    engine.dist = &worker;
    pthread_t thread;
    assert(!pthread_create(&thread, NULL, worker_main, &worker));
    q36_dist_session *a, *b;
    assert(!q36_dist_session_create(&a, &coord, coord.peer.context_size));
    assert(!q36_dist_session_create(&b, &coord, 32));
    q36_session owner = {.ctx=a->ctx,.width=width}, other = {.ctx=32,.width=width};
    int tokens[] = {1, 2, 3, 4, 5, 6, 7};
    q36_tokens empty = {0}, prompt = {.v=tokens, .len=7};
    float logits[3];
    char err[256];
    if (steer) assert(!q36_session_set_directional_steering(&owner,-0.5f,1.5f));
    assert(!q36_dist_session_sync(a, &owner, &empty, &prompt, logits, err, sizeof(err)));
    assert(logits[0] == (steer ? 91 : 84) && logits[1] == -logits[0] && owner.pos == 7 && owner.progress == 7);
    assert(owner.batches == 3 && owner.largest_batch == 3);
    assert(q36_dist_session_prompt(a, &owner, 7, false) == (steer || width==6));
    if (steer) assert(!q36_session_set_directional_steering(&owner,0,0.25f));
    assert(!q36_dist_session_eval(a, &owner, &prompt, 8, logits, err, sizeof(err)));
    assert(logits[0] == (steer ? 127.25f : 120) && owner.pos == 8 && owner.progress == 7);
    assert(!q36_dist_session_sync(b, &other, &empty, &prompt, logits, err, sizeof(err)));
    assert(logits[0] == 84);
    if (steer) {
        assert(!q36_dist_session_prompt(a, &owner, 6, true));
        assert(q36_dist_session_prompt(a, &owner, 7, true));
        assert(!q36_dist_session_prompt(a, &owner, 7, true));
        assert(owner.pos == 7 && owner.state == 28);
        assert(!q36_dist_session_eval(a, &owner, &prompt, 9, logits, err, sizeof(err)));
        assert(logits[0] == 128.25f && owner.pos == 8);
        /* A local copy alone must never count as a pipeline checkpoint. */
        assert(q36_session_layer_slice_prompt(&owner, 8, false));
        assert(!q36_dist_session_prompt(a, &owner, 8, true));
        assert(q36_dist_session_prompt(b, &other, 7, false));
    }
    assert(!q36_session_set_directional_steering(&owner,0,0));
    /* A divergent timeline must clear both stages' recurrent history. */
    prompt.len = 3;
    assert(!q36_dist_session_sync(a, &owner, &empty, &prompt, logits, err, sizeof(err)));
    assert(logits[0] == 10 && owner.pos == 3);
    prompt.len = 5;
    q36_tokens prefix = {.v=tokens, .len=3};
    assert(!q36_dist_session_sync(a, &owner, &prefix, &prompt, logits, err, sizeof(err)));
    assert(logits[0] == 35);
    if (coord.info.qwen_state) {
        float rows[16391];
        unsigned char *p=(unsigned char *)rows;
        q36_slice_info info;
        assert(!q36_dist_qwen_info(a,&owner,5,false,&info));
        assert(info.bytes==sizeof(rows) && info.layout==UINT64_C(0x1234567887654321));
        assert(!q36_dist_state(a,&owner,5,false,info.bytes,copy_state,&p));
        assert(rows[0]==35 && rows[16390]==35+16390);
        q36_dist_session *fresh;
        assert(!q36_dist_session_create(&fresh,&coord,32));
        assert(!q36_dist_session_live(fresh) && !q36_dist_state_ready(fresh));
        assert(q36_dist_qwen_info(fresh,&owner,5,false,&info));
        assert(!q36_dist_qwen_info(fresh,&owner,5,true,&info));
        p=(unsigned char *)rows;
        assert(!q36_dist_state(fresh,&owner,5,true,info.bytes,read_state,&p));
        assert(q36_dist_session_live(fresh) && q36_dist_state_ready(fresh));
        q36_session restored={.ctx=32,.width=width,.pos=5,.state=15};
        assert(!q36_dist_session_eval(fresh,&restored,&prompt,6,logits,err,sizeof(err)));
        assert(logits[0]==56 && !restored.progress);
        q36_dist_session_free(fresh);
    }
    if (coord.info.nano) {
        float rows[16391],frame[6],hidden[2];
        unsigned char *p=(unsigned char *)rows;
        assert(!q36_dist_state(a,&owner,5,false,sizeof(rows),copy_state,&p));
        assert(rows[0]==35 && rows[16390]==35+16390);
        assert(owner.mtp_pos==5 && next_prefix(&owner,frame,tokens+5));
        q36_dist_session_lock(a);
        assert(q36_dist_session_overlap(a,&owner,6,5,frame,hidden,logits,next_prefix,tokens+6,err,sizeof(err))==1);
        assert(logits[0]==56 && hidden[1]==-56 && frame[0]==28);
        assert(q36_dist_session_overlap(a,&owner,7,6,frame,hidden,logits,NULL,NULL,err,sizeof(err))==1);
        assert(logits[0]==84 && hidden[1]==-84);
        q36_dist_session_unlock(a);
        p=(unsigned char *)rows;
        /* Restore the fixture just before the last token. This exercises
         * large positions in both the checkpoint and work frames. */
        q36_tokens tail={.len=Q36_CONTEXT_MAX-1};
        assert(!q36_dist_state(a,&owner,tail.len,true,sizeof(rows),read_state,&p));
        owner.pos=owner.mtp_pos=tail.len;
        owner.state=15;
        assert(!q36_dist_session_eval(a,&owner,&tail,6,logits,err,sizeof(err)));
        assert(owner.pos==Q36_CONTEXT_MAX && logits[0]==56);
        p=(unsigned char *)rows;
        assert(!q36_dist_state(a,&owner,5,true,sizeof(rows),read_state,&p));
        owner.pos=owner.mtp_pos=5;
        owner.state=15;
        assert(!q36_dist_session_eval(a,&owner,&prompt,6,logits,err,sizeof(err)));
        assert(logits[0]==56);
        assert(!q36_dist_session_sync(a,&owner,&empty,&prompt,logits,err,sizeof(err)));
    }
    /* A short file after the first transfer block must tear down the
     * route too. Otherwise the worker is still waiting for the tail. */
    if (width==2 && window==3) {
        size_t left=65536;
        assert(q36_dist_state(a,&owner,5,true,16391*sizeof(float),short_state,&left));
        assert(!left && !q36_dist_session_live(a));
    } else {
        if (steer) owner.ffn = NAN;
        assert(q36_dist_session_eval(a, &owner, &prompt, steer ? 6 : -1, logits, err, sizeof(err)));
        if (steer) assert(strstr(err, "invalid pipeline steering scales"));
        owner.ffn = 0;
    }
    assert(coord.fd == -1);
    pthread_join(thread, NULL);
    /* A new worker has no KV state: recreate each session and replay its tokens. */
    assert(!socketpair(AF_UNIX, SOCK_STREAM, 0, fds));
    coord.fd = fds[0];
    coord.generation++;
    worker.fd = fds[1];
    assert(!pthread_create(&thread, NULL, worker_main, &worker));
    assert(!q36_dist_session_live(b) && !q36_dist_state_ready(b));
    assert(!q36_dist_session_prompt(b, &other, 7, true));
    assert(!q36_dist_session_eval(a, &owner, &prompt, 6, logits, err, sizeof(err)));
    assert(logits[0] == 56 && owner.pos == 6);
    assert(!q36_dist_session_sync(b, &other, &prompt, &prompt, logits, err, sizeof(err)));
    assert(logits[0] == 35);
    q36_dist_session_free(b);
    owner.cancel_after = 3;
    owner.progress = 0;
    assert(q36_dist_session_sync(a, &owner, &empty, &prompt, logits, err, sizeof(err)) == Q36_SESSION_SYNC_INTERRUPTED);
    assert(coord.fd == -1 && owner.progress == 3);
    q36_dist_session_free(a);
    pthread_join(thread, NULL);
    pthread_mutex_destroy(&coord.mutex);
}

static void test_vision(bool steer) {
    int fds[2];
    assert(!socketpair(AF_UNIX, SOCK_STREAM, 0, fds));
    q36_dist_engine coord = {.fd=fds[0], .listener=-1, .next_id=1, .generation=1,
        .info={.n_embd=2, .n_hidden=8, .mtp=true, .vision=true, .prefill_cap=3, .layer_end=1},
        .peer={.vision=true, .prefill_cap=2, .context_size=32}};
    assert(!pthread_mutex_init(&coord.mutex, NULL));
    q36_engine engine = {0};
    q36_dist_engine worker = {.fd=fds[1], .engine=&engine, .peer={.vision=true, .mtp=true},
        .info={.n_embd=2, .n_hidden=8, .vision=true, .prefill_cap=2, .context_size=32,
               .layer_start=2, .layer_end=3}};
    coord.peer.steering = worker.peer.steering = steer;
    engine.dist = &worker;
    pthread_t thread;
    assert(!pthread_create(&thread, NULL, worker_main, &worker));
    q36_dist_session *s;
    assert(!q36_dist_session_create(&s, &coord, 32));
    q36_session owner = {.ctx=32, .width=8, .ffn=steer ? 0.25f : 0};
    int tokens[] = {1, 2, 0, 0, 0, 0, 3};
    q36_tokens empty = {0}, prompt = {.v=tokens, .len=7};
    float data[] = {1, 0, 2, 0, 3, 0, 4, 0};
    q36_vision_span span = {.token_start=2, .embedding={.data=data, .token_count=4,
        .grid_width=2, .grid_height=2}};
    float logits[3];
    char err[256];
    assert(!q36_dist_session_set_vision(s, &span, 1, err, sizeof(err)));
    memset(data, 0, sizeof(data));
    assert(!q36_dist_session_sync(s, &owner, &empty, &prompt, logits, err, sizeof(err)));
    assert(logits[0] == 70 + 7*owner.ffn && owner.progress == 7 && !owner.mtp_pos);
    dist_disconnect(&coord);
    pthread_join(thread, NULL);
    assert(!socketpair(AF_UNIX, SOCK_STREAM, 0, fds));
    coord.fd = fds[0];
    coord.generation++;
    worker.fd = fds[1];
    assert(!pthread_create(&thread, NULL, worker_main, &worker));
    assert(!q36_dist_session_eval(s, &owner, &prompt, 4, logits, err, sizeof(err)));
    assert(logits[0] == 90 + 8*owner.ffn && owner.pos == 8);
    q36_dist_session_free(s);
    dist_disconnect(&coord);
    pthread_join(thread, NULL);
    pthread_mutex_destroy(&coord.mutex);
}

static void test_speculation(uint32_t window, uint32_t width, bool lookup) {
    int fds[2];
    assert(!socketpair(AF_UNIX, SOCK_STREAM, 0, fds));
    q36_dist_engine coord = {.fd=fds[0], .listener=-1, .next_id=1, .generation=1,
        .info={.n_layers=4, .n_embd=2, .n_hidden=width, .n_vocab=3, .prefill_cap=3, .mtp=true,
               .speculation=true, .layer_start=0, .layer_end=1},
        .peer={.prefill_cap=2, .context_size=32, .speculation=true}, .opt={.prefill_window=window}};
    assert(!pthread_mutex_init(&coord.mutex, NULL));
    q36_engine engine = {0};
    q36_dist_engine worker = {.fd=fds[1], .engine=&engine, .peer={.mtp=true},
        .info={.n_embd=2, .n_hidden=width, .n_vocab=3, .prefill_cap=2, .context_size=32,
               .speculation=true, .layer_start=2, .layer_end=3}};
    if (lookup) {
        coord.info.lookup=coord.peer.lookup=worker.info.lookup=worker.peer.lookup=true;
        coord.peer.prefill_cap=worker.info.prefill_cap=4;
    }
    engine.dist = &worker;
    pthread_t thread;
    assert(!pthread_create(&thread, NULL, worker_main, &worker));
    q36_dist_session *session;
    assert(!q36_dist_session_create(&session, &coord, 32));
    q36_session owner = {.ctx=32, .width=width};
    int history[32] = {1, 2, 3, 4, 5, 6, 7};
    q36_tokens empty = {0}, checkpoint = {.v=history, .len=7};
    float logits[3]; char err[256];
    assert(!q36_dist_session_sync(session, &owner, &empty, &checkpoint, logits, err, sizeof(err)));
    assert(owner.mtp_pos == 7);
    assert(owner.batches == 3 && owner.largest_batch == 3);
    int cases[][3] = {{1,0,0}, {1,0,2}, {1,2,2}, {1,0,0}, {1,2,2}};
    int accepted[] = {3,2,1,2,3};
    uint32_t draft = width > 2 ? q36_dist_session_verify_cap(session) : 3;
    assert(draft==(width>2 && !lookup ? 2u : 3u));
    for (unsigned c = 0; c < sizeof(cases)/sizeof(*cases); c++) {
        unsigned projected = owner.projections;
        int count = q36_dist_session_speculate(session, &owner, &checkpoint,
            cases[c], draft, c == 3 ? 0 : -1, c == 4 ? 0 : -1, logits, err, sizeof(err));
        assert(count == (accepted[c] > (int)draft ? (int)draft : accepted[c]));
        assert(owner.projections - projected == (unsigned)count);
        for (int i = 0; i < count; i++) history[checkpoint.len++] = cases[c][i];
        assert(owner.pos == (uint32_t)checkpoint.len && owner.mtp_pos == owner.pos);
        float prefix = 0, suffix = 0;
        for (int i = 0; i < checkpoint.len; i++) { prefix += history[i]; suffix += prefix; }
        assert(owner.state == prefix && logits[0] == suffix && logits[1] == -suffix);
    }
    assert(!q36_dist_session_eval(session, &owner, &checkpoint, 2, logits, err, sizeof(err)));
    history[checkpoint.len++] = 2;
    owner.cancel = true;
    assert(q36_dist_session_speculate(session, &owner, &checkpoint,
        cases[0], draft, -1, -1, logits, err, sizeof(err)) < 0 && coord.fd == -1);
    q36_dist_session_free(session);
    pthread_join(thread, NULL);
    pthread_mutex_destroy(&coord.mutex);
}

typedef struct { int fd; uint8_t *data; uint32_t bytes; } duplex_job;
static void *duplex_peer(void *opaque) {
    duplex_job *j = opaque;
    assert(!dist_send(j->fd, DIST_RESULT, j->data, j->bytes, NULL));
    uint32_t type, bytes; uint8_t *data; char err[128];
    assert(!dist_recv(j->fd, &type, &data, &bytes, NULL, err, sizeof(err)));
    assert(type == DIST_WORK && bytes == j->bytes && !memcmp(data, j->data, bytes));
    free(data);
    return NULL;
}
static void test_duplex(void) {
    int fds[2], small = 1024;
    assert(!socketpair(AF_UNIX, SOCK_STREAM, 0, fds));
    for (int i = 0; i < 2; i++) {
        assert(!setsockopt(fds[i], SOL_SOCKET, SO_SNDBUF, &small, sizeof(small)));
        assert(!setsockopt(fds[i], SOL_SOCKET, SO_RCVBUF, &small, sizeof(small)));
    }
    uint32_t bytes = 256u * 1024u;
    uint8_t *payload = malloc(bytes); assert(payload);
    for (uint32_t i = 0; i < bytes; i++) payload[i] = (uint8_t)(i * 13u);
    duplex_job job = {fds[1], payload, bytes};
    dist_write send = {.fd=fds[0], .data=payload, .bytes=bytes};
    pthread_t peer, writer;
    assert(!pthread_create(&peer, NULL, duplex_peer, &job));
    assert(!pthread_create(&writer, NULL, dist_writer, &send));
    uint32_t type, received; uint8_t *data; char err[128];
    assert(!dist_recv(fds[0], &type, &data, &received, NULL, err, sizeof(err)));
    assert(type == DIST_RESULT && received == bytes && !memcmp(data, payload, bytes));
    free(data);
    pthread_join(writer, NULL); pthread_join(peer, NULL);
    assert(!send.result);
    close(fds[0]); close(fds[1]);
    assert(!socketpair(AF_UNIX, SOCK_STREAM, 0, fds));
    send.fd = fds[0]; send.result = 0;
    assert(!pthread_create(&writer, NULL, dist_writer, &send));
    shutdown(fds[0], SHUT_RDWR);
    pthread_join(writer, NULL);
    assert(send.result);
    close(fds[0]); close(fds[1]); free(payload);
}

static void test_frames(void) {
    int fds[2];
    assert(!socketpair(AF_UNIX, SOCK_STREAM, 0, fds));
    uint32_t h[] = {htonl(DIST_MAGIC), htonl(DIST_WORK), htonl(DIST_MAX_FRAME + 1u)};
    assert(!dist_io(fds[0], h, sizeof(h), true, NULL));
    uint32_t type, bytes;
    uint8_t *data;
    char err[256];
    assert(dist_recv(fds[1], &type, &data, &bytes, NULL, err, sizeof(err)) && !data);
    close(fds[0]); close(fds[1]);
    assert(!socketpair(AF_UNIX, SOCK_STREAM, 0, fds));
    close(fds[0]);
    assert(dist_recv(fds[1], &type, &data, &bytes, NULL, err, sizeof(err)) == DIST_TRANSPORT_ERROR && !data);
    close(fds[1]);
    uint8_t word[4];
    dist_put(word, UINT32_C(0xfedcba98));
    assert(word[0] == 0xfe && word[3] == 0x98 && dist_get(word) == UINT32_C(0xfedcba98));
    assert(!socketpair(AF_UNIX, SOCK_STREAM, 0, fds));
    q36_dist_engine worker = {.opt={.role=Q36_DISTRIBUTED_WORKER}, .info={.n_layers=4,.n_embd=2}};
    q36_session cancelled = {.cancel=true};
    assert(dist_send(fds[0], DIST_WORK, word, sizeof(word), &cancelled) && errno == ECANCELED);
    assert(!dist_send(fds[0], DIST_RESULT, NULL, 0, NULL));
    assert(!dist_send(fds[0], DIST_BANK, word, sizeof(word), NULL));
    assert(!dist_recv(fds[1], &type, &data, &bytes, NULL, err, sizeof(err)));
    assert(type == DIST_RESULT && !bytes && !*data);
    free(data);
    assert(dist_bank(&worker, fds[1], NULL, err, sizeof(err)));
    assert(strstr(err, "invalid pipeline steering bank"));
    close(fds[0]); close(fds[1]);
}

typedef struct { q36_dist_engine *engine; int fd, result; } hello_job;

static void *hello_main(void *opaque) {
    hello_job *job = opaque;
    char err[256];
    job->result = dist_hello(job->engine, job->fd, NULL, err, sizeof(err));
    return NULL;
}

static void test_hello(void) {
    for (int variant = 0; variant < 21; variant++) {
        int fds[2];
        assert(!socketpair(AF_UNIX, SOCK_STREAM, 0, fds));
        q36_dist_engine coord = {.opt={.role=Q36_DISTRIBUTED_COORDINATOR},
            .info={.n_layers=4, .n_embd=2, .n_vocab=3, .prefill_cap=8,
                   .context_size=32, .layer_start=0, .layer_end=1, .fingerprint=1234}};
        q36_dist_engine worker = coord;
        worker.opt.role = Q36_DISTRIBUTED_WORKER;
        worker.info.layer_start = 2;
        worker.info.layer_end = 3;
        if (variant == 1) worker.info.fingerprint++;
        if (variant == 2) worker.info.layer_start = 3;
        if (variant == 3) worker.info.n_vocab++;
        if (variant >= 4 && variant <= 6) {
            coord.info.mtp = true;
            coord.info.speculation = variant != 6;
            worker.info.speculation = variant != 4;
        }
        if (variant == 7 || variant == 8) coord.info.n_hidden = 8;
        if (variant == 8) worker.info.n_hidden = 8;
        if (variant == 9 || variant == 11) worker.info.vision = true;
        if (variant == 10 || variant == 11) coord.info.vision = true;
        if (variant == 12) coord.info.lookup=worker.info.lookup=true;
        q36_engine engine = {0};
        worker.engine = &engine;
        float bank[8] = {0, 0, 0, 0, 0.25f, -0.75f, 0, 0};
        if (variant == 13 || variant == 15) {
            coord.info.steering = true;
            coord.info.directions = bank;
        }
        if (variant == 14 || variant == 15) worker.info.steering = true;
        if (variant == 18) coord.info.qwen_state=worker.info.qwen_state=true;
        if (variant == 16 || variant == 18) coord.info.prompt = true;
        if (variant == 17 || variant == 18) worker.info.prompt = true;
        if (variant >= 19)
            coord.info.context_size=worker.info.context_size=Q36_CONTEXT_ALLOC_MAX+(variant==20);
        hello_job job = {&worker, fds[1], -1};
        pthread_t thread;
        assert(!pthread_create(&thread, NULL, hello_main, &job));
        char err[256];
        int result = dist_hello(&coord, fds[0], NULL, err, sizeof(err));
        pthread_join(thread, NULL);
        bool bad = (variant > 0 && variant < 8 && variant != 5) || variant == 13 || variant == 20;
        assert((result != 0) == bad);
        assert((job.result != 0) == bad);
        assert(coord.peer.vision == (variant == 11));
        assert(worker.peer.vision == (variant == 10 || variant == 11));
        assert(coord.peer.lookup==(variant==12) && worker.peer.lookup==(variant==12));
        assert(coord.peer.steering == (variant == 15) && worker.peer.steering == (variant == 15));
        assert(coord.peer.prompt == (variant == 18));
        assert(coord.peer.qwen_state == (variant == 18) && worker.peer.qwen_state==coord.peer.qwen_state);
        assert(worker.peer.prompt == coord.info.prompt);
        if (variant == 15) assert(engine.dirs && !memcmp(engine.dirs,bank,sizeof(bank)));
        else assert(!engine.dirs);
        free(engine.dirs);
        close(fds[0]); close(fds[1]);
    }
}

/* Older peers cannot negotiate the residual width independently of the head. */
static void test_legacy_peer(void) {
    for (uint32_t version = 1; version <= 3; version++) {
        int fds[2];
        assert(!socketpair(AF_UNIX, SOCK_STREAM, 0, fds));
        q36_dist_engine coord = {.opt={.role=Q36_DISTRIBUTED_COORDINATOR},
            .info={.n_layers=4, .n_embd=2, .n_vocab=3, .prefill_cap=8,
                   .context_size=32, .layer_start=0, .layer_end=1, .fingerprint=1234}};
        uint32_t words[] = {version, 4, 2, 3, 2, 3, 32, 8, 0, 1234};
        uint8_t hello[sizeof(words)];
        for (size_t i = 0; i < sizeof(words)/sizeof(*words); i++) dist_put(hello + 4*i, words[i]);
        assert(!dist_send(fds[1], DIST_HELLO, hello, sizeof(hello), NULL));
        char err[256];
        assert(dist_hello(&coord, fds[0], NULL, err, sizeof(err)));
        close(fds[0]); close(fds[1]);
    }
}

static void test_tcp_endpoint(const char *bind_host, const char *connect_host) {
    int listener = dist_endpoint(bind_host, 0, true);
    if (listener < 0 && !strcmp(bind_host, "::1") &&
        (errno == EAFNOSUPPORT || errno == EPROTONOSUPPORT || errno == EADDRNOTAVAIL)) {
        puts("distributed tests: IPv6 loopback unavailable, skipped");
        return;
    }
    assert(listener >= 0 && (fcntl(listener, F_GETFD) & FD_CLOEXEC));
    struct sockaddr_storage address;
    socklen_t size = sizeof(address);
    assert(!getsockname(listener, (struct sockaddr *)&address, &size));
    int port = address.ss_family == AF_INET6 ?
        ntohs(((struct sockaddr_in6 *)&address)->sin6_port) :
        ntohs(((struct sockaddr_in *)&address)->sin_port);
    q36_dist_engine coord = {.opt={.worker_host=connect_host, .worker_port=port}};
    q36_dist_engine worker = {.listener=listener, .opt={.listen_host=bind_host, .listen_port=port}};
    int client = dist_peer(&coord);
    assert(client >= 0 && (fcntl(client, F_GETFD) & FD_CLOEXEC));
    int peer = dist_peer(&worker);
    assert(peer >= 0);
    assert(fcntl(peer, F_GETFD) & FD_CLOEXEC);

    char payload[] = "TCP pipeline";
    assert(!dist_send(client, DIST_WORK, payload, sizeof(payload), NULL));
    uint32_t type, bytes;
    uint8_t *data;
    char err[256];
    assert(!dist_recv(peer, &type, &data, &bytes, NULL, err, sizeof(err)));
    assert(type == DIST_WORK && bytes == sizeof(payload) && !memcmp(data, payload, bytes));
    free(data);
    close(client); close(peer); close(listener);
}

/* An accepting proxy with no upstream must not cause a hot reconnect loop. */
static void test_retry_pacing(void) {
    int listener = dist_endpoint("127.0.0.1", 0, true);
    assert(listener >= 0);
    struct sockaddr_in address;
    socklen_t size = sizeof(address);
    assert(!getsockname(listener, (struct sockaddr *)&address, &size));
    pid_t child = fork();
    assert(child >= 0);
    if (!child) {
        close(listener);
        q36_dist_engine worker = {.opt={.role=Q36_DISTRIBUTED_WORKER,
            .coordinator_host="127.0.0.1", .coordinator_port=ntohs(address.sin_port)},
            .info={.n_layers=4, .n_embd=2, .n_vocab=3, .context_size=32,
                   .prefill_cap=2, .layer_start=2, .layer_end=3}};
        q36_engine engine = {.dist=&worker};
        _exit(q36_dist_run(&engine));
    }
    struct pollfd p = {listener, POLLIN, 0};
    bool first = poll(&p, 1, 5000) > 0, premature = false, retried = false;
    if (first) {
        int peer = accept(listener, NULL, NULL);
        assert(peer >= 0);
        close(peer);
        premature = poll(&p, 1, 100) > 0;
        if (!premature) retried = poll(&p, 1, 5000) > 0;
    }
    kill(child, SIGTERM);
    int status;
    assert(waitpid(child, &status, 0) == child);
    close(listener);
    assert(first && !premature && retried && WIFSIGNALED(status));
}

int main(void) {
    test_options();
    test_tcp_endpoint("127.0.0.1", "127.0.0.1");
    test_tcp_endpoint("127.0.0.1", "localhost");
    test_tcp_endpoint("0.0.0.0", "127.0.0.1");
    test_tcp_endpoint("::1", "::1");
    test_frames();
    test_duplex();
    test_hello();
    test_legacy_peer();
    test_pipeline(1,2);
    test_pipeline(3,2);
    test_pipeline(2,6);
    test_pipeline(1,8);
    test_pipeline(3,8);
    test_vision(false);
    test_vision(true);
    test_speculation(1,2,false);
    test_speculation(2,2,false);
    test_speculation(3,2,false);
    test_speculation(2,8,false);
    test_speculation(2,8,true);
    test_retry_pacing();
    puts("distributed tests: ok");
    return 0;
}
