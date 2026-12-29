#if !defined(Q36_NO_GPU) && !defined(Q36_METAL)
/* Host work is limited to disk gathers and sparse routing. Residuals, PLE
 * history, GDN state and attention caches remain Vulkan tensors. */
typedef struct {
    q36_kv_cache_type k, v;
    bool aligned, nvfp4;
} q36_q4_cache;

enum {
    Q4_R, Q4_XN, Q4_LO, Q4_GATE, Q4_INJ, Q4_X, Q4_BLOCK,
    Q4_QKV, Q4_CONV, Q4_Z, Q4_BETA, Q4_ALPHA, Q4_Q, Q4_K,
    Q4_GB, Q4_O, Q4_TMP, Q4_TMP2, Q4_TMP3, Q4_W, Q4_LOGITS, Q4_SEL, Q4_NBUF
};
typedef struct {
    q36_gpu_tensor *hidden, *residual, *input, *logits;
    uint32_t cached, misses, pause;
} q36_q4_mtp_gpu;

typedef struct {
    q36_gpu_tensor *state[Q4_SLOTS], *hist[Q4_SLOTS], *ple_hist, *index;
    float *input;
    int ple_prev[3];
    enum { Q4_VERIFY_OFF, Q4_VERIFY_PAIR, Q4_VERIFY_LOOKUP, Q4_VERIFY_REPLAY } mode;
} q36_q4_verify_gpu;

typedef struct {
    q36_gpu_tensor *v[Q4_NBUF], *base[Q4_NBUF], *row[Q36_GPU_QWEN4_BATCH_MAX][Q4_NBUF];
    q36_gpu_tensor *state[Q4_SLOTS], *hist[Q4_SLOTS], *k[Q4_SLOTS], *value[Q4_SLOTS], *index[Q4_SLOTS];
    q36_gpu_tensor *ple_hist, *scores, *weight, *rope_positions;
    q36_gpu_tensor *prompt_k, *prompt_v;
    q36_gpu_tensor *lora_lo;
    uint32_t lora_rank;
    const q36_q4_loop *loop;
    q36_gpu_tensor *loop_anchor, *loop_prev, *loop_lo;
    uint32_t passes, loop_rows;
    const q36_tensor *final_hc_ffn_up;
    struct q36_q4_ple_prefetch *ple_prefetch;
    struct q36_q4_ple_reader *ple_reader;
    q36_q4_mtp_gpu *mtp;
    q36_q4_verify_gpu verify, prompt;
    q36_gpu_tensor *prompt_draft;
    uint32_t prompt_pos;
    uint32_t cap, first, last, row_cap, tokens, batch_cap, score_stride, span_stride;
    q36_q4_cache cache;
    bool qwen4, resident, input_q8, batch, cache_index, radix_select, refine_hc, prompt_kv;
    uint32_t matmul_mode;
} q36_q4_gpu;

static uint32_t q36_q4_gpu_prefill_cap(const q36_engine *e) {
    const char *batch = getenv("Q36_VK_FLASH_BATCH");
    const char *experts = getenv("Q36_VK_FLASH_EXPERTS");
    if (e->backend != Q36_BACKEND_VULKAN || e->ssd_streaming ||
        (e->variant != Q36_VARIANT_QWEN4_35B && !q36_dist_enabled(&e->distributed)) || !q36_gpu_qwen4_native() ||
        (experts && !strcmp(experts,"0"))) return 1;
    uint32_t cap = batch ? (uint32_t)atoi(batch) : e->prefill_cap_override ? e->prefill_cap_override :
        e->variant==Q36_VARIANT_QWEN4_35B ? Q36_GPU_QWEN4_BATCH_DEFAULT : 32;
    if (cap < 1) cap = 1;
    uint32_t limit=e->variant==Q36_VARIANT_QWEN4_35B ? Q36_GPU_QWEN4_BATCH_MAX : 32;
    if (cap>limit) cap=limit;
    if (e->prefill_cap_override && cap > e->prefill_cap_override) cap=e->prefill_cap_override;
    return cap;
}

static uint32_t q36_q4_gpu_prefill_chunk(uint32_t remaining, uint32_t cap) {
    if (remaining>cap) return cap;
    /* Keep the tiled projections on the bulk of a large unaligned tail. */
    if (remaining>=64 && remaining%8) return remaining & ~15u;
    return remaining;
}

static uint32_t q36_q4_gpu_stride(uint32_t buffer) {
    return buffer == Q4_BLOCK ? 131072 : 65536;
}

static void q36_q4_gpu_row(q36_q4_gpu *g, uint32_t row) {
    for (uint32_t i = 0; i < Q4_NBUF; i++) g->v[i]=g->row[row][i];
}

static bool q36_q4_gpu_rows(q36_q4_gpu *g, uint32_t n) {
    if (n <= g->row_cap) return true;
    uint32_t cap=8;
    while (cap<n) cap*=2;
    if (g->batch_cap>=n && cap>g->batch_cap) cap=g->batch_cap;
    q36_gpu_tensor *base[Q4_NBUF]={0}, *row[Q36_GPU_QWEN4_BATCH_MAX][Q4_NBUF]={0};
    /* Short 35B projections occupy the tail of a 64 KiB row. QKV dies
     * before the block output, convolution before the expert temporaries,
     * and normalized residuals before the PLE/FFN products. Keep injection
     * and the PLE input in the residual row while experts use the gate panel. */
    static const struct { unsigned owner, offset; } sub[Q4_NBUF]={
        [Q4_O]    ={Q4_R,32768},  [Q4_BETA]={Q4_R,49152}, [Q4_GB]={Q4_R,49408},
        [Q4_LO]   ={Q4_XN,32768}, [Q4_INJ] ={Q4_R,50176}, [Q4_Z] ={Q4_XN,36864},
        [Q4_X]    ={Q4_GATE,32768},[Q4_K]  ={Q4_GATE,40960},
        [Q4_QKV]  ={Q4_BLOCK,0},  [Q4_ALPHA]={Q4_R,57344},
        [Q4_TMP2] ={Q4_CONV,0},   [Q4_TMP3]={Q4_XN,0},
        [Q4_SEL]  ={Q4_CONV,32768}, [Q4_TMP]={Q4_Q,16384},
    };
    for (uint32_t i=0;i<Q4_NBUF;i++) {
        if (i==Q4_W || i==Q4_LOGITS) {
            for (uint32_t t=0;t<cap;t++) row[t][i]=g->base[i];
            continue;
        }
        uint32_t stride=q36_q4_gpu_stride(i);
        uint32_t offset=g->qwen4 ? sub[i].offset : 0;
        uint64_t bytes=(uint64_t)cap*stride;
        bool shared=g->qwen4 && (offset || sub[i].owner);
        base[i]=shared ? q36_gpu_tensor_view(base[sub[i].owner],offset,bytes-offset) :
                         q36_gpu_tensor_alloc_uninitialized(bytes);
        if (!base[i]) goto fail;
        for (uint32_t t=0;t<cap;t++) {
            row[t][i]=q36_gpu_tensor_view(base[i],(uint64_t)t*stride,stride-offset);
            if (!row[t][i]) goto fail;
        }
    }
    for (uint32_t i=Q4_NBUF;i-- > 0;) if (base[i]) {
        for (uint32_t t=0;t<g->row_cap;t++)
            if (g->row[t][i]!=g->base[i]) q36_gpu_tensor_free(g->row[t][i]);
        q36_gpu_tensor_free(g->base[i]);
        g->base[i]=base[i];
    }
    memcpy(g->row,row,sizeof(row));
    g->row_cap=cap;
    q36_q4_gpu_row(g,0);
    return true;
fail:
    for (uint32_t i=Q4_NBUF;i-- > 0;) if (base[i]) {
        for (uint32_t t=0;t<cap;t++) q36_gpu_tensor_free(row[t][i]);
        q36_gpu_tensor_free(base[i]);
    }
    return false;
}

static unsigned q36_q4_gpu_variant(const q36_q4_gpu *g) {
    if (g && g->qwen4) return Q36_GPU_QWEN4;
    if (g && g->cache.k==Q36_KV_CACHE_F16 && g->cache.v==Q36_KV_CACHE_F16)
        return Q36_GPU_FLASH_F16;
    return Q36_GPU_FLASH;
}

static bool q36_q4_gpu_op(q36_q4_gpu *g, uint32_t op, uint32_t n, uint32_t groups,
    q36_gpu_tensor *a, q36_gpu_tensor *b, q36_gpu_tensor *c,
    q36_gpu_tensor *d, q36_gpu_tensor *e, q36_gpu_tensor *f,
    uint32_t rows, uint32_t pos, uint32_t aux, uint32_t mode) {
    q36_gpu_tensor *t[6] = {a,b,c,d,e,f};
    uint32_t p[8] = {op,n,rows,pos,0,aux,0,mode};
    if (g && g->rope_positions && (op==11 || (op==16 && !mode))) {
        t[5]=g->rope_positions;
        if (op==11) p[2]=1;
        else p[1]=0;
    }
    if (g && g->qwen4 && (op==0 || op==4 || (op==7 && mode==65536) ||
                              op==8 || op==10 || op==11 || op==31)) p[6]=1;
    if (g && op==6) p[6]=g->qwen4 ? 2 : 1;
    if (g && g->cache.nvfp4 && g->cache_index && (op==16 || (op==11 && n==128))) p[7]|=8;
    if (g && g->batch) {
        for (uint32_t j = 0; j < 6; j++) {
            if (t[j] == g->scores) {
                p[4] |= (1u<<j) | (1u<<(16+j));
                p[6]=(op==32 || op==33 ? g->span_stride : g->score_stride)/sizeof(float);
                continue;
            }
            for (uint32_t i = 0; i < Q4_NBUF; i++) if (i != Q4_W && i != Q4_LOGITS && t[j] == g->v[i]) {
                p[4] |= 1u<<j;
                if (i == Q4_BLOCK) p[4] |= 1u<<(j+8);
                t[j]=g->base[i]; break;
            }
        }
    }
    return q36_gpu_qwen4_op_rows(t,p,groups,g && g->batch ? g->tokens : 1,q36_q4_gpu_variant(g))!=0;
}

static bool q36_q4_gpu_weight(q36_q4_gpu *g, const q36_model *m, const q36_tensor *t) {
    if (!t || t->elements * sizeof(float) > q36_gpu_tensor_bytes(g->v[Q4_W])) return false;
    if (g->resident) {
        g->weight = q36_gpu_cached_tensor(m->map,m->size,t->abs_offset,t->bytes);
        return g->weight != NULL;
    }
    g->weight = g->v[Q4_W];
    float *w = xmalloc(t->elements * sizeof(float));
    bool ok = q36_dequantize_row_from_ptr(t->type, m->map + t->abs_offset, w, t->elements) &&
              q36_gpu_tensor_write(g->v[Q4_W],0,w,t->elements * sizeof(float));
    free(w);
    return ok;
}

static bool q36_q4_gpu_norm(q36_q4_gpu *g, const q36_model *m, const q36_tensor *w,
                            q36_gpu_tensor *out, q36_gpu_tensor *x, uint32_t width,
                            uint32_t rows, bool shared) {
    return q36_q4_gpu_weight(g,m,w) &&
        q36_q4_gpu_op(g,0,width,rows,out,x,g->weight,NULL,NULL,NULL,0,0,0,shared);
}

static bool q36_q4_gpu_mm(q36_q4_gpu *g, const q36_model *m, const q36_tensor *t, uint64_t first,
    uint32_t rows, q36_gpu_tensor *out, q36_gpu_tensor *x) {
    uint64_t stride;
    if (!t || !tensor_nbytes(t->type,t->dim[0],&stride)) return false;
    uint32_t mode=g->matmul_mode | (g->qwen4 ? Q36_GPU_MATMUL_QWEN4 : 0);
    if (g->verify.mode) mode|=Q36_GPU_MATMUL_VERIFY_HC;
    const q36_tensor *owner = t->parent ? t->parent : t;
    uint64_t offset = t->abs_offset - owner->abs_offset + first * stride;
    if (g->batch) {
        uint32_t a=Q4_NBUF,b=Q4_NBUF;
        for (uint32_t i = 0; i < Q4_NBUF; i++) { if (out == g->v[i]) a=i; if (x == g->v[i]) b=i; }
        if (a == Q4_NBUF || b == Q4_NBUF) return false;
        return q36_gpu_cached_matmul(g->base[a],g->base[b],m->map,m->size,owner->abs_offset,owner->bytes,
                offset,t->type,t->dim[0],rows,stride,g->tokens,q36_q4_gpu_stride(a),
                g->input_q8 && b == Q4_X ? g->base[Q4_Q] : NULL,mode);
    }
    if (g->resident) return q36_gpu_cached_matmul(out,x,m->map,m->size,
        owner->abs_offset,owner->bytes,offset,t->type,t->dim[0],rows,stride,1,rows*4,
        g->input_q8 && x == g->v[Q4_X] ? g->v[Q4_Q] : NULL,mode);
    return q36_gpu_stream_matvec(out,x,m->fd,t->abs_offset + first*stride,
                                t->type,t->dim[0],rows,stride);
}
#define Q4_MM(t,out,in) q36_q4_gpu_mm(g,m,(t),0,(t)->ndim > 1 ? (t)->dim[1] : 1,g->v[out],g->v[in])
#define Q4_OP(op,n,groups,a,b,c,d,e,f) q36_q4_gpu_op(g,op,n,groups,g->v[a],g->v[b],g->v[c],g->v[d],g->v[e],g->v[f],0,0,0,0)

/* Run every A before any B. The A passes only read the projection input, so
 * they overlap the base matmuls and the group needs one barrier, not three. */
static bool q36_q4_gpu_lora(q36_q4_gpu *g, const q36_layer_weights *l, unsigned slots) {
    static const uint8_t out[]={[Q4_LORA_Q]=Q4_QKV,[Q4_LORA_K]=Q4_K,[Q4_LORA_V]=Q4_Z,[Q4_LORA_OUT]=Q4_BLOCK};
    if (!l->lora) return true;
    if (!g->lora_lo) return false;
    q36_gpu_tensor **v=g->batch ? g->base : g->v;
    uint32_t tokens=g->batch ? g->tokens : 1;
    for (unsigned up=0;up<2;up++) for (unsigned i=0;i<Q4_LORA_COUNT;i++) {
        const q36_q4_lora_pair *p=l->lora+i;
        if (!(slots & 1u<<i) || !p->rank) continue;
        unsigned in=i==Q4_LORA_OUT ? Q4_O : Q4_X;
        uint32_t lo=i*g->batch_cap*g->lora_rank;
        if (!(up ? q36_gpu_qwen4_lora_up(v[out[i]],g->lora_lo,lo,p->gpu,p->in,p->out,p->rank,
                    tokens,q36_q4_gpu_stride(out[i])/sizeof(float),p->scale) :
                   q36_gpu_qwen4_lora_down(g->lora_lo,lo,v[in],p->gpu,p->in,p->rank,
                    tokens,q36_q4_gpu_stride(in)/sizeof(float)))) return false;
    }
    return true;
}
#define Q4_LORA_BIT(slot) (1u<<Q4_LORA_##slot)

/* Q is dead until normalization. Share one packed input across independent
 * projections, just as the routed and shared experts do. */
static bool q36_q4_gpu_prepare_input(q36_q4_gpu *g) {
    g->input_q8=false;
    if (!g->resident || !q36_gpu_qwen4_native()) return true;
    g->input_q8=g->batch ? q36_gpu_qwen4_quantize(g->base[Q4_Q],g->base[Q4_X],Q36_N_EMBD,g->tokens) :
        q36_gpu_quantize_q8_k_tensor(g->v[Q4_Q],g->v[Q4_X],Q36_N_EMBD,1);
    return g->input_q8;
}

static bool q36_q4_gpu_hc(q36_q4_gpu *g, const q36_model *m, const q36_tensor *norm,
    const q36_tensor *down, const q36_tensor *up, const q36_tensor *inject) {
    const uint32_t E = Q36_N_EMBD, rank = down->dim[1];
    const char *setting=getenv("Q36_VK_FLASH_HC");
    bool fused=g->resident && !g->batch && E==2560 && inject && down->type==Q36_TENSOR_BF16 &&
        inject->type==Q36_TENSOR_BF16 && q36_gpu_qwen4_native() && (!setting || strcmp(setting,"0"));
    bool normalized=fused ? q36_q4_gpu_weight(g,m,norm) &&
        q36_q4_gpu_op(g,31,E,4,g->v[Q4_XN],g->v[Q4_R],g->weight,g->v[Q4_TMP3],NULL,NULL,0,0,0,0) :
        q36_q4_gpu_norm(g,m,norm,g->v[Q4_XN],g->v[Q4_R],E,4,false);
    if (!normalized) return false;
    bool packed=inject && down->parent && down->parent==inject->parent;
    const q36_tensor *projection=packed ? down->parent : down;
    bool projected=fused ? q36_gpu_qwen4_hc_down(g->v[Q4_LO],g->v[Q4_INJ],g->v[Q4_TMP3],m->map,m->size,
        down->abs_offset,down->bytes,inject->abs_offset,inject->bytes) : Q4_MM(projection,Q4_LO,Q4_XN);
    if (!projected) return false;
    /* Plain prefill crops the last FFN to one row. Use the same HC
     * quantization and reduction when MTP needs every row. */
    bool decode_math=!g->batch || g->verify.mode || up==g->final_hc_ffn_up;
    bool refine_attention=g->prompt_kv && g->cache.k==Q36_KV_CACHE_Q8_0;
    bool refine=g->refine_hc && (decode_math || !g->prompt_kv) &&
        up->type==Q36_TENSOR_Q4_K && rank==256 && up->dim[1]==8192 &&
        (refine_attention || (q36_str_contains(up->name,"blk.") &&
                             q36_str_contains(up->name,".hc_ffn_up.weight")));
    /* Packed Q8 verifier rows share weight reads and keep independent decode sums. */
    bool q8=up->type==Q36_TENSOR_Q8_0 && packed &&
        (g->matmul_mode & Q36_GPU_MATMUL_WIDE_Q8) && !(g->matmul_mode & Q36_GPU_MATMUL_HC_RESIDUAL);
    /* Verification can fuse the ordinary Q4_K projection too. Its rows
     * use the same quantization and reduction as single-token decode. */
    bool q4=up->type==Q36_TENSOR_Q4_K && (g->batch ? packed && (refine || g->verify.mode) : packed || !inject);
    if (g->qwen4 && decode_math && (q4 || q8) && rank==256 && up->dim[1]==8192) {
        q36_gpu_tensor **r=g->batch ? g->base : g->v;
        if (q36_gpu_qwen4_hc_up(r[Q4_X],inject ? r[Q4_INJ] : NULL,r[Q4_XN],r[Q4_LO],r[Q4_Q],
                m->map,m->size,up->abs_offset,up->type,refine,g->batch ? g->tokens : 1)) return true;
        if (g->batch && g->verify.mode && refine) return false;
    }
    if (!q36_q4_gpu_op(g,1,rank,(rank+255)/256,g->v[Q4_LO],g->v[Q4_INJ],NULL,NULL,NULL,NULL,packed ? 4 : 0,0,0,0)) return false;
    bool precise=refine && !decode_math && q36_gpu_qwen4_hc_batch_up(g->base[Q4_GATE],g->base[Q4_LO],
                                                                     m->map,m->size,up->abs_offset,g->tokens);
    if ((!precise && !Q4_MM(up,Q4_GATE,Q4_LO)) || !q36_q4_gpu_op(g,2,E,(E+255)/256,g->v[Q4_X],g->v[Q4_XN],
            g->v[Q4_GATE],NULL,NULL,NULL,0,0,0,g->qwen4)) return false;
    return !inject || packed || (fused ? Q4_OP(29,4,4,Q4_INJ,Q4_INJ,Q4_INJ,Q4_INJ,Q4_INJ,Q4_INJ) :
        Q4_MM(inject,Q4_INJ,Q4_XN) && Q4_OP(3,4,1,Q4_INJ,Q4_INJ,Q4_INJ,Q4_INJ,Q4_INJ,Q4_INJ));
}

typedef struct {
    const q36_model *m;
    const uint32_t *rows;
    float *out;
    uint32_t stride;
    bool ok[Q36_GPU_QWEN4_BATCH_MAX*16];
} q36_q4_gather;

static void q36_q4_gather_rows(void *arg, uint64_t first, uint64_t end) {
    q36_q4_gather *c=arg;
    for (uint64_t i=first;i<end;i++) {
        float *dst=c->out+(i/16)*c->stride+(i%16)*c->m->ngram.dim[0];
        c->ok[i]=q36_q4_ngram_read(c->m,c->rows+i,1,dst);
    }
}

typedef struct q36_q4_ple_reader {
    pthread_t thread;
    pthread_mutex_t mu;
    pthread_cond_t wake;
    q36_q4_gather *job;
    bool stop;
} q36_q4_ple_reader;

static void *q36_q4_ple_reader_run(void *arg) {
    q36_q4_ple_reader *reader=arg;
    pthread_mutex_lock(&reader->mu);
    while (!reader->stop) {
        while (!reader->job && !reader->stop) pthread_cond_wait(&reader->wake,&reader->mu);
        if (reader->stop) break;
        q36_q4_gather *job=reader->job;
        pthread_mutex_unlock(&reader->mu);
        q36_parallel_for_rows(16,1,g_q36_q4_threads,q36_q4_gather_rows,job);
        pthread_mutex_lock(&reader->mu);
        reader->job=NULL;
        pthread_cond_signal(&reader->wake);
    }
    pthread_mutex_unlock(&reader->mu);
    return NULL;
}

static q36_q4_ple_reader *q36_q4_ple_reader_create(void) {
    q36_q4_ple_reader *reader=calloc(1,sizeof(*reader));
    if (!reader) return NULL;
    if (!pthread_mutex_init(&reader->mu,NULL)) {
        if (!pthread_cond_init(&reader->wake,NULL)) {
            if (!pthread_create(&reader->thread,NULL,q36_q4_ple_reader_run,reader)) return reader;
            pthread_cond_destroy(&reader->wake);
        }
        pthread_mutex_destroy(&reader->mu);
    }
    free(reader);
    return NULL;
}

static void q36_q4_ple_reader_free(q36_q4_ple_reader *reader) {
    if (!reader) return;
    pthread_mutex_lock(&reader->mu);
    reader->stop=true;
    pthread_cond_signal(&reader->wake);
    pthread_mutex_unlock(&reader->mu);
    pthread_join(reader->thread,NULL);
    pthread_cond_destroy(&reader->wake);
    pthread_mutex_destroy(&reader->mu);
    free(reader);
}

typedef struct q36_q4_ple_prefetch {
    q36_q4_gather gather;
    pthread_t thread;
    const int *source, *next;
    uint32_t tokens, next_tokens, threads;
    uint32_t rows[Q36_GPU_QWEN4_BATCH_MAX*16];
    int prev[3];
    bool active;
} q36_q4_ple_prefetch;

static void *q36_q4_ple_prefetch_run(void *arg) {
    q36_q4_ple_prefetch *p=arg;
    q36_parallel_for_rows(p->tokens*16,1,p->threads,q36_q4_gather_rows,&p->gather);
    return NULL;
}

static void q36_q4_gpu_ple_discard(q36_q4_gpu *g) {
    q36_q4_ple_prefetch *p=g ? g->ple_prefetch : NULL;
    if (!p) return;
    if (p->active) pthread_join(p->thread,NULL);
    free(p->gather.out);
    free(p);
    g->ple_prefetch=NULL;
}

static void q36_q4_gpu_ple_schedule(q36_q4_gpu *g, const q36_model *m,
                                    const int *next, uint32_t n) {
    if (!g) return;
    q36_q4_ple_prefetch *p=g->ple_prefetch;
    if (!p && n>1) {
        p=calloc(1,sizeof(*p));
        if (!p) return;
        p->gather.stride=16*m->ngram.dim[0];
        p->gather.out=malloc((uint64_t)g->batch_cap*p->gather.stride*sizeof(float));
        if (!p->gather.out) { free(p); return; }
        p->gather.m=m;
        p->gather.rows=p->rows;
        g->ple_prefetch=p;
    }
    if (p) { p->next=n>1 ? next : NULL; p->next_tokens=n; }
}

static bool q36_q4_gather_ok(const q36_q4_gather *gather, uint32_t n) {
    for (uint32_t i=0;i<16*n;i++) if (!gather->ok[i]) return false;
    return true;
}

static bool q36_q4_gpu_gather(q36_q4_gpu *g, const q36_model *m, q36_q4_state *st,
                              const int *tokens, uint32_t n, unsigned input) {
    float *out=q36_gpu_tensor_contents_named(n==1 ? g->v[input] : g->base[input],"flash_ple_gather");
    if (!out) return false;
    int prev[3];
    bool ready=false;
    q36_q4_ple_prefetch *p=g->ple_prefetch;
    if (p && p->active) {
        pthread_join(p->thread,NULL);
        p->active=false;
        ready=p->source==tokens && p->tokens==n && q36_q4_gather_ok(&p->gather,n);
        if (ready) {
            uint32_t stride=p->gather.stride;
            for (uint32_t t=0;t<n;t++)
                memcpy(out+t*16384,p->gather.out+t*stride,stride*sizeof(float));
            memcpy(prev,p->prev,sizeof(prev));
        }
    }
    if (!ready) {
        uint32_t rows[Q36_GPU_QWEN4_BATCH_MAX*16];
        memcpy(prev,st->ple_prev,sizeof(prev));
        for (uint32_t t=0;t<n;t++) q36_q4_ple_step(tokens[t],prev,rows+16*t);
        q36_q4_gather c={.m=m,.rows=rows,.out=out,.stride=16384};
        q36_parallel_for_rows(n*16,1,g_q36_q4_threads,q36_q4_gather_rows,&c);
        if (!q36_q4_gather_ok(&c,n)) return false;
    }
    memcpy(st->ple_prev,prev,sizeof(prev));
    if (p && p->next) {
        // Read the next chunk's selected disk rows while this chunk runs on the GPU.
        p->source=p->next; p->tokens=p->next_tokens; p->next=NULL;
        p->threads=g_q36_q4_threads;
        memcpy(p->prev,prev,sizeof(prev));
        for (uint32_t t=0;t<p->tokens;t++) q36_q4_ple_step(p->source[t],p->prev,p->rows+16*t);
        p->active=pthread_create(&p->thread,NULL,q36_q4_ple_prefetch_run,p)==0;
    }
    return true;
}

/* The combined beta/alpha projection leaves the PLE input free in layer zero.
 * Gather before recording that layer so reading the disk rows needs no GPU wait. */
static bool q36_q4_gpu_ple_ahead(const q36_engine *e, uint32_t first, uint32_t last) {
    return first<=1 && last>=1 && e->variant==Q36_VARIANT_QWEN4_35B && !e->ssd_streaming &&
        (first==1 || e->weights.layer[0].ssm_beta->parent);
}

static bool q36_q4_gpu_ple(q36_q4_gpu *g, const q36_model *m, const q36_layer_weights *l,
                          q36_q4_state *st, int token, bool gathered) {
    const uint32_t E = Q36_N_EMBD;
    unsigned input=g->qwen4 ? Q4_ALPHA : Q4_X;
    if ((!gathered && !q36_q4_gpu_gather(g,m,st,&token,1,input)) ||
        !Q4_MM(l->ple_key,Q4_TMP,input) || !Q4_MM(l->ple_value,Q4_BLOCK,input) ||
        !q36_q4_gpu_norm(g,m,l->ple_norm_key,g->v[Q4_TMP2],g->v[Q4_TMP],E,4,false) ||
        !q36_q4_gpu_norm(g,m,l->ple_norm_query,g->v[Q4_TMP3],g->v[Q4_R],E,4,false) ||
        !Q4_OP(5,E,4,Q4_TMP,Q4_TMP2,Q4_TMP3,Q4_BLOCK,Q4_TMP,Q4_TMP) ||
        !q36_q4_gpu_norm(g,m,l->ple_norm_conv,g->v[Q4_XN],g->v[Q4_TMP],E,4,false) ||
        !q36_q4_gpu_weight(g,m,l->ple_conv)) return false;
    return q36_q4_gpu_op(g,6,4*E,(4*E+255)/256,g->v[Q4_R],g->v[Q4_TMP],g->v[Q4_XN],g->ple_hist,g->weight,NULL,0,0,0,g->resident && l->ple_conv->type == Q36_TENSOR_F16);
}

/* The 35B layout puts each pair in one matrix. Its consumers address the
 * second projection by row offset. Older GGUFs store separate tensors. */
static bool q36_q4_gpu_linear_project(q36_q4_gpu *g, const q36_model *m, const q36_layer_weights *l) {
    if (!q36_q4_gpu_prepare_input(g)) return false;
    const q36_tensor *qkv=l->attn_qkv, *beta=l->ssm_beta;
    bool ok=Q4_MM(qkv->parent ? qkv->parent : qkv,Q4_QKV,Q4_X) &&
        (qkv->parent || Q4_MM(l->attn_gate,Q4_Z,Q4_X)) &&
        Q4_MM(beta->parent ? beta->parent : beta,Q4_BETA,Q4_X) &&
        (beta->parent || Q4_MM(l->ssm_alpha,Q4_ALPHA,Q4_X));
    g->input_q8=false;
    return ok;
}

static bool q36_q4_gpu_linear(q36_q4_gpu *g, const q36_model *m, const q36_layer_weights *l, uint32_t il) {
    const uint32_t conv = Q36_N_SSM_CONV_DIM, heads = Q36_N_SSM_DT_RANK;
    const uint32_t control_bytes = heads * sizeof(float);
    bool projected=q36_q4_gpu_linear_project(g,m,l);
    if (!projected ||
        !q36_q4_gpu_weight(g,m,l->ssm_conv1d) ||
        !q36_q4_gpu_op(g,7,conv,(conv+255)/256,g->v[Q4_CONV],g->v[Q4_QKV],g->weight,g->hist[il],NULL,NULL,0,0,0,0) ||
        !q36_q4_gpu_op(g,8,128,16,g->v[Q4_Q],g->v[Q4_K],g->v[Q4_CONV],NULL,NULL,NULL,0,0,0,heads/Q36_N_SSM_GROUP)) return false;
    /* The shared delta kernel scales Q; GB holds the decay and beta. */
    q36_gpu_tensor *decay, *dt;
    if (g->resident) {
        decay = q36_gpu_cached_tensor(m->map,m->size,l->ssm_a->abs_offset,control_bytes);
        dt = q36_gpu_cached_tensor(m->map,m->size,l->ssm_dt->abs_offset,control_bytes);
    } else {
        float controls[2*heads];
        memcpy(controls,m->map + l->ssm_a->abs_offset,control_bytes);
        memcpy(controls + heads,m->map + l->ssm_dt->abs_offset,control_bytes);
        if (!q36_gpu_tensor_write(g->v[Q4_W],0,controls,sizeof(controls))) return false;
        decay = g->v[Q4_W];
        dt = q36_gpu_tensor_view(decay,control_bytes,control_bytes);
    }
    bool ok = decay && dt && q36_q4_gpu_op(g,9,heads,1,g->v[Q4_GB],g->v[Q4_BETA],g->v[l->ssm_beta->parent ? Q4_BETA : Q4_ALPHA],decay,dt,NULL,0,0,l->ssm_beta->parent ? heads : 0,0);
    if (!g->resident) q36_gpu_tensor_free(dt);
    if (ok && g->qwen4 && q36_gpu_qwen4_native()) {
        q36_gpu_tensor *delta[6]={g->state[il],g->v[Q4_Q],g->v[Q4_K],g->v[Q4_CONV],g->v[Q4_GB],g->v[Q4_O]};
        ok=q36_gpu_qwen4_delta(delta,heads,1);
    } else if (ok) {
        q36_gpu_tensor *v=q36_gpu_tensor_view(g->v[Q4_CONV],2u*Q36_N_SSM_QK*sizeof(float),Q36_N_SSM_INNER*sizeof(float));
        ok=v && q36_gpu_delta_net_decode_tensor(g->state[il],g->v[Q4_Q],g->v[Q4_K],v,g->v[Q4_GB],g->v[Q4_O],heads,128,1);
        q36_gpu_tensor_free(v);
    }
    if (!ok || !q36_q4_gpu_weight(g,m,l->ssm_norm) ||
        !q36_q4_gpu_op(g,10,128,heads,g->v[Q4_TMP],g->v[Q4_O],g->weight,g->v[l->attn_qkv->parent ? Q4_QKV : Q4_Z],NULL,NULL,0,0,l->attn_qkv->parent ? conv : 0,0)) return false;
    return Q4_MM(l->ssm_out,Q4_BLOCK,Q4_TMP);
}

static bool q36_q4_gpu_worse(const float *score, uint32_t a, uint32_t b) {
    return score[a] < score[b] || (score[a] == score[b] && a > b);
}

static void q36_q4_gpu_heap_down(const float *score, uint32_t heap[512], uint32_t i) {
    uint32_t value = heap[i];
    for (uint32_t child = i*2 + 1; child < 512; child = i*2 + 1) {
        if (child + 1 < 512 && q36_q4_gpu_worse(score,heap[child+1],heap[child])) child++;
        if (!q36_q4_gpu_worse(score,heap[child],value)) break;
        heap[i] = heap[child]; i = child;
    }
    heap[i] = value;
}

/* QSA needs a set, not sorted scores. Keep the worst retained block at the
 * root, preserving the reference's lower-index tie break in O(n log 512). */
static void q36_q4_gpu_select_blocks(const float *score, uint32_t n, bool *taken) {
    uint32_t heap[512];
    for (uint32_t i = 0; i < 512; i++) heap[i] = i;
    for (uint32_t i = 256; i > 0; i--) q36_q4_gpu_heap_down(score,heap,i-1);
    for (uint32_t i = 512; i < n; i++) if (q36_q4_gpu_worse(score,heap[0],i)) {
        heap[0] = i;
        q36_q4_gpu_heap_down(score,heap,0);
    }
    for (uint32_t i = 0; i < 512; i++) taken[heap[i]] = true;
}

static bool q36_q4_gpu_pool_index(q36_q4_gpu *g, uint32_t il, uint32_t pos, uint32_t blocks) {
    uint32_t first=pos/4;
    if (first<=512) first=0;
    if (g->qwen4 || !g->cache_index || blocks<=first) return true;
    /* Completed four-token blocks never change. Replace their first raw row
     * with the normalized, rotated key; partial blocks retain all raw rows. */
    q36_gpu_tensor *t[6]={g->index[il],g->index[il],NULL,g->weight,NULL,g->rope_positions};
    uint32_t p[8]={24,g->rope_positions ? 0 : 128,blocks,0,0,first,0,0};
    return q36_gpu_qwen4_op_rows(t,p,blocks-first,1,q36_q4_gpu_variant(g))!=0;
}

// A completed group needs just its normalized key. Keep three raw rows
// before the pooled keys so a group can straddle two prompt chunks.
static bool q36_q4_gpu_index(q36_q4_gpu *g,const q36_model *m,const q36_layer_weights *l,
                             uint32_t il,uint32_t pos,unsigned input) {
    if (!g->qwen4 || !g->cache_index)
        return q36_q4_gpu_op(g,17,128,1,g->index[il],g->v[input],NULL,NULL,NULL,NULL,0,pos,0,0);
    uint32_t end=pos+(g->batch ? g->tokens : 1), blocks=end/4;
    if (blocks>pos/4) {
        if (!q36_q4_gpu_weight(g,m,l->indexer_k_norm)) return false;
        q36_gpu_tensor *t[6]={g->index[il],g->batch ? g->base[input] : g->v[input],NULL,g->weight,NULL,g->rope_positions};
        uint32_t p[8]={24,g->rope_positions ? 0 : 128,blocks,pos,0,pos/4,0,g->cache.nvfp4 ? 10 : 2};
        if (!q36_gpu_qwen4_op_rows(t,p,blocks-pos/4,1,true)) return false;
    }
    return end%4==0 || q36_q4_gpu_op(g,17,128,1,g->index[il],g->v[input],NULL,NULL,NULL,NULL,0,pos,blocks*4,1);
}

static bool q36_q4_gpu_rotate(q36_q4_gpu *g, q36_gpu_tensor *t, uint32_t width, uint32_t heads) {
    return q36_q4_gpu_op(g,30,width,heads,t,t,NULL,NULL,NULL,NULL,0,0,0,0);
}

static bool q36_q4_gpu_store_kv(q36_q4_gpu *g, uint32_t il, uint32_t pos) {
    if (g->cache.k!=Q36_KV_CACHE_F16 && !q36_q4_gpu_rotate(g,g->v[Q4_TMP],256,Q36_N_HEAD_KV)) return false;
    if (g->cache.v!=Q36_KV_CACHE_F16 && !q36_q4_gpu_rotate(g,g->v[Q4_Z],64,Q36_N_HEAD_KV)) return false;
    q36_gpu_tensor **src=g->batch ? g->base : g->v;
    if (g->cache.nvfp4)
        return q36_gpu_qwen4_nvfp4(g->k[il],g->value[il],src[Q4_TMP],src[Q4_Z],
            pos,g->cap,g->batch ? g->tokens : 1,
            g->batch ? q36_q4_gpu_stride(Q4_TMP)/sizeof(float) : 512);
    return q36_gpu_qwen4_kv_store(g->k[il],g->value[il],src[Q4_TMP],src[Q4_Z],
        pos,g->cap,g->cache.k,g->cache.v,g->batch ? g->tokens : 1,
        g->batch ? q36_q4_gpu_stride(Q4_TMP)/sizeof(float) : 0,g->cache.aligned,
        g->qwen4);
}

static bool q36_q4_gpu_attend_slices(q36_q4_gpu *g, uint32_t il,
                                    uint32_t count, uint32_t format, uint32_t mode) {
    uint32_t heads=Q36_N_HEAD, spans=(count+127)/128;
    uint32_t step=(g->tokens+1)/2, stride=g->span_stride/sizeof(float);
    uint32_t span_rows=1u|2u|32u|(1u<<16);
    uint32_t merge_rows=1u|2u|16u|(1u<<17);
    uint32_t span[8]={32,256,count,format,span_rows,g->cap,stride,mode};
    uint32_t merge[8]={33,256,spans,format,merge_rows,0,stride,mode&255u};
    q36_gpu_tensor *a[6]={g->scores,g->base[Q4_Q],g->k[il],g->value[il],NULL,g->base[Q4_SEL]};
    q36_gpu_tensor *b[6]={g->base[Q4_O],g->scores,NULL,NULL,g->base[Q4_QKV],NULL};
    if (mode&256u) span[2]=count-g->tokens+step;
    if (!q36_gpu_qwen4_op_rows(a,span,spans*heads,step,true) ||
        !q36_gpu_qwen4_op_rows(b,merge,heads,step,true)) return false;

    /* Reuse the partials for the second half once the first is combined. */
    q36_gpu_tensor **views[]={&a[1],&a[5],&b[0],&b[4]};
    const uint32_t slots[]={Q4_Q,Q4_SEL,Q4_O,Q4_QKV};
    bool ok=true;
    for (unsigned i=0;i<4;i++) {
        q36_gpu_tensor *base=g->base[slots[i]];
        uint64_t offset=(uint64_t)step*q36_q4_gpu_stride(slots[i]);
        *views[i]=q36_gpu_tensor_view(base,offset,q36_gpu_tensor_bytes(base)-offset);
        ok=ok && *views[i];
    }
    span[2]=count;
    uint32_t rows=g->tokens-step;
    ok=ok && q36_gpu_qwen4_op_rows(a,span,spans*heads,rows,true) &&
        q36_gpu_qwen4_op_rows(b,merge,heads,rows,true);
    for (unsigned i=0;i<4;i++) q36_gpu_tensor_free(*views[i]);
    return ok;
}

static bool q36_q4_gpu_attend(q36_q4_gpu *g, uint32_t il, uint32_t count, bool dense) {
    uint32_t format=g->cache.nvfp4 ? 10 : 1+g->cache.k+3*g->cache.v;
    uint32_t gqa=Q36_N_HEAD/Q36_N_HEAD_KV;
    if (g->cache.k!=Q36_KV_CACHE_F16 && !q36_q4_gpu_rotate(g,g->v[Q4_Q],256,Q36_N_HEAD)) return false;
    uint32_t mode=gqa | (dense ? 256u : 512u);
    if (g->cache.aligned) mode|=Q36_GPU_QWEN4_KV_ALIGNED;
    uint32_t spans=(count+127)/128;
    if (spans>1) {
        if (g->batch && g->tokens>Q36_Q4_SPAN_BATCH)
            return q36_q4_gpu_attend_slices(g,il,count,format,mode);
        return q36_q4_gpu_op(g,32,256,spans*Q36_N_HEAD,g->scores,g->v[Q4_Q],g->k[il],
                   g->value[il],NULL,g->v[Q4_SEL],count,format,g->cap,mode) &&
            q36_q4_gpu_op(g,33,256,Q36_N_HEAD,g->v[Q4_O],g->scores,NULL,NULL,g->v[Q4_QKV],NULL,spans,format,0,gqa);
    }
    return q36_q4_gpu_op(g,12,256,Q36_N_HEAD,g->v[Q4_O],g->v[Q4_Q],g->k[il],g->value[il],
                         g->v[Q4_QKV],g->v[Q4_SEL],count,format,g->cap,mode);
}

static bool q36_q4_gpu_attention_cache(q36_q4_gpu *g, const q36_model *m, const q36_layer_weights *l,
                                       uint32_t il, uint32_t pos) {
    if (!q36_q4_gpu_weight(g,m,l->attn_k_norm) ||
        !q36_q4_gpu_op(g,11,256,2,g->v[Q4_TMP],g->v[Q4_K],g->weight,NULL,NULL,NULL,0,pos,0,1) ||
        !q36_q4_gpu_store_kv(g,il,pos)) return false;
    return Q4_MM(l->indexer_k_proj,Q4_TMP,Q4_X) && q36_q4_gpu_index(g,m,l,il,pos,Q4_TMP);
}

static bool q36_q4_gpu_attention(q36_q4_gpu *g, const q36_model *m, const q36_layer_weights *l,
                                 uint32_t il, uint32_t pos, bool cache_only) {
    if (!q36_q4_gpu_prepare_input(g)) return false;
    bool projected=(cache_only || Q4_MM(l->attn_q,Q4_QKV,Q4_X)) &&
        Q4_MM(l->attn_k,Q4_K,Q4_X) && Q4_MM(l->attn_v,Q4_Z,Q4_X);
    g->input_q8=false;
    projected=projected && q36_q4_gpu_lora(g,l,(cache_only ? 0 : Q4_LORA_BIT(Q)) | Q4_LORA_BIT(K) | Q4_LORA_BIT(V));
    if (!projected || (!cache_only && (!q36_q4_gpu_weight(g,m,l->attn_q_norm) ||
        !q36_q4_gpu_op(g,11,256,Q36_N_HEAD,g->v[Q4_Q],g->v[Q4_QKV],g->weight,NULL,NULL,NULL,0,pos,0,0))) ||
        !q36_q4_gpu_attention_cache(g,m,l,il,pos)) return false;
    if (cache_only) return true;
    uint32_t count=pos+1, blocks=count/4;
    if (blocks>512) {
        if (!Q4_MM(l->indexer_q_proj,Q4_TMP,Q4_X) || !q36_q4_gpu_weight(g,m,l->indexer_q_norm) ||
            !q36_q4_gpu_op(g,11,128,4,g->v[Q4_TMP2],g->v[Q4_TMP],g->weight,NULL,NULL,NULL,0,pos,0,1) ||
            !q36_q4_gpu_weight(g,m,l->indexer_k_norm) ||
            !q36_q4_gpu_pool_index(g,il,pos,blocks) ||
            !q36_q4_gpu_op(g,16,128,blocks,g->scores,g->index[il],g->v[Q4_TMP2],g->weight,NULL,NULL,blocks,0,0,g->cache_index ? (g->qwen4 ? 2 : 1) : 0)) return false;
        if (blocks<=2048 || (g->qwen4 && g->radix_select)) {
            count=2048+(pos+1)%4;
            if (!q36_q4_gpu_op(g,28,blocks,1,g->v[Q4_SEL],g->scores,NULL,NULL,NULL,NULL,0,pos,0,g->radix_select)) return false;
        } else {
            uint32_t selected[2052];
            count=0;
            float *score = xmalloc(blocks * sizeof(float));
            bool *taken = xcalloc(blocks,sizeof(bool));
            bool ok = q36_gpu_tensor_read(g->scores,0,score,blocks * sizeof(float));
            if (ok) q36_q4_gpu_select_blocks(score,blocks,taken);
            if (ok) for (uint32_t j = 0; j < blocks; j++) if (taken[j]) for (uint32_t k = 0; k < 4; k++) selected[count++] = j * 4 + k;
            free(taken); free(score);
            if (!ok) return false;
            for (uint32_t j = blocks * 4; j <= pos; j++) selected[count++] = j;
            if (!q36_gpu_tensor_write(g->v[Q4_SEL],0,selected,count*sizeof(*selected))) return false;
        }
    }
    return q36_q4_gpu_attend(g,il,count,blocks<=512) &&
        Q4_MM(l->attn_output,Q4_BLOCK,Q4_O) && q36_q4_gpu_lora(g,l,Q4_LORA_BIT(OUT));
}

static void q36_q4_gpu_route(float *logits, uint32_t *ids, float *weights) {
    if (Q36_N_EXPERT_USED==10) {
        q36_topk_indices(logits,Q36_N_EXPERT,10,ids,weights);
        q36_softmax_inplace(weights,10);
    } else q36_q4_route(logits,ids,weights);
}

static bool q36_q4_gpu_experts_supported(const q36_layer_weights *l) {
    return q36_gpu_qwen4_experts_supported(l->ffn_gate_exps->type,
                 l->ffn_up_exps->type,l->ffn_down_exps->type,Q36_N_EMBD);
}

static bool q36_q4_gpu_routed(q36_q4_gpu *g, const q36_model *m, const q36_layer_weights *l) {
    q36_gpu_tensor **v=g->batch ? g->base : g->v;
    q36_gpu_tensor *t[7]={v[Q4_BLOCK],v[Q4_TMP],v[Q4_TMP2],v[Q4_TMP3],v[Q4_GATE],v[Q4_SEL],v[Q4_Q]};
    const q36_tensor *w[3]={l->ffn_gate_exps,l->ffn_up_exps,l->ffn_down_exps};
    uint64_t offsets[3], bytes[3]; uint32_t types[3];
    for (unsigned i=0;i<3;i++) {
        offsets[i]=w[i]->abs_offset;
        bytes[i]=w[i]->bytes;
        types[i]=w[i]->type;
    }
    return q36_gpu_qwen4_experts(t,m->map,m->size,offsets,bytes,types,g->batch ? g->tokens : 1,Q36_N_EMBD);
}

static bool q36_q4_gpu_shared(q36_q4_gpu *g, const q36_model *m, const q36_layer_weights *l,
                              bool routed, bool inject) {
    uint32_t E=Q36_N_EMBD, F=Q36_N_FF_EXP;
    bool paired=g->qwen4 && g->resident && q36_gpu_inkling_tiled(0) &&
        l->ffn_gate_shexp->type==Q36_TENSOR_Q8_0 && l->ffn_up_shexp->type==Q36_TENSOR_Q8_0;
    q36_gpu_tensor **v=g->batch ? g->base : g->v;
    bool ok=paired && q36_gpu_qwen4_shared_q8(v[Q4_TMP3],v[Q4_X],v[Q4_Q],m->map,m->size,
                        l->ffn_gate_shexp->abs_offset,l->ffn_up_shexp->abs_offset,g->batch ? g->tokens : 1);
    if (!ok) ok=Q4_MM(l->ffn_gate_shexp,Q4_TMP,Q4_X) && Q4_MM(l->ffn_up_shexp,Q4_TMP2,Q4_X) &&
        Q4_OP(13,F,(F+255)/256,Q4_TMP3,Q4_TMP,Q4_TMP2,Q4_TMP,Q4_TMP,Q4_TMP);
    ok=ok && Q4_MM(l->ffn_down_shexp,Q4_TMP,Q4_TMP3) && Q4_MM(l->ffn_gate_inp_shexp,Q4_TMP2,Q4_X);
    g->input_q8 = false;
    if (!ok) return false;
    if (routed && inject && g->qwen4)
        return q36_q4_gpu_op(g,22,E,E/256,g->v[Q4_R],g->v[Q4_BLOCK],g->v[Q4_SEL],
            g->v[Q4_TMP],g->v[Q4_TMP2],g->v[Q4_INJ],0,0,0,Q36_N_EXPERT_USED|16u);
    if (routed && !q36_q4_gpu_op(g,22,E,E/256,g->v[Q4_BLOCK],g->v[Q4_BLOCK],g->v[Q4_SEL],
            NULL,NULL,NULL,0,0,0,Q36_N_EXPERT_USED)) return false;
    return Q4_OP(15,E,(E+255)/256,Q4_BLOCK,Q4_TMP,Q4_TMP2,Q4_TMP,Q4_TMP,Q4_TMP) &&
        (!inject || Q4_OP(4,E,(4*E+255)/256,Q4_R,Q4_BLOCK,Q4_INJ,Q4_R,Q4_R,Q4_R));
}

static bool q36_q4_gpu_moe(q36_q4_gpu *g, const q36_model *m, const q36_layer_weights *l,
                           q36_session *s, uint32_t il, bool inject) {
    const uint32_t E = Q36_N_EMBD, F = Q36_N_FF_EXP, K = Q36_N_EXPERT_USED;
    float logits[512], value[10];
    uint32_t ids[10];
    const char *routed = getenv("Q36_VK_FLASH_EXPERTS");
    const char *router = getenv("Q36_VK_FLASH_ROUTER");
    bool draft=il==Q36_N_LAYER;
    bool fast_draft=draft && q36_gpu_inkling_tiled(0) && l->ffn_gate_exps->type==Q36_TENSOR_Q4_K &&
        l->ffn_up_exps->type==Q36_TENSOR_Q4_K && l->ffn_down_exps->type==Q36_TENSOR_Q4_K;
    bool fused=(fast_draft || q36_q4_gpu_experts_supported(l)) && g->resident && !s->engine->ssd_streaming &&
        q36_gpu_qwen4_native() && (!routed || strcmp(routed,"0"));
    bool gpu_router=fused && (draft || !q36_route_enabled(s)) && (!router || strcmp(router,"0"));
    if (!Q4_MM(l->ffn_gate_inp,Q4_TMP,Q4_X)) return false;
    if (gpu_router) {
        if (!q36_q4_gpu_op(g,23,Q36_N_EXPERT,1,g->v[Q4_SEL],g->v[Q4_TMP],NULL,NULL,NULL,NULL,0,0,0,K)) return false;
    } else {
        if (!q36_gpu_tensor_read(g->v[Q4_TMP],0,logits,Q36_N_EXPERT * sizeof(float))) return false;
        q36_q4_gpu_route(logits,ids,value);
        if (!draft && q36_route_enabled(s)) {
            q36_route_observe(s,il,ids,K);
            q36_route_prefetch(s,il,g->v[Q4_X],NULL);
        }
    }
    /* Attention/GDN queries are dead here; reuse their buffer across experts. */
    g->input_q8 = g->resident && q36_gpu_quantize_q8_k_tensor(g->v[Q4_Q],g->v[Q4_X],Q36_N_EMBD,1);
    if (gpu_router && !g->input_q8) return false;
    bool projected=fused && g->input_q8;
    if (projected) {
        uint32_t meta[74] = {0};
        if (!gpu_router) { memcpy(meta,ids,K*sizeof(*ids)); memcpy(meta+64,value,K*sizeof(*value)); }
        if ((!gpu_router && !q36_gpu_tensor_write(g->v[Q4_SEL],0,meta,sizeof(meta))) ||
            !q36_q4_gpu_routed(g,m,l)) return false;
    } else {
        if (!Q4_OP(18,E,(E+255)/256,Q4_BLOCK,Q4_BLOCK,Q4_BLOCK,Q4_BLOCK,Q4_BLOCK,Q4_BLOCK)) return false;
        bool streaming=s->engine->variant==Q36_VARIANT_QWEN4_35B && s->engine->ssd_streaming &&
                       il>=s->engine->ssd_streaming_full_layers;
        q36_gpu_stream_expert_table table;
        uint32_t slots[256];
        bool route_fits=false;
        if (streaming) {
            table=q36_stream_expert_table_make(m,l,il);
            route_fits=q36_gpu_stream_expert_cache_configured_count()>=K &&
                       q36_gpu_stream_cache_slots(&table,ids,K,slots);
        }
        const q36_tensor *w[3]={l->ffn_gate_exps,l->ffn_up_exps,l->ffn_down_exps};
        for (uint32_t i=0; i<K; i++) {
            if (streaming && !route_fits && !q36_gpu_stream_cache_slots(&table,ids+i,1,slots)) return false;
            for (unsigned part=0; part<3; part++) {
                q36_gpu_tensor *out=g->v[part==1 ? Q4_TMP2 : Q4_TMP];
                q36_gpu_tensor *in=g->v[part==2 ? Q4_TMP3 : Q4_X];
                uint32_t rows=w[part]->dim[1];
                if (part==2 && !Q4_OP(13,F,(F+255)/256,Q4_TMP3,Q4_TMP,Q4_TMP2,Q4_TMP,Q4_TMP,Q4_TMP)) return false;
                if (streaming) {
                    uint32_t stride=w[part]->bytes/w[part]->dim[2]/rows;
                    if (!q36_gpu_stream_slot_matvec(out,in,slots[ids[i]],part,w[part]->type,w[part]->dim[0],
                            rows,stride,g->input_q8 && part!=2 ? g->v[Q4_Q] : NULL)) return false;
                } else if (!q36_q4_gpu_mm(g,m,w[part],(uint64_t)ids[i]*rows,rows,out,in)) return false;
            }
            uint32_t weight;
            memcpy(&weight,value + i,4);
            if (!q36_q4_gpu_op(g,14,E,(E+255)/256,g->v[Q4_BLOCK],g->v[Q4_TMP],NULL,NULL,NULL,NULL,0,0,weight,0)) return false;
        }
    }
    return q36_q4_gpu_shared(g,m,l,projected,inject);
}

static bool q36_q4_gpu_scores(q36_q4_gpu *g,uint32_t cap) {
    uint32_t score, span;
    uint64_t bytes=q36_q4_score_bytes(cap,g->row_cap ? g->row_cap : 1,g->qwen4,&score,&span);
    if (q36_gpu_tensor_bytes(g->scores)<bytes) {
        q36_gpu_tensor *scores=q36_gpu_tensor_alloc_uninitialized(bytes);
        if (!scores) return false;
        q36_gpu_tensor_free(g->scores);
        g->scores=scores;
    }
    g->score_stride=score;
    g->span_stride=span;
    return true;
}

/* Target slots only. MTP keeps its own cache in slot N_LAYER. */
static bool q36_q4_slot_used(const q36_q4_gpu *g, uint32_t slot) {
    if (slot<=Q36_N_LAYER || g->passes<2) return slot>=g->first && slot<=g->last;
    return slot>=Q4_LOOP_START+32 && slot<Q4_LOOP_END+16*g->passes;
}

static bool q36_q4_gpu_reserve(q36_q4_gpu *g, uint32_t cap, uint32_t rows) {
    if (cap <= g->cap) return q36_q4_gpu_scores(g,g->cap);
    for (uint32_t i=0; i<=Q4_SLOTS/4; i++) {
        /* The MTP layer comes last and keeps its cache in slot N_LAYER. */
        uint32_t il=i==Q4_SLOTS/4 ? Q36_N_LAYER : 4*i+3;
        if (i==Q4_SLOTS/4 ? !(g->mtp && g->mtp->hidden) : !q36_q4_slot_used(g,il)) continue;
        bool draft=i==Q4_SLOTS/4;
        q36_gpu_tensor **arrays[] = {&g->k[il],&g->value[il],&g->index[il]};
        uint32_t bytes[] = {q36_kv_cache_row_bytes(g->cache.k,512),
                            q36_kv_cache_row_bytes(g->cache.v,512),128*sizeof(float)};
        for (uint32_t j = 0; j < 3; j++) {
            /* A previous growth may have stopped after replacing this buffer. */
            bool pooled=j==2 && g->qwen4 && g->cache_index;
            uint64_t needed=pooled ? q36_q4_index_bytes(cap,g->cache.nvfp4) : (uint64_t)cap*bytes[j];
            if (q36_gpu_tensor_bytes(*arrays[j])==needed) continue;
            q36_gpu_tensor *t=q36_gpu_tensor_alloc_uninitialized(needed);
            bool copied=true;
            uint32_t live=draft ? g->mtp->cached : rows;
            if (t && *arrays[j] && live) {
                uint64_t length=pooled ? q36_q4_index_bytes(live,g->cache.nvfp4) : (uint64_t)live*bytes[j];
                copied=q36_gpu_tensor_copy(t,0,*arrays[j],0,length);
            }
            if (!t || !copied) { q36_gpu_tensor_free(t); return false; }
            q36_gpu_tensor_free(*arrays[j]); *arrays[j] = t;
        }
    }
    if (!q36_q4_gpu_scores(g,cap)) return false;
    g->cap = cap;
    return true;
}

static void q36_q4_free_checkpoint(q36_q4_verify_gpu *d) {
    for (uint32_t i=0; i<Q4_SLOTS; i++) {
        q36_gpu_tensor_free(d->state[i]);
        q36_gpu_tensor_free(d->hist[i]);
    }
    q36_gpu_tensor_free(d->ple_hist);
    q36_gpu_tensor_free(d->index);
    free(d->input);
    *d=(q36_q4_verify_gpu){0};
}

static void q36_q4_gpu_free(q36_q4_gpu *g) {
    if (!g) return;
    q36_q4_gpu_ple_discard(g);
    q36_q4_ple_reader_free(g->ple_reader);
    for (uint32_t i=Q4_NBUF;i-- > 0;) {
        if (!g->base[i]) { q36_gpu_tensor_free(g->v[i]); continue; }
        for (uint32_t t = 0; t < g->row_cap; t++)
            if (g->row[t][i] && g->row[t][i] != g->base[i]) q36_gpu_tensor_free(g->row[t][i]);
        q36_gpu_tensor_free(g->base[i]);
    }
    for (uint32_t i = 0; i < Q4_SLOTS; i++) {
        q36_gpu_tensor_free(g->state[i]); q36_gpu_tensor_free(g->hist[i]);
        q36_gpu_tensor_free(g->k[i]); q36_gpu_tensor_free(g->value[i]); q36_gpu_tensor_free(g->index[i]);
    }
    q36_gpu_tensor_free(g->ple_hist); q36_gpu_tensor_free(g->scores);
    q36_gpu_tensor_free(g->prompt_k); q36_gpu_tensor_free(g->prompt_v);
    q36_gpu_tensor_free(g->lora_lo);
    q36_gpu_tensor_free(g->loop_anchor); q36_gpu_tensor_free(g->loop_prev); q36_gpu_tensor_free(g->loop_lo);
    q36_gpu_tensor_free(g->rope_positions);
    q36_q4_free_checkpoint(&g->verify);
    q36_q4_free_checkpoint(&g->prompt);
    q36_gpu_tensor_free(g->prompt_draft);
    if (g->mtp) {
        q36_gpu_tensor_free(g->mtp->hidden);
        q36_gpu_tensor_free(g->mtp->residual);
        q36_gpu_tensor_free(g->mtp->input);
        q36_gpu_tensor_free(g->mtp->logits);
        free(g->mtp);
    }
    free(g);
}

static bool q36_q4_gpu_states(q36_q4_gpu *g) {
    for (uint32_t il=0; il<Q4_SLOTS; il++) if (q36_q4_slot_used(g,il) && !q36_layer_is_full_attention(il) && !g->state[il]) {
        g->state[il] = q36_gpu_tensor_alloc(Q36_N_SSM_DT_RANK * 128 * 128 * sizeof(float));
        g->hist[il] = q36_gpu_tensor_alloc(3u * Q36_N_SSM_CONV_DIM * sizeof(float));
        if (!g->state[il] || !g->hist[il]) return false;
    }
    return true;
}

static bool q36_q4_gpu_init(q36_q4_state *st, const q36_engine *e) {
    q36_q4_gpu *g = xcalloc(1,sizeof(*g));
    st->gpu = g;
    g->qwen4=e->variant==Q36_VARIANT_QWEN4_35B;
    g->cache = (q36_q4_cache){
        .k=e->cache_type_k, .v=e->cache_type_v,
        .nvfp4=g->qwen4 && e->hybrid_kv,
        .aligned=g->qwen4 && e->cache_type_k==Q36_KV_CACHE_Q8_0 &&
                 e->cache_type_v==Q36_KV_CACHE_Q4_0 && q36_gpu_inkling_tiled(0),
    };
    g->passes=1;
    g->loop=e->loop;
    g->first = e->layer_start;
    g->last = e->layer_end;
    g->resident = q36_q4_resident(e);
    bool q8_engram=e->model.ngram.type==Q36_TENSOR_Q8_0;
    bool iq4_engram=e->model.ngram.type==Q36_TENSOR_IQ4_NL;
    bool quality=g->qwen4 && g->resident && e->routed_quant_bits==2 &&
        (q8_engram || iq4_engram) && !q36_dist_enabled(&e->distributed);
    g->prompt_kv=quality && g->cache.v==Q36_KV_CACHE_Q4_0 && g->cache.k!=Q36_KV_CACHE_F16;
    q36_kv_cache_type ffn_cache=q8_engram ? Q36_KV_CACHE_F16 : Q36_KV_CACHE_Q8_0;
    g->refine_hc=g->prompt_kv || (quality && g->cache.k==ffn_cache && g->cache.v==ffn_cache);
    if (g->refine_hc) g->final_hc_ffn_up=e->weights.layer[Q36_N_LAYER-1].hc_ffn_up;
    if (g->qwen4 && g->resident && e->routed_quant_bits==4 && q36_dist_enabled(&e->distributed)) {
        g->prompt_kv=g->cache.k!=Q36_KV_CACHE_F16 || g->cache.v!=Q36_KV_CACHE_F16;
        g->matmul_mode|=Q36_GPU_MATMUL_WIDE_Q8;
        if (!g->prompt_kv) g->matmul_mode|=Q36_GPU_MATMUL_HC_RESIDUAL;
    }
    const char *cache=getenv("Q36_VK_FLASH_QSA_CACHE"), *radix=getenv("Q36_VK_FLASH_QSA_RADIX");
    g->cache_index=!cache || strcmp(cache,"0");
    g->radix_select=!radix || strcmp(radix,"0");
    g->row_cap=g->tokens=1;
    g->batch_cap=q36_q4_gpu_prefill_cap(e);
    if (e->lora) {
        g->lora_rank=e->lora->rank;
        g->lora_lo=q36_gpu_tensor_alloc_uninitialized((uint64_t)Q4_LORA_COUNT*g->batch_cap*g->lora_rank*sizeof(float));
        if (!g->lora_lo) return false;
    }
    for (uint32_t i = 0; i < Q4_NBUF; i++) {
        uint64_t bytes = i == Q4_LOGITS ? 248320u * 4 : i == Q4_W ? 262144 : i == Q4_BLOCK ? 131072 : 65536;
        if (!(g->v[i] = q36_gpu_tensor_alloc(bytes))) return false;
        g->base[i]=g->row[0][i]=g->v[i];
    }
    if (g->first <= 1 && g->last >= 1) g->ple_hist = q36_gpu_tensor_alloc(9u * 4 * Q36_N_EMBD * sizeof(float));
    if (!q36_q4_gpu_states(g)) return false;
    if (e->q4_mtp || e->distributed.mtp_worker) {
        q36_q4_mtp_gpu *d=g->mtp=xcalloc(1,sizeof(*d));
        if (e->q4_mtp) {
            d->hidden=q36_gpu_tensor_alloc_uninitialized(4u*Q36_N_EMBD*sizeof(float));
            d->residual=q36_gpu_tensor_alloc_uninitialized(4u*Q36_N_EMBD*sizeof(float));
            d->input=q36_gpu_tensor_alloc_uninitialized(4u*65536);
            if (!d->hidden || !d->residual || !d->input) return false;
        }
        if (e->distributed.role!=Q36_DISTRIBUTED_WORKER) {
            d->logits=q36_gpu_tensor_alloc_uninitialized((uint64_t)e->mtp_draft_tokens*Q36_N_VOCAB*sizeof(float));
            if (!d->logits) return false;
        }
    }
    return (g->first > 1 || g->last < 1 || g->ple_hist) && q36_q4_gpu_reserve(g,st->cap,0);
}

static bool q36_q4_gpu_reset(q36_q4_state *st) {
    q36_q4_gpu *g=st->gpu;
    if (!g) return false;
    q36_gpu_tensor_free(g->rope_positions);
    g->rope_positions=NULL;
    g->tokens=1; g->batch=false; g->input_q8=false; g->verify.mode=Q4_VERIFY_OFF;
    g->prompt_pos=0;
    if (g->mtp) g->mtp->cached=g->mtp->misses=g->mtp->pause=0;
    q36_q4_gpu_row(g,0);
    if (!q36_gpu_tensor_zero(g->v[Q4_R]) || !q36_gpu_tensor_zero(g->v[Q4_X]) ||
        !q36_gpu_tensor_zero(g->v[Q4_LOGITS])) return false;
    /* Attention and index rows are overwritten before reuse. Only recurrent
     * and PLE history need clearing; keep allocations and batch views. */
    for (uint32_t il=0; il<Q4_SLOTS; il++) {
        if (g->state[il] && !q36_gpu_tensor_zero(g->state[il])) return false;
        if (g->hist[il] && !q36_gpu_tensor_zero(g->hist[il])) return false;
    }
    if (g->ple_hist && !q36_gpu_tensor_zero(g->ple_hist)) return false;
    for (uint32_t i=0; i<3; i++) st->ple_prev[i]=248044;
    memset(st->last_h,0,sizeof(st->last_h));
    const char *cache=getenv("Q36_VK_FLASH_QSA_CACHE"), *radix=getenv("Q36_VK_FLASH_QSA_RADIX");
    bool old_cache=g->cache_index;
    g->cache_index=!cache || strcmp(cache,"0");
    g->radix_select=!radix || strcmp(radix,"0");
    if (g->qwen4 && g->cache_index!=old_cache) {
        for (uint32_t il=0;il<Q4_SLOTS;il++) if (q36_q4_slot_used(g,il)) {
            q36_gpu_tensor_free(g->index[il]);
            g->index[il]=NULL;
        }
        if (g->mtp) {
            q36_gpu_tensor_free(g->index[Q36_N_LAYER]);
            g->index[Q36_N_LAYER]=NULL;
        }
        g->cap=0;
        return q36_q4_gpu_reserve(g,st->cap,0);
    }
    return true;
}

/* The caller has already dropped the old tokens. Going back to one pass
 * releases the extra caches at once: memory is shared with everything else. */
static bool q36_q4_gpu_set_passes(q36_q4_state *st, uint32_t passes) {
    q36_q4_gpu *g=st->gpu;
    q36_q4_free_checkpoint(&g->verify);
    q36_q4_free_checkpoint(&g->prompt);
    g->passes=st->passes=passes;
    for (uint32_t i=Q4_LOOP_START+32; i<Q4_SLOTS; i++) if (!q36_q4_slot_used(g,i)) {
        q36_gpu_tensor **t[]={&g->state[i],&g->hist[i],&g->k[i],&g->value[i],&g->index[i]};
        for (unsigned j=0; j<5; j++) { q36_gpu_tensor_free(*t[j]); *t[j]=NULL; }
    }
    if (passes<2) {
        q36_gpu_tensor **t[]={&g->loop_anchor,&g->loop_prev,&g->loop_lo};
        for (unsigned j=0; j<3; j++) { q36_gpu_tensor_free(*t[j]); *t[j]=NULL; }
        g->loop_rows=0;
        return true;
    }
    g->cap=0;
    return q36_q4_gpu_states(g) && q36_q4_gpu_reserve(g,st->cap,0);
}

static bool q36_q4_gpu_loop_vector(q36_q4_gpu *g, uint32_t mode, q36_gpu_tensor *a, uint32_t a_stride,
    q36_gpu_tensor *b, q36_gpu_tensor *c, q36_gpu_tensor *out, uint32_t out_stride, uint32_t gate0, uint32_t gate1) {
    const uint32_t H=4*Q36_N_EMBD;
    q36_gpu_tensor *gates=g->loop->bundle[g->passes].gates;
    const q36_gpu_tensor *t[5]={gates,a,b ? b : a,c ? c : a,out};
    uint32_t gate[2]={gate0*H,gate1*H};
    uint32_t stride[4]={a_stride,b ? q36_q4_gpu_stride(Q4_BLOCK)/4 : a_stride,c ? q36_q4_gpu_stride(Q4_GATE)/4 : a_stride,out_stride};
    return q36_gpu_qwen4_loop(mode,t,gate,stride,Q36_N_EMBD,g->tokens)!=0;
}

/* Run the bridge in front of step q. Between layers only the residual is
 * live, so BLOCK holds the normalized inputs and GATE the low-rank result. */
static bool q36_q4_gpu_loop_step(q36_q4_gpu *g, q36_q4_step q) {
    const uint32_t H=4*Q36_N_EMBD, R=q36_q4_gpu_stride(Q4_R)/4, U=q36_q4_gpu_stride(Q4_BLOCK)/4;
    int mixer=q36_q4_loop_mixer(q);
    if (g->passes<2 || q.il<Q4_LOOP_START || q.il>=Q4_LOOP_END || (q.il!=Q4_LOOP_START && mixer<0)) return true;
    if (g->loop_rows<g->tokens) {
        uint32_t rows=g->row_cap>g->tokens ? g->row_cap : g->tokens;
        q36_gpu_tensor **t[]={&g->loop_anchor,&g->loop_prev,&g->loop_lo};
        for (unsigned j=0; j<3; j++) {
            q36_gpu_tensor_free(*t[j]);
            *t[j]=q36_gpu_tensor_alloc_uninitialized((uint64_t)rows*(j<2 ? H : Q4_LOOP_RANK_MAX)*sizeof(float));
            if (!*t[j]) return false;
        }
        g->loop_rows=rows;
    }
    q36_gpu_tensor *x=g->base[Q4_R], *u=g->base[Q4_BLOCK], *delta=g->base[Q4_GATE];
    if (q.il==Q4_LOOP_START &&
        !q36_q4_gpu_loop_vector(g,0,x,R,NULL,NULL,q.pass ? g->loop_prev : g->loop_anchor,H,0,0)) return false;
    if (!q.pass) return true;
    const q36_q4_loop_bundle *bundle=&g->loop->bundle[g->passes];
    const q36_q4_bridge *b=mixer<0 ? &bundle->entry : &bundle->mix[mixer];
    if (!q36_q4_gpu_loop_vector(g,1,g->loop_prev,H,NULL,NULL,u,U,q36_q4_loop_gate(g->passes,mixer,0,0),0)) return false;
    if (mixer<0) {
        q36_gpu_tensor *half=q36_gpu_tensor_view(u,H*sizeof(float),q36_gpu_tensor_bytes(u)-H*sizeof(float));
        bool ok=half && q36_q4_gpu_loop_vector(g,1,g->loop_anchor,H,NULL,NULL,half,U,q36_q4_loop_gate(g->passes,mixer,1,0),0);
        q36_gpu_tensor_free(half);
        if (!ok) return false;
    }
    uint32_t g0=q36_q4_loop_gate(g->passes,mixer,2,q.pass), g1=q36_q4_loop_gate(g->passes,mixer,3,q.pass);
    return q36_gpu_qwen4_lora_down(g->loop_lo,0,u,b->gpu,b->in,b->rank,g->tokens,U) &&
        q36_gpu_qwen4_loop_up(delta,g->loop_lo,b->gpu,b->in,H,b->rank,g->tokens,q36_q4_gpu_stride(Q4_GATE)/4) &&
        (mixer<0 ? q36_q4_gpu_loop_vector(g,2,g->loop_anchor,H,u,delta,x,R,g0,g1) :
                   q36_q4_gpu_loop_vector(g,3,delta,q36_q4_gpu_stride(Q4_GATE)/4,NULL,delta,x,R,g0,g1));
}

/* Cache positions are physical token offsets. Only RoPE follows the image
 * grid and the shorter text positions after it. */
static bool q36_q4_gpu_positions(q36_session *s, uint32_t pos, uint32_t n,
                                 const uint32_t *image) {
    q36_q4_state *st=s->runtime;
    q36_q4_gpu *g=st->gpu;
    bool first=!g->rope_positions;
    if (first && !image) return true;
    uint64_t bytes=(uint64_t)st->cap*3*sizeof(uint32_t);
    if (first || bytes>q36_gpu_tensor_bytes(g->rope_positions)) {
        q36_gpu_tensor *next=q36_gpu_tensor_alloc_uninitialized(bytes);
        if (!next) return false;
        if (!first && !q36_gpu_tensor_copy(next,0,g->rope_positions,0,
                                          (uint64_t)pos*3*sizeof(uint32_t))) {
            q36_gpu_tensor_free(next);
            return false;
        }
        q36_gpu_tensor_free(g->rope_positions);
        g->rope_positions=next;
    }
    uint32_t *dst=q36_gpu_tensor_contents_named(g->rope_positions,"qwen4_rope_positions");
    if (!dst) return false;
    if (first) for (uint32_t t=0;t<pos;t++)
        dst[3*t]=dst[3*t+1]=dst[3*t+2]=t;
    if (image) memcpy(dst+3*pos,image,n*3*sizeof(*image));
    else for (uint32_t t=pos;t<pos+n;t++)
        dst[3*t]=dst[3*t+1]=dst[3*t+2]=(int32_t)t+s->rope_delta;
    return true;
}

typedef struct {
    const q36_model *model;
    const q36_tensor *table;
    const int *tokens;
    float *out;
} q36_q4_embed_rows;

static void q36_q4_gpu_embed_rows(void *opaque, uint64_t first, uint64_t end) {
    q36_q4_embed_rows *r=opaque;
    for (uint64_t t=first;t<end;t++)
        q36_q4_row(r->model,r->table,r->tokens[t],r->out+t*16384);
}

static bool q36_q4_gpu_embed(q36_q4_gpu *g, const q36_model *m, const q36_tensor *t,
                             const int *tokens, uint32_t n) {
    uint32_t width=Q36_N_EMBD;
    if (g->qwen4 && t->type==Q36_TENSOR_IQ4_NL) {
        q36_gpu_tensor *table=q36_gpu_cached_tensor(m->map,m->size,t->abs_offset,t->bytes);
        if (table) return (n==1 || q36_gpu_tensor_write(g->v[Q4_W],0,tokens,n*sizeof(*tokens))) &&
            q36_q4_gpu_op(g,19,width,4*width/256,g->v[Q4_R],g->v[Q4_W],table,NULL,NULL,NULL,
                             0,tokens[0],0,n==1 ? 1 : 2);
    }
    float *dst=q36_gpu_tensor_contents_named(g->base[Q4_X],"flash_input_gather");
    if (!dst) return false;
    q36_q4_embed_rows rows={m,t,tokens,dst};
    if (n>=16) q36_parallel_for_rows(n,1,g_q36_q4_threads,q36_q4_gpu_embed_rows,&rows);
    else q36_q4_gpu_embed_rows(&rows,0,n);
    return Q4_OP(19,width,4*width/256,Q4_R,Q4_X,Q4_X,Q4_X,Q4_X,Q4_X);
}

static bool q36_q4_gpu_embed_image(q36_q4_gpu *g, const float *embeddings, uint32_t n) {
    uint32_t width=Q36_N_EMBD;
    float *dst=q36_gpu_tensor_contents_named(g->base[Q4_X],"qwen4_image_embeddings");
    if (!dst) return false;
    for (uint32_t t=0;t<n;t++) memcpy(dst+t*16384,embeddings+t*width,width*sizeof(float));
    return Q4_OP(19,width,4*width/256,Q4_R,Q4_X,Q4_X,Q4_X,Q4_X,Q4_X);
}

static bool q36_q4_gpu_top2(q36_gpu_tensor *out, q36_gpu_tensor *logits,
                           uint32_t count, uint32_t rows, int excluded, int *top) {
    if (q36_gpu_top2_rows_tensor(out,logits,count,rows,excluded))
        return q36_gpu_tensor_read(out,0,top,2u*rows*sizeof(*top))!=0;
    const float *values=q36_gpu_tensor_contents_named(logits,"qwen4_mtp_logits");
    if (!values) return false;
    for (uint32_t t=0; t<rows; t++, top+=2, values+=count) {
        top[0]=top[1]=-1;
        for (uint32_t i=0; i<count; i++) if ((int)i!=excluded) {
            if (top[0]<0 || values[i]>values[top[0]]) {
                top[1]=top[0]; top[0]=i;
            } else if (top[1]<0 || values[i]>values[top[1]]) top[1]=i;
        }
    }
    return true;
}

static bool q36_q4_gpu_mtp_row(q36_session *s, q36_gpu_tensor *hidden,
                             int token, uint32_t pos, bool draft) {
    q36_q4_gpu *g=((q36_q4_state *)s->runtime)->gpu;
    q36_q4_mtp_gpu *d=g->mtp;
    const q36_model *m=&s->engine->model;
    const q36_q4_mtp_weights *w=s->engine->q4_mtp;
    const q36_layer_weights *l=&w->layer;
    const uint32_t E=Q36_N_EMBD, bytes=E*sizeof(float);
    q36_gpu_tensor *residual=g->v[Q4_R];
    if (d->cached!=pos) return false;
    g->v[Q4_R]=d->residual;
    bool ok=q36_q4_gpu_embed(g,m,s->engine->weights.token_embd,&token,1) &&
        q36_q4_gpu_norm(g,m,w->enorm,g->v[Q4_X],d->residual,E,1,true) &&
        q36_q4_gpu_norm(g,m,w->hnorm,g->v[Q4_XN],hidden,4*E,1,true);
    ok=ok && q36_q4_gpu_op(g,34,E,E/32,d->input,g->v[Q4_X],g->v[Q4_XN],NULL,NULL,NULL,0,0,0,1);
    ok=ok && q36_gpu_cached_matmul(d->residual,d->input,m->map,m->size,w->eh->abs_offset,w->eh->bytes,
            0,w->eh->type,2*E,E,w->eh->bytes/E,4,bytes,NULL,true) &&
        q36_q4_gpu_hc(g,m,l->hc_attn_norm,l->hc_attn_down,l->hc_attn_up,draft ? l->hc_attn_inject : NULL) &&
        q36_q4_gpu_attention(g,m,l,Q36_N_LAYER,pos,!draft);
    if (ok && draft)
        ok=Q4_OP(4,E,E/64,Q4_R,Q4_BLOCK,Q4_INJ,Q4_R,Q4_R,Q4_R) &&
           q36_q4_gpu_hc(g,m,l->hc_ffn_norm,l->hc_ffn_down,l->hc_ffn_up,l->hc_ffn_inject) &&
           q36_q4_gpu_moe(g,m,l,s,Q36_N_LAYER,true) &&
           q36_q4_gpu_hc(g,m,w->norm,w->down,w->up,NULL);
    g->v[Q4_R]=residual;
    if (ok) d->cached++;
    return ok;
}

static bool q36_q4_gpu_mtp_proposal(q36_session *s, int excluded, int *proposal) {
    q36_q4_gpu *g=((q36_q4_state *)s->runtime)->gpu;
    q36_gpu_tensor *logits=g->mtp->logits;
    uint32_t rows=Q36_N_VOCAB;
    int top[2];
    if (!q36_q4_gpu_mm(g,&s->engine->model,s->engine->weights.output,0,rows,logits,g->v[Q4_X]) ||
        !q36_q4_gpu_top2(g->v[Q4_GATE],logits,rows,1,excluded,top)) return false;
    bool debug=s->engine->distributed.debug;
    if ((debug || s->engine->mtp_margin>0) && top[1]>=0) {
        const float *values=q36_gpu_tensor_contents_named(logits,"qwen4_mtp_margin");
        if (!values) return false;
        float margin=values[top[0]]-values[top[1]];
        if (debug) fprintf(stderr,"q36: pipeline draft at %d margin=%.3f token=%d\n",s->checkpoint.len,margin,top[0]);
        if (s->engine->mtp_margin>0 && margin<s->engine->mtp_margin) top[0]=-1;
    }
    *proposal=top[0];
    return true;
}

/* A predictor row pairs a target residual with the following token. Prompt
 * history and accepted tokens need only the predictor's K, V and index. */
static bool q36_q4_gpu_mtp_history(q36_session *s, const int *tokens, uint32_t n, uint32_t pos) {
    q36_q4_gpu *g=((q36_q4_state *)s->runtime)->gpu;
    q36_q4_mtp_gpu *d=g->mtp;
    q36_q4_gpu_row(g,0);
    for (uint32_t i=0; i<n; i++) {
        if (d->cached==pos+i) continue;
        q36_gpu_tensor *hidden=i ? g->row[i-1][Q4_R] : d->hidden;
        if (!q36_q4_gpu_mtp_row(s,hidden,tokens[i],pos+i-1,false)) return false;
    }
    q36_q4_gpu_row(g,n-1);
    return q36_gpu_tensor_copy(d->hidden,0,g->v[Q4_R],0,4u*Q36_N_EMBD*sizeof(float));
}

static bool q36_q4_gpu_logits(q36_q4_gpu *g,q36_session *s) {
    const q36_model *m=&s->engine->model;
    const q36_tensor *w=s->engine->weights.output;
    s->gpu_top2_valid=false;
    s->logits_host_valid=false;
    if (!Q4_MM(w,Q4_LOGITS,Q4_X)) return false;
    if (g->qwen4 && q36_gpu_top2_tensor(g->v[Q4_GATE],g->v[Q4_LOGITS],Q36_N_VOCAB)) {
        if (!q36_gpu_tensor_read(g->v[Q4_GATE],0,s->gpu_top2,sizeof(s->gpu_top2))) return false;
        s->gpu_top2_valid=s->gpu_top2[0]>=0 && s->gpu_top2[1]>=0;
        if (s->gpu_top2_valid) return true;
    }
    if (!q36_gpu_tensor_read(g->v[Q4_LOGITS],0,s->logits,Q36_N_VOCAB*sizeof(float))) return false;
    s->logits_host_valid=q36_all_finite(s->logits,Q36_N_VOCAB);
    return s->logits_host_valid;
}

static bool q36_q4_gpu_dump(q36_session *s, q36_q4_gpu *g, uint32_t il,
                            uint32_t kind, uint32_t buffer) {
    if (!q36_dump_wants(s,kind,il)) return true;
    uint32_t bytes=(buffer==Q4_R ? 4 : 1)*Q36_N_EMBD*sizeof(float);
    float row[4*2560];
    for (uint32_t t=0;t<s->dump_count;t++) {
        q36_gpu_tensor *x=g->row[s->dump_first+t][buffer];
        if (!q36_gpu_tensor_read(x,0,row,bytes)) return false;
        uint32_t pos=s->dump_pos+t;
        if (!(buffer==Q4_R ? q36_q4_dump_residual(s,kind,il,pos,row) :
                            q36_dump_write(s,kind,il,pos,row))) return false;
    }
    return true;
}

static bool q36_q4_gpu_steer(q36_session *s, q36_q4_gpu *g, uint32_t il, bool ffn) {
    uint32_t buffer=ffn ? Q4_R : Q4_BLOCK;
    float scale=q36_q4_steering_scale(s,il,ffn);
    if (scale && !q36_gpu_steer_strided(g->batch ? g->base[buffer] : g->v[buffer],
            s->engine->directional_steering_gpu,il,Q36_N_EMBD,ffn ? 4 : 1,
            g->batch ? g->tokens : 1,q36_q4_gpu_stride(buffer)/sizeof(float),scale)) return false;
    if (!s->dump_active) return true;
    if (!ffn) return q36_q4_gpu_dump(s,g,il,Q36_DUMP_ATTN_OUT,Q4_BLOCK);
    return q36_q4_gpu_dump(s,g,il,Q36_DUMP_FFN_OUT,Q4_R) &&
           q36_q4_gpu_dump(s,g,il,Q36_DUMP_RESIDUAL_POST,Q4_R);
}

static bool q36_q4_gpu_layer_input(q36_session *s, q36_q4_gpu *g, uint32_t il) {
    const q36_layer_weights *l=s->engine->weights.layer+il;
    return q36_q4_gpu_dump(s,g,il,Q36_DUMP_RESIDUAL_PRE,Q4_R) &&
        q36_q4_gpu_hc(g,&s->engine->model,l->hc_attn_norm,l->hc_attn_down,l->hc_attn_up,l->hc_attn_inject) &&
        q36_q4_gpu_dump(s,g,il,Q36_DUMP_ATTN_NORM,Q4_X);
}

static bool q36_q4_gpu_ffn_input(q36_session *s, q36_q4_gpu *g, uint32_t il) {
    const q36_layer_weights *l=s->engine->weights.layer+il;
    return q36_q4_gpu_steer(s,g,il,false) &&
        Q4_OP(4,Q36_N_EMBD,Q36_N_EMBD/64,Q4_R,Q4_BLOCK,Q4_INJ,Q4_R,Q4_R,Q4_R) &&
        q36_q4_gpu_dump(s,g,il,Q36_DUMP_RESIDUAL_ATTN,Q4_R) &&
        q36_q4_gpu_hc(g,&s->engine->model,l->hc_ffn_norm,l->hc_ffn_down,l->hc_ffn_up,l->hc_ffn_inject) &&
        q36_q4_gpu_dump(s,g,il,Q36_DUMP_FFN_NORM,Q4_X);
}

static bool q36_q4_gpu_layer(q36_session *s, q36_q4_gpu *g, uint32_t il, uint32_t slot,
                            int token, uint32_t pos, bool gathered) {
    const uint32_t E=Q36_N_EMBD;
    const q36_model *m=&s->engine->model;
    const q36_layer_weights *l=s->engine->weights.layer+il;
    if ((il==1 && !q36_q4_gpu_ple(g,m,l,s->runtime,token,gathered)) ||
        !q36_q4_gpu_layer_input(s,g,il) ||
        !(q36_layer_is_full_attention(il) ? q36_q4_gpu_attention(g,m,l,slot,pos,false) : q36_q4_gpu_linear(g,m,l,slot)) ||
        !q36_q4_gpu_ffn_input(s,g,il) ||
        !q36_q4_gpu_moe(g,m,l,s,il,true) ||
        !q36_q4_gpu_steer(s,g,il,true)) {
        fprintf(stderr,"q36: Qwen4 Vulkan failed at layer %u\n",il);
        return false;
    }
    if (getenv("Q36_Q4_DUMP_PREFIX")) {
        float row[4*E];
        if (!q36_gpu_tensor_read(g->v[Q4_R],0,row,sizeof(row))) return false;
        q36_q4_dump("l_last",il,row,4*E);
    }
    return true;
}

static bool q36_q4_gpu_first_layer(q36_session *s, q36_q4_gpu *g, int token, uint32_t pos) {
    q36_q4_state *st=s->runtime;
    const q36_model *m=&s->engine->model;
    q36_q4_ple_reader *reader=g->ple_reader;
    /* Layer zero uses the combined beta/alpha projection. Map its idle PLE
     * slice before recording GPU work so the later copy needs no fence. */
    float *out=q36_gpu_tensor_contents_named(g->v[Q4_ALPHA],"flash_ple_gather");
    if (!out) return false;

    uint32_t rows[16];
    int prev[3];
    memcpy(prev,st->ple_prev,sizeof(prev));
    q36_q4_ple_step(token,prev,rows);
    float values[16*128];
    q36_q4_gather gather={.m=m,.rows=rows,.out=values,.stride=16*128};
    pthread_mutex_lock(&reader->mu);
    reader->job=&gather;
    pthread_cond_signal(&reader->wake);
    pthread_mutex_unlock(&reader->mu);

    bool ok=q36_q4_gpu_embed(g,m,s->engine->weights.token_embd,&token,1) &&
            q36_q4_gpu_layer(s,g,0,0,token,pos,false);
    pthread_mutex_lock(&reader->mu);
    while (reader->job) pthread_cond_wait(&reader->wake,&reader->mu);
    pthread_mutex_unlock(&reader->mu);
    if (!ok || !q36_q4_gather_ok(&gather,1)) return false;

    memcpy(out,values,sizeof(values));
    memcpy(st->ple_prev,prev,sizeof(prev));
    return true;
}

static bool q36_q4_gpu_forward_slice(q36_session *s, int token, uint32_t pos, bool logits,
    uint32_t first, uint32_t last, const float *input, float *output, const float *image,
    const uint32_t *positions) {
    q36_q4_state *st = s->runtime;
    q36_q4_gpu *g = st->gpu;
    const q36_model *m = &s->engine->model;
    const q36_weights *w = &s->engine->weights;
    const uint32_t E = Q36_N_EMBD;
    if (!g || !q36_q4_gpu_reserve(g,st->cap,pos)) return false;
    if (!q36_q4_gpu_positions(s,pos,1,positions)) return false;
    g->input_q8 = false;
    bool gathered=q36_q4_gpu_ple_ahead(s->engine,first,last);
    const char *overlap=getenv("Q36_VK_QWEN4_PLE_OVERLAP");
    bool read_ahead=gathered && first==0 && logits && !input && !image &&
        !g->mtp && !g->ple_prefetch && !s->vision_state && m->ngram.dim[0]==128 &&
        q36_gpu_qwen4_native() && !q36_dist_enabled(&s->engine->distributed) &&
        (!overlap || strcmp(overlap,"0"));
    if (read_ahead && !g->ple_reader) g->ple_reader=q36_q4_ple_reader_create();
    if (read_ahead && g->ple_reader) {
        if (!q36_q4_gpu_first_layer(s,g,token,pos)) return false;
        first++;
    } else {
        if (gathered && !q36_q4_gpu_gather(g,m,st,&token,1,Q4_ALPHA)) return false;
        if (input) {
            if (!q36_gpu_tensor_write(g->v[Q4_R],0,input,4u*E*sizeof(float))) return false;
        } else if (image) {
            if (!q36_q4_gpu_embed_image(g,image,1)) return false;
        } else if (!q36_q4_gpu_embed(g,m,w->token_embd,&token,1)) return false;
    }
    for (uint32_t step=first;step<q36_q4_steps(last,g->passes);step++) {
        q36_q4_step q=q36_q4_step_at(step,g->passes);
        if (!q36_q4_gpu_loop_step(g,q) ||
            !q36_q4_gpu_layer(s,g,q.il,q.slot,token,pos,gathered)) return false;
    }
    if (s->engine->q4_mtp && !s->vision_state && last+1==Q36_N_LAYER && !q36_q4_gpu_mtp_history(s,&token,1,pos)) return false;
    if (last + 1 == Q36_N_LAYER && (logits || (!output && q36_dist_enabled(&s->engine->distributed)) ||
                                    q36_dump_wants(s,Q36_DUMP_OUTPUT_NORM,last))) {
        if (!q36_q4_gpu_hc(g,m,w->output_hc_norm,w->output_hc_down,w->output_hc_up,NULL) ||
            !q36_q4_gpu_dump(s,g,last,Q36_DUMP_OUTPUT_NORM,Q4_X)) return false;
    }
    if (output && !q36_gpu_tensor_read(g->v[Q4_R],0,output,4u*E*sizeof(float))) return false;
    if (logits) return q36_q4_gpu_logits(g,s);
    return q36_gpu_synchronize() != 0;
}

static bool q36_q4_gpu_forward(q36_session *s, int token, uint32_t pos, bool logits) {
    q36_q4_gpu *g=((q36_q4_state *)s->runtime)->gpu;
    if (!g) return false;
    g->tokens=1; g->batch=false;
    q36_q4_gpu_row(g,0);
    return q36_q4_gpu_forward_slice(s,token,pos,logits,0,Q36_N_LAYER-1,NULL,NULL,NULL,NULL);
}
#include "q36_qwen4_batch.inc"
#undef Q4_MM
#undef Q4_OP
#endif
