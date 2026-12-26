#if !defined(Q36_NO_GPU) && !defined(Q36_METAL)
enum {
    MUSE_PAGE=128,
    MUSE_PAGES=(DF_RING+MUSE_BATCH_MAX-1+MUSE_PAGE-1)/MUSE_PAGE
};

typedef struct {
    q36_gpu_tensor *k[MUSE_LAYERS], *v[MUSE_LAYERS];
    q36_gpu_tensor *x, *norm, *tmp, *q, *key, *value, *gate, *up, *mid;
    q36_gpu_tensor *rope, *packed, *partials, *logits;
    struct muse_draft *draft;
    unsigned kb, vb, cap, ring, batch, written;
    bool hybrid;
    unsigned prompt, saved_written;
    size_t saved_bytes;
    unsigned char *saved[2][MUSE_PAGES];
} muse_gpu;

#include "q36_muse_dflash.inc"

static void muse_forget_prompt(muse_gpu *g) {
    for (unsigned i=0;i<2;i++) for (unsigned j=0;j<MUSE_PAGES;j++) {
        free(g->saved[i][j]);
        g->saved[i][j]=NULL;
    }
    g->prompt=g->saved_written=0;
    g->saved_bytes=0;
}

static void muse_gpu_free(muse_gpu *g) {
    for (int i=0;i<MUSE_LAYERS;i++) {
        q36_gpu_tensor_free(g->k[i]);
        q36_gpu_tensor_free(g->v[i]);
    }
    q36_gpu_tensor_free(g->x);
    q36_gpu_tensor_free(g->norm);
    q36_gpu_tensor_free(g->tmp);
    q36_gpu_tensor_free(g->q);
    q36_gpu_tensor_free(g->key);
    q36_gpu_tensor_free(g->value);
    q36_gpu_tensor_free(g->gate);
    q36_gpu_tensor_free(g->up);
    q36_gpu_tensor_free(g->mid);
    q36_gpu_tensor_free(g->rope);
    q36_gpu_tensor_free(g->packed);
    q36_gpu_tensor_free(g->partials);
    df_free(g->draft);
    muse_forget_prompt(g);
    q36_gpu_tensor_free(g->logits);
    free(g);
}

static muse_gpu *muse_gpu_create(const q36_engine *e,unsigned ctx) {
    muse_gpu *g=xcalloc(1,sizeof(*g));
    unsigned n=muse_batch(e->prefill_cap_override,ctx);
    g->batch=n;
    /* Store the entire batch before attention. The oldest query still
     * needs its full window when the newest key has wrapped around. */
    g->ring=MUSE_WINDOW+n-1;
    g->hybrid=e->hybrid_kv;
    g->kb=g->hybrid ? 2*MUSE_K : q36_kv_cache_row_bytes(e->cache_type_k,MUSE_K);
    g->vb=g->hybrid ? 2*MUSE_K : q36_kv_cache_row_bytes(e->cache_type_v,MUSE_K);
#define ALLOC(name,bytes) if (!(g->name=q36_gpu_tensor_alloc_uninitialized(bytes))) goto fail
    ALLOC(x,4*n*MUSE_D);
    ALLOC(norm,4*n*MUSE_D);
    ALLOC(tmp,4*n*MUSE_D);
    ALLOC(q,4*n*MUSE_Q);
    ALLOC(key,4*n*MUSE_K);
    ALLOC(value,4*n*MUSE_K);
    ALLOC(gate,4*n*MUSE_F);
    ALLOC(up,4*n*MUSE_F);
    ALLOC(mid,4*n*MUSE_F);
    ALLOC(rope,4*n*MUSE_HD);
    ALLOC(packed,n*(MUSE_F/256)*Q36_VK_Q8_K_BYTES);
    ALLOC(partials,muse_partial_bytes(n,ctx));
    unsigned width=e->dflash ? e->mtp_draft_tokens : 1;
    if (width>n) width=n;
    ALLOC(logits,4*MUSE_VOCAB*width);
    if (width>1 && !(g->draft=df_create(e,n,width))) goto fail;
#undef ALLOC
    return g;
fail:
    muse_gpu_free(g);
    return NULL;
}

/* Only the sliding rings need a prompt copy. */
static uint64_t muse_kv_bytes(const muse_gpu *g,unsigned i,unsigned n,unsigned row) {
    return g->hybrid && !muse_sliding(i) ? q36_muse_global_bytes(n) : (uint64_t)n*row;
}

static bool muse_gpu_grow(q36_gpu_tensor **slot,uint64_t bytes,uint64_t live) {
    if (q36_gpu_tensor_bytes(*slot)>=bytes) return true;
    q36_gpu_tensor *next=q36_gpu_tensor_alloc_uninitialized(bytes);
    if (!next) return false;
    if (*slot && live && (!q36_gpu_tensor_copy(next,0,*slot,0,live) || !q36_gpu_synchronize())) {
        q36_gpu_tensor_free(next);
        return false;
    }
    q36_gpu_tensor_free(*slot);
    *slot=next;
    return true;
}

static bool muse_gpu_reserve(q36_session *s,unsigned need,unsigned live) {
    muse_gpu *g=s->runtime;
    if (g->cap>=need) return true;
    unsigned cap=(need+2047u)&~2047u;
    if (cap>(unsigned)s->ctx_size) cap=s->ctx_size;
    for (unsigned i=0;i<MUSE_LAYERS;i++) {
        unsigned n=muse_sliding(i) && cap>g->ring ? g->ring : cap;
        if (!muse_gpu_grow(&g->k[i],muse_kv_bytes(g,i,n,g->kb),muse_kv_bytes(g,i,live,g->kb)) ||
            !muse_gpu_grow(&g->v[i],muse_kv_bytes(g,i,n,g->vb),muse_kv_bytes(g,i,live,g->vb))) return false;
    }
    g->cap=cap;
    return true;
}

static unsigned muse_ring_start(const muse_gpu *g,unsigned written) {
    /* A query needs the preceding MUSE_WINDOW-1 keys in every sliding layer. */
    return written<=g->ring ? 0 : written-g->batch;
}

static bool muse_ring_copy(q36_gpu_tensor *t,unsigned char **p,unsigned row,
                           unsigned rows,unsigned stride,bool restore) {
    unsigned offset=row*stride, bytes=rows*stride;
    bool ok=restore ? q36_gpu_tensor_write(t,offset,*p,bytes) :
                      q36_gpu_tensor_read(t,offset,*p,bytes);
    *p+=bytes;
    return ok;
}

/* Save physical pages once. A retry needs their original bytes even if
 * a rejected draft or a long reply writes the same row several times. */
static bool muse_prompt_page(muse_gpu *g,bool draft,unsigned page,bool restore) {
    unsigned start=page*MUSE_PAGE, end=g->ring+(draft ? DF_MAX : 0);
    if (end>g->prompt) end=g->prompt;
    if (start>=end) return true;
    unsigned rows=end-start<MUSE_PAGE ? end-start : MUSE_PAGE;
    unsigned char **slot=&g->saved[draft][page];
    if (!restore) {
        if (*slot) return true;
        size_t bytes=draft ? (size_t)DF_L*rows*4*DF_K : muse_prompt_bytes(rows,g->kb+g->vb,false);
        *slot=malloc(bytes);
        if (!*slot) return false;
        g->saved_bytes+=bytes;
    }
    unsigned char *p=*slot;
    if (draft) {
        for (unsigned i=0;i<DF_L;i++)
            if (!muse_ring_copy(g->draft->kv[i],&p,start,rows,4*DF_K,restore)) return false;
    } else {
        for (unsigned i=0;i<MUSE_LAYERS;i++) {
            if (!muse_sliding(i)) continue;
            if (!muse_ring_copy(g->k[i],&p,start,rows,g->kb,restore) ||
                !muse_ring_copy(g->v[i],&p,start,rows,g->vb,restore)) return false;
        }
    }
    return true;
}

static void muse_protect_prompt(muse_gpu *g,unsigned pos,unsigned n) {
    if (!g->prompt || pos+n<=g->ring) return;
    if (!g->saved_written) g->saved_written=g->written;
    /* DFlash writes its proposals before verification and wraps later
     * than the target. Cover both ranges before either write. */
    for (unsigned d=0;d<=(unsigned)(g->draft!=NULL);d++) {
        unsigned ring=g->ring+d*DF_MAX;
        for (unsigned i=pos;i<pos+n;) {
            unsigned row=i%ring, page=row/MUSE_PAGE;
            if (!muse_prompt_page(g,d,page,false)) {
                muse_forget_prompt(g);
                return;
            }
            unsigned end=(page+1)*MUSE_PAGE;
            i+=(end<ring ? end : ring)-row;
        }
    }
}

static bool muse_restore_prompt(muse_gpu *g) {
    for (unsigned i=0;i<2;i++) for (unsigned j=0;j<MUSE_PAGES;j++)
        if (g->saved[i][j] && !muse_prompt_page(g,i,j,true)) return false;
    return true;
}

static bool muse_gpu_wht(q36_gpu_tensor *v,unsigned elements,unsigned width,
                         bool flip,q36_gpu_tensor *gate) {
    q36_gpu_tensor *args[6]={v,v,gate,NULL,NULL,NULL};
    uint32_t p[8]={30,width,elements/256,0,0,0,0,gate ? (flip ? 2 : 3) : flip};
    return q36_gpu_qwen4_op_rows(args,p,elements/256,1,Q36_GPU_QWEN4);
}

static bool muse_gpu_attention(muse_gpu *g,const q36_engine *e,unsigned i,unsigned pos,unsigned n) {
    unsigned ring=muse_sliding(i) ? g->ring : 0;
    unsigned kt=e->cache_type_k, vt=e->cache_type_v;
    bool affine=g->hybrid && !ring;
    if (g->hybrid && ring) kt=vt=Q36_KV_CACHE_F16;
    /* The aligned layout saves key loads on long spans. The 2K window
     * is faster to decode in the original block layout. */
    bool aligned=!ring && kt==Q36_KV_CACHE_Q8_0 && vt==Q36_KV_CACHE_Q4_0 &&
                 q36_gpu_muse_aligned();
    unsigned cap=ring && ring<g->cap ? ring : g->cap;
    unsigned row=ring ? pos%ring : pos;
    if (ring && !q36_gpu_muse_op(g->q,g->key,g->rope,NULL,NULL,
                                 (uint32_t[8]){0},MUSE_H+MUSE_KH,n,1)) return false;
    unsigned wht=affine ? 128 : muse_wht_width(kt,vt);
    if (wht && (!muse_gpu_wht(g->q,n*MUSE_Q,wht,false,NULL) ||
                !muse_gpu_wht(g->key,n*MUSE_K,wht,false,NULL) ||
                !muse_gpu_wht(g->value,n*MUSE_K,wht,!affine,NULL))) return false;
    for (unsigned off=0;off<n;) {
        unsigned count=n-off<cap-row ? n-off : cap-row;
        unsigned bytes=count*MUSE_K*4;
        q36_gpu_tensor *k=off ? q36_gpu_tensor_view(g->key,off*MUSE_K*4,bytes) : g->key;
        q36_gpu_tensor *v=off ? q36_gpu_tensor_view(g->value,off*MUSE_K*4,bytes) : g->value;
        bool ok=k && v && (affine ?
            q36_gpu_muse_q4_1_store(g->k[i],g->v[i],k,v,g->q,row,count) :
            q36_gpu_muse_kv_store(g->k[i],g->v[i],k,v,row,count,cap,MUSE_K,kt,vt,aligned));
        if (off) { q36_gpu_tensor_free(k); q36_gpu_tensor_free(v); }
        if (!ok) return false;
        off+=count;
        row=0;
    }
    unsigned keys=ring && pos+n>MUSE_WINDOW ? MUSE_WINDOW : pos+n;
    unsigned limit=q36_gpu_tensor_bytes(g->partials)/(n*MUSE_H*(MUSE_HD+2)*4);
    unsigned span=((keys+limit-1)/limit+511u)&~511u;
    unsigned spans=(keys+span-1)/span;
    uint32_t params[]={1,pos,ring,kt,vt,spans,span,aligned | (wht ? 2u : 0u)};
    if (affine) params[7]|=Q36_GPU_MUSE_AFFINE;
    else if (g->hybrid) params[7]=Q36_GPU_MUSE_F16_WINDOW;
    q36_gpu_tensor *out=spans>1 ? g->partials : g->up;
    if (!q36_gpu_muse_op(out,g->q,g->k[i],g->v[i],g->gate,params,MUSE_H,n,spans)) return false;
    params[0]=2;
    if (spans>1 && !q36_gpu_muse_op(g->up,g->partials,NULL,NULL,g->gate,params,MUSE_H,n,1))
        return false;
    return !wht || muse_gpu_wht(g->up,n*MUSE_Q,wht,!affine,g->gate);
}

static bool muse_gpu_residual(muse_gpu *g,const q36_model *m,const q36_tensor *w,unsigned n) {
    if (n==1 || (n<=4 && g->draft && g->draft->verify))
        return q36_gpu_add_rms_norm_q8_k_tensor(g->tmp,g->x,g->x,g->norm,m->map,m->size,
                                               w->abs_offset,MUSE_D,n,MUSE_EPS,g->packed);
    return q36_gpu_add_rms_norm_tensor(g->tmp,g->x,g->x,g->norm,m->map,m->size,
                                       w->abs_offset,MUSE_D,n,MUSE_EPS) &&
           q36_gpu_quantize_q8_k_tensor(g->packed,g->tmp,MUSE_D,n);
}

/* Both branches contribute their post-normalized output to the residual. */
static bool muse_gpu_branch(q36_session *s,unsigned i,unsigned n,bool ffn) {
    muse_gpu *g=s->runtime;
    float scale=ffn ? s->directional_steering_ffn_scale : s->directional_steering_attn_scale;
    if (scale && (s->engine->directional_steering_layers & (UINT64_C(1)<<i)) &&
        !q36_gpu_directional_steering_project_tensor(g->norm,s->engine->directional_steering_gpu,
                                                     i,MUSE_D,n,scale)) return false;
    return q36_dump_activation_gpu(s,ffn ? Q36_DUMP_FFN_OUT : Q36_DUMP_ATTN_OUT,i,g->norm);
}

static bool muse_gpu_forward_input(q36_session *s,const int *ids,const float *image,
                                   unsigned n,unsigned pos,bool logits) {
    q36_engine *e=s->engine;
    muse_gpu *g=s->runtime;
    const q36_model *m=&e->model;
    if (!n || n>g->batch || pos+n>g->cap) return false;
    muse_protect_prompt(g,pos,n);
    /* A rejected draft or a shorter retry can leave the ring further
     * advanced than the committed token count. Only a fresh prompt resets it. */
    if (!pos || pos+n>g->written) g->written=pos+n;
    float *embedding=q36_gpu_tensor_contents(g->x), *rope=q36_gpu_tensor_contents(g->rope);
    if (!embedding || !rope) return false;
    for (unsigned j=0;j<n;j++) {
        if (image) memcpy(embedding+j*MUSE_D,image+j*MUSE_D,MUSE_D*sizeof(float));
        else if (!q36_embed_token(e,ids[j],embedding+j*MUSE_D)) return false;
        muse_rope(rope+j*MUSE_HD,pos+j);
    }
    s->logits_host_valid=s->gpu_top2_valid=false;
    if (!q36_gpu_rms_norm_plain_rows_tensor(g->x,g->x,MUSE_D,n,MUSE_EPS)) return false;
#define NORM(dst,x,w,d,rows,eps) q36_gpu_rms_norm_weight_rows_tensor(dst,x,m->map,m->size,(w)->abs_offset,d,rows,eps)
#define MM(w,dst,rows) q36_gpu_tensor_matmul_q8_scaled(m,w,g->packed,dst,(w)->dim[0],(w)->dim[1],rows,1)
    if (!NORM(g->norm,g->x,e->weights.layer[0].attn_norm,MUSE_D,n,MUSE_EPS) ||
        !q36_gpu_quantize_q8_k_tensor(g->packed,g->norm,MUSE_D,n)) return false;
    for (int i=0;i<MUSE_LAYERS;i++) {
        const q36_layer_weights *l=&e->weights.layer[i];
        /* Carry the FFN output into the next attention norm so decode
         * can add, normalize and pack the residual in two dispatches. */
        if (i && !muse_gpu_residual(g,m,l->attn_norm,n)) return false;
        if (s->dump_active &&
            ((i && !q36_dump_activation_gpu(s,Q36_DUMP_RESIDUAL_POST,i-1,g->x)) ||
             !q36_dump_activation_gpu(s,Q36_DUMP_RESIDUAL_PRE,i,g->x) ||
             !q36_dump_activation_gpu(s,Q36_DUMP_ATTN_NORM,i,i ? g->tmp : g->norm))) return false;
        if (g->draft && i%12==2 && !q36_gpu_dflash_op(g->draft->taps,g->x,NULL,NULL,
                (uint32_t[8]){0,0,0,i/12},MUSE_D/64,1,n)) return false;
        if (!MM(l->attn_q,g->q,n) || !MM(l->attn_k,g->key,n) ||
            !MM(l->attn_v,g->value,n) || !MM(l->attn_gate,g->gate,n) ||
            !NORM(g->q,g->q,l->attn_q_norm,MUSE_HD,n*MUSE_H,MUSE_EPS) ||
            !NORM(g->key,g->key,l->attn_k_norm,MUSE_HD,n*MUSE_KH,MUSE_EPS) ||
            !muse_gpu_attention(g,e,i,pos,n) ||
            !q36_gpu_quantize_q8_k_tensor(g->packed,g->up,MUSE_Q,n) ||
            !MM(l->attn_output,g->tmp,n) ||
            !NORM(g->norm,g->tmp,l->post_attention_norm,MUSE_D,n,MUSE_POST_EPS) ||
            !muse_gpu_branch(s,i,n,false) ||
            !muse_gpu_residual(g,m,l->ffn_norm,n) ||
            !q36_dump_activation_gpu(s,Q36_DUMP_RESIDUAL_ATTN,i,g->x) ||
            !q36_dump_activation_gpu(s,Q36_DUMP_FFN_NORM,i,g->tmp) ||
            !MM(l->ffn_gate_shexp,g->gate,n) || !MM(l->ffn_up_shexp,g->up,n)) return false;
        if (!q36_gpu_swiglu_q8_k_tensor(g->mid,g->packed,g->gate,g->up,MUSE_F,n,0,1) &&
            (!q36_gpu_swiglu_tensor(g->mid,g->gate,g->up,n*MUSE_F,0,1) ||
             !q36_gpu_quantize_q8_k_tensor(g->packed,g->mid,MUSE_F,n))) return false;
        if (!MM(l->ffn_down_shexp,g->tmp,n) ||
            !NORM(g->norm,g->tmp,l->post_ffn_norm,MUSE_D,n,MUSE_POST_EPS) ||
            !muse_gpu_branch(s,i,n,true)) return false;
    }
    if (!q36_gpu_add_tensor(g->x,g->x,g->norm,MUSE_D*n)) return false;
    if (s->dump_active) {
        unsigned last=MUSE_LAYERS-1;
        if (!q36_dump_activation_gpu(s,Q36_DUMP_RESIDUAL_POST,last,g->x)) return false;
        if (q36_dump_wants(s,Q36_DUMP_OUTPUT_NORM,last) &&
            (!NORM(g->norm,g->x,e->weights.output_norm,MUSE_D,n,MUSE_EPS) ||
             !q36_dump_activation_gpu(s,Q36_DUMP_OUTPUT_NORM,last,g->norm))) return false;
        if (!q36_dump_activations_gpu(s)) return false;
    }
    if (g->draft && !g->draft->verify) {
        g->draft->depth=g->draft->full_blocks=0;
        if (!df_inject(s,pos,n)) return false;
    }
    if (!logits) return true;
    if (g->draft && g->draft->verify) {
        uint32_t p[8]={3,0,0,0,0,0,0,n*MUSE_VOCAB};
        return NORM(g->norm,g->x,e->weights.output_norm,MUSE_D,n,MUSE_EPS) &&
               q36_gpu_quantize_q8_k_tensor(g->packed,g->norm,MUSE_D,n) &&
               MM(e->weights.output,g->logits,n) &&
               q36_gpu_muse_op(g->logits,NULL,NULL,NULL,NULL,p,(n*MUSE_VOCAB+127)/128,1,1);
    }
    q36_gpu_tensor *last=q36_gpu_tensor_view(g->x,(n-1)*MUSE_D*4,MUSE_D*4);
    bool ok=last && NORM(g->norm,last,e->weights.output_norm,MUSE_D,1,MUSE_EPS);
    q36_gpu_tensor_free(last);
    uint32_t p[8]={3,0,0,0,0,0,0,MUSE_VOCAB};
    if (!ok || !q36_gpu_quantize_q8_k_tensor(g->packed,g->norm,MUSE_D,1) ||
        !MM(e->weights.output,g->logits,1) ||
        !q36_gpu_muse_op(g->logits,NULL,NULL,NULL,NULL,p,(MUSE_VOCAB+127)/128,1,1) ||
        !q36_gpu_tensor_read(g->logits,0,s->logits,MUSE_VOCAB*4)) return false;
#undef NORM
#undef MM
    s->logits_host_valid=true;
    return true;
}

static bool muse_gpu_forward(q36_session *s,const int *ids,unsigned n,unsigned pos,bool logits) {
    return muse_gpu_forward_input(s,ids,NULL,n,pos,logits);
}
#endif
