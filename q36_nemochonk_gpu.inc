#if !defined(Q36_NO_GPU) && !defined(Q36_METAL)
static bool nc_head_stage(q36_engine *e);
static bool nc_head_tensor(const q36_tensor *t) {
    return t->name.len>=7 && !memcmp(t->name.ptr,"blk.40.",7);
}
#include "q36_nemochonk_ssd.inc"

typedef struct {
    q36_gpu_tensor *streams,*y,*router,*predict,*latentq;
    q36_gpu_tensor *up[NC_USED],*out[NC_USED],*outputs;
    int next[NC_USED];
} nc_row;

typedef struct nc_gpu {
    q36_gpu_tensor *streams,*x,*y,*qkv,*k,*v,*gate,*ab,*beta,*att,*packed;
    struct nc_gpu *draft;
    nc_cache *cache;
    float *last,*prefix;
    unsigned banks,bank,pending,reused,undo;
    unsigned frontier,trial,proposed,accepted,skipped;
    q36_gpu_tensor *state[NC_L],*history[NC_L],*kv[NC_L];
    q36_gpu_tensor *key,*query,*weights,*selected,*scores;
    q36_gpu_tensor *shortcut,*latent,*mid,*sum,*logits,*arena,*expert;
    nc_row *row;
    unsigned cap,kv_rows;
    uint64_t bytes;
    bool reset,rolling;
} nc_gpu;

/* KV slots follow the scratch slots in descending offset order. Remove
 * every pair touched by the next write, including a possible draft row.
 * The directory points into this array, so surviving slots must not move. */
static void nc_trim_spare(nc_cache *p,unsigned live) {
    while (p->spare.size) {
        nc_slot *s=p->spare.slot+p->spare.size-1;
        if (live && (s->bank==p->arena || s->bank==p->staging || s->offset>=live)) break;
        if (s->key) {
            p->map[s->key]=NULL;
            p->used--;
        }
        p->spare.size--;
        p->size--;
    }
}

static void nc_release_spare(nc_cache *p) {
    if (p->prefill) p->size+=p->first[0];
    nc_trim_spare(p,0);
    free(p->spare.slot);
    p->spare=(nc_pool){0};
    p->prefill=false;
    p->arena=NULL;
}

/* During prefill the arena and staging buffer are busy. Split only the
 * unused KV space among routed layers, keeping the partition stable across
 * chunks. Decode can use all surviving slots as one pool. */
static nc_pool nc_layer_spare(nc_cache *p,unsigned il) {
    if (!p->prefill) return p->spare;
    unsigned first=p->first[il],end=p->first[il+1];
    if (end>p->spare.size) end=p->spare.size;
    if (first>=end) return (nc_pool){0};
    return (nc_pool){.slot=p->spare.slot+first,.size=end-first};
}

static void nc_init_spare(nc_gpu *g,unsigned live,bool prefill) {
    nc_cache *p=g->cache;
    unsigned char *kv[NC_L]={0};
    unsigned narrow=p->stride,extent=0,layers=0,banks=0;
    for (unsigned i=0;i<NC_L;i++) {
        nc_pool *b=p->pool+i;
        if (b->size) {
            layers++;
            if (b->stride<narrow) narrow=b->stride;
        }
        if (!p->tail || !g->kv[i] || !(kv[i]=q36_gpu_tensor_contents(g->kv[i]))) continue;
        unsigned bytes=q36_gpu_tensor_bytes(g->kv[i]) & ~255u;
        if (!banks || bytes<extent) extent=bytes;
        banks++;
    }
    unsigned space=extent>live ? extent-live : 0;
    if (prefill && (!layers || space<narrow)) return;
    unsigned staging=p->limit*p->stride;
    unsigned count=(uint64_t)g->cap*NC_BATCH_BYTES/p->stride+staging/narrow+banks*(space/narrow);
    unsigned char *ptr=q36_gpu_tensor_contents(g->arena);
    if (!ptr) return;
    unsigned width[]={3*NC_D*4,NC_D*4,NC_E*4,NC_E*4,NC_LATENT_Q,NC_USED*NC_UP_Q,NC_USED*NC_LATENT*4};
    unsigned start=0;
    p->arena=g->arena;
    p->spare.slot=xcalloc(count,sizeof(nc_slot));
    for (unsigned i=0;i<sizeof(width)/sizeof(*width);i++) {
        unsigned end=start+g->cap*width[i];
        for (unsigned off=start+2*width[i];off+p->stride<=end;off+=p->stride)
            p->spare.slot[p->spare.size++]=(nc_slot){.bank=g->arena,.ptr=ptr+off,.offset=off,.bytes=p->stride};
        start=end;
    }
    /* Leave the arena usable by every layer. Pack the idle prediction
     * buffer with the smallest experts during decode. */
    if (p->staging) for (unsigned off=0;off+narrow<=staging;off+=narrow)
        p->spare.slot[p->spare.size++]=(nc_slot){.bank=p->staging,.ptr=p->stage+off,.offset=off,.bytes=narrow};

    /* Divide bytes evenly across layers, rounding each boundary to the
     * nearest complete expert. Walk all KV banks at the same offset so
     * the directory can still shrink by popping slots from the end. */
    p->first[0]=p->spare.size;
    unsigned layer=0,off=extent;
    for (unsigned i=0;i<NC_L;i++) {
        if (p->pool[i].size && space) {
            unsigned stride=p->pool[i].stride;
            unsigned end=extent-(uint64_t)space*++layer/layers;
            while (off>=live+stride && off>=end+stride/2) {
                off-=stride;
                for (unsigned j=0;j<NC_L;j++) if (kv[j])
                    p->spare.slot[p->spare.size++]=(nc_slot){.bank=g->kv[j],.ptr=kv[j]+off,.offset=off,.bytes=stride};
            }
        }
        p->first[i+1]=p->spare.size;
    }
    p->prefill=prefill;
    p->size+=p->spare.size-(prefill ? p->first[0] : 0);
}

static void nc_spare(nc_gpu *g,unsigned n,unsigned rows) {
    nc_cache *p=g->cache;
    unsigned live=rows*NC_FP8_ROW;
    if (p->arena && (p->arena!=g->arena || (n>2 && !p->prefill))) nc_release_spare(p);
    if (g->cap<64) return;
    if (p->arena) {
        nc_trim_spare(p,live);
        if (n>2 || !p->prefill) return;
        p->size+=p->first[0];
        p->prefill=false;
    } else {
        if (n>2 && n<64) return;
        nc_init_spare(g,live,n>2);
        if (n>2 || !p->arena) return;
    }
    if (p->profile) fprintf(stderr,"q36: NemoChonk decode cache %u experts (%u borrowed)\n",
                            p->size,p->spare.size);
}

static void nc_gpu_free(nc_gpu *g) {
    if (!g) return;
    if (g->cache && g->cache->arena==g->arena) nc_release_spare(g->cache);
    if (g->draft && getenv("Q36_MTP_PROFILE"))
        fprintf(stderr,"q36: NemoChonk MTP accepted=%u proposed=%u skipped=%u reused=%u\n",
                g->accepted,g->proposed,g->skipped,g->reused);
    nc_gpu_free(g->draft);
    free(g->last);
    free(g->prefix);
    for (int i=0;i<NC_L;i++) {
        q36_gpu_tensor_free(g->state[i]);
        q36_gpu_tensor_free(g->history[i]);
        q36_gpu_tensor_free(g->kv[i]);
    }
    for (unsigned i=0;i<g->cap;i++) {
        nc_row *r=g->row+i;
        q36_gpu_tensor_free(r->streams);
        q36_gpu_tensor_free(r->y);
        q36_gpu_tensor_free(r->router);
        q36_gpu_tensor_free(r->predict);
        q36_gpu_tensor_free(r->latentq);
        q36_gpu_tensor_free(r->outputs);
        for (int j=0;j<NC_USED;j++) {
            q36_gpu_tensor_free(r->up[j]);
            q36_gpu_tensor_free(r->out[j]);
        }
    }
    free(g->row);
    q36_gpu_tensor *buf[]={g->expert,g->arena,g->x,g->k,g->v,g->qkv,g->gate,g->beta,g->ab,
        g->att,g->packed,g->key,g->query,g->weights,g->selected,g->scores,
        g->shortcut,g->latent,g->mid,g->sum,g->logits};
    for (unsigned i=0;i<sizeof(buf)/sizeof(*buf);i++) q36_gpu_tensor_free(buf[i]);
    free(g);
}

static nc_gpu *nc_gpu_new(q36_engine *e,unsigned ctx,unsigned rows) {
    nc_gpu *g=xcalloc(1,sizeof(*g));
#define ALLOC(t,n) if (!(g->t=q36_gpu_tensor_alloc((uint64_t)(n)*4))) goto fail
    unsigned cap=nc_batch(e->prefill_cap_override,ctx);
    if (e->activation_dump_prefix) cap=1;
    while (!(g->arena=q36_gpu_tensor_alloc_uninitialized((uint64_t)cap*NC_BATCH_BYTES))) {
        if (!e->nc->auto_batch || cap<=NC_ROUTE_TILE) goto fail;
        nc_trim_batch(e,ctx,(uint64_t)cap*NC_BATCH_BYTES,(uint64_t)(cap-1)*NC_BATCH_BYTES);
        cap=e->prefill_cap_override;
    }
    g->cap=cap;
    g->banks=nc_banks(e);
    g->kv_rows=rows;
    g->row=xcalloc(cap,sizeof(nc_row));
    uint64_t off=0;
#define VIEW(t,n) do { \
    if (!(r->t=q36_gpu_tensor_view(g->arena,off,n))) goto fail; \
    off+=(n); \
} while (0)
    /* Each field is contiguous across tokens. A tile uses the first row's
     * view directly. Single-token operations still touch only one row. */
    uint64_t router=cap*4*NC_D*4,predict=router+cap*NC_E*4;
    uint64_t latent=predict+cap*NC_E*4;
    off=latent+cap*NC_LATENT_Q+cap*NC_USED*NC_UP_Q;
    for (unsigned i=0;i<cap;i++) {
        nc_row *r=g->row+i;
        unsigned n=cap-i<NC_ROUTE_TILE ? cap-i : NC_ROUTE_TILE;
        r->streams=q36_gpu_tensor_view(g->arena,i*3*NC_D*4,n*3*NC_D*4);
        r->y=q36_gpu_tensor_view(g->arena,(cap*3+i)*NC_D*4,n*NC_D*4);
        /* Resident experts gather and scatter across the full chunk. */
        unsigned rows=i ? n : cap;
        r->router=q36_gpu_tensor_view(g->arena,router+i*NC_E*4,rows*NC_E*4);
        r->predict=q36_gpu_tensor_view(g->arena,predict+i*NC_E*4,rows*NC_E*4);
        r->latentq=q36_gpu_tensor_view(g->arena,latent+i*NC_LATENT_Q,rows*NC_LATENT_Q);
        r->outputs=q36_gpu_tensor_view(g->arena,off,rows*NC_USED*NC_LATENT*4);
        if (!r->streams || !r->y || !r->router || !r->predict || !r->latentq || !r->outputs) goto fail;
        for (int j=0;j<NC_USED;j++) VIEW(out[j],NC_LATENT*4);
    }
    off=latent+cap*NC_LATENT_Q;
    /* A resident stage can use the streamed activation slots as
     * one contiguous UP buffer. */
    g->expert=q36_gpu_tensor_view(g->arena,off,(uint64_t)cap*NC_USED*NC_UP_Q);
    if (!g->expert) goto fail;
    for (unsigned i=0;i<cap;i++) {
        nc_row *r=g->row+i;
        for (int j=0;j<NC_USED;j++) VIEW(up[j],NC_UP_Q);
    }
#undef VIEW
    ALLOC(x,NC_D*NC_TILE);
    ALLOC(qkv,NC_CONV*NC_TILE);
    g->k=q36_gpu_tensor_view(g->qkv,NC_G*NC_K*4,(NC_CONV*NC_TILE-NC_G*NC_K)*4);
    g->v=q36_gpu_tensor_view(g->qkv,4*NC_G*NC_K*4,(NC_CONV*NC_TILE-4*NC_G*NC_K)*4);
    ALLOC(gate,NC_INNER*NC_TILE);
    ALLOC(ab,4*NC_G*NC_TILE);
    g->beta=q36_gpu_tensor_view(g->ab,NC_G*4,(4*NC_TILE-1)*NC_G*4);
    if (!g->k || !g->v || !g->beta) goto fail;
    ALLOC(att,NC_Q*NC_TILE);
    ALLOC(packed,NC_PACKED/4);
    ALLOC(key,NC_TILE*NC_ID);
    ALLOC(query,NC_TILE*NC_IH*NC_ID);
    ALLOC(weights,NC_TILE*NC_IH);
    ALLOC(selected,NC_TILE*NC_TOP);
    ALLOC(scores,nc_score_count(ctx));
    ALLOC(shortcut,NC_D*NC_ROUTE_TILE);
    ALLOC(latent,NC_LATENT*NC_ROUTE_TILE);
    ALLOC(mid,NC_MID);
    ALLOC(sum,NC_LATENT*NC_ROUTE_TILE);
    ALLOC(logits,NC_VOCAB);
    for (unsigned i=e->layer_start;i<=e->layer_end;i++) {
        if (e->weights.layer[i].kind==Q36_LAYER_RECURRENT) {
            ALLOC(state[i],g->banks*NC_INNER*NC_K);
            ALLOC(history[i],(g->banks+2)*NC_CONV);
            g->bytes+=NC_REC*4;
        } else {
            g->kv[i]=q36_gpu_kv_alloc((uint64_t)rows*NC_FP8_ROW,(uint64_t)ctx*NC_FP8_ROW);
            if (!g->kv[i]) goto fail;
            g->bytes+=(uint64_t)g->kv_rows*NC_FP8_ROW;
        }
    }
#undef ALLOC
    if (e->nc->cache && !e->nc->cache->shared && !e->ssd_streaming_cache_bytes &&
        !e->ssd_streaming_cache_experts && nc_flag("Q36_NC_SPARE",true))
        g->cache=e->nc->cache;
    if (e->nc_draft) {
        g->draft=nc_gpu_new(e->nc_draft,ctx,rows);
        if (!g->draft) goto fail;
        g->draft->y=g->draft->row->y;
        g->last=xcalloc(2*NC_D,sizeof(float));
        if (!e->ssd_streaming) g->prefix=xmalloc(3*NC_D*sizeof(float));
        g->bytes+=g->draft->bytes;
    }
    return g;
fail:
    nc_gpu_free(g);
    return NULL;
}

static nc_gpu *nc_gpu_create(q36_engine *e,unsigned ctx) {
    return nc_gpu_new(e,ctx,nc_initial_rows(e,ctx));
}

/* Bound pages keep their addresses. A flat fallback needs one temporary
 * layer copy. A partial failure leaves every old row usable on retry. */
static bool nc_grow_kv(nc_gpu *g,unsigned need,unsigned ctx) {
    if (need>ctx) return false;
    if (need<=g->kv_rows) return true;
    unsigned rows=(need+16383u)&~16383u;
    if (rows>ctx) rows=ctx;
    uint64_t size=(uint64_t)rows*NC_FP8_ROW,extra=0,peak=0;
    for (nc_gpu *p=g;p;p=p->draft) {
        for (int i=0;i<NC_L;i++) {
            uint64_t old=q36_gpu_tensor_bytes(p->kv[i]);
            if (!old || old>=size) continue;
            extra+=size-old;
            uint64_t required=extra+(q36_gpu_kv_paged(p->kv[i]) ? 0 : old);
            if (peak<required) peak=required;
        }
    }
    if (!nc_memory_fits("KV growth",peak,q36_gpu_uma_available())) return false;
    for (nc_gpu *p=g;p;p=p->draft) {
        for (int i=0;i<NC_L;i++) {
            q36_gpu_tensor *before=p->kv[i];
            uint64_t old=q36_gpu_tensor_bytes(before);
            if (!old || old>=size) continue;
            if (q36_gpu_kv_paged(before)) {
                if (!q36_gpu_kv_extend(before,size)) return false;
            } else {
                q36_gpu_tensor *after=q36_gpu_tensor_alloc_uninitialized(size);
                if (!after || !q36_gpu_tensor_copy(after,0,before,0,old) || !q36_gpu_synchronize()) {
                    q36_gpu_tensor_free(after);
                    return false;
                }
                p->kv[i]=after;
                q36_gpu_tensor_free(before);
            }
            p->bytes+=size-old;
            if (p!=g) g->bytes+=size-old;
        }
    }
    if (g->draft) g->draft->kv_rows=rows;
    g->kv_rows=rows;
    return true;
}

static bool nc_gpu_reset(nc_gpu *g) {
    g->frontier=g->trial=0;
    g->bank=g->pending=0;
    for (int i=0;i<NC_L;i++)
        if (g->state[i] && (!q36_gpu_tensor_zero(g->state[i]) || !q36_gpu_tensor_zero(g->history[i])))
            return false;
    return true;
}

static q36_gpu_tensor *nc_weight(const q36_engine *e,const q36_tensor *t) {
    return q36_gpu_cached_tensor(e->model.map,e->model.size,t->abs_offset,t->bytes);
}

static bool nc_gpu_mm(const q36_engine *e,nc_gpu *g,const q36_tensor *t,
                      q36_gpu_tensor *x,q36_gpu_tensor *out,unsigned n) {
    const unsigned w=t->dim[0],h=t->dim[1];
    if (t->type==Q36_TENSOR_Q8_0)
        return q36_gpu_nc_op(NC_Q8,n*w/128,1,0,0,g->packed,x,NULL,NULL,NULL) &&
               q36_gpu_nc_k(out,g->packed,nc_weight(e,t),t->type,w,h,n,h);
    if (t->type==Q36_TENSOR_F32 || t->type==Q36_TENSOR_BF16)
        return q36_gpu_tensor_matmul_scaled(&e->model,t,x,out,w,h,n,1);
    if (!q36_gpu_quantize_q8_k_tensor(g->packed,x,w,n)) return false;
    if (t->type==Q36_TENSOR_Q4_K || t->type==Q36_TENSOR_Q5_K) {
        /* Scores are live only between the attention projections. */
        q36_gpu_tensor *p=q36_gpu_nc_panel(g->scores,g->packed,w,n);
        return p && q36_gpu_nc_k(out,p,nc_weight(e,t),t->type,w,h,n,h);
    }
    if (t->type==Q36_TENSOR_Q6_K || ((n==NC_TILE || n==2) && t->type==Q36_TENSOR_IQ4_XS))
        return q36_gpu_nc_k(out,g->packed,nc_weight(e,t),t->type,w,h,n,h);
    return q36_gpu_tensor_matmul_q8_scaled(&e->model,t,g->packed,out,w,h,n,1);
}

#define TRY(call) do { if (!(call)) { fprintf(stderr,"q36: NemoChonk Vulkan failed: %s\n",#call); return false; } } while (0)
#define W(t) nc_weight(e,t)
#define MM(t,x,y) TRY(nc_gpu_mm(e,g,t,x,y,1))
#define OP(op,gx,n,a,b,c,d,f) TRY(q36_gpu_nc_op(op,gx,1,n,0,a,b,c,d,f))
#define RMS(x,t,n) TRY(q36_gpu_rms_norm_weight_rows_tensor(x,x,e->model.map,e->model.size,(t)->abs_offset,n,1,NC_EPS))

static bool nc_gpu_read(const q36_engine *e,nc_gpu *g,q36_gpu_tensor *x,
                        const q36_tensor *read,const q36_tensor *norm,unsigned n) {
    OP(NC_READ,n*NC_D/128,0,x,g->streams,W(read),NULL,NULL);
    return q36_gpu_rms_norm_weight_rows_tensor(x,x,e->model.map,e->model.size,norm->abs_offset,NC_D,n,NC_EPS);
}

static bool nc_gpu_gdp(const q36_engine *e,nc_gpu *g,unsigned il,unsigned pos,unsigned n) {
    const q36_layer_weights *l=&e->weights.layer[il];
    TRY(q36_gpu_quantize_q8_k_tensor(g->packed,g->x,NC_D,n));
    const q36_tensor *w[]={l->attn_q,l->attn_k,l->attn_v,l->attn_gate};
    q36_gpu_tensor *out[]={g->qkv,g->k,g->v,g->gate};
    q36_gpu_tensor *panel=q36_gpu_nc_panel(g->scores,g->packed,NC_D,n);
    TRY(panel);
    for (unsigned j=0;j<4;j++) {
        unsigned type=w[j]->type;
        bool pair=type==Q36_TENSOR_Q4_K || type==Q36_TENSOR_Q5_K;
        TRY(q36_gpu_nc_k(out[j],pair ? panel : g->packed,W(w[j]),type,NC_D,w[j]->dim[1],n,
                         j==3 ? NC_INNER : NC_CONV));
    }
    OP(NC_Q8,n*NC_D/128,0,g->packed,g->x,NULL,NULL,NULL);
    TRY(q36_gpu_nc_k(g->ab,g->packed,W(l->ssm_alpha),Q36_TENSOR_Q8_0,NC_D,NC_G,n,4*NC_G));
    TRY(q36_gpu_nc_k(g->beta,g->packed,W(l->ssm_beta),Q36_TENSOR_Q8_0,NC_D,3*NC_G,n,4*NC_G));
    /* A trial reads the committed bank and writes the other one. The
     * convolution ring and attention KV both append outside the live span. */
    bool pair=g->trial && pos+1==g->trial && n==2;
    bool step=pair || (g->trial && pos==g->trial) || g->rolling;
    unsigned dst=step ? (g->bank+1)%g->banks : g->bank;
    TRY(q36_gpu_nc_op(g->banks>1 ? NC_CONVOLVE4 : NC_CONVOLVE,NC_CONV/128,1,pos,n+16*(g->banks==3),
                      g->qkv,g->history[il],W(l->ssm_conv1d),NULL,NULL));
    OP(NC_L2,n*4*NC_G,0,g->qkv,NULL,NULL,NULL,NULL);
    TRY(q36_gpu_nc_op(g->banks>1 ? NC_DELTA2 : NC_DELTA,NC_INNER,1,n,g->bank+4*dst+16*pair,
                      g->state[il],g->qkv,W(l->ssm_a),g->ab,W(l->ssm_dt)));
    OP(NC_GATE,n*NC_G,0,g->att,g->qkv,g->gate,W(l->ssm_norm),NULL);
    TRY(nc_gpu_mm(e,g,l->attn_output,g->att,g->y,n));
    return true;
}

static bool nc_gpu_kv(const q36_engine *e,nc_gpu *g,unsigned il,unsigned pos,unsigned rows) {
    if (pos>g->kv_rows || rows>g->kv_rows-pos) return false;
    const q36_layer_weights *l=&e->weights.layer[il];
    const nc_layer *a=&e->nc->layer[il];
    q36_gpu_tensor *kv=g->kv[il];
    TRY(nc_gpu_mm(e,g,l->attn_k,g->x,g->k,rows));
    if (l->attn_k->type==Q36_TENSOR_BF16) {
        TRY(nc_gpu_mm(e,g,l->attn_v,g->x,g->v,rows));
        TRY(nc_gpu_mm(e,g,l->indexer_k_proj,g->x,g->key,rows));
    } else {
        TRY(q36_gpu_nc_k(g->v,g->packed,W(l->attn_v),Q36_TENSOR_Q8_0,NC_D,NC_HD,rows,NC_HD));
        TRY(q36_gpu_nc_k(g->key,g->packed,W(l->indexer_k_proj),Q36_TENSOR_Q8_0,NC_D,NC_ID,rows,NC_ID));
    }
    OP(NC_NORM,rows,NC_ID,g->key,g->key,W(l->indexer_k_norm),W(a->index_k_bias),NULL);
    TRY(q36_gpu_nc_op(NC_PACK,5,rows,pos,0,kv,g->k,g->v,g->key,NULL));
    return true;
}

static bool nc_gpu_mqa(const q36_engine *e,nc_gpu *g,unsigned il,unsigned pos,unsigned rows) {
    const q36_layer_weights *l=&e->weights.layer[il];
    const nc_layer *a=&e->nc->layer[il];
    q36_gpu_tensor *kv=g->kv[il];
    unsigned n=pos+1;
    TRY(nc_gpu_mm(e,g,l->attn_q,g->x,g->att,rows));
    TRY(nc_gpu_kv(e,g,il,pos,rows));
    if (n>NC_TOP) {
        OP(NC_NORM,rows,NC_D,g->mid,g->x,W(l->indexer_q_norm),W(a->index_q_bias),NULL);
        TRY(nc_gpu_mm(e,g,l->indexer_q_proj,g->mid,g->query,rows));
        TRY(nc_gpu_mm(e,g,a->index_proj,g->x,g->weights,rows));
        OP(NC_ROUND,rows*NC_IH,0,g->query,NULL,NULL,NULL,NULL);
        /* Reuse the attention scores until all queries have their own
         * sorted positions. At maximum context one prefix fills the buffer. */
        unsigned step=q36_gpu_tensor_bytes(g->scores)/sizeof(float)/(pos+rows);
        if (!step) return false;
        for (unsigned t=0;t<rows;t+=step) {
            unsigned m=rows-t<step ? rows-t : step;
            TRY(q36_gpu_nc_op(NC_INDEX,pos+t+m,m,n+t,t,g->scores,g->query,kv,g->weights,NULL));
            TRY(q36_gpu_nc_op(NC_SELECT,m,1,n+t,t,g->selected,g->scores,g->mid,NULL,NULL));
        }
    }
    /* Each tile is entirely dense or entirely sparse. */
    unsigned len=n>NC_TOP ? NC_TOP : pos+rows;
    TRY(q36_gpu_nc_op(NC_SCORE,len,NC_H*rows,n,0,g->scores,g->att,kv,g->selected,NULL));
    TRY(q36_gpu_nc_op(NC_SOFTMAX,NC_H,rows,n,0,g->scores,NULL,NULL,NULL,NULL));
    TRY(q36_gpu_nc_op(NC_VALUE,NC_Q/128,rows,n,0,g->mid,g->scores,kv,g->selected,NULL));
    TRY(nc_gpu_mm(e,g,l->attn_output,g->mid,g->y,rows));
    return true;
}

static bool nc_gpu_mix(q36_session *s,unsigned i,unsigned pos,unsigned n,bool normalized) {
    q36_engine *e=s->engine;
    nc_gpu *g=s->runtime;
    const q36_layer_weights *l=&e->weights.layer[i];
    const nc_layer *a=&e->nc->layer[i];
    if (!normalized) TRY(nc_gpu_read(e,g,g->x,a->attn.read,l->attn_norm,n));
    TRY(q36_dump_activation_gpu(s,Q36_DUMP_ATTN_NORM,i,g->x));
    if (l->kind==Q36_LAYER_RECURRENT) TRY(nc_gpu_gdp(e,g,i,pos,n));
    else TRY(nc_gpu_mqa(e,g,i,pos,n));
    TRY(q36_dump_activation_gpu(s,Q36_DUMP_ATTN_OUT,i,g->y));
    if (!l->ffn_norm)
        return q36_gpu_nc_op(NC_WRITE,n*NC_D/128,1,0,0,g->streams,g->y,W(a->attn.mix),W(a->attn.write),NULL);
    OP(NC_WRITE_READ,n*NC_D/128,0,g->streams,g->y,W(a->attn.mix),W(a->attn.write),W(a->ffn.read));
    TRY(q36_gpu_rms_norm_weight_rows_tensor(g->x,g->y,e->model.map,e->model.size,
                                            l->ffn_norm->abs_offset,NC_D,n,NC_EPS));
    TRY(q36_dump_activation_gpu(s,Q36_DUMP_FFN_NORM,i,g->x));
    TRY(nc_gpu_mm(e,g,l->ffn_up_shexp,g->x,g->mid,n));
    OP(NC_ACT,n*l->ffn_up_shexp->dim[1]/128,0,g->mid,NULL,NULL,NULL,NULL);
    TRY(nc_gpu_mm(e,g,l->ffn_down_shexp,g->mid,g->y,n));
    return true;
}

typedef struct {
    unsigned il,n,pos,predict,staged,votes[NC_E];
    bool normalized;
    int head[NC_E];
    nc_slot *slot[NC_E];
    nc_guess *ready[NC_E];
} nc_plan;

static void nc_select_row(nc_gpu *g,unsigned t) {
    g->streams=g->row[t].streams;
    g->y=g->row[t].y;
}

static bool nc_mix_rows(q36_session *s,nc_plan *d) {
    const q36_layer_weights *l=s->engine->weights.layer+d->il;
    bool tile=!s->dump_active && q36_gpu_nc_packed();
    for (unsigned t=0;t<d->n;) {
        unsigned pos=d->pos+t;
        bool crosses=l->kind==Q36_LAYER_FULL_ATTN && pos<NC_TOP && pos+NC_TILE>NC_TOP;
        unsigned n=tile && !crosses && d->n-t>=NC_TILE ? NC_TILE : 1;
        /* Use the verification pair for short tails too. A pair still
         * needs one common attention mode on both sides of the tile. */
        if (tile && n==1 && d->n-t>=2 && (l->kind!=Q36_LAYER_FULL_ATTN || pos+1!=NC_TOP) &&
            !getenv("Q36_NC_SINGLE_MIX")) n=2;
        nc_select_row(s->runtime,t);
        TRY(nc_gpu_mix(s,d->il,d->pos+t,n,d->normalized));
        t+=n;
    }
    return true;
}

/* The shortcut sees the residual before the mixer. Once the latent inputs
 * are packed, its scratch holds all ten (expert, rank) pairs per token. */
static bool nc_gpu_route(q36_engine *e,nc_gpu *g,nc_plan *d,bool predict) {
    unsigned il=d->il,next=il+1;
    const nc_layer *a=e->nc->layer+il;
    nc_cache *p=e->nc->cache;
    while (next<=e->layer_end && !e->nc->layer[next].shortcut) next++;
    if (predict && next<=e->layer_end) d->predict=next;
    unsigned step=(d->n+255)/256;
    unsigned tile=q36_gpu_nc_packed() ? NC_ROUTE_TILE : 1;
    for (unsigned t=0;t<d->n;t+=tile) {
        unsigned n=d->n-t<tile ? d->n-t : tile;
        nc_row *r=g->row+t;
        nc_select_row(g,t);
        /* During resident decode the mixer input can stay in x through routing.
         * SSD needs the router first so the reads can overlap the mixer. */
        if (!p && d->n==1 && q36_gpu_nc_grouped())
            d->normalized=q36_gpu_nc_read_pair(g->shortcut,g->x,g->streams,W(a->shortcut),
                    W(a->attn.read),W(a->pre_norm),W(e->weights.layer[il].attn_norm),NC_EPS);
        if (!d->normalized) TRY(nc_gpu_read(e,g,g->shortcut,a->shortcut,a->pre_norm,n));
        TRY(nc_gpu_mm(e,g,e->weights.layer[il].ffn_gate_inp,g->shortcut,r->router,n));
        TRY(nc_gpu_mm(e,g,a->down,g->shortcut,g->latent,n));
        TRY(q36_gpu_nc_latent_q8(r->latentq,g->latent,n,NC_LATENT_Q));
    }
    if (!p && q36_gpu_nc_grouped())
        return q36_gpu_nc_op(NC_ROUTE,d->n,1,0,NC_SCALE,g->row->router,g->shortcut,W(a->bias),NULL,NULL);
    if (d->predict) {
        const nc_layer *b=e->nc->layer+next;
        if (step>1) tile=1;
        for (unsigned t=0;t<d->n;t+=tile*step) {
            unsigned n=d->n-t<tile ? d->n-t : tile;
            nc_select_row(g,t);
            TRY(nc_gpu_read(e,g,g->shortcut,b->shortcut,b->pre_norm,n));
            TRY(nc_gpu_mm(e,g,e->weights.layer[next].ffn_gate_inp,g->shortcut,g->row[t].predict,n));
        }
    }
    memset(d->head,-1,sizeof(d->head));
    uint16_t *freq=p && p->frequency ? p->freq+il*NC_E+1 : NULL;
    if (freq && d->n>=64) memset(freq,0,NC_E*sizeof(*freq));
    for (unsigned t=0;t<d->n;t++) {
        nc_row *r=g->row+t;
        uint32_t ids[NC_USED];
        /* Keep the weights in rank order for the final sum. */
        float *z=q36_gpu_tensor_contents(r->router);
        TRY(z && q36_all_finite(z,NC_E));
        nc_route(z,e->nc->router_bias[il],ids,z);
        /* Bias retention toward the end of long prompts, closest to decode. */
        unsigned credit=d->n<64 ? 8 : d->n>=512 && t+256>=d->n ? 20 : 4;
        if (p && p->long_prompt) credit=d->n<64 ? 32 : t+1024>=d->n ? 15 : 1;
        bool sample=p && p->long_prompt && d->n>=2048 && t+256>=d->n;
        if (sample) p->samples++;
        for (unsigned j=0;j<NC_USED;j++) {
            unsigned id=ids[j];
            if (sample && d->head[id]>=(int)((t-1)*NC_USED)) p->repeats++;
            r->next[j]=d->head[id];
            d->head[id]=t*NC_USED+j;
            if (freq && freq[id]<=UINT16_MAX-credit) freq[id]+=credit;
        }
        if (d->predict && t%step==0) {
            float w[NC_USED];
            z=q36_gpu_tensor_contents(r->predict);
            TRY(z);
            nc_route(z,e->nc->router_bias[next],ids,w);
            for (unsigned j=0;j<NC_USED;j++) d->votes[ids[j]]++;
        }
    }
    if (p) {
        d->staged=nc_finish_ahead(p,d->ready,il);
        if (p->profile && p->limit) for (unsigned id=0;id<NC_E;id++) {
            if (!d->ready[id]) continue;
            for (int k=d->head[id];k>=0;k=g->row[k/NC_USED].next[k%NC_USED]) p->covered++;
        }
    }
    return true;
}

static bool nc_experts(q36_engine *e,nc_gpu *g,nc_plan *d,unsigned *ids,unsigned n,
                       bool up,bool down) {
    const q36_layer_weights *l=e->weights.layer+d->il;
    for (unsigned i=0;i<n;i++) {
        unsigned id=ids[i];
        nc_slot *s=d->slot[id];
        const q36_tensor *u=l->ffn_up_exps,*v=l->ffn_down_exps;
        uint64_t uoff=s ? s->offset : id*(u->bytes/NC_E);
        uint64_t voff=s ? uoff+u->bytes/NC_E : id*(v->bytes/NC_E);
        /* Pack routes for the same expert into one dispatch. Its activation
         * stays in the token's own slot even when DOWN arrives much later. */
        for (int k=d->head[id];k>=0;) {
            q36_gpu_nc_batch b={0};
            do {
                nc_row *r=g->row+k/NC_USED;
                unsigned j=k%NC_USED;
                b.latent[b.n]=r->latentq;
                b.act[b.n]=r->up[j];
                b.out[b.n++]=r->out[j];
                k=r->next[j];
            } while (k>=0 && b.n<NC_USED && q36_gpu_nc_grouped());
            if (up) {
                TRY(q36_gpu_nc_expert(g->mid,b.latent[0],s ? s->bank : W(u),uoff,u->type,NC_LATENT,NC_F,NULL,1,&b));
                TRY(q36_gpu_nc_act_q8(b.act[0],g->mid,NC_F,&b));
            }
            if (down) TRY(q36_gpu_nc_expert(b.out[0],b.act[0],s ? s->bank : W(v),
                                            voff,v->type,NC_F,NC_LATENT,NULL,1,&b));
        }
    }
    return true;
}

typedef struct {
    nc_plan *plan;
    unsigned *ids;
} nc_copy;

static void nc_copy_staged(void *arg,uint64_t start,uint64_t end) {
    nc_copy *c=arg;
    for (unsigned j=start;j<end;j++) {
        unsigned id=c->ids[j];
        nc_guess *a=c->plan->ready[id];
        memcpy(c->plan->slot[id]->ptr,a->up.dst,a->up.bytes+a->down.bytes);
    }
}

/* Bucket routes by the number of tokens sharing one weight decode.
 * DOWN scatters directly into the original summation order. */
static bool nc_order_routes(nc_plan *d,nc_row *r,uint32_t *order,unsigned *count) {
    unsigned size[NC_E]={0},at[NC_GROUP+1]={0};
    memset(d->head,-1,sizeof(d->head));
    for (unsigned k=0;k<d->n*NC_USED;k++) {
        unsigned id=order[k]>>16;
        if (id>=NC_E) return false;
        r[k/NC_USED].next[k%NC_USED]=d->head[id];
        d->head[id]=k;
        size[id]++;
    }
    for (unsigned id=0;id<NC_E;id++) {
        unsigned tail=size[id]%NC_GROUP;
        count[NC_GROUP]+=size[id]-tail;
        count[tail]+=tail;
    }
    for (unsigned i=2;i<=NC_GROUP;i++) at[i]=at[i-1]+count[i-1];
    for (unsigned id=0;id<NC_E;id++) {
        unsigned tail=size[id]%NC_GROUP;
        for (int k=d->head[id];k>=0;k=r[k/NC_USED].next[k%NC_USED]) {
            unsigned group=size[id]-- > tail ? NC_GROUP : tail;
            order[at[group]++]=(id<<16)|k;
        }
    }
    return true;
}

/* Pin resident experts before reserving any misses. A prompt may use more
 * distinct IDs than the pool holds. Fence only when recycling a live slot. */
static bool nc_run_layer(q36_session *s,nc_plan *d) {
    q36_engine *e=s->engine;
    nc_gpu *g=s->runtime;
    unsigned il=d->il,hit[NC_E],miss[NC_E],nh=0,nm=0;
    const q36_layer_weights *l=e->weights.layer+il;
    nc_cache *p=e->nc->cache;
    if (!p && q36_gpu_nc_grouped()) {
        const q36_tensor *u=l->ffn_up_exps,*v=l->ffn_down_exps;
        nc_row *r=g->row;
        unsigned count[NC_GROUP+1]={0};
        TRY(nc_mix_rows(s,d));
        /* The mixer never touches shortcut. Its GPU work can run while
         * the host buckets the previous submission's compact route list. */
        if (d->n>NC_DIRECT_ROWS) {
            uint32_t *order=q36_gpu_tensor_contents(g->shortcut);
            TRY(order && nc_order_routes(d,r,order,count));
        } else count[1]=d->n*NC_USED;
        /* Reuse the attention scores for the packed rows, or for UP
         * itself when the session has a small prefill arena. */
        bool wide=q36_gpu_tensor_bytes(g->expert)>q36_gpu_tensor_bytes(g->scores);
        q36_gpu_tensor *up=wide ? g->expert : g->scores;
        q36_gpu_tensor *act=wide ? g->scores : g->mid;
        unsigned batch=q36_gpu_tensor_bytes(up)/(4*NC_F);
        unsigned packed=q36_gpu_tensor_bytes(act)/(NC_F/256*Q36_VK_Q8_K_BYTES);
        if (batch>packed) batch=packed;
        unsigned i=0;
        for (unsigned group=1;group<=NC_GROUP;group++) while (count[group]) {
            unsigned n=count[group];
            if (n>batch) n=batch-batch%group;
            q36_gpu_nc_batch b={.n=n,.first=i,.group=group};
            TRY(q36_gpu_nc_expert(up,r->latentq,W(u),0,u->type,NC_LATENT,NC_F,g->shortcut,d->n,&b));
            TRY(q36_gpu_nc_act_q8(act,up,n*NC_F,NULL));
            TRY(q36_gpu_nc_expert(r->outputs,act,W(v),0,v->type,NC_F,NC_LATENT,g->shortcut,d->n,&b));
            i+=n;
            count[group]-=n;
        }
        return true;
    }
    if (p) p->tick++;
    for (unsigned id=0;id<NC_E;id++) {
        if (d->head[id]<0) continue;
        if (!p) hit[nh++]=id;
        else if ((d->slot[id]=p->map[il*NC_E+id+1])) {
            d->slot[id]->age=p->tick;
            hit[nh++]=id;
        } else miss[nm++]=id;
    }
    if (!p) return nc_mix_rows(s,d) && nc_experts(e,g,d,hit,nh,true,true);
    p->hits+=nh;
    p->reuse+=d->n*NC_USED-nh-nm;
    nc_pool *b=p->pool+(p->shared ? 0 : il);
    if (!p->early) TRY(nc_mix_rows(s,d) && q36_gpu_synchronize());
    nc_pool extra=nc_layer_spare(p,il);
    /* Only small pools can need a second decode wave. The shared
     * slots that cannot fit this layer do not count towards its room. */
    unsigned wave=b->size+extra.size;
    if (!p->prefill && b->size<nh+nm)
        for (unsigned i=0;i<extra.size;i++) wave-=extra.slot[i].bytes<b->stride;
    unsigned start=0,room=wave-nh;
    if (nm>room && p->frequency) nc_cold_first(miss,nm,p->freq+il*NC_E+1);
    /* A cold prompt can exceed one layer's pool. Borrow empty slots from
     * later layers for the coldest experts. The next route fences this
     * layer before reuse, and temporary slots never enter the directory. */
    nc_slot temp[NC_E];
    if (!p->shared && p->used<p->size && d->n>=64 && room<nm) {
        unsigned spare=0;
        for (unsigned i=il+1;i<=e->layer_end && spare<nm-room;i++)
            spare+=nc_borrow(p->pool+i,temp+spare,nm-room-spare,b->stride);
        for (unsigned j=0;j<spare;j++) d->slot[miss[j]]=temp+j;
        room+=spare;
    }
    if (p->long_prompt && d->n>=64 && nh && room<nm && wave>NC_BANK) {
        /* Warm batches can pin every hot slot. Start cold reads in the
         * unused prediction rows. Leave a final wave so the fence below
         * releases those rows before the next prediction starts. Recycle
         * one bank at a time instead of evicting the whole layer. */
        wave=NC_BANK;
        for (unsigned j=d->staged;p->staging && j<p->limit && room+wave<nm;j++) {
            unsigned off=j*p->stride;
            temp[room]=(nc_slot){.bank=p->staging,.ptr=p->stage+off,.offset=off};
            d->slot[miss[room]]=&temp[room];
            room++;
        }
    }
    bool first=true;
    do {
        unsigned count=nm-start;
        if (count>room) count=room;
        unsigned *ids=miss+start;
        unsigned nr=0;
        for (unsigned j=0;j<count;j++) {
            unsigned id=ids[j];
            if (!d->slot[id]) d->slot[id]=nc_victim(p,b,&extra);
            TRY(d->slot[id]);
            if (d->ready[id]) {
                ids[j]=ids[nr];
                ids[nr++]=id;
            }
        }
        unsigned reads=count-nr;
        for (unsigned j=0;j<reads;j++) {
            unsigned id=ids[nr+j];
            unsigned char *dst=d->slot[id]->ptr;
            p->job[j]=nc_part(l->ffn_up_exps,id,dst);
            p->job[reads+j]=nc_part(l->ffn_down_exps,id,dst+p->job[j].bytes);
            p->bytes+=p->job[j].bytes+p->job[reads+j].bytes;
        }
        p->reads+=reads;
        if (reads) nc_start_reads(p,reads);
        if (first && p->early) TRY(nc_mix_rows(s,d));
        nc_copy copy={d,ids};
        q36_parallel_for_rows(nr,8,e->n_threads,nc_copy_staged,&copy);
        p->useful+=nr;
        /* Once the last staged hit is copied, idle readers can look ahead
         * while other readers finish this layer's demand queue. */
        if (d->predict && start+count==nm) nc_predict(e,d->predict,d->votes);
        if (p->resident) {
            TRY(nc_experts(e,g,d,hit,nh,true,true));
            TRY(nc_experts(e,g,d,ids,nr,true,true));
            if (reads && p->workers) p->immediate+=nh+nr;
        }
        if (reads) {
            TRY(q36_gpu_submit());
            if (p->split) {
                TRY(nc_wait_reads(p,true));
                TRY(nc_experts(e,g,d,ids+nr,reads,true,false));
                TRY(q36_gpu_submit());
            }
            TRY(nc_wait_reads(p,false));
        }
        if (!p->resident) {
            TRY(nc_experts(e,g,d,hit,nh,true,true));
            TRY(nc_experts(e,g,d,ids,nr,true,true));
        }
        TRY(nc_experts(e,g,d,ids+nr,reads,!p->split,true));
        for (unsigned j=0;j<count;j++) {
            unsigned id=ids[j],key=il*NC_E+id+1;
            if (!d->slot[id]->age) continue;
            p->map[key]=d->slot[id];
            p->map[key]->key=key;
            p->used++;
        }
        start+=count;
        if (start<nm) {
            TRY(q36_gpu_synchronize());
            p->tick++;
            first=false;
            room=wave;
            nh=0;
        }
    } while (start<nm);
    return true;
}

static bool nc_combine(q36_engine *e,nc_gpu *g,const nc_layer *a,nc_row *r,unsigned n) {
    /* Disk completion order must never affect floating-point addition. */
    OP(NC_SUM,n*NC_LATENT/128,NC_USED,g->sum,r->outputs,r->router,NULL,NULL);
    TRY(q36_gpu_rms_norm_weight_rows_tensor(g->sum,g->sum,e->model.map,e->model.size,
                                            a->norm->abs_offset,NC_LATENT,n,NC_EPS));
    return nc_gpu_mm(e,g,a->up,g->sum,g->mid,n);
}
static bool nc_gpu_project(q36_session *s,float *logits) {
    q36_engine *e=s->engine;
    nc_gpu *g=s->runtime;
    MM(e->weights.output,g->x,g->logits);
    s->gpu_top2_valid=false;
    if (g->draft && !s->presence_penalty && logits==s->logits &&
        q36_gpu_top2_tensor(g->sum,g->logits,NC_VOCAB)) {
        TRY(q36_gpu_tensor_read(g->sum,0,s->gpu_top2,2*sizeof(int)));
        TRY((unsigned)s->gpu_top2[0]<NC_VOCAB && (unsigned)s->gpu_top2[1]<NC_VOCAB);
        s->gpu_top2_valid=true;
        s->logits_host_valid=false;
        return true;
    }
    TRY(q36_gpu_tensor_read(g->logits,0,s->logits,NC_VOCAB*4));
    TRY(q36_all_finite(s->logits,NC_VOCAB));
    if (logits!=s->logits) memcpy(logits,s->logits,NC_VOCAB*4);
    s->logits_host_valid=true;
    return true;
}

static bool nc_gpu_final(q36_session *s) {
    q36_engine *e=s->engine;
    nc_gpu *g=s->runtime;
    TRY(nc_gpu_read(e,g,g->x,e->nc->head,e->weights.output_norm,1));
    return q36_dump_activation_gpu(s,Q36_DUMP_OUTPUT_NORM,NC_L-1,g->x);
}

static bool nc_mtp_observe(q36_session *s,const int *tokens,unsigned n,unsigned pos);

static bool nc_embed(const q36_session *s,int token,unsigned pos,float *x) {
    for (size_t k=0;k<s->vision_count;k++) {
        const q36_vision_span *span=s->vision_spans+k;
        if (pos<span->token_start) break;
        unsigned row=pos-span->token_start;
        if (row>=span->embedding.token_count) continue;
        if (!span->embedding.data) return false;
        memcpy(x,span->embedding.data+(size_t)row*NC_D,NC_D*sizeof(float));
        return true;
    }
    return q36_embed_token(s->engine,token,x);
}

static bool nc_gpu_forward(q36_session *s,const int *tokens,unsigned n,unsigned pos,
                           const float *input,float *output,float *logits) {
    q36_engine *e=s->engine;
    nc_gpu *g=s->runtime;
    if (!n || n>g->cap || pos>(unsigned)s->ctx_size || n>(unsigned)s->ctx_size-pos ||
        !nc_grow_kv(g,pos+n,s->ctx_size)) return false;
    g->pending=g->undo=0;
    g->rolling=!g->draft && g->banks==2 && n==1;
    if (g->cache) nc_spare(g,n,pos+n);
    if (g->reset) {
        TRY(nc_gpu_reset(g));
        g->reset=false;
    }
    if (input) {
        TRY(q36_gpu_tensor_write(g->arena,0,input,n*3*NC_D*4));
    } else {
        for (unsigned t=0;t<n;t++) {
            float x[NC_D];
            TRY(nc_embed(s,tokens[t],pos+t,x));
            TRY(q36_gpu_tensor_write(g->row[t].y,0,x,sizeof(x)));
        }
        for (unsigned t=0;t<n;t++)
            OP(NC_EXPAND,3*NC_D/128,0,g->row[t].streams,g->row[t].y,NULL,NULL,NULL);
    }
    nc_cache *p=e->nc->cache;
    uint64_t before[6]={0};
    if (p && p->profile && n>1) {
        before[0]=p->hits; before[1]=p->reuse; before[2]=p->reads;
        before[3]=p->prefetched; before[4]=p->useful; before[5]=p->covered;
    }
    bool predict=p && p->limit && n>=(p->used ? 64 : 8);
    if (p && p->frequency) nc_age(p,n,g->cache!=NULL);
    for (unsigned i=e->layer_start;i<=e->layer_end;i++) {
        const q36_layer_weights *l=&e->weights.layer[i];
        const nc_layer *a=e->nc->layer+i;
        nc_plan d={.il=i,.pos=pos,.n=n};
        if (a->shortcut) {
            TRY(nc_gpu_route(e,g,&d,predict));
            if (!nc_run_layer(s,&d)) {
                if (p) nc_wait_reads(p,false);
                return false;
            }
        } else {
            TRY(nc_mix_rows(s,&d));
            if (!l->ffn_norm) continue;
        }
        unsigned tile=!s->dump_active && q36_gpu_nc_packed() ? NC_ROUTE_TILE : 1;
        for (unsigned t=0;t<n;t+=tile) {
            unsigned rows=n-t<tile ? n-t : tile;
            nc_select_row(g,t);
            if (a->shortcut) TRY(nc_combine(e,g,a,g->row+t,rows));
            OP(a->shortcut ? NC_ADD_WRITE : NC_WRITE,rows*NC_D/128,0,
               g->streams,g->y,W(a->ffn.mix),W(a->ffn.write),g->mid);
            TRY(q36_dump_activation_gpu(s,Q36_DUMP_FFN_OUT,i,g->y));
        }
    }
    if (g->rolling) {
        g->bank^=1;
        g->undo=pos;
    }
    /* The head (including the remote stage's head) reads the last row. */
    nc_select_row(g,n-1);
    if (output) TRY(q36_gpu_tensor_read(g->arena,0,output,3*n*NC_D*4));
    if (p && p->profile && n>1) {
        uint64_t resident=p->hits-before[0],reuse=p->reuse-before[1],reads=p->reads-before[2];
        uint64_t ahead=p->prefetched-before[3],useful=p->useful-before[4],covered=p->covered-before[5];
        uint64_t routes=resident+reuse+reads+useful;
        if (routes) fprintf(stderr,"q36: NemoChonk prefill rows=%u routes=%"PRIu64" resident=%"PRIu64
            " reuse=%"PRIu64" demand=%"PRIu64" predicted=%"PRIu64" useful=%"PRIu64" covered=%"PRIu64
            " hit=%.2f%% precision=%.2f%% load_coverage=%.2f%% route_coverage=%.2f%%\n",
            n,routes,resident,reuse,reads,ahead,useful,covered,100.*(routes-reads)/routes,
            ahead ? 100.*useful/ahead : 0.,reads+useful ? 100.*useful/(reads+useful) : 0.,100.*covered/routes);
    }
    if (p && p->profile && (n>2 || pos/128!=(pos+n)/128))
        nc_profile_weights(e,p,pos+n);
    if (p) q36_gpu_nc_cache_stats(p->used,p->size,p->hits+p->reuse+p->useful,
                                 p->reads,p->reads+p->useful,p->evictions);
    s->logits_host_valid=s->gpu_top2_valid=false;
    if (logits) TRY(nc_gpu_final(s) && nc_gpu_project(s,logits));
    if (g->draft && !output && !g->trial) TRY(nc_mtp_observe(s,tokens,n,pos));
    return !s->dump_active || q36_dump_activations_gpu(s);
}
#undef RMS
#undef OP
#undef MM
#undef W
#undef TRY
#include "q36_nemochonk_mtp.inc"
#endif
