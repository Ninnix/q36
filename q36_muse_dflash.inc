/* The target supplies token embeddings, its output head, and the inputs
 * to layers 2,14,26,38,50. Only committed features enter the draft cache. */
enum {
    DF_AN, DF_Q, DF_KW, DF_V, DF_QN, DF_KN, DF_O, DF_AC, DF_AB,
    DF_FN, DF_GATE, DF_UP, DF_DOWN, DF_FC, DF_FB, DF_WEIGHTS
};
typedef struct muse_dflash {
    const q36_tensor *layer[DF_L][DF_WEIGHTS];
    const q36_tensor *fc, *enc, *norm, *selector, *prev, *next;
    float selector_weight;
} muse_dflash;

typedef struct muse_draft {
    q36_gpu_tensor *taps,*kv[DF_L],*scores,*dynamic,*gate;
    float mask[MUSE_D];
    int depth, full_blocks;
    bool verify;
} muse_draft;

static const q36_tensor *df_tensor(const q36_model *m,int layer,const char *name,
                                   unsigned x,unsigned y,unsigned z,unsigned type) {
    char key[96];
    if (layer<0) snprintf(key,sizeof(key),"%s.weight",name);
    else snprintf(key,sizeof(key),"blk.%d.%s%s",layer,name,z ? "" : ".weight");
    const q36_tensor *t=model_find_tensor(m,key);
    bool packed=type==Q36_TENSOR_Q1_0 && t && t->type==Q36_TENSOR_Q2_0;
    if (!t || (!packed && t->type!=type) || t->ndim!=(z ? 3u : y ? 2u : 1u) ||
        t->dim[0]!=x || (y && t->dim[1]!=y) || (z && t->dim[2]!=z)) {
        fprintf(stderr,"q36: invalid Muse DFlash2 tensor %s\n",key);
        return NULL;
    }
    return t;
}

static bool muse_dflash_bind(q36_engine *e,const char *path) {
    if (!*path || access(path,R_OK) || !q36_gpu_muse_aligned()) return false;
    q36_model *m=&e->mtp_model;
    model_open(m,path,false);
    uint32_t ff;
    if (!model_get_u32(m,"dflash.feed_forward_length",&ff) || (ff!=MUSE_F && ff!=9728 && ff!=13184)) return false;
    static const struct { const char *key; unsigned value; } dims[]={
        {"dflash.block_count",DF_L},{"dflash.block_size",16},{"dflash.embedding_length",MUSE_D},
        {"dflash.attention.head_count",32},
        {"dflash.attention.head_count_kv",8},{"dflash.attention.key_length",128},
        {"dflash.attention.value_length",128},{"dflash.attention.sliding_window",MUSE_WINDOW},
        {"dflash.conv_group_size",16},{"dflash.conv_kernel_size",2},{"dflash.selector_rank",DF_RANK},
        {"dflash.selector_top_k",DF_TOP},{"tokenizer.ggml.mask_token_id",201818},
        {"dflash.vocab_size",MUSE_VOCAB}
    };
    for (unsigned i=0;i<sizeof(dims)/sizeof(*dims);i++) {
        uint32_t v;
        if (!model_get_u32(m,dims[i].key,&v) || v!=dims[i].value) return false;
    }
    q36_array_ref ids,pattern;
    q36_str arch;
    bool causal;
    float theta,eps;
    const uint32_t taps[]={2,14,26,38,50};
    if (!model_get_string(m,"general.architecture",&arch) || !q36_streq(arch,"dflash") ||
        !model_get_bool(m,"dflash.attention.causal",&causal) || causal ||
        !model_get_f32_compat(m,"dflash.rope.freq_base",&theta) || theta!=500000.f ||
        !model_get_f32_compat(m,"dflash.attention.layer_norm_rms_epsilon",&eps) || eps!=1e-5f ||
        !model_get_array(m,"dflash.target_layers",&ids) || ids.len!=DF_L ||
        (ids.type!=GGUF_VALUE_INT32 && ids.type!=GGUF_VALUE_UINT32) ||
        memcmp(m->map+ids.data_pos,taps,sizeof(taps)) ||
        !model_get_array(m,"dflash.attention.sliding_window_pattern",&pattern) ||
        pattern.type!=GGUF_VALUE_BOOL || pattern.len!=DF_L ||
        memcmp(m->map+pattern.data_pos,"\1\1\1\1\1",DF_L) || m->n_tensors!=81) return false;
    const struct {const char *name; unsigned x,y,z;} spec[DF_WEIGHTS]={
        {"attn_norm",MUSE_D,0,0},{"attn_q",MUSE_D,MUSE_Q,0},{"attn_k",MUSE_D,DF_K,0},
        {"attn_v",MUSE_D,DF_K,0},{"attn_q_norm",128,0,0},{"attn_k_norm",128,0,0},
        {"attn_output",MUSE_Q,MUSE_D,0},{"attn_conv_proj",MUSE_D,DF_CONV,0},
        {"attn_conv_base",MUSE_D,2,2},{"ffn_norm",MUSE_D,0,0},{"ffn_gate",MUSE_D,ff,0},
        {"ffn_up",MUSE_D,ff,0},{"ffn_down",ff,MUSE_D,0},
        {"ffn_conv_proj",MUSE_D,DF_CONV,0},{"ffn_conv_base",MUSE_D,2,2}
    };
    muse_dflash *w=e->dflash=xcalloc(1,sizeof(*w));
    for (int i=0;i<DF_L;i++) for (int j=0;j<DF_WEIGHTS;j++) {
        unsigned type=spec[j].y && !spec[j].z ? Q36_TENSOR_Q1_0 : Q36_TENSOR_F32;
        w->layer[i][j]=df_tensor(m,i,spec[j].name,spec[j].x,spec[j].y,spec[j].z,type);
        if (!w->layer[i][j]) return false;
    }
    w->fc=df_tensor(m,-1,"fc",DF_L*MUSE_D,MUSE_D,0,Q36_TENSOR_Q1_0);
    w->enc=df_tensor(m,-1,"enc.output_norm",MUSE_D,0,0,0);
    w->norm=df_tensor(m,-1,"output_norm",MUSE_D,0,0,0);
    w->selector=df_tensor(m,-1,"selector_hidden",MUSE_D,256,0,0);
    w->prev=df_tensor(m,-1,"selector_predecessor",256,MUSE_VOCAB,0,Q36_TENSOR_Q1_0);
    w->next=df_tensor(m,-1,"selector_successor",256,MUSE_VOCAB,0,Q36_TENSOR_Q1_0);
    if (!w->fc || !w->enc || !w->norm || !w->selector || !w->prev || !w->next) return false;
    /* On short adaptive blocks the Q2-600M transition score often
     * overrules a correct draft logit. Only adjust proposal ranking. */
    w->selector_weight=e->hybrid_kv && e->mtp_margin==0 && ff==13184 &&
        w->prev->type==Q36_TENSOR_Q2_0 && w->next->type==Q36_TENSOR_Q2_0 ? .25f : 1.f;
    /* The selector reads only the 16 candidate rows from the mapping. */
    uint64_t sizes[81];
    unsigned count=0;
    for (unsigned i=0;i<m->n_tensors;i++) {
        const q36_tensor *t=&m->tensors[i];
        if (t!=w->prev && t!=w->next) sizes[count++]=t->bytes;
    }
    if (e->autotomy && !q36_gpu_draft_range(m->map,m->size)) return false;
    if (!q36_gpu_plan_extra_weights(sizes,count)) return false;
    for (unsigned i=0;i<m->n_tensors;i++) {
        const q36_tensor *t=&m->tensors[i];
        if (t!=w->prev && t!=w->next &&
            !q36_gpu_cache_model_range(m->map,m->size,t->abs_offset,t->bytes,NULL)) return false;
    }
    if (!q36_gpu_finish_model_cache()) return false;
    q36_model_drop_pages(m);
    return true;
}

static void df_free(muse_draft *d) {
    if (!d) return;
    for (unsigned i=0;i<DF_L;i++) q36_gpu_tensor_free(d->kv[i]);
    q36_gpu_tensor_free(d->taps);
    q36_gpu_tensor_free(d->scores);
    q36_gpu_tensor_free(d->dynamic);
    q36_gpu_tensor_free(d->gate);
    free(d);
}

static muse_draft *df_create(const q36_engine *e,unsigned batch,unsigned width) {
    muse_draft *d=xcalloc(1,sizeof(*d));
    if (!q36_embed_token(e,201818,d->mask)) goto fail;
    /* Keep the same rewind range as the target, plus unverified proposals. */
    for (unsigned i=0;i<DF_L;i++)
        if (!(d->kv[i]=q36_gpu_tensor_alloc_uninitialized(4*(DF_RING+batch-1)*DF_K))) goto fail;
    d->taps=q36_gpu_tensor_alloc_uninitialized(4*batch*DF_L*MUSE_D);
    d->scores=q36_gpu_tensor_alloc_uninitialized(4*width*DF_SCORE);
    d->dynamic=q36_gpu_tensor_alloc_uninitialized(4*width*DF_CONV);
    d->gate=q36_gpu_tensor_alloc_uninitialized(4*width*DF_RANK);
    if (d->taps && d->scores && d->dynamic && d->gate) return d;
fail:
    df_free(d);
    return NULL;
}

static q36_gpu_tensor *df_weight(const q36_model *m,const q36_tensor *t) {
    return q36_gpu_cached_tensor(m->map,m->size,t->abs_offset,t->bytes);
}

static bool df_mm(const q36_model *m,const q36_tensor *w,q36_gpu_tensor *out,
                  q36_gpu_tensor *x,unsigned n) {
    q36_gpu_tensor *weight=df_weight(m,w);
    uint32_t p[]={6,w->dim[1],w->dim[0],0,0,0,n,w->type};
    return weight && q36_gpu_dflash_op(out,x,weight,NULL,p,w->dim[1]/4,1,(n+3)/4);
}

static bool df_norm(const q36_model *m,const q36_tensor *w,q36_gpu_tensor *out,
                    q36_gpu_tensor *x,unsigned n) {
    return q36_gpu_rms_norm_weight_rows_tensor(out,x,m->map,m->size,w->abs_offset,MUSE_D,n,1e-5f);
}

static bool df_store(const q36_model *m,muse_gpu *g,const q36_tensor **l,
                     q36_gpu_tensor *x,unsigned layer,unsigned pos,unsigned n) {
    q36_gpu_tensor *norm=df_weight(m,l[DF_KN]);
    uint32_t p[]={2,8,0,pos,g->ring+DF_MAX,0,n,0};
    return norm && df_mm(m,l[DF_KW],g->gate,x,n) && df_mm(m,l[DF_V],g->up,x,n) &&
        q36_gpu_dflash_op(g->draft->kv[layer],g->gate,norm,g->up,p,8,1,n);
}

static bool df_inject(q36_session *s,unsigned pos,unsigned n) {
    muse_gpu *g=s->runtime;
    muse_dflash *w=s->engine->dflash;
    const q36_model *m=&s->engine->mtp_model;
    if (!df_mm(m,w->fc,g->tmp,g->draft->taps,n) || !df_norm(m,w->enc,g->norm,g->tmp,n)) return false;
    for (unsigned i=0;i<DF_L;i++)
        if (!df_store(m,g,w->layer[i],g->norm,i,pos,n)) return false;
    return true;
}

static bool df_conv(const q36_model *m,muse_gpu *g,const q36_tensor *base,unsigned side,unsigned n) {
    q36_gpu_tensor *w=df_weight(m,base);
    uint32_t p[]={5,0,0,side,0,0,n,0};
    return w && q36_gpu_dflash_op(g->tmp,g->norm,w,g->draft->dynamic,p,MUSE_D/64,1,n);
}

static void df_row(const q36_model *m,const q36_tensor *w,int id,float row[256]) {
    if (w->type==Q36_TENSOR_Q2_0) {
        q36_tensor_row_to_float(m,w,id,row,256);
        return;
    }
    const uint8_t *p=m->map+w->abs_offset+id*36;
    for (int i=0;i<2;i++,p+=18) {
        float d=q36_f16_to_f32(p[0]|(p[1]<<8));
        for (int j=0;j<128;j++) row[128*i+j]=(p[2+j/8]>>(j%8))&1 ? d : -d;
    }
}

/* Only one path through the 16 by 16 lattice is needed for greedy drafting. */
static int df_select(const q36_engine *e,int prev,int excluded,const float *logits,
                     const float *gate,float *margin) {
    int ids[DF_TOP]={0};
    float scores[DF_TOP],a[256],b[256];
    for (int i=0;i<DF_TOP;i++) scores[i]=-INFINITY;
    for (int i=0;i<MUSE_VOCAB;i++) {
        float v=logits[i];
        if (v<=scores[DF_TOP-1] || i==excluded || !isfinite(v)) continue;
        int j=DF_TOP-1;
        while (j && v>scores[j-1]) {
            scores[j]=scores[j-1];
            ids[j]=ids[j-1];
            j--;
        }
        scores[j]=v;
        ids[j]=i;
    }
    const q36_model *m=&e->mtp_model;
    df_row(m,e->dflash->prev,prev,a);
    for (int j=0;j<256;j++) a[j]*=gate[j];
    float best=-INFINITY,second=-INFINITY;
    int top=-1;
    for (int i=0;i<DF_TOP;i++) {
        if (!isfinite(scores[i])) break;
        df_row(m,e->dflash->next,ids[i],b);
        float dot=0;
        for (int j=0;j<256;j++) dot+=a[j]*b[j];
        float v=scores[i]+e->dflash->selector_weight*dot;
        if (v>best) { second=best; best=v; top=ids[i]; }
        else if (v>second) second=v;
    }
    *margin=best-second;
    return top;
}

static bool df_propose(q36_session *s,int *ids,unsigned n,int excluded,float *margins) {
    muse_gpu *g=s->runtime;
    muse_draft *d=g->draft;
    q36_engine *e=s->engine;
    const q36_model *m=&e->mtp_model;
    muse_dflash *w=e->dflash;
    unsigned pos=s->checkpoint.len;
    unsigned tiles=((pos<MUSE_WINDOW ? pos : MUSE_WINDOW)+n+63)/64;
    float *x=q36_gpu_tensor_contents(g->x);
    if (!x || !q36_embed_token(e,ids[0],x)) return false;
    for (unsigned j=1;j<n;j++) memcpy(x+j*MUSE_D,d->mask,sizeof(d->mask));
    for (unsigned i=0;i<DF_L;i++) {
        const q36_tensor **l=w->layer[i];
        q36_gpu_tensor *qn=df_weight(m,l[DF_QN]);
        uint32_t rotate[]={1,32,0,pos,0,0,n,0};
        uint32_t attn[]={3,0,tiles,pos,g->ring+DF_MAX,MUSE_WINDOW,n,0};
        uint32_t combine[]={4,0,tiles,pos,0,0,n,0};
        if (!qn || !df_norm(m,l[DF_AN],g->norm,g->x,n) ||
            !df_mm(m,l[DF_AC],d->dynamic,g->norm,n) || !df_conv(m,g,l[DF_AB],0,n) ||
            !df_mm(m,l[DF_Q],g->q,g->tmp,n) || !df_store(m,g,l,g->tmp,i,pos,n) ||
            !q36_gpu_dflash_op(g->norm,g->q,qn,NULL,rotate,32,1,n) ||
            !q36_gpu_dflash_op(d->scores,g->norm,d->kv[i],NULL,attn,tiles,32,n) ||
            !q36_gpu_dflash_op(g->tmp,d->scores,NULL,NULL,combine,1,32,n) ||
            !df_mm(m,l[DF_O],g->norm,g->tmp,n) || !df_conv(m,g,l[DF_AB],1,n) ||
            !q36_gpu_add_tensor(g->x,g->x,g->tmp,n*MUSE_D) ||
            !df_norm(m,l[DF_FN],g->norm,g->x,n) ||
            !df_mm(m,l[DF_FC],d->dynamic,g->norm,n) || !df_conv(m,g,l[DF_FB],0,n) ||
            !df_mm(m,l[DF_GATE],g->gate,g->tmp,n) || !df_mm(m,l[DF_UP],g->up,g->tmp,n) ||
            !q36_gpu_swiglu_tensor(g->mid,g->gate,g->up,n*l[DF_UP]->dim[1],0,1)) return false;
#ifdef Q36_DFLASH_CALIBRATE
        if (!df_measure(g->mid,n,i)) return false;
#endif
        if (!df_mm(m,l[DF_DOWN],g->norm,g->mid,n) || !df_conv(m,g,l[DF_FB],1,n) ||
            !q36_gpu_add_tensor(g->x,g->x,g->tmp,n*MUSE_D)) return false;
    }
    if (!df_norm(m,w->norm,g->norm,g->x,n)) return false;
    /* Row zero is the known anchor. Project only the mask rows. */
    q36_gpu_tensor *tail=q36_gpu_tensor_view(g->norm,MUSE_D*4,(n-1)*MUSE_D*4);
    q36_gpu_tensor *selector=df_weight(m,w->selector);
    bool ok=tail && selector && q36_gpu_dflash_op(d->gate,tail,selector,NULL,
        (uint32_t[8]){7},256,1,n-1) &&
        q36_gpu_tensor_matmul_scaled(&e->model,e->weights.output,tail,g->logits,MUSE_D,MUSE_VOCAB,n-1,1);
    q36_gpu_tensor_free(tail);
    if (!ok) return false;
    const float *logits=q36_gpu_tensor_contents(g->logits), *gate=q36_gpu_tensor_contents(d->gate);
    if (!logits || !gate) return false;
    for (unsigned j=1;j<n;j++) {
        ids[j]=df_select(e,ids[j-1],excluded,logits+(j-1)*MUSE_VOCAB,gate+(j-1)*256,&margins[j]);
        if (ids[j]<0) return false;
    }
    return true;
}
