/* The extra layer has no hyper-connections. Its input is the normalized
 * target state at i followed in time by the actual token at i+1. */
static bool nc_head_bind(q36_engine *e,q36_model *model) {
    e->nc=xcalloc(1,sizeof(nc_weights));
    e->prefill_cap_override=NC_TILE;
    e->backend=Q36_BACKEND_VULKAN;
    q36_model *m=&e->model;
    *m=*model;
    config_expect_string("general.architecture",required_string(m,"general.architecture"),"nemochonk");
    if (required_u32(m,"nemochonk.nextn_predict_layers")!=1 ||
        required_u32(m,"nemochonk.block_count")!=NC_L+1) return false;
    q36_layer_weights *l=e->weights.layer;
    l->kind=Q36_LAYER_FULL_ATTN;
    nc_layer *a=e->nc->layer;
    q36_tensor *u=required_tensor(m,"blk.40.ffn_up_exps.weight");
    bool ref=u->type==Q36_TENSOR_MXFP4;
    unsigned w=u->dim[1];
    if (m->n_tensors!=(ref ? 29u : 27u) ||
        (w!=NC_F && (ref || (w!=3584 && w!=2048 && w!=1536 && w!=1280 && w!=1024)))) return false;
    int q=ref ? Q36_TENSOR_BF16 : Q36_TENSOR_Q8_0;
    int big=w==3584 ? Q36_TENSOR_Q4_K : q;
    if (!ref) {
        if (required_u32(m,"quarkstar.mtp.shared_tables")!=1 ||
            required_u32(m,"quarkstar.mtp.shared_feed_forward_length")!=NC_F) return false;
    }
    int bank=ref ? Q36_TENSOR_MXFP4 : Q36_TENSOR_IQ2_XXS;
#define T(k,t,x,y) nc_tensor(m,NC_L,k ".weight",t,x,y,0)
#define V(k,x) T(k,Q36_TENSOR_F32,x,0)
#define B(k,x) nc_tensor(m,NC_L,k ".bias",Q36_TENSOR_F32,x,0,0)
    e->nc->eh=T("nextn.eh_proj",q,2*NC_D,NC_D);
    e->nc->enorm=V("nextn.enorm",NC_D);
    e->nc->hnorm=V("nextn.hnorm",NC_D);
    e->weights.output_norm=V("nextn.shared_head_norm",NC_D);
    l->attn_norm=V("attn_norm",NC_D);
    l->attn_q=T("attn_q",q,NC_D,NC_Q);
    l->attn_k=T("attn_k",q,NC_D,NC_HD);
    l->attn_v=T("attn_v",q,NC_D,NC_HD);
    l->attn_output=T("attn_output",big,NC_Q,NC_D);
    l->indexer_k_proj=T("indexer.attn_k",q,NC_D,NC_ID);
    l->indexer_q_proj=T("indexer.attn_q_b",q,NC_D,NC_IH*NC_ID);
    a->index_proj=T("indexer.proj",Q36_TENSOR_F32,NC_D,NC_IH);
    l->indexer_q_norm=V("indexer.q_norm",NC_D);
    l->indexer_k_norm=V("indexer.k_norm",NC_ID);
    a->index_q_bias=B("indexer.q_norm",NC_D);
    a->index_k_bias=B("indexer.k_norm",NC_ID);
    l->ffn_norm=V("ffn_norm",NC_D);
    a->pre_norm=V("ffn_pre_exp_norm",NC_D);
    a->bias=B("exp_probs_b",NC_E);
    a->down=T("ffn_latent_down",q,NC_D,NC_LATENT);
    a->up=T("ffn_latent_up",q,NC_LATENT,NC_D);
    a->norm=V("ffn_routed_norm",NC_LATENT);
    l->ffn_gate_inp=T("ffn_gate_inp",Q36_TENSOR_F32,NC_D,NC_E);
    l->ffn_up_exps=nc_tensor(m,NC_L,"ffn_up_exps.weight",bank,NC_LATENT,w,NC_E);
    l->ffn_down_exps=nc_tensor(m,NC_L,"ffn_down_exps.weight",bank,w,NC_LATENT,NC_E);
    l->ffn_up_shexp=T("ffn_up_shexp",w==NC_F ? q : Q36_TENSOR_Q4_K,NC_D,NC_F);
    l->ffn_down_shexp=T("ffn_down_shexp",big,NC_F,NC_D);
#undef T
#undef V
#undef B
    return true;
}

static bool nc_stage_tensor(q36_model *m,q36_tensor *t,bool packed) {
    return packed ? q36_gpu_inkling_cache(m->map,m->size,t->abs_offset,t->bytes,t->type,t->dim[0])
                  : q36_gpu_cache_model_range(m->map,m->size,t->abs_offset,t->bytes,NULL);
}

static bool nc_head_stage(q36_engine *e) {
    q36_model *m=&e->model;
    /* Plan the actual upload sizes. A default 512 MiB arena hides most
     * of the memory saved by pruning an already compact draft. */
    q36_tensor *block[29];
    uint64_t sizes[29];
    unsigned count=0;
    for (unsigned i=0;i<m->n_tensors;i++) {
        q36_tensor *t=m->tensors+i;
        if (!nc_head_tensor(t)) continue;
        block[count]=t;
        sizes[count++]=t->bytes;
    }
    if (e->autotomy && !q36_gpu_draft_range(m->map,m->size)) return false;
    if (count!=27 || !q36_gpu_plan_extra_weights(sizes,count)) return false;
    for (unsigned i=0;i<count;i++) {
        q36_tensor *t=block[i];
        bool packed=t!=e->nc->eh && (t->type==Q36_TENSOR_Q8_0 || t->type==Q36_TENSOR_Q4_K);
        if (!nc_stage_tensor(m,t,packed)) return false;
    }
    return q36_gpu_finish_model_cache();
}

static bool nc_head_input(q36_engine *e,q36_session *s,unsigned pos,const float *h,int token,float *x) {
    const unsigned char *p=e->model.map;
    if (!nc_embed(s,token,pos,x)) return false;
    q36_ref_rms_norm(x,x,(const float *)(p+e->nc->enorm->abs_offset),NC_D,NC_EPS);
    q36_ref_rms_norm(x+NC_D,h,(const float *)(p+e->nc->hnorm->abs_offset),NC_D,NC_EPS);
    return true;
}

static bool nc_head_block(q36_engine *e,q36_session *s,nc_gpu *g,unsigned pos,
                          const float *h,int token,bool predict) {
    q36_model *m=&e->model;
    nc_layer *a=e->nc->layer;
    q36_layer_weights *l=e->weights.layer;
    q36_tensor *u=l->ffn_up_exps,*v=l->ffn_down_exps;
    unsigned width=u->dim[1];
    nc_row *r=g->row;
    float x[2*NC_D];
#define DO(f) do { if (!(f)) return false; } while (0)
#define W(t) nc_weight(e,t)
#define RMS(dst,src,t) DO(q36_gpu_rms_norm_weight_rows_tensor(dst,src,m->map,m->size,(t)->abs_offset,NC_D,1,NC_EPS))
#define MM(t,src,dst) DO(nc_gpu_mm(e,g,t,src,dst,1))
#define ADD() DO(q36_gpu_nc_op(NC_ADD,NC_D/128,1,1,1,g->gate,g->y,NULL,NULL,NULL))
    DO(nc_head_input(e,s,pos+1,h,token,x));
    DO(q36_gpu_tensor_write(g->x,0,x,sizeof(x)));
    DO(q36_gpu_tensor_matmul_scaled(m,e->nc->eh,g->x,g->gate,2*NC_D,NC_D,1,1));
    RMS(g->x,g->gate,l->attn_norm);
    if (!predict) return nc_gpu_kv(e,g,0,pos,1);
    DO(nc_gpu_mqa(e,g,0,pos,1));
    RMS(g->shortcut,g->gate,a->pre_norm);
    ADD();
    RMS(g->x,g->gate,l->ffn_norm);
    MM(l->ffn_up_shexp,g->x,g->mid);
    DO(q36_gpu_nc_op(NC_ACT,NC_F/128,1,0,0,g->mid,NULL,NULL,NULL,NULL));
    MM(l->ffn_down_shexp,g->mid,g->y);
    MM(l->ffn_gate_inp,g->shortcut,r->router);
    MM(a->down,g->shortcut,g->latent);
    DO(q36_gpu_nc_op(NC_ROUTE,1,1,0,NC_SCALE,r->router,r->predict,W(a->bias),NULL,NULL));
    if (u->type==Q36_TENSOR_MXFP4) {
        DO(q36_gpu_nc_op(NC_MXFP4,width,NC_USED,NC_LATENT,0,g->scores,g->latent,W(u),r->predict,NULL));
        DO(q36_gpu_nc_op(NC_ACT,NC_USED*width/128,1,0,0,g->scores,NULL,NULL,NULL,NULL));
        DO(q36_gpu_nc_op(NC_MXFP4,NC_LATENT,NC_USED,width,0,r->outputs,g->scores,W(v),r->predict,NULL));
    } else {
        q36_gpu_nc_batch b={.n=NC_USED,.group=1};
        DO(q36_gpu_nc_latent_q8(r->latentq,g->latent,1,NC_LATENT_Q));
        DO(q36_gpu_nc_expert(g->scores,r->latentq,W(u),0,u->type,NC_LATENT,width,r->predict,1,&b));
        DO(q36_gpu_nc_act_q8(g->mid,g->scores,NC_USED*width,NULL));
        DO(q36_gpu_nc_expert(r->outputs,g->mid,W(v),0,v->type,width,NC_LATENT,r->predict,1,&b));
    }
    DO(nc_combine(e,g,a,r,1));
    DO(q36_gpu_nc_op(NC_ADD,NC_D/128,1,1,1,g->y,g->mid,NULL,NULL,NULL));
    ADD();
    RMS(g->x,g->gate,e->weights.output_norm);
    return true;
#undef W
#undef RMS
#undef MM
#undef ADD
#undef DO
}

/* Collapse every target row needed by the shifted draft. Reuse y after
 * the last residual write. The target logits and g->x stay live. */
static bool nc_final_rows(q36_session *s,unsigned n,float *hidden) {
    nc_gpu *g=s->runtime;
    q36_engine *e=s->engine;
    if (!n || n>g->cap) return false;
    for (unsigned i=0;i<n;i+=NC_ROUTE_TILE) {
        unsigned rows=n-i<NC_ROUTE_TILE ? n-i : NC_ROUTE_TILE;
        nc_select_row(g,i);
        if (!nc_gpu_read(e,g,g->y,e->nc->head,e->weights.output_norm,rows)) return false;
    }
    nc_select_row(g,n-1);
    return q36_gpu_tensor_read(g->arena,(uint64_t)g->cap*3*NC_D*4,hidden,(uint64_t)n*NC_D*4);
}

static bool nc_catchup(q36_session *s,const int *tokens,unsigned n,unsigned pos,const float *hidden) {
    nc_gpu *g=s->runtime;
    q36_engine *e=s->engine;
    nc_gpu *d=g->draft;
    q36_engine *head=e->nc_draft;
    if (!n || !tokens || !d || !hidden || g->frontier!=pos) return false;
    /* No draft query or experts are needed for known tokens. Stage a tile
     * in the unused residual rows and keep the decode EH reduction order. */
    for (unsigned j=pos ? 0 : 1;j<n;) {
        unsigned rows=n-j<d->cap ? n-j : d->cap;
        if (rows==1) {
            const float *prev=j ? hidden+(j-1)*NC_D : g->last;
            if (!nc_head_block(head,s,d,pos+j-1,prev,tokens[j],false)) return false;
            break;
        }
        float *x=q36_gpu_tensor_contents(d->arena);
        if (!x) return false;
        for (unsigned t=0;t<rows;t++) {
            const float *prev=j+t ? hidden+(j+t-1)*NC_D : g->last;
            if (!nc_head_input(head,s,pos+j+t,prev,tokens[j+t],x+t*2*NC_D)) return false;
        }
        if (!q36_gpu_tensor_matmul_scaled(&head->model,head->nc->eh,d->arena,
                                         d->row->y,2*NC_D,NC_D,rows,1)) return false;
        if (!q36_gpu_rms_norm_weight_rows_tensor(d->x,d->row->y,head->model.map,head->model.size,
                head->weights.layer->attn_norm->abs_offset,NC_D,rows,NC_EPS) ||
            !nc_gpu_kv(head,d,0,pos+j-1,rows)) return false;
        j+=rows;
    }
    memcpy(g->last,hidden+(n-1)*NC_D,NC_D*4);
    g->frontier+=n;
    return true;
}

static bool nc_mtp_observe(q36_session *s,const int *tokens,unsigned n,unsigned pos) {
    nc_gpu *g=s->runtime;
    float *hidden=xmalloc((size_t)n*NC_D*4);
    bool ok=n==1 && (s->logits_host_valid || s->gpu_top2_valid) ?
        q36_gpu_tensor_read(g->x,0,hidden,NC_D*4) : nc_final_rows(s,n,hidden);
    if (ok) ok=nc_catchup(s,tokens,n,pos,hidden);
    free(hidden);
    return ok;
}

static int nc_propose(q36_session *s,int token,int excluded,float *margin) {
    q36_engine *e=s->engine;
    nc_gpu *g=s->runtime,*d=g->draft;
    if (!g->frontier ||
        !nc_head_block(e->nc_draft,s,d,g->frontier-1,g->last,token,true) ||
        !nc_gpu_mm(e,d,e->weights.output,d->x,d->logits,1)) return -1;
    if (q36_gpu_top2_rows_tensor(d->sum,d->logits,NC_VOCAB,1,excluded)) {
        unsigned ids[2];
        if (!q36_gpu_tensor_read(d->sum,0,ids,sizeof(ids)) ||
            ids[0]>=NC_VOCAB || ids[1]>=NC_VOCAB) return -1;
        if (margin) {
            const float *z=q36_gpu_tensor_contents(d->logits);
            if (!z) return -1;
            *margin=z[ids[0]]-z[ids[1]];
        }
        return ids[0];
    }
    if (!q36_gpu_tensor_read(d->logits,0,s->mtp_logits,NC_VOCAB*4) ||
        !q36_all_finite(s->mtp_logits,NC_VOCAB)) return -1;
    return sample_argmax_margin(s->mtp_logits,NC_VOCAB,excluded,margin);
}

static int nc_target_top(q36_session *s,int *tokens,int n,int excluded) {
    if (!s->presence_penalty) return q36_session_argmax_excluding(s,excluded);
    float *z=session_sampling_logits(s,s->logits,tokens,n);
    return sample_argmax_margin(z,NC_VOCAB,excluded,NULL);
}

/* Both rows share the SSD demand pass. The speculative row writes a
 * disjoint FP8 slot. A mismatch only needs the post-seed recurrent state. */
static int nc_verify_ssd(q36_session *s,int *tokens,int excluded) {
    nc_gpu *g=s->runtime;
    unsigned pos=g->frontier;
    float margin;
    tokens[1]=nc_propose(s,tokens[0],excluded,&margin);
    if (tokens[1]<0) return -1;
    bool verify=margin>=s->engine->mtp_margin;
    if (verify) g->proposed++;
    else g->skipped++;
    g->trial=pos+1;
    bool ok=nc_gpu_forward(s,tokens,verify ? 2 : 1,pos,NULL,NULL,NULL);
    g->trial=0;
    nc_select_row(g,0);
    if (!ok || !nc_gpu_final(s) || !nc_gpu_project(s,s->logits) ||
        !q36_gpu_tensor_read(g->x,0,g->last,NC_D*4)) return -1;
    g->frontier++;
    if (!verify) return 1;
    if (nc_target_top(s,tokens,1,excluded)!=tokens[1]) return 1;
    memcpy(g->last+NC_D,g->last,NC_D*4);
    g->undo=g->frontier;
    g->bank^=1;
    nc_select_row(g,1);
    if (!nc_gpu_final(s) || !nc_gpu_project(s,s->logits) ||
        !nc_mtp_observe(s,tokens+1,1,pos+1)) return -1;
    g->accepted++;
    return 2;
}

typedef struct { int token,excluded,guess; } nc_lookahead;

/* The worker is evaluating the seed. Spend that time on the next prefix.
 * Only committed tokens reach the worker. */
static bool nc_next_prefix(q36_session *s,float *prefix,void *arg) {
    nc_lookahead *a=arg;
    nc_gpu *g=s->runtime;
    a->guess=nc_propose(s,a->token,a->excluded,NULL);
    if (a->guess<0) return false;
    g->trial=g->frontier+1;
    bool ok=nc_gpu_forward(s,&a->guess,1,g->trial,NULL,prefix,NULL);
    g->trial=0;
    return ok;
}

static int nc_verify_dual(q36_session *s,int *tokens,int cap,int eos,int excluded,bool carry,
                          q36_token_boundary_fn boundary,void *ud,char *err,size_t errlen) {
    nc_gpu *g=s->runtime;
    float hidden[NC_D];
    if (g->frontier!=s->slice_pos) return -1;
    if (g->pending && g->pending==(unsigned)tokens[0]+1 && !g->reset) {
        g->pending=g->undo=0;
        g->bank=(g->bank+1)%g->banks;
        g->reused++;
    } else if (!nc_gpu_forward(s,tokens,1,g->frontier,NULL,g->prefix,NULL)) return -1;
    for (int i=0;i<cap;i++) {
        nc_lookahead a={.token=tokens[i],.excluded=excluded};
        bool more=(i+1<cap || carry) && a.token!=eos && !(boundary && boundary(ud,a.token));
        int rc=q36_dist_session_overlap(s->dist,s,a.token,g->frontier,g->prefix,hidden,s->logits,
                                        more ? nc_next_prefix : NULL,&a,err,errlen);
        if (rc<=0) return rc;
        s->slice_pos++;
        if (i) {
            g->undo=g->frontier;
            memcpy(g->last+NC_D,g->last,NC_D*4);
        }
        if (!more)
            return nc_catchup(s,tokens+i,1,g->frontier,hidden) ? i+1 : -1;
        /* Proposing already appended the seed's shifted KV. */
        memcpy(g->last,hidden,sizeof(hidden));
        g->frontier++;
        /* At a block boundary the caller owns the next token choice.
         * Keep the tentative prefix only until the next forward pass. */
        if (i+1==cap) {
            g->pending=a.guess+1;
            return cap;
        }
        g->proposed++;
        if (nc_target_top(s,tokens,i+1,excluded)!=a.guess) return i+1;
        g->bank=(g->bank+1)%g->banks;
        tokens[i+1]=a.guess;
        g->accepted++;
    }
    return -1;
}

/* The draft stores shifted keys. Its next proposal overwrites the
 * discarded row. Only the small normalized seed needs to be saved. */
static bool nc_can_rewind(const q36_session *s,int pos) {
    if (!s->engine->nc_draft || !s->checkpoint_valid || pos<=0 ||
        pos!=s->checkpoint.len-1) return false;
    const nc_gpu *g=s->runtime;
    return g->undo==(unsigned)pos && g->frontier==(unsigned)pos+1 &&
           (!s->dist || q36_dist_state_ready(s->dist));
}

static bool nc_restore_one(q36_session *s,unsigned pos) {
    nc_gpu *g=s->runtime;
    if (!pos || g->undo!=pos || g->banks<2) return false;
    if (g->draft) {
        memcpy(g->last,g->last+NC_D,NC_D*4);
        if (!q36_gpu_tensor_write(g->x,0,g->last,NC_D*4) || !nc_gpu_project(s,s->logits)) return false;
        g->frontier=pos;
    }
    g->bank=(g->bank+g->banks-1)%g->banks;
    g->undo=g->pending=0;
    if (!s->engine->ssd_streaming) s->slice_pos=pos;
    return true;
}

static bool nc_rewind_one(q36_session *s,int pos) {
    if (s->dist ? !q36_dist_session_prompt(s->dist,s,pos,true) : !nc_restore_one(s,pos)) return false;
    s->checkpoint.len=pos;
    return true;
}
