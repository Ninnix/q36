/* Layer-major execution shares projections while recurrence and PLE retain
 * token order. The same kernels and buffers also serve single-token decode. */
static bool q36_q4_gpu_ple_batch(q36_q4_gpu *g, const q36_model *m,
    const q36_layer_weights *l, q36_q4_state *st, const int *tokens, bool gathered) {
    unsigned input=g->qwen4 ? Q4_ALPHA : Q4_X;
    q36_gpu_tensor *checkpoint=g->verify.mode==Q4_VERIFY_PAIR ? g->verify.ple_hist : NULL;
    if (!gathered && !q36_q4_gpu_gather(g,m,st,tokens,g->tokens,input)) return false;
    q36_q4_gpu_row(g,0); g->batch=true;
    if (!Q4_MM(l->ple_key,Q4_TMP,input) || !Q4_MM(l->ple_value,Q4_BLOCK,input) ||
        !q36_q4_gpu_norm(g,m,l->ple_norm_key,g->v[Q4_TMP2],g->v[Q4_TMP],Q36_N_EMBD,4,false) ||
        !q36_q4_gpu_norm(g,m,l->ple_norm_query,g->v[Q4_TMP3],g->v[Q4_R],Q36_N_EMBD,4,false) ||
        !Q4_OP(5,Q36_N_EMBD,4,Q4_TMP,Q4_TMP2,Q4_TMP3,Q4_BLOCK,Q4_TMP,Q4_TMP) ||
        !q36_q4_gpu_norm(g,m,l->ple_norm_conv,g->v[Q4_XN],g->v[Q4_TMP],Q36_N_EMBD,4,false) ||
        !q36_q4_gpu_weight(g,m,l->ple_conv)) return false;
    g->batch=false;
    return q36_q4_gpu_op(g,6,4*Q36_N_EMBD,Q36_N_EMBD/64,g->base[Q4_R],g->base[Q4_TMP],
            g->base[Q4_XN],g->ple_hist,g->weight,checkpoint,g->tokens,0,checkpoint!=NULL,l->ple_conv->type==Q36_TENSOR_F16);
}

static bool q36_q4_gpu_linear_batch(q36_q4_gpu *g, const q36_model *m,
                                    const q36_layer_weights *l, uint32_t il) {
    if (!q36_q4_gpu_linear_project(g,m,l)) return false;
    q36_gpu_tensor *decay=q36_gpu_cached_tensor(m->map,m->size,l->ssm_a->abs_offset,l->ssm_a->bytes);
    q36_gpu_tensor *dt=q36_gpu_cached_tensor(m->map,m->size,l->ssm_dt->abs_offset,l->ssm_dt->bytes);
    if (!decay || !dt || !q36_q4_gpu_op(g,9,Q36_N_SSM_DT_RANK,1,g->v[Q4_GB],g->v[Q4_BETA],g->v[l->ssm_beta->parent ? Q4_BETA : Q4_ALPHA],decay,dt,NULL,0,0,l->ssm_beta->parent ? Q36_N_SSM_DT_RANK : 0,0) ||
        !q36_q4_gpu_weight(g,m,l->ssm_conv1d)) return false;
    const uint32_t conv=Q36_N_SSM_CONV_DIM, repeat=Q36_N_SSM_DT_RANK/16;
    bool verify=g->verify.mode==Q4_VERIFY_PAIR;
    bool fused=g->qwen4 && g->tokens>=3 && q36_gpu_inkling_tiled(0);
    if (fused && !q36_q4_gpu_op(g,7,conv,16+(conv-4096)/256,g->v[Q4_CONV],g->v[Q4_QKV],
            g->weight,g->hist[il],g->v[Q4_Q],g->v[Q4_K],repeat,0,0,65536)) return false;
    g->batch=false;
    if (!q36_q4_gpu_op(g,7,conv,conv/256,g->base[Q4_CONV],g->base[Q4_QKV],
            g->weight,g->hist[il],verify ? g->verify.hist[il] : NULL,NULL,
            fused ? g->tokens : 0,0,verify,fused ? 65537 : g->tokens)) return false;
    q36_q4_gpu_row(g,0); g->batch=true;
    if (!fused && !q36_q4_gpu_op(g,8,128,16,g->v[Q4_Q],g->v[Q4_K],g->v[Q4_CONV],NULL,NULL,NULL,0,0,0,repeat)) return false;
    q36_gpu_tensor *delta[6]={g->state[il],g->base[Q4_Q],g->base[Q4_K],g->base[Q4_CONV],g->base[Q4_GB],g->base[Q4_O]};
    if (!(verify ? q36_gpu_qwen4_delta_verify(delta,g->verify.state[il]) :
                   q36_gpu_qwen4_delta(delta,Q36_N_SSM_DT_RANK,g->tokens))) return false;
    q36_q4_gpu_row(g,0); g->batch=true;
    return q36_q4_gpu_weight(g,m,l->ssm_norm) &&
        q36_q4_gpu_op(g,10,128,Q36_N_SSM_DT_RANK,g->v[Q4_TMP],g->v[Q4_O],g->weight,g->v[l->attn_qkv->parent ? Q4_QKV : Q4_Z],NULL,NULL,0,0,l->attn_qkv->parent ? Q36_N_SSM_CONV_DIM : 0,0) &&
        Q4_MM(l->ssm_out,Q4_BLOCK,Q4_TMP);
}

/* Reuse one FP16 tile across attention layers. The cache for later tokens
 * keeps the requested K/V types. */
static bool q36_q4_gpu_prompt_kv(q36_q4_gpu *g) {
    uint64_t bytes=(uint64_t)g->tokens*512*sizeof(uint16_t);
    if (q36_gpu_tensor_bytes(g->prompt_k)<bytes ||
        q36_gpu_tensor_bytes(g->prompt_v)<bytes) {
        q36_gpu_tensor_free(g->prompt_k); q36_gpu_tensor_free(g->prompt_v);
        g->prompt_k=q36_gpu_tensor_alloc_uninitialized(bytes);
        g->prompt_v=q36_gpu_tensor_alloc_uninitialized(bytes);
    }
    return g->prompt_k && g->prompt_v &&
        q36_gpu_qwen4_kv_store(g->prompt_k,g->prompt_v,g->base[Q4_TMP],g->base[Q4_Z],
            0,g->tokens,Q36_KV_CACHE_F16,Q36_KV_CACHE_F16,g->tokens,
            q36_q4_gpu_stride(Q4_TMP)/sizeof(float),false,false);
}

static bool q36_q4_gpu_attention_batch(q36_q4_gpu *g, const q36_model *m,
    const q36_layer_weights *l, uint32_t il, uint32_t pos, bool crop, bool logits) {
    if (!q36_q4_gpu_prepare_input(g)) return false;
    bool prepared=g->input_q8;
    bool projected=(crop || Q4_MM(l->attn_q,Q4_QKV,Q4_X)) && Q4_MM(l->attn_k,Q4_K,Q4_X) &&
        Q4_MM(l->attn_v,Q4_Z,Q4_X) && Q4_MM(l->indexer_k_proj,Q4_TMP2,Q4_X);
    g->input_q8=false;
    projected=projected && q36_q4_gpu_lora(g,l,(crop ? 0 : Q4_LORA_BIT(Q)) | Q4_LORA_BIT(K) | Q4_LORA_BIT(V));
    if (!projected ||
        !q36_q4_gpu_weight(g,m,l->attn_k_norm) ||
        !q36_q4_gpu_op(g,11,256,2,g->v[Q4_TMP],g->v[Q4_K],g->weight,NULL,NULL,NULL,0,pos,0,1)) return false;
    bool prompt_kv=g->prompt_kv && pos==0 && g->tokens<=128 && q36_q4_gpu_prompt_kv(g);
    if (!q36_q4_gpu_store_kv(g,il,pos) ||
        !q36_q4_gpu_index(g,m,l,il,pos,Q4_TMP2)) return false;
    if (g->verify.mode==Q4_VERIFY_PAIR && g->cache_index && pos%4==2) {
        /* The proposal closed this group. Keep the seed's raw key in
         * case the next committed token has to pool the group again. */
        g->batch=false;
        bool ok=q36_q4_gpu_op(g,17,128,1,g->index[il],g->v[Q4_TMP2],NULL,NULL,NULL,NULL,0,pos,pos-2,1);
        g->batch=true;
        if (!ok) return false;
    }
    if (crop) {
        g->batch=false;
        if (!logits) return true;
        q36_q4_gpu_row(g,g->tokens-1);
        pos+=g->tokens-1;
        g->input_q8=prepared;
        bool query=Q4_MM(l->attn_q,Q4_QKV,Q4_X);
        g->input_q8=false;
        if (!query || !q36_q4_gpu_lora(g,l,Q4_LORA_BIT(Q))) return false;
    }
    if (!q36_q4_gpu_weight(g,m,l->attn_q_norm) ||
        !q36_q4_gpu_op(g,11,256,Q36_N_HEAD,g->v[Q4_Q],g->v[Q4_QKV],g->weight,NULL,NULL,NULL,0,pos,0,0)) return false;
    uint32_t n=g->batch ? g->tokens : 1;
    uint32_t blocks=(pos+n)/4;
    bool sparse=blocks>512;
    if (sparse) {
        if (!Q4_MM(l->indexer_q_proj,Q4_TMP,Q4_X) ||
            !q36_q4_gpu_weight(g,m,l->indexer_q_norm) ||
            !q36_q4_gpu_op(g,11,128,4,g->v[Q4_TMP2],g->v[Q4_TMP],g->weight,NULL,NULL,NULL,0,pos,0,1) ||
            !q36_q4_gpu_weight(g,m,l->indexer_k_norm) ||
            !q36_q4_gpu_pool_index(g,il,pos,blocks)) return false;
        /* A bound on score error places the true cutoff within radius of
         * the approximate cutoff. Only rows within twice that distance
         * can cross it, so recompute those rows before selecting. */
        bool refine=g->batch && g->qwen4 && g->cache_index && g->radix_select &&
            n>=16 && blocks<=g->score_stride/(2*sizeof(float)) &&
            q36_gpu_inkling_tiled(0);
        uint32_t mode=g->cache_index ? (g->qwen4 ? 2 : 1) : 0;
        if (!q36_q4_gpu_op(g,16,128,blocks,g->scores,g->index[il],g->v[Q4_TMP2],g->weight,
                           NULL,NULL,blocks,pos,0,refine ? 3 : mode)) return false;
        if (refine && (
            !q36_q4_gpu_op(g,28,blocks,1,g->v[Q4_SEL],g->scores,NULL,NULL,NULL,NULL,0,pos,0,3) ||
            !q36_q4_gpu_op(g,16,128,blocks,g->scores,g->index[il],g->v[Q4_TMP2],g->weight,
                           g->v[Q4_SEL],NULL,blocks,pos,0,4))) return false;
    }
    if (sparse && (blocks<=2048 || (g->qwen4 && g->radix_select))) {
        if (!q36_q4_gpu_op(g,28,blocks,1,g->v[Q4_SEL],g->scores,NULL,NULL,NULL,NULL,0,pos,0,g->radix_select)) return false;
    } else if (blocks>2048) {
        float *score=xmalloc(blocks*sizeof(float));
        bool *taken=xmalloc(blocks*sizeof(bool));
        bool ok=true;
        for (uint32_t t=0;ok && t<n;t++) {
            uint32_t selected[2052], count=0, complete=(pos+t+1)/4;
            memset(taken,0,complete*sizeof(bool));
            ok=q36_gpu_tensor_read(g->scores,(uint64_t)t*g->score_stride,score,complete*sizeof(float));
            if (!ok) break;
            q36_q4_gpu_select_blocks(score,complete,taken);
            for (uint32_t i=0; i<complete; i++) if (taken[i])
                for (uint32_t j=0; j<4; j++) selected[count++]=i*4+j;
            for (uint32_t i=complete*4; i<=pos+t; i++) selected[count++]=i;
            q36_gpu_tensor *out=g->batch ? g->row[t][Q4_SEL] : g->v[Q4_SEL];
            ok=q36_gpu_tensor_write(out,0,selected,count*sizeof(*selected)) &&
               q36_gpu_tensor_write(out,4096u*sizeof(*selected),&count,sizeof(count));
        }
        free(score); free(taken);
        if (!ok) return false;
    }
    uint32_t count=pos+n;
    if (sparse) count=g->batch ? (count>2051 ? 2051 : count) : 2048+count%4;
    bool attended=prompt_kv ?
        q36_q4_gpu_op(g,12,256,Q36_N_HEAD,g->v[Q4_O],g->v[Q4_Q],g->prompt_k,g->prompt_v,
            g->v[Q4_QKV],g->v[Q4_SEL],count,1,g->cap,256|Q36_N_HEAD/Q36_N_HEAD_KV) :
        q36_q4_gpu_attend(g,il,count,!sparse);
    return attended && Q4_MM(l->attn_output,Q4_BLOCK,Q4_O) && q36_q4_gpu_lora(g,l,Q4_LORA_BIT(OUT));
}

static bool q36_q4_gpu_moe_batch(q36_q4_gpu *g, const q36_model *m,
    const q36_layer_weights *l, q36_session *s, uint32_t il) {
    if (!q36_q4_gpu_experts_supported(l)) {
        /* Keep attention and GDN batched when the expert types need individual matvecs. */
        g->batch=false;
        bool ok=true;
        for (uint32_t t=0;ok && t<g->tokens;t++) {
            q36_q4_gpu_row(g,t);
            ok=q36_q4_gpu_moe(g,m,l,s,il,true);
        }
        q36_q4_gpu_row(g,0);
        g->batch=true;
        return ok;
    }
    if (!Q4_MM(l->ffn_gate_inp,Q4_TMP,Q4_X)) return false;
    const char *router=getenv("Q36_VK_FLASH_ROUTER");
    bool gpu_router=!q36_route_enabled(s) && (!router || strcmp(router,"0"));
    if (gpu_router && !q36_q4_gpu_op(g,23,Q36_N_EXPERT,1,g->v[Q4_SEL],g->v[Q4_TMP],NULL,NULL,NULL,NULL,0,0,0,Q36_N_EXPERT_USED)) return false;
    for (uint32_t t=0; !gpu_router && t<g->tokens; t++) {
        float logits[512], weights[10]; uint32_t ids[10], meta[74]={0};
        if (!q36_gpu_tensor_read(g->row[t][Q4_TMP],0,logits,Q36_N_EXPERT*4)) return false;
        q36_q4_gpu_route(logits,ids,weights);
        if (q36_route_enabled(s)) {
            q36_route_observe(s,il,ids,Q36_N_EXPERT_USED);
            q36_route_prefetch(s,il,g->row[t][Q4_X],NULL);
        }
        memcpy(meta,ids,Q36_N_EXPERT_USED*4); memcpy(meta+64,weights,Q36_N_EXPERT_USED*4);
        if (!q36_gpu_tensor_write(g->row[t][Q4_SEL],0,meta,sizeof(meta))) return false;
    }
    g->input_q8=q36_gpu_qwen4_quantize(g->base[Q4_Q],g->base[Q4_X],Q36_N_EMBD,g->tokens);
    return g->input_q8 && q36_q4_gpu_routed(g,m,l) && q36_q4_gpu_shared(g,m,l,true,true);
}

static bool q36_q4_gpu_mtp_prefill(q36_session *s, const int *tokens, uint32_t n, uint32_t pos) {
    q36_q4_gpu *g=((q36_q4_state *)s->runtime)->gpu;
    q36_q4_mtp_gpu *d=g->mtp;
    const q36_model *m=&s->engine->model;
    const q36_q4_mtp_weights *w=s->engine->q4_mtp;
    const q36_layer_weights *l=&w->layer;
    const uint32_t E=Q36_N_EMBD, bytes=E*sizeof(float);
    if (n<3) return q36_q4_gpu_mtp_history(s,tokens,n,pos);
    q36_q4_gpu_row(g,0);
    if (pos && d->cached<pos && !q36_q4_gpu_mtp_row(s,d->hidden,tokens[0],pos-1,false)) return false;
    if (d->cached!=pos) return false;

    /* Target residuals stay live in R. The final trunk layer has finished
     * with BLOCK, so borrow that panel for the predictor's residuals. */
    q36_gpu_tensor *R=g->base[Q4_R], *draft=g->base[Q4_BLOCK];
    g->tokens=n-1;
    g->batch=true;
    bool ok=q36_q4_gpu_norm(g,m,w->hnorm,g->v[Q4_XN],g->v[Q4_R],4*E,1,true);
    g->base[Q4_R]=g->v[Q4_R]=draft;
    ok=ok && q36_q4_gpu_embed(g,m,s->engine->weights.token_embd,tokens+1,n-1) &&
       q36_q4_gpu_norm(g,m,w->enorm,g->v[Q4_X],g->v[Q4_R],E,1,true);
    for (uint32_t i=0; ok && i<4; i++) {
        q36_gpu_tensor *out=q36_gpu_tensor_view(draft,i*bytes,q36_gpu_tensor_bytes(draft)-i*bytes);
        ok=out && q36_q4_gpu_op(g,34,E,E/128,g->v[Q4_CONV],g->v[Q4_X],g->v[Q4_XN],
                                 NULL,NULL,NULL,0,i,0,0) &&
           q36_gpu_cached_matmul(out,g->base[Q4_CONV],m->map,m->size,w->eh->abs_offset,w->eh->bytes,
               0,w->eh->type,2*E,E,w->eh->bytes/E,n-1,65536,NULL,true);
        q36_gpu_tensor_free(out);
    }
    ok=ok && q36_q4_gpu_hc(g,m,l->hc_attn_norm,l->hc_attn_down,l->hc_attn_up,NULL) &&
        q36_q4_gpu_attention_batch(g,m,l,Q36_N_LAYER,pos,true,false);
    g->batch=false;
    g->tokens=n;
    g->base[Q4_R]=R;
    q36_q4_gpu_row(g,n-1);
    if (!ok) return false;
    d->cached+=n-1;
    return q36_gpu_tensor_copy(d->hidden,0,g->v[Q4_R],0,4u*bytes);
}

static bool q36_q4_gpu_forward_batch(q36_session *s, const int *tokens, uint32_t n,
    uint32_t pos, bool logits, uint32_t first, uint32_t last, const float *input, float *output,
    const float *image, const uint32_t *positions) {
    q36_q4_state *st=s->runtime;
    q36_q4_gpu *g=st->gpu;
    const q36_model *m=&s->engine->model;
    const q36_weights *w=&s->engine->weights;
    if (!g || !n || n>g->batch_cap || !q36_q4_gpu_rows(g,n)) return false;
    g->tokens=n; g->batch=false; g->input_q8=false;
    q36_q4_gpu_row(g,0);
    if (n==1) return q36_q4_gpu_forward_slice(s,tokens[0],pos,logits,first,last,input,output,image,positions);
    if (!g->resident || !q36_q4_gpu_reserve(g,st->cap,pos)) return false;
    if (!q36_q4_gpu_positions(s,pos,n,positions)) return false;
    if (g->verify.mode==Q4_VERIFY_PAIR && first<=1 && last>=1) {
        uint32_t rows[16];
        memcpy(g->verify.ple_prev,st->ple_prev,sizeof(st->ple_prev));
        q36_q4_ple_step(tokens[0],g->verify.ple_prev,rows);
    }
    bool gathered=q36_q4_gpu_ple_ahead(s->engine,first,last);
    if (gathered && !q36_q4_gpu_gather(g,m,st,tokens,n,Q4_ALPHA)) return false;
    uint32_t hc=4*Q36_N_EMBD;
    if (input) {
        float *mapped=q36_gpu_tensor_contents_named(g->base[Q4_R],"flash_input_gather");
        if (!mapped) return false;
        for (uint32_t t=0;t<n;t++) memcpy(mapped+(uint64_t)t*16384,input+(uint64_t)t*hc,hc*4);
    } else {
        g->batch=true;
        if (!(image ? q36_q4_gpu_embed_image(g,image,n) :
                      q36_q4_gpu_embed(g,m,w->token_embd,tokens,n))) return false;
        g->batch=false;
    }
    uint32_t il=first;
    for (uint32_t step=first; step<q36_q4_steps(last,g->passes); step++) {
        q36_q4_step q=q36_q4_step_at(step,g->passes);
        il=q.il;
        if (!q36_q4_gpu_loop_step(g,q)) goto failed_layer;
        const q36_layer_weights *l=w->layer+il;
        /* Following tokens only read this layer's caches. Its final residual
         * is needed once, for the row that supplies the prompt logits. */
        bool attention=q36_layer_is_full_attention(il);
        bool crop=g->qwen4 && attention && il+1==Q36_N_LAYER && !output && !g->mtp &&
            !q36_dist_enabled(&s->engine->distributed) && !q36_route_enabled(s) && !s->dump_active;
        if (il==1 && !q36_q4_gpu_ple_batch(g,m,l,st,tokens,gathered)) return false;
        q36_q4_gpu_row(g,0); g->batch=true;
        if (!q36_q4_gpu_layer_input(s,g,il) ||
            !(attention ? q36_q4_gpu_attention_batch(g,m,l,q.slot,pos,crop,logits) :
              q36_q4_gpu_linear_batch(g,m,l,q.slot))) goto failed_layer;
        if (crop && !logits) break;
        if (!q36_q4_gpu_ffn_input(s,g,il) ||
            !(crop ? q36_q4_gpu_moe(g,m,l,s,il,true) : q36_q4_gpu_moe_batch(g,m,l,s,il)) ||
            !q36_q4_gpu_steer(s,g,il,true)) goto failed_layer;
        g->batch=false;
    }
    q36_q4_gpu_row(g,n-1);
    /* The predictor only sees committed target residuals. */
    if (g->verify.mode==Q4_VERIFY_PAIR || g->verify.mode==Q4_VERIFY_LOOKUP) {
        if (!output) return true;
    } else if (last+1==Q36_N_LAYER) {
        if (s->engine->q4_mtp && !s->vision_state && !q36_q4_gpu_mtp_prefill(s,tokens,n,pos)) return false;
        if (q36_dump_wants(s,Q36_DUMP_OUTPUT_NORM,last)) {
            for (uint32_t t=0;t<s->dump_count;t++) {
                q36_q4_gpu_row(g,s->dump_first+t);
                if (!q36_q4_gpu_hc(g,m,w->output_hc_norm,w->output_hc_down,w->output_hc_up,NULL)) return false;
            }
            q36_q4_gpu_row(g,n-1);
            if (!q36_q4_gpu_dump(s,g,last,Q36_DUMP_OUTPUT_NORM,Q4_X)) return false;
        }
        if ((logits || (!output && q36_dist_enabled(&s->engine->distributed))) &&
            !q36_q4_gpu_hc(g,m,w->output_hc_norm,w->output_hc_down,w->output_hc_up,NULL)) return false;
    }
    if (output) {
        const float *mapped=q36_gpu_tensor_contents_named(g->base[Q4_R],"flash_output_gather");
        if (!mapped) return false;
        uint32_t stride=q36_q4_gpu_stride(Q4_R)/sizeof(float);
        for (uint32_t t=0;t<n;t++)
            memcpy(output+(uint64_t)t*hc,mapped+(uint64_t)t*stride,hc*sizeof(float));
    }
    if (logits) return q36_q4_gpu_logits(g,s);
    return q36_gpu_synchronize()!=0;
failed_layer:
    fprintf(stderr,"q36: Qwen4 batched Vulkan failed at layer %u\n",il);
    return false;
}

static bool q36_q4_gpu_verify_buffers(q36_q4_gpu *g,q36_q4_verify_gpu *d) {
    for (uint32_t il=0; il<Q4_SLOTS; il++) if (g->state[il]) {
        if (!d->state[il]) d->state[il]=q36_gpu_tensor_alloc_uninitialized(q36_gpu_tensor_bytes(g->state[il]));
        if (!d->hist[il]) d->hist[il]=q36_gpu_tensor_alloc_uninitialized(q36_gpu_tensor_bytes(g->hist[il]));
        if (!d->state[il] || !d->hist[il]) return false;
    }
    if (g->ple_hist && !d->ple_hist) {
        d->ple_hist=q36_gpu_tensor_alloc_uninitialized(q36_gpu_tensor_bytes(g->ple_hist));
        if (!d->ple_hist) return false;
    }
    return true;
}

static bool q36_q4_gpu_mtp_project(q36_session *s, q36_q4_gpu *g, uint32_t n, int *top, bool normalized) {
    const q36_model *m=&s->engine->model;
    const q36_weights *w=&s->engine->weights;
    const q36_tensor *out=w->output;
    g->batch=false;
    for (uint32_t t=0; !normalized && t<n; t++) {
        q36_q4_gpu_row(g,t);
        if (!q36_q4_gpu_hc(g,m,w->output_hc_norm,w->output_hc_down,w->output_hc_up,NULL)) return false;
    }
    /* Only the pair kernel can project the entire vocabulary at once. */
    uint32_t bytes=Q36_N_VOCAB*sizeof(float), stride=out->bytes/Q36_N_VOCAB;
    uint32_t tile=n==2 ? Q36_N_VOCAB : 16384;
    for (uint32_t i=0;i<Q36_N_VOCAB;i+=tile) {
        uint32_t rows=Q36_N_VOCAB-i;
        if (rows>tile) rows=tile;
        q36_gpu_tensor *dst=n==2 ? g->mtp->logits :
            q36_gpu_tensor_view(g->mtp->logits,i*sizeof(float),(n-1)*bytes+rows*sizeof(float));
        bool ok=dst && q36_gpu_cached_matmul(dst,g->base[Q4_X],m->map,m->size,out->abs_offset,out->bytes,
            (uint64_t)i*stride,out->type,Q36_N_EMBD,rows,stride,n,bytes,NULL,Q36_GPU_MATMUL_QWEN4);
        if (n!=2) q36_gpu_tensor_free(dst);
        if (!ok) return false;
    }
    return q36_q4_gpu_top2(g->v[Q4_GATE],g->mtp->logits,Q36_N_VOCAB,n,-1,top);
}

static bool q36_q4_gpu_mtp_select(q36_session *s,q36_q4_gpu *g,const int *top,uint32_t keep) {
    uint32_t bytes=Q36_N_VOCAB*sizeof(float);
    if (!q36_gpu_tensor_copy(g->base[Q4_LOGITS],0,g->mtp->logits,(keep-1u)*bytes,bytes)) return false;
    memcpy(s->gpu_top2,top+2*(keep-1),sizeof(s->gpu_top2));
    s->gpu_top2_valid=s->gpu_top2[1]>=0;
    s->logits_host_valid=false;
    return true;
}

static void q36_q4_gpu_swap(q36_gpu_tensor **a,q36_gpu_tensor **b) {
    q36_gpu_tensor *tmp=*a; *a=*b; *b=tmp;
}

static void q36_q4_gpu_verify_commit(q36_q4_state *st,uint32_t keep) {
    q36_q4_gpu *g=st->gpu;
    q36_q4_verify_gpu *d=&g->verify;
    /* Each GDN dispatch leaves the seed in place. Adopt the second state
     * only on acceptance. Convolution and PLE save their smaller seed histories. */
    for (uint32_t il=0; il<Q4_SLOTS; il++) if (g->state[il]) {
        q36_gpu_tensor **a=keep==2 ? &g->state[il] : &g->hist[il];
        q36_gpu_tensor **b=keep==2 ? &d->state[il] : &d->hist[il];
        q36_q4_gpu_swap(a,b);
    }
    if (keep==1 && g->ple_hist) {
        q36_q4_gpu_swap(&g->ple_hist,&d->ple_hist);
        memcpy(st->ple_prev,d->ple_prev,sizeof(st->ple_prev));
    }
    d->mode=Q4_VERIFY_OFF;
}

/* A lookup may stop at any row. Reuse the pair verifier's buffers for the
 * pre-block state and replay just the accepted prefix after a rejection.
 * KV and pooled keys append past the frontier. Save only the unfinished
 * group of raw index keys on each stage. */
static bool q36_q4_gpu_lookup_state(q36_q4_state *st, q36_q4_verify_gpu *d, uint32_t pos, bool restore) {
    q36_q4_gpu *g=st->gpu;
    uint32_t tail=g->cache_index ? (pos%4)*128*sizeof(float) : 0;
    if (tail && !d->index) {
        d->index=q36_gpu_tensor_alloc_uninitialized(Q4_SLOTS/4*3*128*sizeof(float));
        if (!d->index) return false;
    }
    for (uint32_t il=0;il<Q4_SLOTS;il++) if (q36_q4_slot_used(g,il)) {
        if (g->state[il]) {
            if (restore) {
                q36_q4_gpu_swap(&g->state[il],&d->state[il]);
                q36_q4_gpu_swap(&g->hist[il],&d->hist[il]);
            } else if (!q36_gpu_tensor_copy(d->state[il],0,g->state[il],0,q36_gpu_tensor_bytes(g->state[il])) ||
                       !q36_gpu_tensor_copy(d->hist[il],0,g->hist[il],0,q36_gpu_tensor_bytes(g->hist[il]))) return false;
        } else if (tail) {
            uint32_t offset=il/4*tail;
            if (!(restore ? q36_gpu_tensor_copy(g->index[il],0,d->index,offset,tail) :
                            q36_gpu_tensor_copy(d->index,offset,g->index[il],0,tail))) return false;
        }
    }
    if (!g->ple_hist) return true;
    if (restore) {
        q36_q4_gpu_swap(&g->ple_hist,&d->ple_hist);
        memcpy(st->ple_prev,d->ple_prev,sizeof(st->ple_prev));
        return true;
    }
    memcpy(d->ple_prev,st->ple_prev,sizeof(st->ple_prev));
    return q36_gpu_tensor_copy(d->ple_hist,0,g->ple_hist,0,q36_gpu_tensor_bytes(g->ple_hist));
}

/* The next request can omit reasoning or normalize a tool call. Keep the
 * prompt separate from the verifier, which can run many times per reply. */
static bool q36_q4_gpu_prompt_state(q36_session *s,uint32_t pos,bool restore) {
    q36_q4_state *st=s->runtime;
    q36_q4_gpu *g=st->gpu;
    if (!restore && !q36_q4_gpu_verify_buffers(g,&g->prompt)) return false;
    if (!q36_q4_gpu_lookup_state(st,&g->prompt,pos,restore)) return false;
    q36_q4_mtp_gpu *d=g->mtp;
    /* With --mtp-worker the coordinator only owns the draft logits. */
    if (!d || !d->hidden || s->vision_state) return true;

    /* The predictor pairs each residual with the following token, so its
     * unfinished index group ends one row before the target's. */
    uint32_t bytes=q36_gpu_tensor_bytes(d->hidden);
    uint32_t tail=g->cache_index ? ((pos-1)%4)*128*sizeof(float) : 0;
    q36_gpu_tensor *index=g->index[Q36_N_LAYER];
    if (restore) {
        d->cached=pos-1;
        d->misses=d->pause=0;
        return q36_gpu_tensor_copy(d->hidden,0,g->prompt_draft,0,bytes) &&
               (!tail || q36_gpu_tensor_copy(index,0,g->prompt_draft,bytes,tail));
    }
    if (!g->prompt_draft) g->prompt_draft=q36_gpu_tensor_alloc_uninitialized(bytes+3*128*sizeof(float));
    return d->cached==pos-1 && g->prompt_draft &&
           q36_gpu_tensor_copy(g->prompt_draft,0,d->hidden,0,bytes) &&
           (!tail || q36_gpu_tensor_copy(g->prompt_draft,bytes,index,0,tail));
}

static bool q36_q4_gpu_verify_begin(q36_q4_state *st,uint32_t n,uint32_t pos,const float *input) {
    q36_q4_gpu *g=st->gpu;
    q36_q4_verify_gpu *d=&g->verify;
    if (n<2 || n>Q36_MTP_VERIFY_MAX || n>g->batch_cap || !q36_q4_gpu_verify_buffers(g,d)) return false;
    d->mode=n==2 ? Q4_VERIFY_PAIR : Q4_VERIFY_LOOKUP;
    if (n==2) return true;
    /* A worker can replay locally without another transfer from the coordinator. */
    if (input) {
        uint32_t bytes=4*Q36_N_EMBD*sizeof(float);
        if (!d->input) d->input=xmalloc(Q36_MTP_VERIFY_MAX*bytes);
        memcpy(d->input,input,n*bytes);
    }
    return q36_q4_gpu_lookup_state(st,d,pos,false);
}

static bool q36_q4_gpu_lookup_replay(q36_session *s,const int *tokens,uint32_t keep,uint32_t pos) {
    q36_q4_state *st=s->runtime;
    q36_q4_gpu *g=st->gpu;
    g->verify.mode=Q4_VERIFY_REPLAY;
    bool ok=q36_q4_gpu_lookup_state(st,&g->verify,pos,true) &&
        q36_q4_gpu_forward_batch(s,tokens,keep,pos,!s->engine->dist,g->first,g->last,
                                 g->verify.input,NULL,NULL,NULL);
    g->verify.mode=Q4_VERIFY_OFF;
    return ok;
}

static int q36_q4_gpu_mtp_verify(q36_session *s, const int *tokens, uint32_t n, uint32_t pos, int eos, int excluded) {
    q36_q4_state *st=s->runtime;
    q36_q4_gpu *g=st->gpu;
    int top[2*Q36_MTP_VERIFY_MAX];
    if (!q36_q4_gpu_verify_begin(st,n,pos,NULL) ||
        !q36_q4_gpu_forward_batch(s,tokens,n,pos,false,0,Q36_N_LAYER-1,NULL,NULL,NULL,NULL) ||
        !q36_q4_gpu_mtp_project(s,g,n,top,false)) return 0;
    uint32_t keep=session_verify_prefix(s,tokens,top,n,eos,excluded,g->mtp->logits,Q36_N_VOCAB);
    if (n==2) q36_q4_gpu_verify_commit(st,keep);
    else if (keep<n) return q36_q4_gpu_lookup_replay(s,tokens,keep,pos) ? keep : 0;
    g->verify.mode=Q4_VERIFY_OFF;
    if (!q36_q4_gpu_mtp_select(s,g,top,keep) || !q36_q4_gpu_mtp_prefill(s,tokens,keep,pos)) return 0;
    return keep;
}
