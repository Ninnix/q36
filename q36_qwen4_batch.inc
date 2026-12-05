/* Layer-major execution shares projections while recurrence and PLE retain
 * token order. The same kernels and buffers also serve single-token decode. */
static bool q36_q4_gpu_ple_batch(q36_q4_gpu *g, const q36_model *m,
    const q36_layer_weights *l, q36_q4_state *st, const int *tokens) {
    unsigned input=g->cache.typed ? Q4_ALPHA : Q4_X;
    if (!q36_q4_gpu_gather(g,m,st,tokens,g->tokens,input)) return false;
    q36_q4_gpu_row(g,0); g->batch=true;
    if (!Q4_MM(l->ple_key,Q4_TMP,input) || !Q4_MM(l->ple_value,Q4_BLOCK,input) ||
        !q36_q4_gpu_norm(g,m,l->ple_norm_key,g->v[Q4_TMP2],g->v[Q4_TMP],Q36_N_EMBD,4,false) ||
        !q36_q4_gpu_norm(g,m,l->ple_norm_query,g->v[Q4_TMP3],g->v[Q4_R],Q36_N_EMBD,4,false) ||
        !Q4_OP(5,Q36_N_EMBD,4,Q4_TMP,Q4_TMP2,Q4_TMP3,Q4_BLOCK,Q4_TMP,Q4_TMP) ||
        !q36_q4_gpu_norm(g,m,l->ple_norm_conv,g->v[Q4_XN],g->v[Q4_TMP],Q36_N_EMBD,4,false) ||
        !q36_q4_gpu_weight(g,m,l->ple_conv)) return false;
    g->batch=false;
    return q36_q4_gpu_op(g,6,4*Q36_N_EMBD,Q36_N_EMBD/64,g->base[Q4_R],g->base[Q4_TMP],
            g->base[Q4_XN],g->ple_hist,g->weight,NULL,g->tokens,0,0,l->ple_conv->type==Q36_TENSOR_F16);
}

static bool q36_q4_gpu_linear_batch(q36_q4_gpu *g, const q36_model *m,
                                    const q36_layer_weights *l, uint32_t il) {
    if (!q36_q4_gpu_linear_project(g,m,l)) return false;
    q36_gpu_tensor *decay=q36_gpu_cached_tensor(m->map,m->size,l->ssm_a->abs_offset,l->ssm_a->bytes);
    q36_gpu_tensor *dt=q36_gpu_cached_tensor(m->map,m->size,l->ssm_dt->abs_offset,l->ssm_dt->bytes);
    if (!decay || !dt || !q36_q4_gpu_op(g,9,Q36_N_SSM_DT_RANK,1,g->v[Q4_GB],g->v[Q4_BETA],g->v[l->ssm_beta->parent ? Q4_BETA : Q4_ALPHA],decay,dt,NULL,0,0,l->ssm_beta->parent ? Q36_N_SSM_DT_RANK : 0,0) ||
        !q36_q4_gpu_weight(g,m,l->ssm_conv1d)) return false;
    const uint32_t conv=Q36_N_SSM_CONV_DIM, repeat=Q36_N_SSM_DT_RANK/16;
    bool fused=g->cache.typed && g->tokens>=3 && q36_gpu_inkling_tiled(0);
    if (fused && !q36_q4_gpu_op(g,7,conv,16+(conv-4096)/256,g->v[Q4_CONV],g->v[Q4_QKV],
            g->weight,g->hist[il],g->v[Q4_Q],g->v[Q4_K],repeat,0,0,65536)) return false;
    g->batch=false;
    if (!q36_q4_gpu_op(g,7,conv,conv/256,g->base[Q4_CONV],g->base[Q4_QKV],
            g->weight,g->hist[il],NULL,NULL,fused ? g->tokens : 0,0,0,fused ? 65537 : g->tokens)) return false;
    q36_q4_gpu_row(g,0); g->batch=true;
    if (!fused && !q36_q4_gpu_op(g,8,128,16,g->v[Q4_Q],g->v[Q4_K],g->v[Q4_CONV],NULL,NULL,NULL,0,0,0,repeat)) return false;
    q36_gpu_tensor *delta[6]={g->state[il],g->base[Q4_Q],g->base[Q4_K],g->base[Q4_CONV],g->base[Q4_GB],g->base[Q4_O]};
    if (!q36_gpu_qwen4_delta(delta,Q36_N_SSM_DT_RANK,g->tokens)) return false;
    q36_q4_gpu_row(g,0); g->batch=true;
    return q36_q4_gpu_weight(g,m,l->ssm_norm) &&
        q36_q4_gpu_op(g,10,128,Q36_N_SSM_DT_RANK,g->v[Q4_TMP],g->v[Q4_O],g->weight,g->v[l->attn_qkv->parent ? Q4_QKV : Q4_Z],NULL,NULL,0,0,l->attn_qkv->parent ? Q36_N_SSM_CONV_DIM : 0,0) &&
        Q4_MM(l->ssm_out,Q4_BLOCK,Q4_TMP);
}

static bool q36_q4_gpu_attention_batch(q36_q4_gpu *g, const q36_model *m,
    const q36_layer_weights *l, uint32_t il, uint32_t pos, bool crop, bool logits) {
    if (!q36_q4_gpu_prepare_input(g)) return false;
    bool prepared=g->input_q8;
    bool projected=(crop || Q4_MM(l->attn_q,Q4_QKV,Q4_X)) && Q4_MM(l->attn_k,Q4_K,Q4_X) &&
        Q4_MM(l->attn_v,Q4_Z,Q4_X) && Q4_MM(l->indexer_k_proj,Q4_TMP2,Q4_X);
    g->input_q8=false;
    if (!projected ||
        !q36_q4_gpu_weight(g,m,l->attn_k_norm) ||
        !q36_q4_gpu_op(g,11,256,2,g->v[Q4_TMP],g->v[Q4_K],g->weight,NULL,NULL,NULL,0,pos,0,1)) return false;
    if (g->cache.typed) {
        if (g->cache.k!=Q36_KV_CACHE_F16 && !q36_q4_gpu_rotate(g,g->v[Q4_TMP],256,Q36_N_HEAD_KV)) return false;
        if (g->cache.v!=Q36_KV_CACHE_F16 && !q36_q4_gpu_rotate(g,g->v[Q4_Z],64,Q36_N_HEAD_KV)) return false;
        if (!q36_gpu_qwen4_kv_store(g->k[il],g->value[il],g->base[Q4_TMP],g->base[Q4_Z],
                pos,g->cap,g->cache.k,g->cache.v,g->tokens,q36_q4_gpu_stride(Q4_TMP)/sizeof(float),
                g->cache.aligned)) return false;
    } else if (!q36_q4_gpu_op(g,25,512,2,g->k[il],g->v[Q4_TMP],NULL,NULL,NULL,NULL,0,pos,g->cap,0) ||
        !q36_q4_gpu_op(g,17,512,2,g->value[il],g->v[Q4_Z],NULL,NULL,NULL,NULL,0,pos,0,0)) return false;
    if (!q36_q4_gpu_index(g,m,l,il,pos,Q4_TMP2)) return false;
    if (crop) {
        g->batch=false;
        if (!logits) return true;
        q36_q4_gpu_row(g,g->tokens-1);
        pos+=g->tokens-1;
        g->input_q8=prepared;
        bool query=Q4_MM(l->attn_q,Q4_QKV,Q4_X);
        g->input_q8=false;
        if (!query) return false;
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
        bool refine=g->batch && g->cache.typed && g->cache_index && g->radix_select &&
            n>=16 && blocks<=g->score_stride/(2*sizeof(float)) &&
            q36_gpu_inkling_tiled(0);
        uint32_t mode=g->cache_index ? (g->cache.typed ? 2 : 1) : 0;
        if (!q36_q4_gpu_op(g,16,128,blocks,g->scores,g->index[il],g->v[Q4_TMP2],g->weight,
                           NULL,NULL,blocks,pos,0,refine ? 3 : mode)) return false;
        if (refine && (
            !q36_q4_gpu_op(g,28,blocks,1,g->v[Q4_SEL],g->scores,NULL,NULL,NULL,NULL,0,pos,0,3) ||
            !q36_q4_gpu_op(g,16,128,blocks,g->scores,g->index[il],g->v[Q4_TMP2],g->weight,
                           g->v[Q4_SEL],NULL,blocks,pos,0,4))) return false;
    }
    if ((blocks<=2048 || (g->cache.typed && g->radix_select)) && (sparse || !g->cache.typed)) {
        uint32_t count=pos+n;
        if (!q36_q4_gpu_op(g,sparse ? 28 : 27,sparse ? blocks : count,sparse ? 1 : (count+255)/256,
            g->v[Q4_SEL],sparse ? g->scores : NULL,NULL,NULL,NULL,NULL,0,pos,0,g->radix_select)) return false;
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
    return q36_q4_gpu_attend(g,il,count,!sparse) &&
           Q4_MM(l->attn_output,Q4_BLOCK,Q4_O);
}

static bool q36_q4_gpu_moe_batch(q36_q4_gpu *g, const q36_model *m,
    const q36_layer_weights *l, q36_session *s, uint32_t il) {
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

static bool q36_q4_gpu_forward_batch(q36_session *s, const int *tokens, uint32_t n,
    uint32_t pos, bool logits, uint32_t first, uint32_t last, const float *input, float *output) {
    q36_q4_state *st=s->runtime;
    q36_q4_gpu *g=st->gpu;
    const q36_model *m=&s->engine->model;
    const q36_weights *w=&s->engine->weights;
    if (!g || !n || n>g->batch_cap || !q36_q4_gpu_rows(g,n)) return false;
    g->tokens=n; g->batch=false; g->input_q8=false;
    q36_q4_gpu_row(g,0);
    if (n==1) return q36_q4_gpu_forward_slice(s,tokens[0],pos,logits,first,last,input,output);
    if (!g->resident || !q36_q4_gpu_reserve(g,st->cap,pos)) return false;
    uint32_t hc=4*Q36_N_EMBD;
    if (input) {
        float *mapped=q36_gpu_tensor_contents_named(g->base[Q4_R],"flash_input_gather");
        if (!mapped) return false;
        for (uint32_t t=0;t<n;t++) memcpy(mapped+(uint64_t)t*16384,input+(uint64_t)t*hc,hc*4);
    } else {
        g->batch=true;
        if (!q36_q4_gpu_embed(g,m,w->token_embd,tokens,n)) return false;
        g->batch=false;
    }
    uint32_t il=first;
    for (; il<=last; il++) {
        const q36_layer_weights *l=w->layer+il;
        /* Following tokens only read this layer's caches. Its final residual
         * is needed once, for the row that supplies the prompt logits. */
        bool attention=q36_layer_is_full_attention(il);
        bool crop=g->cache.typed && attention && il+1==Q36_N_LAYER && !output &&
            !q36_dist_enabled(&s->engine->distributed) && !q36_route_enabled(s) && !s->dump_active;
        if (il==1 && !q36_q4_gpu_ple_batch(g,m,l,st,tokens)) return false;
        q36_q4_gpu_row(g,0); g->batch=true;
        if (!q36_q4_gpu_hc(g,m,l->hc_attn_norm,l->hc_attn_down,l->hc_attn_up,l->hc_attn_inject) ||
            !(attention ? q36_q4_gpu_attention_batch(g,m,l,il,pos,crop,logits) :
              q36_q4_gpu_linear_batch(g,m,l,il))) goto failed_layer;
        if (crop && !logits) break;
        if (!Q4_OP(4,Q36_N_EMBD,Q36_N_EMBD/64,Q4_R,Q4_BLOCK,Q4_INJ,Q4_R,Q4_R,Q4_R) ||
            !q36_q4_gpu_hc(g,m,l->hc_ffn_norm,l->hc_ffn_down,l->hc_ffn_up,l->hc_ffn_inject) ||
            !(crop ? q36_q4_gpu_moe(g,m,l,s,il,true) : q36_q4_gpu_moe_batch(g,m,l,s,il))) goto failed_layer;
        g->batch=false;
    }
    q36_q4_gpu_row(g,n-1);
    if (last+1==Q36_N_LAYER && (logits || q36_dist_enabled(&s->engine->distributed)) &&
        !q36_q4_gpu_hc(g,m,w->output_hc_norm,w->output_hc_down,w->output_hc_up,NULL)) return false;
    if (output) for (uint32_t t=0; t<n; t++)
        if (!q36_gpu_tensor_read(g->row[t][Q4_R],0,output+(uint64_t)t*hc,hc*4)) return false;
    if (logits) return q36_q4_gpu_logits(g,s);
    return q36_gpu_synchronize()!=0;
failed_layer:
    fprintf(stderr,"q36: Qwen4 batched Vulkan failed at layer %u\n",il);
    return false;
}
