typedef struct {
    q36_full_attn_cache kv[MUSE_LAYERS];
    unsigned cap;
    float *scores;
} muse_state;

static unsigned muse_wht_width(q36_kv_cache_type k, q36_kv_cache_type v) {
    if (k != Q36_KV_CACHE_Q8_0) return 0;
    if (v == Q36_KV_CACHE_Q8_0) return 128;
    if (v == Q36_KV_CACHE_Q4_0) return 64;
    return 0;
}

static void muse_free(muse_state *st) {
    for (int i=0;i<MUSE_LAYERS;i++) {
        free(st->kv[i].k);
        free(st->kv[i].v);
    }
    free(st->scores);
    free(st);
}

static bool muse_reserve(q36_session *s,unsigned need) {
    muse_state *st=s->runtime;
    if (st->cap>=need) return true;
    unsigned cap=st->cap ? 2*st->cap : 64;
    if (cap<need) cap=need;
    if (cap>(unsigned)s->ctx_size) cap=s->ctx_size;
    for (int i=0;i<MUSE_LAYERS;i++) {
        q36_full_attn_cache *c=&st->kv[i];
        unsigned n=muse_sliding(i) && cap>MUSE_WINDOW ? MUSE_WINDOW : cap;
        if (n<=c->cap) continue;
        c->cap=n;
        c->type_k=s->engine->cache_type_k;
        c->type_v=s->engine->cache_type_v;
        c->k_row_bytes=q36_kv_cache_row_bytes(c->type_k,MUSE_K);
        c->v_row_bytes=q36_kv_cache_row_bytes(c->type_v,MUSE_K);
        c->k=xrealloc(c->k,(size_t)n*c->k_row_bytes);
        c->v=xrealloc(c->v,(size_t)n*c->v_row_bytes);
    }
    st->cap=cap;
    st->scores=xrealloc(st->scores,cap*sizeof(float));
    return true;
}

static void muse_heads(float *x,int count,const float *w,const float *rope) {
    for (int h=0;h<count;h++,x+=MUSE_HD) {
        q36_ref_rms_norm(x,x,w,MUSE_HD,MUSE_EPS);
        if (!rope) continue;
        for (int j=0;j<MUSE_HD;j+=2) {
            float a=x[j], b=x[j+1];
            /* Match the fused first product in ggml's interleaved RoPE. */
            x[j]=fmaf(a,rope[j],-b*rope[j+1]);
            x[j+1]=fmaf(a,rope[j+1],b*rope[j]);
        }
    }
}

static void muse_rope(float *rope,unsigned pos) {
    float theta=pos, step=powf(500000,-2.0f/MUSE_HD);
    for (int j=0;j<MUSE_HD;j+=2) {
        rope[j]=cosf(theta);
        rope[j+1]=sinf(theta);
        theta*=step;
    }
}

/* Fixed signs decorrelate the value channels before the Hadamard
 * transform. Apply them last on the inverse, before gating. */
static void muse_flip(float *x, unsigned n) {
    static const uint32_t mask[4]={0xcdac7040u,0xa1e46868u,0x8c96b810u,0x0af9d63bu};
    for (unsigned i=0;i<n;i++)
        if ((mask[i%128/32]>>(i%32))&1) x[i]=-x[i];
}

static bool muse_forward(q36_session *s,int token,unsigned pos,bool logits) {
    q36_engine *e=s->engine;
    muse_state *st=s->runtime;
    float x[MUSE_D], in[MUSE_D], out[MUSE_D], gate[MUSE_F], up[MUSE_F];
    float q[MUSE_Q], k[MUSE_K], v[MUSE_K], att[MUSE_Q], rope[MUSE_HD];
    if (!q36_embed_token(e,token,x)) return false;
    q36_ref_rms_norm(x,x,NULL,MUSE_D,MUSE_EPS);
    muse_rope(rope,pos);
#define W(t) ((const float *)(e->model.map+(t)->abs_offset))
#define MM(t,src,dst) if (!q36_tensor_matvec(e,t,src,dst,NULL,(t)->dim[0],(t)->dim[1])) return false
    for (int i=0;i<MUSE_LAYERS;i++) {
        q36_layer_weights *l=&e->weights.layer[i];
        q36_full_attn_cache *c=&st->kv[i];
        if (!q36_dump_activation_cpu(s,Q36_DUMP_RESIDUAL_PRE,i,x)) return false;
        q36_ref_rms_norm(in,x,W(l->attn_norm),MUSE_D,MUSE_EPS);
        if (!q36_dump_activation_cpu(s,Q36_DUMP_ATTN_NORM,i,in)) return false;
        MM(l->attn_q,in,q);
        MM(l->attn_k,in,k);
        MM(l->attn_v,in,v);
        MM(l->attn_gate,in,gate);
        muse_heads(q,MUSE_H,W(l->attn_q_norm),muse_sliding(i) ? rope : NULL);
        muse_heads(k,MUSE_KH,W(l->attn_k_norm),muse_sliding(i) ? rope : NULL);
        unsigned wht=muse_wht_width(c->type_k,c->type_v);
        if (wht) {
            q36_kv_wht(q,MUSE_Q,wht);
            q36_kv_wht(k,MUSE_K,wht);
            muse_flip(v,MUSE_K);
            q36_kv_wht(v,MUSE_K,wht);
        }
        q36_full_attn_cache_store(c,pos%c->cap,k,v);
        for (int h=0;h<MUSE_H;h++)
            q36_full_attn_head(att+h*MUSE_HD,st->scores,c,q+h*MUSE_HD,wht ? NULL : gate+h*MUSE_HD,h,pos,NULL,NULL);
        if (wht) {
            q36_kv_wht(att,MUSE_Q,wht);
            muse_flip(att,MUSE_Q);
            for (int j=0;j<MUSE_Q;j++) att[j]*=q36_sigmoidf(gate[j]);
        }
        MM(l->attn_output,att,out);
        q36_ref_rms_norm(out,out,W(l->post_attention_norm),MUSE_D,MUSE_POST_EPS);
        q36_directional_steering_project_rows(out,e->directional_steering_dirs,i,1,
                                              s->directional_steering_attn_scale);
        if (!q36_dump_activation_cpu(s,Q36_DUMP_ATTN_OUT,i,out)) return false;
        for (int j=0;j<MUSE_D;j++) x[j]+=out[j];
        if (!q36_dump_activation_cpu(s,Q36_DUMP_RESIDUAL_ATTN,i,x)) return false;
        q36_ref_rms_norm(in,x,W(l->ffn_norm),MUSE_D,MUSE_EPS);
        if (!q36_dump_activation_cpu(s,Q36_DUMP_FFN_NORM,i,in)) return false;
        MM(l->ffn_gate_shexp,in,gate);
        MM(l->ffn_up_shexp,in,up);
        for (int j=0;j<MUSE_F;j++) gate[j]=q36_siluf(gate[j])*up[j];
        MM(l->ffn_down_shexp,gate,out);
        q36_ref_rms_norm(out,out,W(l->post_ffn_norm),MUSE_D,MUSE_POST_EPS);
        q36_directional_steering_project_rows(out,e->directional_steering_dirs,i,1,
                                              s->directional_steering_ffn_scale);
        if (!q36_dump_activation_cpu(s,Q36_DUMP_FFN_OUT,i,out)) return false;
        for (int j=0;j<MUSE_D;j++) x[j]+=out[j];
        if (!q36_dump_activation_cpu(s,Q36_DUMP_RESIDUAL_POST,i,x)) return false;
    }
    if (logits || q36_dump_wants(s,Q36_DUMP_OUTPUT_NORM,MUSE_LAYERS-1)) {
        q36_ref_rms_norm(in,x,W(e->weights.output_norm),MUSE_D,MUSE_EPS);
        if (!q36_dump_activation_cpu(s,Q36_DUMP_OUTPUT_NORM,MUSE_LAYERS-1,in)) return false;
    }
    if (logits) {
        MM(e->weights.output,in,s->logits);
        for (int i=0;i<MUSE_VOCAB;i++)
            s->logits[i]=MUSE_SOFTCAP*tanhf(s->logits[i]*MUSE_LOGIT_SCALE/MUSE_SOFTCAP);
    }
#undef MM
#undef W
    s->logits_host_valid=logits;
    return true;
}
