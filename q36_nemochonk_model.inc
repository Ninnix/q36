typedef struct {
    q36_tensor *read, *mix, *write;
} nc_hc;

typedef struct {
    nc_hc attn, ffn;
    q36_tensor *shortcut, *pre_norm, *bias, *down, *up, *norm;
    q36_tensor *index_proj, *index_q_bias, *index_k_bias;
} nc_layer;

typedef struct nc_weights {
    struct nc_cache *cache;
    uint64_t key;
    bool auto_batch;
    q36_tensor *eh,*enorm,*hnorm;
    const float *router_bias[NC_L];
    q36_tensor *head;
    nc_layer layer[NC_L];
} nc_weights;

static void nc_config(const q36_model *m) {
    g_q36_shape=(q36_shape){
        .name="NemoChonk Nano 95B-A7B Preview", .arch="nemochonk", .variant=Q36_VARIANT_NEMOCHONK,
        .n_layer=NC_L, .n_vocab=NC_VOCAB, .n_embd=NC_D, .n_tensor=1048,
        .n_head=NC_H, .n_head_kv=1, .n_head_dim=NC_HD, .n_value_dim=NC_HD,
        .n_expert=NC_E, .n_expert_used=NC_USED, .n_ff_exp=NC_F, .n_ff_shared=NC_F,
        .n_ssm_conv=4, .n_ssm_state=NC_K, .n_ssm_group=NC_G, .n_ssm_dt_rank=NC_G,
        .n_ssm_inner=NC_INNER
    };
    if (m->n_tensors!=g_q36_shape.n_tensor) q36_die("unexpected NemoChonk tensor count");
#define DIM(k,n) config_expect_u32("nemochonk." k,required_u32(m,"nemochonk." k),n)
#define PARAM(k,v) config_expect_f32("nemochonk." k,required_f32(m,"nemochonk." k),v)
    DIM("block_count",NC_L);
    DIM("embedding_length",NC_D);
    DIM("vocab_size",NC_VOCAB);
    DIM("hyper_connection.count",3);
    DIM("attention.head_count",NC_H);
    DIM("attention.key_length",NC_HD);
    DIM("attention.value_length",NC_HD);
    DIM("attention.indexer.head_count",NC_IH);
    DIM("attention.indexer.key_length",NC_ID);
    DIM("attention.indexer.top_k",NC_TOP);
    DIM("ssm.conv_kernel",4);
    DIM("ssm.group_count",NC_G);
    DIM("ssm.state_size",NC_K);
    DIM("ssm.time_step_rank",NC_G);
    DIM("ssm.inner_size",NC_INNER);
    DIM("expert_count",NC_E);
    DIM("expert_used_count",NC_USED);
    DIM("expert_shared_count",1);
    DIM("expert_gating_func",2);
    DIM("moe_latent_size",NC_LATENT);
    PARAM("attention.layer_norm_rms_epsilon",NC_EPS);
    PARAM("attention.layer_norm_epsilon",NC_INDEX_EPS);
    PARAM("expert_weights_scale",NC_SCALE);
#undef DIM
#undef PARAM
    bool norm;
    if (!model_get_bool(m,"nemochonk.expert_weights_norm",&norm) || !norm)
        q36_die("NemoChonk requires normalized expert weights");
    config_expect_string("nemochonk.router_bias_space",required_string(m,"nemochonk.router_bias_space"),"score");
    config_expect_string("tokenizer.ggml.model",required_string(m,"tokenizer.ggml.model"),"gpt2");
    config_expect_string("tokenizer.ggml.pre",required_string(m,"tokenizer.ggml.pre"),"tekken-num3");
}

static q36_tensor *nc_tensor(q36_model *m,int i,const char *name,int type,
                             unsigned x,unsigned y,unsigned z) {
    char key[96];
    if (i<0) snprintf(key,sizeof(key),"%s",name);
    else snprintf(key,sizeof(key),"blk.%d.%s",i,name);
    q36_tensor *t=required_tensor(m,key);
    unsigned k=t->type;
    /* Unsloth pads vectors and matrices to four dimensions. Bind their
     * logical ranks before passing them to the shared matvec paths. */
    while (t->ndim>1 && t->dim[t->ndim-1]==1) t->ndim--;
    bool valid=k==(unsigned)type;
    if (type<0) {
        if (z) valid=k==Q36_TENSOR_IQ2_XXS || k==Q36_TENSOR_IQ2_XS ||
                     k==Q36_TENSOR_IQ2_S || k==Q36_TENSOR_IQ1_S;
        else valid=k==Q36_TENSOR_Q4_K || k==Q36_TENSOR_IQ4_XS;
    }
    if (!valid || t->ndim!=(z ? 3u : y ? 2u : 1u) ||
        t->dim[0]!=x || (y && t->dim[1]!=y) || (z && t->dim[2]!=z)) {
        fprintf(stderr,"q36: invalid NemoChonk tensor %s\n",key);
        exit(1);
    }
    return t;
}

static q36_cursor nc_pattern(q36_model *m,const char *key) {
    q36_array_ref a;
    if (!model_get_array(m,key,&a) || a.len!=NC_L ||
        (a.type!=GGUF_VALUE_UINT32 && a.type!=GGUF_VALUE_INT32))
        q36_die("invalid NemoChonk layer metadata");
    return cursor_at(m,a.data_pos);
}

static void nc_bind(q36_engine *e) {
    q36_model *m=&e->model;
    q36_cursor kv=nc_pattern(m,"nemochonk.attention.head_count_kv");
    q36_cursor ff=nc_pattern(m,"nemochonk.feed_forward_length");
    q36_cursor exp=nc_pattern(m,"nemochonk.expert_feed_forward_length");
    int i=-1, sparse=0, dense=0, moe=0;
    e->nc=xcalloc(1,sizeof(nc_weights));
#define T(name,type,x,y) nc_tensor(m,i,name ".weight",type,x,y,0)
#define W(name,x) T(name,Q36_TENSOR_F32,x,0)
#define B(name,x) nc_tensor(m,i,name ".bias",Q36_TENSOR_F32,x,0,0)
#define HC(k) (nc_hc){W(k "_read",3),T(k "_mix",Q36_TENSOR_F32,3,3),W(k "_write",3)}
    e->weights.token_embd=T("token_embd",Q36_TENSOR_Q4_K,NC_D,NC_VOCAB);
    e->weights.output=T("output",Q36_TENSOR_Q5_K,NC_D,NC_VOCAB);
    e->weights.output_norm=W("output_norm",NC_D);
    e->nc->head=W("hc_head_read",3);
    for (i=0;i<NC_L;i++) {
        q36_layer_weights *l=&e->weights.layer[i];
        nc_layer *a=&e->nc->layer[i];
        uint32_t h,f,r;
        if (!cursor_u32(&kv,&h) || !cursor_u32(&ff,&f) || !cursor_u32(&exp,&r) ||
            h>1 || (f && f!=NC_DENSE) || (r && r!=NC_F) || (f && r))
            q36_die("unsupported NemoChonk layer pattern");
        l->kind=h ? Q36_LAYER_FULL_ATTN : Q36_LAYER_RECURRENT;
        a->attn=HC("hc_attn");
        l->attn_norm=W("attn_norm",NC_D);
        if (h) {
            sparse++;
            l->attn_q=T("attn_q",Q36_TENSOR_Q5_K,NC_D,NC_Q);
            l->attn_k=T("attn_k",Q36_TENSOR_Q8_0,NC_D,NC_HD);
            l->attn_v=T("attn_v",Q36_TENSOR_Q8_0,NC_D,NC_HD);
            l->attn_output=T("attn_output",Q36_TENSOR_Q5_K,NC_Q,NC_D);
            l->indexer_k_proj=T("indexer.attn_k",Q36_TENSOR_Q8_0,NC_D,NC_ID);
            l->indexer_q_proj=T("indexer.attn_q_b",Q36_TENSOR_Q6_K,NC_D,NC_IH*NC_ID);
            a->index_proj=T("indexer.proj",Q36_TENSOR_F32,NC_D,NC_IH);
            l->indexer_q_norm=W("indexer.q_norm",NC_D);
            l->indexer_k_norm=W("indexer.k_norm",NC_ID);
            a->index_q_bias=B("indexer.q_norm",NC_D);
            a->index_k_bias=B("indexer.k_norm",NC_ID);
        } else {
            l->attn_q=T("attn_q",Q36_TENSOR_Q5_K,NC_D,NC_G*NC_K);
            l->attn_k=T("attn_k",Q36_TENSOR_Q4_K,NC_D,3*NC_G*NC_K);
            l->attn_v=T("attn_v",Q36_TENSOR_Q5_K,NC_D,3*NC_INNER);
            l->attn_gate=T("attn_gate",Q36_TENSOR_Q6_K,NC_D,NC_INNER);
            l->attn_output=T("attn_output",i==NC_L-1 ? Q36_TENSOR_Q5_K : Q36_TENSOR_Q6_K,NC_INNER,NC_D);
            l->ssm_conv1d=T("ssm_conv1d",Q36_TENSOR_F32,4,NC_CONV);
            l->ssm_alpha=T("ssm_alpha",Q36_TENSOR_Q8_0,NC_D,NC_G);
            l->ssm_beta=T("ssm_beta",Q36_TENSOR_Q8_0,NC_D,3*NC_G);
            l->ssm_a=W("ssm_a",NC_G);
            l->ssm_dt=B("ssm_dt",NC_G);
            l->ssm_norm=W("ssm_norm",NC_INNER);
        }
        if (!f && !r) continue;
        a->ffn=HC("hc_ffn");
        l->ffn_norm=W("ffn_norm",NC_D);
        if (f) {
            dense++;
            l->ffn_up_shexp=T("ffn_up",-1,NC_D,f);
            l->ffn_down_shexp=T("ffn_down",-1,f,NC_D);
        } else {
            moe++;
            a->shortcut=W("hc_moe_read",3);
            a->pre_norm=W("ffn_pre_exp_norm",NC_D);
            a->bias=B("exp_probs_b",NC_E);
            a->down=T("ffn_latent_down",Q36_TENSOR_Q8_0,NC_D,NC_LATENT);
            a->up=T("ffn_latent_up",Q36_TENSOR_Q8_0,NC_LATENT,NC_D);
            a->norm=W("ffn_routed_norm",NC_LATENT);
            l->ffn_gate_inp=T("ffn_gate_inp",Q36_TENSOR_F32,NC_D,NC_E);
            l->ffn_up_exps=nc_tensor(m,i,"ffn_up_exps.weight",-1,NC_LATENT,r,NC_E);
            l->ffn_down_exps=nc_tensor(m,i,"ffn_down_exps.weight",-1,r,NC_LATENT,NC_E);
            l->ffn_up_shexp=T("ffn_up_shexp",Q36_TENSOR_Q5_K,NC_D,r);
            l->ffn_down_shexp=T("ffn_down_shexp",Q36_TENSOR_Q5_K,r,NC_D);
        }
    }
#undef HC
#undef B
#undef W
#undef T
    if (sparse!=NC_SPARSE || dense!=4 || moe!=28) q36_die("unexpected NemoChonk layer counts");
}
