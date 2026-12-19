static bool muse_sliding(unsigned layer) {
    return layer%4 != 3;
}

static void muse_config(const q36_model *m) {
    g_q36_shape = (q36_shape){
        .name="Muse Glimmer 1.5 30B", .arch="muse-glimmer", .variant=Q36_VARIANT_MUSE,
        .n_layer=MUSE_LAYERS, .n_vocab=MUSE_VOCAB, .n_embd=MUSE_D, .n_head=MUSE_H,
        .n_head_kv=MUSE_KH, .n_head_dim=MUSE_HD, .n_value_dim=MUSE_HD, .n_rot=MUSE_HD,
        .n_ff_shared=MUSE_F, .full_attention_interval=4, .dense=true
    };
#define DIM(k,n) config_expect_u32("muse-glimmer." k,required_u32(m,"muse-glimmer." k),n)
#define PARAM(k,v) config_expect_f32("muse-glimmer." k,required_f32(m,"muse-glimmer." k),v)
    DIM("block_count",MUSE_LAYERS);
    DIM("embedding_length",MUSE_D);
    DIM("feed_forward_length",MUSE_F);
    DIM("attention.head_count",MUSE_H);
    DIM("attention.head_count_kv",MUSE_KH);
    DIM("attention.key_length",MUSE_HD);
    DIM("attention.value_length",MUSE_HD);
    DIM("attention.sliding_window",MUSE_WINDOW);
    PARAM("attention.layer_norm_rms_epsilon",MUSE_EPS);
    PARAM("rope.freq_base",500000);
    PARAM("logit_scale",MUSE_LOGIT_SCALE);
    PARAM("final_logit_softcapping",MUSE_SOFTCAP);
#undef DIM
#undef PARAM
    q36_array_ref a;
    if (!model_get_array(m,"muse-glimmer.attention.sliding_window_pattern",&a) ||
        a.type != GGUF_VALUE_BOOL || a.len != MUSE_LAYERS) q36_die("invalid Muse attention pattern");
    for (unsigned i=0;i<MUSE_LAYERS;i++)
        if (m->map[a.data_pos+i] != muse_sliding(i)) q36_die("unsupported Muse attention pattern");
    config_expect_string("tokenizer.ggml.model",required_string(m,"tokenizer.ggml.model"),"gpt2");
    config_expect_string("tokenizer.ggml.pre",required_string(m,"tokenizer.ggml.pre"),"inkling2");
}

static q36_tensor *muse_tensor(q36_model *m,int il,const char *name,unsigned x,unsigned y) {
    char key[96];
    if (il<0) snprintf(key,sizeof(key),"%s.weight",name);
    else snprintf(key,sizeof(key),"blk.%d.%s.weight",il,name);
    q36_tensor *t=required_tensor(m,key);
    /* Unsloth stores even rank-one weights with four dimensions. */
    while (t->ndim>1 && t->dim[t->ndim-1]==1) t->ndim--;
    bool matrix=t->type==Q36_TENSOR_Q4_K || t->type==Q36_TENSOR_Q5_K ||
                t->type==Q36_TENSOR_IQ3_S || t->type==Q36_TENSOR_IQ2_S ||
                t->type==Q36_TENSOR_IQ3_XXS;
    if (t->dim[0]!=x || (y ? t->ndim!=2 || t->dim[1]!=y || !matrix :
                              t->ndim!=1 || t->type!=Q36_TENSOR_F32)) {
        fprintf(stderr,"q36: invalid Muse tensor %s\n",key);
        exit(1);
    }
    return t;
}

static void muse_bind(q36_engine *e) {
    int i=-1;
#define T(k,x,y) muse_tensor(&e->model,i,k,x,y)
    e->weights.token_embd=T("token_embd",MUSE_D,MUSE_VOCAB);
    e->weights.output=T("output",MUSE_D,MUSE_VOCAB);
    e->weights.output_norm=T("output_norm",MUSE_D,0);
    for (i=0;i<MUSE_LAYERS;i++) {
        q36_layer_weights *l=&e->weights.layer[i];
        l->kind=Q36_LAYER_FULL_ATTN;
        l->attn_norm=T("attn_norm",MUSE_D,0);
        l->attn_q=T("attn_q",MUSE_D,MUSE_Q);
        l->attn_k=T("attn_k",MUSE_D,MUSE_K);
        l->attn_v=T("attn_v",MUSE_D,MUSE_K);
        l->attn_gate=T("attn_gate",MUSE_D,MUSE_Q);
        l->attn_q_norm=T("attn_q_norm",MUSE_HD,0);
        l->attn_k_norm=T("attn_k_norm",MUSE_HD,0);
        l->attn_output=T("attn_output",MUSE_Q,MUSE_D);
        l->post_attention_norm=T("post_attention_norm",MUSE_D,0);
        l->ffn_norm=T("ffn_norm",MUSE_D,0);
        l->ffn_gate_shexp=T("ffn_gate",MUSE_D,MUSE_F);
        l->ffn_up_shexp=T("ffn_up",MUSE_D,MUSE_F);
        l->ffn_down_shexp=T("ffn_down",MUSE_F,MUSE_D);
        l->post_ffn_norm=T("post_ffw_norm",MUSE_D,0);
    }
#undef T
}
