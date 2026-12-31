enum { NV_D=2048, NV_F=6144, NV_L=30 };

typedef struct {
    vision_weight ln1, q, k, v, attn, ln2, up, gate, down;
} nc_v_block;

typedef struct nc_vision {
    vision_file file;
    vision_weight patch, pre, post, merge, fc1, fc2, brk;
    nc_v_block blocks[NV_L];
} nc_vision;

static bool nc_vision_open(q36_engine *e) {
    q36_model *m=&e->vision_model;
    q36_str str;
    uint32_t n;
    float f;
    if (!model_get_string(m,"general.architecture",&str) || !q36_streq(str,"clip") ||
        !model_get_string(m,"clip.projector_type",&str) || !q36_streq(str,"pixtral") ||
        !model_get_f32_compat(m,"clip.vision.attention.layer_norm_epsilon",&f) || f!=1e-5f ||
        !model_get_f32_compat(m,"clip.rope.freq_base",&f) || f!=10000 ||
        !model_get_u32(m,"clip.vision.block_count",&n) || n!=NV_L ||
        !model_get_u32(m,"clip.vision.attention.head_count",&n) || n!=16 ||
        !model_get_u32(m,"clip.vision.preproc_image_size",&n) || n!=1540 ||
        !model_get_u32(m,"clip.vision.patch_size",&n) || n!=14 ||
        !model_get_u32(m,"clip.vision.spatial_merge_size",&n) || n!=2) return false;

    nc_vision *v=e->nc_vision=calloc(1,sizeof(*v));
    if (!v ||
        !vision_bind(m,&v->patch,-1,"v.patch_embd.weight",Q36_TENSOR_F16,588,NV_D,false) ||
        !vision_bind(m,&v->pre,-1,"v.pre_ln.weight",Q36_TENSOR_F32,0,NV_D,false) ||
        !vision_bind(m,&v->post,-1,"mm.input_norm.weight",Q36_TENSOR_F32,0,NV_D,false) ||
        !vision_bind(m,&v->merge,-1,"mm.patch_merger.weight",Q36_TENSOR_F16,4*NV_D,NV_D,false) ||
        !vision_bind(m,&v->fc1,-1,"mm.1.weight",Q36_TENSOR_F16,NV_D,NC_D,false) ||
        !vision_bind(m,&v->fc2,-1,"mm.2.weight",Q36_TENSOR_F16,NC_D,NC_D,false) ||
        !vision_bind(m,&v->brk,-1,"v.token_embd.img_break",Q36_TENSOR_F32,0,NC_D,false)) return false;
    for (int i=0;i<NV_L;i++) {
        nc_v_block *b=v->blocks+i;
        if (!vision_bind(m,&b->ln1,i,"ln1",Q36_TENSOR_F32,0,NV_D,false) ||
            !vision_bind(m,&b->ln2,i,"ln2",Q36_TENSOR_F32,0,NV_D,false) ||
            !vision_bind(m,&b->q,i,"attn_q",Q36_TENSOR_F16,NV_D,NV_D,false) ||
            !vision_bind(m,&b->k,i,"attn_k",Q36_TENSOR_F16,NV_D,NV_D,false) ||
            !vision_bind(m,&b->v,i,"attn_v",Q36_TENSOR_F16,NV_D,NV_D,false) ||
            !vision_bind(m,&b->attn,i,"attn_out",Q36_TENSOR_F16,NV_D,NV_D,false) ||
            !vision_bind(m,&b->up,i,"ffn_up",Q36_TENSOR_F16,NV_D,NV_F,false) ||
            !vision_bind(m,&b->gate,i,"ffn_gate",Q36_TENSOR_F16,NV_D,NV_F,false) ||
            !vision_bind(m,&b->down,i,"ffn_down",Q36_TENSOR_F16,NV_F,NV_D,false)) return false;
    }
    vision_stream_open(m,&v->file);
    return true;
}

#if !defined(Q36_NO_GPU) && !defined(Q36_METAL)
static bool nc_v_norm(vision_scratch *s,const vision_weight *t,q36_gpu_tensor *dst) {
    float w[NV_D];
    float *x=q36_gpu_tensor_contents(s->x), *out=q36_gpu_tensor_contents(dst);
    if (!x || !out || !vision_read(s->file,w,t->offset,sizeof(w))) return false;
    for (unsigned i=0;i<s->w*s->h;i++)
        q36_ref_rms_norm(out+i*NV_D,x+i*NV_D,w,NV_D,1e-5f);
    return true;
}

static bool nc_v_layer(vision_scratch *s,const nc_v_block *b) {
    unsigned n=s->w*s->h;
    return nc_v_norm(s,&b->ln1,s->norm) &&
           vision_mm(s,&b->q,s->norm,s->wide,n,0,MV_PIXTRAL_ROPE) &&
           vision_mm(s,&b->k,s->norm,s->wide,n,1,MV_PIXTRAL_ROPE) &&
           vision_mm(s,&b->v,s->norm,s->wide,n,2,MV_SET) &&
           q36_gpu_muse_vision_attn(s->norm,s->wide,s->w,s->h,2) &&
           vision_mm(s,&b->attn,s->norm,s->x,n,0,MV_ADD) &&
           nc_v_norm(s,&b->ln2,s->norm) &&
           vision_mm(s,&b->up,s->norm,s->wide,n,0,MV_SET) &&
           vision_mm(s,&b->gate,s->norm,s->wide,n,0,MV_SWIGLU) &&
           vision_mm(s,&b->down,s->wide,s->x,n,0,MV_ADD);
}

static int nc_vision_encode(q36_engine *e,const q36_image *image,
                            q36_vision_embedding *out,char *err,size_t errlen) {
    q36_image_patches p;
    if (!q36_image_preprocess_nemochonk(&p,image,err,errlen)) return 0;
    const nc_vision *v=e->nc_vision;
    vision_scratch s={.file=&v->file,.w=p.grid_width,.h=p.grid_height};
    unsigned n=p.patch_count;
    const char *failure="unable to allocate NemoChonk vision workspace";
    if (!vision_alloc(&s,NV_D,NV_F)) goto done;
    failure="NemoChonk vision patch embedding failed";
    if (!q36_gpu_tensor_write(s.wide,0,p.patches,n*588*4) ||
        !vision_mm(&s,&v->patch,s.wide,s.x,n,0,MV_SET) ||
        !nc_v_norm(&s,&v->pre,s.x)) goto done;
    q36_image_patches_free(&p);
    failure="NemoChonk vision transformer failed";
    for (unsigned i=0;i<NV_L;i++) if (!nc_v_layer(&s,v->blocks+i)) goto done;
    failure="NemoChonk vision projection failed";
    if (!nc_v_norm(&s,&v->post,s.norm) || !vision_merge(&s,NV_D) ||
        !vision_mm(&s,&v->merge,s.x,s.norm,n/4,0,MV_SET) ||
        !vision_mm(&s,&v->fc1,s.norm,s.x,n/4,0,MV_GELU) ||
        !vision_mm(&s,&v->fc2,s.x,s.wide,n/4,0,MV_SET)) goto done;

    /* Each row ends with a learned break, except the last which uses the
     * language model's [IMG_END]. Include it to keep a rectangular span. */
    unsigned w=s.w/2,h=s.h/2;
    float brk[NC_D],*src=q36_gpu_tensor_contents(s.wide);
    if (!src || !vision_read(s.file,brk,v->brk.offset,sizeof(brk))) goto done;
    out->data=malloc((w+1)*h*sizeof(brk));
    if (!out->data) goto done;
    for (unsigned y=0;y<h;y++) {
        float *row=out->data+y*(w+1)*NC_D;
        memcpy(row,src+y*w*NC_D,w*sizeof(brk));
        if (y+1<h) memcpy(row+w*NC_D,brk,sizeof(brk));
        else if (!q36_embed_token(e,e->vocab.vision_end_id,row+w*NC_D)) goto done;
    }
    out->grid_width=w+1;
    out->grid_height=h;
    out->token_count=(w+1)*h;
    out->width=image->width;
    out->height=image->height;
    memcpy(out->fingerprint,image->fingerprint,sizeof(out->fingerprint));
    failure=NULL;
done:
    q36_image_patches_free(&p);
    vision_release(&s);
    if (failure) {
        q36_vision_embedding_free(out);
        if (err && errlen) snprintf(err,errlen,"%s",failure);
    }
    return !failure;
}
#endif
