enum { MV_D=1536, MV_F=8960, MV_L=50 };

typedef struct {
    vision_weight ln1, q, k, v, attn, ln2, up, down;
} muse_v_block;

typedef struct muse_vision {
    vision_file file;
    vision_weight patch[2], position, pre, post, mm[3];
    muse_v_block blocks[MV_L];
} muse_vision;

static bool muse_vision_open(q36_engine *e) {
    q36_model *m=&e->vision_model;
    q36_str arch,proj;
    uint32_t n;
    float eps;
    if (!model_get_string(m,"general.architecture",&arch) || !q36_streq(arch,"clip") ||
        !model_get_string(m,"clip.vision.projector_type",&proj) || !q36_streq(proj,"muse-glimmer-1.5") ||
        !model_get_f32_compat(m,"clip.vision.attention.layer_norm_epsilon",&eps) || eps!=1e-5f ||
        !model_get_u32(m,"clip.vision.block_count",&n) || n!=MV_L ||
        !model_get_u32(m,"clip.vision.attention.head_count",&n) || n!=16 ||
        !model_get_u32(m,"clip.vision.patch_size",&n) || n!=14 ||
        !model_get_u32(m,"clip.vision.spatial_merge_size",&n) || n!=2) return false;

    muse_vision *v=e->muse_vision=calloc(1,sizeof(*v));
    if (!v ||
        !vision_bind(m,&v->patch[0],-1,"v.patch_embd.weight",Q36_TENSOR_F32,588,MV_D,false) ||
        !vision_bind(m,&v->patch[1],-1,"v.patch_embd.weight.1",Q36_TENSOR_F32,588,MV_D,false) ||
        !vision_bind(m,&v->position,-1,"v.position_embd.weight",Q36_TENSOR_F32,MV_D,1024,false) ||
        !vision_bind(m,&v->pre,-1,"v.pre_ln",Q36_TENSOR_F32,0,MV_D,true) ||
        !vision_bind(m,&v->post,-1,"v.post_ln",Q36_TENSOR_F32,0,MV_D,true) ||
        !vision_bind(m,&v->mm[0],-1,"mm.0.weight",Q36_TENSOR_BF16,4*MV_D,4096,false) ||
        !vision_bind(m,&v->mm[1],-1,"mm.1.weight",Q36_TENSOR_BF16,4096,4096,false) ||
        !vision_bind(m,&v->mm[2],-1,"mm.2.weight",Q36_TENSOR_BF16,4096,MUSE_D,false)) return false;
    for (int i=0;i<MV_L;i++) {
        muse_v_block *b=v->blocks+i;
        if (!vision_bind(m,&b->ln1,i,"ln1",Q36_TENSOR_F32,0,MV_D,true) ||
            !vision_bind(m,&b->ln2,i,"ln2",Q36_TENSOR_F32,0,MV_D,true) ||
            !vision_bind(m,&b->q,i,"attn_q",Q36_TENSOR_Q4_1,MV_D,MV_D,true) ||
            !vision_bind(m,&b->k,i,"attn_k",Q36_TENSOR_Q4_1,MV_D,MV_D,true) ||
            !vision_bind(m,&b->v,i,"attn_v",Q36_TENSOR_Q8_0,MV_D,MV_D,true) ||
            !vision_bind(m,&b->attn,i,"attn_out",Q36_TENSOR_Q4_1,MV_D,MV_D,true) ||
            !vision_bind(m,&b->up,i,"ffn_up",Q36_TENSOR_Q4_1,MV_D,MV_F,true) ||
            !vision_bind(m,&b->down,i,"ffn_down",Q36_TENSOR_Q8_0,MV_F,MV_D,true)) return false;
    }

    vision_stream_open(m,&v->file);
    return true;
}

#if !defined(Q36_NO_GPU) && !defined(Q36_METAL)
static bool muse_v_norm(vision_scratch *s,const vision_weight *t,q36_gpu_tensor *dst) {
    float w[MV_D],b[MV_D];
    float *x=q36_gpu_tensor_contents(s->x), *out=q36_gpu_tensor_contents(dst);
    if (!x || !out || !vision_read(s->file,w,t->offset,sizeof(w)) ||
        !vision_read(s->file,b,t->bias,sizeof(b))) return false;
    q36_vision_layer_norm(out,x,w,b,s->w*s->h,MV_D,1e-5f);
    return true;
}

static bool muse_v_position(vision_scratch *s,const muse_vision *model) {
    float *x=q36_gpu_tensor_contents(s->x), *pos=q36_gpu_tensor_contents(s->stage);
    if (!x || !pos || !vision_read(s->file,pos,model->position.offset,1024*MV_D*4)) return false;
    for (unsigned i=0;i<s->w*s->h;i++) {
        float u=fminf(31,fmaxf(0,(i%s->w+0.5f)*32/s->w-0.5f));
        float v=fminf(31,fmaxf(0,(i/s->w+0.5f)*32/s->h-0.5f));
        unsigned a=u,b=v;
        float *p=pos+(b*32+a)*MV_D;
        unsigned dx=a==31 ? 0 : MV_D, dy=b==31 ? 0 : 32*MV_D;
        u-=a;
        v-=b;
        for (int c=0;c<MV_D;c++)
            *x++ += (1-v)*((1-u)*p[c]+u*p[c+dx])+v*((1-u)*p[c+dy]+u*p[c+dx+dy]);
    }
    return true;
}

static bool muse_v_layer(vision_scratch *s,const muse_vision *v,unsigned i) {
    const muse_v_block *b=v->blocks+i;
    unsigned n=s->w*s->h;
    bool windowed=(i+1)%4!=0 && i+1<MV_L;
    return muse_v_norm(s,&b->ln1,s->norm) &&
           vision_mm(s,&b->q,s->norm,s->wide,n,0,MV_ROPE) &&
           vision_mm(s,&b->k,s->norm,s->wide,n,1,MV_ROPE) &&
           vision_mm(s,&b->v,s->norm,s->wide,n,2,MV_SET) &&
           q36_gpu_muse_vision_attn(s->norm,s->wide,s->w,s->h,windowed) &&
           vision_mm(s,&b->attn,s->norm,s->x,n,0,MV_ADD) &&
           muse_v_norm(s,&b->ln2,s->norm) &&
           vision_mm(s,&b->up,s->norm,s->wide,n,0,MV_GELU) &&
           vision_mm(s,&b->down,s->wide,s->x,n,0,MV_ADD);
}

static bool muse_v_project(vision_scratch *s,const muse_vision *v) {
    if (!muse_v_norm(s,&v->post,s->norm)) return false;
    if (!vision_merge(s,MV_D)) return false;
    unsigned n=s->w*s->h/4;
    return vision_mm(s,v->mm,s->x,s->norm,n,0,MV_GELU) &&
           vision_mm(s,v->mm+1,s->norm,s->x,n,0,MV_GELU) &&
           vision_mm(s,v->mm+2,s->x,s->wide,n,0,MV_SET);
}

static int muse_vision_encode(q36_engine *e,const q36_image *image,
                              q36_vision_embedding *out,char *err,size_t errlen) {
    q36_image_patches p;
    if (!q36_image_preprocess_muse(&p,image,err,errlen)) return 0;
    unsigned n=p.patch_count;
    const muse_vision *v=e->muse_vision;
    vision_scratch s={.file=&v->file,.w=p.grid_width,.h=p.grid_height};
    const char *failure="unable to allocate Muse vision workspace";
    if (!vision_alloc(&s,MV_D,MV_F)) goto done;
    failure="Muse vision patch embedding failed";
    if (!q36_gpu_tensor_write(s.wide,0,p.patches,n*588*4) ||
        !vision_mm(&s,v->patch,s.wide,s.x,n,0,MV_SET) ||
        !vision_mm(&s,v->patch+1,s.wide,s.x,n,0,MV_ADD) ||
        !muse_v_position(&s,v) || !muse_v_norm(&s,&v->pre,s.x)) goto done;
    q36_image_patches_free(&p);
    failure="Muse vision transformer failed";
    for (unsigned i=0;i<MV_L;i++) if (!muse_v_layer(&s,v,i)) goto done;
    failure="Muse vision projection failed";
    if (!muse_v_project(&s,v)) goto done;
    size_t bytes=n/4*MUSE_D*sizeof(float);
    out->data=malloc(bytes);
    if (!out->data || !q36_gpu_tensor_read(s.wide,0,out->data,bytes)) {
        q36_vision_embedding_free(out);
        goto done;
    }
    out->token_count=n/4;
    out->grid_width=s.w/2;
    out->grid_height=s.h/2;
    out->width=image->width;
    out->height=image->height;
    memcpy(out->fingerprint,image->fingerprint,sizeof(out->fingerprint));
    failure=NULL;
done:
    q36_image_patches_free(&p);
    vision_release(&s);
    if (failure && err && errlen) snprintf(err,errlen,"%s",failure);
    return !failure;
}
#endif
