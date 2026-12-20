enum { MV_D=1536, MV_F=8960, MV_L=50, MV_STAGE=16<<20 };
enum { MV_SET, MV_ADD, MV_GELU, MV_ROPE };

typedef struct {
    uint64_t offset, bias;
    unsigned type, in, out, stride;
} muse_v_weight;

typedef struct {
    muse_v_weight ln1, q, k, v, attn, ln2, up, down;
} muse_v_block;

typedef struct muse_vision {
    int fd;
    bool dontcache;
    muse_v_weight patch[2], position, pre, post, mm[3];
    muse_v_block blocks[MV_L];
} muse_vision;

static bool muse_v_bind(q36_model *m,muse_v_weight *w,int layer,const char *name,
                        unsigned type,unsigned in,unsigned out,bool bias) {
    char key[96];
    snprintf(key,sizeof(key),"%s.weight",name);
    q36_tensor *t=layer<0 ? model_find_tensor(m,bias ? key : name) : q36_vision_tensorf(m,layer,key);
    if (!t || t->type!=type) return false;
    if (in==588) {
        if (t->ndim!=4 || t->dim[0]!=14 || t->dim[1]!=14 || t->dim[2]!=3 || t->dim[3]!=out)
            return false;
    } else if (t->ndim!=(in ? 2 : 1) || t->dim[0]!=(in ? in : out) ||
               (in && t->dim[1]!=out)) return false;
    *w=(muse_v_weight){t->abs_offset,0,type,in,out,t->bytes/out};
    if (bias) {
        snprintf(key,sizeof(key),"%s.bias",name);
        t=layer<0 ? model_find_tensor(m,key) : q36_vision_tensorf(m,layer,key);
        if (!t || t->type!=Q36_TENSOR_F32 || t->ndim!=1 || t->dim[0]!=out) return false;
        w->bias=t->abs_offset;
    }
    return true;
}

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
        !muse_v_bind(m,&v->patch[0],-1,"v.patch_embd.weight",Q36_TENSOR_F32,588,MV_D,false) ||
        !muse_v_bind(m,&v->patch[1],-1,"v.patch_embd.weight.1",Q36_TENSOR_F32,588,MV_D,false) ||
        !muse_v_bind(m,&v->position,-1,"v.position_embd.weight",Q36_TENSOR_F32,MV_D,1024,false) ||
        !muse_v_bind(m,&v->pre,-1,"v.pre_ln",Q36_TENSOR_F32,0,MV_D,true) ||
        !muse_v_bind(m,&v->post,-1,"v.post_ln",Q36_TENSOR_F32,0,MV_D,true) ||
        !muse_v_bind(m,&v->mm[0],-1,"mm.0.weight",Q36_TENSOR_BF16,4*MV_D,4096,false) ||
        !muse_v_bind(m,&v->mm[1],-1,"mm.1.weight",Q36_TENSOR_BF16,4096,4096,false) ||
        !muse_v_bind(m,&v->mm[2],-1,"mm.2.weight",Q36_TENSOR_BF16,4096,MUSE_D,false)) return false;
    for (int i=0;i<MV_L;i++) {
        muse_v_block *b=v->blocks+i;
        if (!muse_v_bind(m,&b->ln1,i,"ln1",Q36_TENSOR_F32,0,MV_D,true) ||
            !muse_v_bind(m,&b->ln2,i,"ln2",Q36_TENSOR_F32,0,MV_D,true) ||
            !muse_v_bind(m,&b->q,i,"attn_q",Q36_TENSOR_Q4_1,MV_D,MV_D,true) ||
            !muse_v_bind(m,&b->k,i,"attn_k",Q36_TENSOR_Q4_1,MV_D,MV_D,true) ||
            !muse_v_bind(m,&b->v,i,"attn_v",Q36_TENSOR_Q8_0,MV_D,MV_D,true) ||
            !muse_v_bind(m,&b->attn,i,"attn_out",Q36_TENSOR_Q4_1,MV_D,MV_D,true) ||
            !muse_v_bind(m,&b->up,i,"ffn_up",Q36_TENSOR_Q4_1,MV_D,MV_F,true) ||
            !muse_v_bind(m,&b->down,i,"ffn_down",Q36_TENSOR_Q8_0,MV_F,MV_D,true)) return false;
    }

    /* Keep just the offsets and the open descriptor, even between images. */
    v->fd=m->fd;
    q36_model_drop_pages(m);
    m->fd=-1;
    model_close(m);
    m->fd=v->fd;
#ifdef POSIX_FADV_RANDOM
    posix_fadvise(v->fd,0,0,POSIX_FADV_RANDOM);
#endif
#if defined(__linux__) && defined(RWF_DONTCACHE)
    char byte;
    struct iovec probe={&byte,1};
    v->dontcache=preadv2(v->fd,&probe,1,0,RWF_DONTCACHE)==1;
#endif
    return true;
}

#if !defined(Q36_NO_GPU) && !defined(Q36_METAL)
static bool muse_v_read(const muse_vision *v,void *dst,uint64_t offset,size_t len) {
    for (size_t done=0;done<len;) {
        ssize_t n;
        uint8_t *p=(uint8_t *)dst+done;
#if defined(__linux__) && defined(RWF_DONTCACHE)
        if (v->dontcache) {
            struct iovec vec={p,len-done};
            n=preadv2(v->fd,&vec,1,offset+done,RWF_DONTCACHE);
        } else
#endif
            n=pread(v->fd,p,len-done,offset+done);
        if (n<0 && errno==EINTR) continue;
        if (n<=0) return false;
        done+=n;
    }
#ifdef POSIX_FADV_DONTNEED
    if (!v->dontcache) {
        long page=sysconf(_SC_PAGESIZE);
        if (page>0) {
            uint64_t lo=offset-offset%page;
            posix_fadvise(v->fd,lo,align_up(offset+len,page)-lo,POSIX_FADV_DONTNEED);
        }
    }
#endif
    return true;
}

typedef struct {
    const muse_vision *v;
    q36_gpu_tensor *stage, *x, *norm, *wide;
    unsigned w,h;
} muse_v_scratch;

/* Only the current stripe lives in the mapped Vulkan buffer. Getting the
 * pointer waits for the previous dispatch before pread overwrites it. */
static bool muse_v_mm(muse_v_scratch *s,const muse_v_weight *t,q36_gpu_tensor *x,
                      q36_gpu_tensor *out,unsigned rows,unsigned plane,unsigned op) {
    unsigned cap=MV_STAGE/(t->stride+(t->bias ? 4 : 0))/64*64;
    for (unsigned col=0;col<t->out;col+=cap) {
        unsigned n=t->out-col<cap ? t->out-col : cap;
        uint8_t *buf=q36_gpu_tensor_contents(s->stage);
        if (!buf || !muse_v_read(s->v,buf,t->offset+col*t->stride,n*t->stride) ||
            (t->bias && !muse_v_read(s->v,buf+n*t->stride,t->bias+4*col,4*n))) return false;
        uint32_t p[]={t->in,t->out,rows,t->type,n,plane*rows*t->out+col,op,s->w};
        if (!q36_gpu_muse_vision_mm(out,x,s->stage,p)) return false;
    }
    return true;
}

static bool muse_v_norm(muse_v_scratch *s,const muse_v_weight *t,q36_gpu_tensor *dst) {
    float w[MV_D],b[MV_D];
    float *x=q36_gpu_tensor_contents(s->x), *out=q36_gpu_tensor_contents(dst);
    if (!x || !out || !muse_v_read(s->v,w,t->offset,sizeof(w)) ||
        !muse_v_read(s->v,b,t->bias,sizeof(b))) return false;
    q36_vision_layer_norm(out,x,w,b,s->w*s->h,MV_D,1e-5f);
    return true;
}

static bool muse_v_position(muse_v_scratch *s) {
    float *x=q36_gpu_tensor_contents(s->x), *pos=q36_gpu_tensor_contents(s->stage);
    if (!x || !pos || !muse_v_read(s->v,pos,s->v->position.offset,1024*MV_D*4)) return false;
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

static bool muse_v_layer(muse_v_scratch *s,unsigned i) {
    const muse_v_block *b=s->v->blocks+i;
    unsigned n=s->w*s->h;
    bool windowed=(i+1)%4!=0 && i+1<MV_L;
    return muse_v_norm(s,&b->ln1,s->norm) &&
           muse_v_mm(s,&b->q,s->norm,s->wide,n,0,MV_ROPE) &&
           muse_v_mm(s,&b->k,s->norm,s->wide,n,1,MV_ROPE) &&
           muse_v_mm(s,&b->v,s->norm,s->wide,n,2,MV_SET) &&
           q36_gpu_muse_vision_attn(s->norm,s->wide,s->w,s->h,windowed) &&
           muse_v_mm(s,&b->attn,s->norm,s->x,n,0,MV_ADD) &&
           muse_v_norm(s,&b->ln2,s->norm) &&
           muse_v_mm(s,&b->up,s->norm,s->wide,n,0,MV_GELU) &&
           muse_v_mm(s,&b->down,s->wide,s->x,n,0,MV_ADD);
}

static bool muse_v_project(muse_v_scratch *s) {
    if (!muse_v_norm(s,&s->v->post,s->norm)) return false;
    float *src=q36_gpu_tensor_contents(s->norm), *dst=q36_gpu_tensor_contents(s->x);
    if (!src || !dst) return false;
    /* Pixel shuffle keeps all four neighbours of each channel adjacent. */
    for (unsigned y=0;y<s->h;y+=2) {
        for (unsigned x=0;x<s->w;x+=2) {
            float *p=src+(y*s->w+x)*MV_D;
            for (int c=0;c<MV_D;c++) {
                *dst++=p[c];
                *dst++=p[c+MV_D];
                *dst++=p[c+s->w*MV_D];
                *dst++=p[c+(s->w+1)*MV_D];
            }
        }
    }
    unsigned n=s->w*s->h/4;
    return muse_v_mm(s,s->v->mm,s->x,s->norm,n,0,MV_GELU) &&
           muse_v_mm(s,s->v->mm+1,s->norm,s->x,n,0,MV_GELU) &&
           muse_v_mm(s,s->v->mm+2,s->x,s->wide,n,0,MV_SET);
}

static int muse_vision_encode(q36_engine *e,const q36_image *image,
                              q36_vision_embedding *out,char *err,size_t errlen) {
    q36_image_patches p;
    if (!q36_image_preprocess_muse(&p,image,err,errlen)) return 0;
    unsigned n=p.patch_count;
    muse_v_scratch s={.v=e->muse_vision,.w=p.grid_width,.h=p.grid_height};
    const char *failure="unable to allocate Muse vision workspace";
    s.stage=q36_gpu_tensor_alloc_uninitialized(MV_STAGE);
    s.x=q36_gpu_tensor_alloc_uninitialized(n*MV_D*4);
    s.norm=q36_gpu_tensor_alloc_uninitialized(n*MV_D*4);
    s.wide=q36_gpu_tensor_alloc_uninitialized(n*MV_F*4);
    if (!s.stage || !s.x || !s.norm || !s.wide) goto done;
    failure="Muse vision patch embedding failed";
    if (!q36_gpu_tensor_write(s.wide,0,p.patches,n*588*4) ||
        !muse_v_mm(&s,s.v->patch,s.wide,s.x,n,0,MV_SET) ||
        !muse_v_mm(&s,s.v->patch+1,s.wide,s.x,n,0,MV_ADD) ||
        !muse_v_position(&s) || !muse_v_norm(&s,&s.v->pre,s.x)) goto done;
    q36_image_patches_free(&p);
    failure="Muse vision transformer failed";
    for (unsigned i=0;i<MV_L;i++) if (!muse_v_layer(&s,i)) goto done;
    failure="Muse vision projection failed";
    if (!muse_v_project(&s)) goto done;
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
    q36_gpu_tensor_free(s.wide);
    q36_gpu_tensor_free(s.norm);
    q36_gpu_tensor_free(s.x);
    q36_gpu_tensor_free(s.stage);
#ifdef POSIX_FADV_DONTNEED
    posix_fadvise(s.v->fd,0,0,POSIX_FADV_DONTNEED);
#endif
    if (failure && err && errlen) snprintf(err,errlen,"%s",failure);
    return !failure;
}
#endif
