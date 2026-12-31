/* Muse and Pixtral share the disk reader, convolution layout and 2x2
 * channel shuffle. Only the image activations and one stripe of weights
 * need Vulkan memory, all scoped to a single image. */
enum { VISION_STAGE=16<<20 };
enum { MV_SET, MV_ADD, MV_GELU, MV_ROPE, MV_PIXTRAL_ROPE, MV_SWIGLU };

typedef struct {
    uint64_t offset, bias;
    unsigned type, in, out, stride;
} vision_weight;

typedef struct {
    int fd;
    bool dontcache;
} vision_file;

static bool vision_bind(q36_model *m,vision_weight *w,int layer,const char *name,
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
    *w=(vision_weight){t->abs_offset,0,type,in,out,t->bytes/out};
    if (bias) {
        snprintf(key,sizeof(key),"%s.bias",name);
        t=layer<0 ? model_find_tensor(m,key) : q36_vision_tensorf(m,layer,key);
        if (!t || t->type!=Q36_TENSOR_F32 || t->ndim!=1 || t->dim[0]!=out) return false;
        w->bias=t->abs_offset;
    }
    return true;
}

static void vision_stream_open(q36_model *m,vision_file *v) {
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
}

#if !defined(Q36_NO_GPU) && !defined(Q36_METAL)
static bool vision_read(const vision_file *v,void *dst,uint64_t offset,size_t len) {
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
    const vision_file *file;
    q36_gpu_tensor *stage, *x, *norm, *wide;
    unsigned w,h;
} vision_scratch;

/* Only the current stripe lives in the mapped Vulkan buffer. Getting the
 * pointer waits for the previous dispatch before pread overwrites it. */
static bool vision_mm(vision_scratch *s,const vision_weight *t,q36_gpu_tensor *x,
                      q36_gpu_tensor *out,unsigned rows,unsigned plane,unsigned op) {
    unsigned cap=VISION_STAGE/(t->stride+(t->bias ? 4 : 0))/64*64;
    for (unsigned col=0;col<t->out;col+=cap) {
        unsigned n=t->out-col<cap ? t->out-col : cap;
        uint8_t *buf=q36_gpu_tensor_contents(s->stage);
        if (!buf || !vision_read(s->file,buf,t->offset+col*t->stride,n*t->stride) ||
            (t->bias && !vision_read(s->file,buf+n*t->stride,t->bias+4*col,4*n))) return false;
        uint32_t p[]={t->in,t->out,rows,t->type,n,plane*rows*t->out+col,op,s->w};
        if (!q36_gpu_muse_vision_mm(out,x,s->stage,p)) return false;
    }
    return true;
}

static bool vision_merge(vision_scratch *s,unsigned dim) {
    float *src=q36_gpu_tensor_contents(s->norm), *dst=q36_gpu_tensor_contents(s->x);
    if (!src || !dst) return false;
    /* Pixel shuffle keeps all four neighbours of each channel adjacent. */
    for (unsigned y=0;y<s->h;y+=2) {
        for (unsigned x=0;x<s->w;x+=2) {
            float *p=src+(y*s->w+x)*dim;
            for (unsigned c=0;c<dim;c++) {
                *dst++=p[c];
                *dst++=p[c+dim];
                *dst++=p[c+s->w*dim];
                *dst++=p[c+(s->w+1)*dim];
            }
        }
    }
    return true;
}

static bool vision_alloc(vision_scratch *s,unsigned dim,unsigned ff) {
    unsigned n=s->w*s->h;
    s->stage=q36_gpu_tensor_alloc_uninitialized(VISION_STAGE);
    s->x=q36_gpu_tensor_alloc_uninitialized(n*dim*4);
    s->norm=q36_gpu_tensor_alloc_uninitialized(n*dim*4);
    s->wide=q36_gpu_tensor_alloc_uninitialized(n*ff*4);
    return s->stage && s->x && s->norm && s->wide;
}

static void vision_release(vision_scratch *s) {
    q36_gpu_tensor_free(s->wide);
    q36_gpu_tensor_free(s->norm);
    q36_gpu_tensor_free(s->x);
    q36_gpu_tensor_free(s->stage);
#ifdef POSIX_FADV_DONTNEED
    posix_fadvise(s->file->fd,0,0,POSIX_FADV_DONTNEED);
#endif
}

#endif
