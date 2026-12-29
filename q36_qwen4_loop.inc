/* Recurrent depth: layers 12-27 run two or three times. Every pass shares the
 * weights but reads and writes its own attention cache and recurrent state. A
 * trained bridge blends the previous pass into the input of the next one.
 * Layout and arithmetic follow the looped-qwen4 v2.2 release. */
enum { Q4_LOOP_START = 12, Q4_LOOP_END = 28, Q4_LOOP_WIDTH = Q4_LOOP_END-Q4_LOOP_START,
       Q4_LOOP_MAX = 3, Q4_LOOP_RANK_MAX = 256, Q4_LOOP_MIXERS = 4 };
/* Extra passes use cache slots 44-59 and 60-75. Slot 40 belongs to the MTP
 * layer, and slot%4 keeps matching the layer kind. */
enum { Q4_SLOTS = Q4_LOOP_END+16*Q4_LOOP_MAX };

typedef struct {
    uint32_t il, slot, pass;    /* Weights, cache, and zero-based pass. */
} q36_q4_step;

typedef struct {
    const float *norm[2];       /* Previous pass and anchor. A mixer has one. */
    const float *gate[2];       /* [passes-1][hc_dim] */
    const float *a, *b;         /* A is [rank][in], B is [hc_dim][rank]. */
    uint32_t in, rank;
#ifndef Q36_NO_GPU
    q36_gpu_tensor *gpu;        /* A followed by B, in F16. */
#endif
} q36_q4_bridge;

typedef struct {
    q36_q4_bridge entry, mix[Q4_LOOP_MIXERS];
#ifndef Q36_NO_GPU
    q36_gpu_tensor *gates;      /* F32 rows in the order of q36_q4_loop_gate(). */
#endif
} q36_q4_loop_bundle;

typedef struct q36_q4_loop {
    q36_model model;
    q36_q4_loop_bundle bundle[Q4_LOOP_MAX+1];   /* Indexed by pass count. */
} q36_q4_loop;

static uint32_t q36_q4_steps(uint32_t last, uint32_t passes) {
    return last+1+(passes-1)*Q4_LOOP_WIDTH;
}

/* With one pass, step, layer and slot are the same number. */
static q36_q4_step q36_q4_step_at(uint32_t step, uint32_t passes) {
    uint32_t extra=(passes-1)*Q4_LOOP_WIDTH;
    if (step<Q4_LOOP_END || !extra) return (q36_q4_step){step,step,0};
    if (step>=Q4_LOOP_END+extra) return (q36_q4_step){step-extra,step-extra,0};
    uint32_t pass=(step-Q4_LOOP_START)/Q4_LOOP_WIDTH;
    uint32_t il=Q4_LOOP_START+(step-Q4_LOOP_START)%Q4_LOOP_WIDTH;
    return (q36_q4_step){il,il+16*(pass+1),pass};
}

/* Attention layers 15, 19, 23 and 27 also mix in the previous pass. */
static int q36_q4_loop_mixer(q36_q4_step q) {
    return q.pass && q36_layer_is_full_attention(q.il) ? (int)(q.il-Q4_LOOP_START)/4 : -1;
}

/* One gate row holds hc_dim floats. */
static Q36_MAYBE_UNUSED uint32_t q36_q4_loop_gate(uint32_t passes, int mixer, unsigned gate, uint32_t pass) {
    uint32_t extra=passes-1;
    if (mixer<0) return gate<2 ? gate : 2+(gate-2)*extra+pass-1;
    uint32_t base=2+2*extra+mixer*(1+2*extra);
    return gate<2 ? base : base+1+(gate-2)*extra+pass-1;
}

static bool q36_q4_loop_tensor(const q36_model *m, const char *name, uint64_t d0, uint64_t d1,
                               uint64_t d2, const float **out, uint64_t *bound) {
    const q36_tensor *t=model_find_tensor(m,name);
    uint64_t dim[3]={d0,d1,d2};
    bool ok=t && t->type==Q36_TENSOR_F32 && t->ndim>=1 && t->ndim<=3;
    for (uint32_t i=0; ok && i<3; i++) ok=(i<t->ndim ? t->dim[i] : 1)==dim[i];
    if (!ok) {
        fprintf(stderr,"q36: loop file needs F32 tensor %s with shape %" PRIu64 " x %" PRIu64 " x %" PRIu64 "\n",
                name,d0,d1,d2);
        return false;
    }
    *out=(const float *)(m->map+t->abs_offset);
    (*bound)++;
    return true;
}

static bool q36_q4_bridge_bind(const q36_model *m, uint32_t passes, int mixer, q36_q4_bridge *b, uint64_t *bound) {
    static const char *const part[2][6]={{"norm_s","norm_a","gs","gm","a","b"},{"norm",NULL,"opd","gamma","a","b"}};
    const uint32_t E=Q36_N_EMBD, H=4*E;
    char name[6][64];
    for (unsigned i=0; i<6; i++) if (part[mixer>=0][i]) {
        if (mixer<0) snprintf(name[i],sizeof(name[i]),"loop%u.entry_%s.weight",passes,part[0][i]);
        else snprintf(name[i],sizeof(name[i]),"blk.%d.loop%u_mix_%s.weight",Q4_LOOP_START+3+4*mixer,passes,part[1][i]);
    }
    const q36_tensor *a=model_find_tensor(m,name[4]);
    b->in=mixer<0 ? 2*H : H;
    b->rank=a && a->ndim==2 && a->dim[1]<=Q4_LOOP_RANK_MAX && a->dim[1]%2==0 ? (uint32_t)a->dim[1] : 0;
    if (!b->rank) {
        fprintf(stderr,"q36: loop file has no usable %s\n",name[4]);
        return false;
    }
    return q36_q4_loop_tensor(m,name[0],E,4,1,&b->norm[0],bound) &&
        (mixer>=0 || q36_q4_loop_tensor(m,name[1],E,4,1,&b->norm[1],bound)) &&
        q36_q4_loop_tensor(m,name[2],E,4,passes-1,&b->gate[0],bound) &&
        q36_q4_loop_tensor(m,name[3],E,4,passes-1,&b->gate[1],bound) &&
        q36_q4_loop_tensor(m,name[4],b->in,b->rank,1,&b->a,bound) &&
        q36_q4_loop_tensor(m,name[5],b->rank,H,1,&b->b,bound);
}

/* As with a LoRA, a tensor we do not apply means a different model. */
static bool q36_q4_loop_bind(q36_q4_loop *loop) {
    const q36_model *m=&loop->model;
    q36_str type={0}, arch={0};
    uint32_t start=0, end=0;
    if (!model_get_string(m,"general.type",&type) || !q36_streq(type,"looped-qwen4-loop") ||
        !model_get_string(m,"general.architecture",&arch) || !q36_streq(arch,g_q36_shape.arch)) {
        fprintf(stderr,"q36: --loop-file expects a looped-qwen4 loop GGUF\n");
        return false;
    }
    if (!model_get_u32(m,"qwen4exp.loop.start",&start) || !model_get_u32(m,"qwen4exp.loop.end",&end) ||
        start!=Q4_LOOP_START || end!=Q4_LOOP_END) {
        fprintf(stderr,"q36: loop file repeats layers %u-%u; only 12-27 are supported\n",start,end ? end-1 : 0);
        return false;
    }
    uint64_t bound=model_find_tensor(m,"loop.info.weight") ? 1 : 0;
    for (uint32_t passes=2; passes<=Q4_LOOP_MAX; passes++) {
        q36_q4_loop_bundle *b=&loop->bundle[passes];
        if (!q36_q4_bridge_bind(m,passes,-1,&b->entry,&bound)) return false;
        for (int i=0; i<Q4_LOOP_MIXERS; i++)
            if (!q36_q4_bridge_bind(m,passes,i,&b->mix[i],&bound)) return false;
    }
    if (bound!=m->n_tensors) {
        fprintf(stderr,"q36: loop file has %" PRIu64 " tensors but only %" PRIu64 " are supported\n",m->n_tensors,bound);
        return false;
    }
    return true;
}

static void q36_q4_loop_free(q36_q4_loop *loop) {
    if (!loop) return;
#ifndef Q36_NO_GPU
    for (uint32_t p=2; p<=Q4_LOOP_MAX; p++) {
        q36_gpu_tensor_free(loop->bundle[p].entry.gpu);
        for (int i=0; i<Q4_LOOP_MIXERS; i++) q36_gpu_tensor_free(loop->bundle[p].mix[i].gpu);
        q36_gpu_tensor_free(loop->bundle[p].gates);
    }
#endif
    model_close(&loop->model);
    free(loop);
}

#if !defined(Q36_NO_GPU) && !defined(Q36_METAL)
static bool q36_q4_loop_upload(q36_q4_loop *loop) {
    const uint32_t H=4*Q36_N_EMBD;
    const uint64_t row=H*sizeof(float);
    for (uint32_t passes=2; passes<=Q4_LOOP_MAX; passes++) {
        q36_q4_loop_bundle *bundle=&loop->bundle[passes];
        uint32_t extra=passes-1;
        bundle->gates=q36_gpu_tensor_alloc(q36_q4_loop_gate(passes,Q4_LOOP_MIXERS,0,0)*row);
        bool ok=bundle->gates!=NULL;
        for (int i=-1; ok && i<Q4_LOOP_MIXERS; i++) {
            q36_q4_bridge *b=i<0 ? &bundle->entry : &bundle->mix[i];
            for (unsigned k=0; ok && k<2; k++) {
                if (b->norm[k]) ok=q36_gpu_tensor_write(bundle->gates,q36_q4_loop_gate(passes,i,k,0)*row,b->norm[k],row);
                ok=ok && q36_gpu_tensor_write(bundle->gates,q36_q4_loop_gate(passes,i,2+k,1)*row,b->gate[k],extra*row);
            }
            /* The bridge was trained in BF16. F16 keeps its large factors within 1e-7. */
            uint64_t na=(uint64_t)b->in*b->rank, n=na+(uint64_t)H*b->rank;
            uint16_t *half=xmalloc(n*sizeof(*half));
            for (uint64_t j=0; j<n; j++) half[j]=q36_f32_to_f16(j<na ? b->a[j] : b->b[j-na]);
            b->gpu=q36_gpu_tensor_alloc(n*sizeof(*half));
            ok=ok && b->gpu && q36_gpu_tensor_write(b->gpu,0,half,n*sizeof(*half));
            free(half);
        }
        if (!ok) {
            fprintf(stderr,"q36: failed to upload loop weights\n");
            return false;
        }
    }
    return true;
}
#endif

static bool q36_q4_load_loop(q36_engine *e, const char *path) {
    if (!path) return true;
    e->loop=xcalloc(1,sizeof(*e->loop));
    model_open(&e->loop->model,path,false);
    if (!q36_q4_loop_bind(e->loop)) return false;
#if !defined(Q36_NO_GPU) && !defined(Q36_METAL)
    if (e->backend==Q36_BACKEND_VULKAN && !q36_q4_loop_upload(e->loop)) return false;
#endif
    fprintf(stderr,"q36: loop loaded: %s (layers %d-%d, up to %d passes)\n",path,Q4_LOOP_START,Q4_LOOP_END-1,Q4_LOOP_MAX);
    if (e->lora) fprintf(stderr,"q36: warning: the loop was trained on the base model; nobody has measured it with a LoRA\n");
    return true;
}

static void q36_q4_loop_rms(const float *x, float rms[4]) {
    const uint32_t E=Q36_N_EMBD;
    for (uint32_t s=0; s<4; s++) {
        double sum=0;
        for (uint32_t d=0; d<E; d++) sum+=(double)x[s*E+d]*x[s*E+d];
        rms[s]=(float)sqrt(sum/E+1e-6);
    }
}

/* CPU reference for the bridge in front of step q. R holds the anchor's
 * layers on entry; both history rows have hc_dim floats. */
static void q36_q4_loop_step(const q36_q4_loop *loop, uint32_t passes, q36_q4_step q,
                             float *R, float *anchor, float *prev) {
    const uint32_t E=Q36_N_EMBD, H=4*E;
    if (passes<2) return;
    if (q.il==Q4_LOOP_START) memcpy(q.pass ? prev : anchor,R,H*sizeof(float));
    int mixer=q36_q4_loop_mixer(q);
    if (!q.pass || (q.il!=Q4_LOOP_START && mixer<0)) return;
    const q36_q4_loop_bundle *bundle=&loop->bundle[passes];
    const q36_q4_bridge *b=mixer<0 ? &bundle->entry : &bundle->mix[mixer];
    const float *g0=b->gate[0]+(q.pass-1)*H, *g1=b->gate[1]+(q.pass-1)*H;
    float *u=xmalloc(b->in*sizeof(float)), *delta=xmalloc(H*sizeof(float)), lo[Q4_LOOP_RANK_MAX];
    const float *src[2]={prev,anchor}, *ref=mixer<0 ? anchor : R;
    float rms[4], want[4], got[4];
    for (uint32_t k=0; k<b->in/H; k++) {
        q36_q4_loop_rms(src[k],rms);
        for (uint32_t i=0; i<H; i++) u[k*H+i]=src[k][i]/rms[i/E]*b->norm[k][i];
    }
    for (uint32_t r=0; r<b->rank; r++) lo[r]=q36_dot_f32_strided(b->a+(uint64_t)r*b->in,1,u,b->in);
    for (uint32_t i=0; i<H; i++) delta[i]=q36_dot_f32_strided(b->b+(uint64_t)i*b->rank,1,lo,b->rank);
    q36_q4_loop_rms(ref,want);
    q36_q4_loop_rms(delta,got);
    q36_q4_loop_rms(u,rms);
    for (uint32_t i=0; i<H; i++) {
        float d=delta[i]*want[i/E]/got[i/E];
        R[i]=mixer>=0 ? g0[i]*R[i]+g1[i]*d :
            anchor[i]+g0[i]*(u[i]*want[i/E]/rms[i/E]-anchor[i])+g1[i]*d;
    }
    free(delta);
    free(u);
}
