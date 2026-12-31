/* Replay the same target states for every draft. Each row pairs the
 * normalized hidden state after token i with token i+1. The target's
 * greedy choice at i+2 is the label. Prompt rows warm the draft cache. */
#include "../q36.c"

enum { TRACE_CONTEXT = 262144 };

typedef struct {
    uint32_t pos,token;
    int32_t label;
    float h[NC_D];
} mtp_row;

static void require(bool ok,const char *msg) {
    if (!ok) {
        fprintf(stderr,"nemochonk-mtp: %s\n",msg);
        exit(1);
    }
}

static void capture(const char *target,const char *path,int n) {
    q36_engine_options opt={.model_path=target,.n_threads=12,.backend=Q36_BACKEND_VULKAN,
                            .ssd_streaming=true,.context_size=TRACE_CONTEXT};
    q36_engine *e;
    q36_session *s;
    char err[256]={0},line[8192];
    require(n>0 && n<TRACE_CONTEXT,"invalid generation length");
    require(!q36_engine_open(&e,&opt) && e->nc && !q36_session_create(&s,e,TRACE_CONTEXT),
            "open NemoChonk target");
    FILE *f=fopen(path,"wbx");
    require(f && fwrite("NCMTP001",1,8,f)==8,"create new trace");
    int count=0;
    while (fgets(line,sizeof(line),stdin)) {
        size_t len=strcspn(line,"\r\n");
        require(len<sizeof(line)-1,"prompt too long");
        line[len]=0;
        if (!len) continue;
        q36_tokens t={0};
        q36_encode_chat_prompt(e,"",line,Q36_THINK_NONE,&t);
        require(t.len && t.len+n<=TRACE_CONTEXT,"invalid prompt length");
        q36_session_invalidate(s);
        require(!q36_session_eval(s,t.v[0],err,sizeof(err)),err);
        int drafts=0;
        for (int i=1;i<t.len+n;i++) {
            int id=i<t.len ? t.v[i] : q36_session_argmax(s);
            if (i>=t.len && id==q36_token_eos(e)) break;
            mtp_row r={.pos=i-1,.token=id,.label=-1};
            nc_gpu *g=s->runtime;
            require(q36_gpu_tensor_read(g->x,0,r.h,sizeof(r.h)) && q36_all_finite(r.h,NC_D),
                    "read normalized hidden state");
            require(!q36_session_eval(s,id,err,sizeof(err)),err);
            if (i>=t.len) {
                r.label=q36_session_argmax(s);
                drafts++;
            }
            require(fwrite(&r,sizeof(r),1,f)==1,"write trace");
        }
        require(!fflush(f),"flush trace");
        fprintf(stderr,"prompt %d inputs=%d predictions=%d\n",++count,t.len,drafts);
        q36_tokens_free(&t);
    }
    require(!ferror(stdin) && count && !fclose(f),"finish trace");
    q36_session_free(s);
    q36_engine_close(e);
}

typedef struct {
    q36_engine *e,*target;
    nc_gpu *g;
    q36_gpu_tensor *slice[8];
    float logits[NC_VOCAB];
} draft;

/* A single active code in the last input block checks the specialized
 * strides against the CPU dequantizer, including the last expert. */
static void check_bank(draft *d,q36_tensor *t,bool down) {
    nc_gpu *g=d->g;
    q36_gpu_tensor *x=down ? g->mid : g->row->latentq;
    q36_gpu_tensor *order=g->row->predict;
    q36_gpu_nc_batch b={.n=NC_USED,.group=1};
    unsigned rows=t->dim[1],blocks=t->dim[0]/256;
    uint32_t ids[NC_USED];
    require(q36_gpu_tensor_zero(x),"clear test input");
    for (unsigned i=0;i<NC_USED;i++) {
        ids[i]=((NC_E-1-i*37)<<16)|i;
        if (!down && i) continue;
        unsigned off=((i+1)*blocks-1)*Q36_VK_Q8_K_BYTES;
        float scale=1;
        int8_t code=i+1;
        require(q36_gpu_tensor_write(x,off,&scale,4) &&
                q36_gpu_tensor_write(x,off+8+255,&code,1),"write test code");
    }
    require(q36_gpu_tensor_write(order,0,ids,sizeof(ids)) &&
            q36_gpu_nc_expert(g->scores,x,nc_weight(d->e,t),0,t->type,
                              t->dim[0],rows,order,1,&b),"check expert bank");
    const float *out=q36_gpu_tensor_contents(g->scores);
    for (unsigned i=0;i<NC_USED;i++) {
        float last[256];
        unsigned end=((ids[i]>>16)+1)*rows*blocks;
        const uint8_t *p=d->e->model.map+t->abs_offset+(end-1)*sizeof(q36_block_iq2_xxs);
        require(out && q36_dequantize_row_from_ptr(t->type,p,last,256) &&
                out[(i+1)*rows-1]==last[255]*(down ? i+1 : 1),"IQ2 CPU vs GPU stride");
    }
}

static draft *load_draft(const char *path,const char *target) {
    draft *d=xcalloc(1,sizeof(*d));
    q36_engine *e=d->e=xcalloc(1,sizeof(*e));
    q36_model *m=&e->model;
    model_open(m,path,true);
    require(nc_head_bind(e,m),"invalid draft block");
    q36_layer_weights *l=e->weights.layer;
    bool ref=l->ffn_up_exps->type==Q36_TENSOR_MXFP4;
    require(q36_gpu_init() && q36_gpu_nc_grouped(),"initialize BC-250 kernels");
    d->g=nc_gpu_create(e,TRACE_CONTEXT);
    require(d->g!=NULL,"allocate draft cache");
    nc_select_row(d->g,0);
    require(nc_head_stage(e),"stage draft block");
    if (!ref) {
        check_bank(d,l->ffn_up_exps,false);
        check_bank(d,l->ffn_down_exps,true);
    }
    bool own=!strcmp(target,"-");
    if (own) {
        require(ref,"compressed heads require shared tables");
        /* Standalone BF16 replay has no target GGUF to set the embedding shape. */
        g_q36_shape.n_embd=NC_D;
        g_q36_shape.n_vocab=NC_VOCAB;
        d->target=e;
    } else {
        d->target=xcalloc(1,sizeof(*e));
        model_open(&d->target->model,target,true);
        nc_config(&d->target->model);
    }
    m=&d->target->model;
    d->target->weights.token_embd=nc_tensor(m,-1,"token_embd.weight",
        own ? Q36_TENSOR_BF16 : Q36_TENSOR_Q4_K,NC_D,NC_VOCAB,0);
    q36_tensor *out=d->target->weights.output=nc_tensor(m,-1,"output.weight",
        own ? Q36_TENSOR_BF16 : Q36_TENSOR_Q5_K,NC_D,NC_VOCAB,0);
    if (!own) require(nc_stage_tensor(m,out,true),"stage output");
    else for (unsigned i=0;i<8;i++) {
        /* BF16 matvec uses one workgroup per row. Stay below the Vulkan
         * dispatch limit even for the original 262144-word vocabulary. */
        uint64_t bytes=out->bytes/8;
        d->slice[i]=q36_gpu_tensor_view(d->g->logits,i*NC_VOCAB/8*4,NC_VOCAB/8*4);
        require(d->slice[i] && q36_gpu_cache_model_range(m->map,m->size,
                out->abs_offset+i*bytes,bytes,NULL),"stage BF16 output slice");
    }
    return d;
}

static int predict(draft *d,const mtp_row *row) {
    q36_engine *e=d->e,*target=d->target;
    q36_model *m=&e->model;
    nc_gpu *g=d->g;
#define DO(f) require((f),#f)
    DO(nc_head_block(e,&(q36_session){.engine=target},g,row->pos,row->h,row->token,row->label>=0));
    if (row->label<0) return -1;
    q36_tensor *out=target->weights.output;
    if (target!=e) DO(nc_gpu_mm(target,g,out,g->x,g->logits,1));
    else for (unsigned i=0;i<8;i++)
        DO(q36_gpu_matmul_bf16_scaled_tensor(d->slice[i],m->map,m->size,
           out->abs_offset+i*(out->bytes/8),NC_D,NC_VOCAB/8,g->x,1,1));
    DO(q36_gpu_tensor_read(g->logits,0,d->logits,sizeof(d->logits)));
    DO(q36_all_finite(d->logits,NC_VOCAB));
    return sample_argmax(d->logits,NC_VOCAB);
#undef DO
}

static void bench(const char *path,const char *target,const char *trace) {
    char magic[8];
    FILE *f=fopen(trace,"rb");
    require(f && fread(magic,1,8,f)==8 && !memcmp(magic,"NCMTP001",8),"open trace");
    draft *d=load_draft(path,target);
    mtp_row row;
    int total=0,hits=0,attempts=0,accept=0,prompt=0,timed=0;
    bool skip=false;
    double elapsed=0;
    unsigned next=0;
    size_t bytes;
    while ((bytes=fread(&row,1,sizeof(row),f))) {
        require(bytes==sizeof(row) && row.pos<TRACE_CONTEXT && row.token<NC_VOCAB &&
                row.label>=-1 && row.label<NC_VOCAB && q36_all_finite(row.h,NC_D),"bad trace row");
        if (!row.pos) {
            prompt++;
            next=0;
            skip=false;
        }
        require(row.pos==next++,"non-contiguous positions");
        double start=q36_now_sec();
        int id=predict(d,&row);
        if (row.label<0) continue;
        if (total) {
            elapsed+=q36_now_sec()-start;
            timed++;
        }
        bool hit=id==row.label;
        total++;
        hits+=hit;
        /* One accepted draft consumes the following prediction slot. */
        if (!skip) {
            attempts++;
            accept+=hit;
        }
        skip=!skip && hit;
        printf("%d %u %d %d\n",prompt,row.pos,row.label,id);
    }
    require(!ferror(f) && !fclose(f) && timed,"empty or incomplete trace");
    if (getenv("Q36_VK_MEMORY_REPORT")) q36_gpu_print_memory_report("NemoChonk MTP replay");
    fprintf(stderr,"prompts=%d greedy=%d/%d (%.2f%%) accepted=%d/%d (%.2f%%) ms/row=%.3f\n",
            prompt,hits,total,100.*hits/total,accept,attempts,100.*accept/attempts,elapsed*1000/timed);
    for (int i=0;i<8;i++) q36_gpu_tensor_free(d->slice[i]);
    nc_gpu_free(d->g);
    q36_gpu_cleanup();
    if (d->target!=d->e) {
        model_close(&d->target->model);
        free(d->target);
    }
    model_close(&d->e->model);
    free(d->e->nc);
    free(d->e);
    free(d);
}

int main(int argc,char **argv) {
    if (argc==5 && !strcmp(argv[1],"capture")) capture(argv[2],argv[3],atoi(argv[4]));
    else if (argc==5 && !strcmp(argv[1],"bench")) bench(argv[2],argv[3],argv[4]);
    else {
        fprintf(stderr,"usage: %s capture TARGET TRACE LENGTH < prompts.txt\n"
                       "       %s bench HEAD TARGET|- TRACE > predictions.txt\n",argv[0],argv[0]);
        return 1;
    }
    return 0;
}
