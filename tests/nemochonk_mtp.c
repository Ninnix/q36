/* Replay the same target states for every draft. Each row pairs the
 * normalized hidden state after token i with token i+1. The target's
 * greedy choice at i+2 is the label. Prompt rows warm the draft cache. */
#include "../q36.c"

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
                            .ssd_streaming=true,.context_size=Q36_CONTEXT_MAX};
    q36_engine *e;
    q36_session *s;
    char err[256]={0},line[8192];
    require(n>0 && n<Q36_CONTEXT_MAX,"invalid generation length");
    require(!q36_engine_open(&e,&opt) && e->nc && !q36_session_create(&s,e,Q36_CONTEXT_MAX),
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
        require(t.len && t.len+n<=Q36_CONTEXT_MAX,"invalid prompt length");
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
    q36_tensor *eh,*enorm,*hnorm;
    nc_gpu *g;
    q36_gpu_tensor *slice[8];
    float logits[NC_VOCAB];
} draft;

static void stage(q36_model *m,q36_tensor *t,bool packed) {
    require(packed ? q36_gpu_inkling_cache(m->map,m->size,t->abs_offset,t->bytes,t->type,t->dim[0])
                   : q36_gpu_cache_model_range(m->map,m->size,t->abs_offset,t->bytes,NULL),
            "stage draft weights");
}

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
    e->nc=xcalloc(1,sizeof(nc_weights));
    e->prefill_cap_override=NC_TILE;
    e->backend=Q36_BACKEND_VULKAN;
    q36_model *m=&e->model;
    model_open(m,path,true);
    config_expect_string("general.architecture",required_string(m,"general.architecture"),"nemochonk");
    require(required_u32(m,"nemochonk.nextn_predict_layers")==1 &&
            required_u32(m,"nemochonk.block_count")==NC_L+1,"expected one MTP layer");
    q36_layer_weights *l=e->weights.layer;
    l->kind=Q36_LAYER_FULL_ATTN;
    nc_layer *a=e->nc->layer;
    q36_tensor *u=required_tensor(m,"blk.40.ffn_up_exps.weight");
    bool ref=u->type==Q36_TENSOR_MXFP4;
    unsigned w=u->dim[1];
    require((w==NC_F || (!ref && (w==3584 || w==2048 || w==1536 || w==1280 || w==1024))) &&
            m->n_tensors==(ref ? 29u : 27u),"unexpected draft layout");
    int q=ref ? Q36_TENSOR_BF16 : Q36_TENSOR_Q8_0;
    int big=w==3584 ? Q36_TENSOR_Q4_K : q;
    if (!ref) {
        require(required_u32(m,"quarkstar.mtp.shared_tables")==1 &&
                required_u32(m,"quarkstar.mtp.shared_feed_forward_length")==NC_F,
                "expected shared-table draft");
    }
    int bank=ref ? Q36_TENSOR_MXFP4 : Q36_TENSOR_IQ2_XXS;
#define T(k,t,x,y) nc_tensor(m,NC_L,k ".weight",t,x,y,0)
#define V(k,x) T(k,Q36_TENSOR_F32,x,0)
#define B(k,x) nc_tensor(m,NC_L,k ".bias",Q36_TENSOR_F32,x,0,0)
    d->eh=T("nextn.eh_proj",q,2*NC_D,NC_D);
    d->enorm=V("nextn.enorm",NC_D);
    d->hnorm=V("nextn.hnorm",NC_D);
    e->weights.output_norm=V("nextn.shared_head_norm",NC_D);
    l->attn_norm=V("attn_norm",NC_D);
    l->attn_q=T("attn_q",q,NC_D,NC_Q);
    l->attn_k=T("attn_k",q,NC_D,NC_HD);
    l->attn_v=T("attn_v",q,NC_D,NC_HD);
    l->attn_output=T("attn_output",big,NC_Q,NC_D);
    l->indexer_k_proj=T("indexer.attn_k",q,NC_D,NC_ID);
    l->indexer_q_proj=T("indexer.attn_q_b",q,NC_D,NC_IH*NC_ID);
    a->index_proj=T("indexer.proj",Q36_TENSOR_F32,NC_D,NC_IH);
    l->indexer_q_norm=V("indexer.q_norm",NC_D);
    l->indexer_k_norm=V("indexer.k_norm",NC_ID);
    a->index_q_bias=B("indexer.q_norm",NC_D);
    a->index_k_bias=B("indexer.k_norm",NC_ID);
    l->ffn_norm=V("ffn_norm",NC_D);
    a->pre_norm=V("ffn_pre_exp_norm",NC_D);
    a->bias=B("exp_probs_b",NC_E);
    a->down=T("ffn_latent_down",q,NC_D,NC_LATENT);
    a->up=T("ffn_latent_up",q,NC_LATENT,NC_D);
    a->norm=V("ffn_routed_norm",NC_LATENT);
    l->ffn_gate_inp=T("ffn_gate_inp",Q36_TENSOR_F32,NC_D,NC_E);
    l->ffn_up_exps=nc_tensor(m,NC_L,"ffn_up_exps.weight",bank,NC_LATENT,w,NC_E);
    l->ffn_down_exps=nc_tensor(m,NC_L,"ffn_down_exps.weight",bank,w,NC_LATENT,NC_E);
    l->ffn_up_shexp=T("ffn_up_shexp",w==NC_F ? q : Q36_TENSOR_Q4_K,NC_D,NC_F);
    l->ffn_down_shexp=T("ffn_down_shexp",big,NC_F,NC_D);
#undef T
#undef V
#undef B
    require(q36_gpu_init() && q36_gpu_nc_grouped(),"initialize BC-250 kernels");
    d->g=nc_gpu_create(e,Q36_CONTEXT_MAX);
    require(d->g!=NULL,"allocate draft cache");
    nc_select_row(d->g,0);
    /* Plan the actual upload sizes. A default 512 MiB arena hides most
     * of the memory saved by pruning an already compact draft. */
    q36_tensor *block[29];
    uint64_t sizes[29];
    unsigned count=0;
    for (unsigned i=0;i<m->n_tensors;i++) {
        q36_tensor *t=m->tensors+i;
        if (t->name.len<7 || strncmp(t->name.ptr,"blk.40.",7)) continue;
        block[count]=t;
        sizes[count++]=t->bytes;
    }
    require(count==27 && q36_gpu_plan_extra_weights(sizes,count),"plan draft weights");
    for (unsigned i=0;i<count;i++) {
        q36_tensor *t=block[i];
        stage(m,t,t!=d->eh && (t->type==Q36_TENSOR_Q8_0 || t->type==Q36_TENSOR_Q4_K));
    }
    if (!ref) {
        check_bank(d,l->ffn_up_exps,false);
        check_bank(d,l->ffn_down_exps,true);
    }
    bool own=!strcmp(target,"-");
    if (own) {
        require(ref,"compressed heads require shared tables");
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
    if (!own) stage(m,out,true);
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
    nc_layer *a=e->nc->layer;
    q36_layer_weights *l=e->weights.layer;
    q36_tensor *u=l->ffn_up_exps,*v=l->ffn_down_exps;
    unsigned width=u->dim[1];
    nc_gpu *g=d->g;
    nc_row *r=g->row;
    float x[2*NC_D];
#define DO(f) require((f),#f)
#define F(t) ((const float *)(m->map+(t)->abs_offset))
#define W(t) nc_weight(e,t)
#define RMS(dst,src,t) DO(q36_gpu_rms_norm_weight_rows_tensor(dst,src,m->map,m->size,(t)->abs_offset,NC_D,1,NC_EPS))
#define MM(t,src,dst) DO(nc_gpu_mm(e,g,t,src,dst,1))
#define ADD() DO(q36_gpu_nc_op(NC_ADD,NC_D/128,1,1,1,g->gate,g->y,NULL,NULL,NULL))
    DO(q36_tensor_row_to_float(&target->model,target->weights.token_embd,row->token,x,NC_D));
    q36_ref_rms_norm(x,x,F(d->enorm),NC_D,NC_EPS);
    q36_ref_rms_norm(x+NC_D,row->h,F(d->hnorm),NC_D,NC_EPS);
    DO(q36_gpu_tensor_write(g->x,0,x,sizeof(x)));
    DO(q36_gpu_begin_commands());
    DO(q36_gpu_tensor_matmul_scaled(m,d->eh,g->x,g->gate,2*NC_D,NC_D,1,1));
    RMS(g->x,g->gate,l->attn_norm);
    DO(nc_gpu_mqa(e,g,0,row->pos,1));
    if (row->label<0) {
        DO(q36_gpu_end_commands());
        return -1;
    }
    RMS(g->shortcut,g->gate,a->pre_norm);
    ADD();
    RMS(g->x,g->gate,l->ffn_norm);
    MM(l->ffn_up_shexp,g->x,g->mid);
    DO(q36_gpu_nc_op(NC_ACT,NC_F/128,1,0,0,g->mid,NULL,NULL,NULL,NULL));
    MM(l->ffn_down_shexp,g->mid,g->y);
    MM(l->ffn_gate_inp,g->shortcut,r->router);
    MM(a->down,g->shortcut,g->latent);
    DO(q36_gpu_nc_op(NC_ROUTE,1,1,0,NC_SCALE,r->router,r->predict,W(a->bias),NULL,NULL));
    if (u->type==Q36_TENSOR_MXFP4) {
        DO(q36_gpu_nc_op(NC_MXFP4,width,NC_USED,NC_LATENT,0,g->scores,g->latent,W(u),r->predict,NULL));
        DO(q36_gpu_nc_op(NC_ACT,NC_USED*width/128,1,0,0,g->scores,NULL,NULL,NULL,NULL));
        DO(q36_gpu_nc_op(NC_MXFP4,NC_LATENT,NC_USED,width,0,r->outputs,g->scores,W(v),r->predict,NULL));
    } else {
        q36_gpu_nc_batch b={.n=NC_USED,.group=1};
        DO(q36_gpu_nc_latent_q8(r->latentq,g->latent,1,NC_LATENT_Q));
        DO(q36_gpu_nc_expert(g->scores,r->latentq,W(u),0,u->type,NC_LATENT,width,r->predict,1,&b));
        DO(q36_gpu_nc_act_q8(g->mid,g->scores,NC_USED*width,NULL));
        DO(q36_gpu_nc_expert(r->outputs,g->mid,W(v),0,v->type,width,NC_LATENT,r->predict,1,&b));
    }
    DO(nc_combine(e,g,a,r,1));
    ADD();
    RMS(g->x,g->gate,e->weights.output_norm);
    q36_tensor *out=target->weights.output;
    if (target!=e) DO(nc_gpu_mm(target,g,out,g->x,g->logits,1));
    else for (unsigned i=0;i<8;i++)
        DO(q36_gpu_matmul_bf16_scaled_tensor(d->slice[i],m->map,m->size,
           out->abs_offset+i*(out->bytes/8),NC_D,NC_VOCAB/8,g->x,1,1));
    DO(q36_gpu_end_commands());
    DO(q36_gpu_tensor_read(g->logits,0,d->logits,sizeof(d->logits)));
    DO(q36_all_finite(d->logits,NC_VOCAB));
    return sample_argmax(d->logits,NC_VOCAB);
#undef F
#undef W
#undef RMS
#undef MM
#undef ADD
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
        require(bytes==sizeof(row) && row.pos<Q36_CONTEXT_MAX && row.token<NC_VOCAB &&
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
