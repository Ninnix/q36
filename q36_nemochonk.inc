typedef struct {
    float conv[3][NC_CONV];
    float state[NC_G][NC_V][NC_K];
} nc_recurrent;

typedef struct {
    q36_full_attn_cache kv;
    uint16_t *index;
} nc_sparse;

typedef struct {
    nc_recurrent rec[NC_L-NC_SPARSE];
    nc_sparse sparse[NC_SPARSE];
    unsigned cap;
} nc_state;

static void nc_reset(nc_state *st) {
    memset(st->rec,0,sizeof(st->rec));
    for (int i=0;i<NC_SPARSE;i++) st->sparse[i].kv.len=0;
}

static void nc_free(nc_state *st) {
    for (int i=0;i<NC_SPARSE;i++) {
        free(st->sparse[i].kv.k);
        free(st->sparse[i].kv.v);
        free(st->sparse[i].index);
    }
    free(st);
}

static bool nc_reserve(q36_session *s,unsigned need) {
    nc_state *st=s->runtime;
    if (need<=st->cap) return true;
    unsigned cap=st->cap ? st->cap : 64;
    if (cap>(unsigned)s->ctx_size) cap=s->ctx_size;
    cap=q36_kv_next_cap(cap,need,s->ctx_size);
    if (!cap) return false;
    for (int i=0;i<NC_SPARSE;i++) {
        nc_sparse *a=st->sparse+i;
        q36_full_attn_cache *c=&a->kv;
        c->type_k=c->type_v=Q36_KV_CACHE_F16;
        c->k_row_bytes=c->v_row_bytes=NC_HD*sizeof(uint16_t);
        c->k=xrealloc(c->k,(size_t)cap*c->k_row_bytes);
        c->v=xrealloc(c->v,(size_t)cap*c->v_row_bytes);
        a->index=xrealloc(a->index,(size_t)cap*NC_ID*sizeof(uint16_t));
        c->cap=cap;
    }
    st->cap=cap;
    return true;
}

#define W(t) ((const float *)(e->model.map+(t)->abs_offset))
#define MM(t,x,y) if (!q36_tensor_matvec(e,t,x,y,NULL,(t)->dim[0],(t)->dim[1])) return false

static float nc_dot3(const float *w,const float *x) {
    return fmaf(w[2],x[2],fmaf(w[1],x[1],w[0]*x[0]));
}

static void nc_read(const q36_engine *e,float *x,const float *streams,
                    const q36_tensor *read,const q36_tensor *norm) {
    for (int j=0;j<NC_D;j++) x[j]=nc_dot3(W(read),streams+3*j);
    q36_ref_rms_norm(x,x,W(norm),NC_D,NC_EPS);
}

static void nc_write(const q36_engine *e,float *streams,const nc_hc *hc,const float *x) {
    for (int j=0;j<NC_D;j++,streams+=3) {
        float y[3];
        for (int i=0;i<3;i++) y[i]=nc_dot3(W(hc->mix)+3*i,streams)+W(hc->write)[i]*x[j];
        memcpy(streams,y,sizeof(y));
    }
}

/* The three rank-one updates share a decay and one readout. The GGUF
 * groups all heads of each update together, including the beta rows. */
static void nc_delta(float state[NC_V][NC_K],const float *q,const float *k,
                     const float *v,const float *beta,float decay,float *out) {
    for (int j=0;j<NC_V;j++) {
        float *row=state[j];
        for (int i=0;i<NC_K;i++) row[i]*=decay;
        for (int u=0;u<3;u++) {
            const float *key=k+u*NC_G*NC_K;
            float d=(v[u*NC_INNER+j]-q36_dot_f32_strided(row,1,key,NC_K))*beta[u*NC_G];
            for (int i=0;i<NC_K;i++) row[i]=fmaf(d,key[i],row[i]);
        }
        out[j]=q36_dot_f32_strided(row,1,q,NC_K)*(1.0f/sqrtf(NC_K));
    }
}

static bool nc_gdp(const q36_engine *e,const q36_layer_weights *l,nc_recurrent *r,
                   const float *x,unsigned pos,float *out) {
    float q[NC_CONV],alpha[NC_G],beta[3*NC_G],gate[NC_INNER],y[NC_INNER];
    float *k=q+NC_G*NC_K,*v=k+3*NC_G*NC_K;
    MM(l->attn_q,x,q);
    MM(l->attn_k,x,k);
    MM(l->attn_v,x,v);
    MM(l->attn_gate,x,gate);
    MM(l->ssm_alpha,x,alpha);
    MM(l->ssm_beta,x,beta);
    const float *w=W(l->ssm_conv1d);
    float *a=r->conv[pos%3], *b=r->conv[(pos+1)%3], *c=r->conv[(pos+2)%3];
    for (int i=0;i<NC_CONV;i++,w+=4) {
        float t=a[i]*w[0]+b[i]*w[1]+c[i]*w[2]+q[i]*w[3];
        a[i]=q[i];
        q[i]=q36_siluf(t);
    }
    for (int h=0;h<4*NC_G;h++) q36_l2_norm(q+h*NC_K,NC_K,1e-6f);
    for (int h=0;h<3*NC_G;h++) beta[h]=q36_sigmoidf(beta[h]);
    for (int h=0;h<NC_G;h++) {
        float decay=expf(W(l->ssm_a)[h]*q36_softplusf(alpha[h]+W(l->ssm_dt)[h]));
        int off=h*NC_V;
        nc_delta(r->state[h],q+h*NC_K,k+h*NC_K,v+off,beta+h,decay,y+off);
        for (int i=off;i<off+NC_V;i++) y[i]*=q36_siluf(gate[i]);
        q36_ref_rms_norm(y+off,y+off,W(l->ssm_norm)+off,NC_V,NC_EPS);
    }
    MM(l->attn_output,y,out);
    return true;
}

static void nc_layer_norm(float *dst,const float *x,const float *w,const float *b,int n) {
    double sum=0;
    for (int i=0;i<n;i++) sum+=x[i];
    float mean=(float)sum/n;
    sum=0;
    for (int i=0;i<n;i+=8) {
        float sq[8];
        for (int j=0;j<8;j++) {
            float d=x[i+j]-mean;
            dst[i+j]=d;
            sq[j]=d*d;
        }
        sum+=q36_sum8(sq);
    }
    float inv=1.0f/sqrtf((float)(sum/n)+NC_INDEX_EPS);
    for (int i=0;i<n;i++) dst[i]=(dst[i]*inv)*w[i]+b[i];
}

typedef struct {
    float score;
    int32_t pos;
} nc_hit;

static bool nc_worse(nc_hit a,nc_hit b) {
    return a.score<b.score || (a.score==b.score && a.pos>b.pos);
}

static int nc_position_cmp(const void *a,const void *b) {
    return *(const int32_t *)a-*(const int32_t *)b;
}

/* Keep only the best 2048 positions, then gather them in causal order.
 * No prefix pooling and no context-sized score buffer. */
static void nc_select(const uint16_t *index,unsigned n,const float *q,
                      const float *weights,int32_t *selected) {
    if (n<=NC_TOP) {
        for (unsigned j=0;j<n;j++) selected[j]=j;
        return;
    }
    nc_hit heap[NC_TOP];
    for (unsigned t=0;t<n;t++,index+=NC_ID) {
        float key[NC_ID],score=0;
        for (int j=0;j<NC_ID;j++) key[j]=q36_f16_to_f32(index[j]);
        for (int h=0;h<NC_IH;h++) {
            float dot=q36_dot_f32_strided(q+h*NC_ID,1,key,NC_ID);
            score+=fmaxf(0,dot)*weights[h];
        }
        nc_hit hit={score,(int32_t)t};
        unsigned i=0;
        if (t<NC_TOP) {
            i=t;
            while (i && nc_worse(hit,heap[(i-1)/2])) {
                heap[i]=heap[(i-1)/2];
                i=(i-1)/2;
            }
        } else {
            if (!nc_worse(heap[0],hit)) continue;
            while (2*i+1<NC_TOP) {
                unsigned j=2*i+1;
                if (j+1<NC_TOP && nc_worse(heap[j+1],heap[j])) j++;
                if (!nc_worse(heap[j],hit)) break;
                heap[i]=heap[j];
                i=j;
            }
        }
        heap[i]=hit;
    }
    for (int j=0;j<NC_TOP;j++) selected[j]=heap[j].pos;
    qsort(selected,NC_TOP,sizeof(*selected),nc_position_cmp);
}

static bool nc_mqa(const q36_engine *e,const q36_layer_weights *l,const nc_layer *a,
                   nc_sparse *s,const float *x,unsigned pos,float *out) {
    float q[NC_Q],k[NC_HD],v[NC_HD],key[NC_ID],scores[NC_TOP],att[NC_Q];
    int32_t selected[NC_TOP];
    MM(l->attn_q,x,q);
    MM(l->attn_k,x,k);
    MM(l->attn_v,x,v);
    q36_full_attn_cache_store(&s->kv,pos,k,v);
    MM(l->indexer_k_proj,x,key);
    nc_layer_norm(key,key,W(l->indexer_k_norm),W(a->index_k_bias),NC_ID);
    for (int j=0;j<NC_ID;j++) s->index[(size_t)pos*NC_ID+j]=q36_f32_to_f16(key[j]);
    q36_full_attn_cache view=s->kv;
    if (pos>=NC_TOP) {
        float norm[NC_D],query[NC_IH*NC_ID],weights[NC_IH];
        nc_layer_norm(norm,x,W(l->indexer_q_norm),W(a->index_q_bias),NC_D);
        MM(l->indexer_q_proj,norm,query);
        MM(a->index_proj,x,weights);
        for (int h=0;h<NC_IH;h++) weights[h]*=1.0f/sqrtf(NC_ID*NC_IH);
        nc_select(s->index,pos+1,query,weights,selected);
        view.len=NC_TOP;
    }
    for (int h=0;h<NC_H;h++)
        q36_full_attn_head(att+h*NC_HD,scores,&view,q+h*NC_HD,NULL,h,pos,NULL,
                           pos>=NC_TOP ? selected : NULL);
    MM(l->attn_output,att,out);
    return true;
}

static void nc_activate(float *x,int n) {
    for (int i=0;i<n;i++) {
        float v=x[i]>0 ? 16*tanhf(x[i]/16) : 0;
        x[i]=v*v;
    }
}

static void nc_route(const float *logits,const float *bias,uint32_t *ids,float *weights) {
    float prob[NC_E],rank[NC_E];
    for (int i=0;i<NC_E;i++) {
        prob[i]=q36_sigmoidf(logits[i]);
        rank[i]=prob[i]+bias[i];
    }
    q36_topk_indices(rank,NC_E,NC_USED,ids,weights);
    double sum=0;
    for (int i=0;i<NC_USED;i++) sum+=prob[ids[i]];
    float denom=fmaxf(sum,0x1p-14f);
    for (int i=0;i<NC_USED;i++) weights[i]=prob[ids[i]]/denom*NC_SCALE;
}

static bool nc_ffn(const q36_engine *e,const q36_layer_weights *l,const nc_layer *a,
                   const float *x,const float *shortcut,float *out) {
    float mid[NC_DENSE];
    MM(l->ffn_up_shexp,x,mid);
    nc_activate(mid,l->ffn_up_shexp->dim[1]);
    MM(l->ffn_down_shexp,mid,out);
    if (!a->shortcut) return true;

    float logits[NC_E],weights[NC_USED],latent[NC_LATENT],expert[NC_LATENT],sum[NC_LATENT]={0};
    uint32_t ids[NC_USED];
    MM(l->ffn_gate_inp,shortcut,logits);
    nc_route(logits,W(a->bias),ids,weights);
    MM(a->down,shortcut,latent);
    for (int i=0;i<NC_USED;i++) {
        if (!q36_tensor_expert_matvec(e,l->ffn_up_exps,ids[i],latent,mid,NULL,NC_LATENT,NC_F)) return false;
        nc_activate(mid,NC_F);
        if (!q36_tensor_expert_matvec(e,l->ffn_down_exps,ids[i],mid,expert,NULL,NC_F,NC_LATENT)) return false;
        for (int j=0;j<NC_LATENT;j++) sum[j]+=weights[i]*expert[j];
    }
    q36_ref_rms_norm(sum,sum,W(a->norm),NC_LATENT,NC_EPS);
    MM(a->up,sum,mid);
    for (int j=0;j<NC_D;j++) out[j]+=mid[j];
    return true;
}

static bool nc_forward(q36_session *s,int token,unsigned pos,bool logits) {
    q36_engine *e=s->engine;
    nc_state *st=s->runtime;
    float streams[3*NC_D],x[NC_D],shortcut[NC_D],y[NC_D];
    int rec=0,sparse=0;
    if (pos>=st->cap || !q36_embed_token(e,token,x)) return false;
    for (int j=0;j<NC_D;j++) streams[3*j]=streams[3*j+1]=streams[3*j+2]=x[j];
    for (int i=0;i<NC_L;i++) {
        const q36_layer_weights *l=&e->weights.layer[i];
        const nc_layer *a=&e->nc->layer[i];
        nc_read(e,x,streams,a->attn.read,l->attn_norm);
        if (!q36_dump_activation_cpu(s,Q36_DUMP_ATTN_NORM,i,x)) return false;
        /* The routed branch reads the original streams. Only the shared
         * expert reads the streams updated by this block's mixer. */
        if (a->shortcut) nc_read(e,shortcut,streams,a->shortcut,a->pre_norm);
        if (l->kind==Q36_LAYER_RECURRENT) {
            if (!nc_gdp(e,l,&st->rec[rec++],x,pos,y)) return false;
        } else if (!nc_mqa(e,l,a,&st->sparse[sparse++],x,pos,y)) return false;
        if (!q36_dump_activation_cpu(s,Q36_DUMP_ATTN_OUT,i,y)) return false;
        nc_write(e,streams,&a->attn,y);
        if (!l->ffn_norm) continue;
        nc_read(e,x,streams,a->ffn.read,l->ffn_norm);
        if (!q36_dump_activation_cpu(s,Q36_DUMP_FFN_NORM,i,x) ||
            !nc_ffn(e,l,a,x,shortcut,y) ||
            !q36_dump_activation_cpu(s,Q36_DUMP_FFN_OUT,i,y)) return false;
        nc_write(e,streams,&a->ffn,y);
    }
    if (logits) {
        nc_read(e,x,streams,e->nc->head,e->weights.output_norm);
        if (!q36_dump_activation_cpu(s,Q36_DUMP_OUTPUT_NORM,NC_L-1,x)) return false;
        MM(e->weights.output,x,s->logits);
        if (!q36_all_finite(s->logits,NC_VOCAB)) return false;
    }
    s->logits_host_valid=logits;
    return true;
}
#undef MM
#undef W
