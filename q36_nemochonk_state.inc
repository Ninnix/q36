/* Store only the committed frontier. A saved stage has no speculative
 * bank, unused KV tail or cached experts. Both Vulkan layouts use the
 * same layer order, so a change of pipeline split needs no conversion. */
typedef struct {
    FILE *fp;
    unsigned char *ptr;
    uint64_t left;
    bool load;
} nc_stream;

static int nc_transfer(void *ud,void *data,size_t bytes) {
    nc_stream *st=ud;
    if (!data || bytes>st->left) return 1;
    if (st->fp) {
        size_t n=st->load ? fread(data,1,bytes,st->fp) : fwrite(data,1,bytes,st->fp);
        if (n!=bytes) return 1;
    } else {
        if (st->load) memcpy(data,st->ptr,bytes);
        else memcpy(st->ptr,data,bytes);
        st->ptr+=bytes;
    }
    st->left-=bytes;
    return 0;
}

static uint64_t nc_model_key(q36_engine *e) {
    uint64_t key=__atomic_load_n(&e->nc->key,__ATOMIC_RELAXED);
    if (!key) {
        key=q36_model_fingerprint(&e->model,false);
        __atomic_store_n(&e->nc->key,key,__ATOMIC_RELAXED);
    }
    return key;
}

static uint64_t nc_snapshot_size(unsigned pos,bool gpu,bool draft) {
    uint64_t n=sizeof(q36_payload_header)+3*sizeof(uint64_t)+(pos+NC_VOCAB)*4ull;
    n+=(NC_L-NC_SPARSE)*(uint64_t)NC_REC*4;
    n+=(uint64_t)NC_SPARSE*pos*(gpu ? NC_FP8_ROW : 2*NC_ROW);
    if (draft) n+=NC_D*4+(uint64_t)(pos-1)*NC_FP8_ROW;
    return n;
}

static uint64_t nc_save_size(const q36_session *s) {
    if (!s->engine || !s->engine->nc || !s->checkpoint_valid || !s->checkpoint.len || s->vision_state ||
        (!s->logits_host_valid && !s->gpu_top2_valid) ||
        (s->dist && !q36_dist_nano_ready(s->dist))) return 0;
    return nc_snapshot_size(s->checkpoint.len,s->engine->backend==Q36_BACKEND_VULKAN,
                            s->engine->nc_draft!=NULL);
}

#if !defined(Q36_NO_GPU) && !defined(Q36_METAL)
static int nc_transfer_kv(q36_gpu_tensor *t,unsigned rows,q36_state_io io,void *ud) {
    uint64_t bytes=(uint64_t)rows*NC_FP8_ROW;
    for (uint64_t off=0;off<bytes;) {
        uint64_t n=bytes-off;
        void *ptr=q36_gpu_kv_span(t,off,&n);
        if (!ptr || !n || io(ud,ptr,n)) return 1;
        off+=n;
    }
    return 0;
}
#endif

int q36_session_nano_state(q36_session *s,unsigned pos,bool load,q36_state_io io,void *ud) {
#if !defined(Q36_NO_GPU) && !defined(Q36_METAL)
    q36_engine *e=s->engine;
    if (!e->nc || e->backend!=Q36_BACKEND_VULKAN || !pos || pos>=(unsigned)s->ctx_size) return 1;
    nc_gpu *g=s->runtime;
    if (load) {
        if (!nc_grow_kv(g,pos,s->ctx_size)) return 1;
        if (g->cache && g->cache->arena==g->arena) nc_release_spare(g->cache);
        g->reset=false;
        g->trial=g->pending=g->undo=g->bank=0;
        g->frontier=g->draft ? pos : 0;
        s->slice_pos=e->ssd_streaming ? 0 : pos;
    } else if (pos>g->kv_rows || g->reset || (!e->ssd_streaming && s->slice_pos!=pos) ||
               (g->draft && g->frontier!=pos)) return 1;

    for (unsigned i=e->layer_start;i<=e->layer_end;i++) {
        if (g->kv[i]) {
            if (nc_transfer_kv(g->kv[i],pos,io,ud)) return 1;
        } else {
            float *state=q36_gpu_tensor_contents(g->state[i]);
            float *history=q36_gpu_tensor_contents(g->history[i]);
            if (!state || !history || io(ud,state+g->bank*NC_INNER*NC_K,NC_INNER*NC_K*4)) return 1;
            /* Put the live convolution window in chronological order. */
            for (unsigned j=0;j<3;j++)
                if (io(ud,history+((pos+j)%(g->banks+2))*NC_CONV,NC_CONV*4)) return 1;
        }
    }
    return 0;
#else
    (void)s; (void)pos; (void)load; (void)io; (void)ud;
    return 1;
#endif
}

static int nc_snapshot_layers(q36_session *s,nc_stream *st,unsigned pos) {
    if (s->engine->backend==Q36_BACKEND_CPU) {
        nc_state *c=s->runtime;
        if (st->load && !nc_reserve(s,pos)) return 1;
        if (pos>c->cap || nc_transfer(st,c->rec,sizeof(c->rec))) return 1;
        for (unsigned i=0;i<NC_SPARSE;i++) {
            nc_sparse *a=c->sparse+i;
            if (nc_transfer(st,a->kv.k,pos*NC_HD*2) || nc_transfer(st,a->kv.v,pos*NC_HD*2) ||
                nc_transfer(st,a->index,pos*NC_ID*2)) return 1;
            if (st->load) a->kv.len=pos;
        }
        return 0;
    }
#if !defined(Q36_NO_GPU) && !defined(Q36_METAL)
    nc_gpu *g=s->runtime;
    if (q36_session_nano_state(s,pos,st->load,nc_transfer,st)) return 1;
    uint64_t tail=g->draft ? NC_D*4+(uint64_t)(pos-1)*NC_FP8_ROW : 0;
    if (s->dist && (st->left<tail ||
        q36_dist_nano_state(s->dist,s,pos,st->load,st->left-tail,nc_transfer,st))) return 1;
    if (g->draft && (nc_transfer(st,g->last,NC_D*4) ||
        nc_transfer_kv(g->draft->kv[0],pos-1,nc_transfer,st))) return 1;
    return 0;
#else
    return 1;
#endif
}

static int nc_snapshot_save(q36_session *s,nc_stream st,char *err,size_t errlen) {
    q36_engine *e=s->engine;
    unsigned pos=s->checkpoint.len;
    q36_payload_header h={Q36_PAYLOAD_MAGIC,Q36_PAYLOAD_VERSION_NANO,pos};
    uint64_t meta[]={nc_model_key(e),e->nc_draft ? nc_model_key(e->nc_draft) : 0,
                     e->backend==Q36_BACKEND_VULKAN};
    if (!q36_session_ensure_logits_host(s) || nc_transfer(&st,&h,sizeof(h)) ||
        nc_transfer(&st,meta,sizeof(meta)) || nc_transfer(&st,s->checkpoint.v,pos*4) ||
        nc_transfer(&st,s->logits,NC_VOCAB*4) || nc_snapshot_layers(s,&st,pos) || st.left) {
        q36_payload_set_err(err,errlen,"could not save NemoChonk state");
        return 1;
    }
    return 0;
}

static int nc_snapshot_load(q36_session *s,unsigned pos,nc_stream st,
                            q36_tokens *replay,char *err,size_t errlen) {
    q36_engine *e=s->engine;
    uint64_t len=st.left+sizeof(q36_payload_header),meta[3];
    if (!e->nc || !pos || pos>=(unsigned)s->ctx_size || nc_transfer(&st,meta,sizeof(meta)) ||
        meta[0]!=nc_model_key(e) || meta[2]>1 || (!meta[2] && meta[1]) ||
        len!=nc_snapshot_size(pos,meta[2],meta[1]!=0)) {
        q36_payload_set_err(err,errlen,"incompatible NemoChonk checkpoint");
        return 1;
    }
    q36_tokens t={.v=xmalloc(pos*4),.len=pos,.cap=pos};
    if (nc_transfer(&st,t.v,pos*4)) goto fail;
    for (unsigned i=0;i<pos;i++) if ((unsigned)t.v[i]>=NC_VOCAB) goto fail;
    if (e->autotomy && !q36_session_reserve_kv(s,pos,0)) goto fail;
    /* A different draft or CPU/Vulkan switch requires a new cache.
     * Preserve the exact input tokens across that transition. */
    if (meta[2]!=(e->backend==Q36_BACKEND_VULKAN) ||
        meta[1]!=(e->nc_draft ? nc_model_key(e->nc_draft) : 0)) {
        if (st.fp && (fseeko(st.fp,st.left-1,SEEK_CUR) || fgetc(st.fp)==EOF)) goto fail;
        if (replay) {
            q36_tokens_free(replay);
            *replay=t;
            return 0;
        }
        q36_session_invalidate(s);
        int rc=q36_session_sync(s,&t,err,errlen);
        q36_tokens_free(&t);
        return rc;
    }
    q36_session_invalidate(s);
    if (nc_transfer(&st,s->logits,NC_VOCAB*4) || !q36_all_finite(s->logits,NC_VOCAB) ||
        nc_snapshot_layers(s,&st,pos) || st.left) {
        q36_session_invalidate(s);
        goto fail;
    }
    q36_tokens_free(&s->checkpoint);
    s->checkpoint=t;
    s->checkpoint_valid=s->logits_host_valid=true;
    s->gpu_top2_valid=false;
    return 0;
fail:
    q36_tokens_free(&t);
    q36_payload_set_err(err,errlen,"invalid or incomplete NemoChonk checkpoint");
    return 1;
}
