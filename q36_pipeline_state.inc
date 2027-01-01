/* Each board describes its own live tensors. The coordinator stores the
 * token tape first so a different split or draft can request explicit
 * replay without touching either board's KV. */
#if !defined(Q36_NO_GPU) && !defined(Q36_METAL)
typedef struct {
    uint64_t model, engram, steering;
    q36_slice_info local, remote;
} pipeline_header;

typedef struct {
    int32_t ple[3];
    uint32_t misses, pause;
} pipeline_history;

static unsigned pipeline_qwen3_tensors(q36_engine *e,q36_vulkan_runtime *rt,unsigned rows,
                                        q36_gpu_tensor **t,uint64_t *bytes) {
    unsigned n=0;
    for (unsigned i=e->layer_start;i<=e->layer_end;i++) {
        if (q36_layer_is_full_attention(i)) {
            q36_vulkan_full_attn_cache *c=rt->full+i;
            t[n]=c->k; bytes[n++]=q36_full_k_bytes(rows,c->type_k);
            t[n]=c->v; bytes[n++]=q36_full_v_bytes(rows,c->type_v);
        } else {
            q36_vulkan_recurrent_cache *c=rt->recurrent+i;
            t[n]=c->conv; bytes[n++]=q36_recurrent_conv_bytes();
            t[n]=c->state; bytes[n++]=q36_gpu_tensor_bytes(c->state);
        }
    }
    if (rt->mtp_enabled) {
        q36_vulkan_full_attn_cache *c=&rt->mtp_full;
        t[n]=c->k; bytes[n++]=q36_full_k_bytes(rows,c->type_k);
        t[n]=c->v; bytes[n++]=q36_full_v_bytes(rows,c->type_v);
        t[n]=rt->last_h; bytes[n++]=(uint64_t)Q36_N_EMBD*sizeof(float);
    }
    return n;
}
#endif

/* A size query must also work on a fresh session with no KV allocated
 * beyond the initial capacity. Only a load may grow or reset the slice. */
int q36_session_qwen_state(q36_session *s,unsigned pos,bool load,q36_slice_info *info,
                           q36_state_io io,void *ud) {
#if !defined(Q36_NO_GPU) && !defined(Q36_METAL)
    q36_engine *e=s->engine;
    bool q4=q36_variant_is_qwen4(e->variant);
    if ((!q4 && !q36_engine_uses_qwen3_runtime(e)) || e->backend!=Q36_BACKEND_VULKAN ||
        !pos || pos>=(unsigned)s->ctx_size || s->slice_spec_active) return 1;
    q36_q4_state *st=q4 ? s->runtime : NULL;
    if (io && load) {
        if (st) q36_q4_gpu_ple_discard(st->gpu);
        q36_session_invalidate(s);
        if (!q36_session_reserve_kv(s,pos,0) || (st && !q36_q4_gpu_reserve(st->gpu,st->cap,0))) return 1;
    } else if (io && (pos!=s->slice_pos || s->vision_state)) return 1;

    q36_gpu_tensor *t[QWEN4_DISK_TENSORS];
    uint64_t bytes[QWEN4_DISK_TENSORS];
    unsigned n, format;
    if (st) {
        q36_q4_gpu *g=st->gpu;
        format=qwen4_disk_layout(g);
        n=qwen4_disk_tensors(g,pos,pos-1,t,bytes);
    } else {
        q36_vulkan_runtime *rt=s->runtime;
        format=rt->recur_state_f16 | (rt->mtp_enabled<<1);
        n=pipeline_qwen3_tensors(e,rt,pos,t,bytes);
    }
    if (!io) {
        uint64_t layout[]={e->variant,e->layer_start,e->layer_end,e->cache_type_k,
            e->cache_type_v,format,e->distributed.mtp_worker,
            !q4 && e->mtp_ready && !e->mtp_embedded ? q36_model_fingerprint(&e->mtp_model,false) : 0};
        info->layout=hash_bytes(layout,sizeof(layout));
        info->bytes=st ? sizeof(pipeline_history) : 0;
        for (unsigned i=0;i<n;i++) info->bytes+=bytes[i];
        return 0;
    }
    if (st) {
        q36_q4_gpu *g=st->gpu;
        q36_q4_mtp_gpu *d=g->mtp;
        if (!load && d && d->hidden && d->cached!=pos-1) return 1;
        pipeline_history h={{st->ple_prev[0],st->ple_prev[1],st->ple_prev[2]},
                            d ? d->misses : 0,d ? d->pause : 0};
        if (io(ud,&h,sizeof(h))) return 1;
        if (load) {
            for (unsigned i=0;i<3;i++) {
                if ((unsigned)h.ple[i]>=Q36_N_VOCAB) return 1;
                st->ple_prev[i]=h.ple[i];
            }
            if (d) {
                d->cached=d->hidden ? pos-1 : 0;
                d->misses=h.misses;
                d->pause=h.pause;
            }
        }
    }
    for (unsigned i=0;i<n;i++) {
        if (!t[i] || bytes[i]>q36_gpu_tensor_bytes(t[i])) return 1;
        for (uint64_t off=0;off<bytes[i];) {
            uint64_t len=bytes[i]-off;
            void *ptr=q36_gpu_kv_span(t[i],off,&len);
            if (!ptr || !len || io(ud,ptr,len)) return 1;
            off+=len;
        }
    }
    if (load) s->slice_pos=pos;
    return 0;
#else
    (void)s; (void)pos; (void)load; (void)info; (void)io; (void)ud;
    return 1;
#endif
}

#if !defined(Q36_NO_GPU) && !defined(Q36_METAL)
static bool pipeline_native(q36_session *s) {
    return s->dist && s->engine->backend==Q36_BACKEND_VULKAN &&
        (q36_engine_uses_qwen3_runtime(s->engine) || q36_variant_is_qwen4(s->engine->variant));
}

static uint64_t pipeline_info(q36_session *s,unsigned pos,bool load,pipeline_header *h) {
    if (!load && (!s->checkpoint_valid || s->slice_pos!=pos)) return 0;
    if (q36_variant_is_qwen4(s->engine->variant) && !s->qwen4_disk_key &&
        !q36_session_enable_qwen4_disk_cache(s)) return 0;
    h->model=q36_dist_model_key(s->dist);
    h->engram=s->qwen4_disk_key;
    h->steering=q36_session_directional_steering_key(s);
    if (q36_session_qwen_state(s,pos,false,&h->local,NULL,NULL) ||
        q36_dist_qwen_info(s->dist,s,pos,load,&h->remote)) return 0;
    return sizeof(q36_payload_header)+sizeof(*h)+(uint64_t)pos*sizeof(int32_t)+
        (uint64_t)Q36_N_VOCAB*sizeof(float)+h->local.bytes+h->remote.bytes;
}

static int pipeline_layers(q36_session *s,q36_state_stream *stream,unsigned pos,pipeline_header *h) {
    return q36_session_qwen_state(s,pos,stream->load,NULL,q36_state_transfer,stream) ||
           stream->left!=h->remote.bytes ||
           q36_dist_state(s->dist,s,pos,stream->load,h->remote.bytes,q36_state_transfer,stream) ||
           stream->left;
}

static int pipeline_save(q36_session *s,FILE *fp,unsigned pos,char *err,size_t errlen) {
    q36_payload_header prefix={Q36_PAYLOAD_MAGIC,Q36_PAYLOAD_VERSION_PIPELINE,pos};
    pipeline_header h;
    q36_dist_session_lock(s->dist);
    q36_state_stream stream={.fp=fp,.left=pipeline_info(s,pos,false,&h)};
    int rc=!stream.left || !q36_session_ensure_logits_host(s) ||
        q36_state_transfer(&stream,&prefix,sizeof(prefix)) || q36_state_transfer(&stream,&h,sizeof(h)) ||
        q36_state_transfer(&stream,s->checkpoint.v,pos*sizeof(int32_t)) ||
        q36_state_transfer(&stream,s->logits,Q36_N_VOCAB*sizeof(float)) ||
        pipeline_layers(s,&stream,pos,&h);
    q36_dist_session_unlock(s->dist);
    if (rc) q36_payload_set_err(err,errlen,"failed to save pipeline checkpoint");
    return rc;
}

static int pipeline_load(q36_session *s,FILE *fp,unsigned pos,uint64_t remaining,
                         q36_tokens *replay,char *err,size_t errlen) {
    pipeline_header saved,h;
    uint64_t total=remaining+sizeof(q36_payload_header);
    uint64_t tape=(uint64_t)pos*sizeof(int32_t);
    uint64_t base=tape+(uint64_t)Q36_N_VOCAB*sizeof(float);
    if (!pipeline_native(s) || !pos || pos>=(unsigned)s->ctx_size ||
        q36_payload_read_bytes(fp,&saved,sizeof(saved),&remaining,err,errlen) ||
        saved.model!=q36_dist_model_key(s->dist) || remaining<=base ||
        saved.local.bytes>=remaining-base || saved.remote.bytes!=remaining-base-saved.local.bytes) {
        q36_payload_set_err(err,errlen,"incompatible pipeline checkpoint");
        return 1;
    }
    q36_dist_session_lock(s->dist);
    int rc=1;
    q36_tokens tokens={0};
    if (s->checkpoint_valid && !q36_dist_session_live(s->dist)) q36_session_invalidate(s);
    uint64_t bytes=pipeline_info(s,pos,true,&h);
    if (!bytes || h.engram!=saved.engram || h.steering!=saved.steering) goto done;
    if (h.local.layout!=saved.local.layout || h.remote.layout!=saved.remote.layout) {
        if (replay) rc=q36_payload_defer(s,fp,pos,remaining,replay,err,errlen);
        goto done;
    }
    if (bytes!=total || h.local.bytes!=saved.local.bytes || h.remote.bytes!=saved.remote.bytes ||
        q36_payload_read_tokens(s,fp,pos,tape,&tokens,err,errlen)) goto done;
    q36_state_stream stream={.fp=fp,.left=remaining-tape,.load=true};
    if (q36_state_transfer(&stream,s->logits,Q36_N_VOCAB*sizeof(float)) ||
        !q36_all_finite(s->logits,Q36_N_VOCAB) || pipeline_layers(s,&stream,pos,&h)) {
        q36_session_invalidate(s);
        goto done;
    }
    q36_tokens_free(&s->checkpoint);
    s->checkpoint=tokens;
    tokens=(q36_tokens){0};
    s->logits_host_valid=s->checkpoint_valid=true;
    rc=0;
done:
    q36_tokens_free(&tokens);
    q36_dist_session_unlock(s->dist);
    if (rc) q36_payload_set_err(err,errlen,"incompatible or incomplete pipeline checkpoint");
    return rc;
}
#endif
