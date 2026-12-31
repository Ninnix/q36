#if !defined(Q36_NO_GPU) && !defined(Q36_METAL)
/* Nano verification alternates two recurrent states and uses a four-row
 * convolution ring. Keep the committed state and the last three inputs. */
static void nc_release_mtp(nc_gpu *g,unsigned pos) {
    g->bytes-=g->draft->bytes;
    nc_gpu_free(g->draft);
    g->draft=NULL;
    free(g->last);
    g->last=NULL;
    g->frontier=g->trial=g->pending=g->undo=0;
    for (unsigned i=0;i<NC_L;i++) if (g->state[i]) {
        unsigned bytes=NC_INNER*NC_K*4;
        unsigned char *state=q36_gpu_tensor_contents(g->state[i]);
        if (g->bank) memcpy(state,state+bytes,bytes);
        q36_gpu_tensor *one=q36_gpu_tensor_alloc_uninitialized(bytes);
        if (one) {
            memcpy(q36_gpu_tensor_contents(one),state,bytes);
            q36_gpu_tensor_free(g->state[i]);
            g->state[i]=one;
        }
        float *history=q36_gpu_tensor_contents(g->history[i]);
        float tmp[3*NC_CONV];
        for (unsigned j=0;j<3;j++)
            memcpy(tmp+(pos+j)%3*NC_CONV,history+(pos+j)%4*NC_CONV,NC_CONV*4);
        memcpy(history,tmp,sizeof(tmp));
    }
    g->banks=1;
    g->bank=0;
}

/* This runs between committed batches. Model weights are shared, so the
 * transition is done once for all sessions, including idle server slots. */
static void q36_autotomy_release_mtp(q36_engine *e) {
    q36_gpu_release_draft();
    for (q36_session *s=e->sessions;s;s=s->next) {
        if (e->nc) nc_release_mtp(s->runtime,s->checkpoint.len);
        else if (e->q4_mtp) q36_q4_release_mtp(((q36_q4_state *)s->runtime)->gpu);
        else if (e->dspark) {
            ink_vk *g=s->runtime;
            /* The target history is a view into DSpark's verifier. */
            size_t bytes=q36_gpu_tensor_bytes(g->history);
            q36_gpu_tensor *copy=q36_gpu_tensor_alloc_uninitialized(bytes);
            if (copy) {
                memcpy(q36_gpu_tensor_contents(copy),q36_gpu_tensor_contents(g->history),bytes);
                q36_gpu_tensor_free(g->history);
                g->history=copy;
            } else {
                g->history_owner=g->draft->buf[DS_HISTORY];
                g->draft->buf[DS_HISTORY]=NULL;
            }
            ink_dspark_free(g->draft);
            g->draft=NULL;
            g->draft_key=0;
            ink_forget_prompt(g);
        } else if (e->dflash) {
            muse_gpu *g=s->runtime;
            df_free(g->draft);
            g->draft=NULL;
            muse_forget_prompt(g);
        } else q36_vulkan_release_mtp(s->runtime);
        free(s->mtp_logits);
        s->mtp_logits=NULL;
    }
    if (e->nc_draft) {
        free(e->nc_draft->nc);
        free(e->nc_draft);
        e->nc_draft=NULL;
    }
    free(e->q4_mtp);
    free(e->dspark);
    free(e->dflash);
    e->q4_mtp=NULL;
    e->dspark=NULL;
    e->dflash=NULL;
    g_q36_shape.dflash_width=0;
    e->mtp_weights=(q36_mtp_weights){0};
    if (e->mtp_embedded) {
        e->mtp_model=(q36_model){.fd=-1};
        e->mtp_embedded=false;
        e->mtp_embedded_bytes=0;
    } else model_close(&e->mtp_model);
    q36_gpu_release_pools();
    e->mtp_ready=false;
    e->mtp_draft_tokens=1;
    fprintf(stderr,"q36: autotomy released MTP, continuing with standard decoding\n");
}

/* Autotomy uses Nano's shared pool, so victims can be chosen across layers.
 * Preserve hot entries in a retiring bank by moving them into colder slots. */
static uint64_t nc_trim_experts(nc_cache *p,uint64_t bytes) {
    nc_pool *b=p->pool;
    uint64_t freed=0;
    p->tick++;
    while (b->size>NC_BANK && freed<bytes) {
        unsigned start=(b->size-1)/NC_BANK*NC_BANK;
        nc_pool keep={b->slot,start,b->stride};
        for (unsigned i=start;i<b->size;i++) {
            nc_slot *s=b->slot+i;
            if (!s->key) continue;
            nc_slot *dst=nc_cold_slot(p,&keep,s,0);
            if (dst->key) {
                p->map[dst->key]=NULL;
                p->used--;
                p->evictions++;
            }
            if (dst==s) continue;
            memcpy(dst->ptr,s->ptr,b->stride);
            dst->age=s->age;
            dst->key=s->key;
            p->map[s->key]=dst;
        }
        q36_gpu_tensor_free(b->slot[start].bank);
        freed+=(uint64_t)(b->size-start)*b->stride;
        b->size=start;
    }
    p->size=b->size;
    p->capacity-=freed;
    return freed;
}

static uint64_t q36_autotomy_trim(q36_engine *e,uint64_t bytes) {
    uint64_t freed=e->nc ? nc_trim_experts(e->nc->cache,bytes) :
        q36_autotomy_experts(e) ? q36_gpu_autotomy_trim(bytes) : 0;
    if (freed) {
        unsigned slots=e->nc ? e->nc->cache->size : q36_gpu_stream_expert_cache_current_count();
        fprintf(stderr,"q36: autotomy returned %.1f MiB, %u cached experts remain\n",freed/1048576.,slots);
    }
    return freed;
}

static bool q36_autotomy_room(q36_engine *e,uint64_t bytes) {
    if (q36_gpu_autotomy_available()>=bytes) return true;
    if (!q36_gpu_synchronize()) return false;
    q36_gpu_release_pools();
    uint64_t room=q36_gpu_autotomy_available();
    if (room<bytes && e->mtp_ready) {
        q36_autotomy_release_mtp(e);
        room=q36_gpu_autotomy_available();
    }
    if (room>=bytes) return true;
    uint64_t need=q36_gpu_autotomy_shortfall(bytes);
    return !need || q36_autotomy_trim(e,need)>=need;
}

static unsigned q36_autotomy_capacity(q36_session *s) {
    q36_engine *e=s->engine;
    if (e->nc) return ((nc_gpu *)s->runtime)->kv_rows;
    if (e->ink) return ((ink_vk *)s->runtime)->cap;
    if (e->variant==Q36_VARIANT_MUSE) return ((muse_gpu *)s->runtime)->cap;
    if (q36_variant_is_qwen4(e->variant)) return ((q36_q4_state *)s->runtime)->cap;
    q36_vulkan_runtime *rt=s->runtime;
    unsigned cap=s->ctx_size;
    for (unsigned i=0;i<Q36_N_LAYER;i++)
        if (rt->full[i].cap && rt->full[i].cap<cap) cap=rt->full[i].cap;
    if (rt->mtp_enabled && rt->mtp_full.cap<cap) cap=rt->mtp_full.cap;
    return cap;
}

static bool q36_autotomy_allocate(q36_session *s,unsigned cap,unsigned rows) {
    q36_engine *e=s->engine;
    if (e->nc) return nc_grow_kv(s->runtime,cap,cap);
    if (e->ink) return ink_vk_reserve(s,cap);
    if (e->variant==Q36_VARIANT_MUSE) return muse_gpu_reserve(s,cap,rows);
    if (q36_variant_is_qwen4(e->variant)) {
        q36_q4_state *st=s->runtime;
        if (!q36_q4_gpu_reserve(st->gpu,cap,rows)) return false;
        st->cap=cap;
        return true;
    }
    q36_vulkan_runtime *rt=s->runtime;
    for (unsigned i=0;i<Q36_N_LAYER;i++)
        if (rt->full[i].cap && rt->full[i].cap<cap &&
            !q36_vulkan_alloc_kv(&rt->full[i],cap,s->ctx_size)) return false;
    return !rt->mtp_enabled || rt->mtp_full.cap>=cap ||
           q36_vulkan_alloc_kv(&rt->mtp_full,cap,s->ctx_size);
}

static uint64_t q36_autotomy_extra(q36_engine *e,unsigned old,unsigned cap) {
    q36_context_memory before=q36_engine_context_memory(e,old,0);
    q36_context_memory after=q36_engine_context_memory(e,cap,0);
    uint64_t extra=after.raw_bytes-before.raw_bytes;
    if (q36_engine_uses_qwen3_runtime(e) && e->mtp_ready)
        extra+=extra/(Q36_N_LAYER/Q36_FULL_ATTENTION_INTERVAL);
    return extra;
}

static unsigned q36_autotomy_target(q36_session *s,unsigned old,unsigned need,uint64_t room) {
    q36_engine *e=s->engine;
    unsigned cap=(need+Q36_AUTOTOMY_STEP-1)/Q36_AUTOTOMY_STEP*Q36_AUTOTOMY_STEP;
    if (!old && need<=Q36_AUTOTOMY_INITIAL) cap=Q36_AUTOTOMY_INITIAL;
    if (cap>(unsigned)s->ctx_size) cap=s->ctx_size;
    /* Spare rows save driver calls. Never give up MTP or an expert just
     * to allocate those rows ahead of the actual write. */
    if (cap>need && q36_autotomy_extra(e,old,cap)>room) {
        cap=(need+255u)&~255u;
        if (cap>(unsigned)s->ctx_size || q36_autotomy_extra(e,old,cap)>room) cap=need;
    }
    return cap;
}

static bool q36_autotomy_reserve(q36_session *s,unsigned need,unsigned rows) {
    unsigned old=q36_autotomy_capacity(s);
    q36_engine *e=s->engine;
    if (need<=old) {
        if (rows>=s->autotomy_check || rows==0) {
            s->autotomy_check=need+128;
            /* Another application may have grown between KV allocations. */
            if (q36_gpu_autotomy_available()==0) q36_autotomy_room(e,1);
        }
        return true;
    }
    s->autotomy_check=need+128;
    uint64_t room=q36_gpu_autotomy_available();
    unsigned cap=q36_autotomy_target(s,old,need,room);
    uint64_t extra=q36_autotomy_extra(e,old,cap);
    if (room<extra && !q36_autotomy_room(e,extra)) goto fail;
    while (!q36_autotomy_allocate(s,cap,rows)) {
        if (!q36_gpu_synchronize()) return false;
        if (cap>need) cap=need;
        else if (e->mtp_ready) q36_autotomy_release_mtp(e);
        else if (!q36_autotomy_trim(e,1)) goto fail;
    }
    if (getenv("Q36_VK_MEMORY_REPORT"))
        fprintf(stderr,"q36: autotomy KV %u -> %u rows (limit %d)\n",old,cap,s->ctx_size);
    return true;
fail:
    fprintf(stderr,"q36: autotomy cannot fit %u KV rows after reclaiming optional memory\n",need);
    return false;
}
#endif
