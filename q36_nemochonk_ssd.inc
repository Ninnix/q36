/* One directory entry per logical expert. Most caches can give every MoE
 * layer its own pool and pack each layer at its actual GGUF stride. A very
 * small cache shares a pool so even ten slots can run the entire model. */
enum { NC_BANK=32, NC_READERS=16, NC_AHEAD=256 };

typedef struct {
    unsigned key;
    uint64_t age;
    q36_gpu_tensor *bank;
    unsigned char *ptr;
    unsigned offset,bytes;
} nc_slot;

typedef struct {
    nc_slot *slot;
    unsigned size,stride;
} nc_pool;

typedef struct {
    unsigned char *dst;
    uint64_t offset;
    unsigned bytes;
} nc_io_part;

typedef struct {
    nc_io_part up,down;
    unsigned key;
    bool ok;
} nc_guess;

typedef struct nc_cache {
    nc_pool pool[NC_L];
    nc_pool spare;
    unsigned first[NC_L+1];
    bool prefill,tail;
    q36_gpu_tensor *arena;
    nc_slot *map[NC_L*NC_E+1];
    uint16_t freq[NC_L*NC_E+1];
    unsigned size,used,stride,steps,repeats,samples;
    bool shared,early,resident,split,frequency,profile,long_prompt;
    uint64_t fixed,capacity,tick,hits,reuse,reads,bytes,evictions;
    uint64_t prefetched,useful,covered,ahead_bytes,direct_reads,fallback,overlap,immediate;

    int fd,direct;
    pthread_mutex_t lock;
    pthread_cond_t work,done;
    pthread_t thread[NC_READERS];
    unsigned workers,next,count,up,pending;
    bool stop,failed;
    nc_io_part job[NC_E*2];

    unsigned char *stage;
    q36_gpu_tensor *staging;
    unsigned limit,n_guess,claimed,busy;
    nc_guess guess[NC_AHEAD];
} nc_cache;

static bool nc_flag(const char *name,bool def) {
    const char *s=getenv(name);
    return s ? atoi(s)>0 : def;
}

static bool nc_pread(int fd,unsigned char *dst,uint64_t offset,unsigned bytes) {
    while (bytes) {
        ssize_t n=pread(fd,dst,bytes,offset);
        if (n<0 && errno==EINTR) continue;
        if (n<=0) return false;
        dst+=n;
        offset+=n;
        bytes-=n;
    }
    return true;
}

/* Vulkan mappings need not accept direct DMA. Read whole aligned pages into
 * ordinary memory and copy only the GGUF row, even for an unaligned base. */
static bool nc_read_part(nc_cache *p,nc_io_part r,unsigned char *buf) {
    if (buf) {
        unsigned skip=r.offset%4096;
        unsigned n=(r.bytes+skip+4095)&~4095u;
        if (nc_pread(p->direct,buf,r.offset-skip,n)) {
            memcpy(r.dst,buf+skip,r.bytes);
            __atomic_fetch_add(&p->direct_reads,1,__ATOMIC_RELAXED);
            return true;
        }
        __atomic_fetch_add(&p->fallback,1,__ATOMIC_RELAXED);
    }
    return nc_pread(p->fd,r.dst,r.offset,r.bytes);
}

static void *nc_reader(void *arg) {
    nc_cache *p=arg;
    unsigned char *buf=NULL;
    if (p->direct>=0 && posix_memalign((void **)&buf,4096,p->stride+8192)) buf=NULL;
    pthread_mutex_lock(&p->lock);
    while (!p->stop) {
        if (p->next<p->count) {
            unsigned i=p->next++;
            pthread_mutex_unlock(&p->lock);
            bool ok=nc_read_part(p,p->job[i],buf);
            pthread_mutex_lock(&p->lock);
            if (!ok) p->failed=true;
            if (i<p->count/2 && !--p->up) pthread_cond_signal(&p->done);
            if (!--p->pending) pthread_cond_signal(&p->done);
        } else if (p->claimed<p->n_guess) {
            nc_guess *g=&p->guess[p->claimed++];
            p->busy++;
            pthread_mutex_unlock(&p->lock);
            g->ok=nc_read_part(p,g->up,buf) && nc_read_part(p,g->down,buf);
            pthread_mutex_lock(&p->lock);
            if (!--p->busy) pthread_cond_signal(&p->done);
        } else pthread_cond_wait(&p->work,&p->lock);
    }
    pthread_mutex_unlock(&p->lock);
    free(buf);
    return NULL;
}

static void nc_start_reads(nc_cache *p,unsigned n) {
    p->failed=false;
    if (!p->workers) {
        unsigned char *buf=NULL;
        if (p->direct>=0 && posix_memalign((void **)&buf,4096,p->stride+8192)) buf=NULL;
        for (unsigned i=0;i<2*n;i++)
            if (!nc_read_part(p,p->job[i],buf)) p->failed=true;
        free(buf);
        return;
    }
    pthread_mutex_lock(&p->lock);
    p->up=n;
    p->pending=p->count=2*n;
    p->next=0;
    pthread_cond_broadcast(&p->work);
    pthread_mutex_unlock(&p->lock);
}

static bool nc_wait_reads(nc_cache *p,bool up) {
    pthread_mutex_lock(&p->lock);
    while (up ? p->up : p->pending) pthread_cond_wait(&p->done,&p->lock);
    if (up && p->pending) p->overlap++;
    bool ok=!p->failed;
    pthread_mutex_unlock(&p->lock);
    return ok;
}

static void nc_cache_free(nc_cache *p) {
    if (!p) return;
    pthread_mutex_lock(&p->lock);
    p->stop=true;
    pthread_cond_broadcast(&p->work);
    pthread_mutex_unlock(&p->lock);
    for (unsigned i=0;i<p->workers;i++) pthread_join(p->thread[i],NULL);
    pthread_cond_destroy(&p->done);
    pthread_cond_destroy(&p->work);
    pthread_mutex_destroy(&p->lock);
    if (p->direct>=0) close(p->direct);
    if (getenv("Q36_SSD_PROFILE") || getenv("Q36_VK_MEMORY_REPORT"))
        fprintf(stderr,"q36: NemoChonk cache=%u/%u hits=%"PRIu64" reuse=%"PRIu64
            " reads=%"PRIu64" bytes=%"PRIu64" evictions=%"PRIu64
            " prefetched=%"PRIu64" useful=%"PRIu64" prefetch_bytes=%"PRIu64
            " direct=%"PRIu64" fallback=%"PRIu64" resident_early=%"PRIu64" up_early=%"PRIu64"\n",
            p->used,p->size,p->hits,p->reuse,p->reads,p->bytes,p->evictions,p->prefetched,
            p->useful,p->ahead_bytes,p->direct_reads,p->fallback,p->immediate,p->overlap);
    for (unsigned i=0;i<NC_L;i++) {
        nc_pool *b=p->pool+i;
        for (unsigned j=0;j<b->size;j+=NC_BANK) q36_gpu_tensor_free(b->slot[j].bank);
        free(b->slot);
    }
    if (p->staging) q36_gpu_tensor_free(p->staging);
    else free(p->stage);
    free(p);
}

static bool nc_memory_fits(const char *what,uint64_t need,uint64_t available) {
    if (need<=available) return true;
    fprintf(stderr,"q36: NemoChonk %s needs %.0f MiB, "
                   "%.0f MiB available on this UMA device\n",what,need/1048576.,available/1048576.);
    return false;
}

/* Shrink only an automatic SSD batch. The KV limit, the number of
 * routes and any explicit chunk size are independent of this decision. */
static uint64_t nc_trim_batch(q36_engine *e,unsigned ctx,uint64_t need,uint64_t room) {
    if (!e->nc->auto_batch || need<=room) return need;
    unsigned start=nc_batch(e->prefill_cap_override,ctx),cap=start;
    while (need>room && cap>NC_ROUTE_TILE) {
        unsigned next=cap/2;
        if (next<NC_ROUTE_TILE) next=NC_ROUTE_TILE;
        need-=(uint64_t)(cap-next)*NC_BATCH_BYTES;
        cap=next;
    }
    if (start!=cap) {
        fprintf(stderr,"q36: NemoChonk reducing SSD prefill from %u to %u rows for RAM (ctx=%u)\n",
                start,cap,ctx);
        e->prefill_cap_override=cap;
    }
    return need;
}

static bool nc_reserve_session(q36_engine *e,unsigned ctx,uint64_t *reserved) {
    nc_cache *p=e->nc->cache;
    *reserved=q36_engine_context_memory(e,ctx,0).total_bytes;
    uint64_t room=q36_gpu_uma_available();
    if (!p) return nc_memory_fits("session",*reserved,room);
    if (*reserved>UINT64_MAX-e->session_bytes) return false;
    uint64_t queue=p->staging ? 0 : (uint64_t)p->limit*p->stride;
    *reserved=nc_trim_batch(e,ctx,*reserved,room>queue ? room-queue : 0);
    uint64_t limit=q36_streaming_model_limit(e,e->session_bytes+*reserved);
    if (limit<p->fixed) return false;
    /* Additional sessions can return whole banks to the allocator. Never
     * recycle their mappings while a previous command still uses the bank. */
    limit-=p->fixed;
    /* Charge host staging too. malloc may not have faulted those pages in
     * when the first session opens. The GPU queue is already resident. */
    uint64_t need=*reserved+queue;
    if (need>room) {
        uint64_t reclaim=need-room;
        if (reclaim>p->capacity) return false;
        if (limit>p->capacity-reclaim) limit=p->capacity-reclaim;
    }
    if (p->capacity<=limit) return true;
    uint64_t minimum=0;
    for (unsigned i=0;i<NC_L;i++) {
        nc_pool *b=p->pool+i;
        minimum+=(uint64_t)(b->size<NC_BANK ? b->size : NC_BANK)*b->stride;
    }
    if (minimum>limit) return false;
    if (!q36_gpu_synchronize()) return false;
    while (p->capacity>limit) {
        nc_pool *b=p->pool;
        for (unsigned i=1;i<NC_L;i++) if (p->pool[i].size>b->size) b=p->pool+i;
        if (b->size<=NC_BANK) return false;
        unsigned start=(b->size-1)/NC_BANK*NC_BANK;
        q36_gpu_tensor_free(b->slot[start].bank);
        while (b->size>start) {
            unsigned key=b->slot[--b->size].key;
            if (key) {
                p->map[key]=NULL;
                p->used--;
            }
            p->size--;
            p->capacity-=b->stride;
        }
    }
    fprintf(stderr,"q36: NemoChonk SSD cache reduced to %u experts for live sessions\n",p->size);
    return nc_memory_fits("session",need,q36_gpu_uma_available());
}

static void nc_pool_sizes(nc_cache *p,unsigned layers,uint64_t round,unsigned cap,
                          uint64_t budget,unsigned *slots) {
    unsigned per=cap/layers;
    if (per>budget/round) per=budget/round;
    /* The first quarter of the network routes much more uniformly.
     * On a large cache, give those pools more space for the long tail.
     * Charge the actual pair stride against both sizing limits. */
    unsigned front=0;
    uint64_t front_bytes=0;
    for (unsigned i=0;i<NC_L/4;i++) if (p->pool[i].stride) {
        front_bytes+=p->pool[i].stride;
        front++;
    }
    unsigned base=per;
    if (!p->shared && per>=2*NC_BANK && per<=NC_E/2 && front)
        base-=per/7;
    unsigned extra=cap-base*layers;
    budget-=base*round;
    unsigned bonus=base<per ? extra/front : 0;
    if (bonus && bonus>budget/front_bytes) bonus=budget/front_bytes;
    if (bonus>NC_E-base) bonus=NC_E-base;
    budget-=bonus*front_bytes;
    extra-=bonus*front;
    for (unsigned i=0;i<NC_L;i++) {
        nc_pool *b=p->pool+i;
        if (!b->stride) continue;
        unsigned n=base+(i<NC_L/4 ? bonus : 0);
        if (n<NC_E && extra && budget>=b->stride) {
            n++;
            extra--;
            budget-=b->stride;
        }
        slots[i]=n;
    }
}

/* Borrow empty byte ranges, including banks with a smaller expert stride.
 * Stop at resident rows and bank boundaries. Temporary views have age zero
 * and are never installed in the directory. */
static unsigned nc_borrow(nc_pool *q,nc_slot *temp,unsigned n,unsigned stride) {
    unsigned used=0;
    for (unsigned j=0;j<q->size && used<n;) {
        if (q->slot[j].key) { j++; continue; }
        unsigned first=j++;
        while (j%NC_BANK && j<q->size && !q->slot[j].key) j++;
        nc_slot *s=q->slot+first;
        unsigned bytes=(j-first)*q->stride;
        for (unsigned off=0;off+stride<=bytes && used<n;off+=stride)
            temp[used++]=(nc_slot){.bank=s->bank,.ptr=s->ptr+off,.offset=s->offset+off};
    }
    return used;
}

/* SSD decoding borrows unused KV rows for expert retention. A resident
 * stage needs only a short initial prefix and grows it before each write. */
static unsigned nc_initial_rows(const q36_engine *e,unsigned ctx) {
    if (e->autotomy) return q36_autotomy_initial(ctx);
    return q36_dist_enabled(&e->distributed) && ctx>4096 ? 4096 : ctx;
}

static uint64_t nc_session_memory(q36_engine *e,unsigned ctx) {
    /* Only KV grows on demand. Scores cover the full context from startup. */
    q36_context_memory m=q36_engine_context_memory(e,ctx,0);
    return m.total_bytes-m.raw_bytes+(m.raw_bytes/ctx)*nc_initial_rows(e,ctx);
}

/* Count loaded experts by layer. A borrowed slot can hold a smaller
 * expert than its capacity, or still be empty after a short prompt. */
static void nc_profile_weights(const q36_engine *e,const nc_cache *p,unsigned rows) {
    uint64_t experts=0,draft=0;
    for (unsigned i=e->layer_start;i<=e->layer_end;i++) {
        const q36_layer_weights *l=e->weights.layer+i;
        if (!l->ffn_up_exps) continue;
        unsigned used=0;
        for (unsigned j=0;j<NC_E;j++) used+=p->map[i*NC_E+j+1]!=NULL;
        experts+=used*((l->ffn_up_exps->bytes+l->ffn_down_exps->bytes)/NC_E);
    }
    if (e->nc_draft) for (uint64_t i=0;i<e->nc_draft->model.n_tensors;i++) {
        const q36_tensor *t=e->nc_draft->model.tensors+i;
        if (nc_head_tensor(t)) draft+=t->bytes;
    }
    fprintf(stderr,"q36: NemoChonk resident rows=%u weights=%.1f MiB fixed=%.1f MiB"
            " experts=%.1f MiB draft=%.1f MiB slots=%u/%u\n",rows,
            (p->fixed+experts+draft)/1048576.,p->fixed/1048576.,experts/1048576.,
            draft/1048576.,p->used,p->size);
}

static bool nc_gpu_open(q36_engine *e) {
    uint64_t fixed=0;
    for (uint64_t i=0;i<e->model.n_tensors;i++) {
        q36_tensor *t=e->model.tensors+i;
        if (!q36_vulkan_prewarm_skip_tensor(e,t)) fixed+=(t->bytes+255)&~255ull;
    }
    e->nc->auto_batch=e->ssd_streaming && !e->prefill_cap_override && !e->activation_dump_prefix &&
                       !getenv("Q36_VK_PREFILL_CHUNK");
    uint64_t ctx=nc_session_memory(e,e->context_size);
    uint64_t weights=fixed+(e->nc_draft ? e->mtp_model.size : 0);
    if (ctx>(UINT64_MAX-weights)/e->planned_sessions) return false;
    uint64_t available=e->autotomy ? q36_gpu_autotomy_available() : q36_gpu_uma_available();
    ctx=nc_trim_batch(e,e->context_size,ctx,available>weights ? (available-weights)/e->planned_sessions : 0);
    uint64_t sessions=ctx*e->planned_sessions;
    if (getenv("Q36_VK_MEMORY_REPORT"))
        fprintf(stderr,"q36: NemoChonk weights %.1f MiB, sessions=%u, %.1f MiB initially, "
                       "%.1f MiB each at ctx=%u\n",weights/1048576.,e->planned_sessions,
                sessions/1048576.,q36_engine_context_memory(e,e->context_size,0).total_bytes/1048576.,
                e->context_size);
    if (e->autotomy && e->nc_draft && weights+sessions>available) {
        q36_autotomy_release_mtp(e);
        weights=fixed;
        sessions=nc_session_memory(e,e->context_size)*e->planned_sessions;
    }
    if (!nc_memory_fits("startup",weights+sessions,available)) return false;
    if (!e->autotomy && available!=UINT64_MAX) q36_gpu_set_uma_reserve(0);
    q36_gpu_set_ssd_streaming(e->ssd_streaming);
    if (!q36_vulkan_set_model_spans(e) || !q36_vulkan_prewarm_weights(e) ||
        !q36_gpu_finish_model_cache()) return false;
    if (e->nc_draft) {
        if (nc_head_stage(e->nc_draft)) {
            q36_gpu_set_dense_prefill_exact(true);
            e->mtp_ready=true;
        } else if (!q36_autotomy_draft_fallback(e)) return false;
    }
    /* Read the router bias from the resident weights. Only token embeddings
     * need file-backed lookup after staging a pipeline. */
    for (unsigned i=e->layer_start;i<=e->layer_end;i++) {
        const q36_tensor *t=e->nc->layer[i].bias;
        if (!t) continue;
        e->nc->router_bias[i]=q36_gpu_tensor_contents(q36_gpu_cached_tensor(
            e->model.map,e->model.size,t->abs_offset,t->bytes));
        if (!e->nc->router_bias[i]) return false;
    }
    if (!e->ssd_streaming) return true;
    nc_cache *p=e->nc->cache=xcalloc(1,sizeof(*p));
    p->fd=e->model.fd;
    p->direct=-1;
    pthread_mutex_init(&p->lock,NULL);
    pthread_cond_init(&p->work,NULL);
    pthread_cond_init(&p->done,NULL);
    unsigned layers=0;
    uint64_t round=0;
    for (unsigned i=e->layer_start;i<=e->layer_end;i++) {
        q36_layer_weights *l=&e->weights.layer[i];
        if (!l->ffn_up_exps) continue;
        unsigned bytes=(l->ffn_up_exps->bytes+l->ffn_down_exps->bytes)/NC_E;
        if (p->stride<bytes) p->stride=bytes;
        p->pool[i].stride=bytes;
        round+=bytes;
        layers++;
    }
    p->fixed=fixed;
    if (!layers) return true;
    uint64_t budget=e->autotomy ? UINT64_MAX : q36_streaming_model_limit(e,sessions);
    if (budget<=p->fixed) return false;
    budget-=p->fixed;
    /* The fixed tensors and optional draft are now resident. Keep space
     * for the asynchronous read queue as well as all requested sessions. */
    uint64_t room=e->autotomy ? q36_gpu_autotomy_available() : q36_gpu_uma_available();
    unsigned ahead=q36_parse_env_u32("Q36_NC_AHEAD",128);
    if (ahead>NC_AHEAD) ahead=NC_AHEAD;
    if (!nc_flag("Q36_SSD_ROUTE_PREFETCH",true) || !nc_flag("Q36_NC_ASYNC",true)) ahead=0;
    uint64_t staging=(uint64_t)p->stride*ahead;
    if (e->ssd_streaming_cache_bytes && budget>e->ssd_streaming_cache_bytes)
        budget=e->ssd_streaming_cache_bytes;
    unsigned cap=e->ssd_streaming_cache_experts;
    if (!cap || cap>layers*NC_E) cap=layers*NC_E;
    if (budget>(uint64_t)cap*p->stride) budget=(uint64_t)cap*p->stride;
    if (room<=staging) return false;
    room-=staging;
    /* Keep a useful prefill batch before buying optional expert slots.
     * Below that, give slots back first. A tight minimum cache can still
     * trigger smaller batches for a session that would otherwise fail. */
    unsigned cap_rows=nc_batch(e->prefill_cap_override,e->context_size);
    uint64_t keep=ctx;
    if (cap_rows>1024) keep-=(uint64_t)(cap_rows-1024)*NC_BATCH_BYTES;
    uint64_t preferred=room>budget ? (room-budget)/e->planned_sessions : 0;
    uint64_t minimum=(uint64_t)p->stride*NC_USED;
    uint64_t maximum=room>minimum ? (room-minimum)/e->planned_sessions : 0;
    if (preferred<keep) preferred=keep;
    ctx=nc_trim_batch(e,e->context_size,ctx,preferred<maximum ? preferred : maximum);
    sessions=ctx*e->planned_sessions;
    if (room<=sessions) return false;
    if (budget>room-sessions) budget=room-sessions;
    if (cap<NC_USED || budget<(uint64_t)p->stride*NC_USED) return false;
    p->shared=e->autotomy || cap<layers*NC_USED || budget<round*NC_USED;
    if (p->shared) {
        memset(p->pool,0,sizeof(p->pool));
        p->pool[0].stride=p->stride;
        round=p->stride;
        layers=1;
    }
    unsigned slots[NC_L]={0};
    nc_pool_sizes(p,layers,round,cap,budget,slots);
    for (unsigned i=0;i<NC_L;i++) {
        nc_pool *b=p->pool+i;
        unsigned n=slots[i];
        if (!n) continue;
        b->slot=xcalloc(n,sizeof(nc_slot));
        for (unsigned j=0;j<n;j+=NC_BANK) {
            unsigned count=n-j<NC_BANK ? n-j : NC_BANK;
            uint64_t bytes=(uint64_t)count*b->stride;
            if (e->autotomy && j>=NC_USED && bytes+sessions+staging>q36_gpu_autotomy_available()) break;
            q36_gpu_tensor *bank=q36_gpu_tensor_alloc_uninitialized(bytes);
            unsigned char *ptr=bank ? q36_gpu_tensor_contents(bank) : NULL;
            if (!ptr) {
                q36_gpu_tensor_free(bank);
                if (e->autotomy && j>=NC_USED) break;
                return false;
            }
            for (unsigned k=0;k<count;k++) {
                unsigned off=k*b->stride;
                b->slot[b->size++]=(nc_slot){.bank=bank,.ptr=ptr+off,.offset=off};
            }
        }
        p->capacity+=(uint64_t)b->size*b->stride;
        p->size+=b->size;
    }
    p->profile=nc_flag("Q36_SSD_PROFILE",false);
    p->early=nc_flag("Q36_NC_EARLY",true);
    p->resident=nc_flag("Q36_NC_RESIDENT",true);
    p->split=nc_flag("Q36_NC_UP",true);
    p->frequency=nc_flag("Q36_NC_FREQ",true);
    p->tail=nc_flag("Q36_NC_TAIL",true);
#if defined(__linux__) && defined(O_DIRECT)
    if (nc_flag("Q36_NC_DIRECT",true)) {
        char path[64];
        snprintf(path,sizeof(path),"/proc/self/fd/%d",p->fd);
        p->direct=open(path,O_RDONLY|O_DIRECT|O_CLOEXEC);
    }
#endif
    if (nc_flag("Q36_NC_ASYNC",true)) {
        while (p->workers<e->n_threads && p->workers<NC_READERS) {
            if (pthread_create(p->thread+p->workers,NULL,nc_reader,p)) break;
            p->workers++;
        }
    }
    if (p->workers && p->size>=2*NC_E && ahead) {
        p->limit=p->size/16<ahead ? p->size/16 : ahead;
        size_t bytes=(size_t)p->limit*p->stride;
        if (bytes && !e->ssd_streaming_cache_bytes && !e->ssd_streaming_cache_experts &&
            !p->shared && nc_flag("Q36_NC_SPARE",true)) {
            p->staging=q36_gpu_tensor_alloc_uninitialized(bytes);
            if (p->staging) p->stage=q36_gpu_tensor_contents(p->staging);
        }
        if (!p->stage) {
            q36_gpu_tensor_free(p->staging);
            p->staging=NULL;
            p->stage=malloc(bytes);
        }
        if (!p->stage) p->limit=0;
    }
    q36_gpu_nc_cache_stats(0,p->size,0,0,0,0);
    fprintf(stderr,"q36: NemoChonk SSD cache %u experts (%.1f MiB), %u readers, direct=%d ahead=%u, FP8 E4M3 K/V/index\n",
            p->size,p->capacity/1048576.,p->workers,p->direct>=0,p->limit);
    return true;
}

static nc_io_part nc_part(const q36_tensor *t,unsigned id,unsigned char *dst) {
    unsigned bytes=t->bytes/NC_E;
    return (nc_io_part){dst,t->abs_offset+(uint64_t)id*bytes,bytes};
}

/* Speculation never claims a cache slot. The next exact route cancels
 * unclaimed reads and imports only matches, retrying failures normally. */
static unsigned nc_finish_ahead(nc_cache *p,nc_guess **ready,unsigned il) {
    if (!p->n_guess) return 0;
    pthread_mutex_lock(&p->lock);
    p->n_guess=p->claimed;
    while (p->busy) pthread_cond_wait(&p->done,&p->lock);
    p->prefetched+=p->claimed;
    for (unsigned i=0;i<p->claimed;i++) {
        nc_guess *g=p->guess+i;
        p->ahead_bytes+=g->up.bytes+g->down.bytes;
        if (g->ok && (g->key-1)/NC_E==il) ready[(g->key-1)%NC_E]=g;
    }
    unsigned staged=p->claimed;
    p->n_guess=p->claimed=0;
    pthread_mutex_unlock(&p->lock);
    return staged;
}

static void nc_predict(q36_engine *e,unsigned il,unsigned *votes) {
    nc_cache *p=e->nc->cache;
    const q36_layer_weights *l=e->weights.layer+il;
    unsigned n=0;
    for (unsigned i=0;i<NC_E;i++) if (p->map[il*NC_E+i+1]) votes[i]=0;
    while (n<p->limit) {
        unsigned id=0;
        for (unsigned i=1;i<NC_E;i++) if (votes[i]>votes[id]) id=i;
        if (!votes[id]) break;
        votes[id]=0;
        unsigned char *ptr=p->stage+n*p->stride;
        nc_guess *g=p->guess+n++;
        g->key=il*NC_E+id+1;
        g->up=nc_part(l->ffn_up_exps,id,ptr);
        g->down=nc_part(l->ffn_down_exps,id,ptr+g->up.bytes);
    }
    pthread_mutex_lock(&p->lock);
    p->n_guess=n;
    pthread_cond_broadcast(&p->work);
    pthread_mutex_unlock(&p->lock);
}

static void nc_age(nc_cache *p,unsigned n,bool borrow) {
    if (n>=64) {
        p->steps=p->samples=p->repeats=0;
        p->long_prompt=borrow && n>=2048;
        return;
    }
    /* When neighboring prompt rows share many routes, let old bursts of
     * activity give way quickly to the current working set. */
    unsigned period=16;
    if (p->long_prompt) period=p->samples && p->repeats>=3*p->samples ? 8 : 32;
    if (p->steps++<period) return;
    for (unsigned i=1;i<=NC_L*NC_E;i++) p->freq[i]>>=1;
    p->steps=1;
}

/* A full wave pins every slot until its dispatches finish. Load cold misses
 * first so the last wave doesn't displace hot experts with arbitrary IDs. */
static void nc_cold_first(unsigned *ids,unsigned n,const uint16_t *freq) {
    for (unsigned i=1;i<n;i++) {
        unsigned id=ids[i],j=i;
        while (j && freq[ids[j-1]]>freq[id]) {
            ids[j]=ids[j-1];
            j--;
        }
        ids[j]=id;
    }
}

static nc_slot *nc_cold_slot(nc_cache *p,nc_pool *b,nc_slot *best,unsigned bytes) {
    for (unsigned i=0;i<b->size;i++) {
        nc_slot *s=b->slot+i;
        if (s->age==p->tick || s->bytes<bytes) continue;
        if (!s->key) return s;
        if (!best || p->freq[s->key]<p->freq[best->key] ||
            (p->freq[s->key]==p->freq[best->key] && s->age<best->age)) best=s;
    }
    return best;
}

static nc_slot *nc_victim(nc_cache *p,nc_pool *b,nc_pool *extra) {
    nc_slot *best=nc_cold_slot(p,b,NULL,0);
    if (extra->size && (!best || best->key))
        best=nc_cold_slot(p,extra,best,b->stride);
    if (!best) return NULL;
    if (best->key) {
        p->map[best->key]=NULL;
        p->evictions++;
        p->used--;
    }
    best->age=p->tick;
    best->key=0;
    return best;
}
