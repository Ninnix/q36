/* A LoRA stays beside the mapped base weights: y += scale*B*(A*x). Merging it
 * would requantize the 2-bit projections and need a private copy of them. */
enum { Q4_LORA_Q, Q4_LORA_K, Q4_LORA_V, Q4_LORA_OUT, Q4_LORA_COUNT };
enum { Q4_LORA_RANK_MAX = 256 };

typedef struct q36_q4_lora_pair {
    const uint16_t *a, *b;      /* F16 rows: A is [rank][in], B is [out][rank]. */
    uint32_t in, out, rank;     /* Rank zero leaves the projection unchanged. */
    float scale;
#ifndef Q36_NO_GPU
    q36_gpu_tensor *gpu;        /* A followed by B. */
#endif
} q36_q4_lora_pair;

typedef struct q36_q4_lora {
    q36_model model;
    uint32_t rank;              /* Largest rank, used to size GPU scratch. */
    q36_q4_lora_pair layer[Q36_MAX_LAYER][Q4_LORA_COUNT];
} q36_q4_lora;

static const char *const q36_q4_lora_names[Q4_LORA_COUNT] = {
    "attn_q", "attn_k", "attn_v", "attn_output"
};

static bool q36_q4_lora_pair_bind(const q36_model *m, uint32_t il, const char *name,
                                  const q36_tensor *base, float alpha, float strength,
                                  q36_q4_lora_pair *pair) {
    char key[96];
    const q36_tensor *side[2];
    for (unsigned i = 0; i < 2; i++) {
        snprintf(key,sizeof(key),"blk.%u.%s.weight.lora_%c",il,name,i ? 'b' : 'a');
        side[i] = model_find_tensor(m,key);
    }
    const q36_tensor *a = side[0], *b = side[1];
    if (!a && !b) return true;
    if (!a || !b) {
        fprintf(stderr,"q36: LoRA blk.%u.%s needs both lora_a and lora_b\n",il,name);
        return false;
    }
    if (!base) {
        fprintf(stderr,"q36: LoRA blk.%u.%s targets a projection this layer lacks\n",il,name);
        return false;
    }
    if (a->type != Q36_TENSOR_F16 || b->type != Q36_TENSOR_F16) {
        fprintf(stderr,"q36: LoRA blk.%u.%s must use F16 weights\n",il,name);
        return false;
    }
    uint64_t rank = a->ndim == 2 ? a->dim[1] : 0;
    /* The shader reads F16 values in pairs. */
    if (!rank || rank > Q4_LORA_RANK_MAX || rank%2 || b->ndim != 2 || b->dim[0] != rank ||
        a->dim[0] != base->dim[0] || b->dim[1] != base->dim[1]) {
        fprintf(stderr,"q36: LoRA blk.%u.%s does not fit the base projection "
                "(%" PRIu64 " x %" PRIu64 ", even rank up to %d)\n",
                il,name,base->dim[0],base->dim[1],Q4_LORA_RANK_MAX);
        return false;
    }
    *pair = (q36_q4_lora_pair){
        .a = (const uint16_t *)(m->map+a->abs_offset),
        .b = (const uint16_t *)(m->map+b->abs_offset),
        .in = (uint32_t)a->dim[0], .out = (uint32_t)b->dim[1], .rank = (uint32_t)rank,
        .scale = strength*alpha/(float)rank,
    };
    return true;
}

/* Every tensor in the file must reach a projection. Applying part of an
 * adapter would run a model nobody trained. */
static bool q36_q4_lora_bind(q36_q4_lora *lora, const q36_weights *w, float strength) {
    const q36_model *m = &lora->model;
    q36_str type = {0}, kind = {0}, arch = {0};
    float alpha = 0;
    if (!model_get_string(m,"general.type",&type) || !q36_streq(type,"adapter") ||
        !model_get_string(m,"adapter.type",&kind) || !q36_streq(kind,"lora") ||
        !model_get_string(m,"general.architecture",&arch) || !q36_streq(arch,g_q36_shape.arch)) {
        fprintf(stderr,"q36: --lora expects a %s LoRA adapter GGUF\n",g_q36_shape.arch);
        return false;
    }
    if (!model_get_f32_compat(m,"adapter.lora.alpha",&alpha) || !isfinite(alpha) || alpha <= 0) {
        fprintf(stderr,"q36: LoRA needs a positive adapter.lora.alpha\n");
        return false;
    }
    uint64_t bound = 0;
    for (uint32_t il = 0; il < Q36_N_LAYER; il++) {
        const q36_layer_weights *l = w->layer+il;
        const q36_tensor *base[Q4_LORA_COUNT] = {l->attn_q,l->attn_k,l->attn_v,l->attn_output};
        for (unsigned i = 0; i < Q4_LORA_COUNT; i++) {
            q36_q4_lora_pair *pair = &lora->layer[il][i];
            if (!q36_q4_lora_pair_bind(m,il,q36_q4_lora_names[i],base[i],alpha,strength,pair)) return false;
            if (pair->rank) bound += 2;
            if (pair->rank > lora->rank) lora->rank = pair->rank;
        }
    }
    if (!bound || bound != m->n_tensors) {
        fprintf(stderr,"q36: LoRA has %" PRIu64 " tensors but only %" PRIu64
                " match attn_q, attn_k, attn_v or attn_output\n",m->n_tensors,bound);
        return false;
    }
    return true;
}

static void q36_q4_lora_free(q36_q4_lora *lora) {
    if (!lora) return;
#ifndef Q36_NO_GPU
    for (uint32_t il = 0; il < Q36_MAX_LAYER; il++)
        for (unsigned i = 0; i < Q4_LORA_COUNT; i++) q36_gpu_tensor_free(lora->layer[il][i].gpu);
#endif
    model_close(&lora->model);
    free(lora);
}

#if !defined(Q36_NO_GPU) && !defined(Q36_METAL)
static bool q36_q4_lora_upload(q36_q4_lora *lora) {
    for (uint32_t il = 0; il < Q36_MAX_LAYER; il++) for (unsigned i = 0; i < Q4_LORA_COUNT; i++) {
        q36_q4_lora_pair *p = &lora->layer[il][i];
        if (!p->rank) continue;
        uint64_t a = (uint64_t)p->in*p->rank*sizeof(uint16_t), b = (uint64_t)p->out*p->rank*sizeof(uint16_t);
        p->gpu = q36_gpu_tensor_alloc(a+b);
        if (!p->gpu || !q36_gpu_tensor_write(p->gpu,0,p->a,a) || !q36_gpu_tensor_write(p->gpu,a,p->b,b)) {
            fprintf(stderr,"q36: failed to upload LoRA weights\n");
            return false;
        }
    }
    return true;
}
#endif

/* Call after q36_q4_bind(). The adapter lasts as long as the engine. */
static bool q36_q4_load_lora(q36_engine *e, const char *path, float strength) {
    if (!path) return true;
    e->lora = xcalloc(1,sizeof(*e->lora));
    model_open(&e->lora->model,path,false);
    if (!q36_q4_lora_bind(e->lora,&e->weights,strength)) return false;
    e->lora_bytes = e->lora->model.size;
    fprintf(stderr,"q36: LoRA loaded: %s (%" PRIu64 " projections, rank %u, strength %g)\n",
            path,e->lora->model.n_tensors/2,e->lora->rank,(double)strength);
    /* Zero strength keeps the base graph, with no extra dispatches. */
    if (strength == 0) return true;
#if !defined(Q36_NO_GPU) && !defined(Q36_METAL)
    if (e->backend == Q36_BACKEND_VULKAN && !q36_q4_lora_upload(e->lora)) return false;
#endif
    for (uint32_t il = 0; il < Q36_N_LAYER; il++)
        if (q36_layer_is_full_attention(il)) e->weights.layer[il].lora = e->lora->layer[il];
    return true;
}

static void q36_q4_lora_apply(const q36_layer_weights *l, unsigned slot, const float *x, float *out) {
    const q36_q4_lora_pair *p = l->lora ? l->lora+slot : NULL;
    if (!p || !p->rank) return;
    float lo[Q4_LORA_RANK_MAX];
    for (uint32_t r = 0; r < p->rank; r++) {
        const uint16_t *a = p->a+(uint64_t)r*p->in;
        double sum = 0;
        for (uint32_t i = 0; i < p->in; i++) sum += (double)q36_f16_to_f32(a[i])*x[i];
        lo[r] = (float)sum;
    }
    for (uint32_t o = 0; o < p->out; o++) {
        const uint16_t *b = p->b+(uint64_t)o*p->rank;
        double sum = 0;
        for (uint32_t r = 0; r < p->rank; r++) sum += (double)q36_f16_to_f32(b[r])*lo[r];
        out[o] += p->scale*(float)sum;
    }
}
