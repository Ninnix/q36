/* Qwen4exp reference math adapted from antirez/ds4 (MIT), revision b3f50180.
 * Norm gammas are already folded in GGUF; only ssm_norm uses the raw gamma. */

static uint32_t g_q36_q4_threads = 1;
static bool g_q36_q4_streaming;

static void q36_q4_row(const q36_model *m, const q36_tensor *t, uint64_t row, float *out) {
    if (!q36_tensor_row_to_float(m, t, row, out, t->dim[0]))
        q36_die("cannot decode qwen4exp tensor row");
}

typedef struct {
    const q36_model *m;
    const q36_tensor *t;
    const float *x;
    const uint8_t *xq;
    float *out;
    uint64_t row0;
} q36_q4_mm;

static float q36_q4_bf16_dot(const uint16_t *w, const float *x, uint32_t n) {
    float lane[32] = {0};
    for (uint32_t i = 0; i < n; i += 32)
        for (uint32_t j = 0; j < 32; j++) lane[j] += q36_bf16_to_f32(w[i+j]) * x[i+j];
    return q36_reduce32(lane,false);
}

static void q36_q4_mm_rows(void *opaque, uint64_t begin, uint64_t end) {
    q36_q4_mm *c = opaque;
    uint32_t n = c->t->dim[0];
    bool bf16 = c->t->type == Q36_TENSOR_BF16 && n % 32 == 0;
    float *row = c->xq || bf16 || c->t->type == Q36_TENSOR_F32 ? NULL : xmalloc(n * sizeof(float));
    for (uint64_t r = begin; r < end; r++) {
        const uint8_t *packed;
        if (!q36_tensor_row_ptr(c->m,c->t,c->row0+r,&packed,NULL)) q36_die("invalid matrix row");
        if (c->t->type == Q36_TENSOR_F32) {
            c->out[r] = q36_dot_f32_strided((const float *)packed,1,c->x,n);
            continue;
        }
        if (bf16) {
            c->out[r] = q36_q4_bf16_dot((const uint16_t *)packed,c->x,n);
            continue;
        }
        if (c->xq) {
            bool small = c->t->type == Q36_TENSOR_Q2_0 || c->t->type == Q36_TENSOR_IQ4_NL || c->t->type == Q36_TENSOR_Q8_0;
            bool ok = small ? q36_quant_dot_q8_0_type(c->t->type,packed,c->xq,n,c->out+r) :
                              q36_quant_dot_q8_k(c->t->type,packed,c->xq,n,c->out+r);
            if (!ok) q36_die("unsupported quantized matrix dot");
            continue;
        }
        q36_q4_row(c->m, c->t, c->row0 + r, row);
        double sum = 0;
        for (uint32_t i = 0; i < n; i++) sum += (double)row[i] * c->x[i];
        c->out[r] = (float)sum;
    }
    free(row);
}

static void q36_q4_matvec_rows(const q36_model *m, const q36_tensor *t,
                                uint64_t row0, uint64_t rows, const float *x, float *out) {
    uint32_t n = t->dim[0];
    float *rounded = NULL;
    uint8_t *quant = NULL;
    if (t->type == Q36_TENSOR_BF16) {
        rounded = xmalloc(n * sizeof(float));
        for (uint32_t i = 0; i < n; i++) rounded[i] = q36_round_bf16(x[i]);
    } else if (t->type == Q36_TENSOR_Q2_0 || t->type == Q36_TENSOR_IQ4_NL || t->type == Q36_TENSOR_Q8_0) {
        quant = xmalloc(q36_q8_0_row_bytes(n));
        q36_quant_q8_0_activation(x, quant, n);
    } else if (q36_tensor_type_supports_q8k_dot(t->type) && n % 256 == 0) {
        quant = xmalloc(q36_q8k_row_bytes(n));
        q36_quant_q8_k(x, quant, n);
    }
    q36_q4_mm c = {m, t, rounded ? rounded : x, quant, out, row0};
    q36_parallel_for_rows(rows, 32, g_q36_q4_threads, q36_q4_mm_rows, &c);
    free(quant);
    free(rounded);
    if (g_q36_q4_streaming) {
        uint64_t stride;
        if (!tensor_nbytes(t->type, t->dim[0], &stride)) q36_die("invalid matrix stride");
        uintptr_t lo = (uintptr_t)m->map + t->abs_offset + row0 * stride;
        uintptr_t hi = lo + rows * stride;
        uintptr_t page = (uintptr_t)sysconf(_SC_PAGESIZE);
        lo = (lo + page - 1) / page * page;
        if (hi > lo) madvise((void *)lo, hi - lo, MADV_DONTNEED);
    }
}

static void q36_q4_matvec(const q36_model *m, const q36_tensor *t, const float *x, float *out) {
    q36_q4_matvec_rows(m, t, 0, t->ndim >= 2 ? t->dim[1] : 1, x, out);
}

static bool q36_q4_ngram_read(const q36_model *m, const uint32_t *rows, uint32_t count, float *out) {
    uint64_t stride;
    uint64_t width = m->ngram.dim[0];
    if (!width || width > 160 || !tensor_nbytes(m->ngram.type, width, &stride) || stride > 640) return false;
    uint8_t raw[640];
#ifdef POSIX_FADV_DONTNEED
    long page = m->ngram_dontcache ? 0 : sysconf(_SC_PAGESIZE);
#endif
    for (uint32_t h = 0; h < count; h++) {
        if (rows[h] >= m->ngram.dim[1]) return false;
        uint64_t off = m->ngram.abs_offset + (uint64_t)rows[h] * stride;
        size_t done = 0;
        while (done < stride) {
            ssize_t n;
#if defined(__linux__) && defined(RWF_DONTCACHE)
            if (m->ngram_dontcache) {
                struct iovec row = {raw + done,stride - done};
                n = preadv2(m->ngram_fd,&row,1,off + done,RWF_DONTCACHE);
            } else
#endif
                n = pread(m->ngram_fd,raw + done,stride - done,off + done);
            if (n < 0 && errno == EINTR) continue;
            if (n <= 0) return false;
            done += (size_t)n;
        }
#ifdef POSIX_FADV_DONTNEED
        if (page > 0) {
            /* Older kernels ignore eviction hints for partial pages. */
            uint64_t lo = off - off % page, hi = align_up(off+stride,page);
            if (lo >= m->ngram.abs_offset && hi <= m->ngram.abs_offset + m->ngram.bytes)
                posix_fadvise(m->ngram_fd,lo,hi-lo,POSIX_FADV_DONTNEED);
        }
#endif
        if (!q36_dequantize_row_from_ptr(m->ngram.type, raw, out + h * width, width)) return false;
    }
    return true;
}

static void q36_q4_dump(const char *name, uint32_t layer, const float *data, uint32_t n) {
    const char *prefix = getenv("Q36_Q4_DUMP_PREFIX");
    if (!prefix) return;
    char path[4096];
    snprintf(path,sizeof(path),"%s.%s-%u.f32",prefix,name,layer);
    FILE *fp = fopen(path,"wb");
    if (fp) { fwrite(data,sizeof(float),n,fp); fclose(fp); }
}

static const float *q36_q4_f32(const q36_model *m, const q36_tensor *t) {
    if (t->type != Q36_TENSOR_F32) q36_die("qwen4 reference: expected an F32 tensor");
    return (const float *)(m->map + t->abs_offset);
}

static void q36_q4_grouped_rms(float *out, const float *x, const float *g, uint32_t groups, uint32_t n, float eps) {
    for (uint32_t s = 0; s < groups; s++) {
        q36_ref_rms_norm(out + (uint64_t)s * n, x + (uint64_t)s * n, g ? g + (uint64_t)s * n : NULL, n, eps);
    }
}

typedef struct {
    uint32_t cap;
    uint32_t passes;    /* Through the looped layers; 1 is the plain model. */
    void *gpu;
    float *lin_state;   /* [layer][Hv][Dv][Dk] */
    float *lin_hist;    /* [layer][K-1][conv_dim], oldest first, raw qkv */
    float *ple_hist;    /* [(Kp-1)*ngram][hc_dim], oldest first, normed */
    int    ple_prev[3]; /* previous tokens, newest first */
    uint16_t *attn_k;      /* [layer][cap][Hkv*D] */
    uint16_t *attn_v;
    float *idx_k;       /* [layer][cap][Di] raw indexer keys */
    float last_h[2560];
} q36_q4_state;

static void q36_q4_state_init(q36_q4_state *st, uint32_t cap, const q36_engine *e, uint32_t passes) {
    const uint64_t L = passes > 1 ? Q4_SLOTS : Q36_N_LAYER;
    const uint64_t conv_dim = Q36_N_SSM_CONV_DIM;
    const uint64_t hc_dim = (uint64_t)Q36_N_EMBD * 4u;
    memset(st, 0, sizeof(*st));
    st->cap = cap;
    st->passes = passes;
    for (uint32_t i = 0; i < 3; i++) st->ple_prev[i] = 248044;
    if (e->backend == Q36_BACKEND_VULKAN) return;
    uint64_t recurrent = L - L / Q36_FULL_ATTENTION_INTERVAL;
    st->lin_state = xcalloc(recurrent * Q36_N_SSM_DT_RANK * Q36_N_SSM_STATE * Q36_N_SSM_STATE, sizeof(float));
    st->lin_hist = xcalloc(recurrent * (Q36_N_SSM_CONV - 1u) * conv_dim, sizeof(float));
    st->ple_hist = xcalloc((uint64_t)(4u - 1u) * 3u * hc_dim, sizeof(float));
    st->attn_k = xcalloc((L / 4) * cap,512*sizeof(uint16_t));
    st->attn_v = xcalloc((L / 4) * cap,512*sizeof(uint16_t));
    st->idx_k = xcalloc((L / 4) * cap * 128u, sizeof(float));
}

static void q36_q4_gpu_release(void *gpu);

static void q36_q4_state_free(q36_q4_state *st) {
    q36_q4_gpu_release(st->gpu);
    free(st->lin_state);
    free(st->lin_hist);
    free(st->ple_hist);
    free(st->attn_k);
    free(st->attn_v);
    free(st->idx_k);
    memset(st, 0, sizeof(*st));
}

/* hyper-connection mix: grouped norm, low-rank sigmoid gate, mean over
 * streams; inject (2*sigmoid(w/hc)) is the scatter weight of the combine */
static void q36_q4_hc_mix(
        const q36_model *m, const float *R,
        const q36_tensor *norm, const q36_tensor *down, const q36_tensor *up, const q36_tensor *inject,
        float *mixed, float *inj) {
    const uint32_t E = Q36_N_EMBD, hc = 4u, rank = E / 8;
    const uint32_t hc_dim = E * hc;
    float *xn = xmalloc(hc_dim * sizeof(float));
    float *lo = xmalloc(rank * sizeof(float));
    float *gate = xmalloc(hc_dim * sizeof(float));
    q36_q4_grouped_rms(xn, R, q36_q4_f32(m, norm), hc, E, Q36_RMS_EPS);
    q36_q4_matvec(m, down, xn, lo);
    for (uint32_t r = 0; r < rank; r++) lo[r] = q36_siluf(lo[r] / (float)hc);
    q36_q4_matvec(m, up, lo, gate);
    for (uint32_t d = 0; d < E; d++) {
        float acc = 0.0f;
        for (uint32_t s = 0; s < hc; s++) {
            const uint32_t j = s * E + d;
            acc += q36_sigmoidf(gate[j]) * xn[j];
        }
        mixed[d] = acc / (float)hc;
    }
    if (inject && inj) {
        q36_q4_matvec(m, inject, xn, inj);
        for (uint32_t s = 0; s < hc; s++) inj[s] = 2.0f * q36_sigmoidf(inj[s] / (float)hc);
    }
    free(gate);
    free(lo);
    free(xn);
}

static void q36_q4_hc_combine(float *R, const float *out, const float *inj) {
    for (uint32_t s = 0; s < 4u; s++) {
        float *dst = R + (uint64_t)s * Q36_N_EMBD;
        for (uint32_t d = 0; d < Q36_N_EMBD; d++) dst[d] += inj[s] * out[d];
    }
}

/* n-gram hash rows for `token` over the newest-first history `prev`, which
 * then advances; EOS fills the context at and before the last EOS. */
static void q36_q4_ple_step(int token, int *prev, uint32_t *rows) {
    const uint32_t per = 8u;
    int ctx[3];
    bool cut = false;
    ctx[0] = token;
    for (uint32_t s = 1; s < 3u; s++) {
        const int t = cut ? 248044 : prev[s - 1];
        cut = cut || t == 248044;
        ctx[s] = cut ? 248044 : t;
    }
    for (uint32_t n = 2; n <= 3u; n++) {
        uint64_t mixed = (uint64_t)ctx[0] * g_q36_q4_ple.multiplier[0];
        for (uint32_t j = 1; j < n; j++) mixed ^= (uint64_t)ctx[j] * g_q36_q4_ple.multiplier[j];
        for (uint32_t g = 0; g < per; g++) {
            const uint32_t h = (n - 2u) * per + g;
            rows[h] = (uint32_t)(mixed % g_q36_q4_ple.head_vocab[h]) + g_q36_q4_ple.head_offset[h];
        }
    }
    for (uint32_t s = 3 - 1u; s > 0; s--) prev[s] = prev[s - 1];
    prev[0] = token;
}

static void q36_q4_ple(const q36_model *m, const q36_layer_weights *l,
                          q36_q4_state *st, int token, float *R) {
    const uint32_t E = Q36_N_EMBD, hc = 4u, hc_dim = E * hc;
    const uint32_t n_heads = 16u;
    const uint32_t hist_rows = (4u - 1u) * 3u;
    uint32_t rows[16];
    q36_q4_ple_step(token, st->ple_prev, rows);

    float *emb = xmalloc(E * sizeof(float));
    if (!q36_q4_ngram_read(m, rows, n_heads, emb))
        q36_die_errno("cannot read Qwen n-grams", "GGUF");

    q36_q4_dump("ple_embd",0,emb,E);
    float *key = xmalloc(hc_dim * sizeof(float));
    float *keyn = xmalloc(hc_dim * sizeof(float));
    float *query = xmalloc(hc_dim * sizeof(float));
    float *value = xmalloc(E * sizeof(float));
    float *gated = xmalloc(hc_dim * sizeof(float));
    float *normed = xmalloc(hc_dim * sizeof(float));
    q36_q4_matvec(m, l->ple_key, emb, key);
    q36_q4_grouped_rms(keyn, key, q36_q4_f32(m, l->ple_norm_key), hc, E, Q36_RMS_EPS);
    q36_q4_grouped_rms(query, R, q36_q4_f32(m, l->ple_norm_query), hc, E, Q36_RMS_EPS);
    q36_q4_matvec(m, l->ple_value, emb, value);
    for (uint32_t s = 0; s < hc; s++) {
        double dot = 0.0;
        for (uint32_t d = 0; d < E; d++) dot += (double)(keyn[s * E + d] * query[s * E + d]);
        float g = (float)dot * (1.0f / sqrtf((float)E));
        const float mag = sqrtf(fmaxf(fabsf(g), 1e-6f));
        g = q36_sigmoidf(g > 0.0f ? mag : (g < 0.0f ? -mag : 0.0f));
        for (uint32_t d = 0; d < E; d++) gated[s * E + d] = g * value[d];
    }
    q36_q4_dump("ple_gated_value",1,gated,hc_dim);
    q36_q4_grouped_rms(normed, gated, q36_q4_f32(m, l->ple_norm_conv), hc, E, Q36_RMS_EPS);

    /* Qwen4's depthwise convolution fuses each tap into the FP32 sum. */
    const bool fused = g_q36_shape.variant == Q36_VARIANT_QWEN4_35B;
    float *cw_f16 = NULL;
    const float *cw;
    if (l->ple_conv->type == Q36_TENSOR_F16) {
        cw_f16 = xmalloc((size_t)hc_dim * 4u * sizeof(float));
        for (uint32_t c = 0; c < hc_dim; c++) q36_q4_row(m, l->ple_conv, c, cw_f16 + (uint64_t)c * 4u);
        cw = cw_f16;
    } else {
        cw = q36_q4_f32(m, l->ple_conv);
    }
    for (uint32_t c = 0; c < hc_dim; c++) {
        float acc = 0.0f;
        double legacy = 0.0;
        for (uint32_t k = 0; k < 4u; k++) {
            const uint32_t back = (4u - 1u - k) * 3u;
            const float xk = back == 0 ? normed[c] : st->ple_hist[(uint64_t)(hist_rows - back) * hc_dim + c];
            const float weight = cw[(uint64_t)c * 4u + k];
            if (fused) acc = fmaf(weight, xk, acc);
            else legacy += (double)(weight * xk);
        }
        R[c] += gated[c] + q36_siluf(fused ? acc : (float)legacy);
    }
    q36_q4_dump("ple_output",1,R,hc_dim);
    free(cw_f16);
    memmove(st->ple_hist, st->ple_hist + hc_dim, (uint64_t)(hist_rows - 1u) * hc_dim * sizeof(float));
    memcpy(st->ple_hist + (uint64_t)(hist_rows - 1u) * hc_dim, normed, hc_dim * sizeof(float));

    free(normed); free(gated); free(value); free(query); free(keyn); free(key); free(emb);
}

static void q36_q4_linear(const q36_model *m, const q36_layer_weights *l, uint32_t il,
                             q36_q4_state *st, const float *x, float *out) {
    const uint32_t Hk = Q36_N_SSM_GROUP, Hv = Q36_N_SSM_DT_RANK, D = Q36_N_SSM_STATE, K = Q36_N_SSM_CONV;
    const uint32_t k_dim = Hk * D, v_dim = Hv * D, conv_dim = 2u * k_dim + v_dim;
    float *qkv = xmalloc(conv_dim * sizeof(float));
    float *conv = xmalloc(conv_dim * sizeof(float));
    float *z = xmalloc(v_dim * sizeof(float));
    float *b = xmalloc(Hv * sizeof(float));
    float *a = xmalloc(Hv * sizeof(float));
    float *o = xmalloc(v_dim * sizeof(float));
    q36_q4_matvec(m, l->attn_qkv, x, qkv);
    q36_q4_matvec(m, l->attn_gate, x, z);
    q36_q4_matvec(m, l->ssm_beta, x, b);
    q36_q4_matvec(m, l->ssm_alpha, x, a);

    uint32_t recurrent = il - il / Q36_FULL_ATTENTION_INTERVAL;
    float *hist = st->lin_hist + (uint64_t)recurrent * (K - 1u) * conv_dim;
    const float *cw = q36_q4_f32(m, l->ssm_conv1d);
    for (uint32_t c = 0; c < conv_dim; c++) {
        /* Each convolution tap rounds before the FP32 sum. */
        float sum = 0;
        for (uint32_t k = 0; k < K; k++) {
            float sample = k+1 == K ? qkv[c] : hist[(uint64_t)k*conv_dim+c];
            volatile float product = cw[(uint64_t)c*K+k] * sample;
            sum += product;
        }
        conv[c] = q36_siluf(sum);
    }
    memmove(hist, hist + conv_dim, (uint64_t)(K - 2u) * conv_dim * sizeof(float));
    memcpy(hist + (uint64_t)(K - 2u) * conv_dim, qkv, conv_dim * sizeof(float));

    float *q = conv, *k = conv + k_dim, *v = conv + 2u * k_dim;
    const float qscale = 1.0f / sqrtf((float)D);
    for (uint32_t h = 0; h < Hk; h++) {
        q36_l2_norm(q + h * D, D, Q36_RMS_EPS);
        q36_l2_norm(k + h * D, D, Q36_RMS_EPS);
    }
    const float *A = q36_q4_f32(m, l->ssm_a);
    const float *dt = q36_q4_f32(m, l->ssm_dt);
    const float *nw = q36_q4_f32(m, l->ssm_norm);
    for (uint32_t j = 0; j < Hv; j++) {
        const uint32_t kh = j % Hk;
        const float g = expf(A[j] * q36_softplusf(a[j] + dt[j]));
        const float beta = q36_sigmoidf(b[j]);
        float *S = st->lin_state + ((uint64_t)recurrent * Hv + j) * D * D;
        const float *qj = q + kh * D, *kj = k + kh * D, *vj = v + j * D;
        float *oj = o + j * D;
        for (uint32_t dv = 0; dv < D; dv++) {
            float *row = S + (uint64_t)dv*D;
            for (uint32_t dk = 0; dk < D; dk++) row[dk] *= g;
            float delta = (vj[dv] - q36_dot_f32_strided(row,1,kj,D))*beta;
            for (uint32_t dk = 0; dk < D; dk++) row[dk] = fmaf(kj[dk],delta,row[dk]);
            oj[dv] = q36_dot_f32_strided(row,1,qj,D)*qscale;
        }
        float tmp[128];
        if (D > 128) q36_die("qwen4exp linear head dim exceeds 128");
        q36_ref_rms_norm(tmp, oj, nw, D, Q36_RMS_EPS);
        for (uint32_t dv = 0; dv < D; dv++) oj[dv] = tmp[dv] * q36_sigmoidf(z[j * D + dv]);
    }
    q36_q4_matvec(m, l->ssm_out, o, out);
    free(o); free(a); free(b); free(z); free(conv); free(qkv);
}

/* QSA block selection for the query at `pos`: complete blocks of ratio
 * tokens ranked by relu-summed indexer scores, plus the incomplete tail. */
static uint32_t q36_q4_select(const q36_model *m, const q36_layer_weights *l, uint32_t il,
                                 q36_q4_state *st, const float *x, uint32_t pos, int32_t **selected) {
    const uint32_t ratio = 4u, Di = 128u, Hi = 4u;
    const uint32_t k_blocks = 2048u / ratio;
    float *kraw = st->idx_k + ((uint64_t)(il / 4) * st->cap + pos) * Di;
    q36_q4_matvec(m, l->indexer_k_proj, x, kraw);

    const uint32_t n_vis = pos + 1u;
    const uint32_t n_blocks = n_vis / ratio;
    uint32_t n_sel = 0;
    *selected = NULL;
    if (n_blocks <= k_blocks) return n_vis;
    int32_t *sel = *selected = xmalloc((k_blocks * ratio + n_vis % ratio) * sizeof(*sel));
    float *qi = xmalloc((uint64_t)Hi * Di * sizeof(float));
    q36_q4_matvec(m, l->indexer_q_proj, x, qi);
    const float *gq = q36_q4_f32(m, l->indexer_q_norm);
    const float *gk = q36_q4_f32(m, l->indexer_k_norm);
    for (uint32_t h = 0; h < Hi; h++) {
        float tmp[128];
        q36_ref_rms_norm(tmp, qi + h * Di, gq, Di, Q36_RMS_EPS);
        q36_apply_rope_one(tmp, Q36_N_ROT, pos);
        memcpy(qi + h * Di, tmp, Di * sizeof(float));
    }
    float *score = xmalloc(n_blocks * sizeof(float));
    float *pooled = xmalloc(Di * sizeof(float));
    float *key = xmalloc(Di * sizeof(float));
    for (uint32_t b = 0; b < n_blocks; b++) {
        for (uint32_t d = 0; d < Di; d++) {
            double acc = 0.0;
            for (uint32_t t = 0; t < ratio; t++)
                acc += st->idx_k[((uint64_t)(il / 4) * st->cap + b * ratio + t) * Di + d];
            pooled[d] = (float)(acc / ratio);
        }
        q36_ref_rms_norm(key, pooled, gk, Di, Q36_RMS_EPS);
        q36_apply_rope_one(key, Q36_N_ROT, b*ratio);
        double sum = 0.0;
        for (uint32_t h = 0; h < Hi; h++) {
            double dot = 0.0;
            for (uint32_t d = 0; d < Di; d++) dot += (double)qi[h * Di + d] * key[d];
            if (dot > 0.0) sum += dot;
        }
        score[b] = (float)sum;
    }
    /* top-k blocks, lower index first on ties */
    bool *taken = xcalloc(n_blocks, sizeof(bool));
    for (uint32_t i = 0; i < k_blocks; i++) {
        int best = -1;
        for (uint32_t b = 0; b < n_blocks; b++) {
            if (taken[b]) continue;
            if (best < 0 || score[b] > score[best]) best = (int)b;
        }
        taken[best] = true;
    }
    for (uint32_t b = 0; b < n_blocks; b++) {
        if (!taken[b]) continue;
        for (uint32_t t = 0; t < ratio; t++) sel[n_sel++] = (int32_t)(b * ratio + t);
    }
    for (uint32_t t = n_blocks * ratio; t < n_vis; t++) sel[n_sel++] = (int32_t)t;
    free(taken); free(key); free(pooled); free(score); free(qi);
    return n_sel;
}

static void q36_q4_attention(const q36_model *m, const q36_layer_weights *l, uint32_t il,
                                q36_q4_state *st, const float *x, uint32_t pos, float *out) {
    const uint32_t H = Q36_N_HEAD, Hkv = Q36_N_HEAD_KV, D = Q36_N_HEAD_DIM;
    const uint32_t q_dim = H * D, kv_dim = Hkv * D;
    float *qg = xmalloc(2u * q_dim * sizeof(float));
    float *q = xmalloc(q_dim * sizeof(float));
    float *o = xmalloc(q_dim * sizeof(float));
    uint64_t base = (uint64_t)(il/4)*st->cap*kv_dim;
    q36_full_attn_cache cache = {.cap=st->cap,.len=pos+1,
        .type_k=Q36_KV_CACHE_F16,.type_v=Q36_KV_CACHE_F16,
        .k_row_bytes=kv_dim*sizeof(uint16_t),.v_row_bytes=kv_dim*sizeof(uint16_t),
        .k=(uint8_t *)(st->attn_k+base),.v=(uint8_t *)(st->attn_v+base)};
    float kc[512], vc[512];
    q36_q4_matvec(m, l->attn_q, x, qg);
    q36_q4_matvec(m, l->attn_k, x, kc);
    q36_q4_matvec(m, l->attn_v, x, vc);
    q36_q4_lora_apply(l,Q4_LORA_Q,x,qg);
    q36_q4_lora_apply(l,Q4_LORA_K,x,kc);
    q36_q4_lora_apply(l,Q4_LORA_V,x,vc);
    const float *gqn = q36_q4_f32(m, l->attn_q_norm);
    const float *gkn = q36_q4_f32(m, l->attn_k_norm);
    for (uint32_t h = 0; h < H; h++) {
        q36_ref_rms_norm(q + h * D, qg + (uint64_t)h * 2u * D, gqn, D, Q36_RMS_EPS);
        q36_apply_rope_one(q + h * D, Q36_N_ROT, pos);
    }
    for (uint32_t h = 0; h < Hkv; h++) {
        float tmp[256];
        q36_ref_rms_norm(tmp, kc + h * D, gkn, D, Q36_RMS_EPS);
        q36_apply_rope_one(tmp, Q36_N_ROT, pos);
        memcpy(kc + h * D, tmp, D * sizeof(float));
    }

    q36_full_attn_cache_store(&cache,pos,kc,vc);
    int32_t *selected;
    cache.len = q36_q4_select(m,l,il,st,x,pos,&selected);
    q36_full_attn_scores_ctx scores = {.out=o,.q=q,.qg=qg,.cache=&cache,.selected=selected,.pos0=cache.len-1};
    q36_parallel_for_rows(H,1,g_q36_q4_threads,q36_full_attn_scores_worker,&scores);
    q36_q4_matvec(m, l->attn_output, o, out);
    q36_q4_lora_apply(l,Q4_LORA_OUT,o,out);
    free(selected); free(o); free(q); free(qg);
}

static void q36_q4_route(float *logits, uint32_t *ids, float *weights) {
    q36_softmax_inplace(logits,Q36_N_EXPERT);
    q36_topk_indices(logits,Q36_N_EXPERT,Q36_N_EXPERT_USED,ids,weights);
    double sum = 0;
    for (uint32_t i=0; i<Q36_N_EXPERT_USED; i++) sum += weights[i];
    for (uint32_t i=0; i<Q36_N_EXPERT_USED; i++) weights[i] /= (float)sum;
}

static void q36_q4_moe(const q36_model *m, const q36_layer_weights *l, const float *x, float *out) {
    const uint32_t E = Q36_N_EMBD, NE = Q36_N_EXPERT, K = Q36_N_EXPERT_USED, F = Q36_N_FF_EXP;
    float *logits = xmalloc(NE * sizeof(float));
    float top[10];
    const uint32_t down_width = (uint32_t)l->ffn_down_exps->dim[0];
    float *g = xcalloc(down_width, sizeof(float));
    float *u = xmalloc(F * sizeof(float));
    float *y = xmalloc(E * sizeof(float));
    q36_q4_matvec(m, l->ffn_gate_inp, x, logits);
    uint32_t sel[10];
    q36_q4_route(logits,sel,top);
    for (uint32_t d = 0; d < E; d++) out[d] = 0.0f;
    for (uint32_t i = 0; i < K; i++) {
        const uint32_t e = (uint32_t)sel[i];
        const float wgt = top[i];
        q36_q4_matvec_rows(m, l->ffn_gate_exps, (uint64_t)e * F, F, x, g);
        q36_q4_matvec_rows(m, l->ffn_up_exps, (uint64_t)e * F, F, x, u);
        for (uint32_t f = 0; f < F; f++) g[f] = q36_siluf(g[f]) * u[f];
        q36_q4_matvec_rows(m, l->ffn_down_exps, (uint64_t)e * E, E, g, y);
        for (uint32_t d = 0; d < E; d++) y[d] *= wgt;
        for (uint32_t d = 0; d < E; d++) out[d] += y[d];
    }
    q36_q4_matvec(m, l->ffn_gate_shexp, x, g);
    q36_q4_matvec(m, l->ffn_up_shexp, x, u);
    for (uint32_t f = 0; f < F; f++) g[f] = q36_siluf(g[f]) * u[f];
    q36_q4_matvec(m, l->ffn_down_shexp, g, y);
    float sg;
    q36_q4_matvec(m, l->ffn_gate_inp_shexp, x, &sg);
    sg = q36_sigmoidf(sg);
    for (uint32_t d = 0; d < E; d++) y[d] *= sg;
    for (uint32_t d = 0; d < E; d++) out[d] += y[d];
    free(y); free(u); free(g); free(logits);
}

/* Attention writes one vector before the scatter. The fused MoE writes
 * four residual branches. Project each independently, but capture their
 * mean so a direction has the same width at either site. */
static bool q36_q4_dump_residual(q36_session *s, uint32_t kind, uint32_t il,
                                 uint32_t pos, const float *r) {
    if (!q36_dump_wants(s,kind,il)) return true;
    uint32_t E=Q36_N_EMBD;
    float mean[2560];
    for (uint32_t i=0;i<E;i++)
        mean[i]=(r[i]+r[E+i]+r[2*E+i]+r[3*E+i])*0.25f;
    return q36_dump_write(s,kind,il,pos,mean);
}

static float q36_q4_steering_scale(const q36_session *s, uint32_t il, bool ffn) {
    if (!(s->engine->directional_steering_layers & (UINT64_C(1)<<il))) return 0;
    return ffn ? s->directional_steering_ffn_scale : s->directional_steering_attn_scale;
}

static bool q36_q4_layer(q36_session *s, uint32_t il, uint32_t slot, int token, uint32_t pos, float *R) {
    const q36_model *m=&s->engine->model;
    const q36_layer_weights *l=&s->engine->weights.layer[il];
    q36_q4_state *st=s->runtime;
    float mixed[2560], blk[2560], inj[4];

    if (il == 1) q36_q4_ple(m, l, st, token, R);
    if (!q36_q4_dump_residual(s,Q36_DUMP_RESIDUAL_PRE,il,pos,R)) return false;
    q36_q4_hc_mix(m, R, l->hc_attn_norm, l->hc_attn_down, l->hc_attn_up, l->hc_attn_inject, mixed, inj);
    if (!q36_dump_activation_cpu(s,Q36_DUMP_ATTN_NORM,il,mixed)) return false;
    if (!q36_layer_is_full_attention(il)) q36_q4_linear(m, l, slot, st, mixed, blk);
    else q36_q4_attention(m, l, slot, st, mixed, pos, blk);
    q36_directional_steering_project_rows(blk,s->engine->directional_steering_dirs,il,1,
                                         q36_q4_steering_scale(s,il,false));
    if (!q36_dump_activation_cpu(s,Q36_DUMP_ATTN_OUT,il,blk)) return false;
    q36_q4_hc_combine(R, blk, inj);
    if (!q36_q4_dump_residual(s,Q36_DUMP_RESIDUAL_ATTN,il,pos,R)) return false;
    q36_q4_hc_mix(m, R, l->hc_ffn_norm, l->hc_ffn_down, l->hc_ffn_up, l->hc_ffn_inject, mixed, inj);
    if (!q36_dump_activation_cpu(s,Q36_DUMP_FFN_NORM,il,mixed)) return false;
    q36_q4_moe(m, l, mixed, blk);
    q36_q4_hc_combine(R, blk, inj);
    q36_directional_steering_project_rows(R,s->engine->directional_steering_dirs,il,4,
                                         q36_q4_steering_scale(s,il,true));
    return q36_q4_dump_residual(s,Q36_DUMP_FFN_OUT,il,pos,R) &&
           q36_q4_dump_residual(s,Q36_DUMP_RESIDUAL_POST,il,pos,R);
}

static void q36_q4_output(const q36_model *m, const q36_weights *w, const float *mixed, float *logits) {
    q36_q4_matvec(m, w->output, mixed, logits);
}

/* A pipeline cut forwards the wide residual; the final stage applies the output mixer. */
static bool q36_q4_forward_slice_token(q36_session *s,
    int token, uint32_t pos, uint32_t first, uint32_t last, const float *input,
    float *logits, float *R_out, float *mixed_out) {
    const q36_model *m=&s->engine->model;
    const q36_weights *w=&s->engine->weights;
    const uint32_t E = Q36_N_EMBD, hc = 4u, hc_dim = E * hc;
    bool ok = false;
    const uint32_t passes = ((q36_q4_state *)s->runtime)->passes;
    float *history = passes > 1 ? xmalloc(2*hc_dim*sizeof(float)) : NULL;
    float *R = xmalloc(hc_dim * sizeof(float));
    float *mixed = xmalloc(E * sizeof(float));
    if (input) memcpy(R,input,hc_dim*sizeof(float));
    else {
        q36_q4_row(m, w->token_embd, (uint64_t)token, R);
        for (uint32_t i = 1; i < hc; i++) memcpy(R + (uint64_t)i * E, R, E * sizeof(float));
    }
    for (uint32_t step = first; step < q36_q4_steps(last,passes); step++) {
        const q36_q4_step q = q36_q4_step_at(step,passes);
        const uint32_t il = q.il;
        q36_q4_loop_step(s->engine->loop,passes,q,R,history,history ? history+hc_dim : NULL);
        if (!q36_q4_layer(s,il,q.slot,token,pos,R)) goto done;
        if (!q36_all_finite(R, hc_dim)) {
            fprintf(stderr, "q36: non-finite qwen4exp residual at layer %u\n", il);
            goto done;
        }
    }
    if (R_out) memcpy(R_out, R, hc_dim * sizeof(float));
    if (logits || mixed_out || q36_dump_wants(s,Q36_DUMP_OUTPUT_NORM,last)) {
        q36_q4_hc_mix(m, R, w->output_hc_norm, w->output_hc_down, w->output_hc_up, NULL, mixed, NULL);
        if (!q36_dump_activation_cpu(s,Q36_DUMP_OUTPUT_NORM,last,mixed)) goto done;
        if (mixed_out) memcpy(mixed_out,mixed,E*sizeof(float));
        if (logits) q36_q4_output(m, w, mixed, logits);
    }
    ok = true;
done:
    free(history);
    free(mixed);
    free(R);
    return ok;
}

#include "q36_qwen4_gpu.inc"

static void q36_q4_gpu_release(void *gpu) {
#if !defined(Q36_NO_GPU) && !defined(Q36_METAL)
    q36_q4_gpu_free(gpu);
#else
    (void)gpu;
#endif
}

/* Move layers backwards so a larger stride can reuse the same mapping. */
static void *q36_q4_grow_rows(void *ptr, uint32_t layers, uint32_t old_cap, uint32_t cap, size_t row) {
    size_t pitch = cap*row, old = old_cap*row;
    uint8_t *data = xrealloc(ptr,layers*pitch);
    for (uint32_t l=layers-1; l>0; l--) memmove(data+l*pitch,data+l*old,old);
    return data;
}

static bool q36_q4_reserve(q36_q4_state *st, uint32_t need, uint32_t limit) {
    if (need > limit) return false;
    if (need <= st->cap) return true;
    uint32_t cap = st->cap > limit / 2 ? limit : st->cap * 2;
    if (cap < need) cap = need;
    if (st->gpu) {
        st->cap = cap;
        return true;
    }
    uint32_t layers = (st->passes > 1 ? Q4_SLOTS : Q36_N_LAYER) / 4;
    st->attn_k = q36_q4_grow_rows(st->attn_k,layers,st->cap,cap,512*sizeof(uint16_t));
    st->attn_v = q36_q4_grow_rows(st->attn_v,layers,st->cap,cap,512*sizeof(uint16_t));
    st->idx_k = q36_q4_grow_rows(st->idx_k,layers,st->cap,cap,128*sizeof(float));
    st->cap = cap;
    return true;
}

static bool q36_q4_forward(q36_session *s, int token, uint32_t pos, bool logits) {
    if (token < 0 || (uint32_t)token >= Q36_N_VOCAB || pos >= (uint32_t)s->ctx_size) return false;
#if !defined(Q36_NO_GPU) && !defined(Q36_METAL)
    if (s->engine->backend == Q36_BACKEND_VULKAN) return q36_q4_gpu_forward(s,token,pos,logits);
#endif
    if (!q36_q4_forward_slice_token(s,token,pos,0,Q36_N_LAYER-1,NULL,
                                    logits ? s->logits : NULL,NULL,NULL)) return false;
    if (logits) {
        s->logits_host_valid = q36_all_finite(s->logits, Q36_N_VOCAB);
        s->gpu_top2_valid = false;
        return s->logits_host_valid;
    }
    return true;
}
