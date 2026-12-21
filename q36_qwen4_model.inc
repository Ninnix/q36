/* qwen4exp uses the existing tokenizer and quantizers, with a separate graph. */
static struct {
    uint64_t multiplier[3];
    uint32_t head_offset[16], head_vocab[16];
    uint64_t n_rows;
} g_q36_q4_ple;

static void q36_q4_array(const q36_model *m, const char *key, uint64_t *dst, uint32_t n) {
    q36_array_ref a;
    if (!model_get_array(m, key, &a) || a.len != n ||
        (a.type != GGUF_VALUE_UINT64 && a.type != GGUF_VALUE_UINT32 &&
         a.type != GGUF_VALUE_INT32)) q36_die("invalid qwen4exp metadata array");
    q36_cursor c = cursor_at(m, a.data_pos);
    for (uint32_t i = 0; i < n; i++) {
        if (a.type == GGUF_VALUE_UINT64) {
            if (!cursor_u64(&c, dst + i)) q36_die(c.error);
        } else {
            uint32_t v;
            if (!cursor_u32(&c, &v)) q36_die(c.error);
            dst[i] = v;
        }
    }
}

static void q36_q4_config(const q36_model *m) {
    g_q36_shape = (q36_shape){
        .name = "Qwen3.8 Flash Next", .arch = "qwen4exp",
        .variant = Q36_VARIANT_FLASH_NEXT, .n_layer = 48, .n_embd = 2560,
        .n_vocab = 248320, .n_head = 24, .n_head_kv = 2,
        .n_head_dim = 256, .n_value_dim = 256, .n_rot = 64,
        .n_expert_used = 10, .n_ff_exp = 640, .n_ff_shared = 640,
        .n_ssm_conv = 4, .n_ssm_state = 128, .n_ssm_group = 16,
        .n_ssm_dt_rank = 48, .n_ssm_inner = 6144, .full_attention_interval = 4,
    };
    uint32_t width = required_u32(m, "qwen4exp.embedding_length");
    uint32_t nextn = 0;
    model_get_u32(m, "qwen4exp.nextn_predict_layers", &nextn);
    if (width == 2048) {
        g_q36_shape = Q36_SHAPE_35B_A3B;
        g_q36_shape.name = "Qwen4 35B A3B";
        g_q36_shape.arch = "qwen4exp";
        g_q36_shape.n_tensor = m->n_tensors;
        g_q36_shape.variant = Q36_VARIANT_QWEN4_35B;
        if (nextn > 1) q36_die("unsupported Qwen4 MTP layer count");
    } else if (nextn) q36_die("unsupported Flash Next MTP layer count");
    g_q36_shape.n_expert = required_u32(m, "qwen4exp.expert_count");
    if (Q36_N_EXPERT != 256 && (width != 2560 || Q36_N_EXPERT != 512))
        q36_die("unsupported qwen4exp expert count");
    const struct { const char *key; uint32_t value; } fields[] = {
        {"block_count",Q36_N_LAYER + nextn}, {"embedding_length",Q36_N_EMBD},
        {"attention.head_count",Q36_N_HEAD}, {"attention.head_count_kv",2},
        {"attention.key_length",256}, {"attention.value_length",256},
        {"expert_used_count",Q36_N_EXPERT_USED}, {"expert_feed_forward_length",Q36_N_FF_EXP},
        {"expert_shared_feed_forward_length",Q36_N_FF_EXP}, {"hyper_connection.count",4},
        {"hyper_connection.low_rank",Q36_N_EMBD / 8}, {"attention.indexer.head_count",4},
        {"attention.indexer.key_length",128}, {"attention.indexer.top_k",2048},
        {"ssm.conv_kernel",4}, {"ssm.state_size",128}, {"ssm.group_count",16},
        {"ssm.time_step_rank",Q36_N_SSM_DT_RANK}, {"ssm.inner_size",Q36_N_SSM_INNER},
        {"full_attention_interval",4}, {"rope.dimension_count",64},
        {"ple.ngram_size",3}, {"ple.heads_per_ngram",8}, {"ple.conv_kernel",4},
        {"ple.eos_token_id",248044}, {"embedding_length_per_layer_input",Q36_N_EMBD / 16},
    };
    for (uint32_t i = 0; i < sizeof(fields)/sizeof(*fields); i++) {
        char key[128];
        snprintf(key, sizeof(key), "qwen4exp.%s", fields[i].key);
        config_expect_u32(key, required_u32(m, key), fields[i].value);
    }
    config_expect_f32("qwen4exp.rope.freq_base", required_f32(m, "qwen4exp.rope.freq_base"), 10000000);
    config_expect_f32("qwen4exp.attention.layer_norm_rms_epsilon",
                     required_f32(m, "qwen4exp.attention.layer_norm_rms_epsilon"), Q36_RMS_EPS);
    config_expect_string("tokenizer.ggml.model",required_string(m,"tokenizer.ggml.model"),"gpt2");
    config_expect_string("tokenizer.ggml.pre",required_string(m,"tokenizer.ggml.pre"),width == 2048 ? "qwen4" : "qwen35");
    uint64_t values[48];
    q36_q4_array(m,"qwen4exp.rope.dimension_sections",values,4);
    for (uint32_t i = 0; i < 4; i++)
        if (values[i] != Q36_ROPE_SECTIONS[i]) q36_die("unsupported qwen4exp rope sections");
    q36_q4_array(m, "qwen4exp.ple.layers", values, 1);
    if (values[0] != 1) q36_die("qwen4exp PLE must be at layer 1");
    q36_q4_array(m, "qwen4exp.attention.compress_ratios", values, Q36_N_LAYER + nextn);
    for (uint32_t i = 0; i < Q36_N_LAYER; i++)
        if (values[i] != ((i + 1) % 4 == 0 ? 4u : 0u))
            q36_die("unsupported qwen4exp attention compression");
    q36_q4_array(m, "qwen4exp.ple.layer_multipliers", g_q36_q4_ple.multiplier, 3);
    q36_q4_array(m, "qwen4exp.ple.head_offsets", values, 16);
    for (uint32_t i = 0; i < 16; i++) {
        if (values[i] > UINT32_MAX) q36_die("PLE offset overflow");
        g_q36_q4_ple.head_offset[i] = values[i];
    }
    q36_q4_array(m, "qwen4exp.ple.head_vocab_sizes", values, 16);
    g_q36_q4_ple.n_rows = 0;
    for (uint32_t i = 0; i < 16; i++) {
        if (!values[i] || values[i] > UINT32_MAX) q36_die("invalid PLE vocabulary");
        g_q36_q4_ple.head_vocab[i] = values[i];
        uint64_t end = values[i] + g_q36_q4_ple.head_offset[i];
        if (end > UINT32_MAX) q36_die("PLE table range overflow");
        if (end > g_q36_q4_ple.n_rows) g_q36_q4_ple.n_rows = end;
    }
}

static void q36_q4_expect(const q36_tensor *t, uint32_t rank, uint64_t x, uint64_t y, uint64_t z) {
    uint64_t stride;
    if (!t || t->ndim != rank || t->dim[0] != x ||
        (rank > 1 && t->dim[1] != y) || (rank > 2 && t->dim[2] != z) ||
        !tensor_nbytes(t->type,x,&stride)) q36_die("invalid qwen4exp tensor layout");
}

static void q36_q4_plain(const q36_tensor *t, uint32_t size) {
    q36_q4_expect(t,1,size,0,0);
    if (t->type != Q36_TENSOR_F32) q36_die("qwen4exp norm/state weights must be F32");
}

/* GGUF concatenates output rows. Keep both projections mmap-backed so
 * the CPU and GPU can use the same matvec operators for either layout. */
static void q36_q4_projection_pair(q36_tensor *views, q36_tensor **a, q36_tensor **b,
                                    const q36_tensor *packed, uint32_t cols,
                                    uint32_t na, uint32_t nb) {
    q36_q4_expect(packed,2,cols,na + nb,0);
    uint64_t stride = packed->bytes / (na + nb);
    for (unsigned i = 0; i < 2; i++) {
        q36_tensor *v = views + i;
        *v = *packed;
        v->parent = packed;
        v->dim[1] = i ? nb : na;
        v->elements = cols * v->dim[1];
        v->bytes = stride * v->dim[1];
        if (i) {
            v->abs_offset += stride * na;
            v->rel_offset += stride * na;
        }
    }
    *a = views;
    *b = views + 1;
}

/* Keep kernel fault-around from populating the embedded draft head when
 * the adjacent output or trunk weights are read. Only protect whole pages
 * containing exclusively draft tensors. GGUF directory order is arbitrary. */
static void q36_q4_skip_mtp(const q36_model *m) {
#ifdef Q36_PS5_DIRECT
    /* Only the metadata is in memory. The upload plan omits draft tensors. */
    if (m->header) return;
#endif
    uint64_t page = sysconf(_SC_PAGESIZE), lo = m->size, hi = 0;
    for (uint64_t i = 0; i < m->n_tensors; i++) {
        const q36_tensor *t = m->tensors+i;
        if (!q36_tensor_in_draft_layer(t)) continue;
        if (lo > t->abs_offset) lo = t->abs_offset;
        if (hi < t->abs_offset+t->bytes) hi = t->abs_offset+t->bytes;
    }
    lo = align_up(lo,page);
    hi -= hi % page;
    if (lo >= hi) return;
    for (uint64_t i = 0; i < m->n_tensors; i++) {
        const q36_tensor *t = m->tensors+i;
        if (t->abs_offset < hi && t->abs_offset+t->bytes > lo &&
            !q36_tensor_in_draft_layer(t)) return;
    }
    if (mprotect((void *)(m->map+lo),hi-lo,PROT_NONE)) q36_die("cannot exclude draft weights");
#ifdef POSIX_FADV_RANDOM
    posix_fadvise(m->fd,0,0,POSIX_FADV_RANDOM);
#endif
#ifdef MADV_RANDOM
    madvise((void *)m->map,m->size,MADV_RANDOM);
#endif
}

typedef struct q36_q4_mtp_weights {
    q36_layer_weights layer;
    q36_tensor *eh, *enorm, *hnorm, *norm, *down, *up;
} q36_q4_mtp_weights;

static void q36_q4_bind(q36_weights *w, q36_model *m, q36_q4_mtp_weights *mtp) {
    memset(w, 0, sizeof(*w));
    const uint32_t E = Q36_N_EMBD, hc = 4 * E, rank = E / 8;
    const uint32_t inner = Q36_N_SSM_INNER, conv = Q36_N_SSM_CONV_DIM;
    const uint32_t heads = Q36_N_SSM_DT_RANK, ff = Q36_N_FF_EXP;
    bool packed = g_q36_shape.variant == Q36_VARIANT_QWEN4_35B;
    if (packed) {
        if (!mtp) q36_q4_skip_mtp(m);
        m->projection_views = xcalloc(Q36_N_LAYER+(mtp!=NULL),sizeof(*m->projection_views));
    }
    w->token_embd = required_tensor(m, "token_embd.weight");
    w->output = required_tensor(m, "output.weight");
    w->output_hc_norm = required_tensor(m, "output_hc_norm.weight");
    w->output_hc_down = required_tensor(m, "output_hc_down.weight");
    w->output_hc_up = required_tensor(m, "output_hc_up.weight");
    q36_q4_expect(w->token_embd,2,E,248320,0);
    q36_q4_expect(w->output,2,E,248320,0);
    q36_q4_plain(w->output_hc_norm,hc);
    q36_q4_expect(w->output_hc_down,2,hc,rank,0);
    q36_q4_expect(w->output_hc_up,2,rank,hc,0);
    for (uint32_t il = 0; il < Q36_N_LAYER+(mtp!=NULL); il++) {
        bool draft = il == Q36_N_LAYER;
        bool attention = draft || q36_layer_is_full_attention(il);
        q36_layer_weights *l = draft ? &mtp->layer : w->layer + il;
#define Q4_BIND(field, name) l->field = required_tensorf(m, "blk.%u." name, il)
        Q4_BIND(hc_attn_norm,"hc_attn_norm.weight");
        Q4_BIND(hc_attn_up,"hc_attn_up.weight");
        Q4_BIND(hc_ffn_norm,"hc_ffn_norm.weight");
        Q4_BIND(hc_ffn_up,"hc_ffn_up.weight");
        if (packed) {
            q36_tensor *v = m->projection_views[il];
            q36_q4_projection_pair(v, &l->hc_attn_down, &l->hc_attn_inject,
                required_tensorf(m,"blk.%u.hc_attn_down_inject.weight",il), hc, rank, 4);
            q36_q4_projection_pair(v+2, &l->hc_ffn_down, &l->hc_ffn_inject,
                required_tensorf(m,"blk.%u.hc_ffn_down_inject.weight",il), hc, rank, 4);
        } else {
            Q4_BIND(hc_attn_down,"hc_attn_down.weight"); Q4_BIND(hc_attn_inject,"hc_attn_inject.weight");
            Q4_BIND(hc_ffn_down,"hc_ffn_down.weight"); Q4_BIND(hc_ffn_inject,"hc_ffn_inject.weight");
        }
        Q4_BIND(ffn_gate_inp,"ffn_gate_inp.weight");
        Q4_BIND(ffn_gate_inp_shexp,"ffn_gate_inp_shexp.weight");
        Q4_BIND(ffn_gate_exps,"ffn_gate_exps.weight");
        Q4_BIND(ffn_up_exps,"ffn_up_exps.weight");
        Q4_BIND(ffn_down_exps,"ffn_down_exps.weight");
        Q4_BIND(ffn_gate_shexp,"ffn_gate_shexp.weight");
        Q4_BIND(ffn_up_shexp,"ffn_up_shexp.weight");
        Q4_BIND(ffn_down_shexp,"ffn_down_shexp.weight");
        if (attention) {
            Q4_BIND(attn_q,"attn_q.weight"); Q4_BIND(attn_k,"attn_k.weight");
            Q4_BIND(attn_v,"attn_v.weight"); Q4_BIND(attn_output,"attn_output.weight");
            Q4_BIND(attn_q_norm,"attn_q_norm.weight"); Q4_BIND(attn_k_norm,"attn_k_norm.weight");
            Q4_BIND(indexer_q_proj,"indexer.q_proj.weight"); Q4_BIND(indexer_k_proj,"indexer.k_proj.weight");
            Q4_BIND(indexer_q_norm,"indexer.q_norm.weight"); Q4_BIND(indexer_k_norm,"indexer.k_norm.weight");
        } else {
            if (packed) {
                q36_tensor *v = m->projection_views[il];
                q36_q4_projection_pair(v+4, &l->attn_qkv, &l->attn_gate,
                    required_tensorf(m,"blk.%u.attn_qkv_gate.weight",il), E, conv, inner);
                q36_q4_projection_pair(v+6, &l->ssm_beta, &l->ssm_alpha,
                    required_tensorf(m,"blk.%u.ssm_beta_alpha.weight",il), E, heads, heads);
            } else {
                Q4_BIND(attn_qkv,"attn_qkv.weight"); Q4_BIND(attn_gate,"attn_gate.weight");
                Q4_BIND(ssm_alpha,"ssm_alpha.weight"); Q4_BIND(ssm_beta,"ssm_beta.weight");
            }
            Q4_BIND(ssm_a,"ssm_a"); Q4_BIND(ssm_dt,"ssm_dt.bias");
            Q4_BIND(ssm_conv1d,"ssm_conv1d.weight"); Q4_BIND(ssm_norm,"ssm_norm.weight");
            Q4_BIND(ssm_out,"ssm_out.weight");
        }
        if (il == 1) {
            Q4_BIND(ple_key,"ple_key.weight"); Q4_BIND(ple_value,"ple_value.weight");
            Q4_BIND(ple_norm_key,"ple_norm_key.weight"); Q4_BIND(ple_norm_query,"ple_norm_query.weight");
            Q4_BIND(ple_norm_conv,"ple_norm_conv.weight"); Q4_BIND(ple_conv,"ple_conv1d.weight");
        }
#undef Q4_BIND
        q36_q4_plain(l->hc_attn_norm,hc); q36_q4_plain(l->hc_ffn_norm,hc);
        q36_q4_expect(l->hc_attn_down,2,hc,rank,0); q36_q4_expect(l->hc_ffn_down,2,hc,rank,0);
        q36_q4_expect(l->hc_attn_up,2,rank,hc,0); q36_q4_expect(l->hc_ffn_up,2,rank,hc,0);
        q36_q4_expect(l->hc_attn_inject,2,hc,4,0); q36_q4_expect(l->hc_ffn_inject,2,hc,4,0);
        q36_q4_expect(l->ffn_gate_inp,2,E,Q36_N_EXPERT,0);
        q36_q4_expect(l->ffn_gate_inp_shexp,1,E,0,0);
        q36_q4_expect(l->ffn_gate_exps,3,E,ff,Q36_N_EXPERT);
        q36_q4_expect(l->ffn_up_exps,3,E,ff,Q36_N_EXPERT);
        q36_q4_expect(l->ffn_down_exps,3,ff,E,Q36_N_EXPERT);
        q36_q4_expect(l->ffn_gate_shexp,2,E,ff,0);
        q36_q4_expect(l->ffn_up_shexp,2,E,ff,0);
        q36_q4_expect(l->ffn_down_shexp,2,ff,E,0);
        if (attention) {
            q36_q4_expect(l->attn_q,2,E,2 * inner,0); q36_q4_expect(l->attn_k,2,E,512,0);
            q36_q4_expect(l->attn_v,2,E,512,0); q36_q4_expect(l->attn_output,2,inner,E,0);
            q36_q4_plain(l->attn_q_norm,256); q36_q4_plain(l->attn_k_norm,256);
            q36_q4_expect(l->indexer_q_proj,2,E,512,0); q36_q4_expect(l->indexer_k_proj,2,E,128,0);
            q36_q4_plain(l->indexer_q_norm,128); q36_q4_plain(l->indexer_k_norm,128);
        } else {
            q36_q4_expect(l->attn_qkv,2,E,conv,0); q36_q4_expect(l->attn_gate,2,E,inner,0);
            q36_q4_expect(l->ssm_alpha,2,E,heads,0); q36_q4_expect(l->ssm_beta,2,E,heads,0);
            q36_q4_expect(l->ssm_conv1d,2,4,conv,0);
            if (l->ssm_conv1d->type != Q36_TENSOR_F32) q36_die("qwen4exp GDN convolution must be F32");
            q36_q4_expect(l->ssm_out,2,inner,E,0);
            q36_q4_plain(l->ssm_a,heads); q36_q4_plain(l->ssm_dt,heads); q36_q4_plain(l->ssm_norm,128);
        }
        if (il == 1) {
            q36_q4_expect(l->ple_key,2,E,hc,0); q36_q4_expect(l->ple_value,2,E,E,0);
            q36_q4_plain(l->ple_norm_key,hc); q36_q4_plain(l->ple_norm_query,hc); q36_q4_plain(l->ple_norm_conv,hc);
            q36_q4_expect(l->ple_conv,2,4,hc,0);
            if (l->ple_conv->type != Q36_TENSOR_F16 && l->ple_conv->type != Q36_TENSOR_F32)
                q36_die("unsupported qwen4exp PLE convolution type");
        }
        if (draft) {
            uint64_t ratios[48];
            q36_q4_array(m,"qwen4exp.attention.compress_ratios",ratios,il+1);
            if (ratios[il]!=4) q36_die("unsupported Qwen4 MTP attention compression");
            mtp->eh=required_tensorf(m,"blk.%u.nextn.eh_proj.weight",il);
            mtp->enorm=required_tensorf(m,"blk.%u.nextn.enorm.weight",il);
            mtp->hnorm=required_tensorf(m,"blk.%u.nextn.hnorm.weight",il);
            mtp->norm=required_tensorf(m,"blk.%u.nextn.hc_head_norm.weight",il);
            mtp->down=required_tensorf(m,"blk.%u.nextn.hc_head_down.weight",il);
            mtp->up=required_tensorf(m,"blk.%u.nextn.hc_head_up.weight",il);
            q36_q4_expect(mtp->eh,2,2*E,E,0);
            q36_q4_plain(mtp->enorm,E); q36_q4_plain(mtp->hnorm,hc);
            q36_q4_plain(mtp->norm,hc);
            q36_q4_expect(mtp->down,2,hc,rank,0); q36_q4_expect(mtp->up,2,rank,hc,0);
        }
    }
}

/* N-gram rows are small random reads across a multi-GB table. Let Linux
 * discard newly fetched pages without evicting ones another reader uses. */
static void q36_q4_ngram_fd(q36_model *m, q36_model *source, const char *path) {
#ifdef Q36_PS5_DIRECT
    /* Transfer the open sidecar descriptor before freeing its metadata.
     * An embedded table shares the main model's descriptor. */
    m->ngram_fd = source->fd;
    if (source != m) source->fd = -1;
    Q36_PS5_LOG("q36-ps5: disk-only n-grams %s (%s)\n",path,tensor_type_name(m->ngram.type));
#else
    int fd = source->fd;
    m->ngram_fd = fcntl(fd,F_DUPFD_CLOEXEC,3);
    if (m->ngram_fd < 0) q36_die_errno("cannot open n-grams",path);
#ifdef POSIX_FADV_RANDOM
    if (fd != m->fd) posix_fadvise(m->ngram_fd,0,0,POSIX_FADV_RANDOM);
#endif
#ifdef F_NOCACHE
    if (fd != m->fd) fcntl(m->ngram_fd,F_NOCACHE,1);
#endif
#if defined(__linux__) && defined(RWF_DONTCACHE)
    char byte;
    struct iovec probe = {&byte,1};
    m->ngram_dontcache = preadv2(m->ngram_fd,&probe,1,0,RWF_DONTCACHE) == 1;
#endif
#endif
}

static bool q36_q4_ngram_valid(const q36_tensor *t) {
    return t && t->ndim == 2 && t->dim[0] == Q36_N_EMBD / 16 &&
              t->dim[1] >= g_q36_q4_ple.n_rows &&
              (t->type == Q36_TENSOR_Q8_0 || t->type == Q36_TENSOR_IQ4_NL || t->type == Q36_TENSOR_BF16 ||
               t->type == Q36_TENSOR_F16 || t->type == Q36_TENSOR_F32);
}

static bool q36_q4_ngram_candidate(q36_model *m, const char *path) {
    q36_model other;
    model_open(&other, path, false);
    q36_tensor *t = model_find_tensor(&other, "per_layer_token_embd.weight");
    bool ok = q36_q4_ngram_valid(t);
    if (ok) {
        if (m->ngram_fd >= 0) q36_die("ambiguous n-gram shards; use matching split filenames");
        m->ngram = *t;
        m->ngram.name = (q36_str){0};
        q36_q4_ngram_fd(m,&other,path);
        m->ngram_path = q36_strdup(path);
        fprintf(stderr, "q36: disk-only n-grams: %s (%s)\n", path, tensor_type_name(t->type));
    }
    model_close(&other);
    return ok;
}

static void q36_q4_open_ngrams(q36_model *m, const char *path) {
    bool qwen4 = g_q36_shape.variant == Q36_VARIANT_QWEN4_35B;
    const char *engram = qwen4 ? getenv("Q36_QWEN4_ENGRAM") : NULL;
    if (engram && *engram) {
        if (q36_q4_ngram_candidate(m,engram)) return;
        fprintf(stderr,"q36: incompatible Qwen4 engram: %s\n",engram);
        exit(1);
    }
    q36_tensor *t = model_find_tensor(m, "per_layer_token_embd.weight");
    if (t) {
        if (!q36_q4_ngram_valid(t)) q36_die("incompatible embedded n-gram tensor");
        m->ngram = *t;
        q36_q4_ngram_fd(m,m,path);
        return;
    }
#ifndef Q36_PS5_DIRECT
    char resolved[PATH_MAX];
    if (realpath(path,resolved)) path = resolved;
#endif
    if (qwen4) {
        char sidecar[PATH_MAX];
        const char *slash = strrchr(path,'/');
        int len = snprintf(sidecar,sizeof(sidecar),"%.*sQwen4-35B-A3B-engram-Q8_0.gguf_file",
                           slash ? (int)(slash - path + 1) : 0,path);
#ifdef Q36_PS5_DIRECT
        if (len < 0 || (size_t)len >= sizeof(sidecar) || !q36_q4_ngram_candidate(m,sidecar))
            q36_die("Qwen4 requires a compatible Q8_0 engram beside the model");
#else
        if (len >= 0 && (size_t)len < sizeof(sidecar) && access(sidecar,F_OK) == 0) {
            if (q36_q4_ngram_candidate(m,sidecar)) return;
            fprintf(stderr,"q36: incompatible Qwen4 engram: %s\n",sidecar);
            exit(1);
        }
#endif
    }
#ifndef Q36_PS5_DIRECT
    const char *split = strstr(path, "-00001-of-00002.gguf");
    if (!split || split[20]) {
        if (qwen4) q36_die("Qwen4 requires an engram GGUF. Set Q36_QWEN4_ENGRAM to its path");
        q36_die("qwen4exp requires its n-gram GGUF shard");
    }
    char *next = q36_strdup(path);
    next[split - path + 5] = '2';
    if (access(next, R_OK) == 0 && q36_q4_ngram_candidate(m, next)) {
        free(next);
        return;
    }
    if (qwen4) {
        fprintf(stderr,"q36: Qwen4 needs a compatible engram. Download the Q8_0 engram or set Q36_QWEN4_ENGRAM (legacy shard: %s)\n",next);
        exit(1);
    }
    free(next);
    /* Hybrid packs sometimes keep the original n-gram shard's filename. */
    char *dir = q36_strdup(path);
    char *slash = strrchr(dir, '/');
    if (slash) *slash = 0;
    else { free(dir); dir = q36_strdup("."); }
    DIR *d = opendir(dir);
    if (!d) q36_die_errno("cannot list model directory", dir);
    struct dirent *entry;
    while ((entry = readdir(d))) {
        const char *suffix = strstr(entry->d_name, "-00002-of-00002.gguf");
        if (!suffix || suffix[20]) continue;
        size_t n = strlen(dir) + strlen(entry->d_name) + 2;
        char *candidate = xmalloc(n);
        snprintf(candidate, n, "%s/%s", dir, entry->d_name);
        q36_q4_ngram_candidate(m, candidate);
        free(candidate);
    }
    closedir(d);
    free(dir);
    if (m->ngram_fd < 0) q36_die("no matching Flash Next n-gram shard found");
#endif
}
