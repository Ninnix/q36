#include "../q36.c"

static void check(bool ok, const char *what) {
    if (!ok) { fprintf(stderr,"FAIL: %s\n",what); exit(1); }
}

static void test_cache_defaults(void) {
    static const struct {
        q36_variant variant;
        bool hybrid;
    } models[] = {
        {Q36_VARIANT_35B_A3B, false},
        {Q36_VARIANT_27B, false},
        {Q36_VARIANT_FLASH_NEXT, false},
        {Q36_VARIANT_QWEN4_35B, true},
        {Q36_VARIANT_INKLING, true},
        {Q36_VARIANT_MUSE, true},
    };
    q36_variant saved = g_q36_shape.variant;
    q36_backend vk = Q36_BACKEND_VULKAN;
    for (size_t i = 0; i < sizeof(models)/sizeof(*models); i++) {
        g_q36_shape.variant = models[i].variant;
        q36_kv_cache_type k = q36_default_kv_cache_type_k(vk,false);
        q36_kv_cache_type v = q36_default_kv_cache_type_v(vk,false);
        check(q36_resolve_kv(vk,&k,&v) == models[i].hybrid,"Vulkan hybrid selection");
        check(k == (models[i].hybrid ? Q36_KV_CACHE_Q4_0 : Q36_KV_CACHE_Q8_0) &&
              v == Q36_KV_CACHE_Q4_0,"Vulkan default KV types");
        for (q36_kv_cache_type key = Q36_KV_CACHE_F16; key <= Q36_KV_CACHE_AUTO; key++) {
            for (q36_kv_cache_type value = Q36_KV_CACHE_F16; value <= Q36_KV_CACHE_AUTO; value++) {
                if (key == Q36_KV_CACHE_AUTO && value == Q36_KV_CACHE_AUTO) continue;
                k = key;
                v = value;
                check(!q36_resolve_kv(vk,&k,&v),"Explicit KV selects uniform layout");
                check(k == (key == Q36_KV_CACHE_AUTO ? Q36_KV_CACHE_Q8_0 : key) &&
                      v == (value == Q36_KV_CACHE_AUTO ? Q36_KV_CACHE_Q4_0 : value),"Vulkan KV override");
            }
        }
    }
    g_q36_shape.variant = saved;
}

static void test_cache_layout(void) {
    q36_shape saved = g_q36_shape;
    const char *index = "Q36_VK_FLASH_QSA_CACHE";
    char *cache = getenv(index) ? strdup(getenv(index)) : NULL;
    g_q36_shape.variant = Q36_VARIANT_QWEN4_35B;
    g_q36_shape.n_layer = 40;
    q36_kv_cache_type automatic = Q36_KV_CACHE_AUTO, q4 = Q36_KV_CACHE_Q4_0;
    unsetenv(index);
    q36_context_memory nv = q36_context_memory_estimate_configured(Q36_BACKEND_VULKAN,65536,0,automatic,automatic);
    q36_context_memory base = q36_context_memory_estimate_configured(Q36_BACKEND_VULKAN,65536,0,q4,q4);
    q36_context_memory q8 = q36_context_memory_estimate_configured(Q36_BACKEND_VULKAN,65536,0,Q36_KV_CACHE_Q8_0,q4);
    q36_context_memory manual = q36_context_memory_estimate_configured(Q36_BACKEND_VULKAN,65536,0,q4,automatic);
    check(base.raw_bytes == 440ull*1024*1024+15360 && manual.raw_bytes == base.raw_bytes,"Qwen4 FP32 index");
    check(q8.raw_bytes == 600ull*1024*1024+15360,"Qwen4 Q8/Q4 override");
    check(nv.raw_bytes == 380ull*1024*1024+15360,"Qwen4 FP8 index");
    check(nv.scratch_bytes == base.scratch_bytes,"Qwen4 hybrid uses no extra KV scratch");
    setenv(index,"0",1);
    nv = q36_context_memory_estimate_configured(Q36_BACKEND_VULKAN,65536,0,automatic,automatic);
    check(nv.raw_bytes == 680ull*1024*1024,"Qwen4 raw index");
    if (cache) setenv(index,cache,1); else unsetenv(index);
    free(cache);

    g_q36_shape.variant = Q36_VARIANT_INKLING;
    q36_context_memory ink = q36_context_memory_estimate(Q36_BACKEND_VULKAN,65536);
    check(ink.raw_bytes == 8ull*65536*1152 + 40ull*1056*2176,"Inkling Q4 global and Q8 sliding KV");

    g_q36_shape.variant = Q36_VARIANT_MUSE;
    g_q36_shape.dflash_width = 0;
    q36_context_memory muse = q36_context_memory_estimate(Q36_BACKEND_VULKAN,65536);
    /* The estimate includes a second sliding ring for prompt rewind. */
    check(muse.raw_bytes == 13ull*65536*320 + 2*39ull*2175*1024,"Glimmer Q4_1 global and F16 sliding KV");
    g_q36_shape = saved;
}

static void test_vision_prefix(void) {
    int tokens[64] = {0}, next[64] = {0};
    q36_vision_span old[] = {
        {.token_start=10, .embedding={.token_count=4,.grid_width=2,.grid_height=2,.fingerprint={1}}},
        {.token_start=40, .embedding={.token_count=4,.grid_width=2,.grid_height=2,.fingerprint={2}}}
    };
    q36_engine e = {.backend=Q36_BACKEND_CPU,.variant=Q36_VARIANT_MUSE};
    q36_session s = {.engine=&e,.checkpoint_valid=true,.checkpoint={.v=tokens,.len=64},
                     .vision_state=true,.vision_spans=old,.vision_count=2};
    q36_tokens t = {.v=next,.len=64};
    q36_vision_span images[] = {old[0],old[1]};
    check(q36_session_prefix(&s,&t,images,2).reusable==64,"exact image history");
    next[52]=1;
    check(q36_session_prefix(&s,&t,images,2).reusable==52,"edited text after images");
    t.len=50;
    check(q36_session_prefix(&s,&t,images,2).reusable==49,"recover shorter prompt logits");
    check(q36_session_prefix(&s,&t,images,1).reusable==39,"removed final image");
    check(q36_session_reusable_prefix(&s,&t)==9,"removed all images");
    images[1].token_start=30;
    check(q36_session_prefix(&s,&t,images,2).reusable==29,"earlier image");
    images[1].token_start=42;
    check(q36_session_prefix(&s,&t,images,2).reusable==39,"later image");
    images[1]=old[1];
    images[1].embedding.grid_width=4;
    images[1].embedding.grid_height=1;
    check(q36_session_prefix(&s,&t,images,2).reusable==39,"changed grid");
    images[1].embedding=old[0].embedding;
    check(q36_session_prefix(&s,&t,images,2).reusable==39,"changed pixels with identical pads");
    check(!q36_session_vision_prefix_matches(&s,images,2),"no text fallback across changed pixels");
    images[0].embedding=old[1].embedding;
    check(q36_session_prefix(&s,&t,images,2).reusable==9,"reordered images");
    e.variant=Q36_VARIANT_QWEN4_35B;
    check(!q36_session_prefix(&s,&t,old,2).reusable,"no recurrent rewind");
    e.variant=Q36_VARIANT_MUSE;
    s.vision_count=0;
    check(!q36_session_reusable_prefix(&s,&t),"missing visual checkpoint");
}

static void test_q2_0(void) {
    uint8_t block[18];
    uint16_t scale = q36_f32_to_f16(0.5f);
    memcpy(block,&scale,2);
    memset(block + 2,0xe4,16);
    float decoded[64];
    check(q36_dequantize_row_from_ptr(Q36_TENSOR_Q2_0,block,decoded,64),"Q2_0 decode");
    for (uint32_t i = 0; i < 64; i++) check(decoded[i] == ((int)(i % 4) - 1) * 0.5f,"Q2_0 packing order");
    uint64_t bytes;
    check(tensor_nbytes(Q36_TENSOR_Q2_0,640,&bytes) && bytes == 180,"640-column Q2_0 row");
    check(!q36_dequantize_row_from_ptr(Q36_TENSOR_Q2_0,block,decoded,63),"Q2_0 partial block rejection");
}

static void test_activation_rounding(void) {
    float x[32];
    q36_block_q8_0 cache, activation;
    for (uint32_t i = 0; i < 32; i++)
        x[i] = (float)((int)(((352 + i) * 19 + 3) % 89) - 44) / 29.0f;
    q36_quant_q8_0(x,&cache,32);
    q36_quant_q8_0_activation(x,&activation,32);
    check(cache.d == 0x21d7 && activation.d == cache.d,"Q8 scale rounding");
    check(cache.qs[26] == 63,"existing KV-cache byte format");
    check(activation.qs[26] == 64,"GGML activation rounding boundary");
    q36_block_q8_0 pipeline;
    check(q36_quantize_activation_row(Q36_ACTIVATION_QUANT_Q8_0,x,(uint8_t *)&pipeline,32),
          "CPU activation quantization");
    check(!memcmp(&activation,&pipeline,sizeof(pipeline)),"shared CPU path uses activation rounding");
}

static void test_gdn_norm(void) {
    check(q36_softplusf(-50) > 0 &&
          fabsf(q36_softplusf(-50) / expf(-50) - 1) < 1e-6f,
          "softplus retains small positive gates");
    const float amplitudes[] = {0,1e-7f,1e-3f,1};
    for (uint32_t j = 0; j < sizeof(amplitudes)/sizeof(*amplitudes); j++) {
        float x[128];
        double ss = 0, norm = 0;
        for (uint32_t i = 0; i < 128; i++) {
            x[i] = amplitudes[j] * ((int)(i % 7) - 3);
            ss += (double)x[i] * x[i];
        }
        q36_l2_norm(x,128,1e-6f);
        for (uint32_t i = 0; i < 128; i++) {
            check(isfinite(x[i]),"GDN norm is finite for zero and small inputs");
            norm += (double)x[i] * x[i];
        }
        double expected = ss / (ss + 1e-6);
        check(fabs(norm - expected) <= 1e-6 * expected + 1e-12,
              "GDN epsilon belongs inside the square root");
    }
}

static void test_bf16_activation(void) {
    uint16_t weights[33];
    float input[33];
    for (uint32_t i = 0; i < 33; i++) {
        weights[i] = 0x3f80;
        input[i] = 1.0f + 1.0f / 256;
    }
    check(q36_quant_dot_bf16(weights,input,33) == 33,
          "BF16 activations round ties to even, including the scalar tail");
    for (uint32_t i = 0; i < 33; i++) input[i] = 1.0f + 3.0f / 256;
    check(q36_quant_dot_bf16(weights,input,33) == 33.0f * (1.0f + 1.0f / 64),
          "BF16 activation rounding carries into the retained mantissa");
}

static void test_rms_norm(void) {
    float x[5120], out[5120];
    for (uint32_t i = 0; i < 5120; i++) x[i] = 1.0001f;
    q36_ref_rms_norm(out,x,NULL,5120,1e-6f);
    long double value = x[0];
    float expected = (float)(value / sqrtl(value * value + 1e-6L));
    for (uint32_t i = 0; i < 5120; i++)
        check(fabsf(out[i] - expected) <= 2e-7f,"RMS norm accumulation at dense-model width");
}

static void test_dense_mixed_ffn(void) {
    enum {width=256, rows=3};
    q36_shape saved = g_q36_shape;
    g_q36_shape = Q36_SHAPE_27B;
    g_q36_shape.n_embd = g_q36_shape.n_ff_shared = width;
    size_t gate_bytes = width * 8 * sizeof(q36_block_iq4_nl);
    size_t up_bytes = width * sizeof(q36_block_q5_k);
    size_t bytes = gate_bytes + up_bytes + width * width * sizeof(float);
    uint8_t *map = xcalloc(1,bytes);
    q36_tensor gate = {.type=Q36_TENSOR_IQ4_NL,.ndim=2,.dim={width,width},.bytes=gate_bytes};
    q36_tensor up = {.type=Q36_TENSOR_Q5_K,.ndim=2,.dim={width,width},.bytes=up_bytes,.abs_offset=gate_bytes};
    q36_tensor down = {.type=Q36_TENSOR_F32,.ndim=2,.dim={width,width},
        .bytes=width*width*sizeof(float),.abs_offset=gate_bytes+up_bytes};
    for (unsigned i = 0; i < width*8; i++) {
        q36_block_iq4_nl *b = (q36_block_iq4_nl *)map+i;
        b->d = q36_f32_to_f16(.001f);
        memset(b->qs,0xa9,sizeof(b->qs));
    }
    for (unsigned i = 0; i < width; i++) {
        q36_block_q5_k *b = (q36_block_q5_k *)(map+gate_bytes)+i;
        b->d = q36_f32_to_f16(.002f);
        memset(b->scales,1,sizeof(b->scales));
        memset(b->qs,0x32,sizeof(b->qs));
        ((float *)(map+down.abs_offset))[i*width+i] = 1;
    }
    q36_engine e = {.model={.map=map,.size=bytes},.n_threads=1};
    float input[rows*width], output[rows*width], want[width], a[width], b[width];
    float work[4][rows*width];
    uint8_t xq[rows*sizeof(q36_block_q8_k)];
    q36_cpu_runtime rt = {.work2=work[0],.work3=work[1],.work4=work[2],.work5=work[3],
        .batch_ffn_shared_gate=work[0],.batch_ffn_shared_up=work[1],
        .batch_ffn_shared_mid=work[2],.batch_xq=xq};
    for (unsigned i = 0; i < rows*width; i++) input[i] = sinf(i*.03f)*.1f;
    q36_tensor *gates[] = {&gate,&up,&up,&down};
    q36_tensor *ups[] = {&up,&gate,&up,&up};
    for (unsigned c = 0; c < 4; c++) {
        q36_layer_weights l = {.ffn_gate_shexp=gates[c],.ffn_up_shexp=ups[c],.ffn_down_shexp=&down};
        check(q36_forward_ffn_batch(&e,&l,input,output,rows,&rt),"mixed dense FFN prefill");
        for (unsigned t = 0; t < rows; t++) {
            check(q36_tensor_matvec(&e,gates[c],input+t*width,a,NULL,width,width) &&
                  q36_tensor_matvec(&e,ups[c],input+t*width,b,NULL,width,width),"independent FFN projections");
            for (unsigned i = 0; i < width; i++) {
                want[i] = q36_siluf(a[i])*b[i];
                check(isfinite(output[t*width+i]) && fabsf(output[t*width+i]-want[i]) < 1e-6f,
                      "dense prefill uses each projection's activation format");
            }
            check(q36_forward_ffn(&e,&l,input+t*width,output,&rt),"mixed dense FFN decode");
            for (unsigned i = 0; i < width; i++)
                check(isfinite(output[i]) && fabsf(output[i]-want[i]) < 1e-6f,
                      "dense decode uses each projection's activation format");
        }
    }
    free(map);
    g_q36_shape = saved;
}

static void test_vector_exp(void) {
    for (int i = -256; i <= 256; i++) {
        float x = (float)i * 0.3125f;
        float expected = expf(x);
        check(fabsf(q36_vector_expf(x) / expected - 1) < 3e-7f,
              "vector exponential F32 accuracy");
    }
    check(q36_vector_expf(-INFINITY) == 0 && isinf(q36_vector_expf(INFINITY)),
          "vector exponential range fallback");
}

static void test_f32_dot(void) {
    float w[64] = {0}, x[64];
    for (uint32_t i = 0; i < 64; i++) x[i] = 1;
    w[0] = 0x1p30f; w[16] = -0x1p30f; w[32] = 1;
    check(q36_dot_f32_strided(w,1,x,64) == 0,
          "F32 vector accumulation rounds before cancellation");
    w[1] = 1; w[2] = -0x1p30f; w[3] = 0;
    check(q36_dot_f32_strided(w,1,x,4) == 1,
          "scalar F32 tail retains the reference double sum");
}

static void test_softmax(void) {
    float x[257];
    for (uint32_t i = 0; i < 257; i++) x[i] = 1000;
    q36_softmax_inplace(x,257);
    double sum = 0;
    for (uint32_t i = 0; i < 257; i++) {
        check(fabsf(x[i] - 1.0f / 257) < 1e-8f,"uniform softmax, including its scalar tail");
        sum += x[i];
    }
    check(fabs(sum - 1) < 1e-7,"softmax probabilities sum to one");
    x[0] = -1000; x[1] = 0;
    q36_softmax_inplace(x,2);
    check(x[0] == 0 && x[1] == 1,"softmax remains finite across a large logit gap");
}

static void test_sampling_defaults(void) {
    q36_variant qwen[] = {Q36_VARIANT_35B_A3B, Q36_VARIANT_27B, Q36_VARIANT_QWEN4_35B};
    q36_engine e = {0};
    q36_sampling_options o = {0};
    for (size_t i = 0; i < sizeof(qwen)/sizeof(*qwen); i++) {
        e.variant = qwen[i];
        q36_apply_sampling_defaults(&e, Q36_THINK_NONE, &o);
        check(o.temperature == 0.7f && o.top_p == 0.8f && o.top_k == 20 &&
              o.min_p == 0 && o.presence_penalty == 1.5f, "Qwen direct reply");
        q36_apply_sampling_defaults(&e, Q36_THINK_HIGH, &o);
        check(o.temperature == 1 && o.top_p == 0.95f && o.top_k == 20 &&
              o.min_p == 0 && o.presence_penalty == (i == 0 ? 1.5f : 0), "Qwen thinking");
    }
    e.variant = Q36_VARIANT_FLASH_NEXT;
    q36_apply_sampling_defaults(&e, Q36_THINK_NONE, &o);
    check(o.temperature == 0.7f && o.top_p == 0.8f && o.top_k == 20 &&
          o.min_p == 0 && o.presence_penalty == 1.5f, "Flash Next direct reply");
    e.variant = Q36_VARIANT_INKLING;
    q36_apply_sampling_defaults(&e, Q36_THINK_NONE, &o);
    check(o.temperature == 1 && o.top_p == 1 && !o.top_k && !o.min_p &&
          !o.presence_penalty, "Inkling sampling");
    e.variant = Q36_VARIANT_MUSE;
    q36_apply_sampling_defaults(&e, Q36_THINK_NONE, &o);
    check(o.temperature == 1 && o.top_p == 0.95f && o.top_k == 64 &&
          !o.min_p && !o.presence_penalty, "Muse sampling");

    e.variant = Q36_VARIANT_27B;
    o = (q36_sampling_options){.min_p = 0.03f, .min_p_set = true, .presence_penalty_set = true};
    q36_apply_sampling_defaults(&e, Q36_THINK_HIGH, &o);
    q36_apply_sampling_defaults(&e, Q36_THINK_NONE, &o);
    check(o.temperature == 0.7f && o.min_p == 0.03f && !o.presence_penalty,
          "partial overrides survive switching modes");
}

static void test_presence_penalty(void) {
    q36_shape saved = g_q36_shape;
    g_q36_shape.n_vocab = 3;
    float logits[] = {3, 2, 1};
    q36_session s = {.logits = logits, .logits_host_valid = true};
    uint64_t rng = 1;
    q36_session_begin_sampling(&s, 1.5f);
    check(q36_session_sample(&s, 0, 0, 1, 0, &rng) == 0, "fresh reply");
    q36_session_note_output(&s, 0);
    q36_session_note_output(&s, 0);
    check(q36_session_sample(&s, 1, 1, 1, 0, &rng) == 1, "presence before top-k");
    check(q36_session_sample_excluding(&s, 1, 0, 0, 1, 0, &rng) == 0, "presence applied once");
    const int draft[] = {0, 1, 1};
    const float *row = session_sampling_logits(&s, logits, draft, 3);
    check(row[0] == 1.5f && row[1] == 0.5f && row[2] == 1, "pending draft prefix");
    check(q36_session_sample(&s, 0, 0, 1, 0, &rng) == 1, "rejected draft has no effect");
    check(logits[0] == 3 && logits[1] == 2 && logits[2] == 1, "raw logits unchanged");
    q36_session_begin_sampling(&s, 1.5f);
    check(q36_session_sample(&s, 0, 0, 1, 0, &rng) == 0, "reset between replies");
    q36_session_note_output(&s, 0);
    q36_session_begin_sampling(&s, 0);
    check(session_sampling_logits(&s, logits, draft, 3) == logits, "presence disabled");
    free(s.presence_bias);
    free(s.penalized_logits);
    g_q36_shape = saved;
}

static void test_token_logprob(void) {
    q36_shape saved = g_q36_shape;
    g_q36_shape.n_vocab = 3;
    float logits[] = {1000, -1000, 1000};
    q36_session s = {.checkpoint_valid=true, .checkpoint.len=1,
                     .logits=logits, .logits_host_valid=true};
    double lp;
    check(q36_session_token_logprob(&s,1,&lp) && fabs(lp + 2000 + log(2)) < 1e-12,
          "log probability stays finite when the target probability underflows");
    check(q36_session_token_logprob(&s,0,&lp) && fabs(lp + log(2)) < 1e-12,
          "log probability includes the last vocabulary entry");
    logits[2] = NAN;
    check(!q36_session_token_logprob(&s,0,&lp),"non-finite alternative invalidates the score");
    g_q36_shape = saved;
}

static void test_delta_state(void) {
    q36_shape saved = g_q36_shape;
    g_q36_shape.n_ssm_state = 128;
    g_q36_shape.n_ssm_dt_rank = 1;
    float state[128 * 128] = {0}, q[128] = {1}, k[128] = {1};
    float v[128], out[128], gate = -0.5f, beta = 0.5f;
    for (uint32_t i = 0; i < 128; i++) v[i] = ((int)i - 63) / 128.0f;
    for (uint32_t step = 0; step < 2; step++) {
        q36_delta_net_decode(state,q,k,v,&gate,&beta,out);
        double factor = step ? 0.5 + 0.25 * exp((double)gate) : 0.5;
        for (uint32_t i = 0; i < 128; i++) {
            double expected = factor * v[i] / sqrt(128.0);
            check(fabs(out[i] - expected) < 1e-7,"GDN analytic recurrence and query scale");
        }
        for (uint32_t i = 128; i < 128 * 128; i++)
            check(state[i] == 0,"GDN state keeps key/value orientation");
    }
    g_q36_shape = saved;
}

static void test_attention_head(void) {
    q36_shape saved = g_q36_shape;
    g_q36_shape.n_head = 2; g_q36_shape.n_head_kv = 1;
    g_q36_shape.n_head_dim = g_q36_shape.n_value_dim = 32;
    uint16_t keys[96] = {0}, values[96];
    q36_full_attn_cache cache = {.k = (uint8_t *)keys, .v = (uint8_t *)values,
        .type_k = Q36_KV_CACHE_F16, .type_v = Q36_KV_CACHE_F16,
        .k_row_bytes = 64, .v_row_bytes = 64, .len = 3, .cap = 3};
    float q[32] = {0}, gate[32] = {0}, out[32], scores[3], sinks[2] = {0};
    for (uint32_t i = 0; i < 96; i++)
        values[i] = q36_f32_to_f16(i < 32 ? 0.5f : i < 64 ? -0.25f : 4096);
    for (uint32_t h = 0; h < 2; h++) {
        q36_full_attn_head(out,scores,&cache,q,gate,h,1,NULL,NULL);
        for (uint32_t i = 0; i < 32; i++)
            check(out[i] == 0.0625f,"grouped attention ignores future cache rows and applies its gate");
        q36_full_attn_head(out,scores,&cache,q,gate,h,1,sinks,NULL);
        for (uint32_t i = 0; i < 32; i++)
            check(fabsf(out[i] - 1.0f / 24) < 1e-7f,"attention sink participates only in the denominator");
    }
    g_q36_shape = saved;
}

static void test_packed_projections(void) {
    q36_tensor pair = {.type=Q36_TENSOR_Q8_0,.ndim=2,.dim={256,260},
        .rel_offset=32,.abs_offset=96,.bytes=260*272,.elements=260*256};
    q36_tensor views[2], *down, *inject;
    q36_q4_projection_pair(views,&down,&inject,&pair,256,256,4);
    check(down->dim[1] == 256 && down->abs_offset == pair.abs_offset &&
          down->bytes == 256*272,"packed projection prefix");
    check(inject->dim[1] == 4 && inject->abs_offset == down->abs_offset+down->bytes &&
          inject->rel_offset == down->rel_offset+down->bytes && inject->elements == 4*256 &&
          inject->bytes+down->bytes == pair.bytes,"packed projection tail");
}

static void test_ngram(void) {
    g_q36_q4_ple.multiplier[0] = 3;
    g_q36_q4_ple.multiplier[1] = 5;
    g_q36_q4_ple.multiplier[2] = 7;
    for (uint32_t i = 0; i < 16; i++) {
        g_q36_q4_ple.head_vocab[i] = 101 + i;
        g_q36_q4_ple.head_offset[i] = i * 200;
    }
    int prev[3] = {12,248044,37};
    uint32_t rows[16];
    q36_q4_ple_step(11,prev,rows);
    for (uint32_t h = 0; h < 16; h++) {
        uint64_t hash = (11u * 3u) ^ (12u * 5u);
        if (h >= 8) hash ^= (uint64_t)248044 * 7;
        check(rows[h] == hash % (101 + h) + h * 200,"n-gram hash and EOS boundary");
    }
    check(prev[0] == 11 && prev[1] == 12 && prev[2] == 248044,"n-gram history advance");
    FILE *fp = tmpfile();
    check(fp != NULL,"temporary n-gram file");
    float values[160];
    for (uint32_t i = 0; i < 160; i++) values[i] = (float)i / 16;
    check(fwrite(values,sizeof(float),160,fp) == 160 && fflush(fp) == 0,"n-gram fixture write");
    q36_model m = {.ngram_fd = fileno(fp),.ngram = {.type = Q36_TENSOR_F32,.dim = {160,1}}};
    uint32_t id = 0;
    float result[160];
    check(q36_q4_ngram_read(&m,&id,1,result) && !memcmp(values,result,sizeof(values)),"disk n-gram gather");
    m.ngram.dim[0] = 128;
    result[128] = -1;
    check(q36_q4_ngram_read(&m,&id,1,result) && result[128] == -1 &&
          !memcmp(values,result,128*sizeof(float)),"Qwen4 35B n-gram width");
    m.ngram.dim[0] = 160;
    id = 1;
    check(!q36_q4_ngram_read(&m,&id,1,result),"n-gram row bounds");
    m.ngram.dim[1] = 2;
    check(!q36_q4_ngram_read(&m,&id,1,result),"truncated n-gram read");
    q36_block_q8_0 blocks[2][4];
    for (uint32_t r = 0; r < 2; r++) {
        for (uint32_t b = 0; b < 4; b++) {
            blocks[r][b].d = q36_f32_to_f16((float)(b + 1) / 8);
            for (int j = 0; j < 32; j++) blocks[r][b].qs[j] = j - 16 + (int)r;
        }
    }
    check(fwrite(blocks,sizeof(blocks),1,fp) == 1 && fflush(fp) == 0,"Q8_0 engram fixture write");
    m.ngram = (q36_tensor){.type=Q36_TENSOR_Q8_0,.ndim=2,.dim={128,2},
                           .abs_offset=sizeof(values),.bytes=sizeof(blocks)};
    float gathered[256];
    const uint32_t ids[] = {1,0};
    check(q36_q4_ngram_read(&m,ids,2,gathered),"disk Q8_0 engram gather");
    for (uint32_t r = 0; r < 2; r++)
        for (int j = 0; j < 128; j++)
            check(gathered[r * 128 + j] == (float)(j % 32 - 16 + (int)ids[r]) * (j / 32 + 1) / 8,
                  "Q8_0 engram signed values, scale and row stride");
    fclose(fp);
}

static void test_sparse_tail(void) {
    g_q36_shape = Q36_SHAPE_35B_A3B;
    g_q36_shape.n_embd = 2560;
    g_q36_shape.n_layer = 48;
    g_q36_shape.n_ssm_dt_rank = 48;
    q36_q4_state st;
    q36_engine e = {.backend=Q36_BACKEND_VULKAN};
    q36_q4_state_init(&st,2054,&e,1);
    check(!st.lin_state && !st.lin_hist && !st.attn_k && !st.attn_v && !st.idx_k,
          "Vulkan owns recurrent state and KV storage");
    q36_q4_state_free(&st);
    e.backend=Q36_BACKEND_CPU;
    q36_q4_state_init(&st,2054,&e,1);
    size_t bytes = 2560u * 512 * 4 + 512 * 4;
    float *map = xcalloc(1,bytes);
    q36_model m = {.map = (const uint8_t *)map,.size = bytes};
    q36_tensor q = {.type=Q36_TENSOR_F32,.ndim=2,.dim={2560,512},.elements=2560u * 512};
    q36_tensor k = q; k.dim[1] = 128; k.elements = 2560u * 128;
    q36_tensor norm = {.type=Q36_TENSOR_F32,.ndim=1,.dim={128},.elements=128,.abs_offset=2560u * 512 * 4};
    for (uint32_t i = 0; i < 128; i++) map[norm.abs_offset / 4 + i] = 1;
    q36_layer_weights l = {.indexer_q_proj=&q,.indexer_k_proj=&k,.indexer_q_norm=&norm,.indexer_k_norm=&norm};
    float input[2560] = {0};
    int32_t *selected;
    uint32_t count = q36_q4_select(&m,&l,3,&st,input,0,&selected);
    check(count == 1 && !selected,"dense prefix needs no sparse index");
    count = q36_q4_select(&m,&l,3,&st,input,2053,&selected);
    check(count == 2050,"sparse attention selection budget and tail");
    for (uint32_t i = 0; i < 2048; i++) check(selected[i] == (int32_t)i,"sparse attention stable ties");
    check(selected[2048] == 2052 && selected[2049] == 2053,"incomplete sparse attention block stays visible");
    free(selected);
    for (uint32_t i=0; i<12; i++) {
        st.attn_k[((uint64_t)i*st.cap+2053)*512+511]=i+1;
        st.attn_v[(uint64_t)i*st.cap*512]=i+2;
        st.idx_k[((uint64_t)i*st.cap+1)*128]=i+3;
    }
    check(q36_q4_reserve(&st,2055,2070) && st.cap == 2070,"attention cache growth");
    for (uint32_t i=0; i<12; i++)
        check(st.attn_k[((uint64_t)i*st.cap+2053)*512+511]==i+1 &&
              st.attn_v[(uint64_t)i*st.cap*512]==i+2 &&
              st.idx_k[((uint64_t)i*st.cap+1)*128]==i+3,"CPU cache rows survive stride change");
    q36_q4_state_free(&st);
    free(map);
}

static void test_steering_bank(void) {
    q36_shape saved = g_q36_shape;
    g_q36_shape = Q36_SHAPE_35B_A3B;
    q36_engine e = {.backend=Q36_BACKEND_CPU,.variant=Q36_VARIANT_QWEN4_35B};
    q36_session s = {.engine=&e};
    size_t count = Q36_N_LAYER * Q36_N_EMBD;
    float *dirs = xcalloc(count,sizeof(float));
    dirs[count-1] = 1;
    check(q36_engine_set_steering_bank(&e,dirs),"worker steering bank");
    check(!q36_session_set_directional_steering(&s,-0.5f,2),"worker steering scales");
    check(!q36_q4_steering_scale(&s,0,true) && q36_q4_steering_scale(&s,39,true)==2 &&
          q36_q4_steering_scale(&s,39,false)==-0.5f,"sparse global layer indices");
    q36_engine_set_steering_bank(&e,NULL);
    check(!e.directional_steering_hash && !q36_q4_steering_scale(&s,39,true),"disconnected worker");
    dirs = xcalloc(count,sizeof(float));
    dirs[count-1] = NAN;
    check(!q36_engine_set_steering_bank(&e,dirs),"nonfinite steering bank");
    q36_engine_set_steering_bank(&e,NULL);
    g_q36_shape = saved;
}

static void lora_str(FILE *fp, const char *s) {
    uint64_t n = strlen(s);
    fwrite(&n,8,1,fp); fwrite(s,1,n,fp);
}

typedef struct { const char *name; uint64_t in, out; uint32_t type; } lora_entry;

/* Write a small adapter whose F16 values count upward from 1/64. */
static bool lora_binds(const char *arch, float alpha, const lora_entry *t, uint64_t n, q36_q4_lora *lora) {
    char path[] = "/tmp/q36-lora-XXXXXX";
    int fd = mkstemp(path);
    FILE *fp = fdopen(fd,"wb");
    check(fp != NULL,"LoRA fixture");
    uint32_t head[] = {0x46554747u,3}, str = 8, f32 = 6;
    uint64_t counts[] = {n,4};
    fwrite(head,4,2,fp); fwrite(counts,8,2,fp);
    const char *kv[][2] = {{"general.type","adapter"},{"adapter.type","lora"},{"general.architecture",arch}};
    for (unsigned i = 0; i < 3; i++) { lora_str(fp,kv[i][0]); fwrite(&str,4,1,fp); lora_str(fp,kv[i][1]); }
    lora_str(fp,"adapter.lora.alpha"); fwrite(&f32,4,1,fp); fwrite(&alpha,4,1,fp);
    uint64_t offset = 0;
    for (uint64_t i = 0; i < n; i++) {
        uint32_t dims = 2;
        lora_str(fp,t[i].name); fwrite(&dims,4,1,fp);
        fwrite(&t[i].in,8,1,fp); fwrite(&t[i].out,8,1,fp);
        fwrite(&t[i].type,4,1,fp); fwrite(&offset,8,1,fp);
        offset += (t[i].in*t[i].out*(t[i].type ? 2 : 4)+31)/32*32;
    }
    while (ftell(fp)%32) fputc(0,fp);
    for (uint64_t i = 0; i < offset/2; i++) {
        uint16_t h = q36_f32_to_f16((float)(i%16+1)/64);
        fwrite(&h,2,1,fp);
    }
    fclose(fp);
    q36_tensor q = {.ndim=2,.dim={8,6}}, o = {.ndim=2,.dim={6,8}};
    q36_weights *w = xcalloc(1,sizeof(*w));
    w->layer[3].attn_q = &q; w->layer[3].attn_output = &o;
    *lora = (q36_q4_lora){0};
    model_open(&lora->model,path,false);
    unlink(path);
    bool ok = q36_q4_lora_bind(lora,w,0.5f);
    free(w);
    return ok;
}

static void test_lora(void) {
    q36_shape saved = g_q36_shape;
    g_q36_shape = Q36_SHAPE_35B_A3B;
    g_q36_shape.arch = "qwen4exp";
    const lora_entry good[] = {
        {"blk.3.attn_q.weight.lora_a",8,2,1}, {"blk.3.attn_q.weight.lora_b",2,6,1},
        {"blk.3.attn_output.weight.lora_a",6,4,1}, {"blk.3.attn_output.weight.lora_b",4,8,1},
    };
    q36_q4_lora *lora = xcalloc(1,sizeof(*lora));
    check(lora_binds("qwen4exp",8,good,4,lora),"valid LoRA");
    const q36_q4_lora_pair *p = lora->layer[3];
    check(lora->rank==4 && p[Q4_LORA_Q].scale==2 && p[Q4_LORA_OUT].scale==1 &&
          !p[Q4_LORA_K].rank && !p[Q4_LORA_V].rank,"LoRA scale is strength*alpha/rank");
    /* A rows are 1..8 and 9..16 over 64; B follows in the next aligned block. */
    q36_layer_weights l = {.lora=p};
    float x[8], y[6], want[6];
    for (unsigned i = 0; i < 8; i++) x[i] = i ? 0 : 64;
    for (unsigned i = 0; i < 6; i++) {
        y[i] = 100;
        want[i] = 100+2*(q36_f16_to_f32(p[Q4_LORA_Q].b[2*i])*1+q36_f16_to_f32(p[Q4_LORA_Q].b[2*i+1])*9);
    }
    q36_q4_lora_apply(&l,Q4_LORA_Q,x,y);
    for (unsigned i = 0; i < 6; i++) check(y[i]==want[i] && y[i]>100,"LoRA adds scale*B*A*x");
    q36_q4_lora_apply(&l,Q4_LORA_K,x,y);
    check(y[0]==want[0],"projection without a pair is unchanged");
    model_close(&lora->model);

    static const struct { const char *what, *arch; float alpha; uint64_t n; unsigned at; lora_entry swap; } bad[] = {
        {"architecture","qwen35moe",8,4,0,{"blk.3.attn_q.weight.lora_a",8,2,1}},
        {"alpha","qwen4exp",0,4,0,{"blk.3.attn_q.weight.lora_a",8,2,1}},
        {"missing pair","qwen4exp",8,3,0,{"blk.3.attn_q.weight.lora_a",8,2,1}},
        {"input width","qwen4exp",8,4,0,{"blk.3.attn_q.weight.lora_a",10,2,1}},
        {"rank mismatch","qwen4exp",8,4,1,{"blk.3.attn_q.weight.lora_b",4,6,1}},
        {"output width","qwen4exp",8,4,1,{"blk.3.attn_q.weight.lora_b",2,8,1}},
        {"tensor type","qwen4exp",8,4,0,{"blk.3.attn_q.weight.lora_a",8,2,0}},
        {"layer without the projection","qwen4exp",8,4,0,{"blk.4.attn_q.weight.lora_a",8,2,1}},
        {"unsupported target","qwen4exp",8,4,0,{"blk.3.ffn_gate_inp.weight.lora_a",8,2,1}},
    };
    for (unsigned i = 0; i < sizeof(bad)/sizeof(*bad); i++) {
        lora_entry t[4];
        memcpy(t,good,sizeof(t));
        t[bad[i].at] = bad[i].swap;
        check(!lora_binds(bad[i].arch,bad[i].alpha,t,bad[i].n,lora),bad[i].what);
        model_close(&lora->model);
    }
    /* A complete pair for a target we do not apply must not be dropped. */
    lora_entry extra[] = {good[0],good[1],{"blk.0.attn_qkv.weight.lora_a",8,2,1},{"blk.0.attn_qkv.weight.lora_b",2,6,1}};
    check(!lora_binds("qwen4exp",8,extra,4,lora),"unapplied LoRA target");
    model_close(&lora->model);
    free(lora);
    g_q36_shape = saved;
}

/* A complete loop file, except for the tensor and metadata changes a case asks for. */
static bool loop_binds(uint32_t end, const char *drop, const char *add, const char *narrow, q36_q4_loop *loop) {
    char path[] = "/tmp/q36-loop-XXXXXX";
    FILE *fp = fdopen(mkstemp(path),"wb");
    check(fp != NULL,"loop fixture");
    struct { char name[64]; uint64_t dim[3]; } t[64];
    uint64_t n = 0, zero = 0, bytes = 0;
    const uint64_t E = Q36_N_EMBD, H = 4*E;
    for (unsigned p = 2; p <= 3; p++) for (int il = 11; il < 28; il += 4) {
        static const char *const part[2][6] = {{"norm_s","norm_a","a","b","gs","gm"},{"norm","","mix","mix","gamma","opd"}};
        for (unsigned i = 0; i < 6; i++) {
            bool entry = il == 11;
            if (!entry && i == 1) continue;
            if (entry) snprintf(t[n].name,64,"loop%u.entry_%s.weight",p,part[0][i]);
            else snprintf(t[n].name,64,"blk.%d.loop%u_mix_%s.weight",il,p,i == 2 ? "a" : i == 3 ? "b" : part[1][i]);
            uint64_t *d = t[n].dim;
            d[0] = i == 2 ? (entry ? 2*H : H) : i == 3 ? 2 : E;
            d[1] = i == 2 ? 2 : i == 3 ? H : 4;
            d[2] = i > 3 ? p-1 : 1;
            if (drop && !strcmp(drop,t[n].name)) continue;
            if (narrow && !strcmp(narrow,t[n].name)) d[1]--;
            n++;
        }
    }
    if (add) { snprintf(t[n].name,64,"%s",add); t[n].dim[0] = 2; t[n].dim[1] = t[n].dim[2] = 1; n++; }
    uint32_t head[] = {0x46554747u,3}, str = 8, u32 = 4, start = 12, dims, f32 = 0;
    uint64_t counts[] = {n,4};
    fwrite(head,4,2,fp); fwrite(counts,8,2,fp);
    lora_str(fp,"general.type"); fwrite(&str,4,1,fp); lora_str(fp,"looped-qwen4-loop");
    lora_str(fp,"general.architecture"); fwrite(&str,4,1,fp); lora_str(fp,"qwen4exp");
    lora_str(fp,"qwen4exp.loop.start"); fwrite(&u32,4,1,fp); fwrite(&start,4,1,fp);
    lora_str(fp,"qwen4exp.loop.end"); fwrite(&u32,4,1,fp); fwrite(&end,4,1,fp);
    for (uint64_t i = 0; i < n; i++) {
        dims = t[i].dim[2] > 1 ? 3 : 2;
        lora_str(fp,t[i].name); fwrite(&dims,4,1,fp); fwrite(t[i].dim,8,dims,fp);
        fwrite(&f32,4,1,fp); fwrite(&bytes,8,1,fp);
        bytes += (t[i].dim[0]*t[i].dim[1]*t[i].dim[2]*4+31)/32*32;
    }
    while (ftell(fp)%32) fputc(0,fp);
    fseek(fp,(long)bytes-1,SEEK_CUR); fwrite(&zero,1,1,fp);
    fclose(fp);
    *loop = (q36_q4_loop){0};
    model_open(&loop->model,path,false);
    unlink(path);
    return q36_q4_loop_bind(loop);
}

static void test_loop(void) {
    q36_shape saved = g_q36_shape;
    g_q36_shape = Q36_SHAPE_35B_A3B;
    g_q36_shape.arch = "qwen4exp";
    for (uint32_t passes = 1; passes <= 3; passes++) {
        bool seen[Q4_SLOTS] = {0};
        uint32_t runs[64] = {0}, last = 0;
        check(q36_q4_steps(39,passes) == 40+16*(passes-1),"loop step count");
        for (uint32_t i = 0; i < q36_q4_steps(39,passes); i++) {
            q36_q4_step q = q36_q4_step_at(i,passes);
            check(q.slot < Q4_SLOTS && !seen[q.slot] && q.slot != 40 && q.slot%4 == q.il%4,"loop cache slots");
            check(!i || q.il == last+1 || (last == 27 && q.il == 12),"loop layer order");
            check(q.pass || q.slot == q.il,"first pass keeps the plain slots");
            seen[q.slot] = true; runs[q.il]++; last = q.il;
        }
        for (uint32_t il = 0; il < 40; il++) check(runs[il] == (il >= 12 && il < 28 ? passes : 1),"loop pass count");
        check(passes == 1 || q36_q4_loop_gate(passes,3,3,passes-1)+1 == q36_q4_loop_gate(passes,4,0,0),"loop gate rows");
    }
    q36_q4_loop *loop = xcalloc(1,sizeof(*loop));
    check(loop_binds(28,NULL,NULL,NULL,loop),"valid loop file"); model_close(&loop->model);
    check(!loop_binds(24,NULL,NULL,NULL,loop),"other loop range"); model_close(&loop->model);
    check(!loop_binds(28,"blk.19.loop3_mix_b.weight",NULL,NULL,loop),"missing mixer"); model_close(&loop->model);
    check(!loop_binds(28,NULL,"blk.13.loop3_lora.weight",NULL,loop),"unapplied loop tensor"); model_close(&loop->model);
    check(!loop_binds(28,NULL,NULL,"loop2.entry_gs.weight",loop),"loop tensor shape"); model_close(&loop->model);
    free(loop);
    g_q36_shape = saved;
}

static void test_layer_slices(const char *path) {
    q36_engine e = {.backend=Q36_BACKEND_CPU};
    model_open(&e.model,path,false);
    config_validate_model(&e.model);
    e.variant=g_q36_shape.variant;
    q36_q4_bind(&e.weights,&e.model,NULL);
    q36_q4_open_ngrams(&e.model,path);
    g_q36_q4_threads = 16;
    g_q36_q4_streaming = true;
    q36_q4_state full, prefix, suffix;
    q36_session s = {.engine=&e};
    q36_q4_state_init(&full,2,&e,1);
    q36_q4_state_init(&prefix,2,&e,1);
    q36_q4_state_init(&suffix,2,&e,1);
    float residual[10240];
    float *want = xmalloc(Q36_N_VOCAB*sizeof(float));
    float *got = xmalloc(Q36_N_VOCAB*sizeof(float));
    int tokens[] = {9707,11};
    for (uint32_t pos = 0; pos < 2; pos++) {
        s.runtime=&full;
        check(q36_q4_forward_slice_token(&s,tokens[pos],pos,0,Q36_N_LAYER-1,NULL,want,NULL,NULL),"CPU reference token");
        s.runtime=&prefix;
        check(q36_q4_forward_slice_token(&s,tokens[pos],pos,0,25,NULL,
                                        NULL,residual,NULL),"CPU prefix HC streams");
        s.runtime=&suffix;
        check(q36_q4_forward_slice_token(&s,tokens[pos],pos,26,Q36_N_LAYER-1,residual,
                                        got,NULL,NULL),"CPU suffix and output HC mix");
        check(q36_all_finite(got,Q36_N_VOCAB) &&
              !memcmp(want,got,Q36_N_VOCAB*sizeof(float)),"CPU layer-slice logits are bit identical");
    }
    q36_q4_state_free(&full); q36_q4_state_free(&prefix); q36_q4_state_free(&suffix);
    free(want); free(got); model_close(&e.model);
    puts("CPU HC layer slices, PLE and recurrent history: two bit-identical positions");
}

/* The server schedules token-only checkpoints itself, so reading one must not
 * run the model, and any other payload must be left ready for a normal load. */
static void test_replay_tokens(void) {
    uint32_t vocab = g_q36_shape.n_vocab;
    g_q36_shape.n_vocab = 100;
    q36_session s = {.ctx_size = 8};
    static const struct { uint32_t version, count, stored; int32_t token; int want; } cases[] = {
        {Q36_PAYLOAD_VERSION_TOKEN_ONLY, 3, 3, 7, 1},
        {Q36_PAYLOAD_VERSION_TYPED_KV, 3, 3, 7, 0},
        {Q36_PAYLOAD_VERSION_TOKEN_ONLY, 8, 8, 7, -1},  /* no room to decode */
        {Q36_PAYLOAD_VERSION_TOKEN_ONLY, 0, 0, 7, -1},
        {Q36_PAYLOAD_VERSION_TOKEN_ONLY, 3, 2, 7, -1},  /* truncated */
        {Q36_PAYLOAD_VERSION_TOKEN_ONLY, 3, 3, 100, -1},
        {Q36_PAYLOAD_VERSION_TOKEN_ONLY, 3, 3, -1, -1},
    };
    for (size_t i = 0; i < sizeof(cases)/sizeof(*cases); i++) {
        FILE *fp = tmpfile();
        check(fp != NULL,"replay checkpoint file");
        q36_payload_header h = {Q36_PAYLOAD_MAGIC, cases[i].version, cases[i].count};
        fwrite("text",1,4,fp);  /* payloads follow the rendered text */
        fwrite(&h,sizeof(h),1,fp);
        for (uint32_t t = 0; t < cases[i].stored; t++) fwrite(&cases[i].token,sizeof(int32_t),1,fp);
        fseeko(fp,4,SEEK_SET);
        q36_tokens out = {0};
        char err[160] = {0};
        uint64_t bytes = sizeof(h) + cases[i].stored*sizeof(int32_t);
        int rc = q36_session_payload_replay_tokens(&s,fp,bytes,&out,err,sizeof(err));
        check(rc == cases[i].want,"replay checkpoint result");
        if (rc == 1) check(out.len == 3 && out.v[2] == 7 && ftello(fp) == (off_t)(4+bytes),"replay tokens");
        if (rc == 0) check(ftello(fp) == 4,"state payload rewound");
        if (rc < 0) check(err[0] != 0,"replay error text");
        q36_tokens_free(&out);
        fclose(fp);
    }
    g_q36_shape.n_vocab = vocab;
}

int main(int argc, char **argv) {
    test_replay_tokens();
    test_cache_defaults();
    test_cache_layout();
    test_vision_prefix();
    test_q2_0(); test_activation_rounding(); test_bf16_activation(); test_gdn_norm(); test_rms_norm();
    test_vector_exp(); test_f32_dot(); test_softmax(); test_token_logprob();
    test_sampling_defaults(); test_presence_penalty();
    test_delta_state(); test_dense_mixed_ffn();
    test_attention_head(); test_packed_projections(); test_ngram(); test_sparse_tail(); test_steering_bank(); test_lora(); test_loop();
    puts("Quantization, GDN/RMS norms, n-grams and sparse attention: OK");
    if (argc == 2) test_layer_slices(argv[1]);
    return 0;
}
