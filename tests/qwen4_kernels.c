#include "../q36.c"

static bool context_scores(void) {
    const uint32_t counts[]={16384,25000,65536};
    const char *setting=getenv("Q36_VK_FLASH_OPS");
    char *saved=setting ? strdup(setting) : NULL;
    bool ok=true;
    for (uint32_t test=0; ok && test<6; test++) {
        setenv("Q36_VK_FLASH_OPS",test<3 ? "0" : "1",1);
        uint32_t n=counts[test%3], stride=(n+1)*4;
        if (stride<65536) stride=65536;
        uint64_t key_bytes=(uint64_t)n*512*4, score_bytes=(uint64_t)3*stride;
        float *data=xmalloc(key_bytes), *got=xmalloc(score_bytes), *want=xmalloc(n*4);
        for (uint64_t i=0; i<key_bytes/4; i++) data[i]=(int)(i%97)*.003f-.1f;
        q36_q4_gpu g={.batch=true,.tokens=3,.score_stride=stride,.qwen4=test>=3};
        q36_gpu_tensor *keys=q36_gpu_tensor_alloc(key_bytes), *single=q36_gpu_tensor_alloc(n*4);
        g.base[Q4_Q]=g.v[Q4_Q]=q36_gpu_tensor_alloc(3*65536);
        g.scores=q36_gpu_tensor_alloc(score_bytes);
        ok=keys && single && g.v[Q4_Q] && g.scores &&
            q36_gpu_tensor_write(keys,0,data,key_bytes);
        for (uint64_t i=0; i<score_bytes/4; i++) got[i]=-123.0f;
        ok=ok && q36_gpu_tensor_write(g.scores,0,got,score_bytes);
        for (uint32_t t=0; ok && t<3; t++) {
            for (uint32_t i=0; i<512; i++) data[i]=(int)(i%41)*.02f-.2f+t*.1f;
            ok=q36_gpu_tensor_write(g.v[Q4_Q],(uint64_t)t*65536,data,512*4);
        }
        if (ok) ok=q36_q4_gpu_op(&g,16,128,n,g.scores,keys,g.v[Q4_Q],keys,keys,keys,n,n*4-1,0,1) &&
            q36_gpu_tensor_read(g.scores,0,got,score_bytes);
        for (uint32_t t=0; ok && t<3; t++) {
            q36_gpu_tensor *query=q36_gpu_tensor_view(g.v[Q4_Q],(uint64_t)t*65536,512*4);
            ok=query && q36_q4_gpu_op(NULL,16,128,n,single,keys,query,keys,keys,keys,n,n*4-1+t,0,1) &&
                q36_gpu_tensor_read(single,0,want,n*4) &&
                !memcmp((uint8_t *)got+(uint64_t)t*stride,want,n*4);
            for (uint32_t i=n; ok && i<stride/4; i++)
                ok=got[(uint64_t)t*stride/4+i]==-123.0f;
            q36_gpu_tensor_free(query);
        }
        q36_gpu_tensor_free(keys); q36_gpu_tensor_free(single);
        q36_gpu_tensor_free(g.v[Q4_Q]); q36_gpu_tensor_free(g.scores);
        free(data); free(got); free(want);
    }
    if (saved) { setenv("Q36_VK_FLASH_OPS",saved,1); free(saved); }
    else unsetenv("Q36_VK_FLASH_OPS");
    fprintf(stderr,"64K/100K/256K batched QSA scores match serial scores bit for bit: %s\n",ok ? "OK" : "FAIL");
    return ok;
}

static bool resident_stream_errors(void) {
    uint8_t map[64] = {0}, frame[32] = {0};
    q36_gpu_tensor *out = q36_gpu_tensor_alloc(16);
    bool ok = out != NULL;
    for (uint32_t test = 0; ok && test < 4; test++) {
        memset(frame,0,sizeof(frame));
        frame[7] = test == 1 ? 16 : 8;
        frame[15] = test == 2 ? 20 : 16;
        FILE *file = tmpfile();
        if (!file) { ok = false; break; }
        uint32_t bytes = test == 0 ? 8 : test == 3 ? 20 : 16;
        ok = fwrite(frame,1,bytes,file) == bytes;
        rewind(file);
        ok = ok && !q36_gpu_cache_model_range_from_fd(map,sizeof(map),8,16,fileno(file)) &&
                   !q36_gpu_cached_copy(out,0,map,sizeof(map),8,16) &&
                   !q36_gpu_cached_tensor(map,sizeof(map),8,16);
        fclose(file);
    }
    q36_gpu_tensor_free(out);
    fprintf(stderr,"Resident stream rejects truncated/mismatched frames without publishing weights: %s\n",ok ? "OK" : "FAIL");
    return ok;
}

static bool suffix_cache_growth(void) {
    q36_q4_gpu *g = xcalloc(1,sizeof(*g));
    g->first = 26; g->last = Q36_N_LAYER - 1;
    g->cache=(q36_q4_cache){Q36_KV_CACHE_Q8_0,Q36_KV_CACHE_Q4_0,false,false};
    bool ok = q36_q4_gpu_reserve(g,2,0);
    uint8_t want[1088], got[1088];
    const uint32_t row_bytes[] = {544,288,128*sizeof(float)};
    for (uint32_t il = 3; ok && il < Q36_N_LAYER; il += 4) {
        if (il < g->first) {
            ok = !g->k[il] && !g->value[il] && !g->index[il];
            continue;
        }
        q36_gpu_tensor *buffers[] = {g->k[il],g->value[il],g->index[il]};
        for (uint32_t b = 0; ok && b < 3; b++) {
            for (uint32_t i = 0; i < 2*row_bytes[b]; i++) want[i] = il+b+i;
            ok = q36_gpu_tensor_write(buffers[b],0,want,2*row_bytes[b]);
        }
    }
    ok = ok && q36_q4_gpu_reserve(g,5,2);
    for (uint32_t il = 27; ok && il < Q36_N_LAYER; il += 4) {
        q36_gpu_tensor *buffers[] = {g->k[il],g->value[il],g->index[il]};
        for (uint32_t b = 0; ok && b < 3; b++) {
            for (uint32_t i = 0; i < 2*row_bytes[b]; i++) want[i] = il+b+i;
            ok = q36_gpu_tensor_bytes(buffers[b])==5*row_bytes[b] &&
                 q36_gpu_tensor_read(buffers[b],0,got,2*row_bytes[b]) &&
                 !memcmp(want,got,2*row_bytes[b]);
        }
    }
    q36_q4_gpu_free(g);
    fprintf(stderr,"Suffix-only KV/index cache growth preserves existing rows: %s\n",ok ? "OK" : "FAIL");
    return ok;
}

static void hadamard(float *x, uint32_t n, uint32_t width) {
    for (uint32_t s=1;s<width;s*=2) {
        for (uint32_t i=0;i<n;i+=2*s) for (uint32_t j=i;j<i+s;j++) {
            float a=x[j], b=x[j+s];
            x[j]=a+b;
            x[j+s]=a-b;
        }
    }
    for (uint32_t i=0;i<n;i++) x[i]*=1.0f/sqrtf(width);
}

/* Three nonconsecutive rows exercise both halves of each packed scale word,
 * signed Q8 data, Q4 nibbles, and the two GQA heads after cache growth. */
static unsigned aligned_kv_byte(unsigned index, unsigned row_bytes, bool key) {
    unsigned bytes=key ? 34 : 18, row=index/row_bytes;
    unsigned block=(index%row_bytes)/bytes, col=(index%row_bytes)%bytes;
    if (col<2) return row*row_bytes+2*block+col;
    col-=2;
    return row*row_bytes+32+block*(bytes-2)+(key ? 4*(col%8)+col/8 : col);
}

static bool packed_attention(q36_kv_cache_type k, q36_kv_cache_type v, bool aligned, bool qwen4) {
    enum {n=512, rows=8, stride=n+64};
    uint32_t kb=q36_kv_cache_row_bytes(k,n), vb=q36_kv_cache_row_bytes(v,n);
    uint8_t keys[rows*n*2], values[rows*n*2];
    float q[n], gate[2*n]={0}, got[n], expect[n];
    const uint32_t selected[]={7,1,4};
    q36_q4_gpu *g=xcalloc(1,sizeof(*g));
    g->first=g->last=3;
    g->qwen4=true;
    g->cache=(q36_q4_cache){k,v,aligned,false};
    uint32_t layout=aligned ? Q36_GPU_QWEN4_KV_ALIGNED : 0;
    bool ok=q36_q4_gpu_reserve(g,rows,0);
    uint32_t bytes[]={sizeof(got),sizeof(q),sizeof(gate),sizeof(selected)};
    q36_gpu_tensor *buf[4];
    q36_gpu_tensor *batch_k=q36_gpu_tensor_alloc((rows-1)*stride*sizeof(float));
    q36_gpu_tensor *batch_v=q36_gpu_tensor_alloc((rows-1)*stride*sizeof(float));
    ok=ok && batch_k && batch_v;
    for (unsigned i=0;i<4;i++) {
        buf[i]=q36_gpu_tensor_alloc(bytes[i]);
        if (!buf[i]) ok=false;
    }
    for (uint32_t t=0;t<rows;t++) {
        float key[n], value[n];
        for (uint32_t j=0;j<n;j++) {
            q[j]=sinf(j*.031f);
            key[j]=sinf(j*.045f+t)*.3f;
            value[j]=cosf(j*.1f+t*.3f)*(1+j%11);
        }
        ok=ok && q36_gpu_tensor_write(buf[1],0,key,sizeof(key)) &&
            q36_gpu_tensor_write(buf[0],0,value,sizeof(value));
        if (k!=Q36_KV_CACHE_F16) {
            ok=ok && q36_q4_gpu_rotate(NULL,buf[1],256,2);
            hadamard(key,n,256);
        }
        if (v!=Q36_KV_CACHE_F16) {
            ok=ok && q36_q4_gpu_rotate(NULL,buf[0],64,2);
            hadamard(value,n,64);
        }
        bool refit=!qwen4 && k==Q36_KV_CACHE_Q8_0 && v==Q36_KV_CACHE_Q8_0;
        if (refit) q36_quant_q8_0_fit(key,keys+t*kb,n);
        else if (k==Q36_KV_CACHE_Q4_0) q36_quant_q4_0_key(key,keys+t*kb,n);
        else q36_kv_cache_store_row(keys+t*kb,k,key,n);
        if (refit) q36_quant_q8_0_fit(value,values+t*vb,n);
        else if (v==Q36_KV_CACHE_Q4_0 && (k==Q36_KV_CACHE_Q4_0 || (qwen4 && k==Q36_KV_CACHE_Q8_0)))
            q36_quant_q4_0_search(value,values+t*vb,n);
        else if (v==Q36_KV_CACHE_Q4_0) q36_quant_q4_0_value(value,values+t*vb,n);
        else q36_kv_cache_store_row(values+t*vb,v,value,n);
        if (t==0) ok=ok && q36_gpu_qwen4_kv_store(g->k[3],g->value[3],buf[1],buf[0],t,rows,k,v,1,0,aligned,qwen4);
        else {
            size_t off=(t-1)*stride*sizeof(float);
            ok=ok && q36_gpu_tensor_copy(batch_k,off,buf[1],0,sizeof(key)) &&
                q36_gpu_tensor_copy(batch_v,off,buf[0],0,sizeof(value));
        }
    }
    ok=ok && q36_gpu_qwen4_kv_store(g->k[3],g->value[3],batch_k,batch_v,1,rows,k,v,rows-1,stride,aligned,qwen4);
    q36_gpu_tensor_free(batch_k);
    q36_gpu_tensor_free(batch_v);
    ok=ok && q36_q4_gpu_reserve(g,rows+3,rows);
    uint8_t packed[rows*n*2];
    for (unsigned i=0;ok && i<2;i++) {
        uint32_t row_bytes=i ? vb : kb, len=rows*row_bytes;
        const uint8_t *want=i ? values : keys;
        ok=q36_gpu_tensor_read(i ? g->value[3] : g->k[3],0,packed,len);
        for (uint32_t j=0;ok && j<len;j++) {
            uint32_t o=aligned ? aligned_kv_byte(j,row_bytes,i==0) : j;
            if (packed[o]==want[j]) continue;
            fprintf(stderr,"%s byte %u after growth: GPU %02x, CPU %02x\n",
                i ? "value" : "key",j,packed[o],want[j]);
            ok=false;
        }
    }
    ok=ok && q36_gpu_tensor_write(buf[1],0,q,sizeof(q));
    if (k!=Q36_KV_CACHE_F16) {
        ok=ok && q36_q4_gpu_rotate(NULL,buf[1],256,2);
        hadamard(q,n,256);
    }
    ok=ok && q36_gpu_tensor_write(buf[2],0,gate,sizeof(gate)) &&
        q36_gpu_tensor_write(buf[3],0,selected,sizeof(selected)) &&
        q36_q4_gpu_op(NULL,12,256,2,buf[0],buf[1],g->k[3],g->value[3],buf[2],buf[3],3,1+k+3*v,g->cap,1|layout) &&
        q36_gpu_tensor_read(buf[0],0,got,sizeof(got));
    for (uint32_t h=0;ok && h<2;h++) {
        double weights[3], sum=0;
        for (uint32_t t=0;t<3;t++) {
            double dot=0;
            for (uint32_t j=h*256;j<(h+1)*256;j++)
                dot+=(double)q[j]*q36_kv_cache_at(keys+selected[t]*kb,k,j);
            weights[t]=exp(dot/16);
            sum+=weights[t];
        }
        for (uint32_t j=h*256;ok && j<(h+1)*256;j++) {
            double want=0;
            for (uint32_t t=0;t<3;t++) want+=weights[t]*q36_kv_cache_at(values+selected[t]*vb,v,j);
            expect[j]=want/sum;
        }
    }
    if (ok && v!=Q36_KV_CACHE_F16) hadamard(expect,n,64);
    /* Repeating each selected row equally leaves its softmax weight intact.
     * Exercise a full span, a one-row tail and an empty span in one dispatch. */
    ok=ok && q36_q4_gpu_scores(g,257);
    uint32_t repeated[129];
    for (unsigned j=0;j<129;j++) repeated[j]=selected[j%3];
    q36_gpu_tensor *ids=q36_gpu_tensor_alloc(4097*sizeof(uint32_t));
    for (unsigned split=0;ok && split<2;split++) {
        if (split) ok=ids && q36_gpu_tensor_write(ids,0,repeated,sizeof(repeated)) &&
            q36_q4_gpu_op(NULL,32,256,6,g->scores,buf[1],g->k[3],g->value[3],NULL,ids,129,1+k+3*v,g->cap,1|layout) &&
            q36_q4_gpu_op(NULL,33,256,2,buf[0],g->scores,NULL,NULL,buf[2],NULL,3,1+k+3*v,0,1) &&
            q36_gpu_tensor_read(buf[0],0,got,sizeof(got));
        for (uint32_t j=0;ok && j<n;j++) {
            ok=fabsf(got[j]-.5f*expect[j])<1e-5f;
            if (!ok) fprintf(stderr,"attention element %u: GPU %.9g, CPU %.9g\n",j,got[j],.5f*expect[j]);
        }
    }
    /* Three causal queries share a key cache. Their implicit prefixes have
     * six, seven and eight rows, even though they run in one dispatch. */
    uint32_t identity[8]={0,1,2,3,4,5,6,7};
    q36_gpu_tensor *dense=q36_gpu_tensor_alloc(3u*65536);
    q36_gpu_tensor *tensors[6]={dense,buf[1],g->k[3],g->value[3],buf[2],buf[3]};
    uint32_t causal[8]={12,256,8,1+k+3*v,1,g->cap,0,257|layout};
    ok=ok && dense && q36_gpu_qwen4_op_rows(tensors,causal,2,3,true) &&
        q36_gpu_tensor_write(ids,0,identity,sizeof(identity));
    for (unsigned t=0;ok && t<3;t++) {
        ok=q36_q4_gpu_op(NULL,12,256,2,buf[0],buf[1],g->k[3],g->value[3],buf[2],ids,
                         6+t,1+k+3*v,g->cap,1|layout) &&
           q36_gpu_tensor_read(buf[0],0,expect,sizeof(expect)) &&
           q36_gpu_tensor_read(dense,(uint64_t)t*65536,got,sizeof(got)) &&
           !memcmp(got,expect,sizeof(got));
    }
    /* Compare grouped and independent query heads, including empty spans. */
    q36_gpu_tensor *queries=q36_gpu_tensor_alloc(16u*256*4);
    q36_gpu_tensor *spans=q36_gpu_tensor_alloc(3u*16*258*4);
    float query[512], parts[258], ref[258];
    for (unsigned h=0;ok && h<16;h++) {
        for (unsigned i=0;i<256;i++) query[i]=sinf(h*.47f+i*.02f);
        ok=q36_gpu_tensor_write(queries,h*256*4,query,256*4);
    }
    ok=ok && q36_gpu_tensor_write(ids,0,repeated,sizeof(repeated)) &&
       q36_q4_gpu_op(NULL,32,256,48,spans,queries,g->k[3],g->value[3],NULL,ids,129,1+k+3*v,g->cap,8|layout);
    for (unsigned h=0;ok && h<8;h++) {
        for (unsigned side=0;ok && side<2;side++)
            ok=q36_gpu_tensor_copy(buf[1],side*256*4,queries,(h+8*side)*256*4,256*4);
        ok=ok && q36_q4_gpu_op(NULL,32,256,6,g->scores,buf[1],g->k[3],g->value[3],NULL,ids,129,1+k+3*v,g->cap,1|layout);
        for (unsigned j=0;ok && j<6;j++)
            ok=q36_gpu_tensor_read(g->scores,j*sizeof(ref),ref,sizeof(ref)) &&
               q36_gpu_tensor_read(spans,(j/2*16+h+8*(j%2))*sizeof(ref),parts,sizeof(parts)) &&
               !memcmp(ref,parts,sizeof(ref));
    }
    for (unsigned j=0;j<129;j++) repeated[j]=j%8;
    ok=ok && q36_gpu_tensor_write(ids,0,repeated,sizeof(repeated)) &&
       q36_q4_gpu_op(NULL,32,256,48,spans,queries,g->k[3],g->value[3],NULL,ids,129,1+k+3*v,g->cap,8|layout) &&
       q36_q4_gpu_op(NULL,32,256,48,g->scores,queries,g->k[3],g->value[3],NULL,ids,129,1+k+3*v,g->cap,520|layout);
    /* Reuse the same query and sparse list in two rows to check the
     * paired prefill columns against the single-query kernel. */
    uint32_t length=129, batch[8]={32,256,length,1+k+3*v,1,g->cap,0,520|layout};
    q36_gpu_tensor *pair[6]={dense,queries,g->k[3],g->value[3],NULL,ids};
    ok=ok && q36_gpu_tensor_write(ids,4096*4,&length,4) &&
       q36_gpu_qwen4_op_rows(pair,batch,48,2,true);
    for (unsigned j=0;ok && j<48;j++)
        ok=q36_gpu_tensor_read(spans,j*sizeof(ref),ref,sizeof(ref)) &&
           q36_gpu_tensor_read(g->scores,j*sizeof(parts),parts,sizeof(parts)) &&
           !memcmp(ref,parts,sizeof(ref)) &&
           q36_gpu_tensor_read(dense,65536+j*sizeof(parts),parts,sizeof(parts)) &&
           !memcmp(ref,parts,sizeof(ref));
    q36_gpu_tensor_free(queries);
    q36_gpu_tensor_free(spans);
    q36_gpu_tensor_free(dense);
    q36_gpu_tensor_free(ids);
    for (unsigned i=0;i<4;i++) q36_gpu_tensor_free(buf[i]);
    q36_q4_gpu_free(g);
    fprintf(stderr,"%s QSA %s/%s with cache growth: %s\n",aligned ? "Aligned" : "Packed",q36_kv_cache_type_name(k),
        q36_kv_cache_type_name(v),ok ? "OK" : "FAIL");
    return ok;
}

static bool sparse_scores(void) {
    const uint32_t blocks = 513, cap = blocks * 4 + 2;
    float *keys = xmalloc((uint64_t)cap * 128 * 4);
    float query[512], gamma[128], want[513], got[513];
    for (uint32_t t = 0; t < cap; t++) for (uint32_t j = 0; j < 128; j++)
        keys[t * 128 + j] = sinf(t * 0.111f + j * 0.17f);
    for (uint32_t i = 0; i < 512; i++) query[i] = cosf(i * 0.13f);
    for (uint32_t i = 0; i < 128; i++) gamma[i] = 1;
    q36_gpu_tensor *k = q36_gpu_tensor_alloc((uint64_t)cap * 128 * 4);
    q36_gpu_tensor *q = q36_gpu_tensor_alloc(512 * 4), *raw = q36_gpu_tensor_alloc(512 * 4);
    q36_gpu_tensor *norm = q36_gpu_tensor_alloc(128 * 4), *score = q36_gpu_tensor_alloc(blocks * 4);
    bool ok = k && q && raw && norm && score &&
        q36_gpu_tensor_write(k,0,keys,(uint64_t)cap * 128 * 4) &&
        q36_gpu_tensor_write(raw,0,query,sizeof(query)) && q36_gpu_tensor_write(norm,0,gamma,sizeof(gamma));
    if (ok) ok = q36_q4_gpu_op(NULL,11,128,4,q,raw,norm,NULL,NULL,NULL,0,cap-1,0,1) &&
        q36_q4_gpu_op(NULL,16,128,blocks,score,k,q,norm,NULL,NULL,blocks,0,0,0) &&
        q36_gpu_tensor_read(score,0,got,sizeof(got));
    float cached[513];
    if (ok) ok=q36_q4_gpu_op(NULL,24,128,500,k,k,NULL,norm,NULL,NULL,blocks,0,0,0) &&
        q36_q4_gpu_op(NULL,24,128,13,k,k,NULL,norm,NULL,NULL,blocks,0,500,0) &&
        q36_q4_gpu_op(NULL,16,128,blocks,score,k,q,norm,NULL,NULL,blocks,0,0,1) &&
        q36_gpu_tensor_read(score,0,cached,sizeof(cached)) && !memcmp(got,cached,sizeof(got));
    q36_q4_gpu gpu={.qwen4=true};
    if (ok) ok=q36_q4_gpu_op(&gpu,16,128,blocks,score,k,q,norm,NULL,NULL,blocks,0,0,1) &&
        q36_gpu_tensor_read(score,0,cached,sizeof(cached)) && !memcmp(got,cached,sizeof(got));
    fprintf(stderr,"QSA pooled keys cached in place preserve all score bits: %s\n",ok ? "OK" : "FAIL");
    for (uint32_t h = 0; h < 4; h++) {
        q36_ref_rms_norm(query+h*128,query+h*128,gamma,128,1e-6f);
        q36_apply_rope_one(query+h*128,64,cap-1);
    }
    uint32_t min_cpu = 0, min_gpu = 0;
    float max = 0;
    for (uint32_t b = 0; ok && b < blocks; b++) {
        float pooled[128];
        for (uint32_t j = 0; j < 128; j++) {
            double sum = 0;
            for (uint32_t t = 0; t < 4; t++) sum += keys[(b*4+t)*128+j];
            pooled[j] = (float)(sum * 0.25);
        }
        q36_ref_rms_norm(pooled,pooled,gamma,128,1e-6f);
        q36_apply_rope_one(pooled,64,b*4);
        double sum = 0;
        for (uint32_t h = 0; h < 4; h++) {
            double dot = 0;
            for (uint32_t j = 0; j < 128; j++) dot += (double)query[h*128+j] * pooled[j];
            if (dot > 0) sum += dot;
        }
        want[b] = (float)sum;
        if (!isfinite(got[b]) || fabsf(got[b]-want[b]) > 0.002f) ok = false;
        if (fabsf(got[b]-want[b]) > max) max = fabsf(got[b]-want[b]);
        if (want[b] < want[min_cpu]) min_cpu = b;
        if (got[b] < got[min_gpu]) min_gpu = b;
    }
    ok = ok && min_cpu == min_gpu;
    fprintf(stderr,"QSA 513 blocks: max_abs %.9g, excluded block %u/%u %s\n",max,min_cpu,min_gpu,ok ? "OK" : "FAIL");
    q36_gpu_tensor_free(k); q36_gpu_tensor_free(q); q36_gpu_tensor_free(raw);
    q36_gpu_tensor_free(norm); q36_gpu_tensor_free(score); free(keys);
    return ok;
}

static double qsa_fp8_decode(unsigned c) {
    unsigned m=c&127;
    double v=m<8 ? m/512. : ldexp(1.+(m%8)/8.,(int)(m/8)-7);
    return c>=128 ? -v : v;
}
static unsigned rounded(float x) {
    unsigned low=0,high=126;
    while (high-low>1) {
        unsigned mid=(low+high)/2;
        if (qsa_fp8_decode(mid)<fabsf(x)) low=mid;
        else high=mid;
    }
    double l=fabsf(x)-qsa_fp8_decode(low),h=qsa_fp8_decode(high)-fabsf(x);
    return (signbit(x)?128:0) | (l<h || (l==h && (low&1)==0) ? low : high);
}

/* A block containing all E2M1 magnitudes has a unique zero-error scale.
 * Exercise every finite positive E4M3 scale, including subnormals. */
static bool nvfp4_rows(void) {
    enum { rows=5, width=512, stride=width+32 };
    float x[rows*stride]={0};
    uint8_t want[rows*288]={0}, got[rows*288];
    /* Two more exact blocks omit the largest E2M1 magnitude. For
     * the first, max/6 rounds to zero. For the second, the exact
     * scale lies five E4M3 steps above the rounded estimate. */
    for (unsigned b=1;b<=128;b++) {
        unsigned row=b/32, block=b%32;
        unsigned scale=b, codes=16;
        if (b==127) { scale=1; codes=5; }
        if (b==128) { scale=64; codes=7; }
        want[row*288+block]=scale;
        for (unsigned j=0;j<16;j++) {
            unsigned code=j%codes;
            if (code==8) code=0;
            x[row*stride+16*block+j]=q36_fp4[code]*qsa_fp8_decode(scale)/16;
            want[row*288+32+8*block+j/2]|=code<<(4*(j%2));
        }
    }
    q36_gpu_tensor *src=q36_gpu_tensor_alloc(sizeof(x));
    q36_gpu_tensor *k=q36_gpu_tensor_alloc(sizeof(got)), *v=q36_gpu_tensor_alloc(sizeof(got));
    bool ok=src && k && v && q36_gpu_tensor_write(src,0,x,sizeof(x)) &&
        !q36_gpu_qwen4_nvfp4(k,v,src,src,1,rows,rows,stride) &&
        q36_gpu_qwen4_nvfp4(k,v,src,src,0,rows,rows,stride);
    for (int i=0;ok && i<2;i++)
        ok=q36_gpu_tensor_read(i ? v : k,0,got,sizeof(got)) && !memcmp(got,want,sizeof(got));
    /* A single selected row has unit mass. The inverse value rotation
     * and a zero gate leave half the transformed row. */
    float zero[2*width]={0}, out[width];
    q36_gpu_tensor *z=q36_gpu_tensor_alloc(sizeof(zero));
    q36_gpu_tensor *id=q36_gpu_tensor_alloc(sizeof(uint32_t));
    ok=ok && z && id && q36_gpu_tensor_write(z,0,zero,sizeof(zero));
    for (uint32_t t=0;ok && t<rows;t++) {
        ok=q36_gpu_tensor_write(id,0,&t,sizeof(t)) &&
            q36_q4_gpu_op(NULL,12,256,2,src,z,k,v,z,id,1,10,0,1) &&
            q36_gpu_tensor_read(src,0,out,sizeof(out));
        hadamard(x+t*stride,width,64);
        for (unsigned j=0;ok && j<width;j++) ok=out[j]==0.5f*x[t*stride+j];
    }
    /* Least squares picks step 5. The key fit picks 5.5 to limit
     * attenuation and the value fit picks 6 to preserve energy. */
    const float sample[]={2,-3,17,-20};
    for (unsigned j=0;j<16;j++) x[j]=sample[j%4];
    ok=ok && q36_gpu_tensor_write(src,0,x,width*sizeof(float)) &&
        q36_gpu_qwen4_nvfp4(k,v,src,src,0,rows,1,stride);
    for (int i=0;ok && i<2;i++)
        ok=q36_gpu_tensor_read(i ? v : k,0,got,288) &&
            got[0]==99+i && got[32]==0x91 && got[33]==(i ? 0xd5 : 0xe5);
    q36_gpu_tensor_free(id);
    q36_gpu_tensor_free(z);
    q36_gpu_tensor_free(k);
    q36_gpu_tensor_free(v);
    q36_gpu_tensor_free(src);
    fprintf(stderr,"NVFP4 K/V scale and payload bytes: %s\n",ok ? "OK" : "FAIL");
    return ok;
}

static bool compact_index_chunks(const q36_model *m, bool fp8) {
    enum { length=2055, width=128 };
    q36_layer_weights l={.indexer_k_norm=model_find_tensor(m,"blk.3.indexer.k_norm.weight")};
    const q36_tensor *norm=l.indexer_k_norm;
    if (!norm || !q36_gpu_cache_model_range(m->map,m->size,norm->abs_offset,norm->bytes,NULL)) return false;
    q36_q4_gpu *g=xcalloc(1,sizeof(*g));
    g->cache.nvfp4=fp8;
    g->first=g->last=3; g->qwen4=g->cache_index=g->resident=true;
    q36_gpu_tensor *raw=q36_gpu_tensor_alloc(length*width*4);
    q36_gpu_tensor *input=q36_gpu_tensor_alloc(128*65536);
    g->base[Q4_TMP]=g->v[Q4_TMP]=input;
    g->v[Q4_W]=q36_gpu_tensor_alloc(width*4);
    float *keys=xmalloc(length*width*4), expected[width], got[width];
    for (unsigned i=0;i<length*width;i++) keys[i]=sinf(i*.031f)+(i%9)*.01f;
    uint32_t positions[length][3];
    for (unsigned i=0;i<length;i++) {
        positions[i][0]=i/4;
        positions[i][1]=i/4+i%4;
        positions[i][2]=i/4+2*(i%4);
    }
    g->rope_positions=q36_gpu_tensor_alloc(sizeof(positions));
    bool ok=raw && input && g->v[Q4_W] && q36_gpu_tensor_write(raw,0,keys,length*width*4) &&
        g->rope_positions && q36_gpu_tensor_write(g->rope_positions,0,positions,sizeof(positions));
    q36_gpu_tensor *ref[6]={raw,raw,NULL,q36_gpu_cached_tensor(m->map,m->size,norm->abs_offset,norm->bytes),
                            NULL,g->rope_positions};
    uint32_t pool[8]={24,0,length/4};
    ok=ok && q36_gpu_qwen4_op_rows(ref,pool,length/4,1,true);
    const unsigned chunks[]={1,2,3,7,128};
    for (unsigned pos=0,chunk=0;ok && pos<length;chunk++) {
        unsigned n=chunks[chunk%5];
        if (n>length-pos) n=length-pos;
        ok=q36_q4_gpu_reserve(g,pos+n,pos);
        for (unsigned j=0;ok && j<n;j++)
            ok=q36_gpu_tensor_write(input,(uint64_t)j*65536,keys+(pos+j)*width,width*4);
        g->tokens=n; g->batch=n>1;
        ok=ok && q36_q4_gpu_index(g,m,&l,3,pos,Q4_TMP);
        pos+=n;
    }
    if (fp8) {
        ok=ok && q36_gpu_tensor_bytes(g->index[3])==1536+width*(length/4);
        uint8_t bytes[128];
        double reference[length/4];
        float q[512],score[length/4];
        for (int i=0;i<512;i++) q[i]=cosf(i*0.17f)*1.127f;
        q36_gpu_tensor *query=q36_gpu_tensor_alloc(sizeof(q));
        g->batch=false; g->tokens=1;
        g->cache.nvfp4=false;
        ok=ok && query && q36_gpu_tensor_write(input,0,q,sizeof(q)) &&
            q36_q4_gpu_op(g,11,128,4,query,input,ref[3],NULL,NULL,NULL,0,17,0,1) &&
            q36_gpu_tensor_read(query,0,q,sizeof(q));
        hadamard(q,512,128);
        g->cache.nvfp4=true;
        ok=ok && q36_q4_gpu_op(g,11,128,4,query,input,ref[3],NULL,NULL,NULL,0,17,0,1);
        for (int h=0;ok && h<4;h++) {
            ok=q36_gpu_tensor_read(query,h*sizeof(got),got,sizeof(got));
            for (int j=0;ok && j<128;j++) ok=got[j]==qsa_fp8_decode(rounded(q[h*128+j]));
        }
        for (unsigned b=0;ok && b<length/4;b++) {
            ok=q36_gpu_tensor_read(raw,b*4*width*4,expected,sizeof(expected)) &&
                q36_gpu_tensor_read(g->index[3],1536+b*128,bytes,sizeof(bytes));
            hadamard(expected,128,128);
            for(unsigned j=0;ok && j<128;j++) {
                unsigned k=rounded(expected[j]);
                if(bytes[j]!=k) {fprintf(stderr,"packed key %u/%u %u vs %u\n",b,j,bytes[j],k);ok=false;}
            }
            reference[b]=0;
            for(int h=0;h<4;h++) {
                double dot=0;
                for(int j=0;j<128;j++) dot+=qsa_fp8_decode(bytes[j])*qsa_fp8_decode(rounded(q[128*h+j]));
                reference[b]+=fmax(0,dot);
            }
        }
        ok=ok && q36_q4_gpu_op(g,16,128,length/4,g->scores,g->index[3],query,NULL,NULL,NULL,length/4,0,0,2) &&
            q36_gpu_tensor_read(g->scores,0,score,sizeof(score));
        for(unsigned b=0;ok && b<length/4;b++) {
            if(score[b]!=(float)reference[b]) {fprintf(stderr,"score %u %.9g vs %.9g\n",b,score[b],reference[b]);ok=false;}
        }
        q36_gpu_tensor_free(query);
    } else {
        ok=ok && q36_gpu_tensor_bytes(g->index[3])==q36_q4_index_bytes(length,false);
        for (unsigned b=0;ok && b<length/4;b++)
            ok=q36_gpu_tensor_read(raw,b*4*width*4,expected,sizeof(expected)) &&
                q36_gpu_tensor_read(g->index[3],(3+b)*width*4,got,sizeof(got)) &&
                !memcmp(expected,got,sizeof(got));
    }
    for (unsigned i=0;ok && i<length%4;i++)
        ok=q36_gpu_tensor_read(g->index[3],i*width*4,got,sizeof(got)) &&
            !memcmp(got,keys+((length & ~3u)+i)*width,sizeof(got));
    free(keys); q36_gpu_tensor_free(raw);
    g->base[Q4_TMP]=NULL;
    q36_q4_gpu_free(g);
    fprintf(stderr,"%s QSA keys across chunk boundaries, cache growth and a three-row tail: %s\n",
            fp8 ? "FP8" : "FP32",ok ? "OK" : "FAIL");
    return ok;
}

static bool sparse_selection(void) {
    const uint32_t sizes[] = {512,513,1024,2048,2049,4095,4096,16385,24577,65535,65536};
    q36_gpu_tensor *input=q36_gpu_tensor_alloc(65536*4), *output=q36_gpu_tensor_alloc(65536);
    if (!input || !output) return false;
    uint32_t seed = 1;
    for (uint32_t k = 0; k < sizeof(sizes)/sizeof(*sizes); k++) for (uint32_t mode = 0; mode < 10; mode++) {
        uint32_t n = sizes[k];
        float *scores = xmalloc(n*4);
        bool *want = xcalloc(n,sizeof(bool)), *got = xcalloc(n,sizeof(bool));
        for (uint32_t i = 0; i < n; i++) {
            seed = seed*1664525u + 1013904223u;
            scores[i] = mode == 0 ? 0 : mode == 1 ? i : mode == 2 ? n-i :
                        mode == 3 ? (seed%17) : mode==4 ? (float)(int32_t)seed :
                        mode==5 ? (i%2 ? -0.0f : 0.0f) : mode==6 ? (i%3 ? INFINITY : -INFINITY) :
                        mode==7 ? (float)seed*0x1p-27f :
                        mode==8 ? (i%43==0 ? 2 : 1) : 1.0f+(seed%4096)*0x1p-23f;
        }
        if (n>4096) q36_q4_gpu_select_blocks(scores,n,want);
        else for (uint32_t i = 0; i < 512; i++) {
            uint32_t best = UINT32_MAX;
            for (uint32_t j = 0; j < n; j++)
                if (!want[j] && (best == UINT32_MAX || scores[j] > scores[best])) best = j;
            want[best] = true;
        }
        bool ok=true;
        if (n<=4096) {
            q36_q4_gpu_select_blocks(scores,n,got);
            ok=!memcmp(want,got,n*sizeof(bool));
        }
        for (uint32_t radix=0; ok && radix<3; radix++) {
            if (n>2048 && !radix) continue;
            uint32_t selected[2052], expected[2052], count=0, tail=mode%4, length=0;
            for (uint32_t i=0; i<n; i++) if (want[i])
                for (uint32_t j=0; j<4; j++) expected[count++]=i*4+j;
            for (uint32_t i=0; i<tail; i++) expected[count++]=n*4+i;
            uint32_t p[8]={28,n,0,n*4+tail-1,0,0,0,radix!=0};
            q36_gpu_tensor *t[6]={output,input,output,output,output,output};
            ok=q36_gpu_tensor_write(input,0,scores,n*4) && q36_gpu_qwen4_op_rows(t,p,1,1,radix==2) &&
                q36_gpu_tensor_read(output,0,selected,count*4) &&
                q36_gpu_tensor_read(output,4096*4,&length,4) && length==count &&
                !memcmp(selected,expected,count*4);
        }
        free(scores); free(want); free(got);
        if (!ok) return false;
    }
    q36_gpu_tensor_free(input); q36_gpu_tensor_free(output);
    fprintf(stderr,"QSA heap and GPU selection match serial selection, including ties and tails: OK\n");
    return true;
}

static bool sparse_mask(q36_q4_gpu *g, q36_gpu_tensor *keys) {
    /* Exercise both ends of a mask, empty and full masks, and the first
     * block in the next workgroup. Skipped scores must remain untouched. */
    enum { n=1025 };
    float scores[n], want[n], cutoff[2]={-1,0};
    q36_gpu_tensor *q=g->v[Q4_Q], *sel=g->v[Q4_SEL];
    if (!q36_q4_gpu_op(NULL,16,128,n,g->scores,keys,q,NULL,NULL,NULL,n,0,0,2) ||
        !q36_gpu_tensor_read(g->scores,0,want,sizeof(want))) return false;
    for (unsigned i=0;i<n;i++) {
        bool hit=i<32 || (i>=64 && (i%32==0 || i%32==31));
        scores[i]=hit ? -1 : -2;
        if (!hit) want[i]=scores[i];
    }
    q36_gpu_tensor *t[6]={g->scores,keys,q,NULL,sel,NULL};
    uint32_t p[8]={16,128,n,0,0,0,0,4};
    return q36_gpu_tensor_write(g->scores,0,scores,sizeof(scores)) &&
           q36_gpu_tensor_write(sel,4097*4,cutoff,sizeof(cutoff)) &&
           q36_gpu_qwen4_op_rows(t,p,n,1,true) &&
           q36_gpu_tensor_read(g->scores,0,scores,sizeof(scores)) &&
           !memcmp(scores,want,sizeof(scores));
}

static bool sparse_refinement(void) {
    if (!q36_gpu_inkling_tiled(0)) return true;
    enum { rows=17, max_blocks=16384 };
    q36_q4_gpu g={.batch=true,.tokens=rows,.qwen4=true,
                 .score_stride=2*max_blocks*sizeof(float)};
    q36_gpu_tensor *keys=q36_gpu_tensor_alloc((max_blocks+3)*128u*4u);
    g.scores=q36_gpu_tensor_alloc(rows*g.score_stride);
    g.base[Q4_Q]=g.v[Q4_Q]=q36_gpu_tensor_alloc(rows*65536);
    g.base[Q4_SEL]=g.v[Q4_SEL]=q36_gpu_tensor_alloc(rows*65536);
    float *data=xmalloc((max_blocks+3)*128u*4u);
    bool ok=keys && g.scores && g.v[Q4_Q] && g.v[Q4_SEL];
    uint32_t seed=23;
    for (uint32_t t=0;ok && t<rows;t++) {
        for (uint32_t i=0;i<512;i++) {
            seed=seed*1664525u+1013904223u;
            data[i]=(float)(int32_t)seed*0x1p-30f;
        }
        ok=q36_gpu_tensor_write(g.v[Q4_Q],t*65536u,data,512*4);
    }
    const uint32_t sizes[]={2048,3073,4097,max_blocks};
    for (uint32_t s=0;ok && s<sizeof(sizes)/sizeof(*sizes);s++) for (uint32_t ties=0;ok && ties<2;ties++) {
        uint32_t n=sizes[s];
        for (uint32_t i=0;i<(n+3)*128;i++) {
            seed=seed*1664525u+1013904223u;
            data[i]=ties ? 0 : (float)(int32_t)seed*0x1p-30f;
        }
        ok=q36_gpu_tensor_write(keys,0,data,(n+3)*128u*4u);
        if (ok && !s && !ties) ok=sparse_mask(&g,keys);
        uint32_t expected[rows][2052], got[2052], pos=4*n-rows;
        for (uint32_t mode=0;ok && mode<3;mode++) {
            /* A verifier pair must select the same blocks as the first
             * two queries of the longer prefill. */
            g.tokens=mode==2 ? 2 : rows;
            ok=q36_q4_gpu_op(&g,16,128,n,g.scores,keys,g.v[Q4_Q],NULL,NULL,NULL,n,pos,0,mode==1 ? 3 : 2);
            if (ok && mode==1) ok=
                q36_q4_gpu_op(&g,28,n,1,g.v[Q4_SEL],g.scores,NULL,NULL,NULL,NULL,0,pos,0,3) &&
                q36_q4_gpu_op(&g,16,128,n,g.scores,keys,g.v[Q4_Q],NULL,g.v[Q4_SEL],NULL,n,pos,0,4);
            ok=ok && q36_q4_gpu_op(&g,28,n,1,g.v[Q4_SEL],g.scores,NULL,NULL,NULL,NULL,0,pos,0,1);
            for (uint32_t t=0;ok && t<g.tokens;t++) {
                uint32_t count=2048+(pos+t+1)%4, written=0;
                ok=q36_gpu_tensor_read(g.v[Q4_SEL],t*65536u,mode ? got : expected[t],count*4) &&
                    q36_gpu_tensor_read(g.v[Q4_SEL],t*65536u+4096*4,&written,4) && written==count &&
                    (!mode || !memcmp(got,expected[t],count*4));
                if (ok && !mode) {
                    uint32_t complete=(pos+t+1)/4, i=0;
                    bool taken[max_blocks]={0};
                    ok=q36_gpu_tensor_read(g.scores,(uint64_t)t*g.score_stride,data,complete*4);
                    if (ok) q36_q4_gpu_select_blocks(data,complete,taken);
                    for (uint32_t b=0;ok && b<complete;b++) if (taken[b])
                        for (uint32_t j=0;ok && j<4;j++) ok=expected[t][i++]==b*4+j;
                    for (uint32_t tail=complete*4;ok && tail<=pos+t;tail++)
                        ok=expected[t][i++]==tail;
                    ok=ok && i==count;
                }
            }
        }
    }
    q36_gpu_tensor_free(keys); q36_gpu_tensor_free(g.scores);
    q36_gpu_tensor_free(g.v[Q4_Q]); q36_gpu_tensor_free(g.v[Q4_SEL]); free(data);
    fprintf(stderr,"QSA cutoff refinement matches exact selection, ties and tails: %s\n",ok ? "OK" : "FAIL");
    return ok;
}

static bool streamed_head(const q36_model *m) {
    const q36_tensor *t = model_find_tensor(m,"output.weight");
    const uint32_t rows = 65539;
    if (!t || t->dim[1] < rows) return false;
    uint32_t width = t->dim[0];
    float *x = xmalloc(width*4), *got = xmalloc(rows*4);
    for (uint32_t i = 0; i < width; i++) x[i] = sinf(i*0.13f)+(i%7)*0.1f;
    q36_gpu_tensor *input = q36_gpu_tensor_alloc(width*4), *output = q36_gpu_tensor_alloc(rows*4);
    uint64_t stride;
    bool ok = input && output && tensor_nbytes(t->type,width,&stride) &&
        q36_gpu_tensor_write(input,0,x,width*4) &&
        q36_gpu_stream_matvec(output,input,m->fd,t->abs_offset,t->type,width,rows,stride) &&
        q36_gpu_tensor_read(output,0,got,rows*4);
    uint32_t sample[] = {0,1,3989,3991,3992,32768,65537,65538};
    float max = 0;
    for (uint32_t i = 0; ok && i < rows; i++) if (!isfinite(got[i])) ok = false;
    for (uint32_t i = 0; ok && i < sizeof(sample)/sizeof(*sample); i++) {
        float want;
        q36_q4_matvec_rows(m,t,sample[i],1,x,&want);
        float error = fabsf(got[sample[i]]-want);
        if (error > max) max = error;
        if (error > 0.0003f+fabsf(want)*0.00001f) ok = false;
    }
    fprintf(stderr,"%s streamed head, bank reuse and odd tail: max_abs %.9g %s\n",tensor_type_name(t->type),max,ok ? "OK" : "FAIL");
    q36_gpu_tensor_free(input); q36_gpu_tensor_free(output);
    free(x); free(got);
    return ok;
}

static bool qwen4_delta(void) {
    if (!q36_gpu_inkling_tiled(0)) return true;
    enum { heads=32, d=128, nt=3, stride=16384, elements=heads*d*d };
    float *state=xmalloc(elements*4), *got=xmalloc(elements*4), *input[4];
    q36_gpu_tensor *b[6]={0};
    b[0]=q36_gpu_tensor_alloc(elements*4);
    for (unsigned i=0;i<elements;i++) state[i]=(int)(i%31)*.001f-.014f;
    bool ok=b[0] && q36_gpu_tensor_write(b[0],0,state,elements*4);
    for (unsigned j=0;j<4;j++) {
        input[j]=xmalloc(nt*stride*4);
        for (unsigned i=0;i<nt*stride;i++) input[j][i]=sinf((i%631)*.061f+j)*.11f;
        b[j+1]=q36_gpu_tensor_alloc(nt*stride*4);
        ok=ok && b[j+1] && q36_gpu_tensor_write(b[j+1],0,input[j],nt*stride*4);
    }
    b[5]=q36_gpu_tensor_alloc(nt*stride*4);
    ok=ok && b[5] && q36_gpu_qwen4_delta(b,heads,nt);
    float scale=1.0f/sqrtf(d);
    for (unsigned t=0;ok && t<nt;t++) {
        ok=q36_gpu_tensor_read(b[5],(uint64_t)t*stride*4,got,heads*d*4);
        for (unsigned h=0;ok && h<heads;h++) {
            unsigned pos=t*stride+h*d;
            const float *q=input[0]+pos, *k=input[1]+pos, *v=input[2]+pos+4096;
            float decay=input[3][t*stride+h], beta=input[3][t*stride+heads+h];
            for (unsigned j=0;j<d;j++) {
                float *row=state+(h*d+j)*d;
                for (unsigned i=0;i<d;i++) row[i]*=decay;
                float delta=(v[j]-q36_dot_f32_strided(row,1,k,d))*beta;
                for (unsigned i=0;i<d;i++) row[i]=fmaf(k[i],delta,row[i]);
                float want=q36_dot_f32_strided(row,1,q,d)*scale;
                if (got[h*d+j]!=want) { ok=false; break; }
            }
        }
    }
    ok=ok && q36_gpu_tensor_read(b[0],0,got,elements*4) && !memcmp(got,state,elements*4);
    for (unsigned i=0;i<6;i++) q36_gpu_tensor_free(b[i]);
    for (unsigned i=0;i<4;i++) free(input[i]);
    free(state); free(got);
    fprintf(stderr,"35B recurrent output and state match CPU across three tokens: %s\n",ok ? "OK" : "FAIL");
    return ok;
}

static bool qwen4_shared(const q36_model *m) {
    if (!q36_gpu_inkling_tiled(0)) return true;
    const q36_tensor *gate=model_find_tensor(m,"blk.0.ffn_gate_shexp.weight");
    const q36_tensor *up=model_find_tensor(m,"blk.0.ffn_up_shexp.weight");
    q36_gpu_tensor *x=q36_gpu_tensor_alloc(8*65536), *y=q36_gpu_tensor_alloc(8*65536);
    q36_gpu_tensor *packed=q36_gpu_tensor_alloc(8*64*36);
    float input[2048], ref[8][512], value[512], got[512];
    bool ok=gate && up && x && y && packed &&
        q36_gpu_cache_model_range(m->map,m->size,gate->abs_offset,gate->bytes,NULL) &&
        q36_gpu_cache_model_range(m->map,m->size,up->abs_offset,up->bytes,NULL);
    for (unsigned t=0;ok && t<8;t++) {
        for (unsigned i=0;i<2048;i++) input[i]=cosf(i*.009f+t)+.1f*sinf(i*.27f);
        q36_q4_matvec_rows(m,gate,0,512,input,ref[t]);
        q36_q4_matvec_rows(m,up,0,512,input,value);
        for (unsigned i=0;i<512;i++) ref[t][i]=q36_siluf(ref[t][i])*value[i];
        ok=q36_gpu_tensor_write(x,(uint64_t)t*65536,input,sizeof(input));
    }
    const unsigned counts[]={1,2,3,8};
    for (unsigned k=0;ok && k<sizeof(counts)/sizeof(*counts);k++) {
        ok=q36_gpu_qwen4_shared_q8(y,x,packed,m->map,m->size,gate->abs_offset,up->abs_offset,counts[k]);
        for (unsigned t=0;ok && t<counts[k];t++) {
            ok=q36_gpu_tensor_read(y,(uint64_t)t*65536,got,sizeof(got));
            for (unsigned i=0;ok && i<512;i++) ok=fabsf(ref[t][i]-got[i])<=2e-6f;
        }
    }
    q36_gpu_tensor_free(x); q36_gpu_tensor_free(y); q36_gpu_tensor_free(packed);
    fprintf(stderr,"35B shared gate and up projections with SiLU: %s\n",ok ? "OK" : "FAIL");
    return ok;
}

static bool qwen4_hc_verify_mode(const q36_model *m,bool refine) {
    const q36_tensor *w=model_find_tensor(m,"blk.0.hc_attn_up.weight");
    if (!q36_gpu_inkling_tiled(0) || !w) return true;
    bool q8=w->type==Q36_TENSOR_Q8_0;
    if (q8 && refine) return true;
    if (q8 ? !q36_gpu_qwen4_q8_pack_supported(256) : w->type!=Q36_TENSOR_Q4_K) return true;
    enum { tokens=8 };
    q36_q4_gpu *g=xcalloc(1,sizeof(*g));
    g->qwen4=true;
    float x[8192], low[260], ref[tokens][2052], got[2052], zero[2048]={0};
    bool ok=q36_q4_gpu_rows(g,tokens) &&
        q36_gpu_inkling_cache(m->map,m->size,w->abs_offset,w->bytes,w->type,256);
    for (unsigned t=0;ok && t<tokens;t++) {
        q36_gpu_tensor **r=g->row[t];
        for (unsigned i=0;i<8192;i++) x[i]=sinf(i*.027f+t*.3f);
        for (unsigned i=0;i<260;i++) low[i]=i<32 ? 0 : cosf(i*.13f+t)*4;
        ok=q36_gpu_tensor_write(r[Q4_XN],0,x,sizeof(x)) && q36_gpu_tensor_write(r[Q4_LO],0,low,sizeof(low));
        if (q8) {
            /* The unfused path overwrites the low projection with its activation. */
            ok=ok && q36_q4_gpu_op(g,1,256,1,r[Q4_LO],r[Q4_INJ],NULL,NULL,NULL,NULL,4,0,0,0) &&
                q36_gpu_cached_matmul(r[Q4_GATE],r[Q4_LO],m->map,m->size,w->abs_offset,w->bytes,0,
                    w->type,256,8192,272,1,8192*4,NULL,Q36_GPU_MATMUL_QWEN4) &&
                q36_q4_gpu_op(g,2,2048,8,r[Q4_X],r[Q4_XN],r[Q4_GATE],NULL,NULL,NULL,0,0,0,1) &&
                q36_gpu_tensor_write(r[Q4_LO],0,low,sizeof(low));
        } else {
            ok=ok && q36_gpu_qwen4_hc_up(r[Q4_X],r[Q4_INJ],r[Q4_XN],r[Q4_LO],r[Q4_Q],
                m->map,m->size,w->abs_offset,w->type,refine,1);
        }
        ok=ok && q36_gpu_tensor_read(r[Q4_X],0,ref[t],2048*4) && q36_gpu_tensor_read(r[Q4_INJ],0,ref[t]+2048,16);
    }
    for (unsigned n=q8 ? 1 : 2;ok && n<=tokens;n++) {
        /* Clear the single-token results so a missing row cannot pass. */
        for (unsigned t=0;ok && t<n;t++) {
            q36_gpu_tensor **r=g->row[t];
            ok=q36_gpu_tensor_write(r[Q4_X],0,zero,sizeof(zero)) &&
               q36_gpu_tensor_write(r[Q4_INJ],0,zero,16) && q36_gpu_tensor_write(r[Q4_Q],0,zero,576);
        }
        q36_gpu_tensor **b=g->base;
        ok=ok && q36_gpu_qwen4_hc_up(b[Q4_X],b[Q4_INJ],b[Q4_XN],b[Q4_LO],b[Q4_Q],
            m->map,m->size,w->abs_offset,w->type,refine,n);
        for (unsigned t=0;ok && t<n;t++)
            ok=q36_gpu_tensor_read(g->row[t][Q4_X],0,got,2048*4) &&
               q36_gpu_tensor_read(g->row[t][Q4_INJ],0,got+2048,16) && !memcmp(ref[t],got,sizeof(got));
    }
    q36_q4_gpu_free(g);
    fprintf(stderr,"HC verification%s, %u-8 tokens: %s\n",refine ? " refined" : "",q8 ? 1 : 2,ok ? "OK" : "FAIL");
    return ok;
}

static bool qwen4_hc_verify(const q36_model *m) {
    return qwen4_hc_verify_mode(m,false) && qwen4_hc_verify_mode(m,true);
}

static bool qwen4_router(const q36_model *m) {
    if (!q36_gpu_inkling_tiled(0)) return true;
    const q36_tensor *w=model_find_tensor(m,"blk.0.ffn_gate_inp.weight");
    const unsigned width=2048, rows=256, tokens=8;
    q36_gpu_tensor *x=q36_gpu_tensor_alloc(tokens*65536), *y=q36_gpu_tensor_alloc(tokens*65536);
    float input[2048], ref[8][256], got[256];
    bool ok=x && y && w && q36_gpu_inkling_cache(m->map,m->size,w->abs_offset,w->bytes,w->type,width);
    for (unsigned t=0;ok && t<tokens;t++) {
        for (unsigned i=0;i<width;i++) input[i]=sinf(i*.027f+t*.5f)+(i%5)*.11f;
        q36_q4_matvec_rows(m,w,0,rows,input,ref[t]);
        ok=q36_gpu_tensor_write(x,(uint64_t)t*65536,input,sizeof(input));
    }
    for (unsigned n=1;ok && n<=tokens;n*=2) {
        ok=q36_gpu_cached_matmul(y,x,m->map,m->size,w->abs_offset,w->bytes,0,w->type,width,rows,width*4,
                                 n,65536,NULL,true);
        for (unsigned t=0;ok && t<n;t++)
            ok=q36_gpu_tensor_read(y,(uint64_t)t*65536,got,sizeof(got)) && !memcmp(ref[t],got,sizeof(got));
    }
    uint32_t args[8]={23,rows,0,0,3,0,0,8};
    q36_gpu_tensor *tensors[6]={x,y};
    ok=ok && q36_gpu_qwen4_op_rows(tensors,args,1,tokens,true);
    for (unsigned t=0;ok && t<tokens;t++) {
        uint32_t ids[8], expected_ids[8];
        float weights[8], expected_weights[8];
        q36_q4_route(ref[t],expected_ids,expected_weights);
        ok=q36_gpu_tensor_read(x,(uint64_t)t*65536,ids,sizeof(ids)) &&
           q36_gpu_tensor_read(x,(uint64_t)t*65536+256,weights,sizeof(weights)) &&
           !memcmp(ids,expected_ids,sizeof(ids)) && !memcmp(weights,expected_weights,sizeof(weights));
    }
    const char *indexers[]={"blk.3.indexer.k_proj.weight","blk.3.indexer.q_proj.weight"};
    for (unsigned i=0;ok && i<2;i++) {
        const q36_tensor *index=model_find_tensor(m,indexers[i]);
        ok=index && index->type==Q36_TENSOR_BF16 &&
            q36_gpu_inkling_cache(m->map,m->size,index->abs_offset,index->bytes,index->type,width);
        unsigned first=ok ? index->dim[1]-31 : 0;
        for (unsigned t=0;ok && t<tokens;t++) {
            for (unsigned j=0;j<width;j++) input[j]=sinf(j*.019f-t*.71f);
            q36_q4_matvec_rows(m,index,first,31,input,ref[t]);
            ok=q36_gpu_tensor_write(x,(uint64_t)t*65536,input,sizeof(input));
        }
        for (unsigned n=1;ok && n<=tokens;n=n==1 ? 3 : n==3 ? 8 : 9) {
            ok=q36_gpu_cached_matmul(y,x,m->map,m->size,index->abs_offset,index->bytes,
                   first*4096,index->type,width,31,4096,n,65536,NULL,true);
            for (unsigned t=0;ok && t<n;t++)
                ok=q36_gpu_tensor_read(y,(uint64_t)t*65536,got,31*4) && !memcmp(ref[t],got,31*4);
        }
    }
    q36_gpu_tensor_free(x); q36_gpu_tensor_free(y);
    fprintf(stderr,"35B router, top-eight probabilities and BF16 indexer projections match CPU: %s\n",ok ? "OK" : "FAIL");
    return ok;
}

static bool qwen4_rope(void) {
    if (!q36_gpu_inkling_tiled(0)) return true;
    const uint32_t positions[]={0,1,37,4096,1048575};
    float x[256], weight[256], norm[256], want[256], got[256];
    for (uint32_t j=0;j<256;j++) { x[j]=sinf(.313f*j)+cosf(.257f*j); weight[j]=.9f+.01f*(j%9); }
    q36_ref_rms_norm(norm,x,weight,256,Q36_RMS_EPS);
    q36_gpu_tensor *v[6]={0};
    for (unsigned i=0;i<3;i++) v[i]=q36_gpu_tensor_alloc(sizeof(x));
    bool ok=v[0] && v[1] && v[2] && q36_gpu_tensor_write(v[1],0,x,sizeof(x)) &&
        q36_gpu_tensor_write(v[2],0,weight,sizeof(weight));
    for (unsigned i=0;ok && i<sizeof(positions)/sizeof(*positions);i++) {
        memcpy(want,norm,sizeof(want));
        q36_apply_rope_one(want,256,positions[i]);
        uint32_t args[8]={11,256,0,positions[i],0,0,1,1};
        ok=q36_gpu_qwen4_op_rows(v,args,1,1,true) && q36_gpu_tensor_read(v[0],0,got,sizeof(got)) &&
           !memcmp(got,want,sizeof(got));
    }
    const uint32_t axes[][3]={{1,1,1},{37,41,43}};
    memcpy(want,norm,sizeof(want));
    for (unsigned axis=0;axis<3;axis++) {
        float rotated[256];
        memcpy(rotated,norm,sizeof(rotated));
        q36_apply_rope_one(rotated,256,axes[1][axis]);
        for (unsigned pair=axis;pair<32;pair+=3) {
            want[pair]=rotated[pair];
            want[pair+32]=rotated[pair+32];
        }
    }
    v[5]=q36_gpu_tensor_alloc(sizeof(axes));
    uint32_t image[8]={11,256,1,1,0,0,1,1};
    ok=ok && v[5] && q36_gpu_tensor_write(v[5],0,axes,sizeof(axes)) &&
       q36_gpu_qwen4_op_rows(v,image,1,1,true) && q36_gpu_tensor_read(v[0],0,got,sizeof(got)) &&
       !memcmp(got,want,sizeof(got));
    q36_gpu_tensor_free(v[5]);
    for (unsigned i=0;i<3;i++) q36_gpu_tensor_free(v[i]);
    fprintf(stderr,"35B text and image rotary queries match CPU: %s\n",ok ? "OK" : "FAIL");
    return ok;
}

static bool qwen4_controls(const q36_model *m) {
    if (!q36_gpu_inkling_tiled(0)) return true;
    const unsigned heads=32;
    const q36_tensor *a=model_find_tensor(m,"blk.0.ssm_a"), *bias=model_find_tensor(m,"blk.0.ssm_dt.bias");
    if (!a || !bias) return false;
    const float *rate=q36_q4_f32(m,a), *dt=q36_q4_f32(m,bias);
    float alpha[32], beta[32], got[64], ref[64];
    q36_gpu_tensor *v[6]={0};
    for (unsigned i=0;i<5;i++) v[i]=q36_gpu_tensor_alloc(i ? sizeof(alpha) : sizeof(got));
    bool ok=v[0] && v[1] && v[2] && v[3] && v[4] &&
            q36_gpu_tensor_write(v[3],0,rate,sizeof(alpha)) && q36_gpu_tensor_write(v[4],0,dt,sizeof(alpha));
    for (unsigned t=0;ok && t<8;t++) {
        for (unsigned h=0;h<heads;h++) {
            alpha[h]=.53f*sinf(h*.07f+t*.63f); beta[h]=7.1f*cosf(.07f*h+t*.5f);
            ref[h]=expf(rate[h]*q36_softplusf(alpha[h]+dt[h]));
            ref[heads+h]=q36_sigmoidf(beta[h]);
        }
        uint32_t args[8]={9,heads};
        ok=q36_gpu_tensor_write(v[1],0,beta,sizeof(beta)) && q36_gpu_tensor_write(v[2],0,alpha,sizeof(alpha)) &&
           q36_gpu_qwen4_op_rows(v,args,1,1,true) && q36_gpu_tensor_read(v[0],0,got,sizeof(got));
        for (unsigned j=0;ok && j<2*heads;j++) if (ref[j]!=got[j]) {
            fprintf(stderr,"GDN control %u/%u got %a expected %a, alpha %a beta %a A %a dt %a\n",
                    t,j,got[j],ref[j],alpha[j%heads],beta[j%heads],rate[j%heads],dt[j%heads]);
            ok=false;
        }
    }
    for (unsigned i=0;i<5;i++) q36_gpu_tensor_free(v[i]);
    fprintf(stderr,"35B recurrent decay and beta match CPU with model controls: %s\n",ok ? "OK" : "FAIL");
    return ok;
}

static bool qwen4_residual(void) {
    float x=0x1.000002p0f, gain[4], residual[4], got[4];
    for (unsigned i=0;i<4;i++) { gain[i]=0x1.fffffcp-1f; residual[i]=-1; }
    q36_gpu_tensor *v=q36_gpu_tensor_alloc(4), *w=q36_gpu_tensor_alloc(16), *r=q36_gpu_tensor_alloc(16);
    q36_q4_gpu g={.qwen4=true};
    bool ok=v && w && r && q36_gpu_tensor_write(v,0,&x,4) && q36_gpu_tensor_write(w,0,gain,16) &&
            q36_gpu_tensor_write(r,0,residual,16) && q36_q4_gpu_op(&g,4,1,1,r,v,w,NULL,NULL,NULL,0,0,0,0) &&
            q36_gpu_tensor_read(r,0,got,16);
    for (unsigned i=0;ok && i<4;i++) ok=got[i]==0;
    q36_gpu_tensor_free(v); q36_gpu_tensor_free(w); q36_gpu_tensor_free(r);
    fprintf(stderr,"35B residual rounds the gated contribution before addition: %s\n",ok ? "OK" : "FAIL");
    return ok;
}

static bool qwen4_norm(const q36_model *m) {
    uint32_t width=Q36_N_EMBD;
    const q36_tensor *embedding=model_find_tensor(m,"token_embd.weight");
    const q36_tensor *weight=model_find_tensor(m,"blk.0.hc_attn_norm.weight");
    float *x=xmalloc(width*4), *want=xmalloc(width*4), *got=xmalloc(width*4);
    q36_gpu_tensor *in=q36_gpu_tensor_alloc(width*4), *out=q36_gpu_tensor_alloc(width*4);
    q36_gpu_tensor *scale=q36_gpu_tensor_alloc(width*4);
    bool ok=in && out && scale && embedding && weight &&
            q36_gpu_tensor_write(scale,0,q36_q4_f32(m,weight),width*4);
    const int tokens[]={248045,8948,11,198};
    q36_q4_gpu g={.qwen4=true};
    for (unsigned i=0;ok && i<sizeof(tokens)/sizeof(*tokens);i++) {
        q36_q4_row(m,embedding,tokens[i],x);
        q36_ref_rms_norm(want,x,q36_q4_f32(m,weight),width,Q36_RMS_EPS);
        ok=q36_gpu_tensor_write(in,0,x,width*4) &&
           q36_q4_gpu_op(&g,0,width,1,out,in,scale,NULL,NULL,NULL,0,0,0,0) &&
           q36_gpu_tensor_read(out,0,got,width*4) && !memcmp(got,want,width*4);
    }
    q36_gpu_tensor_free(in); q36_gpu_tensor_free(out); q36_gpu_tensor_free(scale);
    free(x); free(want); free(got);
    fprintf(stderr,"35B embedding RMS matches CPU rounding: %s\n",ok ? "OK" : "FAIL");
    return ok;
}

static bool batched_ple(q36_model *m) {
    q36_engine e={.model=*m,.backend=Q36_BACKEND_VULKAN,.variant=g_q36_shape.variant,
                  .layer_start=1,.layer_end=1};
    e.distributed.role=Q36_DISTRIBUTED_WORKER;
    q36_q4_bind(&e.weights,m,NULL);
    q36_layer_weights *l=&e.weights.layer[1];
    const q36_tensor *weights[]={l->ple_key,l->ple_value,l->ple_norm_key,
                                l->ple_norm_query,l->ple_norm_conv,l->ple_conv};
    bool ok=true;
    for (unsigned i=0;ok && i<sizeof(weights)/sizeof(*weights);i++) {
        const q36_tensor *w=weights[i];
        ok=q36_gpu_cache_model_range(m->map,m->size,w->abs_offset,w->bytes,NULL);
    }
    enum { nt=18 };
    int tokens[nt]; uint32_t width=4*Q36_N_EMBD;
    float *input=xmalloc(nt*width*4), *ref=xmalloc(nt*width*4), *out=xmalloc(width*4);
    for (unsigned i=0;i<nt;i++) tokens[i]=31+i*i;
    for (unsigned i=0;i<nt*width;i++) input[i]=sinf(i*.031f);
    float error=0;
    bool cpu=e.variant==Q36_VARIANT_QWEN4_35B;
    if (cpu) {
        q36_q4_state st={.ple_prev={248044,248044,248044},.ple_hist=xcalloc(9u*width,4)};
        memcpy(ref,input,nt*width*4);
        for (unsigned i=0;i<nt;i++) q36_q4_ple(m,l,&st,tokens[i],ref+i*width);
        free(st.ple_hist);
    }
    for (unsigned pass=0;ok && pass<2;pass++) {
        q36_q4_state st={.cap=64,.ple_prev={248044,248044,248044}};
        ok=q36_q4_gpu_init(&st,&e);
        q36_q4_gpu *g=st.gpu;
        for (unsigned i=0;ok && i<nt;) {
            unsigned n=pass && i<nt-1 ? (nt-1-i<7 ? nt-1-i : 7) : 1;
            ok=q36_q4_gpu_rows(g,n);
            g->tokens=n; g->batch=false; q36_q4_gpu_row(g,0);
            for (unsigned t=0;ok && t<n;t++)
                ok=q36_gpu_tensor_write(g->row[t][Q4_R],0,input+(i+t)*width,width*4);
            if (ok) ok=n==1 ? q36_q4_gpu_ple(g,m,l,&st,tokens[i],false) :
                    q36_q4_gpu_ple_batch(g,m,l,&st,tokens+i,false);
            for (unsigned t=0;ok && t<n;t++) {
                float *want=ref+(i+t)*width;
                ok=q36_gpu_tensor_read(g->row[t][Q4_R],0,cpu || pass ? out : want,width*4);
                for (unsigned j=0;ok && (cpu || pass) && j<width;j++) {
                    error=fmaxf(error,fabsf(out[j]-want[j]));
                    ok=isfinite(out[j]) && error<=(cpu ? 0 : 2e-6f);
                }
            }
            i+=n;
        }
        q36_q4_gpu_free(st.gpu);
    }
    free(input); free(ref); free(out);
    fprintf(stderr,"PLE disk gather and causal history across prompt chunks: max_abs %.9g %s\n",error,ok ? "OK" : "FAIL");
    return ok;
}

/* A synthetic adapter with a visible effect on every attention projection. */
static q36_q4_lora *fake_lora(uint32_t rank) {
    static const uint32_t in[]={2048,2048,2048,4096}, out[]={8192,512,512,2048};
    q36_q4_lora *lora=xcalloc(1,sizeof(*lora));
    lora->rank=rank;
    for (uint32_t il=3; il<Q36_N_LAYER; il+=4) for (unsigned i=0; i<Q4_LORA_COUNT; i++) {
        uint64_t a=(uint64_t)in[i]*rank, b=(uint64_t)out[i]*rank;
        uint16_t *w=xmalloc((a+b)*2);
        for (uint64_t j=0; j<a+b; j++) w[j]=q36_f32_to_f16(sinf(j*.37f+il+i)*(j<a ? .02f : .05f));
        lora->layer[il][i]=(q36_q4_lora_pair){.a=w,.b=w+a,.in=in[i],.out=out[i],.rank=rank,.scale=2};
    }
    return q36_q4_lora_upload(lora) ? lora : NULL;
}

static void fake_lora_free(q36_q4_lora *lora) {
    for (uint32_t il=0; il<Q36_MAX_LAYER; il++) for (unsigned i=0; i<Q4_LORA_COUNT; i++) free((void *)lora->layer[il][i].a);
    q36_q4_lora_free(lora);
}

/* Compare each projection and token count with the CPU, and with one token at a time. */
static bool lora_projections(void) {
    q36_q4_lora *lora=fake_lora(32);
    const uint32_t counts[]={1,2,7,128}, max=128;
    q36_gpu_tensor *in=q36_gpu_tensor_alloc(max*65536), *out=q36_gpu_tensor_alloc(max*65536);
    q36_gpu_tensor *lo=q36_gpu_tensor_alloc(max*32*4+64);
    float *x=xmalloc(max*65536), *y=xmalloc(max*65536), *want=xmalloc(8192*4), *first=xmalloc(8192*4);
    bool ok=lora && in && out && lo;
    for (uint64_t i=0; i<max*16384; i++) x[i]=sinf(i*.011f)+(i%5)*.1f;
    ok=ok && q36_gpu_tensor_write(in,0,x,max*65536);
    float worst=0;
    for (unsigned slot=0; ok && slot<Q4_LORA_COUNT; slot++) {
        q36_layer_weights l={.lora=lora->layer[3]};
        const q36_q4_lora_pair *p=l.lora+slot;
        for (unsigned c=0; ok && c<4; c++) {
            uint32_t n=counts[c];
            for (uint64_t i=0; i<max*16384; i++) y[i]=(float)(i%9);
            ok=q36_gpu_tensor_write(out,0,y,max*65536) &&
                q36_gpu_qwen4_lora_down(lo,16,in,p->gpu,p->in,p->rank,n,16384) &&
                q36_gpu_qwen4_lora_up(out,lo,16,p->gpu,p->in,p->out,p->rank,n,16384,p->scale) &&
                q36_gpu_tensor_read(out,0,y,max*65536);
            if (n==1) memcpy(first,y,p->out*4);
            ok=ok && !memcmp(first,y,p->out*4);
            for (uint32_t t=0; ok && t<max; t++) {
                for (uint32_t i=0; i<p->out; i++) want[i]=(float)(((uint64_t)t*16384+i)%9);
                if (t<n) q36_q4_lora_apply(&l,slot,x+t*16384,want);
                for (uint32_t i=0; i<p->out; i++) worst=fmaxf(worst,fabsf(want[i]-y[t*16384+i]));
                for (uint32_t i=p->out; i<16384; i++) ok=ok && y[t*16384+i]==(float)(((uint64_t)t*16384+i)%9);
            }
        }
    }
    ok=ok && worst<2e-5f;
    fprintf(stderr,"LoRA projections against CPU: max_abs %.9g %s\n",worst,ok ? "OK" : "FAIL");
    free(x); free(y); free(want); free(first);
    q36_gpu_tensor_free(in); q36_gpu_tensor_free(out); q36_gpu_tensor_free(lo);
    if (lora) fake_lora_free(lora);
    return ok;
}

/* A synthetic bridge whose factors are exact in F16. */
static float *fake_rows(uint64_t n, float base, float scale, uint32_t seed) {
    float *w=xmalloc(n*sizeof(*w));
    for (uint64_t i=0; i<n; i++) w[i]=q36_f16_to_f32(q36_f32_to_f16(base+scale*sinf(i*.37f+seed)));
    return w;
}

static bool loop_bridge(void) {
    const uint32_t H=4*Q36_N_EMBD, rank=32, max=128, row=16384;
    q36_q4_loop *loop=xcalloc(1,sizeof(*loop));
    for (uint32_t p=2; p<=Q4_LOOP_MAX; p++) for (int i=-1; i<Q4_LOOP_MIXERS; i++) {
        q36_q4_bridge *b=i<0 ? &loop->bundle[p].entry : &loop->bundle[p].mix[i];
        b->rank=rank; b->in=i<0 ? 2*H : H;
        b->norm[0]=fake_rows(H,1,.1f,i+p); b->norm[1]=i<0 ? fake_rows(H,1,.1f,i+p+1) : NULL;
        b->gate[0]=fake_rows((p-1)*H,i<0 ? .2f : 1,.1f,i+p+2); b->gate[1]=fake_rows((p-1)*H,0,.2f,i+p+3);
        b->a=fake_rows((uint64_t)b->in*rank,0,.02f,i+p+4); b->b=fake_rows((uint64_t)H*rank,0,.05f,i+p+5);
    }
    bool ok=q36_q4_loop_upload(loop);
    float *x=xmalloc((uint64_t)max*row*4), *y=xmalloc((uint64_t)max*row*4), *one=xmalloc((uint64_t)max*row*4);
    float *want=xmalloc(max*H*4), *anchor=xmalloc(max*H*4), *prev=xmalloc(max*H*4);
    float worst=0;
    for (uint32_t passes=2; ok && passes<=Q4_LOOP_MAX; passes++) for (unsigned mode=0; ok && mode<4; mode++) {
        const uint32_t counts[]={1,2,7,128}, n=counts[mode];
        q36_q4_gpu g={.loop=loop,.passes=passes,.tokens=n,.row_cap=n,.last=Q36_N_LAYER-1};
        g.base[Q4_R]=q36_gpu_tensor_alloc(n*65536ull);
        g.base[Q4_BLOCK]=q36_gpu_tensor_alloc(n*131072ull);
        g.base[Q4_GATE]=q36_gpu_tensor_alloc(n*65536ull);
        for (uint64_t i=0; i<(uint64_t)n*row; i++) x[i]=sinf(i*.011f)*(1+i/H%4)+(i%5)*.1f;
        for (uint32_t t=0; t<n; t++) memcpy(want+t*H,x+(uint64_t)t*row,H*4);
        ok=q36_gpu_tensor_write(g.base[Q4_R],0,x,(uint64_t)n*row*4);
        for (uint32_t i=Q4_LOOP_START; ok && i<Q4_LOOP_END+(passes-1)*Q4_LOOP_WIDTH; i++) {
            q36_q4_step q=q36_q4_step_at(i,passes);
            ok=q36_q4_gpu_loop_step(&g,q);
            for (uint32_t t=0; t<n; t++) q36_q4_loop_step(loop,passes,q,want+t*H,anchor+t*H,prev+t*H);
        }
        ok=ok && q36_gpu_tensor_read(g.base[Q4_R],0,y,(uint64_t)n*row*4);
        if (!mode) memcpy(one,y,H*4);
        ok=ok && !memcmp(one,y,H*4);
        for (uint32_t t=0; ok && t<n; t++) {
            for (uint32_t i=0; i<H; i++) worst=fmaxf(worst,fabsf(y[(uint64_t)t*row+i]-want[t*H+i]));
            /* The rest of a residual row belongs to other buffers. */
            ok=!memcmp(y+(uint64_t)t*row+H,x+(uint64_t)t*row+H,(row-H)*4);
        }
        q36_gpu_tensor_free(g.base[Q4_R]); q36_gpu_tensor_free(g.base[Q4_BLOCK]); q36_gpu_tensor_free(g.base[Q4_GATE]);
        q36_gpu_tensor_free(g.loop_anchor); q36_gpu_tensor_free(g.loop_prev); q36_gpu_tensor_free(g.loop_lo);
    }
    ok=ok && worst<3e-5f;
    fprintf(stderr,"Loop bridge against CPU: max_abs %.9g %s\n",worst,ok ? "OK" : "FAIL");
    for (uint32_t p=2; p<=Q4_LOOP_MAX; p++) for (int i=-1; i<Q4_LOOP_MIXERS; i++) {
        q36_q4_bridge *b=i<0 ? &loop->bundle[p].entry : &loop->bundle[p].mix[i];
        const float *w[]={b->norm[0],b->norm[1],b->gate[0],b->gate[1],b->a,b->b};
        for (unsigned j=0; j<6; j++) free((void *)w[j]);
    }
    q36_q4_loop_free(loop);
    free(x); free(y); free(one); free(want); free(anchor); free(prev);
    return ok;
}

static bool batched_layers(q36_model *m, q36_kv_cache_type key, q36_kv_cache_type value, q36_q4_lora *lora) {
    const char *setting=getenv("Q36_VK_FLASH_OPS");
    char *saved=setting ? strdup(setting) : NULL;
    q36_engine engine={0};
    engine.model=*m; engine.backend=Q36_BACKEND_VULKAN; engine.variant=g_q36_shape.variant;
    bool nvfp4=q36_resolve_kv(engine.backend,&key,&value);
    engine.cache_type_k=key; engine.cache_type_v=value; engine.hybrid_kv=nvfp4;
    bool qwen4=engine.variant==Q36_VARIANT_QWEN4_35B;
    if (qwen4) engine.prefill_cap_override=Q36_GPU_QWEN4_BATCH_MAX;
    else engine.distributed.role=Q36_DISTRIBUTED_WORKER;
    uint32_t width=4*Q36_N_EMBD;
    q36_q4_bind(&engine.weights,m,NULL);
    engine.lora=lora;
    if (lora) for (uint32_t i=3; i<Q36_N_LAYER; i+=4) engine.weights.layer[i].lora=lora->layer[i];
    q36_q4_state state={0}; unsigned nt=qwen4 ? Q36_GPU_QWEN4_BATCH_MAX+1 : 33; state.cap=nt;
    q36_session session={0}; session.engine=&engine; session.runtime=&state;
    /* Qwen4 Q2 switches expert formats at layers 24 and 32. Compare each
     * combination across single-token, verifier and tiled prefill paths. */
    const uint32_t layers[]={0,3,11,24,33};
    uint32_t nlayer=qwen4 ? sizeof(layers)/sizeof(*layers) : 3;
    int tokens[Q36_GPU_QWEN4_BATCH_MAX+1]; for (uint32_t i=0; i<nt; i++) tokens[i]=11+i;
    float *input=xmalloc(nt*width*4), *before=xmalloc(nt*width*4), *after=xcalloc(nt*width,4);
    for (uint32_t i=0; i<nt*width; i++) input[i]=sinf(i*.019f)+(i%11)*.03f;
    bool ok=true;
    for (uint32_t k=0; ok && k<nlayer; k++) {
        uint32_t il=layers[k]; engine.layer_start=engine.layer_end=il;
        if ((nvfp4 || lora) && il%4!=3) continue;
        /* Compare prefill and decode on both sides of the 128-row attention span. */
        if (nvfp4) {
            engine.routed_quant_bits=il==3 ? 2 : 0;
            nt=il==3 ? Q36_Q4_SPAN+1 : Q36_GPU_QWEN4_BATCH_MAX+1;
        }
        char prefix[64]; size_t len=snprintf(prefix,sizeof(prefix),"blk.%u.",il);
        for (uint64_t i=0; ok && i<m->n_tensors; i++) {
            const q36_tensor *t=m->tensors+i;
            if (t->name.len<len || memcmp(t->name.ptr,prefix,len)) continue;
            if (qwen4 && q36_vulkan_pack_weight(&engine,t))
                ok=q36_gpu_inkling_cache(m->map,m->size,t->abs_offset,t->bytes,t->type,t->dim[0]);
            else ok=q36_gpu_cache_model_range(m->map,m->size,t->abs_offset,t->bytes,NULL);
        }
        const uint32_t counts[]={1,8,24,32,128,Q36_GPU_QWEN4_BATCH_MAX,2};
        uint32_t modes=qwen4 ? sizeof(counts)/sizeof(*counts) : 4;
        for (uint32_t mode=0; ok && mode<modes; mode++) {
            setenv("Q36_VK_FLASH_OPS",qwen4 || mode ? "1" : "0",1);
            ok=q36_q4_gpu_init(&state,&engine);
            if (!ok) break;
            uint32_t count=counts[mode];
            for (uint32_t t=0; ok && t<nt; ) {
                uint32_t n=nt-t<count ? nt-t : count;
                if (n>1 && t+n==nt) n--;
                ok=q36_q4_gpu_forward_batch(&session,tokens+t,n,t,false,il,il,
                        input+(uint64_t)t*width,(mode ? after : before)+(uint64_t)t*width,NULL,NULL);
                t+=n;
            }
            q36_q4_gpu_free(state.gpu); state.gpu=NULL;
            if (mode && ok) ok=!memcmp(before,after,nt*width*4);
        }
        float max=0;
        for (uint32_t i=0; i<nt*width; i++) if (fabsf(before[i]-after[i])>max) max=fabsf(before[i]-after[i]);
        ok=ok && !memcmp(before,after,nt*width*4);
        fprintf(stderr,"Batched layer %u%s %s/%s including following decode: max_abs %.9g %s\n",
            il,lora ? " with LoRA" : "",nvfp4 ? "nvfp4" : q36_kv_cache_type_name(key),
            nvfp4 ? "nvfp4" : q36_kv_cache_type_name(value),max,ok ? "OK" : "FAIL");
    }
    free(input); free(before); free(after);
    if (saved) { setenv("Q36_VK_FLASH_OPS",saved,1); free(saved); }
    else unsetenv("Q36_VK_FLASH_OPS");
    return ok;
}

static bool batched_matrices(q36_model *m) {
    bool qwen4=g_q36_shape.variant==Q36_VARIANT_QWEN4_35B;
    uint32_t mode=qwen4 ? Q36_GPU_MATMUL_QWEN4 : 0;
    bool seen[43][4] = {{0}};
    q36_gpu_tensor *input = q36_gpu_tensor_alloc(32*65536), *output = q36_gpu_tensor_alloc(32*65536);
    q36_gpu_tensor *single = q36_gpu_tensor_alloc(128);
    bool ok = input && output && single;
    for (uint64_t j = 0; ok && j < m->n_tensors; j++) {
        const q36_tensor *t = m->tensors+j;
        if (t->ndim < 2 || t->type > 42 || t->dim[0] > 10240) continue;
        uint32_t group = t->dim[0] < 1024 ? 0 : t->dim[0] < 4096 ? 1 : t->dim[0] < 8192 ? 2 : 3;
        uint32_t width=t->dim[0], rows=t->dim[1]<32 ? t->dim[1] : 32;
        bool hc=qwen4 && t->type==Q36_TENSOR_Q8_0 && width==256 && q36_gpu_qwen4_q8_pack_supported(width);
        if (qwen4 && (t->ndim!=2 || rows<32 || (!hc && q36_gpu_qwen4_k_shape(t->type,width)<0))) continue;
        uint32_t tokens=hc ? 32 : qwen4 ? 2 : 8;
        if (seen[t->type][group]) continue;
        seen[t->type][group] = true;
        uint64_t stride=0; float reference[32][32], got[32];
        float *x = xmalloc((uint64_t)width*4);
        ok = tensor_nbytes(t->type,width,&stride) && (qwen4 ?
            q36_gpu_inkling_cache(m->map,m->size,t->abs_offset,rows*stride,t->type,width) :
            q36_gpu_cache_model_range(m->map,m->size,t->abs_offset,rows*stride,NULL));
        for (uint32_t k = 0; ok && k < tokens; k++) {
            for (uint32_t i = 0; i < width; i++) x[i] = sinf(i*.13f+k*.21f)+(i%7)*.1f;
            q36_gpu_tensor *view = q36_gpu_tensor_view(input,(uint64_t)k*65536,(uint64_t)width*4);
            ok = view && q36_gpu_tensor_write(view,0,x,width*4) &&
                q36_gpu_cached_matmul(single,view,m->map,m->size,t->abs_offset,rows*stride,
                    0,t->type,width,rows,stride,1,rows*4,NULL,mode) && q36_gpu_tensor_read(single,0,reference[k],rows*4);
            q36_gpu_tensor_free(view);
        }
        ok = ok && q36_gpu_cached_matmul(output,input,m->map,m->size,t->abs_offset,rows*stride,
                0,t->type,width,rows,stride,tokens,65536,NULL,mode);
        float max = 0;
        for (uint32_t k = 0; ok && k < tokens; k++) {
            ok = q36_gpu_tensor_read(output,(uint64_t)k*65536,got,rows*4);
            for (uint32_t i = 0; i < rows; i++) if (fabsf(got[i]-reference[k][i]) > max) max=fabsf(got[i]-reference[k][i]);
            ok = ok && !memcmp(got,reference[k],rows*4);
        }
        fprintf(stderr,"Batch %s %ux%u: max_abs %.9g %s\n",tensor_type_name(t->type),width,rows,max,ok ? "OK" : "FAIL");
        free(x);
    }
    q36_gpu_tensor_free(input); q36_gpu_tensor_free(output); q36_gpu_tensor_free(single);
    return ok;
}

static bool gpu_router(void) {
    q36_gpu_tensor *input=q36_gpu_tensor_alloc(8*65536), *output=q36_gpu_tensor_alloc(8*65536);
    float x[512], values[10]; uint32_t ids[10], meta[74];
    bool ok=input && output;
    for (uint32_t pass=0; ok && pass<8; pass++) {
        uint32_t n=pass%2 ? 512 : 256;
        for (uint32_t row=0; ok && row<8; row++) {
            for (uint32_t i=0; i<n; i++) x[i]=pass==0 ? 0 : sinf(i*.13f+pass+row)*8+(i%7)*.1f;
            ok=q36_gpu_tensor_write(input,row*65536,x,n*4);
        }
        uint32_t p[8]={23,n,0,0,3};
        q36_gpu_tensor *t[6]={output,input,output,output,output,output};
        ok=ok && q36_gpu_qwen4_op_rows(t,p,1,8,false);
        for (uint32_t row=0; ok && row<8; row++) {
            for (uint32_t i=0; i<n; i++) x[i]=pass==0 ? 0 : sinf(i*.13f+pass+row)*8+(i%7)*.1f;
            q36_topk_indices(x,n,10,ids,values); q36_softmax_inplace(values,10);
            ok=q36_gpu_tensor_read(output,row*65536,meta,sizeof(meta));
            for (uint32_t i=0; ok && i<10; i++) {
                float weight; memcpy(&weight,meta+64+i,4);
                ok=ids[i]==meta[i] && !memcmp(values+i,&weight,4);
                if (!ok) fprintf(stderr,"router pass=%u row=%u lane=%u id=%u/%u weight=%.9g/%.9g\n",
                                 pass,row,i,ids[i],meta[i],values[i],weight);
            }
        }
    }
    fprintf(stderr,"GPU router: ordered ties and 64 batched softmax cases %s\n",ok ? "OK" : "FAIL");
    q36_gpu_tensor_free(input); q36_gpu_tensor_free(output);
    return ok;
}

/* Tiled prefill and decode share the sign masks. Check the packed rows
 * independently against the CPU reading the original GGUF blocks. */
static bool packed_expert_rows(q36_model *m, q36_q4_gpu *g, const q36_tensor *t) {
    enum { rows=128 };
    uint32_t width=t->dim[0];
    uint64_t stride;
    float x[2048], ref[rows], got[rows];
    if (width>2048 || t->dim[1]<rows || !tensor_nbytes(t->type,width,&stride)) return false;
    for (uint32_t i=0;i<width;i++) x[i]=sinf(i*.13f)+(i%7)*.1f;
    q36_q4_matvec_rows(m,t,0,rows,x,ref);
    bool ok=q36_gpu_tensor_write(g->v[Q4_X],0,x,width*4) &&
        q36_gpu_cached_matmul(g->v[Q4_BLOCK],g->v[Q4_X],m->map,m->size,t->abs_offset,t->bytes,
            0,t->type,width,rows,stride,1,rows*4,NULL,Q36_GPU_MATMUL_QWEN4) &&
        q36_gpu_tensor_read(g->v[Q4_BLOCK],0,got,sizeof(got));
    for (uint32_t i=0;ok && i<rows;i++)
        ok=isfinite(got[i]) && fabsf(got[i]-ref[i])<=0.0003f+fabsf(ref[i])*0.00001f;
    fprintf(stderr,"Packed %s %ux%u vs CPU: %s\n",tensor_type_name(t->type),width,rows,ok ? "OK" : "FAIL");
    return ok;
}

static bool routed_experts(q36_model *m) {
    q36_engine engine = {.variant=g_q36_shape.variant};
    q36_session session = {0};
    session.engine = &engine;
    q36_q4_gpu *g = xcalloc(1,sizeof(*g));
    g->resident = true;
    for (uint32_t i = 0; i < Q4_NBUF; i++)
        g->v[i] = q36_gpu_tensor_alloc(i == Q4_BLOCK ? 131072 : 65536);
    float x[2560], before[2560], after[2560];
    bool qwen4=g_q36_shape.variant==Q36_VARIANT_QWEN4_35B;
    g->qwen4=qwen4;
    const uint32_t flash_layers[]={0,4,15,11,19,24}, qwen4_layers[]={0,24,33};
    const uint32_t *layers=qwen4 ? qwen4_layers : flash_layers;
    uint32_t width=Q36_N_EMBD;
    bool ok = true;
    for (uint32_t j = 0; ok && j < (qwen4 ? 3u : 6u); j++) {
        q36_layer_weights l = {0};
        q36_tensor **fields[] = {&l.ffn_gate_exps,&l.ffn_up_exps,&l.ffn_down_exps,
            &l.ffn_gate_inp,&l.ffn_gate_inp_shexp,&l.ffn_gate_shexp,&l.ffn_up_shexp,&l.ffn_down_shexp};
        const char *names[] = {"ffn_gate_exps","ffn_up_exps","ffn_down_exps","ffn_gate_inp",
            "ffn_gate_inp_shexp","ffn_gate_shexp","ffn_up_shexp","ffn_down_shexp"};
        for (uint32_t i = 0; ok && i < 8; i++) {
            char name[128]; snprintf(name,sizeof(name),"blk.%u.%s.weight",layers[j],names[i]);
            *fields[i] = model_find_tensor(m,name);
            const q36_tensor *t = *fields[i];
            if (t && i<3 && q36_vulkan_pack_weight(&engine,t)) {
                ok=q36_gpu_inkling_cache(m->map,m->size,t->abs_offset,t->bytes,t->type,t->dim[0]);
                if (ok && qwen4 && (t->type==Q36_TENSOR_IQ2_XXS || t->type==Q36_TENSOR_IQ2_XS ||
                                    t->type==Q36_TENSOR_IQ3_XXS || t->type==Q36_TENSOR_IQ2_S ||
                                    t->type==Q36_TENSOR_IQ3_S))
                    ok=packed_expert_rows(m,g,t);
            } else ok=t && q36_gpu_cache_model_range(m->map,m->size,t->abs_offset,t->bytes,NULL);
        }
        for (uint32_t pass = 0; ok && pass < 3; pass++) {
            for (uint32_t i = 0; i < width; i++) x[i] = sinf(i*.13f+pass) + (i%7)*.1f;
            setenv("Q36_VK_FLASH_EXPERTS","0",1);
            ok = q36_gpu_tensor_write(g->v[Q4_X],0,x,width*4) && q36_q4_gpu_moe(g,m,&l,&session,layers[j],false) &&
                 q36_gpu_tensor_read(g->v[Q4_BLOCK],0,before,width*4);
            setenv("Q36_VK_FLASH_EXPERTS","1",1);
            ok = ok && q36_gpu_tensor_write(g->v[Q4_X],0,x,width*4) && q36_q4_gpu_moe(g,m,&l,&session,layers[j],false) &&
                 q36_gpu_tensor_read(g->v[Q4_BLOCK],0,after,width*4);
            float maximum = 0;
            for (uint32_t i = 0; i < width; i++) if (fabsf(before[i]-after[i]) > maximum) maximum=fabsf(before[i]-after[i]);
            ok = ok && (qwen4 ? maximum<1e-4f : !memcmp(before,after,width*4));
            fprintf(stderr,"Routed experts layer %u input %u max_abs %.9g %s\n",layers[j],pass,maximum,ok ? "OK" : "FAIL");
        }
    }
    unsetenv("Q36_VK_FLASH_EXPERTS");
    q36_q4_gpu_free(g);
    return ok;
}

int main(int argc, char **argv) {
    if (argc != 2) return 1;
    q36_model m;
    model_open(&m,argv[1],false);
    config_validate_model(&m);
    if (g_q36_shape.variant == Q36_VARIANT_QWEN4_35B) {
        q36_engine e = {.backend=Q36_BACKEND_VULKAN,.variant=Q36_VARIANT_QWEN4_35B,.model=m};
        e.weights.token_embd = required_tensor(&m,"token_embd.weight");
        if (!q36_q4_resident(&e)) return 1;
        for (uint64_t i=0; i<m.n_tensors; i++) {
            q36_tensor *t = m.tensors+i;
            bool disk_only = (t->name.len>=7 && !memcmp(t->name.ptr,"blk.40.",7)) ||
                             q36_streq(t->name,"per_layer_token_embd.weight");
            if (q36_vulkan_prewarm_skip_tensor(&e,t) != disk_only) return 1;
        }
        e.ssd_streaming = true;
        if (!q36_q4_resident(&e)) return 1;
        const q36_tensor *gate=required_tensor(&m,"blk.0.ffn_gate_exps.weight");
        e.weights.layer[0].ffn_gate_exps=(q36_tensor *)gate;
        if (!q36_vulkan_prewarm_skip_tensor(&e,gate) || q36_vulkan_prewarm_skip_tensor(&e,e.weights.token_embd)) return 1;
        e.ssd_streaming_full_layers=1;
        if (q36_vulkan_prewarm_skip_tensor(&e,gate)) return 1;
        fprintf(stderr,"Normal Vulkan keeps the Qwen4 trunk and embedding table resident: OK\n");
    }
    if (!q36_gpu_init()) return 1;
    bool seen[43][4] = {{0}};
    uint32_t tested = 0;
    for (uint64_t j = 0; j < m.n_tensors; j++) {
        const q36_tensor *t = m.tensors + j;
        if (t->ndim < 2 || t->type > 42 || t->dim[0] > 10240) continue;
        uint32_t group = t->dim[0] < 1024 ? 0 : t->dim[0] < 4096 ? 1 : t->dim[0] < 8192 ? 2 : 3;
        if (seen[t->type][group]) continue;
        seen[t->type][group] = true;
        bool tiled = t->type == Q36_TENSOR_IQ3_XXS || t->type == Q36_TENSOR_IQ3_S ||
                     t->type == Q36_TENSOR_IQ4_XS || (t->type >= 10 && t->type <= 14);
        for (uint32_t pass = 0; pass < (tiled ? 2u : 1u); pass++) {
        uint32_t limit = pass ? 8 : 7;
        uint32_t n = t->dim[0], rows = t->dim[1] < limit ? t->dim[1] : limit;
        float *x = xmalloc(n * 4), *cpu = xmalloc(rows * 4), *gpu = xmalloc(rows * 4);
        for (uint32_t i = 0; i < n; i++) x[i] = sinf(i * 0.13f) + (int)(i % 7) * 0.1f;
        q36_q4_matvec_rows(&m,t,0,rows,x,cpu);
        q36_gpu_tensor *input = q36_gpu_tensor_alloc(n * 4), *output = q36_gpu_tensor_alloc(rows * 4);
        uint64_t stride = 0;
        bool ok = input && output && tensor_nbytes(t->type,n,&stride) &&
            q36_gpu_tensor_write(input,0,x,n * 4) &&
            q36_gpu_stream_matvec(output,input,m.fd,t->abs_offset,t->type,n,rows,stride) &&
            q36_gpu_tensor_read(output,0,gpu,rows * 4);
        float *cached = xmalloc(rows*4);
        ok = ok && q36_gpu_cache_model_range(m.map,m.size,t->abs_offset,rows*stride,NULL) &&
            q36_gpu_cached_matvec(output,input,m.map,m.size,t->abs_offset,rows*stride,
                                  0,t->type,n,rows,stride,NULL) &&
            q36_gpu_tensor_read(output,0,cached,rows*4);
        if (ok && n % 256 == 0) {
            q36_gpu_tensor *packed = q36_gpu_tensor_alloc((uint64_t)(n/256)*296);
            ok = packed && q36_gpu_quantize_q8_k_tensor(packed,input,n,1) &&
                q36_gpu_cached_matvec(output,input,m.map,m.size,t->abs_offset,rows*stride,
                                      0,t->type,n,rows,stride,packed) &&
                q36_gpu_tensor_read(output,0,cached,rows*4);
            for (uint32_t i = 0; ok && i < rows; i++)
                if (memcmp(gpu+i,cached+i,sizeof(float))) ok = false;
            q36_gpu_tensor_free(packed);
        }
        /* SSD slots keep the original GGUF layout even on the packed Qwen4 path. */
        if (ok && pass && t->type==Q36_TENSOR_IQ3_S) {
            ok=q36_gpu_cached_matmul(output,input,m.map,m.size,t->abs_offset,rows*stride,
                0,t->type,n,rows,stride,1,rows*4,NULL,Q36_GPU_MATMUL_QWEN4) &&
                q36_gpu_tensor_read(output,0,cached,rows*4);
            for (uint32_t i=0;ok && i<rows;i++)
                ok=isfinite(cached[i]) && fabsf(cpu[i]-cached[i])<=0.0003f+fabsf(cpu[i])*0.00001f;
        }
        FILE *frame = tmpfile();
        uint8_t header[16];
        uint64_t fields[] = {t->abs_offset,rows*stride};
        for (uint32_t f = 0; f < 2; f++) for (uint32_t b = 0; b < 8; b++)
            header[f*8+b] = fields[f] >> (56-b*8);
        ok = ok && frame && fwrite(header,1,16,frame) == 16 &&
            fwrite(m.map+t->abs_offset,1,rows*stride,frame) == rows*stride;
        if (frame) rewind(frame);
        ok = ok && q36_gpu_cache_model_range_from_fd(m.map,m.size,t->abs_offset,rows*stride,fileno(frame)) &&
            q36_gpu_cached_matvec(output,input,m.map,m.size,t->abs_offset,rows*stride,
                                  0,t->type,n,rows,stride,NULL) &&
            q36_gpu_tensor_read(output,0,cached,rows*4);
        if (frame) fclose(frame);
        float max = 0;
        for (uint32_t i = 0; ok && i < rows; i++) {
            float error = fabsf(cpu[i] - gpu[i]);
            if (!isfinite(gpu[i]) || error > 0.0003f + fabsf(cpu[i]) * 0.00001f) ok = false;
            if (memcmp(gpu+i,cached+i,sizeof(float))) ok = false;
            if (error > max) max = error;
        }
        fprintf(stderr,"%s %ux%u: max_abs %.9g %s\n",tensor_type_name(t->type),n,rows,max,ok ? "OK" : "FAIL");
        q36_gpu_tensor_free(input); q36_gpu_tensor_free(output);
        free(x); free(cpu); free(gpu); free(cached);
        if (!ok) return 1;
        tested++;
        }
    }
    if (g_q36_shape.variant == Q36_VARIANT_FLASH_NEXT &&
        (!gpu_router() || !batched_matrices(&m))) return 1;
    if (g_q36_shape.variant == Q36_VARIANT_QWEN4_35B &&
        (!batched_matrices(&m) || !qwen4_hc_verify(&m) || !qwen4_router(&m) || !qwen4_shared(&m) ||
         !qwen4_rope() || !qwen4_controls(&m) || !qwen4_residual() || !qwen4_norm(&m) || !qwen4_delta() ||
         !packed_attention(Q36_KV_CACHE_F16,Q36_KV_CACHE_F16,false,false) ||
         !packed_attention(Q36_KV_CACHE_Q8_0,Q36_KV_CACHE_Q8_0,false,false) ||
         !packed_attention(Q36_KV_CACHE_Q8_0,Q36_KV_CACHE_Q4_0,false,false) ||
         !packed_attention(Q36_KV_CACHE_Q8_0,Q36_KV_CACHE_Q4_0,true,false) ||
         !packed_attention(Q36_KV_CACHE_Q8_0,Q36_KV_CACHE_Q8_0,false,true) ||
         !packed_attention(Q36_KV_CACHE_Q8_0,Q36_KV_CACHE_Q4_0,false,true) ||
         !packed_attention(Q36_KV_CACHE_Q8_0,Q36_KV_CACHE_Q4_0,true,true) ||
         !packed_attention(Q36_KV_CACHE_Q4_0,Q36_KV_CACHE_Q4_0,false,true))) return 1;
    if (g_q36_shape.variant==Q36_VARIANT_QWEN4_35B &&
        (!nvfp4_rows() || !compact_index_chunks(&m,false) || !compact_index_chunks(&m,true) || !sparse_refinement())) return 1;
    q36_q4_open_ngrams(&m,argv[1]);
    if (g_q36_shape.variant==Q36_VARIANT_QWEN4_35B) {
        q36_q4_lora *lora=fake_lora(32);
        if (!lora || !lora_projections() || !loop_bridge() ||
            !batched_layers(&m,Q36_KV_CACHE_AUTO,Q36_KV_CACHE_AUTO,lora)) return 1;
        fake_lora_free(lora);
    }
    if (!batched_layers(&m,Q36_KV_CACHE_F16,Q36_KV_CACHE_F16,NULL) ||
        (g_q36_shape.variant==Q36_VARIANT_QWEN4_35B &&
         (!batched_layers(&m,Q36_KV_CACHE_Q8_0,Q36_KV_CACHE_Q4_0,NULL) ||
          !batched_layers(&m,Q36_KV_CACHE_AUTO,Q36_KV_CACHE_AUTO,NULL))) ||
        !batched_ple(&m) || !routed_experts(&m) || !context_scores() || !sparse_selection() ||
        !streamed_head(&m) || !sparse_scores() || !resident_stream_errors() || !suffix_cache_growth()) return 1;
    q36_gpu_cleanup(); model_close(&m);
    printf("%u streamed matrix type/shape comparisons passed\n",tested);
    return 0;
}
