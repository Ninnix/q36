/* Exercise pressure without occupying the rest of the machine's RAM. */
#include "../q36.c"

static char err[512];

static void check(bool ok,const char *what) {
    if (!ok) {
        fprintf(stderr,"%s failed %s\n",what,err);
        exit(1);
    }
}

static void test_growth(void) {
    q36_engine engine={.backend=Q36_BACKEND_VULKAN,.cache_type_k=Q36_KV_CACHE_Q8_0,
        .cache_type_v=Q36_KV_CACHE_Q4_0,.autotomy=true};
    q36_session s={.engine=&engine,.ctx_size=8193};
    for (unsigned dense=0;dense<2;dense++) {
        g_q36_shape=dense ? Q36_SHAPE_27B : Q36_SHAPE_35B_A3B;
        engine.variant=g_q36_shape.variant;
        engine.mtp_ready=false;
        uint64_t row=q36_autotomy_extra(&engine,1024,1025);
        engine.mtp_ready=true;
        uint64_t mtp=q36_autotomy_extra(&engine,1024,1025);
        check(row && mtp>row,"draft row accounting");
        check(q36_autotomy_target(&s,1024,1025,mtp*3072)==4096,"normal growth");
        check(q36_autotomy_target(&s,1024,1025,mtp*256)==1280,"tight growth");
        check(q36_autotomy_target(&s,1024,1025,mtp)==1025,"no premature release");
        check(q36_autotomy_target(&s,1024,1300,0)==1300,"entire batch required");
        check(q36_autotomy_target(&s,8192,8193,UINT64_MAX)==8193,"clip at context limit");
    }
}

static void test_dense(void) {
    g_q36_shape=Q36_SHAPE_27B;
    q36_tensor t[]={
        {.name={"token_embd.weight",17},.bytes=4096},
        {.name={"blk.0.attn_q.weight",19},.bytes=257},
        {.name={"blk.64.attn_q.weight",20},.bytes=8192}
    };
    q36_engine e={.backend=Q36_BACKEND_VULKAN,.variant=Q36_VARIANT_27B,
        .cache_type_k=Q36_KV_CACHE_Q8_0,.cache_type_v=Q36_KV_CACHE_Q4_0,
        .autotomy=true,.context_size=8192,.context_limit=262144,.planned_sessions=2,
        .model={.tensors=t,.n_tensors=3},.weights={.token_embd=t}};
    uint64_t session=q36_engine_context_memory(&e,e.context_size,0).total_bytes;
    e.dense_session_limit=q36_autotomy_dense_budget(&e,512+session*2);
    check(e.dense_session_limit==session,"exclude host embedding and embedded MTP");
    check(q36_engine_check_context(&e,8192),"dense exact fit");
    check(!q36_engine_check_context(&e,8193),"dense oversized context");
    check(!q36_autotomy_dense_budget(&e,511),"dense weights exceed budget");
    e.autotomy=false;
    check(q36_engine_check_context(&e,8193),"standard context unchanged");
}

static void test_slots(void) {
    enum { N=96, ROW=4096, BANK=N*ROW };
    unsigned char *map=xmalloc(3*BANK);
    FILE *f=tmpfile();
    for (unsigned i=0;i<3*N;i++) memset(map+i*ROW,i,ROW);
    check(f && fwrite(map,1,3*BANK,f)==3*BANK && !fflush(f),"write weights");
    check(q36_gpu_init() && q36_gpu_set_model_map(map,3*BANK) &&
          q36_gpu_set_model_fd(fileno(f)),"Vulkan");
    q36_gpu_stream_expert_table t={.model_map=map,.model_size=3*BANK,.n_total_expert=N,
        .up_offset=BANK,.down_offset=2*BANK,.gate_expert_bytes=ROW,.up_expert_bytes=ROW,
        .down_expert_bytes=ROW};
    q36_gpu_set_streaming_expert_cache_budget(N);
    q36_gpu_qwen4_stream_cache_layout(ROW,ROW,ROW);
    check(q36_gpu_autotomy_init(&t,1),"stage");
    uint32_t ids[N];
    for (unsigned i=0;i<N;i++) ids[i]=i;
    check(q36_gpu_autotomy_stage(0,NULL,ids,N,1,1),"fill");
    for (unsigned i=0;i<4;i++) check(q36_gpu_autotomy_stage(0,NULL,ids+N-1,1,1,1),"hot");
    check(q36_gpu_synchronize() && q36_gpu_autotomy_trim(1)==32*3*ROW &&
          q36_gpu_stream_expert_cache_current_count()==64,"shrink");
    /* A moved hit must retain the original data. The coldest row has
     * been evicted and must pick up the replacement from disk. */
    unsigned char row[ROW];
    memset(row,123,ROW);
    check(pwrite(fileno(f),row,ROW,0)==ROW && pwrite(fileno(f),row,ROW,BANK-ROW)==ROW,"replace");
    uint32_t pair[]={N-1,0};
    check(q36_gpu_autotomy_stage(0,NULL,pair,1,2,2),"reload");
    for (unsigned i=0;i<3;i++) {
        q36_gpu_tensor *v=q36_gpu_cached_tensor(map,3*BANK,i*BANK,BANK);
        check(v && q36_gpu_tensor_read(v,BANK-ROW,row,ROW) && !memcmp(row,map+i*BANK+BANK-ROW,ROW),"hot survivor");
        check(q36_gpu_tensor_read(v,0,row,ROW) && row[0]==(i ? i*N : 123),"cold reload");
    }
    check(q36_gpu_autotomy_stage(0,NULL,ids,N,1,1),"multi-wave prefill");
    q36_gpu_cleanup();
    fclose(f);
    free(map);
}

static void test_model(const char *model,const char *head) {
    q36_engine_options opt={.model_path=model,.backend=Q36_BACKEND_VULKAN,.n_threads=16,
        .context_size=8192,.prefill_chunk=128,.mtp_path=head,.mtp_draft_tokens=2,.autotomy=true,
        .cache_type_k=Q36_KV_CACHE_Q8_0,.cache_type_v=Q36_KV_CACHE_Q4_0};
    q36_engine *e=NULL;
    q36_session *s=NULL;
    check(!q36_engine_open(&e,&opt) && q36_engine_has_mtp(e),"open MTP");
    check(!q36_session_create(&s,e,opt.context_size),"session");
    q36_tokens t={0};
    for (int i=0;i<16;i++) q36_tokens_push(&t,100+i);
    check(!q36_session_sync(s,&t,err,sizeof(err)),"prefill");
    q36_session_snapshot snap={0};
    check(!q36_session_save_snapshot(s,&snap,err,sizeof(err)),"snapshot");
    int id=q36_session_argmax(s);
    check(!q36_session_eval(s,id,err,sizeof(err)),"reference token");
    size_t bytes=Q36_N_VOCAB*sizeof(float);
    float *ref=xmalloc(bytes);
    check(q36_session_ensure_logits_host(s),"host logits");
    memcpy(ref,s->logits,bytes);
    check(!q36_session_load_snapshot(s,&snap,err,sizeof(err)),"restore");
    unsigned old=q36_autotomy_capacity(s);
    check(old<8192 && q36_session_reserve_kv(s,old+1,t.len) && q36_engine_has_mtp(e),"lazy growth");
    /* Reusable buffers from KV growth can cover the simulated shortfall. */
    check(q36_gpu_synchronize(),"synchronize growth");
    q36_gpu_release_pools();
    uint64_t room=q36_gpu_autotomy_available();
    check(q36_autotomy_room(e,room+(32ull<<20)) && !q36_engine_has_mtp(e),"release MTP");
    if (q36_autotomy_experts(e) || e->nc) check(q36_autotomy_trim(e,1)>0,"release experts");
    check(!q36_session_eval(s,id,err,sizeof(err)) && q36_session_ensure_logits_host(s) && !memcmp(ref,s->logits,bytes),"live transition");
    if (q36_autotomy_experts(e) || e->nc) check(q36_autotomy_trim(e,1)>0,"shrink again");
    check(!q36_session_load_snapshot(s,&snap,err,sizeof(err)),"restore after release");
    check(!q36_session_eval(s,id,err,sizeof(err)) && q36_session_ensure_logits_host(s) && !memcmp(ref,s->logits,bytes),"restored logits");
    free(ref);
    q36_session_snapshot_free(&snap);
    q36_tokens_free(&t);
    q36_session_free(s);
    q36_engine_close(e);
}

int main(int argc,char **argv) {
    if (argc==1) test_slots();
    else if (!strcmp(argv[1],"--policy")) {
        test_growth();
        test_dense();
    }
    else test_model(argv[1],argc>2 ? argv[2] : argv[1]);
    puts("autotomy ok");
    return 0;
}
