/* Compare looped Qwen4 sessions with fresh ones, batched prefill with single
 * steps, and MTP blocks with serial decoding. */
#include "../q36_gpu.h"
#include "../q36.c"

static char error[512];

static void check(bool ok,const char *what) {
    if (!ok) { fprintf(stderr,"FAIL %s: %s\n",what,error); exit(1); }
}

static int plain_sync(void *s,const q36_tokens *p,char *err,size_t n) { return q36_session_sync(s,p,err,n); }

static float *keep(q36_session *s) {
    float *v=xmalloc(Q36_N_VOCAB*sizeof(float));
    memcpy(v,q36_session_logits(s,NULL),Q36_N_VOCAB*sizeof(float));
    return v;
}

static float compare(q36_session *s,const float *want,const char *what) {
    const float *got=q36_session_logits(s,NULL);
    float max=0; int a=0,b=0;
    for (int i=0;i<(int)Q36_N_VOCAB;i++) {
        max=fmaxf(max,fabsf(got[i]-want[i]));
        if (got[i]>got[a]) a=i;
        if (want[i]>want[b]) b=i;
    }
    fprintf(stderr,"  %s: max_abs %.6g\n",what,max);
    check(a==b,what);
    return max;
}

int main(int argc,char **argv) {
    if (argc<3) { fprintf(stderr,"usage: %s MODEL LOOP [LORA]\n",argv[0]); return 2; }
    q36_engine_options opt={.model_path=argv[1],.loop_path=argv[2],.lora_path=argc>3 ? argv[3] : NULL,.lora_scale=1,
        .backend=Q36_BACKEND_VULKAN,.mtp_draft_tokens=8,.context_size=8192,.session_count=2};
    opt.mtp_path=argv[1];
    q36_engine *e; q36_session *s,*other;
    check(!q36_engine_open(&e,&opt),"open");
    check(!q36_session_create(&s,e,8192) && !q36_session_create(&other,e,8192),"sessions");
    q36_tokens prompt={0},longer={0};
    q36_tokenize_rendered_chat(e,"<|im_start|>user\nFix this Python function so that it merges two sorted lists:\n"
        "def merge(a,b):\n    out=[]\n    while a or b:\n        out.append(a.pop(0) if a[0]<b[0] else b.pop(0))\n    return out"
        "<|im_end|>\n<|im_start|>assistant\n<think>\n",&prompt);
    /* Long enough for sparse attention and several prefill batches. */
    while (longer.len<2600) for (int i=0;i<prompt.len;i++) q36_tokens_push(&longer,prompt.v[i]);
    float *plain=NULL;
    for (int round=0;round<4;round++) {
        static const int order[]={1,3,2,1};
        int passes=order[round];
        fprintf(stderr,"%d pass%s, extra memory %.0f MiB\n",passes,passes>1 ? "es" : "",q36_session_loop_bytes(s,passes)/1048576.);
        check(!q36_session_set_loop(s,passes,error,sizeof(error)) && q36_session_loop(s)==passes,"set passes");
        check(!q36_session_sync(s,&prompt,error,sizeof(error)),"prefill");
        if (!round) plain=keep(s);
        else if (passes==1) check(!compare(s,plain,"back to one pass"),"one pass is unchanged");
        q36_session_preserve_prompt(s);
        float *start=keep(s);

        enum { N=96 };
        int serial[N];
        double t=q36_now_sec();
        for (int i=0;i<N;i++) {
            serial[i]=q36_session_argmax(s);
            check(!q36_session_eval(s,serial[i],error,sizeof(error)),"decode");
        }
        fprintf(stderr,"  serial decode %.1f t/s\n",N/(q36_now_sec()-t));
        float *end=keep(s);
        q36_tokens all={0};
        q36_tokens_copy(&all,&prompt);
        for (int i=0;i<N;i++) q36_tokens_push(&all,serial[i]);
        q36_session_invalidate(s);
        check(!q36_session_sync(s,&all,error,sizeof(error)),"batched prefill");
        compare(s,end,"batched prefill against serial decode");

        /* A different session with another pass count must not disturb this one. */
        check(!q36_session_set_loop(other,passes==1 ? 3 : 1,error,sizeof(error)) &&
              !q36_session_sync(other,&prompt,error,sizeof(error)),"second session");
        if (passes!=1) compare(other,plain,"plain session beside a looped one");
        q36_session_invalidate(s);
        check(!q36_session_sync(s,&prompt,error,sizeof(error)),"prefill again");
        check(!compare(s,start,"repeated prefill"),"repeatable");
        q36_session_preserve_prompt(s);
        int n=0,blocks=0;
        t=q36_now_sec();
        while (n<N) {
            int got[16];
            int k=q36_session_eval_speculative_argmax(s,q36_session_argmax(s),N-n,-1,got,16,error,sizeof(error));
            check(k>0,"MTP block");
            for (int i=0;i<k && n<N;i++) check(got[i]==serial[n++],"MTP follows serial decoding");
            blocks++;
            check(!q36_sessions_eval_batch(&(q36_decode_item){other,q36_session_argmax(other)},1,error,sizeof(error)),"interleaved decode");
        }
        fprintf(stderr,"  MTP %.2f tokens per block, identical text\n",(double)N/blocks);
        compare(s,end,"after MTP");

        float score;
        q36_session_invalidate(s);
        check(!q36_session_sync(s,&prompt,error,sizeof(error)),"prefill for the question");
        check(!q36_session_assess_loop(s,&(q36_loop_host){.sync=plain_sync,.ud=s},NULL,&prompt,&score,error,sizeof(error)),"assess in place");
        check(!compare(s,start,"after the question"),"assessment restores the session");
        check(!q36_session_eval(s,serial[0],error,sizeof(error)) && q36_session_argmax(s)==serial[1],"decode after assessment");
        q36_session_invalidate(s);
        t=q36_now_sec();
        check(!q36_session_sync(s,&longer,error,sizeof(error)),"long prefill");
        fprintf(stderr,"  long prefill %.0f t/s\n",longer.len/(q36_now_sec()-t));
        float *big=keep(s);
        q36_session_invalidate(s);
        q36_tokens part=longer; part.len=longer.len-40;
        check(!q36_session_sync(s,&part,error,sizeof(error)),"long prefix");
        for (int i=part.len;i<longer.len;i++) check(!q36_session_eval(s,longer.v[i],error,sizeof(error)),"long decode");
        compare(s,big,"sparse attention, batched against serial");
        q36_tokens_free(&all);
        free(start); free(end); free(big);
    }
    free(plain);
    q36_tokens_free(&prompt); q36_tokens_free(&longer);
    q36_session_free(other); q36_session_free(s); q36_engine_close(e);
    puts("Looped sessions: OK");
    return 0;
}
