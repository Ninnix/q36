/* Compare the complete target distribution after every commit, including
 * partial blocks and rejections on both sides of the sliding window. */
#include "../q36_gpu.h"
#define Q36_DFLASH_CALIBRATE
static bool df_measure(q36_gpu_tensor *mid,unsigned n,unsigned layer);
#include "../q36.c"

static const struct {
    const char *name, *prompt;
    int length;
} prompts[]={
    {"story",NULL,128},
    {"prose","Describe how a lighthouse keeper on the west coast of Ireland would spend a foggy winter morning. Write two paragraphs in plain English, using concrete sensory details.",0},
    {"code","Write a Python function called merge_sorted(a, b) that merges two sorted lists in linear time. Include a docstring and tests for duplicates and empty inputs.",0},
    {"reasoning","A tank has two taps. A fills it in 12 minutes and B in 18. A leak empties it in 36 minutes. Starting empty, how long will it take to fill with both taps open? Show your calculations.",0},
    {"story2k",NULL,2048},
    {"story4k",NULL,4096}
};

static char error[512];
static bool sampled;

static void check(bool ok,const char *what) {
    if (!ok) {
        fprintf(stderr,"%s failed %s\n",what,error);
        exit(1);
    }
}

static void run(q36_engine *e,const q36_tokens *prompt,const char *name,int steps,
                int width,int *ids,float *ref) {
    q36_session *s=NULL;
    e->mtp_draft_tokens=width;
    check(!q36_session_create(&s,e,8192),"session");
    check((((muse_gpu *)s->runtime)->draft!=NULL)==(width>1),"draft allocation");
    int eos=q36_token_eos(e),calls=0;
    uint64_t rng=42;
    uint64_t proposed=q36_mtp_stat_drafted,got=q36_mtp_stat_accepted;
    double start=q36_now_sec(),decode=0;
    check(!q36_session_sync(s,prompt,error,sizeof(error)),"prefill");
    double pp=q36_now_sec()-start;
    for (int i=0;;) {
        size_t bytes=MUSE_VOCAB*sizeof(float);
        float *row=ref+(sampled ? 0 : (size_t)i*MUSE_VOCAB);
        check(s->logits_host_valid,"target logits");
        /* Sampling consumes random draws only at block boundaries. After
         * prefill the two runs can legitimately have different histories. */
        if (!sampled || !i) {
            if (width==1) memcpy(row,s->logits,bytes);
            else if (memcmp(row,s->logits,bytes)) {
                fprintf(stderr,"%s width %d step %d changed target logits\n",name ? name : "warmup",width,i);
                exit(1);
            }
        }
        if (i==steps) break;
        start=q36_now_sec();
        int token=sampled ? q36_session_sample_excluding(s,eos,0.7f,64,0.95f,0,&rng) :
                            q36_session_argmax_excluding(s,eos);
        int out[DF_MAX]={token};
        int n=width==1 ? 1-q36_session_eval(s,token,error,sizeof(error)) :
            q36_session_eval_speculative_argmax_excluding(s,token,steps-i,eos,out,DF_MAX,error,sizeof(error));
        decode+=q36_now_sec()-start;
        check(n>0 && n<=width && i+n<=steps && q36_session_pos(s)==prompt->len+i+n,"commit");
        calls++;
        for (int j=0;j<n;j++,i++) {
            if (width==1) ids[i]=out[j];
            if (!sampled) check(ids[i]==out[j],"token parity");
        }
    }
    got=q36_mtp_stat_accepted-got;
    proposed=q36_mtp_stat_drafted-proposed;
    if (width>1) check(got+calls==(unsigned)steps && proposed>=got,"acceptance");
    if (name) printf("%s,%d,%d,%d,%d,%" PRIu64 ",%" PRIu64 ",%.3f,%.3f\n",
                     name,prompt->len,width,steps,calls,proposed,got,prompt->len/pp,steps/decode);
    q36_session_free(s);
}

static double *energy;

static bool df_measure(q36_gpu_tensor *mid,unsigned n,unsigned layer) {
    if (!energy) return true;
    const float *x=q36_gpu_tensor_contents(mid);
    if (!x) return false;
    for (unsigned j=0;j<n*MUSE_F;j++)
        energy[layer*MUSE_F+j%MUSE_F]+=(double)x[j]*x[j];
    return true;
}

static void calibrate(q36_engine *e,const char *path) {
    static const char *text[]={
        "Write a dialogue in a busy train station about a lost suitcase. Make it funny.",
        "Give a clear explanation of why the sky is blue for a young student.",
        "Implement a C queue using a circular buffer. Handle both overflow and underflow.",
        "Three consecutive even integers sum to 72. Show how to find all three.",
        "Scrivi un breve articolo sulla cucina siciliana con esempi di ricette.",
        "Produce a JSON array describing four planets with a name, diameter, and number of moons."
    };
    q36_session *s=NULL;
    check(e->dflash->layer[0][DF_DOWN]->dim[0]==MUSE_F,"full-width head");
    check(!q36_session_create(&s,e,2048),"session");
    energy=xcalloc(DF_L*MUSE_F,sizeof(double));
    int eos=q36_token_eos(e);
    for (unsigned a=0;a<sizeof(text)/sizeof(*text);a++) {
        q36_tokens t={0};
        q36_encode_chat_prompt(e,NULL,text[a],Q36_THINK_NONE,&t);
        q36_session_invalidate(s);
        check(!q36_session_sync(s,&t,error,sizeof(error)),"calibration prompt");
        /* Calibrate with the same mask positions after hits and misses. */
        for (int i=0;i<96;) {
            ((muse_gpu *)s->runtime)->draft->depth=0;
            int out[DF_MAX],first=q36_session_argmax_excluding(s,eos);
            int k=q36_session_eval_speculative_argmax_excluding(s,first,96-i,eos,out,DF_MAX,error,sizeof(error));
            check(k>0,"calibration step");
            i+=k;
        }
        q36_tokens_free(&t);
    }
    FILE *f=fopen(path,"wbx");
    check(f && fwrite(energy,sizeof(double),DF_L*MUSE_F,f)==DF_L*MUSE_F && !fclose(f),"write energy");
    free(energy);
    q36_session_free(s);
}

int main(int argc,char **argv) {
    sampled=argc==6 && !strcmp(argv[5],"--sample");
    if (sampled) argc--;
    bool collect=!sampled && argc==5 && !strcmp(argv[3],"--calibrate");
    if (!collect && (argc<4 || argc>5 || atoi(argv[3])<2 || atoi(argv[3])>4 ||
        (argc==5 && (atoi(argv[4])<9 || atoi(argv[4])>256)))) {
        fprintf(stderr,"usage: %s TARGET HEAD WIDTH [TOKENS [--sample]] | TARGET HEAD --calibrate FILE\n",argv[0]);
        return 2;
    }
    int width=collect ? 4 : atoi(argv[3]),steps=!collect && argc==5 ? atoi(argv[4]) : 32;
    setenv("Q36_MTP_STATS","1",1);
    setbuf(stdout,NULL);
    q36_engine_options opt={
        .model_path=argv[1],.backend=Q36_BACKEND_VULKAN,.n_threads=16,
        .context_size=collect ? 2048 : 8192,.prefill_chunk=256,.mtp_path=argv[2],.mtp_draft_tokens=width,
        .cache_type_k=Q36_KV_CACHE_Q8_0,.cache_type_v=Q36_KV_CACHE_Q4_0
    };
    if (!collect && getenv("Q36_TEST_STEERING_FILE")) {
        opt.directional_steering_file=getenv("Q36_TEST_STEERING_FILE");
        opt.directional_steering_ffn=1;
    }
    q36_engine *e=NULL;
    check(!q36_engine_open(&e,&opt) && e->dflash,"open");
    if (collect) {
        calibrate(e,argv[4]);
        q36_engine_close(e);
        return 0;
    }
    static char story[1<<20];
    FILE *f=fopen("tests/long_context_story_prompt.txt","rb");
    check(f && fread(story,1,sizeof(story),f)>0 && feof(f),"story");
    fclose(f);
    float *ref=xmalloc(sizeof(float)*MUSE_VOCAB*(sampled ? 1 : steps+1));
    int ids[256];
    puts("prompt,ctx,width,gen,calls,proposed,accepted,prefill,decode");
    int cases=sampled ? 4 : (int)(sizeof(prompts)/sizeof(*prompts));
    for (int test=-1;test<cases;test++) {
        int i=test<0 ? 0 : test;
        q36_tokens t={0};
        if (prompts[i].prompt) q36_encode_chat_prompt(e,NULL,prompts[i].prompt,Q36_THINK_NONE,&t);
        else {
            q36_tokenize_text(e,story,&t);
            check(t.len>=prompts[i].length,"story length");
            t.len=prompts[i].length;
        }
        int n=test<0 ? 9 : steps;
        const char *name=test<0 ? NULL : prompts[i].name;
        run(e,&t,name,n,1,ids,ref);
        run(e,&t,name,n,width,ids,ref);
        q36_tokens_free(&t);
    }
    check(q36_mtp_stat_drafted>0 && q36_mtp_stat_accepted<q36_mtp_stat_drafted,"rejection coverage");
    free(ref);
    q36_engine_close(e);
    return 0;
}
