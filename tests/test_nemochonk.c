#include "../q36.c"

static void check(bool ok,const char *what) {
    if (!ok) {
        fprintf(stderr,"FAIL: %s\n",what);
        exit(1);
    }
}

static void test_image(void) {
    char err[128];
    q36_image_patches p;
    uint8_t rgb[]={255,0,128};
    q36_image image={.width=1,.height=1,.rgb=rgb};
    check(q36_image_preprocess_nemochonk(&p,&image,err,sizeof(err)),"single pixel");
    check(p.grid_width==2 && p.grid_height==2 && p.image_token_count==1,"minimum grid");
    for (unsigned i=0;i<4;i++) {
        const float *row=p.patches+588*i;
        check(fabsf(row[0]-(1-0.48145466f)/0.26862954f)<1e-5f &&
              fabsf(row[196]+0.45782750f/0.26130258f)<1e-5f &&
              fabsf(row[587]-(128/255.f-0.40821073f)/0.27577711f)<1e-5f,"RGB patch layout");
    }
    q36_image_patches_free(&p);
    uint8_t bars[]={0,255,0, 0,0,255, 255,0,0};
    image=(q36_image){.width=3,.height=1,.rgb=bars};
    check(q36_image_preprocess_nemochonk(&p,&image,err,sizeof(err)),"area enlargement");
    check(fabsf(p.patches[392+9]-(2.0f/3-0.40821073f)/0.27577711f)<1e-5f,"area partial pixel");
    q36_image_patches_free(&p);
    image=(q36_image){.width=2048,.height=1118,.rgb=xcalloc(2048*1118,3)};
    check(q36_image_preprocess_nemochonk(&p,&image,err,sizeof(err)) &&
          p.content_width==1540 && p.content_height==868 && p.image_token_count==1705,
          "round before merging patches");
    q36_image_free(&image);
    q36_image_patches_free(&p);
    check(q36_image_decode_file(&image,"tests/vision-fixtures/spatial.png",err,sizeof(err)),"fixture");
    check(q36_image_preprocess_nemochonk(&p,&image,err,sizeof(err)),"resize");
    check(p.grid_width==72 && p.grid_height==58 && p.image_token_count==1044,"merged grid");
    q36_image_patches_free(&p);
    q36_image_free(&image);

    q36_engine *e=xcalloc(1,sizeof(*e));
    e->nc=xcalloc(1,sizeof(*e->nc));
    e->vocab.image_pad_id=10;
    e->vocab.vision_start_id=12;
    e->vocab.vision_end_id=13;
    q36_tokens t={0};
    q36_tokens_push(&t,3);
    q36_vision_span span={0};
    q36_vision_embedding img={.data=xcalloc(6*NC_D,sizeof(float)),.token_count=6,
                              .grid_width=3,.grid_height=2};
    img.data[2*NC_D]=17;
    check(q36_prompt_append_vision(e,&t,&span,&img,err,sizeof(err)) && !img.data,"take image");
    int expected[]={3,10,10,12,10,10,13};
    check(span.token_start==1 && t.len==7 && !memcmp(t.v,expected,sizeof(expected)),"row delimiters");
#ifndef Q36_NO_GPU
    q36_session s={.engine=e,.vision_spans=&span,.vision_count=1};
    float x[NC_D];
    check(nc_embed(&s,12,3,x) && x[0]==17,"learned break embedding");
#endif
    q36_vision_embedding_free(&span.embedding);
    q36_tokens_free(&t);
    free(e->nc);
    free(e);
}

static void test_route(void) {
    float z[NC_E]={0},bias[NC_E]={0},w[NC_USED];
    uint32_t ids[NC_USED];
    z[511]=-logf(3);
    bias[511]=1;
    nc_route(z,bias,ids,w);
    check(ids[0]==511 && ids[1]==0 && ids[9]==8,"score bias and stable ties");
    check(fabsf(w[0]-NC_SCALE/19)<1e-6f && fabsf(w[1]-2*w[0])<1e-6f,"unbiased weights");
    for (int i=0;i<NC_E;i++) z[i]=-1000;
    nc_route(z,bias,ids,w);
    for (int i=0;i<NC_USED;i++) check(w[i]==0,"empty route");
}

static void test_delta(void) {
    float state[NC_V][NC_K]={{0}},q[NC_K]={1},k[3*NC_G*NC_K]={0};
    float beta[3*NC_G]={0},v[3*NC_INNER]={0},out[NC_V];
    state[0][0]=8;
    for (int i=0;i<3;i++) {
        k[i*NC_G*NC_K]=1;
        v[i*NC_INNER]=i+1;
        beta[i*NC_G]=0.5f;
    }
    nc_delta(state,q,k,v,beta,0.5f,out);
    check(state[0][0]==2.625f && out[0]==2.625f*(1/sqrtf(NC_K)),"one decay, three updates, one read");
}

static void test_index(void) {
    unsigned n=4099;
    uint16_t *idx=xcalloc(n*NC_ID,sizeof(*idx));
    int32_t ids[NC_TOP];
    float q[NC_IH*NC_ID]={1},w[NC_IH]={1,-2};
    q[NC_ID+1]=1;
    for (unsigned i=0;i<n;i++) idx[i*NC_ID]=q36_f32_to_f16(i/4+1);
    idx[0]=q36_f32_to_f16(2000);
    idx[NC_ID+1]=q36_f32_to_f16(100);
    for (unsigned count=NC_TOP-1;count<=NC_TOP+1;count++) {
        nc_select(idx,count,q,w,ids);
        check(ids[0]==0 && ids[1]==(count>NC_TOP ? 2 : 1),"sparse threshold");
        check(ids[(count<NC_TOP ? count : NC_TOP)-1]==(int)count-1,"current key");
    }
    nc_select(idx,n,q,w,ids);
    check(ids[0]==0 && ids[NC_TOP-1]==(int)n-1,"old and new keys");
    for (int i=1;i<NC_TOP;i++) check(ids[i]==i+2051,"causal gather order");
    free(idx);
}

#ifndef Q36_NO_GPU
static void test_route_order(void) {
    const unsigned sizes[]={1,2,3,4,5,6,7,23,64,NC_MAX_BATCH};
    nc_row *r=xcalloc(NC_MAX_BATCH,sizeof(*r));
    uint32_t *order=xmalloc(NC_MAX_BATCH*NC_USED*sizeof(*order));
    for (unsigned i=0;i<sizeof(sizes)/sizeof(*sizes);i++) {
        nc_plan d={.n=sizes[i]};
        unsigned count=d.n*NC_USED,bins[NC_GROUP+1]={0};
        unsigned step=d.n<=NC_GROUP+1 ? 0 : 3;
        bool seen[NC_MAX_BATCH*NC_USED]={0};
        for (unsigned k=0;k<count;k++) {
            unsigned id=(k/NC_USED*step+k%NC_USED)%NC_E;
            order[k]=(id<<16)|k;
        }
        check(nc_order_routes(&d,r,order,bins),"bucket compact routes");
        if (d.n<=NC_GROUP) check(bins[d.n]==count,"one group per expert");
        unsigned first=0;
        for (unsigned group=1;group<=NC_GROUP;group++) {
            check(bins[group]%group==0 && first+bins[group]<=count,"route group boundaries");
            for (unsigned j=0;j<bins[group];j++) {
                unsigned id=order[first+j]>>16,k=order[first+j]&65535;
                check(k<count && !seen[k] && id==(k/NC_USED*step+k%NC_USED)%NC_E,"route permutation");
                check(id==order[first+j-j%group]>>16,"shared expert in group");
                seen[k]=true;
            }
            first+=bins[group];
        }
        check(first==count,"all routes scheduled");
    }
    free(order);
    free(r);
}

static void test_pools(void) {
    nc_cache *p=xcalloc(1,sizeof(*p));
    unsigned slots[NC_L]={0};
    p->pool[3].stride=8;
    p->pool[12].stride=6;
    p->pool[13].stride=6;
    for (unsigned cap=30;cap<=900;cap+=13) {
        for (unsigned budget=200;budget<=6000;budget+=101) {
            nc_pool_sizes(p,3,20,cap,budget,slots);
            unsigned a=slots[3],b=slots[12],c=slots[13];
            check(a+b+c<=cap && 8*a+6*(b+c)<=budget,"pool count and byte limits");
            check(a>=NC_USED && b>=NC_USED && c>=NC_USED,"one route per pool");
        }
    }
    nc_pool_sizes(p,3,20,600,4000,slots);
    check(slots[3]>slots[12] && slots[12]==slots[13],"larger early pool");
    free(p);

    unsigned char data[(NC_BANK+2)*4];
    nc_slot rows[NC_BANK+2]={0},temp[4];
    nc_pool q={.slot=rows,.size=NC_BANK+2,.stride=4};
    for (unsigned i=0;i<q.size;i++)
        rows[i]=(nc_slot){.key=i<NC_BANK-2,.ptr=data+i*4,.offset=i%NC_BANK*4};
    check(nc_borrow(&q,temp,4,5)==2 && temp[0].offset==(NC_BANK-2)*4 &&
          temp[1].offset==0 && temp[1].ptr==data+NC_BANK*4 && !temp[0].age,
          "borrow across strides without crossing allocations");
    rows[NC_BANK].key=1;
    check(nc_borrow(&q,temp,4,5)==1,"borrow preserves resident slots");
}

static void test_eviction(void) {
    nc_cache *p=xcalloc(1,sizeof(*p));
    nc_slot slot[]={{.key=1,.age=1},{.key=2,.age=2},{.key=3,.age=3}};
    nc_pool b={.slot=slot,.size=3};
    p->tick=3;
    p->used=3;
    for (int i=0;i<3;i++) p->map[i+1]=slot+i;
    p->freq[1]=10;
    p->freq[2]=1;
    unsigned miss[]={0,2,1,3};
    nc_cold_first(miss,4,p->freq+1);
    check(miss[0]==2 && miss[1]==3 && miss[2]==1 && miss[3]==0,"cold misses first, stable ties");
    check(nc_victim(p,&b,&p->spare)==slot+1 && !p->map[2],"evict colder expert");
    check(nc_victim(p,&b,&p->spare)==slot && !p->map[1],"pin pending reads");
    check(!nc_victim(p,&b,&p->spare) && p->map[3]==slot+2 && p->used==1,"pin route hits");
    p->spare.slot=xcalloc(1,sizeof(nc_slot));
    p->spare.size=1;
    p->size=2;
    p->tick++;
    nc_pool full={.slot=slot+2,.size=1};
    nc_slot *extra=nc_victim(p,&full,&p->spare);
    check(extra==p->spare.slot && p->map[3]==slot+2,"use spare before eviction");
    extra->key=4;
    p->map[4]=extra;
    p->used++;
    nc_release_spare(p);
    check(!p->map[4] && p->used==1 && p->size==1 && p->map[3]==slot+2,"return prefill arena");
    const struct { bool borrow; unsigned repeats,period; } cases[]={
        {true,768,8}, {true,767,32}, {false,768,16}
    };
    for (unsigned j=0;j<sizeof(cases)/sizeof(*cases);j++) {
        nc_age(p,2048,cases[j].borrow);
        check(!p->samples && !p->repeats && !p->steps,"new prompt resets route history");
        p->samples=256;
        p->repeats=cases[j].repeats;
        p->freq[3]=11;
        for (unsigned i=0;i<cases[j].period;i++) nc_age(p,1,cases[j].borrow);
        check(p->freq[3]==11,"retain prompt frequencies");
        nc_age(p,1,cases[j].borrow);
        check(p->freq[3]==5 && p->steps==1,"age frequencies at the route-dependent interval");
    }
    free(p);
}

static void test_gpu_route(void) {
    if (!q36_gpu_nc_grouped()) return;
    enum { ROWS=1024 };
    float *x=xmalloc(ROWS*NC_E*sizeof(float)),bias[NC_E];
    q36_gpu_tensor *logits=q36_gpu_tensor_alloc(ROWS*sizeof(bias));
    q36_gpu_tensor *order=q36_gpu_tensor_alloc(ROWS*NC_USED*sizeof(uint32_t));
    q36_gpu_tensor *offset=q36_gpu_tensor_alloc(sizeof(bias));
    for (unsigned i=0;i<NC_E;i++) bias[i]=(int)(i%17)*0.000125f;
    for (unsigned r=0;r<ROWS;r++) for (unsigned i=0;i<NC_E;i++) {
        /* Include ties across subgroups, underflow and nearly equal logits. */
        float z=sinf((r*NC_E+i)*0.379f);
        x[r*NC_E+i]=r==0 ? 0 : r==1 ? -200 : z*(r%2 ? 0.0001f : 7);
    }
    check(q36_gpu_tensor_write(logits,0,x,ROWS*sizeof(bias)) &&
          q36_gpu_tensor_write(offset,0,bias,sizeof(bias)) &&
          q36_gpu_nc_op(NC_ROUTE,ROWS,1,0,NC_SCALE,logits,order,offset,NULL,NULL),
          "resident router");
    const uint32_t *items=q36_gpu_tensor_contents(order);
    const float *weights=q36_gpu_tensor_contents(logits);
    check(items && weights,"resident route buffers");
    for (unsigned r=0;r<ROWS;r++) {
        uint32_t ids[NC_USED];
        float w[NC_USED];
        nc_route(x+r*NC_E,bias,ids,w);
        for (unsigned i=0;i<NC_USED;i++)
            check(items[r*NC_USED+i]==((ids[i]<<16)|(r*NC_USED+i)),"resident route rank");
        check(!memcmp(w,weights+r*NC_E,sizeof(w)),"resident route weights");
    }
    q36_gpu_tensor_free(logits);
    q36_gpu_tensor_free(order);
    q36_gpu_tensor_free(offset);
    free(x);
}

static void test_residual(void) {
    enum { N=256 };
    float x[3*N],y[N],z[N],mix[9],write[3],a[3*N],b[N];
    for (unsigned i=0;i<3*N;i++) x[i]=sinf(i*0.082f);
    for (unsigned i=0;i<N;i++) y[i]=cosf(i*0.017f),z[i]=sinf(i*0.347f);
    for (unsigned i=0;i<9;i++) mix[i]=cosf(i*0.37f);
    for (unsigned i=0;i<3;i++) write[i]=sinf(i*0.21f+1);
    q36_gpu_tensor *s=q36_gpu_tensor_alloc(sizeof(x)),*v=q36_gpu_tensor_alloc(sizeof(y));
    q36_gpu_tensor *m=q36_gpu_tensor_alloc(sizeof(mix)),*w=q36_gpu_tensor_alloc(sizeof(write));
    q36_gpu_tensor *f=q36_gpu_tensor_alloc(sizeof(z));
    check(q36_gpu_tensor_write(m,0,mix,sizeof(mix)) && q36_gpu_tensor_write(w,0,write,sizeof(write)) &&
          q36_gpu_tensor_write(f,0,z,sizeof(z)),"residual weights");
    for (int add=0;add<2;add++) {
        check(q36_gpu_tensor_write(s,0,x,sizeof(x)) && q36_gpu_tensor_write(v,0,y,sizeof(y)) &&
              (!add || q36_gpu_nc_op(NC_ADD,N/128,1,1,1,v,f,NULL,NULL,NULL)) &&
              q36_gpu_nc_op(NC_WRITE,N/128,1,0,0,s,v,m,w,NULL) &&
              (add || q36_gpu_nc_op(NC_READ,N/128,1,0,0,v,s,f,NULL,NULL)) &&
              q36_gpu_tensor_read(s,0,a,sizeof(a)) && q36_gpu_tensor_read(v,0,b,sizeof(b)),
              "separate residual operations");
        check(q36_gpu_tensor_write(s,0,x,sizeof(x)) && q36_gpu_tensor_write(v,0,y,sizeof(y)) &&
              q36_gpu_nc_op(add ? NC_ADD_WRITE : NC_WRITE_READ,N/128,1,0,0,s,v,m,w,f) &&
              !memcmp(q36_gpu_tensor_contents(s),a,sizeof(a)) &&
              !memcmp(q36_gpu_tensor_contents(v),b,sizeof(b)),"fused residual parity");
    }
    q36_gpu_tensor_free(s);
    q36_gpu_tensor_free(v);
    q36_gpu_tensor_free(m);
    q36_gpu_tensor_free(w);
    q36_gpu_tensor_free(f);
}

static void test_read_pair(void) {
    static float w[2][NC_D];
    float x[3*NC_D],r[2][3]={{.8f,-.2f,.15f},{-.3f,.9f,.4f}};
    q36_gpu_tensor *streams=q36_gpu_tensor_alloc(sizeof(x)),*read[2],*norm[2],*out[2];
    for (unsigned i=0;i<3*NC_D;i++) x[i]=sinf(i*.082f);
    check(q36_gpu_tensor_write(streams,0,x,sizeof(x)) && q36_gpu_set_model_map(w,sizeof(w)),
          "paired residual inputs");
    for (unsigned j=0;j<2;j++) {
        for (unsigned i=0;i<NC_D;i++) w[j][i]=cosf(i*.17f+j);
        read[j]=q36_gpu_tensor_alloc(sizeof(r[j]));
        norm[j]=q36_gpu_tensor_alloc(sizeof(w[j]));
        out[j]=q36_gpu_tensor_alloc(sizeof(w[j]));
        check(q36_gpu_tensor_write(read[j],0,r[j],sizeof(r[j])) &&
              q36_gpu_tensor_write(norm[j],0,w[j],sizeof(w[j])),"paired residual weights");
    }
    check(q36_gpu_nc_read_pair(out[0],out[1],streams,read[0],read[1],norm[0],norm[1],NC_EPS),
          "paired residual read");
    q36_gpu_tensor *ref=q36_gpu_tensor_alloc(sizeof(w[0]));
    for (unsigned j=0;j<2;j++) {
        check(q36_gpu_nc_op(NC_READ,NC_D/128,1,0,0,ref,streams,read[j],NULL,NULL) &&
              q36_gpu_rms_norm_weight_rows_tensor(ref,ref,w,sizeof(w),j*sizeof(w[0]),NC_D,1,NC_EPS) &&
              !memcmp(q36_gpu_tensor_contents(ref),q36_gpu_tensor_contents(out[j]),sizeof(w[j])),
              "paired vs separate normalized residual reads");
        q36_gpu_tensor_free(read[j]);
        q36_gpu_tensor_free(norm[j]);
        q36_gpu_tensor_free(out[j]);
    }
    q36_gpu_tensor_free(ref);
    q36_gpu_tensor_free(streams);
}

static void test_sparse_tile(q36_gpu_tensor *kv,q36_gpu_tensor *x,q36_gpu_tensor *w,
                             q36_gpu_tensor *rank,q36_gpu_tensor *ids,
                             q36_gpu_tensor *scores,q36_gpu_tensor *y) {
    /* Each new key outranks the prefix for positive queries. Negative
     * weights reverse that choice. Exercise a partial second dispatch. */
    const unsigned start=4091;
    unsigned char *p=q36_gpu_tensor_contents(kv);
    float *q=q36_gpu_tensor_contents(x),*weights=q36_gpu_tensor_contents(w);
    check(p && q && weights,"tile inputs");
    for (unsigned i=0;i<start+NC_TILE;i++,p+=NC_FP8_ROW) {
        memset(p,0,NC_FP8_ROW);
        p[512]=p[256]=i<start ? 56 : 64;
        ((float *)(p+640))[4]=((float *)(p+640))[2]=1;
    }
    /* Pairing must leave every causal score bit-identical, including
     * the final key of each row and batches with a nonzero offset. */
    for (unsigned i=0;i<NC_TILE*NC_IH*NC_ID;i++) q[i]=sinf(i*0.37f);
    for (unsigned i=0;i<NC_TILE*NC_IH;i++) weights[i]=cosf(i*0.17f);
    unsigned stride=start+NC_TILE;
    float *tile=xmalloc(NC_TILE*stride*sizeof(float));
    for (unsigned offset=0;offset<NC_TILE;offset+=2) {
        unsigned rows=NC_TILE-offset;
        check(q36_gpu_nc_op(NC_INDEX,stride,rows,start+offset+1,offset,rank,x,kv,w,NULL) &&
              q36_gpu_tensor_read(rank,0,tile,rows*stride*4),"multi-query index");
        for (unsigned i=0;i<rows;i++) {
            unsigned len=start+offset+1+i;
            check(q36_gpu_nc_op(NC_INDEX,len,1,len,i+offset,rank,x,kv,w,NULL) &&
                  !memcmp(q36_gpu_tensor_contents(rank),tile+i*stride,len*4),"tiled vs scalar index");
        }
    }
    free(tile);
    memset(q,0,NC_TILE*NC_IH*NC_ID*4);
    memset(weights,0,NC_TILE*NC_IH*4);
    for (unsigned i=0;i<NC_TILE;i++) {
        q[i*NC_IH*NC_ID+i%NC_IH*NC_ID]=1;
        weights[i*NC_IH+i%NC_IH]=i%2 ? -1 : 1;
    }
    for (unsigned i=0;i<NC_TILE;i+=5) {
        unsigned rows=i ? NC_TILE-i : 5;
        check(q36_gpu_nc_op(NC_INDEX,start+i+rows,rows,start+i+1,i,rank,x,kv,w,NULL) &&
              q36_gpu_nc_op(NC_SELECT,rows,1,start+i+1,i,ids,rank,NULL,NULL,NULL),"tile index");
    }
    unsigned *sel=q36_gpu_tensor_contents(ids);
    check(sel && q36_gpu_tensor_zero(x) &&
          q36_gpu_nc_op(NC_SCORE,NC_TOP,NC_H*NC_TILE,start+1,0,scores,x,kv,ids,NULL) &&
          q36_gpu_nc_op(NC_SOFTMAX,NC_H,NC_TILE,start+1,0,scores,NULL,NULL,NULL,NULL) &&
          q36_gpu_nc_op(NC_VALUE,NC_Q/128,NC_TILE,start+1,0,y,scores,kv,ids,NULL),"tile gather");
    const float *out=q36_gpu_tensor_contents(y);
    for (unsigned i=0;i<NC_TILE;i++) {
        unsigned extra=i%2 ? 0 : i+1,old=NC_TOP-extra;
        for (unsigned j=0;j<NC_TOP;j++)
            check(sel[i*NC_TOP+j]==(j<old ? j : start+j-old),"causal top-k per row");
        for (unsigned h=0;h<NC_H;h++)
            check(out && out[i*NC_Q+h*NC_HD]==1+(float)extra/NC_TOP,"sparse tile value");
    }
}

/* One active grid per row makes every sign pattern exactly comparable
 * with the CPU dequantizer, including the implied eighth sign. */
static void test_expert_signs(void) {
    if (!q36_gpu_nc_grouped()) return;
    const unsigned types[]={Q36_TENSOR_IQ2_XXS,Q36_TENSOR_IQ2_XS,Q36_TENSOR_IQ2_S};
    const unsigned sizes[]={sizeof(q36_block_iq2_xxs),sizeof(q36_block_iq2_xs),sizeof(q36_block_iq2_s)};
    const int8_t codes[]={1,-2,4,-8,16,-32,64,-128};
    q36_gpu_tensor *q=q36_gpu_tensor_alloc(NC_UP_Q),*out=q36_gpu_tensor_alloc(NC_F*4);
    check(q && out && q36_gpu_tensor_zero(q),"expert sign buffers");
    float scale=1;
    check(q36_gpu_tensor_write(q,0,&scale,4) && q36_gpu_tensor_write(q,8,codes,8),"expert sign input");
    for (unsigned i=0;i<3;i++) {
        unsigned width=i==2 ? NC_F : NC_LATENT,rows=i==2 ? NC_LATENT : NC_F;
        unsigned stride=width/256*sizes[i];
        q36_gpu_tensor *w=q36_gpu_tensor_alloc(rows*stride);
        check(w && q36_gpu_tensor_zero(w),"expert sign weights");
        uint8_t *p=q36_gpu_tensor_contents(w);
        check(p!=NULL,"mapped expert sign weights");
        float expected[256],grid[256];
        for (unsigned j=0;j<256;j++) {
            uint8_t *b=p+j*stride;
            uint16_t d=q36_f32_to_f16(1);
            memcpy(b,&d,sizeof(d));
            if (i==0) b[6]=j&127;
            else if (i==1) b[3]=(j&127)<<1;
            else b[34]=j;
            check(q36_dequantize_row_from_ptr(types[i],b,grid,256),"CPU expert signs");
            expected[j]=0;
            for (unsigned k=0;k<8;k++) expected[j]+=grid[k]*codes[k];
        }
        q36_gpu_nc_batch one={.n=1};
        check(q36_gpu_nc_expert(out,q,w,0,types[i],width,rows,NULL,1,&one),"expert sign projection");
        const float *got=q36_gpu_tensor_contents(out);
        check(got && !memcmp(got,expected,sizeof(expected)),"GPU vs CPU expert signs");
        q36_gpu_tensor_free(w);
    }
    q36_gpu_tensor_free(out);
    q36_gpu_tensor_free(q);
}

/* The first lane has an odd Q6_K sum above 2^24. Rounding it before
 * subtracting the zero point changes the exactly representable result. */
static void test_q6_sum(void) {
    if (!q36_gpu_nc_packed()) return;
    static q36_block_q6_k rows[8][NC_D/256];
    for (unsigned i=0;i<8;i++) {
        q36_block_q6_k *b=rows[i];
        memset(b->ql,255,sizeof(b->ql));
        memset(b->qh,255,sizeof(b->qh));
        memset(b->scales,127,sizeof(b->scales));
        b->d=q36_f32_to_f16(1);
    }
    float src[NC_TILE][NC_D]={{0}},got[NC_TILE][8];
    for (unsigned t=0;t<NC_TILE;t++) {
        for (unsigned i=0;i<18;i++) src[t][32*(i/4)+i%4]=127;
        src[t][0]-=2*t+1;
    }
    check(q36_gpu_inkling_cache(rows,sizeof(rows),0,sizeof(rows),Q36_TENSOR_Q6_K,NC_D),"Q6_K cache");
    q36_gpu_tensor *w=q36_gpu_cached_tensor(rows,sizeof(rows),0,sizeof(rows));
    q36_gpu_tensor *x=q36_gpu_tensor_alloc(sizeof(src)),*out=q36_gpu_tensor_alloc(sizeof(got));
    q36_gpu_tensor *q=q36_gpu_tensor_alloc(NC_TILE*(NC_D/256)*Q36_VK_Q8_K_BYTES);
    check(w && x && out && q && q36_gpu_tensor_write(x,0,src,sizeof(src)) &&
          q36_gpu_quantize_q8_k_tensor(q,x,NC_D,NC_TILE),"Q6_K inputs");
    /* Include the 3072-wide specialization used by the first mixer tile. */
    for (unsigned n=1;n<=NC_TILE;n*=2) {
        check(q36_gpu_nc_k(out,q,w,Q36_TENSOR_Q6_K,NC_D,8,n,8) &&
              q36_gpu_tensor_read(out,0,got,n*sizeof(got[0])),"Q6_K projection");
        for (unsigned t=0;t<n;t++) for (unsigned i=0;i<8;i++)
            check(got[t][i]==31*127*(18*127-2*t-1),"Q6_K exact partial sums");
    }
    q36_gpu_tensor_free(q);
    q36_gpu_tensor_free(out);
    q36_gpu_tensor_free(x);
}

/* Select a different column from the last Q8_0 block in every token.
 * The output stride leaves a gap between consecutive rows. */
static void test_q8_batch(void) {
    if (!q36_gpu_nc_packed()) return;
    enum { n=16, d=NC_LATENT, stride=d+8 };
    static q36_block_q8_0 rows[d][d/32];
    for (int i=0;i<d;i++) {
        q36_block_q8_0 *b=&rows[i][d/32-1];
        b->d=q36_f32_to_f16(1);
        for (int j=0;j<n;j++) b->qs[j]=(i+j)%127-63;
    }
    float src[n][d]={{0}},got[n][stride];
    for (int t=0;t<n;t++) src[t][d-32+t]=127;
    check(q36_gpu_inkling_cache(rows,sizeof(rows),0,sizeof(rows),Q36_TENSOR_Q8_0,d),"Q8_0 cache");
    q36_gpu_tensor *w=q36_gpu_cached_tensor(rows,sizeof(rows),0,sizeof(rows));
    q36_gpu_tensor *x=q36_gpu_tensor_alloc(sizeof(src)),*out=q36_gpu_tensor_alloc(sizeof(got));
    q36_gpu_tensor *q=q36_gpu_tensor_alloc(n*(d/32)*36);
    check(w && x && out && q && q36_gpu_tensor_write(x,0,src,sizeof(src)) &&
          q36_gpu_nc_op(NC_Q8,n*d/128,1,0,0,q,x,NULL,NULL,NULL) &&
          q36_gpu_nc_k(out,q,w,Q36_TENSOR_Q8_0,d,d,n,stride) &&
          q36_gpu_tensor_read(out,0,got,sizeof(got)),"Q8_0 batch");
    for (int t=0;t<n;t++) for (int i=0;i<d;i++)
        check(got[t][i]==127*((i+t)%127-63),"Q8_0 batch column");
    q36_gpu_tensor_free(q);
    q36_gpu_tensor_free(out);
    q36_gpu_tensor_free(x);
}

/* Select one code from each scale group with a different token and
 * lane. A peak of 127 gives an exact unit Q8_K activation scale. */
static void test_pair(q36_gpu_tensor *x,q36_gpu_tensor *q,q36_gpu_tensor *tmp) {
    if (!q36_gpu_nc_packed()) return;
    enum { blocks=NC_D/256, stride=40 };
    static uint16_t data[3][32*blocks*sizeof(q36_block_q5_k)/2];
    float src[8][NC_D]={{0}},got[8][stride],row[256];
    for (int t=0;t<8;t++) src[t][32*t+4*t+t%4]=127;
    check(q36_gpu_tensor_write(x,0,src,sizeof(src)) &&
          q36_gpu_quantize_q8_k_tensor(q,x,NC_D,8),"paired projection input");
    q36_gpu_tensor *panel=q36_gpu_nc_panel(tmp,q,NC_D,8);
    check(panel!=NULL,"paired activation sums");
    if (panel==q) return;
    for (unsigned k=0;k<3;k++) {
        unsigned rows=k ? 32 : 16,type=k==2 ? Q36_TENSOR_Q5_K : Q36_TENSOR_Q4_K;
        unsigned size=k==2 ? sizeof(q36_block_q5_k) : sizeof(q36_block_q4_k);
        unsigned bytes=rows*blocks*size;
        for (unsigned i=0;i<rows;i++) {
            uint16_t *p=data[k]+i*blocks*size/2;
            p[0]=p[1]=q36_f32_to_f16(1);
            for (unsigned j=4;j<size;j++) ((uint8_t *)p)[j]=37*i+101*j;
        }
        check(q36_gpu_inkling_cache(data[k],bytes,0,bytes,type,NC_D),"paired projection cache");
        q36_gpu_tensor *w=q36_gpu_cached_tensor(data[k],bytes,0,bytes);
        check(w && q36_gpu_nc_k(x,panel,w,type,NC_D,rows,8,stride) &&
              q36_gpu_tensor_read(x,0,got,sizeof(got)),"paired projection output");
        for (unsigned i=0;i<rows;i++) {
            const uint8_t *p=(const uint8_t *)data[k]+i*blocks*size;
            check(q36_dequantize_row_from_ptr(type,p,row,256),"CPU paired row");
            for (int t=0;t<8;t++)
                check(got[t][i]==127*row[32*t+4*t+t%4],"paired projection token and lane");
        }
    }
}

/* The source draft packs E8M0 scales and 16 pairs into 17 bytes. Vary
 * the row, block, expert and route so neither stride can be ignored. */
static void test_mxfp4(void) {
    static const int code[]={0,1,2,3,4,6,8,12,0,-1,-2,-3,-4,-6,-8,-12};
    uint32_t ids[]={1u<<16,1};
    q36_gpu_tensor *routes=q36_gpu_tensor_alloc(sizeof(ids));
    check(routes && q36_gpu_tensor_write(routes,0,ids,sizeof(ids)),"MXFP4 routes");
    for (int down=0;down<2;down++) {
        unsigned width=down ? NC_F : NC_LATENT,blocks=width/32;
        q36_gpu_tensor *w=q36_gpu_tensor_alloc(6*blocks*17);
        q36_gpu_tensor *x=q36_gpu_tensor_alloc(2*width*4),*y=q36_gpu_tensor_alloc(6*4);
        check(w && x && y,"MXFP4 buffers");
        uint8_t *p=q36_gpu_tensor_contents(w);
        float *a=q36_gpu_tensor_contents(x),out[6],expected[6]={0};
        check(p && a,"MXFP4 mapping");
        for (unsigned i=0;i<2*width;i++) a[i]=(int)(i%31)-15;
        for (unsigned i=0;i<6;i++) for (unsigned b=0;b<blocks;b++) {
            uint8_t *q=p+((i+3)%6*blocks+b)*17;
            q[0]=126+(i+b)%4;
            for (int j=0;j<16;j++) {
                q[j+1]=i*39+b*11+j*7;
                unsigned k=(down ? i/3*width : 0)+32*b+j;
                float pair=a[k]*code[q[j+1]&15]+a[k+16]*code[q[j+1]>>4];
                expected[i]+=ldexpf(pair,q[0]-128);
            }
        }
        check(q36_gpu_nc_op(NC_MXFP4,3,2,width,0,y,x,w,routes,NULL) &&
              q36_gpu_tensor_read(y,0,out,sizeof(out)) &&
              !memcmp(out,expected,sizeof(out)),"GPU vs CPU MXFP4 projections");
        q36_gpu_tensor_free(y);
        q36_gpu_tensor_free(x);
        q36_gpu_tensor_free(w);
    }
    q36_gpu_tensor_free(routes);
}

static void test_spare(void) {
    nc_cache *p=xcalloc(1,sizeof(*p));
    nc_gpu g={.cache=p,.cap=64};
    p->stride=1u<<20;
    p->limit=1;
    p->staging=q36_gpu_tensor_alloc(p->stride);
    g.arena=q36_gpu_tensor_alloc(g.cap*NC_BATCH_BYTES);
    check(p->staging && g.arena,"decode scratch allocations");
    p->stage=q36_gpu_tensor_contents(p->staging);
    nc_spare(&g,1,1);
    unsigned n=p->size;
    check(n>1 && p->spare.slot[0].bank==g.arena && p->spare.slot[n-1].bank==p->staging,
          "plain decode borrows arena and prediction slots");
    nc_spare(&g,2,3);
    check(p->size==n,"verification reuses borrowed slots");
    nc_spare(&g,3,6);
    check(!p->size && !p->arena && !p->spare.slot,"larger batch reclaims scratch");
    g.kv[2]=q36_gpu_tensor_alloc(3*p->stride);
    g.kv[7]=q36_gpu_tensor_alloc(3*p->stride);
    check(g.kv[2] && g.kv[7],"KV tail allocations");
    p->pool[3].size=p->pool[7].size=1;
    p->pool[3].stride=p->pool[7].stride=p->stride;
    p->size=2;
    nc_spare(&g,64,64);
    check(!p->arena && p->size==2,"disabled KV borrowing keeps the original prefill budget");
    p->tail=true;
    unsigned rows=p->stride/NC_FP8_ROW;
    nc_spare(&g,64,64);
    nc_pool a=nc_layer_spare(p,3),b=nc_layer_spare(p,7);
    check(p->size==6 && a.size==2 && b.size==2 && a.slot==p->spare.slot+n &&
          b.slot==a.slot+2 && !nc_layer_spare(p,4).size,"prefill partitions KV slots only");
    for (unsigned i=1;i<=4;i++) {
        nc_slot *s=p->spare.slot+n+i-1;
        p->map[i]=s;
        s->key=i;
        p->used++;
    }
    nc_spare(&g,64,rows-1);
    check(nc_layer_spare(p,7).slot==b.slot && p->used==4,"next chunk keeps the partition");
    nc_spare(&g,1,rows);
    check(p->size==n+6 && p->used==4 && nc_layer_spare(p,3).size==n+4,
          "decode shares the surviving slots");
    nc_spare(&g,2,rows+2);
    check(p->size==n+4 && p->used==2 && p->map[1] && p->map[2] &&
          !p->map[3] && !p->map[4],"verification releases both overlapping slots");
    nc_spare(&g,1,2*p->stride/NC_FP8_ROW+1);
    check(p->size==n+2 && !p->used && !p->map[1] && !p->map[2],
          "full prefix leaves only scratch");
    nc_spare(&g,64,64);
    nc_spare(&g,64,rows+1);
    check(p->size==4 && nc_layer_spare(p,3).size==2 && !nc_layer_spare(p,7).size,
          "a growing prompt trims the last partition");
    p->map[5]=nc_layer_spare(p,3).slot;
    p->map[5]->key=5;
    p->used++;
    nc_gpu other={.cache=p,.cap=64};
    other.arena=q36_gpu_tensor_alloc(other.cap*NC_BATCH_BYTES);
    check(other.arena!=NULL,"second session arena");
    nc_spare(&other,1,1);
    check(p->arena==other.arena && !p->map[5] && !p->used && p->size==n+2,
          "switching sessions unmaps the old prefix");
    nc_release_spare(p);
    check(p->size==2,"return all borrowed slots");
    p->pool[3].stride=p->stride/2;
    nc_spare(&g,64,64);
    a=nc_layer_spare(p,3);
    b=nc_layer_spare(p,7);
    check(a.size==6 && b.size==2 && p->size==10 && a.slot[5].offset==3*p->stride/2 &&
          b.slot[0].offset==p->stride/2,"pack each layer at its own stride");
    nc_spare(&g,2,rows);
    check(p->size==n+9 && p->spare.slot[n].bytes==p->stride/2,"trim wide slots and pack staging");
    nc_pool wide={.stride=p->stride};
    p->tick++;
    check(!nc_victim(p,&wide,&a),"never overwrite a smaller slot");
    wide.stride/=2;
    check(nc_victim(p,&wide,&a)==a.slot,"reuse a matching slot");
    nc_release_spare(p);
    q36_gpu_tensor_free(other.arena);
    q36_gpu_tensor_free(g.kv[2]);
    q36_gpu_tensor_free(g.kv[7]);
    q36_gpu_tensor_free(g.arena);
    q36_gpu_tensor_free(p->staging);
    free(p);
}

static bool copy_kv(q36_gpu_tensor *kv,unsigned rows,void *data,bool load) {
    q36_state_stream st={.ptr=data,.left=(uint64_t)rows*NC_FP8_ROW,.load=load};
    return !nc_transfer_kv(kv,rows,q36_state_transfer,&st) && !st.left;
}

static void test_kv_growth(void) {
    uint64_t need=12843ull<<20;
    check(nc_memory_fits("startup",need,13310ull<<20) &&
          nc_memory_fits("startup",need,need) &&
          !nc_memory_fits("startup",need,need-(1ull<<20)),"UMA capacity");
    q36_engine *e=xcalloc(1,sizeof(*e));
    e->distributed.role=Q36_DISTRIBUTED_COORDINATOR;
    e->prefill_cap_override=NC_TILE;
    e->nc_draft=xcalloc(1,sizeof(*e));
    e->nc_draft->prefill_cap_override=NC_TILE;
    /* Use the real target and draft allocators with one sparse layer each. */
    e->weights.layer[0].kind=e->nc_draft->weights.layer[0].kind=Q36_LAYER_FULL_ATTN;
    e->nc=xcalloc(1,sizeof(*e->nc));
    e->nc_draft->nc=xcalloc(1,sizeof(*e->nc));
    q36_variant saved=g_q36_shape.variant;
    g_q36_shape.variant=Q36_VARIANT_NEMOCHONK;
    e->backend=e->nc_draft->backend=Q36_BACKEND_VULKAN;
    uint64_t startup=nc_session_memory(e,4096);
    check(nc_session_memory(e,Q36_CONTEXT_MAX)==startup+
          2*(Q36_CONTEXT_MAX-nc_score_count(4096))*sizeof(float),"target and draft score buffers");
    g_q36_shape.variant=saved;
    e->prefill_cap_override=NC_MAX_BATCH;
    uint64_t full=(uint64_t)NC_MAX_BATCH*NC_BATCH_BYTES;
    check(nc_trim_batch(e,Q36_CONTEXT_MAX,full,0)==full,"respect explicit batch");
    e->nc->auto_batch=true;
    check(nc_trim_batch(e,Q36_CONTEXT_MAX,full,full)==full &&
          nc_trim_batch(e,Q36_CONTEXT_MAX,full,full-1)==full/2 &&
          e->prefill_cap_override==NC_MAX_BATCH/2,"automatic batch fallback");
    check(nc_trim_batch(e,Q36_CONTEXT_MAX,full/2,1)==NC_ROUTE_TILE*NC_BATCH_BYTES &&
          e->prefill_cap_override==NC_ROUTE_TILE,"minimum automatic batch");
    uint64_t available=q36_gpu_uma_available();
    if (available!=UINT64_MAX && available>(1ull<<30)) {
        /* Refuse the first arena without consuming the machine's RAM. */
        e->prefill_cap_override=1024;
        q36_gpu_set_uma_reserve(available-768ull*NC_BATCH_BYTES);
        nc_gpu *small=nc_gpu_create(e,Q36_CONTEXT_MAX);
        q36_gpu_set_uma_reserve(0);
        check(small && small->cap<=512 && small->cap>=NC_ROUTE_TILE &&
              small->draft && small->kv_rows==4096,"retry smaller arena");
        nc_gpu_free(small);
    }
    e->nc->auto_batch=false;
    e->prefill_cap_override=NC_TILE;
    nc_gpu *g=nc_gpu_create(e,Q36_CONTEXT_MAX);
    check(g && g->kv_rows==4096 && g->draft->kv_rows==4096,"resident KV initial rows");
    unsigned bytes=4096*NC_FP8_ROW;
    check(g->bytes==2*bytes,"resident KV initial bytes");
    unsigned char *data=xmalloc(bytes);
    for (unsigned i=0;i<bytes;i++) data[i]=(unsigned char)(i*17+3);
    check(copy_kv(g->kv[0],4096,data,true) && copy_kv(g->draft->kv[0],4096,data,true),
          "seed packed rows");
    /* Simulate RAM disappearing between the preflight and allocation. */
    uint64_t room=q36_gpu_uma_available();
    q36_gpu_set_uma_reserve(room==UINT64_MAX ? room : room+(1ull<<30));
    check(!nc_grow_kv(g,4097,17001) && g->kv_rows==4096 && g->draft->kv_rows==4096 &&
          g->bytes==2*bytes,"allocation refusal keeps both KV prefixes");
    q36_gpu_set_uma_reserve(0);
    check(nc_grow_kv(g,4097,17001) && g->kv_rows==16384 && nc_grow_kv(g,16385,17001) &&
          g->kv_rows==17001 && g->draft->kv_rows==17001 && g->bytes==2*17001*NC_FP8_ROW &&
          !nc_grow_kv(g,17002,17001),"incremental KV and limit");
    unsigned char *copy=xmalloc(17001*NC_FP8_ROW);
    check(copy_kv(g->kv[0],4096,copy,false) && !memcmp(copy,data,bytes) &&
          copy_kv(g->draft->kv[0],4096,copy,false) && !memcmp(copy,data,bytes),"FP8 rows survive growth");
    for (unsigned i=0;i<17001*NC_FP8_ROW;i++) copy[i]=(unsigned char)(i*13+i/1031);
    check(copy_kv(g->kv[0],17001,copy,true),"load across KV allocations");
    memset(copy,0,17001*NC_FP8_ROW);
    check(copy_kv(g->kv[0],17001,copy,false),"save across KV allocations");
    for (unsigned i=0;i<17001*NC_FP8_ROW;i++)
        check(copy[i]==(unsigned char)(i*13+i/1031),"paged KV byte order");
    free(copy);
    free(data);
    nc_gpu_free(g);
    free(e->nc);
    free(e->nc_draft->nc);
    free(e->nc_draft);
    free(e);
}

static void test_fp8(void) {
    check(q36_gpu_init(),"Vulkan initialization");
    test_kv_growth();
    test_spare();
    test_gpu_route();
    test_residual();
    test_expert_signs();
    test_mxfp4();
    test_q6_sum();
    test_q8_batch();
    unsigned n=4099;
    q36_gpu_tensor *kv=q36_gpu_tensor_alloc(n*NC_FP8_ROW);
    q36_gpu_tensor *x=q36_gpu_tensor_alloc(NC_TILE*NC_Q*4);
    q36_gpu_tensor *w=q36_gpu_tensor_alloc(NC_TILE*NC_IH*4);
    q36_gpu_tensor *y=q36_gpu_tensor_alloc(NC_TILE*NC_Q*4);
    q36_gpu_tensor *rank=q36_gpu_tensor_alloc(NC_TILE*n*4);
    q36_gpu_tensor *scores=q36_gpu_tensor_alloc(NC_TILE*NC_TOP*NC_H*4);
    q36_gpu_tensor *ids=q36_gpu_tensor_alloc(NC_TILE*NC_TOP*4);
    test_pair(x,y,scores);
    float src[128];
    q36_block_q8_0 ref[4];
    for (int j=0;j<128;j++) src[j]=sinf(j*0.075f)*(j-7);
    q36_quant_q8_0_activation(src,ref,128);
    check(q36_gpu_tensor_write(x,0,src,sizeof(src)) &&
          q36_gpu_nc_op(NC_Q8,1,1,0,0,y,x,NULL,NULL,NULL),"Q8_0 activation");
    const unsigned char *packed=q36_gpu_tensor_contents(y);
    for (int j=0;j<4;j++)
        check(packed && !memcmp(packed+j*36,&ref[j].d,2) &&
              !memcmp(packed+j*36+4,ref[j].qs,32),"Q8_0 scale and codes");
    float v[NC_Q]={448,-448,1,1.0625f,1.1875f,0x1p-9f,0x1p-10f,0x1p-6f};
    unsigned char want[]={126,254,56,56,58,1,0,8};
    v[128]=449;
    check(q36_gpu_tensor_write(x,0,v,sizeof(v)) &&
        q36_gpu_nc_op(NC_PACK,5,1,0,0,kv,x,x,x,NULL),"pack K, V, index");
    unsigned char *p=q36_gpu_tensor_contents(kv);
    check(p!=NULL,"mapped FP8 cache");
    for (int i=0;i<5;i++) {
        if (!(i&1)) {
            check(!memcmp(p+i*128,want,sizeof(want)),"E4M3FN ties and subnormals");
            check(((float *)(p+640))[i]==1,"power of two scale");
            continue;
        }
        check(p[i*128]==118 && ((float *)(p+640))[i]==2,"rounded up scale");
    }
    check(q36_gpu_nc_op(NC_ROUND,NC_IH,1,0,0,x,NULL,NULL,NULL,NULL) &&
        q36_gpu_tensor_read(x,0,v,sizeof(v)) && v[3]==1 && v[4]==1.25f && v[128]==448,
        "round index queries");

    // The first and last rows win. Exclude row 1 and break all remaining
    // ties by position. Give each winner a distinct V to test the gather.
    memset(v,0,sizeof(v));
    check(q36_gpu_tensor_write(x,0,v,sizeof(v)) &&
          q36_gpu_nc_op(NC_PACK,5,1,0,0,kv,x,x,x,NULL),"zero FP8 groups");
    p=q36_gpu_tensor_contents(kv);
    check(p!=NULL,"mapped zero groups");
    for (int i=0;i<640;i++) check(!p[i],"zero FP8 codes");
    for (int i=0;i<5;i++)
        check(((float *)(p+640))[i]==(i==4 ? 0x1p-42f : 0),"index-only peak floor");

    /* With zero queries, row t must average values 1 through t+1 even
     * though the whole tile has already been written to the cache. */
    for (unsigned t=0;t<NC_TILE;t++) v[t*NC_HD]=t+1;
    check(q36_gpu_tensor_write(x,0,v,sizeof(v)) &&
          q36_gpu_nc_op(NC_PACK,5,NC_TILE,0,0,kv,x,x,x,NULL) && q36_gpu_tensor_zero(x) &&
          q36_gpu_nc_op(NC_SCORE,NC_TILE,NC_H*NC_TILE,1,0,scores,x,kv,ids,NULL) &&
          q36_gpu_nc_op(NC_SOFTMAX,NC_H,NC_TILE,1,0,scores,NULL,NULL,NULL,NULL) &&
          q36_gpu_nc_op(NC_VALUE,NC_Q/128,NC_TILE,1,0,y,scores,kv,ids,NULL),"causal tile");
    const float *out=q36_gpu_tensor_contents(y);
    for (unsigned t=0;t<NC_TILE;t++) for (unsigned h=0;h<NC_H;h++)
        check(out && fabsf(out[t*NC_Q+h*NC_HD]-(t+2)*0.5f)<1e-5f,"causal prefix mean");
    memset(v,0,sizeof(v));
    p=q36_gpu_tensor_contents(kv);
    v[0]=v[NC_ID+1]=1;
    float weights[NC_IH]={1,-2};
    for (unsigned i=0;i<n;i++,p+=NC_FP8_ROW) {
        memset(p,0,NC_FP8_ROW);
        for (int k=0;k<5;k++) ((float *)(p+640))[k]=1;
        p[512]=!i || i==n-1 ? 64 : 56;
        p[513]=i==1 ? 56 : 0;
        p[256]=i==n-1 ? 64 : i==0 ? 56 : 0;
    }
    int32_t sel[NC_TOP];
    check(q36_gpu_tensor_write(x,0,v,sizeof(v)) && q36_gpu_tensor_write(w,0,weights,sizeof(weights)) &&
        q36_gpu_nc_op(NC_INDEX,n,1,n,0,rank,x,kv,w,NULL) &&
        q36_gpu_nc_op(NC_SELECT,1,1,n,0,ids,rank,NULL,NULL,NULL) &&
        q36_gpu_tensor_read(ids,0,sel,sizeof(sel)),"sparse index");
    check(sel[0]==0 && sel[NC_TOP-1]==(int)n-1,"best keys");
    for (int i=1;i<NC_TOP-1;i++) check(sel[i]==i+1,"stable ties");
    check(q36_gpu_nc_op(NC_SCORE,NC_TOP,NC_H,n,0,scores,x,kv,ids,NULL) &&
        q36_gpu_nc_op(NC_SOFTMAX,NC_H,1,n,0,scores,NULL,NULL,NULL,NULL) &&
        q36_gpu_nc_op(NC_VALUE,NC_Q/128,1,n,0,y,scores,kv,ids,NULL) &&
        q36_gpu_tensor_read(y,0,v,sizeof(v)),"sparse attention");
    for (int i=0;i<NC_Q;i++) check(v[i]==(i%NC_HD ? 0 : 3.0f/NC_TOP),"causal gather");
    /* Exercise every radix pass with signed scores and ties across waves. */
    float values[4099],best[NC_TOP];
    uint32_t expected[NC_TOP];
    for (int pass=0;pass<3;pass++) {
        for (unsigned i=0;i<n;i++) {
            if (!pass) values[i]=((int)(i*137%521)-271)*0.0625f;
            else if (pass==1) values[i]=1.0f+(i%17)*0x1p-23f;
            else values[i]=i%3 ? (i%2 ? -0.0f : 0.0f) : 1.0f;
        }
        q36_topk_indices(values,n,NC_TOP,expected,best);
        qsort(expected,NC_TOP,sizeof(*expected),nc_position_cmp);
        check(q36_gpu_tensor_write(rank,0,values,sizeof(values)) &&
              q36_gpu_nc_op(NC_SELECT,1,1,n,0,ids,rank,NULL,NULL,NULL) &&
              q36_gpu_tensor_read(ids,0,sel,sizeof(sel)) && !memcmp(sel,expected,sizeof(sel)),
              "radix selection vs CPU");
    }
    test_sparse_tile(kv,x,w,rank,ids,scores,y);
    /* Exercise every dispatch row at the context limit. The only positive
     * key lives in the final row, beyond the X workgroup limit. */
    memset(v,0,sizeof(v));
    v[0]=1;
    check(q36_gpu_tensor_write(x,0,v,sizeof(v)) && q36_gpu_tensor_write(w,0,weights,sizeof(weights)),
          "long index inputs");
    q36_gpu_tensor_free(kv);
    q36_gpu_tensor_free(rank);
    n=Q36_CONTEXT_MAX;
    uint64_t limit=(uint64_t)n*NC_FP8_ROW;
    kv=q36_gpu_kv_alloc(4096*NC_FP8_ROW,limit);
    rank=q36_gpu_tensor_alloc(n*4);
    if (q36_gpu_kv_paged(kv)) {
        for (unsigned end=16384;end<=n;end+=16384)
            check(q36_gpu_kv_extend(kv,(uint64_t)end*NC_FP8_ROW),"extend sparse KV");
    } else {
        q36_gpu_tensor_free(kv);
        kv=q36_gpu_tensor_alloc(limit);
    }
    check(kv && rank,"long sparse cache");
    for (uint64_t off=0;off<limit;) {
        uint64_t len=limit-off;
        p=q36_gpu_kv_span(kv,off,&len);
        check(p && len,"mapped KV pages");
        memset(p,0,len);
        off+=len;
    }
    uint64_t last=NC_FP8_ROW;
    p=q36_gpu_kv_span(kv,limit-last,&last);
    check(p && last==NC_FP8_ROW,"last KV row");
    p[512]=p[256]=56;
    ((float *)(p+640))[4]=((float *)(p+640))[2]=1;
    /* Offset the pair and put a better key just outside row zero. */
    unsigned stride=n/2;
    float *pair=q36_gpu_tensor_contents(rank);
    for (unsigned r=0;r<2;r++) {
        float *a=pair+r*stride;
        for (unsigned i=0;i<stride;i++) a[i]=i%2 ? -0.0f : 0;
        a[17]=-1;
        a[stride-1]=1;
    }
    check(q36_gpu_nc_op(NC_SELECT,2,1,stride-1,2,ids,rank,y,NULL,NULL),"long pair select");
    for (unsigned r=0;r<2;r++) {
        check(q36_gpu_tensor_read(ids,(r+2)*sizeof(sel),sel,sizeof(sel)),"long pair read");
        for (int i=0;i<NC_TOP;i++) {
            int want=r && i==NC_TOP-1 ? (int)stride-1 : i+(i>=17);
            check(sel[i]==want,"long causal ties");
        }
    }
    check(q36_gpu_nc_op(NC_INDEX,n,1,n,0,rank,x,kv,w,NULL) &&
          q36_gpu_nc_op(NC_SELECT,1,1,n,0,ids,rank,y,NULL,NULL) &&
          q36_gpu_tensor_read(ids,0,sel,sizeof(sel)),"long sparse index");
    for (int i=0;i<NC_TOP-1;i++) check(sel[i]==i,"long sparse ties");
    check(sel[NC_TOP-1]==(int)n-1 &&
          q36_gpu_nc_op(NC_VALUE,NC_Q/128,1,n,0,y,scores,kv,ids,NULL) &&
          q36_gpu_tensor_read(y,0,v,sizeof(v)) && v[0]==1.0f/NC_TOP,"last sparse value");
    q36_gpu_tensor_free(kv);
    q36_gpu_tensor_free(x);
    q36_gpu_tensor_free(w);
    q36_gpu_tensor_free(y);
    q36_gpu_tensor_free(rank);
    q36_gpu_tensor_free(scores);
    q36_gpu_tensor_free(ids);
    test_read_pair();
    q36_gpu_cleanup();
}

/* Compare two panels of each packed format with the original GGUF rows,
 * using the same quantized activation on both paths. */
static void test_packed(q36_session *s) {
    if (!q36_gpu_nc_packed()) return;
    q36_engine *e=s->engine;
    nc_gpu *g=s->runtime;
    const q36_layer_weights *l=e->weights.layer;
    while (l->kind!=Q36_LAYER_RECURRENT) l++;
    const q36_tensor *w[]={l->attn_k,l->attn_q,l->attn_gate,l->ssm_alpha};
    float x[NC_D],a[16],b[16];
    for (unsigned i=0;i<NC_D;i++) x[i]=sinf(0.3152f*i)*cosf(0.103f*i);
    check(q36_gpu_tensor_write(g->x,0,x,sizeof(x)),"projection input");
    for (unsigned i=0;i<4;i++) {
        const q36_tensor *t=w[i];
        size_t bytes=t->bytes/t->dim[1]*16;
        q36_gpu_tensor *raw=q36_gpu_tensor_alloc(bytes);
        check(raw && q36_gpu_tensor_write(raw,0,(const char *)e->model.map+t->abs_offset,bytes) &&
              nc_gpu_mm(e,g,t,g->x,g->mid,1) && q36_gpu_tensor_read(g->mid,0,a,sizeof(a)) &&
              q36_gpu_nc_k(g->mid,g->packed,raw,t->type,NC_D,16,1,16) &&
              q36_gpu_tensor_read(g->mid,0,b,sizeof(b)) && !memcmp(a,b,sizeof(a)),
              "packed projection vs GGUF");
        q36_gpu_tensor_free(raw);
    }
    /* Check a shared Q/K/V panel against eight separate projections.
     * Include zero sums and opposite, near-maximal sums within one pair. */
    float *tile=xmalloc(NC_TILE*NC_D*sizeof(float));
    for (unsigned t=0;t<NC_TILE;t++) for (unsigned i=0;i<NC_D;i++)
        tile[t*NC_D+i]=t==0 ? 0 : t==1 ? (i%2 ? 1 : -1) :
                       t==2 ? (i%256==0 ? 1 : i%64<32 ? 0.99f : -0.99f) :
                       sinf((i+t*NC_D)*0.319f)*(t%2 ? t+1.0f : -0.5f);
    check(q36_gpu_tensor_write(g->x,0,tile,NC_TILE*NC_D*4) &&
          q36_gpu_quantize_q8_k_tensor(g->packed,g->x,NC_D,NC_TILE),"projection tile");
    q36_gpu_tensor *panel=q36_gpu_nc_panel(g->scores,g->packed,NC_D,NC_TILE);
    check(panel!=NULL,"projection panel");
    if (panel==g->packed) {
        free(tile);
        return;
    }
    const uint32_t *words=q36_gpu_tensor_contents(panel);
    const int8_t *codes=q36_gpu_tensor_contents(g->packed);
    check(words && codes,"projection buffers");
    for (unsigned t=0;t<NC_TILE;t++) for (unsigned b=0;b<NC_D/256;b++) {
        const int8_t *q=codes+(t*(NC_D/256)+b)*Q36_VK_Q8_K_BYTES+8;
        for (unsigned i=0;i<8;i++) {
            uint32_t pair=words[b*1096+1032+(i/2)*NC_TILE+t];
            int sum=0;
            for (unsigned j=0;j<32;j++) sum+=q[i*32+j];
            check((int16_t)(pair>>(16*(i%2)))==sum,"paired projection minimum sums");
        }
    }
    const q36_tensor *qkv[]={l->attn_q,l->attn_k,l->attn_v};
    for (unsigned i=0;i<3;i++) {
        const q36_tensor *t=qkv[i];
        unsigned rows=t->dim[1];
        float *one=xmalloc(rows*4);
        check(q36_gpu_nc_k(g->qkv,panel,nc_weight(e,t),t->type,NC_D,rows,NC_TILE,NC_CONV),
              "batched projection");
        const float *all=q36_gpu_tensor_contents(g->qkv);
        check(all!=NULL,"batched projection output");
        for (unsigned j=0;j<NC_TILE;j++) {
            check(q36_gpu_tensor_write(g->x,0,tile+j*NC_D,NC_D*4) &&
                  nc_gpu_mm(e,g,t,g->x,g->mid,1) && q36_gpu_tensor_read(g->mid,0,one,rows*4) &&
                  !memcmp(one,all+j*NC_CONV,rows*4),"batched vs single projection");
        }
        free(one);
    }
    free(tile);
}

/* Run the same expert with one through ten routes. Reverse the latent
 * rows and scatter into nonconsecutive slots to exercise both offsets. */
static void test_expert_groups(q36_session *s) {
    nc_gpu *g=s->runtime;
    if (!q36_gpu_nc_grouped() || g->cap<NC_USED) return;
    q36_engine *e=s->engine;
    const q36_layer_weights *l=e->weights.layer;
    while (!l->ffn_up_exps) l++;
    const q36_tensor *u=l->ffn_up_exps,*v=l->ffn_down_exps;
    unsigned up=u->bytes/NC_E,down=v->bytes/NC_E;
    q36_gpu_tensor *a=q36_gpu_tensor_alloc(up),*b=q36_gpu_tensor_alloc(down);
    const uint8_t *map=e->model.map;
    check(a && b && q36_gpu_tensor_write(a,0,map+u->abs_offset,up) &&
          q36_gpu_tensor_write(b,0,map+v->abs_offset,down),"expert weights");
    q36_gpu_nc_batch batch={0},one={.n=1};
    float ref[NC_USED][NC_LATENT],x[NC_LATENT];
    float *raw=xmalloc(NC_USED*NC_F*sizeof(float));
    for (unsigned i=0;i<NC_USED;i++) {
        batch.latent[i]=g->row[NC_USED-1-i].latentq;
        batch.act[i]=g->row[i].up[i];
        batch.out[i]=g->row[i].out[i];
        for (unsigned j=0;j<NC_LATENT;j++) x[j]=i ? sinf((i*NC_LATENT+j)*0.319f) : 0;
        check(q36_gpu_tensor_write(g->latent,0,x,sizeof(x)) &&
              q36_gpu_nc_latent_q8(batch.latent[i],g->latent,1,NC_LATENT_Q) &&
              q36_gpu_nc_expert(g->mid,batch.latent[i],a,0,u->type,NC_LATENT,NC_F,NULL,1,&one) &&
              q36_gpu_tensor_read(g->mid,0,raw+i*NC_F,NC_F*sizeof(float)) &&
              q36_gpu_nc_act_q8(g->packed,g->mid,NC_F,NULL) &&
              q36_gpu_nc_expert(g->sum,g->packed,b,0,v->type,NC_F,NC_LATENT,NULL,1,&one) &&
              q36_gpu_tensor_read(g->sum,0,ref[i],sizeof(x)),"single expert");
    }
    for (batch.n=2;batch.n<=NC_USED;batch.n++) {
        for (unsigned i=0;i<batch.n;i++) check(q36_gpu_tensor_zero(batch.out[i]),"clear route");
        check(q36_gpu_nc_expert(g->mid,batch.latent[0],a,0,u->type,NC_LATENT,NC_F,NULL,1,&batch) &&
              q36_gpu_nc_act_q8(batch.act[0],g->mid,NC_F,&batch) &&
              q36_gpu_nc_expert(batch.out[0],batch.act[0],b,0,v->type,NC_F,NC_LATENT,NULL,1,&batch),
              "grouped expert");
        /* Activation and quantization can hide rounding and signed zeros. */
        const float *mid=q36_gpu_tensor_contents(g->mid);
        check(mid && !memcmp(mid,raw,batch.n*NC_F*sizeof(float)),"grouped vs single UP");
        for (unsigned i=0;i<batch.n;i++)
            check(q36_gpu_tensor_read(batch.out[i],0,x,sizeof(x)) &&
                  !memcmp(x,ref[i],sizeof(x)),"grouped vs single expert");
    }
    free(raw);
    q36_gpu_tensor_free(a);
    q36_gpu_tensor_free(b);
}

/* FP8 can exchange nearly tied logits. Compare the entire distribution at
 * the same positions, including tokens after an argmax disagreement. */
static unsigned test_prefix_end(void) {
    unsigned n=q36_parse_env_u32("Q36_NC_TEST_PREFIX",19);
    check(n && n<NC_L,"resident test split");
    return n-1;
}

static void test_logits(const char *path,const char *listen,int port) {
    int tokens[15]={1,12345,12345,4321,1024,32768};
    const char *prompt[15]={[6]="short_italian_fact",[10]="short_code_completion",
                            [12]="short_reasoning_plain"};
    unsigned n=getenv("Q36_NC_TEST_PROMPTS") ? 15 : 6;
    float *ref=xmalloc(n*NC_VOCAB*sizeof(float));
    for (int vk=0;vk<=(listen ? 2 : 1);vk++) {
        q36_engine_options opt={.model_path=path,.n_threads=12,
            .backend=vk ? Q36_BACKEND_VULKAN : Q36_BACKEND_CPU,.ssd_streaming=vk==1,
            .ssd_streaming_cache_experts=vk==1 ? NC_USED : 0,.context_size=128};
        if (vk==2) opt.distributed=(q36_distributed_options){
            .role=Q36_DISTRIBUTED_COORDINATOR,.layers={.end=test_prefix_end(),.set=true},
            .listen_host=listen,.listen_port=port};
        q36_engine *e;
        q36_session *s;
        char err[128];
        check(!q36_engine_open(&e,&opt) && !q36_session_create(&s,e,128),"comparison session");
        if (vk) {
            q36_context_memory m=q36_engine_context_memory(e,Q36_CONTEXT_MAX,0);
            nc_gpu *g=s->runtime;
            unsigned sparse=0,recurrent=0;
            for (int i=0;i<NC_L;i++) {
                sparse+=g->kv[i]!=NULL;
                recurrent+=g->state[i]!=NULL;
            }
            check(sparse+recurrent==(vk==1 ? NC_L : opt.distributed.layers.end+1) &&
                  m.raw_bytes==(uint64_t)Q36_CONTEXT_MAX*NC_FP8_ROW*sparse &&
                  m.compressed_bytes==NC_REC*4*recurrent,"local stage context bytes");
        }
        if (vk==1) {
            test_packed(s);
            test_expert_groups(s);
        }
        unsigned rows=0;
        for (unsigned i=0;i<n;i++) {
            if (prompt[i]) {
                char file[128],text[1024];
                snprintf(file,sizeof(file),"tests/test-vectors/qwen3.6-35b-a3b/prompts/%s.txt",prompt[i]);
                FILE *f=fopen(file,"rb");
                check(f!=NULL,file);
                size_t len=fread(text,1,sizeof(text),f);
                check(len<sizeof(text) && feof(f),"short prompt");
                fclose(f);
                text[len]=0;
                q36_tokens t={0};
                q36_encode_chat_prompt(e,"",text,Q36_THINK_NONE,&t);
                q36_session_invalidate(s);
                check(!q36_session_sync(s,&t,err,sizeof(err)),"chat prefill");
                rows+=t.len;
                q36_tokens_free(&t);
            } else {
                if (!vk && i>=6) tokens[i]=q36_session_argmax(s);
                check(!q36_session_eval(s,tokens[i],err,sizeof(err)),"teacher forcing");
                rows++;
            }
            float *x=ref+i*NC_VOCAB;
            const float *y=q36_session_logits(s,NULL);
            check(y && q36_all_finite(y,NC_VOCAB),"finite logits");
            if (!vk) {
                memcpy(x,y,NC_VOCAB*sizeof(float));
                continue;
            }
            if (vk==2) {
                check(!memcmp(x,y,NC_VOCAB*sizeof(float)),"resident pair vs streamed Vulkan");
                continue;
            }
            int a=0,b=0;
            for (int j=1;j<NC_VOCAB;j++) {
                if (x[j]>x[a]) a=j;
                if (y[j]>y[b]) b=j;
            }
            double sx=0,sy=0,kl=0;
            for (int j=0;j<NC_VOCAB;j++) {
                double u=(double)x[j]-x[a],v=(double)y[j]-y[b];
                sx+=exp(u);
                sy+=exp(v);
                kl+=exp(u)*(u-v);
            }
            kl=kl/sx+log(sy/sx);
            printf("position %u CPU %d Vulkan %d KL %.6f\n",i,a,b,kl);
            check(kl<0.05 && x[a]-x[b]<0.1,"FP8 logit drift");
            memcpy(x,y,NC_VOCAB*sizeof(float));
        }
        if (vk) {
            q36_tokens t={.v=tokens,.len=6};
            q36_session_invalidate(s);
            check(!q36_session_sync(s,&t,err,sizeof(err)) &&
                !memcmp(ref+5*NC_VOCAB,s->logits,NC_VOCAB*sizeof(float)),"batch vs decode");
            rows+=t.len;
            /* Exercise a complete mixer tile, including the final row
             * selected by the head and the recurrent state across it. */
            int tile[NC_TILE];
            for (int j=0;j<NC_TILE;j++) tile[j]=tokens[j%6];
            for (int j=t.len;j<NC_TILE;j++)
                check(!q36_session_eval(s,tile[j],err,sizeof(err)),"extend short batch");
            float *last=xmalloc(NC_VOCAB*sizeof(float));
            memcpy(last,s->logits,NC_VOCAB*sizeof(float));
            rows+=NC_TILE-t.len;
            q36_session_invalidate(s);
            t=(q36_tokens){.v=tile,.len=NC_TILE};
            check(!q36_session_sync(s,&t,err,sizeof(err)) &&
                !memcmp(last,s->logits,NC_VOCAB*sizeof(float)),"full tile vs incremental prefill");
            free(last);
            rows+=NC_TILE;
        }
        if (vk==2) {
            check(!e->nc->cache && !nc_weight(e,e->weights.token_embd),"resident pipeline with mapped embeddings");
            for (unsigned i=0;i<e->model.n_tensors;i++) {
                q36_tensor *t=e->model.tensors+i;
                if (q36_engine_owns_tensor(e,t) && t!=e->weights.token_embd)
                    check(nc_weight(e,t)!=NULL,"resident layer weights");
            }
            printf("resident pair matches all %u Vulkan distributions and batched prefill\n",n);
        }
        if (vk==1) {
            nc_cache *p=e->nc->cache;
            check(p->used==NC_USED && p->size==NC_USED && p->evictions && p->reuse &&
                  q36_gpu_stream_expert_cache_current_count()==p->used,"bounded SSD cache");
            check(p->hits+p->reuse+p->reads+p->useful==rows*28*NC_USED,"all routes accounted for");
        }
        q36_session_free(s);
        q36_engine_close(e);
    }
    free(ref);
}
/* Replay the prompt with the same target, then compare every byte of the
 * committed frontier. A wrong rollback can leave the greedy IDs unchanged. */
static void test_mtp(const char *path,const char *head,const char *listen,int port) {
    enum { N=48 };
    q36_engine_options opt={.model_path=path,.n_threads=12,.backend=Q36_BACKEND_VULKAN,
        .ssd_streaming=!listen,.context_size=262144,.mtp_path=head,.mtp_draft_tokens=8,
        .mtp_margin=0.001f};
    if (!listen) opt.ssd_streaming_cache_experts=q36_parse_env_u32("Q36_NC_TEST_EXPERTS",0);
    if (listen) opt.distributed=(q36_distributed_options){
        .role=Q36_DISTRIBUTED_COORDINATOR,.layers={.end=test_prefix_end(),.set=true},
        .listen_host=listen,.listen_port=port};
    q36_engine *e;
    q36_session *s;
    check(!q36_engine_open(&e,&opt) && e->nc_draft && !q36_session_create(&s,e,opt.context_size),"MTP session");
    q36_tokens t={0};
    q36_encode_chat_prompt(e,"","Write a Python function to merge two sorted lists without importing anything.",
                            Q36_THINK_NONE,&t);
    char err[256];
    int ids[N],out[8],eos=q36_token_eos(e);
    size_t bytes=NC_VOCAB*sizeof(float);
    float *ref=xmalloc(N*bytes);
    check(!q36_session_sync(s,&t,err,sizeof(err)),"MTP prompt");
    nc_gpu *g=s->runtime;
    /* Each prompt row except the last has a known successor. Compare all
     * packed keys, values, index keys and scales against scalar catchup. */
    size_t cache_bytes=(t.len-1)*NC_FP8_ROW;
    unsigned char *cache=xmalloc(cache_bytes);
    check(copy_kv(g->draft->kv[0],t.len-1,cache,false),"batched MTP cache");
    q36_session_invalidate(s);
    for (int i=0;i<t.len;i++)
        check(!q36_session_eval(s,t.v[i],err,sizeof(err)),"scalar prompt");
    void *scalar=xmalloc(cache_bytes);
    check(copy_kv(g->draft->kv[0],t.len-1,scalar,false) &&
          !memcmp(cache,scalar,cache_bytes),"batched vs scalar MTP cache");
    free(scalar);
    free(cache);
    /* Cross the first growth boundary during ordinary decode. Replay
     * the same prefix into the larger buffers before speculative decode. */
    bool grow=listen && getenv("Q36_NC_TEST_GROW");
    if (grow) {
        q36_tokens long_prompt={0},padding={0};
        q36_tokenize_text(e," The two lists are already sorted in ascending order.",&padding);
        check(padding.len && t.len<4088 && g->kv_rows==4096,"short initial KV");
        for (int i=0;i<2;i++) q36_tokens_push(&long_prompt,t.v[i]);
        for (int i=0;i<4088-t.len;i++) q36_tokens_push(&long_prompt,padding.v[i%padding.len]);
        for (int i=2;i<t.len;i++) q36_tokens_push(&long_prompt,t.v[i]);
        q36_tokens_free(&padding);
        q36_tokens_free(&t);
        t=long_prompt;
        q36_session_invalidate(s);
        check(!q36_session_sync(s,&t,err,sizeof(err)) && g->kv_rows==4096,"prefill before growth");
    }
    for (int i=0;i<N;i++) {
        ids[i]=q36_session_argmax_excluding(s,eos);
        check(!q36_session_eval(s,ids[i],err,sizeof(err)),"ordinary decode");
        const float *z=q36_session_logits(s,NULL);
        check(z!=NULL,"ordinary logits");
        memcpy(ref+i*NC_VOCAB,z,bytes);
    }
    if (grow) check(g->kv_rows==16384 && g->draft->kv_rows==16384,"target and MTP KV grew");
    q36_session_invalidate(s);
    check(!q36_session_sync(s,&t,err,sizeof(err)),"MTP replay");
    bool rewound=false;
    for (int i=0;i<N;) {
        int first=q36_session_argmax_excluding(s,eos);
        int cap=i<N/2 ? 2 : 8;
        int n=q36_session_eval_speculative_argmax_excluding(s,first,N-i,eos,out,cap,err,sizeof(err));
        check(n>0 && n<=N-i && n<=cap && !memcmp(ids+i,out,n*sizeof(int)),"MTP tokens");
        i+=n;
        const float *z=q36_session_logits(s,NULL);
        check(z && q36_session_pos(s)==t.len+i && !memcmp(ref+(i-1)*NC_VOCAB,z,bytes),"MTP logits");
        if (n>1 && !rewound) {
            unsigned before=g->bank;
            q36_tokens prefix=s->checkpoint;
            prefix.len--;
            check(nc_can_rewind(s,prefix.len) && q36_session_reusable_prefix(s,&prefix)==prefix.len,
                  "saved seed after verification");
            q36_session_rewind(s,t.len+i-1);
            z=q36_session_logits(s,NULL);
            check(g->bank==(before+g->banks-1)%g->banks && !g->undo && !g->pending &&
                  z && !memcmp(ref+(i-2)*NC_VOCAB,z,bytes),"one-token rewind logits");
            check(!q36_session_eval(s,ids[i-1],err,sizeof(err)) &&
                  !memcmp(ref+(i-1)*NC_VOCAB,q36_session_logits(s,NULL),bytes),"rewind continuation");
            uint64_t size=q36_session_payload_bytes(s);
            FILE *file=tmpfile();
            check(file && size==nc_snapshot_size(t.len+i,true,true) &&
                  !q36_session_save_payload(s,file,err,sizeof(err)) &&
                  ftello(file)==(off_t)size,"save target and shifted draft");
            check(!q36_session_eval(s,12345,err,sizeof(err)),"advance before restore");
            rewind(file);
            check(!q36_session_load_payload(s,file,size,err,sizeof(err)) &&
                  ftello(file)==(off_t)size && g->frontier==(unsigned)(t.len+i) &&
                  !g->undo && !g->pending && !memcmp(ref+(i-1)*NC_VOCAB,s->logits,bytes),
                  "restore target and shifted draft");
            /* A server with a different draft schedules the saved tokens
             * as prefill. Reading them must leave the live session intact. */
            q36_tokens replay={0};
            q36_engine *draft=e->nc_draft;
            e->nc_draft=NULL;
            rewind(file);
            check(!q36_session_restore_payload(s,file,size,&replay,err,sizeof(err)) &&
                  ftello(file)==(off_t)size && replay.len==t.len+i &&
                  q36_tokens_starts_with(&replay,&s->checkpoint) &&
                  g->frontier==(unsigned)replay.len,"defer changed MTP checkpoint");
            e->nc_draft=draft;
            q36_tokens_free(&replay);
            fclose(file);
            rewound=true;
        }
    }
    check(rewound && g->accepted && g->proposed>g->accepted,"exercise acceptance and rollback");
    if (listen) check(g->reused && !g->pending,"reuse across blocks and stop at the token limit");
    free(ref);
    q36_tokens_free(&t);
    q36_session_free(s);
    q36_engine_close(e);
}
#endif

static bool cancel(void *arg) {
    return (*(int *)arg)--==0;
}

static void test_session(const char *path) {
    q36_engine *e;
    q36_engine_options opt={.model_path=path,.backend=Q36_BACKEND_CPU,.n_threads=12};
#ifndef Q36_NO_GPU
    opt.backend=Q36_BACKEND_VULKAN;
    opt.ssd_streaming=true;
    opt.ssd_streaming_cache_experts=512;
    opt.prefill_chunk=2;
#endif
    opt.mtp_path="/nonexistent/disabled-mtp.gguf";
    opt.mtp_draft_tokens=1;
    check(!q36_engine_open(&e,&opt) && e->nc,"load NemoChonk");
    check(e->mtp_model.fd==-1 && !e->mtp_model.map && !e->nc_draft && !e->mtp_ready,
          "disabled MTP skipped");
    q36_session *s,*other;
    check(!q36_session_create(&s,e,128) && !q36_session_create(&other,e,128),"sessions");
    q36_tokens t={0},expected={0};
    q36_encode_chat_prompt(e,"Hello","Ciao!",Q36_THINK_HIGH,&t);
    q36_chat_append_message(e,&t,"assistant","Salve!");
    q36_chat_append_message(e,&t,"user","1234567");
    q36_chat_append_assistant_prefix(e,&t,Q36_THINK_HIGH);
    q36_tokenize_rendered_chat(e,"<s>[SYSTEM_PROMPT]Hello[/SYSTEM_PROMPT]"
        "[MODEL_SETTINGS]{\"reasoning_effort\": \"high\"}[/MODEL_SETTINGS]"
        "[INST]Ciao![/INST]Salve!</s>[INST]1234567[/INST]",&expected);
    check(t.len==expected.len && !memcmp(t.v,expected.v,t.len*sizeof(int)),"chat follow-up");
    const struct { q36_think_mode mode; const char *level; } cases[]={
        {Q36_THINK_MAX,"max"}, {Q36_THINK_LOW,"low"}, {Q36_THINK_HIGH,"high"},
        {Q36_THINK_XHIGH,"max"}, {Q36_THINK_MEDIUM,"high"}, {Q36_THINK_MINIMAL,"low"},
        {Q36_THINK_NONE,"low"}
    };
    for (size_t i=0;i<sizeof(cases)/sizeof(*cases);i++) {
        q36_think_mode mode=q36_think_mode_for_context(q36_model_think_mode(e,cases[i].mode),4096);
        check(!strcmp(q36_think_mode_name(mode),cases[i].mode==Q36_THINK_NONE ? "none" : cases[i].level),
              "resolved effort");
        int n=t.len;
        int shift=q36_chat_append_assistant_prefix(e,&t,mode);
        char text[256];
        snprintf(text,sizeof(text),"<s>[SYSTEM_PROMPT]Hello[/SYSTEM_PROMPT]"
            "[MODEL_SETTINGS]{\"reasoning_effort\": \"%s\"}[/MODEL_SETTINGS]"
            "[INST]Ciao![/INST]Salve!</s>[INST]1234567[/INST]",cases[i].level);
        expected.len=0;
        q36_tokenize_rendered_chat(e,text,&expected);
        check(n+shift==expected.len && t.len==expected.len &&
              !memcmp(t.v,expected.v,t.len*sizeof(int)),"switch effort in existing chat");
    }
    q36_tokens_free(&t);
    q36_tokens_free(&expected);
    int tokens[]={1,12345,12345,4321,1024,32768};
    char err[128];
    q36_session_snapshot snap={0};
    t=(q36_tokens){.v=tokens,.len=6};
    int left=2;
#ifndef Q36_NO_GPU
    left=1;
#endif
    q36_session_set_cancel(s,cancel,&left);
    check(q36_session_sync(s,&t,err,sizeof(err))==Q36_SESSION_SYNC_INTERRUPTED &&
          q36_session_pos(s)==2,"interrupted prefill");
    q36_session_set_cancel(s,NULL,NULL);
    check(!q36_session_sync(s,&t,err,sizeof(err)),"resume");
    check(!q36_session_save_snapshot(s,&snap,err,sizeof(err)) &&
          snap.len==nc_snapshot_size(t.len,opt.backend==Q36_BACKEND_VULKAN,false),"native snapshot");
    snap.len--;
    check(q36_session_load_snapshot(s,&snap,err,sizeof(err)),"reject truncated state");
    snap.len++;
    snap.ptr[sizeof(q36_payload_header)]^=1;
    check(q36_session_load_snapshot(s,&snap,err,sizeof(err)),"reject wrong model");
    snap.ptr[sizeof(q36_payload_header)]^=1;
    t.len=5;
    check(!q36_session_sync(other,&t,err,sizeof(err)) &&
          !q36_session_eval(other,tokens[5],err,sizeof(err)),"split prefill and decode");
    check(!memcmp(s->logits,other->logits,NC_VOCAB*sizeof(float)),"session isolation");
    tokens[1]++;
    check(!q36_session_sync(s,&t,err,sizeof(err)),"divergence");
    check(!q36_session_load_snapshot(s,&snap,err,sizeof(err)) &&
          !memcmp(s->logits,other->logits,NC_VOCAB*sizeof(float)),"native restore");
    q36_session_snapshot_free(&snap);
    check(!q36_session_eval(s,402,err,sizeof(err)) && !q36_session_eval(other,402,err,sizeof(err)) &&
          !memcmp(s->logits,other->logits,NC_VOCAB*sizeof(float)),"native continuation");
    q36_session_free(other);
    q36_session_free(s);
    q36_engine_close(e);
}

int main(int argc,char **argv) {
    test_image();
    test_route();
    test_delta();
    test_index();
#ifndef Q36_NO_GPU
    test_route_order();
    test_pools();
    test_eviction();
    test_fp8();
    check(argc<=5,"usage: test_nemochonk_vk [model [head] [listen_host port]]");
    if (argc==3 || argc==5) {
        test_mtp(argv[1],argv[2],argc==5 ? argv[3] : NULL,argc==5 ? atoi(argv[4]) : 0);
        puts("NemoChonk MTP: OK");
        return 0;
    }
    if (argc>1) test_logits(argv[1],argc==4 ? argv[2] : NULL,argc==4 ? atoi(argv[3]) : 0);
#endif
    if (argc>1) test_session(argv[1]);
    puts("NemoChonk: OK");
    return 0;
}
