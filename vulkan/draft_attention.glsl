// The two RoPE halves share a lane. Cache one packed key and one packed value
// per lane, so a wave can read a complete attention head in two transactions.
void rotateHead(uint lane,uint head,uint token) {
    uint offset=(token*p.n+head)*128;
    float lo=b[offset+lane],hi=b[offset+lane+64];
    float scale=inversesqrt(subgroupAdd(lo*lo+hi*hi)/128.0+DRAFT_EPS);
    lo*=scale*c[lane];
    hi*=scale*c[lane+64];
    float phase=float(p.pos+token)*pow(DRAFT_THETA,-float(lane)/64.0);
    vec2 key=vec2(lo*cos(phase)-hi*sin(phase),hi*cos(phase)+lo*sin(phase));
    if (p.op==1) {
        a[offset+lane]=key.x;
        a[offset+lane+64]=key.y;
    } else {
        uint dst=(((p.pos+token)%p.cap)*8+head)*128+lane;
        a[dst]=uintBitsToFloat(packHalf2x16(key));
        a[dst+64]=uintBitsToFloat(packHalf2x16(vec2(d[offset+lane],d[offset+lane+64])));
    }
}

void attentionTile(uint lane,uint tile,uint head,uint token) {
    uint start=p.pos>p.window ? p.pos-p.window : 0;
    uint end=min(p.pos+p.nt,start+(tile+1)*64);
    uint at=(token*DRAFT_HEADS+head)*128+lane;
    vec2 query=vec2(b[at],b[at+64]);
    float maxScore=-1e30,total=0;
    vec2 acc=vec2(0);
    for (uint i=start+tile*64;i<end;i++) {
        uint idx=((i%p.cap)*8+head/(DRAFT_HEADS/8))*128+lane;
        float score=subgroupAdd(dot(query,unpackHalf2x16(floatBitsToUint(c[idx]))))*0.08838834765;
        float nextMax=max(maxScore,score),oldWeight=exp(maxScore-nextMax),weight=exp(score-nextMax);
        acc=acc*oldWeight+unpackHalf2x16(floatBitsToUint(c[idx+64]))*weight;
        total=total*oldWeight+weight;
        maxScore=nextMax;
    }
    uint dst=((token*DRAFT_HEADS+head)*p.k+tile)*130;
    a[dst+lane]=acc.x;
    a[dst+lane+64]=acc.y;
    if (lane==0) { a[dst+128]=maxScore; a[dst+129]=total; }
}

void finishAttention(uint lane,uint head,uint token) {
    float maxScore=-1e30,total=0;
    vec2 acc=vec2(0);
    for (uint tile=0;tile<p.k;tile++) {
        uint src=((token*DRAFT_HEADS+head)*p.k+tile)*130;
        float score=b[src+128],nextMax=max(maxScore,score);
        float oldWeight=exp(maxScore-nextMax),weight=exp(score-nextMax);
        acc=acc*oldWeight+vec2(b[src+lane],b[src+lane+64])*weight;
        total=total*oldWeight+b[src+129]*weight;
        maxScore=nextMax;
    }
    uint dst=(token*DRAFT_HEADS+head)*128+lane;
    a[dst]=acc.x/total;
    a[dst+64]=acc.y/total;
}
