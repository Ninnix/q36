/* Minimize reconstruction error after rounding the scale to FP16.
 * Test both polarities because Q4_0 has one more negative level.
 * sh_blk holds the input and f16_rte rounds like the CPU encoder. */
float key_error(float d, uint base) {
    float dh = unpackHalf2x16(f16_rte(d)).x;
    float inv = d != 0.0 ? float(1.0 / double(d)) : 0.0;
    double err = 0.0;
    for (uint i = 0u; i < 32u; i++) {
        precise float p = sh_blk[base + i] * inv + 8.5;
        int q = clamp(int(p), 0, 15) - 8;
        double e = double(sh_blk[base + i]) - double(dh) * double(q);
        err += e * e;
    }
    return float(err);
}
float key_fit(float d, uint base) {
    float inv = d != 0.0 ? float(1.0 / double(d)) : 0.0;
    double num = 0.0;
    int den = 0;
    for (uint i = 0u; i < 32u; i++) {
        precise float p = sh_blk[base + i] * inv + 8.5;
        int q = clamp(int(p), 0, 15) - 8;
        num += double(sh_blk[base + i]) * double(q);
        den += q * q;
    }
    return den != 0 ? float(num / double(den)) : d;
}
float key_scale(float initial, uint base) {
    precise float original = initial + (key_fit(initial, base) - initial) * 0.25;
    float best = original;
    float error = key_error(best, base);
    for (uint sign = 0u; sign < 2u; sign++) {
        float d = sign == 0u ? initial : float(-double(initial) * 8.0 / 7.0);
        for (uint pass = 0u; pass < 2u; pass++) {
            d = unpackHalf2x16(f16_rte(d)).x;
            d = key_fit(d, base);
            d = unpackHalf2x16(f16_rte(d)).x;
            float e = key_error(d, base);
            if (e < error) { error = e; best = d; }
        }
    }
    return best;
}

#ifdef Q36_Q4_SHUFFLE
double sum_block(double v) {
    [[unroll]] for (uint j=16;j>0;j>>=1)
        v+=packDouble2x32(subgroupShuffleXor(unpackDouble2x32(v),j));
    return v;
}
int sum_block(int v) {
    [[unroll]] for (uint j=16;j>0;j>>=1) v+=subgroupShuffleXor(v,j);
    return v;
}
float block_first(float v) { return subgroupShuffle(v,gl_SubgroupInvocationID&~31u); }

// Each 32-term sum has one sign. Keep the original accumulation if
// its FP64 rounding error could move the result across an F32 midpoint.
bool fit_near_midpoint(double v) {
    double radius=abs(v)*1.4210854715202004e-14LF;
    return float(v-radius)!=float(v+radius);
}
float lane_fit(float d,float v,uint lane,uint base) {
    float inv=block_first(lane==0 && d!=0 ? float(1.0LF/double(d)) : 0);
    precise float p=v*inv+8.5;
    int q=clamp(int(p),0,15)-8;
    double num=sum_block(double(v)*double(q));
    int den=sum_block(q*q);
    float fit=d;
    if (lane==0 && den!=0) {
        double f=num/double(den);
        fit=fit_near_midpoint(f) ? key_fit(d,base) : float(f);
    }
    return block_first(fit);
}
float lane_error(float d,float v,uint lane,uint base) {
    float dh=unpackHalf2x16(f16_rte(d)).x;
    float inv=block_first(lane==0 && d!=0 ? float(1.0LF/double(d)) : 0);
    precise float p=v*inv+8.5;
    int q=clamp(int(p),0,15)-8;
    double e=double(v)-double(dh)*double(q);
    double sum=sum_block(e*e);
    float error=0;
    if (lane==0) error=fit_near_midpoint(sum) ? key_error(d,base) : float(sum);
    return block_first(error);
}
float lane_scale(float initial,float v,uint lane,uint base) {
    precise float best=initial+(lane_fit(initial,v,lane,base)-initial)*0.25;
    float error=lane_error(best,v,lane,base);
    for (uint sign=0;sign<2;sign++) {
        float d=initial;
        if (sign!=0) d=block_first(lane==0 ? float(-double(initial)*8.0/7.0) : 0);
        for (uint pass=0;pass<2;pass++) {
            d=unpackHalf2x16(f16_rte(d)).x;
            d=unpackHalf2x16(f16_rte(lane_fit(d,v,lane,base))).x;
            float e=lane_error(d,v,lane,base);
            if (e<error) { error=e; best=d; }
        }
    }
    return best;
}
#endif
