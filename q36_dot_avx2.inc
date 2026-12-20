#if defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>

/* Accumulate four adjacent columns per lane, matching the scalar K dot.
 * Keep the Q4 minimum term independent until the horizontal reduction. */
static float q36_q4k_avx2(const q36_block_q4_k *w,const q36_block_q8_k *x,unsigned n) {
    __m256 acc=_mm256_setzero_ps();
    __m128 offset=_mm_setzero_ps();
    for (unsigned b=0;b<n/256;b++) {
        __m256i sums=_mm256_setzero_si256();
        int16_t mins[8];
        for (int j=0;j<4;j++) {
            uint8_t s0,s1,m0,m1;
            q36_get_scale_min_k4(2*j,w[b].scales,&s0,&m0);
            q36_get_scale_min_k4(2*j+1,w[b].scales,&s1,&m1);
            mins[2*j]=m0;
            mins[2*j+1]=m1;
            __m256i a=_mm256_loadu_si256((const __m256i *)(w[b].qs+32*j));
            __m256i mask=_mm256_set1_epi8(15);
            const __m256i *q=(const __m256i *)(x[b].qs+64*j);
            __m256i lo=_mm256_maddubs_epi16(_mm256_and_si256(a,mask),_mm256_loadu_si256(q));
            __m256i hi=_mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(a,4),mask),_mm256_loadu_si256(q+1));
            sums=_mm256_add_epi32(sums,_mm256_madd_epi16(lo,_mm256_set1_epi16(s0)));
            sums=_mm256_add_epi32(sums,_mm256_madd_epi16(hi,_mm256_set1_epi16(s1)));
        }
        const __m128i *bs=(const __m128i *)x[b].bsums;
        __m128i pairs=_mm_hadd_epi16(_mm_loadu_si128(bs),_mm_loadu_si128(bs+1));
        __m128i sub=_mm_madd_epi16(pairs,_mm_loadu_si128((const __m128i *)mins));
        float d=q36_f16_to_f32(w[b].d)*x[b].d;
        float m=-q36_f16_to_f32(w[b].dmin)*x[b].d;
        acc=_mm256_fmadd_ps(_mm256_set1_ps(d),_mm256_cvtepi32_ps(sums),acc);
        offset=_mm_fmadd_ps(_mm_set1_ps(m),_mm_cvtepi32_ps(sub),offset);
    }
    float lanes[8], sub[4];
    _mm256_storeu_ps(lanes,acc);
    _mm_storeu_ps(sub,offset);
    return q36_sum8(lanes)+((sub[0]+sub[2])+(sub[1]+sub[3]));
}

static inline float q36_iqs_avx2(unsigned type,const uint8_t *w,const q36_block_q8_k *x,unsigned n) {
    __m256 acc=_mm256_setzero_ps();
    const __m256i bits=_mm256_set1_epi64x(0x8040201008040201ull);
    const __m256i spread=_mm256_set_epi64x(0x0303030303030303,0x0202020202020202,0x0101010101010101,0);
    for (unsigned b=0;b<n/256;b++,w+=gguf_types[type].block_bytes) {
        const uint8_t *qs=w+2, *high=qs+64;
        __m256i sums=_mm256_setzero_si256();
        for (int j=0;j<8;j++) {
            __m256i values, scale;
            uint32_t signs;
            if (type==Q36_TENSOR_IQ2_S) {
                uint64_t codes[4];
                for (int k=0;k<4;k++)
                    codes[k]=q36_iq2s_grid[qs[j*4+k] | (((high[j]>>(2*k))&3)<<8)];
                values=_mm256_loadu_si256((const __m256i *)codes);
                memcpy(&signs,qs+32+j*4,4);
                unsigned s=high[8+j];
                scale=_mm256_set_m128i(_mm_set1_epi16(2*(s>>4)+1),_mm_set1_epi16(2*(s&15)+1));
            } else {
                __m256i ids=_mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i *)(qs+8*j)));
                unsigned s;
                if (type==Q36_TENSOR_IQ3_S) {
                    __m256i h=_mm256_sllv_epi32(_mm256_set1_epi32(high[j]),_mm256_setr_epi32(8,7,6,5,4,3,2,1));
                    ids=_mm256_or_si256(ids,_mm256_and_si256(h,_mm256_set1_epi32(256)));
                    values=_mm256_i32gather_epi32((const int *)q36_iq3s_grid,ids,4);
                    memcpy(&signs,high+8+j*4,4);
                    s=(high[40+j/2]>>(4*(j%2)))&15;
                } else {
                    uint32_t ctrl;
                    memcpy(&ctrl,high+j*4,4);
                    signs=0;
                    for (int k=0;k<4;k++) signs|=(uint32_t)q36_ksigns_iq2xs[(ctrl>>(7*k))&127]<<(8*k);
                    values=_mm256_i32gather_epi32((const int *)q36_iq3xxs_grid,ids,4);
                    s=ctrl>>28;
                }
                scale=_mm256_set1_epi16(2*s+1);
            }
            __m256i mask=_mm256_shuffle_epi8(_mm256_set1_epi32(signs),spread);
            mask=_mm256_cmpeq_epi8(_mm256_and_si256(mask,bits),bits);
            __m256i q=_mm256_loadu_si256((const __m256i *)(x[b].qs+32*j));
            q=_mm256_sub_epi8(_mm256_xor_si256(q,mask),mask);
            sums=_mm256_add_epi32(sums,_mm256_madd_epi16(_mm256_maddubs_epi16(values,q),scale));
        }
        uint16_t h;
        memcpy(&h,w,2);
        float d=q36_f16_to_f32(h)*x[b].d;
        acc=_mm256_fmadd_ps(_mm256_set1_ps(d),_mm256_cvtepi32_ps(sums),acc);
    }
    float lanes[8];
    _mm256_storeu_ps(lanes,acc);
    return q36_sum8(lanes)*(type==Q36_TENSOR_IQ2_S ? 0.125f : type==Q36_TENSOR_IQ3_XXS ? 0.25f : 1);
}
#endif
