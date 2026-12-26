layout(binding=0) writeonly buffer Output { float y[]; };
layout(binding=1) readonly buffer Query { float q[]; };
layout(binding=2) readonly buffer Key { uint k[]; };
layout(binding=3) readonly buffer Value { uint v[]; };
layout(binding=4) readonly buffer Gate { float gate[]; };
layout(push_constant) uniform Params {
    uint op, pos, ring, kt, vt, spans, span_size, n;
} p;

layout(constant_id=0) const uint layout_id=0;
/* The hybrid window shares the F16 layout. Specialize its arithmetic
 * so the compiler cannot fold the fused and unfused paths together. */
const bool window=layout_id==22 || layout_id==23;
const uint fmt=window ? (layout_id-22)*9 : layout_id;
const uint kt=fmt/3%3, vt=fmt%3;
#include "muse_affine.glsl"

#ifdef Q36_MUSE_WAVES
const uint G=1;
#else
const uint G=fmt<9 || fmt==18 || fmt==20 ? 4 : 1;
#endif
shared vec4 query[G][128];

/* Use the CPU's fused value accumulation in the hybrid F16 window.
 * Prefill and verification must round each product the same way. */
vec4 add_weight(vec4 sum,float value,vec4 weight) {
    precise vec4 next;
    if (window)
        next=fma(vec4(value),weight,sum);
    else
        next=sum+value*weight;
    return next;
}

/* The starting slot is already reduced modulo the ring size. Global
 * layers use ring=0, so subtracting the ring also works there. */
uint row(uint slot,uint h) {
    if (fmt>=20) return slot*2+h/16;
    return (slot>=p.ring ? slot-p.ring : slot)*2+h/16;
}

/* Formats 18 and 19 use the same bytes per row as Q8_0 / Q4_0.
 * Scales precede the payload. A key word holds four bytes for one lane. */
float key_at(uint r,uint i) {
    if (fmt>=20 || (kt==2 && (p.n&4u)!=0)) return muse_affine(true,r,i);
    if (fmt>=18) {
        uint a=r/2*68, b=r%2*4+i/32;
        float d=unpackHalf2x16(k[a+b/2])[b&1];
        return d*float(bitfieldExtract(int(k[a+4+b*8+i%8]),int((i/8%4)*8),8));
    }
    if (kt==0) return unpackHalf2x16(k[r*64+i/2])[i&1];
    uint b=(r*4+i/32)*(kt==1 ? 34 : 18);
    float d=unpackHalf2x16(k[b/4])[(b/2)&1];
    uint off=b+2+i%(kt==1 ? 32 : 16);
    uint word=k[off/4];
    int shift=int((off&3)*8);
    if (kt==1) return d*float(bitfieldExtract(int(word),shift,8));
    return d*float(int(bitfieldExtract(word,shift+int(i&16u)/4,4))-8);
}

/* Both channels owned by a lane share a scale and a packed word. */
vec2 value_at(uint r,uint j) {
    if (fmt>=20 || (vt==2 && (p.n&4u)!=0))
        return vec2(muse_affine(false,r,2*j),muse_affine(false,r,2*j+1));
    if (fmt>=18) {
        uint a=r/2*36, b=r%2*4+j/16;
        float d=unpackHalf2x16(v[a+b/2])[b&1];
        uint word=v[a+4+b*4+j%8/2];
        int shift=int((j%2)*16+(j/8%2)*4);
        return d*(vec2(bitfieldExtract(word,shift,4),bitfieldExtract(word,shift+8,4))-8.0);
    }
    if (vt==0) return unpackHalf2x16(v[r*64+j]);
    uint b=(r*4+j/16)*(vt==1 ? 34 : 18);
    float d=unpackHalf2x16(v[b/4])[(b/2)&1];
    uint off=b+2+2*(j%(vt==1 ? 16 : 8));
    uint word=v[off/4];
    int shift=int((off&2)*8);
    if (vt==1) return d*vec2(bitfieldExtract(int(word),shift,8),bitfieldExtract(int(word),shift+8,8));
    shift+=int(j&8u)/2;
    return d*(vec2(bitfieldExtract(word,shift,4),bitfieldExtract(word,shift+8,4))-8.0);
}
