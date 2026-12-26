/* Each row contains two heads of four 20-byte Q4_1 blocks. */
float muse_affine(bool key,uint r,uint i) {
    uint at=r*20+5*(i/32);
    vec2 dm=unpackHalf2x16(key ? k[at] : v[at]);
    at+=1+(i%16)/4;
    uint word=key ? k[at] : v[at];
    int shift=int(i%4*8+i%32/16*4);
    precise float x=dm.x*float(bitfieldExtract(word,shift,4))+dm.y;
    return x;
}
