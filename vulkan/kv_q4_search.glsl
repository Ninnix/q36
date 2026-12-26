/* Each group of 32 lanes tries 27 scales for one value block.
 * From 7.75 onward try both signs since only one has an eighth level.
 * Keep the order identical to the CPU for ties. */
shared double value_dot[gl_WorkGroupSize.x];
shared int value_len[gl_WorkGroupSize.x];

float value_gain(uint lane,float peak) {
    uint j=lane<7 ? lane : 7+(lane-7)/2;
    float a=6.0+0.25*float(j);
    float gain=peak==0.0 ? 0.0 : float(double(a)/double(peak));
    return lane>7 && (lane&1u)==0 ? gain : -gain;
}

int value_code(float x,float gain) {
    precise float p=x*gain+8.5;
    return clamp(int(p),0,15);
}

/* Lane zero returns the gain used to choose the codes and the scale
 * to store with them. The caller publishes both before packing. */
vec2 value_fit(uint lid,uint base,double projection) {
    uint lane=lid-base;
    float peak=0.0;
    for (uint j=0;j<32;j++) {
        float x=value_at(base+j);
        if (abs(x)>abs(peak)) peak=x;
    }
    float gain=value_gain(lane,peak);
    precise double dot=0,xx=0;
    int len=0;
    for (uint j=0;j<32;j++) {
        float x=value_at(base+j);
        int q=value_code(x,gain)-8;
        dot+=double(x)*q;
        len+=q*q;
        xx+=double(x)*x;
    }
    value_dot[lid]=dot;
    value_len[lid]=len;
    barrier();
    if (lane!=0) return vec2(0);
    double xq=0;
    int qq=1;
    uint winner=0;
    for (uint j=0;j<27;j++) {
        double c=value_dot[base+j];
        int l=value_len[base+j];
        if (c*c*qq>xq*xq*l) {
            winner=j;
            xq=c;
            qq=l;
        }
    }
    float d=xq==0 ? uintBitsToFloat(0x80000000u) :
            float((1-projection)*(xq/qq)+projection*(xx/xq));
    return vec2(value_gain(winner,peak),d);
}
