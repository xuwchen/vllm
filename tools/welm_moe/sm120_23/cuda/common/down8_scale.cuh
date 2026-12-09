#include "down8_scale_table.cuh"

// high is a nonnegative BF16 peak after the NaN-aware warp reduction.
struct Down8Scale {
    float scale, inv, low;
    bool exact;
    __device__ explicit Down8Scale(float high) {
        unsigned h=max(__float_as_uint(high),0x3b000000u);
        uint4 t=down8_scale_table[(h>>16)&127u];
        unsigned shift=(h&0x7f800000u)-0x3f800000u;
        scale=__uint_as_float(t.x+shift);
        inv=__uint_as_float(t.y-shift);
        low=0.f;
        exact=true;
#if DOWN8_SCALE_MODE==2
        exact=(t.w>>31)!=0;
        inv=__uint_as_float((t.w&0x7fffffffu)-shift);
#elif DOWN8_SCALE_MODE==3
        // The low component may become subnormal for extreme row peaks.
        exact=t.z && ((t.z&0x7f800000u)<=shift) && h>=0x3f800000u;
        low=t.z?__uint_as_float(t.z-shift):0.f;
#endif
        if(h==0x7f800000u) {scale=high;inv=0.f;exact=true;}
    }
    template<bool FAST> __device__ __forceinline__ float eval(float x) const {
#if DOWN8_SCALE_MODE==2
        if(!exact)return copysignf(__fmul_rn(x,inv),x);
#elif DOWN8_SCALE_MODE==3
        if(!exact)return copysignf(__fmaf_rn(x,inv,__fmul_rn(x,low)),x);
#elif DOWN8_SCALE_MODE==4
        if(isfinite(scale))return copysignf(__fdiv_rn(x,scale),x);
#endif
        return Quotient{scale,inv}.eval<true>(x);
    }
};
