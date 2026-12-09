__device__ __forceinline__ unsigned clean_pair(unsigned v) {
    v &= 0x7fff7fffu;
    return v & __vcmpleu2(v,0x7f807f80u);
}
// The ordered magnitude bits of a finite BF16 have the same order as float.
__device__ __forceinline__ unsigned pair_max(unsigned peak, uint32_t w) {
    return __vmaxu2(peak,w & 0x7fff7fffu);
}
__device__ __forceinline__ float warp_peak(unsigned peak,const __nv_bfloat162* src) {
    unsigned hi = __reduce_max_sync(~0u,max(peak >> 16,peak & 65535u));
    if (hi <= 0x7f80u) return __uint_as_float(hi << 16);
    // Match the original fmaxf semantics if the row contains a NaN.
    float v=0;
    for (int i=threadIdx.x%32;i<384;i+=32) {
        float2 a=__bfloat1622float2(src[i]);
        v=fmaxf(v,fmaxf(fabsf(a.x),fabsf(a.y)));
    }
    for(int bit=16;bit;bit/=2) v=fmaxf(v,__shfl_xor_sync(~0u,v,bit));
    return v;
}
template<bool FAST,typename Scale>
__device__ __forceinline__ uint32_t pack_registers(uint2 w,Scale q) {
    float2 a=make_float2(q.template eval<FAST>(__uint_as_float(w.x<<16)),q.template eval<FAST>(__uint_as_float(w.x&0xffff0000u)));
    float2 b=make_float2(q.template eval<FAST>(__uint_as_float(w.y<<16)),q.template eval<FAST>(__uint_as_float(w.y&0xffff0000u)));
    return __nv_cvt_float2_to_fp8x2(a,__NV_SATFINITE,__NV_E4M3) |
           (uint32_t(__nv_cvt_float2_to_fp8x2(b,__NV_SATFINITE,__NV_E4M3))<<16);
}
__device__ __forceinline__ float load_peak_words(const __nv_bfloat162* src,int lane,uint2 (&words)[6]){
    unsigned peak=0;
    #pragma unroll
    for(int j=0;j<6;j++) {
        uint2 w=reinterpret_cast<const uint2*>(src)[32*j+lane];
        words[j]=w;
        peak=pair_max(pair_max(peak,w.x),w.y);
    }
    unsigned hi=max(peak >> 16,peak & 65535u);if(hi>0x7f80u){peak=0u;
        #pragma unroll
        for(int j=0;j<6;j++) peak=__vmaxu2(peak,__vmaxu2(clean_pair(words[j].x),clean_pair(words[j].y)));
        hi=max(peak >> 16,peak & 65535u);}hi=__reduce_max_sync(~0u,hi);return __uint_as_float(hi << 16);
}
#ifdef DOWN8_PREP_WARPS
__global__ void pack_decode8_rows(const __nv_bfloat162* x, uint32_t* packed, const int* real) {
    int route=blockIdx.x*DOWN8_PREP_WARPS+threadIdx.x/32, lane=threadIdx.x%32;
    if(real && route>=*real*8) return;
    uint2 words[6];
    float peak=load_peak_words(x+route*384,lane,words);
    float scale=fmaxf(__fdiv_rn(peak,448.f),1.f/(448*512));
    Quotient q{scale,__fdiv_rn(1.f,scale)};
    if(!lane) reinterpret_cast<float*>(packed+64*192)[route]=scale;
    #pragma unroll
    for(int j=0;j<6;j++) packed[route*192+j*32+lane]=pack_registers<true>(words[j],q);
}
#endif
