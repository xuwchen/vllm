#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cstdint>

struct Quotient {
    float scale, inv;
    template<bool FAST> __device__ __forceinline__ float eval(float x) const {
        if constexpr(!FAST)return __fdiv_rn(x,scale);
        float approx=__fmul_rn(x,inv);
        float residual=__fmaf_rn(-scale,approx,x);
        return copysignf(__fmaf_rn(residual,inv,approx),x);
    }
};
template<bool FAST,typename Scale>
__device__ __forceinline__ uint32_t pack_word(const __nv_bfloat162* p,Scale q) {
    float2 a=__bfloat1622float2(p[0]),b=__bfloat1622float2(p[1]);
    a.x=q.eval<FAST>(a.x); a.y=q.eval<FAST>(a.y);
    b.x=q.eval<FAST>(b.x); b.y=q.eval<FAST>(b.y);
    return __nv_cvt_float2_to_fp8x2(a,__NV_SATFINITE,__NV_E4M3) |
        (uint32_t(__nv_cvt_float2_to_fp8x2(b,__NV_SATFINITE,__NV_E4M3))<<16);
}
