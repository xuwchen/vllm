#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cstdint>
#include "exact_quant.cuh"

__device__ __forceinline__ void exchange(uint64_t& a,uint64_t& b){
    uint64_t hi=max(a,b),lo=min(a,b);a=hi;b=lo;
}

struct ExpertSlots { uint32_t packed[32]; };

template<bool ORDER,int MAP,typename Table> __device__ void route_row(const __nv_bfloat16* logits,int* ids,float* probs,const Table& physical){
    int lane=threadIdx.x%32;
    uint32_t four_slots=0;
    if constexpr(MAP==3 || MAP==4)four_slots=physical.packed[lane];
    float v[4],hi=-INFINITY;
    #pragma unroll
    for(int j=0;j<4;j++){v[j]=__bfloat162float(logits[4*lane+j]);hi=fmaxf(hi,v[j]);}
    for(int s=16;s;s/=2)hi=fmaxf(hi,__shfl_xor_sync(~0u,hi,s));
    #pragma unroll
    for(int j=0;j<4;j++)v[j]=expf(v[j]-hi);

    // Match the original softmax's 16 groups of eight consecutive scores.
    float total=0;
    #pragma unroll
    for(int j=0;j<4;j++)total=__fadd_rn(total,v[j]);
    #pragma unroll
    for(int j=0;j<4;j++)total=__fadd_rn(total,__shfl_xor_sync(~0u,v[j],1));
    for(int s=16;s>=2;s/=2)total=__fadd_rn(total,__shfl_xor_sync(~0u,total,s));
    total=__shfl_sync(~0u,total,0);
    float inv=__fdiv_rn(1.f,total);
    uint64_t keys[4];
    for(int j=0;j<4;j++){
        float p=__fmul_rn(v[j],inv);
        if(!(p>=0.f && p<=1.f))p=0;
        uint32_t tie=127-(4*lane+j);
        if constexpr(MAP==4)tie=(tie<<7)|((four_slots>>(8*j))&127);
        keys[j]=(uint64_t(__float_as_uint(p))<<32)|tie;
    }
    if constexpr(ORDER){
        exchange(keys[0],keys[1]);exchange(keys[2],keys[3]);exchange(keys[0],keys[2]);
        exchange(keys[1],keys[3]);exchange(keys[1],keys[2]);
    }
    int chosen=0;float saved=0,norm=0;
    #pragma unroll
    for(int rank=0;rank<8;rank++){
        uint64_t local=keys[0];
        if constexpr(!ORDER)local=max(max(keys[0],keys[1]),max(keys[2],keys[3]));
        uint32_t score=__reduce_max_sync(~0u,uint32_t(local>>32));
        uint32_t id, slot;
        if constexpr(MAP==4){
            // Logical ID dominates the physical slot when probabilities tie.
            uint32_t tag=__reduce_max_sync(~0u,uint32_t(local>>32)==score?uint32_t(local):0u);
            id=127-(tag>>7);
            slot=tag&127;
        }else{
            id=__reduce_min_sync(~0u,uint32_t(local>>32)==score?127-uint32_t(local):128);
            slot=id;
        }
        if(lane==id/4){
            if constexpr(ORDER){keys[0]=keys[1];keys[1]=keys[2];keys[2]=keys[3];keys[3]=0;}
            else{
                for(int j=0;j<4;j++)if(j==(id%4))keys[j]=0;
            }
        }
        float p=__uint_as_float(score);
        norm=__fadd_rn(norm,p);
        if(lane==rank){chosen=slot;saved=p;}
    }
    int slot=chosen;
    if constexpr(MAP==3){
        uint32_t packed=__shfl_sync(~0u,four_slots,chosen/4);
        slot=(packed>>(8*(chosen%4)))&255;
    }
    if(lane<8){
        if constexpr(MAP==1)slot=physical[chosen];
        if constexpr(MAP==2)slot=(physical.packed[chosen/4]>>(8*(chosen%4)))&255;
        ids[lane]=slot;
        probs[lane]=__fdiv_rn(saved,norm>0.f?norm:1.f);
    }
}

template<int NW,bool FAST,bool ORDER,bool TOGETHER,int MAP=0,typename Table=const int*> __global__ void warp_route(
 const __nv_bfloat162* input,const __nv_bfloat16* l,uint32_t* q,float* scale,int* ids,float* p,const __grid_constant__ Table physical=nullptr){
    int row=blockIdx.x,warp=threadIdx.x/32,lane=threadIdx.x%32;
    if((TOGETHER || blockIdx.y==1) && !warp)
        route_row<ORDER,MAP>(l+128*row,ids+8*row,p+8*row,physical);
    if(!TOGETHER && blockIdx.y)return;
    constexpr int words=512/(NW*32);
    const auto* x=input+row*1024;
    float2 a[words],b[words];
    float hi=0;
    #pragma unroll
    for(int j=0;j<words;j++){
        int i=threadIdx.x+j*NW*32;
        a[j]=__bfloat1622float2(x[2*i]);b[j]=__bfloat1622float2(x[2*i+1]);
        hi=fmaxf(hi,fmaxf(fmaxf(fabsf(a[j].x),fabsf(a[j].y)),fmaxf(fabsf(b[j].x),fabsf(b[j].y))));
    }
    for(int s=16;s;s/=2)hi=fmaxf(hi,__shfl_xor_sync(~0u,hi,s));
    __shared__ float maxima[NW];
    if(!lane)maxima[warp]=hi;
    __syncthreads();
    hi=lane<NW?maxima[lane]:0.f;
    for(int s=NW/2;s;s/=2)hi=fmaxf(hi,__shfl_xor_sync(~0u,hi,s));
    float sf=fmaxf(__fdiv_rn(__shfl_sync(~0u,hi,0),448.f),1.f/(448*512));
    Quotient quant{sf,__fdiv_rn(1.f,sf)};
    #pragma unroll
    for(int j=0;j<words;j++){
        float2 u=a[j],v=b[j];u.x=quant.eval<FAST>(u.x);u.y=quant.eval<FAST>(u.y);
        v.x=quant.eval<FAST>(v.x);v.y=quant.eval<FAST>(v.y);
        q[row*512+threadIdx.x+j*NW*32]=__nv_cvt_float2_to_fp8x2(u,__NV_SATFINITE,__NV_E4M3)|
           (uint32_t(__nv_cvt_float2_to_fp8x2(v,__NV_SATFINITE,__NV_E4M3))<<16);
    }
    if(!threadIdx.x)scale[row]=sf;
}
extern "C" int mapped_route_launch(const __nv_bfloat162* x,const __nv_bfloat16* logits,uint32_t* q,
 float* scale,int* ids,float* probabilities,const int* physical,int rows,cudaStream_t stream){
    if(rows==1 || rows>=192){
        warp_route<4,true,true,false,true><<<dim3(rows,2),128,0,stream>>>(x,logits,q,scale,ids,probabilities,physical);
    }else{
        warp_route<2,true,true,false,true><<<dim3(rows,2),64,0,stream>>>(x,logits,q,scale,ids,probabilities,physical);
    }
    return cudaGetLastError();
}
template<int Mode> int inline_launch(const __nv_bfloat162* x,const __nv_bfloat16* logits,uint32_t* q,
 float* scale,int* ids,float* probabilities,const ExpertSlots* slots,int rows,cudaStream_t stream){
    if(rows==1 || rows>=192){
        warp_route<4,true,true,false,Mode><<<dim3(rows,2),128,0,stream>>>(x,logits,q,scale,ids,probabilities,*slots);
    }else{
        warp_route<2,true,true,false,Mode><<<dim3(rows,2),64,0,stream>>>(x,logits,q,scale,ids,probabilities,*slots);
    }
    return cudaGetLastError();
}
#define INLINE_ENTRY(NAME,MODE) extern "C" int NAME(const __nv_bfloat162* x,const __nv_bfloat16* logits,uint32_t* q, \
 float* scale,int* ids,float* probabilities,const ExpertSlots* slots,int rows,cudaStream_t stream){ \
 return inline_launch<MODE>(x,logits,q,scale,ids,probabilities,slots,rows,stream); }
INLINE_ENTRY(inline_route_launch,2)
INLINE_ENTRY(shuffle_route_launch,3)

extern "C" int warp_route_launch(const __nv_bfloat162* x,const __nv_bfloat16* l,uint32_t* q,
 float* sf,int* ids,float* p,int m,int nw,int fast,int order,int together,cudaStream_t stream){
#define WR(N,F,O,T) warp_route<N,F,O,T><<<dim3(m,T?1:2),32*N,0,stream>>>(x,l,q,sf,ids,p)
#define TOG(N,F,O) if(together){WR(N,F,O,true);}else{WR(N,F,O,false);}
#define ORD(N,F) if(order){TOG(N,F,true)}else{TOG(N,F,false)}
#define FAST(N) if(fast){ORD(N,true)}else{ORD(N,false)}
    switch(nw){case 2:{FAST(2)}break;case 4:{FAST(4)}break;case 8:{FAST(8)}break;default:return -1;}
    return cudaGetLastError();
}
