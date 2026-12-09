#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cstdint>
#include "exact_quant.cuh"

template<int W,int ROWS> __global__ void token_quant(const __nv_bfloat162* x,
 uint32_t* out,float* scales){
    constexpr int threads=W*32, repeats=(192+threads-1)/threads;
    int lane=threadIdx.x%32, local=threadIdx.x%threads, group=threadIdx.x/threads;
    int row=blockIdx.x*ROWS+group;
    __nv_bfloat162 a[repeats],b[repeats];float high=0;
    #pragma unroll
    for(int j=0;j<repeats;j++){
        int word=j*threads+local;
        if(word<192){
            a[j]=x[row*384+word*2];b[j]=x[row*384+word*2+1];
            float2 u=__bfloat1622float2(a[j]),v=__bfloat1622float2(b[j]);
            high=fmaxf(high,fmaxf(fmaxf(fabsf(u.x),fabsf(u.y)),fmaxf(fabsf(v.x),fabsf(v.y))));
        }
    }
    for(int s=16;s;s/=2)high=fmaxf(high,__shfl_xor_sync(~0u,high,s));
    if constexpr(W>1){
        __shared__ float highest[ROWS][W];
        if(!lane)highest[group][local/32]=high;
        __syncthreads();
        high=lane<W?highest[group][lane]:0.f;
        for(int s=W/2;s;s/=2)high=fmaxf(high,__shfl_xor_sync(~0u,high,s));
        high=__shfl_sync(~0u,high,0);
    }
    float sf=fmaxf(__fdiv_rn(high,448.f),1.f/(448*512));
    if(!local)scales[row]=sf;
    Quotient q{sf,__fdiv_rn(1.f,sf)};
    #pragma unroll
    for(int j=0;j<repeats;j++){
        int word=j*threads+local;
        if(word<192){
            float2 u=__bfloat1622float2(a[j]),v=__bfloat1622float2(b[j]);
            u.x=q.eval<true>(u.x);u.y=q.eval<true>(u.y);v.x=q.eval<true>(v.x);v.y=q.eval<true>(v.y);
            out[row*192+word]=__nv_cvt_float2_to_fp8x2(u,__NV_SATFINITE,__NV_E4M3)|
                (uint32_t(__nv_cvt_float2_to_fp8x2(v,__NV_SATFINITE,__NV_E4M3))<<16);
        }
    }
}
extern "C" int token_quant_launch(const __nv_bfloat162* x,uint32_t* q,float* sf,int rows,int warps,int per_cta,cudaStream_t stream){
#define RUNQ(W,R) token_quant<W,R><<<rows/R,32*W*R,0,stream>>>(x,q,sf)
#define RSEL(W) if(per_cta==1){RUNQ(W,1);}else if(per_cta==2){RUNQ(W,2);}else{RUNQ(W,4);}
    switch(warps){case 1:{RSEL(1)}break;case 2:{RSEL(2)}break;case 4:{RSEL(4)}break;default:return -1;}
    return cudaGetLastError();
}

template<int PACK> struct alignas(2*PACK) Vector { __nv_bfloat16 vals[PACK]; };
template<int PACK,int ORDER> __global__ void vector_sum(const Vector<PACK>* x,Vector<PACK>* y,const int* real){
    constexpr int stride=2048/PACK;
    int row=blockIdx.y, idx=blockIdx.x*blockDim.x+threadIdx.x;
    Vector<PACK> output{};
    if(row<*real){
        Vector<PACK> vals[8];
        #pragma unroll
        for(int i=0;i<8;i++)vals[i]=x[(row*8+i)*stride+idx];
        #pragma unroll
        for(int j=0;j<PACK;j++){
            float v[8];
            #pragma unroll
            for(int i=0;i<8;i++)v[i]=__bfloat162float(vals[i].vals[j]);
            float s;
            if constexpr(ORDER==0)s=((v[0]+v[4])+(v[2]+v[6]))+((v[1]+v[5])+(v[3]+v[7]));
            else if constexpr(ORDER==1)s=((v[0]+v[1])+(v[2]+v[3]))+((v[4]+v[5])+(v[6]+v[7]));
            else if constexpr(ORDER==3)s=((v[0]+v[1])+(v[4]+v[5]))+((v[2]+v[3])+(v[6]+v[7]));
            else {s=0.f;for(int i=0;i<8;i++)s+=v[i];}
            output.vals[j]=__float2bfloat16(s);
        }
    }
    y[row*stride+idx]=output;
}
extern "C" int vector_sum_launch(const void* x,void* y,const int* real,int m,int pack,int threads,int order,cudaStream_t stream){
#define RUNSUM(P,O) vector_sum<P,O><<<dim3(2048/(P*threads),m),threads,0,stream>>>(static_cast<const Vector<P>*>(x),static_cast<Vector<P>*>(y),real)
#define ORDER(P) if(order==0){RUNSUM(P,0);}else if(order==1){RUNSUM(P,1);}else if(order==2){RUNSUM(P,2);}else{RUNSUM(P,3);}
    switch(pack){case 1:{ORDER(1)}break;case 2:{ORDER(2)}break;case 4:{ORDER(4)}break;case 8:{ORDER(8)}break;default:return -1;}
    return cudaGetLastError();
}
