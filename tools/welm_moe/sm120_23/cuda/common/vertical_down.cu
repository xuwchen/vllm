#include "vertical_mma.cu"
#include <cuda_fp8.h>

// Quantize each routed BF16 row with the same E4M3 floor and RN divisions as vLLM.
template<int NW> __device__ __forceinline__ float quantize_row(
 const __nv_bfloat16* x,uint32_t* buffer,float* partial){
    float largest=0;
    for(int k=threadIdx.x;k<768;k+=NW*32)largest=fmaxf(largest,fabsf(__bfloat162float(x[k])));
    for(int bit=16;bit;bit/=2)largest=fmaxf(largest,__shfl_xor_sync(~0u,largest,bit));
    if(threadIdx.x%32==0)partial[threadIdx.x/32]=largest;
    __syncthreads();
    if(threadIdx.x<32){
        largest=threadIdx.x<NW?partial[threadIdx.x]:0.f;
        for(int bit=16;bit;bit/=2)largest=fmaxf(largest,__shfl_xor_sync(~0u,largest,bit));
        if(!threadIdx.x)partial[0]=fmaxf(__fdiv_rn(largest,448.f),1.f/(448*512));
    }
    __syncthreads();
    const float scale=partial[0];
    for(int k=threadIdx.x;k<192;k+=NW*32){
        const __nv_bfloat162* src=reinterpret_cast<const __nv_bfloat162*>(x+4*k);
        float2 a=__bfloat1622float2(src[0]),b=__bfloat1622float2(src[1]);
        a.x=__fdiv_rn(a.x,scale);a.y=__fdiv_rn(a.y,scale);
        b.x=__fdiv_rn(b.x,scale);b.y=__fdiv_rn(b.y,scale);
        buffer[k]=__nv_cvt_float2_to_fp8x2(a,__NV_SATFINITE,__NV_E4M3)|
            (static_cast<uint32_t>(__nv_cvt_float2_to_fp8x2(b,__NV_SATFINITE,__NV_E4M3))<<16);
    }
    __syncthreads();
    return scale;
}

template<int NW,int SPLIT,bool COMP,bool INLINE> __global__ void down_vertical(
 const void* x,const uint2* data,const uint2* plane,const int* ids,const float* prob,
 const float* xs,const float* ws,__nv_bfloat16* y) {
    constexpr int N=2048,K=768;
    int lane=threadIdx.x%32,warp=threadIdx.x/32,which=warp%SPLIT;
    int tile=blockIdx.x*(NW/SPLIT)+warp/SPLIT,r=blockIdx.y,e=ids[r];
    __shared__ uint32_t input[INLINE?192:1];
    __shared__ float partial[NW];
    const uint32_t* q;float sf;
    if constexpr(INLINE){
        sf=quantize_row<NW>(reinterpret_cast<const __nv_bfloat16*>(x)+r*K,input,partial);q=input;
    } else {
        sf=xs[r];q=reinterpret_cast<const uint32_t*>(x)+r*K/4;
    }
    float a[4]={};int base=(e*(N/8)+tile)*3;
    #pragma unroll
    for(int g=which;g<3;g+=SPLIT){
        uint2 w[8];get8<COMP,true>(data,plane,base+g,lane,w);
        #pragma unroll
        for(int j=0;j<8;j++){int i=8*(g*8+j)+(lane&3);product(a,q[i],q[i+4],w[j]);}
    }
    __shared__ float sm[NW][8];
    if constexpr(SPLIT>1){
        if(lane<4){sm[warp][2*lane]=a[0];sm[warp][2*lane+1]=a[1];}
        __syncthreads();
    }
    if(which==0 && lane<4){
        #pragma unroll
        for(int j=0;j<2;j++){
            int c=tile*8+2*lane+j;float z=a[j];
            if constexpr(SPLIT>1){
                z=0;
                #pragma unroll
                for(int t=0;t<SPLIT;t++)z+=sm[warp+t][2*lane+j];
            }
            y[r*N+c]=__float2bfloat16(z*sf*ws[e*N+c]*prob[r]);
        }
    }
}
extern "C" int down_launch(const void* x,const uint2* data,const uint2* plane,const int* ids,
 const float* prob,const float* xs,const float* ws,__nv_bfloat16* y,int routes,int nw,int split,int comp,
 int inl,cudaStream_t stream) {
#define DOWN(N,S,C,I) down_vertical<N,S,C,I><<<dim3(256/(N/S),routes),32*N,0,stream>>>(x,data,plane,ids,prob,xs,ws,y)
#define DENSE_OR_COMP(N,S,I) if(comp){DOWN(N,S,true,I);}else{DOWN(N,S,false,I);}
#define WHICH(N,S) if(inl){DENSE_OR_COMP(N,S,true)}else{DENSE_OR_COMP(N,S,false)}
    if(split==1){
        switch(nw){case 2:{WHICH(2,1)}break;case 4:{WHICH(4,1)}break;case 8:{WHICH(8,1)}break;default:return -1;}
    }else{
        switch(nw){case 3:{WHICH(3,3)}break;case 6:{WHICH(6,3)}break;case 12:{WHICH(12,3)}break;default:return -1;}
    }
    return cudaGetLastError();
}
