#include "vertical_mma.cu"
#include "exact_quant.cuh"
#ifdef DOWN8_QUANT
#include "down8_quant.cuh"
#define warp_sum down8_warp_sum
#endif

__global__ void compare_quotients(unsigned long long* stats) {
    unsigned m=blockIdx.x;
    float hi=__uint_as_float(m<<16);
    float scale=fmaxf(__fdiv_rn(hi,448.f),1.f/(448.f*512));
    Quotient q{scale,__fdiv_rn(1.f,scale)};
    unsigned bad=0, simple_bad=0, seen=0;
    for(unsigned i=threadIdx.x;i<=m;i+=blockDim.x){
        float x=__uint_as_float(i<<16);
        for(int sign=0;sign<2;sign++){
            float value=sign?-x:x;
            auto ref=__nv_cvt_float_to_fp8(q.eval<false>(value),__NV_SATFINITE,__NV_E4M3);
            auto fast=__nv_cvt_float_to_fp8(q.eval<true>(value),__NV_SATFINITE,__NV_E4M3);
            auto simple=__nv_cvt_float_to_fp8(__fmul_rn(value,q.inv),__NV_SATFINITE,__NV_E4M3);
            bad+=ref!=fast;simple_bad+=ref!=simple;seen++;
        }
    }
    for(int k=16;k;k/=2){
        bad+=__shfl_down_sync(~0u,bad,k);simple_bad+=__shfl_down_sync(~0u,simple_bad,k);seen+=__shfl_down_sync(~0u,seen,k);
    }
    if(threadIdx.x%32==0){
        if(bad)atomicAdd(stats,(unsigned long long)bad);
        if(simple_bad)atomicAdd(stats+1,(unsigned long long)simple_bad);
        atomicAdd(stats+2,(unsigned long long)seen);
    }
}
extern "C" int validate_quotient(unsigned long long* stats,cudaStream_t stream){
    compare_quotients<<<0x7f80,256,0,stream>>>(stats);
    return cudaGetLastError();
}

template<int NT,int SP,bool FAST> __global__ void warp_sum(const __nv_bfloat162* x,
 const uint2* data,const uint2* mask,const int* ids,const float* prob,const float* ws,
 __nv_bfloat16* out,const int* real) {
    int row=blockIdx.y;
    if(real && row>=*real)return;
    int warp=threadIdx.x/32,lane=threadIdx.x%32,route=8*row+warp/SP,part=warp%SP;
#ifdef DOWN8_PREP_WARPS
    const uint32_t* packed=reinterpret_cast<const uint32_t*>(x);
    float scale=reinterpret_cast<const float*>(packed+64*192)[route];
    Quotient q{scale,0};
#else
    const __nv_bfloat162* src=x+route*384;
#if defined(DOWN8_QUANT) && !defined(DOWN8_ORIGINAL_PEAK)
    uint2 words[6];
    float high=load_peak_words(src,lane,words);
#else
    float high=0;
    #pragma unroll
    for(int i=lane;i<384;i+=32){
        float2 v=__bfloat1622float2(src[i]);high=fmaxf(high,fmaxf(fabsf(v.x),fabsf(v.y)));
    }
    for(int bit=16;bit;bit/=2)high=fmaxf(high,__shfl_xor_sync(~0u,high,bit));
#endif
    float scale=fmaxf(__fdiv_rn(high,448.f),1.f/(448*512));
    Quotient q{scale,__fdiv_rn(1.f,scale)};
#endif
    float accum[NT][4]={};
    int tile=blockIdx.x*NT,e=ids[route];
    #pragma unroll
    for(int group=part;group<3;group+=SP){
        // Two words per lane cover an entire 256-column K fragment. Lanes
        // exchange the quantized words in the order required by the MMA.
#ifdef DOWN8_PREP_WARPS
        uint32_t x0=packed[route*192+group*64+lane], x1=packed[route*192+group*64+32+lane];
#elif defined(DOWN8_REGISTERS)
        uint32_t x0=pack_registers<FAST>(words[2*group],q);
        uint32_t x1=pack_registers<FAST>(words[2*group+1],q);
#else
        uint32_t x0=pack_word<FAST>(src+2*(group*64+lane),q);
        uint32_t x1=pack_word<FAST>(src+2*(group*64+32+lane),q);
#endif
        uint32_t a[8],b[8];
        #pragma unroll
        for(int j=0;j<8;j++){
            int owner=(j%4)*8+(lane%4);
            a[j]=__shfl_sync(~0u,j<4?x0:x1,owner);
            b[j]=__shfl_sync(~0u,j<4?x0:x1,owner+4);
        }
        #pragma unroll
        for(int n=0;n<NT;n++){
            uint2 w[8];get8<true,true>(data,mask,(e*256+tile+n)*3+group,lane,w);
            #pragma unroll
            for(int j=0;j<8;j++)product(accum[n],a[j],b[j],w[j]);
        }
    }
    __shared__ float partial[8*SP][NT*8];
    if(lane<4){
        for(int n=0;n<NT;n++)for(int j=0;j<2;j++){
            int c=8*n+2*lane+j;float value=accum[n][j];
            if constexpr(SP==1)value=__bfloat162float(__float2bfloat16(value*q.scale*ws[e*2048+tile*8+c]*prob[route]));
            partial[warp][c]=value;
        }
    }
    __syncthreads();
    if constexpr(SP>1){
        if(!part && lane<4)for(int n=0;n<NT;n++)for(int j=0;j<2;j++){
            int c=n*8+2*lane+j;float value=0;
            for(int k=0;k<SP;k++)value+=partial[warp+k][c];
            partial[warp][c]=__bfloat162float(__float2bfloat16(value*q.scale*ws[e*2048+tile*8+c]*prob[route]));
        }
        __syncthreads();
    }
    if(threadIdx.x<NT*8){
        int c=threadIdx.x;
        float a=partial[0][c]+partial[4*SP][c],b=partial[SP][c]+partial[5*SP][c];
        float d=partial[2*SP][c]+partial[6*SP][c],f=partial[3*SP][c]+partial[7*SP][c];
        out[row*2048+tile*8+c]=__float2bfloat16((a+d)+(b+f));
    }
}
#ifdef DOWN8_QUANT
#ifdef DOWN8_MIXED_PAIRS
template<int PAIRS> __global__ void down8_warp_sum_mixed(const __nv_bfloat162* x,const uint2* data,
 const uint2* mask,const int* ids,const float* prob,const float* ws,__nv_bfloat16* out,const int* real) {
    int block=blockIdx.x;
    // Both paths cover the same 256 tiles; at most one runs in each CTA.
#ifdef DOWN8_SHORT_FIRST
    constexpr int singles=256-2*PAIRS;
    if(block<singles)
        down_tile_body<1,1,true>(block,x,data,mask,ids,prob,ws,out,real);
    else
        down_tile_body<2,1,true>(singles/2+block-singles,x,data,mask,ids,prob,ws,out,real);
#else
    if(block<PAIRS)
        down_tile_body<2,1,true>(block,x,data,mask,ids,prob,ws,out,real);
    else
        down_tile_body<1,1,true>(PAIRS+block,x,data,mask,ids,prob,ws,out,real);
#endif
}
#endif
extern "C" int down8_launch(const __nv_bfloat162* x,const uint2* data,const uint2* mask,
 const int* ids,const float* prob,const float* ws,__nv_bfloat16* out,const int* real,
 uint32_t* work,cudaStream_t stream) {
#ifdef DOWN8_PREP_WARPS
    pack_decode8_rows<<<64/DOWN8_PREP_WARPS,32*DOWN8_PREP_WARPS,0,stream>>>(x,work,real);
    x=reinterpret_cast<const __nv_bfloat162*>(work);
#endif
#ifdef DOWN8_MIXED_PAIRS
    down8_warp_sum_mixed<DOWN8_MIXED_PAIRS><<<dim3(256-DOWN8_MIXED_PAIRS,8),256,0,stream>>>(x,data,mask,ids,prob,ws,out,real);
#else
    warp_sum<DOWN8_TILES,1,true><<<dim3(256/DOWN8_TILES,8),256,0,stream>>>(x,data,mask,ids,prob,ws,out,real);
#endif
    return cudaGetLastError();
}
#else
extern "C" int warp_sum_launch(const __nv_bfloat162* x,const uint2* data,const uint2* mask,
 const int* ids,const float* prob,const float* ws,__nv_bfloat16* out,const int* real,
 int rows,int nt,int splits,int fast,cudaStream_t s) {
#define START(N,S,F) warp_sum<N,S,F><<<dim3(256/N,rows),S*256,0,s>>>(x,data,mask,ids,prob,ws,out,real)
#define QR(N,S) if(fast){START(N,S,true);}else{START(N,S,false);}
#define PARTS(N) if(splits==1){QR(N,1)}else if(splits==2){QR(N,2)}else{QR(N,3)}
    switch(nt){case 1:{PARTS(1)}break;case 2:{PARTS(2)}break;case 4:{PARTS(4)}break;case 8:{PARTS(8)}break;default:return -1;}
    return cudaGetLastError();
}
#endif
