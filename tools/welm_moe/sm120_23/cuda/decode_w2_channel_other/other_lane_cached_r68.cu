#include "../common/vertical_mma.cu"
#include "../common/down8_cache_read.cuh"
#include "../common/exact_quant.cuh"
#include "down8_quant.cuh"
#ifdef DOWN8_SCALE_MODE
#include "../common/down8_scale.cuh"
#endif
#ifndef DOWN_GRAPH_ROWS
#define DOWN_GRAPH_ROWS 8
#endif
#ifndef DOWN_PAIR_FAST
#define DOWN_PAIR_FAST true
#endif
#ifndef DOWN8_COL_GROUPS
#define DOWN8_COL_GROUPS 1
#endif
#ifndef DOWN8_ROW_GROUPS
#define DOWN8_ROW_GROUPS 1
#endif

// Assign (0,4), (1,5), (2,6), (3,7) to individual warps so their first
// BF16-rounded pair sums stay in registers. Preserve the service's reduction tree.
template<int NT>
__device__ __forceinline__ void expert_value(const __nv_bfloat162* src,const uint2* data,
        const uint2* mask,int e,int tile,const float* ws,float prob,float (&value)[NT][2]
#ifdef DOWN_PAIR_STAGED
        , const uint32_t* packed, float scale
#endif
        ) {
    int lane=threadIdx.x%32;
#ifndef DOWN_PAIR_STAGED
#ifdef DOWN8_PAIR_FLOAT
    float high=0;
    #pragma unroll
    for(int j=lane;j<384;j+=32){
        float2 v=__bfloat1622float2(src[j]);
        high=fmaxf(high,fmaxf(fabsf(v.x),fabsf(v.y)));
    }
    for(int bit=16;bit;bit/=2)high=fmaxf(high,__shfl_xor_sync(~0u,high,bit));
#else
    uint2 words[6];
    float high=load_peak_words(src,lane,words);
#endif
    #ifdef DOWN8_SCALE_MODE
    Down8Scale q(high);
    float scale=q.scale;
    #else
    float scale=fmaxf(__fdiv_rn(high,448.f),1.f/(448*512));
    Quotient q{scale,__fdiv_rn(1.f,scale)};
    #endif
#endif
    float accum[NT][4]={};
    #pragma unroll
    for(int k=0;k<3;k++){
#ifdef DOWN_PAIR_STAGED
        uint32_t lo=packed[64*k+lane], hi=packed[64*k+32+lane];
#elif defined(DOWN8_PAIR_FLOAT)
        uint32_t lo=pack_word<DOWN_PAIR_FAST>(src+2*(64*k+lane),q);
        uint32_t hi=pack_word<DOWN_PAIR_FAST>(src+2*(64*k+32+lane),q);
#else
        uint32_t lo=pack_registers<DOWN_PAIR_FAST>(words[2*k],q), hi=pack_registers<DOWN_PAIR_FAST>(words[2*k+1],q);
#endif
        uint32_t a[8],b[8];
        #pragma unroll
        for(int j=0;j<8;j++){
            int owner=8*(j%4)+lane%4;
            a[j]=__shfl_sync(~0u,j<4?lo:hi,owner);
            b[j]=__shfl_sync(~0u,j<4?lo:hi,owner+4);
        }
        #pragma unroll
        for(int n=0;n<NT;n++){
            uint2 w[8]; decode_down_packet(data,mask,(e*256+tile+n)*3+k,lane,w);
            #pragma unroll
            for(int j=0;j<8;j++) product(accum[n],a[j],b[j],w[j]);
        }
    }
    if(lane<4){
        #pragma unroll
        for(int n=0;n<NT;n++)
            for(int j=0;j<2;j++){
                int c=(tile+n)*8+2*lane+j;
                value[n][j]=__bfloat162float(__float2bfloat16(accum[n][j]*scale*ws[e*2048+c]*prob));
            }
    }
}

#ifdef DOWN_ROW_ADAPTIVE
template<int NT,int WARPS,int COLS>
__device__ __forceinline__ void down_pairs_body
#else
template<int NT,int WARPS>
__global__ void down8_warp_sum_ch_other_lane_cached_r68
#endif
(const __nv_bfloat162* x,const uint2* data,const uint2* mask,
 const int* ids,const float* probs,const float* ws,__nv_bfloat16* out,const int* real){
#ifndef DOWN_ROW_ADAPTIVE
    constexpr int COLS=DOWN8_COL_GROUPS;
#endif
    int group=threadIdx.x/(32*WARPS), warp=threadIdx.x/32%WARPS, lane=threadIdx.x%32;
    int first_row=blockIdx.y*DOWN8_ROW_GROUPS, row=first_row+group/COLS;
    int tile=(blockIdx.x*COLS+group%COLS)*NT;
#ifdef DOWN8_GRID_WIDTH
    static_assert(NT==1 && COLS==1 && DOWN8_ROW_GROUPS==1 && DOWN_GRAPH_ROWS==8);
    constexpr int stripes=256/DOWN8_GRID_WIDTH;
    first_row=(blockIdx.z/stripes)*DOWN8_GRID_ROWS+blockIdx.y;
    row=first_row;
    tile=(blockIdx.z%stripes)*DOWN8_GRID_WIDTH+blockIdx.x;
#endif
    int rows=real?*real:DOWN_GRAPH_ROWS;
    if(first_row>=rows)return;
#ifdef DOWN_PAIR_STAGED
    // Quantize each route once per CTA. Output tile groups consume the same FP8 row.
    static_assert(DOWN8_ROW_GROUPS==1);
    __shared__ uint32_t packed[8][192];
    __shared__ float scales[8];
    for (int route=threadIdx.x/32; route<8; route+=blockDim.x/32) {
        uint2 words[6];
        float peak=load_peak_words(x+(row*8+route)*384,lane,words);
        float scale=fmaxf(__fdiv_rn(peak,448.f),1.f/(448*512));
        Quotient quotient{scale,__fdiv_rn(1.f,scale)};
        if (!lane) scales[route]=scale;
        #pragma unroll
        for (int j=0;j<6;j++)
            packed[route][32*j+lane]=pack_registers<DOWN_PAIR_FAST>(words[j],quotient);
    }
    __syncthreads();
#endif
    float reduced[NT][2]={}, odd_pairs[NT][2]={};
    if(DOWN8_ROW_GROUPS==1 || row<rows){
    #pragma unroll
    for(int p=warp;p<4;p+=WARPS){
        float a[NT][2],b[NT][2];
        int r=row*8+p;
        expert_value<NT>(x+r*384,data,mask,ids[r],tile,ws,probs[r],a
#ifdef DOWN_PAIR_STAGED
                         ,packed[r%8],scales[r%8]
#endif
                         );
        r+=4;
        expert_value<NT>(x+r*384,data,mask,ids[r],tile,ws,probs[r],b
#ifdef DOWN_PAIR_STAGED
                         ,packed[r%8],scales[r%8]
#endif
                         );
        if(lane<4)
            for(int n=0;n<NT;n++)
                for(int j=0;j<2;j++){
                    float pair=a[n][j]+b[n][j];
                    if constexpr (WARPS==1) {
                        if (p==0) reduced[n][j]=pair;
                        if (p==1) odd_pairs[n][j]=pair;
                        if (p==2) reduced[n][j]+=pair;
                        if (p==3) odd_pairs[n][j]+=pair;
                    } else {
                        reduced[n][j]=(p==warp)?pair:reduced[n][j]+pair;
                    }
                }
    }
    }
    if constexpr (WARPS==1) {
        if (lane<4 && row<rows) {
            #pragma unroll
            for(int n=0;n<NT;n++)
                for(int j=0;j<2;j++)
                    out[row*2048+(tile+n)*8+2*lane+j]=__float2bfloat16(reduced[n][j]+odd_pairs[n][j]);
        }
        return;
    }
    __shared__ float storage[DOWN8_ROW_GROUPS*COLS][WARPS][NT*8];
    auto& partial=storage[group];
    if(lane<4)
        for(int n=0;n<NT;n++)
            for(int j=0;j<2;j++) partial[warp][8*n+2*lane+j]=reduced[n][j];
    __syncthreads();
    int c=threadIdx.x%(32*WARPS);
    if(c<NT*8 && (DOWN8_ROW_GROUPS==1 || row<rows)){
        float even=partial[0][c], odd=partial[1][c];
        if constexpr(WARPS==4){even+=partial[2][c];odd+=partial[3][c];}
        out[row*2048+8*tile+c]=__float2bfloat16(even+odd);
    }
}

#ifdef DOWN_ROW_ADAPTIVE
// Both branches use 128 threads. In a full graph two independent warp pairs
// each compute a tile; with padding all four warps cooperate on one tile.
__global__ void down8_warp_sum_adaptive(const __nv_bfloat162* x,const uint2* data,
 const uint2* mask,const int* ids,const float* prob,const float* ws,
 __nv_bfloat16* out,const int* real) {
    if (real && *real<4) {
        down_pairs_body<1,4,1>(x,data,mask,ids,prob,ws,out,real);
    } else if (blockIdx.x<128) {
        down_pairs_body<1,2,2>(x,data,mask,ids,prob,ws,out,real);
    }
}
#endif

extern "C" int down8_launch(const __nv_bfloat162* x,const uint2* data,const uint2* mask,
 const int* ids,const float* prob,const float* ws,__nv_bfloat16* out,const int* real,
 uint32_t*,cudaStream_t stream){
#ifdef DOWN_ROW_ADAPTIVE
    down8_warp_sum_adaptive<<<dim3(256,4),128,0,stream>>>(x,data,mask,ids,prob,ws,out,real);
#else
#ifdef DOWN8_GRID_WIDTH
    const dim3 grid(DOWN8_GRID_WIDTH,DOWN8_GRID_ROWS,2048/(DOWN8_GRID_WIDTH*DOWN8_GRID_ROWS));
    constexpr unsigned reservation=DOWN8_GRID_SMEM;
#else
    const dim3 grid(256/(DOWN8_TILES*DOWN8_COL_GROUPS),DOWN_GRAPH_ROWS/DOWN8_ROW_GROUPS);
    constexpr unsigned reservation=0;
#endif
    down8_warp_sum_ch_other_lane_cached_r68<DOWN8_TILES,DOWN8_WARPS><<<grid,32*DOWN8_WARPS*DOWN8_COL_GROUPS*DOWN8_ROW_GROUPS,reservation,stream>>>(
        x,data,mask,ids,prob,ws,out,real);
#endif
    return cudaGetLastError();
}
