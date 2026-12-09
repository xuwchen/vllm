#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>

// Each lane reads two prepacked 4-byte FP8 B fragments for mma.m16n8k32.
// Splitting K across warps exposes independent read transactions per selected expert.
__device__ __forceinline__ void product(float (&d)[4], uint32_t a, uint32_t b, uint2 w) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
                 "{%0,%1,%2,%3}, {%4,%4,%5,%5}, {%6,%7}, {%0,%1,%2,%3};"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a), "r"(b), "r"(w.x), "r"(w.y));
}

template<int NW, bool UP>
__global__ void projection(const uint32_t* x, const uint2* w, const int* ids,
                           const float* p, const float* xs, const float* ws, __nv_bfloat16* out) {
    constexpr int K = UP ? 2048 : 768, N = UP ? 768 : 2048;
    const int lane=threadIdx.x & 31, warp=threadIdx.x/32;
    const int route=blockIdx.y, tile=blockIdx.x, e=ids[route];
    const int row=UP ? route/8 : route;
    const int channels=UP ? 2*N : N;
    const uint2* base = w + ((int64_t)e * channels/8 + tile)*(K/32)*32;
    float d[4]={},u[4]={};
    #pragma unroll
    for(int k=warp;k<K/32;k+=NW) {
        const uint32_t a = x[row*(K/4)+k*8+(lane&3)];
        const uint32_t b = x[row*(K/4)+k*8+4+(lane&3)];
        auto weight = base[k*32+lane];
        if constexpr(UP) {
            auto other = base[(N/8)*(K/32)*32+k*32+lane];
            product(u,a,b,other);
        }
        product(d,a,b,weight);
    }
    __shared__ float tmp[UP?2:1][NW][8];
    if(lane<4) {
        tmp[0][warp][2*lane]=d[0]; tmp[0][warp][2*lane+1]=d[1];
        if constexpr(UP) {
            tmp[1][warp][2*lane]=u[0]; tmp[1][warp][2*lane+1]=u[1];
        }
    }
    __syncthreads();
    if(threadIdx.x<8) {
        const int i=threadIdx.x,col=8*tile+i;
        float y=0, z=0;
        #pragma unroll
        for(int j=0;j<NW;++j) {
            y+=tmp[0][j][i];
            if constexpr(UP) z+=tmp[1][j][i];
        }
        y *= xs[row]; y *= ws[e*channels+col];
        if constexpr(UP) {
            z*=xs[row]; z*=ws[e*channels+N+col];
            y=__bfloat162float(__float2bfloat16(y));
            z=__bfloat162float(__float2bfloat16(z));
            y=__fdiv_rn(y,1.f+expf(-y))*z;
        } else {
            y*=p[route];
        }
        out[route*N+col]=__float2bfloat16(y);
    }
}
extern "C" int launch(const uint32_t* x,const uint2* w,const int* ids,const float* p,
                      const float* xs,const float* ws,__nv_bfloat16* out, int routes,
                      int nw,int up,cudaStream_t stream) {
    dim3 grid((up?768:2048)/8,routes);
#define GO(N) case N: if(up) projection<N,true><<<grid,N*32,0,stream>>>(x,w,ids,p,xs,ws,out); else projection<N,false><<<grid,N*32,0,stream>>>(x,w,ids,p,xs,ws,out); break;
    switch(nw) {GO(1) GO(2) GO(4) GO(8) GO(16) default:return -1;}
    return cudaGetLastError();
}
