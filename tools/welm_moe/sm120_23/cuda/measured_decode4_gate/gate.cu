#include "../common/vertical_mma.cu"
#if defined(HOT_SLOTS) || defined(SINGLE_UP_TO)
#define MOE_DECODE8_COLD_BODY
#include "order4.cuh"
#include "cold4.cuh"
#endif

// One CTA per layer builds the compact list in physical-expert order.
// Each mask bit identifies one of the up to 64 actual top-k assignments.
__global__ void collect_decode8(const int* ids, const int* real, uint4* jobs) {
    __shared__ unsigned matches[2][128];
    __shared__ int counts[4];
    int t = threadIdx.x, lane = t % 32, warp = t / 32;
    matches[0][t] = matches[1][t] = 0;
    __syncthreads();
    if (t < (real ? *real : 4) * 8)
        atomicOr(&matches[t/32][ids[t]], 1u << lane);
    __syncthreads();
#ifdef FIRST_ROUTE_ORDER
    int n = (real ? *real : 4) * 8;
    int expert = t < n ? ids[t] : 0;
    unsigned lo = matches[0][expert], hi = matches[1][expert];
    bool used = t < n && t == (lo ? __ffs(lo)-1 : 32+__ffs(hi)-1);
#else
    int expert = t;
    unsigned lo = matches[0][t], hi = matches[1][t];
    bool used = lo || hi;
#endif
    unsigned active = __ballot_sync(~0u, used);
    if (!lane) counts[warp] = __popc(active);
    __syncthreads();
    int before = __popc(active & ((1u << lane) - 1));
    for (int w = 0; w < warp; ++w) before += counts[w];
    if (used) jobs[before] = make_uint4(expert, lo, hi, 0);
    if (!t) jobs[64].x = counts[0] + counts[1] + counts[2] + counts[3];
}

template<int GROUP, bool COMPACT>
__device__ __forceinline__ void shared_decode8_body(int job,const uint32_t* x, const uint2* data, const uint2* plane,
        const int* ids, const float* xs, const float* ws, __nv_bfloat16* out,
        const int* real, const uint4* jobs) {
    int tile = tile4(), lane = threadIdx.x % 32, k = threadIdx.x / 32;
    int expert, group_start = 0;
    unsigned lo, hi = 0;
    if constexpr (COMPACT) {
        if (job >= jobs[64].x) return;
        uint4 j = jobs[job];
        expert = j.x; lo = j.y; hi = j.z;
    } else {
        int n = (real ? *real : 4) * 8;
#ifdef SINGLE_UP_TO
        if (n <= SINGLE_UP_TO * 8) {
            if (job < n)
                cold_decode8<1,8,true,false>(x,data,plane,ids,xs,ws,out,nullptr,nullptr,4,0);
            return;
        }
#endif
#if defined(HOT_SLOTS) && defined(DIRECT_SLOTS)
        if (job < 64) {
            if (job < n && ids[job] >= HOT_SLOTS)
                cold_decode8<1,8,true,false>(x,data,plane,ids,xs,ws,out,nullptr,nullptr,4,0);
            return;
        }
        expert = job-64;
#else
        if (job >= n) return;
        group_start = (job / (GROUP*8)) * GROUP;
        expert = ids[job];
#ifdef HOT_SLOTS
        if (expert >= HOT_SLOTS) {
            cold_decode8<1,8,true,false>(x,data,plane,ids,xs,ws,out,nullptr,nullptr,4,0);
            return;
        }
#endif
#endif
        int other = group_start * 8 + lane;
#ifdef FOUR_MATCH_ANY
        // All lanes participate. Invalid routes use an ID outside [0,128).
        int mine = other<n ? ids[other] : 128;
        unsigned peers=__match_any_sync(~0u,mine);
        lo=__shfl_sync(~0u,peers,job-group_start*8);
#else
        lo = __ballot_sync(~0u, lane < GROUP*8 && other < n && ids[other] == expert);
#endif
        if constexpr (GROUP == 8)
            hi = __ballot_sync(~0u, other+32 < n && ids[other+32] == expert);
#ifdef DIRECT_SLOTS
        if (!(lo | hi)) return;
#else
        int leader = lo ? __ffs(lo)-1 : 32+__ffs(hi)-1;
        if (job != group_start*8 + leader) return;
#ifdef FOUR_SINGLETON_COLD
        if (__popc(lo)==1) {
            cold_decode8<1,8,true,false>(x,data,plane,ids,xs,ws,out,nullptr,nullptr,4,0);
            return;
        }
#endif
#endif
    }
    // Each four-lane subgroup supplies a different token to the same MMA.
    int local_token = lane / 4;
    unsigned token_hits = ((local_token < 4 ? lo : hi) >> ((local_token%4)*8)) & 255u;
    int token = group_start + local_token;
    int safe_token = token_hits ? token : group_start;
    const uint32_t* act = x + safe_token * 512 + k * 64 + (lane & 3);
    int packet = (expert * 192 + tile) * 8 + k;
    uint2 w[8], u[8];
    get8<true>(data,plane,packet,lane,w);
    get8<true>(data,plane,packet+768,lane,u);
    float gate[4]={}, up[4]={};
    #pragma unroll
    for (int j=0; j<8; ++j) {
        uint32_t p = act[8*j], q = act[8*j+4];
        product(gate,p,q,w[j]); product(up,p,q,u[j]);
    }
#ifdef VECTOR_PARTIAL
    __shared__ float4 partial[8][GROUP*4];
    if (local_token < GROUP)
        partial[k][lane] = make_float4(gate[0],gate[1],up[0],up[1]);
#else
    __shared__ float2 partial[8][GROUP*8];
    if (local_token < GROUP) {
        #pragma unroll
        for (int j=0; j<2; ++j) partial[k][2*lane+j] = make_float2(gate[j],up[j]);
    }
#endif
    __syncthreads();
    if (k || !token_hits) return;
    int col = tile*8 + (lane%4)*2;
    __nv_bfloat162 result;
#ifdef VECTOR_PARTIAL
    float4 total = {};
    #pragma unroll
    for (int z=0; z<8; ++z) {
        float4 val = partial[z][lane];
        total.x += val.x; total.y += val.y; total.z += val.z; total.w += val.w;
    }
#endif
    #pragma unroll
    for (int j=0; j<2; ++j) {
#ifdef VECTOR_PARTIAL
        float g = j ? total.y : total.x;
        float v = j ? total.w : total.z;
#else
        float g=0, v=0;
        #pragma unroll
        for (int z=0; z<8; ++z) {
            float2 val = partial[z][2*lane+j];
            g += val.x; v += val.y;
        }
#endif
        g = __bfloat162float(__float2bfloat16(g*xs[token]*ws[expert*1536+col+j]));
        v = __bfloat162float(__float2bfloat16(v*xs[token]*ws[expert*1536+768+col+j]));
        float h = __bfloat162float(__float2bfloat16(__fdiv_rn(g,1.f+expf(-g))));
        auto value = __float2bfloat16(h*v);
        if (!j) result.x=value; else result.y=value;
    }
    int routed = 8*token + __ffs(token_hits)-1;
    reinterpret_cast<__nv_bfloat162*>(out)[routed*384+col/2] = result;
}

template<int GROUP, bool COMPACT>
__global__ void order4_shared_gate(const uint32_t* x, const uint2* data, const uint2* plane,
        const int* ids, const float* xs, const float* ws, __nv_bfloat16* out,
        const int* real, const uint4* jobs) {
#ifdef COMPACT_WORKERS
    int end = jobs[64].x;
    for (int job=blockIdx.y; job<end; job+=COMPACT_WORKERS) {
        shared_decode8_body<GROUP,COMPACT>(job,x,data,plane,ids,xs,ws,out,real,jobs);
        if (job+COMPACT_WORKERS < end) __syncthreads();
    }
#else
    shared_decode8_body<GROUP,COMPACT>(route4(),x,data,plane,ids,xs,ws,out,real,jobs);
#endif
}

extern "C" int group_launch(const uint32_t* x,const uint2* data,const uint2* mask,
    const int* ids,const float* scale,const float* ws,__nv_bfloat16* y,const int* real,
    uint4* work,int routes,cudaStream_t stream) {
    if (routes != 32) return -1;
#ifdef COMPACT_JOBS
    collect_decode8<<<1,128,0,stream>>>(ids,real,work);
#ifdef COMPACT_WORKERS
    order4_shared_gate<8,true><<<dim3(96,COMPACT_WORKERS),256,0,stream>>>(x,data,mask,ids,scale,ws,y,real,work);
#else
    order4_shared_gate<8,true><<<dim3(96,64),256,0,stream>>>(x,data,mask,ids,scale,ws,y,real,work);
#endif
#else
#ifdef DIRECT_SLOTS
    constexpr int jobs = 64+HOT_SLOTS;
#else
    constexpr int jobs = 32;
#endif
    order4_shared_gate<TOKEN_GROUP,false><<<dim3(WIDTH,ROUTES,(96/WIDTH)*(jobs/ROUTES)),256,0,stream>>>(x,data,mask,ids,scale,ws,y,real,nullptr);
#endif
    return cudaGetLastError();
}
