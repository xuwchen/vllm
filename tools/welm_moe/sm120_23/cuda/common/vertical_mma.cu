#include "packed_mma.cu"

// The spare exponent bit of seven K fragments holds the eighth FP8 fragment.
// A sparse bit-plane records the original exponent bits of all eight.
template<int J> __device__ __forceinline__ uint32_t restore(uint32_t payload, uint32_t mask) {
    constexpr uint32_t bit=0x40404040u;
    uint32_t rare = J<=6 ? mask<<(6-J) : mask>>(J-6);
    return (payload|bit)^(rare&bit);
}
template<int J> __device__ __forceinline__ uint32_t unpack_last(uint32_t value) {
    if constexpr(J==6)return (value&0x40404040u)<<1;
    else return (value&0x40404040u)>>(6-J);
}
__device__ __forceinline__ void restore_packet(uint2 m,uint2 (&v)[8]){
    uint2 last={0,0};
#define RESTORE(J) last.x|=unpack_last<J>(v[J].x);last.y|=unpack_last<J>(v[J].y); \
    v[J].x=restore<J>(v[J].x,m.x);v[J].y=restore<J>(v[J].y,m.y);
    RESTORE(0) RESTORE(1) RESTORE(2) RESTORE(3) RESTORE(4) RESTORE(5) RESTORE(6)
    v[7]=make_uint2(restore<7>(last.x,m.x),restore<7>(last.y,m.y));
#undef RESTORE
}
#ifdef MOE_GATE_PAIR_SPAN
#include "gate_weight_pair.cuh"
#endif
__device__ __forceinline__ void read_paired_down(const uint2* base,int lane,uint2 (&v)[8]){
    #pragma unroll
    for(int pair=0;pair<3;pair++){
        uint4 words=reinterpret_cast<const uint4*>(base)[pair*32+lane];
        v[2*pair]=make_uint2(words.x,words.y);
        v[2*pair+1]=make_uint2(words.z,words.w);
    }
    v[6]=base[6*32+lane];
}
template<bool COMP,bool DOWN=false> __device__ __forceinline__ void get8(
        const uint2* data,const uint2* plane,int packet,int lane,uint2 (&v)[8]) {
    if constexpr(COMP) {
        int plane_packet=packet, data_packet=packet;
#ifdef MOE_DIAGNOSTIC_HOT_UP_PLANE
        plane_packet=packet%(192*8);
#endif
#ifdef MOE_DIAGNOSTIC_HOT_UP_DATA
        data_packet=packet%(192*8);
#endif
#if defined(WELM_RELEASE_INDEX32) || defined(WELM_RELEASE_MASK_INDEX32)
        const uint2* plane_src=plane+(plane_packet*32+lane);
#else
        const uint2* plane_src=plane+plane_packet*32+lane;
#endif
        uint2 m;
#if defined(MOE_STREAM_PREFILL_PLANE)
        asm("ld.global.cs.v2.u32 {%0,%1}, [%2];":"=r"(m.x),"=r"(m.y):"l"(plane_src));
#else
        m=*plane_src;
#endif
#ifdef MOE_PAIRED_DOWN_LAYOUT
        if constexpr(DOWN){
            read_paired_down(data+data_packet*224,lane,v);
            restore_packet(m,v);
            return;
        }
#endif
#ifdef MOE_HUFFMAN_PAIRS
        load_huffman<MOE_HUFFMAN_PAIRS>(*reinterpret_cast<const PayloadHuffman*>(data),data_packet,lane,v);
#elif defined(MOE_PAYLOAD_RESIDUAL)
        load_residual(*reinterpret_cast<const PayloadResidual*>(data),data_packet,lane,v);
#else
#ifdef MOE_GATE_HOIST_PAYLOAD_ADDRESS
        const uint2* packet_src = data + data_packet * 224 + lane;
#endif
        #pragma unroll
        for(int j=0;j<7;j++){
#ifdef MOE_GATE_HOIST_PAYLOAD_ADDRESS
            const uint2* src = packet_src + j * 32;
#else
#ifdef WELM_RELEASE_INDEX32
            const uint2* src=data+((data_packet*7+j)*32+lane);
#else
            const uint2* src=data+(data_packet*7+j)*32+lane;
#endif
#endif
#ifdef MOE_STREAM_PREFILL_PAYLOAD
            asm("ld.global.cs.v2.u32 {%0,%1}, [%2];":"=r"(v[j].x),"=r"(v[j].y):"l"(src));
#elif defined(MOE_GATE_LOAD)
            asm(MOE_GATE_LOAD " {%0,%1}, [%2];":"=r"(v[j].x),"=r"(v[j].y):"l"(src));
#else
            v[j]=*src;
#endif
        }
#endif
        restore_packet(m,v);
    } else {
        #pragma unroll
        for(int j=0;j<8;j++)v[j]=data[(packet*8+j)*32+lane];
    }
}
template<int NW,int SPLIT,bool COMP> __global__ void vertical_gate(
    const uint32_t* x,const uint2* data,const uint2* plane,const int* ids,
    const float* xs,const float* ws,__nv_bfloat16* out) {
    constexpr int K=2048,N=768;
    int lane=threadIdx.x%32,warp=threadIdx.x/32,which=warp%SPLIT,tile=blockIdx.x*(NW/SPLIT)+warp/SPLIT;
    int r=blockIdx.y,e=ids[r],row=r/8,base=(e*192+tile)*8;
    float a[4]={},b[4]={};
    #pragma unroll 1
    for(int k=which;k<8;k+=SPLIT) {
        uint2 v[8],u[8];
        get8<COMP>(data,plane,base+k,lane,v);get8<COMP>(data,plane,base+96*8+k,lane,u);
        #pragma unroll
        for(int j=0;j<8;j++){
            int idx=row*K/4+8*(k*8+j)+(lane&3);
            auto p=x[idx],q=x[idx+4];
            product(a,p,q,v[j]);product(b,p,q,u[j]);
        }
    }
    __shared__ float sm[2][NW][8];
    if constexpr(SPLIT>1){
        if(lane<4){
            #pragma unroll
            for(int j=0;j<2;j++){sm[0][warp][2*lane+j]=a[j];sm[1][warp][2*lane+j]=b[j];}
        }
        __syncthreads();
    }
    if(which==0 && lane<4){
        #pragma unroll
        for(int j=0;j<2;j++){
            float g=a[j],v=b[j];
            if constexpr(SPLIT>1){
                g=v=0;
                #pragma unroll
                for(int t=0;t<SPLIT;t++){g+=sm[0][warp+t][2*lane+j];v+=sm[1][warp+t][2*lane+j];}
            }
            int c=tile*8+2*lane+j;
            g=__bfloat162float(__float2bfloat16(g*xs[row]*ws[e*2*N+c]));
            v=__bfloat162float(__float2bfloat16(v*xs[row]*ws[e*2*N+N+c]));
            float h=__bfloat162float(__float2bfloat16(__fdiv_rn(g,1.f+expf(-g))));
            out[r*N+c]=__float2bfloat16(h*v);
        }
    }
}
extern "C" int vertical_launch(const uint32_t* x,const uint2* data,const uint2* plane,
    const int* ids,const float* xs,const float* ws,__nv_bfloat16* y,int routes,
    int nw,int split,int comp,cudaStream_t stream) {
#define CALL(N,S,C) vertical_gate<N,S,C><<<dim3(96/(N/S),routes),32*N,0,stream>>>(x,data,plane,ids,xs,ws,y)
#define SEL(N,S) if(comp){CALL(N,S,true);}else{CALL(N,S,false);}
#define NW(N) case N: if(split==1){SEL(N,1)}else if(split==2){SEL(N,2)}else if(split==4){SEL(N,4)}else{SEL(N,8)}break;
    switch(nw){NW(8) NW(16) default:return -1;}return cudaGetLastError();
}
