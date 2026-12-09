#include "vertical_mma.cu"
#ifdef MOE_GATE_SIX_PAYLOAD
#include "layout.cuh"
#ifdef MOE_GATE_COMPACT_PAYLOAD
#include "compact.cuh"
#endif
#endif
#ifdef MOE_GATE_BF16_SCALES
#include "decode8_gate_scales.cuh"
#endif
template<int NW,int SPLIT,bool COMP> __global__
#ifdef MOE_GATE_MIN_BLOCKS
__launch_bounds__(256, MOE_GATE_MIN_BLOCKS)
#endif
void partial_gate(
    const uint32_t* x,const uint2* data,const uint2* plane,const int* ids,
    const float* xs,const float* ws,__nv_bfloat16* out,float* maxima,const int* valid) {
    if(valid && blockIdx.y/8>=*valid)return;
    constexpr int K=2048,N=768;
    int lane=threadIdx.x%32,warp=threadIdx.x/32,which=warp%SPLIT,tile=blockIdx.x*(NW/SPLIT)+warp/SPLIT;
    int r=blockIdx.y,e=ids[r],row=r/8,base=(e*192+tile)*8;
#ifdef MOE_GATE_PAD_BYTES
    data += e*(MOE_GATE_PAD_BYTES/sizeof(uint2));
#endif
    float a[4]={},b[4]={};
    #pragma unroll 1
    for(int k=which;k<8;k+=SPLIT) {
        uint2 v[8],u[8];
#ifdef MOE_GATE_COMPACT_PAYLOAD
        load_compact(data,plane,base+k,lane,v);
        load_compact(data,plane,base+96*8+k,lane,u);
#elif defined(MOE_GATE_SIX_PAYLOAD)
        load_six(data,plane,base+k,lane,v);
        load_six(data,plane,base+96*8+k,lane,u);
#elif defined(MOE_GATE_PAIR_SPAN)
        read_gate_up(data,plane,e,tile*8+k,lane,v,u);
#else
        get8<COMP>(data,plane,base+k,lane,v);get8<COMP>(data,plane,base+96*8+k,lane,u);
#endif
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
#ifdef MOE_GATE_BF16_SCALES
        ChannelPair coeff=read_scale_pair<768,true,true>(ws,e,tile*8+2*lane);
#endif
        float hi=0;
        #pragma unroll
        for(int j=0;j<2;j++){
            float g=a[j],v=b[j];
            if constexpr(SPLIT>1){
                g=v=0;
                #pragma unroll
                for(int t=0;t<SPLIT;t++){g+=sm[0][warp+t][2*lane+j];v+=sm[1][warp+t][2*lane+j];}
            }
            int c=tile*8+2*lane+j;
#ifdef WELM_RELEASE_INDEX32
            g=__bfloat162float(__float2bfloat16(g*xs[row]*ws[e*2*N+c]));
            v=__bfloat162float(__float2bfloat16(v*xs[row]*ws[e*2*N+N+c]));
#else
#ifdef MOE_GATE_BF16_SCALES
            const float gate_scale = j ? coeff.gate.y : coeff.gate.x;
            const float up_scale = j ? coeff.up.y : coeff.up.x;
#else
            const float gate_scale = ws[e*2*N+c];
            const float up_scale = ws[e*2*N+N+c];
#endif
            g=__bfloat162float(__float2bfloat16(g*xs[row]*gate_scale));
            v=__bfloat162float(__float2bfloat16(v*xs[row]*up_scale));
#endif
            float h=__bfloat162float(__float2bfloat16(__fdiv_rn(g,1.f+expf(-g))));
            auto activated=__float2bfloat16(h*v);
            out[r*N+c]=activated;
            hi=fmaxf(hi,fabsf(__bfloat162float(activated)));
        }
        hi=fmaxf(hi,__shfl_xor_sync(15,hi,2));
        hi=fmaxf(hi,__shfl_xor_sync(15,hi,1));
        if(!lane)maxima[r*96+tile]=hi;
    }
}

extern "C" int partial_gate_launch(const uint32_t* x,const uint2* data,const uint2* plane,
    const int* ids,const float* xs,const float* ws,__nv_bfloat16* y,float* maxima,const int* real,int routes,cudaStream_t stream) {
    partial_gate<8,8,true><<<dim3(96,routes),256,0,stream>>>(x,data,plane,ids,xs,ws,y,maxima,real);
    return cudaGetLastError();
}
