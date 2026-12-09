#include "vertical_mma.cu"
#include "../common/decode8_gate_scales.cuh"
template<int NW,int SPLIT,bool COMP> __global__ __launch_bounds__(256,5) void partial_gate(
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
#ifdef MOE_GATE_PAIR_SPAN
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
        if(which==0 && lane<8){
            const int c=tile*8+lane,expert_index=e;
            auto* channel_scale=reinterpret_cast<const unsigned short*>(ws); float sg=__uint_as_float(unsigned(channel_scale[expert_index*1536+c])<<16), su=__uint_as_float(unsigned(channel_scale[expert_index*1536+768+c])<<16);
            float g=0,u=0;
            #pragma unroll
            for(int j=0;j<8;j++){g+=sm[0][warp+j][lane];u+=sm[1][warp+j][lane];}
            g=__bfloat162float(__float2bfloat16(g*xs[row]*sg));
            u=__bfloat162float(__float2bfloat16(u*xs[row]*su));
            float h=__bfloat162float(__float2bfloat16(__fdiv_rn(g,1.f+expf(-g))));
            auto val=__float2bfloat16(h*u);
            out[r*768+c]=val;
            float mag=fmaxf(0.f,fabsf(__bfloat162float(val)));
            unsigned peak=__reduce_max_sync(255u,__float_as_uint(mag));
            if(!lane)maxima[r*96+tile]=__uint_as_float(peak);
        }

}

extern "C" int partial_gate_launch(const uint32_t* x,const uint2* data,const uint2* plane,
    const int* ids,const float* xs,const float* ws,__nv_bfloat16* y,float* maxima,const int* real,int routes,cudaStream_t stream) {
    partial_gate<8,8,true><<<dim3(96,routes),256,0,stream>>>(x,data,plane,ids,xs,ws,y,maxima,real);
    return cudaGetLastError();
}
