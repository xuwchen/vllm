#pragma once

// Each warp reads its 256 activation bytes once and exchanges the words needed
// by the FP8 MMA. Adjacent column tiles can reuse the same activation registers.
template<int NT,int NW,bool EXCHANGE,bool MAXIMA>
#ifdef MOE_DECODE8_COLD_BODY
__device__ __forceinline__ void cold_decode8(const uint32_t* x,const uint2* data,const uint2* plane,
 const int* ids,const float* xs,const float* ws,__nv_bfloat16* y,float* maxima,const int* valid,int m,int order) {
    constexpr int per_block=NT*NW/8;
    int bx=blockIdx.x, r=blockIdx.y;
#else
__global__ void __launch_bounds__(256,5) plain4_gate(const uint32_t* x,const uint2* data,const uint2* plane,
 const int* ids,const float* xs,const float* ws,__nv_bfloat16* y,float* maxima,const int* valid,int m,int order) {
    constexpr int per_block=NT*NW/8, blocks=96/per_block;
    int bx=48*(blockIdx.z%2)+blockIdx.x;
    int raw=(blockIdx.z/2)*2+blockIdx.y;
    int r=(raw%4)*8+raw/4;
#ifdef MOE_DECODE8_COLUMN_GROUP
    if (m == 8) {
        constexpr int group = MOE_DECODE8_COLUMN_GROUP;
        static_assert(group > 0 && blocks % group == 0);
        bx = (blockIdx.x / (64 * group)) * group + blockIdx.x % group;
        r = (blockIdx.x / group) % 64;
#ifdef MOE_DECODE8_RANK_MAJOR
        r = (r % 8) * 8 + r / 8;
#endif
    }
#endif
#endif
    int token=r/8;
    if(valid && token>=*valid)return;
    int lane=threadIdx.x%32,warp=threadIdx.x/32,k=warp%8,first=bx*per_block+(warp/8)*NT;
    int expert=ids[r];
#ifdef MOE_GATE_PAD_BYTES
    data += expert*(MOE_GATE_PAD_BYTES/sizeof(uint2));
#endif
    const uint32_t* act=x+token*512+k*64;
    uint32_t p[8],q[8],lo=0,hi=0;
    if constexpr(EXCHANGE){lo=act[lane];hi=act[lane+32];}
    #pragma unroll
    for(int j=0;j<8;j++){
        int owner=8*(j%4)+(lane&3);
        if constexpr(EXCHANGE){
            p[j]=__shfl_sync(~0u,j<4?lo:hi,owner);
            q[j]=__shfl_sync(~0u,j<4?lo:hi,owner+4);
        }else{p[j]=act[8*j+(lane&3)];q[j]=act[8*j+4+(lane&3)];}
    }
    __shared__ float sm[2][NW][8];
    #pragma unroll
    for(int t=0;t<NT;t++){
        float gate[4]={},up[4]={};
        uint2 w[8],v[8];
        int base=(expert*192+first+t)*8+k;
#ifdef MOE_GATE_PAIR_SPAN
        read_gate_up(data,plane,expert,(first+t)*8+k,lane,w,v);
#else
        get8<true>(data,plane,base,lane,w);get8<true>(data,plane,base+768,lane,v);
#endif
        #pragma unroll
        for(int j=0;j<8;j++){product(gate,p[j],q[j],w[j]);product(up,p[j],q[j],v[j]);}

        if(lane<4){for(int j=0;j<2;j++){sm[0][warp][2*lane+j]=gate[j];sm[1][warp][2*lane+j]=up[j];}}
        __syncthreads();
        if(!k && lane<8){
            __nv_bfloat162 pair;
            #pragma unroll
            for(int j=0;j<1;j++){
                int channel=lane, c=8*(first+t)+channel;
                float g=0,u=0;
                #pragma unroll
                for(int z=0;z<8;z++){g+=sm[0][warp+z][channel];u+=sm[1][warp+z][channel];}
                const auto* channel_scales=reinterpret_cast<const unsigned short*>(ws)+expert*1536;
                float sg=__uint_as_float(unsigned(channel_scales[c])<<16);
                float su=__uint_as_float(unsigned(channel_scales[768+c])<<16);
                float a=__bfloat162float(__float2bfloat16(g*xs[token]*sg));
                float b=__bfloat162float(__float2bfloat16(u*xs[token]*su));
                float h=__bfloat162float(__float2bfloat16(__fdiv_rn(a,1.f+expf(-a))));
                auto value=__float2bfloat16(h*b);
                y[r*768+c]=value;
            }
            
        }
        if constexpr(NT>1)__syncthreads();
    }
}
