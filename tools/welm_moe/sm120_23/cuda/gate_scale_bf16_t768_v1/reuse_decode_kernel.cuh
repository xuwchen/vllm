#pragma once

// Each warp reads its 256 activation bytes once and exchanges the words needed
// by the FP8 MMA. Adjacent column tiles can reuse the same activation registers.
template<int NT,int NW,bool EXCHANGE,bool MAXIMA>
#ifdef MOE_DECODE8_COLD_BODY
__device__ __forceinline__ void cold_decode8(const uint32_t* x,const uint2* data,const uint2* plane,
 const int* ids,const float* xs,const float* ws,__nv_bfloat16* y,float* maxima,const int* valid,int m,int order) {
    constexpr int per_block=NT*NW/8;
    int bx=(int(blockIdx.x)+(int(blockIdx.z)%3)*32), r=(int(blockIdx.y)+(int(blockIdx.z)/3)*2);
#else
__global__ void reuse_decode(const uint32_t* x,const uint2* data,const uint2* plane,
 const int* ids,const float* xs,const float* ws,__nv_bfloat16* y,float* maxima,const int* valid,int m,int order) {
    constexpr int per_block=NT*NW/8, blocks=96/per_block;
    int bx=order?blockIdx.x/(m*8):blockIdx.x%blocks;
    int r=order?blockIdx.x%(m*8):blockIdx.x/blocks;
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
        if(lane<4)for(int j=0;j<2;j++){
            sm[0][warp][lane*2+j]=gate[j];sm[1][warp][lane*2+j]=up[j];
        }
        __syncthreads();
        if(!k && lane<4){
            float a[2],b[2],maximum=0;
            ChannelPair scale=read_scale_pair<768,1,1>(ws,expert,8*(first+t)+2*lane);
            for(int j=0;j<2;j++){
                float g=0,u=0;
                #pragma unroll
                for(int z=0;z<8;z++){g+=sm[0][warp+z][lane*2+j];u+=sm[1][warp+z][lane*2+j];}
                int c=8*(first+t)+2*lane+j;
                a[j]=__bfloat162float(__float2bfloat16(g*xs[token]*(j?scale.gate.y:scale.gate.x)));
                b[j]=__bfloat162float(__float2bfloat16(u*xs[token]*(j?scale.up.y:scale.up.x)));
            }
            __nv_bfloat162 pair;
            for(int j=0;j<2;j++){
                float h=__bfloat162float(__float2bfloat16(__fdiv_rn(a[j],1.f+expf(-a[j]))));
                auto out=__float2bfloat16(h*b[j]);
                if(j==0)pair.x=out;else pair.y=out;
                maximum=fmaxf(maximum,fabsf(__bfloat162float(out)));
            }
            reinterpret_cast<__nv_bfloat162*>(y)[r*384+(first+t)*4+lane]=pair;
            if constexpr(MAXIMA){
                maximum=fmaxf(maximum,__shfl_xor_sync(15,maximum,2));
                maximum=fmaxf(maximum,__shfl_xor_sync(15,maximum,1));
                if(!lane)maxima[r*96+first+t]=maximum;
            }
        }
        if constexpr(NT>1)__syncthreads();
    }
}
