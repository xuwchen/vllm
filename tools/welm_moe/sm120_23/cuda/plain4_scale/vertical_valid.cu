#include "vertical_mma.cu"
template<int NW,int SPLIT,bool COMP> __global__ void vertical_gate_valid(
    const uint32_t* x,const uint2* data,const uint2* plane,const int* ids,
    const float* xs,const float* ws,__nv_bfloat16* out,const int* valid) {
    if(valid && blockIdx.y/8>=*valid)return;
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

extern "C" int valid_launch(const uint32_t* x,const uint2* data,const uint2* plane,
    const int* ids,const float* xs,const float* ws,__nv_bfloat16* y,const int* real,int routes,cudaStream_t stream) {
    vertical_gate_valid<8,8,true><<<dim3(96,routes),256,0,stream>>>(x,data,plane,ids,xs,ws,y,real);
    return cudaGetLastError();
}
