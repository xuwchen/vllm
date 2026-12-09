#include "vertical_mma.cu"

__device__ __forceinline__ void fullmma(float (&acc)[4],uint32_t a0,uint32_t a1,uint32_t a2,uint32_t a3,uint2 w){
    asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(acc[0]),"+f"(acc[1]),"+f"(acc[2]),"+f"(acc[3])
                 : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(w.x),"r"(w.y));
}
template<int NW,int SPLIT,int GROUPS,bool COMP> __device__ __forceinline__ void
multiple(const uint32_t* x,const uint2* data,const uint2* mask,const int* positions,int count,
         const float* xs,const float* ws,__nv_bfloat16* y,int first,float* shared) {
    constexpr int K=2048,N=768;
    int lane=threadIdx.x%32,warp=threadIdx.x/32,which=warp%SPLIT;
    int tile=blockIdx.x*(NW/SPLIT)+warp/SPLIT,e=blockIdx.y;
    int stride=NW*32;
    int rows[GROUPS][2],in[GROUPS][2];
    float gate[GROUPS][4]={},up[GROUPS][4]={};
    #pragma unroll
    for(int b=0;b<GROUPS;b++){
        #pragma unroll
        for(int t=0;t<2;t++){
            int off=first+b*16+8*t+lane/4;
            rows[b][t]=off<count?positions[off]:-1;
            in[b][t]=max(0,rows[b][t])/8;
        }
    }
    const int base=(e*192+tile)*8;
    #pragma unroll 1
    for(int g=which;g<8;g+=SPLIT){
        uint2 w[8],u[8];get8<COMP>(data,mask,base+g,lane,w);get8<COMP>(data,mask,base+96*8+g,lane,u);
        #pragma unroll
        for(int j=0;j<8;j++){
            int idx=(g*8+j)*8+(lane&3);
            #pragma unroll
            for(int b=0;b<GROUPS;b++) {
                const uint32_t* p=x+in[b][0]*K/4+idx;
                const uint32_t* q=x+in[b][1]*K/4+idx;
                fullmma(gate[b],p[0],q[0],p[4],q[4],w[j]);
                fullmma(up[b],p[0],q[0],p[4],q[4],u[j]);
            }
        }
    }
    #pragma unroll
    for(int b=0;b<GROUPS;b++){
        if constexpr(SPLIT>1){
            #pragma unroll
            for(int j=0;j<4;j++){
                shared[j*stride+threadIdx.x]=gate[b][j];shared[(4+j)*stride+threadIdx.x]=up[b][j];
            }
            __syncthreads();
        }
        if(!which){
            #pragma unroll
            for(int j=0;j<4;j++){
                int r=rows[b][j/2],c=8*tile+2*(lane&3)+(j&1);
                float v=gate[b][j],z=up[b][j];
                if constexpr(SPLIT>1){
                    v=z=0;
                    #pragma unroll
                    for(int s=0;s<SPLIT;s++){
                        int t=threadIdx.x+32*s;
                        v+=shared[j*stride+t];z+=shared[(4+j)*stride+t];
                    }
                }
                if(r>=0){
                    float sc=xs[r/8];
                    v=__bfloat162float(__float2bfloat16(v*sc*ws[e*2*N+c]));
                    z=__bfloat162float(__float2bfloat16(z*sc*ws[e*2*N+N+c]));
                    float act=__bfloat162float(__float2bfloat16(__fdiv_rn(v,1.f+expf(-v))));
                    y[r*N+c]=__float2bfloat16(act*z);
                }
            }
        }
        if constexpr(SPLIT>1)__syncthreads();
    }
}
template<int NW,int SPLIT,bool COMP> __global__ void vertical_many(
 const uint32_t* x,const uint2* data,const uint2* mask,const int* rows,const int* counts,int m,
 const float* xs,const float* ws,__nv_bfloat16* y) {
    __shared__ float shared[SPLIT>1 ? 8*NW*32 : 1];
    int e=blockIdx.y,count=counts[e];
    if(!count)return;
    const int* p=rows+e*m;
    int first=0;
    while(count-first>32){
        multiple<NW,SPLIT,4,COMP>(x,data,mask,p,count,xs,ws,y,first,shared);
        first+=64;
    }
    if(count-first>16)multiple<NW,SPLIT,2,COMP>(x,data,mask,p,count,xs,ws,y,first,shared);
    else if(count>first)multiple<NW,SPLIT,1,COMP>(x,data,mask,p,count,xs,ws,y,first,shared);
}
extern "C" int many_launch(const uint32_t* x,const uint2* data,const uint2* mask,
 const int* rows,const int* counts,int m,const float* xs,const float* ws,__nv_bfloat16* y,
 int nw,int split,int comp,cudaStream_t stream) {
#define MANY(N,S,C) vertical_many<N,S,C><<<dim3(96/(N/S),128),32*N,0,stream>>>(x,data,mask,rows,counts,m,xs,ws,y)
#define CHOOSE(N,S) if(comp){MANY(N,S,true);}else{MANY(N,S,false);}
#define MANY_N(N) case N: if(split==1){CHOOSE(N,1)}else if(split==2){CHOOSE(N,2)}else if(split==4){CHOOSE(N,4)}else{CHOOSE(N,8)}break;
    switch(nw){MANY_N(8) MANY_N(16) default:return -1;}
    return cudaGetLastError();
}
