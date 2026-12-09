#include "vertical_prefill.cu"
#include "pipeline_tiles.cuh"

// The selected 1--8 token rows collectively load one contiguous K fragment per
// row. Warp shuffles form the row/column layout consumed by the FP8 instruction.
template<bool UP,int CAP,int NW=8,bool PEER_ONLY=false>
__device__ void narrow_block(const uint32_t* x,const uint2* data,const uint2* mask,
 const int* pos,int count,const float* xs,const float* ws,const float* prob,
 __nv_bfloat16* y,float* sm,int e=blockIdx.y,int column_group=blockIdx.x) {
    constexpr int SP=UP?2:1, K=UP?2048:768, N=UP?768:2048, L=32/CAP;
    int lane=threadIdx.x%32,warp=threadIdx.x/32,part=warp%SP;
    int tile=column_group*(NW/SP)+warp/SP;
    int input=pos[min(lane/L,count-1)]/(UP?8:1);
    int selected=min(lane/4,count-1),route=pos[selected];
    float a[4]={},b[4]={};
    for(int group=part;group<K/256;group+=SP){
        uint32_t words[2*CAP];
        #pragma unroll
        for(int j=0;j<2*CAP;j++)words[j]=x[input*(K/4)+64*group+j*L+lane%L];
        int packet=(e*(UP?192:256)+tile)*(K/256)+group;
        uint2 w[8],u[8];get8<true,!UP>(data,mask,packet,lane,w);
        if constexpr(UP)get8<true>(data,mask,packet+768,lane,u);
        #pragma unroll
        for(int j=0;j<8;j++){
            int index=8*j+(lane&3);
            uint32_t p=__shfl_sync(~0u,words[8*j/L],selected*L+index%L);
            uint32_t q=__shfl_sync(~0u,words[(8*j+4)/L],selected*L+(index+4)%L);
            fullmma(a,p,p,q,q,w[j]);if constexpr(UP)fullmma(b,p,p,q,q,u[j]);
        }
    }
    if constexpr(SP==2){
        if(!PEER_ONLY || part)for(int j=0;j<2;j++){
            sm[j*(NW*32)+threadIdx.x]=a[j];sm[(2+j)*(NW*32)+threadIdx.x]=b[j];
        }
        __syncthreads();
    }
    if(!part && lane/4<count){
        for(int j=0;j<2;j++){
            int c=8*tile+2*(lane&3)+j;
            if constexpr(UP){
                float g=__fadd_rn(PEER_ONLY?a[j]:sm[j*(NW*32)+threadIdx.x],sm[j*(NW*32)+threadIdx.x+32]);
                float u=__fadd_rn(PEER_ONLY?b[j]:sm[(2+j)*(NW*32)+threadIdx.x],sm[(2+j)*(NW*32)+threadIdx.x+32]);
                g=__bfloat162float(__float2bfloat16(g*xs[route/8]*ws[e*1536+c]));
                u=__bfloat162float(__float2bfloat16(u*xs[route/8]*ws[e*1536+768+c]));
                float h=__bfloat162float(__float2bfloat16(__fdiv_rn(g,1.f+expf(-g))));
                y[route*N+c]=__float2bfloat16(h*u);
            }else y[route*N+c]=__float2bfloat16(a[j]*xs[route]*ws[e*N+c]*prob[route]);
        }
    }
}
template<bool UP,bool PIPE,int THRESHOLD>
__global__ void narrow_prefill(const uint32_t* x,const uint2* data,const uint2* mask,
 const int* rows,const int* counts,int m,const float* xs,const float* ws,const float* prob,__nv_bfloat16* y){
    extern __shared__ __align__(16) unsigned char mem[];
    int e=blockIdx.y,count=counts[e];
    if(!count)return;
    const int* pos=rows+e*m;
    if(count<=THRESHOLD){
#define NARROW(C) narrow_block<UP,C>(x,data,mask,pos,count,xs,ws,prob,y,reinterpret_cast<float*>(mem))
        if(count==1){NARROW(1);}
        else if(count==2){NARROW(2);}
        else if(count<=4){NARROW(4);}
        else{NARROW(8);}
        return;
    }
    constexpr int SP=UP?2:1;
    for(int first=0;first<count;first+=32){
        if(count-first>16)pipeline_block<8,SP,2,8,true,UP,true,PIPE>(x,data,mask,pos,count,xs,ws,prob,y,first,mem);
        else pipeline_block<8,SP,1,8,true,UP,true,PIPE>(x,data,mask,pos,count,xs,ws,prob,y,first,mem);
    }
}
extern "C" int narrow_launch(const uint32_t* x,const uint2* data,const uint2* mask,const int* rows,
 const int* counts,int m,const float* xs,const float* ws,const float* prob,__nv_bfloat16* y,
 int up,int threshold,int pipe,cudaStream_t stream){
#define LAUNCH(U,P,T) narrow_prefill<U,P,T><<<dim3(U?24:32,128),256,(U?2:1)*8192*(P?2:1),stream>>>(x,data,mask,rows,counts,m,xs,ws,prob,y)
#define NARROW_CHOOSE(U,P) switch(threshold){case 1:LAUNCH(U,P,1);break;case 2:LAUNCH(U,P,2);break;case 4:LAUNCH(U,P,4);break;case 8:LAUNCH(U,P,8);break;default:return -1;}
    if(up){if(pipe){NARROW_CHOOSE(true,true)}else{NARROW_CHOOSE(true,false)}}
    else{if(pipe){NARROW_CHOOSE(false,true)}else{NARROW_CHOOSE(false,false)}}
    return cudaGetLastError();
}
