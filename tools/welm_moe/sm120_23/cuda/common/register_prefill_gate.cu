#include "narrow_prefill.cu"

// One warp reads up to 16 different rows and computes 8 gate/up channels.
// Each half-warp fragment occupies a distinct MMA accumulator row group.
template<int NW,int PANELS,bool PEER>
__device__ __forceinline__ void register_panel(const uint32_t* x,const uint2* data,const uint2* mask,
        const int* pos,int count,const float* xs,const float* ws,__nv_bfloat16* out,
        int expert,int column,int first,float* partial){
    constexpr int stride=NW*32;
    int lane=threadIdx.x%32, warp=threadIdx.x/32;
    int split=warp%2, tile=column*(NW/2)+warp/2;
    int routes[PANELS][2];
    const uint32_t* input[PANELS][2];
    #pragma unroll
    for(int p=0;p<PANELS;p++)
        for(int h=0;h<2;h++){
            int at=first+16*p+8*h+lane/4;
            routes[p][h]=at<count?pos[at]:-1;
            input[p][h]=x+(max(0,routes[p][h])/8)*512+lane%4;
        }
    float a[PANELS][4]={}, b[PANELS][4]={};
    int base=(expert*192+tile)*8;
    #pragma unroll 1
    for(int group=split;group<8;group+=2){
        uint2 w[8],u[8];
        get8<true>(data,mask,base+group,lane,w);
        get8<true>(data,mask,base+768+group,lane,u);
        #pragma unroll
        for(int j=0;j<8;j++){
            #pragma unroll
            for(int p=0;p<PANELS;p++){
                int off=group*64+j*8;
                const uint32_t* lo=input[p][0]+off;
                const uint32_t* hi=input[p][1]+off;
                uint32_t x0=lo[0],x1=hi[0],x2=lo[4],x3=hi[4];
                fullmma(a[p],x0,x1,x2,x3,w[j]);
                fullmma(b[p],x0,x1,x2,x3,u[j]);
            }
        }
    }
    #pragma unroll
    for(int p=0;p<PANELS;p++){
        if(!PEER || split){
            #pragma unroll
            for(int j=0;j<4;j++){
                partial[j*stride+threadIdx.x]=a[p][j];
                partial[(j+4)*stride+threadIdx.x]=b[p][j];
            }
        }
        __syncthreads();
        if(!split){
            #pragma unroll
            for(int j=0;j<4;j++){
                int row=routes[p][j/2];
                if(row<0)continue;
                int c=tile*8+2*(lane%4)+j%2;
                int slot=j*stride+threadIdx.x;
                float g=__fadd_rn(__fadd_rn(0.f,PEER?a[p][j]:partial[slot]),partial[slot+32]);
                float u=__fadd_rn(__fadd_rn(0.f,PEER?b[p][j]:partial[slot+4*stride]),partial[slot+4*stride+32]);
                g=__bfloat162float(__float2bfloat16(g*xs[row/8]*ws[expert*1536+c]));
                u=__bfloat162float(__float2bfloat16(u*xs[row/8]*ws[expert*1536+c+768]));
                float h=__bfloat162float(__float2bfloat16(__fdiv_rn(g,1.f+expf(-g))));
                out[row*768+c]=__float2bfloat16(h*u);
            }
        }
        __syncthreads();
    }
}

template<int NW,int LOW,int HIGH,bool PEER,bool COMPACT,int ORDER=0,int PANELS=2>
__global__ __launch_bounds__(NW*32,2) void register_prefill_gate(const uint32_t* x,const uint2* d,
 const uint2* mask,const int* place,const int* counts,int m,const float* xs,const float* ws,
 __nv_bfloat16* out,int first_expert=0,int interleave=16){
    constexpr int cols=192/NW;
    if constexpr(ORDER) interleave=ORDER;
    int local=blockIdx.x%(cols*interleave);
    int expert=first_expert+(blockIdx.x/(cols*interleave))*interleave+local%interleave;
    int column=local/interleave;
    int n=counts[expert];
    if(!n)return;
    extern __shared__ __align__(16) unsigned char mem[];
    float* partial=reinterpret_cast<float*>(mem);
    const int* pos=place+expert*m;
    if(n<=LOW){
#define NARROW_REG(C) narrow_block<true,C,NW,PEER>(x,d,mask,pos,n,xs,ws,nullptr,out,partial,expert,column)
        if(n==1)NARROW_REG(1);
        else if(n==2)NARROW_REG(2);
        else if(n<=4)NARROW_REG(4);
        else NARROW_REG(8);
        return;
    }
    int first=0;
    while(first<n){
        int left=n-first;
#define REG(P) register_panel<NW,P,PEER>(x,d,mask,pos,n,xs,ws,out,expert,column,first,partial)
        if(left<=HIGH || COMPACT){
            if(left<=16 || (COMPACT && PANELS==1)){REG(1);first+=16;}
            else if(left<=32 || (COMPACT && PANELS==2)){REG(2);first+=32;}
            else{REG(3);first+=48;}
        }else{
#define STAGE(P) pipeline_block<NW,2,P,8,true,true,true,false>(x,d,mask,pos,n,xs,ws,nullptr,out,first,mem,expert,column)
            if(left>32){STAGE(3);first+=48;}
            else if(left>16){STAGE(2);first+=32;}
            else{STAGE(1);first+=16;}
        }
    }
}

extern "C" int register_gate_launch(const uint32_t* x,const uint2* d,const uint2* mask,
 const int* place,const int* counts,int m,const float* xs,const float* ws,__nv_bfloat16* out,
 int mode,cudaStream_t stream){
#define RUN(W,L,H,P,ALL) register_prefill_gate<W,L,H,P,ALL><<<128*(192/W),W*32,ALL?(W*32*8*4):24576,stream>>>(x,d,mask,place,counts,m,xs,ws,out)
    switch(mode){
        case 0:RUN(4,4,0,false,false);break;
        case 1:RUN(4,4,8,false,false);break;
        case 2:RUN(4,4,16,false,false);break;
        case 3:RUN(4,4,32,false,false);break;
        case 4:RUN(4,4,48,false,false);break;
        case 5:RUN(4,4,32,true,false);break;
        case 6:RUN(4,8,16,true,false);break;
        case 7:RUN(4,4,32,true,true);break;
        case 8:RUN(8,4,32,true,true);break;
        case 9:RUN(4,8,0,false,false);break;
        case 10:RUN(8,4,16,true,false);break;
        default:return -1;
    }
    return cudaGetLastError();
}
