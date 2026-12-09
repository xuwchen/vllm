#include "../common/vertical_prefill.cu"
#include "../common/pipeline_tiles.cuh"
template<int MODE>
__device__ __forceinline__ uint2 load_gate_word(const uint2* src){
    if constexpr(MODE==0)return *src;
    static_assert(MODE>=0 && MODE<=7);
    uint2 w={};
    if constexpr(MODE==1)asm("ld.global.ca.v2.u32 {%0,%1}, [%2];":"=r"(w.x),"=r"(w.y):"l"(src));
    if constexpr(MODE==2)asm("ld.global.cg.v2.u32 {%0,%1}, [%2];":"=r"(w.x),"=r"(w.y):"l"(src));
    if constexpr(MODE==3)asm("ld.global.cs.v2.u32 {%0,%1}, [%2];":"=r"(w.x),"=r"(w.y):"l"(src));
    if constexpr(MODE==4)asm("ld.global.L2::128B.v2.u32 {%0,%1}, [%2];":"=r"(w.x),"=r"(w.y):"l"(src));
    if constexpr(MODE==5)asm("ld.global.L1::evict_last.v2.u32 {%0,%1}, [%2];":"=r"(w.x),"=r"(w.y):"l"(src));
    if constexpr(MODE==6)asm("ld.global.L1::evict_first.v2.u32 {%0,%1}, [%2];":"=r"(w.x),"=r"(w.y):"l"(src));
    if constexpr(MODE==7)asm("ld.global.cg.L2::256B.v2.u32 {%0,%1}, [%2];":"=r"(w.x),"=r"(w.y):"l"(src));
    return w;
}
template<int D,int M>
__device__ __forceinline__ void load_packet(const uint2* data,const uint2* mask,int packet,int lane,uint2 (&w)[8]){
    uint2 plane=load_gate_word<M>(mask+packet*32+lane);
    #pragma unroll
    for(int j=0;j<7;j++)w[j]=load_gate_word<D>(data+(packet*7+j)*32+lane);
    restore_packet(plane,w);
}

template<int MODE> __device__ __forceinline__ float2 weight_scale_pair(const float* base, int index){
    if constexpr(MODE==6 || MODE==7) return *reinterpret_cast<const float2*>(base+index);
    const auto* p=reinterpret_cast<const __nv_bfloat162*>(base)+index/2;
    unsigned bits;
    if constexpr(MODE==8) asm("ld.global.cg.b32 %0,[%1];":"=r"(bits):"l"(p));
    else if constexpr(MODE==9) asm("ld.global.nc.b32 %0,[%1];":"=r"(bits):"l"(p));
    else return __bfloat1622float2(*p);
    return __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&bits));
}
template<bool UP,int CAP,int NW=8,bool PEER_ONLY=false,int D=0,int M=0>
__device__ void scale_clone_narrow_block(const uint32_t* x,const uint2* data,const uint2* mask,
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
        uint2 w[8],u[8];load_packet<D,M>(data,mask,packet,lane,w);
        if constexpr(UP)load_packet<D,M>(data,mask,packet+768,lane,u);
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
template<int NW,int PANELS,bool PEER,int D,int M>
__device__ __forceinline__ void scale_clone_register_panel(const uint32_t* x,const uint2* data,const uint2* mask,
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
        load_packet<D,M>(data,mask,base+group,lane,w);
        load_packet<D,M>(data,mask,base+768+group,lane,u);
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

template<int NW,int LOW,int HIGH,bool PEER,bool COMPACT,int ORDER=0,int PANELS=2,int D=0,int M=0>
__global__ __launch_bounds__(NW*32,2) void scale_clone_cache_prefill_gate(const uint32_t* x,const uint2* d,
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
#define NARROW_REG(C) scale_clone_narrow_block<true,C,NW,PEER,D,M>(x,d,mask,pos,n,xs,ws,nullptr,out,partial,expert,column)
        if(n==1)NARROW_REG(1);
        else if(n==2)NARROW_REG(2);
        else if(n<=4)NARROW_REG(4);
        else NARROW_REG(8);
        return;
    }
    int first=0;
    while(first<n){
        int left=n-first;
#define REG(P) scale_clone_register_panel<NW,P,PEER,D,M>(x,d,mask,pos,n,xs,ws,out,expert,column,first,partial)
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



template<bool UP,int CAP,int NW=8,bool PEER_ONLY=false,int D=0,int M=0>
__device__ void scale_bf16_scalar_narrow_block(const uint32_t* x,const uint2* data,const uint2* mask,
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
        uint2 w[8],u[8];load_packet<D,M>(data,mask,packet,lane,w);
        if constexpr(UP)load_packet<D,M>(data,mask,packet+768,lane,u);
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
                g=__bfloat162float(__float2bfloat16(g*xs[route/8]*__bfloat162float(reinterpret_cast<const __nv_bfloat16*>(ws)[e*1536+c])));
                u=__bfloat162float(__float2bfloat16(u*xs[route/8]*__bfloat162float(reinterpret_cast<const __nv_bfloat16*>(ws)[e*1536+768+c])));
                float h=__bfloat162float(__float2bfloat16(__fdiv_rn(g,1.f+expf(-g))));
                y[route*N+c]=__float2bfloat16(h*u);
            }else y[route*N+c]=__float2bfloat16(a[j]*xs[route]*ws[e*N+c]*prob[route]);
        }
    }
}
template<int NW,int PANELS,bool PEER,int D,int M>
__device__ __forceinline__ void scale_bf16_scalar_register_panel(const uint32_t* x,const uint2* data,const uint2* mask,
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
        load_packet<D,M>(data,mask,base+group,lane,w);
        load_packet<D,M>(data,mask,base+768+group,lane,u);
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
                g=__bfloat162float(__float2bfloat16(g*xs[row/8]*__bfloat162float(reinterpret_cast<const __nv_bfloat16*>(ws)[expert*1536+c])));
                u=__bfloat162float(__float2bfloat16(u*xs[row/8]*__bfloat162float(reinterpret_cast<const __nv_bfloat16*>(ws)[expert*1536+c+768])));
                float h=__bfloat162float(__float2bfloat16(__fdiv_rn(g,1.f+expf(-g))));
                out[row*768+c]=__float2bfloat16(h*u);
            }
        }
        __syncthreads();
    }
}

template<int NW,int LOW,int HIGH,bool PEER,bool COMPACT,int ORDER=0,int PANELS=2,int D=0,int M=0>
__global__ __launch_bounds__(NW*32,2) void scale_bf16_scalar_cache_prefill_gate(const uint32_t* x,const uint2* d,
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
#define NARROW_REG(C) scale_bf16_scalar_narrow_block<true,C,NW,PEER,D,M>(x,d,mask,pos,n,xs,ws,nullptr,out,partial,expert,column)
        if(n==1)NARROW_REG(1);
        else if(n==2)NARROW_REG(2);
        else if(n<=4)NARROW_REG(4);
        else NARROW_REG(8);
        return;
    }
    int first=0;
    while(first<n){
        int left=n-first;
#define REG(P) scale_bf16_scalar_register_panel<NW,P,PEER,D,M>(x,d,mask,pos,n,xs,ws,out,expert,column,first,partial)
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



template<bool UP,int CAP,int NW=8,bool PEER_ONLY=false,int D=0,int M=0>
__device__ void scale_bf16_pair_narrow_block(const uint32_t* x,const uint2* data,const uint2* mask,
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
        uint2 w[8],u[8];load_packet<D,M>(data,mask,packet,lane,w);
        if constexpr(UP)load_packet<D,M>(data,mask,packet+768,lane,u);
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
            int scale_index=e*1536+8*tile+2*(lane&3);
            auto sg=weight_scale_pair<2>(ws,scale_index);
            auto su=weight_scale_pair<2>(ws,scale_index+768);

        for(int j=0;j<2;j++){
            int c=8*tile+2*(lane&3)+j;
            if constexpr(UP){
                float g=__fadd_rn(PEER_ONLY?a[j]:sm[j*(NW*32)+threadIdx.x],sm[j*(NW*32)+threadIdx.x+32]);
                float u=__fadd_rn(PEER_ONLY?b[j]:sm[(2+j)*(NW*32)+threadIdx.x],sm[(2+j)*(NW*32)+threadIdx.x+32]);
                g=__bfloat162float(__float2bfloat16(g*xs[route/8]*((j&1)?sg.y:sg.x)));
                u=__bfloat162float(__float2bfloat16(u*xs[route/8]*((j&1)?su.y:su.x)));
                float h=__bfloat162float(__float2bfloat16(__fdiv_rn(g,1.f+expf(-g))));
                y[route*N+c]=__float2bfloat16(h*u);
            }else y[route*N+c]=__float2bfloat16(a[j]*xs[route]*ws[e*N+c]*prob[route]);
        }
    }
}
template<int NW,int PANELS,bool PEER,int D,int M>
__device__ __forceinline__ void scale_bf16_pair_register_panel(const uint32_t* x,const uint2* data,const uint2* mask,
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
        load_packet<D,M>(data,mask,base+group,lane,w);
        load_packet<D,M>(data,mask,base+768+group,lane,u);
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
            int scale_index=expert*1536+8*tile+2*(lane&3);
            auto sg=weight_scale_pair<2>(ws,scale_index);
            auto su=weight_scale_pair<2>(ws,scale_index+768);

            #pragma unroll
            for(int j=0;j<4;j++){
                int row=routes[p][j/2];
                if(row<0)continue;
                int c=tile*8+2*(lane%4)+j%2;
                int slot=j*stride+threadIdx.x;
                float g=__fadd_rn(__fadd_rn(0.f,PEER?a[p][j]:partial[slot]),partial[slot+32]);
                float u=__fadd_rn(__fadd_rn(0.f,PEER?b[p][j]:partial[slot+4*stride]),partial[slot+4*stride+32]);
                g=__bfloat162float(__float2bfloat16(g*xs[row/8]*((j&1)?sg.y:sg.x)));
                u=__bfloat162float(__float2bfloat16(u*xs[row/8]*((j&1)?su.y:su.x)));
                float h=__bfloat162float(__float2bfloat16(__fdiv_rn(g,1.f+expf(-g))));
                out[row*768+c]=__float2bfloat16(h*u);
            }
        }
        __syncthreads();
    }
}

template<int NW,int LOW,int HIGH,bool PEER,bool COMPACT,int ORDER=0,int PANELS=2,int D=0,int M=0>
__global__ __launch_bounds__(NW*32,2) void scale_bf16_pair_cache_prefill_gate(const uint32_t* x,const uint2* d,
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
#define NARROW_REG(C) scale_bf16_pair_narrow_block<true,C,NW,PEER,D,M>(x,d,mask,pos,n,xs,ws,nullptr,out,partial,expert,column)
        if(n==1)NARROW_REG(1);
        else if(n==2)NARROW_REG(2);
        else if(n<=4)NARROW_REG(4);
        else NARROW_REG(8);
        return;
    }
    int first=0;
    while(first<n){
        int left=n-first;
#define REG(P) scale_bf16_pair_register_panel<NW,P,PEER,D,M>(x,d,mask,pos,n,xs,ws,out,expert,column,first,partial)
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



template<bool UP,int CAP,int NW=8,bool PEER_ONLY=false,int D=0,int M=0>
__device__ void scale_bf16_narrow_pair_narrow_block(const uint32_t* x,const uint2* data,const uint2* mask,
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
        uint2 w[8],u[8];load_packet<D,M>(data,mask,packet,lane,w);
        if constexpr(UP)load_packet<D,M>(data,mask,packet+768,lane,u);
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
            int scale_index=e*1536+8*tile+2*(lane&3);
            auto sg=weight_scale_pair<3>(ws,scale_index);
            auto su=weight_scale_pair<3>(ws,scale_index+768);

        for(int j=0;j<2;j++){
            int c=8*tile+2*(lane&3)+j;
            if constexpr(UP){
                float g=__fadd_rn(PEER_ONLY?a[j]:sm[j*(NW*32)+threadIdx.x],sm[j*(NW*32)+threadIdx.x+32]);
                float u=__fadd_rn(PEER_ONLY?b[j]:sm[(2+j)*(NW*32)+threadIdx.x],sm[(2+j)*(NW*32)+threadIdx.x+32]);
                g=__bfloat162float(__float2bfloat16(g*xs[route/8]*((j&1)?sg.y:sg.x)));
                u=__bfloat162float(__float2bfloat16(u*xs[route/8]*((j&1)?su.y:su.x)));
                float h=__bfloat162float(__float2bfloat16(__fdiv_rn(g,1.f+expf(-g))));
                y[route*N+c]=__float2bfloat16(h*u);
            }else y[route*N+c]=__float2bfloat16(a[j]*xs[route]*ws[e*N+c]*prob[route]);
        }
    }
}
template<int NW,int PANELS,bool PEER,int D,int M>
__device__ __forceinline__ void scale_bf16_narrow_pair_register_panel(const uint32_t* x,const uint2* data,const uint2* mask,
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
        load_packet<D,M>(data,mask,base+group,lane,w);
        load_packet<D,M>(data,mask,base+768+group,lane,u);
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
                g=__bfloat162float(__float2bfloat16(g*xs[row/8]*__bfloat162float(reinterpret_cast<const __nv_bfloat16*>(ws)[expert*1536+c])));
                u=__bfloat162float(__float2bfloat16(u*xs[row/8]*__bfloat162float(reinterpret_cast<const __nv_bfloat16*>(ws)[expert*1536+c+768])));
                float h=__bfloat162float(__float2bfloat16(__fdiv_rn(g,1.f+expf(-g))));
                out[row*768+c]=__float2bfloat16(h*u);
            }
        }
        __syncthreads();
    }
}

template<int NW,int LOW,int HIGH,bool PEER,bool COMPACT,int ORDER=0,int PANELS=2,int D=0,int M=0>
__global__ __launch_bounds__(NW*32,2) void scale_bf16_narrow_pair_cache_prefill_gate(const uint32_t* x,const uint2* d,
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
#define NARROW_REG(C) scale_bf16_narrow_pair_narrow_block<true,C,NW,PEER,D,M>(x,d,mask,pos,n,xs,ws,nullptr,out,partial,expert,column)
        if(n==1)NARROW_REG(1);
        else if(n==2)NARROW_REG(2);
        else if(n<=4)NARROW_REG(4);
        else NARROW_REG(8);
        return;
    }
    int first=0;
    while(first<n){
        int left=n-first;
#define REG(P) scale_bf16_narrow_pair_register_panel<NW,P,PEER,D,M>(x,d,mask,pos,n,xs,ws,out,expert,column,first,partial)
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



template<bool UP,int CAP,int NW=8,bool PEER_ONLY=false,int D=0,int M=0>
__device__ void scale_bf16_panel_pair_narrow_block(const uint32_t* x,const uint2* data,const uint2* mask,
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
        uint2 w[8],u[8];load_packet<D,M>(data,mask,packet,lane,w);
        if constexpr(UP)load_packet<D,M>(data,mask,packet+768,lane,u);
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
                g=__bfloat162float(__float2bfloat16(g*xs[route/8]*__bfloat162float(reinterpret_cast<const __nv_bfloat16*>(ws)[e*1536+c])));
                u=__bfloat162float(__float2bfloat16(u*xs[route/8]*__bfloat162float(reinterpret_cast<const __nv_bfloat16*>(ws)[e*1536+768+c])));
                float h=__bfloat162float(__float2bfloat16(__fdiv_rn(g,1.f+expf(-g))));
                y[route*N+c]=__float2bfloat16(h*u);
            }else y[route*N+c]=__float2bfloat16(a[j]*xs[route]*ws[e*N+c]*prob[route]);
        }
    }
}
template<int NW,int PANELS,bool PEER,int D,int M>
__device__ __forceinline__ void scale_bf16_panel_pair_register_panel(const uint32_t* x,const uint2* data,const uint2* mask,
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
        load_packet<D,M>(data,mask,base+group,lane,w);
        load_packet<D,M>(data,mask,base+768+group,lane,u);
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
            int scale_index=expert*1536+8*tile+2*(lane&3);
            auto sg=weight_scale_pair<4>(ws,scale_index);
            auto su=weight_scale_pair<4>(ws,scale_index+768);

            #pragma unroll
            for(int j=0;j<4;j++){
                int row=routes[p][j/2];
                if(row<0)continue;
                int c=tile*8+2*(lane%4)+j%2;
                int slot=j*stride+threadIdx.x;
                float g=__fadd_rn(__fadd_rn(0.f,PEER?a[p][j]:partial[slot]),partial[slot+32]);
                float u=__fadd_rn(__fadd_rn(0.f,PEER?b[p][j]:partial[slot+4*stride]),partial[slot+4*stride+32]);
                g=__bfloat162float(__float2bfloat16(g*xs[row/8]*((j&1)?sg.y:sg.x)));
                u=__bfloat162float(__float2bfloat16(u*xs[row/8]*((j&1)?su.y:su.x)));
                float h=__bfloat162float(__float2bfloat16(__fdiv_rn(g,1.f+expf(-g))));
                out[row*768+c]=__float2bfloat16(h*u);
            }
        }
        __syncthreads();
    }
}

template<int NW,int LOW,int HIGH,bool PEER,bool COMPACT,int ORDER=0,int PANELS=2,int D=0,int M=0>
__global__ __launch_bounds__(NW*32,2) void scale_bf16_panel_pair_cache_prefill_gate(const uint32_t* x,const uint2* d,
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
#define NARROW_REG(C) scale_bf16_panel_pair_narrow_block<true,C,NW,PEER,D,M>(x,d,mask,pos,n,xs,ws,nullptr,out,partial,expert,column)
        if(n==1)NARROW_REG(1);
        else if(n==2)NARROW_REG(2);
        else if(n<=4)NARROW_REG(4);
        else NARROW_REG(8);
        return;
    }
    int first=0;
    while(first<n){
        int left=n-first;
#define REG(P) scale_bf16_panel_pair_register_panel<NW,P,PEER,D,M>(x,d,mask,pos,n,xs,ws,out,expert,column,first,partial)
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



template<bool UP,int CAP,int NW=8,bool PEER_ONLY=false,int D=0,int M=0>
__device__ void scale_bf16_hoist_narrow_block(const uint32_t* x,const uint2* data,const uint2* mask,
 const int* pos,int count,const float* xs,const float* ws,const float* prob,
 __nv_bfloat16* y,float* sm,int e=blockIdx.y,int column_group=blockIdx.x) {
    constexpr int SP=UP?2:1, K=UP?2048:768, N=UP?768:2048, L=32/CAP;
    int lane=threadIdx.x%32,warp=threadIdx.x/32,part=warp%SP;
    int tile=column_group*(NW/SP)+warp/SP;
    int input=pos[min(lane/L,count-1)]/(UP?8:1);
    int selected=min(lane/4,count-1),route=pos[selected];

            int scale_index=e*1536+8*tile+2*(lane&3);
            auto sg=weight_scale_pair<5>(ws,scale_index);
            auto su=weight_scale_pair<5>(ws,scale_index+768);
    float a[4]={},b[4]={};
    for(int group=part;group<K/256;group+=SP){
        uint32_t words[2*CAP];
        #pragma unroll
        for(int j=0;j<2*CAP;j++)words[j]=x[input*(K/4)+64*group+j*L+lane%L];
        int packet=(e*(UP?192:256)+tile)*(K/256)+group;
        uint2 w[8],u[8];load_packet<D,M>(data,mask,packet,lane,w);
        if constexpr(UP)load_packet<D,M>(data,mask,packet+768,lane,u);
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
                g=__bfloat162float(__float2bfloat16(g*xs[route/8]*((j&1)?sg.y:sg.x)));
                u=__bfloat162float(__float2bfloat16(u*xs[route/8]*((j&1)?su.y:su.x)));
                float h=__bfloat162float(__float2bfloat16(__fdiv_rn(g,1.f+expf(-g))));
                y[route*N+c]=__float2bfloat16(h*u);
            }else y[route*N+c]=__float2bfloat16(a[j]*xs[route]*ws[e*N+c]*prob[route]);
        }
    }
}
template<int NW,int PANELS,bool PEER,int D,int M>
__device__ __forceinline__ void scale_bf16_hoist_register_panel(const uint32_t* x,const uint2* data,const uint2* mask,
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

            int scale_index=expert*1536+8*tile+2*(lane&3);
            auto sg=weight_scale_pair<5>(ws,scale_index);
            auto su=weight_scale_pair<5>(ws,scale_index+768);
    float a[PANELS][4]={}, b[PANELS][4]={};
    int base=(expert*192+tile)*8;
    #pragma unroll 1
    for(int group=split;group<8;group+=2){
        uint2 w[8],u[8];
        load_packet<D,M>(data,mask,base+group,lane,w);
        load_packet<D,M>(data,mask,base+768+group,lane,u);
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
                g=__bfloat162float(__float2bfloat16(g*xs[row/8]*((j&1)?sg.y:sg.x)));
                u=__bfloat162float(__float2bfloat16(u*xs[row/8]*((j&1)?su.y:su.x)));
                float h=__bfloat162float(__float2bfloat16(__fdiv_rn(g,1.f+expf(-g))));
                out[row*768+c]=__float2bfloat16(h*u);
            }
        }
        __syncthreads();
    }
}

template<int NW,int LOW,int HIGH,bool PEER,bool COMPACT,int ORDER=0,int PANELS=2,int D=0,int M=0>
__global__ __launch_bounds__(NW*32,2) void scale_bf16_hoist_cache_prefill_gate(const uint32_t* x,const uint2* d,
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
#define NARROW_REG(C) scale_bf16_hoist_narrow_block<true,C,NW,PEER,D,M>(x,d,mask,pos,n,xs,ws,nullptr,out,partial,expert,column)
        if(n==1)NARROW_REG(1);
        else if(n==2)NARROW_REG(2);
        else if(n<=4)NARROW_REG(4);
        else NARROW_REG(8);
        return;
    }
    int first=0;
    while(first<n){
        int left=n-first;
#define REG(P) scale_bf16_hoist_register_panel<NW,P,PEER,D,M>(x,d,mask,pos,n,xs,ws,out,expert,column,first,partial)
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



template<bool UP,int CAP,int NW=8,bool PEER_ONLY=false,int D=0,int M=0>
__device__ void scale_fp32_pair_narrow_block(const uint32_t* x,const uint2* data,const uint2* mask,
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
        uint2 w[8],u[8];load_packet<D,M>(data,mask,packet,lane,w);
        if constexpr(UP)load_packet<D,M>(data,mask,packet+768,lane,u);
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
            int scale_index=e*1536+8*tile+2*(lane&3);
            auto sg=weight_scale_pair<6>(ws,scale_index);
            auto su=weight_scale_pair<6>(ws,scale_index+768);

        for(int j=0;j<2;j++){
            int c=8*tile+2*(lane&3)+j;
            if constexpr(UP){
                float g=__fadd_rn(PEER_ONLY?a[j]:sm[j*(NW*32)+threadIdx.x],sm[j*(NW*32)+threadIdx.x+32]);
                float u=__fadd_rn(PEER_ONLY?b[j]:sm[(2+j)*(NW*32)+threadIdx.x],sm[(2+j)*(NW*32)+threadIdx.x+32]);
                g=__bfloat162float(__float2bfloat16(g*xs[route/8]*((j&1)?sg.y:sg.x)));
                u=__bfloat162float(__float2bfloat16(u*xs[route/8]*((j&1)?su.y:su.x)));
                float h=__bfloat162float(__float2bfloat16(__fdiv_rn(g,1.f+expf(-g))));
                y[route*N+c]=__float2bfloat16(h*u);
            }else y[route*N+c]=__float2bfloat16(a[j]*xs[route]*ws[e*N+c]*prob[route]);
        }
    }
}
template<int NW,int PANELS,bool PEER,int D,int M>
__device__ __forceinline__ void scale_fp32_pair_register_panel(const uint32_t* x,const uint2* data,const uint2* mask,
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
        load_packet<D,M>(data,mask,base+group,lane,w);
        load_packet<D,M>(data,mask,base+768+group,lane,u);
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
            int scale_index=expert*1536+8*tile+2*(lane&3);
            auto sg=weight_scale_pair<6>(ws,scale_index);
            auto su=weight_scale_pair<6>(ws,scale_index+768);

            #pragma unroll
            for(int j=0;j<4;j++){
                int row=routes[p][j/2];
                if(row<0)continue;
                int c=tile*8+2*(lane%4)+j%2;
                int slot=j*stride+threadIdx.x;
                float g=__fadd_rn(__fadd_rn(0.f,PEER?a[p][j]:partial[slot]),partial[slot+32]);
                float u=__fadd_rn(__fadd_rn(0.f,PEER?b[p][j]:partial[slot+4*stride]),partial[slot+4*stride+32]);
                g=__bfloat162float(__float2bfloat16(g*xs[row/8]*((j&1)?sg.y:sg.x)));
                u=__bfloat162float(__float2bfloat16(u*xs[row/8]*((j&1)?su.y:su.x)));
                float h=__bfloat162float(__float2bfloat16(__fdiv_rn(g,1.f+expf(-g))));
                out[row*768+c]=__float2bfloat16(h*u);
            }
        }
        __syncthreads();
    }
}

template<int NW,int LOW,int HIGH,bool PEER,bool COMPACT,int ORDER=0,int PANELS=2,int D=0,int M=0>
__global__ __launch_bounds__(NW*32,2) void scale_fp32_pair_cache_prefill_gate(const uint32_t* x,const uint2* d,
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
#define NARROW_REG(C) scale_fp32_pair_narrow_block<true,C,NW,PEER,D,M>(x,d,mask,pos,n,xs,ws,nullptr,out,partial,expert,column)
        if(n==1)NARROW_REG(1);
        else if(n==2)NARROW_REG(2);
        else if(n<=4)NARROW_REG(4);
        else NARROW_REG(8);
        return;
    }
    int first=0;
    while(first<n){
        int left=n-first;
#define REG(P) scale_fp32_pair_register_panel<NW,P,PEER,D,M>(x,d,mask,pos,n,xs,ws,out,expert,column,first,partial)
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



template<bool UP,int CAP,int NW=8,bool PEER_ONLY=false,int D=0,int M=0>
__device__ void scale_fp32_hoist_narrow_block(const uint32_t* x,const uint2* data,const uint2* mask,
 const int* pos,int count,const float* xs,const float* ws,const float* prob,
 __nv_bfloat16* y,float* sm,int e=blockIdx.y,int column_group=blockIdx.x) {
    constexpr int SP=UP?2:1, K=UP?2048:768, N=UP?768:2048, L=32/CAP;
    int lane=threadIdx.x%32,warp=threadIdx.x/32,part=warp%SP;
    int tile=column_group*(NW/SP)+warp/SP;
    int input=pos[min(lane/L,count-1)]/(UP?8:1);
    int selected=min(lane/4,count-1),route=pos[selected];

            int scale_index=e*1536+8*tile+2*(lane&3);
            auto sg=weight_scale_pair<7>(ws,scale_index);
            auto su=weight_scale_pair<7>(ws,scale_index+768);
    float a[4]={},b[4]={};
    for(int group=part;group<K/256;group+=SP){
        uint32_t words[2*CAP];
        #pragma unroll
        for(int j=0;j<2*CAP;j++)words[j]=x[input*(K/4)+64*group+j*L+lane%L];
        int packet=(e*(UP?192:256)+tile)*(K/256)+group;
        uint2 w[8],u[8];load_packet<D,M>(data,mask,packet,lane,w);
        if constexpr(UP)load_packet<D,M>(data,mask,packet+768,lane,u);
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
                g=__bfloat162float(__float2bfloat16(g*xs[route/8]*((j&1)?sg.y:sg.x)));
                u=__bfloat162float(__float2bfloat16(u*xs[route/8]*((j&1)?su.y:su.x)));
                float h=__bfloat162float(__float2bfloat16(__fdiv_rn(g,1.f+expf(-g))));
                y[route*N+c]=__float2bfloat16(h*u);
            }else y[route*N+c]=__float2bfloat16(a[j]*xs[route]*ws[e*N+c]*prob[route]);
        }
    }
}
template<int NW,int PANELS,bool PEER,int D,int M>
__device__ __forceinline__ void scale_fp32_hoist_register_panel(const uint32_t* x,const uint2* data,const uint2* mask,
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

            int scale_index=expert*1536+8*tile+2*(lane&3);
            auto sg=weight_scale_pair<7>(ws,scale_index);
            auto su=weight_scale_pair<7>(ws,scale_index+768);
    float a[PANELS][4]={}, b[PANELS][4]={};
    int base=(expert*192+tile)*8;
    #pragma unroll 1
    for(int group=split;group<8;group+=2){
        uint2 w[8],u[8];
        load_packet<D,M>(data,mask,base+group,lane,w);
        load_packet<D,M>(data,mask,base+768+group,lane,u);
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
                g=__bfloat162float(__float2bfloat16(g*xs[row/8]*((j&1)?sg.y:sg.x)));
                u=__bfloat162float(__float2bfloat16(u*xs[row/8]*((j&1)?su.y:su.x)));
                float h=__bfloat162float(__float2bfloat16(__fdiv_rn(g,1.f+expf(-g))));
                out[row*768+c]=__float2bfloat16(h*u);
            }
        }
        __syncthreads();
    }
}

template<int NW,int LOW,int HIGH,bool PEER,bool COMPACT,int ORDER=0,int PANELS=2,int D=0,int M=0>
__global__ __launch_bounds__(NW*32,2) void scale_fp32_hoist_cache_prefill_gate(const uint32_t* x,const uint2* d,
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
#define NARROW_REG(C) scale_fp32_hoist_narrow_block<true,C,NW,PEER,D,M>(x,d,mask,pos,n,xs,ws,nullptr,out,partial,expert,column)
        if(n==1)NARROW_REG(1);
        else if(n==2)NARROW_REG(2);
        else if(n<=4)NARROW_REG(4);
        else NARROW_REG(8);
        return;
    }
    int first=0;
    while(first<n){
        int left=n-first;
#define REG(P) scale_fp32_hoist_register_panel<NW,P,PEER,D,M>(x,d,mask,pos,n,xs,ws,out,expert,column,first,partial)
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



template<bool UP,int CAP,int NW=8,bool PEER_ONLY=false,int D=0,int M=0>
__device__ void scale_bf16_pair_cg_narrow_block(const uint32_t* x,const uint2* data,const uint2* mask,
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
        uint2 w[8],u[8];load_packet<D,M>(data,mask,packet,lane,w);
        if constexpr(UP)load_packet<D,M>(data,mask,packet+768,lane,u);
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
            int scale_index=e*1536+8*tile+2*(lane&3);
            auto sg=weight_scale_pair<8>(ws,scale_index);
            auto su=weight_scale_pair<8>(ws,scale_index+768);

        for(int j=0;j<2;j++){
            int c=8*tile+2*(lane&3)+j;
            if constexpr(UP){
                float g=__fadd_rn(PEER_ONLY?a[j]:sm[j*(NW*32)+threadIdx.x],sm[j*(NW*32)+threadIdx.x+32]);
                float u=__fadd_rn(PEER_ONLY?b[j]:sm[(2+j)*(NW*32)+threadIdx.x],sm[(2+j)*(NW*32)+threadIdx.x+32]);
                g=__bfloat162float(__float2bfloat16(g*xs[route/8]*((j&1)?sg.y:sg.x)));
                u=__bfloat162float(__float2bfloat16(u*xs[route/8]*((j&1)?su.y:su.x)));
                float h=__bfloat162float(__float2bfloat16(__fdiv_rn(g,1.f+expf(-g))));
                y[route*N+c]=__float2bfloat16(h*u);
            }else y[route*N+c]=__float2bfloat16(a[j]*xs[route]*ws[e*N+c]*prob[route]);
        }
    }
}
template<int NW,int PANELS,bool PEER,int D,int M>
__device__ __forceinline__ void scale_bf16_pair_cg_register_panel(const uint32_t* x,const uint2* data,const uint2* mask,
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
        load_packet<D,M>(data,mask,base+group,lane,w);
        load_packet<D,M>(data,mask,base+768+group,lane,u);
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
            int scale_index=expert*1536+8*tile+2*(lane&3);
            auto sg=weight_scale_pair<8>(ws,scale_index);
            auto su=weight_scale_pair<8>(ws,scale_index+768);

            #pragma unroll
            for(int j=0;j<4;j++){
                int row=routes[p][j/2];
                if(row<0)continue;
                int c=tile*8+2*(lane%4)+j%2;
                int slot=j*stride+threadIdx.x;
                float g=__fadd_rn(__fadd_rn(0.f,PEER?a[p][j]:partial[slot]),partial[slot+32]);
                float u=__fadd_rn(__fadd_rn(0.f,PEER?b[p][j]:partial[slot+4*stride]),partial[slot+4*stride+32]);
                g=__bfloat162float(__float2bfloat16(g*xs[row/8]*((j&1)?sg.y:sg.x)));
                u=__bfloat162float(__float2bfloat16(u*xs[row/8]*((j&1)?su.y:su.x)));
                float h=__bfloat162float(__float2bfloat16(__fdiv_rn(g,1.f+expf(-g))));
                out[row*768+c]=__float2bfloat16(h*u);
            }
        }
        __syncthreads();
    }
}

template<int NW,int LOW,int HIGH,bool PEER,bool COMPACT,int ORDER=0,int PANELS=2,int D=0,int M=0>
__global__ __launch_bounds__(NW*32,2) void scale_bf16_pair_cg_cache_prefill_gate(const uint32_t* x,const uint2* d,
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
#define NARROW_REG(C) scale_bf16_pair_cg_narrow_block<true,C,NW,PEER,D,M>(x,d,mask,pos,n,xs,ws,nullptr,out,partial,expert,column)
        if(n==1)NARROW_REG(1);
        else if(n==2)NARROW_REG(2);
        else if(n<=4)NARROW_REG(4);
        else NARROW_REG(8);
        return;
    }
    int first=0;
    while(first<n){
        int left=n-first;
#define REG(P) scale_bf16_pair_cg_register_panel<NW,P,PEER,D,M>(x,d,mask,pos,n,xs,ws,out,expert,column,first,partial)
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



template<bool UP,int CAP,int NW=8,bool PEER_ONLY=false,int D=0,int M=0>
__device__ void scale_bf16_pair_nc_narrow_block(const uint32_t* x,const uint2* data,const uint2* mask,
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
        uint2 w[8],u[8];load_packet<D,M>(data,mask,packet,lane,w);
        if constexpr(UP)load_packet<D,M>(data,mask,packet+768,lane,u);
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
            int scale_index=e*1536+8*tile+2*(lane&3);
            auto sg=weight_scale_pair<9>(ws,scale_index);
            auto su=weight_scale_pair<9>(ws,scale_index+768);

        for(int j=0;j<2;j++){
            int c=8*tile+2*(lane&3)+j;
            if constexpr(UP){
                float g=__fadd_rn(PEER_ONLY?a[j]:sm[j*(NW*32)+threadIdx.x],sm[j*(NW*32)+threadIdx.x+32]);
                float u=__fadd_rn(PEER_ONLY?b[j]:sm[(2+j)*(NW*32)+threadIdx.x],sm[(2+j)*(NW*32)+threadIdx.x+32]);
                g=__bfloat162float(__float2bfloat16(g*xs[route/8]*((j&1)?sg.y:sg.x)));
                u=__bfloat162float(__float2bfloat16(u*xs[route/8]*((j&1)?su.y:su.x)));
                float h=__bfloat162float(__float2bfloat16(__fdiv_rn(g,1.f+expf(-g))));
                y[route*N+c]=__float2bfloat16(h*u);
            }else y[route*N+c]=__float2bfloat16(a[j]*xs[route]*ws[e*N+c]*prob[route]);
        }
    }
}
template<int NW,int PANELS,bool PEER,int D,int M>
__device__ __forceinline__ void scale_bf16_pair_nc_register_panel(const uint32_t* x,const uint2* data,const uint2* mask,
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
        load_packet<D,M>(data,mask,base+group,lane,w);
        load_packet<D,M>(data,mask,base+768+group,lane,u);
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
            int scale_index=expert*1536+8*tile+2*(lane&3);
            auto sg=weight_scale_pair<9>(ws,scale_index);
            auto su=weight_scale_pair<9>(ws,scale_index+768);

            #pragma unroll
            for(int j=0;j<4;j++){
                int row=routes[p][j/2];
                if(row<0)continue;
                int c=tile*8+2*(lane%4)+j%2;
                int slot=j*stride+threadIdx.x;
                float g=__fadd_rn(__fadd_rn(0.f,PEER?a[p][j]:partial[slot]),partial[slot+32]);
                float u=__fadd_rn(__fadd_rn(0.f,PEER?b[p][j]:partial[slot+4*stride]),partial[slot+4*stride+32]);
                g=__bfloat162float(__float2bfloat16(g*xs[row/8]*((j&1)?sg.y:sg.x)));
                u=__bfloat162float(__float2bfloat16(u*xs[row/8]*((j&1)?su.y:su.x)));
                float h=__bfloat162float(__float2bfloat16(__fdiv_rn(g,1.f+expf(-g))));
                out[row*768+c]=__float2bfloat16(h*u);
            }
        }
        __syncthreads();
    }
}

template<int NW,int LOW,int HIGH,bool PEER,bool COMPACT,int ORDER=0,int PANELS=2,int D=0,int M=0>
__global__ __launch_bounds__(NW*32,2) void scale_bf16_pair_nc_cache_prefill_gate(const uint32_t* x,const uint2* d,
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
#define NARROW_REG(C) scale_bf16_pair_nc_narrow_block<true,C,NW,PEER,D,M>(x,d,mask,pos,n,xs,ws,nullptr,out,partial,expert,column)
        if(n==1)NARROW_REG(1);
        else if(n==2)NARROW_REG(2);
        else if(n<=4)NARROW_REG(4);
        else NARROW_REG(8);
        return;
    }
    int first=0;
    while(first<n){
        int left=n-first;
#define REG(P) scale_bf16_pair_nc_register_panel<NW,P,PEER,D,M>(x,d,mask,pos,n,xs,ws,out,expert,column,first,partial)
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
 if(m<48 || m>112)return -1;
 switch(mode){
case 0: if(m>=104) scale_clone_cache_prefill_gate<4,4,32,true,true,16,2,3,3><<<6144,128,4096,stream>>>(x,d,mask,place,counts,m,xs,ws,out); else scale_clone_cache_prefill_gate<4,4,32,true,true,16,2,3,0><<<6144,128,4096,stream>>>(x,d,mask,place,counts,m,xs,ws,out); break;
case 1: if(m>=104) scale_bf16_scalar_cache_prefill_gate<4,4,32,true,true,16,2,3,3><<<6144,128,4096,stream>>>(x,d,mask,place,counts,m,xs,ws,out); else scale_bf16_scalar_cache_prefill_gate<4,4,32,true,true,16,2,3,0><<<6144,128,4096,stream>>>(x,d,mask,place,counts,m,xs,ws,out); break;
case 2: if(m>=104) scale_bf16_pair_cache_prefill_gate<4,4,32,true,true,16,2,3,3><<<6144,128,4096,stream>>>(x,d,mask,place,counts,m,xs,ws,out); else scale_bf16_pair_cache_prefill_gate<4,4,32,true,true,16,2,3,0><<<6144,128,4096,stream>>>(x,d,mask,place,counts,m,xs,ws,out); break;
case 3: if(m>=104) scale_bf16_narrow_pair_cache_prefill_gate<4,4,32,true,true,16,2,3,3><<<6144,128,4096,stream>>>(x,d,mask,place,counts,m,xs,ws,out); else scale_bf16_narrow_pair_cache_prefill_gate<4,4,32,true,true,16,2,3,0><<<6144,128,4096,stream>>>(x,d,mask,place,counts,m,xs,ws,out); break;
case 4: if(m>=104) scale_bf16_panel_pair_cache_prefill_gate<4,4,32,true,true,16,2,3,3><<<6144,128,4096,stream>>>(x,d,mask,place,counts,m,xs,ws,out); else scale_bf16_panel_pair_cache_prefill_gate<4,4,32,true,true,16,2,3,0><<<6144,128,4096,stream>>>(x,d,mask,place,counts,m,xs,ws,out); break;
case 5: if(m>=104) scale_bf16_hoist_cache_prefill_gate<4,4,32,true,true,16,2,3,3><<<6144,128,4096,stream>>>(x,d,mask,place,counts,m,xs,ws,out); else scale_bf16_hoist_cache_prefill_gate<4,4,32,true,true,16,2,3,0><<<6144,128,4096,stream>>>(x,d,mask,place,counts,m,xs,ws,out); break;
case 6: if(m>=104) scale_fp32_pair_cache_prefill_gate<4,4,32,true,true,16,2,3,3><<<6144,128,4096,stream>>>(x,d,mask,place,counts,m,xs,ws,out); else scale_fp32_pair_cache_prefill_gate<4,4,32,true,true,16,2,3,0><<<6144,128,4096,stream>>>(x,d,mask,place,counts,m,xs,ws,out); break;
case 7: if(m>=104) scale_fp32_hoist_cache_prefill_gate<4,4,32,true,true,16,2,3,3><<<6144,128,4096,stream>>>(x,d,mask,place,counts,m,xs,ws,out); else scale_fp32_hoist_cache_prefill_gate<4,4,32,true,true,16,2,3,0><<<6144,128,4096,stream>>>(x,d,mask,place,counts,m,xs,ws,out); break;
case 8: if(m>=104) scale_bf16_pair_cg_cache_prefill_gate<4,4,32,true,true,16,2,3,3><<<6144,128,4096,stream>>>(x,d,mask,place,counts,m,xs,ws,out); else scale_bf16_pair_cg_cache_prefill_gate<4,4,32,true,true,16,2,3,0><<<6144,128,4096,stream>>>(x,d,mask,place,counts,m,xs,ws,out); break;
case 9: if(m>=104) scale_bf16_pair_nc_cache_prefill_gate<4,4,32,true,true,16,2,3,3><<<6144,128,4096,stream>>>(x,d,mask,place,counts,m,xs,ws,out); else scale_bf16_pair_nc_cache_prefill_gate<4,4,32,true,true,16,2,3,0><<<6144,128,4096,stream>>>(x,d,mask,place,counts,m,xs,ws,out); break;
default:return -1;
}
return cudaGetLastError();
}
