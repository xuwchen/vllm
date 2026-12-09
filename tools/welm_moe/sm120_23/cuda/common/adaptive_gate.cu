#include "narrow_prefill.cu"

// Map every (expert, output column group) to exactly one CTA. The layout
// interleaves adjacent experts without moving weights or changing FP32 sums.
template<int NW,int RESIDENT,bool PIPE,bool UP=true,int GROUP=0,int MIN_EXCLUSIVE=0,bool LISTED=false>
__global__ __launch_bounds__(NW*32,RESIDENT) void adaptive_gate(const uint32_t* x,
 const uint2* data,const uint2* mask,const int* rows,const int* counts,int m,
 const float* xs,const float* ws,__nv_bfloat16* out,int interleave,bool wide_panel,const float* prob=nullptr,const int* schedule=nullptr) {
    constexpr int LAYOUT = 0;
    extern __shared__ __align__(16) unsigned char mem[];
    constexpr int split=UP?2:1, columns=(UP?192:256)/NW;
    int work=blockIdx.x,expert,column;
    if constexpr(GROUP){
        int stripe=work/GROUP;
        expert=(stripe/columns)*GROUP+work%GROUP;
        column=stripe%columns;
    }else{
        int local=work%(columns*interleave);
        expert=(work/(columns*interleave))*interleave+local%interleave;
        column=local/interleave;
    }
    if constexpr(LISTED){
        expert=schedule[expert];
        if(expert<0)return;
    }
    int n=counts[expert];
    if(n<=MIN_EXCLUSIVE)return;
    const int* pos=rows+expert*m;
    if(n<=(UP?(PIPE?8:4):2)){
#define AD_SMALL(C) narrow_block<UP,C,NW,(LAYOUT==11 || LAYOUT==13)>(x,data,mask,pos,n,xs,ws,prob,out,reinterpret_cast<float*>(mem),expert,column)
        if(n==1){AD_SMALL(1);}else if(n==2){AD_SMALL(2);}else if(n<=4){AD_SMALL(4);}else{AD_SMALL(8);}
        return;
    }
    int first=0;
    if constexpr(LAYOUT>=1 && LAYOUT<=10){
        static_assert(UP && PIPE && NW==4);
        if constexpr(LAYOUT==7){
            for(;n-first>32;first+=48)
                pipeline_block<NW,2,3,8,true,true,true,false,true>(x,data,mask,pos,n,xs,ws,prob,out,first,mem,expert,column);
        }
        if constexpr(LAYOUT==1 || LAYOUT==5 || LAYOUT==10){
            for(;n-first>32;first+=48)
                pipeline_block<NW,2,3,8,true,true,true,false>(x,data,mask,pos,n,xs,ws,prob,out,first,mem,expert,column);
        }
        if constexpr(LAYOUT<=2){
            for(;n-first>16;first+=32)
                pipeline_block<NW,2,2,8,true,true,true,false>(x,data,mask,pos,n,xs,ws,prob,out,first,mem,expert,column);
        }
        if constexpr(LAYOUT>=5 && LAYOUT<=7){
            for(;n-first>16;first+=32)
                pipeline_block<NW,2,2,8,true,true,true,true,true>(x,data,mask,pos,n,xs,ws,prob,out,first,mem,expert,column);
        }
        if constexpr(LAYOUT>=8){
            constexpr int banks=LAYOUT==8 ? 2 : 3;
            if constexpr(LAYOUT!=10){
                for(;n-first>32;first+=48)
                    pipeline_block<NW,2,3,8,true,true,true,true,false,banks>(x,data,mask,pos,n,xs,ws,prob,out,first,mem,expert,column);
            }
            for(;n-first>16;first+=32)
                pipeline_block<NW,2,2,8,true,true,true,true,false,banks>(x,data,mask,pos,n,xs,ws,prob,out,first,mem,expert,column);
        }
        for(;first<n;first+=16)
            pipeline_block<NW,2,1,8,true,true,true,LAYOUT!=4>(x,data,mask,pos,n,xs,ws,prob,out,first,mem,expert,column);
        return;
    }
    // Reuse a K packet across four 16-row MMA panels for popular experts.
    if constexpr(LAYOUT==14 || LAYOUT==15 || LAYOUT==16){
        constexpr int threshold=LAYOUT==15?32:48;
        for(;n-first>threshold;first+=64){
            if constexpr(LAYOUT==16)
                pipeline_block<NW,split,4,8,true,UP,true,true,false,3>(x,data,mask,pos,n,xs,ws,prob,out,first,mem,expert,column);
            else
                pipeline_block<NW,split,4,8,true,UP,true,false>(x,data,mask,pos,n,xs,ws,prob,out,first,mem,expert,column);
        }
    }
    if(wide_panel){
        for(;n-first>32;first+=48)
            pipeline_block<NW,split,3,8,true,UP,true,false,false,0,(LAYOUT==12 || LAYOUT==13)>(x,data,mask,pos,n,xs,ws,prob,out,first,mem,expert,column);
    }
    for(;first<n;first+=32){
        if(n-first>16)pipeline_block<NW,split,2,8,true,UP,true,PIPE,false,0,(LAYOUT==12 || LAYOUT==13)>(x,data,mask,pos,n,xs,ws,prob,out,first,mem,expert,column);
        else pipeline_block<NW,split,1,8,true,UP,true,PIPE,false,0,(LAYOUT==12 || LAYOUT==13)>(x,data,mask,pos,n,xs,ws,prob,out,first,mem,expert,column);
    }
}
#ifndef MOE_DEPLOY_PANEL
extern "C" int adaptive_launch(const uint32_t* x,const uint2* d,const uint2* mask,const int* rows,
 const int* counts,int m,const float* xs,const float* ws,__nv_bfloat16* y,int nw,int resident,
 int interleave,int wide,cudaStream_t stream) {
    int bytes=max(max(m>=136?32768:16384,wide?24576:0),nw*32*8*4);
#define AD_RUN(N,B,P) adaptive_gate<N,B,P><<<128*(192/N),N*32,bytes,stream>>>(x,d,mask,rows,counts,m,xs,ws,y,interleave,wide)
#define AD_PIPE(N,B) if(m>=136){AD_RUN(N,B,true);}else{AD_RUN(N,B,false);}
#define AD_OCC(N) if(resident==1){AD_PIPE(N,1)}else{AD_PIPE(N,2)}
    switch(nw){case 4:{AD_OCC(4)}break;case 8:{AD_OCC(8)}break;case 16:{AD_OCC(16)}break; default:return -1;}
    return cudaGetLastError();
}

extern "C" int adaptive_down_launch(const uint32_t* x,const uint2* d,const uint2* mask,const int* rows,
 const int* counts,int m,const float* xs,const float* ws,const float* prob,__nv_bfloat16* y,int nw,int resident,
 int interleave,int wide,cudaStream_t stream) {
    int bytes=max(max(m>=56?16384:8192,wide?12288:0),nw*32*4*4);
#define DD_RUN(N,B,P) adaptive_gate<N,B,P,false><<<128*(256/N),N*32,bytes,stream>>>(x,d,mask,rows,counts,m,xs,ws,y,interleave,wide,prob)
#define DD_PIPE(N,B) if(m>=56){DD_RUN(N,B,true);}else{DD_RUN(N,B,false);}
#define DD_OCC(N) if(resident==1){DD_PIPE(N,1)}else{DD_PIPE(N,2)}
    switch(nw){case 4:{DD_OCC(4)}break;case 8:{DD_OCC(8)}break;case 16:{DD_OCC(16)}break; default:return -1;}
    return cudaGetLastError();
}

#endif
