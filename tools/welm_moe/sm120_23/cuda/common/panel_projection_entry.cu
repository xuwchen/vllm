#define MOE_DEPLOY_PANEL
#define narrow_launch previous_narrow_launch
#include "adaptive_gate.cu"
#undef narrow_launch

// Only gate/up in the measured customer prefill range uses this specialization.
#ifndef PANEL_PROJECTION_ENTRY
#define PANEL_PROJECTION_ENTRY narrow_launch
#endif
extern "C" int PANEL_PROJECTION_ENTRY(const uint32_t* x,const uint2* data,const uint2* mask,const int* rows,
 const int* counts,int m,const float* xs,const float* ws,const float* prob,__nv_bfloat16* out,
 int up,int threshold,int pipe,cudaStream_t stream){
    if(!up || m<48 || m>288)
        return previous_narrow_launch(x,data,mask,rows,counts,m,xs,ws,prob,out,up,threshold,pipe,stream);
    constexpr int warps=4, ctas_per_sm=2, blocks=128*48;
    if(m>=136){
        adaptive_gate<warps,ctas_per_sm,true><<<blocks,128,32768,stream>>>(
            x,data,mask,rows,counts,m,xs,ws,out,4,true,nullptr);
    }else{
        adaptive_gate<warps,ctas_per_sm,false><<<blocks,128,24576,stream>>>(
            x,data,mask,rows,counts,m,xs,ws,out,16,true,nullptr);
    }
    return cudaGetLastError();
}
