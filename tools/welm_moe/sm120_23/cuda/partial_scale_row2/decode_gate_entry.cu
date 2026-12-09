// Build the two existing entry points separately to retain their fallback paths.
#ifdef PARTIAL_MAX
#define partial_gate_launch fallback_partial_gate
#include "partial_gate.cu"
#undef partial_gate_launch
#else
#define valid_launch fallback_valid_gate
#include "../common/vertical_valid.cu"
#undef valid_launch
#endif
#include "reuse_decode_kernel.cuh"

#ifdef PARTIAL_MAX
#ifndef PANEL_PARTIAL_ENTRY
#define PANEL_PARTIAL_ENTRY partial_gate_launch
#endif
extern "C" int PANEL_PARTIAL_ENTRY(const uint32_t* x,const uint2* data,const uint2* mask,
 const int* ids,const float* scale,const float* ws,__nv_bfloat16* y,float* maxima,
 const int* real,int routes,cudaStream_t stream){
    if(routes!=16)return fallback_partial_gate(x,data,mask,ids,scale,ws,y,maxima,real,routes,stream);
    reuse_decode<1,8,true,true><<<96*routes,256,0,stream>>>(x,data,mask,ids,scale,ws,y,maxima,real,2,0);
    return cudaGetLastError();
}
#else
#ifndef PANEL_VALID_ENTRY
#define PANEL_VALID_ENTRY valid_launch
#endif
extern "C" int PANEL_VALID_ENTRY(const uint32_t* x,const uint2* data,const uint2* mask,
 const int* ids,const float* scale,const float* ws,__nv_bfloat16* y,const int* real,int routes,cudaStream_t stream){
    if(routes!=32 && routes!=64)return fallback_valid_gate(x,data,mask,ids,scale,ws,y,real,routes,stream);
    reuse_decode<1,8,true,false><<<96*routes,256,0,stream>>>(x,data,mask,ids,scale,ws,y,nullptr,real,routes/8,0);
    return cudaGetLastError();
}
#endif
