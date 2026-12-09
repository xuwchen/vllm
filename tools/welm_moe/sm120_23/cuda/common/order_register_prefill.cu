// Explore the tiling of experts and output channels without splitting a launch.
#define register_gate_launch register_screen_launch
#include "register_prefill_gate.cu"
#undef register_gate_launch

extern "C" int register_gate_launch(const uint32_t* x,const uint2* d,const uint2* mask,
 const int* place,const int* counts,int m,const float* xs,const float* ws,__nv_bfloat16* out,
 int mode,cudaStream_t stream){
#define ORDERED(W,L,I,P) register_prefill_gate<W,L,32,true,true,I,P><<<128*(192/W),W*32,W*32*8*4,stream>>>(x,d,mask,place,counts,m,xs,ws,out)
    switch(mode){
        case 0: ORDERED(4,4,16,2);break;
        case 1: ORDERED(4,4,1,2);break;
        case 2: ORDERED(4,4,4,2);break;
        case 3: ORDERED(4,4,8,2);break;
        case 4: ORDERED(4,4,32,2);break;
        case 5: ORDERED(4,4,64,2);break;
        case 6: ORDERED(4,4,128,2);break;
        case 7: ORDERED(2,4,16,2);break;
        case 8: ORDERED(8,4,32,2);break;
        case 9: ORDERED(16,4,16,2);break;
        case 10: ORDERED(4,8,16,2);break;
        case 11: ORDERED(4,2,16,2);break;
        case 12: ORDERED(4,4,16,1);break;
        case 13: ORDERED(4,4,16,3);break;
        default: return -1;
    }
    return cudaGetLastError();
}
