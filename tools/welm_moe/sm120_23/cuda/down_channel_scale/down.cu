#ifndef MOE_DOWN_HELPERS_ONLY
#include "../common/vertical_prefill.cu"
#endif

// The current W2 payload packs six of the seven 64-bit fragments in pairs.
template<bool STREAM_DATA,bool STREAM_PLANE,int SHARED_WEIGHT=0>
__device__ __forceinline__ void down_packet(const uint2* data,const uint2* masks,
                                            int packet,int lane,uint2 (&w)[8]){
    int data_packet=(SHARED_WEIGHT&1)?packet%(256*3):packet;
    int plane_packet=(SHARED_WEIGHT&2)?packet%(256*3):packet;
    const uint2* base=data+data_packet*224;
    uint2 mask;
    if constexpr(STREAM_PLANE){
        asm("ld.global.cs.v2.u32 {%0,%1}, [%2];":"=r"(mask.x),"=r"(mask.y):"l"(masks+plane_packet*32+lane));
    }else mask=masks[plane_packet*32+lane];
    if constexpr(STREAM_DATA){
        #pragma unroll
        for(int pair=0;pair<3;pair++){
            uint4 v;
            const uint4* p=reinterpret_cast<const uint4*>(base)+pair*32+lane;
            asm("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];":"=r"(v.x),"=r"(v.y),"=r"(v.z),"=r"(v.w):"l"(p));
            w[2*pair]=make_uint2(v.x,v.y);
            w[2*pair+1]=make_uint2(v.z,v.w);
        }
        asm("ld.global.cs.v2.u32 {%0,%1}, [%2];":"=r"(w[6].x),"=r"(w[6].y):"l"(base+6*32+lane));
    }else read_paired_down(base,lane,w);
    restore_packet(mask,w);
}


template<int STORAGE,int GROUP,int TILE>
__device__ __forceinline__ float2 read_down_pair(const float* ws,int expert,int col){
    int idx=((expert/GROUP*(2048/TILE)+col/TILE)*GROUP+expert%GROUP)*TILE+col%TILE;
    if constexpr(STORAGE==0)return *reinterpret_cast<const float2*>(ws+idx);
    if constexpr(STORAGE==1)return __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(reinterpret_cast<const __nv_bfloat16*>(ws)+idx));
    const auto* data=reinterpret_cast<const unsigned char*>(ws);
    unsigned low=*reinterpret_cast<const unsigned short*>(data+idx);
    unsigned high=data[128*2048+idx/4]>>(2*(idx%4));
    unsigned a=(low&255)|((high&3)<<8), b=(low>>8)|(((high>>2)&3)<<8);
    return make_float2(__uint_as_float((14336+a)<<16),__uint_as_float((14336+b)<<16));
}
template<int PANELS,bool STREAM_DATA,bool STREAM_PLANE,int OUTPUT_MODE=0,int SHARED_WEIGHT=0>
__device__ __forceinline__ void scale_clone_down_rows(const uint32_t* x,const uint2* data,const uint2* mask,
 const int* positions,int count,int first,const float* xs,const float* ws,const float* probability,
 __nv_bfloat16* out,int expert,int tile){
    int lane=threadIdx.x%32;
    int rows[PANELS][2];
    const uint32_t* input[PANELS][2];
    #pragma unroll
    for(int p=0;p<PANELS;p++){
        #pragma unroll
        for(int h=0;h<2;h++){
            int at=first+16*p+8*h+lane/4;
            rows[p][h]=at<count?positions[at]:-1;
            input[p][h]=x+max(0,rows[p][h])*192+lane%4;
        }
    }
    float a[PANELS][4]={};
    #pragma unroll 1
    for(int group=0;group<3;group++){
        uint2 w[8];
        down_packet<STREAM_DATA,STREAM_PLANE,SHARED_WEIGHT>(data,mask,(expert*256+tile)*3+group,lane,w);
        #pragma unroll
        for(int j=0;j<8;j++){
            #pragma unroll
            for(int p=0;p<PANELS;p++){
                int off=group*64+j*8;
                const uint32_t* lo=input[p][0]+off;
                const uint32_t* hi=input[p][1]+off;
                fullmma(a[p],lo[0],hi[0],lo[4],hi[4],w[j]);
            }
        }
    }
    #pragma unroll
    for(int p=0;p<PANELS;p++){
        if constexpr(OUTPUT_MODE==0){
            #pragma unroll
            for(int j=0;j<4;j++){
                int row=rows[p][j/2];
                if(row<0)continue;
                int col=tile*8+2*(lane%4)+j%2;
                out[row*2048+col]=__float2bfloat16(a[p][j]*xs[row]*ws[expert*2048+col]*probability[row]);
            }
        }else{
            int col=tile*8+2*(lane%4);
            const float* scales=ws+expert*2048+col;
            float2 scale;
            if constexpr(OUTPUT_MODE==5)scale=make_float2(scales[0],scales[1]);
            else scale=*reinterpret_cast<const float2*>(scales);
            #pragma unroll
            for(int h=0;h<2;h++){
                int row=rows[p][h];
                if(row<0)continue;
                float xscale=xs[row],weight=probability[row];
                float lo=a[p][2*h]*xscale*scale.x*weight;
                float hi=a[p][2*h+1]*xscale*scale.y*weight;
                auto* dst=out+row*2048+col;
                if constexpr(OUTPUT_MODE==6){
                    dst[0]=__float2bfloat16(lo);
                    dst[1]=__float2bfloat16(hi);
                }else{
                    auto pair=__floats2bfloat162_rn(lo,hi);
                    if constexpr(OUTPUT_MODE==2)
                        asm volatile("st.global.cs.b32 [%0],%1;"::"l"(dst),"r"(__builtin_bit_cast(unsigned,static_cast<__nv_bfloat162_raw>(pair))):"memory");
                    else if constexpr(OUTPUT_MODE==3)
                        asm volatile("st.global.cg.b32 [%0],%1;"::"l"(dst),"r"(__builtin_bit_cast(unsigned,static_cast<__nv_bfloat162_raw>(pair))):"memory");
                    else if constexpr(OUTPUT_MODE==4)
                        asm volatile("st.global.wt.b32 [%0],%1;"::"l"(dst),"r"(__builtin_bit_cast(unsigned,static_cast<__nv_bfloat162_raw>(pair))):"memory");
                    else *reinterpret_cast<__nv_bfloat162*>(dst)=pair;
                }
            }
        }
    }
}


template<int W,int ORDER,int PANELS,bool DATA,bool PLANE>
__global__ __launch_bounds__(W*32,2) void scale_clone_register_prefill_down(const uint32_t* x,const uint2* data,
 const uint2* mask,const int* place,const int* counts,int m,const float* xs,const float* ws,
 const float* probability,__nv_bfloat16* out){
    constexpr int cols=256/W;
    int local=blockIdx.x%(cols*ORDER);
    int expert=(blockIdx.x/(cols*ORDER))*ORDER+local%ORDER;
    int tile=local/ORDER*W+threadIdx.x/32;
    int n=counts[expert];
    const int* pos=place+expert*m;
    for(int first=0;first<n;){
#define CALC(P) scale_clone_down_rows<P,DATA,PLANE>(x,data,mask,pos,n,first,xs,ws,probability,out,expert,tile)
        if(PANELS==1 || n-first<=16){CALC(1);first+=16;}
        else if(PANELS==2 || n-first<=32){CALC(2);first+=32;}
        else{CALC(3);first+=48;}
    }
}


#undef CALC

template<int PANELS,bool STREAM_DATA,bool STREAM_PLANE,int OUTPUT_MODE=0,int SHARED_WEIGHT=0>
__device__ __forceinline__ void scale_fp32_pair_late_down_rows(const uint32_t* x,const uint2* data,const uint2* mask,
 const int* positions,int count,int first,const float* xs,const float* ws,const float* probability,
 __nv_bfloat16* out,int expert,int tile){
    int lane=threadIdx.x%32;
    int rows[PANELS][2];
    const uint32_t* input[PANELS][2];
    #pragma unroll
    for(int p=0;p<PANELS;p++){
        #pragma unroll
        for(int h=0;h<2;h++){
            int at=first+16*p+8*h+lane/4;
            rows[p][h]=at<count?positions[at]:-1;
            input[p][h]=x+max(0,rows[p][h])*192+lane%4;
        }
    }
    float a[PANELS][4]={};
    #pragma unroll 1
    for(int group=0;group<3;group++){
        uint2 w[8];
        down_packet<STREAM_DATA,STREAM_PLANE,SHARED_WEIGHT>(data,mask,(expert*256+tile)*3+group,lane,w);
        #pragma unroll
        for(int j=0;j<8;j++){
            #pragma unroll
            for(int p=0;p<PANELS;p++){
                int off=group*64+j*8;
                const uint32_t* lo=input[p][0]+off;
                const uint32_t* hi=input[p][1]+off;
                fullmma(a[p],lo[0],hi[0],lo[4],hi[4],w[j]);
            }
        }
    }
    float2 pair=read_down_pair<0,1,2048>(ws,expert,tile*8+2*(lane%4));
    #pragma unroll
    for(int p=0;p<PANELS;p++){
        if constexpr(OUTPUT_MODE==0){
            #pragma unroll
            for(int j=0;j<4;j++){
                int row=rows[p][j/2];
                if(row<0)continue;
                int col=tile*8+2*(lane%4)+j%2;
                out[row*2048+col]=__float2bfloat16(a[p][j]*xs[row]*((j&1)?pair.y:pair.x)*probability[row]);
            }
        }else{
            int col=tile*8+2*(lane%4);
            const float* scales=ws+expert*2048+col;
            float2 scale;
            if constexpr(OUTPUT_MODE==5)scale=make_float2(scales[0],scales[1]);
            else scale=*reinterpret_cast<const float2*>(scales);
            #pragma unroll
            for(int h=0;h<2;h++){
                int row=rows[p][h];
                if(row<0)continue;
                float xscale=xs[row],weight=probability[row];
                float lo=a[p][2*h]*xscale*scale.x*weight;
                float hi=a[p][2*h+1]*xscale*scale.y*weight;
                auto* dst=out+row*2048+col;
                if constexpr(OUTPUT_MODE==6){
                    dst[0]=__float2bfloat16(lo);
                    dst[1]=__float2bfloat16(hi);
                }else{
                    auto pair=__floats2bfloat162_rn(lo,hi);
                    if constexpr(OUTPUT_MODE==2)
                        asm volatile("st.global.cs.b32 [%0],%1;"::"l"(dst),"r"(__builtin_bit_cast(unsigned,static_cast<__nv_bfloat162_raw>(pair))):"memory");
                    else if constexpr(OUTPUT_MODE==3)
                        asm volatile("st.global.cg.b32 [%0],%1;"::"l"(dst),"r"(__builtin_bit_cast(unsigned,static_cast<__nv_bfloat162_raw>(pair))):"memory");
                    else if constexpr(OUTPUT_MODE==4)
                        asm volatile("st.global.wt.b32 [%0],%1;"::"l"(dst),"r"(__builtin_bit_cast(unsigned,static_cast<__nv_bfloat162_raw>(pair))):"memory");
                    else *reinterpret_cast<__nv_bfloat162*>(dst)=pair;
                }
            }
        }
    }
}


template<int W,int ORDER,int PANELS,bool DATA,bool PLANE>
__global__ __launch_bounds__(W*32,2) void scale_fp32_pair_late_register_prefill_down(const uint32_t* x,const uint2* data,
 const uint2* mask,const int* place,const int* counts,int m,const float* xs,const float* ws,
 const float* probability,__nv_bfloat16* out){
    constexpr int cols=256/W;
    int local=blockIdx.x%(cols*ORDER);
    int expert=(blockIdx.x/(cols*ORDER))*ORDER+local%ORDER;
    int tile=local/ORDER*W+threadIdx.x/32;
    int n=counts[expert];
    const int* pos=place+expert*m;
    for(int first=0;first<n;){
#define CALC(P) scale_fp32_pair_late_down_rows<P,DATA,PLANE>(x,data,mask,pos,n,first,xs,ws,probability,out,expert,tile)
        if(PANELS==1 || n-first<=16){CALC(1);first+=16;}
        else if(PANELS==2 || n-first<=32){CALC(2);first+=32;}
        else{CALC(3);first+=48;}
    }
}


#undef CALC

template<int PANELS,bool STREAM_DATA,bool STREAM_PLANE,int OUTPUT_MODE=0,int SHARED_WEIGHT=0>
__device__ __forceinline__ void scale_fp32_pair_early_down_rows(const uint32_t* x,const uint2* data,const uint2* mask,
 const int* positions,int count,int first,const float* xs,const float* ws,const float* probability,
 __nv_bfloat16* out,int expert,int tile){
    int lane=threadIdx.x%32;
    int rows[PANELS][2];
    const uint32_t* input[PANELS][2];
    #pragma unroll
    for(int p=0;p<PANELS;p++){
        #pragma unroll
        for(int h=0;h<2;h++){
            int at=first+16*p+8*h+lane/4;
            rows[p][h]=at<count?positions[at]:-1;
            input[p][h]=x+max(0,rows[p][h])*192+lane%4;
        }
    }
    float2 pair=read_down_pair<0,1,2048>(ws,expert,tile*8+2*(lane%4));
    float a[PANELS][4]={};
    #pragma unroll 1
    for(int group=0;group<3;group++){
        uint2 w[8];
        down_packet<STREAM_DATA,STREAM_PLANE,SHARED_WEIGHT>(data,mask,(expert*256+tile)*3+group,lane,w);
        #pragma unroll
        for(int j=0;j<8;j++){
            #pragma unroll
            for(int p=0;p<PANELS;p++){
                int off=group*64+j*8;
                const uint32_t* lo=input[p][0]+off;
                const uint32_t* hi=input[p][1]+off;
                fullmma(a[p],lo[0],hi[0],lo[4],hi[4],w[j]);
            }
        }
    }
    #pragma unroll
    for(int p=0;p<PANELS;p++){
        if constexpr(OUTPUT_MODE==0){
            #pragma unroll
            for(int j=0;j<4;j++){
                int row=rows[p][j/2];
                if(row<0)continue;
                int col=tile*8+2*(lane%4)+j%2;
                out[row*2048+col]=__float2bfloat16(a[p][j]*xs[row]*((j&1)?pair.y:pair.x)*probability[row]);
            }
        }else{
            int col=tile*8+2*(lane%4);
            const float* scales=ws+expert*2048+col;
            float2 scale;
            if constexpr(OUTPUT_MODE==5)scale=make_float2(scales[0],scales[1]);
            else scale=*reinterpret_cast<const float2*>(scales);
            #pragma unroll
            for(int h=0;h<2;h++){
                int row=rows[p][h];
                if(row<0)continue;
                float xscale=xs[row],weight=probability[row];
                float lo=a[p][2*h]*xscale*scale.x*weight;
                float hi=a[p][2*h+1]*xscale*scale.y*weight;
                auto* dst=out+row*2048+col;
                if constexpr(OUTPUT_MODE==6){
                    dst[0]=__float2bfloat16(lo);
                    dst[1]=__float2bfloat16(hi);
                }else{
                    auto pair=__floats2bfloat162_rn(lo,hi);
                    if constexpr(OUTPUT_MODE==2)
                        asm volatile("st.global.cs.b32 [%0],%1;"::"l"(dst),"r"(__builtin_bit_cast(unsigned,static_cast<__nv_bfloat162_raw>(pair))):"memory");
                    else if constexpr(OUTPUT_MODE==3)
                        asm volatile("st.global.cg.b32 [%0],%1;"::"l"(dst),"r"(__builtin_bit_cast(unsigned,static_cast<__nv_bfloat162_raw>(pair))):"memory");
                    else if constexpr(OUTPUT_MODE==4)
                        asm volatile("st.global.wt.b32 [%0],%1;"::"l"(dst),"r"(__builtin_bit_cast(unsigned,static_cast<__nv_bfloat162_raw>(pair))):"memory");
                    else *reinterpret_cast<__nv_bfloat162*>(dst)=pair;
                }
            }
        }
    }
}


template<int W,int ORDER,int PANELS,bool DATA,bool PLANE>
__global__ __launch_bounds__(W*32,2) void scale_fp32_pair_early_register_prefill_down(const uint32_t* x,const uint2* data,
 const uint2* mask,const int* place,const int* counts,int m,const float* xs,const float* ws,
 const float* probability,__nv_bfloat16* out){
    constexpr int cols=256/W;
    int local=blockIdx.x%(cols*ORDER);
    int expert=(blockIdx.x/(cols*ORDER))*ORDER+local%ORDER;
    int tile=local/ORDER*W+threadIdx.x/32;
    int n=counts[expert];
    const int* pos=place+expert*m;
    for(int first=0;first<n;){
#define CALC(P) scale_fp32_pair_early_down_rows<P,DATA,PLANE>(x,data,mask,pos,n,first,xs,ws,probability,out,expert,tile)
        if(PANELS==1 || n-first<=16){CALC(1);first+=16;}
        else if(PANELS==2 || n-first<=32){CALC(2);first+=32;}
        else{CALC(3);first+=48;}
    }
}


#undef CALC

template<int PANELS,bool STREAM_DATA,bool STREAM_PLANE,int OUTPUT_MODE=0,int SHARED_WEIGHT=0>
__device__ __forceinline__ void scale_bf16_scalar_down_rows(const uint32_t* x,const uint2* data,const uint2* mask,
 const int* positions,int count,int first,const float* xs,const float* ws,const float* probability,
 __nv_bfloat16* out,int expert,int tile){
    int lane=threadIdx.x%32;
    int rows[PANELS][2];
    const uint32_t* input[PANELS][2];
    #pragma unroll
    for(int p=0;p<PANELS;p++){
        #pragma unroll
        for(int h=0;h<2;h++){
            int at=first+16*p+8*h+lane/4;
            rows[p][h]=at<count?positions[at]:-1;
            input[p][h]=x+max(0,rows[p][h])*192+lane%4;
        }
    }
    float a[PANELS][4]={};
    #pragma unroll 1
    for(int group=0;group<3;group++){
        uint2 w[8];
        down_packet<STREAM_DATA,STREAM_PLANE,SHARED_WEIGHT>(data,mask,(expert*256+tile)*3+group,lane,w);
        #pragma unroll
        for(int j=0;j<8;j++){
            #pragma unroll
            for(int p=0;p<PANELS;p++){
                int off=group*64+j*8;
                const uint32_t* lo=input[p][0]+off;
                const uint32_t* hi=input[p][1]+off;
                fullmma(a[p],lo[0],hi[0],lo[4],hi[4],w[j]);
            }
        }
    }
    #pragma unroll
    for(int p=0;p<PANELS;p++){
        if constexpr(OUTPUT_MODE==0){
            #pragma unroll
            for(int j=0;j<4;j++){
                int row=rows[p][j/2];
                if(row<0)continue;
                int col=tile*8+2*(lane%4)+j%2;
                out[row*2048+col]=__float2bfloat16(a[p][j]*xs[row]*__bfloat162float(reinterpret_cast<const __nv_bfloat16*>(ws)[expert*2048+col])*probability[row]);
            }
        }else{
            int col=tile*8+2*(lane%4);
            const float* scales=ws+expert*2048+col;
            float2 scale;
            if constexpr(OUTPUT_MODE==5)scale=make_float2(scales[0],scales[1]);
            else scale=*reinterpret_cast<const float2*>(scales);
            #pragma unroll
            for(int h=0;h<2;h++){
                int row=rows[p][h];
                if(row<0)continue;
                float xscale=xs[row],weight=probability[row];
                float lo=a[p][2*h]*xscale*scale.x*weight;
                float hi=a[p][2*h+1]*xscale*scale.y*weight;
                auto* dst=out+row*2048+col;
                if constexpr(OUTPUT_MODE==6){
                    dst[0]=__float2bfloat16(lo);
                    dst[1]=__float2bfloat16(hi);
                }else{
                    auto pair=__floats2bfloat162_rn(lo,hi);
                    if constexpr(OUTPUT_MODE==2)
                        asm volatile("st.global.cs.b32 [%0],%1;"::"l"(dst),"r"(__builtin_bit_cast(unsigned,static_cast<__nv_bfloat162_raw>(pair))):"memory");
                    else if constexpr(OUTPUT_MODE==3)
                        asm volatile("st.global.cg.b32 [%0],%1;"::"l"(dst),"r"(__builtin_bit_cast(unsigned,static_cast<__nv_bfloat162_raw>(pair))):"memory");
                    else if constexpr(OUTPUT_MODE==4)
                        asm volatile("st.global.wt.b32 [%0],%1;"::"l"(dst),"r"(__builtin_bit_cast(unsigned,static_cast<__nv_bfloat162_raw>(pair))):"memory");
                    else *reinterpret_cast<__nv_bfloat162*>(dst)=pair;
                }
            }
        }
    }
}


template<int W,int ORDER,int PANELS,bool DATA,bool PLANE>
__global__ __launch_bounds__(W*32,2) void scale_bf16_scalar_register_prefill_down(const uint32_t* x,const uint2* data,
 const uint2* mask,const int* place,const int* counts,int m,const float* xs,const float* ws,
 const float* probability,__nv_bfloat16* out){
    constexpr int cols=256/W;
    int local=blockIdx.x%(cols*ORDER);
    int expert=(blockIdx.x/(cols*ORDER))*ORDER+local%ORDER;
    int tile=local/ORDER*W+threadIdx.x/32;
    int n=counts[expert];
    const int* pos=place+expert*m;
    for(int first=0;first<n;){
#define CALC(P) scale_bf16_scalar_down_rows<P,DATA,PLANE>(x,data,mask,pos,n,first,xs,ws,probability,out,expert,tile)
        if(PANELS==1 || n-first<=16){CALC(1);first+=16;}
        else if(PANELS==2 || n-first<=32){CALC(2);first+=32;}
        else{CALC(3);first+=48;}
    }
}


#undef CALC

template<int PANELS,bool STREAM_DATA,bool STREAM_PLANE,int OUTPUT_MODE=0,int SHARED_WEIGHT=0>
__device__ __forceinline__ void scale_bf16_pair_late_down_rows(const uint32_t* x,const uint2* data,const uint2* mask,
 const int* positions,int count,int first,const float* xs,const float* ws,const float* probability,
 __nv_bfloat16* out,int expert,int tile){
    int lane=threadIdx.x%32;
    int rows[PANELS][2];
    const uint32_t* input[PANELS][2];
    #pragma unroll
    for(int p=0;p<PANELS;p++){
        #pragma unroll
        for(int h=0;h<2;h++){
            int at=first+16*p+8*h+lane/4;
            rows[p][h]=at<count?positions[at]:-1;
            input[p][h]=x+max(0,rows[p][h])*192+lane%4;
        }
    }
    float a[PANELS][4]={};
    #pragma unroll 1
    for(int group=0;group<3;group++){
        uint2 w[8];
        down_packet<STREAM_DATA,STREAM_PLANE,SHARED_WEIGHT>(data,mask,(expert*256+tile)*3+group,lane,w);
        #pragma unroll
        for(int j=0;j<8;j++){
            #pragma unroll
            for(int p=0;p<PANELS;p++){
                int off=group*64+j*8;
                const uint32_t* lo=input[p][0]+off;
                const uint32_t* hi=input[p][1]+off;
                fullmma(a[p],lo[0],hi[0],lo[4],hi[4],w[j]);
            }
        }
    }
    float2 pair=read_down_pair<1,1,2048>(ws,expert,tile*8+2*(lane%4));
    #pragma unroll
    for(int p=0;p<PANELS;p++){
        if constexpr(OUTPUT_MODE==0){
            #pragma unroll
            for(int j=0;j<4;j++){
                int row=rows[p][j/2];
                if(row<0)continue;
                int col=tile*8+2*(lane%4)+j%2;
                out[row*2048+col]=__float2bfloat16(a[p][j]*xs[row]*((j&1)?pair.y:pair.x)*probability[row]);
            }
        }else{
            int col=tile*8+2*(lane%4);
            const float* scales=ws+expert*2048+col;
            float2 scale;
            if constexpr(OUTPUT_MODE==5)scale=make_float2(scales[0],scales[1]);
            else scale=*reinterpret_cast<const float2*>(scales);
            #pragma unroll
            for(int h=0;h<2;h++){
                int row=rows[p][h];
                if(row<0)continue;
                float xscale=xs[row],weight=probability[row];
                float lo=a[p][2*h]*xscale*scale.x*weight;
                float hi=a[p][2*h+1]*xscale*scale.y*weight;
                auto* dst=out+row*2048+col;
                if constexpr(OUTPUT_MODE==6){
                    dst[0]=__float2bfloat16(lo);
                    dst[1]=__float2bfloat16(hi);
                }else{
                    auto pair=__floats2bfloat162_rn(lo,hi);
                    if constexpr(OUTPUT_MODE==2)
                        asm volatile("st.global.cs.b32 [%0],%1;"::"l"(dst),"r"(__builtin_bit_cast(unsigned,static_cast<__nv_bfloat162_raw>(pair))):"memory");
                    else if constexpr(OUTPUT_MODE==3)
                        asm volatile("st.global.cg.b32 [%0],%1;"::"l"(dst),"r"(__builtin_bit_cast(unsigned,static_cast<__nv_bfloat162_raw>(pair))):"memory");
                    else if constexpr(OUTPUT_MODE==4)
                        asm volatile("st.global.wt.b32 [%0],%1;"::"l"(dst),"r"(__builtin_bit_cast(unsigned,static_cast<__nv_bfloat162_raw>(pair))):"memory");
                    else *reinterpret_cast<__nv_bfloat162*>(dst)=pair;
                }
            }
        }
    }
}


template<int W,int ORDER,int PANELS,bool DATA,bool PLANE>
__global__ __launch_bounds__(W*32,2) void scale_bf16_pair_late_register_prefill_down(const uint32_t* x,const uint2* data,
 const uint2* mask,const int* place,const int* counts,int m,const float* xs,const float* ws,
 const float* probability,__nv_bfloat16* out){
    constexpr int cols=256/W;
    int local=blockIdx.x%(cols*ORDER);
    int expert=(blockIdx.x/(cols*ORDER))*ORDER+local%ORDER;
    int tile=local/ORDER*W+threadIdx.x/32;
    int n=counts[expert];
    const int* pos=place+expert*m;
    for(int first=0;first<n;){
#define CALC(P) scale_bf16_pair_late_down_rows<P,DATA,PLANE>(x,data,mask,pos,n,first,xs,ws,probability,out,expert,tile)
        if(PANELS==1 || n-first<=16){CALC(1);first+=16;}
        else if(PANELS==2 || n-first<=32){CALC(2);first+=32;}
        else{CALC(3);first+=48;}
    }
}


#undef CALC

template<int PANELS,bool STREAM_DATA,bool STREAM_PLANE,int OUTPUT_MODE=0,int SHARED_WEIGHT=0>
__device__ __forceinline__ void scale_bf16_pair_early_down_rows(const uint32_t* x,const uint2* data,const uint2* mask,
 const int* positions,int count,int first,const float* xs,const float* ws,const float* probability,
 __nv_bfloat16* out,int expert,int tile){
    int lane=threadIdx.x%32;
    int rows[PANELS][2];
    const uint32_t* input[PANELS][2];
    #pragma unroll
    for(int p=0;p<PANELS;p++){
        #pragma unroll
        for(int h=0;h<2;h++){
            int at=first+16*p+8*h+lane/4;
            rows[p][h]=at<count?positions[at]:-1;
            input[p][h]=x+max(0,rows[p][h])*192+lane%4;
        }
    }
    float2 pair=read_down_pair<1,1,2048>(ws,expert,tile*8+2*(lane%4));
    float a[PANELS][4]={};
    #pragma unroll 1
    for(int group=0;group<3;group++){
        uint2 w[8];
        down_packet<STREAM_DATA,STREAM_PLANE,SHARED_WEIGHT>(data,mask,(expert*256+tile)*3+group,lane,w);
        #pragma unroll
        for(int j=0;j<8;j++){
            #pragma unroll
            for(int p=0;p<PANELS;p++){
                int off=group*64+j*8;
                const uint32_t* lo=input[p][0]+off;
                const uint32_t* hi=input[p][1]+off;
                fullmma(a[p],lo[0],hi[0],lo[4],hi[4],w[j]);
            }
        }
    }
    #pragma unroll
    for(int p=0;p<PANELS;p++){
        if constexpr(OUTPUT_MODE==0){
            #pragma unroll
            for(int j=0;j<4;j++){
                int row=rows[p][j/2];
                if(row<0)continue;
                int col=tile*8+2*(lane%4)+j%2;
                out[row*2048+col]=__float2bfloat16(a[p][j]*xs[row]*((j&1)?pair.y:pair.x)*probability[row]);
            }
        }else{
            int col=tile*8+2*(lane%4);
            const float* scales=ws+expert*2048+col;
            float2 scale;
            if constexpr(OUTPUT_MODE==5)scale=make_float2(scales[0],scales[1]);
            else scale=*reinterpret_cast<const float2*>(scales);
            #pragma unroll
            for(int h=0;h<2;h++){
                int row=rows[p][h];
                if(row<0)continue;
                float xscale=xs[row],weight=probability[row];
                float lo=a[p][2*h]*xscale*scale.x*weight;
                float hi=a[p][2*h+1]*xscale*scale.y*weight;
                auto* dst=out+row*2048+col;
                if constexpr(OUTPUT_MODE==6){
                    dst[0]=__float2bfloat16(lo);
                    dst[1]=__float2bfloat16(hi);
                }else{
                    auto pair=__floats2bfloat162_rn(lo,hi);
                    if constexpr(OUTPUT_MODE==2)
                        asm volatile("st.global.cs.b32 [%0],%1;"::"l"(dst),"r"(__builtin_bit_cast(unsigned,static_cast<__nv_bfloat162_raw>(pair))):"memory");
                    else if constexpr(OUTPUT_MODE==3)
                        asm volatile("st.global.cg.b32 [%0],%1;"::"l"(dst),"r"(__builtin_bit_cast(unsigned,static_cast<__nv_bfloat162_raw>(pair))):"memory");
                    else if constexpr(OUTPUT_MODE==4)
                        asm volatile("st.global.wt.b32 [%0],%1;"::"l"(dst),"r"(__builtin_bit_cast(unsigned,static_cast<__nv_bfloat162_raw>(pair))):"memory");
                    else *reinterpret_cast<__nv_bfloat162*>(dst)=pair;
                }
            }
        }
    }
}


template<int W,int ORDER,int PANELS,bool DATA,bool PLANE>
__global__ __launch_bounds__(W*32,2) void scale_bf16_pair_early_register_prefill_down(const uint32_t* x,const uint2* data,
 const uint2* mask,const int* place,const int* counts,int m,const float* xs,const float* ws,
 const float* probability,__nv_bfloat16* out){
    constexpr int cols=256/W;
    int local=blockIdx.x%(cols*ORDER);
    int expert=(blockIdx.x/(cols*ORDER))*ORDER+local%ORDER;
    int tile=local/ORDER*W+threadIdx.x/32;
    int n=counts[expert];
    const int* pos=place+expert*m;
    for(int first=0;first<n;){
#define CALC(P) scale_bf16_pair_early_down_rows<P,DATA,PLANE>(x,data,mask,pos,n,first,xs,ws,probability,out,expert,tile)
        if(PANELS==1 || n-first<=16){CALC(1);first+=16;}
        else if(PANELS==2 || n-first<=32){CALC(2);first+=32;}
        else{CALC(3);first+=48;}
    }
}


#undef CALC

template<int PANELS,bool STREAM_DATA,bool STREAM_PLANE,int OUTPUT_MODE=0,int SHARED_WEIGHT=0>
__device__ __forceinline__ void scale_bf16_block_down_rows(const uint32_t* x,const uint2* data,const uint2* mask,
 const int* positions,int count,int first,const float* xs,const float* ws,const float* probability,
 __nv_bfloat16* out,int expert,int tile,float2 pair){
    int lane=threadIdx.x%32;
    int rows[PANELS][2];
    const uint32_t* input[PANELS][2];
    #pragma unroll
    for(int p=0;p<PANELS;p++){
        #pragma unroll
        for(int h=0;h<2;h++){
            int at=first+16*p+8*h+lane/4;
            rows[p][h]=at<count?positions[at]:-1;
            input[p][h]=x+max(0,rows[p][h])*192+lane%4;
        }
    }
    float a[PANELS][4]={};
    #pragma unroll 1
    for(int group=0;group<3;group++){
        uint2 w[8];
        down_packet<STREAM_DATA,STREAM_PLANE,SHARED_WEIGHT>(data,mask,(expert*256+tile)*3+group,lane,w);
        #pragma unroll
        for(int j=0;j<8;j++){
            #pragma unroll
            for(int p=0;p<PANELS;p++){
                int off=group*64+j*8;
                const uint32_t* lo=input[p][0]+off;
                const uint32_t* hi=input[p][1]+off;
                fullmma(a[p],lo[0],hi[0],lo[4],hi[4],w[j]);
            }
        }
    }
    #pragma unroll
    for(int p=0;p<PANELS;p++){
        if constexpr(OUTPUT_MODE==0){
            #pragma unroll
            for(int j=0;j<4;j++){
                int row=rows[p][j/2];
                if(row<0)continue;
                int col=tile*8+2*(lane%4)+j%2;
                out[row*2048+col]=__float2bfloat16(a[p][j]*xs[row]*((j&1)?pair.y:pair.x)*probability[row]);
            }
        }else{
            int col=tile*8+2*(lane%4);
            const float* scales=ws+expert*2048+col;
            float2 scale;
            if constexpr(OUTPUT_MODE==5)scale=make_float2(scales[0],scales[1]);
            else scale=*reinterpret_cast<const float2*>(scales);
            #pragma unroll
            for(int h=0;h<2;h++){
                int row=rows[p][h];
                if(row<0)continue;
                float xscale=xs[row],weight=probability[row];
                float lo=a[p][2*h]*xscale*scale.x*weight;
                float hi=a[p][2*h+1]*xscale*scale.y*weight;
                auto* dst=out+row*2048+col;
                if constexpr(OUTPUT_MODE==6){
                    dst[0]=__float2bfloat16(lo);
                    dst[1]=__float2bfloat16(hi);
                }else{
                    auto pair=__floats2bfloat162_rn(lo,hi);
                    if constexpr(OUTPUT_MODE==2)
                        asm volatile("st.global.cs.b32 [%0],%1;"::"l"(dst),"r"(__builtin_bit_cast(unsigned,static_cast<__nv_bfloat162_raw>(pair))):"memory");
                    else if constexpr(OUTPUT_MODE==3)
                        asm volatile("st.global.cg.b32 [%0],%1;"::"l"(dst),"r"(__builtin_bit_cast(unsigned,static_cast<__nv_bfloat162_raw>(pair))):"memory");
                    else if constexpr(OUTPUT_MODE==4)
                        asm volatile("st.global.wt.b32 [%0],%1;"::"l"(dst),"r"(__builtin_bit_cast(unsigned,static_cast<__nv_bfloat162_raw>(pair))):"memory");
                    else *reinterpret_cast<__nv_bfloat162*>(dst)=pair;
                }
            }
        }
    }
}


template<int W,int ORDER,int PANELS,bool DATA,bool PLANE>
__global__ __launch_bounds__(W*32,2) void scale_bf16_block_register_prefill_down(const uint32_t* x,const uint2* data,
 const uint2* mask,const int* place,const int* counts,int m,const float* xs,const float* ws,
 const float* probability,__nv_bfloat16* out){
    constexpr int cols=256/W;
    int local=blockIdx.x%(cols*ORDER);
    int expert=(blockIdx.x/(cols*ORDER))*ORDER+local%ORDER;
    int tile=local/ORDER*W+threadIdx.x/32;
    int n=counts[expert];
    if(!n)return;
    int lane=threadIdx.x%32;
    float2 pair=read_down_pair<1,1,2048>(ws,expert,tile*8+2*(lane%4));
    const int* pos=place+expert*m;
    for(int first=0;first<n;){
#define CALC(P) scale_bf16_block_down_rows<P,DATA,PLANE>(x,data,mask,pos,n,first,xs,ws,probability,out,expert,tile,pair)
        if(PANELS==1 || n-first<=16){CALC(1);first+=16;}
        else if(PANELS==2 || n-first<=32){CALC(2);first+=32;}
        else{CALC(3);first+=48;}
    }
}


#undef CALC

template<int PANELS,bool STREAM_DATA,bool STREAM_PLANE,int OUTPUT_MODE=0,int SHARED_WEIGHT=0>
__device__ __forceinline__ void scale_bf16_block_store2_down_rows(const uint32_t* x,const uint2* data,const uint2* mask,
 const int* positions,int count,int first,const float* xs,const float* ws,const float* probability,
 __nv_bfloat16* out,int expert,int tile,float2 pair){
    int lane=threadIdx.x%32;
    int rows[PANELS][2];
    const uint32_t* input[PANELS][2];
    #pragma unroll
    for(int p=0;p<PANELS;p++){
        #pragma unroll
        for(int h=0;h<2;h++){
            int at=first+16*p+8*h+lane/4;
            rows[p][h]=at<count?positions[at]:-1;
            input[p][h]=x+max(0,rows[p][h])*192+lane%4;
        }
    }
    float a[PANELS][4]={};
    #pragma unroll 1
    for(int group=0;group<3;group++){
        uint2 w[8];
        down_packet<STREAM_DATA,STREAM_PLANE,SHARED_WEIGHT>(data,mask,(expert*256+tile)*3+group,lane,w);
        #pragma unroll
        for(int j=0;j<8;j++){
            #pragma unroll
            for(int p=0;p<PANELS;p++){
                int off=group*64+j*8;
                const uint32_t* lo=input[p][0]+off;
                const uint32_t* hi=input[p][1]+off;
                fullmma(a[p],lo[0],hi[0],lo[4],hi[4],w[j]);
            }
        }
    }
    #pragma unroll
    for(int p=0;p<PANELS;p++){
        if constexpr(OUTPUT_MODE==0){
            #pragma unroll
            for(int h=0;h<2;h++){
                int row=rows[p][h];
                if(row<0)continue;
                int col=tile*8+2*(lane%4);
                float l=a[p][2*h]*xs[row]*pair.x*probability[row];
                float r=a[p][2*h+1]*xs[row]*pair.y*probability[row];
                *reinterpret_cast<__nv_bfloat162*>(out+row*2048+col)=__floats2bfloat162_rn(l,r);
            }
        }else{
            int col=tile*8+2*(lane%4);
            const float* scales=ws+expert*2048+col;
            float2 scale;
            if constexpr(OUTPUT_MODE==5)scale=make_float2(scales[0],scales[1]);
            else scale=*reinterpret_cast<const float2*>(scales);
            #pragma unroll
            for(int h=0;h<2;h++){
                int row=rows[p][h];
                if(row<0)continue;
                float xscale=xs[row],weight=probability[row];
                float lo=a[p][2*h]*xscale*scale.x*weight;
                float hi=a[p][2*h+1]*xscale*scale.y*weight;
                auto* dst=out+row*2048+col;
                if constexpr(OUTPUT_MODE==6){
                    dst[0]=__float2bfloat16(lo);
                    dst[1]=__float2bfloat16(hi);
                }else{
                    auto pair=__floats2bfloat162_rn(lo,hi);
                    if constexpr(OUTPUT_MODE==2)
                        asm volatile("st.global.cs.b32 [%0],%1;"::"l"(dst),"r"(__builtin_bit_cast(unsigned,static_cast<__nv_bfloat162_raw>(pair))):"memory");
                    else if constexpr(OUTPUT_MODE==3)
                        asm volatile("st.global.cg.b32 [%0],%1;"::"l"(dst),"r"(__builtin_bit_cast(unsigned,static_cast<__nv_bfloat162_raw>(pair))):"memory");
                    else if constexpr(OUTPUT_MODE==4)
                        asm volatile("st.global.wt.b32 [%0],%1;"::"l"(dst),"r"(__builtin_bit_cast(unsigned,static_cast<__nv_bfloat162_raw>(pair))):"memory");
                    else *reinterpret_cast<__nv_bfloat162*>(dst)=pair;
                }
            }
        }
    }
}


template<int W,int ORDER,int PANELS,bool DATA,bool PLANE>
__global__ __launch_bounds__(W*32,2) void scale_bf16_block_store2_register_prefill_down(const uint32_t* x,const uint2* data,
 const uint2* mask,const int* place,const int* counts,int m,const float* xs,const float* ws,
 const float* probability,__nv_bfloat16* out){
    constexpr int cols=256/W;
    int local=blockIdx.x%(cols*ORDER);
    int expert=(blockIdx.x/(cols*ORDER))*ORDER+local%ORDER;
    int tile=local/ORDER*W+threadIdx.x/32;
    int n=counts[expert];
    if(!n)return;
    int lane=threadIdx.x%32;
    float2 pair=read_down_pair<1,1,2048>(ws,expert,tile*8+2*(lane%4));
    const int* pos=place+expert*m;
    for(int first=0;first<n;){
#define CALC(P) scale_bf16_block_store2_down_rows<P,DATA,PLANE>(x,data,mask,pos,n,first,xs,ws,probability,out,expert,tile,pair)
        if(PANELS==1 || n-first<=16){CALC(1);first+=16;}
        else if(PANELS==2 || n-first<=32){CALC(2);first+=32;}
        else{CALC(3);first+=48;}
    }
}


#undef CALC

template<int PANELS,bool STREAM_DATA,bool STREAM_PLANE,int OUTPUT_MODE=0,int SHARED_WEIGHT=0>
__device__ __forceinline__ void scale_bf16_group16_tile32_early_down_rows(const uint32_t* x,const uint2* data,const uint2* mask,
 const int* positions,int count,int first,const float* xs,const float* ws,const float* probability,
 __nv_bfloat16* out,int expert,int tile){
    int lane=threadIdx.x%32;
    int rows[PANELS][2];
    const uint32_t* input[PANELS][2];
    #pragma unroll
    for(int p=0;p<PANELS;p++){
        #pragma unroll
        for(int h=0;h<2;h++){
            int at=first+16*p+8*h+lane/4;
            rows[p][h]=at<count?positions[at]:-1;
            input[p][h]=x+max(0,rows[p][h])*192+lane%4;
        }
    }
    float2 pair=read_down_pair<1,16,32>(ws,expert,tile*8+2*(lane%4));
    float a[PANELS][4]={};
    #pragma unroll 1
    for(int group=0;group<3;group++){
        uint2 w[8];
        down_packet<STREAM_DATA,STREAM_PLANE,SHARED_WEIGHT>(data,mask,(expert*256+tile)*3+group,lane,w);
        #pragma unroll
        for(int j=0;j<8;j++){
            #pragma unroll
            for(int p=0;p<PANELS;p++){
                int off=group*64+j*8;
                const uint32_t* lo=input[p][0]+off;
                const uint32_t* hi=input[p][1]+off;
                fullmma(a[p],lo[0],hi[0],lo[4],hi[4],w[j]);
            }
        }
    }
    #pragma unroll
    for(int p=0;p<PANELS;p++){
        if constexpr(OUTPUT_MODE==0){
            #pragma unroll
            for(int j=0;j<4;j++){
                int row=rows[p][j/2];
                if(row<0)continue;
                int col=tile*8+2*(lane%4)+j%2;
                out[row*2048+col]=__float2bfloat16(a[p][j]*xs[row]*((j&1)?pair.y:pair.x)*probability[row]);
            }
        }else{
            int col=tile*8+2*(lane%4);
            const float* scales=ws+expert*2048+col;
            float2 scale;
            if constexpr(OUTPUT_MODE==5)scale=make_float2(scales[0],scales[1]);
            else scale=*reinterpret_cast<const float2*>(scales);
            #pragma unroll
            for(int h=0;h<2;h++){
                int row=rows[p][h];
                if(row<0)continue;
                float xscale=xs[row],weight=probability[row];
                float lo=a[p][2*h]*xscale*scale.x*weight;
                float hi=a[p][2*h+1]*xscale*scale.y*weight;
                auto* dst=out+row*2048+col;
                if constexpr(OUTPUT_MODE==6){
                    dst[0]=__float2bfloat16(lo);
                    dst[1]=__float2bfloat16(hi);
                }else{
                    auto pair=__floats2bfloat162_rn(lo,hi);
                    if constexpr(OUTPUT_MODE==2)
                        asm volatile("st.global.cs.b32 [%0],%1;"::"l"(dst),"r"(__builtin_bit_cast(unsigned,static_cast<__nv_bfloat162_raw>(pair))):"memory");
                    else if constexpr(OUTPUT_MODE==3)
                        asm volatile("st.global.cg.b32 [%0],%1;"::"l"(dst),"r"(__builtin_bit_cast(unsigned,static_cast<__nv_bfloat162_raw>(pair))):"memory");
                    else if constexpr(OUTPUT_MODE==4)
                        asm volatile("st.global.wt.b32 [%0],%1;"::"l"(dst),"r"(__builtin_bit_cast(unsigned,static_cast<__nv_bfloat162_raw>(pair))):"memory");
                    else *reinterpret_cast<__nv_bfloat162*>(dst)=pair;
                }
            }
        }
    }
}


template<int W,int ORDER,int PANELS,bool DATA,bool PLANE>
__global__ __launch_bounds__(W*32,2) void scale_bf16_group16_tile32_early_register_prefill_down(const uint32_t* x,const uint2* data,
 const uint2* mask,const int* place,const int* counts,int m,const float* xs,const float* ws,
 const float* probability,__nv_bfloat16* out){
    constexpr int cols=256/W;
    int local=blockIdx.x%(cols*ORDER);
    int expert=(blockIdx.x/(cols*ORDER))*ORDER+local%ORDER;
    int tile=local/ORDER*W+threadIdx.x/32;
    int n=counts[expert];
    const int* pos=place+expert*m;
    for(int first=0;first<n;){
#define CALC(P) scale_bf16_group16_tile32_early_down_rows<P,DATA,PLANE>(x,data,mask,pos,n,first,xs,ws,probability,out,expert,tile)
        if(PANELS==1 || n-first<=16){CALC(1);first+=16;}
        else if(PANELS==2 || n-first<=32){CALC(2);first+=32;}
        else{CALC(3);first+=48;}
    }
}


#undef CALC

template<int PANELS,bool STREAM_DATA,bool STREAM_PLANE,int OUTPUT_MODE=0,int SHARED_WEIGHT=0>
__device__ __forceinline__ void scale_bf16_group16_tile32_block_down_rows(const uint32_t* x,const uint2* data,const uint2* mask,
 const int* positions,int count,int first,const float* xs,const float* ws,const float* probability,
 __nv_bfloat16* out,int expert,int tile,float2 pair){
    int lane=threadIdx.x%32;
    int rows[PANELS][2];
    const uint32_t* input[PANELS][2];
    #pragma unroll
    for(int p=0;p<PANELS;p++){
        #pragma unroll
        for(int h=0;h<2;h++){
            int at=first+16*p+8*h+lane/4;
            rows[p][h]=at<count?positions[at]:-1;
            input[p][h]=x+max(0,rows[p][h])*192+lane%4;
        }
    }
    float a[PANELS][4]={};
    #pragma unroll 1
    for(int group=0;group<3;group++){
        uint2 w[8];
        down_packet<STREAM_DATA,STREAM_PLANE,SHARED_WEIGHT>(data,mask,(expert*256+tile)*3+group,lane,w);
        #pragma unroll
        for(int j=0;j<8;j++){
            #pragma unroll
            for(int p=0;p<PANELS;p++){
                int off=group*64+j*8;
                const uint32_t* lo=input[p][0]+off;
                const uint32_t* hi=input[p][1]+off;
                fullmma(a[p],lo[0],hi[0],lo[4],hi[4],w[j]);
            }
        }
    }
    #pragma unroll
    for(int p=0;p<PANELS;p++){
        if constexpr(OUTPUT_MODE==0){
            #pragma unroll
            for(int j=0;j<4;j++){
                int row=rows[p][j/2];
                if(row<0)continue;
                int col=tile*8+2*(lane%4)+j%2;
                out[row*2048+col]=__float2bfloat16(a[p][j]*xs[row]*((j&1)?pair.y:pair.x)*probability[row]);
            }
        }else{
            int col=tile*8+2*(lane%4);
            const float* scales=ws+expert*2048+col;
            float2 scale;
            if constexpr(OUTPUT_MODE==5)scale=make_float2(scales[0],scales[1]);
            else scale=*reinterpret_cast<const float2*>(scales);
            #pragma unroll
            for(int h=0;h<2;h++){
                int row=rows[p][h];
                if(row<0)continue;
                float xscale=xs[row],weight=probability[row];
                float lo=a[p][2*h]*xscale*scale.x*weight;
                float hi=a[p][2*h+1]*xscale*scale.y*weight;
                auto* dst=out+row*2048+col;
                if constexpr(OUTPUT_MODE==6){
                    dst[0]=__float2bfloat16(lo);
                    dst[1]=__float2bfloat16(hi);
                }else{
                    auto pair=__floats2bfloat162_rn(lo,hi);
                    if constexpr(OUTPUT_MODE==2)
                        asm volatile("st.global.cs.b32 [%0],%1;"::"l"(dst),"r"(__builtin_bit_cast(unsigned,static_cast<__nv_bfloat162_raw>(pair))):"memory");
                    else if constexpr(OUTPUT_MODE==3)
                        asm volatile("st.global.cg.b32 [%0],%1;"::"l"(dst),"r"(__builtin_bit_cast(unsigned,static_cast<__nv_bfloat162_raw>(pair))):"memory");
                    else if constexpr(OUTPUT_MODE==4)
                        asm volatile("st.global.wt.b32 [%0],%1;"::"l"(dst),"r"(__builtin_bit_cast(unsigned,static_cast<__nv_bfloat162_raw>(pair))):"memory");
                    else *reinterpret_cast<__nv_bfloat162*>(dst)=pair;
                }
            }
        }
    }
}


template<int W,int ORDER,int PANELS,bool DATA,bool PLANE>
__global__ __launch_bounds__(W*32,2) void scale_bf16_group16_tile32_block_register_prefill_down(const uint32_t* x,const uint2* data,
 const uint2* mask,const int* place,const int* counts,int m,const float* xs,const float* ws,
 const float* probability,__nv_bfloat16* out){
    constexpr int cols=256/W;
    int local=blockIdx.x%(cols*ORDER);
    int expert=(blockIdx.x/(cols*ORDER))*ORDER+local%ORDER;
    int tile=local/ORDER*W+threadIdx.x/32;
    int n=counts[expert];
    if(!n)return;
    int lane=threadIdx.x%32;
    float2 pair=read_down_pair<1,16,32>(ws,expert,tile*8+2*(lane%4));
    const int* pos=place+expert*m;
    for(int first=0;first<n;){
#define CALC(P) scale_bf16_group16_tile32_block_down_rows<P,DATA,PLANE>(x,data,mask,pos,n,first,xs,ws,probability,out,expert,tile,pair)
        if(PANELS==1 || n-first<=16){CALC(1);first+=16;}
        else if(PANELS==2 || n-first<=32){CALC(2);first+=32;}
        else{CALC(3);first+=48;}
    }
}


#undef CALC

template<int PANELS,bool STREAM_DATA,bool STREAM_PLANE,int OUTPUT_MODE=0,int SHARED_WEIGHT=0>
__device__ __forceinline__ void scale_bf16_group16_tile8_block_down_rows(const uint32_t* x,const uint2* data,const uint2* mask,
 const int* positions,int count,int first,const float* xs,const float* ws,const float* probability,
 __nv_bfloat16* out,int expert,int tile,float2 pair){
    int lane=threadIdx.x%32;
    int rows[PANELS][2];
    const uint32_t* input[PANELS][2];
    #pragma unroll
    for(int p=0;p<PANELS;p++){
        #pragma unroll
        for(int h=0;h<2;h++){
            int at=first+16*p+8*h+lane/4;
            rows[p][h]=at<count?positions[at]:-1;
            input[p][h]=x+max(0,rows[p][h])*192+lane%4;
        }
    }
    float a[PANELS][4]={};
    #pragma unroll 1
    for(int group=0;group<3;group++){
        uint2 w[8];
        down_packet<STREAM_DATA,STREAM_PLANE,SHARED_WEIGHT>(data,mask,(expert*256+tile)*3+group,lane,w);
        #pragma unroll
        for(int j=0;j<8;j++){
            #pragma unroll
            for(int p=0;p<PANELS;p++){
                int off=group*64+j*8;
                const uint32_t* lo=input[p][0]+off;
                const uint32_t* hi=input[p][1]+off;
                fullmma(a[p],lo[0],hi[0],lo[4],hi[4],w[j]);
            }
        }
    }
    #pragma unroll
    for(int p=0;p<PANELS;p++){
        if constexpr(OUTPUT_MODE==0){
            #pragma unroll
            for(int j=0;j<4;j++){
                int row=rows[p][j/2];
                if(row<0)continue;
                int col=tile*8+2*(lane%4)+j%2;
                out[row*2048+col]=__float2bfloat16(a[p][j]*xs[row]*((j&1)?pair.y:pair.x)*probability[row]);
            }
        }else{
            int col=tile*8+2*(lane%4);
            const float* scales=ws+expert*2048+col;
            float2 scale;
            if constexpr(OUTPUT_MODE==5)scale=make_float2(scales[0],scales[1]);
            else scale=*reinterpret_cast<const float2*>(scales);
            #pragma unroll
            for(int h=0;h<2;h++){
                int row=rows[p][h];
                if(row<0)continue;
                float xscale=xs[row],weight=probability[row];
                float lo=a[p][2*h]*xscale*scale.x*weight;
                float hi=a[p][2*h+1]*xscale*scale.y*weight;
                auto* dst=out+row*2048+col;
                if constexpr(OUTPUT_MODE==6){
                    dst[0]=__float2bfloat16(lo);
                    dst[1]=__float2bfloat16(hi);
                }else{
                    auto pair=__floats2bfloat162_rn(lo,hi);
                    if constexpr(OUTPUT_MODE==2)
                        asm volatile("st.global.cs.b32 [%0],%1;"::"l"(dst),"r"(__builtin_bit_cast(unsigned,static_cast<__nv_bfloat162_raw>(pair))):"memory");
                    else if constexpr(OUTPUT_MODE==3)
                        asm volatile("st.global.cg.b32 [%0],%1;"::"l"(dst),"r"(__builtin_bit_cast(unsigned,static_cast<__nv_bfloat162_raw>(pair))):"memory");
                    else if constexpr(OUTPUT_MODE==4)
                        asm volatile("st.global.wt.b32 [%0],%1;"::"l"(dst),"r"(__builtin_bit_cast(unsigned,static_cast<__nv_bfloat162_raw>(pair))):"memory");
                    else *reinterpret_cast<__nv_bfloat162*>(dst)=pair;
                }
            }
        }
    }
}


template<int W,int ORDER,int PANELS,bool DATA,bool PLANE>
__global__ __launch_bounds__(W*32,2) void scale_bf16_group16_tile8_block_register_prefill_down(const uint32_t* x,const uint2* data,
 const uint2* mask,const int* place,const int* counts,int m,const float* xs,const float* ws,
 const float* probability,__nv_bfloat16* out){
    constexpr int cols=256/W;
    int local=blockIdx.x%(cols*ORDER);
    int expert=(blockIdx.x/(cols*ORDER))*ORDER+local%ORDER;
    int tile=local/ORDER*W+threadIdx.x/32;
    int n=counts[expert];
    if(!n)return;
    int lane=threadIdx.x%32;
    float2 pair=read_down_pair<1,16,8>(ws,expert,tile*8+2*(lane%4));
    const int* pos=place+expert*m;
    for(int first=0;first<n;){
#define CALC(P) scale_bf16_group16_tile8_block_down_rows<P,DATA,PLANE>(x,data,mask,pos,n,first,xs,ws,probability,out,expert,tile,pair)
        if(PANELS==1 || n-first<=16){CALC(1);first+=16;}
        else if(PANELS==2 || n-first<=32){CALC(2);first+=32;}
        else{CALC(3);first+=48;}
    }
}


#undef CALC

template<int PANELS,bool STREAM_DATA,bool STREAM_PLANE,int OUTPUT_MODE=0,int SHARED_WEIGHT=0>
__device__ __forceinline__ void scale_bf16_group16_tile128_block_down_rows(const uint32_t* x,const uint2* data,const uint2* mask,
 const int* positions,int count,int first,const float* xs,const float* ws,const float* probability,
 __nv_bfloat16* out,int expert,int tile,float2 pair){
    int lane=threadIdx.x%32;
    int rows[PANELS][2];
    const uint32_t* input[PANELS][2];
    #pragma unroll
    for(int p=0;p<PANELS;p++){
        #pragma unroll
        for(int h=0;h<2;h++){
            int at=first+16*p+8*h+lane/4;
            rows[p][h]=at<count?positions[at]:-1;
            input[p][h]=x+max(0,rows[p][h])*192+lane%4;
        }
    }
    float a[PANELS][4]={};
    #pragma unroll 1
    for(int group=0;group<3;group++){
        uint2 w[8];
        down_packet<STREAM_DATA,STREAM_PLANE,SHARED_WEIGHT>(data,mask,(expert*256+tile)*3+group,lane,w);
        #pragma unroll
        for(int j=0;j<8;j++){
            #pragma unroll
            for(int p=0;p<PANELS;p++){
                int off=group*64+j*8;
                const uint32_t* lo=input[p][0]+off;
                const uint32_t* hi=input[p][1]+off;
                fullmma(a[p],lo[0],hi[0],lo[4],hi[4],w[j]);
            }
        }
    }
    #pragma unroll
    for(int p=0;p<PANELS;p++){
        if constexpr(OUTPUT_MODE==0){
            #pragma unroll
            for(int j=0;j<4;j++){
                int row=rows[p][j/2];
                if(row<0)continue;
                int col=tile*8+2*(lane%4)+j%2;
                out[row*2048+col]=__float2bfloat16(a[p][j]*xs[row]*((j&1)?pair.y:pair.x)*probability[row]);
            }
        }else{
            int col=tile*8+2*(lane%4);
            const float* scales=ws+expert*2048+col;
            float2 scale;
            if constexpr(OUTPUT_MODE==5)scale=make_float2(scales[0],scales[1]);
            else scale=*reinterpret_cast<const float2*>(scales);
            #pragma unroll
            for(int h=0;h<2;h++){
                int row=rows[p][h];
                if(row<0)continue;
                float xscale=xs[row],weight=probability[row];
                float lo=a[p][2*h]*xscale*scale.x*weight;
                float hi=a[p][2*h+1]*xscale*scale.y*weight;
                auto* dst=out+row*2048+col;
                if constexpr(OUTPUT_MODE==6){
                    dst[0]=__float2bfloat16(lo);
                    dst[1]=__float2bfloat16(hi);
                }else{
                    auto pair=__floats2bfloat162_rn(lo,hi);
                    if constexpr(OUTPUT_MODE==2)
                        asm volatile("st.global.cs.b32 [%0],%1;"::"l"(dst),"r"(__builtin_bit_cast(unsigned,static_cast<__nv_bfloat162_raw>(pair))):"memory");
                    else if constexpr(OUTPUT_MODE==3)
                        asm volatile("st.global.cg.b32 [%0],%1;"::"l"(dst),"r"(__builtin_bit_cast(unsigned,static_cast<__nv_bfloat162_raw>(pair))):"memory");
                    else if constexpr(OUTPUT_MODE==4)
                        asm volatile("st.global.wt.b32 [%0],%1;"::"l"(dst),"r"(__builtin_bit_cast(unsigned,static_cast<__nv_bfloat162_raw>(pair))):"memory");
                    else *reinterpret_cast<__nv_bfloat162*>(dst)=pair;
                }
            }
        }
    }
}


template<int W,int ORDER,int PANELS,bool DATA,bool PLANE>
__global__ __launch_bounds__(W*32,2) void scale_bf16_group16_tile128_block_register_prefill_down(const uint32_t* x,const uint2* data,
 const uint2* mask,const int* place,const int* counts,int m,const float* xs,const float* ws,
 const float* probability,__nv_bfloat16* out){
    constexpr int cols=256/W;
    int local=blockIdx.x%(cols*ORDER);
    int expert=(blockIdx.x/(cols*ORDER))*ORDER+local%ORDER;
    int tile=local/ORDER*W+threadIdx.x/32;
    int n=counts[expert];
    if(!n)return;
    int lane=threadIdx.x%32;
    float2 pair=read_down_pair<1,16,128>(ws,expert,tile*8+2*(lane%4));
    const int* pos=place+expert*m;
    for(int first=0;first<n;){
#define CALC(P) scale_bf16_group16_tile128_block_down_rows<P,DATA,PLANE>(x,data,mask,pos,n,first,xs,ws,probability,out,expert,tile,pair)
        if(PANELS==1 || n-first<=16){CALC(1);first+=16;}
        else if(PANELS==2 || n-first<=32){CALC(2);first+=32;}
        else{CALC(3);first+=48;}
    }
}


#undef CALC

template<int PANELS,bool STREAM_DATA,bool STREAM_PLANE,int OUTPUT_MODE=0,int SHARED_WEIGHT=0>
__device__ __forceinline__ void scale_bf16_group8_tile32_block_down_rows(const uint32_t* x,const uint2* data,const uint2* mask,
 const int* positions,int count,int first,const float* xs,const float* ws,const float* probability,
 __nv_bfloat16* out,int expert,int tile,float2 pair){
    int lane=threadIdx.x%32;
    int rows[PANELS][2];
    const uint32_t* input[PANELS][2];
    #pragma unroll
    for(int p=0;p<PANELS;p++){
        #pragma unroll
        for(int h=0;h<2;h++){
            int at=first+16*p+8*h+lane/4;
            rows[p][h]=at<count?positions[at]:-1;
            input[p][h]=x+max(0,rows[p][h])*192+lane%4;
        }
    }
    float a[PANELS][4]={};
    #pragma unroll 1
    for(int group=0;group<3;group++){
        uint2 w[8];
        down_packet<STREAM_DATA,STREAM_PLANE,SHARED_WEIGHT>(data,mask,(expert*256+tile)*3+group,lane,w);
        #pragma unroll
        for(int j=0;j<8;j++){
            #pragma unroll
            for(int p=0;p<PANELS;p++){
                int off=group*64+j*8;
                const uint32_t* lo=input[p][0]+off;
                const uint32_t* hi=input[p][1]+off;
                fullmma(a[p],lo[0],hi[0],lo[4],hi[4],w[j]);
            }
        }
    }
    #pragma unroll
    for(int p=0;p<PANELS;p++){
        if constexpr(OUTPUT_MODE==0){
            #pragma unroll
            for(int j=0;j<4;j++){
                int row=rows[p][j/2];
                if(row<0)continue;
                int col=tile*8+2*(lane%4)+j%2;
                out[row*2048+col]=__float2bfloat16(a[p][j]*xs[row]*((j&1)?pair.y:pair.x)*probability[row]);
            }
        }else{
            int col=tile*8+2*(lane%4);
            const float* scales=ws+expert*2048+col;
            float2 scale;
            if constexpr(OUTPUT_MODE==5)scale=make_float2(scales[0],scales[1]);
            else scale=*reinterpret_cast<const float2*>(scales);
            #pragma unroll
            for(int h=0;h<2;h++){
                int row=rows[p][h];
                if(row<0)continue;
                float xscale=xs[row],weight=probability[row];
                float lo=a[p][2*h]*xscale*scale.x*weight;
                float hi=a[p][2*h+1]*xscale*scale.y*weight;
                auto* dst=out+row*2048+col;
                if constexpr(OUTPUT_MODE==6){
                    dst[0]=__float2bfloat16(lo);
                    dst[1]=__float2bfloat16(hi);
                }else{
                    auto pair=__floats2bfloat162_rn(lo,hi);
                    if constexpr(OUTPUT_MODE==2)
                        asm volatile("st.global.cs.b32 [%0],%1;"::"l"(dst),"r"(__builtin_bit_cast(unsigned,static_cast<__nv_bfloat162_raw>(pair))):"memory");
                    else if constexpr(OUTPUT_MODE==3)
                        asm volatile("st.global.cg.b32 [%0],%1;"::"l"(dst),"r"(__builtin_bit_cast(unsigned,static_cast<__nv_bfloat162_raw>(pair))):"memory");
                    else if constexpr(OUTPUT_MODE==4)
                        asm volatile("st.global.wt.b32 [%0],%1;"::"l"(dst),"r"(__builtin_bit_cast(unsigned,static_cast<__nv_bfloat162_raw>(pair))):"memory");
                    else *reinterpret_cast<__nv_bfloat162*>(dst)=pair;
                }
            }
        }
    }
}


template<int W,int ORDER,int PANELS,bool DATA,bool PLANE>
__global__ __launch_bounds__(W*32,2) void scale_bf16_group8_tile32_block_register_prefill_down(const uint32_t* x,const uint2* data,
 const uint2* mask,const int* place,const int* counts,int m,const float* xs,const float* ws,
 const float* probability,__nv_bfloat16* out){
    constexpr int cols=256/W;
    int local=blockIdx.x%(cols*ORDER);
    int expert=(blockIdx.x/(cols*ORDER))*ORDER+local%ORDER;
    int tile=local/ORDER*W+threadIdx.x/32;
    int n=counts[expert];
    if(!n)return;
    int lane=threadIdx.x%32;
    float2 pair=read_down_pair<1,8,32>(ws,expert,tile*8+2*(lane%4));
    const int* pos=place+expert*m;
    for(int first=0;first<n;){
#define CALC(P) scale_bf16_group8_tile32_block_down_rows<P,DATA,PLANE>(x,data,mask,pos,n,first,xs,ws,probability,out,expert,tile,pair)
        if(PANELS==1 || n-first<=16){CALC(1);first+=16;}
        else if(PANELS==2 || n-first<=32){CALC(2);first+=32;}
        else{CALC(3);first+=48;}
    }
}


#undef CALC

template<int PANELS,bool STREAM_DATA,bool STREAM_PLANE,int OUTPUT_MODE=0,int SHARED_WEIGHT=0>
__device__ __forceinline__ void scale_fp32_block_down_rows(const uint32_t* x,const uint2* data,const uint2* mask,
 const int* positions,int count,int first,const float* xs,const float* ws,const float* probability,
 __nv_bfloat16* out,int expert,int tile,float2 pair){
    int lane=threadIdx.x%32;
    int rows[PANELS][2];
    const uint32_t* input[PANELS][2];
    #pragma unroll
    for(int p=0;p<PANELS;p++){
        #pragma unroll
        for(int h=0;h<2;h++){
            int at=first+16*p+8*h+lane/4;
            rows[p][h]=at<count?positions[at]:-1;
            input[p][h]=x+max(0,rows[p][h])*192+lane%4;
        }
    }
    float a[PANELS][4]={};
    #pragma unroll 1
    for(int group=0;group<3;group++){
        uint2 w[8];
        down_packet<STREAM_DATA,STREAM_PLANE,SHARED_WEIGHT>(data,mask,(expert*256+tile)*3+group,lane,w);
        #pragma unroll
        for(int j=0;j<8;j++){
            #pragma unroll
            for(int p=0;p<PANELS;p++){
                int off=group*64+j*8;
                const uint32_t* lo=input[p][0]+off;
                const uint32_t* hi=input[p][1]+off;
                fullmma(a[p],lo[0],hi[0],lo[4],hi[4],w[j]);
            }
        }
    }
    #pragma unroll
    for(int p=0;p<PANELS;p++){
        if constexpr(OUTPUT_MODE==0){
            #pragma unroll
            for(int j=0;j<4;j++){
                int row=rows[p][j/2];
                if(row<0)continue;
                int col=tile*8+2*(lane%4)+j%2;
                out[row*2048+col]=__float2bfloat16(a[p][j]*xs[row]*((j&1)?pair.y:pair.x)*probability[row]);
            }
        }else{
            int col=tile*8+2*(lane%4);
            const float* scales=ws+expert*2048+col;
            float2 scale;
            if constexpr(OUTPUT_MODE==5)scale=make_float2(scales[0],scales[1]);
            else scale=*reinterpret_cast<const float2*>(scales);
            #pragma unroll
            for(int h=0;h<2;h++){
                int row=rows[p][h];
                if(row<0)continue;
                float xscale=xs[row],weight=probability[row];
                float lo=a[p][2*h]*xscale*scale.x*weight;
                float hi=a[p][2*h+1]*xscale*scale.y*weight;
                auto* dst=out+row*2048+col;
                if constexpr(OUTPUT_MODE==6){
                    dst[0]=__float2bfloat16(lo);
                    dst[1]=__float2bfloat16(hi);
                }else{
                    auto pair=__floats2bfloat162_rn(lo,hi);
                    if constexpr(OUTPUT_MODE==2)
                        asm volatile("st.global.cs.b32 [%0],%1;"::"l"(dst),"r"(__builtin_bit_cast(unsigned,static_cast<__nv_bfloat162_raw>(pair))):"memory");
                    else if constexpr(OUTPUT_MODE==3)
                        asm volatile("st.global.cg.b32 [%0],%1;"::"l"(dst),"r"(__builtin_bit_cast(unsigned,static_cast<__nv_bfloat162_raw>(pair))):"memory");
                    else if constexpr(OUTPUT_MODE==4)
                        asm volatile("st.global.wt.b32 [%0],%1;"::"l"(dst),"r"(__builtin_bit_cast(unsigned,static_cast<__nv_bfloat162_raw>(pair))):"memory");
                    else *reinterpret_cast<__nv_bfloat162*>(dst)=pair;
                }
            }
        }
    }
}


template<int W,int ORDER,int PANELS,bool DATA,bool PLANE>
__global__ __launch_bounds__(W*32,2) void scale_fp32_block_register_prefill_down(const uint32_t* x,const uint2* data,
 const uint2* mask,const int* place,const int* counts,int m,const float* xs,const float* ws,
 const float* probability,__nv_bfloat16* out){
    constexpr int cols=256/W;
    int local=blockIdx.x%(cols*ORDER);
    int expert=(blockIdx.x/(cols*ORDER))*ORDER+local%ORDER;
    int tile=local/ORDER*W+threadIdx.x/32;
    int n=counts[expert];
    if(!n)return;
    int lane=threadIdx.x%32;
    float2 pair=read_down_pair<0,1,2048>(ws,expert,tile*8+2*(lane%4));
    const int* pos=place+expert*m;
    for(int first=0;first<n;){
#define CALC(P) scale_fp32_block_down_rows<P,DATA,PLANE>(x,data,mask,pos,n,first,xs,ws,probability,out,expert,tile,pair)
        if(PANELS==1 || n-first<=16){CALC(1);first+=16;}
        else if(PANELS==2 || n-first<=32){CALC(2);first+=32;}
        else{CALC(3);first+=48;}
    }
}


#undef CALC

template<int PANELS,bool STREAM_DATA,bool STREAM_PLANE,int OUTPUT_MODE=0,int SHARED_WEIGHT=0>
__device__ __forceinline__ void scale_tenbit_block_down_rows(const uint32_t* x,const uint2* data,const uint2* mask,
 const int* positions,int count,int first,const float* xs,const float* ws,const float* probability,
 __nv_bfloat16* out,int expert,int tile,float2 pair){
    int lane=threadIdx.x%32;
    int rows[PANELS][2];
    const uint32_t* input[PANELS][2];
    #pragma unroll
    for(int p=0;p<PANELS;p++){
        #pragma unroll
        for(int h=0;h<2;h++){
            int at=first+16*p+8*h+lane/4;
            rows[p][h]=at<count?positions[at]:-1;
            input[p][h]=x+max(0,rows[p][h])*192+lane%4;
        }
    }
    float a[PANELS][4]={};
    #pragma unroll 1
    for(int group=0;group<3;group++){
        uint2 w[8];
        down_packet<STREAM_DATA,STREAM_PLANE,SHARED_WEIGHT>(data,mask,(expert*256+tile)*3+group,lane,w);
        #pragma unroll
        for(int j=0;j<8;j++){
            #pragma unroll
            for(int p=0;p<PANELS;p++){
                int off=group*64+j*8;
                const uint32_t* lo=input[p][0]+off;
                const uint32_t* hi=input[p][1]+off;
                fullmma(a[p],lo[0],hi[0],lo[4],hi[4],w[j]);
            }
        }
    }
    #pragma unroll
    for(int p=0;p<PANELS;p++){
        if constexpr(OUTPUT_MODE==0){
            #pragma unroll
            for(int j=0;j<4;j++){
                int row=rows[p][j/2];
                if(row<0)continue;
                int col=tile*8+2*(lane%4)+j%2;
                out[row*2048+col]=__float2bfloat16(a[p][j]*xs[row]*((j&1)?pair.y:pair.x)*probability[row]);
            }
        }else{
            int col=tile*8+2*(lane%4);
            const float* scales=ws+expert*2048+col;
            float2 scale;
            if constexpr(OUTPUT_MODE==5)scale=make_float2(scales[0],scales[1]);
            else scale=*reinterpret_cast<const float2*>(scales);
            #pragma unroll
            for(int h=0;h<2;h++){
                int row=rows[p][h];
                if(row<0)continue;
                float xscale=xs[row],weight=probability[row];
                float lo=a[p][2*h]*xscale*scale.x*weight;
                float hi=a[p][2*h+1]*xscale*scale.y*weight;
                auto* dst=out+row*2048+col;
                if constexpr(OUTPUT_MODE==6){
                    dst[0]=__float2bfloat16(lo);
                    dst[1]=__float2bfloat16(hi);
                }else{
                    auto pair=__floats2bfloat162_rn(lo,hi);
                    if constexpr(OUTPUT_MODE==2)
                        asm volatile("st.global.cs.b32 [%0],%1;"::"l"(dst),"r"(__builtin_bit_cast(unsigned,static_cast<__nv_bfloat162_raw>(pair))):"memory");
                    else if constexpr(OUTPUT_MODE==3)
                        asm volatile("st.global.cg.b32 [%0],%1;"::"l"(dst),"r"(__builtin_bit_cast(unsigned,static_cast<__nv_bfloat162_raw>(pair))):"memory");
                    else if constexpr(OUTPUT_MODE==4)
                        asm volatile("st.global.wt.b32 [%0],%1;"::"l"(dst),"r"(__builtin_bit_cast(unsigned,static_cast<__nv_bfloat162_raw>(pair))):"memory");
                    else *reinterpret_cast<__nv_bfloat162*>(dst)=pair;
                }
            }
        }
    }
}


template<int W,int ORDER,int PANELS,bool DATA,bool PLANE>
__global__ __launch_bounds__(W*32,2) void scale_tenbit_block_register_prefill_down(const uint32_t* x,const uint2* data,
 const uint2* mask,const int* place,const int* counts,int m,const float* xs,const float* ws,
 const float* probability,__nv_bfloat16* out){
    constexpr int cols=256/W;
    int local=blockIdx.x%(cols*ORDER);
    int expert=(blockIdx.x/(cols*ORDER))*ORDER+local%ORDER;
    int tile=local/ORDER*W+threadIdx.x/32;
    int n=counts[expert];
    if(!n)return;
    int lane=threadIdx.x%32;
    float2 pair=read_down_pair<2,1,2048>(ws,expert,tile*8+2*(lane%4));
    const int* pos=place+expert*m;
    for(int first=0;first<n;){
#define CALC(P) scale_tenbit_block_down_rows<P,DATA,PLANE>(x,data,mask,pos,n,first,xs,ws,probability,out,expert,tile,pair)
        if(PANELS==1 || n-first<=16){CALC(1);first+=16;}
        else if(PANELS==2 || n-first<=32){CALC(2);first+=32;}
        else{CALC(3);first+=48;}
    }
}


#undef CALC

template<int PANELS,bool STREAM_DATA,bool STREAM_PLANE,int OUTPUT_MODE=0,int SHARED_WEIGHT=0>
__device__ __forceinline__ void scale_tenbit_group16_tile32_block_down_rows(const uint32_t* x,const uint2* data,const uint2* mask,
 const int* positions,int count,int first,const float* xs,const float* ws,const float* probability,
 __nv_bfloat16* out,int expert,int tile,float2 pair){
    int lane=threadIdx.x%32;
    int rows[PANELS][2];
    const uint32_t* input[PANELS][2];
    #pragma unroll
    for(int p=0;p<PANELS;p++){
        #pragma unroll
        for(int h=0;h<2;h++){
            int at=first+16*p+8*h+lane/4;
            rows[p][h]=at<count?positions[at]:-1;
            input[p][h]=x+max(0,rows[p][h])*192+lane%4;
        }
    }
    float a[PANELS][4]={};
    #pragma unroll 1
    for(int group=0;group<3;group++){
        uint2 w[8];
        down_packet<STREAM_DATA,STREAM_PLANE,SHARED_WEIGHT>(data,mask,(expert*256+tile)*3+group,lane,w);
        #pragma unroll
        for(int j=0;j<8;j++){
            #pragma unroll
            for(int p=0;p<PANELS;p++){
                int off=group*64+j*8;
                const uint32_t* lo=input[p][0]+off;
                const uint32_t* hi=input[p][1]+off;
                fullmma(a[p],lo[0],hi[0],lo[4],hi[4],w[j]);
            }
        }
    }
    #pragma unroll
    for(int p=0;p<PANELS;p++){
        if constexpr(OUTPUT_MODE==0){
            #pragma unroll
            for(int j=0;j<4;j++){
                int row=rows[p][j/2];
                if(row<0)continue;
                int col=tile*8+2*(lane%4)+j%2;
                out[row*2048+col]=__float2bfloat16(a[p][j]*xs[row]*((j&1)?pair.y:pair.x)*probability[row]);
            }
        }else{
            int col=tile*8+2*(lane%4);
            const float* scales=ws+expert*2048+col;
            float2 scale;
            if constexpr(OUTPUT_MODE==5)scale=make_float2(scales[0],scales[1]);
            else scale=*reinterpret_cast<const float2*>(scales);
            #pragma unroll
            for(int h=0;h<2;h++){
                int row=rows[p][h];
                if(row<0)continue;
                float xscale=xs[row],weight=probability[row];
                float lo=a[p][2*h]*xscale*scale.x*weight;
                float hi=a[p][2*h+1]*xscale*scale.y*weight;
                auto* dst=out+row*2048+col;
                if constexpr(OUTPUT_MODE==6){
                    dst[0]=__float2bfloat16(lo);
                    dst[1]=__float2bfloat16(hi);
                }else{
                    auto pair=__floats2bfloat162_rn(lo,hi);
                    if constexpr(OUTPUT_MODE==2)
                        asm volatile("st.global.cs.b32 [%0],%1;"::"l"(dst),"r"(__builtin_bit_cast(unsigned,static_cast<__nv_bfloat162_raw>(pair))):"memory");
                    else if constexpr(OUTPUT_MODE==3)
                        asm volatile("st.global.cg.b32 [%0],%1;"::"l"(dst),"r"(__builtin_bit_cast(unsigned,static_cast<__nv_bfloat162_raw>(pair))):"memory");
                    else if constexpr(OUTPUT_MODE==4)
                        asm volatile("st.global.wt.b32 [%0],%1;"::"l"(dst),"r"(__builtin_bit_cast(unsigned,static_cast<__nv_bfloat162_raw>(pair))):"memory");
                    else *reinterpret_cast<__nv_bfloat162*>(dst)=pair;
                }
            }
        }
    }
}


template<int W,int ORDER,int PANELS,bool DATA,bool PLANE>
__global__ __launch_bounds__(W*32,2) void scale_tenbit_group16_tile32_block_register_prefill_down(const uint32_t* x,const uint2* data,
 const uint2* mask,const int* place,const int* counts,int m,const float* xs,const float* ws,
 const float* probability,__nv_bfloat16* out){
    constexpr int cols=256/W;
    int local=blockIdx.x%(cols*ORDER);
    int expert=(blockIdx.x/(cols*ORDER))*ORDER+local%ORDER;
    int tile=local/ORDER*W+threadIdx.x/32;
    int n=counts[expert];
    if(!n)return;
    int lane=threadIdx.x%32;
    float2 pair=read_down_pair<2,16,32>(ws,expert,tile*8+2*(lane%4));
    const int* pos=place+expert*m;
    for(int first=0;first<n;){
#define CALC(P) scale_tenbit_group16_tile32_block_down_rows<P,DATA,PLANE>(x,data,mask,pos,n,first,xs,ws,probability,out,expert,tile,pair)
        if(PANELS==1 || n-first<=16){CALC(1);first+=16;}
        else if(PANELS==2 || n-first<=32){CALC(2);first+=32;}
        else{CALC(3);first+=48;}
    }
}


#undef CALC

template<int PANELS,bool STREAM_DATA,bool STREAM_PLANE,int OUTPUT_MODE=0,int SHARED_WEIGHT=0>
__device__ __forceinline__ void scale_tenbit_group16_tile32_early_down_rows(const uint32_t* x,const uint2* data,const uint2* mask,
 const int* positions,int count,int first,const float* xs,const float* ws,const float* probability,
 __nv_bfloat16* out,int expert,int tile){
    int lane=threadIdx.x%32;
    int rows[PANELS][2];
    const uint32_t* input[PANELS][2];
    #pragma unroll
    for(int p=0;p<PANELS;p++){
        #pragma unroll
        for(int h=0;h<2;h++){
            int at=first+16*p+8*h+lane/4;
            rows[p][h]=at<count?positions[at]:-1;
            input[p][h]=x+max(0,rows[p][h])*192+lane%4;
        }
    }
    float2 pair=read_down_pair<2,16,32>(ws,expert,tile*8+2*(lane%4));
    float a[PANELS][4]={};
    #pragma unroll 1
    for(int group=0;group<3;group++){
        uint2 w[8];
        down_packet<STREAM_DATA,STREAM_PLANE,SHARED_WEIGHT>(data,mask,(expert*256+tile)*3+group,lane,w);
        #pragma unroll
        for(int j=0;j<8;j++){
            #pragma unroll
            for(int p=0;p<PANELS;p++){
                int off=group*64+j*8;
                const uint32_t* lo=input[p][0]+off;
                const uint32_t* hi=input[p][1]+off;
                fullmma(a[p],lo[0],hi[0],lo[4],hi[4],w[j]);
            }
        }
    }
    #pragma unroll
    for(int p=0;p<PANELS;p++){
        if constexpr(OUTPUT_MODE==0){
            #pragma unroll
            for(int j=0;j<4;j++){
                int row=rows[p][j/2];
                if(row<0)continue;
                int col=tile*8+2*(lane%4)+j%2;
                out[row*2048+col]=__float2bfloat16(a[p][j]*xs[row]*((j&1)?pair.y:pair.x)*probability[row]);
            }
        }else{
            int col=tile*8+2*(lane%4);
            const float* scales=ws+expert*2048+col;
            float2 scale;
            if constexpr(OUTPUT_MODE==5)scale=make_float2(scales[0],scales[1]);
            else scale=*reinterpret_cast<const float2*>(scales);
            #pragma unroll
            for(int h=0;h<2;h++){
                int row=rows[p][h];
                if(row<0)continue;
                float xscale=xs[row],weight=probability[row];
                float lo=a[p][2*h]*xscale*scale.x*weight;
                float hi=a[p][2*h+1]*xscale*scale.y*weight;
                auto* dst=out+row*2048+col;
                if constexpr(OUTPUT_MODE==6){
                    dst[0]=__float2bfloat16(lo);
                    dst[1]=__float2bfloat16(hi);
                }else{
                    auto pair=__floats2bfloat162_rn(lo,hi);
                    if constexpr(OUTPUT_MODE==2)
                        asm volatile("st.global.cs.b32 [%0],%1;"::"l"(dst),"r"(__builtin_bit_cast(unsigned,static_cast<__nv_bfloat162_raw>(pair))):"memory");
                    else if constexpr(OUTPUT_MODE==3)
                        asm volatile("st.global.cg.b32 [%0],%1;"::"l"(dst),"r"(__builtin_bit_cast(unsigned,static_cast<__nv_bfloat162_raw>(pair))):"memory");
                    else if constexpr(OUTPUT_MODE==4)
                        asm volatile("st.global.wt.b32 [%0],%1;"::"l"(dst),"r"(__builtin_bit_cast(unsigned,static_cast<__nv_bfloat162_raw>(pair))):"memory");
                    else *reinterpret_cast<__nv_bfloat162*>(dst)=pair;
                }
            }
        }
    }
}


template<int W,int ORDER,int PANELS,bool DATA,bool PLANE>
__global__ __launch_bounds__(W*32,2) void scale_tenbit_group16_tile32_early_register_prefill_down(const uint32_t* x,const uint2* data,
 const uint2* mask,const int* place,const int* counts,int m,const float* xs,const float* ws,
 const float* probability,__nv_bfloat16* out){
    constexpr int cols=256/W;
    int local=blockIdx.x%(cols*ORDER);
    int expert=(blockIdx.x/(cols*ORDER))*ORDER+local%ORDER;
    int tile=local/ORDER*W+threadIdx.x/32;
    int n=counts[expert];
    const int* pos=place+expert*m;
    for(int first=0;first<n;){
#define CALC(P) scale_tenbit_group16_tile32_early_down_rows<P,DATA,PLANE>(x,data,mask,pos,n,first,xs,ws,probability,out,expert,tile)
        if(PANELS==1 || n-first<=16){CALC(1);first+=16;}
        else if(PANELS==2 || n-first<=32){CALC(2);first+=32;}
        else{CALC(3);first+=48;}
    }
}


#undef CALC

template<int PANELS,bool STREAM_DATA,bool STREAM_PLANE,int OUTPUT_MODE=0,int SHARED_WEIGHT=0>
__device__ __forceinline__ void scale_tenbit_early_down_rows(const uint32_t* x,const uint2* data,const uint2* mask,
 const int* positions,int count,int first,const float* xs,const float* ws,const float* probability,
 __nv_bfloat16* out,int expert,int tile){
    int lane=threadIdx.x%32;
    int rows[PANELS][2];
    const uint32_t* input[PANELS][2];
    #pragma unroll
    for(int p=0;p<PANELS;p++){
        #pragma unroll
        for(int h=0;h<2;h++){
            int at=first+16*p+8*h+lane/4;
            rows[p][h]=at<count?positions[at]:-1;
            input[p][h]=x+max(0,rows[p][h])*192+lane%4;
        }
    }
    float2 pair=read_down_pair<2,1,2048>(ws,expert,tile*8+2*(lane%4));
    float a[PANELS][4]={};
    #pragma unroll 1
    for(int group=0;group<3;group++){
        uint2 w[8];
        down_packet<STREAM_DATA,STREAM_PLANE,SHARED_WEIGHT>(data,mask,(expert*256+tile)*3+group,lane,w);
        #pragma unroll
        for(int j=0;j<8;j++){
            #pragma unroll
            for(int p=0;p<PANELS;p++){
                int off=group*64+j*8;
                const uint32_t* lo=input[p][0]+off;
                const uint32_t* hi=input[p][1]+off;
                fullmma(a[p],lo[0],hi[0],lo[4],hi[4],w[j]);
            }
        }
    }
    #pragma unroll
    for(int p=0;p<PANELS;p++){
        if constexpr(OUTPUT_MODE==0){
            #pragma unroll
            for(int j=0;j<4;j++){
                int row=rows[p][j/2];
                if(row<0)continue;
                int col=tile*8+2*(lane%4)+j%2;
                out[row*2048+col]=__float2bfloat16(a[p][j]*xs[row]*((j&1)?pair.y:pair.x)*probability[row]);
            }
        }else{
            int col=tile*8+2*(lane%4);
            const float* scales=ws+expert*2048+col;
            float2 scale;
            if constexpr(OUTPUT_MODE==5)scale=make_float2(scales[0],scales[1]);
            else scale=*reinterpret_cast<const float2*>(scales);
            #pragma unroll
            for(int h=0;h<2;h++){
                int row=rows[p][h];
                if(row<0)continue;
                float xscale=xs[row],weight=probability[row];
                float lo=a[p][2*h]*xscale*scale.x*weight;
                float hi=a[p][2*h+1]*xscale*scale.y*weight;
                auto* dst=out+row*2048+col;
                if constexpr(OUTPUT_MODE==6){
                    dst[0]=__float2bfloat16(lo);
                    dst[1]=__float2bfloat16(hi);
                }else{
                    auto pair=__floats2bfloat162_rn(lo,hi);
                    if constexpr(OUTPUT_MODE==2)
                        asm volatile("st.global.cs.b32 [%0],%1;"::"l"(dst),"r"(__builtin_bit_cast(unsigned,static_cast<__nv_bfloat162_raw>(pair))):"memory");
                    else if constexpr(OUTPUT_MODE==3)
                        asm volatile("st.global.cg.b32 [%0],%1;"::"l"(dst),"r"(__builtin_bit_cast(unsigned,static_cast<__nv_bfloat162_raw>(pair))):"memory");
                    else if constexpr(OUTPUT_MODE==4)
                        asm volatile("st.global.wt.b32 [%0],%1;"::"l"(dst),"r"(__builtin_bit_cast(unsigned,static_cast<__nv_bfloat162_raw>(pair))):"memory");
                    else *reinterpret_cast<__nv_bfloat162*>(dst)=pair;
                }
            }
        }
    }
}


template<int W,int ORDER,int PANELS,bool DATA,bool PLANE>
__global__ __launch_bounds__(W*32,2) void scale_tenbit_early_register_prefill_down(const uint32_t* x,const uint2* data,
 const uint2* mask,const int* place,const int* counts,int m,const float* xs,const float* ws,
 const float* probability,__nv_bfloat16* out){
    constexpr int cols=256/W;
    int local=blockIdx.x%(cols*ORDER);
    int expert=(blockIdx.x/(cols*ORDER))*ORDER+local%ORDER;
    int tile=local/ORDER*W+threadIdx.x/32;
    int n=counts[expert];
    const int* pos=place+expert*m;
    for(int first=0;first<n;){
#define CALC(P) scale_tenbit_early_down_rows<P,DATA,PLANE>(x,data,mask,pos,n,first,xs,ws,probability,out,expert,tile)
        if(PANELS==1 || n-first<=16){CALC(1);first+=16;}
        else if(PANELS==2 || n-first<=32){CALC(2);first+=32;}
        else{CALC(3);first+=48;}
    }
}


#undef CALC
extern "C" int register_down_launch(const uint32_t* x,const uint2* data,const uint2* mask,
 const int* place,const int* counts,int m,const float* xs,const float* ws,
 const float* probability,__nv_bfloat16* out,int mode,cudaStream_t stream){
if(m<48 || m>112)return -1;
switch(mode){
case 0: scale_clone_register_prefill_down<4,16,2,true,false><<<8192,128,0,stream>>>(x,data,mask,place,counts,m,xs,ws,probability,out);break;
case 1: scale_fp32_pair_late_register_prefill_down<4,16,2,true,false><<<8192,128,0,stream>>>(x,data,mask,place,counts,m,xs,ws,probability,out);break;
case 2: scale_fp32_pair_early_register_prefill_down<4,16,2,true,false><<<8192,128,0,stream>>>(x,data,mask,place,counts,m,xs,ws,probability,out);break;
case 3: scale_bf16_scalar_register_prefill_down<4,16,2,true,false><<<8192,128,0,stream>>>(x,data,mask,place,counts,m,xs,ws,probability,out);break;
case 4: scale_bf16_pair_late_register_prefill_down<4,16,2,true,false><<<8192,128,0,stream>>>(x,data,mask,place,counts,m,xs,ws,probability,out);break;
case 5: scale_bf16_pair_early_register_prefill_down<4,16,2,true,false><<<8192,128,0,stream>>>(x,data,mask,place,counts,m,xs,ws,probability,out);break;
case 6: scale_bf16_block_register_prefill_down<4,16,2,true,false><<<8192,128,0,stream>>>(x,data,mask,place,counts,m,xs,ws,probability,out);break;
case 7: scale_bf16_block_store2_register_prefill_down<4,16,2,true,false><<<8192,128,0,stream>>>(x,data,mask,place,counts,m,xs,ws,probability,out);break;
case 8: scale_bf16_group16_tile32_early_register_prefill_down<4,16,2,true,false><<<8192,128,0,stream>>>(x,data,mask,place,counts,m,xs,ws,probability,out);break;
case 9: scale_bf16_group16_tile32_block_register_prefill_down<4,16,2,true,false><<<8192,128,0,stream>>>(x,data,mask,place,counts,m,xs,ws,probability,out);break;
case 10: scale_bf16_group16_tile8_block_register_prefill_down<4,16,2,true,false><<<8192,128,0,stream>>>(x,data,mask,place,counts,m,xs,ws,probability,out);break;
case 11: scale_bf16_group16_tile128_block_register_prefill_down<4,16,2,true,false><<<8192,128,0,stream>>>(x,data,mask,place,counts,m,xs,ws,probability,out);break;
case 12: scale_bf16_group8_tile32_block_register_prefill_down<4,16,2,true,false><<<8192,128,0,stream>>>(x,data,mask,place,counts,m,xs,ws,probability,out);break;
case 13: scale_fp32_block_register_prefill_down<4,16,2,true,false><<<8192,128,0,stream>>>(x,data,mask,place,counts,m,xs,ws,probability,out);break;
case 14: scale_tenbit_block_register_prefill_down<4,16,2,true,false><<<8192,128,0,stream>>>(x,data,mask,place,counts,m,xs,ws,probability,out);break;
case 15: scale_tenbit_group16_tile32_block_register_prefill_down<4,16,2,true,false><<<8192,128,0,stream>>>(x,data,mask,place,counts,m,xs,ws,probability,out);break;
case 16: scale_tenbit_group16_tile32_early_register_prefill_down<4,16,2,true,false><<<8192,128,0,stream>>>(x,data,mask,place,counts,m,xs,ws,probability,out);break;
case 17: scale_tenbit_early_register_prefill_down<4,16,2,true,false><<<8192,128,0,stream>>>(x,data,mask,place,counts,m,xs,ws,probability,out);break;
default:return -1;}return cudaGetLastError();}
