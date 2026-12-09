#include "vertical_mma.cu"
#include "exact_quant.cuh"
#ifdef MOE_DOWN_READ_MODE
#include "down_packet_io.cuh"
#endif
#ifdef MOE_DOWN_LOOKUP
#error MOE_DOWN_LOOKUP is outside the release configuration
#endif
#ifdef MOE_NEXT_GATE
#ifdef MOE_HINT_BLOCK_GROUP
template<unsigned density>
__device__ __forceinline__ unsigned hint_line(unsigned thread){
    constexpr unsigned blocks = MOE_HINT_BLOCK_GROUP;
    static_assert(blocks > 0 && 256 % blocks == 0 && 84 % density == 0);
    unsigned group = blockIdx.x / blocks;
    return ((group * (84 / density) + thread) * blocks + blockIdx.x % blocks) * density;
}
#endif
#ifdef MOE_SINGLE_ROW_PREDICTOR
__device__ __forceinline__ int hint_index(const int* ids){
#ifdef MOE_INPUT_RUNNERS_UP
    return ids[0]*128+ids[1];
#else
    return ids[0];
#endif
}
#endif
__device__ __forceinline__ void prefetch_next_gate(const unsigned char* next
#ifdef MOE_CONDITIONAL_HINT
        ,const int* ids,const unsigned char* predictions
#endif
        ){
    // 2,752,512 payload bytes/expert = 84 groups of 256 cache-line addresses.
    // Row zero issues each hint once even when the down graph has two tokens.
#ifdef MOE_PRIMARY_HINT_STRIDE
    static_assert(MOE_PRIMARY_HINT_STRIDE > 0 && 84 % MOE_PRIMARY_HINT_STRIDE == 0);
    constexpr int secondary_divisor = MOE_SECONDARY_HINT_STRIDE == 0
        ? 84 : MOE_SECONDARY_HINT_STRIDE;
    static_assert(84 % secondary_divisor == 0);
    constexpr int first_lines = 84 / MOE_PRIMARY_HINT_STRIDE;
    constexpr int second_lines = MOE_SECONDARY_HINT_STRIDE == 0
        ? 0 : 84 / secondary_divisor;
    if (next && !blockIdx.y && threadIdx.x < first_lines + second_lines) {
        // Keep the archived pair table and only change how many lines are fetched.
        unsigned pair = reinterpret_cast<const uint16_t*>(predictions)[hint_index(ids)];
        bool second = threadIdx.x >= first_lines;
        unsigned slot = second ? pair >> 8 : pair & 255;
        unsigned row = second ? threadIdx.x - first_lines : threadIdx.x;
        unsigned stride = second ? MOE_SECONDARY_HINT_STRIDE : MOE_PRIMARY_HINT_STRIDE;
        unsigned line = (row * 256 + blockIdx.x) * stride;
        asm volatile("prefetch.global.L2 [%0];" :: "l"(next + size_t(slot) * 2752512 + line * 128));
    }
#elif defined(MOE_SECOND_GATE)
#ifdef MOE_GATE_COMPACT_PAYLOAD
    constexpr int groups = 78; // 1,664 bytes per packet x 1,536 packets per expert
#else
    constexpr int groups = 84;
#endif
    constexpr int first_lines=groups/MOE_NEXT_GATE;
    constexpr int second_lines=groups/MOE_SECOND_GATE;
    if(next && !blockIdx.y && threadIdx.x<first_lines+second_lines){
        unsigned pair=reinterpret_cast<const uint16_t*>(predictions)[hint_index(ids)];
        bool second=threadIdx.x>=first_lines;
        unsigned slot=second?pair>>8:pair&255;
#ifdef MOE_HINT_BLOCK_GROUP
        unsigned line=second?hint_line<MOE_SECOND_GATE>(threadIdx.x-first_lines):
                             hint_line<MOE_NEXT_GATE>(threadIdx.x);
#else
        unsigned line=second?((threadIdx.x-first_lines)*256+blockIdx.x)*MOE_SECOND_GATE:
                             (threadIdx.x*256+blockIdx.x)*MOE_NEXT_GATE;
#endif
        asm volatile("prefetch.global.L2 [%0];"::"l"(next+size_t(slot)*groups*256*128+line*128));
    }
#else
    if(next && !blockIdx.y && threadIdx.x<84/MOE_NEXT_GATE){
#ifdef MOE_CONDITIONAL_HINT
#ifdef MOE_SINGLE_ROW_PREDICTOR
        next+=size_t(predictions[hint_index(ids)])*2752512;
#else
        int a=ids[0], b=gridDim.y==1?a:ids[8];
        next+=size_t(predictions[a*128+b])*2752512;
#endif
#endif
        unsigned line=(threadIdx.x*256+blockIdx.x)*MOE_NEXT_GATE;
        asm volatile("prefetch.global.L2 [%0];"::"l"(next+line*128));
    }
#endif
}
#endif

template<int NT,int SP,bool FAST> __global__ void partial_sum(const __nv_bfloat162* x,
 const uint2* data,const uint2* mask,const int* ids,const float* prob,const float* ws,
 __nv_bfloat16* out,const float* maxima,const int* real
#ifdef MOE_NEXT_GATE
 ,const unsigned char* next=nullptr
#endif
#ifdef MOE_CONDITIONAL_HINT
 ,const unsigned char* predictions=nullptr
#endif
 ) {
    int row=blockIdx.y;
    if(real && row>=*real)return;
#if defined(MOE_NEXT_GATE) && !defined(MOE_LATE_HINT)
    prefetch_next_gate(next
#ifdef MOE_CONDITIONAL_HINT
        ,ids,predictions
#endif
    );
#endif
    int warp=threadIdx.x/32,lane=threadIdx.x%32,route=8*row+warp/SP,part=warp%SP;
    const __nv_bfloat162* src=x+route*384;
    const float* tile_max=maxima+route*96;
    float high=fmaxf(tile_max[lane],fmaxf(tile_max[lane+32],tile_max[lane+64]));
    for(int bit=16;bit;bit/=2)high=fmaxf(high,__shfl_xor_sync(~0u,high,bit));
#ifdef MOE_DOWN_LOOKUP
    LookupQuotient q(high);
#else
    float scale=fmaxf(__fdiv_rn(high,448.f),1.f/(448*512));
    Quotient q{scale,__fdiv_rn(1.f,scale)};
#endif
    float accum[NT][4]={};
    int tile=blockIdx.x*NT,e=ids[route];
#ifdef MOE_DOWN_READ_MODE
    DownPacketReader<MOE_DOWN_READ_MODE> reader(data,mask,(e*256+tile)*3,lane);
#endif
    #pragma unroll
    for(int group=part;group<3;group+=SP){
        // Two words per lane cover an entire 256-column K fragment. Lanes
        // exchange the quantized words in the order required by the MMA.
        uint32_t x0=pack_word<FAST>(src+2*(group*64+lane),q);
        uint32_t x1=pack_word<FAST>(src+2*(group*64+32+lane),q);
        uint32_t a[8],b[8];
        #pragma unroll
        for(int j=0;j<8;j++){
            int owner=(j%4)*8+(lane%4);
            a[j]=__shfl_sync(~0u,j<4?x0:x1,owner);
            b[j]=__shfl_sync(~0u,j<4?x0:x1,owner+4);
        }
        #pragma unroll
        for(int n=0;n<NT;n++){
            uint2 w[8];
#ifdef MOE_DOWN_READ_MODE
            if constexpr(NT==1 && SP==1) reader.load(group,w);
            else get8<true>(data,mask,(e*256+tile+n)*3+group,lane,w);
#else
            get8<true>(data,mask,(e*256+tile+n)*3+group,lane,w);
#endif
            #pragma unroll
            for(int j=0;j<8;j++)product(accum[n],a[j],b[j],w[j]);
        }
    }
    __shared__ float partial[8*SP][NT*8];
    if(lane<4){
        for(int n=0;n<NT;n++)for(int j=0;j<2;j++){
            int c=8*n+2*lane+j;float value=accum[n][j];
            if constexpr(SP==1)value=__bfloat162float(__float2bfloat16(value*q.scale*ws[e*2048+tile*8+c]*prob[route]));
            partial[warp][c]=value;
        }
    }
    __syncthreads();
#if defined(MOE_NEXT_GATE) && defined(MOE_LATE_HINT)
    prefetch_next_gate(next
#ifdef MOE_CONDITIONAL_HINT
        ,ids,predictions
#endif
    );
#endif
    if constexpr(SP>1){
        if(!part && lane<4)for(int n=0;n<NT;n++)for(int j=0;j<2;j++){
            int c=n*8+2*lane+j;float value=0;
            for(int k=0;k<SP;k++)value+=partial[warp+k][c];
            partial[warp][c]=__bfloat162float(__float2bfloat16(value*q.scale*ws[e*2048+tile*8+c]*prob[route]));
        }
        __syncthreads();
    }
    if(threadIdx.x<NT*8){
        int c=threadIdx.x;
        float a=partial[0][c]+partial[4*SP][c],b=partial[SP][c]+partial[5*SP][c];
        float d=partial[2*SP][c]+partial[6*SP][c],f=partial[3*SP][c]+partial[7*SP][c];
        out[row*2048+tile*8+c]=__float2bfloat16((a+d)+(b+f));
    }
}
#ifdef MOE_NEXT_GATE
extern "C" int next_gate_launch(const __nv_bfloat162* x,const uint2* data,const uint2* mask,
 const int* ids,const float* prob,const float* ws,__nv_bfloat16* out,const float* maxima,
 const unsigned char* next,
#ifdef MOE_CONDITIONAL_HINT
 const unsigned char* predictions,
#endif
 int rows,cudaStream_t stream){
    partial_sum<1,1,true><<<dim3(256,rows),256,0,stream>>>(x,data,mask,ids,prob,ws,out,maxima,nullptr,next
#ifdef MOE_CONDITIONAL_HINT
       ,predictions
#endif
    );
    return cudaGetLastError();
}
#endif
extern "C" int partial_sum_launch(const __nv_bfloat162* x,const uint2* data,const uint2* mask,
 const int* ids,const float* prob,const float* ws,__nv_bfloat16* out,const float* maxima,const int* real,
 int rows,int nt,int splits,int fast,cudaStream_t s) {
#if defined(MOE_DOWN_READ_MODE) && MOE_DOWN_READ_MODE>=2
    if(nt!=1 || splits!=1)return -1;
#endif
#define START(N,S,F) partial_sum<N,S,F><<<dim3(256/N,rows),S*256,0,s>>>(x,data,mask,ids,prob,ws,out,maxima,real)
#define QR(N,S) if(fast){START(N,S,true);}else{START(N,S,false);}
#define PARTS(N) if(splits==1){QR(N,1)}else if(splits==2){QR(N,2)}else{QR(N,3)}
    switch(nt){case 1:{PARTS(1)}break;case 2:{PARTS(2)}break;case 4:{PARTS(4)}break;case 8:{PARTS(8)}break;default:return -1;}
    return cudaGetLastError();
}
