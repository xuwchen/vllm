// One CTA shares gathered activation fragments among its output tiles. The
// staging layout has one 16-byte vector per row, K segment and lane group.
#include "half_panel.cuh"
#include "row_ring.cuh"
template<int NW, int SPLIT, int GROUPS, int CHUNK, bool SHUFFLE, bool UP, bool SKIP=false, bool PIPE=false,bool HALF=false,int BANKS=0,bool PEER_ONLY=false,bool TRIM_W2=false,bool PACK_W2=false>
__device__ void pipeline_block(const uint32_t* x, const uint2* data,
    const uint2* mask, const int* positions, int count, const float* xs,
    const float* ws, const float* prob, __nv_bfloat16* out, int first, unsigned char* memory,
    int e=blockIdx.y, int column_group=blockIdx.x) {
    constexpr int K=UP?2048:768, N=UP?768:2048, rowbytes=CHUNK*32;
    static_assert(!(TRIM_W2 || PACK_W2) || (!UP && SPLIT==1 && PIPE));
    auto* staged=reinterpret_cast<uint4*>(memory);
    int lane=threadIdx.x%32, warp=threadIdx.x/32, split=warp%SPLIT;
    int tile=column_group*(NW/SPLIT)+warp/SPLIT;
    int rows[GROUPS][2];
    float a[GROUPS][4]={}, b[GROUPS][4]={};
    #pragma unroll
    for(int g=0;g<GROUPS;g++){
        #pragma unroll
        for(int s=0;s<2;s++){
            int i=first+16*g+8*s+lane/4;
            rows[g][s]=i<count?positions[i]:-1;
        }
    }
    if constexpr(BANKS){
        static_assert(SPLIT==2 && UP && CHUNK==8 && SKIP && SHUFFLE && (BANKS==2 || BANKS==3));
        row_ring<NW,GROUPS,BANKS>(x,data,mask,positions,count,first,e,tile,memory,a,b);
    }else if constexpr(HALF){
        static_assert(SPLIT==2 && UP && CHUNK==8 && SKIP && SHUFFLE);
        half_panel<NW,GROUPS,PIPE>(x,data,mask,positions,count,first,e,tile,memory,a,b);
    }else{
    constexpr int components=SPLIT*GROUPS*16*(rowbytes/16);
    auto copy_chunk = [&](int start, uint4* destination) {
        for(int i=threadIdx.x;i<components;i+=NW*32){
            int seg=i%(rowbytes/16), row=i/(rowbytes/16)%(GROUPS*16);
            int sk=i/(GROUPS*16*(rowbytes/16));
            int pos=first+row;
            if constexpr(SKIP){ if(pos>=count)continue; }
            int id=pos<count?positions[pos]/(UP?8:1):0;
            int dest=i-seg+(SHUFFLE?(seg^(row%(rowbytes/16))):seg);
            unsigned addr=__cvta_generic_to_shared(destination+dest);
            const uint4* src=reinterpret_cast<const uint4*>(x+id*(K/4))+(start+sk*CHUNK)*2+seg;
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"::"r"(addr),"l"(src));
        }
        asm volatile("cp.async.commit_group;");
    };
    if constexpr(PIPE)copy_chunk(0,staged);
    for(int start=0;start<K/32;start+=CHUNK*SPLIT){
        int bank=PIPE?(start/(CHUNK*SPLIT))%2:0;
        if constexpr(!PIPE)copy_chunk(start,staged);
        asm volatile("cp.async.wait_group 0;");
        __syncthreads();
        if constexpr(PIPE){
            if(start+CHUNK*SPLIT<K/32)copy_chunk(start+CHUNK*SPLIT,staged+(1-bank)*components);
        }
        for(int f=0;f<CHUNK;f+=8){
            int packet=(e*(UP?192:256)+tile)*(K/256)+(start+split*CHUNK+f)/8;
            uint2 gate[8],up[8];
            get8<true,!UP>(data,mask,packet,lane,gate);
            if constexpr(UP) get8<true>(data,mask,packet+96*8,lane,up);
            #pragma unroll
            for(int j=0;j<8;j++){
                #pragma unroll
                for(int g=0;g<GROUPS;g++){
                    int row=g*16+lane%16;
                    if constexpr(SKIP)row=min(row,count-first-1);
                    int seg=(f+j)*2+lane/16;
                    int i=(split*GROUPS*16+row)*(rowbytes/16)+(SHUFFLE?(seg^(row%(rowbytes/16))):seg);
                    unsigned addr=__cvta_generic_to_shared(staged+bank*components+i);
                    uint32_t p,q,r,s;
                    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                        :"=r"(p),"=r"(q),"=r"(r),"=r"(s):"r"(addr));
                    fullmma(a[g],p,q,r,s,gate[j]);if constexpr(UP) fullmma(b[g],p,q,r,s,up[j]);
                }
            }
        }
        if constexpr(!PIPE)__syncthreads();
    }
    if constexpr(PIPE){
        if constexpr(TRIM_W2){
            // Peer warps must finish reading the last bank before the next
            // row tile reuses it. The final tile writes only global output.
            if(first+16*GROUPS<count)__syncthreads();
        }else __syncthreads();
    }
    }
    float* partial=reinterpret_cast<float*>(memory);
    for(int g=0;g<GROUPS;g++){
        if constexpr(SPLIT>1){
            if(!PEER_ONLY || split)for(int j=0;j<4;j++){
                partial[j*(NW*32)+threadIdx.x]=a[g][j];
                if constexpr(UP) partial[(4+j)*(NW*32)+threadIdx.x]=b[g][j];
            }
            __syncthreads();
        }
        if constexpr(PACK_W2){
            const int c=8*tile+2*(lane&3);
            float2 scale=*reinterpret_cast<const float2*>(ws+e*N+c);
            #pragma unroll
            for(int half=0;half<2;half++){
                int r=rows[g][half];
                if(r>=0){
                    float input_scale=xs[r], routing_weight=prob[r];
                    float lo=a[g][2*half]*input_scale*scale.x*routing_weight;
                    float hi=a[g][2*half+1]*input_scale*scale.y*routing_weight;
                    *reinterpret_cast<__nv_bfloat162*>(out+r*N+c)=__floats2bfloat162_rn(lo,hi);
                }
            }
        }else if(!split){
            for(int j=0;j<4;j++){
                int r=rows[g][j/2], c=8*tile+2*(lane&3)+(j&1);
                float v=a[g][j],u=b[g][j];
                if constexpr(PEER_ONLY){
                    static_assert(UP && SPLIT==2);
                    int peer=j*(NW*32)+threadIdx.x+32;
                    v=__fadd_rn(__fadd_rn(0.f,v),partial[peer]);
                    u=__fadd_rn(__fadd_rn(0.f,u),partial[peer+4*NW*32]);
                }else if constexpr(SPLIT>1){
                    v=u=0;
                    for(int z=0;z<SPLIT;z++){
                        v+=partial[j*(NW*32)+threadIdx.x+32*z];
                        if constexpr(UP) u+=partial[(j+4)*(NW*32)+threadIdx.x+32*z];
                    }
                }
                if(r>=0){
                    if constexpr(UP){
                        v=__bfloat162float(__float2bfloat16(v*xs[r/8]*ws[e*1536+c]));
                        u=__bfloat162float(__float2bfloat16(u*xs[r/8]*ws[e*1536+768+c]));
                        float h=__bfloat162float(__float2bfloat16(__fdiv_rn(v,1.f+expf(-v))));
                        out[r*N+c]=__float2bfloat16(h*u);
                    }else{
                        out[r*N+c]=__float2bfloat16(v*xs[r]*ws[e*N+c]*prob[r]);
                    }
                }
            }
        }
        if constexpr(!TRIM_W2)__syncthreads();
    }
}
template<int NW,int SP,int CH,bool SW,bool UP,bool SKIP=false,bool PIPE=false> __global__ void pipeline_prefill(
 const uint32_t* x,const uint2* data,const uint2* mask,const int* rows,const int* count,
 int m,const float* xs,const float* ws,const float* prob,__nv_bfloat16* y){
    extern __shared__ __align__(16) unsigned char mem[];
    int e=blockIdx.y,c=count[e];
    for(int first=0;first<c;first+=32){
        if(c-first>16)pipeline_block<NW,SP,2,CH,SW,UP,SKIP,PIPE>(x,data,mask,rows+e*m,c,xs,ws,prob,y,first,mem);
        else pipeline_block<NW,SP,1,CH,SW,UP,SKIP,PIPE>(x,data,mask,rows+e*m,c,xs,ws,prob,y,first,mem);
    }
}
