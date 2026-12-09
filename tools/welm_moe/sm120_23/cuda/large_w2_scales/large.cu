#include "../common/narrow_prefill.cu"

template<int K> __device__ __forceinline__ float2 large_w2_scale_pair(const float* w,int i){
    if constexpr(K==0)return *reinterpret_cast<const float2*>(w+i);
    const auto* pair=reinterpret_cast<const __nv_bfloat162*>(w)+i/2;
    if constexpr(K==1)return __bfloat1622float2(*pair);
    unsigned bits;
    asm("ld.global.cg.u32 %0,[%1];":"=r"(bits):"l"(pair));
    return __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&bits));
}

template<int NW, int SPLIT, int GROUPS, int CHUNK, bool SHUFFLE, bool UP, bool SKIP=false, bool PIPE=false,bool HALF=false,int BANKS=0,bool PEER_ONLY=false,bool TRIM_W2=false,bool PACK_W2=false>
__device__ void lw_original_pipeline(const uint32_t* x, const uint2* data,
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

template<bool UP,int CAP,int NW=8,bool PEER_ONLY=false>
__device__ void lw_original_narrow(const uint32_t* x,const uint2* data,const uint2* mask,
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

template<bool TRIM,bool PACK>
__global__ void lw_original_epilogue_down(const uint32_t* x,const uint2* data,const uint2* mask,
    const int* rows,const int* counts,int m,const float* xs,const float* ws,const float* prob,__nv_bfloat16* out){
    extern __shared__ __align__(16) unsigned char mem[];
    int e=blockIdx.y,count=counts[e];
    if(!count)return;
    const int* pos=rows+e*m;
    if(count<=2){
        if(count==1)lw_original_narrow<false,1>(x,data,mask,pos,count,xs,ws,prob,out,reinterpret_cast<float*>(mem));
        else lw_original_narrow<false,2>(x,data,mask,pos,count,xs,ws,prob,out,reinterpret_cast<float*>(mem));
        return;
    }
    for(int first=0;first<count;first+=32){
        if(count-first>16)
            lw_original_pipeline<8,1,2,8,true,false,true,true,false,0,false,TRIM,PACK>(x,data,mask,pos,count,xs,ws,prob,out,first,mem);
        else
            lw_original_pipeline<8,1,1,8,true,false,true,true,false,0,false,TRIM,PACK>(x,data,mask,pos,count,xs,ws,prob,out,first,mem);
    }
}


template<int NW, int SPLIT, int GROUPS, int CHUNK, bool SHUFFLE, bool UP, bool SKIP=false, bool PIPE=false,bool HALF=false,int BANKS=0,bool PEER_ONLY=false,bool TRIM_W2=false,bool PACK_W2=false>
__device__ void lw_bf_scalar_pipeline(const uint32_t* x, const uint2* data,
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
            float2 scale=large_w2_scale_pair<1>(ws,e*N+c);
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
                        out[r*N+c]=__float2bfloat16(v*xs[r]*__bfloat162float(reinterpret_cast<const __nv_bfloat16*>(ws)[e*N+c])*prob[r]);
                    }
                }
            }
        }
        if constexpr(!TRIM_W2)__syncthreads();
    }
}

template<bool UP,int CAP,int NW=8,bool PEER_ONLY=false>
__device__ void lw_bf_scalar_narrow(const uint32_t* x,const uint2* data,const uint2* mask,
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
            }else y[route*N+c]=__float2bfloat16(a[j]*xs[route]*__bfloat162float(reinterpret_cast<const __nv_bfloat16*>(ws)[e*N+c])*prob[route]);
        }
    }
}

template<bool TRIM,bool PACK>
__global__ void lw_bf_scalar_epilogue_down(const uint32_t* x,const uint2* data,const uint2* mask,
    const int* rows,const int* counts,int m,const float* xs,const float* ws,const float* prob,__nv_bfloat16* out){
    extern __shared__ __align__(16) unsigned char mem[];
    int e=blockIdx.y,count=counts[e];
    if(!count)return;
    const int* pos=rows+e*m;
    if(count<=2){
        if(count==1)lw_bf_scalar_narrow<false,1>(x,data,mask,pos,count,xs,ws,prob,out,reinterpret_cast<float*>(mem));
        else lw_bf_scalar_narrow<false,2>(x,data,mask,pos,count,xs,ws,prob,out,reinterpret_cast<float*>(mem));
        return;
    }
    for(int first=0;first<count;first+=32){
        if(count-first>16)
            lw_bf_scalar_pipeline<8,1,2,8,true,false,true,true,false,0,false,TRIM,PACK>(x,data,mask,pos,count,xs,ws,prob,out,first,mem);
        else
            lw_bf_scalar_pipeline<8,1,1,8,true,false,true,true,false,0,false,TRIM,PACK>(x,data,mask,pos,count,xs,ws,prob,out,first,mem);
    }
}


template<int NW, int SPLIT, int GROUPS, int CHUNK, bool SHUFFLE, bool UP, bool SKIP=false, bool PIPE=false,bool HALF=false,int BANKS=0,bool PEER_ONLY=false,bool TRIM_W2=false,bool PACK_W2=false>
__device__ void lw_fp_trim_pack_pipeline(const uint32_t* x, const uint2* data,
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

template<bool UP,int CAP,int NW=8,bool PEER_ONLY=false>
__device__ void lw_fp_trim_pack_narrow(const uint32_t* x,const uint2* data,const uint2* mask,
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

template<bool TRIM,bool PACK>
__global__ void lw_fp_trim_pack_epilogue_down(const uint32_t* x,const uint2* data,const uint2* mask,
    const int* rows,const int* counts,int m,const float* xs,const float* ws,const float* prob,__nv_bfloat16* out){
    extern __shared__ __align__(16) unsigned char mem[];
    int e=blockIdx.y,count=counts[e];
    if(!count)return;
    const int* pos=rows+e*m;
    if(count<=2){
        if(count==1)lw_fp_trim_pack_narrow<false,1>(x,data,mask,pos,count,xs,ws,prob,out,reinterpret_cast<float*>(mem));
        else lw_fp_trim_pack_narrow<false,2>(x,data,mask,pos,count,xs,ws,prob,out,reinterpret_cast<float*>(mem));
        return;
    }
    for(int first=0;first<count;first+=32){
        if(count-first>16)
            lw_fp_trim_pack_pipeline<8,1,2,8,true,false,true,true,false,0,false,TRIM,PACK>(x,data,mask,pos,count,xs,ws,prob,out,first,mem);
        else
            lw_fp_trim_pack_pipeline<8,1,1,8,true,false,true,true,false,0,false,TRIM,PACK>(x,data,mask,pos,count,xs,ws,prob,out,first,mem);
    }
}


template<int NW, int SPLIT, int GROUPS, int CHUNK, bool SHUFFLE, bool UP, bool SKIP=false, bool PIPE=false,bool HALF=false,int BANKS=0,bool PEER_ONLY=false,bool TRIM_W2=false,bool PACK_W2=false>
__device__ void lw_bf_trim_pack_pipeline(const uint32_t* x, const uint2* data,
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
            float2 scale=large_w2_scale_pair<1>(ws,e*N+c);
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
                        out[r*N+c]=__float2bfloat16(v*xs[r]*__bfloat162float(reinterpret_cast<const __nv_bfloat16*>(ws)[e*N+c])*prob[r]);
                    }
                }
            }
        }
        if constexpr(!TRIM_W2)__syncthreads();
    }
}

template<bool UP,int CAP,int NW=8,bool PEER_ONLY=false>
__device__ void lw_bf_trim_pack_narrow(const uint32_t* x,const uint2* data,const uint2* mask,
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
            }else y[route*N+c]=__float2bfloat16(a[j]*xs[route]*__bfloat162float(reinterpret_cast<const __nv_bfloat16*>(ws)[e*N+c])*prob[route]);
        }
    }
}

template<bool TRIM,bool PACK>
__global__ void lw_bf_trim_pack_epilogue_down(const uint32_t* x,const uint2* data,const uint2* mask,
    const int* rows,const int* counts,int m,const float* xs,const float* ws,const float* prob,__nv_bfloat16* out){
    extern __shared__ __align__(16) unsigned char mem[];
    int e=blockIdx.y,count=counts[e];
    if(!count)return;
    const int* pos=rows+e*m;
    if(count<=2){
        if(count==1)lw_bf_trim_pack_narrow<false,1>(x,data,mask,pos,count,xs,ws,prob,out,reinterpret_cast<float*>(mem));
        else lw_bf_trim_pack_narrow<false,2>(x,data,mask,pos,count,xs,ws,prob,out,reinterpret_cast<float*>(mem));
        return;
    }
    for(int first=0;first<count;first+=32){
        if(count-first>16)
            lw_bf_trim_pack_pipeline<8,1,2,8,true,false,true,true,false,0,false,TRIM,PACK>(x,data,mask,pos,count,xs,ws,prob,out,first,mem);
        else
            lw_bf_trim_pack_pipeline<8,1,1,8,true,false,true,true,false,0,false,TRIM,PACK>(x,data,mask,pos,count,xs,ws,prob,out,first,mem);
    }
}


template<int NW, int SPLIT, int GROUPS, int CHUNK, bool SHUFFLE, bool UP, bool SKIP=false, bool PIPE=false,bool HALF=false,int BANKS=0,bool PEER_ONLY=false,bool TRIM_W2=false,bool PACK_W2=false>
__device__ void lw_bf_pack_pipeline(const uint32_t* x, const uint2* data,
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
            float2 scale=large_w2_scale_pair<1>(ws,e*N+c);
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
                        out[r*N+c]=__float2bfloat16(v*xs[r]*__bfloat162float(reinterpret_cast<const __nv_bfloat16*>(ws)[e*N+c])*prob[r]);
                    }
                }
            }
        }
        if constexpr(!TRIM_W2)__syncthreads();
    }
}

template<bool UP,int CAP,int NW=8,bool PEER_ONLY=false>
__device__ void lw_bf_pack_narrow(const uint32_t* x,const uint2* data,const uint2* mask,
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
            }else y[route*N+c]=__float2bfloat16(a[j]*xs[route]*__bfloat162float(reinterpret_cast<const __nv_bfloat16*>(ws)[e*N+c])*prob[route]);
        }
    }
}

template<bool TRIM,bool PACK>
__global__ void lw_bf_pack_epilogue_down(const uint32_t* x,const uint2* data,const uint2* mask,
    const int* rows,const int* counts,int m,const float* xs,const float* ws,const float* prob,__nv_bfloat16* out){
    extern __shared__ __align__(16) unsigned char mem[];
    int e=blockIdx.y,count=counts[e];
    if(!count)return;
    const int* pos=rows+e*m;
    if(count<=2){
        if(count==1)lw_bf_pack_narrow<false,1>(x,data,mask,pos,count,xs,ws,prob,out,reinterpret_cast<float*>(mem));
        else lw_bf_pack_narrow<false,2>(x,data,mask,pos,count,xs,ws,prob,out,reinterpret_cast<float*>(mem));
        return;
    }
    for(int first=0;first<count;first+=32){
        if(count-first>16)
            lw_bf_pack_pipeline<8,1,2,8,true,false,true,true,false,0,false,TRIM,PACK>(x,data,mask,pos,count,xs,ws,prob,out,first,mem);
        else
            lw_bf_pack_pipeline<8,1,1,8,true,false,true,true,false,0,false,TRIM,PACK>(x,data,mask,pos,count,xs,ws,prob,out,first,mem);
    }
}


template<int NW, int SPLIT, int GROUPS, int CHUNK, bool SHUFFLE, bool UP, bool SKIP=false, bool PIPE=false,bool HALF=false,int BANKS=0,bool PEER_ONLY=false,bool TRIM_W2=false,bool PACK_W2=false>
__device__ void lw_bf_trim_scalar_pipeline(const uint32_t* x, const uint2* data,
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
            float2 scale=large_w2_scale_pair<1>(ws,e*N+c);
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
                        out[r*N+c]=__float2bfloat16(v*xs[r]*__bfloat162float(reinterpret_cast<const __nv_bfloat16*>(ws)[e*N+c])*prob[r]);
                    }
                }
            }
        }
        if constexpr(!TRIM_W2)__syncthreads();
    }
}

template<bool UP,int CAP,int NW=8,bool PEER_ONLY=false>
__device__ void lw_bf_trim_scalar_narrow(const uint32_t* x,const uint2* data,const uint2* mask,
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
            }else y[route*N+c]=__float2bfloat16(a[j]*xs[route]*__bfloat162float(reinterpret_cast<const __nv_bfloat16*>(ws)[e*N+c])*prob[route]);
        }
    }
}

template<bool TRIM,bool PACK>
__global__ void lw_bf_trim_scalar_epilogue_down(const uint32_t* x,const uint2* data,const uint2* mask,
    const int* rows,const int* counts,int m,const float* xs,const float* ws,const float* prob,__nv_bfloat16* out){
    extern __shared__ __align__(16) unsigned char mem[];
    int e=blockIdx.y,count=counts[e];
    if(!count)return;
    const int* pos=rows+e*m;
    if(count<=2){
        if(count==1)lw_bf_trim_scalar_narrow<false,1>(x,data,mask,pos,count,xs,ws,prob,out,reinterpret_cast<float*>(mem));
        else lw_bf_trim_scalar_narrow<false,2>(x,data,mask,pos,count,xs,ws,prob,out,reinterpret_cast<float*>(mem));
        return;
    }
    for(int first=0;first<count;first+=32){
        if(count-first>16)
            lw_bf_trim_scalar_pipeline<8,1,2,8,true,false,true,true,false,0,false,TRIM,PACK>(x,data,mask,pos,count,xs,ws,prob,out,first,mem);
        else
            lw_bf_trim_scalar_pipeline<8,1,1,8,true,false,true,true,false,0,false,TRIM,PACK>(x,data,mask,pos,count,xs,ws,prob,out,first,mem);
    }
}


template<int NW, int SPLIT, int GROUPS, int CHUNK, bool SHUFFLE, bool UP, bool SKIP=false, bool PIPE=false,bool HALF=false,int BANKS=0,bool PEER_ONLY=false,bool TRIM_W2=false,bool PACK_W2=false>
__device__ void lw_bf_early_pipeline(const uint32_t* x, const uint2* data,
    const uint2* mask, const int* positions, int count, const float* xs,
    const float* ws, const float* prob, __nv_bfloat16* out, int first, unsigned char* memory,
    int e=blockIdx.y, int column_group=blockIdx.x) {
    constexpr int K=UP?2048:768, N=UP?768:2048, rowbytes=CHUNK*32;
    static_assert(!(TRIM_W2 || PACK_W2) || (!UP && SPLIT==1 && PIPE));
    auto* staged=reinterpret_cast<uint4*>(memory);
    int lane=threadIdx.x%32, warp=threadIdx.x/32, split=warp%SPLIT;
    int tile=column_group*(NW/SPLIT)+warp/SPLIT;
    const auto early_pair=large_w2_scale_pair<1>(ws,e*N+8*tile+2*(lane&3));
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
            float2 scale=early_pair;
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
                        out[r*N+c]=__float2bfloat16(v*xs[r]*__bfloat162float(reinterpret_cast<const __nv_bfloat16*>(ws)[e*N+c])*prob[r]);
                    }
                }
            }
        }
        if constexpr(!TRIM_W2)__syncthreads();
    }
}

template<bool UP,int CAP,int NW=8,bool PEER_ONLY=false>
__device__ void lw_bf_early_narrow(const uint32_t* x,const uint2* data,const uint2* mask,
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
            }else y[route*N+c]=__float2bfloat16(a[j]*xs[route]*__bfloat162float(reinterpret_cast<const __nv_bfloat16*>(ws)[e*N+c])*prob[route]);
        }
    }
}

template<bool TRIM,bool PACK>
__global__ void lw_bf_early_epilogue_down(const uint32_t* x,const uint2* data,const uint2* mask,
    const int* rows,const int* counts,int m,const float* xs,const float* ws,const float* prob,__nv_bfloat16* out){
    extern __shared__ __align__(16) unsigned char mem[];
    int e=blockIdx.y,count=counts[e];
    if(!count)return;
    const int* pos=rows+e*m;
    if(count<=2){
        if(count==1)lw_bf_early_narrow<false,1>(x,data,mask,pos,count,xs,ws,prob,out,reinterpret_cast<float*>(mem));
        else lw_bf_early_narrow<false,2>(x,data,mask,pos,count,xs,ws,prob,out,reinterpret_cast<float*>(mem));
        return;
    }
    for(int first=0;first<count;first+=32){
        if(count-first>16)
            lw_bf_early_pipeline<8,1,2,8,true,false,true,true,false,0,false,TRIM,PACK>(x,data,mask,pos,count,xs,ws,prob,out,first,mem);
        else
            lw_bf_early_pipeline<8,1,1,8,true,false,true,true,false,0,false,TRIM,PACK>(x,data,mask,pos,count,xs,ws,prob,out,first,mem);
    }
}


template<int NW, int SPLIT, int GROUPS, int CHUNK, bool SHUFFLE, bool UP, bool SKIP=false, bool PIPE=false,bool HALF=false,int BANKS=0,bool PEER_ONLY=false,bool TRIM_W2=false,bool PACK_W2=false>
__device__ void lw_bf_block_pipeline(const uint32_t* x, const uint2* data,
    const uint2* mask, const int* positions, int count, const float* xs,
    const float* ws, const float* prob, __nv_bfloat16* out, int first, unsigned char* memory,
    int e, int column_group,float2 outer_scale) {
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
            float2 scale=outer_scale;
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
                        out[r*N+c]=__float2bfloat16(v*xs[r]*__bfloat162float(reinterpret_cast<const __nv_bfloat16*>(ws)[e*N+c])*prob[r]);
                    }
                }
            }
        }
        if constexpr(!TRIM_W2)__syncthreads();
    }
}

template<bool UP,int CAP,int NW=8,bool PEER_ONLY=false>
__device__ void lw_bf_block_narrow(const uint32_t* x,const uint2* data,const uint2* mask,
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
            }else y[route*N+c]=__float2bfloat16(a[j]*xs[route]*__bfloat162float(reinterpret_cast<const __nv_bfloat16*>(ws)[e*N+c])*prob[route]);
        }
    }
}

template<bool TRIM,bool PACK>
__global__ void lw_bf_block_epilogue_down(const uint32_t* x,const uint2* data,const uint2* mask,
    const int* rows,const int* counts,int m,const float* xs,const float* ws,const float* prob,__nv_bfloat16* out){
    extern __shared__ __align__(16) unsigned char mem[];
    int e=blockIdx.y,count=counts[e];
    if(!count)return;
    const int* pos=rows+e*m;
    if(count<=2){
        if(count==1)lw_bf_block_narrow<false,1>(x,data,mask,pos,count,xs,ws,prob,out,reinterpret_cast<float*>(mem));
        else lw_bf_block_narrow<false,2>(x,data,mask,pos,count,xs,ws,prob,out,reinterpret_cast<float*>(mem));
        return;
    }
    const int col=(blockIdx.x*8+threadIdx.x/32)*8+2*(threadIdx.x%4);
    float2 outer_scale=large_w2_scale_pair<1>(ws,e*2048+col);
    for(int first=0;first<count;first+=32){
        if(count-first>16)
            lw_bf_block_pipeline<8,1,2,8,true,false,true,true,false,0,false,TRIM,PACK>(x,data,mask,pos,count,xs,ws,prob,out,first,mem,e,blockIdx.x,outer_scale);
        else
            lw_bf_block_pipeline<8,1,1,8,true,false,true,true,false,0,false,TRIM,PACK>(x,data,mask,pos,count,xs,ws,prob,out,first,mem,e,blockIdx.x,outer_scale);
    }
}


template<int NW, int SPLIT, int GROUPS, int CHUNK, bool SHUFFLE, bool UP, bool SKIP=false, bool PIPE=false,bool HALF=false,int BANKS=0,bool PEER_ONLY=false,bool TRIM_W2=false,bool PACK_W2=false>
__device__ void lw_fp_early_pipeline(const uint32_t* x, const uint2* data,
    const uint2* mask, const int* positions, int count, const float* xs,
    const float* ws, const float* prob, __nv_bfloat16* out, int first, unsigned char* memory,
    int e=blockIdx.y, int column_group=blockIdx.x) {
    constexpr int K=UP?2048:768, N=UP?768:2048, rowbytes=CHUNK*32;
    static_assert(!(TRIM_W2 || PACK_W2) || (!UP && SPLIT==1 && PIPE));
    auto* staged=reinterpret_cast<uint4*>(memory);
    int lane=threadIdx.x%32, warp=threadIdx.x/32, split=warp%SPLIT;
    int tile=column_group*(NW/SPLIT)+warp/SPLIT;
    const auto early_pair=large_w2_scale_pair<0>(ws,e*N+8*tile+2*(lane&3));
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
            float2 scale=early_pair;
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

template<bool UP,int CAP,int NW=8,bool PEER_ONLY=false>
__device__ void lw_fp_early_narrow(const uint32_t* x,const uint2* data,const uint2* mask,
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

template<bool TRIM,bool PACK>
__global__ void lw_fp_early_epilogue_down(const uint32_t* x,const uint2* data,const uint2* mask,
    const int* rows,const int* counts,int m,const float* xs,const float* ws,const float* prob,__nv_bfloat16* out){
    extern __shared__ __align__(16) unsigned char mem[];
    int e=blockIdx.y,count=counts[e];
    if(!count)return;
    const int* pos=rows+e*m;
    if(count<=2){
        if(count==1)lw_fp_early_narrow<false,1>(x,data,mask,pos,count,xs,ws,prob,out,reinterpret_cast<float*>(mem));
        else lw_fp_early_narrow<false,2>(x,data,mask,pos,count,xs,ws,prob,out,reinterpret_cast<float*>(mem));
        return;
    }
    for(int first=0;first<count;first+=32){
        if(count-first>16)
            lw_fp_early_pipeline<8,1,2,8,true,false,true,true,false,0,false,TRIM,PACK>(x,data,mask,pos,count,xs,ws,prob,out,first,mem);
        else
            lw_fp_early_pipeline<8,1,1,8,true,false,true,true,false,0,false,TRIM,PACK>(x,data,mask,pos,count,xs,ws,prob,out,first,mem);
    }
}


template<int NW, int SPLIT, int GROUPS, int CHUNK, bool SHUFFLE, bool UP, bool SKIP=false, bool PIPE=false,bool HALF=false,int BANKS=0,bool PEER_ONLY=false,bool TRIM_W2=false,bool PACK_W2=false>
__device__ void lw_fp_block_pipeline(const uint32_t* x, const uint2* data,
    const uint2* mask, const int* positions, int count, const float* xs,
    const float* ws, const float* prob, __nv_bfloat16* out, int first, unsigned char* memory,
    int e, int column_group,float2 outer_scale) {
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
            float2 scale=outer_scale;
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

template<bool UP,int CAP,int NW=8,bool PEER_ONLY=false>
__device__ void lw_fp_block_narrow(const uint32_t* x,const uint2* data,const uint2* mask,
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

template<bool TRIM,bool PACK>
__global__ void lw_fp_block_epilogue_down(const uint32_t* x,const uint2* data,const uint2* mask,
    const int* rows,const int* counts,int m,const float* xs,const float* ws,const float* prob,__nv_bfloat16* out){
    extern __shared__ __align__(16) unsigned char mem[];
    int e=blockIdx.y,count=counts[e];
    if(!count)return;
    const int* pos=rows+e*m;
    if(count<=2){
        if(count==1)lw_fp_block_narrow<false,1>(x,data,mask,pos,count,xs,ws,prob,out,reinterpret_cast<float*>(mem));
        else lw_fp_block_narrow<false,2>(x,data,mask,pos,count,xs,ws,prob,out,reinterpret_cast<float*>(mem));
        return;
    }
    const int col=(blockIdx.x*8+threadIdx.x/32)*8+2*(threadIdx.x%4);
    float2 outer_scale=large_w2_scale_pair<0>(ws,e*2048+col);
    for(int first=0;first<count;first+=32){
        if(count-first>16)
            lw_fp_block_pipeline<8,1,2,8,true,false,true,true,false,0,false,TRIM,PACK>(x,data,mask,pos,count,xs,ws,prob,out,first,mem,e,blockIdx.x,outer_scale);
        else
            lw_fp_block_pipeline<8,1,1,8,true,false,true,true,false,0,false,TRIM,PACK>(x,data,mask,pos,count,xs,ws,prob,out,first,mem,e,blockIdx.x,outer_scale);
    }
}


template<int NW, int SPLIT, int GROUPS, int CHUNK, bool SHUFFLE, bool UP, bool SKIP=false, bool PIPE=false,bool HALF=false,int BANKS=0,bool PEER_ONLY=false,bool TRIM_W2=false,bool PACK_W2=false>
__device__ void lw_bf_cg_pipeline(const uint32_t* x, const uint2* data,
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
            float2 scale=large_w2_scale_pair<2>(ws,e*N+c);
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
                        out[r*N+c]=__float2bfloat16(v*xs[r]*__bfloat162float(reinterpret_cast<const __nv_bfloat16*>(ws)[e*N+c])*prob[r]);
                    }
                }
            }
        }
        if constexpr(!TRIM_W2)__syncthreads();
    }
}

template<bool UP,int CAP,int NW=8,bool PEER_ONLY=false>
__device__ void lw_bf_cg_narrow(const uint32_t* x,const uint2* data,const uint2* mask,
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
            }else y[route*N+c]=__float2bfloat16(a[j]*xs[route]*__bfloat162float(reinterpret_cast<const __nv_bfloat16*>(ws)[e*N+c])*prob[route]);
        }
    }
}

template<bool TRIM,bool PACK>
__global__ void lw_bf_cg_epilogue_down(const uint32_t* x,const uint2* data,const uint2* mask,
    const int* rows,const int* counts,int m,const float* xs,const float* ws,const float* prob,__nv_bfloat16* out){
    extern __shared__ __align__(16) unsigned char mem[];
    int e=blockIdx.y,count=counts[e];
    if(!count)return;
    const int* pos=rows+e*m;
    if(count<=2){
        if(count==1)lw_bf_cg_narrow<false,1>(x,data,mask,pos,count,xs,ws,prob,out,reinterpret_cast<float*>(mem));
        else lw_bf_cg_narrow<false,2>(x,data,mask,pos,count,xs,ws,prob,out,reinterpret_cast<float*>(mem));
        return;
    }
    for(int first=0;first<count;first+=32){
        if(count-first>16)
            lw_bf_cg_pipeline<8,1,2,8,true,false,true,true,false,0,false,TRIM,PACK>(x,data,mask,pos,count,xs,ws,prob,out,first,mem);
        else
            lw_bf_cg_pipeline<8,1,1,8,true,false,true,true,false,0,false,TRIM,PACK>(x,data,mask,pos,count,xs,ws,prob,out,first,mem);
    }
}


template<int NW, int SPLIT, int GROUPS, int CHUNK, bool SHUFFLE, bool UP, bool SKIP=false, bool PIPE=false,bool HALF=false,int BANKS=0,bool PEER_ONLY=false,bool TRIM_W2=false,bool PACK_W2=false>
__device__ void lw_bf_block_cg_pipeline(const uint32_t* x, const uint2* data,
    const uint2* mask, const int* positions, int count, const float* xs,
    const float* ws, const float* prob, __nv_bfloat16* out, int first, unsigned char* memory,
    int e, int column_group,float2 outer_scale) {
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
            float2 scale=outer_scale;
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
                        out[r*N+c]=__float2bfloat16(v*xs[r]*__bfloat162float(reinterpret_cast<const __nv_bfloat16*>(ws)[e*N+c])*prob[r]);
                    }
                }
            }
        }
        if constexpr(!TRIM_W2)__syncthreads();
    }
}

template<bool UP,int CAP,int NW=8,bool PEER_ONLY=false>
__device__ void lw_bf_block_cg_narrow(const uint32_t* x,const uint2* data,const uint2* mask,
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
            }else y[route*N+c]=__float2bfloat16(a[j]*xs[route]*__bfloat162float(reinterpret_cast<const __nv_bfloat16*>(ws)[e*N+c])*prob[route]);
        }
    }
}

template<bool TRIM,bool PACK>
__global__ void lw_bf_block_cg_epilogue_down(const uint32_t* x,const uint2* data,const uint2* mask,
    const int* rows,const int* counts,int m,const float* xs,const float* ws,const float* prob,__nv_bfloat16* out){
    extern __shared__ __align__(16) unsigned char mem[];
    int e=blockIdx.y,count=counts[e];
    if(!count)return;
    const int* pos=rows+e*m;
    if(count<=2){
        if(count==1)lw_bf_block_cg_narrow<false,1>(x,data,mask,pos,count,xs,ws,prob,out,reinterpret_cast<float*>(mem));
        else lw_bf_block_cg_narrow<false,2>(x,data,mask,pos,count,xs,ws,prob,out,reinterpret_cast<float*>(mem));
        return;
    }
    const int col=(blockIdx.x*8+threadIdx.x/32)*8+2*(threadIdx.x%4);
    float2 outer_scale=large_w2_scale_pair<2>(ws,e*2048+col);
    for(int first=0;first<count;first+=32){
        if(count-first>16)
            lw_bf_block_cg_pipeline<8,1,2,8,true,false,true,true,false,0,false,TRIM,PACK>(x,data,mask,pos,count,xs,ws,prob,out,first,mem,e,blockIdx.x,outer_scale);
        else
            lw_bf_block_cg_pipeline<8,1,1,8,true,false,true,true,false,0,false,TRIM,PACK>(x,data,mask,pos,count,xs,ws,prob,out,first,mem,e,blockIdx.x,outer_scale);
    }
}


extern "C" int register_down_launch(const uint32_t* x,const uint2* data,const uint2* mask,
    const int* rows,const int* counts,int m,const float* xs,const float* ws,const float* prob,
    __nv_bfloat16* out,int mode,cudaStream_t stream){
if(m<120 || m>288)return -1;
switch(mode){
case 0: lw_original_epilogue_down<false,false><<<dim3(32,128),256,16384,stream>>>(x,data,mask,rows,counts,m,xs,ws,prob,out);break;
case 1: lw_bf_scalar_epilogue_down<false,false><<<dim3(32,128),256,16384,stream>>>(x,data,mask,rows,counts,m,xs,ws,prob,out);break;
case 2: lw_fp_trim_pack_epilogue_down<true,true><<<dim3(32,128),256,16384,stream>>>(x,data,mask,rows,counts,m,xs,ws,prob,out);break;
case 3: lw_bf_trim_pack_epilogue_down<true,true><<<dim3(32,128),256,16384,stream>>>(x,data,mask,rows,counts,m,xs,ws,prob,out);break;
case 4: lw_bf_pack_epilogue_down<false,true><<<dim3(32,128),256,16384,stream>>>(x,data,mask,rows,counts,m,xs,ws,prob,out);break;
case 5: lw_bf_trim_scalar_epilogue_down<true,false><<<dim3(32,128),256,16384,stream>>>(x,data,mask,rows,counts,m,xs,ws,prob,out);break;
case 6: lw_bf_early_epilogue_down<true,true><<<dim3(32,128),256,16384,stream>>>(x,data,mask,rows,counts,m,xs,ws,prob,out);break;
case 7: lw_bf_block_epilogue_down<true,true><<<dim3(32,128),256,16384,stream>>>(x,data,mask,rows,counts,m,xs,ws,prob,out);break;
case 8: lw_fp_early_epilogue_down<true,true><<<dim3(32,128),256,16384,stream>>>(x,data,mask,rows,counts,m,xs,ws,prob,out);break;
case 9: lw_fp_block_epilogue_down<true,true><<<dim3(32,128),256,16384,stream>>>(x,data,mask,rows,counts,m,xs,ws,prob,out);break;
case 10: lw_bf_cg_epilogue_down<true,true><<<dim3(32,128),256,16384,stream>>>(x,data,mask,rows,counts,m,xs,ws,prob,out);break;
case 11: lw_bf_block_cg_epilogue_down<true,true><<<dim3(32,128),256,16384,stream>>>(x,data,mask,rows,counts,m,xs,ws,prob,out);break;
default:return -1;}return cudaGetLastError();}
