// Keep each split's eight MMA operations in their original order. Stage four
// K-fragments at a time while keeping all eight decoded weight fragments live.
template<int NW,int GROUPS,bool PIPE>
__device__ void half_panel(const uint32_t* x,const uint2* data,const uint2* mask,
 const int* positions,int count,int first,int expert,int tile,unsigned char* memory,
 float (&a)[GROUPS][4],float (&b)[GROUPS][4]){
    constexpr int vectors=2*GROUPS*16*8;
    uint4* staged=reinterpret_cast<uint4*>(memory);
    int lane=threadIdx.x%32, split=(threadIdx.x/32)%2;
    auto copy=[&](int phase,int bank){
        for(int i=threadIdx.x;i<vectors;i+=NW*32){
            int segment=i%8,row=(i/8)%(GROUPS*16),kpart=i/(8*GROUPS*16);
            if(first+row>=count)continue;
            int token=positions[first+row]/8;
            int vector=(phase/2)*32+kpart*16+(phase%2)*8+segment;
            auto src=reinterpret_cast<const uint4*>(x)+token*128+vector;
            auto dest=staged+bank*vectors+i-segment+(segment^(row%8));
            unsigned addr=__cvta_generic_to_shared(dest);
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"::"r"(addr),"l"(src));
        }
        asm volatile("cp.async.commit_group;");
    };
    if constexpr(PIPE)copy(0,0);
    for(int packet=0;packet<4;packet++){
        uint2 gate[8],up[8];
        int offset=(expert*192+tile)*8+2*packet+split;
        get8<true>(data,mask,offset,lane,gate);
        get8<true>(data,mask,offset+768,lane,up);
        #pragma unroll
        for(int half=0;half<2;half++){
            int phase=2*packet+half,bank=PIPE?half:0;
            if constexpr(!PIPE)copy(phase,0);
            asm volatile("cp.async.wait_group 0;");
            __syncthreads();
            if constexpr(PIPE){if(phase<7)copy(phase+1,1-bank);}
            #pragma unroll
            for(int j=0;j<4;j++){
                #pragma unroll
                for(int g=0;g<GROUPS;g++){
                    int row=min(g*16+lane%16,count-first-1),seg=j*2+lane/16;
                    auto ptr=staged+bank*vectors+(split*GROUPS*16+row)*8+(seg^(row%8));
                    unsigned addr=__cvta_generic_to_shared(ptr);
                    uint32_t p,q,r,s;
                    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                        :"=r"(p),"=r"(q),"=r"(r),"=r"(s):"r"(addr));
                    fullmma(a[g],p,q,r,s,gate[4*half+j]);
                    fullmma(b[g],p,q,r,s,up[4*half+j]);
                }
            }
            if constexpr(!PIPE)__syncthreads();
        }
    }
    if constexpr(PIPE)__syncthreads();
}
