// Rotate 16-row activation panels through two or three shared banks. One warp
// keeps its K packet of weights for all row panels before advancing K.
template<int NW,int GROUPS,int BANKS>
__device__ void row_ring(const uint32_t* x,const uint2* data,const uint2* mask,
 const int* positions,int count,int first,int expert,int tile,unsigned char* memory,
 float (&a)[GROUPS][4],float (&b)[GROUPS][4]){
    constexpr int vectors=2*16*16,phases=4*GROUPS;
    uint4* staged=reinterpret_cast<uint4*>(memory);
    int lane=threadIdx.x%32,kpart=(threadIdx.x/32)%2;
    auto copy=[&](int phase){
        if(phase<phases){
            int start=first+16*(phase%GROUPS);
            for(int i=threadIdx.x;i<vectors;i+=NW*32){
                int segment=i%16,row=(i/16)%16;
                if(start+row>=count)continue;
                int id=positions[start+row]/8;
                int vec=32*(phase/GROUPS)+16*(i/256)+segment;
                auto src=reinterpret_cast<const uint4*>(x)+id*128+vec;
                auto dst=staged+(phase%BANKS)*vectors+i-segment+(segment^row);
                unsigned addr=__cvta_generic_to_shared(dst);
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"::"r"(addr),"l"(src));
            }
        }
        asm volatile("cp.async.commit_group;");
    };
    #pragma unroll
    for(int i=0;i<BANKS-1;i++)copy(i);
    for(int k=0;k<4;k++){
        uint2 gate[8],up[8];
        int offset=(expert*192+tile)*8+2*k+kpart;
        get8<true>(data,mask,offset,lane,gate);
        get8<true>(data,mask,offset+768,lane,up);
        #pragma unroll
        for(int g=0;g<GROUPS;g++){
            int phase=k*GROUPS+g;
            asm volatile("cp.async.wait_group %0;"::"n"(BANKS-2));
            __syncthreads();
            copy(phase+BANKS-1);
            // A fully padded group has no output. Point its lanes at a
            // reserved row within this bank so all threads still execute MMA.
            int row=max(0,min(lane%16,count-first-16*g-1));
            #pragma unroll
            for(int j=0;j<8;j++){
                int segment=(2*j+lane/16)^row;
                auto ptr=staged+(phase%BANKS)*vectors+(kpart*16+row)*16+segment;
                unsigned addr=__cvta_generic_to_shared(ptr);
                uint32_t p,q,r,s;
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                    :"=r"(p),"=r"(q),"=r"(r),"=r"(s):"r"(addr));
                fullmma(a[g],p,q,r,s,gate[j]);
                fullmma(b[g],p,q,r,s,up[j]);
            }
        }
    }
    asm volatile("cp.async.wait_group 0;");
    __syncthreads();
}
