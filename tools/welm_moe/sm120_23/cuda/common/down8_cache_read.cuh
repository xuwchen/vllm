// The packet layout and exponent restoration match get8<true,true>.
// The three loads can carry independent L1/L2 cache hints.
__device__ __forceinline__ void decode_down_packet(const uint2* data,const uint2* plane,
        int packet,int lane,uint2 (&v)[8]){
    const uint2* base=data+packet*224;
    uint2 m;
#ifdef PLANE_OP
    asm("ld.global" PLANE_OP ".v2.u32 {%0,%1},[%2];":"=r"(m.x),"=r"(m.y):"l"(plane+packet*32+lane));
#else
    m=plane[packet*32+lane];
#endif
    #pragma unroll
    for(int p=0;p<3;p++){
        const uint4* ptr=reinterpret_cast<const uint4*>(base)+p*32+lane;
        uint4 w;
#ifdef PAIR_OP
        asm("ld.global" PAIR_OP ".v4.u32 {%0,%1,%2,%3},[%4];":"=r"(w.x),"=r"(w.y),"=r"(w.z),"=r"(w.w):"l"(ptr));
#else
        w=*ptr;
#endif
        v[2*p]=make_uint2(w.x,w.y);
        v[2*p+1]=make_uint2(w.z,w.w);
    }
#ifdef TAIL_OP
    asm("ld.global" TAIL_OP ".v2.u32 {%0,%1},[%2];":"=r"(v[6].x),"=r"(v[6].y):"l"(base+192+lane));
#else
    v[6]=base[192+lane];
#endif
    restore_packet(m,v);
}
