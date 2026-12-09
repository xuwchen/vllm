// Repack only the main FP8 payload. The two compressed exponent planes
// retain their canonical addresses and CUDA hardware compression format.
__device__ __forceinline__ void read_gate_up(const uint2* data,const uint2* plane,
    int expert,int offset,int lane,uint2 (&gate)[8],uint2 (&up)[8]){
    const int base=expert*1536;
    const uint2 gm=plane[(base+offset)*32+lane];
    const uint2 um=plane[(base+768+offset)*32+lane];
#if MOE_GATE_PAIR_SPAN==0
    const uint4* pairs=reinterpret_cast<const uint4*>(data)+(expert*768+offset)*224;
    #pragma unroll
    for(int j=0;j<7;j++){
        uint4 packed=pairs[j*32+lane];
        gate[j]=make_uint2(packed.x,packed.y);
        up[j]=make_uint2(packed.z,packed.w);
    }
#else
    constexpr int span=MOE_GATE_PAIR_SPAN;
    static_assert(768%span==0);
    int first=base+(offset/span)*(2*span)+offset%span;
    #pragma unroll
    for(int j=0;j<7;j++){
        gate[j]=data[(first*7+j)*32+lane];
        up[j]=data[((first+span)*7+j)*32+lane];
    }
#endif
    restore_packet(gm,gate);
    restore_packet(um,up);
}
