// The epilogue consumes two adjacent gate and two adjacent up channel scales.
struct ChannelPair { float2 gate, up; };
__device__ __forceinline__ float scale_from_bits(unsigned bits) {
    return __uint_as_float(bits << 16);
}
template<int TILE, bool BF16, bool WIDE>
__device__ __forceinline__ ChannelPair read_scale_pair(const float* weights,int expert,int col) {
    const int g = expert*1536 + (col/TILE)*(2*TILE) + col%TILE;
    const int u = g+TILE;
    const auto* bf = reinterpret_cast<const unsigned short*>(weights);
    if constexpr (WIDE && TILE<=2) {
        float4 r;
        if constexpr (BF16) {
            uint2 t=*reinterpret_cast<const uint2*>(bf+g);
            r=make_float4(scale_from_bits(t.x&65535),scale_from_bits(t.x>>16),
                          scale_from_bits(t.y&65535),scale_from_bits(t.y>>16));
        } else r=*reinterpret_cast<const float4*>(weights+g);
        if constexpr (TILE==2) return {make_float2(r.x,r.y),make_float2(r.z,r.w)};
        else return {make_float2(r.x,r.z),make_float2(r.y,r.w)};
    } else if constexpr(WIDE) {
        if constexpr(BF16) {
            unsigned a=*reinterpret_cast<const unsigned*>(bf+g),b=*reinterpret_cast<const unsigned*>(bf+u);
            return {make_float2(scale_from_bits(a&65535),scale_from_bits(a>>16)),
                    make_float2(scale_from_bits(b&65535),scale_from_bits(b>>16))};
        } else return {*reinterpret_cast<const float2*>(weights+g),*reinterpret_cast<const float2*>(weights+u)};
    } else {
        constexpr int next=TILE==1?2:1;
        if constexpr(BF16) return {make_float2(scale_from_bits(bf[g]),scale_from_bits(bf[g+next])),
                                  make_float2(scale_from_bits(bf[u]),scale_from_bits(bf[u+next]))};
        else return {make_float2(weights[g],weights[g+next]),make_float2(weights[u],weights[u+next])};
    }
}

template<int GROUP>
__device__ __forceinline__ ChannelPair read_delta_pair(const float* weights,int expert,int col) {
    constexpr int elements=128*1536;
    const auto* codes=reinterpret_cast<const unsigned char*>(weights);
    const auto* desc=reinterpret_cast<const unsigned*>(codes+elements);
    const auto* fallback=reinterpret_cast<const unsigned short*>(desc+elements/GROUP);
    int at=expert*1536+2*col;
    unsigned meta=desc[at/GROUP];
    unsigned ab,cd;
    if(meta & 0x80000000u) {
        uint2 four=*reinterpret_cast<const uint2*>(fallback+(meta&0x7fffffff)*GROUP+at%GROUP);
        ab=four.x; cd=four.y;
    } else {
        unsigned four=*reinterpret_cast<const unsigned*>(codes+at);
        ab=(meta+(four&255)) | ((meta+((four>>8)&255))<<16);
        cd=(meta+((four>>16)&255)) | ((meta+(four>>24))<<16);
    }
    return {make_float2(scale_from_bits(ab&65535),scale_from_bits(ab>>16)),
            make_float2(scale_from_bits(cd&65535),scale_from_bits(cd>>16))};
}
