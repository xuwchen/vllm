// Each expert keeps the original seven-plane prefetch span. Six contiguous
// planes carry low bits and sign. The seventh carries the bit-5 residual.
constexpr int packets_per_expert = 1536;
constexpr unsigned low_bits = 0x9f9f9f9fu;
constexpr unsigned ones = 0x01010101u;
__device__ __forceinline__ unsigned high5(unsigned w) {
    // Predict magnitude in [88,119] from the retained five low bits.
    return ~((w << 1) & (w << 2)) & 0x20202020u;
}
__device__ __forceinline__ int fixed_index(int packet, int lane) {
    return (packet / packets_per_expert * packets_per_expert * 7
            + packet % packets_per_expert * 6) * 32 + lane;
}
__device__ __forceinline__ int side_index(int packet, int lane) {
    return ((packet / packets_per_expert * 7 + 6) * packets_per_expert
            + packet % packets_per_expert) * 32 + lane;
}
__device__ __forceinline__ void unpack_six(const uint2* src, uint2 a, uint2 b, uint2 (&w)[8]) {
    uint2 u{}, v{};
    #pragma unroll
    for (int j = 0; j < 6; ++j) {
        uint2 p = src[j * 32];
        const int bit = j == 5 ? 7 : j;
        u.x |= ((p.x >> 5) & ones) << bit;
        u.y |= ((p.y >> 5) & ones) << bit;
        v.x |= ((p.x >> 6) & ones) << bit;
        v.y |= ((p.y >> 6) & ones) << bit;
        w[j] = make_uint2(p.x & low_bits, p.y & low_bits);
    }
    w[6] = u;
    w[7] = v;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        w[j].x |= (((~a.x >> j) & ones) << 6) | ((((b.x >> j) & ones) << 5) ^ high5(w[j].x));
        w[j].y |= (((~a.y >> j) & ones) << 6) | ((((b.y >> j) & ones) << 5) ^ high5(w[j].y));
    }
}

__device__ __forceinline__ void load_six(const uint2* data, const uint2* mask,
                                         int packet, int lane, uint2 (&w)[8]) {
    unpack_six(data + fixed_index(packet, lane), mask[packet * 32 + lane],
               data[side_index(packet, lane)], w);
}
