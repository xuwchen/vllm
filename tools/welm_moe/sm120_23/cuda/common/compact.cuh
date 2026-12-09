// The first 1,664 bytes of every packet hold six dense fragments and 256
// four-bit codes. The rest is a variable-size lossless exception stream.
constexpr int packet_count = 128 * packets_per_expert;
constexpr int header_bytes = packet_count * (8 + 32);
__device__ __forceinline__ unsigned residual_code(unsigned a, unsigned b) {
    if (a) return 15;  // literal bit-5 and bit-6 residual bytes
    if (!b) return 0;
    if (!(b & (b - 1))) return __ffs(b);
    if (b == 3) return 9;
    if (b == 6) return 10;
    if (b == 12) return 11;
    if (b == 24) return 12;
    if (b == 48) return 13;
    return 14;          // literal bit-5 residual only
}
__device__ __forceinline__ unsigned residual_value(unsigned code) {
    if (!code) return 0;
    return code <= 8 ? 1u << (code - 1) : 3u << (code - 9);
}
__device__ __forceinline__ void load_compact(const uint2* data, const uint2* aux,
                                              int packet, int lane, uint2 (&w)[8]) {
    const uint2* src = data + packet * 208;
    unsigned codes = reinterpret_cast<const unsigned*>(src + 192)[lane];
    const auto meta = reinterpret_cast<const unsigned char*>(aux);
    unsigned offset = reinterpret_cast<const unsigned*>(aux)[packet * 2 + lane / 16]
                    + meta[packet_count * 8 + packet * 32 + lane];
    const unsigned char* literals = meta + header_bytes + offset;
    uint2 a{}, b{};
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        unsigned code = (codes >> (i * 4)) & 15;
        unsigned rb = code >= 14 ? *literals++ : residual_value(code);
        unsigned ra = code == 15 ? *literals++ : 0;
        if (i < 4) {
            a.x |= ra << (i * 8); b.x |= rb << (i * 8);
        } else {
            a.y |= ra << ((i - 4) * 8); b.y |= rb << ((i - 4) * 8);
        }
    }
    unpack_six(src + lane, a, b, w);
}
