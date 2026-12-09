// Down K=768 has exactly three 256-column packets. Test mask lookahead,
// full K lookahead, and 128-bit paired fragment loads independently.
template<int MODE>
struct DownPacketReader {
    static constexpr bool wide=MODE>=2, preload=MODE==1 || MODE==3 || MODE==4;
    const uint2* data;
    uint2 planes[3];
    uint2 saved[preload?3:1][preload?8:1];
    int lane;
    __device__ __forceinline__ DownPacketReader(const uint2* values,const uint2* mask,int base,int l)
        : data(values+base*224),lane(l){
        #pragma unroll
        for(int g=0;g<3;g++)planes[g]=mask[(base+g)*32+lane];
        if constexpr(MODE==4){
            // Flatten the three packets so two boundary fragments can be paired.
            #pragma unroll
            for(int pair=0;pair<10;pair++){
                uint4 v=reinterpret_cast<const uint4*>(data)[pair*32+lane];
                saved[(2*pair)/7][(2*pair)%7]=make_uint2(v.x,v.y);
                saved[(2*pair+1)/7][(2*pair+1)%7]=make_uint2(v.z,v.w);
            }
            saved[2][6]=data[20*32+lane];
        }else if constexpr(preload){
            #pragma unroll
            for(int g=0;g<3;g++)raw(g,saved[g]);
        }
    }
    __device__ __forceinline__ void raw(int g,uint2 (&w)[8]) const{
        const uint2* base=data+g*224;
        if constexpr(wide){
            read_paired_down(base,lane,w);
        }else{
            #pragma unroll
            for(int j=0;j<7;j++)w[j]=base[j*32+lane];
        }
    }
    __device__ __forceinline__ void load(int g,uint2 (&w)[8]) const{
        if constexpr(preload){
            #pragma unroll
            for(int j=0;j<7;j++)w[j]=saved[g][j];
        }else raw(g,w);
        restore_packet(planes[g],w);
    }
};
