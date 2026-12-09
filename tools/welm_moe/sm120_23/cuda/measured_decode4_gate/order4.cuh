
__device__ __forceinline__ int route4() {
    int groups = 32/ROUTES;
    int group = groups==1 ? 0 : (96/WIDTH==1 ? blockIdx.z :
                (Y_TILE_FIRST ? blockIdx.z/(96/WIDTH) : blockIdx.z%groups));
    int raw = group*ROUTES + (ROUTES==1 ? 0 : blockIdx.y);
    return RANK_FIRST ? (raw%4)*8+raw/4 : raw;
}
__device__ __forceinline__ int tile4() {
    int groups=96/WIDTH;
    int group=groups==1 ? 0 : (32/ROUTES==1 ? blockIdx.z :
              (Y_TILE_FIRST ? blockIdx.z%groups : blockIdx.z/(32/ROUTES)));
    int tile=group*WIDTH + (WIDTH==1 ? 0 : blockIdx.x);
    return ROTATE ? (tile+ROTATE*(route4()%4))%96 : tile;
}
