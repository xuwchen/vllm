#include <cuda.h>
#include <stddef.h>
struct Allocation {
    CUdeviceptr address;
    CUmemGenericAllocationHandle handle;
    size_t length;
    int granted;
};
extern "C" int allocate(size_t requested,int compress,Allocation* out) {
    CUdevice dev;
    CUresult e=cuCtxGetDevice(&dev);
    if(e) return e;
    CUmemAllocationProp prop{};
    prop.type=CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type=CU_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id=dev;
    prop.allocFlags.compressionType=compress?CU_MEM_ALLOCATION_COMP_GENERIC:CU_MEM_ALLOCATION_COMP_NONE;
    size_t gran;
    if((e=cuMemGetAllocationGranularity(&gran,&prop,CU_MEM_ALLOC_GRANULARITY_MINIMUM)))return e;
    out->length=(requested+gran-1)/gran*gran;
    if((e=cuMemCreate(&out->handle,out->length,&prop,0)))return e;
    if((e=cuMemAddressReserve(&out->address,out->length,gran,0,0)))goto handle;
    if((e=cuMemMap(out->address,out->length,0,out->handle,0)))goto address;
    {
        CUmemAccessDesc access{};
        access.location=prop.location;
        access.flags=CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
        if((e=cuMemSetAccess(out->address,out->length,&access,1)))goto map;
        CUmemAllocationProp actual{};
        if((e=cuMemGetAllocationPropertiesFromHandle(&actual,out->handle)))goto map;
        out->granted=actual.allocFlags.compressionType;
    }
    return CUDA_SUCCESS;
map: cuMemUnmap(out->address,out->length);
address: cuMemAddressFree(out->address,out->length);
handle: cuMemRelease(out->handle);
    return e;
}
extern "C" int release(Allocation* a) {
    CUresult e;
    if((e=cuMemUnmap(a->address,a->length)))return e;
    if((e=cuMemAddressFree(a->address,a->length)))return e;
    return cuMemRelease(a->handle);
}
