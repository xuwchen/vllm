"""Single-GPU experiment. Pack the immutable gate/up weights once during loading."""
import ctypes
from pathlib import Path

import torch
import triton
import triton.language as tl

directory = Path(__file__).parent
driver = ctypes.CDLL(str(directory / 'vmm.so'))


class Allocation(ctypes.Structure):
    _fields_=[('ptr',ctypes.c_uint64),('handle',ctypes.c_uint64),('size',ctypes.c_size_t),('granted',ctypes.c_int)]


class Array:
    def __init__(self,pointer,size):
        self.__cuda_array_interface__={'shape':(size,),'typestr':'|u1','data':(pointer,False),'version':3}


@triton.jit
def encode(W, Data, Mask, K:tl.constexpr):
    group=tl.program_id(0)
    i=tl.arange(0,256)
    n=(group//(K//256))*8+i//32
    k=(group%(K//256))*256+(i%8//4)*16+(i//8%4)*4+i%4
    address=W+n.to(tl.int64)*K+k
    last=tl.load(address+7*32)
    rare=(((last>>6)^1)&1)<<7
    for j in tl.static_range(7):
        origin=tl.load(address+j*32)
        bit=j if j<6 else 7
        value=(origin&191)|(((last>>bit)&1)<<6)
        offset=(group*7+j)*256+i
        if K==768 and j<6:
            offset=group*1792+(j//2)*512+(i//8)*16+(j%2)*8+i%8
        tl.store(Data+offset,value)
        rare=rare|((((origin>>6)^1)&1)<<j)
    tl.store(Mask+group*256+i,rare)


_registry={}
shared_gate4_weights = set()
def prepare(weight):
    size=weight.numel()//8
    allocation=Allocation()
    err=driver.allocate(ctypes.c_size_t(size),1,ctypes.byref(allocation))
    if err:raise RuntimeError('CUDA compressed allocation',err)
    if not allocation.granted:
        driver.release(ctypes.byref(allocation))
        raise RuntimeError('hardware compression unavailable')
    try:
        mask=torch.as_tensor(Array(allocation.ptr,size),device=weight.device)
        data=torch.empty(7*size,device=weight.device,dtype=torch.uint8)
        encode[(size//256,)](weight.view(torch.uint8),data,mask,weight.shape[-1],num_warps=4)
        # Static weights remain alive for the lifetime of this isolated engine.
        _registry[weight.data_ptr()]=(allocation,data,mask)
        return data,mask
    except BaseException:
        driver.release(ctypes.byref(allocation))
        raise


valid_library=ctypes.CDLL(str(directory/'vertical_valid.so'))
plain4_scale=ctypes.CDLL(str(directory/'plain4_scale.so')).valid_launch
measured_gate4=ctypes.CDLL(str(directory/'measured_decode4_gate.so')).group_launch
from .decode8_gate_scale_layout import encode as encode_gate_scales
gate_scale_variants=[ctypes.CDLL(str(directory/('gate_scale_'+n+'.so'))).group_launch for n in ['bf16_t768_v1']]
gate_scale_buffers={}
def bind_gate_scales(ptr,scale):
    if ptr in gate_scale_buffers:return
    copies=[encode_gate_scales(scale,*spec) for spec in [(768, 'bf16', 0)]]
    gate_scale_buffers[ptr]=[scale,copies,[ctypes.c_void_p(x.data_ptr()) for x in copies]]
    if len(gate_scale_buffers)==48:
        extra=sum(x.numel()*x.element_size() for original,items,_ in gate_scale_buffers.values() for x in items if x.data_ptr()!=original.data_ptr())
        print('Eight-row gate scale pack', ['bf16_t768_v1'], 'additional bytes',extra,flush=True)

def try_gate(x,w,ids,xscale,wscale,y,real):
    buffers=_registry.get(w.data_ptr())
    if buffers is None:return False
    _,data,mask=buffers
    pointers=[ctypes.c_void_p(t.data_ptr()) for t in (x,data,mask,ids,xscale,wscale,y)]
    ptr=ctypes.c_void_p(real.data_ptr()) if real is not None else None
    stream = ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)
    if ids.numel() == 32 and w.data_ptr() in shared_gate4_weights:
        err = measured_gate4(*pointers,ptr,None,32,stream)
    elif ids.numel() == 32:
        pointers[5]=gate_scale_buffers[w.data_ptr()][2][0]
        err = plain4_scale(*pointers,ptr,32,stream)
    elif ids.numel() == 64:
        index=0
        pointers[5]=gate_scale_buffers[w.data_ptr()][2][index]
        err=gate_scale_variants[index](*pointers,ptr,None,64,stream)
    else:
        err = valid_library.valid_launch(*pointers,ptr,ids.numel(),stream)
    if err:raise RuntimeError('vertical_gate',err)
    return True


narrow_library = ctypes.CDLL(str(directory/'narrow_prefill.so'))

prefill_scale_gate = ctypes.CDLL(str(directory/'prefill_channel_scale.so')).register_gate_launch
from .down_channel_layout import encode as encode_down_channel
down_channel_gate=ctypes.CDLL(str(directory/'down_channel_scale.so')).register_down_launch
down_channel_gate.argtypes=[ctypes.c_void_p]*5+[ctypes.c_int]+[ctypes.c_void_p]*4+[ctypes.c_int,ctypes.c_void_p]
down_channel_buffers={}
def bind_down_channel(weight,scale):
    if scale.numel()!=128*2048 or scale.dtype!=torch.float32:return
    table=encode_down_channel(scale,'bf16',1,2048)
    if table is not None:
        down_channel_buffers[weight.data_ptr()]=(table,ctypes.c_void_p(table.data_ptr()))
    if len(down_channel_buffers)==48:
        print('W2 scale table', 'bf16', 'bound layers',len(down_channel_buffers),flush=True)

register_gate = ctypes.CDLL(str(directory/'measured_register_gate.so')).register_gate_launch
register_gate.argtypes = [ctypes.c_void_p]*5+[ctypes.c_int]+[ctypes.c_void_p]*3+[ctypes.c_int,ctypes.c_void_p]


large_w2_launch=ctypes.CDLL(str(directory/'large_w2_scales.so')).register_down_launch

def project_prefill(x, w, place, count, prob, xs, ws, out, up):
    item = _registry.get(w.data_ptr())
    if item is None:
        return False
    _, data, mask = item
    m = place.shape[1]
    ptr = lambda t: ctypes.c_void_p(t.data_ptr())
    stream = ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)
    pipe = m >= (136 if up else 56)
    threshold = (8 if m >= 136 else 4) if up else 2
    if up and 48 <= m <= 112:
        err = prefill_scale_gate(*map(ptr,(x,data,mask,place,count)),m,ptr(xs),gate_scale_buffers[w.data_ptr()][2][0],ptr(out),5,stream)
        if err:raise RuntimeError('prefill gate channel scale',err)
        return True
    if up and 48 <= m <= 128:
        err = register_gate(*map(ptr,(x,data,mask,place,count)),m,
                            ptr(xs),ptr(ws),ptr(out),0,stream)
        if err:
            raise RuntimeError('register prefill gate', err)
        return True
    if not up and 48 <= m <= 112 and w.data_ptr() in down_channel_buffers:
        table_ptr=down_channel_buffers[w.data_ptr()][1]
        err=down_channel_gate(*map(ptr,(x,data,mask,place,count)),m,ptr(xs),table_ptr,ptr(prob),ptr(out),3,stream)
        if err: raise RuntimeError('prefill W2 channel scale',err)
        return True
    if not up and m in (120, 128, 136, 144, 152, 160, 168, 176, 184, 192, 200, 208, 216, 224, 232, 240, 248, 256, 272, 288):
        mode,bf=(3,True)
        if mode is not None and (not bf or w.data_ptr() in down_channel_buffers):
            scale=down_channel_buffers[w.data_ptr()][1] if bf else ptr(ws)
            err=large_w2_launch(*map(ptr,(x,data,mask,place,count)),m,ptr(xs),scale,ptr(prob),ptr(out),mode,stream)
            if err:raise RuntimeError('large W2 channel scale',err)
            return True
    err = narrow_library.narrow_launch(
        *map(ptr, (x, data, mask, place, count)), m, ptr(xs), ptr(ws),
        ptr(prob) if prob is not None else None, ptr(out), int(up), threshold,
        int(pipe), stream)
    if err:
        raise RuntimeError('pipeline_prefill', err)
    return True

def many_gate(x,w,place,count,sc,ws,y):
    return project_prefill(x,w,place,count,None,sc,ws,y,True)

"""Canonical dynamic FP8 representation for fixed customer weights in this runtime."""
# This file is appended to vertical_runtime.py in the isolated serving copy.

@triton.jit
def unpack_all(Data,Mask,W,K:tl.constexpr):
    group=tl.program_id(0); i=tl.arange(0,256)
    n=(group//(K//256))*8+i//32
    k=(group%(K//256))*256+(i%8//4)*16+(i//8%4)*4+i%4
    address=W+n.to(tl.int64)*K+k
    mask=tl.load(Mask+group*256+i)
    last=tl.full((256,),0,tl.uint8)
    for j in tl.static_range(7):
        offset=(group*7+j)*256+i
        if K==768 and j<6:
            offset=group*1792+(j//2)*512+(i//8)*16+(j%2)*8+i%8
        d=tl.load(Data+offset)
        bit=j if j<6 else 7
        last=last|(((d>>6)&1)<<bit).to(tl.uint8)
        tl.store(address+j*32,(d|64)^((((mask>>j)&1)<<6).to(tl.uint8)))
    tl.store(address+7*32,(last|64)^((((mask>>7)&1)<<6).to(tl.uint8)))


_canonical=set()
def canonical_weight(w):
    n=w.numel(); eighth=n//8
    a=Allocation()
    err=driver.allocate(ctypes.c_size_t(n),1,ctypes.byref(a))
    if err:raise RuntimeError('compressed W1 allocation',err)
    if not a.granted:
        driver.release(ctypes.byref(a))
        raise RuntimeError('CUDA memory compression unavailable')
    try:
        all_bytes=torch.as_tensor(Array(a.ptr,n),device=w.device)
        data,mask=all_bytes[:7*eighth],all_bytes[7*eighth:]
        encode[(eighth//256,)](w.view(torch.uint8),data,mask,w.shape[-1],num_warps=4)
        _registry[a.ptr]=(a,data,mask)
        _canonical.add(a.ptr)
        return all_bytes.view(w.dtype).view(w.shape)
    except BaseException:
        driver.release(ctypes.byref(a))
        raise


def dense_if_needed(w):
    if w.data_ptr() not in _canonical:return w
    a,data,mask=_registry[w.data_ptr()]
    out=torch.empty_like(w)
    unpack_all[(mask.numel()//256,)](data,mask,out.view(torch.uint8),w.shape[-1],num_warps=4)
    return out


down_library=ctypes.CDLL(str(directory/'vertical_down.so'))
def try_down(x,w,ids,prob,ws,y):
    item=_registry.get(w.data_ptr())
    if item is None:return False
    _,data,mask=item
    ptr=lambda t:ctypes.c_void_p(t.data_ptr())
    err=down_library.down_launch(*map(ptr,(x,data,mask,ids,prob)),None,ptr(ws),ptr(y),
                          ids.numel(),8,1,1,1,ctypes.c_void_p(torch.cuda.current_stream().cuda_stream))
    if err:raise RuntimeError('down_vertical',err)
    return True


def many_down(q,w,place,count,prob,qs,ws,y,m):
    return project_prefill(q,w,place,count,prob,qs,ws,y,False)


warp_sum_library = ctypes.CDLL(str(directory/'warp_sum.so'))
decode8_grid_weights = set()
decode8_regular_w2 = ctypes.CDLL(str(directory / "decode_w2_channel_other.so")).down8_launch
decode8_special_w2 = ctypes.CDLL(str(directory / "decode_w2_channel_seven.so")).down8_launch


def decode_activation_buffer(x, w, out, first, second):
    if w.data_ptr() not in _registry or not out.is_contiguous() or not x.is_contiguous():
        return None
    def disjoint(a,b):
        return (a.data_ptr()+a.numel()*a.element_size()<=b.data_ptr() or
                b.data_ptr()+b.numel()*b.element_size()<=a.data_ptr())
    for buf in (first,second):
        if buf.is_contiguous() and disjoint(buf,out) and disjoint(buf,x):
            return buf
    return None

four_w2=ctypes.CDLL(str(directory/"four_w2_lane_cached_r96.so")).down8_launch

def finish_decode(x, w, ids, probabilities, ws, out, real):
    entry = _registry.get(w.data_ptr())
    if entry is None or not out.is_contiguous():
        return False
    _, data, mask = entry
    m = ids.shape[0]
    ptr = lambda t: ctypes.c_void_p(t.data_ptr())
    stream = ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)
    if m == 8:
        launch = decode8_special_w2 if w.data_ptr() in decode8_grid_weights else decode8_regular_w2
        err = launch(*map(ptr,(x,data,mask,ids,probabilities,ws,out)),
                           ptr(real) if real is not None else None,None,stream)
        if err: raise RuntimeError('decode8 down',err)
        return True
    if m == 4:
        err = four_w2(*map(ptr,(x,data,mask,ids,probabilities,ws,out)),
                           ptr(real) if real is not None else None,None,stream)
        if err: raise RuntimeError('decode4 down',err)
        return True
    err = warp_sum_library.warp_sum_launch(
        *map(ptr, (x, data, mask, ids, probabilities, ws, out)),
        ptr(real) if m>2 and real is not None else None, m,
        2 if m==8 else 1, 1, int(m!=4), stream)
    if err:
        raise RuntimeError('warp down and sum', err)
    return True
