"""Project all decode tokens routed to the same expert in one 16-row MMA."""
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit
def shared_projection(X, W, Ids, Prob, XS, WS, Y, Real, M:tl.constexpr,
                      K:tl.constexpr, N:tl.constexpr, UP:tl.constexpr,
                      BN:tl.constexpr, BK:tl.constexpr, ROUTE_FIRST:tl.constexpr):
    owner = tl.program_id(0) if ROUTE_FIRST else tl.program_id(1)
    block = tl.program_id(1) if ROUTE_FIRST else tl.program_id(0)
    count = M if Real is None else tl.load(Real)
    if owner >= count*8:
        return
    expert = tl.load(Ids+owner)
    lane = tl.arange(0,16)
    rank = tl.arange(0,8)
    route = lane[:,None]*8+rank[None,:]
    experts = tl.load(Ids+route, lane[:,None]<count, -1)
    position = tl.min(tl.where(experts==expert,route,32767),1)
    if owner != tl.min(position,0):
        return
    hit = position<32767
    idx = tl.where(hit,position,0)
    src = lane if UP else idx
    col = block*BN+tl.arange(0,BN)
    k = tl.arange(0,BK)
    channels:tl.constexpr=2*N if UP else N
    wrow = expert.to(tl.int64)*channels+col
    if not UP and XS is None:
        qk = tl.arange(0,1024)
        values = tl.load(X+src[:,None]*K+qk[None,:],hit[:,None]&(qk[None,:]<K),0.).to(tl.float32)
        scale = tl.maximum(tl.div_rn(tl.max(tl.abs(values),1),448.),1./(448.*512.))
    else:
        scale = tl.load(XS+src,hit,0.)
    a = tl.full((16,BN),0.,tl.float32)
    if UP:
        b = tl.full((16,BN),0.,tl.float32)
    for off in range(0,K,BK):
        data = tl.load(X+src[:,None]*K+off+k[None,:],hit[:,None],0.)
        if not UP and XS is None:
            data=tl.minimum(448.,tl.maximum(-448.,tl.div_rn(data.to(tl.float32),scale[:,None]))).to(tl.float8e4nv)
        ptr = W+wrow[None,:]*K+off+k[:,None]
        a = tl.dot(data,tl.load(ptr),acc=a)
        if UP:
            b = tl.dot(data,tl.load(ptr+N*K),acc=b)
    out = a*scale[:,None]*tl.load(WS+wrow)[None,:]
    if UP:
        gate = out.to(tl.bfloat16).to(tl.float32)
        up = (b*scale[:,None]*tl.load(WS+wrow+N)[None,:]).to(tl.bfloat16).to(tl.float32)
        out = tl.div_rn(gate,1.+libdevice.exp(-gate)).to(tl.bfloat16).to(tl.float32)*up
    else:
        out = out*tl.load(Prob+idx)[:,None]
    tl.store(Y+idx[:,None]*N+col[None,:],out,hit[:,None])


def project(x,w,ids,prob,xs,ws,out,real,up,bn,bk,order):
    _,n,k=w.shape
    n=n//2 if up else n
    grid=(ids.numel(),n//bn) if order else (n//bn,ids.numel())
    shared_projection[grid](x,w,ids,prob,xs,ws,out,real,ids.shape[0],k,n,up,bn,bk,order,
                            num_warps=4,num_stages=4 if up else 3,enable_fp_fusion=False)
