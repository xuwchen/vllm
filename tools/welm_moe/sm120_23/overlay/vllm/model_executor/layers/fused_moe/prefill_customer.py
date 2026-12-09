"""Experimental real-token expert assignment and weight-stationary FP8 prefill."""
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit
def assign(Ids, Real, List, Count, ROWS:tl.constexpr, R:tl.constexpr):
    e=tl.program_id(0)
    i=tl.arange(0,R)
    hit=tl.load(Ids+i,(i<ROWS*8)&(i<tl.load(Real)*8),-1)==e
    end=tl.cumsum(hit.to(tl.int32),0)
    tl.store(List+e*ROWS+end-1,i,hit)
    tl.store(Count+e,tl.sum(hit.to(tl.int32),0))


@triton.jit
def _block(X,W,Desc,P,XS,WS,Out, List, cnt, mstart, e, tile,
           K:tl.constexpr,N:tl.constexpr,UP:tl.constexpr,BM:tl.constexpr,
           BN:tl.constexpr,BK:tl.constexpr,TMA:tl.constexpr):
    m=mstart+tl.arange(0,BM)
    r=tl.load(List+m,m<cnt,0)
    row=r//8 if UP else r
    n=tile*BN+tl.arange(0,BN)
    k=tl.arange(0,BK)
    cols:tl.constexpr=N*2 if UP else N
    acc=tl.full((BM,BN),0.,tl.float32)
    if UP:
        plus=tl.full((BM,BN),0.,tl.float32)
    for start in range(0,K,BK):
        a=tl.load(X+row[:,None]*K+start+k[None,:],m[:,None]<cnt,0.0)
        if TMA:
            b=tl.trans(Desc.load([e*cols+tile*BN,start]))
        else:
            b=tl.load(W+(e*cols+n[None,:])*K+start+k[:,None])
        acc=tl.dot(a,b,acc=acc)
        if UP:
            if TMA:
                u=tl.trans(Desc.load([e*cols+N+tile*BN,start]))
            else:
                u=tl.load(W+(e*cols+N+n[None,:])*K+start+k[:,None])
            plus=tl.dot(a,u,acc=plus)
    xscale=tl.load(XS+row)
    scaled=acc*xscale[:,None]*tl.load(WS+e*cols+n)[None,:]
    if UP:
        g=scaled.to(tl.bfloat16).to(tl.float32)
        u=(plus*xscale[:,None]*tl.load(WS+e*cols+N+n)[None,:]).to(tl.bfloat16).to(tl.float32)
        y=tl.div_rn(g,1.+libdevice.exp(-g)).to(tl.bfloat16).to(tl.float32)*u
    else:
        y=scaled*tl.load(P+r)[:,None]
    tl.store(Out+r[:,None]*N+n[None,:],y,m[:,None]<cnt)


@triton.jit
def grouped(X,W,Desc,P,XS,WS,Out,List,Count,M:tl.constexpr,K:tl.constexpr,
            N:tl.constexpr,UP:tl.constexpr,BN:tl.constexpr,BK:tl.constexpr,
            LARGE:tl.constexpr,TMA:tl.constexpr):
    tile,e=tl.program_id(0),tl.program_id(1)
    cnt=tl.load(Count+e)
    if cnt==0:return
    base=List+e*M
    if cnt<=16:
        _block(X,W,Desc,P,XS,WS,Out,base,cnt,0,e,tile,K,N,UP,16,BN,BK,TMA)
    else:
        for off in range(0,cnt,LARGE):
            _block(X,W,Desc,P,XS,WS,Out,base,cnt,off,e,tile,K,N,UP,LARGE,BN,BK,TMA)


@triton.jit
def quant(X,Q,S,N:tl.constexpr):
    r=tl.program_id(0)
    i=tl.arange(0,1024)
    x=tl.load(X+r*N+i,i<N,0.).to(tl.float32)
    scale=tl.maximum(tl.div_rn(tl.max(tl.abs(x),0),448.),1./(448.*512.))
    tl.store(S+r,scale)
    tl.store(Q+r*N+i,tl.minimum(448.,tl.maximum(-448.,tl.div_rn(x,scale))).to(tl.float8e4nv),i<N)


@triton.jit
def sum_prefill(X,Y,Real,B:tl.constexpr):
    col=tl.program_id(0)*B+tl.arange(0,B)
    row=tl.program_id(1)
    r=row*8+tl.arange(0,8)
    vals=tl.load(X+r[:,None]*2048+col[None,:],row<tl.load(Real),0.0).to(tl.float32)
    tl.store(Y+row*2048+col,tl.sum(vals,0))


def apply_grouped(output,x,w1,w2,prob,ids,sc,s1,s2,scratch13,scratch2,limits):
    import torch
    from vllm.model_executor.layers.fused_moe.utils import _resize_cache
    m=x.shape[0]
    bn,large,nw=(32,32,4) if m<=64 else ((64,64,8) if m<=192 else (64,32,4))
    place=torch.empty(128,m,dtype=torch.int32,device=x.device)
    count=torch.empty(128,dtype=torch.int32,device=x.device)
    mix=_resize_cache(scratch13,(m*8,768))
    weighted=_resize_cache(scratch2,(m,8,2048))
    q=torch.empty_like(mix,dtype=torch.float8_e4m3fn)
    qs=torch.empty(m*8,1,dtype=torch.float32,device=x.device)
    assign[(128,)](ids,limits,place,count,m,triton.next_power_of_2(m*8),num_warps=4)
    from .experts.vertical_runtime import many_gate
    if not many_gate(x,w1,place,count,sc,s1,mix):
        grouped[(768//bn,128)](x,w1,None,prob,sc,s1,mix,place,count,m,2048,768,True,bn,128,large,False,
                                num_warps=nw)
    from .prefill_pointwise import quantize, reduce_experts
    quantize(mix,q,qs)
    from .experts.vertical_runtime import many_down
    if not many_down(q,w2,place,count,prob,qs,s2,weighted,m):
        grouped[(2048//bn,128)](q,w2,None,prob,qs,s2,weighted,place,count,m,768,2048,False,bn,128,large,False,
                                 num_warps=nw)
    reduce_experts(weighted,output,limits)
