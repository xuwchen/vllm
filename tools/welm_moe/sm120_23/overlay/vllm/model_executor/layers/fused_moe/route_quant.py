import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit
def pack_route(X, Logit, Q, Scale, Id, Prob, SPLIT:tl.constexpr, EXACT:tl.constexpr=False):
    row = tl.program_id(0)
    which = tl.program_id(1)
    if not SPLIT or which == 0:
        k = tl.arange(0,2048)
        x = tl.load(X + row*2048+k).to(tl.float32)
        scale = tl.maximum(tl.div_rn(tl.max(tl.abs(x),0),448.),1./(448.*512.))
        q = tl.minimum(448., tl.maximum(-448., tl.div_rn(x,scale))).to(tl.float8e4nv)
        tl.store(Q+row*2048+k,q)
        tl.store(Scale+row,scale)
    if not SPLIT or which == 1:
        e = tl.arange(0,128)
        idx = tl.arange(0,8)
        l = tl.load(Logit+128*row+e).to(tl.float32)
        v = libdevice.exp(l-tl.max(l,0))
        if EXACT:
            lane = tl.arange(0,16)
            subtotal = tl.full((16,),0.,tl.float32)
            for part in tl.static_range(8):
                subtotal += tl.gather(v,lane*8+part,0)
            for j in tl.static_range(4):
                subtotal += tl.gather(subtotal,lane ^ (8 >> j),0)
            total = tl.sum(tl.where(lane==0,subtotal,0.),0)
            soft = v * tl.div_rn(1.,total)
        else:
            soft = tl.div_rn(v,tl.sum(v,0))
        soft = tl.where((soft>=0.) & (soft<=1.),soft,0.)
        # Sort softmax scores with matching lower-index tie breaking.
        key = (soft.to(tl.uint32,bitcast=True).to(tl.uint64)<<32) | (127-e).to(tl.uint64)
        ranked = tl.sort(key,descending=True)
        top = tl.gather(ranked,idx,0)
        ids=127-(top & 127).to(tl.int32)
        p=(top>>32).to(tl.uint32).to(tl.float32,bitcast=True)
        if EXACT:
            denom=0.
            for j in tl.static_range(8):
                denom += tl.sum(tl.where(idx==j,p,0.),0)
        else:
            denom=tl.sum(p,0)
        tl.store(Id+row*8+idx,ids)
        tl.store(Prob+row*8+idx,tl.div_rn(p,tl.where(denom>0.,denom,1.)))
