"""FP8 down projection with a CTA producing all eight routes of an output tile."""
import triton
import triton.language as tl


@triton.jit
def down_sum(X, W, Prob, Id, WS, Y, BK:tl.constexpr, BN:tl.constexpr):
    row, block = tl.program_id(1), tl.program_id(0)
    slot = tl.arange(0, 8)
    route = row * 8 + slot
    col = block * BN + tl.arange(0, BN)
    lane = tl.arange(0, 16)
    kk = tl.arange(0, BK)
    idx = tl.arange(0, 1024)
    values = tl.load(X + route[:,None] * 768 + idx[None,:], idx[None,:] < 768, 0).to(tl.float32)
    scale = tl.maximum(tl.div_rn(tl.max(tl.abs(values),1),448.), 1./(448.*512.))
    expert = tl.load(Id+route).to(tl.int64)
    acc = tl.full((8,16,BN),0.,tl.float32)
    for start in range(0,768,BK):
        inner = kk + start
        x = tl.load(X + route[:,None]*768 + inner[None,:]).to(tl.float32)
        q = tl.minimum(448.,tl.maximum(-448.,tl.div_rn(x,scale[:,None]))).to(tl.float8e4nv)
        a = tl.where(lane[None,:,None]==0, q[:,None,:],0.).to(tl.float8e4nv)
        w = tl.load(W+expert[:,None,None]*2048*768+col[None,None,:]*768+inner[None,:,None])
        acc = tl.dot(a,w,acc=acc)
    dot = tl.sum(acc,1)  # only lane zero has a nonzero activation
    ws = tl.load(WS + expert[:,None]*2048 + col[None,:])
    prob = tl.load(Prob+route)
    weighted = (dot * scale[:,None] * ws * prob[:,None]).to(tl.bfloat16).to(tl.float32)
    tl.store(Y + row*2048 + col, tl.sum(weighted,0).to(tl.bfloat16))


@triton.jit
def sum_only(X, Y, BN:tl.constexpr):
    m, block = tl.program_id(1), tl.program_id(0)
    col = block * BN + tl.arange(0, BN)
    route = m*8 + tl.arange(0,8)
    vals = tl.load(X+route[:,None]*2048+col[None,:]).to(tl.float32)
    tl.store(Y+m*2048+col,tl.sum(vals,0))
