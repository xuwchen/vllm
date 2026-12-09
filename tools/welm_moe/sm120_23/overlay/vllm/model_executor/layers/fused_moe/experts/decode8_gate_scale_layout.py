"""Prepare per-channel W13 scales once, preserving the customer checkpoint's BF16 values."""
import torch

def encode(scales, tile, storage, group):
    assert scales.numel()==128*1536 and scales.dtype==torch.float32
    if tile==768 and storage=='fp32':
        return scales
    s=scales.reshape(128,2,768//tile,tile).transpose(1,2).contiguous().reshape(-1)
    if storage=='fp32':
        return s
    bf=s.to(torch.bfloat16)
    assert torch.equal(bf.float().view(torch.int32),s.view(torch.int32))
    if storage=='bf16':
        return bf
    assert storage=='delta' and tile==2 and group%4==0
    bits=bf.view(torch.int16).int().reshape(-1,group)&65535
    base=bits.amin(1)
    residual=bits-base[:,None]
    overflow=residual.amax(1)>255
    original=bits[overflow].to(torch.int16).contiguous()
    rank=overflow.int().cumsum(0,dtype=torch.int32)-1
    descriptor=torch.where(overflow,rank|(-2147483648),base)
    # Validate the entire encoded table before exposing it to a CUDA graph.
    codes=residual.to(torch.uint8)
    decoded=codes.int()+base[:,None]
    decoded[overflow]=original.int()&65535
    assert torch.equal(decoded,bits)
    return torch.cat([codes.reshape(-1),descriptor.view(torch.uint8),original.view(torch.uint8).reshape(-1)])
