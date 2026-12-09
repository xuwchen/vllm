"""Lay out lossless W2 channel scales for the 48–112-row SM120 prefill path."""
import torch

# name, storage, expert interleave, channel tile, load position, paired store
variants = [
    ("clone", "fp32", 1, 2048, "native", False),
    ("fp32_pair_late", "fp32", 1, 2048, "late", False),
    ("fp32_pair_early", "fp32", 1, 2048, "early", False),
    ("bf16_scalar", "bf16", 1, 2048, "native", False),
    ("bf16_pair_late", "bf16", 1, 2048, "late", False),
    ("bf16_pair_early", "bf16", 1, 2048, "early", False),
    ("bf16_block", "bf16", 1, 2048, "block", False),
    ("bf16_block_store2", "bf16", 1, 2048, "block", True),
    ("bf16_group16_tile32_early", "bf16", 16, 32, "early", False),
    ("bf16_group16_tile32_block", "bf16", 16, 32, "block", False),
    ("bf16_group16_tile8_block", "bf16", 16, 8, "block", False),
    ("bf16_group16_tile128_block", "bf16", 16, 128, "block", False),
    ("bf16_group8_tile32_block", "bf16", 8, 32, "block", False),
    ("fp32_block", "fp32", 1, 2048, "block", False),
    ("tenbit_block", "tenbit", 1, 2048, "block", False),
    ("tenbit_group16_tile32_block", "tenbit", 16, 32, "block", False),
    ("tenbit_group16_tile32_early", "tenbit", 16, 32, "early", False),
    ("tenbit_early", "tenbit", 1, 2048, "early", False),
]
BASE_BITS = 0x3800

def encode(scales, storage, group, tile):
    assert scales.numel() == 128*2048 and scales.dtype == torch.float32
    if storage == "fp32":
        assert group == 1
        return scales
    original = scales.reshape(128,2048)
    bf = original.bfloat16()
    if not torch.equal(bf.float().view(torch.int32),original.view(torch.int32)):
        return None
    packed = bf.reshape(128//group,group,2048//tile,tile).transpose(1,2).contiguous().reshape(-1)
    if storage == "bf16":
        return packed
    assert storage == "tenbit"
    values = packed.view(torch.int16).int() - BASE_BITS
    if int(values.min()) < 0 or int(values.max()) > 1023:
        return None
    eight = values.to(torch.uint8)
    shifts = torch.arange(4,device=scales.device,dtype=torch.int32)*2
    high = (((values.reshape(-1,4)>>8)<<shifts).sum(1)).to(torch.uint8)
    reconstructed = eight.int().view(-1,4) | (((high.int()[:,None] >> shifts) & 3)<<8)
    assert torch.equal(reconstructed.reshape(-1),values)
    return torch.cat((eight,high))
