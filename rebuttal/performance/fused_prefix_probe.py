"""Exact outer-dimension FP32 scan with fused gather and violation counts."""

import torch
import triton as tr
import triton.language as tl


@tr.jit
def _prefix(Cache, Order, Carry, Density, Baseline, Cumulative, Partial,
            M: tl.constexpr, N: tl.constexpr, START: tl.constexpr, ROWS: tl.constexpr,
            ORDER_STRIDE: tl.constexpr, D_STRIDE: tl.constexpr, B_STRIDE: tl.constexpr,
            LIMIT: tl.constexpr, TILES: tl.constexpr, BLOCK: tl.constexpr):
    group, tile = tl.program_id(0), tl.program_id(1)
    col = tile * BLOCK + tl.arange(0, BLOCK)
    valid = col < M
    carry = tl.load(Carry+group*M+col, valid, 0)
    density = tl.load(Density+group*D_STRIDE+col, valid, 0)
    baseline = tl.load(Baseline+group*B_STRIDE+col, valid, 1)
    acc = tl.full((BLOCK,), 0, tl.float32)
    # PyTorch's scan_outer_dim also accumulates sequentially from zero per tile.
    for row in range(ROWS):
        index = tl.load(Order+group*ORDER_STRIDE+START+row).to(tl.int32)
        value = tl.load(Cache+group*N*M+index*M+col, valid, 0)
        acc = acc + value
        total = acc + carry
        ratio = tl.div_rn(density+total, baseline)
        violations = tl.sum(((ratio >= LIMIT) & valid).to(tl.int32), 0)
        tl.store(Partial+(group*ROWS+row)*TILES+tile, violations)
        tl.store(Cumulative+(group*ROWS+row)*M+col, total, valid)


def fused_prefix(cache, order, start, end, carry, density, baseline, limit, *, block=256, num_warps=4):
    groups, candidates, count = cache.shape
    rows = end-start
    tiles = tr.cdiv(count, block)
    cumulative = torch.empty((groups, rows, count), device=cache.device, dtype=torch.float32)
    partial = torch.empty((groups, rows, tiles), device=cache.device, dtype=torch.int32)
    _prefix[(groups, tiles)](cache, order, carry, density, baseline, cumulative, partial,
                            count, candidates, start, rows, order.stride(0), density.stride(0),
                            baseline.stride(0), limit, tiles, block,
                            num_warps=num_warps, enable_fp_fusion=False)
    return cumulative, partial.sum(-1, dtype=torch.int32)


@tr.jit
def _carry_sums(Cache, Order, Sums, M: tl.constexpr, N: tl.constexpr,
                START: tl.constexpr, CHUNKS: tl.constexpr, ROWS: tl.constexpr,
                ORDER_STRIDE: tl.constexpr, BLOCK: tl.constexpr):
    group, chunk, tile = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    col = tile*BLOCK+tl.arange(0,BLOCK)
    acc = tl.full((BLOCK,),0,tl.float32)
    for row in range(ROWS):
        index = tl.load(Order+group*ORDER_STRIDE+START+chunk*ROWS+row).to(tl.int32)
        acc = acc+tl.load(Cache+group*N*M+index*M+col,col<M,0)
    tl.store(Sums+(group*CHUNKS+chunk)*M+col,acc,col<M)


@tr.jit
def _carry_combine(Sums, Carry, Output, M: tl.constexpr, CHUNKS: tl.constexpr, BLOCK: tl.constexpr):
    group,tile = tl.program_id(0),tl.program_id(1)
    col = tile*BLOCK+tl.arange(0,BLOCK)
    acc = tl.load(Carry+group*M+col,col<M,0)
    for chunk in range(CHUNKS):
        value = tl.load(Sums+(group*CHUNKS+chunk)*M+col,col<M,0)
        acc = value+acc
    tl.store(Output+group*M+col,acc,col<M)


def skip_infeasible_free_prefix(cache, order, start, end, carry, rows):
    groups,n,m = cache.shape
    if (end-start)%rows:
        raise ValueError('Carry-only skip must end on an original prefix tile boundary')
    chunks = (end-start)//rows
    sums = torch.empty((groups,chunks,m),device=cache.device,dtype=torch.float32)
    output = torch.empty_like(carry)
    _carry_sums[(groups,chunks,tr.cdiv(m,128))](cache,order,sums,m,n,start,chunks,rows,order.stride(0),128,
                                              num_warps=4,enable_fp_fusion=False)
    _carry_combine[(groups,tr.cdiv(m,256))](sums,carry,output,m,chunks,256,
                                          num_warps=4,enable_fp_fusion=False)
    return output
