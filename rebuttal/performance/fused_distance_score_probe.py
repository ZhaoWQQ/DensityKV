"""BF16-rounded distance fusion and exact FP32 normalized-max prototypes."""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _distance_kernel(dot, qnorm, knorm, output,
                     qhead: tl.constexpr, qrow: tl.constexpr,
                     khead: tl.constexpr, kcolumn: tl.constexpr,
                     rows: tl.constexpr, columns: tl.constexpr, block: tl.constexpr):
    column = tl.program_id(0) * block + tl.arange(0, block)
    row = tl.program_id(1)
    head = tl.program_id(2)
    mask = column < columns
    q = tl.load(qnorm + head * qhead + row * qrow).to(tl.float32)
    k = tl.load(knorm + head * khead + column * kcolumn, mask, other=0).to(tl.float32)
    d = tl.load(dot + (head * rows + row) * columns + column, mask, other=0).to(tl.float32)
    # Preserve all three eager BF16 storage-rounding boundaries.
    norm_sum = (q + k).to(tl.bfloat16).to(tl.float32)
    scaled_dot = (2.0 * d).to(tl.bfloat16).to(tl.float32)
    distance = (norm_sum - scaled_dot).to(tl.bfloat16).to(tl.float32)
    distance = tl.where(distance < 0.0, 0.0, distance)
    tl.store(output + (head * rows + row) * columns + column, distance.to(tl.bfloat16), mask)


def fused_distance_post(dot, query_norm, key_norm, *, block=1024, num_warps=4):
    if dot.dtype != torch.bfloat16 or query_norm.dtype != dot.dtype or key_norm.dtype != dot.dtype:
        raise TypeError('Dot products and rounded norms must all be BF16')
    if not dot.is_cuda or not dot.is_contiguous():
        raise ValueError('A contiguous CUDA dot-product tensor is required')
    heads, rows, columns = dot.shape
    if query_norm.shape != (heads, rows, 1) or key_norm.shape != (heads, 1, columns):
        raise ValueError('Norm shapes do not match the dot products')
    output = torch.empty_like(dot)
    if rows and columns:
        _distance_kernel[(triton.cdiv(columns, block), rows, heads)](
            dot, query_norm, key_norm, output,
            qhead=query_norm.stride(0), qrow=query_norm.stride(1),
            khead=key_norm.stride(0), kcolumn=key_norm.stride(2),
            rows=rows, columns=columns, block=block, num_warps=num_warps,
            enable_fp_fusion=False,
        )
    return output


def fused_squared_l2_bf16(query_gnd, key_gmd, *, query_norm=None, key_norm=None,
                         block=1024, num_warps=4):
    dot = torch.bmm(query_gnd, key_gmd.transpose(1, 2))
    if query_norm is None:
        query_norm = query_gnd.float().square().sum(dim=-1, keepdim=True)
    if key_norm is None:
        key_norm = key_gmd.float().square().sum(dim=-1).unsqueeze(1)
    return fused_distance_post(dot, query_norm.to(torch.bfloat16), key_norm.to(torch.bfloat16),
                               block=block, num_warps=num_warps)


@triton.jit
def _normalized_max_kernel(contribution, baseline, output,
                           chead: tl.constexpr, crow: tl.constexpr, bhead: tl.constexpr,
                           rows: tl.constexpr, columns: tl.constexpr, block: tl.constexpr):
    row_id = tl.program_id(0)
    head = row_id // rows
    row = row_id % rows
    column = tl.arange(0, block)
    mask = column < columns
    value = tl.load(contribution + head * chead + row * crow + column, mask, other=0)
    reference = tl.load(baseline + head * bhead + column, mask, other=1)
    normalized = tl.div_rn(value, reference)
    maximum = tl.max(tl.where(mask, normalized, -float('inf')), 0)
    tl.store(output + row_id, maximum)


@triton.jit
def _normalized_max_partial(contribution, baseline, partial,
                            chead: tl.constexpr, crow: tl.constexpr, bhead: tl.constexpr,
                            rows: tl.constexpr, columns: tl.constexpr,
                            tiles: tl.constexpr, block: tl.constexpr):
    row_id = tl.program_id(0)
    tile = tl.program_id(1)
    head = row_id // rows
    row = row_id % rows
    column = tile * block + tl.arange(0, block)
    mask = column < columns
    value = tl.load(contribution + head * chead + row * crow + column, mask, other=0)
    reference = tl.load(baseline + head * bhead + column, mask, other=1)
    normalized = tl.div_rn(value, reference)
    maximum = tl.max(tl.where(mask, normalized, -float('inf')), 0)
    tl.store(partial + row_id * tiles + tile, maximum)


@triton.jit
def _max_finish(partial, output, tiles: tl.constexpr, block: tl.constexpr):
    row = tl.program_id(0)
    column = tl.arange(0, block)
    value = tl.load(partial + row * tiles + column, column < tiles, other=-float('inf'))
    tl.store(output + row, tl.max(value, 0))


def fused_normalized_max(contribution, baseline, *, method='tiled', block=1024, num_warps=4):
    if contribution.dtype != torch.float32 or baseline.dtype != torch.float32:
        raise TypeError('Contribution and frozen baseline must remain FP32')
    heads, rows, columns = contribution.shape
    if baseline.shape != (heads, columns) or contribution.stride(2) != 1 or baseline.stride(1) != 1:
        raise ValueError('Unexpected contribution/baseline shape or strides')
    output = torch.empty((heads, rows), device=contribution.device, dtype=torch.float32)
    if not rows:
        return output
    if not columns:
        raise ValueError('Normalized max requires a nonempty bank')
    parameters = dict(chead=contribution.stride(0), crow=contribution.stride(1), bhead=baseline.stride(0),
                      rows=rows, columns=columns, enable_fp_fusion=False)
    if method == 'row':
        _normalized_max_kernel[(heads * rows,)](contribution, baseline, output,
                                               block=triton.next_power_of_2(columns),
                                               num_warps=num_warps, **parameters)
    elif method == 'tiled':
        tiles = triton.cdiv(columns, block)
        partial = torch.empty((heads * rows, tiles), device=contribution.device, dtype=torch.float32)
        _normalized_max_partial[(heads * rows, tiles)](contribution, baseline, partial,
                                                      tiles=tiles, block=block,
                                                      num_warps=num_warps, **parameters)
        _max_finish[(heads * rows,)](partial, output, tiles=tiles,
                                     block=triton.next_power_of_2(tiles), num_warps=4)
    else:
        raise ValueError(method)
    return output
