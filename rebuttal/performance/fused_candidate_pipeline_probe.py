"""Candidate distance, Riesz and normalized-max fusion with BF16 round barriers."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from .fused_distance_score_probe import _max_finish


@triton.jit
def _candidate_pipeline(dot, qnorm, knorm, baseline, contribution, maxima,
                        dhead: tl.constexpr, drow: tl.constexpr,
                        qhead: tl.constexpr, qrow: tl.constexpr,
                        khead: tl.constexpr, kcolumn: tl.constexpr,
                        bhead: tl.constexpr, ohead: tl.constexpr, orow: tl.constexpr,
                        rows: tl.constexpr, columns: tl.constexpr,
                        scale_sq: tl.constexpr, epsilon: tl.constexpr,
                        tiles: tl.constexpr, tiled: tl.constexpr, block: tl.constexpr):
    row_id = tl.program_id(0)
    head = row_id // rows
    row = row_id % rows
    tile = tl.program_id(1)
    column = tile * block + tl.arange(0, block)
    mask = column < columns
    q = tl.load(qnorm + head * qhead + row * qrow).to(tl.float32)
    k = tl.load(knorm + head * khead + column * kcolumn, mask, other=0).to(tl.float32)
    d = tl.load(dot + head*dhead + row*drow + column, mask, other=0).to(tl.float32)
    norm_sum = (q + k).to(tl.bfloat16).to(tl.float32)
    scaled_dot = (2.0 * d).to(tl.bfloat16).to(tl.float32)
    distance = (norm_sum - scaled_dot).to(tl.bfloat16).to(tl.float32)
    distance = tl.where(distance < 0.0, 0.0, distance)
    normalized = tl.div_rn(distance, scale_sq)
    base = normalized + epsilon
    value = tl.div_rn(1.0, base * base)
    tl.store(contribution + head * ohead + row * orow + column, value, mask)
    reference = tl.load(baseline + head * bhead + column, mask, other=1)
    score = tl.div_rn(value, reference)
    maximum = tl.max(tl.where(mask, score, -float('inf')), 0)
    if tiled:
        tl.store(maxima + row_id * tiles + tile, maximum)
    else:
        tl.store(maxima + row_id, maximum)


def fused_candidate_pipeline(dot, query_norm, key_norm, baseline, output, *,
                             density_scale=8.0, epsilon=1.0, power=2.0,
                             method='tiled', block=1024, num_warps=4, allow_strided_dot=False):
    if power != 2.0:
        raise ValueError('The selected pipeline specializes p=2')
    if dot.dtype != torch.bfloat16 or not dot.is_cuda or dot.stride(2)!=1:
        raise ValueError('A contiguous BF16 CUDA dot-product tensor is required')
    if not dot.is_contiguous() and not allow_strided_dot:
        raise ValueError('A strided dot-product tensor must be explicitly enabled')
    if query_norm.dtype != dot.dtype or key_norm.dtype != dot.dtype:
        raise TypeError('Norms must preserve the selected BF16 rounding')
    heads, rows, columns = dot.shape
    if output.shape != dot.shape or output.dtype != torch.float32 or baseline.dtype != torch.float32:
        raise ValueError('The contribution cache and baseline must remain FP32')
    if query_norm.shape != (heads, rows, 1) or key_norm.shape != (heads, 1, columns) or baseline.shape != (heads, columns):
        raise ValueError('Mismatched norm or baseline shape')
    if output.stride(2) != 1 or baseline.stride(1) != 1:
        raise ValueError('Columns must be contiguous')
    scores = torch.empty((heads, rows), device=dot.device, dtype=torch.float32)
    if not rows:
        return output, scores
    if not columns:
        raise ValueError('Candidate pipeline requires nonempty history')
    tiled = method == 'tiled'
    if method not in ('row', 'tiled'):
        raise ValueError(method)
    actual_block = block if tiled else triton.next_power_of_2(columns)
    tiles = triton.cdiv(columns, actual_block)
    maxima = torch.empty((heads * rows, tiles), device=dot.device, dtype=torch.float32) if tiled else scores
    _candidate_pipeline[(heads * rows, tiles)](
        dot, query_norm, key_norm, baseline, output, maxima,
        dhead=dot.stride(0), drow=dot.stride(1),
        qhead=query_norm.stride(0), qrow=query_norm.stride(1),
        khead=key_norm.stride(0), kcolumn=key_norm.stride(2),
        bhead=baseline.stride(0), ohead=output.stride(0), orow=output.stride(1),
        rows=rows, columns=columns, scale_sq=float(density_scale) ** 2,
        epsilon=float(epsilon), tiles=tiles, tiled=tiled, block=actual_block,
        num_warps=num_warps, enable_fp_fusion=False,
    )
    if tiled:
        _max_finish[(heads * rows,)](maxima, scores, tiles=tiles,
                                     block=triton.next_power_of_2(tiles), num_warps=4)
    return output, scores
