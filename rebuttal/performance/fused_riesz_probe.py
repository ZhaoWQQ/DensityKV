"""One-pass Soft-Riesz p=2 transform for the isolated BF16-distance probe."""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _riesz_p2_kernel(
    distances, output,
    input_head_stride: tl.constexpr, output_head_stride: tl.constexpr,
    elements_per_head: tl.constexpr, scale_sq: tl.constexpr,
    epsilon: tl.constexpr, block: tl.constexpr,
):
    head = tl.program_id(1)
    offsets = tl.program_id(0) * block + tl.arange(0, block)
    mask = offsets < elements_per_head
    distance = tl.load(distances + head * input_head_stride + offsets, mask=mask, other=0).to(tl.float32)
    normalized = tl.div_rn(distance, scale_sq)
    base = normalized + epsilon
    squared = base * base
    contribution = tl.div_rn(1.0, squared)
    tl.store(output + head * output_head_stride + offsets, contribution, mask=mask)


def fused_riesz_out(distances, output, *, density_scale=8.0, epsilon=1.0,
                    power=2.0, block=2048, num_warps=4):
    if power != 2.0:
        raise ValueError("This probe specializes the default p=2 kernel")
    if not distances.is_cuda or distances.device != output.device:
        raise ValueError("Matching CUDA tensors are required")
    if distances.dtype not in (torch.bfloat16, torch.float32) or output.dtype != torch.float32:
        raise TypeError("Distance input must be BF16/FP32; contribution output stays FP32")
    if distances.ndim != 3 or distances.shape != output.shape:
        raise ValueError("Matching [head, row, column] tensors are required")
    columns = distances.shape[2]
    if any(t.stride(2) != 1 or t.stride(1) != columns for t in (distances, output)):
        raise ValueError("Rows must be contiguous; head strides may differ")
    heads, rows, _ = distances.shape
    if rows * columns == 0:
        return output
    _riesz_p2_kernel[(triton.cdiv(rows * columns, block), heads)](
        distances, output,
        input_head_stride=distances.stride(0), output_head_stride=output.stride(0),
        elements_per_head=rows * columns, scale_sq=float(density_scale) ** 2,
        epsilon=float(epsilon), block=block, num_warps=num_warps,
        enable_fp_fusion=False,
    )
    return output
