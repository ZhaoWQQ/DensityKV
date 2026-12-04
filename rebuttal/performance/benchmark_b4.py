#!/usr/bin/env python3
"""Benchmark the fused Bootstrap 4 triangular admission operator."""

from __future__ import annotations

import argparse
import statistics

import torch

from .archived_bank.bootstrap4_admission import (
    make_bootstrap4_permutation,
    randomized_triangular_density_admission,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--groups", type=int, default=30)
    parser.add_argument("--candidates", type=int, default=4680)
    parser.add_argument("--key-dim", type=int, default=128)
    parser.add_argument("--old-count", type=int, default=9360)
    parser.add_argument("--threshold", type=float, default=0.02)
    parser.add_argument("--density-scale", type=float, default=8.0)
    parser.add_argument("--riesz-power", type=float, default=2.0)
    parser.add_argument("--block-rows", type=int, default=64)
    parser.add_argument("--block-columns", type=int, default=512)
    parser.add_argument("--gemm-rows", type=int, default=768)
    parser.add_argument(
        "--kernel-variant",
        choices=("gemm_parallel", "gemm_tiled", "persistent"),
        default="gemm_parallel",
    )
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--profile", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required")
    device = torch.device("cuda")
    generator = torch.Generator(device=device).manual_seed(args.seed)
    keys = torch.randn(
        args.groups,
        args.candidates,
        args.key_dim,
        device=device,
        dtype=torch.bfloat16,
        generator=generator,
    )
    old_potential = torch.rand(
        args.groups,
        args.candidates,
        device=device,
        dtype=torch.float32,
        generator=generator,
    )
    permutation = make_bootstrap4_permutation(
        args.candidates,
        seed=args.seed,
        device=device,
    )

    def run() -> int:
        result = randomized_triangular_density_admission(
            keys,
            old_potential,
            threshold=args.threshold,
            old_count=args.old_count,
            density_scale=args.density_scale,
            riesz_power=args.riesz_power,
            permutation=permutation,
            implementation="triton",
            kernel_variant=args.kernel_variant,
            block_rows=args.block_rows,
            block_columns=args.block_columns,
            gemm_rows=args.gemm_rows,
        )
        return int(result.accepted_count.sum().item())

    for _ in range(args.warmup):
        run()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats(device)
    allocated_before = torch.cuda.memory_allocated(device)
    timings = []
    accepted = 0
    for _ in range(args.repeats):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        accepted = run()
        end.record()
        end.synchronize()
        timings.append(float(start.elapsed_time(end)))

    print(
        f"groups={args.groups} candidates={args.candidates} "
        f"key_dim={args.key_dim} old_count={args.old_count} "
        f"riesz_power={args.riesz_power}"
    )
    print(
        f"block_rows={args.block_rows} "
        f"block_columns={args.block_columns} "
        f"gemm_rows={args.gemm_rows} "
        f"kernel_variant={args.kernel_variant}"
    )
    print(
        f"median_ms={statistics.median(timings):.4f} "
        f"min_ms={min(timings):.4f} max_ms={max(timings):.4f}"
    )
    print(f"accepted_across_groups={accepted}")
    stripe_bytes = (
        args.groups
        * min(args.gemm_rows, args.candidates)
        * args.candidates
        * keys.element_size()
    )
    gemm_launches = (
        args.candidates + args.gemm_rows - 1
    ) // args.gemm_rows
    decision_blocks = (
        args.candidates + args.block_rows - 1
    ) // args.block_rows
    if args.kernel_variant == "gemm_parallel":
        launch_summary = (
            f"potential_launches={decision_blocks} "
            f"decision_launches={decision_blocks}"
        )
    elif args.kernel_variant == "gemm_tiled":
        launch_summary = f"decision_launches={gemm_launches}"
    else:
        launch_summary = "decision_launches=1"
    print(
        f"gemm_launches={gemm_launches} {launch_summary} "
        f"dot_stripe_mib={stripe_bytes / (1024**2):.3f}"
    )
    peak_delta = (
        torch.cuda.max_memory_allocated(device) - allocated_before
    )
    print(f"peak_operator_delta_mib={peak_delta / (1024**2):.3f}")
    full_matrix_bytes = (
        args.groups * args.candidates * args.candidates * 4
    )
    print(
        "avoided_full_fp32_matrix_gib="
        f"{full_matrix_bytes / (1024**3):.3f}"
    )
    if args.profile:
        activities = [
            torch.profiler.ProfilerActivity.CPU,
            torch.profiler.ProfilerActivity.CUDA,
        ]
        with torch.profiler.profile(
            activities=activities,
            record_shapes=True,
        ) as profiler:
            run()
        torch.cuda.synchronize()
        print(
            profiler.key_averages().table(
                sort_by="self_cuda_time_total",
                row_limit=30,
            )
        )


if __name__ == "__main__":
    main()
