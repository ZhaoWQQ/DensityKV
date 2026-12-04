"""Time synthetic single-layer B3 updates, not video-generation throughput."""

import argparse
import json
import statistics
import time

import torch

from kv_cache import DensityKVBankConfig
from .archived_runtime import ARCHIVED_BACKENDS, build_archived_bank


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=ARCHIVED_BACKENDS, default="measured_b3")
    parser.add_argument("--capacity", type=int, default=9360)
    parser.add_argument("--candidates", type=int, default=4680)
    parser.add_argument("--heads", type=int, default=12)
    parser.add_argument("--dim", type=int, default=128)
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        parser.error("a BF16-capable CUDA GPU is required")
    if min(args.repeats, args.candidates, args.capacity, args.heads, args.dim) < 1:
        parser.error("all sizes and the repeat count must be positive")
    config = DensityKVBankConfig(
        max_entries=args.capacity, prefix_backend=args.backend,
        density_scale=8.0, work_chunk_size=128,
    )
    bank = build_archived_bank(
        "densitykv_max", config=config, device="cuda",
        groups=args.heads, key_dim=args.dim, value_dim=args.dim,
    )
    rng = torch.Generator(device="cuda").manual_seed(0)
    options = dict(device="cuda", dtype=torch.bfloat16, generator=rng)
    old = torch.randn(args.capacity, args.heads, args.dim, **options)
    keys = torch.randn(args.candidates, args.heads, args.dim, **options)
    values = torch.randn(keys.shape, **options)
    timings = []
    accepted_counts = []
    for i in range(args.repeats + 1):
        bank.clear()
        bank.load_entries(old, old)
        torch.cuda.synchronize()
        start = time.perf_counter()
        stats = bank.update(keys, values)
        torch.cuda.synchronize()
        elapsed_ms = (time.perf_counter() - start) * 1000
        if i > 0:
            timings.append(elapsed_ms)
            accepted_counts.append(stats.accepted_count.tolist())
    print(json.dumps({
        "workload": "synthetic_single_layer",
        "device": torch.cuda.get_device_name(),
        "configuration": vars(args),
        "wall_ms": timings,
        "median_wall_ms": statistics.median(timings),
        "accepted_counts": accepted_counts,
    }, indent=2))


if __name__ == "__main__":
    main()
