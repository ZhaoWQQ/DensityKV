"""Reuse candidate-bank contributions for scoring and the shared prefix scan."""

import torch


def cached_order_and_prefix(bank, candidates, *, active_count):
    config = bank.config
    groups, count, _ = candidates.shape
    old = bank.keys[:, :active_count]
    density = bank.density[:, :active_count]
    baseline = bank.density_baseline[:, :active_count].clamp_min(
        config.density_baseline_floor
    )
    chunk = config.work_chunk_size
    limit = config.density_growth_limit
    max_accepted = min(count, config.max_entries)
    fused = config.prefix_backend == "fused"
    if fused:
        if not candidates.is_cuda or torch.cuda.get_device_capability(candidates.device)[0] < 8:
            raise RuntimeError("fused prefix requires CUDA compute capability >= 8.0")
        from .fused_gemm_candidate_probe import fused_gemm_candidate
        from .fused_prefix_probe import fused_prefix, skip_infeasible_free_prefix

    cache = torch.empty(
        (groups, count, active_count), dtype=torch.float32, device=candidates.device
    )
    if fused:
        # Keep the released bank's FP32 norm arithmetic. The archived profiler
        # used additional BF16 rounding and is not a benchmark of this port.
        cn = candidates.float().square().sum(-1).contiguous()
        on = old.float().square().sum(-1).contiguous()
        _, score = fused_gemm_candidate(
            candidates, old, cn, on, baseline, cache,
            density_scale=config.density_scale, epsilon=config.riesz_eps,
            power=config.riesz_power, block_m=32, block_n=64, num_warps=4,
            bf16_round_norms=False,
        )
    else:
        score = cache.new_empty((groups, count))
        for start in range(0, count, chunk):
            stop = min(start + chunk, count)
            value = bank._density_contribution(
                bank._squared_l2(candidates[:, start:stop], old)
            )
            cache[:, start:stop].copy_(value)
            score[:, start:stop] = (value / baseline.unsqueeze(1)).amax(dim=-1)
    external = cache.sum(dim=-1)
    order = torch.argsort(score, dim=1, stable=True)
    carry = cache.new_zeros((groups, active_count))
    best_increment = carry
    accepted = 0
    start = 0
    while start < max_accepted:
        stop = min(start + chunk, max_accepted)
        if fused:
            cumulative, violations = fused_prefix(
                cache, order, start, stop, carry, density, baseline, limit, block=128
            )
        else:
            selected = bank._gather_rows(cache, order[:, start:stop])
            cumulative = carry.unsqueeze(1) + selected.cumsum(dim=1)
            violations = (
                (density.unsqueeze(1) + cumulative) / baseline.unsqueeze(1) >= limit
            ).sum(dim=-1)
        prefixes = torch.arange(start + 1, stop + 1, device=candidates.device)
        budget = (active_count + prefixes - config.max_entries).clamp_min(0)
        positions = (violations <= budget.unsqueeze(0)).all(dim=0).nonzero()
        if positions.numel():
            last = int(positions[-1, 0])
            accepted = start + last + 1
            best_increment = cumulative[:, last].clone()
        carry = cumulative[:, -1].contiguous()
        if fused and stop < max_accepted:
            max_violations = int(violations[:, -1].max())
            final_budget = max(active_count + max_accepted - config.max_entries, 0)
            if max_violations > final_budget:
                break
            # A positive violation count cannot decrease as a prefix grows.
            # Skip only prefixes whose eviction budget cannot catch up yet.
            last_impossible = config.max_entries - active_count + max_violations - 1
            jump = (min(max_accepted, last_impossible) // chunk) * chunk
            if max_violations > 0 and jump > stop:
                carry = skip_infeasible_free_prefix(cache, order, stop, jump, carry, chunk)
                stop = jump
        start = stop
    return order, external, score, accepted, best_increment
