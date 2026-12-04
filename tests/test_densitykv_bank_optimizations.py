from __future__ import annotations

import pytest
import torch

from kv_cache import DensityKVBankConfig, DensityLimitedKVBank


def _reference_density_contribution(
    squared_distance: torch.Tensor, config: DensityKVBankConfig
) -> torch.Tensor:
    normalized = squared_distance.float() / (config.density_scale**2)
    return 1.0 / (config.riesz_eps + normalized).pow(config.riesz_power)


def _reference_squared_l2(
    query_gnd: torch.Tensor, key_gmd: torch.Tensor
) -> torch.Tensor:
    dot = torch.bmm(query_gnd, key_gmd.transpose(1, 2))
    q_norm = query_gnd.float().square().sum(dim=-1, keepdim=True)
    k_norm = key_gmd.float().square().sum(dim=-1).unsqueeze(1)
    return (q_norm + k_norm - 2.0 * dot.float()).clamp_min(0.0)


def _reference_prefix_selection(
    bank: DensityLimitedKVBank,
    keys_ngd: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int, torch.Tensor]:
    """Independent unchunked reference for candidate ordering and prefix length."""
    keys_gnd = keys_ngd.detach().to(bank.device, bank.keys.dtype).permute(1, 0, 2)
    groups, num_candidates, _ = keys_gnd.shape
    active_count = int(bank.counts[0].item())
    max_accepted = min(num_candidates, bank.config.max_entries)
    if active_count == 0 or max_accepted == 0:
        order = torch.arange(num_candidates, device=bank.device).unsqueeze(0).expand(
            groups, -1
        )
        zeros = torch.zeros(groups, num_candidates, device=bank.device, dtype=torch.float32)
        inc = torch.zeros(groups, active_count, device=bank.device, dtype=torch.float32)
        return order, zeros, zeros, max_accepted, inc

    old_keys = bank.keys[:, :active_count]
    old_density = bank.density[:, :active_count]
    old_baseline = bank.density_baseline[:, :active_count].clamp_min(
        bank.config.density_baseline_floor
    )
    chunk_size = bank.config.work_chunk_size
    external = torch.zeros(
        groups, num_candidates, device=bank.device, dtype=torch.float32
    )
    score = torch.zeros_like(external)
    for start in range(0, num_candidates, chunk_size):
        end = min(start + chunk_size, num_candidates)
        contrib = _reference_density_contribution(
            _reference_squared_l2(keys_gnd[:, start:end], old_keys), bank.config
        )
        external[:, start:end] = contrib.sum(dim=-1)
        score[:, start:end] = (contrib / old_baseline.unsqueeze(1)).amax(dim=-1)
    order = torch.argsort(score, dim=1, descending=False, stable=True)

    ordered_keys = torch.gather(
        keys_gnd,
        1,
        order[:, :max_accepted].unsqueeze(-1).expand(-1, -1, keys_gnd.shape[-1]),
    ).contiguous()
    old_increment = torch.zeros(
        groups, active_count, device=bank.device, dtype=torch.float32
    )
    best_increment = old_increment
    accepted_count = 0
    for processed in range(0, max_accepted, chunk_size):
        end = min(processed + chunk_size, max_accepted)
        contrib = _reference_density_contribution(
            _reference_squared_l2(ordered_keys[:, processed:end], old_keys),
            bank.config,
        )
        cumulative = old_increment.unsqueeze(1) + contrib.cumsum(dim=1)
        violating = (
            (old_density.unsqueeze(1) + cumulative) / old_baseline.unsqueeze(1)
            >= bank.config.density_growth_limit
        ).sum(dim=-1)
        prefix_count = torch.arange(processed + 1, end + 1, device=bank.device)
        budget = (active_count + prefix_count - bank.config.max_entries).clamp_min(0)
        feasible = (violating <= budget.unsqueeze(0)).all(dim=0)
        positions = feasible.nonzero(as_tuple=False)
        if positions.numel() > 0:
            best = int(positions[-1, 0].item())
            accepted_count = processed + best + 1
            best_increment = cumulative[:, best].clone()
        old_increment = cumulative[:, -1].clone()
    return order, external, score, accepted_count, best_increment


@pytest.mark.parametrize("compute_dtype", ["float32", "bfloat16"])
@pytest.mark.parametrize("riesz_power", [1.0, 2.0, 1.5])
@pytest.mark.parametrize("work_chunk_size", [2, 5])
def test_optimized_bank_matches_reference_across_lifecycle(
    compute_dtype: str,
    riesz_power: float,
    work_chunk_size: int,
) -> None:
    torch.manual_seed(42)
    config = DensityKVBankConfig(
        max_entries=10,
        density_scale=2.0,
        riesz_power=riesz_power,
        riesz_eps=1.0,
        density_growth_limit=1.75,
        work_chunk_size=work_chunk_size,
        compute_dtype=compute_dtype,
        fast_impl="torch",
    )
    bank = DensityLimitedKVBank(
        groups=3, key_dim=8, value_dim=6, config=config, device="cpu"
    )

    batches = [
        # Initial fill (empty bank)
        (torch.randn(6, 3, 8) * 3.0, torch.randn(6, 3, 6)),
        # Partial fill + possible growth-limited truncation
        (torch.randn(7, 3, 8) * 2.5, torch.randn(7, 3, 6)),
        # Eviction step at full capacity
        (torch.randn(8, 3, 8) * 4.0, torch.randn(8, 3, 6)),
        # Clustered duplicates near existing keys (tests tight growth constraint)
        (
            bank.keys[:, :1].permute(1, 0, 2).float().repeat(6, 1, 1)
            + 0.01 * torch.randn(6, 3, 8),
            torch.randn(6, 3, 6),
        ),
    ]

    for step, (keys, values) in enumerate(batches):
        if step == 3 and int(bank.counts[0].item()) > 0:
            keys = (
                bank.keys[:, :1].permute(1, 0, 2).float().repeat(6, 1, 1)
                + 0.01 * torch.randn(6, 3, 8)
            )
        ref_order, ref_ext, ref_score, ref_accepted, _ = _reference_prefix_selection(
            bank, keys
        )
        stats = bank.update(keys, values)

        assert stats.accepted_count.tolist() == [ref_accepted] * 3
        assert torch.equal(stats.candidate_index, ref_order)
        ref_ordered_ext = torch.gather(ref_ext, 1, ref_order)
        ref_ordered_score = torch.gather(ref_score, 1, ref_order)
        torch.testing.assert_close(
            stats.candidate_density, ref_ordered_ext, atol=1e-4, rtol=1e-4
        )
        torch.testing.assert_close(
            stats.energy_delta,
            ref_ordered_score - config.density_growth_limit,
            atol=1e-4,
            rtol=1e-4,
        )

        # Verify incrementally tracked density matches exact recomputation
        tracked = bank.density.clone()
        rebuilt = bank.recompute_density()
        torch.testing.assert_close(tracked, rebuilt, atol=1e-3, rtol=1e-3)


def test_zero_admission_fast_path_preserves_state_and_stats() -> None:
    config = DensityKVBankConfig(
        max_entries=4,
        density_scale=4.0,
        riesz_power=2.0,
        riesz_eps=1.0,
        density_growth_limit=1.05,
        work_chunk_size=2,
        compute_dtype="float32",
        fast_impl="torch",
    )
    bank = DensityLimitedKVBank(
        groups=2, key_dim=4, value_dim=3, config=config, device="cpu"
    )
    # Fill 2 slots below capacity so eviction_budget=0; any duplicate violates growth_limit.
    init_keys = torch.tensor(
        [
            [[0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]],
            [[10.0, 0.0, 0.0, 0.0], [10.0, 0.0, 0.0, 0.0]],
        ]
    )
    init_values = torch.arange(12, dtype=torch.float32).reshape(2, 2, 3)
    bank.update(init_keys, init_values)

    keys_before = bank.keys.clone()
    values_before = bank.values.clone()
    density_before = bank.density.clone()
    baseline_before = bank.density_baseline.clone()
    counts_before = bank.counts.clone()

    # Exact duplicates at origin push density from ~0.04 to >1.04 (> 1.05x baseline).
    dup_keys = torch.zeros(3, 2, 4)
    dup_values = torch.ones(3, 2, 3)
    stats = bank.update(dup_keys, dup_values)

    assert stats.accepted_count.tolist() == [0, 0]
    assert not bool(stats.accepted.any())
    assert not bool(stats.added.any())
    assert not bool(stats.replaced.any())
    assert not bool(stats.rejected_full.any())
    assert bool((stats.target_slot == -1).all())
    assert not bool(stats.accepted_entry_mask.any())
    assert torch.equal(bank.keys, keys_before)
    assert torch.equal(bank.values, values_before)
    assert torch.equal(bank.density, density_before)
    assert torch.equal(bank.density_baseline, baseline_before)
    assert torch.equal(bank.counts, counts_before)
    assert stats.bootstrap_gate_mode == "insertion_density_growth"
    assert stats.bootstrap_admitted_count.tolist() == [0, 0]


def test_prefix_scan_exits_early_when_violations_exceed_max_budget(monkeypatch) -> None:
    config = DensityKVBankConfig(
        max_entries=10,
        density_scale=4.0,
        riesz_power=2.0,
        riesz_eps=1.0,
        density_growth_limit=1.05,
        work_chunk_size=1,
        compute_dtype="float32",
        fast_impl="torch",
    )
    bank = DensityLimitedKVBank(
        groups=2, key_dim=4, value_dim=3, config=config, device="cpu"
    )
    # 2 active entries + 6 candidates <= 10 capacity => max_eviction_budget == 0.
    bank.update(torch.randn(2, 2, 4) * 5.0, torch.randn(2, 2, 3))

    orig_sq_l2 = bank._squared_l2
    calls = {"count": 0}

    def counting_sq_l2(*args, **kwargs):
        calls["count"] += 1
        return orig_sq_l2(*args, **kwargs)

    monkeypatch.setattr(bank, "_squared_l2", counting_sq_l2)

    # All 6 candidates sit on top of slot 0, so chunk 1 immediately violates budget 0.
    cand_keys = bank.keys[:, :1].permute(1, 0, 2).repeat(6, 1, 1)
    cand_values = torch.zeros(6, 2, 3)
    stats = bank.update(cand_keys, cand_values)

    assert stats.accepted_count.tolist() == [0, 0]
    # 6 calls for Loop 1 (chunk_size=1) + only 1 call for Loop 2 (exits early instead of 6).
    assert calls["count"] == 7
