from __future__ import annotations

import pytest
import torch

from rebuttal.performance.archived_bank.bootstrap4_admission import (
    bootstrap4_admission_reference_trace,
    make_bootstrap4_permutation,
    randomized_triangular_density_admission,
)
from rebuttal.performance.archived_bank.density_bank import DensityKVBankConfig, DensityLimitedKVBank


def test_bootstrap4_masks_rejected_prefix_but_sees_unjudged_suffix() -> None:
    keys = torch.tensor(
        [[[0.0], [0.0], [10.0]]],
        dtype=torch.float32,
    )
    identity = torch.arange(3)
    result = randomized_triangular_density_admission(
        keys,
        threshold=0.4,
        permutation=identity,
        normalize_by_visible_count=True,
        implementation="torch",
    )
    assert result.ordered_accepted_mask.tolist() == [[False, True, True]]
    assert result.accepted_count.tolist() == [2]
    assert result.decision_score[0, 0] > 0.4
    assert result.decision_score[0, 1] < 0.4


def test_bootstrap4_threshold_is_consumed_during_scan() -> None:
    keys = torch.tensor(
        [[[0.0], [0.05], [0.1], [5.0]]],
        dtype=torch.float32,
    )
    identity = torch.arange(4)
    strict = randomized_triangular_density_admission(
        keys,
        threshold=0.2,
        permutation=identity,
        implementation="torch",
    )
    permissive = randomized_triangular_density_admission(
        keys,
        threshold=0.8,
        permutation=identity,
        implementation="torch",
    )
    assert int(strict.accepted_count.item()) < int(
        permissive.accepted_count.item()
    )


def test_bootstrap4_seed_is_reproducible_and_mask_returns_to_source_order() -> None:
    keys = torch.arange(12, dtype=torch.float32).view(1, 6, 2)
    first = randomized_triangular_density_admission(
        keys,
        threshold=0.2,
        seed=17,
        implementation="torch",
    )
    second = randomized_triangular_density_admission(
        keys,
        threshold=0.2,
        seed=17,
        implementation="torch",
    )
    torch.testing.assert_close(first.permutation, second.permutation)
    torch.testing.assert_close(first.accepted_mask, second.accepted_mask)
    torch.testing.assert_close(first.decision_score, second.decision_score)

    restored = torch.empty_like(first.ordered_accepted_mask)
    restored.scatter_(
        1,
        first.permutation.unsqueeze(0),
        first.ordered_accepted_mask,
    )
    torch.testing.assert_close(first.accepted_mask, restored)


def test_bootstrap4_explicit_permutation_validation() -> None:
    with pytest.raises(ValueError, match="exactly once"):
        randomized_triangular_density_admission(
            torch.zeros(1, 3, 2),
            threshold=1.0,
            permutation=torch.tensor([0, 0, 2]),
            implementation="torch",
        )


def test_bootstrap4_reference_trace_decomposes_every_decision() -> None:
    keys = torch.tensor([[[0.0], [0.0], [10.0]]])
    old_potential = torch.tensor([[0.2, 0.3, 0.4]])
    trace = bootstrap4_admission_reference_trace(
        keys,
        old_potential,
        threshold=0.2,
        old_count=2,
        density_scale=1.0,
        riesz_power=2.0,
        riesz_eps=1.0,
    )
    torch.testing.assert_close(
        trace.decision_potential,
        trace.old_potential
        + trace.admitted_prefix_potential
        + trace.unjudged_suffix_potential,
    )
    assert trace.visible_count.tolist() == [[4, 3, 3]]


def test_bootstrap4_permutation_is_device_independent_cpu_sequence() -> None:
    first = make_bootstrap4_permutation(32, seed=1234, device="cpu")
    second = make_bootstrap4_permutation(32, seed=1234, device="cpu")
    torch.testing.assert_close(first, second)
    assert torch.equal(first.sort().values, torch.arange(32))


def test_bootstrap4_first_latent_is_unconditional_then_gate_starts() -> None:
    config = DensityKVBankConfig(
        max_entries=8,
        density_scale=2.0,
        process_all_candidates=True,
        max_candidates_per_update=8,
        max_admissions_per_update=8,
        update_chunk_size=4,
        full_update_mode="legacy_chunk_batch",
        legacy_density_gated_bootstrap_v4=True,
        legacy_bootstrap_v4_ratio_limit=1.0e-8,
        legacy_bootstrap_v4_seed=5,
        legacy_bootstrap_v4_warmup_tokens=3,
        append_group_count_reduce="masked_max",
        compute_dtype="float32",
        fast_impl="torch",
    )
    bank = DensityLimitedKVBank(2, 2, 2, config, device="cpu")
    first = torch.arange(24, dtype=torch.float32).view(6, 2, 2)
    stats = bank.update(first, first + 100.0)

    assert stats.candidate_index.tolist() == [list(range(6)), list(range(6))]
    assert stats.accepted_entry_mask[:, :3].all()
    assert bank.counts.tolist() == [3, 3]
    assert stats.bootstrap_warmup_admitted_count.tolist() == [3, 3]
    assert bank._bootstrap4_commit_index == 1
    torch.testing.assert_close(bank.keys[:, :3], first[:3].permute(1, 0, 2))
    torch.testing.assert_close(bank.values[:, :3], (first[:3] + 100.0).permute(1, 0, 2))
    torch.testing.assert_close(
        bank.density,
        bank.recompute_density(),
        atol=2.0e-5,
        rtol=2.0e-5,
    )

    second = first + 1000.0
    second_stats = bank.update(second, second + 100.0)
    assert not hasattr(second_stats, "bootstrap_warmup_admitted_count")
    assert second_stats.candidate_index.shape == (2, 6)
    assert bank._bootstrap4_commit_index == 2


def test_bootstrap4_warmup_config_validation() -> None:
    with pytest.raises(ValueError, match="requires"):
        DensityKVBankConfig(legacy_bootstrap_v4_warmup_tokens=1)
    with pytest.raises(ValueError, match="cannot exceed"):
        DensityKVBankConfig(
            max_entries=2,
            legacy_density_gated_bootstrap_v4=True,
            legacy_bootstrap_v4_warmup_tokens=3,
            full_update_mode="legacy_chunk_batch",
            append_group_count_reduce="masked_max",
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
@pytest.mark.parametrize(
    "kernel_variant,block_rows,block_columns",
    [
        ("persistent", 16, 16),
        ("gemm_tiled", 16, 32),
        ("gemm_parallel", 16, 32),
        ("gemm_parallel", 64, 512),
    ],
)
def test_bootstrap4_triton_matches_reference(
    kernel_variant: str,
    block_rows: int,
    block_columns: int,
) -> None:
    device = torch.device("cuda")
    generator = torch.Generator(device=device).manual_seed(29)
    keys = torch.randn(
        3,
        37,
        32,
        device=device,
        dtype=torch.bfloat16,
        generator=generator,
    )
    old_potential = torch.rand(
        3,
        37,
        device=device,
        dtype=torch.float32,
        generator=generator,
    )
    permutation = make_bootstrap4_permutation(37, seed=91, device=device)
    reference = randomized_triangular_density_admission(
        keys,
        old_potential,
        threshold=torch.tensor([0.08, 0.10, 0.12], device=device),
        old_count=torch.tensor([11, 11, 11], device=device),
        density_scale=4.0,
        permutation=permutation,
        implementation="torch",
    )
    actual = randomized_triangular_density_admission(
        keys,
        old_potential,
        threshold=torch.tensor([0.08, 0.10, 0.12], device=device),
        old_count=torch.tensor([11, 11, 11], device=device),
        density_scale=4.0,
        permutation=permutation,
        implementation="triton",
        kernel_variant=kernel_variant,
        block_rows=block_rows,
        block_columns=block_columns,
        gemm_rows=256,
    )
    torch.testing.assert_close(
        actual.decision_potential,
        reference.decision_potential,
        atol=2.0e-3,
        rtol=2.0e-3,
    )
    torch.testing.assert_close(
        actual.decision_score,
        reference.decision_score,
        atol=2.0e-4,
        rtol=2.0e-3,
    )
    torch.testing.assert_close(
        actual.accepted_mask,
        reference.accepted_mask,
    )
    torch.testing.assert_close(
        actual.accepted_count,
        reference.accepted_count,
    )
