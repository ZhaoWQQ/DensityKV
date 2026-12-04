"""Attach the historical B3 bank and selected fused profile to debug inference."""

from __future__ import annotations

import json
from pathlib import Path
from types import MethodType

import torch

from rebuttal.experiments.retention_policies import GEOMETRIES, GeometryPayload
from .archived_bank import density_bank as archived

ARCHIVED_BACKENDS = ("archived_cached", "measured_b3")
WITHIN_BLOCK = "within_block_competition"


class ArchivedGeometryBank(GeometryPayload, archived.DensityLimitedKVBank):
    pass


def measured_options() -> dict:
    data = json.loads(
        Path(__file__).with_name("further_e2e_measured_20261026.json").read_text(encoding="utf-8")
    )
    options = dict(data["selected_options"])
    for key in ("candidate_order", "geometry", "public_defaults_changed"):
        del options[key]
    return options


def attach_measured_profile(bank, device):
    device = torch.device(device)
    if device.type != "cuda" or torch.cuda.get_device_capability(device)[0] < 8:
        raise RuntimeError("measured_b3 requires CUDA compute capability >= 8.0 and Triton")
    from .b3_no_admission_probe import build_no_admission_update
    from .b3_optimized_runtime import install_selected_b3

    options = measured_options()
    lazy_values = options.pop("lazy_values")
    fuse_stats = options.pop("fuse_stats")
    install_selected_b3(bank, int32_counts=True, **options)
    fast_update = build_no_admission_update(
        type(bank)._update_legacy_all_anchor_growth_bootstrap, archived,
        lazy_values=lazy_values, fuse_stats=fuse_stats,
    )
    bank._update_legacy_all_anchor_growth_bootstrap = MethodType(fast_update, bank)
    return bank


def build_archived_bank(
    policy, *, config, device, groups, key_dim, value_dim,
    candidate_order="max_normalized", baseline_mode="frozen",
    victim_policy="mandatory_densest", headwise_count=False,
):
    if config.prefix_backend not in ARCHIVED_BACKENDS:
        raise ValueError("expected an archived B3 backend")
    if policy not in {"densitykv_max", WITHIN_BLOCK, *GEOMETRIES}:
        raise ValueError("archived backends are only for density-based policies")
    within_block = policy == WITHIN_BLOCK
    measured = config.prefix_backend == "measured_b3"
    if measured and (
        within_block or candidate_order != "max_normalized" or baseline_mode != "frozen"
        or headwise_count or config.riesz_power != 2 or config.compute_dtype != "bfloat16"
    ):
        raise ValueError("measured_b3 requires max order, frozen baselines, shared counts, BF16, and p=2")
    # Retain the exact internal all-anchor dispatch. The 512 field is inert
    # for this branch: the whole clean block enters one admission decision.
    historical_config = archived.DensityKVBankConfig(
        max_entries=config.max_entries,
        density_scale=config.density_scale,
        riesz_power=config.riesz_power,
        riesz_eps=config.riesz_eps,
        max_candidates_per_update=4680,
        max_admissions_per_update=4680,
        process_all_candidates=True,
        update_chunk_size=512,
        union_work_chunk_size=config.work_chunk_size,
        full_update_mode="legacy_chunk_batch",
        legacy_density_gated_bootstrap_v2=not within_block,
        legacy_density_gated_bootstrap_v4=within_block,
        legacy_bootstrap_v2_gate="full_union_candidate_ratio" if within_block else "all_anchor_growth_ratio",
        legacy_bootstrap_density_limit=config.density_growth_limit,
        legacy_bootstrap_v4_ratio_limit=0.2,
        legacy_bootstrap_v4_seed=0,
        legacy_bootstrap_v4_warmup_tokens=min(1560, config.max_entries) if within_block else 0,
        append_group_count_reduce="masked_max" if within_block else "min",
        append_density_baseline_floor=config.density_baseline_floor,
        b3_candidate_order=candidate_order,
        b3_baseline_mode=baseline_mode,
        b3_victim_policy=victim_policy,
        b3_headwise_admission_count=headwise_count,
        b3_prefix_scan_impl="device",
        b3_contribution_cache_dtype="float32",
        compute_dtype=config.compute_dtype,
        fast_impl=config.fast_impl,
    )
    kwargs = dict(
        groups=groups, key_dim=key_dim, value_dim=value_dim,
        config=historical_config, device=device,
    )
    if policy in GEOMETRIES:
        pre_rope, with_values = GEOMETRIES[policy]
        bank = ArchivedGeometryBank(use_pre_rope=pre_rope, use_values=with_values, **kwargs)
    else:
        bank = archived.DensityLimitedKVBank(**kwargs)
    return attach_measured_profile(bank, device) if measured else bank
