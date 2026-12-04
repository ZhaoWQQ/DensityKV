from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
from omegaconf import OmegaConf

from kv_cache import DensityKVBankConfig
from rebuttal.experiments.run_inference import prepare
from rebuttal.performance.archived_bank import density_bank as original
from rebuttal.performance.archived_runtime import build_archived_bank, measured_options
from rebuttal.performance.b3_no_admission_probe import build_no_admission_update
from rebuttal.performance.bf16_distance_compat import bf16_update
from utils.density_kv_integration import (
    attach_density_kv_banks,
    get_density_kv_memory,
    pack_density_kv_attention_by_head,
    reset_density_kv_banks,
    update_density_kv_bank,
)


@pytest.mark.parametrize("overrides", [
    {},
    {"b3_candidate_order": "mean_normalized"},
    {"b3_candidate_order": "source"},
    {"b3_baseline_mode": "refresh"},
    {"b3_victim_policy": "densest_only"},
    {"b3_victim_policy": "mandatory_source"},
    {"b3_headwise_admission_count": True},
    {"riesz_power": 4.0},
    {"experiment_policy": "geometry_pre_k"},
    {"experiment_policy": "geometry_pre_kv"},
    {"experiment_policy": "geometry_post_kv"},
    {"experiment_policy": "within_block_competition"},
])
def test_archived_policy_keeps_original_payload(overrides):
    model = torch.nn.Module()
    model.register_parameter("anchor", torch.nn.Parameter(torch.empty(1)))
    attn = torch.nn.Module()
    attn.head_dim, attn.num_heads = 8, 2
    model.blocks = [SimpleNamespace(self_attn=attn)]
    attach_density_kv_banks(model, {
        "enabled": True, "capacity": 22, "local_window_frames": 5,
        "compute_dtype": "float32", "fast_impl": "torch", "work_chunk_size": 8,
        "prefix_backend": "archived_cached", **overrides,
    }, batch_size=1)
    rng = torch.Generator().manual_seed(13)
    for step in range(4):
        keys = torch.randn(1, 13, 2, 8, generator=rng) * (1 if step < 2 else 3)
        values = keys + 7
        update_density_kv_bank(
            attn, keys, values,
            pre_rope_keys_bthd=-keys if attn.density_kv_requires_pre_rope else None,
        )
        k, v, counts = get_density_kv_memory(attn, batch_size=1)
        assert counts.min().item() > 0 and counts.max().item() <= 22
        valid = torch.arange(k.shape[1]).view(1, -1, 1) < counts.unsqueeze(1)
        torch.testing.assert_close(v[valid], k[valid] + 7, atol=0, rtol=0)
    assert reset_density_kv_banks(model) == 1
    assert get_density_kv_memory(attn, batch_size=1) is None


def test_headwise_pack_keeps_local_after_valid_history():
    keys = torch.arange(12).reshape(1, 6, 2, 1)
    packed_k, packed_v, lens = pack_density_kv_attention_by_head(
        keys, -keys, torch.tensor([[1, 3]]), sink_tokens=1, memory_tokens=3,
    )
    assert lens.tolist() == [4, 6]
    assert packed_k[0, :4, 0, 0].tolist() == [0, 2, 8, 10]
    assert packed_k[1, :, 0, 0].tolist() == [1, 3, 5, 7, 9, 11]
    assert torch.equal(packed_v, -packed_k)


def test_archived_profile_requires_supported_settings():
    options = measured_options()
    assert options["candidate_pipeline"]["backend"] == "fused_gemm"
    assert options["scoring_chunk_size"] == 4680
    assert options["fuse_stats"] and options["lazy_values"] and options["skip_infeasible_prefix"]
    config = DensityKVBankConfig(max_entries=32, prefix_backend="measured_b3")
    kwargs = dict(policy="densitykv_max", config=config, groups=2, key_dim=128, value_dim=128)
    with pytest.raises(RuntimeError, match="CUDA"):
        build_archived_bank(device="cpu", **kwargs)
    with pytest.raises(ValueError, match="requires max order"):
        build_archived_bank(device="cpu", candidate_order="mean_normalized", **kwargs)
    method = original.DensityLimitedKVBank._update_legacy_all_anchor_growth_bootstrap
    assert callable(bf16_update(method, original))
    assert callable(build_no_admission_update(method, original, lazy_values=True))


@pytest.mark.parametrize("backend,policy", [
    ("measured_b3", "geometry_pre_kv"),
    ("archived_cached", "within_block_competition"),
])
def test_archived_single_video_config(tmp_path, backend, policy):
    prompts = tmp_path / "prompts.txt"
    prompts.write_text("".join(f"p{i}\n" for i in range(128)), encoding="utf-8")
    config_path = prepare(SimpleNamespace(
        prompts=prompts, output=tmp_path / "gate", prompt_id=17, backbone="causal_forcing",
        policy=policy, prefix_backend=backend, fast_impl="triton",
        duration=60, local=5, capacity=9360, norm_sample_stride=64, seed=0,
    ))
    config = OmegaConf.load(config_path)
    density = config.model_kwargs.density_kv
    assert density.prefix_backend == backend and density.experiment_policy == policy
    assert density.fast_impl == "triton" and density.capacity == 9360
    assert config.num_output_frames == 240


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA and Triton")
@pytest.mark.parametrize("policy", ["densitykv_max", "geometry_pre_k", "geometry_pre_kv", "geometry_post_kv"])
def test_measured_b3_cuda(policy):
    pytest.importorskip("triton")
    if torch.cuda.get_device_capability()[0] < 8:
        pytest.skip("requires CUDA compute capability >= 8.0")
    config = DensityKVBankConfig(
        max_entries=61, density_scale=8.0, prefix_backend="measured_b3", work_chunk_size=8,
    )
    bank = build_archived_bank(
        policy, config=config, device="cuda", groups=2, key_dim=128, value_dim=128,
    )
    rng = torch.Generator(device="cuda").manual_seed(27)
    for offset in (0, 0, 1, 4, 8):
        k = torch.randn(29, 2, 128, device="cuda", dtype=torch.bfloat16, generator=rng) + offset
        v = -k
        if policy == "densitykv_max":
            bank.update(k, v)
            history_k, history_v = bank.keys, bank.values
        else:
            bank.update_geometry(k, v, pre_rope=-k)
            history_k, history_v = bank.attention_payload(config.max_entries)
        assert 0 < bank.counts.max().item() <= config.max_entries
        assert torch.equal(history_k, -history_v)
        assert torch.isfinite(bank.density).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA and Triton")
def test_within_block_competition_cuda():
    pytest.importorskip("triton")
    if torch.cuda.get_device_capability()[0] < 8:
        pytest.skip("requires CUDA compute capability >= 8.0")
    config = DensityKVBankConfig(
        max_entries=61, density_scale=8.0, prefix_backend="archived_cached",
        work_chunk_size=8, fast_impl="triton",
    )
    bank = build_archived_bank(
        "within_block_competition", config=config, device="cuda", groups=2,
        key_dim=128, value_dim=128,
    )
    # Use a short warmup here so the second step exercises the fused B4 decision.
    bank.config = replace(bank.config, legacy_bootstrap_v4_warmup_tokens=29)
    keys = torch.randn(29, 2, 128, device="cuda", dtype=torch.bfloat16)
    bank.update(keys, -keys)
    bank.update(keys * 2, -keys * 2)
    assert bank._bootstrap4_commit_index >= 1
    assert torch.equal(bank.keys, -bank.values)
