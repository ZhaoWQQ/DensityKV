from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from kv_cache import DensityKVBankConfig, DensityLimitedKVBank
from rebuttal.experiments.run_inference import prepare
from utils.density_kv_integration import (
    attach_density_kv_banks,
    export_density_kv_norms,
    get_density_kv_memory,
    reset_density_kv_banks,
    update_density_kv_bank,
)


def replay(candidate_backend, device="cpu"):
    config = DensityKVBankConfig(
        max_entries=37,
        density_scale=8.0,
        density_growth_limit=1.7,
        work_chunk_size=8,
        compute_dtype="float32" if device == "cpu" else "bfloat16",
        fast_impl="torch",
    )
    dtype = torch.float32 if device == "cpu" else torch.bfloat16
    reference = DensityLimitedKVBank(2, 32, 32, config, device=device)
    updated = DensityLimitedKVBank(
        2, 32, 32, replace(config, prefix_backend=candidate_backend), device=device
    )
    rng = torch.Generator().manual_seed(7)
    seen = set()
    for i, scale in enumerate([1, 0.02, 2, 0.4, 0.02, 1.4, 1.1, 8, 0.02, 9]):
        keys = (torch.randn(19, 2, 32, generator=rng) * scale + i / 6).to(device, dtype)
        values = torch.randn(keys.shape, generator=rng).to(device, dtype)
        a, b = reference.update(keys, values), updated.update(keys, values)
        for name in ("accepted_count", "accepted_entry_mask", "target_slot"):
            assert torch.equal(getattr(a, name), getattr(b, name)), (i, name)
        seen.add(int(a.accepted_count[0]))
        for name, result in reference.state_dict().items():
            torch.testing.assert_close(updated.state_dict()[name], result)
    assert 0 in seen and any(0 < n < 19 for n in seen)
    assert updated.counts[0] == config.max_entries


def test_cached_replays_cpu():
    replay("cached")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA and Triton")
def test_fused_replays_cuda():
    pytest.importorskip("triton")
    if torch.cuda.get_device_capability()[0] < 8:
        pytest.skip("requires CUDA compute capability >= 8.0")
    replay("fused", "cuda")


def model_with_bank(**cfg):
    model = torch.nn.Module()
    model.register_parameter("anchor", torch.nn.Parameter(torch.empty(1)))
    attn = torch.nn.Module()
    attn.head_dim, attn.num_heads = 4, 2
    model.blocks = [SimpleNamespace(self_attn=attn)]
    count = attach_density_kv_banks(model, {
        "enabled": True, "capacity": 3, "local_window_frames": 5,
        "compute_dtype": "float32", "fast_impl": "torch", **cfg,
    }, batch_size=1)
    assert count == 1
    return model, attn


@pytest.mark.parametrize("policy,pre,concat", [
    ("geometry_pre_k", True, False),
    ("geometry_pre_kv", True, True),
    ("geometry_post_kv", False, True),
])
def test_geometry_preserves_attention_payload_and_reports_norms(policy, pre, concat):
    model, attn = model_with_bank(experiment_policy=policy, norm_sample_stride=1)
    k = torch.arange(24, dtype=torch.float32).reshape(1, 3, 2, 4)
    v, raw = (k + 2) * 2, -k - 9
    if pre:
        with pytest.raises(ValueError, match="actual pre-RoPE"):
            update_density_kv_bank(attn, k, v)
    update_density_kv_bank(attn, k, v, pre_rope_keys_bthd=raw if pre else None)
    kept_k, kept_v, counts = get_density_kv_memory(attn, batch_size=1)
    assert torch.equal(kept_k, k)
    assert torch.equal(kept_v, v)
    assert counts.tolist() == [[3, 3]]
    descriptor = raw if pre else k
    if concat:
        descriptor = torch.cat((descriptor, v), dim=-1)
    torch.testing.assert_close(attn.density_kv_bank.keys, descriptor[0].permute(1, 0, 2))
    record = export_density_kv_norms(model)["layers"]["0"]
    assert record["token_head_pairs"] == 6
    assert record["mean_k_l2"] == pytest.approx((raw if pre else k).norm(dim=-1).mean().item())
    reset_density_kv_banks(model)
    assert export_density_kv_norms(model) is None


@pytest.mark.parametrize("policy", ["keydiff", "fifo", "reservoir", "uniform"])
def test_baselines_keep_paired_payload(policy):
    _, attn = model_with_bank(experiment_policy=policy)
    gen = torch.Generator().manual_seed(192)
    for _ in range(3):
        k = torch.randn((1, 4, 2, 4), generator=gen)
        update_density_kv_bank(attn, k, k + 100)
    k, v, counts = get_density_kv_memory(attn, batch_size=1)
    assert counts.tolist() == [[3, 3]]
    torch.testing.assert_close(v, k + 100)


def test_geometry_config_uses_60s_and_preserves_prompt_id(tmp_path):
    path = tmp_path / "prompts.txt"
    path.write_text("".join(f"p{i}\n" for i in range(128)))
    output = tmp_path / "gate"
    config = prepare(SimpleNamespace(
        prompts=path, output=output, prompt_id=17, backbone="longlive",
        policy="geometry_post_kv", duration=60, local=5, capacity=9360,
        norm_sample_stride=64, prefix_backend="cached", seed=2,
    ))
    from omegaconf import OmegaConf

    parsed = OmegaConf.load(config)
    assert parsed.num_output_frames == 240
    assert parsed.idx_offset == 17 and parsed.seed == 2
    assert parsed.model_kwargs.density_kv.density_scale == pytest.approx(8 * 2**0.5)
    assert (output / "prompt.txt").read_text() == "p17\n"
