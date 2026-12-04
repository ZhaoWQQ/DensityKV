"""Retention experiments on immutable attention payloads."""

import torch

from kv_cache import DensityLimitedKVBank

GEOMETRIES = {
    "geometry_pre_k": (True, False),
    "geometry_pre_kv": (True, True),
    "geometry_post_kv": (False, True),
}
SIMPLE_POLICIES = {"fifo", "reservoir", "uniform", "keydiff", "source_order"}


class GeometryPayload:
    """Store descriptors separately from a packed exact post-RoPE K/V pair."""

    def __init__(self, *, key_dim, value_dim, use_pre_rope, use_values, **kwargs):
        if key_dim != value_dim:
            raise ValueError("these geometry controls require matching K/V widths")
        self.attention_dim = key_dim
        self.use_pre_rope = use_pre_rope
        self.use_values = use_values
        super().__init__(
            key_dim=key_dim * (2 if use_values else 1),
            value_dim=key_dim + value_dim,
            **kwargs,
        )

    def update_geometry(self, keys, values, pre_rope=None):
        if self.use_pre_rope and (pre_rope is None or pre_rope.shape != keys.shape):
            raise ValueError("expected the actual pre-RoPE keys for these tokens")
        desc_keys = pre_rope if self.use_pre_rope else keys
        descriptors = torch.cat((desc_keys, values), dim=-1) if self.use_values else desc_keys
        return self.update(descriptors, torch.cat((keys, values), dim=-1))

    def attention_payload(self, count):
        return self.values[:, :count].split(self.attention_dim, dim=-1)


class GeometryBank(GeometryPayload, DensityLimitedKVBank):
    pass


def build_bank(policy, *, max_stream_tokens, **kwargs):
    if policy in GEOMETRIES:
        use_pre_rope, use_values = GEOMETRIES[policy]
        return GeometryBank(use_pre_rope=use_pre_rope, use_values=use_values, **kwargs)
    if policy in SIMPLE_POLICIES:
        from .simple_retention import simple_bank_type

        return simple_bank_type(policy, max_stream_tokens)(**kwargs)
    raise ValueError(f"unknown retention experiment: {policy}")


@torch.no_grad()
def add_norm_sample(attn, keys, values):
    """Accumulate norm statistics on a strided sample of incoming tokens."""
    stride = attn.density_kv_norm_sample_stride
    kn = keys[::stride].float().norm(dim=-1)
    vn = values[::stride].float().norm(dim=-1)
    nonzero = vn > 0
    sums = torch.stack((
        kn.sum(), vn.sum(), (kn / vn.clamp_min(1e-12) * nonzero).sum(),
        nonzero.sum(), kn.new_tensor(kn.numel()),
    )).detach()
    if attn.density_kv_norm_sums is None:
        attn.density_kv_norm_sums = sums
    else:
        attn.density_kv_norm_sums.add_(sums)


def norm_report(attn):
    if attn.density_kv_norm_sums is None:
        return None
    sk, sv, sr, nz, count = attn.density_kv_norm_sums.tolist()
    return {
        "norm_basis": "pre_rope_k" if attn.density_kv_requires_pre_rope else "post_rope_k",
        "sample_stride": attn.density_kv_norm_sample_stride,
        "token_head_pairs": int(count),
        "mean_k_l2": sk / count,
        "mean_v_l2": sv / count,
        "ratio_of_mean_l2_norms": sk / sv if sv else None,
        "mean_tokenwise_k_over_v_l2": sr / nz if nz else None,
        "zero_v_norm_pairs": int(count - nz),
    }
