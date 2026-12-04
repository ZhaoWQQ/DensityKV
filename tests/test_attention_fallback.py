from __future__ import annotations

import ast
import importlib.util
from pathlib import Path

import torch


ROOT = Path(__file__).resolve().parents[1]


def _load_attention_module():
    path = ROOT / "wan/modules/attention.py"
    spec = importlib.util.spec_from_file_location("densitykv_wan_attention", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _reference_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    k_lens: torch.Tensor | None = None,
    causal: bool = False,
    q_scale: float | None = None,
    softmax_scale: float | None = None,
) -> torch.Tensor:
    q_h = q.transpose(1, 2).float()
    k_h = k.transpose(1, 2).float()
    v_h = v.transpose(1, 2).float()
    if q_scale is not None:
        q_h = q_h * q_scale
    scale = softmax_scale if softmax_scale is not None else (q_h.size(-1) ** -0.5)
    scores = torch.matmul(q_h, k_h.transpose(-2, -1)) * scale
    if k_lens is not None:
        lk = k.size(1)
        k_pos = torch.arange(lk, device=k.device).unsqueeze(0)
        mask = (k_pos >= k_lens.to(k.device).unsqueeze(1)).unsqueeze(1).unsqueeze(1)
        scores = scores.masked_fill(mask, float("-inf"))
    if causal:
        lq, lk = q.size(1), k.size(1)
        causal_mask = torch.triu(
            torch.ones(lq, lk, dtype=torch.bool, device=q.device), diagonal=1
        )
        scores = scores.masked_fill(causal_mask.unsqueeze(0).unsqueeze(0), float("-inf"))
    weights = torch.softmax(scores, dim=-1)
    return torch.matmul(weights, v_h).transpose(1, 2).contiguous().to(q.dtype)


def test_sdpa_fallback_preserves_dtype_and_matches_reference(monkeypatch) -> None:
    attn_mod = _load_attention_module()
    monkeypatch.setattr(attn_mod, "FLASH_ATTN_2_AVAILABLE", False)
    monkeypatch.setattr(attn_mod, "FLASH_ATTN_3_AVAILABLE", False)

    torch.manual_seed(0)
    q = torch.randn(2, 5, 4, 16, dtype=torch.float32)
    k = torch.randn(2, 7, 4, 16, dtype=torch.float32)
    v = torch.randn(2, 7, 4, 16, dtype=torch.float32)

    out = attn_mod.attention(q, k, v, q_scale=0.5, softmax_scale=0.2)
    expected = _reference_attention(q, k, v, q_scale=0.5, softmax_scale=0.2)

    assert out.dtype == q.dtype
    assert out.shape == q.shape
    torch.testing.assert_close(out, expected, atol=1e-5, rtol=1e-5)


def test_sdpa_fallback_applies_variable_k_lens_mask(monkeypatch) -> None:
    attn_mod = _load_attention_module()
    monkeypatch.setattr(attn_mod, "FLASH_ATTN_2_AVAILABLE", False)
    monkeypatch.setattr(attn_mod, "FLASH_ATTN_3_AVAILABLE", False)

    torch.manual_seed(1)
    q = torch.randn(2, 4, 3, 8, dtype=torch.float32)
    k = torch.randn(2, 6, 3, 8, dtype=torch.float32)
    v = torch.randn(2, 6, 3, 8, dtype=torch.float32)
    k_lens = torch.tensor([3, 6], dtype=torch.int32)

    out_dense = attn_mod.attention(q, k, v, k_lens=k_lens, causal=False)
    ref_dense = _reference_attention(q, k, v, k_lens=k_lens, causal=False)
    torch.testing.assert_close(out_dense, ref_dense, atol=1e-5, rtol=1e-5)

    out_causal = attn_mod.attention(q, k, v, k_lens=k_lens, causal=True)
    ref_causal = _reference_attention(q, k, v, k_lens=k_lens, causal=True)
    torch.testing.assert_close(out_causal, ref_causal, atol=1e-5, rtol=1e-5)


def test_attention_delegates_to_flash_attention_when_available(monkeypatch) -> None:
    attn_mod = _load_attention_module()
    called = {}

    def fake_flash_attention(**kwargs):
        called.update(kwargs)
        return torch.zeros_like(kwargs["q"])

    monkeypatch.setattr(attn_mod, "FLASH_ATTN_2_AVAILABLE", True)
    monkeypatch.setattr(attn_mod, "FLASH_ATTN_3_AVAILABLE", False)
    monkeypatch.setattr(attn_mod, "flash_attention", fake_flash_attention)

    q = torch.randn(1, 3, 2, 8)
    k = torch.randn(1, 4, 2, 8)
    v = torch.randn(1, 4, 2, 8)
    k_lens = torch.tensor([4], dtype=torch.int32)
    out = attn_mod.attention(q, k, v, k_lens=k_lens)

    assert out.shape == q.shape
    assert called["k_lens"] is k_lens


def test_model_attention_layers_route_through_attention_helper() -> None:
    source = (ROOT / "wan/modules/model.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    direct_flash_calls = [
        node.lineno
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "flash_attention"
    ]
    assert direct_flash_calls == []
