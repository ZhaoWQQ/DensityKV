from __future__ import annotations

import pytest
import torch
import torch.nn as nn

from utils.density_kv_integration import density_kv_logical_eviction_slice


def _make_dummy_attn(local_window_frames: int) -> nn.Module:
    attn = nn.Module()
    attn.density_kv_local_window_frames = local_window_frames
    attn.density_kv_source_tokens_seen = 0
    return attn


def _simulate_rolling_blocks(
    *,
    local_window_frames: int,
    local_attn_size: int = 12,
    sink_size: int = 1,
    frames_per_block: int = 3,
    frame_seqlen: int = 4,
    num_blocks: int = 8,
) -> list[int]:
    """Simulate the physical rolling cache and return evicted global frame IDs."""
    attn = _make_dummy_attn(local_window_frames)
    sink_tokens = sink_size * frame_seqlen
    kv_cache_size = local_attn_size * frame_seqlen

    # Store each token's global frame ID in kv_cache to verify exact extraction.
    kv_cache = torch.full((kv_cache_size,), -1, dtype=torch.long)
    prev_global_end = 0
    prev_local_end = 0
    evicted_frame_ids: list[int] = []

    for block_idx in range(num_blocks):
        current_start = block_idx * frames_per_block * frame_seqlen
        num_new_tokens = frames_per_block * frame_seqlen
        current_end = current_start + num_new_tokens
        new_frame_tokens = torch.arange(
            block_idx * frames_per_block,
            (block_idx + 1) * frames_per_block,
            dtype=torch.long,
        ).repeat_interleave(frame_seqlen)

        temp_cache = kv_cache.clone()
        if num_new_tokens + prev_local_end > kv_cache_size:
            num_evicted = num_new_tokens + prev_local_end - kv_cache_size
            num_rolled = prev_local_end - num_evicted - sink_tokens
            local_end_index = (
                prev_local_end + current_end - prev_global_end - num_evicted
            )
            local_start_index = local_end_index - num_new_tokens
            temp_cache[sink_tokens : sink_tokens + num_rolled] = temp_cache[
                sink_tokens + num_evicted : sink_tokens + num_evicted + num_rolled
            ].clone()
            temp_cache[local_start_index:local_end_index] = new_frame_tokens
        else:
            local_end_index = prev_local_end + current_end - prev_global_end
            local_start_index = local_end_index - num_new_tokens
            temp_cache[local_start_index:local_end_index] = new_frame_tokens

        logical_source_end = max(
            sink_tokens, current_end - local_window_frames * frame_seqlen
        )
        use_preroll = (
            logical_source_end <= prev_global_end and prev_local_end >= sink_tokens
        )
        if use_preroll:
            source_cache = kv_cache
            logical_slice = density_kv_logical_eviction_slice(
                attn,
                current_end=current_end,
                local_end_index=local_end_index,
                sink_tokens=sink_tokens,
                frame_seq_length=frame_seqlen,
                physical_global_end=prev_global_end,
                physical_local_end=prev_local_end,
            )
        else:
            source_cache = temp_cache
            logical_slice = density_kv_logical_eviction_slice(
                attn,
                current_end=current_end,
                local_end_index=local_end_index,
                sink_tokens=sink_tokens,
                frame_seq_length=frame_seqlen,
            )

        if logical_slice is not None:
            start, end = logical_slice
            extracted = source_cache[start:end]
            assert (extracted >= sink_size).all()
            evicted_frame_ids.extend(extracted[::frame_seqlen].tolist())
            attn.density_kv_source_tokens_seen += end - start

        # Verify zero gap and zero overlap between sink, evicted bank, and local window.
        local_budget = local_window_frames * frame_seqlen
        local_start_for_window = max(sink_tokens, local_end_index - local_budget)
        local_frame_ids = temp_cache[local_start_for_window:local_end_index:frame_seqlen].tolist()
        sink_frame_ids = list(range(sink_size))
        expected_all = list(range((block_idx + 1) * frames_per_block))
        assert sink_frame_ids + evicted_frame_ids + local_frame_ids == expected_all

        kv_cache = temp_cache
        prev_global_end = current_end
        prev_local_end = local_end_index

    return evicted_frame_ids


@pytest.mark.parametrize("local_window_frames", [0, 2, 5, 8, 9, 10, 11])
def test_logical_eviction_covers_all_frames_up_to_physical_capacity(
    local_window_frames: int,
) -> None:
    evicted = _simulate_rolling_blocks(local_window_frames=local_window_frames)
    total_frames = 8 * 3
    expected_evicted = list(range(1, max(1, total_frames - local_window_frames)))
    assert evicted == expected_evicted


@pytest.mark.parametrize("local_window_frames", [12, 15])
def test_logical_eviction_rejects_window_larger_than_non_sink_cache(
    local_window_frames: int,
) -> None:
    with pytest.raises(RuntimeError, match="fell outside the clean physical cache"):
        _simulate_rolling_blocks(local_window_frames=local_window_frames)
