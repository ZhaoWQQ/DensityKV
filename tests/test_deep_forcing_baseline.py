from __future__ import annotations

import json
import math
import re
import unittest
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

try:
    import torch
except ModuleNotFoundError:
    torch = None

UPSTREAM_REVISION = "ea9961aa4bd5b554daeecdcf59e37c495fba9df6"
if torch is not None:
    from utils.deep_forcing import (
        DeepForcingConfig,
        UPSTREAM_REVISION,
        attach_deep_forcing_adapter,
        deep_forcing_enabled,
        initial_sink_relocation_delta,
        official_compat_topc_relocation_bounds,
        pack_persistent_cache,
        persistent_context_scores,
        prepare_deep_forcing_cache,
        rotate_temporal_rope_delta_,
        select_persistent_indices,
        should_compress_cache,
    )


ROOT = Path(__file__).resolve().parents[1]


def _yaml_scalar(text: str, key: str) -> str:
    match = re.search(rf"^\s*{re.escape(key)}:\s*([^#\n]+)", text, re.MULTILINE)
    if match is None:
        raise AssertionError(f"missing YAML key {key}")
    return match.group(1).strip()


@unittest.skipIf(torch is None, "torch is unavailable in this lightweight environment")
class DeepForcingAlgorithmTests(unittest.TestCase):
    def test_score_matches_explicit_loop_and_shares_heads(self) -> None:
        torch.manual_seed(0)
        query = torch.randn(2, 4, 3, 5, dtype=torch.float64)
        keys = torch.randn(2, 9, 3, 5, dtype=torch.float64)
        actual = persistent_context_scores(query, keys, fusion="sum")
        expected = torch.zeros(2, 9, dtype=torch.float64)
        scale = 1.0 / (query.shape[2] * math.sqrt(query.shape[3]))
        for batch in range(2):
            for token in range(9):
                for recent in range(4):
                    for head in range(3):
                        expected[batch, token] += torch.dot(
                            query[batch, recent, head], keys[batch, token, head]
                        )
        expected *= scale
        self.assertTrue(torch.allclose(actual.double(), expected, atol=1e-6))
        self.assertEqual(tuple(actual.shape), (2, 9))

    def test_selection_layout_is_sink_topc_recent_in_time_order(self) -> None:
        scores = torch.arange(15, dtype=torch.float32).unsqueeze(0)
        keep, selected = select_persistent_indices(
            scores,
            total_tokens=15,
            recent_tokens=4,
            sink_tokens=1,
            top_c=7,
        )
        self.assertEqual(selected[0].tolist(), [4, 5, 6, 7, 8, 9, 10])
        self.assertEqual(
            keep[0].tolist(), [0, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14]
        )

    def test_reuse_limit_excludes_saturated_candidates(self) -> None:
        scores = torch.arange(15, dtype=torch.float32).unsqueeze(0)
        counts = torch.zeros((1, 15), dtype=torch.long)
        counts[:, 8:11] = 7
        _, selected = select_persistent_indices(
            scores,
            total_tokens=15,
            recent_tokens=4,
            sink_tokens=1,
            top_c=7,
            topc_counts=counts,
            topc_max_reuse=7,
        )
        self.assertEqual(selected[0].tolist(), [1, 2, 3, 4, 5, 6, 7])

    def test_pack_uses_one_token_index_for_all_heads_and_increments_reuse(self) -> None:
        keys = torch.arange(15 * 2 * 2).reshape(1, 15, 2, 2).float()
        values = keys + 1000
        keep = [torch.tensor([0, 2, 4, 6, 8, 10, 11, 12, 13, 14])]
        selected = [torch.tensor([2, 4, 6, 8, 10])]
        packed = pack_persistent_cache(
            keys,
            values,
            keep,
            selected,
            capacity_tokens=12,
            source_counts=torch.zeros((1, 15), dtype=torch.long),
            source_abs_frames=torch.arange(15).unsqueeze(0),
            topc_max_reuse=7,
        )
        self.assertTrue(torch.equal(packed["k"][0, :10], keys[0, keep[0]]))
        self.assertTrue(torch.equal(packed["v"][0, :10], values[0, keep[0]]))
        self.assertEqual(
            packed["topc_select_counts"][0, :10].tolist(),
            [0, 1, 1, 1, 1, 1, 0, 0, 0, 0],
        )

    def test_compression_state_machine_fires_once_per_new_block(self) -> None:
        self.assertTrue(
            should_compress_cache(
                current_end=15,
                global_end=12,
                local_end=12,
                num_new_tokens=3,
                capacity_tokens=12,
            )
        )
        self.assertFalse(
            should_compress_cache(
                current_end=15,
                global_end=15,
                local_end=12,
                num_new_tokens=3,
                capacity_tokens=12,
            )
        )

    def test_budget12_and_later_denoise_only_overwrites_current_block(self) -> None:
        torch.manual_seed(1)
        owner = SimpleNamespace(
            deep_forcing_config=DeepForcingConfig(enabled=True),
        )
        cache = {
            "k": torch.randn(1, 12, 2, 4),
            "v": torch.randn(1, 12, 2, 4),
            "global_end_index": torch.tensor([12]),
            "local_end_index": torch.tensor([12]),
            "win_q": torch.randn(1, 1, 2, 4),
        }
        freqs = torch.ones((64, 2), dtype=torch.complex128)
        first = prepare_deep_forcing_cache(
            owner,
            cache,
            roped_query=torch.randn(1, 3, 2, 4),
            roped_key=torch.randn(1, 3, 2, 4),
            value=torch.randn(1, 3, 2, 4),
            freqs=freqs,
            current_start=12,
            current_end=15,
            frame_seq_length=1,
            sink_tokens=1,
            max_attention_tokens=12,
        )
        self.assertTrue(first["compressed"])
        self.assertEqual(first["local_end_index"], 12)
        self.assertEqual(first["local_start_index"], 9)
        cache["k"].copy_(first["new_k"])
        cache["v"].copy_(first["new_v"])
        cache["topc_select_counts"] = first["topc_select_counts"].clone()
        cache["abs_frame_idx"] = first["abs_frame_idx"].clone()
        cache["protected_mask"] = first["protected_mask"].clone()
        cache["global_end_index"].fill_(15)
        cache["local_end_index"].fill_(12)
        prefix = cache["k"][:, :9].clone()
        replacement = torch.randn(1, 3, 2, 4)
        second = prepare_deep_forcing_cache(
            owner,
            cache,
            roped_query=torch.randn(1, 3, 2, 4),
            roped_key=replacement,
            value=torch.randn(1, 3, 2, 4),
            freqs=freqs,
            current_start=12,
            current_end=15,
            frame_seq_length=1,
            sink_tokens=1,
            max_attention_tokens=12,
        )
        self.assertFalse(second["compressed"])
        self.assertTrue(torch.equal(second["new_k"][:, :9], prefix))
        self.assertTrue(torch.equal(second["new_k"][:, 9:12], replacement))

    def test_temporal_delta_rotation_preserves_spatial_channels(self) -> None:
        keys = torch.tensor(
            [[[[1.0, 0.0, 2.0, 0.0, 3.0, 0.0]]]], dtype=torch.float64
        )
        frequencies = torch.ones((16, 3), dtype=torch.complex128)
        frequencies[:, 0] = torch.exp(
            1j * torch.arange(16, dtype=torch.float64) * 0.2
        )
        original_spatial = keys[..., 2:].clone()
        rotate_temporal_rope_delta_(keys, frequencies, 3)
        expected = torch.exp(torch.tensor(1j * 0.6, dtype=torch.complex128))
        self.assertTrue(
            torch.allclose(
                torch.view_as_complex(keys[..., :2].reshape(1, 1, 1, 1, 2)),
                expected.reshape(1, 1, 1, 1),
            )
        )
        self.assertTrue(torch.equal(keys[..., 2:], original_spatial))

    def test_first_shift_is_generalized_from_physical_capacity(self) -> None:
        self.assertEqual(initial_sink_relocation_delta(21, 16), 5)
        self.assertEqual(initial_sink_relocation_delta(12, 12), 0)

    def test_official_compat_topc_relocation_is_empty_at_budget12(self) -> None:
        self.assertEqual(
            official_compat_topc_relocation_bounds(
                sink_tokens=1560,
                local_end=12 * 1560,
                max_attention_tokens=12 * 1560,
            ),
            (1560, 1560),
        )


class DeepForcingIntegrationTests(unittest.TestCase):
    @unittest.skipIf(torch is None, "torch is unavailable in this lightweight environment")
    def test_disabled_adapter_preserves_existing_model_and_block_objects(self) -> None:
        attention = SimpleNamespace(marker=object())
        block = SimpleNamespace(self_attn=attention)
        model = SimpleNamespace(blocks=[block])
        marker = attention.marker
        parsed = attach_deep_forcing_adapter(
            model, None, local_attn_size=12, sink_size=1
        )
        self.assertFalse(parsed.enabled)
        self.assertFalse(deep_forcing_enabled(attention))
        self.assertIs(model.blocks[0], block)
        self.assertIs(model.blocks[0].self_attn, attention)
        self.assertIs(attention.marker, marker)

    @unittest.skipIf(torch is None, "torch is unavailable in this lightweight environment")
    def test_explicitly_disabled_config_is_numerically_identical_to_absent_config(self) -> None:
        # T5 has an import-time CUDA default that is unused by this CPU test.
        with mock.patch("torch.cuda.current_device", return_value=0):
            from wan.modules.causal_model import CausalWanSelfAttention

        torch.manual_seed(4)
        legacy = CausalWanSelfAttention(
            dim=8, num_heads=2, local_attn_size=12, sink_size=1
        )
        disabled = deepcopy(legacy)
        disabled.deep_forcing_config = DeepForcingConfig(enabled=False)
        x = torch.randn(1, 3, 8)
        grid_sizes = torch.tensor([[3, 1, 1]], dtype=torch.long)
        freqs = torch.ones((32, 2), dtype=torch.complex128)

        def new_cache() -> dict[str, torch.Tensor]:
            return {
                "k": torch.zeros(1, 12, 2, 4),
                "v": torch.zeros(1, 12, 2, 4),
                "global_end_index": torch.tensor([0]),
                "local_end_index": torch.tensor([0]),
            }

        legacy_cache = new_cache()
        disabled_cache = new_cache()
        with mock.patch("wan.modules.causal_model.attention", side_effect=lambda q, k, v: q):
            legacy_output = legacy(
                x,
                torch.tensor([3]),
                grid_sizes,
                freqs,
                None,
                kv_cache=legacy_cache,
                current_start=0,
            )
            disabled_output = disabled(
                x,
                torch.tensor([3]),
                grid_sizes,
                freqs,
                None,
                kv_cache=disabled_cache,
                current_start=0,
            )
        self.assertTrue(torch.equal(legacy_output[0], disabled_output[0]))
        self.assertEqual(legacy_output[1][0:2], disabled_output[1][0:2])
        legacy_update = legacy_output[1][2]
        disabled_update = disabled_output[1][2]
        self.assertEqual(legacy_update.keys(), disabled_update.keys())
        for key in legacy_update:
            left, right = legacy_update[key], disabled_update[key]
            if isinstance(left, torch.Tensor):
                self.assertTrue(torch.equal(left, right), key)
            else:
                self.assertEqual(left, right, key)

    @unittest.skipIf(torch is None, "torch is unavailable in this lightweight environment")
    def test_infinity_rope_is_strictly_mutually_exclusive(self) -> None:
        attention = SimpleNamespace()
        model = SimpleNamespace(
            blocks=[SimpleNamespace(self_attn=attention)],
            infinity_rope_config=SimpleNamespace(enabled=True),
        )
        with self.assertRaisesRegex(ValueError, "mutually exclusive"):
            attach_deep_forcing_adapter(
                model,
                {"enabled": True},
                local_attn_size=12,
                sink_size=1,
            )

    def test_native_model_contains_guarded_deep_path_and_latentmem_is_untouched(self) -> None:
        native_source = (ROOT / "wan/modules/causal_model.py").read_text()
        latentmem_source = (ROOT / "wan/modules/causal_model_latentmem.py").read_text()
        self.assertIn("if use_deep_forcing:", native_source)
        self.assertIn('"action": "deep_forcing_replace"', (ROOT / "utils/deep_forcing.py").read_text())
        self.assertNotIn("prepare_deep_forcing_cache", latentmem_source)

    def test_nine_explicit_table2_configs(self) -> None:
        config_dir = ROOT / "configs/paper_reproduction"
        paths = sorted(config_dir.glob("deep_forcing_*.yaml"))
        self.assertEqual(len(paths), 9)
        expected_frames = {"30s": "120", "60s": "240", "120s": "480"}
        expected_backbones = {
            "causal_forcing": ("checkpoints/causal_forcing.pt", "false"),
            "self_forcing": ("checkpoints/self_forcing.pt", "true"),
            "longlive": ("checkpoints/longlive_base.pt", "false"),
        }
        for path in paths:
            match = re.fullmatch(
                r"deep_forcing_(causal_forcing|self_forcing|longlive)_(30s|60s|120s)\.yaml",
                path.name,
            )
            self.assertIsNotNone(match, path.name)
            backbone, duration = match.groups()
            checkpoint, use_ema = expected_backbones[backbone]
            text = path.read_text()
            self.assertEqual(_yaml_scalar(text, "local_attn_size"), "12")
            self.assertEqual(_yaml_scalar(text, "sink_size"), "1")
            self.assertEqual(_yaml_scalar(text, "enabled"), "true")
            self.assertEqual(_yaml_scalar(text, "capacity_frames"), "12")
            self.assertEqual(_yaml_scalar(text, "recent_frames"), "4")
            self.assertEqual(_yaml_scalar(text, "topc_max_reuse"), "7")
            self.assertEqual(
                _yaml_scalar(text, "rope_semantics"), "official_code_compat"
            )
            self.assertEqual(_yaml_scalar(text, "upstream_revision"), UPSTREAM_REVISION)
            self.assertEqual(_yaml_scalar(text, "num_output_frames"), expected_frames[duration])
            self.assertEqual(_yaml_scalar(text, "generator_ckpt"), checkpoint)
            self.assertEqual(_yaml_scalar(text, "use_ema"), use_ema)

    def test_manifest_discloses_reproduction_assumption_and_all_jobs_are_ready(self) -> None:
        manifest = json.loads(
            (ROOT / "configs/paper_reproduction/longlive_rag_full_suite.json").read_text()
        )
        method = next(row for row in manifest["methods"] if row["id"] == "deep_forcing")
        self.assertEqual(method["status"], "ready")
        self.assertIn("not claimed", method["reproduction_assumption"])
        self.assertEqual(method["upstream_revision"], UPSTREAM_REVISION)
        self.assertEqual(
            sum(matrix["expected_jobs"] for matrix in manifest["matrices"]), 45
        )
        self.assertTrue(all(row["status"] == "ready" for row in manifest["methods"]))


if __name__ == "__main__":
    unittest.main()
