from __future__ import annotations

import re
import unittest
from pathlib import Path
from types import SimpleNamespace


ROOT = Path(__file__).resolve().parents[1]
EXPECTED_REVISION = "63d7b84f043a2536ccb62d5171ed54dfadc0a721"

try:
    import torch
except ModuleNotFoundError:  # Structural checks still run in lightweight envs.
    torch = None


def _yaml_scalar(text: str, key: str) -> str:
    match = re.search(rf"^\s*{re.escape(key)}:\s*([^#\n]+)", text, re.MULTILINE)
    if match is None:
        raise AssertionError(f"missing YAML key {key}")
    return match.group(1).strip()


class InfinityRoPEStructureTests(unittest.TestCase):
    def test_main_table_has_nine_explicit_configs(self) -> None:
        config_dir = ROOT / "configs" / "paper_reproduction"
        paths = sorted(config_dir.glob("infinity_rope_*.yaml"))
        self.assertEqual(len(paths), 9)

        expected_frames = {"30s": "120", "60s": "240", "120s": "480"}
        expected_backbones = {
            "causal_forcing": ("checkpoints/causal_forcing.pt", "false"),
            "self_forcing": ("checkpoints/self_forcing.pt", "true"),
            "longlive": ("checkpoints/longlive_base.pt", "false"),
        }
        seen = set()
        for path in paths:
            text = path.read_text()
            match = re.fullmatch(
                r"infinity_rope_(causal_forcing|self_forcing|longlive)_(30s|60s|120s)\.yaml",
                path.name,
            )
            self.assertIsNotNone(match, path.name)
            backbone, duration = match.groups()
            seen.add((backbone, duration))
            checkpoint, use_ema = expected_backbones[backbone]

            self.assertEqual(_yaml_scalar(text, "local_attn_size"), "12")
            self.assertEqual(_yaml_scalar(text, "sink_size"), "1")
            self.assertEqual(_yaml_scalar(text, "enabled"), "true")
            self.assertEqual(
                _yaml_scalar(text, "block_relativistic_rope"), "true"
            )
            self.assertEqual(_yaml_scalar(text, "kv_flush"), "false")
            self.assertEqual(_yaml_scalar(text, "rope_cut"), "false")
            self.assertEqual(_yaml_scalar(text, "static_single_prompt"), "true")
            self.assertEqual(_yaml_scalar(text, "attention_budget_frames"), "12")
            self.assertEqual(_yaml_scalar(text, "sink_frames"), "1")
            self.assertEqual(_yaml_scalar(text, "upstream_revision"), EXPECTED_REVISION)
            self.assertEqual(_yaml_scalar(text, "num_output_frames"), expected_frames[duration])
            self.assertEqual(_yaml_scalar(text, "generator_ckpt"), checkpoint)
            self.assertEqual(_yaml_scalar(text, "use_ema"), use_ema)

        self.assertEqual(
            seen,
            {
                (backbone, duration)
                for backbone in expected_backbones
                for duration in expected_frames
            },
        )

    def test_wrapper_only_transports_explicit_config(self) -> None:
        source = (ROOT / "utils" / "wan_wrapper.py").read_text()
        self.assertIn("infinity_rope=None", source)
        self.assertEqual(source.count("infinity_rope=infinity_rope"), 2)

    def test_both_model_paths_share_the_adapter(self) -> None:
        for relative_path in (
            "wan/modules/causal_model.py",
            "wan/modules/causal_model_latentmem.py",
        ):
            source = (ROOT / relative_path).read_text()
            self.assertIn("attach_infinity_rope_adapter", source)
            self.assertIn("infinity_rope=None", source)
            self.assertIn("use_infinity_rope", source)

    def test_upstream_source_is_pinned(self) -> None:
        source = (ROOT / "utils" / "infinity_rope_integration.py").read_text()
        self.assertIn("https://github.com/yesiltepe-hidir/infinity-rope", source)
        self.assertIn(EXPECTED_REVISION, source)
        self.assertIn("KV Flush is a prompt-switch operator", source)
        self.assertIn("RoPE Cut is a scene-cut operator", source)

    def test_reproduction_60s_config_uses_canonical_settings(self) -> None:
        path = (
            ROOT
            / "configs"
            / "paper_reproduction"
            / "infinity_rope_causal_forcing_60s.yaml"
        )
        source = path.read_text()
        self.assertEqual(_yaml_scalar(source, "num_output_frames"), "240")
        self.assertEqual(_yaml_scalar(source, "inference_iter"), "-1")
        self.assertEqual(_yaml_scalar(source, "local_attn_size"), "12")
        self.assertEqual(_yaml_scalar(source, "block_relativistic_rope"), "true")
        self.assertEqual(_yaml_scalar(source, "kv_flush"), "false")
        self.assertEqual(_yaml_scalar(source, "rope_cut"), "false")


@unittest.skipIf(torch is None, "torch is unavailable in this lightweight environment")
class InfinityRoPENumericTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        from utils.infinity_rope_integration import (
            InfinityRoPEConfig,
            apply_block_relativistic_rope,
            apply_infinity_rope_or_legacy,
            attach_infinity_rope_adapter,
            block_relative_frame_indices,
            cache_key_for_storage,
            parse_infinity_rope_config,
        )

        cls.Config = InfinityRoPEConfig
        cls.apply_rope = staticmethod(apply_block_relativistic_rope)
        cls.apply_or_legacy = staticmethod(apply_infinity_rope_or_legacy)
        cls.attach = staticmethod(attach_infinity_rope_adapter)
        cls.positions = staticmethod(block_relative_frame_indices)
        cls.cache_key = staticmethod(cache_key_for_storage)
        cls.parse = staticmethod(parse_infinity_rope_config)

    def test_time_positions_reanchor_at_the_window_edge(self) -> None:
        query, keys = self.positions(
            current_start_frame=6,
            num_query_frames=3,
            resident_cache_frames=9,
            cache_capacity_frames=12,
        )
        self.assertEqual(query.tolist(), [6, 7, 8])
        self.assertEqual(keys.tolist(), list(range(9)))

        query, keys = self.positions(
            current_start_frame=99,
            num_query_frames=3,
            resident_cache_frames=12,
            cache_capacity_frames=12,
        )
        self.assertEqual(query.tolist(), [9, 10, 11])
        self.assertEqual(keys.tolist(), list(range(12)))

    def test_cached_raw_key_is_dynamically_rerotated(self) -> None:
        raw_key = torch.tensor(
            [[[[1.0, 0.0, 2.0, 0.0, 3.0, 0.0]]]],
            dtype=torch.float64,
        )
        grid_sizes = torch.tensor([[1, 1, 1]], dtype=torch.long)
        angles = torch.arange(16, dtype=torch.float64) * 0.2
        freqs = torch.ones((16, 3), dtype=torch.complex128)
        freqs[:, 0] = torch.exp(1j * angles)

        at_old_position = self.apply_rope(
            raw_key,
            grid_sizes,
            freqs,
            frame_indices=torch.tensor([5]),
        )
        after_window_roll = self.apply_rope(
            raw_key,
            grid_sizes,
            freqs,
            frame_indices=torch.tensor([2]),
        )
        self.assertTrue(torch.equal(raw_key, raw_key.clone()))
        self.assertFalse(torch.allclose(at_old_position, after_window_roll))
        self.assertTrue(torch.allclose(raw_key[..., 2:], after_window_roll[..., 2:]))

    def test_disabled_adapter_returns_exact_legacy_objects(self) -> None:
        owner = SimpleNamespace(infinity_rope_config=self.Config(enabled=False))
        x = torch.randn(1, 1, 1, 6)
        legacy_rotated = torch.randn_like(x)
        result = self.apply_or_legacy(
            owner,
            x,
            torch.tensor([[1, 1, 1]]),
            torch.ones((2, 3), dtype=torch.complex64),
            frame_indices=torch.empty(0, dtype=torch.long),
            legacy_apply=lambda: legacy_rotated,
        )
        self.assertIs(result, legacy_rotated)

        legacy_cached = torch.randn_like(x)
        selected = self.cache_key(
            owner,
            raw_key=x,
            legacy_roped_key=legacy_cached,
        )
        self.assertIs(selected, legacy_cached)

    def test_static_baseline_rejects_interactive_operators(self) -> None:
        common = {
            "enabled": True,
            "block_relativistic_rope": True,
            "static_single_prompt": True,
        }
        with self.assertRaisesRegex(ValueError, "KV Flush"):
            self.parse({**common, "kv_flush": True})
        with self.assertRaisesRegex(ValueError, "RoPE Cut"):
            self.parse({**common, "rope_cut": True})

    def test_adapter_validates_budget_and_attaches_every_layer(self) -> None:
        model = SimpleNamespace(
            blocks=[
                SimpleNamespace(self_attn=SimpleNamespace()),
                SimpleNamespace(self_attn=SimpleNamespace()),
            ]
        )
        config = {
            "enabled": True,
            "block_relativistic_rope": True,
            "attention_budget_frames": 12,
            "sink_frames": 1,
            "upstream_revision": EXPECTED_REVISION,
        }
        parsed = self.attach(
            model,
            config,
            local_attn_size=12,
            sink_size=1,
        )
        self.assertTrue(parsed.enabled)
        self.assertTrue(all(block.self_attn.infinity_rope_config is parsed for block in model.blocks))
        with self.assertRaisesRegex(ValueError, "attention budget mismatch"):
            self.attach(model, config, local_attn_size=11, sink_size=1)


if __name__ == "__main__":
    unittest.main()
