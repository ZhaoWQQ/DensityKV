"""Prepare a portable config for a matched-budget one-video gate."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

from omegaconf import OmegaConf

ROOT = Path(__file__).resolve().parents[2]
BACKBONES = ("causal_forcing", "self_forcing", "longlive")
SIMPLE = ("keydiff", "fifo", "reservoir", "uniform", "source_order")
GEOMETRIES = ("geometry_pre_k", "geometry_pre_kv", "geometry_post_kv")
BACKENDS = ("reference", "cached", "fused", "archived_cached", "measured_b3")
DURATION = {30: (120, 477), 60: (240, 957), 120: (480, 1917)}
ABLATION_IDS = (0, 8, 17, 25, 34, 42, 51, 65, 68, 76, 85, 93, 102, 110, 119, 127)


def prepare(args):
    prompt_path = args.prompts.resolve()
    prompt_bytes = prompt_path.read_bytes()
    prompts = prompt_bytes.decode("utf-8-sig").splitlines()
    if len(prompts) != 128 or not all(line.strip() for line in prompts):
        raise ValueError("expected the 128 refined MovieGenBench prompts")
    if args.prompt_id not in range(len(prompts)):
        raise ValueError("prompt ID is a zero-based index in the 128-prompt file")
    if not 3 <= args.local <= 11 or args.capacity <= 0:
        raise ValueError("expected a positive bank and a local window including current3")
    if args.capacity > (11 - args.local) * 1560 and not getattr(args, "capacity_sweep", False):
        raise ValueError("expected sink1 + local (including current3) + bank <= 12 frames")
    if args.norm_sample_stride < 0:
        raise ValueError("norm sample stride must be nonnegative")
    if args.policy in SIMPLE and args.prefix_backend != "reference":
        raise ValueError("simple baselines do not use a density-prefix backend")
    order = getattr(args, "b3_order", "max_normalized")
    baseline = getattr(args, "b3_baseline", "frozen")
    victim = getattr(args, "b3_victim", "mandatory_densest")
    headwise = getattr(args, "headwise", False)
    power = getattr(args, "power", 2.0)
    sigma = getattr(args, "sigma", None)
    legacy = args.prefix_backend in {"archived_cached", "measured_b3"}
    if not legacy and (order, baseline, victim, headwise) != (
        "max_normalized", "frozen", "mandatory_densest", False,
    ):
        raise ValueError("B3 policy switches require an archived backend")
    if args.prefix_backend == "measured_b3" and (
        order != "max_normalized" or baseline != "frozen" or headwise or power != 2.0
    ):
        raise ValueError("use archived_cached for non-max, refreshed, headwise or non-p=2 controls")
    if args.policy == "within_block_competition" and args.prefix_backend != "archived_cached":
        raise ValueError("use archived_cached for the historical B4 control")
    frames, pixel_frames = DURATION[args.duration]
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    data = output / "prompt.txt"
    data.write_text(prompts[args.prompt_id] + "\n", encoding="utf-8")
    spec = OmegaConf.load(ROOT / "configs/examples/paper_cases.yaml")
    config = OmegaConf.merge(spec.common, spec.backbones[args.backbone], spec.methods.densitykv, {
        "data_path": str(data), "output_folder": str(output / "videos"),
        "num_output_frames": frames, "seed": args.seed, "idx_offset": args.prompt_id,
        "skip_existing": False, "strict_checkpoint_load": True,
        "model_kwargs": {"density_kv": {
            "capacity": args.capacity, "local_window_frames": args.local,
            "experiment_policy": args.policy, "prefix_backend": args.prefix_backend,
            "density_scale": sigma if sigma is not None else (
                8 * math.sqrt(2) if args.policy.endswith("_kv") else 8.0
            ),
            "riesz_power": power,
            "riesz_eps": getattr(args, "epsilon", 1.0),
            "density_growth_limit": getattr(args, "growth_limit", 2.0),
            "b3_candidate_order": order, "b3_baseline_mode": baseline,
            "b3_victim_policy": victim, "b3_headwise_admission_count": headwise,
            "fast_impl": getattr(args, "fast_impl", "auto"),
            "norm_sample_stride": args.norm_sample_stride,
            "max_stream_tokens": frames * 1560,
        }},
    })
    config_path = output / "config.yaml"
    OmegaConf.save(config, config_path, resolve=True)
    record = {
        "backbone": args.backbone, "policy": args.policy, "seed": args.seed,
        "prefix_backend": args.prefix_backend,
        "prompt_id": args.prompt_id, "prompt_source_sha256": hashlib.sha256(prompt_bytes).hexdigest(),
        "duration_seconds": args.duration, "expected_pixel_frames": pixel_frames,
        "total_visible_capacity_per_head": (1 + args.local) * 1560 + args.capacity,
        "config_sha256": hashlib.sha256(config_path.read_bytes()).hexdigest(),
    }
    (output / "contract.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    return config_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backbone", required=True, choices=BACKBONES)
    parser.add_argument("--policy", choices=(
        "densitykv_max", "within_block_competition", *SIMPLE, *GEOMETRIES,
    ), default="densitykv_max")
    parser.add_argument("--duration", type=int, choices=tuple(DURATION), required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--prompts", type=Path, default=ROOT / "checkpoints/moviegenbench_128_refined.txt")
    parser.add_argument("--prompt-id", type=int, required=True)
    parser.add_argument("--capacity", type=int, default=9360)
    parser.add_argument("--local", type=int, default=5)
    parser.add_argument("--prefix-backend", choices=BACKENDS, default="reference")
    parser.add_argument("--b3-order", choices=("max_normalized", "mean_normalized", "source"), default="max_normalized")
    parser.add_argument("--b3-baseline", choices=("frozen", "refresh"), default="frozen")
    parser.add_argument("--b3-victim", choices=("mandatory_densest", "densest_only", "mandatory_source"), default="mandatory_densest")
    parser.add_argument("--headwise", action="store_true")
    parser.add_argument("--sigma", type=float)
    parser.add_argument("--power", type=float, default=2.0)
    parser.add_argument("--epsilon", type=float, default=1.0)
    parser.add_argument("--growth-limit", type=float, default=2.0)
    parser.add_argument("--capacity-sweep", action="store_true")
    parser.add_argument("--fast-impl", choices=("auto", "triton", "torch"), default="auto")
    parser.add_argument("--norm-sample-stride", type=int, default=0)
    parser.add_argument("--output", type=Path, required=True)
    config = prepare(parser.parse_args())
    print(f'python inference.py --config_path "{config}"')


if __name__ == "__main__":
    main()
