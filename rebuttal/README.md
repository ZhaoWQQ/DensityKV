# DensityKV reproduction/debug branch

This branch adds benchmark inputs, code, and experiment controls to the
public release at `dcb1fba`. It does not change the default B3 max policy
or the public example definitions. The added suite is for the camera-ready
experiments; it does not include the preprint's earlier mean-order numbers.

## E1: reproduce the main table

Use the inference environment and public model assets described in the root
README. The refined prompt file must be at
`checkpoints/moviegenbench_128_refined.txt`. Do not use the four individual
qualitative configs in place of the benchmark prompt set.

```bash
python scripts/run_longlive_rag_paper_suite.py --action prepare \
  --densitykv-backend measured_b3 --output-root outputs/table1_measured_b3
```

The prepared plan has 45 jobs: 3 backbones x 5 methods x 3 durations, with
128 prompts per job. The historical matrix ID `paper_table2` refers to the
four LongLive-RAG baseline rows, not to DensityKV's Table 2 ablations.
`density_kv_main` adds the nine B3 max jobs. Deep Forcing uses a public
defaults-based adaptation, not an undisclosed configuration of LongLive-RAG.
Materialized configs and the manifest record each method's actual recipe.

Do **not** start a full suite until one full-duration gate for each method has
been checked on the target GPU and the fused backend passes
`python -m pytest -q tests/test_archived_densitykv.py tests/test_archived_bootstrap4.py`
on that machine (the corresponding CUDA tests must run, not skip). Once these checks pass,
use `--action run --gpus <your-authorized-gpu-list> --resume`;
repeat the same backend and output-root flags. The suite supports filters
`--matrix`, `--backbone`, `--duration`, and `--method`.

## E2, E3a, R1: geometry and bank-retention controls

```bash
python rebuttal/experiments/run_inference.py --backbone causal_forcing \
  --policy geometry_pre_kv --duration 60 --prompt-id 17 \
  --prefix-backend measured_b3 \
  --norm-sample-stride 64 --output outputs/geometry_gate
python inference.py --config_path outputs/geometry_gate/config.yaml
```

Use the same original prompt IDs and seed for every row. Default is
`densitykv_max` (post-RoPE K); the other geometry rows are `geometry_pre_k`,
`geometry_pre_kv`, and `geometry_post_kv`. K-only uses sigma 8 and raw
concatenation uses 8 * sqrt(2). These are dimensionality settings, not a claim
that K and V have comparable empirical scales. The bank saves its metric
descriptors separately from the exact post-RoPE K/V supplied to attention.
The optional per-video `*_kv_norms.json` records both mean norms and sampled
ratios by layer. Pre-RoPE is captured before rotation from the same clean
history slice; failure to capture it is an error, not a fallback to post-RoPE.

### Policy and parameter ablations

Use `--prefix-backend archived_cached` on both sides of a one-factor
comparison when one side cannot use the selected fused profile.

| Control | Changes to the single-video command |
| --- | --- |
| Candidate order | `--b3-order mean_normalized` or `--b3-order source` |
| Refresh insertion baseline | `--b3-baseline refresh` |
| Eviction | `--b3-victim densest_only` or `--b3-victim mandatory_source` |
| Independent per-head admission | `--headwise` (FlashAttention varlen required) |
| Immediate within-block competition | `--policy within_block_competition --fast-impl triton` (B4; FlashAttention varlen required) |
| Kernel or threshold | `--sigma`, `--power`, `--epsilon`, or `--growth-limit` |
| Bank capacity | `--capacity`; add `--capacity-sweep` to explicitly exceed the main attention budget |

The B4 control uses the original diagonal/triangular competition algorithm:
one-frame warmup (1,560 tokens at the standard shape), ratio 0.2, and
per-update permutation seeded from 0. It does not use the B3 prefix kernel.
The B3 source-order flag retains density-based eligibility and eviction;
it is distinct from the separate, density-free `--policy source_order`.

For the sampling comparison use `--backbone self_forcing --duration 120`
and `--policy keydiff|fifo|reservoir|uniform` (choose one per run).
The KeyDiff adapter uses the normalized-mean anchor from Eq. (8) of the
KeyDiff paper. Uniform samples over an exact CPU archive, which can require
well over 100 GiB of host RAM for a 120-second rollout; match only the
attention-visible token capacity. The Forcing-KV baseline still uses its
upstream pinned repository; it is not implemented in this debug branch.

## Prefix backends and historical measurements

- `reference` is the public default.
- `cached` uses PyTorch and caches FP32 contributions for both ranking and
  prefix feasibility. It does not run the fused kernel.
- `fused` is opt-in for BF16-capable CUDA GPUs with Triton; use
  `--prefix-backend fused` for a single gate. It fuses the candidate GEMM,
  distance and density epilogue, reuses the FP32 contribution cache, and
  skips provably infeasible prefix ranges. It does not silently fall back
  to the slow public prefix backend. A full 12 x 4,680 x 9,360 FP32 cache can
  use about 1.96 GiB of temporary memory.
- `archived_cached` restores the original internal bank implementation, its
  device prefix scan, and density/mutation kernels. It also exposes the B4
  competition implementation with the `gemm_parallel`, `gemm_tiled`, and
  `persistent` Triton variants.
- `measured_b3` restores the selected internal BF16 arithmetic and fused
  GEMM/density/score pipeline, the cached prefix scan and skip conditions,
  and lazy values and fused zero-admission statistics. This profile requires
  max ordering, frozen baselines, shared counts and p=2. It supports the four
  descriptor geometries without changing the stored attention K/V.

`performance/further_e2e_measured_20261026.json` is the sanitized historical
A800 measurement (252.90 ms mean per 30-layer update, one 120-second case).
The archived bank sources are from internal revision `8f5d594`; the selected
kernel switches are loaded from the measurement record. The current inference
adapter and hardware still need to be verified; the historical measurement
is **not** a benchmark or speed guarantee for this branch or the H20.
For a fair comparison measure the same
rollout, warmup policy, GPU, precision and aggregation statistic, and check
retained state and video outputs before replacing main-table runs.

To check the kernels on a target GPU without loading the video checkpoints:

```bash
python -m rebuttal.performance.benchmark_b3 --backend measured_b3
python -m rebuttal.performance.benchmark_b4 --groups 12 --kernel-variant gemm_parallel
```

These are synthetic operator benchmarks, not end-to-end measurements.

## Official scoring

The standalone evaluator is `scripts/evaluate_vbench_long_suite.py`.
Pin the upstream VBench checkout to
`45e79ec14e69a2187202c675d2dbce1a71843d53`, provide the evaluator assets,
and set `VBENCH_CACHE_DIR` to their cache root. For a complete generation suite:

```bash
python scripts/evaluate_vbench_long_suite.py outputs/densitykv_debug_table1/suite_status.json \
  --vbench-root /path/to/VBench \
  --vbench-config configs/paper_reproduction/vbench_long_official_assets.json \
  --check-only
```

Remove `--check-only` only once inputs and GPU are ready. Preserve raw output,
per-video scores, input hashes, and six-metric aggregates. Do not substitute
fast approximate scoring or paper-reported results for missing runs.
