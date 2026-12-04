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
python scripts/run_longlive_rag_paper_suite.py --action prepare
```

The prepared plan has 45 jobs: 3 backbones x 5 methods x 3 durations, with
128 prompts per job. The historical matrix ID `paper_table2` refers to the
four LongLive-RAG baseline rows, not to DensityKV's Table 2 ablations.
`density_kv_main` adds the nine B3 max jobs. Deep Forcing uses a public
defaults-based adaptation, not an undisclosed configuration of LongLive-RAG.
Materialized configs and the manifest record each method's actual recipe.

Do **not** start a full suite until one full-duration gate for each method has
been checked on the target GPU and the fused backend passes
`python -m pytest -q tests/test_rebuttal_debug.py` on that machine
(`test_fused_replays_cuda` must run, not skip). Once these checks pass,
use `--action run --gpus <your-authorized-gpu-list> --resume`;
the suite supports filters `--matrix`, `--backbone`, `--duration`, and `--method`.

## E2, E3a, R1: geometry and bank-retention controls

```bash
python rebuttal/experiments/run_inference.py --backbone causal_forcing \
  --policy geometry_pre_kv --duration 60 --prompt-id 17 \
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

`performance/further_e2e_measured_20261026.json` is the sanitized historical
A800 measurement for the earlier internal runtime (252.90 ms mean per
30-layer update, one 120-second case). The debug port keeps the public bank's
FP32 norm arithmetic, whereas that historical runtime used intermediate BF16
rounding. The historical measurement is **not** a benchmark or a speed
guarantee for this branch or the H20. For a fair comparison measure the same
rollout, warmup policy, GPU, precision and aggregation statistic, and check
retained state and video outputs before replacing main-table runs.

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
